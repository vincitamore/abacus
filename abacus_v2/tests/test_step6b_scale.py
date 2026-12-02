"""Local tests for Stage 6B (`acbl_v2_scale.py`, `run_step6b.py`, 5-expert Infini-Gram combiner, dedup gate).

Verifies:
1. Exact `fp64` central FD (`eps=1e-6`, `< 1e-6` rel err) on ALL 4 `ACBLv2ScalePredictor` blocks
   (with `h_attn_f16` / on-the-fly `Block Ops` + constituent factors `V_first/V_last/U_first/U_last/Q_last`
   + exact summed-frequency Jacobi invariance `< 1e-13` & preconditioned FD `< 1e-6`), PLUS `fp16`
   transfer parity (`s_b`, `s_lag_b`, `g_add_s`, `g_bil_s`), `H_f16` cache parity, AND
   `compute_doc_batch_attn_v2_gpu_tensor` vs Numba `compute_doc_batch_attn_v2_f32` parity.
2. Exact `fp64` central FD (`eps=1e-6`, `< 1e-6`) on ALL **`336` parameters** of
   `ContextGated5ExpertCombinerPredictor` AND on `ResidualOutputPolish5ExpertPredictor` (incl. `db_first/db_last`).
3. `ig_len == 0` zero-mask (`g_t[24..27] == 0.0` & `gamma_ig == 0.0`), `t=0,1` exact `sum==1.0`,
    `in_head` open/close check, causality, `0.0` ULP batch == stream parity (incl. uneven/permuted
   multi-doc & forced CUDA `fp32` readout path), and fail-closed `RT=PASS` across all Stage 6B arms.
4. Static AST audit: ZERO `torch.autograd`, `.backward`, `torch.optim`, `nn.Module`, `index_add_`,
   `scatter_add_`, or forbidden eval-path strings across `acbl_v2_scale.py` & `run_step6b.py`.
5. `run_step6b.py --mode smoke --device cpu --no-resume` end-to-end PASS (all certified arms `RT=PASS`,
   `probe_max_abs_diff == 0.0`, all 5 dedup gate views & both kill-bar keys populated!).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from unittest import mock

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

from abacus_v2.acbl import _build_doc_batches
from abacus_v2.acbl_v2 import ACBLv2Predictor
from abacus_v2.acbl_v2_features import (
    _normalize_u_keys_f64,
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    compute_doc_batch_attn_v2_f32,
)
from abacus_v2.acbl_v2_scale import (
    ACBLv2ScaleConfig,
    ACBLv2ScalePredictor,
    ContextGated5ExpertCombinerPredictor,
    ResidualOutputPolish5ExpertPredictor,
    _compute_5exp_gate_features_range,
    compute_doc_batch_attn_v2_gpu_tensor,
)
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.data_prep import DataSplit, build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.infinigram_sa import ReversedSuffixArrayIndex
from abacus_v2.residual_maxent import split_dev_docs
from abacus_v2.run_step6b import main as run_step6b_main
from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
from abacus_v2.word_boundary_kn import (
    WordBoundaryKNConfig,
    WordBoundaryKNPredictor,
    build_vocab_piece_map,
)


def _make_tiny_corpus(vocab_size: int = 512, n_fit_docs: int = 14) -> tuple[ByteBPE, object]:
    sp = build_smoke_split(
        wiki_train_path=None,
        fit_bytes=48_000,
        dev_bytes=12_000,
        gate_bytes=8_000,
    )
    sp = DataSplit(
        name="acbl_v2_scale_unit",
        fit_raw=[d[:900] for d in sp.fit_raw[:n_fit_docs] if len(d) > 0],
        dev_raw=[d[:600] for d in sp.dev_raw[:8] if len(d) > 0],
        gate_raw=[d[:500] for d in sp.gate_raw[:4] if len(d) > 0],
        manifest=dict(sp.manifest),
    )
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_parity(predictor, doc_a: np.ndarray, doc_b: np.ndarray, atol: float = 0.0) -> None:
    da = np.ascontiguousarray(doc_a[:36], dtype=np.int32)
    db = np.ascontiguousarray(doc_b[:22], dtype=np.int32)
    pa_doc = predictor.predict_doc_probs(da)
    pb_doc = predictor.predict_doc_probs(db)

    for order_docs, order_ref in (((da, db), (pa_doc, pb_doc)), ((db, da), (pb_doc, pa_doc))):
        predictor.reset_batch(2)
        max_len = max(len(order_docs[0]), len(order_docs[1]))
        for t in range(max_len):
            act = [s for s in (0, 1) if t < len(order_docs[s])]
            act_arr = np.asarray(act, dtype=np.int64)
            probs = predictor.step_predict_batch(act_arr)
            for pos_i, slot in enumerate(act):
                diff = float(np.max(np.abs(probs[pos_i].astype(np.float64) - order_ref[slot][t].astype(np.float64))))
                assert diff <= atol, f"Permuted slot={slot} t={t} max_abs_diff={diff:.3e} > {atol}"
            toks = np.asarray([order_docs[s][t] for s in act], dtype=np.int32)
            predictor.step_observe_batch(act_arr, toks)


def test_scale_4block_fd_jacobi_fp16_and_gpu_attn_parity() -> None:
    """Exact fp64 central FD (`<1e-6`) on all 4 Stage 6B blocks + Jacobi invariance + fp16 & GPU-attn parity."""
    rng = np.random.default_rng(20261127)
    vocab_bytes = [
        b"the ", b"of ", b"in ", b"and ", b"was ", b"were ",
        b". ", b", ", b"= ", b"\" ", b"cat ", b"dogs ",
        b"of the ", b"in the ", b", and ", b". the ", b"= = \n", b"the cat ",
    ]
    v = len(vocab_bytes)
    pmap = build_vocab_piece_map(vocab_bytes)
    assert pmap.n_shared_first >= 3 and pmap.n_shared_last >= 2

    docs = [
        np.array([16, 0, 10, 4, 12, 11, 14, 1, 17, 6, 9, 13, 10, 5, 7, 15, 11, 6], dtype=np.int32),
        np.array([17, 4, 13, 10, 14, 11, 5, 12, 10, 15, 0, 11, 4, 6, 16, 12, 10, 8], dtype=np.int32),
        np.array([2, 0, 11, 5, 14, 17, 4, 15, 10, 12, 11, 6, 9, 13, 17, 5, 6], dtype=np.int32),
    ]
    cfg = ACBLv2ScaleConfig(
        d_u=6, d_add=6, d_bilin=4, d_attn=3,
        n_lags=4, n_bilin_lags=3, w1=6, w2=10, d_k=4, top_k=3, rep_window=8,
        lam_v=1e-3, lam_u=1e-3, lam_q=1e-3, lam_ops=2e-3, lam_b=5e-4,
        doc_batch_tokens=28, gpu_chunk_tokens=10, attn_gpu_chunk_tokens=12, device="cpu",
    )
    model = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=vocab_bytes, name="scale_fd_test")
    model.tables = build_vocab_syntax_tables_v2(vocab_bytes, docs)
    # Verify streaming chunked-CSR SPPMI init matches ACBLv2Predictor._init_params to < 1e-12!
    ref_model = ACBLv2Predictor(cfg=cfg, vocab_bytes=vocab_bytes, name="ref_init")
    ref_model.tables = model.tables
    ref_model._init_params(docs, v, pmap)
    model._init_params(docs, v, pmap, sppmi_flush_tokens=16)
    assert float(np.max(np.abs(model.U_tok - ref_model.U_tok))) < 1e-12
    assert float(np.max(np.abs(model.b - ref_model.b))) < 1e-12
    model.V_tok = rng.standard_normal(model.V_tok.shape) * 0.25
    model.V_first = rng.standard_normal(model.V_first.shape) * 0.20
    model.V_last = rng.standard_normal(model.V_last.shape) * 0.20
    model.b = rng.standard_normal(model.b.shape) * 0.20
    model.U_tok = rng.standard_normal(model.U_tok.shape) * 0.30
    model.U_first = rng.standard_normal(model.U_first.shape) * 0.20
    model.U_last = rng.standard_normal(model.U_last.shape) * 0.20
    model.U_attn = model._fold_u_eff().copy()
    model.Q_tok = rng.standard_normal(model.Q_tok.shape) * 0.30
    model.Q_last = rng.standard_normal(model.Q_last.shape) * 0.20
    model._set_ops_from_flat(rng.standard_normal(model._pack_ops().shape) * 0.25)
    model._sync_readout_tensors()

    corpus = build_flat_corpus_v2(docs, model.tables, rep_window=cfg.rep_window)
    batches = _build_doc_batches(corpus.doc_starts, cfg.doc_batch_tokens)
    z_f64 = corpus.z_f16.astype(np.float64)

    # Verify banded Q @ K^T dual-band attention tensor matches Numba reference tightly across chunk/doc seams!
    u_t = torch.from_numpy(np.ascontiguousarray(model.U_attn, dtype=np.float32))
    u_k = torch.from_numpy(np.ascontiguousarray(_normalize_u_keys_f64(model.U_attn, cfg.d_k), dtype=np.float32))
    a_numba = compute_doc_batch_attn_v2_f32(
        corpus.tok_ids, corpus.doc_starts, model.U_attn,
        w1=cfg.w1, w2=cfg.w2, d_k=cfg.d_k, top_k=cfg.top_k, device="cpu",
    )
    for chk in (5, cfg.attn_gpu_chunk_tokens, 64):
        a_torch = compute_doc_batch_attn_v2_gpu_tensor(
            corpus.tok_ids, corpus.doc_starts, u_t, u_k,
            w1=cfg.w1, w2=cfg.w2, top_k=cfg.top_k, chunk_tokens=chk, tdtype=torch.float32,
        ).numpy()
        assert float(np.max(np.abs(a_torch - a_numba))) < 1e-5, (
            f"Banded Q@K^T (chunk={chk}) vs Numba attn mismatch: {np.max(np.abs(a_torch - a_numba)):.3e}"
        )

    a_f64 = a_numba.astype(np.float64)
    a_cache_f16 = model._build_a_cache_f16(corpus, batches)
    h_attn_f64 = (a_f64[:, 0, :] @ model.A[0]) + (a_f64[:, 1, :] @ model.A[1])
    h_attn_f16 = model._build_h_attn_f16(corpus, batches)
    h_attn_proj = model._project_h_attn_f16_from_a(a_cache_f16)
    assert float(np.max(np.abs(h_attn_f16.astype(np.float64) - h_attn_f64))) < 2e-3
    assert float(np.max(np.abs(h_attn_proj.astype(np.float64) - h_attn_f64))) < 3e-3

    # Note: gpu_chunk_tokens=10 splits 18-tok docs across multiple chunk seams -> tests GPU s_lag seam carry!
    eps = 1e-6
    lam_scale = 2.5
    for block_name in ("V", "Ops", "Ops_freeze_a", "Q", "U"):
        freeze_a = block_name == "Ops_freeze_a"
        b_real = "Ops" if freeze_a else block_name
        if b_real == "V":
            x_base = model._pack_v()
        elif b_real == "Ops":
            x_base = model._pack_ops_scale(freeze_a=freeze_a)
        elif b_real == "Q":
            x_base = model._pack_q()
        else:
            x_base = model._pack_u()

        kw_fd = dict(
            freeze_a=freeze_a,
            lam_scale=lam_scale,
            force_fp64=True,
            z_override_f64=z_f64,
            attn_override_f64=a_f64 if (b_real == "Ops" and not freeze_a) else None,
            h_attn_override_f64=h_attn_f64 if (freeze_a or b_real != "Ops") else None,
        )
        loss_raw, grad_an = model.scale_block_loss_and_grad(b_real, x_base, corpus, batches, **kw_fd)

        n_p = len(x_base)
        check_idx = np.arange(n_p) if n_p <= 420 else np.linspace(0, n_p - 1, 180, dtype=np.int64)
        g_fd = np.empty(len(check_idx), dtype=np.float64)
        for ci, idx in enumerate(check_idx):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[idx] += eps
            xm[idx] -= eps
            lp, _ = model.scale_block_loss_and_grad(b_real, xp, corpus, batches, **kw_fd)
            lm, _ = model.scale_block_loss_and_grad(b_real, xm, corpus, batches, **kw_fd)
            g_fd[ci] = (lp - lm) / (2.0 * eps)

        g_sub = grad_an[check_idx]
        vec_rel = float(np.linalg.norm(g_sub - g_fd)) / max(float(np.linalg.norm(g_sub)), 1e-12)
        assert vec_rel < 1e-6, f"Stage 6B Block {block_name} FD vec_rel={vec_rel:.3e} >= 1e-6"

        # Exact summed-frequency Jacobi invariance (< 1e-13) + preconditioned FD (< 1e-6)
        scale = model._compute_scale_precond(
            b_real, corpus, h_attn_f16, batches, lam_scale=lam_scale, freeze_a=freeze_a
        )
        x_tilde = x_base / scale
        loss_tilde, grad_tilde = model.scale_block_loss_and_grad(
            b_real, x_tilde, corpus, batches, precond_scale=scale, **kw_fd
        )
        assert abs(loss_tilde - loss_raw) < 1e-13

        pre_idx = np.linspace(0, n_p - 1, min(16, n_p), dtype=np.int64)
        g_t_fd = np.empty(len(pre_idx), dtype=np.float64)
        for ci, idx in enumerate(pre_idx):
            xtp = x_tilde.copy()
            xtm = x_tilde.copy()
            xtp[idx] += eps
            xtm[idx] -= eps
            lp, _ = model.scale_block_loss_and_grad(b_real, xtp, corpus, batches, precond_scale=scale, **kw_fd)
            lm, _ = model.scale_block_loss_and_grad(b_real, xtm, corpus, batches, precond_scale=scale, **kw_fd)
            g_t_fd[ci] = (lp - lm) / (2.0 * eps)
        gt_sub = grad_tilde[pre_idx]
        pre_rel = float(np.linalg.norm(gt_sub - g_t_fd)) / max(float(np.linalg.norm(gt_sub)), 1e-12)
        assert pre_rel < 1e-6, f"Stage 6B Block {block_name} precond FD rel={pre_rel:.3e} >= 1e-6"

    # Verify cached a_cache_f16 Block Ops matches uncached Block Ops tightly!
    x_ops = model._pack_ops_scale(freeze_a=False)
    l_ops_unc, g_ops_unc = model.scale_block_loss_and_grad("Ops", x_ops, corpus, batches, force_fp64=False)
    l_ops_c, g_ops_c = model.scale_block_loss_and_grad(
        "Ops", x_ops, corpus, batches, a_cache_f16=a_cache_f16, force_fp64=False
    )
    assert abs(l_ops_c - l_ops_unc) < 1e-3
    assert float(np.linalg.norm(g_ops_c - g_ops_unc)) / max(float(np.linalg.norm(g_ops_unc)), 1e-12) < 2e-3

    # Verify vectorized Block U fp16 D2H parity vs fp32 transfers!
    for bname, x_b in (("Ops", model._pack_ops()), ("U", model._pack_u()), ("V", model._pack_v())):
        l32, g32 = model.scale_block_loss_and_grad(
            bname, x_b, corpus, batches, h_attn_f16=None if bname == "Ops" else h_attn_f16,
            force_fp64=False, use_fp16_xfer_override=False,
        )
        l16, g16 = model.scale_block_loss_and_grad(
            bname, x_b, corpus, batches, h_attn_f16=None if bname == "Ops" else h_attn_f16,
            force_fp64=False, use_fp16_xfer_override=True,
        )
        assert abs(l16 - l32) < 1e-3, f"fp16 transfer loss drift in {bname}: {l16} vs {l32}"
        rel16 = float(np.linalg.norm(g16 - g32)) / max(float(np.linalg.norm(g32)), 1e-12)
        assert rel16 < 2e-3, f"fp16 transfer grad drift in {bname}: {rel16:.3e}"

    # Verify cached H_f16 Block V fast path matches streaming Block V
    x_v = model._pack_v()
    h_cache = model._build_h_cache_f16_from_hattn(corpus, h_attn_f16, batches)
    l_unc, g_unc = model.scale_block_loss_and_grad("V", x_v, corpus, batches, h_attn_f16=h_attn_f16)
    l_c, g_c = model.scale_block_loss_and_grad("V", x_v, corpus, batches, h_cache_f16=h_cache)
    assert abs(l_c - l_unc) < 1e-3
    assert float(np.linalg.norm(g_c - g_unc)) / max(float(np.linalg.norm(g_unc)), 1e-12) < 2e-3


def test_5expert_336param_combiner_and_s6bc_adapter_fd_fp64() -> None:
    """Verify exact fp64 central FD (`<1e-6`) on ALL 336 `s6b_b` params AND `s6b_c` adapter."""
    bpe, enc = _make_tiny_corpus(vocab_size=448, n_fit_docs=12)
    pmap = build_vocab_piece_map(bpe.vocab)
    assert pmap.n_shared_first > 0 and pmap.n_shared_last > 0
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLv2ScaleConfig.smoke("cpu")
    cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn = 8, 8, 4, 4
    cfg.stage_fracs = (1.0,)
    cfg.stage_maxiters = ((3, 3, 3, 4),)
    acbl = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=bpe.vocab)
    acbl.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab, piece_map=pmap)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=bpe.vocab)
    wkn.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    sa_idx = ReversedSuffixArrayIndex(enc.fit_docs, bpe.vocab_size)

    comb = ContextGated5ExpertCombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, sa_idx=sa_idx, vocab_bytes=bpe.vocab, piece_map=pmap, cfg=cfg
    )
    rng = np.random.default_rng(77)
    n, v = 24, bpe.vocab_size
    lp_s = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    lp_a = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    lp_w = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    g_all = rng.standard_normal((n, 28)) * 0.4
    g_all[:, 0] = 1.0
    y_all = rng.integers(0, v, size=n, dtype=np.int64)
    has_ind = np.ones(n, dtype=np.float64)
    has_ind[:2] = 0.0
    p_ind_y = rng.uniform(0.0, 0.25, size=n) * has_ind
    has_ig = np.ones(n, dtype=np.float64)
    has_ig[:5] = 0.0
    p_ig_y = rng.uniform(0.0, 0.4, size=n) * has_ig

    x0 = comb.W_gate.ravel() + rng.standard_normal(336) * 0.12
    _, g_an = comb.combiner_loss_and_grad(
        x0, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, p_ig_y, has_ig, force_fp64=True
    )
    eps = 1e-6
    g_fd = np.empty_like(x0)
    for idx in range(len(x0)):
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp_p, _ = comb.combiner_loss_and_grad(
            xp, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, p_ig_y, has_ig, force_fp64=True
        )
        lp_m, _ = comb.combiner_loss_and_grad(
            xm, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, p_ig_y, has_ig, force_fp64=True
        )
        g_fd[idx] = (lp_p - lp_m) / (2.0 * eps)
    rel_comb = float(np.linalg.norm(g_an - g_fd)) / max(float(np.linalg.norm(g_an)), 1e-12)
    assert rel_comb < 1e-6, f"5-expert 336-param FD rel={rel_comb:.3e} >= 1e-6"

    # Also verify s6b_c constituent-bias adapter FD (< 1e-6)
    adapter = ResidualOutputPolish5ExpertPredictor(combiner=comb, cfg=cfg)
    d_out = adapter.d_out
    n_p = d_out * d_out + v + adapter.n_sf + adapter.n_sl
    xa = rng.standard_normal(n_p) * 0.05
    h_all = rng.standard_normal((n, d_out)) * 0.5
    v_eff_t = torch.from_numpy(np.ascontiguousarray(acbl.V_eff)).to(dtype=torch.float64)
    v_eff_T = v_eff_t.t().contiguous()
    _, ga_an = adapter.adapter_loss_and_grad(xa, lp_s, h_all, y_all, v_eff_t, v_eff_T, 0.03, force_fp64=True)
    sample_idx = np.unique(
        np.concatenate(
            [
                np.linspace(0, d_out * d_out - 1, 12, dtype=np.int64),
                np.linspace(d_out * d_out, d_out * d_out + v - 1, 16, dtype=np.int64),
                np.arange(d_out * d_out + v, n_p, dtype=np.int64),
            ]
        )
    )
    ga_fd = np.empty(len(sample_idx), dtype=np.float64)
    for ci, idx in enumerate(sample_idx):
        xp = xa.copy()
        xm = xa.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp_p, _ = adapter.adapter_loss_and_grad(xp, lp_s, h_all, y_all, v_eff_t, v_eff_T, 0.03, force_fp64=True)
        lp_m, _ = adapter.adapter_loss_and_grad(xm, lp_s, h_all, y_all, v_eff_t, v_eff_T, 0.03, force_fp64=True)
        ga_fd[ci] = (lp_p - lp_m) / (2.0 * eps)
    rel_ad = float(np.linalg.norm(ga_an[sample_idx] - ga_fd)) / max(float(np.linalg.norm(ga_an[sample_idx])), 1e-12)
    assert rel_ad < 1e-6, f"s6b_c adapter FD rel={rel_ad:.3e} >= 1e-6"


def test_stage6b_zero_masks_in_head_parity_causality_and_roundtrip() -> None:
    """Verify `ig_len==0` zero-mask, `in_head`, `t=0,1` sum==1, `0.0` ULP parity, causality, & RT=PASS."""
    bpe, enc = _make_tiny_corpus(vocab_size=512, n_fit_docs=14)
    pmap = build_vocab_piece_map(bpe.vocab)
    dev_fit, dev_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLv2ScaleConfig.smoke("cpu")
    cfg.lam_v = cfg.lam_u = cfg.lam_q = cfg.lam_ops = 2e-3
    cfg.polish_lam_v_grid = (1e-3,)
    acbl = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=bpe.vocab)
    acbl.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab, piece_map=pmap)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=bpe.vocab)
    wkn.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    sa_idx = ReversedSuffixArrayIndex(enc.fit_docs, bpe.vocab_size)

    comb = ContextGated5ExpertCombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, sa_idx=sa_idx, vocab_bytes=bpe.vocab, piece_map=pmap, cfg=cfg
    )
    comb.fit(enc.fit_docs, dev_fit, bpe.vocab_size, dev_val_docs=dev_val)
    comb.fallback_mode = None

    # 1. Explicit `ig_len == 0` zero-mask assertion on g_t[24..27] even if L*>=7 / nonzero raw stats!
    dummy_p = np.full((2, bpe.vocab_size), 1.0 / bpe.vocab_size, dtype=np.float32)
    g_out = np.empty((2, 28), dtype=np.float64)
    _compute_5exp_gate_features_range(
        0, 2, dummy_p, dummy_p, dummy_p,
        np.array([1, 2], dtype=np.int8), np.array([10, 20], dtype=np.int16),
        np.array([0.2, 0.3], dtype=np.float64), np.array([0.1, 0.2], dtype=np.float64),
        np.zeros((2, 6), dtype=np.float64),
        np.array([0, 3], dtype=np.int32),           # row 0 has ig_len == 0, row 1 has ig_len == 3!
        np.array([12, 12], dtype=np.int32),         # both have L*=12
        np.array([50.0, 50.0], dtype=np.float64),
        np.array([0.8, 0.8], dtype=np.float64),
        g_out,
    )
    assert np.all(g_out[0, 24:28] == 0.0), f"Expected g[24..27] == 0 when ig_len==0, got {g_out[0, 24:28]}"
    assert g_out[1, 24] == 1.0 and g_out[1, 25] > 0.0 and g_out[1, 26] > 0.0 and g_out[1, 27] == 0.8

    # 2. Verify `in_head` open/close fix inside 5-expert combiner
    hd_vocab = [b". \n \n = = ", b"Title ", b"= = \n \n ", b"Body ", b"= = \n \n The "]
    hd_comb = ContextGated5ExpertCombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, sa_idx=sa_idx,
        vocab_bytes=hd_vocab, piece_map=build_vocab_piece_map(hd_vocab), cfg=cfg,
    )
    hd_flags = hd_comb._doc_ctx_flags(np.array([0, 1, 2, 3, 0, 1, 4, 3], dtype=np.int32))
    assert hd_flags[0, 2] == 0.0 and hd_flags[1, 2] == 1.0 and hd_flags[3, 2] == 0.0
    assert hd_flags[5, 2] == 1.0 and hd_flags[7, 2] == 0.0

    # 3. Causality + t=0,1 exact sum==1.0 + 0.0 ULP batch==stream & uneven/permuted parity + RT=PASS
    for pred in (acbl, comb):
        p_doc = pred.predict_doc_probs(enc.gate_docs[0])
        assert np.all(np.isfinite(p_doc)) and np.all(p_doc > 0.0)
        assert abs(float(p_doc[0].sum()) - 1.0) <= 1e-5
        assert abs(float(p_doc[1].sum()) - 1.0) <= 1e-5
        verify_causality(pred, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
        verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
        _assert_permuted_parity(pred, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
        rt = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], pred, bpe, verify_probe_docs=1)
        assert rt.passed is True and rt.probe_max_abs_diff == 0.0

    adapter = ResidualOutputPolish5ExpertPredictor(combiner=comb, cfg=cfg)
    adapter.fit(enc.fit_docs, dev_fit, bpe.vocab_size, dev_val_docs=dev_val)
    if adapter.is_noop:
        rng = np.random.default_rng(88)
        adapter.M_res = rng.standard_normal((cfg.d_out, cfg.d_out)) * 0.02
        adapter.db_tok = rng.standard_normal(bpe.vocab_size) * 0.02
        adapter.db_first = rng.standard_normal(adapter.n_sf) * 0.02
        adapter.db_last = rng.standard_normal(adapter.n_sl) * 0.02
        adapter.is_noop = False
        adapter._sync_adapter_tensors()
    verify_causality(adapter, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(adapter, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(adapter, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_c = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], adapter, bpe, verify_probe_docs=1)
    assert rt_c.passed is True and rt_c.probe_max_abs_diff == 0.0

    with mock.patch("abacus_v2.acbl_v2.use_f64_inference", return_value=False), mock.patch(
        "abacus_v2.acbl_v2_scale.use_f64_inference", return_value=False
    ):
        verify_batch_stream_equiv(acbl, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)
        verify_batch_stream_equiv(comb, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)
        verify_batch_stream_equiv(adapter, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)


def test_step6b_zero_autograd_zero_sgd_zero_nn_static_audit() -> None:
    """AST static audit: ZERO autograd, backprop, SGD/Adam, nn.Module, scatter_add_, or val/test reads."""
    root = Path(__file__).resolve().parent.parent
    forbidden_attrs = {"backward", "autograd", "optim", "Module", "Linear", "index_add_", "scatter_add_"}
    forbidden_strings = ("wiki.valid.tokens", "wiki.test.tokens", "enwik8")

    for fname in ("acbl_v2_scale.py", "run_step6b.py"):
        src = (root / fname).read_text(encoding="utf-8")
        for bad_s in forbidden_strings:
            assert bad_s not in src, f"Forbidden eval reference {bad_s!r} in {fname}"
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute .{node.attr} in {fname}:{node.lineno}")
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "torch.optim" not in mod and "torch.autograd" not in mod
                for alias in node.names:
                    assert alias.name not in ("Module", "Linear", "SGD", "Adam", "AdamW")


def test_run_step6b_smoke_end_to_end(tmp_path: Path) -> None:
    """End-to-end `run_step6b.py --mode smoke --device cpu --no-resume` -> all arms RT=PASS & all 5 dedup views!"""
    out_dir = tmp_path / "step6b_smoke"
    rc = run_step6b_main(
        [
            "--mode", "smoke",
            "--data-dir", str(tmp_path / "no_external_data"),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--no-resume",
        ]
    )
    assert rc == 0
    results_path = out_dir / "results.json"
    summary_path = out_dir / "summary.md"
    assert results_path.is_file() and summary_path.is_file()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    sp_data = data["splits"]["smoke"]
    arms = sp_data["arms"]
    expected_views = ("raw_all", "clean_fit_dedup", "strict_fit_dedup", "trim_top10_overlap", "trim_top20_overlap")
    for arm_name in ("s2_b_sparse", "s6b_a_acbl_v2_stand", "s6b_b_acbl_v2_gated", "s6b_c_acbl_v2_polish"):
        assert arm_name in arms, f"Missing Stage 6B arm {arm_name}"
        assert arms[arm_name]["passed_round_trip"] is True
        assert arms[arm_name]["probe_max_abs_diff"] == 0.0
        cg = arms[arm_name].get("clean_gate_metrics") or {}
        for view in expected_views:
            assert view in cg and "ws_ppl" in cg[view], f"Missing dedup view {view} on {arm_name}"
    kbs = sp_data["kill_bars"]
    assert "bar_s6b_500m_clean_ws_ppl" in kbs and "bar6_readiness_gate" in kbs
    assert kbs["bar_s6b_500m_clean_ws_ppl"]["passed_round_trip"] is True
    assert kbs["bar_s6b_500m_clean_ws_ppl"]["probe_max_abs_diff"] == 0.0
    assert (out_dir / "artifacts" / "smoke" / "fit_overlap_manifest.json").is_file()
    ckpt_smoke = out_dir / "checkpoints" / "smoke"
    weights_p = ckpt_smoke / "s6b_a_weights.npz"
    assert weights_p.is_file()
    assert (ckpt_smoke / "s6b_a_stage0_weights.npz").is_file()
    assert (ckpt_smoke / "s6b_a_stage1_weights.npz").is_file()
    assert (ckpt_smoke / "s6b_a_stage2_weights.npz").is_file()

    # Verify `--resume` cleanly reloads `s6b_a_weights.npz` & checkpoints with exact bit-identical outputs!
    rc2 = run_step6b_main(
        [
            "--mode", "smoke",
            "--data-dir", str(tmp_path / "no_external_data"),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--resume",
        ]
    )
    assert rc2 == 0
    data2 = json.loads(results_path.read_text(encoding="utf-8"))
    for arm_name in ("s2_b_sparse", "s6b_a_acbl_v2_stand", "s6b_b_acbl_v2_gated", "s6b_c_acbl_v2_polish"):
        assert data2["splits"]["smoke"]["arms"][arm_name]["archive_sha256"] == arms[arm_name]["archive_sha256"]


def test_mid_stage_resume_after_stage1_is_bit_identical(tmp_path: Path) -> None:
    """Mid-stage preemption right after stage1 (`s6b_a_stage1_weights.npz`) resumes to bit-identical final weights!"""
    bpe, enc = _make_tiny_corpus(vocab_size=512, n_fit_docs=12)
    pmap = build_vocab_piece_map(bpe.vocab)
    assert pmap.n_shared_first > 0 and pmap.n_shared_last > 0
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLv2ScaleConfig.smoke(device="cpu")
    cfg.d_u = 12
    cfg.d_add = 12
    cfg.d_bilin = 6
    cfg.d_attn = 4
    cfg.stage_fracs = (0.5, 1.0)
    cfg.stage_maxiters = ((3, 3, 3, 4), (3, 3, 3, 4))
    cfg.sweep0_v_maxiter = 4
    cfg.final_v_polish_maxiter = 3

    ckpt_dir = tmp_path / "stage_ckpts"
    m_full = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=bpe.vocab, name="full_run")
    m_full.fit(
        enc.fit_docs, dev_fit, bpe.vocab_size,
        vocab_bytes=bpe.vocab, piece_map=pmap, stage_ckpt_dir=ckpt_dir, resume=False,
    )
    assert (ckpt_dir / "s6b_a_stage0_weights.npz").is_file()
    assert (ckpt_dir / "s6b_a_stage1_weights.npz").is_file()
    assert (ckpt_dir / "s6b_a_stage2_weights.npz").is_file()

    # Simulate preemption right after stage1 by deleting stage2 checkpoint and resuming from stage1!
    (ckpt_dir / "s6b_a_stage2_weights.npz").unlink()
    m_res = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=bpe.vocab, name="resumed_from_s1")
    m_res.fit(
        enc.fit_docs, dev_fit, bpe.vocab_size,
        vocab_bytes=bpe.vocab, piece_map=pmap, stage_ckpt_dir=ckpt_dir, resume=True,
    )

    snap_full = m_full._snapshot_state()
    snap_res = m_res._snapshot_state()
    for k in snap_full:
        assert snap_full[k].shape == snap_res[k].shape
        if snap_full[k].size == 0:
            continue
        diff = float(np.max(np.abs(snap_full[k] - snap_res[k])))
        assert diff == 0.0, f"Mid-stage resume weight drift on {k}: max_abs_diff={diff:.3e}"
    p_full = m_full.predict_doc_probs(enc.gate_docs[0])
    p_res = m_res.predict_doc_probs(enc.gate_docs[0])
    assert float(np.max(np.abs(p_full.astype(np.float64) - p_res.astype(np.float64)))) == 0.0

    # Also verify Stage 3 `freeze_a=True` execution path end-to-end when `a_cache_avail_ram_frac=0.0`!
    cfg_fa = ACBLv2ScaleConfig.smoke(device="cpu")
    cfg_fa.d_u = 12
    cfg_fa.d_add = 12
    cfg_fa.d_bilin = 6
    cfg_fa.d_attn = 4
    cfg_fa.stage_fracs = (0.5, 1.0)
    cfg_fa.stage_maxiters = ((2, 2, 2, 3), (2, 2, 2, 3))
    cfg_fa.sweep0_v_maxiter = 3
    cfg_fa.final_v_polish_maxiter = 2
    cfg_fa.a_cache_avail_ram_frac = 0.0  # Forces freeze_a=True on stage 2!
    m_fa = ACBLv2ScalePredictor(cfg=cfg_fa, vocab_bytes=bpe.vocab, name="freeze_a_e2e")
    m_fa.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab, piece_map=pmap)
    assert m_fa.fit_diagnostics["stages"][1]["freeze_a"] is True
    verify_batch_stream_equiv(m_fa, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)
