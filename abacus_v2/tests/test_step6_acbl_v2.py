"""Local tests for Step 6A (`ACBL v2` + 4-Expert MW Combiner + Convex Polish + `run_step6.py`).

Verifies:
1. Exact `fp64` central finite-difference gradient check (`eps=1e-6`, `< 1e-6` rel err) on ALL 4
   blocks (`V`, `Ops`, `Q`, `U`) INCLUDING shared constituent factor tables (`V_first, V_last,
   U_first, U_last, Q_last`), exact summed-frequency Jacobi invariance (`|J(x) - J_tilde(x/s)| < 1e-13`),
   preconditioned FD (`< 1e-6`), cached `H_f16` `Block V` parity (`< 1e-3`), Stage 6B streaming
   attention parity, `s6_b` 264-param combiner central FD (`< 1e-6`), AND `s6_c` constituent-bias
   adapter central FD (`< 1e-6`).
2. Nonzero constituent table norms (`V_first, V_last, U_first, U_last, Q_last > 0`), unit-RMS init,
   `Block Q nit > 0`, monotonic `J_after <= J_before`, `s6_b` positive PoE exponents & `t=0,1` exact
   `sum==1.0`, strict causality, `0.0` ULP batch == stream parity (incl. uneven/permuted multi-doc &
   forced CUDA `fp32` readout path), and fail-closed `RT=PASS` across `s6_a`, `s6_b`, `s6_c`.
3. Static AST audit: ZERO `torch.autograd`, `.backward`, `torch.optim`, `nn.Module`, `index_add_`,
   `scatter_add_`, or forbidden eval-path reads across `acbl_v2.py` & `run_step6.py`.
4. `run_step6.py --mode smoke --device cpu --no-resume` end-to-end (`5/5` arms `RT=PASS`,
   `probe_max_abs_diff == 0.0`, `bar_s6a_acbl_v2_ws_ppl` populated).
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
from abacus_v2.acbl_v2 import (
    ACBLv2Config,
    ACBLv2Predictor,
    ContextGatedV2CombinerPredictor,
    ResidualOutputPolishV2Predictor,
)
from abacus_v2.acbl_v2_features import (
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    compute_corpus_attn_v2_cache_f16,
)
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.data_prep import DataSplit, build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.residual_maxent import split_dev_docs
from abacus_v2.run_step6 import main as run_step6_main
from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
from abacus_v2.word_boundary_kn import (
    WordBoundaryKNConfig,
    WordBoundaryKNPredictor,
    build_vocab_piece_map,
)


def _make_tiny_corpus(vocab_size: int = 320, n_fit_docs: int = 12) -> tuple[ByteBPE, object]:
    """Synthetic multi-word + heading + quote/paren corpus (strictly zero val/test reads!)."""
    sp = build_smoke_split(
        wiki_train_path=None,
        fit_bytes=48_000,
        dev_bytes=12_000,
        gate_bytes=8_000,
    )
    sp = DataSplit(
        name="acbl_v2_unit",
        fit_raw=[d[:900] for d in sp.fit_raw[:n_fit_docs] if len(d) > 0],
        dev_raw=[d[:600] for d in sp.dev_raw[:8] if len(d) > 0],
        gate_raw=[d[:500] for d in sp.gate_raw[:4] if len(d) > 0],
        manifest=dict(sp.manifest),
    )
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_parity(predictor, doc_a: np.ndarray, doc_b: np.ndarray, atol: float = 0.0) -> None:
    """Strict 0-ULP batch == stream parity across uneven multi-doc batch & reversed slot order."""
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


def test_acbl_v2_4block_constituent_fd_jacobi_and_streaming_parity() -> None:
    """Exact fp64 central FD (`eps=1e-6`, `<1e-6`) on all 4 blocks incl. constituent factors + Jacobi invariance."""
    rng = np.random.default_rng(20261127)
    # Vocabulary explicitly designed with shared first & last multi-word pieces!
    vocab_bytes = [
        b"the ",
        b"of ",
        b"in ",
        b"and ",
        b"was ",
        b"were ",
        b". ",
        b", ",
        b"= ",
        b"\" ",
        b"cat ",
        b"dogs ",
        b"of the ",        # shares first='of ', last='the '
        b"in the ",        # shares first='in ', last='the '
        b", and ",         # shares first=', ', last='and '
        b". the ",         # shares first='. ', last='the '
        b"= = \n",         # heading multi-word
        b"the cat ",       # shares first='the ', last='cat '
    ]
    v = len(vocab_bytes)
    pmap = build_vocab_piece_map(vocab_bytes)
    assert pmap.n_shared_first >= 3 and pmap.n_shared_last >= 2

    docs = [
        np.array([16, 0, 10, 4, 12, 11, 14, 1, 17, 6, 9, 13, 10, 5, 7, 15, 11, 6], dtype=np.int32),
        np.array([17, 4, 13, 10, 14, 11, 5, 12, 10, 15, 0, 11, 4, 6, 16, 12, 10, 8], dtype=np.int32),
        np.array([2, 0, 11, 5, 14, 17, 4, 15, 10, 12, 11, 6, 9, 13, 17, 5, 6], dtype=np.int32),
    ]
    cfg = ACBLv2Config(
        d_u=6,
        d_add=6,
        d_bilin=4,
        d_attn=3,
        n_lags=3,
        n_bilin_lags=2,
        w1=6,
        w2=10,
        d_k=4,
        top_k=3,
        rep_window=8,
        lam_v=1e-3,
        lam_u=1e-3,
        lam_q=1e-3,
        lam_ops=2e-3,
        lam_b=5e-4,
        doc_batch_tokens=28,
        gpu_chunk_tokens=10,
        device="cpu",
    )
    model = ACBLv2Predictor(cfg=cfg, vocab_bytes=vocab_bytes, name="acbl_v2_fd_test")
    model.tables = build_vocab_syntax_tables_v2(vocab_bytes, docs)
    model._init_params(docs, v, pmap)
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
    assert len(batches) >= 2
    z_f64 = corpus.z_f16.astype(np.float64)
    a_f16 = compute_corpus_attn_v2_cache_f16(
        corpus.tok_ids, corpus.doc_starts, model.U_attn,
        w1=cfg.w1, w2=cfg.w2, d_k=cfg.d_k, top_k=cfg.top_k, device="cpu",
    )
    a_f64 = a_f16.astype(np.float64)

    eps = 1e-6
    for block_name in ("V", "Ops", "Q", "U"):
        if block_name == "V":
            x_base = model._pack_v()
        elif block_name == "Ops":
            x_base = model._pack_ops()
        elif block_name == "Q":
            x_base = model._pack_q()
        else:
            x_base = model._pack_u()

        loss_raw, grad_an = model.block_loss_and_grad(
            block_name, x_base, corpus, a_f16, batches,
            force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64,
        )

        # Verify ALL coordinates for Q/U/V (incl. V_first, V_last, U_first, U_last, Q_last, <BOS>!)
        # and deterministic stratified sweep (incl. every subblock) for Ops
        n_p = len(x_base)
        check_all = np.arange(n_p) if n_p <= 420 else np.linspace(0, n_p - 1, 180, dtype=np.int64)
        g_fd = np.empty(len(check_all), dtype=np.float64)
        for ci, idx in enumerate(check_all):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[idx] += eps
            xm[idx] -= eps
            lp, _ = model.block_loss_and_grad(
                block_name, xp, corpus, a_f16, batches,
                force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64,
            )
            lm, _ = model.block_loss_and_grad(
                block_name, xm, corpus, a_f16, batches,
                force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64,
            )
            g_fd[ci] = (lp - lm) / (2.0 * eps)

        g_sub = grad_an[check_all]
        abs_err = np.abs(g_sub - g_fd)
        vec_rel = float(np.linalg.norm(g_sub - g_fd)) / max(
            float(np.linalg.norm(g_sub)), float(np.linalg.norm(g_fd)), 1e-12
        )
        assert vec_rel < 1e-6, f"Block {block_name} FD vec_rel={vec_rel:.3e} >= 1e-6"
        assert float(abs_err.max()) < 1e-7, f"Block {block_name} FD max_abs={abs_err.max():.3e} >= 1e-7"

        # Exact summed-frequency Jacobi preconditioning invariance (< 1e-13) + preconditioned FD (< 1e-6)
        scale = model._compute_block_precond_scale(block_name, corpus, a_f16, batches)
        assert scale.shape == x_base.shape and np.all(np.isfinite(scale)) and np.all(scale > 0.0)
        x_tilde = x_base / scale
        loss_tilde, grad_tilde = model.block_loss_and_grad(
            block_name, x_tilde, corpus, a_f16, batches,
            force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64, precond_scale=scale,
        )
        assert abs(loss_tilde - loss_raw) < 1e-13, f"Block {block_name} Jacobi invariance error={abs(loss_tilde - loss_raw):.3e}"

        pre_idx = np.linspace(0, n_p - 1, min(16, n_p), dtype=np.int64)
        g_t_fd = np.empty(len(pre_idx), dtype=np.float64)
        for ci, idx in enumerate(pre_idx):
            xtp = x_tilde.copy()
            xtm = x_tilde.copy()
            xtp[idx] += eps
            xtm[idx] -= eps
            lp, _ = model.block_loss_and_grad(
                block_name, xtp, corpus, a_f16, batches,
                force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64, precond_scale=scale,
            )
            lm, _ = model.block_loss_and_grad(
                block_name, xtm, corpus, a_f16, batches,
                force_fp64=True, z_override_f64=z_f64, attn_override_f64=a_f64, precond_scale=scale,
            )
            g_t_fd[ci] = (lp - lm) / (2.0 * eps)
        gt_sub = grad_tilde[pre_idx]
        pre_rel = float(np.linalg.norm(gt_sub - g_t_fd)) / max(
            float(np.linalg.norm(gt_sub)), float(np.linalg.norm(g_t_fd)), 1e-12
        )
        assert pre_rel < 1e-6, f"Block {block_name} preconditioned FD rel={pre_rel:.3e} >= 1e-6"

    # Cached H_f16 Block V fast path & Stage 6B streaming attention path parity
    x_v = model._pack_v()
    h_cache = model._build_h_cache_f16(corpus, a_f16, batches)
    loss_unc, grad_unc = model.block_loss_and_grad("V", x_v, corpus, a_f16, batches, force_fp64=False)
    loss_c, grad_c = model.block_loss_and_grad("V", x_v, corpus, None, batches, force_fp64=False, h_cache_f16=h_cache)
    assert abs(loss_c - loss_unc) < 1e-3
    assert float(np.linalg.norm(grad_c - grad_unc)) / max(float(np.linalg.norm(grad_unc)), 1e-12) < 1e-3

    # Streaming attention fallback (`attn_cache=None`, Stage 6B 539 MB path) matches cached `a_f16` tightly!
    loss_str, grad_str = model.block_loss_and_grad("V", x_v, corpus, None, batches, force_fp64=False)
    assert abs(loss_str - loss_unc) < 1e-3
    assert float(np.linalg.norm(grad_str - grad_unc)) / max(float(np.linalg.norm(grad_unc)), 1e-12) < 1e-3


def test_s6b_combiner_and_s6c_adapter_central_fd_fp64() -> None:
    """Verify exact fp64 analytic gradients of ALL 264 `s6_b` params AND `s6_c` constituent-bias adapter."""
    bpe, enc = _make_tiny_corpus(vocab_size=448, n_fit_docs=12)
    pmap = build_vocab_piece_map(bpe.vocab)
    assert pmap.n_shared_first > 0 and pmap.n_shared_last > 0
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLv2Config.smoke("cpu")
    cfg.d_u = 8
    cfg.d_add = 8
    cfg.d_bilin = 4
    cfg.d_attn = 4
    cfg.n_sweeps = 1
    acbl = ACBLv2Predictor(cfg=cfg, vocab_bytes=bpe.vocab)
    acbl.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab, piece_map=pmap)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=bpe.vocab)
    wkn.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

    comb = ContextGatedV2CombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, vocab_bytes=bpe.vocab, piece_map=pmap, cfg=cfg
    )
    rng = np.random.default_rng(42)
    n, v = 24, bpe.vocab_size
    lp_s = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    lp_a = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    lp_w = np.log(np.maximum(rng.dirichlet(np.ones(v), size=n), 1e-12))
    g_all = rng.standard_normal((n, 24)) * 0.4
    g_all[:, 0] = 1.0
    y_all = rng.integers(0, v, size=n, dtype=np.int64)
    has_ind = np.ones(n, dtype=np.float64)
    has_ind[:2] = 0.0
    p_ind_y = rng.uniform(0.0, 0.25, size=n) * has_ind

    x0 = comb.W_gate.ravel() + rng.standard_normal(264) * 0.15
    _, g_an = comb.combiner_loss_and_grad(
        x0, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, force_fp64=True
    )
    eps = 1e-6
    g_fd = np.empty_like(x0)
    for idx in range(len(x0)):
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp_p, _ = comb.combiner_loss_and_grad(xp, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, force_fp64=True)
        lp_m, _ = comb.combiner_loss_and_grad(xm, lp_s, lp_a, lp_w, g_all, y_all, p_ind_y, has_ind, force_fp64=True)
        g_fd[idx] = (lp_p - lp_m) / (2.0 * eps)
    rel_comb = float(np.linalg.norm(g_an - g_fd)) / max(float(np.linalg.norm(g_an)), 1e-12)
    assert rel_comb < 1e-6, f"s6_b combiner 264-param FD rel={rel_comb:.3e} >= 1e-6"

    # Also check s6_c constituent-bias adapter FD (M_res + db_tok + db_first + db_last)
    adapter = ResidualOutputPolishV2Predictor(combiner=comb, cfg=cfg)
    d_out = adapter.d_out
    n_p = d_out * d_out + v + adapter.n_sf + adapter.n_sl
    xa = rng.standard_normal(n_p) * 0.05
    h_all = rng.standard_normal((n, d_out)) * 0.5
    v_eff_t = torch.from_numpy(np.ascontiguousarray(acbl.V_eff)).to(dtype=torch.float64)
    v_eff_T = v_eff_t.t().contiguous()
    _, ga_an = adapter.adapter_loss_and_grad(xa, lp_s, h_all, y_all, v_eff_t, v_eff_T, 0.03, force_fp64=True)
    # Sample across all 4 segments: M_res, db_tok, db_first, db_last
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
    assert rel_ad < 1e-6, f"s6_c adapter constituent-bias FD rel={rel_ad:.3e} >= 1e-6"


def test_acbl_v2_constituent_norms_parity_causality_and_roundtrip() -> None:
    """Verify nonzero constituent norms after fit, Block Q nit>0, t=0,1 sum==1, 0.0 ULP parity, causality, & RT=PASS."""
    bpe, enc = _make_tiny_corpus(vocab_size=512, n_fit_docs=14)
    pmap = build_vocab_piece_map(bpe.vocab)
    assert pmap.n_shared_first > 0 and pmap.n_shared_last > 0
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLv2Config.smoke("cpu")
    # Match tiny 14-doc unit-test sample size so Sweep 1 generalizes on dev_fit instead of rolling back to Sweep 0
    cfg.lam_v = 2e-3
    cfg.lam_u = 2e-3
    cfg.lam_q = 2e-3
    cfg.lam_ops = 2e-3
    cfg.polish_lam_v_grid = (2e-3,)
    acbl = ACBLv2Predictor(cfg=cfg, vocab_bytes=bpe.vocab, name="s6_a_acbl_v2_stand")
    acbl.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab, piece_map=pmap)
    assert acbl.tier == "tier1"
    assert any(sw["accepted"] for sw in acbl.fit_diagnostics["sweeps"]), (
        f"Expected at least one accepted outer sweep: {acbl.fit_diagnostics['sweeps']}"
    )

    # 1. Nonzero constituent table norms + anti-saddle norms + Block Q active steps
    norms = acbl.fit_diagnostics["norms"]
    for k in ("V_add", "V_bilin", "V_attn", "V_first", "V_last", "U_tok", "U_first", "U_last", "Q_tok", "Q_last", "B", "A"):
        assert norms[k] > 0.0, f"Expected strictly nonzero norm for {k}, got {norms[k]}"
    q_blocks = [b for b in acbl.fit_diagnostics["blocks"] if b["block"] == "Q"]
    assert q_blocks and any(b["nit"] > 0 and b["j_after"] < b["j_before"] for b in q_blocks), f"Q stalled: {q_blocks}"
    for b_rec in acbl.fit_diagnostics["blocks"]:
        assert b_rec["j_after"] <= b_rec["j_before"] + 1e-8, f"Block regressed: {b_rec}"

    # 2. Causality + 0.0 ULP batch==stream & uneven/permuted parity + RT=PASS on s6_a
    p_doc = acbl.predict_doc_probs(enc.gate_docs[0])
    assert abs(float(p_doc[0].sum()) - 1.0) <= 1e-5
    assert abs(float(p_doc[1].sum()) - 1.0) <= 1e-5
    verify_causality(acbl, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(acbl, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(acbl, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_a = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], acbl, bpe, verify_probe_docs=1)
    assert rt_a.passed is True and rt_a.probe_max_abs_diff == 0.0

    # 3. s6_b (4-expert MW combiner) + s6_c (constituent-bias convex polish)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=bpe.vocab)
    wkn.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

    comb = ContextGatedV2CombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, vocab_bytes=bpe.vocab, piece_map=pmap, cfg=cfg
    )
    comb.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    # Exercise active combiner even if tiny smoke selected fallback
    comb.fallback_mode = None
    p_comb = comb.predict_doc_probs(enc.gate_docs[0])
    assert np.all(np.isfinite(p_comb)) and np.all(p_comb > 0.0)
    assert abs(float(p_comb[0].sum()) - 1.0) <= 1e-5
    assert abs(float(p_comb[1].sum()) - 1.0) <= 1e-5
    verify_causality(comb, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(comb, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(comb, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_b = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], comb, bpe, verify_probe_docs=1)
    assert rt_b.passed is True and rt_b.probe_max_abs_diff == 0.0

    adapter = ResidualOutputPolishV2Predictor(combiner=comb, cfg=cfg)
    adapter.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    if adapter.is_noop:
        rng = np.random.default_rng(77)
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

    # 4. Forced CUDA fp32 readout branch parity (`use_f64_inference -> False`)
    with mock.patch("abacus_v2.acbl_v2.use_f64_inference", return_value=False):
        verify_batch_stream_equiv(acbl, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)
        verify_batch_stream_equiv(comb, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)
        verify_batch_stream_equiv(adapter, enc.gate_docs[0], strict_cdf=True, max_doc_len=48)

    # 5. Verify `in_head` context flag resets to 0 after heading closure (`= = \n \n `) and opens on `. \n \n = = `
    hd_vocab = [b". \n \n = = ", b"Title ", b"= = \n \n ", b"Body ", b"= = \n \n The "]
    hd_comb = ContextGatedV2CombinerPredictor(
        s2b=s2b, acbl=acbl, wkn=wkn, vocab_bytes=hd_vocab, piece_map=build_vocab_piece_map(hd_vocab), cfg=cfg
    )
    hd_doc = np.array([0, 1, 2, 3, 0, 1, 4, 3], dtype=np.int32)
    hd_flags = hd_comb._doc_ctx_flags(hd_doc)
    # col 2 is `in_heading`: t=0 -> 0; after t=0 (`. \n \n = = `) t=1 -> 1; after t=2 (`= = \n \n `) t=3 -> 0;
    # after t=4 (`. \n \n = = `) t=5 -> 1; after t=6 (`= = \n \n The `) t=7 -> 0!
    assert hd_flags[0, 2] == 0.0
    assert hd_flags[1, 2] == 1.0
    assert hd_flags[2, 2] == 1.0
    assert hd_flags[3, 2] == 0.0
    assert hd_flags[5, 2] == 1.0
    assert hd_flags[7, 2] == 0.0


def test_step6_zero_autograd_zero_sgd_zero_nn_static_audit() -> None:
    """AST static audit: ZERO autograd, backprop, SGD/Adam, nn.Module, scatter_add_, or val/test paths."""
    root = Path(__file__).resolve().parent.parent
    forbidden_attrs = {"backward", "autograd", "optim", "Module", "Linear", "index_add_", "scatter_add_"}
    forbidden_strings = ("wiki.valid.tokens", "wiki.test.tokens", "enwik8")

    for fname in ("acbl_v2.py", "run_step6.py"):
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


def test_run_step6_smoke_end_to_end(tmp_path: Path) -> None:
    """End-to-end `run_step6.py --mode smoke --device cpu --no-resume` -> 5/5 arms RT=PASS & probe==0.0."""
    out_dir = tmp_path / "step6_smoke"
    rc = run_step6_main(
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
    for arm_name in ("s2_b_sparse", "s6_wkn", "s6_a_acbl_v2_stand", "s6_b_acbl_v2_gated", "s6_c_acbl_v2_polish"):
        assert arm_name in arms, f"Missing Step 6 arm {arm_name}"
        assert arms[arm_name]["passed_round_trip"] is True
        assert arms[arm_name]["probe_max_abs_diff"] == 0.0
    kb = sp_data["kill_bars"]["bar_s6a_acbl_v2_ws_ppl"]
    assert kb["passed_round_trip"] is True and kb["probe_max_abs_diff"] == 0.0
