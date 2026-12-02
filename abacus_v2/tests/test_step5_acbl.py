"""Unit, finite-difference, anti-saddle, parity, causality, AST, and end-to-end tests for Step 5 (`ACBL`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from abacus_v2 import dasan as dasan_mod
from abacus_v2.acbl import (
    ACBLConfig,
    ACBLPredictor,
    ContextGatedCombinerPredictor,
    ResidualOutputPolishPredictor,
    _build_doc_batches,
)
from abacus_v2.acbl_features import (
    build_flat_corpus,
    build_vocab_syntax_tables,
    compute_corpus_attn_cache_f16,
)
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.residual_maxent import split_dev_docs
from abacus_v2.run_step5 import main as run_step5_main
from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig


def _make_tiny_corpus(vocab_size: int = 320, n_fit_docs: int = 12):
    sp = build_smoke_split(wiki_train_path=None, fit_bytes=36_000, dev_bytes=8_000, gate_bytes=6_000)
    sp.fit_raw = [d[:1200] for d in sp.fit_raw[:n_fit_docs]]
    sp.dev_raw = [d[:600] for d in sp.dev_raw[:6]]
    sp.gate_raw = [d[:480] for d in sp.gate_raw[:3]]
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_parity(pred, doc0: np.ndarray, doc1: np.ndarray, *, atol: float = 0.0) -> None:
    p0_ref = pred.predict_doc_probs(doc0)
    p1_ref = pred.predict_doc_probs(doc1)
    n0, n1 = min(len(doc0), 48), min(len(doc1), 40)

    pred.reset_batch(2)
    max_diff = 0.0
    for t in range(max(n0, n1)):
        act = []
        toks = []
        if t < n1:
            act.append(1)
            toks.append(int(doc1[t]))
        if t < n0:
            act.append(0)
            toks.append(int(doc0[t]))
        act_arr = np.asarray(act, dtype=np.int32)
        p_step = pred.step_predict_batch(act_arr)
        for bi, slot in enumerate(act):
            ref = p0_ref[t] if slot == 0 else p1_ref[t]
            max_diff = max(max_diff, float(np.max(np.abs(p_step[bi] - ref))))
        pred.step_observe_batch(act_arr, np.asarray(toks, dtype=np.int32))
    assert max_diff <= atol, f"Permuted batch vs doc parity failed: max_diff={max_diff:.3e} > {atol}"


def test_acbl_4block_central_finite_difference_gradients_fp64() -> None:
    """Verify exact analytic gradients on ALL 4 convex blocks (`V`, `Ops`, `Q`, `U`) match central FD `< 1e-6`."""
    rng = np.random.default_rng(20261125)
    v = 18
    # Craft vocab bytes containing sentence ends (`.`, `\n`), quotes, parens, headings, and normal words!
    vocab_bytes = [
        b". ",
        b"\n",
        b"\" ",
        b"( ",
        b") ",
        b"= = ",
        b"the ",
        b"cat ",
        b"sat ",
        b"on ",
        b"mat ",
        b"was ",
        b"were ",
        b"and ",
        b", ",
        b"1999 ",
        b"Alpha ",
        b"beta ",
    ]
    assert len(vocab_bytes) == v
    # Multiple docs exercising t=0,1, sentence resets, count_t in {1,2,3,4}, <BOS> lags, multi-batch splits
    docs = [
        np.array([6, 7, 8, 9, 6, 10, 0, 16, 11, 17, 1, 5, 16, 1, 2, 7, 12, 13, 10, 2, 0, 8], dtype=np.int32),
        np.array([16, 0, 7, 8, 0, 6, 17, 11, 3, 15, 4, 14, 13, 10], dtype=np.int32),
        np.array([7, 11, 8, 9, 10, 1, 6, 7, 12, 17], dtype=np.int32),
    ]

    cfg = ACBLConfig(
        d_u=6,
        d_add=6,
        d_bilin=4,
        d_attn=3,
        n_lags=3,
        n_bilin_lags=2,
        attn_window=8,
        rep_window=8,
        lam_emb=1e-3,
        lam_ops=2e-3,
        lam_b=5e-4,
        doc_batch_tokens=30,   # forces 2 distinct doc-batches!
        gpu_chunk_tokens=12,   # forces multiple sub-chunks inside a batch!
        device="cpu",
    )
    model = ACBLPredictor(cfg=cfg, vocab_bytes=vocab_bytes, name="acbl_fd_test")
    model.tables = build_vocab_syntax_tables(vocab_bytes, docs)
    model._init_params(docs, v)
    # Give every block non-trivial random fp64 values so all cross-terms are active!
    model.V_out = rng.standard_normal(model.V_out.shape) * 0.25
    model.b = rng.standard_normal(model.b.shape) * 0.20
    model.U = rng.standard_normal(model.U.shape) * 0.30
    model.U_attn = model.U.copy()
    model.Q = rng.standard_normal(model.Q.shape) * 0.30
    model._set_ops_from_flat(rng.standard_normal(model._pack_ops().shape) * 0.25)

    corpus = build_flat_corpus(docs, model.tables, rep_window=cfg.rep_window)
    batches = _build_doc_batches(corpus.doc_starts, cfg.doc_batch_tokens)
    assert len(batches) >= 2
    z_f64 = corpus.z_f16.astype(np.float64)
    a_f16 = compute_corpus_attn_cache_f16(
        corpus.tok_ids, corpus.doc_starts, model.U_attn, attn_window=cfg.attn_window, device="cpu"
    )
    a_f64 = a_f16.astype(np.float64)

    eps = 1e-6
    for block_name in ("V", "Ops", "Q", "U"):
        if block_name == "V":
            x_base = np.concatenate([model.V_out.ravel(), model.b])
        elif block_name == "Ops":
            x_base = model._pack_ops()
        elif block_name == "Q":
            x_base = model.Q.ravel().copy()
        else:
            x_base = model.U.ravel().copy()

        loss_raw, grad_an = model.block_loss_and_grad(
            block_name,
            x_base,
            corpus,
            a_f16,
            batches,
            force_fp64=True,
            z_override_f64=z_f64,
            attn_override_f64=a_f64,
        )

        # Check ALL coordinates across every block (incl. <BOS> rows for Q & U, all 6 state adjoints!)
        n_p = len(x_base)
        g_fd = np.empty(n_p, dtype=np.float64)
        for idx in range(n_p):
            xp = x_base.copy()
            xm = x_base.copy()
            xp[idx] += eps
            xm[idx] -= eps
            lp, _ = model.block_loss_and_grad(
                block_name,
                xp,
                corpus,
                a_f16,
                batches,
                force_fp64=True,
                z_override_f64=z_f64,
                attn_override_f64=a_f64,
            )
            lm, _ = model.block_loss_and_grad(
                block_name,
                xm,
                corpus,
                a_f16,
                batches,
                force_fp64=True,
                z_override_f64=z_f64,
                attn_override_f64=a_f64,
            )
            g_fd[idx] = (lp - lm) / (2.0 * eps)

        abs_err = np.abs(grad_an - g_fd)
        vec_rel = float(np.linalg.norm(grad_an - g_fd)) / max(
            float(np.linalg.norm(grad_an)), float(np.linalg.norm(g_fd)), 1e-12
        )
        max_abs = float(abs_err.max())
        # Strict < 1e-6 vector relative error, < 1e-7 max absolute error, AND < 1e-6 elemwise rel err where |g| >= 1e-3
        assert vec_rel < 1e-6, f"Block {block_name} FD vec_rel={vec_rel:.3e} >= 1e-6"
        assert max_abs < 1e-7, f"Block {block_name} FD max_abs={max_abs:.3e} >= 1e-7"
        sig_mask = np.maximum(np.abs(grad_an), np.abs(g_fd)) >= 1e-3
        if np.any(sig_mask):
            elem_rel = float(np.max(abs_err[sig_mask] / np.maximum(np.abs(grad_an[sig_mask]), np.abs(g_fd[sig_mask]))))
            assert elem_rel < 1e-6, f"Block {block_name} FD elem_rel={elem_rel:.3e} >= 1e-6"

        # Exact diagonal Jacobi preconditioning invariance `|J(x) - J_tilde(x / s)| < 1e-13` + preconditioned FD < 1e-6!
        scale = model._compute_block_precond_scale(block_name, corpus, a_f16, batches)
        assert scale.shape == x_base.shape and np.all(np.isfinite(scale)) and np.all(scale > 0.0)
        x_tilde = x_base / scale
        loss_tilde, grad_tilde = model.block_loss_and_grad(
            block_name,
            x_tilde,
            corpus,
            a_f16,
            batches,
            force_fp64=True,
            z_override_f64=z_f64,
            attn_override_f64=a_f64,
            precond_scale=scale,
        )
        assert abs(loss_tilde - loss_raw) < 1e-13, (
            f"Block {block_name} Jacobi invariance violated: |{loss_tilde} - {loss_raw}| >= 1e-13"
        )
        # Central FD directly in preconditioned x_tilde coordinates on 16 deterministic coordinates
        check_idx = np.linspace(0, n_p - 1, min(16, n_p), dtype=np.int64)
        g_tilde_fd = np.empty(len(check_idx), dtype=np.float64)
        for ci, idx in enumerate(check_idx):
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
            g_tilde_fd[ci] = (lp - lm) / (2.0 * eps)
        gt_sub = grad_tilde[check_idx]
        pre_rel = float(np.linalg.norm(gt_sub - g_tilde_fd)) / max(
            float(np.linalg.norm(gt_sub)), float(np.linalg.norm(g_tilde_fd)), 1e-12
        )
        assert pre_rel < 1e-6, f"Block {block_name} preconditioned FD rel={pre_rel:.3e} >= 1e-6"

    # Also verify cached-H_f16 Block V fast path matches uncached Block V tightly!
    x_v = np.concatenate([model.V_out.ravel(), model.b]).astype(np.float64)
    h_cache = model._build_h_cache_f16(corpus, a_f16, batches)
    loss_unc, grad_unc = model.block_loss_and_grad("V", x_v, corpus, a_f16, batches, force_fp64=False)
    loss_c, grad_c = model.block_loss_and_grad("V", x_v, corpus, None, batches, force_fp64=False, h_cache_f16=h_cache)
    assert abs(loss_c - loss_unc) < 1e-3, f"Cached H_f16 Block V loss mismatch: {loss_c} vs {loss_unc}"
    v_rel = float(np.linalg.norm(grad_c - grad_unc)) / max(float(np.linalg.norm(grad_unc)), 1e-12)
    assert v_rel < 1e-3, f"Cached H_f16 Block V grad rel err={v_rel:.3e} >= 1e-3"


def test_acbl_non_saddle_monotonic_blocks_and_parity_roundtrip() -> None:
    """Verify anti-saddle nonzero norms, monotonic block J, `t=0,1` sum==1, `0.0` ULP parity, causality, & RT=PASS."""
    bpe, enc = _make_tiny_corpus(vocab_size=320, n_fit_docs=10)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    cfg = ACBLConfig.smoke("cpu")
    acbl = ACBLPredictor(cfg=cfg, vocab_bytes=bpe.vocab, name="s5_a_acbl_stand")
    # Capture initial Q0 and U0 right after _init_params via fit + check change
    acbl.fit(enc.fit_docs, dev_fit, bpe.vocab_size, vocab_bytes=bpe.vocab)
    assert acbl.tier == "tier1"

    # 1. Anti-saddle assertion: ALL sub-blocks must be strictly nonzero!
    norms = acbl.fit_diagnostics["norms"]
    assert norms["V_add"] > 0.0
    assert norms["V_bilin"] > 0.0
    assert norms["V_attn"] > 0.0
    assert norms["B"] > 0.0
    assert norms["A"] > 0.0
    assert norms["Q"] > 0.0
    assert norms["U"] > 0.0

    # Verify Q and U actually moved from init AND unit-coord-RMS init + Block Q active steps!
    acbl_init = ACBLPredictor(cfg=cfg, vocab_bytes=bpe.vocab, name="acbl_init_ref")
    acbl_init._init_params(enc.fit_docs, bpe.vocab_size)
    assert np.array_equal(acbl_init.Q, acbl_init.U[:, : cfg.d_bilin])
    nz_rows = np.linalg.norm(acbl_init.U[: bpe.vocab_size], axis=1) > 1e-9
    if np.any(nz_rows):
        u_rms = float(np.sqrt(np.mean(acbl_init.U[: bpe.vocab_size][nz_rows] ** 2)))
        assert abs(u_rms - 1.0) < 1e-6, f"Expected unit-coord-RMS init U, got {u_rms}"
    assert float(np.linalg.norm(acbl.Q - acbl_init.Q)) > 0.0
    assert float(np.linalg.norm(acbl.U - acbl_init.U)) > 0.0
    q_blocks = [b for b in acbl.fit_diagnostics["blocks"] if b["block"] == "Q"]
    assert q_blocks and any(b["nit"] > 0 and b["j_after"] < b["j_before"] for b in q_blocks), (
        f"Block Q stalled at nit=0: {q_blocks}"
    )

    # 2. Monotonic J_after <= J_before on EVERY single convex block solve!
    for b_rec in acbl.fit_diagnostics["blocks"]:
        assert b_rec["j_after"] <= b_rec["j_before"] + 1e-8, f"Block regressed: {b_rec}"

    # 3. Exact probability normalization at t=0,1 and across doc
    p_doc = acbl.predict_doc_probs(enc.gate_docs[0])
    assert p_doc.shape == (len(enc.gate_docs[0]), bpe.vocab_size)
    assert np.all(np.isfinite(p_doc)) and np.all(p_doc > 0.0)
    assert abs(float(p_doc[0].sum()) - 1.0) <= 1e-5
    assert abs(float(p_doc[1].sum()) - 1.0) <= 1e-5

    # 4. Causality + exact 0.0 ULP batch == stream parity + RT=PASS (default fp64 & forced fp32!)
    verify_causality(acbl, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(acbl, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(acbl, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_a = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], acbl, bpe, verify_probe_docs=1)
    assert rt_a.passed is True and rt_a.probe_max_abs_diff == 0.0

    # 5. ContextGatedCombinerPredictor (`s5_b`) + ResidualOutputPolishPredictor (`s5_c`)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_s5")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1, name="s2_b_sparse")
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

    comb = ContextGatedCombinerPredictor(s2b=s2b, acbl=acbl, cfg=cfg, name="s5_b_acbl_gated")
    comb.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    p_comb = comb.predict_doc_probs(enc.gate_docs[0])
    assert abs(float(p_comb[0].sum()) - 1.0) <= 1e-5
    assert abs(float(p_comb[1].sum()) - 1.0) <= 1e-5
    verify_causality(comb, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(comb, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(comb, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_b = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], comb, bpe, verify_probe_docs=1)
    assert rt_b.passed is True and rt_b.probe_max_abs_diff == 0.0

    adapter = ResidualOutputPolishPredictor(combiner=comb, cfg=cfg, name="s5_c_acbl_res_polish")
    adapter.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    # Exercise active adapter inference path even if tiny smoke selected eta=0.0
    if adapter.is_noop:
        rng = np.random.default_rng(99)
        adapter.M_res = rng.standard_normal((cfg.d_out, cfg.d_out)) * 0.02
        adapter.db = rng.standard_normal(bpe.vocab_size) * 0.02
        adapter.is_noop = False
        adapter._sync_adapter_tensors()
    verify_causality(adapter, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(adapter, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(adapter, enc.gate_docs[0], enc.gate_docs[1], atol=0.0)
    rt_c = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], adapter, bpe, verify_probe_docs=1)
    assert rt_c.passed is True and rt_c.probe_max_abs_diff == 0.0

    # Forced CUDA fp32 readout branch parity
    prev_flag = dasan_mod._FORCE_FP32_INFERENCE
    try:
        dasan_mod._FORCE_FP32_INFERENCE = True
        verify_batch_stream_equiv(acbl, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
        verify_batch_stream_equiv(comb, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
        verify_batch_stream_equiv(adapter, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
        assert certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], adapter, bpe, verify_probe_docs=1).passed is True
    finally:
        dasan_mod._FORCE_FP32_INFERENCE = prev_flag


def test_step5_zero_autograd_zero_sgd_zero_nn_static_audit() -> None:
    """Verify `acbl.py` and `run_step5.py` contain ZERO `.backward`, `autograd`, `optim`, `SGD`, `Adam`, `Module`, `index_add_`."""
    v2_dir = Path(__file__).resolve().parent.parent
    forbidden_attrs = {
        "backward",
        "autograd",
        "optim",
        "SGD",
        "Adam",
        "AdamW",
        "Module",
        "index_add_",
        "scatter_add_",
    }
    for fname in ("acbl.py", "run_step5.py"):
        src = (v2_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute `.{node.attr}` in {fname}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module and ("optim" in node.module or "autograd" in node.module):
                raise AssertionError(f"Forbidden import from `{node.module}` in {fname}:{node.lineno}")


def test_run_step5_smoke_end_to_end(tmp_path: Path) -> None:
    """Verify `run_step5.py --mode smoke --device cpu --no-resume` runs all 4 arms with `RT=PASS` & `probe_diff==0.0`."""
    out_dir = tmp_path / "step5_smoke_out"
    rc = run_step5_main(
        [
            "--mode",
            "smoke",
            "--data-dir",
            str(tmp_path / "no_external_data"),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--no-resume",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert (out_dir / "summary.md").is_file()
    assert data["meta"]["step"] == "step5"

    sp = data["splits"]["smoke"]
    arms = sp["arms"]
    for aname in ("s2_b_sparse", "s5_a_acbl_stand", "s5_b_acbl_gated", "s5_c_acbl_res_polish"):
        assert aname in arms
        rec = arms[aname]
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert rec["probe_max_abs_diff"] == 0.0
        assert Path(rec["dump_path"]).is_file()
        if aname != "s2_b_sparse":
            assert rec["paired_vs_baseline"] is not None

    kb = sp["kill_bars"]["bar_s5_acbl_ws_ppl"]
    assert kb["best_arm"] in ("s5_a_acbl_stand", "s5_b_acbl_gated", "s5_c_acbl_res_polish")
    assert kb["best_ws_ppl"] is not None
    assert kb["passed_round_trip"] is True
    assert kb["probe_max_abs_diff"] == 0.0
