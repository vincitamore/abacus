"""Unit, regression, causality, 0.0-ULP parity, and end-to-end tests for Step 4 Track 4A (`M5b v2` + `run_step4.py`)."""

from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from abacus_v2 import dasan as dasan_mod
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.oof_logitboost import (
    CausalContextFeatureExtractor,
    FullOOFMaxEntPredictor,
    OOFLogitBoostConfig,
    StagewiseLogitBoostPredictor,
    _BoostStageArtifact,
    _fit_oblivious_trees_stage,
    build_oof_base_cache,
)
from abacus_v2.residual_maxent import split_dev_docs
from abacus_v2.run_step4 import main as run_step4_main
from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig


def _make_tiny_corpus(vocab_size: int = 320, n_fit_docs: int = 12):
    sp = build_smoke_split(wiki_train_path=None, fit_bytes=36_000, dev_bytes=8_000, gate_bytes=6_000)
    sp.fit_raw = [d[:1400] for d in sp.fit_raw[:n_fit_docs]]
    sp.dev_raw = [d[:700] for d in sp.dev_raw[:6]]
    sp.gate_raw = [d[:500] for d in sp.gate_raw[:3]]
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_parity(pred, doc0: np.ndarray, doc1: np.ndarray, *, atol: float = 1e-6) -> None:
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


def test_tree_residual_contraction_fix_zero_overflow_and_diverse_splits() -> None:
    """Regression test for Run 8b `oof_logitboost.py:2462` bug (`h=0.05`, 48 trees -> zero overflow, distinct splits)."""
    rng = np.random.default_rng(20261125)
    m, d_dim, r_dim, n_bins = 4096, 32, 8, 16
    x_raw = rng.standard_normal((m, d_dim)).astype(np.float64)
    q_grid = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_bins - 1)
    cuts = np.ascontiguousarray(np.quantile(x_raw, q_grid, axis=0).T, dtype=np.float64)
    x_bins = np.zeros((m, d_dim), dtype=np.uint8)
    for j in range(d_dim):
        x_bins[:, j] = np.searchsorted(cuts[j], x_raw[:, j], side="right").astype(np.uint8)

    # Low Hessian regime (h=0.05) where the old unweighted `step` update diverged by 4x/tree and overflowed fp32!
    h_diag = np.full(m, 0.05, dtype=np.float32)
    r_proj = (
        0.4 * np.sin(x_raw[:, :r_dim])
        + 0.3 * (x_raw[:, r_dim : 2 * r_dim] * x_raw[:, 2 * r_dim : 3 * r_dim])
        + 0.2 * rng.standard_normal((m, r_dim))
    ).astype(np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        feat_ids, thresh_f64 = _fit_oblivious_trees_stage(
            x_bins,
            cuts,
            r_proj,
            h_diag,
            n_trees=48,
            depth=6,
            n_bins=n_bins,
            leaf_reg=10.0,
            shrinkage=0.25,
        )

    overflow_warns = [w for w in caught if "overflow" in str(w.message).lower()]
    assert not overflow_warns, f"Unexpected overflow RuntimeWarning(s): {[str(w.message) for w in overflow_warns]}"
    assert np.all(np.isfinite(thresh_f64))

    # Verify trees do NOT collapse into repeating identical late-tree splits (Run 8b collapsed trees 55..59!)
    unique_trees = {tuple(int(x) for x in feat_ids[t]) for t in range(48)}
    assert len(unique_trees) >= 16, f"Expected diverse trees after line-2462 fix, got only {len(unique_trees)}/48"
    tail_unique = {tuple(int(x) for x in feat_ids[t]) for t in range(32, 48)}
    assert len(tail_unique) >= 6, f"Late trees (32..47) collapsed: only {len(tail_unique)} distinct feature tuples"

    # Also explicitly verify strict per-tree L2 contraction under constant h=0.05!
    r_cur = r_proj.copy()
    prev_l2 = float(np.linalg.norm(r_cur.astype(np.float64)))
    for t in range(16):
        lf = np.zeros(m, dtype=np.int32)
        for lvl in range(6):
            f_j = int(feat_ids[t, lvl])
            lf = (lf << 1) | (x_raw[:, f_j] > thresh_f64[t, lvl]).astype(np.int32)
        for lid in range(64):
            mk = lf == lid
            if np.any(mk):
                denom = float(h_diag[mk].sum(dtype=np.float64)) + 10.0
                step = r_cur[mk].sum(axis=0, dtype=np.float64) / denom
                r_cur[mk] -= (0.25 * h_diag[mk, None] * step[None, :]).astype(np.float32)
        cur_l2 = float(np.linalg.norm(r_cur.astype(np.float64)))
        assert np.isfinite(cur_l2) and cur_l2 <= prev_l2 + 1e-6, (
            f"L2 residual failed to contract at tree {t}: {cur_l2} > {prev_l2}"
        )
        prev_l2 = cur_l2


def test_causal_context_v2_m6top_and_rep_zero_ulp_parity_and_causality() -> None:
    """Verify `M6_top` + `+16` rep features have exact `0.0` ULP batch == stream parity on len>=600 & strict causality."""
    rng = np.random.default_rng(12345)
    v = 128
    fit_docs = [rng.integers(0, v, size=400, dtype=np.int32) for _ in range(8)]

    cfg = OOFLogitBoostConfig.smoke_v2("cpu")
    cfg.ctx_len = 512
    assert cfg.feature_dim == 8 * cfg.d_emb + 4 * cfg.d_attn + 32 + (cfg.d_m6_svd + 8) + 16
    assert cfg.feature_dim == 240
    assert OOFLogitBoostConfig.full_v2("cpu").feature_dim == 432

    ext = CausalContextFeatureExtractor(cfg)
    ext.fit(fit_docs, vocab_size=v)
    assert ext.m6_top_diagnostics.get("em_monotonic") is True
    assert ext.m6_U_top.shape == (ext.m6_pi.shape[0], cfg.d_m6_svd)

    # Long docs (> ctx_len=512 to exercise ring wrap-around, 256-step EMA rescale, M6_top filter, & TTR-512)
    doc0 = rng.integers(0, v, size=620, dtype=np.int32)
    doc1 = rng.integers(0, v, size=605, dtype=np.int32)
    # Inject repeated bigrams and burst tokens so repetition features fire non-trivially
    doc0[40:44] = np.array([7, 11, 7, 11], dtype=np.int32)
    doc0[100:104] = np.array([19, 19, 19, 19], dtype=np.int32)
    ko0 = rng.integers(0, 7, size=len(doc0), dtype=np.int8)
    cl0 = rng.integers(0, 12, size=len(doc0), dtype=np.int16)
    st0 = rng.standard_normal((len(doc0), 12)).astype(np.float64)
    ko1 = rng.integers(0, 7, size=len(doc1), dtype=np.int8)
    cl1 = rng.integers(0, 12, size=len(doc1), dtype=np.int16)
    st1 = rng.standard_normal((len(doc1), 12)).astype(np.float64)

    x0_doc = ext.extract_doc_features(doc0, ko0, cl0, st0)
    x1_doc = ext.extract_doc_features(doc1, ko1, cl1, st1)
    assert x0_doc.shape == (620, 240)
    assert np.all(np.isfinite(x0_doc)) and np.all(np.isfinite(x1_doc))

    # 1. Exact 0.0 ULP streaming parity with permuted active_idx=[1, 0] across 620 steps!
    ext.reset_batch(2)
    max_diff = 0.0
    for t in range(620):
        act = []
        toks = []
        ko_s = []
        cl_s = []
        st_s = []
        if t < len(doc1):
            act.append(1)
            toks.append(int(doc1[t]))
            ko_s.append(int(ko1[t]))
            cl_s.append(int(cl1[t]))
            st_s.append(st1[t])
        act.append(0)
        toks.append(int(doc0[t]))
        ko_s.append(int(ko0[t]))
        cl_s.append(int(cl0[t]))
        st_s.append(st0[t])

        x_step = ext.step_features_batch(
            np.asarray(act, dtype=np.int64),
            np.asarray(ko_s, dtype=np.int8),
            np.asarray(cl_s, dtype=np.int16),
            np.asarray(st_s, dtype=np.float64),
        )
        for bi, slot in enumerate(act):
            ref = x0_doc[t] if slot == 0 else x1_doc[t]
            max_diff = max(max_diff, float(np.max(np.abs(x_step[bi] - ref))))
        ext.step_observe_batch(np.asarray(act, dtype=np.int64), np.asarray(toks, dtype=np.int32))
    assert max_diff == 0.0, f"Expected exact 0.0 ULP parity for M6_top + rep features, got {max_diff:.3e}"

    # 2. Strict causality: mutating w_t..w_{N-1} produces ZERO change to features at steps <= t!
    for probe_t in (0, 1, 2, 42, 300, 560):
        doc_mut = doc0.copy()
        doc_mut[probe_t:] = (doc_mut[probe_t:] + 17) % v
        x_mut = ext.extract_doc_features(doc_mut, ko0, cl0, st0)
        assert float(np.max(np.abs(x_mut[: probe_t + 1] - x0_doc[: probe_t + 1]))) == 0.0


def test_m5b_v2_config_noop_release_oof_and_roundtrip_decode() -> None:
    """Verify `smoke_v2`/`full_v2` configs, `eta=0.0` no-op guard, `release_oof_cache=True`, and RT=PASS."""
    cfg_full = OOFLogitBoostConfig.full_v2("cpu")
    assert cfg_full.feature_dim == 432
    assert cfg_full.class_lambdas == (1e-5, 1e-4)
    assert cfg_full.class_max_iter == 45
    assert cfg_full.within_lambdas == (1e-4, 1e-3)
    assert cfg_full.within_max_iter == 35
    assert cfg_full.within_nnz_cap == 12_000_000
    assert cfg_full.n_class_stages == 5
    assert cfg_full.n_within_stages == 3
    assert cfg_full.trees_per_stage_within == 24
    assert cfg_full.within_boost_lambdas == (1e-3, 1e-2, 1e-1)
    assert cfg_full.within_boost_max_iter == 20
    assert cfg_full.use_m6_top_features is True and cfg_full.d_m6_svd == 24
    assert cfg_full.use_rep_features is True

    bpe, enc = _make_tiny_corpus(vocab_size=320, n_fit_docs=12)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_s4")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b_cfg = SparseSkipConfig.smoke()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2b_s4")
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert s2b.classes is not None

    cfg_v2 = OOFLogitBoostConfig.smoke_v2("cpu")
    cache = build_oof_base_cache(enc.fit_docs, bpe.vocab_size, s2b.classes, s2b_cfg, cfg_v2)

    m5a_v2 = FullOOFMaxEntPredictor(cfg=cfg_v2, base_s2b=s2b, oof_cache=cache, name="s4_c_m5a_v2")
    m5a_v2.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5a_v2.tier == "tier1"
    assert m5a_v2.dev_m5_val_nll_final <= m5a_v2.dev_m5_val_nll_base + 1e-4

    # 1. Explicit eta=0.0 no-op guard (keep cache intact by passing release_oof_cache=False)
    noop_cfg = OOFLogitBoostConfig.smoke_v2("cpu")
    noop_cfg.eta_grid = (0.0,)
    m5b_noop = StagewiseLogitBoostPredictor(
        cfg=noop_cfg, base_s2b=s2b, m5a_oof=m5a_v2, oof_cache=cache, name="m5b_v2_noop", release_oof_cache=False
    )
    m5b_noop.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5b_noop.fit_diagnostics["active_class_stages"] == 0
    assert m5b_noop.fit_diagnostics["active_within_stages"] == 0
    p_m5a = m5a_v2.predict_doc_probs(enc.gate_docs[0][:48])
    p_noop = m5b_noop.predict_doc_probs(enc.gate_docs[0][:48])
    assert float(np.max(np.abs(p_m5a - p_noop))) <= 1e-6

    # 2. Active M5b v2 fit WITH release_oof_cache=True
    m5b_v2 = StagewiseLogitBoostPredictor(
        cfg=cfg_v2, base_s2b=s2b, m5a_oof=m5a_v2, oof_cache=cache, name="s4_d_m5b_v2", release_oof_cache=True
    )
    m5b_v2.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5b_v2.tier == "tier1"
    assert m5b_v2.fit_diagnostics["feature_dim"] == 240
    assert m5b_v2.fit_diagnostics["oof_cache_released"] is True
    assert cache.lpc_oof.size == 0 and len(cache.within_lp_oof) == 0 and cache.all_fids.size == 0

    # Ensure active class + within stages are exercised on inference parity + RT check
    rng = np.random.default_rng(404)
    d_dim = m5b_v2.ctx_extractor.feature_dim
    if not m5b_v2.class_stages:
        m5b_v2.class_stages.append(
            _BoostStageArtifact(
                feat_ids=rng.integers(0, d_dim, size=(4, 3), dtype=np.int32),
                thresh_f64=rng.standard_normal((4, 3)).astype(np.float64) * 0.1,
                w_res_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 8))).astype(np.float32)),
                w_gate_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 8))).astype(np.float32)),
                w_leaf_t=torch.from_numpy((0.02 * rng.standard_normal((32, s2b.classes.mid_k))).astype(np.float32)),
                w_phi_t=torch.from_numpy((0.02 * rng.standard_normal((8, s2b.classes.mid_k))).astype(np.float32)),
                b_t=torch.from_numpy((0.01 * rng.standard_normal((s2b.classes.mid_k,))).astype(np.float32)),
                d_phi=8,
                eta=0.5,
                lam=0.1,
            )
        )
    if not m5b_v2.within_stages:
        m5b_v2.within_stages.append(
            _BoostStageArtifact(
                feat_ids=rng.integers(0, d_dim, size=(4, 3), dtype=np.int32),
                thresh_f64=rng.standard_normal((4, 3)).astype(np.float64) * 0.1,
                w_res_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 6))).astype(np.float32)),
                w_gate_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 6))).astype(np.float32)),
                w_leaf_t=torch.from_numpy((0.02 * rng.standard_normal((32, bpe.vocab_size))).astype(np.float32)),
                w_phi_t=torch.from_numpy((0.02 * rng.standard_normal((6, bpe.vocab_size))).astype(np.float32)),
                b_t=torch.from_numpy((0.01 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32)),
                d_phi=6,
                eta=0.5,
                lam=0.1,
            )
        )

    verify_causality(m5b_v2, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(m5b_v2, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(m5b_v2, enc.gate_docs[0], enc.gate_docs[1], atol=1e-6)
    rt_res = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m5b_v2, bpe, verify_probe_docs=1)
    assert rt_res.passed is True
    assert rt_res.probe_max_abs_diff == 0.0

    # Forced CUDA fp32 inference branch parity + round-trip
    prev_flag = dasan_mod._FORCE_FP32_INFERENCE
    try:
        dasan_mod._FORCE_FP32_INFERENCE = True
        verify_batch_stream_equiv(m5b_v2, enc.gate_docs[0], strict_cdf=False, atol=1e-5, max_doc_len=64)
        _assert_permuted_parity(m5b_v2, enc.gate_docs[0], enc.gate_docs[1], atol=1e-5)
        assert certify_round_trip(
            enc.gate_docs[:2], enc.gate_raw[:2], m5b_v2, bpe, verify_probe_docs=1, strict_probe_cdf=False
        ).passed is True
    finally:
        dasan_mod._FORCE_FP32_INFERENCE = prev_flag


def test_step4_zero_autograd_zero_sgd_static_audit() -> None:
    """Verify `oof_logitboost.py` and `run_step4.py` contain ZERO `.backward`, `autograd`, `optim`, `SGD`, `Adam`."""
    v2_dir = Path(__file__).resolve().parent.parent
    forbidden_attrs = {"backward", "autograd", "optim", "SGD", "Adam", "AdamW", "Module"}
    for fname in ("oof_logitboost.py", "run_step4.py"):
        src = (v2_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute `.{node.attr}` in {fname}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module and ("optim" in node.module or "autograd" in node.module):
                raise AssertionError(f"Forbidden import from `{node.module}` in {fname}:{node.lineno}")


def test_run_step4_smoke_m5b_v2_and_both_end_to_end(tmp_path: Path) -> None:
    """Verify `run_step4.py --mode smoke` executes cleanly, writes checkpoints/kill-bars, and passes RT=PASS."""
    infinigram_present = (Path(__file__).resolve().parent.parent / "infinigram_sa.py").is_file()
    track = "both" if infinigram_present else "m5b_v2"
    out_dir = tmp_path / "step4_smoke_out"
    rc = run_step4_main(
        [
            "--mode",
            "smoke",
            "--track",
            track,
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
    assert data["meta"]["step"] == "step4"
    assert data["meta"]["track"] == track

    sp = data["splits"]["smoke"]
    arms = sp["arms"]
    expected_arms = ("s2_b_sparse", "s4_b_sparse_ig", "s4_c_m5a_v2", "s4_d_m5b_v2") if track == "both" else (
        "s2_b_sparse",
        "s4_c_m5a_v2",
        "s4_d_m5b_v2",
    )
    for aname in expected_arms:
        assert aname in arms
        rec = arms[aname]
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert rec["probe_max_abs_diff"] == 0.0
        assert Path(rec["dump_path"]).is_file()
        if aname != "s2_b_sparse":
            assert rec["paired_vs_baseline"] is not None

    kb = sp["kill_bars"]
    assert "bar_s4_a_m5bv2_ws_ppl" in kb
    assert "bar_s4_b_wt500m_tier0" in kb
    assert "diagnostic_m5a_v2_vs_step3" in kb
    assert kb["bar_s4_a_m5bv2_ws_ppl"]["s4_d_m5b_v2_ws_ppl"] is not None
    if track == "both":
        assert kb["bar_s4_b_wt500m_tier0"]["s4_b_sparse_ig_ws_ppl"] is not None
        assert int(sp["total_tier0_tuned_scalars"]) <= 30
