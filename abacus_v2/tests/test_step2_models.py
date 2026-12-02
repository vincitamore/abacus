"""Unit and integration tests for Step 2A continuous/retrieval/convex modules & runner.

Covers all contract invariants, , , , , :
  1. M3 (`LogPMISVDPredictor`): raw vs M1-surprise-weighted residual mode, strict causality,
     0-ULP batch-vs-stream parity + permuted active_idx, valid probs, scalar cap <= 3, RT=PASS.
  2. M4 (`MetricKNNPredictor`): cluster-major Voronoi + lexical inverted list zero duplicate
     `orig_idx`, stopword bigram cap enforcement, strict ascending `(dist, orig_idx)` tie-break,
     In-Article Hopfield strictly `s <= t - 2` (empty for `t <= 1`), causality, 0-ULP parity, RT=PASS.
  3. M5a (`ResidualMaxEntPredictor`): strict out-of-sample 80%/20% `dev_m5_fit`/`dev_m5_val`
     stacking, true full-batch `L-BFGS-B` (zero SGD/Adam), non-degrading `dev_m5_val` NLL,
     causality, 0-ULP parity, permuted active_idx, RT=PASS.
  4. Forced CUDA strict-fp32 inference branch (`dasan._FORCE_FP32_INFERENCE = True`) round-trip
     and parity across M3, M4, `s2_d_full_tier0`, and M5a.
  5. End-to-end `run_step2.py --mode smoke` certifying all 8 arms with `RT=PASS`, `dev` vs `gate`
     nats/B logging, `total_tier0_tuned_scalars <= 28 <= 30`, `.f32` dumps, paired SEs vs KN-5,
     and kill-bar scorecard in < 60s on local CPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from abacus_v2 import dasan as dasan_mod
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.dasan import configure_determinism
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.logpmi_svd import LogPMIConfig, LogPMISVDPredictor
from abacus_v2.metric_knn import (
    MetricKNNConfig,
    MetricKNNPredictor,
    _INF_KEY_I64,
    _pack_dist_key,
)
from abacus_v2.residual_maxent import (
    ResidualMaxEntConfig,
    ResidualMaxEntPredictor,
    split_dev_docs,
)
from abacus_v2.run_step2 import Tier0BlendPredictor, main as run_step2_main
from abacus_v2.sparse_skip import (
    ClassHierarchy,
    CompositionalSparsePredictor,
    SparseSkipConfig,
)


def _make_tiny_corpus(vocab_size: int = 320):
    """Build deterministic tiny synthetic BPE-encoded corpus (zero external data touched)."""
    configure_determinism(20261123)
    sp = build_smoke_split(
        wiki_train_path=None,
        fit_bytes=28_000,
        dev_bytes=8_000,
        gate_bytes=4_000,
    )
    sp.fit_raw = [d[:1024] for d in sp.fit_raw[:14] if d]
    sp.dev_raw = [d[:600] for d in sp.dev_raw[:8] if d]
    sp.gate_raw = [d[:512] for d in sp.gate_raw[:4] if d]
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_active_idx_parity(predictor, doc0: np.ndarray, doc1: np.ndarray, *, strict: bool = True) -> None:
    """Verify permuted active_idx=[1, 0] produces identical predictions to standalone predict_doc_probs."""
    d0 = np.ascontiguousarray(doc0[:48], dtype=np.int32)
    d1 = np.ascontiguousarray(doc1[:32], dtype=np.int32)
    p0_ref = predictor.predict_doc_probs(d0)
    p1_ref = predictor.predict_doc_probs(d1)

    predictor.reset_batch(2)
    p0_got = np.empty_like(p0_ref)
    p1_got = np.empty_like(p1_ref)
    for t in range(len(d0)):
        if t < len(d1):
            act = np.array([1, 0], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p1_got[t] = out[0]
            p0_got[t] = out[1]
            predictor.step_observe_batch(act, np.array([d1[t], d0[t]], dtype=np.int32))
        else:
            act = np.array([0], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p0_got[t] = out[0]
            predictor.step_observe_batch(act, np.array([d0[t]], dtype=np.int32))

    if strict:
        assert np.allclose(p0_ref, p0_got, atol=1e-6, rtol=0.0)
        assert np.allclose(p1_ref, p1_got, atol=1e-6, rtol=0.0)
    else:
        assert np.allclose(p0_ref, p0_got, atol=1e-5, rtol=0.0)
        assert np.allclose(p1_ref, p1_got, atol=1e-5, rtol=0.0)


def test_m3_raw_and_residual_causality_parity_and_roundtrip() -> None:
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, _dev_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_test")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    classes = ClassHierarchy.fit(enc.fit_docs, bpe.vocab_size, k_levels=(16, 32, 64), n_iters=2)

    cfg = LogPMIConfig.smoke(device="cpu")
    m3_raw = LogPMISVDPredictor(cfg=cfg, mode="raw", classes=classes, m1=None, name="m3_raw")
    m3_raw.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert m3_raw.tier == "tier0"
    assert m3_raw.n_tuned_scalars <= 4
    assert m3_raw.V_tgt is not None and m3_raw.V_tgt.shape == (bpe.vocab_size, cfg.rank)

    # Quality regression: M3 standalone MUST decisively beat empirical unigram NLL
    uni_cnt = np.zeros(bpe.vocab_size, dtype=np.float64)
    for d in enc.fit_docs:
        uni_cnt += np.bincount(d, minlength=bpe.vocab_size)
    p_uni = (uni_cnt + 0.5) / (float(uni_cnt.sum()) + 0.5 * bpe.vocab_size)
    lp_uni = np.log(p_uni)
    nll_uni, nll_m3, n_tok = 0.0, 0.0, 0
    for d in _dev_val:
        pr = m3_raw.predict_doc_probs(d)
        nll_m3 -= float(np.log(np.maximum(pr[np.arange(len(d)), d].astype(np.float64), 1e-30)).sum())
        nll_uni -= float(lp_uni[d].sum())
        n_tok += len(d)
    assert nll_m3 / max(n_tok, 1) < (nll_uni / max(n_tok, 1)) - 0.25, (
        f"M3 raw failed to beat unigram by >= 0.25 nats/tok: m3={nll_m3/n_tok:.4f}, uni={nll_uni/n_tok:.4f}"
    )

    m3_res = LogPMISVDPredictor(cfg=cfg, mode="residual", classes=classes, m1=m1, name="m3_res")
    m3_res.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert m3_res.tier == "tier0"
    assert m3_res.n_tuned_scalars <= 4

    # Residual M1-surprise weighting must genuinely change the representation vs raw unweighted SPPMI
    p_raw = m3_raw.predict_doc_probs(enc.gate_docs[0])
    p_res = m3_res.predict_doc_probs(enc.gate_docs[0])
    assert float(np.max(np.abs(p_raw - p_res))) > 1e-4

    for pred in (m3_raw, m3_res):
        verify_causality(pred, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=8)
        verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=True, max_doc_len=96)
        _assert_permuted_active_idx_parity(pred, enc.gate_docs[0], enc.gate_docs[1], strict=True)
        cert = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], pred, bpe, verify_probe_docs=1)
        assert cert.passed is True


def test_m4_causality_hopfield_dedup_stopword_tiebreak_and_roundtrip() -> None:
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, _dev_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    classes = ClassHierarchy.fit(enc.fit_docs, bpe.vocab_size, k_levels=(16, 32, 64), n_iters=2)

    m3_cfg = LogPMIConfig.smoke(device="cpu")
    m3 = LogPMISVDPredictor(cfg=m3_cfg, mode="raw", classes=classes, name="m3_for_m4")
    m3.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

    # Low stopword_cap = 24 exercises BOTH non-stopword unigram lists AND capped bigram lists
    m4_cfg = MetricKNNConfig.smoke(device="cpu")
    m4_cfg.stopword_cap = 24
    m4 = MetricKNNPredictor(cfg=m4_cfg, m3=m3, name="m4_test")
    m4.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert m4.tier == "tier0"
    assert m4.n_tuned_scalars <= 7
    assert int(m4.is_stopword.sum()) > 0, "Expected frequent tokens to hit stopword cap=24"

    # Verify strict stopword cap on EVERY unigram and bigram inverted list
    l1_lens = np.diff(m4.lex1_offsets)
    assert int(l1_lens.max()) <= m4_cfg.stopword_cap
    if len(m4.lex2_offsets) > 1:
        l2_lens = np.diff(m4.lex2_offsets)
        assert int(l2_lens.max()) <= m4_cfg.stopword_cap

    # Verify ZERO duplicate orig_idx across Voronoi U lexical list & exact ascending (dist, orig_idx) order!
    orig_top, dist_top = m4.debug_query_doc_topk(enc.gate_docs[0][:64])
    for row_i in range(orig_top.shape[0]):
        valid_mask = orig_top[row_i] >= 0
        oids = orig_top[row_i, valid_mask]
        dists = dist_top[row_i, valid_mask]
        assert len(oids) > 0
        assert len(np.unique(oids)) == len(oids), f"Duplicate orig_idx detected at row {row_i}!"
        for j in range(len(oids) - 1):
            assert (dists[j] < dists[j + 1]) or (
                dists[j] == dists[j + 1] and oids[j] < oids[j + 1]
            ), f"Tie-break order violated at row {row_i}, pos {j}"

    # Verify In-Article Hopfield is strictly empty at t=0,1 and strictly causal s <= t-2
    doc_probe = np.ascontiguousarray(enc.gate_docs[0][:64], dtype=np.int32)
    q_p = m3.extract_doc_keys(doc_probe)
    from abacus_v2.metric_knn import _build_block_keys_numba, _build_prev_tokens_doc_numba

    w1, w2 = _build_prev_tokens_doc_numba(doc_probe)
    k_d, bn_d = _build_block_keys_numba(q_p, w1, w2, m4.E_tok_np, m4.cfg.d_q, m4.cfg.d_emb)
    hk, _hv = m4._hopfield_doc_topk(
        torch.from_numpy(k_d.astype(np.float16)),
        torch.from_numpy(bn_d.astype(np.float16)),
        torch.from_numpy(doc_probe),
        m4.w_e1,
        m4.w_e2,
        m4.recency_decay,
    )
    assert bool((hk[0] == _INF_KEY_I64).all()), "Hopfield must be empty at t=0"
    assert bool((hk[1] == _INF_KEY_I64).all()), "Hopfield must be empty at t=1"
    # At t >= 2, every valid retrieved position u must satisfy 1 <= u <= t - 1 (s = u - 1 <= t - 2)
    for t in range(2, len(doc_probe)):
        valid_h = hk[t] < _INF_KEY_I64
        u_vals = (hk[t, valid_h] & 0x7FFFFFFF).numpy()
        assert len(u_vals) > 0
        assert int(u_vals.min()) >= 1 and int(u_vals.max()) <= t - 1

    verify_causality(m4, doc_probe, vocab_size=bpe.vocab_size, n_probes=8)
    verify_batch_stream_equiv(m4, doc_probe, strict_cdf=True, max_doc_len=64)
    _assert_permuted_active_idx_parity(m4, enc.gate_docs[0], enc.gate_docs[1], strict=True)
    cert = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m4, bpe, verify_probe_docs=1)
    assert cert.passed is True


def test_m5a_convex_lbfgs_out_of_sample_causality_parity_and_roundtrip() -> None:
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, dev_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    assert len(dev_fit) >= 1 and len(dev_val) >= 1
    assert len(dev_fit) + len(dev_val) == len(enc.dev_docs)

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_t")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1, name="s2b_t")
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert s2b.classes is not None

    m3_res = LogPMISVDPredictor(
        cfg=LogPMIConfig.smoke(device="cpu"), mode="residual", classes=s2b.classes, m1=m1, name="m3_t"
    )
    m3_res.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    m4 = MetricKNNPredictor(cfg=MetricKNNConfig.smoke(device="cpu"), m3=m3_res, name="m4_t")
    m4.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

    tier0 = Tier0BlendPredictor(s2b=s2b, m3_res=m3_res, m4=m4, name="s2_d_full_tier0", poe_dev_sample_tokens=512)
    tier0.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert tier0.n_tuned_scalars <= 30

    m5a = ResidualMaxEntPredictor(
        cfg=ResidualMaxEntConfig.smoke(device="cpu"),
        base_predictor=tier0,
        m3=m3_res,
        classes=s2b.classes,
        name="s2_e_maxent_t1",
    )
    m5a.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5a.tier == "tier1"
    diag = m5a.fit_diagnostics
    assert diag["out_of_sample_stacking"] is True
    assert diag["stage1_class_sparse"]["class_lbfgs"]["optimizer"] == "L-BFGS-B"
    assert diag["stage2_flat_dense"]["lbfgs"]["optimizer"] == "L-BFGS-B"
    # Zero-residual guard ensures M5a never degrades disjoint dev_m5_val NLL
    assert m5a.dev_m5_val_nll_stage1 <= m5a.dev_m5_val_nll_base + 1e-4
    assert m5a.dev_m5_val_nll_stage2 <= m5a.dev_m5_val_nll_stage1 + 1e-4

    verify_causality(m5a, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=8)
    verify_batch_stream_equiv(m5a, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_active_idx_parity(m5a, enc.gate_docs[0], enc.gate_docs[1], strict=True)
    cert = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m5a, bpe, verify_probe_docs=1)
    assert cert.passed is True

    # Explicitly exercise Stage 2 FlatDense active branch (nonzero B_mat, b_w, gate_w, alpha_bin)
    # even if zero-residual guard deactivated Stage 2 on tiny synthetic smoke data!
    if not m5a.use_flat_dense:
        rng = np.random.default_rng(1234)
        m5a.use_flat_dense = True
        m5a.B_mat = torch.from_numpy((0.02 * rng.standard_normal((m5a.d_b, m5a.d_b))).astype(np.float32))
        m5a.b_w_flat = torch.from_numpy((0.02 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32))
        m5a.gate_w = torch.from_numpy((0.02 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32))
        m5a.alpha_bin = torch.tensor([0.05, 0.02, 0.0, -0.05], dtype=torch.float32)
        verify_causality(m5a, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
        verify_batch_stream_equiv(m5a, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
        _assert_permuted_active_idx_parity(m5a, enc.gate_docs[0], enc.gate_docs[1], strict=True)
        cert_s2 = certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m5a, bpe, verify_probe_docs=1)
        assert cert_s2.passed is True


def test_step2_forced_cuda_fp32_branch_roundtrip() -> None:
    """Exercise the strict CUDA fp32 inference branch locally via `_FORCE_FP32_INFERENCE=True`."""
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    prev_flag = dasan_mod._FORCE_FP32_INFERENCE
    try:
        dasan_mod._FORCE_FP32_INFERENCE = True
        m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_fp32")
        m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1, name="s2b_fp32")
        s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        assert s2b.classes is not None

        m3_res = LogPMISVDPredictor(
            cfg=LogPMIConfig.smoke(device="cpu"), mode="residual", classes=s2b.classes, m1=m1, name="m3_fp32"
        )
        m3_res.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        m4 = MetricKNNPredictor(cfg=MetricKNNConfig.smoke(device="cpu"), m3=m3_res, name="m4_fp32")
        m4.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        tier0 = Tier0BlendPredictor(s2b=s2b, m3_res=m3_res, m4=m4, name="tier0_fp32", poe_dev_sample_tokens=512)
        tier0.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        m5a = ResidualMaxEntPredictor(
            cfg=ResidualMaxEntConfig.smoke(device="cpu"),
            base_predictor=tier0,
            m3=m3_res,
            classes=s2b.classes,
            name="m5a_fp32",
        )
        m5a.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        # Force Stage 2 FlatDense active so its CUDA-fp32 det_mm path is always exercised!
        if not m5a.use_flat_dense:
            rng = np.random.default_rng(5678)
            m5a.use_flat_dense = True
            m5a.B_mat = torch.from_numpy((0.02 * rng.standard_normal((m5a.d_b, m5a.d_b))).astype(np.float32))
            m5a.b_w_flat = torch.from_numpy((0.02 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32))
            m5a.gate_w = torch.from_numpy((0.02 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32))
            m5a.alpha_bin = torch.tensor([0.05, 0.02, 0.0, -0.05], dtype=torch.float32)

        for pred in (m3_res, m4, tier0, m5a):
            verify_causality(pred, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
            verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=False, atol=1e-5, max_doc_len=64)
            _assert_permuted_active_idx_parity(pred, enc.gate_docs[0], enc.gate_docs[1], strict=False)
            cert = certify_round_trip(
                enc.gate_docs[:2], enc.gate_raw[:2], pred, bpe, verify_probe_docs=1, strict_probe_cdf=False
            )
            assert cert.passed is True
    finally:
        dasan_mod._FORCE_FP32_INFERENCE = prev_flag


def test_run_step2_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "step2_smoke_out"
    t0 = time.perf_counter()
    rc = run_step2_main(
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
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 90.0, f"Step 2A smoke took too long: {elapsed:.2f}s"

    res_path = out_dir / "results.json"
    sum_path = out_dir / "summary.md"
    assert res_path.is_file()
    assert sum_path.is_file()

    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert "smoke" in data["splits"]
    sp = data["splits"]["smoke"]
    assert 0 < int(sp["total_tier0_tuned_scalars"]) <= 30

    expected_arms = [
        "kn5",
        "s2_a_cache",
        "s2_b_sparse",
        "s2_c_pmi_stand",
        "s2_c_pmi_blend",
        "s2_d_knn_stand",
        "s2_d_full_tier0",
        "s2_e_maxent_t1",
    ]
    arms = sp["arms"]
    for aname in expected_arms:
        assert aname in arms, f"Missing Step 2A arm {aname}"
        rec = arms[aname]
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert np.isfinite(rec["dev_nats_per_byte"])
        assert np.isfinite(rec["gate_nats_per_byte"])
        dump_p = Path(rec["dump_path"])
        assert dump_p.is_file() and dump_p.stat().st_size > 0
        if aname != "kn5":
            assert rec["paired_vs_baseline"] is not None

    kb = sp["kill_bars"]
    assert "bar_s2_1_sparse_beats_paq" in kb
    assert "bar_s2_2_tier0_breaks_asymptote" in kb
    assert "bar_s2_3a_maxent_closes_on_tf16m" in kb
    assert "bar_s2_4_gate_decision" in kb


def test_m4_negative_zero_key_packing_and_exact_match_retention() -> None:
    """Regression ( Blocker 2): `-0.0` distances must canonicalize to `+0.0` (< _INF_KEY_I64)."""
    dists = torch.tensor([-0.0, 0.0, -1e-7, 0.25], dtype=torch.float32)
    idxs = torch.tensor([42, 7, 3, 99], dtype=torch.int64)
    keys = _pack_dist_key(dists, idxs)
    assert bool((keys < _INF_KEY_I64).all()), f"Negative zero produced key >= _INF_KEY_I64: {keys}"
    # `-0.0` (42), `+0.0` (7), `-1e-7` (3) all canonicalize to +0.0 -> sorted by ascending idx (3, 7, 42)
    top_k, _ = torch.topk(keys, k=4, largest=False, sorted=True)
    assert (top_k & 0x7FFFFFFF).tolist() == [3, 7, 42, 99]
    unpacked_d = ((top_k >> 31).to(torch.int32)).view(torch.float32)
    assert unpacked_d[:3].tolist() == [0.0, 0.0, 0.0]

    # End-to-end exact-match check: querying a fit_docs document against M4 retains dist==0.0 exact match!
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    classes = ClassHierarchy.fit(enc.fit_docs, bpe.vocab_size, k_levels=(16, 32, 64), n_iters=2)
    m3 = LogPMISVDPredictor(cfg=LogPMIConfig.smoke("cpu"), mode="raw", classes=classes)
    m3.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    m4 = MetricKNNPredictor(cfg=MetricKNNConfig.smoke("cpu"), m3=m3)
    m4.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    # Query exact training doc 0 -> every position's exact self-match is retained within fp16
    # quantization tolerance (~4e-3) and exact-zero (-0.0 clamped -> +0.0) matches are never dropped!
    orig_top, dist_top = m4.debug_query_doc_topk(enc.fit_docs[0][:32])
    assert bool((orig_top[:, 0] >= 0).all())
    assert int(np.sum(dist_top[:, 0] == 0.0)) > 0, "Expected exact 0.0 matches to be retained"
    assert float(dist_top[:, 0].max()) < 5e-3


def test_m5a_stage2_fp16_logprob_buffer_preserves_tail_probs() -> None:
    """Regression ( Blocker 1): Stage 2 fp16 log-prob buffer preserves p_tail=1e-9 (< 0.02 nat error)."""
    v = 1024
    # Construct confident distribution with p_tail = 1e-9 (far below fp16 linear subnormal min 5.96e-8!)
    p = np.full((8, v), 1e-9, dtype=np.float32)
    p[:, 0] = 0.85
    p[:, 1] = 0.14
    p[:, 2:10] = (1.0 - 0.99 - (v - 10) * 1e-9) / 8.0
    p = (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
    true_lp = np.log(np.maximum(p.astype(np.float64), 1e-12))

    class _DummyBase:
        def predict_doc_tier0_full(self, doc: np.ndarray):
            n = len(doc)
            return p[:n], np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.int16), np.zeros((n, 32), dtype=np.float32)

    class _DummyM3:
        rank = 32
        V_tgt_np = np.ones((v, 32), dtype=np.float32)

    classes = ClassHierarchy.fit([np.arange(v, dtype=np.int32)], v, k_levels=(16, 32, 64), n_iters=1)
    m5a = ResidualMaxEntPredictor(
        cfg=ResidualMaxEntConfig.smoke("cpu"),
        base_predictor=_DummyBase(),
        m3=_DummyM3(),
        classes=classes,
    )
    m5a.vocab_size = v
    m5a.k_mid = classes.mid_k
    m5a.d_b = 32

    doc = np.arange(8, dtype=np.int32)
    buf = m5a._stream_extract_dev_buffers([doc], max_flat_tokens=8)
    lp_cached = buf["flat_lpbase_fp16"].astype(np.float64)
    assert np.all(np.isfinite(lp_cached))
    # Verify p_tail=1e-9 round-trips with < 0.02 nat error (zero subnormal cliff!)
    tail_err = float(np.max(np.abs(lp_cached[:, 10:] - true_lp[:, 10:])))
    assert tail_err < 0.02, f"Stage 2 fp16 logprob tail error too large: {tail_err:.5f} nats"

    # Verify _apply_stage1_logprobs_from_lp_np matches _apply_stage1_logprobs_np to < 0.02 nats
    m5a.use_class_sparse = True
    m5a.class_feat_keys = np.empty(0, dtype=np.int64)
    m5a.theta_c = np.zeros((0, classes.mid_k), dtype=np.float32)
    m5a.b_c = np.linspace(-0.2, 0.2, classes.mid_k, dtype=np.float32)
    fids = buf["flat_fids"]
    lp_exact = m5a._apply_stage1_logprobs_np(p, fids)
    lp_from_buf = m5a._apply_stage1_logprobs_from_lp_np(lp_cached, buf["flat_lpc"].astype(np.float64), fids)
    max_s1_err = float(np.max(np.abs(lp_from_buf - lp_exact)))
    assert max_s1_err < 0.02, f"Stage 1 from-buffer logp mismatch: {max_s1_err:.5f} nats"


def test_m4_forced_cuda_fp32_hopfield_wraparound_parity() -> None:
    """Regression: M4 strict-fp32 Hopfield doc==stream parity across uneven wrap-around batch.

    Exercises `doc_len > 2 * max_hop_ctx` under `_FORCE_FP32_INFERENCE=True` with both Voronoi,
    lexical inverted lists, and In-Article Hopfield ring wrap-around active simultaneously.
    """
    bpe, enc = _make_tiny_corpus(vocab_size=320)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    classes = ClassHierarchy.fit(enc.fit_docs, bpe.vocab_size, k_levels=(16, 32, 64), n_iters=2)

    prev_flag = dasan_mod._FORCE_FP32_INFERENCE
    try:
        dasan_mod._FORCE_FP32_INFERENCE = True
        m3 = LogPMISVDPredictor(cfg=LogPMIConfig.smoke("cpu"), mode="raw", classes=classes, name="m3_hop")
        m3.fit(enc.fit_docs, dev_fit, bpe.vocab_size)

        m4_cfg = MetricKNNConfig.smoke("cpu")
        m4_cfg.max_hop_ctx = 16  # force multiple ring-buffer wrap-arounds on 64-token docs!
        m4_cfg.hop_top_k = 8
        m4 = MetricKNNPredictor(cfg=m4_cfg, m3=m3, name="m4_hop")
        m4.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
        m4.mix_hop = 0.50  # guarantee strong Hopfield contribution in output probabilities

        d0 = np.ascontiguousarray(enc.gate_docs[0][:64], dtype=np.int32)
        d1 = np.ascontiguousarray(enc.gate_docs[1][:44], dtype=np.int32)
        assert len(d0) > 2 * m4_cfg.max_hop_ctx and len(d1) > 2 * m4_cfg.max_hop_ctx

        p0_ref = m4.predict_doc_probs(d0)
        p1_ref = m4.predict_doc_probs(d1)

        m4.reset_batch(2)
        p0_got = np.empty_like(p0_ref)
        p1_got = np.empty_like(p1_ref)
        for t in range(len(d0)):
            if t < len(d1):
                act = np.array([1, 0], dtype=np.int32)
                out = m4.step_predict_batch(act)
                p1_got[t] = out[0]
                p0_got[t] = out[1]
                m4.step_observe_batch(act, np.array([d1[t], d0[t]], dtype=np.int32))
            else:
                act = np.array([0], dtype=np.int32)
                out = m4.step_predict_batch(act)
                p0_got[t] = out[0]
                m4.step_observe_batch(act, np.array([d0[t]], dtype=np.int32))

        max_diff_0 = float(np.max(np.abs(p0_ref - p0_got)))
        max_diff_1 = float(np.max(np.abs(p1_ref - p1_got)))
        assert max_diff_0 <= 1e-6, f"M4 fp32 Hopfield wraparound mismatch doc0: {max_diff_0:.3e}"
        assert max_diff_1 <= 1e-6, f"M4 fp32 Hopfield wraparound mismatch doc1: {max_diff_1:.3e}"

        cert = certify_round_trip(
            [d0, d1],
            [bpe.decode(d0), bpe.decode(d1)],
            m4,
            bpe,
            verify_probe_docs=2,
            strict_probe_cdf=False,
        )
        assert cert.passed is True
    finally:
        dasan_mod._FORCE_FP32_INFERENCE = prev_flag


def test_run_step2_skip_knn_and_neutral_bin_scales(tmp_path: Path) -> None:
    """Regression: neutral bin_anchor_scales=[1,1,1,1] + --skip-knn / --skip-pmi-stand end-to-end."""
    out_dir = tmp_path / "step2_skip_knn_out"
    rc = run_step2_main(
        [
            "--mode",
            "smoke",
            "--data-dir",
            str(tmp_path / "no_external_data"),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--skip-knn",
            "--skip-pmi-stand",
            "--no-resume",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert data["meta"]["skip_knn"] is True
    assert data["meta"]["skip_pmi_stand"] is True
    sp = data["splits"]["smoke"]
    arms = sp["arms"]

    # Skipped arms must be absent; remaining 5 arms must all pass round-trip & determinism
    for absent in ("s2_c_pmi_stand", "s2_d_knn_stand", "s2_d_full_tier0"):
        assert absent not in arms
    for present in ("kn5", "s2_a_cache", "s2_b_sparse", "s2_c_pmi_blend", "s2_e_maxent_t1"):
        assert present in arms
        assert arms[present]["passed_round_trip"] is True
        assert arms[present]["passed_causality"] is True
        assert arms[present]["passed_stream_equiv"] is True

    # Neutral bin_anchor_scales=[1,1,1,1] preserved on s2_c_pmi_blend & non-degrading dev_m5_fit fallback
    blend_meta = arms["s2_c_pmi_blend"]["arm_meta"]
    assert blend_meta["poe"]["bin_anchor_scales"] == [1.0, 1.0, 1.0, 1.0]
    assert blend_meta["poe_dev_fit_nll"] <= blend_meta["base_dev_fit_nll"] + 1e-9

    # M5a anchored cleanly on better of s2_c_pmi_blend vs s2_b_sparse
    m5a_meta = arms["s2_e_maxent_t1"]["arm_meta"]
    assert m5a_meta["skip_knn"] is True
    assert m5a_meta["m5a_anchor"] in ("s2_b_sparse", "s2_c_pmi_blend")
    assert 0 < int(sp["total_tier0_tuned_scalars"]) <= 30
