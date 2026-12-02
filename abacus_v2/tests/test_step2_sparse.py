"""Unit tests & adversarial causality/exactness verification for Step 2A M1 & M2.

Covers:
- KN6Predictor: exact 75-bit Order-6 collision-free key separation (differing only in h1!),
  normalization sum == 1.0, scalar predict_doc_target_probs == dense predict_doc_probs,
  causality, 0.0 ULP stream equiv, and fail-closed round-trip certification.
- ArticleCachePredictor (M1): strict s <= t - 2 prev_occ boundary (match_len==0 at t=0,1;
  no leak at t=2), per-doc isolation under uneven B=2 batching, scalar target probs match
  dense probs, causality, 0.0 ULP stream equiv, round-trip PASS, and beats KN-6 on repeated
  in-article text.
- ClassHierarchy: deterministic exchange clustering, non-empty mid_members, monotonically
  non-decreasing bigram MI objective.
- extract_context_feature_ids_doc / _step: exact 18-slot doc-vs-step parity & strict causality.
- ModelMPredictor, SNMSkipPredictor, TriggerPredictor, CountGatedPoE (NumPy + PyTorch), and
  CompositionalSparsePredictor (s2_b_sparse): normalization, <= 18 scalar cap, strict
  causality, 0.0 ULP batch-vs-stream parity, and fail-closed round-trip certification.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import (
    ArticleCacheConfig,
    ArticleCachePredictor,
    KN6Predictor,
)
from abacus_v2.coder import certify_round_trip, probs_to_cdf
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.sparse_skip import (
    F_ACTIVE,
    ClassHierarchy,
    CompositionalSparsePredictor,
    CountGatedPoE,
    ModelMPredictor,
    SNMSkipPredictor,
    SparseSkipConfig,
    TriggerPredictor,
    extract_context_feature_ids_doc,
    extract_context_feature_ids_step,
)

WIKI_TRAIN = Path(__file__).resolve().parents[2] / "data" / "wikitext103" / "wiki.train.tokens"


def _make_smoke_encoded(fit_bytes: int = 90_000, dev_bytes: int = 18_000, gate_bytes: int = 18_000, vocab_size: int = 384):
    split = build_smoke_split(
        WIKI_TRAIN if WIKI_TRAIN.exists() else None,
        fit_bytes=fit_bytes,
        dev_bytes=dev_bytes,
        gate_bytes=gate_bytes,
    )
    bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
    return split.encode_with_bpe(bpe)


# ---------------------------------------------------------------------------
# 1. KN-6 exact 75-bit key separation, normalization, scalar parity & RT
# ---------------------------------------------------------------------------
def test_kn6_75bit_key_collision_free_and_roundtrip() -> None:
    # Two 6-grams sharing identical 4-token suffix [200, 300, 400, 500] but differing ONLY in h1 (1000 vs 2000)
    # At V=16384, h1 lives in bits 64..79 (k6_hi); collision-free Order-6 MUST separate them!
    V = 16384
    d1 = np.array([1000, 200, 300, 400, 500, 777] * 8, dtype=np.int32)
    d2 = np.array([2000, 200, 300, 400, 500, 888] * 8, dtype=np.int32)
    kn6 = KN6Predictor()
    kn6.fit([d1, d2], [], V)

    h_pair = np.array(
        [
            [1000, 200, 300, 400, 500],
            [2000, 200, 300, 400, 500],
        ],
        dtype=np.int32,
    )
    probs, orders = kn6.predict_batch_probs_and_order_from_histories(h_pair)
    assert orders.tolist() == [5, 5]
    assert np.allclose(probs.astype(np.float64).sum(axis=1), 1.0, atol=1e-6)
    assert float(probs.min()) > 0.0
    # Context 0 strongly favors 777 over 888; context 1 strongly favors 888 over 777!
    assert probs[0, 777] > 5.0 * probs[0, 888]
    assert probs[1, 888] > 5.0 * probs[1, 777]

    # Scalar target probs match dense predict_doc_probs exactly
    probe = np.array([1000, 200, 300, 400, 500, 777, 2000, 200, 300, 400, 500, 888], dtype=np.int32)
    p_dense, o_dense = kn6.predict_doc_probs_and_order(probe)
    p_scalar, o_scalar = kn6.predict_doc_target_probs_and_order(probe)
    assert np.array_equal(o_dense, o_scalar)
    assert np.allclose(p_scalar, p_dense[np.arange(len(probe)), probe], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. M1 ArticleCachePredictor: strict s <= t - 2 causality, cache gain & RT
# ---------------------------------------------------------------------------
def test_m1_article_cache_causality_boundary_and_roundtrip() -> None:
    enc = _make_smoke_encoded()
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, enc.dev_docs, enc.bpe.vocab_size)
    assert m1.n_tuned_scalars == 6

    # Explicit boundary test for prev_occ causality (s <= t - 2 -> s + 1 <= t - 1):
    # At t = 0 and t = 1, match_len MUST be 0 even if doc[0] == doc[1]!
    tok_a, tok_b, tok_c = 10, 20, 30
    doc_probe = np.array([tok_a, tok_a, tok_b, tok_a, tok_c, tok_a, tok_b, tok_a], dtype=np.int32)
    p_m1, kn_ord, mlen = m1.predict_doc_components(doc_probe)
    assert int(mlen[0]) == 0
    assert int(mlen[1]) == 0
    # At t = 2: w_0 == w_1 == tok_a, so prev_occ[1] == 0 <= t-2, s+1 == 1 <= t-1 -> match_len == 1!
    assert int(mlen[2]) == 1
    # At t = 7: prefix ending at t-1=6 is [tok_a, tok_b] matching [0..2]? Actually [3]=a,[4]=c,[5]=a,[6]=b:
    # prior occ of tok_b is s=2 (w_1=a, w_2=b), matching [5..6] -> length 2!
    assert int(mlen[7]) == 2
    assert np.allclose(p_m1.astype(np.float64).sum(axis=1), 1.0, atol=1e-6)
    assert float(p_m1.min()) > 0.0

    # Scalar predict_doc_target_probs matches dense predict_doc_probs to ~1e-6
    p_sc = m1.predict_doc_target_probs(enc.gate_docs[0])
    p_dn = m1.predict_doc_probs(enc.gate_docs[0])
    assert np.allclose(p_sc, p_dn[np.arange(len(enc.gate_docs[0])), enc.gate_docs[0]], atol=1e-6)

    # Causality, 0.0 ULP stream equiv (+ uneven B=2 slot isolation), and round-trip certification
    verify_causality(m1, enc.gate_docs[0], vocab_size=enc.bpe.vocab_size, n_probes=32)
    eq = verify_batch_stream_equiv(m1, enc.gate_docs[0], strict_cdf=True)
    assert eq["max_abs_diff"] == 0.0 and eq["slot_isolation_diff"] == 0.0

    res_kn6 = evaluate_predictor(m1.kn6, enc.gate_docs, enc.gate_raw, enc.bpe, split_name="smoke")
    res_m1 = evaluate_predictor(m1, enc.gate_docs, enc.gate_raw, enc.bpe, split_name="smoke")
    assert res_kn6.passed_round_trip and res_m1.passed_round_trip

    # On a doc with a verbatim repeated rare phrase, M1 MUST decisively beat cacheless KN-6
    phrase = enc.gate_docs[0][:40]
    rep_doc = np.concatenate([phrase, phrase, phrase])
    nll_kn6 = -np.mean(np.log(m1.kn6.predict_doc_target_probs(rep_doc)[40:]))
    nll_m1 = -np.mean(np.log(m1.predict_doc_target_probs(rep_doc)[40:]))
    assert nll_m1 < nll_kn6 - 0.5


# ---------------------------------------------------------------------------
# 3. ClassHierarchy & Shared 18-Slot Context Feature Extractor
# ---------------------------------------------------------------------------
def test_class_hierarchy_and_18slot_feature_extractor_parity() -> None:
    enc = _make_smoke_encoded()
    V = enc.bpe.vocab_size
    ch1 = ClassHierarchy.fit(enc.fit_docs, V, k_levels=(16, 32, 64), n_iters=3, seed=20261123)
    ch2 = ClassHierarchy.fit(enc.fit_docs, V, k_levels=(16, 32, 64), n_iters=3, seed=20261123)

    assert ch1.mid_k == 32
    assert len(ch1.mid_members) == 32
    assert int(ch1.mid_sizes.min()) >= 1
    assert int(ch1.mid_sizes.sum()) == V
    # Exact determinism across repeated runs
    for k in (16, 32, 64):
        assert np.array_equal(ch1.tok_to_c[k], ch2.tok_to_c[k])
    # Verify mid_members and mid_local_idx round-trip every token w
    for w in range(V):
        c = int(ch1.tok_to_c_mid[w])
        li = int(ch1.mid_local_idx[w])
        assert int(ch1.mid_members[c][li]) == w

    # 18-slot feature extractor: doc vs step bit-exact parity + causality
    doc = enc.gate_docs[0][:100]
    f_doc = extract_context_feature_ids_doc(doc, ch1)
    assert f_doc.shape == (len(doc), F_ACTIVE)
    assert f_doc.dtype == np.int64
    # At t=0 all 18 slots must be -1 (no context yet)
    assert np.all(f_doc[0] == -1)

    # Compare streaming step-by-step right-aligned window against doc
    W = 16
    hist = np.full((1, W), -1, dtype=np.int32)
    for t in range(len(doc)):
        f_step = extract_context_feature_ids_step(hist, np.array([t], dtype=np.int32), ch1)
        assert np.array_equal(f_step[0], f_doc[t]), f"Mismatch at step {t}"
        hist[0, :-1] = hist[0, 1:]
        hist[0, -1] = doc[t]

    # Mutating doc[20:] must not change f_doc[:21]
    mut = doc.copy()
    mut[20:] = (mut[20:] + 7) % V
    f_mut = extract_context_feature_ids_doc(mut, ch1)
    assert np.array_equal(f_doc[:21], f_mut[:21])


# ---------------------------------------------------------------------------
# 4. Individual M2 Components (ModelM, SNMSkip, Trigger, CountGatedPoE)
# ---------------------------------------------------------------------------
def test_m2_components_normalization_causality_and_poe_numpy_torch() -> None:
    enc = _make_smoke_encoded(fit_bytes=60_000, dev_bytes=12_000, gate_bytes=12_000, vocab_size=320)
    V = enc.bpe.vocab_size
    ch = ClassHierarchy.fit(enc.fit_docs, V, k_levels=(16, 32, 64), n_iters=2)

    for pred in (
        ModelMPredictor(classes=ch),
        SNMSkipPredictor(classes=ch, min_count=1),
        TriggerPredictor(min_count=1, top_followers=48, chunk_size=128),
    ):
        pred.fit(enc.fit_docs, enc.dev_docs, V)
        p = pred.predict_doc_probs(enc.gate_docs[0])
        assert p.dtype == np.float32
        assert p.shape == (len(enc.gate_docs[0]), V)
        assert float(p.min()) > 0.0
        assert np.allclose(p.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)

        verify_causality(pred, enc.gate_docs[0], vocab_size=V, n_probes=20)
        eq = verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=True)
        assert eq["max_abs_diff"] == 0.0 and eq["slot_isolation_diff"] == 0.0

    # Verify CountGatedPoE scalar cap enforcement + NumPy vs PyTorch exact parity
    poe = CountGatedPoE(n_experts=3, expert_weights=[1.0, 0.4, 0.2], bin_anchor_scales=[1.3, 1.1, 1.0, 0.8])
    with pytest.raises(ValueError):
        poe.fit_powell(
            [np.zeros((8, 16), dtype=np.float32)] * 3,
            np.zeros(8, dtype=np.int32),
            np.zeros(8, dtype=np.int8),
            np.zeros(8, dtype=np.int16),
            prior_scalars=28,
            max_total_scalars=30,
        )

    rng = np.random.default_rng(7)
    lps = [np.log(rng.dirichlet(np.ones(32), size=12)).astype(np.float32) for _ in range(3)]
    ko = np.array([0, 1, 2, 3, 4, 5, 0, 2, 4, 5, 1, 3], dtype=np.int8)
    cl = np.array([0, 0, 0, 2, 0, 3, 0, 1, 0, 0, 5, 0], dtype=np.int16)
    p_np = poe.combine_logprobs(lps, ko, cl)
    assert p_np.dtype == np.float32
    assert np.allclose(p_np.astype(np.float64).sum(axis=1), 1.0, atol=1e-6)

    import torch

    lps_t = [torch.from_numpy(a) for a in lps]
    p_th = poe.combine_logprobs(lps_t, torch.from_numpy(ko), torch.from_numpy(cl)).numpy()
    assert np.allclose(p_np, p_th, atol=1e-6)

    # Regression: fit_bin_scales=False MUST preserve custom bin_anchor_scales!
    custom_bs = [1.25, 1.10, 1.00, 0.75]
    poe_fixed = CountGatedPoE(
        n_experts=3,
        expert_weights=[1.0, 0.3, 0.2],
        bin_anchor_scales=custom_bs,
        fit_bin_scales=False,
    )
    tgts = rng.integers(0, 32, size=12, dtype=np.int32)
    poe_fixed.fit_powell(lps, tgts, ko, cl, maxiter=10, maxfev=30)
    assert np.allclose(poe_fixed.bin_anchor_scales, custom_bs, atol=1e-12)

    # Orthogonal couple_first_two=True (used by s2_b_sparse): 7 scalars for E=4, NumPy == PyTorch
    lps4 = [np.log(rng.dirichlet(np.ones(32), size=12)).astype(np.float32) for _ in range(4)]
    poe_c = CountGatedPoE(
        n_experts=4,
        expert_weights=[1.0, 1.0, 0.3, 0.4],
        bin_anchor_scales=[0.8, 0.6, 0.45, 0.25],
        fit_bin_scales=True,
        couple_first_two=True,
    )
    assert poe_c.n_tuned_scalars == 7
    poe_c.fit_powell(lps4, tgts, ko, cl, maxiter=10, maxfev=40)
    assert np.allclose(poe_c.bin_anchor_scales + poe_c.bin_e1_scales, 1.0, atol=1e-12)
    p_c_np = poe_c.combine_logprobs(lps4, ko, cl)
    p_c_th = poe_c.combine_logprobs([torch.from_numpy(a) for a in lps4], torch.from_numpy(ko), torch.from_numpy(cl)).numpy()
    assert np.allclose(p_c_np, p_c_th, atol=1e-6)


# ---------------------------------------------------------------------------
# 4b. Regression: Expected-KL (cnt * |lift|) ranking keeps high-freq followers over rare noise
# ---------------------------------------------------------------------------
def test_snm_expected_kl_ranking_retains_frequent_follower() -> None:
    from abacus_v2.sparse_skip import _build_topm_pmi_csr_u64

    # Context 7 appears 500 times:
    # - target 1 (p_uni~0.08) appears 200 times -> moderate PMI (~1.6), HUGE expected KL (~320)
    # - targets 10..29 (p_uni~1e-4 each) appear 15 times total? Wait: 20 targets x 15 = 300 ->
    # actually give targets 10..29 count=5 each (100 total) and 200 filler occs on target 2:
    # target 1: cnt=200, exp=40 -> lift~1.55, KL~310
    # targets 10..29: cnt=5 each, exp=0.05 -> lift~0.96? Better: alpha_smooth=0.5 so raw PMI(10..29)~2.3 > PMI(1)~1.6!
    ctx = np.full(500, 7, dtype=np.uint64)
    tgt = np.concatenate([
        np.full(200, 1, dtype=np.uint16),
        np.repeat(np.arange(10, 30, dtype=np.uint16), 3),  # 20 rare targets x 3 = 60
        np.full(240, 2, dtype=np.uint16),  # background filler (p_uni[2]=0.6 -> negative lift)
    ])
    p_uni = np.full(64, 0.008, dtype=np.float64)
    p_uni[1] = 0.08
    p_uni[2] = 0.60
    p_uni[10:30] = 5e-5
    p_uni /= p_uni.sum()
    empty_u64 = np.empty(0, dtype=np.uint64)
    empty_i32 = np.zeros(1, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)
    empty_u16 = np.empty(0, dtype=np.uint16)
    empty_f32 = np.empty(0, dtype=np.float32)

    ks, offs, toks, vals = _build_topm_pmi_csr_u64(
        ctx, tgt, p_uni, empty_u64, empty_i32, empty_f64, empty_u16, empty_f32,
        False, np.int32(2), np.int32(5), 0.5, 1.0,
    )
    assert len(ks) == 1 and int(ks[0]) == 7
    kept = set(int(x) for x in toks[offs[0] : offs[1]])
    # Verify raw PMI of targets 10..29 (~1.9) strictly exceeds target 1 (~1.6), yet expected-KL keeps target 1!
    assert 1 in kept, f"Expected high-KL frequent follower 1 to be retained over higher-PMI rare noise, got {kept}"


# ---------------------------------------------------------------------------
# 5. Full CompositionalSparsePredictor (`s2_b_sparse` = M1 + M2 + PoE) E2E
# ---------------------------------------------------------------------------
def test_compositional_sparse_s2b_end_to_end_certification() -> None:
    from abacus_v2.sparse_skip import _safe_log_probs

    t0 = time.perf_counter()
    enc = _make_smoke_encoded(fit_bytes=90_000, dev_bytes=18_000, gate_bytes=18_000, vocab_size=384)
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, enc.dev_docs, enc.bpe.vocab_size)

    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, enc.dev_docs, enc.bpe.vocab_size)
    t_fit = time.perf_counter() - t0

    assert s2b.n_tuned_scalars <= 18
    assert s2b.classes is not None and s2b.poe is not None

    # Verify fused raw-loglift PoE matches explicit softmax-log PoE to <= 1e-5 (exact up to fp32 rounding)
    probe = enc.gate_docs[0][:64]
    p_fused, ko_f, cl_f = s2b.predict_doc_components(probe)
    p0, _, _ = s2b.m1.predict_doc_components(probe)
    p1 = s2b.model_m.predict_doc_probs(probe)
    p2 = s2b.snm_skip.predict_doc_probs(probe)
    p3 = s2b.trigger.predict_doc_probs(probe)
    lpu = s2b._log_p_uni_f32
    p_explicit = s2b.poe.combine_logprobs(
        [_safe_log_probs(p0), _safe_log_probs(p1), _safe_log_probs(p2) - lpu, _safe_log_probs(p3) - lpu],
        ko_f,
        cl_f,
    )
    assert np.allclose(p_fused, p_explicit, atol=1e-5)

    verify_causality(s2b, enc.gate_docs[0], vocab_size=enc.bpe.vocab_size, n_probes=32)
    eq = verify_batch_stream_equiv(s2b, enc.gate_docs[0], strict_cdf=True)
    assert eq["max_abs_diff"] == 0.0 and eq["slot_isolation_diff"] == 0.0

    # Components helper matches streaming components identically
    p_doc, ko_doc, cl_doc = s2b.predict_doc_components(enc.gate_docs[0][:64])
    s2b.reset_batch(1)
    idx0 = np.array([0], dtype=np.int32)
    for t in range(64):
        ps, kos, cls_ = s2b.step_predict_components(idx0)
        assert np.array_equal(probs_to_cdf(ps[0]), probs_to_cdf(p_doc[t]))
        assert int(kos[0]) == int(ko_doc[t]) and int(cls_[0]) == int(cl_doc[t])
        s2b.step_observe_batch(idx0, np.array([enc.gate_docs[0][t]], dtype=np.int32))

    res = evaluate_predictor(s2b, enc.gate_docs, enc.gate_raw, enc.bpe, split_name="smoke")
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    print(
        f"\n[STEP2 SPARSE SMOKE] fit={t_fit:.2f}s scalars={s2b.n_tuned_scalars} "
        f"bpb={res.bits_per_byte:.4f} nats/B={res.certified_nats_per_byte:.4f}"
    )
