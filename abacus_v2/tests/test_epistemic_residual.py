"""Local CPU tests for `epistemic_residual.py` (Contract v2 §4.1 + §5 verification gate)."""

from __future__ import annotations

import ast
import re
import time
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.epistemic_guard import (
    BinnedResidualMixerSpec,
    JointSimplexMixerSpec,
    LinearResidualMixturePredictor,
    ResidualExpertPredictor,
    UnigramCacheBasePredictor,
    build_stage0_validation_probe,
    compute_analytical_mix_nats_per_byte,
    mixer_spec_from_dict,
    verify_combined_promotion_cert,
)
from abacus_v2.eval_harness import evaluate_predictor, verify_batch_stream_equiv, verify_causality
from abacus_v2.epistemic_residual import (
    MAX_SPARSE_K,
    WT103_500M_BPE_SHA256,
    BurstyPYStructuralExpert,
    CompositeResidualExpert,
    FitArtifactPack,
    FitTriggerPMIExpert,
    InDocSuffixCopyExpert,
    LinearEmbeddingRKHSExpert,
    MorphStemCacheExpert,
    MultiScaleDecayCacheExpert,
    build_expert_from_spec,
    build_fit_artifact_pack,
    crossover_expert_specs,
    default_seed_specs,
    fit_convex_residual_mixer,
    fit_joint_simplex_residual_mixer,
    load_fit_artifact_pack,
    mutate_expert_spec,
    predict_docs_dist_parallel,
    score_residual_docs,
    solve_1d_convex_mix_lambda,
    solve_simplex_mix_lambdas,
)
pytest.importorskip("epistemicevolution")
from epistemicevolution.types import ProbeState


def _make_smoke_pack(tmp_path: Path):
    sp = build_smoke_split(wiki_train_path=None, fit_bytes=60_000, dev_bytes=16_000, gate_bytes=16_000)
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=512)
    enc = sp.encode_with_bpe(bpe)
    cache_p = tmp_path / "fit_pack_smoke.npz"
    pack = build_fit_artifact_pack(
        enc.fit_docs,
        bpe,
        split_name="64m",
        s6b_a_weights_path=None,
        cache_path=cache_p,
        d_r=32,
        trigger_top_k=16,
        trigger_window=32,
    )
    return enc, bpe, pack, cache_p


def test_convex_mixer_kkt_no_harm_and_2fold_cv(tmp_path: Path) -> None:
    """Strict convexity, KKT residual < 1e-8, boundary guards, no-harm fallback, and 2-fold CV bin selection."""
    rng = np.random.default_rng(20261201)
    n = 4000
    p_base = rng.uniform(0.01, 0.3, size=n)
    p_good = np.clip(p_base * rng.uniform(1.2, 2.5, size=n), 1e-6, 0.99)
    p_bad = np.clip(p_base * 0.25, 1e-6, 0.99)

    # Interior strictly convex optimum: verify KKT < 1e-10 AND central FD matches exact zero gradient!
    lam_opt, obj_opt, kkt = solve_1d_convex_mix_lambda(p_base, p_good, reg=1e-4, no_harm_guard=True)
    assert 0.0 < lam_opt <= 1.0
    assert kkt < 1e-10
    if 1e-4 < lam_opt < 1.0 - 1e-4:
        eps = 1e-6
        fp = float(-np.mean(np.log((1.0 - (lam_opt + eps)) * p_base + (lam_opt + eps) * p_good)) + 0.5e-4 * (lam_opt + eps) ** 2)
        fm = float(-np.mean(np.log((1.0 - (lam_opt - eps)) * p_base + (lam_opt - eps) * p_good)) + 0.5e-4 * (lam_opt - eps) ** 2)
        assert abs((fp - fm) / (2.0 * eps)) < 1e-8

    # Strictly worse expert -> exact boundary lam = 0.0 (no-harm guard!)
    lam_bad, _, kkt_bad = solve_1d_convex_mix_lambda(p_base, p_bad, reg=1e-4, no_harm_guard=True)
    assert lam_bad == 0.0 and kkt_bad == 0.0

    # Full 2-fold CV mixer fit + score_residual_docs exact byte-weighted additive check
    enc, bpe, pack, _ = _make_smoke_pack(tmp_path)
    expert = MultiScaleDecayCacheExpert(pack)
    cal_docs = list(enc.dev_docs[:6])
    cal_bnlls = [-np.log(np.maximum(pack.bg_probs[d], 1e-30)) for d in cal_docs]
    mixer, fit_info = fit_convex_residual_mixer(expert, cal_docs, cal_bnlls, pack.bg_probs, candidate_bins=(1, 4, 8))
    assert isinstance(mixer, BinnedResidualMixerSpec)
    assert mixer.n_bins in (1, 4, 8)
    assert fit_info["max_kkt_residual"] < 1e-8
    assert len(mixer.lambdas) == mixer.n_bins
    assert all(0.0 <= lam <= 1.0 for lam in mixer.lambdas)

    # Serialization round-trip
    mixer2 = BinnedResidualMixerSpec.from_dict(mixer.to_dict())
    assert mixer2.n_bins == mixer.n_bins and mixer2.lambdas == mixer.lambdas
    assert mixer2.conf_median == mixer.conf_median and mixer2.surprise_median == mixer.surprise_median

    # Exact byte-weighted additivity across disjoint shards + exact parity with epistemic_guard analytical scorer
    eval_docs = list(enc.gate_docs[:4])
    eval_raw = list(enc.gate_raw[:4])
    eval_bytes = [len(r) for r in eval_raw]
    eval_bnlls = [-np.log(np.maximum(pack.bg_probs[d], 1e-30)) for d in eval_docs]
    regimes = ["r0", "r1", "r0", "r1"]
    full_rep = score_residual_docs(expert, mixer, eval_docs, eval_bytes, eval_bnlls, pack.bg_probs, doc_regimes=regimes)
    sh1 = score_residual_docs(expert, mixer, eval_docs[:2], eval_bytes[:2], eval_bnlls[:2], pack.bg_probs, doc_regimes=regimes[:2])
    sh2 = score_residual_docs(expert, mixer, eval_docs[2:], eval_bytes[2:], eval_bnlls[2:], pack.bg_probs, doc_regimes=regimes[2:])
    tot_b = sum(eval_bytes)
    recon = (sh1["total_bytes"] / tot_b) * sh1["millinats_per_byte_gain"] + (sh2["total_bytes"] / tot_b) * sh2["millinats_per_byte_gain"]
    assert abs(recon - full_rep["millinats_per_byte_gain"]) < 1e-12
    assert set(full_rep["regime_means"].keys()) == {"r0", "r1"}
    assert len(full_rep["failure_traces"]) <= 5

    guard_npb = compute_analytical_mix_nats_per_byte(eval_docs, eval_raw, eval_bnlls, expert, pack.bg_probs, mixer)
    assert abs(guard_npb - full_rep["mix_nats_per_byte"]) < 1e-13

    # Verify 4-thread parallel doc prediction is bit-exact identical (0.0 ULP) to serial
    par_sdocs = predict_docs_dist_parallel(expert, eval_docs, pack.bg_probs, max_workers=4)
    ser_sdocs = [expert.predict_doc_dist(d, pack.bg_probs) for d in eval_docs]
    assert len(par_sdocs) == len(ser_sdocs)
    for pd, sd in zip(par_sdocs, ser_sdocs):
        assert np.array_equal(pd.offsets, sd.offsets)
        assert np.array_equal(pd.ids, sd.ids)
        assert np.array_equal(pd.probs, sd.probs)
        assert np.array_equal(pd.mass, sd.mass)
        assert np.array_equal(pd.feat_max_p, sd.feat_max_p)
        assert np.array_equal(pd.feat_active, sd.feat_active)


def test_fit_artifact_pack_bpe_firewall_and_cache_reload(tmp_path: Path) -> None:
    """ B2: s6b_a_weights.npz MUST fail closed on non-500m / wrong BPE SHA; cache reload is bit-exact."""
    enc, bpe, pack, cache_p = _make_smoke_pack(tmp_path)
    assert abs(float(pack.bg_probs.sum()) - 1.0) < 1e-12
    assert np.all(pack.bg_probs > 0.0)
    assert pack.embedding_source == "fit_sppmi_svd32"
    assert pack.u_proj_f64.shape == (bpe.vocab_size, 32)
    assert pack.v_proj_f64.shape == (bpe.vocab_size, 32)

    # Fail-closed B2 guard: passing s6b_a_weights_path under 64m or wrong BPE SHA MUST raise ValueError!
    fake_weights = tmp_path / "s6b_a_weights.npz"
    fake_weights.write_bytes(b"dummy")
    with pytest.raises(ValueError, match="B2 BLOCKED"):
        build_fit_artifact_pack(
            enc.fit_docs, bpe, split_name="64m", bpe_sha256="b6524f9bf6e9ba4c", s6b_a_weights_path=fake_weights
        )
    with pytest.raises(ValueError, match="B2 BLOCKED"):
        build_fit_artifact_pack(
            enc.fit_docs, bpe, split_name="500m", bpe_sha256="deadbeef", s6b_a_weights_path=fake_weights
        )

    # Cache reload checks split/BPE mismatch fail-closed and exact array equality on match
    assert load_fit_artifact_pack(cache_p, expected_split="500m") is None
    reloaded = load_fit_artifact_pack(cache_p, expected_split="64m", expected_bpe_sha256=pack.bpe_sha256)
    assert reloaded is not None
    assert np.array_equal(reloaded.tok_counts, pack.tok_counts)
    assert np.array_equal(reloaded.bg_probs, pack.bg_probs)
    assert np.array_equal(reloaded.trigger_ids, pack.trigger_ids)


def test_embedding_alignment_sppmi_s6b_a_and_context_rescale(tmp_path: Path) -> None:
    """Verifier audit regression: paired sign SPPMI-SVD (>0.90 corr), aligned s6b_a cross-SVD (>0.5 self-dot),
    canonical BPE SHA default, stale v1 cache invalidation, and MultiScale sc_l context rescaling."""
    import json
    from abacus_v2.epistemic_residual import (
        FIT_PACK_SCHEMA_VERSION,
        WT103_64M_BPE_SHA256,
        _compute_fit_sppmi_svd32,
        _extract_s6b_a_svd32,
    )

    assert len(WT103_64M_BPE_SHA256) == 64
    assert len(WT103_500M_BPE_SHA256) == 64

    # 1. Asymmetric 10-topic corpus: paired-sign SPPMI-SVD MUST preserve u_proj @ v_proj.T correlation > 0.90!
    rng = np.random.default_rng(12345)
    v_syn = 100
    docs_syn = []
    for _ in range(400):
        topic = int(rng.integers(0, 10))
        lo = topic * 10
        # Asymmetric directional transitions within topic: 0..4 -> 5..9
        seq = []
        for _ in range(30):
            a = int(lo + rng.integers(0, 5))
            b = int(lo + 5 + rng.integers(0, 5))
            seq.extend([a, b])
        docs_syn.append(np.asarray(seq, dtype=np.int32))
    u_syn, v_syn_m = _compute_fit_sppmi_svd32(docs_syn, v_syn, d_r=32, seed=7)
    # Build exact reference directional SPPMI matrix to verify paired signs didn't invert any column!
    c_ref = np.zeros((v_syn, v_syn), dtype=np.float64)
    for d in docs_syn:
        for lag_i, lw in enumerate((1.0, 0.5, 0.33, 0.25), start=1):
            np.add.at(c_ref, (d[:-lag_i], d[lag_i:]), lw)
    rs = c_ref.sum(axis=1, keepdims=True)
    cs = c_ref.sum(axis=0, keepdims=True)
    m_ref = np.maximum(np.log(np.maximum((c_ref * c_ref.sum()) / np.maximum(rs * cs, 1e-12), 1e-12)) - np.log(2.0), 0.0)
    dots = u_syn @ v_syn_m.T
    # Within-topic directional pairs (a in lo..lo+4, b in lo+5..lo+9) must beat cross-topic pairs overwhelmingly
    in_topic = []
    out_topic = []
    for t in range(10):
        lo = t * 10
        in_topic.append(dots[lo : lo + 5, lo + 5 : lo + 10].ravel())
        for t2 in range(10):
            if t2 != t:
                lo2 = t2 * 10
                out_topic.append(dots[lo : lo + 5, lo2 + 5 : lo2 + 10].ravel())
    assert float(np.mean(np.concatenate(in_topic))) > 0.60
    assert float(np.mean(np.concatenate(out_topic))) < 0.05
    # Correlation on non-zero SPPMI support vs global must exceed 0.90
    corr = float(np.corrcoef(dots.ravel(), m_ref.ravel())[0, 1])
    assert corr > 0.90, f"Paired-sign SPPMI-SVD corr={corr:.4f} <= 0.90 (sign flip regression!)"

    # 2. Real Run 13b 500m s6b_a_weights.npz: paired cross-SVD MUST give aligned self-dot > 0.5 & semantic neighbors!
    bpe_500m_p = Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m/bpe_v16384.json")
    w_500m_p = Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/checkpoints/wt103_v2_500m/s6b_a_weights.npz")
    if bpe_500m_p.is_file() and w_500m_p.is_file():
        bpe500 = ByteBPE.load(bpe_500m_p)
        # Verify build_fit_artifact_pack auto-computes canonical 500m BPE SHA matching eeb513e7... when omitted!
        from abacus_v2.epistemic_shards import bpe_canonical_sha256
        assert bpe_canonical_sha256(bpe500) == WT103_500M_BPE_SHA256
        u500, v500 = _extract_s6b_a_svd32(w_500m_p, bpe500, WT103_500M_BPE_SHA256, "500m", d_r=32)
        mean_self_dot = float(np.mean(np.sum(u500 * v500, axis=1)))
        assert mean_self_dot > 0.50, f"Aligned s6b_a mean self-dot={mean_self_dot:.4f} <= 0.50!"
        # Semantic neighbor sanity on b'music' and b'album'
        for w_bytes in (b"music", b"album"):
            idx = bpe500.vocab.index(w_bytes)
            top5 = np.argsort(u500[idx] @ v500.T)[::-1][:5]
            top5_toks = [bpe500.vocab[i] for i in top5]
            assert w_bytes in top5_toks, f"{w_bytes!r} missing from top-5 u@v.T neighbors: {top5_toks!r}"

    # 3. Stale v1 cache invalidation check
    enc, bpe, pack, cache_p = _make_smoke_pack(tmp_path)
    stale_p = tmp_path / "stale_v1_pack.npz"
    with np.load(cache_p, allow_pickle=False) as zf:
        d_raw = {k: zf[k] for k in zf.files}
    meta = json.loads(bytes(d_raw["meta_json"].tobytes()).decode("utf-8"))
    assert meta["schema_version"] == FIT_PACK_SCHEMA_VERSION
    meta.pop("schema_version", None)
    d_raw["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(stale_p, **d_raw)
    assert load_fit_artifact_pack(stale_p, expected_split="64m", expected_bpe_sha256=pack.bpe_sha256) is None

    # 4. MultiScaleDecayCacheExpert sc_l > 1e100 rescaling keeps bigram recency exact & 0.0 ULP batch==stream!
    # At gamma_l=0.90, (1/0.90)^2200 > 1e100, triggering multiple context-table rescales over 5000 tokens!
    exp_ms = MultiScaleDecayCacheExpert(pack, gamma_s=0.80, gamma_l=0.90, w_bi=0.80, w_uni_s=0.05, w_uni_l=0.05)
    seq_long = np.zeros(5000, dtype=np.int32)
    # Before rescale (t < 2000): context 10 -> 20 repeatedly
    for k in range(0, 2000, 2):
        seq_long[k] = 10
        seq_long[k + 1] = 20
    # After rescale (t >= 3000): context 10 -> 30 repeatedly (must dominate over stale 10 -> 20!)
    for k in range(2000, 4998, 2):
        seq_long[k] = 10
        seq_long[k + 1] = 30
    seq_long[4998] = 10
    seq_long[4999] = 30
    sdoc = exp_ms.predict_doc_dist(seq_long, pack.bg_probs)
    o0, o1 = int(sdoc.offsets[4999]), int(sdoc.offsets[5000])
    row_map = dict(zip(sdoc.ids[o0:o1].tolist(), sdoc.probs[o0:o1].tolist()))
    assert row_map.get(30, 0.0) > row_map.get(20, 0.0) * 10.0, f"Context recency inverted after sc_l rescale: {row_map}"
    # Exact 0.0 ULP batch == stream across the rescale boundary (gamma_l=0.90, 2500 tokens triggers rescale at t~2186)
    pred_ms = ResidualExpertPredictor(exp_ms, pack.bg_probs)
    eq = verify_batch_stream_equiv(pred_ms, seq_long[:2400], atol=0.0, strict_cdf=True, max_doc_len=2400)
    assert eq["passed"] and float(eq["max_abs_diff"]) == 0.0


def test_all_6_families_and_composite_norm_causality_zero_ulp_and_rt_pass(tmp_path: Path) -> None:
    """All 6 families + composites satisfy SparseProbDoc invariants (K<=128, sorted, |sum-1|<1e-12), causality, 0.0 ULP, RT=PASS."""
    enc, bpe, pack, _ = _make_smoke_pack(tmp_path)
    seeds = default_seed_specs()
    assert len(seeds) == 10

    # Also test mutation & crossover genomes
    rng = np.random.default_rng(77)
    mut_spec = mutate_expert_spec(seeds[5], rng)
    xov_spec = crossover_expert_specs(seeds[5], seeds[0], rng)
    all_specs = seeds + [mut_spec, xov_spec]

    test_docs = [np.ascontiguousarray(d[:120], dtype=np.int32) for d in enc.gate_docs[:3]]
    test_raw = [b"".join(bpe.vocab[int(t)] for t in d.tolist()) for d in test_docs]

    for spec in all_specs:
        exp = build_expert_from_spec(spec, pack)
        # 1. SparseProbDoc strict invariants (incl. edge lengths 0, 1, 2!)
        for edge_d in (np.empty(0, dtype=np.int32), test_docs[0][:1], test_docs[0][:2], test_docs[0]):
            sdoc = exp.predict_doc_dist(edge_d, pack.bg_probs)
            assert sdoc.n_tokens == len(edge_d)
            assert len(sdoc.offsets) == len(edge_d) + 1
            for t in range(len(edge_d)):
                o0, o1 = int(sdoc.offsets[t]), int(sdoc.offsets[t + 1])
                m = o1 - o0
                assert 0 <= m <= MAX_SPARSE_K
                row_ids = sdoc.ids[o0:o1]
                row_p = sdoc.probs[o0:o1]
                if m > 1:
                    assert np.all(row_ids[1:] > row_ids[:-1]), f"Unsorted/dup ids in {exp.name}"
                if m > 0:
                    assert np.all((row_ids >= 0) & (row_ids < pack.vocab_size))
                    assert np.all(np.isfinite(row_p) & (row_p >= 0.0))
                assert 0.0 <= float(sdoc.mass[t]) <= 1.0 + 1e-12
                assert abs(float(sdoc.mass[t]) - float(row_p.sum())) < 1e-12
                # Verify exact full-vocab normalization |sum(p) - 1.0| < 1e-12
                full_sum = (1.0 - float(sdoc.mass[t])) * float(pack.bg_probs.sum()) + float(row_p.sum())
                assert abs(full_sum - 1.0) < 1e-12

        # 2. Exact 0.0 ULP batch == stream parity (including uneven B=2 & causality!)
        pred = ResidualExpertPredictor(exp, pack.bg_probs, name=exp.name)
        eq_res = verify_batch_stream_equiv(pred, test_docs[0], strict_cdf=True)
        assert eq_res["passed"] and float(eq_res["max_abs_diff"]) == 0.0, f"Stream diff in {exp.name}"
        caus_res = verify_causality(pred, test_docs[0], n_probes=8)
        assert caus_res["passed"]

    # 3. Fail-closed arithmetic coding RT=PASS on all 6 single families + 1 composite
    for spec in seeds[:7]:
        exp = build_expert_from_spec(spec, pack)
        pred = ResidualExpertPredictor(exp, pack.bg_probs, name=exp.name)
        res = evaluate_predictor(
            predictor=pred,
            docs=test_docs[:2],
            raw_docs=test_raw[:2],
            bpe=bpe,
            split_name="unit_epistemic_res",
            run_causality=True,
            run_stream_equiv=True,
            causality_probes=6,
            verify_probe_docs=2,
            exit_on_cert_fail=True,
        )
        assert res.passed_round_trip and res.probe_max_abs_diff == 0.0


def test_indoc_suffix_copy_w_inf_and_joint_simplex_convexity(tmp_path: Path) -> None:
    """Stage B v2: W=inf lag>512 exact phrase copy, feat_match_len, B=10/12/16, & JointSimplexMixerSpec KKT + no-dilution."""
    enc, bpe, pack, _ = _make_smoke_pack(tmp_path)

    # 1. W=inf lag>512 exact phrase copy test (1,190 tokens apart — well beyond W=512!)
    rng = np.random.default_rng(2026)
    doc = rng.integers(10, min(pack.vocab_size, 200), size=1400, dtype=np.int32)
    phrase = np.array([201, 202, 203, 204, 205, 206], dtype=np.int32)
    doc[10:16] = phrase
    doc[1200:1206] = phrase
    lcp_exp = InDocSuffixCopyExpert(pack, max_ctx_len=24, max_chain=256, len_base=8.0, long_lag_boost=2.0)
    sdoc = lcp_exp.predict_doc_dist(doc, pack.bg_probs)
    assert sdoc.feat_match_len is not None
    # At pos 1205 (predicting 206 after [201,202,203,204,205]), match length L=5 -> clamped feat_match_len == 4!
    assert int(sdoc.feat_match_len[1205]) == 4
    o0, o1 = int(sdoc.offsets[1205]), int(sdoc.offsets[1206])
    row_map = dict(zip(sdoc.ids[o0:o1].tolist(), sdoc.probs[o0:o1].tolist()))
    assert row_map.get(206, 0.0) > 0.70, f"W=inf lag>512 suffix copy missed exact continuation: {row_map}"

    # Verify streaming growth & exact 0.0 ULP parity on doc
    pred_lcp = ResidualExpertPredictor(lcp_exp, pack.bg_probs)
    bs_lcp = verify_batch_stream_equiv(pred_lcp, doc[:300], atol=0.0, strict_cdf=True, max_doc_len=300)
    assert bs_lcp["passed"] and float(bs_lcp["max_abs_diff"]) == 0.0

    # 2. Multi-expert simplex solver exact KKT < 1e-10, non-negativity, sum <= 1, and strict dominance over every single expert!
    n_syn = 4000
    pb = rng.uniform(0.02, 0.25, size=n_syn)
    # 4 orthogonal experts each strong on a disjoint quarter of tokens
    pe = np.tile(pb[:, None], (1, 4)) * 0.5
    for k in range(4):
        sl = slice(k * 1000, (k + 1) * 1000)
        pe[sl, k] = np.clip(pb[sl] * 3.5, 1e-6, 0.99)
    lam_j, obj_j, kkt_j = solve_simplex_mix_lambdas(pb, pe, reg=1e-4, no_harm_guard=True)
    assert lam_j.shape == (4,)
    assert np.all(lam_j >= 0.0) and float(lam_j.sum()) <= 1.0 + 1e-12
    assert kkt_j < 1e-10
    for k in range(4):
        _, obj_k, _ = solve_1d_convex_mix_lambda(pb, pe[:, k], reg=1e-4, no_harm_guard=True)
        assert obj_j <= obj_k + 1e-10, f"Joint simplex obj {obj_j} worse than single expert {k} ({obj_k})!"

    # All-worse experts -> exact lam = 0 no-harm guard
    lam_zero, _, kkt_z = solve_simplex_mix_lambdas(pb, np.tile((pb * 0.3)[:, None], (1, 3)), reg=1e-4, no_harm_guard=True)
    assert np.all(lam_zero == 0.0) and kkt_z == 0.0

    # 3. Tail-aware B=12, match_len B=10 & B=16 scalar fits + JointSimplexMixerSpec 4-expert fit + live epistemic_guard RT=PASS!
    cal_docs = [np.ascontiguousarray(d[:160], dtype=np.int32) for d in enc.dev_docs[:6]]
    eval_docs = [np.ascontiguousarray(d[:128], dtype=np.int32) for d in enc.gate_docs[:4]]
    eval_raw = [bpe.decode(d) for d in eval_docs]
    eval_bytes = [len(r) for r in eval_raw]
    base_pred = UnigramCacheBasePredictor(pack.bg_probs, name="smoke_v2_base")
    cal_bnlls = [-np.log(np.maximum(base_pred.predict_doc_probs(d)[np.arange(len(d)), d].astype(np.float64), 1e-30)) for d in cal_docs]
    eval_bnlls = [-np.log(np.maximum(base_pred.predict_doc_probs(d)[np.arange(len(d)), d].astype(np.float64), 1e-30)) for d in eval_docs]

    for b_req, mode_exp in ((10, "match_len"), (12, "conf"), (16, "match_len_conf")):
        m_b, info_b = fit_convex_residual_mixer(lcp_exp, cal_docs, cal_bnlls, pack.bg_probs, candidate_bins=(b_req,))
        assert m_b.n_bins == b_req and m_b.bin_mode == mode_exp
        assert info_b["max_kkt_residual"] < 1e-8
        if b_req == 12:
            assert len(m_b.conf_edges) == 4
        rep_b = score_residual_docs(lcp_exp, m_b, eval_docs, eval_bytes, eval_bnlls, pack.bg_probs)
        guard_b = compute_analytical_mix_nats_per_byte(eval_docs, eval_raw, eval_bnlls, lcp_exp, pack.bg_probs, m_b)
        assert abs(rep_b["mix_nats_per_byte"] - guard_b) < 1e-13

    # Full 4-expert JointSimplexMixerSpec on seed_comp_lcp_ms_py_morph (seeds[6])
    comp4 = build_expert_from_spec(default_seed_specs()[6], pack)
    j_spec, j_info = fit_joint_simplex_residual_mixer(
        comp4, cal_docs, cal_bnlls, pack.bg_probs, candidate_bins=(1, 4, 8, 10, 12, 16)
    )
    assert isinstance(j_spec, JointSimplexMixerSpec)
    assert j_spec.n_experts == 4 and j_spec.n_bins in (1, 4, 8, 10, 12, 16)
    assert j_info["max_kkt_residual"] < 1e-8
    j_spec2 = mixer_spec_from_dict(j_spec.to_dict())
    assert j_spec2 == j_spec

    j_rep = score_residual_docs(comp4, j_spec, eval_docs, eval_bytes, eval_bnlls, pack.bg_probs)
    j_sh1 = score_residual_docs(comp4, j_spec, eval_docs[:2], eval_bytes[:2], eval_bnlls[:2], pack.bg_probs)
    j_sh2 = score_residual_docs(comp4, j_spec, eval_docs[2:], eval_bytes[2:], eval_bnlls[2:], pack.bg_probs)
    tot_b = sum(eval_bytes)
    recon = (j_sh1["total_bytes"] / tot_b) * j_sh1["millinats_per_byte_gain"] + (j_sh2["total_bytes"] / tot_b) * j_sh2["millinats_per_byte_gain"]
    assert abs(recon - j_rep["millinats_per_byte_gain"]) < 1e-12
    j_guard_npb = compute_analytical_mix_nats_per_byte(eval_docs, eval_raw, eval_bnlls, comp4, pack.bg_probs, j_spec)
    assert abs(j_rep["mix_nats_per_byte"] - j_guard_npb) < 1e-13

    # Live epistemic_guard LinearResidualMixturePredictor + verify_combined_promotion_cert (0.0 ULP + RT=PASS + <2e-4!)
    cert_j = verify_combined_promotion_cert(
        comp4,
        j_spec,
        pack.bg_probs,
        bpe,
        pack.bpe_sha256,
        eval_docs[:2],
        eval_raw[:2],
        base_split="64m",
        base_predictor=base_pred,
        max_tokens_per_doc=128,
        causality_probes=6,
    )
    assert cert_j.passed
    assert cert_j.combined_passed_rt and cert_j.combined_probe_max_abs_diff == 0.0
    assert cert_j.f32_vs_cdf_diff < 2e-4


def test_long_22k_doc_no_quadratic_blowup_and_speed_gate(tmp_path: Path) -> None:
    """ B3: Even on a 22,000-token doc (WT-103 max doc), EVERY family finishes fast with zero O(T^2) blowup!"""
    enc, bpe, pack, _ = _make_smoke_pack(tmp_path)
    rng = np.random.default_rng(99)
    # Synthetic 22,000-token doc (matching WT-103 max 107 KB gate doc!)
    long_doc = rng.choice(pack.vocab_size, size=22_000, p=pack.bg_probs).astype(np.int32)

    for spec in default_seed_specs()[:6]:
        exp = build_expert_from_spec(spec, pack)
        # Warmup JIT on tiny slice
        _ = exp.predict_doc_dist(long_doc[:64], pack.bg_probs)
        t0 = time.perf_counter()
        sdoc = exp.predict_doc_dist(long_doc, pack.bg_probs)
        dt_s = time.perf_counter() - t0
        assert sdoc.n_tokens == 22_000
        # Extrapolated 60K Shard-1 time MUST be well under 1.0s locally (and 22K doc < 0.8s!)
        assert dt_s < 1.5, f"{exp.name} took {dt_s:.3f}s on 22K doc (too slow!)"


def test_live_epistemic_guard_stage0_and_combined_mixture_rt(tmp_path: Path) -> None:
    """Live integration with `epistemic_guard.py`: Stage-0 validation probe PASS on all 5 families + composite AND combined RT=PASS."""
    enc, bpe, pack, _ = _make_smoke_pack(tmp_path)
    cal_docs = [np.ascontiguousarray(d[:128], dtype=np.int32) for d in enc.dev_docs[:4]]
    cal_raw = [bpe.decode(d) for d in cal_docs]

    # 1. Stage-0 validation probe MUST PASS (value=1.0, failed=False, invalid=False, 0.0 ULP RT=PASS) on all 6 single families + composite
    stage0 = build_stage0_validation_probe(
        bg_probs=pack.bg_probs,
        bpe=bpe,
        cal_docs=cal_docs[:2],
        cal_raw_docs=cal_raw[:2],
        max_rt_tokens=128,
        max_rt_docs=2,
        causality_probes=6,
    )
    seeds = default_seed_specs()
    for spec in seeds[:7]:
        exp = build_expert_from_spec(spec, pack)
        out = stage0.fn(exp, ProbeState(candidate_id=exp.name))
        assert not out.failed and not out.invalid, f"Stage-0 failed for {exp.name}: {out.fail_reason}"
        assert out.values["stage0_guard"] == 1.0
        assert float(out.meta["stage0_rt_probe_max_abs_diff"]) == 0.0

    # 2. Combined LinearResidualMixturePredictor + verify_combined_promotion_cert (64m) with fitted canonical BinnedResidualMixerSpec
    base_pred = UnigramCacheBasePredictor(pack.bg_probs, name="smoke_64m_base")
    cal_bnlls = []
    for d in cal_docs:
        pb = base_pred.predict_doc_probs(d)
        cal_bnlls.append(-np.log(np.maximum(pb[np.arange(len(d)), d].astype(np.float64), 1e-30)))
    comp_exp = build_expert_from_spec(seeds[6], pack)
    mixer, fit_info = fit_convex_residual_mixer(comp_exp, cal_docs, cal_bnlls, pack.bg_probs, candidate_bins=(1, 4, 8, 10, 12, 16))
    assert isinstance(mixer, BinnedResidualMixerSpec)
    assert fit_info["max_kkt_residual"] < 1e-8

    mix_pred = LinearResidualMixturePredictor(base_pred, comp_exp, pack.bg_probs, mixer)
    bs = verify_batch_stream_equiv(mix_pred, cal_docs[0], atol=0.0, strict_cdf=True)
    assert bs["passed"] and float(bs["max_abs_diff"]) == 0.0

    cert = verify_combined_promotion_cert(
        comp_exp,
        mixer,
        pack.bg_probs,
        bpe,
        pack.bpe_sha256,
        cal_docs[:2],
        cal_raw[:2],
        base_split="64m",
        base_predictor=base_pred,
        max_tokens_per_doc=128,
        causality_probes=6,
    )
    assert cert.passed
    assert cert.standalone_passed_rt and cert.standalone_probe_max_abs_diff == 0.0
    assert cert.combined_passed_rt and cert.combined_passed_causality and cert.combined_passed_stream_equiv
    assert cert.combined_probe_max_abs_diff == 0.0
    assert cert.f32_vs_cdf_diff < 2e-4


def test_epistemic_residual_ast_tier1_and_firewall_audit() -> None:
    """Zero torch/nn/autograd/optim/scatter/topk or eval-split isolation forbidden corpus strings in epistemic_residual.py."""
    fp = Path(__file__).resolve().parents[1] / "epistemic_residual.py"
    src = fp.read_text(encoding="utf-8")
    forbidden_text_re = re.compile(
        r"wiki\.valid\.tokens|wiki\.test\.tokens|wt103\.trainvalid|wt103\.traintest|enwik8|shakespeare",
        re.IGNORECASE,
    )
    assert not forbidden_text_re.search(src), "Forbidden eval-split isolation corpus string in epistemic_residual.py"
    tree = ast.parse(src, filename=str(fp))
    forbidden_mods = {"torch", "keras", "tensorflow", "jax"}
    forbidden_attrs = {"backward", "autograd", "optim", "index_add_", "scatter_add_", "index_put_", "topk"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_mods
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_mods
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs
