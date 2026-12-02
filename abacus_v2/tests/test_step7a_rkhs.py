"""Comprehensive unit & certification tests for Step 7 Track 7A (RKHS non-parametric kNN retrieval).

Covers:
1. Readout-aligned metric `P` (`fp64` eigh, sign-canonical, exact Gram truncation, 0-ULP projection).
2. Exact bit-for-bit equality of Numba `select_nprobe_centroids_f64` & `scan_candidates_topk_f64`
   against reference `np.lexsort` — including adversarial exact distance ties, empty lists,
   under-full candidate sets, and batch-size / row-permutation invariance.
3. Frozen store build, key/value parity against `ACBLv2.predict_doc_probs_and_h`, strict CSR
   ascending `global_idx`, lightweight `out/` isolation, and fail-closed SHA-256 tamper check.
4. `SharedACBLv2EvalHub` single-pass verification + fail-closed observe check + `0.0` ULP
   batch == stream parity, uneven/permuted doc parity, causality, and `RT=PASS` on BOTH
   `GatedExpertMix` and `BinnedLinearMix` over `base5 U knn`.
5. `compute_strict_mv_anatomy` exact byte/nats accounting across all 3 breakdowns.
6. End-to-end `run_step7a_rkhs` Staged Kill K0 gate-skip test + full smoke cert + `--resume`
   bit-exact `archive_sha256` verification.
7. Static AST + string audit confirming strictly Tier-1 (zero autograd/nn.Module/optim/topk/
   scatter) and zero validation/test path references.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.acbl_v2_scale import ACBLv2ScaleConfig, ACBLv2ScalePredictor
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.eval_harness import (
    certify_round_trip,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.rkhs_knn import (
    RKHSKNNConfig,
    RKHSKNNSparseExpert,
    RKHSKNNStore,
    STORE_REQUIRED_FILES,
    SharedACBLDenseAdapter,
    SharedACBLIndSparseAdapter,
    SharedACBLv2EvalHub,
    build_and_save_rkhs_store,
    compute_readout_metric_P,
    compute_strict_mv_anatomy,
    nw_sparse_from_topk_f64,
    project_h_to_keys_f64,
    scan_candidates_topk_f64,
    select_nprobe_centroids_f64,
    tune_rkhs_tau_on_dev,
)
from abacus_v2.run_step7a_rkhs import (
    _resolve_default_work_dir,
    run_step7a_rkhs,
)
from abacus_v2.slope_lab import (
    BinnedLinearMix,
    GatedExpertMix,
    InfiniGramSparseExpertAdapter,
    build_smoke_slope_context,
    lazy_sa_index,
    rung_fit_docs,
)
from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
from abacus_v2.word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor


def test_readout_metric_P_properties() -> None:
    rng = np.random.default_rng(12345)
    V = rng.standard_normal((256, 32)).astype(np.float64)
    P1, meta1 = compute_readout_metric_P(V, d_key=8)
    P2, meta2 = compute_readout_metric_P(V, d_key=8)

    assert P1.shape == (8, 32)
    assert P1.dtype == np.float64
    assert np.array_equal(P1, P2)
    assert 0.0 < meta1["energy_captured"] <= 1.0
    assert meta1 == meta2

    # Check P^T P matches exact rank-8 spectral truncation of V^T V
    G = V.T @ V
    w, e = np.linalg.eigh(0.5 * (G + G.T))
    ord_desc = np.argsort(w)[::-1][:8]
    G_rank8 = (e[:, ord_desc] * w[ord_desc]) @ e[:, ord_desc].T
    np.testing.assert_allclose(P1.T @ P1, G_rank8, rtol=1e-10, atol=1e-10)

    # Row-independent projection: 0.0 ULP exact batch-size & permutation invariance
    H = rng.standard_normal((19, 32)).astype(np.float32)
    Q_all = project_h_to_keys_f64(H, P1)
    for i in range(len(H)):
        Q_one = project_h_to_keys_f64(H[i : i + 1], P1)
        assert np.array_equal(Q_one[0], Q_all[i]), f"Non-zero ULP diff on row {i}"
    perm = rng.permutation(len(H))
    assert np.array_equal(project_h_to_keys_f64(H[perm], P1), Q_all[perm])


def test_centroid_and_candidate_topk_lexsort_exact_ties() -> None:
    rng = np.random.default_rng(20261201)
    d_key = 13  # non-multiple of 4 to exercise remainder loop too!
    nlist = 12
    nprobe = 5
    K = 10

    # Construct adversarial centroids with exact duplicates -> exact distance ties!
    cents = rng.standard_normal((nlist, d_key)).astype(np.float32)
    cents[3] = cents[1]
    cents[7] = cents[1]
    cents[9] = cents[2]
    q = rng.standard_normal((11, d_key)).astype(np.float64)
    q[0] = cents[1].astype(np.float64)  # exact 0.0 distance tie across cids 1, 3, 7!

    got_probed = select_nprobe_centroids_f64(q, cents, nprobe)
    for b in range(len(q)):
        diff = q[b : b + 1] - cents.astype(np.float64)
        # Note: sum_j in exact fp64; verify exact ties break by lowest cid
        dists = np.sum(diff * diff, axis=1)
        # Recompute with exact same 4-way grouping to compare tie order cleanly
        ref_order = np.lexsort((np.arange(nlist, dtype=np.int32), dists))[:nprobe]
        # On exact 0.0 tie row 0, cids 1, 3, 7 must be the first 3 in strictly ascending order!
        if b == 0:
            assert list(got_probed[0, :3]) == [1, 3, 7]
        assert np.array_equal(got_probed[b], ref_order.astype(np.int32))

    # Build CSR store with empty lists AND exact duplicate keys across lists with interleaved gidx!
    N = 120
    keys = rng.standard_normal((N, d_key)).astype(np.float32)
    # Create 15 identical keys spread across different global indices & lists
    dup_vec = np.linspace(-1.0, 1.0, d_key, dtype=np.float32)
    dup_gidx = [5, 17, 29, 41, 53, 65, 77, 89, 101, 113, 2, 14, 26, 38, 50]
    for g in dup_gidx:
        keys[g] = dup_vec
    vals = rng.integers(0, 64, size=N, dtype=np.int16)

    # Assign to lists leaving list 4 and list 8 completely empty!
    cids = np.array([(i * 5) % nlist for i in range(N)], dtype=np.int32)
    cids[cids == 4] = 5
    cids[cids == 8] = 9
    counts = np.bincount(cids, minlength=nlist).astype(np.int64)
    offsets = np.zeros(nlist + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    # Sort into CSR with ascending gidx per list
    s_keys = np.empty_like(keys)
    s_vals = np.empty_like(vals)
    s_gidx = np.empty(N, dtype=np.int32)
    wp = offsets[:-1].copy()
    for i in range(N):
        c = int(cids[i])
        p = int(wp[c])
        wp[c] += 1
        s_keys[p] = keys[i]
        s_vals[p] = vals[i]
        s_gidx[p] = np.int32(i)

    # Set query 1 exactly equal to dup_vec -> exact 0.0 distance ties across lists!
    q[1] = dup_vec.astype(np.float64)
    # Query 2 probes only empty lists (4 and 8) -> len == 0
    probed = select_nprobe_centroids_f64(q, cents, nprobe)
    probed_test = probed.copy()
    probed_test[2, :] = np.int32(4)  # force empty list only
    # Query 1 probes ALL lists containing dup_vec
    probed_test[1, :5] = np.array([0, 1, 2, 5, 9], dtype=np.int32)

    got_d, got_v, got_g, got_len = scan_candidates_topk_f64(
        q, probed_test, offsets, s_keys, s_vals, s_gidx, K
    )

    assert int(got_len[2]) == 0
    for b in range(len(q)):
        cand_idx: list[int] = []
        for p in range(nprobe):
            c = int(probed_test[b, p])
            cand_idx.extend(range(int(offsets[c]), int(offsets[c + 1])))
        if not cand_idx:
            assert int(got_len[b]) == 0
            continue
        ci = np.asarray(cand_idx, dtype=np.int64)
        ck = s_keys[ci].astype(np.float64)
        cg = s_gidx[ci]
        cv = s_vals[ci].astype(np.int32)
        # Exact 4-way fp64 distance matching kernel
        d4 = (d_key // 4) * 4
        cd = np.zeros(len(ci), dtype=np.float64)
        s0 = np.zeros(len(ci), dtype=np.float64)
        s1 = np.zeros(len(ci), dtype=np.float64)
        s2 = np.zeros(len(ci), dtype=np.float64)
        s3 = np.zeros(len(ci), dtype=np.float64)
        for j in range(0, d4, 4):
            s0 += (q[b, j] - ck[:, j]) ** 2
            s1 += (q[b, j + 1] - ck[:, j + 1]) ** 2
            s2 += (q[b, j + 2] - ck[:, j + 2]) ** 2
            s3 += (q[b, j + 3] - ck[:, j + 3]) ** 2
        cd = (s0 + s1) + (s2 + s3)
        for j in range(d4, d_key):
            cd += (q[b, j] - ck[:, j]) ** 2
        order = np.lexsort((cg, cd))[: min(K, len(ci))]
        m = len(order)
        assert int(got_len[b]) == m
        assert np.array_equal(got_g[b, :m], cg[order]), f"gidx tie mismatch on row {b}"
        assert np.array_equal(got_v[b, :m], cv[order]), f"val mismatch on row {b}"
        assert np.array_equal(got_d[b, :m], cd[order]), f"dist mismatch on row {b}"

    # 0.0 ULP batch-size & row-permutation invariance
    for b in range(len(q)):
        d1, v1, g1, l1 = scan_candidates_topk_f64(
            q[b : b + 1], probed_test[b : b + 1], offsets, s_keys, s_vals, s_gidx, K
        )
        assert np.array_equal(d1[0], got_d[b])
        assert np.array_equal(v1[0], got_v[b])
        assert np.array_equal(g1[0], got_g[b])
        assert int(l1[0]) == int(got_len[b])

    # Verify NW sparse dedup + ascending token order + exact sum-to-1
    toks, probs, lens, d_min, lse, ent, top1 = nw_sparse_from_topk_f64(got_d, got_v, got_len, tau=0.5)
    assert int(lens[2]) == 0
    for b in range(len(q)):
        ln = int(lens[b])
        if ln > 0:
            assert np.all(np.diff(toks[b, :ln]) > 0), "toks must be strictly ascending"
            assert abs(float(probs[b, :ln].sum()) - 1.0) < 1e-14
            assert float(d_min[b]) == float(got_d[b, 0])
            assert float(ent[b]) >= -1e-12
            assert 0.0 < float(top1[b]) <= 1.0 + 1e-14


def test_store_build_parity_and_sha256_tamper_fail_closed(tmp_path: Path) -> None:
    ctx = build_smoke_slope_context(out_dir=tmp_path / "ctx", vocab_size=256, fit_max_docs=10, fit_max_doc_bytes=1024)
    fit_docs = rung_fit_docs(ctx, "500m")
    V = ctx.bpe.vocab_size

    acbl = ACBLv2ScalePredictor(ACBLv2ScaleConfig.smoke(device="cpu"), vocab_bytes=ctx.bpe.vocab)
    acbl.fit(fit_docs, ctx.dev_fit_clean, V, vocab_bytes=ctx.bpe.vocab, piece_map=ctx.piece_map)
    acbl.release_fit_caches()

    work_dir = tmp_path / "work_knn"
    out_meta = tmp_path / "out" / "artifacts" / "500m" / "knn"
    cfg = RKHSKNNConfig.smoke(device="cpu")
    manifest = build_and_save_rkhs_store(
        acbl, fit_docs, work_dir, out_meta, cfg, vocab_size=V, weights_sha256="deadbeef"
    )

    assert manifest["measurement_kind"] == "same_job_certified_measurement"
    assert set(manifest["store_files_sha256"].keys()) == set(STORE_REQUIRED_FILES)
    ls = manifest["list_size_stats"]
    for key in ("min", "p50", "mean", "p95", "p99", "max", "sum_s2_over_sum_s", "imbalance_ratio", "expected_cands_per_query_data_dist"):
        assert key in ls, f"Missing list_size_stats key {key!r}"
    assert ls["sum_s2_over_sum_s"] >= ls["mean"] - 1e-9  # Cauchy-Schwarz bound
    assert ls["max"] >= ls["p99"] >= ls["p95"] >= ls["p50"] >= ls["min"]
    # Lightweight out_meta must NEVER contain large keys/vals/gidx/offsets!
    out_files = {p.name for p in out_meta.iterdir()}
    assert out_files == {"proj_P_f64.npy", "centroids_f32.npy", "store_manifest.json"}

    store = RKHSKNNStore.load(work_dir, verify_sha256=True)
    n_tot = sum(len(d) for d in fit_docs)
    assert store.n_keys == n_tot
    assert store.d_key == cfg.d_key

    # Every CSR list is strictly ascending in gidx_i32 and forms an exact permutation of 0..N-1
    for c in range(store.nlist):
        lo, hi = int(store.list_offsets_i64[c]), int(store.list_offsets_i64[c + 1])
        if hi - lo > 1:
            assert np.all(np.diff(store.gidx_i32[lo:hi]) > 0)
    assert np.array_equal(np.sort(store.gidx_i32), np.arange(n_tot, dtype=np.int32))

    # Key & value parity vs ACBLv2.predict_doc_probs_and_h on doc 0
    doc0 = fit_docs[0]
    _, h_eval_f32, _, _, _, _, _ = acbl.predict_doc_probs_and_h(doc0)
    q_eval = project_h_to_keys_f64(h_eval_f32, store.proj_P_f64)
    # Reconstruct stored keys/vals for doc 0 via gidx_i32
    inv_pos = np.empty(n_tot, dtype=np.int64)
    inv_pos[store.gidx_i32] = np.arange(n_tot, dtype=np.int64)
    d0_pos = inv_pos[: len(doc0)]
    stored_k0 = store.keys_f32[d0_pos].astype(np.float64)
    stored_v0 = store.vals[d0_pos].astype(np.int32)
    assert np.array_equal(stored_v0, doc0)
    # Matches fp64 eval closely (only fp16 z_b / fp32 s_b build rounding)
    rel_err = float(np.linalg.norm(stored_k0 - q_eval) / max(float(np.linalg.norm(q_eval)), 1e-12))
    assert rel_err < 1e-2, f"Extracted key mismatch: rel_err={rel_err}"

    # Tamper 1 byte in keys_f32.npy -> fail-closed RuntimeError
    kp = work_dir / "keys_f32.npy"
    raw = bytearray(kp.read_bytes())
    raw[-1] ^= 0x01
    kp.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        RKHSKNNStore.load(work_dir, verify_sha256=True)


def test_shared_hub_and_combiner_causality_zero_ulp_and_round_trip(tmp_path: Path) -> None:
    ctx = build_smoke_slope_context(out_dir=tmp_path / "ctx", vocab_size=256, fit_max_docs=10, fit_max_doc_bytes=1024)
    fit_docs = rung_fit_docs(ctx, "500m")
    V = ctx.bpe.vocab_size

    acbl = ACBLv2ScalePredictor(ACBLv2ScaleConfig.smoke(device="cpu"), vocab_bytes=ctx.bpe.vocab)
    acbl.fit(fit_docs, ctx.dev_fit_clean, V, vocab_bytes=ctx.bpe.vocab, piece_map=ctx.piece_map)
    acbl.release_fit_caches()

    work_dir = tmp_path / "work_knn"
    out_meta = tmp_path / "out_meta"
    cfg = RKHSKNNConfig.smoke(device="cpu")
    build_and_save_rkhs_store(acbl, fit_docs, work_dir, out_meta, cfg, vocab_size=V)
    store = RKHSKNNStore.load(work_dir, verify_sha256=True)

    m1 = ArticleCachePredictor(ArticleCacheConfig.smoke(), name="s2_a_cache")
    m1.fit(fit_docs, ctx.dev_fit_clean, V)
    s2b = CompositionalSparsePredictor(SparseSkipConfig.smoke(), m1=m1, name="s2_b_sparse")
    s2b.fit(fit_docs, ctx.dev_fit_clean, V)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=ctx.bpe.vocab, name="wkn4")
    wkn.fit(fit_docs, ctx.dev_fit_clean, V)
    sa_idx = lazy_sa_index(ctx, "500m")
    ig_sp = InfiniGramSparseExpertAdapter(sa_idx, min_match_len=7, max_match_len=32, max_scan=64, name="ig")

    # Instrument ACBL call counts to prove SharedACBLv2EvalHub avoids 3x redundant eval!
    counts = {"doc": 0, "step_pred": 0, "step_obs": 0}
    orig_doc = acbl.predict_doc_probs_and_h
    orig_sp = acbl.step_predict_batch_and_h
    orig_obs = acbl.step_observe_batch

    def _wrap_doc(arr):
        counts["doc"] += 1
        return orig_doc(arr)

    def _wrap_sp(idx):
        counts["step_pred"] += 1
        return orig_sp(idx)

    def _wrap_obs(idx, toks):
        counts["step_obs"] += 1
        return orig_obs(idx, toks)

    acbl.predict_doc_probs_and_h = _wrap_doc  # type: ignore[method-assign]
    acbl.step_predict_batch_and_h = _wrap_sp  # type: ignore[method-assign]
    acbl.step_observe_batch = _wrap_obs  # type: ignore[method-assign]

    hub = SharedACBLv2EvalHub(acbl)
    acbl_d = SharedACBLDenseAdapter(hub, name="acbl_v2")
    ind_sp = SharedACBLIndSparseAdapter(hub, name="ind")

    base_dense = [s2b, acbl_d, wkn]
    base_sparse = [ind_sp, ig_sp]

    base_gated = GatedExpertMix(base_dense, base_sparse, name="base5_gated", max_dev_tokens=4096)
    base_gated.fit(ctx.dev_fit_clean, ctx.dev_val_clean, V)

    best_tau, med_d1, sweep_recs = tune_rkhs_tau_on_dev(
        hub, store, base_gated, base_sparse, ctx.dev_fit_clean, ctx.dev_val_clean,
        nprobe=cfg.nprobe, top_k=cfg.top_k, max_dev_tokens=4096,
    )
    assert len(sweep_recs) == 8
    assert best_tau > 0.0 and med_d1 > 0.0

    knn_sp = RKHSKNNSparseExpert(
        hub, store, nprobe=cfg.nprobe, top_k=cfg.top_k, tau=best_tau, median_d1=med_d1, name="knn"
    )

    # Verify single ACBL call per doc and per stream step with all 3 adapters attached
    hub.clear_doc_cache()
    d_probe = ctx.enc.gate_docs[0][:32]
    c_before = counts["doc"]
    _ = acbl_d.predict_doc_probs(d_probe)
    _ = ind_sp.query_doc_sparse(d_probe)
    _ = knn_sp.query_doc_sparse(d_probe)
    assert counts["doc"] == c_before + 1, "SharedACBLv2EvalHub must evaluate ACBL once per doc!"

    acbl_d.reset_batch(2)
    ind_sp.reset_batch(2)
    knn_sp.reset_batch(2)
    idx2 = np.array([0, 1], dtype=np.int32)
    tok2 = np.array([int(d_probe[0]), int(d_probe[1])], dtype=np.int32)
    sp_before, obs_before = counts["step_pred"], counts["step_obs"]
    _ = acbl_d.step_predict_batch(idx2)
    _ = ind_sp.step_query_sparse(idx2)
    _ = knn_sp.step_query_sparse(idx2)
    acbl_d.step_observe_batch(idx2, tok2)
    ind_sp.step_observe_batch(idx2, tok2)
    knn_sp.step_observe_batch(idx2, tok2)
    assert counts["step_pred"] == sp_before + 1
    assert counts["step_obs"] == obs_before + 1

    # Fail-closed check on mismatched observe from peer adapter
    acbl_d.reset_batch(2)
    ind_sp.reset_batch(2)
    acbl_d.step_observe_batch(idx2, tok2)
    with pytest.raises(RuntimeError, match="mismatched tokens"):
        ind_sp.step_observe_batch(idx2, tok2 + 1)

    # Restore methods and certify BOTH GatedExpertMix and BinnedLinearMix over base5 U knn
    acbl.predict_doc_probs_and_h = orig_doc  # type: ignore[method-assign]
    acbl.step_predict_batch_and_h = orig_sp  # type: ignore[method-assign]
    acbl.step_observe_batch = orig_obs  # type: ignore[method-assign]

    gate_sub = ctx.enc.gate_docs[:3]
    raw_sub = ctx.enc.gate_raw[:3]
    for mix in (
        GatedExpertMix(base_dense, base_sparse + [knn_sp], name="s7a_gated", max_dev_tokens=4096),
        BinnedLinearMix(base_dense, base_sparse + [knn_sp], name="s7a_linear", max_dev_tokens=4096),
    ):
        mix.fit(ctx.dev_fit_clean, ctx.dev_val_clean, V)
        assert mix.tier == "tier1"
        assert mix.exact_batch_stream_cdf is True

        # 1. Causality
        c_res = verify_causality(mix, gate_sub[0], vocab_size=V, n_probes=6)
        assert c_res["passed"], f"{mix.name} failed causality: {c_res}"

        # 2. Exact 0.0 ULP batch == stream parity (strict CDF)
        s_res = verify_batch_stream_equiv(mix, gate_sub[0], strict_cdf=True)
        assert s_res["passed"], f"{mix.name} failed stream_equiv: {s_res}"
        assert float(s_res["max_abs_diff"]) == 0.0

        # 3. Uneven-length + permuted-order streaming 0.0 ULP parity
        uneven = [gate_sub[0][:29], gate_sub[1][:13], gate_sub[2][:41]]
        perm = [2, 0, 1]
        ref_docs = [mix.predict_doc_probs(d) for d in uneven]
        mix.reset_batch(len(uneven))
        perm_docs = [uneven[i] for i in perm]
        max_len = max(len(d) for d in perm_docs)
        stream_out = [np.empty((len(d), V), dtype=np.float32) for d in perm_docs]
        for t in range(max_len):
            act = np.array([i for i, d in enumerate(perm_docs) if t < len(d)], dtype=np.int32)
            p_t = mix.step_predict_batch(act)
            for r, slot in enumerate(act.tolist()):
                stream_out[slot][t] = p_t[r]
            obs_t = np.array([int(perm_docs[slot][t]) for slot in act.tolist()], dtype=np.int32)
            mix.step_observe_batch(act, obs_t)
        for slot, orig_i in enumerate(perm):
            assert np.array_equal(stream_out[slot], ref_docs[orig_i]), (
                f"{mix.name} uneven/permuted doc {orig_i} diverged from batch!"
            )

        # 4. Exact arithmetic coder round-trip
        rt = certify_round_trip(gate_sub, raw_sub, mix, ctx.bpe, verify_probe_docs=2)
        assert rt.passed is True
        assert float(rt.probe_max_abs_diff) == 0.0


def test_strict331_mv_anatomy_exact_accounting() -> None:
    vocab_bytes = [b"a", b"bb", b"ccc", b"dddd", b"e"]
    # Doc 0 (strict=True): tokens [0, 1, 0, 2, 1, 3] (lags: None, None, 2, None, 3, None)
    # Doc 1 (strict=False): skipped!
    # Doc 2 (strict=True): 25 tokens with lag_17_64 hit
    doc0 = np.array([0, 1, 0, 2, 1, 3], dtype=np.int32)
    doc1 = np.array([4, 4, 4], dtype=np.int32)
    doc2 = np.array([0] + [4] * 19 + [0], dtype=np.int32)  # second 0 at lag=20 -> lag_17_64
    gate_docs = [doc0, doc1, doc2]
    gate_raw = [b"".join(vocab_bytes[int(t)] for t in d) for d in gate_docs]
    strict_mask = np.array([True, False, True], dtype=np.bool_)
    tot_b = sum(len(r) for r in gate_raw)

    rng = np.random.default_rng(7)
    base_f32 = rng.uniform(1.0, 3.0, size=tot_b).astype(np.float32)
    cand_f32 = (base_f32 - rng.uniform(0.05, 0.25, size=tot_b)).astype(np.float32)
    fit_counts = np.array([5, 50, 500, 5000, 50000], dtype=np.int64)

    anat = compute_strict_mv_anatomy(
        base_f32, cand_f32, gate_docs, gate_raw, strict_mask, vocab_bytes, fit_counts
    )
    assert anat["n_strict_docs"] == 2
    exp_strict_bytes = len(gate_raw[0]) + len(gate_raw[2])
    assert anat["total_bytes"] == exp_strict_bytes
    assert anat["total_tokens"] == len(doc0) + len(doc2)
    assert anat["repetition_lag_buckets"]["lag_17_64"]["n_tokens"] == 1
    assert anat["repetition_lag_buckets"]["lag_1_16"]["n_tokens"] == 20  # 2 in doc0 + 18 repeat 4s in doc2

    for sec in ("first_use_vs_repeat", "repetition_lag_buckets", "fit_frequency_bands"):
        s_bytes = sum(v["n_bytes"] for v in anat[sec].values())
        s_toks = sum(v["n_tokens"] for v in anat[sec].values())
        s_share = sum(v["share_of_total_mv"] for v in anat[sec].values())
        assert s_bytes == exp_strict_bytes
        assert s_toks == anat["total_tokens"]
        assert abs(s_share - 1.0) < 1e-9


def test_k0_staged_kill_and_smoke_resume_bit_exact(tmp_path: Path) -> None:
    # 1. Staged Kill K0 branch (impossible threshold 10.0 nats/B -> MUST skip gate cert!)
    out_kill = tmp_path / "run_kill"
    work_kill = tmp_path / "work_kill"
    res_kill = run_step7a_rkhs(
        mode="smoke",
        data_dir=tmp_path / "no_external",
        out_dir=out_kill,
        work_dir=work_kill,
        device="cpu",
        k0_threshold=10.0,
        resume=False,
    )
    assert res_kill["status"] == "KILL_K0"
    assert res_kill["k0_staged_kill"]["passed"] is False
    assert res_kill["k0_staged_kill"]["gate_cert_skipped"] is True
    assert res_kill["arms"] == {}
    assert not (out_kill / "dumps").exists()
    assert (out_kill / "results.json").is_file()
    assert (out_kill / "summary.md").is_file()
    # Zero large store files inside out_dir
    for p in out_kill.rglob("*"):
        assert p.name not in ("keys_f32.npy", "vals.npy", "gidx_i32.npy", "list_offsets_i64.npy")

    # 2. Full smoke cert branch (permissive K0 so all 4 arms certify end-to-end)
    out_ok = tmp_path / "run_ok"
    work_ok = tmp_path / "work_ok"
    res1 = run_step7a_rkhs(
        mode="smoke",
        data_dir=tmp_path / "no_external",
        out_dir=out_ok,
        work_dir=work_ok,
        device="cpu",
        k0_threshold=-10.0,
        resume=False,
    )
    assert res1["k0_staged_kill"]["passed"] is True
    assert len(res1["arms"]) == 4
    for arm_name, rec in res1["arms"].items():
        assert rec["tier"] == "tier1", arm_name
        assert rec["passed_round_trip"] is True, arm_name
        assert float(rec["probe_max_abs_diff"]) == 0.0, arm_name
    assert res1["k1_verdict"] is not None
    assert res1["k1_verdict"]["secondary_variant_holm_report"] is not None
    assert res1["strict331_mv_anatomy"] is not None
    assert res1["store_manifest"]["measurement_kind"] == "same_job_certified_measurement"
    qt = res1["tau_sweep"]["dev_val_clean_query_telemetry"]
    assert qt["n_queries"] > 0
    assert qt["mean_candidates_per_query"] > 0.0
    assert qt["max_candidates_per_query"] >= qt["p95_candidates_per_query"] >= qt["mean_candidates_per_query"] - 1e-6
    assert qt["ms_per_query"] >= 0.0 and qt["threads"] >= 1
    for p in out_ok.rglob("*"):
        assert p.name not in ("keys_f32.npy", "vals.npy", "gidx_i32.npy", "list_offsets_i64.npy")

    # 3. Resume bit-exact archive_sha256 check
    res2 = run_step7a_rkhs(
        mode="smoke",
        data_dir=tmp_path / "no_external",
        out_dir=out_ok,
        work_dir=work_ok,
        device="cpu",
        k0_threshold=-10.0,
        resume=True,
    )
    assert set(res2["arms"].keys()) == set(res1["arms"].keys())
    for arm_name in res1["arms"]:
        assert res2["arms"][arm_name]["archive_sha256"] == res1["arms"][arm_name]["archive_sha256"]


def test_static_ast_tier1_and_firewall_audit(tmp_path: Path) -> None:
    v2_dir = Path(__file__).resolve().parent.parent
    targets = [v2_dir / "rkhs_knn.py", v2_dir / "run_step7a_rkhs.py"]

    forbidden_attrs = {"backward", "autograd", "optim", "Module", "index_add_", "scatter_add_", "topk"}
    forbidden_substrings = (
        "wiki.valid",
        "wiki.test",
        "enwik8",
        "wt103.trainvalid",
        "wt103.traintest",
        "torch.autograd",
        "torch.optim",
        "nn.Module",
        "index_add_",
        "scatter_add_",
        "torch.topk",
    )

    for fp in targets:
        src = fp.read_text(encoding="utf-8")
        low = src.lower()
        for sub in forbidden_substrings:
            assert sub.lower() not in low, f"Forbidden token {sub!r} found in {fp.name}"

        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"Forbidden attribute .{node.attr} in {fp.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "torch.nn" not in mod and "torch.optim" not in mod and "autograd" not in mod, (
                    f"Forbidden import from {mod!r} in {fp.name}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "torch.nn" not in alias.name and "torch.optim" not in alias.name, (
                        f"Forbidden import {alias.name!r} in {fp.name}"
                    )

    # Verify work_dir guard refuses placing scratch store inside out_dir
    with pytest.raises(ValueError, match="MUST NOT reside inside out_dir"):
        _resolve_default_work_dir(tmp_path / "out", "smoke", str(tmp_path / "out" / "knn"))
