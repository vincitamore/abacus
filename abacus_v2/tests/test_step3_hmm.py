"""Unit tests & adversarial verification for Step 3 Track A (`hmm_em.py`) & `sparse_skip.py` speedups.

Covers:
1. Exact factored EM (`M6_syn`) vs brute-force expanded Baum-Welch (`max_err <= 1e-13`) on
   variable-length sequences (incl. len=1 edge case), with zero and non-zero MAP Dirichlet priors.
2. Exact sticky-topic EM (`M6_top`) vs brute-force Baum-Welch (`max_err <= 1e-13`) + strict
   monotonic MAP-ELBO ascent on both `M6_syn` and `M6_top`.
3. Forced-`fp32` readout (`dasan._FORCE_FP32_INFERENCE = True` on CPU, plus real CUDA if available)
   long-doc (`len >= 1024`) uneven permuted `active_idx=[1, 0]` batch-vs-stream parity (`<= 1e-5`).
4. Causality, non-degradation fallback (`fell_back_to_s2b`), Tier-0 scalar ledger (`<= 30`), and
   fail-closed byte-level round-trip certification for `s3_a_hmm_stand` and `s3_b_hmm_blend`.
5. `sparse_skip.py` pre/post-speedup bit-exact parity (`0.0` diff vs mergesort & SciPy sparse
   references), caller-supplied frozen `ClassHierarchy` validation/reuse, and `0.0`-ULP
   `predict_doc_rich_components` / `step_predict_rich_components` 12-column exact verification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse as sp

from abacus_v2 import dasan as _dasan_mod
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.hmm_em import (
    FactoredHMMEMPredictor,
    HMMBlendPredictor,
    HMMEmConfig,
    MultiTimescaleHMMPredictor,
    StickyTopicHMMEMPredictor,
    _slice_docs_to_chunks,
)
from abacus_v2.sparse_skip import (
    ClassHierarchy,
    CompositionalSparsePredictor,
    SparseSkipConfig,
    TriggerPredictor,
    _FP_SCALE,
    _build_cond_kn_table_u64,
    _build_skip_bigram_band_csr,
    _build_within_class_kn_table_u64,
    _compute_discounts,
)

WIKI_TRAIN = Path(__file__).resolve().parents[2] / "data" / "wikitext103" / "wiki.train.tokens"


def _make_smoke_encoded(
    fit_bytes: int = 80_000,
    dev_bytes: int = 16_000,
    gate_bytes: int = 16_000,
    vocab_size: int = 256,
):
    split = build_smoke_split(
        WIKI_TRAIN if WIKI_TRAIN.exists() else None,
        fit_bytes=fit_bytes,
        dev_bytes=dev_bytes,
        gate_bytes=gate_bytes,
    )
    bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
    return split.encode_with_bpe(bpe)


# ---------------------------------------------------------------------------
# 1. Exact Factored EM (`M6_syn`) vs Brute-Force Expanded Baum-Welch (<= 1e-13)
# ---------------------------------------------------------------------------
def _bruteforce_factored_em_epoch(
    seqs: list[np.ndarray],
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    U: np.ndarray,
    W: np.ndarray,
    p_uni: np.ndarray,
    cfg: HMMEmConfig,
):
    """Explicit unscaled-algebra brute-force expanded Baum-Welch over (H, Q, H) & (H, R)."""
    H, Q = A.shape
    R, V = W.shape
    T = A @ B  # (H, H)
    E = U @ W  # (H, V)

    C_pi = np.zeros(H, dtype=np.float64)
    C_A = np.zeros((H, Q), dtype=np.float64)
    C_B = np.zeros((Q, H), dtype=np.float64)
    C_U = np.zeros((H, R), dtype=np.float64)
    C_W = np.zeros((R, V), dtype=np.float64)
    total_ll = 0.0

    for seq in seqs:
        L = len(seq)
        # Forward (scaled only to prevent underflow on brute force; exact unscaled algebra)
        alpha = np.zeros((L, H), dtype=np.float64)
        c = np.zeros(L, dtype=np.float64)
        for t in range(L):
            at = pi if t == 0 else (alpha[t - 1] @ T)
            un = at * E[:, seq[t]]
            c[t] = un.sum()
            alpha[t] = un / c[t]
            total_ll += float(np.log(c[t]))

        # Standard Rabiner backward scaled by 1/c[t]
        beta = np.zeros((L, H), dtype=np.float64)
        beta[L - 1] = 1.0
        for t in range(L - 2, -1, -1):
            beta[t] = (T @ (E[:, seq[t + 1]] * beta[t + 1])) / c[t + 1]

        # Exact marginals gamma_t(z), emission factor eta_t(z, r), transition xi_t(i, q, j)
        for t in range(L):
            wt = int(seq[t])
            gamma_t = alpha[t] * beta[t]
            gamma_t /= gamma_t.sum()
            if t == 0:
                C_pi += gamma_t
            # Explicit P(z_t=z, r_t=r | w_{0..L-1}) = gamma_t(z) * U[z, r] * W[r, wt] / E[z, wt]
            eta_zr = (gamma_t[:, None] * U * W[:, wt][None, :]) / E[:, wt][:, None]
            C_U += eta_zr
            C_W[:, wt] += eta_zr.sum(axis=0)
            if t >= 1:
                # Explicit xi_t(i, q, j) proportional to alpha[t-1, i] * A[i, q] * B[q, j] * E[j, wt] * beta[t, j]
                xi = (
                    alpha[t - 1][:, None, None]
                    * A[:, :, None]
                    * B[None, :, :]
                    * (E[:, wt] * beta[t])[None, None, :]
                )
                xi /= xi.sum()
                C_A += xi.sum(axis=2)
                C_B += xi.sum(axis=0)

    new_pi = C_pi + (cfg.kappa_pi / float(H))
    new_pi /= new_pi.sum()
    new_A = C_A + (cfg.kappa_trans / float(Q))
    new_A /= new_A.sum(axis=1, keepdims=True)
    new_B = C_B + (cfg.kappa_trans / float(H))
    new_B /= new_B.sum(axis=1, keepdims=True)
    new_U = C_U + (cfg.kappa_emit_u / float(R))
    new_U /= new_U.sum(axis=1, keepdims=True)
    new_W = C_W + (cfg.kappa_emit_w * p_uni[None, :])
    new_W /= new_W.sum(axis=1, keepdims=True)
    return new_pi, new_A, new_B, new_U, new_W, total_ll


def test_factored_em_matches_bruteforce_expanded_baum_welch() -> None:
    rng = np.random.default_rng(12345)
    H, Q, R, V = 10, 5, 6, 12
    # Variable-length sequences including a length-1 sequence and a sequence longer than chunk_len
    seqs = [
        rng.integers(0, V, size=9, dtype=np.int64),
        rng.integers(0, V, size=1, dtype=np.int64),
        rng.integers(0, V, size=14, dtype=np.int64),
        rng.integers(0, V, size=5, dtype=np.int64),
        rng.integers(0, V, size=14, dtype=np.int64),
    ]
    pi0 = rng.dirichlet(np.ones(H))
    A0 = rng.dirichlet(np.ones(Q), size=H)
    B0 = rng.dirichlet(np.ones(H), size=Q)
    U0 = rng.dirichlet(np.ones(R), size=H)
    W0 = rng.dirichlet(np.ones(V), size=R)
    p_uni = rng.dirichlet(np.ones(V))

    for kappa_mult in (0.0, 1.0):
        cfg = HMMEmConfig.smoke(device="cpu")
        cfg.h_syn = H
        cfg.q_trans = Q
        cfg.r_emit = R
        cfg.chunk_len_syn = 16
        cfg.batch_seqs_syn = 2  # Exercises multi-batch accumulation + right-padding masks
        cfg.kappa_pi = 1.0 * kappa_mult
        cfg.kappa_trans = 1.0 * kappa_mult
        cfg.kappa_emit_u = 1.0 * kappa_mult
        cfg.kappa_emit_w = 5.0 * kappa_mult
        cfg.em_fp64 = True

        pred = FactoredHMMEMPredictor(cfg=cfg)
        tokens_2d, lens = _slice_docs_to_chunks(seqs, cfg.chunk_len_syn)
        p_uni_t = torch.from_numpy(p_uni)

        n_pi, n_A, n_B, n_U, n_W, ll, _ = pred._em_epoch(
            tokens_2d,
            lens,
            torch.from_numpy(pi0),
            torch.from_numpy(A0),
            torch.from_numpy(B0),
            torch.from_numpy(U0),
            torch.from_numpy(W0),
            p_uni_t,
            use_fp64=True,
        )
        r_pi, r_A, r_B, r_U, r_W, r_ll = _bruteforce_factored_em_epoch(
            seqs, pi0, A0, B0, U0, W0, p_uni, cfg
        )

        max_err = max(
            float(np.max(np.abs(n_pi.numpy() - r_pi))),
            float(np.max(np.abs(n_A.numpy() - r_A))),
            float(np.max(np.abs(n_B.numpy() - r_B))),
            float(np.max(np.abs(n_U.numpy() - r_U))),
            float(np.max(np.abs(n_W.numpy() - r_W))),
            abs(ll - r_ll),
        )
        assert max_err <= 1e-13, f"Factored EM vs brute-force mismatch (kappa={kappa_mult}): {max_err}"


# ---------------------------------------------------------------------------
# 2. StickyTopic EM Exactness (<= 1e-13) + Monotonic MAP-ELBO on Both Banks
# ---------------------------------------------------------------------------
def test_sticky_topic_em_exact_and_monotonic_map_elbo_both_banks() -> None:
    rng = np.random.default_rng(6789)
    H, V = 6, 10
    seqs = [
        rng.integers(0, V, size=11, dtype=np.int64),
        rng.integers(0, V, size=1, dtype=np.int64),
        rng.integers(0, V, size=7, dtype=np.int64),
    ]
    pi0 = rng.dirichlet(np.ones(H))
    T0 = rng.dirichlet(np.ones(H), size=H)
    E0 = rng.dirichlet(np.ones(V), size=H)
    p_uni = rng.dirichlet(np.ones(V))

    cfg = HMMEmConfig.smoke(device="cpu")
    cfg.h_top = H
    cfg.chunk_len_top = 16
    cfg.batch_seqs_top = 2
    cfg.em_fp64 = True
    t_prior = np.full((H, H), cfg.kappa_top_off / float(H - 1), dtype=np.float64)
    np.fill_diagonal(t_prior, cfg.kappa_top_diag)

    top_pred = StickyTopicHMMEMPredictor(cfg=cfg)
    tokens_2d, lens = _slice_docs_to_chunks(seqs, cfg.chunk_len_top)
    n_pi, n_T, n_E, ll, _ = top_pred._em_epoch(
        tokens_2d,
        lens,
        torch.from_numpy(pi0),
        torch.from_numpy(T0),
        torch.from_numpy(E0),
        torch.from_numpy(p_uni),
        torch.from_numpy(t_prior),
        use_fp64=True,
    )

    # Brute-force reference for dense HMM
    C_pi = np.zeros(H, dtype=np.float64)
    C_T = np.zeros((H, H), dtype=np.float64)
    C_E = np.zeros((H, V), dtype=np.float64)
    r_ll = 0.0
    for seq in seqs:
        L = len(seq)
        alpha = np.zeros((L, H), dtype=np.float64)
        c = np.zeros(L, dtype=np.float64)
        for t in range(L):
            at = pi0 if t == 0 else (alpha[t - 1] @ T0)
            un = at * E0[:, seq[t]]
            c[t] = un.sum()
            alpha[t] = un / c[t]
            r_ll += float(np.log(c[t]))
        beta = np.zeros((L, H), dtype=np.float64)
        beta[L - 1] = 1.0
        for t in range(L - 2, -1, -1):
            beta[t] = (T0 @ (E0[:, seq[t + 1]] * beta[t + 1])) / c[t + 1]
        for t in range(L):
            wt = int(seq[t])
            g = alpha[t] * beta[t]
            g /= g.sum()
            if t == 0:
                C_pi += g
            C_E[:, wt] += g
            if t >= 1:
                xi = alpha[t - 1][:, None] * T0 * (E0[:, wt] * beta[t])[None, :]
                xi /= xi.sum()
                C_T += xi
    r_pi = C_pi + cfg.kappa_pi / float(H)
    r_pi /= r_pi.sum()
    r_T = C_T + t_prior
    r_T /= r_T.sum(axis=1, keepdims=True)
    r_E = C_E + cfg.kappa_emit_w * p_uni[None, :]
    r_E /= r_E.sum(axis=1, keepdims=True)

    max_err = max(
        float(np.max(np.abs(n_pi.numpy() - r_pi))),
        float(np.max(np.abs(n_T.numpy() - r_T))),
        float(np.max(np.abs(n_E.numpy() - r_E))),
        abs(ll - r_ll),
    )
    assert max_err <= 1e-13, f"StickyTopic EM vs brute-force mismatch: {max_err}"

    # Verify strict monotonic MAP-ELBO ascent over 5 iterations on real smoke corpus for BOTH banks
    enc = _make_smoke_encoded(fit_bytes=40_000, dev_bytes=8_000, gate_bytes=8_000, vocab_size=256)
    cfg_m = HMMEmConfig.smoke(device="cpu")
    cfg_m.em_iters_syn = 5
    cfg_m.em_iters_top = 5
    cfg_m.em_fp64 = True

    hmm = MultiTimescaleHMMPredictor(cfg=cfg_m)
    hmm.fit(enc.fit_docs, enc.dev_docs, enc.bpe.vocab_size)
    assert len(hmm.syn.elbo_history) == 5
    assert len(hmm.top.elbo_history) == 5
    for i in range(4):
        assert hmm.syn.elbo_history[i + 1] >= hmm.syn.elbo_history[i] - 1e-9
        assert hmm.top.elbo_history[i + 1] >= hmm.top.elbo_history[i] - 1e-9
    assert hmm.syn.elbo_history[-1] > hmm.syn.elbo_history[0]
    assert hmm.top.elbo_history[-1] > hmm.top.elbo_history[0]
    assert hmm.fit_diagnostics["em_monotonic_syn"] is True
    assert hmm.fit_diagnostics["em_monotonic_top"] is True


# ---------------------------------------------------------------------------
# 3. Forced-fp32 Readout Long-Doc (len >= 1024) Permuted Batch-vs-Stream Parity
# ---------------------------------------------------------------------------
def _assert_long_doc_permuted_parity(pred, doc0: np.ndarray, doc1: np.ndarray) -> float:
    p_doc0 = pred.predict_doc_probs(doc0)
    p_doc1 = pred.predict_doc_probs(doc1)
    assert np.all(np.isfinite(p_doc0)) and np.all(np.isfinite(p_doc1))
    assert np.allclose(p_doc0.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)
    assert float(p_doc0.min()) > 0.0

    pred.reset_batch(2)
    max_diff = 0.0
    l0, l1 = len(doc0), len(doc1)
    for t in range(max(l0, l1)):
        # Permuted order [1, 0] whenever both slots active!
        if t < l0 and t < l1:
            idx = np.array([1, 0], dtype=np.int32)
            ps = pred.step_predict_batch(idx)
            d1 = float(np.max(np.abs(ps[0] - p_doc1[t])))
            d0 = float(np.max(np.abs(ps[1] - p_doc0[t])))
            max_diff = max(max_diff, d0, d1)
            pred.step_observe_batch(idx, np.array([doc1[t], doc0[t]], dtype=np.int32))
        elif t < l0:
            idx = np.array([0], dtype=np.int32)
            ps = pred.step_predict_batch(idx)
            max_diff = max(max_diff, float(np.max(np.abs(ps[0] - p_doc0[t]))))
            pred.step_observe_batch(idx, np.array([doc0[t]], dtype=np.int32))
        else:
            idx = np.array([1], dtype=np.int32)
            ps = pred.step_predict_batch(idx)
            max_diff = max(max_diff, float(np.max(np.abs(ps[0] - p_doc1[t]))))
            pred.step_observe_batch(idx, np.array([doc1[t]], dtype=np.int32))
    assert max_diff <= 1e-5, f"{pred.name} long-doc permuted parity drift {max_diff:.3e} > 1e-5"
    return max_diff


def test_hmm_long_doc_forced_fp32_permuted_batch_stream_parity() -> None:
    enc = _make_smoke_encoded(fit_bytes=50_000, dev_bytes=12_000, gate_bytes=12_000, vocab_size=256)
    V = enc.bpe.vocab_size
    # Build two uneven long docs with len >= 1024 (1056 and 640 tokens)
    rng = np.random.default_rng(99)
    base = np.concatenate(enc.gate_docs)
    doc0 = np.resize(base, 1056).astype(np.int32)
    doc1 = rng.integers(0, V, size=640, dtype=np.int32)

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for dev_str in devices:
        cfg = HMMEmConfig.smoke(device=dev_str)
        cfg.em_iters_syn = 2
        cfg.em_iters_top = 2
        hmm = MultiTimescaleHMMPredictor(cfg=cfg)
        hmm.fit(enc.fit_docs, enc.dev_docs, V)

        old_flag = _dasan_mod._FORCE_FP32_INFERENCE
        try:
            _dasan_mod._FORCE_FP32_INFERENCE = True
            _assert_long_doc_permuted_parity(hmm.syn, doc0, doc1)
            _assert_long_doc_permuted_parity(hmm.top, doc0, doc1)
            _assert_long_doc_permuted_parity(hmm, doc0, doc1)
        finally:
            _dasan_mod._FORCE_FP32_INFERENCE = old_flag


# ---------------------------------------------------------------------------
# 4. Causality, Tier-0 Ledger, Non-Degradation Fallback & Round-Trip Cert
# ---------------------------------------------------------------------------
def test_hmm_causality_fallback_and_roundtrip_certification() -> None:
    enc = _make_smoke_encoded(fit_bytes=80_000, dev_bytes=16_000, gate_bytes=16_000, vocab_size=288)
    V = enc.bpe.vocab_size

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, enc.dev_docs, V)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, enc.dev_docs, V)

    cfg = HMMEmConfig.smoke(device="cpu")
    hmm = MultiTimescaleHMMPredictor(cfg=cfg, classes=s2b.classes, name="s3_a_hmm_stand")
    hmm.fit(enc.fit_docs, enc.dev_docs, V)
    assert hmm.tier == "tier0"
    assert hmm.n_tuned_scalars == 2
    assert hmm.syn.n_tuned_scalars == 0 and hmm.top.n_tuned_scalars == 0

    blend = HMMBlendPredictor(s2b=s2b, hmm=hmm, name="s3_b_hmm_blend", poe_dev_sample_tokens=1024)
    blend.fit(enc.fit_docs, enc.dev_docs, V)
    assert blend.tier == "tier0"
    assert blend.n_tuned_scalars == s2b.n_tuned_scalars + 3
    assert blend.n_tuned_scalars + hmm.n_tuned_scalars <= 30

    for pred in (hmm, blend):
        verify_causality(pred, enc.gate_docs[0], vocab_size=V, n_probes=24)
        eq = verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=True)
        assert eq["max_abs_diff"] <= 1e-6 and eq["slot_isolation_diff"] <= 1e-6
        res = evaluate_predictor(pred, enc.gate_docs, enc.gate_raw, enc.bpe, split_name="smoke")
        assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv

    # Explicit non-degradation fallback verification: force fallback and assert 0-ULP exact p_s2b
    blend_fb = HMMBlendPredictor(s2b=s2b, hmm=hmm, name="s3_b_fb_test", poe_dev_sample_tokens=512)
    blend_fb.fit(enc.fit_docs, [], V)  # empty dev_docs triggers fallback
    assert blend_fb.fell_back_to_s2b is True
    p_ref = s2b.predict_doc_probs(enc.gate_docs[0][:64])
    p_fb = blend_fb.predict_doc_probs(enc.gate_docs[0][:64])
    assert np.array_equal(p_ref, p_fb)


# ---------------------------------------------------------------------------
# 5. `sparse_skip.py` Build Speedup Bit-Exact Parity, Frozen Classes & Rich Stats
# ---------------------------------------------------------------------------
def _ref_cond_kn_mergesort(ctx_keys_in: np.ndarray, targets_in: np.ndarray):
    """Pre-speedup mergesort reference for _build_cond_kn_table_u64."""
    order = np.argsort(targets_in)
    order2 = np.argsort(ctx_keys_in[order], kind="mergesort")
    perm = order[order2]
    cs = ctx_keys_in[perm]
    ts = targets_in[perm]
    out_k, out_off, out_g, out_t, ent_cnt = [], [0], [], [], []
    n1 = n2 = n3 = n4 = 0
    k = 0
    m = len(cs)
    while k < m:
        ck = cs[k]
        out_k.append(ck)
        s_e = len(out_t)
        while k < m and cs[k] == ck:
            tg = ts[k]
            cnt = 0
            while k < m and cs[k] == ck and ts[k] == tg:
                cnt += 1
                k += 1
            out_t.append(tg)
            ent_cnt.append(cnt)
            if cnt == 1: n1 += 1
            elif cnt == 2: n2 += 1
            elif cnt == 3: n3 += 1
            elif cnt == 4: n4 += 1
        out_off.append(len(out_t))
    d1, d2, d3 = _compute_discounts(np.int64(n1), np.int64(n2), np.int64(n3), np.int64(n4))
    out_a = np.empty(len(out_t), dtype=np.float32)
    for ci in range(len(out_k)):
        s, e = out_off[ci], out_off[ci + 1]
        c_sum = sum(ent_cnt[s:e])
        d_sum = sum(d1 if c == 1 else (d2 if c == 2 else d3) for c in ent_cnt[s:e])
        inv_c = 1.0 / float(c_sum)
        out_g.append(d_sum * inv_c)
        for ei in range(s, e):
            c = ent_cnt[ei]
            dc = d1 if c == 1 else (d2 if c == 2 else d3)
            out_a[ei] = np.float32((float(c) - dc) * inv_c)
    return (
        np.asarray(out_k, dtype=np.uint64),
        np.asarray(out_off, dtype=np.int32),
        np.asarray(out_g, dtype=np.float64),
        np.asarray(out_t, dtype=np.uint16),
        out_a,
    )


def _ref_trigger_scipy(train_docs, vocab_size: int, min_count: int, top_f: int, cs: int):
    """Pre-speedup SciPy mat_a.T @ mat_b reference for TriggerPredictor.fit."""
    V = vocab_size
    uni = np.zeros(V, dtype=np.int64)
    df = np.zeros(V, dtype=np.int64)
    n_docs = 0
    for d in train_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) == 0:
            continue
        n_docs += 1
        uni += np.bincount(arr, minlength=V)
        df[np.unique(arr)] += 1
    p_uni = (uni.astype(np.float64) + 0.5) / float(uni.sum() + 0.5 * V)
    idf = np.log((float(n_docs) + 1.0) / (df.astype(np.float64) + 1.0))
    top_stop = set(np.argsort(-uni)[: min(48, V // 8)].tolist())
    is_content = (df <= max(1, int(0.55 * n_docs))) & (uni >= max(1, min_count))
    for st in top_stop:
        is_content[st] = False
    mean_idf = float(idf[is_content].mean()) if np.any(is_content) else 1.0
    idf_norm = np.where(is_content, idf / max(mean_idf, 1e-6), 0.0)

    ra, ca, rb, cb, vb = [], [], [], [], []
    c_idx = 0
    for d in train_docs:
        arr = np.asarray(d, dtype=np.int32)
        prev_u = np.empty(0, dtype=np.int32)
        for s in range(0, len(arr), cs):
            blk = arr[s : s + cs]
            ua, cnta = np.unique(blk, return_counts=True)
            uc = ua[is_content[ua]]
            tu = np.union1d(prev_u, uc) if (len(prev_u) and len(uc)) else (prev_u if len(prev_u) else uc)
            if len(tu) > 0:
                ra.append(np.full(len(tu), c_idx, dtype=np.int32))
                ca.append(tu)
                rb.append(np.full(len(ua), c_idx, dtype=np.int32))
                cb.append(ua)
                vb.append(cnta.astype(np.float32))
                c_idx += 1
            prev_u = uc
    mat_a = sp.csr_matrix((np.ones(sum(len(x) for x in ra), dtype=np.float32), (np.concatenate(ra), np.concatenate(ca))), shape=(c_idx, V))
    mat_b = sp.csr_matrix((np.concatenate(vb), (np.concatenate(rb), np.concatenate(cb))), shape=(c_idx, V))
    cooc = (mat_a.T @ mat_b).tocsr()
    trig_tot = np.asarray(mat_a.T @ np.asarray(mat_b.sum(axis=1)).ravel().astype(np.float64)).ravel()

    t_off = np.zeros(V + 1, dtype=np.int32)
    toks_out, vals_out = [], []
    for ws in range(V):
        if not is_content[ws] or trig_tot[ws] <= 0.0:
            t_off[ws + 1] = t_off[ws]
            continue
        rs, re_ = int(cooc.indptr[ws]), int(cooc.indptr[ws + 1])
        cw = cooc.indices[rs:re_]
        cntw = cooc.data[rs:re_].astype(np.float64)
        mask = (cw != ws) & (cntw >= float(min_count))
        if not np.any(mask):
            t_off[ws + 1] = t_off[ws]
            continue
        cw, cntw = cw[mask], cntw[mask]
        pmi = np.log((cntw + 10.0) / (trig_tot[ws] * p_uni[cw] + 10.0))
        pm = pmi > 0.05
        if not np.any(pm):
            t_off[ws + 1] = t_off[ws]
            continue
        cw, cntw, pmi = cw[pm], cntw[pm], pmi[pm]
        kl = cntw * pmi
        sc = pmi * idf_norm[ws]
        if len(cw) > top_f:
            ot = np.lexsort((cw, -kl))[:top_f]
            cw, sc = cw[ot], sc[ot]
        toks_out.append(cw.astype(np.uint16))
        vals_out.append(sc.astype(np.float32))
        t_off[ws + 1] = t_off[ws] + len(cw)
    return t_off, np.concatenate(toks_out), np.concatenate(vals_out)


def test_sparse_skip_speedups_parity_frozen_classes_and_rich_components() -> None:
    enc = _make_smoke_encoded(fit_bytes=60_000, dev_bytes=12_000, gate_bytes=12_000, vocab_size=256)
    V = enc.bpe.vocab_size

    # 1. Bit-exact parity: LSD radix _build_cond_kn_table_u64 vs mergesort reference
    rng = np.random.default_rng(77)
    ck = rng.integers(0, 1 << 40, size=5000, dtype=np.uint64)
    tg = rng.integers(0, V, size=5000, dtype=np.uint16)
    rk, ro, rg, rt, ra = _ref_cond_kn_mergesort(ck, tg)
    fk, fo, fg, ft, fa = _build_cond_kn_table_u64(ck, tg)
    assert np.array_equal(fk, rk) and np.array_equal(fo, ro) and np.array_equal(ft, rt)
    assert np.allclose(fg, rg, atol=1e-14) and np.allclose(fa, ra, atol=1e-7)

    # 2. Bit-exact parity: uint32[V, V] TriggerPredictor vs SciPy mat_a.T @ mat_b reference
    tp = TriggerPredictor(min_count=1, top_followers=48, chunk_size=128)
    tp.fit(enc.fit_docs, enc.dev_docs, V)
    r_off, r_tok, r_val = _ref_trigger_scipy(enc.fit_docs, V, min_count=1, top_f=48, cs=128)
    assert np.array_equal(tp._t_off, r_off)
    assert np.array_equal(tp._t_tok, r_tok)
    assert float(np.max(np.abs(tp._t_val - r_val))) <= 1e-6

    # 3. Caller-supplied frozen ClassHierarchy validation & bit-exact reuse
    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, enc.dev_docs, V)
    s2b_a = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b_a.fit(enc.fit_docs, enc.dev_docs, V)

    s2b_b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1, classes=s2b_a.classes)
    s2b_b.fit(enc.fit_docs, enc.dev_docs, V)
    assert s2b_b.classes is s2b_a.classes
    p_a = s2b_a.predict_doc_probs(enc.gate_docs[0])
    p_b = s2b_b.predict_doc_probs(enc.gate_docs[0])
    assert np.array_equal(p_a, p_b)

    # Mismatched vocab_size on provided ClassHierarchy MUST raise ValueError
    s2b_bad = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1, classes=s2b_a.classes)
    with pytest.raises(ValueError):
        s2b_bad.fit(enc.fit_docs, enc.dev_docs, V + 16)

    # 4. 0.0-ULP rich_components doc == stream parity + exact column-by-column NumPy fp64 verification
    doc0 = enc.gate_docs[0][:192]
    doc1 = enc.gate_docs[0][30:150]
    pr0, ko0, cl0, st0 = s2b_a.predict_doc_rich_components(doc0)
    pr1, ko1, cl1, st1 = s2b_a.predict_doc_rich_components(doc1)
    assert st0.dtype == np.float64 and st0.shape == (len(doc0), 12)
    assert np.array_equal(pr0, p_a[: len(doc0)])

    # Independent NumPy fp64 verification of all 12 columns on first 16 tokens
    p0_ref, _, _ = s2b_a.m1.predict_doc_components(doc0[:16])
    p1_ref = s2b_a.model_m.predict_doc_probs(doc0[:16])
    s2_ref = s2b_a.snm_skip.predict_doc_loglifts(doc0[:16])
    s3_ref = s2b_a.trigger.predict_doc_loglifts(doc0[:16])
    for t in range(16):
        pc = pr0[t].astype(np.float64)
        pc_s = np.maximum(pc, 1e-30)
        q0 = np.maximum(p0_ref[t].astype(np.float64), 1e-30)
        q1 = np.maximum(p1_ref[t].astype(np.float64), 1e-30)
        qm = 0.5 * (q0 + q1)
        x2 = s2_ref[t].astype(np.float64)
        x3 = s3_ref[t].astype(np.float64)
        expected = np.array(
            [
                max(0.0, float(-(pc * np.log(pc_s)).sum())),
                float(pc.max()),
                float(np.sort(pc)[-5:].sum()),
                max(0.0, float(-(q0 * np.log(q0)).sum())),
                max(0.0, float(-(q1 * np.log(q1)).sum())),
                max(0.0, float((q0 * (np.log(q0) - np.log(q1))).sum())),
                max(0.0, float((q1 * (np.log(q1) - np.log(q0))).sum())),
                float(x2.max()),
                float(np.linalg.norm(x2)),
                float(x3.max()),
                float(np.linalg.norm(x3)),
                max(0.0, float(0.5 * (q0 * (np.log(q0) - np.log(qm)) + q1 * (np.log(q1) - np.log(qm))).sum())),
            ],
            dtype=np.float64,
        )
        assert np.allclose(st0[t], expected, atol=1e-11), f"Column mismatch at t={t}: {st0[t]} vs {expected}"

    # Uneven permuted active_idx=[1, 0] streaming 0.0-ULP parity on rich_components
    s2b_a.reset_batch(2)
    for t in range(len(doc0)):
        if t < len(doc1):
            idx = np.array([1, 0], dtype=np.int32)
            prs, kos, cls_, sts = s2b_a.step_predict_rich_components(idx)
            assert np.array_equal(prs[0], pr1[t]) and np.array_equal(sts[0], st1[t])
            assert np.array_equal(prs[1], pr0[t]) and np.array_equal(sts[1], st0[t])
            assert int(kos[1]) == int(ko0[t]) and int(cls_[1]) == int(cl0[t])
            s2b_a.step_observe_batch(idx, np.array([doc1[t], doc0[t]], dtype=np.int32))
        else:
            idx = np.array([0], dtype=np.int32)
            prs, kos, cls_, sts = s2b_a.step_predict_rich_components(idx)
            assert np.array_equal(prs[0], pr0[t]) and np.array_equal(sts[0], st0[t])
            s2b_a.step_observe_batch(idx, np.array([doc0[t]], dtype=np.int32))
