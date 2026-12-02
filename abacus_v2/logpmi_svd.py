"""Module M3: Multi-Context Signed Dirichlet-LLR SVD (`tier="tier0"`).

Implements the Step 2A contract for `logpmi_svd.py`:
  - Two explicit modes (zero waste on memorized M1 bigrams in residual mode):
      1. `mode="raw"` (for `s2_c_pmi_stand`): unweighted co-occurrence (`s_t = 1.0`)
         exact signed Dirichlet log-likelihood ratio over active sparse context features
         (`extract_context_feature_ids_doc`) x V target tokens.
      2. `mode="residual"` (for `s2_c_pmi_blend` & `M4` keys): every `fit_docs` position `t`
         is weighted by M1 scalar residual surprise
             `s_t = clip(-log P_{M1}(w_t | h_t), surprise_min, surprise_max)`
         via `M1.predict_doc_target_probs`, focusing singular vectors on M1 misses.
  - Exact Signed Dirichlet-LLR Rank-1-Shifted Sparse Factorization (ZERO densification!):
        M_{f,w} = log((C_{f,w} + alpha * p_w) / ((c_f + alpha) * p_w))
                = log(1 + C_{f,w} / (alpha * p_w))  +  log(alpha / (c_f + alpha)) * 1^T
    Weighted by row importance r_f = (c_f + 1)^0.5 and column weight c_w = max(p_w, 1e-6)^0.25:
        M_tilde = diag(r_f) A_sp diag(c_w) + (r_f * d_f) c_w^T
    Deterministic randomized SVD (`r = 512` full / `r = 64` smoke, 2 power iterations,
    canonical sign fix) unweights back to EXACT log-odds factor space (zero Sigma^2 blowup!):
        U_ctx = (U * S) / r_f[:, None],    V_tgt = V / c_w[:, None]
    so `(U_ctx @ V_tgt.T)_{f, w} ~= M_{f, w}` directly in log-odds units with well-conditioned
    `V_tgt` row norms across the full vocabulary.
  - Direct log-odds context representation `q(h_t) in R^r` (zero over-parameterized Ridge):
      * 6 decay-weighted active-slot template group means `g_0..g_5` in `U_ctx` log-odds space
      * Strictly causal float64 document-topic EMA (`gamma = 0.96`) over long-range skip-bigram
        token vectors `U_topic[w_{t-1}]` (extracted directly from `U_ctx`, zero extra SVD)
  - Direct full V-way softmax readout (NO binary tree!):
        logits = det_mm(q(h_t), V_tgt.T) / tau_pmi + alpha_uni * log_p_uni
    with EXACTLY 4 scalars (`tau_pmi`, `alpha_uni`, `w_long`, `w_ema`) tuned by derivative-free
    Powell strictly on `dev_docs` (zero `gate_docs` touch).
  - Strict determinism: `allow_tf32=False`, `det_mm`, `float64` causal EMA + group accumulation,
    `use_f64_inference` on CPU, strict `fp32` on CUDA (0-ULP batch==stream parity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numba
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .dasan import (
    _canonical_sign_np,
    configure_determinism,
    det_mm,
    use_f64_inference,
)


# ---------------------------------------------------------------------------
# Optional lazy import of `sparse_skip` with isolated fallback
# ---------------------------------------------------------------------------

def _get_sparse_skip_extractors():
    """Return `(extract_doc, extract_step)` from `sparse_skip`, or deterministic fallback."""
    try:
        from . import sparse_skip as _ss

        return _ss.extract_context_feature_ids_doc, _ss.extract_context_feature_ids_step
    except ImportError:
        return _fallback_extract_context_feature_ids_doc, _fallback_extract_context_feature_ids_step


@dataclass
class _FallbackClassHierarchy:
    """Minimal deterministic frequency-bucket ClassHierarchy for isolated M3 unit tests."""

    vocab_size: int
    mid_k: int
    tok_to_c_mid: np.ndarray
    mid_members: list[np.ndarray]
    mid_local_idx: np.ndarray
    mid_sizes: np.ndarray

    @classmethod
    def fit(cls, fit_docs: Sequence[np.ndarray], vocab_size: int, mid_k: int = 32) -> "_FallbackClassHierarchy":
        counts = np.zeros(vocab_size, dtype=np.int64)
        for d in fit_docs:
            arr = np.asarray(d, dtype=np.int32)
            if len(arr) > 0:
                counts += np.bincount(arr, minlength=vocab_size)
        order = np.lexsort((np.arange(vocab_size, dtype=np.int64), -counts))
        k_eff = max(1, min(int(mid_k), int(vocab_size)))
        tok_to_c = np.zeros(vocab_size, dtype=np.int32)
        for rank_i, tok in enumerate(order):
            tok_to_c[int(tok)] = int((rank_i * k_eff) // vocab_size)
        members: list[np.ndarray] = []
        local_idx = np.zeros(vocab_size, dtype=np.int32)
        sizes = np.zeros(k_eff, dtype=np.int32)
        for c in range(k_eff):
            m = np.nonzero(tok_to_c == c)[0].astype(np.int32)
            members.append(m)
            sizes[c] = len(m)
            for li, tok in enumerate(m):
                local_idx[int(tok)] = li
        return cls(
            vocab_size=vocab_size,
            mid_k=k_eff,
            tok_to_c_mid=tok_to_c,
            mid_members=members,
            mid_local_idx=local_idx,
            mid_sizes=sizes,
        )


@numba.njit(cache=False)
def _fallback_extract_doc_numba(doc: np.ndarray, tok_to_c: np.ndarray) -> np.ndarray:
    """Deterministic strictly causal 18-slot context feature extractor fallback matching ."""
    n = doc.shape[0]
    out = np.full((n, 18), np.int64(-1), dtype=np.int64)
    for t in range(n):
        if t >= 1:
            w1 = np.int64(doc[t - 1])
            c1 = np.int64(tok_to_c[doc[t - 1]])
            out[t, 0] = (np.int64(0) << 56) | w1
            out[t, 14] = (np.int64(14) << 56) | c1
        if t >= 2:
            w1 = np.int64(doc[t - 1])
            w2 = np.int64(doc[t - 2])
            c1 = np.int64(tok_to_c[doc[t - 1]])
            c2 = np.int64(tok_to_c[doc[t - 2]])
            out[t, 1] = (np.int64(1) << 56) | (w2 << 16) | w1
            out[t, 3] = (np.int64(3) << 56) | w2
            out[t, 11] = (np.int64(11) << 56) | (w2 << 16) | c1
            out[t, 12] = (np.int64(12) << 56) | (c2 << 16) | w1
            out[t, 15] = (np.int64(15) << 56) | (c2 << 12) | c1
        if t >= 3:
            w1 = np.int64(doc[t - 1])
            w2 = np.int64(doc[t - 2])
            w3 = np.int64(doc[t - 3])
            c1 = np.int64(tok_to_c[doc[t - 1]])
            c2 = np.int64(tok_to_c[doc[t - 2]])
            c3 = np.int64(tok_to_c[doc[t - 3]])
            out[t, 2] = (np.int64(2) << 56) | (w3 << 32) | (w2 << 16) | w1
            out[t, 4] = (np.int64(4) << 56) | w3
            out[t, 8] = (np.int64(8) << 56) | (w3 << 16) | w1
            out[t, 10] = (np.int64(10) << 56) | (w3 << 16) | w2
            out[t, 13] = (np.int64(13) << 56) | (w3 << 16) | c1
            out[t, 16] = (np.int64(16) << 56) | (c3 << 24) | (c2 << 12) | c1
        if t >= 4:
            w1 = np.int64(doc[t - 1])
            w4 = np.int64(doc[t - 4])
            c1 = np.int64(tok_to_c[doc[t - 1]])
            c2 = np.int64(tok_to_c[doc[t - 2]])
            c3 = np.int64(tok_to_c[doc[t - 3]])
            c4 = np.int64(tok_to_c[doc[t - 4]])
            out[t, 5] = (np.int64(5) << 56) | w4
            out[t, 9] = (np.int64(9) << 56) | (w4 << 16) | w1
            out[t, 17] = (np.int64(17) << 56) | (c4 << 36) | (c3 << 24) | (c2 << 12) | c1
        if t >= 6:
            w6 = np.int64(doc[t - 6])
            out[t, 6] = (np.int64(6) << 56) | w6
        if t >= 12:
            w12 = np.int64(doc[t - 12])
            out[t, 7] = (np.int64(7) << 56) | w12
    return out


def _fallback_extract_context_feature_ids_doc(doc_tokens: np.ndarray, classes: Any) -> np.ndarray:
    arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    return _fallback_extract_doc_numba(arr, np.ascontiguousarray(classes.tok_to_c_mid, dtype=np.int32))


@numba.njit(cache=False)
def _fallback_extract_step_numba(
    tok_hist: np.ndarray, pos: np.ndarray, tok_to_c: np.ndarray
) -> np.ndarray:
    """Right-aligned `(B, W)` tok_hist fallback matching `sparse_skip` (`tok_hist[b, W - k] == w_{t-k}`)."""
    b_cnt, w_cap = tok_hist.shape
    out = np.full((b_cnt, 18), np.int64(-1), dtype=np.int64)
    for b in range(b_cnt):
        t = int(pos[b])
        if t >= 1 and w_cap >= 1:
            v1 = int(tok_hist[b, w_cap - 1])
            if v1 >= 0:
                w1 = np.int64(v1)
                c1 = np.int64(tok_to_c[v1])
                out[b, 0] = (np.int64(0) << 56) | w1
                out[b, 14] = (np.int64(14) << 56) | c1
        if t >= 2 and w_cap >= 2:
            v1 = int(tok_hist[b, w_cap - 1])
            v2 = int(tok_hist[b, w_cap - 2])
            if v1 >= 0 and v2 >= 0:
                w1 = np.int64(v1)
                w2 = np.int64(v2)
                c1 = np.int64(tok_to_c[v1])
                c2 = np.int64(tok_to_c[v2])
                out[b, 1] = (np.int64(1) << 56) | (w2 << 16) | w1
                out[b, 3] = (np.int64(3) << 56) | w2
                out[b, 11] = (np.int64(11) << 56) | (w2 << 16) | c1
                out[b, 12] = (np.int64(12) << 56) | (c2 << 16) | w1
                out[b, 15] = (np.int64(15) << 56) | (c2 << 12) | c1
        if t >= 3 and w_cap >= 3:
            v1 = int(tok_hist[b, w_cap - 1])
            v2 = int(tok_hist[b, w_cap - 2])
            v3 = int(tok_hist[b, w_cap - 3])
            if v1 >= 0 and v2 >= 0 and v3 >= 0:
                w1 = np.int64(v1)
                w2 = np.int64(v2)
                w3 = np.int64(v3)
                c1 = np.int64(tok_to_c[v1])
                c2 = np.int64(tok_to_c[v2])
                c3 = np.int64(tok_to_c[v3])
                out[b, 2] = (np.int64(2) << 56) | (w3 << 32) | (w2 << 16) | w1
                out[b, 4] = (np.int64(4) << 56) | w3
                out[b, 8] = (np.int64(8) << 56) | (w3 << 16) | w1
                out[b, 10] = (np.int64(10) << 56) | (w3 << 16) | w2
                out[b, 13] = (np.int64(13) << 56) | (w3 << 16) | c1
                out[b, 16] = (np.int64(16) << 56) | (c3 << 24) | (c2 << 12) | c1
        if t >= 4 and w_cap >= 4:
            v1 = int(tok_hist[b, w_cap - 1])
            v2 = int(tok_hist[b, w_cap - 2])
            v3 = int(tok_hist[b, w_cap - 3])
            v4 = int(tok_hist[b, w_cap - 4])
            if v1 >= 0 and v2 >= 0 and v3 >= 0 and v4 >= 0:
                w1 = np.int64(v1)
                w4 = np.int64(v4)
                c1 = np.int64(tok_to_c[v1])
                c2 = np.int64(tok_to_c[v2])
                c3 = np.int64(tok_to_c[v3])
                c4 = np.int64(tok_to_c[v4])
                out[b, 5] = (np.int64(5) << 56) | w4
                out[b, 9] = (np.int64(9) << 56) | (w4 << 16) | w1
                out[b, 17] = (np.int64(17) << 56) | (c4 << 36) | (c3 << 24) | (c2 << 12) | c1
        if t >= 6 and w_cap >= 6:
            v6 = int(tok_hist[b, w_cap - 6])
            if v6 >= 0:
                out[b, 6] = (np.int64(6) << 56) | np.int64(v6)
        if t >= 12 and w_cap >= 12:
            v12 = int(tok_hist[b, w_cap - 12])
            if v12 >= 0:
                out[b, 7] = (np.int64(7) << 56) | np.int64(v12)
    return out


def _fallback_extract_context_feature_ids_step(
    tok_hist: np.ndarray, pos: np.ndarray, classes: Any
) -> np.ndarray:
    return _fallback_extract_step_numba(
        np.ascontiguousarray(tok_hist, dtype=np.int32),
        np.ascontiguousarray(pos, dtype=np.int32),
        np.ascontiguousarray(classes.tok_to_c_mid, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# Fast Deterministic Numba Kernels (Feature Lookup, Run-Length Agg, EMA)
# ---------------------------------------------------------------------------

@numba.njit(cache=False)
def _rle_count_sorted_i64(sorted_keys: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    n = sorted_keys.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    surv = 0
    i = 0
    while i < n:
        k = sorted_keys[i]
        j = i + 1
        while j < n and sorted_keys[j] == k:
            j += 1
        if j - i >= min_count:
            surv += 1
        i = j
    u_keys = np.empty(surv, dtype=np.int64)
    u_cnts = np.empty(surv, dtype=np.int64)
    pos = 0
    i = 0
    while i < n:
        k = sorted_keys[i]
        j = i + 1
        while j < n and sorted_keys[j] == k:
            j += 1
        c = j - i
        if c >= min_count:
            u_keys[pos] = k
            u_cnts[pos] = c
            pos += 1
        i = j
    return u_keys, u_cnts


@numba.njit(cache=False)
def _bsearch_i64_1d(keys: np.ndarray, table: np.ndarray) -> np.ndarray:
    n = keys.shape[0]
    m = table.shape[0]
    out = np.full(n, np.int32(-1), dtype=np.int32)
    if m == 0:
        return out
    for i in range(n):
        k = keys[i]
        if k < 0:
            continue
        lo = 0
        hi = m - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            v = table[mid]
            if v == k:
                out[i] = np.int32(mid)
                break
            elif v < k:
                lo = mid + 1
            else:
                hi = mid - 1
    return out


@numba.njit(cache=False)
def _bsearch_i64_2d(keys: np.ndarray, table: np.ndarray) -> np.ndarray:
    n, f = keys.shape
    m = table.shape[0]
    out = np.full((n, f), np.int32(-1), dtype=np.int32)
    if m == 0:
        return out
    for i in range(n):
        for j in range(f):
            k = keys[i, j]
            if k < 0:
                continue
            lo = 0
            hi = m - 1
            while lo <= hi:
                mid = (lo + hi) >> 1
                v = table[mid]
                if v == k:
                    out[i, j] = np.int32(mid)
                    break
                elif v < k:
                    lo = mid + 1
                else:
                    hi = mid - 1
    return out


@numba.njit(cache=False)
def _rle_sum_pairs_numba(
    pairs_sorted: np.ndarray,
    weights_sorted: np.ndarray,
    min_pair_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length sum sorted uint64 `(f_idx << 16) | w` pairs keeping raw count >= min_pair_count."""
    n = pairs_sorted.shape[0]
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    surv = 0
    i = 0
    while i < n:
        p = pairs_sorted[i]
        j = i + 1
        while j < n and pairs_sorted[j] == p:
            j += 1
        if j - i >= min_pair_count:
            surv += 1
        i = j
    rows = np.empty(surv, dtype=np.int32)
    cols = np.empty(surv, dtype=np.int32)
    vals = np.empty(surv, dtype=np.float64)
    pos = 0
    i = 0
    while i < n:
        p = pairs_sorted[i]
        j = i + 1
        w_sum = weights_sorted[i]
        while j < n and pairs_sorted[j] == p:
            w_sum += weights_sorted[j]
            j += 1
        if j - i >= min_pair_count:
            rows[pos] = np.int32(p >> np.uint64(16))
            cols[pos] = np.int32(p & np.uint64(0xFFFF))
            vals[pos] = w_sum
            pos += 1
        i = j
    return rows, cols, vals


@numba.njit(cache=False)
def _ema_scan_topic_numba(
    doc_tokens: np.ndarray,
    u_topic_table: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Strictly causal float64 document-topic EMA scan: row t uses ONLY w_0..w_{t-1} (row 0 = zeros).

    Returns exact `(N, r)` float64 states matching `_step_observe_m3_numba` to 0 ULPs.
    """
    n = doc_tokens.shape[0]
    r = u_topic_table.shape[1]
    out = np.zeros((n, r), dtype=np.float64)
    state = np.zeros(r, dtype=np.float64)
    om = 1.0 - gamma
    for t in range(n):
        for d in range(r):
            out[t, d] = state[d]
        tok = doc_tokens[t]
        for d in range(r):
            state[d] = gamma * state[d] + om * np.float64(u_topic_table[tok, d])
    return out


@numba.njit(cache=False)
def _gather_local_long_numba(
    feat_idx: np.ndarray,
    u_ctx: np.ndarray,
    slot_to_group: np.ndarray,
    slot_weights: np.ndarray,
    local_weights: np.ndarray,
    long_weights: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-position `(q_local (N, r), q_long (N, r))` fp32 via active-slot group means."""
    n, f_active = feat_idx.shape
    r = u_ctx.shape[1]
    q_loc = np.zeros((n, r), dtype=np.float32)
    q_lng = np.zeros((n, r), dtype=np.float32)
    acc = np.zeros((n_groups, r), dtype=np.float64)
    w_sum = np.zeros(n_groups, dtype=np.float64)
    for i in range(n):
        for g in range(n_groups):
            w_sum[g] = 0.0
            for d in range(r):
                acc[g, d] = 0.0
        for m in range(f_active):
            idx = feat_idx[i, m]
            if idx >= 0:
                g = slot_to_group[m]
                sw = slot_weights[m]
                w_sum[g] += sw
                for d in range(r):
                    acc[g, d] += sw * np.float64(u_ctx[idx, d])
        for d in range(r):
            vl = 0.0
            vg = 0.0
            for g in range(n_groups):
                ws = w_sum[g]
                if ws > 0.0:
                    mean_gd = acc[g, d] / ws
                    vl += local_weights[g] * mean_gd
                    vg += long_weights[g] * mean_gd
            q_loc[i, d] = np.float32(vl)
            q_lng[i, d] = np.float32(vg)
    return q_loc, q_lng


@numba.njit(cache=False)
def _gather_weighted_q_numba(
    feat_idx: np.ndarray,
    u_ctx: np.ndarray,
    slot_to_group: np.ndarray,
    slot_weights: np.ndarray,
    group_weights: np.ndarray,
    ema_state_f64: np.ndarray,
    w_ema: float,
    n_groups: int,
) -> np.ndarray:
    """Single-pass row-independent exact float64 group-mean + topic-EMA -> `(N, r)` float32.

    Executed identically in `extract_doc_keys` and `_step_keys_tensor` for 0-ULP parity.
    """
    n, f_active = feat_idx.shape
    r = u_ctx.shape[1]
    out = np.zeros((n, r), dtype=np.float32)
    acc = np.zeros((n_groups, r), dtype=np.float64)
    w_sum = np.zeros(n_groups, dtype=np.float64)
    for i in range(n):
        for g in range(n_groups):
            w_sum[g] = 0.0
            for d in range(r):
                acc[g, d] = 0.0
        for m in range(f_active):
            idx = feat_idx[i, m]
            if idx >= 0:
                g = slot_to_group[m]
                sw = slot_weights[m]
                w_sum[g] += sw
                for d in range(r):
                    acc[g, d] += sw * np.float64(u_ctx[idx, d])
        for d in range(r):
            val = w_ema * ema_state_f64[i, d]
            for g in range(n_groups):
                ws = w_sum[g]
                if ws > 0.0:
                    val += group_weights[g] * (acc[g, d] / ws)
            out[i, d] = np.float32(val)
    return out


@numba.njit(cache=False)
def _step_observe_m3_numba(
    idx_np: np.ndarray,
    toks_np: np.ndarray,
    tok_hist: np.ndarray,
    pos: np.ndarray,
    ema_state: np.ndarray,
    u_topic_np: np.ndarray,
    gamma: float,
) -> None:
    """Compiled right-aligned history shift + float64 topic EMA update (0-ULP match with doc scan)."""
    cap = tok_hist.shape[1]
    r = u_topic_np.shape[1]
    om = 1.0 - gamma
    for i in range(idx_np.shape[0]):
        slot = idx_np[i]
        tok = toks_np[i]
        for k in range(cap - 1):
            tok_hist[slot, k] = tok_hist[slot, k + 1]
        tok_hist[slot, cap - 1] = tok
        pos[slot] += 1
        for d in range(r):
            ema_state[slot, d] = gamma * ema_state[slot, d] + om * np.float64(u_topic_np[tok, d])


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LogPMIConfig:
    rank: int = 512
    oversample: int = 32
    svd_power_iters: int = 2
    max_features: int = 600_000
    min_feat_count: int = 3
    min_pair_count: int = 2
    dirichlet_alpha: float = 15.0
    row_weight_power: float = 0.50
    col_weight_power: float = 0.25
    col_weight_floor: float = 1e-6
    topic_ema_gamma: float = 0.96
    n_tpl_groups: int = 6
    dev_tune_max_tokens: int = 16_384
    doc_chunk_tokens: int = 2_048
    det_chunk_rows: int = 64
    hist_cap: int = 64
    surprise_min: float = 0.20
    surprise_max: float = 6.0
    seed: int = 20261123
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "LogPMIConfig":
        return cls(
            rank=64,
            oversample=16,
            svd_power_iters=2,
            max_features=16_000,
            min_feat_count=1,
            min_pair_count=1,
            dirichlet_alpha=10.0,
            row_weight_power=0.50,
            col_weight_power=0.25,
            col_weight_floor=1e-6,
            topic_ema_gamma=0.96,
            n_tpl_groups=6,
            dev_tune_max_tokens=16_384,
            doc_chunk_tokens=512,
            det_chunk_rows=16,
            hist_cap=64,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "LogPMIConfig":
        return cls(
            rank=512,
            oversample=32,
            svd_power_iters=2,
            max_features=600_000,
            min_feat_count=3,
            min_pair_count=2,
            dirichlet_alpha=15.0,
            row_weight_power=0.50,
            col_weight_power=0.25,
            col_weight_floor=1e-6,
            topic_ema_gamma=0.96,
            n_tpl_groups=6,
            dev_tune_max_tokens=16_384,
            doc_chunk_tokens=2_048,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            hist_cap=64,
            device=device,
        )


# ---------------------------------------------------------------------------
# Deterministic Row+Col Weighted Signed Dirichlet-LLR Rank-1 Sparse SVD
# ---------------------------------------------------------------------------

def _det_qr_np(mat: np.ndarray, device: torch.device) -> np.ndarray:
    """Reduced QR orthogonalization (deterministic on CPU/CUDA)."""
    if device.type == "cuda":
        t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float32)).to(device)
        q, _ = torch.linalg.qr(t, mode="reduced")
        return q.cpu().numpy()
    q, _ = np.linalg.qr(np.ascontiguousarray(mat, dtype=np.float32), mode="reduced")
    return np.ascontiguousarray(q, dtype=np.float32)


def _deterministic_llr_rsvd(
    A_w_csr: sp.csr_matrix,
    u0: np.ndarray,
    cw: np.ndarray,
    rw: np.ndarray,
    rank: int,
    oversample: int,
    n_iter: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic randomized SVD of exact weighted signed Dirichlet-LLR operator:

        M_tilde = A_w_csr + u0 @ cw^T  (ZERO densification of N_feat x V!)

    Unweights `(U * S) / rw[:, None]` and `V / cw[:, None]` in float64 back to exact
    unweighted log-odds space so `(U_ctx @ V_tgt.T)_{f, w} ~= M_{f, w}` (zero Sigma^2 blowup).
    Returns `(U_ctx (N_feat, rank), S (rank,), V_tgt (V, rank))` fp32.
    """
    n_rows, n_cols = A_w_csr.shape
    r_eff = min(rank, n_rows, n_cols)
    if r_eff == 0 or A_w_csr.nnz == 0:
        return (
            np.zeros((n_rows, rank), dtype=np.float32),
            np.zeros((rank,), dtype=np.float32),
            np.zeros((n_cols, rank), dtype=np.float32),
        )

    k = min(r_eff + oversample, n_rows, n_cols)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n_cols, k)).astype(np.float32)

    A_w_T_csr = A_w_csr.T.tocsr()
    u0_32 = np.ascontiguousarray(u0, dtype=np.float32)
    cw_32 = np.ascontiguousarray(cw, dtype=np.float32)
    u0_64 = u0_32.astype(np.float64)
    cw_64 = cw_32.astype(np.float64)

    def _mm(X: np.ndarray) -> np.ndarray:
        Y = np.ascontiguousarray(A_w_csr @ X, dtype=np.float32)
        proj = (cw_64 @ X.astype(np.float64)).astype(np.float32)
        Y += np.outer(u0_32, proj)
        return Y

    def _mmt(Y: np.ndarray) -> np.ndarray:
        Z = np.ascontiguousarray(A_w_T_csr @ Y, dtype=np.float32)
        proj = (u0_64 @ Y.astype(np.float64)).astype(np.float32)
        Z += np.outer(cw_32, proj)
        return Z

    Q = _det_qr_np(_mm(omega), device)
    for _ in range(n_iter):
        Q_z = _det_qr_np(_mmt(Q), device)
        Q = _det_qr_np(_mm(Q_z), device)

    B = np.ascontiguousarray(_mmt(Q).T, dtype=np.float32)  # (k, n_cols)
    if device.type == "cuda":
        B_t = torch.from_numpy(B).to(device)
        U_b_t, S_t, Vh_t = torch.linalg.svd(B_t, full_matrices=False)
        U_b = U_b_t[:, :r_eff].cpu().numpy()
        S = S_t[:r_eff].cpu().numpy()
        V = Vh_t[:r_eff, :].T.cpu().numpy()
    else:
        U_b, S, Vh = np.linalg.svd(B, full_matrices=False)
        U_b = U_b[:, :r_eff].astype(np.float32)
        S = S[:r_eff].astype(np.float32)
        V = Vh[:r_eff, :].T.astype(np.float32)

    if device.type == "cuda":
        U_b_t = torch.from_numpy(np.ascontiguousarray(U_b)).to(device)
        U = np.empty((n_rows, r_eff), dtype=np.float32)
        blk = 65_536
        for s0 in range(0, n_rows, blk):
            s1 = min(n_rows, s0 + blk)
            q_t = torch.from_numpy(np.ascontiguousarray(Q[s0:s1])).to(device)
            U[s0:s1] = (q_t @ U_b_t).cpu().numpy()
    else:
        U = np.ascontiguousarray(Q @ U_b, dtype=np.float32)

    # Canonical sign fix on V (applying identical sign flips to U)
    V_fixed = _canonical_sign_np(V)
    for j in range(r_eff):
        if np.dot(V[:, j], V_fixed[:, j]) < 0.0:
            U[:, j] = -U[:, j]
    V = V_fixed

    # Unweight into exact log-odds factor space (float64 division -> fp32 storage)
    rw_safe = np.maximum(rw.astype(np.float64), 1e-8)
    cw_safe = np.maximum(cw.astype(np.float64), 1e-8)
    S_64 = np.maximum(S.astype(np.float64), 0.0)

    U_ctx = np.zeros((n_rows, rank), dtype=np.float32)
    V_tgt = np.zeros((n_cols, rank), dtype=np.float32)
    S_out = np.zeros((rank,), dtype=np.float32)

    U_ctx[:, :r_eff] = ((U.astype(np.float64) * S_64[None, :]) / rw_safe[:, None]).astype(np.float32)
    V_tgt[:, :r_eff] = (V.astype(np.float64) / cw_safe[:, None]).astype(np.float32)
    S_out[:r_eff] = S
    return U_ctx, S_out, V_tgt


# ---------------------------------------------------------------------------
# Template Group Topology & LogPMISVDPredictor (M3, Tier 0)
# ---------------------------------------------------------------------------

def _build_slot_to_group(f_active: int, n_tpl_groups: int) -> np.ndarray:
    """Deterministically assign F_active template slots into n_tpl_groups semantic buckets."""
    if f_active <= n_tpl_groups:
        return np.arange(f_active, dtype=np.int32)
    if f_active == 18 and n_tpl_groups == 6:
        # Exact alignment with `sparse_skip` slot ordering:
        # 0: unigram; 1..2: 2/3-grams; 3..7: skip-bigrams (2,3,4,6,12);
        # 8..10: skip-trigrams; 11..13: mixed word x c_mid; 14..17: c_mid 1..4-grams.
        return np.array(
            [0, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5],
            dtype=np.int32,
        )
    edges = np.linspace(0, f_active, n_tpl_groups + 1, dtype=np.int32)
    mapping = np.zeros(f_active, dtype=np.int32)
    for g in range(n_tpl_groups):
        mapping[edges[g] : edges[g + 1]] = g
    return mapping


def _build_slot_weights(f_active: int) -> np.ndarray:
    """Per-slot within-group decay prior weights matching the 18-slot `sparse_skip` topology."""
    if f_active == 18:
        return np.array(
            [
                1.0,                         # slot 0: w_{t-1}
                1.0, 1.0,                    # slots 1..2: 2/3-gram
                1.0, 0.70, 0.50, 0.35, 0.25, # slots 3..7: skip-bigrams lags 2,3,4,6,12
                1.0, 0.80, 0.70,             # slots 8..10: skip-trigrams
                1.0, 1.0, 0.70,              # slots 11..13: mixed word x c_mid
                0.50, 0.70, 1.0, 1.0,        # slots 14..17: c_mid 1..4-grams
            ],
            dtype=np.float64,
        )
    return np.ones(f_active, dtype=np.float64)


def _build_local_long_group_bases(n_tpl_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(local_base, long_base)` group weights over `n_tpl_groups`."""
    if n_tpl_groups == 6:
        local_b = np.array([0.50, 0.40, 0.0, 0.0, 0.25, 0.0], dtype=np.float64)
        long_b = np.array([0.0, 0.0, 0.30, 0.20, 0.0, 0.35], dtype=np.float64)
        return local_b, long_b
    half = max(1, n_tpl_groups // 2)
    local_b = np.zeros(n_tpl_groups, dtype=np.float64)
    long_b = np.zeros(n_tpl_groups, dtype=np.float64)
    local_b[:half] = 1.0 / float(half)
    if half < n_tpl_groups:
        long_b[half:] = 1.0 / float(n_tpl_groups - half)
    return local_b, long_b


class LogPMISVDPredictor:
    """Module M3: Multi-Context Raw / Residual Signed Dirichlet-LLR SVD (`tier="tier0"`)."""

    def __init__(
        self,
        cfg: Optional[LogPMIConfig] = None,
        *,
        mode: str = "raw",
        classes: Optional[Any] = None,
        m1: Optional[Any] = None,
        name: Optional[str] = None,
    ) -> None:
        if mode not in ("raw", "residual"):
            raise ValueError(f"LogPMISVDPredictor mode must be 'raw' or 'residual', got {mode!r}")
        self.cfg = cfg if cfg is not None else LogPMIConfig()
        self.mode = mode
        self.classes = classes
        self.m1 = m1
        self.name = name if name is not None else (
            "s2_c_pmi_stand" if mode == "raw" else "s2_c_pmi_res"
        )
        self.tier: str = "tier0"
        self.device: str = self.cfg.device
        self._device = torch.device(self.cfg.device)
        self.rank: int = int(self.cfg.rank)
        self.vocab_size: int = 0
        self.f_active: int = 18
        self.n_tpl_groups: int = int(self.cfg.n_tpl_groups)
        self.slot_to_group: np.ndarray = _build_slot_to_group(18, self.n_tpl_groups)
        self.slot_weights: np.ndarray = _build_slot_weights(18)
        self.local_base, self.long_base = _build_local_long_group_bases(self.n_tpl_groups)
        self.group_weights: np.ndarray = (self.local_base + self.long_base).copy()

        # Fitted artifacts
        self.feat_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.U_ctx: np.ndarray = np.empty((0, self.rank), dtype=np.float32)
        self.U_topic_np: np.ndarray = np.empty((0, self.rank), dtype=np.float32)
        self.V_tgt: Optional[torch.Tensor] = None       # (V, r) fp32 on device
        self.V_tgt_T: Optional[torch.Tensor] = None     # (r, V) fp32 contiguous on device
        self.V_tgt_np: np.ndarray = np.empty((0, self.rank), dtype=np.float32)
        self.log_p_uni: Optional[torch.Tensor] = None   # (V,) fp32 on device

        # Exactly 4 tuned scalars (Powell on dev_docs ONLY)
        self.tau_pmi: float = 1.0
        self.alpha_uni: float = 0.5
        self.w_long: float = 1.0
        self.w_ema: float = 0.25
        self.n_tuned_scalars: int = 4

        # Streaming state (reset per batch)
        self._batch_size: int = 0
        self._tok_hist: Optional[np.ndarray] = None
        self._pos: Optional[np.ndarray] = None
        self._ema_state: Optional[np.ndarray] = None

        self._extract_doc_fn = None
        self._extract_step_fn = None

    def _ensure_extractors(self) -> None:
        if self._extract_doc_fn is None or self._extract_step_fn is None:
            self._extract_doc_fn, self._extract_step_fn = _get_sparse_skip_extractors()

    def _compute_doc_surprise_weights(self, doc: np.ndarray) -> np.ndarray:
        n = len(doc)
        if self.mode == "raw" or self.m1 is None or n == 0:
            return np.ones(n, dtype=np.float64)
        p_t = np.asarray(self.m1.predict_doc_target_probs(doc), dtype=np.float64)
        surp = -np.log(np.maximum(p_t, 1e-12))
        return np.clip(surp, self.cfg.surprise_min, self.cfg.surprise_max)

    def _build_weighted_llr_components(
        self,
        fit_docs: list[np.ndarray],
        doc_weights: list[np.ndarray],
        vocab_size: int,
    ) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
        """Build active feature table + weighted signed Dirichlet-LLR sparse+rank-1 components.

        Returns `(A_w_csr (N_feat, V) fp32, u0 (N_feat,) fp32, cw (V,) fp32, rw (N_feat,) fp32)`.
        """
        self._ensure_extractors()
        assert self._extract_doc_fn is not None

        f_active = 18
        for d in fit_docs:
            if len(d) > 0:
                sample_f = self._extract_doc_fn(d[: min(len(d), 8)], self.classes)
                f_active = int(sample_f.shape[1])
                break
        self.f_active = f_active
        self.n_tpl_groups = min(int(self.cfg.n_tpl_groups), f_active)
        self.slot_to_group = _build_slot_to_group(f_active, self.n_tpl_groups)
        self.slot_weights = _build_slot_weights(f_active)
        self.local_base, self.long_base = _build_local_long_group_bases(self.n_tpl_groups)

        total_toks = sum(len(d) for d in fit_docs)
        all_targets = np.empty(total_toks, dtype=np.int32)
        all_weights = np.empty(total_toks, dtype=np.float64)
        pos = 0
        for d, w in zip(fit_docs, doc_weights):
            ln = len(d)
            if ln > 0:
                all_targets[pos : pos + ln] = d
                all_weights[pos : pos + ln] = w
                pos += ln

        batch_tpls = 6
        cand_keys_list: list[np.ndarray] = []
        cand_cnts_list: list[np.ndarray] = []
        for t_lo in range(0, f_active, batch_tpls):
            t_hi = min(f_active, t_lo + batch_tpls)
            buf = np.empty((total_toks, t_hi - t_lo), dtype=np.int64)
            p = 0
            for d in fit_docs:
                ln = len(d)
                if ln > 0:
                    f_doc = self._extract_doc_fn(d, self.classes)
                    buf[p : p + ln, :] = f_doc[:, t_lo:t_hi]
                    p += ln
            for j in range(t_hi - t_lo):
                col = buf[:, j]
                valid = col[col >= 0]
                if len(valid) == 0:
                    continue
                valid.sort()
                uk, uc = _rle_count_sorted_i64(valid, self.cfg.min_feat_count)
                if len(uk) > 0:
                    cand_keys_list.append(uk)
                    cand_cnts_list.append(uc)
            del buf

        if not cand_keys_list:
            self.feat_keys = np.empty(0, dtype=np.int64)
            return (
                sp.csr_matrix((0, vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.ones(vocab_size, dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )

        all_uk = np.concatenate(cand_keys_list)
        all_uc = np.concatenate(cand_cnts_list)
        order_k = np.argsort(all_uk, kind="mergesort")
        all_uk = all_uk[order_k]
        all_uc = all_uc[order_k]
        uniq_k, first_idx = np.unique(all_uk, return_index=True)
        uniq_c = np.add.reduceat(all_uc, first_idx)

        if len(uniq_k) > self.cfg.max_features:
            sel_order = np.lexsort((uniq_k, -uniq_c))[: self.cfg.max_features]
            uniq_k = np.sort(uniq_k[sel_order])

        self.feat_keys = np.ascontiguousarray(uniq_k, dtype=np.int64)
        n_feat = len(self.feat_keys)

        # Pass 2: Build weighted co-occurrence CSR template-batch-by-template-batch
        row_sums = np.zeros(n_feat, dtype=np.float64)
        col_sums = np.zeros(vocab_size, dtype=np.float64)
        total_w = float(all_weights.sum())
        np.add.at(col_sums, all_targets, all_weights)

        csr_rows_list: list[np.ndarray] = []
        csr_cols_list: list[np.ndarray] = []
        csr_vals_list: list[np.ndarray] = []

        for t_lo in range(0, f_active, batch_tpls):
            t_hi = min(f_active, t_lo + batch_tpls)
            idx_buf = np.empty((total_toks, t_hi - t_lo), dtype=np.int32)
            p = 0
            for d in fit_docs:
                ln = len(d)
                if ln > 0:
                    f_doc = self._extract_doc_fn(d, self.classes)
                    idx_buf[p : p + ln, :] = _bsearch_i64_2d(
                        np.ascontiguousarray(f_doc[:, t_lo:t_hi], dtype=np.int64),
                        self.feat_keys,
                    )
                    p += ln

            for j in range(t_hi - t_lo):
                f_col = idx_buf[:, j]
                mask = f_col >= 0
                if not np.any(mask):
                    continue
                f_valid = f_col[mask]
                y_valid = all_targets[mask]
                w_valid = all_weights[mask]
                np.add.at(row_sums, f_valid, w_valid)

                pairs = (f_valid.astype(np.uint64) << np.uint64(16)) | y_valid.astype(np.uint64)
                perm = np.argsort(pairs, kind="mergesort")
                r_j, c_j, v_j = _rle_sum_pairs_numba(
                    pairs[perm], w_valid[perm], self.cfg.min_pair_count
                )
                if len(r_j) > 0:
                    csr_rows_list.append(r_j)
                    csr_cols_list.append(c_j)
                    csr_vals_list.append(v_j)
            del idx_buf

        if not csr_rows_list:
            return (
                sp.csr_matrix((n_feat, vocab_size), dtype=np.float32),
                np.zeros(n_feat, dtype=np.float32),
                np.ones(vocab_size, dtype=np.float32),
                np.ones(n_feat, dtype=np.float32),
            )

        rows_all = np.concatenate(csr_rows_list)
        cols_all = np.concatenate(csr_cols_list)
        vals_all = np.concatenate(csr_vals_list)
        M_cnt = sp.csr_matrix(
            (vals_all, (rows_all, cols_all)),
            shape=(n_feat, vocab_size),
            dtype=np.float64,
        )
        M_cnt.sum_duplicates()

        # Exact Signed Dirichlet-LLR:
        # M_{f,w} = log(1 + C_{f,w} / (alpha_eff * p_w)) + log(alpha_eff / (row_sums[f] + alpha_eff))
        # Scale alpha by mean surprise weight so residual mode keeps the exact same effective prior count!
        mean_w = total_w / float(max(total_toks, 1))
        alpha_eff = float(self.cfg.dirichlet_alpha) * max(mean_w, 1e-6)
        p_w = (col_sums + 1.0) / (total_w + float(vocab_size))

        rw = (row_sums + max(mean_w, 1e-6)) ** float(self.cfg.row_weight_power)
        cw = np.maximum(p_w, float(self.cfg.col_weight_floor)) ** float(self.cfg.col_weight_power)
        d_row = np.log(alpha_eff / (row_sums + alpha_eff))
        u0 = (rw * d_row).astype(np.float32)

        coo = M_cnt.tocoo()
        a_vals = np.log1p(coo.data / np.maximum(alpha_eff * p_w[coo.col], 1e-18))
        w_vals = (a_vals * rw[coo.row] * cw[coo.col]).astype(np.float32)
        A_w_csr = sp.csr_matrix(
            (w_vals, (coo.row, coo.col)),
            shape=(n_feat, vocab_size),
            dtype=np.float32,
        )
        return A_w_csr, u0, cw.astype(np.float32), rw.astype(np.float32)

    def _build_topic_table(self, vocab_size: int) -> np.ndarray:
        """Build causal document-topic table `U_topic (V, r)` directly from long-range skip-bigram rows of `U_ctx`.

        Uses slots 6 (lag 6), 7 (lag 12), 5 (lag 4) when present, falling back to lags 3/2 (slots 4/3)
        for rare tokens. Lives natively in `V_tgt` log-odds space with zero extra SVD or Ridge.
        """
        u_topic = np.zeros((vocab_size, self.rank), dtype=np.float32)
        n_feat = len(self.feat_keys)
        if n_feat == 0:
            return u_topic
        tok_ids = np.arange(vocab_size, dtype=np.int64)
        # Primary long-range topic slots: lag 6 (tid=6), lag 12 (tid=7), lag 4 (tid=5)
        prim_tids = (6, 7, 5)
        fb_tids = (4, 3)

        acc = np.zeros((vocab_size, self.rank), dtype=np.float64)
        cnt = np.zeros(vocab_size, dtype=np.int32)
        for tid in prim_tids:
            keys = (np.int64(tid) << np.int64(56)) | tok_ids
            pos = _bsearch_i64_1d(keys, self.feat_keys)
            hit = pos >= 0
            if np.any(hit):
                acc[hit] += self.U_ctx[pos[hit]].astype(np.float64)
                cnt[hit] += 1

        miss = cnt == 0
        if np.any(miss):
            miss_toks = tok_ids[miss]
            for tid in fb_tids:
                keys = (np.int64(tid) << np.int64(56)) | miss_toks
                pos = _bsearch_i64_1d(keys, self.feat_keys)
                hit = pos >= 0
                if np.any(hit):
                    t_hit = miss_toks[hit]
                    acc[t_hit] += self.U_ctx[pos[hit]].astype(np.float64)
                    cnt[t_hit] += 1

        has = cnt > 0
        if np.any(has):
            u_topic[has] = (acc[has] / cnt[has, None].astype(np.float64)).astype(np.float32)
        return np.ascontiguousarray(u_topic, dtype=np.float32)

    def _logits_from_q_tensor(
        self,
        q_t: torch.Tensor,
        tau_pmi: float,
        alpha_uni: float,
    ) -> torch.Tensor:
        """Compute direct V-way logits (B, V) via `det_mm` (fp64 on CPU, strict fp32 on CUDA)."""
        assert self.V_tgt_T is not None and self.log_p_uni is not None
        raw = det_mm(q_t, self.V_tgt_T, self.cfg.det_chunk_rows)
        if use_f64_inference(raw.device):
            return raw.double() * (1.0 / float(tau_pmi)) + float(alpha_uni) * self.log_p_uni.double()[None, :]
        return raw * float(1.0 / tau_pmi) + float(alpha_uni) * self.log_p_uni[None, :]

    def _logprobs_from_q_tensor(
        self,
        q_t: torch.Tensor,
        tau_pmi: float,
        alpha_uni: float,
    ) -> torch.Tensor:
        logits = self._logits_from_q_tensor(q_t, tau_pmi, alpha_uni)
        return F.log_softmax(logits, dim=-1).float()

    def _probs_from_q_tensor(
        self,
        q_t: torch.Tensor,
        tau_pmi: float,
        alpha_uni: float,
    ) -> torch.Tensor:
        logits = self._logits_from_q_tensor(q_t, tau_pmi, alpha_uni)
        return F.softmax(logits, dim=-1).float()

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit weighted signed Dirichlet-LLR SVD on `train_docs`; tune 4 scalars on `dev_docs`."""
        configure_determinism(self.cfg.seed)
        self.vocab_size = int(vocab_size)
        if self.classes is None:
            try:
                from .sparse_skip import ClassHierarchy

                k_lvls = (16, 32, 64) if self.rank <= 64 else (64, 256, 1024)
                self.classes = ClassHierarchy.fit(train_docs, vocab_size, k_levels=k_lvls, seed=self.cfg.seed)
            except ImportError:
                self.classes = _FallbackClassHierarchy.fit(
                    train_docs, vocab_size, mid_k=32 if self.rank <= 64 else 256
                )

        # Unigram log-prior on train_docs ONLY
        uni_cnt = np.zeros(vocab_size, dtype=np.float64)
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            if len(arr) > 0:
                uni_cnt += np.bincount(arr, minlength=vocab_size)
        p_uni = (uni_cnt + 0.5) / (float(uni_cnt.sum()) + 0.5 * float(vocab_size))
        self.log_p_uni = torch.from_numpy(np.log(p_uni).astype(np.float32)).to(self._device)

        # 1. Exact per-position surprise weights (1.0 for raw; clipped -log P_M1 for residual)
        doc_weights = [self._compute_doc_surprise_weights(d) for d in train_docs]

        # 2. Row+Col Weighted Signed Dirichlet-LLR Sparse+Rank-1 Randomized SVD
        A_w_csr, u0, cw, rw = self._build_weighted_llr_components(train_docs, doc_weights, vocab_size)
        U_ctx, _S, V_tgt = _deterministic_llr_rsvd(
            A_w_csr,
            u0=u0,
            cw=cw,
            rw=rw,
            rank=self.rank,
            oversample=self.cfg.oversample,
            n_iter=self.cfg.svd_power_iters,
            seed=self.cfg.seed,
            device=self._device,
        )
        del A_w_csr, u0, cw, rw
        self.U_ctx = np.ascontiguousarray(U_ctx, dtype=np.float32)
        self.V_tgt_np = np.ascontiguousarray(V_tgt, dtype=np.float32)
        self.V_tgt = torch.from_numpy(self.V_tgt_np).to(self._device, dtype=torch.float32).contiguous()
        self.V_tgt_T = self.V_tgt.T.contiguous()

        # 3. Document-topic embedding table in native V_tgt log-odds space
        self.U_topic_np = self._build_topic_table(vocab_size)

        # 4. Tune EXACTLY 4 scalars (log_tau_pmi, alpha_uni, w_long, w_ema) via Powell on dev_docs ONLY
        self._ensure_extractors()
        assert self._extract_doc_fn is not None

        q_loc_list: list[np.ndarray] = []
        q_lng_list: list[np.ndarray] = []
        q_ema_list: list[np.ndarray] = []
        y_dev_list: list[np.ndarray] = []
        dev_toks = 0
        gamma = float(self.cfg.topic_ema_gamma)

        for d in dev_docs:
            if len(d) == 0:
                continue
            if dev_toks >= self.cfg.dev_tune_max_tokens:
                break
            take = min(len(d), self.cfg.dev_tune_max_tokens - dev_toks)
            sub = np.ascontiguousarray(d[:take], dtype=np.int32)
            f_ids = self._extract_doc_fn(sub, self.classes)
            f_idx = _bsearch_i64_2d(np.ascontiguousarray(f_ids, dtype=np.int64), self.feat_keys)
            ql, qg = _gather_local_long_numba(
                f_idx,
                self.U_ctx,
                self.slot_to_group,
                self.slot_weights,
                self.local_base,
                self.long_base,
                self.n_tpl_groups,
            )
            qe = _ema_scan_topic_numba(sub, self.U_topic_np, gamma).astype(np.float32)
            q_loc_list.append(ql)
            q_lng_list.append(qg)
            q_ema_list.append(qe)
            y_dev_list.append(sub)
            dev_toks += take

        if q_loc_list:
            q_loc_dev = torch.from_numpy(np.concatenate(q_loc_list, axis=0)).to(self._device)
            q_lng_dev = torch.from_numpy(np.concatenate(q_lng_list, axis=0)).to(self._device)
            q_ema_dev = torch.from_numpy(np.concatenate(q_ema_list, axis=0)).to(self._device)
            y_dev_t = torch.from_numpy(np.concatenate(y_dev_list, axis=0).astype(np.int64)).to(self._device)
            n_d = int(y_dev_t.shape[0])
            eval_chunk = min(int(self.cfg.doc_chunk_tokens), 2048)

            def _eval_dev_4(tau: float, a_uni: float, wl: float, we: float) -> float:
                tot_nll = 0.0
                for s0 in range(0, n_d, eval_chunk):
                    s1 = min(n_d, s0 + eval_chunk)
                    qt = q_loc_dev[s0:s1] + float(wl) * q_lng_dev[s0:s1] + float(we) * q_ema_dev[s0:s1]
                    lp = self._logprobs_from_q_tensor(qt, tau, a_uni)
                    yt = y_dev_t[s0:s1]
                    tot_nll += float((-lp[torch.arange(s1 - s0, device=self._device), yt]).double().sum().item())
                return tot_nll / max(n_d, 1)

            def _powell_obj(params: np.ndarray) -> float:
                tau = math.exp(float(np.clip(params[0], math.log(0.10), math.log(10.0))))
                a_uni = float(np.clip(params[1], 0.0, 2.0))
                wl = float(np.clip(params[2], 0.0, 3.0))
                we = float(np.clip(params[3], 0.0, 3.0))
                return _eval_dev_4(tau, a_uni, wl, we)

            bounds = [
                (math.log(0.10), math.log(10.0)),
                (0.0, 2.0),
                (0.0, 3.0),
                (0.0, 2.0),
            ]
            res = scipy.optimize.minimize(
                _powell_obj,
                x0=np.array([0.0, 0.5, 1.0, 0.25], dtype=np.float64),
                method="Powell",
                bounds=bounds,
                options={"maxiter": 6, "maxfev": 80, "xtol": 1e-2, "ftol": 1e-4},
            )
            p_opt = res.x
            self.tau_pmi = float(math.exp(float(np.clip(p_opt[0], math.log(0.10), math.log(10.0)))))
            self.alpha_uni = float(np.clip(p_opt[1], 0.0, 2.0))
            self.w_long = float(np.clip(p_opt[2], 0.0, 3.0))
            self.w_ema = float(np.clip(p_opt[3], 0.0, 2.0))
            del q_loc_dev, q_lng_dev, q_ema_dev, y_dev_t
        else:
            self.tau_pmi = 1.0
            self.alpha_uni = 0.5
            self.w_long = 1.0
            self.w_ema = 0.25

        self.group_weights = np.ascontiguousarray(
            self.local_base + float(self.w_long) * self.long_base, dtype=np.float64
        )
        self.n_tuned_scalars = 4

    # -----------------------------------------------------------------------
    # Keys & Log-Probabilities (Batch Doc Pass & Step-by-Step Streaming)
    # -----------------------------------------------------------------------

    def extract_doc_keys(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Strictly causal context keys `q(h_t)` of shape `(len(doc_tokens), r)` fp32."""
        self._ensure_extractors()
        assert self._extract_doc_fn is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.rank), dtype=np.float32)
        f_ids = self._extract_doc_fn(arr, self.classes)
        f_idx = _bsearch_i64_2d(np.ascontiguousarray(f_ids, dtype=np.int64), self.feat_keys)
        ema_f64 = _ema_scan_topic_numba(arr, self.U_topic_np, float(self.cfg.topic_ema_gamma))
        return _gather_weighted_q_numba(
            f_idx,
            self.U_ctx,
            self.slot_to_group,
            self.slot_weights,
            self.group_weights,
            ema_f64,
            float(self.w_ema),
            self.n_tpl_groups,
        )

    def extract_doc_keys_and_logprobs(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(q_doc (N, r) fp32, log_probs (N, V) fp32)` in a single pass."""
        q_doc = self.extract_doc_keys(doc_tokens)
        n = len(q_doc)
        lp_out = np.empty((n, self.vocab_size), dtype=np.float32)
        chunk = self.cfg.doc_chunk_tokens
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            qt = torch.from_numpy(np.ascontiguousarray(q_doc[s0:s1])).to(self._device)
            lp_out[s0:s1] = self._logprobs_from_q_tensor(qt, self.tau_pmi, self.alpha_uni).cpu().numpy()
        return q_doc, lp_out

    def predict_doc_logprobs(self, doc_tokens: np.ndarray) -> np.ndarray:
        _, lp = self.extract_doc_keys_and_logprobs(doc_tokens)
        return lp

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Predictor protocol: float32 (N, V), row t is P(w_t | w_0..w_{t-1})."""
        q_doc = self.extract_doc_keys(doc_tokens)
        n = len(q_doc)
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        chunk = self.cfg.doc_chunk_tokens
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            qt = torch.from_numpy(np.ascontiguousarray(q_doc[s0:s1])).to(self._device)
            p_out[s0:s1] = self._probs_from_q_tensor(qt, self.tau_pmi, self.alpha_uni).cpu().numpy()
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        self._batch_size = int(batch_size)
        # Right-aligned history buffer matching `sparse_skip`: tok_hist[b, cap - k] == w_{t - k}, -1 padded
        self._tok_hist = np.full((self._batch_size, self.cfg.hist_cap), -1, dtype=np.int32)
        self._pos = np.zeros(self._batch_size, dtype=np.int32)
        self._ema_state = np.zeros((self._batch_size, self.rank), dtype=np.float64)

    def _step_keys_np(self, active_idx: np.ndarray) -> np.ndarray:
        self._ensure_extractors()
        assert (
            self._extract_step_fn is not None
            and self._tok_hist is not None
            and self._pos is not None
            and self._ema_state is not None
        )
        idx_np = np.asarray(active_idx, dtype=np.int64)
        b_act = len(idx_np)
        if b_act == 0:
            return np.empty((0, self.rank), dtype=np.float32)

        hist_sub = np.ascontiguousarray(self._tok_hist[idx_np], dtype=np.int32)
        pos_sub = np.ascontiguousarray(self._pos[idx_np], dtype=np.int32)
        f_ids = self._extract_step_fn(hist_sub, pos_sub, self.classes)
        f_idx = _bsearch_i64_2d(np.ascontiguousarray(f_ids, dtype=np.int64), self.feat_keys)
        ema_sub = np.ascontiguousarray(self._ema_state[idx_np], dtype=np.float64)
        return _gather_weighted_q_numba(
            f_idx,
            self.U_ctx,
            self.slot_to_group,
            self.slot_weights,
            self.group_weights,
            ema_sub,
            float(self.w_ema),
            self.n_tpl_groups,
        )

    def step_keys_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Streaming counterpart of `extract_doc_keys`: float32 `(len(active_idx), r)`."""
        return self._step_keys_np(active_idx)

    def step_keys_and_logprobs_batch(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        q_np = self._step_keys_np(active_idx)
        if len(q_np) == 0:
            return q_np, np.empty((0, self.vocab_size), dtype=np.float32)
        qt = torch.from_numpy(q_np).to(self._device)
        lp = self._logprobs_from_q_tensor(qt, self.tau_pmi, self.alpha_uni)
        return q_np, lp.cpu().numpy()

    def step_predict_logprobs_batch(self, active_idx: np.ndarray) -> np.ndarray:
        _, lp = self.step_keys_and_logprobs_batch(active_idx)
        return lp

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        q_np = self._step_keys_np(active_idx)
        if len(q_np) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        qt = torch.from_numpy(q_np).to(self._device)
        return self._probs_from_q_tensor(qt, self.tau_pmi, self.alpha_uni).cpu().numpy()

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self._tok_hist is not None and self._pos is not None and self._ema_state is not None
        idx_np = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks_np = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx_np) == 0:
            return
        _step_observe_m3_numba(
            idx_np,
            toks_np,
            self._tok_hist,
            self._pos,
            self._ema_state,
            self.U_topic_np,
            float(self.cfg.topic_ema_gamma),
        )
