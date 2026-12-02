"""Step 7 Track 7D (D2): All-Suffix Hierarchical Pitman-Yor Sequence Memoizer (`HPYP-∞`).

Strictly Tier-0 (`tier = "tier0"`, `exact_batch_stream_cdf = True`):
zero neural networks, zero gradients, zero backpropagation, zero SGD/Adam,
zero `torch` imports, zero `index_add_`/`scatter_add_`/`argpartition`.

Architecture (Step 7 locked contract v2 §3 D2):
- Depths `0..4`: Exact collision-free sorted packed-`uint64` CSR tables over the rung
  training documents storing Kneser-Ney type-continuation counts `c_d(w)` (raw counts for
  BOS-initial contexts, and raw counts at depth `max_depth` if `max_depth <= 4`), exact
  total count `c_d = sum_w c_d(w)`, and exact distinct successor count `T_d`.
- Depths `5..L*` (`L* <= max_depth = 64`): Exact suffix-array ranges `[lo_d, hi_d)` from
  `ReversedSuffixArrayIndex` (reused read-only from `infinigram_sa.py`).
  * For `span = hi_d - lo_d <= max_scan` (`4096`): exact scan of every range position.
  * For `span > max_scan`: deterministic stride sample of `max_scan` positions, scaling
    each sampled valid type count by `scale = span / max_scan`, setting `c_d = span`
    when all sampled positions are non-BOS (and `valid * scale` when any sampled hit
    precedes BOS so `sum_w c_d(w) == c_d` identically), and `T_d =` distinct valid types
    in the sample (documented lower-biased estimate). Guarantees exact `|sum_w p_d(w) - 1| < 1e-12`
    on every row including sampled ranges.
- KN-style "one table per type" Pitman-Yor recursion at every depth `d = 0..L*`:
      p_{-1}(w) = 1 / V
      p_d(w) = max(c_d(w) - delta_d, 0) / (c_d + theta_d)
               + ((theta_d + delta_d * T_d) / (c_d + theta_d)) * p_{d-1}(w)
  evaluated in O(V) total per token via exact suffix backoff products `W_d`.
- Hyperparameters: `(delta_d, theta_d)` for `d in 0..8` and shared `(delta_9+, theta_9+)`
  for `d >= 9` (`20 <= 20` scalars, `<= 30` global Tier-0 cap), fit by gradient-free
  golden-section coordinate search strictly on `dev_fit_clean`.
- Determinism (R1/R6): `predict_doc_probs` and `step_predict_batch` invoke ONE shared
  row-independent CPU `fp64` kernel (`_hpyp_predict_row_f64`), casting to `fp32` only at
  the end -> exact `0.0` ULP batch == stream parity.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numba
import numpy as np

from .cache_kn6 import _dispatch_nogil_chunks
from .infinigram_sa import (
    ReversedSuffixArrayIndex,
    _rev_sa_lower_bound,
    _rev_sa_upper_bound,
)
from .kn5 import _bsearch_u64, _pack_ctx_at, _radix_pass, _radix_pass_left
from .sparse_skip import GLOBAL_TIER0_SCALAR_CAP

HPYP_NUM_PARAM_DEPTHS: int = 10  # d = 0..8 individual, d >= 9 shared -> 20 scalars
HPYP_MAX_TABLE_DEPTH: int = 4    # Exact packed-uint64 CSR tables for depths 0..4


@dataclass
class HPYPConfig:
    max_depth: int = 64
    max_scan: int = 4096
    dev_max_tokens: int = 250_000
    coord_sweeps: int = 4
    golden_iters: int = 18
    delta_min: float = 0.01
    delta_max: float = 0.99
    theta_max: float = 200.0
    delta_init: float = 0.75
    theta_init: float = 1.0
    seed: int = 20261201

    @classmethod
    def smoke(cls) -> "HPYPConfig":
        return cls(
            max_depth=16,
            max_scan=256,
            dev_max_tokens=16_384,
            coord_sweeps=2,
            golden_iters=14,
            delta_min=0.01,
            delta_max=0.99,
            theta_max=200.0,
            delta_init=0.75,
            theta_init=1.0,
            seed=20261201,
        )

    @classmethod
    def full(cls) -> "HPYPConfig":
        return cls(
            max_depth=64,
            max_scan=4096,
            dev_max_tokens=250_000,
            coord_sweeps=4,
            golden_iters=18,
            delta_min=0.01,
            delta_max=0.99,
            theta_max=200.0,
            delta_init=0.75,
            theta_init=1.0,
            seed=20261201,
        )


# ---------------------------------------------------------------------------
# 1. Exact Depth 0..4 Packed-uint64 Continuation Count Tables (Pure Numba)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _build_depth0_cont_counts_numba(
    seq: np.ndarray, vocab_size: np.int32
) -> tuple[np.ndarray, np.int64, np.int32]:
    """Exact unigram continuation counts c_0(w) = |{v : (v, w) occurs}|, total c_0, types T_0."""
    bos = np.uint16(vocab_size)
    num_buckets = np.int32(vocab_size + 1)
    n_seq = len(seq)

    m = np.int32(0)
    for i in range(1, n_seq):
        if seq[i] != bos:
            m += 1
    c0 = np.zeros(vocab_size, dtype=np.int32)
    if m == 0:
        return c0, np.int64(0), np.int32(0)

    idx = np.empty(m, dtype=np.int32)
    tmp = np.empty(m, dtype=np.int32)
    j = np.int32(0)
    for i in range(1, n_seq):
        if seq[i] != bos:
            idx[j] = np.int32(i)
            j += 1

    # LSD radix sort by (seq[pos], seq[pos - 1])
    _radix_pass_left(idx, tmp, seq, bos, num_buckets)
    _radix_pass(tmp, idx, seq, np.int32(0), num_buckets)

    k = np.int32(0)
    c_tot = np.int64(0)
    t_cnt = np.int32(0)
    while k < m:
        pos0 = idx[k]
        w = seq[pos0]
        prev_u = seq[pos0 - 1]
        distinct_u = np.int32(1)
        k += 1
        while k < m and seq[idx[k]] == w:
            u = seq[idx[k] - 1]
            if u != prev_u:
                distinct_u += 1
                prev_u = u
            k += 1
        c0[w] = distinct_u
        c_tot += np.int64(distinct_u)
        t_cnt += np.int32(1)

    return c0, c_tot, t_cnt


@numba.njit(cache=True)
def _build_depth_d_csr_numba(
    seq: np.ndarray,
    vocab_size: np.int32,
    depth: np.int32,
    use_raw_all: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact sorted packed-uint64 CSR count table for context length `depth` in {1, 2, 3, 4}.

    Returns:
      ctx_keys:    uint64 (num_ctx,) sorted ascending
      ctx_offsets: int32  (num_ctx + 1,) CSR row pointers (T_d = off[ci+1] - off[ci])
      ctx_tot:     int64  (num_ctx,) exact sum_w c_d(w) per context
      tok_ids:     uint16 (num_entries,) sorted ascending within each context
      tok_cnts:    int32  (num_entries,) exact continuation count (or raw for BOS-initial / use_raw_all)
    """
    bos = np.uint16(vocab_size)
    num_buckets = np.int32(vocab_size + 1)
    n_seq = len(seq)
    order = depth + np.int32(1)
    limit = n_seq - order + np.int32(1)

    if limit <= 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
        )

    # Valid n-grams: target seq[i + depth] != BOS, interior context seq[i+1..i+depth-1] != BOS.
    m = np.int32(0)
    for i in range(limit):
        if seq[i + depth] == bos:
            continue
        ok = True
        for d in range(1, depth):
            if seq[i + d] == bos:
                ok = False
                break
        if ok:
            m += 1

    if m == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
        )

    idx = np.empty(m, dtype=np.int32)
    tmp = np.empty(m, dtype=np.int32)
    j = np.int32(0)
    for i in range(limit):
        if seq[i + depth] == bos:
            continue
        ok = True
        for d in range(1, depth):
            if seq[i + d] == bos:
                ok = False
                break
        if ok:
            idx[j] = np.int32(i)
            j += 1

    # LSD radix sort: left-neighbor first (for exact continuation counts), then w, then ctx right-to-left.
    if not use_raw_all:
        _radix_pass_left(idx, tmp, seq, bos, num_buckets)
        idx, tmp = tmp, idx
    for d in range(order - 1, -1, -1):
        _radix_pass(idx, tmp, seq, np.int32(d), num_buckets)
        idx, tmp = tmp, idx

    # Pass 1: count unique contexts and unique (ctx, w) entries.
    num_ctx = np.int32(0)
    num_entries = np.int32(0)
    prev_ctx = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        ctx_k = _pack_ctx_at(seq, pos0, depth)
        w = seq[pos0 + depth]
        if not has_prev or ctx_k != prev_ctx:
            num_ctx += 1
            prev_ctx = ctx_k
            has_prev = True
        num_entries += 1
        k += 1
        while k < m:
            pk = idx[k]
            if seq[pk + depth] != w or _pack_ctx_at(seq, pk, depth) != ctx_k:
                break
            k += 1

    ctx_keys = np.empty(num_ctx, dtype=np.uint64)
    ctx_offsets = np.empty(num_ctx + 1, dtype=np.int32)
    ctx_tot = np.zeros(num_ctx, dtype=np.int64)
    tok_ids = np.empty(num_entries, dtype=np.uint16)
    tok_cnts = np.empty(num_entries, dtype=np.int32)

    # Pass 2: populate exact counts and totals.
    c_idx = np.int32(-1)
    e_idx = np.int32(0)
    prev_ctx = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        ctx_k = _pack_ctx_at(seq, pos0, depth)
        w = seq[pos0 + depth]
        use_raw = use_raw_all or (seq[pos0] == bos)

        if not has_prev or ctx_k != prev_ctx:
            c_idx += 1
            ctx_keys[c_idx] = ctx_k
            ctx_offsets[c_idx] = e_idx
            prev_ctx = ctx_k
            has_prev = True

        if use_raw:
            cnt = np.int32(1)
            k += 1
            while k < m:
                pk = idx[k]
                if seq[pk + depth] != w or _pack_ctx_at(seq, pk, depth) != ctx_k:
                    break
                cnt += 1
                k += 1
        else:
            prev_u = seq[pos0 - 1]
            cnt = np.int32(1)
            k += 1
            while k < m:
                pk = idx[k]
                if seq[pk + depth] != w or _pack_ctx_at(seq, pk, depth) != ctx_k:
                    break
                u = seq[pk - 1]
                if u != prev_u:
                    cnt += 1
                    prev_u = u
                k += 1

        tok_ids[e_idx] = w
        tok_cnts[e_idx] = cnt
        ctx_tot[c_idx] += np.int64(cnt)
        e_idx += 1

    ctx_offsets[num_ctx] = e_idx
    return ctx_keys, ctx_offsets, ctx_tot, tok_ids, tok_cnts


@numba.njit(cache=True)
def _compute_p0_f64(
    c0: np.ndarray,
    c0_tot: np.int64,
    t0: np.int32,
    vocab_size: np.int32,
    delta0: float,
    theta0: float,
) -> np.ndarray:
    """Exact depth-0 Pitman-Yor unigram continuation distribution summing to 1.0 in fp64."""
    p0 = np.empty(vocab_size, dtype=np.float64)
    inv_v = 1.0 / float(vocab_size)
    if c0_tot <= 0:
        for w in range(vocab_size):
            p0[w] = inv_v
        return p0
    denom = float(c0_tot) + theta0
    inv_denom = 1.0 / denom
    gamma0 = (theta0 + delta0 * float(t0)) * inv_denom
    base0 = gamma0 * inv_v
    for w in range(vocab_size):
        cw = c0[w]
        if cw > 0:
            rem = float(cw) - delta0
            if rem < 0.0:
                rem = 0.0
            p0[w] = rem * inv_denom + base0
        else:
            p0[w] = base0
    return p0


# ---------------------------------------------------------------------------
# 2. All-Depth SA Range Walk & Sampled Histogram Helper (Exact Sum-to-1)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _rev_sa_all_depth_ranges(
    hist_rev: np.ndarray,
    hist_len: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    max_depth: np.int32,
    out_lo: np.ndarray,
    out_hi: np.ndarray,
) -> np.int32:
    """Walk reversed history `hist_rev[0..hist_len-1]` (`w_{t-1}, w_{t-2}, ...`) in `rev_sa`.

    Writes exact SA range `[out_lo[d], out_hi[d])` for every matched depth `d = 1..best_l`
    (where `best_l <= min(hist_len, max_depth)`), returning `best_l`.
    """
    max_l = hist_len if hist_len < max_depth else max_depth
    if max_l <= 0 or len(rev_sa) == 0:
        return np.int32(0)

    q0 = hist_rev[0]
    if q0 < 0 or q0 >= vocab_size:
        return np.int32(0)
    lo = first_lo[q0]
    hi = first_hi[q0]
    if hi <= lo:
        return np.int32(0)

    out_lo[1] = lo
    out_hi[1] = hi
    best_l = np.int32(1)
    for d in range(1, max_l):
        qd = hist_rev[d]
        if qd < 0 or qd >= vocab_size:
            break
        nlo = _rev_sa_lower_bound(seq, rev_sa, lo, hi, np.int32(d), qd)
        nhi = _rev_sa_upper_bound(seq, rev_sa, nlo, hi, np.int32(d), qd)
        if nhi <= nlo:
            break
        lo = nlo
        hi = nhi
        best_l = np.int32(d + 1)
        out_lo[best_l] = lo
        out_hi[best_l] = hi
    return best_l


@numba.njit(cache=True)
def _sa_range_histogram_f64(
    seq: np.ndarray,
    rev_sa: np.ndarray,
    lo: np.int32,
    hi: np.int32,
    vocab_size: np.int32,
    max_scan: np.int32,
    counts_buf: np.ndarray,
    touched_buf: np.ndarray,
) -> tuple[np.int32, float, float, bool]:
    """Deterministic histogram of non-BOS next tokens in `rev_sa[lo:hi)`.

    Populates `counts_buf[touched_buf[0..n_uniq-1]]` (caller MUST zero those entries after use).
    Returns `(n_uniq, c_d, scale, was_sampled)` where:
      - If `span <= max_scan`: exact counts (`scale = 1.0`, `c_d = float(valid)`).
      - If `span > max_scan`: deterministic stride sample of `max_scan` positions,
        `scale = float(span) / float(max_scan)`, `c_d = float(span)` when all `max_scan`
        samples are valid non-BOS (and `float(valid) * scale` when any precede BOS so
        `sum_u (counts[u] * scale) == c_d` holds identically -> exact `sum(p_d) == 1.0`!).
      - `T_d = float(n_uniq)` (exact when `span <= max_scan`, lower-biased estimate when sampled).
    """
    m = np.int32(len(seq))
    bos = np.uint16(vocab_size)
    span = hi - lo
    if span <= 0:
        return np.int32(0), 0.0, 1.0, False

    n_uniq = np.int32(0)
    valid = np.int32(0)

    if span <= max_scan:
        for k in range(lo, hi):
            r = rev_sa[k]
            if r > 0:
                nxt = seq[m - r]
                if nxt != bos:
                    tok = np.int32(nxt)
                    if counts_buf[tok] == 0:
                        touched_buf[n_uniq] = tok
                        n_uniq += np.int32(1)
                    counts_buf[tok] += np.int32(1)
                    valid += np.int32(1)
        return n_uniq, float(valid), 1.0, False

    span_i64 = np.int64(span)
    ms_i64 = np.int64(max_scan)
    for j in range(max_scan):
        k = lo + np.int32((np.int64(j) * span_i64) // ms_i64)
        r = rev_sa[k]
        if r > 0:
            nxt = seq[m - r]
            if nxt != bos:
                tok = np.int32(nxt)
                if counts_buf[tok] == 0:
                    touched_buf[n_uniq] = tok
                    n_uniq += np.int32(1)
                counts_buf[tok] += np.int32(1)
                valid += np.int32(1)

    if valid <= 0:
        return np.int32(0), 0.0, 1.0, True

    scale = float(span) / float(max_scan)
    c_d = float(span) if valid == max_scan else float(valid) * scale
    return n_uniq, c_d, scale, True


@numba.njit(cache=True)
def _bsearch_u16_slice(arr: np.ndarray, lo: np.int32, hi: np.int32, key: np.uint16) -> np.int32:
    l = lo
    r = hi
    while l < r:
        mid = (l + r) >> 1
        v = arr[mid]
        if v < key:
            l = mid + 1
        elif v > key:
            r = mid
        else:
            return mid
    return np.int32(-1)


# ---------------------------------------------------------------------------
# 3. Single Shared Row-Independent CPU fp64 HPYP-∞ Prediction Kernel (0.0 ULP)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _hpyp_predict_row_f64(
    hist_rev: np.ndarray,
    hist_len: np.int32,
    vocab_size: np.int32,
    max_depth: np.int32,
    max_scan: np.int32,
    p0_f64: np.ndarray,
    deltas: np.ndarray,
    thetas: np.ndarray,
    k1: np.ndarray, off1: np.ndarray, tot1: np.ndarray, t1: np.ndarray, cnt1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, tot2: np.ndarray, t2: np.ndarray, cnt2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, tot3: np.ndarray, t3: np.ndarray, cnt3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, tot4: np.ndarray, t4: np.ndarray, cnt4: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    # Caller-provided scratch buffers (thread-local, zero heap allocation inside row loop)
    sa_lo: np.ndarray,
    sa_hi: np.ndarray,
    sa_c_d: np.ndarray,
    sa_t_d: np.ndarray,
    sa_scale: np.ndarray,
    gammas: np.ndarray,
    weights: np.ndarray,
    counts_buf: np.ndarray,
    touched_buf: np.ndarray,
    out_row_f64: np.ndarray,
) -> tuple[np.int32, np.int32]:
    """Exact row-independent CPU fp64 HPYP-∞ prediction summing to 1.0 (`|sum - 1| < 1e-12`).

    Returns `(effective_max_depth, n_sampled_depths)`.
    """
    bos_u64 = np.uint64(vocab_size)
    # 1. Exact CSR lookups for depths 1..4 (matching BOS-initial convention of kn5.py).
    i1 = np.int32(-1)
    i2 = np.int32(-1)
    i3 = np.int32(-1)
    i4 = np.int32(-1)

    if max_depth >= 1:
        h0 = np.uint64(hist_rev[0]) if hist_len >= 1 else bos_u64
        i1 = _bsearch_u64(k1, h0)
    if max_depth >= 2 and hist_len >= 1:
        h1 = np.uint64(hist_rev[1]) if hist_len >= 2 else bos_u64
        key2 = (h1 << np.uint64(16)) | np.uint64(hist_rev[0])
        i2 = _bsearch_u64(k2, key2)
    if max_depth >= 3 and hist_len >= 2:
        h2 = np.uint64(hist_rev[2]) if hist_len >= 3 else bos_u64
        key3 = (
            (h2 << np.uint64(32))
            | (np.uint64(hist_rev[1]) << np.uint64(16))
            | np.uint64(hist_rev[0])
        )
        i3 = _bsearch_u64(k3, key3)
    if max_depth >= 4 and hist_len >= 3:
        h3 = np.uint64(hist_rev[3]) if hist_len >= 4 else bos_u64
        key4 = (
            (h3 << np.uint64(48))
            | (np.uint64(hist_rev[2]) << np.uint64(32))
            | (np.uint64(hist_rev[1]) << np.uint64(16))
            | np.uint64(hist_rev[0])
        )
        i4 = _bsearch_u64(k4, key4)

    # 2. Suffix-array walk for depths 5..L* (only when hist_len >= 5 and max_depth >= 5).
    best_sa_l = np.int32(0)
    if max_depth >= 5 and hist_len >= 5 and len(rev_sa) > 0:
        best_sa_l = _rev_sa_all_depth_ranges(
            hist_rev, hist_len, seq, rev_sa, first_lo, first_hi,
            vocab_size, max_depth, sa_lo, sa_hi,
        )

    eff_max_d = best_sa_l if best_sa_l >= 5 else np.int32(4 if max_depth >= 4 else max_depth)
    for d in range(eff_max_d + 1):
        gammas[d] = 1.0

    # 3. Compute backoff weights gamma_d for depths 1..4.
    if i1 >= 0:
        cd = float(tot1[i1])
        td = float(off1[i1 + 1] - off1[i1])
        gammas[1] = (thetas[1] + deltas[1] * td) / (cd + thetas[1])
    if i2 >= 0:
        cd = float(tot2[i2])
        td = float(off2[i2 + 1] - off2[i2])
        gammas[2] = (thetas[2] + deltas[2] * td) / (cd + thetas[2])
    if i3 >= 0:
        cd = float(tot3[i3])
        td = float(off3[i3 + 1] - off3[i3])
        gammas[3] = (thetas[3] + deltas[3] * td) / (cd + thetas[3])
    if i4 >= 0:
        cd = float(tot4[i4])
        td = float(off4[i4 + 1] - off4[i4])
        gammas[4] = (thetas[4] + deltas[4] * td) / (cd + thetas[4])

    # 4. For depths 5..best_sa_l, compute exact/sampled (c_d, T_d) and gamma_d.
    # Note: we scan each depth once here to get exact (c_d, T_d, gamma_d), and if
    # span is small we clear counts_buf immediately. Because typical L* <= 8 and
    # span at d >= 5 is tiny, scanning during pass 2 for the few active depths is O(span)
    # with zero O(L* * max_scan) extra buffer memory.
    n_sampled = np.int32(0)
    eff_sa_d = np.int32(0)
    if best_sa_l >= 5:
        for d in range(5, best_sa_l + 1):
            n_u, cd, sc, was_s = _sa_range_histogram_f64(
                seq, rev_sa, sa_lo[d], sa_hi[d], vocab_size, max_scan, counts_buf, touched_buf
            )
            for u in range(n_u):
                counts_buf[touched_buf[u]] = np.int32(0)
            if was_s:
                n_sampled += np.int32(1)
            sa_c_d[d] = cd
            sa_t_d[d] = float(n_u)
            sa_scale[d] = sc
            if n_u > 0 and cd > 0.0:
                pidx = d if d <= 8 else 9
                gammas[d] = (thetas[pidx] + deltas[pidx] * float(n_u)) / (cd + thetas[pidx])
                eff_sa_d = np.int32(d)
            else:
                gammas[d] = 1.0

    # 5. Compute suffix product weights W_d = prod_{k = d+1}^{eff_max_d} gamma_k.
    w_acc = 1.0
    for d in range(eff_max_d, -1, -1):
        weights[d] = w_acc
        w_acc *= gammas[d]

    # 6. Base O(V) initialization: W_0 * p_0(w).
    w0 = weights[0]
    for v in range(vocab_size):
        out_row_f64[v] = w0 * p0_f64[v]

    # 7. Sparse additions for depths 1..4.
    if i1 >= 0:
        w_d = weights[1]
        del_d = deltas[1]
        inv_den = w_d / (float(tot1[i1]) + thetas[1])
        s = off1[i1]
        e = off1[i1 + 1]
        for ei in range(s, e):
            rem = float(cnt1[ei]) - del_d
            if rem > 0.0:
                out_row_f64[t1[ei]] += rem * inv_den
    if i2 >= 0:
        w_d = weights[2]
        del_d = deltas[2]
        inv_den = w_d / (float(tot2[i2]) + thetas[2])
        s = off2[i2]
        e = off2[i2 + 1]
        for ei in range(s, e):
            rem = float(cnt2[ei]) - del_d
            if rem > 0.0:
                out_row_f64[t2[ei]] += rem * inv_den
    if i3 >= 0:
        w_d = weights[3]
        del_d = deltas[3]
        inv_den = w_d / (float(tot3[i3]) + thetas[3])
        s = off3[i3]
        e = off3[i3 + 1]
        for ei in range(s, e):
            rem = float(cnt3[ei]) - del_d
            if rem > 0.0:
                out_row_f64[t3[ei]] += rem * inv_den
    if i4 >= 0:
        w_d = weights[4]
        del_d = deltas[4]
        inv_den = w_d / (float(tot4[i4]) + thetas[4])
        s = off4[i4]
        e = off4[i4 + 1]
        for ei in range(s, e):
            rem = float(cnt4[ei]) - del_d
            if rem > 0.0:
                out_row_f64[t4[ei]] += rem * inv_den

    # 8. Sparse additions for depths 5..eff_sa_d.
    if eff_sa_d >= 5:
        for d in range(5, eff_sa_d + 1):
            cd = sa_c_d[d]
            if cd <= 0.0:
                continue
            n_u, _, sc, _ = _sa_range_histogram_f64(
                seq, rev_sa, sa_lo[d], sa_hi[d], vocab_size, max_scan, counts_buf, touched_buf
            )
            pidx = d if d <= 8 else 9
            del_d = deltas[pidx]
            inv_den = weights[d] / (cd + thetas[pidx])
            for u in range(n_u):
                tok = touched_buf[u]
                cw = float(counts_buf[tok]) * sc
                counts_buf[tok] = np.int32(0)
                rem = cw - del_d
                if rem > 0.0:
                    out_row_f64[tok] += rem * inv_den

    # Effective matched depth for diagnostics
    max_matched = eff_sa_d
    if max_matched == 0:
        if i4 >= 0:
            max_matched = np.int32(4)
        elif i3 >= 0:
            max_matched = np.int32(3)
        elif i2 >= 0:
            max_matched = np.int32(2)
        elif i1 >= 0:
            max_matched = np.int32(1)
    return max_matched, n_sampled


@numba.njit(nogil=True, cache=True)
def _hpyp_predict_doc_range_numba(
    doc_tokens: np.ndarray,
    start_t: np.int32,
    end_t: np.int32,
    vocab_size: np.int32,
    max_depth: np.int32,
    max_scan: np.int32,
    p0_f64: np.ndarray,
    deltas: np.ndarray,
    thetas: np.ndarray,
    k1: np.ndarray, off1: np.ndarray, tot1: np.ndarray, t1: np.ndarray, cnt1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, tot2: np.ndarray, t2: np.ndarray, cnt2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, tot3: np.ndarray, t3: np.ndarray, cnt3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, tot4: np.ndarray, t4: np.ndarray, cnt4: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    out_probs_f32: np.ndarray,
    out_matched_d: np.ndarray,
    out_sampled_cnt: np.ndarray,
    out_row_sum_err: np.ndarray,
) -> None:
    hist_rev = np.empty(max_depth, dtype=np.int32)
    sa_lo = np.empty(max_depth + 1, dtype=np.int32)
    sa_hi = np.empty(max_depth + 1, dtype=np.int32)
    sa_c_d = np.empty(max_depth + 1, dtype=np.float64)
    sa_t_d = np.empty(max_depth + 1, dtype=np.float64)
    sa_scale = np.empty(max_depth + 1, dtype=np.float64)
    gammas = np.empty(max_depth + 1, dtype=np.float64)
    weights = np.empty(max_depth + 1, dtype=np.float64)
    counts_buf = np.zeros(vocab_size, dtype=np.int32)
    touched_buf = np.empty(max_scan, dtype=np.int32)
    row_f64 = np.empty(vocab_size, dtype=np.float64)

    for t in range(start_t, end_t):
        hl = np.int32(t) if t < max_depth else max_depth
        for j in range(hl):
            hist_rev[j] = doc_tokens[t - 1 - j]
        md, ns = _hpyp_predict_row_f64(
            hist_rev, hl, vocab_size, max_depth, max_scan, p0_f64, deltas, thetas,
            k1, off1, tot1, t1, cnt1,
            k2, off2, tot2, t2, cnt2,
            k3, off3, tot3, t3, cnt3,
            k4, off4, tot4, t4, cnt4,
            seq, rev_sa, first_lo, first_hi,
            sa_lo, sa_hi, sa_c_d, sa_t_d, sa_scale, gammas, weights,
            counts_buf, touched_buf, row_f64,
        )
        s = 0.0
        for v in range(vocab_size):
            pv = row_f64[v]
            s += pv
            out_probs_f32[t, v] = np.float32(pv)
        out_matched_d[t] = md
        out_sampled_cnt[t] = ns
        out_row_sum_err[t] = abs(s - 1.0)


@numba.njit(nogil=True, cache=True)
def _hpyp_predict_step_range_numba(
    active_idx: np.ndarray,
    start_j: np.int32,
    end_j: np.int32,
    hist_2d: np.ndarray,
    pos_arr: np.ndarray,
    vocab_size: np.int32,
    max_depth: np.int32,
    max_scan: np.int32,
    p0_f64: np.ndarray,
    deltas: np.ndarray,
    thetas: np.ndarray,
    k1: np.ndarray, off1: np.ndarray, tot1: np.ndarray, t1: np.ndarray, cnt1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, tot2: np.ndarray, t2: np.ndarray, cnt2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, tot3: np.ndarray, t3: np.ndarray, cnt3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, tot4: np.ndarray, t4: np.ndarray, cnt4: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    out_probs_f32: np.ndarray,
) -> None:
    W = hist_2d.shape[1]
    hist_rev = np.empty(max_depth, dtype=np.int32)
    sa_lo = np.empty(max_depth + 1, dtype=np.int32)
    sa_hi = np.empty(max_depth + 1, dtype=np.int32)
    sa_c_d = np.empty(max_depth + 1, dtype=np.float64)
    sa_t_d = np.empty(max_depth + 1, dtype=np.float64)
    sa_scale = np.empty(max_depth + 1, dtype=np.float64)
    gammas = np.empty(max_depth + 1, dtype=np.float64)
    weights = np.empty(max_depth + 1, dtype=np.float64)
    counts_buf = np.zeros(vocab_size, dtype=np.int32)
    touched_buf = np.empty(max_scan, dtype=np.int32)
    row_f64 = np.empty(vocab_size, dtype=np.float64)

    for j in range(start_j, end_j):
        slot = active_idx[j]
        p = pos_arr[slot]
        hl = p if p < max_depth else max_depth
        for r in range(hl):
            hist_rev[r] = hist_2d[slot, W - 1 - r]
        _hpyp_predict_row_f64(
            hist_rev, hl, vocab_size, max_depth, max_scan, p0_f64, deltas, thetas,
            k1, off1, tot1, t1, cnt1,
            k2, off2, tot2, t2, cnt2,
            k3, off3, tot3, t3, cnt3,
            k4, off4, tot4, t4, cnt4,
            seq, rev_sa, first_lo, first_hi,
            sa_lo, sa_hi, sa_c_d, sa_t_d, sa_scale, gammas, weights,
            counts_buf, touched_buf, row_f64,
        )
        for v in range(vocab_size):
            out_probs_f32[j, v] = np.float32(row_f64[v])


@numba.njit(cache=True)
def _hpyp_step_observe_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    hist_2d: np.ndarray,
    pos_arr: np.ndarray,
) -> None:
    W = hist_2d.shape[1]
    for j in range(len(active_idx)):
        slot = active_idx[j]
        for k in range(W - 1):
            hist_2d[slot, k] = hist_2d[slot, k + 1]
        hist_2d[slot, W - 1] = tokens[j]
        pos_arr[slot] += np.int32(1)


# ---------------------------------------------------------------------------
# 4. Pre-Extracted Dev Sufficient Statistics & Fast Golden-Section Search
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=True)
def _hpyp_extract_dev_stats_doc_numba(
    doc_tokens: np.ndarray,
    vocab_size: np.int32,
    max_depth: np.int32,
    max_scan: np.int32,
    c0: np.ndarray,
    k1: np.ndarray, off1: np.ndarray, tot1: np.ndarray, t1: np.ndarray, cnt1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, tot2: np.ndarray, t2: np.ndarray, cnt2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, tot3: np.ndarray, t3: np.ndarray, cnt3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, tot4: np.ndarray, t4: np.ndarray, cnt4: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract compact per-token `(c0_tgt, depth_pidx, c_tot, t_cnt, c_tgt)` on a dev doc."""
    n = len(doc_tokens)
    bos_u64 = np.uint64(vocab_size)
    c0_tgt = np.empty(n, dtype=np.int32)
    row_off = np.zeros(n + 1, dtype=np.int32)

    # Worst-case capacity: n * max_depth, shrink at return
    cap = max(n * 8, 64)
    pidx_arr = np.empty(cap, dtype=np.int8)
    ctot_arr = np.empty(cap, dtype=np.float64)
    tcnt_arr = np.empty(cap, dtype=np.float64)
    ctgt_arr = np.empty(cap, dtype=np.float64)

    hist_rev = np.empty(max_depth, dtype=np.int32)
    sa_lo = np.empty(max_depth + 1, dtype=np.int32)
    sa_hi = np.empty(max_depth + 1, dtype=np.int32)
    counts_buf = np.zeros(vocab_size, dtype=np.int32)
    touched_buf = np.empty(max_scan, dtype=np.int32)

    e = np.int32(0)
    for t in range(n):
        wt = np.int32(doc_tokens[t])
        wt_u16 = np.uint16(wt)
        c0_tgt[t] = c0[wt]

        # Grow buffers if close to capacity
        if e + max_depth + 2 > cap:
            new_cap = cap * 2
            p2 = np.empty(new_cap, dtype=np.int8)
            c2 = np.empty(new_cap, dtype=np.float64)
            t2a = np.empty(new_cap, dtype=np.float64)
            g2 = np.empty(new_cap, dtype=np.float64)
            for q in range(e):
                p2[q] = pidx_arr[q]
                c2[q] = ctot_arr[q]
                t2a[q] = tcnt_arr[q]
                g2[q] = ctgt_arr[q]
            pidx_arr = p2
            ctot_arr = c2
            tcnt_arr = t2a
            ctgt_arr = g2
            cap = new_cap

        hl = np.int32(t) if t < max_depth else max_depth
        for j in range(hl):
            hist_rev[j] = doc_tokens[t - 1 - j]

        # Depths 1..4
        if max_depth >= 1:
            h0 = np.uint64(hist_rev[0]) if hl >= 1 else bos_u64
            ci = _bsearch_u64(k1, h0)
            if ci >= 0:
                s0, s1 = off1[ci], off1[ci + 1]
                fi = _bsearch_u16_slice(t1, s0, s1, wt_u16)
                pidx_arr[e] = np.int8(1)
                ctot_arr[e] = float(tot1[ci])
                tcnt_arr[e] = float(s1 - s0)
                ctgt_arr[e] = float(cnt1[fi]) if fi >= 0 else 0.0
                e += np.int32(1)
        if max_depth >= 2 and hl >= 1:
            h1 = np.uint64(hist_rev[1]) if hl >= 2 else bos_u64
            ci = _bsearch_u64(k2, (h1 << np.uint64(16)) | np.uint64(hist_rev[0]))
            if ci >= 0:
                s0, s1 = off2[ci], off2[ci + 1]
                fi = _bsearch_u16_slice(t2, s0, s1, wt_u16)
                pidx_arr[e] = np.int8(2)
                ctot_arr[e] = float(tot2[ci])
                tcnt_arr[e] = float(s1 - s0)
                ctgt_arr[e] = float(cnt2[fi]) if fi >= 0 else 0.0
                e += np.int32(1)
        if max_depth >= 3 and hl >= 2:
            h2 = np.uint64(hist_rev[2]) if hl >= 3 else bos_u64
            key3 = (
                (h2 << np.uint64(32))
                | (np.uint64(hist_rev[1]) << np.uint64(16))
                | np.uint64(hist_rev[0])
            )
            ci = _bsearch_u64(k3, key3)
            if ci >= 0:
                s0, s1 = off3[ci], off3[ci + 1]
                fi = _bsearch_u16_slice(t3, s0, s1, wt_u16)
                pidx_arr[e] = np.int8(3)
                ctot_arr[e] = float(tot3[ci])
                tcnt_arr[e] = float(s1 - s0)
                ctgt_arr[e] = float(cnt3[fi]) if fi >= 0 else 0.0
                e += np.int32(1)
        if max_depth >= 4 and hl >= 3:
            h3 = np.uint64(hist_rev[3]) if hl >= 4 else bos_u64
            key4 = (
                (h3 << np.uint64(48))
                | (np.uint64(hist_rev[2]) << np.uint64(32))
                | (np.uint64(hist_rev[1]) << np.uint64(16))
                | np.uint64(hist_rev[0])
            )
            ci = _bsearch_u64(k4, key4)
            if ci >= 0:
                s0, s1 = off4[ci], off4[ci + 1]
                fi = _bsearch_u16_slice(t4, s0, s1, wt_u16)
                pidx_arr[e] = np.int8(4)
                ctot_arr[e] = float(tot4[ci])
                tcnt_arr[e] = float(s1 - s0)
                ctgt_arr[e] = float(cnt4[fi]) if fi >= 0 else 0.0
                e += np.int32(1)

        # Depths 5..L* via SA
        if max_depth >= 5 and hl >= 5 and len(rev_sa) > 0:
            best_l = _rev_sa_all_depth_ranges(
                hist_rev, hl, seq, rev_sa, first_lo, first_hi,
                vocab_size, max_depth, sa_lo, sa_hi,
            )
            for d in range(5, best_l + 1):
                n_u, cd, sc, _ = _sa_range_histogram_f64(
                    seq, rev_sa, sa_lo[d], sa_hi[d], vocab_size, max_scan, counts_buf, touched_buf
                )
                c_w = float(counts_buf[wt]) * sc
                for u in range(n_u):
                    counts_buf[touched_buf[u]] = np.int32(0)
                if n_u > 0 and cd > 0.0:
                    pidx_arr[e] = np.int8(d if d <= 8 else 9)
                    ctot_arr[e] = cd
                    tcnt_arr[e] = float(n_u)
                    ctgt_arr[e] = c_w
                    e += np.int32(1)

        row_off[t + 1] = e

    return (
        c0_tgt,
        row_off,
        pidx_arr[:e].copy(),
        ctot_arr[:e].copy(),
        tcnt_arr[:e].copy(),
        ctgt_arr[:e].copy(),
    )


@numba.njit(cache=True)
def _hpyp_eval_dev_nll_numba(
    c0_tgt: np.ndarray,
    row_off: np.ndarray,
    pidx_arr: np.ndarray,
    ctot_arr: np.ndarray,
    tcnt_arr: np.ndarray,
    ctgt_arr: np.ndarray,
    c0_tot: np.int64,
    t0: np.int32,
    vocab_size: np.int32,
    deltas: np.ndarray,
    thetas: np.ndarray,
) -> float:
    """Evaluate exact HPYP-∞ mean token NLL on pre-extracted dev stats in fp64."""
    n = len(c0_tgt)
    if n == 0:
        return 0.0
    inv_v = 1.0 / float(vocab_size)
    d0 = deltas[0]
    th0 = thetas[0]
    has_c0 = c0_tot > 0
    inv_den0 = 1.0 / (float(c0_tot) + th0) if has_c0 else 0.0
    base0 = ((th0 + d0 * float(t0)) * inv_den0) * inv_v if has_c0 else inv_v

    total_nll = 0.0
    for t in range(n):
        cw0 = c0_tgt[t]
        if has_c0:
            if cw0 > 0:
                rem0 = float(cw0) - d0
                if rem0 < 0.0:
                    rem0 = 0.0
                p = rem0 * inv_den0 + base0
            else:
                p = base0
        else:
            p = inv_v

        s = row_off[t]
        e = row_off[t + 1]
        for ei in range(s, e):
            pidx = pidx_arr[ei]
            dd = deltas[pidx]
            th = thetas[pidx]
            cd = ctot_arr[ei]
            td = tcnt_arr[ei]
            cw = ctgt_arr[ei]
            inv_den = 1.0 / (cd + th)
            rem = cw - dd
            if rem < 0.0:
                rem = 0.0
            p = (rem + (th + dd * td) * p) * inv_den

        if p < 1e-30:
            p = 1e-30
        total_nll -= math.log(p)
    return total_nll / float(n)


def _golden_section_1d(
    fn, lo: float, hi: float, n_iters: int = 18
) -> tuple[float, float]:
    """Deterministic 1D golden-section minimization on [lo, hi] (gradient-free)."""
    invphi = (math.sqrt(5.0) - 1.0) * 0.5
    invphi2 = (3.0 - math.sqrt(5.0)) * 0.5
    a = float(lo)
    b = float(hi)
    h = b - a
    if h <= 1e-12:
        return a, float(fn(a))
    c = a + invphi2 * h
    d = a + invphi * h
    fc = float(fn(c))
    fd = float(fn(d))
    for _ in range(int(n_iters)):
        if fc <= fd:
            b = d
            d = c
            fd = fc
            h = invphi * h
            c = a + invphi2 * h
            fc = float(fn(c))
        else:
            a = c
            c = d
            fc = fd
            h = invphi * h
            d = a + invphi * h
            fd = float(fn(d))
    # Also check both original boundary endpoints so pure KN (theta=0) is never missed
    best_x = c if fc <= fd else d
    best_f = fc if fc <= fd else fd
    flo = float(fn(lo))
    if flo < best_f:
        best_x, best_f = float(lo), flo
    fhi = float(fn(hi))
    if fhi < best_f:
        best_x, best_f = float(hi), fhi
    return best_x, best_f


# ---------------------------------------------------------------------------
# 5. HPYPSequenceMemoizerPredictor (`d2_hpyp_inf`, strictly Tier 0)
# ---------------------------------------------------------------------------

class HPYPSequenceMemoizerPredictor:
    """All-Suffix Hierarchical Pitman-Yor Sequence Memoizer (`tier = "tier0"`, `0.0` ULP)."""

    name: str = "d2_hpyp_inf"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: Optional[HPYPConfig] = None,
        *,
        sa_index: Optional[ReversedSuffixArrayIndex] = None,
        name: str = "d2_hpyp_inf",
    ) -> None:
        self.cfg = cfg if cfg is not None else HPYPConfig.full()
        self.name = name
        self._provided_sa: Optional[ReversedSuffixArrayIndex] = sa_index
        self.sa_index: Optional[ReversedSuffixArrayIndex] = sa_index
        self.vocab_size: int = 0
        self.n_tuned_scalars: int = 2 * HPYP_NUM_PARAM_DEPTHS  # 20 <= 20 (and <= 30)
        if self.n_tuned_scalars > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(f"Tier-0 scalar cap exceeded: {self.n_tuned_scalars}")

        self.deltas: np.ndarray = np.full(
            HPYP_NUM_PARAM_DEPTHS, float(self.cfg.delta_init), dtype=np.float64
        )
        self.thetas: np.ndarray = np.full(
            HPYP_NUM_PARAM_DEPTHS, float(self.cfg.theta_init), dtype=np.float64
        )
        self.thetas[0] = 0.5

        # Depth 0..4 exact tables
        self._c0: np.ndarray = np.empty(0, dtype=np.int32)
        self._c0_tot: int = 0
        self._t0: int = 0
        self._p0_f64: np.ndarray = np.empty(0, dtype=np.float64)
        self._tables: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._fitted: bool = False
        self.fit_diagnostics: dict[str, Any] = {}
        self._eval_tokens: int = 0
        self._eval_depth5_hits: int = 0
        self._eval_sampled_depths: int = 0
        self._eval_max_sum_err: float = 0.0

        # Streaming state
        self._hist: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        t_start = time.perf_counter()
        V = int(vocab_size)
        if not (1 <= V <= 65534):
            raise ValueError(f"vocab_size must be in [1, 65534], got {V}")
        self.vocab_size = V

        # Build or reuse ReversedSuffixArrayIndex (holds seq uint16 with BOS sentinels)
        if self._provided_sa is not None and self._provided_sa.vocab_size == V:
            self.sa_index = self._provided_sa
        else:
            self.sa_index = ReversedSuffixArrayIndex(train_docs, V)
        assert self.sa_index is not None
        seq = self.sa_index.seq

        # Depth 0 exact unigram continuation table
        c0, c0_tot, t0 = _build_depth0_cont_counts_numba(seq, np.int32(V))
        self._c0 = c0
        self._c0_tot = int(c0_tot)
        self._t0 = int(t0)

        # Depths 1..4 exact packed-uint64 CSR tables
        max_d = int(self.cfg.max_depth)
        self._tables = []
        empty_tbl = (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
        )
        for d in range(1, HPYP_MAX_TABLE_DEPTH + 1):
            if d <= max_d:
                use_raw_all = (d == max_d)  # only raw if SA depths are disabled
                tbl = _build_depth_d_csr_numba(seq, np.int32(V), np.int32(d), use_raw_all)
                self._tables.append(tbl)
            else:
                self._tables.append(empty_tbl)

        # Initialize hyperparameters cleanly
        self.deltas = np.full(HPYP_NUM_PARAM_DEPTHS, float(self.cfg.delta_init), dtype=np.float64)
        self.thetas = np.full(HPYP_NUM_PARAM_DEPTHS, float(self.cfg.theta_init), dtype=np.float64)
        self.thetas[0] = 0.5

        # Fit (delta_d, theta_d) by gradient-free golden-section coordinate search on dev_docs
        dev_init_nll = float("nan")
        dev_opt_nll = float("nan")
        depth_dev_counts = [0] * HPYP_NUM_PARAM_DEPTHS
        dev_tokens_used = 0

        non_empty_dev = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if non_empty_dev and self.sa_index.length > 0:
            total_dev = sum(len(d) for d in non_empty_dev)
            if total_dev > int(self.cfg.dev_max_tokens) and len(non_empty_dev) > 1:
                avg_len = max(1.0, float(total_dev) / float(len(non_empty_dev)))
                want_docs = max(1, int(round(float(self.cfg.dev_max_tokens) / avg_len)))
                step = max(1, len(non_empty_dev) // want_docs)
                chosen = non_empty_dev[::step][:want_docs]
            else:
                chosen = non_empty_dev

            k1, off1, tot1, t1, cnt1 = self._tables[0]
            k2, off2, tot2, t2, cnt2 = self._tables[1]
            k3, off3, tot3, t3, cnt3 = self._tables[2]
            k4, off4, tot4, t4, cnt4 = self._tables[3]
            sa = self.sa_index

            c0_list: list[np.ndarray] = []
            off_list: list[np.ndarray] = []
            pidx_list: list[np.ndarray] = []
            ctot_list: list[np.ndarray] = []
            tcnt_list: list[np.ndarray] = []
            ctgt_list: list[np.ndarray] = []
            e_cursor = 0
            for d_arr in chosen:
                c0_t, roff, pidx, ctot, tcnt, ctgt = _hpyp_extract_dev_stats_doc_numba(
                    d_arr, np.int32(V), np.int32(max_d), np.int32(self.cfg.max_scan),
                    self._c0,
                    k1, off1, tot1, t1, cnt1,
                    k2, off2, tot2, t2, cnt2,
                    k3, off3, tot3, t3, cnt3,
                    k4, off4, tot4, t4, cnt4,
                    sa.seq, sa.rev_sa, sa.first_lo, sa.first_hi,
                )
                c0_list.append(c0_t)
                off_list.append(roff[1:] + np.int32(e_cursor))
                e_cursor += len(pidx)
                pidx_list.append(pidx)
                ctot_list.append(ctot)
                tcnt_list.append(tcnt)
                ctgt_list.append(ctgt)

            c0_all = np.concatenate(c0_list)
            row_off_all = np.concatenate([np.zeros(1, dtype=np.int32), *off_list])
            pidx_all = np.concatenate(pidx_list) if pidx_list else np.empty(0, dtype=np.int8)
            ctot_all = np.concatenate(ctot_list) if ctot_list else np.empty(0, dtype=np.float64)
            tcnt_all = np.concatenate(tcnt_list) if tcnt_list else np.empty(0, dtype=np.float64)
            ctgt_all = np.concatenate(ctgt_list) if ctgt_list else np.empty(0, dtype=np.float64)
            del c0_list, off_list, pidx_list, ctot_list, tcnt_list, ctgt_list

            dev_tokens_used = int(len(c0_all))
            depth_dev_counts[0] = dev_tokens_used
            if len(pidx_all) > 0:
                bc = np.bincount(pidx_all.astype(np.int32), minlength=HPYP_NUM_PARAM_DEPTHS)
                for p_i in range(1, HPYP_NUM_PARAM_DEPTHS):
                    depth_dev_counts[p_i] = int(bc[p_i])

            deltas = self.deltas.copy()
            thetas = self.thetas.copy()
            dev_init_nll = float(
                _hpyp_eval_dev_nll_numba(
                    c0_all, row_off_all, pidx_all, ctot_all, tcnt_all, ctgt_all,
                    np.int64(self._c0_tot), np.int32(self._t0), np.int32(V), deltas, thetas,
                )
            )
            best_nll = dev_init_nll
            u_hi = math.log1p(float(self.cfg.theta_max))
            d_lo = float(self.cfg.delta_min)
            d_hi = float(self.cfg.delta_max)
            g_iters = int(self.cfg.golden_iters)

            for _sweep in range(int(self.cfg.coord_sweeps)):
                for p_i in range(HPYP_NUM_PARAM_DEPTHS):
                    if depth_dev_counts[p_i] == 0:
                        continue
                    # 1. Golden-section on delta[p_i]
                    old_d = deltas[p_i]

                    def _f_delta(val: float, _idx: int = p_i) -> float:
                        deltas[_idx] = val
                        return float(
                            _hpyp_eval_dev_nll_numba(
                                c0_all, row_off_all, pidx_all, ctot_all, tcnt_all, ctgt_all,
                                np.int64(self._c0_tot), np.int32(self._t0), np.int32(V),
                                deltas, thetas,
                            )
                        )

                    xd, fd = _golden_section_1d(_f_delta, d_lo, d_hi, n_iters=g_iters)
                    if fd < best_nll:
                        deltas[p_i] = xd
                        best_nll = fd
                    else:
                        deltas[p_i] = old_d

                    # 2. Golden-section on u = log1p(theta[p_i])
                    old_th = thetas[p_i]

                    def _f_theta(u_val: float, _idx: int = p_i) -> float:
                        thetas[_idx] = math.expm1(u_val)
                        return float(
                            _hpyp_eval_dev_nll_numba(
                                c0_all, row_off_all, pidx_all, ctot_all, tcnt_all, ctgt_all,
                                np.int64(self._c0_tot), np.int32(self._t0), np.int32(V),
                                deltas, thetas,
                            )
                        )

                    xu, ft = _golden_section_1d(_f_theta, 0.0, u_hi, n_iters=g_iters)
                    if ft < best_nll:
                        thetas[p_i] = math.expm1(xu)
                        best_nll = ft
                    else:
                        thetas[p_i] = old_th

            self.deltas = deltas
            self.thetas = thetas
            dev_opt_nll = float(best_nll)
            del c0_all, row_off_all, pidx_all, ctot_all, tcnt_all, ctgt_all
            gc.collect()

        self._p0_f64 = _compute_p0_f64(
            self._c0, np.int64(self._c0_tot), np.int32(self._t0),
            np.int32(V), float(self.deltas[0]), float(self.thetas[0]),
        )
        self._eval_tokens = 0
        self._eval_depth5_hits = 0
        self._eval_sampled_depths = 0
        self._eval_max_sum_err = 0.0
        self._fitted = True

        table_bytes = int(self._c0.nbytes + self._p0_f64.nbytes)
        table_ctx_counts = []
        table_entry_counts = []
        for k_a, off_a, tot_a, t_a, cnt_a in self._tables:
            table_bytes += int(k_a.nbytes + off_a.nbytes + tot_a.nbytes + t_a.nbytes + cnt_a.nbytes)
            table_ctx_counts.append(int(len(k_a)))
            table_entry_counts.append(int(len(t_a)))

        self.fit_diagnostics = {
            "vocab_size": V,
            "max_depth": int(self.cfg.max_depth),
            "max_scan": int(self.cfg.max_scan),
            "n_tuned_scalars": int(self.n_tuned_scalars),
            "deltas": [float(x) for x in self.deltas.tolist()],
            "thetas": [float(x) for x in self.thetas.tolist()],
            "dev_tokens_used": dev_tokens_used,
            "dev_init_nll": dev_init_nll,
            "dev_opt_nll": dev_opt_nll,
            "depth_dev_counts": depth_dev_counts,
            "table_ctx_counts_d1_to_d4": table_ctx_counts,
            "table_entry_counts_d1_to_d4": table_entry_counts,
            "table_bytes": table_bytes,
            "sa_bytes": int(self.sa_index.nbytes),
            "params_sha256": self.params_sha256(),
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def params_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.deltas, dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(self.thetas, dtype="<f8").tobytes())
        return h.hexdigest()

    def save_params(self, path: str | Path) -> str:
        """Persist frozen HPYP hyperparameters (`deltas`, `thetas`) and return file SHA-256."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "max_depth": int(self.cfg.max_depth),
            "max_scan": int(self.cfg.max_scan),
            "params_sha256": self.params_sha256(),
        }
        with open(tmp_p, "wb") as fh:
            np.savez(
                fh,
                deltas=np.ascontiguousarray(self.deltas, dtype="<f8"),
                thetas=np.ascontiguousarray(self.thetas, dtype="<f8"),
                meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            )
        os.replace(tmp_p, out_p)
        return hashlib.sha256(out_p.read_bytes()).hexdigest()

    def _check_fitted(self) -> None:
        if not self._fitted or self.sa_index is None:
            raise RuntimeError("HPYPSequenceMemoizerPredictor.fit() must be called before predicting")

    def diagnostics(self) -> dict[str, Any]:
        return {
            **self.fit_diagnostics,
            "eval_tokens": int(self._eval_tokens),
            "eval_depth5_hit_rate": (
                float(self._eval_depth5_hits) / float(max(self._eval_tokens, 1))
            ),
            "eval_sampled_depths": int(self._eval_sampled_depths),
            "eval_max_row_sum_err": float(self._eval_max_sum_err),
        }

    def predict_doc_probs_f64(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Exact row-independent CPU `fp64` probabilities + per-row depth/sampling diagnostics."""
        self._check_fitted()
        assert self.sa_index is not None
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(toks)
        V = self.vocab_size
        if n == 0:
            return np.empty((0, V), dtype=np.float64), {
                "matched_depth": np.empty(0, dtype=np.int32),
                "sampled_depths": np.empty(0, dtype=np.int32),
                "max_row_sum_err": 0.0,
            }
        max_d = int(self.cfg.max_depth)
        max_s = int(self.cfg.max_scan)
        k1, off1, tot1, t1, cnt1 = self._tables[0]
        k2, off2, tot2, t2, cnt2 = self._tables[1]
        k3, off3, tot3, t3, cnt3 = self._tables[2]
        k4, off4, tot4, t4, cnt4 = self._tables[3]
        sa = self.sa_index

        out_f64 = np.empty((n, V), dtype=np.float64)
        matched_d = np.empty(n, dtype=np.int32)
        sampled_c = np.empty(n, dtype=np.int32)
        hist_rev = np.empty(max_d, dtype=np.int32)
        sa_lo = np.empty(max_d + 1, dtype=np.int32)
        sa_hi = np.empty(max_d + 1, dtype=np.int32)
        sa_c_d = np.empty(max_d + 1, dtype=np.float64)
        sa_t_d = np.empty(max_d + 1, dtype=np.float64)
        sa_scale = np.empty(max_d + 1, dtype=np.float64)
        gammas = np.empty(max_d + 1, dtype=np.float64)
        weights = np.empty(max_d + 1, dtype=np.float64)
        counts_buf = np.zeros(V, dtype=np.int32)
        touched_buf = np.empty(max_s, dtype=np.int32)

        max_err = 0.0
        for t in range(n):
            hl = min(t, max_d)
            for j in range(hl):
                hist_rev[j] = toks[t - 1 - j]
            md, ns = _hpyp_predict_row_f64(
                hist_rev, np.int32(hl), np.int32(V), np.int32(max_d), np.int32(max_s),
                self._p0_f64, self.deltas, self.thetas,
                k1, off1, tot1, t1, cnt1,
                k2, off2, tot2, t2, cnt2,
                k3, off3, tot3, t3, cnt3,
                k4, off4, tot4, t4, cnt4,
                sa.seq, sa.rev_sa, sa.first_lo, sa.first_hi,
                sa_lo, sa_hi, sa_c_d, sa_t_d, sa_scale, gammas, weights,
                counts_buf, touched_buf, out_f64[t],
            )
            matched_d[t] = md
            sampled_c[t] = ns
            err = abs(float(out_f64[t].sum()) - 1.0)
            if err > max_err:
                max_err = err
        return out_f64, {
            "matched_depth": matched_d,
            "sampled_depths": sampled_c,
            "max_row_sum_err": max_err,
        }

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.sa_index is not None
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(toks)
        V = self.vocab_size
        if n == 0:
            return np.empty((0, V), dtype=np.float32)

        out = np.empty((n, V), dtype=np.float32)
        matched_d = np.empty(n, dtype=np.int32)
        sampled_c = np.empty(n, dtype=np.int32)
        row_err = np.empty(n, dtype=np.float64)

        k1, off1, tot1, t1, cnt1 = self._tables[0]
        k2, off2, tot2, t2, cnt2 = self._tables[1]
        k3, off3, tot3, t3, cnt3 = self._tables[2]
        k4, off4, tot4, t4, cnt4 = self._tables[3]
        sa = self.sa_index

        _dispatch_nogil_chunks(
            n,
            lambda s, e: _hpyp_predict_doc_range_numba(
                toks, np.int32(s), np.int32(e),
                np.int32(V), np.int32(self.cfg.max_depth), np.int32(self.cfg.max_scan),
                self._p0_f64, self.deltas, self.thetas,
                k1, off1, tot1, t1, cnt1,
                k2, off2, tot2, t2, cnt2,
                k3, off3, tot3, t3, cnt3,
                k4, off4, tot4, t4, cnt4,
                sa.seq, sa.rev_sa, sa.first_lo, sa.first_hi,
                out, matched_d, sampled_c, row_err,
            ),
            min_per_worker=16,
        )

        self._eval_tokens += n
        self._eval_depth5_hits += int((matched_d >= 5).sum())
        self._eval_sampled_depths += int(sampled_c.sum())
        err_max = float(row_err.max())
        if err_max > self._eval_max_sum_err:
            self._eval_max_sum_err = err_max
        return out

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        B = int(batch_size)
        self._hist = np.full((B, int(self.cfg.max_depth)), -1, dtype=np.int32)
        self._pos = np.zeros(B, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.sa_index is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        b = len(idx)
        V = self.vocab_size
        if b == 0:
            return np.empty((0, V), dtype=np.float32)

        out = np.empty((b, V), dtype=np.float32)
        k1, off1, tot1, t1, cnt1 = self._tables[0]
        k2, off2, tot2, t2, cnt2 = self._tables[1]
        k3, off3, tot3, t3, cnt3 = self._tables[2]
        k4, off4, tot4, t4, cnt4 = self._tables[3]
        sa = self.sa_index

        _dispatch_nogil_chunks(
            b,
            lambda s, e: _hpyp_predict_step_range_numba(
                idx, np.int32(s), np.int32(e), self._hist, self._pos,
                np.int32(V), np.int32(self.cfg.max_depth), np.int32(self.cfg.max_scan),
                self._p0_f64, self.deltas, self.thetas,
                k1, off1, tot1, t1, cnt1,
                k2, off2, tot2, t2, cnt2,
                k3, off3, tot3, t3, cnt3,
                k4, off4, tot4, t4, cnt4,
                sa.seq, sa.rev_sa, sa.first_lo, sa.first_hi,
                out,
            ),
            min_per_worker=16,
        )
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) > 0:
            _hpyp_step_observe_numba(idx, toks, self._hist, self._pos)


__all__ = [
    "HPYPConfig",
    "HPYPSequenceMemoizerPredictor",
    "HPYP_MAX_TABLE_DEPTH",
    "HPYP_NUM_PARAM_DEPTHS",
]
