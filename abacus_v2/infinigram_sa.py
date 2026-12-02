"""Track 4B (`Infini-Gram SA`): Strictly Tier-0 Pure-Numba Reversed `int32` SA-IS Suffix Array.

Zero gradients, zero backprop, zero SGD, zero external C/wheel dependencies (`tier = "tier0"`):
- `InfiniGramConfig`: `.smoke` / `.full` configuration dataclass.
- `ReversedSuffixArrayIndex`: Builds the exact suffix array `rev_sa (M,) int32` of the reversed
  concatenated training corpus (`bos_id = vocab_size`, `uint16`) via pure-Numba linear-time SA-IS
  (Nong, Zhang & Chan 2009), freeing all SA-IS scratch arrays immediately so resident memory is
  strictly `seq (uint16) + rev_sa (int32)` (~6 B/token = ~0.60 GB at 100.7M tokens <= 1.2 GB cap).
- `InfiniGramSparsePredictor` (`name = "s4_b_sparse_ig"`, `exact_batch_stream_cdf = True`):
  Interpolates `CompositionalSparsePredictor` (`s2_b_sparse`, 17 scalars) with the exact
  unbounded-length (`L = 7..64`) reversed-SA continuation distribution using 2 Powell-tuned
  scalars `(lam_ig, D_ig)` on `dev_docs` (total 19 <= 30 Tier-0 scalars), with an explicit
  `lam_ig = 0.0` no-op guard and exact 0.0 ULP batch == stream parity.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numba
import numpy as np
from scipy.optimize import minimize

from .cache_kn6 import _dispatch_nogil_chunks
from .sparse_skip import GLOBAL_TIER0_SCALAR_CAP, CompositionalSparsePredictor


@dataclass
class InfiniGramConfig:
    min_match_len: int = 7
    max_match_len: int = 64
    max_scan: int = 256
    lam_init: float = 0.5
    d_init: float = 5.0
    powell_maxiter: int = 40
    seed: int = 20261125
    dev_max_tokens: int = 250_000

    @classmethod
    def smoke(cls) -> InfiniGramConfig:
        return cls(
            min_match_len=3,
            max_match_len=16,
            max_scan=64,
            lam_init=0.5,
            d_init=5.0,
            powell_maxiter=25,
            seed=20261125,
            dev_max_tokens=16_384,
        )

    @classmethod
    def full(cls) -> InfiniGramConfig:
        return cls(
            min_match_len=7,
            max_match_len=64,
            max_scan=256,
            lam_init=0.5,
            d_init=5.0,
            powell_maxiter=40,
            seed=20261125,
            dev_max_tokens=250_000,
        )


# ---------------------------------------------------------------------------
# 1. Pure-Numba Linear-Time int32 SA-IS (Nong, Zhang & Chan 2009)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _sais_classify_and_lms(
    s: np.ndarray, alpha_size: np.int32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify S/L types, compute bucket sizes, and extract LMS positions in O(n)."""
    n = len(s)
    t_type = np.empty(n, dtype=np.uint8)
    t_type[n - 1] = np.uint8(1)
    for i in range(n - 2, -1, -1):
        si = s[i]
        si1 = s[i + 1]
        if si < si1:
            t_type[i] = np.uint8(1)
        elif si > si1:
            t_type[i] = np.uint8(0)
        else:
            t_type[i] = t_type[i + 1]

    bkt_sizes = np.zeros(alpha_size, dtype=np.int32)
    n_lms = np.int32(0)
    for i in range(n):
        bkt_sizes[s[i]] += np.int32(1)
        if i > 0 and t_type[i] == np.uint8(1) and t_type[i - 1] == np.uint8(0):
            n_lms += np.int32(1)

    lms_pos = np.empty(n_lms, dtype=np.int32)
    j = np.int32(0)
    for i in range(1, n):
        if t_type[i] == np.uint8(1) and t_type[i - 1] == np.uint8(0):
            lms_pos[j] = np.int32(i)
            j += np.int32(1)

    return t_type, bkt_sizes, lms_pos


@numba.njit(cache=True)
def _sais_induced_sort(
    s: np.ndarray,
    t_type: np.ndarray,
    bkt_sizes: np.ndarray,
    lms_order: np.ndarray,
    sa: np.ndarray,
) -> None:
    """Three-pass O(n) induced sort writing directly into preallocated `sa` (n,) int32."""
    n = len(s)
    alpha = len(bkt_sizes)
    sa[:] = np.int32(-1)

    bkt = np.empty(alpha, dtype=np.int32)

    # Pass 1: place LMS suffixes into bucket ends (right-to-left preserves lms_order!)
    acc = np.int32(0)
    for c in range(alpha):
        acc += bkt_sizes[c]
        bkt[c] = acc - np.int32(1)
    for idx in range(len(lms_order) - 1, -1, -1):
        p = lms_order[idx]
        c = s[p]
        pos = bkt[c]
        sa[pos] = p
        bkt[c] = pos - np.int32(1)

    # Pass 2: induce L-type suffixes scanning left-to-right into bucket heads
    acc = np.int32(0)
    for c in range(alpha):
        bkt[c] = acc
        acc += bkt_sizes[c]
    for i in range(n):
        j = sa[i] - np.int32(1)
        if j >= 0 and t_type[j] == np.uint8(0):
            c = s[j]
            pos = bkt[c]
            sa[pos] = j
            bkt[c] = pos + np.int32(1)

    # Pass 3: induce S-type suffixes scanning right-to-left into bucket ends
    acc = np.int32(0)
    for c in range(alpha):
        acc += bkt_sizes[c]
        bkt[c] = acc - np.int32(1)
    for i in range(n - 1, -1, -1):
        j = sa[i] - np.int32(1)
        if j >= 0 and t_type[j] == np.uint8(1):
            c = s[j]
            pos = bkt[c]
            sa[pos] = j
            bkt[c] = pos - np.int32(1)


@numba.njit(cache=True)
def _sais_name_lms_in_place(
    s: np.ndarray,
    t_type: np.ndarray,
    sa: np.ndarray,
    n_lms: np.int32,
) -> tuple[np.ndarray, np.int32]:
    """Assign lexicographic names to sorted LMS substrings using `sa` in-place (0 extra O(n) RAM)."""
    n = len(s)
    # Compact sorted LMS positions into sa[0..n_lms-1]
    cnt = np.int32(0)
    for i in range(n):
        p = sa[i]
        if p > 0 and t_type[p] == np.uint8(1) and t_type[p - 1] == np.uint8(0):
            sa[cnt] = p
            cnt += np.int32(1)

    # Clear upper region sa[n_lms..n-1] to hold names indexed by (pos >> 1)
    for i in range(n_lms, n):
        sa[i] = np.int32(-1)

    name = np.int32(-1)
    prev = np.int32(-1)
    for i in range(n_lms):
        pos = sa[i]
        diff = False
        if prev < 0:
            diff = True
        else:
            d = np.int32(0)
            while True:
                if s[pos + d] != s[prev + d] or t_type[pos + d] != t_type[prev + d]:
                    diff = True
                    break
                if d > 0:
                    lms_a = (t_type[pos + d] == np.uint8(1)) and (t_type[pos + d - 1] == np.uint8(0))
                    lms_b = (t_type[prev + d] == np.uint8(1)) and (t_type[prev + d - 1] == np.uint8(0))
                    if lms_a or lms_b:
                        if lms_a != lms_b:
                            diff = True
                        break
                d += np.int32(1)
        if diff:
            name += np.int32(1)
            prev = pos
        sa[n_lms + (pos >> np.int32(1))] = name

    # Collect compact reduced string s1 (length n_lms) in exact text order
    s1 = np.empty(n_lms, dtype=np.int32)
    j = np.int32(0)
    for i in range(n_lms, n):
        v = sa[i]
        if v >= 0:
            s1[j] = v
            j += np.int32(1)

    return s1, np.int32(name + 1)


@numba.njit(cache=True)
def _sais_invert_unique_names(s1: np.ndarray) -> np.ndarray:
    n1 = len(s1)
    sa1 = np.empty(n1, dtype=np.int32)
    for i in range(n1):
        sa1[s1[i]] = np.int32(i)
    return sa1


@numba.njit(cache=True)
def _sais_map_lms_order(lms_pos: np.ndarray, sa1: np.ndarray) -> np.ndarray:
    n1 = len(sa1)
    out = np.empty(n1, dtype=np.int32)
    for i in range(n1):
        out[i] = lms_pos[sa1[i]]
    return out


def sais_int32(s: np.ndarray, alpha_size: int) -> np.ndarray:
    """Exact O(n) SA-IS over `s` (n,) int32 with unique sentinel `s[-1] == 0`, `1 <= s[:-1] < alpha_size`."""
    n = len(s)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        return np.zeros(1, dtype=np.int32)
    if n == 2:
        return np.array([1, 0], dtype=np.int32)

    t_type, bkt_sizes, lms_pos = _sais_classify_and_lms(s, np.int32(alpha_size))
    n_lms = len(lms_pos)

    sa = np.empty(n, dtype=np.int32)
    _sais_induced_sort(s, t_type, bkt_sizes, lms_pos, sa)
    s1, alpha1 = _sais_name_lms_in_place(s, t_type, sa, np.int32(n_lms))

    if alpha1 < n_lms:
        # Free top-level `sa` before recursing so peak RAM stays minimal across levels
        del sa
        sa1 = sais_int32(s1, int(alpha1))
        del s1
        lms_sorted = _sais_map_lms_order(lms_pos, sa1)
        del sa1, lms_pos
        sa = np.empty(n, dtype=np.int32)
    else:
        sa1 = _sais_invert_unique_names(s1)
        del s1
        lms_sorted = _sais_map_lms_order(lms_pos, sa1)
        del sa1, lms_pos

    _sais_induced_sort(s, t_type, bkt_sizes, lms_sorted, sa)
    del t_type, bkt_sizes, lms_sorted
    return sa


@numba.njit(cache=True)
def _build_rev_sais_input(seq: np.ndarray) -> np.ndarray:
    """Build shifted reversed sequence `rev_s[r] = seq[M - 1 - r] + 1` with unique sentinel `0`."""
    m = len(seq)
    out = np.empty(m + 1, dtype=np.int32)
    for r in range(m):
        out[r] = np.int32(seq[m - 1 - r]) + np.int32(1)
    out[m] = np.int32(0)
    return out


@numba.njit(cache=True)
def _build_first_char_bounds(
    seq: np.ndarray, rev_sa: np.ndarray, vocab_size: np.int32
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute O(1) first-symbol bucket spans `[first_lo[w], first_hi[w])` over `rev_sa`."""
    nb = vocab_size + np.int32(1)
    first_lo = np.zeros(nb, dtype=np.int32)
    first_hi = np.zeros(nb, dtype=np.int32)
    m = len(rev_sa)
    if m == 0:
        return first_lo, first_hi
    counts = np.zeros(nb, dtype=np.int32)
    for i in range(m):
        counts[seq[m - 1 - rev_sa[i]]] += np.int32(1)
    acc = np.int32(0)
    for c in range(nb):
        first_lo[c] = acc
        acc += counts[c]
        first_hi[c] = acc
    return first_lo, first_hi


# ---------------------------------------------------------------------------
# 2. Exact Reversed-SA Binary-Search & Continuation Query Kernels
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _rev_sa_lower_bound(
    seq: np.ndarray,
    rev_sa: np.ndarray,
    lo: np.int32,
    hi: np.int32,
    depth: np.int32,
    q: np.int32,
) -> np.int32:
    m = np.int32(len(seq))
    l = lo
    r = hi
    while l < r:
        mid = l + ((r - l) >> np.int32(1))
        idx = rev_sa[mid] + depth
        val = np.int32(-1) if idx >= m else np.int32(seq[m - np.int32(1) - idx])
        if val < q:
            l = mid + np.int32(1)
        else:
            r = mid
    return l


@numba.njit(cache=True)
def _rev_sa_upper_bound(
    seq: np.ndarray,
    rev_sa: np.ndarray,
    lo: np.int32,
    hi: np.int32,
    depth: np.int32,
    q: np.int32,
) -> np.int32:
    m = np.int32(len(seq))
    l = lo
    r = hi
    while l < r:
        mid = l + ((r - l) >> np.int32(1))
        idx = rev_sa[mid] + depth
        val = np.int32(-1) if idx >= m else np.int32(seq[m - np.int32(1) - idx])
        if val <= q:
            l = mid + np.int32(1)
        else:
            r = mid
    return l


@numba.njit(cache=True)
def _rev_sa_longest_match_doc(
    doc_tokens: np.ndarray,
    t: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    max_match_len: np.int32,
) -> tuple[np.int32, np.int32, np.int32]:
    """Find longest match `(L*, lo, hi)` of reversed causal history `(w_{t-1}, ..., w_{t-L*})`."""
    max_l = t if t < max_match_len else max_match_len
    if max_l <= 0 or len(rev_sa) == 0:
        return np.int32(0), np.int32(0), np.int32(0)

    q0 = doc_tokens[t - np.int32(1)]
    if q0 < 0 or q0 >= vocab_size:
        return np.int32(0), np.int32(0), np.int32(0)
    lo = first_lo[q0]
    hi = first_hi[q0]
    if hi <= lo:
        return np.int32(0), np.int32(0), np.int32(0)

    best_l = np.int32(1)
    for d in range(1, max_l):
        qd = doc_tokens[t - np.int32(1) - d]
        if qd < 0 or qd >= vocab_size:
            break
        nlo = _rev_sa_lower_bound(seq, rev_sa, lo, hi, np.int32(d), qd)
        nhi = _rev_sa_upper_bound(seq, rev_sa, nlo, hi, np.int32(d), qd)
        if nhi <= nlo:
            break
        lo = nlo
        hi = nhi
        best_l = np.int32(d + 1)
    return best_l, lo, hi


@numba.njit(cache=True)
def _rev_sa_longest_match_hist(
    hist_row: np.ndarray,
    pos: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    max_match_len: np.int32,
) -> tuple[np.int32, np.int32, np.int32]:
    """Streaming counterpart of `_rev_sa_longest_match_doc` over right-aligned `hist_row`."""
    W = np.int32(len(hist_row))
    max_l = pos if pos < max_match_len else max_match_len
    if W < max_l:
        max_l = W
    if max_l <= 0 or len(rev_sa) == 0:
        return np.int32(0), np.int32(0), np.int32(0)

    q0 = hist_row[W - np.int32(1)]
    if q0 < 0 or q0 >= vocab_size:
        return np.int32(0), np.int32(0), np.int32(0)
    lo = first_lo[q0]
    hi = first_hi[q0]
    if hi <= lo:
        return np.int32(0), np.int32(0), np.int32(0)

    best_l = np.int32(1)
    for d in range(1, max_l):
        qd = hist_row[W - np.int32(1) - d]
        if qd < 0 or qd >= vocab_size:
            break
        nlo = _rev_sa_lower_bound(seq, rev_sa, lo, hi, np.int32(d), qd)
        nhi = _rev_sa_upper_bound(seq, rev_sa, nlo, hi, np.int32(d), qd)
        if nhi <= nlo:
            break
        lo = nlo
        hi = nhi
        best_l = np.int32(d + 1)
    return best_l, lo, hi


@numba.njit(cache=True)
def _ig_sample_continuations(
    seq: np.ndarray,
    rev_sa: np.ndarray,
    lo: np.int32,
    hi: np.int32,
    vocab_size: np.int32,
    max_scan: np.int32,
    out_toks: np.ndarray,
) -> tuple[np.int32, float]:
    """Sample valid next tokens in `[lo, hi)` deterministically, returning `(valid_sampled, cnt_eff)`."""
    m = np.int32(len(seq))
    bos = np.uint16(vocab_size)
    span = hi - lo
    valid = np.int32(0)
    if span <= 0:
        return np.int32(0), 0.0

    if span <= max_scan:
        for k in range(lo, hi):
            r = rev_sa[k]
            if r > 0:
                nxt = seq[m - r]
                if nxt != bos:
                    out_toks[valid] = np.int32(nxt)
                    valid += np.int32(1)
        return valid, float(valid)

    span_i64 = np.int64(span)
    ms_i64 = np.int64(max_scan)
    for j in range(max_scan):
        k = lo + np.int32((np.int64(j) * span_i64) // ms_i64)
        r = rev_sa[k]
        if r > 0:
            nxt = seq[m - r]
            if nxt != bos:
                out_toks[valid] = np.int32(nxt)
                valid += np.int32(1)
    cnt_eff = float(span) * (float(valid) / float(max_scan))
    return valid, cnt_eff


@numba.njit(cache=True)
def _ig_combine_single_row(
    p_base_row: np.ndarray,
    best_l: np.int32,
    lo: np.int32,
    hi: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_scan: np.int32,
    lam_ig: float,
    d_ig: float,
    samp_buf: np.ndarray,
    work_f64: np.ndarray,
    out_row: np.ndarray,
) -> np.int32:
    """Apply exact Infini-Gram linear interpolation in fp64 -> fp32; returns effective match len (0 if unused)."""
    V = len(p_base_row)
    if best_l < min_match_len or hi <= lo or lam_ig <= 0.0:
        for v in range(V):
            out_row[v] = p_base_row[v]
        return np.int32(0)

    valid, cnt_eff = _ig_sample_continuations(seq, rev_sa, lo, hi, vocab_size, max_scan, samp_buf)
    if valid <= 0 or cnt_eff <= 0.0:
        for v in range(V):
            out_row[v] = p_base_row[v]
        return np.int32(0)

    len_gate = 1.0 - math.exp(-0.5 * float(best_l - (min_match_len - np.int32(1))))
    cnt_gate = cnt_eff / (cnt_eff + d_ig)
    alpha = lam_ig * len_gate * cnt_gate
    if alpha <= 0.0:
        for v in range(V):
            out_row[v] = p_base_row[v]
        return np.int32(0)
    if alpha > 1.0:
        alpha = 1.0

    one_m_a = 1.0 - alpha
    for v in range(V):
        work_f64[v] = one_m_a * float(p_base_row[v])

    inc = alpha / float(valid)
    for j in range(valid):
        work_f64[samp_buf[j]] += inc

    s = 0.0
    for v in range(V):
        pv = work_f64[v]
        if pv < 1e-30:
            pv = 1e-30
            work_f64[v] = pv
        s += pv
    inv_s = 1.0 / s
    for v in range(V):
        out_row[v] = np.float32(work_f64[v] * inv_s)
    return best_l


@numba.njit(nogil=True, cache=True)
def _ig_combine_doc_range(
    doc_tokens: np.ndarray,
    p_base: np.ndarray,
    start_t: np.int32,
    end_t: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_match_len: np.int32,
    max_scan: np.int32,
    lam_ig: float,
    d_ig: float,
    out_probs: np.ndarray,
    out_mlen: np.ndarray,
) -> None:
    samp_buf = np.empty(max_scan, dtype=np.int32)
    work_f64 = np.empty(vocab_size, dtype=np.float64)
    for t in range(start_t, end_t):
        best_l, lo, hi = _rev_sa_longest_match_doc(
            doc_tokens, np.int32(t), seq, rev_sa, first_lo, first_hi, vocab_size, max_match_len
        )
        out_mlen[t] = _ig_combine_single_row(
            p_base[t], best_l, lo, hi, seq, rev_sa, vocab_size,
            min_match_len, max_scan, lam_ig, d_ig, samp_buf, work_f64, out_probs[t],
        )


@numba.njit(nogil=True, cache=True)
def _ig_combine_step_range(
    active_idx: np.ndarray,
    start_j: np.int32,
    end_j: np.int32,
    hist_2d: np.ndarray,
    pos_arr: np.ndarray,
    p_base: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_match_len: np.int32,
    max_scan: np.int32,
    lam_ig: float,
    d_ig: float,
    out_probs: np.ndarray,
) -> None:
    samp_buf = np.empty(max_scan, dtype=np.int32)
    work_f64 = np.empty(vocab_size, dtype=np.float64)
    for j in range(start_j, end_j):
        slot = active_idx[j]
        best_l, lo, hi = _rev_sa_longest_match_hist(
            hist_2d[slot], pos_arr[slot], seq, rev_sa, first_lo, first_hi, vocab_size, max_match_len
        )
        _ig_combine_single_row(
            p_base[j], best_l, lo, hi, seq, rev_sa, vocab_size,
            min_match_len, max_scan, lam_ig, d_ig, samp_buf, work_f64, out_probs[j],
        )


@numba.njit(cache=True)
def _ig_step_observe_numba(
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


@numba.njit(nogil=True, cache=True)
def _ig_extract_dev_stats_range(
    doc_tokens: np.ndarray,
    start_t: np.int32,
    end_t: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_match_len: np.int32,
    max_scan: np.int32,
    out_mlen: np.ndarray,
    out_cnt_eff: np.ndarray,
    out_p_ig_tgt: np.ndarray,
) -> None:
    """Pre-extract exact per-token `(best_l, cnt_eff, p_ig(w_t))` on dev for fast 2-scalar Powell."""
    samp_buf = np.empty(max_scan, dtype=np.int32)
    for t in range(start_t, end_t):
        best_l, lo, hi = _rev_sa_longest_match_doc(
            doc_tokens, np.int32(t), seq, rev_sa, first_lo, first_hi, vocab_size, max_match_len
        )
        if best_l < min_match_len or hi <= lo:
            out_mlen[t] = np.int16(0)
            out_cnt_eff[t] = 0.0
            out_p_ig_tgt[t] = 0.0
            continue
        valid, cnt_eff = _ig_sample_continuations(seq, rev_sa, lo, hi, vocab_size, max_scan, samp_buf)
        if valid <= 0 or cnt_eff <= 0.0:
            out_mlen[t] = np.int16(0)
            out_cnt_eff[t] = 0.0
            out_p_ig_tgt[t] = 0.0
            continue
        wt = doc_tokens[t]
        hits = np.int32(0)
        for j in range(valid):
            if samp_buf[j] == wt:
                hits += np.int32(1)
        out_mlen[t] = np.int16(best_l)
        out_cnt_eff[t] = cnt_eff
        out_p_ig_tgt[t] = float(hits) / float(valid)


@numba.njit(cache=True)
def _ig_eval_dev_nll_numba(
    p_base_tgt: np.ndarray,
    mlen: np.ndarray,
    cnt_eff: np.ndarray,
    p_ig_tgt: np.ndarray,
    min_match_len: np.int32,
    lam_ig: float,
    d_ig: float,
) -> float:
    n = len(p_base_tgt)
    if n == 0:
        return 0.0
    total = 0.0
    offset_l = float(min_match_len - np.int32(1))
    for t in range(n):
        pb = p_base_tgt[t]
        ml = mlen[t]
        if ml >= min_match_len and lam_ig > 0.0:
            ce = cnt_eff[t]
            alpha = lam_ig * (1.0 - math.exp(-0.5 * (float(ml) - offset_l))) * (ce / (ce + d_ig))
            if alpha > 1.0:
                alpha = 1.0
            p = (1.0 - alpha) * pb + alpha * p_ig_tgt[t]
        else:
            p = pb
        if p < 1e-30:
            p = 1e-30
        total -= math.log(p)
    return total / float(n)


# ---------------------------------------------------------------------------
# 3. ReversedSuffixArrayIndex
# ---------------------------------------------------------------------------
class ReversedSuffixArrayIndex:
    """Compact reversed suffix array index (`seq uint16` + `rev_sa int32`, ~6 B/token)."""

    def __init__(self, fit_docs: Sequence[np.ndarray], vocab_size: int) -> None:
        if not (1 <= vocab_size <= 65534):
            raise ValueError(f"vocab_size must be in [1, 65534], got {vocab_size}")
        self.vocab_size: int = int(vocab_size)
        self.bos_id: int = int(vocab_size)
        bos = np.uint16(self.bos_id)

        total_len = sum(len(d) + 1 for d in fit_docs) + 1
        seq = np.empty(total_len, dtype=np.uint16)
        pos = 0
        for d in fit_docs:
            arr = np.asarray(d, dtype=np.int32)
            seq[pos] = bos
            pos += 1
            if len(arr) > 0:
                if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
                    raise ValueError("Token ID out of [0, vocab_size) in fit_docs")
                seq[pos : pos + len(arr)] = arr.astype(np.uint16)
                pos += len(arr)
        seq[pos] = bos
        self.seq: np.ndarray = seq
        self.length: int = len(seq)

        if self.length > 0:
            rev_s = _build_rev_sais_input(self.seq)
            alpha_size = self.vocab_size + 2  # 0 (sentinel), 1..vocab_size (tokens), vocab_size+1 (BOS)
            sa_full = sais_int32(rev_s, alpha_size)
            del rev_s
            # Drop sentinel suffix at sa_full[0] == self.length and copy so sa_full frees immediately
            if len(sa_full) > 0 and sa_full[0] != self.length:
                raise RuntimeError("SA-IS invariant violated: sentinel suffix not at index 0")
            self.rev_sa: np.ndarray = np.ascontiguousarray(sa_full[1:], dtype=np.int32).copy()
            del sa_full
            gc.collect()
        else:
            self.rev_sa = np.empty(0, dtype=np.int32)

        self.first_lo, self.first_hi = _build_first_char_bounds(
            self.seq, self.rev_sa, np.int32(self.vocab_size)
        )

    @property
    def nbytes(self) -> int:
        return int(
            self.seq.nbytes + self.rev_sa.nbytes + self.first_lo.nbytes + self.first_hi.nbytes
        )

    def query_history(
        self,
        history_tokens: Sequence[int] | np.ndarray,
        *,
        max_match_len: int = 64,
        max_scan: int = 256,
    ) -> tuple[int, int, int, np.ndarray, float]:
        """Exact query for causal history `(..., w_{t-2}, w_{t-1})` -> `(L*, lo, hi, sampled_toks, cnt_eff)`."""
        arr = np.ascontiguousarray(history_tokens, dtype=np.int32)
        t = np.int32(len(arr))
        best_l, lo, hi = _rev_sa_longest_match_doc(
            arr, t, self.seq, self.rev_sa, self.first_lo, self.first_hi,
            np.int32(self.vocab_size), np.int32(max_match_len),
        )
        samp = np.empty(int(max_scan), dtype=np.int32)
        valid, cnt_eff = _ig_sample_continuations(
            self.seq, self.rev_sa, lo, hi, np.int32(self.vocab_size), np.int32(max_scan), samp
        )
        return int(best_l), int(lo), int(hi), samp[: int(valid)].copy(), float(cnt_eff)


# ---------------------------------------------------------------------------
# 4. InfiniGramSparsePredictor (`s4_b_sparse_ig`, strictly Tier 0)
# ---------------------------------------------------------------------------
class InfiniGramSparsePredictor:
    """Strictly Tier-0 `s2_b_sparse + Infini-Gram SA` interpolator (+2 Powell scalars -> 19 <= 30)."""

    name: str = "s4_b_sparse_ig"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: InfiniGramConfig | None = None,
        *,
        base: CompositionalSparsePredictor,
        name: str = "s4_b_sparse_ig",
    ) -> None:
        self.cfg = cfg if cfg is not None else InfiniGramConfig.full()
        self.base = base
        self.name = name
        self.vocab_size: int = int(base.vocab_size)
        self.index: ReversedSuffixArrayIndex | None = None
        self.lam_ig: float = float(self.cfg.lam_init)
        self.d_ig: float = float(self.cfg.d_init)
        self.n_tuned_scalars: int = int(base.n_tuned_scalars) + 2
        self.fell_back_to_base: bool = False
        self._dev_base_nll: float = float("nan")
        self._dev_ig_nll: float = float("nan")
        self._dev_match_rate: float = 0.0
        self._dev_mean_match_len: float = 0.0
        self._eval_tokens: int = 0
        self._eval_matches: int = 0
        self._eval_match_len_sum: int = 0
        self._fitted: bool = False
        # Streaming state
        self._hist: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)

    def fit(
        self,
        fit_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        self.vocab_size = int(vocab_size)
        if not self.base._fitted or self.base.vocab_size != self.vocab_size:
            self.base.fit(fit_docs, dev_docs, self.vocab_size)
        self.n_tuned_scalars = int(self.base.n_tuned_scalars) + 2
        if self.n_tuned_scalars > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(
                f"{self.name}: cumulative Tier-0 scalars {self.n_tuned_scalars} > {GLOBAL_TIER0_SCALAR_CAP}"
            )

        self.index = ReversedSuffixArrayIndex(fit_docs, self.vocab_size)
        self.lam_ig = float(self.cfg.lam_init)
        self.d_ig = float(self.cfg.d_init)
        self.fell_back_to_base = False
        self._eval_tokens = 0
        self._eval_matches = 0
        self._eval_match_len_sum = 0

        non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if non_empty and self.index.length > 0:
            total_dev_toks = sum(len(d) for d in non_empty)
            if total_dev_toks > self.cfg.dev_max_tokens and len(non_empty) > 1:
                avg_len = max(1.0, float(total_dev_toks) / float(len(non_empty)))
                want_docs = max(1, int(round(float(self.cfg.dev_max_tokens) / avg_len)))
                step = max(1, len(non_empty) // want_docs)
                chosen = non_empty[::step][:want_docs]
            else:
                chosen = non_empty

            pb_list: list[np.ndarray] = []
            ml_list: list[np.ndarray] = []
            ce_list: list[np.ndarray] = []
            pig_list: list[np.ndarray] = []
            idx_obj = self.index
            min_l = np.int32(self.cfg.min_match_len)
            max_l = np.int32(self.cfg.max_match_len)
            max_s = np.int32(self.cfg.max_scan)
            v_i32 = np.int32(self.vocab_size)

            for d in chosen:
                n_d = len(d)
                p_doc = self.base.predict_doc_probs(d)
                p_tgt = np.ascontiguousarray(p_doc[np.arange(n_d), d], dtype=np.float64)
                del p_doc
                ml = np.empty(n_d, dtype=np.int16)
                ce = np.empty(n_d, dtype=np.float64)
                pig = np.empty(n_d, dtype=np.float64)
                _dispatch_nogil_chunks(
                    n_d,
                    lambda s, e, _d=d, _ml=ml, _ce=ce, _pig=pig: _ig_extract_dev_stats_range(
                        _d, np.int32(s), np.int32(e),
                        idx_obj.seq, idx_obj.rev_sa, idx_obj.first_lo, idx_obj.first_hi,
                        v_i32, min_l, max_l, max_s, _ml, _ce, _pig,
                    ),
                    min_per_worker=128,
                )
                pb_list.append(p_tgt)
                ml_list.append(ml)
                ce_list.append(ce)
                pig_list.append(pig)

            pb_all = np.concatenate(pb_list)
            ml_all = np.concatenate(ml_list)
            ce_all = np.concatenate(ce_list)
            pig_all = np.concatenate(pig_list)
            del pb_list, ml_list, ce_list, pig_list

            matched_mask = ml_all >= self.cfg.min_match_len
            n_match = int(matched_mask.sum())
            self._dev_match_rate = float(n_match) / float(max(len(ml_all), 1))
            self._dev_mean_match_len = float(ml_all[matched_mask].mean()) if n_match > 0 else 0.0

            base_nll = _ig_eval_dev_nll_numba(pb_all, ml_all, ce_all, pig_all, min_l, 0.0, self.cfg.d_init)
            self._dev_base_nll = float(base_nll)

            if n_match == 0:
                self.lam_ig = 0.0
                self.d_ig = float(self.cfg.d_init)
                self._dev_ig_nll = float(base_nll)
                self.fell_back_to_base = True
            else:
                def _obj(x: np.ndarray) -> float:
                    lv = float(np.clip(x[0], 0.0, 0.98))
                    dv = float(np.clip(x[1], 0.5, 100.0))
                    return _ig_eval_dev_nll_numba(pb_all, ml_all, ce_all, pig_all, min_l, lv, dv)

                # Deterministic multi-point initial probe + Powell (always includes lam=0.0 guard!)
                best_nll = float(base_nll)
                best_lam = 0.0
                best_d = float(self.cfg.d_init)
                for l0 in (0.15, float(self.cfg.lam_init), 0.75):
                    for d0 in (2.0, float(self.cfg.d_init), 20.0):
                        v_nll = _ig_eval_dev_nll_numba(pb_all, ml_all, ce_all, pig_all, min_l, l0, d0)
                        if v_nll < best_nll:
                            best_nll = float(v_nll)
                            best_lam = l0
                            best_d = d0

                x0 = np.array(
                    [
                        max(0.05, best_lam) if best_lam > 0.0 else float(self.cfg.lam_init),
                        best_d,
                    ],
                    dtype=np.float64,
                )
                res = minimize(
                    _obj,
                    x0,
                    method="Powell",
                    bounds=[(0.0, 0.98), (0.5, 100.0)],
                    options={"maxiter": int(self.cfg.powell_maxiter), "maxfev": 160, "ftol": 1e-6},
                )
                opt_lam = float(np.clip(res.x[0], 0.0, 0.98))
                opt_d = float(np.clip(res.x[1], 0.5, 100.0))
                opt_nll = float(_ig_eval_dev_nll_numba(pb_all, ml_all, ce_all, pig_all, min_l, opt_lam, opt_d))
                if opt_nll < best_nll:
                    best_nll = opt_nll
                    best_lam = opt_lam
                    best_d = opt_d

                # Explicit lam_ig = 0.0 non-degradation no-op guard
                if best_nll >= base_nll - 1e-9 or best_lam <= 1e-9:
                    self.lam_ig = 0.0
                    self.d_ig = float(self.cfg.d_init)
                    self._dev_ig_nll = float(base_nll)
                    self.fell_back_to_base = True
                else:
                    self.lam_ig = best_lam
                    self.d_ig = best_d
                    self._dev_ig_nll = float(best_nll)
                    self.fell_back_to_base = False

            del pb_all, ml_all, ce_all, pig_all
            gc.collect()

        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted or self.index is None:
            raise RuntimeError("InfiniGramSparsePredictor.fit() must be called before predicting")

    def diagnostics(self) -> dict[str, Any]:
        sa_bytes = self.index.nbytes if self.index is not None else 0
        if self._eval_tokens > 0:
            mr = float(self._eval_matches) / float(self._eval_tokens)
            mml = float(self._eval_match_len_sum) / float(max(self._eval_matches, 1)) if self._eval_matches > 0 else 0.0
        else:
            mr = self._dev_match_rate
            mml = self._dev_mean_match_len
        return {
            "match_rate": mr,
            "mean_match_len": mml,
            "dev_match_rate": self._dev_match_rate,
            "dev_mean_match_len": self._dev_mean_match_len,
            "lam_ig": self.lam_ig,
            "d_ig": self.d_ig,
            "sa_bytes": sa_bytes,
            "n_tuned_scalars": self.n_tuned_scalars,
            "fell_back_to_base": self.fell_back_to_base,
            "dev_base_nll": self._dev_base_nll,
            "dev_ig_nll": self._dev_ig_nll,
        }

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.index is not None
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(toks)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base = self.base.predict_doc_probs(toks)
        if self.lam_ig <= 0.0 or self.index.length == 0:
            self._eval_tokens += n
            return p_base

        out = np.empty((n, self.vocab_size), dtype=np.float32)
        mlen = np.empty(n, dtype=np.int32)
        idx_obj = self.index
        _dispatch_nogil_chunks(
            n,
            lambda s, e: _ig_combine_doc_range(
                toks, p_base, np.int32(s), np.int32(e),
                idx_obj.seq, idx_obj.rev_sa, idx_obj.first_lo, idx_obj.first_hi,
                np.int32(self.vocab_size), np.int32(self.cfg.min_match_len),
                np.int32(self.cfg.max_match_len), np.int32(self.cfg.max_scan),
                float(self.lam_ig), float(self.d_ig), out, mlen,
            ),
            min_per_worker=16,
        )
        matched = mlen > 0
        self._eval_tokens += n
        self._eval_matches += int(matched.sum())
        self._eval_match_len_sum += int(mlen[matched].sum())
        return out

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        B = int(batch_size)
        self.base.reset_batch(B)
        self._hist = np.full((B, int(self.cfg.max_match_len)), -1, dtype=np.int32)
        self._pos = np.zeros(B, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.index is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        b = len(idx)
        if b == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base = self.base.step_predict_batch(idx)
        if self.lam_ig <= 0.0 or self.index.length == 0:
            return p_base

        out = np.empty((b, self.vocab_size), dtype=np.float32)
        idx_obj = self.index
        _dispatch_nogil_chunks(
            b,
            lambda s, e: _ig_combine_step_range(
                idx, np.int32(s), np.int32(e), self._hist, self._pos, p_base,
                idx_obj.seq, idx_obj.rev_sa, idx_obj.first_lo, idx_obj.first_hi,
                np.int32(self.vocab_size), np.int32(self.cfg.min_match_len),
                np.int32(self.cfg.max_match_len), np.int32(self.cfg.max_scan),
                float(self.lam_ig), float(self.d_ig), out,
            ),
            min_per_worker=16,
        )
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.base.step_observe_batch(idx, toks)
        if len(idx) > 0:
            _ig_step_observe_numba(idx, toks, self._hist, self._pos)
