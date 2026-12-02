"""M1: Exact collision-free 1..6-gram Modified Kneser-Ney (75-bit keys) + Whole-Article Dynamic Cache.

Strict Tier 0 (zero gradients, zero backprop, zero SGD):
- `KN6Predictor`: Exact 1..6-gram Modified Kneser-Ney over BPE token IDs via Numba 16-bit LSD
  radix suffix sorting. Orders 2..5 use exact uint64 context keys; Order 6 (5 context tokens
  x 15 bits = 75 bits > 64 bits) uses exact 2-word (k6_hi: uint16, k6_lo: uint64) lexicographic
  keys — ZERO hash collisions, exact sum(p) == 1.0, strictly positive everywhere.
- `ArticleCachePredictor`: Strictly causal whole-article dynamic unigram cache
  (gammas = 0.95, 0.992, 0.999) + exact `prev_occ` longest-match prefix induction (L = 1..32,
  strictly s <= t - 2 so s + 1 <= t - 1 — zero target leakage), per-document reset with full
  uneven-batch slot isolation, and 6 Powell-tuned scalars fitted strictly on `dev_docs`.
"""

from __future__ import annotations

import gc
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

import numba
import numpy as np
from scipy.optimize import minimize

from .kn5 import (
    _bsearch_u64,
    _build_order1_numba,
    _build_order_n_numba,
    _compute_discounts,
    _radix_pass,
)

# ---------------------------------------------------------------------------
# Shared nogil ThreadPoolExecutor dispatcher (avoids Numba parfor compile hangs)
# ---------------------------------------------------------------------------
_THREAD_POOL: ThreadPoolExecutor | None = None
_THREAD_POOL_WORKERS: int = 0


def _get_worker_count() -> int:
    env_n = os.environ.get("NUMBA_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if env_n:
        try:
            return max(1, int(env_n))
        except ValueError:
            pass
    return max(1, min(16, os.cpu_count() or 1))


def _dispatch_nogil_chunks(
    total: int, fn: Callable[[int, int], None], min_per_worker: int = 16
) -> None:
    """Run a nogil Numba range kernel across disjoint row slices cleanly."""
    global _THREAD_POOL, _THREAD_POOL_WORKERS
    workers = _get_worker_count()
    if workers <= 1 or total < min_per_worker * 2:
        fn(0, total)
        return
    n_chunks = min(workers, total // min_per_worker)
    if n_chunks <= 1:
        fn(0, total)
        return
    if _THREAD_POOL is None or _THREAD_POOL_WORKERS != workers:
        if _THREAD_POOL is not None:
            _THREAD_POOL.shutdown(wait=False)
        _THREAD_POOL = ThreadPoolExecutor(max_workers=workers)
        _THREAD_POOL_WORKERS = workers
    futs = []
    for ci in range(n_chunks):
        s = (ci * total) // n_chunks
        e = ((ci + 1) * total) // n_chunks
        if e > s:
            futs.append(_THREAD_POOL.submit(fn, s, e))
    for f in futs:
        f.result()


# ---------------------------------------------------------------------------
# Order-6 exact 2-word (uint16, uint64) Modified Kneser-Ney builder & lookup
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _pack_ctx5_at(seq: np.ndarray, pos: np.int32) -> tuple[np.uint16, np.uint64]:
    hi = seq[pos]
    lo = (
        (np.uint64(seq[pos + 1]) << np.uint64(48))
        | (np.uint64(seq[pos + 2]) << np.uint64(32))
        | (np.uint64(seq[pos + 3]) << np.uint64(16))
        | np.uint64(seq[pos + 4])
    )
    return hi, lo


@numba.njit(cache=True)
def _bsearch_u16_u64(
    hi_arr: np.ndarray, lo_arr: np.ndarray, hi: np.uint16, lo: np.uint64
) -> np.int32:
    lo_i = np.int32(0)
    hi_i = np.int32(len(hi_arr))
    while lo_i < hi_i:
        mid = (lo_i + hi_i) >> 1
        mh = hi_arr[mid]
        if mh < hi:
            lo_i = mid + 1
        elif mh > hi:
            hi_i = mid
        else:
            ml = lo_arr[mid]
            if ml < lo:
                lo_i = mid + 1
            elif ml > lo:
                hi_i = mid
            else:
                return mid
    return np.int32(-1)


@numba.njit(cache=True)
def _build_order6_numba(
    seq: np.ndarray, vocab_size: np.int32
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float, float],
]:
    """Build exact collision-free Order-6 CSR table with 2-word (uint16, uint64) keys."""
    bos = np.uint16(vocab_size)
    num_buckets = np.int32(vocab_size + 1)
    n_seq = len(seq)
    order = np.int32(6)
    ctx_len = np.int32(5)
    limit = n_seq - order + np.int32(1)

    if limit <= 0:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
            (0.5, 1.0, 1.5),
        )

    # Valid 6-gram starting positions: target != BOS and interior context seq[i+1..i+4] != BOS
    m = np.int32(0)
    for i in range(limit):
        if seq[i + 5] == bos:
            continue
        if seq[i + 1] == bos or seq[i + 2] == bos or seq[i + 3] == bos or seq[i + 4] == bos:
            continue
        m += 1

    if m == 0:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
            (0.5, 1.0, 1.5),
        )

    idx = np.empty(m, dtype=np.int32)
    tmp = np.empty(m, dtype=np.int32)
    j = np.int32(0)
    for i in range(limit):
        if seq[i + 5] == bos:
            continue
        if seq[i + 1] == bos or seq[i + 2] == bos or seq[i + 3] == bos or seq[i + 4] == bos:
            continue
        idx[j] = np.int32(i)
        j += 1

    # 6-pass 16-bit LSD radix sort: lexicographical order by (h1, h2, h3, h4, h5, w)
    for d in range(5, -1, -1):
        _radix_pass(idx, tmp, seq, np.int32(d), num_buckets)
        idx, tmp = tmp, idx

    # Pass 1: count unique contexts and unique (h, w) entries
    num_ctx = np.int32(0)
    num_entries = np.int32(0)
    prev_hi = np.uint16(0)
    prev_lo = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        hi_k, lo_k = _pack_ctx5_at(seq, pos0)
        w = seq[pos0 + ctx_len]
        if not has_prev or hi_k != prev_hi or lo_k != prev_lo:
            num_ctx += 1
            prev_hi = hi_k
            prev_lo = lo_k
            has_prev = True
        num_entries += 1
        k += 1
        while k < m:
            pk = idx[k]
            if seq[pk + ctx_len] != w:
                break
            hi2, lo2 = _pack_ctx5_at(seq, pk)
            if hi2 != hi_k or lo2 != lo_k:
                break
            k += 1

    k6_hi = np.empty(num_ctx, dtype=np.uint16)
    k6_lo = np.empty(num_ctx, dtype=np.uint64)
    ctx_offsets = np.empty(num_ctx + 1, dtype=np.int32)
    ctx_gamma = np.empty(num_ctx, dtype=np.float64)
    tok_ids = np.empty(num_entries, dtype=np.uint16)
    entry_cnts = np.empty(num_entries, dtype=np.int32)

    # Pass 2: populate sorted CSR + exact raw counts + frequency-of-frequencies
    n1 = np.int64(0)
    n2 = np.int64(0)
    n3 = np.int64(0)
    n4 = np.int64(0)
    c_idx = np.int32(-1)
    e_idx = np.int32(0)
    prev_hi = np.uint16(0)
    prev_lo = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        hi_k, lo_k = _pack_ctx5_at(seq, pos0)
        w = seq[pos0 + ctx_len]
        if not has_prev or hi_k != prev_hi or lo_k != prev_lo:
            c_idx += 1
            k6_hi[c_idx] = hi_k
            k6_lo[c_idx] = lo_k
            ctx_offsets[c_idx] = e_idx
            prev_hi = hi_k
            prev_lo = lo_k
            has_prev = True

        cnt = np.int32(1)
        k += 1
        while k < m:
            pk = idx[k]
            if seq[pk + ctx_len] != w:
                break
            hi2, lo2 = _pack_ctx5_at(seq, pk)
            if hi2 != hi_k or lo2 != lo_k:
                break
            cnt += 1
            k += 1

        tok_ids[e_idx] = w
        entry_cnts[e_idx] = cnt
        e_idx += 1
        if cnt == 1:
            n1 += 1
        elif cnt == 2:
            n2 += 1
        elif cnt == 3:
            n3 += 1
        elif cnt == 4:
            n4 += 1

    ctx_offsets[num_ctx] = e_idx
    d1, d2, d3 = _compute_discounts(n1, n2, n3, n4)

    tok_alpha = np.empty(num_entries, dtype=np.float32)
    for ci in range(num_ctx):
        s = ctx_offsets[ci]
        e = ctx_offsets[ci + 1]
        c_sum = np.int64(0)
        disc_sum = 0.0
        for ei in range(s, e):
            cnt = entry_cnts[ei]
            c_sum += cnt
            if cnt == 1:
                disc_sum += d1
            elif cnt == 2:
                disc_sum += d2
            else:
                disc_sum += d3
        inv_c = 1.0 / float(c_sum)
        ctx_gamma[ci] = disc_sum * inv_c
        for ei in range(s, e):
            cnt = entry_cnts[ei]
            if cnt == 1:
                tok_alpha[ei] = np.float32((1.0 - d1) * inv_c)
            elif cnt == 2:
                tok_alpha[ei] = np.float32((2.0 - d2) * inv_c)
            else:
                tok_alpha[ei] = np.float32((float(cnt) - d3) * inv_c)

    return k6_hi, k6_lo, ctx_offsets, ctx_gamma, tok_ids, tok_alpha, (d1, d2, d3)


@numba.njit(nogil=True, cache=True)
def _kn6_predict_range_numba(
    histories: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    vocab_size: np.int32,
    p1: np.ndarray,
    k2: np.ndarray,
    off2: np.ndarray,
    g2_arr: np.ndarray,
    t2: np.ndarray,
    a2: np.ndarray,
    k3: np.ndarray,
    off3: np.ndarray,
    g3_arr: np.ndarray,
    t3: np.ndarray,
    a3: np.ndarray,
    k4: np.ndarray,
    off4: np.ndarray,
    g4_arr: np.ndarray,
    t4: np.ndarray,
    a4: np.ndarray,
    k5: np.ndarray,
    off5: np.ndarray,
    g5_arr: np.ndarray,
    t5: np.ndarray,
    a5: np.ndarray,
    k6_hi: np.ndarray,
    k6_lo: np.ndarray,
    off6: np.ndarray,
    g6_arr: np.ndarray,
    t6: np.ndarray,
    a6: np.ndarray,
    out_probs: np.ndarray,
    out_order: np.ndarray,
) -> None:
    bos_u64 = np.uint64(vocab_size)
    bos_u16 = np.uint16(vocab_size)
    buf = np.empty(vocab_size, dtype=np.float64)

    for b in range(start_b, end_b):
        r0 = histories[b, 0]
        r1 = histories[b, 1]
        r2 = histories[b, 2]
        r3 = histories[b, 3]
        r4 = histories[b, 4]

        h1 = np.uint16(r0) if r0 >= 0 else bos_u16
        h2 = np.uint64(r1) if r1 >= 0 else bos_u64
        h3 = np.uint64(r2) if r2 >= 0 else bos_u64
        h4 = np.uint64(r3) if r3 >= 0 else bos_u64
        h5 = np.uint64(r4) if r4 >= 0 else bos_u64

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2)
        i3 = _bsearch_u64(k3, key3)
        i4 = _bsearch_u64(k4, key4)
        i5 = _bsearch_u64(k5, key5)
        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5)

        if i6 >= 0:
            out_order[b] = np.int8(5)
        elif i5 >= 0:
            out_order[b] = np.int8(4)
        elif i4 >= 0:
            out_order[b] = np.int8(3)
        elif i3 >= 0:
            out_order[b] = np.int8(2)
        elif i2 >= 0:
            out_order[b] = np.int8(1)
        else:
            out_order[b] = np.int8(0)

        g2 = g2_arr[i2] if i2 >= 0 else 1.0
        g3 = g3_arr[i3] if i3 >= 0 else 1.0
        g4 = g4_arr[i4] if i4 >= 0 else 1.0
        g5 = g5_arr[i5] if i5 >= 0 else 1.0
        g6 = g6_arr[i6] if i6 >= 0 else 1.0

        w5 = g6
        w4 = w5 * g5
        w3 = w4 * g4
        w2 = w3 * g3
        w1 = w2 * g2

        for v in range(vocab_size):
            buf[v] = w1 * p1[v]

        if i2 >= 0:
            s = off2[i2]
            e = off2[i2 + 1]
            for ei in range(s, e):
                buf[t2[ei]] += w2 * float(a2[ei])
        if i3 >= 0:
            s = off3[i3]
            e = off3[i3 + 1]
            for ei in range(s, e):
                buf[t3[ei]] += w3 * float(a3[ei])
        if i4 >= 0:
            s = off4[i4]
            e = off4[i4 + 1]
            for ei in range(s, e):
                buf[t4[ei]] += w4 * float(a4[ei])
        if i5 >= 0:
            s = off5[i5]
            e = off5[i5 + 1]
            for ei in range(s, e):
                buf[t5[ei]] += w5 * float(a5[ei])
        if i6 >= 0:
            s = off6[i6]
            e = off6[i6 + 1]
            for ei in range(s, e):
                buf[t6[ei]] += float(a6[ei])

        for v in range(vocab_size):
            out_probs[b, v] = np.float32(buf[v])


@numba.njit(cache=True)
def _bsearch_u16_slice(arr: np.ndarray, lo: np.int32, hi: np.int32, w: np.uint16) -> np.int32:
    while lo < hi:
        mid = (lo + hi) >> 1
        tv = arr[mid]
        if tv < w:
            lo = mid + 1
        elif tv > w:
            hi = mid
        else:
            return mid
    return np.int32(-1)


@numba.njit(cache=True)
def _kn6_predict_doc_targets_numba(
    doc_tokens: np.ndarray,
    vocab_size: np.int32,
    p1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, g2_arr: np.ndarray, t2: np.ndarray, a2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, g3_arr: np.ndarray, t3: np.ndarray, a3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, g4_arr: np.ndarray, t4: np.ndarray, a4: np.ndarray,
    k5: np.ndarray, off5: np.ndarray, g5_arr: np.ndarray, t5: np.ndarray, a5: np.ndarray,
    k6_hi: np.ndarray, k6_lo: np.ndarray, off6: np.ndarray, g6_arr: np.ndarray, t6: np.ndarray, a6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact scalar P_kn6(w_t | w_<t) and kn_order for an entire document without (N, V)."""
    n = len(doc_tokens)
    out_p = np.empty(n, dtype=np.float64)
    out_ord = np.empty(n, dtype=np.int8)
    bos_u64 = np.uint64(vocab_size)
    bos_u16 = np.uint16(vocab_size)

    for t in range(n):
        w = np.uint16(doc_tokens[t])
        h5 = np.uint64(doc_tokens[t - 1]) if t >= 1 else bos_u64
        h4 = np.uint64(doc_tokens[t - 2]) if t >= 2 else bos_u64
        h3 = np.uint64(doc_tokens[t - 3]) if t >= 3 else bos_u64
        h2 = np.uint64(doc_tokens[t - 4]) if t >= 4 else bos_u64
        h1 = np.uint16(doc_tokens[t - 5]) if t >= 5 else bos_u16

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        p = p1[w]
        hit_ord = np.int8(0)

        i2 = _bsearch_u64(k2, key2)
        if i2 >= 0:
            hit_ord = np.int8(1)
            p *= g2_arr[i2]
            m2 = _bsearch_u16_slice(t2, off2[i2], off2[i2 + 1], w)
            if m2 >= 0:
                p += float(a2[m2])

        i3 = _bsearch_u64(k3, key3)
        if i3 >= 0:
            hit_ord = np.int8(2)
            p *= g3_arr[i3]
            m3 = _bsearch_u16_slice(t3, off3[i3], off3[i3 + 1], w)
            if m3 >= 0:
                p += float(a3[m3])

        i4 = _bsearch_u64(k4, key4)
        if i4 >= 0:
            hit_ord = np.int8(3)
            p *= g4_arr[i4]
            m4 = _bsearch_u16_slice(t4, off4[i4], off4[i4 + 1], w)
            if m4 >= 0:
                p += float(a4[m4])

        i5 = _bsearch_u64(k5, key5)
        if i5 >= 0:
            hit_ord = np.int8(4)
            p *= g5_arr[i5]
            m5 = _bsearch_u16_slice(t5, off5[i5], off5[i5 + 1], w)
            if m5 >= 0:
                p += float(a5[m5])

        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5)
        if i6 >= 0:
            hit_ord = np.int8(5)
            p *= g6_arr[i6]
            m6 = _bsearch_u16_slice(t6, off6[i6], off6[i6 + 1], w)
            if m6 >= 0:
                p += float(a6[m6])

        out_p[t] = p
        out_ord[t] = hit_ord
    return out_p, out_ord


class KN6Predictor:
    """Exact collision-free 1..6-gram Modified Kneser-Ney Predictor (Tier 0, 75-bit Order-6 keys)."""

    name: str = "kn6"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(self, name: str = "kn6") -> None:
        self.name = name
        self.vocab_size: int = 0
        self._fitted: bool = False
        self.discounts: dict[int, tuple[float, float, float]] = {}
        self.table_stats: dict[int, dict[str, int]] = {}
        self._hist: np.ndarray = np.empty((0, 5), dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del dev_docs  # Closed-form Chen-Goodman discounts strictly on train_docs.
        if not (1 <= vocab_size < 65535):
            raise ValueError(f"vocab_size must be in [1, 65534], got {vocab_size}")
        self.vocab_size = int(vocab_size)
        bos = np.uint16(vocab_size)

        total_len = sum(len(d) + 1 for d in train_docs) + 1
        seq = np.empty(total_len, dtype=np.uint16)
        pos = 0
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            if len(arr) > 0:
                if int(arr.min()) < 0 or int(arr.max()) >= vocab_size:
                    raise ValueError("Token ID out of [0, vocab_size) in train_docs")
            seq[pos] = bos
            pos += 1
            if len(arr) > 0:
                seq[pos : pos + len(arr)] = arr.astype(np.uint16)
                pos += len(arr)
        seq[pos] = bos

        self._p1 = _build_order1_numba(seq, np.int32(vocab_size))
        self._k2, self._off2, self._g2, self._t2, self._a2, d2 = _build_order_n_numba(
            seq, np.int32(vocab_size), np.int32(2), False
        )
        self._k3, self._off3, self._g3, self._t3, self._a3, d3 = _build_order_n_numba(
            seq, np.int32(vocab_size), np.int32(3), False
        )
        self._k4, self._off4, self._g4, self._t4, self._a4, d4 = _build_order_n_numba(
            seq, np.int32(vocab_size), np.int32(4), False
        )
        # Order 5 is now a lower order (continuation counts), Order 6 is highest (raw counts)
        self._k5, self._off5, self._g5, self._t5, self._a5, d5 = _build_order_n_numba(
            seq, np.int32(vocab_size), np.int32(5), False
        )
        (
            self._k6_hi,
            self._k6_lo,
            self._off6,
            self._g6,
            self._t6,
            self._a6,
            d6,
        ) = _build_order6_numba(seq, np.int32(vocab_size))
        del seq
        gc.collect()

        self.discounts = {2: d2, 3: d3, 4: d4, 5: d5, 6: d6}
        self.table_stats = {
            2: {"contexts": int(len(self._k2)), "entries": int(len(self._t2))},
            3: {"contexts": int(len(self._k3)), "entries": int(len(self._t3))},
            4: {"contexts": int(len(self._k4)), "entries": int(len(self._t4))},
            5: {"contexts": int(len(self._k5)), "entries": int(len(self._t5))},
            6: {"contexts": int(len(self._k6_hi)), "entries": int(len(self._t6))},
        }
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("KN6Predictor.fit() must be called before predicting")

    @staticmethod
    def _normalize_histories(histories: np.ndarray) -> np.ndarray:
        h = np.asarray(histories, dtype=np.int32)
        if h.ndim == 1:
            h = h[None, :]
        if h.ndim != 2:
            raise ValueError(f"Expected 1D or 2D histories, got shape {h.shape}")
        b, k = h.shape
        if k == 5:
            return np.ascontiguousarray(h)
        out = np.full((b, 5), -1, dtype=np.int32)
        if k > 5:
            out[:, :] = h[:, -5:]
        elif k > 0:
            out[:, 5 - k :] = h
        return out

    def predict_batch_probs_and_order_from_histories(
        self, histories: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        h5 = self._normalize_histories(histories)
        b = h5.shape[0]
        out_p = np.empty((b, self.vocab_size), dtype=np.float32)
        out_ord = np.empty(b, dtype=np.int8)
        if b == 0:
            return out_p, out_ord

        def _chunk(s: int, e: int) -> None:
            _kn6_predict_range_numba(
                h5,
                np.int32(s),
                np.int32(e),
                np.int32(self.vocab_size),
                self._p1,
                self._k2, self._off2, self._g2, self._t2, self._a2,
                self._k3, self._off3, self._g3, self._t3, self._a3,
                self._k4, self._off4, self._g4, self._t4, self._a4,
                self._k5, self._off5, self._g5, self._t5, self._a5,
                self._k6_hi, self._k6_lo, self._off6, self._g6, self._t6, self._a6,
                out_p,
                out_ord,
            )

        _dispatch_nogil_chunks(b, _chunk, min_per_worker=16)
        return out_p, out_ord

    def predict_doc_target_probs_and_order(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int8)
        return _kn6_predict_doc_targets_numba(
            toks,
            np.int32(self.vocab_size),
            self._p1,
            self._k2, self._off2, self._g2, self._t2, self._a2,
            self._k3, self._off3, self._g3, self._t3, self._a3,
            self._k4, self._off4, self._g4, self._t4, self._a4,
            self._k5, self._off5, self._g5, self._t5, self._a5,
            self._k6_hi, self._k6_lo, self._off6, self._g6, self._t6, self._a6,
        )

    def predict_doc_target_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Fast scalar P_kn6(w_t | w_<t) in float64 (N,) without (N, V) materialization."""
        p, _ = self.predict_doc_target_probs_and_order(doc_tokens)
        return p

    def predict_doc_probs_and_order(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        toks = np.asarray(doc_tokens, dtype=np.int32)
        t_len = len(toks)
        if t_len == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32), np.empty(0, dtype=np.int8)
        hist = np.full((t_len, 5), -1, dtype=np.int32)
        for lag in range(1, 6):
            if t_len > lag:
                hist[lag:, 5 - lag] = toks[:-lag]
        return self.predict_batch_probs_and_order_from_histories(hist)

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p, _ = self.predict_doc_probs_and_order(doc_tokens)
        return p

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        self._hist = np.full((int(batch_size), 5), -1, dtype=np.int32)

    def step_predict_batch_and_order(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        idx = np.asarray(active_idx, dtype=np.int32)
        return self.predict_batch_probs_and_order_from_histories(self._hist[idx])

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p, _ = self.step_predict_batch_and_order(active_idx)
        return p

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        self._hist[idx, :4] = self._hist[idx, 1:]
        self._hist[idx, 4] = toks


# ---------------------------------------------------------------------------
# Whole-Article Dynamic Unigram Cache + Exact prev_occ Prefix Induction (M1)
# ---------------------------------------------------------------------------
@dataclass
class ArticleCacheConfig:
    gammas: tuple[float, float, float] = (0.95, 0.992, 0.999)
    max_match_len: int = 32
    max_chain: int = 256
    powell_maxiter: int = 120
    powell_maxfev: int = 400
    max_tune_docs: int | None = None

    @classmethod
    def smoke(cls) -> ArticleCacheConfig:
        return cls(
            gammas=(0.95, 0.992, 0.999),
            max_match_len=32,
            max_chain=128,
            powell_maxiter=40,
            powell_maxfev=150,
            max_tune_docs=None,
        )

    @classmethod
    def full(cls) -> ArticleCacheConfig:
        return cls(
            gammas=(0.95, 0.992, 0.999),
            max_match_len=32,
            max_chain=256,
            powell_maxiter=120,
            powell_maxfev=400,
            max_tune_docs=None,
        )


@numba.njit(cache=True)
def _match_weight_scale_info(best_info: float, lam_match: float) -> float:
    """Surprise-weighted prev_occ induction gate (suppresses L=1 stopword noise cleanly)."""
    if lam_match <= 0.0:
        return 0.0
    eff_i = best_info - 5.0
    if eff_i <= 0.0:
        return 0.0
    if eff_i > 60.0:
        eff_i = 60.0
    s = eff_i * 0.1
    return lam_match * s * s


@numba.njit(cache=True)
def _build_decay_lut(gamma: float, length: np.int32) -> np.ndarray:
    lut = np.empty(length, dtype=np.float64)
    if length > 0:
        lut[0] = 1.0
        for i in range(1, length):
            lut[i] = lut[i - 1] * gamma
    return lut


@numba.njit(cache=True)
def _extract_dev_cache_stats_doc(
    doc_tokens: np.ndarray,
    vocab_size: np.int32,
    p1: np.ndarray,
    info_w: np.ndarray,
    phi: np.ndarray,
    p1_phi: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, g2_arr: np.ndarray, t2: np.ndarray, a2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, g3_arr: np.ndarray, t3: np.ndarray, a3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, g4_arr: np.ndarray, t4: np.ndarray, a4: np.ndarray,
    k5: np.ndarray, off5: np.ndarray, g5_arr: np.ndarray, t5: np.ndarray, a5: np.ndarray,
    k6_hi: np.ndarray, k6_lo: np.ndarray, off6: np.ndarray, g6_arr: np.ndarray, t6: np.ndarray, a6: np.ndarray,
    g0: float,
    g1: float,
    g2: float,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
    max_match_len: np.int32,
    max_chain: np.int32,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pre-extract exact zero-(N,V) multiplicative-cache stats & prev_occ match lists on one doc.

    Uses the exact KN-6 sparse decomposition:
      sum_w P_kn6(w|h) * phi[w] * c_k(w)
        = w1 * B_k(t) + sum_{r=2..6} w_r * sum_{e in CSR_r(h)} a_r(e) * phi[t_r(e)] * c_k(t_r(e))
    where B_k(t) updates in O(1) per token, giving exact normalizer Z_u without (N, V) RAM!
    Strictly causal: unigram cache uses only w_0..w_{t-1}, prev_occ walks only s <= t - 2.
    """
    n = len(doc_tokens)
    p_kn = np.empty(n, dtype=np.float64)
    u_num = np.zeros((n, 3), dtype=np.float64)
    u_den = np.zeros((n, 3), dtype=np.float64)
    match_offsets = np.zeros(n + 1, dtype=np.int32)
    match_best_info = np.zeros(n, dtype=np.float64)

    cap = max(np.int32(256), np.int32(n * 4))
    m_info = np.empty(cap, dtype=np.float64)
    m_dist = np.empty(cap, dtype=np.int32)
    m_hit = np.empty(cap, dtype=np.uint8)
    m_cnt = np.int32(0)

    u_val0 = np.zeros(vocab_size, dtype=np.float64)
    u_val1 = np.zeros(vocab_size, dtype=np.float64)
    u_val2 = np.zeros(vocab_size, dtype=np.float64)
    u_time = np.full(vocab_size, -1, dtype=np.int32)
    u_sum0 = 0.0
    u_sum1 = 0.0
    u_sum2 = 0.0
    b_dot0 = 0.0
    b_dot1 = 0.0
    b_dot2 = 0.0

    last_occ = np.full(vocab_size, -1, dtype=np.int32)
    prev_occ = np.full(n, -1, dtype=np.int32)

    bos_u64 = np.uint64(vocab_size)
    bos_u16 = np.uint16(vocab_size)

    for t in range(n):
        wt = doc_tokens[t]
        wt_u16 = np.uint16(wt)
        match_offsets[t] = m_cnt

        # 0. Exact KN-6 lookups for position t
        h5 = np.uint64(doc_tokens[t - 1]) if t >= 1 else bos_u64
        h4 = np.uint64(doc_tokens[t - 2]) if t >= 2 else bos_u64
        h3 = np.uint64(doc_tokens[t - 3]) if t >= 3 else bos_u64
        h2 = np.uint64(doc_tokens[t - 4]) if t >= 4 else bos_u64
        h1 = np.uint16(doc_tokens[t - 5]) if t >= 5 else bos_u16

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2)
        i3 = _bsearch_u64(k3, key3)
        i4 = _bsearch_u64(k4, key4)
        i5 = _bsearch_u64(k5, key5)
        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5)

        g2v = g2_arr[i2] if i2 >= 0 else 1.0
        g3v = g3_arr[i3] if i3 >= 0 else 1.0
        g4v = g4_arr[i4] if i4 >= 0 else 1.0
        g5v = g5_arr[i5] if i5 >= 0 else 1.0
        g6v = g6_arr[i6] if i6 >= 0 else 1.0

        w5 = g6v
        w4 = w5 * g5v
        w3 = w4 * g4v
        w2 = w3 * g3v
        w1 = w2 * g2v

        p = w1 * p1[wt_u16]
        if i2 >= 0:
            m2 = _bsearch_u16_slice(t2, off2[i2], off2[i2 + 1], wt_u16)
            if m2 >= 0:
                p += w2 * float(a2[m2])
        if i3 >= 0:
            m3 = _bsearch_u16_slice(t3, off3[i3], off3[i3 + 1], wt_u16)
            if m3 >= 0:
                p += w3 * float(a3[m3])
        if i4 >= 0:
            m4 = _bsearch_u16_slice(t4, off4[i4], off4[i4 + 1], wt_u16)
            if m4 >= 0:
                p += w4 * float(a4[m4])
        if i5 >= 0:
            m5 = _bsearch_u16_slice(t5, off5[i5], off5[i5 + 1], wt_u16)
            if m5 >= 0:
                p += w5 * float(a5[m5])
        if i6 >= 0:
            m6 = _bsearch_u16_slice(t6, off6[i6], off6[i6 + 1], wt_u16)
            if m6 >= 0:
                p += float(a6[m6])
        p_kn[t] = p

        # 1. Exact strictly causal Dirichlet-multiplicative unigram cache numerator & denominator
        if t > 0:
            inv0 = 1.0 / (u_sum0 + 10.0)
            inv1 = 1.0 / (u_sum1 + 25.0)
            inv2 = 1.0 / (u_sum2 + 50.0)
            lt_wt = u_time[wt]
            if lt_wt >= 0:
                dt_wt = t - 1 - lt_wt
                pt = phi[wt]
                u_num[t, 0] = pt * (u_val0[wt] * g0_lut[dt_wt]) * inv0
                u_num[t, 1] = pt * (u_val1[wt] * g1_lut[dt_wt]) * inv1
                u_num[t, 2] = pt * (u_val2[wt] * g2_lut[dt_wt]) * inv2

            d0 = w1 * b_dot0
            d1 = w1 * b_dot1
            d2 = w1 * b_dot2
            if i2 >= 0:
                for ei in range(off2[i2], off2[i2 + 1]):
                    tk = t2[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        wp = w2 * float(a2[ei]) * phi[tk]
                        d0 += wp * (u_val0[tk] * g0_lut[dt])
                        d1 += wp * (u_val1[tk] * g1_lut[dt])
                        d2 += wp * (u_val2[tk] * g2_lut[dt])
            if i3 >= 0:
                for ei in range(off3[i3], off3[i3 + 1]):
                    tk = t3[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        wp = w3 * float(a3[ei]) * phi[tk]
                        d0 += wp * (u_val0[tk] * g0_lut[dt])
                        d1 += wp * (u_val1[tk] * g1_lut[dt])
                        d2 += wp * (u_val2[tk] * g2_lut[dt])
            if i4 >= 0:
                for ei in range(off4[i4], off4[i4 + 1]):
                    tk = t4[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        wp = w4 * float(a4[ei]) * phi[tk]
                        d0 += wp * (u_val0[tk] * g0_lut[dt])
                        d1 += wp * (u_val1[tk] * g1_lut[dt])
                        d2 += wp * (u_val2[tk] * g2_lut[dt])
            if i5 >= 0:
                for ei in range(off5[i5], off5[i5 + 1]):
                    tk = t5[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        wp = w5 * float(a5[ei]) * phi[tk]
                        d0 += wp * (u_val0[tk] * g0_lut[dt])
                        d1 += wp * (u_val1[tk] * g1_lut[dt])
                        d2 += wp * (u_val2[tk] * g2_lut[dt])
            if i6 >= 0:
                for ei in range(off6[i6], off6[i6 + 1]):
                    tk = t6[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        wp = float(a6[ei]) * phi[tk]
                        d0 += wp * (u_val0[tk] * g0_lut[dt])
                        d1 += wp * (u_val1[tk] * g1_lut[dt])
                        d2 += wp * (u_val2[tk] * g2_lut[dt])

            u_den[t, 0] = d0 * inv0
            u_den[t, 1] = d1 * inv1
            u_den[t, 2] = d2 * inv2

        # 2. Strictly causal surprise-weighted prev_occ prefix induction (s <= t - 2 -> s + 1 <= t - 1)
        if t >= 2:
            s = prev_occ[t - 1]
            steps = np.int32(0)
            best_i = 0.0
            base_i = info_w[doc_tokens[t - 1]]
            while s >= 0 and steps < max_chain:
                L = np.int32(1)
                c_info = base_i
                while L < max_match_len and (s - L) >= 0 and doc_tokens[s - L] == doc_tokens[t - 1 - L]:
                    c_info += info_w[doc_tokens[t - 1 - L]]
                    L += 1
                if c_info > best_i:
                    best_i = c_info
                if m_cnt >= cap:
                    new_cap = cap * 2
                    ni = np.empty(new_cap, dtype=np.float64)
                    nd = np.empty(new_cap, dtype=np.int32)
                    nh = np.empty(new_cap, dtype=np.uint8)
                    ni[:cap] = m_info
                    nd[:cap] = m_dist
                    nh[:cap] = m_hit
                    m_info, m_dist, m_hit = ni, nd, nh
                    cap = new_cap
                m_info[m_cnt] = c_info
                m_dist[m_cnt] = np.int32(t - 1 - s)
                m_hit[m_cnt] = np.uint8(1 if doc_tokens[s + 1] == wt else 0)
                m_cnt += 1
                s = prev_occ[s]
                steps += 1
            match_best_info[t] = best_i

        # 3. Observe w_t STRICTLY AFTER recording predictions for step t
        lt = u_time[wt]
        if lt < 0:
            u_val0[wt] = 1.0
            u_val1[wt] = 1.0
            u_val2[wt] = 1.0
        else:
            dt = t - lt
            u_val0[wt] = u_val0[wt] * g0_lut[dt] + 1.0
            u_val1[wt] = u_val1[wt] * g1_lut[dt] + 1.0
            u_val2[wt] = u_val2[wt] * g2_lut[dt] + 1.0
        u_time[wt] = np.int32(t)
        u_sum0 = g0 * u_sum0 + 1.0
        u_sum1 = g1 * u_sum1 + 1.0
        u_sum2 = g2 * u_sum2 + 1.0
        pp = p1_phi[wt]
        b_dot0 = g0 * b_dot0 + pp
        b_dot1 = g1 * b_dot1 + pp
        b_dot2 = g2 * b_dot2 + pp

        prev_occ[t] = last_occ[wt]
        last_occ[wt] = np.int32(t)

    match_offsets[n] = m_cnt
    return (
        p_kn,
        u_num,
        u_den,
        match_offsets,
        match_best_info,
        m_info[:m_cnt].copy(),
        m_dist[:m_cnt].copy(),
        m_hit[:m_cnt].copy(),
    )


@numba.njit(cache=True)
def _eval_m1_dev_nll_numba(
    p_kn6: np.ndarray,
    u_num: np.ndarray,
    u_den: np.ndarray,
    match_offsets: np.ndarray,
    match_best_info: np.ndarray,
    m_info: np.ndarray,
    m_dist: np.ndarray,
    m_hit: np.ndarray,
    lam_u0: float,
    lam_u1: float,
    lam_u2: float,
    lam_match: float,
    beta_len: float,
    inv_d_cache: float,
) -> float:
    n = len(p_kn6)
    total_nll = 0.0
    for t in range(n):
        z_u = 1.0 + lam_u0 * u_den[t, 0] + lam_u1 * u_den[t, 1] + lam_u2 * u_den[t, 2]
        p_u = (
            p_kn6[t]
            * (1.0 + lam_u0 * u_num[t, 0] + lam_u1 * u_num[t, 1] + lam_u2 * u_num[t, 2])
            / z_u
        )
        wm = _match_weight_scale_info(match_best_info[t], lam_match)

        p_match_t = 0.0
        if wm > 0.0:
            s0 = match_offsets[t]
            s1 = match_offsets[t + 1]
            if s1 > s0:
                max_arg = -1e300
                for k in range(s0, s1):
                    arg = beta_len * (m_info[k] * 0.15) - float(m_dist[k]) * inv_d_cache
                    if arg > max_arg:
                        max_arg = arg
                sum_w = 0.0
                hit_w = 0.0
                for k in range(s0, s1):
                    arg = beta_len * (m_info[k] * 0.15) - float(m_dist[k]) * inv_d_cache
                    ew = math.exp(arg - max_arg)
                    sum_w += ew
                    if m_hit[k] != 0:
                        hit_w += ew
                if sum_w > 0.0:
                    p_match_t = hit_w / sum_w
            else:
                wm = 0.0

        p = (p_u + wm * p_match_t) / (1.0 + wm)
        if p < 1e-30:
            p = 1e-30
        total_nll -= math.log(p)
    return total_nll


@numba.njit(cache=True)
def _apply_cache_step_single(
    t: np.int32,
    doc_toks: np.ndarray,
    prev_occ: np.ndarray,
    seen_toks: np.ndarray,
    n_seen: np.int32,
    u_val0: np.ndarray,
    u_val1: np.ndarray,
    u_val2: np.ndarray,
    u_time: np.ndarray,
    u_sum0: float,
    u_sum1: float,
    u_sum2: float,
    info_w: np.ndarray,
    phi: np.ndarray,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
    lam_u0: float,
    lam_u1: float,
    lam_u2: float,
    lam_match: float,
    beta_len: float,
    inv_d_cache: float,
    max_match_len: np.int32,
    max_chain: np.int32,
    kn_row_in: np.ndarray,
    out_row: np.ndarray,
    work_f64: np.ndarray,
    add_buf: np.ndarray,
    cand_tok: np.ndarray,
    cand_arg: np.ndarray,
) -> np.int16:
    """Apply strictly causal Dirichlet-multiplicative cache + surprise-weighted prev_occ induction."""
    V = len(kn_row_in)

    # 1. Exact prev_occ prefix induction (strictly s <= t - 2 -> s + 1 <= t - 1)
    n_cand = np.int32(0)
    best_l = np.int32(0)
    best_info = 0.0
    max_arg = -1e300
    if t >= 2:
        s = prev_occ[t - 1]
        base_i = info_w[doc_toks[t - 1]]
        while s >= 0 and n_cand < max_chain:
            L = np.int32(1)
            c_info = base_i
            while L < max_match_len and (s - L) >= 0 and doc_toks[s - L] == doc_toks[t - 1 - L]:
                c_info += info_w[doc_toks[t - 1 - L]]
                L += 1
            if L > best_l:
                best_l = L
            if c_info > best_info:
                best_info = c_info
            arg = beta_len * (c_info * 0.15) - float(t - 1 - s) * inv_d_cache
            if arg > max_arg:
                max_arg = arg
            cand_tok[n_cand] = doc_toks[s + 1]
            cand_arg[n_cand] = arg
            n_cand += 1
            s = prev_occ[s]

    wm = _match_weight_scale_info(best_info, lam_match) if n_cand > 0 else 0.0

    # 2. Exact Dirichlet-multiplicative unigram boost over seen tokens (O(n_seen) normalizer!)
    z_u = 1.0
    has_u = t > 0 and n_seen > 0 and (lam_u0 > 0.0 or lam_u1 > 0.0 or lam_u2 > 0.0)
    if has_u:
        k0 = lam_u0 / (u_sum0 + 10.0)
        k1 = lam_u1 / (u_sum1 + 25.0)
        k2 = lam_u2 / (u_sum2 + 50.0)
        for idx in range(n_seen):
            tok = seen_toks[idx]
            dt = t - 1 - u_time[tok]
            am = phi[tok] * (
                k0 * u_val0[tok] * g0_lut[dt]
                + k1 * u_val1[tok] * g1_lut[dt]
                + k2 * u_val2[tok] * g2_lut[dt]
            )
            add_buf[idx] = am
            z_u += float(kn_row_in[tok]) * am

    inv_zm = 1.0 / (1.0 + wm)
    scale_base = inv_zm / z_u
    for v in range(V):
        work_f64[v] = float(kn_row_in[v]) * scale_base

    if has_u:
        for idx in range(n_seen):
            tok = seen_toks[idx]
            work_f64[tok] += float(kn_row_in[tok]) * add_buf[idx] * scale_base

    if wm > 0.0 and n_cand > 0:
        sum_w = 0.0
        for ci in range(n_cand):
            ew = math.exp(cand_arg[ci] - max_arg)
            cand_arg[ci] = ew
            sum_w += ew
        if sum_w > 0.0:
            scale_m = (wm / sum_w) * inv_zm
            for ci in range(n_cand):
                work_f64[cand_tok[ci]] += cand_arg[ci] * scale_m

    for v in range(V):
        out_row[v] = np.float32(work_f64[v])
    return np.int16(best_l)


@numba.njit(cache=True)
def _predict_doc_m1_numba(
    doc_tokens: np.ndarray,
    kn_probs: np.ndarray,
    vocab_size: np.int32,
    info_w: np.ndarray,
    phi: np.ndarray,
    g0: float,
    g1: float,
    g2: float,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
    lam_u0: float,
    lam_u1: float,
    lam_u2: float,
    lam_match: float,
    beta_len: float,
    inv_d_cache: float,
    max_match_len: np.int32,
    max_chain: np.int32,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(doc_tokens)
    out_probs = np.empty((n, vocab_size), dtype=np.float32)
    out_mlen = np.zeros(n, dtype=np.int16)

    u_val0 = np.zeros(vocab_size, dtype=np.float64)
    u_val1 = np.zeros(vocab_size, dtype=np.float64)
    u_val2 = np.zeros(vocab_size, dtype=np.float64)
    u_time = np.full(vocab_size, -1, dtype=np.int32)
    seen_toks = np.empty(vocab_size, dtype=np.int32)
    n_seen = np.int32(0)
    u_sum0 = 0.0
    u_sum1 = 0.0
    u_sum2 = 0.0

    last_occ = np.full(vocab_size, -1, dtype=np.int32)
    prev_occ = np.full(n, -1, dtype=np.int32)

    work_f64 = np.empty(vocab_size, dtype=np.float64)
    add_buf = np.empty(vocab_size, dtype=np.float64)
    cand_tok = np.empty(max_chain, dtype=np.int32)
    cand_arg = np.empty(max_chain, dtype=np.float64)

    for t in range(n):
        out_mlen[t] = _apply_cache_step_single(
            np.int32(t),
            doc_tokens,
            prev_occ,
            seen_toks,
            n_seen,
            u_val0, u_val1, u_val2, u_time,
            u_sum0, u_sum1, u_sum2,
            info_w, phi, g0_lut, g1_lut, g2_lut,
            lam_u0, lam_u1, lam_u2, lam_match, beta_len, inv_d_cache,
            max_match_len, max_chain,
            kn_probs[t],
            out_probs[t],
            work_f64, add_buf, cand_tok, cand_arg,
        )
        # Observe w_t strictly after step t prediction
        wt = doc_tokens[t]
        lt = u_time[wt]
        if lt < 0:
            seen_toks[n_seen] = wt
            n_seen += 1
            u_val0[wt] = 1.0
            u_val1[wt] = 1.0
            u_val2[wt] = 1.0
        else:
            dt = t - lt
            u_val0[wt] = u_val0[wt] * g0_lut[dt] + 1.0
            u_val1[wt] = u_val1[wt] * g1_lut[dt] + 1.0
            u_val2[wt] = u_val2[wt] * g2_lut[dt] + 1.0
        u_time[wt] = np.int32(t)
        u_sum0 = g0 * u_sum0 + 1.0
        u_sum1 = g1 * u_sum1 + 1.0
        u_sum2 = g2 * u_sum2 + 1.0

        prev_occ[t] = last_occ[wt]
        last_occ[wt] = np.int32(t)

    return out_probs, out_mlen


@numba.njit(cache=True)
def _predict_doc_m1_targets_numba(
    doc_tokens: np.ndarray,
    vocab_size: np.int32,
    p1: np.ndarray,
    info_w: np.ndarray,
    phi: np.ndarray,
    p1_phi: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, g2_arr: np.ndarray, t2: np.ndarray, a2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, g3_arr: np.ndarray, t3: np.ndarray, a3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, g4_arr: np.ndarray, t4: np.ndarray, a4: np.ndarray,
    k5: np.ndarray, off5: np.ndarray, g5_arr: np.ndarray, t5: np.ndarray, a5: np.ndarray,
    k6_hi: np.ndarray, k6_lo: np.ndarray, off6: np.ndarray, g6_arr: np.ndarray, t6: np.ndarray, a6: np.ndarray,
    g0: float,
    g1: float,
    g2: float,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
    lam_u0: float,
    lam_u1: float,
    lam_u2: float,
    lam_match: float,
    beta_len: float,
    inv_d_cache: float,
    max_match_len: np.int32,
    max_chain: np.int32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact scalar P_M1(w_t | w_<t), kn_order, and cache_match_len without (N, V)."""
    n = len(doc_tokens)
    out_p = np.empty(n, dtype=np.float64)
    out_ord = np.empty(n, dtype=np.int8)
    out_mlen = np.zeros(n, dtype=np.int16)

    u_val0 = np.zeros(vocab_size, dtype=np.float64)
    u_val1 = np.zeros(vocab_size, dtype=np.float64)
    u_val2 = np.zeros(vocab_size, dtype=np.float64)
    u_time = np.full(vocab_size, -1, dtype=np.int32)
    u_sum0 = 0.0
    u_sum1 = 0.0
    u_sum2 = 0.0
    b_dot0 = 0.0
    b_dot1 = 0.0
    b_dot2 = 0.0

    last_occ = np.full(vocab_size, -1, dtype=np.int32)
    prev_occ = np.full(n, -1, dtype=np.int32)
    cand_hit = np.empty(max_chain, dtype=np.uint8)
    cand_arg = np.empty(max_chain, dtype=np.float64)

    bos_u64 = np.uint64(vocab_size)
    bos_u16 = np.uint16(vocab_size)
    use_u = lam_u0 > 0.0 or lam_u1 > 0.0 or lam_u2 > 0.0

    for t in range(n):
        wt = doc_tokens[t]
        wt_u16 = np.uint16(wt)

        h5 = np.uint64(doc_tokens[t - 1]) if t >= 1 else bos_u64
        h4 = np.uint64(doc_tokens[t - 2]) if t >= 2 else bos_u64
        h3 = np.uint64(doc_tokens[t - 3]) if t >= 3 else bos_u64
        h2 = np.uint64(doc_tokens[t - 4]) if t >= 4 else bos_u64
        h1 = np.uint16(doc_tokens[t - 5]) if t >= 5 else bos_u16

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2)
        i3 = _bsearch_u64(k3, key3)
        i4 = _bsearch_u64(k4, key4)
        i5 = _bsearch_u64(k5, key5)
        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5)

        if i6 >= 0:
            out_ord[t] = np.int8(5)
        elif i5 >= 0:
            out_ord[t] = np.int8(4)
        elif i4 >= 0:
            out_ord[t] = np.int8(3)
        elif i3 >= 0:
            out_ord[t] = np.int8(2)
        elif i2 >= 0:
            out_ord[t] = np.int8(1)
        else:
            out_ord[t] = np.int8(0)

        g2v = g2_arr[i2] if i2 >= 0 else 1.0
        g3v = g3_arr[i3] if i3 >= 0 else 1.0
        g4v = g4_arr[i4] if i4 >= 0 else 1.0
        g5v = g5_arr[i5] if i5 >= 0 else 1.0
        g6v = g6_arr[i6] if i6 >= 0 else 1.0

        w5 = g6v
        w4 = w5 * g5v
        w3 = w4 * g4v
        w2 = w3 * g3v
        w1 = w2 * g2v

        p_kn = w1 * p1[wt_u16]
        if i2 >= 0:
            m2 = _bsearch_u16_slice(t2, off2[i2], off2[i2 + 1], wt_u16)
            if m2 >= 0:
                p_kn += w2 * float(a2[m2])
        if i3 >= 0:
            m3 = _bsearch_u16_slice(t3, off3[i3], off3[i3 + 1], wt_u16)
            if m3 >= 0:
                p_kn += w3 * float(a3[m3])
        if i4 >= 0:
            m4 = _bsearch_u16_slice(t4, off4[i4], off4[i4 + 1], wt_u16)
            if m4 >= 0:
                p_kn += w4 * float(a4[m4])
        if i5 >= 0:
            m5 = _bsearch_u16_slice(t5, off5[i5], off5[i5 + 1], wt_u16)
            if m5 >= 0:
                p_kn += w5 * float(a5[m5])
        if i6 >= 0:
            m6 = _bsearch_u16_slice(t6, off6[i6], off6[i6 + 1], wt_u16)
            if m6 >= 0:
                p_kn += float(a6[m6])

        z_u = 1.0
        wt_mult = 1.0
        if t > 0 and use_u:
            cm0 = lam_u0 / (u_sum0 + 10.0)
            cm1 = lam_u1 / (u_sum1 + 25.0)
            cm2 = lam_u2 / (u_sum2 + 50.0)
            lt_wt = u_time[wt]
            if lt_wt >= 0:
                dt_wt = t - 1 - lt_wt
                wt_mult = 1.0 + phi[wt] * (
                    cm0 * u_val0[wt] * g0_lut[dt_wt]
                    + cm1 * u_val1[wt] * g1_lut[dt_wt]
                    + cm2 * u_val2[wt] * g2_lut[dt_wt]
                )
            z_u += w1 * (cm0 * b_dot0 + cm1 * b_dot1 + cm2 * b_dot2)
            if i2 >= 0:
                for ei in range(off2[i2], off2[i2 + 1]):
                    tk = t2[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        z_u += (
                            w2
                            * float(a2[ei])
                            * phi[tk]
                            * (
                                cm0 * u_val0[tk] * g0_lut[dt]
                                + cm1 * u_val1[tk] * g1_lut[dt]
                                + cm2 * u_val2[tk] * g2_lut[dt]
                            )
                        )
            if i3 >= 0:
                for ei in range(off3[i3], off3[i3 + 1]):
                    tk = t3[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        z_u += (
                            w3
                            * float(a3[ei])
                            * phi[tk]
                            * (
                                cm0 * u_val0[tk] * g0_lut[dt]
                                + cm1 * u_val1[tk] * g1_lut[dt]
                                + cm2 * u_val2[tk] * g2_lut[dt]
                            )
                        )
            if i4 >= 0:
                for ei in range(off4[i4], off4[i4 + 1]):
                    tk = t4[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        z_u += (
                            w4
                            * float(a4[ei])
                            * phi[tk]
                            * (
                                cm0 * u_val0[tk] * g0_lut[dt]
                                + cm1 * u_val1[tk] * g1_lut[dt]
                                + cm2 * u_val2[tk] * g2_lut[dt]
                            )
                        )
            if i5 >= 0:
                for ei in range(off5[i5], off5[i5 + 1]):
                    tk = t5[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        z_u += (
                            w5
                            * float(a5[ei])
                            * phi[tk]
                            * (
                                cm0 * u_val0[tk] * g0_lut[dt]
                                + cm1 * u_val1[tk] * g1_lut[dt]
                                + cm2 * u_val2[tk] * g2_lut[dt]
                            )
                        )
            if i6 >= 0:
                for ei in range(off6[i6], off6[i6 + 1]):
                    tk = t6[ei]
                    lt = u_time[tk]
                    if lt >= 0:
                        dt = t - 1 - lt
                        z_u += (
                            float(a6[ei])
                            * phi[tk]
                            * (
                                cm0 * u_val0[tk] * g0_lut[dt]
                                + cm1 * u_val1[tk] * g1_lut[dt]
                                + cm2 * u_val2[tk] * g2_lut[dt]
                            )
                        )

        p_u = (p_kn * wt_mult) / z_u

        n_cand = np.int32(0)
        best_l = np.int32(0)
        best_info = 0.0
        max_arg = -1e300
        if t >= 2:
            s = prev_occ[t - 1]
            base_i = info_w[doc_tokens[t - 1]]
            while s >= 0 and n_cand < max_chain:
                L = np.int32(1)
                c_info = base_i
                while L < max_match_len and (s - L) >= 0 and doc_tokens[s - L] == doc_tokens[t - 1 - L]:
                    c_info += info_w[doc_tokens[t - 1 - L]]
                    L += 1
                if L > best_l:
                    best_l = L
                if c_info > best_info:
                    best_info = c_info
                arg = beta_len * (c_info * 0.15) - float(t - 1 - s) * inv_d_cache
                if arg > max_arg:
                    max_arg = arg
                cand_hit[n_cand] = np.uint8(1 if doc_tokens[s + 1] == wt else 0)
                cand_arg[n_cand] = arg
                n_cand += 1
                s = prev_occ[s]

        out_mlen[t] = np.int16(best_l)
        wm = _match_weight_scale_info(best_info, lam_match) if n_cand > 0 else 0.0
        p_match_t = 0.0
        if wm > 0.0:
            sum_w = 0.0
            hit_w = 0.0
            for ci in range(n_cand):
                ew = math.exp(cand_arg[ci] - max_arg)
                sum_w += ew
                if cand_hit[ci] != 0:
                    hit_w += ew
            if sum_w > 0.0:
                p_match_t = hit_w / sum_w

        out_p[t] = (p_u + wm * p_match_t) / (1.0 + wm)

        # Observe w_t strictly after step t
        lt = u_time[wt]
        if lt < 0:
            u_val0[wt] = 1.0
            u_val1[wt] = 1.0
            u_val2[wt] = 1.0
        else:
            dt = t - lt
            u_val0[wt] = u_val0[wt] * g0_lut[dt] + 1.0
            u_val1[wt] = u_val1[wt] * g1_lut[dt] + 1.0
            u_val2[wt] = u_val2[wt] * g2_lut[dt] + 1.0
        u_time[wt] = np.int32(t)
        u_sum0 = g0 * u_sum0 + 1.0
        u_sum1 = g1 * u_sum1 + 1.0
        u_sum2 = g2 * u_sum2 + 1.0
        pp = p1_phi[wt]
        b_dot0 = g0 * b_dot0 + pp
        b_dot1 = g1 * b_dot1 + pp
        b_dot2 = g2 * b_dot2 + pp

        prev_occ[t] = last_occ[wt]
        last_occ[wt] = np.int32(t)

    return out_p, out_ord, out_mlen


@numba.njit(nogil=True, cache=True)
def _step_predict_m1_range_numba(
    active_idx: np.ndarray,
    start_j: np.int32,
    end_j: np.int32,
    pos_arr: np.ndarray,
    doc_toks_2d: np.ndarray,
    prev_occ_2d: np.ndarray,
    seen_toks_2d: np.ndarray,
    n_seen_arr: np.ndarray,
    u_val0_2d: np.ndarray,
    u_val1_2d: np.ndarray,
    u_val2_2d: np.ndarray,
    u_time_2d: np.ndarray,
    u_sum0_arr: np.ndarray,
    u_sum1_arr: np.ndarray,
    u_sum2_arr: np.ndarray,
    info_w: np.ndarray,
    phi: np.ndarray,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
    lam_u0: float,
    lam_u1: float,
    lam_u2: float,
    lam_match: float,
    beta_len: float,
    inv_d_cache: float,
    max_match_len: np.int32,
    max_chain: np.int32,
    kn_probs_batch: np.ndarray,
    out_probs: np.ndarray,
    out_mlen: np.ndarray,
) -> None:
    V = kn_probs_batch.shape[1]
    work_f64 = np.empty(V, dtype=np.float64)
    add_buf = np.empty(V, dtype=np.float64)
    cand_tok = np.empty(max_chain, dtype=np.int32)
    cand_arg = np.empty(max_chain, dtype=np.float64)
    for j in range(start_j, end_j):
        slot = active_idx[j]
        out_mlen[j] = _apply_cache_step_single(
            pos_arr[slot],
            doc_toks_2d[slot],
            prev_occ_2d[slot],
            seen_toks_2d[slot],
            n_seen_arr[slot],
            u_val0_2d[slot], u_val1_2d[slot], u_val2_2d[slot], u_time_2d[slot],
            u_sum0_arr[slot], u_sum1_arr[slot], u_sum2_arr[slot],
            info_w, phi, g0_lut, g1_lut, g2_lut,
            lam_u0, lam_u1, lam_u2, lam_match, beta_len, inv_d_cache,
            max_match_len, max_chain,
            kn_probs_batch[j],
            out_probs[j],
            work_f64, add_buf, cand_tok, cand_arg,
        )


@numba.njit(cache=True)
def _step_observe_m1_batch_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    pos_arr: np.ndarray,
    doc_toks_2d: np.ndarray,
    prev_occ_2d: np.ndarray,
    last_occ_2d: np.ndarray,
    seen_toks_2d: np.ndarray,
    n_seen_arr: np.ndarray,
    u_val0_2d: np.ndarray,
    u_val1_2d: np.ndarray,
    u_val2_2d: np.ndarray,
    u_time_2d: np.ndarray,
    u_sum0_arr: np.ndarray,
    u_sum1_arr: np.ndarray,
    u_sum2_arr: np.ndarray,
    g0: float,
    g1: float,
    g2: float,
    g0_lut: np.ndarray,
    g1_lut: np.ndarray,
    g2_lut: np.ndarray,
) -> None:
    B = len(active_idx)
    for j in range(B):
        slot = active_idx[j]
        t = pos_arr[slot]
        wt = tokens[j]
        doc_toks_2d[slot, t] = wt
        lt = u_time_2d[slot, wt]
        if lt < 0:
            ns = n_seen_arr[slot]
            seen_toks_2d[slot, ns] = wt
            n_seen_arr[slot] = ns + np.int32(1)
            u_val0_2d[slot, wt] = 1.0
            u_val1_2d[slot, wt] = 1.0
            u_val2_2d[slot, wt] = 1.0
        else:
            dt = t - lt
            u_val0_2d[slot, wt] = u_val0_2d[slot, wt] * g0_lut[dt] + 1.0
            u_val1_2d[slot, wt] = u_val1_2d[slot, wt] * g1_lut[dt] + 1.0
            u_val2_2d[slot, wt] = u_val2_2d[slot, wt] * g2_lut[dt] + 1.0
        u_time_2d[slot, wt] = t
        u_sum0_arr[slot] = g0 * u_sum0_arr[slot] + 1.0
        u_sum1_arr[slot] = g1 * u_sum1_arr[slot] + 1.0
        u_sum2_arr[slot] = g2 * u_sum2_arr[slot] + 1.0

        prev_occ_2d[slot, t] = last_occ_2d[slot, wt]
        last_occ_2d[slot, wt] = t
        pos_arr[slot] = t + np.int32(1)


class ArticleCachePredictor:
    """M1: KN-6 + Dirichlet-Multiplicative Unigram Cache + Surprise-Weighted prev_occ Induction."""

    name: str = "s2_a_cache"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: ArticleCacheConfig | None = None,
        kn6: KN6Predictor | None = None,
        name: str = "s2_a_cache",
    ) -> None:
        self.cfg = cfg if cfg is not None else ArticleCacheConfig.full()
        self.kn6 = kn6 if kn6 is not None else KN6Predictor()
        self.name = name
        self.vocab_size: int = 0
        self._fitted: bool = False
        # 6 Powell-tuned scalars: [lam_u0, lam_u1, lam_u2, lam_match, beta_len, log_d_cache]
        self.n_tuned_scalars: int = 6
        self.lam_u0: float = 0.05
        self.lam_u1: float = 0.15
        self.lam_u2: float = 0.15
        self.lam_match: float = 0.12
        self.beta_len: float = 0.20
        self.d_cache: float = 300.0
        self.dev_nll_per_token: float = float("nan")

        # Precomputed unigram self-info & Dirichlet-burst weights (from kn6._p1, 0 extra scalars)
        self._info_w: np.ndarray = np.empty(0, dtype=np.float64)
        self._phi: np.ndarray = np.empty(0, dtype=np.float64)
        self._p1_phi: np.ndarray = np.empty(0, dtype=np.float64)
        self._g0_lut: np.ndarray = np.empty(0, dtype=np.float64)
        self._g1_lut: np.ndarray = np.empty(0, dtype=np.float64)
        self._g2_lut: np.ndarray = np.empty(0, dtype=np.float64)

        # Per-batch streaming buffers (allocated in reset_batch)
        self._batch_size: int = 0
        self._buf_cap: int = 0
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)
        self._doc_toks: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._prev_occ: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._last_occ: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._seen_toks: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._n_seen: np.ndarray = np.empty(0, dtype=np.int32)
        self._u_val0: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._u_val1: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._u_val2: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._u_time: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._u_sum0: np.ndarray = np.empty(0, dtype=np.float64)
        self._u_sum1: np.ndarray = np.empty(0, dtype=np.float64)
        self._u_sum2: np.ndarray = np.empty(0, dtype=np.float64)

    def _ensure_decay_lut(self, min_len: int) -> None:
        need = max(1024, int(min_len) + 2)
        if len(self._g0_lut) >= need:
            return
        new_len = max(1024, len(self._g0_lut) * 2)
        while new_len < need:
            new_len *= 2
        g0, g1, g2 = self.cfg.gammas
        self._g0_lut = _build_decay_lut(g0, np.int32(new_len))
        self._g1_lut = _build_decay_lut(g1, np.int32(new_len))
        self._g2_lut = _build_decay_lut(g2, np.int32(new_len))

    def _init_prior_tables(self) -> None:
        p1 = np.asarray(self.kn6._p1, dtype=np.float64)
        self._info_w = -np.log(np.maximum(p1, 1e-12))
        self._phi = 1.0 / (np.maximum(p1, 1e-6) ** 0.85)
        self._p1_phi = p1 * self._phi
        self._ensure_decay_lut(4096)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        self.vocab_size = int(vocab_size)
        if not self.kn6._fitted or self.kn6.vocab_size != self.vocab_size:
            self.kn6.fit(train_docs, dev_docs, self.vocab_size)
        self._init_prior_tables()

        # Tune the 6 cache/induction scalars strictly on dev_docs via derivative-free Powell
        tune_docs = list(dev_docs)
        if self.cfg.max_tune_docs is not None and len(tune_docs) > self.cfg.max_tune_docs:
            tune_docs = tune_docs[: self.cfg.max_tune_docs]

        if not tune_docs:
            self._fitted = True
            return

        g0, g1, g2 = self.cfg.gammas
        p_kn_list: list[np.ndarray] = []
        u_num_list: list[np.ndarray] = []
        u_den_list: list[np.ndarray] = []
        m_off_list: list[np.ndarray] = []
        m_bi_list: list[np.ndarray] = []
        m_info_list: list[np.ndarray] = []
        m_dist_list: list[np.ndarray] = []
        m_hit_list: list[np.ndarray] = []
        total_toks = 0

        for d in tune_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            self._ensure_decay_lut(len(arr) + 2)
            total_toks += len(arr)
            pk, un, ud, moff, mbi, minfo, mdist, mhit = _extract_dev_cache_stats_doc(
                arr,
                np.int32(self.vocab_size),
                self.kn6._p1,
                self._info_w,
                self._phi,
                self._p1_phi,
                self.kn6._k2, self.kn6._off2, self.kn6._g2, self.kn6._t2, self.kn6._a2,
                self.kn6._k3, self.kn6._off3, self.kn6._g3, self.kn6._t3, self.kn6._a3,
                self.kn6._k4, self.kn6._off4, self.kn6._g4, self.kn6._t4, self.kn6._a4,
                self.kn6._k5, self.kn6._off5, self.kn6._g5, self.kn6._t5, self.kn6._a5,
                self.kn6._k6_hi, self.kn6._k6_lo, self.kn6._off6, self.kn6._g6, self.kn6._t6, self.kn6._a6,
                g0, g1, g2,
                self._g0_lut, self._g1_lut, self._g2_lut,
                np.int32(self.cfg.max_match_len),
                np.int32(self.cfg.max_chain),
            )
            p_kn_list.append(pk)
            u_num_list.append(un)
            u_den_list.append(ud)
            m_off_list.append(moff)
            m_bi_list.append(mbi)
            m_info_list.append(minfo)
            m_dist_list.append(mdist)
            m_hit_list.append(mhit)

        if total_toks == 0:
            self._fitted = True
            return

        p_kn_all = np.concatenate(p_kn_list)
        u_num_all = np.concatenate(u_num_list, axis=0)
        u_den_all = np.concatenate(u_den_list, axis=0)
        m_bi_all = np.concatenate(m_bi_list)
        m_info_all = np.concatenate(m_info_list) if any(len(x) for x in m_info_list) else np.empty(0, dtype=np.float64)
        m_dist_all = np.concatenate(m_dist_list) if any(len(x) for x in m_dist_list) else np.empty(0, dtype=np.int32)
        m_hit_all = np.concatenate(m_hit_list) if any(len(x) for x in m_hit_list) else np.empty(0, dtype=np.uint8)

        m_off_all = np.empty(total_toks + 1, dtype=np.int32)
        t_cur = 0
        m_cur = 0
        for moff in m_off_list:
            dn = len(moff) - 1
            m_off_all[t_cur : t_cur + dn] = moff[:-1] + m_cur
            t_cur += dn
            m_cur += int(moff[-1])
        m_off_all[total_toks] = m_cur

        def _unpack(x: np.ndarray) -> tuple[float, float, float, float, float, float]:
            lu0 = float(np.clip(x[0], 0.0, 4.0))
            lu1 = float(np.clip(x[1], 0.0, 4.0))
            lu2 = float(np.clip(x[2], 0.0, 4.0))
            lm = float(np.clip(x[3], 0.0, 4.0))
            bl = float(np.clip(x[4], 0.01, 8.0))
            ld = float(np.clip(x[5], 2.5, 10.5))  # D_cache in [12, 36315]
            return lu0, lu1, lu2, lm, bl, math.exp(ld)

        def _obj(x: np.ndarray) -> float:
            lu0, lu1, lu2, lm, bl, dc = _unpack(x)
            nll = _eval_m1_dev_nll_numba(
                p_kn_all, u_num_all, u_den_all, m_off_all, m_bi_all,
                m_info_all, m_dist_all, m_hit_all,
                lu0, lu1, lu2, lm, bl, 1.0 / dc,
            )
            return nll / float(total_toks)

        x0 = np.array([0.05, 0.15, 0.15, 0.12, 0.20, math.log(300.0)], dtype=np.float64)
        bounds = [(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.01, 8.0), (2.5, 10.5)]
        res = minimize(
            _obj,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": self.cfg.powell_maxiter, "maxfev": self.cfg.powell_maxfev, "ftol": 1e-5},
        )
        lu0, lu1, lu2, lm, bl, dc = _unpack(res.x)
        self.lam_u0, self.lam_u1, self.lam_u2 = lu0, lu1, lu2
        self.lam_match, self.beta_len, self.d_cache = lm, bl, dc
        self.dev_nll_per_token = float(res.fun)
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("ArticleCachePredictor.fit() must be called before predicting")

    def params_dict(self) -> dict[str, float]:
        return {
            "lam_u0": self.lam_u0,
            "lam_u1": self.lam_u1,
            "lam_u2": self.lam_u2,
            "lam_match": self.lam_match,
            "beta_len": self.beta_len,
            "d_cache": self.d_cache,
        }

    def predict_doc_target_probs_and_meta(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact scalar P_M1(w_t), kn_order (int8), cache_match_len (int16) without (N, V)."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
            )
        self._ensure_decay_lut(len(toks) + 2)
        g0, g1, g2 = self.cfg.gammas
        return _predict_doc_m1_targets_numba(
            toks,
            np.int32(self.vocab_size),
            self.kn6._p1,
            self._info_w,
            self._phi,
            self._p1_phi,
            self.kn6._k2, self.kn6._off2, self.kn6._g2, self.kn6._t2, self.kn6._a2,
            self.kn6._k3, self.kn6._off3, self.kn6._g3, self.kn6._t3, self.kn6._a3,
            self.kn6._k4, self.kn6._off4, self.kn6._g4, self.kn6._t4, self.kn6._a4,
            self.kn6._k5, self.kn6._off5, self.kn6._g5, self.kn6._t5, self.kn6._a5,
            self.kn6._k6_hi, self.kn6._k6_lo, self.kn6._off6, self.kn6._g6, self.kn6._t6, self.kn6._a6,
            g0, g1, g2,
            self._g0_lut, self._g1_lut, self._g2_lut,
            self.lam_u0, self.lam_u1, self.lam_u2,
            self.lam_match, self.beta_len, 1.0 / self.d_cache,
            np.int32(self.cfg.max_match_len),
            np.int32(self.cfg.max_chain),
        )

    def predict_doc_target_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Exact scalar P_M1(w_t | w_<t) in float64 (N,) for M3 residual weighting."""
        p, _, _ = self.predict_doc_target_probs_and_meta(doc_tokens)
        return p

    def predict_doc_components(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_m1 fp32 (N, V), kn_order int8 (N,), cache_match_len int16 (N,))."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
            )
        self._ensure_decay_lut(len(toks) + 2)
        kn_p, kn_ord = self.kn6.predict_doc_probs_and_order(toks)
        g0, g1, g2 = self.cfg.gammas
        p_m1, mlen = _predict_doc_m1_numba(
            toks,
            kn_p,
            np.int32(self.vocab_size),
            self._info_w,
            self._phi,
            g0, g1, g2,
            self._g0_lut, self._g1_lut, self._g2_lut,
            self.lam_u0, self.lam_u1, self.lam_u2,
            self.lam_match, self.beta_len, 1.0 / self.d_cache,
            np.int32(self.cfg.max_match_len),
            np.int32(self.cfg.max_chain),
        )
        return p_m1, kn_ord, mlen

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p, _, _ = self.predict_doc_components(doc_tokens)
        return p

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        B = int(batch_size)
        V = self.vocab_size
        self.kn6.reset_batch(B)
        self._batch_size = B
        self._buf_cap = 1024
        self._ensure_decay_lut(self._buf_cap + 2)
        self._pos = np.zeros(B, dtype=np.int32)
        self._doc_toks = np.full((B, self._buf_cap), -1, dtype=np.int32)
        self._prev_occ = np.full((B, self._buf_cap), -1, dtype=np.int32)
        self._last_occ = np.full((B, V), -1, dtype=np.int32)
        self._seen_toks = np.empty((B, V), dtype=np.int32)
        self._n_seen = np.zeros(B, dtype=np.int32)
        self._u_val0 = np.zeros((B, V), dtype=np.float64)
        self._u_val1 = np.zeros((B, V), dtype=np.float64)
        self._u_val2 = np.zeros((B, V), dtype=np.float64)
        self._u_time = np.full((B, V), -1, dtype=np.int32)
        self._u_sum0 = np.zeros(B, dtype=np.float64)
        self._u_sum1 = np.zeros(B, dtype=np.float64)
        self._u_sum2 = np.zeros(B, dtype=np.float64)

    def _grow_doc_buffers(self, needed: int) -> None:
        new_cap = self._buf_cap
        while new_cap <= needed:
            new_cap *= 2
        nd = np.full((self._batch_size, new_cap), -1, dtype=np.int32)
        np_occ = np.full((self._batch_size, new_cap), -1, dtype=np.int32)
        nd[:, : self._buf_cap] = self._doc_toks
        np_occ[:, : self._buf_cap] = self._prev_occ
        self._doc_toks = nd
        self._prev_occ = np_occ
        self._buf_cap = new_cap
        self._ensure_decay_lut(new_cap + 2)

    def step_predict_components(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_m1 fp32 (len(active), V), kn_order int8, cache_match_len int16)."""
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        kn_p, kn_ord = self.kn6.step_predict_batch_and_order(idx)
        out_p = np.empty_like(kn_p)
        out_mlen = np.zeros(len(idx), dtype=np.int16)
        if len(idx) == 0:
            return out_p, kn_ord, out_mlen

        inv_dc = 1.0 / self.d_cache
        max_ml = np.int32(self.cfg.max_match_len)
        max_ch = np.int32(self.cfg.max_chain)

        def _chunk(s: int, e: int) -> None:
            _step_predict_m1_range_numba(
                idx,
                np.int32(s),
                np.int32(e),
                self._pos,
                self._doc_toks,
                self._prev_occ,
                self._seen_toks,
                self._n_seen,
                self._u_val0, self._u_val1, self._u_val2, self._u_time,
                self._u_sum0, self._u_sum1, self._u_sum2,
                self._info_w, self._phi,
                self._g0_lut, self._g1_lut, self._g2_lut,
                self.lam_u0, self.lam_u1, self.lam_u2,
                self.lam_match, self.beta_len, inv_dc,
                max_ml, max_ch,
                kn_p,
                out_p,
                out_mlen,
            )

        _dispatch_nogil_chunks(len(idx), _chunk, min_per_worker=16)
        return out_p, kn_ord, out_mlen

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p, _, _ = self.step_predict_components(active_idx)
        return p

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        max_pos = int(self._pos[idx].max())
        if max_pos >= self._buf_cap:
            self._grow_doc_buffers(max_pos)
        self.kn6.step_observe_batch(idx, toks)
        g0, g1, g2 = self.cfg.gammas
        _step_observe_m1_batch_numba(
            idx,
            toks,
            self._pos,
            self._doc_toks,
            self._prev_occ,
            self._last_occ,
            self._seen_toks,
            self._n_seen,
            self._u_val0, self._u_val1, self._u_val2, self._u_time,
            self._u_sum0, self._u_sum1, self._u_sum2,
            g0, g1, g2,
            self._g0_lut, self._g1_lut, self._g2_lut,
        )
