"""Exact collision-free BPE Suffix-Array Modified Kneser-Ney 5-gram predictor (Tier 0).

Constructs exact 1..5-gram Modified Kneser-Ney (Chen & Goodman 1999) tables over BPE
token IDs via 16-bit LSD radix suffix sorting (depth 1..5) into compressed sorted CSR
arrays with exact uint64 context keys — ZERO hash collisions, guaranteed sum(p) == 1.0,
and fast dense V-way lookup for both standalone Step 0 certification and DA-SAN backoff.
"""

from __future__ import annotations

from typing import Sequence

import numba
import numpy as np


@numba.njit(cache=True)
def _radix_pass(
    idx_in: np.ndarray,
    idx_out: np.ndarray,
    seq: np.ndarray,
    offset: np.int32,
    num_buckets: np.int32,
) -> None:
    counts = np.zeros(num_buckets, dtype=np.int32)
    m = len(idx_in)
    for k in range(m):
        counts[seq[idx_in[k] + offset]] += 1
    acc = np.int32(0)
    for b in range(num_buckets):
        c = counts[b]
        counts[b] = acc
        acc += c
    for k in range(m):
        pos = idx_in[k]
        val = seq[pos + offset]
        dst = counts[val]
        idx_out[dst] = pos
        counts[val] = dst + 1


@numba.njit(cache=True)
def _radix_pass_left(
    idx_in: np.ndarray,
    idx_out: np.ndarray,
    seq: np.ndarray,
    bos: np.uint16,
    num_buckets: np.int32,
) -> None:
    counts = np.zeros(num_buckets, dtype=np.int32)
    m = len(idx_in)
    for k in range(m):
        pos = idx_in[k]
        val = seq[pos - 1] if pos > 0 else bos
        counts[val] += 1
    acc = np.int32(0)
    for b in range(num_buckets):
        c = counts[b]
        counts[b] = acc
        acc += c
    for k in range(m):
        pos = idx_in[k]
        val = seq[pos - 1] if pos > 0 else bos
        dst = counts[val]
        idx_out[dst] = pos
        counts[val] = dst + 1


@numba.njit(cache=True)
def _compute_discounts(n1: np.int64, n2: np.int64, n3: np.int64, n4: np.int64) -> tuple[float, float, float]:
    if n1 > 0 and n2 > 0:
        y = float(n1) / float(n1 + 2 * n2)
        d1 = 1.0 - 2.0 * y * float(n2) / float(n1)
        d2 = (2.0 - 3.0 * y * float(n3) / float(n2)) if n3 > 0 else 1.0
        d3 = (3.0 - 4.0 * y * float(n4) / float(n3)) if (n3 > 0 and n4 > 0) else 1.5
    else:
        d1, d2, d3 = 0.5, 1.0, 1.5
    if d1 < 0.05:
        d1 = 0.05
    elif d1 > 0.99:
        d1 = 0.99
    if d2 < 0.05:
        d2 = 0.05
    elif d2 > 1.99:
        d2 = 1.99
    if d3 < 0.05:
        d3 = 0.05
    elif d3 > 2.99:
        d3 = 2.99
    return d1, d2, d3


@numba.njit(cache=True)
def _build_order1_numba(seq: np.ndarray, vocab_size: np.int32) -> np.ndarray:
    """Exact Modified Kneser-Ney unigram continuation distribution P_1(w) summing to 1.0."""
    bos = np.uint16(vocab_size)
    num_buckets = np.int32(vocab_size + 1)
    n_seq = len(seq)

    # Valid unigram positions: seq[i] != BOS (i >= 1 guaranteed since seq[0] == BOS)
    m = np.int32(0)
    for i in range(1, n_seq):
        if seq[i] != bos:
            m += 1
    if m == 0:
        return np.full(vocab_size, 1.0 / float(vocab_size), dtype=np.float64)

    idx = np.empty(m, dtype=np.int32)
    tmp = np.empty(m, dtype=np.int32)
    j = np.int32(0)
    for i in range(1, n_seq):
        if seq[i] != bos:
            idx[j] = np.int32(i)
            j += 1

    # Sort by (seq[pos], seq[pos - 1]) via 2 radix passes
    _radix_pass_left(idx, tmp, seq, bos, num_buckets)
    _radix_pass(tmp, idx, seq, np.int32(0), num_buckets)

    # Count distinct preceding tokens u for each w
    c1 = np.zeros(vocab_size, dtype=np.int32)
    k = np.int32(0)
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
        c1[w] = distinct_u

    n1 = np.int64(0)
    n2 = np.int64(0)
    n3 = np.int64(0)
    n4 = np.int64(0)
    c_total = np.int64(0)
    for w in range(vocab_size):
        c = c1[w]
        if c > 0:
            c_total += c
            if c == 1:
                n1 += 1
            elif c == 2:
                n2 += 1
            elif c == 3:
                n3 += 1
            elif c == 4:
                n4 += 1

    d1, d2, d3 = _compute_discounts(n1, n2, n3, n4)
    p1 = np.empty(vocab_size, dtype=np.float64)
    if c_total == 0:
        p1[:] = 1.0 / float(vocab_size)
        return p1

    inv_ct = 1.0 / float(c_total)
    disc_sum = 0.0
    for w in range(vocab_size):
        c = c1[w]
        if c == 0:
            p1[w] = 0.0
        elif c == 1:
            p1[w] = (1.0 - d1) * inv_ct
            disc_sum += d1
        elif c == 2:
            p1[w] = (2.0 - d2) * inv_ct
            disc_sum += d2
        else:
            p1[w] = (float(c) - d3) * inv_ct
            disc_sum += d3

    gamma1 = disc_sum * inv_ct
    unif_add = gamma1 / float(vocab_size)
    for w in range(vocab_size):
        p1[w] += unif_add
    return p1


@numba.njit(cache=True)
def _pack_ctx_at(seq: np.ndarray, pos: np.int32, ctx_len: np.int32) -> np.uint64:
    key = np.uint64(0)
    for d in range(ctx_len):
        key = (key << np.uint64(16)) | np.uint64(seq[pos + d])
    return key


@numba.njit(cache=True)
def _build_order_n_numba(
    seq: np.ndarray, vocab_size: np.int32, order: np.int32, is_highest: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build exact sorted CSR table for Modified Kneser-Ney order n in {2, 3, 4, 5}."""
    bos = np.uint16(vocab_size)
    num_buckets = np.int32(vocab_size + 1)
    n_seq = len(seq)
    ctx_len = order - np.int32(1)
    limit = n_seq - order + np.int32(1)

    if limit <= 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
            (0.5, 1.0, 1.5),
        )

    # Count valid n-gram starting positions:
    # target seq[i + order - 1] != BOS and interior context seq[i+1 .. i+order-2] != BOS.
    m = np.int32(0)
    for i in range(limit):
        if seq[i + ctx_len] == bos:
            continue
        ok = True
        for d in range(1, ctx_len):
            if seq[i + d] == bos:
                ok = False
                break
        if ok:
            m += 1

    if m == 0:
        return (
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
        if seq[i + ctx_len] == bos:
            continue
        ok = True
        for d in range(1, ctx_len):
            if seq[i + d] == bos:
                ok = False
                break
        if ok:
            idx[j] = np.int32(i)
            j += 1

    # LSD radix suffix sort:
    # For lower orders (not highest), include left-neighbor pass first for exact continuation counts.
    if not is_highest:
        _radix_pass_left(idx, tmp, seq, bos, num_buckets)
        idx, tmp = tmp, idx
    for d in range(order - 1, -1, -1):
        _radix_pass(idx, tmp, seq, np.int32(d), num_buckets)
        idx, tmp = tmp, idx

    # Pass 1: count unique contexts and unique (h, w) entries.
    num_ctx = np.int32(0)
    num_entries = np.int32(0)
    prev_ctx = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        ctx_k = _pack_ctx_at(seq, pos0, ctx_len)
        w = seq[pos0 + ctx_len]
        if not has_prev or ctx_k != prev_ctx:
            num_ctx += 1
            prev_ctx = ctx_k
            has_prev = True
        num_entries += 1
        k += 1
        while k < m:
            pk = idx[k]
            if seq[pk + ctx_len] != w or _pack_ctx_at(seq, pk, ctx_len) != ctx_k:
                break
            k += 1

    ctx_keys = np.empty(num_ctx, dtype=np.uint64)
    ctx_offsets = np.empty(num_ctx + 1, dtype=np.int32)
    ctx_gamma = np.empty(num_ctx, dtype=np.float64)
    tok_ids = np.empty(num_entries, dtype=np.uint16)
    entry_cnts = np.empty(num_entries, dtype=np.int32)

    # Pass 2: populate ctx_keys, ctx_offsets, tok_ids, exact counts, and n1..n4.
    n1 = np.int64(0)
    n2 = np.int64(0)
    n3 = np.int64(0)
    n4 = np.int64(0)
    c_idx = np.int32(-1)
    e_idx = np.int32(0)
    prev_ctx = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        pos0 = idx[k]
        ctx_k = _pack_ctx_at(seq, pos0, ctx_len)
        w = seq[pos0 + ctx_len]
        use_raw = is_highest or (seq[pos0] == bos)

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
                if seq[pk + ctx_len] != w or _pack_ctx_at(seq, pk, ctx_len) != ctx_k:
                    break
                cnt += 1
                k += 1
        else:
            prev_u = seq[pos0 - 1]
            cnt = np.int32(1)
            k += 1
            while k < m:
                pk = idx[k]
                if seq[pk + ctx_len] != w or _pack_ctx_at(seq, pk, ctx_len) != ctx_k:
                    break
                u = seq[pk - 1]
                if u != prev_u:
                    cnt += 1
                    prev_u = u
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

    # Pass 3: compute exact discounted alpha_n(h, w) and backoff weight gamma_n(h).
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

    return ctx_keys, ctx_offsets, ctx_gamma, tok_ids, tok_alpha, (d1, d2, d3)


@numba.njit(cache=True)
def _bsearch_u64(arr: np.ndarray, key: np.uint64) -> np.int32:
    lo = np.int32(0)
    hi = np.int32(len(arr))
    while lo < hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v < key:
            lo = mid + 1
        elif v > key:
            hi = mid
        else:
            return mid
    return np.int32(-1)


@numba.njit(cache=True)
def _kn5_predict_range_numba(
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
    out_probs: np.ndarray,
) -> None:
    bos = np.uint64(vocab_size)
    buf = np.empty(vocab_size, dtype=np.float64)

    for b in range(start_b, end_b):
        r0 = histories[b, 0]
        r1 = histories[b, 1]
        r2 = histories[b, 2]
        r3 = histories[b, 3]
        h1 = np.uint64(r0) if r0 >= 0 else bos
        h2 = np.uint64(r1) if r1 >= 0 else bos
        h3 = np.uint64(r2) if r2 >= 0 else bos
        h4 = np.uint64(r3) if r3 >= 0 else bos

        key2 = h4
        key3 = (h3 << np.uint64(16)) | h4
        key4 = (h2 << np.uint64(32)) | key3
        key5 = (h1 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2)
        i3 = _bsearch_u64(k3, key3)
        i4 = _bsearch_u64(k4, key4)
        i5 = _bsearch_u64(k5, key5)

        g2 = g2_arr[i2] if i2 >= 0 else 1.0
        g3 = g3_arr[i3] if i3 >= 0 else 1.0
        g4 = g4_arr[i4] if i4 >= 0 else 1.0
        g5 = g5_arr[i5] if i5 >= 0 else 1.0

        w4 = g5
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
                buf[t5[ei]] += float(a5[ei])

        for v in range(vocab_size):
            out_probs[b, v] = np.float32(buf[v])


@numba.njit(parallel=True, cache=True)
def _kn5_predict_batch_par_numba(
    histories: np.ndarray,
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
    out_probs: np.ndarray,
) -> None:
    B = histories.shape[0]
    n_chunks = 16 if B >= 16 else B
    for ci in numba.prange(n_chunks):
        s = np.int32((ci * B) // n_chunks)
        e = np.int32(((ci + 1) * B) // n_chunks)
        _kn5_predict_range_numba(
            histories, s, e, vocab_size, p1,
            k2, off2, g2_arr, t2, a2,
            k3, off3, g3_arr, t3, a3,
            k4, off4, g4_arr, t4, a4,
            k5, off5, g5_arr, t5, a5,
            out_probs,
        )


@numba.njit(cache=True)
def _kn5_predict_batch_numba(
    histories: np.ndarray,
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
    out_probs: np.ndarray,
) -> None:
    _kn5_predict_range_numba(
        histories, np.int32(0), np.int32(histories.shape[0]), vocab_size, p1,
        k2, off2, g2_arr, t2, a2,
        k3, off3, g3_arr, t3, a3,
        k4, off4, g4_arr, t4, a4,
        k5, off5, g5_arr, t5, a5,
        out_probs,
    )


@numba.njit(cache=True)
def _kn5_predict_targets_numba(
    histories: np.ndarray,
    targets: np.ndarray,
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
) -> np.ndarray:
    B = histories.shape[0]
    bos = np.uint64(vocab_size)
    out = np.empty(B, dtype=np.float64)

    for b in range(B):
        w = np.uint16(targets[b])
        r0 = histories[b, 0]
        r1 = histories[b, 1]
        r2 = histories[b, 2]
        r3 = histories[b, 3]
        h1 = np.uint64(r0) if r0 >= 0 else bos
        h2 = np.uint64(r1) if r1 >= 0 else bos
        h3 = np.uint64(r2) if r2 >= 0 else bos
        h4 = np.uint64(r3) if r3 >= 0 else bos

        key2 = h4
        key3 = (h3 << np.uint64(16)) | h4
        key4 = (h2 << np.uint64(32)) | key3
        key5 = (h1 << np.uint64(48)) | key4

        p = p1[w]

        i2 = _bsearch_u64(k2, key2)
        if i2 >= 0:
            p *= g2_arr[i2]
            lo, hi = off2[i2], off2[i2 + 1]
            while lo < hi:
                mid = (lo + hi) >> 1
                tv = t2[mid]
                if tv < w:
                    lo = mid + 1
                elif tv > w:
                    hi = mid
                else:
                    p += float(a2[mid])
                    break

        i3 = _bsearch_u64(k3, key3)
        if i3 >= 0:
            p *= g3_arr[i3]
            lo, hi = off3[i3], off3[i3 + 1]
            while lo < hi:
                mid = (lo + hi) >> 1
                tv = t3[mid]
                if tv < w:
                    lo = mid + 1
                elif tv > w:
                    hi = mid
                else:
                    p += float(a3[mid])
                    break

        i4 = _bsearch_u64(k4, key4)
        if i4 >= 0:
            p *= g4_arr[i4]
            lo, hi = off4[i4], off4[i4 + 1]
            while lo < hi:
                mid = (lo + hi) >> 1
                tv = t4[mid]
                if tv < w:
                    lo = mid + 1
                elif tv > w:
                    hi = mid
                else:
                    p += float(a4[mid])
                    break

        i5 = _bsearch_u64(k5, key5)
        if i5 >= 0:
            p *= g5_arr[i5]
            lo, hi = off5[i5], off5[i5 + 1]
            while lo < hi:
                mid = (lo + hi) >> 1
                tv = t5[mid]
                if tv < w:
                    lo = mid + 1
                elif tv > w:
                    hi = mid
                else:
                    p += float(a5[mid])
                    break

        out[b] = p
    return out


class KN5Predictor:
    """Exact collision-free BPE Suffix-Array Modified Kneser-Ney 5-gram Predictor (Tier 0)."""

    name: str = "kn5"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(self, name: str = "kn5") -> None:
        self.name = name
        self.vocab_size: int = 0
        self._fitted: bool = False
        self.discounts: dict[int, tuple[float, float, float]] = {}
        self.table_stats: dict[int, dict[str, int]] = {}
        self._hist: np.ndarray = np.empty((0, 4), dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit exact 1..5-gram Modified Kneser-Ney tables strictly on train_docs (zero dev/gate use)."""
        del dev_docs  # Modified Kneser-Ney discounts are closed-form on train_docs only.
        if not (1 <= vocab_size < 65535):
            raise ValueError(f"vocab_size must be in [1, 65534], got {vocab_size}")
        self.vocab_size = int(vocab_size)
        bos = np.uint16(vocab_size)

        # Concatenate train docs separated by BOS sentinel (never crosses doc boundaries)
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
        self._k5, self._off5, self._g5, self._t5, self._a5, d5 = _build_order_n_numba(
            seq, np.int32(vocab_size), np.int32(5), True
        )
        self.discounts = {2: d2, 3: d3, 4: d4, 5: d5}
        self.table_stats = {
            2: {"contexts": int(len(self._k2)), "entries": int(len(self._t2))},
            3: {"contexts": int(len(self._k3)), "entries": int(len(self._t3))},
            4: {"contexts": int(len(self._k4)), "entries": int(len(self._t4))},
            5: {"contexts": int(len(self._k5)), "entries": int(len(self._t5))},
        }
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("KN5Predictor.fit() must be called before predicting")

    @staticmethod
    def _normalize_histories(histories: np.ndarray) -> np.ndarray:
        h = np.asarray(histories, dtype=np.int32)
        if h.ndim == 1:
            h = h[None, :]
        if h.ndim != 2:
            raise ValueError(f"Expected 1D or 2D histories, got shape {h.shape}")
        b, k = h.shape
        if k == 4:
            return np.ascontiguousarray(h)
        out = np.full((b, 4), -1, dtype=np.int32)
        if k > 4:
            out[:, :] = h[:, -4:]
        elif k > 0:
            out[:, 4 - k :] = h
        return out

    def predict_batch_probs_from_histories(self, histories: np.ndarray) -> np.ndarray:
        """Compute exact full V-way KN-5 probabilities for a batch of histories.

        Args:
            histories: int32 array of shape (B, k), right-aligned [w_{t-4}, ..., w_{t-1}],
                       with -1 for missing/BOS positions.
        Returns:
            float32 array of shape (B, vocab_size) summing to 1.0 per row.
        """
        self._check_fitted()
        h4 = self._normalize_histories(histories)
        out = np.empty((h4.shape[0], self.vocab_size), dtype=np.float32)
        if h4.shape[0] == 0:
            return out
        fn = _kn5_predict_batch_par_numba if h4.shape[0] >= 8 else _kn5_predict_batch_numba
        fn(
            h4,
            np.int32(self.vocab_size),
            self._p1,
            self._k2, self._off2, self._g2, self._t2, self._a2,
            self._k3, self._off3, self._g3, self._t3, self._a3,
            self._k4, self._off4, self._g4, self._t4, self._a4,
            self._k5, self._off5, self._g5, self._t5, self._a5,
            out,
        )
        return out

    def predict_target_probs_from_histories(
        self, histories: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        """Fast scalar p_kn5(w_t | h_t) lookup without materializing (B, V)."""
        self._check_fitted()
        h4 = self._normalize_histories(histories)
        tgt = np.ascontiguousarray(targets, dtype=np.int32)
        if len(tgt) != h4.shape[0]:
            raise ValueError("targets length must match histories batch size")
        return _kn5_predict_targets_numba(
            h4,
            tgt,
            np.int32(self.vocab_size),
            self._p1,
            self._k2, self._off2, self._g2, self._t2, self._a2,
            self._k3, self._off3, self._g3, self._t3, self._a3,
            self._k4, self._off4, self._g4, self._t4, self._a4,
            self._k5, self._off5, self._g5, self._t5, self._a5,
        )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Return float32 (T, V) where row t is P_KN5(w_t | w_0..w_{t-1})."""
        self._check_fitted()
        toks = np.asarray(doc_tokens, dtype=np.int32)
        t_len = len(toks)
        if t_len == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        hist = np.full((t_len, 4), -1, dtype=np.int32)
        if t_len > 1:
            hist[1:, 3] = toks[:-1]
        if t_len > 2:
            hist[2:, 2] = toks[:-2]
        if t_len > 3:
            hist[3:, 1] = toks[:-3]
        if t_len > 4:
            hist[4:, 0] = toks[:-4]
        return self.predict_batch_probs_from_histories(hist)

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        self._hist = np.full((int(batch_size), 4), -1, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        idx = np.asarray(active_idx, dtype=np.int32)
        return self.predict_batch_probs_from_histories(self._hist[idx])

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        self._hist[idx, :3] = self._hist[idx, 1:]
        self._hist[idx, 3] = toks
