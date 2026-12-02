"""Deterministic lossless byte-level BPE (Tier 0, zero OOVs).

Base alphabet is all 256 byte values (0..255). Merges are learned strictly by greedy
adjacent pair counts on training bytes only, with deterministic tie-breaking by
(-count, a, b). Both training and encoding are accelerated via Numba @njit using exact
doubly-linked-list + occurrence-list + lazy max-heap / rank-order min-heap algorithms
that match sequential left-to-right BPE bit-for-bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numba
import numpy as np

_EMPTY_KEY = np.uint64(0xFFFFFFFFFFFFFFFF)
_HASH_MULT = np.uint64(0xBF58476D1CE4E5B9)


@numba.njit(cache=True)
def _pack_pair(a: np.int32, b: np.int32) -> np.uint64:
    return (np.uint64(np.uint32(a)) << np.uint64(32)) | np.uint64(np.uint32(b))


@numba.njit(cache=True)
def _hash_key(key: np.uint64, mask: np.uint64) -> np.int64:
    h = (key ^ (key >> np.uint64(30))) * _HASH_MULT
    h = h ^ (h >> np.uint64(27))
    return np.int64(h & mask)


@numba.njit(cache=True)
def _ht_find(key: np.uint64, ht_key: np.ndarray) -> np.int64:
    mask = np.uint64(len(ht_key) - 1)
    slot = _hash_key(key, mask)
    while True:
        k = ht_key[slot]
        if k == key:
            return slot
        if k == _EMPTY_KEY:
            return np.int64(-1)
        slot = (slot + 1) & np.int64(mask)


@numba.njit(cache=True)
def _ht_rehash(
    ht_key: np.ndarray, ht_cnt: np.ndarray, ht_head: np.ndarray, ht_stamp: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int64]:
    old_cap = len(ht_key)
    active = np.int64(0)
    for i in range(old_cap):
        if ht_key[i] != _EMPTY_KEY and ht_cnt[i] > 0:
            active += 1
    new_cap = old_cap
    while new_cap < active * 4:
        new_cap *= 2
    if new_cap < 1024:
        new_cap = 1024
    new_key = np.full(new_cap, _EMPTY_KEY, dtype=np.uint64)
    new_cnt = np.zeros(new_cap, dtype=np.int32)
    new_head = np.full(new_cap, -1, dtype=np.int32)
    new_stamp = np.zeros(new_cap, dtype=np.int32)
    mask = np.uint64(new_cap - 1)
    used = np.int64(0)
    for i in range(old_cap):
        k = ht_key[i]
        c = ht_cnt[i]
        if k != _EMPTY_KEY and c > 0:
            slot = _hash_key(k, mask)
            while new_key[slot] != _EMPTY_KEY:
                slot = (slot + 1) & np.int64(mask)
            new_key[slot] = k
            new_cnt[slot] = c
            new_head[slot] = ht_head[i]
            new_stamp[slot] = ht_stamp[i]
            used += 1
    return new_key, new_cnt, new_head, new_stamp, used


@numba.njit(cache=True)
def _heap_better(
    c1: np.int32, a1: np.int32, b1: np.int32, c2: np.int32, a2: np.int32, b2: np.int32
) -> bool:
    if c1 != c2:
        return c1 > c2
    if a1 != a2:
        return a1 < a2
    return b1 < b2


@numba.njit(cache=True)
def _heap_push(
    h_cnt: np.ndarray,
    h_a: np.ndarray,
    h_b: np.ndarray,
    h_len: np.int64,
    c: np.int32,
    a: np.int32,
    b: np.int32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.int64]:
    cap = len(h_cnt)
    if h_len >= cap:
        new_cap = cap * 2
        nc = np.empty(new_cap, dtype=np.int32)
        na = np.empty(new_cap, dtype=np.int32)
        nb = np.empty(new_cap, dtype=np.int32)
        nc[:cap] = h_cnt
        na[:cap] = h_a
        nb[:cap] = h_b
        h_cnt, h_a, h_b = nc, na, nb
    idx = h_len
    h_len += 1
    while idx > 0:
        parent = (idx - 1) >> 1
        if _heap_better(c, a, b, h_cnt[parent], h_a[parent], h_b[parent]):
            h_cnt[idx] = h_cnt[parent]
            h_a[idx] = h_a[parent]
            h_b[idx] = h_b[parent]
            idx = parent
        else:
            break
    h_cnt[idx] = c
    h_a[idx] = a
    h_b[idx] = b
    return h_cnt, h_a, h_b, h_len


@numba.njit(cache=True)
def _heap_pop(
    h_cnt: np.ndarray, h_a: np.ndarray, h_b: np.ndarray, h_len: np.int64
) -> tuple[np.int32, np.int32, np.int32, np.int64]:
    top_c = h_cnt[0]
    top_a = h_a[0]
    top_b = h_b[0]
    h_len -= 1
    if h_len > 0:
        c = h_cnt[h_len]
        a = h_a[h_len]
        b = h_b[h_len]
        idx = np.int64(0)
        while True:
            left = (idx << 1) + 1
            if left >= h_len:
                break
            right = left + 1
            best = left
            if right < h_len and _heap_better(
                h_cnt[right], h_a[right], h_b[right], h_cnt[left], h_a[left], h_b[left]
            ):
                best = right
            if _heap_better(h_cnt[best], h_a[best], h_b[best], c, a, b):
                h_cnt[idx] = h_cnt[best]
                h_a[idx] = h_a[best]
                h_b[idx] = h_b[best]
                idx = best
            else:
                break
        h_cnt[idx] = c
        h_a[idx] = a
        h_b[idx] = b
    return top_c, top_a, top_b, h_len


@numba.njit(cache=True)
def _occ_remove(
    pos: np.int32,
    key: np.uint64,
    ht_key: np.ndarray,
    ht_cnt: np.ndarray,
    ht_head: np.ndarray,
    occ_prev: np.ndarray,
    occ_next: np.ndarray,
) -> None:
    slot = _ht_find(key, ht_key)
    p = occ_prev[pos]
    n = occ_next[pos]
    if p != -1:
        occ_next[p] = n
    else:
        ht_head[slot] = n
    if n != -1:
        occ_prev[n] = p
    occ_prev[pos] = -1
    occ_next[pos] = -1
    ht_cnt[slot] -= 1


@numba.njit(cache=True)
def _occ_add(
    pos: np.int32,
    key: np.uint64,
    ht_key: np.ndarray,
    ht_cnt: np.ndarray,
    ht_head: np.ndarray,
    ht_stamp: np.ndarray,
    ht_used: np.int64,
    occ_prev: np.ndarray,
    occ_next: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int64, np.int64]:
    if ht_used * 10 >= len(ht_key) * 6:
        ht_key, ht_cnt, ht_head, ht_stamp, ht_used = _ht_rehash(
            ht_key, ht_cnt, ht_head, ht_stamp
        )
    mask = np.uint64(len(ht_key) - 1)
    slot = _hash_key(key, mask)
    while True:
        k = ht_key[slot]
        if k == key:
            break
        if k == _EMPTY_KEY:
            ht_key[slot] = key
            ht_cnt[slot] = 0
            ht_head[slot] = -1
            ht_stamp[slot] = 0
            ht_used += 1
            break
        slot = (slot + 1) & np.int64(mask)
    old_head = ht_head[slot]
    occ_prev[pos] = -1
    occ_next[pos] = old_head
    if old_head != -1:
        occ_prev[old_head] = pos
    ht_head[slot] = pos
    ht_cnt[slot] += 1
    return ht_key, ht_cnt, ht_head, ht_stamp, ht_used, slot


@numba.njit(cache=True)
def _touched_append(
    arr: np.ndarray, length: np.int64, val: np.uint64
) -> tuple[np.ndarray, np.int64]:
    if length >= len(arr):
        na = np.empty(len(arr) * 2, dtype=np.uint64)
        na[: len(arr)] = arr
        arr = na
    arr[length] = val
    return arr, length + 1


@numba.njit(cache=True)
def _bpe_train_numba(raw_u8: np.ndarray, num_merges: np.int32) -> np.ndarray:
    """Exact greedy BPE training on raw bytes with deterministic (-count, a, b) tie-break."""
    n = len(raw_u8)
    out = np.empty((num_merges, 2), dtype=np.int32)
    if n < 2 or num_merges <= 0:
        return out[:0]

    tok = raw_u8.astype(np.int32)
    prev = np.arange(-1, n - 1, dtype=np.int32)
    nxt = np.arange(1, n + 1, dtype=np.int32)
    nxt[n - 1] = -1

    occ_prev = np.full(n, -1, dtype=np.int32)
    occ_next = np.full(n, -1, dtype=np.int32)

    init_cap = np.int64(131072)
    while init_cap < min(n * 2, 1048576):
        init_cap *= 2
    ht_key = np.full(init_cap, _EMPTY_KEY, dtype=np.uint64)
    ht_cnt = np.zeros(init_cap, dtype=np.int32)
    ht_head = np.full(init_cap, -1, dtype=np.int32)
    ht_stamp = np.zeros(init_cap, dtype=np.int32)
    ht_used = np.int64(0)

    # Initial adjacent pair population (0..n-2).
    for i in range(n - 1):
        key = _pack_pair(tok[i], tok[i + 1])
        ht_key, ht_cnt, ht_head, ht_stamp, ht_used, _ = _occ_add(
            np.int32(i), key, ht_key, ht_cnt, ht_head, ht_stamp, ht_used, occ_prev, occ_next
        )

    heap_cap = max(np.int64(65536), ht_used * 2)
    h_cnt = np.empty(heap_cap, dtype=np.int32)
    h_a = np.empty(heap_cap, dtype=np.int32)
    h_b = np.empty(heap_cap, dtype=np.int32)
    h_len = np.int64(0)

    for s in range(len(ht_key)):
        k = ht_key[s]
        c = ht_cnt[s]
        if k != _EMPTY_KEY and c >= 2:
            a = np.int32(k >> np.uint64(32))
            b = np.int32(k & np.uint64(0xFFFFFFFF))
            h_cnt, h_a, h_b, h_len = _heap_push(h_cnt, h_a, h_b, h_len, c, a, b)

    touched = np.empty(65536, dtype=np.uint64)
    done = np.int32(0)
    while done < num_merges and h_len > 0:
        c, a, b, h_len = _heap_pop(h_cnt, h_a, h_b, h_len)
        win_key = _pack_pair(a, b)
        slot = _ht_find(win_key, ht_key)
        cur = ht_cnt[slot] if slot >= 0 else np.int32(0)
        if cur < 2:
            continue
        if cur != c:
            if cur < c:
                h_cnt, h_a, h_b, h_len = _heap_push(h_cnt, h_a, h_b, h_len, cur, a, b)
            continue

        new_id = np.int32(256 + done)
        out[done, 0] = a
        out[done, 1] = b
        done += 1
        step_id = done
        n_touched = np.int64(0)

        # Merge every occurrence of (a, b). For a == b, walk left to run start for exact L-to-R.
        while True:
            slot = _ht_find(win_key, ht_key)
            if slot < 0:
                break
            pos = ht_head[slot]
            if pos == -1:
                break

            if a == b:
                while prev[pos] != -1 and tok[prev[pos]] == a:
                    pos = prev[pos]
                while pos != -1 and tok[pos] == a:
                    j = nxt[pos]
                    if j == -1 or tok[j] != a:
                        break
                    L = prev[pos]
                    R = nxt[j]
                    if L != -1:
                        _occ_remove(
                            L, _pack_pair(tok[L], a), ht_key, ht_cnt, ht_head, occ_prev, occ_next
                        )
                    _occ_remove(pos, win_key, ht_key, ht_cnt, ht_head, occ_prev, occ_next)
                    if R != -1:
                        _occ_remove(
                            j, _pack_pair(a, tok[R]), ht_key, ht_cnt, ht_head, occ_prev, occ_next
                        )

                    tok[pos] = new_id
                    tok[j] = -1
                    nxt[pos] = R
                    if R != -1:
                        prev[R] = pos
                    prev[j] = -1
                    nxt[j] = -1

                    if L != -1:
                        kL = _pack_pair(tok[L], new_id)
                        ht_key, ht_cnt, ht_head, ht_stamp, ht_used, sL = _occ_add(
                            L, kL, ht_key, ht_cnt, ht_head, ht_stamp, ht_used, occ_prev, occ_next
                        )
                        if ht_stamp[sL] != step_id:
                            ht_stamp[sL] = step_id
                            touched, n_touched = _touched_append(touched, n_touched, kL)
                    if R != -1:
                        kR = _pack_pair(new_id, tok[R])
                        ht_key, ht_cnt, ht_head, ht_stamp, ht_used, sR = _occ_add(
                            pos, kR, ht_key, ht_cnt, ht_head, ht_stamp, ht_used, occ_prev, occ_next
                        )
                        if ht_stamp[sR] != step_id:
                            ht_stamp[sR] = step_id
                            touched, n_touched = _touched_append(touched, n_touched, kR)
                    pos = R
            else:
                j = nxt[pos]
                L = prev[pos]
                R = nxt[j]
                if L != -1:
                    _occ_remove(
                        L, _pack_pair(tok[L], a), ht_key, ht_cnt, ht_head, occ_prev, occ_next
                    )
                _occ_remove(pos, win_key, ht_key, ht_cnt, ht_head, occ_prev, occ_next)
                if R != -1:
                    _occ_remove(
                        j, _pack_pair(b, tok[R]), ht_key, ht_cnt, ht_head, occ_prev, occ_next
                    )

                tok[pos] = new_id
                tok[j] = -1
                nxt[pos] = R
                if R != -1:
                    prev[R] = pos
                prev[j] = -1
                nxt[j] = -1

                if L != -1:
                    kL = _pack_pair(tok[L], new_id)
                    ht_key, ht_cnt, ht_head, ht_stamp, ht_used, sL = _occ_add(
                        L, kL, ht_key, ht_cnt, ht_head, ht_stamp, ht_used, occ_prev, occ_next
                    )
                    if ht_stamp[sL] != step_id:
                        ht_stamp[sL] = step_id
                        touched, n_touched = _touched_append(touched, n_touched, kL)
                if R != -1:
                    kR = _pack_pair(new_id, tok[R])
                    ht_key, ht_cnt, ht_head, ht_stamp, ht_used, sR = _occ_add(
                        pos, kR, ht_key, ht_cnt, ht_head, ht_stamp, ht_used, occ_prev, occ_next
                    )
                    if ht_stamp[sR] != step_id:
                        ht_stamp[sR] = step_id
                        touched, n_touched = _touched_append(touched, n_touched, kR)

        # Push each newly grown pair ONCE per merge step with its exact final count.
        for ti in range(n_touched):
            tk = touched[ti]
            ts = _ht_find(tk, ht_key)
            if ts >= 0:
                tc = ht_cnt[ts]
                if tc >= 2:
                    ta = np.int32(tk >> np.uint64(32))
                    tb = np.int32(tk & np.uint64(0xFFFFFFFF))
                    h_cnt, h_a, h_b, h_len = _heap_push(h_cnt, h_a, h_b, h_len, tc, ta, tb)

    return out[:done]


@numba.njit(cache=True)
def _build_rank_table(merges_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(merges_arr)
    cap = np.int64(1024)
    while cap < m * 4:
        cap *= 2
    r_key = np.full(cap, _EMPTY_KEY, dtype=np.uint64)
    r_val = np.full(cap, -1, dtype=np.int32)
    mask = np.uint64(cap - 1)
    for rank in range(m):
        k = _pack_pair(merges_arr[rank, 0], merges_arr[rank, 1])
        slot = _hash_key(k, mask)
        while r_key[slot] != _EMPTY_KEY:
            slot = (slot + 1) & np.int64(mask)
        r_key[slot] = k
        r_val[slot] = np.int32(rank)
    return r_key, r_val


@numba.njit(cache=True)
def _lookup_rank(a: np.int32, b: np.int32, r_key: np.ndarray, r_val: np.ndarray) -> np.int32:
    k = _pack_pair(a, b)
    mask = np.uint64(len(r_key) - 1)
    slot = _hash_key(k, mask)
    while True:
        rk = r_key[slot]
        if rk == k:
            return r_val[slot]
        if rk == _EMPTY_KEY:
            return np.int32(-1)
        slot = (slot + 1) & np.int64(mask)


@numba.njit(cache=True)
def _minheap_push(heap: np.ndarray, h_len: np.int64, val: np.uint64) -> tuple[np.ndarray, np.int64]:
    cap = len(heap)
    if h_len >= cap:
        nh = np.empty(cap * 2, dtype=np.uint64)
        nh[:cap] = heap
        heap = nh
    idx = h_len
    h_len += 1
    while idx > 0:
        parent = (idx - 1) >> 1
        if val < heap[parent]:
            heap[idx] = heap[parent]
            idx = parent
        else:
            break
    heap[idx] = val
    return heap, h_len


@numba.njit(cache=True)
def _minheap_pop(heap: np.ndarray, h_len: np.int64) -> tuple[np.uint64, np.int64]:
    top = heap[0]
    h_len -= 1
    if h_len > 0:
        val = heap[h_len]
        idx = np.int64(0)
        while True:
            left = (idx << 1) + 1
            if left >= h_len:
                break
            right = left + 1
            best = left
            if right < h_len and heap[right] < heap[left]:
                best = right
            if heap[best] < val:
                heap[idx] = heap[best]
                idx = best
            else:
                break
        heap[idx] = val
    return top, h_len


@numba.njit(cache=True)
def _bpe_encode_numba(
    raw_u8: np.ndarray, r_key: np.ndarray, r_val: np.ndarray
) -> np.ndarray:
    """Exact rank-order left-to-right BPE encoding in O(N log N)."""
    n = len(raw_u8)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        out = np.empty(1, dtype=np.int32)
        out[0] = np.int32(raw_u8[0])
        return out

    tok = raw_u8.astype(np.int32)
    prev = np.arange(-1, n - 1, dtype=np.int32)
    nxt = np.arange(1, n + 1, dtype=np.int32)
    nxt[n - 1] = -1

    heap = np.empty(max(np.int64(64), np.int64(n)), dtype=np.uint64)
    h_len = np.int64(0)

    for i in range(n - 1):
        rank = _lookup_rank(tok[i], tok[i + 1], r_key, r_val)
        if rank >= 0:
            entry = (np.uint64(np.uint32(rank)) << np.uint64(32)) | np.uint64(np.uint32(i))
            heap, h_len = _minheap_push(heap, h_len, entry)

    alive = n
    while h_len > 0:
        entry, h_len = _minheap_pop(heap, h_len)
        rank = np.int32(entry >> np.uint64(32))
        i = np.int32(entry & np.uint64(0xFFFFFFFF))
        ti = tok[i]
        if ti < 0:
            continue
        j = nxt[i]
        if j == -1:
            continue
        tj = tok[j]
        if _lookup_rank(ti, tj, r_key, r_val) != rank:
            continue

        # Merge (i, j) -> 256 + rank
        new_id = np.int32(256 + rank)
        tok[i] = new_id
        tok[j] = -1
        k = nxt[j]
        nxt[i] = k
        if k != -1:
            prev[k] = i
        alive -= 1

        p = prev[i]
        if p != -1:
            rp = _lookup_rank(tok[p], new_id, r_key, r_val)
            if rp >= 0:
                e_left = (np.uint64(np.uint32(rp)) << np.uint64(32)) | np.uint64(np.uint32(p))
                heap, h_len = _minheap_push(heap, h_len, e_left)
        if k != -1:
            rk = _lookup_rank(new_id, tok[k], r_key, r_val)
            if rk >= 0:
                e_right = (np.uint64(np.uint32(rk)) << np.uint64(32)) | np.uint64(np.uint32(i))
                heap, h_len = _minheap_push(heap, h_len, e_right)

    out = np.empty(alive, dtype=np.int32)
    idx = np.int32(0)
    pos = np.int32(0)
    while pos != -1:
        out[idx] = tok[pos]
        idx += 1
        pos = nxt[pos]
    return out


class ByteBPE:
    """Deterministic lossless byte-level BPE tokenizer (base alphabet = 256 raw bytes)."""

    def __init__(self, merges: Sequence[tuple[int, int]]) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            if not (0 <= a < len(self.vocab) and 0 <= b < len(self.vocab)):
                raise ValueError(f"Invalid merge pair ({a}, {b}) at vocab len {len(self.vocab)}")
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.vocab_size: int = len(self.vocab)
        self._lengths: np.ndarray = np.array([len(v) for v in self.vocab], dtype=np.int32)
        if self.merges:
            merges_arr = np.asarray(self.merges, dtype=np.int32)
            self._r_key, self._r_val = _build_rank_table(merges_arr)
        else:
            self._r_key = np.full(16, _EMPTY_KEY, dtype=np.uint64)
            self._r_val = np.full(16, -1, dtype=np.int32)

    @staticmethod
    def _stratified_train_slice(
        data: bytes | bytearray | memoryview,
        max_train_bytes: int,
        n_chunks: int = 64,
    ) -> bytes:
        """Deterministically extract `n_chunks` equal-spaced contiguous chunks summing to <= max_train_bytes."""
        total = len(data)
        if total <= max_train_bytes:
            return bytes(data)
        mv = memoryview(data)
        if n_chunks <= 1 or max_train_bytes < n_chunks:
            return bytes(mv[:max_train_bytes])
        chunk = max_train_bytes // n_chunks
        span = total - chunk
        denom = n_chunks - 1
        parts = [
            mv[(k * span) // denom : (k * span) // denom + chunk]
            for k in range(n_chunks)
        ]
        return b"".join(parts)

    @classmethod
    def train(
        cls,
        data: bytes,
        vocab_size: int = 16384,
        *,
        max_train_bytes: int = 67_108_864,
    ) -> ByteBPE:
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")
        if max_train_bytes <= 0:
            raise ValueError(f"max_train_bytes must be > 0, got {max_train_bytes}")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like data, got {type(data).__name__}")
        if len(data) > max_train_bytes:
            train_buf: bytes | bytearray | memoryview = cls._stratified_train_slice(
                data, max_train_bytes=int(max_train_bytes), n_chunks=64
            )
        else:
            train_buf = data
        raw_u8 = np.frombuffer(train_buf, dtype=np.uint8)
        num_merges = np.int32(vocab_size - 256)
        if num_merges == 0 or len(raw_u8) < 2:
            return cls([])
        merges_arr = _bpe_train_numba(raw_u8, num_merges)
        merges = [(int(merges_arr[i, 0]), int(merges_arr[i, 1])) for i in range(len(merges_arr))]
        return cls(merges)

    def encode(self, data: bytes) -> np.ndarray:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like data, got {type(data).__name__}")
        raw_u8 = np.frombuffer(data, dtype=np.uint8)
        if len(raw_u8) == 0:
            return np.empty(0, dtype=np.int32)
        if not self.merges:
            return raw_u8.astype(np.int32)
        return _bpe_encode_numba(raw_u8, self._r_key, self._r_val)

    def encode_docs(self, docs: Sequence[bytes]) -> list[np.ndarray]:
        return [self.encode(d) for d in docs]

    def decode(self, tokens: np.ndarray | Iterable[int]) -> bytes:
        vocab = self.vocab
        if isinstance(tokens, np.ndarray):
            return b"".join(vocab[int(t)] for t in tokens.tolist())
        return b"".join(vocab[int(t)] for t in tokens)

    def token_byte_lengths(self) -> np.ndarray:
        return self._lengths.copy()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }
        p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteBPE:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported ByteBPE file version: {payload.get('version')}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        bpe = cls(merges)
        if bpe.vocab_size != int(payload["vocab_size"]):
            raise ValueError("Corrupt ByteBPE file: vocab_size mismatch")
        return bpe
