"""M2: Compositional Sparse LM — Exchange Class Hierarchy, Model-M, SNM Skip-grams, Triggers & CountGatedPoE.

Strict Tier 0 (zero gradients, zero backprop, zero SGD):
- `ClassHierarchy`: Deterministic SPPMI-SVD initialized, Martin-Liermann-Ney bigram-MI
  exchange clustering in Numba (K in {64, 256, 1024} full / {16, 32, 64} smoke; O(I*V*K)).
- `extract_context_feature_ids_doc` / `extract_context_feature_ids_step`: Shared 18-slot
  strictly causal collision-free int64 context feature extractor reused by M3 and M5a.
- `ModelMPredictor`: Exact factored class n-grams P(c_t|c_{t-5..t-1}, w_{t-2..t-1}) *
  P(w_t|c_t, c_{t-3..t-1}, w_{t-2..t-1}) via exact radix-sorted Modified KN (sum == 1.0).
- `SNMSkipPredictor`: Exact CSR lag-banded skip-bigrams (2..64, fixed-point int32 sliding
  windows -> 0.0 ULP drift), 5 gap-1/2 skip-trigrams, and 4 mixed word x c_mid skip-trigrams.
- `TriggerPredictor`: Causal long-range lexical triggers (1..512 tokens, top-128 positive-PMI
  associative followers weighted by IDF, deterministic periodic-rescale 2-timescale decay).
- `CountGatedPoE`: 4-bin context-confidence log-linear combiner enforcing the global <= 30
  Powell scalar budget across M1..M4 (supports both NumPy CPU fp64 and PyTorch CUDA fp32).
- `CompositionalSparsePredictor`: Full M1 + M2 (`s2_b_sparse`) Predictor (<= 18 cumulative scalars).
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numba
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

from .cache_kn6 import (
    ArticleCacheConfig,
    ArticleCachePredictor,
    _dispatch_nogil_chunks,
    _get_worker_count,
)
from .kn5 import (
    _bsearch_u64,
    _build_order1_numba,
    _build_order_n_numba,
    _compute_discounts,
    _radix_pass,
)

F_ACTIVE: int = 18
FEATURE_MAX_LAG: int = 12
GLOBAL_TIER0_SCALAR_CAP: int = 30

# Fixed-point scale for drift-free int32 sliding-window accumulators (2^16)
_FP_SCALE: float = 65536.0
_INV_FP_SCALE: float = 1.0 / 65536.0


# ---------------------------------------------------------------------------
# 1. ClassHierarchy: Deterministic SPPMI-SVD + Numba Martin-Liermann-Ney Exchange
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _build_bigram_csr_numba(
    seq: np.ndarray, vocab_size: np.int32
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
    """Exact bigram CSR (succ, pred, own, uni) strictly within documents (bos = vocab_size)."""
    bos = np.uint16(vocab_size)
    n_seq = len(seq)
    uni = np.zeros(vocab_size, dtype=np.int64)
    for i in range(n_seq):
        v = seq[i]
        if v != bos:
            uni[v] += 1

    # Count valid bigrams (a != bos and b != bos)
    m = np.int32(0)
    for i in range(n_seq - 1):
        if seq[i] != bos and seq[i + 1] != bos:
            m += 1

    own = np.zeros(vocab_size, dtype=np.int64)
    if m == 0:
        z_off = np.zeros(vocab_size + 1, dtype=np.int32)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i64 = np.empty(0, dtype=np.int64)
        return z_off, empty_i32, empty_i64, z_off.copy(), empty_i32.copy(), empty_i64.copy(), own, uni

    idx = np.empty(m, dtype=np.int32)
    tmp = np.empty(m, dtype=np.int32)
    j = np.int32(0)
    for i in range(n_seq - 1):
        if seq[i] != bos and seq[i + 1] != bos:
            idx[j] = np.int32(i)
            j += 1

    # Radix sort by (a, b)
    _radix_pass(idx, tmp, seq, np.int32(1), vocab_size)
    _radix_pass(tmp, idx, seq, np.int32(0), vocab_size)

    # Count unique off-diagonal pairs and collect own[a]
    n_off = np.int32(0)
    succ_deg = np.zeros(vocab_size, dtype=np.int32)
    pred_deg = np.zeros(vocab_size, dtype=np.int32)
    k = np.int32(0)
    while k < m:
        p0 = idx[k]
        a = seq[p0]
        b = seq[p0 + 1]
        cnt = np.int64(1)
        k += 1
        while k < m and seq[idx[k]] == a and seq[idx[k] + 1] == b:
            cnt += 1
            k += 1
        if a == b:
            own[a] = cnt
        else:
            n_off += 1
            succ_deg[a] += 1
            pred_deg[b] += 1

    succ_off = np.zeros(vocab_size + 1, dtype=np.int32)
    pred_off = np.zeros(vocab_size + 1, dtype=np.int32)
    for v in range(vocab_size):
        succ_off[v + 1] = succ_off[v] + succ_deg[v]
        pred_off[v + 1] = pred_off[v] + pred_deg[v]

    succ_tok = np.empty(n_off, dtype=np.int32)
    succ_cnt = np.empty(n_off, dtype=np.int64)
    pred_tok = np.empty(n_off, dtype=np.int32)
    pred_cnt = np.empty(n_off, dtype=np.int64)
    s_cur = succ_off[:-1].copy()
    p_cur = pred_off[:-1].copy()

    k = np.int32(0)
    while k < m:
        p0 = idx[k]
        a = seq[p0]
        b = seq[p0 + 1]
        cnt = np.int64(1)
        k += 1
        while k < m and seq[idx[k]] == a and seq[idx[k] + 1] == b:
            cnt += 1
            k += 1
        if a != b:
            si = s_cur[a]
            succ_tok[si] = np.int32(b)
            succ_cnt[si] = cnt
            s_cur[a] = si + 1

            pi = p_cur[b]
            pred_tok[pi] = np.int32(a)
            pred_cnt[pi] = cnt
            p_cur[b] = pi + 1

    return succ_off, succ_tok, succ_cnt, pred_off, pred_tok, pred_cnt, own, uni


@numba.njit(cache=True)
def _xlx(x: np.int64, lut: np.ndarray) -> float:
    if x <= 0:
        return 0.0
    if x < len(lut):
        return lut[x]
    xf = float(x)
    return xf * math.log(xf)


@numba.njit(parallel=True, cache=True)
def _eval_exchange_gains_par(
    K: np.int32,
    nn: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    right: np.ndarray,
    left: np.ndarray,
    live: np.ndarray,
    n_live: np.int32,
    own_w: np.int64,
    r_tot: np.int64,
    l_tot: np.int64,
    lut: np.ndarray,
    gains: np.ndarray,
) -> None:
    for b in numba.prange(K):
        row_b = b * K
        g = 0.0
        for li in range(n_live):
            d = live[li]
            if d != b:
                rd = right[d]
                if rd != 0:
                    cur = nn[row_b + d]
                    g += _xlx(cur + rd, lut) - _xlx(cur, lut)
                ld = left[d]
                if ld != 0:
                    cur = nn[d * K + b]
                    g += _xlx(cur + ld, lut) - _xlx(cur, lut)
        diag_add = right[b] + left[b] + own_w
        if diag_add != 0:
            cur_bb = nn[row_b + b]
            g += _xlx(cur_bb + diag_add, lut) - _xlx(cur_bb, lut)
        if r_tot != 0:
            g -= _xlx(n1[b] + r_tot, lut) - _xlx(n1[b], lut)
        if l_tot != 0:
            g -= _xlx(n2[b] + l_tot, lut) - _xlx(n2[b], lut)
        gains[b] = g


@numba.njit(cache=True)
def _exchange_cluster_numba(
    init_cls: np.ndarray,
    K: np.int32,
    succ_off: np.ndarray,
    succ_tok: np.ndarray,
    succ_cnt: np.ndarray,
    pred_off: np.ndarray,
    pred_tok: np.ndarray,
    pred_cnt: np.ndarray,
    own: np.ndarray,
    n_iters: np.int32,
    lut: np.ndarray,
) -> np.ndarray:
    """Exact Martin-Liermann-Ney bigram-MI greedy exchange clustering in fixed ascending order."""
    V = len(init_cls)
    cls = init_cls.copy()
    cls_size = np.zeros(K, dtype=np.int32)
    for w in range(V):
        cls_size[cls[w]] += 1

    nn = np.zeros(K * K, dtype=np.int64)
    n1 = np.zeros(K, dtype=np.int64)
    n2 = np.zeros(K, dtype=np.int64)
    for w in range(V):
        cw = cls[w]
        for ei in range(succ_off[w], succ_off[w + 1]):
            cv = cls[succ_tok[ei]]
            c = succ_cnt[ei]
            nn[cw * K + cv] += c
            n1[cw] += c
            n2[cv] += c
        ow = own[w]
        if ow > 0:
            nn[cw * K + cw] += ow
            n1[cw] += ow
            n2[cw] += ow

    right = np.zeros(K, dtype=np.int64)
    left = np.zeros(K, dtype=np.int64)
    live = np.empty(K, dtype=np.int32)
    gains = np.empty(K, dtype=np.float64)
    use_par = K >= 256

    for _it in range(n_iters):
        moved = np.int32(0)
        for w in range(V):
            a = cls[w]
            # Never empty a singleton class (preserves non-empty mid_members for M5a)
            if cls_size[a] <= 1:
                continue
            s0 = succ_off[w]
            s1 = succ_off[w + 1]
            p0 = pred_off[w]
            p1 = pred_off[w + 1]
            ow = own[w]
            if s0 == s1 and p0 == p1 and ow == 0:
                continue

            # Gather right/left class counts and compact live classes
            r_tot = ow
            l_tot = ow
            n_live = np.int32(0)
            for ei in range(s0, s1):
                cv = cls[succ_tok[ei]]
                c = succ_cnt[ei]
                if right[cv] == 0 and left[cv] == 0:
                    live[n_live] = cv
                    n_live += 1
                right[cv] += c
                r_tot += c
            for ei in range(p0, p1):
                cu = cls[pred_tok[ei]]
                c = pred_cnt[ei]
                if right[cu] == 0 and left[cu] == 0:
                    live[n_live] = cu
                    n_live += 1
                left[cu] += c
                l_tot += c

            # Remove w from class a
            row_a = a * K
            for li in range(n_live):
                d = live[li]
                rd = right[d]
                ld = left[d]
                if rd != 0:
                    nn[row_a + d] -= rd
                if ld != 0:
                    nn[d * K + a] -= ld
            if ow != 0:
                nn[row_a + a] -= ow
            n1[a] -= r_tot
            n2[a] -= l_tot

            # Evaluate gain for every candidate class b in 0..K-1
            if use_par and n_live >= 12:
                _eval_exchange_gains_par(
                    K, nn, n1, n2, right, left, live, n_live, ow, r_tot, l_tot, lut, gains
                )
            else:
                for b in range(K):
                    row_b = b * K
                    g = 0.0
                    for li in range(n_live):
                        d = live[li]
                        if d != b:
                            rd = right[d]
                            if rd != 0:
                                cur = nn[row_b + d]
                                g += _xlx(cur + rd, lut) - _xlx(cur, lut)
                            ld = left[d]
                            if ld != 0:
                                cur = nn[d * K + b]
                                g += _xlx(cur + ld, lut) - _xlx(cur, lut)
                    diag_add = right[b] + left[b] + ow
                    if diag_add != 0:
                        cur_bb = nn[row_b + b]
                        g += _xlx(cur_bb + diag_add, lut) - _xlx(cur_bb, lut)
                    if r_tot != 0:
                        g -= _xlx(n1[b] + r_tot, lut) - _xlx(n1[b], lut)
                    if l_tot != 0:
                        g -= _xlx(n2[b] + l_tot, lut) - _xlx(n2[b], lut)
                    gains[b] = g

            # Deterministic argmax: original class a wins ties within 1e-9
            best_b = a
            best_g = gains[a]
            for b in range(K):
                gb = gains[b]
                if gb > best_g + 1e-9:
                    best_g = gb
                    best_b = np.int32(b)

            # Insert w into best_b
            row_best = best_b * K
            for li in range(n_live):
                d = live[li]
                rd = right[d]
                ld = left[d]
                if rd != 0:
                    nn[row_best + d] += rd
                    right[d] = 0
                if ld != 0:
                    nn[d * K + best_b] += ld
                    left[d] = 0
            if ow != 0:
                nn[row_best + best_b] += ow
            n1[best_b] += r_tot
            n2[best_b] += l_tot

            if best_b != a:
                cls[w] = best_b
                cls_size[a] -= 1
                cls_size[best_b] += 1
                moved += 1

        if moved == 0:
            break
    return cls


def _sppmi_svd_init_embeddings(
    vocab_size: int,
    succ_off: np.ndarray,
    succ_tok: np.ndarray,
    succ_cnt: np.ndarray,
    own: np.ndarray,
    rank: int,
    seed: int,
) -> np.ndarray:
    """Deterministic fast SPPMI randomized SVD embeddings (V, rank) for exchange initialization."""
    r = min(rank, max(2, vocab_size - 1))
    # Build sparse bigram count matrix (including diagonal own[w])
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    if len(succ_tok) > 0:
        row_idx = np.repeat(np.arange(vocab_size, dtype=np.int32), np.diff(succ_off))
        rows_list.append(row_idx)
        cols_list.append(succ_tok.astype(np.int32))
        vals_list.append(succ_cnt.astype(np.float64))
    nz_own = np.nonzero(own > 0)[0].astype(np.int32)
    if len(nz_own) > 0:
        rows_list.append(nz_own)
        cols_list.append(nz_own)
        vals_list.append(own[nz_own].astype(np.float64))

    if not rows_list:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((vocab_size, r)).astype(np.float64)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    total = float(vals.sum())
    c_row = np.bincount(rows, weights=vals, minlength=vocab_size)
    c_col = np.bincount(cols, weights=vals, minlength=vocab_size)

    denom = np.maximum(c_row[rows] * c_col[cols], 1.0)
    sppmi = np.maximum(0.0, np.log((vals * total) / denom) - math.log(2.0))
    keep = sppmi > 0.0
    if not np.any(keep):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((vocab_size, r)).astype(np.float64)

    mat = sp.csr_matrix((sppmi[keep], (rows[keep], cols[keep])), shape=(vocab_size, vocab_size))
    sym = mat + mat.T  # Symmetrized directional context co-occurrence

    # Deterministic subspace iteration (fixed seed, canonical sign)
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((vocab_size, r + 4)).astype(np.float64)
    q, _ = np.linalg.qr(q, mode="reduced")
    for _ in range(4):
        z = sym @ q
        q, _ = np.linalg.qr(z, mode="reduced")
    b_mat = q.T @ (sym @ q)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (b_mat + b_mat.T))
    order = np.argsort(-np.abs(eigvals))[:r]
    emb = q @ eigvecs[:, order]
    # Canonical sign fix: largest-magnitude coordinate positive per column
    for c in range(emb.shape[1]):
        idx_max = int(np.argmax(np.abs(emb[:, c])))
        if emb[idx_max, c] < 0.0:
            emb[:, c] = -emb[:, c]
    return emb


def _recursive_spectral_partition(emb: np.ndarray, uni: np.ndarray, k: int) -> np.ndarray:
    """Deterministic balanced recursive partition of V tokens into exactly K non-empty classes."""
    v = emb.shape[0]
    k_eff = min(k, v)
    groups: list[np.ndarray] = [np.arange(v, dtype=np.int32)]
    depth = 0
    while len(groups) < k_eff:
        # Split the largest group (tie-break by earliest index)
        split_i = max(range(len(groups)), key=lambda i: (len(groups[i]), -i))
        grp = groups[split_i]
        if len(grp) <= 1:
            break
        col = depth % emb.shape[1]
        # Deterministic sort by (embedding coord, -unigram count, token id)
        keys = np.lexsort((grp, -uni[grp], emb[grp, col]))
        grp_sorted = grp[keys]
        mid = len(grp_sorted) // 2
        groups[split_i] = grp_sorted[:mid]
        groups.append(grp_sorted[mid:])
        depth += 1

    cls = np.zeros(v, dtype=np.int32)
    for cid, grp in enumerate(groups):
        cls[grp] = cid
    return cls


class ClassHierarchy:
    """Multi-granularity token class hierarchy learned by deterministic exchange clustering."""

    def __init__(self, vocab_size: int, k_levels: Sequence[int], tok_to_c: dict[int, np.ndarray]) -> None:
        self.vocab_size: int = int(vocab_size)
        self.k_levels: tuple[int, ...] = tuple(sorted(int(k) for k in k_levels))
        self.tok_to_c: dict[int, np.ndarray] = {
            int(k): np.ascontiguousarray(v, dtype=np.int32) for k, v in tok_to_c.items()
        }
        self.mid_k: int = self.k_levels[len(self.k_levels) // 2]
        self.tok_to_c_mid: np.ndarray = self.tok_to_c[self.mid_k]

        members: list[np.ndarray] = []
        local_idx = np.zeros(self.vocab_size, dtype=np.int32)
        sizes = np.zeros(self.mid_k, dtype=np.int32)
        for c in range(self.mid_k):
            m = np.nonzero(self.tok_to_c_mid == c)[0].astype(np.int32)
            members.append(m)
            sizes[c] = len(m)
            local_idx[m] = np.arange(len(m), dtype=np.int32)
        self.mid_members: list[np.ndarray] = members
        self.mid_local_idx: np.ndarray = local_idx
        self.mid_sizes: np.ndarray = sizes

        # Convenience aliases matching
        self.tok_to_c64: np.ndarray = self.tok_to_c.get(64, self.tok_to_c[self.k_levels[0]])
        self.tok_to_c256: np.ndarray = self.tok_to_c.get(256, self.tok_to_c_mid)
        self.tok_to_c1024: np.ndarray = self.tok_to_c.get(1024, self.tok_to_c[self.k_levels[-1]])
        self.c256_members: list[np.ndarray] = self.mid_members
        self.c256_local_idx: np.ndarray = self.mid_local_idx

    @classmethod
    def fit(
        cls,
        fit_docs: Sequence[np.ndarray],
        vocab_size: int,
        *,
        k_levels: Sequence[int] = (64, 256, 1024),
        n_iters: int = 5,
        seed: int = 20261123,
    ) -> ClassHierarchy:
        if not (2 <= vocab_size < 65535):
            raise ValueError(f"vocab_size must be in [2, 65534], got {vocab_size}")
        levels = tuple(sorted(min(int(k), vocab_size) for k in k_levels))
        bos = np.uint16(vocab_size)
        total_len = sum(len(d) + 1 for d in fit_docs) + 1
        seq = np.empty(total_len, dtype=np.uint16)
        pos = 0
        for d in fit_docs:
            arr = np.asarray(d, dtype=np.int32)
            seq[pos] = bos
            pos += 1
            if len(arr) > 0:
                seq[pos : pos + len(arr)] = arr.astype(np.uint16)
                pos += len(arr)
        seq[pos] = bos

        succ_off, succ_tok, succ_cnt, pred_off, pred_tok, pred_cnt, own, uni = (
            _build_bigram_csr_numba(seq, np.int32(vocab_size))
        )
        del seq
        gc.collect()
        emb = _sppmi_svd_init_embeddings(
            vocab_size, succ_off, succ_tok, succ_cnt, own, rank=16, seed=seed
        )

        # Precompute x ln x LUT up to 131072
        xs = np.arange(131072, dtype=np.float64)
        lut = np.zeros(131072, dtype=np.float64)
        lut[1:] = xs[1:] * np.log(xs[1:])

        tok_to_c: dict[int, np.ndarray] = {}
        for k in levels:
            init_c = _recursive_spectral_partition(emb, uni, k)
            refined = _exchange_cluster_numba(
                init_c,
                np.int32(k),
                succ_off, succ_tok, succ_cnt,
                pred_off, pred_tok, pred_cnt,
                own,
                np.int32(n_iters),
                lut,
            )
            tok_to_c[k] = refined

        return cls(vocab_size=vocab_size, k_levels=levels, tok_to_c=tok_to_c)


# ---------------------------------------------------------------------------
# 2. Shared 18-Slot Strictly Causal Context Feature Extractor (M2, M3, M5a)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _pack_feat_1(tpl: np.int64, a: np.int32) -> np.int64:
    return (tpl << np.int64(56)) | np.int64(a)


@numba.njit(cache=True)
def _pack_feat_2(tpl: np.int64, a: np.int32, b: np.int32) -> np.int64:
    return (tpl << np.int64(56)) | (np.int64(a) << np.int64(16)) | np.int64(b)


@numba.njit(cache=True)
def _pack_feat_3(tpl: np.int64, a: np.int32, b: np.int32, c: np.int32) -> np.int64:
    return (
        (tpl << np.int64(56))
        | (np.int64(a) << np.int64(32))
        | (np.int64(b) << np.int64(16))
        | np.int64(c)
    )


@numba.njit(cache=True)
def _pack_cls_4(tpl: np.int64, a: np.int32, b: np.int32, c: np.int32, d: np.int32) -> np.int64:
    return (
        (tpl << np.int64(56))
        | (np.int64(a) << np.int64(36))
        | (np.int64(b) << np.int64(24))
        | (np.int64(c) << np.int64(12))
        | np.int64(d)
    )


@numba.njit(cache=True)
def _fill_18_slots(
    w1: np.int32,
    w2: np.int32,
    w3: np.int32,
    w4: np.int32,
    w6: np.int32,
    w12: np.int32,
    tok_to_c_mid: np.ndarray,
    out_row: np.ndarray,
) -> None:
    c1 = tok_to_c_mid[w1] if w1 >= 0 else np.int32(-1)
    c2 = tok_to_c_mid[w2] if w2 >= 0 else np.int32(-1)
    c3 = tok_to_c_mid[w3] if w3 >= 0 else np.int32(-1)
    c4 = tok_to_c_mid[w4] if w4 >= 0 else np.int32(-1)

    # 0..2: word 1/2/3-grams
    out_row[0] = _pack_feat_1(np.int64(0), w1) if w1 >= 0 else np.int64(-1)
    out_row[1] = _pack_feat_2(np.int64(1), w2, w1) if (w2 >= 0 and w1 >= 0) else np.int64(-1)
    out_row[2] = _pack_feat_3(np.int64(2), w3, w2, w1) if (w3 >= 0 and w2 >= 0 and w1 >= 0) else np.int64(-1)
    # 3..7: skip-bigrams at lags 2, 3, 4, 6, 12
    out_row[3] = _pack_feat_1(np.int64(3), w2) if w2 >= 0 else np.int64(-1)
    out_row[4] = _pack_feat_1(np.int64(4), w3) if w3 >= 0 else np.int64(-1)
    out_row[5] = _pack_feat_1(np.int64(5), w4) if w4 >= 0 else np.int64(-1)
    out_row[6] = _pack_feat_1(np.int64(6), w6) if w6 >= 0 else np.int64(-1)
    out_row[7] = _pack_feat_1(np.int64(7), w12) if w12 >= 0 else np.int64(-1)
    # 8..10: gap-1/2 skip-trigrams
    out_row[8] = _pack_feat_2(np.int64(8), w3, w1) if (w3 >= 0 and w1 >= 0) else np.int64(-1)
    out_row[9] = _pack_feat_2(np.int64(9), w4, w1) if (w4 >= 0 and w1 >= 0) else np.int64(-1)
    out_row[10] = _pack_feat_2(np.int64(10), w3, w2) if (w3 >= 0 and w2 >= 0) else np.int64(-1)
    # 11..13: mixed word x c_mid skip-trigrams
    out_row[11] = _pack_feat_2(np.int64(11), w2, c1) if (w2 >= 0 and c1 >= 0) else np.int64(-1)
    out_row[12] = _pack_feat_2(np.int64(12), c2, w1) if (c2 >= 0 and w1 >= 0) else np.int64(-1)
    out_row[13] = _pack_feat_2(np.int64(13), w3, c1) if (w3 >= 0 and c1 >= 0) else np.int64(-1)
    # 14..17: c_mid 1/2/3/4-grams
    out_row[14] = _pack_feat_1(np.int64(14), c1) if c1 >= 0 else np.int64(-1)
    out_row[15] = _pack_feat_2(np.int64(15), c2, c1) if (c2 >= 0 and c1 >= 0) else np.int64(-1)
    out_row[16] = _pack_feat_3(np.int64(16), c3, c2, c1) if (c3 >= 0 and c2 >= 0 and c1 >= 0) else np.int64(-1)
    out_row[17] = (
        _pack_cls_4(np.int64(17), c4, c3, c2, c1)
        if (c4 >= 0 and c3 >= 0 and c2 >= 0 and c1 >= 0)
        else np.int64(-1)
    )


@numba.njit(cache=True)
def _extract_features_doc_numba(doc_tokens: np.ndarray, tok_to_c_mid: np.ndarray) -> np.ndarray:
    n = len(doc_tokens)
    out = np.empty((n, F_ACTIVE), dtype=np.int64)
    for t in range(n):
        w1 = doc_tokens[t - 1] if t >= 1 else np.int32(-1)
        w2 = doc_tokens[t - 2] if t >= 2 else np.int32(-1)
        w3 = doc_tokens[t - 3] if t >= 3 else np.int32(-1)
        w4 = doc_tokens[t - 4] if t >= 4 else np.int32(-1)
        w6 = doc_tokens[t - 6] if t >= 6 else np.int32(-1)
        w12 = doc_tokens[t - 12] if t >= 12 else np.int32(-1)
        _fill_18_slots(w1, w2, w3, w4, w6, w12, tok_to_c_mid, out[t])
    return out


@numba.njit(cache=True)
def _extract_features_step_numba(
    tok_hist: np.ndarray, pos: np.ndarray, tok_to_c_mid: np.ndarray
) -> np.ndarray:
    B, W = tok_hist.shape
    out = np.empty((B, F_ACTIVE), dtype=np.int64)
    for b in range(B):
        t = pos[b]
        w1 = tok_hist[b, W - 1] if (t >= 1 and W >= 1) else np.int32(-1)
        w2 = tok_hist[b, W - 2] if (t >= 2 and W >= 2) else np.int32(-1)
        w3 = tok_hist[b, W - 3] if (t >= 3 and W >= 3) else np.int32(-1)
        w4 = tok_hist[b, W - 4] if (t >= 4 and W >= 4) else np.int32(-1)
        w6 = tok_hist[b, W - 6] if (t >= 6 and W >= 6) else np.int32(-1)
        w12 = tok_hist[b, W - 12] if (t >= 12 and W >= 12) else np.int32(-1)
        _fill_18_slots(w1, w2, w3, w4, w6, w12, tok_to_c_mid, out[b])
    return out


def extract_context_feature_ids_doc(
    doc_tokens: np.ndarray, classes: ClassHierarchy
) -> np.ndarray:
    """Return strictly causal int64 (N, 18) packed feature IDs using ONLY w_0..w_{t-1}."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    return _extract_features_doc_numba(toks, classes.tok_to_c_mid)


def extract_context_feature_ids_step(
    tok_hist: np.ndarray, pos: np.ndarray, classes: ClassHierarchy
) -> np.ndarray:
    """Streaming counterpart of extract_context_feature_ids_doc -> int64 (B, 18).

    `tok_hist` is right-aligned (B, W) int32 containing [w_{t-W}, ..., w_{t-1}] (-1 padded),
    and `pos` is (B,) int32 giving current step t (any lag > pos[b] emits -1).
    """
    h = np.ascontiguousarray(tok_hist, dtype=np.int32)
    p = np.ascontiguousarray(pos, dtype=np.int32)
    if h.ndim == 1:
        h = h[None, :]
    if p.ndim == 0:
        p = np.full(h.shape[0], int(p), dtype=np.int32)
    return _extract_features_step_numba(h, p, classes.tok_to_c_mid)


# ---------------------------------------------------------------------------
# 3. ModelMPredictor: Exact Factored Class N-grams (sum_w P_M == 1.0 exact)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _radix_sort_u16_idx(vals_u16: np.ndarray) -> np.ndarray:
    """Stable O(m + 65536) counting sort returning int32 permutation of uint16 array."""
    m = len(vals_u16)
    out = np.empty(m, dtype=np.int32)
    if m == 0:
        return out
    max_v = np.int32(0)
    for i in range(m):
        v = np.int32(vals_u16[i])
        if v > max_v:
            max_v = v
    nb = max_v + np.int32(1)
    counts = np.zeros(nb, dtype=np.int32)
    for i in range(m):
        counts[vals_u16[i]] += 1
    acc = np.int32(0)
    for b in range(nb):
        c = counts[b]
        counts[b] = acc
        acc += c
    for i in range(m):
        v = vals_u16[i]
        p = counts[v]
        out[p] = np.int32(i)
        counts[v] = p + np.int32(1)
    return out


@numba.njit(cache=True)
def _radix_pass_cls_idx(
    idx_in: np.ndarray,
    tmp_out: np.ndarray,
    tok_arr: np.ndarray,
    tok_to_c: np.ndarray,
) -> None:
    """One stable counting pass permuting idx_in -> tmp_out by tok_to_c[tok_arr[idx_in[i]]]."""
    m = len(idx_in)
    max_c = np.int32(0)
    for i in range(len(tok_to_c)):
        c = tok_to_c[i]
        if c > max_c:
            max_c = c
    nb = max_c + np.int32(1)
    counts = np.zeros(nb, dtype=np.int32)
    for i in range(m):
        counts[tok_to_c[tok_arr[idx_in[i]]]] += 1
    acc = np.int32(0)
    for b in range(nb):
        c = counts[b]
        counts[b] = acc
        acc += c
    for i in range(m):
        row = idx_in[i]
        c = tok_to_c[tok_arr[row]]
        p = counts[c]
        tmp_out[p] = row
        counts[c] = p + np.int32(1)


@numba.njit(cache=True)
def _radix_sort_u64_on_idx(idx_in: np.ndarray, keys_u64: np.ndarray) -> np.ndarray:
    """Stable multi-pass 16-bit LSD radix sort of int32 permutation by uint64 keys_u64.

    Runs only the active 16-bit limbs (1..4 passes) using O(m) int32 scratch.
    """
    m = len(idx_in)
    if m <= 1:
        return idx_in
    max_k = np.uint64(0)
    for i in range(m):
        kv = keys_u64[i]
        if kv > max_k:
            max_k = kv
    if max_k == np.uint64(0):
        return idx_in

    idx = idx_in
    tmp = np.empty(m, dtype=np.int32)
    counts = np.empty(65536, dtype=np.int32)
    mask = np.uint64(0xFFFF)

    for shift_i in range(4):
        shift = np.uint64(shift_i * 16)
        if (max_k >> shift) == np.uint64(0):
            break
        counts[:] = 0
        for i in range(m):
            b = np.int32((keys_u64[idx[i]] >> shift) & mask)
            counts[b] += 1
        acc = np.int32(0)
        for b in range(65536):
            c = counts[b]
            counts[b] = acc
            acc += c
        for i in range(m):
            row = idx[i]
            b = np.int32((keys_u64[row] >> shift) & mask)
            p = counts[b]
            tmp[p] = row
            counts[b] = p + np.int32(1)
        idx, tmp = tmp, idx
    return idx


@numba.njit(cache=True)
def _build_cond_kn_table_u64(
    ctx_keys_in: np.ndarray,
    targets_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generic collision-free exact Modified KN CSR table for (uint64 ctx -> uint16 target)."""
    m = len(ctx_keys_in)
    if m == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
        )

    # Exact stable lexicographic sort by (ctx_key, target) via 16-bit LSD radix sort
    perm_t = _radix_sort_u16_idx(targets_in)
    perm = _radix_sort_u64_on_idx(perm_t, ctx_keys_in)

    # Pass 1: count unique contexts and unique (ctx, target)
    num_ctx = np.int32(0)
    num_ent = np.int32(0)
    prev_c = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        ck = ctx_keys_in[perm[k]]
        tg = targets_in[perm[k]]
        if not has_prev or ck != prev_c:
            num_ctx += 1
            prev_c = ck
            has_prev = True
        num_ent += 1
        k += 1
        while k < m and ctx_keys_in[perm[k]] == ck and targets_in[perm[k]] == tg:
            k += 1

    out_k = np.empty(num_ctx, dtype=np.uint64)
    out_off = np.empty(num_ctx + 1, dtype=np.int32)
    out_g = np.empty(num_ctx, dtype=np.float64)
    out_t = np.empty(num_ent, dtype=np.uint16)
    ent_cnt = np.empty(num_ent, dtype=np.int32)

    n1 = np.int64(0)
    n2 = np.int64(0)
    n3 = np.int64(0)
    n4 = np.int64(0)
    ci = np.int32(-1)
    ei = np.int32(0)
    prev_c = np.uint64(0)
    has_prev = False
    k = np.int32(0)
    while k < m:
        ck = ctx_keys_in[perm[k]]
        tg = targets_in[perm[k]]
        if not has_prev or ck != prev_c:
            ci += 1
            out_k[ci] = ck
            out_off[ci] = ei
            prev_c = ck
            has_prev = True
        cnt = np.int32(1)
        k += 1
        while k < m and ctx_keys_in[perm[k]] == ck and targets_in[perm[k]] == tg:
            cnt += 1
            k += 1
        out_t[ei] = tg
        ent_cnt[ei] = cnt
        ei += 1
        if cnt == 1:
            n1 += 1
        elif cnt == 2:
            n2 += 1
        elif cnt == 3:
            n3 += 1
        elif cnt == 4:
            n4 += 1
    out_off[num_ctx] = ei

    d1, d2, d3 = _compute_discounts(n1, n2, n3, n4)
    out_a = np.empty(num_ent, dtype=np.float32)
    for c_i in range(num_ctx):
        s = out_off[c_i]
        e = out_off[c_i + 1]
        c_sum = np.int64(0)
        d_sum = 0.0
        for e_i in range(s, e):
            cnt = ent_cnt[e_i]
            c_sum += cnt
            d_sum += d1 if cnt == 1 else (d2 if cnt == 2 else d3)
        inv_c = 1.0 / float(c_sum)
        out_g[c_i] = d_sum * inv_c
        for e_i in range(s, e):
            cnt = ent_cnt[e_i]
            dc = d1 if cnt == 1 else (d2 if cnt == 2 else d3)
            out_a[e_i] = np.float32((float(cnt) - dc) * inv_c)

    return out_k, out_off, out_g, out_t, out_a


@numba.njit(cache=True)
def _build_within_class_kn_table_u64(
    hist_keys_in: np.ndarray,
    tok_targets_in: np.ndarray,
    tok_to_c: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Exact within-class Modified KN CSR grouped by history h alone (O(1) binary search per step).

    For each unique history h, stores:
      - w_off[hi]:w_off[hi+1] -> (w_tok, w_alpha) normalized strictly within class(w)
      - c_off[hi]:c_off[hi+1] -> (c_id, c_gamma) backoff weight per class touched by h
    """
    m = len(hist_keys_in)
    if m == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
        )

    # Sort stably by (hist_key, class(w), w) via O(m) 16-bit LSD radix passes
    perm_w = _radix_sort_u16_idx(tok_targets_in)
    perm_cw = np.empty(m, dtype=np.int32)
    _radix_pass_cls_idx(perm_w, perm_cw, tok_targets_in, tok_to_c)
    perm = _radix_sort_u64_on_idx(perm_cw, hist_keys_in)

    # Pass 1: count unique histories, unique (h, c), unique (h, w)
    n_h = np.int32(0)
    n_hc = np.int32(0)
    n_hw = np.int32(0)
    prev_h = np.uint64(0)
    prev_c = np.int32(-1)
    has_prev = False
    k = np.int32(0)
    while k < m:
        hk = hist_keys_in[perm[k]]
        wt = tok_targets_in[perm[k]]
        ct = tok_to_c[wt]
        if not has_prev or hk != prev_h:
            n_h += 1
            n_hc += 1
            prev_h = hk
            prev_c = ct
            has_prev = True
        elif ct != prev_c:
            n_hc += 1
            prev_c = ct
        n_hw += 1
        k += 1
        while k < m and hist_keys_in[perm[k]] == hk and tok_targets_in[perm[k]] == wt:
            k += 1

    h_keys = np.empty(n_h, dtype=np.uint64)
    w_off = np.empty(n_h + 1, dtype=np.int32)
    c_off = np.empty(n_h + 1, dtype=np.int32)
    w_tok = np.empty(n_hw, dtype=np.uint16)
    w_cnt = np.empty(n_hw, dtype=np.int32)
    c_id = np.empty(n_hc, dtype=np.uint16)
    hc_w_off = np.empty(n_hc + 1, dtype=np.int32)

    n1 = np.int64(0)
    n2 = np.int64(0)
    n3 = np.int64(0)
    n4 = np.int64(0)
    hi = np.int32(-1)
    hci = np.int32(-1)
    wi = np.int32(0)
    prev_h = np.uint64(0)
    prev_c = np.int32(-1)
    has_prev = False
    k = np.int32(0)
    while k < m:
        hk = hist_keys_in[perm[k]]
        wt = tok_targets_in[perm[k]]
        ct = tok_to_c[wt]
        if not has_prev or hk != prev_h:
            hi += 1
            hci += 1
            h_keys[hi] = hk
            w_off[hi] = wi
            c_off[hi] = hci
            c_id[hci] = np.uint16(ct)
            hc_w_off[hci] = wi
            prev_h = hk
            prev_c = ct
            has_prev = True
        elif ct != prev_c:
            hci += 1
            c_id[hci] = np.uint16(ct)
            hc_w_off[hci] = wi
            prev_c = ct

        cnt = np.int32(1)
        k += 1
        while k < m and hist_keys_in[perm[k]] == hk and tok_targets_in[perm[k]] == wt:
            cnt += 1
            k += 1
        w_tok[wi] = wt
        w_cnt[wi] = cnt
        wi += 1
        if cnt == 1:
            n1 += 1
        elif cnt == 2:
            n2 += 1
        elif cnt == 3:
            n3 += 1
        elif cnt == 4:
            n4 += 1

    w_off[n_h] = wi
    c_off[n_h] = hci + 1
    hc_w_off[n_hc] = wi

    d1, d2, d3 = _compute_discounts(n1, n2, n3, n4)
    w_alpha = np.empty(n_hw, dtype=np.float32)
    c_gamma = np.empty(n_hc, dtype=np.float32)
    for ci in range(n_hc):
        s = hc_w_off[ci]
        e = hc_w_off[ci + 1]
        c_sum = np.int64(0)
        d_sum = 0.0
        for ei in range(s, e):
            cnt = w_cnt[ei]
            c_sum += cnt
            d_sum += d1 if cnt == 1 else (d2 if cnt == 2 else d3)
        inv_c = 1.0 / float(c_sum)
        c_gamma[ci] = np.float32(d_sum * inv_c)
        for ei in range(s, e):
            cnt = w_cnt[ei]
            dc = d1 if cnt == 1 else (d2 if cnt == 2 else d3)
            w_alpha[ei] = np.float32((float(cnt) - dc) * inv_c)

    return h_keys, w_off, w_tok, w_alpha, c_off, c_id, c_gamma


@numba.njit(cache=True)
def _build_class_kn6_order6(
    c_seq: np.ndarray, K: np.int32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order-6 Modified KN over class stream (K <= 1024 -> 5 classes fit in 55 bits <= uint64!)."""
    bos = np.uint16(K)
    n_seq = len(c_seq)
    limit = n_seq - 5
    if limit <= 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.float32),
        )
    m = np.int32(0)
    for i in range(limit):
        if (
            c_seq[i + 5] != bos
            and c_seq[i + 1] != bos
            and c_seq[i + 2] != bos
            and c_seq[i + 3] != bos
            and c_seq[i + 4] != bos
        ):
            m += 1
    ctx = np.empty(m, dtype=np.uint64)
    tgt = np.empty(m, dtype=np.uint16)
    j = np.int32(0)
    for i in range(limit):
        if (
            c_seq[i + 5] != bos
            and c_seq[i + 1] != bos
            and c_seq[i + 2] != bos
            and c_seq[i + 3] != bos
            and c_seq[i + 4] != bos
        ):
            key = (
                (np.uint64(c_seq[i]) << np.uint64(44))
                | (np.uint64(c_seq[i + 1]) << np.uint64(33))
                | (np.uint64(c_seq[i + 2]) << np.uint64(22))
                | (np.uint64(c_seq[i + 3]) << np.uint64(11))
                | np.uint64(c_seq[i + 4])
            )
            ctx[j] = key
            tgt[j] = c_seq[i + 5]
            j += 1
    return _build_cond_kn_table_u64(ctx, tgt)


@numba.njit(cache=True)
def _extract_modelm_pairs(
    w_seq: np.ndarray, c_seq: np.ndarray, vocab_size: np.int32, K: np.int32
) -> tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """Extract aligned history/target arrays for Model-M word->class and within-class factors."""
    w_bos = np.uint16(vocab_size)
    n_seq = len(w_seq)

    # Count valid positions (target w != BOS) for lags 1, 2, 3
    m1 = np.int32(0)
    m2 = np.int32(0)
    m3 = np.int32(0)
    for i in range(1, n_seq):
        if w_seq[i] == w_bos:
            continue
        m1 += 1
        if i >= 2 and w_seq[i - 1] != w_bos:
            m2 += 1
        if i >= 3 and w_seq[i - 1] != w_bos and w_seq[i - 2] != w_bos:
            m3 += 1

    # (w_{t-1}) -> (c_t, w_t) and (c_{t-1}) -> w_t
    kw1 = np.empty(m1, dtype=np.uint64)
    kc1 = np.empty(m1, dtype=np.uint64)
    t_c1 = np.empty(m1, dtype=np.uint16)
    t_w1 = np.empty(m1, dtype=np.uint16)

    # (w_{t-2}, w_{t-1}) -> (c_t, w_t) and (c_{t-2}, c_{t-1}) -> w_t
    kw2 = np.empty(m2, dtype=np.uint64)
    kc2 = np.empty(m2, dtype=np.uint64)
    t_c2 = np.empty(m2, dtype=np.uint16)
    t_w2 = np.empty(m2, dtype=np.uint16)

    # (c_{t-3}, c_{t-2}, c_{t-1}) -> w_t
    kc3 = np.empty(m3, dtype=np.uint64)
    t_w3 = np.empty(m3, dtype=np.uint16)

    j1 = np.int32(0)
    j2 = np.int32(0)
    j3 = np.int32(0)
    for i in range(1, n_seq):
        wt = w_seq[i]
        if wt == w_bos:
            continue
        ct = c_seq[i]
        kw1[j1] = np.uint64(w_seq[i - 1])
        kc1[j1] = np.uint64(c_seq[i - 1])
        t_c1[j1] = ct
        t_w1[j1] = wt
        j1 += 1
        if i >= 2 and w_seq[i - 1] != w_bos:
            kw2[j2] = (np.uint64(w_seq[i - 2]) << np.uint64(16)) | np.uint64(w_seq[i - 1])
            kc2[j2] = (np.uint64(c_seq[i - 2]) << np.uint64(16)) | np.uint64(c_seq[i - 1])
            t_c2[j2] = ct
            t_w2[j2] = wt
            j2 += 1
        if i >= 3 and w_seq[i - 1] != w_bos and w_seq[i - 2] != w_bos:
            kc3[j3] = (
                (np.uint64(c_seq[i - 3]) << np.uint64(32))
                | (np.uint64(c_seq[i - 2]) << np.uint64(16))
                | np.uint64(c_seq[i - 1])
            )
            t_w3[j3] = wt
            j3 += 1

    return kw1, kc1, t_c1, t_w1, kw2, kc2, t_c2, t_w2, kc3, t_w3


@numba.njit(cache=True)
def _extract_modelm_lag1(
    w_seq: np.ndarray, c_seq: np.ndarray, vocab_size: np.int32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract only lag-1 Model-M pairs (w_{t-1}, c_{t-1}) -> (c_t, w_t) to minimize peak RAM."""
    w_bos = np.uint16(vocab_size)
    n_seq = len(w_seq)
    m1 = np.int32(0)
    for i in range(1, n_seq):
        if w_seq[i] != w_bos:
            m1 += np.int32(1)
    kw1 = np.empty(m1, dtype=np.uint64)
    kc1 = np.empty(m1, dtype=np.uint64)
    t_c1 = np.empty(m1, dtype=np.uint16)
    t_w1 = np.empty(m1, dtype=np.uint16)
    j1 = np.int32(0)
    for i in range(1, n_seq):
        wt = w_seq[i]
        if wt == w_bos:
            continue
        kw1[j1] = np.uint64(w_seq[i - 1])
        kc1[j1] = np.uint64(c_seq[i - 1])
        t_c1[j1] = c_seq[i]
        t_w1[j1] = wt
        j1 += np.int32(1)
    return kw1, kc1, t_c1, t_w1


@numba.njit(cache=True)
def _extract_modelm_lag2(
    w_seq: np.ndarray, c_seq: np.ndarray, vocab_size: np.int32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract only lag-2 Model-M pairs (w_{t-2..t-1}, c_{t-2..t-1}) -> (c_t, w_t)."""
    w_bos = np.uint16(vocab_size)
    n_seq = len(w_seq)
    m2 = np.int32(0)
    for i in range(2, n_seq):
        if w_seq[i] != w_bos and w_seq[i - 1] != w_bos:
            m2 += np.int32(1)
    kw2 = np.empty(m2, dtype=np.uint64)
    kc2 = np.empty(m2, dtype=np.uint64)
    t_c2 = np.empty(m2, dtype=np.uint16)
    t_w2 = np.empty(m2, dtype=np.uint16)
    j2 = np.int32(0)
    for i in range(2, n_seq):
        wt = w_seq[i]
        if wt == w_bos or w_seq[i - 1] == w_bos:
            continue
        kw2[j2] = (np.uint64(w_seq[i - 2]) << np.uint64(16)) | np.uint64(w_seq[i - 1])
        kc2[j2] = (np.uint64(c_seq[i - 2]) << np.uint64(16)) | np.uint64(c_seq[i - 1])
        t_c2[j2] = c_seq[i]
        t_w2[j2] = wt
        j2 += np.int32(1)
    return kw2, kc2, t_c2, t_w2


@numba.njit(cache=True)
def _extract_modelm_lag3(
    w_seq: np.ndarray, c_seq: np.ndarray, vocab_size: np.int32
) -> tuple[np.ndarray, np.ndarray]:
    """Extract only lag-3 Model-M pairs (c_{t-3}, c_{t-2}, c_{t-1}) -> w_t."""
    w_bos = np.uint16(vocab_size)
    n_seq = len(w_seq)
    m3 = np.int32(0)
    for i in range(3, n_seq):
        if w_seq[i] != w_bos and w_seq[i - 1] != w_bos and w_seq[i - 2] != w_bos:
            m3 += np.int32(1)
    kc3 = np.empty(m3, dtype=np.uint64)
    t_w3 = np.empty(m3, dtype=np.uint16)
    j3 = np.int32(0)
    for i in range(3, n_seq):
        wt = w_seq[i]
        if wt == w_bos or w_seq[i - 1] == w_bos or w_seq[i - 2] == w_bos:
            continue
        kc3[j3] = (
            (np.uint64(c_seq[i - 3]) << np.uint64(32))
            | (np.uint64(c_seq[i - 2]) << np.uint64(16))
            | np.uint64(c_seq[i - 1])
        )
        t_w3[j3] = wt
        j3 += np.int32(1)
    return kc3, t_w3


@numba.njit(nogil=True, cache=True)
def _modelm_level_predict_range(
    histories: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    vocab_size: np.int32,
    K: np.int32,
    tok_to_c: np.ndarray,
    p0_in_cls: np.ndarray,
    # Class KN-6 tables (orders 1..6)
    cp1: np.ndarray,
    ck2: np.ndarray, coff2: np.ndarray, cg2: np.ndarray, ct2: np.ndarray, ca2: np.ndarray,
    ck3: np.ndarray, coff3: np.ndarray, cg3: np.ndarray, ct3: np.ndarray, ca3: np.ndarray,
    ck4: np.ndarray, coff4: np.ndarray, cg4: np.ndarray, ct4: np.ndarray, ca4: np.ndarray,
    ck5: np.ndarray, coff5: np.ndarray, cg5: np.ndarray, ct5: np.ndarray, ca5: np.ndarray,
    ck6: np.ndarray, coff6: np.ndarray, cg6: np.ndarray, ct6: np.ndarray, ca6: np.ndarray,
    # Word -> class KN tables (w1, w2)
    wc1_k: np.ndarray, wc1_off: np.ndarray, wc1_g: np.ndarray, wc1_t: np.ndarray, wc1_a: np.ndarray,
    wc2_k: np.ndarray, wc2_off: np.ndarray, wc2_g: np.ndarray, wc2_t: np.ndarray, wc2_a: np.ndarray,
    # Within-class word KN tables (c1, c2, c3, w1, w2)
    ic1_k: np.ndarray, ic1_woff: np.ndarray, ic1_wt: np.ndarray, ic1_wa: np.ndarray, ic1_coff: np.ndarray, ic1_cid: np.ndarray, ic1_cg: np.ndarray,
    ic2_k: np.ndarray, ic2_woff: np.ndarray, ic2_wt: np.ndarray, ic2_wa: np.ndarray, ic2_coff: np.ndarray, ic2_cid: np.ndarray, ic2_cg: np.ndarray,
    ic3_k: np.ndarray, ic3_woff: np.ndarray, ic3_wt: np.ndarray, ic3_wa: np.ndarray, ic3_coff: np.ndarray, ic3_cid: np.ndarray, ic3_cg: np.ndarray,
    iw1_k: np.ndarray, iw1_woff: np.ndarray, iw1_wt: np.ndarray, iw1_wa: np.ndarray, iw1_coff: np.ndarray, iw1_cid: np.ndarray, iw1_cg: np.ndarray,
    iw2_k: np.ndarray, iw2_woff: np.ndarray, iw2_wt: np.ndarray, iw2_wa: np.ndarray, iw2_coff: np.ndarray, iw2_cid: np.ndarray, iw2_cg: np.ndarray,
    weight_scale: float,
    is_first: bool,
    out_acc: np.ndarray,
    is_last: bool,
    out_f32: np.ndarray,
) -> None:
    """Accumulate weight_scale * P_ModelM^{(K)}(w | h) in fp64, casting to fp32 on last level."""
    w_bos = np.uint64(vocab_size)
    c_bos = np.uint64(K)
    p_cls = np.empty(K, dtype=np.float64)
    w_buf = np.empty(vocab_size, dtype=np.float64)

    for b in range(start_b, end_b):
        r0 = histories[b, 0]
        r1 = histories[b, 1]
        r2 = histories[b, 2]
        r3 = histories[b, 3]
        r4 = histories[b, 4]

        c1 = np.uint64(tok_to_c[r0]) if r0 >= 0 else c_bos
        c2 = np.uint64(tok_to_c[r1]) if r1 >= 0 else c_bos
        c3 = np.uint64(tok_to_c[r2]) if r2 >= 0 else c_bos
        c4 = np.uint64(tok_to_c[r3]) if r3 >= 0 else c_bos
        c5 = np.uint64(tok_to_c[r4]) if r4 >= 0 else c_bos

        w4 = np.uint64(r3) if r3 >= 0 else w_bos
        w5 = np.uint64(r4) if r4 >= 0 else w_bos

        # 1. Exact class KN-6 distribution P_cls_kn6(c | c1..c5)
        k2 = c5
        k3 = (c4 << np.uint64(16)) | c5
        k4 = (c3 << np.uint64(32)) | k3
        k5 = (c2 << np.uint64(48)) | k4
        k6 = (
            (c1 << np.uint64(44))
            | (c2 << np.uint64(33))
            | (c3 << np.uint64(22))
            | (c4 << np.uint64(11))
            | c5
        )
        i2 = _bsearch_u64(ck2, k2)
        i3 = _bsearch_u64(ck3, k3)
        i4 = _bsearch_u64(ck4, k4)
        i5 = _bsearch_u64(ck5, k5)
        i6 = _bsearch_u64(ck6, k6)

        g2 = cg2[i2] if i2 >= 0 else 1.0
        g3 = cg3[i3] if i3 >= 0 else 1.0
        g4 = cg4[i4] if i4 >= 0 else 1.0
        g5 = cg5[i5] if i5 >= 0 else 1.0
        g6 = cg6[i6] if i6 >= 0 else 1.0

        # Layer word-conditioned class KN (w5 -> c, (w4, w5) -> c) on top of P_cls_kn6
        kw1 = w5
        kw2 = (w4 << np.uint64(16)) | w5
        j_wc1 = _bsearch_u64(wc1_k, kw1)
        j_wc2 = _bsearch_u64(wc2_k, kw2)
        g_wc1 = wc1_g[j_wc1] if j_wc1 >= 0 else 1.0
        g_wc2 = wc2_g[j_wc2] if j_wc2 >= 0 else 1.0

        s_wc1 = g_wc2
        s_c6 = s_wc1 * g_wc1
        s_c5 = s_c6 * g6
        s_c4 = s_c5 * g5
        s_c3 = s_c4 * g4
        s_c2 = s_c3 * g3
        s_c1 = s_c2 * g2

        for c in range(K):
            p_cls[c] = s_c1 * cp1[c]
        if i2 >= 0:
            for ei in range(coff2[i2], coff2[i2 + 1]):
                p_cls[ct2[ei]] += s_c2 * float(ca2[ei])
        if i3 >= 0:
            for ei in range(coff3[i3], coff3[i3 + 1]):
                p_cls[ct3[ei]] += s_c3 * float(ca3[ei])
        if i4 >= 0:
            for ei in range(coff4[i4], coff4[i4 + 1]):
                p_cls[ct4[ei]] += s_c4 * float(ca4[ei])
        if i5 >= 0:
            for ei in range(coff5[i5], coff5[i5 + 1]):
                p_cls[ct5[ei]] += s_c5 * float(ca5[ei])
        if i6 >= 0:
            for ei in range(coff6[i6], coff6[i6 + 1]):
                p_cls[ct6[ei]] += s_c6 * float(ca6[ei])
        if j_wc1 >= 0:
            for ei in range(wc1_off[j_wc1], wc1_off[j_wc1 + 1]):
                p_cls[wc1_t[ei]] += s_wc1 * float(wc1_a[ei])
        if j_wc2 >= 0:
            for ei in range(wc2_off[j_wc2], wc2_off[j_wc2 + 1]):
                p_cls[wc2_t[ei]] += float(wc2_a[ei])

        # 2. Exact top-down within-class word distribution: w2 -> w1 -> c3 -> c2 -> c1 -> p0_in_cls
        for v in range(vocab_size):
            w_buf[v] = 0.0

        # Level 5: (w4, w5)
        hi = _bsearch_u64(iw2_k, kw2)
        if hi >= 0:
            for ei in range(iw2_woff[hi], iw2_woff[hi + 1]):
                wt = iw2_wt[ei]
                w_buf[wt] += p_cls[tok_to_c[wt]] * float(iw2_wa[ei])
            for ci in range(iw2_coff[hi], iw2_coff[hi + 1]):
                p_cls[iw2_cid[ci]] *= float(iw2_cg[ci])

        # Level 4: (w5,)
        hi = _bsearch_u64(iw1_k, kw1)
        if hi >= 0:
            for ei in range(iw1_woff[hi], iw1_woff[hi + 1]):
                wt = iw1_wt[ei]
                w_buf[wt] += p_cls[tok_to_c[wt]] * float(iw1_wa[ei])
            for ci in range(iw1_coff[hi], iw1_coff[hi + 1]):
                p_cls[iw1_cid[ci]] *= float(iw1_cg[ci])

        # Level 3: (c3, c4, c5)
        hi = _bsearch_u64(ic3_k, k4)
        if hi >= 0:
            for ei in range(ic3_woff[hi], ic3_woff[hi + 1]):
                wt = ic3_wt[ei]
                w_buf[wt] += p_cls[tok_to_c[wt]] * float(ic3_wa[ei])
            for ci in range(ic3_coff[hi], ic3_coff[hi + 1]):
                p_cls[ic3_cid[ci]] *= float(ic3_cg[ci])

        # Level 2: (c4, c5)
        hi = _bsearch_u64(ic2_k, k3)
        if hi >= 0:
            for ei in range(ic2_woff[hi], ic2_woff[hi + 1]):
                wt = ic2_wt[ei]
                w_buf[wt] += p_cls[tok_to_c[wt]] * float(ic2_wa[ei])
            for ci in range(ic2_coff[hi], ic2_coff[hi + 1]):
                p_cls[ic2_cid[ci]] *= float(ic2_cg[ci])

        # Level 1: (c5,)
        hi = _bsearch_u64(ic1_k, k2)
        if hi >= 0:
            for ei in range(ic1_woff[hi], ic1_woff[hi + 1]):
                wt = ic1_wt[ei]
                w_buf[wt] += p_cls[tok_to_c[wt]] * float(ic1_wa[ei])
            for ci in range(ic1_coff[hi], ic1_coff[hi + 1]):
                p_cls[ic1_cid[ci]] *= float(ic1_cg[ci])

        # Base within-class unigram P_0(w | c)
        if is_first and is_last:
            for v in range(vocab_size):
                val = w_buf[v] + p_cls[tok_to_c[v]] * p0_in_cls[v]
                out_f32[b, v] = np.float32(weight_scale * val)
        elif is_first:
            for v in range(vocab_size):
                val = w_buf[v] + p_cls[tok_to_c[v]] * p0_in_cls[v]
                out_acc[b, v] = weight_scale * val
        elif is_last:
            for v in range(vocab_size):
                val = w_buf[v] + p_cls[tok_to_c[v]] * p0_in_cls[v]
                out_f32[b, v] = np.float32(out_acc[b, v] + weight_scale * val)
        else:
            for v in range(vocab_size):
                val = w_buf[v] + p_cls[tok_to_c[v]] * p0_in_cls[v]
                out_acc[b, v] += weight_scale * val


@numba.njit(cache=True)
def _bsearch_u16_span(arr: np.ndarray, lo: np.int32, hi: np.int32, key: np.uint16) -> np.int32:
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
def _modelm_level_doc_targets_numba(
    doc_tokens: np.ndarray,
    vocab_size: np.int32,
    K: np.int32,
    tok_to_c: np.ndarray,
    p0_in_cls: np.ndarray,
    cp1: np.ndarray,
    ck2: np.ndarray, coff2: np.ndarray, cg2: np.ndarray, ct2: np.ndarray, ca2: np.ndarray,
    ck3: np.ndarray, coff3: np.ndarray, cg3: np.ndarray, ct3: np.ndarray, ca3: np.ndarray,
    ck4: np.ndarray, coff4: np.ndarray, cg4: np.ndarray, ct4: np.ndarray, ca4: np.ndarray,
    ck5: np.ndarray, coff5: np.ndarray, cg5: np.ndarray, ct5: np.ndarray, ca5: np.ndarray,
    ck6: np.ndarray, coff6: np.ndarray, cg6: np.ndarray, ct6: np.ndarray, ca6: np.ndarray,
    wc1_k: np.ndarray, wc1_off: np.ndarray, wc1_g: np.ndarray, wc1_t: np.ndarray, wc1_a: np.ndarray,
    wc2_k: np.ndarray, wc2_off: np.ndarray, wc2_g: np.ndarray, wc2_t: np.ndarray, wc2_a: np.ndarray,
    ic1_k: np.ndarray, ic1_woff: np.ndarray, ic1_wt: np.ndarray, ic1_wa: np.ndarray, ic1_coff: np.ndarray, ic1_cid: np.ndarray, ic1_cg: np.ndarray,
    ic2_k: np.ndarray, ic2_woff: np.ndarray, ic2_wt: np.ndarray, ic2_wa: np.ndarray, ic2_coff: np.ndarray, ic2_cid: np.ndarray, ic2_cg: np.ndarray,
    ic3_k: np.ndarray, ic3_woff: np.ndarray, ic3_wt: np.ndarray, ic3_wa: np.ndarray, ic3_coff: np.ndarray, ic3_cid: np.ndarray, ic3_cg: np.ndarray,
    iw1_k: np.ndarray, iw1_woff: np.ndarray, iw1_wt: np.ndarray, iw1_wa: np.ndarray, iw1_coff: np.ndarray, iw1_cid: np.ndarray, iw1_cg: np.ndarray,
    iw2_k: np.ndarray, iw2_woff: np.ndarray, iw2_wt: np.ndarray, iw2_wa: np.ndarray, iw2_coff: np.ndarray, iw2_cid: np.ndarray, iw2_cg: np.ndarray,
) -> np.ndarray:
    """Fast O(N log M) exact scalar P_ModelM^{(K)}(w_t | h_t) for dev Powell tuning."""
    n = len(doc_tokens)
    out = np.empty(n, dtype=np.float64)
    w_bos = np.uint64(vocab_size)
    c_bos = np.uint64(K)

    for t in range(n):
        wt = np.uint16(doc_tokens[t])
        ct = np.uint16(tok_to_c[wt])

        w5 = np.uint64(doc_tokens[t - 1]) if t >= 1 else w_bos
        w4 = np.uint64(doc_tokens[t - 2]) if t >= 2 else w_bos
        c5 = np.uint64(tok_to_c[doc_tokens[t - 1]]) if t >= 1 else c_bos
        c4 = np.uint64(tok_to_c[doc_tokens[t - 2]]) if t >= 2 else c_bos
        c3 = np.uint64(tok_to_c[doc_tokens[t - 3]]) if t >= 3 else c_bos
        c2 = np.uint64(tok_to_c[doc_tokens[t - 4]]) if t >= 4 else c_bos
        c1 = np.uint64(tok_to_c[doc_tokens[t - 5]]) if t >= 5 else c_bos

        k2 = c5
        k3 = (c4 << np.uint64(16)) | c5
        k4 = (c3 << np.uint64(32)) | k3
        k5 = (c2 << np.uint64(48)) | k4
        k6 = (
            (c1 << np.uint64(44))
            | (c2 << np.uint64(33))
            | (c3 << np.uint64(22))
            | (c4 << np.uint64(11))
            | c5
        )
        kw1 = w5
        kw2 = (w4 << np.uint64(16)) | w5

        # Class probability P(ct | h)
        pc = cp1[ct]
        i2 = _bsearch_u64(ck2, k2)
        if i2 >= 0:
            pc *= cg2[i2]
            m = _bsearch_u16_span(ct2, coff2[i2], coff2[i2 + 1], ct)
            if m >= 0:
                pc += float(ca2[m])
        i3 = _bsearch_u64(ck3, k3)
        if i3 >= 0:
            pc *= cg3[i3]
            m = _bsearch_u16_span(ct3, coff3[i3], coff3[i3 + 1], ct)
            if m >= 0:
                pc += float(ca3[m])
        i4 = _bsearch_u64(ck4, k4)
        if i4 >= 0:
            pc *= cg4[i4]
            m = _bsearch_u16_span(ct4, coff4[i4], coff4[i4 + 1], ct)
            if m >= 0:
                pc += float(ca4[m])
        i5 = _bsearch_u64(ck5, k5)
        if i5 >= 0:
            pc *= cg5[i5]
            m = _bsearch_u16_span(ct5, coff5[i5], coff5[i5 + 1], ct)
            if m >= 0:
                pc += float(ca5[m])
        i6 = _bsearch_u64(ck6, k6)
        if i6 >= 0:
            pc *= cg6[i6]
            m = _bsearch_u16_span(ct6, coff6[i6], coff6[i6 + 1], ct)
            if m >= 0:
                pc += float(ca6[m])
        j1 = _bsearch_u64(wc1_k, kw1)
        if j1 >= 0:
            pc *= wc1_g[j1]
            m = _bsearch_u16_span(wc1_t, wc1_off[j1], wc1_off[j1 + 1], ct)
            if m >= 0:
                pc += float(wc1_a[m])
        j2 = _bsearch_u64(wc2_k, kw2)
        if j2 >= 0:
            pc *= wc2_g[j2]
            m = _bsearch_u16_span(wc2_t, wc2_off[j2], wc2_off[j2 + 1], ct)
            if m >= 0:
                pc += float(wc2_a[m])

        # Within-class word probability P(wt | ct, h): bottom-up p0 -> c1 -> c2 -> c3 -> w1 -> w2
        pw = p0_in_cls[wt]

        hi = _bsearch_u64(ic1_k, k2)
        if hi >= 0:
            mc = _bsearch_u16_span(ic1_cid, ic1_coff[hi], ic1_coff[hi + 1], ct)
            if mc >= 0:
                pw *= float(ic1_cg[mc])
                # Note w_tok within history hi is sorted by (class, w); scan class block via linear/binary
                # Check exact target inside w_off[hi]:w_off[hi+1]
                for ei in range(ic1_woff[hi], ic1_woff[hi + 1]):
                    if ic1_wt[ei] == wt:
                        pw += float(ic1_wa[ei])
                        break

        hi = _bsearch_u64(ic2_k, k3)
        if hi >= 0:
            mc = _bsearch_u16_span(ic2_cid, ic2_coff[hi], ic2_coff[hi + 1], ct)
            if mc >= 0:
                pw *= float(ic2_cg[mc])
                for ei in range(ic2_woff[hi], ic2_woff[hi + 1]):
                    if ic2_wt[ei] == wt:
                        pw += float(ic2_wa[ei])
                        break

        hi = _bsearch_u64(ic3_k, k4)
        if hi >= 0:
            mc = _bsearch_u16_span(ic3_cid, ic3_coff[hi], ic3_coff[hi + 1], ct)
            if mc >= 0:
                pw *= float(ic3_cg[mc])
                for ei in range(ic3_woff[hi], ic3_woff[hi + 1]):
                    if ic3_wt[ei] == wt:
                        pw += float(ic3_wa[ei])
                        break

        hi = _bsearch_u64(iw1_k, kw1)
        if hi >= 0:
            mc = _bsearch_u16_span(iw1_cid, iw1_coff[hi], iw1_coff[hi + 1], ct)
            if mc >= 0:
                pw *= float(iw1_cg[mc])
                for ei in range(iw1_woff[hi], iw1_woff[hi + 1]):
                    if iw1_wt[ei] == wt:
                        pw += float(iw1_wa[ei])
                        break

        hi = _bsearch_u64(iw2_k, kw2)
        if hi >= 0:
            mc = _bsearch_u16_span(iw2_cid, iw2_coff[hi], iw2_coff[hi + 1], ct)
            if mc >= 0:
                pw *= float(iw2_cg[mc])
                for ei in range(iw2_woff[hi], iw2_woff[hi + 1]):
                    if iw2_wt[ei] == wt:
                        pw += float(iw2_wa[ei])
                        break

        out[t] = pc * pw
    return out


class _ModelMLevel:
    """Single granularity K exact factored Model-M tables."""

    def __init__(self, K: int, vocab_size: int, tok_to_c: np.ndarray, w_seq: np.ndarray, uni: np.ndarray) -> None:
        self.K = int(K)
        self.vocab_size = int(vocab_size)
        self.tok_to_c = np.ascontiguousarray(tok_to_c, dtype=np.int32)

        # Base within-class unigram P_0(w | c) summing to 1 within each class
        p0 = np.empty(vocab_size, dtype=np.float64)
        for c in range(K):
            m = np.nonzero(self.tok_to_c == c)[0]
            if len(m) > 0:
                cnts = uni[m].astype(np.float64) + 0.5
                p0[m] = cnts / float(cnts.sum())
        self.p0_in_cls = p0

        # Class sequence aligned with w_seq (BOS -> K)
        w_bos = np.uint16(vocab_size)
        c_seq = np.empty(len(w_seq), dtype=np.uint16)
        is_bos = w_seq == w_bos
        c_seq[is_bos] = np.uint16(K)
        c_seq[~is_bos] = self.tok_to_c[w_seq[~is_bos]].astype(np.uint16)

        self.cp1 = _build_order1_numba(c_seq, np.int32(K))
        self.ck2, self.coff2, self.cg2, self.ct2, self.ca2, _ = _build_order_n_numba(c_seq, np.int32(K), np.int32(2), False)
        self.ck3, self.coff3, self.cg3, self.ct3, self.ca3, _ = _build_order_n_numba(c_seq, np.int32(K), np.int32(3), False)
        self.ck4, self.coff4, self.cg4, self.ct4, self.ca4, _ = _build_order_n_numba(c_seq, np.int32(K), np.int32(4), False)
        self.ck5, self.coff5, self.cg5, self.ct5, self.ca5, _ = _build_order_n_numba(c_seq, np.int32(K), np.int32(5), False)
        self.ck6, self.coff6, self.cg6, self.ct6, self.ca6 = _build_class_kn6_order6(c_seq, np.int32(K))
        gc.collect()

        # Staged lag extraction saves ~4.0 GB peak transient RAM at 100.7M tokens (bit-exact tables)
        kw1, kc1, tc1, tw1 = _extract_modelm_lag1(w_seq, c_seq, np.int32(vocab_size))
        self.wc1 = _build_cond_kn_table_u64(kw1, tc1)
        del tc1
        self.iw1 = _build_within_class_kn_table_u64(kw1, tw1, self.tok_to_c)
        del kw1
        self.ic1 = _build_within_class_kn_table_u64(kc1, tw1, self.tok_to_c)
        del kc1, tw1
        gc.collect()

        kw2, kc2, tc2, tw2 = _extract_modelm_lag2(w_seq, c_seq, np.int32(vocab_size))
        self.wc2 = _build_cond_kn_table_u64(kw2, tc2)
        del tc2
        self.iw2 = _build_within_class_kn_table_u64(kw2, tw2, self.tok_to_c)
        del kw2
        self.ic2 = _build_within_class_kn_table_u64(kc2, tw2, self.tok_to_c)
        del kc2, tw2
        gc.collect()

        kc3, tw3 = _extract_modelm_lag3(w_seq, c_seq, np.int32(vocab_size))
        del c_seq
        self.ic3 = _build_within_class_kn_table_u64(kc3, tw3, self.tok_to_c)
        del kc3, tw3
        gc.collect()

    def add_probs(
        self,
        h5: np.ndarray,
        weight: float,
        out_acc: np.ndarray,
        *,
        is_first: bool = False,
        is_last: bool = False,
        out_f32: np.ndarray | None = None,
    ) -> None:
        if h5.shape[0] == 0:
            return
        if out_f32 is None:
            out_f32 = np.empty((1, 1), dtype=np.float32)

        def _chunk(s: int, e: int) -> None:
            _modelm_level_predict_range(
                h5, np.int32(s), np.int32(e),
                np.int32(self.vocab_size), np.int32(self.K), self.tok_to_c, self.p0_in_cls,
                self.cp1,
                self.ck2, self.coff2, self.cg2, self.ct2, self.ca2,
                self.ck3, self.coff3, self.cg3, self.ct3, self.ca3,
                self.ck4, self.coff4, self.cg4, self.ct4, self.ca4,
                self.ck5, self.coff5, self.cg5, self.ct5, self.ca5,
                self.ck6, self.coff6, self.cg6, self.ct6, self.ca6,
                *self.wc1, *self.wc2,
                *self.ic1, *self.ic2, *self.ic3, *self.iw1, *self.iw2,
                weight, is_first, out_acc, is_last, out_f32,
            )

        _dispatch_nogil_chunks(h5.shape[0], _chunk, min_per_worker=16)

    def doc_targets(self, doc_tokens: np.ndarray) -> np.ndarray:
        return _modelm_level_doc_targets_numba(
            doc_tokens, np.int32(self.vocab_size), np.int32(self.K), self.tok_to_c, self.p0_in_cls,
            self.cp1,
            self.ck2, self.coff2, self.cg2, self.ct2, self.ca2,
            self.ck3, self.coff3, self.cg3, self.ct3, self.ca3,
            self.ck4, self.coff4, self.cg4, self.ct4, self.ca4,
            self.ck5, self.coff5, self.cg5, self.ct5, self.ca5,
            self.ck6, self.coff6, self.cg6, self.ct6, self.ca6,
            *self.wc1, *self.wc2,
            *self.ic1, *self.ic2, *self.ic3, *self.iw1, *self.iw2,
        )


class ModelMPredictor:
    """Multi-granularity exact factored class n-gram Predictor (Chen 2009 Model M, Tier 0)."""

    name: str = "model_m"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(self, classes: ClassHierarchy | None = None, name: str = "model_m") -> None:
        self.name = name
        self.classes = classes
        self.vocab_size: int = 0
        self._levels: list[_ModelMLevel] = []
        self.level_weights: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_tuned_scalars: int = 0
        self._fitted: bool = False
        self._hist: np.ndarray = np.empty((0, 5), dtype=np.int32)
        self._acc_buf: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        self.vocab_size = int(vocab_size)
        if self.classes is None:
            self.classes = ClassHierarchy.fit(train_docs, self.vocab_size)
        w_bos = np.uint16(vocab_size)
        total_len = sum(len(d) + 1 for d in train_docs) + 1
        w_seq = np.empty(total_len, dtype=np.uint16)
        uni = np.zeros(vocab_size, dtype=np.int64)
        pos = 0
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            w_seq[pos] = w_bos
            pos += 1
            if len(arr) > 0:
                w_seq[pos : pos + len(arr)] = arr.astype(np.uint16)
                pos += len(arr)
                uni += np.bincount(arr, minlength=vocab_size)
        w_seq[pos] = w_bos

        self._levels = [
            _ModelMLevel(k, self.vocab_size, self.classes.tok_to_c[k], w_seq, uni)
            for k in self.classes.k_levels
        ]
        del w_seq
        gc.collect()
        n_lvl = len(self._levels)
        self.level_weights = np.full(n_lvl, 1.0 / float(n_lvl), dtype=np.float64)
        self.n_tuned_scalars = max(0, n_lvl - 1)

        # Tune (n_lvl - 1) relative granularity weights strictly on dev_docs (Powell)
        if n_lvl > 1 and dev_docs:
            # Sample up to 64 dev docs (or all if fewer) for fast exact scalar tuning
            step = max(1, len(dev_docs) // 64)
            sample_docs = [np.ascontiguousarray(dev_docs[i], dtype=np.int32) for i in range(0, len(dev_docs), step) if len(dev_docs[i]) > 0]
            if sample_docs:
                lvl_probs = [
                    np.concatenate([lvl.doc_targets(d) for d in sample_docs])
                    for lvl in self._levels
                ]
                mid_i = n_lvl // 2
                free_idx = [i for i in range(n_lvl) if i != mid_i]

                def _weights_from_x(x: np.ndarray) -> np.ndarray:
                    w = np.ones(n_lvl, dtype=np.float64)
                    for fi, xv in zip(free_idx, x):
                        w[fi] = float(np.clip(xv, 0.01, 20.0))
                    return w / float(w.sum())

                def _obj(x: np.ndarray) -> float:
                    w = _weights_from_x(x)
                    mix = np.zeros_like(lvl_probs[0])
                    for wi, lp in zip(w, lvl_probs):
                        mix += wi * lp
                    return float(-np.mean(np.log(np.maximum(mix, 1e-30))))

                x0 = np.ones(len(free_idx), dtype=np.float64)
                res = minimize(
                    _obj,
                    x0,
                    method="Powell",
                    bounds=[(0.01, 20.0)] * len(free_idx),
                    options={"maxiter": 40, "maxfev": 150, "ftol": 1e-5},
                )
                self.level_weights = _weights_from_x(res.x)

        self._fitted = True

    def _predict_from_h5(self, h5: np.ndarray) -> np.ndarray:
        b = h5.shape[0]
        if b == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        active = [(lvl, float(w)) for lvl, w in zip(self._levels, self.level_weights) if w > 0.0]
        if not active:
            return np.full((b, self.vocab_size), 1.0 / float(self.vocab_size), dtype=np.float32)
        out_f32 = np.empty((b, self.vocab_size), dtype=np.float32)
        if len(active) == 1:
            lvl, w = active[0]
            dummy_acc = np.empty((1, 1), dtype=np.float64)
            lvl.add_probs(h5, w, dummy_acc, is_first=True, is_last=True, out_f32=out_f32)
            return out_f32
        if self._acc_buf.shape[0] < b or self._acc_buf.shape[1] != self.vocab_size:
            self._acc_buf = np.empty((b, self.vocab_size), dtype=np.float64)
        acc = self._acc_buf[:b]
        last_i = len(active) - 1
        for i, (lvl, w) in enumerate(active):
            lvl.add_probs(
                h5,
                w,
                acc,
                is_first=(i == 0),
                is_last=(i == last_i),
                out_f32=out_f32,
            )
        return out_f32

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.asarray(doc_tokens, dtype=np.int32)
        t_len = len(toks)
        if t_len == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        h5 = np.full((t_len, 5), -1, dtype=np.int32)
        for lag in range(1, 6):
            if t_len > lag:
                h5[lag:, 5 - lag] = toks[:-lag]
        return self._predict_from_h5(h5)

    def reset_batch(self, batch_size: int) -> None:
        self._hist = np.full((int(batch_size), 5), -1, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(active_idx, dtype=np.int32)
        return self._predict_from_h5(self._hist[idx])

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        self._hist[idx, :4] = self._hist[idx, 1:]
        self._hist[idx, 4] = toks


# ---------------------------------------------------------------------------
# 4. SNMSkipPredictor: Lag-Banded Skip-Bigrams (2..64) + Gap-1/2 + Mixed Skip-Trigrams
# ---------------------------------------------------------------------------
_SKIP_BANDS: tuple[tuple[int, int, int], ...] = (
    (2, 2, 192),
    (3, 3, 192),
    (4, 4, 160),
    (5, 6, 128),
    (7, 10, 128),
    (11, 16, 96),
    (17, 32, 64),
    (33, 64, 64),
)


@numba.njit(cache=True)
def _build_topm_pmi_csr_u64(
    ctx_in: np.ndarray,
    tgt_in: np.ndarray,
    p_uni: np.ndarray,
    k2: np.ndarray,
    off2: np.ndarray,
    g2: np.ndarray,
    t2: np.ndarray,
    a2: np.ndarray,
    resid_w1: bool,
    min_count: np.int32,
    top_m: np.int32,
    alpha_smooth: float,
    scale_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted uint64 CSR of top-M expected-KL (cnt * |lift|) log-PMI followers (int32 fixed-pt).

    When `resid_w1=True`, the lower 16 bits of `ctx_in` hold `w_{t-1}` and expected count uses
    the smoothed bigram baseline P_kn2(tg | w_{t-1}) so skip-trigrams capture orthogonal beyond-bigram
    lift without double-counting ordinary bigrams already in KN-6/M1.
    """
    m = len(ctx_in)
    if m == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
        )

    perm_t = _radix_sort_u16_idx(tgt_in)
    perm = _radix_sort_u64_on_idx(perm_t, ctx_in)

    cap_k = max(np.int32(1024), np.int32(m // 32))
    cap_e = max(np.int32(4096), np.int32(m // 8))
    out_k = np.empty(cap_k, dtype=np.uint64)
    out_off = np.empty(cap_k + 1, dtype=np.int32)
    out_t = np.empty(cap_e, dtype=np.uint16)
    out_v = np.empty(cap_e, dtype=np.int32)
    n_k = np.int32(0)
    n_e = np.int32(0)

    sc_cap = np.int32(1024)
    sc_tok = np.empty(sc_cap, dtype=np.uint16)
    sc_val = np.empty(sc_cap, dtype=np.float64)
    sc_rank = np.empty(sc_cap, dtype=np.float64)

    i = np.int32(0)
    while i < m:
        ck = ctx_in[perm[i]]
        j = i
        while j < m and ctx_in[perm[j]] == ck:
            j += 1
        c_tot = float(j - i)

        i2 = np.int32(-1)
        g2v = 1.0
        if resid_w1 and len(k2) > 0:
            w1_key = ck & np.uint64(0xFFFF)
            i2 = _bsearch_u64(k2, w1_key)
            if i2 >= 0:
                g2v = g2[i2]

        n_cand = np.int32(0)
        p = i
        while p < j:
            tg = tgt_in[perm[p]]
            q = p + 1
            while q < j and tgt_in[perm[q]] == tg:
                q += 1
            cnt = q - p
            if cnt >= min_count:
                pb = p_uni[tg]
                if i2 >= 0:
                    pb = g2v * p_uni[tg]
                    m2 = _bsearch_u16_span(t2, off2[i2], off2[i2 + 1], tg)
                    if m2 >= 0:
                        pb += float(a2[m2])
                exp_c = c_tot * pb
                lift = math.log((float(cnt) + alpha_smooth) / (exp_c + alpha_smooth))
                if lift > 0.04 or lift < -0.30:
                    if n_cand >= sc_cap:
                        new_sc = sc_cap * 2
                        nt = np.empty(new_sc, dtype=np.uint16)
                        nv = np.empty(new_sc, dtype=np.float64)
                        nr = np.empty(new_sc, dtype=np.float64)
                        nt[:sc_cap] = sc_tok
                        nv[:sc_cap] = sc_val
                        nr[:sc_cap] = sc_rank
                        sc_tok, sc_val, sc_rank = nt, nv, nr
                        sc_cap = new_sc
                    sc_tok[n_cand] = tg
                    sc_val[n_cand] = lift * scale_mult
                    sc_rank[n_cand] = float(cnt) * abs(lift)
                    n_cand += 1
            p = q

        if n_cand > 0:
            if n_k >= cap_k:
                new_ck = cap_k * 2
                nk = np.empty(new_ck, dtype=np.uint64)
                no = np.empty(new_ck + 1, dtype=np.int32)
                nk[:cap_k] = out_k
                no[:cap_k] = out_off[:cap_k]
                out_k, out_off = nk, no
                cap_k = new_ck

            keep = n_cand if n_cand <= top_m else top_m
            if n_e + keep > cap_e:
                new_ce = max(cap_e * 2, n_e + keep)
                nt2 = np.empty(new_ce, dtype=np.uint16)
                nv2 = np.empty(new_ce, dtype=np.int32)
                nt2[:n_e] = out_t[:n_e]
                nv2[:n_e] = out_v[:n_e]
                out_t, out_v = nt2, nv2
                cap_e = new_ce

            out_k[n_k] = ck
            out_off[n_k] = n_e
            n_k += 1

            if n_cand <= top_m:
                for ci in range(n_cand):
                    out_t[n_e] = sc_tok[ci]
                    out_v[n_e] = np.int32(round(sc_val[ci] * _FP_SCALE))
                    n_e += 1
            else:
                # Deterministic top-M by expected KL contribution (-cnt*|lift|, tok_id)
                sub_ord = np.argsort(-sc_rank[:n_cand], kind="mergesort")
                for ci in range(top_m):
                    si = sub_ord[ci]
                    out_t[n_e] = sc_tok[si]
                    out_v[n_e] = np.int32(round(sc_val[si] * _FP_SCALE))
                    n_e += 1
        i = j

    out_off[n_k] = n_e
    # Copy trimmed slices so oversized dynamic backing buffers are freed immediately (saves 4-6 GB at 539 MB)
    return out_k[:n_k].copy(), out_off[: n_k + 1].copy(), out_t[:n_e].copy(), out_v[:n_e].copy()


@numba.njit(cache=True)
def _compute_doc_pos_numba(w_seq: np.ndarray, vocab_size: np.int32) -> np.ndarray:
    bos = np.uint16(vocab_size)
    n_seq = len(w_seq)
    doc_pos = np.full(n_seq, -1, dtype=np.int32)
    cur = np.int32(-1)
    for i in range(n_seq):
        if w_seq[i] == bos:
            cur = np.int32(-1)
        else:
            cur += 1
            doc_pos[i] = cur
    return doc_pos


@numba.njit(cache=True)
def _build_skip_bigram_band_dense_u32(
    w_seq: np.ndarray,
    doc_pos: np.ndarray,
    vocab_size: np.int32,
    lag_lo: np.int32,
    lag_hi: np.int32,
    p_uni: np.ndarray,
    min_count: np.int32,
    top_m: np.int32,
    alpha_smooth: float,
    counts_u32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact uint32[V, V] single-pass skip-bigram band builder (zero pair-array OOM at 539 MB)."""
    n_seq = len(w_seq)
    width = lag_hi - lag_lo + 1
    scale = 1.0 / (float(width) * ((float(lag_lo) / 2.0) ** 0.25)) if lag_lo >= 5 else 1.0

    step_lag = np.int32(1)
    if width >= 16:
        step_lag = np.int32(4)
    elif width >= 8:
        step_lag = np.int32(2)

    # Clear dense uint32[V, V] buffer and accumulate exact integer pair counts in one linear pass
    for r in range(vocab_size):
        for c in range(vocab_size):
            counts_u32[r, c] = np.uint32(0)

    for i in range(n_seq):
        dp = doc_pos[i]
        if dp >= lag_lo:
            wt = w_seq[i]
            hi_eff = dp if dp < lag_hi else lag_hi
            lag = lag_lo
            while lag <= hi_eff:
                counts_u32[w_seq[i - lag], wt] += np.uint32(1)
                lag += step_lag

    full_off = np.zeros(vocab_size + 1, dtype=np.int32)
    cap_e = max(np.int32(4096), np.int32(vocab_size * 8))
    full_tok = np.empty(cap_e, dtype=np.uint16)
    full_val = np.empty(cap_e, dtype=np.int32)
    n_e = np.int32(0)

    sc_tok = np.empty(vocab_size, dtype=np.uint16)
    sc_val = np.empty(vocab_size, dtype=np.float64)
    sc_rank = np.empty(vocab_size, dtype=np.float64)

    for w in range(vocab_size):
        full_off[w] = n_e
        c_tot_i = np.int64(0)
        for tg in range(vocab_size):
            c_tot_i += np.int64(counts_u32[w, tg])
        if c_tot_i == 0:
            continue
        c_tot = float(c_tot_i)
        n_cand = np.int32(0)
        for tg in range(vocab_size):
            cnt = np.int64(counts_u32[w, tg])
            if cnt >= min_count:
                exp_c = c_tot * p_uni[tg]
                lift = math.log((float(cnt) + alpha_smooth) / (exp_c + alpha_smooth))
                if lift > 0.04 or lift < -0.30:
                    sc_tok[n_cand] = np.uint16(tg)
                    sc_val[n_cand] = lift * scale
                    sc_rank[n_cand] = float(cnt) * abs(lift)
                    n_cand += 1
        if n_cand == 0:
            continue
        keep = n_cand if n_cand <= top_m else top_m
        if n_e + keep > cap_e:
            new_ce = max(cap_e * 2, n_e + keep)
            nt2 = np.empty(new_ce, dtype=np.uint16)
            nv2 = np.empty(new_ce, dtype=np.int32)
            nt2[:n_e] = full_tok[:n_e]
            nv2[:n_e] = full_val[:n_e]
            full_tok, full_val = nt2, nv2
            cap_e = new_ce
        if n_cand <= top_m:
            for ci in range(n_cand):
                full_tok[n_e] = sc_tok[ci]
                full_val[n_e] = np.int32(round(sc_val[ci] * _FP_SCALE))
                n_e += 1
        else:
            sub_ord = np.argsort(-sc_rank[:n_cand], kind="mergesort")
            for ci in range(top_m):
                si = sub_ord[ci]
                full_tok[n_e] = sc_tok[si]
                full_val[n_e] = np.int32(round(sc_val[si] * _FP_SCALE))
                n_e += 1

    full_off[vocab_size] = n_e
    return full_off, full_tok[:n_e].copy(), full_val[:n_e].copy()


def _build_skip_bigram_band_csr(
    w_seq: np.ndarray,
    vocab_size: np.int32,
    lag_lo: np.int32,
    lag_hi: np.int32,
    p_uni: np.ndarray,
    k2: np.ndarray,
    off2: np.ndarray,
    g2: np.ndarray,
    t2: np.ndarray,
    a2: np.ndarray,
    min_count: np.int32,
    top_m: np.int32,
    alpha_smooth: float,
    *,
    doc_pos: np.ndarray | None = None,
    counts_u32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense-indexed (0..V-1) CSR for lag band [lag_lo..lag_hi] skip-bigrams (exact uint32[V, V])."""
    del k2, off2, g2, t2, a2
    v_int = int(vocab_size)
    dp = doc_pos if doc_pos is not None else _compute_doc_pos_numba(w_seq, np.int32(v_int))
    cbuf = counts_u32 if counts_u32 is not None else np.empty((v_int, v_int), dtype=np.uint32)
    return _build_skip_bigram_band_dense_u32(
        w_seq,
        dp,
        np.int32(v_int),
        np.int32(lag_lo),
        np.int32(lag_hi),
        p_uni,
        np.int32(min_count),
        np.int32(top_m),
        float(alpha_smooth),
        cbuf,
    )


@numba.njit(cache=True)
def _extract_skip_trigram_pairs_with_docpos(
    w_seq: np.ndarray,
    doc_pos: np.ndarray,
    tok_to_c_mid: np.ndarray,
    lag_a: np.int32,
    lag_b: np.int32,
    use_cls_a: bool,
    use_cls_b: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact collision-free uint64 skip-trigram (a, b) -> w_t pairs reusing precomputed `doc_pos`."""
    n_seq = len(w_seq)
    max_lag = lag_a if lag_a > lag_b else lag_b
    m = np.int32(0)
    for i in range(n_seq):
        if doc_pos[i] >= max_lag:
            m += np.int32(1)
    ctx = np.empty(m, dtype=np.uint64)
    tgt = np.empty(m, dtype=np.uint16)
    j = np.int32(0)
    for i in range(n_seq):
        if doc_pos[i] >= max_lag:
            va = np.uint64(tok_to_c_mid[w_seq[i - lag_a]]) if use_cls_a else np.uint64(w_seq[i - lag_a])
            vb = np.uint64(tok_to_c_mid[w_seq[i - lag_b]]) if use_cls_b else np.uint64(w_seq[i - lag_b])
            ctx[j] = (va << np.uint64(16)) | vb
            tgt[j] = w_seq[i]
            j += np.int32(1)
    return ctx, tgt


@numba.njit(cache=True)
def _extract_skip_trigram_pairs(
    w_seq: np.ndarray,
    tok_to_c_mid: np.ndarray,
    vocab_size: np.int32,
    lag_a: np.int32,
    lag_b: np.int32,
    use_cls_a: bool,
    use_cls_b: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact collision-free uint64 skip-trigram (a, b) -> w_t pairs within docs."""
    doc_pos = _compute_doc_pos_numba(w_seq, vocab_size)
    return _extract_skip_trigram_pairs_with_docpos(
        w_seq, doc_pos, tok_to_c_mid, lag_a, lag_b, use_cls_a, use_cls_b
    )


@numba.njit(cache=True)
def _add_int32_csr(
    tok: np.int32,
    off: np.ndarray,
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    sign: np.int32,
    acc: np.ndarray,
) -> None:
    if tok < 0:
        return
    s = off[tok]
    e = off[tok + 1]
    if sign > 0:
        for ei in range(s, e):
            acc[t_arr[ei]] += v_arr[ei]
    else:
        for ei in range(s, e):
            acc[t_arr[ei]] -= v_arr[ei]


@numba.njit(cache=True)
def _add_u64_csr_f64(
    key: np.uint64,
    k_arr: np.ndarray,
    off: np.ndarray,
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    weight: float,
    out_f64: np.ndarray,
) -> None:
    if weight == 0.0 or len(k_arr) == 0:
        return
    hi = _bsearch_u64(k_arr, key)
    if hi < 0:
        return
    scale = weight * _INV_FP_SCALE
    for ei in range(off[hi], off[hi + 1]):
        out_f64[t_arr[ei]] += float(v_arr[ei]) * scale


@numba.njit(cache=True)
def _softmax_f64_to_f32(logits: np.ndarray, out_f32: np.ndarray) -> None:
    V = len(logits)
    mx = logits[0]
    for v in range(1, V):
        if logits[v] > mx:
            mx = logits[v]
    s = 0.0
    for v in range(V):
        ev = math.exp(logits[v] - mx)
        logits[v] = ev
        s += ev
    inv_s = 1.0 / s
    for v in range(V):
        out_f32[v] = np.float32(logits[v] * inv_s)


@numba.njit(cache=True)
def _snm_predict_step_single(
    hist65: np.ndarray,
    pos: np.int32,
    acc_midfar: np.ndarray,
    log_p_uni: np.ndarray,
    tok_to_c_mid: np.ndarray,
    # 3 near direct skip-bigram CSRs (lags 2, 3, 4)
    b0_off: np.ndarray, b0_t: np.ndarray, b0_v: np.ndarray,
    b1_off: np.ndarray, b1_t: np.ndarray, b1_v: np.ndarray,
    b2_off: np.ndarray, b2_t: np.ndarray, b2_v: np.ndarray,
    # 5 gap-1/2 word skip-trigram CSRs
    sw0_k: np.ndarray, sw0_off: np.ndarray, sw0_t: np.ndarray, sw0_v: np.ndarray,
    sw1_k: np.ndarray, sw1_off: np.ndarray, sw1_t: np.ndarray, sw1_v: np.ndarray,
    sw2_k: np.ndarray, sw2_off: np.ndarray, sw2_t: np.ndarray, sw2_v: np.ndarray,
    sw3_k: np.ndarray, sw3_off: np.ndarray, sw3_t: np.ndarray, sw3_v: np.ndarray,
    sw4_k: np.ndarray, sw4_off: np.ndarray, sw4_t: np.ndarray, sw4_v: np.ndarray,
    # 4 mixed word x class skip-trigram CSRs
    sm0_k: np.ndarray, sm0_off: np.ndarray, sm0_t: np.ndarray, sm0_v: np.ndarray,
    sm1_k: np.ndarray, sm1_off: np.ndarray, sm1_t: np.ndarray, sm1_v: np.ndarray,
    sm2_k: np.ndarray, sm2_off: np.ndarray, sm2_t: np.ndarray, sm2_v: np.ndarray,
    sm3_k: np.ndarray, sm3_off: np.ndarray, sm3_t: np.ndarray, sm3_v: np.ndarray,
    w_near: float,
    w_midfar: float,
    w_stw: float,
    w_stm: float,
    apply_softmax: bool,
    work_f64: np.ndarray,
    out_row: np.ndarray,
) -> None:
    V = len(log_p_uni)
    s_mf = w_midfar * _INV_FP_SCALE
    if apply_softmax:
        for v in range(V):
            work_f64[v] = log_p_uni[v] + float(acc_midfar[v]) * s_mf
    else:
        for v in range(V):
            work_f64[v] = float(acc_midfar[v]) * s_mf

    # Direct near skip-bigrams (lags 2, 3, 4)
    if w_near != 0.0:
        sn = w_near * _INV_FP_SCALE
        if pos >= 2:
            w2 = hist65[63]
            for ei in range(b0_off[w2], b0_off[w2 + 1]):
                work_f64[b0_t[ei]] += float(b0_v[ei]) * sn
        if pos >= 3:
            w3 = hist65[62]
            for ei in range(b1_off[w3], b1_off[w3 + 1]):
                work_f64[b1_t[ei]] += float(b1_v[ei]) * sn
        if pos >= 4:
            w4 = hist65[61]
            for ei in range(b2_off[w4], b2_off[w4 + 1]):
                work_f64[b2_t[ei]] += float(b2_v[ei]) * sn

    # 5 gap-1/2 word skip-trigrams
    if w_stw != 0.0 and pos >= 3:
        w1 = np.uint64(hist65[64])
        w2 = np.uint64(hist65[63])
        w3 = np.uint64(hist65[62])
        _add_u64_csr_f64((w3 << np.uint64(16)) | w1, sw0_k, sw0_off, sw0_t, sw0_v, w_stw, work_f64)
        _add_u64_csr_f64((w3 << np.uint64(16)) | w2, sw2_k, sw2_off, sw2_t, sw2_v, w_stw, work_f64)
        if pos >= 4:
            w4 = np.uint64(hist65[61])
            _add_u64_csr_f64((w4 << np.uint64(16)) | w1, sw1_k, sw1_off, sw1_t, sw1_v, w_stw, work_f64)
            _add_u64_csr_f64((w4 << np.uint64(16)) | w2, sw3_k, sw3_off, sw3_t, sw3_v, w_stw, work_f64)
        if pos >= 5:
            w5 = np.uint64(hist65[60])
            _add_u64_csr_f64((w5 << np.uint64(16)) | w1, sw4_k, sw4_off, sw4_t, sw4_v, w_stw, work_f64)

    # 4 mixed word x class skip-trigrams
    if w_stm != 0.0 and pos >= 2:
        w1 = np.uint64(hist65[64])
        w2 = np.uint64(hist65[63])
        c1 = np.uint64(tok_to_c_mid[hist65[64]])
        c2 = np.uint64(tok_to_c_mid[hist65[63]])
        _add_u64_csr_f64((w2 << np.uint64(16)) | c1, sm0_k, sm0_off, sm0_t, sm0_v, w_stm, work_f64)
        _add_u64_csr_f64((c2 << np.uint64(16)) | w1, sm1_k, sm1_off, sm1_t, sm1_v, w_stm, work_f64)
        if pos >= 3:
            w3 = np.uint64(hist65[62])
            c3 = np.uint64(tok_to_c_mid[hist65[62]])
            _add_u64_csr_f64((w3 << np.uint64(16)) | c1, sm2_k, sm2_off, sm2_t, sm2_v, w_stm, work_f64)
            _add_u64_csr_f64((c3 << np.uint64(16)) | w1, sm3_k, sm3_off, sm3_t, sm3_v, w_stm, work_f64)

    if apply_softmax:
        _softmax_f64_to_f32(work_f64, out_row)
    else:
        for v in range(V):
            out_row[v] = np.float32(work_f64[v])


@numba.njit(cache=True)
def _snm_observe_step_single(
    tok: np.int32,
    hist65: np.ndarray,
    pos: np.int32,
    acc_midfar: np.ndarray,
    b3_off: np.ndarray, b3_t: np.ndarray, b3_v: np.ndarray,
    b4_off: np.ndarray, b4_t: np.ndarray, b4_v: np.ndarray,
    b5_off: np.ndarray, b5_t: np.ndarray, b5_v: np.ndarray,
    b6_off: np.ndarray, b6_t: np.ndarray, b6_v: np.ndarray,
    b7_off: np.ndarray, b7_t: np.ndarray, b7_v: np.ndarray,
) -> np.int32:
    """Shift 65-token history and update exact int32 sliding windows for bands 3..7 (0 ULP drift)."""
    if pos >= 4:
        _add_int32_csr(hist65[61], b3_off, b3_t, b3_v, np.int32(1), acc_midfar)
    if pos >= 6:
        _add_int32_csr(hist65[59], b3_off, b3_t, b3_v, np.int32(-1), acc_midfar)
        _add_int32_csr(hist65[59], b4_off, b4_t, b4_v, np.int32(1), acc_midfar)
    if pos >= 10:
        _add_int32_csr(hist65[55], b4_off, b4_t, b4_v, np.int32(-1), acc_midfar)
        _add_int32_csr(hist65[55], b5_off, b5_t, b5_v, np.int32(1), acc_midfar)
    if pos >= 16:
        _add_int32_csr(hist65[49], b5_off, b5_t, b5_v, np.int32(-1), acc_midfar)
        _add_int32_csr(hist65[49], b6_off, b6_t, b6_v, np.int32(1), acc_midfar)
    if pos >= 32:
        _add_int32_csr(hist65[33], b6_off, b6_t, b6_v, np.int32(-1), acc_midfar)
        _add_int32_csr(hist65[33], b7_off, b7_t, b7_v, np.int32(1), acc_midfar)
    if pos >= 64:
        _add_int32_csr(hist65[1], b7_off, b7_t, b7_v, np.int32(-1), acc_midfar)

    for k in range(64):
        hist65[k] = hist65[k + 1]
    hist65[64] = tok
    return pos + np.int32(1)


@numba.njit(cache=True)
def _snm_predict_doc_numba(
    doc_tokens: np.ndarray,
    log_p_uni: np.ndarray,
    tok_to_c_mid: np.ndarray,
    b0_off: np.ndarray, b0_t: np.ndarray, b0_v: np.ndarray,
    b1_off: np.ndarray, b1_t: np.ndarray, b1_v: np.ndarray,
    b2_off: np.ndarray, b2_t: np.ndarray, b2_v: np.ndarray,
    b3_off: np.ndarray, b3_t: np.ndarray, b3_v: np.ndarray,
    b4_off: np.ndarray, b4_t: np.ndarray, b4_v: np.ndarray,
    b5_off: np.ndarray, b5_t: np.ndarray, b5_v: np.ndarray,
    b6_off: np.ndarray, b6_t: np.ndarray, b6_v: np.ndarray,
    b7_off: np.ndarray, b7_t: np.ndarray, b7_v: np.ndarray,
    sw0_k: np.ndarray, sw0_off: np.ndarray, sw0_t: np.ndarray, sw0_v: np.ndarray,
    sw1_k: np.ndarray, sw1_off: np.ndarray, sw1_t: np.ndarray, sw1_v: np.ndarray,
    sw2_k: np.ndarray, sw2_off: np.ndarray, sw2_t: np.ndarray, sw2_v: np.ndarray,
    sw3_k: np.ndarray, sw3_off: np.ndarray, sw3_t: np.ndarray, sw3_v: np.ndarray,
    sw4_k: np.ndarray, sw4_off: np.ndarray, sw4_t: np.ndarray, sw4_v: np.ndarray,
    sm0_k: np.ndarray, sm0_off: np.ndarray, sm0_t: np.ndarray, sm0_v: np.ndarray,
    sm1_k: np.ndarray, sm1_off: np.ndarray, sm1_t: np.ndarray, sm1_v: np.ndarray,
    sm2_k: np.ndarray, sm2_off: np.ndarray, sm2_t: np.ndarray, sm2_v: np.ndarray,
    sm3_k: np.ndarray, sm3_off: np.ndarray, sm3_t: np.ndarray, sm3_v: np.ndarray,
    w_near: float,
    w_midfar: float,
    w_stw: float,
    w_stm: float,
    apply_softmax: bool,
) -> np.ndarray:
    n = len(doc_tokens)
    V = len(log_p_uni)
    out = np.empty((n, V), dtype=np.float32)
    hist65 = np.full(65, -1, dtype=np.int32)
    acc_midfar = np.zeros(V, dtype=np.int32)
    work_f64 = np.empty(V, dtype=np.float64)
    pos = np.int32(0)

    for t in range(n):
        _snm_predict_step_single(
            hist65, pos, acc_midfar, log_p_uni, tok_to_c_mid,
            b0_off, b0_t, b0_v, b1_off, b1_t, b1_v, b2_off, b2_t, b2_v,
            sw0_k, sw0_off, sw0_t, sw0_v, sw1_k, sw1_off, sw1_t, sw1_v,
            sw2_k, sw2_off, sw2_t, sw2_v, sw3_k, sw3_off, sw3_t, sw3_v,
            sw4_k, sw4_off, sw4_t, sw4_v,
            sm0_k, sm0_off, sm0_t, sm0_v, sm1_k, sm1_off, sm1_t, sm1_v,
            sm2_k, sm2_off, sm2_t, sm2_v, sm3_k, sm3_off, sm3_t, sm3_v,
            w_near, w_midfar, w_stw, w_stm, apply_softmax, work_f64, out[t],
        )
        pos = _snm_observe_step_single(
            doc_tokens[t], hist65, pos, acc_midfar,
            b3_off, b3_t, b3_v, b4_off, b4_t, b4_v,
            b5_off, b5_t, b5_v, b6_off, b6_t, b6_v, b7_off, b7_t, b7_v,
        )
    return out


@numba.njit(nogil=True, cache=True)
def _snm_step_predict_range(
    active_idx: np.ndarray,
    start_j: np.int32,
    end_j: np.int32,
    hist65_2d: np.ndarray,
    pos_arr: np.ndarray,
    acc_midfar_2d: np.ndarray,
    log_p_uni: np.ndarray,
    tok_to_c_mid: np.ndarray,
    b0_off: np.ndarray, b0_t: np.ndarray, b0_v: np.ndarray,
    b1_off: np.ndarray, b1_t: np.ndarray, b1_v: np.ndarray,
    b2_off: np.ndarray, b2_t: np.ndarray, b2_v: np.ndarray,
    sw0_k: np.ndarray, sw0_off: np.ndarray, sw0_t: np.ndarray, sw0_v: np.ndarray,
    sw1_k: np.ndarray, sw1_off: np.ndarray, sw1_t: np.ndarray, sw1_v: np.ndarray,
    sw2_k: np.ndarray, sw2_off: np.ndarray, sw2_t: np.ndarray, sw2_v: np.ndarray,
    sw3_k: np.ndarray, sw3_off: np.ndarray, sw3_t: np.ndarray, sw3_v: np.ndarray,
    sw4_k: np.ndarray, sw4_off: np.ndarray, sw4_t: np.ndarray, sw4_v: np.ndarray,
    sm0_k: np.ndarray, sm0_off: np.ndarray, sm0_t: np.ndarray, sm0_v: np.ndarray,
    sm1_k: np.ndarray, sm1_off: np.ndarray, sm1_t: np.ndarray, sm1_v: np.ndarray,
    sm2_k: np.ndarray, sm2_off: np.ndarray, sm2_t: np.ndarray, sm2_v: np.ndarray,
    sm3_k: np.ndarray, sm3_off: np.ndarray, sm3_t: np.ndarray, sm3_v: np.ndarray,
    w_near: float,
    w_midfar: float,
    w_stw: float,
    w_stm: float,
    apply_softmax: bool,
    out_arr: np.ndarray,
) -> None:
    V = len(log_p_uni)
    work_f64 = np.empty(V, dtype=np.float64)
    for j in range(start_j, end_j):
        slot = active_idx[j]
        _snm_predict_step_single(
            hist65_2d[slot], pos_arr[slot], acc_midfar_2d[slot], log_p_uni, tok_to_c_mid,
            b0_off, b0_t, b0_v, b1_off, b1_t, b1_v, b2_off, b2_t, b2_v,
            sw0_k, sw0_off, sw0_t, sw0_v, sw1_k, sw1_off, sw1_t, sw1_v,
            sw2_k, sw2_off, sw2_t, sw2_v, sw3_k, sw3_off, sw3_t, sw3_v,
            sw4_k, sw4_off, sw4_t, sw4_v,
            sm0_k, sm0_off, sm0_t, sm0_v, sm1_k, sm1_off, sm1_t, sm1_v,
            sm2_k, sm2_off, sm2_t, sm2_v, sm3_k, sm3_off, sm3_t, sm3_v,
            w_near, w_midfar, w_stw, w_stm, apply_softmax, work_f64, out_arr[j],
        )


@numba.njit(cache=True)
def _snm_step_observe_batch_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    hist65_2d: np.ndarray,
    pos_arr: np.ndarray,
    acc_midfar_2d: np.ndarray,
    b3_off: np.ndarray, b3_t: np.ndarray, b3_v: np.ndarray,
    b4_off: np.ndarray, b4_t: np.ndarray, b4_v: np.ndarray,
    b5_off: np.ndarray, b5_t: np.ndarray, b5_v: np.ndarray,
    b6_off: np.ndarray, b6_t: np.ndarray, b6_v: np.ndarray,
    b7_off: np.ndarray, b7_t: np.ndarray, b7_v: np.ndarray,
) -> None:
    for j in range(len(active_idx)):
        slot = active_idx[j]
        pos_arr[slot] = _snm_observe_step_single(
            tokens[j], hist65_2d[slot], pos_arr[slot], acc_midfar_2d[slot],
            b3_off, b3_t, b3_v, b4_off, b4_t, b4_v,
            b5_off, b5_t, b5_v, b6_off, b6_t, b6_v, b7_off, b7_t, b7_v,
        )


@numba.njit(cache=True)
def _snm_eval_dev_sample_nll(
    docs_flat: np.ndarray,
    doc_starts: np.ndarray,
    sample_stride: np.int32,
    log_p_uni: np.ndarray,
    tok_to_c_mid: np.ndarray,
    b0_off: np.ndarray, b0_t: np.ndarray, b0_v: np.ndarray,
    b1_off: np.ndarray, b1_t: np.ndarray, b1_v: np.ndarray,
    b2_off: np.ndarray, b2_t: np.ndarray, b2_v: np.ndarray,
    b3_off: np.ndarray, b3_t: np.ndarray, b3_v: np.ndarray,
    b4_off: np.ndarray, b4_t: np.ndarray, b4_v: np.ndarray,
    b5_off: np.ndarray, b5_t: np.ndarray, b5_v: np.ndarray,
    b6_off: np.ndarray, b6_t: np.ndarray, b6_v: np.ndarray,
    b7_off: np.ndarray, b7_t: np.ndarray, b7_v: np.ndarray,
    sw0_k: np.ndarray, sw0_off: np.ndarray, sw0_t: np.ndarray, sw0_v: np.ndarray,
    sw1_k: np.ndarray, sw1_off: np.ndarray, sw1_t: np.ndarray, sw1_v: np.ndarray,
    sw2_k: np.ndarray, sw2_off: np.ndarray, sw2_t: np.ndarray, sw2_v: np.ndarray,
    sw3_k: np.ndarray, sw3_off: np.ndarray, sw3_t: np.ndarray, sw3_v: np.ndarray,
    sw4_k: np.ndarray, sw4_off: np.ndarray, sw4_t: np.ndarray, sw4_v: np.ndarray,
    sm0_k: np.ndarray, sm0_off: np.ndarray, sm0_t: np.ndarray, sm0_v: np.ndarray,
    sm1_k: np.ndarray, sm1_off: np.ndarray, sm1_t: np.ndarray, sm1_v: np.ndarray,
    sm2_k: np.ndarray, sm2_off: np.ndarray, sm2_t: np.ndarray, sm2_v: np.ndarray,
    sm3_k: np.ndarray, sm3_off: np.ndarray, sm3_t: np.ndarray, sm3_v: np.ndarray,
    w_near: float,
    w_midfar: float,
    w_stw: float,
    w_stm: float,
) -> float:
    V = len(log_p_uni)
    n_docs = len(doc_starts) - 1
    work_f64 = np.empty(V, dtype=np.float64)
    row_f32 = np.empty(V, dtype=np.float32)
    hist65 = np.empty(65, dtype=np.int32)
    acc_midfar = np.empty(V, dtype=np.int32)
    total_nll = 0.0
    total_cnt = np.int64(0)

    for di in range(n_docs):
        s0 = doc_starts[di]
        s1 = doc_starts[di + 1]
        hist65[:] = -1
        acc_midfar[:] = 0
        pos = np.int32(0)
        for p in range(s0, s1):
            wt = docs_flat[p]
            if (pos % sample_stride) == 0:
                _snm_predict_step_single(
                    hist65, pos, acc_midfar, log_p_uni, tok_to_c_mid,
                    b0_off, b0_t, b0_v, b1_off, b1_t, b1_v, b2_off, b2_t, b2_v,
                    sw0_k, sw0_off, sw0_t, sw0_v, sw1_k, sw1_off, sw1_t, sw1_v,
                    sw2_k, sw2_off, sw2_t, sw2_v, sw3_k, sw3_off, sw3_t, sw3_v,
                    sw4_k, sw4_off, sw4_t, sw4_v,
                    sm0_k, sm0_off, sm0_t, sm0_v, sm1_k, sm1_off, sm1_t, sm1_v,
                    sm2_k, sm2_off, sm2_t, sm2_v, sm3_k, sm3_off, sm3_t, sm3_v,
                    w_near, w_midfar, w_stw, w_stm, True, work_f64, row_f32,
                )
                pr = float(row_f32[wt])
                if pr < 1e-30:
                    pr = 1e-30
                total_nll -= math.log(pr)
                total_cnt += 1
            pos = _snm_observe_step_single(
                wt, hist65, pos, acc_midfar,
                b3_off, b3_t, b3_v, b4_off, b4_t, b4_v,
                b5_off, b5_t, b5_v, b6_off, b6_t, b6_v, b7_off, b7_t, b7_v,
            )
    return total_nll / float(max(total_cnt, np.int64(1)))


class SNMSkipPredictor:
    """Exact CSR lag-banded skip-bigrams (2..64), gap-1/2 skip-trigrams & mixed word x class skip-trigrams."""

    name: str = "snm_skip"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        classes: ClassHierarchy | None = None,
        *,
        min_count: int = 2,
        name: str = "snm_skip",
    ) -> None:
        self.name = name
        self.classes = classes
        self.min_count = int(min_count)
        self.vocab_size: int = 0
        self.n_tuned_scalars: int = 2
        self.w_near: float = 0.30
        self.w_midfar: float = 0.24
        self.w_stw: float = 0.45
        self.w_stm: float = 0.38
        self._fitted: bool = False
        self._hist65: np.ndarray = np.empty((0, 65), dtype=np.int32)
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)
        self._acc_midfar: np.ndarray = np.empty((0, 0), dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        self.vocab_size = int(vocab_size)
        if self.classes is None:
            self.classes = ClassHierarchy.fit(train_docs, self.vocab_size)

        w_bos = np.uint16(vocab_size)
        total_len = sum(len(d) + 1 for d in train_docs) + 1
        w_seq = np.empty(total_len, dtype=np.uint16)
        uni = np.zeros(vocab_size, dtype=np.int64)
        pos = 0
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            w_seq[pos] = w_bos
            pos += 1
            if len(arr) > 0:
                w_seq[pos : pos + len(arr)] = arr.astype(np.uint16)
                pos += len(arr)
                uni += np.bincount(arr, minlength=vocab_size)
        w_seq[pos] = w_bos

        p_uni = (uni.astype(np.float64) + 0.5) / float(uni.sum() + 0.5 * vocab_size)
        self._log_p_uni = np.log(p_uni)

        # Build exact KN-2 bigram baseline strictly on train_docs to residualize w_{t-1}-containing skip-trigrams
        k2, off2, g2, t2, a2, _ = _build_order_n_numba(w_seq, np.int32(vocab_size), np.int32(2), False)

        mc = np.int32(self.min_count)
        doc_pos = _compute_doc_pos_numba(w_seq, np.int32(vocab_size))
        counts_u32 = np.empty((vocab_size, vocab_size), dtype=np.uint32)
        self._bands = [
            _build_skip_bigram_band_csr(
                w_seq, np.int32(vocab_size), np.int32(lo), np.int32(hi),
                p_uni, k2, off2, g2, t2, a2, mc, np.int32(top_m), 5.0,
                doc_pos=doc_pos, counts_u32=counts_u32,
            )
            for (lo, hi, top_m) in _SKIP_BANDS
        ]
        del counts_u32
        gc.collect()

        # 5 gap-1/2 word skip-trigrams (residualize those containing w_{t-1} against KN-2 bigram!)
        c_mid = self.classes.tok_to_c_mid
        word_st_specs = [(3, 1, True), (4, 1, True), (3, 2, False), (4, 2, False), (5, 1, True)]
        self._sw = []
        for la, lb, rw1 in word_st_specs:
            ck, tg = _extract_skip_trigram_pairs_with_docpos(w_seq, doc_pos, c_mid, np.int32(la), np.int32(lb), False, False)
            self._sw.append(
                _build_topm_pmi_csr_u64(ck, tg, p_uni, k2, off2, g2, t2, a2, rw1, mc, np.int32(128), 4.0, 1.0)
            )
            del ck, tg
            gc.collect()

        # 4 mixed word x class skip-trigrams (residualize (c_{t-a}, w_{t-1}) against KN-2 bigram!)
        mix_st_specs = [
            (2, 1, False, True, False),
            (2, 1, True, False, True),
            (3, 1, False, True, False),
            (3, 1, True, False, True),
        ]
        self._sm = []
        for la, lb, ca, cb, rw1 in mix_st_specs:
            ck, tg = _extract_skip_trigram_pairs_with_docpos(w_seq, doc_pos, c_mid, np.int32(la), np.int32(lb), ca, cb)
            self._sm.append(
                _build_topm_pmi_csr_u64(ck, tg, p_uni, k2, off2, g2, t2, a2, rw1, mc, np.int32(128), 5.0, 1.0)
            )
            del ck, tg
            gc.collect()
        del doc_pos, w_seq, k2, off2, g2, t2, a2
        gc.collect()

        # Tune 2 scalar group weights (skip-bigrams, skip-trigrams) strictly on dev_docs via Powell
        if dev_docs:
            step_d = max(1, len(dev_docs) // 32)
            sub_docs = [np.ascontiguousarray(dev_docs[i], dtype=np.int32) for i in range(0, len(dev_docs), step_d) if len(dev_docs[i]) > 0]
            if sub_docs:
                docs_flat = np.concatenate(sub_docs)
                doc_starts = np.zeros(len(sub_docs) + 1, dtype=np.int32)
                doc_starts[1:] = np.cumsum([len(d) for d in sub_docs], dtype=np.int32)
                stride = np.int32(max(1, len(docs_flat) // 4096))

                def _obj(x: np.ndarray) -> float:
                    wsb = float(np.clip(x[0], 0.05, 2.0))
                    wst = float(np.clip(x[1], 0.05, 2.0))
                    return _snm_eval_dev_sample_nll(
                        docs_flat, doc_starts, stride, self._log_p_uni, c_mid,
                        *self._bands[0], *self._bands[1], *self._bands[2], *self._bands[3],
                        *self._bands[4], *self._bands[5], *self._bands[6], *self._bands[7],
                        *self._sw[0], *self._sw[1], *self._sw[2], *self._sw[3], *self._sw[4],
                        *self._sm[0], *self._sm[1], *self._sm[2], *self._sm[3],
                        wsb, 0.80 * wsb, wst, 0.85 * wst,
                    )

                x0 = np.array([0.30, 0.45], dtype=np.float64)
                res = minimize(
                    _obj,
                    x0,
                    method="Powell",
                    bounds=[(0.05, 2.0), (0.05, 2.0)],
                    options={"maxiter": 25, "maxfev": 60, "ftol": 1e-4},
                )
                wsb = float(np.clip(res.x[0], 0.05, 2.0))
                wst = float(np.clip(res.x[1], 0.05, 2.0))
                self.w_near = wsb
                self.w_midfar = 0.80 * wsb
                self.w_stw = wst
                self.w_stm = 0.85 * wst

        self._fitted = True

    def predict_doc_loglifts(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Return raw fp32 log-lift S_snm(w | h) without unigram prior or softmax (0.0 ULP doc==stream)."""
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        assert self.classes is not None
        return _snm_predict_doc_numba(
            toks, self._log_p_uni, self.classes.tok_to_c_mid,
            *self._bands[0], *self._bands[1], *self._bands[2], *self._bands[3],
            *self._bands[4], *self._bands[5], *self._bands[6], *self._bands[7],
            *self._sw[0], *self._sw[1], *self._sw[2], *self._sw[3], *self._sw[4],
            *self._sm[0], *self._sm[1], *self._sm[2], *self._sm[3],
            self.w_near, self.w_midfar, self.w_stw, self.w_stm, False,
        )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        assert self.classes is not None
        return _snm_predict_doc_numba(
            toks, self._log_p_uni, self.classes.tok_to_c_mid,
            *self._bands[0], *self._bands[1], *self._bands[2], *self._bands[3],
            *self._bands[4], *self._bands[5], *self._bands[6], *self._bands[7],
            *self._sw[0], *self._sw[1], *self._sw[2], *self._sw[3], *self._sw[4],
            *self._sm[0], *self._sm[1], *self._sm[2], *self._sm[3],
            self.w_near, self.w_midfar, self.w_stw, self.w_stm, True,
        )

    def reset_batch(self, batch_size: int) -> None:
        B = int(batch_size)
        self._hist65 = np.full((B, 65), -1, dtype=np.int32)
        self._pos = np.zeros(B, dtype=np.int32)
        self._acc_midfar = np.zeros((B, self.vocab_size), dtype=np.int32)

    def _step_predict_impl(self, active_idx: np.ndarray, apply_softmax: bool) -> np.ndarray:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        out = np.empty((len(idx), self.vocab_size), dtype=np.float32)
        if len(idx) == 0:
            return out
        assert self.classes is not None
        c_mid = self.classes.tok_to_c_mid

        def _chunk(s: int, e: int) -> None:
            _snm_step_predict_range(
                idx, np.int32(s), np.int32(e), self._hist65, self._pos, self._acc_midfar,
                self._log_p_uni, c_mid,
                *self._bands[0], *self._bands[1], *self._bands[2],
                *self._sw[0], *self._sw[1], *self._sw[2], *self._sw[3], *self._sw[4],
                *self._sm[0], *self._sm[1], *self._sm[2], *self._sm[3],
                self.w_near, self.w_midfar, self.w_stw, self.w_stm, apply_softmax, out,
            )

        _dispatch_nogil_chunks(len(idx), _chunk, min_per_worker=16)
        return out

    def step_predict_loglifts_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Streaming raw fp32 log-lift S_snm(w | h) (0.0 ULP doc==stream, zero softmax exp)."""
        return self._step_predict_impl(active_idx, False)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        return self._step_predict_impl(active_idx, True)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        _snm_step_observe_batch_numba(
            idx, toks, self._hist65, self._pos, self._acc_midfar,
            *self._bands[3], *self._bands[4], *self._bands[5], *self._bands[6], *self._bands[7],
        )


# ---------------------------------------------------------------------------
# 5. TriggerPredictor: Long-Range Lexical Triggers (1..512 tokens, IDF-weighted)
# ---------------------------------------------------------------------------
_TRIG_G_FAST: float = 0.975
_TRIG_G_SLOW: float = 0.992
_TRIG_RESCALE_PERIOD: int = 256


@numba.njit(cache=True)
def _trigger_observe_single(
    tok: np.int32,
    pos: np.int32,
    t_off: np.ndarray,
    t_tok: np.ndarray,
    t_val: np.ndarray,
    buf_fast: np.ndarray,
    buf_slow: np.ndarray,
    scale_fast: float,
    scale_slow: float,
    cnt_fast: float,
    cnt_slow: float,
) -> tuple[float, float, float, float, np.int32]:
    # Periodic deterministic rescaling prevents float drift & preserves 0.0 ULP doc==stream parity
    scale_fast *= _TRIG_G_FAST
    scale_slow *= _TRIG_G_SLOW
    cnt_fast *= _TRIG_G_FAST
    cnt_slow *= _TRIG_G_SLOW
    new_pos = pos + np.int32(1)
    if (new_pos % _TRIG_RESCALE_PERIOD) == 0:
        for v in range(len(buf_fast)):
            buf_fast[v] *= scale_fast
            buf_slow[v] *= scale_slow
        scale_fast = 1.0
        scale_slow = 1.0

    s = t_off[tok]
    e = t_off[tok + 1]
    if e > s:
        cnt_fast += 1.0
        cnt_slow += 1.0
        inv_f = 1.0 / scale_fast
        inv_s = 1.0 / scale_slow
        for ei in range(s, e):
            tv = t_tok[ei]
            w = float(t_val[ei])
            buf_fast[tv] += w * inv_f
            buf_slow[tv] += w * inv_s
    return scale_fast, scale_slow, cnt_fast, cnt_slow, new_pos


@numba.njit(cache=True)
def _trigger_predict_single(
    log_p_uni: np.ndarray,
    buf_fast: np.ndarray,
    buf_slow: np.ndarray,
    scale_fast: float,
    scale_slow: float,
    cnt_fast: float,
    cnt_slow: float,
    w_trig: float,
    apply_softmax: bool,
    work_f64: np.ndarray,
    out_row: np.ndarray,
) -> None:
    V = len(log_p_uni)
    # Active-trigger-count scale normalization keeps lift O(1) across article positions 1..10,000
    # (5x gain compensates for dividing by ~25..60 active triggers so PoE weight stays interior ~1.0)
    cf = 2.75 * w_trig * scale_fast / (cnt_fast + 4.0)
    cs = 2.25 * w_trig * scale_slow / (cnt_slow + 10.0)
    if apply_softmax:
        for v in range(V):
            work_f64[v] = log_p_uni[v] + cf * buf_fast[v] + cs * buf_slow[v]
        _softmax_f64_to_f32(work_f64, out_row)
    else:
        for v in range(V):
            out_row[v] = np.float32(cf * buf_fast[v] + cs * buf_slow[v])


@numba.njit(cache=True)
def _trigger_predict_doc_numba(
    doc_tokens: np.ndarray,
    log_p_uni: np.ndarray,
    t_off: np.ndarray,
    t_tok: np.ndarray,
    t_val: np.ndarray,
    w_trig: float,
    apply_softmax: bool,
) -> np.ndarray:
    n = len(doc_tokens)
    V = len(log_p_uni)
    out = np.empty((n, V), dtype=np.float32)
    buf_fast = np.zeros(V, dtype=np.float64)
    buf_slow = np.zeros(V, dtype=np.float64)
    work_f64 = np.empty(V, dtype=np.float64)
    sf = 1.0
    ss = 1.0
    nf = 0.0
    ns = 0.0
    pos = np.int32(0)

    for t in range(n):
        _trigger_predict_single(
            log_p_uni, buf_fast, buf_slow, sf, ss, nf, ns, w_trig, apply_softmax, work_f64, out[t]
        )
        sf, ss, nf, ns, pos = _trigger_observe_single(
            doc_tokens[t], pos, t_off, t_tok, t_val, buf_fast, buf_slow, sf, ss, nf, ns
        )
    return out


@numba.njit(nogil=True, cache=True)
def _trigger_step_predict_range(
    active_idx: np.ndarray,
    start_j: np.int32,
    end_j: np.int32,
    log_p_uni: np.ndarray,
    buf_fast_2d: np.ndarray,
    buf_slow_2d: np.ndarray,
    scale_fast_arr: np.ndarray,
    scale_slow_arr: np.ndarray,
    cnt_fast_arr: np.ndarray,
    cnt_slow_arr: np.ndarray,
    w_trig: float,
    apply_softmax: bool,
    out_arr: np.ndarray,
) -> None:
    V = len(log_p_uni)
    work_f64 = np.empty(V, dtype=np.float64)
    for j in range(start_j, end_j):
        slot = active_idx[j]
        _trigger_predict_single(
            log_p_uni,
            buf_fast_2d[slot],
            buf_slow_2d[slot],
            scale_fast_arr[slot],
            scale_slow_arr[slot],
            cnt_fast_arr[slot],
            cnt_slow_arr[slot],
            w_trig,
            apply_softmax,
            work_f64,
            out_arr[j],
        )


@numba.njit(cache=True)
def _trigger_step_observe_batch_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    pos_arr: np.ndarray,
    t_off: np.ndarray,
    t_tok: np.ndarray,
    t_val: np.ndarray,
    buf_fast_2d: np.ndarray,
    buf_slow_2d: np.ndarray,
    scale_fast_arr: np.ndarray,
    scale_slow_arr: np.ndarray,
    cnt_fast_arr: np.ndarray,
    cnt_slow_arr: np.ndarray,
) -> None:
    for j in range(len(active_idx)):
        slot = active_idx[j]
        sf, ss, nf, ns, np_ = _trigger_observe_single(
            tokens[j],
            pos_arr[slot],
            t_off, t_tok, t_val,
            buf_fast_2d[slot], buf_slow_2d[slot],
            scale_fast_arr[slot], scale_slow_arr[slot],
            cnt_fast_arr[slot], cnt_slow_arr[slot],
        )
        scale_fast_arr[slot] = sf
        scale_slow_arr[slot] = ss
        cnt_fast_arr[slot] = nf
        cnt_slow_arr[slot] = ns
        pos_arr[slot] = np_


@numba.njit(cache=True)
def _trigger_accum_u32_numba(
    docs_flat: np.ndarray,
    doc_starts: np.ndarray,
    vocab_size: np.int32,
    chunk_size: np.int32,
    is_content: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.int32]:
    """Single-pass exact uint32[V, V] chunk trigger co-occurrence accumulator (zero sparse OOM)."""
    cooc_u32 = np.zeros((vocab_size, vocab_size), dtype=np.uint32)
    trig_totals = np.zeros(vocab_size, dtype=np.int64)

    u_stamp = np.zeros(vocab_size, dtype=np.int32)
    u_cnt = np.zeros(vocab_size, dtype=np.int32)
    trig_stamp = np.zeros(vocab_size, dtype=np.int32)
    u_list = np.empty(chunk_size, dtype=np.int32)
    cur_cont = np.empty(chunk_size, dtype=np.int32)
    prev_cont = np.empty(chunk_size, dtype=np.int32)
    trig_list = np.empty(chunk_size * 2, dtype=np.int32)

    stamp = np.int32(0)
    c_idx = np.int32(0)
    n_docs = len(doc_starts) - 1

    for di in range(n_docs):
        ds0 = doc_starts[di]
        ds1 = doc_starts[di + 1]
        n_pc = np.int32(0)
        s = ds0
        while s < ds1:
            e = s + chunk_size
            if e > ds1:
                e = ds1
            stamp += np.int32(1)
            n_u = np.int32(0)
            n_cc = np.int32(0)
            for p in range(s, e):
                tok = docs_flat[p]
                if u_stamp[tok] != stamp:
                    u_stamp[tok] = stamp
                    u_cnt[tok] = np.int32(1)
                    u_list[n_u] = tok
                    n_u += np.int32(1)
                    if is_content[tok]:
                        cur_cont[n_cc] = tok
                        n_cc += np.int32(1)
                else:
                    u_cnt[tok] += np.int32(1)

            n_tr = np.int32(0)
            for i in range(n_pc):
                tok = prev_cont[i]
                if trig_stamp[tok] != stamp:
                    trig_stamp[tok] = stamp
                    trig_list[n_tr] = tok
                    n_tr += np.int32(1)
            for i in range(n_cc):
                tok = cur_cont[i]
                if trig_stamp[tok] != stamp:
                    trig_stamp[tok] = stamp
                    trig_list[n_tr] = tok
                    n_tr += np.int32(1)

            if n_tr > 0:
                blk_len = np.int64(e - s)
                for ti in range(n_tr):
                    ws = trig_list[ti]
                    trig_totals[ws] += blk_len
                    for ui in range(n_u):
                        wt = u_list[ui]
                        cooc_u32[ws, wt] += np.uint32(u_cnt[wt])
                c_idx += np.int32(1)

            for i in range(n_cc):
                prev_cont[i] = cur_cont[i]
            n_pc = n_cc
            s = e

    return cooc_u32, trig_totals, c_idx


@numba.njit(cache=True)
def _trigger_extract_csr_u32_numba(
    cooc_u32: np.ndarray,
    trig_totals: np.ndarray,
    is_content: np.ndarray,
    p_uni: np.ndarray,
    idf_norm: np.ndarray,
    min_count: np.int32,
    top_f: np.int32,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted top-M expected-KL (cnt * pmi) trigger CSR from exact uint32[V, V] matrix."""
    V = len(p_uni)
    t_off = np.zeros(V + 1, dtype=np.int32)
    cap_e = max(np.int32(4096), np.int32(V * 8))
    t_tok = np.empty(cap_e, dtype=np.uint16)
    t_val = np.empty(cap_e, dtype=np.float32)
    n_e = np.int32(0)

    sc_tok = np.empty(V, dtype=np.uint16)
    sc_val = np.empty(V, dtype=np.float32)
    sc_rank = np.empty(V, dtype=np.float64)

    for w_s in range(V):
        t_off[w_s] = n_e
        if (not is_content[w_s]) or trig_totals[w_s] <= 0:
            continue
        tot_w = float(trig_totals[w_s])
        idf_w = idf_norm[w_s]
        n_cand = np.int32(0)
        for wt in range(V):
            if wt == w_s:
                continue
            cnt = np.int64(cooc_u32[w_s, wt])
            if cnt >= min_count:
                exp_c = tot_w * p_uni[wt]
                pmi = math.log((float(cnt) + alpha) / (exp_c + alpha))
                if pmi > 0.05:
                    sc_tok[n_cand] = np.uint16(wt)
                    sc_val[n_cand] = np.float32(pmi * idf_w)
                    sc_rank[n_cand] = float(cnt) * pmi
                    n_cand += np.int32(1)
        if n_cand == 0:
            continue
        keep = n_cand if n_cand <= top_f else top_f
        if n_e + keep > cap_e:
            new_ce = max(cap_e * 2, n_e + keep)
            nt2 = np.empty(new_ce, dtype=np.uint16)
            nv2 = np.empty(new_ce, dtype=np.float32)
            nt2[:n_e] = t_tok[:n_e]
            nv2[:n_e] = t_val[:n_e]
            t_tok, t_val = nt2, nv2
            cap_e = new_ce
        if n_cand <= top_f:
            for ci in range(n_cand):
                t_tok[n_e] = sc_tok[ci]
                t_val[n_e] = sc_val[ci]
                n_e += np.int32(1)
        else:
            # Stable mergesort over strictly ascending sc_tok breaks ties identically to lexsort((cols, -kl))
            ord_top = np.argsort(-sc_rank[:n_cand], kind="mergesort")
            for ci in range(top_f):
                si = ord_top[ci]
                t_tok[n_e] = sc_tok[si]
                t_val[n_e] = sc_val[si]
                n_e += np.int32(1)

    t_off[V] = n_e
    return t_off, t_tok[:n_e].copy(), t_val[:n_e].copy()


class TriggerPredictor:
    """Long-range causal lexical trigger predictor (1..512 tok, expected-KL IDF-weighted followers)."""

    name: str = "triggers"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        min_count: int = 2,
        top_followers: int = 192,
        chunk_size: int = 256,
        w_trig: float = 1.0,
        name: str = "triggers",
    ) -> None:
        self.name = name
        self.min_count = int(min_count)
        self.top_followers = int(top_followers)
        self.chunk_size = int(chunk_size)
        self.w_trig: float = float(w_trig)
        self.n_tuned_scalars: int = 0
        self.vocab_size: int = 0
        self._fitted: bool = False
        self._buf_fast: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._buf_slow: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._sf: np.ndarray = np.empty(0, dtype=np.float64)
        self._ss: np.ndarray = np.empty(0, dtype=np.float64)
        self._nf: np.ndarray = np.empty(0, dtype=np.float64)
        self._ns: np.ndarray = np.empty(0, dtype=np.float64)
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del dev_docs  # Trigger strength is tuned as its PoE expert weight inside CountGatedPoE.
        self.vocab_size = int(vocab_size)
        V = self.vocab_size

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
        self._log_p_uni = np.log(p_uni)
        idf = np.log((float(n_docs) + 1.0) / (df.astype(np.float64) + 1.0))

        # Content-token filter: exclude top stopwords (appear in > 55% of docs or top-48 freq)
        top_stop = set(np.argsort(-uni)[: min(48, V // 8)].tolist())
        is_content = (df <= max(1, int(0.55 * n_docs))) & (uni >= max(1, self.min_count))
        for st in top_stop:
            is_content[st] = False
        mean_idf = float(idf[is_content].mean()) if np.any(is_content) else 1.0
        idf_norm = np.where(is_content, idf / max(mean_idf, 1e-6), 0.0)

        non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in train_docs if len(d) > 0]
        if not non_empty:
            self._t_off = np.zeros(V + 1, dtype=np.int32)
            self._t_tok = np.empty(0, dtype=np.uint16)
            self._t_val = np.empty(0, dtype=np.float32)
            self._fitted = True
            return

        docs_flat = np.concatenate(non_empty)
        doc_starts = np.zeros(len(non_empty) + 1, dtype=np.int32)
        doc_starts[1:] = np.cumsum([len(d) for d in non_empty], dtype=np.int32)
        cooc_u32, trig_totals, c_idx = _trigger_accum_u32_numba(
            docs_flat,
            doc_starts,
            np.int32(V),
            np.int32(self.chunk_size),
            np.ascontiguousarray(is_content, dtype=np.bool_),
        )
        del docs_flat, doc_starts
        if c_idx == 0:
            del cooc_u32
            self._t_off = np.zeros(V + 1, dtype=np.int32)
            self._t_tok = np.empty(0, dtype=np.uint16)
            self._t_val = np.empty(0, dtype=np.float32)
            self._fitted = True
            return

        self._t_off, self._t_tok, self._t_val = _trigger_extract_csr_u32_numba(
            cooc_u32,
            trig_totals,
            np.ascontiguousarray(is_content, dtype=np.bool_),
            p_uni,
            idf_norm,
            np.int32(self.min_count),
            np.int32(self.top_followers),
            10.0,
        )
        del cooc_u32
        gc.collect()
        self._fitted = True

    def predict_doc_loglifts(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Return raw fp32 log-lift S_trig(w | h) without unigram prior or softmax (0.0 ULP doc==stream)."""
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        return _trigger_predict_doc_numba(
            toks, self._log_p_uni, self._t_off, self._t_tok, self._t_val, self.w_trig, False
        )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        return _trigger_predict_doc_numba(
            toks, self._log_p_uni, self._t_off, self._t_tok, self._t_val, self.w_trig, True
        )

    def reset_batch(self, batch_size: int) -> None:
        B = int(batch_size)
        self._buf_fast = np.zeros((B, self.vocab_size), dtype=np.float64)
        self._buf_slow = np.zeros((B, self.vocab_size), dtype=np.float64)
        self._sf = np.ones(B, dtype=np.float64)
        self._ss = np.ones(B, dtype=np.float64)
        self._nf = np.zeros(B, dtype=np.float64)
        self._ns = np.zeros(B, dtype=np.float64)
        self._pos = np.zeros(B, dtype=np.int32)

    def _step_predict_impl(self, active_idx: np.ndarray, apply_softmax: bool) -> np.ndarray:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        out = np.empty((len(idx), self.vocab_size), dtype=np.float32)
        if len(idx) == 0:
            return out

        def _chunk(s: int, e: int) -> None:
            _trigger_step_predict_range(
                idx, np.int32(s), np.int32(e), self._log_p_uni,
                self._buf_fast, self._buf_slow, self._sf, self._ss,
                self._nf, self._ns, self.w_trig, apply_softmax, out,
            )

        _dispatch_nogil_chunks(len(idx), _chunk, min_per_worker=16)
        return out

    def step_predict_loglifts_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Streaming raw fp32 log-lift S_trig(w | h) (0.0 ULP doc==stream, zero softmax exp)."""
        return self._step_predict_impl(active_idx, False)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        return self._step_predict_impl(active_idx, True)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        _trigger_step_observe_batch_numba(
            idx, toks, self._pos, self._t_off, self._t_tok, self._t_val,
            self._buf_fast, self._buf_slow, self._sf, self._ss, self._nf, self._ns,
        )


# ---------------------------------------------------------------------------
# 6. CountGatedPoE: 4-Bin Context-Confidence Log-Linear Combiner (<= 30 Cap)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _context_bin_numba(kn_order: np.ndarray, cache_len: np.ndarray) -> np.ndarray:
    """Map (kn_order, cache_match_len) -> 4 coarse confidence bins in {0, 1, 2, 3}.

    Bin 0: cache_match_len >= 2
    Bin 1: cache_match_len < 2 and kn_order >= 4
    Bin 2: cache_match_len < 2 and kn_order in {2, 3}
    Bin 3: cache_match_len < 2 and kn_order <= 1
    """
    n = len(kn_order)
    bins = np.empty(n, dtype=np.int8)
    for i in range(n):
        if cache_len[i] >= 2:
            bins[i] = np.int8(0)
        elif kn_order[i] >= 4:
            bins[i] = np.int8(1)
        elif kn_order[i] >= 2:
            bins[i] = np.int8(2)
        else:
            bins[i] = np.int8(3)
    return bins


@numba.njit(nogil=True, cache=True)
def _poe_combine_gen_range(
    lps_3d: np.ndarray,
    bins: np.ndarray,
    expert_w: np.ndarray,
    bin_anchor_scale: np.ndarray,
    bin_e1_scale: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,
) -> None:
    """Strict fp64 log-linear PoE softmax on CPU -> fp32 normalized probabilities."""
    E, _, V = lps_3d.shape
    buf = np.empty(V, dtype=np.float64)
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = expert_w[0] * bin_anchor_scale[bi]
        for v in range(V):
            buf[v] = w0 * float(lps_3d[0, b, v])
        if E >= 2:
            w1 = expert_w[1] * bin_e1_scale[bi]
            if w1 != 0.0:
                for v in range(V):
                    buf[v] += w1 * float(lps_3d[1, b, v])
        for ei in range(2, E):
            we = expert_w[ei]
            if we != 0.0:
                for v in range(V):
                    buf[v] += we * float(lps_3d[ei, b, v])
        _softmax_f64_to_f32(buf, out_probs[b])


@numba.njit(nogil=True, cache=True)
def _poe_combine_2_range(
    lp0: np.ndarray,
    lp1: np.ndarray,
    bins: np.ndarray,
    w0_bin: np.ndarray,
    w1_bin: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,
) -> None:
    """Zero-copy 2-expert fp64 PoE softmax."""
    V = lp0.shape[1]
    buf = np.empty(V, dtype=np.float64)
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = w0_bin[bi]
        w1 = w1_bin[bi]
        for v in range(V):
            buf[v] = w0 * float(lp0[b, v]) + w1 * float(lp1[b, v])
        _softmax_f64_to_f32(buf, out_probs[b])


@numba.njit(nogil=True, cache=True)
def _poe_combine_3_range(
    lp0: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    bins: np.ndarray,
    w0_bin: np.ndarray,
    w1_bin: np.ndarray,
    w2: float,
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,
) -> None:
    """Zero-copy 3-expert fp64 PoE softmax (speeds up Tier0BlendPredictor Arms 5-7!)."""
    V = lp0.shape[1]
    buf = np.empty(V, dtype=np.float64)
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = w0_bin[bi]
        w1 = w1_bin[bi]
        if w2 != 0.0:
            for v in range(V):
                buf[v] = w0 * float(lp0[b, v]) + w1 * float(lp1[b, v]) + w2 * float(lp2[b, v])
        else:
            for v in range(V):
                buf[v] = w0 * float(lp0[b, v]) + w1 * float(lp1[b, v])
        _softmax_f64_to_f32(buf, out_probs[b])


@numba.njit(nogil=True, cache=True)
def _fused_sparse_poe_range(
    p0: np.ndarray,
    p1: np.ndarray,
    s2: np.ndarray,
    s3: np.ndarray,
    bins: np.ndarray,
    w0_bin: np.ndarray,
    w1_bin: np.ndarray,
    w2: float,
    w3: float,
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,
) -> None:
    """Fused nogil PoE over [prob p0, prob p1, raw lift s2, raw lift s3] -> fp32 probs.

    Eliminates 4x single-threaded np.log() and 115 MB np.stack() on every step of s2_b_sparse.
    Exact fp64 accumulation matching CountGatedPoE.combine_logprobs to float32 precision!
    """
    V = p0.shape[1]
    buf = np.empty(V, dtype=np.float64)
    use2 = w2 != 0.0
    use3 = w3 != 0.0
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = w0_bin[bi]
        w1 = w1_bin[bi]
        mx = -1e300
        for v in range(V):
            pv0 = float(p0[b, v])
            if pv0 < 1e-30:
                pv0 = 1e-30
            pv1 = float(p1[b, v])
            if pv1 < 1e-30:
                pv1 = 1e-30
            val = w0 * math.log(pv0) + w1 * math.log(pv1)
            if use2:
                val += w2 * float(s2[b, v])
            if use3:
                val += w3 * float(s3[b, v])
            buf[v] = val
            if val > mx:
                mx = val
        s = 0.0
        for v in range(V):
            ev = math.exp(buf[v] - mx)
            buf[v] = ev
            s += ev
        inv_s = 1.0 / s
        for v in range(V):
            out_probs[b, v] = np.float32(buf[v] * inv_s)


@numba.njit(nogil=True, cache=True)
def _fused_sparse_poe_rich_range(
    p0: np.ndarray,
    p1: np.ndarray,
    s2: np.ndarray,
    s3: np.ndarray,
    bins: np.ndarray,
    w0_bin: np.ndarray,
    w1_bin: np.ndarray,
    w2: float,
    w3: float,
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,
    out_stats: np.ndarray,
) -> None:
    """Fused 0-ULP CPU fp64 PoE + 12-col expert_stats (bit-identical p_comb vs _fused_sparse_poe_range).

    expert_stats columns (fp64):
      [0: H(p_comb), 1: max(p_comb), 2: top5_sum(p_comb), 3: H(p0), 4: H(p1),
       5: KL(p0||p1), 6: KL(p1||p0), 7: max(s2), 8: l2(s2), 9: max(s3), 10: l2(s3), 11: JS(p0, p1)]
    """
    V = p0.shape[1]
    buf = np.empty(V, dtype=np.float64)
    use2 = w2 != 0.0
    use3 = w3 != 0.0
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = w0_bin[bi]
        w1 = w1_bin[bi]
        mx = -1e300

        h0 = 0.0
        h1 = 0.0
        kl01 = 0.0
        kl10 = 0.0
        js01 = 0.0
        max_s2 = -1e300
        sum_s2_sq = 0.0
        max_s3 = -1e300
        sum_s3_sq = 0.0

        for v in range(V):
            pv0 = float(p0[b, v])
            if pv0 < 1e-30:
                pv0 = 1e-30
            pv1 = float(p1[b, v])
            if pv1 < 1e-30:
                pv1 = 1e-30
            lp0 = math.log(pv0)
            lp1 = math.log(pv1)
            v2 = float(s2[b, v])
            v3 = float(s3[b, v])

            val = w0 * lp0 + w1 * lp1
            if use2:
                val += w2 * v2
            if use3:
                val += w3 * v3
            buf[v] = val
            if val > mx:
                mx = val

            h0 -= pv0 * lp0
            h1 -= pv1 * lp1
            kl01 += pv0 * (lp0 - lp1)
            kl10 += pv1 * (lp1 - lp0)
            pm = 0.5 * (pv0 + pv1)
            lpm = math.log(pm)
            js01 += 0.5 * (pv0 * (lp0 - lpm) + pv1 * (lp1 - lpm))

            if v2 > max_s2:
                max_s2 = v2
            sum_s2_sq += v2 * v2
            if v3 > max_s3:
                max_s3 = v3
            sum_s3_sq += v3 * v3

        s = 0.0
        for v in range(V):
            ev = math.exp(buf[v] - mx)
            buf[v] = ev
            s += ev
        inv_s = 1.0 / s

        hc = 0.0
        t0 = 0.0
        t1 = 0.0
        t2 = 0.0
        t3 = 0.0
        t4 = 0.0
        for v in range(V):
            pc_f32 = np.float32(buf[v] * inv_s)
            out_probs[b, v] = pc_f32
            pc = float(pc_f32)
            pc_safe = pc if pc > 1e-30 else 1e-30
            hc -= pc * math.log(pc_safe)
            if pc > t4:
                if pc > t0:
                    t4 = t3; t3 = t2; t2 = t1; t1 = t0; t0 = pc
                elif pc > t1:
                    t4 = t3; t3 = t2; t2 = t1; t1 = pc
                elif pc > t2:
                    t4 = t3; t3 = t2; t2 = pc
                elif pc > t3:
                    t4 = t3; t3 = pc
                else:
                    t4 = pc

        out_stats[b, 0] = hc if hc > 0.0 else 0.0
        out_stats[b, 1] = t0
        out_stats[b, 2] = t0 + t1 + t2 + t3 + t4
        out_stats[b, 3] = h0 if h0 > 0.0 else 0.0
        out_stats[b, 4] = h1 if h1 > 0.0 else 0.0
        out_stats[b, 5] = kl01 if kl01 > 0.0 else 0.0
        out_stats[b, 6] = kl10 if kl10 > 0.0 else 0.0
        out_stats[b, 7] = max_s2 if V > 0 else 0.0
        out_stats[b, 8] = math.sqrt(sum_s2_sq)
        out_stats[b, 9] = max_s3 if V > 0 else 0.0
        out_stats[b, 10] = math.sqrt(sum_s3_sq)
        out_stats[b, 11] = js01 if js01 > 0.0 else 0.0


@numba.njit(nogil=True, cache=True)
def _poe_eval_nll_range(
    lps_3d: np.ndarray,
    targets: np.ndarray,
    bins: np.ndarray,
    expert_w: np.ndarray,
    bin_anchor_scale: np.ndarray,
    bin_e1_scale: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    per_row: np.ndarray,
) -> None:
    E, _, V = lps_3d.shape
    buf = np.empty(V, dtype=np.float64)
    for b in range(start_b, end_b):
        bi = bins[b]
        w0 = expert_w[0] * bin_anchor_scale[bi]
        w1 = expert_w[1] * bin_e1_scale[bi] if E >= 2 else 0.0
        mx = -1e300
        for v in range(V):
            val = w0 * float(lps_3d[0, b, v])
            if E >= 2 and w1 != 0.0:
                val += w1 * float(lps_3d[1, b, v])
            for ei in range(2, E):
                we = expert_w[ei]
                if we != 0.0:
                    val += we * float(lps_3d[ei, b, v])
            buf[v] = val
            if val > mx:
                mx = val
        sum_e = 0.0
        for v in range(V):
            sum_e += math.exp(buf[v] - mx)
        lse = mx + math.log(sum_e)
        per_row[b] = lse - buf[targets[b]]


def _poe_eval_nll_np(
    lps_3d: np.ndarray,
    targets: np.ndarray,
    bins: np.ndarray,
    expert_w: np.ndarray,
    bin_anchor_scale: np.ndarray,
    bin_e1_scale: np.ndarray,
) -> float:
    B = lps_3d.shape[1]
    per_row = np.empty(B, dtype=np.float64)
    _dispatch_nogil_chunks(
        B,
        lambda s, e: _poe_eval_nll_range(
            lps_3d, targets, bins, expert_w, bin_anchor_scale, bin_e1_scale,
            np.int32(s), np.int32(e), per_row,
        ),
        min_per_worker=64,
    )
    return float(per_row.mean())


class CountGatedPoE:
    """4-bin context-confidence log-linear Product-of-Experts combiner (Tier 0, Powell-tuned).

    Bin 0: cache_match_len >= 2
    Bin 1: cache_match_len < 2 and kn_order >= 4
    Bin 2: cache_match_len < 2 and kn_order in {2, 3}
    Bin 3: cache_match_len < 2 and kn_order <= 1
    """

    def __init__(
        self,
        n_experts: int,
        *,
        expert_weights: Sequence[float] | None = None,
        bin_anchor_scales: Sequence[float] | None = None,
        bin_e1_scales: Sequence[float] | None = None,
        fit_bin_scales: bool = True,
        couple_first_two: bool = False,
    ) -> None:
        if n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {n_experts}")
        if couple_first_two and (n_experts < 2 or not fit_bin_scales):
            raise ValueError("couple_first_two=True requires n_experts >= 2 and fit_bin_scales=True")
        self.n_experts: int = int(n_experts)
        self.fit_bin_scales: bool = bool(fit_bin_scales)
        self.couple_first_two: bool = bool(couple_first_two)
        if expert_weights is not None:
            self.expert_weights = np.asarray(expert_weights, dtype=np.float64).copy()
        else:
            w = np.full(self.n_experts, 0.25, dtype=np.float64)
            w[0] = 1.0
            self.expert_weights = w
        if bin_anchor_scales is not None:
            self.bin_anchor_scales = np.asarray(bin_anchor_scales, dtype=np.float64).copy()
        else:
            self.bin_anchor_scales = np.ones(4, dtype=np.float64)
        if bin_e1_scales is not None:
            self.bin_e1_scales = np.asarray(bin_e1_scales, dtype=np.float64).copy()
        elif self.couple_first_two:
            self.bin_e1_scales = np.clip(1.0 - self.bin_anchor_scales, 0.0, 1.0)
        else:
            self.bin_e1_scales = np.ones(4, dtype=np.float64)
        # Scalar count:
        # - couple_first_two=True: 4 alpha[0..3] + 1 total_T + (E - 2) remaining experts = (E - 1) + 4!
        # - fit_bin_scales=True (standard): (E - 1) expert_weights + 4 bin_anchor_scales.
        # - fit_bin_scales=False: E expert_weights (preserving self.bin_anchor_scales fixed!).
        self.n_tuned_scalars: int = (self.n_experts - 1) + 4 if self.fit_bin_scales else self.n_experts

    @staticmethod
    def context_bins(kn_order: np.ndarray, cache_len: np.ndarray) -> np.ndarray:
        return _context_bin_numba(
            np.ascontiguousarray(kn_order, dtype=np.int8),
            np.ascontiguousarray(cache_len, dtype=np.int16),
        )

    def fit_powell(
        self,
        expert_logprobs: Sequence[np.ndarray],
        targets: np.ndarray,
        kn_order: np.ndarray,
        cache_len: np.ndarray,
        *,
        prior_scalars: int = 0,
        max_total_scalars: int = GLOBAL_TIER0_SCALAR_CAP,
        maxiter: int = 60,
        maxfev: int = 280,
    ) -> float:
        """Fit expert weights (+ optional 4 bin scales) via derivative-free Powell on dev_docs."""
        if len(expert_logprobs) != self.n_experts:
            raise ValueError(f"Expected {self.n_experts} expert arrays, got {len(expert_logprobs)}")
        total_scalars = int(prior_scalars) + self.n_tuned_scalars
        if total_scalars > max_total_scalars:
            raise ValueError(
                f"Global Tier-0 scalar cap exceeded: {total_scalars} > {max_total_scalars}"
            )
        if self.n_tuned_scalars == 0:
            return 0.0

        lps_3d = np.ascontiguousarray(np.stack([np.asarray(lp, dtype=np.float32) for lp in expert_logprobs], axis=0))
        tgts = np.ascontiguousarray(targets, dtype=np.int32)
        bins = self.context_bins(kn_order, cache_len)
        n_ew = self.n_experts - 1
        fixed_bs = self.bin_anchor_scales.copy()
        fixed_be1 = self.bin_e1_scales.copy()

        def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ew = np.empty(self.n_experts, dtype=np.float64)
            bs = fixed_bs.copy()
            be1 = fixed_be1.copy()
            if self.couple_first_two:
                # Orthogonal 7-scalar parameterization for E=4:
                # x[0..3] = alpha[0..3] in [0, 1] (per-bin M1 vs ModelM mix),
                # x[4] = total_T in [0.3, 2.5], x[5..] = remaining expert weights.
                t_val = float(np.clip(x[4], 0.3, 2.5))
                ew[0] = t_val
                ew[1] = t_val
                for bi in range(4):
                    al = float(np.clip(x[bi], 0.0, 1.0))
                    bs[bi] = al
                    be1[bi] = 1.0 - al
                for ei in range(2, self.n_experts):
                    ew[ei] = float(np.clip(x[5 + (ei - 2)], 0.0, 5.0))
            elif self.fit_bin_scales:
                ew[0] = 1.0
                for i in range(n_ew):
                    ew[i + 1] = float(np.clip(x[i], 0.0, 5.0))
                for bi in range(4):
                    bs[bi] = float(np.clip(x[n_ew + bi], 0.1, 4.0))
            else:
                # Preserve custom self.bin_anchor_scales and self.bin_e1_scales intact!
                ew[0] = float(np.clip(x[0], 0.1, 4.0))
                for i in range(n_ew):
                    ew[i + 1] = float(np.clip(x[i + 1], 0.0, 5.0))
            return ew, bs, be1

        def _obj(x: np.ndarray) -> float:
            ew, bs, be1 = _unpack(x)
            return _poe_eval_nll_np(lps_3d, tgts, bins, ew, bs, be1)

        if self.couple_first_two:
            t0 = float(np.clip(self.expert_weights[0], 0.3, 2.5))
            x0_list = [float(np.clip(self.bin_anchor_scales[bi], 0.0, 1.0)) for bi in range(4)]
            x0_list.append(t0)
            x0_list.extend(float(np.clip(self.expert_weights[ei], 0.0, 5.0)) for ei in range(2, self.n_experts))
            bounds = [(0.0, 1.0)] * 4 + [(0.3, 2.5)] + [(0.0, 5.0)] * (self.n_experts - 2)
        elif self.fit_bin_scales:
            x0_list = [float(self.expert_weights[i + 1]) for i in range(n_ew)]
            x0_list.extend(float(self.bin_anchor_scales[bi]) for bi in range(4))
            bounds = [(0.0, 5.0)] * n_ew + [(0.1, 4.0)] * 4
        else:
            x0_list = [float(self.expert_weights[0])] + [float(self.expert_weights[i + 1]) for i in range(n_ew)]
            bounds = [(0.1, 4.0)] + [(0.0, 5.0)] * n_ew
        x0 = np.asarray(x0_list, dtype=np.float64)

        res = minimize(
            _obj,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": maxiter, "maxfev": maxfev, "ftol": 1e-5},
        )
        self.expert_weights, self.bin_anchor_scales, self.bin_e1_scales = _unpack(res.x)
        return float(res.fun)

    def combine_logprobs(
        self,
        expert_logprobs: Sequence[Any],
        kn_order: Any,
        cache_len: Any,
    ) -> Any:
        """Combine expert log-probs -> normalized fp32 probs (fp64 on CPU, strict fp32 on CUDA)."""
        if len(expert_logprobs) != self.n_experts:
            raise ValueError(f"Expected {self.n_experts} experts, got {len(expert_logprobs)}")
        first = expert_logprobs[0]

        # PyTorch path (supports CUDA strict fp32 / CPU fp64)
        if not isinstance(first, np.ndarray) and hasattr(first, "device") and hasattr(first, "softmax"):
            import torch

            dev = first.device
            is_cuda = dev.type == "cuda"
            work_dtype = torch.float32 if is_cuda else torch.float64

            ko = kn_order if isinstance(kn_order, torch.Tensor) else torch.as_tensor(kn_order, device=dev)
            cl = cache_len if isinstance(cache_len, torch.Tensor) else torch.as_tensor(cache_len, device=dev)
            bins = torch.where(
                cl >= 2,
                torch.zeros_like(ko, dtype=torch.long),
                torch.where(
                    ko >= 4,
                    torch.ones_like(ko, dtype=torch.long),
                    torch.where(
                        ko >= 2,
                        torch.full_like(ko, 2, dtype=torch.long),
                        torch.full_like(ko, 3, dtype=torch.long),
                    ),
                ),
            )
            bs_t = torch.as_tensor(self.bin_anchor_scales, device=dev, dtype=work_dtype)
            w0 = (float(self.expert_weights[0]) * bs_t[bins]).unsqueeze(-1)
            logits = w0 * first.to(dtype=work_dtype)
            if self.n_experts >= 2:
                be1_t = torch.as_tensor(self.bin_e1_scales, device=dev, dtype=work_dtype)
                w1 = (float(self.expert_weights[1]) * be1_t[bins]).unsqueeze(-1)
                logits = logits + w1 * expert_logprobs[1].to(device=dev, dtype=work_dtype)
            for ei in range(2, self.n_experts):
                we = float(self.expert_weights[ei])
                if we != 0.0:
                    logits = logits + we * expert_logprobs[ei].to(device=dev, dtype=work_dtype)
            probs = torch.softmax(logits, dim=-1)
            return probs.to(dtype=torch.float32)

        # NumPy CPU path (strict fp64 accumulation -> fp32 output, zero-copy for E=2,3)
        squeeze = first.ndim == 1
        arrs = [np.ascontiguousarray(lp, dtype=np.float32) for lp in expert_logprobs]
        if squeeze:
            arrs = [a[None, :] for a in arrs]
            ko_np = np.atleast_1d(np.asarray(kn_order, dtype=np.int8))
            cl_np = np.atleast_1d(np.asarray(cache_len, dtype=np.int16))
        else:
            ko_np = np.ascontiguousarray(kn_order, dtype=np.int8)
            cl_np = np.ascontiguousarray(cache_len, dtype=np.int16)

        B, V = arrs[0].shape
        if B == 0:
            return np.empty((0, V), dtype=np.float32)
        bins_np = self.context_bins(ko_np, cl_np)
        out = np.empty((B, V), dtype=np.float32)
        w0_bin = self.expert_weights[0] * self.bin_anchor_scales
        w1_bin = (
            self.expert_weights[1] * self.bin_e1_scales
            if self.n_experts >= 2
            else np.zeros(4, dtype=np.float64)
        )
        if self.n_experts == 2:
            _dispatch_nogil_chunks(
                B,
                lambda s, e: _poe_combine_2_range(
                    arrs[0], arrs[1], bins_np, w0_bin, w1_bin, np.int32(s), np.int32(e), out
                ),
                min_per_worker=16,
            )
        elif self.n_experts == 3:
            w2 = float(self.expert_weights[2])
            _dispatch_nogil_chunks(
                B,
                lambda s, e: _poe_combine_3_range(
                    arrs[0], arrs[1], arrs[2], bins_np, w0_bin, w1_bin, w2, np.int32(s), np.int32(e), out
                ),
                min_per_worker=16,
            )
        else:
            lps_3d = np.ascontiguousarray(np.stack(arrs, axis=0))
            _dispatch_nogil_chunks(
                B,
                lambda s, e: _poe_combine_gen_range(
                    lps_3d, bins_np, self.expert_weights, self.bin_anchor_scales, self.bin_e1_scales,
                    np.int32(s), np.int32(e), out,
                ),
                min_per_worker=16,
            )
        return out[0] if squeeze else out

    def combine_probs_and_lifts_4(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        s2: np.ndarray,
        s3: np.ndarray,
        kn_order: np.ndarray,
        cache_len: np.ndarray,
    ) -> np.ndarray:
        """Fused zero-copy nogil PoE over [prob p0, prob p1, raw lift s2, raw lift s3]."""
        if self.n_experts != 4:
            raise ValueError(f"Expected 4 experts, got {self.n_experts}")
        B, V = p0.shape
        if p1.shape != (B, V) or s2.shape != (B, V) or s3.shape != (B, V):
            raise ValueError(
                f"Shape mismatch in combine_probs_and_lifts_4: p0={p0.shape}, p1={p1.shape}, s2={s2.shape}, s3={s3.shape}"
            )
        if B == 0:
            return np.empty((0, V), dtype=np.float32)
        bins_np = self.context_bins(kn_order, cache_len)
        out = np.empty((B, V), dtype=np.float32)
        w0_bin = self.expert_weights[0] * self.bin_anchor_scales
        w1_bin = self.expert_weights[1] * self.bin_e1_scales
        w2 = float(self.expert_weights[2])
        w3 = float(self.expert_weights[3])
        _dispatch_nogil_chunks(
            B,
            lambda s, e: _fused_sparse_poe_range(
                p0, p1, s2, s3, bins_np, w0_bin, w1_bin, w2, w3, np.int32(s), np.int32(e), out
            ),
            min_per_worker=16,
        )
        return out

    def combine_probs_and_lifts_4_rich(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        s2: np.ndarray,
        s3: np.ndarray,
        kn_order: np.ndarray,
        cache_len: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fused zero-copy nogil PoE returning (p_comb fp32 (B, V), expert_stats fp64 (B, 12))."""
        if self.n_experts != 4:
            raise ValueError(f"Expected 4 experts, got {self.n_experts}")
        B, V = p0.shape
        if p1.shape != (B, V) or s2.shape != (B, V) or s3.shape != (B, V):
            raise ValueError(
                f"Shape mismatch in combine_probs_and_lifts_4: p0={p0.shape}, p1={p1.shape}, s2={s2.shape}, s3={s3.shape}"
            )
        if B == 0:
            return np.empty((0, V), dtype=np.float32), np.empty((0, 12), dtype=np.float64)
        bins_np = self.context_bins(kn_order, cache_len)
        out = np.empty((B, V), dtype=np.float32)
        stats = np.empty((B, 12), dtype=np.float64)
        w0_bin = self.expert_weights[0] * self.bin_anchor_scales
        w1_bin = self.expert_weights[1] * self.bin_e1_scales
        w2 = float(self.expert_weights[2])
        w3 = float(self.expert_weights[3])
        _dispatch_nogil_chunks(
            B,
            lambda s, e: _fused_sparse_poe_rich_range(
                p0, p1, s2, s3, bins_np, w0_bin, w1_bin, w2, w3, np.int32(s), np.int32(e), out, stats
            ),
            min_per_worker=16,
        )
        return out, stats

    def params_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "expert_weights": self.expert_weights.tolist(),
            "bin_anchor_scales": self.bin_anchor_scales.tolist(),
            "n_tuned_scalars": self.n_tuned_scalars,
        }
        if self.couple_first_two or not np.allclose(self.bin_e1_scales, 1.0):
            d["bin_e1_scales"] = self.bin_e1_scales.tolist()
        return d


# ---------------------------------------------------------------------------
# 7. CompositionalSparsePredictor (`s2_b_sparse`: M1 + M2 + CountGatedPoE)
# ---------------------------------------------------------------------------
@dataclass
class SparseSkipConfig:
    k_levels: tuple[int, ...] = (64, 256, 1024)
    exchange_iters: int = 5
    min_count: int = 2
    trigger_top_followers: int = 192
    trigger_chunk_size: int = 256
    poe_dev_sample_tokens: int = 10240
    seed: int = 20261123
    m1_cfg: ArticleCacheConfig | None = None

    @classmethod
    def smoke(cls) -> SparseSkipConfig:
        return cls(
            k_levels=(16, 32, 64),
            exchange_iters=3,
            min_count=1,
            trigger_top_followers=64,
            trigger_chunk_size=128,
            poe_dev_sample_tokens=1024,
            seed=20261123,
            m1_cfg=ArticleCacheConfig.smoke(),
        )

    @classmethod
    def full(cls) -> SparseSkipConfig:
        return cls(
            k_levels=(64, 256, 1024),
            exchange_iters=5,
            min_count=2,
            trigger_top_followers=192,
            trigger_chunk_size=256,
            poe_dev_sample_tokens=10240,
            seed=20261123,
            m1_cfg=ArticleCacheConfig.full(),
        )


def _safe_log_probs(probs: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(probs.astype(np.float32, copy=False), np.float32(1e-30)))


class CompositionalSparsePredictor:
    """M1 + M2 (`s2_b_sparse`): KN6+ArticleCache + ModelM + SNMSkip + Triggers + CountGatedPoE (Tier 0)."""

    name: str = "s2_b_sparse"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: SparseSkipConfig | None = None,
        m1: ArticleCachePredictor | None = None,
        *,
        classes: ClassHierarchy | None = None,
        name: str = "s2_b_sparse",
    ) -> None:
        self.cfg = cfg if cfg is not None else SparseSkipConfig.full()
        self.name = name
        self.m1: ArticleCachePredictor = (
            m1 if m1 is not None else ArticleCachePredictor(cfg=self.cfg.m1_cfg)
        )
        self._provided_classes: ClassHierarchy | None = classes
        self.classes: ClassHierarchy | None = classes
        self.model_m: ModelMPredictor | None = None
        self.snm_skip: SNMSkipPredictor | None = None
        self.trigger: TriggerPredictor | None = None
        self.poe: CountGatedPoE | None = None
        self.vocab_size: int = 0
        self.n_tuned_scalars: int = 0
        self._fitted: bool = False

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        vocab_int = int(vocab_size)
        if self._provided_classes is not None:
            if self._provided_classes.vocab_size != vocab_int:
                raise ValueError(
                    f"Provided ClassHierarchy vocab_size {self._provided_classes.vocab_size} != {vocab_int}"
                )
        self.vocab_size = vocab_int
        if not self.m1._fitted or self.m1.vocab_size != self.vocab_size:
            self.m1.fit(train_docs, dev_docs, self.vocab_size)

        if self._provided_classes is not None:
            self.classes = self._provided_classes
        else:
            self.classes = ClassHierarchy.fit(
                train_docs,
                self.vocab_size,
                k_levels=self.cfg.k_levels,
                n_iters=self.cfg.exchange_iters,
                seed=self.cfg.seed,
            )
        self.model_m = ModelMPredictor(classes=self.classes)
        self.model_m.fit(train_docs, dev_docs, self.vocab_size)

        self.snm_skip = SNMSkipPredictor(classes=self.classes, min_count=self.cfg.min_count)
        self.snm_skip.fit(train_docs, dev_docs, self.vocab_size)

        self.trigger = TriggerPredictor(
            min_count=self.cfg.min_count,
            top_followers=self.cfg.trigger_top_followers,
            chunk_size=self.cfg.trigger_chunk_size,
        )
        self.trigger.fit(train_docs, dev_docs, self.vocab_size)

        # 4 experts: [M1, ModelM, SNMSkip raw log-lift, Trigger raw log-lift].
        # Orthogonal 7-scalar CountGatedPoE (couple_first_two=True):
        # alpha[0..3] (per-bin M1 vs ModelM mix) + T + w_snm + w_trig = 7 scalars!
        # Total cumulative: 6 (M1) + 2 (ModelM) + 2 (SNMSkip) + 0 (Trigger) + 7 (PoE) = 17 <= 18!
        self._log_p_uni_f32 = self.snm_skip._log_p_uni.astype(np.float32)
        self.poe = CountGatedPoE(
            n_experts=4,
            expert_weights=[1.0, 1.0, 0.30, 0.45],
            bin_anchor_scales=[0.80, 0.60, 0.45, 0.30],
            fit_bin_scales=True,
            couple_first_two=True,
        )
        prior_scalars = (
            self.m1.n_tuned_scalars
            + self.model_m.n_tuned_scalars
            + self.snm_skip.n_tuned_scalars
            + self.trigger.n_tuned_scalars
        )
        if dev_docs:
            non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
            if non_empty:
                step_d = max(1, len(non_empty) // 32)
                chosen = non_empty[::step_d]
                total_chosen = sum(len(d) for d in chosen)
                tok_stride = max(1, total_chosen // max(1, self.cfg.poe_dev_sample_tokens))

                lp0_l, lp1_l, s2_l, s3_l = [], [], [], []
                tgt_l, ko_l, cl_l = [], [], []
                for d in chosen:
                    p0, ko, cl = self.m1.predict_doc_components(d)
                    p1 = self.model_m.predict_doc_probs(d)
                    s2 = self.snm_skip.predict_doc_loglifts(d)
                    s3 = self.trigger.predict_doc_loglifts(d)
                    sl = slice(0, len(d), tok_stride)
                    lp0_l.append(_safe_log_probs(p0[sl]))
                    lp1_l.append(_safe_log_probs(p1[sl]))
                    # Raw log-lifts are mathematically equivalent to log(softmax(log_p_uni + S)) - log_p_uni
                    # up to a row-wise constant (-log Z) that cancels identically in PoE softmax!
                    s2_l.append(s2[sl])
                    s3_l.append(s3[sl])
                    tgt_l.append(d[sl])
                    ko_l.append(ko[sl])
                    cl_l.append(cl[sl])

                self.poe.fit_powell(
                    [
                        np.concatenate(lp0_l, axis=0),
                        np.concatenate(lp1_l, axis=0),
                        np.concatenate(s2_l, axis=0),
                        np.concatenate(s3_l, axis=0),
                    ],
                    np.concatenate(tgt_l),
                    np.concatenate(ko_l),
                    np.concatenate(cl_l),
                    prior_scalars=prior_scalars,
                    max_total_scalars=18,
                    maxiter=60,
                    maxfev=300,
                )

        self.n_tuned_scalars = prior_scalars + self.poe.n_tuned_scalars
        if self.n_tuned_scalars > 18:
            raise AssertionError(
                f"CompositionalSparsePredictor exceeded 18-scalar budget: {self.n_tuned_scalars}"
            )
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("CompositionalSparsePredictor.fit() must be called before predicting")

    def predict_doc_components(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_s2b fp32 (N, V), kn_order int8 (N,), cache_match_len int16 (N,))."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
            )
        assert self.model_m is not None and self.snm_skip is not None
        assert self.trigger is not None and self.poe is not None
        p0, ko, cl = self.m1.predict_doc_components(toks)
        p1 = self.model_m.predict_doc_probs(toks)
        s2 = self.snm_skip.predict_doc_loglifts(toks)
        s3 = self.trigger.predict_doc_loglifts(toks)
        p_comb = self.poe.combine_probs_and_lifts_4(p0, p1, s2, s3, ko, cl)
        return p_comb, ko, cl

    def predict_doc_rich_components(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_s2b fp32 (N,V), kn_order i8 (N,), cache_len i16 (N,), expert_stats fp64 (N,12))."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
                np.empty((0, 12), dtype=np.float64),
            )
        assert self.model_m is not None and self.snm_skip is not None
        assert self.trigger is not None and self.poe is not None
        p0, ko, cl = self.m1.predict_doc_components(toks)
        p1 = self.model_m.predict_doc_probs(toks)
        s2 = self.snm_skip.predict_doc_loglifts(toks)
        s3 = self.trigger.predict_doc_loglifts(toks)
        p_comb, stats = self.poe.combine_probs_and_lifts_4_rich(p0, p1, s2, s3, ko, cl)
        return p_comb, ko, cl, stats

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p, _, _ = self.predict_doc_components(doc_tokens)
        return p

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        assert self.model_m is not None and self.snm_skip is not None and self.trigger is not None
        self.m1.reset_batch(batch_size)
        self.model_m.reset_batch(batch_size)
        self.snm_skip.reset_batch(batch_size)
        self.trigger.reset_batch(batch_size)

    def step_predict_components(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._check_fitted()
        assert self.model_m is not None and self.snm_skip is not None
        assert self.trigger is not None and self.poe is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        p0, ko, cl = self.m1.step_predict_components(idx)
        p1 = self.model_m.step_predict_batch(idx)
        s2 = self.snm_skip.step_predict_loglifts_batch(idx)
        s3 = self.trigger.step_predict_loglifts_batch(idx)
        p_comb = self.poe.combine_probs_and_lifts_4(p0, p1, s2, s3, ko, cl)
        return p_comb, ko, cl

    def step_predict_rich_components(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Streaming (p_s2b fp32 (B,V), kn_order i8, cache_len i16, expert_stats fp64 (B,12)) — 0.0 ULP parity."""
        self._check_fitted()
        assert self.model_m is not None and self.snm_skip is not None
        assert self.trigger is not None and self.poe is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        if len(idx) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
                np.empty((0, 12), dtype=np.float64),
            )
        p0, ko, cl = self.m1.step_predict_components(idx)
        p1 = self.model_m.step_predict_batch(idx)
        s2 = self.snm_skip.step_predict_loglifts_batch(idx)
        s3 = self.trigger.step_predict_loglifts_batch(idx)
        p_comb, stats = self.poe.combine_probs_and_lifts_4_rich(p0, p1, s2, s3, ko, cl)
        return p_comb, ko, cl, stats

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p, _, _ = self.step_predict_components(active_idx)
        return p

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self.model_m is not None and self.snm_skip is not None and self.trigger is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.m1.step_observe_batch(idx, toks)
        self.model_m.step_observe_batch(idx, toks)
        self.snm_skip.step_observe_batch(idx, toks)
        self.trigger.step_observe_batch(idx, toks)
