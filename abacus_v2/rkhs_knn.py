"""Zero-retrain 100M-state RKHS non-parametric kernel retrieval for Abacus v2 (Step 7 Track 7A).

Strictly Tier-1 non-neural retrieval (`tier="tier1"`, `exact_batch_stream_cdf=True`):
- Readout-aligned metric `P = Lambda^{1/2} E^T` from the top `d_key` `fp64` eigenpairs of
  `V_eff^T V_eff` (sign-canonicalized), so `||P (h - h')||_2^2` approximates logit-space distance.
- Frozen IVF-Flat datastore stored on scratch disk (`work/knn/` in production,
  never inside `out/`) with `fp32` keys, `int16`/`int32` next-token values, CSR inverted lists
  sorted by ascending `global_idx`, deterministic seeded k-means++ + full-batch Lloyd's k-means,
  and fail-closed SHA-256 verification on reload.
- Row-independent pure-Numba CPU `fp64` eval kernels (`0.0` ULP batch == stream parity, zero BLAS
  blocking variance, strict `(dist_f64, idx_i32)` total order matching `np.lexsort` bit-for-bit).
- Shared single-pass `ACBLv2` eval hub so `acbl` (dense), `ind` (sparse), and `knn` (sparse)
  evaluate `ACBLv2` once per document/step with guaranteed single observation per stream step.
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
import torch

from .acbl_v2 import _build_batch_lag_ids_numba
from .acbl_v2_features import (
    BILIN_STATE_IDX,
    N_STATE_CHANNELS,
    _normalize_u_keys_f64,
    build_flat_corpus_v2,
    compute_doc_batch_attn_v2_f32,
    compute_doc_batch_states_f32,
)
from .acbl_v2_scale import (
    _build_is_doc_start_mask,
    _h2d_cast,
    compute_doc_batch_attn_v2_gpu_tensor,
)
from .dasan import configure_determinism
from .slope_lab import (
    GatedExpertMix,
    SparseExpert,
    SparseQueryBatch,
    _compute_quantile_edges_3,
    _compute_quantile_edges_4,
    _sparse_target_probs_numba,
    solve_convex_simplex_mix,
)


# 8-point pre-registered log grid of tau / median(d_1)
TAU_REL_GRID: tuple[float, ...] = tuple(float(x) for x in np.geomspace(0.02, 4.0, 8))


def _rss_gb() -> float:
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / float(1024**3)
    except Exception:
        return 0.0


def _available_ram_bytes() -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        return 64 * (1024**3)


def _stream_file_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_p, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(path.suffix + ".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, path)


@dataclass
class RKHSKNNConfig:
    """Configuration for Track 7A RKHS IVF-Flat non-parametric kernel retrieval."""

    d_key: int = 64
    nlist: int = 32_768
    nprobe: int = 8
    top_k: int = 256
    kmeans_sample: int = 4_000_000
    kmeans_init_cap: int = 262_144
    kmeans_iters: int = 20
    extract_batch_tokens: int = 262_144
    assign_chunk_size: int = 4_096
    tau_rel_grid: tuple[float, ...] = TAU_REL_GRID
    seed: int = 20261201
    device: str = "cuda"

    @classmethod
    def full(cls, device: str = "cuda", d_key: int = 64) -> "RKHSKNNConfig":
        return cls(
            d_key=int(d_key),
            nlist=32_768,
            nprobe=8,
            top_k=256,
            kmeans_sample=4_000_000,
            kmeans_init_cap=262_144,
            kmeans_iters=20,
            extract_batch_tokens=262_144,
            assign_chunk_size=4_096,
            tau_rel_grid=TAU_REL_GRID,
            seed=20261201,
            device=str(device),
        )

    @classmethod
    def smoke(cls, device: str = "cpu") -> "RKHSKNNConfig":
        return cls(
            d_key=16,
            nlist=16,
            nprobe=4,
            top_k=32,
            kmeans_sample=8_192,
            kmeans_init_cap=4_096,
            kmeans_iters=6,
            extract_batch_tokens=16_384,
            assign_chunk_size=1_024,
            tau_rel_grid=TAU_REL_GRID,
            seed=20261201,
            device=str(device),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_key": int(self.d_key),
            "nlist": int(self.nlist),
            "nprobe": int(self.nprobe),
            "top_k": int(self.top_k),
            "kmeans_sample": int(self.kmeans_sample),
            "kmeans_init_cap": int(self.kmeans_init_cap),
            "kmeans_iters": int(self.kmeans_iters),
            "extract_batch_tokens": int(self.extract_batch_tokens),
            "assign_chunk_size": int(self.assign_chunk_size),
            "tau_rel_grid": [float(x) for x in self.tau_rel_grid],
            "seed": int(self.seed),
            "device": str(self.device),
        }


# ---------------------------------------------------------------------------
# 1. Readout-Aligned Metric P = Lambda^{1/2} E^T (fp64 eigh, sign-canonical)
# ---------------------------------------------------------------------------

def _canonical_sign_f64(mat: np.ndarray) -> np.ndarray:
    """Deterministically orient each column so its largest-magnitude entry is non-negative."""
    out = np.ascontiguousarray(mat, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        return out
    for j in range(out.shape[1]):
        col = out[:, j]
        i_max = int(np.argmax(np.abs(col)))
        if col[i_max] < 0.0:
            out[:, j] = -col
    return out


def compute_readout_metric_P(
    v_eff_f64: np.ndarray,
    d_key: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute readout-aligned projection `P = Lambda^{1/2} E^T` of shape `(d_key, d_out)` in `fp64`.

    `P^T P` is the best rank-`d_key` approximation to `V_eff^T V_eff`, so
    `||P (h - h')||_2^2` approximates the logit-space squared Euclidean distance
    `||V_eff (h - h')||_2^2`.
    """
    V = np.ascontiguousarray(v_eff_f64, dtype=np.float64)
    if V.ndim != 2:
        raise ValueError(f"Expected 2-D V_eff, got shape {V.shape}")
    d_out = int(V.shape[1])
    k = min(int(d_key), d_out)
    if k <= 0:
        raise ValueError(f"d_key must be >= 1, got {d_key}")

    G = V.T @ V
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals_desc = np.maximum(eigvals[order], 0.0)
    lam_top = eigvals_desc[:k]
    E_top = _canonical_sign_f64(eigvecs[:, order[:k]])
    P = np.ascontiguousarray(np.sqrt(lam_top)[:, None] * E_top.T, dtype=np.float64)

    tot_trace = float(eigvals_desc.sum())
    kept_trace = float(lam_top.sum())
    meta = {
        "d_key": int(k),
        "d_out": int(d_out),
        "total_trace": tot_trace,
        "kept_trace": kept_trace,
        "energy_captured": float(kept_trace / max(tot_trace, 1e-30)),
        "lam_max": float(lam_top[0]) if k > 0 else 0.0,
        "lam_min_kept": float(lam_top[-1]) if k > 0 else 0.0,
        "lam_top5": [float(x) for x in lam_top[: min(5, k)]],
    }
    return P, meta


# ---------------------------------------------------------------------------
# 2. Pure-Numba Row-Independent CPU fp64 Eval & Build Kernels (0.0 ULP!)
# ---------------------------------------------------------------------------

@numba.njit(parallel=True, cache=True)
def project_h_to_keys_f64(h_f32: np.ndarray, P_f64: np.ndarray) -> np.ndarray:
    """Row-independent CPU `fp64` projection `q = h @ P^T` (zero BLAS blocking variance -> 0.0 ULP)."""
    B = h_f32.shape[0]
    d_out = h_f32.shape[1]
    d_key = P_f64.shape[0]
    out = np.empty((B, d_key), dtype=np.float64)
    d4 = (d_out // 4) * 4
    for b in numba.prange(B):
        for k in range(d_key):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            s3 = 0.0
            for j in range(0, d4, 4):
                s0 += np.float64(h_f32[b, j]) * P_f64[k, j]
                s1 += np.float64(h_f32[b, j + 1]) * P_f64[k, j + 1]
                s2 += np.float64(h_f32[b, j + 2]) * P_f64[k, j + 2]
                s3 += np.float64(h_f32[b, j + 3]) * P_f64[k, j + 3]
            s = (s0 + s1) + (s2 + s3)
            for j in range(d4, d_out):
                s += np.float64(h_f32[b, j]) * P_f64[k, j]
            out[b, k] = s
    return out


@numba.njit(parallel=True, cache=True)
def select_nprobe_centroids_f64(
    q_f64: np.ndarray,
    centroids_f32: np.ndarray,
    nprobe: int,
) -> np.ndarray:
    """Row-independent CPU `fp64` centroid scan with exact `(dist_f64, cid_i32)` lexsort order."""
    B = q_f64.shape[0]
    d_key = q_f64.shape[1]
    C = centroids_f32.shape[0]
    np_eff = nprobe if nprobe < C else C
    out = np.empty((B, np_eff), dtype=np.int32)
    d4 = (d_key // 4) * 4

    for b in numba.prange(B):
        best_d = np.empty(np_eff, dtype=np.float64)
        best_c = np.empty(np_eff, dtype=np.int32)
        filled = np.int32(0)

        for c in range(C):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            s3 = 0.0
            for j in range(0, d4, 4):
                a0 = q_f64[b, j] - np.float64(centroids_f32[c, j])
                a1 = q_f64[b, j + 1] - np.float64(centroids_f32[c, j + 1])
                a2 = q_f64[b, j + 2] - np.float64(centroids_f32[c, j + 2])
                a3 = q_f64[b, j + 3] - np.float64(centroids_f32[c, j + 3])
                s0 += a0 * a0
                s1 += a1 * a1
                s2 += a2 * a2
                s3 += a3 * a3
            dist = (s0 + s1) + (s2 + s3)
            for j in range(d4, d_key):
                a = q_f64[b, j] - np.float64(centroids_f32[c, j])
                dist += a * a

            cid = np.int32(c)
            if filled < np_eff:
                pos = filled
                while pos > 0 and (
                    dist < best_d[pos - 1]
                    or (dist == best_d[pos - 1] and cid < best_c[pos - 1])
                ):
                    best_d[pos] = best_d[pos - 1]
                    best_c[pos] = best_c[pos - 1]
                    pos -= np.int32(1)
                best_d[pos] = dist
                best_c[pos] = cid
                filled += np.int32(1)
            else:
                last = np_eff - 1
                if dist < best_d[last] or (dist == best_d[last] and cid < best_c[last]):
                    pos = last
                    while pos > 0 and (
                        dist < best_d[pos - 1]
                        or (dist == best_d[pos - 1] and cid < best_c[pos - 1])
                    ):
                        best_d[pos] = best_d[pos - 1]
                        best_c[pos] = best_c[pos - 1]
                        pos -= np.int32(1)
                    best_d[pos] = dist
                    best_c[pos] = cid

        for p in range(np_eff):
            out[b, p] = best_c[p]
    return out


@numba.njit(cache=True)
def _heap_sift_down_worst(
    h_d: np.ndarray,
    h_g: np.ndarray,
    h_v: np.ndarray,
    start: np.int32,
    size: np.int32,
) -> None:
    """Max-heap sift-down where root is worst under strict total order `(dist_f64, gidx_i32)`."""
    pos = start
    while True:
        left = (pos << 1) + np.int32(1)
        if left >= size:
            break
        worst = left
        right = left + np.int32(1)
        if right < size:
            if h_d[right] > h_d[left] or (h_d[right] == h_d[left] and h_g[right] > h_g[left]):
                worst = right
        if h_d[worst] > h_d[pos] or (h_d[worst] == h_d[pos] and h_g[worst] > h_g[pos]):
            td = h_d[pos]
            tg = h_g[pos]
            tv = h_v[pos]
            h_d[pos] = h_d[worst]
            h_g[pos] = h_g[worst]
            h_v[pos] = h_v[worst]
            h_d[worst] = td
            h_g[worst] = tg
            h_v[worst] = tv
            pos = worst
        else:
            break


@numba.njit(parallel=True, cache=True)
def scan_candidates_topk_f64(
    q_f64: np.ndarray,
    probed_cids: np.ndarray,
    list_offsets: np.ndarray,
    keys_f32: np.ndarray,
    vals: np.ndarray,
    gidx_i32: np.ndarray,
    k_top: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row-independent CPU `fp64` IVF scan over `fp32` keys with exact `(dist, gidx)` lexsort top-K."""
    B = q_f64.shape[0]
    d_key = q_f64.shape[1]
    nprobe = probed_cids.shape[1]
    K = int(k_top)
    d4 = (d_key // 4) * 4

    out_d = np.zeros((B, K), dtype=np.float64)
    out_v = np.full((B, K), -1, dtype=np.int32)
    out_g = np.full((B, K), -1, dtype=np.int32)
    out_len = np.zeros(B, dtype=np.int32)

    for b in numba.prange(B):
        h_d = np.empty(K, dtype=np.float64)
        h_g = np.empty(K, dtype=np.int32)
        h_v = np.empty(K, dtype=np.int32)
        hsize = np.int32(0)

        for p in range(nprobe):
            cid = probed_cids[b, p]
            lo = list_offsets[cid]
            hi = list_offsets[cid + 1]
            for idx in range(lo, hi):
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                s3 = 0.0
                for j in range(0, d4, 4):
                    a0 = q_f64[b, j] - np.float64(keys_f32[idx, j])
                    a1 = q_f64[b, j + 1] - np.float64(keys_f32[idx, j + 1])
                    a2 = q_f64[b, j + 2] - np.float64(keys_f32[idx, j + 2])
                    a3 = q_f64[b, j + 3] - np.float64(keys_f32[idx, j + 3])
                    s0 += a0 * a0
                    s1 += a1 * a1
                    s2 += a2 * a2
                    s3 += a3 * a3
                dist = (s0 + s1) + (s2 + s3)
                for j in range(d4, d_key):
                    a = q_f64[b, j] - np.float64(keys_f32[idx, j])
                    dist += a * a

                g = gidx_i32[idx]
                v = np.int32(vals[idx])

                if hsize < K:
                    pos = hsize
                    h_d[pos] = dist
                    h_g[pos] = g
                    h_v[pos] = v
                    hsize += np.int32(1)
                    while pos > 0:
                        parent = (pos - np.int32(1)) >> 1
                        if h_d[pos] > h_d[parent] or (
                            h_d[pos] == h_d[parent] and h_g[pos] > h_g[parent]
                        ):
                            td = h_d[parent]
                            tg = h_g[parent]
                            tv = h_v[parent]
                            h_d[parent] = h_d[pos]
                            h_g[parent] = h_g[pos]
                            h_v[parent] = h_v[pos]
                            h_d[pos] = td
                            h_g[pos] = tg
                            h_v[pos] = tv
                            pos = parent
                        else:
                            break
                elif dist < h_d[0] or (dist == h_d[0] and g < h_g[0]):
                    h_d[0] = dist
                    h_g[0] = g
                    h_v[0] = v
                    _heap_sift_down_worst(h_d, h_g, h_v, np.int32(0), hsize)

        # Heapsort extraction -> strictly ascending `(dist_f64, gidx_i32)` order
        end = hsize - np.int32(1)
        while end > 0:
            td = h_d[0]
            tg = h_g[0]
            tv = h_v[0]
            h_d[0] = h_d[end]
            h_g[0] = h_g[end]
            h_v[0] = h_v[end]
            h_d[end] = td
            h_g[end] = tg
            h_v[end] = tv
            _heap_sift_down_worst(h_d, h_g, h_v, np.int32(0), end)
            end -= np.int32(1)

        out_len[b] = hsize
        for i in range(hsize):
            out_d[b, i] = h_d[i]
            out_v[b, i] = h_v[i]
            out_g[b, i] = h_g[i]

    return out_d, out_v, out_g, out_len


@numba.njit(parallel=True, cache=True)
def nw_sparse_from_topk_f64(
    topk_dists: np.ndarray,
    topk_vals: np.ndarray,
    topk_lens: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row-independent CPU `fp64` Nadaraya-Watson sparse distribution + diagnostics.

    Deduplicates tokens in deterministic ascending `(tok_id, dist_rank)` order and renormalizes
    active rows to exact sum `1.0` in `fp64`.
    """
    B = topk_dists.shape[0]
    K = topk_dists.shape[1]
    inv_tau = 1.0 / tau

    out_toks = np.full((B, K), -1, dtype=np.int32)
    out_probs = np.zeros((B, K), dtype=np.float64)
    out_lens = np.zeros(B, dtype=np.int32)
    out_dmin = np.zeros(B, dtype=np.float64)
    out_lse = np.zeros(B, dtype=np.float64)
    out_ent = np.zeros(B, dtype=np.float64)
    out_top1 = np.zeros(B, dtype=np.float64)

    for b in numba.prange(B):
        m = topk_lens[b]
        if m <= 0:
            continue

        d0 = topk_dists[b, 0]
        out_dmin[b] = d0

        w_arr = np.empty(m, dtype=np.float64)
        z_sum = 0.0
        for j in range(m):
            s = -(topk_dists[b, j] - d0) * inv_tau
            wj = math.exp(s) if s > -700.0 else 0.0
            w_arr[j] = wj
            z_sum += wj
        if z_sum <= 1e-300:
            w_arr[0] = 1.0
            z_sum = 1.0
        out_lse[b] = -d0 * inv_tau + math.log(z_sum)
        inv_z = 1.0 / z_sum

        # Sort (tok, rank, prob) by ascending (tok, rank) via exact stable insertion sort
        s_tok = np.empty(m, dtype=np.int32)
        s_rnk = np.empty(m, dtype=np.int32)
        s_prb = np.empty(m, dtype=np.float64)
        for j in range(m):
            tk = topk_vals[b, j]
            rk = np.int32(j)
            pr = w_arr[j] * inv_z
            pos = j
            while pos > 0 and (
                tk < s_tok[pos - 1] or (tk == s_tok[pos - 1] and rk < s_rnk[pos - 1])
            ):
                s_tok[pos] = s_tok[pos - 1]
                s_rnk[pos] = s_rnk[pos - 1]
                s_prb[pos] = s_prb[pos - 1]
                pos -= 1
            s_tok[pos] = tk
            s_rnk[pos] = rk
            s_prb[pos] = pr

        # Merge duplicate tokens deterministically in ascending rank order
        n_uniq = np.int32(0)
        cur_t = s_tok[0]
        cur_p = s_prb[0]
        for j in range(1, m):
            if s_tok[j] == cur_t:
                cur_p += s_prb[j]
            else:
                out_toks[b, n_uniq] = cur_t
                out_probs[b, n_uniq] = cur_p
                n_uniq += np.int32(1)
                cur_t = s_tok[j]
                cur_p = s_prb[j]
        out_toks[b, n_uniq] = cur_t
        out_probs[b, n_uniq] = cur_p
        n_uniq += np.int32(1)

        # Renormalize strictly to 1.0 in fp64 and compute entropy + top1_mass
        ps = 0.0
        for u in range(n_uniq):
            ps += out_probs[b, u]
        inv_ps = 1.0 / ps if ps > 1e-300 else 1.0
        ent = 0.0
        top1 = 0.0
        for u in range(n_uniq):
            pu = out_probs[b, u] * inv_ps
            out_probs[b, u] = pu
            if pu > top1:
                top1 = pu
            if pu > 1e-30:
                ent -= pu * math.log(pu)
        out_lens[b] = n_uniq
        out_ent[b] = ent
        out_top1[b] = top1

    return out_toks, out_probs, out_lens, out_dmin, out_lse, out_ent, out_top1


@numba.njit(cache=True)
def _accum_kmeans_centroids_f64(
    points_f32: np.ndarray,
    cids_i32: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-pass CPU `fp64` centroid sum & count accumulation (CSR-style, zero atomics)."""
    M = points_f32.shape[0]
    D = points_f32.shape[1]
    sums = np.zeros((nlist, D), dtype=np.float64)
    counts = np.zeros(nlist, dtype=np.int64)
    for i in range(M):
        c = cids_i32[i]
        counts[c] += np.int64(1)
        for j in range(D):
            sums[c, j] += np.float64(points_f32[i, j])
    return sums, counts


@numba.njit(cache=True)
def _csr_reorder_store_numba(
    keys_f32: np.ndarray,
    vals: np.ndarray,
    cids_i32: np.ndarray,
    list_offsets_i64: np.ndarray,
    sorted_keys_f32: np.ndarray,
    sorted_vals: np.ndarray,
    sorted_gidx_i32: np.ndarray,
) -> None:
    """Deterministic single-pass CSR counting-sort scatter preserving ascending `global_idx` per list."""
    N = keys_f32.shape[0]
    D = keys_f32.shape[1]
    nlist = len(list_offsets_i64) - 1
    write_ptr = np.empty(nlist, dtype=np.int64)
    for c in range(nlist):
        write_ptr[c] = list_offsets_i64[c]
    for i in range(N):
        c = cids_i32[i]
        pos = write_ptr[c]
        write_ptr[c] = pos + np.int64(1)
        sorted_gidx_i32[pos] = np.int32(i)
        sorted_vals[pos] = vals[i]
        for j in range(D):
            sorted_keys_f32[pos, j] = keys_f32[i, j]


@numba.njit(parallel=True, cache=True)
def _cpu_assign_nearest_f64(
    points_f32: np.ndarray,
    centroids_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic CPU `fp64` nearest-centroid assignment for Lloyd's k-means on CPU."""
    M = points_f32.shape[0]
    D = points_f32.shape[1]
    C = centroids_f32.shape[0]
    d4 = (D // 4) * 4
    cids = np.empty(M, dtype=np.int32)
    min_d = np.empty(M, dtype=np.float64)
    for i in numba.prange(M):
        best_d = 1e300
        best_c = np.int32(0)
        for c in range(C):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            s3 = 0.0
            for j in range(0, d4, 4):
                a0 = np.float64(points_f32[i, j]) - np.float64(centroids_f32[c, j])
                a1 = np.float64(points_f32[i, j + 1]) - np.float64(centroids_f32[c, j + 1])
                a2 = np.float64(points_f32[i, j + 2]) - np.float64(centroids_f32[c, j + 2])
                a3 = np.float64(points_f32[i, j + 3]) - np.float64(centroids_f32[c, j + 3])
                s0 += a0 * a0
                s1 += a1 * a1
                s2 += a2 * a2
                s3 += a3 * a3
            dist = (s0 + s1) + (s2 + s3)
            for j in range(d4, D):
                a = np.float64(points_f32[i, j]) - np.float64(centroids_f32[c, j])
                dist += a * a
            if dist < best_d:
                best_d = dist
                best_c = np.int32(c)
        cids[i] = best_c
        min_d[i] = best_d
    return cids, min_d


@numba.njit(parallel=True, cache=True)
def _update_min_dist_sq_cpu_f64(
    points_f32: np.ndarray,
    center_f64: np.ndarray,
    min_d2: np.ndarray,
) -> None:
    M = points_f32.shape[0]
    D = points_f32.shape[1]
    for i in numba.prange(M):
        s = 0.0
        for j in range(D):
            a = np.float64(points_f32[i, j]) - center_f64[j]
            s += a * a
        if s < min_d2[i]:
            min_d2[i] = s


def _kmeans_pp_init(
    points_f32: np.ndarray,
    nlist: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Deterministic seeded D^2 k-means++ initialization (CPU fp64 on CPU; exact 2-level block D^2 on CUDA)."""
    M, D = points_f32.shape
    K = int(nlist)
    rng = np.random.default_rng(int(seed))
    chosen = np.empty(K, dtype=np.int64)
    used = np.zeros(M, dtype=np.bool_)

    c0 = int(rng.integers(0, M))
    chosen[0] = c0
    used[c0] = True
    if K == 1:
        return np.ascontiguousarray(points_f32[chosen], dtype=np.float32)

    if device.type == "cuda":
        # Two-level exact block-sum D^2 sampling on GPU fp32 (TF32=False, zero cumsum/searchsorted/multinomial!)
        blk = 512
        n_blk = (M + blk - 1) // blk
        m_pad = n_blk * blk
        x_t = torch.from_numpy(np.ascontiguousarray(points_f32, dtype=np.float32)).to(device)
        x_n2 = (x_t * x_t).sum(dim=1)
        min_d2 = torch.full((m_pad,), float("inf"), device=device, dtype=torch.float32)
        min_d2[M:] = 0.0

        c_vec = x_t[c0]
        d2 = (x_n2 + (c_vec * c_vec).sum() - 2.0 * (x_t @ c_vec)).clamp_min_(0.0)
        min_d2[:M] = d2
        min_d2[c0] = 0.0

        next_unused = 0
        for ci in range(1, K):
            blk_sums = min_d2.view(n_blk, blk).sum(dim=1).double().cpu().numpy()
            tot = float(blk_sums.sum())
            if tot <= 1e-30 or not math.isfinite(tot):
                while next_unused < M and used[next_unused]:
                    next_unused += 1
                pick = next_unused
            else:
                u1 = float(rng.random()) * tot
                cs_b = np.cumsum(blk_sums)
                bi = int(np.searchsorted(cs_b, u1, side="right"))
                if bi >= n_blk:
                    bi = n_blk - 1
                lo = bi * blk
                hi = min(M, lo + blk)
                sub_w = min_d2[lo:hi].double().cpu().numpy()
                sub_tot = float(sub_w.sum())
                if sub_tot <= 1e-30:
                    while next_unused < M and used[next_unused]:
                        next_unused += 1
                    pick = next_unused
                else:
                    u2 = float(rng.random()) * sub_tot
                    cs_s = np.cumsum(sub_w)
                    off = int(np.searchsorted(cs_s, u2, side="right"))
                    if off >= (hi - lo):
                        off = hi - lo - 1
                    pick = lo + off
                    if used[pick]:
                        while next_unused < M and used[next_unused]:
                            next_unused += 1
                        pick = next_unused
            chosen[ci] = pick
            used[pick] = True
            c_vec = x_t[pick]
            d2 = (x_n2 + (c_vec * c_vec).sum() - 2.0 * (x_t @ c_vec)).clamp_min_(0.0)
            torch.minimum(min_d2[:M], d2, out=min_d2[:M])
            min_d2[pick] = 0.0

        del x_t, x_n2, min_d2, d2
        return np.ascontiguousarray(points_f32[chosen], dtype=np.float32)

    # Exact CPU fp64 k-means++
    min_d2 = np.full(M, np.inf, dtype=np.float64)
    _update_min_dist_sq_cpu_f64(points_f32, points_f32[c0].astype(np.float64), min_d2)
    min_d2[c0] = 0.0
    next_unused = 0
    for ci in range(1, K):
        tot = float(min_d2.sum())
        if tot <= 1e-30 or not math.isfinite(tot):
            while next_unused < M and used[next_unused]:
                next_unused += 1
            pick = next_unused
        else:
            u = float(rng.random()) * tot
            cs = np.cumsum(min_d2)
            pick = int(np.searchsorted(cs, u, side="right"))
            if pick >= M:
                pick = M - 1
            if used[pick]:
                while next_unused < M and used[next_unused]:
                    next_unused += 1
                pick = next_unused
        chosen[ci] = pick
        used[pick] = True
        _update_min_dist_sq_cpu_f64(points_f32, points_f32[pick].astype(np.float64), min_d2)
        min_d2[pick] = 0.0
    return np.ascontiguousarray(points_f32[chosen], dtype=np.float32)


@torch.no_grad()
def _assign_keys_to_centroids(
    keys_f32: np.ndarray,
    centroids_f32: np.ndarray,
    *,
    chunk_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign every row of `keys_f32` to its nearest centroid (`argmin`, tie-break lowest cid)."""
    N = int(keys_f32.shape[0])
    if device.type != "cuda":
        return _cpu_assign_nearest_f64(
            np.ascontiguousarray(keys_f32, dtype=np.float32),
            np.ascontiguousarray(centroids_f32, dtype=np.float32),
        )

    cids = np.empty(N, dtype=np.int32)
    min_d = np.empty(N, dtype=np.float64)
    c_t = torch.from_numpy(np.ascontiguousarray(centroids_f32, dtype=np.float32)).to(device)
    c_t_T = c_t.t().contiguous()
    c_n2 = (c_t * c_t).sum(dim=1)  # (C,)

    cs = max(256, int(chunk_size))
    for s0 in range(0, N, cs):
        s1 = min(N, s0 + cs)
        x_t = torch.from_numpy(np.ascontiguousarray(keys_f32[s0:s1], dtype=np.float32)).to(device)
        x_n2 = (x_t * x_t).sum(dim=1, keepdim=True)  # (b, 1)
        dists = (x_n2 + c_n2[None, :] - 2.0 * (x_t @ c_t_T)).clamp_min_(0.0)
        d_min_t, cid_t = torch.min(dists, dim=1)
        cids[s0:s1] = cid_t.to(dtype=torch.int32).cpu().numpy()
        min_d[s0:s1] = d_min_t.double().cpu().numpy()
        del x_t, x_n2, dists, d_min_t, cid_t
    del c_t, c_t_T, c_n2
    return cids, min_d


@torch.no_grad()
def fit_ivf_kmeans_and_assign(
    keys_f32: np.ndarray,
    nlist: int,
    *,
    kmeans_sample: int = 4_000_000,
    kmeans_init_cap: int = 262_144,
    kmeans_iters: int = 20,
    assign_chunk_size: int = 4_096,
    seed: int = 20261201,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build frozen IVF centroids by seeded k-means++ + full-batch Lloyd's k-means, then assign all keys."""
    t0 = time.perf_counter()
    N, D = int(keys_f32.shape[0]), int(keys_f32.shape[1])
    if N <= 0:
        raise ValueError("Cannot build IVF index over zero keys")
    nlist_eff = min(int(nlist), N)
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # 1. Deterministic stride sample for Lloyd's k-means
    m_samp = min(N, max(int(kmeans_sample), nlist_eff))
    if m_samp == N:
        sample = np.ascontiguousarray(keys_f32, dtype=np.float32)
    else:
        samp_idx = np.linspace(0, N - 1, m_samp, dtype=np.int64)
        sample = np.ascontiguousarray(keys_f32[samp_idx], dtype=np.float32)

    # 2. Seeded k-means++ init on deterministic stride sub-sample (full sample when m_samp <= cap)
    m_init = min(int(sample.shape[0]), max(int(kmeans_init_cap), 4 * nlist_eff))
    if m_init == int(sample.shape[0]):
        init_pts = sample
    else:
        init_idx = np.linspace(0, int(sample.shape[0]) - 1, m_init, dtype=np.int64)
        init_pts = np.ascontiguousarray(sample[init_idx], dtype=np.float32)

    t_init = time.perf_counter()
    centroids = _kmeans_pp_init(init_pts, nlist_eff, seed=int(seed), device=dev)
    init_secs = time.perf_counter() - t_init
    if init_pts is not sample:
        del init_pts

    # 3. Full-batch Lloyd's iterations (GPU fp32 assignment + CPU fp64 centroid reduction)
    inertia_trace: list[float] = []
    empty_reseeds_total = 0
    for it in range(int(kmeans_iters)):
        s_cids, s_min_d = _assign_keys_to_centroids(
            sample, centroids, chunk_size=assign_chunk_size, device=dev
        )
        inertia = float(np.mean(s_min_d))
        inertia_trace.append(inertia)

        sums, counts = _accum_kmeans_centroids_f64(sample, s_cids, nlist_eff)
        new_c = np.empty((nlist_eff, D), dtype=np.float32)
        empty_cids = np.nonzero(counts == 0)[0]
        non_empty = counts > 0
        if np.any(non_empty):
            new_c[non_empty] = (sums[non_empty] / counts[non_empty, None].astype(np.float64)).astype(
                np.float32
            )
        if len(empty_cids) > 0:
            empty_reseeds_total += int(len(empty_cids))
            # Deterministically re-seed empty clusters to highest-residual sample points (tie-break lowest idx)
            far_order = np.lexsort((np.arange(len(s_min_d), dtype=np.int64), -s_min_d))
            for r_i, ec in enumerate(empty_cids.tolist()):
                new_c[ec] = sample[int(far_order[r_i % len(far_order)])]
        centroids = np.ascontiguousarray(new_c, dtype=np.float32)
        del s_cids, s_min_d, sums, counts

    if sample is not keys_f32:
        del sample
    gc.collect()
    lloyd_secs = time.perf_counter() - t0 - init_secs

    # 4. Assign all N keys to final frozen centroids
    t_asg = time.perf_counter()
    all_cids, all_min_d = _assign_keys_to_centroids(
        keys_f32, centroids, chunk_size=assign_chunk_size, device=dev
    )
    final_mean_d2 = float(np.mean(all_min_d))
    del all_min_d
    assign_secs = time.perf_counter() - t_asg

    diag = {
        "n_keys": int(N),
        "d_key": int(D),
        "nlist": int(nlist_eff),
        "kmeans_sample_size": int(m_samp),
        "kmeans_init_size": int(m_init),
        "kmeans_iters": int(kmeans_iters),
        "init_secs": round(init_secs, 2),
        "lloyd_secs": round(lloyd_secs, 2),
        "assign_secs": round(assign_secs, 2),
        "empty_reseeds_total": int(empty_reseeds_total),
        "inertia_first": float(inertia_trace[0]) if inertia_trace else float("nan"),
        "inertia_last": float(inertia_trace[-1]) if inertia_trace else float("nan"),
        "final_all_keys_mean_d2": final_mean_d2,
        "build_device": str(dev),
    }
    return centroids, all_cids, diag


# ---------------------------------------------------------------------------
# 3. Streaming Fit-State Key Extraction (Zero-Bounce GPU / CPU, Low Peak RAM)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_fit_keys_and_vals(
    acbl: Any,
    fit_docs: Sequence[np.ndarray],
    P_f64: np.ndarray,
    *,
    batch_tokens: int = 262_144,
    vocab_size: Optional[int] = None,
    device: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream `fit_docs` through frozen `ACBLv2` weights -> `(keys_f32 (N, d_key), vals (N,))`.

    Uses `build_flat_corpus_v2` per bounded doc group so temporary state/feature memory stays
    `< 2 GiB` even on `100.01M` tokens (`keys_f32` is `25.6 GiB` in `fp32`).
    """
    if not getattr(acbl, "_fitted", False) or acbl.tables is None:
        raise RuntimeError("ACBLv2 predictor must be fitted/loaded before key extraction")

    cfg = acbl.cfg
    V = int(vocab_size if vocab_size is not None else acbl.vocab_size)
    d_key = int(P_f64.shape[0])
    dev_str = str(device if device is not None else acbl.device)
    dev = torch.device(dev_str if (dev_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    tdtype = torch.float64 if dev.type == "cpu" else torch.float32

    non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs if len(d) > 0]
    n_tot = int(sum(len(d) for d in non_empty))
    val_dtype = np.int16 if V <= 32_767 else np.int32
    keys_f32 = np.empty((n_tot, d_key), dtype=np.float32)
    vals = np.empty(n_tot, dtype=val_dtype)
    if n_tot == 0:
        return keys_f32, vals

    # Fold effective embeddings & upload frozen weights ONCE
    u_eff = acbl._fold_u_eff()
    q_eff = acbl._fold_q_eff()
    u_for_state = np.ascontiguousarray(u_eff, dtype=np.float32)
    u_t = torch.from_numpy(np.ascontiguousarray(u_eff)).to(dev, dtype=tdtype)
    q_t = torch.from_numpy(np.ascontiguousarray(q_eff)).to(dev, dtype=tdtype)
    c_t = torch.from_numpy(np.ascontiguousarray(acbl.C)).to(dev, dtype=tdtype)
    m_t = torch.from_numpy(np.ascontiguousarray(acbl.M)).to(dev, dtype=tdtype)
    wz_t = torch.from_numpy(np.ascontiguousarray(acbl.W_z)).to(dev, dtype=tdtype)
    bop_t = torch.from_numpy(np.ascontiguousarray(acbl.B)).to(dev, dtype=tdtype)
    nop_t = torch.from_numpy(np.ascontiguousarray(acbl.N)).to(dev, dtype=tdtype)
    gz_t = torch.from_numpy(np.ascontiguousarray(acbl.G_z)).to(dev, dtype=tdtype)
    aop_t = torch.from_numpy(np.ascontiguousarray(acbl.A)).to(dev, dtype=tdtype)
    P_t_T = torch.from_numpy(np.ascontiguousarray(P_f64.T)).to(dev, dtype=tdtype)

    u_attn_t: Optional[torch.Tensor] = None
    u_key_t: Optional[torch.Tensor] = None
    if dev.type == "cuda":
        u_attn_t = torch.from_numpy(np.ascontiguousarray(acbl.U_attn)).to(dev, dtype=tdtype)
        u_key_t = torch.from_numpy(
            np.ascontiguousarray(_normalize_u_keys_f64(acbl.U_attn, int(cfg.d_k)))
        ).to(dev, dtype=tdtype)

    max_lag = int(cfg.max_lag)
    gchunk = max(1_024, int(getattr(cfg, "gpu_chunk_tokens", 8_192)))
    attn_chunk = max(1_024, int(getattr(cfg, "attn_gpu_chunk_tokens", 4_096)))
    bil_idx = list(BILIN_STATE_IDX)

    # Group docs into memory-bounded batches of `<= batch_tokens`
    groups: list[list[np.ndarray]] = []
    cur_g: list[np.ndarray] = []
    cur_toks = 0
    cap = max(1_024, int(batch_tokens))
    for d in non_empty:
        if cur_g and cur_toks + len(d) > cap:
            groups.append(cur_g)
            cur_g = [d]
            cur_toks = len(d)
        else:
            cur_g.append(d)
            cur_toks += len(d)
    if cur_g:
        groups.append(cur_g)

    t0 = time.perf_counter()
    pos = 0
    last_log = t0
    for gi, grp in enumerate(groups):
        corpus = build_flat_corpus_v2(grp, acbl.tables, rep_window=int(cfg.rep_window))
        b_tok = int(corpus.n_tokens)
        ds_b = corpus.doc_starts
        tok_b = corpus.tok_ids
        is_ds_b = _build_is_doc_start_mask(b_tok, ds_b)

        s_b = compute_doc_batch_states_f32(
            tok_b, ds_b, corpus.sent_reset, corpus.subj_pos, corpus.subj_cnt, u_for_state
        )
        lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, int(acbl.bos_id))

        if dev.type == "cuda" and u_attn_t is not None and u_key_t is not None:
            a_gpu = compute_doc_batch_attn_v2_gpu_tensor(
                tok_b,
                ds_b,
                u_attn_t,
                u_key_t,
                w1=int(cfg.w1),
                w2=int(cfg.w2),
                top_k=int(cfg.top_k),
                chunk_tokens=attn_chunk,
                tdtype=tdtype,
            )
        else:
            a_np = compute_doc_batch_attn_v2_f32(
                tok_b,
                ds_b,
                acbl.U_attn,
                w1=int(cfg.w1),
                w2=int(cfg.w2),
                d_k=int(cfg.d_k),
                top_k=int(cfg.top_k),
                device="cpu",
            )
            a_gpu = torch.from_numpy(a_np).to(dev, dtype=tdtype)
            del a_np

        for s0 in range(0, b_tok, gchunk):
            s1 = min(b_tok, s0 + gchunk)
            lag_c = torch.from_numpy(np.ascontiguousarray(lag_ids_b[:, s0:s1])).to(dev, dtype=torch.long)
            s_c = _h2d_cast(s_b[s0:s1], dev, tdtype)
            s_bil_cur = s_c[:, bil_idx, :]
            if s0 > 0:
                prev_seam = _h2d_cast(s_b[s0 - 1 : s0, bil_idx, :], dev, tdtype)
            else:
                prev_seam = torch.zeros((1, 3, s_c.shape[2]), device=dev, dtype=tdtype)
            sl_c = torch.cat([prev_seam, s_bil_cur[:-1]], dim=0)
            not_ds = torch.from_numpy((1 - is_ds_b[s0:s1]).astype(np.float32)).to(dev, dtype=tdtype)
            sl_c = sl_c * not_ds[:, None, None]
            z_c = _h2d_cast(corpus.z_f16[s0:s1], dev, tdtype)

            h_add = z_c @ wz_t
            for k in range(int(cfg.n_lags)):
                h_add = h_add + (u_t[lag_c[k]] @ c_t[k])
            for m_i in range(N_STATE_CHANNELS):
                h_add = h_add + (s_c[:, m_i, :] @ m_t[m_i])

            r_bilin = z_c @ gz_t
            for k in range(int(cfg.n_bilin_lags)):
                r_bilin = r_bilin + (u_t[lag_c[k + 1]] @ bop_t[k])
            for j in range(3):
                r_bilin = r_bilin + (sl_c[:, j, :] @ nop_t[j])
            h_bilin = q_t[lag_c[0]] * r_bilin

            h_att = (a_gpu[s0:s1, 0, :] @ aop_t[0]) + (a_gpu[s0:s1, 1, :] @ aop_t[1])
            h_c = torch.cat([h_add, h_bilin, h_att], dim=-1)
            k_c = h_c @ P_t_T
            keys_f32[pos + s0 : pos + s1] = k_c.to(dtype=torch.float32).cpu().numpy()
            del lag_c, s_c, s_bil_cur, prev_seam, sl_c, not_ds, z_c, h_add, r_bilin, h_bilin, h_att, h_c, k_c

        vals[pos : pos + b_tok] = tok_b.astype(val_dtype)
        pos += b_tok
        del corpus, s_b, lag_ids_b, is_ds_b, a_gpu

        now = time.perf_counter()
        if n_tot >= 1_000_000 and (now - last_log >= 30.0 or gi + 1 == len(groups)):
            rate = pos / max(now - t0, 1e-6)
            print(
                f"[rkhs_knn] extract keys: {pos:,}/{n_tot:,} ({100.0 * pos / n_tot:.1f}%) "
                f"| {rate / 1e6:.2f} Mtok/s | elapsed={now - t0:.1f}s | rss={_rss_gb():.2f} GiB",
                flush=True,
            )
            last_log = now

    del u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t, aop_t, P_t_T, u_attn_t, u_key_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return keys_f32, vals


# ---------------------------------------------------------------------------
# 4. Frozen Store Persistence, SHA-256 Verification, and Runtime Query Object
# ---------------------------------------------------------------------------

STORE_REQUIRED_FILES: tuple[str, ...] = (
    "keys_f32.npy",
    "vals.npy",
    "gidx_i32.npy",
    "list_offsets_i64.npy",
    "centroids_f32.npy",
    "proj_P_f64.npy",
)


def build_and_save_rkhs_store(
    acbl: Any,
    fit_docs: Sequence[np.ndarray],
    work_dir: str | Path,
    out_meta_dir: str | Path,
    cfg: RKHSKNNConfig,
    *,
    vocab_size: Optional[int] = None,
    weights_sha256: str = "",
) -> dict[str, Any]:
    """Build the frozen RKHS IVF-Flat store at `work_dir` and lightweight provenance at `out_meta_dir`.

    Never writes the multi-GB keys/lists inside `out_meta_dir`; saves `proj_P_f64.npy`,
    `centroids_f32.npy`, and `store_manifest.json` (with SHA-256 of every file in `work_dir`)
    in `out_meta_dir`.
    """
    configure_determinism(int(cfg.seed))
    wdir = Path(work_dir)
    mdir = Path(out_meta_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    V = int(vocab_size if vocab_size is not None else acbl.vocab_size)
    t_total = time.perf_counter()

    # 1. Readout-aligned metric P
    v_eff = acbl._fold_v_eff()
    P_f64, eig_meta = compute_readout_metric_P(v_eff, int(cfg.d_key))
    del v_eff

    # 2. Extract all fit-state keys (fp32) + values (int16/int32)
    t_ext = time.perf_counter()
    keys_f32, vals = extract_fit_keys_and_vals(
        acbl,
        fit_docs,
        P_f64,
        batch_tokens=int(cfg.extract_batch_tokens),
        vocab_size=V,
        device=cfg.device,
    )
    extract_secs = time.perf_counter() - t_ext
    N, D = int(keys_f32.shape[0]), int(keys_f32.shape[1])

    # Value histogram summary (for lightweight provenance in out/)
    val_counts = np.bincount(vals.astype(np.int64, copy=False), minlength=V).astype(np.int64)
    val_p = val_counts.astype(np.float64) / float(max(N, 1))
    val_ent = float(-np.sum(np.where(val_p > 0.0, val_p * np.log(np.maximum(val_p, 1e-30)), 0.0)))
    top20 = np.argsort(val_counts)[::-1][: min(20, V)]
    val_hist_summary = {
        "n_tokens": int(N),
        "vocab_size": int(V),
        "n_active_types": int(np.count_nonzero(val_counts)),
        "unigram_entropy_nats": val_ent,
        "top20_tok_ids": [int(x) for x in top20.tolist()],
        "top20_counts": [int(val_counts[int(x)]) for x in top20.tolist()],
        "counts_sha256": hashlib.sha256(val_counts.tobytes()).hexdigest(),
    }

    # 3. IVF k-means + full assignment
    centroids_f32, cids_i32, kmeans_diag = fit_ivf_kmeans_and_assign(
        keys_f32,
        int(cfg.nlist),
        kmeans_sample=int(cfg.kmeans_sample),
        kmeans_init_cap=int(cfg.kmeans_init_cap),
        kmeans_iters=int(cfg.kmeans_iters),
        assign_chunk_size=int(cfg.assign_chunk_size),
        seed=int(cfg.seed),
        device=cfg.device,
    )
    nlist_eff = int(centroids_f32.shape[0])

    # 4. CSR counting-sort reorder (strictly ascending global_idx within every list)
    t_csr = time.perf_counter()
    list_counts = np.bincount(cids_i32, minlength=nlist_eff).astype(np.int64)
    list_offsets_i64 = np.zeros(nlist_eff + 1, dtype=np.int64)
    list_offsets_i64[1:] = np.cumsum(list_counts, dtype=np.int64)

    sorted_vals = np.empty(N, dtype=vals.dtype)
    sorted_gidx_i32 = np.empty(N, dtype=np.int32)
    keys_bytes = int(N) * int(D) * 4
    use_memmap = _available_ram_bytes() < int(1.6 * keys_bytes + 4 * (1024**3))

    keys_path = wdir / "keys_f32.npy"
    if use_memmap:
        tmp_keys = keys_path.with_suffix(".npy.tmp")
        sorted_keys_f32 = np.lib.format.open_memmap(
            tmp_keys, mode="w+", dtype=np.float32, shape=(N, D)
        )
        _csr_reorder_store_numba(
            keys_f32, vals, cids_i32, list_offsets_i64, sorted_keys_f32, sorted_vals, sorted_gidx_i32
        )
        sorted_keys_f32.flush()
        del sorted_keys_f32
        os.replace(tmp_keys, keys_path)
    else:
        sorted_keys_f32 = np.empty((N, D), dtype=np.float32)
        _csr_reorder_store_numba(
            keys_f32, vals, cids_i32, list_offsets_i64, sorted_keys_f32, sorted_vals, sorted_gidx_i32
        )
        del keys_f32
        gc.collect()
        _atomic_save_npy(keys_path, sorted_keys_f32)
        del sorted_keys_f32

    if "keys_f32" in locals():
        del keys_f32
    del vals, cids_i32
    gc.collect()

    _atomic_save_npy(wdir / "vals.npy", sorted_vals)
    _atomic_save_npy(wdir / "gidx_i32.npy", sorted_gidx_i32)
    _atomic_save_npy(wdir / "list_offsets_i64.npy", list_offsets_i64)
    _atomic_save_npy(wdir / "centroids_f32.npy", centroids_f32)
    _atomic_save_npy(wdir / "proj_P_f64.npy", P_f64)
    del sorted_vals, sorted_gidx_i32
    gc.collect()
    csr_save_secs = time.perf_counter() - t_csr

    # 5. Lightweight provenance in out_meta_dir + SHA-256 of EVERY store file in work_dir
    _atomic_save_npy(mdir / "proj_P_f64.npy", P_f64)
    _atomic_save_npy(mdir / "centroids_f32.npy", centroids_f32)

    t_sha = time.perf_counter()
    files_sha: dict[str, dict[str, Any]] = {}
    for fname in STORE_REQUIRED_FILES:
        fp = wdir / fname
        files_sha[fname] = {
            "bytes": int(fp.stat().st_size),
            "sha256": _stream_file_sha256(fp),
        }
    sha_secs = time.perf_counter() - t_sha

    lc_f64 = list_counts.astype(np.float64)
    lc_sum = float(lc_f64.sum())
    lc_mean = float(lc_f64.mean()) if nlist_eff > 0 else 0.0
    sum_s2_over_sum_s = float(np.sum(lc_f64 * lc_f64) / max(lc_sum, 1.0)) if nlist_eff > 0 else 0.0
    imbalance_ratio = float(sum_s2_over_sum_s / max(lc_mean, 1e-12)) if lc_mean > 0.0 else 1.0
    list_size_stats = {
        "nlist": int(nlist_eff),
        "min": int(list_counts.min()) if nlist_eff > 0 else 0,
        "p50": float(np.median(list_counts)) if nlist_eff > 0 else 0.0,
        "mean": lc_mean,
        "p95": float(np.percentile(list_counts, 95)) if nlist_eff > 0 else 0.0,
        "p99": float(np.percentile(list_counts, 99)) if nlist_eff > 0 else 0.0,
        "max": int(list_counts.max()) if nlist_eff > 0 else 0,
        "n_empty": int(np.count_nonzero(list_counts == 0)),
        "sum_s2_over_sum_s": sum_s2_over_sum_s,
        "imbalance_ratio": imbalance_ratio,
        "expected_cands_per_query_data_dist": float(min(nlist_eff, int(cfg.nprobe)) * sum_s2_over_sum_s),
    }

    manifest: dict[str, Any] = {
        "schema": "abacus_v2_rkhs_knn_store_v1",
        "measurement_kind": "same_job_certified_measurement",
        "reproducibility_note": (
            "Large IVF keys/lists reside in scratch work_dir (never archived in out/). "
            "Build, encode, and decode run in the same job over identical SHA-256-verified frozen bytes."
        ),
        "work_dir": str(wdir),
        "weights_sha256": str(weights_sha256),
        "vocab_size": int(V),
        "n_keys": int(N),
        "d_key": int(D),
        "nlist": int(nlist_eff),
        "val_dtype": "int16" if V <= 32_767 else "int32",
        "config": cfg.to_dict(),
        "eig_meta": eig_meta,
        "kmeans_diag": kmeans_diag,
        "list_size_stats": list_size_stats,
        "value_histogram_summary": val_hist_summary,
        "store_files_sha256": files_sha,
        "timings_secs": {
            "extract": round(extract_secs, 2),
            "kmeans_and_assign": round(
                kmeans_diag["init_secs"] + kmeans_diag["lloyd_secs"] + kmeans_diag["assign_secs"], 2
            ),
            "csr_and_save": round(csr_save_secs, 2),
            "sha256_verify": round(sha_secs, 2),
            "total": round(time.perf_counter() - t_total, 2),
        },
    }
    _atomic_write_json(wdir / "store_manifest.json", manifest)
    _atomic_write_json(mdir / "store_manifest.json", manifest)
    return manifest


class RKHSKNNStore:
    """Loaded frozen IVF-Flat RKHS datastore with exact deterministic CPU `fp64` query kernels."""

    def __init__(
        self,
        *,
        keys_f32: np.ndarray,
        vals: np.ndarray,
        gidx_i32: np.ndarray,
        list_offsets_i64: np.ndarray,
        centroids_f32: np.ndarray,
        proj_P_f64: np.ndarray,
        manifest: dict[str, Any],
    ) -> None:
        self.keys_f32 = np.ascontiguousarray(keys_f32, dtype=np.float32)
        self.vals = np.ascontiguousarray(vals)
        self.gidx_i32 = np.ascontiguousarray(gidx_i32, dtype=np.int32)
        self.list_offsets_i64 = np.ascontiguousarray(list_offsets_i64, dtype=np.int64)
        self.centroids_f32 = np.ascontiguousarray(centroids_f32, dtype=np.float32)
        self.proj_P_f64 = np.ascontiguousarray(proj_P_f64, dtype=np.float64)
        self.manifest = dict(manifest)

        self.n_keys: int = int(self.keys_f32.shape[0])
        self.d_key: int = int(self.keys_f32.shape[1])
        self.nlist: int = int(self.centroids_f32.shape[0])
        self.d_out: int = int(self.proj_P_f64.shape[1])

        if self.proj_P_f64.shape[0] != self.d_key:
            raise ValueError(f"proj_P_f64 dim {self.proj_P_f64.shape[0]} != d_key {self.d_key}")
        if self.centroids_f32.shape[1] != self.d_key:
            raise ValueError(f"centroids dim {self.centroids_f32.shape[1]} != d_key {self.d_key}")
        if len(self.list_offsets_i64) != self.nlist + 1 or int(self.list_offsets_i64[-1]) != self.n_keys:
            raise ValueError("Invalid CSR list_offsets_i64 shape or terminal offset")

    @property
    def nbytes(self) -> int:
        return int(
            self.keys_f32.nbytes
            + self.vals.nbytes
            + self.gidx_i32.nbytes
            + self.list_offsets_i64.nbytes
            + self.centroids_f32.nbytes
            + self.proj_P_f64.nbytes
        )

    @classmethod
    def load(cls, work_dir: str | Path, *, verify_sha256: bool = True) -> "RKHSKNNStore":
        """Reload frozen store from `work_dir` with fail-closed SHA-256 verification (R2)."""
        wdir = Path(work_dir)
        mpath = wdir / "store_manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing store_manifest.json in {wdir}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        files_sha = manifest.get("store_files_sha256") or {}

        for fname in STORE_REQUIRED_FILES:
            fp = wdir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"Missing frozen store file: {fp}")
            if verify_sha256:
                expected = files_sha.get(fname)
                if not expected or "sha256" not in expected:
                    raise RuntimeError(f"store_manifest.json missing SHA-256 entry for {fname}")
                actual_bytes = int(fp.stat().st_size)
                if actual_bytes != int(expected["bytes"]):
                    raise RuntimeError(
                        f"Frozen store byte-size mismatch for {fname}: got {actual_bytes}, expected {expected['bytes']}"
                    )
                actual_sha = _stream_file_sha256(fp)
                if actual_sha != str(expected["sha256"]):
                    raise RuntimeError(
                        f"Frozen store SHA-256 mismatch for {fname}: got {actual_sha}, expected {expected['sha256']}"
                    )

        return cls(
            keys_f32=np.load(wdir / "keys_f32.npy", allow_pickle=False),
            vals=np.load(wdir / "vals.npy", allow_pickle=False),
            gidx_i32=np.load(wdir / "gidx_i32.npy", allow_pickle=False),
            list_offsets_i64=np.load(wdir / "list_offsets_i64.npy", allow_pickle=False),
            centroids_f32=np.load(wdir / "centroids_f32.npy", allow_pickle=False),
            proj_P_f64=np.load(wdir / "proj_P_f64.npy", allow_pickle=False),
            manifest=manifest,
        )

    def query_keys_topk_f64(
        self,
        q_f64: np.ndarray,
        *,
        nprobe: int,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact row-independent CPU `fp64` IVF query over pre-projected keys `q_f64 (B, d_key)`."""
        q = np.ascontiguousarray(q_f64, dtype=np.float64)
        B = int(q.shape[0])
        K = int(top_k)
        if B == 0:
            return (
                np.zeros((0, K), dtype=np.float64),
                np.full((0, K), -1, dtype=np.int32),
                np.full((0, K), -1, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
            )
        probed = select_nprobe_centroids_f64(q, self.centroids_f32, int(nprobe))
        return scan_candidates_topk_f64(
            q,
            probed,
            self.list_offsets_i64,
            self.keys_f32,
            self.vals,
            self.gidx_i32,
            K,
        )

    def query_h_topk_f64(
        self,
        h_f32: np.ndarray,
        *,
        nprobe: int,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project `h_f32 (B, d_out)` via `P_f64` and run exact row-independent CPU `fp64` IVF top-K."""
        h = np.ascontiguousarray(h_f32, dtype=np.float32)
        if h.shape[0] == 0:
            K = int(top_k)
            return (
                np.zeros((0, K), dtype=np.float64),
                np.full((0, K), -1, dtype=np.int32),
                np.full((0, K), -1, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
            )
        q_f64 = project_h_to_keys_f64(h, self.proj_P_f64)
        return self.query_keys_topk_f64(q_f64, nprobe=nprobe, top_k=top_k)

    @staticmethod
    def nw_from_topk_f64(
        topk_dists: np.ndarray,
        topk_vals: np.ndarray,
        topk_lens: np.ndarray,
        tau: float,
    ) -> dict[str, np.ndarray]:
        """Build sparse Nadaraya-Watson distributions + `(d_min, lse, entropy, top1_mass)` in `fp64`."""
        toks, probs, lens, d_min, lse, ent, top1 = nw_sparse_from_topk_f64(
            np.ascontiguousarray(topk_dists, dtype=np.float64),
            np.ascontiguousarray(topk_vals, dtype=np.int32),
            np.ascontiguousarray(topk_lens, dtype=np.int32),
            float(tau),
        )
        return {
            "toks": toks,
            "probs": probs,
            "lens": lens,
            "d_min": d_min,
            "logsumexp": lse,
            "entropy": ent,
            "top1_mass": top1,
        }


# ---------------------------------------------------------------------------
# 5. Shared Single-Pass ACBLv2 Eval Hub & Sparse/Dense Adapters (0.0 ULP!)
# ---------------------------------------------------------------------------

def _normalize_ind_batch(
    ind_toks: np.ndarray,
    ind_probs: np.ndarray,
    ind_lens: np.ndarray,
    top1_h1: np.ndarray,
    top1_h2: np.ndarray,
) -> SparseQueryBatch:
    """Normalize ACBL induction sparse rows strictly to sum=1.0 in `fp64` with `[0, 1]` confidence."""
    B = int(len(ind_lens))
    toks = np.ascontiguousarray(ind_toks, dtype=np.int32)
    probs = np.ascontiguousarray(ind_probs, dtype=np.float64).copy()
    lens = np.ascontiguousarray(ind_lens, dtype=np.int32).copy()
    conf = np.zeros(B, dtype=np.float64)
    for i in range(B):
        ln = int(lens[i])
        if ln > 0:
            s = float(probs[i, :ln].sum())
            if s > 1e-30:
                probs[i, :ln] /= s
                c = 0.5 * (float(top1_h1[i]) + float(top1_h2[i]))
                conf[i] = c if c > 0.0 else 0.0
            else:
                lens[i] = np.int32(0)
                probs[i, :ln] = 0.0
    return SparseQueryBatch(toks=toks, probs=probs, lens=lens, confidence=conf)


def _knn_confidence_from_nw(
    lens: np.ndarray,
    d_min: np.ndarray,
    top1_mass: np.ndarray,
    median_d1: float,
) -> np.ndarray:
    """Monotone `[0, 1]` retrieval confidence (`0.0` iff `lens == 0`, decreasing in `d_min`)."""
    scale = max(float(median_d1), 1e-6)
    prox = 1.0 / (1.0 + np.maximum(d_min, 0.0) / scale)
    conf = np.where(lens > 0, prox * (0.5 + 0.5 * np.clip(top1_mass, 0.0, 1.0)), 0.0)
    return np.ascontiguousarray(conf, dtype=np.float64)


class SharedACBLv2EvalHub:
    """Single-pass cache sharing one `ACBLv2` eval across `acbl` (dense), `ind` (sparse), and `knn` (sparse).

    Guarantees:
    - Each doc or stream step runs `ACBLv2.predict_doc_probs_and_h` / `step_predict_batch_and_h` ONCE.
    - Each stream `reset_batch` / `step_observe_batch` updates `ACBLv2` ONCE even when 2 or 3
      peer adapters share the hub inside `GatedExpertMix` / `BinnedLinearMix`, with fail-closed
      verification that peer adapters observe identical `(active_idx, tokens)`.
    """

    def __init__(self, acbl: Any) -> None:
        self.acbl = acbl
        self.vocab_size: int = int(acbl.vocab_size)
        self.ind_max_k: int = 2 * int(acbl.cfg.top_k)

        # Single-entry doc cache keyed by exact (len, blake2b-128 of token bytes)
        self._doc_key: Optional[tuple[int, bytes]] = None
        self._doc_val: Optional[tuple[np.ndarray, np.ndarray, SparseQueryBatch]] = None

        # Deduplicated stream state machine
        self._batch_size: int = -1
        self._has_activity: bool = False
        self._reset_seen: set[str] = set()
        self._obs_seen: set[str] = set()
        self._last_obs_sig: Optional[tuple[bytes, bytes]] = None
        self._step_key: Optional[tuple[int, bytes]] = None
        self._step_val: Optional[tuple[np.ndarray, np.ndarray, SparseQueryBatch]] = None

    def clear_doc_cache(self) -> None:
        self._doc_key = None
        self._doc_val = None

    def eval_doc(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, SparseQueryBatch]:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        key = (len(arr), hashlib.blake2b(arr.tobytes(), digest_size=16).digest())
        if self._doc_key == key and self._doc_val is not None:
            return self._doc_val
        p_acbl, h_f32, ind_t, ind_p, ind_l, t1, t2 = self.acbl.predict_doc_probs_and_h(arr)
        ind_batch = _normalize_ind_batch(ind_t, ind_p, ind_l, t1, t2)
        val = (p_acbl, h_f32, ind_batch)
        self._doc_key = key
        self._doc_val = val
        return val

    def reset_batch(self, batch_size: int, caller_id: str) -> None:
        B = int(batch_size)
        if self._has_activity or (caller_id in self._reset_seen) or (B != self._batch_size):
            self.acbl.reset_batch(B)
            self._batch_size = B
            self._has_activity = False
            self._reset_seen = {caller_id}
            self._obs_seen = set()
            self._last_obs_sig = None
            self._step_key = None
            self._step_val = None
        else:
            self._reset_seen.add(caller_id)

    def step_predict(
        self,
        active_idx: np.ndarray,
        caller_id: str,
    ) -> tuple[np.ndarray, np.ndarray, SparseQueryBatch]:
        del caller_id
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        self._has_activity = True
        self._obs_seen.clear()
        self._last_obs_sig = None
        key = (len(idx), idx.tobytes())
        if self._step_key == key and self._step_val is not None:
            return self._step_val
        p_acbl, h_f32, ind_t, ind_p, ind_l, t1, t2 = self.acbl.step_predict_batch_and_h(idx)
        ind_batch = _normalize_ind_batch(ind_t, ind_p, ind_l, t1, t2)
        val = (p_acbl, h_f32, ind_batch)
        self._step_key = key
        self._step_val = val
        return val

    def step_observe(
        self,
        active_idx: np.ndarray,
        tokens: np.ndarray,
        caller_id: str,
    ) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        self._has_activity = True
        sig = (idx.tobytes(), toks.tobytes())
        if (len(self._obs_seen) == 0) or (caller_id in self._obs_seen):
            self.acbl.step_observe_batch(idx, toks)
            self._step_key = None
            self._step_val = None
            self._obs_seen = {caller_id}
            self._last_obs_sig = sig
        else:
            if sig != self._last_obs_sig:
                raise RuntimeError(
                    f"SharedACBLv2EvalHub peer adapter {caller_id!r} observed mismatched tokens/indices"
                )
            self._obs_seen.add(caller_id)


class SharedACBLDenseAdapter:
    """Dense `Predictor` view backed by `SharedACBLv2EvalHub` (zero redundant `ACBLv2` eval)."""

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(self, hub: SharedACBLv2EvalHub, *, name: str = "acbl_v2") -> None:
        self.hub = hub
        self.name = str(name)
        self.device = str(hub.acbl.device)
        self.vocab_size = int(hub.vocab_size)
        self._caller_id = f"dense:{id(self)}"

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p_acbl, _, _ = self.hub.eval_doc(doc_tokens)
        return p_acbl

    def reset_batch(self, batch_size: int) -> None:
        self.hub.reset_batch(batch_size, self._caller_id)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p_acbl, _, _ = self.hub.step_predict(active_idx, self._caller_id)
        return p_acbl

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self.hub.step_observe(active_idx, tokens, self._caller_id)


class SharedACBLIndSparseAdapter:
    """`SparseExpert` view of `ACBLv2`'s dual-band induction head via `SharedACBLv2EvalHub`."""

    def __init__(self, hub: SharedACBLv2EvalHub, *, name: str = "ind") -> None:
        self.hub = hub
        self.name = str(name)
        self.max_k: int = int(hub.ind_max_k)
        self._caller_id = f"ind:{id(self)}"

    def query_doc_sparse(self, doc_tokens: np.ndarray) -> SparseQueryBatch:
        _, _, ind_batch = self.hub.eval_doc(doc_tokens)
        return ind_batch

    def reset_batch(self, batch_size: int) -> None:
        self.hub.reset_batch(batch_size, self._caller_id)

    def step_query_sparse(self, active_idx: np.ndarray) -> SparseQueryBatch:
        _, _, ind_batch = self.hub.step_predict(active_idx, self._caller_id)
        return ind_batch

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self.hub.step_observe(active_idx, tokens, self._caller_id)


class RKHSKNNSparseExpert:
    """`SparseExpert` implementing zero-retrain RKHS Nadaraya-Watson retrieval over frozen `RKHSKNNStore`."""

    def __init__(
        self,
        hub: SharedACBLv2EvalHub,
        store: RKHSKNNStore,
        *,
        nprobe: int = 8,
        top_k: int = 256,
        tau: float = 1.0,
        median_d1: float = 1.0,
        name: str = "knn",
    ) -> None:
        self.hub = hub
        self.store = store
        self.nprobe = int(nprobe)
        self.top_k = int(top_k)
        self.max_k: int = int(top_k)
        self.tau = float(tau)
        self.median_d1 = max(float(median_d1), 1e-6)
        self.name = str(name)
        self._caller_id = f"knn:{id(self)}"

    def _batch_from_h(self, h_f32: np.ndarray) -> SparseQueryBatch:
        if h_f32.shape[0] == 0:
            return SparseQueryBatch(
                toks=np.full((0, self.max_k), -1, dtype=np.int32),
                probs=np.zeros((0, self.max_k), dtype=np.float64),
                lens=np.zeros(0, dtype=np.int32),
                confidence=np.zeros(0, dtype=np.float64),
            )
        dists, vals, _, lens = self.store.query_h_topk_f64(
            h_f32, nprobe=self.nprobe, top_k=self.top_k
        )
        nw = self.store.nw_from_topk_f64(dists, vals, lens, tau=self.tau)
        conf = _knn_confidence_from_nw(nw["lens"], nw["d_min"], nw["top1_mass"], self.median_d1)
        return SparseQueryBatch(
            toks=nw["toks"],
            probs=nw["probs"],
            lens=nw["lens"],
            confidence=conf,
        )

    def query_doc_sparse(self, doc_tokens: np.ndarray) -> SparseQueryBatch:
        _, h_f32, _ = self.hub.eval_doc(doc_tokens)
        return self._batch_from_h(h_f32)

    def reset_batch(self, batch_size: int) -> None:
        self.hub.reset_batch(batch_size, self._caller_id)

    def step_query_sparse(self, active_idx: np.ndarray) -> SparseQueryBatch:
        _, h_f32, _ = self.hub.step_predict(active_idx, self._caller_id)
        return self._batch_from_h(h_f32)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self.hub.step_observe(active_idx, tokens, self._caller_id)


# ---------------------------------------------------------------------------
# 6. Single-Pass Dev Temperature (`tau`) Grid Selection (R7: Fit on dev_fit, Select on dev_val)
# ---------------------------------------------------------------------------

def _collect_stage1_pool_and_knn_topk(
    docs: Sequence[np.ndarray],
    base_gated: GatedExpertMix,
    hub: SharedACBLv2EvalHub,
    store: RKHSKNNStore,
    base_sparse: Sequence[SparseExpert],
    *,
    nprobe: int,
    top_k: int,
    max_tokens: Optional[int],
) -> dict[str, Any]:
    """Run one streaming pass over `docs`, collecting Stage-1 pool target/ent, base sparse, and kNN top-K."""
    sel_docs: list[np.ndarray] = []
    n_tot = 0
    for d in docs:
        arr = np.ascontiguousarray(d, dtype=np.int32)
        if len(arr) == 0:
            continue
        if max_tokens is not None and n_tot > 0 and n_tot + len(arr) > max_tokens:
            rem = max_tokens - n_tot
            if rem >= 64:
                sel_docs.append(arr[:rem])
                n_tot += rem
            break
        sel_docs.append(arr)
        n_tot += len(arr)
        if max_tokens is not None and n_tot >= max_tokens:
            break

    V = int(base_gated.vocab_size)
    K_d = int(base_gated.n_dense)
    S_base = len(base_sparse)
    inv_log_v = 1.0 / math.log(float(V)) if V > 1 else 1.0

    pool_tgt = np.empty(n_tot, dtype=np.float64)
    pool_ent = np.empty(n_tot, dtype=np.float64)
    sp_base_tgt = np.zeros((n_tot, S_base), dtype=np.float64)
    sp_base_act = np.zeros((n_tot, S_base), dtype=np.bool_)
    sp_base_conf = np.zeros(n_tot, dtype=np.float64)
    targets = np.empty(n_tot, dtype=np.int32)
    knn_dists = np.empty((n_tot, int(top_k)), dtype=np.float64)
    knn_vals = np.empty((n_tot, int(top_k)), dtype=np.int32)
    knn_lens = np.empty(n_tot, dtype=np.int32)
    knn_cands = np.empty(n_tot, dtype=np.int64)
    knn_query_secs = 0.0

    pos = 0
    for arr in sel_docs:
        T = len(arr)
        ar = np.arange(T)
        # Collect dense predictions once (hub caches ACBL for ind + knn!)
        p_d = np.empty((T, K_d, V), dtype=np.float32)
        for k, exp in enumerate(base_gated.dense_experts):
            p_d[:, k, :] = np.asarray(exp.predict_doc_probs(arr), dtype=np.float32)

        # Stage-1 pool features (matching slope_lab._compute_dense_row_features_f64 verbatim)
        pos_arr = np.arange(T, dtype=np.float64)
        g_doc = np.zeros((T, base_gated.g_dim), dtype=np.float64)
        g_doc[:, 0] = 1.0
        g_doc[:, 1] = np.minimum(np.log1p(pos_arr) / 9.0, 1.5)
        for k in range(K_d):
            pk = p_d[:, k, :].astype(np.float64)
            ent_k = -np.sum(np.where(pk > 1e-30, pk * np.log(np.maximum(pk, 1e-30)), 0.0), axis=1)
            g_doc[:, 2 + 2 * k] = np.clip(ent_k * inv_log_v, 0.0, 1.5)
            g_doc[:, 2 + 2 * k + 1] = pk.max(axis=1)

        A_doc = g_doc @ base_gated.W.T  # (T, K_d)
        for s0 in range(0, T, 1024):
            s1 = min(T, s0 + 1024)
            lp = np.log(np.maximum(p_d[s0:s1].astype(np.float64), 1e-30))
            logits = np.einsum("bk,bkv->bv", A_doc[s0:s1], lp)
            mx = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            q = ex / ex.sum(axis=1, keepdims=True)
            r = np.arange(s1 - s0)
            pool_tgt[pos + s0 : pos + s1] = np.maximum(q[r, arr[s0:s1]], 1e-30)
            ent_q = -np.sum(np.where(q > 1e-30, q * np.log(np.maximum(q, 1e-30)), 0.0), axis=1)
            pool_ent[pos + s0 : pos + s1] = ent_q * inv_log_v
        del p_d

        # Base sparse experts (ind + ig)
        c_max = np.zeros(T, dtype=np.float64)
        for si, se in enumerate(base_sparse):
            sb = se.query_doc_sparse(arr)
            sp_p = _sparse_target_probs_numba(sb.toks, sb.probs, sb.lens, arr)
            sp_base_tgt[pos : pos + T, si] = sp_p
            act = sb.lens > 0
            sp_base_act[pos : pos + T, si] = act
            c_max = np.maximum(c_max, np.where(act, sb.confidence, 0.0))
        sp_base_conf[pos : pos + T] = c_max

        # kNN top-K from hub-cached h_f32 (ONE IVF query pass per doc + measured candidates & timing!)
        _, h_f32, _ = hub.eval_doc(arr)
        t_q0 = time.perf_counter()
        q_f64 = project_h_to_keys_f64(np.ascontiguousarray(h_f32, dtype=np.float32), store.proj_P_f64)
        probed = select_nprobe_centroids_f64(q_f64, store.centroids_f32, int(nprobe))
        kd, kv, _, kl = scan_candidates_topk_f64(
            q_f64,
            probed,
            store.list_offsets_i64,
            store.keys_f32,
            store.vals,
            store.gidx_i32,
            int(top_k),
        )
        knn_query_secs += time.perf_counter() - t_q0
        cands_doc = (store.list_offsets_i64[probed + 1] - store.list_offsets_i64[probed]).sum(axis=1)
        knn_dists[pos : pos + T] = kd
        knn_vals[pos : pos + T] = kv
        knn_lens[pos : pos + T] = kl
        knn_cands[pos : pos + T] = cands_doc
        targets[pos : pos + T] = arr
        pos += T

    query_telemetry = {
        "n_queries": int(n_tot),
        "mean_candidates_per_query": float(np.mean(knn_cands)) if n_tot > 0 else 0.0,
        "p95_candidates_per_query": float(np.percentile(knn_cands, 95)) if n_tot > 0 else 0.0,
        "max_candidates_per_query": int(np.max(knn_cands)) if n_tot > 0 else 0,
        "query_secs": round(float(knn_query_secs), 4),
        "ms_per_query": round((float(knn_query_secs) * 1000.0) / float(max(n_tot, 1)), 4),
        "threads": int(numba.get_num_threads()),
    }
    return {
        "n_tokens": int(n_tot),
        "targets": targets,
        "pool_tgt": pool_tgt,
        "pool_ent": pool_ent,
        "sp_base_tgt": sp_base_tgt,
        "sp_base_act": sp_base_act,
        "sp_base_conf": sp_base_conf,
        "knn_dists": knn_dists,
        "knn_vals": knn_vals,
        "knn_lens": knn_lens,
        "query_telemetry": query_telemetry,
    }


def tune_rkhs_tau_on_dev(
    hub: SharedACBLv2EvalHub,
    store: RKHSKNNStore,
    base_gated: GatedExpertMix,
    base_sparse: Sequence[SparseExpert],
    dev_fit_clean: Sequence[np.ndarray],
    dev_val_clean: Sequence[np.ndarray],
    *,
    nprobe: int = 8,
    top_k: int = 256,
    tau_rel_grid: Sequence[float] = TAU_REL_GRID,
    max_dev_tokens: int = 160_000,
    stage2_lam_grid: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2),
    return_telemetry: bool = False,
) -> tuple[Any, ...]:
    """Tune `tau` on an 8-point log grid relative to `median(d_1)` on `dev_fit_clean`, selected on `dev_val_clean` (R7).

    Queries the 100M store ONCE for `dev_fit_clean` and ONCE for `dev_val_clean`, then evaluates all
    8 `tau` candidates by solving Stage 2 of `GatedExpertMix` over the pre-queried distances.
    """
    t0 = time.perf_counter()
    fit_buf = _collect_stage1_pool_and_knn_topk(
        dev_fit_clean, base_gated, hub, store, base_sparse,
        nprobe=nprobe, top_k=top_k, max_tokens=int(max_dev_tokens),
    )
    val_buf = _collect_stage1_pool_and_knn_topk(
        dev_val_clean, base_gated, hub, store, base_sparse,
        nprobe=nprobe, top_k=top_k, max_tokens=None,
    )

    fit_act = fit_buf["knn_lens"] > 0
    if not np.any(fit_act):
        raise RuntimeError("RKHS store returned zero candidates on dev_fit_clean")
    median_d1 = float(np.median(fit_buf["knn_dists"][fit_act, 0]))
    median_d1 = max(median_d1, 1e-6)

    S_base = len(base_sparse)
    S_all = S_base + 1
    n_fit = int(fit_buf["n_tokens"])
    n_val = int(val_buf["n_tokens"])

    P_fit = np.empty((n_fit, 1 + S_all), dtype=np.float64)
    P_fit[:, 0] = fit_buf["pool_tgt"]
    for si in range(S_base):
        P_fit[:, 1 + si] = np.where(
            fit_buf["sp_base_act"][:, si], fit_buf["sp_base_tgt"][:, si], fit_buf["pool_tgt"]
        )

    P_val = np.empty((n_val, 1 + S_all), dtype=np.float64)
    P_val[:, 0] = val_buf["pool_tgt"]
    for si in range(S_base):
        P_val[:, 1 + si] = np.where(
            val_buf["sp_base_act"][:, si], val_buf["sp_base_tgt"][:, si], val_buf["pool_tgt"]
        )

    ent_edges = _compute_quantile_edges_3(fit_buf["pool_ent"])
    e_bins_fit = np.searchsorted(ent_edges, fit_buf["pool_ent"], side="left")
    e_bins_val = np.searchsorted(ent_edges, val_buf["pool_ent"], side="left")

    records: list[dict[str, Any]] = []
    best_tau = float(median_d1 * float(tau_rel_grid[0]))
    best_val_nll = float("inf")

    for rel in tau_rel_grid:
        tau = max(float(median_d1) * float(rel), 1e-6)

        nw_fit = store.nw_from_topk_f64(
            fit_buf["knn_dists"], fit_buf["knn_vals"], fit_buf["knn_lens"], tau=tau
        )
        knn_p_fit = _sparse_target_probs_numba(nw_fit["toks"], nw_fit["probs"], nw_fit["lens"], fit_buf["targets"])
        knn_c_fit = _knn_confidence_from_nw(nw_fit["lens"], nw_fit["d_min"], nw_fit["top1_mass"], median_d1)
        P_fit[:, 1 + S_base] = np.where(nw_fit["lens"] > 0, knn_p_fit, fit_buf["pool_tgt"])
        conf_fit = np.maximum(fit_buf["sp_base_conf"], knn_c_fit)
        conf_edges = _compute_quantile_edges_4(conf_fit)
        b_fit = np.searchsorted(conf_edges, conf_fit, side="left") * 3 + e_bins_fit

        nw_val = store.nw_from_topk_f64(
            val_buf["knn_dists"], val_buf["knn_vals"], val_buf["knn_lens"], tau=tau
        )
        knn_p_val = _sparse_target_probs_numba(nw_val["toks"], nw_val["probs"], nw_val["lens"], val_buf["targets"])
        knn_c_val = _knn_confidence_from_nw(nw_val["lens"], nw_val["d_min"], nw_val["top1_mass"], median_d1)
        P_val[:, 1 + S_base] = np.where(nw_val["lens"] > 0, knn_p_val, val_buf["pool_tgt"])
        conf_val = np.maximum(val_buf["sp_base_conf"], knn_c_val)
        b_val = np.searchsorted(conf_edges, conf_val, side="left") * 3 + e_bins_val

        tau_best_nll = float("inf")
        tau_best_lam = float(stage2_lam_grid[0])
        tau_mean_knn_w = 0.0
        for lam2 in stage2_lam_grid:
            pi_glob, _ = solve_convex_simplex_mix(P_fit, lam=float(lam2), prior_idx=0)
            pi_tbl = np.empty((12, 1 + S_all), dtype=np.float64)
            for b_id in range(12):
                idx_b = np.nonzero(b_fit == b_id)[0]
                if len(idx_b) >= 16:
                    pi_b, _ = solve_convex_simplex_mix(P_fit[idx_b], lam=float(lam2), prior_idx=0)
                    pi_tbl[b_id] = pi_b
                else:
                    pi_tbl[b_id] = pi_glob
            w_val = pi_tbl[b_val]  # (n_val, 1 + S_all)
            mix_p = np.maximum(np.sum(w_val * P_val, axis=1), 1e-30)
            val_nll = float(-np.mean(np.log(mix_p)))
            if val_nll < tau_best_nll:
                tau_best_nll = val_nll
                tau_best_lam = float(lam2)
                tau_mean_knn_w = float(np.mean(w_val[:, 1 + S_base]))

        rec = {
            "rel_scale": float(rel),
            "tau": float(tau),
            "dev_val_clean_nll": float(tau_best_nll),
            "selected_stage2_lam": float(tau_best_lam),
            "mean_knn_weight_val": float(tau_mean_knn_w),
            "knn_hit_rate_val": float(np.mean(knn_p_val > 0.0)),
            "knn_mean_entropy_val": float(np.mean(nw_val["entropy"])),
        }
        records.append(rec)
        if tau_best_nll < best_val_nll:
            best_val_nll = tau_best_nll
            best_tau = float(tau)

    val_query_telemetry = dict(val_buf["query_telemetry"])
    del fit_buf, val_buf, P_fit, P_val
    gc.collect()
    print(
        f"[rkhs_knn] tau sweep ({len(records)} pts, median_d1={median_d1:.4f}, {time.perf_counter() - t0:.1f}s): "
        f"selected tau={best_tau:.6f} (val_nll={best_val_nll:.5f})",
        flush=True,
    )
    print(
        f"[rkhs_knn] dev_val_clean measured query telemetry (N={val_query_telemetry['n_queries']:,}, "
        f"threads={val_query_telemetry['threads']}): "
        f"mean_cands={val_query_telemetry['mean_candidates_per_query']:.1f}, "
        f"p95_cands={val_query_telemetry['p95_candidates_per_query']:.1f}, "
        f"max_cands={val_query_telemetry['max_candidates_per_query']:,}, "
        f"ms/query={val_query_telemetry['ms_per_query']:.4f}",
        flush=True,
    )
    if return_telemetry:
        return best_tau, median_d1, records, val_query_telemetry
    return best_tau, median_d1, records


# ---------------------------------------------------------------------------
# 7. Launch-Gate Microbenchmark (1M synthetic store, nlist=328, nprobe=8, d=64)
# ---------------------------------------------------------------------------

def benchmark_synthetic_1m_store(
    *,
    n_keys: int = 1_000_000,
    nlist: int = 328,
    nprobe: int = 8,
    d_key: int = 64,
    d_out: int = 384,
    top_k: int = 256,
    n_queries: int = 256,
    prod_nlist: int = 32_768,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Run the `/` launch-gate microbenchmark on the exact shipped query code path."""
    rng = np.random.default_rng(int(seed))
    keys_f32 = rng.standard_normal((int(n_keys), int(d_key)), dtype=np.float32)
    vals_i16 = rng.integers(0, 16_384, size=int(n_keys), dtype=np.int16)
    gidx_i32 = np.arange(int(n_keys), dtype=np.int32)
    centroids_f32 = rng.standard_normal((int(nlist), int(d_key)), dtype=np.float32)
    P_f64 = rng.standard_normal((int(d_key), int(d_out))).astype(np.float64) * 0.05

    # Match production list-size distribution (~3,052 keys/list at nlist=328 for 1M keys)
    base_sz = int(n_keys) // int(nlist)
    rem = int(n_keys) - base_sz * int(nlist)
    sizes = np.full(int(nlist), base_sz, dtype=np.int64)
    sizes[:rem] += 1
    list_offsets = np.zeros(int(nlist) + 1, dtype=np.int64)
    list_offsets[1:] = np.cumsum(sizes)

    store = RKHSKNNStore(
        keys_f32=keys_f32,
        vals=vals_i16,
        gidx_i32=gidx_i32,
        list_offsets_i64=list_offsets,
        centroids_f32=centroids_f32,
        proj_P_f64=P_f64,
        manifest={"synthetic": True},
    )

    h_warm = rng.standard_normal((16, int(d_out)), dtype=np.float32)
    h_bench = rng.standard_normal((int(n_queries), int(d_out)), dtype=np.float32)

    # Warmup JIT + caches on exact shipped query path
    d_w, v_w, _, l_w = store.query_h_topk_f64(h_warm, nprobe=int(nprobe), top_k=int(top_k))
    _ = store.nw_from_topk_f64(d_w, v_w, l_w, tau=1.0)

    # Time exact shipped end-to-end query path (projection + centroid scan + candidate scan + NW)
    t0 = time.perf_counter()
    dists, vals, _, lens = store.query_h_topk_f64(h_bench, nprobe=int(nprobe), top_k=int(top_k))
    _ = store.nw_from_topk_f64(dists, vals, lens, tau=1.0)
    dt_1m = time.perf_counter() - t0
    ms_per_query_1m = (dt_1m * 1000.0) / float(n_queries)

    # Measure mean candidates scanned per query
    q_bench = project_h_to_keys_f64(h_bench, P_f64)
    probed = select_nprobe_centroids_f64(q_bench, centroids_f32, int(nprobe))
    cands_per_q = (list_offsets[probed + 1] - list_offsets[probed]).sum(axis=1)
    mean_cands = float(np.mean(cands_per_q))

    # Also measure production-scale centroid scan (nlist=32,768) for full-scale projection
    prod_cents = rng.standard_normal((int(prod_nlist), int(d_key)), dtype=np.float32)
    _ = select_nprobe_centroids_f64(q_bench[:16], prod_cents, int(nprobe))
    t_c0 = time.perf_counter()
    _ = select_nprobe_centroids_f64(q_bench, prod_cents, int(nprobe))
    dt_prod_c = time.perf_counter() - t_c0
    prod_centroid_ms = (dt_prod_c * 1000.0) / float(n_queries)

    # Measure tiny nlist=328 centroid scan so projected 100M avoids double-counting
    t_s0 = time.perf_counter()
    _ = select_nprobe_centroids_f64(q_bench, centroids_f32, int(nprobe))
    small_centroid_ms = ((time.perf_counter() - t_s0) * 1000.0) / float(n_queries)
    projected_100m_ms = (ms_per_query_1m - small_centroid_ms) + prod_centroid_ms

    threads = int(numba.get_num_threads())
    return {
        "n_keys": int(n_keys),
        "nlist": int(nlist),
        "nprobe": int(nprobe),
        "d_key": int(d_key),
        "top_k": int(top_k),
        "n_queries": int(n_queries),
        "threads": threads,
        "mean_candidates_per_query": mean_cands,
        "ms_per_query_1m_store": round(ms_per_query_1m, 4),
        "prod_centroid_32k_ms_per_query": round(prod_centroid_ms, 4),
        "projected_prod_100m_ms_per_query": round(projected_100m_ms, 4),
        "launch_gate_limit_ms": 4.5,
        "passed_launch_gate": bool(projected_100m_ms <= 4.5 and ms_per_query_1m <= 4.5),
    }


# ---------------------------------------------------------------------------
# 8. Strict-331 MV Anatomy Breakdown from Certified .f32 Dumps (§3 7A)
# ---------------------------------------------------------------------------

def compute_strict_mv_anatomy(
    base_f32: np.ndarray,
    cand_f32: np.ndarray,
    gate_docs: Sequence[np.ndarray],
    gate_raw: Sequence[bytes],
    strict_mask: np.ndarray,
    vocab_bytes: Sequence[bytes],
    fit_tok_counts: np.ndarray,
) -> dict[str, Any]:
    """Decompose strict331 marginal value (`base - cand`) by first-use/repeat, repetition lag, and fit frequency."""
    b_arr = np.asarray(base_f32, dtype=np.float64)
    c_arr = np.asarray(cand_f32, dtype=np.float64)
    mask = np.asarray(strict_mask, dtype=np.bool_)
    tok_blens = np.asarray([len(b) for b in vocab_bytes], dtype=np.int64)
    fit_cnt = np.asarray(fit_tok_counts, dtype=np.int64)

    use_keys = ("first_use_in_doc", "repeat_in_doc")
    lag_keys = ("never_in_doc", "lag_1_16", "lag_17_64", "lag_65_256", "lag_257_1024", "lag_gt_1024")
    freq_keys = ("rare_le_10", "low_11_100", "mid_101_1000", "high_1001_10000", "very_high_gt_10000")

    def _init_tbl(keys: tuple[str, ...]) -> dict[str, list[float]]:
        # [n_toks, n_bytes, base_nats, cand_nats]
        return {k: [0.0, 0.0, 0.0, 0.0] for k in keys}

    tbl_use = _init_tbl(use_keys)
    tbl_lag = _init_tbl(lag_keys)
    tbl_freq = _init_tbl(freq_keys)

    tot_toks = 0
    tot_bytes = 0
    tot_base_nats = 0.0
    tot_cand_nats = 0.0

    byte_pos = 0
    for di, (doc, raw) in enumerate(zip(gate_docs, gate_raw)):
        doc_nb = len(raw)
        if not mask[di]:
            byte_pos += doc_nb
            continue
        arr = np.ascontiguousarray(doc, dtype=np.int32)
        last_seen: dict[int, int] = {}
        cur_b = byte_pos
        for t, w_i in enumerate(arr.tolist()):
            lb = int(tok_blens[w_i])
            bn = float(b_arr[cur_b : cur_b + lb].sum())
            cn = float(c_arr[cur_b : cur_b + lb].sum())
            cur_b += lb

            tot_toks += 1
            tot_bytes += lb
            tot_base_nats += bn
            tot_cand_nats += cn

            prev_t = last_seen.get(w_i)
            if prev_t is None:
                u_key = "first_use_in_doc"
                l_key = "never_in_doc"
            else:
                u_key = "repeat_in_doc"
                lag = t - prev_t
                if lag <= 16:
                    l_key = "lag_1_16"
                elif lag <= 64:
                    l_key = "lag_17_64"
                elif lag <= 256:
                    l_key = "lag_65_256"
                elif lag <= 1024:
                    l_key = "lag_257_1024"
                else:
                    l_key = "lag_gt_1024"
            last_seen[w_i] = t

            fc = int(fit_cnt[w_i]) if 0 <= w_i < len(fit_cnt) else 0
            if fc <= 10:
                f_key = "rare_le_10"
            elif fc <= 100:
                f_key = "low_11_100"
            elif fc <= 1000:
                f_key = "mid_101_1000"
            elif fc <= 10000:
                f_key = "high_1001_10000"
            else:
                f_key = "very_high_gt_10000"

            for tbl, key in ((tbl_use, u_key), (tbl_lag, l_key), (tbl_freq, f_key)):
                acc = tbl[key]
                acc[0] += 1.0
                acc[1] += float(lb)
                acc[2] += bn
                acc[3] += cn

        if cur_b - byte_pos != doc_nb:
            raise ValueError(
                f"Token byte sum ({cur_b - byte_pos}) != raw doc bytes ({doc_nb}) on gate doc {di}"
            )
        byte_pos += doc_nb

    tot_delta_nats = tot_base_nats - tot_cand_nats

    def _finalize(tbl: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, (nt, nb, bn, cn) in tbl.items():
            nt_i = int(nt)
            nb_i = int(nb)
            dn = bn - cn
            out[k] = {
                "n_tokens": nt_i,
                "n_bytes": nb_i,
                "frac_tokens": float(nt / max(tot_toks, 1)),
                "base_nats_per_byte": float(bn / max(nb, 1.0)),
                "cand_nats_per_byte": float(cn / max(nb, 1.0)),
                "mv_nats_per_byte": float(dn / max(nb, 1.0)),
                "base_nats_per_tok": float(bn / max(nt, 1.0)),
                "cand_nats_per_tok": float(cn / max(nt, 1.0)),
                "mv_nats_per_tok": float(dn / max(nt, 1.0)),
                "share_of_total_mv": float(dn / tot_delta_nats) if abs(tot_delta_nats) > 1e-12 else 0.0,
            }
        return out

    return {
        "n_strict_docs": int(np.count_nonzero(mask)),
        "total_tokens": int(tot_toks),
        "total_bytes": int(tot_bytes),
        "base_nats_per_byte": float(tot_base_nats / max(tot_bytes, 1)),
        "cand_nats_per_byte": float(tot_cand_nats / max(tot_bytes, 1)),
        "total_mv_nats_per_byte": float(tot_delta_nats / max(tot_bytes, 1)),
        "first_use_vs_repeat": _finalize(tbl_use),
        "repetition_lag_buckets": _finalize(tbl_lag),
        "fit_frequency_bands": _finalize(tbl_freq),
    }


__all__ = [
    "RKHSKNNConfig",
    "RKHSKNNSparseExpert",
    "RKHSKNNStore",
    "STORE_REQUIRED_FILES",
    "SharedACBLDenseAdapter",
    "SharedACBLIndSparseAdapter",
    "SharedACBLv2EvalHub",
    "TAU_REL_GRID",
    "benchmark_synthetic_1m_store",
    "build_and_save_rkhs_store",
    "compute_readout_metric_P",
    "compute_strict_mv_anatomy",
    "extract_fit_keys_and_vals",
    "fit_ivf_kmeans_and_assign",
    "nw_sparse_from_topk_f64",
    "project_h_to_keys_f64",
    "scan_candidates_topk_f64",
    "select_nprobe_centroids_f64",
    "tune_rkhs_tau_on_dev",
]
