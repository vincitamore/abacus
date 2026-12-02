"""Step 7 Track 7B: Hierarchical Sparse Mixture of Convex Experts with 2-Level Class-Factored Softmax (`MoCE-Tree`).

Implements the locked Step 7 Contract v2 (§2 R1–R7, §3 Track 7B):
Strictly `tier="tier1"` (ZERO neural networks, ZERO hidden nonlinear activations, ZERO `torch.autograd`,
ZERO `.backward()`, ZERO `torch.optim`, ZERO `nn.Module`, ZERO `index_add_`/`scatter_add_`, ZERO val/test touch):

1. **Deterministic 2-Level Frequency-Bin Class Partition (`FrequencyClassTree`)**:
   - `c(w) in {0..C-1}` (`C = 128` full, smaller in smoke): tokens sorted by fit unigram count descending
     (ascending token ID tie-break), greedily partitioned into `C` equal-unigram-mass classes.
   - Exact factorization preserving ACBL v2 constituent-piece folding `(V_first, V_last)` in the base:
       `log p(w | h) = [W_c h + b_c]_{c(w)} - lse_c(.) + [V_eff h + b]_w - lse_{w' in c(w)}(.)`
   - Jointly strictly convex in all readout parameters for frozen `h_t`, reducing training readout FLOPs
     from `16,384 * d` to `(128 + E[|c|]) * d` (`~64x` fewer FLOPs, `>= 5x` real-GPU speedup -> KB1).
2. **Deterministic Hierarchical CPU-`fp64` Hard Router (`HierarchicalKMeansRouter`)**:
   - Tree levels `8 -> 32 -> 128` (branching `(8, 4, 4)` full; configurable for smoke) fit once via seeded
     CPU `fp64` k-means++ + fixed-iteration full-batch Lloyd's on a uniform stride sample of rung `h_t`.
   - Frozen `.npz` artifact with SHA-256 provenance (R2).
   - Eval descends top-down via row-independent CPU `fp64` squared distances and `np.lexsort` index tie-break (R3).
3. **Top-Down Support-Restricted Experts with Parent-Child L2 Shrinkage (`MoCETreePredictor`)**:
   - Level 0 (`K = 1`): global class-factored base `(W_c, b_c, V_tok, V_first, V_last, b)`.
   - Levels `1..3` (`K in {8, 32, 128}`): per-expert full `Delta_W_c,k (C, d)` + `Delta_b_c,k (C,)`,
     support-restricted `Delta_V_k` on top-`M_L` routed tokens (`M_L = 2048` at `K <= 32`, `1024` at `K = 128`),
     and full `Delta_b_k (V,)`, regularized by exact parent-child shrinkage `lambda_Delta ||Delta_child - Delta_parent||^2`.
   - Because hard routing decouples sibling experts and parent weights are frozen, the joint Level-`L`
     convex objective separates into `K_L` exact independent strictly convex subproblems (each with exact
     `lambda_eff,k = lambda_Delta * (N / N_k)` Bayesian shrinkage!), solved via Jacobi-preconditioned L-BFGS-B.
   - `lambda_Delta` per level is selected from a 4-point grid strictly on `dev_all_clean`; `K* in {8, 32, 128}`
     is selected strictly on `dev_all_clean` (R7).
4. **Exact `0.0` ULP Row-Independent CPU `fp64` Eval (R1)**:
   - Both `predict_doc_probs` and `step_predict_batch` compute frozen Layer-1 `h_f64` in CPU `fp64`
     (reusing `acbl_v2_features` read-only) and call ONE row-independent CPU `fp64` function
     `eval_moce_probs_from_h_f64`, casting to `fp32` ONLY at the final output assignment.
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
import scipy.optimize
import torch
import torch.nn.functional as F

from .acbl import (
    _build_batch_lag_ids_numba,
    _build_doc_batches,
    _build_h_eval_rows_range,
)
from .acbl_features import compute_doc_batch_states_f32
from .acbl_v2 import (
    _fold_piece_factors_2d_f64,
    _gather_piece_grad_1d_f64,
    _gather_piece_grad_2d_f64,
)
from .acbl_v2_features import (
    ACBLv2StreamState,
    FlatCorpusV2,
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    extract_doc_eval_features_v2_f64,
)
from .acbl_v2_scale import (
    ACBLv2ScaleConfig,
    ACBLv2ScalePredictor,
    _build_is_doc_start_mask,
    _h2d_cast,
)
from .dasan import configure_determinism, det_mm
from .oof_logitboost import _rss_gb, _run_parallel_chunks
from .word_boundary_kn import VocabPieceMap, build_vocab_piece_map


# ---------------------------------------------------------------------------
# Determinism & Provenance Helpers
# ---------------------------------------------------------------------------

def _arrays_sha256(arrays: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        c = np.ascontiguousarray(arr)
        h.update(str(c.shape).encode("ascii"))
        h.update(str(c.dtype).encode("ascii"))
        h.update(c.tobytes())
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MoCETreeConfig:
    n_classes: int = 128
    router_branching: tuple[int, ...] = (8, 4, 4)        # levels -> K = (8, 32, 128)
    support_caps: tuple[int, ...] = (2048, 2048, 1024)   # |S_k| per level (K=8, 32, 128)
    router_sample_tokens: int = 200_000
    router_lloyd_iters: int = 20

    # Base (K = 1) regularization & L-BFGS-B
    lam_cls: float = 1e-6
    lam_v: float = 1e-6
    lam_b: float = 1e-8
    base_cls_maxiter: int = 40
    base_word_maxiter: int = 35

    # Expert levels (K in {8, 32, 128}) — 4-point parent-child shrinkage grid selected on dev_all_clean (R7)
    lam_delta_grid: tuple[float, ...] = (1e-4, 2e-5, 4e-6, 1e-6)
    expert_cls_maxiter: int = 25
    expert_word_maxiter: int = 20
    lbfgs_maxcor: int = 10
    lbfgs_gtol: float = 1e-8
    lbfgs_ftol: float = 1e-9

    # Batching & eval budgets
    gpu_chunk_tokens: int = 16_384
    dev_select_max_tokens: int = 262_144
    seed: int = 20261201
    device: str = "cuda"

    @property
    def level_ks(self) -> tuple[int, ...]:
        ks: list[int] = []
        acc = 1
        for b in self.router_branching:
            acc *= int(b)
            ks.append(acc)
        return tuple(ks)

    @classmethod
    def smoke(cls, device: str = "cpu") -> "MoCETreeConfig":
        return cls(
            n_classes=16,
            router_branching=(2, 2, 2),          # K = (2, 4, 8)
            support_caps=(64, 48, 32),
            router_sample_tokens=4_096,
            router_lloyd_iters=8,
            lam_cls=1e-4,
            lam_v=1e-4,
            lam_b=1e-6,
            base_cls_maxiter=12,
            base_word_maxiter=12,
            lam_delta_grid=(1e-2, 2e-3, 5e-4, 1e-4),
            expert_cls_maxiter=10,
            expert_word_maxiter=10,
            lbfgs_maxcor=8,
            lbfgs_gtol=1e-8,
            lbfgs_ftol=1e-9,
            gpu_chunk_tokens=1_024,
            dev_select_max_tokens=16_384,
            seed=20261201,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "MoCETreeConfig":
        return cls(
            n_classes=128,
            router_branching=(8, 4, 4),          # K = (8, 32, 128)
            support_caps=(2048, 2048, 1024),
            router_sample_tokens=200_000,
            router_lloyd_iters=20,
            lam_cls=1e-6,
            lam_v=1e-6,
            lam_b=1e-8,
            base_cls_maxiter=40,
            base_word_maxiter=35,
            lam_delta_grid=(1e-4, 2e-5, 4e-6, 1e-6),
            expert_cls_maxiter=25,
            expert_word_maxiter=20,
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-8,
            lbfgs_ftol=1e-9,
            gpu_chunk_tokens=16_384,
            dev_select_max_tokens=262_144,
            seed=20261201,
            device=device,
        )


# ---------------------------------------------------------------------------
# 1. Deterministic 2-Level Frequency-Bin Class Partition (`FrequencyClassTree`)
# ---------------------------------------------------------------------------

@dataclass
class FrequencyClassTree:
    vocab_size: int
    n_classes: int
    tok_to_class: np.ndarray        # (V,) int32 in [0, C-1]
    tok_to_slot: np.ndarray         # (V,) int32 in [0, |c|-1]
    class_offsets: np.ndarray       # (C+1,) int32 CSR offsets into class_members
    class_members: np.ndarray       # (V,) int32 token IDs grouped by class
    fit_unigram_counts: np.ndarray  # (V,) int64
    sha256: str

    @property
    def max_class_size(self) -> int:
        return int(np.max(np.diff(self.class_offsets))) if self.n_classes > 0 else 0

    @property
    def expected_class_size(self) -> float:
        sizes = np.diff(self.class_offsets).astype(np.float64)
        cnt_f = self.fit_unigram_counts.astype(np.float64)
        tot = float(cnt_f.sum())
        if tot <= 0.0:
            return float(np.mean(sizes)) if len(sizes) > 0 else 0.0
        return float(np.sum(cnt_f * sizes[self.tok_to_class]) / tot)

    def to_npz_dict(self, prefix: str = "tree_") -> dict[str, np.ndarray]:
        return {
            f"{prefix}tok_to_class": np.ascontiguousarray(self.tok_to_class, dtype=np.int32),
            f"{prefix}tok_to_slot": np.ascontiguousarray(self.tok_to_slot, dtype=np.int32),
            f"{prefix}class_offsets": np.ascontiguousarray(self.class_offsets, dtype=np.int32),
            f"{prefix}class_members": np.ascontiguousarray(self.class_members, dtype=np.int32),
            f"{prefix}fit_unigram_counts": np.ascontiguousarray(self.fit_unigram_counts, dtype=np.int64),
        }

    @classmethod
    def from_npz(cls, zf: Any, prefix: str = "tree_") -> "FrequencyClassTree":
        t2c = np.ascontiguousarray(zf[f"{prefix}tok_to_class"], dtype=np.int32)
        t2s = np.ascontiguousarray(zf[f"{prefix}tok_to_slot"], dtype=np.int32)
        coff = np.ascontiguousarray(zf[f"{prefix}class_offsets"], dtype=np.int32)
        cmem = np.ascontiguousarray(zf[f"{prefix}class_members"], dtype=np.int32)
        funi = np.ascontiguousarray(zf[f"{prefix}fit_unigram_counts"], dtype=np.int64)
        sha = _arrays_sha256([t2c, coff, cmem])
        return cls(
            vocab_size=int(len(t2c)),
            n_classes=int(len(coff) - 1),
            tok_to_class=t2c,
            tok_to_slot=t2s,
            class_offsets=coff,
            class_members=cmem,
            fit_unigram_counts=funi,
            sha256=sha,
        )


def build_frequency_class_tree(
    fit_docs: Sequence[np.ndarray],
    vocab_size: int,
    n_classes: int = 128,
) -> FrequencyClassTree:
    """Build deterministic greedy equal-unigram-mass frequency-bin class partition (`c(w) in 0..C-1`)."""
    v = int(vocab_size)
    c_num = max(1, min(int(n_classes), v))
    counts = np.zeros(v, dtype=np.int64)
    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int64)
        if len(arr) > 0:
            counts += np.bincount(arr, minlength=v)[:v]

    # Descending fit count, ascending token ID tie-break (exact deterministic order!)
    order = np.lexsort((np.arange(v, dtype=np.int64), -counts))
    # Add +1 Laplace floor ONLY for mass balancing so zero-count tail tokens distribute evenly
    mass = counts.astype(np.float64) + 1.0
    rem_mass = float(mass.sum())
    rem_cls = c_num

    tok_to_class = np.empty(v, dtype=np.int32)
    tok_to_slot = np.empty(v, dtype=np.int32)
    class_offsets = np.zeros(c_num + 1, dtype=np.int32)
    class_members = np.empty(v, dtype=np.int32)

    pos = 0
    for c in range(c_num):
        if c == c_num - 1:
            end = v
        else:
            target = rem_mass / float(rem_cls)
            max_end = v - (rem_cls - 1)
            acc = 0.0
            end = pos
            while end < max_end:
                acc += float(mass[order[end]])
                end += 1
                if acc >= target:
                    break
            rem_mass -= acc
            rem_cls -= 1

        # Sort members ascending by token ID within each class for clean cache-friendly indexing
        mem = np.sort(order[pos:end].astype(np.int32))
        class_offsets[c] = np.int32(pos)
        class_offsets[c + 1] = np.int32(end)
        class_members[pos:end] = mem
        for slot_i, tok_id in enumerate(mem):
            tok_to_class[int(tok_id)] = np.int32(c)
            tok_to_slot[int(tok_id)] = np.int32(slot_i)
        pos = end

    assert pos == v
    sha = _arrays_sha256([tok_to_class, class_offsets, class_members])
    return FrequencyClassTree(
        vocab_size=v,
        n_classes=c_num,
        tok_to_class=tok_to_class,
        tok_to_slot=tok_to_slot,
        class_offsets=class_offsets,
        class_members=class_members,
        fit_unigram_counts=counts,
        sha256=sha,
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Hierarchical CPU-`fp64` Hard Router (`8 -> 32 -> 128`)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _sq_dists_to_centroids_range_f64(
    lo: int,
    hi: int,
    h_f64: np.ndarray,       # (N, d) fp64
    centroids: np.ndarray,   # (K, d) fp64
    out_d: np.ndarray,       # (N, K) fp64
) -> None:
    """Strictly row-independent CPU `fp64` squared Euclidean distances (0.0 ULP batch == stream!)."""
    k_num = centroids.shape[0]
    d = h_f64.shape[1]
    for i in range(lo, hi):
        for c in range(k_num):
            acc = 0.0
            for j in range(d):
                diff = h_f64[i, j] - centroids[c, j]
                acc += diff * diff
            out_d[i, c] = acc


@numba.njit(nogil=True, cache=False)
def _sq_dists_to_child_centroids_range_f64(
    lo: int,
    hi: int,
    h_f64: np.ndarray,         # (N, d) fp64
    parent_ids: np.ndarray,    # (N,) int32
    child_cents: np.ndarray,   # (n_parents, branch, d) fp64
    out_d: np.ndarray,         # (N, branch) fp64
) -> None:
    """Strictly row-independent CPU `fp64` squared distances to each row's parent's child centroids."""
    branch = child_cents.shape[1]
    d = h_f64.shape[1]
    for i in range(lo, hi):
        p = int(parent_ids[i])
        for c in range(branch):
            acc = 0.0
            for j in range(d):
                diff = h_f64[i, j] - child_cents[p, c, j]
                acc += diff * diff
            out_d[i, c] = acc


def _argmin_lexsort_f64(dists: np.ndarray) -> np.ndarray:
    """Deterministic `np.lexsort` row-wise argmin with ascending index tie-break (Rule R3!)."""
    n, m = dists.shape
    if n == 0:
        return np.empty(0, dtype=np.int32)
    idx_grid = np.broadcast_to(np.arange(m, dtype=np.int64)[None, :], (n, m))
    order = np.lexsort((idx_grid, dists), axis=1)
    return np.ascontiguousarray(order[:, 0], dtype=np.int32)


def _lloyd_kmeans_f64(
    x_f64: np.ndarray,
    k: int,
    n_iters: int,
    seed: int,
    fallback_center: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic full-batch CPU `fp64` k-means++ + fixed-iter Lloyd's (`R4`)."""
    x = np.ascontiguousarray(x_f64, dtype=np.float64)
    n, d = x.shape
    k = int(k)
    rng = np.random.default_rng(int(seed))

    if n == 0:
        base = np.zeros(d, dtype=np.float64) if fallback_center is None else np.asarray(fallback_center, dtype=np.float64)
        cents = np.repeat(base[None, :], k, axis=0)
        for c in range(k):
            cents[c, c % d] += 1e-4 * float(c + 1)
        return cents, np.empty(0, dtype=np.int32)

    # Seeded k-means++ initialization in strict CPU fp64
    cents = np.empty((k, d), dtype=np.float64)
    first_i = int(rng.integers(0, n))
    cents[0] = x[first_i]
    min_sq = np.sum((x - cents[0][None, :]) ** 2, axis=1)
    for c in range(1, k):
        tot = float(min_sq.sum())
        if tot <= 1e-30:
            # All points collapsed or fewer unique points than k -> deterministic perturbation
            src = x[c % n].copy()
            src[c % d] += 1e-4 * float(c)
            cents[c] = src
        else:
            probs = min_sq / tot
            # Deterministic CDF search on fp64
            u = float(rng.random())
            cdf = np.cumsum(probs)
            pick = int(np.searchsorted(cdf, u, side="right"))
            pick = min(max(pick, 0), n - 1)
            cents[c] = x[pick]
        sq_new = np.sum((x - cents[c][None, :]) ** 2, axis=1)
        min_sq = np.minimum(min_sq, sq_new)

    dists = np.empty((n, k), dtype=np.float64)
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(max(1, int(n_iters))):
        _run_parallel_chunks(_sq_dists_to_centroids_range_f64, n, x, cents, dists)
        new_assign = _argmin_lexsort_f64(dists)
        for c in range(k):
            mask = new_assign == c
            cnt_c = int(np.sum(mask))
            if cnt_c > 0:
                cents[c] = np.mean(x[mask], axis=0, dtype=np.float64)
            else:
                # Deterministic re-seed of empty cluster to highest-error point (tie by lowest index)
                row_err = dists[np.arange(n), new_assign]
                far_order = np.lexsort((np.arange(n, dtype=np.int64), -row_err))
                cents[c] = x[int(far_order[0])].copy()
                cents[c, c % d] += 1e-5 * float(c + 1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign

    _run_parallel_chunks(_sq_dists_to_centroids_range_f64, n, x, cents, dists)
    assign = _argmin_lexsort_f64(dists)
    return np.ascontiguousarray(cents, dtype=np.float64), assign


@dataclass
class HierarchicalKMeansRouter:
    """Frozen hierarchical hard router (`8 -> 32 -> 128`, CPU `fp64` + `np.lexsort` ties, R2/R3)."""

    d_out: int
    branching: tuple[int, ...]               # e.g. (8, 4, 4)
    level_centroids: list[np.ndarray]        # level 0: (b0, d); level l>=1: (K_{l-1}, b_l, d) fp64
    sha256: str

    @property
    def n_levels(self) -> int:
        return len(self.branching)

    @property
    def level_ks(self) -> tuple[int, ...]:
        ks: list[int] = []
        acc = 1
        for b in self.branching:
            acc *= int(b)
            ks.append(acc)
        return tuple(ks)

    def route_h_f64(self, h_f64: np.ndarray, up_to_level: Optional[int] = None) -> np.ndarray:
        """Route `(N, d_out) fp64` -> `(L_use, N) int32` global expert IDs per level (0.0 ULP batch == stream!)."""
        h = np.ascontiguousarray(h_f64, dtype=np.float64)
        n = h.shape[0]
        l_use = self.n_levels if up_to_level is None else min(int(up_to_level), self.n_levels)
        out = np.empty((l_use, n), dtype=np.int32)
        if n == 0 or l_use == 0:
            return out

        # Level 0: root -> branching[0]
        b0 = int(self.branching[0])
        d0 = np.empty((n, b0), dtype=np.float64)
        _run_parallel_chunks(_sq_dists_to_centroids_range_f64, n, h, self.level_centroids[0], d0)
        cur = _argmin_lexsort_f64(d0)
        out[0] = cur

        # Levels 1..l_use-1: parent -> child in 0..b_l-1 -> global ID = parent * b_l + child
        for lvl in range(1, l_use):
            bl = int(self.branching[lvl])
            dl = np.empty((n, bl), dtype=np.float64)
            _run_parallel_chunks(
                _sq_dists_to_child_centroids_range_f64, n, h, cur, self.level_centroids[lvl], dl
            )
            child = _argmin_lexsort_f64(dl)
            cur = (cur * np.int32(bl) + child).astype(np.int32)
            out[lvl] = cur
        return out

    def route_h_f16_chunked(
        self, h_f16: np.ndarray, up_to_level: Optional[int] = None, chunk: int = 65_536
    ) -> np.ndarray:
        """Route large `(N, d_out) fp16` training cache in bounded RAM using exact CPU `fp64` routing."""
        n = int(h_f16.shape[0])
        l_use = self.n_levels if up_to_level is None else min(int(up_to_level), self.n_levels)
        out = np.empty((l_use, n), dtype=np.int32)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            h_blk = torch.from_numpy(np.ascontiguousarray(h_f16[s0:s1])).double().numpy()
            out[:, s0:s1] = self.route_h_f64(h_blk, up_to_level=l_use)
        return out

    def to_npz_dict(self, prefix: str = "router_") -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {
            f"{prefix}branching": np.asarray(self.branching, dtype=np.int32),
        }
        for i, c in enumerate(self.level_centroids):
            d[f"{prefix}cent_{i}"] = np.ascontiguousarray(c, dtype=np.float64)
        return d

    @classmethod
    def from_npz(cls, zf: Any, prefix: str = "router_") -> "HierarchicalKMeansRouter":
        branching = tuple(int(x) for x in zf[f"{prefix}branching"].tolist())
        cents = [np.ascontiguousarray(zf[f"{prefix}cent_{i}"], dtype=np.float64) for i in range(len(branching))]
        d_out = int(cents[0].shape[-1])
        sha = _arrays_sha256(cents)
        return cls(d_out=d_out, branching=branching, level_centroids=cents, sha256=sha)


def fit_hierarchical_router(
    h_cache_f16: np.ndarray,
    branching: tuple[int, ...] = (8, 4, 4),
    *,
    sample_tokens: int = 200_000,
    lloyd_iters: int = 20,
    seed: int = 20261201,
) -> HierarchicalKMeansRouter:
    """Fit frozen hierarchical CPU-`fp64` Lloyd's router on a uniform stride sample of `h_t` (`R2`, `R4`)."""
    n_tot, d_out = h_cache_f16.shape
    m = min(int(n_tot), max(int(sample_tokens), 1))
    idx = np.linspace(0, n_tot - 1, m, dtype=np.int64)
    # Deduplicate ascending indices
    idx = np.unique(idx)
    x_samp = torch.from_numpy(np.ascontiguousarray(h_cache_f16[idx])).double().numpy()

    level_centroids: list[np.ndarray] = []
    # Level 0
    b0 = int(branching[0])
    c0, assign = _lloyd_kmeans_f64(x_samp, b0, lloyd_iters, seed=seed + 11)
    level_centroids.append(c0)

    # Levels 1..L-1
    n_parents = b0
    for lvl in range(1, len(branching)):
        bl = int(branching[lvl])
        cl_arr = np.empty((n_parents, bl, d_out), dtype=np.float64)
        next_assign = np.empty_like(assign)
        for p in range(n_parents):
            mask = assign == p
            x_p = x_samp[mask]
            p_cent = level_centroids[lvl - 1][p] if lvl == 1 else level_centroids[lvl - 1][p // int(branching[lvl - 1]), p % int(branching[lvl - 1])]
            cp, a_p = _lloyd_kmeans_f64(
                x_p, bl, lloyd_iters, seed=seed + 1000 * lvl + p, fallback_center=p_cent
            )
            cl_arr[p] = cp
            if len(a_p) > 0:
                next_assign[mask] = (np.int32(p * bl) + a_p).astype(np.int32)
        level_centroids.append(cl_arr)
        assign = next_assign
        n_parents *= bl

    sha = _arrays_sha256(level_centroids)
    return HierarchicalKMeansRouter(
        d_out=int(d_out),
        branching=tuple(int(b) for b in branching),
        level_centroids=level_centroids,
        sha256=sha,
    )


# ---------------------------------------------------------------------------
# 3. Frozen Layer-1 ACBL v2 Loader & Training `H_f16` Extractor (Read-Only!)
# ---------------------------------------------------------------------------

def load_frozen_acbl_v2(
    weights_path: str | Path,
    fit_docs: Sequence[np.ndarray],
    vocab_bytes: Sequence[bytes],
    *,
    piece_map: Optional[VocabPieceMap] = None,
    device: str = "cpu",
) -> ACBLv2ScalePredictor:
    """Load ANY saved ACBL v2 `.npz` (`run_step7_slope` Run-12 shape OR Run-13b `s6b_a_weights.npz`)."""
    in_p = Path(weights_path)
    if not in_p.is_file():
        raise FileNotFoundError(f"ACBL v2 weights file not found: {in_p}")
    pmap = piece_map if piece_map is not None else build_vocab_piece_map(vocab_bytes)
    v = len(vocab_bytes)

    with np.load(in_p, allow_pickle=False) as zf:
        meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8")) if "meta_json" in zf else {}
        c_arr = np.ascontiguousarray(zf["C"], dtype=np.float64)
        b_arr = np.ascontiguousarray(zf["B"], dtype=np.float64)
        a_arr = np.ascontiguousarray(zf["A"], dtype=np.float64)
        n_lags, d_u, d_add = int(c_arr.shape[0]), int(c_arr.shape[1]), int(c_arr.shape[2])
        n_bilin_lags, d_bilin = int(b_arr.shape[0]), int(b_arr.shape[2])
        d_attn = int(a_arr.shape[2])
        snap = {k: np.ascontiguousarray(zf[k], dtype=np.float64) for k in zf.files if k != "meta_json"}

    cfg = ACBLv2ScaleConfig.smoke(device=device) if v <= 1024 else ACBLv2ScaleConfig.full(device=device)
    cfg.d_u = d_u
    cfg.d_add = d_add
    cfg.d_bilin = d_bilin
    cfg.d_attn = d_attn
    cfg.n_lags = n_lags
    cfg.n_bilin_lags = n_bilin_lags
    if "w1" in meta:
        cfg.w1 = int(meta["w1"])
    if "w2" in meta:
        cfg.w2 = int(meta["w2"])
    if "d_k" in meta:
        cfg.d_k = int(meta["d_k"])
    if "top_k" in meta:
        cfg.top_k = int(meta["top_k"])
    if "rep_window" in meta:
        cfg.rep_window = int(meta["rep_window"])

    acbl = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=vocab_bytes, name="frozen_acbl_v2_l1")
    acbl.vocab_size = v
    acbl.bos_id = v
    acbl.piece_map = pmap
    acbl.sf_id = np.ascontiguousarray(pmap.shared_first_id, dtype=np.int32)
    acbl.sl_id = np.ascontiguousarray(pmap.shared_last_id, dtype=np.int32)
    acbl.n_sf = int(pmap.n_shared_first)
    acbl.n_sl = int(pmap.n_shared_last)
    fit_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs if len(d) > 0]
    acbl.tables = build_vocab_syntax_tables_v2(vocab_bytes, fit_arrs)
    acbl._restore_state(snap)
    acbl.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
    acbl._fitted = True
    return acbl


@torch.no_grad()
def extract_frozen_h_cache_f16(
    acbl: ACBLv2ScalePredictor,
    docs: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract training `(H_f16 (N, d_out), tok_ids (N,))` from frozen Layer-1 ACBL v2 (`GPU fp32` allowed)."""
    assert acbl._fitted and acbl.tables is not None
    arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in docs if len(d) > 0]
    corpus: FlatCorpusV2 = build_flat_corpus_v2(arrs, acbl.tables, rep_window=int(acbl.cfg.rep_window))
    batches = _build_doc_batches(corpus.doc_starts, int(acbl.cfg.doc_batch_tokens))
    h_attn_f16 = acbl._build_h_attn_f16(corpus, batches)
    h_cache_f16 = acbl._build_h_cache_f16_from_hattn(corpus, h_attn_f16, batches)
    tok_ids = np.ascontiguousarray(corpus.tok_ids, dtype=np.int32).copy()
    del h_attn_f16, corpus, batches
    if acbl._device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return h_cache_f16, tok_ids


def extract_doc_h_f64_exact(acbl: ACBLv2ScalePredictor, doc_tokens: np.ndarray) -> np.ndarray:
    """Strictly CPU `fp64` Layer-1 state `h_f64 (N, d_out)` (skips ACBL full-V readout; 0.0 ULP!)."""
    assert acbl._fitted and acbl.tables is not None
    arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    n = len(arr)
    if n == 0:
        return np.empty((0, acbl.cfg.d_out), dtype=np.float64)
    feats = extract_doc_eval_features_v2_f64(
        arr,
        acbl.tables,
        acbl.U_eff,
        acbl.U_attn,
        w1=int(acbl.cfg.w1),
        w2=int(acbl.cfg.w2),
        d_k=int(acbl.cfg.d_k),
        top_k=int(acbl.cfg.top_k),
        rep_window=int(acbl.cfg.rep_window),
    )
    ds_single = np.array([0, n], dtype=np.int64)
    lag_ids = _build_batch_lag_ids_numba(arr, ds_single, acbl.cfg.max_lag, acbl.bos_id)
    h_f64 = np.empty((n, acbl.cfg.d_out), dtype=np.float64)
    _run_parallel_chunks(
        _build_h_eval_rows_range,
        n,
        lag_ids,
        feats["s_f64"],
        feats["s_lag_f64"],
        feats["z_f64"],
        feats["a_f64"],
        acbl.U_eff,
        acbl.Q_eff,
        acbl.C,
        acbl.M,
        acbl.W_z,
        acbl.B,
        acbl.N,
        acbl.G_z,
        acbl.A,
        h_f64,
    )
    return h_f64


# ---------------------------------------------------------------------------
# 4. Exact `0.0` ULP Row-Independent CPU `fp64` Eval Kernel (Rule R1!)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _eval_moce_probs_rows_range_f64(
    lo: int,
    hi: int,
    h_f64: np.ndarray,              # (N, d_out) fp64
    base_word_lg: np.ndarray,       # (N, V) fp64 (precomputed via CPU fp64 det_mm(h, V_eff0.T, 48)!)
    route_paths: np.ndarray,        # (L_act, N) int32 (empty (0, N) for K=1!)
    tok_to_class: np.ndarray,       # (V,) int32
    class_offsets: np.ndarray,      # (C+1,) int32
    class_members: np.ndarray,      # (V,) int32
    w_c_active: np.ndarray,         # (K_act, C, d_out) fp64 (effective class weights for active level!)
    b_c_active: np.ndarray,         # (K_act, C) fp64
    b_active: np.ndarray,           # (K_act, V) fp64 (effective word bias for active level!)
    # Sparse ancestor delta chain (up to 3 levels: L_act in {0, 1, 2, 3})
    l_act: int,
    s1_toks: np.ndarray,            # (K1, M1) int32 (-1 padded)
    dv1: np.ndarray,                # (K1, M1, d_out) fp64
    s2_toks: np.ndarray,            # (K2, M2) int32
    dv2: np.ndarray,                # (K2, M2, d_out) fp64
    s3_toks: np.ndarray,            # (K3, M3) int32
    dv3: np.ndarray,                # (K3, M3, d_out) fp64
    out_p32: np.ndarray,            # (N, V) fp32
) -> None:
    """Strictly row-independent CPU `fp64` 2-level factored MoCE readout (`0.0` ULP batch == stream!)."""
    v = base_word_lg.shape[1]
    d = h_f64.shape[1]
    c_num = class_offsets.shape[0] - 1

    cls_lg = np.empty(c_num, dtype=np.float64)
    cls_lp = np.empty(c_num, dtype=np.float64)
    word_lg = np.empty(v, dtype=np.float64)

    for i in range(lo, hi):
        k_leaf = int(route_paths[l_act - 1, i]) if l_act > 0 else 0

        # 1. Exact class log-probabilities log P(c | h_i, k_leaf)
        mx_c = -1e300
        for c in range(c_num):
            acc = b_c_active[k_leaf, c]
            for j in range(d):
                acc += w_c_active[k_leaf, c, j] * h_f64[i, j]
            cls_lg[c] = acc
            if acc > mx_c:
                mx_c = acc
        se_c = 0.0
        for c in range(c_num):
            se_c += math.exp(cls_lg[c] - mx_c)
        lse_c = mx_c + math.log(se_c)
        for c in range(c_num):
            cls_lp[c] = cls_lg[c] - lse_c

        # 2. Exact base word logits (precomputed CPU fp64 det_mm) + active expert bias
        for w in range(v):
            word_lg[w] = base_word_lg[i, w] + b_active[k_leaf, w]

        # 3. Add sparse hierarchical ancestor deltas (levels 1..l_act)
        if l_act >= 1:
            k1 = int(route_paths[0, i])
            m1 = s1_toks.shape[1]
            for s in range(m1):
                tok = int(s1_toks[k1, s])
                if tok < 0:
                    break
                acc = 0.0
                for j in range(d):
                    acc += dv1[k1, s, j] * h_f64[i, j]
                word_lg[tok] += acc
        if l_act >= 2:
            k2 = int(route_paths[1, i])
            m2 = s2_toks.shape[1]
            for s in range(m2):
                tok = int(s2_toks[k2, s])
                if tok < 0:
                    break
                acc = 0.0
                for j in range(d):
                    acc += dv2[k2, s, j] * h_f64[i, j]
                word_lg[tok] += acc
        if l_act >= 3:
            k3 = int(route_paths[2, i])
            m3 = s3_toks.shape[1]
            for s in range(m3):
                tok = int(s3_toks[k3, s])
                if tok < 0:
                    break
                acc = 0.0
                for j in range(d):
                    acc += dv3[k3, s, j] * h_f64[i, j]
                word_lg[tok] += acc

        # 4. Exact within-class softmax & factored probability exp(log P(c) + log P(w|c))
        for c in range(c_num):
            c0 = int(class_offsets[c])
            c1 = int(class_offsets[c + 1])
            lp_c = cls_lp[c]
            if c1 - c0 == 1:
                tok = int(class_members[c0])
                p_val = math.exp(lp_c)
                out_p32[i, tok] = np.float32(p_val if p_val > 1e-30 else 1e-30)
            else:
                mx_w = -1e300
                for p in range(c0, c1):
                    tok = int(class_members[p])
                    val = word_lg[tok]
                    if val > mx_w:
                        mx_w = val
                se_w = 0.0
                for p in range(c0, c1):
                    tok = int(class_members[p])
                    se_w += math.exp(word_lg[tok] - mx_w)
                lse_w = mx_w + math.log(se_w)
                for p in range(c0, c1):
                    tok = int(class_members[p])
                    p_val = math.exp(lp_c + (word_lg[tok] - lse_w))
                    out_p32[i, tok] = np.float32(p_val if p_val > 1e-30 else 1e-30)


@numba.njit(nogil=True, cache=False)
def _eval_moce_target_nll_rows_range_f64(
    lo: int,
    hi: int,
    h_f64: np.ndarray,              # (N, d_out) fp64
    y_toks: np.ndarray,             # (N,) int32
    route_paths: np.ndarray,        # (L_act, N) int32
    tok_to_class: np.ndarray,       # (V,) int32
    class_offsets: np.ndarray,      # (C+1,) int32
    class_members: np.ndarray,      # (V,) int32
    w_c_active: np.ndarray,         # (K_act, C, d_out) fp64
    b_c_active: np.ndarray,         # (K_act, C) fp64
    v_base_eff: np.ndarray,         # (V, d_out) fp64
    b_active: np.ndarray,           # (K_act, V) fp64
    l_act: int,
    s1_toks: np.ndarray,
    dv1: np.ndarray,
    s2_toks: np.ndarray,
    dv2: np.ndarray,
    s3_toks: np.ndarray,
    dv3: np.ndarray,
    out_nll: np.ndarray,            # (N,) fp64
) -> None:
    """Fast exact CPU `fp64` per-token factored NLL (computes ONLY target class `c(y_i)` -> `~64x` faster dev eval!)."""
    d = h_f64.shape[1]
    c_num = class_offsets.shape[0] - 1
    cls_lg = np.empty(c_num, dtype=np.float64)
    # Build tiny token->delta-slot scan inside target class (fast: only |c(y_i)| members!)
    for i in range(lo, hi):
        yt = int(y_toks[i])
        ct = int(tok_to_class[yt])
        k_leaf = int(route_paths[l_act - 1, i]) if l_act > 0 else 0

        # 1. Exact class NLL
        mx_c = -1e300
        for c in range(c_num):
            acc = b_c_active[k_leaf, c]
            for j in range(d):
                acc += w_c_active[k_leaf, c, j] * h_f64[i, j]
            cls_lg[c] = acc
            if acc > mx_c:
                mx_c = acc
        se_c = 0.0
        for c in range(c_num):
            se_c += math.exp(cls_lg[c] - mx_c)
        nll_c = (mx_c + math.log(se_c)) - cls_lg[ct]

        # 2. Exact within-class NLL for target class `ct` ONLY
        c0 = int(class_offsets[ct])
        c1 = int(class_offsets[ct + 1])
        m_c = c1 - c0
        if m_c <= 1:
            out_nll[i] = nll_c
            continue

        w_lg = np.empty(m_c, dtype=np.float64)
        mx_w = -1e300
        yt_pos = 0
        for p_off in range(m_c):
            tok = int(class_members[c0 + p_off])
            if tok == yt:
                yt_pos = p_off
            acc = b_active[k_leaf, tok]
            for j in range(d):
                acc += v_base_eff[tok, j] * h_f64[i, j]
            w_lg[p_off] = acc

        # Add sparse ancestor deltas matching class `ct`
        if l_act >= 1:
            k1 = int(route_paths[0, i])
            for s in range(s1_toks.shape[1]):
                tok = int(s1_toks[k1, s])
                if tok < 0:
                    break
                if int(tok_to_class[tok]) == ct:
                    # Binary search inside sorted class_members[c0:c1]
                    lo_b, hi_b = 0, m_c - 1
                    while lo_b <= hi_b:
                        mid = (lo_b + hi_b) >> 1
                        mv = int(class_members[c0 + mid])
                        if mv == tok:
                            acc = 0.0
                            for j in range(d):
                                acc += dv1[k1, s, j] * h_f64[i, j]
                            w_lg[mid] += acc
                            break
                        elif mv < tok:
                            lo_b = mid + 1
                        else:
                            hi_b = mid - 1
        if l_act >= 2:
            k2 = int(route_paths[1, i])
            for s in range(s2_toks.shape[1]):
                tok = int(s2_toks[k2, s])
                if tok < 0:
                    break
                if int(tok_to_class[tok]) == ct:
                    lo_b, hi_b = 0, m_c - 1
                    while lo_b <= hi_b:
                        mid = (lo_b + hi_b) >> 1
                        mv = int(class_members[c0 + mid])
                        if mv == tok:
                            acc = 0.0
                            for j in range(d):
                                acc += dv2[k2, s, j] * h_f64[i, j]
                            w_lg[mid] += acc
                            break
                        elif mv < tok:
                            lo_b = mid + 1
                        else:
                            hi_b = mid - 1
        if l_act >= 3:
            k3 = int(route_paths[2, i])
            for s in range(s3_toks.shape[1]):
                tok = int(s3_toks[k3, s])
                if tok < 0:
                    break
                if int(tok_to_class[tok]) == ct:
                    lo_b, hi_b = 0, m_c - 1
                    while lo_b <= hi_b:
                        mid = (lo_b + hi_b) >> 1
                        mv = int(class_members[c0 + mid])
                        if mv == tok:
                            acc = 0.0
                            for j in range(d):
                                acc += dv3[k3, s, j] * h_f64[i, j]
                            w_lg[mid] += acc
                            break
                        elif mv < tok:
                            lo_b = mid + 1
                        else:
                            hi_b = mid - 1

        for p_off in range(m_c):
            if w_lg[p_off] > mx_w:
                mx_w = w_lg[p_off]
        se_w = 0.0
        for p_off in range(m_c):
            se_w += math.exp(w_lg[p_off] - mx_w)
        nll_w = (mx_w + math.log(se_w)) - w_lg[yt_pos]
        out_nll[i] = nll_c + nll_w


# ---------------------------------------------------------------------------
# 5. Expert Level Container & Convex Factored Softmax Solvers
# ---------------------------------------------------------------------------

@dataclass
class MoCEExpertLevel:
    """Stores one level (`K in {8, 32, 128}`) of hierarchical MoCE experts."""

    level_idx: int                 # 1, 2, or 3
    n_experts: int                 # K_L
    branch_factor: int             # children per parent (e.g. 8, 4, 4)
    support_cap: int               # max |S_k|
    selected_lam_delta: float
    w_c_eff: np.ndarray            # (K_L, C, d_out) fp64
    b_c_eff: np.ndarray            # (K_L, C) fp64
    b_eff: np.ndarray              # (K_L, V) fp64
    support_toks: np.ndarray       # (K_L, M_L) int32 (-1 padded)
    delta_v: np.ndarray            # (K_L, M_L, d_out) fp64 (incremental over parent!)


def _group_tokens_by_class(
    tok_ids: np.ndarray,
    tok_to_class: np.ndarray,
    tok_to_slot: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(N) counting sort grouping token indices by class `c(y_t)` -> `(perm, cls_ptr, y_slot_grp)`."""
    cls_ids = tok_to_class[tok_ids]
    counts = np.bincount(cls_ids, minlength=n_classes).astype(np.int64)
    cls_ptr = np.zeros(n_classes + 1, dtype=np.int64)
    cls_ptr[1:] = np.cumsum(counts)
    perm = np.argsort(cls_ids, kind="mergesort").astype(np.int64)
    y_slot_grp = np.ascontiguousarray(tok_to_slot[tok_ids[perm]], dtype=np.int64)
    return perm, cls_ptr, y_slot_grp


def _build_class_grouped_h_and_y(
    h_src: np.ndarray,
    y_src: np.ndarray,
    tree: FrequencyClassTree,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(h_grp, cls_ptr, y_slot_grp)` grouped by class `c(y)` (preserves `h_src.dtype`)."""
    perm, cls_ptr, y_slot_grp = _group_tokens_by_class(
        y_src, tree.tok_to_class, tree.tok_to_slot, tree.n_classes
    )
    h_grp = np.ascontiguousarray(h_src[perm])
    return h_grp, cls_ptr, y_slot_grp


# ---------------------------------------------------------------------------
# 6. `MoCETreePredictor` (`tier="tier1"`, `exact_batch_stream_cdf=True`)
# ---------------------------------------------------------------------------

class MoCETreePredictor:
    """Hierarchical Mixture of Convex Experts with 2-Level Class-Factored Softmax (`Track 7B`).

    Supports evaluating ANY trained level `active_level in {0 (K=1), 1 (K=8), 2 (K=32), 3 (K=128)}`
    via a lightweight read-only view `as_level_view(level)` sharing the exact same frozen Layer-1
    ACBL v2 backbone, class tree, and router!
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        acbl: ACBLv2ScalePredictor,
        cfg: Optional[MoCETreeConfig] = None,
        name: str = "s7b_moce",
    ) -> None:
        self.acbl: ACBLv2ScalePredictor = acbl
        self.cfg: MoCETreeConfig = cfg if cfg is not None else MoCETreeConfig.full(device=acbl.device)
        self.name: str = name
        self._device: torch.device = torch.device(self.cfg.device)
        self.device: str = str(self._device)
        self.vocab_size: int = int(acbl.vocab_size)
        self.d_out: int = int(acbl.cfg.d_out)
        self.sf_id: np.ndarray = acbl.sf_id
        self.sl_id: np.ndarray = acbl.sl_id
        self.n_sf: int = int(acbl.n_sf)
        self.n_sl: int = int(acbl.n_sl)

        # Frozen artifacts (R2)
        self.tree: Optional[FrequencyClassTree] = None
        self.router: Optional[HierarchicalKMeansRouter] = None

        # Level 0 (K = 1) base parameters (constituent folding preserved!)
        self.W_c0: np.ndarray = np.empty((0, self.d_out), dtype=np.float64)
        self.b_c0: np.ndarray = np.empty(0, dtype=np.float64)
        self.V_tok0: np.ndarray = np.empty((self.vocab_size, self.d_out), dtype=np.float64)
        self.V_first0: np.ndarray = np.empty((self.n_sf, self.d_out), dtype=np.float64)
        self.V_last0: np.ndarray = np.empty((self.n_sl, self.d_out), dtype=np.float64)
        self.b0: np.ndarray = np.empty(self.vocab_size, dtype=np.float64)
        self.V_eff0: np.ndarray = np.empty((self.vocab_size, self.d_out), dtype=np.float64)
        self._V_eff0_T_cpu_f64: Optional[torch.Tensor] = None

        # Hierarchical expert levels 1..L (K = 8, 32, 128)
        self.levels: list[MoCEExpertLevel] = []
        self.active_level: int = 0
        self.selected_level: int = 0
        self.fit_diagnostics: dict[str, Any] = {}
        self.artifact_sha256: str = ""

        # Streaming Layer-1 state (CPU fp64, 0.0 ULP!)
        self._stream_state: Optional[ACBLv2StreamState] = None
        self._stream_hist: Optional[np.ndarray] = None
        self._stream_pos: Optional[np.ndarray] = None

    def _fold_v0(
        self,
        vt: Optional[np.ndarray] = None,
        vf: Optional[np.ndarray] = None,
        vl: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return _fold_piece_factors_2d_f64(
            self.V_tok0 if vt is None else vt,
            self.V_first0 if vf is None else vf,
            self.V_last0 if vl is None else vl,
            self.sf_id,
            self.sl_id,
            self.n_sf > 0,
            self.n_sl > 0,
        )

    def _sync_v0_eff(self) -> None:
        self.V_eff0 = self._fold_v0()
        self._V_eff0_T_cpu_f64 = torch.from_numpy(
            np.ascontiguousarray(self.V_eff0.T, dtype=np.float64)
        )

    def _pack_base_cls(self) -> np.ndarray:
        return np.concatenate([self.W_c0.ravel(), self.b_c0]).astype(np.float64, copy=True)

    def _unpack_base_cls(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.tree is not None
        c_num = self.tree.n_classes
        sz = c_num * self.d_out
        wc = x_flat[:sz].reshape(c_num, self.d_out)
        bc = x_flat[sz : sz + c_num]
        return wc, bc

    def _pack_base_word(self) -> np.ndarray:
        return np.concatenate(
            [self.V_tok0.ravel(), self.V_first0.ravel(), self.V_last0.ravel(), self.b0]
        ).astype(np.float64, copy=True)

    def _unpack_base_word(
        self, x_flat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v = self.vocab_size
        d = self.d_out
        o = 0
        sz = v * d
        vt = x_flat[o : o + sz].reshape(v, d)
        o += sz
        sz = self.n_sf * d
        vf = x_flat[o : o + sz].reshape(self.n_sf, d)
        o += sz
        sz = self.n_sl * d
        vl = x_flat[o : o + sz].reshape(self.n_sl, d)
        o += sz
        b = x_flat[o : o + v]
        return vt, vf, vl, b

    # ---- Exact Base (K=1) Convex Factored Loss & Grad (Joint or Decoupled!) ----

    @torch.no_grad()
    def base_cls_loss_and_grad(
        self,
        x_flat: np.ndarray,
        h_grp: np.ndarray,
        cls_ptr: np.ndarray,
        *,
        lam_cls: Optional[float] = None,
        lam_b: Optional[float] = None,
        force_fp64: bool = False,
        precond_scale: Optional[np.ndarray] = None,
        h_gpu: Optional[torch.Tensor] = None,
    ) -> tuple[float, np.ndarray]:
        """Strictly convex class-level softmax `(loss, grad)` over `C` classes."""
        assert self.tree is not None
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat
        wc_np, bc_np = self._unpack_base_cls(x_eval)
        c_num = self.tree.n_classes
        d = self.d_out
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        lc = float(self.cfg.lam_cls if lam_cls is None else lam_cls)
        lb = float(self.cfg.lam_b if lam_b is None else lam_b)

        wc_T = torch.from_numpy(np.ascontiguousarray(wc_np.T)).to(dev, dtype=tdtype)
        bc_t = torch.from_numpy(np.ascontiguousarray(bc_np)).to(dev, dtype=tdtype)
        g_wc = torch.zeros((c_num, d), dtype=torch.float64, device=dev)
        g_bc = torch.zeros((c_num,), dtype=torch.float64, device=dev)
        tot_nll = torch.zeros((), dtype=torch.float64, device=dev)
        gchunk = int(self.cfg.gpu_chunk_tokens)
        n_tot = int(cls_ptr[-1])

        for c in range(c_num):
            p0, p1 = int(cls_ptr[c]), int(cls_ptr[c + 1])
            if p1 <= p0:
                continue
            for s0 in range(p0, p1, gchunk):
                s1 = min(p1, s0 + gchunk)
                h_c = h_gpu[s0:s1].to(dtype=tdtype) if h_gpu is not None else _h2d_cast(h_grp[s0:s1], dev, tdtype)
                logits = (h_c @ wc_T) + bc_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot_nll -= log_p[:, c].double().sum()
                e_c = log_p.exp_()
                e_c[:, c] -= 1.0
                g_wc += (e_c.t() @ h_c).double()
                g_bc += e_c.sum(dim=0, dtype=torch.float64)
                del h_c, logits, e_c

        inv_n = 1.0 / float(max(n_tot, 1))
        gwc_np = g_wc.cpu().numpy() * inv_n + lc * wc_np
        gbc_np = g_bc.cpu().numpy() * inv_n + lb * bc_np
        loss = (
            float(tot_nll.item()) * inv_n
            + 0.5 * lc * float(np.sum(wc_np * wc_np))
            + 0.5 * lb * float(np.sum(bc_np * bc_np))
        )
        grad_raw = np.concatenate([gwc_np.ravel(), gbc_np]).astype(np.float64)
        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    @torch.no_grad()
    def base_word_loss_and_grad(
        self,
        x_flat: np.ndarray,
        h_grp: np.ndarray,
        cls_ptr: np.ndarray,
        y_slot_grp: np.ndarray,
        *,
        lam_v: Optional[float] = None,
        lam_b: Optional[float] = None,
        force_fp64: bool = False,
        precond_scale: Optional[np.ndarray] = None,
        h_gpu: Optional[torch.Tensor] = None,
    ) -> tuple[float, np.ndarray]:
        """Strictly convex within-class word softmax `(loss, grad)` with constituent folding (`~64x` fewer FLOPs!)."""
        assert self.tree is not None
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat
        vt_np, vf_np, vl_np, b_np = self._unpack_base_word(x_eval)
        v_eff_np = self._fold_v0(vt_np, vf_np, vl_np)

        c_num = self.tree.n_classes
        v = self.vocab_size
        d = self.d_out
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        lv = float(self.cfg.lam_v if lam_v is None else lam_v)
        lb = float(self.cfg.lam_b if lam_b is None else lam_b)

        coff = self.tree.class_offsets
        cmem = self.tree.class_members
        # Single upload in class-contiguous order -> ZERO mid-loop GPU-CPU syncs & ZERO scatter/atomic ops!
        v_ord_t = torch.from_numpy(np.ascontiguousarray(v_eff_np[cmem])).to(dev, dtype=tdtype)
        b_ord_t = torch.from_numpy(np.ascontiguousarray(b_np[cmem])).to(dev, dtype=tdtype)
        g_v_ord = torch.zeros((v, d), dtype=torch.float64, device=dev)
        g_b_ord = torch.zeros((v,), dtype=torch.float64, device=dev)
        tot_nll = torch.zeros((), dtype=torch.float64, device=dev)
        gchunk = int(self.cfg.gpu_chunk_tokens)
        n_tot = int(cls_ptr[-1])

        for c in range(c_num):
            p0, p1 = int(cls_ptr[c]), int(cls_ptr[c + 1])
            c0, c1 = int(coff[c]), int(coff[c + 1])
            m_c = c1 - c0
            if p1 <= p0 or m_c <= 1:
                continue
            v_c_T = v_ord_t[c0:c1].t()
            b_c_t = b_ord_t[c0:c1]

            for s0 in range(p0, p1, gchunk):
                s1 = min(p1, s0 + gchunk)
                mc = s1 - s0
                h_c = h_gpu[s0:s1].to(dtype=tdtype) if h_gpu is not None else _h2d_cast(h_grp[s0:s1], dev, tdtype)
                ys_c = torch.from_numpy(np.ascontiguousarray(y_slot_grp[s0:s1], dtype=np.int64)).to(dev)
                rows_c = torch.arange(mc, device=dev)
                logits = (h_c @ v_c_T) + b_c_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot_nll -= log_p[rows_c, ys_c].double().sum()
                e_c = log_p.exp_()
                e_c[rows_c, ys_c] -= 1.0
                g_v_ord[c0:c1] += (e_c.t() @ h_c).double()
                g_b_ord[c0:c1] += e_c.sum(dim=0, dtype=torch.float64)
                del h_c, ys_c, logits, e_c

        gv_eff = np.empty((v, d), dtype=np.float64)
        gb_eff = np.empty(v, dtype=np.float64)
        gv_eff[cmem] = g_v_ord.cpu().numpy()
        gb_eff[cmem] = g_b_ord.cpu().numpy()
        del v_ord_t, b_ord_t, g_v_ord, g_b_ord

        inv_n = 1.0 / float(max(n_tot, 1))
        gv_eff *= inv_n
        gb_eff *= inv_n
        gv_tok = gv_eff + lv * vt_np
        gv_first = (
            _gather_piece_grad_2d_f64(gv_eff, self.sf_id, self.n_sf) + lv * vf_np
            if self.n_sf > 0
            else np.empty((0, d), dtype=np.float64)
        )
        gv_last = (
            _gather_piece_grad_2d_f64(gv_eff, self.sl_id, self.n_sl) + lv * vl_np
            if self.n_sl > 0
            else np.empty((0, d), dtype=np.float64)
        )
        gb_out = gb_eff + lb * b_np
        reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
        loss = (
            float(tot_nll.item()) * inv_n
            + 0.5 * lv * reg_v
            + 0.5 * lb * float(np.sum(b_np * b_np))
        )
        grad_raw = np.concatenate(
            [gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]
        ).astype(np.float64)
        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    @torch.no_grad()
    def base_fused_loss_and_grad(
        self,
        x_cls_flat: np.ndarray,
        x_word_flat: np.ndarray,
        h_grp: np.ndarray,
        cls_ptr: np.ndarray,
        y_slot_grp: np.ndarray,
        *,
        lam_cls: Optional[float] = None,
        lam_v: Optional[float] = None,
        lam_b: Optional[float] = None,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Single-H2D-pass fused `(total_loss, grad_cls, grad_word)` — used for KB1 timing & FD checks!"""
        assert self.tree is not None
        wc_np, bc_np = self._unpack_base_cls(x_cls_flat)
        vt_np, vf_np, vl_np, b_np = self._unpack_base_word(x_word_flat)
        v_eff_np = self._fold_v0(vt_np, vf_np, vl_np)

        c_num = self.tree.n_classes
        v = self.vocab_size
        d = self.d_out
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        lc = float(self.cfg.lam_cls if lam_cls is None else lam_cls)
        lv = float(self.cfg.lam_v if lam_v is None else lam_v)
        lb = float(self.cfg.lam_b if lam_b is None else lam_b)

        coff = self.tree.class_offsets
        cmem = self.tree.class_members
        wc_T = torch.from_numpy(np.ascontiguousarray(wc_np.T)).to(dev, dtype=tdtype)
        bc_t = torch.from_numpy(np.ascontiguousarray(bc_np)).to(dev, dtype=tdtype)
        v_ord_t = torch.from_numpy(np.ascontiguousarray(v_eff_np[cmem])).to(dev, dtype=tdtype)
        b_ord_t = torch.from_numpy(np.ascontiguousarray(b_np[cmem])).to(dev, dtype=tdtype)
        g_wc = torch.zeros((c_num, d), dtype=torch.float64, device=dev)
        g_bc = torch.zeros((c_num,), dtype=torch.float64, device=dev)
        g_v_ord = torch.zeros((v, d), dtype=torch.float64, device=dev)
        g_b_ord = torch.zeros((v,), dtype=torch.float64, device=dev)
        tot_nll = torch.zeros((), dtype=torch.float64, device=dev)

        gchunk = int(self.cfg.gpu_chunk_tokens)
        n_tot = int(cls_ptr[-1])

        for c in range(c_num):
            p0, p1 = int(cls_ptr[c]), int(cls_ptr[c + 1])
            if p1 <= p0:
                continue
            c0, c1 = int(coff[c]), int(coff[c + 1])
            m_c = c1 - c0
            v_c_T = v_ord_t[c0:c1].t() if m_c > 1 else None
            b_c_t = b_ord_t[c0:c1] if m_c > 1 else None

            for s0 in range(p0, p1, gchunk):
                s1 = min(p1, s0 + gchunk)
                mc = s1 - s0
                h_c = _h2d_cast(h_grp[s0:s1], dev, tdtype)

                # Class softmax on same GPU H_c chunk (zero second H2D!)
                lg_c = (h_c @ wc_T) + bc_t[None, :]
                lp_c = F.log_softmax(lg_c, dim=-1)
                tot_nll -= lp_c[:, c].double().sum()
                ec_c = lp_c.exp_()
                ec_c[:, c] -= 1.0
                g_wc += (ec_c.t() @ h_c).double()
                g_bc += ec_c.sum(dim=0, dtype=torch.float64)
                del lg_c, ec_c

                # Within-class word softmax on same GPU H_c chunk!
                if m_c > 1:
                    assert v_c_T is not None and b_c_t is not None
                    ys_c = torch.from_numpy(np.ascontiguousarray(y_slot_grp[s0:s1], dtype=np.int64)).to(dev)
                    rows_c = torch.arange(mc, device=dev)
                    lg_w = (h_c @ v_c_T) + b_c_t[None, :]
                    lp_w = F.log_softmax(lg_w, dim=-1)
                    tot_nll -= lp_w[rows_c, ys_c].double().sum()
                    ec_w = lp_w.exp_()
                    ec_w[rows_c, ys_c] -= 1.0
                    g_v_ord[c0:c1] += (ec_w.t() @ h_c).double()
                    g_b_ord[c0:c1] += ec_w.sum(dim=0, dtype=torch.float64)
                    del ys_c, lg_w, ec_w
                del h_c

        gv_eff = np.empty((v, d), dtype=np.float64)
        gb_eff = np.empty(v, dtype=np.float64)
        gv_eff[cmem] = g_v_ord.cpu().numpy()
        gb_eff[cmem] = g_b_ord.cpu().numpy()
        inv_n = 1.0 / float(max(n_tot, 1))
        gwc_np = g_wc.cpu().numpy() * inv_n + lc * wc_np
        gbc_np = g_bc.cpu().numpy() * inv_n + lb * bc_np
        del wc_T, bc_t, v_ord_t, b_ord_t, g_wc, g_bc, g_v_ord, g_b_ord

        gv_eff *= inv_n
        gb_eff *= inv_n
        gv_tok = gv_eff + lv * vt_np
        gv_first = (
            _gather_piece_grad_2d_f64(gv_eff, self.sf_id, self.n_sf) + lv * vf_np
            if self.n_sf > 0
            else np.empty((0, d), dtype=np.float64)
        )
        gv_last = (
            _gather_piece_grad_2d_f64(gv_eff, self.sl_id, self.n_sl) + lv * vl_np
            if self.n_sl > 0
            else np.empty((0, d), dtype=np.float64)
        )
        gb_out = gb_eff + lb * b_np
        reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
        loss = (
            float(tot_nll.item()) * inv_n
            + 0.5 * lc * float(np.sum(wc_np * wc_np))
            + 0.5 * lv * reg_v
            + 0.5 * lb * (float(np.sum(bc_np * bc_np)) + float(np.sum(b_np * b_np)))
        )
        grad_cls = np.concatenate([gwc_np.ravel(), gbc_np]).astype(np.float64)
        grad_word = np.concatenate(
            [gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]
        ).astype(np.float64)
        return float(loss), grad_cls, grad_word

    # ---- Exact Single-Expert Strictly Convex Subproblem (Parent-Child Shrinkage!) ----

    @torch.no_grad()
    def expert_cls_loss_and_grad(
        self,
        x_flat: np.ndarray,
        w_c_parent: np.ndarray,      # (C, d) fp64
        b_c_parent: np.ndarray,      # (C,) fp64
        h_k_grp: np.ndarray,         # (N_k, d) fp16/fp32/fp64
        cls_ptr_k: np.ndarray,       # (C+1,) int64
        lam_eff: float,              # lam_delta * (N_total / N_k)
        *,
        force_fp64: bool = False,
        precond_scale: Optional[np.ndarray] = None,
        h_k_gpu: Optional[torch.Tensor] = None,
    ) -> tuple[float, np.ndarray]:
        """Strictly convex class-residual `(delta_W_c, delta_b_c)` loss & grad for one expert `k`."""
        assert self.tree is not None
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat
        c_num = self.tree.n_classes
        d = self.d_out
        sz = c_num * d
        dw_c = x_eval[:sz].reshape(c_num, d)
        db_c = x_eval[sz : sz + c_num]

        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        wc_T = torch.from_numpy(np.ascontiguousarray((w_c_parent + dw_c).T)).to(dev, dtype=tdtype)
        bc_t = torch.from_numpy(np.ascontiguousarray(b_c_parent + db_c)).to(dev, dtype=tdtype)
        g_wc = torch.zeros((c_num, d), dtype=torch.float64, device=dev)
        g_bc = torch.zeros((c_num,), dtype=torch.float64, device=dev)
        tot_nll = torch.zeros((), dtype=torch.float64, device=dev)
        gchunk = int(self.cfg.gpu_chunk_tokens)
        n_k = int(cls_ptr_k[-1])

        for c in range(c_num):
            p0, p1 = int(cls_ptr_k[c]), int(cls_ptr_k[c + 1])
            if p1 <= p0:
                continue
            for s0 in range(p0, p1, gchunk):
                s1 = min(p1, s0 + gchunk)
                h_c = h_k_gpu[s0:s1].to(dtype=tdtype) if h_k_gpu is not None else _h2d_cast(h_k_grp[s0:s1], dev, tdtype)
                logits = (h_c @ wc_T) + bc_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot_nll -= log_p[:, c].double().sum()
                e_c = log_p.exp_()
                e_c[:, c] -= 1.0
                g_wc += (e_c.t() @ h_c).double()
                g_bc += e_c.sum(dim=0, dtype=torch.float64)
                del h_c, logits, e_c

        inv_n = 1.0 / float(max(n_k, 1))
        g_dw = g_wc.cpu().numpy() * inv_n + lam_eff * dw_c
        g_db = g_bc.cpu().numpy() * inv_n + lam_eff * db_c
        loss = float(tot_nll.item()) * inv_n + 0.5 * lam_eff * (
            float(np.sum(dw_c * dw_c)) + float(np.sum(db_c * db_c))
        )
        grad_raw = np.concatenate([g_dw.ravel(), g_db]).astype(np.float64)
        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    @torch.no_grad()
    def expert_word_loss_and_grad(
        self,
        x_flat: np.ndarray,
        v_parent_ord: np.ndarray,         # (V, d) fp64 pre-ordered by tree.class_members!
        b_parent: np.ndarray,             # (V,) fp64
        support_toks: np.ndarray,         # (M_k,) int32 (non-negative supported token IDs)
        sup_ord_idx: np.ndarray,          # (M_k,) int64 positions of support_toks inside class_members
        h_k_grp: np.ndarray,              # (N_k, d)
        cls_ptr_k: np.ndarray,            # (C+1,) int64
        y_slot_k_grp: np.ndarray,         # (N_k,) int64
        lam_eff: float,                   # lam_delta * (N_total / N_k)
        *,
        force_fp64: bool = False,
        precond_scale: Optional[np.ndarray] = None,
        h_k_gpu: Optional[torch.Tensor] = None,
    ) -> tuple[float, np.ndarray]:
        """Strictly convex support-restricted `(delta_V_k, delta_b_k)` loss & grad for one expert `k`."""
        assert self.tree is not None
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat
        m_sup = len(support_toks)
        v = self.vocab_size
        d = self.d_out
        sz_v = m_sup * d
        dv_k = x_eval[:sz_v].reshape(m_sup, d)
        db_k = x_eval[sz_v : sz_v + v]

        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        c_num = self.tree.n_classes
        coff = self.tree.class_offsets
        cmem = self.tree.class_members
        gchunk = int(self.cfg.gpu_chunk_tokens)
        n_k = int(cls_ptr_k[-1])

        # Apply sparse support delta on CPU -> single class-ordered GPU upload (zero index_put_ & zero mid-loop syncs!)
        v_ord_np = v_parent_ord.copy()
        if m_sup > 0:
            v_ord_np[sup_ord_idx] += dv_k
        b_ord_np = (b_parent + db_k)[cmem]
        v_ord_t = torch.from_numpy(np.ascontiguousarray(v_ord_np)).to(dev, dtype=tdtype)
        b_ord_t = torch.from_numpy(np.ascontiguousarray(b_ord_np)).to(dev, dtype=tdtype)
        g_v_ord = torch.zeros((v, d), dtype=torch.float64, device=dev)
        g_b_ord = torch.zeros((v,), dtype=torch.float64, device=dev)
        tot_nll = torch.zeros((), dtype=torch.float64, device=dev)

        for c in range(c_num):
            p0, p1 = int(cls_ptr_k[c]), int(cls_ptr_k[c + 1])
            c0, c1 = int(coff[c]), int(coff[c + 1])
            m_c = c1 - c0
            if p1 <= p0 or m_c <= 1:
                continue
            v_c_T = v_ord_t[c0:c1].t()
            b_c_t = b_ord_t[c0:c1]

            for s0 in range(p0, p1, gchunk):
                s1 = min(p1, s0 + gchunk)
                mc = s1 - s0
                h_c = h_k_gpu[s0:s1].to(dtype=tdtype) if h_k_gpu is not None else _h2d_cast(h_k_grp[s0:s1], dev, tdtype)
                ys_c = torch.from_numpy(np.ascontiguousarray(y_slot_k_grp[s0:s1], dtype=np.int64)).to(dev)
                rows_c = torch.arange(mc, device=dev)
                logits = (h_c @ v_c_T) + b_c_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot_nll -= log_p[rows_c, ys_c].double().sum()
                e_c = log_p.exp_()
                e_c[rows_c, ys_c] -= 1.0
                g_v_ord[c0:c1] += (e_c.t() @ h_c).double()
                g_b_ord[c0:c1] += e_c.sum(dim=0, dtype=torch.float64)
                del h_c, ys_c, logits, e_c

        g_v_ord_np = g_v_ord.cpu().numpy()
        g_dv = g_v_ord_np[sup_ord_idx] if m_sup > 0 else np.empty((0, d), dtype=np.float64)
        g_db = np.empty(v, dtype=np.float64)
        g_db[cmem] = g_b_ord.cpu().numpy()
        del v_ord_t, b_ord_t, g_v_ord, g_b_ord

        inv_n = 1.0 / float(max(n_k, 1))
        g_dv = g_dv * inv_n + lam_eff * dv_k
        g_db = g_db * inv_n + lam_eff * db_k
        loss = float(tot_nll.item()) * inv_n + 0.5 * lam_eff * (
            float(np.sum(dv_k * dv_k)) + float(np.sum(db_k * db_k))
        )
        grad_raw = np.concatenate([g_dv.ravel(), g_db]).astype(np.float64)
        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    def _build_sup_ord_idx(self, support_toks: np.ndarray) -> np.ndarray:
        """Map each support token ID to its exact index inside `tree.class_members`."""
        assert self.tree is not None
        if len(support_toks) == 0:
            return np.empty(0, dtype=np.int64)
        c_ids = self.tree.tok_to_class[support_toks]
        s_ids = self.tree.tok_to_slot[support_toks]
        return np.ascontiguousarray(self.tree.class_offsets[c_ids] + s_ids, dtype=np.int64)

    def _compute_sigma_h_sq(self, h_arr: np.ndarray) -> np.ndarray:
        n = int(h_arr.shape[0])
        sum_sq = np.zeros(self.d_out, dtype=np.float64)
        for s0 in range(0, n, 65_536):
            s1 = min(n, s0 + 65_536)
            blk = torch.from_numpy(np.ascontiguousarray(h_arr[s0:s1])).double().numpy()
            sum_sq += np.sum(blk * blk, axis=0)
        return sum_sq / float(max(n, 1))

    def _reconstruct_parent_v(self, level_idx: int, parent_id: int) -> np.ndarray:
        """Reconstruct `V_eff^(level_idx - 1)[parent_id] (V, d_out) fp64` by walking ancestor chain."""
        v_p = self.V_eff0.copy()
        if level_idx <= 1:
            return v_p
        # Walk up ancestors from level_idx - 1 down to 1
        chain: list[tuple[int, int]] = []
        cur = int(parent_id)
        for l_i in range(level_idx - 1, 0, -1):
            chain.append((l_i, cur))
            cur = cur // int(self.levels[l_i - 1].branch_factor)
        for l_i, eid in reversed(chain):
            lvl = self.levels[l_i - 1]
            stoks = lvl.support_toks[eid]
            valid = stoks >= 0
            if np.any(valid):
                v_p[stoks[valid]] += lvl.delta_v[eid, valid]
        return v_p

    def _build_cls_sup_info(self, support_toks: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        assert self.tree is not None
        c_num = self.tree.n_classes
        per_c_slot: list[list[int]] = [[] for _ in range(c_num)]
        per_c_sup: list[list[int]] = [[] for _ in range(c_num)]
        t2c = self.tree.tok_to_class
        t2s = self.tree.tok_to_slot
        for s_i, tok in enumerate(support_toks):
            t_id = int(tok)
            if t_id >= 0:
                c = int(t2c[t_id])
                per_c_slot[c].append(int(t2s[t_id]))
                per_c_sup[c].append(int(s_i))
        return [
            (np.asarray(per_c_slot[c], dtype=np.int64), np.asarray(per_c_sup[c], dtype=np.int64))
            for c in range(c_num)
        ]

    # ---- Exact CPU `fp64` Dev Evaluation (Used strictly on `dev_all_clean` per R7!) ----

    def _eval_h_target_nll_f64(
        self,
        h_dev_f64: np.ndarray,
        y_dev: np.ndarray,
        dev_routes: np.ndarray,
        level_idx: int,
        *,
        override_level: Optional[MoCEExpertLevel] = None,
    ) -> float:
        """Exact CPU `fp64` mean token NLL on dev set for level `level_idx` (`0..len(levels)`)."""
        assert self.tree is not None
        n = len(y_dev)
        if n == 0:
            return 0.0

        lvls = list(self.levels)
        if override_level is not None:
            if level_idx == len(lvls) + 1:
                lvls.append(override_level)
            else:
                lvls[level_idx - 1] = override_level

        if level_idx == 0:
            w_c_act = self.W_c0[None, :, :]
            b_c_act = self.b_c0[None, :]
            b_act = self.b0[None, :]
            rp = np.empty((0, n), dtype=np.int32)
        else:
            lvl_cur = lvls[level_idx - 1]
            w_c_act = lvl_cur.w_c_eff
            b_c_act = lvl_cur.b_c_eff
            b_act = lvl_cur.b_eff
            rp = np.ascontiguousarray(dev_routes[:level_idx], dtype=np.int32)

        empty_i32 = np.empty((1, 0), dtype=np.int32)
        empty_f64 = np.empty((1, 0, self.d_out), dtype=np.float64)
        s1 = lvls[0].support_toks if level_idx >= 1 else empty_i32
        dv1 = lvls[0].delta_v if level_idx >= 1 else empty_f64
        s2 = lvls[1].support_toks if level_idx >= 2 else empty_i32
        dv2 = lvls[1].delta_v if level_idx >= 2 else empty_f64
        s3 = lvls[2].support_toks if level_idx >= 3 else empty_i32
        dv3 = lvls[2].delta_v if level_idx >= 3 else empty_f64

        out_nll = np.empty(n, dtype=np.float64)
        _run_parallel_chunks(
            _eval_moce_target_nll_rows_range_f64,
            n,
            h_dev_f64,
            y_dev,
            rp,
            self.tree.tok_to_class,
            self.tree.class_offsets,
            self.tree.class_members,
            w_c_act,
            b_c_act,
            self.V_eff0,
            b_act,
            int(level_idx),
            s1, dv1, s2, dv2, s3, dv3,
            out_nll,
        )
        return float(np.mean(out_nll))

    # ---- Full Top-Down Hierarchical Fit (`K = 1 -> 8 -> 32 -> 128`) ----

    def fit(
        self,
        fit_docs: Sequence[np.ndarray],
        dev_all_clean_docs: Sequence[np.ndarray],
        *,
        precomputed_h_fit_f16: Optional[np.ndarray] = None,
        precomputed_y_fit: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Fit `K = 1` factored base + top-down `K in {8, 32, 128}` experts with `dev_all_clean` selection (R7)."""
        configure_determinism(self.cfg.seed)
        t_start = time.perf_counter()
        cfg = self.cfg
        v = self.vocab_size
        d = self.d_out

        # 1. Build deterministic equal-mass frequency class tree (`R2`)
        self.tree = build_frequency_class_tree(fit_docs, v, n_classes=int(cfg.n_classes))
        c_num = self.tree.n_classes
        if verbose:
            print(
                f"[moce_tree] Built FrequencyClassTree C={c_num}, max_|c|={self.tree.max_class_size}, "
                f"E[|c|]={self.tree.expected_class_size:.1f}, sha={self.tree.sha256[:12]}",
                flush=True,
            )

        # 2. Extract frozen Layer-1 `H_fit_f16` (once!) and exact CPU `fp64` `dev_all_clean` states
        if precomputed_h_fit_f16 is not None and precomputed_y_fit is not None:
            h_fit_f16 = precomputed_h_fit_f16
            y_fit = np.ascontiguousarray(precomputed_y_fit, dtype=np.int32)
        else:
            t_h = time.perf_counter()
            h_fit_f16, y_fit = extract_frozen_h_cache_f16(self.acbl, fit_docs)
            if verbose:
                print(
                    f"[moce_tree] Extracted frozen Layer-1 H_fit_f16 {h_fit_f16.shape} "
                    f"({h_fit_f16.nbytes / (1024**3):.2f} GiB) in {time.perf_counter() - t_h:.1f}s "
                    f"(rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
        n_fit = int(len(y_fit))

        # Exact CPU `fp64` dev_all_clean states for R7 hyperparameter & K* selection
        dev_h_list: list[np.ndarray] = []
        dev_y_list: list[np.ndarray] = []
        dev_toks = 0
        for d_arr in dev_all_clean_docs:
            arr = np.ascontiguousarray(d_arr, dtype=np.int32)
            if len(arr) == 0:
                continue
            if dev_toks > 0 and dev_toks + len(arr) > int(cfg.dev_select_max_tokens):
                break
            dev_h_list.append(extract_doc_h_f64_exact(self.acbl, arr))
            dev_y_list.append(arr)
            dev_toks += len(arr)
        h_dev_f64 = np.ascontiguousarray(np.vstack(dev_h_list), dtype=np.float64) if dev_h_list else np.empty((0, d), dtype=np.float64)
        y_dev = np.ascontiguousarray(np.concatenate(dev_y_list), dtype=np.int32) if dev_y_list else np.empty(0, dtype=np.int32)
        del dev_h_list, dev_y_list

        # 3. Fit frozen hierarchical CPU-`fp64` Lloyd's router (`8 -> 32 -> 128`, R2/R4)
        t_r = time.perf_counter()
        self.router = fit_hierarchical_router(
            h_fit_f16,
            branching=cfg.router_branching,
            sample_tokens=int(cfg.router_sample_tokens),
            lloyd_iters=int(cfg.router_lloyd_iters),
            seed=int(cfg.seed) + 77,
        )
        fit_routes = self.router.route_h_f16_chunked(h_fit_f16)
        dev_routes = self.router.route_h_f64(h_dev_f64)
        if verbose:
            print(
                f"[moce_tree] Fit HierarchicalKMeansRouter levels={self.router.level_ks} "
                f"in {time.perf_counter() - t_r:.1f}s (sha={self.router.sha256[:12]}, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        # 4. Fit Level 0 (K = 1) base factored softmax initialized from ACBL v2 `(V_tok, V_first, V_last, b)`!
        t_b0 = time.perf_counter()
        sigma_h_sq = self._compute_sigma_h_sq(h_fit_f16)
        sig_eff = np.maximum(sigma_h_sq, 1e-3)

        h_grp, cls_ptr, y_slot_grp = _build_class_grouped_h_and_y(h_fit_f16, y_fit, self.tree)
        cls_cnt = np.diff(cls_ptr).astype(np.float64)
        p_c = np.maximum(cls_cnt, 1.0) / float(max(n_fit, 1))
        self.W_c0 = np.zeros((c_num, d), dtype=np.float64)
        self.b_c0 = np.log((cls_cnt + 1.0) / (float(n_fit) + float(c_num))).astype(np.float64)

        # Warm-start word weights from frozen ACBL v2 readout!
        self.V_tok0 = self.acbl.V_tok.copy()
        self.V_first0 = self.acbl.V_first.copy()
        self.V_last0 = self.acbl.V_last.copy()
        self.b0 = self.acbl.b.copy()

        # Stage h_grp on GPU once if CUDA and compact (<= 4 GiB) to avoid redundant H2D across L-BFGS iters
        h_base_gpu: Optional[torch.Tensor] = None
        if self._device.type == "cuda" and h_grp.nbytes <= 4 * (1024 ** 3):
            try:
                h_base_gpu = torch.from_numpy(h_grp).to(self._device)
            except RuntimeError:
                h_base_gpu = None

        # 4a. Solve base class softmax (strictly convex, Jacobi-preconditioned)
        s_wc = 1.0 / np.sqrt(p_c[:, None] * sig_eff[None, :] + float(cfg.lam_cls))
        s_bc = 1.0 / np.sqrt(p_c + float(cfg.lam_b))
        sc_cls = np.concatenate([s_wc.ravel(), s_bc]).astype(np.float64)
        x0_cls = self._pack_base_cls() / sc_cls
        res_cls = scipy.optimize.minimize(
            lambda x: self.base_cls_loss_and_grad(x, h_grp, cls_ptr, precond_scale=sc_cls, h_gpu=h_base_gpu),
            x0_cls,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(cfg.base_cls_maxiter), "maxcor": int(cfg.lbfgs_maxcor), "ftol": cfg.lbfgs_ftol, "gtol": cfg.lbfgs_gtol},
        )
        wc_opt, bc_opt = self._unpack_base_cls(res_cls.x * sc_cls)
        self.W_c0 = np.ascontiguousarray(wc_opt, dtype=np.float64).copy()
        self.b_c0 = np.ascontiguousarray(bc_opt, dtype=np.float64).copy()

        # 4b. Solve base within-class word softmax (strictly convex, Jacobi-preconditioned)
        tok_cnt = np.bincount(y_fit, minlength=v).astype(np.float64)
        p_v = np.maximum(tok_cnt, 1.0) / float(max(n_fit, 1))
        f_sf = (
            np.maximum(_gather_piece_grad_1d_f64(p_v, self.sf_id, self.n_sf), 1.0 / float(max(n_fit, 1)))
            if self.n_sf > 0
            else np.empty(0, dtype=np.float64)
        )
        f_sl = (
            np.maximum(_gather_piece_grad_1d_f64(p_v, self.sl_id, self.n_sl), 1.0 / float(max(n_fit, 1)))
            if self.n_sl > 0
            else np.empty(0, dtype=np.float64)
        )
        s_vt = 1.0 / np.sqrt(p_v[:, None] * sig_eff[None, :] + float(cfg.lam_v))
        s_vf = 1.0 / np.sqrt(f_sf[:, None] * sig_eff[None, :] + float(cfg.lam_v)) if self.n_sf > 0 else np.empty((0, d), dtype=np.float64)
        s_vl = 1.0 / np.sqrt(f_sl[:, None] * sig_eff[None, :] + float(cfg.lam_v)) if self.n_sl > 0 else np.empty((0, d), dtype=np.float64)
        s_bw = 1.0 / np.sqrt(p_v + float(cfg.lam_b))
        sc_w = np.concatenate([s_vt.ravel(), s_vf.ravel(), s_vl.ravel(), s_bw]).astype(np.float64)
        x0_w = self._pack_base_word() / sc_w
        res_w = scipy.optimize.minimize(
            lambda x: self.base_word_loss_and_grad(x, h_grp, cls_ptr, y_slot_grp, precond_scale=sc_w, h_gpu=h_base_gpu),
            x0_w,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(cfg.base_word_maxiter), "maxcor": int(cfg.lbfgs_maxcor), "ftol": cfg.lbfgs_ftol, "gtol": cfg.lbfgs_gtol},
        )
        vt_opt, vf_opt, vl_opt, bw_opt = self._unpack_base_word(res_w.x * sc_w)
        self.V_tok0 = np.ascontiguousarray(vt_opt, dtype=np.float64).copy()
        self.V_first0 = np.ascontiguousarray(vf_opt, dtype=np.float64).copy()
        self.V_last0 = np.ascontiguousarray(vl_opt, dtype=np.float64).copy()
        self.b0 = np.ascontiguousarray(bw_opt, dtype=np.float64).copy()
        self._sync_v0_eff()
        del h_base_gpu, h_grp, cls_ptr, y_slot_grp
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        k1_dev_nll = self._eval_h_target_nll_f64(h_dev_f64, y_dev, dev_routes, level_idx=0)
        base_train_j = float(res_cls.fun) + float(res_w.fun)
        base_secs = time.perf_counter() - t_b0
        if verbose:
            print(
                f"[moce_tree] Level 0 (K=1) complete: train_J={base_train_j:.5f} "
                f"(cls_nit={res_cls.nit}, word_nit={res_w.nit}), dev_all_clean_nll={k1_dev_nll:.5f} "
                f"({base_secs:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        # 5. Top-down hierarchical expert levels (`K = 8 -> 32 -> 128`) with 4-point `lam_delta` selection on `dev_all_clean`!
        self.levels = []
        level_logs: list[dict[str, Any]] = []
        lams_desc = sorted([float(x) for x in cfg.lam_delta_grid], reverse=True)

        for l_idx, (k_num, b_fac, sup_cap) in enumerate(
            zip(self.router.level_ks, cfg.router_branching, cfg.support_caps), start=1
        ):
            t_lvl = time.perf_counter()
            routes_l = fit_routes[l_idx - 1]
            # Group fit token indices by expert k once for this level
            ord_k = np.argsort(routes_l, kind="mergesort").astype(np.int64)
            cnt_k = np.bincount(routes_l, minlength=k_num).astype(np.int64)
            ptr_k = np.zeros(k_num + 1, dtype=np.int64)
            ptr_k[1:] = np.cumsum(cnt_k)

            # Determine deterministic top-M_L support S_k per expert k (count desc, token ID asc)
            m_cap = min(int(sup_cap), v)
            sup_toks_all = np.full((k_num, m_cap), -1, dtype=np.int32)
            sup_lens = np.zeros(k_num, dtype=np.int32)
            for k in range(k_num):
                idx_k = ord_k[int(ptr_k[k]) : int(ptr_k[k + 1])]
                if len(idx_k) == 0:
                    continue
                yc_k = np.bincount(y_fit[idx_k], minlength=v)[:v]
                nz = np.flatnonzero(yc_k > 0)
                if len(nz) == 0:
                    continue
                order_nz = nz[np.lexsort((nz, -yc_k[nz]))]
                take = min(m_cap, len(order_nz))
                sup_toks_all[k, :take] = order_nz[:take].astype(np.int32)
                sup_lens[k] = np.int32(take)

            # Parent effective params
            if l_idx == 1:
                parent_wc = self.W_c0[None, :, :]
                parent_bc = self.b_c0[None, :]
                parent_b = self.b0[None, :]
            else:
                prev_lvl = self.levels[l_idx - 2]
                parent_wc = prev_lvl.w_c_eff
                parent_bc = prev_lvl.b_c_eff
                parent_b = prev_lvl.b_eff

            # Pre-allocate the 4 candidate level grids so each expert's h_k_grp is built & GPU-staged ONCE!
            n_lams = len(lams_desc)
            wc_cands = [np.empty((k_num, c_num, d), dtype=np.float64) for _ in range(n_lams)]
            bc_cands = [np.empty((k_num, c_num), dtype=np.float64) for _ in range(n_lams)]
            b_cands = [np.empty((k_num, v), dtype=np.float64) for _ in range(n_lams)]
            dv_cands = [np.zeros((k_num, m_cap, d), dtype=np.float64) for _ in range(n_lams)]
            train_j_grid = [0.0] * n_lams
            cls_nit_grid = [0] * n_lams
            word_nit_grid = [0] * n_lams

            n_parents = 1 if l_idx == 1 else int(self.levels[l_idx - 2].n_experts)
            cmem = self.tree.class_members

            for p_id in range(n_parents):
                v_par = self._reconstruct_parent_v(l_idx, p_id)
                v_par_ord = np.ascontiguousarray(v_par[cmem], dtype=np.float64)
                del v_par
                wc_par = parent_wc[p_id]
                bc_par = parent_bc[p_id]
                b_par = parent_b[p_id]

                k_start = 0 if l_idx == 1 else p_id * int(b_fac)
                k_end = k_num if l_idx == 1 else (p_id + 1) * int(b_fac)
                for k in range(k_start, k_end):
                    p0_k, p1_k = int(ptr_k[k]), int(ptr_k[k + 1])
                    n_k = p1_k - p0_k
                    if n_k == 0:
                        for li_g in range(n_lams):
                            wc_cands[li_g][k] = wc_par
                            bc_cands[li_g][k] = bc_par
                            b_cands[li_g][k] = b_par
                        continue

                    idx_k = ord_k[p0_k:p1_k]
                    h_k = np.ascontiguousarray(h_fit_f16[idx_k])
                    y_k = np.ascontiguousarray(y_fit[idx_k], dtype=np.int32)
                    h_k_grp, cls_ptr_k, y_slot_k_grp = _build_class_grouped_h_and_y(h_k, y_k, self.tree)
                    del h_k

                    # Stage expert's H on GPU ONCE across all 4 descending lam_delta solves!
                    h_k_gpu: Optional[torch.Tensor] = None
                    if self._device.type == "cuda" and h_k_grp.nbytes <= 2 * (1024 ** 3):
                        try:
                            h_k_gpu = torch.from_numpy(h_k_grp).to(self._device)
                        except RuntimeError:
                            h_k_gpu = None

                    sig_k = np.maximum(self._compute_sigma_h_sq(h_k_grp), 1e-3)
                    cls_cnt_k = np.diff(cls_ptr_k).astype(np.float64)
                    p_ck = np.maximum(cls_cnt_k, 1.0) / float(n_k)
                    m_k = int(sup_lens[k])
                    stoks_k = sup_toks_all[k, :m_k]
                    sup_ord_idx = self._build_sup_ord_idx(stoks_k)
                    tok_cnt_k = np.bincount(y_k, minlength=v).astype(np.float64)
                    p_vk = np.maximum(tok_cnt_k, 1.0) / float(n_k)
                    del y_k

                    warm_c: Optional[np.ndarray] = None
                    warm_w: Optional[np.ndarray] = None

                    for li_g, lam_d in enumerate(lams_desc):
                        # Exact joint-objective Bayesian shrinkage factor: lam_eff = lam_delta * (N_fit / N_k)
                        lam_eff = float(lam_d) * (float(n_fit) / float(n_k))

                        # (a) Class residual solve
                        sc_c = np.concatenate(
                            [
                                (1.0 / np.sqrt(p_ck[:, None] * sig_k[None, :] + lam_eff)).ravel(),
                                1.0 / np.sqrt(p_ck + lam_eff),
                            ]
                        ).astype(np.float64)
                        x0_c = np.zeros(c_num * d + c_num, dtype=np.float64) if warm_c is None else (warm_c / sc_c)
                        rc = scipy.optimize.minimize(
                            lambda x: self.expert_cls_loss_and_grad(
                                x, wc_par, bc_par, h_k_grp, cls_ptr_k, lam_eff, precond_scale=sc_c, h_k_gpu=h_k_gpu
                            ),
                            x0_c,
                            method="L-BFGS-B",
                            jac=True,
                            options={
                                "maxiter": int(cfg.expert_cls_maxiter),
                                "maxcor": int(cfg.lbfgs_maxcor),
                                "ftol": cfg.lbfgs_ftol,
                                "gtol": cfg.lbfgs_gtol,
                            },
                        )
                        x_c_opt = rc.x * sc_c
                        warm_c = x_c_opt.copy()
                        wc_cands[li_g][k] = wc_par + x_c_opt[: c_num * d].reshape(c_num, d)
                        bc_cands[li_g][k] = bc_par + x_c_opt[c_num * d :]
                        cls_nit_grid[li_g] += int(rc.nit)

                        # (b) Support-restricted word residual solve
                        sc_w_parts = [
                            (1.0 / np.sqrt(p_vk[stoks_k, None] * sig_k[None, :] + lam_eff)).ravel()
                            if m_k > 0
                            else np.empty(0, dtype=np.float64),
                            1.0 / np.sqrt(p_vk + lam_eff),
                        ]
                        sc_wk = np.concatenate(sc_w_parts).astype(np.float64)
                        x0_wk = np.zeros(m_k * d + v, dtype=np.float64) if warm_w is None else (warm_w / sc_wk)
                        rw = scipy.optimize.minimize(
                            lambda x: self.expert_word_loss_and_grad(
                                x, v_par_ord, b_par, stoks_k, sup_ord_idx, h_k_grp, cls_ptr_k, y_slot_k_grp,
                                lam_eff, precond_scale=sc_wk, h_k_gpu=h_k_gpu,
                            ),
                            x0_wk,
                            method="L-BFGS-B",
                            jac=True,
                            options={
                                "maxiter": int(cfg.expert_word_maxiter),
                                "maxcor": int(cfg.lbfgs_maxcor),
                                "ftol": cfg.lbfgs_ftol,
                                "gtol": cfg.lbfgs_gtol,
                            },
                        )
                        x_w_opt = rw.x * sc_wk
                        warm_w = x_w_opt.copy()
                        if m_k > 0:
                            dv_cands[li_g][k, :m_k] = x_w_opt[: m_k * d].reshape(m_k, d)
                        b_cands[li_g][k] = b_par + x_w_opt[m_k * d :]
                        word_nit_grid[li_g] += int(rw.nit)
                        train_j_grid[li_g] += (float(n_k) / float(n_fit)) * (float(rc.fun) + float(rw.fun))

                    del h_k_gpu, h_k_grp, cls_ptr_k, y_slot_k_grp
                del v_par_ord

            # Evaluate all 4 candidate lam_delta points strictly on dev_all_clean (R7!)
            best_lvl_obj: Optional[MoCEExpertLevel] = None
            best_lvl_dev = float("inf")
            grid_logs: list[dict[str, Any]] = []
            for li_g, lam_d in enumerate(lams_desc):
                cand_lvl = MoCEExpertLevel(
                    level_idx=l_idx,
                    n_experts=int(k_num),
                    branch_factor=int(b_fac),
                    support_cap=int(m_cap),
                    selected_lam_delta=float(lam_d),
                    w_c_eff=wc_cands[li_g],
                    b_c_eff=bc_cands[li_g],
                    b_eff=b_cands[li_g],
                    support_toks=sup_toks_all.copy(),
                    delta_v=dv_cands[li_g],
                )
                dev_nll_cand = self._eval_h_target_nll_f64(
                    h_dev_f64, y_dev, dev_routes, level_idx=l_idx, override_level=cand_lvl
                )
                grid_logs.append(
                    {
                        "lam_delta": float(lam_d),
                        "train_j": float(train_j_grid[li_g]),
                        "dev_all_clean_nll": float(dev_nll_cand),
                        "mean_cls_nit": round(cls_nit_grid[li_g] / float(max(k_num, 1)), 2),
                        "mean_word_nit": round(word_nit_grid[li_g] / float(max(k_num, 1)), 2),
                    }
                )
                if verbose:
                    print(
                        f"[moce_tree] Level {l_idx} (K={k_num}) lam_delta={lam_d:.1e}: "
                        f"train_J={train_j_grid[li_g]:.5f}, dev_all_clean_nll={dev_nll_cand:.5f}",
                        flush=True,
                    )
                if dev_nll_cand < best_lvl_dev:
                    best_lvl_dev = dev_nll_cand
                    best_lvl_obj = cand_lvl

            assert best_lvl_obj is not None
            self.levels.append(best_lvl_obj)
            level_logs.append(
                {
                    "level": l_idx,
                    "K": int(k_num),
                    "support_cap": int(m_cap),
                    "selected_lam_delta": float(best_lvl_obj.selected_lam_delta),
                    "best_dev_all_clean_nll": float(best_lvl_dev),
                    "min_expert_tokens": int(cnt_k.min()),
                    "median_expert_tokens": int(np.median(cnt_k)),
                    "max_expert_tokens": int(cnt_k.max()),
                    "dv_frob_norm": float(np.linalg.norm(best_lvl_obj.delta_v)),
                    "grid": grid_logs,
                    "secs": round(time.perf_counter() - t_lvl, 2),
                }
            )
            del wc_cands, bc_cands, b_cands, dv_cands, ord_k, cnt_k, ptr_k
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        # Select K* strictly among K in {8, 32, 128} (`levels 1..L`) by `dev_all_clean` NLL (Rule R7!)
        best_expert_rec = min(level_logs, key=lambda r: float(r["best_dev_all_clean_nll"]))
        self.selected_level = int(best_expert_rec["level"])
        self.active_level = self.selected_level

        # Compute deterministic artifact provenance hash over all frozen state
        hash_arrs = [
            self.tree.tok_to_class,
            self.tree.class_offsets,
            self.tree.class_members,
            *self.router.level_centroids,
            self.W_c0,
            self.b_c0,
            self.V_eff0,
            self.b0,
        ]
        for lvl in self.levels:
            hash_arrs.extend([lvl.w_c_eff, lvl.b_c_eff, lvl.b_eff, lvl.support_toks, lvl.delta_v])
        self.artifact_sha256 = _arrays_sha256(hash_arrs)

        self.fit_diagnostics = {
            "n_fit_tokens": int(n_fit),
            "dev_select_tokens": int(len(y_dev)),
            "n_classes": int(c_num),
            "max_class_size": int(self.tree.max_class_size),
            "expected_class_size": round(float(self.tree.expected_class_size), 2),
            "tree_sha256": self.tree.sha256,
            "router_sha256": self.router.sha256,
            "artifact_sha256": self.artifact_sha256,
            "k1_train_j": float(base_train_j),
            "k1_dev_all_clean_nll": float(k1_dev_nll),
            "k1_cls_nit": int(res_cls.nit),
            "k1_word_nit": int(res_w.nit),
            "k1_fit_secs": round(base_secs, 2),
            "levels": level_logs,
            "selected_level": int(self.selected_level),
            "selected_K": int(best_expert_rec["K"]),
            "selected_dev_all_clean_nll": float(best_expert_rec["best_dev_all_clean_nll"]),
            "total_fit_secs": round(time.perf_counter() - t_start, 2),
        }
        del h_dev_f64, y_dev, fit_routes, dev_routes
        if precomputed_h_fit_f16 is None:
            del h_fit_f16, y_fit
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return self.fit_diagnostics

    # ---- Frozen Artifact Persistence (Rule R2) ----

    def save_artifact(self, path: str | Path) -> str:
        """Atomically save complete frozen MoCE-Tree state (tree, router, K=1..128) and return file SHA-256."""
        assert self.tree is not None and self.router is not None
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")

        payload: dict[str, np.ndarray] = {}
        payload.update(self.tree.to_npz_dict("tree_"))
        payload.update(self.router.to_npz_dict("router_"))
        payload["base_W_c0"] = np.ascontiguousarray(self.W_c0, dtype=np.float64)
        payload["base_b_c0"] = np.ascontiguousarray(self.b_c0, dtype=np.float64)
        payload["base_V_tok0"] = np.ascontiguousarray(self.V_tok0, dtype=np.float64)
        payload["base_V_first0"] = np.ascontiguousarray(self.V_first0, dtype=np.float64)
        payload["base_V_last0"] = np.ascontiguousarray(self.V_last0, dtype=np.float64)
        payload["base_b0"] = np.ascontiguousarray(self.b0, dtype=np.float64)

        lvl_meta: list[dict[str, Any]] = []
        for lvl in self.levels:
            p = f"lvl{lvl.level_idx}_"
            payload[f"{p}w_c_eff"] = np.ascontiguousarray(lvl.w_c_eff, dtype=np.float64)
            payload[f"{p}b_c_eff"] = np.ascontiguousarray(lvl.b_c_eff, dtype=np.float64)
            payload[f"{p}b_eff"] = np.ascontiguousarray(lvl.b_eff, dtype=np.float64)
            payload[f"{p}support_toks"] = np.ascontiguousarray(lvl.support_toks, dtype=np.int32)
            payload[f"{p}delta_v"] = np.ascontiguousarray(lvl.delta_v, dtype=np.float64)
            lvl_meta.append(
                {
                    "level_idx": int(lvl.level_idx),
                    "n_experts": int(lvl.n_experts),
                    "branch_factor": int(lvl.branch_factor),
                    "support_cap": int(lvl.support_cap),
                    "selected_lam_delta": float(lvl.selected_lam_delta),
                }
            )

        meta = {
            "vocab_size": int(self.vocab_size),
            "d_out": int(self.d_out),
            "n_sf": int(self.n_sf),
            "n_sl": int(self.n_sl),
            "selected_level": int(self.selected_level),
            "active_level": int(self.active_level),
            "levels": lvl_meta,
            "artifact_sha256": self.artifact_sha256,
            "fit_diagnostics": self.fit_diagnostics,
        }
        payload["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        with open(tmp_p, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp_p, out_p)
        return file_sha256(out_p)

    def load_artifact(self, path: str | Path) -> bool:
        """Load frozen MoCE-Tree artifact from `.npz` without rebuilding anything (`R2`)."""
        in_p = Path(path)
        if not in_p.is_file():
            return False
        with np.load(in_p, allow_pickle=False) as zf:
            if "meta_json" not in zf:
                return False
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
            if (
                int(meta.get("vocab_size", -1)) != self.vocab_size
                or int(meta.get("d_out", -1)) != self.d_out
                or int(meta.get("n_sf", -1)) != self.n_sf
                or int(meta.get("n_sl", -1)) != self.n_sl
            ):
                return False
            self.tree = FrequencyClassTree.from_npz(zf, "tree_")
            self.router = HierarchicalKMeansRouter.from_npz(zf, "router_")
            self.W_c0 = np.ascontiguousarray(zf["base_W_c0"], dtype=np.float64)
            self.b_c0 = np.ascontiguousarray(zf["base_b_c0"], dtype=np.float64)
            self.V_tok0 = np.ascontiguousarray(zf["base_V_tok0"], dtype=np.float64)
            self.V_first0 = np.ascontiguousarray(zf["base_V_first0"], dtype=np.float64)
            self.V_last0 = np.ascontiguousarray(zf["base_V_last0"], dtype=np.float64)
            self.b0 = np.ascontiguousarray(zf["base_b0"], dtype=np.float64)
            self._sync_v0_eff()

            self.levels = []
            for lm in meta.get("levels", []):
                li = int(lm["level_idx"])
                p = f"lvl{li}_"
                self.levels.append(
                    MoCEExpertLevel(
                        level_idx=li,
                        n_experts=int(lm["n_experts"]),
                        branch_factor=int(lm["branch_factor"]),
                        support_cap=int(lm["support_cap"]),
                        selected_lam_delta=float(lm["selected_lam_delta"]),
                        w_c_eff=np.ascontiguousarray(zf[f"{p}w_c_eff"], dtype=np.float64),
                        b_c_eff=np.ascontiguousarray(zf[f"{p}b_c_eff"], dtype=np.float64),
                        b_eff=np.ascontiguousarray(zf[f"{p}b_eff"], dtype=np.float64),
                        support_toks=np.ascontiguousarray(zf[f"{p}support_toks"], dtype=np.int32),
                        delta_v=np.ascontiguousarray(zf[f"{p}delta_v"], dtype=np.float64),
                    )
                )
            self.selected_level = int(meta.get("selected_level", 0))
            self.active_level = int(meta.get("active_level", self.selected_level))
            self.artifact_sha256 = str(meta.get("artifact_sha256", ""))
            self.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
        return True

    def as_level_view(self, level_idx: int, *, name: Optional[str] = None) -> "MoCETreePredictor":
        """Return a zero-copy read-only view evaluating level `level_idx` (`0 = K=1`, `1..3 = K=8,32,128`)."""
        li = int(level_idx)
        if li < 0 or li > len(self.levels):
            raise ValueError(f"level_idx={li} out of range [0, {len(self.levels)}]")
        k_val = 1 if li == 0 else int(self.levels[li - 1].n_experts)
        view = MoCETreePredictor(
            acbl=self.acbl,
            cfg=self.cfg,
            name=name if name is not None else f"{self.name}_k{k_val}",
        )
        view.tree = self.tree
        view.router = self.router
        view.W_c0 = self.W_c0
        view.b_c0 = self.b_c0
        view.V_tok0 = self.V_tok0
        view.V_first0 = self.V_first0
        view.V_last0 = self.V_last0
        view.b0 = self.b0
        view.V_eff0 = self.V_eff0
        view._V_eff0_T_cpu_f64 = self._V_eff0_T_cpu_f64
        view.levels = self.levels
        view.selected_level = self.selected_level
        view.active_level = li
        view.artifact_sha256 = self.artifact_sha256
        view.fit_diagnostics = self.fit_diagnostics
        return view

    # ---- ONE Shared Row-Independent CPU `fp64` Eval Path (`0.0` ULP batch == stream, R1!) ----

    def eval_moce_probs_from_h_f64(self, h_f64: np.ndarray) -> np.ndarray:
        """Single row-independent CPU `fp64` probability readout called by BOTH batch & stream eval (R1!)."""
        assert self.tree is not None and self.router is not None
        h = np.ascontiguousarray(h_f64, dtype=np.float64)
        n = h.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        if self._V_eff0_T_cpu_f64 is None:
            self._V_eff0_T_cpu_f64 = torch.from_numpy(
                np.ascontiguousarray(self.V_eff0.T, dtype=np.float64)
            )

        li = int(self.active_level)
        if li == 0:
            w_c_act = self.W_c0[None, :, :]
            b_c_act = self.b_c0[None, :]
            b_act = self.b0[None, :]
            rp = np.empty((0, n), dtype=np.int32)
        else:
            lvl_cur = self.levels[li - 1]
            w_c_act = lvl_cur.w_c_eff
            b_c_act = lvl_cur.b_c_eff
            b_act = lvl_cur.b_eff
            rp = self.router.route_h_f64(h, up_to_level=li)

        empty_i32 = np.empty((1, 0), dtype=np.int32)
        empty_f64 = np.empty((1, 0, self.d_out), dtype=np.float64)
        s1 = self.levels[0].support_toks if li >= 1 else empty_i32
        dv1 = self.levels[0].delta_v if li >= 1 else empty_f64
        s2 = self.levels[1].support_toks if li >= 2 else empty_i32
        dv2 = self.levels[1].delta_v if li >= 2 else empty_f64
        s3 = self.levels[2].support_toks if li >= 3 else empty_i32
        dv3 = self.levels[2].delta_v if li >= 3 else empty_f64

        out_p32 = np.empty((n, self.vocab_size), dtype=np.float32)
        # Process in bounded row blocks (`blk = 960 = 20 * 48`) so temp `(blk, V) fp64` stays <= ~120 MB
        # AND `det_mm(..., chunk_rows=48)` uses exact AVX2/AVX-512 microkernel-aligned CPU fp64 DGEMM!
        blk = 960
        for s0 in range(0, n, blk):
            s1_idx = min(n, s0 + blk)
            h_blk = h[s0:s1_idx]
            base_lg_blk = det_mm(
                torch.from_numpy(h_blk), self._V_eff0_T_cpu_f64, chunk_rows=48
            ).numpy()
            rp_blk = np.ascontiguousarray(rp[:, s0:s1_idx], dtype=np.int32) if li > 0 else np.empty((0, s1_idx - s0), dtype=np.int32)
            out_blk = out_p32[s0:s1_idx]
            _run_parallel_chunks(
                _eval_moce_probs_rows_range_f64,
                s1_idx - s0,
                h_blk,
                base_lg_blk,
                rp_blk,
                self.tree.tok_to_class,
                self.tree.class_offsets,
                self.tree.class_members,
                w_c_act,
                b_c_act,
                b_act,
                li,
                s1, dv1, s2, dv2, s3, dv3,
                out_blk,
            )
        return out_p32

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Exact CPU `fp64` batch document probabilities (`0.0` ULP identical to streaming)."""
        h_f64 = extract_doc_h_f64_exact(self.acbl, doc_tokens)
        return self.eval_moce_probs_from_h_f64(h_f64)

    def reset_batch(self, batch_size: int) -> None:
        assert self.acbl._fitted and self.acbl.tables is not None
        b = int(batch_size)
        self._stream_state = ACBLv2StreamState(
            self.acbl.tables,
            self.acbl.U_eff,
            self.acbl.U_attn,
            w1=int(self.acbl.cfg.w1),
            w2=int(self.acbl.cfg.w2),
            d_k=int(self.acbl.cfg.d_k),
            top_k=int(self.acbl.cfg.top_k),
            rep_window=int(self.acbl.cfg.rep_window),
        )
        self._stream_state.reset_batch(b)
        self._stream_hist = np.full((b, self.acbl.cfg.max_lag), self.acbl.bos_id, dtype=np.int32)
        self._stream_pos = np.zeros(b, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        assert self._stream_state is not None and self._stream_hist is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        feats = self._stream_state.step_features_f64(idx)
        lag_ids = np.ascontiguousarray(self._stream_hist[idx].T, dtype=np.int32)
        h_f64 = np.empty((b_act, self.d_out), dtype=np.float64)
        _run_parallel_chunks(
            _build_h_eval_rows_range,
            b_act,
            lag_ids,
            feats["s_f64"],
            feats["s_lag_f64"],
            feats["z_f64"],
            feats["a_f64"],
            self.acbl.U_eff,
            self.acbl.Q_eff,
            self.acbl.C,
            self.acbl.M,
            self.acbl.W_z,
            self.acbl.B,
            self.acbl.N,
            self.acbl.G_z,
            self.acbl.A,
            h_f64,
        )
        return self.eval_moce_probs_from_h_f64(h_f64)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self._stream_state is not None and self._stream_hist is not None and self._stream_pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        self._stream_state.step_observe_batch(idx.astype(np.int32), toks)
        max_lag = int(self.acbl.cfg.max_lag)
        if max_lag > 1:
            self._stream_hist[idx, 1:] = self._stream_hist[idx, :-1]
        self._stream_hist[idx, 0] = toks
        self._stream_pos[idx] += 1


# ---------------------------------------------------------------------------
# 7. Apples-to-Apples KB1 Speed Benchmark (Factored vs Full-Softmax Block V)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_kb1_speed(
    acbl: ACBLv2ScalePredictor,
    moce: MoCETreePredictor,
    h_fit_f16: np.ndarray,
    y_fit: np.ndarray,
    *,
    max_tokens: int = 1_048_576,
    n_warmup: int = 1,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Apples-to-apples KB1 timing (`s/Mtok`): full-softmax ACBL Block V vs 2-level factored MoCE `K=1`.

    Both run on the EXACT SAME device, `TF32=False`, `det=True`, and identical CPU `H_f16` host array!
    """
    assert moce.tree is not None
    n = min(int(len(y_fit)), int(max_tokens))
    h_sub = np.ascontiguousarray(h_fit_f16[:n])
    y_sub = np.ascontiguousarray(y_fit[:n], dtype=np.int32)
    h_grp, cls_ptr, y_slot_grp = _build_class_grouped_h_and_y(h_sub, y_sub, moce.tree)

    # Minimal dummy FlatCorpusV2 container for ACBL Block V cached-H path
    doc_starts = np.array([0, n], dtype=np.int64)
    dummy_corpus = FlatCorpusV2(
        tok_ids=y_sub,
        doc_starts=doc_starts,
        sent_reset=np.zeros(n, dtype=np.uint8),
        subj_pos=np.full((n, 4), -1, dtype=np.int32),
        subj_cnt=np.zeros(n, dtype=np.int8),
        z_f16=np.zeros((1, acbl.cfg.z_dim), dtype=np.float16),
    )
    batches = [(0, n, doc_starts)]
    x_v_full = acbl._pack_v()
    x_cls_m = moce._pack_base_cls()
    x_word_m = moce._pack_base_word()

    dev = acbl._device

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    # Warmup both paths
    for _ in range(max(1, int(n_warmup))):
        acbl.scale_block_loss_and_grad("V", x_v_full, dummy_corpus, batches, h_cache_f16=h_sub)
        moce.base_fused_loss_and_grad(x_cls_m, x_word_m, h_grp, cls_ptr, y_slot_grp)
        _sync()

    # Timed repeats: full-softmax ACBL v2 Block V
    t_full_runs: list[float] = []
    for _ in range(max(1, int(n_repeats))):
        _sync()
        t0 = time.perf_counter()
        acbl.scale_block_loss_and_grad("V", x_v_full, dummy_corpus, batches, h_cache_f16=h_sub)
        _sync()
        t_full_runs.append(time.perf_counter() - t0)

    # Timed repeats: 2-level factored MoCE K=1 (fused single-H2D pass)
    t_fact_runs: list[float] = []
    for _ in range(max(1, int(n_repeats))):
        _sync()
        t0 = time.perf_counter()
        moce.base_fused_loss_and_grad(x_cls_m, x_word_m, h_grp, cls_ptr, y_slot_grp)
        _sync()
        t_fact_runs.append(time.perf_counter() - t0)

    med_full = float(np.median(t_full_runs))
    med_fact = float(np.median(t_fact_runs))
    mtok = float(n) / 1_000_000.0
    full_s_per_mtok = med_full / max(mtok, 1e-9)
    fact_s_per_mtok = med_fact / max(mtok, 1e-9)
    speedup = full_s_per_mtok / max(fact_s_per_mtok, 1e-12)

    return {
        "n_tokens": int(n),
        "device": str(dev),
        "vocab_size": int(acbl.vocab_size),
        "n_classes": int(moce.tree.n_classes),
        "expected_class_size": round(float(moce.tree.expected_class_size), 2),
        "full_softmax_secs": round(med_full, 4),
        "factored_secs": round(med_fact, 4),
        "full_softmax_s_per_mtok": round(full_s_per_mtok, 4),
        "factored_s_per_mtok": round(fact_s_per_mtok, 4),
        "speedup": round(speedup, 3),
        "kb1_passed": bool(speedup >= 5.0),
    }


__all__ = [
    "FrequencyClassTree",
    "HierarchicalKMeansRouter",
    "MoCEExpertLevel",
    "MoCETreeConfig",
    "MoCETreePredictor",
    "benchmark_kb1_speed",
    "build_frequency_class_tree",
    "extract_doc_h_f64_exact",
    "extract_frozen_h_cache_f16",
    "file_sha256",
    "fit_hierarchical_router",
    "load_frozen_acbl_v2",
]
