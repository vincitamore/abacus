"""Step 3 Track B: Full-OOF Residual MaxEnt (`M5a-FullOOF`) + Stagewise Residual Functional LogitBoost (`M5b`).

Strictly `tier="tier1"` (zero backprop across layers, zero `torch.autograd`, zero mini-batch
SGD/Adam — every parameter update is exact full-batch strictly convex `L-BFGS-B` on frozen
causal features, or closed-form SVD / histogram Newton-gain basis discovery):

1. `build_oof_base_cache(...) -> OOFBaseCache`:
   - Deterministic `K`-fold whole-document partition of `fit_docs` (`doc_i % n_folds`, zero
     same-doc leakage; inner `inner_dev_frac=0.08` whole-doc slice strictly inside `F_{-k}`,
     zero `dev_m5_fit`/`dev_m5_val`/`gate_docs` contact).
   - Reuses ONE shared unsupervised `ClassHierarchy` across all folds so class IDs `0..K_mid-1`
     are 100% aligned across folds.
   - Compact cache: `lpc_oof (N_fit, K_mid) fp16`, ragged per-class `within_lp_oof` `fp16` +
     `within_pos_oof`, `all_fids (N_fit, 18) int64`, and strided `oof_boost_rich_stats (N_sub, 12) fp64`.

2. `FullOOFMaxEntPredictor` (`s3_c_m5a_oof`, `tier="tier1"`):
   - Full-OOF sparse class MaxEnt (`250K` feats x `256` classes) + per-class within-class
     sparse MaxEnt (`4,096` feats/class), solved by deterministic compiled `nogil` full-batch
     `L-BFGS-B` (zero single-threaded CSR bottleneck, zero `index_add_` races).
   - Post-hoc strictly convex `(gamma, alpha_bin[0..3])` calibration on `dev_m5_fit` against
     100%-fit `base_s2b`; `class_lambda` and single global `within_lambda` selected strictly on
     disjoint `dev_m5_val` with zero-residual no-op guard.
   - Exposes `apply_class_and_within_logprobs(p_base, f_ids, bins) -> (lpc_s1, lp_s1)`.

3. `CausalContextFeatureExtractor` (`D = 384` full / `208` smoke — STRICTLY 0-ULP CPU `fp64`):
   - Directional SPPMI-SVD (`lags 1..4`) fitted strictly on `fit_docs` ONLY -> `E_w (V, d_emb)`,
     `U_attn (V, d_attn)`, `V_attn (V, d_attn)`, `idf_tok (V,)` in `fp64`.
   - `4*d_emb` local `E_w[w_{t-1..t-4}]` + `4*d_emb` 256-step-rescaled `fp64` causal EMAs
     (`0.75, 0.92, 0.985, 0.996`) + `4*d_attn` strictly causal `s in [max(0, t-ctx_len), t-2]`
     row-independent `fp64` attention heads iterated in exact age order + `12` `s2b` `fp64`
     `expert_stats` + `20` bucketed `kn_order`/`cache_len`/`doc_pos` geometry features.
   - Guarantees **0.0 ULP batch == stream parity** so depth-6 oblivious tree splits NEVER flip.

4. `StagewiseLogitBoostPredictor` (`s3_d_m5b_boost`, `tier="tier1"`):
   - `M = 4` class-level stages (`64` depth-6 oblivious trees + rank-valid `d_phi <= K - 1`
     smooth basis `SiLU(x W_res) * (x W_gate)`) + `M = 2` vectorized within-class stages
     (`16` depth-5 shared oblivious trees + `d_phi <= max_|c| - 1` smooth basis + per-class
     full-batch `L-BFGS-B`, packed into contiguous `(L_w, V)` / `(d_phi_w, V)` tensors for
     single-pass vectorized inference — zero 256-way Python loop per token!).
   - Compact `leaf_ids (N, n_trees) int16` (zero dense `leaf_oh`!) solved via exact deterministic
     `scatter_`+GEMM / `nogil` full-batch `L-BFGS-B`; `(lam_m, eta_m)` selected strictly on
     disjoint `dev_m5_val` with `eta_m = 0.0` no-op guard.
"""

from __future__ import annotations

import atexit
import gc
import inspect
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numba
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from .dasan import _canonical_sign_np, configure_determinism, det_mm, use_f64_inference
from .logpmi_svd import _bsearch_i64_2d, _rle_count_sorted_i64
from .residual_maxent import (
    _compute_conf_bin,
    _step_observe_hist_numba,
    split_dev_docs,
)
from .sparse_skip import (
    ClassHierarchy,
    CompositionalSparsePredictor,
    SparseSkipConfig,
    extract_context_feature_ids_doc,
    extract_context_feature_ids_step,
)


# ---------------------------------------------------------------------------
# Deterministic Persistent Thread Pool & Live RSS Telemetry
# ---------------------------------------------------------------------------

_POOL_LOCK = threading.Lock()
_THREAD_POOLS: dict[int, ThreadPoolExecutor] = {}


def _shutdown_thread_pools() -> None:
    with _POOL_LOCK:
        for pool in _THREAD_POOLS.values():
            pool.shutdown(wait=False)
        _THREAD_POOLS.clear()


atexit.register(_shutdown_thread_pools)


def _get_worker_threads(max_cap: int = 12) -> int:
    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        val = os.environ.get(var)
        if val and val.isdigit():
            return max(1, min(int(val), max_cap))
    return max(1, min(os.cpu_count() or 1, max_cap))


def _get_thread_pool(n_thr: int) -> ThreadPoolExecutor:
    with _POOL_LOCK:
        pool = _THREAD_POOLS.get(n_thr)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=n_thr)
            _THREAD_POOLS[n_thr] = pool
        return pool


def _run_parallel_chunks(fn, total: int, *args: Any, max_cap: int = 12) -> None:
    if total <= 0:
        return
    n_thr = min(_get_worker_threads(max_cap), total)
    if n_thr <= 1:
        fn(0, total, *args)
        return
    bounds = [((i * total) // n_thr, ((i + 1) * total) // n_thr) for i in range(n_thr)]
    ex = _get_thread_pool(n_thr)
    futs = [ex.submit(fn, lo, hi, *args) for lo, hi in bounds if lo < hi]
    for f in futs:
        f.result()


def _rss_gb() -> float:
    """Return live process RSS in GiB (Linux `/proc/self/status` VmRSS -> POSIX rusage / Windows fallback)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return float(kb) / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes, Linux returns KiB
        return float(ru) / (1024.0 ** 3 if os.uname().sysname == "Darwin" else 1024.0 * 1024.0)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                ctypes.wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 ** 3)
        except Exception:
            pass
    return 0.0


# ---------------------------------------------------------------------------
# Graceful Bridge for `sparse_skip.py` Rich Components & Shared Classes
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _fallback_rich_stats_range(
    lo: int,
    hi: int,
    p_comb: np.ndarray,
    out_stats: np.ndarray,
) -> None:
    """Strict fp64 fallback for `[H(p_comb), max(p_comb), top5_sum(p_comb), 0..0]`."""
    v = p_comb.shape[1]
    for i in range(lo, hi):
        h = 0.0
        t0 = -1.0
        t1 = -1.0
        t2 = -1.0
        t3 = -1.0
        t4 = -1.0
        for j in range(v):
            pj = float(p_comb[i, j])
            if pj > 1e-30:
                h -= pj * math.log(pj)
            if pj > t0:
                t4 = t3
                t3 = t2
                t2 = t1
                t1 = t0
                t0 = pj
            elif pj > t1:
                t4 = t3
                t3 = t2
                t2 = t1
                t1 = pj
            elif pj > t2:
                t4 = t3
                t3 = t2
                t2 = pj
            elif pj > t3:
                t4 = t3
                t3 = pj
            elif pj > t4:
                t4 = pj
        out_stats[i, 0] = h
        out_stats[i, 1] = t0 if t0 > 0.0 else 0.0
        s5 = (
            (t0 if t0 > 0.0 else 0.0)
            + (t1 if t1 > 0.0 else 0.0)
            + (t2 if t2 > 0.0 else 0.0)
            + (t3 if t3 > 0.0 else 0.0)
            + (t4 if t4 > 0.0 else 0.0)
        )
        out_stats[i, 2] = s5
        for c in range(3, 12):
            out_stats[i, c] = 0.0


def _s2b_predict_doc_rich(
    s2b: CompositionalSparsePredictor, doc_tokens: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(s2b, "predict_doc_rich_components"):
        p, ko, cl, st = s2b.predict_doc_rich_components(doc_tokens)
        return (
            np.asarray(p, dtype=np.float32),
            np.asarray(ko, dtype=np.int8),
            np.asarray(cl, dtype=np.int16),
            np.ascontiguousarray(st, dtype=np.float64),
        )
    p, ko, cl = s2b.predict_doc_components(doc_tokens)
    p32 = np.ascontiguousarray(p, dtype=np.float32)
    st = np.zeros((len(p32), 12), dtype=np.float64)
    _run_parallel_chunks(_fallback_rich_stats_range, len(p32), p32, st)
    return p32, np.asarray(ko, dtype=np.int8), np.asarray(cl, dtype=np.int16), st


def _s2b_step_predict_rich(
    s2b: CompositionalSparsePredictor, active_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(s2b, "step_predict_rich_components"):
        p, ko, cl, st = s2b.step_predict_rich_components(active_idx)
        return (
            np.asarray(p, dtype=np.float32),
            np.asarray(ko, dtype=np.int8),
            np.asarray(cl, dtype=np.int16),
            np.ascontiguousarray(st, dtype=np.float64),
        )
    p, ko, cl = s2b.step_predict_components(active_idx)
    p32 = np.ascontiguousarray(p, dtype=np.float32)
    st = np.zeros((len(p32), 12), dtype=np.float64)
    _run_parallel_chunks(_fallback_rich_stats_range, len(p32), p32, st)
    return p32, np.asarray(ko, dtype=np.int8), np.asarray(cl, dtype=np.int16), st


def _make_fold_s2b(
    sparse_cfg: SparseSkipConfig,
    fold_m1: ArticleCachePredictor,
    shared_classes: ClassHierarchy,
    name: str,
) -> CompositionalSparsePredictor:
    sig = inspect.signature(CompositionalSparsePredictor.__init__)
    if "classes" in sig.parameters:
        return CompositionalSparsePredictor(
            cfg=sparse_cfg, m1=fold_m1, classes=shared_classes, name=name
        )
    # Fallback only if running before sparse_skip.py adds `classes=` kwarg
    obj = CompositionalSparsePredictor(cfg=sparse_cfg, m1=fold_m1, name=name)
    obj.classes = shared_classes
    return obj


# ---------------------------------------------------------------------------
# Configuration ( Verbatim)
# ---------------------------------------------------------------------------

@dataclass
class OOFLogitBoostConfig:
    # 5-fold whole-doc OOF
    n_folds: int = 5
    inner_dev_frac: float = 0.08

    # M5a-FullOOF
    max_class_features: int = 250_000
    max_within_features_per_class: int = 4_096
    min_feat_count: int = 5
    class_max_iter: int = 30
    within_max_iter: int = 20
    class_lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
    within_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
    class_chunk_tokens: int = 65_536

    # M5b Causal Context Features (D = 4*d_emb + 4*d_emb + 4*d_attn + 12 + 20)
    ctx_len: int = 512
    d_emb: int = 32
    d_attn: int = 24
    n_oof_boost_tokens: int = 4_000_000

    # M5b Stagewise Oblivious Trees + Rank-Valid Smooth Basis + L-BFGS-B
    n_class_stages: int = 4
    n_within_stages: int = 2
    trees_per_stage_class: int = 64
    tree_depth_class: int = 6
    trees_per_stage_within: int = 16
    tree_depth_within: int = 5
    hist_bins: int = 64
    proj_grad_rank: int = 32
    d_phi_class: int = 224
    d_phi_within: int = 64
    boost_lbfgs_max_iter: int = 25
    boost_chunk_tokens: int = 32_768
    boost_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
    eta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    tree_fit_subsample: int = 262_144
    tree_leaf_reg: float = 10.0
    tree_shrinkage: float = 0.15

    # Runtime & Determinism
    det_chunk_rows: int = 64
    doc_chunk_tokens: int = 1_024
    hist_cap: int = 64
    dev_fit_frac: float = 0.8
    seed: int = 20261124
    device: str = "cpu"

    # Step 4 / M5b v2 extensions (defaults preserve exact Step 3 behavior!)
    within_nnz_cap: int = 8_000_000
    within_boost_lambdas: Optional[tuple[float, ...]] = None
    within_boost_max_iter: Optional[int] = None
    use_m6_top_features: bool = False
    d_m6_svd: int = 0
    m6_top_smoke: bool = False
    use_rep_features: bool = False
    lbfgs_maxcor: int = 10
    warm_start_lambdas: bool = True

    @property
    def feature_dim(self) -> int:
        dim = 8 * int(self.d_emb) + 4 * int(self.d_attn) + 32
        if self.use_m6_top_features:
            dim += int(self.d_m6_svd) + 8
        if self.use_rep_features:
            dim += 16
        return dim

    @classmethod
    def smoke(cls, device: str = "cpu") -> "OOFLogitBoostConfig":
        return cls(
            n_folds=3,
            inner_dev_frac=0.08,
            max_class_features=4_096,
            max_within_features_per_class=128,
            min_feat_count=2,
            class_max_iter=10,
            within_max_iter=8,
            class_lambdas=(1e-3, 1e-2, 1e-1),
            within_lambdas=(1e-2, 1e-1, 1.0),
            class_chunk_tokens=4_096,
            ctx_len=64,
            d_emb=16,
            d_attn=12,
            n_oof_boost_tokens=100_000,
            n_class_stages=2,
            n_within_stages=1,
            trees_per_stage_class=8,
            tree_depth_class=4,
            trees_per_stage_within=4,
            tree_depth_within=3,
            hist_bins=16,
            proj_grad_rank=8,
            d_phi_class=16,
            d_phi_within=8,
            boost_lbfgs_max_iter=8,
            boost_chunk_tokens=2_048,
            boost_lambdas=(1e-2, 1e-1, 1.0),
            eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            tree_fit_subsample=16_384,
            det_chunk_rows=16,
            doc_chunk_tokens=512,
            hist_cap=64,
            seed=20261124,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "OOFLogitBoostConfig":
        return cls(
            n_folds=5,
            inner_dev_frac=0.08,
            max_class_features=250_000,
            max_within_features_per_class=4_096,
            min_feat_count=5,
            class_max_iter=30,
            within_max_iter=20,
            class_lambdas=(1e-4, 1e-3, 1e-2, 1e-1),
            within_lambdas=(1e-3, 1e-2, 1e-1, 1.0),
            class_chunk_tokens=65_536,
            ctx_len=512,
            d_emb=32,
            d_attn=24,
            n_oof_boost_tokens=4_000_000,
            n_class_stages=4,
            n_within_stages=2,
            trees_per_stage_class=64,
            tree_depth_class=6,
            trees_per_stage_within=16,
            tree_depth_within=5,
            hist_bins=64,
            proj_grad_rank=32,
            d_phi_class=224,
            d_phi_within=64,
            boost_lbfgs_max_iter=25,
            boost_chunk_tokens=32_768,
            boost_lambdas=(1e-3, 1e-2, 1e-1, 1.0),
            eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            tree_fit_subsample=262_144,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            doc_chunk_tokens=1_024,
            hist_cap=64,
            seed=20261124,
            device=device,
        )

    @classmethod
    def smoke_v2(cls, device: str = "cpu") -> "OOFLogitBoostConfig":
        """Step 4 Track 4A (`M5b v2`) smoke config (`D = 208 + 16 + 16 = 240`, fast CPU)."""
        return cls(
            n_folds=3,
            inner_dev_frac=0.08,
            max_class_features=4_096,
            max_within_features_per_class=128,
            min_feat_count=2,
            class_max_iter=12,
            within_max_iter=10,
            class_lambdas=(1e-4, 1e-3, 1e-2),
            within_lambdas=(1e-3, 1e-2, 1e-1),
            within_nnz_cap=500_000,
            class_chunk_tokens=4_096,
            ctx_len=64,
            d_emb=16,
            d_attn=12,
            n_oof_boost_tokens=100_000,
            n_class_stages=2,
            n_within_stages=2,
            trees_per_stage_class=8,
            tree_depth_class=4,
            trees_per_stage_within=8,
            tree_depth_within=3,
            hist_bins=16,
            proj_grad_rank=8,
            d_phi_class=16,
            d_phi_within=8,
            boost_lbfgs_max_iter=10,
            boost_chunk_tokens=2_048,
            boost_lambdas=(1e-3, 1e-2, 1e-1),
            within_boost_lambdas=(1e-2, 1e-1, 1.0),
            within_boost_max_iter=8,
            eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
            tree_fit_subsample=16_384,
            use_m6_top_features=True,
            d_m6_svd=8,
            m6_top_smoke=True,
            use_rep_features=True,
            lbfgs_maxcor=10,
            warm_start_lambdas=True,
            det_chunk_rows=16,
            doc_chunk_tokens=512,
            hist_cap=64,
            seed=20261124,
            device=device,
        )

    @classmethod
    def full_v2(cls, device: str = "cuda") -> "OOFLogitBoostConfig":
        """Step 4 Track 4A (`M5b v2`) L4-safe full config (`D = 432`)."""
        return cls(
            n_folds=5,
            inner_dev_frac=0.08,
            max_class_features=250_000,
            max_within_features_per_class=4_096,
            min_feat_count=5,
            class_max_iter=45,
            within_max_iter=35,
            class_lambdas=(1e-5, 1e-4),
            within_lambdas=(1e-4, 1e-3),
            within_nnz_cap=12_000_000,
            class_chunk_tokens=65_536,
            ctx_len=512,
            d_emb=32,
            d_attn=24,
            n_oof_boost_tokens=4_000_000,
            n_class_stages=5,
            n_within_stages=3,
            trees_per_stage_class=64,
            tree_depth_class=6,
            trees_per_stage_within=24,
            tree_depth_within=5,
            hist_bins=64,
            proj_grad_rank=32,
            d_phi_class=224,
            d_phi_within=64,
            boost_lbfgs_max_iter=35,
            boost_chunk_tokens=32_768,
            boost_lambdas=(1e-5, 1e-4, 1e-3),
            within_boost_lambdas=(1e-3, 1e-2, 1e-1),
            within_boost_max_iter=20,
            eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
            tree_fit_subsample=262_144,
            use_m6_top_features=True,
            d_m6_svd=24,
            m6_top_smoke=False,
            use_rep_features=True,
            lbfgs_maxcor=10,
            warm_start_lambdas=True,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            doc_chunk_tokens=1_024,
            hist_cap=64,
            seed=20261124,
            device=device,
        )


# ---------------------------------------------------------------------------
# Compact 5-Fold Whole-Document OOF Base Cache
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _doc_class_and_within_base_numba(
    p_base: np.ndarray,
    tok_to_c: np.ndarray,
    k_mid: int,
    out_lpc: np.ndarray,
) -> None:
    """Compute exact normalized class log-probs `log P_base(c | h)` in fp64 -> fp32."""
    n, v = p_base.shape
    for i in range(n):
        for c in range(k_mid):
            out_lpc[i, c] = 0.0
        for w in range(v):
            pw = float(p_base[i, w])
            if pw < 1e-30:
                pw = 1e-30
            out_lpc[i, tok_to_c[w]] += pw
        tot = 0.0
        for c in range(k_mid):
            tot += out_lpc[i, c]
        inv_tot = 1.0 / tot if tot > 0.0 else 1.0
        for c in range(k_mid):
            pc = out_lpc[i, c] * inv_tot
            if pc < 1e-30:
                pc = 1e-30
            out_lpc[i, c] = math.log(pc)


@dataclass
class OOFBaseCache:
    """Compact aligned 5-fold whole-document OOF cache over `fit_docs`."""

    vocab_size: int
    k_mid: int
    n_folds: int
    n_total: int
    shared_classes: ClassHierarchy
    fold_doc_ids: list[list[int]]
    doc_offsets: np.ndarray                 # (n_docs + 1,) int64
    all_y: np.ndarray                       # (N_fit,) int32
    all_yc: np.ndarray                      # (N_fit,) int32
    all_kn_order: np.ndarray                # (N_fit,) int8
    all_cache_len: np.ndarray               # (N_fit,) int16
    all_bins: np.ndarray                    # (N_fit,) int8
    all_fids: np.ndarray                    # (N_fit, 18) int64
    lpc_oof: np.ndarray                     # (N_fit, K_mid) fp16
    within_lp_oof: list[np.ndarray]         # K_mid arrays of (N_c, |c|) fp16
    within_pos_oof: list[np.ndarray]        # K_mid arrays of (N_c,) int64
    oof_boost_idx: np.ndarray               # (N_sub,) int64 sorted strictly ascending
    oof_boost_rich_stats: np.ndarray        # (N_sub, 12) fp64
    oof_base_nll: float

    def release_heavy_buffers(self) -> None:
        """Release large full-corpus OOF arrays (`lpc_oof`, `within_lp_oof`, `all_fids`) after M5b copies its 4M slice."""
        self.lpc_oof = np.empty((0, 0), dtype=np.float16)
        self.within_lp_oof = []
        self.within_pos_oof = []
        self.all_fids = np.empty((0, 0), dtype=np.int64)
        self.all_bins = np.empty(0, dtype=np.int8)
        gc.collect()


def build_oof_base_cache(
    fit_docs: Sequence[np.ndarray],
    vocab_size: int,
    shared_classes: ClassHierarchy,
    sparse_cfg: SparseSkipConfig,
    boost_cfg: OOFLogitBoostConfig,
    *,
    m1_cfg: Optional[ArticleCacheConfig] = None,
) -> OOFBaseCache:
    """Build exact K-fold whole-document OOF base cache sharing ONE `ClassHierarchy`.

    - Zero document overlap between fold `F_k` and its complement `F_{-k}`.
    - Inner `inner_dev_frac` split lives strictly inside `F_{-k}` (zero `dev`/`gate` touch!).
    - Each fold's `CompositionalSparsePredictor` is freed immediately after scoring `F_k`.
    """
    configure_determinism(boost_cfg.seed)
    docs_arr = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs]
    n_docs = len(docs_arr)
    if n_docs < 2:
        raise ValueError(f"build_oof_base_cache requires >= 2 fit_docs, got {n_docs}")
    if shared_classes.vocab_size != int(vocab_size):
        raise ValueError(
            f"shared_classes.vocab_size ({shared_classes.vocab_size}) != vocab_size ({vocab_size})"
        )

    k_folds = max(2, min(int(boost_cfg.n_folds), n_docs))
    k_mid = int(shared_classes.mid_k)
    tok_to_c = np.ascontiguousarray(shared_classes.tok_to_c_mid, dtype=np.int32)

    # Exact token boundaries per document
    doc_offsets = np.zeros(n_docs + 1, dtype=np.int64)
    for i, d in enumerate(docs_arr):
        doc_offsets[i + 1] = doc_offsets[i] + len(d)
    n_total = int(doc_offsets[n_docs])

    all_y = np.concatenate(docs_arr, axis=0).astype(np.int32) if n_total > 0 else np.empty(0, dtype=np.int32)
    all_yc = tok_to_c[all_y].astype(np.int32) if n_total > 0 else np.empty(0, dtype=np.int32)
    all_kn_order = np.zeros(n_total, dtype=np.int8)
    all_cache_len = np.zeros(n_total, dtype=np.int16)
    all_bins = np.zeros(n_total, dtype=np.int8)
    all_fids = np.empty((n_total, 18), dtype=np.int64)
    lpc_oof = np.empty((n_total, k_mid), dtype=np.float16)

    # Pre-allocate compact ragged per-class within-class OOF fp16 buffers
    cls_counts = np.bincount(all_yc, minlength=k_mid).astype(np.int64) if n_total > 0 else np.zeros(k_mid, dtype=np.int64)
    within_lp_oof: list[np.ndarray] = [
        np.empty((int(cls_counts[c]), len(shared_classes.mid_members[c])), dtype=np.float16)
        for c in range(k_mid)
    ]
    within_pos_oof: list[np.ndarray] = [
        np.empty(int(cls_counts[c]), dtype=np.int64) for c in range(k_mid)
    ]
    within_cursor = np.zeros(k_mid, dtype=np.int64)

    # Deterministic strided boost subset (<= n_oof_boost_tokens)
    n_sub = min(n_total, int(boost_cfg.n_oof_boost_tokens))
    if n_total <= n_sub:
        oof_boost_idx = np.arange(n_total, dtype=np.int64)
    else:
        oof_boost_idx = np.linspace(0, n_total - 1, n_sub, dtype=np.int64)
    oof_boost_rich_stats = np.zeros((n_sub, 12), dtype=np.float64)

    # Deterministic whole-document K-fold assignment: doc i -> fold (i % k_folds)
    fold_doc_ids: list[list[int]] = [[] for _ in range(k_folds)]
    for i in range(n_docs):
        fold_doc_ids[i % k_folds].append(i)

    # Extract all_fids cleanly once (purely deterministic function of doc tokens + shared_classes)
    for i, d in enumerate(docs_arr):
        s, e = int(doc_offsets[i]), int(doc_offsets[i + 1])
        if e > s:
            all_fids[s:e] = extract_context_feature_ids_doc(d, shared_classes)

    is_smoke_cfg = int(sparse_cfg.poe_dev_sample_tokens) <= 4_096
    m1_base_cfg = m1_cfg if m1_cfg is not None else (
        ArticleCacheConfig.smoke() if is_smoke_cfg else ArticleCacheConfig.full()
    )

    oof_nll_sum = 0.0
    t_oof_start = time.perf_counter()
    for fk in range(k_folds):
        t_fold = time.perf_counter()
        val_ids = fold_doc_ids[fk]
        train_ids = [i for i in range(n_docs) if (i % k_folds) != fk]
        comp_docs = [docs_arr[i] for i in train_ids]
        # Deterministic whole-doc inner dev split strictly inside F_{-k}
        n_comp = len(comp_docs)
        n_inner_dev = max(1, int(round(n_comp * float(boost_cfg.inner_dev_frac))))
        if n_inner_dev >= n_comp:
            n_inner_dev = max(1, n_comp - 1)
        inner_fit_docs = comp_docs[: n_comp - n_inner_dev]
        inner_dev_docs = comp_docs[n_comp - n_inner_dev :]

        fold_m1 = ArticleCachePredictor(cfg=m1_base_cfg, name=f"oof_m1_f{fk}")
        fold_m1.fit(inner_fit_docs, inner_dev_docs, vocab_size)
        fold_s2b = _make_fold_s2b(sparse_cfg, fold_m1, shared_classes, name=f"oof_s2b_f{fk}")
        fold_s2b.fit(inner_fit_docs, inner_dev_docs, vocab_size)

        # Verify shared ClassHierarchy alignment was strictly preserved!
        assert fold_s2b.classes is not None
        if not np.array_equal(fold_s2b.classes.tok_to_c_mid, shared_classes.tok_to_c_mid):
            raise RuntimeError(f"Fold {fk} ClassHierarchy diverged from shared_classes!")

        # Score held-out fold F_k one document at a time (bounded peak RAM!)
        for doc_i in val_ids:
            d = docs_arr[doc_i]
            ln = len(d)
            if ln == 0:
                continue
            s, e = int(doc_offsets[doc_i]), int(doc_offsets[doc_i + 1])
            p_base, ko, cl, r_stats = _s2b_predict_doc_rich(fold_s2b, d)

            all_kn_order[s:e] = ko
            all_cache_len[s:e] = cl
            all_bins[s:e] = _compute_conf_bin(ko, cl)

            # Exact class log-probs (fp64 -> fp16)
            lpc_doc = np.empty((ln, k_mid), dtype=np.float64)
            _doc_class_and_within_base_numba(p_base, tok_to_c, k_mid, lpc_doc)
            lpc_oof[s:e] = lpc_doc.astype(np.float16)

            # True-target OOF NLL diagnostic
            p_true = np.maximum(p_base[np.arange(ln), d].astype(np.float64), 1e-30)
            oof_nll_sum -= float(np.log(p_true).sum())

            # Ragged per-class within-class base log-probs
            yc_doc = tok_to_c[d]
            for c in range(k_mid):
                loc = np.nonzero(yc_doc == c)[0]
                if len(loc) == 0:
                    continue
                members = shared_classes.mid_members[c]
                p_sub = np.maximum(p_base[loc][:, members].astype(np.float64), 1e-30)
                p_sub /= p_sub.sum(axis=1, keepdims=True)
                lp_sub = np.log(p_sub).astype(np.float16)
                cur = int(within_cursor[c])
                within_lp_oof[c][cur : cur + len(loc)] = lp_sub
                within_pos_oof[c][cur : cur + len(loc)] = s + loc.astype(np.int64)
                within_cursor[c] = cur + len(loc)

            # Copy rich stats for any tokens in this doc belonging to oof_boost_idx
            b_lo = int(np.searchsorted(oof_boost_idx, s, side="left"))
            b_hi = int(np.searchsorted(oof_boost_idx, e, side="left"))
            if b_hi > b_lo:
                local_sel = oof_boost_idx[b_lo:b_hi] - s
                oof_boost_rich_stats[b_lo:b_hi] = r_stats[local_sel]

            del p_base, lpc_doc, r_stats

        del fold_s2b, fold_m1
        gc.collect()
        if n_total >= 100_000:
            print(
                f"[oof] fold {fk + 1}/{k_folds} complete in {time.perf_counter() - t_fold:.1f}s "
                f"(elapsed={time.perf_counter() - t_oof_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

    # Sort each class's ragged arrays by ascending global token position for deterministic L-BFGS-B!
    for c in range(k_mid):
        cnt_c = int(within_cursor[c])
        if cnt_c != int(cls_counts[c]):
            raise RuntimeError(f"Within-class OOF cursor mismatch for class {c}: {cnt_c} != {cls_counts[c]}")
        if cnt_c > 1:
            perm = np.argsort(within_pos_oof[c], kind="mergesort")
            within_pos_oof[c] = np.ascontiguousarray(within_pos_oof[c][perm])
            within_lp_oof[c] = np.ascontiguousarray(within_lp_oof[c][perm])

    return OOFBaseCache(
        vocab_size=int(vocab_size),
        k_mid=k_mid,
        n_folds=k_folds,
        n_total=n_total,
        shared_classes=shared_classes,
        fold_doc_ids=fold_doc_ids,
        doc_offsets=doc_offsets,
        all_y=all_y,
        all_yc=all_yc,
        all_kn_order=all_kn_order,
        all_cache_len=all_cache_len,
        all_bins=all_bins,
        all_fids=all_fids,
        lpc_oof=lpc_oof,
        within_lp_oof=within_lp_oof,
        within_pos_oof=within_pos_oof,
        oof_boost_idx=oof_boost_idx,
        oof_boost_rich_stats=oof_boost_rich_stats,
        oof_base_nll=float(oof_nll_sum / max(n_total, 1)),
    )


# ---------------------------------------------------------------------------
# Fast Deterministic Multi-Threaded `nogil` Full-Batch Sparse L-BFGS-B
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _sparse_fidx_fwd_chunk_range(
    lo: int,
    hi: int,
    row_base: int,
    f_idx: np.ndarray,
    lpc_chunk_f32: np.ndarray,
    targets: np.ndarray,
    theta: np.ndarray,
    bias: np.ndarray,
    diff_out: np.ndarray,
    nll_out: np.ndarray,
) -> None:
    """Multi-threaded forward + exact softmax + residual `(P - Y)` over a chunk of rows."""
    f_act = f_idx.shape[1]
    k = theta.shape[1]
    for i in range(lo, hi):
        ri = row_base + i
        mx = -1e300
        for c in range(k):
            v = float(lpc_chunk_f32[i, c]) + bias[c]
            diff_out[i, c] = v
        for m in range(f_act):
            fi = f_idx[ri, m]
            if fi >= 0:
                for c in range(k):
                    diff_out[i, c] += theta[fi, c]
        yt = int(targets[ri])
        y_logit = diff_out[i, yt]
        for c in range(k):
            if diff_out[i, c] > mx:
                mx = diff_out[i, c]
        s_exp = 0.0
        for c in range(k):
            e = math.exp(diff_out[i, c] - mx)
            diff_out[i, c] = e
            s_exp += e
        inv_s = 1.0 / s_exp
        nll_out[i] = (mx + math.log(s_exp)) - y_logit
        for c in range(k):
            diff_out[i, c] *= inv_s
        diff_out[i, yt] -= 1.0


@numba.njit(nogil=True, cache=False)
def _sparse_fidx_bwd_feat_range(
    f_lo: int,
    f_hi: int,
    row_base: int,
    m_rows: int,
    f_idx: np.ndarray,
    diff_chunk: np.ndarray,
    g_theta: np.ndarray,
) -> None:
    """Feature-partitioned deterministic backward accumulation (ZERO write races, ZERO atomic ops!)."""
    f_act = f_idx.shape[1]
    k = g_theta.shape[1]
    for i in range(m_rows):
        ri = row_base + i
        for m in range(f_act):
            fi = f_idx[ri, m]
            if f_lo <= fi < f_hi:
                for c in range(k):
                    g_theta[fi, c] += diff_chunk[i, c]


def _solve_sparse_fidx_lbfgs_nogil(
    f_idx: np.ndarray,
    base_lp_fp16: np.ndarray,
    targets: np.ndarray,
    n_feat: int,
    lam: float,
    max_iter: int,
    chunk_size: int = 65_536,
    x0: Optional[np.ndarray] = None,
    use_threads: bool = True,
    maxcor: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact full-batch strictly convex L-BFGS-B over dense `(N, F_act) int32` feature indices.

    100% deterministic float64 gradients, zero SciPy CSR allocation, zero autograd/SGD.
    """
    n_samples = int(f_idx.shape[0])
    k = int(base_lp_fp16.shape[1])
    inv_n = 1.0 / float(max(n_samples, 1))
    n_theta = n_feat * k
    m_chunk = min(n_samples, int(chunk_size))
    diff_buf = np.empty((m_chunk, k), dtype=np.float64)
    nll_buf = np.empty(m_chunk, dtype=np.float64)
    eval_count = 0

    def _loss_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal eval_count
        eval_count += 1
        theta = x_flat[:n_theta].reshape(n_feat, k)
        bias = x_flat[n_theta:]
        g_theta = np.zeros((n_feat, k), dtype=np.float64)
        g_bias = np.zeros(k, dtype=np.float64)
        tot_nll = 0.0

        for s0 in range(0, n_samples, m_chunk):
            s1 = min(n_samples, s0 + m_chunk)
            mc = s1 - s0
            d_view = diff_buf[:mc]
            n_view = nll_buf[:mc]
            lpc_chunk_f32 = np.ascontiguousarray(base_lp_fp16[s0:s1], dtype=np.float32)
            if use_threads and mc >= 512:
                _run_parallel_chunks(
                    _sparse_fidx_fwd_chunk_range,
                    mc,
                    s0,
                    f_idx,
                    lpc_chunk_f32,
                    targets,
                    theta,
                    bias,
                    d_view,
                    n_view,
                )
            else:
                _sparse_fidx_fwd_chunk_range(
                    0, mc, s0, f_idx, lpc_chunk_f32, targets, theta, bias, d_view, n_view
                )
            tot_nll += float(n_view.sum())
            g_bias += d_view.sum(axis=0)
            if n_feat > 0:
                if use_threads and n_feat >= 512:
                    _run_parallel_chunks(
                        _sparse_fidx_bwd_feat_range,
                        n_feat,
                        s0,
                        mc,
                        f_idx,
                        d_view,
                        g_theta,
                    )
                else:
                    _sparse_fidx_bwd_feat_range(0, n_feat, s0, mc, f_idx, d_view, g_theta)

        loss = tot_nll * inv_n + 0.5 * float(lam) * float(np.sum(theta * theta))
        g_theta = g_theta * inv_n + float(lam) * theta
        g_bias = g_bias * inv_n
        grad = np.empty(n_theta + k, dtype=np.float64)
        grad[:n_theta] = g_theta.ravel()
        grad[n_theta:] = g_bias
        return float(loss), grad

    x_init = np.zeros(n_theta + k, dtype=np.float64) if x0 is None else np.ascontiguousarray(x0, dtype=np.float64).copy()
    # Keep M5a 64M-param L-BFGS-B strictly at maxcor<=5 (-5.12 GiB work arrays on 52 GiB L4, !)
    eff_maxcor = min(int(maxcor), 5) if n_theta >= 16_000_000 else int(maxcor)
    res = scipy.optimize.minimize(
        _loss_and_grad,
        x_init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "maxcor": eff_maxcor, "ftol": 1e-7, "gtol": 1e-5},
    )
    theta_opt = res.x[:n_theta].reshape(n_feat, k).astype(np.float32)
    bias_opt = res.x[n_theta:].astype(np.float32)
    info = {
        "optimizer": "L-BFGS-B",
        "lam": float(lam),
        "fun": float(res.fun),
        "nit": int(res.nit),
        "nfev": int(eval_count),
        "success": bool(res.success),
    }
    return theta_opt, bias_opt, info


@numba.njit(nogil=True, cache=False)
def _eval_sparse_fidx_delta_range(
    lo: int,
    hi: int,
    f_idx: np.ndarray,
    theta: np.ndarray,
    bias: np.ndarray,
    out_delta: np.ndarray,
) -> None:
    f_act = f_idx.shape[1]
    k = theta.shape[1]
    for i in range(lo, hi):
        for c in range(k):
            out_delta[i, c] = float(bias[c])
        for m in range(f_act):
            fi = f_idx[i, m]
            if fi >= 0:
                for c in range(k):
                    out_delta[i, c] += float(theta[fi, c])


def _fit_posthoc_5param_calibration(
    base_lp: np.ndarray,
    delta_lp: np.ndarray,
    bins: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact 5-parameter strictly convex L-BFGS-B calibration `(gamma, alpha_bin[0..3])` on `dev_m5_fit`.

        logits = (1 + alpha_bin[b_t]) * base_lp + gamma * delta_lp
    """
    n = int(base_lp.shape[0])
    if n == 0:
        return 1.0, np.zeros(4, dtype=np.float64)
    base64 = np.ascontiguousarray(base_lp, dtype=np.float64)
    delta64 = np.ascontiguousarray(delta_lp, dtype=np.float64)
    b_arr = np.ascontiguousarray(bins, dtype=np.int64)
    y_arr = np.ascontiguousarray(targets, dtype=np.int64)
    rows = np.arange(n, dtype=np.int64)
    inv_n = 1.0 / float(n)
    reg = 1e-4

    def _obj(x5: np.ndarray) -> tuple[float, np.ndarray]:
        gamma = float(x5[0])
        alpha = x5[1:5]
        scale = 1.0 + alpha[b_arr]
        logits = scale[:, None] * base64 + gamma * delta64
        mx = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - mx)
        se = ex.sum(axis=1, keepdims=True)
        p = ex / se
        lse = mx[:, 0] + np.log(se[:, 0])
        nll = float((lse - logits[rows, y_arr]).mean())
        diff = p
        diff[rows, y_arr] -= 1.0
        g_gamma = float(np.sum(diff * delta64)) * inv_n + reg * (gamma - 1.0)
        dot_base = np.sum(diff * base64, axis=1)
        g_alpha = np.zeros(4, dtype=np.float64)
        for bi in range(4):
            mask = b_arr == bi
            if np.any(mask):
                g_alpha[bi] = float(dot_base[mask].sum()) * inv_n + reg * alpha[bi]
        loss = nll + 0.5 * reg * ((gamma - 1.0) ** 2 + float(np.sum(alpha * alpha)))
        return loss, np.array([g_gamma, g_alpha[0], g_alpha[1], g_alpha[2], g_alpha[3]], dtype=np.float64)

    bounds = [(0.0, 2.0), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)]
    res = scipy.optimize.minimize(
        _obj,
        np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 40, "ftol": 1e-9},
    )
    return float(res.x[0]), np.ascontiguousarray(res.x[1:5], dtype=np.float64)


@numba.njit(nogil=True, cache=False)
def _apply_m5a_oof_full_range(
    lo: int,
    hi: int,
    p_base: np.ndarray,
    f_ids: np.ndarray,
    bins: np.ndarray,
    tok_to_c: np.ndarray,
    k_mid: int,
    use_class: bool,
    class_keys: np.ndarray,
    theta_c: np.ndarray,
    b_c: np.ndarray,
    gamma_c: float,
    alpha_c: np.ndarray,
    use_within: bool,
    within_keys: np.ndarray,
    within_indptr: np.ndarray,
    within_indices: np.ndarray,
    within_data: np.ndarray,
    b_w_local: np.ndarray,
    gamma_w: float,
    alpha_w: np.ndarray,
    out_lpc: np.ndarray,
    out_lp: np.ndarray,
) -> None:
    """Single-pass compiled `fp64` application of calibrated `M5a-FullOOF` -> `(lpc_s1, lp_s1)`."""
    v = p_base.shape[1]
    f_act = f_ids.shape[1]
    n_fc = class_keys.shape[0]
    n_fw = within_keys.shape[0]

    pc_base = np.empty(k_mid, dtype=np.float64)
    lpc_base = np.empty(k_mid, dtype=np.float64)
    delta_c = np.empty(k_mid, dtype=np.float64)
    w_delta = np.empty(v, dtype=np.float64)
    cls_mx = np.empty(k_mid, dtype=np.float64)
    cls_se = np.empty(k_mid, dtype=np.float64)

    for i in range(lo, hi):
        bi = int(bins[i])
        sc_c = 1.0 + alpha_c[bi]
        sc_w = 1.0 + alpha_w[bi]

        # 1. Base class totals & log-probs
        for c in range(k_mid):
            pc_base[c] = 0.0
        for w in range(v):
            pw = float(p_base[i, w])
            if pw < 1e-30:
                pw = 1e-30
            pc_base[tok_to_c[w]] += pw
        tot_p = 0.0
        for c in range(k_mid):
            tot_p += pc_base[c]
        inv_tot = 1.0 / tot_p if tot_p > 0.0 else 1.0
        for c in range(k_mid):
            pc = pc_base[c] * inv_tot
            if pc < 1e-30:
                pc = 1e-30
            lpc_base[c] = math.log(pc)

        # 2. Calibrated Class Stage
        if use_class:
            for c in range(k_mid):
                delta_c[c] = float(b_c[c])
            for m in range(f_act):
                k_val = f_ids[i, m]
                if k_val >= 0 and n_fc > 0:
                    l_b = 0
                    r_b = n_fc - 1
                    while l_b <= r_b:
                        mid = (l_b + r_b) >> 1
                        kv = class_keys[mid]
                        if kv == k_val:
                            for c in range(k_mid):
                                delta_c[c] += float(theta_c[mid, c])
                            break
                        elif kv < k_val:
                            l_b = mid + 1
                        else:
                            r_b = mid - 1
            mx_c = -1e300
            for c in range(k_mid):
                lg = sc_c * lpc_base[c] + gamma_c * delta_c[c]
                out_lpc[i, c] = lg
                if lg > mx_c:
                    mx_c = lg
            se_c = 0.0
            for c in range(k_mid):
                se_c += math.exp(out_lpc[i, c] - mx_c)
            lse_c = mx_c + math.log(se_c)
            for c in range(k_mid):
                out_lpc[i, c] -= lse_c
        else:
            for c in range(k_mid):
                out_lpc[i, c] = lpc_base[c]

        # 3. Calibrated Within-Class Stage (exact per-class log_softmax)
        if use_within:
            for w in range(v):
                w_delta[w] = float(b_w_local[w])
            for m in range(f_act):
                k_val = f_ids[i, m]
                if k_val >= 0 and n_fw > 0:
                    l_b = 0
                    r_b = n_fw - 1
                    while l_b <= r_b:
                        mid = (l_b + r_b) >> 1
                        kv = within_keys[mid]
                        if kv == k_val:
                            ps = within_indptr[mid]
                            pe = within_indptr[mid + 1]
                            for p_idx in range(ps, pe):
                                w_delta[within_indices[p_idx]] += float(within_data[p_idx])
                            break
                        elif kv < k_val:
                            l_b = mid + 1
                        else:
                            r_b = mid - 1
            for c in range(k_mid):
                cls_mx[c] = -1e300
                cls_se[c] = 0.0
            for w in range(v):
                c = tok_to_c[w]
                pw = float(p_base[i, w])
                if pw < 1e-30:
                    pw = 1e-30
                lp_w_base = math.log(pw * inv_tot) - lpc_base[c]
                lg_w = sc_w * lp_w_base + gamma_w * w_delta[w]
                out_lp[i, w] = lg_w
                if lg_w > cls_mx[c]:
                    cls_mx[c] = lg_w
            for w in range(v):
                c = tok_to_c[w]
                cls_se[c] += math.exp(out_lp[i, w] - cls_mx[c])
            for w in range(v):
                c = tok_to_c[w]
                lse_w = cls_mx[c] + math.log(cls_se[c])
                out_lp[i, w] = out_lpc[i, c] + (out_lp[i, w] - lse_w)
        else:
            for w in range(v):
                c = tok_to_c[w]
                pw = float(p_base[i, w])
                if pw < 1e-30:
                    pw = 1e-30
                lp_w_base = math.log(pw * inv_tot) - lpc_base[c]
                out_lp[i, w] = out_lpc[i, c] + lp_w_base


@numba.njit(nogil=True, cache=False)
def _apply_within_csr_delta_range(
    lo: int,
    hi: int,
    fidx_w: np.ndarray,
    within_indptr: np.ndarray,
    within_indices: np.ndarray,
    within_data: np.ndarray,
    local_lookup: np.ndarray,
    b_w_members: np.ndarray,
    out_delta: np.ndarray,
) -> None:
    """Compiled `nogil` within-class CSR logit delta lookup (replaces O(N*18) Python loop)."""
    f_act = fidx_w.shape[1]
    mc = b_w_members.shape[0]
    for i in range(lo, hi):
        for j in range(mc):
            out_delta[i, j] = float(b_w_members[j])
        for slot in range(f_act):
            fi = fidx_w[i, slot]
            if fi >= 0:
                ps = within_indptr[fi]
                pe = within_indptr[fi + 1]
                for pi in range(ps, pe):
                    li = local_lookup[within_indices[pi]]
                    if li >= 0:
                        out_delta[i, li] += float(within_data[pi])


@numba.njit(nogil=True, cache=False)
def _exp_norm_lp_range(lo: int, hi: int, lp64: np.ndarray, p32: np.ndarray) -> None:
    v = lp64.shape[1]
    for i in range(lo, hi):
        mx = -1e300
        for w in range(v):
            if lp64[i, w] > mx:
                mx = lp64[i, w]
        s = 0.0
        for w in range(v):
            s += math.exp(lp64[i, w] - mx)
        inv_s = 1.0 / s
        for w in range(v):
            p32[i, w] = np.float32(math.exp(lp64[i, w] - mx) * inv_s)


# ---------------------------------------------------------------------------
# FullOOFMaxEntPredictor (`s3_c_m5a_oof`, Strictly Tier 1)
# ---------------------------------------------------------------------------

class FullOOFMaxEntPredictor:
    """M5a-FullOOF: 5-Fold Whole-Document OOF Sparse Factored Residual MaxEnt (`tier="tier1"`)."""

    def __init__(
        self,
        cfg: Optional[OOFLogitBoostConfig] = None,
        *,
        base_s2b: CompositionalSparsePredictor,
        oof_cache: OOFBaseCache,
        name: str = "s3_c_m5a_oof",
    ) -> None:
        self.cfg = cfg if cfg is not None else OOFLogitBoostConfig()
        self.base_s2b = base_s2b
        self.oof_cache = oof_cache
        self.classes: ClassHierarchy = oof_cache.shared_classes
        self.name = name
        self.tier: str = "tier1"
        self.device: str = self.cfg.device
        self.vocab_size: int = int(oof_cache.vocab_size)
        self.k_mid: int = int(oof_cache.k_mid)

        # Fitted Stage 1 Class parameters
        self.use_class_sparse: bool = False
        self.class_feat_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.theta_c: np.ndarray = np.zeros((0, self.k_mid), dtype=np.float32)
        self.b_c: np.ndarray = np.zeros(self.k_mid, dtype=np.float32)
        self.gamma_c: float = 1.0
        self.alpha_c_bin: np.ndarray = np.zeros(4, dtype=np.float64)

        # Fitted Stage 1 Within-Class CSR parameters
        self.use_within_sparse: bool = False
        self.within_feat_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.within_indptr: np.ndarray = np.zeros(1, dtype=np.int64)
        self.within_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.within_data: np.ndarray = np.empty(0, dtype=np.float32)
        self.b_w_local: np.ndarray = np.zeros(self.vocab_size, dtype=np.float32)
        self.gamma_w: float = 1.0
        self.alpha_w_bin: np.ndarray = np.zeros(4, dtype=np.float64)

        # Held-out diagnostics
        self.dev_m5_val_nll_base: float = float("nan")
        self.dev_m5_val_nll_class: float = float("nan")
        self.dev_m5_val_nll_final: float = float("nan")
        self.fit_diagnostics: dict[str, Any] = {}

        # Streaming state
        self._batch_size: int = 0
        self._tok_hist: Optional[np.ndarray] = None
        self._pos: Optional[np.ndarray] = None

    def _extract_dev_split_cache(self, docs: Sequence[np.ndarray]) -> dict[str, Any]:
        """Stream dev docs 1-by-1 through 100%-fit `base_s2b` into compact class/within buffers."""
        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        k_mid = self.k_mid
        docs_arr = [np.ascontiguousarray(d, dtype=np.int32) for d in docs if len(d) > 0]
        total = int(sum(len(d) for d in docs_arr))
        all_y = np.concatenate(docs_arr, axis=0).astype(np.int32) if total > 0 else np.empty(0, dtype=np.int32)
        all_yc = tok_to_c[all_y].astype(np.int32) if total > 0 else np.empty(0, dtype=np.int32)
        all_bins = np.zeros(total, dtype=np.int8)
        all_fids = np.empty((total, 18), dtype=np.int64)
        lpc = np.empty((total, k_mid), dtype=np.float16)

        cls_cnts = np.bincount(all_yc, minlength=k_mid).astype(np.int64) if total > 0 else np.zeros(k_mid, dtype=np.int64)
        w_lp = [np.empty((int(cls_cnts[c]), len(self.classes.mid_members[c])), dtype=np.float16) for c in range(k_mid)]
        w_pos = [np.empty(int(cls_cnts[c]), dtype=np.int64) for c in range(k_mid)]
        w_cur = np.zeros(k_mid, dtype=np.int64)

        pos = 0
        for d in docs_arr:
            ln = len(d)
            p_b, ko, cl = self.base_s2b.predict_doc_components(d)
            all_bins[pos : pos + ln] = _compute_conf_bin(ko, cl)
            all_fids[pos : pos + ln] = extract_context_feature_ids_doc(d, self.classes)
            lpc_d = np.empty((ln, k_mid), dtype=np.float64)
            _doc_class_and_within_base_numba(p_b, tok_to_c, k_mid, lpc_d)
            lpc[pos : pos + ln] = lpc_d.astype(np.float16)

            yc_d = tok_to_c[d]
            for c in range(k_mid):
                loc = np.nonzero(yc_d == c)[0]
                if len(loc) == 0:
                    continue
                members = self.classes.mid_members[c]
                p_sub = np.maximum(p_b[loc][:, members].astype(np.float64), 1e-30)
                p_sub /= p_sub.sum(axis=1, keepdims=True)
                cur = int(w_cur[c])
                w_lp[c][cur : cur + len(loc)] = np.log(p_sub).astype(np.float16)
                w_pos[c][cur : cur + len(loc)] = pos + loc.astype(np.int64)
                w_cur[c] = cur + len(loc)
            pos += ln

        return {
            "total": total,
            "y": all_y,
            "yc": all_yc,
            "bins": all_bins,
            "fids": all_fids,
            "lpc": lpc,
            "within_lp": w_lp,
            "within_pos": w_pos,
        }

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit full-OOF sparse class+within MaxEnt on `oof_cache`; calibrate on `dev_m5_fit`, select lambda on `dev_m5_val`."""
        del train_docs
        configure_determinism(self.cfg.seed)
        self.vocab_size = int(vocab_size)
        dev_m5_fit, dev_m5_val = split_dev_docs(dev_docs, frac_fit=self.cfg.dev_fit_frac)
        dfit = self._extract_dev_split_cache(dev_m5_fit)
        dval = self._extract_dev_split_cache(dev_m5_val)

        # ---- Sub-stage 1A: Full-OOF Class-Level Sparse Residual MaxEnt ----
        oof = self.oof_cache
        n_oof = oof.n_total
        k_mid = self.k_mid

        # Select top max_class_features strictly from fit_docs OOF all_fids
        cand_k: list[np.ndarray] = []
        cand_c: list[np.ndarray] = []
        for slot in range(oof.all_fids.shape[1]):
            col = oof.all_fids[:, slot]
            valid = col[col >= 0].copy()
            if len(valid) == 0:
                continue
            valid.sort()
            uk, uc = _rle_count_sorted_i64(valid, int(self.cfg.min_feat_count))
            if len(uk) > 0:
                cand_k.append(uk)
                cand_c.append(uc)

        if cand_k:
            all_uk = np.concatenate(cand_k)
            all_uc = np.concatenate(cand_c)
            ord_k = np.argsort(all_uk, kind="mergesort")
            uniq_k, first_i = np.unique(all_uk[ord_k], return_index=True)
            uniq_c = np.add.reduceat(all_uc[ord_k], first_i)
            if len(uniq_k) > int(self.cfg.max_class_features):
                sel = np.lexsort((uniq_k, -uniq_c))[: int(self.cfg.max_class_features)]
                uniq_k = np.sort(uniq_k[sel])
            self.class_feat_keys = np.ascontiguousarray(uniq_k, dtype=np.int64)
        else:
            self.class_feat_keys = np.empty(0, dtype=np.int64)
        n_fc = len(self.class_feat_keys)

        fidx_oof = _bsearch_i64_2d(oof.all_fids, self.class_feat_keys)
        fidx_dfit = _bsearch_i64_2d(dfit["fids"], self.class_feat_keys)
        fidx_dval = _bsearch_i64_2d(dval["fids"], self.class_feat_keys)

        lpc_val64 = dval["lpc"].astype(np.float64)
        lpc_fit64 = dfit["lpc"].astype(np.float64)
        yc_val = dval["yc"].astype(np.int64)
        yc_fit = dfit["yc"].astype(np.int64)
        rows_val = np.arange(len(yc_val), dtype=np.int64)

        def _nll_from_logits(logits64: np.ndarray, y64: np.ndarray) -> float:
            if len(y64) == 0:
                return 0.0
            mx = logits64.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(logits64 - mx).sum(axis=1))
            return float((lse - logits64[np.arange(len(y64)), y64]).mean())

        base_c_nll = _nll_from_logits(lpc_val64, yc_val)
        best_c_nll = base_c_nll
        best_c_theta: Optional[np.ndarray] = None
        best_c_b: Optional[np.ndarray] = None
        best_c_cal = (1.0, np.zeros(4, dtype=np.float64))
        best_c_info: dict[str, Any] = {"optimizer": "L-BFGS-B", "skipped": True}

        # Solve from largest lambda -> smallest (warm-starting strictly convex L-BFGS-B!)
        lams_desc = sorted([float(x) for x in self.cfg.class_lambdas], reverse=True)
        prev_x: Optional[np.ndarray] = None
        t_m5a_c = time.perf_counter()
        for lam in lams_desc:
            t_lam = time.perf_counter()
            th_c, b_c, info = _solve_sparse_fidx_lbfgs_nogil(
                fidx_oof,
                oof.lpc_oof,
                oof.all_yc,
                n_fc,
                lam=lam,
                max_iter=int(self.cfg.class_max_iter),
                chunk_size=int(self.cfg.class_chunk_tokens),
                x0=(prev_x if self.cfg.warm_start_lambdas else None),
                use_threads=True,
                maxcor=min(int(self.cfg.lbfgs_maxcor), 5),
            )
            if self.cfg.warm_start_lambdas:
                prev_x = np.concatenate([th_c.astype(np.float64).ravel(), b_c.astype(np.float64)])

            # Calibrate (gamma_c, alpha_c_bin[0..3]) strictly on dev_m5_fit against 100%-fit base_s2b!
            delta_fit = np.empty((len(yc_fit), k_mid), dtype=np.float64)
            _run_parallel_chunks(_eval_sparse_fidx_delta_range, len(yc_fit), fidx_dfit, th_c, b_c, delta_fit)
            gam_c, alp_c = _fit_posthoc_5param_calibration(lpc_fit64, delta_fit, dfit["bins"], yc_fit)

            # Evaluate strictly on disjoint dev_m5_val!
            delta_val = np.empty((len(yc_val), k_mid), dtype=np.float64)
            _run_parallel_chunks(_eval_sparse_fidx_delta_range, len(yc_val), fidx_dval, th_c, b_c, delta_val)
            logits_val = (1.0 + alp_c[dval["bins"]])[:, None] * lpc_val64 + gam_c * delta_val
            val_nll = _nll_from_logits(logits_val, yc_val)
            if n_oof >= 100_000:
                print(
                    f"[m5a] class lam={lam:.1e} nit={info['nit']} nfev={info['nfev']} "
                    f"gamma_c={gam_c:.4f} val_nll={val_nll:.5f} (base={base_c_nll:.5f}) "
                    f"in {time.perf_counter() - t_lam:.1f}s (elapsed={time.perf_counter() - t_m5a_c:.1f}s, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
            if val_nll < best_c_nll - 1e-6:
                best_c_nll = val_nll
                best_c_theta = th_c
                best_c_b = b_c
                best_c_cal = (gam_c, alp_c)
                best_c_info = {**info, "gamma_c": gam_c, "alpha_c_bin": alp_c.tolist(), "val_nll": val_nll}

        del fidx_oof, fidx_dfit, fidx_dval, prev_x

        if best_c_theta is not None and best_c_b is not None:
            self.use_class_sparse = True
            self.theta_c = best_c_theta
            self.b_c = best_c_b
            self.gamma_c, self.alpha_c_bin = best_c_cal
        else:
            self.use_class_sparse = False
            self.theta_c = np.zeros((n_fc, k_mid), dtype=np.float32)
            self.b_c = np.zeros(k_mid, dtype=np.float32)
            self.gamma_c = 1.0
            self.alpha_c_bin = np.zeros(4, dtype=np.float64)

        # ---- Sub-stage 1B: Full-OOF Within-Class Sparse Residual MaxEnt (Single Global Lambda) ----
        local_idx_map = np.ascontiguousarray(self.classes.mid_local_idx, dtype=np.int32)
        within_lams = sorted([float(x) for x in self.cfg.within_lambdas], reverse=True)
        n_wl = len(within_lams)

        base_w_nll_sum = 0.0
        tot_val_w = 0
        for c in range(k_mid):
            lp_vc = dval["within_lp"][c].astype(np.float64)
            if len(lp_vc) == 0:
                continue
            y_vc = local_idx_map[dval["y"][dval["within_pos"][c]]].astype(np.int64)
            base_w_nll_sum += _nll_from_logits(lp_vc, y_vc) * len(y_vc)
            tot_val_w += len(y_vc)
        base_w_nll = base_w_nll_sum / max(tot_val_w, 1)

        # Pre-fit per-class candidates across all within_lams in parallel across threads!
        per_lam_results: list[list[Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [None] * k_mid for _ in range(n_wl)
        ]
        per_lam_fit_deltas: list[list[Optional[np.ndarray]]] = [[None] * k_mid for _ in range(n_wl)]
        per_lam_val_deltas: list[list[Optional[np.ndarray]]] = [[None] * k_mid for _ in range(n_wl)]
        within_total_evals = 0

        def _fit_one_class(c: int) -> tuple[int, int]:
            members = self.classes.mid_members[c]
            mc = len(members)
            pos_oof = oof.within_pos_oof[c]
            if mc <= 1 or len(pos_oof) < 16:
                return c, 0
            fids_c = oof.all_fids[pos_oof]
            # Select top max_within_features_per_class strictly on OOF class tokens
            flat_k = fids_c[fids_c >= 0]
            if len(flat_k) == 0:
                return c, 0
            flat_k.sort()
            uk_c, uc_c = _rle_count_sorted_i64(flat_k, int(self.cfg.min_feat_count))
            if len(uk_c) == 0:
                return c, 0
            if len(uk_c) > int(self.cfg.max_within_features_per_class):
                sel = np.lexsort((uk_c, -uc_c))[: int(self.cfg.max_within_features_per_class)]
                uk_c = np.sort(uk_c[sel])
            uk_c = np.ascontiguousarray(uk_c, dtype=np.int64)
            n_fw_c = len(uk_c)

            fidx_c = _bsearch_i64_2d(fids_c, uk_c)
            y_oof_c = local_idx_map[oof.all_y[pos_oof]].astype(np.int32)
            lp_oof_c = oof.within_lp_oof[c]

            pos_fit_c = dfit["within_pos"][c]
            pos_val_c = dval["within_pos"][c]
            fidx_fit_c = _bsearch_i64_2d(dfit["fids"][pos_fit_c], uk_c) if len(pos_fit_c) > 0 else np.empty((0, 18), dtype=np.int32)
            fidx_val_c = _bsearch_i64_2d(dval["fids"][pos_val_c], uk_c) if len(pos_val_c) > 0 else np.empty((0, 18), dtype=np.int32)

            ev_c = 0
            x_warm: Optional[np.ndarray] = None
            for li, lam_w in enumerate(within_lams):
                th_w, b_w, info_w = _solve_sparse_fidx_lbfgs_nogil(
                    fidx_c,
                    lp_oof_c,
                    y_oof_c,
                    n_fw_c,
                    lam=lam_w,
                    max_iter=int(self.cfg.within_max_iter),
                    chunk_size=16_384,
                    x0=(x_warm if self.cfg.warm_start_lambdas else None),
                    use_threads=False,
                    maxcor=int(self.cfg.lbfgs_maxcor),
                )
                ev_c += int(info_w["nfev"])
                if self.cfg.warm_start_lambdas:
                    x_warm = np.concatenate([th_w.astype(np.float64).ravel(), b_w.astype(np.float64)])
                per_lam_results[li][c] = (uk_c, th_w, b_w)

                if len(pos_fit_c) > 0:
                    df_c = np.empty((len(pos_fit_c), mc), dtype=np.float64)
                    _eval_sparse_fidx_delta_range(0, len(pos_fit_c), fidx_fit_c, th_w, b_w, df_c)
                    per_lam_fit_deltas[li][c] = df_c
                if len(pos_val_c) > 0:
                    dv_c = np.empty((len(pos_val_c), mc), dtype=np.float64)
                    _eval_sparse_fidx_delta_range(0, len(pos_val_c), fidx_val_c, th_w, b_w, dv_c)
                    per_lam_val_deltas[li][c] = dv_c
            return c, ev_c

        n_thr = _get_worker_threads(12)
        if n_thr > 1:
            with ThreadPoolExecutor(max_workers=n_thr) as ex:
                for _c, ev_c in ex.map(_fit_one_class, range(k_mid)):
                    within_total_evals += ev_c
        else:
            for c in range(k_mid):
                _, ev_c = _fit_one_class(c)
                within_total_evals += ev_c

        # For each global within_lambda: fit ONE global 5-param calibration (gamma_w, alpha_w[0..3]) on dev_m5_fit,
        # then evaluate strictly on disjoint dev_m5_val!
        best_w_li: Optional[int] = None
        best_w_nll = base_w_nll
        best_w_cal = (1.0, np.zeros(4, dtype=np.float64))

        for li in range(n_wl):
            # Fit global 5-param calibration strictly across dev_m5_fit classes
            def _cal_within_obj(x5: np.ndarray) -> tuple[float, np.ndarray]:
                gw = float(x5[0])
                aw = x5[1:5]
                tot_n = 0
                nll_acc = 0.0
                gg = 0.0
                ga = np.zeros(4, dtype=np.float64)
                for c in range(k_mid):
                    pos_fc = dfit["within_pos"][c]
                    if len(pos_fc) == 0:
                        continue
                    lp_b = dfit["within_lp"][c].astype(np.float64)
                    dl = per_lam_fit_deltas[li][c]
                    b_fc = dfit["bins"][pos_fc].astype(np.int64)
                    y_fc = local_idx_map[dfit["y"][pos_fc]].astype(np.int64)
                    sc = 1.0 + aw[b_fc]
                    lg = sc[:, None] * lp_b if dl is None else sc[:, None] * lp_b + gw * dl
                    mx = lg.max(axis=1, keepdims=True)
                    ex = np.exp(lg - mx)
                    se = ex.sum(axis=1, keepdims=True)
                    p = ex / se
                    r_c = np.arange(len(y_fc), dtype=np.int64)
                    nll_acc += float((mx[:, 0] + np.log(se[:, 0]) - lg[r_c, y_fc]).sum())
                    p[r_c, y_fc] -= 1.0
                    if dl is not None:
                        gg += float(np.sum(p * dl))
                    dot_b = np.sum(p * lp_b, axis=1)
                    for bi in range(4):
                        mk = b_fc == bi
                        if np.any(mk):
                            ga[bi] += float(dot_b[mk].sum())
                    tot_n += len(y_fc)
                inv = 1.0 / float(max(tot_n, 1))
                reg = 1e-4
                loss = nll_acc * inv + 0.5 * reg * ((gw - 1.0) ** 2 + float(np.sum(aw * aw)))
                grad = np.array(
                    [
                        gg * inv + reg * (gw - 1.0),
                        ga[0] * inv + reg * aw[0],
                        ga[1] * inv + reg * aw[1],
                        ga[2] * inv + reg * aw[2],
                        ga[3] * inv + reg * aw[3],
                    ],
                    dtype=np.float64,
                )
                return loss, grad

            bounds_w = [(0.0, 2.0), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)]
            res_cal = scipy.optimize.minimize(
                _cal_within_obj,
                np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_w,
                options={"maxiter": 25, "ftol": 1e-8},
            )
            gw_li = float(res_cal.x[0])
            aw_li = np.ascontiguousarray(res_cal.x[1:5], dtype=np.float64)

            # Evaluate strictly on disjoint dev_m5_val!
            val_sum = 0.0
            for c in range(k_mid):
                pos_vc = dval["within_pos"][c]
                if len(pos_vc) == 0:
                    continue
                lp_b = dval["within_lp"][c].astype(np.float64)
                dl = per_lam_val_deltas[li][c]
                b_vc = dval["bins"][pos_vc].astype(np.int64)
                y_vc = local_idx_map[dval["y"][pos_vc]].astype(np.int64)
                sc = 1.0 + aw_li[b_vc]
                lg = sc[:, None] * lp_b if dl is None else sc[:, None] * lp_b + gw_li * dl
                val_sum += _nll_from_logits(lg, y_vc) * len(y_vc)
            w_val_nll = val_sum / max(tot_val_w, 1)
            if n_oof >= 100_000:
                print(
                    f"[m5a] within lam={within_lams[li]:.1e} gamma_w={gw_li:.4f} "
                    f"val_nll={w_val_nll:.5f} (base={base_w_nll:.5f}, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
            if w_val_nll < best_w_nll - 1e-6:
                best_w_nll = w_val_nll
                best_w_li = li
                best_w_cal = (gw_li, aw_li)

        # Pack winning global within_lambda into compact flat CSR via vectorized NumPy (zero Python tuple blowup!)
        self.b_w_local = np.zeros(self.vocab_size, dtype=np.float32)
        active_within_classes = 0
        if best_w_li is not None:
            self.use_within_sparse = True
            self.gamma_w, self.alpha_w_bin = best_w_cal
            winning = per_lam_results[best_w_li]
            fk_parts: list[np.ndarray] = []
            tok_parts: list[np.ndarray] = []
            val_parts: list[np.ndarray] = []
            # Prune tiny L2 noise entries (|w| <= 2e-3) & cap global within_nnz <= cfg.within_nnz_cap deterministically
            prune_eps = 2e-3 if oof.n_total > 200_000 else 1e-6
            for c in range(k_mid):
                item = winning[c]
                if item is None:
                    continue
                uk_c, th_w, b_w = item
                members = self.classes.mid_members[c]
                self.b_w_local[members] = b_w
                active_within_classes += 1
                nz_r, nz_col = np.nonzero(np.abs(th_w) > prune_eps)
                if len(nz_r) > 0:
                    fk_parts.append(uk_c[nz_r].astype(np.int64))
                    tok_parts.append(members[nz_col].astype(np.int32))
                    val_parts.append(th_w[nz_r, nz_col].astype(np.float32))
            if fk_parts:
                fk_all = np.concatenate(fk_parts)
                tok_all = np.concatenate(tok_parts)
                val_all = np.concatenate(val_parts)
                max_nnz = int(self.cfg.within_nnz_cap)
                if len(val_all) > max_nnz:
                    top_sel = np.lexsort((tok_all, fk_all, -np.abs(val_all)))[:max_nnz]
                    fk_all = fk_all[top_sel]
                    tok_all = tok_all[top_sel]
                    val_all = val_all[top_sel]
                ord_csr = np.lexsort((tok_all, fk_all))
                fk_sorted = fk_all[ord_csr]
                tok_sorted = tok_all[ord_csr]
                val_sorted = val_all[ord_csr]
                uniq_fks, counts_fks = np.unique(fk_sorted, return_counts=True)
                self.within_feat_keys = np.ascontiguousarray(uniq_fks, dtype=np.int64)
                indptr = np.zeros(len(uniq_fks) + 1, dtype=np.int64)
                indptr[1:] = np.cumsum(counts_fks)
                self.within_indptr = indptr
                self.within_indices = np.ascontiguousarray(tok_sorted, dtype=np.int32)
                self.within_data = np.ascontiguousarray(val_sorted, dtype=np.float32)
            else:
                self.within_feat_keys = np.empty(0, dtype=np.int64)
                self.within_indptr = np.zeros(1, dtype=np.int64)
                self.within_indices = np.empty(0, dtype=np.int32)
                self.within_data = np.empty(0, dtype=np.float32)
        else:
            self.use_within_sparse = False
            self.within_feat_keys = np.empty(0, dtype=np.int64)
            self.within_indptr = np.zeros(1, dtype=np.int64)
            self.within_indices = np.empty(0, dtype=np.int32)
            self.within_data = np.empty(0, dtype=np.float32)
            self.gamma_w = 1.0
            self.alpha_w_bin = np.zeros(4, dtype=np.float64)

        self.dev_m5_val_nll_base = float(base_c_nll + base_w_nll)
        self.dev_m5_val_nll_class = float(best_c_nll + base_w_nll)
        self.dev_m5_val_nll_final = float(best_c_nll + best_w_nll)
        self.fit_diagnostics = {
            "oof_n_folds": oof.n_folds,
            "oof_n_tokens": oof.n_total,
            "oof_base_nll": oof.oof_base_nll,
            "dev_m5_fit_tokens": int(dfit["total"]),
            "dev_m5_val_tokens": int(dval["total"]),
            "base_val_class_nll": float(base_c_nll),
            "best_val_class_nll": float(best_c_nll),
            "n_class_features": int(n_fc),
            "class_lbfgs": best_c_info,
            "use_class_sparse": self.use_class_sparse,
            "base_val_within_nll": float(base_w_nll),
            "best_val_within_nll": float(best_w_nll),
            "within_selected_lambda": (within_lams[best_w_li] if best_w_li is not None else None),
            "within_gamma_w": float(self.gamma_w),
            "within_alpha_w_bin": self.alpha_w_bin.tolist(),
            "within_active_classes": int(active_within_classes),
            "within_total_lbfgs_evals": int(within_total_evals),
            "within_nnz": int(len(self.within_data)),
            "use_within_sparse": self.use_within_sparse,
        }

    def apply_class_and_within_logprobs(
        self,
        p_base: np.ndarray,
        f_ids: np.ndarray,
        bins: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply calibrated M5a-FullOOF class + within-class residuals -> `(lpc_s1 (N, K_mid) fp64, lp_s1 (N, V) fp64)`."""
        p32 = np.ascontiguousarray(p_base, dtype=np.float32)
        f64 = np.ascontiguousarray(f_ids, dtype=np.int64)
        b8 = np.ascontiguousarray(bins, dtype=np.int8)
        n = p32.shape[0]
        lpc_out = np.empty((n, self.k_mid), dtype=np.float64)
        lp_out = np.empty((n, self.vocab_size), dtype=np.float64)
        if n == 0:
            return lpc_out, lp_out
        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        _run_parallel_chunks(
            _apply_m5a_oof_full_range,
            n,
            p32,
            f64,
            b8,
            tok_to_c,
            self.k_mid,
            self.use_class_sparse,
            self.class_feat_keys,
            self.theta_c,
            self.b_c,
            float(self.gamma_c),
            self.alpha_c_bin,
            self.use_within_sparse,
            self.within_feat_keys,
            self.within_indptr,
            self.within_indices,
            self.within_data,
            self.b_w_local,
            float(self.gamma_w),
            self.alpha_w_bin,
            lpc_out,
            lp_out,
        )
        return lpc_out, lp_out

    def apply_oof_cache_logprobs(
        self,
        lpc_oof_fp16: np.ndarray,
        within_lp_oof: list[np.ndarray],
        within_pos_oof: list[np.ndarray],
        fids_all: np.ndarray,
        bins_all: np.ndarray,
        boost_idx: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Apply trained M5a-FullOOF onto `OOFBaseCache` for `M5b` stage-0 initialization."""
        n_sub = len(boost_idx)
        k_mid = self.k_mid
        lpc_s1_sub = np.empty((n_sub, k_mid), dtype=np.float32)
        chunk_s = 65_536
        if self.use_class_sparse:
            for s0 in range(0, n_sub, chunk_s):
                s1 = min(n_sub, s0 + chunk_s)
                idx_c = boost_idx[s0:s1]
                mc_s = s1 - s0
                lpc_c = lpc_oof_fp16[idx_c].astype(np.float64)
                bins_c = bins_all[idx_c].astype(np.int64)
                fidx_c = _bsearch_i64_2d(fids_all[idx_c], self.class_feat_keys)
                delta_c = np.empty((mc_s, k_mid), dtype=np.float64)
                _run_parallel_chunks(
                    _eval_sparse_fidx_delta_range, mc_s, fidx_c, self.theta_c, self.b_c, delta_c
                )
                lg = (1.0 + self.alpha_c_bin[bins_c])[:, None] * lpc_c + float(self.gamma_c) * delta_c
                mx = lg.max(axis=1, keepdims=True)
                lpc_s1_sub[s0:s1] = (lg - (mx + np.log(np.exp(lg - mx).sum(axis=1, keepdims=True)))).astype(
                    np.float32
                )
        else:
            for s0 in range(0, n_sub, chunk_s):
                s1 = min(n_sub, s0 + chunk_s)
                lpc_s1_sub[s0:s1] = lpc_oof_fp16[boost_idx[s0:s1]].astype(np.float32)

        # Within-class calibrated log-probs for each class c on the boost_idx subset
        within_s1_sub: list[np.ndarray] = []
        for c in range(k_mid):
            pos_c = within_pos_oof[c]
            lp_c_full = within_lp_oof[c]
            members = self.classes.mid_members[c]
            mc = len(members)
            if len(pos_c) == 0 or mc == 0:
                within_s1_sub.append(np.empty((0, mc), dtype=np.float32))
                continue
            # Intersect sorted pos_c with sorted boost_idx
            loc_in_boost = np.searchsorted(boost_idx, pos_c)
            in_b = (loc_in_boost < n_sub) & (boost_idx[np.minimum(loc_in_boost, max(n_sub - 1, 0))] == pos_c)
            if not np.any(in_b):
                within_s1_sub.append(np.empty((0, mc), dtype=np.float32))
                continue
            lp_b = lp_c_full[in_b].astype(np.float64)
            pos_keep = pos_c[in_b]
            if self.use_within_sparse and mc > 1:
                b_keep = bins_all[pos_keep].astype(np.int64)
                fids_keep = fids_all[pos_keep]
                fidx_w = _bsearch_i64_2d(fids_keep, self.within_feat_keys)
                local_lookup = np.full(self.vocab_size, -1, dtype=np.int32)
                for li, tok in enumerate(members):
                    local_lookup[int(tok)] = li
                delta_w = np.empty((len(pos_keep), mc), dtype=np.float64)
                _run_parallel_chunks(
                    _apply_within_csr_delta_range,
                    len(pos_keep),
                    fidx_w,
                    self.within_indptr,
                    self.within_indices,
                    self.within_data,
                    local_lookup,
                    np.ascontiguousarray(self.b_w_local[members], dtype=np.float32),
                    delta_w,
                )
                lg_w = (1.0 + self.alpha_w_bin[b_keep])[:, None] * lp_b + float(self.gamma_w) * delta_w
                mx_w = lg_w.max(axis=1, keepdims=True)
                lp_s1_c = (lg_w - (mx_w + np.log(np.exp(lg_w - mx_w).sum(axis=1, keepdims=True)))).astype(np.float32)
            else:
                lp_s1_c = lp_b.astype(np.float32)
            within_s1_sub.append(lp_s1_c)

        return lpc_s1_sub, within_s1_sub

    # ---- Predictor Protocol ----

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base, ko, cl = self.base_s2b.predict_doc_components(arr)
        f_ids = extract_context_feature_ids_doc(arr, self.classes)
        bins = _compute_conf_bin(ko, cl)
        _, lp64 = self.apply_class_and_within_logprobs(p_base, f_ids, bins)
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(_exp_norm_lp_range, n, lp64, p_out)
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        self.base_s2b.reset_batch(batch_size)
        self._batch_size = int(batch_size)
        self._tok_hist = np.full((self._batch_size, self.cfg.hist_cap), -1, dtype=np.int32)
        self._pos = np.zeros(self._batch_size, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        assert self._tok_hist is not None and self._pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base, ko, cl = self.base_s2b.step_predict_components(idx.astype(np.int32))
        f_ids = extract_context_feature_ids_step(
            np.ascontiguousarray(self._tok_hist[idx], dtype=np.int32),
            np.ascontiguousarray(self._pos[idx], dtype=np.int32),
            self.classes,
        )
        bins = _compute_conf_bin(ko, cl)
        _, lp64 = self.apply_class_and_within_logprobs(p_base, f_ids, bins)
        p_out = np.empty((b_act, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(_exp_norm_lp_range, b_act, lp64, p_out)
        return p_out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self._tok_hist is not None and self._pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.base_s2b.step_observe_batch(idx.astype(np.int32), toks)
        if len(idx) > 0:
            _step_observe_hist_numba(idx, toks, self._tok_hist, self._pos)


# ---------------------------------------------------------------------------
# CausalContextFeatureExtractor (STRICTLY 0-ULP CPU fp64, D = 384/208 or 432/240)
# ---------------------------------------------------------------------------

_EMA_GAMMAS = np.array([0.75, 0.92, 0.985, 0.996], dtype=np.float64)


@numba.njit(nogil=True, cache=False)
def _m6_write_feats_row(
    out_row: np.ndarray,
    off: int,
    alpha: np.ndarray,       # (H,) fp64
    prev_alpha: np.ndarray,  # (H,) fp64
    surp4: np.ndarray,       # (4,) fp64
    u_top: np.ndarray,       # (H, d_m6_svd) fp64
) -> None:
    """Emit exact 0-ULP CPU `fp64` `M6_top` features: `d_m6_svd` projections + 4 belief + 4 surprise."""
    h_dim = alpha.shape[0]
    d_svd = u_top.shape[1]
    for j in range(d_svd):
        acc = 0.0
        for h in range(h_dim):
            acc += alpha[h] * u_top[h, j]
        out_row[off + j] = acc
    off += d_svd

    ent = 0.0
    l1 = 0.0
    t0 = -1.0
    t1 = -1.0
    t2 = -1.0
    t3 = -1.0
    t4 = -1.0
    for h in range(h_dim):
        ah = alpha[h]
        if ah > 1e-30:
            ent -= ah * math.log(ah)
        da = ah - prev_alpha[h]
        l1 += da if da >= 0.0 else -da
        if ah > t0:
            t4 = t3
            t3 = t2
            t2 = t1
            t1 = t0
            t0 = ah
        elif ah > t1:
            t4 = t3
            t3 = t2
            t2 = t1
            t1 = ah
        elif ah > t2:
            t4 = t3
            t3 = t2
            t2 = ah
        elif ah > t3:
            t4 = t3
            t3 = ah
        elif ah > t4:
            t4 = ah
    out_row[off + 0] = ent
    out_row[off + 1] = t0 if t0 > 0.0 else 0.0
    out_row[off + 2] = (
        (t0 if t0 > 0.0 else 0.0)
        + (t1 if t1 > 0.0 else 0.0)
        + (t2 if t2 > 0.0 else 0.0)
        + (t3 if t3 > 0.0 else 0.0)
        + (t4 if t4 > 0.0 else 0.0)
    )
    out_row[off + 3] = l1
    off += 4
    out_row[off + 0] = surp4[0]
    out_row[off + 1] = surp4[1]
    out_row[off + 2] = surp4[2]
    out_row[off + 3] = surp4[3]


@numba.njit(nogil=True, cache=False)
def _m6_advance_one_step(
    tok: int,
    alpha: np.ndarray,
    prev_alpha: np.ndarray,
    surp4: np.ndarray,
    m6_t: np.ndarray,        # (H, H) fp64
    m6_e_t: np.ndarray,      # (V, H) fp64
    tmp_hat: np.ndarray,     # (H,) fp64 scratch
    tmp_next: np.ndarray,    # (H,) fp64 scratch
) -> None:
    """Single canonical row-independent CPU `fp64` HMM filter step (0.0 ULP doc == stream!)."""
    h_dim = alpha.shape[0]
    c_t = 0.0
    for h in range(h_dim):
        u = alpha[h] * m6_e_t[tok, h]
        tmp_hat[h] = u
        c_t += u
    c_safe = c_t if c_t > 1e-300 else 1e-300
    surp = -math.log(c_safe)
    surp4[1] = surp4[0]
    surp4[0] = surp
    surp4[2] = 0.9 * surp4[2] + 0.1 * surp
    surp4[3] = 0.98 * surp4[3] + 0.02 * surp
    inv_c = 1.0 / c_safe
    for h in range(h_dim):
        prev_alpha[h] = alpha[h]
        tmp_hat[h] *= inv_c
        tmp_next[h] = 0.0
    # Row-contiguous inner loop: AVX2/AVX-512 vectorized with fixed i = 0..H-1 accumulation order!
    for i in range(h_dim):
        ah_i = tmp_hat[i]
        for j in range(h_dim):
            tmp_next[j] += ah_i * m6_t[i, j]
    for j in range(h_dim):
        alpha[j] = tmp_next[j]


@numba.njit(nogil=True, cache=False)
def _m6_doc_scan_numba(
    doc: np.ndarray,
    m6_pi: np.ndarray,
    m6_t: np.ndarray,
    m6_e_t: np.ndarray,
    u_top: np.ndarray,
    out_m6: np.ndarray,      # (N, d_m6_svd + 8) fp64
) -> None:
    """Strictly causal CPU `fp64` `M6_top` feature scan across one document."""
    n = doc.shape[0]
    h_dim = m6_pi.shape[0]
    alpha = m6_pi.copy()
    prev_alpha = m6_pi.copy()
    surp4 = np.zeros(4, dtype=np.float64)
    tmp_hat = np.empty(h_dim, dtype=np.float64)
    tmp_next = np.empty(h_dim, dtype=np.float64)
    for t in range(n):
        _m6_write_feats_row(out_m6[t], 0, alpha, prev_alpha, surp4, u_top)
        _m6_advance_one_step(int(doc[t]), alpha, prev_alpha, surp4, m6_t, m6_e_t, tmp_hat, tmp_next)


@numba.njit(nogil=True, cache=False)
def _m6_step_observe_range(
    lo: int,
    hi: int,
    idx_np: np.ndarray,
    toks_np: np.ndarray,
    m6_alpha: np.ndarray,       # (B, H) fp64
    m6_prev_alpha: np.ndarray,  # (B, H) fp64
    m6_surp: np.ndarray,        # (B, 4) fp64
    m6_t: np.ndarray,
    m6_e_t: np.ndarray,
) -> None:
    h_dim = m6_alpha.shape[1]
    tmp_hat = np.empty(h_dim, dtype=np.float64)
    tmp_next = np.empty(h_dim, dtype=np.float64)
    for bi in range(lo, hi):
        slot = int(idx_np[bi])
        _m6_advance_one_step(
            int(toks_np[bi]),
            m6_alpha[slot],
            m6_prev_alpha[slot],
            m6_surp[slot],
            m6_t,
            m6_e_t,
            tmp_hat,
            tmp_next,
        )


@numba.njit(nogil=True, cache=False)
def _fill_ctx_row_common(
    out_row: np.ndarray,
    d_emb: int,
    d_attn: int,
    t_pos: int,
    w_hist_desc: np.ndarray,     # w_{t-1}, w_{t-2}, ... up to count = min(t_pos, ctx_len)
    hist_cnt: int,
    ema_state: np.ndarray,       # (4, d_emb) fp64
    e_w: np.ndarray,             # (V, d_emb) fp64
    u_attn: np.ndarray,          # (V, d_attn) fp64
    v_attn: np.ndarray,          # (V, d_attn) fp64
    idf_tok: np.ndarray,         # (V,) fp64
    expert_stats_row: np.ndarray,# (12,) fp64
    kn_ord: int,
    cache_l: int,
    ctx_len: int,
    use_m6: bool,
    m6_feats_row: np.ndarray,    # (d_m6_svd + 8,) fp64 or (0,)
    use_rep: bool,
) -> None:
    """Single canonical strictly-causal CPU fp64 feature row builder (0.0 ULP batch == stream!).

    `w_hist_desc[k] == w_{t - 1 - k}` for `k = 0..hist_cnt - 1`.
    Attention iterates `age = 1..hist_cnt - 1` (`s = t - 1 - age <= t - 2`, `s + 1 <= t - 1`)
    in IDENTICAL descending-recency order in both doc pass and streaming ring buffer!
    """
    # 1. Order-preserving local embeddings w_{t-1..t-4} (4 * d_emb)
    off = 0
    for lag in range(4):
        if lag < hist_cnt:
            wk = w_hist_desc[lag]
            for d in range(d_emb):
                out_row[off + d] = e_w[wk, d]
        else:
            for d in range(d_emb):
                out_row[off + d] = 0.0
        off += d_emb

    # 2. Multi-timescale causal EMAs (4 * d_emb)
    for g in range(4):
        for d in range(d_emb):
            out_row[off + d] = ema_state[g, d]
        off += d_emb

    # 3. 4 Frozen-SVD Content-Addressed Causal Attention Heads (s in [max(0, t-ctx_len), t-2])
    # Strictly empty / zeros for t <= 1 (hist_cnt <= 1)!
    h0_off = off
    h1_off = off + d_attn
    h2_off = off + 2 * d_attn
    h3_off = off + 3 * d_attn
    for d in range(4 * d_attn):
        out_row[off + d] = 0.0

    if hist_cnt >= 2:
        w_m1 = w_hist_desc[0]
        has_m2 = hist_cnt >= 2
        w_m2 = w_hist_desc[1] if has_m2 else -1
        # Exact causal positions: age = 1 .. hist_cnt - 1 => s = t - 1 - age in [max(0, t-ctx_len), t-2]
        # Notice w_s = w_hist_desc[age], w_{s+1} = w_hist_desc[age - 1], w_{s-1} = w_hist_desc[age + 1]
        n_s = hist_cnt - 1
        sc0 = np.empty(n_s, dtype=np.float64)
        sc1 = np.empty(n_s, dtype=np.float64)
        sc2 = np.empty(n_s, dtype=np.float64)
        sc3 = np.empty(n_s, dtype=np.float64)
        mx0 = -1e300
        mx1 = -1e300
        mx2 = -1e300
        mx3 = -1e300

        q1 = np.empty(d_attn, dtype=np.float64)
        if w_m2 >= 0:
            for d in range(d_attn):
                q1[d] = 0.7 * u_attn[w_m1, d] + 0.3 * u_attn[w_m2, d]
        else:
            for d in range(d_attn):
                q1[d] = u_attn[w_m1, d]

        for idx_a in range(n_s):
            age = idx_a + 1
            ws = w_hist_desc[age]
            wsp1 = w_hist_desc[age - 1]
            wsm1 = w_hist_desc[age + 1] if (age + 1 < hist_cnt) else -1

            dot_uu = 0.0
            dot_uv = 0.0
            dot_bg = 0.0
            if wsm1 >= 0:
                for d in range(d_attn):
                    u_m1 = u_attn[w_m1, d]
                    u_s = u_attn[ws, d]
                    dot_uu += u_m1 * u_s
                    dot_uv += u_m1 * v_attn[ws, d]
                    dot_bg += q1[d] * (0.7 * u_s + 0.3 * u_attn[wsm1, d])
            else:
                for d in range(d_attn):
                    u_m1 = u_attn[w_m1, d]
                    u_s = u_attn[ws, d]
                    dot_uu += u_m1 * u_s
                    dot_uv += u_m1 * v_attn[ws, d]
                    dot_bg += q1[d] * u_s

            a0 = dot_uu * 4.0
            a1 = dot_bg * 4.0
            a2 = dot_uv * (1.0 / 0.30)
            a3 = dot_uu * (1.0 / 0.35) + 1.5 * idf_tok[ws] + 1.0 * idf_tok[wsp1]
            sc0[idx_a] = a0
            sc1[idx_a] = a1
            sc2[idx_a] = a2
            sc3[idx_a] = a3
            if a0 > mx0:
                mx0 = a0
            if a1 > mx1:
                mx1 = a1
            if a2 > mx2:
                mx2 = a2
            if a3 > mx3:
                mx3 = a3

        se0 = 0.0
        se1 = 0.0
        se2 = 0.0
        se3 = 0.0
        for idx_a in range(n_s):
            w0 = math.exp(sc0[idx_a] - mx0)
            w1 = math.exp(sc1[idx_a] - mx1)
            w2 = math.exp(sc2[idx_a] - mx2)
            w3 = math.exp(sc3[idx_a] - mx3)
            sc0[idx_a] = w0
            sc1[idx_a] = w1
            sc2[idx_a] = w2
            sc3[idx_a] = w3
            se0 += w0
            se1 += w1
            se2 += w2
            se3 += w3
        inv0 = 1.0 / se0
        inv1 = 1.0 / se1
        inv2 = 1.0 / se2
        inv3 = 1.0 / se3

        for idx_a in range(n_s):
            age = idx_a + 1
            ws = w_hist_desc[age]
            wsp1 = w_hist_desc[age - 1]
            p0 = sc0[idx_a] * inv0
            p1 = sc1[idx_a] * inv1
            p2 = sc2[idx_a] * inv2
            p3 = sc3[idx_a] * inv3
            for d in range(d_attn):
                vp1 = v_attn[wsp1, d]
                out_row[h0_off + d] += p0 * vp1
                out_row[h1_off + d] += p1 * vp1
                out_row[h2_off + d] += p2 * u_attn[ws, d]
                out_row[h3_off + d] += p3 * vp1

    off += 4 * d_attn

    # 4. 12 `s2b` strictly fp64 expert_stats
    for j in range(12):
        out_row[off + j] = expert_stats_row[j]
    off += 12

    # 5. 20 discrete context geometry features (7 kn_order + 6 cache_len + 6 doc_pos + 1 log1p(doc_pos))
    for j in range(20):
        out_row[off + j] = 0.0
    ko_b = kn_ord if kn_ord <= 6 else 6
    if ko_b < 0:
        ko_b = 0
    out_row[off + ko_b] = 1.0

    if cache_l <= 0:
        cl_b = 0
    elif cache_l == 1:
        cl_b = 1
    elif cache_l == 2:
        cl_b = 2
    elif cache_l <= 4:
        cl_b = 3
    elif cache_l <= 8:
        cl_b = 4
    else:
        cl_b = 5
    out_row[off + 7 + cl_b] = 1.0

    if t_pos == 0:
        dp_b = 0
    elif t_pos <= 3:
        dp_b = 1
    elif t_pos <= 15:
        dp_b = 2
    elif t_pos <= 63:
        dp_b = 3
    elif t_pos <= 255:
        dp_b = 4
    else:
        dp_b = 5
    out_row[off + 13 + dp_b] = 1.0
    out_row[off + 19] = math.log1p(float(t_pos)) * 0.1
    off += 20

    # 6. Optional M6_top sticky macro-topic HMM features (d_m6_svd + 8 dims, strictly CPU fp64!)
    if use_m6:
        m6_len = m6_feats_row.shape[0]
        for j in range(m6_len):
            out_row[off + j] = m6_feats_row[j]
        off += m6_len

    # 7. Optional +16 strictly causal repetition & context features (CPU fp64, 0.0 ULP!)
    if use_rep:
        # (1-2) log1p(cnt) & log1p(dist) of w_{t-1} in w_{t-ctx..t-2}
        # (3-4) log1p(cnt) & log1p(dist) of bigram (w_{t-2}, w_{t-1}) in ctx
        cnt_u = 0
        dist_u = ctx_len + 1
        cnt_b = 0
        dist_b = ctx_len + 1
        if hist_cnt >= 2:
            w_m1 = w_hist_desc[0]
            w_m2 = w_hist_desc[1]
            for k in range(1, hist_cnt):
                if w_hist_desc[k] == w_m1:
                    cnt_u += 1
                    if dist_u > ctx_len:
                        dist_u = k
                    if k + 1 < hist_cnt and w_hist_desc[k + 1] == w_m2:
                        cnt_b += 1
                        if dist_b > ctx_len:
                            dist_b = k
        out_row[off + 0] = math.log1p(float(cnt_u))
        out_row[off + 1] = math.log1p(float(dist_u))
        out_row[off + 2] = math.log1p(float(cnt_b))
        out_row[off + 3] = math.log1p(float(dist_b))

        # (5-8) idf_tok[w_{t-1..t-4}]
        for lag in range(4):
            out_row[off + 4 + lag] = idf_tok[w_hist_desc[lag]] if lag < hist_cnt else 0.0

        # (9-12) cosine similarity of E_w[w_{t-1}] with all 4 causal EMA states
        if hist_cnt >= 1:
            w_m1 = w_hist_desc[0]
            ne2 = 0.0
            for d in range(d_emb):
                ev = e_w[w_m1, d]
                ne2 += ev * ev
            ne = math.sqrt(ne2)
            for g in range(4):
                dot_g = 0.0
                nm2 = 0.0
                for d in range(d_emb):
                    mv = ema_state[g, d]
                    dot_g += e_w[w_m1, d] * mv
                    nm2 += mv * mv
                nm = math.sqrt(nm2)
                if ne > 1e-12 and nm > 1e-12:
                    out_row[off + 8 + g] = dot_g / (ne * nm)
                else:
                    out_row[off + 8 + g] = 0.0
        else:
            for g in range(4):
                out_row[off + 8 + g] = 0.0

        # (13-14) local type-token ratio over ctx=64 and ctx=512 (exact O(W) open-addressed table)
        if hist_cnt > 0:
            m512 = hist_cnt if hist_cnt < 512 else 512
            m64 = hist_cnt if hist_cnt < 64 else 64
            htab = np.full(1024, -1, dtype=np.int32)
            uniq = 0
            u64 = 0
            for k in range(m512):
                wk = w_hist_desc[k]
                hslot = int((np.int64(wk) * np.int64(2654435761)) & np.int64(1023))
                while True:
                    cur_k = htab[hslot]
                    if cur_k == -1:
                        htab[hslot] = wk
                        uniq += 1
                        break
                    if cur_k == wk:
                        break
                    hslot = (hslot + 1) & 1023
                if k == m64 - 1:
                    u64 = uniq
            out_row[off + 12] = float(u64) / float(m64)
            out_row[off + 13] = float(uniq) / float(m512)
        else:
            out_row[off + 12] = 0.0
            out_row[off + 13] = 0.0

        # (15-16) exact burst flags float(w_{t-1} == w_{t-2}) and float(w_{t-1} == w_{t-3})
        out_row[off + 14] = 1.0 if (hist_cnt >= 2 and w_hist_desc[0] == w_hist_desc[1]) else 0.0
        out_row[off + 15] = 1.0 if (hist_cnt >= 3 and w_hist_desc[0] == w_hist_desc[2]) else 0.0


@numba.njit(nogil=True, cache=False)
def _ema_update_single_doc_numba(
    doc: np.ndarray,
    e_w: np.ndarray,
    gammas: np.ndarray,
    out_ema: np.ndarray,
) -> None:
    """Strictly causal fp64 EMA scan with exact 256-step periodic rescale (0.0 ULP match with streaming!)."""
    n = doc.shape[0]
    d_emb = e_w.shape[1]
    state = np.zeros((4, d_emb), dtype=np.float64)
    scale = np.ones(4, dtype=np.float64)
    for t in range(n):
        for g in range(4):
            sc = scale[g]
            for d in range(d_emb):
                out_ema[t, g, d] = state[g, d] * sc
        tok = int(doc[t])
        # Update unscaled state & rescale every 256 tokens (identical trigger in doc & stream!)
        for g in range(4):
            gm = gammas[g]
            om = 1.0 - gm
            scale[g] *= gm
            inv_sc = 1.0 / scale[g]
            for d in range(d_emb):
                state[g, d] = state[g, d] + (om * inv_sc) * e_w[tok, d]
        if ((t + 1) & 255) == 0:
            for g in range(4):
                sc = scale[g]
                for d in range(d_emb):
                    state[g, d] *= sc
                scale[g] = 1.0


@numba.njit(nogil=True, cache=False)
def _extract_doc_ctx_rows_range(
    lo: int,
    hi: int,
    doc: np.ndarray,
    ema_doc: np.ndarray,
    kn_order: np.ndarray,
    cache_len: np.ndarray,
    expert_stats: np.ndarray,
    e_w: np.ndarray,
    u_attn: np.ndarray,
    v_attn: np.ndarray,
    idf_tok: np.ndarray,
    ctx_len: int,
    use_m6: bool,
    m6_feats_doc: np.ndarray,    # (N, d_m6_tot) fp64 or (N, 0)
    use_rep: bool,
    out_x: np.ndarray,
) -> None:
    d_emb = e_w.shape[1]
    d_attn = u_attn.shape[1]
    w_desc = np.empty(ctx_len, dtype=np.int32)
    for t in range(lo, hi):
        cnt = t if t < ctx_len else ctx_len
        for k in range(cnt):
            w_desc[k] = doc[t - 1 - k]
        _fill_ctx_row_common(
            out_x[t],
            d_emb,
            d_attn,
            t,
            w_desc,
            cnt,
            ema_doc[t],
            e_w,
            u_attn,
            v_attn,
            idf_tok,
            expert_stats[t],
            int(kn_order[t]),
            int(cache_len[t]),
            ctx_len,
            use_m6,
            m6_feats_doc[t],
            use_rep,
        )


@numba.njit(nogil=True, cache=False)
def _extract_step_ctx_rows_range(
    lo: int,
    hi: int,
    idx_np: np.ndarray,
    ring_buf: np.ndarray,         # (B, ctx_len) int32
    ring_head: np.ndarray,        # (B,) int32 (next write slot)
    pos_arr: np.ndarray,          # (B,) int32
    ema_state: np.ndarray,        # (B, 4, d_emb) fp64
    ema_scale: np.ndarray,        # (B, 4) fp64
    kn_order: np.ndarray,
    cache_len: np.ndarray,
    expert_stats: np.ndarray,
    e_w: np.ndarray,
    u_attn: np.ndarray,
    v_attn: np.ndarray,
    idf_tok: np.ndarray,
    ctx_len: int,
    use_m6: bool,
    m6_alpha: np.ndarray,         # (B, H) fp64 or (0, 0)
    m6_prev_alpha: np.ndarray,    # (B, H) fp64 or (0, 0)
    m6_surp: np.ndarray,          # (B, 4) fp64 or (0, 0)
    m6_u_top: np.ndarray,         # (H, d_m6_svd) fp64 or (0, 0)
    use_rep: bool,
    out_x: np.ndarray,
) -> None:
    d_emb = e_w.shape[1]
    d_attn = u_attn.shape[1]
    w_desc = np.empty(ctx_len, dtype=np.int32)
    ema_row = np.empty((4, d_emb), dtype=np.float64)
    m6_len = (m6_u_top.shape[1] + 8) if use_m6 else 0
    m6_row = np.empty(m6_len, dtype=np.float64)
    for bi in range(lo, hi):
        slot = int(idx_np[bi])
        t_pos = int(pos_arr[slot])
        cnt = t_pos if t_pos < ctx_len else ctx_len
        hd = int(ring_head[slot])
        for k in range(cnt):
            rp = hd - 1 - k
            if rp < 0:
                rp += ctx_len
            w_desc[k] = ring_buf[slot, rp]
        for g in range(4):
            sc = ema_scale[slot, g]
            for d in range(d_emb):
                ema_row[g, d] = ema_state[slot, g, d] * sc
        if use_m6:
            _m6_write_feats_row(
                m6_row, 0, m6_alpha[slot], m6_prev_alpha[slot], m6_surp[slot], m6_u_top
            )
        _fill_ctx_row_common(
            out_x[bi],
            d_emb,
            d_attn,
            t_pos,
            w_desc,
            cnt,
            ema_row,
            e_w,
            u_attn,
            v_attn,
            idf_tok,
            expert_stats[bi],
            int(kn_order[bi]),
            int(cache_len[bi]),
            ctx_len,
            use_m6,
            m6_row,
            use_rep,
        )


@numba.njit(nogil=True, cache=False)
def _step_observe_ctx_numba(
    idx_np: np.ndarray,
    toks_np: np.ndarray,
    ring_buf: np.ndarray,
    ring_head: np.ndarray,
    pos_arr: np.ndarray,
    ema_state: np.ndarray,
    ema_scale: np.ndarray,
    e_w: np.ndarray,
    gammas: np.ndarray,
) -> None:
    ctx_len = ring_buf.shape[1]
    d_emb = e_w.shape[1]
    for i in range(idx_np.shape[0]):
        slot = int(idx_np[i])
        tok = int(toks_np[i])
        hd = int(ring_head[slot])
        ring_buf[slot, hd] = tok
        hd += 1
        if hd >= ctx_len:
            hd = 0
        ring_head[slot] = hd
        t_new = int(pos_arr[slot]) + 1
        pos_arr[slot] = t_new

        for g in range(4):
            gm = gammas[g]
            om = 1.0 - gm
            ema_scale[slot, g] *= gm
            inv_sc = 1.0 / ema_scale[slot, g]
            for d in range(d_emb):
                ema_state[slot, g, d] = ema_state[slot, g, d] + (om * inv_sc) * e_w[tok, d]
        if (t_new & 255) == 0:
            for g in range(4):
                sc = ema_scale[slot, g]
                for d in range(d_emb):
                    ema_state[slot, g, d] *= sc
                ema_scale[slot, g] = 1.0


class CausalContextFeatureExtractor:
    """Strictly 0-ULP CPU `fp64` causal `ctx=512` context feature extractor (`D = 384/208` or `432/240`).

    Fitted strictly on `fit_docs` ONLY (directional SPPMI-SVD + doc IDF + optional `M6_top`
    sticky macro-topic HMM; zero dev/gate touch).
    """

    def __init__(self, cfg: OOFLogitBoostConfig) -> None:
        self.cfg = cfg
        self.vocab_size: int = 0
        self.d_emb: int = int(cfg.d_emb)
        self.d_attn: int = int(cfg.d_attn)
        self.ctx_len: int = int(cfg.ctx_len)
        self.use_m6_top: bool = bool(cfg.use_m6_top_features)
        self.d_m6_svd: int = int(cfg.d_m6_svd) if self.use_m6_top else 0
        self.use_rep: bool = bool(cfg.use_rep_features)
        self.feature_dim: int = int(cfg.feature_dim)

        self.E_w: np.ndarray = np.empty((0, self.d_emb), dtype=np.float64)
        self.U_attn: np.ndarray = np.empty((0, self.d_attn), dtype=np.float64)
        self.V_attn: np.ndarray = np.empty((0, self.d_attn), dtype=np.float64)
        self.idf_tok: np.ndarray = np.empty(0, dtype=np.float64)

        # Optional frozen M6_top CPU fp64 matrices (~34 MB at H=256, V=16384)
        self.m6_pi: np.ndarray = np.empty(0, dtype=np.float64)
        self.m6_T: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.m6_E_T: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.m6_U_top: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.m6_top_diagnostics: dict[str, Any] = {}

        # Streaming state
        self._ring_buf: Optional[np.ndarray] = None
        self._ring_head: Optional[np.ndarray] = None
        self._pos: Optional[np.ndarray] = None
        self._ema_state: Optional[np.ndarray] = None
        self._ema_scale: Optional[np.ndarray] = None
        self._m6_alpha: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._m6_prev_alpha: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._m6_surp: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, fit_docs: Sequence[np.ndarray], vocab_size: int) -> None:
        """Fit directional lags 1..4 SPPMI-SVD embeddings + IDF (+ optional M6_top) strictly on `fit_docs` ONLY."""
        configure_determinism(self.cfg.seed)
        v = int(vocab_size)
        self.vocab_size = v
        docs = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs if len(d) > 0]
        n_docs = len(docs)

        # 1. Exact doc-frequency IDF + directional lag 1..4 co-occurrence CSR (strictly fit_docs!)
        df = np.zeros(v, dtype=np.float64)
        uni = np.zeros(v, dtype=np.float64)
        rows_l: list[np.ndarray] = []
        cols_l: list[np.ndarray] = []
        vals_l: list[np.ndarray] = []
        lag_weights = (1.0, 0.5, 0.33, 0.25)

        for d in docs:
            if len(d) == 0:
                continue
            uni += np.bincount(d, minlength=v)
            df[np.unique(d)] += 1.0
            for lag_i, lw in enumerate(lag_weights, start=1):
                if len(d) > lag_i:
                    rows_l.append(d[:-lag_i])
                    cols_l.append(d[lag_i:])
                    vals_l.append(np.full(len(d) - lag_i, lw, dtype=np.float32))

        idf_raw = np.log((float(n_docs) + 1.0) / (df + 1.0))
        idf_max = float(max(idf_raw.max(), 1e-8)) if v > 0 else 1.0
        self.idf_tok = np.ascontiguousarray(idf_raw / idf_max, dtype=np.float64)

        if rows_l:
            r_all = np.concatenate(rows_l)
            c_all = np.concatenate(cols_l)
            v_all = np.concatenate(vals_l)
            C = sp.csr_matrix((v_all, (r_all, c_all)), shape=(v, v), dtype=np.float64)
            C.sum_duplicates()
        else:
            C = sp.csr_matrix((v, v), dtype=np.float64)

        row_s = np.asarray(C.sum(axis=1)).ravel()
        col_s = np.asarray(C.sum(axis=0)).ravel()
        tot = max(float(row_s.sum()), 1.0)
        coo = C.tocoo()
        denom = np.maximum(row_s[coo.row] * col_s[coo.col], 1e-12)
        sppmi = np.log(np.maximum((coo.data * tot) / denom, 1e-12)) - math.log(2.0)
        pm = sppmi > 0.0
        M = sp.csr_matrix(
            (sppmi[pm].astype(np.float32), (coo.row[pm], coo.col[pm])),
            shape=(v, v),
            dtype=np.float32,
        )

        # Deterministic randomized SVD (rank = max(d_emb, d_attn))
        r_req = max(self.d_emb, self.d_attn)
        r_eff = min(r_req, v)
        if r_eff > 0 and M.nnz > 0:
            k_ov = min(r_eff + 16, v)
            rng = np.random.default_rng(self.cfg.seed + 17)
            omega = rng.standard_normal((v, k_ov)).astype(np.float32)
            M_T = M.T.tocsr()
            Q, _ = np.linalg.qr(np.ascontiguousarray(M @ omega, dtype=np.float32), mode="reduced")
            for _ in range(2):
                Qz, _ = np.linalg.qr(np.ascontiguousarray(M_T @ Q, dtype=np.float32), mode="reduced")
                Q, _ = np.linalg.qr(np.ascontiguousarray(M @ Qz, dtype=np.float32), mode="reduced")
            B = np.ascontiguousarray((M_T @ Q).T, dtype=np.float32)
            Ub, S, Vh = np.linalg.svd(B, full_matrices=False)
            U_raw = (Q @ Ub[:, :r_eff]).astype(np.float64)
            V_raw = Vh[:r_eff, :].T.astype(np.float64)
            S_raw = np.maximum(S[:r_eff].astype(np.float64), 0.0)
            V_fix = _canonical_sign_np(V_raw.astype(np.float32)).astype(np.float64)
            for j in range(r_eff):
                if float(np.dot(V_raw[:, j], V_fix[:, j])) < 0.0:
                    U_raw[:, j] = -U_raw[:, j]
            V_raw = V_fix
            sq_s = np.sqrt(S_raw)
            U_full = np.zeros((v, r_req), dtype=np.float64)
            V_full = np.zeros((v, r_req), dtype=np.float64)
            U_full[:, :r_eff] = U_raw * sq_s[None, :]
            V_full[:, :r_eff] = V_raw * sq_s[None, :]
        else:
            U_full = np.zeros((v, r_req), dtype=np.float64)
            V_full = np.zeros((v, r_req), dtype=np.float64)

        def _row_l2_norm(mat: np.ndarray) -> np.ndarray:
            nrm = np.sqrt(np.sum(mat * mat, axis=1, keepdims=True))
            return np.ascontiguousarray(np.where(nrm > 1e-12, mat / np.maximum(nrm, 1e-12), 0.0), dtype=np.float64)

        self.E_w = _row_l2_norm(0.5 * (U_full[:, : self.d_emb] + V_full[:, : self.d_emb]))
        self.U_attn = _row_l2_norm(U_full[:, : self.d_attn])
        self.V_attn = _row_l2_norm(V_full[:, : self.d_attn])

        # 2. Optional M6_top Sticky Macro-Topic HMM (strictly on fit_docs ONLY; read-only reuse of hmm_em.py!)
        if self.use_m6_top:
            from .hmm_em import HMMEmConfig, StickyTopicHMMEMPredictor

            t_m6 = time.perf_counter()
            hmm_cfg = (
                HMMEmConfig.smoke(device=self.cfg.device)
                if self.cfg.m6_top_smoke
                else HMMEmConfig.full(device=self.cfg.device)
            )
            m6_top = StickyTopicHMMEMPredictor(cfg=hmm_cfg, name="m6_top_ctx")
            m6_top.fit(docs, [], v)
            assert m6_top._pi_f64 is not None and m6_top._T_f64 is not None and m6_top._E_f64 is not None and m6_top._E_T_f64 is not None

            self.m6_pi = np.ascontiguousarray(m6_top._pi_f64.detach().cpu().numpy(), dtype=np.float64)
            self.m6_T = np.ascontiguousarray(m6_top._T_f64.detach().cpu().numpy(), dtype=np.float64)
            self.m6_E_T = np.ascontiguousarray(m6_top._E_T_f64.detach().cpu().numpy(), dtype=np.float64)
            e_f64 = np.ascontiguousarray(m6_top._E_f64.detach().cpu().numpy(), dtype=np.float64)

            h_dim = int(self.m6_pi.shape[0])
            d_svd = int(self.d_m6_svd)
            u_top = np.zeros((h_dim, d_svd), dtype=np.float64)
            if d_svd > 0 and e_f64.size > 0:
                u_e, _s_e, _vh_e = np.linalg.svd(e_f64, full_matrices=False)
                r_take = min(d_svd, int(u_e.shape[1]))
                for j in range(r_take):
                    col = u_e[:, j]
                    idx_max = int(np.argmax(np.abs(col)))
                    u_top[:, j] = -col if col[idx_max] < 0.0 else col
            self.m6_U_top = np.ascontiguousarray(u_top, dtype=np.float64)

            elbo_hist = list(m6_top.elbo_history)
            em_mono = all(
                elbo_hist[i + 1] >= elbo_hist[i] - 1e-2 for i in range(len(elbo_hist) - 1)
            ) if len(elbo_hist) > 1 else True
            m6_secs = time.perf_counter() - t_m6
            self.m6_top_diagnostics = {
                "h_top": h_dim,
                "d_m6_svd": d_svd,
                "em_iters": len(elbo_hist),
                "elbo_first": (float(elbo_hist[0]) if elbo_hist else None),
                "elbo_last": (float(elbo_hist[-1]) if elbo_hist else None),
                "em_monotonic": bool(em_mono),
                "fit_secs": round(m6_secs, 3),
            }
            del m6_top, e_f64
            if self.cfg.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            if sum(len(d) for d in docs) >= 100_000:
                print(
                    f"[m5b] fitted M6_top (H={h_dim}, d_svd={d_svd}, mono={em_mono}) in {m6_secs:.1f}s "
                    f"(rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )

    def extract_doc_features(
        self,
        doc_tokens: np.ndarray,
        kn_order: np.ndarray,
        cache_len: np.ndarray,
        expert_stats: np.ndarray,
    ) -> np.ndarray:
        """Compute strictly causal CPU `fp64` features `(len(doc), D)` (0.0 ULP batch == stream!)."""
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        out = np.empty((n, self.feature_dim), dtype=np.float64)
        if n == 0:
            return out
        ema_doc = np.empty((n, 4, self.d_emb), dtype=np.float64)
        _ema_update_single_doc_numba(arr, self.E_w, _EMA_GAMMAS, ema_doc)
        if self.use_m6_top:
            m6_doc = np.empty((n, self.d_m6_svd + 8), dtype=np.float64)
            _m6_doc_scan_numba(arr, self.m6_pi, self.m6_T, self.m6_E_T, self.m6_U_top, m6_doc)
        else:
            m6_doc = np.empty((n, 0), dtype=np.float64)
        _run_parallel_chunks(
            _extract_doc_ctx_rows_range,
            n,
            arr,
            ema_doc,
            np.ascontiguousarray(kn_order, dtype=np.int8),
            np.ascontiguousarray(cache_len, dtype=np.int16),
            np.ascontiguousarray(expert_stats, dtype=np.float64),
            self.E_w,
            self.U_attn,
            self.V_attn,
            self.idf_tok,
            self.ctx_len,
            self.use_m6_top,
            m6_doc,
            self.use_rep,
            out,
        )
        return out

    def reset_batch(self, batch_size: int) -> None:
        b = int(batch_size)
        self._ring_buf = np.full((b, self.ctx_len), -1, dtype=np.int32)
        self._ring_head = np.zeros(b, dtype=np.int32)
        self._pos = np.zeros(b, dtype=np.int32)
        self._ema_state = np.zeros((b, 4, self.d_emb), dtype=np.float64)
        self._ema_scale = np.ones((b, 4), dtype=np.float64)
        if self.use_m6_top:
            h_dim = int(self.m6_pi.shape[0])
            self._m6_alpha = np.broadcast_to(self.m6_pi[None, :], (b, h_dim)).copy()
            self._m6_prev_alpha = np.broadcast_to(self.m6_pi[None, :], (b, h_dim)).copy()
            self._m6_surp = np.zeros((b, 4), dtype=np.float64)
        else:
            self._m6_alpha = np.empty((0, 0), dtype=np.float64)
            self._m6_prev_alpha = np.empty((0, 0), dtype=np.float64)
            self._m6_surp = np.empty((0, 0), dtype=np.float64)

    def step_features_batch(
        self,
        active_idx: np.ndarray,
        kn_order: np.ndarray,
        cache_len: np.ndarray,
        expert_stats: np.ndarray,
    ) -> np.ndarray:
        """Exact 0.0-ULP streaming counterpart of `extract_doc_features`."""
        assert (
            self._ring_buf is not None
            and self._ring_head is not None
            and self._pos is not None
            and self._ema_state is not None
            and self._ema_scale is not None
        )
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        out = np.empty((b_act, self.feature_dim), dtype=np.float64)
        if b_act == 0:
            return out
        _run_parallel_chunks(
            _extract_step_ctx_rows_range,
            b_act,
            idx,
            self._ring_buf,
            self._ring_head,
            self._pos,
            self._ema_state,
            self._ema_scale,
            np.ascontiguousarray(kn_order, dtype=np.int8),
            np.ascontiguousarray(cache_len, dtype=np.int16),
            np.ascontiguousarray(expert_stats, dtype=np.float64),
            self.E_w,
            self.U_attn,
            self.V_attn,
            self.idf_tok,
            self.ctx_len,
            self.use_m6_top,
            self._m6_alpha,
            self._m6_prev_alpha,
            self._m6_surp,
            self.m6_U_top,
            self.use_rep,
            out,
        )
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert (
            self._ring_buf is not None
            and self._ring_head is not None
            and self._pos is not None
            and self._ema_state is not None
            and self._ema_scale is not None
        )
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        _step_observe_ctx_numba(
            idx,
            toks,
            self._ring_buf,
            self._ring_head,
            self._pos,
            self._ema_state,
            self._ema_scale,
            self.E_w,
            _EMA_GAMMAS,
        )
        if self.use_m6_top:
            _run_parallel_chunks(
                _m6_step_observe_range,
                len(idx),
                idx,
                toks,
                self._m6_alpha,
                self._m6_prev_alpha,
                self._m6_surp,
                self.m6_T,
                self.m6_E_T,
            )


# ---------------------------------------------------------------------------
# Oblivious (Symmetric) Decision Trees + 64-Sparse Full-Batch L-BFGS-B
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _quantize_x_bins_range(
    lo: int,
    hi: int,
    x_f64: np.ndarray,
    cuts: np.ndarray,       # (D, n_bins - 1) fp64
    out_bins: np.ndarray,   # (N, D) uint8
) -> None:
    d_dim, n_cuts = cuts.shape
    for i in range(lo, hi):
        for j in range(d_dim):
            v = x_f64[i, j]
            b = 0
            # Binary search over sorted cutpoints
            l_b = 0
            r_b = n_cuts - 1
            while l_b <= r_b:
                mid = (l_b + r_b) >> 1
                if v > cuts[j, mid]:
                    l_b = mid + 1
                else:
                    r_b = mid - 1
            b = l_b
            out_bins[i, j] = np.uint8(b)


@numba.njit(nogil=True, cache=False)
def _hist_gain_one_level_feat_range(
    f_lo: int,
    f_hi: int,
    x_bins_sub: np.ndarray,   # (M, D) uint8
    leaf_idx: np.ndarray,     # (M,) int32
    r_cur: np.ndarray,        # (M, R) fp32
    h_diag: np.ndarray,       # (M,) fp32
    n_leaves: int,
    n_bins: int,
    leaf_reg: float,
    tot_r: np.ndarray,        # (n_leaves, R) fp64
    tot_h: np.ndarray,        # (n_leaves,) fp64
    base_score: float,
    best_gain_f: np.ndarray,  # (D,) fp64
    best_bin_f: np.ndarray,   # (D,) int32
) -> None:
    """Exact 64-bin multi-output Newton-gain histogram search across features `[f_lo, f_hi)`."""
    m = x_bins_sub.shape[0]
    r_dim = r_cur.shape[1]
    hist_r = np.empty((n_leaves, n_bins, r_dim), dtype=np.float64)
    hist_h = np.empty((n_leaves, n_bins), dtype=np.float64)
    left_r = np.empty(r_dim, dtype=np.float64)

    for j in range(f_lo, f_hi):
        for lf in range(n_leaves):
            for b in range(n_bins):
                hist_h[lf, b] = 0.0
                for d in range(r_dim):
                    hist_r[lf, b, d] = 0.0
        for i in range(m):
            lf = leaf_idx[i]
            b = int(x_bins_sub[i, j])
            hist_h[lf, b] += float(h_diag[i])
            for d in range(r_dim):
                hist_r[lf, b, d] += float(r_cur[i, d])

        b_gain = -1e300
        b_bin = 0
        # Prefix scan over split bins 0..n_bins - 2 (left = <= b, right = > b)
        # Note: compute sum across all leaves simultaneously for symmetric split (j, b)
        # Keep per-leaf running prefix sums
        pref_h = np.zeros(n_leaves, dtype=np.float64)
        pref_r = np.zeros((n_leaves, r_dim), dtype=np.float64)
        for b in range(n_bins - 1):
            gain_b = -base_score
            for lf in range(n_leaves):
                pref_h[lf] += hist_h[lf, b]
                lh = pref_h[lf]
                rh = tot_h[lf] - lh
                l_sq = 0.0
                r_sq = 0.0
                for d in range(r_dim):
                    pref_r[lf, d] += hist_r[lf, b, d]
                    lr = pref_r[lf, d]
                    rr = tot_r[lf, d] - lr
                    l_sq += lr * lr
                    r_sq += rr * rr
                gain_b += l_sq / (lh + leaf_reg) + r_sq / (rh + leaf_reg)
            if gain_b > b_gain:
                b_gain = gain_b
                b_bin = b
        best_gain_f[j] = b_gain
        best_bin_f[j] = b_bin


def _fit_oblivious_trees_stage(
    x_bins_sub: np.ndarray,      # (M, D) uint8
    cuts: np.ndarray,            # (D, n_bins - 1) fp64
    r_proj: np.ndarray,          # (M, R) fp32
    h_diag: np.ndarray,          # (M,) fp32
    n_trees: int,
    depth: int,
    n_bins: int,
    leaf_reg: float,
    shrinkage: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `n_trees` symmetric depth-`depth` oblivious trees sequentially on projected residuals.

    Returns `(feat_ids (n_trees, depth) int32, thresh_f64 (n_trees, depth) fp64)`.
    """
    m, d_dim = x_bins_sub.shape
    r_dim = r_proj.shape[1]
    feat_ids = np.zeros((n_trees, depth), dtype=np.int32)
    thresh_f64 = np.zeros((n_trees, depth), dtype=np.float64)
    if m == 0 or n_trees == 0 or depth == 0:
        return feat_ids, thresh_f64

    r_cur = np.ascontiguousarray(r_proj, dtype=np.float32).copy()
    h32 = np.ascontiguousarray(h_diag, dtype=np.float32)

    for ti in range(n_trees):
        leaf_idx = np.zeros(m, dtype=np.int32)
        for lvl in range(depth):
            n_leaves = 1 << lvl
            tot_r = np.zeros((n_leaves, r_dim), dtype=np.float64)
            tot_h = np.zeros(n_leaves, dtype=np.float64)
            for lf in range(n_leaves):
                mk = leaf_idx == lf
                if np.any(mk):
                    tot_h[lf] = float(h32[mk].sum(dtype=np.float64))
                    tot_r[lf] = r_cur[mk].sum(axis=0, dtype=np.float64)
            base_score = float(np.sum(np.sum(tot_r * tot_r, axis=1) / (tot_h + float(leaf_reg))))

            best_gain_f = np.full(d_dim, -1e300, dtype=np.float64)
            best_bin_f = np.zeros(d_dim, dtype=np.int32)
            _run_parallel_chunks(
                _hist_gain_one_level_feat_range,
                d_dim,
                x_bins_sub,
                leaf_idx,
                r_cur,
                h32,
                n_leaves,
                n_bins,
                float(leaf_reg),
                tot_r,
                tot_h,
                base_score,
                best_gain_f,
                best_bin_f,
            )
            # Deterministic argmax (lowest feature index wins exact ties)
            best_f = int(np.argmax(best_gain_f))
            best_b = int(best_bin_f[best_f])
            feat_ids[ti, lvl] = best_f
            thresh_f64[ti, lvl] = float(cuts[best_f, best_b])
            leaf_idx = (leaf_idx << 1) | (x_bins_sub[:, best_f] > best_b).astype(np.int32)

        # Update working projected residuals so subsequent trees discover complementary conjunctions.
        # Exact first-order Newton gradient contraction: dr_i = -shrinkage * h_i * (sum r / (sum h + reg))
        n_lf_final = 1 << depth
        for lf in range(n_lf_final):
            mk = leaf_idx == lf
            if np.any(mk):
                denom = float(h32[mk].sum(dtype=np.float64)) + float(leaf_reg)
                step = r_cur[mk].sum(axis=0, dtype=np.float64) / denom
                r_cur[mk] -= (float(shrinkage) * h32[mk, None] * step[None, :]).astype(np.float32)

    return feat_ids, thresh_f64


@numba.njit(nogil=True, cache=False)
def _eval_oblivious_trees_f64_range(
    lo: int,
    hi: int,
    x_f64: np.ndarray,          # (N, D) fp64 — STRICTLY 0-ULP CPU fp64!
    feat_ids: np.ndarray,       # (T, depth) int32
    thresh_f64: np.ndarray,     # (T, depth) fp64
    out_leaf_ids: np.ndarray,   # (N, T) int16 (global leaf id: t * 2^depth + local_leaf)
) -> None:
    """Evaluate oblivious trees strictly on 0-ULP CPU fp64 features -> compact `int16` leaf IDs."""
    n_trees, depth = feat_ids.shape
    stride = 1 << depth
    for i in range(lo, hi):
        for ti in range(n_trees):
            lf = 0
            for lvl in range(depth):
                f = feat_ids[ti, lvl]
                lf = (lf << 1) | (1 if x_f64[i, f] > thresh_f64[ti, lvl] else 0)
            out_leaf_ids[i, ti] = np.int16(ti * stride + lf)


@numba.njit(nogil=True, cache=False)
def _eval_oblivious_trees_bins_range(
    lo: int,
    hi: int,
    x_bins: np.ndarray,         # (N, D) uint8 (exact match to cuts[f, b]!)
    feat_ids: np.ndarray,       # (T, depth) int32
    bin_thresh: np.ndarray,     # (T, depth) int32
    out_leaf_ids: np.ndarray,   # (N, T) int16
) -> None:
    n_trees, depth = feat_ids.shape
    stride = 1 << depth
    for i in range(lo, hi):
        for ti in range(n_trees):
            lf = 0
            for lvl in range(depth):
                f = feat_ids[ti, lvl]
                lf = (lf << 1) | (1 if int(x_bins[i, f]) > bin_thresh[ti, lvl] else 0)
            out_leaf_ids[i, ti] = np.int16(ti * stride + lf)


def _solve_sparse_leaf_phi_lbfgs(
    leaf_ids: np.ndarray,       # (N, T) int16 with global IDs in [0, L_tot)
    phi_f32: np.ndarray,        # (N, d_phi) fp32
    f_prev_f32: np.ndarray,     # (N, K) fp32
    targets: np.ndarray,        # (N,) int32 / int64
    n_leaves_total: int,
    leaves_per_tree: int,
    lam: float,
    max_iter: int,
    chunk_tokens: int,
    device: torch.device,
    x0: Optional[np.ndarray] = None,
    maxcor: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact full-batch strictly convex L-BFGS-B on compact `leaf_ids (N, T) int16` + `phi (N, d_phi)`.

    ZERO dense `leaf_oh`, ZERO `torch.autograd`, ZERO SGD/Adam, ZERO CUDA `index_add_` races!
    Uses deterministic unique-target `scatter_` + GEMM in `tree_blk` batches for exact leaf gradients.
    """
    n_samples, n_trees = leaf_ids.shape
    d_phi = int(phi_f32.shape[1])
    k = int(f_prev_f32.shape[1])
    n_wl = n_leaves_total * k
    n_wp = d_phi * k
    inv_n = 1.0 / float(max(n_samples, 1))
    use_f64 = use_f64_inference(device)
    acc_dtype = torch.float64 if use_f64 else torch.float32
    tree_blk = min(n_trees, 8)
    eval_count = 0

    # Single-chunk resident fast path (bit-identical math, avoids redundant CPU->GPU copies & scatter_ per eval!)
    elem_bytes = 8 if use_f64 else 4
    single_chunk_fast = (
        n_samples > 0
        and n_samples <= chunk_tokens
        and (n_samples * n_leaves_total * elem_bytes) <= 268_435_456
    )
    pre_lf: Optional[torch.Tensor] = None
    pre_ph: Optional[torch.Tensor] = None
    pre_fp: Optional[torch.Tensor] = None
    pre_y: Optional[torch.Tensor] = None
    pre_rows: Optional[torch.Tensor] = None
    pre_h_blks: list[tuple[int, int, torch.Tensor]] = []
    if single_chunk_fast:
        pre_lf = torch.from_numpy(leaf_ids.astype(np.int64)).to(device)
        pre_ph = torch.from_numpy(phi_f32).to(device, dtype=acc_dtype)
        pre_fp = torch.from_numpy(f_prev_f32).to(device, dtype=acc_dtype)
        pre_y = torch.from_numpy(targets.astype(np.int64)).to(device)
        pre_rows = torch.arange(n_samples, device=device)
        for t0 in range(0, n_trees, tree_blk):
            t1 = min(n_trees, t0 + tree_blk)
            nb = t1 - t0
            l_span = nb * leaves_per_tree
            base_off = t0 * leaves_per_tree
            h_blk = torch.zeros((l_span, n_samples), dtype=acc_dtype, device=device)
            for j in range(nb):
                loc_idx = pre_lf[:, t0 + j] - base_off
                h_blk.scatter_(0, loc_idx[None, :], 1.0)
            pre_h_blks.append((base_off, base_off + l_span, h_blk))

    def _loss_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal eval_count
        eval_count += 1
        w_leaf_t = torch.from_numpy(
            np.ascontiguousarray(x_flat[:n_wl].reshape(n_leaves_total, k))
        ).to(device, dtype=acc_dtype)
        w_phi_t = torch.from_numpy(
            np.ascontiguousarray(x_flat[n_wl : n_wl + n_wp].reshape(d_phi, k))
        ).to(device, dtype=acc_dtype)
        b_t = torch.from_numpy(
            np.ascontiguousarray(x_flat[n_wl + n_wp :])
        ).to(device, dtype=acc_dtype)

        g_wl = torch.zeros((n_leaves_total, k), dtype=torch.float64, device=device)
        g_wp = torch.zeros((d_phi, k), dtype=torch.float64, device=device)
        g_b = torch.zeros((k,), dtype=torch.float64, device=device)
        tot_nll = 0.0

        if single_chunk_fast:
            assert (
                pre_lf is not None
                and pre_ph is not None
                and pre_fp is not None
                and pre_y is not None
                and pre_rows is not None
            )
            logits = pre_fp + b_t[None, :]
            if d_phi > 0:
                logits = logits + (pre_ph @ w_phi_t)
            for ti in range(n_trees):
                logits = logits + w_leaf_t[pre_lf[:, ti]]
            log_p = F.log_softmax(logits, dim=-1)
            tot_nll -= float(log_p[pre_rows, pre_y].double().sum().item())
            diff = torch.exp(log_p)
            diff[pre_rows, pre_y] -= 1.0
            g_b += diff.double().sum(dim=0)
            if d_phi > 0:
                g_wp += (pre_ph.T @ diff).double()
            for lo_l, hi_l, h_blk in pre_h_blks:
                g_wl[lo_l:hi_l] += (h_blk @ diff).double()
        else:
            for s0 in range(0, n_samples, chunk_tokens):
                s1 = min(n_samples, s0 + chunk_tokens)
                mc = s1 - s0
                lf_c = torch.from_numpy(leaf_ids[s0:s1].astype(np.int64)).to(device)
                ph_c = torch.from_numpy(phi_f32[s0:s1]).to(device, dtype=acc_dtype)
                fp_c = torch.from_numpy(f_prev_f32[s0:s1]).to(device, dtype=acc_dtype)
                y_c = torch.from_numpy(targets[s0:s1].astype(np.int64)).to(device)

                logits = fp_c + b_t[None, :]
                if d_phi > 0:
                    logits = logits + (ph_c @ w_phi_t)
                for ti in range(n_trees):
                    logits = logits + w_leaf_t[lf_c[:, ti]]

                log_p = F.log_softmax(logits, dim=-1)
                rows_c = torch.arange(mc, device=device)
                tot_nll -= float(log_p[rows_c, y_c].double().sum().item())

                diff = torch.exp(log_p)
                diff[rows_c, y_c] -= 1.0
                g_b += diff.double().sum(dim=0)
                if d_phi > 0:
                    g_wp += (ph_c.T @ diff).double()

                # Deterministic exact leaf gradient via unique-target scatter_ + GEMM (zero index_add_!)
                for t0 in range(0, n_trees, tree_blk):
                    t1 = min(n_trees, t0 + tree_blk)
                    nb = t1 - t0
                    l_span = nb * leaves_per_tree
                    base_off = t0 * leaves_per_tree
                    H_blk = torch.zeros((l_span, mc), dtype=acc_dtype, device=device)
                    for j in range(nb):
                        loc_idx = lf_c[:, t0 + j] - base_off
                        H_blk.scatter_(0, loc_idx[None, :], 1.0)
                    g_wl[base_off : base_off + l_span] += (H_blk @ diff).double()

        wl_np = x_flat[:n_wl]
        wp_np = x_flat[n_wl : n_wl + n_wp]
        loss = (
            tot_nll * inv_n
            + 0.5 * float(lam) * (float(np.dot(wl_np, wl_np)) + float(np.dot(wp_np, wp_np)))
        )
        grad = np.empty_like(x_flat)
        grad[:n_wl] = g_wl.cpu().numpy().ravel() * inv_n + float(lam) * wl_np
        grad[n_wl : n_wl + n_wp] = g_wp.cpu().numpy().ravel() * inv_n + float(lam) * wp_np
        grad[n_wl + n_wp :] = g_b.cpu().numpy() * inv_n
        return float(loss), grad

    n_params = n_wl + n_wp + k
    x_init = np.zeros(n_params, dtype=np.float64) if x0 is None else np.ascontiguousarray(x0, dtype=np.float64).copy()
    res = scipy.optimize.minimize(
        _loss_and_grad,
        x_init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "maxcor": int(maxcor), "ftol": 1e-7, "gtol": 1e-5},
    )
    w_leaf = res.x[:n_wl].reshape(n_leaves_total, k).astype(np.float32)
    w_phi = res.x[n_wl : n_wl + n_wp].reshape(d_phi, k).astype(np.float32)
    b = res.x[n_wl + n_wp :].astype(np.float32)
    info = {
        "optimizer": "L-BFGS-B",
        "lam": float(lam),
        "fun": float(res.fun),
        "nit": int(res.nit),
        "nfev": int(eval_count),
        "success": bool(res.success),
    }
    return w_leaf, w_phi, b, info


def _compute_rank_valid_smooth_basis(
    x_std_f32: np.ndarray,    # (N, D) fp32 standardized features
    c_xg: np.ndarray,         # (D, K_cols) fp64 X^T G
    c_xxg: np.ndarray,        # (D, D) fp64 X^T diag(||g||_2) X
    d_phi_cfg: int,
    k_eff: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract rank-valid `(W_res (D, d_phi), W_gate (D, d_phi), d_phi)` with `d_phi <= K_eff - 1`."""
    d_dim = int(x_std_f32.shape[1])
    d_phi = max(0, min(int(d_phi_cfg), int(k_eff) - 1, d_dim, int(c_xg.shape[1])))
    if d_phi == 0:
        return (
            np.zeros((d_dim, 0), dtype=np.float32),
            np.zeros((d_dim, 0), dtype=np.float32),
            0,
        )
    # W_res: top-d_phi left singular vectors of C_xg (rank <= K_eff - 1)
    u_l, _s, _vt = np.linalg.svd(np.ascontiguousarray(c_xg, dtype=np.float64), full_matrices=False)
    w_res = _canonical_sign_np(u_l[:, :d_phi].astype(np.float32))

    # W_gate: top-d_phi eigenvectors of symmetric PSD C_xxg = X^T diag(||g||_2) X
    c_sym = 0.5 * (c_xxg + c_xxg.T)
    eigvals, eigvecs = np.linalg.eigh(c_sym)
    order = np.argsort(eigvals)[::-1][:d_phi]
    w_gate = _canonical_sign_np(eigvecs[:, order].astype(np.float32))
    return np.ascontiguousarray(w_res, dtype=np.float32), np.ascontiguousarray(w_gate, dtype=np.float32), d_phi


def _compute_phi_chunks(
    x_std_f32: np.ndarray,
    w_res_t: torch.Tensor,
    w_gate_t: torch.Tensor,
    chunk_tokens: int,
    det_chunk_rows: int,
    device: torch.device,
) -> np.ndarray:
    """Compute frozen smooth gated basis `phi(x) = SiLU(x W_res) * (x W_gate)` deterministically."""
    n = x_std_f32.shape[0]
    d_phi = int(w_res_t.shape[1])
    out = np.empty((n, d_phi), dtype=np.float32)
    if n == 0 or d_phi == 0:
        return out
    use_f64 = use_f64_inference(device)
    for s0 in range(0, n, chunk_tokens):
        s1 = min(n, s0 + chunk_tokens)
        xt = torch.from_numpy(np.ascontiguousarray(x_std_f32[s0:s1])).to(device, dtype=torch.float32)
        a = det_mm(xt, w_res_t, det_chunk_rows)
        g = det_mm(xt, w_gate_t, det_chunk_rows)
        if use_f64:
            phi = (F.silu(a.double()) * g.double()).float()
        else:
            phi = F.silu(a) * g
        out[s0:s1] = phi.cpu().numpy()
    return out


@numba.njit(nogil=True, cache=False)
def _combine_class_and_within_logprobs_range(
    lo: int,
    hi: int,
    lpc_final: np.ndarray,      # (N, K_mid) fp64
    lp_within_logits: np.ndarray,  # (N, V) fp64 (unnormalized within-class logits)
    tok_to_c: np.ndarray,       # (V,) int32
    k_mid: int,
    out_probs: np.ndarray,      # (N, V) fp32
) -> None:
    """Exact per-class log_softmax(within) + log_softmax(class) -> normalized fp32 probabilities."""
    v = lp_within_logits.shape[1]
    c_lpc = np.empty(k_mid, dtype=np.float64)
    c_mx = np.empty(k_mid, dtype=np.float64)
    c_se = np.empty(k_mid, dtype=np.float64)
    for i in range(lo, hi):
        mx_c = -1e300
        for c in range(k_mid):
            vc = lpc_final[i, c]
            c_lpc[c] = vc
            if vc > mx_c:
                mx_c = vc
            c_mx[c] = -1e300
            c_se[c] = 0.0
        se_c = 0.0
        for c in range(k_mid):
            se_c += math.exp(c_lpc[c] - mx_c)
        lse_c = mx_c + math.log(se_c)
        for c in range(k_mid):
            c_lpc[c] -= lse_c

        for w in range(v):
            c = tok_to_c[w]
            lw = lp_within_logits[i, w]
            if lw > c_mx[c]:
                c_mx[c] = lw
        for w in range(v):
            c = tok_to_c[w]
            c_se[c] += math.exp(lp_within_logits[i, w] - c_mx[c])
        tot = 0.0
        for w in range(v):
            c = tok_to_c[w]
            lse_w = c_mx[c] + math.log(c_se[c])
            pw = math.exp(c_lpc[c] + lp_within_logits[i, w] - lse_w)
            out_probs[i, w] = np.float32(pw)
            tot += pw
        if tot > 0.0:
            inv_t = 1.0 / tot
            for w in range(v):
                out_probs[i, w] = np.float32(float(out_probs[i, w]) * inv_t)


# ---------------------------------------------------------------------------
# Frozen Stage Artifact Containers
# ---------------------------------------------------------------------------

@dataclass
class _BoostStageArtifact:
    feat_ids: np.ndarray             # (n_trees, depth) int32
    thresh_f64: np.ndarray           # (n_trees, depth) fp64
    w_res_t: torch.Tensor            # (D, d_phi) fp32 on device
    w_gate_t: torch.Tensor           # (D, d_phi) fp32 on device
    w_leaf_t: torch.Tensor           # (L_tot, K_out) fp32 on device (pre-scaled by eta)
    w_phi_t: torch.Tensor            # (d_phi, K_out) fp32 on device (pre-scaled by eta)
    b_t: torch.Tensor                # (K_out,) fp32 on device (pre-scaled by eta)
    d_phi: int
    eta: float
    lam: float


# ---------------------------------------------------------------------------
# StagewiseLogitBoostPredictor (`s3_d_m5b_boost`, Strictly Tier 1)
# ---------------------------------------------------------------------------

class StagewiseLogitBoostPredictor:
    """M5b: Stagewise Residual Functional LogitBoost (`ctx=512`, `tier="tier1"`).

    Builds directly on `FullOOFMaxEntPredictor` (`M5a-FullOOF`):
      - `M = n_class_stages` class-level boosting stages (`64` depth-6 oblivious trees +
        rank-valid `d_phi <= K - 1` smooth gated basis + full-batch L-BFGS-B).
      - `M = n_within_stages` vectorized within-class boosting stages (`16` depth-5 shared
        oblivious trees + rank-valid `d_phi <= max_|c| - 1` smooth basis + per-class full-batch
        L-BFGS-B packed into flat `(L_w, V)` / `(d_phi_w, V)` / `(V,)` tensors — ZERO 256-way
        Python loop per token at inference!).
    """

    def __init__(
        self,
        cfg: Optional[OOFLogitBoostConfig] = None,
        *,
        base_s2b: CompositionalSparsePredictor,
        m5a_oof: FullOOFMaxEntPredictor,
        oof_cache: OOFBaseCache,
        name: str = "s3_d_m5b_boost",
        release_oof_cache: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else OOFLogitBoostConfig()
        self.base_s2b = base_s2b
        self.m5a_oof = m5a_oof
        self.oof_cache = oof_cache
        self.release_oof_cache: Optional[bool] = release_oof_cache
        self.classes: ClassHierarchy = oof_cache.shared_classes
        self.name = name
        self.tier: str = "tier1"
        self.device: str = self.cfg.device
        self._device = torch.device(self.cfg.device)
        self.vocab_size: int = int(oof_cache.vocab_size)
        self.k_mid: int = int(oof_cache.k_mid)

        self.ctx_extractor = CausalContextFeatureExtractor(self.cfg)
        self.x_mean: np.ndarray = np.zeros(self.cfg.feature_dim, dtype=np.float64)
        self.x_inv_std: np.ndarray = np.ones(self.cfg.feature_dim, dtype=np.float64)
        self.class_stages: list[_BoostStageArtifact] = []
        self.within_stages: list[_BoostStageArtifact] = []
        self.fit_diagnostics: dict[str, Any] = {}

        # Streaming state
        self._batch_size: int = 0
        self._tok_hist: Optional[np.ndarray] = None
        self._pos: Optional[np.ndarray] = None

    def _eval_stage_delta_tensor(
        self,
        stage: _BoostStageArtifact,
        x_f64: np.ndarray,
        x_std_f32: np.ndarray,
    ) -> torch.Tensor:
        """Compute exact stage logit delta `(N, K_out)` via 0-ULP CPU trees + `det_mm` smooth basis."""
        n = x_f64.shape[0]
        n_trees = stage.feat_ids.shape[0]
        k_out = int(stage.b_t.shape[0])
        dev = self._device
        use_f64 = use_f64_inference(dev)
        acc_dtype = torch.float64 if use_f64 else torch.float32

        leaf_ids = np.empty((n, n_trees), dtype=np.int16)
        _run_parallel_chunks(
            _eval_oblivious_trees_f64_range, n, x_f64, stage.feat_ids, stage.thresh_f64, leaf_ids
        )
        lf_t = torch.from_numpy(leaf_ids.astype(np.int64)).to(dev)
        out = stage.b_t.to(acc_dtype)[None, :].expand(n, k_out).clone()
        wl = stage.w_leaf_t.to(acc_dtype)
        for ti in range(n_trees):
            out = out + wl[lf_t[:, ti]]

        if stage.d_phi > 0:
            xt = torch.from_numpy(np.ascontiguousarray(x_std_f32)).to(dev, dtype=torch.float32)
            a = det_mm(xt, stage.w_res_t, self.cfg.det_chunk_rows)
            g = det_mm(xt, stage.w_gate_t, self.cfg.det_chunk_rows)
            if use_f64:
                phi = (F.silu(a.double()) * g.double()).float()
            else:
                phi = F.silu(a) * g
            phi_lg = det_mm(phi, stage.w_phi_t, self.cfg.det_chunk_rows)
            out = out + phi_lg.to(acc_dtype)
        return out

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit `M5b` stagewise class + within-class boosting on OOF boost subset; select `(lam, eta)` on `dev_m5_val`."""
        configure_determinism(self.cfg.seed)
        t_m5b_start = time.perf_counter()
        self.vocab_size = int(vocab_size)
        dev = self._device
        oof = self.oof_cache
        n_oof_total = int(oof.n_total)
        k_mid = self.k_mid
        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        local_idx_map = np.ascontiguousarray(self.classes.mid_local_idx, dtype=np.int32)

        # 1. Extract 4M-token OOF Stage-0 log-probs & per-class indices FIRST, then free 13 GiB heavy OOF arrays
        # BEFORE allocating `M6_top` or `x_sub_f64` (keeps peak RAM <= 38 GiB on 52 GiB L4, !)
        boost_idx = oof.oof_boost_idx
        n_sub = len(boost_idx)
        doc_offsets = oof.doc_offsets
        all_kn_order = oof.all_kn_order
        all_cache_len = oof.all_cache_len
        oof_boost_rich_stats = oof.oof_boost_rich_stats
        yc_sub = oof.all_yc[boost_idx].astype(np.int32)
        y_sub = oof.all_y[boost_idx].astype(np.int32)

        f_oof_cls, f_oof_within = self.m5a_oof.apply_oof_cache_logprobs(
            oof.lpc_oof,
            oof.within_lp_oof,
            oof.within_pos_oof,
            oof.all_fids,
            oof.all_bins,
            boost_idx,
        )

        # Precompute per-class index into boost_idx (0..n_sub-1) BEFORE releasing oof.within_pos_oof!
        boost_pos_by_c: list[np.ndarray] = []
        y_loc_by_c: list[np.ndarray] = []
        for c in range(k_mid):
            pos_c = oof.within_pos_oof[c]
            if len(pos_c) == 0:
                boost_pos_by_c.append(np.empty(0, dtype=np.int64))
                y_loc_by_c.append(np.empty(0, dtype=np.int32))
                continue
            loc_b = np.searchsorted(boost_idx, pos_c)
            in_b = (loc_b < n_sub) & (boost_idx[np.minimum(loc_b, max(n_sub - 1, 0))] == pos_c)
            b_idx_c = loc_b[in_b].astype(np.int64)
            boost_pos_by_c.append(b_idx_c)
            y_loc_by_c.append(local_idx_map[y_sub[b_idx_c]].astype(np.int32))

        should_release = (
            bool(self.release_oof_cache)
            if self.release_oof_cache is not None
            else (n_oof_total > 500_000)
        )
        if should_release:
            oof.release_heavy_buffers()
            if n_oof_total >= 100_000:
                print(
                    f"[m5b] initialized 4M OOF slice & released heavy OOFBaseCache buffers "
                    f"(elapsed={time.perf_counter() - t_m5b_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )

        # 2. Fit CausalContextFeatureExtractor strictly on train_docs (= fit_docs) ONLY (incl. optional M6_top)!
        self.ctx_extractor.fit(train_docs, vocab_size)
        d_dim = self.ctx_extractor.feature_dim

        # 3. Stream fit_docs 1 doc at a time to build X_oof_sub (N_sub, D) strictly on oof_boost_idx
        t_x = time.perf_counter()
        x_sub_f64 = np.empty((n_sub, d_dim), dtype=np.float64)
        for doc_i, d in enumerate(train_docs):
            s, e = int(doc_offsets[doc_i]), int(doc_offsets[doc_i + 1])
            b_lo = int(np.searchsorted(boost_idx, s, side="left"))
            b_hi = int(np.searchsorted(boost_idx, e, side="left"))
            if b_hi <= b_lo:
                continue
            arr = np.ascontiguousarray(d, dtype=np.int32)
            # Only positions in boost_idx have stored rich_stats; populate a doc-sized array with them
            # (non-boost rows never get read into x_sub_f64!)
            r_doc = np.zeros((len(arr), 12), dtype=np.float64)
            loc = boost_idx[b_lo:b_hi] - s
            r_doc[loc] = oof_boost_rich_stats[b_lo:b_hi]
            x_doc = self.ctx_extractor.extract_doc_features(
                arr, all_kn_order[s:e], all_cache_len[s:e], r_doc
            )
            x_sub_f64[b_lo:b_hi] = x_doc[loc]

        # Compute deterministic standardization stats & 64-bin quantile cutpoints in 65,536-row chunks
        # (avoids allocating 3 x 13.8 GB fp64 temporaries at N_sub=4M, D=432!)
        std_chunk = 65_536
        if n_sub > 0:
            x_sum = np.zeros(d_dim, dtype=np.float64)
            for s0 in range(0, n_sub, std_chunk):
                s1 = min(n_sub, s0 + std_chunk)
                x_sum += x_sub_f64[s0:s1].sum(axis=0, dtype=np.float64)
            self.x_mean = x_sum / float(n_sub)
            x_sq_diff = np.zeros(d_dim, dtype=np.float64)
            for s0 in range(0, n_sub, std_chunk):
                s1 = min(n_sub, s0 + std_chunk)
                d_c = x_sub_f64[s0:s1] - self.x_mean[None, :]
                x_sq_diff += np.einsum("ij,ij->j", d_c, d_c)
            x_std = np.sqrt(x_sq_diff / float(n_sub))
        else:
            self.x_mean = np.zeros(d_dim, dtype=np.float64)
            x_std = np.ones(d_dim, dtype=np.float64)
        self.x_inv_std = np.where(x_std > 1e-8, 1.0 / np.maximum(x_std, 1e-8), 1.0)
        x_sub_std_f32 = np.empty((n_sub, d_dim), dtype=np.float32)
        for s0 in range(0, n_sub, std_chunk):
            s1 = min(n_sub, s0 + std_chunk)
            x_sub_std_f32[s0:s1] = (
                (x_sub_f64[s0:s1] - self.x_mean[None, :]) * self.x_inv_std[None, :]
            ).astype(np.float32)

        n_bins = int(self.cfg.hist_bins)
        q_grid = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_bins - 1)
        q_sub_step = max(1, n_sub // 131_072)
        cuts = np.quantile(x_sub_f64[::q_sub_step], q_grid, axis=0).T
        cuts = np.ascontiguousarray(cuts, dtype=np.float64)

        x_sub_bins = np.empty((n_sub, d_dim), dtype=np.uint8)
        _run_parallel_chunks(_quantize_x_bins_range, n_sub, x_sub_f64, cuts, x_sub_bins)
        del x_sub_f64  # free 8x RAM immediately; trees use exact cuts-aligned x_sub_bins, smooth uses x_sub_std_f32!
        gc.collect()
        if n_oof_total >= 100_000:
            print(
                f"[m5b] built X_oof_sub ({n_sub:,} x {d_dim}) & quantized bins in {time.perf_counter() - t_x:.1f}s "
                f"(rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        # 4. Extract disjoint dev_m5_val features + M5a-FullOOF base log-probs (strictly dev_m5_val!)
        _dev_fit, dev_m5_val = split_dev_docs(dev_docs, frac_fit=self.cfg.dev_fit_frac)
        val_x_l: list[np.ndarray] = []
        val_lpc_l: list[np.ndarray] = []
        val_y_l: list[np.ndarray] = []
        val_yc_l: list[np.ndarray] = []
        val_w_lp_by_c: list[list[np.ndarray]] = [[] for _ in range(k_mid)]
        val_w_pos_by_c: list[list[np.ndarray]] = [[] for _ in range(k_mid)]
        val_offset = 0

        for d in dev_m5_val:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            p_b, ko, cl, r_st = _s2b_predict_doc_rich(self.base_s2b, arr)
            f_ids = extract_context_feature_ids_doc(arr, self.classes)
            bins = _compute_conf_bin(ko, cl)
            lpc_s1, lp_s1 = self.m5a_oof.apply_class_and_within_logprobs(p_b, f_ids, bins)
            x_v = self.ctx_extractor.extract_doc_features(arr, ko, cl, r_st)

            val_x_l.append(x_v)
            val_lpc_l.append(lpc_s1.astype(np.float32))
            val_y_l.append(arr)
            yc_v = tok_to_c[arr]
            val_yc_l.append(yc_v)

            for c in range(k_mid):
                loc = np.nonzero(yc_v == c)[0]
                if len(loc) == 0:
                    continue
                members = self.classes.mid_members[c]
                lp_w_c = (lp_s1[loc][:, members] - lpc_s1[loc, c : c + 1]).astype(np.float32)
                val_w_lp_by_c[c].append(lp_w_c)
                val_w_pos_by_c[c].append(val_offset + loc.astype(np.int64))
            val_offset += ln

        x_val_f64 = np.concatenate(val_x_l, axis=0) if val_x_l else np.empty((0, d_dim), dtype=np.float64)
        x_val_std_f32 = ((x_val_f64 - self.x_mean[None, :]) * self.x_inv_std[None, :]).astype(np.float32)
        f_val_cls = np.concatenate(val_lpc_l, axis=0) if val_lpc_l else np.empty((0, k_mid), dtype=np.float32)
        y_val = np.concatenate(val_y_l, axis=0) if val_y_l else np.empty(0, dtype=np.int32)
        yc_val = np.concatenate(val_yc_l, axis=0) if val_yc_l else np.empty(0, dtype=np.int32)
        val_w_lp = [
            np.concatenate(val_w_lp_by_c[c], axis=0) if val_w_lp_by_c[c] else np.empty((0, len(self.classes.mid_members[c])), dtype=np.float32)
            for c in range(k_mid)
        ]
        val_w_pos = [
            np.concatenate(val_w_pos_by_c[c], axis=0) if val_w_pos_by_c[c] else np.empty(0, dtype=np.int64)
            for c in range(k_mid)
        ]

        def _eval_cls_nll(logits32: np.ndarray, y_c: np.ndarray) -> float:
            if len(y_c) == 0:
                return 0.0
            lg64 = logits32.astype(np.float64)
            mx = lg64.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(lg64 - mx).sum(axis=1))
            return float((lse - lg64[np.arange(len(y_c)), y_c]).mean())

        cur_val_cls_nll = _eval_cls_nll(f_val_cls, yc_val)
        class_stage_diags: list[dict[str, Any]] = []
        self.class_stages = []

        # ---- 5. Class-Level Boosting Stages (M = n_class_stages) ----
        chunk = int(self.cfg.boost_chunk_tokens)
        n_trees_c = int(self.cfg.trees_per_stage_class)
        depth_c = int(self.cfg.tree_depth_class)
        lpt_c = 1 << depth_c
        l_tot_c = n_trees_c * lpt_c

        for st_i in range(int(self.cfg.n_class_stages)):
            t_st = time.perf_counter()
            # Streamed residual stats: G_proj = G @ V_g, C_xg = X^T G, C_xxg = X^T diag(||g||_2) X
            r_g = max(1, min(int(self.cfg.proj_grad_rank), k_mid - 1))
            rng_st = np.random.default_rng(self.cfg.seed + 100 + st_i)
            omega_g = torch.from_numpy(rng_st.standard_normal((k_mid, r_g + 4)).astype(np.float32)).to(dev)
            gt_g_om = torch.zeros((k_mid, r_g + 4), dtype=torch.float64, device=dev)
            c_xg = torch.zeros((d_dim, k_mid), dtype=torch.float64, device=dev)
            c_xxg = torch.zeros((d_dim, d_dim), dtype=torch.float64, device=dev)

            for s0 in range(0, n_sub, chunk):
                s1 = min(n_sub, s0 + chunk)
                mc = s1 - s0
                fp_t = torch.from_numpy(f_oof_cls[s0:s1]).to(dev, dtype=torch.float32)
                yc_t = torch.from_numpy(yc_sub[s0:s1].astype(np.int64)).to(dev)
                xt = torch.from_numpy(x_sub_std_f32[s0:s1]).to(dev, dtype=torch.float32)
                g_t = F.softmax(fp_t, dim=-1)
                g_t[torch.arange(mc, device=dev), yc_t] -= 1.0
                # Randomized sketch G^T (G omega) for top-r_g right singular vectors V_g
                g_om = g_t @ omega_g
                gt_g_om += (g_t.T @ g_om).double()
                c_xg += (xt.T @ g_t).double()
                gn = torch.linalg.vector_norm(g_t, dim=-1)
                c_xxg += ((xt * gn[:, None]).T @ xt).double()

            q_g, _ = torch.linalg.qr(gt_g_om.float(), mode="reduced")
            v_g_t = q_g[:, :r_g].contiguous()

            # Subsample rows deterministically for fast 64-bin tree fitting
            sub_cap = min(n_sub, int(self.cfg.tree_fit_subsample))
            step_t = max(1, n_sub // max(sub_cap, 1))
            offset_t = (st_i * 7) % step_t
            t_idx = np.arange(offset_t, n_sub, step_t, dtype=np.int64)[:sub_cap]

            r_proj = np.empty((len(t_idx), r_g), dtype=np.float32)
            h_diag = np.empty(len(t_idx), dtype=np.float32)
            for s0 in range(0, len(t_idx), chunk):
                s1 = min(len(t_idx), s0 + chunk)
                sl_i = t_idx[s0:s1]
                mc = s1 - s0
                fp_t = torch.from_numpy(f_oof_cls[sl_i]).to(dev, dtype=torch.float32)
                yc_t = torch.from_numpy(yc_sub[sl_i].astype(np.int64)).to(dev)
                p_t = F.softmax(fp_t, dim=-1)
                h_t = (p_t * (1.0 - p_t)).sum(dim=-1).clamp_min(1e-4)
                g_t = p_t
                g_t[torch.arange(mc, device=dev), yc_t] -= 1.0
                r_proj[s0:s1] = (g_t @ v_g_t).cpu().numpy()
                h_diag[s0:s1] = h_t.cpu().numpy()

            feat_ids_m, thresh_f64_m = _fit_oblivious_trees_stage(
                x_sub_bins[t_idx],
                cuts,
                r_proj,
                h_diag,
                n_trees=n_trees_c,
                depth=depth_c,
                n_bins=n_bins,
                leaf_reg=float(self.cfg.tree_leaf_reg),
                shrinkage=float(self.cfg.tree_shrinkage),
            )
            # Recover exact bin indices matching thresh_f64_m for OOF leaf evaluation
            bin_thresh_m = np.empty_like(feat_ids_m)
            for ti in range(n_trees_c):
                for lvl in range(depth_c):
                    f_j = int(feat_ids_m[ti, lvl])
                    bin_thresh_m[ti, lvl] = int(np.searchsorted(cuts[f_j], thresh_f64_m[ti, lvl], side="left"))

            leaf_ids_oof = np.empty((n_sub, n_trees_c), dtype=np.int16)
            _run_parallel_chunks(_eval_oblivious_trees_bins_range, n_sub, x_sub_bins, feat_ids_m, bin_thresh_m, leaf_ids_oof)
            leaf_ids_val = np.empty((len(x_val_f64), n_trees_c), dtype=np.int16)
            _run_parallel_chunks(_eval_oblivious_trees_f64_range, len(x_val_f64), x_val_f64, feat_ids_m, thresh_f64_m, leaf_ids_val)

            # Rank-valid smooth basis: d_phi <= K - 1!
            w_res_np, w_gate_np, d_phi_m = _compute_rank_valid_smooth_basis(
                x_sub_std_f32,
                c_xg.cpu().numpy(),
                c_xxg.cpu().numpy(),
                d_phi_cfg=int(self.cfg.d_phi_class),
                k_eff=k_mid,
            )
            w_res_t = torch.from_numpy(w_res_np).to(dev)
            w_gate_t = torch.from_numpy(w_gate_np).to(dev)
            phi_oof = _compute_phi_chunks(x_sub_std_f32, w_res_t, w_gate_t, chunk, self.cfg.det_chunk_rows, dev)
            phi_val = _compute_phi_chunks(x_val_std_f32, w_res_t, w_gate_t, chunk, self.cfg.det_chunk_rows, dev)

            # Solve strictly convex full-batch L-BFGS-B across boost_lambdas & pick (lam, eta) on dev_m5_val!
            best_st_nll = cur_val_cls_nll
            best_eta = 0.0
            best_lam = float(self.cfg.boost_lambdas[0])
            best_params: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
            best_delta_val: Optional[np.ndarray] = None
            best_info: dict[str, Any] = {"optimizer": "L-BFGS-B"}

            lams_desc = sorted([float(x) for x in self.cfg.boost_lambdas], reverse=True)
            x_warm: Optional[np.ndarray] = None
            for lam_m in lams_desc:
                wl_m, wp_m, b_m, info_m = _solve_sparse_leaf_phi_lbfgs(
                    leaf_ids_oof,
                    phi_oof,
                    f_oof_cls,
                    yc_sub,
                    n_leaves_total=l_tot_c,
                    leaves_per_tree=lpt_c,
                    lam=lam_m,
                    max_iter=int(self.cfg.boost_lbfgs_max_iter),
                    chunk_tokens=chunk,
                    device=dev,
                    x0=(x_warm if self.cfg.warm_start_lambdas else None),
                    maxcor=int(self.cfg.lbfgs_maxcor),
                )
                if self.cfg.warm_start_lambdas:
                    x_warm = np.concatenate(
                        [wl_m.astype(np.float64).ravel(), wp_m.astype(np.float64).ravel(), b_m.astype(np.float64)]
                    )

                # Compute exact delta on disjoint dev_m5_val
                dv = np.broadcast_to(b_m[None, :], (len(yc_val), k_mid)).copy()
                if d_phi_m > 0 and len(yc_val) > 0:
                    dv += phi_val @ wp_m
                for ti in range(n_trees_c):
                    dv += wl_m[leaf_ids_val[:, ti].astype(np.int64)]

                for eta in self.cfg.eta_grid:
                    eta_f = float(eta)
                    cand_nll = cur_val_cls_nll if eta_f == 0.0 else _eval_cls_nll(f_val_cls + eta_f * dv, yc_val)
                    if cand_nll < best_st_nll - 1e-6:
                        best_st_nll = cand_nll
                        best_eta = eta_f
                        best_lam = lam_m
                        best_params = (wl_m, wp_m, b_m)
                        best_delta_val = dv
                        best_info = info_m

            if best_eta > 0.0 and best_params is not None and best_delta_val is not None:
                wl_m, wp_m, b_m = best_params
                # Advance F_oof_cls and F_val_cls by eta * delta
                f_val_cls = f_val_cls + float(best_eta) * best_delta_val
                for s0 in range(0, n_sub, chunk):
                    s1 = min(n_sub, s0 + chunk)
                    d_o = np.broadcast_to(b_m[None, :], (s1 - s0, k_mid)).copy()
                    if d_phi_m > 0:
                        d_o += phi_oof[s0:s1] @ wp_m
                    for ti in range(n_trees_c):
                        d_o += wl_m[leaf_ids_oof[s0:s1, ti].astype(np.int64)]
                    f_oof_cls[s0:s1] += float(best_eta) * d_o
                cur_val_cls_nll = best_st_nll

                self.class_stages.append(
                    _BoostStageArtifact(
                        feat_ids=feat_ids_m,
                        thresh_f64=thresh_f64_m,
                        w_res_t=w_res_t,
                        w_gate_t=w_gate_t,
                        w_leaf_t=torch.from_numpy((wl_m * float(best_eta)).astype(np.float32)).to(dev).contiguous(),
                        w_phi_t=torch.from_numpy((wp_m * float(best_eta)).astype(np.float32)).to(dev).contiguous(),
                        b_t=torch.from_numpy((b_m * float(best_eta)).astype(np.float32)).to(dev).contiguous(),
                        d_phi=d_phi_m,
                        eta=float(best_eta),
                        lam=float(best_lam),
                    )
                )
            if n_oof_total >= 100_000:
                print(
                    f"[m5b] class stage {st_i + 1}/{self.cfg.n_class_stages}: "
                    f"lam={best_lam:.1e} eta={best_eta:.2f} nit={best_info.get('nit')} "
                    f"val_nll={cur_val_cls_nll:.5f} in {time.perf_counter() - t_st:.1f}s "
                    f"(elapsed={time.perf_counter() - t_m5b_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
            class_stage_diags.append(
                {
                    "stage": st_i,
                    "val_nll": float(cur_val_cls_nll),
                    "lam_m": float(best_lam),
                    "eta_m": float(best_eta),
                    "d_phi_m": int(d_phi_m),
                    "n_trees_m": int(n_trees_c),
                    "lbfgs": best_info,
                }
            )
            del leaf_ids_oof, phi_oof, x_warm

        # ---- 6. Vectorized Within-Class Boosting Stages (M = n_within_stages) ----
        # Shared per-stage trees + smooth basis across classes + per-class exact full-batch L-BFGS-B
        # packed into flat (L_w, V) / (d_phi_w, V) / (V,) tensors (ZERO 256-way Python loop at inference!)
        max_c_size = max((len(m) for m in self.classes.mid_members), default=0)
        n_trees_w = int(self.cfg.trees_per_stage_within)
        depth_w = int(self.cfg.tree_depth_within)
        lpt_w = 1 << depth_w
        l_tot_w = n_trees_w * lpt_w
        w_lams_cfg = (
            self.cfg.within_boost_lambdas
            if self.cfg.within_boost_lambdas is not None
            else self.cfg.boost_lambdas
        )
        w_max_iter = (
            int(self.cfg.within_boost_max_iter)
            if self.cfg.within_boost_max_iter is not None
            else max(8, int(self.cfg.boost_lbfgs_max_iter) // 2)
        )

        def _eval_global_within_nll(w_lp_list: list[np.ndarray]) -> float:
            tot_n = 0
            nll_s = 0.0
            for c in range(k_mid):
                pos_vc = val_w_pos[c]
                if len(pos_vc) == 0:
                    continue
                y_vc = local_idx_map[y_val[pos_vc]].astype(np.int64)
                nll_s += _eval_cls_nll(w_lp_list[c], y_vc) * len(y_vc)
                tot_n += len(y_vc)
            return nll_s / max(tot_n, 1)

        cur_val_w_nll = _eval_global_within_nll(val_w_lp)
        within_stage_diags: list[dict[str, Any]] = []
        self.within_stages = []

        if max_c_size > 1 and int(self.cfg.n_within_stages) > 0:
            for sw_i in range(int(self.cfg.n_within_stages)):
                t_sw = time.perf_counter()
                # GPU-vectorized within-class residual covariance C_xg_w (D, max_c_size) & C_xxg_w (D, D)
                # and projected residuals for shared within-stage trees!
                r_w = max(1, min(8, max_c_size - 1))
                c_xg_w_t = torch.zeros((d_dim, max_c_size), dtype=torch.float64, device=dev)
                c_xxg_w_t = torch.zeros((d_dim, d_dim), dtype=torch.float64, device=dev)

                # Deterministic subsample of rows across classes for tree fitting
                sub_rows_l: list[np.ndarray] = []
                sub_r_l: list[np.ndarray] = []
                sub_h_l: list[np.ndarray] = []
                rng_w = np.random.default_rng(self.cfg.seed + 500 + sw_i)
                proj_w_t = torch.from_numpy(
                    (rng_w.standard_normal((max_c_size, r_w)).astype(np.float32) / math.sqrt(max_c_size))
                ).to(dev)
                stride_w = max(1, n_sub // int(self.cfg.tree_fit_subsample))

                for c in range(k_mid):
                    b_c_idx = boost_pos_by_c[c]
                    mc = len(self.classes.mid_members[c])
                    if len(b_c_idx) == 0 or mc <= 1:
                        continue
                    lp_c = f_oof_within[c]
                    y_c = y_loc_by_c[c].astype(np.int64)
                    for s0 in range(0, len(b_c_idx), chunk):
                        s1 = min(len(b_c_idx), s0 + chunk)
                        mc_s = s1 - s0
                        lg_t = torch.from_numpy(lp_c[s0:s1]).to(dev, dtype=torch.float32)
                        yc_t = torch.from_numpy(y_c[s0:s1]).to(dev, dtype=torch.long)
                        xt = torch.from_numpy(x_sub_std_f32[b_c_idx[s0:s1]]).to(dev, dtype=torch.float32)
                        p_t = F.softmax(lg_t, dim=-1)
                        h_t = (p_t * (1.0 - p_t)).sum(dim=-1).clamp_min(1e-4)
                        g_t = p_t
                        g_t[torch.arange(mc_s, device=dev), yc_t] -= 1.0
                        c_xg_w_t[:, :mc] += (xt.T @ g_t).double()
                        gn = torch.linalg.vector_norm(g_t, dim=-1)
                        c_xxg_w_t += ((xt * gn[:, None]).T @ xt).double()

                        sl_w = slice(0, mc_s, stride_w)
                        sub_rows_l.append(b_c_idx[s0:s1][sl_w])
                        sub_r_l.append((g_t[sl_w] @ proj_w_t[:mc]).cpu().numpy().astype(np.float32))
                        sub_h_l.append(h_t[sl_w].cpu().numpy().astype(np.float32))

                if not sub_rows_l:
                    break
                c_xg_w = c_xg_w_t.cpu().numpy()
                c_xxg_w = c_xxg_w_t.cpu().numpy()
                w_t_idx = np.concatenate(sub_rows_l)
                w_r_proj = np.concatenate(sub_r_l, axis=0)
                w_h_diag = np.concatenate(sub_h_l, axis=0)

                feat_ids_w, thresh_f64_w = _fit_oblivious_trees_stage(
                    x_sub_bins[w_t_idx],
                    cuts,
                    w_r_proj,
                    w_h_diag,
                    n_trees=n_trees_w,
                    depth=depth_w,
                    n_bins=n_bins,
                    leaf_reg=float(self.cfg.tree_leaf_reg),
                    shrinkage=float(self.cfg.tree_shrinkage),
                )
                bin_thresh_w = np.empty_like(feat_ids_w)
                for ti in range(n_trees_w):
                    for lvl in range(depth_w):
                        f_j = int(feat_ids_w[ti, lvl])
                        bin_thresh_w[ti, lvl] = int(np.searchsorted(cuts[f_j], thresh_f64_w[ti, lvl], side="left"))

                leaf_ids_oof_w = np.empty((n_sub, n_trees_w), dtype=np.int16)
                _run_parallel_chunks(_eval_oblivious_trees_bins_range, n_sub, x_sub_bins, feat_ids_w, bin_thresh_w, leaf_ids_oof_w)
                leaf_ids_val_w = np.empty((len(x_val_f64), n_trees_w), dtype=np.int16)
                _run_parallel_chunks(_eval_oblivious_trees_f64_range, len(x_val_f64), x_val_f64, feat_ids_w, thresh_f64_w, leaf_ids_val_w)

                w_res_w_np, w_gate_w_np, d_phi_w = _compute_rank_valid_smooth_basis(
                    x_sub_std_f32,
                    c_xg_w,
                    c_xxg_w,
                    d_phi_cfg=int(self.cfg.d_phi_within),
                    k_eff=max_c_size,
                )
                w_res_w_t = torch.from_numpy(w_res_w_np).to(dev)
                w_gate_w_t = torch.from_numpy(w_gate_w_np).to(dev)
                phi_oof_w = _compute_phi_chunks(x_sub_std_f32, w_res_w_t, w_gate_w_t, chunk, self.cfg.det_chunk_rows, dev)
                phi_val_w = _compute_phi_chunks(x_val_std_f32, w_res_w_t, w_gate_w_t, chunk, self.cfg.det_chunk_rows, dev)

                # Solve per-class full-batch L-BFGS-B for each global within_boost_lambda -> pack flat (L_w, V)/(d_phi_w, V)/(V,)
                lams_w_desc = sorted([float(x) for x in w_lams_cfg], reverse=True)
                best_sw_nll = cur_val_w_nll
                best_sw_eta = 0.0
                best_sw_lam = lams_w_desc[0]
                best_packed: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
                best_val_deltas: Optional[list[np.ndarray]] = None

                x_warm_c: dict[int, Optional[np.ndarray]] = {c: None for c in range(k_mid)}

                for lam_w in lams_w_desc:
                    wl_flat = np.zeros((l_tot_w, self.vocab_size), dtype=np.float32)
                    wp_flat = np.zeros((d_phi_w, self.vocab_size), dtype=np.float32)
                    b_flat = np.zeros(self.vocab_size, dtype=np.float32)
                    val_deltas_c: list[np.ndarray] = [
                        np.zeros_like(val_w_lp[c]) for c in range(k_mid)
                    ]

                    for c in range(k_mid):
                        b_c_idx = boost_pos_by_c[c]
                        members = self.classes.mid_members[c]
                        mc = len(members)
                        if mc <= 1 or len(b_c_idx) < 32:
                            continue
                        wl_c, wp_c, b_c_w, _inf = _solve_sparse_leaf_phi_lbfgs(
                            leaf_ids_oof_w[b_c_idx],
                            phi_oof_w[b_c_idx],
                            f_oof_within[c],
                            y_loc_by_c[c],
                            n_leaves_total=l_tot_w,
                            leaves_per_tree=lpt_w,
                            lam=lam_w,
                            max_iter=w_max_iter,
                            chunk_tokens=min(chunk, 32_768),
                            device=dev,
                            x0=(x_warm_c[c] if self.cfg.warm_start_lambdas else None),
                            maxcor=int(self.cfg.lbfgs_maxcor),
                        )
                        if self.cfg.warm_start_lambdas:
                            x_warm_c[c] = np.concatenate(
                                [wl_c.astype(np.float64).ravel(), wp_c.astype(np.float64).ravel(), b_c_w.astype(np.float64)]
                            )
                        wl_flat[:, members] = wl_c
                        if d_phi_w > 0:
                            wp_flat[:, members] = wp_c
                        b_flat[members] = b_c_w

                        pos_vc = val_w_pos[c]
                        if len(pos_vc) > 0:
                            dv_c = np.broadcast_to(b_c_w[None, :], (len(pos_vc), mc)).copy()
                            if d_phi_w > 0:
                                dv_c += phi_val_w[pos_vc] @ wp_c
                            lf_vc = leaf_ids_val_w[pos_vc]
                            for ti in range(n_trees_w):
                                dv_c += wl_c[lf_vc[:, ti].astype(np.int64)]
                            val_deltas_c[c] = dv_c

                    for eta in self.cfg.eta_grid:
                        eta_f = float(eta)
                        if eta_f == 0.0:
                            cand_nll = cur_val_w_nll
                        else:
                            cand_list = [val_w_lp[c] + eta_f * val_deltas_c[c] for c in range(k_mid)]
                            cand_nll = _eval_global_within_nll(cand_list)
                        if cand_nll < best_sw_nll - 1e-6:
                            best_sw_nll = cand_nll
                            best_sw_eta = eta_f
                            best_sw_lam = lam_w
                            best_packed = (wl_flat, wp_flat, b_flat)
                            best_val_deltas = val_deltas_c

                if best_sw_eta > 0.0 and best_packed is not None and best_val_deltas is not None:
                    wl_f, wp_f, b_f = best_packed
                    for c in range(k_mid):
                        val_w_lp[c] = val_w_lp[c] + float(best_sw_eta) * best_val_deltas[c]
                        b_c_idx = boost_pos_by_c[c]
                        members = self.classes.mid_members[c]
                        if len(b_c_idx) > 0 and len(members) > 1:
                            d_o = np.broadcast_to(b_f[members][None, :], (len(b_c_idx), len(members))).copy()
                            if d_phi_w > 0:
                                d_o += phi_oof_w[b_c_idx] @ wp_f[:, members]
                            lf_oc = leaf_ids_oof_w[b_c_idx]
                            for ti in range(n_trees_w):
                                d_o += wl_f[lf_oc[:, ti].astype(np.int64)][:, members]
                            f_oof_within[c] += float(best_sw_eta) * d_o
                    cur_val_w_nll = best_sw_nll

                    self.within_stages.append(
                        _BoostStageArtifact(
                            feat_ids=feat_ids_w,
                            thresh_f64=thresh_f64_w,
                            w_res_t=w_res_w_t,
                            w_gate_t=w_gate_w_t,
                            w_leaf_t=torch.from_numpy((wl_f * float(best_sw_eta)).astype(np.float32)).to(dev).contiguous(),
                            w_phi_t=torch.from_numpy((wp_f * float(best_sw_eta)).astype(np.float32)).to(dev).contiguous(),
                            b_t=torch.from_numpy((b_f * float(best_sw_eta)).astype(np.float32)).to(dev).contiguous(),
                            d_phi=d_phi_w,
                            eta=float(best_sw_eta),
                            lam=float(best_sw_lam),
                        )
                    )
                if n_oof_total >= 100_000:
                    print(
                        f"[m5b] within stage {sw_i + 1}/{self.cfg.n_within_stages}: "
                        f"lam={best_sw_lam:.1e} eta={best_sw_eta:.2f} val_nll={cur_val_w_nll:.5f} "
                        f"in {time.perf_counter() - t_sw:.1f}s (elapsed={time.perf_counter() - t_m5b_start:.1f}s, "
                        f"rss={_rss_gb():.2f} GiB)",
                        flush=True,
                    )
                within_stage_diags.append(
                    {
                        "stage": sw_i,
                        "val_nll": float(cur_val_w_nll),
                        "lam_m": float(best_sw_lam),
                        "eta_m": float(best_sw_eta),
                        "d_phi_m": int(d_phi_w),
                        "n_trees_m": int(n_trees_w),
                    }
                )
                del leaf_ids_oof_w, phi_oof_w, x_warm_c

        self.fit_diagnostics = {
            "feature_dim": int(d_dim),
            "n_oof_boost_tokens": int(n_sub),
            "dev_m5_val_tokens": int(len(y_val)),
            "oof_cache_released": bool(should_release),
            "m6_top": dict(self.ctx_extractor.m6_top_diagnostics),
            "m5a_val_class_nll": float(self.m5a_oof.fit_diagnostics.get("best_val_class_nll", float("nan"))),
            "m5b_val_class_nll": float(cur_val_cls_nll),
            "m5a_val_within_nll": float(self.m5a_oof.fit_diagnostics.get("best_val_within_nll", float("nan"))),
            "m5b_val_within_nll": float(cur_val_w_nll),
            "active_class_stages": len(self.class_stages),
            "active_within_stages": len(self.within_stages),
            "class_stages": class_stage_diags,
            "within_stages": within_stage_diags,
        }
        del x_sub_bins, x_sub_std_f32, f_oof_cls, f_oof_within
        gc.collect()

    def _apply_boost_stages_chunk(
        self,
        lpc_s1: np.ndarray,
        lp_s1: np.ndarray,
        x_f64: np.ndarray,
    ) -> np.ndarray:
        """Apply all active class + within-class boost stages in ONE vectorized pass -> `(N, V) fp32`."""
        n = x_f64.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        if not self.class_stages and not self.within_stages:
            p_out = np.empty((n, self.vocab_size), dtype=np.float32)
            _run_parallel_chunks(_exp_norm_lp_range, n, lp_s1, p_out)
            return p_out

        x_std_f32 = ((x_f64 - self.x_mean[None, :]) * self.x_inv_std[None, :]).astype(np.float32)
        lpc_cur = lpc_s1.copy()
        for st in self.class_stages:
            delta_c = self._eval_stage_delta_tensor(st, x_f64, x_std_f32).double().cpu().numpy()
            lpc_cur += delta_c

        # Within-class logits start from lp_s1 (note: constant lpc_s1[c] cancels inside per-class log_softmax!)
        lp_w_cur = lp_s1.copy()
        for st in self.within_stages:
            delta_w = self._eval_stage_delta_tensor(st, x_f64, x_std_f32).double().cpu().numpy()
            lp_w_cur += delta_w

        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _combine_class_and_within_logprobs_range,
            n,
            lpc_cur,
            lp_w_cur,
            tok_to_c,
            self.k_mid,
            p_out,
        )
        return p_out

    # ---- Predictor Protocol ----

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base, ko, cl, r_stats = _s2b_predict_doc_rich(self.base_s2b, arr)
        f_ids = extract_context_feature_ids_doc(arr, self.classes)
        bins = _compute_conf_bin(ko, cl)
        x_doc = self.ctx_extractor.extract_doc_features(arr, ko, cl, r_stats)

        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        chunk = int(self.cfg.doc_chunk_tokens)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            lpc_s1, lp_s1 = self.m5a_oof.apply_class_and_within_logprobs(
                p_base[s0:s1], f_ids[s0:s1], bins[s0:s1]
            )
            p_out[s0:s1] = self._apply_boost_stages_chunk(lpc_s1, lp_s1, x_doc[s0:s1])
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        self.base_s2b.reset_batch(batch_size)
        self.ctx_extractor.reset_batch(batch_size)
        self._batch_size = int(batch_size)
        self._tok_hist = np.full((self._batch_size, self.cfg.hist_cap), -1, dtype=np.int32)
        self._pos = np.zeros(self._batch_size, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        assert self._tok_hist is not None and self._pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_base, ko, cl, r_stats = _s2b_step_predict_rich(self.base_s2b, idx.astype(np.int32))
        f_ids = extract_context_feature_ids_step(
            np.ascontiguousarray(self._tok_hist[idx], dtype=np.int32),
            np.ascontiguousarray(self._pos[idx], dtype=np.int32),
            self.classes,
        )
        bins = _compute_conf_bin(ko, cl)
        x_step = self.ctx_extractor.step_features_batch(idx, ko, cl, r_stats)
        lpc_s1, lp_s1 = self.m5a_oof.apply_class_and_within_logprobs(p_base, f_ids, bins)
        return self._apply_boost_stages_chunk(lpc_s1, lp_s1, x_step)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self._tok_hist is not None and self._pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.base_s2b.step_observe_batch(idx.astype(np.int32), toks)
        self.ctx_extractor.step_observe_batch(idx, toks)
        if len(idx) > 0:
            _step_observe_hist_numba(idx, toks, self._tok_hist, self._pos)
