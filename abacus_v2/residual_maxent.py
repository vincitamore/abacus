"""Module M5a: Strictly Convex Full-Batch L-BFGS Residual MaxEnt (`tier="tier1"`).

Implements the Step 2A contract ( Rule 1) for `residual_maxent.py`:
  - **100% Strictly Convex Full-Batch Deterministic L-BFGS (`scipy.optimize.minimize`,
    `method="L-BFGS-B"`, exact analytic gradients accumulated in float64) — ZERO mini-batch
    SGD, ZERO Adam, ZERO backprop through hidden layers, ZERO non-convex `U V^T` factorization.**
  - **MANDATORY Out-of-Sample Stacking Hygiene ( Rule 1)**:
      * Deterministically splits `dev_docs` 80% / 20% by whole documents into disjoint
        `dev_m5_fit` and `dev_m5_val` (zero `gate_docs` touch, zero `fit_docs` `M4` `dist=0`
        self-match leakage!).
      * Fits BOTH Sub-stage 1 (`M5a-ClassSparse`) and Sub-stage 2 (`M5a-FlatDense`) strictly
        on `dev_m5_fit` anchored on frozen out-of-sample `log P_Tier0(w | h)` from
        `s2_d_full_tier0` (`M1..M4`).
      * Selects L2 regularization `lambda` (including a zero-residual / `lambda=inf` guard)
        strictly on disjoint `dev_m5_val`.
  - **Sub-stage 1 (`M5a-ClassSparse`)**:
      * Exact `c_mid`-factored multinomial cross-entropy (`256` class logits + per-class
        within-class logits -> exact normalized `log P_s1(w | h) = log P_1(c | h) + log P_1(w | c, h)`).
      * Fits sparse residual weights `theta_c`, `b_c` and per-class `theta_w`, `b_w_local`
        via deterministic CSR SpMM + exact full-batch `L-BFGS-B`.
  - **Sub-stage 2 (`M5a-FlatDense`)**:
      * Deterministic strided `N_m5` sample from `dev_m5_fit` (`524_288` if RAM >= 100 GB
        else `262_144`; smoke: all `dev_m5_fit` tokens).
      * Caches exact frozen Sub-stage 1 log-probs in CPU `fp16` RAM (`~17 GB` A100 /
        `~8.6 GB` L4 / `< 4 MB` smoke) and streams `4,096`-tok chunks to GPU inside every
        exact full-batch `L-BFGS-B` closure over strictly convex linear parameters:
            `logits(t, w) = (1 + alpha_bin[bin(t)] + gate_w[w]) * log_p_s1(t, w)`
            `               + (q_sub[t] @ B) @ V_sub.T + b_w[w]`
        where `B in R^{d_b x d_b}`, `b_w in R^V`, `gate_w in R^V`, `alpha_bin in R^4` and
        `V_sub in R^{V x d_b}` is FROZEN (affine in all parameters -> unique global minimum!).
  - Strict determinism: `allow_tf32=False`, `det_mm`, `use_f64_inference` on CPU, strict
    `fp32` on CUDA, 0-ULP batch-vs-stream parity on CPU.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numba
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .dasan import configure_determinism, det_mm, use_f64_inference
from .logpmi_svd import (
    _bsearch_i64_2d,
    _get_sparse_skip_extractors,
    _rle_count_sorted_i64,
)


# ---------------------------------------------------------------------------
# Out-of-Sample Dev Split & Host RAM Detection
# ---------------------------------------------------------------------------

def split_dev_docs(
    dev_docs: Sequence[np.ndarray], frac_fit: float = 0.8
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Deterministically split `dev_docs` 80% / 20% by whole documents (`dev_m5_fit`, `dev_m5_val`)."""
    docs = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs]
    n = len(docs)
    if n <= 1:
        return list(docs), list(docs)
    n_fit = max(1, min(n - 1, int(round(frac_fit * n))))
    return docs[:n_fit], docs[n_fit:]


def detect_host_ram_gb() -> float:
    """Return total host physical RAM in GiB (cross-platform Linux/Windows/macOS)."""
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            pg_sz = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and pg_sz > 0:
                return float(pages * pg_sz) / float(1024 ** 3)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / float(1024 ** 3)
        except Exception:
            pass
    return 16.0


def _compute_conf_bin(kn_order: np.ndarray, cache_len: np.ndarray) -> np.ndarray:
    """Exact 4-bin context-confidence classifier matching CountGatedPoE.

    0: cache_match_len >= 2
    1: kn_order >= 4
    2: kn_order in {2, 3}
    3: kn_order <= 1
    """
    ko = np.asarray(kn_order, dtype=np.int32)
    cl = np.asarray(cache_len, dtype=np.int32)
    bins = np.full(len(ko), 3, dtype=np.int64)
    bins[(ko >= 2) & (ko <= 3)] = 2
    bins[ko >= 4] = 1
    bins[cl >= 2] = 0
    return bins


# ---------------------------------------------------------------------------
# Fast Deterministic Numba Helpers (Class Probs, Sparse Residual Lookup)
# ---------------------------------------------------------------------------

@numba.njit(cache=False)
def _gather_csr_rows_sum_numba(
    feat_idx: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_cols: int,
) -> np.ndarray:
    """Deterministically sum selected CSR rows into `(B, n_cols)` float64 -> float32."""
    b_cnt, f_act = feat_idx.shape
    out = np.zeros((b_cnt, n_cols), dtype=np.float64)
    for b in range(b_cnt):
        for m in range(f_act):
            fi = feat_idx[b, m]
            if fi >= 0:
                s = indptr[fi]
                e = indptr[fi + 1]
                for p in range(s, e):
                    out[b, indices[p]] += np.float64(data[p])
    return out


@numba.njit(cache=False)
def _gather_dense_rows_sum_numba(
    feat_idx: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Deterministically sum active rows of dense `theta (N_f, K)` in float64."""
    b_cnt, f_act = feat_idx.shape
    k_dim = theta.shape[1]
    out = np.zeros((b_cnt, k_dim), dtype=np.float64)
    for b in range(b_cnt):
        for m in range(f_act):
            fi = feat_idx[b, m]
            if fi >= 0:
                for c in range(k_dim):
                    out[b, c] += np.float64(theta[fi, c])
    return out


@numba.njit(cache=False)
def _sum_probs_by_class_numba(
    probs: np.ndarray,
    tok_to_c: np.ndarray,
    k_mid: int,
) -> np.ndarray:
    """Exact float64 class marginals `P_base(c | h) = sum_{w in c} P_base(w | h)`."""
    n, v = probs.shape
    out = np.zeros((n, k_mid), dtype=np.float64)
    for i in range(n):
        for w in range(v):
            out[i, tok_to_c[w]] += np.float64(probs[i, w])
    return out


@numba.njit(cache=False)
def _class_factored_log_softmax_numba(
    z_w: np.ndarray,
    log_p_c: np.ndarray,
    tok_to_c: np.ndarray,
    k_mid: int,
) -> np.ndarray:
    """Exact float64 per-class log-softmax: `log P_1(c(w)|h) + log_softmax_{w' in c(w)}(z_w)`."""
    n, v = z_w.shape
    out = np.empty((n, v), dtype=np.float64)
    c_max = np.empty(k_mid, dtype=np.float64)
    c_sum = np.empty(k_mid, dtype=np.float64)
    for i in range(n):
        for c in range(k_mid):
            c_max[c] = -1e300
            c_sum[c] = 0.0
        for w in range(v):
            c = tok_to_c[w]
            val = z_w[i, w]
            if val > c_max[c]:
                c_max[c] = val
        for w in range(v):
            c = tok_to_c[w]
            c_sum[c] += math.exp(z_w[i, w] - c_max[c])
        for c in range(k_mid):
            c_sum[c] = c_max[c] + math.log(max(c_sum[c], 1e-300))
        for w in range(v):
            c = tok_to_c[w]
            out[i, w] = log_p_c[i, c] + (z_w[i, w] - c_sum[c])
    return out


@numba.njit(cache=False)
def _step_observe_hist_numba(
    idx_np: np.ndarray,
    toks_np: np.ndarray,
    tok_hist: np.ndarray,
    pos: np.ndarray,
) -> None:
    cap = tok_hist.shape[1]
    for i in range(idx_np.shape[0]):
        slot = idx_np[i]
        for k in range(cap - 1):
            tok_hist[slot, k] = tok_hist[slot, k + 1]
        tok_hist[slot, cap - 1] = toks_np[i]
        pos[slot] += 1


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ResidualMaxEntConfig:
    d_bilinear: int = 256
    max_iter: int = 25
    class_max_iter: int = 25
    within_max_iter: int = 15
    min_class_feat_count: int = 5
    min_within_feat_count: int = 5
    max_class_features: int = 25_000
    max_within_features_per_class: int = 512
    n_m5_high_ram: int = 524_288
    n_m5_std_ram: int = 262_144
    high_ram_threshold_gb: float = 100.0
    class_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
    within_lambdas: tuple[float, ...] = (1e-2, 1e-1, 1.0)
    flat_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
    flat_chunk_tokens: int = 4_096
    doc_chunk_tokens: int = 1_024
    det_chunk_rows: int = 64
    hist_cap: int = 64
    dev_fit_frac: float = 0.8
    seed: int = 20261123
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "ResidualMaxEntConfig":
        return cls(
            d_bilinear=32,
            max_iter=8,
            class_max_iter=8,
            within_max_iter=6,
            min_class_feat_count=2,
            min_within_feat_count=2,
            max_class_features=2_048,
            max_within_features_per_class=64,
            n_m5_high_ram=16_384,
            n_m5_std_ram=16_384,
            class_lambdas=(1e-2, 1e-1, 1.0),
            within_lambdas=(1e-1, 1.0),
            flat_lambdas=(1e-2, 1e-1, 1.0),
            flat_chunk_tokens=1_024,
            doc_chunk_tokens=512,
            det_chunk_rows=16,
            hist_cap=64,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "ResidualMaxEntConfig":
        return cls(
            d_bilinear=256,
            max_iter=25,
            class_max_iter=25,
            within_max_iter=15,
            min_class_feat_count=5,
            min_within_feat_count=5,
            max_class_features=25_000,
            max_within_features_per_class=512,
            n_m5_high_ram=524_288,
            n_m5_std_ram=262_144,
            class_lambdas=(1e-3, 1e-2, 1e-1, 1.0),
            within_lambdas=(1e-2, 1e-1, 1.0),
            flat_lambdas=(1e-3, 1e-2, 1e-1, 1.0),
            flat_chunk_tokens=4_096,
            doc_chunk_tokens=1_024,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            hist_cap=64,
            device=device,
        )


# ---------------------------------------------------------------------------
# Full-Batch Convex L-BFGS-B Solvers (Zero Mini-Batch SGD / Zero Adam)
# ---------------------------------------------------------------------------

def _build_feature_csr(
    f_idx: np.ndarray, n_features: int
) -> sp.csr_matrix:
    """Build deterministic binary feature indicator CSR matrix `(N, n_features)`."""
    n, f_act = f_idx.shape
    if n == 0 or n_features == 0:
        return sp.csr_matrix((n, n_features), dtype=np.float32)
    mask = f_idx >= 0
    rows, _cols_slot = np.nonzero(mask)
    cols = f_idx[mask].astype(np.int32)
    data = np.ones(len(cols), dtype=np.float32)
    mat = sp.csr_matrix((data, (rows.astype(np.int32), cols)), shape=(n, n_features), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def _solve_sparse_multinomial_lbfgs(
    F_csr: sp.csr_matrix,
    base_lp: np.ndarray,
    targets: np.ndarray,
    lam: float,
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """True full-batch L-BFGS-B for strictly convex `log_softmax(base_lp + F @ Theta + b)`.

    Zero mini-batch SGD, zero Adam, exact float64 gradient over 100% of rows per eval.
    """
    n_samples, n_feat = F_csr.shape
    k_classes = base_lp.shape[1]
    F_T_csr = F_csr.T.tocsr()
    base64 = np.ascontiguousarray(base_lp, dtype=np.float64)
    y_idx = np.ascontiguousarray(targets, dtype=np.int64)
    inv_n = 1.0 / float(max(n_samples, 1))
    n_theta = n_feat * k_classes
    chunk = 65_536

    eval_count = 0

    def _loss_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal eval_count
        eval_count += 1
        theta = x_flat[:n_theta].reshape(n_feat, k_classes)
        bias = x_flat[n_theta:]

        g_theta = np.zeros((n_feat, k_classes), dtype=np.float64)
        g_bias = np.zeros(k_classes, dtype=np.float64)
        tot_nll = 0.0

        for s0 in range(0, n_samples, chunk):
            s1 = min(n_samples, s0 + chunk)
            F_c = F_csr[s0:s1]
            z = base64[s0:s1] + bias[None, :]
            if n_feat > 0 and F_c.nnz > 0:
                z = z + (F_c @ theta)
            z_max = z.max(axis=1, keepdims=True)
            z_shift = z - z_max
            exp_z = np.exp(z_shift)
            sum_exp = exp_z.sum(axis=1, keepdims=True)
            log_sum = np.log(sum_exp)
            lp = z_shift - log_sum
            yc = y_idx[s0:s1]
            rows_c = np.arange(s1 - s0, dtype=np.int64)
            tot_nll -= float(lp[rows_c, yc].sum())

            # Exact analytic gradient: dL/dz = P - one_hot(y)
            dz = exp_z / sum_exp
            dz[rows_c, yc] -= 1.0
            g_bias += dz.sum(axis=0)
            if n_feat > 0 and F_c.nnz > 0:
                g_theta += F_c.T @ dz

        loss = tot_nll * inv_n + 0.5 * lam * float(np.sum(theta * theta)) + 0.5 * (lam * 0.1) * float(np.sum(bias * bias))
        g_theta = g_theta * inv_n + lam * theta
        g_bias = g_bias * inv_n + (lam * 0.1) * bias
        grad = np.concatenate([g_theta.ravel(), g_bias])
        return float(loss), grad

    x0 = np.zeros(n_theta + k_classes, dtype=np.float64)
    res = scipy.optimize.minimize(
        _loss_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-7, "gtol": 1e-6},
    )
    theta_opt = res.x[:n_theta].reshape(n_feat, k_classes).astype(np.float32)
    bias_opt = res.x[n_theta:].astype(np.float32)
    info = {
        "optimizer": "L-BFGS-B",
        "full_batch": True,
        "nit": int(res.nit),
        "nfev": int(eval_count),
        "final_loss": float(res.fun),
        "success": bool(res.success),
    }
    return theta_opt, bias_opt, info


# ---------------------------------------------------------------------------
# ResidualMaxEntPredictor (M5a, Tier 1)
# ---------------------------------------------------------------------------

class ResidualMaxEntPredictor:
    """Module M5a: Strictly Convex Full-Batch L-BFGS Residual MaxEnt (`tier="tier1"`)."""

    def __init__(
        self,
        cfg: Optional[ResidualMaxEntConfig] = None,
        *,
        base_predictor: Optional[Any] = None,
        m3: Optional[Any] = None,
        classes: Optional[Any] = None,
        name: str = "s2_e_maxent_t1",
    ) -> None:
        self.cfg = cfg if cfg is not None else ResidualMaxEntConfig()
        self.base_predictor = base_predictor
        self.m3 = m3
        self.classes = classes
        self.name = name
        self.tier: str = "tier1"
        self.device: str = self.cfg.device
        self._device = torch.device(self.cfg.device)
        self.vocab_size: int = 0
        self.d_b: int = 0
        self.k_mid: int = 0

        # Sub-stage 1 (ClassSparse) artifacts
        self.class_feat_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.theta_c: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.b_c: np.ndarray = np.empty(0, dtype=np.float32)
        self.use_class_sparse: bool = False

        self.within_feat_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.within_indptr: np.ndarray = np.zeros(1, dtype=np.int64)
        self.within_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.within_data: np.ndarray = np.empty(0, dtype=np.float32)
        self.b_w_local: np.ndarray = np.empty(0, dtype=np.float32)
        self.use_within_sparse: bool = False

        # Sub-stage 2 (FlatDense) artifacts — strictly convex linear parameterization!
        self.B_mat: Optional[torch.Tensor] = None       # (d_b, d_b) fp32 on device
        self.V_sub_T: Optional[torch.Tensor] = None     # (d_b, V) fp32 contiguous on device
        self.V_sub: Optional[torch.Tensor] = None       # (V, d_b) fp32 contiguous on device
        self.b_w_flat: Optional[torch.Tensor] = None    # (V,) fp32 on device
        self.gate_w: Optional[torch.Tensor] = None      # (V,) fp32 on device
        self.alpha_bin: Optional[torch.Tensor] = None   # (4,) fp32 on device
        self.use_flat_dense: bool = False

        # Diagnostics & audit trail
        self.fit_diagnostics: dict[str, Any] = {}
        self.dev_m5_val_nll_base: float = float("nan")
        self.dev_m5_val_nll_stage1: float = float("nan")
        self.dev_m5_val_nll_stage2: float = float("nan")

        # Streaming state (right-aligned history matching `sparse_skip`)
        self._batch_size: int = 0
        self._tok_hist: Optional[np.ndarray] = None
        self._pos: Optional[np.ndarray] = None
        self._extract_doc_fn = None
        self._extract_step_fn = None

    def _ensure_extractors(self) -> None:
        if self._extract_doc_fn is None or self._extract_step_fn is None:
            self._extract_doc_fn, self._extract_step_fn = _get_sparse_skip_extractors()

    def _extract_base_doc_outputs(
        self, doc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_base (N,V) fp32, kn_order (N,) i8, cache_len (N,) i16, q_doc (N,r) fp32)`."""
        assert self.base_predictor is not None and self.m3 is not None
        if hasattr(self.base_predictor, "predict_doc_tier0_full"):
            return self.base_predictor.predict_doc_tier0_full(doc)
        p_base = np.asarray(self.base_predictor.predict_doc_probs(doc), dtype=np.float32)
        q_doc = np.asarray(self.m3.extract_doc_keys(doc), dtype=np.float32)
        n = len(doc)
        kn_order = np.zeros(n, dtype=np.int8)
        cache_len = np.zeros(n, dtype=np.int16)
        return p_base, kn_order, cache_len, q_doc

    def _apply_stage1_logprobs_from_lp_np(
        self,
        log_p_base: np.ndarray,
        log_p_base_c: np.ndarray,
        f_ids: np.ndarray,
    ) -> np.ndarray:
        """Apply Sub-stage 1 exact `c_mid`-factored sparse residual directly in log-prob space."""
        assert self.classes is not None
        lp64 = np.ascontiguousarray(log_p_base, dtype=np.float64)
        n, v = lp64.shape
        if (not self.use_class_sparse) and (not self.use_within_sparse):
            m = lp64.max(axis=1, keepdims=True)
            return lp64 - m - np.log(np.exp(lp64 - m).sum(axis=1, keepdims=True))

        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        k_mid = self.k_mid
        lpc64 = np.ascontiguousarray(log_p_base_c, dtype=np.float64)

        if self.use_class_sparse:
            fc_idx = _bsearch_i64_2d(np.ascontiguousarray(f_ids, dtype=np.int64), self.class_feat_keys)
            delta_c = _gather_dense_rows_sum_numba(fc_idx, self.theta_c)
            z_c = lpc64 + delta_c + self.b_c.astype(np.float64)[None, :]
        else:
            z_c = lpc64
        zc_max = z_c.max(axis=1, keepdims=True)
        log_p_c = z_c - zc_max - np.log(np.exp(z_c - zc_max).sum(axis=1, keepdims=True))

        if self.use_within_sparse:
            fw_idx = _bsearch_i64_2d(np.ascontiguousarray(f_ids, dtype=np.int64), self.within_feat_keys)
            delta_w = _gather_csr_rows_sum_numba(
                fw_idx, self.within_indptr, self.within_indices, self.within_data, v
            )
            z_w = lp64 + delta_w + self.b_w_local.astype(np.float64)[None, :]
        else:
            z_w = lp64

        # Exact per-class log_softmax: log P_s1(w | h) = log P_1(c(w) | h) + log P_1(w | c(w), h)
        return _class_factored_log_softmax_numba(z_w, log_p_c, tok_to_c, k_mid)

    def _apply_stage1_logprobs_np(
        self,
        p_base: np.ndarray,
        f_ids: np.ndarray,
    ) -> np.ndarray:
        """Apply Sub-stage 1 exact `c_mid`-factored sparse residual -> `(N, V) float64` log-probs."""
        assert self.classes is not None
        log_p_base = np.log(np.maximum(p_base.astype(np.float64), 1e-12))
        if (not self.use_class_sparse) and (not self.use_within_sparse):
            m = log_p_base.max(axis=1, keepdims=True)
            return log_p_base - m - np.log(np.exp(log_p_base - m).sum(axis=1, keepdims=True))

        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        p_base_c = _sum_probs_by_class_numba(
            np.ascontiguousarray(p_base, dtype=np.float32), tok_to_c, self.k_mid
        )
        log_p_base_c = np.log(np.maximum(p_base_c, 1e-12))
        return self._apply_stage1_logprobs_from_lp_np(log_p_base, log_p_base_c, f_ids)

    def _apply_stage2_probs_tensor(
        self,
        log_p_s1_t: torch.Tensor,
        q_sub_t: torch.Tensor,
        bins_t: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Sub-stage 2 exact flat V-way strictly convex linear residual -> normalized fp32 probs."""
        use_f64 = use_f64_inference(log_p_s1_t.device)
        if not self.use_flat_dense:
            if use_f64:
                return F.softmax(log_p_s1_t.double(), dim=-1).float()
            return F.softmax(log_p_s1_t.float(), dim=-1)

        assert (
            self.B_mat is not None
            and self.V_sub_T is not None
            and self.b_w_flat is not None
            and self.gate_w is not None
            and self.alpha_bin is not None
        )
        # Strict deterministic fp32 det_mm for bilinear term
        h_bil = det_mm(q_sub_t, self.B_mat, self.cfg.det_chunk_rows)
        bil_logits = det_mm(h_bil, self.V_sub_T, self.cfg.det_chunk_rows)

        if use_f64:
            lp64 = log_p_s1_t.double()
            scale = 1.0 + self.alpha_bin.double()[bins_t][:, None] + self.gate_w.double()[None, :]
            logits = scale * lp64 + bil_logits.double() + self.b_w_flat.double()[None, :]
            return F.softmax(logits, dim=-1).float()

        lp32 = log_p_s1_t.float()
        scale = 1.0 + self.alpha_bin[bins_t][:, None] + self.gate_w[None, :]
        logits = scale * lp32 + bil_logits + self.b_w_flat[None, :]
        return F.softmax(logits, dim=-1)

    def _stream_extract_dev_buffers(
        self,
        docs: list[np.ndarray],
        max_flat_tokens: int,
    ) -> dict[str, Any]:
        """Stream docs ONE at a time so full `(N_doc, V)` fp32 probs are freed immediately.

        Keeps peak CPU RAM <= ~12.5 GB on L4 / <= ~21 GB on A100 (instead of ~94 GB!).
        """
        self._ensure_extractors()
        assert self._extract_doc_fn is not None and self.classes is not None
        tok_to_c = np.ascontiguousarray(self.classes.tok_to_c_mid, dtype=np.int32)
        k_mid = self.k_mid
        v = self.vocab_size
        d_b = self.d_b

        total_toks = int(sum(len(d) for d in docs))
        n_flat = min(total_toks, int(max_flat_tokens))
        if total_toks <= n_flat:
            sel_global = np.arange(total_toks, dtype=np.int64)
        else:
            sel_global = np.linspace(0, total_toks - 1, n_flat, dtype=np.int64)

        all_y = np.concatenate(docs, axis=0).astype(np.int32) if total_toks > 0 else np.empty(0, dtype=np.int32)
        all_yc = tok_to_c[all_y] if total_toks > 0 else np.empty(0, dtype=np.int32)
        all_fids = np.empty((total_toks, 18), dtype=np.int64)
        all_lpc = np.empty((total_toks, k_mid), dtype=np.float32)

        # Pre-allocate compact per-class within-class base log-probs (fp16: ~184 MB total across 1.4M tok!)
        cls_counts = np.bincount(all_yc, minlength=k_mid).astype(np.int64) if total_toks > 0 else np.zeros(k_mid, dtype=np.int64)
        within_lp_list: list[np.ndarray] = [
            np.empty((int(cls_counts[c]), len(self.classes.mid_members[c])), dtype=np.float16)
            for c in range(k_mid)
        ]
        within_pos_list: list[np.ndarray] = [
            np.empty(int(cls_counts[c]), dtype=np.int64) for c in range(k_mid)
        ]
        within_cursor = np.zeros(k_mid, dtype=np.int64)

        # Compact fp16 LOG-PROB buffer ONLY for the strided n_flat subset (<= 17 GB A100 / <= 8.6 GB L4)
        # Storing log-probs in fp16 eliminates linear-prob subnormal underflow (< 5.96e-8) on V=16384 tails!
        flat_lpbase_fp16 = np.empty((n_flat, v), dtype=np.float16)
        flat_fids = np.empty((n_flat, 18), dtype=np.int64)
        flat_q = np.empty((n_flat, d_b), dtype=np.float32)
        flat_bins = np.empty(n_flat, dtype=np.int64)
        flat_y = np.empty(n_flat, dtype=np.int64)
        base_nll_sum = 0.0

        doc_start = 0
        sel_ptr = 0
        for d in docs:
            ln = len(d)
            if ln == 0:
                continue
            doc_end = doc_start + ln
            pb, ko, cl, qd = self._extract_base_doc_outputs(d)
            f_doc = self._extract_doc_fn(d, self.classes)
            if f_doc.shape[1] != all_fids.shape[1]:
                all_fids = np.empty((total_toks, f_doc.shape[1]), dtype=np.int64)
                flat_fids = np.empty((n_flat, f_doc.shape[1]), dtype=np.int64)
            all_fids[doc_start:doc_end] = f_doc

            p_c = _sum_probs_by_class_numba(pb, tok_to_c, k_mid)
            all_lpc[doc_start:doc_end] = np.log(np.maximum(p_c, 1e-12)).astype(np.float32)
            base_nll_sum -= float(np.log(np.maximum(pb[np.arange(ln), d].astype(np.float64), 1e-12)).sum())

            # Extract within-class normalized log-probs per class for this doc only
            yc_doc = tok_to_c[d]
            for c in np.unique(yc_doc):
                ci = int(c)
                members = self.classes.mid_members[ci]
                if len(members) <= 1:
                    continue
                loc_c = np.nonzero(yc_doc == ci)[0]
                m_cnt = len(loc_c)
                cur = int(within_cursor[ci])
                sub_p = pb[loc_c][:, members].astype(np.float64)
                lp = np.log(np.maximum(sub_p, 1e-12))
                lm = lp.max(axis=1, keepdims=True)
                lp_norm = lp - lm - np.log(np.exp(lp - lm).sum(axis=1, keepdims=True))
                within_lp_list[ci][cur : cur + m_cnt] = lp_norm.astype(np.float16)
                within_pos_list[ci][cur : cur + m_cnt] = loc_c + doc_start
                within_cursor[ci] = cur + m_cnt

            # Copy strided flat subset log-probs into fp16 cache (zero tail underflow!), then free pb!
            sel_end = sel_ptr
            while sel_end < n_flat and sel_global[sel_end] < doc_end:
                sel_end += 1
            if sel_end > sel_ptr:
                loc = sel_global[sel_ptr:sel_end] - doc_start
                flat_lpbase_fp16[sel_ptr:sel_end] = np.log(
                    np.maximum(pb[loc].astype(np.float64), 1e-12)
                ).astype(np.float16)
                flat_fids[sel_ptr:sel_end] = f_doc[loc]
                flat_q[sel_ptr:sel_end] = qd[loc, :d_b]
                flat_bins[sel_ptr:sel_end] = _compute_conf_bin(ko[loc], cl[loc])
                flat_y[sel_ptr:sel_end] = d[loc]
                sel_ptr = sel_end

            del pb, ko, cl, qd, f_doc
            doc_start = doc_end

        flat_lpc = all_lpc[sel_global] if n_flat > 0 else np.empty((0, k_mid), dtype=np.float32)
        return {
            "total_toks": total_toks,
            "y": all_y,
            "yc": all_yc,
            "fids": all_fids,
            "lpc": all_lpc,
            "within_lp": within_lp_list,
            "within_pos": within_pos_list,
            "base_nll_mean": base_nll_sum / max(total_toks, 1),
            "n_flat": n_flat,
            "flat_lpbase_fp16": flat_lpbase_fp16,
            "flat_lpc": flat_lpc,
            "flat_fids": flat_fids,
            "flat_q": flat_q,
            "flat_bins": flat_bins,
            "flat_y": flat_y,
        }

    def _fit_stage1_class_sparse(
        self,
        fit_buf: dict[str, Any],
        val_buf: dict[str, Any],
    ) -> None:
        """Fit Sub-stage 1 exact `c_mid`-factored sparse residual on `dev_m5_fit`, tune lambda on `dev_m5_val`."""
        assert self.classes is not None
        k_mid = self.k_mid

        fit_fids = fit_buf["fids"]
        fit_y = fit_buf["y"]
        fit_yc = fit_buf["yc"]
        fit_lpc = fit_buf["lpc"]

        val_fids = val_buf["fids"]
        val_y = val_buf["y"]
        val_yc = val_buf["yc"]
        val_lpc = val_buf["lpc"]

        # 1A. Active features on dev_m5_fit for class model
        valid_f = fit_fids[fit_fids >= 0]
        if len(valid_f) > 0:
            valid_f = np.sort(valid_f)
            uk, uc = _rle_count_sorted_i64(valid_f, self.cfg.min_class_feat_count)
            if len(uk) > self.cfg.max_class_features:
                sel = np.lexsort((uk, -uc))[: self.cfg.max_class_features]
                uk = np.sort(uk[sel])
            self.class_feat_keys = np.ascontiguousarray(uk, dtype=np.int64)
        else:
            self.class_feat_keys = np.empty(0, dtype=np.int64)

        n_fc = len(self.class_feat_keys)
        fit_fc_idx = _bsearch_i64_2d(fit_fids, self.class_feat_keys)
        val_fc_idx = _bsearch_i64_2d(val_fids, self.class_feat_keys)
        F_fit_c = _build_feature_csr(fit_fc_idx, n_fc)
        F_val_c = _build_feature_csr(val_fc_idx, n_fc)

        def _eval_class_nll(theta_c: np.ndarray, b_c: np.ndarray) -> float:
            z = val_lpc.astype(np.float64) + b_c.astype(np.float64)[None, :]
            if n_fc > 0 and F_val_c.nnz > 0:
                z = z + (F_val_c @ theta_c.astype(np.float64))
            zm = z.max(axis=1, keepdims=True)
            lp = z - zm - np.log(np.exp(z - zm).sum(axis=1, keepdims=True))
            return float(-lp[np.arange(len(val_yc)), val_yc].mean())

        base_c_nll = _eval_class_nll(
            np.zeros((n_fc, k_mid), dtype=np.float32), np.zeros(k_mid, dtype=np.float32)
        )
        best_c_nll = base_c_nll
        best_c_lam: Optional[float] = None
        best_theta_c = np.zeros((n_fc, k_mid), dtype=np.float32)
        best_b_c = np.zeros(k_mid, dtype=np.float32)
        best_c_info: dict[str, Any] = {"optimizer": "L-BFGS-B", "selected_lambda": None, "zero_residual_kept": True}

        for lam in self.cfg.class_lambdas:
            tc, bc, info = _solve_sparse_multinomial_lbfgs(
                F_fit_c, fit_lpc, fit_yc, float(lam), self.cfg.class_max_iter
            )
            vnll = _eval_class_nll(tc, bc)
            if vnll < best_c_nll - 1e-6:
                best_c_nll = vnll
                best_c_lam = float(lam)
                best_theta_c = tc
                best_b_c = bc
                best_c_info = {**info, "selected_lambda": float(lam), "zero_residual_kept": False}

        self.theta_c = best_theta_c
        self.b_c = best_b_c
        self.use_class_sparse = best_c_lam is not None

        # 1B. Within-class exact sparse residual: select ONE global `within_lam` across ALL
        # classes jointly on `dev_m5_val` (eliminating per-class selection bias!).
        within_lams = [float(l) for l in self.cfg.within_lambdas]
        lam_val_nll_sum = np.zeros(len(within_lams), dtype=np.float64)
        base_val_nll_sum = 0.0
        total_val_within_toks = 0
        within_total_evals = 0

        # Store per-lambda solutions compactly across classes (each is tiny)
        cand_bw_local = [np.zeros(self.vocab_size, dtype=np.float32) for _ in within_lams]
        cand_fkeys: list[list[np.ndarray]] = [[] for _ in within_lams]
        cand_cols: list[list[np.ndarray]] = [[] for _ in within_lams]
        cand_vals: list[list[np.ndarray]] = [[] for _ in within_lams]

        active_within_classes = 0
        for c in range(k_mid):
            members = self.classes.mid_members[c]
            m_c = len(members)
            if m_c <= 1:
                continue
            fit_pos_c = fit_buf["within_pos"][c]
            val_pos_c = val_buf["within_pos"][c]
            if len(fit_pos_c) < 2 * self.cfg.min_within_feat_count or len(val_pos_c) == 0:
                continue
            active_within_classes += 1

            fids_fc = fit_fids[fit_pos_c]
            fids_vc = val_fids[val_pos_c]
            y_loc_f = self.classes.mid_local_idx[fit_y[fit_pos_c]].astype(np.int64)
            y_loc_v = self.classes.mid_local_idx[val_y[val_pos_c]].astype(np.int64)

            vf = fids_fc[fids_fc >= 0]
            if len(vf) > 0:
                vf = np.sort(vf)
                uk_c, uc_c = _rle_count_sorted_i64(vf, self.cfg.min_within_feat_count)
                if len(uk_c) > self.cfg.max_within_features_per_class:
                    sel = np.lexsort((uk_c, -uc_c))[: self.cfg.max_within_features_per_class]
                    uk_c = np.sort(uk_c[sel])
                fkeys_c = np.ascontiguousarray(uk_c, dtype=np.int64)
            else:
                fkeys_c = np.empty(0, dtype=np.int64)

            n_fw_c = len(fkeys_c)
            lp_base_f = fit_buf["within_lp"][c].astype(np.float32)
            lp_base_v = val_buf["within_lp"][c].astype(np.float32)
            F_fc = _build_feature_csr(_bsearch_i64_2d(fids_fc, fkeys_c), n_fw_c)
            F_vc = _build_feature_csr(_bsearch_i64_2d(fids_vc, fkeys_c), n_fw_c)

            n_vc = len(y_loc_v)
            total_val_within_toks += n_vc
            base_val_nll_sum += float(-lp_base_v[np.arange(n_vc), y_loc_v].sum())

            for li, lam in enumerate(within_lams):
                tw, bw, w_info = _solve_sparse_multinomial_lbfgs(
                    F_fc, lp_base_f, y_loc_f, lam, self.cfg.within_max_iter
                )
                within_total_evals += int(w_info["nfev"])
                zv = lp_base_v.astype(np.float64) + bw.astype(np.float64)[None, :]
                if n_fw_c > 0 and F_vc.nnz > 0:
                    zv = zv + (F_vc @ tw.astype(np.float64))
                zm = zv.max(axis=1, keepdims=True)
                lpv = zv - zm - np.log(np.exp(zv - zm).sum(axis=1, keepdims=True))
                lam_val_nll_sum[li] += float(-lpv[np.arange(n_vc), y_loc_v].sum())

                cand_bw_local[li][members] = bw
                if n_fw_c > 0:
                    nz_r, nz_c = np.nonzero(np.abs(tw) > 1e-7)
                    if len(nz_r) > 0:
                        cand_fkeys[li].append(fkeys_c[nz_r])
                        cand_cols[li].append(members[nz_c].astype(np.int32))
                        cand_vals[li].append(tw[nz_r, nz_c].astype(np.float32))

        base_w_nll = base_val_nll_sum / max(total_val_within_toks, 1)
        best_w_nll = base_w_nll
        best_w_li: Optional[int] = None
        for li in range(len(within_lams)):
            vnll = lam_val_nll_sum[li] / max(total_val_within_toks, 1)
            if vnll < best_w_nll - 1e-6:
                best_w_nll = vnll
                best_w_li = li

        if best_w_li is not None:
            self.use_within_sparse = True
            self.b_w_local = cand_bw_local[best_w_li]
            if cand_fkeys[best_w_li]:
                fk_cat = np.concatenate(cand_fkeys[best_w_li])
                col_cat = np.concatenate(cand_cols[best_w_li])
                val_cat = np.concatenate(cand_vals[best_w_li])
                uniq_fk, inv_fk = np.unique(fk_cat, return_inverse=True)
                self.within_feat_keys = np.ascontiguousarray(uniq_fk, dtype=np.int64)
                csr_w = sp.csr_matrix(
                    (val_cat, (inv_fk.astype(np.int32), col_cat)),
                    shape=(len(uniq_fk), self.vocab_size),
                    dtype=np.float32,
                )
                csr_w.sum_duplicates()
                self.within_indptr = np.ascontiguousarray(csr_w.indptr, dtype=np.int64)
                self.within_indices = np.ascontiguousarray(csr_w.indices, dtype=np.int32)
                self.within_data = np.ascontiguousarray(csr_w.data, dtype=np.float32)
            else:
                self.within_feat_keys = np.empty(0, dtype=np.int64)
                self.within_indptr = np.zeros(1, dtype=np.int64)
                self.within_indices = np.empty(0, dtype=np.int32)
                self.within_data = np.empty(0, dtype=np.float32)
        else:
            self.use_within_sparse = False
            self.b_w_local = np.zeros(self.vocab_size, dtype=np.float32)
            self.within_feat_keys = np.empty(0, dtype=np.int64)
            self.within_indptr = np.zeros(1, dtype=np.int64)
            self.within_indices = np.empty(0, dtype=np.int32)
            self.within_data = np.empty(0, dtype=np.float32)

        self.fit_diagnostics["stage1_class_sparse"] = {
            "base_val_class_nll": base_c_nll,
            "best_val_class_nll": best_c_nll,
            "n_class_features": n_fc,
            "class_lbfgs": best_c_info,
            "base_val_within_nll": base_w_nll,
            "best_val_within_nll": best_w_nll,
            "within_selected_lambda": (within_lams[best_w_li] if best_w_li is not None else None),
            "within_active_classes": active_within_classes,
            "within_total_classes": k_mid,
            "within_total_lbfgs_evals": within_total_evals,
            "within_nnz": int(len(self.within_data)),
        }

    def _fit_stage2_flat_dense(
        self,
        fit_buf: dict[str, Any],
        val_buf: dict[str, Any],
        ram_gb: float,
    ) -> None:
        """Fit Sub-stage 2 exact flat V-way strictly convex linear `(B, b_w, gate_w, alpha_bin)` via L-BFGS-B."""
        assert self.m3 is not None and self.classes is not None
        dev = self._device
        v = self.vocab_size
        d_b = self.d_b

        # Transform cached fp16 base log-probs IN-PLACE into frozen Stage 1 log-probs (zero tail underflow!)
        n_m5 = int(fit_buf["n_flat"])
        lp_s1_fit_fp16: np.ndarray = fit_buf["flat_lpbase_fp16"]
        flat_lpc_fit: np.ndarray = fit_buf["flat_lpc"]
        flat_fids_fit: np.ndarray = fit_buf["flat_fids"]
        q_fit_np: np.ndarray = fit_buf["flat_q"]
        bins_fit_np: np.ndarray = fit_buf["flat_bins"]
        y_fit_np: np.ndarray = fit_buf["flat_y"]

        s1_chunk = 2_048
        for s0 in range(0, n_m5, s1_chunk):
            s1 = min(n_m5, s0 + s1_chunk)
            lp_base_c = lp_s1_fit_fp16[s0:s1].astype(np.float64)
            lp_s1_c = self._apply_stage1_logprobs_from_lp_np(
                lp_base_c, flat_lpc_fit[s0:s1].astype(np.float64), flat_fids_fit[s0:s1]
            )
            lp_s1_fit_fp16[s0:s1] = lp_s1_c.astype(np.float16)

        total_val_toks = int(val_buf["n_flat"])
        lp_s1_val_fp16: np.ndarray = val_buf["flat_lpbase_fp16"]
        flat_lpc_val: np.ndarray = val_buf["flat_lpc"]
        flat_fids_val: np.ndarray = val_buf["flat_fids"]
        q_val_np: np.ndarray = val_buf["flat_q"]
        bins_val_np: np.ndarray = val_buf["flat_bins"]
        y_val_np: np.ndarray = val_buf["flat_y"]

        base_val_nll_sum = 0.0
        s1_val_nll_sum = 0.0
        for s0 in range(0, total_val_toks, s1_chunk):
            s1 = min(total_val_toks, s0 + s1_chunk)
            lp_base_c = lp_s1_val_fp16[s0:s1].astype(np.float64)
            yc_s = y_val_np[s0:s1]
            rows_c = np.arange(s1 - s0, dtype=np.int64)
            base_val_nll_sum -= float(lp_base_c[rows_c, yc_s].sum())
            lp_s1_c = self._apply_stage1_logprobs_from_lp_np(
                lp_base_c, flat_lpc_val[s0:s1].astype(np.float64), flat_fids_val[s0:s1]
            )
            s1_val_nll_sum -= float(lp_s1_c[rows_c, yc_s].sum())
            lp_s1_val_fp16[s0:s1] = lp_s1_c.astype(np.float16)

        self.dev_m5_val_nll_base = base_val_nll_sum / max(total_val_toks, 1)
        self.dev_m5_val_nll_stage1 = s1_val_nll_sum / max(total_val_toks, 1)

        # Frozen V_sub (V, d_b) from M3_res (strictly linear in B -> globally convex!)
        V_sub_np = np.ascontiguousarray(self.m3.V_tgt_np[:, :d_b], dtype=np.float32)
        v_rms = float(np.sqrt(np.mean(V_sub_np.astype(np.float64) ** 2) + 1e-8))
        V_sub_np = (V_sub_np / v_rms).astype(np.float32)
        self.V_sub = torch.from_numpy(V_sub_np).to(dev, dtype=torch.float32).contiguous()
        self.V_sub_T = self.V_sub.T.contiguous()

        n_B = d_b * d_b
        n_params = n_B + v + v + 4
        chunk = int(self.cfg.flat_chunk_tokens)
        det_c = int(self.cfg.det_chunk_rows)
        inv_n = 1.0 / float(max(n_m5, 1))

        def _unpack(x_flat: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B_t = torch.from_numpy(x_flat[:n_B].reshape(d_b, d_b).astype(np.float32)).to(dev).contiguous()
            b_t = torch.from_numpy(x_flat[n_B : n_B + v].astype(np.float32)).to(dev)
            g_t = torch.from_numpy(x_flat[n_B + v : n_B + 2 * v].astype(np.float32)).to(dev)
            a_t = torch.from_numpy(x_flat[n_B + 2 * v :].astype(np.float32)).to(dev)
            return B_t, b_t, g_t, a_t

        def _eval_val_nll(x_flat: np.ndarray) -> float:
            B_t, b_t, g_t, a_t = _unpack(x_flat)
            tot = 0.0
            for s0 in range(0, total_val_toks, chunk):
                s1 = min(total_val_toks, s0 + chunk)
                lp_b = torch.from_numpy(lp_s1_val_fp16[s0:s1]).to(dev, dtype=torch.float32)
                qc = torch.from_numpy(q_val_np[s0:s1]).to(dev, dtype=torch.float32)
                bc = torch.from_numpy(bins_val_np[s0:s1]).to(dev, dtype=torch.int64)
                yc = torch.from_numpy(y_val_np[s0:s1]).to(dev, dtype=torch.int64)
                h = det_mm(qc, B_t, det_c)
                bil = det_mm(h, self.V_sub_T, det_c)
                scale = 1.0 + a_t[bc][:, None] + g_t[None, :]
                logits = scale * lp_b + bil + b_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot -= float(log_p[torch.arange(s1 - s0, device=dev), yc].double().sum().item())
            return tot / max(total_val_toks, 1)

        def _run_flat_lbfgs(lam: float) -> tuple[np.ndarray, dict[str, Any]]:
            eval_cnt = 0

            def _closure(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
                nonlocal eval_cnt
                eval_cnt += 1
                B_t, b_t, g_t, a_t = _unpack(x_flat)
                g_B = torch.zeros((d_b, d_b), dtype=torch.float64, device=dev)
                g_b = torch.zeros((v,), dtype=torch.float64, device=dev)
                g_g = torch.zeros((v,), dtype=torch.float64, device=dev)
                g_a = torch.zeros((4,), dtype=torch.float64, device=dev)
                tot_nll = 0.0

                for s0 in range(0, n_m5, chunk):
                    s1 = min(n_m5, s0 + chunk)
                    m_c = s1 - s0
                    lp_b = torch.from_numpy(lp_s1_fit_fp16[s0:s1]).to(dev, dtype=torch.float32)
                    qc = torch.from_numpy(q_fit_np[s0:s1]).to(dev, dtype=torch.float32)
                    bc = torch.from_numpy(bins_fit_np[s0:s1]).to(dev, dtype=torch.int64)
                    yc = torch.from_numpy(y_fit_np[s0:s1]).to(dev, dtype=torch.int64)

                    h = det_mm(qc, B_t, det_c)
                    bil = det_mm(h, self.V_sub_T, det_c)
                    scale = 1.0 + a_t[bc][:, None] + g_t[None, :]
                    logits = scale * lp_b + bil + b_t[None, :]
                    log_p = F.log_softmax(logits, dim=-1)
                    rows_c = torch.arange(m_c, device=dev)
                    tot_nll -= float(log_p[rows_c, yc].double().sum().item())

                    # Exact analytic gradient (ZERO autograd!)
                    dz = log_p.exp()
                    dz[rows_c, yc] -= 1.0
                    g_b += dz.sum(dim=0).double()
                    dz_lp = dz * lp_b
                    g_g += dz_lp.sum(dim=0).double()
                    row_a = dz_lp.sum(dim=1).double()
                    for b_id in range(4):
                        mb = bc == b_id
                        if mb.any():
                            g_a[b_id] += row_a[mb].sum()
                    dH = det_mm(dz, self.V_sub, det_c)
                    g_B += (qc.T @ dH).double()

                B_f64 = x_flat[:n_B]
                b_f64 = x_flat[n_B : n_B + v]
                g_f64 = x_flat[n_B + v : n_B + 2 * v]
                a_f64 = x_flat[n_B + 2 * v :]
                reg = (
                    0.5 * lam * float(np.dot(B_f64, B_f64) + np.dot(b_f64, b_f64) + np.dot(g_f64, g_f64))
                    + 0.5 * (lam * 0.1) * float(np.dot(a_f64, a_f64))
                )
                loss = tot_nll * inv_n + reg
                grad_B = g_B.cpu().numpy().ravel() * inv_n + lam * B_f64
                grad_b = g_b.cpu().numpy() * inv_n + lam * b_f64
                grad_g = g_g.cpu().numpy() * inv_n + lam * g_f64
                grad_a = g_a.cpu().numpy() * inv_n + (lam * 0.1) * a_f64
                return float(loss), np.concatenate([grad_B, grad_b, grad_g, grad_a])

            x0 = np.zeros(n_params, dtype=np.float64)
            bounds = [(None, None)] * (n_B + v) + [(-0.75, 1.5)] * v + [(-0.75, 1.5)] * 4
            res = scipy.optimize.minimize(
                _closure,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": int(self.cfg.max_iter), "ftol": 1e-7, "gtol": 1e-6},
            )
            return res.x, {
                "optimizer": "L-BFGS-B",
                "full_batch": True,
                "nit": int(res.nit),
                "nfev": int(eval_cnt),
                "final_loss": float(res.fun),
                "success": bool(res.success),
            }

        best_val_nll = _eval_val_nll(np.zeros(n_params, dtype=np.float64))
        best_lam: Optional[float] = None
        best_x = np.zeros(n_params, dtype=np.float64)
        best_info: dict[str, Any] = {"optimizer": "L-BFGS-B", "selected_lambda": None, "zero_residual_kept": True}

        for lam in self.cfg.flat_lambdas:
            x_opt, info = _run_flat_lbfgs(float(lam))
            vnll = _eval_val_nll(x_opt)
            if vnll < best_val_nll - 1e-6:
                best_val_nll = vnll
                best_lam = float(lam)
                best_x = x_opt
                best_info = {**info, "selected_lambda": float(lam), "zero_residual_kept": False}

        self.dev_m5_val_nll_stage2 = best_val_nll
        self.use_flat_dense = best_lam is not None
        self.B_mat, self.b_w_flat, self.gate_w, self.alpha_bin = _unpack(best_x)
        self.fit_diagnostics["stage2_flat_dense"] = {
            "host_ram_gb": round(ram_gb, 2),
            "n_m5_tokens": int(n_m5),
            "n_val_tokens": int(total_val_toks),
            "d_bilinear": int(d_b),
            "n_params": int(n_params),
            "val_nll_base": float(self.dev_m5_val_nll_base),
            "val_nll_stage1": float(self.dev_m5_val_nll_stage1),
            "val_nll_stage2": float(self.dev_m5_val_nll_stage2),
            "lbfgs": best_info,
        }

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit M5a strictly out-of-sample on `dev_m5_fit` (80% of `dev_docs`); tune lambda on `dev_m5_val` (20%).

        Streams docs 1-by-1 so peak CPU RAM stays <= 12.5 GB on L4 / <= 21 GB on A100, and
        `train_docs` is NOT used so zero `M4` `dist=0` self-match bias occurs ( Rule 1).
        """
        configure_determinism(self.cfg.seed)
        if self.base_predictor is None or self.m3 is None or self.classes is None:
            raise RuntimeError("ResidualMaxEntPredictor requires fitted base_predictor, m3, and classes.")
        self.vocab_size = int(vocab_size)
        self.k_mid = int(self.classes.mid_k)
        self.d_b = min(int(self.cfg.d_bilinear), int(self.m3.rank))

        dev_m5_fit, dev_m5_val = split_dev_docs(dev_docs, frac_fit=self.cfg.dev_fit_frac)
        ram_gb = detect_host_ram_gb()
        n_m5_cap = (
            int(self.cfg.n_m5_high_ram)
            if ram_gb >= self.cfg.high_ram_threshold_gb
            else int(self.cfg.n_m5_std_ram)
        )
        n_val_cap = min(65_536, n_m5_cap)

        fit_buf = self._stream_extract_dev_buffers(dev_m5_fit, max_flat_tokens=n_m5_cap)
        val_buf = self._stream_extract_dev_buffers(dev_m5_val, max_flat_tokens=n_val_cap)

        self.fit_diagnostics = {
            "out_of_sample_stacking": True,
            "dev_m5_fit_docs": len(dev_m5_fit),
            "dev_m5_fit_tokens": int(fit_buf["total_toks"]),
            "dev_m5_val_docs": len(dev_m5_val),
            "dev_m5_val_tokens": int(val_buf["total_toks"]),
        }

        self._fit_stage1_class_sparse(fit_buf, val_buf)
        # Release Stage 1 per-class buffers before Stage 2 L-BFGS
        fit_buf["within_lp"] = []
        fit_buf["within_pos"] = []
        val_buf["within_lp"] = []
        val_buf["within_pos"] = []
        self._fit_stage2_flat_dense(fit_buf, val_buf, ram_gb=ram_gb)

    # -----------------------------------------------------------------------
    # Predictor Protocol: Batch Doc Pass & Lockstep Streaming
    # -----------------------------------------------------------------------

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._ensure_extractors()
        assert self._extract_doc_fn is not None and self.classes is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        p_base, kn_order, cache_len, q_doc = self._extract_base_doc_outputs(arr)
        f_ids = self._extract_doc_fn(arr, self.classes)
        bins_all = _compute_conf_bin(kn_order, cache_len)

        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        chunk = self.cfg.doc_chunk_tokens
        dev = self._device
        use_f64 = use_f64_inference(dev)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            lp_s1 = self._apply_stage1_logprobs_np(p_base[s0:s1], f_ids[s0:s1])
            lp_t = torch.from_numpy(lp_s1 if use_f64 else lp_s1.astype(np.float32)).to(dev)
            q_t = torch.from_numpy(np.ascontiguousarray(q_doc[s0:s1, : self.d_b], dtype=np.float32)).to(dev)
            b_t = torch.from_numpy(np.ascontiguousarray(bins_all[s0:s1], dtype=np.int64)).to(dev)
            p_out[s0:s1] = self._apply_stage2_probs_tensor(lp_t, q_t, b_t).cpu().numpy()
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        assert self.base_predictor is not None
        self.base_predictor.reset_batch(batch_size)
        if not hasattr(self.base_predictor, "step_predict_tier0_full") and self.m3 is not None:
            self.m3.reset_batch(batch_size)
        self._batch_size = int(batch_size)
        self._tok_hist = np.full((self._batch_size, self.cfg.hist_cap), -1, dtype=np.int32)
        self._pos = np.zeros(self._batch_size, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._ensure_extractors()
        assert (
            self._extract_step_fn is not None
            and self.base_predictor is not None
            and self.classes is not None
            and self._tok_hist is not None
            and self._pos is not None
        )
        idx_np = np.asarray(active_idx, dtype=np.int64)
        b_act = len(idx_np)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        if hasattr(self.base_predictor, "step_predict_tier0_full"):
            p_base, kn_order, cache_len, q_step = self.base_predictor.step_predict_tier0_full(idx_np)
        else:
            p_base = np.asarray(self.base_predictor.step_predict_batch(idx_np), dtype=np.float32)
            assert self.m3 is not None
            q_step = np.asarray(self.m3.step_keys_batch(idx_np), dtype=np.float32)
            kn_order = np.zeros(b_act, dtype=np.int8)
            cache_len = np.zeros(b_act, dtype=np.int16)

        f_ids = self._extract_step_fn(
            np.ascontiguousarray(self._tok_hist[idx_np], dtype=np.int32),
            np.ascontiguousarray(self._pos[idx_np], dtype=np.int32),
            self.classes,
        )
        lp_s1 = self._apply_stage1_logprobs_np(p_base, f_ids)
        bins = _compute_conf_bin(kn_order, cache_len)

        dev = self._device
        use_f64 = use_f64_inference(dev)
        lp_t = torch.from_numpy(lp_s1 if use_f64 else lp_s1.astype(np.float32)).to(dev)
        q_t = torch.from_numpy(np.ascontiguousarray(q_step[:, : self.d_b], dtype=np.float32)).to(dev)
        b_t = torch.from_numpy(np.ascontiguousarray(bins, dtype=np.int64)).to(dev)
        return self._apply_stage2_probs_tensor(lp_t, q_t, b_t).cpu().numpy()

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert (
            self.base_predictor is not None
            and self._tok_hist is not None
            and self._pos is not None
        )
        idx_np = np.asarray(active_idx, dtype=np.int64)
        toks_np = np.asarray(tokens, dtype=np.int32)
        self.base_predictor.step_observe_batch(idx_np, toks_np)
        if not hasattr(self.base_predictor, "step_predict_tier0_full") and self.m3 is not None:
            self.m3.step_observe_batch(idx_np, toks_np)
        if len(idx_np) > 0:
            _step_observe_hist_numba(
                np.ascontiguousarray(idx_np, dtype=np.int64),
                np.ascontiguousarray(toks_np, dtype=np.int32),
                self._tok_hist,
                self._pos,
            )
