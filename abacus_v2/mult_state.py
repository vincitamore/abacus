"""Step 7 Track 7D (D1): Input-Dependent Multiplicative Decay EMA Channel (`16m` Time-Boxed Shootout).

Strictly Tier-1 (`tier = "tier1"`, `exact_batch_stream_cdf = True`):
zero neural networks, zero hidden nonlinear activations, zero backpropagation,
zero SGD/Adam, zero `torch.autograd`, zero `nn.Module`, zero `index_add_`/`scatter_add_`.

Architecture (Step 7 locked contract v2 §3 D1):
- Built on top of a frozen `ACBLv2Predictor` (`acbl_v2_16m_weights.npz`, imported read-only):
  * Clusters `U_tok[:V]` into `K_c <= 32` clusters via deterministic CPU `fp64` seeded
    k-means++ + Lloyd's (20 iterations, ascending-index tie-break per Rules R3/R4).
  * Projects `U_eff` onto its top `d_m` sign-canonicalized SVD basis (`E_m (V+1, d_m) fp64`).
  * Adds ONE causal input-dependent multiplicative EMA state channel:
        m_0 = 0
        m_{t+1} = a_{c(x_t)} * m_t + (1 - a_{c(x_t)}) * E_m[x_t]
    where `a_c in {0.5, 0.9, 0.98, 0.998}` is chosen per token cluster `c in 0..K_c-1`.
  * Discrete coordinate search (strictly Tier-1 legal): ONE greedy pass over the `<= 32`
    clusters ordered descending by fit token frequency (`<= 32 * 4 * <= 5` warm-started
    strictly convex L-BFGS-B readout refit iterations on a `<= 2M`-token whole-doc stride
    subsample), selecting flips strictly by held-out `dev_all_clean` NLL (Rule R7) with
    a hard wall-clock time-box guard (`time_budget_secs = 7200s` full).
  * Keeps `base.V_eff` and `base.b` FROZEN so any gain over `acbl_v2(16m)` is unconfounded
    by extra optimization iterations on `base.V_eff`, and records a matched uniform fixed-EMA
    control in `fit_diagnostics`.
- Determinism (R1/R2/R6):
  * Saves frozen `(centroids, cluster_of_tok, a_cluster, E_m, W_m, db)` to `.npz` with
    recorded SHA-256.
  * `predict_doc_probs` and `step_predict_batch` invoke ONE shared CPU `fp64` readout
    (`det_mm` on CPU `fp64` with fixed `chunk_rows=16`), casting to `fp32` only at the end
    -> exact `0.0` ULP batch == stream parity.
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

from .acbl import (
    _build_batch_lag_ids_numba,
    _build_doc_batches,
    _build_h_eval_rows_range,
)
from .acbl_v2 import ACBLv2Predictor
from .acbl_v2_features import (
    ACBLv2StreamState,
    build_flat_corpus_v2,
    extract_doc_eval_features_v2_f64,
)
from .cache_kn6 import _dispatch_nogil_chunks
from .dasan import _canonical_sign_np, configure_determinism, det_mm
from .oof_logitboost import _run_parallel_chunks

D1_DECAY_GRID: tuple[float, ...] = (0.5, 0.9, 0.98, 0.998)
D1_MAX_CLUSTERS: int = 32


@dataclass
class MultStateConfig:
    n_clusters: int = 32
    kmeans_iters: int = 20
    d_m: int = 64
    decay_grid: tuple[float, ...] = D1_DECAY_GRID
    max_search_tokens: int = 2_000_000
    search_refit_iters: int = 5
    final_refit_iters: int = 12
    dev_eval_max_tokens: int = 65_536
    lam_w: float = 1e-5
    lam_b: float = 1e-6
    gpu_chunk_tokens: int = 4_096
    det_chunk_rows: int = 16
    time_budget_secs: float = 7200.0
    seed: int = 20261201
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "MultStateConfig":
        return cls(
            n_clusters=8,
            kmeans_iters=10,
            d_m=12,
            decay_grid=D1_DECAY_GRID,
            max_search_tokens=8_192,
            search_refit_iters=4,
            final_refit_iters=6,
            dev_eval_max_tokens=4_096,
            lam_w=1e-4,
            lam_b=1e-5,
            gpu_chunk_tokens=1_024,
            det_chunk_rows=16,
            time_budget_secs=300.0,
            seed=20261201,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "MultStateConfig":
        return cls(
            n_clusters=32,
            kmeans_iters=20,
            d_m=64,
            decay_grid=D1_DECAY_GRID,
            max_search_tokens=2_000_000,
            search_refit_iters=5,
            final_refit_iters=12,
            dev_eval_max_tokens=65_536,
            lam_w=1e-5,
            lam_b=1e-6,
            gpu_chunk_tokens=4_096,
            det_chunk_rows=16,
            time_budget_secs=7200.0,
            seed=20261201,
            device=device,
        )


def _resolve_device(device_str: str) -> torch.device:
    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


# ---------------------------------------------------------------------------
# 1. Deterministic CPU fp64 Seeded k-means++ + Lloyd's (Rules R3/R4)
# ---------------------------------------------------------------------------

def deterministic_kmeans_f64(
    X: np.ndarray,
    k: int,
    *,
    n_iters: int = 20,
    seed: int = 20261201,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic CPU `fp64` seeded k-means++ + Lloyd's with exact index tie-breaking.

    Returns `(centroids (k_eff, D) fp64, labels (N,) int32)`.
    """
    Xf = np.ascontiguousarray(X, dtype=np.float64)
    n, d = Xf.shape
    if n == 0 or k <= 0:
        raise ValueError(f"Invalid k-means input: shape={Xf.shape}, k={k}")
    k_eff = min(int(k), n)
    rng = np.random.default_rng(int(seed))

    # k-means++ initialization in CPU fp64
    centroids = np.empty((k_eff, d), dtype=np.float64)
    chosen = np.zeros(n, dtype=bool)
    c0 = int(rng.integers(0, n))
    centroids[0] = Xf[c0]
    chosen[c0] = True
    x_norm2 = np.sum(Xf * Xf, axis=1)

    diff0 = Xf - centroids[0][None, :]
    min_d2 = np.sum(diff0 * diff0, axis=1)
    min_d2[c0] = 0.0

    for ci in range(1, k_eff):
        tot = float(min_d2.sum())
        if tot > 1e-30:
            probs = min_d2 / tot
            # Deterministic CDF draw
            u = float(rng.random())
            cdf = np.cumsum(probs)
            pick = int(np.searchsorted(cdf, u, side="right"))
            if pick >= n:
                pick = n - 1
            if chosen[pick]:
                avail = np.nonzero(~chosen)[0]
                pick = int(avail[0]) if len(avail) > 0 else pick
        else:
            avail = np.nonzero(~chosen)[0]
            pick = int(avail[0]) if len(avail) > 0 else (ci % n)
        centroids[ci] = Xf[pick]
        chosen[pick] = True
        diff = Xf - centroids[ci][None, :]
        d2 = np.sum(diff * diff, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[pick] = 0.0

    labels = np.zeros(n, dtype=np.int32)
    c_ids = np.arange(k_eff, dtype=np.int32)
    for _ in range(int(n_iters)):
        # Exact squared Euclidean distances (N, k_eff) in fp64
        c_norm2 = np.sum(centroids * centroids, axis=1)
        d2_mat = x_norm2[:, None] + c_norm2[None, :] - 2.0 * (Xf @ centroids.T)
        # Deterministic argmin with ascending cluster-index tie-break (Rule R3)
        new_labels = np.empty(n, dtype=np.int32)
        for i in range(n):
            order = np.lexsort((c_ids, d2_mat[i]))
            new_labels[i] = int(order[0])
        if np.array_equal(new_labels, labels) and _ > 0:
            labels = new_labels
            break
        labels = new_labels
        for ci in range(k_eff):
            members = np.nonzero(labels == ci)[0]
            if len(members) > 0:
                centroids[ci] = Xf[members].mean(axis=0)

    return np.ascontiguousarray(centroids, dtype=np.float64), labels


def _build_top_svd_basis_f64(U_mat: np.ndarray, d_m: int) -> np.ndarray:
    """Deterministic sign-canonicalized top-`d_m` right singular basis `(d_u, d_m) fp64`."""
    U = np.ascontiguousarray(U_mat, dtype=np.float64)
    d_u = U.shape[1]
    dm_eff = min(int(d_m), d_u)
    gram = U.T @ U
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(-eigvals, kind="mergesort")[:dm_eff]
    Q = np.ascontiguousarray(eigvecs[:, order], dtype=np.float64)
    Q = _canonical_sign_np(Q)
    return np.ascontiguousarray(Q, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Exact CPU fp64 Input-Dependent EMA Recurrence Kernels (0.0 ULP)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=True)
def _compute_mult_ema_docs_range_f64(
    tok_ids: np.ndarray,     # (N,) int32
    doc_starts: np.ndarray,  # (D+1,) int64
    d_start: np.int32,
    d_end: np.int32,
    a_tok: np.ndarray,       # (V+1,) fp64
    E_m: np.ndarray,         # (V+1, d_m) fp64
    out_m: np.ndarray,       # (N, d_m) fp32 or fp64
) -> None:
    """Exact causal input-dependent EMA: m_0=0, m_{t+1} = a_{x_t} m_t + (1 - a_{x_t}) E_m[x_t]."""
    d_m = E_m.shape[1]
    cur = np.empty(d_m, dtype=np.float64)
    for di in range(d_start, d_end):
        t0 = int(doc_starts[di])
        t1 = int(doc_starts[di + 1])
        for j in range(d_m):
            cur[j] = 0.0
        for t in range(t0, t1):
            for j in range(d_m):
                out_m[t, j] = cur[j]
            xt = tok_ids[t]
            rho = a_tok[xt]
            omr = 1.0 - rho
            for j in range(d_m):
                cur[j] = rho * cur[j] + omr * E_m[xt, j]


@numba.njit(cache=True)
def _mult_ema_step_observe_f64(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    a_tok: np.ndarray,
    E_m: np.ndarray,
    state_2d: np.ndarray,    # (B, d_m) fp64
) -> None:
    """Bit-identical streaming counterpart of `_compute_mult_ema_docs_range_f64`."""
    d_m = E_m.shape[1]
    for i in range(len(active_idx)):
        slot = active_idx[i]
        xt = tokens[i]
        rho = a_tok[xt]
        omr = 1.0 - rho
        for j in range(d_m):
            state_2d[slot, j] = rho * state_2d[slot, j] + omr * E_m[xt, j]


@numba.njit(cache=True)
def _accum_target_m_sum_f64(
    tok_ids: np.ndarray,     # (N,) int32
    m_mat: np.ndarray,       # (N, d_m) fp32 or fp64
    vocab_size: np.int32,
) -> np.ndarray:
    """Deterministic ascending-token target scatter sum `sum_{t: y_t=w} m_t` (ZERO scatter_add_!)."""
    n, d_m = m_mat.shape
    out = np.zeros((vocab_size, d_m), dtype=np.float64)
    for t in range(n):
        w = tok_ids[t]
        for j in range(d_m):
            out[w, j] += float(m_mat[t, j])
    return out


def _select_whole_doc_subsample(
    docs: Sequence[np.ndarray], max_tokens: int
) -> list[np.ndarray]:
    """Deterministic evenly-spaced whole-doc subsample capped at `<= max_tokens`."""
    non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in docs if len(d) > 0]
    total = sum(len(d) for d in non_empty)
    if total <= max_tokens or len(non_empty) <= 1:
        return non_empty
    avg_len = max(1.0, float(total) / float(len(non_empty)))
    want = max(1, int(round(float(max_tokens) / avg_len)))
    idx = np.linspace(0, len(non_empty) - 1, min(want, len(non_empty)), dtype=np.int64)
    seen: set[int] = set()
    out: list[np.ndarray] = []
    acc = 0
    for i in idx:
        ii = int(i)
        if ii in seen:
            continue
        seen.add(ii)
        d = non_empty[ii]
        if acc > 0 and acc + len(d) > max_tokens:
            continue
        out.append(d)
        acc += len(d)
    return out if out else [non_empty[0]]


def _extract_acbl_h_corpus_f16(
    base: ACBLv2Predictor,
    docs: Sequence[np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract frozen `ACBLv2Predictor` `h_t` over `docs` -> `(tok_ids, doc_starts, h_f16)`."""
    assert base._fitted and base.tables is not None
    non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in docs if len(d) > 0]
    if not non_empty:
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.empty((0, base.cfg.d_out), dtype=np.float16),
        )
    corpus = build_flat_corpus_v2(non_empty, base.tables, rep_window=int(base.cfg.rep_window))
    batches = _build_doc_batches(corpus.doc_starts, int(base.cfg.doc_batch_tokens))
    old_dev = base._device
    try:
        base._device = device
        with torch.no_grad():
            h_f16 = base._build_h_cache_f16(corpus, None, batches)
    finally:
        base._device = old_dev
    return (
        np.ascontiguousarray(corpus.tok_ids, dtype=np.int32),
        np.ascontiguousarray(corpus.doc_starts, dtype=np.int64),
        h_f16,
    )


def _extract_acbl_h_doc_f64(base: ACBLv2Predictor, doc_tokens: np.ndarray) -> np.ndarray:
    """Exact CPU `fp64` `h_t` matching `ACBLv2Predictor` to `0.0` ULP."""
    assert base._fitted and base.tables is not None
    arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    n = len(arr)
    if n == 0:
        return np.empty((0, base.cfg.d_out), dtype=np.float64)
    feats = extract_doc_eval_features_v2_f64(
        arr,
        base.tables,
        base.U_eff,
        base.U_attn,
        w1=int(base.cfg.w1),
        w2=int(base.cfg.w2),
        d_k=int(base.cfg.d_k),
        top_k=int(base.cfg.top_k),
        rep_window=int(base.cfg.rep_window),
    )
    ds_single = np.array([0, n], dtype=np.int64)
    lag_ids = _build_batch_lag_ids_numba(arr, ds_single, base.cfg.max_lag, int(base.bos_id))
    h_f64 = np.empty((n, base.cfg.d_out), dtype=np.float64)
    _run_parallel_chunks(
        _build_h_eval_rows_range,
        n,
        lag_ids,
        feats["s_f64"],
        feats["s_lag_f64"],
        feats["z_f64"],
        feats["a_f64"],
        base.U_eff,
        base.Q_eff,
        base.C,
        base.M,
        base.W_z,
        base.B,
        base.N,
        base.G_z,
        base.A,
        h_f64,
    )
    return h_f64


# ---------------------------------------------------------------------------
# 3. Strictly Convex Full-Batch Readout Refit (Zero Autograd / Zero Scatter)
# ---------------------------------------------------------------------------

def _convex_readout_loss_grad(
    x_vec: np.ndarray,
    tok_ids: np.ndarray,
    h_f16: np.ndarray,
    m_f32: np.ndarray,
    target_m_sum_f64: np.ndarray,
    y_counts_f64: np.ndarray,
    v_eff_t: torch.Tensor,  # (d_out, V) on device
    b_t: torch.Tensor,      # (V,) on device
    lam_w: float,
    lam_b: float,
    chunk_tokens: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Exact full-batch strictly convex NLL + L2 loss and gradient for `(W_m, db)`."""
    V = int(v_eff_t.shape[1])
    d_m = int(m_f32.shape[1])
    n = len(tok_ids)
    inv_n = 1.0 / float(max(n, 1))
    tdtype = torch.float64 if device.type == "cpu" else torch.float32

    W_m = x_vec[: V * d_m].reshape(V, d_m)
    db = x_vec[V * d_m :]

    v_t = v_eff_t.to(dtype=tdtype)
    W_mt = torch.from_numpy(np.ascontiguousarray(W_m.T)).to(device, dtype=tdtype)  # (d_m, V)
    b_tot = b_t.to(dtype=tdtype) + torch.from_numpy(np.ascontiguousarray(db)).to(device, dtype=tdtype)

    tot_nll = 0.0
    grad_w_gpu = torch.zeros((V, d_m), dtype=torch.float64, device=device)
    grad_b_gpu = torch.zeros(V, dtype=torch.float64, device=device)

    with torch.no_grad():
        for s0 in range(0, n, chunk_tokens):
            s1 = min(n, s0 + chunk_tokens)
            h_c = torch.from_numpy(np.ascontiguousarray(h_f16[s0:s1])).to(device, dtype=tdtype)
            m_c = torch.from_numpy(np.ascontiguousarray(m_f32[s0:s1])).to(device, dtype=tdtype)
            y_c = torch.from_numpy(np.ascontiguousarray(tok_ids[s0:s1], dtype=np.int64)).to(device)

            logits = torch.mm(h_c, v_t) + torch.mm(m_c, W_mt) + b_tot[None, :]
            lse = torch.logsumexp(logits, dim=-1)
            row_idx = torch.arange(s1 - s0, device=device)
            tgt_logits = logits[row_idx, y_c]
            tot_nll += float((lse - tgt_logits).sum(dtype=torch.float64).item())

            probs = torch.exp(logits - lse[:, None])
            grad_w_gpu.add_(torch.mm(probs.t(), m_c).to(dtype=torch.float64))
            grad_b_gpu.add_(probs.sum(dim=0, dtype=torch.float64))

    g_w = (grad_w_gpu.cpu().numpy() - target_m_sum_f64) * inv_n + lam_w * W_m
    g_b = (grad_b_gpu.cpu().numpy() - y_counts_f64) * inv_n + lam_b * db

    loss = (
        tot_nll * inv_n
        + 0.5 * lam_w * float(np.sum(W_m * W_m))
        + 0.5 * lam_b * float(np.sum(db * db))
    )
    grad = np.concatenate([g_w.ravel(), g_b], axis=0)
    return float(loss), np.ascontiguousarray(grad, dtype=np.float64)


def _eval_readout_nll_fast(
    W_m: np.ndarray,
    db: np.ndarray,
    tok_ids: np.ndarray,
    h_f16: np.ndarray,
    m_f32: np.ndarray,
    v_eff_t: torch.Tensor,
    b_t: torch.Tensor,
    chunk_tokens: int,
    device: torch.device,
) -> float:
    """Fast exact token NLL evaluation on cached `dev_all_clean` states."""
    n = len(tok_ids)
    if n == 0:
        return 0.0
    tdtype = torch.float64 if device.type == "cpu" else torch.float32
    v_t = v_eff_t.to(dtype=tdtype)
    W_mt = torch.from_numpy(np.ascontiguousarray(W_m.T)).to(device, dtype=tdtype)
    b_tot = b_t.to(dtype=tdtype) + torch.from_numpy(np.ascontiguousarray(db)).to(device, dtype=tdtype)
    tot_nll = 0.0
    with torch.no_grad():
        for s0 in range(0, n, chunk_tokens):
            s1 = min(n, s0 + chunk_tokens)
            h_c = torch.from_numpy(np.ascontiguousarray(h_f16[s0:s1])).to(device, dtype=tdtype)
            m_c = torch.from_numpy(np.ascontiguousarray(m_f32[s0:s1])).to(device, dtype=tdtype)
            y_c = torch.from_numpy(np.ascontiguousarray(tok_ids[s0:s1], dtype=np.int64)).to(device)
            logits = torch.mm(h_c, v_t) + torch.mm(m_c, W_mt) + b_tot[None, :]
            lse = torch.logsumexp(logits, dim=-1)
            row_idx = torch.arange(s1 - s0, device=device)
            tot_nll += float((lse - logits[row_idx, y_c]).sum(dtype=torch.float64).item())
    return float(tot_nll / float(n))


def _fit_convex_readout_lbfgs(
    W_init: np.ndarray,
    db_init: np.ndarray,
    tok_ids: np.ndarray,
    h_f16: np.ndarray,
    m_f32: np.ndarray,
    y_counts_f64: np.ndarray,
    v_eff_t: torch.Tensor,
    b_t: torch.Tensor,
    *,
    lam_w: float,
    lam_b: float,
    maxiter: int,
    chunk_tokens: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Warm-started full-batch L-BFGS-B for strictly convex `(W_m, db)`."""
    V, d_m = W_init.shape
    target_m_sum = _accum_target_m_sum_f64(tok_ids, m_f32, np.int32(V))
    x0 = np.ascontiguousarray(np.concatenate([W_init.ravel(), db_init], axis=0), dtype=np.float64)

    res = scipy.optimize.minimize(
        _convex_readout_loss_grad,
        x0,
        args=(
            tok_ids, h_f16, m_f32, target_m_sum, y_counts_f64,
            v_eff_t, b_t, lam_w, lam_b, chunk_tokens, device,
        ),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "maxcor": 8, "ftol": 1e-10, "gtol": 1e-8},
    )
    x_opt = np.ascontiguousarray(res.x, dtype=np.float64)
    W_opt = np.ascontiguousarray(x_opt[: V * d_m].reshape(V, d_m), dtype=np.float64)
    db_opt = np.ascontiguousarray(x_opt[V * d_m :], dtype=np.float64)
    return W_opt, db_opt, float(res.fun)


# ---------------------------------------------------------------------------
# 4. MultStateDecayPredictor (`d1_mult_state`, Tier 1, 0.0 ULP)
# ---------------------------------------------------------------------------

class MultStateDecayPredictor:
    """Input-Dependent Decay EMA Channel over Frozen `ACBLv2Predictor` (`tier = "tier1"`, `0.0` ULP)."""

    name: str = "d1_mult_state"
    tier: str = "tier1"
    device: str = "cpu"  # Strict CPU fp64 eval (Rule R1)
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        base: ACBLv2Predictor,
        cfg: Optional[MultStateConfig] = None,
        *,
        name: str = "d1_mult_state",
    ) -> None:
        self.base = base
        self.cfg = cfg if cfg is not None else MultStateConfig.full()
        self.name = name
        self._fit_device: torch.device = _resolve_device(self.cfg.device)
        self.vocab_size: int = int(base.vocab_size)
        self.bos_id: int = int(base.bos_id)
        self.d_m: int = 0
        self.n_clusters: int = 0

        # Frozen model parameters (Rule R2)
        self.centroids: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.cluster_of_tok: np.ndarray = np.empty(0, dtype=np.int32)
        self.a_cluster: np.ndarray = np.empty(0, dtype=np.float64)
        self.a_tok: np.ndarray = np.empty(0, dtype=np.float64)
        self.E_m: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.W_m: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.db: np.ndarray = np.empty(0, dtype=np.float64)

        # Folded CPU fp64 readout tensors (Rule R1: single row-independent path!)
        self._V_comb_t_f64: Optional[torch.Tensor] = None
        self._b_comb_t_f64: Optional[torch.Tensor] = None

        self.fit_diagnostics: dict[str, Any] = {}
        self.fell_back_to_base: bool = False
        self._fitted: bool = False

        # Streaming state
        self._base_stream: Optional[ACBLv2StreamState] = None
        self._base_hist: Optional[np.ndarray] = None
        self._m_stream: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def _sync_eval_tensors(self) -> None:
        self._rebuild_a_tok()
        V_comb = np.ascontiguousarray(
            np.concatenate([self.base.V_eff, self.W_m], axis=1), dtype=np.float64
        )
        b_comb = np.ascontiguousarray(self.base.b + self.db, dtype=np.float64)
        self._V_comb_t_f64 = torch.from_numpy(np.ascontiguousarray(V_comb.T, dtype=np.float64))
        self._b_comb_t_f64 = torch.from_numpy(b_comb)

    def _rebuild_a_tok(self) -> None:
        V = self.vocab_size
        a_tok = np.zeros(V + 1, dtype=np.float64)
        if len(self.cluster_of_tok) == V and len(self.a_cluster) > 0:
            a_tok[:V] = self.a_cluster[self.cluster_of_tok]
        self.a_tok = a_tok

    def _compute_m_corpus_f32(
        self, tok_ids: np.ndarray, doc_starts: np.ndarray, a_cluster: np.ndarray
    ) -> np.ndarray:
        V = self.vocab_size
        a_tok = np.zeros(V + 1, dtype=np.float64)
        a_tok[:V] = a_cluster[self.cluster_of_tok]
        n = len(tok_ids)
        n_docs = max(0, len(doc_starts) - 1)
        out_m = np.empty((n, self.d_m), dtype=np.float32)
        if n_docs > 0 and n > 0:
            _dispatch_nogil_chunks(
                n_docs,
                lambda ds, de: _compute_mult_ema_docs_range_f64(
                    tok_ids, doc_starts, np.int32(ds), np.int32(de), a_tok, self.E_m, out_m
                ),
                min_per_worker=1,
            )
        return out_m

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        configure_determinism(int(self.cfg.seed))
        t_start = time.perf_counter()
        if not self.base._fitted:
            raise RuntimeError("MultStateDecayPredictor requires an already-fitted base ACBLv2Predictor")
        V = int(vocab_size)
        if V != int(self.base.vocab_size):
            raise ValueError(f"vocab_size ({V}) != base.vocab_size ({self.base.vocab_size})")
        self.vocab_size = V
        self.bos_id = int(self.base.bos_id)

        k_req = min(int(self.cfg.n_clusters), D1_MAX_CLUSTERS, V)
        centroids, labels = deterministic_kmeans_f64(
            self.base.U_tok[:V],
            k_req,
            n_iters=int(self.cfg.kmeans_iters),
            seed=int(self.cfg.seed),
        )
        self.centroids = centroids
        self.cluster_of_tok = labels
        self.n_clusters = int(centroids.shape[0])

        Q_m = _build_top_svd_basis_f64(self.base.U_eff[:V], int(self.cfg.d_m))
        self.d_m = int(Q_m.shape[1])
        E_m = np.ascontiguousarray(self.base.U_eff @ Q_m, dtype=np.float64)
        E_m[self.bos_id] = 0.0
        self.E_m = E_m

        fit_dev = self._fit_device
        fit_tdtype = torch.float64 if fit_dev.type == "cpu" else torch.float32
        v_eff_t = torch.from_numpy(np.ascontiguousarray(self.base.V_eff.T)).to(fit_dev, dtype=fit_tdtype)
        b_t = torch.from_numpy(np.ascontiguousarray(self.base.b)).to(fit_dev, dtype=fit_tdtype)

        # Build whole-doc subsample (<= 2M tokens) for greedy coordinate pass + full fit cache
        sub_docs = _select_whole_doc_subsample(train_docs, int(self.cfg.max_search_tokens))
        sub_toks, sub_ds, sub_h_f16 = _extract_acbl_h_corpus_f16(self.base, sub_docs, fit_dev)
        sub_y_counts = np.bincount(sub_toks, minlength=V).astype(np.float64) if len(sub_toks) > 0 else np.zeros(V, dtype=np.float64)

        dev_sub = _select_whole_doc_subsample(dev_docs, int(self.cfg.dev_eval_max_tokens))
        dev_toks, dev_ds, dev_h_f16 = _extract_acbl_h_corpus_f16(self.base, dev_sub, fit_dev)

        chunk_toks = int(self.cfg.gpu_chunk_tokens)
        lam_w = float(self.cfg.lam_w)
        lam_b = float(self.cfg.lam_b)
        zeros_w = np.zeros((V, self.d_m), dtype=np.float64)
        zeros_b = np.zeros(V, dtype=np.float64)

        # Exact base ACBL v2 dev NLL (W_m = 0, db = 0)
        dummy_m_dev = np.zeros((len(dev_toks), self.d_m), dtype=np.float32)
        base_dev_nll = _eval_readout_nll_fast(
            zeros_w, zeros_b, dev_toks, dev_h_f16, dummy_m_dev, v_eff_t, b_t, chunk_toks, fit_dev
        ) if len(dev_toks) > 0 else float("nan")

        # Step 0: Pick best uniform fixed-EMA decay r0 from decay_grid
        best_r0 = float(self.cfg.decay_grid[0])
        best_uniform_dev = float("inf")
        best_w = zeros_w.copy()
        best_db = zeros_b.copy()
        uniform_logs: list[dict[str, float]] = []

        for r0 in self.cfg.decay_grid:
            a_cand = np.full(self.n_clusters, float(r0), dtype=np.float64)
            m_sub = self._compute_m_corpus_f32(sub_toks, sub_ds, a_cand)
            w_c, db_c, train_j = _fit_convex_readout_lbfgs(
                zeros_w, zeros_b, sub_toks, sub_h_f16, m_sub, sub_y_counts, v_eff_t, b_t,
                lam_w=lam_w, lam_b=lam_b, maxiter=int(self.cfg.search_refit_iters),
                chunk_tokens=chunk_toks, device=fit_dev,
            )
            if len(dev_toks) > 0:
                m_dev = self._compute_m_corpus_f32(dev_toks, dev_ds, a_cand)
                dev_nll = _eval_readout_nll_fast(
                    w_c, db_c, dev_toks, dev_h_f16, m_dev, v_eff_t, b_t, chunk_toks, fit_dev
                )
            else:
                dev_nll = train_j
            uniform_logs.append({"decay": float(r0), "train_j": train_j, "dev_nll": dev_nll})
            if dev_nll < best_uniform_dev:
                best_uniform_dev = dev_nll
                best_r0 = float(r0)
                best_w = w_c
                best_db = db_c

        a_cur = np.full(self.n_clusters, best_r0, dtype=np.float64)
        cur_dev_nll = best_uniform_dev

        # Order clusters descending by fit token count so high-impact clusters optimize first
        cl_counts = np.zeros(self.n_clusters, dtype=np.int64)
        if len(sub_toks) > 0:
            cl_counts = np.bincount(self.cluster_of_tok[sub_toks], minlength=self.n_clusters)
        cl_order = np.lexsort((np.arange(self.n_clusters, dtype=np.int32), -cl_counts))

        # Step 1: ONE greedy coordinate pass over <= 32 clusters (time-boxed!)
        n_clusters_visited = 0
        n_flips = 0
        timed_out = False
        coord_log: list[dict[str, Any]] = []

        for ci_raw in cl_order:
            elapsed = time.perf_counter() - t_start
            if elapsed >= float(self.cfg.time_budget_secs) * 0.85:
                timed_out = True
                break
            ci = int(ci_raw)
            n_clusters_visited += 1
            if int(cl_counts[ci]) == 0:
                continue
            old_r = float(a_cur[ci])
            best_alt_r = old_r
            best_alt_dev = cur_dev_nll
            best_alt_w = best_w
            best_alt_db = best_db

            for r_cand in self.cfg.decay_grid:
                rf = float(r_cand)
                if abs(rf - old_r) <= 1e-12:
                    continue
                if (time.perf_counter() - t_start) >= float(self.cfg.time_budget_secs) * 0.85:
                    timed_out = True
                    break
                a_try = a_cur.copy()
                a_try[ci] = rf
                m_sub = self._compute_m_corpus_f32(sub_toks, sub_ds, a_try)
                w_c, db_c, train_j = _fit_convex_readout_lbfgs(
                    best_w, best_db, sub_toks, sub_h_f16, m_sub, sub_y_counts, v_eff_t, b_t,
                    lam_w=lam_w, lam_b=lam_b, maxiter=int(self.cfg.search_refit_iters),
                    chunk_tokens=chunk_toks, device=fit_dev,
                )
                if len(dev_toks) > 0:
                    m_dev = self._compute_m_corpus_f32(dev_toks, dev_ds, a_try)
                    dev_nll = _eval_readout_nll_fast(
                        w_c, db_c, dev_toks, dev_h_f16, m_dev, v_eff_t, b_t, chunk_toks, fit_dev
                    )
                else:
                    dev_nll = train_j
                if dev_nll < best_alt_dev - 1e-6:
                    best_alt_dev = dev_nll
                    best_alt_r = rf
                    best_alt_w = w_c
                    best_alt_db = db_c

            if abs(best_alt_r - old_r) > 1e-12:
                a_cur[ci] = best_alt_r
                cur_dev_nll = best_alt_dev
                best_w = best_alt_w
                best_db = best_alt_db
                n_flips += 1
                coord_log.append({
                    "cluster": ci,
                    "tokens": int(cl_counts[ci]),
                    "old_decay": old_r,
                    "new_decay": best_alt_r,
                    "dev_nll": float(cur_dev_nll),
                })

        del sub_toks, sub_ds, sub_h_f16
        gc.collect()

        # Step 2: Final full-rung convex readout polish on ALL train_docs (and matched uniform control)
        full_toks, full_ds, full_h_f16 = _extract_acbl_h_corpus_f16(self.base, train_docs, fit_dev)
        full_y_counts = np.bincount(full_toks, minlength=V).astype(np.float64) if len(full_toks) > 0 else np.zeros(V, dtype=np.float64)

        m_full = self._compute_m_corpus_f32(full_toks, full_ds, a_cur)
        w_final, db_final, final_train_j = _fit_convex_readout_lbfgs(
            best_w, best_db, full_toks, full_h_f16, m_full, full_y_counts, v_eff_t, b_t,
            lam_w=lam_w, lam_b=lam_b, maxiter=int(self.cfg.final_refit_iters),
            chunk_tokens=chunk_toks, device=fit_dev,
        )
        del m_full
        if len(dev_toks) > 0:
            m_dev_final = self._compute_m_corpus_f32(dev_toks, dev_ds, a_cur)
            final_dev_nll = _eval_readout_nll_fast(
                w_final, db_final, dev_toks, dev_h_f16, m_dev_final, v_eff_t, b_t, chunk_toks, fit_dev
            )
        else:
            final_dev_nll = final_train_j

        # Matched uniform fixed-EMA full-rung control (diagnostic isolation)
        a_unif = np.full(self.n_clusters, best_r0, dtype=np.float64)
        m_full_u = self._compute_m_corpus_f32(full_toks, full_ds, a_unif)
        w_unif, db_unif, _ = _fit_convex_readout_lbfgs(
            zeros_w, zeros_b, full_toks, full_h_f16, m_full_u, full_y_counts, v_eff_t, b_t,
            lam_w=lam_w, lam_b=lam_b, maxiter=int(self.cfg.final_refit_iters),
            chunk_tokens=chunk_toks, device=fit_dev,
        )
        del m_full_u
        if len(dev_toks) > 0:
            m_dev_u = self._compute_m_corpus_f32(dev_toks, dev_ds, a_unif)
            fixed_ctrl_dev_nll = _eval_readout_nll_fast(
                w_unif, db_unif, dev_toks, dev_h_f16, m_dev_u, v_eff_t, b_t, chunk_toks, fit_dev
            )
        else:
            fixed_ctrl_dev_nll = float("nan")

        del full_toks, full_ds, full_h_f16, dev_toks, dev_ds, dev_h_f16
        gc.collect()

        # Non-degradation no-op guard on dev_all_clean vs base ACBL v2 (W_m=0, db=0)
        if math.isfinite(base_dev_nll) and final_dev_nll >= base_dev_nll - 1e-9:
            self.a_cluster = a_cur
            self.W_m = zeros_w
            self.db = zeros_b
            self.fell_back_to_base = True
        else:
            self.a_cluster = a_cur
            self.W_m = w_final
            self.db = db_final
            self.fell_back_to_base = False

        self._sync_eval_tensors()
        self._fitted = True

        self.fit_diagnostics = {
            "vocab_size": V,
            "n_clusters": int(self.n_clusters),
            "d_m": int(self.d_m),
            "decay_grid": [float(x) for x in self.cfg.decay_grid],
            "best_uniform_decay": float(best_r0),
            "uniform_search_logs": uniform_logs,
            "n_clusters_visited": int(n_clusters_visited),
            "n_flips": int(n_flips),
            "timed_out": bool(timed_out),
            "a_cluster": [float(x) for x in self.a_cluster.tolist()],
            "coord_flips": coord_log,
            "base_acbl_dev_nll": float(base_dev_nll),
            "fixed_ema_ctrl_dev_nll": float(fixed_ctrl_dev_nll),
            "final_dev_nll": float(final_dev_nll),
            "dev_gain_vs_base": float(base_dev_nll - final_dev_nll) if math.isfinite(base_dev_nll) else float("nan"),
            "dev_gain_vs_fixed_ctrl": float(fixed_ctrl_dev_nll - final_dev_nll) if math.isfinite(fixed_ctrl_dev_nll) else float("nan"),
            "fell_back_to_base": bool(self.fell_back_to_base),
            "w_m_norm": float(np.linalg.norm(self.W_m)),
            "db_norm": float(np.linalg.norm(self.db)),
            "artifact_sha256": self.params_sha256(),
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def params_sha256(self) -> str:
        h = hashlib.sha256()
        for arr, dt in (
            (self.centroids, "<f8"),
            (self.cluster_of_tok, "<i4"),
            (self.a_cluster, "<f8"),
            (self.E_m, "<f8"),
            (self.W_m, "<f8"),
            (self.db, "<f8"),
        ):
            h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
        return h.hexdigest()

    def save_artifact(self, path: str | Path) -> str:
        """Atomically save frozen D1 model state (Rule R2) and return file SHA-256."""
        self._check_fitted()
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "n_clusters": int(self.n_clusters),
            "d_m": int(self.d_m),
            "fell_back_to_base": bool(self.fell_back_to_base),
            "params_sha256": self.params_sha256(),
            "fit_diagnostics": self.fit_diagnostics,
        }
        with open(tmp_p, "wb") as fh:
            np.savez(
                fh,
                centroids=np.ascontiguousarray(self.centroids, dtype="<f8"),
                cluster_of_tok=np.ascontiguousarray(self.cluster_of_tok, dtype="<i4"),
                a_cluster=np.ascontiguousarray(self.a_cluster, dtype="<f8"),
                E_m=np.ascontiguousarray(self.E_m, dtype="<f8"),
                W_m=np.ascontiguousarray(self.W_m, dtype="<f8"),
                db=np.ascontiguousarray(self.db, dtype="<f8"),
                meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            )
        os.replace(tmp_p, out_p)
        return hashlib.sha256(out_p.read_bytes()).hexdigest()

    def load_artifact(self, path: str | Path, *, expected_sha256: Optional[str] = None) -> str:
        """Load frozen D1 artifact (Rule R2), optionally verifying file SHA-256."""
        in_p = Path(path)
        if not in_p.is_file():
            raise FileNotFoundError(f"D1 artifact not found: {in_p}")
        digest = hashlib.sha256(in_p.read_bytes()).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"D1 artifact SHA-256 mismatch: got {digest}, expected {expected_sha256}")
        with np.load(in_p, allow_pickle=False) as zf:
            self.centroids = np.ascontiguousarray(zf["centroids"], dtype=np.float64)
            self.cluster_of_tok = np.ascontiguousarray(zf["cluster_of_tok"], dtype=np.int32)
            self.a_cluster = np.ascontiguousarray(zf["a_cluster"], dtype=np.float64)
            self.E_m = np.ascontiguousarray(zf["E_m"], dtype=np.float64)
            self.W_m = np.ascontiguousarray(zf["W_m"], dtype=np.float64)
            self.db = np.ascontiguousarray(zf["db"], dtype=np.float64)
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
        self.vocab_size = int(meta["vocab_size"])
        self.bos_id = self.vocab_size
        self.n_clusters = int(self.centroids.shape[0])
        self.d_m = int(self.E_m.shape[1])
        self.fell_back_to_base = bool(meta.get("fell_back_to_base", False))
        self.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
        self._sync_eval_tensors()
        self._fitted = True
        return digest

    def _check_fitted(self) -> None:
        if not self._fitted or self._V_comb_t_f64 is None or self._b_comb_t_f64 is None:
            raise RuntimeError("MultStateDecayPredictor must be fitted or loaded before predicting")

    def diagnostics(self) -> dict[str, Any]:
        return dict(self.fit_diagnostics)

    def _readout_rows_cpu_f64(self, h_f64: np.ndarray, m_f64: np.ndarray) -> np.ndarray:
        """Single shared row-independent CPU `fp64` readout (`det_mm` fixed `chunk_rows=16`, `0.0` ULP)."""
        n = h_f64.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        assert self._V_comb_t_f64 is not None and self._b_comb_t_f64 is not None
        hm = np.ascontiguousarray(np.concatenate([h_f64, m_f64], axis=1), dtype=np.float64)
        cr = int(self.cfg.det_chunk_rows)
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        blk = max(cr * 16, 256)
        with torch.no_grad():
            for s0 in range(0, n, blk):
                s1 = min(n, s0 + blk)
                hm_t = torch.from_numpy(hm[s0:s1])
                logits = det_mm(hm_t, self._V_comb_t_f64, chunk_rows=cr) + self._b_comb_t_f64[None, :]
                probs = torch.softmax(logits, dim=-1).to(dtype=torch.float32).numpy()
                out[s0:s1] = probs
        return out

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(toks)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        h_f64 = _extract_acbl_h_doc_f64(self.base, toks)
        m_f64 = np.empty((n, self.d_m), dtype=np.float64)
        ds = np.array([0, n], dtype=np.int64)
        _compute_mult_ema_docs_range_f64(toks, ds, np.int32(0), np.int32(1), self.a_tok, self.E_m, m_f64)
        return self._readout_rows_cpu_f64(h_f64, m_f64)

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        assert self.base.tables is not None
        b = int(batch_size)
        self._base_stream = ACBLv2StreamState(
            self.base.tables,
            self.base.U_eff,
            self.base.U_attn,
            w1=int(self.base.cfg.w1),
            w2=int(self.base.cfg.w2),
            d_k=int(self.base.cfg.d_k),
            top_k=int(self.base.cfg.top_k),
            rep_window=int(self.base.cfg.rep_window),
        )
        self._base_stream.reset_batch(b)
        self._base_hist = np.full((b, self.base.cfg.max_lag), self.bos_id, dtype=np.int32)
        self._m_stream = np.zeros((b, self.d_m), dtype=np.float64)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self._base_stream is not None and self._base_hist is not None
        idx_i64 = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx_i64)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        feats = self._base_stream.step_features_f64(idx_i64)
        lag_ids = np.ascontiguousarray(self._base_hist[idx_i64].T, dtype=np.int32)
        h_f64 = np.empty((b_act, self.base.cfg.d_out), dtype=np.float64)
        _run_parallel_chunks(
            _build_h_eval_rows_range,
            b_act,
            lag_ids,
            feats["s_f64"],
            feats["s_lag_f64"],
            feats["z_f64"],
            feats["a_f64"],
            self.base.U_eff,
            self.base.Q_eff,
            self.base.C,
            self.base.M,
            self.base.W_z,
            self.base.B,
            self.base.N,
            self.base.G_z,
            self.base.A,
            h_f64,
        )
        m_f64 = np.ascontiguousarray(self._m_stream[idx_i64], dtype=np.float64)
        return self._readout_rows_cpu_f64(h_f64, m_f64)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        assert self._base_stream is not None and self._base_hist is not None
        idx_i64 = np.ascontiguousarray(active_idx, dtype=np.int64)
        idx_i32 = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx_i64) == 0:
            return
        self._base_stream.step_observe_batch(idx_i64, toks)
        ml = int(self.base.cfg.max_lag)
        if ml > 1:
            self._base_hist[idx_i64, 1:ml] = self._base_hist[idx_i64, 0 : ml - 1]
        self._base_hist[idx_i64, 0] = toks
        _mult_ema_step_observe_f64(idx_i32, toks, self.a_tok, self.E_m, self._m_stream)


__all__ = [
    "D1_DECAY_GRID",
    "D1_MAX_CLUSTERS",
    "MultStateConfig",
    "MultStateDecayPredictor",
    "deterministic_kmeans_f64",
]
