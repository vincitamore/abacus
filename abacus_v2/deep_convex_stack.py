"""Step 7 Track 7C: Stagewise Deep Convex Stack (`deep_convex_stack.py`, contract v2 §3 7C ).

Strictly `tier="tier1"` (ZERO neural networks, ZERO hidden nonlinear activations, ZERO `autograd`,
ZERO `.backward()`, ZERO `torch.optim`, ZERO `nn.Module`, ZERO `index_add_`/`scatter_add_`,
ZERO `torch.topk` at eval, ZERO validation/test touch):
- Layer 1 (Frozen): contextual states `h1_t (d1=384)` and folded readout `V1_eff (V, d1)` from
  frozen `acbl_v2_{rung}_weights.npz` (exact CPU `fp64` eval path; GPU `fp16` cache only during fit).
- Frozen Readout-Gram Key Projection `K_mat = E Λ^{1/2}` (`d_k = min(64, d1)` top eigenpairs of
  `V1_eff.T @ V1_eff` via `fp64 eigh`, sign-canonicalized, R2 frozen model state).
- Layer 2 Strictly Causal Features (`d2 = d1 + d_l2_attn + d_l2_bilin = 384 + 128 + 96 = 608`):
  (a) `h1_t` passed through (`384`);
  (b) State-addressed induction over STRICTLY past positions `j in [t - W2, t - 1]` (`W2 = 512`,
      `top_k = 32` deterministic strict-`>` smaller-lag tie-break equivalent to `np.lexsort`):
      `a_t = sum_{i} alpha_{t,i} [h1_{j_i} ; V1_eff[x_{j_i}]]`, projected via `W_a (2*d1, 128)`;
      `(tau_2, gamma)` selected from a frozen 3×3 grid strictly on `dev_all_clean` (R7);
  (c) Cross-step bilinear `(h1_t @ P_q) ⊙ (h1_{t-1} @ P_r)` (`96`, zero at `t = 0`).
- Block-convex full-batch alternating L-BFGS-B (`V2` incl. shared constituent folding `V2_first/V2_last`
  + `W_a` + `P_q` + `P_r`, exact Jacobi preconditioning, initialized at exact Layer-1 logits so
  Sweep 0 matches Layer 1 verbatim and strictly descends).
- Exact `0.0` ULP batch == stream parity via ONE row-independent CPU `fp64` eval function (R1).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Sequence
from pathlib import Path

import numba
import numpy as np
import scipy.optimize
import torch

from .acbl import _build_batch_lag_ids_numba, _build_doc_batches, _build_h_eval_rows_range
from .acbl_features import (
    _build_log_lag_lut,
    _dot_f64,
    compute_doc_batch_states_f32,
)
from .acbl_v2 import ACBLv2Predictor
from .acbl_v2_features import (
    ACBLv2StreamState,
    _next_pow2,
    _topk_insert_strict_gt,
    build_flat_corpus_v2,
    compute_doc_batch_attn_v2_f32,
    extract_doc_eval_features_v2_f64,
)
from .cache_kn6 import _dispatch_nogil_chunks
from .dasan import _canonical_sign_np, configure_determinism, det_mm, use_f64_inference
from .oof_logitboost import _rss_gb
from .word_boundary_kn import VocabPieceMap, build_vocab_piece_map


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class DeepConvexStackConfig:
    d_l2_attn: int = 128
    d_l2_bilin: int = 96
    d_k: int = 64
    w2: int = 512
    top_k: int = 32
    tau_grid: tuple[float, ...] = (6.0, 10.0, 14.0)
    gamma_grid: tuple[float, ...] = (0.05, 0.15, 0.35)
    grid_eval_docs: int = 64
    grid_probe_eta: float = 0.15
    n_sweeps: int = 3
    v2_maxiter: int = 14
    wa_maxiter: int = 10
    pq_maxiter: int = 8
    pr_maxiter: int = 8
    polish_lam_v_grid: tuple[float, ...] = (3e-5, 1e-5, 3e-6, 1e-6)
    polish_maxiter: int = 10
    lbfgs_maxcor: int = 10
    lam_v: float = 3e-6
    lam_wa: float = 1e-5
    lam_pq: float = 1e-5
    lam_pr: float = 1e-5
    lam_b: float = 1e-8
    doc_batch_tokens: int = 65_536
    gpu_chunk_tokens: int = 8_192
    det_chunk_rows: int = 64
    a_cache_avail_ram_frac: float = 0.55
    device: str = "cuda"
    seed: int = 20261201

    @classmethod
    def smoke(cls, device: str = "cpu") -> DeepConvexStackConfig:
        return cls(
            d_l2_attn=16,
            d_l2_bilin=12,
            d_k=8,
            w2=24,
            top_k=6,
            tau_grid=(6.0, 12.0),
            gamma_grid=(0.05, 0.25),
            grid_eval_docs=8,
            grid_probe_eta=0.15,
            n_sweeps=2,
            v2_maxiter=8,
            wa_maxiter=6,
            pq_maxiter=5,
            pr_maxiter=5,
            polish_lam_v_grid=(1e-3, 1e-4, 1e-5),
            polish_maxiter=6,
            lbfgs_maxcor=8,
            lam_v=1e-4,
            lam_wa=1e-4,
            lam_pq=1e-4,
            lam_pr=1e-4,
            lam_b=1e-8,
            doc_batch_tokens=2_048,
            gpu_chunk_tokens=512,
            a_cache_avail_ram_frac=0.55,
            device=device,
            seed=20261201,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> DeepConvexStackConfig:
        return cls(device=device)


def _avail_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 16 * (1024**3)


def compute_readout_gram_projection(V_eff_f64: np.ndarray, d_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form frozen readout-Gram projection `K_mat = E Λ^{1/2}` (`(d1, d_k_eff) fp64`, sign-canonical)."""
    V = np.ascontiguousarray(V_eff_f64, dtype=np.float64)
    d1 = int(V.shape[1])
    dk_eff = min(int(d_k), d1)
    gram = V.T @ V  # (d1, d1) symmetric PSD
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    # Sort descending by eigenvalue
    order = np.argsort(eigvals)[::-1][:dk_eff]
    lams = np.maximum(eigvals[order], 0.0)
    evecs = np.ascontiguousarray(eigvecs[:, order], dtype=np.float64)
    # Sign-canonicalize every eigenvector deterministically (R2)
    evecs = _canonical_sign_np(evecs)
    K_mat = np.ascontiguousarray(evecs * np.sqrt(lams)[None, :], dtype=np.float64)
    return K_mat, lams


def _det_init_matrix(rows: int, cols: int, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((int(rows), int(cols))).astype(np.float64)
    rms = math.sqrt(float(np.mean(mat * mat))) if mat.size > 0 else 1.0
    if rms > 1e-12:
        mat *= float(scale) / rms
    return np.ascontiguousarray(mat, dtype=np.float64)


# ---------------------------------------------------------------------------
# Strictly Causal Layer-2 State-Addressed Induction & Row-Independent Eval Kernels
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _project_norm_key_f64(h1_row: np.ndarray, K_mat: np.ndarray, out_q: np.ndarray) -> None:
    d1 = K_mat.shape[0]
    dk = K_mat.shape[1]
    n2 = 0.0
    for c in range(dk):
        acc = 0.0
        for r in range(d1):
            acc += h1_row[r] * K_mat[r, c]
        out_q[c] = acc
        n2 += acc * acc
    norm = math.sqrt(n2)
    inv_n = 1.0 / norm if norm > 1e-12 else 1e12
    for c in range(dk):
        out_q[c] *= inv_n


@numba.njit(cache=True)
def _l2_attn_step_from_ring_f64(
    q_hat_t: np.ndarray,          # (d_k,) float64
    doc_pos: np.int32,
    q_ring: np.ndarray,           # (ring_size, d_k) float64
    h1_ring: np.ndarray,          # (ring_size, d1) float64
    tok_ring: np.ndarray,         # (ring_size,) int32
    ring_pos: np.int32,
    ring_mask: np.int32,
    V1_eff_f64: np.ndarray,       # (V, d1) float64
    w2: np.int32,
    top_k: np.int32,
    tau2: float,
    gamma: float,
    log_lag: np.ndarray,
    top_sc: np.ndarray,           # (top_k,) float64 scratch
    top_lag: np.ndarray,          # (top_k,) int32 scratch
    out_a_row: np.ndarray,        # (2*d1,) float64
) -> None:
    """Strictly causal `j in [t-w2, t-1]` (`d = 1..min(w2, t)`) top-k state-addressed induction."""
    d1 = h1_ring.shape[1]
    for j in range(2 * d1):
        out_a_row[j] = 0.0
    if doc_pos <= 0:
        return

    nc = doc_pos if doc_pos < w2 else w2
    k_eff = top_k if top_k < nc else nc
    k_len = np.int32(0)

    # Strict `d = 1..nc` -> `j = t - d <= t - 1`; strict `>` insertion guarantees smaller `d` wins ties (R3!)
    for d in range(1, nc + 1):
        d32 = np.int32(d)
        idx = (ring_pos - d32) & ring_mask
        sim = _dot_f64(q_hat_t, q_ring[idx])
        sc = tau2 * sim - gamma * log_lag[d]
        k_len = _topk_insert_strict_gt(sc, d32, top_sc, top_lag, k_len, k_eff)

    mx = top_sc[0]
    s_exp = 0.0
    for i in range(k_len):
        e = math.exp(top_sc[i] - mx)
        top_sc[i] = e
        s_exp += e
    inv_s = 1.0 / s_exp

    for i in range(k_len):
        wt = top_sc[i] * inv_s
        idx = (ring_pos - top_lag[i]) & ring_mask
        h_j = h1_ring[idx]
        v_j = V1_eff_f64[tok_ring[idx]]
        for c in range(d1):
            out_a_row[c] += wt * h_j[c]
            out_a_row[d1 + c] += wt * v_j[c]


@numba.njit(cache=True)
def _l2_assemble_h2_row_f64(
    h1_t: np.ndarray,           # (d1,) float64
    h1_prev: np.ndarray,        # (d1,) float64 (zeros at t=0)
    a_t: np.ndarray,            # (2*d1,) float64
    W_a: np.ndarray,            # (2*d1, d_attn) float64
    P_q: np.ndarray,            # (d1, d_bilin) float64
    P_r: np.ndarray,            # (d1, d_bilin) float64
    out_h2_row: np.ndarray,     # (d2,) float64
) -> None:
    """ONE row-independent CPU `fp64` Layer-2 feature assembly kernel (R1: guaranteed 0.0 ULP parity!)."""
    d1 = len(h1_t)
    d_attn = W_a.shape[1]
    d_bilin = P_q.shape[1]

    # (a) Pass-through h1_t
    for j in range(d1):
        out_h2_row[j] = h1_t[j]

    # (b) Projected state-addressed induction W_a^T a_t
    two_d1 = 2 * d1
    for c in range(d_attn):
        acc = 0.0
        for r in range(two_d1):
            acc += a_t[r] * W_a[r, c]
        out_h2_row[d1 + c] = acc

    # (c) Cross-step bilinear (h1_t @ P_q) * (h1_{t-1} @ P_r)
    off_b = d1 + d_attn
    for c in range(d_bilin):
        q_acc = 0.0
        r_acc = 0.0
        for r in range(d1):
            q_acc += h1_t[r] * P_q[r, c]
            r_acc += h1_prev[r] * P_r[r, c]
        out_h2_row[off_b + c] = q_acc * r_acc


@numba.njit(nogil=True, cache=True)
def _l2_eval_doc_h2_numba(
    doc_tokens: np.ndarray,    # (T,) int32
    h1_doc: np.ndarray,        # (T, d1) float64
    K_mat: np.ndarray,         # (d1, d_k) float64
    V1_eff: np.ndarray,        # (V, d1) float64
    W_a: np.ndarray,           # (2*d1, d_attn) float64
    P_q: np.ndarray,           # (d1, d_bilin) float64
    P_r: np.ndarray,           # (d1, d_bilin) float64
    w2: np.int32,
    top_k: np.int32,
    tau2: float,
    gamma: float,
    ring_size: np.int32,
    log_lag: np.ndarray,
    out_h2: np.ndarray,        # (T, d2) float64
) -> None:
    """Strictly causal doc Layer-2 assembly calling the exact same step kernels as `step_predict_batch`."""
    T = len(doc_tokens)
    d1 = h1_doc.shape[1]
    dk = K_mat.shape[1]
    ring_mask = ring_size - np.int32(1)

    q_ring = np.zeros((ring_size, dk), dtype=np.float64)
    h1_ring = np.zeros((ring_size, d1), dtype=np.float64)
    tok_ring = np.zeros(ring_size, dtype=np.int32)
    h1_prev = np.zeros(d1, dtype=np.float64)
    ring_pos = np.int32(0)

    q_hat_t = np.empty(dk, dtype=np.float64)
    a_t = np.empty(2 * d1, dtype=np.float64)
    top_sc = np.empty(top_k, dtype=np.float64)
    top_lag = np.empty(top_k, dtype=np.int32)

    for t in range(T):
        # 1. Predict BEFORE observing doc_tokens[t] (strictly causal j <= t - 1!)
        _project_norm_key_f64(h1_doc[t], K_mat, q_hat_t)
        _l2_attn_step_from_ring_f64(
            q_hat_t, np.int32(t), q_ring, h1_ring, tok_ring, ring_pos, ring_mask,
            V1_eff, w2, top_k, tau2, gamma, log_lag, top_sc, top_lag, a_t,
        )
        _l2_assemble_h2_row_f64(
            h1_doc[t], h1_prev, a_t, W_a, P_q, P_r, out_h2[t],
        )

        # 2. Observe doc_tokens[t] STRICTLY AFTER prediction
        wt = doc_tokens[t]
        for c in range(dk):
            q_ring[ring_pos, c] = q_hat_t[c]
        for c in range(d1):
            val = h1_doc[t, c]
            h1_ring[ring_pos, c] = val
            h1_prev[c] = val
        tok_ring[ring_pos] = wt
        ring_pos = (ring_pos + np.int32(1)) & ring_mask


@numba.njit(nogil=True, cache=True)
def _l2_eval_stream_h2_range_numba(
    active_idx: np.ndarray,
    j_start: np.int32,
    j_end: np.int32,
    h1_act: np.ndarray,        # (B_act, d1) float64
    doc_pos_arr: np.ndarray,   # (B_total,) int32
    q_ring_3d: np.ndarray,     # (B_total, ring_size, d_k) float64
    h1_ring_3d: np.ndarray,    # (B_total, ring_size, d1) float64
    tok_ring_2d: np.ndarray,   # (B_total, ring_size) int32
    h1_prev_2d: np.ndarray,    # (B_total, d1) float64
    ring_pos_arr: np.ndarray,  # (B_total,) int32
    ring_mask: np.int32,
    K_mat: np.ndarray,
    V1_eff: np.ndarray,
    W_a: np.ndarray,
    P_q: np.ndarray,
    P_r: np.ndarray,
    w2: np.int32,
    top_k: np.int32,
    tau2: float,
    gamma: float,
    log_lag: np.ndarray,
    out_h2: np.ndarray,        # (B_act, d2) float64
) -> None:
    d1 = h1_act.shape[1]
    dk = K_mat.shape[1]

    q_hat_t = np.empty(dk, dtype=np.float64)
    a_t = np.empty(2 * d1, dtype=np.float64)
    top_sc = np.empty(top_k, dtype=np.float64)
    top_lag = np.empty(top_k, dtype=np.int32)

    for j in range(j_start, j_end):
        slot = active_idx[j]
        _project_norm_key_f64(h1_act[j], K_mat, q_hat_t)
        _l2_attn_step_from_ring_f64(
            q_hat_t, doc_pos_arr[slot], q_ring_3d[slot], h1_ring_3d[slot], tok_ring_2d[slot],
            ring_pos_arr[slot], ring_mask, V1_eff, w2, top_k, tau2, gamma, log_lag,
            top_sc, top_lag, a_t,
        )
        _l2_assemble_h2_row_f64(
            h1_act[j], h1_prev_2d[slot], a_t, W_a, P_q, P_r, out_h2[j],
        )


@numba.njit(cache=True)
def _l2_stream_observe_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    h1_act: np.ndarray,
    K_mat: np.ndarray,
    doc_pos_arr: np.ndarray,
    q_ring_3d: np.ndarray,
    h1_ring_3d: np.ndarray,
    tok_ring_2d: np.ndarray,
    h1_prev_2d: np.ndarray,
    ring_pos_arr: np.ndarray,
    ring_mask: np.int32,
) -> None:
    d1 = h1_act.shape[1]
    dk = K_mat.shape[1]
    q_hat_t = np.empty(dk, dtype=np.float64)
    for j in range(len(active_idx)):
        slot = active_idx[j]
        rp = ring_pos_arr[slot]
        _project_norm_key_f64(h1_act[j], K_mat, q_hat_t)
        for c in range(dk):
            q_ring_3d[slot, rp, c] = q_hat_t[c]
        for c in range(d1):
            val = h1_act[j, c]
            h1_ring_3d[slot, rp, c] = val
            h1_prev_2d[slot, c] = val
        tok_ring_2d[slot, rp] = tokens[j]
        ring_pos_arr[slot] = (rp + np.int32(1)) & ring_mask
        doc_pos_arr[slot] += np.int32(1)


@numba.njit(nogil=True, cache=True)
def _l2_corpus_attn_range_numba(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    h1_chunk_f64: np.ndarray,  # (n_ch, d1) float64
    d_start: np.int32,
    d_end: np.int32,
    base_tok: np.int64,
    K_mat: np.ndarray,         # (d1, d_k) float64
    V1_eff: np.ndarray,        # (V, d1) float64
    w2: np.int32,
    top_k: np.int32,
    tau2: float,
    gamma: float,
    ring_size: np.int32,
    log_lag: np.ndarray,
    out_a_f64: np.ndarray,     # (n_ch, 2*d1) float64
) -> None:
    d1 = h1_chunk_f64.shape[1]
    dk = K_mat.shape[1]
    ring_mask = ring_size - np.int32(1)

    q_ring = np.zeros((ring_size, dk), dtype=np.float64)
    h1_ring = np.zeros((ring_size, d1), dtype=np.float64)
    tok_ring = np.zeros(ring_size, dtype=np.int32)
    h1_tmp = np.empty(d1, dtype=np.float64)
    q_hat_t = np.empty(dk, dtype=np.float64)
    top_sc = np.empty(top_k, dtype=np.float64)
    top_lag = np.empty(top_k, dtype=np.int32)

    for di in range(d_start, d_end):
        t0 = int(doc_starts[di])
        t1 = int(doc_starts[di + 1])
        ring_pos = np.int32(0)
        for t in range(t0, t1):
            rel = t - t0
            loc = t - base_tok
            for c in range(d1):
                h1_tmp[c] = h1_chunk_f64[loc, c]
            _project_norm_key_f64(h1_tmp, K_mat, q_hat_t)
            _l2_attn_step_from_ring_f64(
                q_hat_t, np.int32(rel), q_ring, h1_ring, tok_ring, ring_pos, ring_mask,
                V1_eff, w2, top_k, tau2, gamma, log_lag, top_sc, top_lag, out_a_f64[loc],
            )
            for c in range(dk):
                q_ring[ring_pos, c] = q_hat_t[c]
            for c in range(d1):
                h1_ring[ring_pos, c] = h1_tmp[c]
            tok_ring[ring_pos] = tok_ids[t]
            ring_pos = (ring_pos + np.int32(1)) & ring_mask


@torch.no_grad()
def _compute_l2_attn_batch_torch(
    tok_b: np.ndarray,
    doc_starts_b: np.ndarray,
    h1_b_t: torch.Tensor,     # (B_tok, d1) float32 on dev
    K_t: torch.Tensor,        # (d1, d_k) float32 on dev
    V1_eff_t: torch.Tensor,   # (V, d1) float32 on dev
    *,
    w2: int,
    top_k: int,
    tau2: float,
    gamma: float,
    chunk_tokens: int = 2048,
) -> torch.Tensor:
    """Fast GPU tiled Layer-2 state-addressed induction for training (`j in [t-w2, t-1]` strictly)."""
    dev = h1_b_t.device
    n_tok = len(tok_b)
    d1 = int(h1_b_t.shape[1])
    out = torch.zeros((n_tok, 2 * d1), device=dev, dtype=torch.float32)
    if n_tok == 0:
        return out

    # Project & normalize all batch keys once: (B_tok, d_k)
    q_all = h1_b_t @ K_t
    q_all = q_all / torch.linalg.norm(q_all, dim=-1, keepdim=True).clamp_min(1e-12)
    tok_t = torch.from_numpy(np.ascontiguousarray(tok_b, dtype=np.int64)).to(dev)

    doc_pos_np = np.empty(n_tok, dtype=np.int32)
    for di in range(max(0, len(doc_starts_b) - 1)):
        s, e = int(doc_starts_b[di]), int(doc_starts_b[di + 1])
        if e > s:
            doc_pos_np[s:e] = np.arange(e - s, dtype=np.int32)
    pos_all = torch.from_numpy(doc_pos_np.astype(np.int64)).to(dev)

    W2 = int(w2)
    k_cap = min(int(top_k), W2)
    d_vec = torch.arange(1, W2 + 1, device=dev, dtype=torch.long)
    log_lag = torch.log(d_vec.to(torch.float32))
    neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
    lag_tile = 64

    for c0 in range(0, n_tok, chunk_tokens):
        c1 = min(n_tok, c0 + chunk_tokens)
        B = c1 - c0
        pos_b = pos_all[c0:c1]  # (B,)
        g_t = torch.arange(c0, c1, device=dev, dtype=torch.long)  # (B,)
        q_cur = q_all[c0:c1]  # (B, d_k)
        valid = pos_b[:, None] >= d_vec[None, :]  # (B, W2) since j = t - d >= 0 <=> pos >= d!
        has_any = pos_b >= 1

        sc = torch.empty((B, W2), device=dev, dtype=torch.float32)
        for l0 in range(0, W2, lag_tile):
            l1 = min(W2, l0 + lag_tile)
            j_idx = torch.clamp(g_t[:, None] - d_vec[None, l0:l1], min=0)
            K_blk = q_all[j_idx]  # (B, tl, d_k)
            sim = torch.bmm(K_blk, q_cur.unsqueeze(-1)).squeeze(-1)
            sc[:, l0:l1] = torch.where(
                valid[:, l0:l1],
                float(tau2) * sim - float(gamma) * log_lag[None, l0:l1],
                neg_inf,
            )
            del K_blk

        top_v, top_idx = torch.topk(sc, k=k_cap, dim=-1, largest=True, sorted=True)
        top_m = torch.gather(valid, 1, top_idx).to(torch.float32)
        alpha = torch.softmax(top_v, dim=-1) * top_m
        alpha = (alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-30)) * has_any[:, None].to(torch.float32)

        j_top = torch.clamp(g_t[:, None] - (top_idx + 1), min=0)  # (B, k_cap)
        H_val = h1_b_t[j_top]             # (B, k_cap, d1)
        V_val = V1_eff_t[tok_t[j_top]]    # (B, k_cap, d1)
        out[c0:c1, :d1] = torch.bmm(alpha.unsqueeze(1), H_val).squeeze(1)
        out[c0:c1, d1:] = torch.bmm(alpha.unsqueeze(1), V_val).squeeze(1)
        del H_val, V_val, sc

    return out


# ---------------------------------------------------------------------------
# DeepConvexStackPredictor (`s7c_stack`, strictly `tier="tier1"`)
# ---------------------------------------------------------------------------
class DeepConvexStackPredictor:
    """Track 7C 2-Layer Stagewise Deep Convex Stack over frozen Layer-1 `ACBLv2Predictor`."""

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        layer1: ACBLv2Predictor,
        cfg: DeepConvexStackConfig | None = None,
        *,
        vocab_bytes: Sequence[bytes] | None = None,
        piece_map: VocabPieceMap | None = None,
        name: str = "s7c_stack",
    ) -> None:
        self.layer1 = layer1
        self.cfg = cfg if cfg is not None else DeepConvexStackConfig.full()
        self.name = str(name)
        self.tier = "tier1"
        self.exact_batch_stream_cdf = True

        dev = torch.device(self.cfg.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        self._device: torch.device = dev
        self.device: str = str(dev)

        self.vocab_size: int = int(layer1.vocab_size)
        self.d1: int = int(layer1.cfg.d_out)
        self.d_attn: int = int(self.cfg.d_l2_attn)
        self.d_bilin: int = int(self.cfg.d_l2_bilin)
        self.d2: int = self.d1 + self.d_attn + self.d_bilin

        if piece_map is not None:
            self.piece_map = piece_map
        elif layer1.piece_map is not None:
            self.piece_map = layer1.piece_map
        elif vocab_bytes is not None:
            self.piece_map = build_vocab_piece_map(vocab_bytes)
        else:
            raise ValueError("DeepConvexStackPredictor requires fitted layer1 with piece_map or vocab_bytes")

        self.sf_id: np.ndarray = np.ascontiguousarray(self.piece_map.shared_first_id, dtype=np.int32)
        self.sl_id: np.ndarray = np.ascontiguousarray(self.piece_map.shared_last_id, dtype=np.int32)
        self.n_sf: int = int(self.piece_map.n_shared_first)
        self.n_sl: int = int(self.piece_map.n_shared_last)

        # Frozen Layer-1 readout-Gram key projection K_mat (R2)
        self.K_mat: np.ndarray = np.empty((self.d1, 0), dtype=np.float64)
        self.K_eigvals: np.ndarray = np.empty(0, dtype=np.float64)
        self.tau2: float = float(self.cfg.tau_grid[0])
        self.gamma: float = float(self.cfg.gamma_grid[0])

        # Trainable Layer-2 block-convex parameters (CPU fp64 canonical)
        self.W_a: np.ndarray = np.empty((2 * self.d1, self.d_attn), dtype=np.float64)
        self.P_q: np.ndarray = np.empty((self.d1, self.d_bilin), dtype=np.float64)
        self.P_r: np.ndarray = np.empty((self.d1, self.d_bilin), dtype=np.float64)
        self.V2_tok: np.ndarray = np.empty((self.vocab_size, self.d2), dtype=np.float64)
        self.V2_first: np.ndarray = np.empty((self.n_sf, self.d2), dtype=np.float64)
        self.V2_last: np.ndarray = np.empty((self.n_sl, self.d2), dtype=np.float64)
        self.b2: np.ndarray = np.empty(self.vocab_size, dtype=np.float64)
        self.V2_eff: np.ndarray = np.empty((self.vocab_size, self.d2), dtype=np.float64)
        self._V2_out_t_f64: torch.Tensor | None = None
        self._b2_t_f64: torch.Tensor | None = None
        self._V2_out_t_f32: torch.Tensor | None = None
        self._b2_t_f32: torch.Tensor | None = None

        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

        # Streaming state (allocated on reset_batch)
        self._ring_size: int = _next_pow2(int(self.cfg.w2) + 4)
        self._ring_mask: int = self._ring_size - 1
        self._log_lag: np.ndarray = _build_log_lag_lut(np.int32(self.cfg.w2))
        self._l1_stream: ACBLv2StreamState | None = None
        self._l1_hist: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._q_ring: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self._h1_ring: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self._tok_ring: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._h1_prev: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._ring_pos: np.ndarray = np.empty(0, dtype=np.int32)
        self._doc_pos: np.ndarray = np.empty(0, dtype=np.int32)

    def _fold_v2(
        self, v_tok: np.ndarray, v_first: np.ndarray, v_last: np.ndarray
    ) -> np.ndarray:
        out = np.ascontiguousarray(v_tok, dtype=np.float64).copy()
        m_sf = self.sf_id >= 0
        if np.any(m_sf) and self.n_sf > 0:
            out[m_sf] += v_first[self.sf_id[m_sf]]
        m_sl = self.sl_id >= 0
        if np.any(m_sl) and self.n_sl > 0:
            out[m_sl] += v_last[self.sl_id[m_sl]]
        return out

    def _sync_v2_eff(self) -> None:
        self.V2_eff = self._fold_v2(self.V2_tok, self.V2_first, self.V2_last)
        dev = self._device
        if use_f64_inference(dev):
            self._V2_out_t_f64 = torch.from_numpy(np.ascontiguousarray(self.V2_eff.T, dtype=np.float64)).to(dev)
            self._b2_t_f64 = torch.from_numpy(np.ascontiguousarray(self.b2, dtype=np.float64)).to(dev)
            self._V2_out_t_f32 = None
            self._b2_t_f32 = None
        else:
            self._V2_out_t_f32 = torch.from_numpy(np.ascontiguousarray(self.V2_eff.T, dtype=np.float32)).to(dev)
            self._b2_t_f32 = torch.from_numpy(np.ascontiguousarray(self.b2, dtype=np.float32)).to(dev)
            self._V2_out_t_f64 = None
            self._b2_t_f64 = None

    def _extract_layer1_h1_doc_f64(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Exact CPU `fp64` Layer-1 `h1_t (T, d1)` — 0.0 ULP parity with streaming path."""
        l1 = self.layer1
        assert l1.tables is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.d1), dtype=np.float64)
        feats = extract_doc_eval_features_v2_f64(
            arr, l1.tables, l1.U_eff, l1.U_attn,
            w1=int(l1.cfg.w1), w2=int(l1.cfg.w2), d_k=int(l1.cfg.d_k),
            top_k=int(l1.cfg.top_k), rep_window=int(l1.cfg.rep_window),
        )
        ds = np.array([0, n], dtype=np.int64)
        lag_ids = _build_batch_lag_ids_numba(arr, ds, l1.cfg.max_lag, l1.bos_id)
        h1_f64 = np.empty((n, self.d1), dtype=np.float64)
        _dispatch_nogil_chunks(
            n,
            lambda s, e: _build_h_eval_rows_range(
                np.int32(s), np.int32(e),
                lag_ids, feats["s_f64"], feats["s_lag_f64"], feats["z_f64"], feats["a_f64"],
                l1.U_eff, l1.Q_eff, l1.C, l1.M, l1.W_z, l1.B, l1.N, l1.G_z, l1.A, h1_f64,
            ),
            min_per_worker=64,
        )
        return h1_f64

    @torch.no_grad()
    def _extract_layer1_h1_corpus_f16(
        self,
        docs: Sequence[np.ndarray],
        *,
        force_fp64: bool = False,
        _force_torch_path: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute frozen Layer-1 `h1` across flat corpus (`(N, d1) fp16` or `fp64` for FD checks)."""
        l1 = self.layer1
        assert l1.tables is not None
        corp = build_flat_corpus_v2(docs, l1.tables, rep_window=int(l1.cfg.rep_window))
        n_tok = corp.n_tokens
        out_dtype = np.float64 if force_fp64 else np.float16
        h1_all = np.empty((n_tok, self.d1), dtype=out_dtype)
        if n_tok == 0:
            return corp.tok_ids, corp.doc_starts, h1_all

        dev = self._device
        use_torch = ((dev.type == "cuda") or _force_torch_path) and (not force_fp64)
        tdtype = torch.float32

        if use_torch:
            U_t = torch.from_numpy(np.ascontiguousarray(l1.U_eff, dtype=np.float32)).to(dev)
            Q_t = torch.from_numpy(np.ascontiguousarray(l1.Q_eff, dtype=np.float32)).to(dev)
            C_t = torch.from_numpy(np.ascontiguousarray(l1.C, dtype=np.float32)).to(dev)
            M_t = torch.from_numpy(np.ascontiguousarray(l1.M, dtype=np.float32)).to(dev)
            Wz_t = torch.from_numpy(np.ascontiguousarray(l1.W_z, dtype=np.float32)).to(dev)
            B_t = torch.from_numpy(np.ascontiguousarray(l1.B, dtype=np.float32)).to(dev)
            N_t = torch.from_numpy(np.ascontiguousarray(l1.N, dtype=np.float32)).to(dev)
            Gz_t = torch.from_numpy(np.ascontiguousarray(l1.G_z, dtype=np.float32)).to(dev)
            A_t = torch.from_numpy(np.ascontiguousarray(l1.A, dtype=np.float32)).to(dev)

            n_docs = len(corp.doc_starts) - 1
            max_bt = int(self.cfg.doc_batch_tokens)
            d_lo = 0
            while d_lo < n_docs:
                t0 = int(corp.doc_starts[d_lo])
                d_hi = d_lo + 1
                while d_hi < n_docs and (int(corp.doc_starts[d_hi + 1]) - t0) <= max_bt:
                    d_hi += 1
                tb, dsb, srb, spb, scb, zb = corp.slice_doc_batch(d_lo, d_hi)
                nb = len(tb)
                d_lo = d_hi
                if nb == 0:
                    continue
                s_b = compute_doc_batch_states_f32(tb, dsb, srb, spb, scb, l1.U_eff.astype(np.float32))
                # Lagged bilinear states (0 at doc start, else s_b[t-1, (1,4,5)])
                s_lag_b = np.zeros((nb, 3, l1.cfg.d_u), dtype=np.float32)
                for di in range(len(dsb) - 1):
                    s0_d, s1_d = int(dsb[di]), int(dsb[di + 1])
                    if s1_d - s0_d > 1:
                        s_lag_b[s0_d + 1 : s1_d, 0, :] = s_b[s0_d : s1_d - 1, 1, :]
                        s_lag_b[s0_d + 1 : s1_d, 1, :] = s_b[s0_d : s1_d - 1, 4, :]
                        s_lag_b[s0_d + 1 : s1_d, 2, :] = s_b[s0_d : s1_d - 1, 5, :]
                a_b = compute_doc_batch_attn_v2_f32(
                    tb, dsb, l1.U_attn,
                    w1=int(l1.cfg.w1), w2=int(l1.cfg.w2), d_k=int(l1.cfg.d_k),
                    top_k=int(l1.cfg.top_k), device=str(dev),
                )
                lag_ids = _build_batch_lag_ids_numba(tb, dsb, l1.cfg.max_lag, l1.bos_id)

                ch_sz = int(self.cfg.gpu_chunk_tokens)
                for c0 in range(0, nb, ch_sz):
                    c1 = min(nb, c0 + ch_sz)
                    lid = torch.from_numpy(np.ascontiguousarray(lag_ids[:, c0:c1], dtype=np.int64)).to(dev)
                    zc = torch.from_numpy(np.ascontiguousarray(zb[c0:c1])).to(dev).to(tdtype)
                    sc_t = torch.from_numpy(np.ascontiguousarray(s_b[c0:c1])).to(dev)
                    sl_t = torch.from_numpy(np.ascontiguousarray(s_lag_b[c0:c1])).to(dev)
                    ac_t = torch.from_numpy(np.ascontiguousarray(a_b[c0:c1])).to(dev)

                    h_add = zc @ Wz_t
                    for k in range(l1.cfg.n_lags):
                        h_add.add_(U_t[lid[k]] @ C_t[k])
                    for m in range(6):
                        h_add.add_(sc_t[:, m, :] @ M_t[m])

                    g_bil = zc @ Gz_t
                    for k in range(l1.cfg.n_bilin_lags):
                        g_bil.add_(U_t[lid[1 + k]] @ B_t[k])
                    for m in range(3):
                        g_bil.add_(sl_t[:, m, :] @ N_t[m])
                    h_bil = Q_t[lid[0]] * g_bil
                    h_att = ac_t[:, 0, :] @ A_t[0] + ac_t[:, 1, :] @ A_t[1]

                    hc = torch.cat([h_add, h_bil, h_att], dim=-1)
                    h1_all[t0 + c0 : t0 + c1] = hc.to(torch.float16).cpu().numpy()
        else:
            for di, d in enumerate(docs):
                s, e = int(corp.doc_starts[di]), int(corp.doc_starts[di + 1])
                if e > s:
                    h_d = self._extract_layer1_h1_doc_f64(d)
                    h1_all[s:e] = h_d if force_fp64 else h_d.astype(np.float16)

        return corp.tok_ids, corp.doc_starts, h1_all

    def _compute_corpus_l2_attn(
        self,
        tok_ids: np.ndarray,
        doc_starts: np.ndarray,
        h1_all: np.ndarray,
        tau2: float,
        gamma: float,
        *,
        force_fp64: bool = False,
    ) -> np.ndarray:
        """Compute Layer-2 `a_t (N, 2*d1)` (`fp16` on full fit, `fp64` when `force_fp64`)."""
        n_tok = len(tok_ids)
        out_dtype = np.float64 if force_fp64 else np.float16
        out = np.empty((n_tok, 2 * self.d1), dtype=out_dtype)
        if n_tok == 0:
            return out

        dev = self._device
        if dev.type == "cuda" and (not force_fp64):
            K_t = torch.from_numpy(np.ascontiguousarray(self.K_mat, dtype=np.float32)).to(dev)
            V1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.V_eff, dtype=np.float32)).to(dev)
            batches = _build_doc_batches(doc_starts, int(self.cfg.doc_batch_tokens))
            for t0, t1, dsb in batches:
                if t1 <= t0:
                    continue
                tb = tok_ids[t0:t1]
                h1_t = torch.from_numpy(np.ascontiguousarray(h1_all[t0:t1])).to(dev).to(torch.float32)
                a_t = _compute_l2_attn_batch_torch(
                    tb, dsb, h1_t, K_t, V1_t,
                    w2=int(self.cfg.w2), top_k=int(self.cfg.top_k),
                    tau2=float(tau2), gamma=float(gamma), chunk_tokens=2048,
                )
                out[t0:t1] = a_t.to(torch.float16).cpu().numpy()
                del h1_t, a_t
            return out

        # CPU Numba fp64 path (cast each <=32K chunk to fp64 so Numba never sees float16)
        n_docs = max(0, len(doc_starts) - 1)
        chunk_cap = 32_768
        d_lo = 0
        while d_lo < n_docs:
            t_lo = int(doc_starts[d_lo])
            d_hi = d_lo + 1
            while d_hi < n_docs and (int(doc_starts[d_hi + 1]) - t_lo) <= chunk_cap:
                d_hi += 1
            t_hi = int(doc_starts[d_hi])
            n_ch = t_hi - t_lo
            if n_ch > 0:
                h1_ch_f64 = np.ascontiguousarray(h1_all[t_lo:t_hi], dtype=np.float64)
                a_ch = np.empty((n_ch, 2 * self.d1), dtype=np.float64)
                _dispatch_nogil_chunks(
                    d_hi - d_lo,
                    lambda ds, de, _d0=d_lo, _t0=t_lo, _h1=h1_ch_f64, _a=a_ch: _l2_corpus_attn_range_numba(
                        tok_ids, doc_starts, _h1,
                        np.int32(_d0 + ds), np.int32(_d0 + de), np.int64(_t0),
                        self.K_mat, self.layer1.V_eff,
                        np.int32(self.cfg.w2), np.int32(self.cfg.top_k),
                        float(tau2), float(gamma), np.int32(self._ring_size), self._log_lag, _a,
                    ),
                    min_per_worker=1,
                )
                out[t_lo:t_hi] = a_ch if force_fp64 else a_ch.astype(np.float16)
            d_lo = d_hi
        return out

    def _select_tau_gamma_on_dev(self, dev_docs: Sequence[np.ndarray]) -> tuple[float, float, dict[str, float]]:
        """Select `(tau_2, gamma)` from frozen 3×3 grid strictly on `dev_all_clean` (R7, zero gate touch)."""
        cand_docs = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if not cand_docs:
            return float(self.cfg.tau_grid[0]), float(self.cfg.gamma_grid[0]), {}
        step = max(1, len(cand_docs) // max(1, int(self.cfg.grid_eval_docs)))
        sub_docs = cand_docs[::step]
        tok_d, ds_d, h1_d = self._extract_layer1_h1_corpus_f16(sub_docs, force_fp64=False)
        n_d = len(tok_d)
        if n_d == 0:
            return float(self.cfg.tau_grid[0]), float(self.cfg.gamma_grid[0]), {}

        dev = self._device
        use_gpu = dev.type == "cuda"
        V1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.V_eff, dtype=np.float32)).to(dev)
        b1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.b, dtype=np.float32)).to(dev)
        eta = float(self.cfg.grid_probe_eta)
        scores: dict[str, float] = {}
        best_pair = (float(self.cfg.tau_grid[0]), float(self.cfg.gamma_grid[0]))
        best_nll = float("inf")

        with torch.no_grad():
            for tau in self.cfg.tau_grid:
                for gam in self.cfg.gamma_grid:
                    a_d = self._compute_corpus_l2_attn(tok_d, ds_d, h1_d, float(tau), float(gam), force_fp64=False)
                    tot_nll = 0.0
                    ch = int(self.cfg.gpu_chunk_tokens)
                    for c0 in range(0, n_d, ch):
                        c1 = min(n_d, c0 + ch)
                        hc = torch.from_numpy(np.ascontiguousarray(h1_d[c0:c1])).to(dev).to(torch.float32)
                        av = torch.from_numpy(np.ascontiguousarray(a_d[c0:c1, self.d1 :])).to(dev).to(torch.float32)
                        yc = torch.from_numpy(np.ascontiguousarray(tok_d[c0:c1], dtype=np.int64)).to(dev)
                        logits = (hc + eta * av) @ V1_t.t() + b1_t[None, :]
                        rows = torch.arange(c1 - c0, device=dev)
                        lse = torch.logsumexp(logits, dim=-1)
                        tot_nll += float((lse - logits[rows, yc]).sum(dtype=torch.float64).item())
                    nll = tot_nll / float(n_d)
                    scores[f"tau={tau}_gamma={gam}"] = float(nll)
                    if nll < best_nll:
                        best_nll = nll
                        best_pair = (float(tau), float(gam))
                    del a_d
        return best_pair[0], best_pair[1], scores

    def _init_layer2_params(self) -> None:
        """Initialize Layer 2 at exact Layer-1 logits (`V2[:, :d1] = V1`, `V2[:, d1:] = 0`, nonzero `W_a/P_q/P_r`)."""
        l1 = self.layer1
        self.K_mat, self.K_eigvals = compute_readout_gram_projection(l1.V_eff, int(self.cfg.d_k))

        self.V2_tok = np.zeros((self.vocab_size, self.d2), dtype=np.float64)
        self.V2_first = np.zeros((self.n_sf, self.d2), dtype=np.float64)
        self.V2_last = np.zeros((self.n_sl, self.d2), dtype=np.float64)
        self.V2_tok[:, : self.d1] = l1.V_tok
        self.V2_first[:, : self.d1] = l1.V_first
        self.V2_last[:, : self.d1] = l1.V_last
        self.b2 = l1.b.copy()

        # Deterministic nonzero initial projections so Sweep 1 Block V2 has immediate strong gradient
        self.W_a = _det_init_matrix(2 * self.d1, self.d_attn, 0.10, self.cfg.seed + 11)
        self.P_q = _det_init_matrix(self.d1, self.d_bilin, 0.20, self.cfg.seed + 23)
        self.P_r = _det_init_matrix(self.d1, self.d_bilin, 0.20, self.cfg.seed + 37)
        self._sync_v2_eff()

    def _build_prev_h1_indices(self, doc_starts: np.ndarray, n_tok: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(prev_idx (N,) int32, has_prev (N,) uint8)` where `prev_idx[t] = max(t-1, t0)`."""
        prev_idx = np.zeros(n_tok, dtype=np.int32)
        has_prev = np.zeros(n_tok, dtype=np.uint8)
        for di in range(max(0, len(doc_starts) - 1)):
            s, e = int(doc_starts[di]), int(doc_starts[di + 1])
            if e - s > 1:
                prev_idx[s + 1 : e] = np.arange(s, e - 1, dtype=np.int32)
                has_prev[s + 1 : e] = np.uint8(1)
            if e > s:
                prev_idx[s] = np.int32(s)
        return prev_idx, has_prev

    def _compute_jacobi_v2(self, tok_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact summed-frequency diagonal Jacobi preconditioner for `(V2_tok, V2_first, V2_last, b2)`."""
        V = self.vocab_size
        cnts = np.bincount(tok_ids, minlength=V).astype(np.float64)
        p_v = cnts / max(float(len(tok_ids)), 1.0)
        f_sf = np.bincount(self.sf_id[self.sf_id >= 0], weights=p_v[self.sf_id >= 0], minlength=self.n_sf) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
        f_sl = np.bincount(self.sl_id[self.sl_id >= 0], weights=p_v[self.sl_id >= 0], minlength=self.n_sl) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
        eps_s = 1e-4
        s_vt = 1.0 / np.sqrt(p_v + eps_s)
        s_vf = 1.0 / np.sqrt(f_sf + eps_s) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
        s_vl = 1.0 / np.sqrt(f_sl + eps_s) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
        s_b = 1.0 / np.sqrt(p_v + eps_s)
        return s_vt, s_vf, s_vl, s_b

    # ---- Block 1: Convex Readout V2 (V2_tok, V2_first, V2_last, b2) ----
    @torch.no_grad()
    def _block_v2_obj_grad(
        self,
        x_flat: np.ndarray,
        tok_ids: np.ndarray,
        doc_starts: np.ndarray,
        h1_all: np.ndarray,
        a_all: np.ndarray | None,
        prev_idx: np.ndarray,
        has_prev: np.ndarray,
        lam_v: float,
        scale_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        *,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        V, d2 = self.vocab_size, self.d2
        n_sf, n_sl = self.n_sf, self.n_sl
        sz_vt = V * d2
        sz_vf = n_sf * d2
        sz_vl = n_sl * d2

        vt = x_flat[:sz_vt].reshape(V, d2).copy()
        vf = x_flat[sz_vt : sz_vt + sz_vf].reshape(n_sf, d2).copy()
        vl = x_flat[sz_vt + sz_vf : sz_vt + sz_vf + sz_vl].reshape(n_sl, d2).copy()
        b = x_flat[sz_vt + sz_vf + sz_vl :].copy()
        if scale_tuple is not None:
            s_vt, s_vf, s_vl, s_b = scale_tuple
            vt *= s_vt[:, None]
            if n_sf > 0:
                vf *= s_vf[:, None]
            if n_sl > 0:
                vl *= s_vl[:, None]
            b *= s_b

        V_eff = self._fold_v2(vt, vf, vl)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        V_t = torch.from_numpy(np.ascontiguousarray(V_eff)).to(dev, dtype=tdtype)
        b_t = torch.from_numpy(np.ascontiguousarray(b)).to(dev, dtype=tdtype)
        Wa_t = torch.from_numpy(np.ascontiguousarray(self.W_a)).to(dev, dtype=tdtype)
        Pq_t = torch.from_numpy(np.ascontiguousarray(self.P_q)).to(dev, dtype=tdtype)
        Pr_t = torch.from_numpy(np.ascontiguousarray(self.P_r)).to(dev, dtype=tdtype)
        K_t = torch.from_numpy(np.ascontiguousarray(self.K_mat, dtype=np.float32)).to(dev) if a_all is None else None
        V1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.V_eff, dtype=np.float32)).to(dev) if a_all is None else None

        n_tok = len(tok_ids)
        tot_nll = torch.zeros((), device=dev, dtype=torch.float64)
        g_V_eff = torch.zeros((V, d2), device=dev, dtype=torch.float64)
        g_b = torch.zeros(V, device=dev, dtype=torch.float64)

        batches = _build_doc_batches(doc_starts, int(self.cfg.doc_batch_tokens))
        ch = int(self.cfg.gpu_chunk_tokens)
        for t0, t1, dsb in batches:
            nb = t1 - t0
            if nb == 0:
                continue
            if a_all is None:
                assert K_t is not None and V1_t is not None
                h1_b_f32 = torch.from_numpy(np.ascontiguousarray(h1_all[t0:t1])).to(dev).to(torch.float32)
                a_b_gpu = _compute_l2_attn_batch_torch(
                    tok_ids[t0:t1], dsb, h1_b_f32, K_t, V1_t,
                    w2=int(self.cfg.w2), top_k=int(self.cfg.top_k),
                    tau2=float(self.tau2), gamma=float(self.gamma), chunk_tokens=2048,
                )
                del h1_b_f32
            else:
                a_b_gpu = None

            for c0 in range(0, nb, ch):
                c1 = min(nb, c0 + ch)
                B = c1 - c0
                g0, g1 = t0 + c0, t0 + c1
                h1_c = torch.from_numpy(np.ascontiguousarray(h1_all[g0:g1])).to(dev).to(tdtype)
                h1_p = torch.from_numpy(np.ascontiguousarray(h1_all[prev_idx[g0:g1]])).to(dev).to(tdtype)
                hp_m = torch.from_numpy(np.ascontiguousarray(has_prev[g0:g1])).to(dev).to(tdtype)[:, None]
                h1_p = h1_p * hp_m
                if a_b_gpu is not None:
                    a_c = a_b_gpu[c0:c1].to(tdtype)
                else:
                    assert a_all is not None
                    a_c = torch.from_numpy(np.ascontiguousarray(a_all[g0:g1])).to(dev).to(tdtype)
                y_c = torch.from_numpy(np.ascontiguousarray(tok_ids[g0:g1], dtype=np.int64)).to(dev)

                u_att = a_c @ Wa_t
                u_bil = (h1_c @ Pq_t) * (h1_p @ Pr_t)
                h2_c = torch.cat([h1_c, u_att, u_bil], dim=-1)  # (B, d2)

                logits = h2_c @ V_t.t() + b_t[None, :]
                lse = torch.logsumexp(logits, dim=-1)
                idx = torch.arange(B, device=dev)
                tot_nll.add_((lse - logits[idx, y_c]).sum(dtype=torch.float64))
                e_c = torch.exp(logits - lse[:, None])
                e_c[idx, y_c] -= 1.0
                g_V_eff.add_((e_c.t() @ h2_c).to(torch.float64))
                g_b.add_(e_c.sum(dim=0, dtype=torch.float64))
                del h1_c, h1_p, a_c, u_att, u_bil, h2_c, logits, lse, e_c
            if a_b_gpu is not None:
                del a_b_gpu

        inv_n = 1.0 / float(max(1, n_tok))
        nll = float(tot_nll.item()) * inv_n
        g_ve_np = g_V_eff.cpu().numpy() * inv_n
        g_b_np = g_b.cpu().numpy() * inv_n

        # Constituent adjoints (zero index_add_: pure NumPy deterministic bin-add on CPU fp64!)
        g_vt = g_ve_np + float(lam_v) * vt
        g_vf = np.zeros((n_sf, d2), dtype=np.float64)
        if n_sf > 0:
            m_sf = self.sf_id >= 0
            np.add.at(g_vf, self.sf_id[m_sf], g_ve_np[m_sf])
            g_vf += float(lam_v) * vf
        g_vl = np.zeros((n_sl, d2), dtype=np.float64)
        if n_sl > 0:
            m_sl = self.sl_id >= 0
            np.add.at(g_vl, self.sl_id[m_sl], g_ve_np[m_sl])
            g_vl += float(lam_v) * vl
        g_b_np += float(self.cfg.lam_b) * b

        reg = (
            0.5 * float(lam_v) * (float(np.sum(vt * vt)) + float(np.sum(vf * vf)) + float(np.sum(vl * vl)))
            + 0.5 * float(self.cfg.lam_b) * float(np.sum(b * b))
        )
        if scale_tuple is not None:
            s_vt, s_vf, s_vl, s_b = scale_tuple
            g_vt *= s_vt[:, None]
            if n_sf > 0:
                g_vf *= s_vf[:, None]
            if n_sl > 0:
                g_vl *= s_vl[:, None]
            g_b_np *= s_b
        grad = np.concatenate([g_vt.ravel(), g_vf.ravel(), g_vl.ravel(), g_b_np.ravel()]).astype(np.float64, copy=False)
        return float(nll + reg), grad

    # ---- Blocks 2/3/4: Convex W_a, P_q, P_r ----
    @torch.no_grad()
    def _block_proj_obj_grad(
        self,
        block_name: str,  # "wa" | "pq" | "pr"
        x_flat: np.ndarray,
        tok_ids: np.ndarray,
        doc_starts: np.ndarray,
        h1_all: np.ndarray,
        a_all: np.ndarray | None,
        prev_idx: np.ndarray,
        has_prev: np.ndarray,
        lam: float,
        *,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        d1, d_attn, d_bilin = self.d1, self.d_attn, self.d_bilin
        Wa = x_flat.reshape(2 * d1, d_attn) if block_name == "wa" else self.W_a
        Pq = x_flat.reshape(d1, d_bilin) if block_name == "pq" else self.P_q
        Pr = x_flat.reshape(d1, d_bilin) if block_name == "pr" else self.P_r

        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        V_t = torch.from_numpy(np.ascontiguousarray(self.V2_eff)).to(dev, dtype=tdtype)
        b_t = torch.from_numpy(np.ascontiguousarray(self.b2)).to(dev, dtype=tdtype)
        V_att_t = V_t[:, d1 : d1 + d_attn].contiguous()
        V_bil_t = V_t[:, d1 + d_attn :].contiguous()
        Wa_t = torch.from_numpy(np.ascontiguousarray(Wa)).to(dev, dtype=tdtype)
        Pq_t = torch.from_numpy(np.ascontiguousarray(Pq)).to(dev, dtype=tdtype)
        Pr_t = torch.from_numpy(np.ascontiguousarray(Pr)).to(dev, dtype=tdtype)
        K_t = torch.from_numpy(np.ascontiguousarray(self.K_mat, dtype=np.float32)).to(dev) if a_all is None else None
        V1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.V_eff, dtype=np.float32)).to(dev) if a_all is None else None

        n_tok = len(tok_ids)
        tot_nll = torch.zeros((), device=dev, dtype=torch.float64)
        g_shape = Wa.shape if block_name == "wa" else Pq.shape
        g_acc = torch.zeros(g_shape, device=dev, dtype=torch.float64)

        batches = _build_doc_batches(doc_starts, int(self.cfg.doc_batch_tokens))
        ch = int(self.cfg.gpu_chunk_tokens)
        for t0, t1, dsb in batches:
            nb = t1 - t0
            if nb == 0:
                continue
            if a_all is None:
                assert K_t is not None and V1_t is not None
                h1_b_f32 = torch.from_numpy(np.ascontiguousarray(h1_all[t0:t1])).to(dev).to(torch.float32)
                a_b_gpu = _compute_l2_attn_batch_torch(
                    tok_ids[t0:t1], dsb, h1_b_f32, K_t, V1_t,
                    w2=int(self.cfg.w2), top_k=int(self.cfg.top_k),
                    tau2=float(self.tau2), gamma=float(self.gamma), chunk_tokens=2048,
                )
                del h1_b_f32
            else:
                a_b_gpu = None

            for c0 in range(0, nb, ch):
                c1 = min(nb, c0 + ch)
                B = c1 - c0
                g0, g1 = t0 + c0, t0 + c1
                h1_c = torch.from_numpy(np.ascontiguousarray(h1_all[g0:g1])).to(dev).to(tdtype)
                h1_p = torch.from_numpy(np.ascontiguousarray(h1_all[prev_idx[g0:g1]])).to(dev).to(tdtype)
                hp_m = torch.from_numpy(np.ascontiguousarray(has_prev[g0:g1])).to(dev).to(tdtype)[:, None]
                h1_p = h1_p * hp_m
                if a_b_gpu is not None:
                    a_c = a_b_gpu[c0:c1].to(tdtype)
                else:
                    assert a_all is not None
                    a_c = torch.from_numpy(np.ascontiguousarray(a_all[g0:g1])).to(dev).to(tdtype)
                y_c = torch.from_numpy(np.ascontiguousarray(tok_ids[g0:g1], dtype=np.int64)).to(dev)

                u_att = a_c @ Wa_t
                q_c = h1_c @ Pq_t
                r_c = h1_p @ Pr_t
                u_bil = q_c * r_c
                h2_c = torch.cat([h1_c, u_att, u_bil], dim=-1)

                logits = h2_c @ V_t.t() + b_t[None, :]
                lse = torch.logsumexp(logits, dim=-1)
                idx = torch.arange(B, device=dev)
                tot_nll.add_((lse - logits[idx, y_c]).sum(dtype=torch.float64))
                e_c = torch.exp(logits - lse[:, None])
                e_c[idx, y_c] -= 1.0

                if block_name == "wa":
                    g_u = e_c @ V_att_t  # (B, d_attn)
                    g_acc.add_((a_c.t() @ g_u).to(torch.float64))
                elif block_name == "pq":
                    g_u = e_c @ V_bil_t  # (B, d_bilin)
                    g_acc.add_((h1_c.t() @ (g_u * r_c)).to(torch.float64))
                else:
                    g_u = e_c @ V_bil_t
                    g_acc.add_((h1_p.t() @ (g_u * q_c)).to(torch.float64))
                del h1_c, h1_p, a_c, u_att, q_c, r_c, u_bil, h2_c, logits, lse, e_c, g_u
            if a_b_gpu is not None:
                del a_b_gpu

        inv_n = 1.0 / float(max(1, n_tok))
        nll = float(tot_nll.item()) * inv_n
        param = Wa if block_name == "wa" else (Pq if block_name == "pq" else Pr)
        reg = 0.5 * float(lam) * float(np.sum(param * param))
        grad = g_acc.cpu().numpy() * inv_n + float(lam) * param
        return float(nll + reg), np.ascontiguousarray(grad.ravel(), dtype=np.float64)

    @torch.no_grad()
    def _build_cached_h2_f16(
        self,
        tok_ids: np.ndarray,
        doc_starts: np.ndarray,
        h1_all: np.ndarray,
        a_all: np.ndarray | None,
        prev_idx: np.ndarray,
        has_prev: np.ndarray,
        *,
        force_fp64: bool = False,
    ) -> np.ndarray:
        """Materialize `(N, d2)` Layer-2 features ONCE before Polish so `h1_all`/`a_all` can be freed!"""
        n_tok = len(tok_ids)
        out_dtype = np.float64 if force_fp64 else np.float16
        h2_out = np.empty((n_tok, self.d2), dtype=out_dtype)
        if n_tok == 0:
            return h2_out
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        Wa_t = torch.from_numpy(np.ascontiguousarray(self.W_a)).to(dev, dtype=tdtype)
        Pq_t = torch.from_numpy(np.ascontiguousarray(self.P_q)).to(dev, dtype=tdtype)
        Pr_t = torch.from_numpy(np.ascontiguousarray(self.P_r)).to(dev, dtype=tdtype)
        K_t = torch.from_numpy(np.ascontiguousarray(self.K_mat, dtype=np.float32)).to(dev) if a_all is None else None
        V1_t = torch.from_numpy(np.ascontiguousarray(self.layer1.V_eff, dtype=np.float32)).to(dev) if a_all is None else None

        batches = _build_doc_batches(doc_starts, int(self.cfg.doc_batch_tokens))
        ch = int(self.cfg.gpu_chunk_tokens)
        for t0, t1, dsb in batches:
            nb = t1 - t0
            if nb == 0:
                continue
            if a_all is None:
                assert K_t is not None and V1_t is not None
                h1_b_f32 = torch.from_numpy(np.ascontiguousarray(h1_all[t0:t1])).to(dev).to(torch.float32)
                a_b_gpu = _compute_l2_attn_batch_torch(
                    tok_ids[t0:t1], dsb, h1_b_f32, K_t, V1_t,
                    w2=int(self.cfg.w2), top_k=int(self.cfg.top_k),
                    tau2=float(self.tau2), gamma=float(self.gamma), chunk_tokens=2048,
                )
                del h1_b_f32
            else:
                a_b_gpu = None
            for c0 in range(0, nb, ch):
                c1 = min(nb, c0 + ch)
                g0, g1 = t0 + c0, t0 + c1
                h1_c = torch.from_numpy(np.ascontiguousarray(h1_all[g0:g1])).to(dev).to(tdtype)
                h1_p = torch.from_numpy(np.ascontiguousarray(h1_all[prev_idx[g0:g1]])).to(dev).to(tdtype)
                hp_m = torch.from_numpy(np.ascontiguousarray(has_prev[g0:g1])).to(dev).to(tdtype)[:, None]
                h1_p = h1_p * hp_m
                if a_b_gpu is not None:
                    a_c = a_b_gpu[c0:c1].to(tdtype)
                else:
                    assert a_all is not None
                    a_c = torch.from_numpy(np.ascontiguousarray(a_all[g0:g1])).to(dev).to(tdtype)
                u_att = a_c @ Wa_t
                u_bil = (h1_c @ Pq_t) * (h1_p @ Pr_t)
                h2_c = torch.cat([h1_c, u_att, u_bil], dim=-1)
                h2_out[g0:g1] = (h2_c.cpu().numpy() if force_fp64 else h2_c.to(torch.float16).cpu().numpy())
                del h1_c, h1_p, a_c, u_att, u_bil, h2_c
            if a_b_gpu is not None:
                del a_b_gpu
        return h2_out

    @torch.no_grad()
    def _block_v2_obj_grad_from_h2(
        self,
        x_flat: np.ndarray,
        tok_ids: np.ndarray,
        h2_all: np.ndarray,
        lam_v: float,
        scale_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        *,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Fast convex Block `V2` objective & gradient directly from cached `h2_all` (Polish path)."""
        V, d2 = self.vocab_size, self.d2
        n_sf, n_sl = self.n_sf, self.n_sl
        sz_vt, sz_vf, sz_vl = V * d2, n_sf * d2, n_sl * d2
        vt = x_flat[:sz_vt].reshape(V, d2).copy()
        vf = x_flat[sz_vt : sz_vt + sz_vf].reshape(n_sf, d2).copy()
        vl = x_flat[sz_vt + sz_vf : sz_vt + sz_vf + sz_vl].reshape(n_sl, d2).copy()
        b = x_flat[sz_vt + sz_vf + sz_vl :].copy()
        if scale_tuple is not None:
            s_vt, s_vf, s_vl, s_b = scale_tuple
            vt *= s_vt[:, None]
            if n_sf > 0:
                vf *= s_vf[:, None]
            if n_sl > 0:
                vl *= s_vl[:, None]
            b *= s_b

        V_eff = self._fold_v2(vt, vf, vl)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        V_t = torch.from_numpy(np.ascontiguousarray(V_eff)).to(dev, dtype=tdtype)
        b_t = torch.from_numpy(np.ascontiguousarray(b)).to(dev, dtype=tdtype)
        n_tok = len(tok_ids)
        tot_nll = torch.zeros((), device=dev, dtype=torch.float64)
        g_V_eff = torch.zeros((V, d2), device=dev, dtype=torch.float64)
        g_b = torch.zeros(V, device=dev, dtype=torch.float64)

        ch = int(self.cfg.gpu_chunk_tokens)
        for c0 in range(0, n_tok, ch):
            c1 = min(n_tok, c0 + ch)
            B = c1 - c0
            h2_c = torch.from_numpy(np.ascontiguousarray(h2_all[c0:c1])).to(dev).to(tdtype)
            y_c = torch.from_numpy(np.ascontiguousarray(tok_ids[c0:c1], dtype=np.int64)).to(dev)
            logits = h2_c @ V_t.t() + b_t[None, :]
            lse = torch.logsumexp(logits, dim=-1)
            idx = torch.arange(B, device=dev)
            tot_nll.add_((lse - logits[idx, y_c]).sum(dtype=torch.float64))
            e_c = torch.exp(logits - lse[:, None])
            e_c[idx, y_c] -= 1.0
            g_V_eff.add_((e_c.t() @ h2_c).to(torch.float64))
            g_b.add_(e_c.sum(dim=0, dtype=torch.float64))
            del h2_c, y_c, logits, lse, e_c

        inv_n = 1.0 / float(max(1, n_tok))
        nll = float(tot_nll.item()) * inv_n
        g_ve_np = g_V_eff.cpu().numpy() * inv_n
        g_b_np = g_b.cpu().numpy() * inv_n

        g_vt = g_ve_np + float(lam_v) * vt
        g_vf = np.zeros((n_sf, d2), dtype=np.float64)
        if n_sf > 0:
            m_sf = self.sf_id >= 0
            np.add.at(g_vf, self.sf_id[m_sf], g_ve_np[m_sf])
            g_vf += float(lam_v) * vf
        g_vl = np.zeros((n_sl, d2), dtype=np.float64)
        if n_sl > 0:
            m_sl = self.sl_id >= 0
            np.add.at(g_vl, self.sl_id[m_sl], g_ve_np[m_sl])
            g_vl += float(lam_v) * vl
        g_b_np += float(self.cfg.lam_b) * b

        reg = (
            0.5 * float(lam_v) * (float(np.sum(vt * vt)) + float(np.sum(vf * vf)) + float(np.sum(vl * vl)))
            + 0.5 * float(self.cfg.lam_b) * float(np.sum(b * b))
        )
        if scale_tuple is not None:
            s_vt, s_vf, s_vl, s_b = scale_tuple
            g_vt *= s_vt[:, None]
            if n_sf > 0:
                g_vf *= s_vf[:, None]
            if n_sl > 0:
                g_vl *= s_vl[:, None]
            g_b_np *= s_b
        grad = np.concatenate([g_vt.ravel(), g_vf.ravel(), g_vl.ravel(), g_b_np.ravel()]).astype(np.float64, copy=False)
        return float(nll + reg), grad

    @torch.no_grad()
    def _eval_unreg_nll_linear(
        self, tok_ids: np.ndarray, feat_all: np.ndarray, V_mat: np.ndarray, b_vec: np.ndarray
    ) -> float:
        """Exact pure UNREGULARIZED mean token NLL (`logits = feat @ V^T + b`, zero L2 penalty, KC4)."""
        n_tok = len(tok_ids)
        if n_tok == 0:
            return float("nan")
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        V_t = torch.from_numpy(np.ascontiguousarray(V_mat)).to(dev, dtype=tdtype)
        b_t = torch.from_numpy(np.ascontiguousarray(b_vec)).to(dev, dtype=tdtype)
        tot_nll = torch.zeros((), device=dev, dtype=torch.float64)
        ch = int(self.cfg.gpu_chunk_tokens)
        for c0 in range(0, n_tok, ch):
            c1 = min(n_tok, c0 + ch)
            B = c1 - c0
            fc = torch.from_numpy(np.ascontiguousarray(feat_all[c0:c1])).to(dev).to(tdtype)
            yc = torch.from_numpy(np.ascontiguousarray(tok_ids[c0:c1], dtype=np.int64)).to(dev)
            logits = fc @ V_t.t() + b_t[None, :]
            lse = torch.logsumexp(logits, dim=-1)
            idx = torch.arange(B, device=dev)
            tot_nll.add_((lse - logits[idx, yc]).sum(dtype=torch.float64))
            del fc, yc, logits, lse
        return float(tot_nll.item()) / float(n_tok)

    def _eval_dev_token_nll(self, dev_docs: Sequence[np.ndarray], *, max_docs: int = 64) -> float:
        sub = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if not sub:
            return float("nan")
        step = max(1, len(sub) // max(1, int(max_docs)))
        tot_nll = 0.0
        tot_tok = 0
        for d in sub[::step]:
            p32 = self.predict_doc_probs(d)
            pt = np.maximum(p32[np.arange(len(d)), d].astype(np.float64), 1e-30)
            tot_nll -= float(np.log(pt).sum())
            tot_tok += len(d)
        return float(tot_nll / max(1, tot_tok))

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit Layer 2 (`V2`, `W_a`, `P_q`, `P_r`) via 3 alternating full-batch convex L-BFGS-B sweeps."""
        configure_determinism(int(self.cfg.seed))
        t_start = time.perf_counter()
        if int(vocab_size) != self.vocab_size:
            raise ValueError(f"vocab_size mismatch: {vocab_size} vs layer1 {self.vocab_size}")
        self._init_layer2_params()
        self._fitted = True

        # 1. Select frozen (tau_2, gamma) on dev_all_clean strictly BEFORE Layer-2 optimization (R7)
        self.tau2, self.gamma, grid_scores = self._select_tau_gamma_on_dev(dev_docs)
        print(f"[7c_stack] Selected frozen (tau2={self.tau2}, gamma={self.gamma}) on dev_all_clean", flush=True)

        # 2. Extract frozen Layer-1 h1_f16 cache + optional a_f16 cache (RAM-gated!)
        tok_ids, doc_starts, h1_all = self._extract_layer1_h1_corpus_f16(train_docs, force_fp64=False)
        prev_idx, has_prev = self._build_prev_h1_indices(doc_starts, len(tok_ids))

        a_bytes = len(tok_ids) * (2 * self.d1) * 2
        avail = _avail_ram_bytes()
        if a_bytes < self.cfg.a_cache_avail_ram_frac * avail:
            a_all: np.ndarray | None = self._compute_corpus_l2_attn(
                tok_ids, doc_starts, h1_all, self.tau2, self.gamma, force_fp64=False
            )
            a_cached = True
        else:
            a_all = None
            a_cached = False
        print(
            f"[7c_stack] fit_toks={len(tok_ids):,} a_cache={a_cached} (a_gb={a_bytes/(1024**3):.2f}, rss={_rss_gb():.2f} GiB)",
            flush=True,
        )

        scale_v2 = self._compute_jacobi_v2(tok_ids)
        s_vt, s_vf, s_vl, s_b = scale_v2

        def _pack_v2_scaled() -> np.ndarray:
            vt_s = self.V2_tok / s_vt[:, None]
            vf_s = (self.V2_first / s_vf[:, None]) if self.n_sf > 0 else np.empty((0, self.d2), dtype=np.float64)
            vl_s = (self.V2_last / s_vl[:, None]) if self.n_sl > 0 else np.empty((0, self.d2), dtype=np.float64)
            b_s = self.b2 / s_b
            return np.concatenate([vt_s.ravel(), vf_s.ravel(), vl_s.ravel(), b_s.ravel()])

        def _unpack_v2_scaled(x_s: np.ndarray) -> None:
            V, d2 = self.vocab_size, self.d2
            sz_vt, sz_vf, sz_vl = V * d2, self.n_sf * d2, self.n_sl * d2
            self.V2_tok = x_s[:sz_vt].reshape(V, d2) * s_vt[:, None]
            if self.n_sf > 0:
                self.V2_first = x_s[sz_vt : sz_vt + sz_vf].reshape(self.n_sf, d2) * s_vf[:, None]
            if self.n_sl > 0:
                self.V2_last = x_s[sz_vt + sz_vf : sz_vt + sz_vf + sz_vl].reshape(self.n_sl, d2) * s_vl[:, None]
            self.b2 = x_s[sz_vt + sz_vf + sz_vl :] * s_b
            self._sync_v2_eff()

        sweep_logs: list[dict[str, Any]] = []
        layer1_dev_nll = self._eval_dev_token_nll(dev_docs, max_docs=self.cfg.grid_eval_docs)
        layer1_train_nll = self._eval_unreg_nll_linear(tok_ids, h1_all, self.layer1.V_eff, self.layer1.b)
        best_dev_nll = layer1_dev_nll
        best_train_nll = layer1_train_nll
        best_source = "layer1"
        best_snap = self._snapshot_state()
        best_sweep_dev_nll = float("inf")
        best_sweep_snap: dict[str, np.ndarray] | None = None

        for sw in range(int(self.cfg.n_sweeps)):
            t_sw = time.perf_counter()
            # Block V2 (convex)
            r_v = scipy.optimize.minimize(
                lambda x: self._block_v2_obj_grad(
                    x, tok_ids, doc_starts, h1_all, a_all, prev_idx, has_prev,
                    self.cfg.lam_v, scale_v2,
                ),
                _pack_v2_scaled(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.cfg.v2_maxiter), "maxcor": int(self.cfg.lbfgs_maxcor), "ftol": 1e-10, "gtol": 1e-9},
            )
            _unpack_v2_scaled(r_v.x)

            # Block W_a (convex)
            r_wa = scipy.optimize.minimize(
                lambda x: self._block_proj_obj_grad(
                    "wa", x, tok_ids, doc_starts, h1_all, a_all, prev_idx, has_prev, self.cfg.lam_wa
                ),
                self.W_a.ravel().copy(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.cfg.wa_maxiter), "maxcor": int(self.cfg.lbfgs_maxcor), "ftol": 1e-10, "gtol": 1e-9},
            )
            self.W_a = r_wa.x.reshape(2 * self.d1, self.d_attn).copy()

            # Block P_q (convex)
            r_pq = scipy.optimize.minimize(
                lambda x: self._block_proj_obj_grad(
                    "pq", x, tok_ids, doc_starts, h1_all, a_all, prev_idx, has_prev, self.cfg.lam_pq
                ),
                self.P_q.ravel().copy(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.cfg.pq_maxiter), "maxcor": int(self.cfg.lbfgs_maxcor), "ftol": 1e-10, "gtol": 1e-9},
            )
            self.P_q = r_pq.x.reshape(self.d1, self.d_bilin).copy()

            # Block P_r (convex)
            r_pr = scipy.optimize.minimize(
                lambda x: self._block_proj_obj_grad(
                    "pr", x, tok_ids, doc_starts, h1_all, a_all, prev_idx, has_prev, self.cfg.lam_pr
                ),
                self.P_r.ravel().copy(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.cfg.pr_maxiter), "maxcor": int(self.cfg.lbfgs_maxcor), "ftol": 1e-10, "gtol": 1e-9},
            )
            self.P_r = r_pr.x.reshape(self.d1, self.d_bilin).copy()

            dev_nll = self._eval_dev_token_nll(dev_docs, max_docs=self.cfg.grid_eval_docs)
            if math.isnan(best_sweep_dev_nll) or dev_nll < best_sweep_dev_nll:
                best_sweep_dev_nll = dev_nll
                best_sweep_snap = self._snapshot_state()
            accepted = bool(math.isnan(best_dev_nll) or dev_nll <= best_dev_nll)
            if accepted:
                best_dev_nll = dev_nll
                best_snap = self._snapshot_state()
                best_source = f"sweep_{sw + 1}"
            sweep_logs.append({
                "sweep": sw + 1,
                "v2_nit": int(r_v.nit), "v2_fun": float(r_v.fun),
                "wa_nit": int(r_wa.nit), "wa_fun": float(r_wa.fun),
                "pq_nit": int(r_pq.nit), "pq_fun": float(r_pq.fun),
                "pr_nit": int(r_pr.nit), "pr_fun": float(r_pr.fun),
                "dev_nll": float(dev_nll),
                "accepted": accepted,
                "secs": round(time.perf_counter() - t_sw, 2),
            })
            print(
                f"[7c_stack] sweep {sw+1}/{self.cfg.n_sweeps}: train_J={float(r_pr.fun):.5f} "
                f"dev_nll={dev_nll:.5f} accepted={accepted} ({sweep_logs[-1]['secs']}s)",
                flush=True,
            )

        # Cache h2_f16 ONCE for frozen (W_a, P_q, P_r) from best-dev sweep, then FREE h1_all & a_all!
        # Saves ~1.5h on L4 64m Polish AND gives exact unregularized train_nll (zero L2/rejected bias, KC4)!
        if best_sweep_snap is not None:
            self._restore_state(best_sweep_snap)
        else:
            self._restore_state(best_snap)
        h2_polish = self._build_cached_h2_f16(tok_ids, doc_starts, h1_all, a_all, prev_idx, has_prev, force_fp64=False)
        del h1_all, a_all, prev_idx, has_prev
        gc.collect()

        # If an accepted sweep holds best_snap, it IS best_sweep_snap -> compute its exact unreg train NLL!
        if best_source.startswith("sweep_"):
            best_train_nll = self._eval_unreg_nll_linear(tok_ids, h2_polish, self.V2_eff, self.b2)

        polish_logs: list[dict[str, Any]] = []
        best_pol_lam = float(self.cfg.lam_v)
        for lam_p in sorted([float(x) for x in self.cfg.polish_lam_v_grid], reverse=True):
            r_pol = scipy.optimize.minimize(
                lambda x, _l=lam_p: self._block_v2_obj_grad_from_h2(
                    x, tok_ids, h2_polish, float(_l), scale_v2
                ),
                _pack_v2_scaled(),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(self.cfg.polish_maxiter), "maxcor": int(self.cfg.lbfgs_maxcor), "ftol": 1e-10, "gtol": 1e-9},
            )
            _unpack_v2_scaled(r_pol.x)
            pol_unreg_train = self._eval_unreg_nll_linear(tok_ids, h2_polish, self.V2_eff, self.b2)
            dev_nll = self._eval_dev_token_nll(dev_docs, max_docs=self.cfg.grid_eval_docs)
            polish_logs.append({
                "lam_v": float(lam_p),
                "nit": int(r_pol.nit),
                "train_nll_unreg": float(pol_unreg_train),
                "train_fun_reg": float(r_pol.fun),
                "dev_nll": float(dev_nll),
            })
            if math.isnan(best_dev_nll) or dev_nll < best_dev_nll:
                best_dev_nll = dev_nll
                best_train_nll = pol_unreg_train
                best_pol_lam = float(lam_p)
                best_snap = self._snapshot_state()
                best_source = f"polish_{lam_p:g}"

        self._restore_state(best_snap)
        del h2_polish
        gc.collect()

        self.fit_diagnostics = {
            "d1": int(self.d1),
            "d_l2_attn": int(self.d_attn),
            "d_l2_bilin": int(self.d_bilin),
            "d2": int(self.d2),
            "d_k": int(self.K_mat.shape[1]),
            "w2": int(self.cfg.w2),
            "top_k": int(self.cfg.top_k),
            "selected_tau2": float(self.tau2),
            "selected_gamma": float(self.gamma),
            "grid_scores": grid_scores,
            "a_cached": a_cached,
            "selected_polish_lam_v": float(best_pol_lam),
            "best_source": best_source,
            "layer1_train_nll": float(layer1_train_nll),
            "layer1_dev_nll": float(layer1_dev_nll),
            "final_train_nll": float(best_train_nll),
            "final_dev_nll": float(best_dev_nll),
            "improved_over_layer1_dev": bool(best_dev_nll < layer1_dev_nll - 1e-9),
            "train_dev_gap": float(best_dev_nll - best_train_nll),
            "sweeps": sweep_logs,
            "polish": polish_logs,
            "norms": {
                "V2_h1": float(np.linalg.norm(self.V2_eff[:, : self.d1])),
                "V2_attn": float(np.linalg.norm(self.V2_eff[:, self.d1 : self.d1 + self.d_attn])),
                "V2_bilin": float(np.linalg.norm(self.V2_eff[:, self.d1 + self.d_attn :])),
                "W_a": float(np.linalg.norm(self.W_a)),
                "P_q": float(np.linalg.norm(self.P_q)),
                "P_r": float(np.linalg.norm(self.P_r)),
            },
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def _snapshot_state(self) -> dict[str, np.ndarray]:
        return {
            "K_mat": self.K_mat.copy(),
            "K_eigvals": self.K_eigvals.copy(),
            "W_a": self.W_a.copy(),
            "P_q": self.P_q.copy(),
            "P_r": self.P_r.copy(),
            "V2_tok": self.V2_tok.copy(),
            "V2_first": self.V2_first.copy(),
            "V2_last": self.V2_last.copy(),
            "b2": self.b2.copy(),
        }

    def _restore_state(self, snap: dict[str, np.ndarray]) -> None:
        self.K_mat = snap["K_mat"].copy()
        self.K_eigvals = snap["K_eigvals"].copy()
        self.W_a = snap["W_a"].copy()
        self.P_q = snap["P_q"].copy()
        self.P_r = snap["P_r"].copy()
        self.V2_tok = snap["V2_tok"].copy()
        self.V2_first = snap["V2_first"].copy()
        self.V2_last = snap["V2_last"].copy()
        self.b2 = snap["b2"].copy()
        self._sync_v2_eff()

    def save_weights(self, path: str | Path) -> str:
        """Atomically persist frozen Layer-2 `fp64` state (R2) -> SHA-256 hex."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "d1": int(self.d1),
            "d_l2_attn": int(self.d_attn),
            "d_l2_bilin": int(self.d_bilin),
            "d_k": int(self.K_mat.shape[1]),
            "w2": int(self.cfg.w2),
            "top_k": int(self.cfg.top_k),
            "tau2": float(self.tau2),
            "gamma": float(self.gamma),
            "fit_diagnostics": self.fit_diagnostics,
        }
        payload = self._snapshot_state()
        payload["meta_json"] = np.frombuffer(json.dumps(meta, default=str).encode("utf-8"), dtype=np.uint8)
        with open(tmp_p, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp_p, out_p)
        return hashlib.sha256(out_p.read_bytes()).hexdigest()

    def load_weights(self, path: str | Path) -> bool:
        in_p = Path(path)
        if not in_p.is_file():
            return False
        with np.load(in_p, allow_pickle=False) as zf:
            if "meta_json" not in zf:
                return False
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
            if (
                int(meta.get("vocab_size", -1)) != self.vocab_size
                or int(meta.get("d1", -1)) != self.d1
                or int(meta.get("d_l2_attn", -1)) != self.d_attn
                or int(meta.get("d_l2_bilin", -1)) != self.d_bilin
            ):
                return False
            snap = {k: np.ascontiguousarray(zf[k], dtype=np.float64) for k in zf.files if k != "meta_json"}
            self.tau2 = float(meta["tau2"])
            self.gamma = float(meta["gamma"])
            self.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
        self._restore_state(snap)
        self._fitted = True
        return True

    # ---- Exact 0.0 ULP Row-Independent Eval & Stream API (R1, R3: CPU fp64 assembly + fixed-row det_mm) ----
    @torch.no_grad()
    def _readout_probs_from_h2_f64(self, h2_f64: np.ndarray) -> np.ndarray:
        """Fixed-row `det_mm` readout over folded `V2_eff` (`0.0` ULP batch == stream!) -> `(N, V) fp32`."""
        n = h2_f64.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        dev = self._device
        cr = int(self.cfg.det_chunk_rows)
        if use_f64_inference(dev):
            if self._V2_out_t_f64 is None or self._b2_t_f64 is None:
                self._sync_v2_eff()
            assert self._V2_out_t_f64 is not None and self._b2_t_f64 is not None
            h_t = torch.from_numpy(np.ascontiguousarray(h2_f64, dtype=np.float64)).to(dev)
            logits = det_mm(h_t, self._V2_out_t_f64, chunk_rows=cr) + self._b2_t_f64[None, :]
            probs = torch.softmax(logits, dim=-1).clamp_min(1e-30).to(dtype=torch.float32).cpu().numpy()
        else:
            if self._V2_out_t_f32 is None or self._b2_t_f32 is None:
                self._sync_v2_eff()
            assert self._V2_out_t_f32 is not None and self._b2_t_f32 is not None
            h_t = torch.from_numpy(np.ascontiguousarray(h2_f64, dtype=np.float32)).to(dev)
            logits = (det_mm(h_t, self._V2_out_t_f32, chunk_rows=cr) + self._b2_t_f32[None, :]).double()
            probs = torch.softmax(logits, dim=-1).clamp_min(1e-30).to(dtype=torch.float32).cpu().numpy()
        return np.ascontiguousarray(probs, dtype=np.float32)

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("DeepConvexStackPredictor.fit() or load_weights() must be called first")
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(arr)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        h1_doc = self._extract_layer1_h1_doc_f64(arr)
        h2_doc = np.empty((T, self.d2), dtype=np.float64)
        _l2_eval_doc_h2_numba(
            arr, h1_doc, self.K_mat, self.layer1.V_eff,
            self.W_a, self.P_q, self.P_r,
            np.int32(self.cfg.w2), np.int32(self.cfg.top_k),
            float(self.tau2), float(self.gamma), np.int32(self._ring_size), self._log_lag, h2_doc,
        )
        out = np.empty((T, self.vocab_size), dtype=np.float32)
        blk = max(int(self.cfg.det_chunk_rows) * 16, 1024)
        for s0 in range(0, T, blk):
            s1 = min(T, s0 + blk)
            out[s0:s1] = self._readout_probs_from_h2_f64(h2_doc[s0:s1])
        return out

    def _compute_stream_h1_act_f64(self, idx: np.ndarray) -> np.ndarray:
        l1 = self.layer1
        assert self._l1_stream is not None
        B = len(idx)
        feats = self._l1_stream.step_features_f64(idx)
        lag_ids = np.ascontiguousarray(self._l1_hist[idx].T, dtype=np.int32)
        h1_act = np.empty((B, self.d1), dtype=np.float64)
        _dispatch_nogil_chunks(
            B,
            lambda s, e: _build_h_eval_rows_range(
                np.int32(s), np.int32(e),
                lag_ids, feats["s_f64"], feats["s_lag_f64"], feats["z_f64"], feats["a_f64"],
                l1.U_eff, l1.Q_eff, l1.C, l1.M, l1.W_z, l1.B, l1.N, l1.G_z, l1.A, h1_act,
            ),
            min_per_worker=16,
        )
        return h1_act

    def reset_batch(self, batch_size: int) -> None:
        if not self._fitted:
            raise RuntimeError("DeepConvexStackPredictor.fit() or load_weights() must be called first")
        l1 = self.layer1
        assert l1.tables is not None
        B = int(batch_size)
        dk = int(self.K_mat.shape[1])
        self._l1_stream = ACBLv2StreamState(
            l1.tables, l1.U_eff, l1.U_attn,
            w1=int(l1.cfg.w1), w2=int(l1.cfg.w2), d_k=int(l1.cfg.d_k),
            top_k=int(l1.cfg.top_k), rep_window=int(l1.cfg.rep_window),
        )
        self._l1_stream.reset_batch(B)
        self._l1_hist = np.full((B, l1.cfg.max_lag), l1.bos_id, dtype=np.int32)
        self._q_ring = np.zeros((B, self._ring_size, dk), dtype=np.float64)
        self._h1_ring = np.zeros((B, self._ring_size, self.d1), dtype=np.float64)
        self._tok_ring = np.zeros((B, self._ring_size), dtype=np.int32)
        self._h1_prev = np.zeros((B, self.d1), dtype=np.float64)
        self._ring_pos = np.zeros(B, dtype=np.int32)
        self._doc_pos = np.zeros(B, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Pure idempotent step prediction matching `predict_doc_probs` to exact `0.0` ULP."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        if B == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        h1_act = self._compute_stream_h1_act_f64(idx)
        h2_act = np.empty((B, self.d2), dtype=np.float64)
        _dispatch_nogil_chunks(
            B,
            lambda js, je: _l2_eval_stream_h2_range_numba(
                idx, np.int32(js), np.int32(je), h1_act,
                self._doc_pos, self._q_ring, self._h1_ring, self._tok_ring,
                self._h1_prev, self._ring_pos, np.int32(self._ring_mask),
                self.K_mat, self.layer1.V_eff,
                self.W_a, self.P_q, self.P_r,
                np.int32(self.cfg.w2), np.int32(self.cfg.top_k),
                float(self.tau2), float(self.gamma), self._log_lag, h2_act,
            ),
            min_per_worker=16,
        )
        return self._readout_probs_from_h2_f64(h2_act)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        assert self._l1_stream is not None
        # Compute h1_t BEFORE advancing Layer-1 stream, then push (q_hat_t, h1_t, tok_t) into ring!
        h1_act = self._compute_stream_h1_act_f64(idx)
        _l2_stream_observe_numba(
            idx, toks, h1_act, self.K_mat,
            self._doc_pos, self._q_ring, self._h1_ring, self._tok_ring,
            self._h1_prev, self._ring_pos, np.int32(self._ring_mask),
        )
        self._l1_stream.step_observe_batch(idx, toks)
        if self._l1_hist.shape[1] > 1:
            self._l1_hist[idx, 1:] = self._l1_hist[idx, :-1]
        self._l1_hist[idx, 0] = toks


__all__ = [
    "DeepConvexStackConfig",
    "DeepConvexStackPredictor",
    "compute_readout_gram_projection",
]
