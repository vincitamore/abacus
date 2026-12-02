"""Step 5: `ACBL` (Alternating Convex Bilinear-State Language Model) + Context-Gated Combiner + Convex Output Adapter.

Strictly `tier="tier1"` (zero neural networks, zero hidden activations, zero backpropagation,
zero SGD/Adam):
1. `ACBLPredictor` (`s5_a_acbl_stand`):
   - Full `V`-way unified output embedding `V_out (V, d_out)` + jointly adapted input
     embeddings `U (V+1, d_u)` + disjoint 3-way bilinear token gate `Q (V+1, d_bilin)` +
     linear operator block `Ops = (C, M, W_z, B, N, G_z, A)`.
   - Trained by exact 4-block alternating strictly convex full-batch `L-BFGS-B`:
     `(V_out, b)` -> `Ops` -> `Q` -> `U`, with exact closed-form linear adjoints through
     all 6 linear state channels (4 doc EMAs, 1 sentence-reset EMA, 1 `count_t`-normalized
     sentence-subject pool) and deterministic CSR scatter.
   - Nonzero symmetry-breaking initialization before Sweep 0 eliminates zero-saddle deadlocks.
   - Doc-batch streaming (`<= 65,536` toks) + in-place chunked GPU softmax (`<= 8,192` toks)
     keeps peak host RAM `<= 18 GiB` and GPU VRAM `<= 4 GiB` on `wt103_v2_64m`.
2. `ContextGatedCombinerPredictor` (`s5_b_acbl_gated`):
   - Low-dimensional 60-parameter smooth `L-BFGS-B` meta-combiner (`5 x 12` linear gates over
     strictly causal CPU `fp64` confidence features) blending PoE + Linear Mixture + Soft
     Induction over `(p_s2b, p_acbl, p_ind)` with exact `t=0,1` renormalization and disjoint
     `dev_m5_val` no-op guard (`<= 160K` `dev_m5_fit` cache immediately freed).
3. `ResidualOutputPolishPredictor` (`s5_c_acbl_res_polish`):
   - Strictly convex `d_out^2 + V` (`118,784`-param) residual output-space adapter
     `log(p_comb) + (h_t @ M_res.T) @ V_acbl.T + db`, solved by warm-started `L-BFGS-B` on
     `<= 256K` `dev_m5_fit` tokens with disjoint `dev_m5_val` `(lam, eta)` selection and
     `eta = 0.0` no-op guard.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numba
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .acbl_features import (
    ATTN_HEAD_PARAMS,
    BILIN_STATE_IDX,
    EMA_RHOS,
    N_STATE_CHANNELS,
    Z_DIM,
    ACBLStreamState,
    FlatCorpus,
    VocabSyntaxTables,
    accumulate_state_adjoints_f64,
    build_flat_corpus,
    build_vocab_syntax_tables,
    compute_corpus_attn_cache_f16,
    compute_doc_batch_states_f32,
    compute_doc_batch_states_f64,
    extract_doc_eval_features_f64,
    scatter_batch_grad_csr_f64,
)
from .dasan import _canonical_sign_np, configure_determinism, det_mm, use_f64_inference
from .oof_logitboost import _rss_gb, _run_parallel_chunks
from .residual_maxent import split_dev_docs
from .sparse_skip import CompositionalSparsePredictor


# ---------------------------------------------------------------------------
# Configuration ( Verbatim)
# ---------------------------------------------------------------------------

@dataclass
class ACBLConfig:
    # Model dimensions (D = d_add + d_bilin + d_attn = 320 full / 44 smoke)
    d_u: int = 192
    d_add: int = 192
    d_bilin: int = 80
    d_attn: int = 48
    n_lags: int = 8
    n_bilin_lags: int = 5
    attn_window: int = 128
    rep_window: int = 128

    # 4-Block Alternating Convex Optimization Schedule ( aligned Ops, Q, U, V)
    n_sweeps: int = 4
    half_corpus_sweeps: int = 2
    sweep0_v_maxiter: int = 20
    half_maxiters: tuple[int, int, int, int] = (14, 12, 14, 18)   # (Ops, Q, U, V)
    full_maxiters: tuple[int, int, int, int] = (12, 10, 12, 16)   # (Ops, Q, U, V)
    final_v_polish_maxiter: int = 16
    lbfgs_maxcor: int = 10
    lbfgs_gtol: float = 1e-9
    lbfgs_ftol: float = 1e-10
    use_jacobi_precond: bool = True

    # Calibrated O(1)-RMS Regularization ( + 0-CU V=16384 Lambda_sum=10..30 gate)
    lam_v: float = 1e-6
    lam_u: float = 5e-8
    lam_q: float = 5e-8
    lam_ops: float = 1e-6
    lam_b: float = 1e-8
    lam_emb: Optional[float] = None  # backward-compatible alias: overrides lam_v/lam_u/lam_q if set
    polish_lam_v_grid: tuple[float, ...] = (3e-7, 1e-6, 3e-6, 1e-5)

    # Streaming & Determinism Budgets
    doc_batch_tokens: int = 65_536
    gpu_chunk_tokens: int = 8_192
    det_chunk_rows: int = 64

    # Stage 5b (Context-Gated Combiner) & Stage 5c (Convex Output Adapter)
    s5b_max_dev_tokens: int = 160_000
    s5c_max_dev_tokens: int = 256_000
    s5b_max_iter: int = 45
    s5c_max_iter: int = 25
    s5c_lambdas: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
    s5c_eta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    dev_eval_max_tokens: int = 131_072
    dev_fit_frac: float = 0.8

    seed: int = 20261125
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.lam_emb is not None:
            v_emb = float(self.lam_emb)
            self.lam_v = v_emb
            self.lam_u = v_emb
            self.lam_q = v_emb

    @property
    def d_out(self) -> int:
        return int(self.d_add) + int(self.d_bilin) + int(self.d_attn)

    @property
    def max_lag(self) -> int:
        return max(int(self.n_lags), 1 + int(self.n_bilin_lags))

    @classmethod
    def smoke(cls, device: str = "cpu") -> "ACBLConfig":
        return cls(
            d_u=24,
            d_add=24,
            d_bilin=12,
            d_attn=8,
            n_lags=4,
            n_bilin_lags=3,
            attn_window=16,
            rep_window=16,
            n_sweeps=2,
            half_corpus_sweeps=1,
            sweep0_v_maxiter=6,
            half_maxiters=(5, 5, 5, 6),
            full_maxiters=(5, 5, 5, 6),
            final_v_polish_maxiter=6,
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-9,
            lbfgs_ftol=1e-10,
            use_jacobi_precond=True,
            lam_v=1e-5,
            lam_u=5e-6,
            lam_q=5e-6,
            lam_ops=1e-4,
            lam_b=1e-6,
            polish_lam_v_grid=(1e-5, 1e-4),
            doc_batch_tokens=4_096,
            gpu_chunk_tokens=1_024,
            det_chunk_rows=16,
            s5b_max_dev_tokens=8_192,
            s5c_max_dev_tokens=8_192,
            s5b_max_iter=20,
            s5c_max_iter=10,
            s5c_lambdas=(1e-2, 1e-3),
            s5c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=8_192,
            dev_fit_frac=0.8,
            seed=20261125,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "ACBLConfig":
        return cls(
            d_u=192,
            d_add=192,
            d_bilin=80,
            d_attn=48,
            n_lags=8,
            n_bilin_lags=5,
            attn_window=128,
            rep_window=128,
            n_sweeps=4,
            half_corpus_sweeps=2,
            sweep0_v_maxiter=20,
            half_maxiters=(14, 12, 14, 18),
            full_maxiters=(12, 10, 12, 16),
            final_v_polish_maxiter=16,
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-9,
            lbfgs_ftol=1e-10,
            use_jacobi_precond=True,
            lam_v=1e-6,
            lam_u=5e-8,
            lam_q=5e-8,
            lam_ops=1e-6,
            lam_b=1e-8,
            polish_lam_v_grid=(3e-7, 1e-6, 3e-6, 1e-5),
            doc_batch_tokens=65_536,
            gpu_chunk_tokens=8_192,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            s5b_max_dev_tokens=160_000,
            s5c_max_dev_tokens=256_000,
            s5b_max_iter=45,
            s5c_max_iter=25,
            s5c_lambdas=(1e-2, 1e-3, 1e-4),
            s5c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=131_072,
            dev_fit_frac=0.8,
            seed=20261125,
            device=device,
        )


# ---------------------------------------------------------------------------
# Fast Deterministic Numba Helpers (Lags, Batches, Eval Features, Combiner)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _build_batch_lag_ids_numba(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    max_lag: int,
    bos_id: int,
) -> np.ndarray:
    """Build `(max_lag, B_tok) int32` causal lag token IDs with `<BOS>` at doc starts."""
    b_tok = tok_ids_b.shape[0]
    n_docs = doc_starts_b.shape[0] - 1
    out = np.empty((max_lag, b_tok), dtype=np.int32)
    for d in range(n_docs):
        s = int(doc_starts_b[d])
        e = int(doc_starts_b[d + 1])
        for t in range(s, e):
            rel = t - s
            for k in range(1, max_lag + 1):
                if rel >= k:
                    out[k - 1, t] = tok_ids_b[t - k]
                else:
                    out[k - 1, t] = bos_id
    return out


@numba.njit(nogil=True, cache=False)
def _accumulate_lag_grad_numba(
    g_lag: np.ndarray,          # (B_tok, d_u) fp64
    doc_starts_b: np.ndarray,   # (D_b + 1,) int64
    lag_k: int,
    out_g_tok: np.ndarray,      # (B_tok, d_u) fp64
    out_grad_bos: np.ndarray,   # (d_u,) fp64
) -> None:
    """Route lag-k upstream gradient cleanly to interior positions `t-k` or `<BOS>` row."""
    d_u = g_lag.shape[1]
    n_docs = doc_starts_b.shape[0] - 1
    for d in range(n_docs):
        s = int(doc_starts_b[d])
        e = int(doc_starts_b[d + 1])
        for t in range(s, e):
            if t - lag_k >= s:
                dst = t - lag_k
                for j in range(d_u):
                    out_g_tok[dst, j] += g_lag[t, j]
            else:
                for j in range(d_u):
                    out_grad_bos[j] += g_lag[t, j]


@numba.njit(nogil=True, cache=False)
def _build_h_eval_rows_range(
    lo: int,
    hi: int,
    lag_ids: np.ndarray,        # (max_lag, T) int32
    s_f64: np.ndarray,          # (T, 6, d_u) fp64
    s_lag_f64: np.ndarray,      # (T, 3, d_u) fp64
    z_f64: np.ndarray,          # (T, 48) fp64
    a_f64: np.ndarray,          # (T, 2, d_u) fp64
    u_f64: np.ndarray,          # (V+1, d_u) fp64
    q_f64: np.ndarray,          # (V+1, d_bilin) fp64
    c_f64: np.ndarray,          # (n_lags, d_u, d_add) fp64
    m_f64: np.ndarray,          # (6, d_u, d_add) fp64
    wz_f64: np.ndarray,         # (48, d_add) fp64
    b_f64: np.ndarray,          # (n_bilin_lags, d_u, d_bilin) fp64
    n_f64: np.ndarray,          # (3, d_u, d_bilin) fp64
    gz_f64: np.ndarray,         # (48, d_bilin) fp64
    a_op_f64: np.ndarray,       # (2, d_u, d_attn) fp64
    out_h_f64: np.ndarray,      # (T, d_out) fp64
) -> None:
    """Strictly row-independent CPU `fp64` hidden state assembly (`0.0` ULP doc == stream!)."""
    n_lags = c_f64.shape[0]
    d_u = u_f64.shape[1]
    d_add = c_f64.shape[2]
    n_blags = b_f64.shape[0]
    d_bilin = b_f64.shape[2]
    d_attn = a_op_f64.shape[2]
    z_dim = wz_f64.shape[0]

    for t in range(lo, hi):
        # 1. h_add (0 .. d_add)
        for j in range(d_add):
            acc = 0.0
            for k in range(n_lags):
                tok = lag_ids[k, t]
                for i in range(d_u):
                    acc += u_f64[tok, i] * c_f64[k, i, j]
            for m in range(6):
                for i in range(d_u):
                    acc += s_f64[t, m, i] * m_f64[m, i, j]
            for i in range(z_dim):
                acc += z_f64[t, i] * wz_f64[i, j]
            out_h_f64[t, j] = acc

        # 2. h_bilin (d_add .. d_add + d_bilin)
        q_tok = lag_ids[0, t]
        off_b = d_add
        for j in range(d_bilin):
            acc = 0.0
            for k in range(n_blags):
                tok = lag_ids[k + 1, t]
                for i in range(d_u):
                    acc += u_f64[tok, i] * b_f64[k, i, j]
            for m in range(3):
                for i in range(d_u):
                    acc += s_lag_f64[t, m, i] * n_f64[m, i, j]
            for i in range(z_dim):
                acc += z_f64[t, i] * gz_f64[i, j]
            out_h_f64[t, off_b + j] = q_f64[q_tok, j] * acc

        # 3. h_attn (d_add + d_bilin .. d_out)
        off_a = d_add + d_bilin
        for j in range(d_attn):
            acc = 0.0
            for h in range(2):
                for i in range(d_u):
                    acc += a_f64[t, h, i] * a_op_f64[h, i, j]
            out_h_f64[t, off_a + j] = acc


@numba.njit(nogil=True, cache=False)
def _compute_s5b_gate_features_range(
    lo: int,
    hi: int,
    p_s2b: np.ndarray,          # (N, V) fp32
    p_acbl: np.ndarray,         # (N, V) fp32
    kn_order: np.ndarray,       # (N,) int8
    cache_len: np.ndarray,      # (N,) int16
    ind_probs: np.ndarray,      # (N, W) fp64
    ind_lens: np.ndarray,       # (N,) int32
    out_g: np.ndarray,          # (N, 12) fp64
) -> None:
    """Build exact 12 CPU `fp64` confidence gate features (`0.0` ULP doc == stream!)."""
    v = p_s2b.shape[1]
    for i in range(lo, hi):
        h_s2b = 0.0
        mx_s2b = 0.0
        h_acbl = 0.0
        mx_acbl = 0.0
        for w in range(v):
            ps = float(p_s2b[i, w])
            if ps > 1e-30:
                h_s2b -= ps * math.log(ps)
            if ps > mx_s2b:
                mx_s2b = ps
            pa = float(p_acbl[i, w])
            if pa > 1e-30:
                h_acbl -= pa * math.log(pa)
            if pa > mx_acbl:
                mx_acbl = pa
        ko = int(kn_order[i])
        out_g[i, 0] = 1.0
        out_g[i, 1] = 1.0 if ko <= 1 else 0.0
        out_g[i, 2] = 1.0 if ko == 2 else 0.0
        out_g[i, 3] = 1.0 if ko == 3 else 0.0
        out_g[i, 4] = 1.0 if ko >= 4 else 0.0
        out_g[i, 5] = h_s2b * 0.1
        out_g[i, 6] = mx_s2b
        out_g[i, 7] = h_acbl * 0.1
        out_g[i, 8] = mx_acbl
        out_g[i, 9] = (h_s2b - h_acbl) * 0.1
        cl = int(cache_len[i])
        out_g[i, 10] = math.log1p(float(cl if cl > 0 else 0)) / 7.0
        il = int(ind_lens[i])
        top1 = 0.0
        for j in range(il):
            pj = ind_probs[i, j]
            if pj > top1:
                top1 = pj
        out_g[i, 11] = top1


@numba.njit(nogil=True, cache=False)
def _apply_s5b_combiner_range(
    lo: int,
    hi: int,
    p_s2b: np.ndarray,          # (N, V) fp32
    p_acbl: np.ndarray,         # (N, V) fp32
    ind_toks: np.ndarray,       # (N, W) int32
    ind_probs: np.ndarray,      # (N, W) fp64
    ind_lens: np.ndarray,       # (N,) int32
    g_feats: np.ndarray,        # (N, 12) fp64
    w_gate: np.ndarray,         # (5, 12) fp64
    out_p32: np.ndarray,        # (N, V) fp32
) -> None:
    """Row-independent CPU `fp64` Context-Gated PoE + Linear Mixture + Soft-Induction (`0.0` ULP!)."""
    v = p_s2b.shape[1]
    buf = np.empty(v, dtype=np.float64)
    for i in range(lo, hi):
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        for j in range(12):
            gv = g_feats[i, j]
            a0 += w_gate[0, j] * gv
            a1 += w_gate[1, j] * gv
            a2 += w_gate[2, j] * gv
            a3 += w_gate[3, j] * gv
            a4 += w_gate[4, j] * gv

        # Stable softplus for PoE weights
        beta_s = a0 + math.log1p(math.exp(-a0)) if a0 > 0.0 else math.log1p(math.exp(a0))
        beta_a = a1 + math.log1p(math.exp(-a1)) if a1 > 0.0 else math.log1p(math.exp(a1))
        m_mix = 1.0 / (1.0 + math.exp(-a2)) if a2 >= 0.0 else math.exp(a2) / (1.0 + math.exp(a2))
        pi_a = 1.0 / (1.0 + math.exp(-a3)) if a3 >= 0.0 else math.exp(a3) / (1.0 + math.exp(a3))
        il = int(ind_lens[i])
        if il > 0:
            gamma_i = 1.0 / (1.0 + math.exp(-a4)) if a4 >= 0.0 else math.exp(a4) / (1.0 + math.exp(a4))
        else:
            gamma_i = 0.0

        mx = -1e300
        for w in range(v):
            ps = float(p_s2b[i, w])
            pa = float(p_acbl[i, w])
            ls = math.log(ps if ps > 1e-30 else 1e-30)
            la = math.log(pa if pa > 1e-30 else 1e-30)
            lg = beta_s * ls + beta_a * la
            buf[w] = lg
            if lg > mx:
                mx = lg
        se = 0.0
        for w in range(v):
            e = math.exp(buf[w] - mx)
            buf[w] = e
            se += e
        inv_se = 1.0 / se

        one_m_mix = 1.0 - m_mix
        one_m_pi = 1.0 - pi_a
        one_m_gam = 1.0 - gamma_i
        for w in range(v):
            p_poe = buf[w] * inv_se
            ps = float(p_s2b[i, w])
            pa = float(p_acbl[i, w])
            p_lin = one_m_pi * ps + pi_a * pa
            buf[w] = one_m_gam * (one_m_mix * p_poe + m_mix * p_lin)

        if il > 0 and gamma_i > 0.0:
            for j in range(il):
                tok = int(ind_toks[i, j])
                if 0 <= tok < v:
                    buf[tok] += gamma_i * ind_probs[i, j]

        tot = 0.0
        for w in range(v):
            pv = buf[w] if buf[w] > 1e-30 else 1e-30
            buf[w] = pv
            tot += pv
        inv_tot = 1.0 / tot
        for w in range(v):
            out_p32[i, w] = np.float32(buf[w] * inv_tot)


@numba.njit(nogil=True, cache=False)
def _combine_log_p_plus_delta_range(
    lo: int,
    hi: int,
    p_comb: np.ndarray,         # (N, V) fp32
    delta: np.ndarray,          # (N, V) fp64 or fp32
    out_p32: np.ndarray,        # (N, V) fp32
) -> None:
    """Exact CPU `fp64` softmax(log(p_comb) + delta) -> `fp32` (`0.0` ULP doc == stream!)."""
    v = p_comb.shape[1]
    buf = np.empty(v, dtype=np.float64)
    for i in range(lo, hi):
        mx = -1e300
        for w in range(v):
            pc = float(p_comb[i, w])
            lg = math.log(pc if pc > 1e-30 else 1e-30) + float(delta[i, w])
            buf[w] = lg
            if lg > mx:
                mx = lg
        se = 0.0
        for w in range(v):
            e = math.exp(buf[w] - mx)
            buf[w] = e
            se += e
        inv_se = 1.0 / se
        for w in range(v):
            out_p32[i, w] = np.float32(buf[w] * inv_se)


def _det_slice(rows: int, cols: int) -> np.ndarray:
    """Deterministic orthonormal-like fixed projection slice `(rows, cols)` in `fp64`."""
    mat = np.zeros((rows, cols), dtype=np.float64)
    if rows == 0 or cols == 0:
        return mat
    scale = 1.0 / math.sqrt(float(max(rows, cols)))
    for i in range(rows):
        for j in range(cols):
            mat[i, j] = scale * math.cos(math.pi * (i + 0.5) * (j + 1.0) / float(max(rows, cols) + 1))
    return mat


def _eye_rect(rows: int, cols: int) -> np.ndarray:
    mat = np.zeros((rows, cols), dtype=np.float64)
    k = min(rows, cols)
    for i in range(k):
        mat[i, i] = 1.0
    return mat


def _build_doc_batches(doc_starts: np.ndarray, max_tokens: int) -> list[tuple[int, int, np.ndarray]]:
    """Group whole documents into contiguous doc-batches of `<= max_tokens` tokens (never splits a doc)."""
    n_docs = len(doc_starts) - 1
    batches: list[tuple[int, int, np.ndarray]] = []
    if n_docs <= 0:
        return batches
    d0 = 0
    while d0 < n_docs:
        t0 = int(doc_starts[d0])
        d1 = d0 + 1
        while d1 < n_docs and (int(doc_starts[d1 + 1]) - t0) <= max_tokens:
            d1 += 1
        t1 = int(doc_starts[d1])
        if t1 > t0:
            ds_b = np.ascontiguousarray(doc_starts[d0 : d1 + 1] - t0, dtype=np.int64)
            batches.append((t0, t1, ds_b))
        d0 = d1
    return batches


def _extract_lagged_bilin_states(s_b: np.ndarray, doc_starts_b: np.ndarray) -> np.ndarray:
    """Extract `s_lag_b (B_tok, 3, d_u)` = `s_b[t - 1, BILIN_STATE_IDX]` (0 at doc start)."""
    b_tok, _, d_u = s_b.shape
    s_lag = np.zeros((b_tok, 3, d_u), dtype=s_b.dtype)
    if b_tok > 1:
        s_lag[1:, 0] = s_b[:-1, BILIN_STATE_IDX[0]]
        s_lag[1:, 1] = s_b[:-1, BILIN_STATE_IDX[1]]
        s_lag[1:, 2] = s_b[:-1, BILIN_STATE_IDX[2]]
        for d_i in range(len(doc_starts_b) - 1):
            ds = int(doc_starts_b[d_i])
            if 0 <= ds < b_tok:
                s_lag[ds] = 0.0
    return s_lag


# ---------------------------------------------------------------------------
# ACBLPredictor (`s5_a_acbl_stand`, Strictly Tier 1, 4-Block Alternating Convex)
# ---------------------------------------------------------------------------

class ACBLPredictor:
    """Alternating Convex Bilinear-State Language Model (`s5_a_acbl_stand`, `tier="tier1"`)."""

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: Optional[ACBLConfig] = None,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
        name: str = "s5_a_acbl_stand",
    ) -> None:
        self.cfg = cfg if cfg is not None else ACBLConfig()
        self.name = name
        self._vocab_bytes_init: Optional[list[bytes]] = (
            [bytes(x) for x in vocab_bytes] if vocab_bytes is not None else None
        )
        dev = torch.device(self.cfg.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        self._device: torch.device = dev
        self.device: str = str(dev)
        self.vocab_size: int = 0
        self.bos_id: int = 0
        self.tables: Optional[VocabSyntaxTables] = None

        # Learned parameter blocks (canonical CPU fp64 master copies + device views for readout)
        self.V_out: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V, d_out)
        self.b: np.ndarray = np.empty(0, dtype=np.float64)              # (V,)
        self.U: np.ndarray = np.empty((0, 0), dtype=np.float64)         # (V+1, d_u)
        self.U_attn: np.ndarray = np.empty((0, 0), dtype=np.float64)    # (V+1, d_u)
        self.Q: np.ndarray = np.empty((0, 0), dtype=np.float64)         # (V+1, d_bilin)
        self.C: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (n_lags, d_u, d_add)
        self.M: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (6, d_u, d_add)
        self.W_z: np.ndarray = np.empty((0, 0), dtype=np.float64)       # (Z_DIM, d_add)
        self.B: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (n_bilin_lags, d_u, d_bilin)
        self.N: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (3, d_u, d_bilin)
        self.G_z: np.ndarray = np.empty((0, 0), dtype=np.float64)       # (Z_DIM, d_bilin)
        self.A: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (2, d_u, d_attn)

        # Device cached readout views
        self._V_out_t_f32: Optional[torch.Tensor] = None
        self._V_out_t_f64: Optional[torch.Tensor] = None
        self._b_t_f32: Optional[torch.Tensor] = None
        self._b_t_f64: Optional[torch.Tensor] = None

        # Temporary fit caches (freed via release_fit_caches)
        self._fit_corpus_full: Optional[FlatCorpus] = None
        self._fit_attn_full: Optional[np.ndarray] = None
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

        # Streaming state
        self._stream_state: Optional[ACBLStreamState] = None
        self._stream_hist: Optional[np.ndarray] = None
        self._stream_pos: Optional[np.ndarray] = None

    def release_fit_caches(self) -> None:
        """Free all temporary `fit_docs` corpus & attention caches (leaves only ~42 MB model weights!)."""
        self._fit_corpus_full = None
        self._fit_attn_full = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    def _sync_readout_tensors(self) -> None:
        vt = np.ascontiguousarray(self.V_out.T, dtype=np.float64)
        self._V_out_t_f64 = torch.from_numpy(vt).to(self._device, dtype=torch.float64).contiguous()
        self._V_out_t_f32 = self._V_out_t_f64.to(dtype=torch.float32).contiguous()
        self._b_t_f64 = torch.from_numpy(np.ascontiguousarray(self.b, dtype=np.float64)).to(
            self._device, dtype=torch.float64
        ).contiguous()
        self._b_t_f32 = self._b_t_f64.to(dtype=torch.float32).contiguous()

    def _pack_ops(self) -> np.ndarray:
        return np.concatenate(
            [
                self.C.ravel(),
                self.M.ravel(),
                self.W_z.ravel(),
                self.B.ravel(),
                self.N.ravel(),
                self.G_z.ravel(),
                self.A.ravel(),
            ]
        ).astype(np.float64, copy=True)

    def _unpack_ops(self, x_flat: np.ndarray) -> tuple[np.ndarray, ...]:
        cfg = self.cfg
        d_u, d_add, d_bilin, d_attn = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn
        o = 0
        sz = cfg.n_lags * d_u * d_add
        c = x_flat[o : o + sz].reshape(cfg.n_lags, d_u, d_add)
        o += sz
        sz = N_STATE_CHANNELS * d_u * d_add
        m = x_flat[o : o + sz].reshape(N_STATE_CHANNELS, d_u, d_add)
        o += sz
        sz = Z_DIM * d_add
        wz = x_flat[o : o + sz].reshape(Z_DIM, d_add)
        o += sz
        sz = cfg.n_bilin_lags * d_u * d_bilin
        b_op = x_flat[o : o + sz].reshape(cfg.n_bilin_lags, d_u, d_bilin)
        o += sz
        sz = 3 * d_u * d_bilin
        n_op = x_flat[o : o + sz].reshape(3, d_u, d_bilin)
        o += sz
        sz = Z_DIM * d_bilin
        gz = x_flat[o : o + sz].reshape(Z_DIM, d_bilin)
        o += sz
        sz = 2 * d_u * d_attn
        a_op = x_flat[o : o + sz].reshape(2, d_u, d_attn)
        return c, m, wz, b_op, n_op, gz, a_op

    def _set_ops_from_flat(self, x_flat: np.ndarray) -> None:
        c, m, wz, b_op, n_op, gz, a_op = self._unpack_ops(x_flat)
        self.C = np.ascontiguousarray(c, dtype=np.float64).copy()
        self.M = np.ascontiguousarray(m, dtype=np.float64).copy()
        self.W_z = np.ascontiguousarray(wz, dtype=np.float64).copy()
        self.B = np.ascontiguousarray(b_op, dtype=np.float64).copy()
        self.N = np.ascontiguousarray(n_op, dtype=np.float64).copy()
        self.G_z = np.ascontiguousarray(gz, dtype=np.float64).copy()
        self.A = np.ascontiguousarray(a_op, dtype=np.float64).copy()

    def _snapshot_state(self) -> dict[str, np.ndarray]:
        return {
            "V_out": self.V_out.copy(),
            "b": self.b.copy(),
            "U": self.U.copy(),
            "U_attn": self.U_attn.copy(),
            "Q": self.Q.copy(),
            "Ops": self._pack_ops(),
        }

    def _restore_state(self, snap: dict[str, np.ndarray]) -> None:
        self.V_out = snap["V_out"].copy()
        self.b = snap["b"].copy()
        self.U = snap["U"].copy()
        self.U_attn = snap["U_attn"].copy()
        self.Q = snap["Q"].copy()
        self._set_ops_from_flat(snap["Ops"])
        self._sync_readout_tensors()

    def _init_params(self, fit_docs: Sequence[np.ndarray], vocab_size: int) -> None:
        """Nonzero symmetry-breaking initialization strictly from `fit_docs`."""
        cfg = self.cfg
        v = int(vocab_size)
        self.vocab_size = v
        self.bos_id = v
        d_u, d_add, d_bilin, d_attn = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn

        # 1. Unigram log-prior `b` + directional lags 1..4 SPPMI-SVD for `U`
        uni = np.zeros(v, dtype=np.float64)
        rows_l: list[np.ndarray] = []
        cols_l: list[np.ndarray] = []
        vals_l: list[np.ndarray] = []
        lag_weights = (1.0, 0.5, 0.33, 0.25)
        for d in fit_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            uni += np.bincount(arr, minlength=v)
            for lag_i, lw in enumerate(lag_weights, start=1):
                if len(arr) > lag_i:
                    rows_l.append(arr[:-lag_i])
                    cols_l.append(arr[lag_i:])
                    vals_l.append(np.full(len(arr) - lag_i, lw, dtype=np.float32))

        tot_tok = float(uni.sum())
        self.b = np.log((uni + 1.0) / (tot_tok + float(v))).astype(np.float64)

        if rows_l:
            c_mat = sp.csr_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(v, v),
                dtype=np.float64,
            )
            c_mat.sum_duplicates()
        else:
            c_mat = sp.csr_matrix((v, v), dtype=np.float64)

        row_s = np.asarray(c_mat.sum(axis=1)).ravel()
        col_s = np.asarray(c_mat.sum(axis=0)).ravel()
        tot_c = max(float(row_s.sum()), 1.0)
        coo = c_mat.tocoo()
        denom = np.maximum(row_s[coo.row] * col_s[coo.col], 1e-12)
        sppmi = np.log(np.maximum((coo.data * tot_c) / denom, 1e-12)) - math.log(2.0)
        pm = sppmi > 0.0
        m_mat = sp.csr_matrix(
            (sppmi[pm].astype(np.float32), (coo.row[pm], coo.col[pm])),
            shape=(v, v),
            dtype=np.float32,
        )

        r_eff = min(d_u, v)
        u_vocab = np.zeros((v, d_u), dtype=np.float64)
        if r_eff > 0 and m_mat.nnz > 0:
            k_ov = min(r_eff + 16, v)
            rng = np.random.default_rng(cfg.seed + 31)
            omega = rng.standard_normal((v, k_ov)).astype(np.float32)
            m_t = m_mat.T.tocsr()
            q_mat, _ = np.linalg.qr(np.ascontiguousarray(m_mat @ omega, dtype=np.float32), mode="reduced")
            for _ in range(2):
                qz, _ = np.linalg.qr(np.ascontiguousarray(m_t @ q_mat, dtype=np.float32), mode="reduced")
                q_mat, _ = np.linalg.qr(np.ascontiguousarray(m_mat @ qz, dtype=np.float32), mode="reduced")
            b_svd = np.ascontiguousarray((m_t @ q_mat).T, dtype=np.float32)
            ub, s_val, vh = np.linalg.svd(b_svd, full_matrices=False)
            u_raw = (q_mat @ ub[:, :r_eff]).astype(np.float64)
            v_raw = vh[:r_eff, :].T.astype(np.float64)
            s_raw = np.maximum(s_val[:r_eff].astype(np.float64), 0.0)
            v_fix = _canonical_sign_np(v_raw.astype(np.float32)).astype(np.float64)
            for j in range(r_eff):
                if float(np.dot(v_raw[:, j], v_fix[:, j])) < 0.0:
                    u_raw[:, j] = -u_raw[:, j]
            sq_s = np.sqrt(s_raw)
            comb = 0.5 * (u_raw + v_fix) * sq_s[None, :]
            nrm = np.sqrt(np.sum(comb * comb, axis=1, keepdims=True))
            # Unit-coordinate-RMS: ||U_w||_2 = sqrt(d_u) -> E[U_{w,j}^2] = 1.0
            scale_u = math.sqrt(float(d_u))
            u_vocab[:, :r_eff] = np.where(nrm > 1e-12, (comb / np.maximum(nrm, 1e-12)) * scale_u, 0.0)

        self.U = np.zeros((v + 1, d_u), dtype=np.float64)
        self.U[:v] = u_vocab
        # Deterministic nonzero <BOS> embedding scaled to matched coordinate RMS (`0.5 * sqrt(d_u)`)
        bos_vec = np.array([math.cos(0.37 * (j + 1)) for j in range(d_u)], dtype=np.float64)
        bos_vec *= math.sqrt(float(d_u)) / max(float(np.linalg.norm(bos_vec)), 1e-12)
        self.U[v] = 0.5 * bos_vec
        self.U_attn = self.U.copy()

        # 2. Disjoint 3-way bilinear gate Q at RMS 1.0 (NOT 0.1*U!) & nonzero operators
        self.Q = np.ascontiguousarray(self.U[:, :d_bilin], dtype=np.float64).copy()
        self.C = np.zeros((cfg.n_lags, d_u, d_add), dtype=np.float64)
        self.C[0] = 0.5 * _eye_rect(d_u, d_add)
        if cfg.n_lags >= 2:
            self.C[1] = 0.2 * _eye_rect(d_u, d_add)
        self.M = np.zeros((N_STATE_CHANNELS, d_u, d_add), dtype=np.float64)
        for m_i in range(N_STATE_CHANNELS):
            self.M[m_i] = 0.05 * _eye_rect(d_u, d_add)
        self.W_z = 0.05 * _det_slice(Z_DIM, d_add)

        self.B = np.zeros((cfg.n_bilin_lags, d_u, d_bilin), dtype=np.float64)
        self.B[0] = 0.3 * _eye_rect(d_u, d_bilin)
        self.N = np.zeros((3, d_u, d_bilin), dtype=np.float64)
        for j in range(3):
            self.N[j] = 0.05 * _eye_rect(d_u, d_bilin)
        self.G_z = 0.05 * _det_slice(Z_DIM, d_bilin)

        self.A = np.zeros((2, d_u, d_attn), dtype=np.float64)
        for i in range(min(d_u, d_attn)):
            self.A[0, i, i] = 0.3
        for i in range(d_attn):
            self.A[1, (d_attn + i) % d_u, i] = 0.3

        self.V_out = np.zeros((v, cfg.d_out), dtype=np.float64)
        self._sync_readout_tensors()

    def _compute_batch_h_and_r_torch(
        self,
        lag_ids_b: np.ndarray,
        s_b: np.ndarray,
        s_lag_b: np.ndarray,
        z_b: np.ndarray,
        a_b: np.ndarray,
        u_t: torch.Tensor,
        q_t: torch.Tensor,
        c_t: torch.Tensor,
        m_t: torch.Tensor,
        wz_t: torch.Tensor,
        b_t: torch.Tensor,
        n_t: torch.Tensor,
        gz_t: torch.Tensor,
        a_op_t: torch.Tensor,
        s0: int,
        s1: int,
        tdtype: torch.dtype,
        *,
        return_inputs: bool = False,
        return_lag_c: bool = False,
    ) -> tuple[Any, ...]:
        """Compute `(H_c, r_bilin_c, q_lag0_c[, lag_c[, s_c, sl_c, z_c, a_c]])` for GPU sub-chunk `[s0:s1]`."""
        dev = self._device
        cfg = self.cfg
        lag_c = torch.from_numpy(np.ascontiguousarray(lag_ids_b[:, s0:s1])).to(dev, dtype=torch.long)
        s_c = torch.from_numpy(np.ascontiguousarray(s_b[s0:s1])).to(dev, dtype=tdtype)
        sl_c = torch.from_numpy(np.ascontiguousarray(s_lag_b[s0:s1])).to(dev, dtype=tdtype)
        z_c = torch.from_numpy(np.ascontiguousarray(z_b[s0:s1])).to(dev, dtype=tdtype)
        a_c = torch.from_numpy(np.ascontiguousarray(a_b[s0:s1])).to(dev, dtype=tdtype)

        h_add = z_c @ wz_t
        for k in range(cfg.n_lags):
            h_add = h_add + (u_t[lag_c[k]] @ c_t[k])
        for m_i in range(N_STATE_CHANNELS):
            h_add = h_add + (s_c[:, m_i, :] @ m_t[m_i])

        r_bilin = z_c @ gz_t
        for k in range(cfg.n_bilin_lags):
            r_bilin = r_bilin + (u_t[lag_c[k + 1]] @ b_t[k])
        for j in range(3):
            r_bilin = r_bilin + (sl_c[:, j, :] @ n_t[j])
        q_lag0 = q_t[lag_c[0]]
        h_bilin = q_lag0 * r_bilin

        h_attn = (a_c[:, 0, :] @ a_op_t[0]) + (a_c[:, 1, :] @ a_op_t[1])
        h_c = torch.cat([h_add, h_bilin, h_attn], dim=-1)
        if return_inputs:
            return h_c, r_bilin, q_lag0, lag_c, s_c, sl_c, z_c, a_c
        if return_lag_c:
            return h_c, r_bilin, q_lag0, lag_c
        return h_c, r_bilin, q_lag0

    def _compute_sigma_h_sq(
        self,
        corpus: FlatCorpus,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        h_cache_f16: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact empirical column second moment `sigma_h_sq (d_out,) = mean_t(h_{t,j}^2)`."""
        cfg = self.cfg
        d_out = cfg.d_out
        if h_cache_f16 is not None:
            sum_sq = np.zeros(d_out, dtype=np.float64)
            tot = 0
            for t0, t1, _ in batches:
                if t1 <= t0:
                    continue
                for s0 in range(t0, t1, 65_536):
                    s1 = min(t1, s0 + 65_536)
                    blk = h_cache_f16[s0:s1].astype(np.float64, copy=False)
                    sum_sq += np.sum(blk * blk, axis=0)
                    tot += s1 - s0
            return sum_sq / float(max(tot, 1))

        assert attn_cache is not None
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        u_t = torch.from_numpy(np.ascontiguousarray(self.U)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(self.Q)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(self.C)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(self.M)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(self.W_z)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(self.B)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(self.N)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(self.G_z)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)

        u_for_state = np.ascontiguousarray(self.U, dtype=np.float32)
        sum_sq_gpu = torch.zeros((d_out,), dtype=torch.float64, device=dev)
        tot = 0
        gchunk = int(cfg.gpu_chunk_tokens)
        max_lag = cfg.max_lag

        for t0, t1, ds_b in batches:
            b_tok = t1 - t0
            if b_tok <= 0:
                continue
            tok_b = np.ascontiguousarray(corpus.tok_ids[t0:t1], dtype=np.int32)
            rst_b = np.ascontiguousarray(corpus.sent_reset[t0:t1], dtype=np.uint8)
            sp_raw = corpus.subj_pos[t0:t1]
            sp_b = np.where(sp_raw >= 0, sp_raw - t0, -1).astype(np.int32)
            sc_b = np.ascontiguousarray(corpus.subj_cnt[t0:t1], dtype=np.int8)
            z_b = corpus.z_f16[t0:t1]
            a_b = attn_cache[t0:t1]

            s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            s_lag_b = _extract_lagged_bilin_states(s_b, ds_b)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                h_c, _, _ = self._compute_batch_h_and_r_torch(
                    lag_ids_b, s_b, s_lag_b, z_b, a_b,
                    u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t, aop_t,
                    s0, s1, tdtype,
                )
                sum_sq_gpu += (h_c.double() ** 2).sum(dim=0)
                del h_c
            tot += b_tok
            del s_b, s_lag_b, lag_ids_b

        return sum_sq_gpu.cpu().numpy() / float(max(tot, 1))

    def _compute_block_precond_scale(
        self,
        block_name: str,
        corpus: FlatCorpus,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        lam_v: Optional[float] = None,
        h_cache_f16: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact fixed positive diagonal Jacobi scale `s` (`x = s * x_tilde`).

        Computed strictly from training corpus statistics + frozen block weights + L2 penalty,
        preserving the exact convex objective `J(s * x_tilde) == J(x)` and unique global minimum.
        """
        cfg = self.cfg
        v = self.vocab_size
        d_u, d_add, d_bilin, d_attn = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn

        n_fit = max(int(corpus.n_tokens), 1)
        inv_n = 1.0 / float(n_fit)
        cnt = np.bincount(corpus.tok_ids, minlength=v).astype(np.float64)
        p_v = np.maximum(cnt, 1.0) * inv_n  # (V,)
        p_var = p_v * (1.0 - p_v)
        n_docs = max(len(corpus.doc_starts) - 1, 1)
        f_u = np.concatenate([p_v, np.array([max(float(n_docs), 1.0) * inv_n], dtype=np.float64)])  # (V+1,)

        if block_name == "V":
            lam_v_eff = float(cfg.lam_v if lam_v is None else lam_v)
            sigma_h_sq = self._compute_sigma_h_sq(
                corpus, attn_cache, batches, h_cache_f16=h_cache_f16
            )
            s_v = 1.0 / np.sqrt(p_v[:, None] * np.maximum(sigma_h_sq[None, :], 1e-3) + lam_v_eff)
            s_b = 1.0 / np.sqrt(p_v + float(cfg.lam_b))
            return np.concatenate([s_v.ravel(), s_b]).astype(np.float64)

        v_add = self.V_out[:, :d_add]
        v_bil = self.V_out[:, d_add : d_add + d_bilin]
        v_att = self.V_out[:, d_add + d_bilin :]
        v_add_curv = float(np.sum(p_var[:, None] * (v_add * v_add))) / float(max(d_add, 1))
        v_bil_curv = float(np.sum(p_var[:, None] * (v_bil * v_bil))) / float(max(d_bilin, 1))
        v_att_curv = float(np.sum(p_var[:, None] * (v_att * v_att))) / float(max(d_attn, 1))
        mean_u_sq = max(float(np.mean(self.U[:v] * self.U[:v])), 1e-3)
        mean_q_sq = max(float(np.mean(self.Q[:v] * self.Q[:v])), 1e-3)
        mean_z_sq = 0.25

        if block_name == "U":
            op_u = float(np.sum(self.C * self.C)) / float(d_u) + 0.25 * float(np.sum(self.M * self.M)) / float(d_u)
            kappa_u = max(v_add_curv * op_u, 1e-4)
            s_row = 1.0 / np.sqrt(f_u * kappa_u + float(cfg.lam_u))
            return np.repeat(s_row, d_u).astype(np.float64)

        if block_name == "Q":
            op_q = max((float(np.sum(self.B * self.B)) / float(d_bilin)) * mean_u_sq, 1e-3)
            kappa_q = max(v_bil_curv * op_q, 1e-4)
            s_row = 1.0 / np.sqrt(f_u * kappa_q + float(cfg.lam_q))
            return np.repeat(s_row, d_bilin).astype(np.float64)

        if block_name == "Ops":
            lam_o = float(cfg.lam_ops)
            s_c = 1.0 / math.sqrt(max(v_add_curv * mean_u_sq, 1e-4) + lam_o)
            s_m = 1.0 / math.sqrt(max(0.3 * v_add_curv * mean_u_sq, 1e-4) + lam_o)
            s_wz = 1.0 / math.sqrt(max(v_add_curv * mean_z_sq, 1e-4) + lam_o)
            s_bop = 1.0 / math.sqrt(max(v_bil_curv * mean_q_sq * mean_u_sq, 1e-4) + lam_o)
            s_nop = 1.0 / math.sqrt(max(0.3 * v_bil_curv * mean_q_sq * mean_u_sq, 1e-4) + lam_o)
            s_gz = 1.0 / math.sqrt(max(v_bil_curv * mean_q_sq * mean_z_sq, 1e-4) + lam_o)
            s_aop = 1.0 / math.sqrt(max(0.5 * v_att_curv * mean_u_sq, 1e-4) + lam_o)
            return np.concatenate(
                [
                    np.full(self.C.size, s_c, dtype=np.float64),
                    np.full(self.M.size, s_m, dtype=np.float64),
                    np.full(self.W_z.size, s_wz, dtype=np.float64),
                    np.full(self.B.size, s_bop, dtype=np.float64),
                    np.full(self.N.size, s_nop, dtype=np.float64),
                    np.full(self.G_z.size, s_gz, dtype=np.float64),
                    np.full(self.A.size, s_aop, dtype=np.float64),
                ]
            )

        raise ValueError(f"Unknown block_name={block_name!r}")

    def _build_h_cache_f16(
        self,
        corpus: FlatCorpus,
        attn_cache: np.ndarray,
        batches: list[tuple[int, int, np.ndarray]],
    ) -> np.ndarray:
        """Precompute frozen `H_f16 (N, d_out)` once for a `Block V` solve or polish grid (freed immediately after)."""
        cfg = self.cfg
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        u_t = torch.from_numpy(np.ascontiguousarray(self.U)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(self.Q)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(self.C)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(self.M)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(self.W_z)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(self.B)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(self.N)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(self.G_z)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)

        u_for_state = np.ascontiguousarray(self.U, dtype=np.float32)
        h_cache = np.empty((corpus.n_tokens, cfg.d_out), dtype=np.float16)
        gchunk = int(cfg.gpu_chunk_tokens)
        max_lag = cfg.max_lag

        for t0, t1, ds_b in batches:
            b_tok = t1 - t0
            if b_tok <= 0:
                continue
            tok_b = np.ascontiguousarray(corpus.tok_ids[t0:t1], dtype=np.int32)
            rst_b = np.ascontiguousarray(corpus.sent_reset[t0:t1], dtype=np.uint8)
            sp_raw = corpus.subj_pos[t0:t1]
            sp_b = np.where(sp_raw >= 0, sp_raw - t0, -1).astype(np.int32)
            sc_b = np.ascontiguousarray(corpus.subj_cnt[t0:t1], dtype=np.int8)
            z_b = corpus.z_f16[t0:t1]
            a_b = attn_cache[t0:t1]

            s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            s_lag_b = _extract_lagged_bilin_states(s_b, ds_b)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                h_c, _, _ = self._compute_batch_h_and_r_torch(
                    lag_ids_b,
                    s_b,
                    s_lag_b,
                    z_b,
                    a_b,
                    u_t,
                    q_t,
                    c_t,
                    m_t,
                    wz_t,
                    bop_t,
                    nop_t,
                    gz_t,
                    aop_t,
                    s0,
                    s1,
                    tdtype,
                )
                h_cache[t0 + s0 : t0 + s1] = (
                    h_c.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
                )
                del h_c
            del s_b, s_lag_b, lag_ids_b

        return h_cache

    def block_loss_and_grad(
        self,
        block_name: str,
        x_flat: np.ndarray,
        corpus: FlatCorpus,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        lam_v: Optional[float] = None,
        force_fp64: bool = False,
        z_override_f64: Optional[np.ndarray] = None,
        attn_override_f64: Optional[np.ndarray] = None,
        h_cache_f16: Optional[np.ndarray] = None,
        precond_scale: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray]:
        """Exact analytic `(loss, grad)` for convex block in `{"V", "Ops", "Q", "U"}`.

        ZERO autograd, ZERO `index_add_`/`scatter_add_`. Uses in-place `log_probs.exp_()` on GPU
        for `-33%` VRAM traffic during training, zero-stall contiguous-slice GPU accumulation for
        `Block U`, optional exact diagonal Jacobi preconditioning (`x = s * x_tilde`), and exact
        `fp64` mode for finite-difference verification.
        """
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat

        cfg = self.cfg
        dev = self._device
        v = self.vocab_size
        d_u, d_add, d_bilin, d_attn, d_out = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn, cfg.d_out
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        lam_v_eff = float(cfg.lam_v if lam_v is None else lam_v)

        # Fast cached-H path for `Block V` (skips state recurrences + 85 GB H2D across all V evals)
        if block_name == "V" and (h_cache_f16 is not None) and (not force_fp64):
            nv = v * d_out
            v_np = np.ascontiguousarray(x_eval[:nv].reshape(v, d_out), dtype=np.float64)
            b_np = np.ascontiguousarray(x_eval[nv:], dtype=np.float64)
            v_t = torch.from_numpy(v_np).to(dev, dtype=tdtype)
            v_t_T = v_t.t().contiguous()
            b_t = torch.from_numpy(b_np).to(dev, dtype=tdtype)
            g_v = torch.zeros((v, d_out), dtype=torch.float64, device=dev)
            g_b = torch.zeros((v,), dtype=torch.float64, device=dev)
            tot_nll_gpu = torch.zeros((), dtype=torch.float64, device=dev)
            tot_tokens = 0
            gchunk = int(cfg.gpu_chunk_tokens)
            for t0, t1, _ in batches:
                b_tok = t1 - t0
                if b_tok <= 0:
                    continue
                tot_tokens += b_tok
                for s0 in range(0, b_tok, gchunk):
                    s1 = min(b_tok, s0 + gchunk)
                    mc = s1 - s0
                    h_c = torch.from_numpy(h_cache_f16[t0 + s0 : t0 + s1]).to(dev, dtype=tdtype)
                    y_c = torch.from_numpy(corpus.tok_ids[t0 + s0 : t0 + s1].astype(np.int64)).to(dev)
                    rows_c = torch.arange(mc, device=dev)
                    logits = (h_c @ v_t_T) + b_t[None, :]
                    log_p = F.log_softmax(logits, dim=-1)
                    tot_nll_gpu -= log_p[rows_c, y_c].double().sum()
                    e_c = log_p.exp_()
                    e_c[rows_c, y_c] -= 1.0
                    g_v += (e_c.t() @ h_c).double()
                    g_b += e_c.double().sum(dim=0)
                    del logits, e_c, h_c, y_c
            inv_n = 1.0 / float(max(tot_tokens, 1))
            loss = (
                float(tot_nll_gpu.item()) * inv_n
                + 0.5 * lam_v_eff * float(np.sum(v_np * v_np))
                + 0.5 * float(cfg.lam_b) * float(np.sum(b_np * b_np))
            )
            gv_np = g_v.cpu().numpy() * inv_n + lam_v_eff * v_np
            gb_np = g_b.cpu().numpy() * inv_n + float(cfg.lam_b) * b_np
            grad_raw = np.concatenate([gv_np.ravel(), gb_np]).astype(np.float64)
            grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
            return float(loss), grad

        assert attn_cache is not None or attn_override_f64 is not None, "attn_cache required when h_cache_f16 is None"

        # Unpack candidate block while keeping all other blocks fixed
        v_np = self.V_out
        b_np = self.b
        u_np = self.U
        q_np = self.Q
        c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = (
            self.C,
            self.M,
            self.W_z,
            self.B,
            self.N,
            self.G_z,
            self.A,
        )
        if block_name == "V":
            nv = v * d_out
            v_np = np.ascontiguousarray(x_eval[:nv].reshape(v, d_out), dtype=np.float64)
            b_np = np.ascontiguousarray(x_eval[nv:], dtype=np.float64)
        elif block_name == "Ops":
            c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = self._unpack_ops(x_eval)
        elif block_name == "Q":
            q_np = np.ascontiguousarray(x_eval.reshape(v + 1, d_bilin), dtype=np.float64)
        elif block_name == "U":
            u_np = np.ascontiguousarray(x_eval.reshape(v + 1, d_u), dtype=np.float64)
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        # Upload active parameter tensors to device
        v_t = torch.from_numpy(np.ascontiguousarray(v_np)).to(dev, dtype=tdtype)
        v_t_T = v_t.t().contiguous()
        b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(dev, dtype=tdtype)
        u_t = torch.from_numpy(np.ascontiguousarray(u_np)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(q_np)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(c_np)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(m_np)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(wz_np)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(bop_np)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(nop_np)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(gz_np)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(aop_np)).to(dev, dtype=tdtype)

        # Allocate exact gradient accumulators for the active block ONLY
        if block_name == "V":
            g_v = torch.zeros((v, d_out), dtype=torch.float64, device=dev)
            g_b = torch.zeros((v,), dtype=torch.float64, device=dev)
        elif block_name == "Ops":
            g_c = torch.zeros((cfg.n_lags, d_u, d_add), dtype=torch.float64, device=dev)
            g_m = torch.zeros((N_STATE_CHANNELS, d_u, d_add), dtype=torch.float64, device=dev)
            g_wz = torch.zeros((Z_DIM, d_add), dtype=torch.float64, device=dev)
            g_bop = torch.zeros((cfg.n_bilin_lags, d_u, d_bilin), dtype=torch.float64, device=dev)
            g_nop = torch.zeros((3, d_u, d_bilin), dtype=torch.float64, device=dev)
            g_gz = torch.zeros((Z_DIM, d_bilin), dtype=torch.float64, device=dev)
            g_aop = torch.zeros((2, d_u, d_attn), dtype=torch.float64, device=dev)
        elif block_name == "Q":
            g_q_cpu = np.zeros((v + 1, d_bilin), dtype=np.float64)
        else:
            g_u_cpu = np.zeros((v + 1, d_u), dtype=np.float64)
            g_u_bos_gpu = torch.zeros((d_u,), dtype=torch.float64, device=dev)
            c_t_T = c_t.transpose(1, 2).contiguous()
            m_t_T = m_t.transpose(1, 2).contiguous()
            bop_t_T = bop_t.transpose(1, 2).contiguous()
            nop_t_T = nop_t.transpose(1, 2).contiguous()

        u_for_state = u_np if force_fp64 else np.ascontiguousarray(u_np, dtype=np.float32)
        tot_nll_gpu = torch.zeros((), dtype=torch.float64, device=dev)
        tot_tokens = 0
        gchunk = int(cfg.gpu_chunk_tokens)
        max_lag = cfg.max_lag

        for t0, t1, ds_b in batches:
            b_tok = t1 - t0
            if b_tok <= 0:
                continue
            tot_tokens += b_tok
            tok_b = np.ascontiguousarray(corpus.tok_ids[t0:t1], dtype=np.int32)
            rst_b = np.ascontiguousarray(corpus.sent_reset[t0:t1], dtype=np.uint8)
            sp_raw = corpus.subj_pos[t0:t1]
            sp_b = np.where(sp_raw >= 0, sp_raw - t0, -1).astype(np.int32)
            sc_b = np.ascontiguousarray(corpus.subj_cnt[t0:t1], dtype=np.int8)
            z_b = z_override_f64[t0:t1] if z_override_f64 is not None else corpus.z_f16[t0:t1]
            a_b = attn_override_f64[t0:t1] if attn_override_f64 is not None else attn_cache[t0:t1]

            if force_fp64:
                s_b = compute_doc_batch_states_f64(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            else:
                s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            s_lag_b = _extract_lagged_bilin_states(s_b, ds_b)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            if block_name == "Q":
                g_q_batch_gpu = torch.empty((b_tok, d_bilin), dtype=tdtype, device=dev)
            elif block_name == "U":
                # Zero-stall GPU batch buffers (~500 MB fp32 on L4; fp64 under force_fp64)
                g_tok_gpu = torch.zeros((b_tok, d_u), dtype=tdtype, device=dev)
                g_add_s_gpu = torch.empty((b_tok, N_STATE_CHANNELS, d_u), dtype=tdtype, device=dev)
                g_bil_s_gpu = torch.empty((b_tok, 3, d_u), dtype=tdtype, device=dev)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                mc = s1 - s0
                need_inputs = block_name == "Ops"
                need_lag_c = block_name == "U"
                out_h = self._compute_batch_h_and_r_torch(
                    lag_ids_b,
                    s_b,
                    s_lag_b,
                    z_b,
                    a_b,
                    u_t,
                    q_t,
                    c_t,
                    m_t,
                    wz_t,
                    bop_t,
                    nop_t,
                    gz_t,
                    aop_t,
                    s0,
                    s1,
                    tdtype,
                    return_inputs=need_inputs,
                    return_lag_c=need_lag_c,
                )
                if need_inputs:
                    h_c, r_bil_c, q_lag0_c, lag_c, s_c, sl_c, z_c, a_c = out_h
                elif need_lag_c:
                    h_c, r_bil_c, q_lag0_c, lag_c = out_h
                else:
                    h_c, r_bil_c, q_lag0_c = out_h
                y_c = torch.from_numpy(tok_b[s0:s1].astype(np.int64)).to(dev)
                rows_c = torch.arange(mc, device=dev)

                logits = (h_c @ v_t_T) + b_t[None, :]
                log_p = F.log_softmax(logits, dim=-1)
                tot_nll_gpu -= log_p[rows_c, y_c].double().sum()

                # In-place exp_ -> residual E_c = P_c - Y_c (-33% VRAM bandwidth!)
                e_c = log_p.exp_()
                e_c[rows_c, y_c] -= 1.0

                if block_name == "V":
                    g_v += (e_c.t() @ h_c).double()
                    g_b += e_c.double().sum(dim=0)
                    del logits, e_c, h_c
                    continue

                g_h = e_c @ v_t  # (mc, d_out)
                g_add = g_h[:, :d_add]
                g_bil = g_h[:, d_add : d_add + d_bilin]
                g_att = g_h[:, d_add + d_bilin :]
                del logits, e_c, h_c

                if block_name == "Ops":
                    g_bil_q = g_bil * q_lag0_c

                    g_wz += (z_c.t() @ g_add).double()
                    for k in range(cfg.n_lags):
                        g_c[k] += (u_t[lag_c[k]].t() @ g_add).double()
                    for m_i in range(N_STATE_CHANNELS):
                        g_m[m_i] += (s_c[:, m_i, :].t() @ g_add).double()

                    g_gz += (z_c.t() @ g_bil_q).double()
                    for k in range(cfg.n_bilin_lags):
                        g_bop[k] += (u_t[lag_c[k + 1]].t() @ g_bil_q).double()
                    for j in range(3):
                        g_nop[j] += (sl_c[:, j, :].t() @ g_bil_q).double()

                    g_aop[0] += (a_c[:, 0, :].t() @ g_att).double()
                    g_aop[1] += (a_c[:, 1, :].t() @ g_att).double()
                    del lag_c, s_c, sl_c, z_c, a_c, g_bil_q

                elif block_name == "Q":
                    g_q_batch_gpu[s0:s1] = g_bil * r_bil_c

                else:  # block_name == "U" — ZERO .cpu syncs inside chunk loop!
                    g_bil_q = g_bil * q_lag0_c
                    for m_i in range(N_STATE_CHANNELS):
                        g_add_s_gpu[s0:s1, m_i, :] = g_add @ m_t_T[m_i]
                    for j in range(3):
                        g_bil_s_gpu[s0:s1, j, :] = g_bil_q @ nop_t_T[j]

                    # Contiguous-slice lag accumulation directly on GPU (unique dst indices, ZERO scatter ops!)
                    for k in range(cfg.n_lags):
                        g_lk = g_add @ c_t_T[k]
                        lag_k = k + 1
                        is_bos_f = (lag_c[k] == self.bos_id).to(dtype=tdtype)
                        g_u_bos_gpu += (g_lk * is_bos_f[:, None]).double().sum(dim=0)
                        if s1 > lag_k:
                            s0_eff = max(s0, lag_k)
                            loc = s0_eff - s0
                            not_bos_f = 1.0 - is_bos_f[loc:]
                            g_tok_gpu[s0_eff - lag_k : s1 - lag_k] += g_lk[loc:] * not_bos_f[:, None]

                    for k in range(cfg.n_bilin_lags):
                        g_lk = g_bil_q @ bop_t_T[k]
                        lag_k = k + 2
                        is_bos_f = (lag_c[k + 1] == self.bos_id).to(dtype=tdtype)
                        g_u_bos_gpu += (g_lk * is_bos_f[:, None]).double().sum(dim=0)
                        if s1 > lag_k:
                            s0_eff = max(s0, lag_k)
                            loc = s0_eff - s0
                            not_bos_f = 1.0 - is_bos_f[loc:]
                            g_tok_gpu[s0_eff - lag_k : s1 - lag_k] += g_lk[loc:] * not_bos_f[:, None]

                    del lag_c, g_bil_q

            if block_name == "Q":
                g_q_b = np.ascontiguousarray(g_q_batch_gpu.cpu().numpy(), dtype=np.float64)
                del g_q_batch_gpu
                scatter_batch_grad_csr_f64(
                    np.ascontiguousarray(lag_ids_b[0], dtype=np.int32), g_q_b, g_q_cpu
                )
                del g_q_b
            elif block_name == "U":
                g_tok_b = np.ascontiguousarray(g_tok_gpu.cpu().numpy(), dtype=np.float64)
                g_add_s_b = np.ascontiguousarray(g_add_s_gpu.cpu().numpy())
                g_bil_s_b = np.ascontiguousarray(g_bil_s_gpu.cpu().numpy())
                del g_tok_gpu, g_add_s_gpu, g_bil_s_gpu
                accumulate_state_adjoints_f64(
                    g_add_s_b, g_bil_s_b, ds_b, rst_b, sp_b, sc_b, g_tok_b
                )
                scatter_batch_grad_csr_f64(tok_b, g_tok_b, g_u_cpu)
                del g_tok_b, g_add_s_b, g_bil_s_b

            del s_b, s_lag_b, lag_ids_b

        inv_n = 1.0 / float(max(tot_tokens, 1))
        mean_nll = float(tot_nll_gpu.item()) * inv_n

        if block_name == "V":
            loss = (
                mean_nll
                + 0.5 * lam_v_eff * float(np.sum(v_np * v_np))
                + 0.5 * float(cfg.lam_b) * float(np.sum(b_np * b_np))
            )
            gv_np = g_v.cpu().numpy() * inv_n + lam_v_eff * v_np
            gb_np = g_b.cpu().numpy() * inv_n + float(cfg.lam_b) * b_np
            grad_raw = np.concatenate([gv_np.ravel(), gb_np]).astype(np.float64)
        elif block_name == "Ops":
            lam_o = float(cfg.lam_ops)
            loss = mean_nll + 0.5 * lam_o * float(np.dot(x_eval, x_eval))
            grad_parts = [
                g_c.cpu().numpy().ravel(),
                g_m.cpu().numpy().ravel(),
                g_wz.cpu().numpy().ravel(),
                g_bop.cpu().numpy().ravel(),
                g_nop.cpu().numpy().ravel(),
                g_gz.cpu().numpy().ravel(),
                g_aop.cpu().numpy().ravel(),
            ]
            grad_raw = np.concatenate(grad_parts).astype(np.float64) * inv_n + lam_o * x_eval
        elif block_name == "Q":
            lam_q_val = float(cfg.lam_q)
            loss = mean_nll + 0.5 * lam_q_val * float(np.sum(q_np * q_np))
            grad_raw = (g_q_cpu * inv_n + lam_q_val * q_np).ravel().astype(np.float64)
        else:
            lam_u_val = float(cfg.lam_u)
            g_u_cpu[self.bos_id] += g_u_bos_gpu.cpu().numpy()
            loss = mean_nll + 0.5 * lam_u_val * float(np.sum(u_np * u_np))
            grad_raw = (g_u_cpu * inv_n + lam_u_val * u_np).ravel().astype(np.float64)

        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    def _solve_block(
        self,
        block_name: str,
        corpus: FlatCorpus,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        max_iter: int,
        *,
        lam_v: Optional[float] = None,
        h_cache_f16: Optional[np.ndarray] = None,
        label: str = "",
        verbose: bool = True,
    ) -> dict[str, Any]:
        if block_name == "V":
            x0 = np.concatenate([self.V_out.ravel(), self.b]).astype(np.float64, copy=True)
        elif block_name == "Ops":
            x0 = self._pack_ops()
        elif block_name == "Q":
            x0 = self.Q.ravel().astype(np.float64, copy=True)
        elif block_name == "U":
            x0 = self.U.ravel().astype(np.float64, copy=True)
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        t0 = time.perf_counter()
        j_before: Optional[float] = None
        nfev = 0

        local_h_cache: Optional[np.ndarray] = None
        active_h_cache = h_cache_f16
        if block_name == "V" and active_h_cache is None and corpus.n_tokens >= 500_000 and attn_cache is not None:
            local_h_cache = self._build_h_cache_f16(corpus, attn_cache, batches)
            active_h_cache = local_h_cache

        scale: Optional[np.ndarray] = None
        if self.cfg.use_jacobi_precond:
            scale = self._compute_block_precond_scale(
                block_name,
                corpus,
                attn_cache,
                batches,
                lam_v=lam_v,
                h_cache_f16=active_h_cache,
            )
            x0_opt = np.ascontiguousarray(x0 / scale, dtype=np.float64)
        else:
            x0_opt = x0

        def _obj(x_cur: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal j_before, nfev
            nfev += 1
            val, gr = self.block_loss_and_grad(
                block_name,
                x_cur,
                corpus,
                attn_cache,
                batches,
                lam_v=lam_v,
                h_cache_f16=active_h_cache,
                precond_scale=scale,
            )
            if j_before is None:
                j_before = val
            return val, gr

        try:
            res = scipy.optimize.minimize(
                _obj,
                x0_opt,
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": int(max_iter),
                    "maxcor": int(self.cfg.lbfgs_maxcor),
                    "ftol": float(self.cfg.lbfgs_ftol),
                    "gtol": float(self.cfg.lbfgs_gtol),
                },
            )
        finally:
            if local_h_cache is not None:
                del local_h_cache, active_h_cache
                gc.collect()
        x_opt = np.ascontiguousarray((res.x * scale) if scale is not None else res.x, dtype=np.float64)
        j_after = float(res.fun)
        j_init = float(j_before if j_before is not None else j_after)

        # Only accept if strictly finite and non-worsening
        if np.isfinite(j_after) and j_after <= j_init + 1e-12:
            if block_name == "V":
                nv = self.vocab_size * self.cfg.d_out
                self.V_out = np.ascontiguousarray(x_opt[:nv].reshape(self.vocab_size, self.cfg.d_out), dtype=np.float64)
                self.b = np.ascontiguousarray(x_opt[nv:], dtype=np.float64)
            elif block_name == "Ops":
                self._set_ops_from_flat(x_opt)
            elif block_name == "Q":
                self.Q = np.ascontiguousarray(x_opt.reshape(self.vocab_size + 1, self.cfg.d_bilin), dtype=np.float64)
            else:
                self.U = np.ascontiguousarray(x_opt.reshape(self.vocab_size + 1, self.cfg.d_u), dtype=np.float64)
            self._sync_readout_tensors()

        dt_s = time.perf_counter() - t0
        info = {
            "block": block_name,
            "label": label,
            "j_before": j_init,
            "j_after": j_after,
            "nit": int(res.nit),
            "nfev": int(nfev),
            "secs": round(dt_s, 2),
            "rss_gb": round(_rss_gb(), 2),
        }
        if verbose:
            print(
                f"[acbl] {label or block_name}: J {j_init:.5f} -> {j_after:.5f} "
                f"(nit={res.nit}, nfev={nfev}, {dt_s:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )
        return info

    def _eval_docs_token_nll(self, docs: Sequence[np.ndarray], max_tokens: int) -> float:
        """Stream whole docs up to `max_tokens` through exact eval forward path -> mean token NLL."""
        tot_nll = 0.0
        tot_tok = 0
        for d in docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            probs = self.predict_doc_probs(arr)
            p_y = np.maximum(probs[np.arange(ln), arr].astype(np.float64), 1e-30)
            tot_nll -= float(np.log(p_y).sum())
            tot_tok += ln
            if tot_tok >= max_tokens:
                break
        return float(tot_nll / max(tot_tok, 1))

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
    ) -> None:
        """Fit `ACBL` via 4-block alternating strictly convex L-BFGS-B on `fit_docs`, selecting sweep/polish on `dev_m5_fit`."""
        configure_determinism(self.cfg.seed)
        t_start = time.perf_counter()
        v = int(vocab_size)
        v_bytes = list(vocab_bytes) if vocab_bytes is not None else self._vocab_bytes_init
        if v_bytes is None:
            # Deterministic synthetic fallback bytes only if caller omits vocab_bytes in a unit test
            v_bytes = [f"tok{i} ".encode("ascii") for i in range(v)]
        if len(v_bytes) != v:
            raise ValueError(f"vocab_bytes length ({len(v_bytes)}) != vocab_size ({v})")

        fit_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in train_docs if len(d) > 0]
        dev_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        total_fit_toks = sum(len(d) for d in fit_arrs)
        verbose = total_fit_toks >= 50_000

        # 1. Build VocabSyntaxTables + FlatCorpus (full & deterministic 50% whole-doc subset)
        self.tables = build_vocab_syntax_tables(v_bytes, fit_arrs)
        self._init_params(fit_arrs, v)

        full_corpus = build_flat_corpus(fit_arrs, self.tables, rep_window=int(self.cfg.rep_window))
        full_batches = _build_doc_batches(full_corpus.doc_starts, int(self.cfg.doc_batch_tokens))

        half_docs = [fit_arrs[i] for i in range(len(fit_arrs)) if (i % 2) == 0]
        if not half_docs:
            half_docs = list(fit_arrs)
        half_corpus = (
            build_flat_corpus(half_docs, self.tables, rep_window=int(self.cfg.rep_window))
            if self.cfg.half_corpus_sweeps > 0 and len(half_docs) < len(fit_arrs)
            else full_corpus
        )
        half_batches = _build_doc_batches(half_corpus.doc_starts, int(self.cfg.doc_batch_tokens))

        # Initial attention cache from SPPMI-SVD U_attn
        cur_half_mode = self.cfg.half_corpus_sweeps > 0 and (half_corpus is not full_corpus)
        active_corpus = half_corpus if cur_half_mode else full_corpus
        active_batches = half_batches if cur_half_mode else full_batches
        attn_cache = compute_corpus_attn_cache_f16(
            active_corpus.tok_ids,
            active_corpus.doc_starts,
            self.U_attn,
            attn_window=int(self.cfg.attn_window),
            device=self.device,
        )
        attn_cache_is_full = not cur_half_mode
        attn_cache_u = self.U_attn.copy()
        self._fit_corpus_full = full_corpus
        self._fit_attn_full = attn_cache if attn_cache_is_full else None
        self._fitted = True

        block_logs: list[dict[str, Any]] = []
        sweep_logs: list[dict[str, Any]] = []

        # 2. Sweep 0: warm-start `(V_out, b)` to break all zero-saddles!
        info_s0 = self._solve_block(
            "V",
            active_corpus,
            attn_cache,
            active_batches,
            int(self.cfg.sweep0_v_maxiter),
            label="sweep0/V",
            verbose=verbose,
        )
        block_logs.append(info_s0)

        best_dev_nll = (
            self._eval_docs_token_nll(dev_arrs, int(self.cfg.dev_eval_max_tokens))
            if dev_arrs
            else float(info_s0["j_after"])
        )
        best_snap = self._snapshot_state()
        if verbose:
            print(
                f"[acbl] sweep0 complete: dev_nll={best_dev_nll:.5f} "
                f"(elapsed={time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        # 3. Outer Sweeps 1..n_sweeps: Ops -> Q -> U -> V with full-sweep U_attn rollback!
        for sw in range(1, int(self.cfg.n_sweeps) + 1):
            t_sw = time.perf_counter()
            use_half = (sw <= int(self.cfg.half_corpus_sweeps)) and (half_corpus is not full_corpus)
            sw_corpus = half_corpus if use_half else full_corpus
            sw_batches = half_batches if use_half else full_batches
            iters = self.cfg.half_maxiters if use_half else self.cfg.full_maxiters

            # Refresh U_attn <- U and recompute induction cache for sw >= 2 (or switching half -> full)
            if sw >= 2 or (not use_half and not attn_cache_is_full):
                self.U_attn = self.U.copy()
                if (attn_cache_is_full != (not use_half)) or (not np.array_equal(attn_cache_u, self.U_attn)):
                    # Release strong ref BEFORE allocating replacement to avoid 2x 7.93 GiB RAM spike!
                    self._fit_attn_full = None
                    del attn_cache
                    gc.collect()
                    attn_cache = compute_corpus_attn_cache_f16(
                        sw_corpus.tok_ids,
                        sw_corpus.doc_starts,
                        self.U_attn,
                        attn_window=int(self.cfg.attn_window),
                        device=self.device,
                    )
                    attn_cache_is_full = not use_half
                    attn_cache_u = self.U_attn.copy()
                    self._fit_attn_full = attn_cache if attn_cache_is_full else None

            sw_blocks: list[dict[str, Any]] = []
            for bname, mit in zip(("Ops", "Q", "U", "V"), iters):
                b_info = self._solve_block(
                    bname,
                    sw_corpus,
                    attn_cache,
                    sw_batches,
                    int(mit),
                    label=f"sweep{sw}/{bname}",
                    verbose=verbose,
                )
                sw_blocks.append(b_info)
                block_logs.append(b_info)

            # Evaluate dev_m5_fit NLL AFTER the complete outer sweep
            sw_dev_nll = (
                self._eval_docs_token_nll(dev_arrs, int(self.cfg.dev_eval_max_tokens))
                if dev_arrs
                else float(sw_blocks[-1]["j_after"])
            )
            improved = sw_dev_nll < best_dev_nll - 1e-6
            if improved:
                best_dev_nll = sw_dev_nll
                best_snap = self._snapshot_state()
            sweep_logs.append(
                {
                    "sweep": sw,
                    "half_corpus": use_half,
                    "dev_nll": float(sw_dev_nll),
                    "best_dev_nll": float(best_dev_nll),
                    "accepted": bool(improved),
                    "secs": round(time.perf_counter() - t_sw, 2),
                    "rss_gb": round(_rss_gb(), 2),
                }
            )
            if verbose:
                print(
                    f"[acbl] sweep {sw}/{self.cfg.n_sweeps} ({'half' if use_half else 'full'}): "
                    f"dev_nll={sw_dev_nll:.5f} best={best_dev_nll:.5f} accepted={improved} "
                    f"(elapsed={time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
            if not improved:
                if not use_half:
                    # Full-corpus sweep degraded dev_m5_fit: roll back and proceed directly to V polish
                    self._restore_state(best_snap)
                    break
                if sw == int(self.cfg.half_corpus_sweeps):
                    # Roll back degraded half-corpus iterate before switching to full corpus
                    self._restore_state(best_snap)

        # Restore best outer-sweep state before final (V, b) polish
        self._restore_state(best_snap)

        # 4. Final full-corpus `(V, b)` polish across `polish_lam_v_grid` (warm-started descending!)
        # Guarantee attn_cache matches `(full_corpus, self.U_attn)` exactly (even after rollback!).
        if (not attn_cache_is_full) or (not np.array_equal(attn_cache_u, self.U_attn)):
            # Release strong ref BEFORE allocating replacement to avoid 2x 7.93 GiB RAM spike!
            self._fit_attn_full = None
            del attn_cache
            gc.collect()
            attn_cache = compute_corpus_attn_cache_f16(
                full_corpus.tok_ids,
                full_corpus.doc_starts,
                self.U_attn,
                attn_window=int(self.cfg.attn_window),
                device=self.device,
            )
            attn_cache_is_full = True
            attn_cache_u = self.U_attn.copy()
            self._fit_attn_full = attn_cache

        # On full-scale corpora, precompute frozen `H_f16` ONCE for all polish lambdas and immediately drop `attn_cache`!
        polish_h_cache: Optional[np.ndarray] = None
        if full_corpus.n_tokens >= 500_000:
            polish_h_cache = self._build_h_cache_f16(full_corpus, attn_cache, full_batches)
            self._fit_attn_full = None
            del attn_cache
            attn_cache = None  # type: ignore[assignment]
            gc.collect()

        best_polish_lam = float(self.cfg.lam_v)
        best_polish_v = self.V_out.copy()
        best_polish_b = self.b.copy()
        polish_logs: list[dict[str, Any]] = []
        for lam_v in sorted([float(x) for x in self.cfg.polish_lam_v_grid], reverse=True):
            p_info = self._solve_block(
                "V",
                full_corpus,
                attn_cache,
                full_batches,
                int(self.cfg.final_v_polish_maxiter),
                lam_v=lam_v,
                h_cache_f16=polish_h_cache,
                label=f"polish/V(lam={lam_v:.1e})",
                verbose=verbose,
            )
            p_dev = (
                self._eval_docs_token_nll(dev_arrs, int(self.cfg.dev_eval_max_tokens))
                if dev_arrs
                else float(p_info["j_after"])
            )
            polish_logs.append({"lam_v": lam_v, "dev_nll": float(p_dev), **p_info})
            if p_dev < best_dev_nll - 1e-6:
                best_dev_nll = p_dev
                best_polish_lam = lam_v
                best_polish_v = self.V_out.copy()
                best_polish_b = self.b.copy()

        self.V_out = best_polish_v
        self.b = best_polish_b
        self._sync_readout_tensors()

        # Immediately release ALL fit caches (leaves only ~42 MB model weights!)
        self._fit_attn_full = None
        del polish_h_cache, attn_cache, half_corpus, full_corpus, best_snap
        self.release_fit_caches()

        self.fit_diagnostics = {
            "d_u": int(self.cfg.d_u),
            "d_add": int(self.cfg.d_add),
            "d_bilin": int(self.cfg.d_bilin),
            "d_attn": int(self.cfg.d_attn),
            "d_out": int(self.cfg.d_out),
            "total_params": int(
                self.V_out.size
                + self.b.size
                + self.U.size
                + self.Q.size
                + self._pack_ops().size
            ),
            "best_dev_fit_nll": float(best_dev_nll),
            "selected_polish_lam_v": float(best_polish_lam),
            "sweeps": sweep_logs,
            "polish": polish_logs,
            "blocks": block_logs,
            "norms": {
                "V_add": float(np.linalg.norm(self.V_out[:, : self.cfg.d_add])),
                "V_bilin": float(
                    np.linalg.norm(self.V_out[:, self.cfg.d_add : self.cfg.d_add + self.cfg.d_bilin])
                ),
                "V_attn": float(np.linalg.norm(self.V_out[:, self.cfg.d_add + self.cfg.d_bilin :])),
                "B": float(np.linalg.norm(self.B)),
                "A": float(np.linalg.norm(self.A)),
                "Q": float(np.linalg.norm(self.Q)),
                "U": float(np.linalg.norm(self.U)),
            },
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def _readout_probs_from_h_f64(self, h_f64: np.ndarray) -> np.ndarray:
        """Fixed-row `det_mm` readout (`0.0` ULP batch == stream!) -> `(N, V) fp32` probs."""
        n = h_f64.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        dev = self._device
        use_f64 = use_f64_inference(dev)
        cr = int(self.cfg.det_chunk_rows)
        if use_f64:
            assert self._V_out_t_f64 is not None and self._b_t_f64 is not None
            h_t = torch.from_numpy(np.ascontiguousarray(h_f64, dtype=np.float64)).to(dev)
            logits = det_mm(h_t, self._V_out_t_f64, chunk_rows=cr) + self._b_t_f64[None, :]
            probs = torch.softmax(logits, dim=-1).to(dtype=torch.float32).cpu().numpy()
        else:
            assert self._V_out_t_f32 is not None and self._b_t_f32 is not None
            h_t = torch.from_numpy(np.ascontiguousarray(h_f64, dtype=np.float32)).to(dev)
            logits = (det_mm(h_t, self._V_out_t_f32, chunk_rows=cr) + self._b_t_f32[None, :]).double()
            probs = torch.softmax(logits, dim=-1).to(dtype=torch.float32).cpu().numpy()
        return np.ascontiguousarray(probs, dtype=np.float32)

    def predict_doc_probs_and_h(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact CPU `fp64` feature + `det_mm` doc readout -> `(p32, h_f32, ind_toks, ind_probs, ind_lens)`."""
        assert self._fitted and self.tables is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        w = int(self.cfg.attn_window)
        if n == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.cfg.d_out), dtype=np.float32),
                np.empty((0, w), dtype=np.int32),
                np.empty((0, w), dtype=np.float64),
                np.empty(0, dtype=np.int32),
            )
        feats = extract_doc_eval_features_f64(
            arr,
            self.tables,
            self.U,
            self.U_attn,
            attn_window=w,
            rep_window=int(self.cfg.rep_window),
        )
        ds_single = np.array([0, n], dtype=np.int64)
        lag_ids = _build_batch_lag_ids_numba(arr, ds_single, self.cfg.max_lag, self.bos_id)
        h_f64 = np.empty((n, self.cfg.d_out), dtype=np.float64)
        _run_parallel_chunks(
            _build_h_eval_rows_range,
            n,
            lag_ids,
            feats["s_f64"],
            feats["s_lag_f64"],
            feats["z_f64"],
            feats["a_f64"],
            self.U,
            self.Q,
            self.C,
            self.M,
            self.W_z,
            self.B,
            self.N,
            self.G_z,
            self.A,
            h_f64,
        )
        # Chunk readout for bounded GPU VRAM on long docs
        p32 = np.empty((n, self.vocab_size), dtype=np.float32)
        blk = max(int(self.cfg.det_chunk_rows) * 16, 1024)
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            p32[s0:s1] = self._readout_probs_from_h_f64(h_f64[s0:s1])
        return (
            p32,
            np.ascontiguousarray(h_f64, dtype=np.float32),
            np.ascontiguousarray(feats["ind_toks"], dtype=np.int32),
            np.ascontiguousarray(feats["ind_probs"], dtype=np.float64),
            np.ascontiguousarray(feats["ind_lens"], dtype=np.int32),
        )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p32, _, _, _, _ = self.predict_doc_probs_and_h(doc_tokens)
        return p32

    def reset_batch(self, batch_size: int) -> None:
        assert self._fitted and self.tables is not None
        b = int(batch_size)
        self._stream_state = ACBLStreamState(
            self.tables,
            self.U,
            self.U_attn,
            attn_window=int(self.cfg.attn_window),
            rep_window=int(self.cfg.rep_window),
        )
        self._stream_state.reset_batch(b)
        self._stream_hist = np.full((b, self.cfg.max_lag), self.bos_id, dtype=np.int32)
        self._stream_pos = np.zeros(b, dtype=np.int32)

    def step_predict_batch_and_h(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._stream_state is not None and self._stream_hist is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        w = int(self.cfg.attn_window)
        if b_act == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.cfg.d_out), dtype=np.float32),
                np.empty((0, w), dtype=np.int32),
                np.empty((0, w), dtype=np.float64),
                np.empty(0, dtype=np.int32),
            )
        feats = self._stream_state.step_features_f64(idx)
        # lag_ids[k, bi] = w_{t - 1 - k} stored in _stream_hist[slot, k]
        lag_ids = np.ascontiguousarray(self._stream_hist[idx].T, dtype=np.int32)
        h_f64 = np.empty((b_act, self.cfg.d_out), dtype=np.float64)
        _run_parallel_chunks(
            _build_h_eval_rows_range,
            b_act,
            lag_ids,
            feats["s_f64"],
            feats["s_lag_f64"],
            feats["z_f64"],
            feats["a_f64"],
            self.U,
            self.Q,
            self.C,
            self.M,
            self.W_z,
            self.B,
            self.N,
            self.G_z,
            self.A,
            h_f64,
        )
        p32 = self._readout_probs_from_h_f64(h_f64)
        return (
            p32,
            np.ascontiguousarray(h_f64, dtype=np.float32),
            np.ascontiguousarray(feats["ind_toks"], dtype=np.int32),
            np.ascontiguousarray(feats["ind_probs"], dtype=np.float64),
            np.ascontiguousarray(feats["ind_lens"], dtype=np.int32),
        )

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p32, _, _, _, _ = self.step_predict_batch_and_h(active_idx)
        return p32

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        assert self._stream_state is not None and self._stream_hist is not None and self._stream_pos is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        self._stream_state.step_observe_batch(idx, toks)
        ml = self.cfg.max_lag
        if ml > 1:
            self._stream_hist[idx, 1:ml] = self._stream_hist[idx, 0 : ml - 1]
        self._stream_hist[idx, 0] = toks
        self._stream_pos[idx] += 1


# ---------------------------------------------------------------------------
# ContextGatedCombinerPredictor (`s5_b_acbl_gated`, 60-Param Smooth Meta-Combiner)
# ---------------------------------------------------------------------------

class ContextGatedCombinerPredictor:
    """60-param smooth `L-BFGS-B` Context-Gated PoE + Linear Mixture + Soft-Induction Combiner (`s5_b_acbl_gated`).

    Explicitly framed as a low-dimensional smooth meta-combiner (exact
    analogue of `s2_b_sparse`'s 17-scalar PoE meta-combiner, zero NN/backprop/SGD).
    Guarantees exact `sum_w p_comb == 1.0` at `t = 0, 1` (`gamma_t = 0` when `ind_lens == 0`)
    and `0.0` ULP CPU `fp64` batch == stream parity.
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        s2b: CompositionalSparsePredictor,
        acbl: ACBLPredictor,
        cfg: Optional[ACBLConfig] = None,
        name: str = "s5_b_acbl_gated",
    ) -> None:
        self.s2b = s2b
        self.acbl = acbl
        self.cfg = cfg if cfg is not None else acbl.cfg
        self.name = name
        self._device = acbl._device
        self.device: str = acbl.device
        self.vocab_size: int = int(acbl.vocab_size)

        # 5 x 12 = 60 parameters
        self.W_gate: np.ndarray = np.zeros((5, 12), dtype=np.float64)
        self.W_gate[0, 0] = math.log(math.expm1(0.60))   # beta_s2b = 0.60
        self.W_gate[1, 0] = math.log(math.expm1(0.60))   # beta_acbl = 0.60
        self.W_gate[2, 0] = -2.0                          # m_mix = 0.119
        self.W_gate[3, 0] = 0.0                           # pi_acbl = 0.50
        self.W_gate[4, 0] = -3.0                          # gamma_ind = 0.047
        self.fallback_mode: Optional[str] = None          # None | "s2b" | "acbl"
        self.fit_diagnostics: dict[str, Any] = {}

    def _eval_stream_val_nll(self, dev_val_docs: Sequence[np.ndarray]) -> tuple[float, float, float]:
        """Stream disjoint `dev_m5_val` doc-by-doc (zero global cache!) -> `(nll_comb, nll_s2b, nll_acbl)`."""
        tot_tok = 0
        s_comb = 0.0
        s_s2b = 0.0
        s_acbl = 0.0
        for d in dev_val_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
            p_acbl, _, ind_t, ind_p, ind_l = self.acbl.predict_doc_probs_and_h(arr)
            g_f = np.empty((ln, 12), dtype=np.float64)
            _run_parallel_chunks(
                _compute_s5b_gate_features_range, ln, p_s2b, p_acbl, ko, cl, ind_p, ind_l, g_f
            )
            p_comb = np.empty((ln, self.vocab_size), dtype=np.float32)
            _run_parallel_chunks(
                _apply_s5b_combiner_range, ln, p_s2b, p_acbl, ind_t, ind_p, ind_l, g_f, self.W_gate, p_comb
            )
            rows = np.arange(ln)
            s_comb -= float(np.log(np.maximum(p_comb[rows, arr].astype(np.float64), 1e-30)).sum())
            s_s2b -= float(np.log(np.maximum(p_s2b[rows, arr].astype(np.float64), 1e-30)).sum())
            s_acbl -= float(np.log(np.maximum(p_acbl[rows, arr].astype(np.float64), 1e-30)).sum())
            tot_tok += ln
        inv = 1.0 / float(max(tot_tok, 1))
        return s_comb * inv, s_s2b * inv, s_acbl * inv

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del train_docs
        configure_determinism(self.cfg.seed + 501)
        t0 = time.perf_counter()
        self.vocab_size = int(vocab_size)
        dev_m5_fit, dev_m5_val = split_dev_docs(list(dev_docs), frac_fit=self.cfg.dev_fit_frac)

        # Cache whole-doc prefix of dev_m5_fit capped at <= s5b_max_dev_tokens (~160K -> ~10.5 GB fp16!)
        max_toks = int(self.cfg.s5b_max_dev_tokens)
        chosen: list[np.ndarray] = []
        tot_n = 0
        for d in dev_m5_fit:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            if chosen and (tot_n + len(arr)) > max_toks:
                break
            chosen.append(arr)
            tot_n += len(arr)

        if tot_n == 0:
            self.fallback_mode = "s2b"
            return

        v = self.vocab_size
        lp_s2b_f16 = np.empty((tot_n, v), dtype=np.float16)
        lp_acbl_f16 = np.empty((tot_n, v), dtype=np.float16)
        g_all = np.empty((tot_n, 12), dtype=np.float64)
        y_all = np.empty(tot_n, dtype=np.int64)
        p_ind_y = np.zeros(tot_n, dtype=np.float64)
        has_ind = np.zeros(tot_n, dtype=np.float64)

        pos = 0
        for arr in chosen:
            ln = len(arr)
            p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
            p_acbl, _, ind_t, ind_p, ind_l = self.acbl.predict_doc_probs_and_h(arr)
            lp_s2b_f16[pos : pos + ln] = np.log(np.maximum(p_s2b, 1e-30)).astype(np.float16)
            lp_acbl_f16[pos : pos + ln] = np.log(np.maximum(p_acbl, 1e-30)).astype(np.float16)
            _run_parallel_chunks(
                _compute_s5b_gate_features_range,
                ln,
                p_s2b,
                p_acbl,
                ko,
                cl,
                ind_p,
                ind_l,
                g_all[pos : pos + ln],
            )
            y_all[pos : pos + ln] = arr.astype(np.int64)
            # Extract exact target probability from sparse induction distribution
            for i in range(ln):
                il = int(ind_l[i])
                if il > 0:
                    has_ind[pos + i] = 1.0
                    yt = int(arr[i])
                    acc_p = 0.0
                    for j in range(il):
                        if int(ind_t[i, j]) == yt:
                            acc_p += float(ind_p[i, j])
                    p_ind_y[pos + i] = acc_p
            pos += ln

        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        chunk = int(self.cfg.gpu_chunk_tokens)
        lam_slope = 1e-4

        def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
            w_g = x_flat.reshape(5, 12)
            a_all = g_all @ w_g.T  # (tot_n, 5) fp64
            beta_s_all = np.where(a_all[:, 0] > 0.0, a_all[:, 0] + np.log1p(np.exp(-a_all[:, 0])), np.log1p(np.exp(a_all[:, 0])))
            beta_a_all = np.where(a_all[:, 1] > 0.0, a_all[:, 1] + np.log1p(np.exp(-a_all[:, 1])), np.log1p(np.exp(a_all[:, 1])))
            sig0 = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 0], -40.0, 40.0)))
            sig1 = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 1], -40.0, 40.0)))
            m_all = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 2], -40.0, 40.0)))
            pi_all = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 3], -40.0, 40.0)))
            gam_raw = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 4], -40.0, 40.0)))
            gam_all = gam_raw * has_ind

            tot_nll = 0.0
            da = np.zeros((tot_n, 5), dtype=np.float64)

            for s0 in range(0, tot_n, chunk):
                s1 = min(tot_n, s0 + chunk)
                mc = s1 - s0
                ls_t = torch.from_numpy(lp_s2b_f16[s0:s1]).to(dev, dtype=tdtype)
                la_t = torch.from_numpy(lp_acbl_f16[s0:s1]).to(dev, dtype=tdtype)
                yc_t = torch.from_numpy(y_all[s0:s1]).to(dev, dtype=torch.long)
                rows_t = torch.arange(mc, device=dev)

                bs_t = torch.from_numpy(beta_s_all[s0:s1]).to(dev, dtype=tdtype)
                ba_t = torch.from_numpy(beta_a_all[s0:s1]).to(dev, dtype=tdtype)

                poe_lg = bs_t[:, None] * ls_t + ba_t[:, None] * la_t
                poe_lp = F.log_softmax(poe_lg, dim=-1)
                poe_p = poe_lp.exp_()
                e_ls = (poe_p * ls_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
                e_la = (poe_p * la_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
                p_poe_y = poe_p[rows_t, yc_t].double().cpu().numpy()
                ls_y = ls_t[rows_t, yc_t].double().cpu().numpy()
                la_y = la_t[rows_t, yc_t].double().cpu().numpy()
                del poe_lg, poe_p

                p_s_y = np.exp(ls_y)
                p_a_y = np.exp(la_y)
                m_c = m_all[s0:s1]
                pi_c = pi_all[s0:s1]
                g_c = gam_all[s0:s1]
                p_lin_y = (1.0 - pi_c) * p_s_y + pi_c * p_a_y
                p_core_y = (1.0 - m_c) * p_poe_y + m_c * p_lin_y
                p_y = np.maximum((1.0 - g_c) * p_core_y + g_c * p_ind_y[s0:s1], 1e-30)

                tot_nll -= float(np.log(p_y).sum())
                inv_py = 1.0 / p_y

                c_poe = (1.0 - g_c) * (1.0 - m_c) * p_poe_y * inv_py
                da[s0:s1, 0] = -c_poe * (ls_y - e_ls) * sig0[s0:s1]
                da[s0:s1, 1] = -c_poe * (la_y - e_la) * sig1[s0:s1]
                da[s0:s1, 2] = -(1.0 - g_c) * (p_lin_y - p_poe_y) * inv_py * m_c * (1.0 - m_c)
                da[s0:s1, 3] = -(1.0 - g_c) * m_c * (p_a_y - p_s_y) * inv_py * pi_c * (1.0 - pi_c)
                da[s0:s1, 4] = -(p_ind_y[s0:s1] - p_core_y) * inv_py * g_c * (1.0 - gam_raw[s0:s1])

            inv_n = 1.0 / float(tot_n)
            reg_w = w_g.copy()
            reg_w[:, 0] = 0.0  # unregularized biases
            loss = tot_nll * inv_n + 0.5 * lam_slope * float(np.sum(reg_w * reg_w))
            grad_w = (da.T @ g_all) * inv_n + lam_slope * reg_w
            return float(loss), grad_w.ravel().astype(np.float64)

        x0 = self.W_gate.ravel().astype(np.float64, copy=True)
        res = scipy.optimize.minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-8.0, 8.0)] * 60,
            options={"maxiter": int(self.cfg.s5b_max_iter), "ftol": 1e-8, "gtol": 1e-6},
        )
        self.W_gate = np.ascontiguousarray(res.x.reshape(5, 12), dtype=np.float64)

        # Immediately release 160K dev cache before validation!
        del lp_s2b_f16, lp_acbl_f16, g_all, y_all, p_ind_y, has_ind
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # Disjoint dev_m5_val streaming check + fail-safe no-op guard
        val_comb, val_s2b, val_acbl = self._eval_stream_val_nll(dev_m5_val)
        best_single = min(val_s2b, val_acbl)
        if val_comb < best_single - 1e-6:
            self.fallback_mode = None
        else:
            self.fallback_mode = "s2b" if val_s2b <= val_acbl else "acbl"

        self.fit_diagnostics = {
            "n_params": 60,
            "dev_fit_tokens_used": int(tot_n),
            "lbfgs_nit": int(res.nit),
            "lbfgs_fun": float(res.fun),
            "val_nll_s2b": float(val_s2b),
            "val_nll_acbl": float(val_acbl),
            "val_nll_comb": float(val_comb),
            "fallback_mode": self.fallback_mode,
            "W_gate_bias": self.W_gate[:, 0].tolist(),
            "fit_secs": round(time.perf_counter() - t0, 2),
        }
        if tot_n >= 20_000:
            print(
                f"[s5_b] gated combiner fit ({tot_n:,} dev tok, nit={res.nit}): "
                f"val_nll s2b={val_s2b:.5f} acbl={val_acbl:.5f} comb={val_comb:.5f} "
                f"fallback={self.fallback_mode} ({time.perf_counter() - t0:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

    def predict_doc_probs_and_h(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_comb (N, V) fp32, h_acbl (N, d_out) fp32)` for reuse by `s5_c`."""
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.acbl.cfg.d_out), dtype=np.float32),
            )
        p_acbl, h_f32, ind_t, ind_p, ind_l = self.acbl.predict_doc_probs_and_h(arr)
        if self.fallback_mode == "acbl":
            return p_acbl, h_f32
        p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
        if self.fallback_mode == "s2b":
            return np.ascontiguousarray(p_s2b, dtype=np.float32), h_f32
        g_f = np.empty((n, 12), dtype=np.float64)
        _run_parallel_chunks(
            _compute_s5b_gate_features_range, n, p_s2b, p_acbl, ko, cl, ind_p, ind_l, g_f
        )
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_s5b_combiner_range, n, p_s2b, p_acbl, ind_t, ind_p, ind_l, g_f, self.W_gate, p_out
        )
        return p_out, h_f32

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p_out, _ = self.predict_doc_probs_and_h(doc_tokens)
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        self.s2b.reset_batch(batch_size)
        self.acbl.reset_batch(batch_size)

    def step_predict_batch_and_h(self, active_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        if b_act == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.acbl.cfg.d_out), dtype=np.float32),
            )
        p_acbl, h_f32, ind_t, ind_p, ind_l = self.acbl.step_predict_batch_and_h(idx)
        if self.fallback_mode == "acbl":
            return p_acbl, h_f32
        p_s2b, ko, cl = self.s2b.step_predict_components(idx.astype(np.int32))
        if self.fallback_mode == "s2b":
            return np.ascontiguousarray(p_s2b, dtype=np.float32), h_f32
        g_f = np.empty((b_act, 12), dtype=np.float64)
        _run_parallel_chunks(
            _compute_s5b_gate_features_range, b_act, p_s2b, p_acbl, ko, cl, ind_p, ind_l, g_f
        )
        p_out = np.empty((b_act, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_s5b_combiner_range, b_act, p_s2b, p_acbl, ind_t, ind_p, ind_l, g_f, self.W_gate, p_out
        )
        return p_out, h_f32

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p_out, _ = self.step_predict_batch_and_h(active_idx)
        return p_out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.s2b.step_observe_batch(idx.astype(np.int32), toks)
        self.acbl.step_observe_batch(idx, toks)


# ---------------------------------------------------------------------------
# ResidualOutputPolishPredictor (`s5_c_acbl_res_polish`, Strictly Convex 118,784-Param Adapter)
# ---------------------------------------------------------------------------

class ResidualOutputPolishPredictor:
    """Strictly convex `d_out^2 + V` output-space adapter (`s5_c_acbl_res_polish`, `tier="tier1"`).

    `logits = log(p_comb) + (h_t @ M_res.T) @ V_acbl.T + db`
    Solved by exact descending warm-started `L-BFGS-B` on `<= 256K` `dev_m5_fit` tokens with
    disjoint streaming `dev_m5_val` `(lam, eta)` selection and exact `eta = 0.0` no-op guard.
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        combiner: ContextGatedCombinerPredictor,
        cfg: Optional[ACBLConfig] = None,
        name: str = "s5_c_acbl_res_polish",
    ) -> None:
        self.combiner = combiner
        self.acbl = combiner.acbl
        self.cfg = cfg if cfg is not None else combiner.cfg
        self.name = name
        self._device = combiner._device
        self.device: str = combiner.device
        self.vocab_size: int = int(combiner.vocab_size)
        self.d_out: int = int(self.acbl.cfg.d_out)

        self.M_res: np.ndarray = np.zeros((self.d_out, self.d_out), dtype=np.float64)
        self.db: np.ndarray = np.zeros(self.vocab_size, dtype=np.float64)
        self.selected_eta: float = 0.0
        self.selected_lam: float = float(self.cfg.s5c_lambdas[0])
        self.is_noop: bool = True

        self._M_res_T_f32: Optional[torch.Tensor] = None
        self._M_res_T_f64: Optional[torch.Tensor] = None
        self._db_f32: Optional[torch.Tensor] = None
        self._db_f64: Optional[torch.Tensor] = None
        self.fit_diagnostics: dict[str, Any] = {}

    def _sync_adapter_tensors(self) -> None:
        mt = np.ascontiguousarray(self.M_res.T, dtype=np.float64)
        self._M_res_T_f64 = torch.from_numpy(mt).to(self._device, dtype=torch.float64).contiguous()
        self._M_res_T_f32 = self._M_res_T_f64.to(dtype=torch.float32).contiguous()
        self._db_f64 = torch.from_numpy(np.ascontiguousarray(self.db, dtype=np.float64)).to(
            self._device, dtype=torch.float64
        ).contiguous()
        self._db_f32 = self._db_f64.to(dtype=torch.float32).contiguous()

    def _apply_delta_chunk(self, p_comb: np.ndarray, h_f32: np.ndarray) -> np.ndarray:
        n = len(p_comb)
        if n == 0 or self.is_noop:
            return np.ascontiguousarray(p_comb, dtype=np.float32)
        dev = self._device
        use_f64 = use_f64_inference(dev)
        cr = int(self.cfg.det_chunk_rows)
        if use_f64:
            assert (
                self._M_res_T_f64 is not None
                and self._db_f64 is not None
                and self.acbl._V_out_t_f64 is not None
            )
            ht = torch.from_numpy(np.ascontiguousarray(h_f32, dtype=np.float64)).to(dev)
            u_t = det_mm(ht, self._M_res_T_f64, chunk_rows=cr)
            delta = (det_mm(u_t, self.acbl._V_out_t_f64, chunk_rows=cr) + self._db_f64[None, :]).cpu().numpy()
        else:
            assert (
                self._M_res_T_f32 is not None
                and self._db_f32 is not None
                and self.acbl._V_out_t_f32 is not None
            )
            ht = torch.from_numpy(np.ascontiguousarray(h_f32, dtype=np.float32)).to(dev)
            u_t = det_mm(ht, self._M_res_T_f32, chunk_rows=cr)
            delta = (det_mm(u_t, self.acbl._V_out_t_f32, chunk_rows=cr) + self._db_f32[None, :]).double().cpu().numpy()
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(_combine_log_p_plus_delta_range, n, p_comb, delta, p_out)
        return p_out

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del train_docs
        configure_determinism(self.cfg.seed + 701)
        t0 = time.perf_counter()
        self.vocab_size = int(vocab_size)
        dev_m5_fit, dev_m5_val = split_dev_docs(list(dev_docs), frac_fit=self.cfg.dev_fit_frac)

        # Cache whole-doc prefix of dev_m5_fit capped at <= s5c_max_dev_tokens (<= 256K -> 8.39 GB fp16!)
        max_toks = int(self.cfg.s5c_max_dev_tokens)
        chosen: list[np.ndarray] = []
        tot_n = 0
        for d in dev_m5_fit:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            if chosen and (tot_n + len(arr)) > max_toks:
                break
            chosen.append(arr)
            tot_n += len(arr)

        if tot_n == 0:
            self.is_noop = True
            return

        v = self.vocab_size
        d_out = self.d_out
        lp_comb_f16 = np.empty((tot_n, v), dtype=np.float16)
        h_all_f32 = np.empty((tot_n, d_out), dtype=np.float32)
        y_all = np.empty(tot_n, dtype=np.int64)

        pos = 0
        for arr in chosen:
            ln = len(arr)
            p_c, h_c = self.combiner.predict_doc_probs_and_h(arr)
            lp_comb_f16[pos : pos + ln] = np.log(np.maximum(p_c, 1e-30)).astype(np.float16)
            h_all_f32[pos : pos + ln] = h_c
            y_all[pos : pos + ln] = arr.astype(np.int64)
            pos += ln

        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        chunk = int(self.cfg.gpu_chunk_tokens)
        v_acbl_t = torch.from_numpy(np.ascontiguousarray(self.acbl.V_out)).to(dev, dtype=tdtype)
        v_acbl_T = v_acbl_t.t().contiguous()
        nm = d_out * d_out

        # 1. Solve all lambda candidates on `dev_m5_fit` first (3 candidates = ~2.8 MB total!)
        lams_desc = sorted([float(x) for x in self.cfg.s5c_lambdas], reverse=True)
        x_warm = np.zeros(nm + v, dtype=np.float64)
        solved_cands: list[tuple[float, int, np.ndarray, np.ndarray]] = []

        for lam in lams_desc:
            def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
                m_np = x_flat[:nm].reshape(d_out, d_out)
                db_np = x_flat[nm:]
                m_T_t = torch.from_numpy(np.ascontiguousarray(m_np.T)).to(dev, dtype=tdtype)
                db_t = torch.from_numpy(np.ascontiguousarray(db_np)).to(dev, dtype=tdtype)
                g_m = torch.zeros((d_out, d_out), dtype=torch.float64, device=dev)
                g_db = torch.zeros((v,), dtype=torch.float64, device=dev)
                tot_nll = 0.0

                for s0 in range(0, tot_n, chunk):
                    s1 = min(tot_n, s0 + chunk)
                    mc = s1 - s0
                    lp_c = torch.from_numpy(lp_comb_f16[s0:s1]).to(dev, dtype=tdtype)
                    h_c = torch.from_numpy(h_all_f32[s0:s1]).to(dev, dtype=tdtype)
                    y_c = torch.from_numpy(y_all[s0:s1]).to(dev, dtype=torch.long)
                    rows_c = torch.arange(mc, device=dev)

                    logits = lp_c + ((h_c @ m_T_t) @ v_acbl_T) + db_t[None, :]
                    log_p = F.log_softmax(logits, dim=-1)
                    tot_nll -= float(log_p[rows_c, y_c].double().sum().item())
                    e_c = log_p.exp_()
                    e_c[rows_c, y_c] -= 1.0
                    g_db += e_c.double().sum(dim=0)
                    g_u = e_c @ v_acbl_t  # (mc, d_out)
                    g_m += (g_u.t() @ h_c).double()
                    del logits, e_c, g_u

                inv_n = 1.0 / float(tot_n)
                loss = tot_nll * inv_n + 0.5 * lam * float(np.dot(x_flat, x_flat))
                gm_np = g_m.cpu().numpy() * inv_n + lam * m_np
                gdb_np = g_db.cpu().numpy() * inv_n + lam * db_np
                return float(loss), np.concatenate([gm_np.ravel(), gdb_np]).astype(np.float64)

            res = scipy.optimize.minimize(
                _obj,
                x_warm,
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": int(self.cfg.s5c_max_iter),
                    "maxcor": int(self.cfg.lbfgs_maxcor),
                    "ftol": 1e-7,
                    "gtol": 1e-5,
                },
            )
            x_warm = np.ascontiguousarray(res.x, dtype=np.float64).copy()
            cand_m = x_warm[:nm].reshape(d_out, d_out).copy()
            cand_db = x_warm[nm:].copy()
            solved_cands.append((lam, int(res.nit), cand_m, cand_db))

        # Immediately release 256K `dev_m5_fit` cache BEFORE streaming `dev_m5_val`!
        del lp_comb_f16, h_all_f32, y_all, v_acbl_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # 2. ONE single chunked streaming pass over disjoint `dev_m5_val` (`<= 2,048`-tok chunks, < 1 GB VRAM!)
        eta_grid = [float(e) for e in self.cfg.s5c_eta_grid]
        n_cands = len(solved_cands)
        mt_tensors = [
            torch.from_numpy(np.ascontiguousarray(cm.T)).to(dev, dtype=tdtype)
            for (_, _, cm, _) in solved_cands
        ]
        db_tensors = [
            torch.from_numpy(np.ascontiguousarray(cdb)).to(dev, dtype=tdtype)
            for (_, _, _, cdb) in solved_cands
        ]
        base_nll_sum = 0.0
        cand_nll_sums = [[0.0 for _ in eta_grid] for _ in range(n_cands)]
        tot_v = 0
        val_chunk = min(2048, chunk)

        for d in dev_m5_val:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            p_c, h_c = self.combiner.predict_doc_probs_and_h(arr)
            for s0 in range(0, ln, val_chunk):
                s1 = min(ln, s0 + val_chunk)
                mc = s1 - s0
                lp_c = torch.log(
                    torch.clamp(torch.from_numpy(p_c[s0:s1]).to(dev, dtype=tdtype), min=1e-30)
                )
                ht = torch.from_numpy(h_c[s0:s1]).to(dev, dtype=tdtype)
                yc = torch.from_numpy(arr[s0:s1].astype(np.int64)).to(dev)
                rows = torch.arange(mc, device=dev)

                base_chunk_nll = -float(F.log_softmax(lp_c, dim=-1)[rows, yc].double().sum().item())
                base_nll_sum += base_chunk_nll

                for ci in range(n_cands):
                    delta = (ht @ mt_tensors[ci]) @ v_acbl_T + db_tensors[ci][None, :]
                    for ei, eta_f in enumerate(eta_grid):
                        if eta_f == 0.0:
                            cand_nll_sums[ci][ei] += base_chunk_nll
                        else:
                            lg = lp_c + eta_f * delta
                            cand_nll_sums[ci][ei] -= float(
                                F.log_softmax(lg, dim=-1)[rows, yc].double().sum().item()
                            )
                            del lg
                    del delta
                del lp_c, ht, yc, rows
            del p_c, h_c
            tot_v += ln

        del mt_tensors, db_tensors, v_acbl_T
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        inv_v = 1.0 / float(max(tot_v, 1))
        base_val_nll = base_nll_sum * inv_v
        best_val_nll = base_val_nll
        best_eta = 0.0
        best_lam = float(self.cfg.s5c_lambdas[0])
        best_m = np.zeros((d_out, d_out), dtype=np.float64)
        best_db = np.zeros(v, dtype=np.float64)
        cand_logs: list[dict[str, Any]] = []

        for ci, (lam, nit, cand_m, cand_db) in enumerate(solved_cands):
            val_grid = [s * inv_v for s in cand_nll_sums[ci]]
            best_i = int(np.argmin(val_grid))
            cand_logs.append(
                {
                    "lam": lam,
                    "nit": int(nit),
                    "best_eta": float(eta_grid[best_i]),
                    "best_val_nll": float(val_grid[best_i]),
                }
            )
            if val_grid[best_i] < best_val_nll - 1e-6:
                best_val_nll = float(val_grid[best_i])
                best_eta = float(eta_grid[best_i])
                best_lam = lam
                best_m = cand_m.copy()
                best_db = cand_db.copy()

        self.selected_eta = best_eta
        self.selected_lam = best_lam
        self.is_noop = best_eta == 0.0
        self.M_res = np.ascontiguousarray(best_eta * best_m, dtype=np.float64)
        self.db = np.ascontiguousarray(best_eta * best_db, dtype=np.float64)
        self._sync_adapter_tensors()

        self.fit_diagnostics = {
            "n_params": int(nm + v),
            "dev_fit_tokens_used": int(tot_n),
            "base_val_nll": float(base_val_nll),
            "best_val_nll": float(best_val_nll),
            "selected_lam": float(best_lam),
            "selected_eta": float(best_eta),
            "is_noop": bool(self.is_noop),
            "candidates": cand_logs,
            "fit_secs": round(time.perf_counter() - t0, 2),
        }
        if tot_n >= 20_000:
            print(
                f"[s5_c] convex adapter fit ({tot_n:,} dev tok): "
                f"val_nll {base_val_nll:.5f} -> {best_val_nll:.5f} (lam={best_lam:.1e}, eta={best_eta:.2f}, "
                f"noop={self.is_noop}, {time.perf_counter() - t0:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        if self.is_noop:
            return self.combiner.predict_doc_probs(doc_tokens)
        p_comb, h_f32 = self.combiner.predict_doc_probs_and_h(doc_tokens)
        n = len(p_comb)
        if n == 0:
            return p_comb
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        blk = max(int(self.cfg.det_chunk_rows) * 16, 1024)
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            out[s0:s1] = self._apply_delta_chunk(p_comb[s0:s1], h_f32[s0:s1])
        return out

    def reset_batch(self, batch_size: int) -> None:
        self.combiner.reset_batch(batch_size)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        if self.is_noop:
            return self.combiner.step_predict_batch(active_idx)
        p_comb, h_f32 = self.combiner.step_predict_batch_and_h(active_idx)
        return self._apply_delta_chunk(p_comb, h_f32)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self.combiner.step_observe_batch(active_idx, tokens)
