"""Step 6A: `ACBL v2` (Constituent-Shared Alternating Convex Bilinear-State LM) + 4-Expert MW-Aware Combiner + Convex Output Polish.

Implements the locked Step 6A contract:
Strictly `tier="tier1"` (ZERO neural networks, ZERO hidden nonlinear activations, ZERO backpropagation,
ZERO SGD/Adam, ZERO `index_add_`/`scatter_add_`):
1. `ACBLv2Predictor` (`s6_a_acbl_v2_stand`, `d_out=384`, `Z_DIM_V2=56`, `W=512` dual-band induction):
   - Strictly linear shared constituent-piece factors (`>= 2` BPE tokens -> zero singleton collinearity):
       `V_eff = V_tok + V_first[sf] + V_last[sl]`
       `U_eff = U_tok + U_first[sf] + U_last[sl]`
       `Q_eff = Q_tok + Q_last[sl]`
     with exact summed-frequency Jacobi preconditioning across ALL 4 strictly convex blocks
     (`V+b` incl. `V_first, V_last`, `Ops`, `Q` incl. `Q_last`, `U` incl. `U_first, U_last`).
   - Zero-stall GPU contiguous-slice `Block U`, single-sync `tot_nll_gpu`, Stage 6B `539 MB`
     streaming attention fallback (`corpus.n_tokens > max_attn_cache_tokens`), and folded
     `(U_eff, Q_eff, V_eff)` for zero-overhead `0.0` ULP eval.
2. `ContextGatedV2CombinerPredictor` (`s6_b_acbl_v2_gated`, `11 x 24 = 264` params):
   - Smooth `L-BFGS-B` meta-combiner over `(p_s2b, p_acbl, p_wkn, p_ind)` with separate strictly
     positive `softplus` PoE exponents for single vs multi-word candidates, explicit
     `kn >= 4` shield, delimiter/boundary indicators, L2 `1e-4` on `W[:, 1:]`, GPU-chunked H2D
     (`< 2 GiB` VRAM), exact `t=0,1` renorm (`gamma_ind = 0` when `ind_lens == 0`), and disjoint
     `dev_m5_val` no-op guard (`val_nll < min(s2b, acbl, wkn)`).
3. `ResidualOutputPolishV2Predictor` (`s6_c_acbl_v2_polish`, strictly convex `~168K` params):
   - `logits = log(p_comb) + (h_t @ M_res.T) @ V_eff.T + db_tok + db_first[sf] + db_last[sl]`
   - Descending warm-started `L-BFGS-B` over `s6c_lambdas = (0.3, 0.1, 0.03, 0.01)` on `<= 320K`
     `dev_m5_fit` tokens (immediately freed), followed by one single `<= 2,048`-tok chunked
     streaming pass over `dev_m5_val` selecting `(lam, eta)` with exact `eta = 0.0` no-op guard.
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

from .acbl import (
    _build_batch_lag_ids_numba,
    _build_doc_batches,
    _build_h_eval_rows_range,
    _combine_log_p_plus_delta_range,
    _det_slice,
    _extract_lagged_bilin_states,
    _eye_rect,
)
from .acbl_features import (
    N_STATE_CHANNELS,
    accumulate_state_adjoints_f64,
    compute_doc_batch_states_f32,
    compute_doc_batch_states_f64,
    scatter_batch_grad_csr_f64,
)
from .acbl_v2_features import (
    ATTN_DK,
    ATTN_TOPK,
    ATTN_W1,
    ATTN_W2,
    Z_DIM_V2,
    ACBLv2StreamState,
    FlatCorpusV2,
    VocabSyntaxTablesV2,
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    compute_corpus_attn_v2_cache_f16,
    compute_doc_batch_attn_v2_f32,
    extract_doc_eval_features_v2_f64,
)
from .dasan import _canonical_sign_np, configure_determinism, det_mm, use_f64_inference
from .oof_logitboost import _rss_gb, _run_parallel_chunks
from .residual_maxent import split_dev_docs
from .sparse_skip import CompositionalSparsePredictor
from .word_boundary_kn import (
    VocabPieceMap,
    WordBoundaryKNPredictor,
    build_vocab_piece_map,
)


# ---------------------------------------------------------------------------
# Configuration ( + Exact L4 ~23.5 CU Budget)
# ---------------------------------------------------------------------------

@dataclass
class ACBLv2Config:
    # Model dimensions (D = d_add + d_bilin + d_attn = 384 full / 44 smoke)
    d_u: int = 224
    d_add: int = 224
    d_bilin: int = 96
    d_attn: int = 64
    z_dim: int = Z_DIM_V2
    n_lags: int = 8
    n_bilin_lags: int = 5
    w1: int = ATTN_W1
    w2: int = ATTN_W2
    d_k: int = ATTN_DK
    top_k: int = ATTN_TOPK
    rep_window: int = 128

    # 4-Block Alternating Convex Schedule (1 half + 3 full = ~23.5 CU on L4)
    n_sweeps: int = 4
    half_corpus_sweeps: int = 1
    sweep0_v_maxiter: int = 20
    half_maxiters: tuple[int, int, int, int] = (14, 12, 14, 18)   # (Ops, Q, U, V)
    full_maxiters: tuple[int, int, int, int] = (10, 8, 10, 14)    # (Ops, Q, U, V)
    final_v_polish_maxiter: int = 12
    lbfgs_maxcor: int = 10
    lbfgs_gtol: float = 1e-9
    lbfgs_ftol: float = 1e-10
    use_jacobi_precond: bool = True

    # Regularization (lam_u=lam_q=2e-7; lam_v=1e-6)
    lam_v: float = 1e-6
    lam_u: float = 2e-7
    lam_q: float = 2e-7
    lam_ops: float = 1e-6
    lam_b: float = 1e-8
    polish_lam_v_grid: tuple[float, ...] = (3e-6, 1e-6, 5e-7)

    # Streaming & Stage 6B 539 MB Scale-Readiness Budgets
    max_attn_cache_tokens: int = 15_000_000
    doc_batch_tokens: int = 65_536
    gpu_chunk_tokens: int = 8_192
    det_chunk_rows: int = 64

    # Stage 6b (4-Expert MW-Aware Combiner) & Stage 6c (Convex Output Polish)
    s6b_max_dev_tokens: int = 160_000
    s6c_max_dev_tokens: int = 320_000
    s6b_max_iter: int = 60
    s6c_max_iter: int = 25
    s6c_lambdas: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01)
    s6c_eta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    dev_eval_max_tokens: int = 131_072
    dev_fit_frac: float = 0.8
    wkn_max_order: int = 5

    seed: int = 20261127
    device: str = "cpu"

    @property
    def d_out(self) -> int:
        return int(self.d_add) + int(self.d_bilin) + int(self.d_attn)

    @property
    def max_lag(self) -> int:
        return max(int(self.n_lags), 1 + int(self.n_bilin_lags))

    @classmethod
    def smoke(cls, device: str = "cpu") -> "ACBLv2Config":
        return cls(
            d_u=24,
            d_add=24,
            d_bilin=12,
            d_attn=8,
            z_dim=Z_DIM_V2,
            n_lags=4,
            n_bilin_lags=3,
            w1=12,
            w2=24,
            d_k=8,
            top_k=6,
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
            polish_lam_v_grid=(1e-4, 1e-5),
            max_attn_cache_tokens=15_000_000,
            doc_batch_tokens=4_096,
            gpu_chunk_tokens=1_024,
            det_chunk_rows=16,
            s6b_max_dev_tokens=8_192,
            s6c_max_dev_tokens=8_192,
            s6b_max_iter=25,
            s6c_max_iter=10,
            s6c_lambdas=(0.1, 0.01),
            s6c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=8_192,
            dev_fit_frac=0.8,
            wkn_max_order=4,
            seed=20261127,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "ACBLv2Config":
        return cls(
            d_u=224,
            d_add=224,
            d_bilin=96,
            d_attn=64,
            z_dim=Z_DIM_V2,
            n_lags=8,
            n_bilin_lags=5,
            w1=128,
            w2=512,
            d_k=64,
            top_k=32,
            rep_window=128,
            n_sweeps=4,
            half_corpus_sweeps=1,
            sweep0_v_maxiter=20,
            half_maxiters=(14, 12, 14, 18),
            full_maxiters=(10, 8, 10, 14),
            final_v_polish_maxiter=12,
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-9,
            lbfgs_ftol=1e-10,
            use_jacobi_precond=True,
            lam_v=1e-6,
            lam_u=2e-7,
            lam_q=2e-7,
            lam_ops=1e-6,
            lam_b=1e-8,
            polish_lam_v_grid=(3e-6, 1e-6, 5e-7),
            max_attn_cache_tokens=15_000_000,
            doc_batch_tokens=65_536,
            gpu_chunk_tokens=8_192,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            s6b_max_dev_tokens=160_000,
            s6c_max_dev_tokens=320_000,
            s6b_max_iter=60,
            s6c_max_iter=25,
            s6c_lambdas=(0.3, 0.1, 0.03, 0.01),
            s6c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=131_072,
            dev_fit_frac=0.8,
            wkn_max_order=5,
            seed=20261127,
            device=device,
        )


# ---------------------------------------------------------------------------
# Deterministic Numba Constituent Adjoints & 24-Dim Combiner Kernels (0.0 ULP)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _gather_piece_grad_2d_f64(
    g_tok_eff: np.ndarray,  # (V, d) fp64
    piece_id: np.ndarray,   # (V,) int32, -1 or 0..n_p-1
    n_pieces: int,
) -> np.ndarray:
    """Deterministic ascending-vocab constituent-piece gradient accumulation (`0` scatter ops)."""
    v = piece_id.shape[0]
    d = g_tok_eff.shape[1]
    out = np.zeros((n_pieces, d), dtype=np.float64)
    for w in range(v):
        pid = int(piece_id[w])
        if pid >= 0:
            for j in range(d):
                out[pid, j] += g_tok_eff[w, j]
    return out


@numba.njit(nogil=True, cache=False)
def _gather_piece_grad_1d_f64(
    g_vec: np.ndarray,      # (V,) fp64
    piece_id: np.ndarray,   # (V,) int32
    n_pieces: int,
) -> np.ndarray:
    """Deterministic ascending-vocab 1D constituent-piece gradient accumulation."""
    out = np.zeros(n_pieces, dtype=np.float64)
    for w in range(piece_id.shape[0]):
        pid = int(piece_id[w])
        if pid >= 0:
            out[pid] += g_vec[w]
    return out


@numba.njit(nogil=True, cache=False)
def _fold_piece_factors_2d_f64(
    tok_mat: np.ndarray,    # (V or V+1, d) fp64
    first_mat: np.ndarray,  # (n_sf, d) fp64
    last_mat: np.ndarray,   # (n_sl, d) fp64
    sf_id: np.ndarray,      # (V,) int32
    sl_id: np.ndarray,      # (V,) int32
    use_first: bool,
    use_last: bool,
) -> np.ndarray:
    """Fold linear constituent factors into effective `(V or V+1, d)` matrix."""
    out = tok_mat.copy()
    v = sf_id.shape[0]
    d = tok_mat.shape[1]
    if use_first and first_mat.shape[0] > 0:
        for w in range(v):
            pid = int(sf_id[w])
            if pid >= 0:
                for j in range(d):
                    out[w, j] += first_mat[pid, j]
    if use_last and last_mat.shape[0] > 0:
        for w in range(v):
            pid = int(sl_id[w])
            if pid >= 0:
                for j in range(d):
                    out[w, j] += last_mat[pid, j]
    return out


@numba.njit(nogil=True, cache=False)
def _fold_piece_bias_1d_f64(
    db_tok: np.ndarray,     # (V,) fp64
    db_first: np.ndarray,   # (n_sf,) fp64
    db_last: np.ndarray,    # (n_sl,) fp64
    sf_id: np.ndarray,      # (V,) int32
    sl_id: np.ndarray,      # (V,) int32
) -> np.ndarray:
    out = db_tok.copy()
    v = sf_id.shape[0]
    n_sf = db_first.shape[0]
    n_sl = db_last.shape[0]
    for w in range(v):
        if n_sf > 0:
            pf = int(sf_id[w])
            if pf >= 0:
                out[w] += db_first[pf]
        if n_sl > 0:
            pl = int(sl_id[w])
            if pl >= 0:
                out[w] += db_last[pl]
    return out


@numba.njit(nogil=True, cache=False)
def _scan_doc_ctx_flags_f64(
    doc_tokens: np.ndarray,         # (T,) int32
    tok_delta_quote: np.ndarray,    # (V,) int8 (count of '"' mod 2)
    tok_delta_paren: np.ndarray,    # (V,) int8 (count('(') - count(')'))
    tok_has_nl: np.ndarray,         # (V,) uint8
    tok_is_heading: np.ndarray,     # (V,) uint8
    tok_is_sent_end: np.ndarray,    # (V,) uint8
    tok_is_mw: np.ndarray,          # (V,) uint8
    tok_ends_space: np.ndarray,     # (V,) uint8
) -> np.ndarray:
    """Strictly causal CPU `fp64` 6-dim delimiter/boundary context flags `(T, 6)` matching stream step-by-step."""
    n = doc_tokens.shape[0]
    out = np.empty((n, 6), dtype=np.float64)
    q_open = 0
    p_depth = 0
    in_head = 0
    prev_mw = 0
    sent_start = 1
    prev_sp = 0
    for t in range(n):
        out[t, 0] = 1.0 if q_open != 0 else 0.0
        pd_scaled = 0.5 * float(p_depth)
        if pd_scaled > 2.0:
            pd_scaled = 2.0
        out[t, 1] = pd_scaled
        out[t, 2] = 1.0 if in_head != 0 else 0.0
        out[t, 3] = 1.0 if prev_mw != 0 else 0.0
        out[t, 4] = 1.0 if sent_start != 0 else 0.0
        out[t, 5] = 1.0 if prev_sp != 0 else 0.0

        w = int(doc_tokens[t])
        q_open = (q_open + int(tok_delta_quote[w])) & 1
        p_depth += int(tok_delta_paren[w])
        if p_depth < 0:
            p_depth = 0
        if tok_has_nl[w] != 0:
            in_head = 0
            q_open = 0
            p_depth = 0
        if tok_is_heading[w] != 0:
            in_head = 1
        prev_mw = int(tok_is_mw[w])
        sent_start = 1 if tok_is_sent_end[w] != 0 else 0
        prev_sp = int(tok_ends_space[w])
    return out


@numba.njit(nogil=True, cache=False)
def _compute_s6b_gate_features_range(
    lo: int,
    hi: int,
    p_s2b: np.ndarray,          # (N, V) fp32
    p_acbl: np.ndarray,         # (N, V) fp32
    p_wkn: np.ndarray,          # (N, V) fp32
    kn_order: np.ndarray,       # (N,) int8
    cache_len: np.ndarray,      # (N,) int16
    ind_top1_h1: np.ndarray,    # (N,) fp64
    ind_top1_h2: np.ndarray,    # (N,) fp64
    ctx_flags: np.ndarray,      # (N, 6) fp64
    out_g: np.ndarray,          # (N, 24) fp64
) -> None:
    """Build exact 24 clipped CPU `fp64` confidence + syntax/MW gate features (`0.0` ULP doc == stream!)."""
    v = p_s2b.shape[1]
    for i in range(lo, hi):
        h_s2b = 0.0
        mx_s2b = 0.0
        h_acbl = 0.0
        mx_acbl = 0.0
        h_wkn = 0.0
        mx_wkn = 0.0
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

            pw = float(p_wkn[i, w])
            if pw > 1e-30:
                h_wkn -= pw * math.log(pw)
            if pw > mx_wkn:
                mx_wkn = pw

        ko = int(kn_order[i])
        out_g[i, 0] = 1.0
        out_g[i, 1] = 1.0 if ko <= 0 else 0.0
        out_g[i, 2] = 1.0 if ko == 1 else 0.0
        out_g[i, 3] = 1.0 if ko == 2 else 0.0
        out_g[i, 4] = 1.0 if ko == 3 else 0.0
        out_g[i, 5] = 1.0 if ko >= 4 else 0.0

        hs = h_s2b * 0.1
        ha = h_acbl * 0.1
        hw = h_wkn * 0.1
        out_g[i, 6] = 1.5 if hs > 1.5 else (0.0 if hs < 0.0 else hs)
        out_g[i, 7] = mx_s2b
        out_g[i, 8] = 1.5 if ha > 1.5 else (0.0 if ha < 0.0 else ha)
        out_g[i, 9] = mx_acbl
        out_g[i, 10] = 1.5 if hw > 1.5 else (0.0 if hw < 0.0 else hw)
        out_g[i, 11] = mx_wkn
        out_g[i, 12] = 1.0 if mx_s2b > 0.5 else 0.0

        dha = hs - ha
        if dha > 1.0:
            dha = 1.0
        elif dha < -1.0:
            dha = -1.0
        out_g[i, 13] = dha

        dhw = hs - hw
        if dhw > 1.0:
            dhw = 1.0
        elif dhw < -1.0:
            dhw = -1.0
        out_g[i, 14] = dhw

        cl = int(cache_len[i])
        cl_f = math.log1p(float(cl if cl > 0 else 0)) / 7.0
        out_g[i, 15] = 2.0 if cl_f > 2.0 else cl_f

        t1 = float(ind_top1_h1[i])
        out_g[i, 16] = 1.0 if t1 > 1.0 else (0.0 if t1 < 0.0 else t1)
        t2 = float(ind_top1_h2[i])
        out_g[i, 17] = 1.0 if t2 > 1.0 else (0.0 if t2 < 0.0 else t2)

        for k in range(6):
            out_g[i, 18 + k] = ctx_flags[i, k]


@numba.njit(nogil=True, cache=False)
def _softplus_f64(x: float) -> float:
    return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))


@numba.njit(nogil=True, cache=False)
def _sigmoid_f64(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@numba.njit(nogil=True, cache=False)
def _apply_s6b_combiner_range(
    lo: int,
    hi: int,
    p_s2b: np.ndarray,          # (N, V) fp32
    p_acbl: np.ndarray,         # (N, V) fp32
    p_wkn: np.ndarray,          # (N, V) fp32
    is_mw: np.ndarray,          # (V,) uint8
    ind_toks: np.ndarray,       # (N, 2*top_k) int32
    ind_probs: np.ndarray,      # (N, 2*top_k) fp64
    ind_lens: np.ndarray,       # (N,) int32
    g_feats: np.ndarray,        # (N, 24) fp64
    w_gate: np.ndarray,         # (11, 24) fp64
    out_p32: np.ndarray,        # (N, V) fp32
) -> None:
    """Row-independent CPU `fp64` 4-expert MW-aware PoE + 3-way LinMix + Soft-Induction (`0.0` ULP!)."""
    v = p_s2b.shape[1]
    buf = np.empty(v, dtype=np.float64)
    a = np.empty(11, dtype=np.float64)
    for i in range(lo, hi):
        for r in range(11):
            acc = 0.0
            for j in range(24):
                acc += w_gate[r, j] * g_feats[i, j]
            a[r] = acc

        # Strictly positive separate PoE exponents for single vs multi-word candidates
        bs_s = _softplus_f64(a[0])
        ba_s = _softplus_f64(a[1])
        bw_s = _softplus_f64(a[2])
        bs_m = _softplus_f64(a[3])
        ba_m = _softplus_f64(a[4])
        bw_m = _softplus_f64(a[5])
        b_mw = a[6]

        m_mix = _sigmoid_f64(a[7])
        # 3-way linear mixture softmax([0.0, a[8], a[9]])
        mx_pi = 0.0
        if a[8] > mx_pi:
            mx_pi = a[8]
        if a[9] > mx_pi:
            mx_pi = a[9]
        e0 = math.exp(0.0 - mx_pi)
        e1 = math.exp(a[8] - mx_pi)
        e2 = math.exp(a[9] - mx_pi)
        inv_ep = 1.0 / (e0 + e1 + e2)
        pi_s = e0 * inv_ep
        pi_a = e1 * inv_ep
        pi_w = e2 * inv_ep

        il = int(ind_lens[i])
        gamma_i = 0.5 * _sigmoid_f64(a[10]) if il > 0 else 0.0

        mx = -1e300
        for w in range(v):
            ps = float(p_s2b[i, w])
            pa = float(p_acbl[i, w])
            pw = float(p_wkn[i, w])
            ls = math.log(ps if ps > 1e-30 else 1e-30)
            la = math.log(pa if pa > 1e-30 else 1e-30)
            lw = math.log(pw if pw > 1e-30 else 1e-30)
            if is_mw[w] != 0:
                lg = bs_m * ls + ba_m * la + bw_m * lw + b_mw
            else:
                lg = bs_s * ls + ba_s * la + bw_s * lw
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
        one_m_gam = 1.0 - gamma_i
        for w in range(v):
            p_poe = buf[w] * inv_se
            ps = float(p_s2b[i, w])
            pa = float(p_acbl[i, w])
            pw = float(p_wkn[i, w])
            p_lin = pi_s * ps + pi_a * pa + pi_w * pw
            buf[w] = one_m_gam * (one_m_mix * p_poe + m_mix * p_lin)

        if il > 0 and gamma_i > 0.0:
            ind_sum = 0.0
            for j in range(il):
                ind_sum += ind_probs[i, j]
            if ind_sum > 1e-30:
                scale_ind = gamma_i / ind_sum
                for j in range(il):
                    tok = int(ind_toks[i, j])
                    if 0 <= tok < v:
                        buf[tok] += scale_ind * ind_probs[i, j]

        tot = 0.0
        for w in range(v):
            pv = buf[w] if buf[w] > 1e-30 else 1e-30
            buf[w] = pv
            tot += pv
        inv_tot = 1.0 / tot
        for w in range(v):
            out_p32[i, w] = np.float32(buf[w] * inv_tot)


# ---------------------------------------------------------------------------
# ACBLv2Predictor (`s6_a_acbl_v2_stand`, Strictly Tier 1, Constituent-Shared)
# ---------------------------------------------------------------------------

class ACBLv2Predictor:
    """Alternating Convex Bilinear-State LM v2 (`s6_a_acbl_v2_stand`, `tier="tier1"`).

    Extends Step 5 `ACBL` with:
    - Strictly linear shared constituent-piece factors (`V_first, V_last, U_first, U_last, Q_last`)
      folded into `(V_eff, U_eff, Q_eff)` for zero inference overhead and exact block convexity.
    - Exact summed-frequency diagonal Jacobi preconditioning on ALL 4 blocks.
    - `Z_DIM_V2 = 56` CPU `fp64` syntax/agreement features + `W = 512, d_k = 64, top_k = 32`
      dual-band deterministic induction (with streaming fallback for Stage 6B 539 MB).
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: Optional[ACBLv2Config] = None,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
        name: str = "s6_a_acbl_v2_stand",
    ) -> None:
        self.cfg = cfg if cfg is not None else ACBLv2Config()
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
        self.tables: Optional[VocabSyntaxTablesV2] = None
        self.piece_map: Optional[VocabPieceMap] = None
        self.sf_id: np.ndarray = np.empty(0, dtype=np.int32)
        self.sl_id: np.ndarray = np.empty(0, dtype=np.int32)
        self.n_sf: int = 0
        self.n_sl: int = 0

        # Canonical CPU fp64 factorized parameters
        self.V_tok: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V, d_out)
        self.V_first: np.ndarray = np.empty((0, 0), dtype=np.float64)   # (n_sf, d_out)
        self.V_last: np.ndarray = np.empty((0, 0), dtype=np.float64)    # (n_sl, d_out)
        self.b: np.ndarray = np.empty(0, dtype=np.float64)              # (V,)

        self.U_tok: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V+1, d_u)
        self.U_first: np.ndarray = np.empty((0, 0), dtype=np.float64)   # (n_sf, d_u)
        self.U_last: np.ndarray = np.empty((0, 0), dtype=np.float64)    # (n_sl, d_u)
        self.U_attn: np.ndarray = np.empty((0, 0), dtype=np.float64)    # (V+1, d_u) frozen snapshot

        self.Q_tok: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V+1, d_bilin)
        self.Q_last: np.ndarray = np.empty((0, 0), dtype=np.float64)    # (n_sl, d_bilin)

        self.C: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (n_lags, d_u, d_add)
        self.M: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (6, d_u, d_add)
        self.W_z: np.ndarray = np.empty((0, 0), dtype=np.float64)       # (z_dim, d_add)
        self.B: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (n_bilin_lags, d_u, d_bilin)
        self.N: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (3, d_u, d_bilin)
        self.G_z: np.ndarray = np.empty((0, 0), dtype=np.float64)       # (z_dim, d_bilin)
        self.A: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)      # (2, d_u, d_attn)

        # Folded effective CPU fp64 matrices (zero-overhead eval!) + device readout views
        self.V_eff: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V, d_out)
        self.U_eff: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V+1, d_u)
        self.Q_eff: np.ndarray = np.empty((0, 0), dtype=np.float64)     # (V+1, d_bilin)
        self._V_out_t_f32: Optional[torch.Tensor] = None
        self._V_out_t_f64: Optional[torch.Tensor] = None
        self._b_t_f32: Optional[torch.Tensor] = None
        self._b_t_f64: Optional[torch.Tensor] = None

        # Temporary fit caches (freed via release_fit_caches)
        self._fit_corpus_full: Optional[FlatCorpusV2] = None
        self._fit_attn_full: Optional[np.ndarray] = None
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

        # Streaming state
        self._stream_state: Optional[ACBLv2StreamState] = None
        self._stream_hist: Optional[np.ndarray] = None
        self._stream_pos: Optional[np.ndarray] = None

    def release_fit_caches(self) -> None:
        """Free all temporary `fit_docs` corpus & attention caches (leaves only compact weights!)."""
        self._fit_corpus_full = None
        self._fit_attn_full = None
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    def _fold_v_eff(
        self,
        v_tok: Optional[np.ndarray] = None,
        v_first: Optional[np.ndarray] = None,
        v_last: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        vt = self.V_tok if v_tok is None else v_tok
        vf = self.V_first if v_first is None else v_first
        vl = self.V_last if v_last is None else v_last
        return _fold_piece_factors_2d_f64(vt, vf, vl, self.sf_id, self.sl_id, True, True)

    def _fold_u_eff(
        self,
        u_tok: Optional[np.ndarray] = None,
        u_first: Optional[np.ndarray] = None,
        u_last: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ut = self.U_tok if u_tok is None else u_tok
        uf = self.U_first if u_first is None else u_first
        ul = self.U_last if u_last is None else u_last
        return _fold_piece_factors_2d_f64(ut, uf, ul, self.sf_id, self.sl_id, True, True)

    def _fold_q_eff(
        self,
        q_tok: Optional[np.ndarray] = None,
        q_last: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        qt = self.Q_tok if q_tok is None else q_tok
        ql = self.Q_last if q_last is None else q_last
        empty_f = np.empty((0, qt.shape[1]), dtype=np.float64)
        return _fold_piece_factors_2d_f64(qt, empty_f, ql, self.sf_id, self.sl_id, False, True)

    def _sync_readout_tensors(self) -> None:
        self.V_eff = self._fold_v_eff()
        self.U_eff = self._fold_u_eff()
        self.Q_eff = self._fold_q_eff()
        vt = np.ascontiguousarray(self.V_eff.T, dtype=np.float64)
        self._V_out_t_f64 = torch.from_numpy(vt).to(self._device, dtype=torch.float64).contiguous()
        self._V_out_t_f32 = self._V_out_t_f64.to(dtype=torch.float32).contiguous()
        self._b_t_f64 = torch.from_numpy(np.ascontiguousarray(self.b, dtype=np.float64)).to(
            self._device, dtype=torch.float64
        ).contiguous()
        self._b_t_f32 = self._b_t_f64.to(dtype=torch.float32).contiguous()

    # ---- Pack / Unpack helpers for all 4 convex blocks ----

    def _pack_v(self) -> np.ndarray:
        return np.concatenate(
            [self.V_tok.ravel(), self.V_first.ravel(), self.V_last.ravel(), self.b]
        ).astype(np.float64, copy=True)

    def _unpack_v(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v = self.vocab_size
        d_out = self.cfg.d_out
        o = 0
        sz = v * d_out
        vt = x_flat[o : o + sz].reshape(v, d_out)
        o += sz
        sz = self.n_sf * d_out
        vf = x_flat[o : o + sz].reshape(self.n_sf, d_out)
        o += sz
        sz = self.n_sl * d_out
        vl = x_flat[o : o + sz].reshape(self.n_sl, d_out)
        o += sz
        b = x_flat[o : o + v]
        return vt, vf, vl, b

    def _pack_u(self) -> np.ndarray:
        return np.concatenate(
            [self.U_tok.ravel(), self.U_first.ravel(), self.U_last.ravel()]
        ).astype(np.float64, copy=True)

    def _unpack_u(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = self.vocab_size
        d_u = self.cfg.d_u
        o = 0
        sz = (v + 1) * d_u
        ut = x_flat[o : o + sz].reshape(v + 1, d_u)
        o += sz
        sz = self.n_sf * d_u
        uf = x_flat[o : o + sz].reshape(self.n_sf, d_u)
        o += sz
        sz = self.n_sl * d_u
        ul = x_flat[o : o + sz].reshape(self.n_sl, d_u)
        return ut, uf, ul

    def _pack_q(self) -> np.ndarray:
        return np.concatenate([self.Q_tok.ravel(), self.Q_last.ravel()]).astype(np.float64, copy=True)

    def _unpack_q(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = self.vocab_size
        d_bilin = self.cfg.d_bilin
        sz = (v + 1) * d_bilin
        qt = x_flat[:sz].reshape(v + 1, d_bilin)
        ql = x_flat[sz : sz + self.n_sl * d_bilin].reshape(self.n_sl, d_bilin)
        return qt, ql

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
        d_u, d_add, d_bilin, d_attn, z_dim = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn, cfg.z_dim
        o = 0
        sz = cfg.n_lags * d_u * d_add
        c = x_flat[o : o + sz].reshape(cfg.n_lags, d_u, d_add)
        o += sz
        sz = N_STATE_CHANNELS * d_u * d_add
        m = x_flat[o : o + sz].reshape(N_STATE_CHANNELS, d_u, d_add)
        o += sz
        sz = z_dim * d_add
        wz = x_flat[o : o + sz].reshape(z_dim, d_add)
        o += sz
        sz = cfg.n_bilin_lags * d_u * d_bilin
        b_op = x_flat[o : o + sz].reshape(cfg.n_bilin_lags, d_u, d_bilin)
        o += sz
        sz = 3 * d_u * d_bilin
        n_op = x_flat[o : o + sz].reshape(3, d_u, d_bilin)
        o += sz
        sz = z_dim * d_bilin
        gz = x_flat[o : o + sz].reshape(z_dim, d_bilin)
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
            "V_tok": self.V_tok.copy(),
            "V_first": self.V_first.copy(),
            "V_last": self.V_last.copy(),
            "b": self.b.copy(),
            "U_tok": self.U_tok.copy(),
            "U_first": self.U_first.copy(),
            "U_last": self.U_last.copy(),
            "U_attn": self.U_attn.copy(),
            "Q_tok": self.Q_tok.copy(),
            "Q_last": self.Q_last.copy(),
            "C": self.C.copy(),
            "M": self.M.copy(),
            "W_z": self.W_z.copy(),
            "B": self.B.copy(),
            "N": self.N.copy(),
            "G_z": self.G_z.copy(),
            "A": self.A.copy(),
        }

    def _restore_state(self, snap: dict[str, np.ndarray]) -> None:
        self.V_tok = snap["V_tok"].copy()
        self.V_first = snap["V_first"].copy()
        self.V_last = snap["V_last"].copy()
        self.b = snap["b"].copy()
        self.U_tok = snap["U_tok"].copy()
        self.U_first = snap["U_first"].copy()
        self.U_last = snap["U_last"].copy()
        self.U_attn = snap["U_attn"].copy()
        self.Q_tok = snap["Q_tok"].copy()
        self.Q_last = snap["Q_last"].copy()
        self.C = snap["C"].copy()
        self.M = snap["M"].copy()
        self.W_z = snap["W_z"].copy()
        self.B = snap["B"].copy()
        self.N = snap["N"].copy()
        self.G_z = snap["G_z"].copy()
        self.A = snap["A"].copy()
        self._sync_readout_tensors()

    def _init_params(
        self,
        fit_docs: Sequence[np.ndarray],
        vocab_size: int,
        piece_map: VocabPieceMap,
    ) -> None:
        """Unit-coord-RMS SPPMI init for `U_tok`, `Q_tok = U_tok[:, :d_bilin]`, zero constituent deltas."""
        cfg = self.cfg
        v = int(vocab_size)
        self.vocab_size = v
        self.bos_id = v
        self.piece_map = piece_map
        self.sf_id = np.ascontiguousarray(piece_map.shared_first_id, dtype=np.int32)
        self.sl_id = np.ascontiguousarray(piece_map.shared_last_id, dtype=np.int32)
        self.n_sf = int(piece_map.n_shared_first)
        self.n_sl = int(piece_map.n_shared_last)
        d_u, d_add, d_bilin, d_attn, z_dim = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn, cfg.z_dim

        # 1. Unigram log-prior `b` + directional lags 1..4 SPPMI-SVD for `U_tok`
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
        scale_u = math.sqrt(float(d_u))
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
            u_vocab[:, :r_eff] = np.where(nrm > 1e-12, (comb / np.maximum(nrm, 1e-12)) * scale_u, 0.0)

        self.U_tok = np.zeros((v + 1, d_u), dtype=np.float64)
        self.U_tok[:v] = u_vocab
        bos_vec = np.array([math.cos(0.37 * (j + 1)) for j in range(d_u)], dtype=np.float64)
        bos_vec *= scale_u / max(float(np.linalg.norm(bos_vec)), 1e-12)
        self.U_tok[v] = 0.5 * bos_vec
        self.U_first = np.zeros((self.n_sf, d_u), dtype=np.float64)
        self.U_last = np.zeros((self.n_sl, d_u), dtype=np.float64)
        self.U_attn = self.U_tok.copy()

        # 2. Disjoint bilinear gate Q at RMS 1.0 & zero constituent deltas
        self.Q_tok = np.ascontiguousarray(self.U_tok[:, :d_bilin], dtype=np.float64).copy()
        self.Q_last = np.zeros((self.n_sl, d_bilin), dtype=np.float64)

        self.C = np.zeros((cfg.n_lags, d_u, d_add), dtype=np.float64)
        self.C[0] = 0.5 * _eye_rect(d_u, d_add)
        if cfg.n_lags >= 2:
            self.C[1] = 0.2 * _eye_rect(d_u, d_add)
        self.M = np.zeros((N_STATE_CHANNELS, d_u, d_add), dtype=np.float64)
        for m_i in range(N_STATE_CHANNELS):
            self.M[m_i] = 0.05 * _eye_rect(d_u, d_add)
        self.W_z = 0.05 * _det_slice(z_dim, d_add)

        self.B = np.zeros((cfg.n_bilin_lags, d_u, d_bilin), dtype=np.float64)
        self.B[0] = 0.3 * _eye_rect(d_u, d_bilin)
        self.N = np.zeros((3, d_u, d_bilin), dtype=np.float64)
        for j in range(3):
            self.N[j] = 0.05 * _eye_rect(d_u, d_bilin)
        self.G_z = 0.05 * _det_slice(z_dim, d_bilin)

        self.A = np.zeros((2, d_u, d_attn), dtype=np.float64)
        for i in range(min(d_u, d_attn)):
            self.A[0, i, i] = 0.3
        for i in range(d_attn):
            self.A[1, (d_attn + i) % d_u, i] = 0.3

        self.V_tok = np.zeros((v, cfg.d_out), dtype=np.float64)
        self.V_first = np.zeros((self.n_sf, cfg.d_out), dtype=np.float64)
        self.V_last = np.zeros((self.n_sl, cfg.d_out), dtype=np.float64)
        self._sync_readout_tensors()

    def _batch_attn_array(
        self,
        tok_b: np.ndarray,
        ds_b: np.ndarray,
        t0: int,
        t1: int,
        attn_cache: Optional[np.ndarray],
        attn_override_f64: Optional[np.ndarray],
    ) -> np.ndarray:
        if attn_override_f64 is not None:
            return attn_override_f64[t0:t1]
        if attn_cache is not None:
            return attn_cache[t0:t1]
        # Stage 6B 539 MB streaming fallback (`corpus.n_tokens > max_attn_cache_tokens`)
        cfg = self.cfg
        return compute_doc_batch_attn_v2_f32(
            tok_b,
            ds_b,
            self.U_attn,
            w1=int(cfg.w1),
            w2=int(cfg.w2),
            d_k=int(cfg.d_k),
            top_k=int(cfg.top_k),
            device=self.device,
        )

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

    def _build_h_cache_f16(
        self,
        corpus: FlatCorpusV2,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
    ) -> np.ndarray:
        """Precompute frozen `H_f16 (N, d_out)` once for a `Block V` solve or polish grid (freed immediately after)."""
        cfg = self.cfg
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        u_eff = self._fold_u_eff()
        q_eff = self._fold_q_eff()
        u_t = torch.from_numpy(np.ascontiguousarray(u_eff)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(q_eff)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(self.C)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(self.M)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(self.W_z)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(self.B)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(self.N)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(self.G_z)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)

        u_for_state = np.ascontiguousarray(u_eff, dtype=np.float32)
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
            a_b = self._batch_attn_array(tok_b, ds_b, t0, t1, attn_cache, None)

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
                h_cache[t0 + s0 : t0 + s1] = (
                    h_c.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
                )
                del h_c
            del s_b, s_lag_b, lag_ids_b

        return h_cache

    def _compute_sigma_h_sq(
        self,
        corpus: FlatCorpusV2,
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

        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        u_eff = self._fold_u_eff()
        q_eff = self._fold_q_eff()
        u_t = torch.from_numpy(np.ascontiguousarray(u_eff)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(q_eff)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(self.C)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(self.M)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(self.W_z)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(self.B)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(self.N)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(self.G_z)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)

        u_for_state = np.ascontiguousarray(u_eff, dtype=np.float32)
        sum_sq_gpu = torch.zeros((d_out,), dtype=torch.float64, device=dev)
        tot = 0
        gchunk = int(cfg.gpu_chunk_tokens)
        max_lag = cfg.max_lag

        # Cap streaming sigma_h pass at <= 524K tokens on huge Stage 6B corpora for speed (still deterministic)
        max_probe = 524_288 if attn_cache is None else corpus.n_tokens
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
            a_b = self._batch_attn_array(tok_b, ds_b, t0, t1, attn_cache, None)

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
            if tot >= max_probe:
                break

        return sum_sq_gpu.cpu().numpy() / float(max(tot, 1))

    def _compute_block_precond_scale(
        self,
        block_name: str,
        corpus: FlatCorpusV2,
        attn_cache: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        lam_v: Optional[float] = None,
        h_cache_f16: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact fixed positive summed-frequency diagonal Jacobi scale `s` (`x = s * x_tilde`)."""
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

        # Exact summed constituent frequencies: f_sf[c] = sum_{w: sf[w]==c} p_v[w], f_sl[c] = sum_{w: sl[w]==c} p_v[w]
        f_sf = np.maximum(_gather_piece_grad_1d_f64(p_v, self.sf_id, self.n_sf), inv_n) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
        f_sl = np.maximum(_gather_piece_grad_1d_f64(p_v, self.sl_id, self.n_sl), inv_n) if self.n_sl > 0 else np.empty(0, dtype=np.float64)

        if block_name == "V":
            lam_v_eff = float(cfg.lam_v if lam_v is None else lam_v)
            sigma_h_sq = self._compute_sigma_h_sq(
                corpus, attn_cache, batches, h_cache_f16=h_cache_f16
            )
            sig_eff = np.maximum(sigma_h_sq[None, :], 1e-3)  # (1, d_out)
            s_v_tok = 1.0 / np.sqrt(p_v[:, None] * sig_eff + lam_v_eff)
            s_v_first = (
                1.0 / np.sqrt(f_sf[:, None] * sig_eff + lam_v_eff)
                if self.n_sf > 0
                else np.empty((0, cfg.d_out), dtype=np.float64)
            )
            s_v_last = (
                1.0 / np.sqrt(f_sl[:, None] * sig_eff + lam_v_eff)
                if self.n_sl > 0
                else np.empty((0, cfg.d_out), dtype=np.float64)
            )
            s_b = 1.0 / np.sqrt(p_v + float(cfg.lam_b))
            return np.concatenate([s_v_tok.ravel(), s_v_first.ravel(), s_v_last.ravel(), s_b]).astype(np.float64)

        v_eff = self._fold_v_eff()
        u_eff = self._fold_u_eff()
        q_eff = self._fold_q_eff()
        v_add = v_eff[:, :d_add]
        v_bil = v_eff[:, d_add : d_add + d_bilin]
        v_att = v_eff[:, d_add + d_bilin :]
        v_add_curv = float(np.sum(p_var[:, None] * (v_add * v_add))) / float(max(d_add, 1))
        v_bil_curv = float(np.sum(p_var[:, None] * (v_bil * v_bil))) / float(max(d_bilin, 1))
        v_att_curv = float(np.sum(p_var[:, None] * (v_att * v_att))) / float(max(d_attn, 1))
        mean_u_sq = max(float(np.mean(u_eff[:v] * u_eff[:v])), 1e-3)
        mean_q_sq = max(float(np.mean(q_eff[:v] * q_eff[:v])), 1e-3)
        mean_z_sq = 0.25

        if block_name == "U":
            op_u = float(np.sum(self.C * self.C)) / float(d_u) + 0.25 * float(np.sum(self.M * self.M)) / float(d_u)
            kappa_u = max(v_add_curv * op_u, 1e-4)
            lam_u = float(cfg.lam_u)
            s_tok = np.repeat(1.0 / np.sqrt(f_u * kappa_u + lam_u), d_u)
            s_sf = np.repeat(1.0 / np.sqrt(f_sf * kappa_u + lam_u), d_u) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
            s_sl = np.repeat(1.0 / np.sqrt(f_sl * kappa_u + lam_u), d_u) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
            return np.concatenate([s_tok, s_sf, s_sl]).astype(np.float64)

        if block_name == "Q":
            op_q = max((float(np.sum(self.B * self.B)) / float(d_bilin)) * mean_u_sq, 1e-3)
            kappa_q = max(v_bil_curv * op_q, 1e-4)
            lam_q = float(cfg.lam_q)
            s_tok = np.repeat(1.0 / np.sqrt(f_u * kappa_q + lam_q), d_bilin)
            s_sl = np.repeat(1.0 / np.sqrt(f_sl * kappa_q + lam_q), d_bilin) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
            return np.concatenate([s_tok, s_sl]).astype(np.float64)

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

    def block_loss_and_grad(
        self,
        block_name: str,
        x_flat: np.ndarray,
        corpus: FlatCorpusV2,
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
        """Exact analytic `(loss, grad)` for convex block in `{"V", "Ops", "Q", "U"}` incl. shared constituent factors.

        ZERO autograd, ZERO `index_add_`/`scatter_add_`. Uses in-place `log_p.exp_()`, zero-stall
        contiguous-slice GPU accumulation for `Block U`, single-sync `tot_nll_gpu`, and exact `fp64`
        mode for finite-difference verification.
        """
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat

        cfg = self.cfg
        dev = self._device
        v = self.vocab_size
        d_u, d_add, d_bilin, d_attn, d_out = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn, cfg.d_out
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        lam_v_eff = float(cfg.lam_v if lam_v is None else lam_v)

        # Fast cached-H path for `Block V` (with exact V_tok + V_first + V_last folding & adjoint!)
        if block_name == "V" and (h_cache_f16 is not None) and (not force_fp64):
            vt_np, vf_np, vl_np, b_np = self._unpack_v(x_eval)
            v_eff_np = self._fold_v_eff(vt_np, vf_np, vl_np)
            v_t = torch.from_numpy(np.ascontiguousarray(v_eff_np)).to(dev, dtype=tdtype)
            v_t_T = v_t.t().contiguous()
            b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(dev, dtype=tdtype)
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
            gv_eff = g_v.cpu().numpy() * inv_n
            gb_eff = g_b.cpu().numpy() * inv_n
            gv_tok = gv_eff + lam_v_eff * vt_np
            gv_first = (
                _gather_piece_grad_2d_f64(gv_eff, self.sf_id, self.n_sf) + lam_v_eff * vf_np
                if self.n_sf > 0
                else np.empty((0, d_out), dtype=np.float64)
            )
            gv_last = (
                _gather_piece_grad_2d_f64(gv_eff, self.sl_id, self.n_sl) + lam_v_eff * vl_np
                if self.n_sl > 0
                else np.empty((0, d_out), dtype=np.float64)
            )
            gb_out = gb_eff + float(cfg.lam_b) * b_np
            reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
            loss = (
                float(tot_nll_gpu.item()) * inv_n
                + 0.5 * lam_v_eff * reg_v
                + 0.5 * float(cfg.lam_b) * float(np.sum(b_np * b_np))
            )
            grad_raw = np.concatenate([gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]).astype(np.float64)
            grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
            return float(loss), grad

        # Unpack candidate block while keeping all other blocks fixed (folded into effective matrices!)
        vt_np, vf_np, vl_np, b_np = self.V_tok, self.V_first, self.V_last, self.b
        ut_np, uf_np, ul_np = self.U_tok, self.U_first, self.U_last
        qt_np, ql_np = self.Q_tok, self.Q_last
        c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = (
            self.C, self.M, self.W_z, self.B, self.N, self.G_z, self.A,
        )
        if block_name == "V":
            vt_np, vf_np, vl_np, b_np = self._unpack_v(x_eval)
        elif block_name == "Ops":
            c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = self._unpack_ops(x_eval)
        elif block_name == "Q":
            qt_np, ql_np = self._unpack_q(x_eval)
        elif block_name == "U":
            ut_np, uf_np, ul_np = self._unpack_u(x_eval)
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        v_eff_np = self._fold_v_eff(vt_np, vf_np, vl_np)
        u_eff_np = self._fold_u_eff(ut_np, uf_np, ul_np)
        q_eff_np = self._fold_q_eff(qt_np, ql_np)

        # Upload effective parameter tensors to device
        v_t = torch.from_numpy(np.ascontiguousarray(v_eff_np)).to(dev, dtype=tdtype)
        v_t_T = v_t.t().contiguous()
        b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(dev, dtype=tdtype)
        u_t = torch.from_numpy(np.ascontiguousarray(u_eff_np)).to(dev, dtype=tdtype)
        q_t = torch.from_numpy(np.ascontiguousarray(q_eff_np)).to(dev, dtype=tdtype)
        c_t = torch.from_numpy(np.ascontiguousarray(c_np)).to(dev, dtype=tdtype)
        m_t = torch.from_numpy(np.ascontiguousarray(m_np)).to(dev, dtype=tdtype)
        wz_t = torch.from_numpy(np.ascontiguousarray(wz_np)).to(dev, dtype=tdtype)
        bop_t = torch.from_numpy(np.ascontiguousarray(bop_np)).to(dev, dtype=tdtype)
        nop_t = torch.from_numpy(np.ascontiguousarray(nop_np)).to(dev, dtype=tdtype)
        gz_t = torch.from_numpy(np.ascontiguousarray(gz_np)).to(dev, dtype=tdtype)
        aop_t = torch.from_numpy(np.ascontiguousarray(aop_np)).to(dev, dtype=tdtype)

        if block_name == "V":
            g_v = torch.zeros((v, d_out), dtype=torch.float64, device=dev)
            g_b = torch.zeros((v,), dtype=torch.float64, device=dev)
        elif block_name == "Ops":
            g_c = torch.zeros((cfg.n_lags, d_u, d_add), dtype=torch.float64, device=dev)
            g_m = torch.zeros((N_STATE_CHANNELS, d_u, d_add), dtype=torch.float64, device=dev)
            g_wz = torch.zeros((cfg.z_dim, d_add), dtype=torch.float64, device=dev)
            g_bop = torch.zeros((cfg.n_bilin_lags, d_u, d_bilin), dtype=torch.float64, device=dev)
            g_nop = torch.zeros((3, d_u, d_bilin), dtype=torch.float64, device=dev)
            g_gz = torch.zeros((cfg.z_dim, d_bilin), dtype=torch.float64, device=dev)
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

        u_for_state = u_eff_np if force_fp64 else np.ascontiguousarray(u_eff_np, dtype=np.float32)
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
            a_b = self._batch_attn_array(tok_b, ds_b, t0, t1, attn_cache, attn_override_f64)

            if force_fp64:
                s_b = compute_doc_batch_states_f64(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            else:
                s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            s_lag_b = _extract_lagged_bilin_states(s_b, ds_b)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            if block_name == "Q":
                g_q_batch_gpu = torch.empty((b_tok, d_bilin), dtype=tdtype, device=dev)
            elif block_name == "U":
                g_tok_gpu = torch.zeros((b_tok, d_u), dtype=tdtype, device=dev)
                g_add_s_gpu = torch.empty((b_tok, N_STATE_CHANNELS, d_u), dtype=tdtype, device=dev)
                g_bil_s_gpu = torch.empty((b_tok, 3, d_u), dtype=tdtype, device=dev)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                mc = s1 - s0
                need_inputs = block_name == "Ops"
                need_lag_c = block_name == "U"
                out_h = self._compute_batch_h_and_r_torch(
                    lag_ids_b, s_b, s_lag_b, z_b, a_b,
                    u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t, aop_t,
                    s0, s1, tdtype,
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

                e_c = log_p.exp_()
                e_c[rows_c, y_c] -= 1.0

                if block_name == "V":
                    g_v += (e_c.t() @ h_c).double()
                    g_b += e_c.double().sum(dim=0)
                    del logits, e_c, h_c
                    continue

                g_h = e_c @ v_t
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

                else:  # block_name == "U" — zero-stall GPU contiguous-slice accumulation
                    g_bil_q = g_bil * q_lag0_c
                    for m_i in range(N_STATE_CHANNELS):
                        g_add_s_gpu[s0:s1, m_i, :] = g_add @ m_t_T[m_i]
                    for j in range(3):
                        g_bil_s_gpu[s0:s1, j, :] = g_bil_q @ nop_t_T[j]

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
            gv_eff = g_v.cpu().numpy() * inv_n
            gb_eff = g_b.cpu().numpy() * inv_n
            gv_tok = gv_eff + lam_v_eff * vt_np
            gv_first = (
                _gather_piece_grad_2d_f64(gv_eff, self.sf_id, self.n_sf) + lam_v_eff * vf_np
                if self.n_sf > 0
                else np.empty((0, d_out), dtype=np.float64)
            )
            gv_last = (
                _gather_piece_grad_2d_f64(gv_eff, self.sl_id, self.n_sl) + lam_v_eff * vl_np
                if self.n_sl > 0
                else np.empty((0, d_out), dtype=np.float64)
            )
            gb_out = gb_eff + float(cfg.lam_b) * b_np
            reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
            loss = mean_nll + 0.5 * lam_v_eff * reg_v + 0.5 * float(cfg.lam_b) * float(np.sum(b_np * b_np))
            grad_raw = np.concatenate([gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]).astype(np.float64)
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
            gq_eff = g_q_cpu * inv_n
            gq_tok = gq_eff + lam_q_val * qt_np
            gq_last = (
                _gather_piece_grad_2d_f64(gq_eff[:v], self.sl_id, self.n_sl) + lam_q_val * ql_np
                if self.n_sl > 0
                else np.empty((0, d_bilin), dtype=np.float64)
            )
            reg_q = float(np.sum(qt_np * qt_np) + np.sum(ql_np * ql_np))
            loss = mean_nll + 0.5 * lam_q_val * reg_q
            grad_raw = np.concatenate([gq_tok.ravel(), gq_last.ravel()]).astype(np.float64)
        else:
            lam_u_val = float(cfg.lam_u)
            g_u_cpu[self.bos_id] += g_u_bos_gpu.cpu().numpy()
            gu_eff = g_u_cpu * inv_n
            gu_tok = gu_eff + lam_u_val * ut_np
            gu_first = (
                _gather_piece_grad_2d_f64(gu_eff[:v], self.sf_id, self.n_sf) + lam_u_val * uf_np
                if self.n_sf > 0
                else np.empty((0, d_u), dtype=np.float64)
            )
            gu_last = (
                _gather_piece_grad_2d_f64(gu_eff[:v], self.sl_id, self.n_sl) + lam_u_val * ul_np
                if self.n_sl > 0
                else np.empty((0, d_u), dtype=np.float64)
            )
            reg_u = float(np.sum(ut_np * ut_np) + np.sum(uf_np * uf_np) + np.sum(ul_np * ul_np))
            loss = mean_nll + 0.5 * lam_u_val * reg_u
            grad_raw = np.concatenate([gu_tok.ravel(), gu_first.ravel(), gu_last.ravel()]).astype(np.float64)

        grad = (precond_scale * grad_raw) if precond_scale is not None else grad_raw
        return float(loss), grad

    def _solve_block(
        self,
        block_name: str,
        corpus: FlatCorpusV2,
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
            x0 = self._pack_v()
        elif block_name == "Ops":
            x0 = self._pack_ops()
        elif block_name == "Q":
            x0 = self._pack_q()
        elif block_name == "U":
            x0 = self._pack_u()
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        t0 = time.perf_counter()
        j_before: Optional[float] = None
        nfev = 0

        # Cache H_f16 for Block V only on medium/64m scale (500K <= N <= max_attn_cache_tokens; Stage 6B streams!)
        local_h_cache: Optional[np.ndarray] = None
        active_h_cache = h_cache_f16
        if (
            block_name == "V"
            and active_h_cache is None
            and 500_000 <= corpus.n_tokens <= int(self.cfg.max_attn_cache_tokens)
            and attn_cache is not None
        ):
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

        if np.isfinite(j_after) and j_after <= j_init + 1e-12:
            if block_name == "V":
                vt, vf, vl, b_opt = self._unpack_v(x_opt)
                self.V_tok = np.ascontiguousarray(vt, dtype=np.float64).copy()
                self.V_first = np.ascontiguousarray(vf, dtype=np.float64).copy()
                self.V_last = np.ascontiguousarray(vl, dtype=np.float64).copy()
                self.b = np.ascontiguousarray(b_opt, dtype=np.float64).copy()
            elif block_name == "Ops":
                self._set_ops_from_flat(x_opt)
            elif block_name == "Q":
                qt, ql = self._unpack_q(x_opt)
                self.Q_tok = np.ascontiguousarray(qt, dtype=np.float64).copy()
                self.Q_last = np.ascontiguousarray(ql, dtype=np.float64).copy()
            else:
                ut, uf, ul = self._unpack_u(x_opt)
                self.U_tok = np.ascontiguousarray(ut, dtype=np.float64).copy()
                self.U_first = np.ascontiguousarray(uf, dtype=np.float64).copy()
                self.U_last = np.ascontiguousarray(ul, dtype=np.float64).copy()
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
                f"[acbl_v2] {label or block_name}: J {j_init:.5f} -> {j_after:.5f} "
                f"(nit={res.nit}, nfev={nfev}, {dt_s:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )
        return info

    def _eval_docs_token_nll(self, docs: Sequence[np.ndarray], max_tokens: int) -> float:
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

    def _maybe_build_attn_cache(self, corpus: FlatCorpusV2) -> Optional[np.ndarray]:
        if corpus.n_tokens > int(self.cfg.max_attn_cache_tokens):
            return None
        return compute_corpus_attn_v2_cache_f16(
            corpus.tok_ids,
            corpus.doc_starts,
            self.U_attn,
            w1=int(self.cfg.w1),
            w2=int(self.cfg.w2),
            d_k=int(self.cfg.d_k),
            top_k=int(self.cfg.top_k),
            device=self.device,
        )

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
        piece_map: Optional[VocabPieceMap] = None,
    ) -> None:
        """Fit `ACBL v2` via 4-block alternating strictly convex L-BFGS-B."""
        configure_determinism(self.cfg.seed)
        t_start = time.perf_counter()
        v = int(vocab_size)
        v_bytes = list(vocab_bytes) if vocab_bytes is not None else self._vocab_bytes_init
        if v_bytes is None:
            v_bytes = [f"tok{i} ".encode("ascii") for i in range(v)]
        if len(v_bytes) != v:
            raise ValueError(f"vocab_bytes length ({len(v_bytes)}) != vocab_size ({v})")

        pmap = piece_map if piece_map is not None else build_vocab_piece_map(v_bytes)
        fit_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in train_docs if len(d) > 0]
        dev_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        total_fit_toks = sum(len(d) for d in fit_arrs)
        verbose = total_fit_toks >= 50_000

        # 1. Build VocabSyntaxTablesV2 + FlatCorpusV2 (full & deterministic 50% whole-doc subset)
        self.tables = build_vocab_syntax_tables_v2(v_bytes, fit_arrs)
        self._init_params(fit_arrs, v, pmap)

        full_corpus = build_flat_corpus_v2(fit_arrs, self.tables, rep_window=int(self.cfg.rep_window))
        full_batches = _build_doc_batches(full_corpus.doc_starts, int(self.cfg.doc_batch_tokens))

        half_docs = [fit_arrs[i] for i in range(len(fit_arrs)) if (i % 2) == 0]
        if not half_docs:
            half_docs = list(fit_arrs)
        half_corpus = (
            build_flat_corpus_v2(half_docs, self.tables, rep_window=int(self.cfg.rep_window))
            if self.cfg.half_corpus_sweeps > 0 and len(half_docs) < len(fit_arrs)
            else full_corpus
        )
        half_batches = _build_doc_batches(half_corpus.doc_starts, int(self.cfg.doc_batch_tokens))

        cur_half_mode = self.cfg.half_corpus_sweeps > 0 and (half_corpus is not full_corpus)
        active_corpus = half_corpus if cur_half_mode else full_corpus
        active_batches = half_batches if cur_half_mode else full_batches
        attn_cache = self._maybe_build_attn_cache(active_corpus)
        attn_cache_is_full = not cur_half_mode
        attn_cache_u = self.U_attn.copy()
        self._fit_corpus_full = full_corpus
        self._fit_attn_full = attn_cache if attn_cache_is_full else None
        self._fitted = True

        block_logs: list[dict[str, Any]] = []
        sweep_logs: list[dict[str, Any]] = []

        # 2. Sweep 0: warm-start `(V_tok, V_first, V_last, b)`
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
                f"[acbl_v2] sweep0 complete: dev_nll={best_dev_nll:.5f} "
                f"(n_sf={self.n_sf}, n_sl={self.n_sl}, elapsed={time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        # 3. Outer Sweeps 1..n_sweeps: (Ops, Q, U, V) with U_attn <- U_eff refresh & rollback
        for sw in range(1, int(self.cfg.n_sweeps) + 1):
            t_sw = time.perf_counter()
            use_half = (sw <= int(self.cfg.half_corpus_sweeps)) and (half_corpus is not full_corpus)
            sw_corpus = half_corpus if use_half else full_corpus
            sw_batches = half_batches if use_half else full_batches
            iters = self.cfg.half_maxiters if use_half else self.cfg.full_maxiters

            if sw >= 2 or (not use_half and not attn_cache_is_full):
                self.U_attn = self._fold_u_eff().copy()
                if (attn_cache_is_full != (not use_half)) or (not np.array_equal(attn_cache_u, self.U_attn)):
                    # Release strong ref BEFORE reallocating to avoid 2x 9.26 GiB RAM spike!
                    self._fit_attn_full = None
                    del attn_cache
                    gc.collect()
                    attn_cache = self._maybe_build_attn_cache(sw_corpus)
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
                    f"[acbl_v2] sweep {sw}/{self.cfg.n_sweeps} ({'half' if use_half else 'full'}): "
                    f"dev_nll={sw_dev_nll:.5f} best={best_dev_nll:.5f} accepted={improved} "
                    f"(elapsed={time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
            if not improved:
                if not use_half:
                    self._restore_state(best_snap)
                    break
                if sw == int(self.cfg.half_corpus_sweeps):
                    self._restore_state(best_snap)

        self._restore_state(best_snap)

        # 4. Final full-corpus `(V_tok, V_first, V_last, b)` polish across `polish_lam_v_grid` (warm-started descending!)
        if (not attn_cache_is_full) or (not np.array_equal(attn_cache_u, self.U_attn)):
            self._fit_attn_full = None
            del attn_cache
            gc.collect()
            attn_cache = self._maybe_build_attn_cache(full_corpus)
            attn_cache_is_full = True
            attn_cache_u = self.U_attn.copy()
            self._fit_attn_full = attn_cache

        polish_h_cache: Optional[np.ndarray] = None
        if 500_000 <= full_corpus.n_tokens <= int(self.cfg.max_attn_cache_tokens):
            polish_h_cache = self._build_h_cache_f16(full_corpus, attn_cache, full_batches)
            self._fit_attn_full = None
            del attn_cache
            attn_cache = None
            gc.collect()

        best_polish_lam = float(self.cfg.lam_v)
        best_polish_vt = self.V_tok.copy()
        best_polish_vf = self.V_first.copy()
        best_polish_vl = self.V_last.copy()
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
                best_polish_vt = self.V_tok.copy()
                best_polish_vf = self.V_first.copy()
                best_polish_vl = self.V_last.copy()
                best_polish_b = self.b.copy()

        self.V_tok = best_polish_vt
        self.V_first = best_polish_vf
        self.V_last = best_polish_vl
        self.b = best_polish_b
        self._sync_readout_tensors()

        # Immediately release ALL fit caches!
        self._fit_attn_full = None
        del polish_h_cache, attn_cache, half_corpus, full_corpus, best_snap
        self.release_fit_caches()

        self.fit_diagnostics = {
            "d_u": int(self.cfg.d_u),
            "d_add": int(self.cfg.d_add),
            "d_bilin": int(self.cfg.d_bilin),
            "d_attn": int(self.cfg.d_attn),
            "d_out": int(self.cfg.d_out),
            "z_dim": int(self.cfg.z_dim),
            "n_shared_first": int(self.n_sf),
            "n_shared_last": int(self.n_sl),
            "total_params": int(
                self.V_tok.size
                + self.V_first.size
                + self.V_last.size
                + self.b.size
                + self.U_tok.size
                + self.U_first.size
                + self.U_last.size
                + self.Q_tok.size
                + self.Q_last.size
                + self._pack_ops().size
            ),
            "best_dev_fit_nll": float(best_dev_nll),
            "selected_polish_lam_v": float(best_polish_lam),
            "sweeps": sweep_logs,
            "polish": polish_logs,
            "blocks": block_logs,
            "norms": {
                "V_add": float(np.linalg.norm(self.V_eff[:, : self.cfg.d_add])),
                "V_bilin": float(
                    np.linalg.norm(self.V_eff[:, self.cfg.d_add : self.cfg.d_add + self.cfg.d_bilin])
                ),
                "V_attn": float(np.linalg.norm(self.V_eff[:, self.cfg.d_add + self.cfg.d_bilin :])),
                "V_first": float(np.linalg.norm(self.V_first)),
                "V_last": float(np.linalg.norm(self.V_last)),
                "U_tok": float(np.linalg.norm(self.U_tok)),
                "U_first": float(np.linalg.norm(self.U_first)),
                "U_last": float(np.linalg.norm(self.U_last)),
                "Q_tok": float(np.linalg.norm(self.Q_tok)),
                "Q_last": float(np.linalg.norm(self.Q_last)),
                "B": float(np.linalg.norm(self.B)),
                "A": float(np.linalg.norm(self.A)),
            },
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def _readout_probs_from_h_f64(self, h_f64: np.ndarray) -> np.ndarray:
        """Fixed-row `det_mm` readout over folded `V_eff` (`0.0` ULP batch == stream!) -> `(N, V) fp32`."""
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact CPU `fp64` feature + `det_mm` doc readout -> `(p32, h_f32, ind_toks, ind_probs, ind_lens, top1_h1, top1_h2)`."""
        assert self._fitted and self.tables is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        w_ind = 2 * int(self.cfg.top_k)
        if n == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.cfg.d_out), dtype=np.float32),
                np.empty((0, w_ind), dtype=np.int32),
                np.empty((0, w_ind), dtype=np.float64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        feats = extract_doc_eval_features_v2_f64(
            arr,
            self.tables,
            self.U_eff,
            self.U_attn,
            w1=int(self.cfg.w1),
            w2=int(self.cfg.w2),
            d_k=int(self.cfg.d_k),
            top_k=int(self.cfg.top_k),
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
            self.U_eff,
            self.Q_eff,
            self.C,
            self.M,
            self.W_z,
            self.B,
            self.N,
            self.G_z,
            self.A,
            h_f64,
        )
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
            np.ascontiguousarray(feats["ind_top1_h1"], dtype=np.float64),
            np.ascontiguousarray(feats["ind_top1_h2"], dtype=np.float64),
        )

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p32, _, _, _, _, _, _ = self.predict_doc_probs_and_h(doc_tokens)
        return p32

    def reset_batch(self, batch_size: int) -> None:
        assert self._fitted and self.tables is not None
        b = int(batch_size)
        self._stream_state = ACBLv2StreamState(
            self.tables,
            self.U_eff,
            self.U_attn,
            w1=int(self.cfg.w1),
            w2=int(self.cfg.w2),
            d_k=int(self.cfg.d_k),
            top_k=int(self.cfg.top_k),
            rep_window=int(self.cfg.rep_window),
        )
        self._stream_state.reset_batch(b)
        self._stream_hist = np.full((b, self.cfg.max_lag), self.bos_id, dtype=np.int32)
        self._stream_pos = np.zeros(b, dtype=np.int32)

    def step_predict_batch_and_h(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._stream_state is not None and self._stream_hist is not None
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        w_ind = 2 * int(self.cfg.top_k)
        if b_act == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.cfg.d_out), dtype=np.float32),
                np.empty((0, w_ind), dtype=np.int32),
                np.empty((0, w_ind), dtype=np.float64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        feats = self._stream_state.step_features_f64(idx)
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
            self.U_eff,
            self.Q_eff,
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
            np.ascontiguousarray(feats["ind_top1_h1"], dtype=np.float64),
            np.ascontiguousarray(feats["ind_top1_h2"], dtype=np.float64),
        )

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p32, _, _, _, _, _, _ = self.step_predict_batch_and_h(active_idx)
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
# ContextGatedV2CombinerPredictor (`s6_b_acbl_v2_gated`, 11 x 24 = 264 Params)
# ---------------------------------------------------------------------------

class ContextGatedV2CombinerPredictor:
    """264-param smooth `L-BFGS-B` 4-expert MW-aware combiner (`s6_b_acbl_v2_gated`).

    Combines `(p_s2b, p_acbl, p_wkn, p_ind)` with separate strictly positive `softplus` PoE
    exponents for single-piece vs multi-word candidates, `b_mw` log-prior shift, 3-way linear
    mixture, `gamma_ind = 0.5 * sigmoid(a_10)` (forced `0` at `t=0,1`), and exact `0.0` ULP
    CPU `fp64` batch == stream parity.
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        s2b: CompositionalSparsePredictor,
        acbl: ACBLv2Predictor,
        wkn: WordBoundaryKNPredictor,
        vocab_bytes: Sequence[bytes],
        piece_map: Optional[VocabPieceMap] = None,
        cfg: Optional[ACBLv2Config] = None,
        name: str = "s6_b_acbl_v2_gated",
    ) -> None:
        self.s2b = s2b
        self.acbl = acbl
        self.wkn = wkn
        self.cfg = cfg if cfg is not None else acbl.cfg
        self.name = name
        self._device = acbl._device
        self.device: str = acbl.device
        self.vocab_size: int = int(acbl.vocab_size)
        pmap = piece_map if piece_map is not None else acbl.piece_map
        if pmap is None:
            pmap = build_vocab_piece_map(vocab_bytes)
        self.piece_map: VocabPieceMap = pmap
        self.is_mw: np.ndarray = np.ascontiguousarray(pmap.is_mw, dtype=np.uint8)

        # Deterministic byte-level lookup tables for the 6 strictly causal boundary/delimiter flags
        v = len(vocab_bytes)
        self._tok_delta_quote = np.zeros(v, dtype=np.int8)
        self._tok_delta_paren = np.zeros(v, dtype=np.int8)
        self._tok_has_nl = np.zeros(v, dtype=np.uint8)
        self._tok_is_heading = np.zeros(v, dtype=np.uint8)
        self._tok_is_sent_end = np.zeros(v, dtype=np.uint8)
        self._tok_ends_space = np.zeros(v, dtype=np.uint8)
        for i, raw in enumerate(vocab_bytes):
            b = bytes(raw)
            self._tok_delta_quote[i] = np.int8(b.count(b'"') & 1)
            self._tok_delta_paren[i] = np.int8(b.count(b"(") - b.count(b")"))
            if b"\n" in b:
                self._tok_has_nl[i] = 1
            # Only open `in_heading` if `=` appears AFTER the token's last newline (heading closures like `= = \n \n ` reset to 0!)
            if b"=" in b.rsplit(b"\n", 1)[-1]:
                self._tok_is_heading[i] = 1
            stripped = b.rstrip(b" \t\r\n")
            if (b"\n" in b) or (len(stripped) > 0 and stripped[-1] in (ord("."), ord("!"), ord("?"))):
                self._tok_is_sent_end[i] = 1
            if len(b) > 0 and b[-1] == ord(" "):
                self._tok_ends_space[i] = 1

        # 11 x 24 = 264 parameters
        self.W_gate: np.ndarray = np.zeros((11, 24), dtype=np.float64)
        self.W_gate[0, 0] = math.log(math.expm1(0.55))  # beta_s2b_single
        self.W_gate[1, 0] = math.log(math.expm1(0.55))  # beta_acbl_single
        self.W_gate[2, 0] = math.log(math.expm1(0.15))  # beta_wkn_single
        self.W_gate[3, 0] = math.log(math.expm1(0.35))  # beta_s2b_mw
        self.W_gate[4, 0] = math.log(math.expm1(0.65))  # beta_acbl_mw
        self.W_gate[5, 0] = math.log(math.expm1(0.25))  # beta_wkn_mw
        self.W_gate[6, 0] = 0.0                         # b_mw
        self.W_gate[7, 0] = -2.0                        # m_mix (~0.12)
        self.W_gate[8, 0] = 0.0                         # pi_acbl logit
        self.W_gate[9, 0] = -1.0                        # pi_wkn logit
        self.W_gate[10, 0] = -2.5                       # gamma_ind (~0.038)

        self.fallback_mode: Optional[str] = None        # None | "s2b" | "acbl" | "wkn"
        self.fit_diagnostics: dict[str, Any] = {}

        # Per-slot causal delimiter state for exact 0.0 ULP streaming
        self._st_q_open: Optional[np.ndarray] = None
        self._st_p_depth: Optional[np.ndarray] = None
        self._st_in_head: Optional[np.ndarray] = None
        self._st_prev_mw: Optional[np.ndarray] = None
        self._st_sent_start: Optional[np.ndarray] = None
        self._st_prev_sp: Optional[np.ndarray] = None

    def _doc_ctx_flags(self, arr: np.ndarray) -> np.ndarray:
        return _scan_doc_ctx_flags_f64(
            arr,
            self._tok_delta_quote,
            self._tok_delta_paren,
            self._tok_has_nl,
            self._tok_is_heading,
            self._tok_is_sent_end,
            self.is_mw,
            self._tok_ends_space,
        )

    def combiner_loss_and_grad(
        self,
        x_flat: np.ndarray,
        lp_s2b: np.ndarray,
        lp_acbl: np.ndarray,
        lp_wkn: np.ndarray,
        g_all: np.ndarray,
        y_all: np.ndarray,
        p_ind_y: np.ndarray,
        has_ind: np.ndarray,
        *,
        lam_slope: float = 1e-4,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact analytic `(loss, grad)` for all 264 combiner params (GPU chunked `< 2 GiB` VRAM)."""
        tot_n = len(y_all)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        chunk = min(4_096, int(self.cfg.gpu_chunk_tokens))

        w_g = x_flat.reshape(11, 24)
        a_all = g_all @ w_g.T  # (tot_n, 11) fp64

        def _sp_and_sig(col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c_clip = np.clip(col, -40.0, 40.0)
            sp_v = np.where(col > 0.0, col + np.log1p(np.exp(-np.abs(col))), np.log1p(np.exp(-np.abs(col))))
            sig_v = 1.0 / (1.0 + np.exp(-c_clip))
            return sp_v, sig_v

        bs_s, sig0 = _sp_and_sig(a_all[:, 0])
        ba_s, sig1 = _sp_and_sig(a_all[:, 1])
        bw_s, sig2 = _sp_and_sig(a_all[:, 2])
        bs_m, sig3 = _sp_and_sig(a_all[:, 3])
        ba_m, sig4 = _sp_and_sig(a_all[:, 4])
        bw_m, sig5 = _sp_and_sig(a_all[:, 5])
        b_mw_all = a_all[:, 6]

        m_all = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 7], -40.0, 40.0)))
        a8 = a_all[:, 8]
        a9 = a_all[:, 9]
        mx_pi = np.maximum(0.0, np.maximum(a8, a9))
        e0 = np.exp(0.0 - mx_pi)
        e1 = np.exp(a8 - mx_pi)
        e2 = np.exp(a9 - mx_pi)
        inv_ep = 1.0 / (e0 + e1 + e2)
        pi_s_all = e0 * inv_ep
        pi_a_all = e1 * inv_ep
        pi_w_all = e2 * inv_ep

        gam_sig = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 10], -40.0, 40.0)))
        gam_all = 0.5 * gam_sig * has_ind

        mw_f = torch.from_numpy(self.is_mw.astype(np.float64)).to(dev, dtype=tdtype)
        sg_f = 1.0 - mw_f
        mw_np = self.is_mw.astype(np.float64)

        tot_nll = 0.0
        da = np.zeros((tot_n, 11), dtype=np.float64)

        for s0 in range(0, tot_n, chunk):
            s1 = min(tot_n, s0 + chunk)
            mc = s1 - s0
            ls_t = torch.from_numpy(lp_s2b[s0:s1]).to(dev, dtype=tdtype)
            la_t = torch.from_numpy(lp_acbl[s0:s1]).to(dev, dtype=tdtype)
            lw_t = torch.from_numpy(lp_wkn[s0:s1]).to(dev, dtype=tdtype)
            yc_t = torch.from_numpy(y_all[s0:s1]).to(dev, dtype=torch.long)
            rows_t = torch.arange(mc, device=dev)

            bs_s_t = torch.from_numpy(bs_s[s0:s1]).to(dev, dtype=tdtype)[:, None]
            ba_s_t = torch.from_numpy(ba_s[s0:s1]).to(dev, dtype=tdtype)[:, None]
            bw_s_t = torch.from_numpy(bw_s[s0:s1]).to(dev, dtype=tdtype)[:, None]
            bs_m_t = torch.from_numpy(bs_m[s0:s1]).to(dev, dtype=tdtype)[:, None]
            ba_m_t = torch.from_numpy(ba_m[s0:s1]).to(dev, dtype=tdtype)[:, None]
            bw_m_t = torch.from_numpy(bw_m[s0:s1]).to(dev, dtype=tdtype)[:, None]
            bmw_t = torch.from_numpy(b_mw_all[s0:s1]).to(dev, dtype=tdtype)[:, None]

            poe_lg = (
                (bs_s_t * ls_t + ba_s_t * la_t + bw_s_t * lw_t) * sg_f[None, :]
                + (bs_m_t * ls_t + ba_m_t * la_t + bw_m_t * lw_t + bmw_t) * mw_f[None, :]
            )
            poe_p = F.log_softmax(poe_lg, dim=-1).exp_()
            del poe_lg

            p_sg = poe_p * sg_f[None, :]
            p_mw = poe_p * mw_f[None, :]
            e_ls_sg = (p_sg * ls_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            e_la_sg = (p_sg * la_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            e_lw_sg = (p_sg * lw_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            e_ls_mw = (p_mw * ls_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            e_la_mw = (p_mw * la_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            e_lw_mw = (p_mw * lw_t).sum(dim=-1, dtype=torch.float64).cpu().numpy()
            p_poe_mw = p_mw.sum(dim=-1, dtype=torch.float64).cpu().numpy()

            p_poe_y = poe_p[rows_t, yc_t].double().cpu().numpy()
            ls_y = ls_t[rows_t, yc_t].double().cpu().numpy()
            la_y = la_t[rows_t, yc_t].double().cpu().numpy()
            lw_y = lw_t[rows_t, yc_t].double().cpu().numpy()
            del poe_p, p_sg, p_mw, ls_t, la_t, lw_t

            p_s_y = np.exp(ls_y)
            p_a_y = np.exp(la_y)
            p_w_y = np.exp(lw_y)
            y_mw = mw_np[y_all[s0:s1]]
            y_sg = 1.0 - y_mw

            m_c = m_all[s0:s1]
            g_c = gam_all[s0:s1]
            p_lin_y = pi_s_all[s0:s1] * p_s_y + pi_a_all[s0:s1] * p_a_y + pi_w_all[s0:s1] * p_w_y
            p_core_y = (1.0 - m_c) * p_poe_y + m_c * p_lin_y
            p_y = np.maximum((1.0 - g_c) * p_core_y + g_c * p_ind_y[s0:s1], 1e-30)

            tot_nll -= float(np.log(p_y).sum())
            inv_py = 1.0 / p_y

            c_poe = (1.0 - g_c) * (1.0 - m_c) * p_poe_y * inv_py
            da[s0:s1, 0] = -c_poe * (y_sg * ls_y - e_ls_sg) * sig0[s0:s1]
            da[s0:s1, 1] = -c_poe * (y_sg * la_y - e_la_sg) * sig1[s0:s1]
            da[s0:s1, 2] = -c_poe * (y_sg * lw_y - e_lw_sg) * sig2[s0:s1]
            da[s0:s1, 3] = -c_poe * (y_mw * ls_y - e_ls_mw) * sig3[s0:s1]
            da[s0:s1, 4] = -c_poe * (y_mw * la_y - e_la_mw) * sig4[s0:s1]
            da[s0:s1, 5] = -c_poe * (y_mw * lw_y - e_lw_mw) * sig5[s0:s1]
            da[s0:s1, 6] = -c_poe * (y_mw - p_poe_mw)
            da[s0:s1, 7] = -(1.0 - g_c) * (p_lin_y - p_poe_y) * inv_py * m_c * (1.0 - m_c)
            da[s0:s1, 8] = -(1.0 - g_c) * m_c * inv_py * pi_a_all[s0:s1] * (p_a_y - p_lin_y)
            da[s0:s1, 9] = -(1.0 - g_c) * m_c * inv_py * pi_w_all[s0:s1] * (p_w_y - p_lin_y)
            da[s0:s1, 10] = -(p_ind_y[s0:s1] - p_core_y) * inv_py * (
                0.5 * has_ind[s0:s1] * gam_sig[s0:s1] * (1.0 - gam_sig[s0:s1])
            )

        inv_n = 1.0 / float(max(tot_n, 1))
        reg_w = w_g.copy()
        reg_w[:, 0] = 0.0  # unregularized biases, L2 1e-4 on W[:, 1:]
        loss = tot_nll * inv_n + 0.5 * lam_slope * float(np.sum(reg_w * reg_w))
        grad_w = (da.T @ g_all) * inv_n + lam_slope * reg_w
        return float(loss), grad_w.ravel().astype(np.float64)

    def _eval_stream_val_nll(self, dev_val_docs: Sequence[np.ndarray]) -> tuple[float, float, float, float]:
        tot_tok = 0
        s_comb = 0.0
        s_s2b = 0.0
        s_acbl = 0.0
        s_wkn = 0.0
        for d in dev_val_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
            p_acbl, _, ind_t, ind_p, ind_l, t1, t2 = self.acbl.predict_doc_probs_and_h(arr)
            p_wkn = self.wkn.predict_doc_probs(arr)
            ctx_f = self._doc_ctx_flags(arr)
            g_f = np.empty((ln, 24), dtype=np.float64)
            _run_parallel_chunks(
                _compute_s6b_gate_features_range, ln, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f, g_f
            )
            p_comb = np.empty((ln, self.vocab_size), dtype=np.float32)
            _run_parallel_chunks(
                _apply_s6b_combiner_range, ln, p_s2b, p_acbl, p_wkn, self.is_mw,
                ind_t, ind_p, ind_l, g_f, self.W_gate, p_comb,
            )
            rows = np.arange(ln)
            s_comb -= float(np.log(np.maximum(p_comb[rows, arr].astype(np.float64), 1e-30)).sum())
            s_s2b -= float(np.log(np.maximum(p_s2b[rows, arr].astype(np.float64), 1e-30)).sum())
            s_acbl -= float(np.log(np.maximum(p_acbl[rows, arr].astype(np.float64), 1e-30)).sum())
            s_wkn -= float(np.log(np.maximum(p_wkn[rows, arr].astype(np.float64), 1e-30)).sum())
            tot_tok += ln
        inv = 1.0 / float(max(tot_tok, 1))
        return s_comb * inv, s_s2b * inv, s_acbl * inv, s_wkn * inv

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

        max_toks = int(self.cfg.s6b_max_dev_tokens)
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
        lp_wkn_f16 = np.empty((tot_n, v), dtype=np.float16)
        g_all = np.empty((tot_n, 24), dtype=np.float64)
        y_all = np.empty(tot_n, dtype=np.int64)
        p_ind_y = np.zeros(tot_n, dtype=np.float64)
        has_ind = np.zeros(tot_n, dtype=np.float64)

        pos = 0
        for arr in chosen:
            ln = len(arr)
            p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
            p_acbl, _, ind_t, ind_p, ind_l, t1, t2 = self.acbl.predict_doc_probs_and_h(arr)
            p_wkn = self.wkn.predict_doc_probs(arr)
            ctx_f = self._doc_ctx_flags(arr)

            lp_s2b_f16[pos : pos + ln] = np.log(np.maximum(p_s2b, 1e-30)).astype(np.float16)
            lp_acbl_f16[pos : pos + ln] = np.log(np.maximum(p_acbl, 1e-30)).astype(np.float16)
            lp_wkn_f16[pos : pos + ln] = np.log(np.maximum(p_wkn, 1e-30)).astype(np.float16)
            _run_parallel_chunks(
                _compute_s6b_gate_features_range,
                ln, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f, g_all[pos : pos + ln],
            )
            y_all[pos : pos + ln] = arr.astype(np.int64)
            for i in range(ln):
                il = int(ind_l[i])
                if il > 0:
                    ind_sum = float(ind_p[i, :il].sum())
                    if ind_sum > 1e-30:
                        has_ind[pos + i] = 1.0
                        yt = int(arr[i])
                        acc_p = 0.0
                        for j in range(il):
                            if int(ind_t[i, j]) == yt:
                                acc_p += float(ind_p[i, j])
                        p_ind_y[pos + i] = acc_p / ind_sum
            pos += ln

        x0 = self.W_gate.ravel().astype(np.float64, copy=True)
        res = scipy.optimize.minimize(
            lambda x: self.combiner_loss_and_grad(
                x, lp_s2b_f16, lp_acbl_f16, lp_wkn_f16, g_all, y_all, p_ind_y, has_ind, lam_slope=1e-4
            ),
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-8.0, 8.0)] * 264,
            options={"maxiter": int(self.cfg.s6b_max_iter), "ftol": 1e-9, "gtol": 1e-7},
        )
        self.W_gate = np.ascontiguousarray(res.x.reshape(11, 24), dtype=np.float64)

        # Immediately release 160K x 3 dev cache (`~15.7 GiB`) BEFORE validation!
        del lp_s2b_f16, lp_acbl_f16, lp_wkn_f16, g_all, y_all, p_ind_y, has_ind
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # Disjoint dev_m5_val streaming check + fail-safe no-op guard
        val_comb, val_s2b, val_acbl, val_wkn = self._eval_stream_val_nll(dev_m5_val)
        singles = [("s2b", val_s2b), ("acbl", val_acbl), ("wkn", val_wkn)]
        best_single_name, best_single_val = min(singles, key=lambda kv: kv[1])
        if val_comb < best_single_val - 1e-6:
            self.fallback_mode = None
        else:
            self.fallback_mode = best_single_name

        self.fit_diagnostics = {
            "n_params": 264,
            "dev_fit_tokens_used": int(tot_n),
            "lbfgs_nit": int(res.nit),
            "lbfgs_fun": float(res.fun),
            "val_nll_s2b": float(val_s2b),
            "val_nll_acbl": float(val_acbl),
            "val_nll_wkn": float(val_wkn),
            "val_nll_comb": float(val_comb),
            "fallback_mode": self.fallback_mode,
            "W_gate_bias": self.W_gate[:, 0].tolist(),
            "fit_secs": round(time.perf_counter() - t0, 2),
        }
        if tot_n >= 20_000:
            print(
                f"[s6_b] 4-expert MW combiner fit ({tot_n:,} dev tok, nit={res.nit}): "
                f"val_nll s2b={val_s2b:.5f} acbl={val_acbl:.5f} wkn={val_wkn:.5f} comb={val_comb:.5f} "
                f"fallback={self.fallback_mode} ({time.perf_counter() - t0:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

    def predict_doc_probs_and_h(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.acbl.cfg.d_out), dtype=np.float32),
            )
        p_acbl, h_f32, ind_t, ind_p, ind_l, t1, t2 = self.acbl.predict_doc_probs_and_h(arr)
        if self.fallback_mode == "acbl":
            return p_acbl, h_f32
        if self.fallback_mode == "wkn":
            return np.ascontiguousarray(self.wkn.predict_doc_probs(arr), dtype=np.float32), h_f32
        p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
        if self.fallback_mode == "s2b":
            return np.ascontiguousarray(p_s2b, dtype=np.float32), h_f32
        p_wkn = self.wkn.predict_doc_probs(arr)
        ctx_f = self._doc_ctx_flags(arr)
        g_f = np.empty((n, 24), dtype=np.float64)
        _run_parallel_chunks(
            _compute_s6b_gate_features_range, n, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f, g_f
        )
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_s6b_combiner_range, n, p_s2b, p_acbl, p_wkn, self.is_mw,
            ind_t, ind_p, ind_l, g_f, self.W_gate, p_out,
        )
        return p_out, h_f32

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p_out, _ = self.predict_doc_probs_and_h(doc_tokens)
        return p_out

    def reset_batch(self, batch_size: int) -> None:
        b = int(batch_size)
        self.s2b.reset_batch(b)
        self.acbl.reset_batch(b)
        self.wkn.reset_batch(b)
        self._st_q_open = np.zeros(b, dtype=np.int32)
        self._st_p_depth = np.zeros(b, dtype=np.int32)
        self._st_in_head = np.zeros(b, dtype=np.int32)
        self._st_prev_mw = np.zeros(b, dtype=np.int32)
        self._st_sent_start = np.ones(b, dtype=np.int32)
        self._st_prev_sp = np.zeros(b, dtype=np.int32)

    def step_predict_batch_and_h(self, active_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        b_act = len(idx)
        if b_act == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty((0, self.acbl.cfg.d_out), dtype=np.float32),
            )
        p_acbl, h_f32, ind_t, ind_p, ind_l, t1, t2 = self.acbl.step_predict_batch_and_h(idx)
        if self.fallback_mode == "acbl":
            return p_acbl, h_f32
        if self.fallback_mode == "wkn":
            return np.ascontiguousarray(self.wkn.step_predict_batch(idx), dtype=np.float32), h_f32
        p_s2b, ko, cl = self.s2b.step_predict_components(idx.astype(np.int32))
        if self.fallback_mode == "s2b":
            return np.ascontiguousarray(p_s2b, dtype=np.float32), h_f32
        p_wkn = self.wkn.step_predict_batch(idx)

        assert (
            self._st_q_open is not None
            and self._st_p_depth is not None
            and self._st_in_head is not None
            and self._st_prev_mw is not None
            and self._st_sent_start is not None
            and self._st_prev_sp is not None
        )
        ctx_f = np.empty((b_act, 6), dtype=np.float64)
        ctx_f[:, 0] = (self._st_q_open[idx] != 0).astype(np.float64)
        ctx_f[:, 1] = np.minimum(0.5 * self._st_p_depth[idx].astype(np.float64), 2.0)
        ctx_f[:, 2] = (self._st_in_head[idx] != 0).astype(np.float64)
        ctx_f[:, 3] = (self._st_prev_mw[idx] != 0).astype(np.float64)
        ctx_f[:, 4] = (self._st_sent_start[idx] != 0).astype(np.float64)
        ctx_f[:, 5] = (self._st_prev_sp[idx] != 0).astype(np.float64)

        g_f = np.empty((b_act, 24), dtype=np.float64)
        _run_parallel_chunks(
            _compute_s6b_gate_features_range, b_act, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f, g_f
        )
        p_out = np.empty((b_act, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_s6b_combiner_range, b_act, p_s2b, p_acbl, p_wkn, self.is_mw,
            ind_t, ind_p, ind_l, g_f, self.W_gate, p_out,
        )
        return p_out, h_f32

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p_out, _ = self.step_predict_batch_and_h(active_idx)
        return p_out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int64)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        self.s2b.step_observe_batch(idx.astype(np.int32), toks)
        self.acbl.step_observe_batch(idx, toks)
        self.wkn.step_observe_batch(idx, toks)

        assert (
            self._st_q_open is not None
            and self._st_p_depth is not None
            and self._st_in_head is not None
            and self._st_prev_mw is not None
            and self._st_sent_start is not None
            and self._st_prev_sp is not None
        )
        for bi in range(len(idx)):
            slot = int(idx[bi])
            w = int(toks[bi])
            q = (int(self._st_q_open[slot]) + int(self._tok_delta_quote[w])) & 1
            pd = int(self._st_p_depth[slot]) + int(self._tok_delta_paren[w])
            if pd < 0:
                pd = 0
            ih = int(self._st_in_head[slot])
            if self._tok_has_nl[w] != 0:
                ih = 0
                q = 0
                pd = 0
            if self._tok_is_heading[w] != 0:
                ih = 1
            self._st_q_open[slot] = q
            self._st_p_depth[slot] = pd
            self._st_in_head[slot] = ih
            self._st_prev_mw[slot] = int(self.is_mw[w])
            self._st_sent_start[slot] = 1 if self._tok_is_sent_end[w] != 0 else 0
            self._st_prev_sp[slot] = int(self._tok_ends_space[w])


# ---------------------------------------------------------------------------
# ResidualOutputPolishV2Predictor (`s6_c_acbl_v2_polish`, Strictly Convex ~168K)
# ---------------------------------------------------------------------------

class ResidualOutputPolishV2Predictor:
    """Strictly convex constituent-bias + bilinear output polish (`s6_c_acbl_v2_polish`, `tier="tier1"`).

    `logits = log(p_comb) + (h_t @ M_res.T) @ V_eff.T + db_tok + db_first[sf] + db_last[sl]`
    Warm-started descending across `s6c_lambdas = (0.3, 0.1, 0.03, 0.01)` on `<= 320K` `dev_m5_fit`,
    cache immediately freed, followed by ONE chunked (`<= 2,048`) streaming pass over `dev_m5_val`
    selecting `(lam, eta)` with exact `eta = 0.0` no-op guard.
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        combiner: ContextGatedV2CombinerPredictor,
        cfg: Optional[ACBLv2Config] = None,
        name: str = "s6_c_acbl_v2_polish",
    ) -> None:
        self.combiner = combiner
        self.acbl = combiner.acbl
        self.cfg = cfg if cfg is not None else combiner.cfg
        self.name = name
        self._device = combiner._device
        self.device: str = combiner.device
        self.vocab_size: int = int(combiner.vocab_size)
        self.d_out: int = int(self.acbl.cfg.d_out)
        self.sf_id: np.ndarray = self.acbl.sf_id
        self.sl_id: np.ndarray = self.acbl.sl_id
        self.n_sf: int = int(self.acbl.n_sf)
        self.n_sl: int = int(self.acbl.n_sl)

        self.M_res: np.ndarray = np.zeros((self.d_out, self.d_out), dtype=np.float64)
        self.db_tok: np.ndarray = np.zeros(self.vocab_size, dtype=np.float64)
        self.db_first: np.ndarray = np.zeros(self.n_sf, dtype=np.float64)
        self.db_last: np.ndarray = np.zeros(self.n_sl, dtype=np.float64)
        self.db_eff: np.ndarray = np.zeros(self.vocab_size, dtype=np.float64)
        self.selected_eta: float = 0.0
        self.selected_lam: float = float(self.cfg.s6c_lambdas[0])
        self.is_noop: bool = True

        self._M_res_T_f32: Optional[torch.Tensor] = None
        self._M_res_T_f64: Optional[torch.Tensor] = None
        self._db_eff_f32: Optional[torch.Tensor] = None
        self._db_eff_f64: Optional[torch.Tensor] = None
        self.fit_diagnostics: dict[str, Any] = {}

    def _sync_adapter_tensors(self) -> None:
        self.db_eff = _fold_piece_bias_1d_f64(
            self.db_tok, self.db_first, self.db_last, self.sf_id, self.sl_id
        )
        mt = np.ascontiguousarray(self.M_res.T, dtype=np.float64)
        self._M_res_T_f64 = torch.from_numpy(mt).to(self._device, dtype=torch.float64).contiguous()
        self._M_res_T_f32 = self._M_res_T_f64.to(dtype=torch.float32).contiguous()
        self._db_eff_f64 = torch.from_numpy(np.ascontiguousarray(self.db_eff, dtype=np.float64)).to(
            self._device, dtype=torch.float64
        ).contiguous()
        self._db_eff_f32 = self._db_eff_f64.to(dtype=torch.float32).contiguous()

    def _unpack_x(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_out = self.d_out
        v = self.vocab_size
        o = 0
        nm = d_out * d_out
        m_np = x_flat[o : o + nm].reshape(d_out, d_out)
        o += nm
        db_t = x_flat[o : o + v]
        o += v
        db_f = x_flat[o : o + self.n_sf]
        o += self.n_sf
        db_l = x_flat[o : o + self.n_sl]
        return m_np, db_t, db_f, db_l

    def adapter_loss_and_grad(
        self,
        x_flat: np.ndarray,
        lp_comb: np.ndarray,
        h_all: np.ndarray,
        y_all: np.ndarray,
        v_eff_t: torch.Tensor,
        v_eff_T: torch.Tensor,
        lam: float,
        *,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact strictly convex `(loss, grad)` over `(M_res, db_tok, db_first, db_last)`."""
        tot_n = len(y_all)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        chunk = int(self.cfg.gpu_chunk_tokens)
        d_out = self.d_out
        v = self.vocab_size

        m_np, db_t_np, db_f_np, db_l_np = self._unpack_x(x_flat)
        db_eff_np = _fold_piece_bias_1d_f64(db_t_np, db_f_np, db_l_np, self.sf_id, self.sl_id)

        m_T_t = torch.from_numpy(np.ascontiguousarray(m_np.T)).to(dev, dtype=tdtype)
        db_t = torch.from_numpy(np.ascontiguousarray(db_eff_np)).to(dev, dtype=tdtype)
        g_m = torch.zeros((d_out, d_out), dtype=torch.float64, device=dev)
        g_db = torch.zeros((v,), dtype=torch.float64, device=dev)
        tot_nll_gpu = torch.zeros((), dtype=torch.float64, device=dev)

        for s0 in range(0, tot_n, chunk):
            s1 = min(tot_n, s0 + chunk)
            mc = s1 - s0
            lp_c = torch.from_numpy(lp_comb[s0:s1]).to(dev, dtype=tdtype)
            h_c = torch.from_numpy(h_all[s0:s1]).to(dev, dtype=tdtype)
            y_c = torch.from_numpy(y_all[s0:s1]).to(dev, dtype=torch.long)
            rows_c = torch.arange(mc, device=dev)

            logits = lp_c + ((h_c @ m_T_t) @ v_eff_T) + db_t[None, :]
            log_p = F.log_softmax(logits, dim=-1)
            tot_nll_gpu -= log_p[rows_c, y_c].double().sum()
            e_c = log_p.exp_()
            e_c[rows_c, y_c] -= 1.0
            g_db += e_c.double().sum(dim=0)
            g_u = e_c @ v_eff_t
            g_m += (g_u.t() @ h_c).double()
            del logits, e_c, g_u

        inv_n = 1.0 / float(max(tot_n, 1))
        loss = float(tot_nll_gpu.item()) * inv_n + 0.5 * lam * float(np.dot(x_flat, x_flat))
        gm_np = g_m.cpu().numpy() * inv_n + lam * m_np
        gdb_eff = g_db.cpu().numpy() * inv_n
        gdb_t = gdb_eff + lam * db_t_np
        gdb_f = (
            _gather_piece_grad_1d_f64(gdb_eff, self.sf_id, self.n_sf) + lam * db_f_np
            if self.n_sf > 0
            else np.empty(0, dtype=np.float64)
        )
        gdb_l = (
            _gather_piece_grad_1d_f64(gdb_eff, self.sl_id, self.n_sl) + lam * db_l_np
            if self.n_sl > 0
            else np.empty(0, dtype=np.float64)
        )
        grad = np.concatenate([gm_np.ravel(), gdb_t, gdb_f, gdb_l]).astype(np.float64)
        return float(loss), grad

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
                and self._db_eff_f64 is not None
                and self.acbl._V_out_t_f64 is not None
            )
            ht = torch.from_numpy(np.ascontiguousarray(h_f32, dtype=np.float64)).to(dev)
            u_t = det_mm(ht, self._M_res_T_f64, chunk_rows=cr)
            delta = (det_mm(u_t, self.acbl._V_out_t_f64, chunk_rows=cr) + self._db_eff_f64[None, :]).cpu().numpy()
        else:
            assert (
                self._M_res_T_f32 is not None
                and self._db_eff_f32 is not None
                and self.acbl._V_out_t_f32 is not None
            )
            ht = torch.from_numpy(np.ascontiguousarray(h_f32, dtype=np.float32)).to(dev)
            u_t = det_mm(ht, self._M_res_T_f32, chunk_rows=cr)
            delta = (det_mm(u_t, self.acbl._V_out_t_f32, chunk_rows=cr) + self._db_eff_f32[None, :]).double().cpu().numpy()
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

        max_toks = int(self.cfg.s6c_max_dev_tokens)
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
        v_eff_t = torch.from_numpy(np.ascontiguousarray(self.acbl.V_eff)).to(dev, dtype=tdtype)
        v_eff_T = v_eff_t.t().contiguous()
        n_params = d_out * d_out + v + self.n_sf + self.n_sl

        # 1. Solve all lambda candidates descending on `dev_m5_fit`
        lams_desc = sorted([float(x) for x in self.cfg.s6c_lambdas], reverse=True)
        x_warm = np.zeros(n_params, dtype=np.float64)
        solved_cands: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for lam in lams_desc:
            res = scipy.optimize.minimize(
                lambda x, _l=lam: self.adapter_loss_and_grad(
                    x, lp_comb_f16, h_all_f32, y_all, v_eff_t, v_eff_T, _l
                ),
                x_warm,
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": int(self.cfg.s6c_max_iter),
                    "maxcor": int(self.cfg.lbfgs_maxcor),
                    "ftol": 1e-9,
                    "gtol": 1e-7,
                },
            )
            x_warm = np.ascontiguousarray(res.x, dtype=np.float64).copy()
            cm, cdt, cdf, cdl = self._unpack_x(x_warm)
            solved_cands.append((lam, int(res.nit), cm.copy(), cdt.copy(), cdf.copy(), cdl.copy()))

        # Immediately release 320K `dev_m5_fit` cache (`~10.5 GiB`) BEFORE streaming `dev_m5_val`!
        del lp_comb_f16, h_all_f32, y_all, v_eff_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # 2. ONE single chunked (`<= 2,048`) streaming pass over disjoint `dev_m5_val`
        eta_grid = [float(e) for e in self.cfg.s6c_eta_grid]
        n_cands = len(solved_cands)
        mt_tensors = [
            torch.from_numpy(np.ascontiguousarray(cm.T)).to(dev, dtype=tdtype)
            for (_, _, cm, _, _, _) in solved_cands
        ]
        db_tensors = [
            torch.from_numpy(
                np.ascontiguousarray(_fold_piece_bias_1d_f64(cdt, cdf, cdl, self.sf_id, self.sl_id))
            ).to(dev, dtype=tdtype)
            for (_, _, _, cdt, cdf, cdl) in solved_cands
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
                    delta = (ht @ mt_tensors[ci]) @ v_eff_T + db_tensors[ci][None, :]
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

        del mt_tensors, db_tensors, v_eff_T
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        inv_v = 1.0 / float(max(tot_v, 1))
        base_val_nll = base_nll_sum * inv_v
        best_val_nll = base_val_nll
        best_eta = 0.0
        best_lam = float(self.cfg.s6c_lambdas[0])
        best_m = np.zeros((d_out, d_out), dtype=np.float64)
        best_dt = np.zeros(v, dtype=np.float64)
        best_df = np.zeros(self.n_sf, dtype=np.float64)
        best_dl = np.zeros(self.n_sl, dtype=np.float64)
        cand_logs: list[dict[str, Any]] = []

        for ci, (lam, nit, cm, cdt, cdf, cdl) in enumerate(solved_cands):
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
                best_m = cm.copy()
                best_dt = cdt.copy()
                best_df = cdf.copy()
                best_dl = cdl.copy()

        self.selected_eta = best_eta
        self.selected_lam = best_lam
        self.is_noop = best_eta == 0.0
        self.M_res = np.ascontiguousarray(best_eta * best_m, dtype=np.float64)
        self.db_tok = np.ascontiguousarray(best_eta * best_dt, dtype=np.float64)
        self.db_first = np.ascontiguousarray(best_eta * best_df, dtype=np.float64)
        self.db_last = np.ascontiguousarray(best_eta * best_dl, dtype=np.float64)
        self._sync_adapter_tensors()

        self.fit_diagnostics = {
            "n_params": int(n_params),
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
                f"[s6_c] convex polish fit ({tot_n:,} dev tok, {n_params:,} params): "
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
