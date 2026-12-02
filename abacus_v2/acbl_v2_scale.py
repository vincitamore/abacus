"""Step 6B: Scaled `ACBL v2` (`wt103_v2_500m`, `100.7M` toks) + 5-Expert Fit-Deduped `Infini-Gram` Combiner + Convex Polish.

Implements the locked Stage 6B contract:
Strictly `tier="tier1"` (ZERO neural networks, ZERO hidden nonlinear activations, ZERO backpropagation,
ZERO SGD/Adam, ZERO `index_add_`/`scatter_add_`):
1. `ACBLv2ScalePredictor` (`s6b_a_acbl_v2_stand`, `d_out=384`, `n_lags=10`, `n_bilin_lags=6`):
   - 3-stage progressive corpus schedule `(15%, 35%, 100%)` with on-demand `FlatCorpusV2` build-and-free
     and constant-`N*lam` Bayesian regularization scaling (`lam_eff = lam_full * (N_full / N_active)`).
   - Eliminates the `90.2 GiB` raw `a_t` cache: computes `a_b_gpu` zero-bounce on GPU inside `Block Ops`
     and materializes projected `h_attn_f16 (N_active, d_attn)` (`12.89 GiB` on `100%`) before `sweep0/V`
     and immediately after every `Block Ops` for reuse across `Block Q`, `Block U`, and `Block V`.
   - Zero-bounce GPU throughput upgrades: fused `e_c.sum(dim=0, dtype=torch.float64)`,
     `fp16` H2D for `s_b` & `s_lag_b`, `fp16` D2H for `g_add_s_gpu` & `g_bil_s_gpu` in `Block U`
     (`902 -> 406 GB`), dynamic RAM-gated `H_f16` cache (`H_bytes < 0.65 * MemAvailable`) reused
     directly from final stage `Block V` into warm-started `polish/V` (`lam_v = 5e-8`).
   - Folded `(U_eff, Q_eff, V_eff)` + exact CPU `fp64` eval (`0.0` ULP batch == stream parity).
2. `ContextGated5ExpertCombinerPredictor` (`s6b_b_acbl_v2_gated`, `12 x 28 = 336` params):
   - Smooth `L-BFGS-B` combiner over `(p_s2b, p_acbl, p_wkn)` dense + `(p_ind, p_ig)` sparse:
     Step 6A's 24 dims (with  `in_head` fix) + 4 `Infini-Gram` dims (`zeroed` alongside
     `gamma_ig = 0.0` whenever `ig_len == 0`), separate strictly positive `softplus` single/MW PoE
     exponents, nested `gamma_ind = 0.5*sigmoid(row 10)` and `gamma_ig = 0.85*sigmoid(row 11)`.
   - Fit on `<= 160K` clean fit-deduped `dev_m5_fit`, validated streaming over clean `dev_m5_val`.
3. `ResidualOutputPolish5ExpertPredictor` (`s6b_c_acbl_v2_polish`):
   - Strictly convex `(M_res, db_tok, db_first, db_last)` on `<= 320K` clean fit-deduped `dev_m5_fit`,
     single-pass `<= 2,048`-tok chunked streaming selection over clean `dev_m5_val` (`eta=0.0` guard).
"""

from __future__ import annotations

import gc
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
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .acbl import (
    _build_batch_lag_ids_numba,
    _build_doc_batches,
    _build_h_eval_rows_range,
    _combine_log_p_plus_delta_range,
    _det_slice,
    _eye_rect,
)
from .acbl_features import (
    BILIN_STATE_IDX,
    N_STATE_CHANNELS,
    accumulate_state_adjoints_f64,
    compute_doc_batch_states_f32,
    compute_doc_batch_states_f64,
    scatter_batch_grad_csr_f64,
)
from .acbl_v2 import (
    ACBLv2Config,
    ACBLv2Predictor,
    _fold_piece_bias_1d_f64,
    _gather_piece_grad_1d_f64,
    _gather_piece_grad_2d_f64,
    _scan_doc_ctx_flags_f64,
    _sigmoid_f64,
    _softplus_f64,
)
from .acbl_v2_features import (
    ATTN_DK,
    ATTN_TOPK,
    ATTN_V2_HEAD_PARAMS,
    ATTN_W1,
    ATTN_W2,
    Z_DIM_V2,
    FlatCorpusV2,
    _normalize_u_keys_f64,
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    compute_doc_batch_attn_v2_f32,
)
from .dasan import _canonical_sign_np, configure_determinism, det_mm, use_f64_inference
from .dedup_gate import InfiniGramStreamState, query_doc_ig_sparse
from .infinigram_sa import ReversedSuffixArrayIndex
from .oof_logitboost import _rss_gb, _run_parallel_chunks
from .residual_maxent import split_dev_docs
from .sparse_skip import CompositionalSparsePredictor
from .word_boundary_kn import (
    VocabPieceMap,
    WordBoundaryKNPredictor,
    build_vocab_piece_map,
)


# ---------------------------------------------------------------------------
# Available Host RAM Helper (Linux `/proc/meminfo` + Windows fallback)
# ---------------------------------------------------------------------------

def _h2d_cast(arr: np.ndarray, dev: torch.device, tdtype: torch.dtype) -> torch.Tensor:
    """Upload array to `dev` in native storage dtype, then cast on-device (ZERO CPU fp16<->fp32!)."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if dev.type == "cuda":
        return t.to(dev).to(dtype=tdtype)
    return t.to(dtype=tdtype)


def _build_is_doc_start_mask(b_tok: int, ds_b: np.ndarray) -> np.ndarray:
    """Return `(b_tok,) uint8` mask with `1` at every document start inside `ds_b`."""
    mask = np.zeros(b_tok, dtype=np.uint8)
    for d_i in range(len(ds_b) - 1):
        pos = int(ds_b[d_i])
        if 0 <= pos < b_tok:
            mask[pos] = 1
    return mask


def _available_ram_bytes() -> int:
    """Return available system host RAM in bytes for dynamic `H_f16` cache gating (` §1c`)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return int(st.ullAvailPhys)
    except Exception:
        pass
    return 8 * (1024 ** 3)


def _select_progressive_docs(docs: Sequence[np.ndarray], frac: float) -> list[np.ndarray]:
    """Deterministic evenly-spaced whole-doc subset matching target fraction `frac in (0, 1]`."""
    n = len(docs)
    if frac >= 0.999 or n <= 1:
        return [np.ascontiguousarray(d, dtype=np.int32) for d in docs]
    k = max(1, min(n, int(round(float(n) * float(frac)))))
    idx = np.linspace(0, n - 1, k, dtype=np.int64)
    # Deduplicate while preserving ascending order
    seen: set[int] = set()
    out: list[np.ndarray] = []
    for i in idx:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            out.append(np.ascontiguousarray(docs[ii], dtype=np.int32))
    return out


# ---------------------------------------------------------------------------
# Stage 6B Configuration (`–§2`)
# ---------------------------------------------------------------------------

@dataclass
class ACBLv2ScaleConfig(ACBLv2Config):
    # Stage 6B capacity (`d_out = 384`, wider lags `10 / 6`)
    d_u: int = 224
    d_add: int = 224
    d_bilin: int = 96
    d_attn: int = 64
    z_dim: int = Z_DIM_V2
    n_lags: int = 10
    n_bilin_lags: int = 6
    w1: int = ATTN_W1
    w2: int = ATTN_W2
    d_k: int = ATTN_DK
    top_k: int = ATTN_TOPK
    rep_window: int = 128

    # 3-Stage Progressive Schedule (`15% -> 35% -> 100%`, ` §1b`)
    stage_fracs: tuple[float, ...] = (0.15, 0.35, 1.0)
    sweep0_v_maxiter: int = 16
    stage_maxiters: tuple[tuple[int, int, int, int], ...] = (
        (10, 8, 10, 14),   # Stage 1 (15% = 15.1M toks): Ops, Q, U, V
        (8, 6, 8, 12),     # Stage 2 (35% = 35.2M toks): Ops, Q, U, V
        (6, 5, 6, 10),     # Stage 3 (100% = 100.7M toks): Ops, Q, U, V
    )
    final_v_polish_maxiter: int = 6
    polish_lam_v_grid: tuple[float, ...] = (5e-8,)  # warm-started polish vs sweep3 lam_v=1e-7 (!)

    # Full-corpus (`100%`) constant-N*lam Bayesian regularization
    lam_v: float = 1e-7
    lam_u: float = 3e-8
    lam_q: float = 3e-8
    lam_ops: float = 1.5e-7
    lam_b: float = 1e-9

    # GPU & Memory Gating
    doc_batch_tokens: int = 65_536
    gpu_chunk_tokens: int = 16_384
    attn_gpu_chunk_tokens: int = 4_096
    det_chunk_rows: int = 64
    h_cache_avail_ram_frac: float = 0.65
    a_cache_avail_ram_frac: float = 0.45
    use_fp16_gpu_transfers: bool = True

    # Stage 6B Expert & Dedup Hyperparameters
    wkn_max_order: int = 4
    ig_min_match_len: int = 7
    ig_max_match_len: int = 64
    ig_max_scan: int = 256
    dedup_match_len: int = 12
    dedup_max_frac: float = 0.15

    # Stage 6b (5-Expert Combiner) & Stage 6c (Convex Output Polish)
    s6b_max_dev_tokens: int = 160_000
    s6c_max_dev_tokens: int = 320_000
    s6b_max_iter: int = 60
    s6c_max_iter: int = 25
    s6c_lambdas: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01)
    s6c_eta_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    dev_eval_max_tokens: int = 131_072
    dev_fit_frac: float = 0.8

    seed: int = 20261127
    device: str = "cuda"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "ACBLv2ScaleConfig":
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
            stage_fracs=(0.5, 1.0),
            sweep0_v_maxiter=6,
            stage_maxiters=((5, 5, 5, 6), (5, 5, 5, 6)),
            final_v_polish_maxiter=4,
            polish_lam_v_grid=(5e-6,),
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-9,
            lbfgs_ftol=1e-10,
            use_jacobi_precond=True,
            lam_v=1e-5,
            lam_u=5e-6,
            lam_q=5e-6,
            lam_ops=1e-4,
            lam_b=1e-6,
            doc_batch_tokens=4_096,
            gpu_chunk_tokens=1_024,
            attn_gpu_chunk_tokens=1_024,
            det_chunk_rows=16,
            h_cache_avail_ram_frac=0.65,
            use_fp16_gpu_transfers=False,
            wkn_max_order=4,
            ig_min_match_len=3,
            ig_max_match_len=16,
            ig_max_scan=32,
            dedup_match_len=8,
            dedup_max_frac=0.15,
            s6b_max_dev_tokens=8_192,
            s6c_max_dev_tokens=8_192,
            s6b_max_iter=25,
            s6c_max_iter=10,
            s6c_lambdas=(0.1, 0.01),
            s6c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=8_192,
            dev_fit_frac=0.8,
            seed=20261127,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "ACBLv2ScaleConfig":
        gchunk = 8_192
        if device.startswith("cuda") and torch.cuda.is_available():
            try:
                tot_vram = int(torch.cuda.get_device_properties(0).total_memory)
                if tot_vram >= 32 * (1024 ** 3):
                    gchunk = 16_384
            except Exception:
                gchunk = 8_192
        return cls(
            d_u=224,
            d_add=224,
            d_bilin=96,
            d_attn=64,
            z_dim=Z_DIM_V2,
            n_lags=10,
            n_bilin_lags=6,
            w1=128,
            w2=512,
            d_k=64,
            top_k=32,
            rep_window=128,
            stage_fracs=(0.15, 0.35, 1.0),
            sweep0_v_maxiter=16,
            stage_maxiters=((10, 8, 10, 14), (8, 6, 8, 12), (6, 5, 6, 10)),
            final_v_polish_maxiter=6,
            polish_lam_v_grid=(5e-8,),
            lbfgs_maxcor=10,
            lbfgs_gtol=1e-9,
            lbfgs_ftol=1e-10,
            use_jacobi_precond=True,
            lam_v=1e-7,
            lam_u=3e-8,
            lam_q=3e-8,
            lam_ops=1.5e-7,
            lam_b=1e-9,
            doc_batch_tokens=65_536,
            gpu_chunk_tokens=gchunk,
            attn_gpu_chunk_tokens=4_096,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            h_cache_avail_ram_frac=0.65,
            use_fp16_gpu_transfers=True,
            wkn_max_order=4,
            ig_min_match_len=7,
            ig_max_match_len=64,
            ig_max_scan=256,
            dedup_match_len=12,
            dedup_max_frac=0.15,
            s6b_max_dev_tokens=160_000,
            s6c_max_dev_tokens=320_000,
            s6b_max_iter=60,
            s6c_max_iter=25,
            s6c_lambdas=(0.3, 0.1, 0.03, 0.01),
            s6c_eta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            dev_eval_max_tokens=131_072,
            dev_fit_frac=0.8,
            seed=20261127,
            device=device,
        )


# ---------------------------------------------------------------------------
# Zero-Bounce GPU Dual-Band W=512 Induction Kernel (Zero CPU Round-Trip!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_doc_batch_attn_v2_gpu_tensor(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    u_attn_t: torch.Tensor,         # (V+1, d_u) on dev
    u_key_t: torch.Tensor,          # (V+1, d_k) L2-normalized on dev
    *,
    w1: int,
    w2: int,
    top_k: int,
    chunk_tokens: int = 4_096,
    tdtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute `(B_tok, 2, d_u)` dual-band W=512 induction directly on device (ZERO `.cpu` bounce!).

    Matches `acbl_v2_features._compute_attn_v2_torch` verbatim (`sim_1(t-1, d)` reuse, exact
    `t - d < 2 -> sim_2 = 0.0`, top_k=32 softmax).
    """
    dev = u_attn_t.device
    n_tok = len(tok_ids_b)
    d_u = int(u_attn_t.shape[1])
    out = torch.zeros((n_tok, 2, d_u), device=dev, dtype=tdtype)
    if n_tok == 0:
        return out

    W1 = int(w1)
    W2 = int(w2)
    k1_cap = min(int(top_k), W1)
    k2_cap = min(int(top_k), W2)
    tau1, gam1 = ATTN_V2_HEAD_PARAMS[0]
    tau2, gam2 = ATTN_V2_HEAD_PARAMS[1]
    neg_inf = torch.tensor(-1e9, device=dev, dtype=tdtype)

    n_docs = max(0, len(doc_starts_b) - 1)
    doc_pos_np = np.empty(n_tok, dtype=np.int32)
    for di in range(n_docs):
        s, e = int(doc_starts_b[di]), int(doc_starts_b[di + 1])
        if e > s:
            doc_pos_np[s:e] = np.arange(e - s, dtype=np.int32)

    d_vec2 = torch.arange(1, W2 + 1, device=dev, dtype=torch.long)
    log_lag2 = torch.log(d_vec2.to(dtype=tdtype))

    for c0 in range(0, n_tok, chunk_tokens):
        c1 = min(n_tok, c0 + chunk_tokens)
        ext_start = c0 - 1 if c0 > 0 else 0
        B_ext = c1 - ext_start
        pad_left = min(ext_start, W2 + 1)
        lo_pad = ext_start - pad_left

        tok_slice = torch.from_numpy(
            np.ascontiguousarray(tok_ids_b[lo_pad:c1], dtype=np.int64)
        ).to(device=dev)
        pos_b = torch.from_numpy(
            np.ascontiguousarray(doc_pos_np[c0:c1], dtype=np.int64)
        ).to(device=dev)
        local_ext = torch.arange(pad_left, pad_left + B_ext, device=dev, dtype=torch.long)
        local_t = local_ext[1:] if c0 > 0 else local_ext

        # Banded Q @ K^T GEMM: gather K_all ONCE -> single SGEMM -> exact lag gather!
        idx_q1_ext = torch.clamp(local_ext - 1, min=0)
        K_all = u_key_t[tok_slice]                           # (pad_left + B_ext, d_k)
        q1_ext = K_all[idx_q1_ext]                           # (B_ext, d_k)
        S_full = q1_ext @ K_all.t()                          # (B_ext, pad_left + B_ext)
        k_idx = torch.clamp(local_ext[:, None] - d_vec2[None, :] - 1, min=0)
        s1_ext = torch.gather(S_full, 1, k_idx)              # (B_ext, W2)
        del K_all, q1_ext, S_full, k_idx

        if c0 > 0:
            s1 = s1_ext[1:]
            s2_raw = s1_ext[:-1]
        else:
            s1 = s1_ext
            s2_raw = torch.cat([torch.zeros((1, W2), device=dev, dtype=tdtype), s1_ext[:-1]], dim=0)

        valid1 = pos_b[:, None] > d_vec2[None, :W1]
        valid2_lag = pos_b[:, None] > d_vec2[None, :]
        valid2_bi = pos_b[:, None] >= (d_vec2[None, :] + 2)
        ha_f = (pos_b >= 2)[:, None].to(dtype=tdtype)

        s2 = torch.where(valid2_bi, s2_raw, torch.zeros_like(s2_raw))
        sc1 = torch.where(valid1, tau1 * s1[:, :W1] - gam1 * log_lag2[None, :W1], neg_inf)
        sc2 = torch.where(valid2_lag, tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag2[None, :], neg_inf)

        top1_v, top1_idx = torch.topk(sc1, k=k1_cap, dim=-1, largest=True, sorted=True)
        top1_m = torch.gather(valid1, 1, top1_idx).to(dtype=tdtype)
        alpha1 = torch.softmax(top1_v, dim=-1) * top1_m
        alpha1 = (alpha1 / alpha1.sum(dim=-1, keepdim=True).clamp_min(1e-30)) * ha_f
        v1_pos = torch.clamp(local_t[:, None] - (top1_idx + 1), min=0)
        V1 = u_attn_t[tok_slice[v1_pos]]
        out[c0:c1, 0, :] = torch.bmm(alpha1.unsqueeze(1), V1).squeeze(1)
        del V1, top1_v, top1_idx, top1_m, alpha1

        top2_v, top2_idx = torch.topk(sc2, k=k2_cap, dim=-1, largest=True, sorted=True)
        top2_m = torch.gather(valid2_lag, 1, top2_idx).to(dtype=tdtype)
        alpha2 = torch.softmax(top2_v, dim=-1) * top2_m
        alpha2 = (alpha2 / alpha2.sum(dim=-1, keepdim=True).clamp_min(1e-30)) * ha_f
        v2_pos = torch.clamp(local_t[:, None] - (top2_idx + 1), min=0)
        V2 = u_attn_t[tok_slice[v2_pos]]
        out[c0:c1, 1, :] = torch.bmm(alpha2.unsqueeze(1), V2).squeeze(1)
        del V2, top2_v, top2_idx, top2_m, alpha2, s1_ext, s1, s2_raw, s2, sc1, sc2

    return out


# ---------------------------------------------------------------------------
# ACBLv2ScalePredictor (`s6b_a_acbl_v2_stand`, 539 MB Progressive + Zero-Bounce)
# ---------------------------------------------------------------------------

class ACBLv2ScalePredictor(ACBLv2Predictor):
    """539 MB-scaled `ACBL v2` (`s6b_a_acbl_v2_stand`, `tier="tier1"`, `exact_batch_stream_cdf=True`).

    Inherits exact constituent folding, summed-frequency Jacobi preconditioning, and CPU `fp64`
    `0.0` ULP doc/stream eval from `ACBLv2Predictor`; replaces the `90.2 GiB` raw `a_t` cache with
    zero-bounce GPU `Block Ops` + `12.89 GiB` projected `h_attn_f16`, adds `fp16` state H2D &
    `Block U` D2H, progressive `(15% -> 35% -> 100%)` on-demand corpus scheduling with constant
    `N*lam` scaling, and dynamic RAM-gated `H_f16` reuse into `polish/V`.
    """

    def __init__(
        self,
        cfg: Optional[ACBLv2ScaleConfig] = None,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
        name: str = "s6b_a_acbl_v2_stand",
    ) -> None:
        super().__init__(
            cfg=cfg if cfg is not None else ACBLv2ScaleConfig(),
            vocab_bytes=vocab_bytes,
            name=name,
        )
        self.cfg: ACBLv2ScaleConfig = self.cfg  # type: ignore[assignment]

    def _init_params(
        self,
        fit_docs: Sequence[np.ndarray],
        vocab_size: int,
        piece_map: VocabPieceMap,
        *,
        sppmi_flush_tokens: int = 2_000_000,
    ) -> None:
        """Memory-bounded streaming SPPMI-SVD init (`< 0.5 GiB` peak RAM on `100.7M` toks vs `~20 GiB`)."""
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

        uni = np.zeros(v, dtype=np.float64)
        c_mat = sp.csr_matrix((v, v), dtype=np.float64)
        rows_l: list[np.ndarray] = []
        cols_l: list[np.ndarray] = []
        vals_l: list[np.ndarray] = []
        buf_toks = 0
        lag_weights = (1.0, 0.5, 0.33, 0.25)

        def _flush_chunk() -> None:
            nonlocal c_mat, buf_toks
            if not rows_l:
                return
            chunk_csr = sp.csr_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(v, v),
                dtype=np.float64,
            )
            chunk_csr.sum_duplicates()
            c_mat = (c_mat + chunk_csr).tocsr()
            rows_l.clear()
            cols_l.clear()
            vals_l.clear()
            buf_toks = 0

        for d in fit_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            uni += np.bincount(arr, minlength=v)
            for lag_i, lw in enumerate(lag_weights, start=1):
                if ln > lag_i:
                    rows_l.append(arr[:-lag_i])
                    cols_l.append(arr[lag_i:])
                    vals_l.append(np.full(ln - lag_i, lw, dtype=np.float32))
            buf_toks += ln
            if buf_toks >= sppmi_flush_tokens:
                _flush_chunk()
        _flush_chunk()

        tot_tok = float(uni.sum())
        self.b = np.log((uni + 1.0) / (tot_tok + float(v))).astype(np.float64)

        row_s = np.asarray(c_mat.sum(axis=1)).ravel()
        col_s = np.asarray(c_mat.sum(axis=0)).ravel()
        tot_c = max(float(row_s.sum()), 1.0)
        coo = c_mat.tocoo()
        del c_mat
        denom = np.maximum(row_s[coo.row] * col_s[coo.col], 1e-12)
        sppmi = np.log(np.maximum((coo.data * tot_c) / denom, 1e-12)) - math.log(2.0)
        pm = sppmi > 0.0
        m_mat = sp.csr_matrix(
            (sppmi[pm].astype(np.float32), (coo.row[pm], coo.col[pm])),
            shape=(v, v),
            dtype=np.float32,
        )
        del coo, sppmi, pm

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

    def save_weights(self, path: str | Path) -> None:
        """Atomically persist fitted `fp64` weights (~148 MB @ V=16384) for `--reboot-safe` resume."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "d_u": int(self.cfg.d_u),
            "d_add": int(self.cfg.d_add),
            "d_bilin": int(self.cfg.d_bilin),
            "d_attn": int(self.cfg.d_attn),
            "n_lags": int(self.cfg.n_lags),
            "n_bilin_lags": int(self.cfg.n_bilin_lags),
            "n_sf": int(self.n_sf),
            "n_sl": int(self.n_sl),
            "fit_diagnostics": self.fit_diagnostics,
        }
        payload = self._snapshot_state()
        payload["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        with open(tmp_p, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp_p, out_p)

    def load_weights(
        self,
        path: str | Path,
        fit_docs: Sequence[np.ndarray],
        vocab_bytes: Sequence[bytes],
        *,
        piece_map: Optional[VocabPieceMap] = None,
    ) -> bool:
        """Restore exact `fp64` weights for `--reboot-safe` resume; returns False on shape mismatch."""
        in_p = Path(path)
        if not in_p.is_file():
            return False
        pmap = piece_map if piece_map is not None else build_vocab_piece_map(vocab_bytes)
        v = len(vocab_bytes)
        with np.load(in_p, allow_pickle=False) as zf:
            if "meta_json" not in zf:
                return False
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
            if (
                int(meta.get("vocab_size", -1)) != v
                or int(meta.get("d_u", -1)) != int(self.cfg.d_u)
                or int(meta.get("d_add", -1)) != int(self.cfg.d_add)
                or int(meta.get("d_bilin", -1)) != int(self.cfg.d_bilin)
                or int(meta.get("d_attn", -1)) != int(self.cfg.d_attn)
                or int(meta.get("n_lags", -1)) != int(self.cfg.n_lags)
                or int(meta.get("n_bilin_lags", -1)) != int(self.cfg.n_bilin_lags)
                or int(meta.get("n_sf", -1)) != int(pmap.n_shared_first)
                or int(meta.get("n_sl", -1)) != int(pmap.n_shared_last)
            ):
                return False
            snap = {k: np.ascontiguousarray(zf[k], dtype=np.float64) for k in zf.files if k != "meta_json"}

        self.vocab_size = v
        self.bos_id = v
        self.piece_map = pmap
        self.sf_id = np.ascontiguousarray(pmap.shared_first_id, dtype=np.int32)
        self.sl_id = np.ascontiguousarray(pmap.shared_last_id, dtype=np.int32)
        self.n_sf = int(pmap.n_shared_first)
        self.n_sl = int(pmap.n_shared_last)
        fit_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs if len(d) > 0]
        self.tables = build_vocab_syntax_tables_v2(vocab_bytes, fit_arrs)
        self._restore_state(snap)
        self.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
        self._fitted = True
        return True

    def _u_attn_gpu_pair(self, tdtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self._device
        u_t = torch.from_numpy(np.ascontiguousarray(self.U_attn)).to(dev, dtype=tdtype)
        u_key = _normalize_u_keys_f64(self.U_attn, int(self.cfg.d_k))
        u_key_t = torch.from_numpy(np.ascontiguousarray(u_key)).to(dev, dtype=tdtype)
        return u_t, u_key_t

    def _get_batch_attn_gpu(
        self,
        tok_b: np.ndarray,
        ds_b: np.ndarray,
        t0: int,
        t1: int,
        tdtype: torch.dtype,
        u_attn_t: Optional[torch.Tensor],
        u_key_t: Optional[torch.Tensor],
        attn_override_f64: Optional[np.ndarray],
    ) -> torch.Tensor:
        """Zero-bounce `(B_tok, 2, d_u)` tensor on `self._device` for `Block Ops` / `_build_h_attn_f16`."""
        dev = self._device
        if attn_override_f64 is not None:
            return torch.from_numpy(np.ascontiguousarray(attn_override_f64[t0:t1])).to(dev, dtype=tdtype)
        if dev.type == "cuda" and u_attn_t is not None and u_key_t is not None:
            return compute_doc_batch_attn_v2_gpu_tensor(
                tok_b,
                ds_b,
                u_attn_t,
                u_key_t,
                w1=int(self.cfg.w1),
                w2=int(self.cfg.w2),
                top_k=int(self.cfg.top_k),
                chunk_tokens=int(self.cfg.attn_gpu_chunk_tokens),
                tdtype=tdtype,
            )
        # CPU path: fast multi-threaded Numba kernel -> tensor
        a_np = compute_doc_batch_attn_v2_f32(
            tok_b,
            ds_b,
            self.U_attn,
            w1=int(self.cfg.w1),
            w2=int(self.cfg.w2),
            d_k=int(self.cfg.d_k),
            top_k=int(self.cfg.top_k),
            device="cpu",
        )
        return torch.from_numpy(a_np).to(dev, dtype=tdtype)

    def _pack_ops_scale(self, *, freeze_a: bool = False) -> np.ndarray:
        if not freeze_a:
            return self._pack_ops()
        return np.concatenate(
            [
                self.C.ravel(),
                self.M.ravel(),
                self.W_z.ravel(),
                self.B.ravel(),
                self.N.ravel(),
                self.G_z.ravel(),
            ]
        ).astype(np.float64, copy=True)

    def _unpack_ops_scale(self, x_flat: np.ndarray, *, freeze_a: bool = False) -> tuple[np.ndarray, ...]:
        if not freeze_a:
            return self._unpack_ops(x_flat)
        cfg = self.cfg
        d_u, d_add, d_bilin, z_dim = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.z_dim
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
        return c, m, wz, b_op, n_op, gz, self.A

    def _set_ops_from_flat_scale(self, x_flat: np.ndarray, *, freeze_a: bool = False) -> None:
        c, m, wz, b_op, n_op, gz, a_op = self._unpack_ops_scale(x_flat, freeze_a=freeze_a)
        self.C = np.ascontiguousarray(c, dtype=np.float64).copy()
        self.M = np.ascontiguousarray(m, dtype=np.float64).copy()
        self.W_z = np.ascontiguousarray(wz, dtype=np.float64).copy()
        self.B = np.ascontiguousarray(b_op, dtype=np.float64).copy()
        self.N = np.ascontiguousarray(n_op, dtype=np.float64).copy()
        self.G_z = np.ascontiguousarray(gz, dtype=np.float64).copy()
        if not freeze_a:
            self.A = np.ascontiguousarray(a_op, dtype=np.float64).copy()

    def _can_cache_raw_a_f16(self, n_tokens: int) -> bool:
        raw_a_bytes = int(n_tokens) * 2 * int(self.cfg.d_u) * 2
        avail = _available_ram_bytes()
        return float(raw_a_bytes) < float(self.cfg.a_cache_avail_ram_frac) * float(avail)

    @torch.no_grad()
    def _build_a_cache_f16(
        self,
        corpus: FlatCorpusV2,
        batches: list[tuple[int, int, np.ndarray]],
        *,
        attn_override_f64: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Materialize raw dual-band `a_cache_f16 (N_active, 2, d_u)` ONCE per stage (`Stages 1–2`)."""
        cfg = self.cfg
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        u_attn_t, u_key_t = self._u_attn_gpu_pair(tdtype) if dev.type == "cuda" else (None, None)

        a_cache = np.empty((corpus.n_tokens, 2, int(cfg.d_u)), dtype=np.float16)
        for t0, t1, ds_b in batches:
            b_tok = t1 - t0
            if b_tok <= 0:
                continue
            tok_b = np.ascontiguousarray(corpus.tok_ids[t0:t1], dtype=np.int32)
            a_gpu = self._get_batch_attn_gpu(
                tok_b, ds_b, t0, t1, tdtype, u_attn_t, u_key_t, attn_override_f64
            )
            a_cache[t0:t1] = a_gpu.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
            del a_gpu

        del u_attn_t, u_key_t
        return a_cache

    @torch.no_grad()
    def _project_h_attn_f16_from_a(self, a_cache_f16: np.ndarray) -> np.ndarray:
        """Project cached `a_cache_f16 (N, 2, d_u)` -> `h_attn_f16 (N, d_attn)` on GPU (`~1s`, zero `W=512`!)."""
        cfg = self.cfg
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)
        n_tok = int(a_cache_f16.shape[0])
        h_attn = np.empty((n_tok, int(cfg.d_attn)), dtype=np.float16)
        chunk = max(int(cfg.gpu_chunk_tokens), 16_384)
        for s0 in range(0, n_tok, chunk):
            s1 = min(n_tok, s0 + chunk)
            a_c = _h2d_cast(a_cache_f16[s0:s1], dev, tdtype)
            h_c = (a_c[:, 0, :] @ aop_t[0]) + (a_c[:, 1, :] @ aop_t[1])
            h_attn[s0:s1] = h_c.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
            del a_c, h_c
        del aop_t
        return h_attn

    def _save_stage_ckpt(
        self,
        path: Path,
        *,
        completed_stage: int,
        best_snap: dict[str, np.ndarray],
        best_dev_nll: float,
        best_polish_lam: float,
        polish_ran: bool,
        block_logs: list[dict[str, Any]],
        sweep_logs: list[dict[str, Any]],
        polish_logs: list[dict[str, Any]],
        elapsed_secs: float,
    ) -> None:
        """Atomically persist mid-stage checkpoint (`cur_*`, `best_*`, logs) for `--reboot-safe` resume."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = path.with_suffix(path.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "d_u": int(self.cfg.d_u),
            "d_add": int(self.cfg.d_add),
            "d_bilin": int(self.cfg.d_bilin),
            "d_attn": int(self.cfg.d_attn),
            "n_lags": int(self.cfg.n_lags),
            "n_bilin_lags": int(self.cfg.n_bilin_lags),
            "n_sf": int(self.n_sf),
            "n_sl": int(self.n_sl),
            "completed_stage": int(completed_stage),
            "best_dev_nll": float(best_dev_nll),
            "best_polish_lam": float(best_polish_lam),
            "polish_ran": bool(polish_ran),
            "block_logs": block_logs,
            "sweep_logs": sweep_logs,
            "polish_logs": polish_logs,
            "elapsed_secs": float(elapsed_secs),
        }
        payload: dict[str, np.ndarray] = {}
        for k, arr in self._snapshot_state().items():
            payload[f"cur_{k}"] = arr
        for k, arr in best_snap.items():
            payload[f"best_{k}"] = arr
        payload["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        with open(tmp_p, "wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp_p, path)

    def _load_latest_stage_ckpt(
        self,
        ckpt_dir: Path,
        max_stage: int,
        vocab_size: int,
        pmap: VocabPieceMap,
    ) -> Optional[dict[str, Any]]:
        """Load the highest valid `s6b_a_stage{k}_weights.npz` (`k = max_stage..0`) matching config."""
        for k in range(int(max_stage), -1, -1):
            cand = ckpt_dir / f"s6b_a_stage{k}_weights.npz"
            if not cand.is_file():
                continue
            try:
                with np.load(cand, allow_pickle=False) as zf:
                    if "meta_json" not in zf:
                        continue
                    meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
                    if (
                        int(meta.get("vocab_size", -1)) != int(vocab_size)
                        or int(meta.get("d_u", -1)) != int(self.cfg.d_u)
                        or int(meta.get("d_add", -1)) != int(self.cfg.d_add)
                        or int(meta.get("d_bilin", -1)) != int(self.cfg.d_bilin)
                        or int(meta.get("d_attn", -1)) != int(self.cfg.d_attn)
                        or int(meta.get("n_lags", -1)) != int(self.cfg.n_lags)
                        or int(meta.get("n_bilin_lags", -1)) != int(self.cfg.n_bilin_lags)
                        or int(meta.get("n_sf", -1)) != int(pmap.n_shared_first)
                        or int(meta.get("n_sl", -1)) != int(pmap.n_shared_last)
                    ):
                        continue
                    cur_snap = {
                        fn[4:]: np.ascontiguousarray(zf[fn], dtype=np.float64)
                        for fn in zf.files
                        if fn.startswith("cur_")
                    }
                    best_snap = {
                        fn[5:]: np.ascontiguousarray(zf[fn], dtype=np.float64)
                        for fn in zf.files
                        if fn.startswith("best_")
                    }
                    if not cur_snap or not best_snap:
                        continue
            except Exception:
                continue

            self.vocab_size = int(vocab_size)
            self.bos_id = int(vocab_size)
            self.piece_map = pmap
            self.sf_id = np.ascontiguousarray(pmap.shared_first_id, dtype=np.int32)
            self.sl_id = np.ascontiguousarray(pmap.shared_last_id, dtype=np.int32)
            self.n_sf = int(pmap.n_shared_first)
            self.n_sl = int(pmap.n_shared_last)
            self._restore_state(cur_snap)
            self._fitted = True
            return {
                "path": cand,
                "completed_stage": int(meta["completed_stage"]),
                "best_snap": best_snap,
                "best_dev_nll": float(meta["best_dev_nll"]),
                "best_polish_lam": float(meta.get("best_polish_lam", self.cfg.lam_v)),
                "polish_ran": bool(meta.get("polish_ran", False)),
                "block_logs": list(meta.get("block_logs", [])),
                "sweep_logs": list(meta.get("sweep_logs", [])),
                "polish_logs": list(meta.get("polish_logs", [])),
                "elapsed_secs": float(meta.get("elapsed_secs", 0.0)),
            }
        return None

    @torch.no_grad()
    def _build_h_attn_f16(
        self,
        corpus: FlatCorpusV2,
        batches: list[tuple[int, int, np.ndarray]],
        *,
        attn_override_f64: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Materialize projected `h_attn_f16 (N_active, d_attn)` (`12.89 GiB` @ `100.7M`, zero raw `a_t`!)."""
        cfg = self.cfg
        dev = self._device
        tdtype = torch.float64 if dev.type == "cpu" else torch.float32
        aop_t = torch.from_numpy(np.ascontiguousarray(self.A)).to(dev, dtype=tdtype)
        u_attn_t, u_key_t = self._u_attn_gpu_pair(tdtype) if dev.type == "cuda" else (None, None)

        h_attn = np.empty((corpus.n_tokens, int(cfg.d_attn)), dtype=np.float16)
        for t0, t1, ds_b in batches:
            b_tok = t1 - t0
            if b_tok <= 0:
                continue
            tok_b = np.ascontiguousarray(corpus.tok_ids[t0:t1], dtype=np.int32)
            a_gpu = self._get_batch_attn_gpu(
                tok_b, ds_b, t0, t1, tdtype, u_attn_t, u_key_t, attn_override_f64
            )
            h_b = (a_gpu[:, 0, :] @ aop_t[0]) + (a_gpu[:, 1, :] @ aop_t[1])
            h_attn[t0:t1] = h_b.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
            del a_gpu, h_b

        del aop_t, u_attn_t, u_key_t
        return h_attn

    def _compute_chunk_h_from_tensors(
        self,
        lag_ids_b: np.ndarray,
        s_b: np.ndarray,
        is_doc_start_b: np.ndarray,
        z_b: np.ndarray,
        h_att_c: torch.Tensor,          # (mc, d_attn) already on dev in tdtype!
        u_t: torch.Tensor,
        q_t: torch.Tensor,
        c_t: torch.Tensor,
        m_t: torch.Tensor,
        wz_t: torch.Tensor,
        b_t: torch.Tensor,
        n_t: torch.Tensor,
        gz_t: torch.Tensor,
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
        # Direct native-dtype H2D (ZERO NumPy scalar fp32<->fp16 cast!) + GPU-shifted BILIN_STATE_IDX=(1,4,5)
        s_c = _h2d_cast(s_b[s0:s1], dev, tdtype)
        bil_idx = list(BILIN_STATE_IDX)
        s_bil_cur = s_c[:, bil_idx, :]
        if s0 > 0:
            prev_seam = _h2d_cast(s_b[s0 - 1 : s0, bil_idx, :], dev, tdtype)
        else:
            prev_seam = torch.zeros((1, 3, s_c.shape[2]), device=dev, dtype=tdtype)
        sl_c = torch.cat([prev_seam, s_bil_cur[:-1]], dim=0)
        not_ds = torch.from_numpy((1 - is_doc_start_b[s0:s1]).astype(np.float32)).to(dev, dtype=tdtype)
        sl_c = sl_c * not_ds[:, None, None]
        z_c = _h2d_cast(z_b[s0:s1], dev, tdtype)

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

        h_c = torch.cat([h_add, h_bilin, h_att_c], dim=-1)
        if return_inputs:
            return h_c, r_bilin, q_lag0, lag_c, s_c, sl_c, z_c
        if return_lag_c:
            return h_c, r_bilin, q_lag0, lag_c
        return h_c, r_bilin, q_lag0

    @torch.no_grad()
    def _build_h_cache_f16_from_hattn(
        self,
        corpus: FlatCorpusV2,
        h_attn_f16: np.ndarray,
        batches: list[tuple[int, int, np.ndarray]],
    ) -> np.ndarray:
        """Build frozen `H_f16 (N_active, d_out)` from projected `h_attn_f16` (zero raw `a_t`!)."""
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
            ha_b = h_attn_f16[t0:t1]
            is_ds_b = _build_is_doc_start_mask(b_tok, ds_b)

            s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                h_att_c = _h2d_cast(ha_b[s0:s1], dev, tdtype)
                h_c, _, _ = self._compute_chunk_h_from_tensors(
                    lag_ids_b, s_b, is_ds_b, z_b, h_att_c,
                    u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t,
                    s0, s1, tdtype,
                )
                h_cache[t0 + s0 : t0 + s1] = (
                    h_c.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().numpy()
                )
                del h_c, h_att_c
            del s_b, lag_ids_b

        return h_cache

    @torch.no_grad()
    def _compute_sigma_h_sq_scale(
        self,
        corpus: FlatCorpusV2,
        h_attn_f16: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        h_cache_f16: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact `sigma_h_sq (d_out,)` from `h_cache_f16` or capped streaming pass using `h_attn_f16`."""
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
                    blk = torch.from_numpy(h_cache_f16[s0:s1]).double().numpy()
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
        u_attn_t, u_key_t = self._u_attn_gpu_pair(tdtype) if (h_attn_f16 is None and dev.type == "cuda") else (None, None)

        u_for_state = np.ascontiguousarray(u_eff, dtype=np.float32)
        sum_sq_gpu = torch.zeros((d_out,), dtype=torch.float64, device=dev)
        tot = 0
        gchunk = int(cfg.gpu_chunk_tokens)
        max_lag = cfg.max_lag
        max_probe = min(corpus.n_tokens, 524_288)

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
            is_ds_b = _build_is_doc_start_mask(b_tok, ds_b)
            a_gpu = (
                None
                if h_attn_f16 is not None
                else self._get_batch_attn_gpu(tok_b, ds_b, t0, t1, tdtype, u_attn_t, u_key_t, None)
            )
            s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                if h_attn_f16 is not None:
                    h_att_c = _h2d_cast(h_attn_f16[t0 + s0 : t0 + s1], dev, tdtype)
                else:
                    assert a_gpu is not None
                    h_att_c = (a_gpu[s0:s1, 0, :] @ aop_t[0]) + (a_gpu[s0:s1, 1, :] @ aop_t[1])
                h_c, _, _ = self._compute_chunk_h_from_tensors(
                    lag_ids_b, s_b, is_ds_b, z_b, h_att_c,
                    u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t,
                    s0, s1, tdtype,
                )
                sum_sq_gpu += (h_c.double() ** 2).sum(dim=0)
                del h_c, h_att_c
            tot += b_tok
            del s_b, lag_ids_b, a_gpu
            if tot >= max_probe:
                break

        return sum_sq_gpu.cpu().numpy() / float(max(tot, 1))

    def _compute_scale_precond(
        self,
        block_name: str,
        corpus: FlatCorpusV2,
        h_attn_f16: Optional[np.ndarray],
        batches: list[tuple[int, int, np.ndarray]],
        *,
        lam_scale: float = 1.0,
        lam_v_override: Optional[float] = None,
        h_cache_f16: Optional[np.ndarray] = None,
        freeze_a: bool = False,
    ) -> np.ndarray:
        """Exact summed-frequency diagonal Jacobi preconditioner with constant-`N*lam` scaled L2."""
        cfg = self.cfg
        v = self.vocab_size
        d_u, d_add, d_bilin, d_attn = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn

        n_fit = max(int(corpus.n_tokens), 1)
        inv_n = 1.0 / float(n_fit)
        cnt = np.bincount(corpus.tok_ids, minlength=v).astype(np.float64)
        p_v = np.maximum(cnt, 1.0) * inv_n
        p_var = p_v * (1.0 - p_v)
        n_docs = max(len(corpus.doc_starts) - 1, 1)
        f_u = np.concatenate([p_v, np.array([max(float(n_docs), 1.0) * inv_n], dtype=np.float64)])
        f_sf = np.maximum(_gather_piece_grad_1d_f64(p_v, self.sf_id, self.n_sf), inv_n) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
        f_sl = np.maximum(_gather_piece_grad_1d_f64(p_v, self.sl_id, self.n_sl), inv_n) if self.n_sl > 0 else np.empty(0, dtype=np.float64)

        if block_name == "V":
            lam_v_eff = float(cfg.lam_v * lam_scale if lam_v_override is None else lam_v_override)
            lam_b_eff = float(cfg.lam_b) * lam_scale
            sigma_h_sq = self._compute_sigma_h_sq_scale(
                corpus, h_attn_f16, batches, h_cache_f16=h_cache_f16
            )
            sig_eff = np.maximum(sigma_h_sq[None, :], 1e-3)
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
            s_b = 1.0 / np.sqrt(p_v + lam_b_eff)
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
            lam_u_eff = float(cfg.lam_u) * lam_scale
            s_tok = np.repeat(1.0 / np.sqrt(f_u * kappa_u + lam_u_eff), d_u)
            s_sf = np.repeat(1.0 / np.sqrt(f_sf * kappa_u + lam_u_eff), d_u) if self.n_sf > 0 else np.empty(0, dtype=np.float64)
            s_sl = np.repeat(1.0 / np.sqrt(f_sl * kappa_u + lam_u_eff), d_u) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
            return np.concatenate([s_tok, s_sf, s_sl]).astype(np.float64)

        if block_name == "Q":
            op_q = max((float(np.sum(self.B * self.B)) / float(d_bilin)) * mean_u_sq, 1e-3)
            kappa_q = max(v_bil_curv * op_q, 1e-4)
            lam_q_eff = float(cfg.lam_q) * lam_scale
            s_tok = np.repeat(1.0 / np.sqrt(f_u * kappa_q + lam_q_eff), d_bilin)
            s_sl = np.repeat(1.0 / np.sqrt(f_sl * kappa_q + lam_q_eff), d_bilin) if self.n_sl > 0 else np.empty(0, dtype=np.float64)
            return np.concatenate([s_tok, s_sl]).astype(np.float64)

        if block_name == "Ops":
            lam_o = float(cfg.lam_ops) * lam_scale
            s_c = 1.0 / math.sqrt(max(v_add_curv * mean_u_sq, 1e-4) + lam_o)
            s_m = 1.0 / math.sqrt(max(0.3 * v_add_curv * mean_u_sq, 1e-4) + lam_o)
            s_wz = 1.0 / math.sqrt(max(v_add_curv * mean_z_sq, 1e-4) + lam_o)
            s_bop = 1.0 / math.sqrt(max(v_bil_curv * mean_q_sq * mean_u_sq, 1e-4) + lam_o)
            s_nop = 1.0 / math.sqrt(max(0.3 * v_bil_curv * mean_q_sq * mean_u_sq, 1e-4) + lam_o)
            s_gz = 1.0 / math.sqrt(max(v_bil_curv * mean_q_sq * mean_z_sq, 1e-4) + lam_o)
            parts = [
                np.full(self.C.size, s_c, dtype=np.float64),
                np.full(self.M.size, s_m, dtype=np.float64),
                np.full(self.W_z.size, s_wz, dtype=np.float64),
                np.full(self.B.size, s_bop, dtype=np.float64),
                np.full(self.N.size, s_nop, dtype=np.float64),
                np.full(self.G_z.size, s_gz, dtype=np.float64),
            ]
            if not freeze_a:
                s_aop = 1.0 / math.sqrt(max(0.5 * v_att_curv * mean_u_sq, 1e-4) + lam_o)
                parts.append(np.full(self.A.size, s_aop, dtype=np.float64))
            return np.concatenate(parts)

        raise ValueError(f"Unknown block_name={block_name!r}")

    def scale_block_loss_and_grad(
        self,
        block_name: str,
        x_flat: np.ndarray,
        corpus: FlatCorpusV2,
        batches: list[tuple[int, int, np.ndarray]],
        *,
        h_attn_f16: Optional[np.ndarray] = None,
        a_cache_f16: Optional[np.ndarray] = None,
        h_cache_f16: Optional[np.ndarray] = None,
        freeze_a: bool = False,
        lam_scale: float = 1.0,
        lam_v_override: Optional[float] = None,
        force_fp64: bool = False,
        use_fp16_xfer_override: Optional[bool] = None,
        z_override_f64: Optional[np.ndarray] = None,
        attn_override_f64: Optional[np.ndarray] = None,
        h_attn_override_f64: Optional[np.ndarray] = None,
        precond_scale: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray]:
        """Zero-bounce Stage 6B analytic `(loss, grad)` for all 4 strictly convex blocks."""
        x_eval = (precond_scale * x_flat) if precond_scale is not None else x_flat

        cfg = self.cfg
        dev = self._device
        v = self.vocab_size
        d_u, d_add, d_bilin, d_attn, d_out = cfg.d_u, cfg.d_add, cfg.d_bilin, cfg.d_attn, cfg.d_out
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        use_fp16_xfer = (
            bool(use_fp16_xfer_override)
            if use_fp16_xfer_override is not None
            else (bool(cfg.use_fp16_gpu_transfers) and (not force_fp64) and dev.type == "cuda")
        )
        lam_v_eff = float(cfg.lam_v * lam_scale if lam_v_override is None else lam_v_override)
        lam_b_eff = float(cfg.lam_b) * lam_scale

        # Fast cached-H path for `Block V` (two-step GPU fp16->fp32 + batch-level fp64 promotion!)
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
                g_v_b = torch.zeros((v, d_out), dtype=tdtype, device=dev)
                for s0 in range(0, b_tok, gchunk):
                    s1 = min(b_tok, s0 + gchunk)
                    mc = s1 - s0
                    h_c = _h2d_cast(h_cache_f16[t0 + s0 : t0 + s1], dev, tdtype)
                    y_c = torch.from_numpy(corpus.tok_ids[t0 + s0 : t0 + s1].astype(np.int64)).to(dev)
                    rows_c = torch.arange(mc, device=dev)
                    logits = (h_c @ v_t_T) + b_t[None, :]
                    log_p = F.log_softmax(logits, dim=-1)
                    tot_nll_gpu -= log_p[rows_c, y_c].double().sum()
                    e_c = log_p.exp_()
                    e_c[rows_c, y_c] -= 1.0
                    g_v_b += e_c.t() @ h_c
                    g_b += e_c.sum(dim=0, dtype=torch.float64)
                    del logits, e_c, h_c, y_c
                g_v += g_v_b.double()
                del g_v_b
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
            gb_out = gb_eff + lam_b_eff * b_np
            reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
            loss = float(tot_nll_gpu.item()) * inv_n + 0.5 * lam_v_eff * reg_v + 0.5 * lam_b_eff * float(np.sum(b_np * b_np))
            grad_raw = np.concatenate([gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]).astype(np.float64)
            return float(loss), (precond_scale * grad_raw) if precond_scale is not None else grad_raw

        # Unpack active block
        vt_np, vf_np, vl_np, b_np = self.V_tok, self.V_first, self.V_last, self.b
        ut_np, uf_np, ul_np = self.U_tok, self.U_first, self.U_last
        qt_np, ql_np = self.Q_tok, self.Q_last
        c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = (
            self.C, self.M, self.W_z, self.B, self.N, self.G_z, self.A,
        )
        if block_name == "V":
            vt_np, vf_np, vl_np, b_np = self._unpack_v(x_eval)
        elif block_name == "Ops":
            c_np, m_np, wz_np, bop_np, nop_np, gz_np, aop_np = self._unpack_ops_scale(
                x_eval, freeze_a=freeze_a
            )
        elif block_name == "Q":
            qt_np, ql_np = self._unpack_q(x_eval)
        elif block_name == "U":
            ut_np, uf_np, ul_np = self._unpack_u(x_eval)
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        v_eff_np = self._fold_v_eff(vt_np, vf_np, vl_np)
        u_eff_np = self._fold_u_eff(ut_np, uf_np, ul_np)
        q_eff_np = self._fold_q_eff(qt_np, ql_np)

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

        has_precomp_h_attn = (h_attn_f16 is not None) or (h_attn_override_f64 is not None)
        if block_name == "Ops" and (not freeze_a):
            need_raw_attn = (a_cache_f16 is None)
        else:
            need_raw_attn = (not has_precomp_h_attn) and (a_cache_f16 is None)
        u_attn_t, u_key_t = self._u_attn_gpu_pair(tdtype) if (need_raw_attn and dev.type == "cuda") else (None, None)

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
            is_ds_b = _build_is_doc_start_mask(b_tok, ds_b)

            a_gpu = (
                self._get_batch_attn_gpu(tok_b, ds_b, t0, t1, tdtype, u_attn_t, u_key_t, attn_override_f64)
                if need_raw_attn
                else None
            )
            ha_b_src = (
                h_attn_override_f64[t0:t1]
                if h_attn_override_f64 is not None
                else (h_attn_f16[t0:t1] if h_attn_f16 is not None else None)
            )
            ac_b_src = a_cache_f16[t0:t1] if a_cache_f16 is not None else None

            if force_fp64:
                s_b = compute_doc_batch_states_f64(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            else:
                s_b = compute_doc_batch_states_f32(tok_b, ds_b, rst_b, sp_b, sc_b, u_for_state)
            lag_ids_b = _build_batch_lag_ids_numba(tok_b, ds_b, max_lag, self.bos_id)

            if block_name == "V":
                g_v_b = torch.zeros((v, d_out), dtype=tdtype, device=dev)
            elif block_name == "Ops":
                g_c_b = torch.zeros((cfg.n_lags, d_u, d_add), dtype=tdtype, device=dev)
                g_m_b = torch.zeros((N_STATE_CHANNELS, d_u, d_add), dtype=tdtype, device=dev)
                g_wz_b = torch.zeros((cfg.z_dim, d_add), dtype=tdtype, device=dev)
                g_bop_b = torch.zeros((cfg.n_bilin_lags, d_u, d_bilin), dtype=tdtype, device=dev)
                g_nop_b = torch.zeros((3, d_u, d_bilin), dtype=tdtype, device=dev)
                g_gz_b = torch.zeros((cfg.z_dim, d_bilin), dtype=tdtype, device=dev)
                g_aop_b = (
                    torch.zeros((2, d_u, d_attn), dtype=tdtype, device=dev)
                    if not freeze_a
                    else None
                )
            elif block_name == "Q":
                g_q_batch_gpu = torch.empty((b_tok, d_bilin), dtype=tdtype, device=dev)
            else:
                g_tok_gpu = torch.zeros((b_tok, d_u), dtype=tdtype, device=dev)
                g_add_s_gpu = torch.empty((b_tok, N_STATE_CHANNELS, d_u), dtype=tdtype, device=dev)
                g_bil_s_gpu = torch.empty((b_tok, 3, d_u), dtype=tdtype, device=dev)

            for s0 in range(0, b_tok, gchunk):
                s1 = min(b_tok, s0 + gchunk)
                mc = s1 - s0
                if block_name == "Ops" and (not freeze_a):
                    if ac_b_src is not None:
                        a_c = _h2d_cast(ac_b_src[s0:s1], dev, tdtype)
                    else:
                        assert a_gpu is not None
                        a_c = a_gpu[s0:s1]
                    h_att_c = (a_c[:, 0, :] @ aop_t[0]) + (a_c[:, 1, :] @ aop_t[1])
                else:
                    a_c = None
                    if ha_b_src is not None:
                        h_att_c = _h2d_cast(ha_b_src[s0:s1], dev, tdtype)
                    elif ac_b_src is not None:
                        a_tmp = _h2d_cast(ac_b_src[s0:s1], dev, tdtype)
                        h_att_c = (a_tmp[:, 0, :] @ aop_t[0]) + (a_tmp[:, 1, :] @ aop_t[1])
                        del a_tmp
                    else:
                        assert a_gpu is not None
                        h_att_c = (a_gpu[s0:s1, 0, :] @ aop_t[0]) + (a_gpu[s0:s1, 1, :] @ aop_t[1])

                need_inputs = block_name == "Ops"
                need_lag_c = block_name == "U"
                out_h = self._compute_chunk_h_from_tensors(
                    lag_ids_b, s_b, is_ds_b, z_b, h_att_c,
                    u_t, q_t, c_t, m_t, wz_t, bop_t, nop_t, gz_t,
                    s0, s1, tdtype,
                    return_inputs=need_inputs,
                    return_lag_c=need_lag_c,
                )
                if need_inputs:
                    h_c, r_bil_c, q_lag0_c, lag_c, s_c, sl_c, z_c = out_h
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
                    g_v_b += e_c.t() @ h_c
                    g_b += e_c.sum(dim=0, dtype=torch.float64)
                    del logits, e_c, h_c, h_att_c
                    continue

                g_h = e_c @ v_t
                g_add = g_h[:, :d_add]
                g_bil = g_h[:, d_add : d_add + d_bilin]
                g_att = g_h[:, d_add + d_bilin :]
                del logits, e_c, h_c, h_att_c

                if block_name == "Ops":
                    g_bil_q = g_bil * q_lag0_c
                    g_wz_b += z_c.t() @ g_add
                    for k in range(cfg.n_lags):
                        g_c_b[k] += u_t[lag_c[k]].t() @ g_add
                    for m_i in range(N_STATE_CHANNELS):
                        g_m_b[m_i] += s_c[:, m_i, :].t() @ g_add

                    g_gz_b += z_c.t() @ g_bil_q
                    for k in range(cfg.n_bilin_lags):
                        g_bop_b[k] += u_t[lag_c[k + 1]].t() @ g_bil_q
                    for j in range(3):
                        g_nop_b[j] += sl_c[:, j, :].t() @ g_bil_q

                    if not freeze_a:
                        assert a_c is not None and g_aop_b is not None
                        g_aop_b[0] += a_c[:, 0, :].t() @ g_att
                        g_aop_b[1] += a_c[:, 1, :].t() @ g_att
                    del lag_c, s_c, sl_c, z_c, g_bil_q, a_c

                elif block_name == "Q":
                    g_q_batch_gpu[s0:s1] = g_bil * r_bil_c

                else:  # block_name == "U"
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

            if block_name == "V":
                g_v += g_v_b.double()
                del g_v_b
            elif block_name == "Ops":
                g_c += g_c_b.double()
                g_m += g_m_b.double()
                g_wz += g_wz_b.double()
                g_bop += g_bop_b.double()
                g_nop += g_nop_b.double()
                g_gz += g_gz_b.double()
                if g_aop_b is not None:
                    g_aop += g_aop_b.double()
                del g_c_b, g_m_b, g_wz_b, g_bop_b, g_nop_b, g_gz_b, g_aop_b
            elif block_name == "Q":
                g_q_b = np.ascontiguousarray(g_q_batch_gpu.cpu().numpy(), dtype=np.float64)
                del g_q_batch_gpu
                scatter_batch_grad_csr_f64(
                    np.ascontiguousarray(lag_ids_b[0], dtype=np.int32), g_q_b, g_q_cpu
                )
                del g_q_b
            elif block_name == "U":
                g_tok_b = np.ascontiguousarray(g_tok_gpu.cpu().numpy(), dtype=np.float64)
                if use_fp16_xfer:
                    # Vectorized GPU fp16 D2H + PyTorch SIMD fp16->fp32 (ZERO NumPy scalar fp16 cast!)
                    g_add_s_b = np.ascontiguousarray(
                        g_add_s_gpu.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().float().numpy()
                    )
                    g_bil_s_b = np.ascontiguousarray(
                        g_bil_s_gpu.clamp(-60000.0, 60000.0).to(dtype=torch.float16).cpu().float().numpy()
                    )
                else:
                    g_add_s_b = np.ascontiguousarray(g_add_s_gpu.cpu().numpy())
                    g_bil_s_b = np.ascontiguousarray(g_bil_s_gpu.cpu().numpy())
                del g_tok_gpu, g_add_s_gpu, g_bil_s_gpu
                accumulate_state_adjoints_f64(
                    g_add_s_b, g_bil_s_b, ds_b, rst_b, sp_b, sc_b, g_tok_b
                )
                scatter_batch_grad_csr_f64(tok_b, g_tok_b, g_u_cpu)
                del g_tok_b, g_add_s_b, g_bil_s_b

            del s_b, lag_ids_b, a_gpu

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
            gb_out = gb_eff + lam_b_eff * b_np
            reg_v = float(np.sum(vt_np * vt_np) + np.sum(vf_np * vf_np) + np.sum(vl_np * vl_np))
            loss = mean_nll + 0.5 * lam_v_eff * reg_v + 0.5 * lam_b_eff * float(np.sum(b_np * b_np))
            grad_raw = np.concatenate([gv_tok.ravel(), gv_first.ravel(), gv_last.ravel(), gb_out]).astype(np.float64)
        elif block_name == "Ops":
            lam_o = float(cfg.lam_ops) * lam_scale
            loss = mean_nll + 0.5 * lam_o * float(np.dot(x_eval, x_eval))
            grad_parts = [
                g_c.cpu().numpy().ravel(),
                g_m.cpu().numpy().ravel(),
                g_wz.cpu().numpy().ravel(),
                g_bop.cpu().numpy().ravel(),
                g_nop.cpu().numpy().ravel(),
                g_gz.cpu().numpy().ravel(),
            ]
            if not freeze_a:
                grad_parts.append(g_aop.cpu().numpy().ravel())
            grad_raw = np.concatenate(grad_parts).astype(np.float64) * inv_n + lam_o * x_eval
        elif block_name == "Q":
            lam_q_val = float(cfg.lam_q) * lam_scale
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
            lam_u_val = float(cfg.lam_u) * lam_scale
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

    def _can_cache_h_f16(self, n_tokens: int) -> bool:
        if n_tokens < 500_000:
            return False
        h_bytes = int(n_tokens) * int(self.cfg.d_out) * 2
        avail = _available_ram_bytes()
        return float(h_bytes) < float(self.cfg.h_cache_avail_ram_frac) * float(avail)

    def _solve_scale_block(
        self,
        block_name: str,
        corpus: FlatCorpusV2,
        batches: list[tuple[int, int, np.ndarray]],
        max_iter: int,
        *,
        h_attn_f16: Optional[np.ndarray] = None,
        a_cache_f16: Optional[np.ndarray] = None,
        h_cache_f16: Optional[np.ndarray] = None,
        freeze_a: bool = False,
        lam_scale: float = 1.0,
        lam_v_override: Optional[float] = None,
        label: str = "",
        verbose: bool = True,
    ) -> dict[str, Any]:
        if block_name == "V":
            x0 = self._pack_v()
        elif block_name == "Ops":
            x0 = self._pack_ops_scale(freeze_a=freeze_a)
        elif block_name == "Q":
            x0 = self._pack_q()
        elif block_name == "U":
            x0 = self._pack_u()
        else:
            raise ValueError(f"Unknown block_name={block_name!r}")

        t0 = time.perf_counter()
        j_before: Optional[float] = None
        nfev = 0

        local_h_cache: Optional[np.ndarray] = None
        active_h_cache = h_cache_f16
        if block_name == "V" and active_h_cache is None and h_attn_f16 is not None and self._can_cache_h_f16(corpus.n_tokens):
            local_h_cache = self._build_h_cache_f16_from_hattn(corpus, h_attn_f16, batches)
            active_h_cache = local_h_cache

        scale: Optional[np.ndarray] = None
        if self.cfg.use_jacobi_precond:
            scale = self._compute_scale_precond(
                block_name,
                corpus,
                h_attn_f16,
                batches,
                lam_scale=lam_scale,
                lam_v_override=lam_v_override,
                h_cache_f16=active_h_cache,
                freeze_a=freeze_a,
            )
            x0_opt = np.ascontiguousarray(x0 / scale, dtype=np.float64)
        else:
            x0_opt = x0

        def _obj(x_cur: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal j_before, nfev
            nfev += 1
            val, gr = self.scale_block_loss_and_grad(
                block_name,
                x_cur,
                corpus,
                batches,
                h_attn_f16=h_attn_f16,
                a_cache_f16=a_cache_f16,
                h_cache_f16=active_h_cache,
                freeze_a=freeze_a,
                lam_scale=lam_scale,
                lam_v_override=lam_v_override,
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
                self._set_ops_from_flat_scale(x_opt, freeze_a=freeze_a)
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
                f"[acbl_v2_scale] {label or block_name}: J {j_init:.5f} -> {j_after:.5f} "
                f"(nit={res.nit}, nfev={nfev}, {dt_s:.1f}s, rss={_rss_gb():.2f} GiB)",
                flush=True,
            )
        return info

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
        *,
        vocab_bytes: Optional[Sequence[bytes]] = None,
        piece_map: Optional[VocabPieceMap] = None,
        stage_ckpt_dir: Optional[str | Path] = None,
        resume: bool = False,
    ) -> None:
        """Fit Stage 6B `ACBL v2` via progressive `(15% -> 35% -> 100%)` sweeps + atomic stage checkpoints."""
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

        stage_fracs = tuple(float(f) for f in self.cfg.stage_fracs)
        stage_maxiters = tuple(self.cfg.stage_maxiters)
        if len(stage_fracs) != len(stage_maxiters):
            raise ValueError(
                f"stage_fracs ({len(stage_fracs)}) and stage_maxiters ({len(stage_maxiters)}) must match"
            )
        n_stages = len(stage_fracs)
        ckpt_dir_p = Path(stage_ckpt_dir) if stage_ckpt_dir is not None else None

        # Build VocabSyntaxTablesV2 (fast, deterministic, needed for both fresh and resumed fits)
        self.tables = build_vocab_syntax_tables_v2(v_bytes, fit_arrs)

        loaded_ckpt = (
            self._load_latest_stage_ckpt(ckpt_dir_p, n_stages, v, pmap)
            if (resume and ckpt_dir_p is not None)
            else None
        )
        if loaded_ckpt is not None:
            completed_stage = int(loaded_ckpt["completed_stage"])
            best_snap = loaded_ckpt["best_snap"]
            best_dev_nll = float(loaded_ckpt["best_dev_nll"])
            best_polish_lam = float(loaded_ckpt["best_polish_lam"])
            polish_ran = bool(loaded_ckpt["polish_ran"])
            block_logs = list(loaded_ckpt["block_logs"])
            sweep_logs = list(loaded_ckpt["sweep_logs"])
            polish_logs = list(loaded_ckpt["polish_logs"])
            prior_elapsed = float(loaded_ckpt["elapsed_secs"])
            if verbose:
                print(
                    f"[acbl_v2_scale] Resumed from {loaded_ckpt['path']} "
                    f"(completed_stage={completed_stage}/{n_stages}, polish_ran={polish_ran}, "
                    f"best_dev_nll={best_dev_nll:.5f}, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )
        else:
            self._init_params(fit_arrs, v, pmap)
            self._fitted = True
            completed_stage = -1
            best_snap = self._snapshot_state()
            best_dev_nll = float("inf")
            best_polish_lam = float(self.cfg.lam_v)
            polish_ran = False
            block_logs = []
            sweep_logs = []
            polish_logs = []
            prior_elapsed = 0.0

        def _maybe_save_stage(stage_num: int, is_polished: bool) -> None:
            if ckpt_dir_p is None:
                return
            self._save_stage_ckpt(
                ckpt_dir_p / f"s6b_a_stage{stage_num}_weights.npz",
                completed_stage=stage_num,
                best_snap=best_snap,
                best_dev_nll=best_dev_nll,
                best_polish_lam=best_polish_lam,
                polish_ran=is_polished,
                block_logs=block_logs,
                sweep_logs=sweep_logs,
                polish_logs=polish_logs,
                elapsed_secs=prior_elapsed + (time.perf_counter() - t_start),
            )

        for st_idx, (frac, iters) in enumerate(zip(stage_fracs, stage_maxiters), start=1):
            is_last = st_idx == n_stages
            if completed_stage >= st_idx:
                if not (is_last and (not polish_ran) and len(self.cfg.polish_lam_v_grid) > 0):
                    continue

            t_sw = time.perf_counter()
            stage_docs = _select_progressive_docs(fit_arrs, frac)
            stage_corpus = build_flat_corpus_v2(stage_docs, self.tables, rep_window=int(self.cfg.rep_window))
            stage_batches = _build_doc_batches(stage_corpus.doc_starts, int(self.cfg.doc_batch_tokens))
            lam_scale = float(max(total_fit_toks, 1)) / float(max(stage_corpus.n_tokens, 1))

            # If resumed after final stage finished (before polish), run ONLY polish cleanly!
            if completed_stage >= st_idx and is_last and (not polish_ran):
                self._restore_state(best_snap)
                h_attn_pol = self._build_h_attn_f16(stage_corpus, stage_batches)
                pol_h_cache: Optional[np.ndarray] = None
                try:
                    if self._can_cache_h_f16(stage_corpus.n_tokens):
                        pol_h_cache = self._build_h_cache_f16_from_hattn(
                            stage_corpus, h_attn_pol, stage_batches
                        )
                        del h_attn_pol
                        h_attn_pol = None
                        gc.collect()
                    best_polish_vt = self.V_tok.copy()
                    best_polish_vf = self.V_first.copy()
                    best_polish_vl = self.V_last.copy()
                    best_polish_b = self.b.copy()
                    for lam_v in sorted([float(x) for x in self.cfg.polish_lam_v_grid], reverse=True):
                        p_info = self._solve_scale_block(
                            "V",
                            stage_corpus,
                            stage_batches,
                            int(self.cfg.final_v_polish_maxiter),
                            h_attn_f16=h_attn_pol,
                            h_cache_f16=pol_h_cache,
                            lam_scale=lam_scale,
                            lam_v_override=lam_v,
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
                    best_snap = self._snapshot_state()
                    polish_ran = True
                    _maybe_save_stage(st_idx, True)
                finally:
                    if pol_h_cache is not None:
                        del pol_h_cache
                    if h_attn_pol is not None:
                        del h_attn_pol
                    gc.collect()
                del stage_corpus, stage_batches, stage_docs
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                continue

            if verbose:
                print(
                    f"[acbl_v2_scale] stage {st_idx}/{n_stages} "
                    f"(frac={frac:.2f}, toks={stage_corpus.n_tokens:,}, lam_scale={lam_scale:.2f}, rss={_rss_gb():.2f} GiB)",
                    flush=True,
                )

            a_cache_f16: Optional[np.ndarray] = None
            h_attn_f16: Optional[np.ndarray] = None
            shared_h_cache: Optional[np.ndarray] = None
            try:
                can_cache_a = self._can_cache_raw_a_f16(stage_corpus.n_tokens)
                # Sweep 0 on Stage 1 (skip if resumed from stage0 ckpt!)
                if st_idx == 1 and completed_stage < 0:
                    if can_cache_a:
                        a_cache_f16 = self._build_a_cache_f16(stage_corpus, stage_batches)
                        h_attn_s0 = self._project_h_attn_f16_from_a(a_cache_f16)
                    else:
                        h_attn_s0 = self._build_h_attn_f16(stage_corpus, stage_batches)
                    info_s0 = self._solve_scale_block(
                        "V",
                        stage_corpus,
                        stage_batches,
                        int(self.cfg.sweep0_v_maxiter),
                        h_attn_f16=h_attn_s0,
                        lam_scale=lam_scale,
                        label="sweep0/V",
                        verbose=verbose,
                    )
                    block_logs.append(info_s0)
                    del h_attn_s0
                    gc.collect()
                    best_dev_nll = (
                        self._eval_docs_token_nll(dev_arrs, int(self.cfg.dev_eval_max_tokens))
                        if dev_arrs
                        else float(info_s0["j_after"])
                    )
                    best_snap = self._snapshot_state()
                    completed_stage = 0
                    _maybe_save_stage(0, False)
                    if verbose:
                        print(
                            f"[acbl_v2_scale] sweep0 complete: dev_nll={best_dev_nll:.5f} "
                            f"(elapsed={prior_elapsed + time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                            flush=True,
                        )
                elif st_idx >= 2:
                    # Refresh U_attn <- folded U_eff at stage transition (`st_idx >= 2`)
                    self.U_attn = self._fold_u_eff().copy()

                # Zero-recompute attention plan:
                # - Stages where raw `a_t` fits (`< 0.45 * avail`, Stages 1–2): cache `a_cache_f16` ONCE,
                # run `Block Ops(freeze_a=False)`, project `h_attn_f16` on GPU (`~1s`), drop `a_cache_f16`.
                # - Stage 3 (`100.7M`, raw `a_t = 84 GiB > 0.45 * avail`): build `h_attn_f16` ONCE before
                # `Block Ops`, freeze Stage-2 `(A_1, A_2)` (`freeze_a=True`), reuse `h_attn_f16` across `Ops/Q/U/V`.
                freeze_a = (st_idx >= 2) and (not can_cache_a)
                if verbose:
                    a_gb = float(stage_corpus.n_tokens * 2 * int(self.cfg.d_u) * 2) / float(1024 ** 3)
                    avail_gb = float(_available_ram_bytes()) / float(1024 ** 3)
                    plan_str = (
                        "h_attn_f16 + freeze_a=True"
                        if freeze_a
                        else ("a_cache_f16 + freeze_a=False" if can_cache_a else "streaming_a + freeze_a=False")
                    )
                    print(
                        f"[acbl_v2_scale] stage{st_idx} attn plan: {plan_str} "
                        f"(a_gb={a_gb:.2f}, avail_gb={avail_gb:.2f}, rss={_rss_gb():.2f} GiB)",
                        flush=True,
                    )

                if freeze_a:
                    h_attn_f16 = self._build_h_attn_f16(stage_corpus, stage_batches)
                elif can_cache_a and a_cache_f16 is None:
                    a_cache_f16 = self._build_a_cache_f16(stage_corpus, stage_batches)

                it_ops, it_q, it_u, it_v = iters
                # 1. Block Ops
                b_ops = self._solve_scale_block(
                    "Ops",
                    stage_corpus,
                    stage_batches,
                    int(it_ops),
                    h_attn_f16=h_attn_f16 if freeze_a else None,
                    a_cache_f16=a_cache_f16 if not freeze_a else None,
                    freeze_a=freeze_a,
                    lam_scale=lam_scale,
                    label=f"stage{st_idx}/Ops" + ("(freeze_a)" if freeze_a else ""),
                    verbose=verbose,
                )
                block_logs.append(b_ops)

                # 2. Materialize projected `h_attn_f16` (GPU projection from `a_cache_f16` -> zero `W=512` pass!)
                if not freeze_a:
                    if a_cache_f16 is not None:
                        h_attn_f16 = self._project_h_attn_f16_from_a(a_cache_f16)
                        del a_cache_f16
                        a_cache_f16 = None
                        gc.collect()
                    else:
                        h_attn_f16 = self._build_h_attn_f16(stage_corpus, stage_batches)

                # 3. Block Q & Block U (reusing projected `h_attn_f16`!)
                b_q = self._solve_scale_block(
                    "Q",
                    stage_corpus,
                    stage_batches,
                    int(it_q),
                    h_attn_f16=h_attn_f16,
                    lam_scale=lam_scale,
                    label=f"stage{st_idx}/Q",
                    verbose=verbose,
                )
                block_logs.append(b_q)

                b_u = self._solve_scale_block(
                    "U",
                    stage_corpus,
                    stage_batches,
                    int(it_u),
                    h_attn_f16=h_attn_f16,
                    lam_scale=lam_scale,
                    label=f"stage{st_idx}/U",
                    verbose=verbose,
                )
                block_logs.append(b_u)

                # 4. Block V — on final stage, reuse RAM-gated `H_f16` directly into `polish/V`!
                if is_last:
                    can_h = self._can_cache_h_f16(stage_corpus.n_tokens)
                    if verbose:
                        h_gb = float(stage_corpus.n_tokens * int(self.cfg.d_out) * 2) / float(1024 ** 3)
                        avail_gb = float(_available_ram_bytes()) / float(1024 ** 3)
                        print(
                            f"[acbl_v2_scale] stage{st_idx} H_f16 cache: {'enabled' if can_h else 'skipped'} "
                            f"(h_gb={h_gb:.2f}, avail_gb={avail_gb:.2f}, frac={self.cfg.h_cache_avail_ram_frac:.2f})",
                            flush=True,
                        )
                    if can_h:
                        assert h_attn_f16 is not None
                        shared_h_cache = self._build_h_cache_f16_from_hattn(
                            stage_corpus, h_attn_f16, stage_batches
                        )
                        del h_attn_f16
                        h_attn_f16 = None
                        gc.collect()

                b_v = self._solve_scale_block(
                    "V",
                    stage_corpus,
                    stage_batches,
                    int(it_v),
                    h_attn_f16=h_attn_f16,
                    h_cache_f16=shared_h_cache,
                    lam_scale=lam_scale,
                    label=f"stage{st_idx}/V",
                    verbose=verbose,
                )
                block_logs.append(b_v)

                sw_dev_nll = (
                    self._eval_docs_token_nll(dev_arrs, int(self.cfg.dev_eval_max_tokens))
                    if dev_arrs
                    else float(b_v["j_after"])
                )
                improved = sw_dev_nll < best_dev_nll - 1e-6
                if improved:
                    best_dev_nll = sw_dev_nll
                    best_snap = self._snapshot_state()
                sweep_logs.append(
                    {
                        "stage": st_idx,
                        "frac": frac,
                        "n_tokens": int(stage_corpus.n_tokens),
                        "lam_scale": round(lam_scale, 4),
                        "freeze_a": bool(freeze_a),
                        "dev_nll": float(sw_dev_nll),
                        "best_dev_nll": float(best_dev_nll),
                        "accepted": bool(improved),
                        "secs": round(time.perf_counter() - t_sw, 2),
                        "rss_gb": round(_rss_gb(), 2),
                    }
                )
                if verbose:
                    print(
                        f"[acbl_v2_scale] stage {st_idx}/{n_stages} (frac={frac:.2f}): "
                        f"dev_nll={sw_dev_nll:.5f} best={best_dev_nll:.5f} accepted={improved} "
                        f"(elapsed={prior_elapsed + time.perf_counter() - t_start:.1f}s, rss={_rss_gb():.2f} GiB)",
                        flush=True,
                    )

                if not improved:
                    self._restore_state(best_snap)

                completed_stage = st_idx
                _maybe_save_stage(st_idx, False)

                if improved and is_last and len(self.cfg.polish_lam_v_grid) > 0:
                    # Direct `H_f16` reuse from final stage `Block V` into warm-started `polish/V`!
                    best_polish_vt = self.V_tok.copy()
                    best_polish_vf = self.V_first.copy()
                    best_polish_vl = self.V_last.copy()
                    best_polish_b = self.b.copy()
                    for lam_v in sorted([float(x) for x in self.cfg.polish_lam_v_grid], reverse=True):
                        p_info = self._solve_scale_block(
                            "V",
                            stage_corpus,
                            stage_batches,
                            int(self.cfg.final_v_polish_maxiter),
                            h_attn_f16=h_attn_f16,
                            h_cache_f16=shared_h_cache,
                            lam_scale=lam_scale,
                            lam_v_override=lam_v,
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
                    best_snap = self._snapshot_state()
                    polish_ran = True
                    _maybe_save_stage(st_idx, True)
            finally:
                if shared_h_cache is not None:
                    del shared_h_cache
                if h_attn_f16 is not None:
                    del h_attn_f16
                if a_cache_f16 is not None:
                    del a_cache_f16
                gc.collect()

            # If final stage rolled back, run polish cleanly on `stage_corpus` using restored `best_snap`
            if is_last and (not polish_ran) and len(self.cfg.polish_lam_v_grid) > 0:
                self._restore_state(best_snap)
                h_attn_pol = self._build_h_attn_f16(stage_corpus, stage_batches)
                pol_h_cache = None
                try:
                    if self._can_cache_h_f16(stage_corpus.n_tokens):
                        pol_h_cache = self._build_h_cache_f16_from_hattn(
                            stage_corpus, h_attn_pol, stage_batches
                        )
                        del h_attn_pol
                        h_attn_pol = None
                        gc.collect()
                    best_polish_vt = self.V_tok.copy()
                    best_polish_vf = self.V_first.copy()
                    best_polish_vl = self.V_last.copy()
                    best_polish_b = self.b.copy()
                    for lam_v in sorted([float(x) for x in self.cfg.polish_lam_v_grid], reverse=True):
                        p_info = self._solve_scale_block(
                            "V",
                            stage_corpus,
                            stage_batches,
                            int(self.cfg.final_v_polish_maxiter),
                            h_attn_f16=h_attn_pol,
                            h_cache_f16=pol_h_cache,
                            lam_scale=lam_scale,
                            lam_v_override=lam_v,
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
                    best_snap = self._snapshot_state()
                    polish_ran = True
                    _maybe_save_stage(st_idx, True)
                finally:
                    if pol_h_cache is not None:
                        del pol_h_cache
                    if h_attn_pol is not None:
                        del h_attn_pol
                    gc.collect()

            # Immediately drop this stage's `FlatCorpusV2` BEFORE building the next stage!
            del stage_corpus, stage_batches, stage_docs
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        self._restore_state(best_snap)
        del best_snap
        self.release_fit_caches()

        self.fit_diagnostics = {
            "d_u": int(self.cfg.d_u),
            "d_add": int(self.cfg.d_add),
            "d_bilin": int(self.cfg.d_bilin),
            "d_attn": int(self.cfg.d_attn),
            "d_out": int(self.cfg.d_out),
            "z_dim": int(self.cfg.z_dim),
            "n_lags": int(self.cfg.n_lags),
            "n_bilin_lags": int(self.cfg.n_bilin_lags),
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
            "stages": sweep_logs,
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
            "fit_secs": round(prior_elapsed + (time.perf_counter() - t_start), 2),
        }


# ---------------------------------------------------------------------------
# 5-Expert 28-Dim Context-Gated Combiner Numba Kernels (0.0 ULP Parity)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _compute_5exp_gate_features_range(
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
    ig_lens: np.ndarray,        # (N,) int32
    ig_match_len: np.ndarray,   # (N,) int32
    ig_cnt_eff: np.ndarray,     # (N,) fp64
    ig_top1_mass: np.ndarray,   # (N,) fp64
    out_g: np.ndarray,          # (N, 28) fp64
) -> None:
    """Build exact 28 clipped CPU `fp64` gate features (24 Step 6A + 4 Infini-Gram, zeroed when `ig_lens==0`)."""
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
        out_g[i, 13] = 1.0 if dha > 1.0 else (-1.0 if dha < -1.0 else dha)
        dhw = hs - hw
        out_g[i, 14] = 1.0 if dhw > 1.0 else (-1.0 if dhw < -1.0 else dhw)

        cl = int(cache_len[i])
        cl_f = math.log1p(float(cl if cl > 0 else 0)) / 7.0
        out_g[i, 15] = 2.0 if cl_f > 2.0 else cl_f

        t1 = float(ind_top1_h1[i])
        out_g[i, 16] = 1.0 if t1 > 1.0 else (0.0 if t1 < 0.0 else t1)
        t2 = float(ind_top1_h2[i])
        out_g[i, 17] = 1.0 if t2 > 1.0 else (0.0 if t2 < 0.0 else t2)

        for k in range(6):
            out_g[i, 18 + k] = ctx_flags[i, k]

        # 4 Infini-Gram dims — strictly zeroed whenever `ig_lens[i] == 0`!
        if int(ig_lens[i]) > 0:
            ml_f = float(int(ig_match_len[i]) - 6)
            if ml_f < 0.0:
                ml_f = 0.0
            elif ml_f > 32.0:
                ml_f = 32.0
            ce = float(ig_cnt_eff[i])
            ce_f = math.log1p(ce if ce > 0.0 else 0.0) / 6.0
            if ce_f > 2.0:
                ce_f = 2.0
            tm = float(ig_top1_mass[i])
            if tm < 0.0:
                tm = 0.0
            elif tm > 1.0:
                tm = 1.0
            out_g[i, 24] = 1.0
            out_g[i, 25] = ml_f / 32.0
            out_g[i, 26] = ce_f
            out_g[i, 27] = tm
        else:
            out_g[i, 24] = 0.0
            out_g[i, 25] = 0.0
            out_g[i, 26] = 0.0
            out_g[i, 27] = 0.0


@numba.njit(nogil=True, cache=False)
def _apply_5exp_combiner_range(
    lo: int,
    hi: int,
    p_s2b: np.ndarray,          # (N, V) fp32
    p_acbl: np.ndarray,         # (N, V) fp32
    p_wkn: np.ndarray,          # (N, V) fp32
    is_mw: np.ndarray,          # (V,) uint8
    ind_toks: np.ndarray,       # (N, 2*top_k) int32
    ind_probs: np.ndarray,      # (N, 2*top_k) fp64
    ind_lens: np.ndarray,       # (N,) int32
    ig_toks: np.ndarray,        # (N, max_scan) int32
    ig_probs: np.ndarray,       # (N, max_scan) fp64
    ig_lens: np.ndarray,        # (N,) int32
    g_feats: np.ndarray,        # (N, 28) fp64
    w_gate: np.ndarray,         # (12, 28) fp64
    out_p32: np.ndarray,        # (N, V) fp32
) -> None:
    """Row-independent CPU `fp64` nested 5-expert combiner (`0.0` ULP batch == stream!)."""
    v = p_s2b.shape[1]
    buf = np.empty(v, dtype=np.float64)
    a = np.empty(12, dtype=np.float64)
    for i in range(lo, hi):
        for r in range(12):
            acc = 0.0
            for j in range(28):
                acc += w_gate[r, j] * g_feats[i, j]
            a[r] = acc

        bs_s = _softplus_f64(a[0])
        ba_s = _softplus_f64(a[1])
        bw_s = _softplus_f64(a[2])
        bs_m = _softplus_f64(a[3])
        ba_m = _softplus_f64(a[4])
        bw_m = _softplus_f64(a[5])
        b_mw = a[6]

        m_mix = _sigmoid_f64(a[7])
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
        gamma_ind = 0.5 * _sigmoid_f64(a[10]) if il > 0 else 0.0
        igl = int(ig_lens[i])
        gamma_ig = 0.85 * _sigmoid_f64(a[11]) if igl > 0 else 0.0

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

        # Stage 1: p_tmp = (1 - gamma_ind) * ((1 - m_mix) * p_poe + m_mix * p_lin) + gamma_ind * p_ind
        one_m_mix = 1.0 - m_mix
        one_m_ind = 1.0 - gamma_ind
        for w in range(v):
            p_poe = buf[w] * inv_se
            ps = float(p_s2b[i, w])
            pa = float(p_acbl[i, w])
            pw = float(p_wkn[i, w])
            p_lin = pi_s * ps + pi_a * pa + pi_w * pw
            buf[w] = one_m_ind * (one_m_mix * p_poe + m_mix * p_lin)

        if il > 0 and gamma_ind > 0.0:
            ind_sum = 0.0
            for j in range(il):
                ind_sum += ind_probs[i, j]
            if ind_sum > 1e-30:
                sc_ind = gamma_ind / ind_sum
                for j in range(il):
                    tok = int(ind_toks[i, j])
                    if 0 <= tok < v:
                        buf[tok] += sc_ind * ind_probs[i, j]

        # Stage 2: p_comb = (1 - gamma_ig) * p_tmp + gamma_ig * p_ig
        if igl > 0 and gamma_ig > 0.0:
            ig_sum = 0.0
            for j in range(igl):
                ig_sum += ig_probs[i, j]
            if ig_sum > 1e-30:
                one_m_ig = 1.0 - gamma_ig
                for w in range(v):
                    buf[w] *= one_m_ig
                sc_ig = gamma_ig / ig_sum
                for j in range(igl):
                    tok = int(ig_toks[i, j])
                    if 0 <= tok < v:
                        buf[tok] += sc_ig * ig_probs[i, j]

        tot = 0.0
        for w in range(v):
            pv = buf[w] if buf[w] > 1e-30 else 1e-30
            buf[w] = pv
            tot += pv
        inv_tot = 1.0 / tot
        for w in range(v):
            out_p32[i, w] = np.float32(buf[w] * inv_tot)


# ---------------------------------------------------------------------------
# ContextGated5ExpertCombinerPredictor (`s6b_b_acbl_v2_gated`, 12 x 28 = 336)
# ---------------------------------------------------------------------------

class ContextGated5ExpertCombinerPredictor:
    """336-param smooth `L-BFGS-B` 5-expert combiner (`s6b_b_acbl_v2_gated`).

    Combines `(p_s2b, p_acbl, p_wkn)` dense + `(p_ind, p_ig)` sparse with separate strictly
    positive `softplus` single/MW PoE exponents, nested `gamma_ind = 0.5*sigmoid(row 10)` and
    `gamma_ig = 0.85*sigmoid(row 11)` (zeroed alongside `g_t[24..27]` whenever `ig_len == 0`),
     `in_head` fix, and `0.0` ULP CPU `fp64` batch == stream parity.
    """

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        s2b: CompositionalSparsePredictor,
        acbl: ACBLv2Predictor,
        wkn: WordBoundaryKNPredictor,
        sa_idx: ReversedSuffixArrayIndex,
        vocab_bytes: Sequence[bytes],
        piece_map: Optional[VocabPieceMap] = None,
        cfg: Optional[ACBLv2ScaleConfig] = None,
        name: str = "s6b_b_acbl_v2_gated",
    ) -> None:
        self.s2b = s2b
        self.acbl = acbl
        self.wkn = wkn
        self.sa_idx = sa_idx
        self.cfg: ACBLv2ScaleConfig = (
            cfg if cfg is not None else ACBLv2ScaleConfig.full(device=acbl.device)
        )
        self.name = name
        self._device = acbl._device
        self.device: str = acbl.device
        self.vocab_size: int = int(acbl.vocab_size)
        pmap = piece_map if piece_map is not None else acbl.piece_map
        if pmap is None:
            pmap = build_vocab_piece_map(vocab_bytes)
        self.piece_map: VocabPieceMap = pmap
        self.is_mw: np.ndarray = np.ascontiguousarray(pmap.is_mw, dtype=np.uint8)

        # Deterministic byte-level lookup tables (carrying `in_head` fix!)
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
            if b"=" in b.rsplit(b"\n", 1)[-1]:
                self._tok_is_heading[i] = 1
            stripped = b.rstrip(b" \t\r\n")
            if (b"\n" in b) or (len(stripped) > 0 and stripped[-1] in (ord("."), ord("!"), ord("?"))):
                self._tok_is_sent_end[i] = 1
            if len(b) > 0 and b[-1] == ord(" "):
                self._tok_ends_space[i] = 1

        # 12 x 28 = 336 parameters
        self.W_gate: np.ndarray = np.zeros((12, 28), dtype=np.float64)
        self.W_gate[0, 0] = math.log(math.expm1(0.55))  # beta_s2b_single
        self.W_gate[1, 0] = math.log(math.expm1(0.55))  # beta_acbl_single
        self.W_gate[2, 0] = math.log(math.expm1(0.15))  # beta_wkn_single
        self.W_gate[3, 0] = math.log(math.expm1(0.35))  # beta_s2b_mw
        self.W_gate[4, 0] = math.log(math.expm1(0.65))  # beta_acbl_mw
        self.W_gate[5, 0] = math.log(math.expm1(0.25))  # beta_wkn_mw
        self.W_gate[6, 0] = 0.0                         # b_mw
        self.W_gate[7, 0] = -2.0                        # m_mix
        self.W_gate[8, 0] = 0.0                         # pi_acbl logit
        self.W_gate[9, 0] = -1.0                        # pi_wkn logit
        self.W_gate[10, 0] = -2.5                       # gamma_ind (~0.038)
        self.W_gate[11, 0] = -2.0                       # gamma_ig (~0.10 when active)

        self.fallback_mode: Optional[str] = None
        self.fit_diagnostics: dict[str, Any] = {}

        # Per-slot streaming state
        self._ig_stream: Optional[InfiniGramStreamState] = None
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

    def _query_doc_ig(self, arr: np.ndarray) -> dict[str, np.ndarray]:
        return query_doc_ig_sparse(
            arr,
            self.sa_idx,
            min_match_len=int(self.cfg.ig_min_match_len),
            max_match_len=int(self.cfg.ig_max_match_len),
            max_scan=int(self.cfg.ig_max_scan),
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
        p_ig_y: np.ndarray,
        has_ig: np.ndarray,
        *,
        lam_slope: float = 1e-4,
        force_fp64: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Exact analytic `(loss, grad)` for all 336 combiner params (GPU chunked `< 2 GiB` VRAM)."""
        tot_n = len(y_all)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        chunk = min(4_096, int(self.cfg.gpu_chunk_tokens))

        w_g = x_flat.reshape(12, 28)
        a_all = g_all @ w_g.T  # (tot_n, 12) fp64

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

        gam_ind_sig = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 10], -40.0, 40.0)))
        gam_ind_all = 0.5 * gam_ind_sig * has_ind
        gam_ig_sig = 1.0 / (1.0 + np.exp(-np.clip(a_all[:, 11], -40.0, 40.0)))
        gam_ig_all = 0.85 * gam_ig_sig * has_ig

        mw_f = torch.from_numpy(self.is_mw.astype(np.float64)).to(dev, dtype=tdtype)
        sg_f = 1.0 - mw_f
        mw_np = self.is_mw.astype(np.float64)

        tot_nll = 0.0
        da = np.zeros((tot_n, 12), dtype=np.float64)

        for s0 in range(0, tot_n, chunk):
            s1 = min(tot_n, s0 + chunk)
            mc = s1 - s0
            ls_t = _h2d_cast(lp_s2b[s0:s1], dev, tdtype)
            la_t = _h2d_cast(lp_acbl[s0:s1], dev, tdtype)
            lw_t = _h2d_cast(lp_wkn[s0:s1], dev, tdtype)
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
            gi_c = gam_ind_all[s0:s1]
            gig_c = gam_ig_all[s0:s1]
            p_lin_y = pi_s_all[s0:s1] * p_s_y + pi_a_all[s0:s1] * p_a_y + pi_w_all[s0:s1] * p_w_y
            p_base_y = (1.0 - m_c) * p_poe_y + m_c * p_lin_y
            p_tmp_y = (1.0 - gi_c) * p_base_y + gi_c * p_ind_y[s0:s1]
            p_y = np.maximum((1.0 - gig_c) * p_tmp_y + gig_c * p_ig_y[s0:s1], 1e-30)

            tot_nll -= float(np.log(p_y).sum())
            inv_py = 1.0 / p_y
            w_tmp = (1.0 - gig_c) * inv_py

            c_poe = w_tmp * (1.0 - gi_c) * (1.0 - m_c) * p_poe_y
            da[s0:s1, 0] = -c_poe * (y_sg * ls_y - e_ls_sg) * sig0[s0:s1]
            da[s0:s1, 1] = -c_poe * (y_sg * la_y - e_la_sg) * sig1[s0:s1]
            da[s0:s1, 2] = -c_poe * (y_sg * lw_y - e_lw_sg) * sig2[s0:s1]
            da[s0:s1, 3] = -c_poe * (y_mw * ls_y - e_ls_mw) * sig3[s0:s1]
            da[s0:s1, 4] = -c_poe * (y_mw * la_y - e_la_mw) * sig4[s0:s1]
            da[s0:s1, 5] = -c_poe * (y_mw * lw_y - e_lw_mw) * sig5[s0:s1]
            da[s0:s1, 6] = -c_poe * (y_mw - p_poe_mw)
            da[s0:s1, 7] = -w_tmp * (1.0 - gi_c) * (p_lin_y - p_poe_y) * m_c * (1.0 - m_c)
            da[s0:s1, 8] = -w_tmp * (1.0 - gi_c) * m_c * pi_a_all[s0:s1] * (p_a_y - p_lin_y)
            da[s0:s1, 9] = -w_tmp * (1.0 - gi_c) * m_c * pi_w_all[s0:s1] * (p_w_y - p_lin_y)
            da[s0:s1, 10] = -w_tmp * (p_ind_y[s0:s1] - p_base_y) * (
                0.5 * has_ind[s0:s1] * gam_ind_sig[s0:s1] * (1.0 - gam_ind_sig[s0:s1])
            )
            da[s0:s1, 11] = -(p_ig_y[s0:s1] - p_tmp_y) * inv_py * (
                0.85 * has_ig[s0:s1] * gam_ig_sig[s0:s1] * (1.0 - gam_ig_sig[s0:s1])
            )

        inv_n = 1.0 / float(max(tot_n, 1))
        reg_w = w_g.copy()
        reg_w[:, 0] = 0.0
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
            ig = self._query_doc_ig(arr)
            ctx_f = self._doc_ctx_flags(arr)
            g_f = np.empty((ln, 28), dtype=np.float64)
            _run_parallel_chunks(
                _compute_5exp_gate_features_range,
                ln, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f,
                ig["ig_lens"], ig["ig_match_len"], ig["ig_cnt_eff"], ig["ig_top1_mass"], g_f,
            )
            p_comb = np.empty((ln, self.vocab_size), dtype=np.float32)
            _run_parallel_chunks(
                _apply_5exp_combiner_range,
                ln, p_s2b, p_acbl, p_wkn, self.is_mw,
                ind_t, ind_p, ind_l,
                ig["ig_toks"], ig["ig_probs"], ig["ig_lens"],
                g_f, self.W_gate, p_comb,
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
        *,
        dev_val_docs: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        """Fit 336-param 5-expert combiner on clean fit-deduped `(dev_fit, dev_val)`."""
        del train_docs
        configure_determinism(self.cfg.seed + 501)
        t0 = time.perf_counter()
        self.vocab_size = int(vocab_size)
        if dev_val_docs is not None:
            dev_m5_fit = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
            dev_m5_val = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_val_docs if len(d) > 0]
        else:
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
        g_all = np.empty((tot_n, 28), dtype=np.float64)
        y_all = np.empty(tot_n, dtype=np.int64)
        p_ind_y = np.zeros(tot_n, dtype=np.float64)
        has_ind = np.zeros(tot_n, dtype=np.float64)
        p_ig_y = np.zeros(tot_n, dtype=np.float64)
        has_ig = np.zeros(tot_n, dtype=np.float64)

        pos = 0
        for arr in chosen:
            ln = len(arr)
            p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
            p_acbl, _, ind_t, ind_p, ind_l, t1, t2 = self.acbl.predict_doc_probs_and_h(arr)
            p_wkn = self.wkn.predict_doc_probs(arr)
            ig = self._query_doc_ig(arr)
            ctx_f = self._doc_ctx_flags(arr)

            lp_s2b_f16[pos : pos + ln] = np.log(np.maximum(p_s2b, 1e-30)).astype(np.float16)
            lp_acbl_f16[pos : pos + ln] = np.log(np.maximum(p_acbl, 1e-30)).astype(np.float16)
            lp_wkn_f16[pos : pos + ln] = np.log(np.maximum(p_wkn, 1e-30)).astype(np.float16)
            _run_parallel_chunks(
                _compute_5exp_gate_features_range,
                ln, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f,
                ig["ig_lens"], ig["ig_match_len"], ig["ig_cnt_eff"], ig["ig_top1_mass"],
                g_all[pos : pos + ln],
            )
            y_all[pos : pos + ln] = arr.astype(np.int64)
            ig_toks = ig["ig_toks"]
            ig_probs = ig["ig_probs"]
            ig_lens = ig["ig_lens"]
            for i in range(ln):
                yt = int(arr[i])
                il = int(ind_l[i])
                if il > 0:
                    ind_sum = float(ind_p[i, :il].sum())
                    if ind_sum > 1e-30:
                        has_ind[pos + i] = 1.0
                        acc_p = 0.0
                        for j in range(il):
                            if int(ind_t[i, j]) == yt:
                                acc_p += float(ind_p[i, j])
                        p_ind_y[pos + i] = acc_p / ind_sum
                igl = int(ig_lens[i])
                if igl > 0:
                    ig_sum = float(ig_probs[i, :igl].sum())
                    if ig_sum > 1e-30:
                        has_ig[pos + i] = 1.0
                        acc_ig = 0.0
                        for j in range(igl):
                            if int(ig_toks[i, j]) == yt:
                                acc_ig += float(ig_probs[i, j])
                        p_ig_y[pos + i] = acc_ig / ig_sum
            pos += ln

        x0 = self.W_gate.ravel().astype(np.float64, copy=True)
        res = scipy.optimize.minimize(
            lambda x: self.combiner_loss_and_grad(
                x, lp_s2b_f16, lp_acbl_f16, lp_wkn_f16, g_all, y_all,
                p_ind_y, has_ind, p_ig_y, has_ig, lam_slope=1e-4,
            ),
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-8.0, 8.0)] * 336,
            options={"maxiter": int(self.cfg.s6b_max_iter), "ftol": 1e-9, "gtol": 1e-7},
        )
        self.W_gate = np.ascontiguousarray(res.x.reshape(12, 28), dtype=np.float64)
        ig_active_frac = float(has_ig.mean())

        del lp_s2b_f16, lp_acbl_f16, lp_wkn_f16, g_all, y_all, p_ind_y, has_ind, p_ig_y, has_ig
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        val_comb, val_s2b, val_acbl, val_wkn = self._eval_stream_val_nll(dev_m5_val)
        singles = [("s2b", val_s2b), ("acbl", val_acbl), ("wkn", val_wkn)]
        best_single_name, best_single_val = min(singles, key=lambda kv: kv[1])
        if val_comb < best_single_val - 1e-6:
            self.fallback_mode = None
        else:
            self.fallback_mode = best_single_name

        self.fit_diagnostics = {
            "n_params": 336,
            "dev_fit_tokens_used": int(tot_n),
            "ig_active_frac_dev_fit": round(ig_active_frac, 4),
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
                f"[s6b_b] 5-expert combiner fit ({tot_n:,} clean dev tok, ig_active={ig_active_frac:.3f}, nit={res.nit}): "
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
        ig = self._query_doc_ig(arr)
        ctx_f = self._doc_ctx_flags(arr)
        g_f = np.empty((n, 28), dtype=np.float64)
        _run_parallel_chunks(
            _compute_5exp_gate_features_range,
            n, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f,
            ig["ig_lens"], ig["ig_match_len"], ig["ig_cnt_eff"], ig["ig_top1_mass"], g_f,
        )
        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_5exp_combiner_range,
            n, p_s2b, p_acbl, p_wkn, self.is_mw,
            ind_t, ind_p, ind_l,
            ig["ig_toks"], ig["ig_probs"], ig["ig_lens"],
            g_f, self.W_gate, p_out,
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
        self._ig_stream = InfiniGramStreamState(
            self.sa_idx,
            min_match_len=int(self.cfg.ig_min_match_len),
            max_match_len=int(self.cfg.ig_max_match_len),
            max_scan=int(self.cfg.ig_max_scan),
        )
        self._ig_stream.reset_batch(b)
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

        assert self._ig_stream is not None
        ig = self._ig_stream.step_query_f64(idx)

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

        g_f = np.empty((b_act, 28), dtype=np.float64)
        _run_parallel_chunks(
            _compute_5exp_gate_features_range,
            b_act, p_s2b, p_acbl, p_wkn, ko, cl, t1, t2, ctx_f,
            ig["ig_lens"], ig["ig_match_len"], ig["ig_cnt_eff"], ig["ig_top1_mass"], g_f,
        )
        p_out = np.empty((b_act, self.vocab_size), dtype=np.float32)
        _run_parallel_chunks(
            _apply_5exp_combiner_range,
            b_act, p_s2b, p_acbl, p_wkn, self.is_mw,
            ind_t, ind_p, ind_l,
            ig["ig_toks"], ig["ig_probs"], ig["ig_lens"],
            g_f, self.W_gate, p_out,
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
        assert self._ig_stream is not None
        self._ig_stream.step_observe_batch(idx, toks)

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
# ResidualOutputPolish5ExpertPredictor (`s6b_c_acbl_v2_polish`, Strictly Convex)
# ---------------------------------------------------------------------------

class ResidualOutputPolish5ExpertPredictor:
    """Strictly convex constituent-bias + bilinear polish over 5-expert combiner (`s6b_c_acbl_v2_polish`)."""

    tier: str = "tier1"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        *,
        combiner: ContextGated5ExpertCombinerPredictor,
        cfg: Optional[ACBLv2ScaleConfig] = None,
        name: str = "s6b_c_acbl_v2_polish",
    ) -> None:
        self.combiner = combiner
        self.acbl = combiner.acbl
        self.cfg: ACBLv2ScaleConfig = cfg if cfg is not None else combiner.cfg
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
        tot_n = len(y_all)
        dev = self._device
        tdtype = torch.float64 if (force_fp64 or dev.type == "cpu") else torch.float32
        chunk = min(8_192, int(self.cfg.gpu_chunk_tokens))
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
            lp_c = _h2d_cast(lp_comb[s0:s1], dev, tdtype)
            h_c = _h2d_cast(h_all[s0:s1], dev, tdtype)
            y_c = torch.from_numpy(y_all[s0:s1]).to(dev, dtype=torch.long)
            rows_c = torch.arange(mc, device=dev)

            logits = lp_c + ((h_c @ m_T_t) @ v_eff_T) + db_t[None, :]
            log_p = F.log_softmax(logits, dim=-1)
            tot_nll_gpu -= log_p[rows_c, y_c].double().sum()
            e_c = log_p.exp_()
            e_c[rows_c, y_c] -= 1.0
            g_db += e_c.sum(dim=0, dtype=torch.float64)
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
        *,
        dev_val_docs: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        del train_docs
        configure_determinism(self.cfg.seed + 701)
        t0 = time.perf_counter()
        self.vocab_size = int(vocab_size)
        if dev_val_docs is not None:
            dev_m5_fit = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
            dev_m5_val = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_val_docs if len(d) > 0]
        else:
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
        v_eff_t = torch.from_numpy(np.ascontiguousarray(self.acbl.V_eff)).to(dev, dtype=tdtype)
        v_eff_T = v_eff_t.t().contiguous()
        n_params = d_out * d_out + v + self.n_sf + self.n_sl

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

        del lp_comb_f16, h_all_f32, y_all, v_eff_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        # ONE single chunked (`<= 2,048`) streaming pass over clean deduped `dev_m5_val`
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
        val_chunk = 2048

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
                f"[s6b_c] convex polish fit ({tot_n:,} clean dev tok, {n_params:,} params): "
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
