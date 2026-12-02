"""Track A (`M6-HMM`): Strictly Tier-0 GPU Factored Multi-Timescale EM-HMM Predictors.

Zero derivatives, zero backprop, zero SGD, zero L-BFGS (`tier = "tier0"`):
- `FactoredHMMEMPredictor` (`M6_syn`): H=4096 latent states with factored transition
  T = A @ B (Q=256) and factored emission E = U @ W (R=512). Trained by 100% exact
  closed-form full-batch MAP Baum-Welch EM with overflow-safe independent backward
  normalization (`max_z beta_hat == 1.0`), exact E_{z, w_t}-free emission cancellation
  (`m_t = (alpha_tilde * beta_hat) / (c_t * Z_t)`), and float64 sufficient statistics.
- `StickyTopicHMMEMPredictor` (`M6_top`): H=256 dense sticky macro-topic HMM trained on
  long chunks (`L=1024`) with deterministic 256-token block PLSA EM initialization and
  strong diagonal sticky Dirichlet prior (`top_stay_prior = 0.985`).
- `MultiTimescaleHMMPredictor` (`s3_a_hmm_stand`): Combines `(M6_syn, M6_top)` via neutral
  2-expert `CountGatedPoE(fit_bin_scales=False)` (2 Powell scalars on `dev_docs`).
- `HMMBlendPredictor` (`s3_b_hmm_blend`): Combines `[s2_b_sparse, M6_syn, M6_top]` via
  neutral 3-expert `CountGatedPoE(fit_bin_scales=False)` (3 Powell scalars -> 20 cumulative
  Tier-0 scalars <= 30) with fail-safe non-degradation fallback to exact `s2_b_sparse`.

Determinism & Parity:
- Recurrent filter state `alpha_t` runs strictly in `fp64` with fixed-row `det_mm`
  (`< 1e-12` drift over 10,000-token articles).
- Emission readout `(alpha_tilde @ U) @ W` uses `det_mm` (strict `fp32` on CUDA or when
  `dasan._FORCE_FP32_INFERENCE` is True, `fp64` on CPU) followed by `fp64` clamp &
  renormalization (zero softmax) -> `fp32` probabilities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numba
import numpy as np
import torch

from . import dasan as _dasan_mod
from .dasan import configure_determinism, det_mm
from .sparse_skip import (
    GLOBAL_TIER0_SCALAR_CAP,
    ClassHierarchy,
    CompositionalSparsePredictor,
    CountGatedPoE,
    _safe_log_probs,
)


@dataclass
class HMMEmConfig:
    device: str = "cuda"
    # M6_syn (Factored Syntactic/Contextual HMM)
    h_syn: int = 4096
    q_trans: int = 256
    r_emit: int = 512
    em_iters_syn: int = 15
    chunk_len_syn: int = 256
    batch_seqs_syn: int = 128
    # M6_top (Sticky Macro-Topic HMM)
    h_top: int = 256
    em_iters_top: int = 15
    chunk_len_top: int = 1024
    batch_seqs_top: int = 32
    top_stay_prior: float = 0.985
    plsa_block_len: int = 256
    plsa_iters: int = 10
    # MAP Dirichlet priors
    kappa_trans: float = 1.0
    kappa_emit_u: float = 1.0
    kappa_emit_w: float = 10.0
    kappa_top_diag: float = 500.0
    kappa_top_off: float = 1.0
    kappa_pi: float = 1.0
    # Determinism & PoE tuning
    det_chunk_rows: int = 64
    poe_dev_sample_tokens: int = 16_384
    seed: int = 20261124
    # Optional pure fp64 EM flag (used by exact unit tests; auto-uses fp32 GEMMs on full CUDA)
    em_fp64: bool = False

    @classmethod
    def smoke(cls, device: str = "cpu") -> HMMEmConfig:
        return cls(
            device=device,
            h_syn=64,
            q_trans=16,
            r_emit=32,
            em_iters_syn=4,
            chunk_len_syn=64,
            batch_seqs_syn=16,
            h_top=16,
            em_iters_top=4,
            chunk_len_top=128,
            batch_seqs_top=8,
            top_stay_prior=0.985,
            plsa_block_len=64,
            plsa_iters=6,
            kappa_trans=1.0,
            kappa_emit_u=1.0,
            kappa_emit_w=10.0,
            kappa_top_diag=500.0,
            kappa_top_off=1.0,
            kappa_pi=1.0,
            det_chunk_rows=64,
            poe_dev_sample_tokens=2_048,
            seed=20261124,
            em_fp64=(device == "cpu"),
        )

    @classmethod
    def full(cls, device: str = "cuda") -> HMMEmConfig:
        return cls(
            device=device,
            h_syn=4096,
            q_trans=256,
            r_emit=512,
            em_iters_syn=15,
            chunk_len_syn=256,
            batch_seqs_syn=128,
            h_top=256,
            em_iters_top=15,
            chunk_len_top=1024,
            batch_seqs_top=32,
            top_stay_prior=0.985,
            plsa_block_len=256,
            plsa_iters=10,
            kappa_trans=1.0,
            kappa_emit_u=1.0,
            kappa_emit_w=10.0,
            kappa_top_diag=500.0,
            kappa_top_off=1.0,
            kappa_pi=1.0,
            det_chunk_rows=64,
            poe_dev_sample_tokens=16_384,
            seed=20261124,
            em_fp64=False,
        )


def _resolve_device(device_str: str) -> torch.device:
    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _slice_docs_to_chunks(
    docs: Sequence[np.ndarray], chunk_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slice documents into non-overlapping chunks of length <= chunk_len (deterministic order).

    Returns:
      tokens_2d: int64 (N_chunks, L_max) zero-padded on the right
      lens: int32 (N_chunks,) exact valid length in [1..L_max]
    """
    chunks: list[np.ndarray] = []
    for d in docs:
        arr = np.asarray(d, dtype=np.int64)
        n = len(arr)
        for s in range(0, n, chunk_len):
            seg = arr[s : s + chunk_len]
            if len(seg) > 0:
                chunks.append(seg)
    if not chunks:
        return np.empty((0, 0), dtype=np.int64), np.empty(0, dtype=np.int32)
    l_max = max(len(c) for c in chunks)
    n_c = len(chunks)
    out_tok = np.zeros((n_c, l_max), dtype=np.int64)
    lens = np.empty(n_c, dtype=np.int32)
    for i, seg in enumerate(chunks):
        ln = len(seg)
        out_tok[i, :ln] = seg
        lens[i] = ln
    return out_tok, lens


def _row_normalize_f64(mat: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    clamped = torch.clamp(mat, min=eps)
    return clamped / clamped.sum(dim=-1, keepdim=True)


def _vec_normalize_f64(vec: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    clamped = torch.clamp(vec, min=eps)
    return clamped / clamped.sum()


def _unigram_probs(train_docs: Sequence[np.ndarray], vocab_size: int) -> np.ndarray:
    uni = np.zeros(vocab_size, dtype=np.int64)
    for d in train_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) > 0:
            uni += np.bincount(arr, minlength=vocab_size)
    return (uni.astype(np.float64) + 0.5) / float(uni.sum() + 0.5 * vocab_size)


@numba.njit(cache=True)
def _accum_rows_f64_numba(
    dst_vk: np.ndarray,
    tok_2d: np.ndarray,
    src_3d: np.ndarray,
    mask_2d: np.ndarray,
) -> None:
    """Bit-exact deterministic fp64 row scatter-add on CPU (zero CUDA atomicAdd/index_add_ races).

    dst_vk: float64 (V, K) — contiguous along K for fast SIMD accumulation
    tok_2d: int64 (B, L)
    src_3d: float32 or float64 (B, L, K)
    mask_2d: bool (B, L)
    """
    B, L, K = src_3d.shape
    for b in range(B):
        for t in range(L):
            if mask_2d[b, t]:
                w = tok_2d[b, t]
                for k in range(K):
                    dst_vk[w, k] += float(src_3d[b, t, k])


# ---------------------------------------------------------------------------
# 1. FactoredHMMEMPredictor (`M6_syn`): H=4096, T=A@B (Q=256), E=U@W (R=512)
# ---------------------------------------------------------------------------
class FactoredHMMEMPredictor:
    """Strictly Tier-0 Factored HMM trained by exact full-batch scaled Baum-Welch MAP-EM."""

    name: str = "m6_syn"
    tier: str = "tier0"
    exact_batch_stream_cdf: bool = False

    def __init__(
        self,
        cfg: HMMEmConfig | None = None,
        *,
        classes: ClassHierarchy | None = None,
        name: str = "m6_syn",
    ) -> None:
        self.cfg = cfg if cfg is not None else HMMEmConfig.full()
        self.name = name
        self._provided_classes: ClassHierarchy | None = classes
        self.classes: ClassHierarchy | None = classes
        self._device: torch.device = _resolve_device(self.cfg.device)
        self.device: str = str(self._device)
        self.vocab_size: int = 0
        self.n_tuned_scalars: int = 0
        self._fitted: bool = False
        self.elbo_history: list[float] = []
        self.ll_history: list[float] = []

        # Parameters stored on self._device in fp64 (recurrent filter) + fp32 (CUDA readout)
        self._pi_f64: torch.Tensor | None = None
        self._A_f64: torch.Tensor | None = None
        self._B_f64: torch.Tensor | None = None
        self._U_f64: torch.Tensor | None = None
        self._W_f64: torch.Tensor | None = None
        self._U_T_f64: torch.Tensor | None = None
        self._W_T_f64: torch.Tensor | None = None
        self._U_f32: torch.Tensor | None = None
        self._W_f32: torch.Tensor | None = None

        # Streaming batch state (strictly fp64, per-slot isolated)
        self._alpha_tilde: torch.Tensor | None = None

    def _sync_param_views(
        self,
        pi: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        U: torch.Tensor,
        W: torch.Tensor,
    ) -> None:
        self._pi_f64 = pi.to(device=self._device, dtype=torch.float64).contiguous()
        self._A_f64 = A.to(device=self._device, dtype=torch.float64).contiguous()
        self._B_f64 = B.to(device=self._device, dtype=torch.float64).contiguous()
        self._U_f64 = U.to(device=self._device, dtype=torch.float64).contiguous()
        self._W_f64 = W.to(device=self._device, dtype=torch.float64).contiguous()
        self._U_T_f64 = self._U_f64.t().contiguous()
        self._W_T_f64 = self._W_f64.t().contiguous()
        self._U_f32 = self._U_f64.to(dtype=torch.float32).contiguous()
        self._W_f32 = self._W_f64.to(dtype=torch.float32).contiguous()

    def _init_exchange_aligned(
        self,
        train_docs: Sequence[np.ndarray],
        vocab_size: int,
        p_uni: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic exchange-class-aligned initialization (16 sub-states per c_256 class)."""
        H = int(self.cfg.h_syn)
        Q = int(self.cfg.q_trans)
        R = int(self.cfg.r_emit)
        V = int(vocab_size)
        rng = np.random.default_rng(self.cfg.seed)

        if self._provided_classes is not None and self._provided_classes.vocab_size == V:
            self.classes = self._provided_classes
        else:
            k_mid = min(256, max(2, V // 2))
            k_lo = min(64, k_mid)
            k_levels = (k_lo, k_mid) if k_lo < k_mid else (k_mid,)
            self.classes = ClassHierarchy.fit(
                train_docs, V, k_levels=k_levels, n_iters=3, seed=self.cfg.seed
            )

        tok_to_c = np.asarray(self.classes.tok_to_c_mid, dtype=np.int32)
        K_cls = int(self.classes.mid_k)

        # Empirical class unigram, doc-start class distribution, and class bigram transitions
        uni_cnt = np.zeros(V, dtype=np.float64)
        start_c = np.full(K_cls, 0.5, dtype=np.float64)
        trans_cc = np.full((K_cls, K_cls), 0.1, dtype=np.float64)
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            uni_cnt += np.bincount(arr, minlength=V)
            c_arr = tok_to_c[arr]
            start_c[c_arr[0]] += 1.0
            if len(c_arr) > 1:
                np.add.at(trans_cc, (c_arr[:-1], c_arr[1:]), 1.0)
        start_c /= start_c.sum()
        trans_cc /= trans_cc.sum(axis=1, keepdims=True)

        # Within-class base word distribution P_0(w | c)
        p0_cw = np.zeros((K_cls, V), dtype=np.float64)
        for c in range(K_cls):
            members = self.classes.mid_members[c]
            if len(members) > 0:
                cnts = uni_cnt[members] + 0.5
                p0_cw[c, members] = cnts / cnts.sum()
            else:
                p0_cw[c] = p_uni

        state_c = np.arange(H, dtype=np.int32) % K_cls
        q_c = np.arange(Q, dtype=np.int32) % K_cls
        r_c = np.arange(R, dtype=np.int32) % K_cls

        # pi: proportional to empirical start class frequency with gentle symmetry breaking
        pi_np = start_c[state_c] * rng.gamma(shape=8.0, scale=0.125, size=H)
        pi_np = np.maximum(pi_np, 1e-12)
        pi_np /= pi_np.sum()

        # A (H, Q): state z -> transition bottleneck q aligned with P(c_q | c_z)
        A_np = (0.90 * trans_cc[state_c][:, q_c] + 0.10 / float(K_cls)) * rng.gamma(
            shape=6.0, scale=1.0 / 6.0, size=(H, Q)
        )
        A_np = np.maximum(A_np, 1e-12)
        A_np /= A_np.sum(axis=1, keepdims=True)

        # B (Q, H): bottleneck q -> next state z' aligned with c(z') == c_q(q)
        match_qh = (q_c[:, None] == state_c[None, :]).astype(np.float64)
        row_m = np.maximum(match_qh.sum(axis=1, keepdims=True), 1.0)
        B_base = 0.85 * (match_qh / row_m) + 0.15 / float(H)
        B_np = B_base * rng.gamma(shape=6.0, scale=1.0 / 6.0, size=(Q, H))
        B_np = np.maximum(B_np, 1e-12)
        B_np /= B_np.sum(axis=1, keepdims=True)

        # U (H, R): state z -> emission factor r aligned with c_r(r) == c(z)
        match_hr = (state_c[:, None] == r_c[None, :]).astype(np.float64)
        row_hr = np.maximum(match_hr.sum(axis=1, keepdims=True), 1.0)
        U_base = 0.85 * (match_hr / row_hr) + 0.15 / float(R)
        U_np = U_base * rng.gamma(shape=6.0, scale=1.0 / 6.0, size=(H, R))
        U_np = np.maximum(U_np, 1e-12)
        U_np /= U_np.sum(axis=1, keepdims=True)

        # W (R, V): emission factor r -> word w aligned with P_0(w | c_r) + 1e-3 * p_uni
        W_base = 0.96 * p0_cw[r_c] + 0.04 * p_uni[None, :]
        W_np = W_base * rng.gamma(shape=4.0, scale=0.25, size=(R, V))
        W_np = np.maximum(W_np, 1e-12)
        W_np /= W_np.sum(axis=1, keepdims=True)

        dev = self._device
        return (
            torch.from_numpy(pi_np).to(device=dev, dtype=torch.float64),
            torch.from_numpy(A_np).to(device=dev, dtype=torch.float64),
            torch.from_numpy(B_np).to(device=dev, dtype=torch.float64),
            torch.from_numpy(U_np).to(device=dev, dtype=torch.float64),
            torch.from_numpy(W_np).to(device=dev, dtype=torch.float64),
        )

    def _compute_log_prior(
        self,
        pi: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        U: torch.Tensor,
        W: torch.Tensor,
        p_uni_t: torch.Tensor,
    ) -> float:
        H = int(pi.shape[0])
        Q = int(A.shape[1])
        R = int(U.shape[1])
        lp = 0.0
        if self.cfg.kappa_pi > 0.0:
            lp += float((self.cfg.kappa_pi / float(H)) * torch.log(torch.clamp(pi, min=1e-300)).sum().item())
        if self.cfg.kappa_trans > 0.0:
            lp += float((self.cfg.kappa_trans / float(Q)) * torch.log(torch.clamp(A, min=1e-300)).sum().item())
            lp += float((self.cfg.kappa_trans / float(H)) * torch.log(torch.clamp(B, min=1e-300)).sum().item())
        if self.cfg.kappa_emit_u > 0.0:
            lp += float((self.cfg.kappa_emit_u / float(R)) * torch.log(torch.clamp(U, min=1e-300)).sum().item())
        if self.cfg.kappa_emit_w > 0.0:
            w_prior = self.cfg.kappa_emit_w * p_uni_t
            lp += float((w_prior[None, :] * torch.log(torch.clamp(W, min=1e-300))).sum().item())
        return lp

    @torch.no_grad()
    def _em_epoch(
        self,
        tokens_2d: np.ndarray,
        lens: np.ndarray,
        pi_f64: torch.Tensor,
        A_f64: torch.Tensor,
        B_f64: torch.Tensor,
        U_f64: torch.Tensor,
        W_f64: torch.Tensor,
        p_uni_t: torch.Tensor,
        *,
        use_fp64: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        """Run one exact full-batch scaled Baum-Welch MAP-EM epoch with fp64 sufficient statistics."""
        dev = self._device
        H, Q = int(A_f64.shape[0]), int(A_f64.shape[1])
        R, V = int(W_f64.shape[0]), int(W_f64.shape[1])
        wd = torch.float64 if use_fp64 else torch.float32
        eps_c = 1e-300 if use_fp64 else 1e-38

        pi_w = pi_f64.to(dtype=wd)
        A_w = A_f64.to(dtype=wd)
        B_w = B_f64.to(dtype=wd)
        U_w = U_f64.to(dtype=wd)
        W_w = W_f64.to(dtype=wd)
        A_T = A_w.t().contiguous()
        B_T = B_w.t().contiguous()
        U_T = U_w.t().contiguous()
        W_T = W_w.t().contiguous()

        # Exact float64 sufficient-statistic accumulators across full corpus
        C_pi = torch.zeros(H, device=dev, dtype=torch.float64)
        S_A = torch.zeros((H, Q), device=dev, dtype=torch.float64)
        S_B = torch.zeros((Q, H), device=dev, dtype=torch.float64)
        S_U = torch.zeros((H, R), device=dev, dtype=torch.float64)
        S_W_T_cpu = np.zeros((V, R), dtype=np.float64)
        total_ll = 0.0

        n_seqs = tokens_2d.shape[0]
        bs_max = int(self.cfg.batch_seqs_syn)
        eps_cz = 1e-300 if use_fp64 else 1e-30

        for b0 in range(0, n_seqs, bs_max):
            b1 = min(n_seqs, b0 + bs_max)
            b_lens = lens[b0:b1]
            L_b = int(b_lens.max())
            B_cur = b1 - b0
            tok_np = np.ascontiguousarray(tokens_2d[b0:b1, :L_b], dtype=np.int64)
            tok_b = torch.from_numpy(tok_np).to(device=dev, dtype=torch.long)
            len_t = torch.from_numpy(b_lens).to(device=dev, dtype=torch.long)
            t_idx = torch.arange(L_b, device=dev, dtype=torch.long)
            mask_b = t_idx[None, :] < len_t[:, None]  # (B_cur, L_b) bool
            mask_np = np.ascontiguousarray(np.arange(L_b, dtype=np.int32)[None, :] < b_lens[:, None])

            # Forward pass: store ONLY alpha_hat (B, L, H), u (B, L, Q), and scalar c (B, L)
            alpha_hat_all = torch.empty((B_cur, L_b, H), device=dev, dtype=wd)
            u_all = torch.empty((B_cur, L_b, Q), device=dev, dtype=wd)
            c_all = torch.ones((B_cur, L_b), device=dev, dtype=torch.float64)

            alpha_prev = torch.empty((B_cur, H), device=dev, dtype=wd)
            for t in range(L_b):
                if t == 0:
                    alpha_tilde = pi_w.unsqueeze(0).expand(B_cur, H)
                else:
                    u_t = torch.mm(alpha_prev, A_w)  # (B, Q)
                    u_all[:, t, :] = u_t
                    alpha_tilde = torch.mm(u_t, B_w)  # (B, H)

                w_t = tok_b[:, t]
                W_wt = W_T[w_t]  # (B, R)
                E_wt = torch.mm(W_wt, U_T)  # (B, H)
                unnorm = alpha_tilde * E_wt
                c_t = unnorm.sum(dim=-1, dtype=torch.float64)
                c_safe = torch.clamp(c_t, min=eps_c)
                act = mask_b[:, t]
                c_eff = torch.where(act, c_safe, torch.ones_like(c_safe))
                c_all[:, t] = c_eff
                total_ll += float(torch.where(act, torch.log(c_safe), torch.zeros_like(c_safe)).sum().item())

                ah_t = unnorm / c_safe.to(dtype=wd).unsqueeze(-1)
                if t > 0:
                    ah_t = torch.where(act.unsqueeze(-1), ah_t, alpha_prev)
                alpha_hat_all[:, t, :] = ah_t
                alpha_prev = ah_t

            # Backward pass: independent row-max normalization (max_z beta_hat == 1.0, zero overflow)
            beta_hat = torch.ones((B_cur, H), device=dev, dtype=wd)
            m_U_buf = torch.empty((B_cur, L_b, R), device=dev, dtype=wd)
            for t in range(L_b - 1, -1, -1):
                act = mask_b[:, t]
                act_f = act.to(dtype=wd).unsqueeze(-1)
                ah_t = alpha_hat_all[:, t, :]
                if t == 0:
                    alpha_tilde = pi_w.unsqueeze(0).expand(B_cur, H)
                else:
                    alpha_tilde = torch.mm(u_all[:, t, :], B_w)

                w_t = tok_b[:, t]
                W_wt = W_T[w_t]  # (B, R)
                E_wt = torch.mm(W_wt, U_T)  # (B, H)

                Z_t = (ah_t * beta_hat).sum(dim=-1, dtype=torch.float64)
                Z_safe = torch.clamp(Z_t, min=eps_c)
                cZ_safe = torch.clamp(c_all[:, t] * Z_safe, min=eps_cz)
                inv_cZ = (1.0 / cZ_safe).to(dtype=wd).unsqueeze(-1)

                # Exact E_{z, w_t}-free emission cancellation: m_t = (alpha_tilde * beta_hat) / (c_t * Z_t)
                m_t = (alpha_tilde * beta_hat) * inv_cZ * act_f  # (B, H)
                S_U.add_(torch.mm(m_t.t(), W_wt).to(dtype=torch.float64))
                m_U_buf[:, t, :] = torch.mm(m_t, U_w)

                if t == 0:
                    gamma_0 = (ah_t * beta_hat).to(dtype=torch.float64) / Z_safe.unsqueeze(-1)
                    gamma_0 = gamma_0 * act.to(dtype=torch.float64).unsqueeze(-1)
                    C_pi.add_(gamma_0.sum(dim=0))
                else:
                    e_post = (beta_hat * E_wt) * inv_cZ * act_f  # (B, H)
                    v_post = torch.mm(e_post, B_T)  # (B, Q)
                    S_A.add_(torch.mm(alpha_hat_all[:, t - 1, :].t(), v_post).to(dtype=torch.float64))
                    S_B.add_(torch.mm(u_all[:, t, :].t(), e_post).to(dtype=torch.float64))

                    beta_prev_raw = torch.mm(v_post, A_T)  # (B, H)
                    b_max = torch.clamp(beta_prev_raw.max(dim=-1, keepdim=True).values, min=eps_c)
                    beta_prev = beta_prev_raw / b_max
                    beta_hat = torch.where(act.unsqueeze(-1), beta_prev, beta_hat)

            # One deterministic fp64 CPU row scatter-add per batch (zero CUDA index_add_ nondeterminism)
            _accum_rows_f64_numba(S_W_T_cpu, tok_np, m_U_buf.cpu().numpy(), mask_np)

        S_W = torch.from_numpy(np.ascontiguousarray(S_W_T_cpu.T)).to(device=dev, dtype=torch.float64)

        log_prior = self._compute_log_prior(pi_f64, A_f64, B_f64, U_f64, W_f64, p_uni_t)
        elbo = total_ll + log_prior

        # Exact closed-form MAP M-step in float64
        C_A = A_f64 * S_A
        C_B = B_f64 * S_B
        C_U = U_f64 * S_U
        C_W = W_f64 * S_W

        new_pi = _vec_normalize_f64(C_pi + (self.cfg.kappa_pi / float(H)))
        new_A = _row_normalize_f64(C_A + (self.cfg.kappa_trans / float(Q)))
        new_B = _row_normalize_f64(C_B + (self.cfg.kappa_trans / float(H)))
        new_U = _row_normalize_f64(C_U + (self.cfg.kappa_emit_u / float(R)))
        new_W = _row_normalize_f64(C_W + (self.cfg.kappa_emit_w * p_uni_t[None, :]))
        return new_pi, new_A, new_B, new_U, new_W, total_ll, elbo

    @torch.no_grad()
    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del dev_docs  # Strictly Tier-0 EM on train_docs only (0 tuned dev scalars!)
        configure_determinism(self.cfg.seed)
        self.vocab_size = int(vocab_size)
        p_uni = _unigram_probs(train_docs, self.vocab_size)
        p_uni_t = torch.from_numpy(p_uni).to(device=self._device, dtype=torch.float64)

        pi, A, B, U, W = self._init_exchange_aligned(train_docs, self.vocab_size, p_uni)
        tokens_2d, lens = _slice_docs_to_chunks(train_docs, self.cfg.chunk_len_syn)
        self.elbo_history = []
        self.ll_history = []

        if tokens_2d.shape[0] > 0:
            use_fp64 = bool(self.cfg.em_fp64 or self._device.type == "cpu")
            for _ in range(int(self.cfg.em_iters_syn)):
                pi, A, B, U, W, ll, elbo = self._em_epoch(
                    tokens_2d, lens, pi, A, B, U, W, p_uni_t, use_fp64=use_fp64
                )
                self.ll_history.append(ll)
                self.elbo_history.append(elbo)

        self._sync_param_views(pi, A, B, U, W)
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("FactoredHMMEMPredictor.fit() must be called before predicting")

    def _use_f32_readout(self) -> bool:
        return (self._device.type == "cuda") or bool(_dasan_mod._FORCE_FP32_INFERENCE)

    @torch.no_grad()
    def _readout_probs_from_alpha_tilde(self, alpha_tilde: torch.Tensor) -> torch.Tensor:
        """Readout p_t = clamp_min((alpha_tilde @ U) @ W, 1e-30) renormalized in fp64 -> fp32."""
        cr = int(self.cfg.det_chunk_rows)
        if self._use_f32_readout():
            assert self._U_f32 is not None and self._W_f32 is not None
            h_r = det_mm(alpha_tilde.to(dtype=torch.float32), self._U_f32, chunk_rows=cr)
            p_raw = det_mm(h_r, self._W_f32, chunk_rows=cr).to(dtype=torch.float64)
        else:
            assert self._U_f64 is not None and self._W_f64 is not None
            h_r = det_mm(alpha_tilde, self._U_f64, chunk_rows=cr)
            p_raw = det_mm(h_r, self._W_f64, chunk_rows=cr)
        p_raw = torch.clamp(p_raw, min=1e-30)
        return (p_raw / p_raw.sum(dim=-1, keepdim=True)).to(dtype=torch.float32)

    @torch.no_grad()
    def _advance_alpha_tilde(self, alpha_tilde: torch.Tensor, tokens_t: torch.Tensor) -> torch.Tensor:
        """Exact fp64 recurrent filter update using fixed-row det_mm -> <1e-12 drift & batch==stream."""
        assert self._A_f64 is not None and self._B_f64 is not None
        assert self._U_T_f64 is not None and self._W_T_f64 is not None
        cr = int(self.cfg.det_chunk_rows)
        W_wt = self._W_T_f64[tokens_t]  # (B, R) fp64
        E_wt = det_mm(W_wt, self._U_T_f64, chunk_rows=cr)  # (B, H) fp64
        unnorm = alpha_tilde * E_wt
        c_t = torch.clamp(unnorm.sum(dim=-1, keepdim=True), min=1e-300)
        alpha_hat = unnorm / c_t
        u_next = det_mm(alpha_hat, self._A_f64, chunk_rows=cr)
        return det_mm(u_next, self._B_f64, chunk_rows=cr)

    @torch.no_grad()
    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self._pi_f64 is not None
        toks = np.asarray(doc_tokens, dtype=np.int64)
        n = len(toks)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        H = int(self._pi_f64.shape[0])
        tok_t = torch.from_numpy(toks).to(device=self._device, dtype=torch.long)
        alpha_all = torch.empty((n, H), device=self._device, dtype=torch.float64)
        cur = self._pi_f64.unsqueeze(0)  # (1, H)
        for t in range(n):
            alpha_all[t] = cur[0]
            if t + 1 < n:
                cur = self._advance_alpha_tilde(cur, tok_t[t : t + 1])
        # Compute readout in chunks matching det_chunk_rows (keeps VRAM tiny on long docs)
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        blk = max(int(self.cfg.det_chunk_rows) * 4, 256)
        for s in range(0, n, blk):
            e = min(n, s + blk)
            out[s:e] = self._readout_probs_from_alpha_tilde(alpha_all[s:e]).cpu().numpy()
        return out

    @torch.no_grad()
    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        assert self._pi_f64 is not None
        B = int(batch_size)
        self._alpha_tilde = self._pi_f64.unsqueeze(0).expand(B, -1).clone()

    @torch.no_grad()
    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self._alpha_tilde is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        if len(idx_np) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        idx_t = torch.from_numpy(idx_np).to(device=self._device, dtype=torch.long)
        return self._readout_probs_from_alpha_tilde(self._alpha_tilde[idx_t]).cpu().numpy()

    @torch.no_grad()
    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        assert self._alpha_tilde is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        if len(idx_np) == 0:
            return
        idx_t = torch.from_numpy(idx_np).to(device=self._device, dtype=torch.long)
        tok_t = torch.from_numpy(np.asarray(tokens, dtype=np.int64)).to(device=self._device, dtype=torch.long)
        self._alpha_tilde[idx_t] = self._advance_alpha_tilde(self._alpha_tilde[idx_t], tok_t)


# ---------------------------------------------------------------------------
# 2. StickyTopicHMMEMPredictor (`M6_top`): H=256 Dense Sticky Macro-Topic HMM
# ---------------------------------------------------------------------------
class StickyTopicHMMEMPredictor:
    """Strictly Tier-0 H=256 sticky macro-topic HMM trained on long chunks (L=1024)."""

    name: str = "m6_top"
    tier: str = "tier0"
    exact_batch_stream_cdf: bool = False

    def __init__(
        self,
        cfg: HMMEmConfig | None = None,
        *,
        name: str = "m6_top",
    ) -> None:
        self.cfg = cfg if cfg is not None else HMMEmConfig.full()
        self.name = name
        self._device: torch.device = _resolve_device(self.cfg.device)
        self.device: str = str(self._device)
        self.vocab_size: int = 0
        self.n_tuned_scalars: int = 0
        self._fitted: bool = False
        self.elbo_history: list[float] = []
        self.ll_history: list[float] = []

        self._pi_f64: torch.Tensor | None = None
        self._T_f64: torch.Tensor | None = None
        self._E_f64: torch.Tensor | None = None
        self._E_T_f64: torch.Tensor | None = None
        self._E_f32: torch.Tensor | None = None
        self._alpha_tilde: torch.Tensor | None = None

    def _sync_param_views(self, pi: torch.Tensor, T: torch.Tensor, E: torch.Tensor) -> None:
        self._pi_f64 = pi.to(device=self._device, dtype=torch.float64).contiguous()
        self._T_f64 = T.to(device=self._device, dtype=torch.float64).contiguous()
        self._E_f64 = E.to(device=self._device, dtype=torch.float64).contiguous()
        self._E_T_f64 = self._E_f64.t().contiguous()
        self._E_f32 = self._E_f64.to(dtype=torch.float32).contiguous()

    @torch.no_grad()
    def _init_plsa_sticky(
        self,
        train_docs: Sequence[np.ndarray],
        vocab_size: int,
        p_uni: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic 256-token block PLSA EM initialization + sticky diagonal transition prior."""
        H = int(self.cfg.h_top)
        V = int(vocab_size)
        dev = self._device
        rng = np.random.default_rng(self.cfg.seed + 101)

        # Build compact block-token list (up to 32,768 deterministic strided blocks of plsa_block_len)
        blk_len = int(self.cfg.plsa_block_len)
        blocks_all: list[np.ndarray] = []
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int64)
            for s in range(0, len(arr), blk_len):
                seg = arr[s : s + blk_len]
                if len(seg) >= 4:
                    blocks_all.append(seg)

        # Initial topic-word matrix E (H, V) via fixed-seed Dirichlet perturbation around p_uni
        E_np = p_uni[None, :] * rng.gamma(shape=2.0, scale=0.5, size=(H, V))
        E_np = np.maximum(E_np, 1e-12)
        E_np /= E_np.sum(axis=1, keepdims=True)
        E_t = torch.from_numpy(E_np).to(device=dev, dtype=torch.float64)
        p_uni_t = torch.from_numpy(p_uni).to(device=dev, dtype=torch.float64)

        if blocks_all:
            max_blks = 16_384
            step = max(1, len(blocks_all) // max_blks)
            chosen = blocks_all[::step][:max_blks]
            n_b = len(chosen)
            # Pack chosen blocks into padded 2D array for fast vectorized GPU/CPU PLSA EM
            l_max = max(len(b) for b in chosen)
            blk_tok = np.zeros((n_b, l_max), dtype=np.int64)
            blk_mask = np.zeros((n_b, l_max), dtype=np.float64)
            blk_mask_bool = np.zeros((n_b, l_max), dtype=np.bool_)
            for bi, seg in enumerate(chosen):
                ln = len(seg)
                blk_tok[bi, :ln] = seg
                blk_mask[bi, :ln] = 1.0
                blk_mask_bool[bi, :ln] = True

            theta = torch.full((n_b, H), 1.0 / float(H), device=dev, dtype=torch.float64)
            plsa_bs = 512
            wd = torch.float64 if (self.cfg.em_fp64 or dev.type == "cpu") else torch.float32
            for _ in range(int(self.cfg.plsa_iters)):
                E_T = E_t.to(dtype=wd).t().contiguous()  # (V, H)
                C_E_T_cpu = np.zeros((V, H), dtype=np.float64)
                new_theta = torch.empty_like(theta)
                for s in range(0, n_b, plsa_bs):
                    e = min(n_b, s + plsa_bs)
                    tb_np = np.ascontiguousarray(blk_tok[s:e], dtype=np.int64)
                    mb_bool_np = np.ascontiguousarray(blk_mask_bool[s:e])
                    tb = torch.from_numpy(tb_np).to(device=dev, dtype=torch.long)  # (B, L)
                    mb = torch.from_numpy(blk_mask[s:e]).to(device=dev, dtype=wd)  # (B, L)
                    th_b = theta[s:e].to(dtype=wd)  # (B, H)
                    # Posterior P(h | blk, w_{b,l}) proportional to theta[b, h] * E[h, w_{b,l}]
                    Ew = E_T[tb]  # (B, L, H)
                    post = Ew * th_b.unsqueeze(1)
                    denom = torch.clamp(post.sum(dim=-1, keepdim=True), min=1e-30)
                    post = (post / denom) * mb.unsqueeze(-1)  # (B, L, H)
                    th_cnt = post.sum(dim=1, dtype=torch.float64) + 0.1
                    new_theta[s:e] = th_cnt / th_cnt.sum(dim=-1, keepdim=True)
                    _accum_rows_f64_numba(C_E_T_cpu, tb_np, post.cpu().numpy(), mb_bool_np)
                theta = new_theta
                C_E = torch.from_numpy(np.ascontiguousarray(C_E_T_cpu.T)).to(device=dev, dtype=torch.float64)
                E_t = _row_normalize_f64(C_E + self.cfg.kappa_emit_w * p_uni_t[None, :])
            pi_t = _vec_normalize_f64(theta.mean(dim=0) + (self.cfg.kappa_pi / float(H)))
        else:
            pi_t = torch.full((H,), 1.0 / float(H), device=dev, dtype=torch.float64)

        stay = float(np.clip(self.cfg.top_stay_prior, 0.5, 0.999))
        if H == 1:
            T_np = np.ones((1, 1), dtype=np.float64)
        else:
            off = (1.0 - stay) / float(H - 1)
            T_np = np.full((H, H), off, dtype=np.float64)
            np.fill_diagonal(T_np, stay)
            # Tiny deterministic off-diagonal symmetry breaking
            T_np = T_np * (0.98 + 0.04 * rng.random((H, H)))
            T_np /= T_np.sum(axis=1, keepdims=True)
        T_t = torch.from_numpy(T_np).to(device=dev, dtype=torch.float64)
        return pi_t, T_t, E_t

    def _compute_log_prior(
        self,
        pi: torch.Tensor,
        T: torch.Tensor,
        E: torch.Tensor,
        p_uni_t: torch.Tensor,
        t_prior_mat: torch.Tensor,
    ) -> float:
        H = int(pi.shape[0])
        lp = 0.0
        if self.cfg.kappa_pi > 0.0:
            lp += float((self.cfg.kappa_pi / float(H)) * torch.log(torch.clamp(pi, min=1e-300)).sum().item())
        lp += float((t_prior_mat * torch.log(torch.clamp(T, min=1e-300))).sum().item())
        if self.cfg.kappa_emit_w > 0.0:
            lp += float(((self.cfg.kappa_emit_w * p_uni_t)[None, :] * torch.log(torch.clamp(E, min=1e-300))).sum().item())
        return lp

    @torch.no_grad()
    def _em_epoch(
        self,
        tokens_2d: np.ndarray,
        lens: np.ndarray,
        pi_f64: torch.Tensor,
        T_f64: torch.Tensor,
        E_f64: torch.Tensor,
        p_uni_t: torch.Tensor,
        t_prior_mat: torch.Tensor,
        *,
        use_fp64: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        dev = self._device
        H, V = int(E_f64.shape[0]), int(E_f64.shape[1])
        wd = torch.float64 if use_fp64 else torch.float32
        eps_c = 1e-300 if use_fp64 else 1e-38

        pi_w = pi_f64.to(dtype=wd)
        T_w = T_f64.to(dtype=wd)
        T_T = T_w.t().contiguous()
        E_T = E_f64.to(dtype=wd).t().contiguous()  # (V, H)

        C_pi = torch.zeros(H, device=dev, dtype=torch.float64)
        S_T = torch.zeros((H, H), device=dev, dtype=torch.float64)
        C_E_T_cpu = np.zeros((V, H), dtype=np.float64)
        total_ll = 0.0

        n_seqs = tokens_2d.shape[0]
        bs_max = int(self.cfg.batch_seqs_top)
        eps_cz = 1e-300 if use_fp64 else 1e-30

        for b0 in range(0, n_seqs, bs_max):
            b1 = min(n_seqs, b0 + bs_max)
            b_lens = lens[b0:b1]
            L_b = int(b_lens.max())
            B_cur = b1 - b0
            tok_np = np.ascontiguousarray(tokens_2d[b0:b1, :L_b], dtype=np.int64)
            tok_b = torch.from_numpy(tok_np).to(device=dev, dtype=torch.long)
            len_t = torch.from_numpy(b_lens).to(device=dev, dtype=torch.long)
            t_idx = torch.arange(L_b, device=dev, dtype=torch.long)
            mask_b = t_idx[None, :] < len_t[:, None]
            mask_np = np.ascontiguousarray(np.arange(L_b, dtype=np.int32)[None, :] < b_lens[:, None])

            alpha_hat_all = torch.empty((B_cur, L_b, H), device=dev, dtype=wd)
            c_all = torch.ones((B_cur, L_b), device=dev, dtype=torch.float64)
            alpha_prev = torch.empty((B_cur, H), device=dev, dtype=wd)

            for t in range(L_b):
                if t == 0:
                    alpha_tilde = pi_w.unsqueeze(0).expand(B_cur, H)
                else:
                    alpha_tilde = torch.mm(alpha_prev, T_w)
                E_wt = E_T[tok_b[:, t]]  # (B, H)
                unnorm = alpha_tilde * E_wt
                c_t = unnorm.sum(dim=-1, dtype=torch.float64)
                c_safe = torch.clamp(c_t, min=eps_c)
                act = mask_b[:, t]
                c_all[:, t] = torch.where(act, c_safe, torch.ones_like(c_safe))
                total_ll += float(torch.where(act, torch.log(c_safe), torch.zeros_like(c_safe)).sum().item())

                ah_t = unnorm / c_safe.to(dtype=wd).unsqueeze(-1)
                if t > 0:
                    ah_t = torch.where(act.unsqueeze(-1), ah_t, alpha_prev)
                alpha_hat_all[:, t, :] = ah_t
                alpha_prev = ah_t

            beta_hat = torch.ones((B_cur, H), device=dev, dtype=wd)
            gamma_buf = torch.empty((B_cur, L_b, H), device=dev, dtype=wd)
            for t in range(L_b - 1, -1, -1):
                act = mask_b[:, t]
                act_f = act.to(dtype=wd).unsqueeze(-1)
                ah_t = alpha_hat_all[:, t, :]
                w_t = tok_b[:, t]
                E_wt = E_T[w_t]

                Z_t = (ah_t * beta_hat).sum(dim=-1, dtype=torch.float64)
                Z_safe = torch.clamp(Z_t, min=eps_c)
                gamma_t = (ah_t * beta_hat).to(dtype=torch.float64) / Z_safe.unsqueeze(-1)
                gamma_t = gamma_t * act.to(dtype=torch.float64).unsqueeze(-1)
                gamma_buf[:, t, :] = gamma_t.to(dtype=wd)

                if t == 0:
                    C_pi.add_(gamma_t.sum(dim=0))
                else:
                    cZ_safe = torch.clamp(c_all[:, t] * Z_safe, min=eps_cz)
                    inv_cZ = (1.0 / cZ_safe).to(dtype=wd).unsqueeze(-1)
                    e_post = (beta_hat * E_wt) * inv_cZ * act_f
                    S_T.add_(torch.mm(alpha_hat_all[:, t - 1, :].t(), e_post).to(dtype=torch.float64))

                    beta_prev_raw = torch.mm(e_post, T_T)
                    b_max = torch.clamp(beta_prev_raw.max(dim=-1, keepdim=True).values, min=eps_c)
                    beta_prev = beta_prev_raw / b_max
                    beta_hat = torch.where(act.unsqueeze(-1), beta_prev, beta_hat)

            _accum_rows_f64_numba(C_E_T_cpu, tok_np, gamma_buf.cpu().numpy(), mask_np)

        C_E = torch.from_numpy(np.ascontiguousarray(C_E_T_cpu.T)).to(device=dev, dtype=torch.float64)

        log_prior = self._compute_log_prior(pi_f64, T_f64, E_f64, p_uni_t, t_prior_mat)
        elbo = total_ll + log_prior

        C_T = T_f64 * S_T
        new_pi = _vec_normalize_f64(C_pi + (self.cfg.kappa_pi / float(H)))
        new_T = _row_normalize_f64(C_T + t_prior_mat)
        new_E = _row_normalize_f64(C_E + (self.cfg.kappa_emit_w * p_uni_t[None, :]))
        return new_pi, new_T, new_E, total_ll, elbo

    @torch.no_grad()
    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        del dev_docs  # Strictly Tier-0 EM on train_docs only (0 tuned dev scalars!)
        configure_determinism(self.cfg.seed + 101)
        self.vocab_size = int(vocab_size)
        H = int(self.cfg.h_top)
        p_uni = _unigram_probs(train_docs, self.vocab_size)
        p_uni_t = torch.from_numpy(p_uni).to(device=self._device, dtype=torch.float64)

        # Sticky diagonal Dirichlet prior matrix on T
        t_prior = torch.full((H, H), float(self.cfg.kappa_top_off) / float(max(H - 1, 1)), device=self._device, dtype=torch.float64)
        t_prior.fill_diagonal_(float(self.cfg.kappa_top_diag))

        pi, T, E = self._init_plsa_sticky(train_docs, self.vocab_size, p_uni)
        tokens_2d, lens = _slice_docs_to_chunks(train_docs, self.cfg.chunk_len_top)
        self.elbo_history = []
        self.ll_history = []

        if tokens_2d.shape[0] > 0:
            use_fp64 = bool(self.cfg.em_fp64 or self._device.type == "cpu")
            for _ in range(int(self.cfg.em_iters_top)):
                pi, T, E, ll, elbo = self._em_epoch(
                    tokens_2d, lens, pi, T, E, p_uni_t, t_prior, use_fp64=use_fp64
                )
                self.ll_history.append(ll)
                self.elbo_history.append(elbo)

        self._sync_param_views(pi, T, E)
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("StickyTopicHMMEMPredictor.fit() must be called before predicting")

    def _use_f32_readout(self) -> bool:
        return (self._device.type == "cuda") or bool(_dasan_mod._FORCE_FP32_INFERENCE)

    @torch.no_grad()
    def _readout_probs_from_alpha_tilde(self, alpha_tilde: torch.Tensor) -> torch.Tensor:
        cr = int(self.cfg.det_chunk_rows)
        if self._use_f32_readout():
            assert self._E_f32 is not None
            p_raw = det_mm(alpha_tilde.to(dtype=torch.float32), self._E_f32, chunk_rows=cr).to(dtype=torch.float64)
        else:
            assert self._E_f64 is not None
            p_raw = det_mm(alpha_tilde, self._E_f64, chunk_rows=cr)
        p_raw = torch.clamp(p_raw, min=1e-30)
        return (p_raw / p_raw.sum(dim=-1, keepdim=True)).to(dtype=torch.float32)

    @torch.no_grad()
    def _advance_alpha_tilde(self, alpha_tilde: torch.Tensor, tokens_t: torch.Tensor) -> torch.Tensor:
        assert self._T_f64 is not None and self._E_T_f64 is not None
        cr = int(self.cfg.det_chunk_rows)
        E_wt = self._E_T_f64[tokens_t]
        unnorm = alpha_tilde * E_wt
        c_t = torch.clamp(unnorm.sum(dim=-1, keepdim=True), min=1e-300)
        alpha_hat = unnorm / c_t
        return det_mm(alpha_hat, self._T_f64, chunk_rows=cr)

    @torch.no_grad()
    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self._pi_f64 is not None
        toks = np.asarray(doc_tokens, dtype=np.int64)
        n = len(toks)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        H = int(self._pi_f64.shape[0])
        tok_t = torch.from_numpy(toks).to(device=self._device, dtype=torch.long)
        alpha_all = torch.empty((n, H), device=self._device, dtype=torch.float64)
        cur = self._pi_f64.unsqueeze(0)
        for t in range(n):
            alpha_all[t] = cur[0]
            if t + 1 < n:
                cur = self._advance_alpha_tilde(cur, tok_t[t : t + 1])
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        blk = max(int(self.cfg.det_chunk_rows) * 4, 256)
        for s in range(0, n, blk):
            e = min(n, s + blk)
            out[s:e] = self._readout_probs_from_alpha_tilde(alpha_all[s:e]).cpu().numpy()
        return out

    @torch.no_grad()
    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        assert self._pi_f64 is not None
        B = int(batch_size)
        self._alpha_tilde = self._pi_f64.unsqueeze(0).expand(B, -1).clone()

    @torch.no_grad()
    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self._alpha_tilde is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        if len(idx_np) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        idx_t = torch.from_numpy(idx_np).to(device=self._device, dtype=torch.long)
        return self._readout_probs_from_alpha_tilde(self._alpha_tilde[idx_t]).cpu().numpy()

    @torch.no_grad()
    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        assert self._alpha_tilde is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        if len(idx_np) == 0:
            return
        idx_t = torch.from_numpy(idx_np).to(device=self._device, dtype=torch.long)
        tok_t = torch.from_numpy(np.asarray(tokens, dtype=np.int64)).to(device=self._device, dtype=torch.long)
        self._alpha_tilde[idx_t] = self._advance_alpha_tilde(self._alpha_tilde[idx_t], tok_t)


# ---------------------------------------------------------------------------
# 3. MultiTimescaleHMMPredictor (`s3_a_hmm_stand`): M6_syn + M6_top Standalone
# ---------------------------------------------------------------------------
def _check_monotonic(hist: Sequence[float], tol: float = 1e-3) -> bool:
    if len(hist) <= 1:
        return True
    for i in range(len(hist) - 1):
        if hist[i + 1] < hist[i] - tol:
            return False
    return True


class MultiTimescaleHMMPredictor:
    """Strictly Tier-0 standalone multi-timescale HMM (`M6_syn` + `M6_top` via 2-scalar neutral PoE)."""

    name: str = "s3_a_hmm_stand"
    tier: str = "tier0"
    exact_batch_stream_cdf: bool = False

    def __init__(
        self,
        cfg: HMMEmConfig | None = None,
        *,
        classes: ClassHierarchy | None = None,
        name: str = "s3_a_hmm_stand",
    ) -> None:
        self.cfg = cfg if cfg is not None else HMMEmConfig.full()
        self.name = name
        self.syn = FactoredHMMEMPredictor(cfg=self.cfg, classes=classes, name="m6_syn")
        self.top = StickyTopicHMMEMPredictor(cfg=self.cfg, name="m6_top")
        self.device: str = self.syn.device
        self.vocab_size: int = 0
        self.poe = CountGatedPoE(
            n_experts=2,
            expert_weights=[0.85, 0.25],
            bin_anchor_scales=[1.0, 1.0, 1.0, 1.0],
            fit_bin_scales=False,
        )
        self.n_tuned_scalars: int = int(self.poe.n_tuned_scalars)  # 2
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.syn.fit(train_docs, dev_docs, self.vocab_size)
        self.top.fit(train_docs, dev_docs, self.vocab_size)

        poe_dev_nll = float("nan")
        non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if non_empty:
            step_d = max(1, len(non_empty) // 32)
            chosen = non_empty[::step_d]
            total_chosen = sum(len(d) for d in chosen)
            tok_stride = max(1, total_chosen // max(1, int(self.cfg.poe_dev_sample_tokens)))

            lp_syn_l, lp_top_l, tgt_l = [], [], []
            for d in chosen:
                p_syn = self.syn.predict_doc_probs(d)
                p_top = self.top.predict_doc_probs(d)
                sl = slice(0, len(d), tok_stride)
                lp_syn_l.append(_safe_log_probs(p_syn[sl]))
                lp_top_l.append(_safe_log_probs(p_top[sl]))
                tgt_l.append(d[sl])

            tgts = np.concatenate(tgt_l)
            zeros_ko = np.zeros(len(tgts), dtype=np.int8)
            zeros_cl = np.zeros(len(tgts), dtype=np.int16)
            poe_dev_nll = self.poe.fit_powell(
                [np.concatenate(lp_syn_l, axis=0), np.concatenate(lp_top_l, axis=0)],
                tgts,
                zeros_ko,
                zeros_cl,
                prior_scalars=0,
                max_total_scalars=GLOBAL_TIER0_SCALAR_CAP,
                maxiter=40,
                maxfev=120,
            )

        tol_syn = 1e-7 if (self.cfg.em_fp64 or self.syn._device.type == "cpu") else 1e-2
        tol_top = 1e-7 if (self.cfg.em_fp64 or self.top._device.type == "cpu") else 1e-2
        self.fit_diagnostics = {
            "syn_elbo_history": list(self.syn.elbo_history),
            "top_elbo_history": list(self.top.elbo_history),
            "syn_ll_history": list(self.syn.ll_history),
            "top_ll_history": list(self.top.ll_history),
            "em_monotonic_syn": _check_monotonic(self.syn.elbo_history, tol=tol_syn),
            "em_monotonic_top": _check_monotonic(self.top.elbo_history, tol=tol_top),
            "poe_params": self.poe.params_dict(),
            "poe_dev_nll": poe_dev_nll,
        }
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("MultiTimescaleHMMPredictor.fit() must be called before predicting")

    def predict_doc_hmm_pair(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_syn fp32 (N, V), p_top fp32 (N, V))` for reuse by `HMMBlendPredictor`."""
        self._check_fitted()
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        return self.syn.predict_doc_probs(arr), self.top.predict_doc_probs(arr)

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p_syn, p_top = self.predict_doc_hmm_pair(doc_tokens)
        n = p_syn.shape[0]
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        ko = np.zeros(n, dtype=np.int8)
        cl = np.zeros(n, dtype=np.int16)
        return self.poe.combine_logprobs([_safe_log_probs(p_syn), _safe_log_probs(p_top)], ko, cl)

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        self.syn.reset_batch(batch_size)
        self.top.reset_batch(batch_size)

    def step_predict_hmm_pair(self, active_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        return self.syn.step_predict_batch(idx), self.top.step_predict_batch(idx)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p_syn, p_top = self.step_predict_hmm_pair(active_idx)
        b = p_syn.shape[0]
        if b == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        ko = np.zeros(b, dtype=np.int8)
        cl = np.zeros(b, dtype=np.int16)
        return self.poe.combine_logprobs([_safe_log_probs(p_syn), _safe_log_probs(p_top)], ko, cl)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.syn.step_observe_batch(idx, toks)
        self.top.step_observe_batch(idx, toks)


# ---------------------------------------------------------------------------
# 4. HMMBlendPredictor (`s3_b_hmm_blend`): [s2_b_sparse, M6_syn, M6_top]
# ---------------------------------------------------------------------------
class HMMBlendPredictor:
    """Strictly Tier-0 neutral PoE blend over `[s2_b_sparse, M6_syn, M6_top]` with fallback guard."""

    name: str = "s3_b_hmm_blend"
    tier: str = "tier0"
    exact_batch_stream_cdf: bool = False

    def __init__(
        self,
        *,
        s2b: CompositionalSparsePredictor,
        hmm: MultiTimescaleHMMPredictor,
        name: str = "s3_b_hmm_blend",
        poe_dev_sample_tokens: int = 16_384,
    ) -> None:
        self.s2b = s2b
        self.hmm = hmm
        self.name = name
        self.device: str = str(hmm.device)
        self.vocab_size: int = int(s2b.vocab_size)
        self.poe_dev_sample_tokens: int = int(poe_dev_sample_tokens)
        self.poe = CountGatedPoE(
            n_experts=3,
            expert_weights=[0.95, 0.20, 0.15],
            bin_anchor_scales=[1.0, 1.0, 1.0, 1.0],
            fit_bin_scales=False,
        )
        # Blend uses s2b (17) + raw M6_syn (0) + raw M6_top (0) + neutral PoE (3) = 20 <= 30!
        self.prior_scalars: int = int(s2b.n_tuned_scalars)
        self.n_tuned_scalars: int = self.prior_scalars + int(self.poe.n_tuned_scalars)
        self.fell_back_to_s2b: bool = False
        self.base_dev_fit_nll: float | None = None
        self.poe_dev_fit_nll: float | None = None
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit only the 3 neutral PoE weights strictly on `dev_docs` (which is `dev_m5_fit`)."""
        del train_docs
        self.vocab_size = int(vocab_size)
        # Enforce global Tier-0 scalar cap even including standalone s3_a PoE (20 + 2 = 22 <= 30)
        total_with_stand = self.n_tuned_scalars + int(self.hmm.n_tuned_scalars)
        if total_with_stand > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(
                f"{self.name}: cumulative Tier-0 scalars {total_with_stand} > {GLOBAL_TIER0_SCALAR_CAP}"
            )

        non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if not non_empty:
            self.fell_back_to_s2b = True
            self._fitted = True
            return

        step_d = max(1, len(non_empty) // 32)
        chosen = non_empty[::step_d]
        total_chosen = sum(len(d) for d in chosen)
        tok_stride = max(1, total_chosen // max(1, self.poe_dev_sample_tokens))

        lp_s2b_l, lp_syn_l, lp_top_l = [], [], []
        tgt_l, ko_l, cl_l = [], [], []
        for d in chosen:
            p_s2b, ko, cl = self.s2b.predict_doc_components(d)
            p_syn, p_top = self.hmm.predict_doc_hmm_pair(d)
            sl = slice(0, len(d), tok_stride)
            lp_s2b_l.append(_safe_log_probs(p_s2b[sl]))
            lp_syn_l.append(_safe_log_probs(p_syn[sl]))
            lp_top_l.append(_safe_log_probs(p_top[sl]))
            tgt_l.append(d[sl])
            ko_l.append(ko[sl])
            cl_l.append(cl[sl])

        lp_s2b_all = np.concatenate(lp_s2b_l, axis=0)
        lp_syn_all = np.concatenate(lp_syn_l, axis=0)
        lp_top_all = np.concatenate(lp_top_l, axis=0)
        tgts = np.concatenate(tgt_l)
        ko_all = np.concatenate(ko_l)
        cl_all = np.concatenate(cl_l)

        base_dev_fit_nll = float(-lp_s2b_all[np.arange(len(tgts)), tgts].astype(np.float64).mean())
        poe_dev_fit_nll = self.poe.fit_powell(
            [lp_s2b_all, lp_syn_all, lp_top_all],
            tgts,
            ko_all,
            cl_all,
            prior_scalars=self.prior_scalars + int(self.hmm.n_tuned_scalars),
            max_total_scalars=GLOBAL_TIER0_SCALAR_CAP,
            maxiter=40,
            maxfev=150,
        )

        # non-degradation fallback: revert strictly to exact p_s2b if blend does not improve dev_fit
        self.base_dev_fit_nll = base_dev_fit_nll
        self.poe_dev_fit_nll = poe_dev_fit_nll
        if poe_dev_fit_nll >= base_dev_fit_nll - 1e-6:
            self.fell_back_to_s2b = True
        else:
            self.fell_back_to_s2b = False

        self.fit_diagnostics = {
            "base_dev_fit_nll": base_dev_fit_nll,
            "poe_dev_fit_nll": poe_dev_fit_nll,
            "fell_back_to_s2b": self.fell_back_to_s2b,
            "poe_params": self.poe.params_dict(),
            "total_tier0_scalars_blend": self.n_tuned_scalars,
            "total_tier0_scalars_incl_stand": total_with_stand,
        }
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("HMMBlendPredictor.fit() must be called before predicting")

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(arr) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
        if self.fell_back_to_s2b:
            return p_s2b
        p_syn, p_top = self.hmm.predict_doc_hmm_pair(arr)
        return self.poe.combine_logprobs(
            [_safe_log_probs(p_s2b), _safe_log_probs(p_syn), _safe_log_probs(p_top)],
            ko,
            cl,
        )

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        self.s2b.reset_batch(batch_size)
        if not self.fell_back_to_s2b:
            self.hmm.reset_batch(batch_size)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        if len(idx) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_s2b, ko, cl = self.s2b.step_predict_components(idx)
        if self.fell_back_to_s2b:
            return p_s2b
        p_syn, p_top = self.hmm.step_predict_hmm_pair(idx)
        return self.poe.combine_logprobs(
            [_safe_log_probs(p_s2b), _safe_log_probs(p_syn), _safe_log_probs(p_top)],
            ko,
            cl,
        )

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.s2b.step_observe_batch(idx, toks)
        if not self.fell_back_to_s2b:
            self.hmm.step_observe_batch(idx, toks)
