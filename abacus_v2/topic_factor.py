"""Step 7 Track 7D (D3): Online Causal Bayesian Topic Factor Model (Batch Variational LDA + Fold-In).

Strictly Tier-1 (`tier = "tier1"`, `exact_batch_stream_cdf = True`):
zero neural networks, zero backpropagation, zero SGD/Adam, zero minibatch updates,
zero `torch`, zero `index_add_`/`scatter_add_`/`argpartition`.

Architecture (Step 7 locked contract v2 §3 D3):
- Training (strictly full-batch CPU `fp64` deterministic mean-field variational EM,
  Blei, Ng & Jordan 2003, `K = 256` topics, `30` EM iterations, seeded anchor-document
  initialization, fixed-partition deterministic sufficient-statistic reduction so results
  are bit-identical across thread counts):
    * Produces frozen topic-word matrix `phi (K, V) fp64` (row-stochastic) and Dirichlet
      prior `alpha_fold > 0` saved to `.npz` with recorded SHA-256 (Rule R2).
- Online Causal Fold-In Recursion (`O(K)` per token, strictly causal in CPU `fp64`):
    * At start of document (`t = 0`): `state_0 = [alpha_fold, ..., alpha_fold]`,
      `theta_0 = normalize(state_0) = [1/K, ..., 1/K]`.
    * Before observing `x_t`: predict dense `p_topic_t = theta_t^T @ phi`.
    * After observing `x_t`:
          rho_t = normalize(theta_t * phi[:, x_t])
          state_{t+1} = state_t + rho_t
          theta_{t+1} = normalize(state_{t+1})
      (equivalently `theta_t propto alpha_fold + sum_{j < t} rho_j`).
- Determinism (R1/R6): `predict_doc_probs` and `step_predict_batch` invoke ONE shared
  row-independent CPU `fp64` readout (`_lda_readout_rows_f64`), casting to `fp32` only at
  the end -> exact `0.0` ULP batch == stream parity.
- Includes `compute_first_use_anatomy` for Kill KD3 (`MV >= 0.006` AND first-use-type
  bucket gain `>= 2.0x` overall mean gain on strict331).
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

from .cache_kn6 import _dispatch_nogil_chunks

LDA_N_DET_PARTITIONS: int = 8  # Fixed doc-partition count -> bit-exact across thread counts


@dataclass
class OnlineLDAConfig:
    n_topics: int = 256
    em_iters: int = 30
    e_inner_iters: int = 6
    e_tol: float = 1e-3
    alpha: float = 0.1
    eta: float = 0.05
    alpha_fold_grid: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0)
    dev_eval_max_tokens: int = 200_000
    n_partitions: int = LDA_N_DET_PARTITIONS
    seed: int = 20261201

    @classmethod
    def smoke(cls) -> "OnlineLDAConfig":
        return cls(
            n_topics=16,
            em_iters=10,
            e_inner_iters=5,
            e_tol=1e-3,
            alpha=0.1,
            eta=0.05,
            alpha_fold_grid=(0.03, 0.1, 0.3),
            dev_eval_max_tokens=16_384,
            n_partitions=4,
            seed=20261201,
        )

    @classmethod
    def full(cls) -> "OnlineLDAConfig":
        return cls(
            n_topics=256,
            em_iters=30,
            e_inner_iters=6,
            e_tol=1e-3,
            alpha=0.1,
            eta=0.05,
            alpha_fold_grid=(0.01, 0.03, 0.1, 0.3, 1.0),
            dev_eval_max_tokens=200_000,
            n_partitions=LDA_N_DET_PARTITIONS,
            seed=20261201,
        )


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 fp64 Digamma & Sparse Bag-of-Words CSR Builder
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _digamma_f64(x: float) -> float:
    """Exact fp64 digamma psi(x) for x > 0 (recurrence + Bernoulli asymptotic series, <1e-15 err)."""
    res = 0.0
    v = x
    while v < 8.0:
        res -= 1.0 / v
        v += 1.0
    inv = 1.0 / v
    inv2 = inv * inv
    # psi(v) ~ ln(v) - 1/(2v) - 1/(12v^2) + 1/(120v^4) - 1/(252v^6) + 1/(240v^8) - 1/(132v^10)
    res += math.log(v) - 0.5 * inv - inv2 * (
        (1.0 / 12.0)
        - inv2 * (
            (1.0 / 120.0)
            - inv2 * (
                (1.0 / 252.0)
                - inv2 * ((1.0 / 240.0) - inv2 * (1.0 / 132.0))
            )
        )
    )
    return res


def _build_bow_csr(
    docs: Sequence[np.ndarray], vocab_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack documents into deterministic CSR bag-of-words `(doc_ptr, doc_toks, doc_cnts, doc_lens)`."""
    non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in docs if len(d) > 0]
    n_docs = len(non_empty)
    if n_docs == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    tok_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    doc_ptr = np.zeros(n_docs + 1, dtype=np.int64)
    doc_lens = np.empty(n_docs, dtype=np.int32)
    pos = 0
    for i, d in enumerate(non_empty):
        if int(d.min()) < 0 or int(d.max()) >= vocab_size:
            raise ValueError(f"Token out of [0, {vocab_size}) in doc {i}")
        uniq, cnts = np.unique(d, return_counts=True)
        tok_chunks.append(uniq.astype(np.int32, copy=False))
        cnt_chunks.append(cnts.astype(np.float64, copy=False))
        pos += len(uniq)
        doc_ptr[i + 1] = pos
        doc_lens[i] = len(d)

    return (
        doc_ptr,
        np.ascontiguousarray(np.concatenate(tok_chunks), dtype=np.int32),
        np.ascontiguousarray(np.concatenate(cnt_chunks), dtype=np.float64),
        doc_lens,
    )


# ---------------------------------------------------------------------------
# 2. Full-Batch Deterministic Variational EM Kernels (fp64, Zero Atomic Races)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _compute_exp_elog_beta_f64(
    lam_vk: np.ndarray,  # (V, K) fp64
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute `exp_elog_beta (V, K)`, `elog_beta (V, K)`, and topic Dirichlet ELBO term."""
    V, K = lam_vk.shape
    exp_elb = np.empty((V, K), dtype=np.float64)
    elb = np.empty((V, K), dtype=np.float64)
    for k in range(K):
        s = 0.0
        for v in range(V):
            s += lam_vk[v, k]
        psi_s = _digamma_f64(s)
        for v in range(V):
            e_val = _digamma_f64(lam_vk[v, k]) - psi_s
            elb[v, k] = e_val
            exp_elb[v, k] = math.exp(e_val)
    return exp_elb, elb, 0.0


@numba.njit(cache=True)
def _topic_dirichlet_kl_f64(
    lam_vk: np.ndarray,  # (V, K) fp64
    elb_vk: np.ndarray,  # (V, K) fp64
    eta: float,
) -> float:
    """Exact sum_k E_q[log p(beta_k | eta) - log q(beta_k | lambda_k)] in fp64."""
    V, K = lam_vk.shape
    prior_const = math.lgamma(float(V) * eta) - float(V) * math.lgamma(eta)
    total = 0.0
    for k in range(K):
        s = 0.0
        lg_sum = 0.0
        dot_sum = 0.0
        for v in range(V):
            lv = lam_vk[v, k]
            s += lv
            lg_sum += math.lgamma(lv)
            dot_sum += (eta - lv) * elb_vk[v, k]
        total += prior_const - math.lgamma(s) + lg_sum + dot_sum
    return total


@numba.njit(nogil=True, cache=True)
def _lda_estep_partition_f64(
    d_start: np.int32,
    d_end: np.int32,
    doc_ptr: np.ndarray,
    doc_toks: np.ndarray,
    doc_cnts: np.ndarray,
    doc_lens: np.ndarray,
    exp_elog_beta_vk: np.ndarray,  # (V, K) fp64
    alpha: float,
    e_inner_iters: np.int32,
    e_tol: float,
    sstats_vk: np.ndarray,         # (V, K) fp64 — partition-private, zeroed by caller
) -> float:
    """Exact mean-field variational E-step over docs `[d_start, d_end)` in fp64.

    Returns exact doc-level ELBO contribution for `[d_start, d_end)` and accumulates
    expected word-topic sufficient statistics into partition-private `sstats_vk`.
    """
    K = exp_elog_beta_vk.shape[1]
    inv_k = 1.0 / float(K)
    doc_prior_const = math.lgamma(float(K) * alpha) - float(K) * math.lgamma(alpha)

    gamma = np.empty(K, dtype=np.float64)
    elog_th = np.empty(K, dtype=np.float64)
    exp_th = np.empty(K, dtype=np.float64)
    acc_g = np.empty(K, dtype=np.float64)
    q_buf = np.empty(K, dtype=np.float64)

    part_elbo = 0.0
    for d in range(d_start, d_end):
        p0 = doc_ptr[d]
        p1 = doc_ptr[d + 1]
        if p1 <= p0:
            continue
        init_g = alpha + float(doc_lens[d]) * inv_k
        for k in range(K):
            gamma[k] = init_g

        # Coordinate ascent on gamma_d (fixed max inner iterations + deterministic tol stop)
        for _it in range(e_inner_iters):
            g_sum = 0.0
            for k in range(K):
                g_sum += gamma[k]
            psi_gs = _digamma_f64(g_sum)
            for k in range(K):
                ev = _digamma_f64(gamma[k]) - psi_gs
                elog_th[k] = ev
                exp_th[k] = math.exp(ev)
                acc_g[k] = 0.0

            for idx in range(p0, p1):
                w = doc_toks[idx]
                c = doc_cnts[idx]
                z = 0.0
                for k in range(K):
                    qk = exp_th[k] * exp_elog_beta_vk[w, k]
                    q_buf[k] = qk
                    z += qk
                if z > 1e-300:
                    inv_z = c / z
                    for k in range(K):
                        acc_g[k] += q_buf[k] * inv_z
                else:
                    unif_c = c * inv_k
                    for k in range(K):
                        acc_g[k] += unif_c

            max_chg = 0.0
            for k in range(K):
                ng = alpha + acc_g[k]
                chg = abs(ng - gamma[k])
                if chg > max_chg:
                    max_chg = chg
                gamma[k] = ng
            if max_chg < e_tol:
                break

        # Final E-step sufficient statistics + exact doc ELBO with converged gamma_d
        g_sum = 0.0
        lg_sum = 0.0
        for k in range(K):
            gk = gamma[k]
            g_sum += gk
            lg_sum += math.lgamma(gk)
        psi_gs = _digamma_f64(g_sum)
        dot_dir = 0.0
        for k in range(K):
            ev = _digamma_f64(gamma[k]) - psi_gs
            elog_th[k] = ev
            exp_th[k] = math.exp(ev)
            dot_dir += (alpha - gamma[k]) * ev

        ll_doc = 0.0
        for idx in range(p0, p1):
            w = doc_toks[idx]
            c = doc_cnts[idx]
            z = 0.0
            for k in range(K):
                qk = exp_th[k] * exp_elog_beta_vk[w, k]
                q_buf[k] = qk
                z += qk
            if z > 1e-300:
                ll_doc += c * math.log(z)
                inv_z = c / z
                for k in range(K):
                    sstats_vk[w, k] += q_buf[k] * inv_z
            else:
                ll_doc += c * (-690.7755278982137)
                unif_c = c * inv_k
                for k in range(K):
                    sstats_vk[w, k] += unif_c

        part_elbo += doc_prior_const - math.lgamma(g_sum) + lg_sum + dot_dir + ll_doc

    return part_elbo


# ---------------------------------------------------------------------------
# 3. Online Causal Fold-In Recursion & 0.0-ULP Row-Independent Readout (CPU fp64)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _lda_foldin_doc_thetas_f64(
    doc_tokens: np.ndarray,
    phi_vk: np.ndarray,      # (V, K) fp64 — phi[k, w] transposed for O(K) cache-local gather
    alpha_fold: float,
    out_thetas: np.ndarray,  # (T, K) fp64
) -> None:
    """Exact strictly causal O(K)/tok fold-in: theta_t propto alpha + sum_{j<t} rho_j."""
    T = len(doc_tokens)
    K = phi_vk.shape[1]
    inv_k = 1.0 / float(K)
    state = np.full(K, alpha_fold, dtype=np.float64)
    state_sum = float(K) * alpha_fold
    u_buf = np.empty(K, dtype=np.float64)

    for t in range(T):
        # 1. Emit theta_t BEFORE observing doc_tokens[t]
        inv_s = 1.0 / state_sum
        for k in range(K):
            out_thetas[t, k] = state[k] * inv_s

        # 2. Observe x_t and advance state_{t+1} = state_t + rho_t
        xt = doc_tokens[t]
        z = 0.0
        for k in range(K):
            uk = out_thetas[t, k] * phi_vk[xt, k]
            u_buf[k] = uk
            z += uk
        if z > 1e-300:
            inv_z = 1.0 / z
            for k in range(K):
                state[k] += u_buf[k] * inv_z
        else:
            for k in range(K):
                state[k] += inv_k
        state_sum += 1.0


@numba.njit(cache=True)
def _lda_foldin_step_thetas_f64(
    active_idx: np.ndarray,
    states_2d: np.ndarray,   # (B_total, K) fp64
    state_sums: np.ndarray,  # (B_total,) fp64
    out_thetas: np.ndarray,  # (len(active_idx), K) fp64
) -> None:
    K = states_2d.shape[1]
    for j in range(len(active_idx)):
        slot = active_idx[j]
        inv_s = 1.0 / state_sums[slot]
        for k in range(K):
            out_thetas[j, k] = states_2d[slot, k] * inv_s


@numba.njit(cache=True)
def _lda_foldin_observe_batch_f64(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    phi_vk: np.ndarray,      # (V, K) fp64
    states_2d: np.ndarray,   # (B_total, K) fp64
    state_sums: np.ndarray,  # (B_total,) fp64
) -> None:
    """Bit-identical streaming counterpart of `_lda_foldin_doc_thetas_f64`."""
    K = phi_vk.shape[1]
    inv_k = 1.0 / float(K)
    u_buf = np.empty(K, dtype=np.float64)
    for j in range(len(active_idx)):
        slot = active_idx[j]
        xt = tokens[j]
        inv_s = 1.0 / state_sums[slot]
        z = 0.0
        for k in range(K):
            th_k = states_2d[slot, k] * inv_s
            uk = th_k * phi_vk[xt, k]
            u_buf[k] = uk
            z += uk
        if z > 1e-300:
            inv_z = 1.0 / z
            for k in range(K):
                states_2d[slot, k] += u_buf[k] * inv_z
        else:
            for k in range(K):
                states_2d[slot, k] += inv_k
        state_sums[slot] += 1.0


@numba.njit(nogil=True, cache=True)
def _lda_readout_rows_range_f64(
    thetas: np.ndarray,      # (N, K) fp64
    start_r: np.int32,
    end_r: np.int32,
    phi_kv: np.ndarray,      # (K, V) fp64
    out_probs_f32: np.ndarray,  # (N, V) fp32
) -> None:
    """Single shared row-independent CPU fp64 readout `p = theta @ phi -> fp32` (exact 0.0 ULP).

    Processes 4 rows simultaneously to cut L3/RAM bandwidth on `phi_kv` by 4x while
    executing the EXACT same scalar IEEE-754 `k = 0..K-1` accumulation order per row as
    the 1-row path (`fastmath=False` -> bit-identical for any batch size / row index!).
    """
    K, V = phi_kv.shape
    buf0 = np.empty(V, dtype=np.float64)
    buf1 = np.empty(V, dtype=np.float64)
    buf2 = np.empty(V, dtype=np.float64)
    buf3 = np.empty(V, dtype=np.float64)

    r = start_r
    while r + 4 <= end_r:
        for v in range(V):
            buf0[v] = 0.0
            buf1[v] = 0.0
            buf2[v] = 0.0
            buf3[v] = 0.0
        for k in range(K):
            t0 = thetas[r, k]
            t1 = thetas[r + 1, k]
            t2 = thetas[r + 2, k]
            t3 = thetas[r + 3, k]
            for v in range(V):
                pkv = phi_kv[k, v]
                buf0[v] += t0 * pkv
                buf1[v] += t1 * pkv
                buf2[v] += t2 * pkv
                buf3[v] += t3 * pkv
        for v in range(V):
            out_probs_f32[r, v] = np.float32(buf0[v])
            out_probs_f32[r + 1, v] = np.float32(buf1[v])
            out_probs_f32[r + 2, v] = np.float32(buf2[v])
            out_probs_f32[r + 3, v] = np.float32(buf3[v])
        r += np.int32(4)

    while r < end_r:
        for v in range(V):
            buf0[v] = 0.0
        for k in range(K):
            t0 = thetas[r, k]
            for v in range(V):
                buf0[v] += t0 * phi_kv[k, v]
        for v in range(V):
            out_probs_f32[r, v] = np.float32(buf0[v])
        r += np.int32(1)


@numba.njit(cache=True)
def _lda_eval_alpha_fold_doc_nll_f64(
    doc_tokens: np.ndarray,
    phi_vk: np.ndarray,
    alpha_fold: float,
) -> float:
    """Fast O(T*K) exact causal NLL on a doc for selecting `alpha_fold` (no O(V) readout!)."""
    T = len(doc_tokens)
    K = phi_vk.shape[1]
    inv_k = 1.0 / float(K)
    state = np.full(K, alpha_fold, dtype=np.float64)
    state_sum = float(K) * alpha_fold
    u_buf = np.empty(K, dtype=np.float64)
    nll = 0.0
    for t in range(T):
        xt = doc_tokens[t]
        inv_s = 1.0 / state_sum
        p_xt = 0.0
        for k in range(K):
            uk = (state[k] * inv_s) * phi_vk[xt, k]
            u_buf[k] = uk
            p_xt += uk
        nll -= math.log(p_xt if p_xt > 1e-30 else 1e-30)
        if p_xt > 1e-300:
            inv_z = 1.0 / p_xt
            for k in range(K):
                state[k] += u_buf[k] * inv_z
        else:
            for k in range(K):
                state[k] += inv_k
        state_sum += 1.0
    return nll


# ---------------------------------------------------------------------------
# 4. OnlineCausalLDAPredictor (`d3_online_lda`, Tier 1, 0.0 ULP)
# ---------------------------------------------------------------------------

class OnlineCausalLDAPredictor:
    """Online Causal Topic Factor Model (`tier = "tier1"`, `exact_batch_stream_cdf = True`)."""

    name: str = "d3_online_lda"
    tier: str = "tier1"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        cfg: Optional[OnlineLDAConfig] = None,
        *,
        name: str = "d3_online_lda",
    ) -> None:
        self.cfg = cfg if cfg is not None else OnlineLDAConfig.full()
        self.name = name
        self.vocab_size: int = 0
        self.n_topics: int = int(self.cfg.n_topics)
        self.alpha_fold: float = float(self.cfg.alpha)
        self.phi_kv: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.phi_vk: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.elbo_history: list[float] = []
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

        # Streaming state
        self._states: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._state_sums: np.ndarray = np.empty(0, dtype=np.float64)

    def _init_lambda_vk(
        self,
        doc_ptr: np.ndarray,
        doc_toks: np.ndarray,
        doc_cnts: np.ndarray,
        doc_lens: np.ndarray,
        vocab_size: int,
    ) -> np.ndarray:
        """Deterministic seeded anchor-document initialization for `lambda (V, K) fp64`."""
        V = int(vocab_size)
        K = int(self.cfg.n_topics)
        rng = np.random.default_rng(int(self.cfg.seed))
        lam_vk = np.full((V, K), float(self.cfg.eta), dtype=np.float64)
        n_docs = len(doc_lens)
        if n_docs > 0:
            # Prefer documents at or above median length as clean topic anchors
            med_len = float(np.median(doc_lens))
            cand = np.nonzero(doc_lens >= med_len)[0]
            if len(cand) < K:
                cand = np.arange(n_docs, dtype=np.int64)
            replace = len(cand) < K
            chosen = rng.choice(cand, size=K, replace=replace)
            for k in range(K):
                di = int(chosen[k])
                p0, p1 = int(doc_ptr[di]), int(doc_ptr[di + 1])
                if p1 > p0:
                    lam_vk[doc_toks[p0:p1], k] += doc_cnts[p0:p1]
        # Small deterministic symmetry-breaking positive gamma jitter
        lam_vk += rng.gamma(shape=100.0, scale=0.0005, size=(V, K))
        return np.ascontiguousarray(lam_vk, dtype=np.float64)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        t_start = time.perf_counter()
        V = int(vocab_size)
        K = int(self.cfg.n_topics)
        if V <= 0 or K <= 0:
            raise ValueError(f"Require V > 0 and K > 0, got V={V}, K={K}")
        self.vocab_size = V
        self.n_topics = K

        doc_ptr, doc_toks, doc_cnts, doc_lens = _build_bow_csr(train_docs, V)
        n_docs = len(doc_lens)
        total_toks = int(doc_lens.sum()) if n_docs > 0 else 0

        lam_vk = self._init_lambda_vk(doc_ptr, doc_toks, doc_cnts, doc_lens, V)
        elbo_hist: list[float] = []

        if n_docs > 0:
            n_parts = max(1, min(int(self.cfg.n_partitions), n_docs))
            part_bounds = [int((p * n_docs) // n_parts) for p in range(n_parts + 1)]
            part_sstats = [np.zeros((V, K), dtype=np.float64) for _ in range(n_parts)]
            part_elbos = np.zeros(n_parts, dtype=np.float64)

            alpha = float(self.cfg.alpha)
            eta = float(self.cfg.eta)
            e_inner = np.int32(self.cfg.e_inner_iters)
            e_tol = float(self.cfg.e_tol)

            for _em in range(int(self.cfg.em_iters)):
                exp_elb_vk, elb_vk, _ = _compute_exp_elog_beta_f64(lam_vk)
                topic_kl = _topic_dirichlet_kl_f64(lam_vk, elb_vk, eta)
                for p in range(n_parts):
                    part_sstats[p].fill(0.0)
                    part_elbos[p] = 0.0

                def _run_part(ps: int, pe: int) -> None:
                    for pi in range(ps, pe):
                        part_elbos[pi] = _lda_estep_partition_f64(
                            np.int32(part_bounds[pi]),
                            np.int32(part_bounds[pi + 1]),
                            doc_ptr, doc_toks, doc_cnts, doc_lens,
                            exp_elb_vk, alpha, e_inner, e_tol, part_sstats[pi],
                        )

                _dispatch_nogil_chunks(n_parts, _run_part, min_per_worker=1)

                # Exact full-batch ELBO BEFORE M-step update (monotone non-decreasing!)
                elbo_total = float(part_elbos.sum()) + float(topic_kl)
                elbo_hist.append(elbo_total / float(max(total_toks, 1)))

                # Fixed-order deterministic M-step reduction across partitions 0..n_parts-1
                lam_vk.fill(eta)
                for p in range(n_parts):
                    lam_vk += part_sstats[p]

            del part_sstats
            gc.collect()

        # Freeze normalized row-stochastic topic-word matrix phi (K, V) fp64
        col_sums = lam_vk.sum(axis=0, keepdims=True)
        col_sums = np.maximum(col_sums, 1e-30)
        phi_vk = np.ascontiguousarray(lam_vk / col_sums, dtype=np.float64)
        phi_kv = np.ascontiguousarray(phi_vk.T, dtype=np.float64)
        # Re-verify strict positivity and exact row-sum == 1.0 in fp64
        phi_kv = np.maximum(phi_kv, 1e-30)
        phi_kv /= phi_kv.sum(axis=1, keepdims=True)
        self.phi_kv = np.ascontiguousarray(phi_kv, dtype=np.float64)
        self.phi_vk = np.ascontiguousarray(phi_kv.T, dtype=np.float64)
        self.elbo_history = elbo_hist

        # Select 1 scalar `alpha_fold` on `dev_docs` from fixed pre-registered grid (R7)
        best_af = float(self.cfg.alpha)
        af_grid_logs: list[dict[str, float]] = []
        non_empty_dev = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if non_empty_dev and len(self.cfg.alpha_fold_grid) > 0:
            total_dev = sum(len(d) for d in non_empty_dev)
            if total_dev > int(self.cfg.dev_eval_max_tokens) and len(non_empty_dev) > 1:
                avg_len = max(1.0, float(total_dev) / float(len(non_empty_dev)))
                want_docs = max(1, int(round(float(self.cfg.dev_eval_max_tokens) / avg_len)))
                step = max(1, len(non_empty_dev) // want_docs)
                chosen_dev = non_empty_dev[::step][:want_docs]
            else:
                chosen_dev = non_empty_dev
            dev_tok_cnt = sum(len(d) for d in chosen_dev)
            best_nll = float("inf")
            for af in self.cfg.alpha_fold_grid:
                af_f = float(af)
                tot_nll = 0.0
                for d_arr in chosen_dev:
                    tot_nll += float(_lda_eval_alpha_fold_doc_nll_f64(d_arr, self.phi_vk, af_f))
                mean_nll = tot_nll / float(max(dev_tok_cnt, 1))
                af_grid_logs.append({"alpha_fold": af_f, "dev_nll": mean_nll})
                if mean_nll < best_nll:
                    best_nll = mean_nll
                    best_af = af_f
        self.alpha_fold = best_af
        self._fitted = True

        # Topic diversity diagnostic: mean pairwise JSD / entropy
        ent_k = -np.sum(self.phi_kv * np.log(np.maximum(self.phi_kv, 1e-30)), axis=1)
        self.fit_diagnostics = {
            "vocab_size": V,
            "n_topics": K,
            "em_iters": int(self.cfg.em_iters),
            "alpha": float(self.cfg.alpha),
            "eta": float(self.cfg.eta),
            "selected_alpha_fold": float(self.alpha_fold),
            "alpha_fold_grid": af_grid_logs,
            "n_fit_docs": int(n_docs),
            "n_fit_tokens": int(total_toks),
            "elbo_first": float(elbo_hist[0]) if elbo_hist else float("nan"),
            "elbo_last": float(elbo_hist[-1]) if elbo_hist else float("nan"),
            "elbo_monotone_drops": int(
                sum(1 for a, b in zip(elbo_hist[:-1], elbo_hist[1:]) if b < a - 1e-9)
            ),
            "mean_topic_entropy": float(ent_k.mean()),
            "min_topic_entropy": float(ent_k.min()),
            "max_topic_entropy": float(ent_k.max()),
            "phi_sha256": self.phi_sha256(),
            "fit_secs": round(time.perf_counter() - t_start, 2),
        }

    def phi_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.phi_kv, dtype="<f8").tobytes())
        h.update(np.array([self.alpha_fold], dtype="<f8").tobytes())
        return h.hexdigest()

    def save_artifact(self, path: str | Path) -> str:
        """Atomically save frozen `(phi_kv, alpha_fold)` artifact (Rule R2) and return file SHA-256."""
        self._check_fitted()
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        meta = {
            "vocab_size": int(self.vocab_size),
            "n_topics": int(self.n_topics),
            "alpha_fold": float(self.alpha_fold),
            "phi_sha256": self.phi_sha256(),
            "fit_diagnostics": self.fit_diagnostics,
        }
        with open(tmp_p, "wb") as fh:
            np.savez(
                fh,
                phi_kv=np.ascontiguousarray(self.phi_kv, dtype="<f8"),
                alpha_fold=np.array([self.alpha_fold], dtype="<f8"),
                meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            )
        os.replace(tmp_p, out_p)
        return hashlib.sha256(out_p.read_bytes()).hexdigest()

    def load_artifact(self, path: str | Path, *, expected_sha256: Optional[str] = None) -> str:
        """Load frozen `(phi_kv, alpha_fold)` artifact (Rule R2), optionally verifying file SHA-256."""
        in_p = Path(path)
        if not in_p.is_file():
            raise FileNotFoundError(f"LDA artifact not found: {in_p}")
        digest = hashlib.sha256(in_p.read_bytes()).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"LDA artifact SHA-256 mismatch: got {digest}, expected {expected_sha256}")
        with np.load(in_p, allow_pickle=False) as zf:
            phi_kv = np.ascontiguousarray(zf["phi_kv"], dtype=np.float64)
            af = float(zf["alpha_fold"][0])
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
        self.phi_kv = phi_kv
        self.phi_vk = np.ascontiguousarray(phi_kv.T, dtype=np.float64)
        self.n_topics = int(phi_kv.shape[0])
        self.vocab_size = int(phi_kv.shape[1])
        self.alpha_fold = af
        self.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
        self._fitted = True
        return digest

    def _check_fitted(self) -> None:
        if not self._fitted or self.phi_kv.size == 0:
            raise RuntimeError("OnlineCausalLDAPredictor must be fitted or loaded before predicting")

    def diagnostics(self) -> dict[str, Any]:
        return dict(self.fit_diagnostics)

    def predict_doc_thetas_f64(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Return strictly causal `(T, K) fp64` online fold-in topic posteriors `theta_t`."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        thetas = np.empty((T, self.n_topics), dtype=np.float64)
        if T > 0:
            _lda_foldin_doc_thetas_f64(toks, self.phi_vk, float(self.alpha_fold), thetas)
        return thetas

    def _readout_from_thetas_f64(self, thetas: np.ndarray) -> np.ndarray:
        """Single shared row-independent CPU `fp64` readout -> `(N, V) fp32` (`0.0` ULP)."""
        n = len(thetas)
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        if n > 0:
            _dispatch_nogil_chunks(
                n,
                lambda s, e: _lda_readout_rows_range_f64(
                    thetas, np.int32(s), np.int32(e), self.phi_kv, out
                ),
                min_per_worker=16,
            )
        return out

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        thetas = self.predict_doc_thetas_f64(toks)
        return self._readout_from_thetas_f64(thetas)

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        B = int(batch_size)
        self._states = np.full((B, self.n_topics), float(self.alpha_fold), dtype=np.float64)
        self._state_sums = np.full(B, float(self.n_topics) * float(self.alpha_fold), dtype=np.float64)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        b = len(idx)
        if b == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        thetas = np.empty((b, self.n_topics), dtype=np.float64)
        _lda_foldin_step_thetas_f64(idx, self._states, self._state_sums, thetas)
        return self._readout_from_thetas_f64(thetas)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) > 0:
            _lda_foldin_observe_batch_f64(idx, toks, self.phi_vk, self._states, self._state_sums)


# ---------------------------------------------------------------------------
# 5. First-Use-Type Bucket Anatomy Helper (Kill KD3 Verification)
# ---------------------------------------------------------------------------

def compute_first_use_anatomy(
    base_f32: np.ndarray | str | Path,
    cand_f32: np.ndarray | str | Path,
    gate_docs: Sequence[np.ndarray],
    gate_raw: Sequence[bytes],
    token_byte_lens: np.ndarray,
    *,
    doc_mask: Optional[np.ndarray] = None,
    top_freq_mask: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Paired byte-weighted gain anatomy across first-use-type vs repeat-use-type buckets.

    Gain = `base_nats - cand_nats` (> 0 means `cand` improves over `base`).
    Directly evaluates Kill KD3's requirement:
      `first_use_type gain >= 2.0 * overall mean gain` on `strict331`.
    """
    a = np.fromfile(base_f32, dtype="<f4") if isinstance(base_f32, (str, Path)) else np.asarray(base_f32, dtype=np.float32)
    b = np.fromfile(cand_f32, dtype="<f4") if isinstance(cand_f32, (str, Path)) else np.asarray(cand_f32, dtype=np.float32)
    if len(a) != len(b):
        raise ValueError(f"Loss dump length mismatch: {len(a)} vs {len(b)}")
    n_docs = len(gate_docs)
    if len(gate_raw) != n_docs:
        raise ValueError(f"gate_docs ({n_docs}) != gate_raw ({len(gate_raw)})")
    lens = np.asarray(token_byte_lens, dtype=np.int32)

    if doc_mask is not None:
        mask = np.asarray(doc_mask, dtype=bool)
        if mask.shape != (n_docs,):
            raise ValueError(f"doc_mask shape {mask.shape} != ({n_docs},)")
    else:
        mask = np.ones(n_docs, dtype=bool)

    sel_docs: list[int] = []
    # Per-selected-doc accumulators for paired doc-block bootstrap
    d_all_diff: list[float] = []
    d_all_bytes: list[int] = []
    d_fu_diff: list[float] = []
    d_fu_bytes: list[int] = []
    d_rep_diff: list[float] = []
    d_rep_bytes: list[int] = []
    d_fur_diff: list[float] = []
    d_fur_bytes: list[int] = []

    byte_pos = 0
    for di in range(n_docs):
        doc = np.asarray(gate_docs[di], dtype=np.int32)
        nb_doc = len(gate_raw[di])
        t_lens = lens[doc] if len(doc) > 0 else np.empty(0, dtype=np.int32)
        if int(t_lens.sum()) != nb_doc:
            raise ValueError(
                f"Doc {di}: sum(token_byte_lens)={int(t_lens.sum())} != len(gate_raw)={nb_doc}"
            )
        if mask[di] and nb_doc > 0:
            sel_docs.append(di)
            diff_doc = a[byte_pos : byte_pos + nb_doc].astype(np.float64) - b[byte_pos : byte_pos + nb_doc].astype(np.float64)
            seen: set[int] = set()
            all_d = 0.0
            fu_d = 0.0
            fu_b = 0
            rep_d = 0.0
            rep_b = 0
            fur_d = 0.0
            fur_b = 0
            off = 0
            for t in range(len(doc)):
                w = int(doc[t])
                nb = int(t_lens[t])
                seg_diff = float(diff_doc[off : off + nb].sum())
                off += nb
                all_d += seg_diff
                if w not in seen:
                    seen.add(w)
                    fu_d += seg_diff
                    fu_b += nb
                    if top_freq_mask is not None and not bool(top_freq_mask[w]):
                        fur_d += seg_diff
                        fur_b += nb
                else:
                    rep_d += seg_diff
                    rep_b += nb
            d_all_diff.append(all_d)
            d_all_bytes.append(nb_doc)
            d_fu_diff.append(fu_d)
            d_fu_bytes.append(fu_b)
            d_rep_diff.append(rep_d)
            d_rep_bytes.append(rep_b)
            d_fur_diff.append(fur_d)
            d_fur_bytes.append(fur_b)
        byte_pos += nb_doc

    if byte_pos != len(a):
        raise ValueError(f"Total gate_raw bytes ({byte_pos}) != f32 dump length ({len(a)})")

    n_sel = len(sel_docs)
    if n_sel == 0:
        return {
            "n_docs": 0,
            "all": {"mean_gain": float("nan"), "se": float("nan"), "z": float("nan"), "n_bytes": 0},
            "first_use_type": {"mean_gain": float("nan"), "se": float("nan"), "z": float("nan"), "n_bytes": 0},
            "repeat_use_type": {"mean_gain": float("nan"), "se": float("nan"), "z": float("nan"), "n_bytes": 0},
            "first_use_to_mean_ratio": float("nan"),
        }

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n_sel, size=(int(n_boot), n_sel)) if n_sel >= 2 else None

    def _summarize(diffs: list[float], bts: list[int]) -> dict[str, Any]:
        da = np.asarray(diffs, dtype=np.float64)
        ba = np.asarray(bts, dtype=np.float64)
        tot_b = int(ba.sum())
        if tot_b <= 0:
            return {"mean_gain": float("nan"), "se": float("nan"), "z": float("nan"), "n_bytes": 0}
        mean_g = float(da.sum() / float(tot_b))
        if boot_idx is not None:
            b_den = ba[boot_idx].sum(axis=1)
            valid = b_den > 0.0
            if np.any(valid):
                b_vals = da[boot_idx][valid].sum(axis=1) / b_den[valid]
                se = float(b_vals.std(ddof=0))
            else:
                se = 0.0
        else:
            se = 0.0
        z = mean_g / se if se > 0.0 else (float("inf") if mean_g != 0.0 else 0.0)
        return {"mean_gain": mean_g, "se": se, "z": z, "n_bytes": tot_b}

    all_s = _summarize(d_all_diff, d_all_bytes)
    fu_s = _summarize(d_fu_diff, d_fu_bytes)
    rep_s = _summarize(d_rep_diff, d_rep_bytes)
    res: dict[str, Any] = {
        "n_docs": int(n_sel),
        "all": all_s,
        "first_use_type": fu_s,
        "repeat_use_type": rep_s,
        "first_use_byte_frac": float(fu_s["n_bytes"]) / float(max(all_s["n_bytes"], 1)),
        "first_use_to_mean_ratio": (
            float(fu_s["mean_gain"]) / float(all_s["mean_gain"])
            if (math.isfinite(all_s["mean_gain"]) and abs(all_s["mean_gain"]) > 1e-12)
            else float("nan")
        ),
    }
    if top_freq_mask is not None:
        res["first_use_rare"] = _summarize(d_fur_diff, d_fur_bytes)
    return res


__all__ = [
    "OnlineLDAConfig",
    "OnlineCausalLDAPredictor",
    "compute_first_use_anatomy",
]
