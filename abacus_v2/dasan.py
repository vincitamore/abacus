"""Deep Analytic Spectral-Attention Network (DA-SAN) for Abacus v2.

Implements the exact Step 1 architecture and interface contract:
  - Layer 0 (Tier 0): Multi-order directional SPPMI-SVD (lags 1..4 fwd/bwd, 5..16 mid,
    document co-occurrence) -> d_0 BPE embeddings with unit-RMS scaling + deterministic
    recursive balanced spectral binary tree over V BPE tokens.
  - Layers l = 1..L (strictly causal, zero backprop, zero SGD):
      1. Multi-scale causal bank: exact lags 0..3 (z_i..z_{i-3}) + 5 causal EMAs
         (gamma in {0.5, 0.75, 0.9, 0.96, 0.99}).
      2. Single-shot surprise-weighted closed-form CCA bilinear attention heads
         (toggleable `attention_on` for ablation):
           - Copy/induction head: STRICTLY s in [max(0, i-L_ctx), i-1] (s <= t-2,
             so s+1 <= t-1 — zero target leakage); emits v_copy and sparse p_copy.
           - Semantic-value head: STRICTLY s in [max(0, i-L_ctx), i-1]; top-2 pairs
             maximizing cosine <E[w_{i+1}], E[w_{s+1}]> > 0.15 -> retrieves z_{s+1}.
           - PMI/dependency head: s in [max(0, i-L_ctx), i] (s <= t-1); top-2 pairs
             maximizing PMI_+(w_s, w_{i+1}) -> retrieves z_s.
         Temperatures tau_m > 0 fitted by 1D golden-section search on `dev_docs` ONLY.
      3. Wide structured orthogonal gated-bilinear expansion:
         Phi_i = SiLU(R1 u_i) * (R2 u_i) in R^D.
      4. Closed-form predictive bottleneck (Reduced-Rank Ridge Regression):
         Multi-horizon target Y_i = [E[w_{i+1}], 0.5*E[w_{i+2}], 0.25*E[w_{i+3}],
         centered top-K one-hot, top-depth Brown-tree indicators]; streamed float64
         normal equations + single Cholesky + RRR eigendecomposition ->
         z^(l)_i = RMSNorm(z^(l-1)_i + P^(l) Phi_i).
  - Tractable Binary Tree Readout over bottlenecked x_i = [z^(L)_i, 1.0]:
      - Arm 1A (Strictly Tier 0): Bottom-up subtree closed-form Ridge with shrinkage
        toward global covariance + pooled 1D PAVA calibration on `dev_docs` stratified
        by (depth_bin(5) x base_rate_bin(8) = 40 pools) with Laplace pseudo-count 4.0
        at base_u and clamp [1e-5, 1-1e-5].
      - Arm 1B (Tier 1 — derivative-based single-layer strictly convex readout, zero
        backprop / zero hidden layers): Exact damped Newton-IRLS on the identical
        frozen z^(L) features and binary tree.
      - Both arms support standalone (tree + copy, NO kn5) and blended (tree + copy +
        kn5) log-linear + sparse-copy combination tuned strictly on `dev_docs`.

Determinism mandate:
  - TF32 disabled, `torch.use_deterministic_algorithms(True)`, strict fp32 inference.
  - Fixed-chunk matrix multiplication (`det_mm`) ensures bit-identical results between
    batched `predict_doc_probs` and step-by-step `step_predict_batch` (0-ULP CDF drift).
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numba
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Determinism & Fixed-Schedule Numerics
# ---------------------------------------------------------------------------

def configure_determinism(seed: int = 20261123) -> None:
    """Enforce strict IEEE-754 fp32 determinism (TF32 off, deterministic algorithms on)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def det_mm(x: torch.Tensor, w_t: torch.Tensor, chunk_rows: int = 32) -> torch.Tensor:
    """Deterministic fixed-row-count matmul (N, K) @ (K, M) -> (N, M).

    By padding/chunking every matmul to an exact fixed M = chunk_rows, BLAS/cuBLAS
    always dispatches the identical GEMM kernel and K-reduction schedule regardless of
    whether N=1 (single-doc streaming), N=440 (multi-doc decode), or N=2000 (doc pass).
    """
    n = x.shape[0]
    m = w_t.shape[1]
    if n == 0:
        return torch.empty((0, m), dtype=x.dtype, device=x.device)
    if n == chunk_rows:
        return torch.mm(x, w_t)
    if n < chunk_rows:
        buf = torch.zeros((chunk_rows, x.shape[1]), dtype=x.dtype, device=x.device)
        buf[:n] = x
        return torch.mm(buf, w_t)[:n]
    out = torch.empty((n, m), dtype=x.dtype, device=x.device)
    full = (n // chunk_rows) * chunk_rows
    for s in range(0, full, chunk_rows):
        out[s : s + chunk_rows] = torch.mm(x[s : s + chunk_rows], w_t)
    if full < n:
        rem = n - full
        buf = torch.zeros((chunk_rows, x.shape[1]), dtype=x.dtype, device=x.device)
        buf[:rem] = x[full:]
        out[full:] = torch.mm(buf, w_t)[:rem]
    return out


# Test hook: when True, exercises the CUDA strict-fp32 inference codepaths on CPU.
_FORCE_FP32_INFERENCE: bool = False


def use_f64_inference(device: torch.device) -> bool:
    """Use float64 inference transcendentals on CPU (0-ULP AVX2 parity), strict fp32 on CUDA."""
    return (device.type == "cpu") and (not _FORCE_FP32_INFERENCE)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-token RMSNorm targeting unit coordinate RMS.

    Uses float64 on CPU (0-ULP AVX2 batch parity) and strict fp32 on CUDA (avoiding L4 1:64 FP64).
    """
    if use_f64_inference(x.device):
        x64 = x.double()
        ms = (x64 * x64).mean(dim=-1, keepdim=True)
        return (x64 * torch.rsqrt(ms + eps)).float()
    ms = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps)


def make_orthogonal_blocks(
    d_out: int, d_in: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Build deterministic seeded orthogonal-block projection matrix (d_out, d_in) fp32.

    Each row has L2 norm = 1.0 (entry RMS = 1/sqrt(d_in)), so unit-RMS input `u` maps
    to exact unit-variance pre-activations `R u`.
    """
    rng = np.random.default_rng(seed)
    blocks: list[np.ndarray] = []
    rows_left = d_out
    while rows_left > 0:
        # Generate a d_in x d_in orthogonal block via QR on Gaussian matrix
        g = rng.standard_normal((d_in, d_in), dtype=np.float64)
        q, r = np.linalg.qr(g)
        diag = np.sign(np.diag(r))
        diag[diag == 0] = 1.0
        q = q * diag[None, :]
        take = min(rows_left, d_in)
        blocks.append(q[:take].astype(np.float32))
        rows_left -= take
    mat = np.concatenate(blocks, axis=0)
    return torch.from_numpy(mat).to(device=device, dtype=torch.float32)


def _canonical_sign_np(vecs: np.ndarray) -> np.ndarray:
    """Fix column sign ambiguity deterministically (largest-magnitude entry positive)."""
    out = vecs.copy()
    for j in range(out.shape[1]):
        idx = int(np.argmax(np.abs(out[:, j])))
        if out[idx, j] < 0.0:
            out[:, j] = -out[:, j]
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DASANConfig:
    d_model: int = 256
    n_layers: int = 3
    d_expand: int = 8192
    l_ctx: int = 64
    attn_rank: int = 32
    n_lags: int = 4
    ema_gammas: tuple[float, ...] = (0.5, 0.75, 0.9, 0.96, 0.99)
    attention_on: bool = True
    top_k_onehot: int = 256
    tree_target_depth: int = 8
    cca_reg: float = 1e-3
    cca_max_tokens: int = 2_500_000
    dev_tune_max_tokens: int = 250_000
    fit_chunk_tokens: int = 16_384
    det_chunk_rows: int = 32
    pava_depth_bins: int = 5
    pava_rate_bins: int = 8
    pava_laplace: float = 4.0
    pava_eps: float = 1e-5
    pava_max_knots: int = 64
    ridge_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    tree_ridge_lambdas: tuple[float, ...] = (1.0, 10.0, 50.0)
    tree_ridge_shrink: float = 32.0
    irls_steps: int = 7
    irls_lambdas: tuple[float, ...] = (0.5, 2.0, 10.0, 50.0)
    seed: int = 20261123
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu", n_layers: int = 2, attention_on: bool = True) -> "DASANConfig":
        return cls(
            d_model=64,
            n_layers=n_layers,
            d_expand=512,
            l_ctx=32,
            attn_rank=16,
            n_lags=4,
            ema_gammas=(0.5, 0.75, 0.9, 0.96, 0.99),
            attention_on=attention_on,
            top_k_onehot=64,
            tree_target_depth=6,
            cca_max_tokens=100_000,
            dev_tune_max_tokens=50_000,
            fit_chunk_tokens=4096,
            det_chunk_rows=16,
            pava_max_knots=32,
            ridge_lambdas=(1e-2, 1e-1, 1.0),
            tree_ridge_lambdas=(1.0, 10.0),
            tree_ridge_shrink=16.0,
            irls_steps=6,
            irls_lambdas=(1.0, 10.0),
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda", n_layers: int = 3, attention_on: bool = True) -> "DASANConfig":
        return cls(
            d_model=256,
            n_layers=n_layers,
            d_expand=8192,
            l_ctx=64,
            attn_rank=32,
            n_lags=4,
            ema_gammas=(0.5, 0.75, 0.9, 0.96, 0.99),
            attention_on=attention_on,
            top_k_onehot=256,
            tree_target_depth=8,
            cca_max_tokens=2_500_000,
            dev_tune_max_tokens=250_000,
            fit_chunk_tokens=16_384,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            device=device,
        )


# ---------------------------------------------------------------------------
# Layer 0: Multi-Order Directional SPPMI-SVD + PMI Table
# ---------------------------------------------------------------------------

@dataclass
class Layer0State:
    vocab_size: int
    d_model: int
    embeddings: np.ndarray        # float32 (V, d_model), exact RMS = 1.0 per row
    unigram_counts: np.ndarray    # float64 (V,)
    p_uni: np.ndarray             # float64 (V,)
    surprise: np.ndarray          # float32 (V,) = -log(p_uni)
    top_k_tokens: np.ndarray      # int32 (K_oh,)
    top_k_p: np.ndarray           # float32 (K_oh,)
    pmi_keys: np.ndarray          # int64 sorted ((u << 20) | v)
    pmi_vals: np.ndarray          # float32 positive PMI values


def _build_sppmi_csr(mat: sp.csr_matrix, k_shift: float = 2.0) -> sp.csr_matrix:
    """Convert raw co-occurrence CSR matrix into Shifted Positive PMI CSR matrix."""
    mat = mat.tocsr().astype(np.float64)
    mat.sum_duplicates()
    mat.eliminate_zeros()
    total = float(mat.sum())
    if total <= 0.0 or mat.nnz == 0:
        return sp.csr_matrix(mat.shape, dtype=np.float32)
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    col_sum = np.asarray(mat.sum(axis=0)).ravel()
    coo = mat.tocoo()
    denom = row_sum[coo.row] * col_sum[coo.col]
    valid = denom > 0.0
    pmi = np.zeros_like(coo.data)
    pmi[valid] = np.log((coo.data[valid] * total) / denom[valid]) - math.log(max(k_shift, 1e-12))
    pos = pmi > 0.0
    out = sp.csr_matrix(
        (pmi[pos].astype(np.float32), (coo.row[pos], coo.col[pos])),
        shape=mat.shape,
        dtype=np.float32,
    )
    return out


def _accumulate_lag_cooc(
    docs: list[np.ndarray],
    vocab_size: int,
    lags: Sequence[int],
    symmetric: bool = False,
) -> sp.csr_matrix:
    """Fast chunked sparse co-occurrence accumulation over docs for given lags."""
    acc = sp.csr_matrix((vocab_size, vocab_size), dtype=np.float64)
    buf_r: list[np.ndarray] = []
    buf_c: list[np.ndarray] = []
    buf_v: list[np.ndarray] = []
    buf_len = 0
    flush_thresh = 4_000_000

    def _flush() -> None:
        nonlocal acc, buf_r, buf_c, buf_v, buf_len
        if buf_len == 0:
            return
        rows = np.concatenate(buf_r)
        cols = np.concatenate(buf_c)
        vals = np.concatenate(buf_v)
        chunk = sp.coo_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
        acc = acc + chunk
        buf_r, buf_c, buf_v, buf_len = [], [], [], 0

    for doc in docs:
        n = len(doc)
        if n < 2:
            continue
        d32 = doc.astype(np.int32, copy=False)
        for k in lags:
            if k >= n:
                break
            w = 1.0 / float(k)
            src = d32[:-k]
            dst = d32[k:]
            v = np.full(len(src), w, dtype=np.float64)
            buf_r.append(src)
            buf_c.append(dst)
            buf_v.append(v)
            buf_len += len(src)
            if symmetric:
                buf_r.append(dst)
                buf_c.append(src)
                buf_v.append(v)
                buf_len += len(src)
            if buf_len >= flush_thresh:
                _flush()
    _flush()
    return acc


def _accumulate_doc_cooc(
    docs: list[np.ndarray], vocab_size: int, max_cols: int = 4096, seg_len: int = 256
) -> sp.csr_matrix:
    """Build sparse token-by-segment co-occurrence matrix for document/topic SVD."""
    # Segment documents into ~256-token chunks hashed deterministically into <= max_cols
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    seg_id = 0
    for doc in docs:
        n = len(doc)
        if n == 0:
            continue
        for s in range(0, n, seg_len):
            seg = doc[s : s + seg_len]
            uniq = np.unique(seg).astype(np.int32)
            rows_list.append(uniq)
            cols_list.append(np.full(len(uniq), seg_id % max_cols, dtype=np.int32))
            seg_id += 1
    n_cols = min(max(seg_id, 1), max_cols)
    if not rows_list:
        return sp.csr_matrix((vocab_size, n_cols), dtype=np.float64)
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.ones(len(rows), dtype=np.float64)
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(vocab_size, n_cols)).tocsr()
    mat.sum_duplicates()
    return mat


def fit_layer0_sppmi(
    fit_docs: list[np.ndarray],
    vocab_size: int,
    d_model: int,
    top_k_onehot: int,
    seed: int = 20261123,
) -> Layer0State:
    """Layer 0 (Tier 0): Multi-order directional SPPMI-SVD embeddings + PMI table."""
    counts = np.zeros(vocab_size, dtype=np.float64)
    total_toks = 0
    for doc in fit_docs:
        if len(doc) > 0:
            bc = np.bincount(doc.astype(np.int64, copy=False), minlength=vocab_size)
            counts += bc[:vocab_size]
            total_toks += len(doc)

    p_uni = (counts + 1.0) / (float(total_toks) + float(vocab_size))
    surprise = (-np.log(p_uni)).astype(np.float32)

    # Top-K frequent tokens for multi-horizon bottleneck target Y_i
    k_oh = min(top_k_onehot, vocab_size)
    # Deterministic tie-break: (-count, token_id)
    order = np.lexsort((np.arange(vocab_size), -counts))
    top_k_tokens = order[:k_oh].astype(np.int32)
    top_k_p = p_uni[top_k_tokens].astype(np.float32)

    # Multi-order co-occurrences
    c_near = _accumulate_lag_cooc(fit_docs, vocab_size, lags=(1, 2, 3, 4), symmetric=False)
    c_mid = _accumulate_lag_cooc(fit_docs, vocab_size, lags=tuple(range(5, 17)), symmetric=True)
    c_doc = _accumulate_doc_cooc(fit_docs, vocab_size, max_cols=4096, seg_len=256)

    sp_fwd = _build_sppmi_csr(c_near, k_shift=2.0)
    sp_bwd = _build_sppmi_csr(c_near.T.tocsr(), k_shift=2.0)
    sp_mid = _build_sppmi_csr(c_mid, k_shift=2.0)
    sp_doc = _build_sppmi_csr(c_doc, k_shift=1.0)

    # Build sparse directional PMI_+ lookup table for PMI/dependency attention head
    c_pmi_dir = c_near + 0.5 * _accumulate_lag_cooc(
        fit_docs, vocab_size, lags=(5, 6, 8, 10, 12, 16), symmetric=False
    )
    sp_pmi_head = _build_sppmi_csr(c_pmi_dir, k_shift=1.5)
    # Cap nnz cleanly per row if huge
    coo_p = sp_pmi_head.tocoo()
    if coo_p.nnz > 6_000_000:
        keep_mask = coo_p.data >= np.quantile(coo_p.data, 1.0 - 6_000_000 / coo_p.nnz)
        pr = coo_p.row[keep_mask].astype(np.int64)
        pc = coo_p.col[keep_mask].astype(np.int64)
        pv = coo_p.data[keep_mask].astype(np.float32)
    else:
        pr = coo_p.row.astype(np.int64)
        pc = coo_p.col.astype(np.int64)
        pv = coo_p.data.astype(np.float32)
    pmi_keys = (pr << 20) | pc
    sort_idx = np.argsort(pmi_keys, kind="mergesort")
    pmi_keys = pmi_keys[sort_idx]
    pmi_vals = pv[sort_idx]

    # Concatenate multi-order SPPMI blocks and run deterministic randomized SVD
    M = sp.hstack([sp_fwd, sp_bwd, sp_mid * 0.7, sp_doc * 0.5], format="csr", dtype=np.float32)
    n_rows, n_cols = M.shape
    oversample = 16
    k_proj = min(d_model + oversample, n_rows, n_cols)

    rng = np.random.default_rng(seed)
    if M.nnz > 0 and k_proj >= 1:
        omega = rng.standard_normal((n_cols, k_proj)).astype(np.float32)
        Y = M.dot(omega)
        Q, _ = np.linalg.qr(Y.astype(np.float64), mode="reduced")
        # 2 power iterations for sharp singular subspace
        for _ in range(2):
            Z = M.T.dot(Q.astype(np.float32))
            Qz, _ = np.linalg.qr(Z.astype(np.float64), mode="reduced")
            Y = M.dot(Qz.astype(np.float32))
            Q, _ = np.linalg.qr(Y.astype(np.float64), mode="reduced")
        B = (Q.T @ M.toarray() if n_cols <= 2048 else (M.T.dot(Q.astype(np.float32))).T.astype(np.float64))
        G = B @ B.T
        evals, evecs = np.linalg.eigh(G)
        desc = np.argsort(evals)[::-1]
        evals = np.maximum(evals[desc], 0.0)
        evecs = evecs[:, desc]
        take = min(d_model, evecs.shape[1])
        U = Q @ evecs[:, :take]
        U = _canonical_sign_np(U)
        S = np.sqrt(evals[:take])
        E = (U * np.sqrt(np.maximum(S, 1e-12))[None, :]).astype(np.float64)
        if take < d_model:
            pad = rng.standard_normal((vocab_size, d_model - take)) * 1e-3
            E = np.concatenate([E, pad], axis=1)
    else:
        E = rng.standard_normal((vocab_size, d_model))

    # Normalize every token embedding to exact unit RMS (matching RMSNorm scale = 1.0)
    row_ms = np.mean(E * E, axis=1)
    zero_rows = row_ms < 1e-12
    if np.any(zero_rows):
        fill = rng.standard_normal((int(np.sum(zero_rows)), d_model))
        E[zero_rows] = fill
        row_ms = np.mean(E * E, axis=1)
    E = (E / np.sqrt(row_ms[:, None] + 1e-12)).astype(np.float32)

    return Layer0State(
        vocab_size=vocab_size,
        d_model=d_model,
        embeddings=E,
        unigram_counts=counts,
        p_uni=p_uni,
        surprise=surprise,
        top_k_tokens=top_k_tokens,
        top_k_p=top_k_p,
        pmi_keys=pmi_keys,
        pmi_vals=pmi_vals,
    )


# ---------------------------------------------------------------------------
# Deterministic Recursive Balanced Spectral Binary Tree
# ---------------------------------------------------------------------------

class SpectralBinaryTree:
    """Balanced binary tree over V BPE tokens built by count-weighted spectral bisection.

    Every internal node u in [0, V-2] covers a contiguous interval of leaves
    [node_leaf_lo[u], node_leaf_hi[u]), with left child [lo, mid) (y_u = 0) and
    right child [mid, hi) (y_u = 1). For power-of-2 V (e.g. 16384 = 2^14, 512 = 2^9),
    this is a complete balanced binary tree of exact depth H = log2(V).
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        counts: np.ndarray,
        target_depth: int = 8,
    ) -> None:
        v = embeddings.shape[0]
        assert v >= 2, "Vocabulary size must be >= 2"
        self.vocab_size = v
        self.n_internal = v - 1
        self.is_power_of_two = (v & (v - 1)) == 0
        self.max_depth = int(math.ceil(math.log2(v)))

        self.node_left = np.full(self.n_internal, -1, dtype=np.int32)
        self.node_right = np.full(self.n_internal, -1, dtype=np.int32)
        self.node_depth = np.zeros(self.n_internal, dtype=np.int32)
        self.node_leaf_lo = np.zeros(self.n_internal, dtype=np.int32)
        self.node_leaf_hi = np.zeros(self.n_internal, dtype=np.int32)
        self.node_leaf_mid = np.zeros(self.n_internal, dtype=np.int32)
        self.node_count = np.zeros(self.n_internal, dtype=np.float64)
        self.node_right_count = np.zeros(self.n_internal, dtype=np.float64)
        self.node_base_rate = np.full(self.n_internal, 0.5, dtype=np.float64)

        self.leaf_to_tok = np.empty(v, dtype=np.int32)
        self.tok_to_leaf = np.empty(v, dtype=np.int32)

        # Build tree in BFS order so node IDs 0..2^h-2 match level-by-level heap layout
        # (for power-of-2 V, node u's children are literally 2u+1 and 2u+2!).
        E64 = embeddings.astype(np.float64)
        wt_all = counts.astype(np.float64) + 1.0

        # Queue entries: (node_id, token_indices, depth, leaf_lo)
        all_toks = np.arange(v, dtype=np.int32)
        queue: list[tuple[int, np.ndarray, int, int]] = [(0, all_toks, 0, 0)]
        next_node_id = 1
        head = 0
        while head < len(queue):
            u, toks, depth, leaf_lo = queue[head]
            head += 1
            m = len(toks)
            self.node_depth[u] = depth
            self.node_leaf_lo[u] = leaf_lo
            self.node_leaf_hi[u] = leaf_lo + m

            # Weighted spectral bisection along top-1 principal component
            if m == 2:
                diff = E64[toks[1]] - E64[toks[0]]
                idx_max = int(np.argmax(np.abs(diff)))
                if diff[idx_max] < 0.0:
                    left_toks = toks[1:2]
                    right_toks = toks[0:1]
                else:
                    left_toks = toks[0:1]
                    right_toks = toks[1:2]
            else:
                w_sub = wt_all[toks]
                w_sum = float(w_sub.sum())
                X_sub = E64[toks]
                mu = (w_sub[:, None] * X_sub).sum(axis=0) / w_sum
                Xc = X_sub - mu[None, :]
                Xw = np.sqrt(w_sub)[:, None] * Xc
                if m <= Xw.shape[1]:
                    _, _, vt = np.linalg.svd(Xw, full_matrices=False)
                    vec = vt[0]
                else:
                    cov = Xw.T @ Xw
                    evals, evecs = np.linalg.eigh(cov)
                    vec = evecs[:, int(np.argmax(evals))]
                idx_max = int(np.argmax(np.abs(vec)))
                if vec[idx_max] < 0.0:
                    vec = -vec
                proj = Xc @ vec
                # Deterministic tie-break by token ID
                ord_idx = np.lexsort((toks, proj))
                toks_sorted = toks[ord_idx]
                mid = m // 2
                left_toks = toks_sorted[:mid]
                right_toks = toks_sorted[mid:]

            mid = len(left_toks)
            self.node_leaf_mid[u] = leaf_lo + mid

            c_left = float(counts[left_toks].sum())
            c_right = float(counts[right_toks].sum())
            c_tot = c_left + c_right
            self.node_count[u] = c_tot
            self.node_right_count[u] = c_right
            self.node_base_rate[u] = (c_right + 0.5) / (c_tot + 1.0)

            if len(left_toks) == 1:
                leaf_id = leaf_lo
                tok = int(left_toks[0])
                self.node_left[u] = -(leaf_id + 1)
                self.leaf_to_tok[leaf_id] = tok
                self.tok_to_leaf[tok] = leaf_id
            else:
                lid = next_node_id
                next_node_id += 1
                self.node_left[u] = lid
                queue.append((lid, left_toks, depth + 1, leaf_lo))

            if len(right_toks) == 1:
                leaf_id = leaf_lo + mid
                tok = int(right_toks[0])
                self.node_right[u] = -(leaf_id + 1)
                self.leaf_to_tok[leaf_id] = tok
                self.tok_to_leaf[tok] = leaf_id
            else:
                rid = next_node_id
                next_node_id += 1
                self.node_right[u] = rid
                queue.append((rid, right_toks, depth + 1, leaf_lo + mid))

        assert next_node_id == self.n_internal

        # Build per-token path tables (V, max_depth)
        self.path_nodes = np.zeros((v, self.max_depth), dtype=np.int32)
        self.path_dirs = np.zeros((v, self.max_depth), dtype=np.int8)
        self.path_mask = np.zeros((v, self.max_depth), dtype=bool)
        self.path_len = np.zeros(v, dtype=np.int32)

        def _fill_paths(u: int, depth: int, p_nodes: list[int], p_dirs: list[int]) -> None:
            for side, child in ((0, int(self.node_left[u])), (1, int(self.node_right[u]))):
                p_nodes.append(u)
                p_dirs.append(side)
                if child < 0:
                    leaf_id = -(child + 1)
                    tok = int(self.leaf_to_tok[leaf_id])
                    L = len(p_nodes)
                    self.path_nodes[tok, :L] = p_nodes
                    self.path_dirs[tok, :L] = p_dirs
                    self.path_mask[tok, :L] = True
                    self.path_len[tok] = L
                else:
                    _fill_paths(child, depth + 1, p_nodes, p_dirs)
                p_nodes.pop()
                p_dirs.pop()

        _fill_paths(0, 0, [], [])

        # Group internal nodes by depth
        self.depth_nodes: list[np.ndarray] = [
            np.where(self.node_depth == d)[0].astype(np.int32)
            for d in range(self.max_depth)
        ]

        # Upper-depth branch indicator lookup table for multi-horizon bottleneck target Y_i
        eff_target_depth = min(target_depth, self.max_depth)
        upper_nodes = np.where(self.node_depth < eff_target_depth)[0].astype(np.int32)
        self.n_upper_targets = len(upper_nodes)
        node_to_col = {int(u): idx for idx, u in enumerate(upper_nodes)}
        upper_tab = np.zeros((v, self.n_upper_targets), dtype=np.float32)
        for tok in range(v):
            L = int(self.path_len[tok])
            for d in range(min(L, eff_target_depth)):
                u = int(self.path_nodes[tok, d])
                col = node_to_col.get(u, -1)
                if col >= 0:
                    p0 = float(self.node_base_rate[u])
                    y = float(self.path_dirs[tok, d])
                    upper_tab[tok, col] = (y - p0) / math.sqrt(max(p0 * (1.0 - p0), 1e-3))
        self.upper_target_table = upper_tab

        # Precompute leaf-to-tok inverse tensor cache lazily per device
        self._leaf_to_tok_t: dict[torch.device, torch.Tensor] = {}
        self._path_tensors: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def node_probs_to_vocab_probs(self, node_probs: torch.Tensor) -> torch.Tensor:
        """Convert (B, V-1) right-branch probabilities p_u into exact (B, V) vocab probs.

        Uses 8-aligned float64 on CPU (eliminating AVX2 sleef 1-ULP lane drift for strict CPU CDF
        checks) and strict deterministic float32 on CUDA (eliminating L4's 1:64 FP64 bottleneck
        while preserving exact lockstep encode/decode round-trip determinism).
        """
        B, U = node_probs.shape
        dev = node_probs.device
        use_f64 = use_f64_inference(dev)

        if use_f64:
            pad_u = (-U) % 8
            p_work = torch.clamp(node_probs.double(), min=1e-7, max=1.0 - 1e-7)
            if pad_u:
                p_work = F.pad(p_work, (0, pad_u), value=0.5)
            log_r = torch.log(p_work)[:, :U]
            log_l = torch.log1p(-p_work)[:, :U]
        else:
            p_work = torch.clamp(node_probs, min=1e-7, max=1.0 - 1e-7)
            log_r = torch.log(p_work)
            log_l = torch.log1p(-p_work)

        work_dtype = torch.float64 if use_f64 else torch.float32
        if self.is_power_of_two:
            log_q = torch.zeros((B, 1), dtype=work_dtype, device=dev)
            offset = 0
            for d in range(self.max_depth):
                width = 1 << d
                lr = log_r[:, offset : offset + width]
                ll = log_l[:, offset : offset + width]
                log_q = torch.stack((log_q + ll, log_q + lr), dim=-1).reshape(B, width * 2)
                offset += width
            probs_leaf = torch.exp(log_q)
            if dev not in self._leaf_to_tok_t:
                self._leaf_to_tok_t[dev] = torch.from_numpy(self.tok_to_leaf.astype(np.int64)).to(dev)
            probs_vocab = probs_leaf.index_select(1, self._leaf_to_tok_t[dev])
        else:
            if dev not in self._path_tensors:
                pn = torch.from_numpy(self.path_nodes.astype(np.int64)).to(dev)
                pd = torch.from_numpy(self.path_dirs.astype(np.float32)).to(dev)
                pm = torch.from_numpy(self.path_mask.astype(np.float32)).to(dev)
                self._path_tensors[dev] = (pn, pd, pm)
            pn, pd, pm = self._path_tensors[dev]
            g_r = log_r[:, pn]
            g_l = log_l[:, pn]
            pd_w = pd[None, :, :].to(work_dtype)
            pm_w = pm[None, :, :].to(work_dtype)
            log_v = ((pd_w * g_r + (1.0 - pd_w) * g_l) * pm_w).sum(dim=-1)
            probs_vocab = torch.exp(log_v)

        eps_norm = 1e-15 if use_f64 else 1e-12
        probs_vocab = probs_vocab / probs_vocab.sum(dim=-1, keepdim=True).clamp_min(eps_norm)
        return probs_vocab.float() if use_f64 else probs_vocab


# ---------------------------------------------------------------------------
# Layer l: Single-Shot CCA Bilinear Attention + Gated Expansion + Bottleneck
# ---------------------------------------------------------------------------

@dataclass
class CCAHeadParams:
    U: torch.Tensor   # float32 (d, r)
    V: torch.Tensor   # float32 (d, r)
    tau: float        # temperature > 0


@dataclass
class DASANLayerParams:
    layer_idx: int
    d_model: int
    d_expand: int
    l_ctx: int
    attention_on: bool
    ema_gammas: tuple[float, ...]
    copy_head: Optional[CCAHeadParams]
    sem_head: Optional[CCAHeadParams]
    pmi_head: Optional[CCAHeadParams]
    R1_T: torch.Tensor   # float32 (d_in, D)
    R2_T: torch.Tensor   # float32 (d_in, D)
    P_T: torch.Tensor    # float32 (D, d_model)
    best_lambda: float
    # Fused projections for fast deterministic streaming (identical math to separate det_mm!)
    QK_all: Optional[torch.Tensor] = None  # float32 (d_model, 6*r)
    R12_T: Optional[torch.Tensor] = None   # float32 (d_in, 2*D)

    def __post_init__(self) -> None:
        self.R12_T = torch.cat([self.R1_T, self.R2_T], dim=1).contiguous()
        if self.attention_on and self.copy_head is not None and self.sem_head is not None and self.pmi_head is not None:
            self.QK_all = torch.cat(
                [
                    self.copy_head.U,
                    self.copy_head.V,
                    self.sem_head.U,
                    self.sem_head.V,
                    self.pmi_head.U,
                    self.pmi_head.V,
                ],
                dim=1,
            ).contiguous()


def _solve_cca_from_moments(
    sigma_q: np.ndarray,
    sigma_k: np.ndarray,
    c_pos: np.ndarray,
    c_bg: np.ndarray,
    rank: int,
    reg: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-shot closed-form contrastive CCA from (d, d) float64 moments.

    Maximizes whitened contrastive bilinear score q^T (U V^T) k separating positive pairs
    from in-window background pairs. Strictly Tier 0 (pure eigendecomposition + SVD).
    """
    d = sigma_q.shape[0]
    r = min(rank, d)
    c_diff = c_pos - c_bg
    if not np.isfinite(c_diff).all() or np.linalg.norm(c_diff) < 1e-12:
        z = torch.zeros((d, r), dtype=torch.float32, device=device)
        return z, z.clone()

    # Symmetric whitening Sigma_Q^{-1/2}, Sigma_K^{-1/2}
    sq = 0.5 * (sigma_q + sigma_q.T) + reg * np.eye(d, dtype=np.float64)
    sk = 0.5 * (sigma_k + sigma_k.T) + reg * np.eye(d, dtype=np.float64)
    ev_q, Q_q = np.linalg.eigh(sq)
    ev_k, Q_k = np.linalg.eigh(sk)
    inv_sqrt_q = (Q_q * (np.maximum(ev_q, reg) ** -0.5)[None, :]) @ Q_q.T
    inv_sqrt_k = (Q_k * (np.maximum(ev_k, reg) ** -0.5)[None, :]) @ Q_k.T

    M = inv_sqrt_q @ c_diff @ inv_sqrt_k
    u_svd, s_svd, vt_svd = np.linalg.svd(M, full_matrices=False)
    # Canonical sign fix on u_svd (and mirror onto vt_svd so U V^T is unchanged)
    for j in range(r):
        idx = int(np.argmax(np.abs(u_svd[:, j])))
        if u_svd[idx, j] < 0.0:
            u_svd[:, j] = -u_svd[:, j]
            vt_svd[j, :] = -vt_svd[j, :]

    s_top = np.maximum(s_svd[:r], 0.0)
    # Scale singular values so score variance is O(1) before temperature tau
    s_scale = np.sqrt(s_top)
    U = (inv_sqrt_q @ u_svd[:, :r]) * s_scale[None, :]
    V = (inv_sqrt_k @ vt_svd[:r, :].T) * s_scale[None, :]
    # Normalize overall Frobenius scale so golden-section search in [0.05, 50] is well-conditioned
    norm_uv = math.sqrt(max(float(np.mean(U * U) * np.mean(V * V)), 1e-12))
    if norm_uv > 1e-8:
        scale = 1.0 / math.sqrt(norm_uv * d)
        U = U * scale
        V = V * scale
    return (
        torch.from_numpy(U.astype(np.float32)).to(device),
        torch.from_numpy(V.astype(np.float32)).to(device),
    )


def _golden_section_min(fn, lo: float, hi: float, n_iter: int = 16) -> float:
    """Deterministic 1D golden-section minimization on [lo, hi] (Tier 0, derivative-free)."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = fn(c)
    fd = fn(d)
    for _ in range(n_iter):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = fn(d)
    return c if fc <= fd else d


@numba.njit(cache=True)
def _ema_scan_numba(z: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    """Exact sequential causal EMA in float64 state -> float32 (T, G * d).

    240x faster than Python-loop PyTorch ops on long sequences while matching
    float64-state streaming `step_observe_batch` bit-for-bit (0-ULP drift).
    """
    T, d = z.shape
    G = len(gammas)
    out = np.empty((T, G * d), dtype=np.float32)
    ema = np.zeros((G, d), dtype=np.float64)
    om_g = 1.0 - gammas
    for i in range(T):
        for g_idx in range(G):
            gg = gammas[g_idx]
            og = om_g[g_idx]
            base = g_idx * d
            for j in range(d):
                val = gg * ema[g_idx, j] + og * np.float64(z[i, j])
                ema[g_idx, j] = val
                out[i, base + j] = np.float32(val)
    return out


def _compute_ema_sequence(z: torch.Tensor, gammas: tuple[float, ...]) -> torch.Tensor:
    """Exact sequential causal EMA over (T, d) -> (T, len(gammas) * d) fp32.

    Uses compiled Numba float64 recurrence so it is both ~240x faster on 13M-token
    corpora and bit-identical (0-ULP) to streaming `step_observe_batch`.
    """
    if z.shape[0] == 0:
        return torch.empty((0, len(gammas) * z.shape[1]), dtype=torch.float32, device=z.device)
    z_np = np.ascontiguousarray(z.detach().cpu().numpy(), dtype=np.float32)
    g_np = np.asarray(gammas, dtype=np.float64)
    out_np = _ema_scan_numba(z_np, g_np)
    return torch.from_numpy(out_np).to(device=z.device, dtype=torch.float32)


def _compute_ema_batched(z: torch.Tensor, gammas: tuple[float, ...]) -> torch.Tensor:
    """Exact sequential causal EMA over (B, T, d) -> (B, T, len(gammas) * d) fp32."""
    B, T, d = z.shape
    G = len(gammas)
    out = torch.empty((B, T, G, d), dtype=z.dtype, device=z.device)
    g_t = torch.tensor(gammas, dtype=z.dtype, device=z.device)[None, :, None]
    om_g = 1.0 - g_t
    ema = torch.zeros((B, G, d), dtype=z.dtype, device=z.device)
    for i in range(T):
        ema = g_t * ema + om_g * z[:, i : i + 1, :]
        out[:, i] = ema
    return out.reshape(B, T, G * d)


def _forward_layer_doc(
    z_prev: torch.Tensor,
    doc_tokens: torch.Tensor,
    E_emb: torch.Tensor,
    layer: DASANLayerParams,
    chunk_rows: int,
    return_copy_dist: bool = False,
    t_tile: int = 2048,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Exact causal forward pass for one DA-SAN layer on a single document (T, d).

    Tiles attention, gated-bilinear expansion, and bottleneck across T in exact multiples
    of `chunk_rows` so even 28,000-token WT-103 articles stay < 1.5 GB VRAM while keeping
    0.0 ULP bit-exact parity with streaming `step_observe_batch`.
    """
    T, d = z_prev.shape
    dev = z_prev.device
    if T == 0:
        return z_prev, (None if not return_copy_dist else (
            torch.empty((0, layer.l_ctx), dtype=torch.long, device=dev),
            torch.empty((0, layer.l_ctx), dtype=torch.float32, device=dev),
        ))

    # 1. Exact lags pad (tiny (T+3, d)) and causal EMAs (exact Numba float64 recurrence)
    z_pad = torch.cat([torch.zeros((3, d), dtype=torch.float32, device=dev), z_prev], dim=0)
    emas = _compute_ema_sequence(z_prev, layer.ema_gammas)  # (T, 5*d)

    # Align tile size to an exact multiple of chunk_rows so det_mm sees identical GEMM tiles
    tile_sz = max(chunk_rows, (t_tile // chunk_rows) * chunk_rows)

    qc = kc = qs = ks = qp = kp = None
    lags_1 = lags_0 = None
    copy_toks_out: Optional[torch.Tensor] = None
    copy_alpha_out: Optional[torch.Tensor] = None
    if layer.attention_on:
        assert layer.copy_head is not None and layer.sem_head is not None and layer.pmi_head is not None
        assert layer.QK_all is not None
        L_ctx = layer.l_ctx
        r = layer.copy_head.U.shape[1]
        qk = det_mm(z_prev, layer.QK_all, chunk_rows)
        qc, kc, qs, ks, qp, kp = qk.split(r, dim=1)
        lags_1 = torch.arange(1, L_ctx + 1, device=dev)
        lags_0 = torch.arange(0, L_ctx + 1, device=dev)
        if return_copy_dist:
            copy_toks_out = torch.empty((T, L_ctx), dtype=torch.long, device=dev)
            copy_alpha_out = torch.empty((T, L_ctx), dtype=torch.float32, device=dev)

    assert layer.R12_T is not None
    z_next = torch.empty((T, d), dtype=torch.float32, device=dev)

    for t0 in range(0, T, tile_sz):
        t1 = min(t0 + tile_sz, T)
        lags_b = torch.cat([
            z_pad[t0 + 3 : t1 + 3],
            z_pad[t0 + 2 : t1 + 2],
            z_pad[t0 + 1 : t1 + 1],
            z_pad[t0 : t1],
        ], dim=-1)
        emas_b = emas[t0:t1]

        if layer.attention_on:
            assert qc is not None and kc is not None and qs is not None and ks is not None
            assert qp is not None and kp is not None and lags_1 is not None and lags_0 is not None
            assert layer.copy_head is not None and layer.sem_head is not None and layer.pmi_head is not None
            idx_i = torch.arange(t0, t1, device=dev)
            use_f64 = use_f64_inference(dev)

            # Copy head (strictly s <= i - 1 = t - 2, s + 1 <= i = t - 1)
            s_copy = idx_i[:, None] - lags_1[None, :]
            valid_copy = s_copy >= 0
            s_copy_clamped = s_copy.clamp_min(0)
            sp1_copy_clamped = (s_copy + 1).clamp_min(0)
            has_any_copy = valid_copy.any(dim=-1, keepdim=True)
            tok_sp1 = doc_tokens[sp1_copy_clamped]

            if use_f64:
                sc_copy = (qc[t0:t1, None, :].double() * kc[s_copy_clamped].double()).sum(dim=-1) / float(layer.copy_head.tau)
                sc_copy = sc_copy.masked_fill(~valid_copy, -1e9)
                alpha_copy = F.softmax(sc_copy, dim=-1).float()
                alpha_copy = torch.where(has_any_copy, alpha_copy, torch.zeros_like(alpha_copy))
                v_copy = (alpha_copy[:, :, None].double() * E_emb[tok_sp1].double()).sum(dim=1).float()

                sc_sem = (qs[t0:t1, None, :].double() * ks[s_copy_clamped].double()).sum(dim=-1) / float(layer.sem_head.tau)
                sc_sem = sc_sem.masked_fill(~valid_copy, -1e9)
                alpha_sem = F.softmax(sc_sem, dim=-1).float()
                alpha_sem = torch.where(has_any_copy, alpha_sem, torch.zeros_like(alpha_sem))
                v_sem = (alpha_sem[:, :, None].double() * z_prev[sp1_copy_clamped].double()).sum(dim=1).float()

                s_pmi = idx_i[:, None] - lags_0[None, :]
                valid_pmi = s_pmi >= 0
                s_pmi_clamped = s_pmi.clamp_min(0)
                sc_pmi = (qp[t0:t1, None, :].double() * kp[s_pmi_clamped].double()).sum(dim=-1) / float(layer.pmi_head.tau)
                sc_pmi = sc_pmi.masked_fill(~valid_pmi, -1e9)
                alpha_pmi = F.softmax(sc_pmi, dim=-1).float()
                v_pmi = (alpha_pmi[:, :, None].double() * z_prev[s_pmi_clamped].double()).sum(dim=1).float()
            else:
                sc_copy = torch.bmm(qc[t0:t1, None, :], kc[s_copy_clamped].transpose(1, 2)).squeeze(1) / float(layer.copy_head.tau)
                sc_copy = sc_copy.masked_fill(~valid_copy, -1e9)
                alpha_copy = torch.where(has_any_copy, F.softmax(sc_copy, dim=-1), torch.zeros_like(sc_copy))
                v_copy = torch.bmm(alpha_copy[:, None, :], E_emb[tok_sp1]).squeeze(1)

                sc_sem = torch.bmm(qs[t0:t1, None, :], ks[s_copy_clamped].transpose(1, 2)).squeeze(1) / float(layer.sem_head.tau)
                sc_sem = sc_sem.masked_fill(~valid_copy, -1e9)
                alpha_sem = torch.where(has_any_copy, F.softmax(sc_sem, dim=-1), torch.zeros_like(sc_sem))
                v_sem = torch.bmm(alpha_sem[:, None, :], z_prev[sp1_copy_clamped]).squeeze(1)

                s_pmi = idx_i[:, None] - lags_0[None, :]
                valid_pmi = s_pmi >= 0
                s_pmi_clamped = s_pmi.clamp_min(0)
                sc_pmi = torch.bmm(qp[t0:t1, None, :], kp[s_pmi_clamped].transpose(1, 2)).squeeze(1) / float(layer.pmi_head.tau)
                sc_pmi = sc_pmi.masked_fill(~valid_pmi, -1e9)
                alpha_pmi = F.softmax(sc_pmi, dim=-1)
                v_pmi = torch.bmm(alpha_pmi[:, None, :], z_prev[s_pmi_clamped]).squeeze(1)

            if copy_toks_out is not None and copy_alpha_out is not None:
                copy_toks_out[t0:t1] = tok_sp1
                copy_alpha_out[t0:t1] = alpha_copy

            u_b = torch.cat([lags_b, emas_b, v_copy, v_sem, v_pmi], dim=-1)
        else:
            u_b = torch.cat([lags_b, emas_b], dim=-1)

        r12_b = det_mm(u_b, layer.R12_T, chunk_rows)
        u1, u2 = r12_b.split(layer.d_expand, dim=1)
        if use_f64_inference(u1.device):
            phi_b = (F.silu(u1.contiguous().double()) * u2.contiguous().double()).float()
        else:
            phi_b = F.silu(u1.contiguous()) * u2.contiguous()
        delta_b = det_mm(phi_b, layer.P_T, chunk_rows)
        z_next[t0:t1] = rms_norm(z_prev[t0:t1] + delta_b)

    copy_info = (copy_toks_out, copy_alpha_out) if (copy_toks_out is not None and copy_alpha_out is not None) else None
    return z_next, copy_info


def _pmi_lookup_batch(
    pmi_keys: np.ndarray, pmi_vals: np.ndarray, src_toks: np.ndarray, dst_toks: np.ndarray
) -> np.ndarray:
    """Fast vectorized exact sparse PMI_+ lookup for arrays of (src_tok, dst_tok)."""
    if len(pmi_keys) == 0:
        return np.zeros(src_toks.shape, dtype=np.float32)
    q_keys = (src_toks.astype(np.int64) << 20) | dst_toks.astype(np.int64)
    flat = q_keys.ravel()
    idx = np.searchsorted(pmi_keys, flat)
    in_bounds = idx < len(pmi_keys)
    idx_safe = np.where(in_bounds, idx, 0)
    matched = in_bounds & (pmi_keys[idx_safe] == flat)
    out = np.where(matched, pmi_vals[idx_safe], 0.0).astype(np.float32)
    return out.reshape(src_toks.shape)


def _fit_cca_heads_for_layer(
    fit_docs: list[np.ndarray],
    dev_docs: list[np.ndarray],
    z_fit_list: list[np.ndarray],
    z_dev_list: list[np.ndarray],
    layer0: Layer0State,
    cfg: DASANConfig,
    device: torch.device,
) -> tuple[CCAHeadParams, CCAHeadParams, CCAHeadParams]:
    """Fit all 3 CCA bilinear attention heads in single-shot O(N d^2) + dev golden-section tau."""
    d = cfg.d_model
    L_ctx = cfg.l_ctx
    E = layer0.embeddings  # (V, d) float32, unit-RMS (so cosine = dot / d)
    surprise = layer0.surprise

    # Accumulate (d, d) float64 moments on device across fit_docs (up to cfg.cca_max_tokens)
    E_dev = torch.from_numpy(E).to(device=device, dtype=torch.float32)
    surp_dev = torch.from_numpy(surprise).to(device=device, dtype=torch.float64)
    pmi_keys_dev = torch.from_numpy(layer0.pmi_keys).to(device=device, dtype=torch.int64)
    pmi_vals_dev = torch.from_numpy(layer0.pmi_vals).to(device=device, dtype=torch.float32)

    sigma_q_t = torch.zeros((d, d), dtype=torch.float64, device=device)
    n_q = 0
    c_bg_t = torch.zeros((d, d), dtype=torch.float64, device=device)
    n_bg = 0

    c_copy_t = torch.zeros((d, d), dtype=torch.float64, device=device)
    w_copy = 0.0
    c_sem_t = torch.zeros((d, d), dtype=torch.float64, device=device)
    w_sem = 0.0
    c_pmi_t = torch.zeros((d, d), dtype=torch.float64, device=device)
    w_pmi = 0.0

    # Deterministic subsample stride across docs if corpus exceeds cca_max_tokens
    total_fit_toks = sum(len(doc) for doc in fit_docs)
    doc_stride = max(1, total_fit_toks // max(cfg.cca_max_tokens, 1))
    lags_1_dev = torch.arange(1, L_ctx + 1, dtype=torch.long, device=device)
    lags_0_dev = torch.arange(0, L_ctx + 1, dtype=torch.long, device=device)

    toks_seen = 0
    with torch.no_grad():
        for doc_idx, (doc, z_doc) in enumerate(zip(fit_docs, z_fit_list)):
            if doc_stride > 1 and (doc_idx % doc_stride) != 0:
                continue
            N = len(doc)
            if N < 3:
                continue
            z_t64 = torch.from_numpy(z_doc).to(device=device, dtype=torch.float64)
            d_t = torch.from_numpy(doc.astype(np.int64)).to(device=device)

            sigma_q_t.addmm_(z_t64[:-1].T, z_t64[:-1])
            n_q += N - 1

            # Background cross-moment over window lags
            bg_lags = [k for k in (1, 2, 4, 8, 16, 24, 32, 48, 64) if k <= L_ctx and k < N - 1]
            for k in bg_lags:
                c_bg_t.addmm_(z_t64[k : N - 1].T, z_t64[: N - 1 - k])
                n_bg += (N - 1 - k)

            # 1. Copy/induction positive pairs: s = i - lag (lag in 1..L_ctx), s+1 <= i, w_{s+1} == w_{i+1}
            for lag in range(1, min(L_ctx, N - 1) + 1):
                i_slice_len = (N - 1) - lag
                if i_slice_len <= 0:
                    break
                w_cand = d_t[1 : 1 + i_slice_len]
                w_cur_tgt = d_t[1 + lag : N]
                hit = torch.nonzero(w_cand == w_cur_tgt, as_tuple=False).squeeze(1)
                if hit.numel() > 0:
                    i_idx = hit + lag
                    s_idx = hit
                    wt = surp_dev[w_cur_tgt[hit]]
                    c_copy_t.addmm_((z_t64[i_idx] * wt[:, None]).T, z_t64[s_idx])
                    w_copy += float(wt.sum().item())

            # 2. Semantic-value & 3. PMI/dependency top-2 positive pairs (both on device!)
            chunk_sz = 2048 if device.type == "cuda" else 1024
            for i_start in range(0, N - 1, chunk_sz):
                i_end = min(i_start + chunk_sz, N - 1)
                M_c = i_end - i_start
                i_t = torch.arange(i_start, i_end, dtype=torch.long, device=device)
                tgt_t = d_t[i_t + 1]

                # Semantic: s in [max(0, i-L_ctx), i-1], cosine = (E[w_{i+1}] . E[w_{s+1}]) / d > 0.15
                s_mat = i_t[:, None] - lags_1_dev[None, :]
                valid = s_mat >= 0
                sp1_safe = (s_mat + 1).clamp_min(0)
                cand_toks = d_t[sp1_safe]

                e_tgt = E_dev[tgt_t]          # (M_c, d)
                e_cand = E_dev[cand_toks]     # (M_c, L_ctx, d)
                sim = (e_tgt[:, None, :] * e_cand).sum(dim=-1) / float(d)
                sim = sim.masked_fill(~valid, -1.0)
                k2 = min(2, L_ctx)
                top_vals, top_cols = torch.topk(sim, k=k2, dim=1)
                keep = top_vals > 0.15
                if keep.any():
                    row_grid = torch.arange(M_c, device=device)[:, None].expand(M_c, k2)
                    ri = i_t[row_grid[keep]]
                    si = s_mat[row_grid[keep], top_cols[keep]]
                    wt_s = top_vals[keep].double()
                    c_sem_t.addmm_((z_t64[ri] * wt_s[:, None]).T, z_t64[si])
                    w_sem += float(wt_s.sum().item())

                # PMI: s in [max(0, i-L_ctx), i], top-2 maximizing PMI_+(w_s, w_{i+1}) on device
                if pmi_keys_dev.numel() > 0:
                    s_pmi = i_t[:, None] - lags_0_dev[None, :]
                    valid_p = s_pmi >= 0
                    s_pmi_safe = s_pmi.clamp_min(0)
                    src_toks = d_t[s_pmi_safe]
                    q_keys = (src_toks << 20) | tgt_t[:, None]
                    flat_q = q_keys.reshape(-1)
                    pos_idx = torch.searchsorted(pmi_keys_dev, flat_q)
                    in_b = pos_idx < pmi_keys_dev.numel()
                    pos_safe = torch.where(in_b, pos_idx, torch.zeros_like(pos_idx))
                    matched = in_b & (pmi_keys_dev[pos_safe] == flat_q)
                    pmi_scores = torch.where(
                        matched, pmi_vals_dev[pos_safe], torch.zeros_like(pmi_vals_dev[pos_safe])
                    ).reshape(M_c, L_ctx + 1)
                    pmi_scores = pmi_scores.masked_fill(~valid_p, 0.0)
                    k2p = min(2, L_ctx + 1)
                    top_pvals, top_pcols = torch.topk(pmi_scores, k=k2p, dim=1)
                    keep_p = top_pvals > 0.0
                    if keep_p.any():
                        row_grid_p = torch.arange(M_c, device=device)[:, None].expand(M_c, k2p)
                        ri_t = i_t[row_grid_p[keep_p]]
                        si_t = s_pmi[row_grid_p[keep_p], top_pcols[keep_p]]
                        wt_p = top_pvals[keep_p].double()
                        c_pmi_t.addmm_((z_t64[ri_t] * wt_p[:, None]).T, z_t64[si_t])
                        w_pmi += float(wt_p.sum().item())

            toks_seen += N
            if toks_seen >= cfg.cca_max_tokens:
                break

    sigma_q = sigma_q_t.cpu().numpy()
    c_bg = c_bg_t.cpu().numpy()
    c_copy = c_copy_t.cpu().numpy()
    c_sem = c_sem_t.cpu().numpy()
    c_pmi = c_pmi_t.cpu().numpy()

    sq_mean = sigma_q / max(n_q, 1)
    bg_mean = c_bg / max(n_bg, 1)
    cp_mean = (c_copy / w_copy) if w_copy > 0.0 else bg_mean
    cs_mean = (c_sem / w_sem) if w_sem > 0.0 else bg_mean
    cm_mean = (c_pmi / w_pmi) if w_pmi > 0.0 else bg_mean

    U_c, V_c = _solve_cca_from_moments(sq_mean, sq_mean, cp_mean, bg_mean, cfg.attn_rank, cfg.cca_reg, device)
    U_s, V_s = _solve_cca_from_moments(sq_mean, sq_mean, cs_mean, bg_mean, cfg.attn_rank, cfg.cca_reg, device)
    U_p, V_p = _solve_cca_from_moments(sq_mean, sq_mean, cm_mean, bg_mean, cfg.attn_rank, cfg.cca_reg, device)

    # Fit temperatures tau_m > 0 by 1D golden-section search on dev_docs ONLY!
    E_t = torch.from_numpy(layer0.embeddings).to(device)
    p_uni_t = torch.from_numpy(layer0.p_uni.astype(np.float32)).to(device)

    # Gather up to dev_tune_max_tokens / 4 dev doc pairs for fast temperature search
    dev_budget = min(cfg.dev_tune_max_tokens, 65_536)
    dev_precomp_copy: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    dev_precomp_sem: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    dev_precomp_pmi: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    dev_toks = 0
    with torch.no_grad():
        for doc, z_doc in zip(dev_docs, z_dev_list):
            N = len(doc)
            if N < 3:
                continue
            use_n = min(N, dev_budget - dev_toks)
            if use_n < 3:
                break
            d_t = torch.from_numpy(doc[:use_n].astype(np.int64)).to(device)
            z_t = torch.from_numpy(z_doc[:use_n]).to(device)
            T_eff = use_n - 1  # i in 0 .. use_n - 2 predicting d_t[1:use_n]
            tgt = d_t[1:use_n]
            e_tgt = E_t[tgt]

            idx_i = torch.arange(T_eff, device=device)
            lags_1 = torch.arange(1, L_ctx + 1, device=device)
            s_c = idx_i[:, None] - lags_1[None, :]
            val_c = s_c >= 0
            s_c_safe = s_c.clamp_min(0)
            sp1_safe = (s_c + 1).clamp_min(0)

            # Precompute unscaled scores once
            qc = det_mm(z_t[:-1], U_c, cfg.det_chunk_rows)
            kc = det_mm(z_t[:-1], V_c, cfg.det_chunk_rows)
            raw_c = (qc[:, None, :] * kc[s_c_safe]).sum(dim=-1)
            match_c = (d_t[sp1_safe] == tgt[:, None]) & val_c
            dev_precomp_copy.append((raw_c, val_c, match_c, p_uni_t[tgt]))

            qs = det_mm(z_t[:-1], U_s, cfg.det_chunk_rows)
            ks = det_mm(z_t[:-1], V_s, cfg.det_chunk_rows)
            raw_s = (qs[:, None, :] * ks[s_c_safe]).sum(dim=-1)
            dev_precomp_sem.append((raw_s, val_c, z_t[sp1_safe], e_tgt))

            lags_0 = torch.arange(0, L_ctx + 1, device=device)
            s_p = idx_i[:, None] - lags_0[None, :]
            val_p = s_p >= 0
            s_p_safe = s_p.clamp_min(0)
            qp = det_mm(z_t[:-1], U_p, cfg.det_chunk_rows)
            kp = det_mm(z_t[:-1], V_p, cfg.det_chunk_rows)
            raw_p = (qp[:, None, :] * kp[s_p_safe]).sum(dim=-1)
            dev_precomp_pmi.append((raw_p, val_p, z_t[s_p_safe], e_tgt))

            dev_toks += use_n
            if dev_toks >= dev_budget:
                break

    def _eval_tau_copy(log_tau: float) -> float:
        tau = math.exp(log_tau)
        tot_nll = 0.0
        tot_n = 0
        with torch.no_grad():
            for raw_c, val_c, match_c, pu in dev_precomp_copy:
                # Evaluate on i >= 1 (where valid_copy has >= 1 entry)
                sc = (raw_c[1:] / tau).masked_fill(~val_c[1:], -1e9)
                alpha = F.softmax(sc, dim=-1)
                p_hit = (alpha * match_c[1:].float()).sum(dim=-1)
                p_mix = 0.85 * p_hit + 0.15 * pu[1:]
                tot_nll += float((-torch.log(p_mix.clamp_min(1e-12))).sum().item())
                tot_n += int(p_mix.numel())
        return tot_nll / max(tot_n, 1)

    def _eval_tau_val(log_tau: float, items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], skip0: bool) -> float:
        tau = math.exp(log_tau)
        tot_mse = 0.0
        tot_n = 0
        s0 = 1 if skip0 else 0
        with torch.no_grad():
            for raw, val, v_win, e_tgt in items:
                sc = (raw[s0:] / tau).masked_fill(~val[s0:], -1e9)
                alpha = F.softmax(sc, dim=-1)
                pred = (alpha[:, :, None] * v_win[s0:]).sum(dim=1)
                diff = pred - e_tgt[s0:]
                tot_mse += float((diff * diff).sum().item())
                tot_n += int(diff.numel())
        return tot_mse / max(tot_n, 1)

    if dev_precomp_copy:
        tau_c = math.exp(_golden_section_min(_eval_tau_copy, math.log(0.05), math.log(50.0), n_iter=16))
        tau_s = math.exp(_golden_section_min(lambda lt: _eval_tau_val(lt, dev_precomp_sem, True), math.log(0.05), math.log(50.0), n_iter=16))
        tau_p = math.exp(_golden_section_min(lambda lt: _eval_tau_val(lt, dev_precomp_pmi, False), math.log(0.05), math.log(50.0), n_iter=16))
    else:
        tau_c = tau_s = tau_p = 1.0

    return (
        CCAHeadParams(U=U_c, V=V_c, tau=tau_c),
        CCAHeadParams(U=U_s, V=V_s, tau=tau_s),
        CCAHeadParams(U=U_p, V=V_p, tau=tau_p),
    )


def _build_multihorizon_targets(
    doc: np.ndarray,
    layer0: Layer0State,
    tree: SpectralBinaryTree,
    top_k_map: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Build multi-horizon predictive bottleneck target Y_i for i = 0 .. N-2 (predicting w_{i+1..i+3})."""
    N = len(doc)
    T = N - 1
    d = layer0.d_model
    k_oh = len(layer0.top_k_tokens)
    n_up = tree.n_upper_targets
    E = layer0.embeddings

    w1 = doc[1:N]
    e1 = E[w1]  # (T, d)
    e2 = np.zeros((T, d), dtype=np.float32)
    if T > 1:
        e2[:-1] = 0.5 * E[doc[2:N]]
    e3 = np.zeros((T, d), dtype=np.float32)
    if T > 2:
        e3[:-2] = 0.25 * E[doc[3:N]]

    # Centered top-K one-hot scaled so variance balances E[w_{i+1}]
    oh = np.broadcast_to(-layer0.top_k_p[None, :], (T, k_oh)).copy()
    mapped = top_k_map[w1]
    valid_oh = mapped >= 0
    if np.any(valid_oh):
        oh[np.where(valid_oh)[0], mapped[valid_oh]] += 1.0
    oh *= math.sqrt(float(d) / max(float(k_oh), 1.0)) * 4.0

    # Upper Brown-tree branch indicators (pre-standardized in tree.upper_target_table)
    up = tree.upper_target_table[w1] * 0.5  # (T, n_up)

    Y_np = np.concatenate([e1, e2, e3, oh, up], axis=1)
    return torch.from_numpy(Y_np).to(device=device, dtype=torch.float32)


def _accumulate_layer_moments_doc(
    doc: np.ndarray,
    z_prev: torch.Tensor,
    E_emb: torch.Tensor,
    layer0: Layer0State,
    tree: SpectralBinaryTree,
    top_k_map: np.ndarray,
    ema_gammas: tuple[float, ...],
    attention_on: bool,
    l_ctx: int,
    copy_head: Optional[CCAHeadParams],
    sem_head: Optional[CCAHeadParams],
    pmi_head: Optional[CCAHeadParams],
    R12_T: torch.Tensor,
    d_expand: int,
    chunk_rows: int,
    sigma_xx: torch.Tensor,
    sigma_xy: torch.Tensor,
    t_tile: int = 2048,
) -> int:
    """Tiled O(t_tile * D) accumulation of Sigma_XX and Sigma_XY for positions i = 0..N-2.

    Caps peak VRAM on 28,000-token WT-103 articles to < 1.2 GB instead of > 12 GB!
    """
    N = len(doc)
    if N < 2:
        return 0
    T = N - 1
    d = z_prev.shape[1]
    dev = z_prev.device
    d_t = torch.from_numpy(doc.astype(np.int64)).to(dev)
    z_pad = torch.cat([torch.zeros((3, d), dtype=torch.float32, device=dev), z_prev], dim=0)
    emas = _compute_ema_sequence(z_prev, ema_gammas)
    Y_all = _build_multihorizon_targets(doc, layer0, tree, top_k_map, dev)

    qc = kc = qs = ks = qp = kp = None
    lags_1 = lags_0 = None
    if attention_on:
        assert copy_head is not None and sem_head is not None and pmi_head is not None
        r = copy_head.U.shape[1]
        qk_mat = torch.cat([copy_head.U, copy_head.V, sem_head.U, sem_head.V, pmi_head.U, pmi_head.V], dim=1)
        qk = det_mm(z_prev, qk_mat, chunk_rows)
        qc, kc, qs, ks, qp, kp = qk.split(r, dim=1)
        lags_1 = torch.arange(1, l_ctx + 1, device=dev)
        lags_0 = torch.arange(0, l_ctx + 1, device=dev)

    tile_sz = max(chunk_rows, (t_tile // chunk_rows) * chunk_rows)
    for t0 in range(0, T, tile_sz):
        t1 = min(t0 + tile_sz, T)
        lags_b = torch.cat([
            z_pad[t0 + 3 : t1 + 3],
            z_pad[t0 + 2 : t1 + 2],
            z_pad[t0 + 1 : t1 + 1],
            z_pad[t0 : t1],
        ], dim=-1)
        emas_b = emas[t0:t1]
        if attention_on:
            assert qc is not None and kc is not None and qs is not None and ks is not None
            assert qp is not None and kp is not None and lags_1 is not None and lags_0 is not None
            assert copy_head is not None and sem_head is not None and pmi_head is not None
            idx_i = torch.arange(t0, t1, device=dev)
            s_c = idx_i[:, None] - lags_1[None, :]
            val_c = s_c >= 0
            s_c_safe = s_c.clamp_min(0)
            sp1_safe = (s_c + 1).clamp_min(0)
            has_c = val_c.any(dim=-1, keepdim=True)

            sc_c = ((qc[t0:t1, None, :] * kc[s_c_safe]).sum(dim=-1) / float(copy_head.tau)).masked_fill(~val_c, -1e9)
            ac = torch.where(has_c, F.softmax(sc_c, dim=-1), torch.zeros_like(sc_c))
            v_copy = (ac[:, :, None] * E_emb[d_t[sp1_safe]]).sum(dim=1)

            sc_s = ((qs[t0:t1, None, :] * ks[s_c_safe]).sum(dim=-1) / float(sem_head.tau)).masked_fill(~val_c, -1e9)
            a_s = torch.where(has_c, F.softmax(sc_s, dim=-1), torch.zeros_like(sc_s))
            v_sem = (a_s[:, :, None] * z_prev[sp1_safe]).sum(dim=1)

            s_p = idx_i[:, None] - lags_0[None, :]
            val_p = s_p >= 0
            s_p_safe = s_p.clamp_min(0)
            sc_p = ((qp[t0:t1, None, :] * kp[s_p_safe]).sum(dim=-1) / float(pmi_head.tau)).masked_fill(~val_p, -1e9)
            a_p = F.softmax(sc_p, dim=-1)
            v_pmi = (a_p[:, :, None] * z_prev[s_p_safe]).sum(dim=1)
            u_b = torch.cat([lags_b, emas_b, v_copy, v_sem, v_pmi], dim=-1)
        else:
            u_b = torch.cat([lags_b, emas_b], dim=-1)

        r12_b = det_mm(u_b, R12_T, chunk_rows)
        u1, u2 = r12_b.split(d_expand, dim=1)
        phi_b = F.silu(u1) * u2
        Y_b = Y_all[t0:t1]
        sigma_xx.add_((phi_b.T @ phi_b).double())
        sigma_xy.add_((phi_b.T @ Y_b).double())

    return T


# ---------------------------------------------------------------------------
# DA-SAN Multi-Layer Backbone (Shared Across Depth L=1..3 & Readout Arms 1A/1B)
# ---------------------------------------------------------------------------

class DASANBackbone:
    """Forward-only multi-layer DA-SAN representation stack (Strictly Tier 0).

    Fits Layer 0 once, then layers 1..L sequentially with zero backprop and zero SGD.
    Because layers are strictly forward-only, prefix `layers[:k]` is identical for
    depth L = k whether we later add layers k+1..L or stop at k.
    """

    def __init__(self, cfg: DASANConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.layer0: Optional[Layer0State] = None
        self.tree: Optional[SpectralBinaryTree] = None
        self.E_emb: Optional[torch.Tensor] = None
        self.layers: list[DASANLayerParams] = []
        # Cached z states per depth (optional, cleared after fitting readouts)
        self._z_fit_by_depth: dict[int, list[np.ndarray]] = {}
        self._z_dev_by_depth: dict[int, list[np.ndarray]] = {}

    def fit_layer0(self, fit_docs: list[np.ndarray], vocab_size: int) -> None:
        configure_determinism(self.cfg.seed)
        self.layer0 = fit_layer0_sppmi(
            fit_docs=fit_docs,
            vocab_size=vocab_size,
            d_model=self.cfg.d_model,
            top_k_onehot=self.cfg.top_k_onehot,
            seed=self.cfg.seed,
        )
        self.tree = SpectralBinaryTree(
            embeddings=self.layer0.embeddings,
            counts=self.layer0.unigram_counts,
            target_depth=self.cfg.tree_target_depth,
        )
        self.E_emb = torch.from_numpy(self.layer0.embeddings).to(self.device)

    def set_shared_layer0(self, layer0: Layer0State, tree: SpectralBinaryTree) -> None:
        """Share an already-fitted Layer 0 + SpectralBinaryTree across ablations."""
        self.layer0 = layer0
        self.tree = tree
        self.E_emb = torch.from_numpy(layer0.embeddings).to(self.device)

    def fit_layers(
        self,
        fit_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
        keep_z_cache: bool = True,
        on_layer_ready: Optional[Any] = None,
    ) -> None:
        """Fit layers 1 .. cfg.n_layers sequentially (strictly forward-only Tier 0).

        Updates `z_fit` in-place per document so only ONE depth of `z_fit` is ever resident
        in CPU RAM (~15.4 GB on 64 MB splits instead of 46+ GB!). If `on_layer_ready` is
        provided, invokes `on_layer_ready(l_idx, z_fit, z_dev, cum_secs)` immediately after
        each layer finishes propagating, allowing streaming depth evaluation with `keep_z_cache=False`.
        """
        import time as _time
        if self.layer0 is None or self.tree is None or self.E_emb is None:
            self.fit_layer0(fit_docs, vocab_size)
        assert self.layer0 is not None and self.tree is not None and self.E_emb is not None

        cfg = self.cfg
        d = cfg.d_model
        D = cfg.d_expand
        n_blocks = cfg.n_lags + len(cfg.ema_gammas) + (3 if cfg.attention_on else 0)
        d_in = n_blocks * d
        d_Y = 3 * d + len(self.layer0.top_k_tokens) + self.tree.n_upper_targets

        top_k_map = np.full(vocab_size, -1, dtype=np.int32)
        for idx, tok in enumerate(self.layer0.top_k_tokens):
            top_k_map[int(tok)] = idx

        # Initial z^(0)_i = E[w_i] (single copy updated in-place across layers!)
        z_fit: list[np.ndarray] = [self.layer0.embeddings[doc] for doc in fit_docs]
        z_dev: list[np.ndarray] = [self.layer0.embeddings[doc] for doc in dev_docs]
        self.layers = []
        self._z_fit_by_depth = {}
        self._z_dev_by_depth = {}
        cum_fit_secs = 0.0

        for l_idx in range(1, cfg.n_layers + 1):
            t_layer0 = _time.perf_counter()
            # 1. Fit single-shot CCA bilinear attention heads (if enabled)
            if cfg.attention_on:
                copy_h, sem_h, pmi_h = _fit_cca_heads_for_layer(
                    fit_docs, dev_docs, z_fit, z_dev, self.layer0, cfg, self.device
                )
            else:
                copy_h = sem_h = pmi_h = None

            # 2. Deterministic seeded orthogonal gated-bilinear expansion matrices
            R1 = make_orthogonal_blocks(D, d_in, seed=cfg.seed + l_idx * 101 + 1, device=self.device)
            R2 = make_orthogonal_blocks(D, d_in, seed=cfg.seed + l_idx * 101 + 2, device=self.device)
            R1_T = R1.T.contiguous()
            R2_T = R2.T.contiguous()
            R12_T = torch.cat([R1_T, R2_T], dim=1).contiguous()
            del R1, R2

            # 3. Tiled float64 normal equations Sigma_XX (D, D) and Sigma_XY (D, d_Y) on fit_docs
            sigma_xx = torch.zeros((D, D), dtype=torch.float64, device=self.device)
            sigma_xy = torch.zeros((D, d_Y), dtype=torch.float64, device=self.device)
            n_fit_pairs = 0

            with torch.no_grad():
                for doc, z_doc in zip(fit_docs, z_fit):
                    if len(doc) < 2:
                        continue
                    z_t = torch.from_numpy(z_doc).to(self.device)
                    n_fit_pairs += _accumulate_layer_moments_doc(
                        doc, z_t, self.E_emb, self.layer0, self.tree, top_k_map,
                        cfg.ema_gammas, cfg.attention_on, cfg.l_ctx,
                        copy_h, sem_h, pmi_h, R12_T, D, cfg.det_chunk_rows,
                        sigma_xx, sigma_xy,
                    )

                # Stream dev_docs moments once to select Ridge lambda_l cleanly on dev_docs
                dev_xx = torch.zeros((D, D), dtype=torch.float64, device=self.device)
                dev_xy = torch.zeros((D, d_Y), dtype=torch.float64, device=self.device)
                n_dev_pairs = 0
                for doc, z_doc in zip(dev_docs, z_dev):
                    if len(doc) < 2:
                        continue
                    z_t = torch.from_numpy(z_doc).to(self.device)
                    n_dev_pairs += _accumulate_layer_moments_doc(
                        doc, z_t, self.E_emb, self.layer0, self.tree, top_k_map,
                        cfg.ema_gammas, cfg.attention_on, cfg.l_ctx,
                        copy_h, sem_h, pmi_h, R12_T, D, cfg.det_chunk_rows,
                        dev_xx, dev_xy,
                    )
                    if n_dev_pairs >= cfg.dev_tune_max_tokens:
                        break

                S_xx = sigma_xx / max(n_fit_pairs, 1)
                S_xy = sigma_xy / max(n_fit_pairs, 1)
                D_xx = dev_xx / max(n_dev_pairs, 1)
                D_xy = dev_xy / max(n_dev_pairs, 1)

                # Scale lambdas relative to average diagonal energy of S_xx
                diag_mean = float(torch.diagonal(S_xx).mean().item())
                base_scale = max(diag_mean, 1e-6)
                eye_D = torch.eye(D, dtype=torch.float64, device=self.device)

                best_loss = float("inf")
                best_lam = cfg.ridge_lambdas[0] * base_scale
                best_W: Optional[torch.Tensor] = None

                for lam_mult in cfg.ridge_lambdas:
                    lam = float(lam_mult) * base_scale
                    A = S_xx + lam * eye_D
                    L_chol = torch.linalg.cholesky(A)
                    W_cand = torch.cholesky_solve(S_xy, L_chol)
                    if n_dev_pairs > 0:
                        term1 = float((W_cand * (D_xx @ W_cand)).sum().item())
                        term2 = float((W_cand * D_xy).sum().item())
                        loss = term1 - 2.0 * term2
                    else:
                        loss = 0.0
                    if loss < best_loss:
                        best_loss = loss
                        best_lam = lam
                        best_W = W_cand

                assert best_W is not None
                M_rrr = best_W.T @ S_xy
                M_rrr = 0.5 * (M_rrr + M_rrr.T)
                evals, evecs = torch.linalg.eigh(M_rrr)
                desc = torch.argsort(evals, descending=True)
                take = min(d, d_Y)
                V_d = evecs[:, desc[:take]]
                V_d_np = _canonical_sign_np(V_d.cpu().numpy())
                V_d = torch.from_numpy(V_d_np).to(self.device, dtype=torch.float64)

                P_T64 = best_W @ V_d
                if take < d:
                    pad_p = torch.zeros((D, d - take), dtype=torch.float64, device=self.device)
                    P_T64 = torch.cat([P_T64, pad_p], dim=1)

                pred_energy = float((P_T64 * (S_xx @ P_T64)).sum().item()) / float(d)
                if pred_energy > 1e-12:
                    P_T64 = P_T64 / math.sqrt(pred_energy)
                P_T = P_T64.float().contiguous()

                del sigma_xx, sigma_xy, dev_xx, dev_xy, S_xx, S_xy, D_xx, D_xy, best_W, eye_D, R12_T

                layer_params = DASANLayerParams(
                    layer_idx=l_idx,
                    d_model=d,
                    d_expand=D,
                    l_ctx=cfg.l_ctx,
                    attention_on=cfg.attention_on,
                    ema_gammas=cfg.ema_gammas,
                    copy_head=copy_h,
                    sem_head=sem_h,
                    pmi_head=pmi_h,
                    R1_T=R1_T,
                    R2_T=R2_T,
                    P_T=P_T,
                    best_lambda=best_lam,
                )
                self.layers.append(layer_params)

                # Propagate fit_docs and dev_docs IN-PLACE (zero duplicate 15 GB z_fit copy!)
                if keep_z_cache:
                    z_fit = [
                        _forward_layer_doc(
                            torch.from_numpy(z_doc).to(self.device),
                            torch.from_numpy(doc.astype(np.int64)).to(self.device),
                            self.E_emb, layer_params, cfg.det_chunk_rows,
                        )[0].cpu().numpy()
                        for doc, z_doc in zip(fit_docs, z_fit)
                    ]
                    z_dev = [
                        _forward_layer_doc(
                            torch.from_numpy(z_doc).to(self.device),
                            torch.from_numpy(doc.astype(np.int64)).to(self.device),
                            self.E_emb, layer_params, cfg.det_chunk_rows,
                        )[0].cpu().numpy()
                        for doc, z_doc in zip(dev_docs, z_dev)
                    ]
                    self._z_fit_by_depth[l_idx] = z_fit
                    self._z_dev_by_depth[l_idx] = z_dev
                else:
                    for i_doc in range(len(fit_docs)):
                        z_t = torch.from_numpy(z_fit[i_doc]).to(self.device)
                        d_t = torch.from_numpy(fit_docs[i_doc].astype(np.int64)).to(self.device)
                        z_out, _ = _forward_layer_doc(z_t, d_t, self.E_emb, layer_params, cfg.det_chunk_rows)
                        z_fit[i_doc] = z_out.cpu().numpy()
                    for i_doc in range(len(dev_docs)):
                        z_t = torch.from_numpy(z_dev[i_doc]).to(self.device)
                        d_t = torch.from_numpy(dev_docs[i_doc].astype(np.int64)).to(self.device)
                        z_out, _ = _forward_layer_doc(z_t, d_t, self.E_emb, layer_params, cfg.det_chunk_rows)
                        z_dev[i_doc] = z_out.cpu().numpy()

            cum_fit_secs += _time.perf_counter() - t_layer0
            if on_layer_ready is not None:
                on_layer_ready(l_idx, z_fit, z_dev, cum_fit_secs)

    def clear_z_cache(self) -> None:
        self._z_fit_by_depth.clear()
        self._z_dev_by_depth.clear()

    def forward_doc(
        self, doc_tokens: np.ndarray, depth: int
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        """Run layers 0..depth on a single document.

        Returns:
          z_shifted: float32 (N, d) where row t is z^(depth)_{t-1} (row 0 is zeros <BOS>)
                     ready to predict w_t!
          copy_shifted: optional (copy_toks (N, L_ctx), copy_alpha (N, L_ctx)) where row t
                        corresponds to predicting w_t (rows 0 and 1 have alpha == 0).
        """
        assert self.layer0 is not None and self.E_emb is not None
        N = len(doc_tokens)
        d = self.cfg.d_model
        dev = self.device
        if N == 0:
            z_empty = torch.empty((0, d), dtype=torch.float32, device=dev)
            return z_empty, None

        d_t = torch.from_numpy(doc_tokens.astype(np.int64)).to(dev)
        z = self.E_emb[d_t]  # z^(0)_0 .. z^(0)_{N-1}
        copy_info: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        for idx in range(depth):
            need_copy = (idx == depth - 1) and self.layers[idx].attention_on
            z, c_info = _forward_layer_doc(
                z, d_t, self.E_emb, self.layers[idx], self.cfg.det_chunk_rows, return_copy_dist=need_copy
            )
            if need_copy:
                copy_info = c_info

        # Shift right by 1 so row t holds state z^(depth)_{t-1} predicting w_t!
        z_bos = torch.zeros((1, d), dtype=torch.float32, device=dev)
        z_shifted = torch.cat([z_bos, z[:-1]], dim=0)

        copy_shifted: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        if copy_info is not None:
            ct, ca = copy_info
            L_ctx = ct.shape[1]
            ct_bos = torch.zeros((1, L_ctx), dtype=torch.long, device=dev)
            ca_bos = torch.zeros((1, L_ctx), dtype=torch.float32, device=dev)
            copy_shifted = (torch.cat([ct_bos, ct[:-1]], dim=0), torch.cat([ca_bos, ca[:-1]], dim=0))
        return z_shifted, copy_shifted


# ---------------------------------------------------------------------------
# Pooled 1D PAVA Calibrator (Arm 1A — Strictly Tier 0)
# ---------------------------------------------------------------------------

def _pava_isotonic_bins(
    xs: np.ndarray, counts: np.ndarray, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact linear-time Pool Adjacent Violators Algorithm on sorted bins.

    Returns monotone block centers, total counts, and positive counts.
    """
    # Stack of [sum_x_weighted, count, pos_count]
    blocks: list[list[float]] = []
    for x, n, p in zip(xs, counts, pos):
        if n <= 0.0:
            continue
        blocks.append([float(x) * float(n), float(n), float(p)])
        while len(blocks) >= 2:
            r_prev = blocks[-2][2] / blocks[-2][1]
            r_curr = blocks[-1][2] / blocks[-1][1]
            if r_prev > r_curr:
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]
            else:
                break
    if not blocks:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    bx = np.array([b[0] / b[1] for b in blocks], dtype=np.float32)
    bn = np.array([b[1] for b in blocks], dtype=np.float32)
    bp = np.array([b[2] for b in blocks], dtype=np.float32)
    return bx, bn, bp


class PooledPAVACalibrator:
    """Pooled 1D PAVA stratified by (depth_bin x base_rate_bin) with Laplace smoothing."""

    def __init__(
        self,
        tree: SpectralBinaryTree,
        n_depth_bins: int = 5,
        n_rate_bins: int = 8,
        laplace: float = 4.0,
        eps: float = 1e-5,
        max_knots: int = 64,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.n_depth_bins = n_depth_bins
        self.n_rate_bins = n_rate_bins
        self.n_pools = n_depth_bins * n_rate_bins
        self.laplace = float(laplace)
        self.eps = float(eps)
        self.max_knots = max_knots
        self.device = device

        # Assign every internal node u in 0..V-2 to its pool id in 0..n_pools-1
        d_bin = np.minimum(
            n_depth_bins - 1,
            (tree.node_depth * n_depth_bins) // max(tree.max_depth, 1),
        )
        r_bin = np.minimum(
            n_rate_bins - 1,
            np.floor(np.clip(tree.node_base_rate, 0.0, 1.0 - 1e-9) * n_rate_bins).astype(np.int32),
        )
        self.node_pool_np = (d_bin * n_rate_bins + r_bin).astype(np.int64)
        self.node_base_np = tree.node_base_rate.astype(np.float32)

        self.node_pool_t = torch.from_numpy(self.node_pool_np).to(device)
        self.node_base_t = torch.from_numpy(self.node_base_np).to(device)

        # Compact vectorized lookup tables: shape (n_pools, max_knots)
        self.knots_x = torch.zeros((self.n_pools, max_knots), dtype=torch.float32, device=device)
        self.knots_pos = torch.zeros((self.n_pools, max_knots), dtype=torch.float32, device=device)
        self.knots_n = torch.zeros((self.n_pools, max_knots), dtype=torch.float32, device=device)
        self.pool_has_data = torch.zeros(self.n_pools, dtype=torch.bool, device=device)

    def fit(self, pool_scores: list[np.ndarray], pool_labels: list[np.ndarray]) -> None:
        """Fit pooled 1D PAVA curves strictly on dev_docs observations."""
        K = self.max_knots
        kx = np.zeros((self.n_pools, K), dtype=np.float32)
        kp = np.zeros((self.n_pools, K), dtype=np.float32)
        kn = np.zeros((self.n_pools, K), dtype=np.float32)
        has_data = np.zeros(self.n_pools, dtype=bool)

        for pid in range(self.n_pools):
            sc = pool_scores[pid]
            yb = pool_labels[pid]
            if len(sc) == 0:
                continue
            has_data[pid] = True
            # Quantile pre-binning into <= 256 bins before exact PAVA
            n_pre = min(256, max(8, len(sc) // 16))
            if len(sc) <= 256:
                order = np.argsort(sc, kind="mergesort")
                bx, bn, bp = _pava_isotonic_bins(
                    sc[order], np.ones(len(sc), dtype=np.float64), yb[order].astype(np.float64)
                )
            else:
                edges = np.quantile(sc, np.linspace(0.0, 1.0, n_pre + 1))
                edges = np.unique(edges)
                if len(edges) <= 1:
                    bx = np.array([float(sc.mean())], dtype=np.float32)
                    bn = np.array([float(len(sc))], dtype=np.float32)
                    bp = np.array([float(yb.sum())], dtype=np.float32)
                else:
                    b_idx = np.clip(np.searchsorted(edges[1:-1], sc, side="right"), 0, len(edges) - 2)
                    nb = len(edges) - 1
                    cnt = np.bincount(b_idx, minlength=nb).astype(np.float64)
                    sx = np.bincount(b_idx, weights=sc.astype(np.float64), minlength=nb)
                    sp_ = np.bincount(b_idx, weights=yb.astype(np.float64), minlength=nb)
                    valid = cnt > 0
                    bx, bn, bp = _pava_isotonic_bins(sx[valid] / cnt[valid], cnt[valid], sp_[valid])

            # Resample/pad monotone blocks cleanly to fixed K knots for vectorized GPU lookup
            m = len(bx)
            if m == 0:
                has_data[pid] = False
                continue
            if m <= K:
                kx[pid, :m] = bx
                kn[pid, :m] = bn
                kp[pid, :m] = bp
                # Repeat final knot to fill K slots cleanly (keeps x non-decreasing)
                if m < K:
                    kx[pid, m:] = bx[-1]
                    kn[pid, m:] = bn[-1]
                    kp[pid, m:] = bp[-1]
            else:
                pick = np.linspace(0, m - 1, K).round().astype(np.int64)
                kx[pid] = bx[pick]
                kn[pid] = bn[pick]
                kp[pid] = bp[pick]

        self.knots_x = torch.from_numpy(kx).to(self.device)
        self.knots_pos = torch.from_numpy(kp).to(self.device)
        self.knots_n = torch.from_numpy(kn).to(self.device)
        self.pool_has_data = torch.from_numpy(has_data).to(self.device)

        # Pre-gather per-node tables? No, 16383 * 64 * 4B = 4 MB, super fast and avoids indirect gather!
        self._node_kx = self.knots_x[self.node_pool_t].contiguous()         # (U, K)
        self._node_kp = self.knots_pos[self.node_pool_t].contiguous()       # (U, K)
        self._node_kn = self.knots_n[self.node_pool_t].contiguous()         # (U, K)
        self._node_has = self.pool_has_data[self.node_pool_t].contiguous()  # (U,)

    def transform(self, raw_scores: torch.Tensor) -> torch.Tensor:
        """Calibrate raw Ridge scores (B, U) -> probabilities (B, U) in [eps, 1-eps].

        Applies monotone linear interpolation over the pool's PAVA knots plus per-node
        Laplace smoothing `(pos + 4.0 * base_u) / (n + 4.0)` and `[1e-5, 1-1e-5]` clamp.
        """
        # raw_scores: (B, U); _node_kx: (U, K) -> transpose to (U, B) for searchsorted
        B, U = raw_scores.shape
        K = self.max_knots
        sc_ub = raw_scores.T.contiguous()  # (U, B)
        # Deterministic binary search along each node's sorted knot grid
        idx_hi = torch.searchsorted(self._node_kx, sc_ub, right=False).clamp(0, K - 1)
        idx_lo = (idx_hi - 1).clamp(0, K - 1)

        x_lo = torch.gather(self._node_kx, 1, idx_lo)
        x_hi = torch.gather(self._node_kx, 1, idx_hi)
        p_lo = torch.gather(self._node_kp, 1, idx_lo)
        p_hi = torch.gather(self._node_kp, 1, idx_hi)
        n_lo = torch.gather(self._node_kn, 1, idx_lo)
        n_hi = torch.gather(self._node_kn, 1, idx_hi)

        dx = x_hi - x_lo
        t = torch.where(dx > 1e-12, ((sc_ub - x_lo) / dx.clamp_min(1e-12)).clamp(0.0, 1.0), torch.zeros_like(dx))

        # Per-knot Laplace-smoothed probability using exact node base_u
        base_u = self.node_base_t[:, None]  # (U, 1)
        prob_lo = (p_lo + self.laplace * base_u) / (n_lo + self.laplace)
        prob_hi = (p_hi + self.laplace * base_u) / (n_hi + self.laplace)
        prob_ub = prob_lo + t * (prob_hi - prob_lo)

        # Fallback to base_u for any empty pool
        prob_ub = torch.where(self._node_has[:, None], prob_ub, base_u.expand(U, B))
        return prob_ub.T.clamp(self.eps, 1.0 - self.eps)


# ---------------------------------------------------------------------------
# Binary Tree Readouts: Arm 1A (Strictly Tier 0) & Arm 1B (Tier 1 Newton-IRLS)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _scatter_doc_to_leaf_sorted(
    doc: np.ndarray,
    z_doc: np.ndarray,
    tok_to_leaf: np.ndarray,
    cursor: np.ndarray,
    X_sorted: np.ndarray,
) -> None:
    """Scatter one document's shifted features [z_{t-1}, 1.0] directly into leaf-sorted X_sorted."""
    n = len(doc)
    d = z_doc.shape[1]
    for t in range(n):
        leaf = tok_to_leaf[doc[t]]
        dst = cursor[leaf]
        cursor[leaf] = dst + 1
        if t == 0:
            for j in range(d):
                X_sorted[dst, j] = np.float32(0.0)
        else:
            for j in range(d):
                X_sorted[dst, j] = z_doc[t - 1, j]
        X_sorted[dst, d] = np.float32(1.0)


def build_presorted_features_direct(
    docs: list[np.ndarray],
    z_list: list[np.ndarray],
    tree: SpectralBinaryTree,
    d_model: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build leaf-sorted (X_sorted, leaf_offs) directly from (docs, z_list) in ONE allocation.

    Eliminates holding both X_fit (15.4 GB) and X_sorted (15.4 GB) simultaneously, and is
    shared verbatim across both TreeReadoutTier0 and TreeReadoutTier1!
    """
    V = tree.vocab_size
    tok_to_leaf = tree.tok_to_leaf
    leaf_counts = np.zeros(V, dtype=np.int64)
    for doc in docs:
        if len(doc) > 0:
            leaves = tok_to_leaf[doc]
            leaf_counts += np.bincount(leaves, minlength=V)
    leaf_offs = np.zeros(V + 1, dtype=np.int64)
    np.cumsum(leaf_counts, out=leaf_offs[1:])
    n_tot = int(leaf_offs[V])

    X_sorted = np.empty((n_tot, d_model + 1), dtype=np.float32)
    cursor = leaf_offs[:-1].copy()
    for doc, z_doc in zip(docs, z_list):
        if len(doc) == 0:
            continue
        _scatter_doc_to_leaf_sorted(
            np.ascontiguousarray(doc, dtype=np.int32),
            np.ascontiguousarray(z_doc, dtype=np.float32),
            tok_to_leaf,
            cursor,
            X_sorted,
        )
    return X_sorted, leaf_offs


def _collect_shifted_features_and_targets(
    docs: list[np.ndarray], z_list: list[np.ndarray], d_model: int
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble aligned (X_all, y_all) where row k has x = [z_{t-1}, 1.0] predicting y = w_t.

    Includes t = 0 (BOS: z_{-1} = 0 predicting w_0) for every document!
    """
    n_tot = sum(len(doc) for doc in docs)
    X = np.empty((n_tot, d_model + 1), dtype=np.float32)
    y = np.empty(n_tot, dtype=np.int32)
    off = 0
    for doc, z_doc in zip(docs, z_list):
        n = len(doc)
        if n == 0:
            continue
        X[off, :d_model] = 0.0
        if n > 1:
            X[off + 1 : off + n, :d_model] = z_doc[:-1]
        X[off : off + n, d_model] = 1.0
        y[off : off + n] = doc
        off += n
    return X, y


class TreeReadoutTier0:
    """Arm 1A (Strictly Tier 0): Per-node closed-form Ridge + Pooled 1D PAVA on dev_docs."""

    def __init__(self, tree: SpectralBinaryTree, cfg: DASANConfig) -> None:
        self.tree = tree
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.W_T: Optional[torch.Tensor] = None  # float32 (d+1, V-1)
        self.calibrator: Optional[PooledPAVACalibrator] = None
        self.best_lambda: float = cfg.tree_ridge_lambdas[0]

    def fit(
        self,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> None:
        """Sort X_fit by leaf_id and delegate to `fit_presorted`."""
        V = self.tree.vocab_size
        leaves_fit = self.tree.tok_to_leaf[y_fit]
        order = np.argsort(leaves_fit, kind="mergesort")
        X_sorted = np.ascontiguousarray(X_fit[order])
        leaf_counts = np.bincount(leaves_fit, minlength=V)
        leaf_offs = np.zeros(V + 1, dtype=np.int64)
        np.cumsum(leaf_counts, out=leaf_offs[1:])
        self.fit_presorted(X_sorted, leaf_offs, X_dev, y_dev)

    def fit_presorted(
        self,
        X_sorted: np.ndarray,
        leaf_offs: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> None:
        """Bottom-up subtree closed-form Ridge (S_parent = S_L + S_R) + dev PAVA fit."""
        tree = self.tree
        cfg = self.cfg
        dev = self.device
        U = tree.n_internal
        F_dim = X_sorted.shape[1]

        # Global mean and second moment (float64) for shrinkage LDA prior
        n_fit_tot = int(X_sorted.shape[0])
        N_tot = max(n_fit_tot, 1)
        S_global = np.zeros((F_dim, F_dim), dtype=np.float64)
        mu_global = np.zeros(F_dim, dtype=np.float64)
        chunk = 65_536
        for s in range(0, n_fit_tot, chunk):
            Xb = X_sorted[s : s + chunk].astype(np.float64)
            S_global += Xb.T @ Xb
            mu_global += Xb.sum(axis=0)
        S_global /= float(N_tot)
        mu_global /= float(N_tot)

        S_glob_t = torch.from_numpy(S_global).to(dev, dtype=torch.float64)
        mu_glob_t = torch.from_numpy(mu_global).to(dev, dtype=torch.float64)
        I_nobias = torch.eye(F_dim, dtype=torch.float64, device=dev)
        I_nobias[F_dim - 1, F_dim - 1] = 1e-6

        lambdas = cfg.tree_ridge_lambdas
        alpha_shrink = float(cfg.tree_ridge_shrink)
        W_cands = [np.zeros((U, F_dim), dtype=np.float32) for _ in lambdas]

        # Batch ready node Cholesky solves in groups of 128 for GPU throughput (~0.5s for 16383 nodes!)
        solve_batch_sz = 128 if dev.type == "cuda" else 32
        pending_u: list[int] = []
        pending_G: list[torch.Tensor] = []
        pending_r: list[torch.Tensor] = []

        def _flush_solves() -> None:
            if not pending_u:
                return
            G_stk = torch.stack(pending_G, dim=0)            # (B, F, F)
            r_stk = torch.stack(pending_r, dim=0)[:, :, None]  # (B, F, 1)
            for c_idx, lam in enumerate(lambdas):
                G_reg = G_stk + float(lam) * I_nobias[None, :, :]
                L = torch.linalg.cholesky(G_reg)
                w_sol = torch.cholesky_solve(r_stk, L).squeeze(2).float().cpu().numpy()
                for j, uid in enumerate(pending_u):
                    W_cands[c_idx][uid] = w_sol[j]
            pending_u.clear()
            pending_G.clear()
            pending_r.clear()

        def _queue_node_solve(
            u: int, S_u: torch.Tensor, sum_x_R: torch.Tensor, N_u: int, N_R: int
        ) -> None:
            base_u = (float(N_R) + 0.5) / (float(N_u) + 1.0)
            rhs = sum_x_R + alpha_shrink * base_u * mu_glob_t
            G_base = S_u + alpha_shrink * S_glob_t
            pending_u.append(u)
            pending_G.append(G_base)
            pending_r.append(rhs)
            if len(pending_u) >= solve_batch_sz:
                _flush_solves()

        def _compute_leaf_stats(leaf_id: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            lo = int(leaf_offs[leaf_id])
            hi = int(leaf_offs[leaf_id + 1])
            cnt = hi - lo
            if cnt == 0:
                return (
                    torch.zeros((F_dim, F_dim), dtype=torch.float64, device=dev),
                    torch.zeros(F_dim, dtype=torch.float64, device=dev),
                    0,
                )
            if cnt <= 65_536:
                Xb = torch.from_numpy(X_sorted[lo:hi]).to(dev, dtype=torch.float64)
                return Xb.T @ Xb, Xb.sum(dim=0), cnt
            S_acc = torch.zeros((F_dim, F_dim), dtype=torch.float64, device=dev)
            sx_acc = torch.zeros(F_dim, dtype=torch.float64, device=dev)
            for cs in range(lo, hi, 65_536):
                ce = min(cs + 65_536, hi)
                Xb = torch.from_numpy(X_sorted[cs:ce]).to(dev, dtype=torch.float64)
                S_acc.addmm_(Xb.T, Xb)
                sx_acc = sx_acc + Xb.sum(dim=0)
            return S_acc, sx_acc, cnt

        # Iterative post-order traversal over the tree, freeing child S matrices immediately!
        # Peak number of live (F_dim, F_dim) matrices is O(tree_depth) = 14 (~7 MB total!!).
        with torch.no_grad():
            stack: list[tuple[int, int]] = [(0, 0)]  # (node_id, state: 0=enter, 1=combine)
            results: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
            while stack:
                u, state = stack.pop()
                if state == 0:
                    stack.append((u, 1))
                    lc = int(tree.node_left[u])
                    rc = int(tree.node_right[u])
                    if rc >= 0:
                        stack.append((rc, 0))
                    if lc >= 0:
                        stack.append((lc, 0))
                else:
                    lc = int(tree.node_left[u])
                    rc = int(tree.node_right[u])
                    if lc < 0:
                        S_L, sx_L, N_L = _compute_leaf_stats(-(lc + 1))
                    else:
                        S_L, sx_L, N_L = results.pop(lc)
                    if rc < 0:
                        S_R, sx_R, N_R = _compute_leaf_stats(-(rc + 1))
                    else:
                        S_R, sx_R, N_R = results.pop(rc)
                    S_u = S_L + S_R
                    sx_u = sx_L + sx_R
                    N_u = N_L + N_R
                    _queue_node_solve(u, S_u, sx_R, N_u, N_R)
                    results[u] = (S_u, sx_u, N_u)
            _flush_solves()
            results.clear()

        # Select best lambda_tree strictly on dev_docs (evaluating pooled PAVA dev NLL!)
        n_dev_use = min(len(y_dev), cfg.dev_tune_max_tokens)
        X_dv = X_dev[:n_dev_use]
        y_dv = y_dev[:n_dev_use]

        best_nll = float("inf")
        best_idx = 0
        best_cal: Optional[PooledPAVACalibrator] = None

        for c_idx, W_np in enumerate(W_cands):
            cal, dev_nll = self._fit_pava_and_score_dev(W_np, X_dv, y_dv)
            if dev_nll < best_nll:
                best_nll = dev_nll
                best_idx = c_idx
                best_cal = cal

        assert best_cal is not None
        self.best_lambda = float(lambdas[best_idx])
        self.W_T = torch.from_numpy(W_cands[best_idx].T.copy()).to(dev, dtype=torch.float32).contiguous()
        self.calibrator = best_cal

    def _fit_pava_and_score_dev(
        self, W_np: np.ndarray, X_dv: np.ndarray, y_dv: np.ndarray
    ) -> tuple[PooledPAVACalibrator, float]:
        """Collect dev_docs visited-node scores, fit pooled 1D PAVA, return (cal, dev_nll)."""
        tree = self.tree
        cfg = self.cfg
        cal = PooledPAVACalibrator(
            tree=tree,
            n_depth_bins=cfg.pava_depth_bins,
            n_rate_bins=cfg.pava_rate_bins,
            laplace=cfg.pava_laplace,
            eps=cfg.pava_eps,
            max_knots=cfg.pava_max_knots,
            device=self.device,
        )
        if len(y_dv) == 0:
            cal.fit([np.zeros(0, dtype=np.float32)] * cal.n_pools, [np.zeros(0, dtype=np.int8)] * cal.n_pools)
            return cal, 0.0

        # Compute raw scores ONLY along each dev token's visited path (fast O(N_dev * H * d))!
        W_t = torch.from_numpy(W_np).to(self.device, dtype=torch.float32)  # (U, F)
        pool_sc_chunks: list[list[np.ndarray]] = [[] for _ in range(cal.n_pools)]
        pool_lb_chunks: list[list[np.ndarray]] = [[] for _ in range(cal.n_pools)]

        pn_all = tree.path_nodes[y_dv]  # (N_dev, H)
        pd_all = tree.path_dirs[y_dv]   # (N_dev, H)
        pm_all = tree.path_mask[y_dv]   # (N_dev, H)

        chunk = 4096
        raw_path_scores = np.empty(pn_all.shape, dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(y_dv), chunk):
                e = min(s + chunk, len(y_dv))
                Xb = torch.from_numpy(X_dv[s:e]).to(self.device, dtype=torch.float32)  # (b, F)
                pnb = torch.from_numpy(pn_all[s:e].astype(np.int64)).to(self.device)   # (b, H)
                # Gather node weights (b, H, F) and dot with Xb (b, 1, F)
                Wb = W_t[pnb]
                sc_b = (Wb * Xb[:, None, :]).sum(dim=-1).cpu().numpy()
                raw_path_scores[s:e] = sc_b

        # Bin observations into the 40 (depth_bin x base_rate_bin) pools
        flat_mask = pm_all.ravel()
        flat_nodes = pn_all.ravel()[flat_mask]
        flat_scores = raw_path_scores.ravel()[flat_mask]
        flat_labels = pd_all.ravel()[flat_mask]
        flat_pools = cal.node_pool_np[flat_nodes]

        for pid in range(cal.n_pools):
            sel = flat_pools == pid
            if np.any(sel):
                pool_sc_chunks[pid].append(flat_scores[sel])
                pool_lb_chunks[pid].append(flat_labels[sel])

        p_sc = [np.concatenate(c) if c else np.zeros(0, dtype=np.float32) for c in pool_sc_chunks]
        p_lb = [np.concatenate(c) if c else np.zeros(0, dtype=np.int8) for c in pool_lb_chunks]
        cal.fit(p_sc, p_lb)

        # Evaluate calibrated dev NLL on the exact path predictions (sum of log p along path = exact -log P(w))
        tot_nll = 0.0
        with torch.no_grad():
            for s in range(0, len(y_dv), 2048):
                e = min(s + 2048, len(y_dv))
                Xb = torch.from_numpy(X_dv[s:e]).to(self.device, dtype=torch.float32)
                raw_all = det_mm(Xb, W_t.T, cfg.det_chunk_rows)  # (b, U)
                p_u = cal.transform(raw_all)                      # (b, U)
                pnb = torch.from_numpy(pn_all[s:e].astype(np.int64)).to(self.device)
                pdb = torch.from_numpy(pd_all[s:e].astype(np.float32)).to(self.device)
                pmb = torch.from_numpy(pm_all[s:e].astype(np.float32)).to(self.device)
                gp = torch.gather(p_u, 1, pnb)
                p_branch = pdb * gp + (1.0 - pdb) * (1.0 - gp)
                tot_nll += float((-(torch.log(p_branch.clamp_min(1e-12)) * pmb)).sum().item())
        return cal, tot_nll / max(len(y_dv), 1)

    def predict_probs(self, X: torch.Tensor) -> torch.Tensor:
        """Predict exact normalized (B, V) vocab probabilities from X = [z, 1.0] (fp32)."""
        assert self.W_T is not None and self.calibrator is not None
        raw = det_mm(X, self.W_T, self.cfg.det_chunk_rows)
        p_u = self.calibrator.transform(raw)
        return self.tree.node_probs_to_vocab_probs(p_u)


class TreeReadoutTier1:
    """Arm 1B (Tier 1): Exact damped Newton-IRLS Hierarchical Softmax on frozen z^(L).

    Derivative-based strictly convex single-layer readout (zero backprop, zero hidden
    layers, zero SGD). Runs on the IDENTICAL binary tree and frozen features as Arm 1A.
    """

    def __init__(self, tree: SpectralBinaryTree, cfg: DASANConfig) -> None:
        self.tree = tree
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.W_T: Optional[torch.Tensor] = None  # float32 (d+1, V-1)
        self.best_lambda: float = cfg.irls_lambdas[0]

    def _fit_single_node_newton(
        self,
        X_sorted: np.ndarray,
        X_gpu: Optional[torch.Tensor],
        lo: int,
        mid: int,
        hi: int,
        lam: float,
        n_steps: int,
        I_nobias: torch.Tensor,
        w_pen_mask: torch.Tensor,
    ) -> np.ndarray:
        """Exact damped Newton-IRLS for one binary tree node covering [lo, hi) with right=[mid, hi)."""
        dev = self.device
        F_dim = X_sorted.shape[1]
        n_u = hi - lo
        n_r = hi - mid
        base_u = min(max((float(n_r) + 0.5) / (float(n_u) + 1.0), 1e-4), 1.0 - 1e-4)
        init_bias = math.log(base_u / (1.0 - base_u))

        w = torch.zeros(F_dim, dtype=torch.float64, device=dev)
        w[F_dim - 1] = init_bias
        if n_u == 0 or n_r == 0 or n_r == n_u:
            return w.float().cpu().numpy()

        # Small/medium node: load once onto device and run all Newton steps in-place
        if n_u <= 65_536:
            if X_gpu is not None:
                Xu32 = X_gpu[lo:hi]
            else:
                Xu32 = torch.from_numpy(X_sorted[lo:hi]).to(dev, dtype=torch.float32)
            yu32 = torch.zeros(n_u, dtype=torch.float32, device=dev)
            yu32[mid - lo :] = 1.0

            def _obj(w_vec: torch.Tensor) -> float:
                eta = Xu32 @ w_vec.float()
                nll = (F.softplus(eta) - yu32 * eta).double().sum()
                reg = 0.5 * lam * ((w_vec * w_pen_mask) ** 2).sum()
                return float((nll + reg).item())

            cur_obj = _obj(w)
            for _ in range(n_steps):
                eta = Xu32 @ w.float()
                p = torch.sigmoid(eta)
                r = (p * (1.0 - p)).clamp_min(1e-6)
                g = (Xu32.T @ (p - yu32)).double() + lam * (w * w_pen_mask)
                H = ((Xu32 * r[:, None]).T @ Xu32).double() + lam * I_nobias
                L = torch.linalg.cholesky(H)
                step = torch.cholesky_solve(g[:, None], L).squeeze(1)
                if float(step.abs().max().item()) < 1e-6:
                    break
                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    w_try = w - alpha * step
                    new_obj = _obj(w_try)
                    if new_obj <= cur_obj + 1e-9:
                        w = w_try
                        cur_obj = new_obj
                        accepted = True
                        break
                if not accepted:
                    break
            return w.float().cpu().numpy()

        # Huge top-level node: chunked streaming Newton-IRLS over contiguous slice [lo, hi)
        chunk = 65_536

        def _stream_obj(w_vec: torch.Tensor) -> float:
            w32 = w_vec.float()
            tot = 0.5 * lam * float(((w_vec * w_pen_mask) ** 2).sum().item())
            for s in range(lo, hi, chunk):
                e = min(s + chunk, hi)
                Xb = X_gpu[s:e] if X_gpu is not None else torch.from_numpy(X_sorted[s:e]).to(dev, dtype=torch.float32)
                yb = torch.zeros(e - s, dtype=torch.float32, device=dev)
                if e > mid:
                    yb[max(0, mid - s) :] = 1.0
                eta = Xb @ w32
                tot += float((F.softplus(eta) - yb * eta).double().sum().item())
            return tot

        cur_obj: Optional[float] = None
        for _ in range(n_steps):
            w32 = w.float()
            g = lam * (w * w_pen_mask)
            H = lam * I_nobias
            pass_obj = 0.5 * lam * float(((w * w_pen_mask) ** 2).sum().item())
            for s in range(lo, hi, chunk):
                e = min(s + chunk, hi)
                Xb = X_gpu[s:e] if X_gpu is not None else torch.from_numpy(X_sorted[s:e]).to(dev, dtype=torch.float32)
                yb = torch.zeros(e - s, dtype=torch.float32, device=dev)
                if e > mid:
                    yb[max(0, mid - s) :] = 1.0
                eta = Xb @ w32
                if cur_obj is None:
                    pass_obj += float((F.softplus(eta) - yb * eta).double().sum().item())
                p = torch.sigmoid(eta)
                r = (p * (1.0 - p)).clamp_min(1e-6)
                g = g + (Xb.T @ (p - yb)).double()
                H = H + ((Xb * r[:, None]).T @ Xb).double()
            if cur_obj is None:
                cur_obj = pass_obj
            L = torch.linalg.cholesky(H)
            step = torch.cholesky_solve(g[:, None], L).squeeze(1)
            if float(step.abs().max().item()) < 1e-6:
                break
            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.125):
                w_try = w - alpha * step
                new_obj = _stream_obj(w_try)
                if new_obj <= cur_obj + 1e-9:
                    w = w_try
                    cur_obj = new_obj
                    accepted = True
                    break
            if not accepted:
                break
        return w.float().cpu().numpy()

    def fit(
        self,
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> None:
        V = self.tree.vocab_size
        leaves_fit = self.tree.tok_to_leaf[y_fit]
        order_fit = np.argsort(leaves_fit, kind="mergesort")
        X_sorted = np.ascontiguousarray(X_fit[order_fit])
        leaf_counts = np.bincount(leaves_fit, minlength=V)
        leaf_offs = np.zeros(V + 1, dtype=np.int64)
        np.cumsum(leaf_counts, out=leaf_offs[1:])
        self.fit_presorted(X_sorted, leaf_offs, X_dev, y_dev)

    def fit_presorted(
        self,
        X_sorted: np.ndarray,
        leaf_offs: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> None:
        tree = self.tree
        cfg = self.cfg
        dev = self.device
        U = tree.n_internal
        V = tree.vocab_size
        F_dim = X_sorted.shape[1]

        # Pin full X_sorted directly in GPU VRAM if device is CUDA and ample headroom exists
        X_gpu: Optional[torch.Tensor] = None
        if dev.type == "cuda":
            need_bytes = int(X_sorted.nbytes)
            free_mem, _ = torch.cuda.mem_get_info(dev)
            if need_bytes < int(free_mem * 0.55):
                X_gpu = torch.from_numpy(X_sorted).to(dev, dtype=torch.float32)

        # Sort dev indices once by leaf_id for fast stratified lambda selection
        n_dev_use = min(len(y_dev), cfg.dev_tune_max_tokens)
        X_dv = X_dev[:n_dev_use]
        y_dv = y_dev[:n_dev_use]
        leaves_dev = tree.tok_to_leaf[y_dv]
        order_dev = np.argsort(leaves_dev, kind="mergesort")
        X_dev_sorted = np.ascontiguousarray(X_dv[order_dev])
        dev_counts = np.bincount(leaves_dev, minlength=V)
        dev_offs = np.zeros(V + 1, dtype=np.int64)
        np.cumsum(dev_counts, out=dev_offs[1:])

        I_nobias = torch.eye(F_dim, dtype=torch.float64, device=dev)
        I_nobias[F_dim - 1, F_dim - 1] = 1e-6
        w_pen_mask = torch.ones(F_dim, dtype=torch.float64, device=dev)
        w_pen_mask[F_dim - 1] = 0.0

        # Pick stratified probe nodes across all depths to tune lambda_1b on dev_docs quickly
        probe_nodes: list[int] = []
        rng = np.random.default_rng(cfg.seed + 999)
        for d_lvl in range(tree.max_depth):
            nodes_d = tree.depth_nodes[d_lvl]
            active_d = [
                int(u) for u in nodes_d
                if dev_offs[tree.node_leaf_hi[u]] > dev_offs[tree.node_leaf_lo[u]]
            ]
            if len(active_d) <= 16:
                probe_nodes.extend(active_d)
            else:
                pick = rng.choice(active_d, size=16, replace=False)
                probe_nodes.extend(int(u) for u in sorted(pick))

        with torch.no_grad():
            best_lam = float(cfg.irls_lambdas[0])
            if probe_nodes and len(cfg.irls_lambdas) > 1:
                best_probe_nll = float("inf")
                for lam in cfg.irls_lambdas:
                    tot_nll = 0.0
                    tot_cnt = 0
                    for u in probe_nodes:
                        lo = int(leaf_offs[tree.node_leaf_lo[u]])
                        mid = int(leaf_offs[tree.node_leaf_mid[u]])
                        hi = int(leaf_offs[tree.node_leaf_hi[u]])
                        w_u = self._fit_single_node_newton(
                            X_sorted, X_gpu, lo, mid, hi, float(lam), cfg.irls_steps, I_nobias, w_pen_mask
                        )
                        d_lo = int(dev_offs[tree.node_leaf_lo[u]])
                        d_mid = int(dev_offs[tree.node_leaf_mid[u]])
                        d_hi = int(dev_offs[tree.node_leaf_hi[u]])
                        if d_hi > d_lo:
                            Xd = torch.from_numpy(X_dev_sorted[d_lo:d_hi]).to(dev, dtype=torch.float32)
                            yd = torch.zeros(d_hi - d_lo, dtype=torch.float32, device=dev)
                            yd[d_mid - d_lo :] = 1.0
                            wt = torch.from_numpy(w_u).to(dev, dtype=torch.float32)
                            eta = Xd @ wt
                            tot_nll += float((F.softplus(eta) - yd * eta).sum().item())
                            tot_cnt += (d_hi - d_lo)
                    score = tot_nll / max(tot_cnt, 1)
                    if score < best_probe_nll:
                        best_probe_nll = score
                        best_lam = float(lam)
            self.best_lambda = best_lam

            # Fit all U = V - 1 internal nodes at the winning lambda_1b
            W_all = np.zeros((U, F_dim), dtype=np.float32)
            for u in range(U):
                lo = int(leaf_offs[tree.node_leaf_lo[u]])
                mid = int(leaf_offs[tree.node_leaf_mid[u]])
                hi = int(leaf_offs[tree.node_leaf_hi[u]])
                W_all[u] = self._fit_single_node_newton(
                    X_sorted, X_gpu, lo, mid, hi, best_lam, cfg.irls_steps, I_nobias, w_pen_mask
                )
            del X_gpu
            self.W_T = torch.from_numpy(W_all.T.copy()).to(dev, dtype=torch.float32).contiguous()

    def predict_probs(self, X: torch.Tensor) -> torch.Tensor:
        """Predict exact normalized (B, V) vocab probabilities via sigmoid tree readout (fp32)."""
        assert self.W_T is not None
        logits = det_mm(X, self.W_T, self.cfg.det_chunk_rows)
        if use_f64_inference(logits.device):
            U = logits.shape[1]
            pad_u = (-U) % 8
            l64 = logits.double()
            if pad_u:
                l64 = F.pad(l64, (0, pad_u), value=0.0)
            p_u = torch.sigmoid(l64)[:, :U].clamp(1e-6, 1.0 - 1e-6).float()
        else:
            p_u = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        return self.tree.node_probs_to_vocab_probs(p_u)


# ---------------------------------------------------------------------------
# Log-Linear + Sparse-Copy Blend Weights (Tuned Strictly on dev_docs)
# ---------------------------------------------------------------------------

@dataclass
class BlendWeights:
    w_tree: float = 1.0
    w_kn5: float = 0.0
    w_copy_log: float = 0.0
    mix_copy: float = 0.0
    eps_copy: float = 1e-3


def _scatter_copy_probs_det(
    copy_toks: torch.Tensor,
    copy_alpha: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """100% deterministic sparse p_copy (B, V) accumulation with zero atomicAdd races.

    Iterates k = 0 .. L_ctx - 1 in exact fixed order; for fixed k, every batch row b is
    distinct so indexing `(row_idx, copy_toks[:, k])` has zero collisions on CPU or CUDA.
    """
    B, W = copy_toks.shape
    dev = copy_alpha.device
    p_copy = torch.zeros((B, vocab_size), dtype=torch.float32, device=dev)
    if B == 0 or W == 0:
        return p_copy
    row_idx = torch.arange(B, device=dev)
    for k in range(W):
        p_copy[row_idx, copy_toks[:, k]] += copy_alpha[:, k]
    return p_copy


def _blend_distributions(
    p_tree: torch.Tensor,
    p_copy: Optional[torch.Tensor],
    p_kn5: Optional[torch.Tensor],
    weights: BlendWeights,
) -> torch.Tensor:
    """Combine dense p_tree, optional p_kn5, and optional sparse p_copy into exact probs.

    Uses float64 on CPU (0-ULP AVX2 parity) and strict deterministic float32 on CUDA.
    """
    use_f64 = use_f64_inference(p_tree.device)
    if use_f64:
        log_p = weights.w_tree * torch.log(p_tree.double().clamp_min(1e-12))
        if p_kn5 is not None and weights.w_kn5 != 0.0:
            log_p = log_p + weights.w_kn5 * torch.log(p_kn5.double().clamp_min(1e-12))
        if p_copy is not None and weights.w_copy_log != 0.0:
            log_p = log_p + weights.w_copy_log * torch.log(p_copy.double() + weights.eps_copy)
        p_dense = F.softmax(log_p, dim=-1)
        if p_copy is not None and weights.mix_copy > 0.0:
            pc64 = p_copy.double()
            has_copy = pc64.sum(dim=-1, keepdim=True) > 0.5
            p_lin = (1.0 - weights.mix_copy) * p_dense + weights.mix_copy * pc64
            p_out = torch.where(has_copy, p_lin, p_dense)
        else:
            p_out = p_dense
        p_out = p_out / p_out.sum(dim=-1, keepdim=True).clamp_min(1e-15)
        return p_out.float()

    log_p = weights.w_tree * torch.log(p_tree.clamp_min(1e-12))
    if p_kn5 is not None and weights.w_kn5 != 0.0:
        log_p = log_p + weights.w_kn5 * torch.log(p_kn5.clamp_min(1e-12))
    if p_copy is not None and weights.w_copy_log != 0.0:
        log_p = log_p + weights.w_copy_log * torch.log(p_copy + weights.eps_copy)
    p_dense = F.softmax(log_p, dim=-1)
    if p_copy is not None and weights.mix_copy > 0.0:
        has_copy = p_copy.sum(dim=-1, keepdim=True) > 0.5
        p_lin = (1.0 - weights.mix_copy) * p_dense + weights.mix_copy * p_copy
        p_out = torch.where(has_copy, p_lin, p_dense)
    else:
        p_out = p_dense
    return p_out / p_out.sum(dim=-1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Unified Predictor: DASANPredictor (Implements Contract Predictor Protocol)
# ---------------------------------------------------------------------------

class DASANPredictor:
    """DA-SAN Predictor implementing the exact Abacus v2 `Predictor` protocol.

    Supports both:
      - Standalone `fit(train_docs, dev_docs, vocab_size)` (fits backbone + readout + blend)
      - Pre-fitted construction `from_components(...)` so `run_step1.py` can share one
        frozen backbone across Arm 1A (Tier 0), Arm 1B (Tier 1), standalone, and blended!
    """

    def __init__(
        self,
        cfg: Optional[DASANConfig] = None,
        *,
        readout_tier: str = "tier0",
        kn5_predictor: Optional[Any] = None,
        name: Optional[str] = None,
        depth: Optional[int] = None,
    ) -> None:
        if readout_tier not in ("tier0", "tier1"):
            raise ValueError(f"readout_tier must be 'tier0' or 'tier1', got {readout_tier!r}")
        self.cfg = cfg if cfg is not None else DASANConfig.smoke()
        self.tier = readout_tier
        self.depth = depth if depth is not None else self.cfg.n_layers
        self.kn5 = kn5_predictor
        blend_tag = "blended" if kn5_predictor is not None else "standalone"
        attn_tag = "attn1" if self.cfg.attention_on else "attn0"
        arm_tag = "1a" if readout_tier == "tier0" else "1b"
        self.name = name or f"dasan_L{self.depth}_{attn_tag}_{arm_tag}_{blend_tag}"
        self.device = torch.device(self.cfg.device)

        self.backbone: Optional[DASANBackbone] = None
        self.readout: Optional[TreeReadoutTier0 | TreeReadoutTier1] = None
        self.blend: BlendWeights = BlendWeights()
        self.vocab_size: int = 0

        # Streaming batch state
        self._batch_size: int = 0
        self._step_pos: Optional[torch.Tensor] = None
        self._cur_z_last: Optional[torch.Tensor] = None
        self._cur_copy_toks: Optional[torch.Tensor] = None
        self._cur_copy_alpha: Optional[torch.Tensor] = None
        self._cur_has_copy: Optional[torch.Tensor] = None
        self._tok_hist: Optional[torch.Tensor] = None
        self._emb_hist: Optional[torch.Tensor] = None
        self._z_hist: list[torch.Tensor] = []
        self._kc_hist: list[torch.Tensor] = []
        self._ks_hist: list[torch.Tensor] = []
        self._kp_hist: list[torch.Tensor] = []
        self._ema_state: list[torch.Tensor] = []
        self._ema_g_t: Optional[torch.Tensor] = None
        self._ema_omg_t: Optional[torch.Tensor] = None
        self._lags_1: Optional[torch.Tensor] = None
        self._lags_0: Optional[torch.Tensor] = None

    @classmethod
    def from_components(
        cls,
        backbone: DASANBackbone,
        readout: TreeReadoutTier0 | TreeReadoutTier1,
        depth: int,
        readout_tier: str,
        dev_docs: list[np.ndarray],
        kn5_predictor: Optional[Any] = None,
        name: Optional[str] = None,
    ) -> "DASANPredictor":
        """Assemble predictor from shared frozen backbone + readout and tune blend on dev_docs."""
        assert backbone.layer0 is not None
        obj = cls(
            cfg=backbone.cfg,
            readout_tier=readout_tier,
            kn5_predictor=kn5_predictor,
            name=name,
            depth=depth,
        )
        obj.backbone = backbone
        obj.readout = readout
        obj.vocab_size = backbone.layer0.vocab_size
        obj.tune_blend(dev_docs)
        return obj

    def fit(self, train_docs: list[np.ndarray], dev_docs: list[np.ndarray], vocab_size: int) -> None:
        """Fit full DA-SAN pipeline (Layer 0 -> Layers 1..L -> Readout -> dev blend)."""
        configure_determinism(self.cfg.seed)
        self.vocab_size = vocab_size
        self.backbone = DASANBackbone(self.cfg)
        self.backbone.fit_layers(train_docs, dev_docs, vocab_size, keep_z_cache=True)
        assert self.backbone.tree is not None

        z_fit = self.backbone._z_fit_by_depth[self.depth]
        z_dev = self.backbone._z_dev_by_depth[self.depth]
        X_fit, y_fit = _collect_shifted_features_and_targets(train_docs, z_fit, self.cfg.d_model)
        X_dev, y_dev = _collect_shifted_features_and_targets(dev_docs, z_dev, self.cfg.d_model)

        if self.tier == "tier0":
            readout: TreeReadoutTier0 | TreeReadoutTier1 = TreeReadoutTier0(self.backbone.tree, self.cfg)
        else:
            readout = TreeReadoutTier1(self.backbone.tree, self.cfg)
        readout.fit(X_fit, y_fit, X_dev, y_dev)
        self.readout = readout
        self.backbone.clear_z_cache()
        self.tune_blend(dev_docs)

    def tune_blend(self, dev_docs: list[np.ndarray]) -> None:
        """Derivative-free grid search of log-linear + copy blend weights strictly on dev_docs."""
        assert self.backbone is not None and self.readout is not None
        cfg = self.cfg
        dev = self.device
        V = self.vocab_size
        has_attn = cfg.attention_on
        has_kn5 = self.kn5 is not None

        # Gather bounded dev slice (<= 32k tokens) so blend grid search is < 2 seconds
        max_toks = min(cfg.dev_tune_max_tokens, 32_768)
        pt_list: list[torch.Tensor] = []
        pc_list: list[torch.Tensor] = []
        pk_list: list[torch.Tensor] = []
        yt_list: list[torch.Tensor] = []
        n_acc = 0

        with torch.no_grad():
            for doc in dev_docs:
                if len(doc) == 0:
                    continue
                use_doc = doc[: max_toks - n_acc]
                if len(use_doc) == 0:
                    break
                z_sh, copy_sh = self.backbone.forward_doc(use_doc, self.depth)
                ones = torch.ones((len(use_doc), 1), dtype=torch.float32, device=dev)
                X = torch.cat([z_sh, ones], dim=-1)
                p_tree = self.readout.predict_probs(X)
                pt_list.append(p_tree)
                if has_attn and copy_sh is not None:
                    ct, ca = copy_sh
                    pc_list.append(_scatter_copy_probs_det(ct, ca, V))
                if has_kn5:
                    pk_np = self.kn5.predict_doc_probs(use_doc)
                    pk_list.append(torch.from_numpy(pk_np).to(dev, dtype=torch.float32))
                yt_list.append(torch.from_numpy(use_doc.astype(np.int64)).to(dev))
                n_acc += len(use_doc)
                if n_acc >= max_toks:
                    break

        if n_acc == 0:
            self.blend = BlendWeights(w_tree=1.0, w_kn5=(0.5 if has_kn5 else 0.0))
            return

        def _score_weights(w: BlendWeights) -> float:
            tot = 0.0
            for idx in range(len(pt_list)):
                pt = pt_list[idx]
                pc = pc_list[idx] if has_attn else None
                pk = pk_list[idx] if has_kn5 else None
                yt = yt_list[idx]
                # Chunk inside doc to keep peak VRAM small
                for s in range(0, len(yt), 2048):
                    e = min(s + 2048, len(yt))
                    pm = _blend_distributions(
                        pt[s:e],
                        pc[s:e] if pc is not None else None,
                        pk[s:e] if pk is not None else None,
                        w,
                    )
                    probs_y = pm.gather(1, yt[s:e, None]).squeeze(1).clamp_min(1e-12)
                    tot += float((-torch.log(probs_y)).sum().item())
            return tot / float(n_acc)

        with torch.no_grad():
            best_w = BlendWeights(w_tree=1.0, w_kn5=0.0, w_copy_log=0.0, mix_copy=0.0)
            best_nll = _score_weights(best_w)

            # Stage 1: Grid over (w_tree, w_kn5)
            w_tree_grid = (0.5, 0.75, 1.0, 1.25) if has_kn5 else (0.7, 0.85, 1.0, 1.15)
            w_kn5_grid = (0.0, 0.25, 0.5, 0.75, 1.0) if has_kn5 else (0.0,)
            for wt in w_tree_grid:
                for wk in w_kn5_grid:
                    cand = BlendWeights(w_tree=wt, w_kn5=wk, w_copy_log=0.0, mix_copy=0.0)
                    sc = _score_weights(cand)
                    if sc < best_nll:
                        best_nll = sc
                        best_w = cand

            # Stage 2: Grid over copy weights (w_copy_log, mix_copy) when attention_on
            if has_attn:
                for wc in (0.0, 0.15, 0.35, 0.6):
                    for mc in (0.0, 0.03, 0.08, 0.15, 0.25):
                        cand = BlendWeights(
                            w_tree=best_w.w_tree,
                            w_kn5=best_w.w_kn5,
                            w_copy_log=wc,
                            mix_copy=mc,
                        )
                        sc = _score_weights(cand)
                        if sc < best_nll:
                            best_nll = sc
                            best_w = cand

            self.blend = best_w

    @torch.no_grad()
    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Return float32 (len(doc_tokens), V); row t is P(w_t | w_0..w_{t-1})."""
        assert self.backbone is not None and self.readout is not None
        N = len(doc_tokens)
        if N == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        dev = self.device
        z_sh, copy_sh = self.backbone.forward_doc(doc_tokens, self.depth)
        ones = torch.ones((N, 1), dtype=torch.float32, device=dev)
        X = torch.cat([z_sh, ones], dim=-1)

        pk_all = (
            self.kn5.predict_doc_probs(doc_tokens)
            if (self.kn5 is not None and self.blend.w_kn5 != 0.0)
            else None
        )
        need_copy = copy_sh is not None and (self.blend.w_copy_log != 0.0 or self.blend.mix_copy > 0.0)
        out = np.empty((N, self.vocab_size), dtype=np.float32)

        # Process in multiples of det_chunk_rows so every row lands in identical GEMM slots!
        step_sz = self.cfg.det_chunk_rows * 16
        for s in range(0, N, step_sz):
            e = min(s + step_sz, N)
            p_tree = self.readout.predict_probs(X[s:e])
            p_copy = (
                _scatter_copy_probs_det(copy_sh[0][s:e], copy_sh[1][s:e], self.vocab_size)
                if need_copy
                else None
            )
            p_kn5 = (
                torch.from_numpy(pk_all[s:e]).to(dev, dtype=torch.float32)
                if pk_all is not None
                else None
            )
            p_final = _blend_distributions(p_tree, p_copy, p_kn5, self.blend)
            out[s:e] = p_final.cpu().numpy()
        return out

    @torch.no_grad()
    def reset_batch(self, batch_size: int) -> None:
        """Reset streaming state for `batch_size` parallel documents at step t = 0."""
        assert self.backbone is not None
        cfg = self.cfg
        dev = self.device
        d = cfg.d_model
        L_ctx = cfg.l_ctx
        r = cfg.attn_rank
        G = len(cfg.ema_gammas)

        self._batch_size = batch_size
        self._step_pos = torch.zeros(batch_size, dtype=torch.long, device=dev)
        self._cur_z_last = torch.zeros((batch_size, d), dtype=torch.float32, device=dev)
        self._cur_copy_toks = torch.zeros((batch_size, L_ctx), dtype=torch.long, device=dev)
        self._cur_copy_alpha = torch.zeros((batch_size, L_ctx), dtype=torch.float32, device=dev)
        self._cur_has_copy = torch.zeros(batch_size, dtype=torch.bool, device=dev)

        self._tok_hist = torch.zeros((batch_size, L_ctx + 1), dtype=torch.long, device=dev)
        self._emb_hist = torch.zeros((batch_size, L_ctx + 1, d), dtype=torch.float32, device=dev)

        self._z_hist = [
            torch.zeros((batch_size, L_ctx + 1, d), dtype=torch.float32, device=dev)
            for _ in range(self.depth)
        ]
        self._ema_state = [
            torch.zeros((batch_size, G, d), dtype=torch.float64, device=dev)
            for _ in range(self.depth)
        ]
        self._ema_g_t = torch.tensor(cfg.ema_gammas, dtype=torch.float64, device=dev)[None, :, None]
        self._ema_omg_t = 1.0 - self._ema_g_t
        self._lags_1 = torch.arange(1, L_ctx + 1, device=dev)[None, :]
        self._lags_0 = torch.arange(0, L_ctx + 1, device=dev)[None, :]

        if cfg.attention_on:
            self._kc_hist = [
                torch.zeros((batch_size, L_ctx + 1, r), dtype=torch.float32, device=dev)
                for _ in range(self.depth)
            ]
            self._ks_hist = [
                torch.zeros((batch_size, L_ctx + 1, r), dtype=torch.float32, device=dev)
                for _ in range(self.depth)
            ]
            self._kp_hist = [
                torch.zeros((batch_size, L_ctx + 1, r), dtype=torch.float32, device=dev)
                for _ in range(self.depth)
            ]
        else:
            self._kc_hist = []
            self._ks_hist = []
            self._kp_hist = []

        if self.kn5 is not None:
            self.kn5.reset_batch(batch_size)

    @torch.no_grad()
    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Return float32 (len(active_idx), V) predicting next token w_t for active docs."""
        assert self.readout is not None and self._cur_z_last is not None
        assert self._cur_copy_toks is not None and self._cur_copy_alpha is not None
        dev = self.device
        idx_np = np.asarray(active_idx, dtype=np.int64)
        B_act = len(idx_np)
        if B_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        full_batch = (
            B_act == self._batch_size
            and np.array_equal(idx_np, np.arange(B_act, dtype=np.int64))
        )
        if full_batch:
            z_a = self._cur_z_last
        else:
            idx_t = torch.from_numpy(idx_np).to(dev)
            z_a = self._cur_z_last.index_select(0, idx_t)
        ones = torch.ones((B_act, 1), dtype=torch.float32, device=dev)
        X = torch.cat([z_a, ones], dim=-1)
        p_tree = self.readout.predict_probs(X)

        need_copy = self.cfg.attention_on and (self.blend.w_copy_log != 0.0 or self.blend.mix_copy > 0.0)
        if need_copy:
            if full_batch:
                ct = self._cur_copy_toks
                ca = self._cur_copy_alpha
            else:
                ct = self._cur_copy_toks.index_select(0, idx_t)
                ca = self._cur_copy_alpha.index_select(0, idx_t)
            p_copy: Optional[torch.Tensor] = _scatter_copy_probs_det(ct, ca, self.vocab_size)
        else:
            p_copy = None

        if self.kn5 is not None and self.blend.w_kn5 != 0.0:
            pk_np = self.kn5.step_predict_batch(idx_np)
            p_kn5: Optional[torch.Tensor] = torch.from_numpy(pk_np).to(dev, dtype=torch.float32)
        else:
            p_kn5 = None

        p_final = _blend_distributions(p_tree, p_copy, p_kn5, self.blend)
        return p_final.cpu().numpy()

    @torch.no_grad()
    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        """Observe newly decoded token w_t for active docs and advance causal state to z_t."""
        assert self.backbone is not None and self.backbone.E_emb is not None
        assert self._step_pos is not None and self._tok_hist is not None and self._emb_hist is not None
        assert self._cur_z_last is not None and self._ema_g_t is not None and self._ema_omg_t is not None
        assert self._cur_copy_toks is not None and self._cur_copy_alpha is not None and self._cur_has_copy is not None

        dev = self.device
        cfg = self.cfg
        L_ctx = cfg.l_ctx
        chunk_rows = cfg.det_chunk_rows
        idx_np = np.asarray(active_idx, dtype=np.int64)
        tok_np = np.asarray(tokens, dtype=np.int64)
        B_act = len(idx_np)
        if B_act == 0:
            return

        full_batch = (
            B_act == self._batch_size
            and np.array_equal(idx_np, np.arange(B_act, dtype=np.int64))
        )
        tok_t = torch.from_numpy(tok_np).to(dev)
        if full_batch:
            pos = self._step_pos
        else:
            idx_t = torch.from_numpy(idx_np).to(dev)
            pos = self._step_pos.index_select(0, idx_t)

        # Update raw token & Layer-0 embedding shift registers
        z_cur = self.backbone.E_emb[tok_t]  # (B_act, d)
        if full_batch:
            self._tok_hist[:, 1:] = self._tok_hist[:, :-1].clone()
            self._tok_hist[:, 0] = tok_t
            th_new = self._tok_hist
            self._emb_hist[:, 1:] = self._emb_hist[:, :-1].clone()
            self._emb_hist[:, 0] = z_cur
            eh_new = self._emb_hist
        else:
            th_prev = self._tok_hist.index_select(0, idx_t)
            th_new = torch.cat([tok_t[:, None], th_prev[:, :-1]], dim=1)
            self._tok_hist.index_copy_(0, idx_t, th_new)
            eh_prev = self._emb_hist.index_select(0, idx_t)
            eh_new = torch.cat([z_cur[:, None, :], eh_prev[:, :-1, :]], dim=1)
            self._emb_hist.index_copy_(0, idx_t, eh_new)

        valid_c = pos[:, None] >= self._lags_1  # (B_act, L_ctx)
        has_c = valid_c.any(dim=-1, keepdim=True)
        valid_p = pos[:, None] >= self._lags_0  # (B_act, L_ctx + 1)

        for l_idx in range(self.depth):
            layer = self.backbone.layers[l_idx]
            if full_batch:
                self._z_hist[l_idx][:, 1:] = self._z_hist[l_idx][:, :-1].clone()
                self._z_hist[l_idx][:, 0] = z_cur
                zh_new = self._z_hist[l_idx]
                ema_new = self._ema_g_t * self._ema_state[l_idx] + self._ema_omg_t * z_cur.double()[:, None, :]
                self._ema_state[l_idx] = ema_new
            else:
                zh_prev = self._z_hist[l_idx].index_select(0, idx_t)
                zh_new = torch.cat([z_cur[:, None, :], zh_prev[:, :-1, :]], dim=1)
                self._z_hist[l_idx].index_copy_(0, idx_t, zh_new)
                ema_prev = self._ema_state[l_idx].index_select(0, idx_t)
                ema_new = self._ema_g_t * ema_prev + self._ema_omg_t * z_cur.double()[:, None, :]
                self._ema_state[l_idx].index_copy_(0, idx_t, ema_new)

            # 1. Exact lags 0..3: [z_i, z_{i-1}, z_{i-2}, z_{i-3}]
            lags = zh_new[:, :4, :].reshape(B_act, 4 * cfg.d_model)
            # 2. Exact causal EMAs (float64 state cast to float32, matching _ema_scan_numba to 0 ULP!)
            emas = ema_new.float().reshape(B_act, len(cfg.ema_gammas) * cfg.d_model)

            if cfg.attention_on:
                assert layer.copy_head is not None and layer.sem_head is not None and layer.pmi_head is not None
                assert layer.QK_all is not None
                r = layer.copy_head.U.shape[1]
                # Single fused deterministic projection for all 6 Q/K heads
                qk = det_mm(z_cur, layer.QK_all, chunk_rows)
                qc, kc_cur, qs, ks_cur, qp, kp_cur = qk.split(r, dim=1)

                if full_batch:
                    self._kc_hist[l_idx][:, 1:] = self._kc_hist[l_idx][:, :-1].clone()
                    self._kc_hist[l_idx][:, 0] = kc_cur
                    kch = self._kc_hist[l_idx]
                    self._ks_hist[l_idx][:, 1:] = self._ks_hist[l_idx][:, :-1].clone()
                    self._ks_hist[l_idx][:, 0] = ks_cur
                    ksh = self._ks_hist[l_idx]
                    self._kp_hist[l_idx][:, 1:] = self._kp_hist[l_idx][:, :-1].clone()
                    self._kp_hist[l_idx][:, 0] = kp_cur
                    kph = self._kp_hist[l_idx]
                else:
                    kch = torch.cat([kc_cur[:, None, :], self._kc_hist[l_idx].index_select(0, idx_t)[:, :-1, :]], dim=1)
                    ksh = torch.cat([ks_cur[:, None, :], self._ks_hist[l_idx].index_select(0, idx_t)[:, :-1, :]], dim=1)
                    kph = torch.cat([kp_cur[:, None, :], self._kp_hist[l_idx].index_select(0, idx_t)[:, :-1, :]], dim=1)
                    self._kc_hist[l_idx].index_copy_(0, idx_t, kch)
                    self._ks_hist[l_idx].index_copy_(0, idx_t, ksh)
                    self._kp_hist[l_idx].index_copy_(0, idx_t, kph)

                # Copy, Semantic, and PMI heads (float64 on CPU for 0-ULP; strict fp32 bmm on CUDA)
                if use_f64_inference(dev):
                    sc_c = ((qc[:, None, :].double() * kch[:, 1:, :].double()).sum(dim=-1) / float(layer.copy_head.tau)).masked_fill(~valid_c, -1e9)
                    alpha_c = torch.where(has_c, F.softmax(sc_c, dim=-1).float(), torch.zeros((B_act, L_ctx), dtype=torch.float32, device=dev))
                    v_copy = (alpha_c[:, :, None].double() * eh_new[:, :L_ctx, :].double()).sum(dim=1).float()

                    sc_s = ((qs[:, None, :].double() * ksh[:, 1:, :].double()).sum(dim=-1) / float(layer.sem_head.tau)).masked_fill(~valid_c, -1e9)
                    alpha_s = torch.where(has_c, F.softmax(sc_s, dim=-1).float(), torch.zeros((B_act, L_ctx), dtype=torch.float32, device=dev))
                    v_sem = (alpha_s[:, :, None].double() * zh_new[:, :L_ctx, :].double()).sum(dim=1).float()

                    sc_p = ((qp[:, None, :].double() * kph.double()).sum(dim=-1) / float(layer.pmi_head.tau)).masked_fill(~valid_p, -1e9)
                    alpha_p = F.softmax(sc_p, dim=-1).float()
                    v_pmi = (alpha_p[:, :, None].double() * zh_new.double()).sum(dim=1).float()
                else:
                    sc_c = (torch.bmm(qc[:, None, :], kch[:, 1:, :].transpose(1, 2)).squeeze(1) / float(layer.copy_head.tau)).masked_fill(~valid_c, -1e9)
                    alpha_c = torch.where(has_c, F.softmax(sc_c, dim=-1), torch.zeros((B_act, L_ctx), dtype=torch.float32, device=dev))
                    v_copy = torch.bmm(alpha_c[:, None, :], eh_new[:, :L_ctx, :]).squeeze(1)

                    sc_s = (torch.bmm(qs[:, None, :], ksh[:, 1:, :].transpose(1, 2)).squeeze(1) / float(layer.sem_head.tau)).masked_fill(~valid_c, -1e9)
                    alpha_s = torch.where(has_c, F.softmax(sc_s, dim=-1), torch.zeros((B_act, L_ctx), dtype=torch.float32, device=dev))
                    v_sem = torch.bmm(alpha_s[:, None, :], zh_new[:, :L_ctx, :]).squeeze(1)

                    sc_p = (torch.bmm(qp[:, None, :], kph.transpose(1, 2)).squeeze(1) / float(layer.pmi_head.tau)).masked_fill(~valid_p, -1e9)
                    alpha_p = F.softmax(sc_p, dim=-1)
                    v_pmi = torch.bmm(alpha_p[:, None, :], zh_new).squeeze(1)

                if l_idx == self.depth - 1:
                    if full_batch:
                        self._cur_copy_toks.copy_(th_new[:, :L_ctx])
                        self._cur_copy_alpha.copy_(alpha_c)
                        self._cur_has_copy.copy_(pos >= 1)
                    else:
                        self._cur_copy_toks.index_copy_(0, idx_t, th_new[:, :L_ctx])
                        self._cur_copy_alpha.index_copy_(0, idx_t, alpha_c)
                        self._cur_has_copy.index_copy_(0, idx_t, pos >= 1)

                u = torch.cat([lags, emas, v_copy, v_sem, v_pmi], dim=-1)
            else:
                u = torch.cat([lags, emas], dim=-1)

            assert layer.R12_T is not None
            r12 = det_mm(u, layer.R12_T, chunk_rows)
            u1, u2 = r12.split(layer.d_expand, dim=1)
            if use_f64_inference(u1.device):
                phi = (F.silu(u1.contiguous().double()) * u2.contiguous().double()).float()
            else:
                phi = F.silu(u1.contiguous()) * u2.contiguous()
            z_cur = rms_norm(z_cur + det_mm(phi, layer.P_T, chunk_rows))

        if full_batch:
            self._cur_z_last.copy_(z_cur)
            self._step_pos.add_(1)
        else:
            self._cur_z_last.index_copy_(0, idx_t, z_cur)
            self._step_pos.index_copy_(0, idx_t, pos + 1)

        if self.kn5 is not None:
            self.kn5.step_observe_batch(idx_np, tok_np)
