"""Module M4: GPU Cluster-Major Metric kNN + In-Article Continuous Hopfield (`tier="tier0"`).

Implements the Step 2A contract for `metric_knn.py`:
  - Datastore built strictly from `fit_docs` ONLY (zero dev/gate leakage; fits in ~3.6 GB VRAM
    at 12.6M tokens x 128d fp16 on both L4 23 GB and A100 80 GB GPUs).
  - Key `k_t in R^{d_knn}` (`128` full = `[96d M3_res q(h_t), 16d E[w_{t-1}], 16d E[w_{t-2}]]`;
    `32` smoke = `[24d, 4d, 4d]`), independently L2-normalized per block, stored as `fp16`
    sorted contiguously by Voronoi `cluster_id` (ascending `orig_idx` within each cluster).
  - Deterministic Lloyd k-means (`C = 512` full / `C = 16` smoke, 10 iters, fixed seed) in `fp32`.
  - Exact lexical inverted list (stopword-gated):
      * `count(w_{t-1}) <= stopword_cap` (`4096` full / `256` smoke): ALL `fit_docs` positions
      * stopwords (`count > stopword_cap`): exact bigram `(w_{t-2}, w_{t-1})` capped
        deterministically at `<= stopword_cap` via uniform stride.
  - Lockstep batch retrieval (`_query_batch_core`):
      1. Score queries vs `C` centroids (`det_mm`, strict `fp32`), take exact `n_probe` (`6` full /
         `4` smoke) nearest clusters.
      2. Cluster-major inverted dispatch: group `(b, p)` pairs by `cid`, upcast cluster slice
         `fp16 -> fp32` ONCE per active cluster, execute ONE batched `det_mm` per cluster.
      3. Evaluate exact lexical inverted list in `fp32` with zero-alloc exact deduplication:
             `is_dup = (lex_cid[:, None] == probed_cids[q_idx]).any(dim=-1)`
         masking duplicate candidates to `+inf` before merging into top-K.
      4. Bit-exact tie-free `(dist_fp32, orig_idx)` top-K using monotonic IEEE-754 `int64`
         composite key `(dist_bits << 31) | orig_idx` (strict ascending `orig_idx` tie-break!).
      5. Collision-free fixed-order loop-over-`K` `(B, V)` scatter (zero CUDA `atomicAdd` races).
  - Strictly causal In-Article Continuous Hopfield (`s <= t - 2`, i.e., `u in [max(1, t-W), t-1]`
    retrieving `w_u = w_{s+1}`; strictly empty / zero for `t <= 1`).
  - `<= 7` Powell-tuned scalars (`w_e1, w_e2, tau_knn, tau_hop, mix_hop, eps_uni, recency_decay`)
    fitted strictly on `dev_docs` (zero `gate_docs` touch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numba
import numpy as np
import scipy.optimize
import torch
import torch.nn.functional as F

from .dasan import configure_determinism, det_mm, use_f64_inference


# Exact +inf IEEE-754 fp32 bit pattern (0x7F800000 < 2^31) packed above 31-bit orig_idx
_INF_F32_BITS: int = 0x7F800000
_INF_KEY_I64: int = (_INF_F32_BITS << 31) | 0x7FFFFFFF


def _pack_dist_key(dist: torch.Tensor, idx_i64: torch.Tensor) -> torch.Tensor:
    """Canonicalize IEEE-754 `-0.0 -> +0.0` before bit-packing `(dist_bits << 31) | idx`.

    In PyTorch, `clamp_min(0.0)` preserves `-0.0` (`0x80000000`), which would shift above
    `_INF_KEY_I64`; adding `+0.0` maps `-0.0 -> +0.0` (`0x00000000`) per IEEE-754.
    """
    d_pos = dist.clamp_min(0.0) + 0.0
    d_bits = d_pos.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return (d_bits << 31) | idx_i64


# ---------------------------------------------------------------------------
# Fast Deterministic Numba Helpers (Key Prep, Lexical Lists, Cluster Grouping)
# ---------------------------------------------------------------------------

@numba.njit(cache=False)
def _build_block_keys_numba(
    q_doc: np.ndarray,
    w_prev1: np.ndarray,
    w_prev2: np.ndarray,
    e_tok: np.ndarray,
    d_q: int,
    d_e: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-block L2-normalized keys (N, d_q + 2*d_e) fp32 + block norms (N, 3) fp32."""
    n = q_doc.shape[0]
    d_knn = d_q + 2 * d_e
    keys = np.zeros((n, d_knn), dtype=np.float32)
    bnorms = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        # Block 0: top-d_q dims of M3_res q(h_t), L2-normalized in float64
        sq = 0.0
        for d in range(d_q):
            v = np.float64(q_doc[i, d])
            sq += v * v
        if sq > 1e-16:
            inv = 1.0 / math.sqrt(sq)
            for d in range(d_q):
                keys[i, d] = np.float32(np.float64(q_doc[i, d]) * inv)
            bnorms[i, 0] = np.float32(1.0)

        # Block 1: E[w_{t-1}] (already L2-normalized per token)
        w1 = int(w_prev1[i])
        if w1 >= 0:
            sq1 = 0.0
            for d in range(d_e):
                val = e_tok[w1, d]
                keys[i, d_q + d] = val
                sq1 += np.float64(val) * np.float64(val)
            if sq1 > 1e-16:
                bnorms[i, 1] = np.float32(1.0)

        # Block 2: E[w_{t-2}]
        w2 = int(w_prev2[i])
        if w2 >= 0:
            sq2 = 0.0
            base2 = d_q + d_e
            for d in range(d_e):
                val = e_tok[w2, d]
                keys[i, base2 + d] = val
                sq2 += np.float64(val) * np.float64(val)
            if sq2 > 1e-16:
                bnorms[i, 2] = np.float32(1.0)
    return keys, bnorms


@numba.njit(cache=False)
def _build_prev_tokens_doc_numba(doc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = doc.shape[0]
    w1 = np.full(n, np.int32(-1), dtype=np.int32)
    w2 = np.full(n, np.int32(-1), dtype=np.int32)
    for t in range(1, n):
        w1[t] = doc[t - 1]
    for t in range(2, n):
        w2[t] = doc[t - 2]
    return w1, w2


@numba.njit(cache=False)
def _group_probed_clusters_numba(
    probed_cids: np.ndarray, n_clusters: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bucket (b, p) query-cluster pairs into contiguous cluster-major order (O(B * n_probe + C))."""
    b_cnt, n_probe = probed_cids.shape
    counts = np.zeros(n_clusters, dtype=np.int64)
    for b in range(b_cnt):
        for p in range(n_probe):
            cid = int(probed_cids[b, p])
            if 0 <= cid < n_clusters:
                counts[cid] += 1

    n_active = 0
    for c in range(n_clusters):
        if counts[c] > 0:
            n_active += 1

    unique_cids = np.empty(n_active, dtype=np.int64)
    group_offs = np.empty(n_active + 1, dtype=np.int64)
    cid_to_cursor = np.full(n_clusters, np.int64(-1), dtype=np.int64)
    total = 0
    idx = 0
    for c in range(n_clusters):
        cnt = counts[c]
        if cnt > 0:
            unique_cids[idx] = c
            group_offs[idx] = total
            cid_to_cursor[c] = total
            total += cnt
            idx += 1
    group_offs[n_active] = total

    b_ids_sorted = np.empty(total, dtype=np.int64)
    for b in range(b_cnt):
        for p in range(n_probe):
            cid = int(probed_cids[b, p])
            if 0 <= cid < n_clusters:
                pos = cid_to_cursor[cid]
                b_ids_sorted[pos] = b
                cid_to_cursor[cid] = pos + 1
    return unique_cids, group_offs, b_ids_sorted


@numba.njit(cache=False)
def _build_lex2_csr_capped_numba(
    keys_sorted: np.ndarray,
    spos_sorted: np.ndarray,
    cid_sorted: np.ndarray,
    cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic uniform-strided capped CSR bigram inverted list."""
    n = keys_sorted.shape[0]
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int16),
        )
    # Count unique keys and total retained entries
    n_uniq = 0
    total_keep = 0
    i = 0
    while i < n:
        k = keys_sorted[i]
        j = i + 1
        while j < n and keys_sorted[j] == k:
            j += 1
        n_uniq += 1
        cnt = j - i
        total_keep += cap if cnt > cap else cnt
        i = j

    u_keys = np.empty(n_uniq, dtype=np.int64)
    offsets = np.empty(n_uniq + 1, dtype=np.int64)
    out_pos = np.empty(total_keep, dtype=np.int32)
    out_cid = np.empty(total_keep, dtype=np.int16)

    u_i = 0
    w_ptr = 0
    i = 0
    while i < n:
        k = keys_sorted[i]
        j = i + 1
        while j < n and keys_sorted[j] == k:
            j += 1
        cnt = j - i
        u_keys[u_i] = k
        offsets[u_i] = w_ptr
        if cnt <= cap:
            for p in range(i, j):
                out_pos[w_ptr] = spos_sorted[p]
                out_cid[w_ptr] = cid_sorted[p]
                w_ptr += 1
        else:
            # Deterministic uniform stride over [0, cnt - 1]
            denom = cap - 1 if cap > 1 else 1
            for s in range(cap):
                off = (s * (cnt - 1)) // denom
                out_pos[w_ptr] = spos_sorted[i + off]
                out_cid[w_ptr] = cid_sorted[i + off]
                w_ptr += 1
        u_i += 1
        i = j
    offsets[n_uniq] = w_ptr
    return u_keys, offsets, out_pos, out_cid


@numba.njit(cache=False)
def _lookup_lex_slices_numba(
    w_prev1: np.ndarray,
    w_prev2: np.ndarray,
    is_stopword: np.ndarray,
    lex1_offsets: np.ndarray,
    lex1_pos: np.ndarray,
    lex1_cid: np.ndarray,
    lex2_keys: np.ndarray,
    lex2_offsets: np.ndarray,
    lex2_pos: np.ndarray,
    lex2_cid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Gather flat lexical inverted-list candidates for a batch of B queries."""
    b_cnt = w_prev1.shape[0]
    n_l2 = lex2_keys.shape[0]
    v_size = is_stopword.shape[0]
    bos_key = (np.int64(v_size) << 16) | np.int64(v_size)
    q_starts = np.zeros(b_cnt, dtype=np.int64)
    q_ends = np.zeros(b_cnt, dtype=np.int64)
    q_kind = np.zeros(b_cnt, dtype=np.int8)  # 0=none, 1=lex1, 2=lex2

    total = 0
    max_len = 0
    for b in range(b_cnt):
        w1 = int(w_prev1[b])
        if w1 < 0:
            if n_l2 > 0:
                lo = 0
                hi = n_l2 - 1
                found = -1
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    v = lex2_keys[mid]
                    if v == bos_key:
                        found = mid
                        break
                    elif v < bos_key:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if found >= 0:
                    s = lex2_offsets[found]
                    e = lex2_offsets[found + 1]
                    if e > s:
                        q_kind[b] = 2
                        q_starts[b] = s
                        q_ends[b] = e
                        ln = int(e - s)
                        total += ln
                        if ln > max_len:
                            max_len = ln
            continue
        if is_stopword[w1] == 0:
            s = lex1_offsets[w1]
            e = lex1_offsets[w1 + 1]
            if e > s:
                q_kind[b] = 1
                q_starts[b] = s
                q_ends[b] = e
                ln = int(e - s)
                total += ln
                if ln > max_len:
                    max_len = ln
        else:
            w2 = int(w_prev2[b])
            if w2 >= 0 and n_l2 > 0:
                key = (np.int64(w2) << 16) | np.int64(w1)
                lo = 0
                hi = n_l2 - 1
                found = -1
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    v = lex2_keys[mid]
                    if v == key:
                        found = mid
                        break
                    elif v < key:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if found >= 0:
                    s = lex2_offsets[found]
                    e = lex2_offsets[found + 1]
                    if e > s:
                        q_kind[b] = 2
                        q_starts[b] = s
                        q_ends[b] = e
                        ln = int(e - s)
                        total += ln
                        if ln > max_len:
                            max_len = ln

    out_db_pos = np.empty(total, dtype=np.int64)
    out_cid = np.empty(total, dtype=np.int64)
    out_q_idx = np.empty(total, dtype=np.int64)
    out_slot = np.empty(total, dtype=np.int64)
    ptr = 0
    for b in range(b_cnt):
        kd = q_kind[b]
        if kd == 0:
            continue
        s = q_starts[b]
        e = q_ends[b]
        if kd == 1:
            for j in range(e - s):
                out_db_pos[ptr] = np.int64(lex1_pos[s + j])
                out_cid[ptr] = np.int64(lex1_cid[s + j])
                out_q_idx[ptr] = b
                out_slot[ptr] = j
                ptr += 1
        else:
            for j in range(e - s):
                out_db_pos[ptr] = np.int64(lex2_pos[s + j])
                out_cid[ptr] = np.int64(lex2_cid[s + j])
                out_q_idx[ptr] = b
                out_slot[ptr] = j
                ptr += 1
    return out_db_pos, out_cid, out_q_idx, out_slot, max_len


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MetricKNNConfig:
    d_knn: int = 128
    d_q: int = 96
    d_emb: int = 16
    n_clusters: int = 512
    n_probe: int = 6
    top_k: int = 256
    kmeans_iters: int = 10
    kmeans_sample: int = 500_000
    stopword_cap: int = 4_096
    max_hop_ctx: int = 4_096
    hop_top_k: int = 64
    det_chunk_rows: int = 16
    doc_query_chunk: int = 256
    lex_eval_chunk: int = 131_072
    dev_tune_max_tokens: int = 32_768
    seed: int = 20261123
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "MetricKNNConfig":
        return cls(
            d_knn=32,
            d_q=24,
            d_emb=4,
            n_clusters=16,
            n_probe=4,
            top_k=32,
            kmeans_iters=8,
            kmeans_sample=50_000,
            stopword_cap=256,
            max_hop_ctx=256,
            hop_top_k=32,
            det_chunk_rows=16,
            doc_query_chunk=128,
            lex_eval_chunk=32_768,
            dev_tune_max_tokens=8_192,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda") -> "MetricKNNConfig":
        return cls(
            d_knn=128,
            d_q=96,
            d_emb=16,
            n_clusters=512,
            n_probe=6,
            top_k=256,
            kmeans_iters=10,
            kmeans_sample=500_000,
            stopword_cap=4_096,
            max_hop_ctx=4_096,
            hop_top_k=64,
            det_chunk_rows=16,
            doc_query_chunk=256,
            lex_eval_chunk=131_072,
            dev_tune_max_tokens=32_768,
            device=device,
        )


# ---------------------------------------------------------------------------
# MetricKNNPredictor (M4, Tier 0)
# ---------------------------------------------------------------------------

class MetricKNNPredictor:
    """Module M4: Cluster-Major GPU Metric kNN + In-Article Hopfield (`tier="tier0"`)."""

    def __init__(
        self,
        cfg: Optional[MetricKNNConfig] = None,
        *,
        m3: Optional[Any] = None,
        name: str = "s2_d_knn_stand",
    ) -> None:
        self.cfg = cfg if cfg is not None else MetricKNNConfig()
        if self.cfg.d_q + 2 * self.cfg.d_emb != self.cfg.d_knn:
            raise ValueError(
                f"MetricKNNConfig invalid dims: d_q({self.cfg.d_q}) + 2*d_emb({self.cfg.d_emb}) != d_knn({self.cfg.d_knn})"
            )
        self.m3 = m3
        self.name = name
        self.tier: str = "tier0"
        self.device: str = self.cfg.device
        self._device = torch.device(self.cfg.device)
        self.vocab_size: int = 0
        self.n_db: int = 0
        self.n_clusters_actual: int = 0

        # Fitted datastore tensors (sorted contiguously by cluster_id)
        self.E_tok_np: np.ndarray = np.empty((0, self.cfg.d_emb), dtype=np.float32)
        self.keys_fp16: Optional[torch.Tensor] = None        # (N_db, d_knn) fp16 on device
        self.db_bnorms_fp16: Optional[torch.Tensor] = None   # (N_db, 3) fp16 on device
        self.vals_i32: Optional[torch.Tensor] = None         # (N_db,) int32 (or int16) on device
        self.orig_idx_i32: Optional[torch.Tensor] = None     # (N_db,) int32 on device
        self.cluster_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self.centroids_T: Optional[torch.Tensor] = None      # (d_knn, C) fp32 on device
        self.cent_bnorms: Optional[torch.Tensor] = None      # (C, 3) fp32 on device
        self.p_uni_t: Optional[torch.Tensor] = None          # (V,) fp32 on device

        # Lexical inverted lists (CPU CSR for zero-sync lookup)
        self.is_stopword: np.ndarray = np.zeros(0, dtype=np.uint8)
        self.lex1_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self.lex1_pos: np.ndarray = np.empty(0, dtype=np.int32)
        self.lex1_cid: np.ndarray = np.empty(0, dtype=np.int16)
        self.lex2_keys: np.ndarray = np.empty(0, dtype=np.int64)
        self.lex2_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self.lex2_pos: np.ndarray = np.empty(0, dtype=np.int32)
        self.lex2_cid: np.ndarray = np.empty(0, dtype=np.int16)

        # <= 4 Powell-tuned scalars on dev_docs ONLY (keeps global M1..M4 total <= 28):
        # (w_e1 [with w_e2=0.5*w_e1], tau_knn [with tau_hop=0.8*tau_knn], mix_hop, eps_uni)
        self.w_e1: float = 0.70
        self.w_e2: float = 0.35
        self.tau_knn: float = 0.16
        self.tau_hop: float = 0.128
        self.mix_hop: float = 0.25
        self.eps_uni: float = 0.02
        self.recency_decay: float = 0.02
        self.n_tuned_scalars: int = 4

        # Streaming state (per-doc isolated)
        self._batch_size: int = 0
        self._step_pos: Optional[np.ndarray] = None
        self._w_prev1: Optional[np.ndarray] = None
        self._w_prev2: Optional[np.ndarray] = None
        self._hop_keys_fp16: Optional[torch.Tensor] = None   # (B, W_hop, d_knn) fp16
        self._hop_bnorms_fp16: Optional[torch.Tensor] = None # (B, W_hop, 3) fp16
        self._hop_vals: Optional[torch.Tensor] = None        # (B, W_hop) int32
        self._hop_u_pos: Optional[torch.Tensor] = None       # (B, W_hop) int32
        self._hop_count: Optional[np.ndarray] = None         # (B,) int32
        self._hop_head: Optional[np.ndarray] = None          # (B,) int32
        self._last_step_key_fp16: Optional[torch.Tensor] = None
        self._last_step_bn_fp16: Optional[torch.Tensor] = None
        self._has_last_key: Optional[np.ndarray] = None

    def _fit_deterministic_kmeans(
        self,
        keys_fp16_np: np.ndarray,
        bnorms_fp16_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic Lloyd k-means in fp32 -> `(centroids (C, d), cent_bn (C, 3), cids (N,))`."""
        n_db, d = keys_fp16_np.shape
        c_req = max(1, min(int(self.cfg.n_clusters), n_db))
        rng = np.random.default_rng(self.cfg.seed)

        # Deterministic uniform-strided sample
        if n_db <= self.cfg.kmeans_sample:
            samp_idx = np.arange(n_db, dtype=np.int64)
        else:
            samp_idx = np.linspace(0, n_db - 1, self.cfg.kmeans_sample, dtype=np.int64)
        X_samp = torch.from_numpy(keys_fp16_np[samp_idx].astype(np.float32)).to(self._device)
        n_s = X_samp.shape[0]

        # Seed C distinct initial centroids deterministically
        init_sel = rng.choice(n_s, size=c_req, replace=False)
        init_sel.sort()
        cents = X_samp[torch.from_numpy(init_sel).to(self._device)].clone()  # (C, d) fp32

        chunk = 32_768
        x_norm2 = (X_samp * X_samp).sum(dim=1)  # (n_s,)
        for _ in range(self.cfg.kmeans_iters):
            c_norm2 = (cents * cents).sum(dim=1)  # (C,)
            c_T = cents.T.contiguous()
            assign = torch.empty(n_s, dtype=torch.int64, device=self._device)
            min_dists = torch.empty(n_s, dtype=torch.float32, device=self._device)
            for s0 in range(0, n_s, chunk):
                s1 = min(n_s, s0 + chunk)
                dots = det_mm(X_samp[s0:s1], c_T, self.cfg.det_chunk_rows)
                dists = (x_norm2[s0:s1, None] + c_norm2[None, :] - 2.0 * dots).clamp_min(0.0)
                md, argm = dists.min(dim=1)
                assign[s0:s1] = argm
                min_dists[s0:s1] = md

            # Deterministic float64 cluster accumulation on CPU (zero CUDA scatter_add_ races!)
            assign_np = assign.cpu().numpy()
            X_samp_np = keys_fp16_np[samp_idx].astype(np.float32)
            sums = np.zeros((c_req, d), dtype=np.float64)
            cnts = np.zeros(c_req, dtype=np.int64)
            np.add.at(cnts, assign_np, 1)
            # Chunked bincount-free deterministic accumulation via Numba
            _accum_centroids_numba(X_samp_np, assign_np, sums)

            empty_c = np.nonzero(cnts == 0)[0]
            if len(empty_c) > 0:
                far_order = np.argsort(-min_dists.cpu().numpy(), kind="mergesort")
                for k_e, ec in enumerate(empty_c):
                    pick = int(far_order[k_e % n_s])
                    sums[ec] = X_samp_np[pick].astype(np.float64)
                    cnts[ec] = 1

            cents_np = (sums / cnts[:, None]).astype(np.float32)
            cents = torch.from_numpy(cents_np).to(self._device)

        del X_samp, x_norm2

        # Exact assignment of ALL N_db keys to nearest centroid in fp32 chunks
        c_T = cents.T.contiguous()
        c_norm2 = (cents * cents).sum(dim=1)
        cids_all = np.empty(n_db, dtype=np.int16)
        cent_bn_sums = np.zeros((c_req, 3), dtype=np.float64)
        cent_cnts = np.zeros(c_req, dtype=np.int64)
        for s0 in range(0, n_db, chunk):
            s1 = min(n_db, s0 + chunk)
            xb = torch.from_numpy(keys_fp16_np[s0:s1].astype(np.float32)).to(self._device)
            xn = (xb * xb).sum(dim=1)
            dots = det_mm(xb, c_T, self.cfg.det_chunk_rows)
            dists = (xn[:, None] + c_norm2[None, :] - 2.0 * dots).clamp_min(0.0)
            argm = dists.argmin(dim=1).cpu().numpy().astype(np.int16)
            cids_all[s0:s1] = argm
            np.add.at(cent_cnts, argm, 1)
            _accum_bnorms_numba(bnorms_fp16_np[s0:s1].astype(np.float32), argm, cent_bn_sums)

        # Compute centroid squared block norms directly from centroid coordinates
        cents_np = cents.cpu().numpy().astype(np.float32)
        d_q = self.cfg.d_q
        d_e = self.cfg.d_emb
        cent_bn = np.empty((c_req, 3), dtype=np.float32)
        cent_bn[:, 0] = (cents_np[:, :d_q].astype(np.float64) ** 2).sum(axis=1).astype(np.float32)
        cent_bn[:, 1] = (cents_np[:, d_q : d_q + d_e].astype(np.float64) ** 2).sum(axis=1).astype(np.float32)
        cent_bn[:, 2] = (cents_np[:, d_q + d_e :].astype(np.float64) ** 2).sum(axis=1).astype(np.float32)
        return cents_np, cent_bn, cids_all

    def _build_lexical_inverted_lists(
        self,
        w1_sorted: np.ndarray,
        w2_sorted: np.ndarray,
        cid_sorted: np.ndarray,
        orig_sorted: np.ndarray,
        vocab_size: int,
    ) -> None:
        """Build stopword-gated exact lexical inverted lists (unigram or capped bigram)."""
        cap = int(self.cfg.stopword_cap)
        valid1 = w1_sorted >= 0
        cnt1 = np.zeros(vocab_size, dtype=np.int64)
        if np.any(valid1):
            cnt1 = np.bincount(w1_sorted[valid1], minlength=vocab_size).astype(np.int64)
        is_sw = (cnt1 > cap).astype(np.uint8)
        self.is_stopword = is_sw

        # Non-stopwords: exact unigram list sorted by (w1, orig_idx)
        keep1 = valid1 & (is_sw[np.maximum(w1_sorted, 0)] == 0)
        spos1 = np.nonzero(keep1)[0].astype(np.int32)
        if len(spos1) > 0:
            order1 = np.lexsort((orig_sorted[spos1], w1_sorted[spos1]))
            spos1 = spos1[order1]
            w1_k = w1_sorted[spos1]
            self.lex1_pos = np.ascontiguousarray(spos1, dtype=np.int32)
            self.lex1_cid = np.ascontiguousarray(cid_sorted[spos1], dtype=np.int16)
            counts_k = np.bincount(w1_k, minlength=vocab_size).astype(np.int64)
            offs1 = np.zeros(vocab_size + 1, dtype=np.int64)
            offs1[1:] = np.cumsum(counts_k)
            self.lex1_offsets = offs1
        else:
            self.lex1_offsets = np.zeros(vocab_size + 1, dtype=np.int64)
            self.lex1_pos = np.empty(0, dtype=np.int32)
            self.lex1_cid = np.empty(0, dtype=np.int16)

        # Stopwords: exact bigram (w2, w1) capped at <= cap; BOS (w1 < 0) stored under sentinel key (V<<16)|V
        keep2 = valid1 & (w2_sorted >= 0) & (is_sw[np.maximum(w1_sorted, 0)] == 1)
        keep_bos = w1_sorted < 0
        spos2 = np.nonzero(keep2 | keep_bos)[0].astype(np.int32)
        if len(spos2) > 0:
            w1_s = w1_sorted[spos2]
            w2_s = w2_sorted[spos2]
            bos_key = (np.int64(vocab_size) << 16) | np.int64(vocab_size)
            bg_keys = np.where(
                w1_s < 0,
                bos_key,
                (w2_s.astype(np.int64) << 16) | w1_s.astype(np.int64),
            )
            order2 = np.lexsort((orig_sorted[spos2], bg_keys))
            spos2 = spos2[order2]
            bg_keys = bg_keys[order2]
            (
                self.lex2_keys,
                self.lex2_offsets,
                self.lex2_pos,
                self.lex2_cid,
            ) = _build_lex2_csr_capped_numba(
                bg_keys, spos2, cid_sorted[spos2], cap
            )
        else:
            self.lex2_keys = np.empty(0, dtype=np.int64)
            self.lex2_offsets = np.zeros(1, dtype=np.int64)
            self.lex2_pos = np.empty(0, dtype=np.int32)
            self.lex2_cid = np.empty(0, dtype=np.int16)

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Build fp16 Voronoi+lexical datastore strictly on `train_docs`; tune 7 scalars on `dev_docs`."""
        configure_determinism(self.cfg.seed)
        if self.m3 is None:
            raise RuntimeError("MetricKNNPredictor requires a fitted M3 (`LogPMISVDPredictor`) instance.")
        self.vocab_size = int(vocab_size)

        # Unigram floor strictly on train_docs ONLY
        uni_cnt = np.zeros(vocab_size, dtype=np.float64)
        for d in train_docs:
            arr = np.asarray(d, dtype=np.int32)
            if len(arr) > 0:
                uni_cnt += np.bincount(arr, minlength=vocab_size)
        p_uni = (uni_cnt + 0.5) / (float(uni_cnt.sum()) + 0.5 * float(vocab_size))
        self.p_uni_t = torch.from_numpy(p_uni.astype(np.float32)).to(self._device)

        # L2-normalized token embedding slice from M3.V_tgt_np (top d_emb dims)
        v_raw = np.asarray(self.m3.V_tgt_np[:, : self.cfg.d_emb], dtype=np.float64)
        v_norm = np.sqrt((v_raw * v_raw).sum(axis=1, keepdims=True))
        v_unit = np.where(v_norm > 1e-8, v_raw / np.maximum(v_norm, 1e-8), 0.0)
        self.E_tok_np = np.ascontiguousarray(v_unit, dtype=np.float32)

        # Stream train_docs directly into pre-allocated fp16 datastore (bounded RAM!)
        n_db = sum(len(d) for d in train_docs)
        self.n_db = n_db
        d_knn = self.cfg.d_knn
        keys_fp16_np = np.empty((n_db, d_knn), dtype=np.float16)
        bnorms_fp16_np = np.empty((n_db, 3), dtype=np.float16)
        vals_np = np.empty(n_db, dtype=np.int32)
        w1_np = np.empty(n_db, dtype=np.int32)
        w2_np = np.empty(n_db, dtype=np.int32)

        pos = 0
        for d in train_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            ln = len(arr)
            if ln == 0:
                continue
            q_doc = self.m3.extract_doc_keys(arr)
            w1_d, w2_d = _build_prev_tokens_doc_numba(arr)
            k_d, bn_d = _build_block_keys_numba(
                q_doc, w1_d, w2_d, self.E_tok_np, self.cfg.d_q, self.cfg.d_emb
            )
            keys_fp16_np[pos : pos + ln] = k_d.astype(np.float16)
            bnorms_fp16_np[pos : pos + ln] = bn_d.astype(np.float16)
            vals_np[pos : pos + ln] = arr
            w1_np[pos : pos + ln] = w1_d
            w2_np[pos : pos + ln] = w2_d
            pos += ln

        # Deterministic Lloyd Voronoi clustering in fp32
        cents_np, cent_bn_np, cids_np = self._fit_deterministic_kmeans(keys_fp16_np, bnorms_fp16_np)
        c_act = cents_np.shape[0]
        self.n_clusters_actual = c_act

        # Reorder datastore contiguously by (cluster_id, orig_idx) so each cluster is sorted ascending!
        orig_raw = np.arange(n_db, dtype=np.int32)
        perm = np.lexsort((orig_raw, cids_np))
        keys_sorted = np.ascontiguousarray(keys_fp16_np[perm])
        bnorms_sorted = np.ascontiguousarray(bnorms_fp16_np[perm])
        vals_sorted = np.ascontiguousarray(vals_np[perm])
        orig_sorted = np.ascontiguousarray(orig_raw[perm])
        cids_sorted = np.ascontiguousarray(cids_np[perm])
        w1_sorted = np.ascontiguousarray(w1_np[perm])
        w2_sorted = np.ascontiguousarray(w2_np[perm])
        del keys_fp16_np, bnorms_fp16_np, vals_np, w1_np, w2_np, cids_np, orig_raw, perm

        c_counts = np.bincount(cids_sorted, minlength=c_act).astype(np.int64)
        c_offs = np.zeros(c_act + 1, dtype=np.int64)
        c_offs[1:] = np.cumsum(c_counts)
        self.cluster_offsets = c_offs

        # Build stopword-gated lexical inverted lists
        self._build_lexical_inverted_lists(w1_sorted, w2_sorted, cids_sorted, orig_sorted, vocab_size)
        del w1_sorted, w2_sorted, cids_sorted

        # Move compact datastore to target device
        self.keys_fp16 = torch.from_numpy(keys_sorted).to(self._device, dtype=torch.float16).contiguous()
        self.db_bnorms_fp16 = torch.from_numpy(bnorms_sorted).to(self._device, dtype=torch.float16).contiguous()
        self.vals_i32 = torch.from_numpy(vals_sorted).to(self._device, dtype=torch.int32).contiguous()
        self.orig_idx_i32 = torch.from_numpy(orig_sorted).to(self._device, dtype=torch.int32).contiguous()
        self.centroids_T = torch.from_numpy(np.ascontiguousarray(cents_np.T)).to(self._device, dtype=torch.float32).contiguous()
        self.cent_bnorms = torch.from_numpy(np.ascontiguousarray(cent_bn_np)).to(self._device, dtype=torch.float32).contiguous()
        del keys_sorted, bnorms_sorted, vals_sorted, orig_sorted

        # Tune <= 7 scalars on dev_docs ONLY via Powell
        self._tune_scalars_on_dev(dev_docs)

    def _query_datastore_topk(
        self,
        q_raw_fp32: torch.Tensor,
        q_bnorm_fp32: torch.Tensor,
        w_prev1_np: np.ndarray,
        w_prev2_np: np.ndarray,
        w_e1: float,
        w_e2: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact cluster-major Voronoi + zero-alloc deduplicated lexical top-K `(best_keys, best_vals)`."""
        assert (
            self.keys_fp16 is not None
            and self.db_bnorms_fp16 is not None
            and self.vals_i32 is not None
            and self.orig_idx_i32 is not None
            and self.centroids_T is not None
            and self.cent_bnorms is not None
        )
        dev = self._device
        b_cnt = q_raw_fp32.shape[0]
        k_top = min(int(self.cfg.top_k), max(1, self.n_db))
        if b_cnt == 0:
            return (
                torch.empty((0, k_top), dtype=torch.int64, device=dev),
                torch.empty((0, k_top), dtype=torch.int32, device=dev),
            )

        d_q = self.cfg.d_q
        d_e = self.cfg.d_emb
        we12 = float(w_e1) * float(w_e1)
        we22 = float(w_e2) * float(w_e2)
        w_vec = torch.tensor([1.0, we12, we22], dtype=torch.float32, device=dev)

        # Weighted query vector for exact dot products against unmodified fp16 datastore
        q_scaled = q_raw_fp32.clone()
        q_scaled[:, d_q : d_q + d_e] *= we12
        q_scaled[:, d_q + d_e :] *= we22
        norm_q = (q_bnorm_fp32 * w_vec[None, :]).sum(dim=1)  # (B,) fp32

        # 1. Exact centroid scoring (strict fp32 det_mm) -> top n_probe clusters (deterministic tie-break)
        n_probe = min(int(self.cfg.n_probe), self.n_clusters_actual)
        cent_dots = det_mm(q_scaled, self.centroids_T, self.cfg.det_chunk_rows)
        cent_norm = (self.cent_bnorms * w_vec[None, :]).sum(dim=1)
        cent_dist = norm_q[:, None] + cent_norm[None, :] - 2.0 * cent_dots
        c_ids_row = torch.arange(self.n_clusters_actual, dtype=torch.int64, device=dev)[None, :]
        c_keys = _pack_dist_key(cent_dist, c_ids_row)
        top_ck, _ = torch.topk(c_keys, k=n_probe, dim=1, largest=False, sorted=True)
        probed_cids = top_ck & 0x7FFFFFFF  # (B, n_probe) int64

        # 2. Cluster-major inverted dispatch (1 tiny CPU sync, 0 syncs inside loop!)
        probed_cids_np = probed_cids.cpu().numpy()
        unique_cids, group_offs, b_ids_sorted = _group_probed_clusters_numba(
            probed_cids_np, self.n_clusters_actual
        )
        b_ids_gpu = torch.from_numpy(b_ids_sorted).to(dev, dtype=torch.int64)

        best_keys = torch.full((b_cnt, k_top), _INF_KEY_I64, dtype=torch.int64, device=dev)
        best_vals = torch.zeros((b_cnt, k_top), dtype=torch.int32, device=dev)

        for i in range(len(unique_cids)):
            cid = int(unique_cids[i])
            cs = int(self.cluster_offsets[cid])
            ce = int(self.cluster_offsets[cid + 1])
            if cs >= ce:
                continue
            gs = int(group_offs[i])
            ge = int(group_offs[i + 1])
            b_sub = b_ids_gpu[gs:ge]
            q_sub = q_scaled[b_sub]

            # Upcast cluster slice ONCE for all queries hitting cid
            K_c = self.keys_fp16[cs:ce].float()
            dots_c = det_mm(q_sub, K_c.T, self.cfg.det_chunk_rows)
            norm_kc = (self.db_bnorms_fp16[cs:ce].float() * w_vec[None, :]).sum(dim=1)
            dist_c = norm_q[b_sub, None] + norm_kc[None, :] - 2.0 * dots_c
            cand_keys = _pack_dist_key(dist_c, self.orig_idx_i32[cs:ce].to(torch.int64)[None, :])

            k_take = min(k_top, ce - cs)
            tk_keys, tk_loc = torch.topk(cand_keys, k=k_take, dim=1, largest=False, sorted=True)
            tk_vals = self.vals_i32[cs:ce][tk_loc]

            merged_k = torch.cat([best_keys[b_sub], tk_keys], dim=1)
            merged_v = torch.cat([best_vals[b_sub], tk_vals], dim=1)
            nk, nloc = torch.topk(merged_k, k=k_top, dim=1, largest=False, sorted=True)
            best_keys[b_sub] = nk
            best_vals[b_sub] = torch.gather(merged_v, 1, nloc)

        # 3. Exact lexical inverted list + ZERO-ALLOC exact deduplication (`lex_cid in probed_cids`)
        lex_pos_np, lex_cid_np, lex_q_np, lex_slot_np, max_l = _lookup_lex_slices_numba(
            np.ascontiguousarray(w_prev1_np, dtype=np.int32),
            np.ascontiguousarray(w_prev2_np, dtype=np.int32),
            self.is_stopword,
            self.lex1_offsets,
            self.lex1_pos,
            self.lex1_cid,
            self.lex2_keys,
            self.lex2_offsets,
            self.lex2_pos,
            self.lex2_cid,
        )
        total_l = len(lex_pos_np)
        if total_l > 0 and max_l > 0:
            lex_keys_buf = torch.full((b_cnt, max_l), _INF_KEY_I64, dtype=torch.int64, device=dev)
            lex_vals_buf = torch.zeros((b_cnt, max_l), dtype=torch.int32, device=dev)
            inf_key_t = torch.tensor(_INF_KEY_I64, dtype=torch.int64, device=dev)
            l_chunk = int(self.cfg.lex_eval_chunk)
            use_f64 = use_f64_inference(dev)

            for s0 in range(0, total_l, l_chunk):
                s1 = min(total_l, s0 + l_chunk)
                pos_c = torch.from_numpy(lex_pos_np[s0:s1]).to(dev, dtype=torch.int64)
                cid_c = torch.from_numpy(lex_cid_np[s0:s1]).to(dev, dtype=torch.int64)
                q_c = torch.from_numpy(lex_q_np[s0:s1]).to(dev, dtype=torch.int64)
                sl_c = torch.from_numpy(lex_slot_np[s0:s1]).to(dev, dtype=torch.int64)

                K_l = self.keys_fp16[pos_c].float()
                q_l = q_scaled[q_c]
                if use_f64:
                    dots_l = (q_l.double() * K_l.double()).sum(dim=-1).float()
                else:
                    dots_l = (q_l * K_l).sum(dim=-1)
                norm_kl = (self.db_bnorms_fp16[pos_c].float() * w_vec[None, :]).sum(dim=1)
                dist_l = norm_q[q_c] + norm_kl - 2.0 * dots_l

                # Zero-alloc exact dedup: mask candidates whose cluster was already scanned in Voronoi
                is_dup = (cid_c[:, None] == probed_cids[q_c]).any(dim=-1)
                ck_l = _pack_dist_key(dist_l, self.orig_idx_i32[pos_c].to(torch.int64))
                ck_l = torch.where(is_dup, inf_key_t, ck_l)

                lex_keys_buf[q_c, sl_c] = ck_l
                lex_vals_buf[q_c, sl_c] = self.vals_i32[pos_c]

            k_lex = min(k_top, max_l)
            lk, lloc = torch.topk(lex_keys_buf, k=k_lex, dim=1, largest=False, sorted=True)
            lv = torch.gather(lex_vals_buf, 1, lloc)
            merged_k = torch.cat([best_keys, lk], dim=1)
            merged_v = torch.cat([best_vals, lv], dim=1)
            best_keys, nloc = torch.topk(merged_k, k=k_top, dim=1, largest=False, sorted=True)
            best_vals = torch.gather(merged_v, 1, nloc)

        return best_keys, best_vals

    def _scatter_topk_to_probs(
        self,
        best_keys: torch.Tensor,
        best_vals: torch.Tensor,
        tau: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic softmax + collision-free loop-over-K scatter -> `(p (B, V), has_any (B,))`."""
        dev = self._device
        b_cnt, k_len = best_keys.shape
        use_f64 = use_f64_inference(dev)
        acc_dtype = torch.float64 if use_f64 else torch.float32
        p_out = torch.zeros((b_cnt, self.vocab_size), dtype=acc_dtype, device=dev)
        if b_cnt == 0 or k_len == 0:
            return p_out, torch.zeros((b_cnt,), dtype=torch.bool, device=dev)

        valid = best_keys < _INF_KEY_I64
        has_any = valid.any(dim=1)
        dists = ((best_keys >> 31).to(torch.int32)).view(torch.float32)
        if use_f64:
            scores = (-dists.double()) / float(tau)
            scores = scores.masked_fill(~valid, -1e30)
            weights = F.softmax(scores, dim=-1)
        else:
            scores = (-dists) / float(tau)
            scores = scores.masked_fill(~valid, -1e30)
            weights = F.softmax(scores, dim=-1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))

        row_idx = torch.arange(b_cnt, dtype=torch.int64, device=dev)
        for k_i in range(k_len):
            p_out[row_idx, best_vals[:, k_i].long()] += weights[:, k_i]
        return p_out, has_any

    def _hopfield_doc_topk(
        self,
        keys_fp16_doc: torch.Tensor,
        bnorms_fp16_doc: torch.Tensor,
        doc_tokens_t: torch.Tensor,
        w_e1: float,
        w_e2: float,
        recency_decay: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal In-Article Continuous Hopfield (`s <= t - 2`, i.e., `u in [max(1,t-W), t-1]`).

        For `t <= 1`, returns all `_INF_KEY_I64` (empty / zero mass).
        """
        dev = self._device
        n = keys_fp16_doc.shape[0]
        k_hop = int(self.cfg.hop_top_k)
        out_k = torch.full((n, k_hop), _INF_KEY_I64, dtype=torch.int64, device=dev)
        out_v = torch.zeros((n, k_hop), dtype=torch.int32, device=dev)
        if n <= 2:
            return out_k, out_v

        d_q = self.cfg.d_q
        d_e = self.cfg.d_emb
        we12 = float(w_e1) * float(w_e1)
        we22 = float(w_e2) * float(w_e2)
        w_vec = torch.tensor([1.0, we12, we22], dtype=torch.float32, device=dev)
        w_hop = int(self.cfg.max_hop_ctx)
        use_f64 = use_f64_inference(dev)

        keys_f32 = keys_fp16_doc.float()
        bn_f32 = bnorms_fp16_doc.float()
        norm_all = (bn_f32 * w_vec[None, :]).sum(dim=1)  # (N,)

        q_scaled = keys_f32.clone()
        q_scaled[:, d_q : d_q + d_e] *= we12
        q_scaled[:, d_q + d_e :] *= we22

        # Compute per-query tile [t0:t1) against exact causal window [max(1, t0-W), t1-1).
        # Use tile <= 32 so contiguous (M_t, M_u, d_knn) stays <= 34 MB VRAM and executes the
        # identical row-independent reduction kernel as `_step_hopfield_topk` (0-ULP CUDA parity).
        tile = min(int(self.cfg.doc_query_chunk), 32)
        inf_key_t = torch.tensor(_INF_KEY_I64, dtype=torch.int64, device=dev)
        for t0 in range(2, n, tile):
            t1 = min(n, t0 + tile)
            u_lo = max(1, t0 - w_hop)
            u_hi = t1 - 1  # strictly <= t1 - 1
            if u_hi <= u_lo:
                continue
            u_idx = torch.arange(u_lo, u_hi, dtype=torch.int64, device=dev)  # (M_u,)
            t_idx = torch.arange(t0, t1, dtype=torch.int64, device=dev)      # (M_t,)
            # Strict causality: 1 <= u <= t - 1 <=> 0 <= s <= t - 2 AND t - u <= w_hop
            age = t_idx[:, None] - u_idx[None, :]  # (M_t, M_u)
            valid = (age >= 1) & (age <= w_hop)

            K_u = keys_f32[u_lo:u_hi]  # (M_u, d_knn)
            if use_f64:
                dots = (q_scaled[t0:t1, None, :].double() * K_u[None, :, :].double()).sum(dim=-1).float()
            else:
                dots = (q_scaled[t0:t1, None, :] * K_u[None, :, :]).sum(dim=-1)
            dist = (norm_all[t0:t1, None] + norm_all[None, u_lo:u_hi] - 2.0 * dots).clamp_min(0.0)
            if recency_decay != 0.0:
                age_clamped = age.clamp_min(1).float()
                dist = dist + float(recency_decay) * torch.log1p(age_clamped)

            ck = _pack_dist_key(dist, u_idx[None, :])
            ck = torch.where(valid, ck, inf_key_t)

            k_take = min(k_hop, u_hi - u_lo)
            tk, tloc = torch.topk(ck, k=k_take, dim=1, largest=False, sorted=True)
            out_k[t0:t1, :k_take] = tk
            out_v[t0:t1, :k_take] = doc_tokens_t[u_lo:u_hi][tloc]

        return out_k, out_v

    def _combine_knn_hop_uni(
        self,
        p_knn: torch.Tensor,
        has_knn: torch.Tensor,
        p_hop: torch.Tensor,
        has_hop: torch.Tensor,
        mix_hop: float,
        eps_uni: float,
    ) -> torch.Tensor:
        """Combine datastore kNN + In-Article Hopfield + unigram floor -> exact normalized fp32."""
        assert self.p_uni_t is not None
        use_f64 = use_f64_inference(p_knn.device)
        uni = self.p_uni_t.double()[None, :] if use_f64 else self.p_uni_t[None, :]
        base = torch.where(has_knn[:, None], p_knn, uni)
        if mix_hop > 0.0:
            blended = (1.0 - float(mix_hop)) * base + float(mix_hop) * p_hop
            p_ret = torch.where(has_hop[:, None], blended, base)
        else:
            p_ret = base
        p_out = (1.0 - float(eps_uni)) * p_ret + float(eps_uni) * uni
        p_out = p_out / p_out.sum(dim=-1, keepdim=True).clamp_min(1e-15)
        return p_out.float()

    def _tune_scalars_on_dev(self, dev_docs: list[np.ndarray]) -> None:
        """Tune 4 scalars `(w_e1, tau_knn, mix_hop, eps_uni)` strictly on `dev_docs` via Powell."""
        assert self.m3 is not None
        # Collect bounded dev slice (strictly from dev_docs!)
        dev_slice_docs: list[np.ndarray] = []
        dev_keys_raw: list[np.ndarray] = []
        dev_bnorms: list[np.ndarray] = []
        dev_w1: list[np.ndarray] = []
        dev_w2: list[np.ndarray] = []
        tot = 0
        for d in dev_docs:
            if tot >= self.cfg.dev_tune_max_tokens:
                break
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            take = min(len(arr), self.cfg.dev_tune_max_tokens - tot)
            sub = arr[:take]
            q_d = self.m3.extract_doc_keys(sub)
            w1_d, w2_d = _build_prev_tokens_doc_numba(sub)
            k_d, bn_d = _build_block_keys_numba(
                q_d, w1_d, w2_d, self.E_tok_np, self.cfg.d_q, self.cfg.d_emb
            )
            dev_slice_docs.append(sub)
            # Match exact fp16 quantization used in inference
            dev_keys_raw.append(k_d.astype(np.float16).astype(np.float32))
            dev_bnorms.append(bn_d.astype(np.float16).astype(np.float32))
            dev_w1.append(w1_d)
            dev_w2.append(w2_d)
            tot += take

        if tot == 0:
            self.n_tuned_scalars = 4
            return

        dev = self._device
        K_all_t = torch.from_numpy(np.concatenate(dev_keys_raw, axis=0)).to(dev, dtype=torch.float32)
        BN_all_t = torch.from_numpy(np.concatenate(dev_bnorms, axis=0)).to(dev, dtype=torch.float32)
        W1_all = np.concatenate(dev_w1, axis=0)
        W2_all = np.concatenate(dev_w2, axis=0)
        Y_all = np.concatenate(dev_slice_docs, axis=0)
        Y_all_t = torch.from_numpy(Y_all.astype(np.int64)).to(dev)
        doc_tensors = [
            (
                torch.from_numpy(k_d.astype(np.float16)).to(dev),
                torch.from_numpy(bn_d.astype(np.float16)).to(dev),
                torch.from_numpy(sub).to(dev, dtype=torch.int32),
            )
            for k_d, bn_d, sub in zip(dev_keys_raw, dev_bnorms, dev_slice_docs)
        ]

        cached_metric: dict[float, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        rec_fix = float(self.recency_decay)

        def _get_topk(we1: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            key = round(we1, 3)
            if key not in cached_metric:
                if len(cached_metric) > 3:
                    cached_metric.clear()
                we2 = 0.5 * we1
                bk_list: list[torch.Tensor] = []
                bv_list: list[torch.Tensor] = []
                q_chunk = self.cfg.doc_query_chunk
                for s0 in range(0, tot, q_chunk):
                    s1 = min(tot, s0 + q_chunk)
                    bk, bv = self._query_datastore_topk(
                        K_all_t[s0:s1], BN_all_t[s0:s1], W1_all[s0:s1], W2_all[s0:s1], we1, we2
                    )
                    bk_list.append(bk)
                    bv_list.append(bv)
                hk_list: list[torch.Tensor] = []
                hv_list: list[torch.Tensor] = []
                for kd_t, bnd_t, dt_t in doc_tensors:
                    hk, hv = self._hopfield_doc_topk(kd_t, bnd_t, dt_t, we1, we2, rec_fix)
                    hk_list.append(hk)
                    hv_list.append(hv)
                cached_metric[key] = (
                    torch.cat(bk_list, dim=0),
                    torch.cat(bv_list, dim=0),
                    torch.cat(hk_list, dim=0),
                    torch.cat(hv_list, dim=0),
                )
            return cached_metric[key]

        def _eval_with_metric(we1: float, log_tau: float, mix_h: float, log_eps: float) -> float:
            tau_k = float(math.exp(np.clip(log_tau, math.log(0.02), math.log(3.0))))
            tau_h = 0.8 * tau_k
            m_hop = float(np.clip(mix_h, 0.0, 0.85))
            eps_u = float(math.exp(np.clip(log_eps, math.log(1e-4), math.log(0.65))))
            bk_all, bv_all, hk_all, hv_all = _get_topk(we1)

            tot_nll = 0.0
            e_chunk = self.cfg.doc_query_chunk
            for s0 in range(0, tot, e_chunk):
                s1 = min(tot, s0 + e_chunk)
                pk, has_k = self._scatter_topk_to_probs(bk_all[s0:s1], bv_all[s0:s1], tau_k)
                ph, has_h = self._scatter_topk_to_probs(hk_all[s0:s1], hv_all[s0:s1], tau_h)
                probs = self._combine_knn_hop_uni(pk, has_k, ph, has_h, m_hop, eps_u)
                yt = Y_all_t[s0:s1]
                pt = probs[torch.arange(s1 - s0, device=dev), yt].double().clamp_min(1e-12)
                tot_nll += float((-torch.log(pt)).sum().item())
            return tot_nll / max(tot, 1)

        # Scalar 1: metric weight w_e1 (with w_e2 = 0.5 * w_e1) over 3 fast grid probes
        best_we1 = 0.70
        best_nll = float("inf")
        for cand_w1 in (0.40, 0.70, 1.10):
            val = _eval_with_metric(cand_w1, math.log(0.18), 0.25, math.log(0.03))
            if val < best_nll:
                best_nll = val
                best_we1 = cand_w1

        # Scalars 2..4: Powell on (log_tau_knn, mix_hop, log_eps_uni) reusing cached top-K!
        _get_topk(best_we1)

        def _eval_3(p3: np.ndarray) -> float:
            return _eval_with_metric(best_we1, float(p3[0]), float(p3[1]), float(p3[2]))

        bounds_3 = [
            (math.log(0.02), math.log(3.0)),
            (0.0, 0.85),
            (math.log(1e-4), math.log(0.65)),
        ]
        res = scipy.optimize.minimize(
            _eval_3,
            x0=np.array([math.log(0.18), 0.25, math.log(0.03)], dtype=np.float64),
            method="Powell",
            bounds=bounds_3,
            options={"maxiter": 4, "maxfev": 48, "xtol": 2e-2, "ftol": 5e-4},
        )
        p3 = res.x
        self.w_e1 = float(best_we1)
        self.w_e2 = float(0.5 * best_we1)
        self.tau_knn = float(math.exp(np.clip(p3[0], math.log(0.02), math.log(3.0))))
        self.tau_hop = float(0.8 * self.tau_knn)
        self.mix_hop = float(np.clip(p3[1], 0.0, 0.85))
        self.eps_uni = float(math.exp(np.clip(p3[2], math.log(1e-4), math.log(0.65))))
        self.n_tuned_scalars = 4

    # -----------------------------------------------------------------------
    # Diagnostics (for Unit Testing Dedup, Stopword Cap & Tie-Breaking)
    # -----------------------------------------------------------------------

    def debug_query_doc_topk(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(top_orig_idx (N, K) int32, top_dists (N, K) fp32)` for test assertions."""
        assert self.m3 is not None
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        q_doc = self.m3.extract_doc_keys(arr)
        w1, w2 = _build_prev_tokens_doc_numba(arr)
        k_d, bn_d = _build_block_keys_numba(
            q_doc, w1, w2, self.E_tok_np, self.cfg.d_q, self.cfg.d_emb
        )
        k_t = torch.from_numpy(k_d.astype(np.float16).astype(np.float32)).to(self._device)
        bn_t = torch.from_numpy(bn_d.astype(np.float16).astype(np.float32)).to(self._device)
        bk, _ = self._query_datastore_topk(k_t, bn_t, w1, w2, self.w_e1, self.w_e2)
        valid = bk < _INF_KEY_I64
        orig = torch.where(valid, (bk & 0x7FFFFFFF).to(torch.int32), torch.tensor(-1, dtype=torch.int32, device=self._device))
        dists = ((bk >> 31).to(torch.int32)).view(torch.float32)
        return orig.cpu().numpy(), dists.cpu().numpy()

    # -----------------------------------------------------------------------
    # Predictor Protocol: Batch Doc Pass & Lockstep Streaming
    # -----------------------------------------------------------------------

    def predict_doc_probs_from_keys(
        self, doc_tokens: np.ndarray, q_doc: np.ndarray
    ) -> np.ndarray:
        """Compute exact `(N, V) fp32` probs reusing already-computed `M3_res` keys `q_doc`."""
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        w1, w2 = _build_prev_tokens_doc_numba(arr)
        k_d, bn_d = _build_block_keys_numba(
            q_doc, w1, w2, self.E_tok_np, self.cfg.d_q, self.cfg.d_emb
        )
        k_fp16_t = torch.from_numpy(k_d.astype(np.float16)).to(self._device)
        bn_fp16_t = torch.from_numpy(bn_d.astype(np.float16)).to(self._device)
        doc_t = torch.from_numpy(arr).to(self._device, dtype=torch.int32)

        hk_all, hv_all = self._hopfield_doc_topk(
            k_fp16_t, bn_fp16_t, doc_t, self.w_e1, self.w_e2, self.recency_decay
        )
        k_f32_t = k_fp16_t.float()
        bn_f32_t = bn_fp16_t.float()

        p_out = np.empty((n, self.vocab_size), dtype=np.float32)
        q_chunk = self.cfg.doc_query_chunk
        for s0 in range(0, n, q_chunk):
            s1 = min(n, s0 + q_chunk)
            bk, bv = self._query_datastore_topk(
                k_f32_t[s0:s1], bn_f32_t[s0:s1], w1[s0:s1], w2[s0:s1], self.w_e1, self.w_e2
            )
            pk, has_k = self._scatter_topk_to_probs(bk, bv, self.tau_knn)
            ph, has_h = self._scatter_topk_to_probs(hk_all[s0:s1], hv_all[s0:s1], self.tau_hop)
            probs = self._combine_knn_hop_uni(pk, has_k, ph, has_h, self.mix_hop, self.eps_uni)
            p_out[s0:s1] = probs.cpu().numpy()
        return p_out

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        assert self.m3 is not None
        q_doc = self.m3.extract_doc_keys(doc_tokens)
        return self.predict_doc_probs_from_keys(doc_tokens, q_doc)

    def reset_batch(self, batch_size: int, *, reset_m3: bool = True) -> None:
        if reset_m3 and self.m3 is not None:
            self.m3.reset_batch(batch_size)
        self._batch_size = int(batch_size)
        self._step_pos = np.zeros(self._batch_size, dtype=np.int32)
        self._w_prev1 = np.full(self._batch_size, -1, dtype=np.int32)
        self._w_prev2 = np.full(self._batch_size, -1, dtype=np.int32)
        w_hop = int(self.cfg.max_hop_ctx)
        self._hop_keys_fp16 = torch.zeros(
            (self._batch_size, w_hop, self.cfg.d_knn), dtype=torch.float16, device=self._device
        )
        self._hop_bnorms_fp16 = torch.zeros(
            (self._batch_size, w_hop, 3), dtype=torch.float16, device=self._device
        )
        self._hop_vals = torch.zeros((self._batch_size, w_hop), dtype=torch.int32, device=self._device)
        self._hop_u_pos = torch.zeros((self._batch_size, w_hop), dtype=torch.int32, device=self._device)
        self._hop_count = np.zeros(self._batch_size, dtype=np.int32)
        self._hop_head = np.zeros(self._batch_size, dtype=np.int32)
        self._last_step_key_fp16 = torch.zeros(
            (self._batch_size, self.cfg.d_knn), dtype=torch.float16, device=self._device
        )
        self._last_step_bn_fp16 = torch.zeros(
            (self._batch_size, 3), dtype=torch.float16, device=self._device
        )
        self._has_last_key = np.zeros(self._batch_size, dtype=np.bool_)

    def _step_hopfield_topk(
        self,
        idx_np: np.ndarray,
        q_raw_fp32: torch.Tensor,
        q_bn_fp32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact streaming counterpart of `_hopfield_doc_topk` (`u in [max(1,t-W), t-1]`, empty for `t<=1`)."""
        assert (
            self._step_pos is not None
            and self._hop_keys_fp16 is not None
            and self._hop_bnorms_fp16 is not None
            and self._hop_vals is not None
            and self._hop_u_pos is not None
            and self._hop_count is not None
        )
        dev = self._device
        b_act = len(idx_np)
        k_hop = int(self.cfg.hop_top_k)
        out_k = torch.full((b_act, k_hop), _INF_KEY_I64, dtype=torch.int64, device=dev)
        out_v = torch.zeros((b_act, k_hop), dtype=torch.int32, device=dev)
        if b_act == 0:
            return out_k, out_v

        counts = self._hop_count[idx_np]
        max_cnt = int(counts.max()) if len(counts) > 0 else 0
        if max_cnt == 0:
            return out_k, out_v

        d_q = self.cfg.d_q
        d_e = self.cfg.d_emb
        we12 = float(self.w_e1) * float(self.w_e1)
        we22 = float(self.w_e2) * float(self.w_e2)
        w_vec = torch.tensor([1.0, we12, we22], dtype=torch.float32, device=dev)
        use_f64 = use_f64_inference(dev)
        inf_key_t = torch.tensor(_INF_KEY_I64, dtype=torch.int64, device=dev)

        q_scaled = q_raw_fp32.clone()
        q_scaled[:, d_q : d_q + d_e] *= we12
        q_scaled[:, d_q + d_e :] *= we22
        norm_q = (q_bn_fp32 * w_vec[None, :]).sum(dim=1)  # (B_act,)

        idx_t = torch.from_numpy(idx_np).to(dev, dtype=torch.int64)
        t_cur_all = torch.from_numpy(self._step_pos[idx_np].astype(np.int64)).to(dev)
        cnt_all = torch.from_numpy(counts.astype(np.int64)).to(dev)
        slot_arange = torch.arange(max_cnt, dtype=torch.int64, device=dev)[None, :]
        k_take = min(k_hop, max_cnt)

        # Chunk over active batch rows (<= 32) so contiguous (b_sub, max_cnt, d_knn) stays
        # <= 34 MB VRAM and executes the identical row-independent reduction kernel as `_hopfield_doc_topk`.
        b_chunk = 32
        for b0 in range(0, b_act, b_chunk):
            b1 = min(b_act, b0 + b_chunk)
            idx_sub = idx_t[b0:b1]
            K_h = self._hop_keys_fp16[idx_sub, :max_cnt].float()
            BN_h = self._hop_bnorms_fp16[idx_sub, :max_cnt].float()
            V_h = self._hop_vals[idx_sub, :max_cnt]
            U_h = self._hop_u_pos[idx_sub, :max_cnt].to(torch.int64)
            t_cur = t_cur_all[b0:b1]
            cnt_t = cnt_all[b0:b1]
            valid = (slot_arange < cnt_t[:, None]) & (t_cur[:, None] >= 2)

            if use_f64:
                dots = (q_scaled[b0:b1, None, :].double() * K_h.double()).sum(dim=-1).float()
            else:
                dots = (q_scaled[b0:b1, None, :] * K_h).sum(dim=-1)
            norm_h = (BN_h * w_vec[None, None, :]).sum(dim=-1)
            dist = (norm_q[b0:b1, None] + norm_h - 2.0 * dots).clamp_min(0.0)
            if self.recency_decay != 0.0:
                age = (t_cur[:, None] - U_h).clamp_min(1).float()
                dist = dist + float(self.recency_decay) * torch.log1p(age)

            ck = _pack_dist_key(dist, U_h)
            ck = torch.where(valid, ck, inf_key_t)

            tk, tloc = torch.topk(ck, k=k_take, dim=1, largest=False, sorted=True)
            out_k[b0:b1, :k_take] = tk
            out_v[b0:b1, :k_take] = torch.gather(V_h, 1, tloc)
        return out_k, out_v

    def step_predict_batch_from_keys(
        self, active_idx: np.ndarray, q_step: np.ndarray
    ) -> np.ndarray:
        """Streaming prediction reusing already-computed `M3_res` step keys `q_step (B_act, r)`."""
        assert (
            self._w_prev1 is not None
            and self._w_prev2 is not None
            and self._last_step_key_fp16 is not None
            and self._last_step_bn_fp16 is not None
            and self._has_last_key is not None
        )
        idx_np = np.asarray(active_idx, dtype=np.int64)
        b_act = len(idx_np)
        if b_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        w1_sub = self._w_prev1[idx_np]
        w2_sub = self._w_prev2[idx_np]
        k_d, bn_d = _build_block_keys_numba(
            np.ascontiguousarray(q_step, dtype=np.float32),
            w1_sub,
            w2_sub,
            self.E_tok_np,
            self.cfg.d_q,
            self.cfg.d_emb,
        )
        k_fp16_t = torch.from_numpy(k_d.astype(np.float16)).to(self._device)
        bn_fp16_t = torch.from_numpy(bn_d.astype(np.float16)).to(self._device)

        idx_t = torch.from_numpy(idx_np).to(self._device, dtype=torch.int64)
        self._last_step_key_fp16[idx_t] = k_fp16_t
        self._last_step_bn_fp16[idx_t] = bn_fp16_t
        self._has_last_key[idx_np] = True

        k_f32_t = k_fp16_t.float()
        bn_f32_t = bn_fp16_t.float()

        bk, bv = self._query_datastore_topk(k_f32_t, bn_f32_t, w1_sub, w2_sub, self.w_e1, self.w_e2)
        pk, has_k = self._scatter_topk_to_probs(bk, bv, self.tau_knn)
        hk, hv = self._step_hopfield_topk(idx_np, k_f32_t, bn_f32_t)
        ph, has_h = self._scatter_topk_to_probs(hk, hv, self.tau_hop)
        probs = self._combine_knn_hop_uni(pk, has_k, ph, has_h, self.mix_hop, self.eps_uni)
        return probs.cpu().numpy()

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        assert self.m3 is not None
        q_step = self.m3.step_keys_batch(active_idx)
        return self.step_predict_batch_from_keys(active_idx, q_step)

    def step_observe_batch(
        self, active_idx: np.ndarray, tokens: np.ndarray, *, observe_m3: bool = True
    ) -> None:
        assert (
            self._step_pos is not None
            and self._w_prev1 is not None
            and self._w_prev2 is not None
            and self._hop_keys_fp16 is not None
            and self._hop_bnorms_fp16 is not None
            and self._hop_vals is not None
            and self._hop_u_pos is not None
            and self._hop_count is not None
            and self._hop_head is not None
            and self._last_step_key_fp16 is not None
            and self._last_step_bn_fp16 is not None
            and self._has_last_key is not None
        )
        idx_np = np.asarray(active_idx, dtype=np.int64)
        toks_np = np.asarray(tokens, dtype=np.int32)
        b_act = len(idx_np)
        if b_act == 0:
            return

        # Defensive safeguard if caller skipped step_predict_batch before observing at pos >= 1
        need_key = (~self._has_last_key[idx_np]) & (self._step_pos[idx_np] >= 1)
        if np.any(need_key) and self.m3 is not None:
            miss_slots = idx_np[need_key]
            q_miss = self.m3.step_keys_batch(miss_slots)
            k_m, bn_m = _build_block_keys_numba(
                q_miss,
                self._w_prev1[miss_slots],
                self._w_prev2[miss_slots],
                self.E_tok_np,
                self.cfg.d_q,
                self.cfg.d_emb,
            )
            mt = torch.from_numpy(miss_slots).to(self._device, dtype=torch.int64)
            self._last_step_key_fp16[mt] = torch.from_numpy(k_m.astype(np.float16)).to(self._device)
            self._last_step_bn_fp16[mt] = torch.from_numpy(bn_m.astype(np.float16)).to(self._device)
            self._has_last_key[miss_slots] = True

        # Push observed (k_u, w_u) strictly for u = pos >= 1 (so t <= 1 has empty Hopfield!)
        w_hop = int(self.cfg.max_hop_ctx)
        push_slots: list[int] = []
        push_ring_pos: list[int] = []
        push_vals: list[int] = []
        push_upos: list[int] = []
        for i in range(b_act):
            slot = int(idx_np[i])
            tok = int(toks_np[i])
            u_pos = int(self._step_pos[slot])
            if u_pos >= 1:
                r_pos = int(self._hop_head[slot])
                push_slots.append(slot)
                push_ring_pos.append(r_pos)
                push_vals.append(tok)
                push_upos.append(u_pos)
                self._hop_head[slot] = (r_pos + 1) % w_hop
                if self._hop_count[slot] < w_hop:
                    self._hop_count[slot] += 1
            self._w_prev2[slot] = self._w_prev1[slot]
            self._w_prev1[slot] = tok
            self._step_pos[slot] = u_pos + 1
            self._has_last_key[slot] = False

        if push_slots:
            ps_t = torch.tensor(push_slots, dtype=torch.int64, device=self._device)
            rp_t = torch.tensor(push_ring_pos, dtype=torch.int64, device=self._device)
            pv_t = torch.tensor(push_vals, dtype=torch.int32, device=self._device)
            pu_t = torch.tensor(push_upos, dtype=torch.int32, device=self._device)
            self._hop_keys_fp16[ps_t, rp_t] = self._last_step_key_fp16[ps_t]
            self._hop_bnorms_fp16[ps_t, rp_t] = self._last_step_bn_fp16[ps_t]
            self._hop_vals[ps_t, rp_t] = pv_t
            self._hop_u_pos[ps_t, rp_t] = pu_t

        if observe_m3 and self.m3 is not None:
            self.m3.step_observe_batch(idx_np, toks_np)


@numba.njit(cache=False)
def _accum_centroids_numba(x: np.ndarray, assign: np.ndarray, sums: np.ndarray) -> None:
    n, d = x.shape
    for i in range(n):
        c = assign[i]
        for j in range(d):
            sums[c, j] += np.float64(x[i, j])


@numba.njit(cache=False)
def _accum_bnorms_numba(bn: np.ndarray, assign: np.ndarray, sums: np.ndarray) -> None:
    n = bn.shape[0]
    for i in range(n):
        c = assign[i]
        sums[c, 0] += np.float64(bn[i, 0])
        sums[c, 1] += np.float64(bn[i, 1])
        sums[c, 2] += np.float64(bn[i, 2])
