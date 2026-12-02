"""Tier-0 Word-Boundary Constituent-Piece Modified Kneser-Ney Predictor (`s6_wkn`) & Shared Constituent Tables.

Strictly Tier-0 (zero gradients, zero backprop, zero SGD, zero tuned scalars):
- `split_token_pieces`: deterministic lossless whitespace-run splitter (`re.findall(rb'[^ \\n]+[ \\n]*|[ \\n]+', tok)`),
  preserving exact `b"".join(pieces) == tok_bytes` while keeping multi-token headings (`= = =`) inside the piece window.
- `VocabPieceMap` & `build_vocab_piece_map`: maps every BPE token to its constituent piece sequence, first/last piece IDs,
  multi-word flag `is_mw`, `valid_first_mask`, and shared constituent IDs (`>= 2` BPE tokens) for zero-collinearity
  standalone -> multi-word transfer in ACBL v2 (`V_first`, `V_last`, `U_first`, `U_last`, `Q_last`).
- `WordBoundaryKNPredictor`: fits exact collision-free Modified Kneser-Ney (`max_order` 1..6, default 5) strictly on the
  decomposed constituent-piece stream of `fit_docs`, combines with fit-only Laplace-smoothed `P_fit(w | p_1(w))`,
  explicitly renormalizes `P_WordKN` over `valid_first_mask` (guaranteeing exact `|sum(p) - 1.0| < 1e-12` even when
  non-first pieces such as `b'Zealand '` exist), and achieves exact `0.0` ULP batch == stream parity.
"""

from __future__ import annotations

import gc
import re
from dataclasses import dataclass
from typing import Sequence

import numba
import numpy as np

from .cache_kn6 import (
    _bsearch_u16_u64,
    _bsearch_u64,
    _build_order6_numba,
    _dispatch_nogil_chunks,
)
from .kn5 import _build_order1_numba, _build_order_n_numba

_PIECE_RE = re.compile(rb"[^ \n]+[ \n]*|[ \n]+")


def split_token_pieces(tok_bytes: bytes) -> list[bytes]:
    """Deterministically split a BPE token byte string into lossless whitespace-run pieces."""
    b = bytes(tok_bytes)
    if len(b) == 0:
        return [b""]
    pieces = _PIECE_RE.findall(b)
    if b"".join(pieces) != b:
        raise ValueError(f"Non-lossless piece split for token bytes {b!r}")
    return pieces


@dataclass
class VocabPieceMap:
    """Lossless constituent-piece decomposition + shared first/last constituent tables for BPE vocab."""

    vocab_size: int
    n_pieces: int
    piece_bytes: list[bytes]
    pieces_by_tok: list[tuple[int, ...]]
    first_piece_id: np.ndarray     # (V,) int32
    last_piece_id: np.ndarray      # (V,) int32
    is_mw: np.ndarray              # (V,) uint8 (1 iff len(pieces) >= 2)
    valid_first_mask: np.ndarray   # (n_pieces,) bool
    n_shared_first: int
    shared_first_id: np.ndarray    # (V,) int32 (-1 if piece appears as first_piece in < 2 tokens)
    n_shared_last: int
    shared_last_id: np.ndarray     # (V,) int32 (-1 if piece appears as last_piece in < 2 tokens)
    tok_piece_offsets: np.ndarray  # (V + 1,) int32 CSR offsets into tok_piece_flat
    tok_piece_flat: np.ndarray     # (total_tok_pieces,) int32 flattened piece IDs per token


def build_vocab_piece_map(vocab_bytes: Sequence[bytes]) -> VocabPieceMap:
    """Build deterministic lossless constituent-piece & shared first/last tables over `vocab_bytes`."""
    V = len(vocab_bytes)
    piece_to_id: dict[bytes, int] = {}
    piece_bytes: list[bytes] = []
    pieces_by_tok: list[tuple[int, ...]] = []

    first_piece_id = np.empty(V, dtype=np.int32)
    last_piece_id = np.empty(V, dtype=np.int32)
    is_mw = np.zeros(V, dtype=np.uint8)
    tok_piece_offsets = np.zeros(V + 1, dtype=np.int32)
    flat_ids: list[int] = []

    for w in range(V):
        raw_pieces = split_token_pieces(bytes(vocab_bytes[w]))
        ids: list[int] = []
        for p in raw_pieces:
            pid = piece_to_id.get(p)
            if pid is None:
                pid = len(piece_bytes)
                piece_to_id[p] = pid
                piece_bytes.append(p)
            ids.append(pid)
        t_ids = tuple(ids)
        pieces_by_tok.append(t_ids)
        first_piece_id[w] = np.int32(t_ids[0])
        last_piece_id[w] = np.int32(t_ids[-1])
        if len(t_ids) >= 2:
            is_mw[w] = np.uint8(1)
        flat_ids.extend(ids)
        tok_piece_offsets[w + 1] = np.int32(len(flat_ids))

    n_pieces = len(piece_bytes)
    first_counts = np.bincount(first_piece_id, minlength=n_pieces) if V > 0 else np.zeros(0, dtype=np.int64)
    last_counts = np.bincount(last_piece_id, minlength=n_pieces) if V > 0 else np.zeros(0, dtype=np.int64)
    valid_first_mask = (first_counts > 0).astype(np.bool_, copy=False)

    # Shared constituent IDs (>= 2 BPE tokens) assigned deterministically in ascending piece_id order
    first_remap = np.full(n_pieces, -1, dtype=np.int32)
    n_sf = 0
    for p in range(n_pieces):
        if first_counts[p] >= 2:
            first_remap[p] = np.int32(n_sf)
            n_sf += 1

    last_remap = np.full(n_pieces, -1, dtype=np.int32)
    n_sl = 0
    for p in range(n_pieces):
        if last_counts[p] >= 2:
            last_remap[p] = np.int32(n_sl)
            n_sl += 1

    shared_first_id = (
        np.ascontiguousarray(first_remap[first_piece_id], dtype=np.int32)
        if V > 0
        else np.empty(0, dtype=np.int32)
    )
    shared_last_id = (
        np.ascontiguousarray(last_remap[last_piece_id], dtype=np.int32)
        if V > 0
        else np.empty(0, dtype=np.int32)
    )
    tok_piece_flat = np.asarray(flat_ids, dtype=np.int32)

    return VocabPieceMap(
        vocab_size=V,
        n_pieces=n_pieces,
        piece_bytes=piece_bytes,
        pieces_by_tok=pieces_by_tok,
        first_piece_id=first_piece_id,
        last_piece_id=last_piece_id,
        is_mw=is_mw,
        valid_first_mask=valid_first_mask,
        n_shared_first=n_sf,
        shared_first_id=shared_first_id,
        n_shared_last=n_sl,
        shared_last_id=shared_last_id,
        tok_piece_offsets=tok_piece_offsets,
        tok_piece_flat=tok_piece_flat,
    )


@dataclass(frozen=True)
class WordBoundaryKNConfig:
    """Configuration for Tier-0 `WordBoundaryKNPredictor`."""

    max_order: int = 5
    merge_alpha: float = 1e-3

    @classmethod
    def smoke(cls, max_order: int = 4, merge_alpha: float = 1e-3) -> WordBoundaryKNConfig:
        return cls(max_order=int(max_order), merge_alpha=float(merge_alpha))

    @classmethod
    def full(cls, max_order: int = 5, merge_alpha: float = 1e-3) -> WordBoundaryKNConfig:
        return cls(max_order=int(max_order), merge_alpha=float(merge_alpha))


# ---------------------------------------------------------------------------
# Numba Kernels: Fast Piece-Stream Decomposition & Exact Renormalized Lookup
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _decompose_doc_to_pieces_numba(
    doc_tokens: np.ndarray,
    tok_piece_offsets: np.ndarray,
    tok_piece_flat: np.ndarray,
    out_seq: np.ndarray,
    start_pos: np.int64,
    tok_counts: np.ndarray,
) -> np.int64:
    """Append decomposed piece IDs of `doc_tokens` into `out_seq` at `start_pos` and count tokens."""
    pos = start_pos
    n = len(doc_tokens)
    for i in range(n):
        w = doc_tokens[i]
        tok_counts[w] += np.int64(1)
        s = tok_piece_offsets[w]
        e = tok_piece_offsets[w + 1]
        for k in range(s, e):
            out_seq[pos] = np.uint16(tok_piece_flat[k])
            pos += np.int64(1)
    return pos


@numba.njit(cache=True)
def _doc_piece_histories_numba(
    doc_tokens: np.ndarray,
    tok_piece_offsets: np.ndarray,
    tok_piece_flat: np.ndarray,
) -> np.ndarray:
    """Build causal `(T, 5) int32` right-aligned piece history prior to each BPE token `doc_tokens[t]`."""
    T = len(doc_tokens)
    hist = np.full((T, 5), -1, dtype=np.int32)
    h0 = np.int32(-1)
    h1 = np.int32(-1)
    h2 = np.int32(-1)
    h3 = np.int32(-1)
    h4 = np.int32(-1)

    for t in range(T):
        hist[t, 0] = h0
        hist[t, 1] = h1
        hist[t, 2] = h2
        hist[t, 3] = h3
        hist[t, 4] = h4

        w = doc_tokens[t]
        s = tok_piece_offsets[w]
        e = tok_piece_offsets[w + 1]
        for k in range(s, e):
            h0 = h1
            h1 = h2
            h2 = h3
            h3 = h4
            h4 = tok_piece_flat[k]
    return hist


@numba.njit(cache=True)
def _stream_observe_pieces_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    piece_hist: np.ndarray,
    tok_piece_offsets: np.ndarray,
    tok_piece_flat: np.ndarray,
) -> None:
    """Advance `(B, 5) int32` causal piece histories for observed BPE tokens in-place."""
    for j in range(len(active_idx)):
        slot = active_idx[j]
        w = tokens[j]
        h0 = piece_hist[slot, 0]
        h1 = piece_hist[slot, 1]
        h2 = piece_hist[slot, 2]
        h3 = piece_hist[slot, 3]
        h4 = piece_hist[slot, 4]
        s = tok_piece_offsets[w]
        e = tok_piece_offsets[w + 1]
        for k in range(s, e):
            h0 = h1
            h1 = h2
            h2 = h3
            h3 = h4
            h4 = tok_piece_flat[k]
        piece_hist[slot, 0] = h0
        piece_hist[slot, 1] = h1
        piece_hist[slot, 2] = h2
        piece_hist[slot, 3] = h3
        piece_hist[slot, 4] = h4


@numba.njit(nogil=True, cache=True)
def _wkn_predict_range_numba(
    piece_histories: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    n_pieces: np.int32,
    vocab_size: np.int32,
    max_order: np.int32,
    p1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, g2_arr: np.ndarray, t2: np.ndarray, a2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, g3_arr: np.ndarray, t3: np.ndarray, a3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, g4_arr: np.ndarray, t4: np.ndarray, a4: np.ndarray,
    k5: np.ndarray, off5: np.ndarray, g5_arr: np.ndarray, t5: np.ndarray, a5: np.ndarray,
    k6_hi: np.ndarray, k6_lo: np.ndarray, off6: np.ndarray, g6_arr: np.ndarray, t6: np.ndarray, a6: np.ndarray,
    valid_first_mask: np.ndarray,
    n_valid_first: np.int32,
    first_piece_id: np.ndarray,
    p_merge_given_first: np.ndarray,
    out_probs: np.ndarray,
    out_sum_err: np.ndarray,
) -> None:
    """Compute exact renormalized BPE probabilities `P_wkn(w | h_piece)` over rows `[start_b, end_b)`."""
    bos_u64 = np.uint64(n_pieces)
    bos_u16 = np.uint16(n_pieces)
    buf = np.empty(n_pieces, dtype=np.float64)
    inv_n_valid = 1.0 / float(n_valid_first) if n_valid_first > 0 else 0.0

    for b in range(start_b, end_b):
        r0 = piece_histories[b, 0]
        r1 = piece_histories[b, 1]
        r2 = piece_histories[b, 2]
        r3 = piece_histories[b, 3]
        r4 = piece_histories[b, 4]

        h1 = np.uint16(r0) if r0 >= 0 else bos_u16
        h2 = np.uint64(r1) if r1 >= 0 else bos_u64
        h3 = np.uint64(r2) if r2 >= 0 else bos_u64
        h4 = np.uint64(r3) if r3 >= 0 else bos_u64
        h5 = np.uint64(r4) if r4 >= 0 else bos_u64

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2) if max_order >= 2 else np.int32(-1)
        i3 = _bsearch_u64(k3, key3) if max_order >= 3 else np.int32(-1)
        i4 = _bsearch_u64(k4, key4) if max_order >= 4 else np.int32(-1)
        i5 = _bsearch_u64(k5, key5) if max_order >= 5 else np.int32(-1)
        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5) if max_order >= 6 else np.int32(-1)

        g2 = g2_arr[i2] if i2 >= 0 else 1.0
        g3 = g3_arr[i3] if i3 >= 0 else 1.0
        g4 = g4_arr[i4] if i4 >= 0 else 1.0
        g5 = g5_arr[i5] if i5 >= 0 else 1.0
        g6 = g6_arr[i6] if i6 >= 0 else 1.0

        w5 = g6
        w4 = w5 * g5
        w3 = w4 * g4
        w2 = w3 * g3
        w1 = w2 * g2

        for p in range(n_pieces):
            buf[p] = w1 * p1[p]

        if i2 >= 0:
            s = off2[i2]
            e = off2[i2 + 1]
            for ei in range(s, e):
                buf[t2[ei]] += w2 * float(a2[ei])
        if i3 >= 0:
            s = off3[i3]
            e = off3[i3 + 1]
            for ei in range(s, e):
                buf[t3[ei]] += w3 * float(a3[ei])
        if i4 >= 0:
            s = off4[i4]
            e = off4[i4 + 1]
            for ei in range(s, e):
                buf[t4[ei]] += w4 * float(a4[ei])
        if i5 >= 0:
            s = off5[i5]
            e = off5[i5 + 1]
            for ei in range(s, e):
                buf[t5[ei]] += w5 * float(a5[ei])
        if i6 >= 0:
            s = off6[i6]
            e = off6[i6 + 1]
            for ei in range(s, e):
                buf[t6[ei]] += float(a6[ei])

        # Exact renormalization over valid_first_mask
        s_valid = 0.0
        for p in range(n_pieces):
            if valid_first_mask[p]:
                s_valid += buf[p]

        if s_valid > 1e-300:
            inv_s = 1.0 / s_valid
            for p in range(n_pieces):
                if valid_first_mask[p]:
                    buf[p] = buf[p] * inv_s
                else:
                    buf[p] = 0.0
        else:
            for p in range(n_pieces):
                if valid_first_mask[p]:
                    buf[p] = inv_n_valid
                else:
                    buf[p] = 0.0

        row_sum = 0.0
        for w in range(vocab_size):
            pw = buf[first_piece_id[w]] * p_merge_given_first[w]
            row_sum += pw
            if pw < 1e-30:
                pw = 1e-30
            out_probs[b, w] = np.float32(pw)
        out_sum_err[b] = abs(row_sum - 1.0)


@numba.njit(nogil=True, cache=True)
def _wkn_predict_range_f64_numba(
    piece_histories: np.ndarray,
    start_b: np.int32,
    end_b: np.int32,
    n_pieces: np.int32,
    vocab_size: np.int32,
    max_order: np.int32,
    p1: np.ndarray,
    k2: np.ndarray, off2: np.ndarray, g2_arr: np.ndarray, t2: np.ndarray, a2: np.ndarray,
    k3: np.ndarray, off3: np.ndarray, g3_arr: np.ndarray, t3: np.ndarray, a3: np.ndarray,
    k4: np.ndarray, off4: np.ndarray, g4_arr: np.ndarray, t4: np.ndarray, a4: np.ndarray,
    k5: np.ndarray, off5: np.ndarray, g5_arr: np.ndarray, t5: np.ndarray, a5: np.ndarray,
    k6_hi: np.ndarray, k6_lo: np.ndarray, off6: np.ndarray, g6_arr: np.ndarray, t6: np.ndarray, a6: np.ndarray,
    valid_first_mask: np.ndarray,
    n_valid_first: np.int32,
    first_piece_id: np.ndarray,
    p_merge_given_first: np.ndarray,
    out_probs_f64: np.ndarray,
) -> None:
    """Exact unclamped `float64` `P_wkn(w | h_piece)` for precision normalization auditing."""
    bos_u64 = np.uint64(n_pieces)
    bos_u16 = np.uint16(n_pieces)
    buf = np.empty(n_pieces, dtype=np.float64)
    inv_n_valid = 1.0 / float(n_valid_first) if n_valid_first > 0 else 0.0

    for b in range(start_b, end_b):
        r0 = piece_histories[b, 0]
        r1 = piece_histories[b, 1]
        r2 = piece_histories[b, 2]
        r3 = piece_histories[b, 3]
        r4 = piece_histories[b, 4]

        h1 = np.uint16(r0) if r0 >= 0 else bos_u16
        h2 = np.uint64(r1) if r1 >= 0 else bos_u64
        h3 = np.uint64(r2) if r2 >= 0 else bos_u64
        h4 = np.uint64(r3) if r3 >= 0 else bos_u64
        h5 = np.uint64(r4) if r4 >= 0 else bos_u64

        key2 = h5
        key3 = (h4 << np.uint64(16)) | h5
        key4 = (h3 << np.uint64(32)) | key3
        key5 = (h2 << np.uint64(48)) | key4

        i2 = _bsearch_u64(k2, key2) if max_order >= 2 else np.int32(-1)
        i3 = _bsearch_u64(k3, key3) if max_order >= 3 else np.int32(-1)
        i4 = _bsearch_u64(k4, key4) if max_order >= 4 else np.int32(-1)
        i5 = _bsearch_u64(k5, key5) if max_order >= 5 else np.int32(-1)
        i6 = _bsearch_u16_u64(k6_hi, k6_lo, h1, key5) if max_order >= 6 else np.int32(-1)

        g2 = g2_arr[i2] if i2 >= 0 else 1.0
        g3 = g3_arr[i3] if i3 >= 0 else 1.0
        g4 = g4_arr[i4] if i4 >= 0 else 1.0
        g5 = g5_arr[i5] if i5 >= 0 else 1.0
        g6 = g6_arr[i6] if i6 >= 0 else 1.0

        w5 = g6
        w4 = w5 * g5
        w3 = w4 * g4
        w2 = w3 * g3
        w1 = w2 * g2

        for p in range(n_pieces):
            buf[p] = w1 * p1[p]

        if i2 >= 0:
            s = off2[i2]
            e = off2[i2 + 1]
            for ei in range(s, e):
                buf[t2[ei]] += w2 * float(a2[ei])
        if i3 >= 0:
            s = off3[i3]
            e = off3[i3 + 1]
            for ei in range(s, e):
                buf[t3[ei]] += w3 * float(a3[ei])
        if i4 >= 0:
            s = off4[i4]
            e = off4[i4 + 1]
            for ei in range(s, e):
                buf[t4[ei]] += w4 * float(a4[ei])
        if i5 >= 0:
            s = off5[i5]
            e = off5[i5 + 1]
            for ei in range(s, e):
                buf[t5[ei]] += w5 * float(a5[ei])
        if i6 >= 0:
            s = off6[i6]
            e = off6[i6 + 1]
            for ei in range(s, e):
                buf[t6[ei]] += float(a6[ei])

        s_valid = 0.0
        for p in range(n_pieces):
            if valid_first_mask[p]:
                s_valid += buf[p]

        if s_valid > 1e-300:
            inv_s = 1.0 / s_valid
            for p in range(n_pieces):
                if valid_first_mask[p]:
                    buf[p] = buf[p] * inv_s
                else:
                    buf[p] = 0.0
        else:
            for p in range(n_pieces):
                if valid_first_mask[p]:
                    buf[p] = inv_n_valid
                else:
                    buf[p] = 0.0

        for w in range(vocab_size):
            out_probs_f64[b, w] = buf[first_piece_id[w]] * p_merge_given_first[w]


class WordBoundaryKNPredictor:
    """Tier-0 Word-Boundary Constituent-Piece Modified Kneser-Ney Predictor (`s6_wkn`)."""

    name: str = "s6_wkn"
    tier: str = "tier0"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True
    n_tuned_scalars: int = 0

    def __init__(
        self,
        vocab_bytes: Sequence[bytes] | VocabPieceMap | None = None,
        config: WordBoundaryKNConfig | None = None,
        *,
        cfg: WordBoundaryKNConfig | None = None,
        piece_map: VocabPieceMap | None = None,
        name: str = "s6_wkn",
    ) -> None:
        if isinstance(vocab_bytes, VocabPieceMap):
            if piece_map is not None:
                raise ValueError("Pass either positional VocabPieceMap or keyword piece_map, not both")
            piece_map = vocab_bytes
            vocab_bytes = None
        if config is not None and cfg is not None:
            raise ValueError("Pass either config or cfg, not both")
        resolved_cfg = cfg if cfg is not None else config
        if piece_map is None:
            if vocab_bytes is None:
                raise ValueError("WordBoundaryKNPredictor requires vocab_bytes or piece_map")
            piece_map = build_vocab_piece_map(vocab_bytes)

        self.name = str(name)
        self.tier = "tier0"
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self.n_tuned_scalars = 0
        self.config: WordBoundaryKNConfig = (
            resolved_cfg if resolved_cfg is not None else WordBoundaryKNConfig.full()
        )
        self.cfg: WordBoundaryKNConfig = self.config
        if not (1 <= int(self.config.max_order) <= 6):
            raise ValueError(f"max_order must be in [1, 6], got {self.config.max_order}")
        if float(self.config.merge_alpha) <= 0.0:
            raise ValueError(f"merge_alpha must be strictly positive, got {self.config.merge_alpha}")

        self.piece_map: VocabPieceMap = piece_map
        self.vocab_size: int = int(piece_map.vocab_size)
        self.n_pieces: int = int(piece_map.n_pieces)
        self._n_valid_first: int = int(np.count_nonzero(piece_map.valid_first_mask))
        self._fitted: bool = False
        self.discounts: dict[int, tuple[float, float, float]] = {}
        self.table_stats: dict[int, dict[str, int]] = {}
        self.p_merge_given_first: np.ndarray = np.empty(0, dtype=np.float64)
        self._piece_hist: np.ndarray = np.empty((0, 5), dtype=np.int32)

    def fit(
        self,
        train_docs: Sequence[np.ndarray],
        dev_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit piece-level MK-N + Laplace-smoothed `P_fit(w | p_1(w))` strictly on `train_docs`."""
        del dev_docs  # Strict Tier-0: zero dev/gate touch.
        V = int(vocab_size)
        if V != self.vocab_size:
            raise ValueError(f"vocab_size mismatch: fit got {V}, piece_map has {self.vocab_size}")
        if not (1 <= self.n_pieces < 65535):
            raise ValueError(f"n_pieces must be in [1, 65534], got {self.n_pieces}")

        pm = self.piece_map
        tok_lens = (pm.tok_piece_offsets[1:] - pm.tok_piece_offsets[:-1]).astype(np.int64)

        # Pass 1: exact total decomposed piece length across all train_docs
        total_pieces = 1  # trailing BOS sentinel
        doc_arrays: list[np.ndarray] = []
        for d in train_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) > 0:
                if int(arr.min()) < 0 or int(arr.max()) >= V:
                    raise ValueError("Token ID out of [0, vocab_size) in train_docs")
                total_pieces += 1 + int(tok_lens[arr].sum())
            else:
                total_pieces += 1
            doc_arrays.append(arr)

        # Pass 2: decompose all train_docs into BOS-delimited uint16 piece sequence + exact BPE token counts
        bos = np.uint16(self.n_pieces)
        seq = np.empty(total_pieces, dtype=np.uint16)
        tok_counts = np.zeros(V, dtype=np.int64)
        pos = np.int64(0)
        for arr in doc_arrays:
            seq[pos] = bos
            pos += np.int64(1)
            if len(arr) > 0:
                pos = _decompose_doc_to_pieces_numba(
                    arr, pm.tok_piece_offsets, pm.tok_piece_flat, seq, pos, tok_counts
                )
        seq[pos] = bos
        del doc_arrays

        # Fit Laplace-smoothed P_fit(w | p_1(w)) strictly from train_docs counts
        alpha = float(self.config.merge_alpha)
        num = tok_counts.astype(np.float64) + alpha
        denom_by_piece = np.zeros(self.n_pieces, dtype=np.float64)
        np.add.at(denom_by_piece, pm.first_piece_id, num)
        p_merge = num / denom_by_piece[pm.first_piece_id]
        # Exact per-group normalization so sum_{w in G(p)} p_merge[w] == 1.0 to fp64 epsilon
        grp_sum = np.zeros(self.n_pieces, dtype=np.float64)
        np.add.at(grp_sum, pm.first_piece_id, p_merge)
        p_merge = np.ascontiguousarray(p_merge / grp_sum[pm.first_piece_id], dtype=np.float64)
        self.p_merge_given_first = p_merge

        # Build exact collision-free piece-level Modified Kneser-Ney tables up to max_order
        max_ord = int(self.config.max_order)
        n_p32 = np.int32(self.n_pieces)
        self._p1 = _build_order1_numba(seq, n_p32)

        def _empty_order() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.empty(0, dtype=np.uint64),
                np.zeros(1, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.float32),
            )

        self.discounts = {}
        self.table_stats = {}

        if max_ord >= 2:
            self._k2, self._off2, self._g2, self._t2, self._a2, d2 = _build_order_n_numba(
                seq, n_p32, np.int32(2), max_ord == 2
            )
            self.discounts[2] = d2
            self.table_stats[2] = {"contexts": int(len(self._k2)), "entries": int(len(self._t2))}
        else:
            self._k2, self._off2, self._g2, self._t2, self._a2 = _empty_order()

        if max_ord >= 3:
            self._k3, self._off3, self._g3, self._t3, self._a3, d3 = _build_order_n_numba(
                seq, n_p32, np.int32(3), max_ord == 3
            )
            self.discounts[3] = d3
            self.table_stats[3] = {"contexts": int(len(self._k3)), "entries": int(len(self._t3))}
        else:
            self._k3, self._off3, self._g3, self._t3, self._a3 = _empty_order()

        if max_ord >= 4:
            self._k4, self._off4, self._g4, self._t4, self._a4, d4 = _build_order_n_numba(
                seq, n_p32, np.int32(4), max_ord == 4
            )
            self.discounts[4] = d4
            self.table_stats[4] = {"contexts": int(len(self._k4)), "entries": int(len(self._t4))}
        else:
            self._k4, self._off4, self._g4, self._t4, self._a4 = _empty_order()

        if max_ord >= 5:
            self._k5, self._off5, self._g5, self._t5, self._a5, d5 = _build_order_n_numba(
                seq, n_p32, np.int32(5), max_ord == 5
            )
            self.discounts[5] = d5
            self.table_stats[5] = {"contexts": int(len(self._k5)), "entries": int(len(self._t5))}
        else:
            self._k5, self._off5, self._g5, self._t5, self._a5 = _empty_order()

        if max_ord >= 6:
            (
                self._k6_hi,
                self._k6_lo,
                self._off6,
                self._g6,
                self._t6,
                self._a6,
                d6,
            ) = _build_order6_numba(seq, n_p32)
            self.discounts[6] = d6
            self.table_stats[6] = {"contexts": int(len(self._k6_hi)), "entries": int(len(self._t6))}
        else:
            self._k6_hi = np.empty(0, dtype=np.uint16)
            self._k6_lo = np.empty(0, dtype=np.uint64)
            self._off6 = np.zeros(1, dtype=np.int32)
            self._g6 = np.empty(0, dtype=np.float64)
            self._t6 = np.empty(0, dtype=np.uint16)
            self._a6 = np.empty(0, dtype=np.float32)

        del seq
        gc.collect()
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("WordBoundaryKNPredictor.fit() must be called before predicting")

    def _predict_from_piece_histories(self, piece_histories: np.ndarray) -> np.ndarray:
        self._check_fitted()
        ph = np.ascontiguousarray(piece_histories, dtype=np.int32)
        B = ph.shape[0]
        out_probs = np.empty((B, self.vocab_size), dtype=np.float32)
        if B == 0:
            return out_probs
        sum_err = np.empty(B, dtype=np.float64)
        pm = self.piece_map
        max_ord = np.int32(self.config.max_order)

        def _chunk(s: int, e: int) -> None:
            _wkn_predict_range_numba(
                ph, np.int32(s), np.int32(e),
                np.int32(self.n_pieces), np.int32(self.vocab_size), max_ord,
                self._p1,
                self._k2, self._off2, self._g2, self._t2, self._a2,
                self._k3, self._off3, self._g3, self._t3, self._a3,
                self._k4, self._off4, self._g4, self._t4, self._a4,
                self._k5, self._off5, self._g5, self._t5, self._a5,
                self._k6_hi, self._k6_lo, self._off6, self._g6, self._t6, self._a6,
                pm.valid_first_mask, np.int32(self._n_valid_first),
                pm.first_piece_id, self.p_merge_given_first,
                out_probs, sum_err,
            )

        _dispatch_nogil_chunks(B, _chunk, min_per_worker=16)
        max_err = float(sum_err.max())
        if max_err >= 1e-12:
            raise AssertionError(
                f"WordBoundaryKN normalization violation: max |sum(p) - 1.0| = {max_err:.3e} >= 1e-12"
            )
        return out_probs

    def predict_doc_probs_f64(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Exact unclamped `float64 (T, V)` predictions for high-precision auditing."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float64)
        pm = self.piece_map
        ph = _doc_piece_histories_numba(toks, pm.tok_piece_offsets, pm.tok_piece_flat)
        out = np.empty((T, self.vocab_size), dtype=np.float64)
        max_ord = np.int32(self.config.max_order)

        def _chunk(s: int, e: int) -> None:
            _wkn_predict_range_f64_numba(
                ph, np.int32(s), np.int32(e),
                np.int32(self.n_pieces), np.int32(self.vocab_size), max_ord,
                self._p1,
                self._k2, self._off2, self._g2, self._t2, self._a2,
                self._k3, self._off3, self._g3, self._t3, self._a3,
                self._k4, self._off4, self._g4, self._t4, self._a4,
                self._k5, self._off5, self._g5, self._t5, self._a5,
                self._k6_hi, self._k6_lo, self._off6, self._g6, self._t6, self._a6,
                pm.valid_first_mask, np.int32(self._n_valid_first),
                pm.first_piece_id, self.p_merge_given_first,
                out,
            )

        _dispatch_nogil_chunks(T, _chunk, min_per_worker=16)
        return out

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Exact `float32 (T, V)` BPE distributions; row `t` is `P_wkn(w_t | w_<t)`."""
        self._check_fitted()
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(toks) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        pm = self.piece_map
        ph = _doc_piece_histories_numba(toks, pm.tok_piece_offsets, pm.tok_piece_flat)
        return self._predict_from_piece_histories(ph)

    def reset_batch(self, batch_size: int) -> None:
        self._check_fitted()
        self._piece_hist = np.full((int(batch_size), 5), -1, dtype=np.int32)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Pure idempotent batch prediction matching `predict_doc_probs` to 0.0 ULP."""
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        if len(idx) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        return self._predict_from_piece_histories(self._piece_hist[idx])

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._check_fitted()
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        pm = self.piece_map
        _stream_observe_pieces_numba(idx, toks, self._piece_hist, pm.tok_piece_offsets, pm.tok_piece_flat)
