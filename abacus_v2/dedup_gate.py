"""Stage 6B Fit-Overlap Dedup Detector, Clean Gate Metrics & 0.0-ULP Sparse Infini-Gram Query API.

Reuses `infinigram_sa.ReversedSuffixArrayIndex` read-only (zero edits to `infinigram_sa.py`,
strictly CPU NumPy + Numba `fp64`, zero `torch`, zero autograd/scatter/argpartition, zero
validation/test touch):
1. Exact Fit-Overlap Detector (`compute_doc_fit_overlap`, `filter_clean_docs`, `compute_clean_gate_metrics`):
   - Strictly training-only (`sa_idx` built over `fit_docs`, zero model-loss peeking).
   - `long_match_frac(d) = mean_{t=0..len(d)-1} I(L*_t >= match_len_thresh)` using exact reversed-SA
     longest causal prefix match `L*_t` of `d[:t]` inside `sa_idx` (deterministic to `1e-12`).
   - Reports all 5 deterministic gate views from the certified `.f32` byte-loss dump + `sa_idx`:
     `raw_all`, `clean_fit_dedup` (`<= 0.15`), `strict_fit_dedup` (`<= 0.05`),
     `trim_top10_overlap`, `trim_top20_overlap`.
2. Exact 0.0-ULP Sparse `Infini-Gram` Doc & Stream Extractor (`query_doc_ig_sparse`, `InfiniGramStreamState`):
   - Returns deduplicated empirical continuation distribution `(ig_toks, ig_probs, ig_lens)` plus
     `(ig_match_len, ig_cnt_eff, ig_top1_mass)` with exact zeroing whenever `L* < min_match_len` OR
     all SA occurrences precede `BOS` (`valid == 0 -> ig_lens == 0`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numba
import numpy as np

from .cache_kn6 import _dispatch_nogil_chunks
from .infinigram_sa import (
    ReversedSuffixArrayIndex,
    _ig_sample_continuations,
    _ig_step_observe_numba,
    _rev_sa_longest_match_doc,
    _rev_sa_longest_match_hist,
)


# ---------------------------------------------------------------------------
# 1. Exact Training-Only Fit-Overlap Detector (`long_match_frac`)
# ---------------------------------------------------------------------------
@numba.njit(nogil=True, cache=True)
def _doc_fit_overlap_range_numba(
    flat_toks: np.ndarray,
    doc_starts: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    match_len_thresh: np.int32,
    max_match_len: np.int32,
    out_frac: np.ndarray,
) -> None:
    """Compute exact `mean_{t=0..T-1} I(L*_t >= match_len_thresh)` per document in `[d_start, d_end)`."""
    for di in range(d_start, d_end):
        t0 = int(doc_starts[di])
        t1 = int(doc_starts[di + 1])
        T = t1 - t0
        if T <= 0:
            out_frac[di] = 0.0
            continue
        doc_view = flat_toks[t0:t1]
        hits = np.int64(0)
        for t in range(T):
            best_l, lo, hi = _rev_sa_longest_match_doc(
                doc_view,
                np.int32(t),
                seq,
                rev_sa,
                first_lo,
                first_hi,
                vocab_size,
                max_match_len,
            )
            if best_l >= match_len_thresh and hi > lo:
                hits += np.int64(1)
        out_frac[di] = float(hits) / float(T)


def compute_doc_fit_overlap(
    docs: Sequence[np.ndarray],
    sa_idx: ReversedSuffixArrayIndex,
    *,
    match_len_thresh: int = 12,
    max_match_len: int = 64,
) -> np.ndarray:
    """Compute `(len(docs),) float64` fit-overlap fraction `mean_t I(L*_t >= match_len_thresh)`."""
    mlt = int(match_len_thresh)
    mml = int(max_match_len)
    if mlt <= 0:
        raise ValueError(f"match_len_thresh must be >= 1, got {mlt}")
    if mml < mlt:
        raise ValueError(f"max_match_len ({mml}) must be >= match_len_thresh ({mlt})")

    n_docs = len(docs)
    out = np.zeros(n_docs, dtype=np.float64)
    if n_docs == 0:
        return out

    lens = [len(d) for d in docs]
    doc_starts = np.zeros(n_docs + 1, dtype=np.int64)
    doc_starts[1:] = np.cumsum(lens, dtype=np.int64)
    total_tok = int(doc_starts[-1])
    if total_tok == 0 or sa_idx.length == 0:
        return out

    flat_toks = np.empty(total_tok, dtype=np.int32)
    for di, d in enumerate(docs):
        s, e = int(doc_starts[di]), int(doc_starts[di + 1])
        if e > s:
            flat_toks[s:e] = np.asarray(d, dtype=np.int32)

    _dispatch_nogil_chunks(
        n_docs,
        lambda ds, de: _doc_fit_overlap_range_numba(
            flat_toks,
            doc_starts,
            np.int32(ds),
            np.int32(de),
            sa_idx.seq,
            sa_idx.rev_sa,
            sa_idx.first_lo,
            sa_idx.first_hi,
            np.int32(sa_idx.vocab_size),
            np.int32(mlt),
            np.int32(mml),
            out,
        ),
        min_per_worker=1,
    )
    return out


def filter_clean_docs(
    docs: Sequence[np.ndarray],
    sa_idx: ReversedSuffixArrayIndex,
    *,
    max_frac: float = 0.15,
    match_len_thresh: int = 12,
    max_match_len: int = 64,
    precomputed_overlaps: np.ndarray | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Filter docs with `long_match_frac <= max_frac`, preserving order (safe fallback if 0 pass)."""
    mf = float(max_frac)
    if mf < 0.0 or mf > 1.0:
        raise ValueError(f"max_frac must be in [0, 1], got {mf}")

    if precomputed_overlaps is not None:
        overlaps = np.asarray(precomputed_overlaps, dtype=np.float64)
        if overlaps.shape != (len(docs),):
            raise ValueError(
                f"precomputed_overlaps shape {overlaps.shape} != ({len(docs)},)"
            )
    else:
        overlaps = compute_doc_fit_overlap(
            docs, sa_idx, match_len_thresh=match_len_thresh, max_match_len=max_match_len
        )

    n_docs = len(docs)
    kept_idx = [i for i in range(n_docs) if float(overlaps[i]) <= mf]
    dropped_idx = [i for i in range(n_docs) if float(overlaps[i]) > mf]

    fallback = False
    if len(kept_idx) == 0 and n_docs > 0:
        fallback = True
        kept_idx = list(range(n_docs))
        dropped_idx = []

    kept_docs = [np.ascontiguousarray(docs[i], dtype=np.int32) for i in kept_idx]
    total_tokens = int(sum(len(d) for d in docs))
    kept_tokens = int(sum(len(d) for d in kept_docs))
    dropped_tokens = total_tokens - kept_tokens

    meta: dict[str, Any] = {
        "n_total_docs": n_docs,
        "n_kept_docs": len(kept_docs),
        "n_dropped_docs": len(dropped_idx),
        "n_total_tokens": total_tokens,
        "n_kept_tokens": kept_tokens,
        "n_dropped_tokens": dropped_tokens,
        "max_frac": mf,
        "match_len_thresh": int(match_len_thresh),
        "max_match_len": int(max_match_len),
        "fallback": fallback,
        "kept_indices": kept_idx,
        "dropped_indices": dropped_idx,
        "max_overlap": float(overlaps.max()) if n_docs > 0 else 0.0,
        "mean_overlap": float(overlaps.mean()) if n_docs > 0 else 0.0,
        "kept_max_overlap": float(max((float(overlaps[i]) for i in kept_idx), default=0.0)),
        "overlaps": [float(x) for x in overlaps.tolist()],
    }
    return kept_docs, meta


def _summarize_doc_subset(
    indices: Sequence[int],
    doc_nats: np.ndarray,
    doc_bytes: np.ndarray,
    doc_ws: np.ndarray,
    overlaps: np.ndarray,
    total_docs: int,
) -> dict[str, Any]:
    n_docs = len(indices)
    if n_docs == 0:
        return {
            "n_docs": 0,
            "n_dropped_docs": int(total_docs),
            "n_bytes": 0,
            "n_ws_tokens": 0,
            "cdf_nats_per_byte": float("nan"),
            "bits_per_byte": float("nan"),
            "ws_ppl": float("nan"),
            "max_overlap_kept": float("nan"),
            "mean_overlap_kept": float("nan"),
        }

    idx_arr = np.asarray(indices, dtype=np.int64)
    total_nats = float(doc_nats[idx_arr].sum())
    n_bytes = int(doc_bytes[idx_arr].sum())
    n_ws = int(doc_ws[idx_arr].sum())
    cdf_npb = total_nats / float(n_bytes) if n_bytes > 0 else float("nan")
    bpb = cdf_npb / math.log(2.0) if n_bytes > 0 else float("nan")
    ws_ppl = math.exp(total_nats / float(n_ws)) if n_ws > 0 else float("nan")
    ov_sub = overlaps[idx_arr]
    return {
        "n_docs": int(n_docs),
        "n_dropped_docs": int(total_docs - n_docs),
        "n_bytes": n_bytes,
        "n_ws_tokens": n_ws,
        "cdf_nats_per_byte": float(cdf_npb),
        "bits_per_byte": float(bpb),
        "ws_ppl": float(ws_ppl),
        "max_overlap_kept": float(ov_sub.max()),
        "mean_overlap_kept": float(ov_sub.mean()),
    }


def compute_clean_gate_metrics(
    f32_losses: np.ndarray | str | Path,
    gate_raw: Sequence[bytes],
    gate_docs: Sequence[np.ndarray],
    sa_idx: ReversedSuffixArrayIndex,
    *,
    match_len_thresh: int = 12,
    max_match_len: int = 64,
    precomputed_overlaps: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact 5-view clean non-dup gate metrics from a certified `.f32` byte-loss dump + `sa_idx`."""
    if isinstance(f32_losses, (str, Path)):
        losses = np.fromfile(f32_losses, dtype="<f4")
    else:
        losses = np.asarray(f32_losses, dtype=np.float32)

    n_docs = len(gate_raw)
    if len(gate_docs) != n_docs:
        raise ValueError(f"gate_raw len ({n_docs}) != gate_docs len ({len(gate_docs)})")

    doc_bytes = np.asarray([len(r) for r in gate_raw], dtype=np.int64)
    doc_ws = np.asarray([len(r.split()) for r in gate_raw], dtype=np.int64)
    total_bytes = int(doc_bytes.sum())
    if len(losses) != total_bytes:
        raise ValueError(
            f"f32_losses length ({len(losses)}) != sum(len(gate_raw)) ({total_bytes})"
        )
    if total_bytes > 0 and not np.all(np.isfinite(losses)):
        raise ValueError("f32_losses contains non-finite values")

    if precomputed_overlaps is not None:
        overlaps = np.asarray(precomputed_overlaps, dtype=np.float64)
        if overlaps.shape != (n_docs,):
            raise ValueError(
                f"precomputed_overlaps shape {overlaps.shape} != ({n_docs},)"
            )
    else:
        overlaps = compute_doc_fit_overlap(
            gate_docs,
            sa_idx,
            match_len_thresh=match_len_thresh,
            max_match_len=max_match_len,
        )

    doc_nats = np.zeros(n_docs, dtype=np.float64)
    pos = 0
    for i in range(n_docs):
        nb = int(doc_bytes[i])
        if nb > 0:
            doc_nats[i] = float(losses[pos : pos + nb].astype(np.float64).sum())
            pos += nb

    all_idx = list(range(n_docs))
    clean_idx = [i for i in range(n_docs) if float(overlaps[i]) <= 0.15]
    strict_idx = [i for i in range(n_docs) if float(overlaps[i]) <= 0.05]

    # Deterministic descending sort by overlap (smaller doc index breaks ties -> dropped first)
    desc_order = sorted(range(n_docs), key=lambda i: (-float(overlaps[i]), i))
    k10 = min(10, max(0, n_docs - 1)) if n_docs > 0 else 0
    k20 = min(20, max(0, n_docs - 1)) if n_docs > 0 else 0
    drop10 = set(desc_order[:k10])
    drop20 = set(desc_order[:k20])
    trim10_idx = [i for i in range(n_docs) if i not in drop10]
    trim20_idx = [i for i in range(n_docs) if i not in drop20]

    return {
        "match_len_thresh": int(match_len_thresh),
        "max_match_len": int(max_match_len),
        "raw_all": _summarize_doc_subset(all_idx, doc_nats, doc_bytes, doc_ws, overlaps, n_docs),
        "clean_fit_dedup": _summarize_doc_subset(clean_idx, doc_nats, doc_bytes, doc_ws, overlaps, n_docs),
        "strict_fit_dedup": _summarize_doc_subset(strict_idx, doc_nats, doc_bytes, doc_ws, overlaps, n_docs),
        "trim_top10_overlap": _summarize_doc_subset(trim10_idx, doc_nats, doc_bytes, doc_ws, overlaps, n_docs),
        "trim_top20_overlap": _summarize_doc_subset(trim20_idx, doc_nats, doc_bytes, doc_ws, overlaps, n_docs),
        "overlaps": [float(x) for x in overlaps.tolist()],
        "top20_overlap_docs": [
            {"doc_idx": int(i), "overlap": float(overlaps[i]), "n_bytes": int(doc_bytes[i])}
            for i in desc_order[: min(20, n_docs)]
        ],
    }


# ---------------------------------------------------------------------------
# 2. Exact 0.0-ULP Sparse Infini-Gram Doc & Stream Extractor
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _ig_sparse_from_span_numba(
    best_l: np.int32,
    lo: np.int32,
    hi: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_scan: np.int32,
    samp_buf: np.ndarray,
    out_toks_row: np.ndarray,
    out_probs_row: np.ndarray,
) -> tuple[np.int32, np.int32, float, float]:
    """Deduplicate sampled non-BOS SA continuations deterministically into ascending `(tok, prob)`."""
    if best_l < min_match_len or hi <= lo:
        return np.int32(0), np.int32(0), 0.0, 0.0

    valid, cnt_eff = _ig_sample_continuations(seq, rev_sa, lo, hi, vocab_size, max_scan, samp_buf)
    if valid <= 0 or cnt_eff <= 0.0:
        # Strict guard: all SA hits preceded BOS -> force ig_lens=0, match_len=0, cnt_eff=0, top1=0
        return np.int32(0), np.int32(0), 0.0, 0.0

    # Deterministic in-place insertion sort on samp_buf[:valid] (valid <= max_scan = 256)
    for i in range(1, valid):
        key = samp_buf[i]
        j = i - np.int32(1)
        while j >= 0 and samp_buf[j] > key:
            samp_buf[j + 1] = samp_buf[j]
            j -= np.int32(1)
        samp_buf[j + 1] = key

    # Linear run-length encoding into exact empirical probabilities summing to 1.0
    inv_valid = 1.0 / float(valid)
    n_uniq = np.int32(0)
    max_cnt = np.int32(0)
    i = np.int32(0)
    while i < valid:
        tok = samp_buf[i]
        cnt = np.int32(1)
        i += np.int32(1)
        while i < valid and samp_buf[i] == tok:
            cnt += np.int32(1)
            i += np.int32(1)
        if cnt > max_cnt:
            max_cnt = cnt
        out_toks_row[n_uniq] = tok
        out_probs_row[n_uniq] = float(cnt) * inv_valid
        n_uniq += np.int32(1)

    # Exact fp64 renormalization so sum(out_probs_row[:n_uniq]) == 1.0 to machine precision
    s = 0.0
    for u in range(n_uniq):
        s += out_probs_row[u]
    inv_s = 1.0 / s
    top1 = 0.0
    for u in range(n_uniq):
        p = out_probs_row[u] * inv_s
        out_probs_row[u] = p
        if p > top1:
            top1 = p

    return n_uniq, best_l, cnt_eff, top1


@numba.njit(nogil=True, cache=True)
def _query_doc_ig_sparse_range_numba(
    doc_tokens: np.ndarray,
    start_t: np.int32,
    end_t: np.int32,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_match_len: np.int32,
    max_scan: np.int32,
    out_toks: np.ndarray,
    out_probs: np.ndarray,
    out_lens: np.ndarray,
    out_mlen: np.ndarray,
    out_cnt_eff: np.ndarray,
    out_top1: np.ndarray,
) -> None:
    samp_buf = np.empty(max_scan, dtype=np.int32)
    for t in range(start_t, end_t):
        best_l, lo, hi = _rev_sa_longest_match_doc(
            doc_tokens, np.int32(t), seq, rev_sa, first_lo, first_hi, vocab_size, max_match_len
        )
        n_u, ml, ce, t1 = _ig_sparse_from_span_numba(
            best_l, lo, hi, seq, rev_sa, vocab_size, min_match_len, max_scan,
            samp_buf, out_toks[t], out_probs[t],
        )
        out_lens[t] = n_u
        out_mlen[t] = ml
        out_cnt_eff[t] = ce
        out_top1[t] = t1


def query_doc_ig_sparse(
    doc_tokens: np.ndarray,
    sa_idx: ReversedSuffixArrayIndex,
    *,
    min_match_len: int = 7,
    max_match_len: int = 64,
    max_scan: int = 256,
) -> dict[str, np.ndarray]:
    """Extract strictly causal CPU `fp64` sparse Infini-Gram distributions (`0.0` ULP batch == stream)."""
    min_l = int(min_match_len)
    max_l = int(max_match_len)
    ms = int(max_scan)
    if min_l <= 0 or max_l < min_l:
        raise ValueError(f"Require 1 <= min_match_len <= max_match_len, got {min_l}, {max_l}")
    if ms <= 0:
        raise ValueError(f"max_scan must be >= 1, got {ms}")

    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    T = len(toks)
    ig_toks = np.full((T, ms), -1, dtype=np.int32)
    ig_probs = np.zeros((T, ms), dtype=np.float64)
    ig_lens = np.zeros(T, dtype=np.int32)
    ig_match_len = np.zeros(T, dtype=np.int32)
    ig_cnt_eff = np.zeros(T, dtype=np.float64)
    ig_top1_mass = np.zeros(T, dtype=np.float64)

    if T > 0 and sa_idx.length > 0:
        _dispatch_nogil_chunks(
            T,
            lambda s, e: _query_doc_ig_sparse_range_numba(
                toks, np.int32(s), np.int32(e),
                sa_idx.seq, sa_idx.rev_sa, sa_idx.first_lo, sa_idx.first_hi,
                np.int32(sa_idx.vocab_size), np.int32(min_l), np.int32(max_l), np.int32(ms),
                ig_toks, ig_probs, ig_lens, ig_match_len, ig_cnt_eff, ig_top1_mass,
            ),
            min_per_worker=64,
        )

    return {
        "ig_toks": ig_toks,
        "ig_probs": ig_probs,
        "ig_lens": ig_lens,
        "ig_match_len": ig_match_len,
        "ig_cnt_eff": ig_cnt_eff,
        "ig_top1_mass": ig_top1_mass,
    }


@numba.njit(nogil=True, cache=True)
def _stream_query_ig_sparse_range_numba(
    active_idx: np.ndarray,
    j_start: np.int32,
    j_end: np.int32,
    hist_2d: np.ndarray,
    pos_arr: np.ndarray,
    seq: np.ndarray,
    rev_sa: np.ndarray,
    first_lo: np.ndarray,
    first_hi: np.ndarray,
    vocab_size: np.int32,
    min_match_len: np.int32,
    max_match_len: np.int32,
    max_scan: np.int32,
    out_toks: np.ndarray,
    out_probs: np.ndarray,
    out_lens: np.ndarray,
    out_mlen: np.ndarray,
    out_cnt_eff: np.ndarray,
    out_top1: np.ndarray,
) -> None:
    samp_buf = np.empty(max_scan, dtype=np.int32)
    for j in range(j_start, j_end):
        slot = active_idx[j]
        best_l, lo, hi = _rev_sa_longest_match_hist(
            hist_2d[slot], pos_arr[slot], seq, rev_sa, first_lo, first_hi, vocab_size, max_match_len
        )
        n_u, ml, ce, t1 = _ig_sparse_from_span_numba(
            best_l, lo, hi, seq, rev_sa, vocab_size, min_match_len, max_scan,
            samp_buf, out_toks[j], out_probs[j],
        )
        out_lens[j] = n_u
        out_mlen[j] = ml
        out_cnt_eff[j] = ce
        out_top1[j] = t1


class InfiniGramStreamState:
    """Strictly CPU `fp64` streaming state matching `query_doc_ig_sparse` to exact `0.0` ULP."""

    def __init__(
        self,
        sa_idx: ReversedSuffixArrayIndex,
        *,
        min_match_len: int = 7,
        max_match_len: int = 64,
        max_scan: int = 256,
    ) -> None:
        min_l = int(min_match_len)
        max_l = int(max_match_len)
        ms = int(max_scan)
        if min_l <= 0 or max_l < min_l:
            raise ValueError(f"Require 1 <= min_match_len <= max_match_len, got {min_l}, {max_l}")
        if ms <= 0:
            raise ValueError(f"max_scan must be >= 1, got {ms}")

        self.sa_idx: ReversedSuffixArrayIndex = sa_idx
        self.min_match_len: int = min_l
        self.max_match_len: int = max_l
        self.max_scan: int = ms
        self._batch_size: int = 0
        self._hist: np.ndarray = np.empty((0, max_l), dtype=np.int32)
        self._pos: np.ndarray = np.empty(0, dtype=np.int32)

    def reset_batch(self, batch_size: int) -> None:
        B = int(batch_size)
        self._batch_size = B
        self._hist = np.full((B, self.max_match_len), -1, dtype=np.int32)
        self._pos = np.zeros(B, dtype=np.int32)

    def step_query_f64(self, active_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Pure idempotent step query matching `query_doc_ig_sparse` to exact `0.0` ULP."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        ms = self.max_scan

        ig_toks = np.full((B, ms), -1, dtype=np.int32)
        ig_probs = np.zeros((B, ms), dtype=np.float64)
        ig_lens = np.zeros(B, dtype=np.int32)
        ig_match_len = np.zeros(B, dtype=np.int32)
        ig_cnt_eff = np.zeros(B, dtype=np.float64)
        ig_top1_mass = np.zeros(B, dtype=np.float64)

        if B > 0 and self.sa_idx.length > 0:
            sa = self.sa_idx
            _dispatch_nogil_chunks(
                B,
                lambda js, je: _stream_query_ig_sparse_range_numba(
                    idx, np.int32(js), np.int32(je),
                    self._hist, self._pos,
                    sa.seq, sa.rev_sa, sa.first_lo, sa.first_hi,
                    np.int32(sa.vocab_size),
                    np.int32(self.min_match_len), np.int32(self.max_match_len), np.int32(ms),
                    ig_toks, ig_probs, ig_lens, ig_match_len, ig_cnt_eff, ig_top1_mass,
                ),
                min_per_worker=16,
            )

        return {
            "ig_toks": ig_toks,
            "ig_probs": ig_probs,
            "ig_lens": ig_lens,
            "ig_match_len": ig_match_len,
            "ig_cnt_eff": ig_cnt_eff,
            "ig_top1_mass": ig_top1_mass,
        }

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        _ig_step_observe_numba(idx, toks, self._hist, self._pos)


__all__ = [
    "InfiniGramStreamState",
    "compute_clean_gate_metrics",
    "compute_doc_fit_overlap",
    "filter_clean_docs",
    "query_doc_ig_sparse",
]
