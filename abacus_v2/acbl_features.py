"""Step 5 (`ACBL`) Causal CPU-fp64 Feature, Linear-State Forward/Adjoint & 2-Head Induction Kernels.

Strictly zero `torch.autograd`, zero `.backward()`, zero `index_add_` / `scatter_add_`:
- `VocabSyntaxTables` & `build_vocab_syntax_tables`: BPE surface geometry, delimiter deltas,
  sentence-end / non-punct-subject masks, and fit-only IDF / >=10K frequency flags.
- `FlatCorpus` & `build_flat_corpus`: Compact flat corpus with `sent_reset`, `subj_pos`,
  `subj_cnt`, and strictly causal 48-dim syntax/delimiter/surface/repetition features `z_f16`.
- Doc-batch streaming (`<= 64K` tokens -> `< 300 MB` transient) exact linear state forward
  (`compute_doc_batch_states_f32` / `_f64`), exact reverse-EMA & `count_t`-normalized
  sentence-subject adjoint (`accumulate_state_adjoints_f64`), and deterministic counting-sort
  CSR token gradient scatter (`scatter_batch_grad_csr_f64`).
- 2-Head content-addressed causal induction attention (`W = 128`, exact lag order, `t - d < 2`
  zero-wrap guard, `sim_1(t-1, d)` reuse): fast `compute_corpus_attn_cache_f16` (GPU tiled
  or CPU Numba) + strictly CPU `fp64` `extract_doc_eval_features_f64` & `ACBLStreamState`
  guaranteeing exact `0.0` ULP batch == stream parity (`probe_max_abs_diff == 0.0`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numba
import numpy as np
import torch

from .cache_kn6 import _dispatch_nogil_chunks

# ---------------------------------------------------------------------------
# Contract Constants
# ---------------------------------------------------------------------------
Z_DIM: int = 48
EMA_RHOS: tuple[float, float, float, float, float] = (0.70, 0.90, 0.97, 0.994, 0.92)
N_STATE_CHANNELS: int = 6
BILIN_STATE_IDX: tuple[int, int, int] = (1, 4, 5)
ATTN_HEAD_PARAMS: tuple[tuple[float, float], tuple[float, float]] = ((8.0, 0.35), (10.0, 0.25))


# ---------------------------------------------------------------------------
# 1. VocabSyntaxTables & FlatCorpus Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class VocabSyntaxTables:
    vocab_size: int
    bos_id: int
    is_sent_end: np.ndarray        # (V+1,) uint8
    is_non_punct_subj: np.ndarray  # (V+1,) uint8
    tok_surf_f64: np.ndarray       # (V+1, 8) float64
    delta_quote: np.ndarray        # (V+1,) int8
    delta_paren: np.ndarray        # (V+1,) int8
    delta_bracket: np.ndarray      # (V+1,) int8
    count_eq: np.ndarray           # (V+1,) int8
    has_quote: np.ndarray          # (V+1,) uint8
    has_paren: np.ndarray          # (V+1,) uint8
    has_period: np.ndarray         # (V+1,) uint8
    has_comma: np.ndarray          # (V+1,) uint8
    has_nl: np.ndarray             # (V+1,) uint8
    is_heading_start: np.ndarray   # (V+1,) uint8
    idf_tok: np.ndarray            # (V+1,) float64
    is_freq_10k: np.ndarray        # (V+1,) float64
    tok_counts: np.ndarray         # (V,) int64


@dataclass
class FlatCorpus:
    tok_ids: np.ndarray     # (N,) int32
    doc_starts: np.ndarray  # (D+1,) int64
    sent_reset: np.ndarray  # (N,) uint8
    subj_pos: np.ndarray    # (N, 4) int32 (corpus-global offsets, -1 unused)
    subj_cnt: np.ndarray    # (N,) int8 (0..4)
    z_f16: np.ndarray       # (N, 48) float16

    @property
    def n_tokens(self) -> int:
        return int(len(self.tok_ids))

    @property
    def n_docs(self) -> int:
        return int(max(0, len(self.doc_starts) - 1))

    def slice_doc_batch(
        self, d_lo: int, d_hi: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return batch-local `(tok_ids_b, doc_starts_b, sent_reset_b, subj_pos_b, subj_cnt_b, z_b)`."""
        t0 = int(self.doc_starts[d_lo])
        t1 = int(self.doc_starts[d_hi])
        tok_b = np.ascontiguousarray(self.tok_ids[t0:t1], dtype=np.int32)
        ds_b = np.ascontiguousarray(self.doc_starts[d_lo : d_hi + 1] - t0, dtype=np.int64)
        sr_b = np.ascontiguousarray(self.sent_reset[t0:t1], dtype=np.uint8)
        sp_raw = self.subj_pos[t0:t1]
        sp_b = np.where(sp_raw >= 0, sp_raw - np.int32(t0), np.int32(-1)).astype(np.int32, copy=False)
        sp_b = np.ascontiguousarray(sp_b, dtype=np.int32)
        sc_b = np.ascontiguousarray(self.subj_cnt[t0:t1], dtype=np.int8)
        z_b = np.ascontiguousarray(self.z_f16[t0:t1])
        return tok_b, ds_b, sr_b, sp_b, sc_b, z_b


def build_vocab_syntax_tables(
    vocab_bytes: Sequence[bytes], fit_docs: Sequence[np.ndarray]
) -> VocabSyntaxTables:
    """Build deterministic BPE syntax/delimiter/surface tables + fit-only IDF & >=10K flags."""
    V = len(vocab_bytes)
    bos_id = V
    vp1 = V + 1

    is_sent_end = np.zeros(vp1, dtype=np.uint8)
    is_non_punct_subj = np.zeros(vp1, dtype=np.uint8)
    tok_surf_f64 = np.zeros((vp1, 8), dtype=np.float64)
    delta_quote = np.zeros(vp1, dtype=np.int8)
    delta_paren = np.zeros(vp1, dtype=np.int8)
    delta_bracket = np.zeros(vp1, dtype=np.int8)
    count_eq = np.zeros(vp1, dtype=np.int8)
    has_quote = np.zeros(vp1, dtype=np.uint8)
    has_paren = np.zeros(vp1, dtype=np.uint8)
    has_period = np.zeros(vp1, dtype=np.uint8)
    has_comma = np.zeros(vp1, dtype=np.uint8)
    has_nl = np.zeros(vp1, dtype=np.uint8)
    is_heading_start = np.zeros(vp1, dtype=np.uint8)

    for v in range(V):
        b = bytes(vocab_bytes[v])
        blen = len(b)
        if blen == 0:
            continue

        has_alnum = False
        has_digit = False
        for c in b:
            if (48 <= c <= 57) or (65 <= c <= 90) or (97 <= c <= 122):
                has_alnum = True
                if 48 <= c <= 57:
                    has_digit = True

        if (46 in b) or (33 in b) or (63 in b) or (10 in b):
            is_sent_end[v] = np.uint8(1)
        if has_alnum:
            is_non_punct_subj[v] = np.uint8(1)

        stripped = b.strip(b" ")
        ends_sp = 1.0 if b[-1] == 32 else 0.0
        starts_sp = 1.0 if b[0] == 32 else 0.0
        has_int_sp = 1.0 if (len(stripped) > 0 and (32 in stripped)) else 0.0
        is_upper_start = 1.0 if (len(stripped) > 0 and (65 <= stripped[0] <= 90)) else 0.0
        is_all_lower = (
            1.0
            if (len(stripped) > 0 and all(97 <= c <= 122 for c in stripped))
            else 0.0
        )
        is_digit_f = 1.0 if has_digit else 0.0
        is_punct_nl = 1.0 if (not has_alnum) else 0.0
        len_feat = math.log1p(float(blen)) / 3.0

        tok_surf_f64[v, 0] = ends_sp
        tok_surf_f64[v, 1] = starts_sp
        tok_surf_f64[v, 2] = has_int_sp
        tok_surf_f64[v, 3] = is_upper_start
        tok_surf_f64[v, 4] = is_all_lower
        tok_surf_f64[v, 5] = is_digit_f
        tok_surf_f64[v, 6] = is_punct_nl
        tok_surf_f64[v, 7] = len_feat

        nq = b.count(b'"')
        np_open = b.count(b"(")
        np_close = b.count(b")")
        nb_open = b.count(b"[")
        nb_close = b.count(b"]")
        neq = b.count(b"=")

        delta_quote[v] = np.int8(nq & 1)
        delta_paren[v] = np.int8(max(-16, min(16, np_open - np_close)))
        delta_bracket[v] = np.int8(max(-16, min(16, nb_open - nb_close)))
        count_eq[v] = np.int8(min(16, neq))
        if nq > 0:
            has_quote[v] = np.uint8(1)
        if np_open > 0 or np_close > 0:
            has_paren[v] = np.uint8(1)
        if 46 in b:
            has_period[v] = np.uint8(1)
        if 44 in b:
            has_comma[v] = np.uint8(1)
        if 10 in b:
            has_nl[v] = np.uint8(1)
        lst = b.lstrip(b" \n")
        if len(lst) > 0 and lst[0] == 61:  # '='
            is_heading_start[v] = np.uint8(1)

    # Fit-only token frequency & IDF statistics (strictly zero dev/gate touch)
    tok_counts = np.zeros(V, dtype=np.int64)
    df = np.zeros(V, dtype=np.int64)
    n_docs = 0
    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) == 0:
            continue
        n_docs += 1
        tok_counts += np.bincount(arr, minlength=V)
        df[np.unique(arr)] += 1

    idf_tok = np.zeros(vp1, dtype=np.float64)
    is_freq_10k = np.zeros(vp1, dtype=np.float64)
    if V > 0:
        idf_tok[:V] = np.log((float(n_docs) + 1.0) / (df.astype(np.float64) + 1.0))
        is_freq_10k[:V] = (tok_counts >= 10_000).astype(np.float64)

    return VocabSyntaxTables(
        vocab_size=V,
        bos_id=bos_id,
        is_sent_end=is_sent_end,
        is_non_punct_subj=is_non_punct_subj,
        tok_surf_f64=tok_surf_f64,
        delta_quote=delta_quote,
        delta_paren=delta_paren,
        delta_bracket=delta_bracket,
        count_eq=count_eq,
        has_quote=has_quote,
        has_paren=has_paren,
        has_period=has_period,
        has_comma=has_comma,
        has_nl=has_nl,
        is_heading_start=is_heading_start,
        idf_tok=idf_tok,
        is_freq_10k=is_freq_10k,
        tok_counts=tok_counts,
    )


# ---------------------------------------------------------------------------
# 2. Strictly Causal 48-Dim Syntax/Delimiter/Surface/Repetition Feature Kernels
# ---------------------------------------------------------------------------
# Per-slot integer tracker layout (`st_i` length 13):
# 0: doc_pos
# 1: sent_pos
# 2: prev_sent_len
# 3: quote_open_parity (0/1)
# 4: paren_depth
# 5: bracket_depth
# 6: in_heading_line (0/1)
# 7: heading_eq_count
# 8: toks_since_quote
# 9: toks_since_paren
# 10: toks_since_period
# 11: toks_since_comma
# 12: toks_since_nl
_Z_STATE_LEN: int = 13


@numba.njit(cache=True)
def _z_init_state(st_i: np.ndarray) -> None:
    st_i[0] = np.int32(0)
    st_i[1] = np.int32(0)
    st_i[2] = np.int32(0)
    st_i[3] = np.int32(0)
    st_i[4] = np.int32(0)
    st_i[5] = np.int32(0)
    st_i[6] = np.int32(0)
    st_i[7] = np.int32(0)
    st_i[8] = np.int32(1000)
    st_i[9] = np.int32(1000)
    st_i[10] = np.int32(1000)
    st_i[11] = np.int32(1000)
    st_i[12] = np.int32(0)


@numba.njit(cache=True)
def _z_emit_row_f64(
    st_i: np.ndarray,
    hist_ring: np.ndarray,
    rep_window: np.int32,
    bos_id: np.int32,
    tok_surf_f64: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
    out_row: np.ndarray,
) -> None:
    """Emit strictly causal 48-dim `z_t` in CPU `fp64` from tracker + right-aligned `hist_ring`."""
    W = np.int32(len(hist_ring))
    doc_pos = st_i[0]
    sent_pos = st_i[1]
    prev_sent_len = st_i[2]
    q_par = st_i[3]
    p_dep = st_i[4]
    b_dep = st_i[5]
    in_hd = st_i[6]
    hd_eq = st_i[7]

    p_clip = p_dep if p_dep > 0 else np.int32(0)
    if p_clip > 4:
        p_clip = np.int32(4)
    b_clip = b_dep if b_dep > 0 else np.int32(0)
    if b_clip > 4:
        b_clip = np.int32(4)
    eq_clip = hd_eq if hd_eq < 8 else np.int32(8)

    # [0..15]: delimiter, heading, recency, and position geometry
    out_row[0] = float(q_par)
    out_row[1] = float(p_clip) * 0.25
    out_row[2] = float(b_clip) * 0.25
    out_row[3] = float(in_hd)
    out_row[4] = float(eq_clip) * 0.25
    out_row[5] = math.log1p(float(st_i[8])) / 6.0
    out_row[6] = math.log1p(float(st_i[9])) / 6.0
    out_row[7] = math.log1p(float(st_i[10])) / 6.0
    out_row[8] = math.log1p(float(st_i[11])) / 6.0
    out_row[9] = math.log1p(float(st_i[12])) / 6.0
    out_row[10] = 1.0 if doc_pos == 0 else 0.0
    out_row[11] = 1.0 if sent_pos == 0 else 0.0
    out_row[12] = 1.0 if (doc_pos == 0 or st_i[12] == 0) else 0.0
    out_row[13] = math.log1p(float(doc_pos)) / 9.0
    out_row[14] = math.log1p(float(sent_pos)) / 6.0
    out_row[15] = math.log1p(float(prev_sent_len)) / 6.0

    w1 = hist_ring[W - 1] if doc_pos >= 1 else bos_id
    w2 = hist_ring[W - 2] if doc_pos >= 2 else bos_id
    w3 = hist_ring[W - 3] if doc_pos >= 3 else bos_id
    w4 = hist_ring[W - 4] if doc_pos >= 4 else bos_id

    # [16..31]: BPE surface geometry of w_{t-1} and w_{t-2}
    for j in range(8):
        out_row[16 + j] = tok_surf_f64[w1, j]
        out_row[24 + j] = tok_surf_f64[w2, j]

    # [32..39]: fit IDF/12 and >=10K frequency flags for w_{t-1..t-4}
    out_row[32] = idf_tok[w1] / 12.0
    out_row[33] = idf_tok[w2] / 12.0
    out_row[34] = idf_tok[w3] / 12.0
    out_row[35] = idf_tok[w4] / 12.0
    out_row[36] = is_freq_10k[w1]
    out_row[37] = is_freq_10k[w2]
    out_row[38] = is_freq_10k[w3]
    out_row[39] = is_freq_10k[w4]

    # [40..47]: causal repetition/burst flags inside rep_window (strictly w_{<=t-2})
    rec_w1 = rep_window + np.int32(1)
    rec_bi = rep_window + np.int32(1)
    if doc_pos >= 2:
        max_d = doc_pos - np.int32(1)
        if max_d > rep_window:
            max_d = rep_window
        for d in range(1, max_d + 1):
            if hist_ring[W - 1 - d] == w1:
                rec_w1 = np.int32(d)
                break
        if doc_pos >= 3:
            max_db = doc_pos - np.int32(2)
            if max_db > rep_window:
                max_db = rep_window
            for d in range(1, max_db + 1):
                if hist_ring[W - 1 - d] == w1 and hist_ring[W - 2 - d] == w2:
                    rec_bi = np.int32(d)
                    break

    out_row[40] = 1.0 if rec_w1 <= 8 else 0.0
    out_row[41] = 1.0 if rec_w1 <= 32 else 0.0
    out_row[42] = 1.0 if rec_w1 <= rep_window else 0.0
    out_row[43] = math.log1p(float(rec_w1)) / 5.0
    out_row[44] = 1.0 if rec_bi <= rep_window else 0.0
    out_row[45] = math.log1p(float(rec_bi)) / 5.0
    out_row[46] = 1.0 if (doc_pos >= 2 and w1 == w2) else 0.0
    out_row[47] = 1.0 if (doc_pos >= 3 and w1 == w3) else 0.0


@numba.njit(cache=True)
def _z_observe_token(
    tok: np.int32,
    st_i: np.ndarray,
    is_sent_end: np.ndarray,
    delta_quote: np.ndarray,
    delta_paren: np.ndarray,
    delta_bracket: np.ndarray,
    count_eq: np.ndarray,
    has_quote: np.ndarray,
    has_paren: np.ndarray,
    has_period: np.ndarray,
    has_comma: np.ndarray,
    has_nl: np.ndarray,
    is_heading_start: np.ndarray,
) -> None:
    """Advance per-slot syntax/delimiter/pos tracker after observing `tok`."""
    doc_pos = st_i[0]
    sent_pos = st_i[1]
    at_line_start = (doc_pos == 0) or (st_i[12] == 0)

    if has_nl[tok] != 0:
        st_i[3] = np.int32(0)
        st_i[4] = np.int32(0)
        st_i[5] = np.int32(0)
        st_i[6] = np.int32(0)
        st_i[7] = np.int32(0)
        st_i[12] = np.int32(0)
    else:
        st_i[3] = st_i[3] ^ np.int32(delta_quote[tok])
        pd = st_i[4] + np.int32(delta_paren[tok])
        st_i[4] = pd if pd > 0 else np.int32(0)
        bd = st_i[5] + np.int32(delta_bracket[tok])
        st_i[5] = bd if bd > 0 else np.int32(0)
        if at_line_start and is_heading_start[tok] != 0:
            st_i[6] = np.int32(1)
        if st_i[6] != 0:
            st_i[7] = st_i[7] + np.int32(count_eq[tok])
        st_i[12] = st_i[12] + np.int32(1)

    st_i[8] = np.int32(0) if has_quote[tok] != 0 else (st_i[8] + np.int32(1))
    st_i[9] = np.int32(0) if has_paren[tok] != 0 else (st_i[9] + np.int32(1))
    st_i[10] = np.int32(0) if has_period[tok] != 0 else (st_i[10] + np.int32(1))
    st_i[11] = np.int32(0) if has_comma[tok] != 0 else (st_i[11] + np.int32(1))

    if is_sent_end[tok] != 0:
        st_i[2] = sent_pos + np.int32(1)
        st_i[1] = np.int32(0)
    else:
        st_i[1] = sent_pos + np.int32(1)
    st_i[0] = doc_pos + np.int32(1)


@numba.njit(nogil=True, cache=True)
def _build_flat_corpus_range_numba(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    base_tok: np.int64,
    rep_window: np.int32,
    bos_id: np.int32,
    is_sent_end: np.ndarray,
    is_non_punct_subj: np.ndarray,
    tok_surf_f64: np.ndarray,
    delta_quote: np.ndarray,
    delta_paren: np.ndarray,
    delta_bracket: np.ndarray,
    count_eq: np.ndarray,
    has_quote: np.ndarray,
    has_paren: np.ndarray,
    has_period: np.ndarray,
    has_comma: np.ndarray,
    has_nl: np.ndarray,
    is_heading_start: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
    out_sent_reset: np.ndarray,
    out_subj_pos: np.ndarray,
    out_subj_cnt: np.ndarray,
    out_z_f64: np.ndarray,
) -> None:
    W = rep_window + np.int32(4)
    st_i = np.empty(_Z_STATE_LEN, dtype=np.int32)
    hist_ring = np.empty(W, dtype=np.int32)
    cur_subj = np.empty(4, dtype=np.int32)

    for di in range(d_start, d_end):
        t0 = doc_starts[di]
        t1 = doc_starts[di + 1]
        _z_init_state(st_i)
        for k in range(W):
            hist_ring[k] = bos_id
        cur_cnt = np.int8(0)
        for j in range(4):
            cur_subj[j] = np.int32(-1)
        next_rst = np.uint8(1)

        for t in range(t0, t1):
            out_sent_reset[t] = next_rst
            out_subj_cnt[t] = cur_cnt
            for j in range(4):
                out_subj_pos[t, j] = cur_subj[j]

            _z_emit_row_f64(
                st_i, hist_ring, rep_window, bos_id, tok_surf_f64, idf_tok, is_freq_10k,
                out_z_f64[t - base_tok],
            )

            wt = tok_ids[t]
            _z_observe_token(
                wt, st_i, is_sent_end, delta_quote, delta_paren, delta_bracket,
                count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
            )
            for k in range(W - 1):
                hist_ring[k] = hist_ring[k + 1]
            hist_ring[W - 1] = wt

            if is_sent_end[wt] != 0:
                next_rst = np.uint8(1)
                cur_cnt = np.int8(0)
                for j in range(4):
                    cur_subj[j] = np.int32(-1)
            else:
                next_rst = np.uint8(0)
                if is_non_punct_subj[wt] != 0 and cur_cnt < 4:
                    cur_subj[cur_cnt] = np.int32(t)
                    cur_cnt = np.int8(cur_cnt + 1)


def build_flat_corpus(
    docs: Sequence[np.ndarray],
    tables: VocabSyntaxTables,
    *,
    rep_window: int = 128,
) -> FlatCorpus:
    """Pack documents into a compact `FlatCorpus` with CPU-fp64-computed `z_f16`, `sent_reset`, `subj_pos`."""
    non_empty_lens = [len(d) for d in docs]
    n_docs = len(docs)
    doc_starts = np.zeros(n_docs + 1, dtype=np.int64)
    if n_docs > 0:
        doc_starts[1:] = np.cumsum(non_empty_lens, dtype=np.int64)
    n_tok = int(doc_starts[-1])

    tok_ids = np.empty(n_tok, dtype=np.int32)
    for di, d in enumerate(docs):
        s, e = int(doc_starts[di]), int(doc_starts[di + 1])
        if e > s:
            tok_ids[s:e] = np.asarray(d, dtype=np.int32)

    sent_reset = np.empty(n_tok, dtype=np.uint8)
    subj_pos = np.empty((n_tok, 4), dtype=np.int32)
    subj_cnt = np.empty(n_tok, dtype=np.int8)
    z_f16 = np.empty((n_tok, Z_DIM), dtype=np.float16)

    if n_tok > 0:
        # Process in <=131K-token doc chunks (~50 MB fp64 scratch) -> NumPy exact fp64->fp16 cast
        chunk_cap = 131_072
        d_lo = 0
        while d_lo < n_docs:
            t_lo = int(doc_starts[d_lo])
            d_hi = d_lo + 1
            while d_hi < n_docs and (int(doc_starts[d_hi + 1]) - t_lo) <= chunk_cap:
                d_hi += 1
            t_hi = int(doc_starts[d_hi])
            n_ch = t_hi - t_lo
            if n_ch > 0:
                z_ch = np.empty((n_ch, Z_DIM), dtype=np.float64)
                n_d_ch = d_hi - d_lo
                _dispatch_nogil_chunks(
                    n_d_ch,
                    lambda ds, de, _d0=d_lo, _t0=t_lo, _z=z_ch: _build_flat_corpus_range_numba(
                        tok_ids, doc_starts, np.int32(_d0 + ds), np.int32(_d0 + de),
                        np.int64(_t0), np.int32(rep_window), np.int32(tables.bos_id),
                        tables.is_sent_end, tables.is_non_punct_subj, tables.tok_surf_f64,
                        tables.delta_quote, tables.delta_paren, tables.delta_bracket,
                        tables.count_eq, tables.has_quote, tables.has_paren,
                        tables.has_period, tables.has_comma, tables.has_nl,
                        tables.is_heading_start, tables.idf_tok, tables.is_freq_10k,
                        sent_reset, subj_pos, subj_cnt, _z,
                    ),
                    min_per_worker=1,
                )
                z_f16[t_lo:t_hi] = z_ch.astype(np.float16)
            d_lo = d_hi

    return FlatCorpus(
        tok_ids=tok_ids,
        doc_starts=doc_starts,
        sent_reset=sent_reset,
        subj_pos=subj_pos,
        subj_cnt=subj_cnt,
        z_f16=z_f16,
    )


# ---------------------------------------------------------------------------
# 3. Doc-Batch Streaming Linear State Forward, Exact Adjoint & CSR Scatter
# ---------------------------------------------------------------------------
@numba.njit(nogil=True, cache=True)
def _compute_states_range_f64(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    U_f64: np.ndarray,
    out_s: np.ndarray,
) -> None:
    d_u = U_f64.shape[1]
    r0, r1, r2, r3, r4 = 0.70, 0.90, 0.97, 0.994, 0.92
    a0, a1, a2, a3, a4 = 1.0 - r0, 1.0 - r1, 1.0 - r2, 1.0 - r3, 1.0 - r4

    for di in range(d_start, d_end):
        t0 = int(doc_starts_b[di])
        t1 = int(doc_starts_b[di + 1])
        if t1 <= t0:
            continue
        # t == t0: all 6 state channels are strictly 0
        for m in range(6):
            for j in range(d_u):
                out_s[t0, m, j] = 0.0

        for t in range(t0 + 1, t1):
            w_prev = tok_ids_b[t - 1]
            rst = sent_reset_b[t] != 0
            for j in range(d_u):
                uj = U_f64[w_prev, j]
                out_s[t, 0, j] = r0 * out_s[t - 1, 0, j] + a0 * uj
                out_s[t, 1, j] = r1 * out_s[t - 1, 1, j] + a1 * uj
                out_s[t, 2, j] = r2 * out_s[t - 1, 2, j] + a2 * uj
                out_s[t, 3, j] = r3 * out_s[t - 1, 3, j] + a3 * uj
                if rst:
                    out_s[t, 4, j] = 0.0
                else:
                    out_s[t, 4, j] = r4 * out_s[t - 1, 4, j] + a4 * uj

            cnt = int(subj_cnt_b[t])
            if cnt > 0:
                inv_c = 1.0 / float(cnt)
                for j in range(d_u):
                    acc = 0.0
                    for k in range(cnt):
                        acc += U_f64[tok_ids_b[subj_pos_b[t, k]], j]
                    out_s[t, 5, j] = acc * inv_c
            else:
                for j in range(d_u):
                    out_s[t, 5, j] = 0.0


@numba.njit(nogil=True, cache=True)
def _compute_states_range_f32(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    U_f32: np.ndarray,
    out_s: np.ndarray,
) -> None:
    d_u = U_f32.shape[1]
    r0 = np.float32(0.70)
    r1 = np.float32(0.90)
    r2 = np.float32(0.97)
    r3 = np.float32(0.994)
    r4 = np.float32(0.92)
    a0 = np.float32(1.0 - 0.70)
    a1 = np.float32(1.0 - 0.90)
    a2 = np.float32(1.0 - 0.97)
    a3 = np.float32(1.0 - 0.994)
    a4 = np.float32(1.0 - 0.92)

    for di in range(d_start, d_end):
        t0 = int(doc_starts_b[di])
        t1 = int(doc_starts_b[di + 1])
        if t1 <= t0:
            continue
        for m in range(6):
            for j in range(d_u):
                out_s[t0, m, j] = np.float32(0.0)

        for t in range(t0 + 1, t1):
            w_prev = tok_ids_b[t - 1]
            rst = sent_reset_b[t] != 0
            for j in range(d_u):
                uj = U_f32[w_prev, j]
                out_s[t, 0, j] = r0 * out_s[t - 1, 0, j] + a0 * uj
                out_s[t, 1, j] = r1 * out_s[t - 1, 1, j] + a1 * uj
                out_s[t, 2, j] = r2 * out_s[t - 1, 2, j] + a2 * uj
                out_s[t, 3, j] = r3 * out_s[t - 1, 3, j] + a3 * uj
                if rst:
                    out_s[t, 4, j] = np.float32(0.0)
                else:
                    out_s[t, 4, j] = r4 * out_s[t - 1, 4, j] + a4 * uj

            cnt = int(subj_cnt_b[t])
            if cnt > 0:
                inv_c = np.float32(1.0 / float(cnt))
                for j in range(d_u):
                    acc = np.float32(0.0)
                    for k in range(cnt):
                        acc += U_f32[tok_ids_b[subj_pos_b[t, k]], j]
                    out_s[t, 5, j] = acc * inv_c
            else:
                for j in range(d_u):
                    out_s[t, 5, j] = np.float32(0.0)


def compute_doc_batch_states_f64(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    U_f64: np.ndarray,
) -> np.ndarray:
    """Compute exact linear states `(B_tok, 6, d_u) float64` for a doc-batch (batch-local offsets)."""
    tok = np.ascontiguousarray(tok_ids_b, dtype=np.int32)
    ds = np.ascontiguousarray(doc_starts_b, dtype=np.int64)
    sr = np.ascontiguousarray(sent_reset_b, dtype=np.uint8)
    sp = np.ascontiguousarray(subj_pos_b, dtype=np.int32)
    sc = np.ascontiguousarray(subj_cnt_b, dtype=np.int8)
    U = np.ascontiguousarray(U_f64, dtype=np.float64)

    B_tok = len(tok)
    d_u = U.shape[1]
    out = np.empty((B_tok, N_STATE_CHANNELS, d_u), dtype=np.float64)
    n_docs = max(0, len(ds) - 1)
    if B_tok > 0 and n_docs > 0:
        _dispatch_nogil_chunks(
            n_docs,
            lambda d0, d1: _compute_states_range_f64(
                tok, ds, np.int32(d0), np.int32(d1), sr, sp, sc, U, out
            ),
            min_per_worker=1,
        )
    return out


def compute_doc_batch_states_f32(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    U_f32: np.ndarray,
) -> np.ndarray:
    """Compute linear states `(B_tok, 6, d_u) float32` for a doc-batch (<=64K toks -> <300 MB)."""
    tok = np.ascontiguousarray(tok_ids_b, dtype=np.int32)
    ds = np.ascontiguousarray(doc_starts_b, dtype=np.int64)
    sr = np.ascontiguousarray(sent_reset_b, dtype=np.uint8)
    sp = np.ascontiguousarray(subj_pos_b, dtype=np.int32)
    sc = np.ascontiguousarray(subj_cnt_b, dtype=np.int8)
    U = np.ascontiguousarray(U_f32, dtype=np.float32)

    B_tok = len(tok)
    d_u = U.shape[1]
    out = np.empty((B_tok, N_STATE_CHANNELS, d_u), dtype=np.float32)
    n_docs = max(0, len(ds) - 1)
    if B_tok > 0 and n_docs > 0:
        _dispatch_nogil_chunks(
            n_docs,
            lambda d0, d1: _compute_states_range_f32(
                tok, ds, np.int32(d0), np.int32(d1), sr, sp, sc, U, out
            ),
            min_per_worker=1,
        )
    return out


@numba.njit(nogil=True, cache=True)
def _accumulate_state_adjoints_range_f64(
    g_add_s: np.ndarray,
    g_bilin_s_lag: np.ndarray,
    doc_starts_b: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    out_g_tok_f64: np.ndarray,
) -> None:
    d_u = out_g_tok_f64.shape[1]
    rhos = np.array([0.70, 0.90, 0.97, 0.994, 0.92], dtype=np.float64)
    q = np.empty(d_u, dtype=np.float64)

    for di in range(d_start, d_end):
        t0 = int(doc_starts_b[di])
        t1 = int(doc_starts_b[di + 1])
        if t1 <= t0:
            continue

        # Channels 0..4: exact reverse linear EMA scan (with lagged bilinear channels 1 & 4)
        for m in range(5):
            rho = rhos[m]
            one_m_rho = 1.0 - rho
            is_sent = m == 4
            bilin_i = np.int32(0) if m == 1 else (np.int32(1) if m == 4 else np.int32(-1))

            for j in range(d_u):
                q[j] = 0.0

            for t in range(t1 - 1, t0 - 1, -1):
                if t == t1 - 1:
                    for j in range(d_u):
                        q[j] = float(g_add_s[t, m, j])
                else:
                    keep = 0.0 if (is_sent and sent_reset_b[t + 1] != 0) else rho
                    if bilin_i >= 0:
                        for j in range(d_u):
                            q[j] = float(g_add_s[t, m, j]) + float(g_bilin_s_lag[t + 1, bilin_i, j]) + keep * q[j]
                    else:
                        for j in range(d_u):
                            q[j] = float(g_add_s[t, m, j]) + keep * q[j]

                if t > t0 and ((not is_sent) or sent_reset_b[t] == 0):
                    tm1 = t - 1
                    for j in range(d_u):
                        out_g_tok_f64[tm1, j] += one_m_rho * q[j]

        # Channel 5: exact count_t-normalized sentence-subject pool adjoint (+ lagged bilinear channel 2)
        for t in range(t0, t1):
            cnt = int(subj_cnt_b[t])
            if cnt > 0:
                inv_c = 1.0 / float(cnt)
                for k in range(cnt):
                    p = subj_pos_b[t, k]
                    for j in range(d_u):
                        out_g_tok_f64[p, j] += float(g_add_s[t, 5, j]) * inv_c
            if t > t0:
                cnt_p = int(subj_cnt_b[t - 1])
                if cnt_p > 0:
                    inv_cp = 1.0 / float(cnt_p)
                    for k in range(cnt_p):
                        p = subj_pos_b[t - 1, k]
                        for j in range(d_u):
                            out_g_tok_f64[p, j] += float(g_bilin_s_lag[t, 2, j]) * inv_cp


def accumulate_state_adjoints_f64(
    g_add_s: np.ndarray,
    g_bilin_s_lag: np.ndarray,
    doc_starts_b: np.ndarray,
    sent_reset_b: np.ndarray,
    subj_pos_b: np.ndarray,
    subj_cnt_b: np.ndarray,
    out_g_tok_f64: np.ndarray,
) -> None:
    """Accumulate exact linear state adjoints into `out_g_tok_f64 (B_tok, d_u)` in-place."""
    ga = np.ascontiguousarray(g_add_s)
    gb = np.ascontiguousarray(g_bilin_s_lag)
    ds = np.ascontiguousarray(doc_starts_b, dtype=np.int64)
    sr = np.ascontiguousarray(sent_reset_b, dtype=np.uint8)
    sp = np.ascontiguousarray(subj_pos_b, dtype=np.int32)
    sc = np.ascontiguousarray(subj_cnt_b, dtype=np.int8)
    n_docs = max(0, len(ds) - 1)
    if len(out_g_tok_f64) == 0 or n_docs == 0:
        return
    _dispatch_nogil_chunks(
        n_docs,
        lambda d0, d1: _accumulate_state_adjoints_range_f64(
            ga, gb, ds, np.int32(d0), np.int32(d1), sr, sp, sc, out_g_tok_f64
        ),
        min_per_worker=1,
    )


@numba.njit(cache=True)
def _build_batch_token_csr_numba(tok_ids_b: np.ndarray, n_vocab_rows: np.int32) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic counting-sort CSR mapping each token row `v` to ascending batch positions."""
    m = len(tok_ids_b)
    counts = np.zeros(n_vocab_rows, dtype=np.int32)
    for i in range(m):
        counts[tok_ids_b[i]] += np.int32(1)
    offsets = np.empty(n_vocab_rows + np.int32(1), dtype=np.int32)
    acc = np.int32(0)
    for v in range(n_vocab_rows):
        offsets[v] = acc
        acc += counts[v]
    offsets[n_vocab_rows] = acc

    order = np.empty(m, dtype=np.int32)
    cur = offsets[:-1].copy()
    for i in range(m):
        v = tok_ids_b[i]
        p = cur[v]
        order[p] = np.int32(i)
        cur[v] = p + np.int32(1)
    return offsets, order


@numba.njit(nogil=True, cache=True)
def _scatter_csr_range_f64(
    offsets: np.ndarray,
    order: np.ndarray,
    g_tok_f64: np.ndarray,
    v_start: np.int32,
    v_end: np.int32,
    out_grad_u_f64: np.ndarray,
) -> None:
    d_u = out_grad_u_f64.shape[1]
    for v in range(v_start, v_end):
        s = offsets[v]
        e = offsets[v + 1]
        if e > s:
            for k in range(s, e):
                p = order[k]
                for j in range(d_u):
                    out_grad_u_f64[v, j] += g_tok_f64[p, j]


def scatter_batch_grad_csr_f64(
    tok_ids_b: np.ndarray,
    g_tok_f64: np.ndarray,
    out_grad_u_f64: np.ndarray,
) -> None:
    """Deterministic zero-race counting-sort CSR accumulation into `out_grad_u_f64 (V+1, d_u)`."""
    tok = np.ascontiguousarray(tok_ids_b, dtype=np.int32)
    gt = np.ascontiguousarray(g_tok_f64, dtype=np.float64)
    n_rows = int(out_grad_u_f64.shape[0])
    if len(tok) == 0 or n_rows == 0:
        return
    offsets, order = _build_batch_token_csr_numba(tok, np.int32(n_rows))
    _dispatch_nogil_chunks(
        n_rows,
        lambda vs, ve: _scatter_csr_range_f64(
            offsets, order, gt, np.int32(vs), np.int32(ve), out_grad_u_f64
        ),
        min_per_worker=128,
    )


# ---------------------------------------------------------------------------
# 4. 2-Head Causal Induction Attention (W=128, exact lag order, t-d<2 safe)
# ---------------------------------------------------------------------------
def _normalize_u_rows_f64(U_f64: np.ndarray) -> np.ndarray:
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    norms = np.sqrt(np.sum(U * U, axis=1, keepdims=True))
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(U / norms, dtype=np.float64)


@numba.njit(cache=True)
def _dot_f64(a: np.ndarray, b: np.ndarray) -> float:
    acc = 0.0
    for k in range(len(a)):
        acc += a[k] * b[k]
    return acc


@numba.njit(cache=True)
def _build_log_lag_lut(attn_window: np.int32) -> np.ndarray:
    lut = np.zeros(attn_window + np.int32(1), dtype=np.float64)
    for d in range(1, attn_window + 1):
        lut[d] = math.log(float(d))
    return lut


@numba.njit(nogil=True, cache=True)
def _corpus_attn_cache_range_numba(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    base_tok: np.int64,
    U_f64: np.ndarray,
    U_hat_f64: np.ndarray,
    attn_window: np.int32,
    log_lag: np.ndarray,
    out_a_f64: np.ndarray,
) -> None:
    d_u = U_f64.shape[1]
    tau1, gam1 = 8.0, 0.35
    tau2, gam2 = 10.0, 0.25

    prev_sim1 = np.empty(attn_window, dtype=np.float64)
    cur_sim1 = np.empty(attn_window, dtype=np.float64)
    sc1 = np.empty(attn_window, dtype=np.float64)
    sc2 = np.empty(attn_window, dtype=np.float64)
    a0_buf = np.empty(d_u, dtype=np.float64)
    a1_buf = np.empty(d_u, dtype=np.float64)

    for di in range(d_start, d_end):
        t0 = int(doc_starts[di])
        t1 = int(doc_starts[di + 1])
        prev_nc = np.int32(0)

        for t in range(t0, t1):
            rel = t - t0
            out_i = t - base_tok
            if rel <= 1:
                for j in range(d_u):
                    out_a_f64[out_i, 0, j] = 0.0
                    out_a_f64[out_i, 1, j] = 0.0
                prev_nc = np.int32(0)
                continue

            nc = rel - 1
            if nc > attn_window:
                nc = int(attn_window)

            q1_row = U_hat_f64[tok_ids[t - 1]]
            mx1 = -1e300
            mx2 = -1e300
            for d in range(1, nc + 1):
                s1 = _dot_f64(q1_row, U_hat_f64[tok_ids[t - d - 1]])
                cur_sim1[d - 1] = s1
                # Reuse prior step's sim_1(t-1, d) when rel - d >= 2 (i.e. d <= prev_nc); 0.0 when rel - d < 2!
                s2 = prev_sim1[d - 1] if (d <= prev_nc and (rel - d) >= 2) else 0.0
                v1 = tau1 * s1 - gam1 * log_lag[d]
                v2 = tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag[d]
                sc1[d - 1] = v1
                sc2[d - 1] = v2
                if v1 > mx1:
                    mx1 = v1
                if v2 > mx2:
                    mx2 = v2

            sum1 = 0.0
            sum2 = 0.0
            for d in range(nc):
                e1 = math.exp(sc1[d] - mx1)
                e2 = math.exp(sc2[d] - mx2)
                sc1[d] = e1
                sc2[d] = e2
                sum1 += e1
                sum2 += e2
            inv1 = 1.0 / sum1
            inv2 = 1.0 / sum2

            for j in range(d_u):
                a0_buf[j] = 0.0
                a1_buf[j] = 0.0
            for d in range(1, nc + 1):
                w1 = sc1[d - 1] * inv1
                w2 = sc2[d - 1] * inv2
                val_row = U_f64[tok_ids[t - d]]
                for j in range(d_u):
                    vj = val_row[j]
                    a0_buf[j] += w1 * vj
                    a1_buf[j] += w2 * vj

            for j in range(d_u):
                out_a_f64[out_i, 0, j] = a0_buf[j]
                out_a_f64[out_i, 1, j] = a1_buf[j]

            for d in range(nc):
                prev_sim1[d] = cur_sim1[d]
            prev_nc = np.int32(nc)


@torch.no_grad()
def _compute_corpus_attn_cache_torch(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    U_f64: np.ndarray,
    *,
    attn_window: int = 128,
    device: str = "cuda",
    chunk_tokens: int = 4096,
) -> np.ndarray:
    """Tiled PyTorch exact-lag induction cache `(N, 2, d_u) fp16` (fast GPU fit refresh path)."""
    n_tok = len(tok_ids)
    d_u = U_f64.shape[1]
    out = np.zeros((n_tok, 2, d_u), dtype=np.float16)
    if n_tok == 0:
        return out

    dev = torch.device(device)
    U_t = torch.from_numpy(np.ascontiguousarray(U_f64, dtype=np.float32)).to(device=dev)
    U_hat_t = torch.from_numpy(np.ascontiguousarray(_normalize_u_rows_f64(U_f64), dtype=np.float32)).to(device=dev)

    # Compute per-token doc-relative position (0, 1, 2, ...) for exact doc-boundary masking
    n_docs = max(0, len(doc_starts) - 1)
    doc_pos_np = np.empty(n_tok, dtype=np.int32)
    for di in range(n_docs):
        s, e = int(doc_starts[di]), int(doc_starts[di + 1])
        if e > s:
            doc_pos_np[s:e] = np.arange(e - s, dtype=np.int32)

    W = int(attn_window)
    d_vec = torch.arange(1, W + 1, device=dev, dtype=torch.long)  # (W,)
    log_lag = torch.log(d_vec.to(dtype=torch.float32))  # (W,)
    tau1, gam1 = 8.0, 0.35
    tau2, gam2 = 10.0, 0.25
    neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)

    for c0 in range(0, n_tok, chunk_tokens):
        c1 = min(n_tok, c0 + chunk_tokens)
        B = c1 - c0
        # Pull padded slice [lo_pad .. c1) covering lags up to W + 2
        pad_left = min(c0, W + 2)
        lo_pad = c0 - pad_left
        tok_slice = torch.from_numpy(np.ascontiguousarray(tok_ids[lo_pad:c1], dtype=np.int64)).to(device=dev)
        pos_b = torch.from_numpy(np.ascontiguousarray(doc_pos_np[c0:c1], dtype=np.int64)).to(device=dev)  # (B,)
        local_t = torch.arange(pad_left, pad_left + B, device=dev, dtype=torch.long)  # (B,)

        # Validity masks: valid1 requires d <= pos_b - 1 (i.e. pos_b >= d + 1); valid2 requires pos_b >= d + 2
        valid1 = pos_b[:, None] > d_vec[None, :]          # (B, W)
        valid2 = pos_b[:, None] >= (d_vec[None, :] + 2)   # (B, W)
        has_any = pos_b >= 2                               # (B,)

        idx_q1 = torch.clamp(local_t - 1, min=0)
        idx_q2 = torch.clamp(local_t - 2, min=0)
        q1_hat = U_hat_t[tok_slice[idx_q1]]  # (B, d_u)
        q2_hat = U_hat_t[tok_slice[idx_q2]]  # (B, d_u)

        # Gather exact lag indices safely clamped (masked out wherever invalid!)
        k1_idx = torch.clamp(local_t[:, None] - d_vec[None, :] - 1, min=0)  # (B, W)
        k2_idx = torch.clamp(local_t[:, None] - d_vec[None, :] - 2, min=0)  # (B, W)
        v_idx = torch.clamp(local_t[:, None] - d_vec[None, :], min=0)       # (B, W)

        # Compute sim1 and sim2 cleanly in (B, W) via batched dot product
        # Tile over W in 32-lag blocks to keep peak GPU VRAM tiny (< 400 MB)
        sc1 = torch.empty((B, W), device=dev, dtype=torch.float32)
        sc2 = torch.empty((B, W), device=dev, dtype=torch.float32)
        lag_tile = 32
        for l0 in range(0, W, lag_tile):
            l1 = min(W, l0 + lag_tile)
            K1 = U_hat_t[tok_slice[k1_idx[:, l0:l1]]]  # (B, tl, d_u)
            s1 = torch.bmm(K1, q1_hat.unsqueeze(-1)).squeeze(-1)  # (B, tl)
            del K1
            K2 = U_hat_t[tok_slice[k2_idx[:, l0:l1]]]
            s2 = torch.bmm(K2, q2_hat.unsqueeze(-1)).squeeze(-1)
            del K2
            s2 = torch.where(valid2[:, l0:l1], s2, torch.zeros_like(s2))
            ll_sub = log_lag[l0:l1][None, :]
            sc1[:, l0:l1] = torch.where(valid1[:, l0:l1], tau1 * s1 - gam1 * ll_sub, neg_inf)
            sc2[:, l0:l1] = torch.where(valid1[:, l0:l1], tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * ll_sub, neg_inf)

        alpha1 = torch.softmax(sc1, dim=-1) * valid1.to(dtype=torch.float32)
        alpha2 = torch.softmax(sc2, dim=-1) * valid1.to(dtype=torch.float32)
        # Ensure exact 0.0 when has_any is False (t=0,1)
        ha_f = has_any[:, None].to(dtype=torch.float32)
        alpha1 = alpha1 * ha_f
        alpha2 = alpha2 * ha_f

        a0 = torch.zeros((B, d_u), device=dev, dtype=torch.float32)
        a1 = torch.zeros((B, d_u), device=dev, dtype=torch.float32)
        for l0 in range(0, W, lag_tile):
            l1 = min(W, l0 + lag_tile)
            V_blk = U_t[tok_slice[v_idx[:, l0:l1]]]  # (B, tl, d_u)
            a0.add_(torch.bmm(alpha1[:, l0:l1].unsqueeze(1), V_blk).squeeze(1))
            a1.add_(torch.bmm(alpha2[:, l0:l1].unsqueeze(1), V_blk).squeeze(1))
            del V_blk

        out[c0:c1, 0, :] = a0.to(dtype=torch.float16).cpu().numpy()
        out[c0:c1, 1, :] = a1.to(dtype=torch.float16).cpu().numpy()

    return out


def compute_corpus_attn_cache_f16(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    U_f64: np.ndarray,
    *,
    attn_window: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    """Compute `(N, 2, d_u) float16` 2-head causal induction attention cache over flat corpus."""
    tok = np.ascontiguousarray(tok_ids, dtype=np.int32)
    ds = np.ascontiguousarray(doc_starts, dtype=np.int64)
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    n_tok = len(tok)
    d_u = U.shape[1]
    if n_tok == 0:
        return np.empty((0, 2, d_u), dtype=np.float16)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return _compute_corpus_attn_cache_torch(
            tok, ds, U, attn_window=int(attn_window), device=str(device)
        )

    U_hat = _normalize_u_rows_f64(U)
    log_lag = _build_log_lag_lut(np.int32(attn_window))
    out = np.empty((n_tok, 2, d_u), dtype=np.float16)
    n_docs = max(0, len(ds) - 1)
    if n_docs > 0:
        # Process in <=32K-token doc chunks (~96 MB fp64 scratch) -> NumPy exact fp64->fp16 cast
        chunk_cap = 32_768
        d_lo = 0
        while d_lo < n_docs:
            t_lo = int(ds[d_lo])
            d_hi = d_lo + 1
            while d_hi < n_docs and (int(ds[d_hi + 1]) - t_lo) <= chunk_cap:
                d_hi += 1
            t_hi = int(ds[d_hi])
            n_ch = t_hi - t_lo
            if n_ch > 0:
                a_ch = np.empty((n_ch, 2, d_u), dtype=np.float64)
                n_d_ch = d_hi - d_lo
                _dispatch_nogil_chunks(
                    n_d_ch,
                    lambda d0, d1, _d0=d_lo, _t0=t_lo, _a=a_ch: _corpus_attn_cache_range_numba(
                        tok, ds, np.int32(_d0 + d0), np.int32(_d0 + d1),
                        np.int64(_t0), U, U_hat, np.int32(attn_window), log_lag, _a,
                    ),
                    min_per_worker=1,
                )
                out[t_lo:t_hi] = a_ch.astype(np.float16)
            d_lo = d_hi
    return out


# ---------------------------------------------------------------------------
# 5. Strictly CPU-fp64 Document & Streaming Eval Features (0.0 ULP Parity)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _attn_emit_step_f64(
    hist_ring: np.ndarray,
    doc_pos: np.int32,
    U_attn_f64: np.ndarray,
    U_hat_f64: np.ndarray,
    attn_window: np.int32,
    log_lag: np.ndarray,
    sc1: np.ndarray,
    sc2: np.ndarray,
    out_a_row: np.ndarray,      # (2, d_u) float64
    out_ind_toks: np.ndarray,   # (W,) int32
    out_ind_probs: np.ndarray,  # (W,) float64
) -> np.int32:
    """Single-step exact CPU fp64 2-head induction attention + deduplicated sparse `p_ind`."""
    W_ring = np.int32(len(hist_ring))
    d_u = U_attn_f64.shape[1]
    for j in range(d_u):
        out_a_row[0, j] = 0.0
        out_a_row[1, j] = 0.0

    if doc_pos <= 1:
        return np.int32(0)

    nc = doc_pos - np.int32(1)
    if nc > attn_window:
        nc = attn_window

    tau1, gam1 = 8.0, 0.35
    tau2, gam2 = 10.0, 0.25

    q1_row = U_hat_f64[hist_ring[W_ring - 1]]
    q2_row = U_hat_f64[hist_ring[W_ring - 2]]
    mx1 = -1e300
    mx2 = -1e300

    for d in range(1, nc + 1):
        s1 = _dot_f64(q1_row, U_hat_f64[hist_ring[W_ring - 1 - d]])
        if doc_pos - d >= 2:
            s2 = _dot_f64(q2_row, U_hat_f64[hist_ring[W_ring - 2 - d]])
        else:
            s2 = 0.0
        v1 = tau1 * s1 - gam1 * log_lag[d]
        v2 = tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag[d]
        sc1[d - 1] = v1
        sc2[d - 1] = v2
        if v1 > mx1:
            mx1 = v1
        if v2 > mx2:
            mx2 = v2

    sum1 = 0.0
    sum2 = 0.0
    for d in range(nc):
        e1 = math.exp(sc1[d] - mx1)
        e2 = math.exp(sc2[d] - mx2)
        sc1[d] = e1
        sc2[d] = e2
        sum1 += e1
        sum2 += e2
    inv1 = 1.0 / sum1
    inv2 = 1.0 / sum2

    n_uniq = np.int32(0)
    for d in range(1, nc + 1):
        w1 = sc1[d - 1] * inv1
        w2 = sc2[d - 1] * inv2
        val_tok = hist_ring[W_ring - d]
        val_row = U_attn_f64[val_tok]
        for j in range(d_u):
            vj = val_row[j]
            out_a_row[0, j] += w1 * vj
            out_a_row[1, j] += w2 * vj

        pw = 0.5 * (w1 + w2)
        found = np.int32(-1)
        for u in range(n_uniq):
            if out_ind_toks[u] == val_tok:
                found = np.int32(u)
                break
        if found >= 0:
            out_ind_probs[found] += pw
        else:
            out_ind_toks[n_uniq] = val_tok
            out_ind_probs[n_uniq] = pw
            n_uniq += np.int32(1)

    return n_uniq


@numba.njit(cache=True)
def _state_observe_token_f64(
    tok: np.int32,
    s_cur: np.ndarray,         # (6, d_u) float64
    s_lag: np.ndarray,         # (3, d_u) float64
    subj_toks: np.ndarray,     # (4,) int32
    subj_cnt: np.int32,
    is_sent_end: np.ndarray,
    is_non_punct_subj: np.ndarray,
    U_f64: np.ndarray,
) -> np.int32:
    """Advance per-slot `fp64` linear states `(s_cur, s_lag)` identically for doc & stream."""
    d_u = U_f64.shape[1]
    r0, r1, r2, r3, r4 = 0.70, 0.90, 0.97, 0.994, 0.92
    a0, a1, a2, a3, a4 = 1.0 - r0, 1.0 - r1, 1.0 - r2, 1.0 - r3, 1.0 - r4

    # Save lagged bilinear states (channels 1, 4, 5) BEFORE advancing s_cur!
    for j in range(d_u):
        s_lag[0, j] = s_cur[1, j]
        s_lag[1, j] = s_cur[4, j]
        s_lag[2, j] = s_cur[5, j]

    rst = is_sent_end[tok] != 0
    for j in range(d_u):
        uj = U_f64[tok, j]
        s_cur[0, j] = r0 * s_cur[0, j] + a0 * uj
        s_cur[1, j] = r1 * s_cur[1, j] + a1 * uj
        s_cur[2, j] = r2 * s_cur[2, j] + a2 * uj
        s_cur[3, j] = r3 * s_cur[3, j] + a3 * uj
        if rst:
            s_cur[4, j] = 0.0
        else:
            s_cur[4, j] = r4 * s_cur[4, j] + a4 * uj

    if rst:
        subj_cnt = np.int32(0)
        for k in range(4):
            subj_toks[k] = np.int32(-1)
        for j in range(d_u):
            s_cur[5, j] = 0.0
    else:
        if is_non_punct_subj[tok] != 0 and subj_cnt < 4:
            subj_toks[subj_cnt] = tok
            subj_cnt += np.int32(1)
            inv_c = 1.0 / float(subj_cnt)
            for j in range(d_u):
                acc = 0.0
                for k in range(subj_cnt):
                    acc += U_f64[subj_toks[k], j]
                s_cur[5, j] = acc * inv_c

    return subj_cnt


@numba.njit(cache=True)
def _extract_doc_eval_features_numba(
    doc_tokens: np.ndarray,
    U_f64: np.ndarray,
    U_attn_f64: np.ndarray,
    U_hat_f64: np.ndarray,
    attn_window: np.int32,
    rep_window: np.int32,
    log_lag: np.ndarray,
    bos_id: np.int32,
    is_sent_end: np.ndarray,
    is_non_punct_subj: np.ndarray,
    tok_surf_f64: np.ndarray,
    delta_quote: np.ndarray,
    delta_paren: np.ndarray,
    delta_bracket: np.ndarray,
    count_eq: np.ndarray,
    has_quote: np.ndarray,
    has_paren: np.ndarray,
    has_period: np.ndarray,
    has_comma: np.ndarray,
    has_nl: np.ndarray,
    is_heading_start: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(doc_tokens)
    d_u = U_f64.shape[1]
    W_ring = (attn_window if attn_window > rep_window else rep_window) + np.int32(4)

    z_f64 = np.empty((T, Z_DIM), dtype=np.float64)
    s_f64 = np.empty((T, N_STATE_CHANNELS, d_u), dtype=np.float64)
    s_lag_f64 = np.empty((T, 3, d_u), dtype=np.float64)
    a_f64 = np.empty((T, 2, d_u), dtype=np.float64)
    ind_toks = np.full((T, attn_window), -1, dtype=np.int32)
    ind_probs = np.zeros((T, attn_window), dtype=np.float64)
    ind_lens = np.zeros(T, dtype=np.int32)

    st_i = np.empty(_Z_STATE_LEN, dtype=np.int32)
    _z_init_state(st_i)
    hist_ring = np.full(W_ring, bos_id, dtype=np.int32)

    s_cur = np.zeros((N_STATE_CHANNELS, d_u), dtype=np.float64)
    s_lag = np.zeros((3, d_u), dtype=np.float64)
    subj_toks = np.full(4, -1, dtype=np.int32)
    subj_cnt = np.int32(0)

    sc1 = np.empty(attn_window, dtype=np.float64)
    sc2 = np.empty(attn_window, dtype=np.float64)

    for t in range(T):
        # 1. Emit strictly causal features at step t BEFORE observing doc_tokens[t]
        _z_emit_row_f64(
            st_i, hist_ring, rep_window, bos_id, tok_surf_f64, idf_tok, is_freq_10k, z_f64[t]
        )
        for m in range(N_STATE_CHANNELS):
            for j in range(d_u):
                s_f64[t, m, j] = s_cur[m, j]
        for m in range(3):
            for j in range(d_u):
                s_lag_f64[t, m, j] = s_lag[m, j]
        ind_lens[t] = _attn_emit_step_f64(
            hist_ring, st_i[0], U_attn_f64, U_hat_f64, attn_window, log_lag,
            sc1, sc2, a_f64[t], ind_toks[t], ind_probs[t],
        )

        # 2. Observe doc_tokens[t] STRICTLY AFTER emission
        wt = doc_tokens[t]
        subj_cnt = _state_observe_token_f64(
            wt, s_cur, s_lag, subj_toks, subj_cnt, is_sent_end, is_non_punct_subj, U_f64
        )
        _z_observe_token(
            wt, st_i, is_sent_end, delta_quote, delta_paren, delta_bracket,
            count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
        )
        for k in range(W_ring - 1):
            hist_ring[k] = hist_ring[k + 1]
        hist_ring[W_ring - 1] = wt

    return z_f64, s_f64, s_lag_f64, a_f64, ind_toks, ind_probs, ind_lens


def extract_doc_eval_features_f64(
    doc_tokens: np.ndarray,
    tables: VocabSyntaxTables,
    U_f64: np.ndarray,
    U_attn_f64: np.ndarray,
    *,
    attn_window: int = 128,
    rep_window: int = 128,
) -> dict[str, np.ndarray]:
    """Strictly CPU `fp64` causal document eval features (`0.0` ULP parity with `ACBLStreamState`)."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    Ua = np.ascontiguousarray(U_attn_f64, dtype=np.float64)
    Uh = _normalize_u_rows_f64(Ua)
    log_lag = _build_log_lag_lut(np.int32(attn_window))

    z_f64, s_f64, s_lag_f64, a_f64, ind_toks, ind_probs, ind_lens = _extract_doc_eval_features_numba(
        toks, U, Ua, Uh, np.int32(attn_window), np.int32(rep_window), log_lag,
        np.int32(tables.bos_id),
        tables.is_sent_end, tables.is_non_punct_subj, tables.tok_surf_f64,
        tables.delta_quote, tables.delta_paren, tables.delta_bracket,
        tables.count_eq, tables.has_quote, tables.has_paren,
        tables.has_period, tables.has_comma, tables.has_nl,
        tables.is_heading_start, tables.idf_tok, tables.is_freq_10k,
    )
    return {
        "z_f64": z_f64,
        "s_f64": s_f64,
        "s_lag_f64": s_lag_f64,
        "a_f64": a_f64,
        "ind_toks": ind_toks,
        "ind_probs": ind_probs,
        "ind_lens": ind_lens,
    }


@numba.njit(nogil=True, cache=True)
def _stream_step_features_range_f64(
    active_idx: np.ndarray,
    j_start: np.int32,
    j_end: np.int32,
    st_i_2d: np.ndarray,
    hist_ring_2d: np.ndarray,
    s_cur_3d: np.ndarray,
    s_lag_3d: np.ndarray,
    U_attn_f64: np.ndarray,
    U_hat_f64: np.ndarray,
    attn_window: np.int32,
    rep_window: np.int32,
    log_lag: np.ndarray,
    bos_id: np.int32,
    tok_surf_f64: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
    out_z_f64: np.ndarray,
    out_s_f64: np.ndarray,
    out_s_lag_f64: np.ndarray,
    out_a_f64: np.ndarray,
    out_ind_toks: np.ndarray,
    out_ind_probs: np.ndarray,
    out_ind_lens: np.ndarray,
) -> None:
    d_u = U_attn_f64.shape[1]
    sc1 = np.empty(attn_window, dtype=np.float64)
    sc2 = np.empty(attn_window, dtype=np.float64)

    for j in range(j_start, j_end):
        slot = active_idx[j]
        _z_emit_row_f64(
            st_i_2d[slot], hist_ring_2d[slot], rep_window, bos_id,
            tok_surf_f64, idf_tok, is_freq_10k, out_z_f64[j],
        )
        for m in range(N_STATE_CHANNELS):
            for k in range(d_u):
                out_s_f64[j, m, k] = s_cur_3d[slot, m, k]
        for m in range(3):
            for k in range(d_u):
                out_s_lag_f64[j, m, k] = s_lag_3d[slot, m, k]
        out_ind_lens[j] = _attn_emit_step_f64(
            hist_ring_2d[slot], st_i_2d[slot, 0], U_attn_f64, U_hat_f64,
            attn_window, log_lag, sc1, sc2, out_a_f64[j], out_ind_toks[j], out_ind_probs[j],
        )


@numba.njit(cache=True)
def _stream_observe_batch_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    st_i_2d: np.ndarray,
    hist_ring_2d: np.ndarray,
    s_cur_3d: np.ndarray,
    s_lag_3d: np.ndarray,
    subj_toks_2d: np.ndarray,
    subj_cnt_arr: np.ndarray,
    U_f64: np.ndarray,
    is_sent_end: np.ndarray,
    is_non_punct_subj: np.ndarray,
    delta_quote: np.ndarray,
    delta_paren: np.ndarray,
    delta_bracket: np.ndarray,
    count_eq: np.ndarray,
    has_quote: np.ndarray,
    has_paren: np.ndarray,
    has_period: np.ndarray,
    has_comma: np.ndarray,
    has_nl: np.ndarray,
    is_heading_start: np.ndarray,
) -> None:
    W_ring = hist_ring_2d.shape[1]
    for j in range(len(active_idx)):
        slot = active_idx[j]
        wt = tokens[j]
        subj_cnt_arr[slot] = _state_observe_token_f64(
            wt, s_cur_3d[slot], s_lag_3d[slot], subj_toks_2d[slot], subj_cnt_arr[slot],
            is_sent_end, is_non_punct_subj, U_f64,
        )
        _z_observe_token(
            wt, st_i_2d[slot], is_sent_end, delta_quote, delta_paren, delta_bracket,
            count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
        )
        for k in range(W_ring - 1):
            hist_ring_2d[slot, k] = hist_ring_2d[slot, k + 1]
        hist_ring_2d[slot, W_ring - 1] = wt


class ACBLStreamState:
    """Strictly CPU-fp64 streaming state for `ACBLPredictor` (exact 0.0 ULP batch == stream parity)."""

    def __init__(
        self,
        tables: VocabSyntaxTables,
        U_f64: np.ndarray,
        U_attn_f64: np.ndarray,
        *,
        attn_window: int = 128,
        rep_window: int = 128,
    ) -> None:
        self.tables = tables
        self.U_f64: np.ndarray = np.ascontiguousarray(U_f64, dtype=np.float64)
        self.U_attn_f64: np.ndarray = np.ascontiguousarray(U_attn_f64, dtype=np.float64)
        self.U_hat_f64: np.ndarray = _normalize_u_rows_f64(self.U_attn_f64)
        self.attn_window: int = int(attn_window)
        self.rep_window: int = int(rep_window)
        self.d_u: int = int(self.U_f64.shape[1])
        self._w_ring: int = max(self.attn_window, self.rep_window) + 4
        self._log_lag: np.ndarray = _build_log_lag_lut(np.int32(self.attn_window))

        self._batch_size: int = 0
        self._st_i: np.ndarray = np.empty((0, _Z_STATE_LEN), dtype=np.int32)
        self._hist_ring: np.ndarray = np.empty((0, self._w_ring), dtype=np.int32)
        self._s_cur: np.ndarray = np.empty((0, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        self._s_lag: np.ndarray = np.empty((0, 3, self.d_u), dtype=np.float64)
        self._subj_toks: np.ndarray = np.empty((0, 4), dtype=np.int32)
        self._subj_cnt: np.ndarray = np.empty(0, dtype=np.int32)

    def reset_batch(self, batch_size: int) -> None:
        B = int(batch_size)
        self._batch_size = B
        self._st_i = np.empty((B, _Z_STATE_LEN), dtype=np.int32)
        for b in range(B):
            _z_init_state(self._st_i[b])
        self._hist_ring = np.full((B, self._w_ring), self.tables.bos_id, dtype=np.int32)
        self._s_cur = np.zeros((B, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        self._s_lag = np.zeros((B, 3, self.d_u), dtype=np.float64)
        self._subj_toks = np.full((B, 4), -1, dtype=np.int32)
        self._subj_cnt = np.zeros(B, dtype=np.int32)

    def get_recent_tokens(self, active_idx: np.ndarray, n_lags: int) -> np.ndarray:
        """Return right-aligned `(B_act, n_lags) int32` of `[w_{t-n_lags}, ..., w_{t-1}]` (`bos_id` padded)."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        if len(idx) == 0:
            return np.empty((0, int(n_lags)), dtype=np.int32)
        return np.ascontiguousarray(self._hist_ring[idx, -int(n_lags) :], dtype=np.int32)

    def step_features_f64(self, active_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Pure idempotent step feature extraction matching `extract_doc_eval_features_f64` to 0.0 ULP."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        W = self.attn_window
        z_f64 = np.empty((B, Z_DIM), dtype=np.float64)
        s_f64 = np.empty((B, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        s_lag_f64 = np.empty((B, 3, self.d_u), dtype=np.float64)
        a_f64 = np.empty((B, 2, self.d_u), dtype=np.float64)
        ind_toks = np.full((B, W), -1, dtype=np.int32)
        ind_probs = np.zeros((B, W), dtype=np.float64)
        ind_lens = np.zeros(B, dtype=np.int32)

        if B > 0:
            tbl = self.tables
            _dispatch_nogil_chunks(
                B,
                lambda js, je: _stream_step_features_range_f64(
                    idx, np.int32(js), np.int32(je),
                    self._st_i, self._hist_ring, self._s_cur, self._s_lag,
                    self.U_attn_f64, self.U_hat_f64,
                    np.int32(W), np.int32(self.rep_window), self._log_lag,
                    np.int32(tbl.bos_id), tbl.tok_surf_f64, tbl.idf_tok, tbl.is_freq_10k,
                    z_f64, s_f64, s_lag_f64, a_f64, ind_toks, ind_probs, ind_lens,
                ),
                min_per_worker=16,
            )

        return {
            "z_f64": z_f64,
            "s_f64": s_f64,
            "s_lag_f64": s_lag_f64,
            "a_f64": a_f64,
            "ind_toks": ind_toks,
            "ind_probs": ind_probs,
            "ind_lens": ind_lens,
        }

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        tbl = self.tables
        _stream_observe_batch_numba(
            idx, toks,
            self._st_i, self._hist_ring, self._s_cur, self._s_lag,
            self._subj_toks, self._subj_cnt, self.U_f64,
            tbl.is_sent_end, tbl.is_non_punct_subj,
            tbl.delta_quote, tbl.delta_paren, tbl.delta_bracket,
            tbl.count_eq, tbl.has_quote, tbl.has_paren,
            tbl.has_period, tbl.has_comma, tbl.has_nl, tbl.is_heading_start,
        )
