"""Step 6 (`ACBL v2`) Causal CPU-fp64 56-Dim Syntax Features & W=512 Dual-Band Deterministic Induction.

Strictly zero `torch.autograd`, zero `.backward()`, zero `nn.Module`, zero `torch.optim`,
zero `index_add_` / `scatter_add_` / `index_put_`, zero `np.argpartition`:
- `Z_DIM_V2 = 56`: Step 5's 48 strictly causal CPU `fp64` syntax/delimiter/surface/repetition features
  plus 8 new agreement/tense/age/punctuation features (`subj_plural_hint`, `sent_has_past_verb`,
  `sent_has_pres_verb`, `quote_active_age`, `paren_active_age`, `heading_eq_parity`,
  `prev_clause_punct`, `prev_sent_punct`).
- `W = 512, d_k = 64, top_k = 32` Dual-Band Deterministic Induction:
  * Key vectors `U_key = U_attn[:, :d_k]` row-L2-normalized (`d_k = min(64, d_u)`).
  * Computes `sim_1(t, d)` for ALL `d = 1..w2` so Head 2 reuses `sim_1(t-1, d)` (`sim_2 = 0.0`
    whenever `t - d < 2` — zero negative wrap!).
  * Head 1 (`w1 = 128, tau = 8.0, gamma = 0.35`) and Head 2 (`w2 = 512, tau = 10.0, gamma = 0.12`)
    each maintain an exact deterministic sorted `top_k = 32` buffer iterating `d = 1..W` with strict `>`
    (smaller lag `d` wins exact ties!), `k_eff = min(top_k, n_valid)`, exact `t = 0, 1` zero-lag handling.
- Fast GPU-tiled / CPU-Numba `compute_corpus_attn_v2_cache_f16` (`(N, 2, d_u) fp16`) and
  `compute_doc_batch_attn_v2_f32` (`(B_tok, 2, d_u) fp32`, Stage 6B 539 MB streaming fallback).
- Strictly CPU `fp64` `extract_doc_eval_features_v2_f64` & `ACBLv2StreamState` guaranteeing
  exact `0.0` ULP batch == stream parity across all 9 output arrays.
- Re-exports exact doc-batch linear state forward/adjoint/CSR scatter kernels from `acbl_features.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numba
import numpy as np
import torch

from .acbl_features import (
    BILIN_STATE_IDX,
    EMA_RHOS,
    N_STATE_CHANNELS,
    _build_log_lag_lut,
    _dot_f64,
    _state_observe_token_f64,
    accumulate_state_adjoints_f64,
    build_vocab_syntax_tables,
    compute_doc_batch_states_f32,
    compute_doc_batch_states_f64,
    scatter_batch_grad_csr_f64,
)
from .cache_kn6 import _dispatch_nogil_chunks

# ---------------------------------------------------------------------------
# Step 6 Contract Constants
# ---------------------------------------------------------------------------
Z_DIM_V2: int = 56
ATTN_W1: int = 128
ATTN_W2: int = 512
ATTN_DK: int = 64
ATTN_TOPK: int = 32
ATTN_V2_HEAD_PARAMS: tuple[tuple[float, float], tuple[float, float]] = ((8.0, 0.35), (10.0, 0.12))

_PLURAL_LEXICON: frozenset[bytes] = frozenset({
    b"they", b"we", b"these", b"those", b"both", b"several", b"many", b"few",
    b"all", b"some", b"two", b"three", b"four", b"five", b"six", b"seven",
    b"eight", b"nine", b"ten", b"people", b"children", b"men", b"women",
    b"members", b"forces", b"troops", b"players", b"songs", b"episodes",
    b"films", b"games", b"books", b"years", b"months", b"days",
})
_SINGULAR_S_EXCEPTIONS: frozenset[bytes] = frozenset({
    b"this", b"his", b"its", b"was", b"has", b"does", b"goes", b"yes",
    b"news", b"series", b"species", b"charles", b"james", b"thomas",
    b"louis", b"paris", b"texas", b"wales", b"always", b"perhaps",
})
_PAST_VERB_LEXICON: frozenset[bytes] = frozenset({
    b"was", b"were", b"had", b"did", b"became", b"began", b"built", b"came",
    b"died", b"fell", b"felt", b"found", b"gave", b"got", b"grew", b"held",
    b"kept", b"knew", b"led", b"left", b"lost", b"made", b"met", b"paid",
    b"ran", b"said", b"saw", b"sent", b"set", b"shot", b"showed", b"spent",
    b"stood", b"took", b"told", b"thought", b"went", b"won", b"wrote",
    b"could", b"would", b"should", b"might",
})
_ED_NON_VERB_EXCEPTIONS: frozenset[bytes] = frozenset({
    b"red", b"bed", b"fed", b"wed", b"need", b"seed", b"feed", b"speed",
    b"hundred", b"sacred", b"naked", b"wicked",
})
_PRES_VERB_LEXICON: frozenset[bytes] = frozenset({
    b"is", b"are", b"am", b"has", b"have", b"do", b"does", b"can", b"will",
    b"may", b"must", b"shall", b"becomes", b"begins", b"comes", b"contains",
    b"includes", b"makes", b"remains", b"says", b"takes", b"uses", b"works",
    b"lives", b"holds", b"runs", b"shows", b"plays", b"gives",
})
_STRIP_PUNCT = b" .,;:!?\"'()[]{}=<>\n\r\t-"


# ---------------------------------------------------------------------------
# 1. VocabSyntaxTablesV2 & FlatCorpusV2
# ---------------------------------------------------------------------------
@dataclass
class VocabSyntaxTablesV2:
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
    # Step 6 v2 lexical/syntax lookup tables (V+1,) uint8
    is_plural_hint: np.ndarray     # (V+1,) uint8
    is_coord_and: np.ndarray       # (V+1,) uint8
    is_past_verb: np.ndarray       # (V+1,) uint8
    is_pres_verb: np.ndarray       # (V+1,) uint8
    is_clause_punct: np.ndarray    # (V+1,) uint8


@dataclass
class FlatCorpusV2:
    tok_ids: np.ndarray     # (N,) int32
    doc_starts: np.ndarray  # (D+1,) int64
    sent_reset: np.ndarray  # (N,) uint8
    subj_pos: np.ndarray    # (N, 4) int32 (corpus-global offsets, -1 unused)
    subj_cnt: np.ndarray    # (N,) int8 (0..4)
    z_f16: np.ndarray       # (N, 56) float16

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


def build_vocab_syntax_tables_v2(
    vocab_bytes: Sequence[bytes], fit_docs: Sequence[np.ndarray]
) -> VocabSyntaxTablesV2:
    """Build Step 6 `VocabSyntaxTablesV2` extending Step 5's tables with 5 lexical/punct masks."""
    base = build_vocab_syntax_tables(vocab_bytes, fit_docs)
    V = base.vocab_size
    vp1 = V + 1

    is_plural_hint = np.zeros(vp1, dtype=np.uint8)
    is_coord_and = np.zeros(vp1, dtype=np.uint8)
    is_past_verb = np.zeros(vp1, dtype=np.uint8)
    is_pres_verb = np.zeros(vp1, dtype=np.uint8)
    is_clause_punct = np.zeros(vp1, dtype=np.uint8)

    for v in range(V):
        b = bytes(vocab_bytes[v])
        if (44 in b) or (59 in b) or (58 in b):  # ',', ';', ':'
            is_clause_punct[v] = np.uint8(1)
        for raw_chunk in b.split():
            w = raw_chunk.strip(_STRIP_PUNCT).lower()
            if not w:
                continue
            if w == b"and":
                is_coord_and[v] = np.uint8(1)
            if w in _PLURAL_LEXICON:
                is_plural_hint[v] = np.uint8(1)
            elif (
                len(w) >= 4
                and w.endswith(b"s")
                and w.isalpha()
                and not (
                    w.endswith(b"ss")
                    or w.endswith(b"us")
                    or w.endswith(b"is")
                    or w.endswith(b"ous")
                    or w.endswith(b"ics")
                    or w.endswith(b"ness")
                    or w.endswith(b"less")
                )
                and w not in _SINGULAR_S_EXCEPTIONS
            ):
                is_plural_hint[v] = np.uint8(1)

            if w in _PAST_VERB_LEXICON or (
                len(w) >= 4 and w.endswith(b"ed") and w.isalpha() and w not in _ED_NON_VERB_EXCEPTIONS
            ):
                is_past_verb[v] = np.uint8(1)
            if w in _PRES_VERB_LEXICON:
                is_pres_verb[v] = np.uint8(1)

    return VocabSyntaxTablesV2(
        vocab_size=base.vocab_size,
        bos_id=base.bos_id,
        is_sent_end=base.is_sent_end,
        is_non_punct_subj=base.is_non_punct_subj,
        tok_surf_f64=base.tok_surf_f64,
        delta_quote=base.delta_quote,
        delta_paren=base.delta_paren,
        delta_bracket=base.delta_bracket,
        count_eq=base.count_eq,
        has_quote=base.has_quote,
        has_paren=base.has_paren,
        has_period=base.has_period,
        has_comma=base.has_comma,
        has_nl=base.has_nl,
        is_heading_start=base.is_heading_start,
        idf_tok=base.idf_tok,
        is_freq_10k=base.is_freq_10k,
        tok_counts=base.tok_counts,
        is_plural_hint=is_plural_hint,
        is_coord_and=is_coord_and,
        is_past_verb=is_past_verb,
        is_pres_verb=is_pres_verb,
        is_clause_punct=is_clause_punct,
    )


# ---------------------------------------------------------------------------
# 2. Strictly Causal 56-Dim Syntax/Delimiter/Agreement Feature Kernels (O(1) Circular Ring)
# ---------------------------------------------------------------------------
# Per-slot integer tracker layout (`st_i` length 19):
# 0..12: identical to Step 5 (_Z_STATE_LEN = 13)
# 13: subj_cnt_z (0..4)
# 14: subj_plural_flag (0/1)
# 15: sent_past_flag (0/1)
# 16: sent_pres_flag (0/1)
# 17: quote_active_age (0..1000)
# 18: paren_active_age (0..1000)
_Z2_STATE_LEN: int = 19


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@numba.njit(cache=True)
def _z2_init_state(st_i: np.ndarray) -> None:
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
    st_i[13] = np.int32(0)
    st_i[14] = np.int32(0)
    st_i[15] = np.int32(0)
    st_i[16] = np.int32(0)
    st_i[17] = np.int32(0)
    st_i[18] = np.int32(0)


@numba.njit(cache=True)
def _z2_emit_row_f64(
    st_i: np.ndarray,
    hist_ring: np.ndarray,
    ring_pos: np.int32,
    ring_mask: np.int32,
    rep_window: np.int32,
    bos_id: np.int32,
    tok_surf_f64: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
    is_clause_punct: np.ndarray,
    is_sent_end: np.ndarray,
    out_row: np.ndarray,
) -> None:
    """Emit strictly causal 56-dim `z_t` in CPU `fp64` from tracker + O(1) circular `hist_ring`."""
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

    # [0..15]: delimiter, heading, recency, and position geometry (identical to Step 5)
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

    w1 = hist_ring[(ring_pos - np.int32(1)) & ring_mask] if doc_pos >= 1 else bos_id
    w2 = hist_ring[(ring_pos - np.int32(2)) & ring_mask] if doc_pos >= 2 else bos_id
    w3 = hist_ring[(ring_pos - np.int32(3)) & ring_mask] if doc_pos >= 3 else bos_id
    w4 = hist_ring[(ring_pos - np.int32(4)) & ring_mask] if doc_pos >= 4 else bos_id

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
            if hist_ring[(ring_pos - np.int32(1) - np.int32(d)) & ring_mask] == w1:
                rec_w1 = np.int32(d)
                break
        if doc_pos >= 3:
            max_db = doc_pos - np.int32(2)
            if max_db > rep_window:
                max_db = rep_window
            for d in range(1, max_db + 1):
                if (
                    hist_ring[(ring_pos - np.int32(1) - np.int32(d)) & ring_mask] == w1
                    and hist_ring[(ring_pos - np.int32(2) - np.int32(d)) & ring_mask] == w2
                ):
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

    # [48..55]: Step 6 v2 strictly causal agreement/tense/age/punct features
    out_row[48] = 1.0 if st_i[14] != 0 else 0.0
    out_row[49] = 1.0 if st_i[15] != 0 else 0.0
    out_row[50] = 1.0 if st_i[16] != 0 else 0.0
    out_row[51] = math.log1p(float(st_i[17])) / 5.0 if q_par != 0 else 0.0
    out_row[52] = math.log1p(float(st_i[18])) / 5.0 if p_dep > 0 else 0.0
    out_row[53] = float(hd_eq & np.int32(1)) if in_hd != 0 else 0.0
    out_row[54] = 1.0 if (doc_pos >= 1 and is_clause_punct[w1] != 0) else 0.0
    out_row[55] = 1.0 if (doc_pos >= 1 and is_sent_end[w1] != 0) else 0.0


@numba.njit(cache=True)
def _z2_observe_token(
    tok: np.int32,
    st_i: np.ndarray,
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
    is_plural_hint: np.ndarray,
    is_coord_and: np.ndarray,
    is_past_verb: np.ndarray,
    is_pres_verb: np.ndarray,
) -> None:
    """Advance per-slot v2 syntax/delimiter/agreement tracker after observing `tok`."""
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
        st_i[17] = np.int32(0)
        st_i[18] = np.int32(0)
    else:
        old_q = st_i[3]
        new_q = old_q ^ np.int32(delta_quote[tok])
        st_i[3] = new_q
        if new_q == 0:
            st_i[17] = np.int32(0)
        elif old_q == 0:
            st_i[17] = np.int32(1)
        elif st_i[17] < 1000:
            st_i[17] = st_i[17] + np.int32(1)

        old_p = st_i[4]
        pd = old_p + np.int32(delta_paren[tok])
        new_p = pd if pd > 0 else np.int32(0)
        st_i[4] = new_p
        if new_p == 0:
            st_i[18] = np.int32(0)
        elif old_p == 0:
            st_i[18] = np.int32(1)
        elif st_i[18] < 1000:
            st_i[18] = st_i[18] + np.int32(1)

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
        st_i[13] = np.int32(0)
        st_i[14] = np.int32(0)
        st_i[15] = np.int32(0)
        st_i[16] = np.int32(0)
    else:
        st_i[1] = sent_pos + np.int32(1)
        if is_non_punct_subj[tok] != 0 and st_i[13] < 4:
            if is_plural_hint[tok] != 0 or (st_i[13] >= 1 and is_coord_and[tok] != 0):
                st_i[14] = np.int32(1)
            st_i[13] = st_i[13] + np.int32(1)
        if is_past_verb[tok] != 0:
            st_i[15] = np.int32(1)
        if is_pres_verb[tok] != 0:
            st_i[16] = np.int32(1)
    st_i[0] = doc_pos + np.int32(1)


@numba.njit(nogil=True, cache=True)
def _build_flat_corpus_v2_range_numba(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    base_tok: np.int64,
    rep_window: np.int32,
    ring_size: np.int32,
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
    is_plural_hint: np.ndarray,
    is_coord_and: np.ndarray,
    is_past_verb: np.ndarray,
    is_pres_verb: np.ndarray,
    is_clause_punct: np.ndarray,
    out_sent_reset: np.ndarray,
    out_subj_pos: np.ndarray,
    out_subj_cnt: np.ndarray,
    out_z_f64: np.ndarray,
) -> None:
    ring_mask = ring_size - np.int32(1)
    st_i = np.empty(_Z2_STATE_LEN, dtype=np.int32)
    hist_ring = np.empty(ring_size, dtype=np.int32)
    cur_subj = np.empty(4, dtype=np.int32)

    for di in range(d_start, d_end):
        t0 = doc_starts[di]
        t1 = doc_starts[di + 1]
        _z2_init_state(st_i)
        for k in range(ring_size):
            hist_ring[k] = bos_id
        ring_pos = np.int32(0)
        cur_cnt = np.int8(0)
        for j in range(4):
            cur_subj[j] = np.int32(-1)
        next_rst = np.uint8(1)

        for t in range(t0, t1):
            out_sent_reset[t] = next_rst
            out_subj_cnt[t] = cur_cnt
            for j in range(4):
                out_subj_pos[t, j] = cur_subj[j]

            _z2_emit_row_f64(
                st_i, hist_ring, ring_pos, ring_mask, rep_window, bos_id,
                tok_surf_f64, idf_tok, is_freq_10k, is_clause_punct, is_sent_end,
                out_z_f64[t - base_tok],
            )

            wt = tok_ids[t]
            _z2_observe_token(
                wt, st_i, is_sent_end, is_non_punct_subj, delta_quote, delta_paren, delta_bracket,
                count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
                is_plural_hint, is_coord_and, is_past_verb, is_pres_verb,
            )
            hist_ring[ring_pos] = wt
            ring_pos = (ring_pos + np.int32(1)) & ring_mask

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


def build_flat_corpus_v2(
    docs: Sequence[np.ndarray],
    tables: VocabSyntaxTablesV2,
    *,
    rep_window: int = 128,
) -> FlatCorpusV2:
    """Pack documents into `FlatCorpusV2` with CPU-fp64-computed `z_f16 (N, 56)`."""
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
    z_f16 = np.empty((n_tok, Z_DIM_V2), dtype=np.float16)

    ring_size = _next_pow2(max(int(rep_window), 16) + 4)

    if n_tok > 0:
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
                z_ch = np.empty((n_ch, Z_DIM_V2), dtype=np.float64)
                n_d_ch = d_hi - d_lo
                _dispatch_nogil_chunks(
                    n_d_ch,
                    lambda ds, de, _d0=d_lo, _t0=t_lo, _z=z_ch: _build_flat_corpus_v2_range_numba(
                        tok_ids, doc_starts, np.int32(_d0 + ds), np.int32(_d0 + de),
                        np.int64(_t0), np.int32(rep_window), np.int32(ring_size),
                        np.int32(tables.bos_id),
                        tables.is_sent_end, tables.is_non_punct_subj, tables.tok_surf_f64,
                        tables.delta_quote, tables.delta_paren, tables.delta_bracket,
                        tables.count_eq, tables.has_quote, tables.has_paren,
                        tables.has_period, tables.has_comma, tables.has_nl,
                        tables.is_heading_start, tables.idf_tok, tables.is_freq_10k,
                        tables.is_plural_hint, tables.is_coord_and,
                        tables.is_past_verb, tables.is_pres_verb, tables.is_clause_punct,
                        sent_reset, subj_pos, subj_cnt, _z,
                    ),
                    min_per_worker=1,
                )
                z_f16[t_lo:t_hi] = z_ch.astype(np.float16)
            d_lo = d_hi

    return FlatCorpusV2(
        tok_ids=tok_ids,
        doc_starts=doc_starts,
        sent_reset=sent_reset,
        subj_pos=subj_pos,
        subj_cnt=subj_cnt,
        z_f16=z_f16,
    )


# ---------------------------------------------------------------------------
# 3. W=512, d_k=64, top_k=32 Dual-Band Deterministic Induction Attention
# ---------------------------------------------------------------------------
def _normalize_u_keys_f64(U_f64: np.ndarray, d_k: int) -> np.ndarray:
    """Slice compact key vectors `U[:, :min(d_k, d_u)]` and row-L2-normalize in `fp64`."""
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    dk_eff = min(int(d_k), int(U.shape[1]))
    if dk_eff <= 0:
        raise ValueError(f"Effective key dim must be >= 1, got d_k={d_k}, d_u={U.shape[1]}")
    K = np.ascontiguousarray(U[:, :dk_eff], dtype=np.float64)
    norms = np.sqrt(np.sum(K * K, axis=1, keepdims=True))
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(K / norms, dtype=np.float64)


@numba.njit(cache=True)
def _topk_insert_strict_gt(
    val: float,
    lag: np.int32,
    top_sc: np.ndarray,
    top_lag: np.ndarray,
    k_len: np.int32,
    k_cap: np.int32,
) -> np.int32:
    """Insert `(val, lag)` into descending top-k buffer using STRICT `>` (smaller lag wins exact ties)."""
    if k_len < k_cap:
        pos = k_len
        while pos > 0 and val > top_sc[pos - 1]:
            top_sc[pos] = top_sc[pos - 1]
            top_lag[pos] = top_lag[pos - 1]
            pos -= np.int32(1)
        top_sc[pos] = val
        top_lag[pos] = lag
        return k_len + np.int32(1)
    if val > top_sc[k_cap - 1]:
        pos = k_cap - np.int32(1)
        while pos > 0 and val > top_sc[pos - 1]:
            top_sc[pos] = top_sc[pos - 1]
            top_lag[pos] = top_lag[pos - 1]
            pos -= np.int32(1)
        top_sc[pos] = val
        top_lag[pos] = lag
    return k_len


@numba.njit(nogil=True, cache=True)
def _corpus_attn_v2_range_numba(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    d_start: np.int32,
    d_end: np.int32,
    base_tok: np.int64,
    U_f64: np.ndarray,
    U_key_hat_f64: np.ndarray,
    w1: np.int32,
    w2: np.int32,
    top_k: np.int32,
    log_lag: np.ndarray,
    out_a_f64: np.ndarray,
) -> None:
    """CPU Numba dual-band W=512, d_k=64, top_k=32 induction cache (reuses `sim_1(t-1, d)`)."""
    d_u = U_f64.shape[1]
    tau1, gam1 = 8.0, 0.35
    tau2, gam2 = 10.0, 0.12

    prev_sim1 = np.empty(w2, dtype=np.float64)
    cur_sim1 = np.empty(w2, dtype=np.float64)
    top1_sc = np.empty(top_k, dtype=np.float64)
    top1_lag = np.empty(top_k, dtype=np.int32)
    top2_sc = np.empty(top_k, dtype=np.float64)
    top2_lag = np.empty(top_k, dtype=np.int32)
    a0_buf = np.empty(d_u, dtype=np.float64)
    a1_buf = np.empty(d_u, dtype=np.float64)

    for di in range(d_start, d_end):
        t0 = int(doc_starts[di])
        t1 = int(doc_starts[di + 1])
        prev_nc2 = np.int32(0)

        for t in range(t0, t1):
            rel = t - t0
            out_i = t - base_tok
            if rel <= 1:
                for j in range(d_u):
                    out_a_f64[out_i, 0, j] = 0.0
                    out_a_f64[out_i, 1, j] = 0.0
                prev_nc2 = np.int32(0)
                continue

            nc2 = rel - 1
            if nc2 > w2:
                nc2 = int(w2)
            nc1 = nc2 if nc2 < w1 else int(w1)
            k1_eff = top_k if top_k < nc1 else np.int32(nc1)
            k2_eff = top_k if top_k < nc2 else np.int32(nc2)

            q1_row = U_key_hat_f64[tok_ids[t - 1]]
            k1_len = np.int32(0)
            k2_len = np.int32(0)

            for d in range(1, nc2 + 1):
                s1 = _dot_f64(q1_row, U_key_hat_f64[tok_ids[t - d - 1]])
                cur_sim1[d - 1] = s1
                s2 = prev_sim1[d - 1] if (d <= prev_nc2 and (rel - d) >= 2) else 0.0

                if d <= nc1:
                    v1 = tau1 * s1 - gam1 * log_lag[d]
                    k1_len = _topk_insert_strict_gt(v1, np.int32(d), top1_sc, top1_lag, k1_len, k1_eff)
                v2 = tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag[d]
                k2_len = _topk_insert_strict_gt(v2, np.int32(d), top2_sc, top2_lag, k2_len, k2_eff)

            mx1 = top1_sc[0]
            sum1 = 0.0
            for i in range(k1_len):
                e1 = math.exp(top1_sc[i] - mx1)
                top1_sc[i] = e1
                sum1 += e1
            inv1 = 1.0 / sum1

            mx2 = top2_sc[0]
            sum2 = 0.0
            for i in range(k2_len):
                e2 = math.exp(top2_sc[i] - mx2)
                top2_sc[i] = e2
                sum2 += e2
            inv2 = 1.0 / sum2

            for j in range(d_u):
                a0_buf[j] = 0.0
                a1_buf[j] = 0.0

            for i in range(k1_len):
                wt1 = top1_sc[i] * inv1
                val_row = U_f64[tok_ids[t - top1_lag[i]]]
                for j in range(d_u):
                    a0_buf[j] += wt1 * val_row[j]

            for i in range(k2_len):
                wt2 = top2_sc[i] * inv2
                val_row = U_f64[tok_ids[t - top2_lag[i]]]
                for j in range(d_u):
                    a1_buf[j] += wt2 * val_row[j]

            for j in range(d_u):
                out_a_f64[out_i, 0, j] = a0_buf[j]
                out_a_f64[out_i, 1, j] = a1_buf[j]

            for d in range(nc2):
                prev_sim1[d] = cur_sim1[d]
            prev_nc2 = np.int32(nc2)


@torch.no_grad()
def _compute_attn_v2_torch(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    U_f64: np.ndarray,
    *,
    w1: int = ATTN_W1,
    w2: int = ATTN_W2,
    d_k: int = ATTN_DK,
    top_k: int = ATTN_TOPK,
    device: str = "cuda",
    chunk_tokens: int = 2048,
    out_dtype: np.dtype = np.float16,
) -> np.ndarray:
    """Tiled PyTorch dual-band W=512, d_k=64, top_k=32 induction cache (reuses `sim_1(t-1, d)`)."""
    n_tok = len(tok_ids)
    d_u = int(U_f64.shape[1])
    out = np.zeros((n_tok, 2, d_u), dtype=out_dtype)
    if n_tok == 0:
        return out

    W1 = int(w1)
    W2 = int(w2)
    K_top = int(top_k)
    dev = torch.device(device)
    U_t = torch.from_numpy(np.ascontiguousarray(U_f64, dtype=np.float32)).to(device=dev)
    U_key_t = torch.from_numpy(
        np.ascontiguousarray(_normalize_u_keys_f64(U_f64, d_k), dtype=np.float32)
    ).to(device=dev)

    n_docs = max(0, len(doc_starts) - 1)
    doc_pos_np = np.empty(n_tok, dtype=np.int32)
    for di in range(n_docs):
        s, e = int(doc_starts[di]), int(doc_starts[di + 1])
        if e > s:
            doc_pos_np[s:e] = np.arange(e - s, dtype=np.int32)

    d_vec2 = torch.arange(1, W2 + 1, device=dev, dtype=torch.long)
    log_lag2 = torch.log(d_vec2.to(dtype=torch.float32))
    tau1, gam1 = ATTN_V2_HEAD_PARAMS[0]
    tau2, gam2 = ATTN_V2_HEAD_PARAMS[1]
    neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
    k1_cap = min(K_top, W1)
    k2_cap = min(K_top, W2)
    lag_tile = 64
    torch_out_dtype = torch.float16 if np.dtype(out_dtype) == np.float16 else torch.float32

    for c0 in range(0, n_tok, chunk_tokens):
        c1 = min(n_tok, c0 + chunk_tokens)
        B = c1 - c0
        # Compute sim_1 over [ext_start .. c1) where ext_start = max(0, c0 - 1) to reuse sim_1(t-1, d)
        ext_start = c0 - 1 if c0 > 0 else 0
        B_ext = c1 - ext_start
        pad_left = min(ext_start, W2 + 1)
        lo_pad = ext_start - pad_left

        tok_slice = torch.from_numpy(
            np.ascontiguousarray(tok_ids[lo_pad:c1], dtype=np.int64)
        ).to(device=dev)
        pos_b = torch.from_numpy(
            np.ascontiguousarray(doc_pos_np[c0:c1], dtype=np.int64)
        ).to(device=dev)
        local_ext = torch.arange(pad_left, pad_left + B_ext, device=dev, dtype=torch.long)
        local_t = local_ext[1:] if c0 > 0 else local_ext

        idx_q1_ext = torch.clamp(local_ext - 1, min=0)
        q1_ext = U_key_t[tok_slice[idx_q1_ext]]  # (B_ext, d_k)

        s1_ext = torch.empty((B_ext, W2), device=dev, dtype=torch.float32)
        for l0 in range(0, W2, lag_tile):
            l1 = min(W2, l0 + lag_tile)
            k_idx = torch.clamp(local_ext[:, None] - d_vec2[None, l0:l1] - 1, min=0)
            K_blk = U_key_t[tok_slice[k_idx]]  # (B_ext, tl, d_k)
            s1_ext[:, l0:l1] = torch.bmm(K_blk, q1_ext.unsqueeze(-1)).squeeze(-1)
            del K_blk

        if c0 > 0:
            s1 = s1_ext[1:]
            s2_raw = s1_ext[:-1]
        else:
            s1 = s1_ext
            s2_raw = torch.cat(
                [torch.zeros((1, W2), device=dev, dtype=torch.float32), s1_ext[:-1]], dim=0
            )

        valid1 = pos_b[:, None] > d_vec2[None, :W1]          # (B, W1)
        valid2_lag = pos_b[:, None] > d_vec2[None, :]        # (B, W2)
        valid2_bi = pos_b[:, None] >= (d_vec2[None, :] + 2)  # (B, W2)
        has_any = pos_b >= 2                                 # (B,)
        ha_f = has_any[:, None].to(dtype=torch.float32)

        s2 = torch.where(valid2_bi, s2_raw, torch.zeros_like(s2_raw))
        sc1 = torch.where(valid1, tau1 * s1[:, :W1] - gam1 * log_lag2[None, :W1], neg_inf)
        sc2 = torch.where(valid2_lag, tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag2[None, :], neg_inf)

        # Top-k selection + exact masked top-k softmax + sparse value gather
        top1_v, top1_idx = torch.topk(sc1, k=k1_cap, dim=-1, largest=True, sorted=True)
        top1_m = torch.gather(valid1, 1, top1_idx).to(dtype=torch.float32)
        alpha1 = torch.softmax(top1_v, dim=-1) * top1_m
        alpha1 = (alpha1 / alpha1.sum(dim=-1, keepdim=True).clamp_min(1e-30)) * ha_f
        v1_pos = torch.clamp(local_t[:, None] - (top1_idx + 1), min=0)
        V1 = U_t[tok_slice[v1_pos]]  # (B, k1_cap, d_u)
        a0 = torch.bmm(alpha1.unsqueeze(1), V1).squeeze(1)
        del V1

        top2_v, top2_idx = torch.topk(sc2, k=k2_cap, dim=-1, largest=True, sorted=True)
        top2_m = torch.gather(valid2_lag, 1, top2_idx).to(dtype=torch.float32)
        alpha2 = torch.softmax(top2_v, dim=-1) * top2_m
        alpha2 = (alpha2 / alpha2.sum(dim=-1, keepdim=True).clamp_min(1e-30)) * ha_f
        v2_pos = torch.clamp(local_t[:, None] - (top2_idx + 1), min=0)
        V2 = U_t[tok_slice[v2_pos]]  # (B, k2_cap, d_u)
        a1 = torch.bmm(alpha2.unsqueeze(1), V2).squeeze(1)
        del V2

        out[c0:c1, 0, :] = a0.to(dtype=torch_out_dtype).cpu().numpy()
        out[c0:c1, 1, :] = a1.to(dtype=torch_out_dtype).cpu().numpy()

    return out


def _compute_attn_v2_dispatch(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    U_f64: np.ndarray,
    *,
    w1: int,
    w2: int,
    d_k: int,
    top_k: int,
    device: str,
    out_dtype: np.dtype,
) -> np.ndarray:
    W1 = int(w1)
    W2 = int(w2)
    K_top = int(top_k)
    if W1 <= 0 or W2 <= 0 or W1 > W2:
        raise ValueError(f"Require 1 <= w1 <= w2, got w1={W1}, w2={W2}")
    if K_top <= 0:
        raise ValueError(f"top_k must be >= 1, got {K_top}")

    tok = np.ascontiguousarray(tok_ids, dtype=np.int32)
    ds = np.ascontiguousarray(doc_starts, dtype=np.int64)
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    n_tok = len(tok)
    d_u = U.shape[1]
    if n_tok == 0:
        return np.empty((0, 2, d_u), dtype=out_dtype)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return _compute_attn_v2_torch(
            tok, ds, U, w1=W1, w2=W2, d_k=int(d_k), top_k=K_top,
            device=str(device), out_dtype=out_dtype,
        )

    U_key_hat = _normalize_u_keys_f64(U, int(d_k))
    log_lag = _build_log_lag_lut(np.int32(W2))
    out = np.empty((n_tok, 2, d_u), dtype=out_dtype)
    n_docs = max(0, len(ds) - 1)
    if n_docs > 0:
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
                    lambda d0, d1, _d0=d_lo, _t0=t_lo, _a=a_ch: _corpus_attn_v2_range_numba(
                        tok, ds, np.int32(_d0 + d0), np.int32(_d0 + d1),
                        np.int64(_t0), U, U_key_hat,
                        np.int32(W1), np.int32(W2), np.int32(K_top), log_lag, _a,
                    ),
                    min_per_worker=1,
                )
                out[t_lo:t_hi] = a_ch.astype(out_dtype)
            d_lo = d_hi
    return out


def compute_corpus_attn_v2_cache_f16(
    tok_ids: np.ndarray,
    doc_starts: np.ndarray,
    U_f64: np.ndarray,
    *,
    w1: int = ATTN_W1,
    w2: int = ATTN_W2,
    d_k: int = ATTN_DK,
    top_k: int = ATTN_TOPK,
    device: str = "cpu",
) -> np.ndarray:
    """Compute `(N, 2, d_u) float16` dual-band W=512 induction cache over flat corpus."""
    return _compute_attn_v2_dispatch(
        tok_ids, doc_starts, U_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k,
        device=device, out_dtype=np.float16,
    )


def compute_doc_batch_attn_v2_f32(
    tok_ids_b: np.ndarray,
    doc_starts_b: np.ndarray,
    U_f64: np.ndarray,
    *,
    w1: int = ATTN_W1,
    w2: int = ATTN_W2,
    d_k: int = ATTN_DK,
    top_k: int = ATTN_TOPK,
    device: str = "cpu",
) -> np.ndarray:
    """Compute `(B_tok, 2, d_u) float32` dual-band W=512 induction for a doc-batch (539 MB streaming)."""
    return _compute_attn_v2_dispatch(
        tok_ids_b, doc_starts_b, U_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k,
        device=device, out_dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# 4. Strictly CPU-fp64 Document & Streaming Eval Features (0.0 ULP Parity)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _attn_v2_emit_step_f64(
    hist_ring: np.ndarray,
    ring_pos: np.int32,
    ring_mask: np.int32,
    doc_pos: np.int32,
    U_attn_f64: np.ndarray,
    U_key_hat_f64: np.ndarray,
    w1: np.int32,
    w2: np.int32,
    top_k: np.int32,
    log_lag: np.ndarray,
    top1_sc: np.ndarray,
    top1_lag: np.ndarray,
    top2_sc: np.ndarray,
    top2_lag: np.ndarray,
    out_a_row: np.ndarray,      # (2, d_u) float64
    out_ind_toks: np.ndarray,   # (2 * top_k,) int32
    out_ind_probs: np.ndarray,  # (2 * top_k,) float64
) -> tuple[np.int32, float, float]:
    """Single-step exact CPU `fp64` dual-band W=512, top_k=32 induction + sparse `p_ind` & `top1`."""
    d_u = U_attn_f64.shape[1]
    for j in range(d_u):
        out_a_row[0, j] = 0.0
        out_a_row[1, j] = 0.0

    if doc_pos <= 1:
        return np.int32(0), 0.0, 0.0

    nc2 = doc_pos - np.int32(1)
    if nc2 > w2:
        nc2 = w2
    nc1 = nc2 if nc2 < w1 else w1
    k1_eff = top_k if top_k < nc1 else nc1
    k2_eff = top_k if top_k < nc2 else nc2

    tau1, gam1 = 8.0, 0.35
    tau2, gam2 = 10.0, 0.12

    q1_row = U_key_hat_f64[hist_ring[(ring_pos - np.int32(1)) & ring_mask]]
    q2_row = U_key_hat_f64[hist_ring[(ring_pos - np.int32(2)) & ring_mask]]

    k1_len = np.int32(0)
    k2_len = np.int32(0)
    for d in range(1, nc2 + 1):
        d32 = np.int32(d)
        s1 = _dot_f64(q1_row, U_key_hat_f64[hist_ring[(ring_pos - np.int32(1) - d32) & ring_mask]])
        if doc_pos - d32 >= 2:
            s2 = _dot_f64(q2_row, U_key_hat_f64[hist_ring[(ring_pos - np.int32(2) - d32) & ring_mask]])
        else:
            s2 = 0.0

        if d32 <= nc1:
            v1 = tau1 * s1 - gam1 * log_lag[d]
            k1_len = _topk_insert_strict_gt(v1, d32, top1_sc, top1_lag, k1_len, k1_eff)
        v2 = tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * log_lag[d]
        k2_len = _topk_insert_strict_gt(v2, d32, top2_sc, top2_lag, k2_len, k2_eff)

    mx1 = top1_sc[0]
    sum1 = 0.0
    for i in range(k1_len):
        e1 = math.exp(top1_sc[i] - mx1)
        top1_sc[i] = e1
        sum1 += e1
    inv1 = 1.0 / sum1
    top1_h1 = top1_sc[0] * inv1

    mx2 = top2_sc[0]
    sum2 = 0.0
    for i in range(k2_len):
        e2 = math.exp(top2_sc[i] - mx2)
        top2_sc[i] = e2
        sum2 += e2
    inv2 = 1.0 / sum2
    top1_h2 = top2_sc[0] * inv2

    n_uniq = np.int32(0)
    # Head 1 value aggregation + deduplicated 0.5*alpha1 mass
    for i in range(k1_len):
        wt1 = top1_sc[i] * inv1
        val_tok = hist_ring[(ring_pos - top1_lag[i]) & ring_mask]
        val_row = U_attn_f64[val_tok]
        for j in range(d_u):
            out_a_row[0, j] += wt1 * val_row[j]

        pw = 0.5 * wt1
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

    # Head 2 value aggregation + deduplicated 0.5*alpha2 mass
    for i in range(k2_len):
        wt2 = top2_sc[i] * inv2
        val_tok = hist_ring[(ring_pos - top2_lag[i]) & ring_mask]
        val_row = U_attn_f64[val_tok]
        for j in range(d_u):
            out_a_row[1, j] += wt2 * val_row[j]

        pw = 0.5 * wt2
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

    return n_uniq, top1_h1, top1_h2


@numba.njit(cache=True)
def _extract_doc_eval_features_v2_numba(
    doc_tokens: np.ndarray,
    U_f64: np.ndarray,
    U_attn_f64: np.ndarray,
    U_key_hat_f64: np.ndarray,
    w1: np.int32,
    w2: np.int32,
    top_k: np.int32,
    rep_window: np.int32,
    ring_size: np.int32,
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
    is_plural_hint: np.ndarray,
    is_coord_and: np.ndarray,
    is_past_verb: np.ndarray,
    is_pres_verb: np.ndarray,
    is_clause_punct: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    T = len(doc_tokens)
    d_u = U_f64.shape[1]
    ind_cap = np.int32(2) * top_k
    ring_mask = ring_size - np.int32(1)

    z_f64 = np.empty((T, Z_DIM_V2), dtype=np.float64)
    s_f64 = np.empty((T, N_STATE_CHANNELS, d_u), dtype=np.float64)
    s_lag_f64 = np.empty((T, 3, d_u), dtype=np.float64)
    a_f64 = np.empty((T, 2, d_u), dtype=np.float64)
    ind_toks = np.full((T, ind_cap), -1, dtype=np.int32)
    ind_probs = np.zeros((T, ind_cap), dtype=np.float64)
    ind_lens = np.zeros(T, dtype=np.int32)
    ind_top1_h1 = np.zeros(T, dtype=np.float64)
    ind_top1_h2 = np.zeros(T, dtype=np.float64)

    st_i = np.empty(_Z2_STATE_LEN, dtype=np.int32)
    _z2_init_state(st_i)
    hist_ring = np.full(ring_size, bos_id, dtype=np.int32)
    ring_pos = np.int32(0)

    s_cur = np.zeros((N_STATE_CHANNELS, d_u), dtype=np.float64)
    s_lag = np.zeros((3, d_u), dtype=np.float64)
    subj_toks = np.full(4, -1, dtype=np.int32)
    subj_cnt = np.int32(0)

    top1_sc = np.empty(top_k, dtype=np.float64)
    top1_lag = np.empty(top_k, dtype=np.int32)
    top2_sc = np.empty(top_k, dtype=np.float64)
    top2_lag = np.empty(top_k, dtype=np.int32)

    for t in range(T):
        # 1. Emit strictly causal features at step t BEFORE observing doc_tokens[t]
        _z2_emit_row_f64(
            st_i, hist_ring, ring_pos, ring_mask, rep_window, bos_id,
            tok_surf_f64, idf_tok, is_freq_10k, is_clause_punct, is_sent_end, z_f64[t],
        )
        for m in range(N_STATE_CHANNELS):
            for j in range(d_u):
                s_f64[t, m, j] = s_cur[m, j]
        for m in range(3):
            for j in range(d_u):
                s_lag_f64[t, m, j] = s_lag[m, j]
        n_u, t1_h1, t1_h2 = _attn_v2_emit_step_f64(
            hist_ring, ring_pos, ring_mask, st_i[0], U_attn_f64, U_key_hat_f64,
            w1, w2, top_k, log_lag, top1_sc, top1_lag, top2_sc, top2_lag,
            a_f64[t], ind_toks[t], ind_probs[t],
        )
        ind_lens[t] = n_u
        ind_top1_h1[t] = t1_h1
        ind_top1_h2[t] = t1_h2

        # 2. Observe doc_tokens[t] STRICTLY AFTER emission
        wt = doc_tokens[t]
        subj_cnt = _state_observe_token_f64(
            wt, s_cur, s_lag, subj_toks, subj_cnt, is_sent_end, is_non_punct_subj, U_f64
        )
        _z2_observe_token(
            wt, st_i, is_sent_end, is_non_punct_subj, delta_quote, delta_paren, delta_bracket,
            count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
            is_plural_hint, is_coord_and, is_past_verb, is_pres_verb,
        )
        hist_ring[ring_pos] = wt
        ring_pos = (ring_pos + np.int32(1)) & ring_mask

    return z_f64, s_f64, s_lag_f64, a_f64, ind_toks, ind_probs, ind_lens, ind_top1_h1, ind_top1_h2


def extract_doc_eval_features_v2_f64(
    doc_tokens: np.ndarray,
    tables: VocabSyntaxTablesV2,
    U_f64: np.ndarray,
    U_attn_f64: np.ndarray,
    *,
    w1: int = ATTN_W1,
    w2: int = ATTN_W2,
    d_k: int = ATTN_DK,
    top_k: int = ATTN_TOPK,
    rep_window: int = 128,
) -> dict[str, np.ndarray]:
    """Strictly CPU `fp64` causal document eval features (`0.0` ULP parity with `ACBLv2StreamState`)."""
    W1 = int(w1)
    W2 = int(w2)
    K_top = int(top_k)
    if W1 <= 0 or W2 <= 0 or W1 > W2:
        raise ValueError(f"Require 1 <= w1 <= w2, got w1={W1}, w2={W2}")
    if K_top <= 0:
        raise ValueError(f"top_k must be >= 1, got {K_top}")

    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    U = np.ascontiguousarray(U_f64, dtype=np.float64)
    Ua = np.ascontiguousarray(U_attn_f64, dtype=np.float64)
    Ukh = _normalize_u_keys_f64(Ua, int(d_k))
    log_lag = _build_log_lag_lut(np.int32(W2))
    ring_size = _next_pow2(max(W2, int(rep_window), 16) + 4)

    (
        z_f64, s_f64, s_lag_f64, a_f64,
        ind_toks, ind_probs, ind_lens, ind_top1_h1, ind_top1_h2,
    ) = _extract_doc_eval_features_v2_numba(
        toks, U, Ua, Ukh,
        np.int32(W1), np.int32(W2), np.int32(K_top),
        np.int32(rep_window), np.int32(ring_size), log_lag, np.int32(tables.bos_id),
        tables.is_sent_end, tables.is_non_punct_subj, tables.tok_surf_f64,
        tables.delta_quote, tables.delta_paren, tables.delta_bracket,
        tables.count_eq, tables.has_quote, tables.has_paren,
        tables.has_period, tables.has_comma, tables.has_nl,
        tables.is_heading_start, tables.idf_tok, tables.is_freq_10k,
        tables.is_plural_hint, tables.is_coord_and,
        tables.is_past_verb, tables.is_pres_verb, tables.is_clause_punct,
    )
    return {
        "z_f64": z_f64,
        "s_f64": s_f64,
        "s_lag_f64": s_lag_f64,
        "a_f64": a_f64,
        "ind_toks": ind_toks,
        "ind_probs": ind_probs,
        "ind_lens": ind_lens,
        "ind_top1_h1": ind_top1_h1,
        "ind_top1_h2": ind_top1_h2,
    }


@numba.njit(nogil=True, cache=True)
def _stream_step_features_v2_range_f64(
    active_idx: np.ndarray,
    j_start: np.int32,
    j_end: np.int32,
    st_i_2d: np.ndarray,
    hist_ring_2d: np.ndarray,
    ring_pos_arr: np.ndarray,
    ring_mask: np.int32,
    s_cur_3d: np.ndarray,
    s_lag_3d: np.ndarray,
    U_attn_f64: np.ndarray,
    U_key_hat_f64: np.ndarray,
    w1: np.int32,
    w2: np.int32,
    top_k: np.int32,
    rep_window: np.int32,
    log_lag: np.ndarray,
    bos_id: np.int32,
    tok_surf_f64: np.ndarray,
    idf_tok: np.ndarray,
    is_freq_10k: np.ndarray,
    is_clause_punct: np.ndarray,
    is_sent_end: np.ndarray,
    out_z_f64: np.ndarray,
    out_s_f64: np.ndarray,
    out_s_lag_f64: np.ndarray,
    out_a_f64: np.ndarray,
    out_ind_toks: np.ndarray,
    out_ind_probs: np.ndarray,
    out_ind_lens: np.ndarray,
    out_ind_top1_h1: np.ndarray,
    out_ind_top1_h2: np.ndarray,
) -> None:
    d_u = U_attn_f64.shape[1]
    top1_sc = np.empty(top_k, dtype=np.float64)
    top1_lag = np.empty(top_k, dtype=np.int32)
    top2_sc = np.empty(top_k, dtype=np.float64)
    top2_lag = np.empty(top_k, dtype=np.int32)

    for j in range(j_start, j_end):
        slot = active_idx[j]
        rp = ring_pos_arr[slot]
        _z2_emit_row_f64(
            st_i_2d[slot], hist_ring_2d[slot], rp, ring_mask, rep_window, bos_id,
            tok_surf_f64, idf_tok, is_freq_10k, is_clause_punct, is_sent_end, out_z_f64[j],
        )
        for m in range(N_STATE_CHANNELS):
            for k in range(d_u):
                out_s_f64[j, m, k] = s_cur_3d[slot, m, k]
        for m in range(3):
            for k in range(d_u):
                out_s_lag_f64[j, m, k] = s_lag_3d[slot, m, k]
        n_u, t1_h1, t1_h2 = _attn_v2_emit_step_f64(
            hist_ring_2d[slot], rp, ring_mask, st_i_2d[slot, 0], U_attn_f64, U_key_hat_f64,
            w1, w2, top_k, log_lag, top1_sc, top1_lag, top2_sc, top2_lag,
            out_a_f64[j], out_ind_toks[j], out_ind_probs[j],
        )
        out_ind_lens[j] = n_u
        out_ind_top1_h1[j] = t1_h1
        out_ind_top1_h2[j] = t1_h2


@numba.njit(cache=True)
def _stream_observe_v2_batch_numba(
    active_idx: np.ndarray,
    tokens: np.ndarray,
    st_i_2d: np.ndarray,
    hist_ring_2d: np.ndarray,
    ring_pos_arr: np.ndarray,
    ring_mask: np.int32,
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
    is_plural_hint: np.ndarray,
    is_coord_and: np.ndarray,
    is_past_verb: np.ndarray,
    is_pres_verb: np.ndarray,
) -> None:
    for j in range(len(active_idx)):
        slot = active_idx[j]
        wt = tokens[j]
        subj_cnt_arr[slot] = _state_observe_token_f64(
            wt, s_cur_3d[slot], s_lag_3d[slot], subj_toks_2d[slot], subj_cnt_arr[slot],
            is_sent_end, is_non_punct_subj, U_f64,
        )
        _z2_observe_token(
            wt, st_i_2d[slot], is_sent_end, is_non_punct_subj, delta_quote, delta_paren, delta_bracket,
            count_eq, has_quote, has_paren, has_period, has_comma, has_nl, is_heading_start,
            is_plural_hint, is_coord_and, is_past_verb, is_pres_verb,
        )
        rp = ring_pos_arr[slot]
        hist_ring_2d[slot, rp] = wt
        ring_pos_arr[slot] = (rp + np.int32(1)) & ring_mask


@numba.njit(cache=True)
def _stream_get_recent_tokens_numba(
    active_idx: np.ndarray,
    hist_ring_2d: np.ndarray,
    ring_pos_arr: np.ndarray,
    ring_mask: np.int32,
    n_lags: np.int32,
    out: np.ndarray,
) -> None:
    for j in range(len(active_idx)):
        slot = active_idx[j]
        rp = ring_pos_arr[slot]
        for k in range(n_lags):
            lag = n_lags - np.int32(k)
            out[j, k] = hist_ring_2d[slot, (rp - lag) & ring_mask]


class ACBLv2StreamState:
    """Strictly CPU-fp64 streaming state for `ACBLv2Predictor` (exact 0.0 ULP batch == stream parity)."""

    def __init__(
        self,
        tables: VocabSyntaxTablesV2,
        U_f64: np.ndarray,
        U_attn_f64: np.ndarray,
        *,
        w1: int = ATTN_W1,
        w2: int = ATTN_W2,
        d_k: int = ATTN_DK,
        top_k: int = ATTN_TOPK,
        rep_window: int = 128,
    ) -> None:
        W1 = int(w1)
        W2 = int(w2)
        K_top = int(top_k)
        if W1 <= 0 or W2 <= 0 or W1 > W2:
            raise ValueError(f"Require 1 <= w1 <= w2, got w1={W1}, w2={W2}")
        if K_top <= 0:
            raise ValueError(f"top_k must be >= 1, got {K_top}")

        self.tables = tables
        self.U_f64: np.ndarray = np.ascontiguousarray(U_f64, dtype=np.float64)
        self.U_attn_f64: np.ndarray = np.ascontiguousarray(U_attn_f64, dtype=np.float64)
        self.U_key_hat_f64: np.ndarray = _normalize_u_keys_f64(self.U_attn_f64, int(d_k))
        self.w1: int = W1
        self.w2: int = W2
        self.d_k: int = int(self.U_key_hat_f64.shape[1])
        self.top_k: int = K_top
        self.rep_window: int = int(rep_window)
        self.d_u: int = int(self.U_f64.shape[1])
        self._ring_size: int = _next_pow2(max(W2, self.rep_window, 16) + 4)
        self._ring_mask: int = self._ring_size - 1
        self._log_lag: np.ndarray = _build_log_lag_lut(np.int32(W2))

        self._batch_size: int = 0
        self._st_i: np.ndarray = np.empty((0, _Z2_STATE_LEN), dtype=np.int32)
        self._hist_ring: np.ndarray = np.empty((0, self._ring_size), dtype=np.int32)
        self._ring_pos: np.ndarray = np.empty(0, dtype=np.int32)
        self._s_cur: np.ndarray = np.empty((0, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        self._s_lag: np.ndarray = np.empty((0, 3, self.d_u), dtype=np.float64)
        self._subj_toks: np.ndarray = np.empty((0, 4), dtype=np.int32)
        self._subj_cnt: np.ndarray = np.empty(0, dtype=np.int32)

    def reset_batch(self, batch_size: int) -> None:
        B = int(batch_size)
        self._batch_size = B
        self._st_i = np.empty((B, _Z2_STATE_LEN), dtype=np.int32)
        for b in range(B):
            _z2_init_state(self._st_i[b])
        self._hist_ring = np.full((B, self._ring_size), self.tables.bos_id, dtype=np.int32)
        self._ring_pos = np.zeros(B, dtype=np.int32)
        self._s_cur = np.zeros((B, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        self._s_lag = np.zeros((B, 3, self.d_u), dtype=np.float64)
        self._subj_toks = np.full((B, 4), -1, dtype=np.int32)
        self._subj_cnt = np.zeros(B, dtype=np.int32)

    def get_recent_tokens(self, active_idx: np.ndarray, n_lags: int) -> np.ndarray:
        """Return right-aligned `(B_act, n_lags) int32` of `[w_{t-n_lags}, ..., w_{t-1}]` (`bos_id` padded)."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        nl = int(n_lags)
        if nl < 0 or nl >= self._ring_size:
            raise ValueError(f"n_lags={nl} out of range [0, {self._ring_size - 1}]")
        B = len(idx)
        out = np.empty((B, nl), dtype=np.int32)
        if B > 0 and nl > 0:
            _stream_get_recent_tokens_numba(
                idx, self._hist_ring, self._ring_pos, np.int32(self._ring_mask), np.int32(nl), out
            )
        return out

    def step_features_f64(self, active_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Pure idempotent step feature extraction matching `extract_doc_eval_features_v2_f64` to 0.0 ULP."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        ind_cap = 2 * self.top_k

        z_f64 = np.empty((B, Z_DIM_V2), dtype=np.float64)
        s_f64 = np.empty((B, N_STATE_CHANNELS, self.d_u), dtype=np.float64)
        s_lag_f64 = np.empty((B, 3, self.d_u), dtype=np.float64)
        a_f64 = np.empty((B, 2, self.d_u), dtype=np.float64)
        ind_toks = np.full((B, ind_cap), -1, dtype=np.int32)
        ind_probs = np.zeros((B, ind_cap), dtype=np.float64)
        ind_lens = np.zeros(B, dtype=np.int32)
        ind_top1_h1 = np.zeros(B, dtype=np.float64)
        ind_top1_h2 = np.zeros(B, dtype=np.float64)

        if B > 0:
            tbl = self.tables
            _dispatch_nogil_chunks(
                B,
                lambda js, je: _stream_step_features_v2_range_f64(
                    idx, np.int32(js), np.int32(je),
                    self._st_i, self._hist_ring, self._ring_pos, np.int32(self._ring_mask),
                    self._s_cur, self._s_lag, self.U_attn_f64, self.U_key_hat_f64,
                    np.int32(self.w1), np.int32(self.w2), np.int32(self.top_k),
                    np.int32(self.rep_window), self._log_lag, np.int32(tbl.bos_id),
                    tbl.tok_surf_f64, tbl.idf_tok, tbl.is_freq_10k,
                    tbl.is_clause_punct, tbl.is_sent_end,
                    z_f64, s_f64, s_lag_f64, a_f64,
                    ind_toks, ind_probs, ind_lens, ind_top1_h1, ind_top1_h2,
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
            "ind_top1_h1": ind_top1_h1,
            "ind_top1_h2": ind_top1_h2,
        }

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        tbl = self.tables
        _stream_observe_v2_batch_numba(
            idx, toks, self._st_i, self._hist_ring, self._ring_pos, np.int32(self._ring_mask),
            self._s_cur, self._s_lag, self._subj_toks, self._subj_cnt, self.U_f64,
            tbl.is_sent_end, tbl.is_non_punct_subj, tbl.delta_quote, tbl.delta_paren,
            tbl.delta_bracket, tbl.count_eq, tbl.has_quote, tbl.has_paren,
            tbl.has_period, tbl.has_comma, tbl.has_nl, tbl.is_heading_start,
            tbl.is_plural_hint, tbl.is_coord_and, tbl.is_past_verb, tbl.is_pres_verb,
        )


__all__ = [
    "ATTN_DK",
    "ATTN_TOPK",
    "ATTN_V2_HEAD_PARAMS",
    "ATTN_W1",
    "ATTN_W2",
    "BILIN_STATE_IDX",
    "EMA_RHOS",
    "N_STATE_CHANNELS",
    "Z_DIM_V2",
    "ACBLv2StreamState",
    "FlatCorpusV2",
    "VocabSyntaxTablesV2",
    "accumulate_state_adjoints_f64",
    "build_flat_corpus_v2",
    "build_vocab_syntax_tables_v2",
    "compute_corpus_attn_v2_cache_f16",
    "compute_doc_batch_attn_v2_f32",
    "compute_doc_batch_states_f32",
    "compute_doc_batch_states_f64",
    "extract_doc_eval_features_v2_f64",
    "scatter_batch_grad_csr_f64",
]
