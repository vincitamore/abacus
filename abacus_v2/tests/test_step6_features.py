"""Unit & mathematical verification tests for Step 6A `word_boundary_kn.py` and `acbl_v2_features.py`.

Covers every requirement + `, §4`:
1. `split_token_pieces` lossless whitespace-run splitting (incl. `b'= = = \\n \\n '` -> 3 pieces) &
   `build_vocab_piece_map` shared first/last constituent IDs (`>= 2` BPE tokens, zero singleton rows).
2. `WordBoundaryKNPredictor` (`s6_wkn`): exact `|sum(p) - 1.0| < 1e-12` even with non-first pieces
   (synthetic `b'New Zealand '`, `b'Los Angeles '` mirroring real `bpe_v16384.json` + real vocab check
   if cached on disk), strict causality, `0.0` ULP uneven/permuted batch == stream parity, and full
   lossless byte round-trip certification (`RT=PASS`) via `eval_harness.evaluate_predictor`.
3. `acbl_v2_features.py`:
   - `Z_DIM_V2 = 56`: exact match of dims `0..47` to Step 5's `acbl_features.py`, causal firing/reset
     of all 8 new syntax/agreement features `48..55`, bit-identical `FlatCorpusV2.z_f16`.
   - `W=512, d_k=64, top_k=32` Dual-Band Induction: exact tie-break (strict `>`, smaller lag `d` wins
     exact ties), brute-force Python oracle (`<= 1e-13`) incl. `t - d < 2 -> sim_2 = 0.0`, `t = 0, 1`
     exact zero-lag handling (`a=0, ind_len=0, ind_top1_h1=0, ind_top1_h2=0`), `sum(ind_probs) == 1.0`.
   - `0.0` ULP exact batch == stream parity across ALL 9 output arrays on uneven/permuted docs
     `len > 520` + `active_idx = [2, 0, 1]` + repeated idempotent calls + `len = 0, 1, 2` edge cases.
   - Strict causality perturbation test across `t = 0, 1, 2, ..., > 512`.
   - `compute_corpus_attn_v2_cache_f16` & `compute_doc_batch_attn_v2_f32` CPU Numba vs tiled PyTorch
     parity (plus CUDA when available) and exact `a_f64.astype(fp16)` match to Numba cache.
   - Strict AST audit of BOTH `word_boundary_kn.py` and `acbl_v2_features.py` (zero autograd/backward/
     nn.Module/torch.optim/index_add_/scatter_add_/index_put_/argpartition).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import torch

from abacus_v2.acbl_features import (
    build_vocab_syntax_tables,
    extract_doc_eval_features_f64,
)
from abacus_v2.acbl_v2_features import (
    ATTN_DK,
    ATTN_TOPK,
    ATTN_V2_HEAD_PARAMS,
    ATTN_W1,
    ATTN_W2,
    N_STATE_CHANNELS,
    Z_DIM_V2,
    ACBLv2StreamState,
    _compute_attn_v2_torch,
    _normalize_u_keys_f64,
    build_flat_corpus_v2,
    build_vocab_syntax_tables_v2,
    compute_corpus_attn_v2_cache_f16,
    compute_doc_batch_attn_v2_f32,
    compute_doc_batch_states_f64,
    extract_doc_eval_features_v2_f64,
)
from abacus_v2.bpe import ByteBPE
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.word_boundary_kn import (
    WordBoundaryKNConfig,
    WordBoundaryKNPredictor,
    build_vocab_piece_map,
    split_token_pieces,
)


def _make_v2_vocab_and_docs(seed: int = 20261127) -> tuple[list[bytes], list[np.ndarray]]:
    """Build realistic BPE vocab incl. multi-word merges, non-first pieces, tense/plural/punct tokens."""
    vocab: list[bytes] = [
        b"the ",            # 0
        b"was ",            # 1 (past)
        b"were ",           # 2 (past)
        b"is ",             # 3 (pres)
        b"are ",            # 4 (pres)
        b"The ",            # 5
        b". ",              # 6 (sent end)
        b". The ",          # 7 (mw + sent end)
        b", and ",          # 8 (mw + clause punct + coord and)
        b"; ",              # 9 (clause punct)
        b": ",              # 10 (clause punct)
        b"\" ",             # 11 (quote)
        b"( ",              # 12 (open paren)
        b") ",              # 13 (close paren)
        b"= = ",            # 14 (heading, 2 eq -> even)
        b"= = = \n \n ",    # 15 (whitespace-run heading test -> 3 pieces)
        b" = \n",           # 16 (heading end + nl)
        b"New ",            # 17 (first piece shared with )
        b"New Zealand ",    # 18 (mw: 'Zealand ' is NEVER a first_piece -> tests valid_first_mask!)
        b"Los ",            # 19 (first piece shared with )
        b"Los Angeles ",    # 20 (mw: 'Angeles ' is NEVER a first_piece!)
        b"in the ",         # 21 (mw: last='the ' shared with #0)
        b"of the ",         # 22 (mw: last='the ' shared with #0)
        b"in ",             # 23 (first shared with )
        b"of ",             # 24 (first shared with )
        b"ships ",          # 25 (plural noun)
        b"ship ",           # 26 (singular noun)
        b"sailed ",         # 27 (past -ed)
        b"they ",           # 28 (plural pronoun)
        b"and ",            # 29 (coord and)
        b"king ",           # 30
        b"battle ",         # 31
    ]
    for i in range(len(vocab), 64):
        if i % 3 == 0:
            vocab.append(f"tok{i} ".encode("ascii"))
        elif i % 3 == 1:
            vocab.append(f"Sub{i}".encode("ascii"))
        else:
            vocab.append(f"the w{i} ".encode("ascii"))  # shares first_piece b"the "

    rng = np.random.default_rng(seed)
    docs: list[np.ndarray] = []
    # Include long docs (> 520 tokens) to exercise W2=512 wrap + medium + short docs
    lengths = [60, 560, 140, 540, 210]
    for ln in lengths:
        arr = rng.integers(0, len(vocab), size=ln, dtype=np.int32)
        # Inject heading, quotes, parens, plural+past, New Zealand / Los Angeles, and long-lag repeat
        arr[0:6] = np.array([14, 5, 25, 16, 11, 12], dtype=np.int32)
        arr[6:14] = np.array([28, 2, 27, 13, 11, 6, 17, 18], dtype=np.int32)
        arr[14:22] = np.array([19, 20, 21, 22, 8, 3, 26, 9], dtype=np.int32)
        if ln > 420:
            # Exact 5-gram repeated at lag 300 (strictly inside W2=512, outside W1=128!)
            pat = np.array([5, 30, 1, 31, 6], dtype=np.int32)
            arr[40:45] = pat
            arr[340:345] = pat
            # Also exact 4-gram repeated at lag 50 (inside W1=128)
            arr[90:94] = np.array([25, 2, 27, 10], dtype=np.int32)
            arr[140:144] = np.array([25, 2, 27, 10], dtype=np.int32)
        docs.append(arr)
    return vocab, docs


def test_piece_splitting_vocab_map_and_real_bpe_if_present() -> None:
    """Verify lossless whitespace-run splitting, shared constituent tables, and real bpe_v16384.json."""
    # Exact whitespace-run test: b'= = = \n \n ' -> 3 pieces, not 7
    p_hd = split_token_pieces(b"= = = \n \n ")
    assert p_hd == [b"= ", b"= ", b"= \n \n "], f"Unexpected heading split: {p_hd}"
    assert b"".join(p_hd) == b"= = = \n \n "
    assert split_token_pieces(b"  \n  the ") == [b"  \n  ", b"the "]
    assert split_token_pieces(b"New Zealand ") == [b"New ", b"Zealand "]

    vocab, _ = _make_v2_vocab_and_docs(11)
    pm = build_vocab_piece_map(vocab)
    assert pm.vocab_size == len(vocab)
    for w, tok in enumerate(vocab):
        reconstructed = b"".join(pm.piece_bytes[pid] for pid in pm.pieces_by_tok[w])
        assert reconstructed == tok
        assert pm.first_piece_id[w] == pm.pieces_by_tok[w][0]
        assert pm.last_piece_id[w] == pm.pieces_by_tok[w][-1]
        assert pm.is_mw[w] == (1 if len(pm.pieces_by_tok[w]) >= 2 else 0)

    # Non-first pieces ('Zealand ', 'Angeles ') MUST have valid_first_mask == False
    p_zealand = pm.piece_bytes.index(b"Zealand ")
    p_angeles = pm.piece_bytes.index(b"Angeles ")
    assert not bool(pm.valid_first_mask[p_zealand])
    assert not bool(pm.valid_first_mask[p_angeles])

    # Shared constituent checks: standalone b"the " (0) + b"in the " (21) + b"of the " (22) share last_id >= 0
    assert pm.shared_last_id[0] >= 0
    assert pm.shared_last_id[21] == pm.shared_last_id[0]
    assert pm.shared_last_id[22] == pm.shared_last_id[0]
    # Standalone b"New " (17) + b"New Zealand " (18) share first_id >= 0
    assert pm.shared_first_id[17] >= 0
    assert pm.shared_first_id[18] == pm.shared_first_id[17]
    # Every shared_first_id >= 0 appears in >= 2 BPE tokens; every -1 appears in == 1
    sf_cnts = np.bincount(pm.shared_first_id[pm.shared_first_id >= 0], minlength=pm.n_shared_first)
    assert np.all(sf_cnts >= 2)
    sl_cnts = np.bincount(pm.shared_last_id[pm.shared_last_id >= 0], minlength=pm.n_shared_last)
    assert np.all(sl_cnts >= 2)

    # Check real cached bpe_v16384.json if available locally
    v2_runs_dir = Path(__file__).resolve().parents[2] / "data" / "v2-runs"
    candidates = sorted(v2_runs_dir.glob("**/bpe_v16384.json")) if v2_runs_dir.exists() else []
    if candidates:
        bpe = ByteBPE.load(candidates[-1])
        pm_real = build_vocab_piece_map(bpe.vocab)
        assert pm_real.vocab_size == len(bpe.vocab)
        for w, tok in enumerate(bpe.vocab):
            assert b"".join(pm_real.piece_bytes[pid] for pid in pm_real.pieces_by_tok[w]) == tok
        # Confirm non-first pieces exist and valid_first_mask catches every single one
        assert int(np.count_nonzero(~pm_real.valid_first_mask)) > 0
        # Fit WordBoundaryKN on tiny synthetic docs using real vocab & confirm exact |sum-1| < 1e-12
        rng = np.random.default_rng(77)
        real_docs = [rng.integers(0, len(bpe.vocab), size=128, dtype=np.int32) for _ in range(4)]
        wkn_r = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), vocab_bytes=bpe.vocab)
        wkn_r.fit(real_docs[:3], [], len(bpe.vocab))
        p64_r = wkn_r.predict_doc_probs_f64(real_docs[3][:32])
        assert float(np.max(np.abs(p64_r.sum(axis=1) - 1.0))) < 1e-12


def test_word_boundary_kn_normalization_causality_0ulp_and_round_trip(tmp_path: Path) -> None:
    """Prove WordBoundaryKN exact |sum-1| < 1e-12 with non-first pieces, 0.0 ULP parity, and RT=PASS."""
    vocab, docs = _make_v2_vocab_and_docs(22)
    V = len(vocab)
    pm = build_vocab_piece_map(vocab)
    assert int(np.count_nonzero(~pm.valid_first_mask)) >= 2

    # Build a synthetic ByteBPE + real training text so eval_harness round-trip certifies exact bytes
    train_text = (
        b"= = The New Zealand Battle = = \n"
        b"The ships sailed to New Zealand and Los Angeles in the war. "
        b"They were in the battle of the king. "
    ) * 40
    eval_text = (
        b"= = Los Angeles = = \n"
        b"New Zealand ships were in the battle. The king sailed to Los Angeles. "
    ) * 4
    bpe = ByteBPE.train(train_text, vocab_size=320)
    train_doc = bpe.encode(train_text)
    eval_doc = bpe.encode(eval_text)

    # First check synthetic vocab with guaranteed non-first pieces ('Zealand ', 'Angeles ')
    # Stress specifically right after b"New " (17) and b"Los " (19) where piece-KN strongly predicts non-first!
    stress_train = [
        np.array([17, 18, 6, 19, 20, 6, 17, 18, 21, 22, 6] * 25, dtype=np.int32),
        docs[1],
        docs[3],
    ]
    wkn = WordBoundaryKNPredictor(vocab, WordBoundaryKNConfig.full(max_order=5))
    assert wkn.tier == "tier0" and wkn.n_tuned_scalars == 0 and wkn.exact_batch_stream_cdf
    wkn.fit(stress_train, [], V)

    stress_eval = np.array([17, 18, 19, 20, 17, 6, 19, 21, 22, 0, 1, 2, 18, 20], dtype=np.int32)
    p64 = wkn.predict_doc_probs_f64(stress_eval)
    max_sum_err = float(np.max(np.abs(p64.sum(axis=1) - 1.0)))
    assert max_sum_err < 1e-12, f"WordBoundaryKN sum-to-1 error too large: {max_sum_err:.3e}"
    assert float(p64.min()) > 0.0

    # 2-run bit-exact determinism + uneven/permuted 0.0-ULP batch == stream parity
    eval_docs = [docs[0][:40], docs[2][:18], docs[4][:65]]
    ref_probs = [wkn.predict_doc_probs(d) for d in eval_docs]
    assert np.array_equal(ref_probs[0], wkn.predict_doc_probs(eval_docs[0]))

    wkn.reset_batch(3)
    perm_base = [2, 0, 1]
    for t in range(max(len(d) for d in eval_docs)):
        active = [s for s in perm_base if t < len(eval_docs[s])]
        idx = np.asarray(active, dtype=np.int32)
        p_step = wkn.step_predict_batch(idx)
        # Idempotent repeated call
        if t in (0, 1, 5):
            assert np.array_equal(p_step, wkn.step_predict_batch(idx))
        for ri, slot in enumerate(active):
            assert np.array_equal(p_step[ri], ref_probs[slot][t]), f"0-ULP mismatch slot={slot} t={t}"
        wkn.step_observe_batch(idx, np.asarray([int(eval_docs[s][t]) for s in active], dtype=np.int32))

    # Edge cases len = 0, 1
    assert wkn.predict_doc_probs(np.empty(0, dtype=np.int32)).shape == (0, V)
    assert wkn.predict_doc_probs(stress_eval[:1]).shape == (1, V)

    # Causality + stream-equiv + full range-coder round-trip certification via eval_harness on real ByteBPE
    wkn_bpe = WordBoundaryKNPredictor(bpe.vocab, WordBoundaryKNConfig.smoke(max_order=4))
    wkn_bpe.fit([train_doc], [], bpe.vocab_size)
    caus = verify_causality(wkn_bpe, eval_doc, vocab_size=bpe.vocab_size, n_probes=16, seed=7)
    assert caus["passed"]
    seqv = verify_batch_stream_equiv(wkn_bpe, eval_doc, strict_cdf=True, max_doc_len=128)
    assert seqv["passed"] and seqv["max_abs_diff"] == 0.0
    eval_pair = [eval_doc[:120], eval_doc[120:220]]
    raw_pair = [bpe.decode(d) for d in eval_pair]
    res = evaluate_predictor(
        wkn_bpe,
        eval_pair,
        raw_pair,
        bpe,
        split_name="wkn_unit",
        dump_path=tmp_path / "wkn.f32",
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=12,
    )
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    assert res.probe_max_abs_diff == 0.0


def test_z_v2_56dim_parity_with_step5_and_new_8_causal_features() -> None:
    """Dims 0..47 match Step 5 bit-for-bit; dims 48..55 fire and reset strictly causally."""
    vocab, docs = _make_v2_vocab_and_docs(33)
    V = len(vocab)
    d_u = 16
    t5 = build_vocab_syntax_tables(vocab, docs)
    t6 = build_vocab_syntax_tables_v2(vocab, docs)
    rng = np.random.default_rng(44)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)

    # Craft doc exercising all 8 new syntax/agreement features explicitly
    # 0: '= = '(14, heading 2 eq even), 1: ' = \n'(16, nl+sent_end),
    # 2: 'ships '(25, plural subj), 3: 'were '(2, past), 4: 'sailed '(27, past), 5: ', and '(8, clause punct),
    # 6: 'is '(3, pres), 7: '. '(6, sent_end),
    # 8: '" '(11, quote open), 9: '( '(12, paren open), 10: 'ship '(26), 11: ') '(13), 12: '" '(11)
    doc = np.array([14, 16, 25, 2, 27, 8, 3, 6, 11, 12, 26, 13, 11, 5], dtype=np.int32)
    e5 = extract_doc_eval_features_f64(doc, t5, U_f64, U_f64, attn_window=8, rep_window=32)
    e6 = extract_doc_eval_features_v2_f64(doc, t6, U_f64, U_f64, w1=4, w2=8, d_k=8, top_k=4, rep_window=32)

    assert e6["z_f64"].shape == (len(doc), Z_DIM_V2)
    # Dims 0..47 are bit-identical to Step 5
    assert np.array_equal(e6["z_f64"][:, :48], e5["z_f64"])
    # Linear states s_f64 and s_lag_f64 are bit-identical to Step 5
    assert np.array_equal(e6["s_f64"], e5["s_f64"])
    assert np.array_equal(e6["s_lag_f64"], e5["s_lag_f64"])

    z = e6["z_f64"]
    # Step 1 (after '= = '): in_heading=1, eq=2 (even -> heading_eq_parity==0.0)
    assert z[1, 3] == 1.0 and z[1, 53] == 0.0
    # Step 2 (after ' = \n'): prev_sent_punct==1.0, sentence flags reset
    assert z[2, 55] == 1.0 and z[2, 48] == 0.0 and z[2, 49] == 0.0 and z[2, 50] == 0.0
    # Step 3 (after 'ships '): subj_plural_hint==1.0, past==0, pres==0
    assert z[3, 48] == 1.0 and z[3, 49] == 0.0 and z[3, 50] == 0.0
    # Step 4 (after 'were '): sent_has_past_verb==1.0
    assert z[4, 48] == 1.0 and z[4, 49] == 1.0 and z[4, 50] == 0.0
    # Step 6 (after ', and '): prev_clause_punct==1.0
    assert z[6, 54] == 1.0
    # Step 7 (after 'is '): sent_has_pres_verb==1.0
    assert z[7, 50] == 1.0 and z[7, 54] == 0.0
    # Step 8 (after '. '): sent_end resets plural/past/pres to 0, prev_sent_punct==1.0
    assert z[8, 48] == 0.0 and z[8, 49] == 0.0 and z[8, 50] == 0.0 and z[8, 55] == 1.0
    # Step 9 (after '" '): quote_active_age > 0, paren_active_age == 0
    assert z[9, 51] > 0.0 and z[9, 52] == 0.0
    # Step 10 (after '( '): quote_active_age increases, paren_active_age > 0
    assert z[10, 51] > z[9, 51] and z[10, 52] > 0.0
    # Step 12 (after ') '): paren closed -> paren_active_age == 0, quote still open
    assert z[12, 52] == 0.0 and z[12, 51] > z[10, 51]
    # Step 13 (after '" '): quote closed -> quote_active_age == 0
    assert z[13, 51] == 0.0

    # FlatCorpusV2 z_f16 matches z_f64.astype(fp16) bit-identically
    corp = build_flat_corpus_v2([doc], t6, rep_window=32)
    assert np.array_equal(corp.z_f16, z.astype(np.float16))


def test_w512_topk32_exact_tiebreak_oracle_0ulp_parity_and_causality() -> None:
    """Verify exact W=512, top_k=32 tie-break, brute-force oracle <= 1e-13, 0.0 ULP parity, causality."""
    vocab, docs = _make_v2_vocab_and_docs(55)
    V = len(vocab)
    d_u = 72
    d_k = 64
    w1, w2, top_k = ATTN_W1, ATTN_W2, ATTN_TOPK  # Real full W1=128, W2=512, d_k=64, top_k=32!
    tables = build_vocab_syntax_tables_v2(vocab, docs)
    rng = np.random.default_rng(66)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)
    U_attn_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)

    # 1. Exact tie-break test: force identical key rows (U_key_hat identical -> all s1 == 1.0, s2 == 1.0)
    # and verify smaller lag d strictly wins exact ties with gamma = 0 vs standard gamma > 0
    U_tie = np.ones((V + 1, 16), dtype=np.float64)
    # Give every token a distinct value vector in cols 8..16 so any wrong lag selection changes a_f64!
    for v in range(V + 1):
        U_tie[v, 8:] = float(v + 1) * np.arange(1, 9, dtype=np.float64)
    # Construct a sequence where lags d=1..20 all have distinct tokens
    doc_tie = np.arange(0, 25, dtype=np.int32)
    ev_tie = extract_doc_eval_features_v2_f64(
        doc_tie, tables, U_tie, U_tie, w1=10, w2=16, d_k=8, top_k=4, rep_window=16
    )
    # At t=20, all s1==1.0 and s2==1.0, so score strictly decreases with log(d): top-4 MUST be d=1,2,3,4!
    t_chk = 20
    # Verify exact oracle on doc_tie at t=20
    (tau1, gam1), (tau2, gam2) = ATTN_V2_HEAD_PARAMS
    v1_all = [tau1 * 1.0 - gam1 * math.log(float(d)) for d in range(1, 11)]
    p1_top4 = np.exp(np.array(v1_all[:4]) - v1_all[0])
    p1_top4 /= p1_top4.sum()
    exp_a0_tie = sum(p1_top4[i] * U_tie[doc_tie[t_chk - (i + 1)]] for i in range(4))
    assert float(np.max(np.abs(ev_tie["a_f64"][t_chk, 0] - exp_a0_tie))) <= 1e-13
    assert abs(float(ev_tie["ind_top1_h1"][t_chk]) - float(p1_top4[0])) <= 1e-14

    # Also test direct _topk_insert_strict_gt on literal exact score ties!
    from abacus_v2.acbl_v2_features import _topk_insert_strict_gt

    t_sc = np.empty(3, dtype=np.float64)
    t_lg = np.empty(3, dtype=np.int32)
    kl = np.int32(0)
    # Insert exact equal scores 5.0 at lags d=1,2,3,4,5 -> smaller d MUST win: [1, 2, 3]
    for d_val, sc_val in [(1, 5.0), (2, 5.0), (3, 5.0), (4, 5.0), (5, 7.0), (6, 5.0)]:
        kl = _topk_insert_strict_gt(sc_val, np.int32(d_val), t_sc, t_lg, kl, np.int32(3))
    assert kl == 3
    assert t_lg.tolist() == [5, 1, 2], f"Exact tie-break violated: got lags {t_lg.tolist()}"
    assert t_sc.tolist() == [7.0, 5.0, 5.0]

    # 2. Independent brute-force Python oracle on full W1=128, W2=512, d_k=64, top_k=32 (doc len = 560 > 512!)
    doc_long = docs[1]
    assert len(doc_long) == 560 > ATTN_W2
    ev_long = extract_doc_eval_features_v2_f64(
        doc_long, tables, U_f64, U_attn_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, rep_window=128
    )
    # Exact t=0, 1 zero-lag invariants
    assert ev_long["ind_lens"][0] == 0 and ev_long["ind_lens"][1] == 0
    assert np.all(ev_long["a_f64"][:2] == 0.0)
    assert ev_long["ind_top1_h1"][0] == 0.0 and ev_long["ind_top1_h1"][1] == 0.0
    assert ev_long["ind_top1_h2"][0] == 0.0 and ev_long["ind_top1_h2"][1] == 0.0

    U_kh = _normalize_u_keys_f64(U_attn_f64, d_k)
    for t in (2, 3, 20, 130, 342, 520, 559):
        nc1 = min(w1, t - 1)
        nc2 = min(w2, t - 1)
        c1: list[tuple[float, int]] = []
        c2: list[tuple[float, int]] = []
        for d in range(1, nc2 + 1):
            s1 = float(np.dot(U_kh[doc_long[t - 1]], U_kh[doc_long[t - d - 1]]))
            s2 = float(np.dot(U_kh[doc_long[t - 2]], U_kh[doc_long[t - d - 2]])) if (t - d >= 2) else 0.0
            if d <= nc1:
                c1.append((tau1 * s1 - gam1 * math.log(float(d)), d))
            c2.append((tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * math.log(float(d)), d))
        # Sort by (-score, +lag) -> exact strict `>` smaller-lag tie-break
        c1.sort(key=lambda x: (-x[0], x[1]))
        c2.sort(key=lambda x: (-x[0], x[1]))
        c1 = c1[: min(top_k, nc1)]
        c2 = c2[: min(top_k, nc2)]
        p1 = np.exp(np.array([x[0] for x in c1]) - c1[0][0])
        p1 /= p1.sum()
        p2 = np.exp(np.array([x[0] for x in c2]) - c2[0][0])
        p2 /= p2.sum()
        exp_a0 = sum(p1[i] * U_attn_f64[doc_long[t - c1[i][1]]] for i in range(len(c1)))
        exp_a1 = sum(p2[i] * U_attn_f64[doc_long[t - c2[i][1]]] for i in range(len(c2)))
        assert float(np.max(np.abs(ev_long["a_f64"][t, 0] - exp_a0))) <= 1e-13
        assert float(np.max(np.abs(ev_long["a_f64"][t, 1] - exp_a1))) <= 1e-13
        assert abs(float(ev_long["ind_top1_h1"][t]) - float(p1[0])) <= 1e-14
        assert abs(float(ev_long["ind_top1_h2"][t]) - float(p2[0])) <= 1e-14
        il = int(ev_long["ind_lens"][t])
        assert 1 <= il <= 2 * top_k
        assert abs(float(ev_long["ind_probs"][t, :il].sum()) - 1.0) <= 1e-13

    # 3. 0.0 ULP exact batch == stream parity on uneven/permuted docs (len > 520!) + active_idx=[2,0,1]
    eval_docs = [docs[1][:530], docs[0][:55], docs[3][:525]]
    refs = [
        extract_doc_eval_features_v2_f64(
            d, tables, U_f64, U_attn_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, rep_window=128
        )
        for d in eval_docs
    ]
    stream = ACBLv2StreamState(
        tables, U_f64, U_attn_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, rep_window=128
    )
    stream.reset_batch(3)
    perm_base = [2, 0, 1]
    for t in range(max(len(d) for d in eval_docs)):
        active = [s for s in perm_base if t < len(eval_docs[s])]
        idx = np.asarray(active, dtype=np.int32)
        out = stream.step_features_f64(idx)
        if t in (0, 1, 15, 130, 520):
            out2 = stream.step_features_f64(idx)
            for k in out:
                assert np.array_equal(out[k], out2[k]), f"Non-idempotent {k} at t={t}"
            # Also verify get_recent_tokens matches right-aligned bos_id-padded history
            rec8 = stream.get_recent_tokens(idx, 8)
            for ri, slot in enumerate(active):
                expected = [
                    int(eval_docs[slot][t - lag]) if t - lag >= 0 else tables.bos_id
                    for lag in range(8, 0, -1)
                ]
                assert rec8[ri].tolist() == expected

        for ri, slot in enumerate(active):
            rf = refs[slot]
            for k in ("z_f64", "s_f64", "s_lag_f64", "a_f64", "ind_lens", "ind_top1_h1", "ind_top1_h2"):
                assert np.array_equal(out[k][ri], rf[k][t]), f"0-ULP mismatch {k} slot={slot} t={t}"
            il = int(out["ind_lens"][ri])
            assert np.array_equal(out["ind_toks"][ri, :il], rf["ind_toks"][t, :il])
            assert np.array_equal(out["ind_probs"][ri, :il], rf["ind_probs"][t, :il])

        stream.step_observe_batch(
            idx, np.asarray([int(eval_docs[s][t]) for s in active], dtype=np.int32)
        )

    # Edge cases: len = 0, 1, 2 docs
    for edge_len in (0, 1, 2):
        rf = extract_doc_eval_features_v2_f64(
            doc_long[:edge_len], tables, U_f64, U_attn_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k
        )
        assert rf["z_f64"].shape == (edge_len, Z_DIM_V2)
        assert rf["s_f64"].shape == (edge_len, N_STATE_CHANNELS, d_u)
        assert rf["ind_toks"].shape == (edge_len, 2 * top_k)
        assert rf["ind_probs"].shape == (edge_len, 2 * top_k)
        assert rf["ind_top1_h1"].shape == (edge_len,)
        assert rf["ind_top1_h2"].shape == (edge_len,)
        if edge_len > 0:
            assert np.all(rf["ind_lens"] == 0)
            assert np.all(rf["a_f64"] == 0.0)
            assert np.all(rf["ind_top1_h1"] == 0.0)
            assert np.all(rf["ind_top1_h2"] == 0.0)

    # 4. Strict causality perturbation across key positions incl. t=0, 1, 2, > w1, > w2
    for t_probe in (0, 1, 2, 12, 130, 520, 559):
        mod = doc_long.copy()
        mod[t_probe] = (int(mod[t_probe]) + 11) % V
        pert = extract_doc_eval_features_v2_f64(
            mod, tables, U_f64, U_attn_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, rep_window=128
        )
        for k in ev_long:
            assert np.array_equal(pert[k][: t_probe + 1], ev_long[k][: t_probe + 1]), (
                f"CAUSALITY LEAK key={k} t_probe={t_probe}"
            )


def test_attn_v2_cache_and_doc_batch_torch_vs_numba_parity_and_ast_audit() -> None:
    """Verify CPU Numba vs tiled PyTorch parity (f16 & f32), exact eval match, and AST audit."""
    vocab, docs = _make_v2_vocab_and_docs(88)
    V = len(vocab)
    d_u = 32
    d_k = 16
    w1, w2, top_k = 32, 96, 12
    tables = build_vocab_syntax_tables_v2(vocab, docs)
    corpus = build_flat_corpus_v2(docs[:3], tables, rep_window=64)
    rng = np.random.default_rng(99)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)

    # Full corpus fp16 cache: Numba vs tiled Torch (chunk_tokens=64 crosses doc boundaries!)
    a_numba_f16 = compute_corpus_attn_v2_cache_f16(
        corpus.tok_ids, corpus.doc_starts, U_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, device="cpu"
    )
    a_torch_f16 = _compute_attn_v2_torch(
        corpus.tok_ids, corpus.doc_starts, U_f64,
        w1=w1, w2=w2, d_k=d_k, top_k=top_k, device="cpu", chunk_tokens=64, out_dtype=np.float16,
    )
    assert a_numba_f16.dtype == np.float16 and a_torch_f16.dtype == np.float16
    assert a_numba_f16.shape == (corpus.n_tokens, 2, d_u)
    diff_f16 = float(np.max(np.abs(a_numba_f16.astype(np.float32) - a_torch_f16.astype(np.float32))))
    assert diff_f16 <= 5e-3, f"Numba vs Torch fp16 mismatch: {diff_f16:.4e}"

    # Doc-batch fp32 streaming fallback (Stage 6B 539 MB path)
    tb, dsb, srb, spb, scb, _ = corpus.slice_doc_batch(0, 2)
    a_batch_numba = compute_doc_batch_attn_v2_f32(
        tb, dsb, U_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, device="cpu"
    )
    a_batch_torch = _compute_attn_v2_torch(
        tb, dsb, U_f64,
        w1=w1, w2=w2, d_k=d_k, top_k=top_k, device="cpu", chunk_tokens=64, out_dtype=np.float32,
    )
    assert a_batch_numba.dtype == np.float32 and a_batch_torch.dtype == np.float32
    diff_f32 = float(np.max(np.abs(a_batch_numba - a_batch_torch)))
    assert diff_f32 <= 1e-4, f"Doc-batch Numba vs Torch fp32 mismatch: {diff_f32:.4e}"

    if torch.cuda.is_available():
        a_cuda = compute_corpus_attn_v2_cache_f16(
            corpus.tok_ids, corpus.doc_starts, U_f64,
            w1=w1, w2=w2, d_k=d_k, top_k=top_k, device="cuda",
        )
        diff_cu = float(np.max(np.abs(a_numba_f16.astype(np.float32) - a_cuda.astype(np.float32))))
        assert diff_cu <= 5e-3, f"Numba vs CUDA fp16 mismatch: {diff_cu:.4e}"

    # Verify doc-level eval a_f64 matches Numba cache bit-identically after fp16 cast & state parity
    for di in range(3):
        t0, t1 = int(corpus.doc_starts[di]), int(corpus.doc_starts[di + 1])
        ev = extract_doc_eval_features_v2_f64(
            docs[di], tables, U_f64, U_f64, w1=w1, w2=w2, d_k=d_k, top_k=top_k, rep_window=64
        )
        assert np.array_equal(ev["a_f64"].astype(np.float16), a_numba_f16[t0:t1])
        t_i, ds_i, sr_i, sp_i, sc_i, _ = corpus.slice_doc_batch(di, di + 1)
        assert np.array_equal(compute_doc_batch_states_f64(t_i, ds_i, sr_i, sp_i, sc_i, U_f64), ev["s_f64"])

    # Strict AST audit of BOTH Step 6 spine modules
    v2_dir = Path(__file__).resolve().parents[1]
    forbidden_attrs = {
        "backward", "index_add_", "scatter_add_", "index_put_",
        "autograd", "optim", "argpartition",
    }
    for fname in ("word_boundary_kn.py", "acbl_v2_features.py"):
        src_path = v2_dir / fname
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute `.{node.attr}` in {src_path}")
            if isinstance(node, ast.ImportFrom) and node.module and any(
                bad in node.module for bad in ("torch.autograd", "torch.optim", "torch.nn")
            ):
                raise AssertionError(f"Forbidden import `{node.module}` in {src_path}")
