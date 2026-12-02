"""Unit & certification tests for Step 4 Track 4B (`wt103_v2_500m`, `bpe.py`, `infinigram_sa.py`, RAM audit).

Covers every requirement + :
1. Pure-Numba `sais_int32` exact oracle parity vs brute-force Python suffix sort across adversarial
   strings (all-identical runs, alternating runs, Fibonacci/Thue-Morse, ties, `V=16384`), plus
   compact resident footprint verification (`seq uint16` + `rev_sa int32`).
2. `ReversedSuffixArrayIndex`: exact continuation matching vs brute-force substring scan, ZERO
   cross-document match across `bos_id`, and exact deterministic `max_scan` stride sampling.
3. `InfiniGramSparsePredictor` (`s4_b_sparse_ig`): exact `0.0` ULP batch == stream parity under
   uneven permuted `active_idx=[1, 0]` + `len=0, 1, 2` edge cases, strict causality, `lam_ig = 0.0`
   no-op fallback guard, `n_tuned_scalars == 19 <= 30`, and full byte-level round-trip certification.
4. `ByteBPE.train(..., max_train_bytes=...)`: bit-exact invariance when `len(data) <= max_train_bytes`,
   deterministic 64-chunk stratified slicing when `len(data) > max_train_bytes`, and exact losslessness.
5. `load_wt103_v2_500m`: `eval-split isolation` forbidden-path fail-closed firewall, exact whole-article partition
   with zero overlap and zero spliced headings, bit-identical `gate_sha256` & `dev_sha256` vs
   `load_wt103_v2_64m` on identical training corpus, and `sparse_skip.py` golden SHA-256 bit-exactness
   + zero pinned oversized CSR backing buffers.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.data_prep import (
    build_smoke_split,
    load_wt103_v2_64m,
    load_wt103_v2_500m,
)
from abacus_v2.eval_harness import evaluate_predictor
from abacus_v2.infinigram_sa import (
    InfiniGramConfig,
    InfiniGramSparsePredictor,
    ReversedSuffixArrayIndex,
    sais_int32,
)
from abacus_v2.sparse_skip import (
    GLOBAL_TIER0_SCALAR_CAP,
    CompositionalSparsePredictor,
    SparseSkipConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WIKI_TRAIN = REPO_ROOT / "data" / "wikitext103" / "wiki.train.tokens"


def _brute_force_sa(arr: list[int]) -> list[int]:
    n = len(arr)
    return sorted(range(n), key=lambda i: arr[i:])


def test_sais_int32_exact_oracle_parity_on_adversarial_and_v16384_strings() -> None:
    """Pure-Numba SA-IS must match brute-force suffix sort identically on tricky inputs."""
    rng = np.random.default_rng(20261125)
    cases: list[tuple[list[int], int]] = [
        ([0], 1),
        ([1, 0], 2),
        ([1, 1, 1, 1, 1, 1, 1, 0], 2),
        ([2, 1, 2, 1, 2, 1, 2, 1, 2, 0], 3),
        ([1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 0], 3),
        ([3, 3, 2, 2, 1, 1, 3, 3, 2, 2, 1, 1, 0], 4),
        # Thue-Morse prefix (heavy repeated factors & deep SA-IS recursion)
        ([1 + (bin(i).count("1") & 1) for i in range(256)] + [0], 3),
        # Random small alphabet (maximum LMS ties)
        (rng.integers(1, 4, size=400).tolist() + [0], 4),
        # Random medium alphabet
        (rng.integers(1, 32, size=500).tolist() + [0], 32),
        # Large BPE-scale alphabet V = 16,384 + BOS + sentinel
        (rng.integers(1, 16386, size=600).tolist() + [0], 16386),
    ]
    for seq_list, alpha in cases:
        s = np.asarray(seq_list, dtype=np.int32)
        got = sais_int32(s, alpha)
        exp = np.asarray(_brute_force_sa(seq_list), dtype=np.int32)
        assert got.dtype == np.int32
        assert np.array_equal(got, exp), f"SA-IS mismatch on len={len(seq_list)}, alpha={alpha}"


def test_reversed_sa_exact_continuations_zero_cross_doc_and_max_scan_determinism() -> None:
    """Verify exact brute-force parity, zero cross-doc BOS match, and deterministic max_scan stride."""
    V = 64
    # Construct docs where end of doc0 + start of doc1 would falsely match [10, 11, 12, 13] if BOS leaked
    doc0 = np.array([1, 2, 3, 4, 5, 10, 11], dtype=np.int32)
    doc1 = np.array([12, 13, 14, 1, 2, 3, 4, 6, 1, 2, 3, 4, 7], dtype=np.int32)
    # Also construct a repeated pattern occurring 40 times with distinct followers to exercise max_scan=10
    pat = [20, 21, 22, 23]
    doc2_list: list[int] = []
    for k in range(40):
        doc2_list.extend(pat)
        doc2_list.append(30 + (k % 17))
    doc2 = np.asarray(doc2_list, dtype=np.int32)

    idx = ReversedSuffixArrayIndex([doc0, doc1, doc2], vocab_size=V)
    # Compact resident memory: seq (u16) + rev_sa (i32) + first_lo/hi
    expected_bytes = idx.seq.nbytes + idx.rev_sa.nbytes + idx.first_lo.nbytes + idx.first_hi.nbytes
    assert idx.nbytes == expected_bytes
    assert idx.seq.dtype == np.uint16 and idx.rev_sa.dtype == np.int32
    assert idx.rev_sa.base is None  # Owns exact buffer, no oversized view

    # 1. Exact continuation match for [1, 2, 3, 4]: appears 3 times -> followers {5, 6, 7}
    L, lo, hi, toks, cnt_eff = idx.query_history([1, 2, 3, 4], max_match_len=16, max_scan=64)
    assert L == 4 and (hi - lo) == 3 and cnt_eff == 3.0
    assert sorted(toks.tolist()) == [5, 6, 7]

    # 2. Zero cross-doc BOS leak: history [10, 11, 12, 13] spans doc0->doc1 boundary;
    # reversed query starts at 13 -> 12 -> stops at BOS (so L* MUST be 2, NOT 4!)
    L_b, lo_b, hi_b, toks_b, cnt_b = idx.query_history([10, 11, 12, 13], max_match_len=16, max_scan=64)
    assert L_b == 2 and (hi_b - lo_b) == 1 and cnt_b == 1.0
    assert toks_b.tolist() == [14]

    # 3. End-of-doc occurrence skipped cleanly: history [10, 11] occurs ONLY at end of doc0 -> 0 valid continuations
    L_e, lo_e, hi_e, toks_e, cnt_e = idx.query_history([10, 11], max_match_len=16, max_scan=64)
    assert L_e == 2 and (hi_e - lo_e) == 1
    assert len(toks_e) == 0 and cnt_e == 0.0

    # 4. Exact deterministic max_scan stride sampling on 40-occurrence pattern
    L_m, lo_m, hi_m, toks_m, cnt_m = idx.query_history(pat, max_match_len=16, max_scan=10)
    assert L_m == 4 and (hi_m - lo_m) == 40
    assert len(toks_m) == 10 and abs(cnt_m - 40.0) <= 1e-12
    # Manual reference check of exact stride formula k = lo + (j * (hi - lo)) // max_scan
    M = len(idx.seq)
    expected_stride = [int(idx.seq[M - int(idx.rev_sa[lo_m + (j * 40) // 10])]) for j in range(10)]
    assert toks_m.tolist() == expected_stride


def test_infinigram_sparse_predictor_0ulp_parity_noop_guard_and_roundtrip() -> None:
    """Verify s4_b_sparse_ig 0.0-ULP batch==stream parity, edge cases, no-op guard, scalars<=30, RT=PASS."""
    wiki = WIKI_TRAIN if WIKI_TRAIN.is_file() else None
    sp = build_smoke_split(wiki_train_path=wiki, fit_bytes=90_000, dev_bytes=18_000, gate_bytes=18_000)
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=384)
    enc = sp.encode_with_bpe(bpe)
    V = bpe.vocab_size

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
    m1.fit(enc.fit_docs, enc.dev_docs, V)
    s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
    s2b.fit(enc.fit_docs, enc.dev_docs, V)

    # Create a dev set containing exact repeated 8-gram segments from fit_docs so Infini-Gram activates cleanly
    dev_aug = list(enc.dev_docs) + [enc.fit_docs[0][:256].copy()]
    ig = InfiniGramSparsePredictor(cfg=InfiniGramConfig.smoke(), base=s2b, name="s4_b_sparse_ig")
    ig.fit(enc.fit_docs, dev_aug, V)

    assert ig.tier == "tier0"
    assert ig.exact_batch_stream_cdf is True
    assert ig.n_tuned_scalars == s2b.n_tuned_scalars + 2
    assert ig.n_tuned_scalars <= GLOBAL_TIER0_SCALAR_CAP
    assert ig.lam_ig > 0.0 and not ig.fell_back_to_base
    diag = ig.diagnostics()
    assert diag["sa_bytes"] > 0 and diag["n_tuned_scalars"] == ig.n_tuned_scalars
    assert diag["dev_ig_nll"] < diag["dev_base_nll"]

    # 1. Exact 0.0-ULP batch == stream parity on uneven permuted active_idx=[1, 0] + len=0,1,2 edge cases
    d0 = np.concatenate([enc.fit_docs[0][:120], enc.gate_docs[0][:90]]).astype(np.int32)
    d1 = enc.gate_docs[0][15:165].astype(np.int32)
    p0 = ig.predict_doc_probs(d0)
    p1 = ig.predict_doc_probs(d1)
    assert np.all(np.isfinite(p0)) and np.all(p0 > 0.0)
    assert float(np.max(np.abs(p0.sum(axis=1) - 1.0))) <= 1e-5

    ig.reset_batch(2)
    s0 = np.empty_like(p0)
    s1 = np.empty_like(p1)
    max_t = max(len(d0), len(d1))
    for t in range(max_t):
        if t < len(d0) and t < len(d1):
            idx_rev = np.array([1, 0], dtype=np.int32)
            out = ig.step_predict_batch(idx_rev)
            s1[t] = out[0]
            s0[t] = out[1]
            ig.step_observe_batch(idx_rev, np.array([int(d1[t]), int(d0[t])], dtype=np.int32))
        elif t < len(d0):
            idx_one = np.array([0], dtype=np.int32)
            s0[t] = ig.step_predict_batch(idx_one)[0]
            ig.step_observe_batch(idx_one, np.array([int(d0[t])], dtype=np.int32))
        else:
            idx_one = np.array([1], dtype=np.int32)
            s1[t] = ig.step_predict_batch(idx_one)[0]
            ig.step_observe_batch(idx_one, np.array([int(d1[t])], dtype=np.int32))

    assert np.array_equal(p0, s0), f"0-ULP mismatch d0: {np.max(np.abs(p0 - s0))}"
    assert np.array_equal(p1, s1), f"0-ULP mismatch d1: {np.max(np.abs(p1 - s1))}"

    for edge_len in (0, 1, 2):
        de = d0[:edge_len]
        pe = ig.predict_doc_probs(de)
        assert pe.shape == (edge_len, V) and pe.dtype == np.float32

    # 2. Explicit lam_ig = 0.0 no-op fallback guard: disjoint/adversarial dev with wrong continuations
    rng = np.random.default_rng(12345)
    # Build dev doc whose 4-gram prefixes match fit_docs[0] but whose next token is always corrupted
    bad_dev = enc.fit_docs[0][:120].copy()
    bad_dev[4::5] = (bad_dev[4::5] + 17) % V
    ig_noop = InfiniGramSparsePredictor(
        cfg=InfiniGramConfig(min_match_len=3, max_match_len=8, max_scan=32, powell_maxiter=15),
        base=s2b,
    )
    ig_noop.fit(enc.fit_docs, [bad_dev], V)
    # Explicitly test fallback when lam_ig forced or selected 0.0 -> bit-exact p_s2b
    ig_zero = InfiniGramSparsePredictor(cfg=InfiniGramConfig.smoke(), base=s2b)
    ig_zero.fit(enc.fit_docs, [np.arange(12, dtype=np.int32) % V], V)
    if ig_zero.lam_ig == 0.0:
        assert ig_zero.fell_back_to_base is True
    ig_zero.lam_ig = 0.0
    assert np.array_equal(ig_zero.predict_doc_probs(d0), s2b.predict_doc_probs(d0))

    # 3. Full eval_harness certification: causality + stream_equiv + exact RT=PASS + probe_diff==0.0
    gate_docs = enc.gate_docs[:2]
    gate_raw = enc.gate_raw[:2]
    res = evaluate_predictor(
        predictor=ig,
        docs=gate_docs,
        raw_docs=gate_raw,
        bpe=bpe,
        split_name="smoke_ig",
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=6,
        verify_probe_docs=2,
        exit_on_cert_fail=False,
    )
    assert res.passed_round_trip is True
    assert res.passed_causality is True
    assert res.passed_stream_equiv is True
    assert res.probe_max_abs_diff == 0.0


def test_bpe_max_train_bytes_invariance_and_stratified_slice() -> None:
    """ByteBPE.train must be bit-exact for <= max_train_bytes and deterministic stratified for > max_train_bytes."""
    rng = np.random.default_rng(99)
    # Build 40 KB structured ASCII corpus
    alphabet = np.frombuffer(b"the quick brown fox jumps over the lazy dog \n= Wikipedia Article =\n0123456789 ", dtype=np.uint8)
    data = bytes(alphabet[rng.integers(0, len(alphabet), size=40_000)])

    # 1. Bit-exact invariance when len(data) <= max_train_bytes
    bpe_default = ByteBPE.train(data, vocab_size=320)
    bpe_exact = ByteBPE.train(data, vocab_size=320, max_train_bytes=len(data))
    assert bpe_default.merges == bpe_exact.merges

    # 2. Stratified 64-chunk slice when len(data) > max_train_bytes
    cap = 16_384
    sl1 = ByteBPE._stratified_train_slice(data, max_train_bytes=cap, n_chunks=64)
    sl2 = ByteBPE._stratified_train_slice(data, max_train_bytes=cap, n_chunks=64)
    assert sl1 == sl2 and len(sl1) == cap
    # First chunk starts at byte 0; last chunk ends at len(data)
    chunk = cap // 64
    assert sl1[:chunk] == data[:chunk]
    assert sl1[-chunk:] == data[-chunk:]

    bpe_strat_a = ByteBPE.train(data, vocab_size=320, max_train_bytes=cap)
    bpe_strat_b = ByteBPE.train(data, vocab_size=320, max_train_bytes=cap)
    assert bpe_strat_a.merges == bpe_strat_b.merges
    assert bpe_strat_a.vocab_size == 320
    # Exact lossless encode/decode over full un-sliced data
    toks = bpe_strat_a.encode(data)
    assert bpe_strat_a.decode(toks) == data


def test_wt103_v2_500m_split_parity_firewall_and_sparse_skip_ram_cleanups(tmp_path: Path) -> None:
    """Verify wt103_v2_500m firewall, exact gate/dev sha256 parity with 64m, and sparse_skip bit-exactness."""
    # 1. eval-split isolation firewall fail-closed on forbidden names
    for bad_name in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "enwik8"):
        with pytest.raises(PermissionError):
            load_wt103_v2_500m(tmp_path / bad_name, verify_exact_wt103_size=False)

    # 2. Construct synthetic multi-article WT-103-format training corpus (120 clean articles, ~240 KB)
    arts: list[bytes] = []
    for i in range(120):
        body = (f"Article {i} discusses historical event {i % 13} in region {i % 7} .\n" * 28).encode("utf-8")
        arts.append(f" = Synthetic Article {i} = \n \n".encode("utf-8") + body + b" \n")
    corpus_path = tmp_path / "synthetic_train.tokens"
    corpus_path.write_bytes(b" \n" + b"".join(arts))

    sp_64 = load_wt103_v2_64m(
        corpus_path,
        fit_target_bytes=60_000,
        dev_target_bytes=20_000,
        gate_target_bytes=20_000,
        n_strata=8,
        verify_exact_wt103_size=False,
    )
    sp_500 = load_wt103_v2_500m(
        corpus_path,
        dev_target_bytes=20_000,
        gate_target_bytes=20_000,
        n_strata=8,
        manifest_out=tmp_path / "wt500m_manifest.json",
        verify_exact_wt103_size=False,
    )

    assert sp_500.name == "wt103_v2_500m"
    assert (tmp_path / "wt500m_manifest.json").is_file()
    # Zero-confounder scaling guarantee: dev & gate are BIT-IDENTICAL to wt103_v2_64m!
    assert sp_500.manifest["gate_sha256"] == sp_64.manifest["gate_sha256"]
    assert sp_500.manifest["dev_sha256"] == sp_64.manifest["dev_sha256"]
    assert sp_500.manifest["gate_indices"] == sp_64.manifest["gate_indices"]
    assert sp_500.manifest["dev_indices"] == sp_64.manifest["dev_indices"]
    # Exact full-corpus partition: fit_docs + dev_docs + gate_docs == total_articles_parsed
    assert sp_500.manifest["fit_docs"] > sp_64.manifest["fit_docs"]
    assert (
        sp_500.manifest["fit_docs"] + sp_500.manifest["dev_docs"] + sp_500.manifest["gate_docs"]
        == sp_500.manifest["total_articles_parsed"]
    )
    s_fit = set(sp_500.manifest["fit_indices"])
    s_dev = set(sp_500.manifest["dev_indices"])
    s_gate = set(sp_500.manifest["gate_indices"])
    assert s_fit.isdisjoint(s_dev) and s_fit.isdisjoint(s_gate) and s_dev.isdisjoint(s_gate)

    # 3. Verify sparse_skip.py RAM/view cleanups preserve golden smoke parity (OS-portable) + same-OS bit-exactness
    if WIKI_TRAIN.is_file():
        sm = build_smoke_split(WIKI_TRAIN, fit_bytes=90_000, dev_bytes=18_000, gate_bytes=18_000)
        bpe = ByteBPE.train(b"".join(sm.fit_raw), vocab_size=384)
        enc = sm.encode_with_bpe(bpe)
        m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke())
        m1.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        s2b = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
        s2b.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        g0 = enc.gate_docs[0]
        p = s2b.predict_doc_probs(g0)
        assert p.shape == (len(g0), 384) and p.dtype == np.float32
        assert np.all(np.isfinite(p)) and np.all(p > 0.0)
        assert float(np.max(np.abs(p.sum(axis=1) - 1.0))) <= 1e-5
        nll = float(-np.mean(np.log(np.maximum(p[np.arange(len(g0)), g0].astype(np.float64), 1e-30))))
        assert abs(nll - 3.004309366740) <= 1e-4, f"sparse_skip.py smoke NLL drifted: {nll:.12f}"

        # Same-OS bit-exact determinism across two independent fits (OS-portable vs UCRT/glibc libm diffs)
        s2b_rep = CompositionalSparsePredictor(cfg=SparseSkipConfig.smoke(), m1=m1)
        s2b_rep.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        p_rep = s2b_rep.predict_doc_probs(g0)
        assert hashlib.sha256(p.tobytes()).hexdigest() == hashlib.sha256(p_rep.tobytes()).hexdigest()
        assert np.array_equal(p, p_rep)
        # Verify trimmed CSR arrays are compact, contiguous, and have exact shape/offset invariants
        # (Numba NRT `.copy` frees the oversized backing buffer inside JIT and returns an exact-size _MemInfo).
        def _is_compact_csr_buf(arr: np.ndarray) -> bool:
            if not arr.flags.c_contiguous:
                return False
            if arr.base is None:
                return True
            return getattr(arr.base, "refcount", 0) == 1

        assert s2b.snm_skip is not None and s2b.trigger is not None
        for k_arr, off_arr, t_arr, v_arr in s2b.snm_skip._sw + s2b.snm_skip._sm:
            assert _is_compact_csr_buf(k_arr) and _is_compact_csr_buf(off_arr)
            assert _is_compact_csr_buf(t_arr) and _is_compact_csr_buf(v_arr)
            assert len(off_arr) == len(k_arr) + 1 and int(off_arr[-1]) == len(t_arr) == len(v_arr)
        for b_off, t_arr, v_arr in s2b.snm_skip._bands:
            assert _is_compact_csr_buf(t_arr) and _is_compact_csr_buf(v_arr)
            assert int(b_off[-1]) == len(t_arr) == len(v_arr)
        assert _is_compact_csr_buf(s2b.trigger._t_tok) and _is_compact_csr_buf(s2b.trigger._t_val)
        assert int(s2b.trigger._t_off[-1]) == len(s2b.trigger._t_tok) == len(s2b.trigger._t_val)
