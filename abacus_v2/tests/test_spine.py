"""Local unit tests and 1 MB throughput benchmarks for Abacus v2 Step 0 spine.

STRICT eval-split isolation: Never touches validation or test splits; reads only training slices
(wiki.train.tokens prefix <= 2 MB and m4-bundle.tgz fresh metadata when present).
"""

from __future__ import annotations

import collections
import math
import time
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.coder import (
    CDF_TOTAL,
    CERT_FAIL_EXIT_CODE,
    CertificationError,
    RangeDecoder,
    RangeEncoder,
    certify_round_trip,
    decode_archive,
    pack_archive,
    probs_to_cdf,
)
from abacus_v2.data_prep import (
    assert_no_spliced_headings,
    assert_training_path_only,
    build_smoke_split,
    count_spliced_headings,
    load_m4_split,
    split_articles_clean,
)
from abacus_v2.eval_harness import (
    CausalityError,
    evaluate_predictor,
    paired_block_se,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.kn5 import KN5Predictor

ABACUS_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
WIKI_TRAIN = ABACUS_DATA_DIR / "wikitext103" / "wiki.train.tokens"
M4_BUNDLE = ABACUS_DATA_DIR / "teacher" / "m4-bundle.tgz"


# ---------------------------------------------------------------------------
# Reference pure-Python BPE for exact bit-for-bit differential verification
# ---------------------------------------------------------------------------
def _ref_bpe_train(data: bytes, vocab_size: int) -> list[tuple[int, int]]:
    seq = list(data)
    merges: list[tuple[int, int]] = []
    for step in range(vocab_size - 256):
        if len(seq) < 2:
            break
        counts = collections.Counter(zip(seq, seq[1:]))
        best_pair = None
        best_key = None
        for (a, b), c in counts.items():
            if c < 2:
                continue
            key = (-c, a, b)
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        new_id = 256 + step
        merges.append((a, b))
        nxt = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                nxt.append(new_id)
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        seq = nxt
    return merges


def _ref_bpe_encode(data: bytes, merges: list[tuple[int, int]]) -> list[int]:
    seq = list(data)
    for step, (a, b) in enumerate(merges):
        new_id = 256 + step
        nxt = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                nxt.append(new_id)
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        seq = nxt
    return seq


# ---------------------------------------------------------------------------
# 1. ByteBPE tests
# ---------------------------------------------------------------------------
def test_bpe_matches_reference_exact_including_self_pairs_and_ties() -> None:
    samples = [
        b"aaaaaaaabbbbababaaabbbbaaa",
        b"ab cd ab cd ab cd ef gh ef gh",
        b" = Title = \n \n The <unk> \xc2\xa3 10 @,@ 000 \xe6\x88\xa6\xe5\xa0\xb4 .\n" * 8,
        bytes(range(256)) + b"\x00\x00\x00\xff\xff\xff\xff" * 5,
    ]
    for raw in samples:
        bpe = ByteBPE.train(raw, vocab_size=290)
        ref_merges = _ref_bpe_train(raw, vocab_size=290)
        assert bpe.merges == ref_merges
        assert bpe.vocab_size == 256 + len(ref_merges)

        enc = bpe.encode(raw)
        ref_enc = _ref_bpe_encode(raw, ref_merges)
        assert enc.dtype == np.int32
        assert enc.tolist() == ref_enc
        assert bpe.decode(enc) == raw

    # Cross-encode unseen binary / UTF-8 / XML / <unk> verbatim with zero OOVs
    bpe = ByteBPE.train(samples[2], vocab_size=300)
    tricky = b"<page><title>Test &amp; <unk></title>\n\x00\x01\xff  \t\r\n\xf0\x9f\x9a\x80</page>"
    toks = bpe.encode(tricky)
    assert int(toks.min()) >= 0 and int(toks.max()) < bpe.vocab_size
    assert bpe.decode(toks) == tricky
    assert int(bpe.token_byte_lengths()[toks].sum()) == len(tricky)


def test_bpe_save_load_roundtrip(tmp_path: Path) -> None:
    raw = b"the quick brown fox jumps over the lazy dog \n" * 40
    bpe = ByteBPE.train(raw, vocab_size=300)
    out = tmp_path / "bpe.json"
    bpe.save(out)
    loaded = ByteBPE.load(out)
    assert loaded.merges == bpe.merges
    assert loaded.vocab == bpe.vocab
    assert np.array_equal(loaded.encode(raw), bpe.encode(raw))


# ---------------------------------------------------------------------------
# 2. Range coder & probs_to_cdf tests
# ---------------------------------------------------------------------------
def _ref_probs_to_cdf_1d(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64).copy()
    p[~np.isfinite(p) | (p < 0.0)] = 0.0
    v = len(p)
    s = p.sum()
    if s <= 0.0:
        p = np.full(v, 1.0 / v, dtype=np.float64)
    else:
        p = p / s
    rem = CDF_TOTAL - v
    counts = 1 + np.floor(p * rem).astype(np.int64)
    leftover = CDF_TOTAL - int(counts.sum())
    counts[int(np.argmax(p))] += leftover
    cdf = np.empty(v + 1, dtype=np.int32)
    cdf[0] = 0
    cdf[1:] = np.cumsum(counts, dtype=np.int64).astype(np.int32)
    return cdf


def test_probs_to_cdf_exact_and_edge_cases() -> None:
    rng = np.random.default_rng(42)
    # Normal + degenerate + NaN + negative + tie cases
    cases = [
        rng.dirichlet(np.ones(512)).astype(np.float32),
        np.zeros(256, dtype=np.float32),
        np.array([np.nan, -1.0, np.inf, 0.0, 2.0, 2.0], dtype=np.float32),
        np.array([1.0] + [0.0] * 16383, dtype=np.float32),
        np.full(16384, 1.0 / 16384.0, dtype=np.float32),
    ]
    for arr in cases:
        cdf = probs_to_cdf(arr)
        ref = _ref_probs_to_cdf_1d(arr)
        assert cdf.dtype == np.int32
        assert cdf[0] == 0 and cdf[-1] == CDF_TOTAL
        assert np.all(np.diff(cdf) >= 1)
        assert np.array_equal(cdf, ref)

    # 2D batch matches 1D row-by-row
    batch = rng.dirichlet(np.full(128, 0.3), size=16).astype(np.float32)
    c2 = probs_to_cdf(batch)
    for i in range(16):
        assert np.array_equal(c2[i], probs_to_cdf(batch[i]))


def test_range_coder_stress_and_carry_cascades() -> None:
    rng = np.random.default_rng(12345)
    # Stress V=2, V=256, V=16384 including ultra-peaked (carry cascade) & ultra-rare symbols
    for v, n_sym in [(2, 4000), (256, 3000), (16384, 1000)]:
        logits = rng.standard_normal((n_sym, v)).astype(np.float64) * 3.0
        # Inject extreme peaked rows that push low near 0xFF..FF boundaries
        logits[:50, :] = -30.0
        logits[:50, -1] = 30.0
        logits[50:100, :] = -30.0
        logits[50:100, 0] = 30.0
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        cdfs = probs_to_cdf(probs.astype(np.float32))

        # Mix of high-prob, rare (count==1), and random symbols
        syms = rng.integers(0, v, size=n_sym, dtype=np.int32)
        syms[:50] = v - 1  # forces repeated upper-interval additions -> carry cascades!
        syms[50:100] = 0

        enc = RangeEncoder()
        enc.encode_batch(syms, cdfs)
        payload = enc.finish()

        # Verify bit-identical single-symbol encode matches batch encode
        enc1 = RangeEncoder()
        for i in range(n_sym):
            enc1.encode_symbol(int(syms[i]), cdfs[i])
        assert enc1.finish() == payload

        # Decode via batch and single-symbol
        dec = RangeDecoder(payload)
        got = dec.decode_batch(cdfs)
        assert np.array_equal(got, syms)

        dec1 = RangeDecoder(payload)
        got1 = np.array([dec1.decode_symbol(cdfs[i]) for i in range(n_sym)], dtype=np.int32)
        assert np.array_equal(got1, syms)

        # Compression efficiency: payload must match ideal CDF entropy within ~8 bytes flush overhead
        ideal_bits = -np.sum(np.log2((cdfs[np.arange(n_sym), syms + 1] - cdfs[np.arange(n_sym), syms]) / CDF_TOTAL))
        assert len(payload) <= math.ceil(ideal_bits / 8.0) + 12


def test_certify_round_trip_fail_closed_on_corruption_and_nondeterminism() -> None:
    split = build_smoke_split(WIKI_TRAIN if WIKI_TRAIN.exists() else None, fit_bytes=30_000, dev_bytes=8_000, gate_bytes=8_000)
    bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=320)
    enc = split.encode_with_bpe(bpe)
    kn5 = KN5Predictor()
    kn5.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)

    cert = certify_round_trip(enc.gate_docs, enc.gate_raw, kn5, bpe, return_archive=True)
    assert cert.passed
    assert cert.archive_bytes is not None

    # Corrupt 1 byte inside compressed stream -> decoded docs MUST NOT match original
    corrupted = bytearray(cert.archive_bytes)
    mid = cert.header_bytes + len(corrupted[cert.header_bytes:]) // 2
    corrupted[mid] ^= 0x01
    decoded_bad = decode_archive(bytes(corrupted), kn5)
    assert any(not np.array_equal(a, b) for a, b in zip(decoded_bad, enc.gate_docs))

    # Corrupt magic header -> CertificationError (exit code 70)
    bad_magic = b"XXXX" + cert.archive_bytes[4:]
    with pytest.raises(CertificationError) as exc_info:
        decode_archive(bad_magic, kn5)
    assert exc_info.value.exit_code == CERT_FAIL_EXIT_CODE

    # Non-deterministic predictor that drifts on decode pass -> fail-closed CertificationError!
    class DriftingPredictor(KN5Predictor):
        def __init__(self, base: KN5Predictor) -> None:
            super().__init__()
            self._base = base
            self._calls = 0

        def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
            return self._base.predict_doc_probs(doc_tokens)

        def reset_batch(self, batch_size: int) -> None:
            self._calls += 1
            self._base.reset_batch(batch_size)

        def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
            p = self._base.step_predict_batch(active_idx)
            if self._calls >= 2:
                # Perturb decode pass slightly to simulate 1-ULP / nondeterministic desync
                p = p.copy()
                p[:, 0] += 0.05
                p /= p.sum(axis=1, keepdims=True)
            return p

        def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
            self._base.step_observe_batch(active_idx, tokens)

    drifter = DriftingPredictor(kn5)
    with pytest.raises(CertificationError) as exc_info:
        certify_round_trip(enc.gate_docs, enc.gate_raw, drifter, bpe, verify_probe_docs=0)
    assert exc_info.value.exit_code == CERT_FAIL_EXIT_CODE

    # Unnormalized or NaN/negative probability emitted ONLY on docs[1] -> fail-closed exit 70!
    assert len(enc.gate_docs) >= 2

    class BadProbsDoc1Predictor(KN5Predictor):
        def __init__(self, base: KN5Predictor, mode: str) -> None:
            super().__init__()
            self._base = base
            self._mode = mode

        def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
            return self._base.predict_doc_probs(doc_tokens)

        def reset_batch(self, batch_size: int) -> None:
            self._base.reset_batch(batch_size)

        def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
            p = self._base.step_predict_batch(active_idx).copy()
            for j, doc_id in enumerate(active_idx.tolist()):
                if doc_id == 1:
                    if self._mode == "unnormalized":
                        p[j] *= 2.0  # sum == 2.0 != 1.0
                    elif self._mode == "negative":
                        p[j, 0] = -0.01
                    elif self._mode == "nan":
                        p[j, 0] = np.nan
            return p

        def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
            self._base.step_observe_batch(active_idx, tokens)

    for mode in ("unnormalized", "negative", "nan"):
        bad_pred = BadProbsDoc1Predictor(kn5, mode)
        with pytest.raises(CertificationError) as exc_info:
            certify_round_trip(enc.gate_docs, enc.gate_raw, bad_pred, bpe, verify_probe_docs=0)
        assert exc_info.value.exit_code == CERT_FAIL_EXIT_CODE


# ---------------------------------------------------------------------------
# 3. Clean data prep, eval-split isolation guard & M4 prompt mask verification
# ---------------------------------------------------------------------------
def test_data_prep_firewall_and_spliced_heading_detection() -> None:
    for forbidden in [
        "wiki.valid.tokens",
        "wiki.test.tokens",
        "wt103.trainvalid",
        "wt103.traintest",
        "validation-00000-of-00001.parquet",
        "test-00000-of-00001.parquet",
        "enwik8",
        "shakespeare/valid.txt",
        "enwik8/part.bin",
    ]:
        with pytest.raises(PermissionError):
            assert_training_path_only(forbidden)

    # Spliced heading detector catches sample_across.py:74-75 corruption
    good = [b" = Alpha = \n \n Hello world .\n \n = = Sub = = \n \n More text .\n"]
    assert count_spliced_headings(good) == 0
    assert_no_spliced_headings(good)

    bad = [b" = Alpha = \n \n Cut mid sentence = Beta = \n \n Next article .\n"]
    assert count_spliced_headings(bad) == 1
    with pytest.raises(AssertionError):
        assert_no_spliced_headings(bad)

    # Verify clean article splitting on real wiki.train.tokens prefix
    if WIKI_TRAIN.exists():
        split = build_smoke_split(WIKI_TRAIN, fit_bytes=200_000, dev_bytes=40_000, gate_bytes=40_000)
        assert_no_spliced_headings(split.fit_raw)
        assert_no_spliced_headings(split.dev_raw)
        assert_no_spliced_headings(split.gate_raw)
        # Disjointness
        assert set(split.fit_raw).isdisjoint(split.dev_raw)
        assert set(split.fit_raw).isdisjoint(split.gate_raw)
        assert set(split.dev_raw).isdisjoint(split.gate_raw)


def test_m4_prompt_mask_matches_m4_analyze_canonical_baseline() -> None:
    if not M4_BUNDLE.exists():
        pytest.skip("m4-bundle.tgz not present locally")
    m4 = load_m4_split(M4_BUNDLE, size="16m")
    assert m4.m4_meta is not None
    assert m4.m4_meta.n_streams == 440
    assert m4.m4_meta.fresh_bytes == 8_013_470
    # Canonical m4_analyze.py non-prompt bytes & teacher baseline (0.86811)
    assert m4.m4_meta.canonical_nonprompt_bytes == 7_997_157
    assert abs(m4.m4_meta.canonical_teacher_nats_per_byte - 0.868109) < 1e-5
    # Raw token non-prompt bytes & baseline (contract )
    assert m4.m4_meta.raw_nonprompt_bytes == 8_001_513
    assert abs(m4.m4_meta.raw_teacher_nats_per_byte - 0.867933) < 1e-5
    # Disjoint fit vs dev streams
    assert len(m4.fit_raw) > 100 and len(m4.dev_raw) > 10
    assert sum(len(d) for d in m4.fit_raw) + sum(len(d) for d in m4.dev_raw) == 16_014_071


# ---------------------------------------------------------------------------
# 4. KN-5 normalization, causality, leak detection & full eval harness
# ---------------------------------------------------------------------------
def test_kn5_normalization_causality_and_eval_harness(tmp_path: Path) -> None:
    split = build_smoke_split(WIKI_TRAIN if WIKI_TRAIN.exists() else None, fit_bytes=120_000, dev_bytes=24_000, gate_bytes=24_000)
    bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=512)
    enc = split.encode_with_bpe(bpe)

    kn5 = KN5Predictor()
    kn5.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)

    # Normalization check: every row sums to 1.0 and every token prob > 0
    probs = kn5.predict_doc_probs(enc.gate_docs[0])
    assert probs.dtype == np.float32
    assert probs.shape == (len(enc.gate_docs[0]), bpe.vocab_size)
    assert float(probs.min()) > 0.0
    assert np.allclose(probs.astype(np.float64).sum(axis=1), 1.0, atol=1e-6)

    # Backoff API: predict_batch_probs_from_histories matches predict_doc_probs
    h = np.array([[-1, -1, -1, -1], [-1, -1, -1, int(enc.gate_docs[0][0])]], dtype=np.int32)
    ph = kn5.predict_batch_probs_from_histories(h)
    assert np.array_equal(ph, probs[:2])

    # Scalar target probability lookup matches dense probability table
    targets = enc.gate_docs[0][:2]
    pt = kn5.predict_target_probs_from_histories(h, targets)
    assert np.allclose(pt, [probs[0, targets[0]], probs[1, targets[1]]], atol=1e-6)

    # Full evaluate_predictor: causality + stream equiv + round-trip + .f32 dump
    dump_file = tmp_path / "kn5_smoke.f32"
    res = evaluate_predictor(
        kn5,
        enc.gate_docs,
        enc.gate_raw,
        bpe,
        split_name="smoke",
        dump_path=dump_file,
    )
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    assert dump_file.exists()
    dump_arr = np.fromfile(dump_file, dtype="<f4")
    assert len(dump_arr) == res.total_bytes
    assert abs(float(dump_arr.mean()) - res.cdf_nats_per_byte) < 1e-5
    assert abs(res.cdf_nats_per_byte - res.model_nats_per_byte) < 1e-3
    # Coded length must be very close to bitstream CDF NLL (tiny header + flush overhead)
    assert res.certified_nats_per_byte >= res.cdf_nats_per_byte - 1e-4
    assert res.certified_nats_per_byte < res.cdf_nats_per_byte + 0.02

    # Paired SE against a shifted baseline dump detects improvement cleanly
    worse = dump_arr + np.float32(0.10)
    se_res = paired_block_se(worse, dump_arr)
    assert abs(se_res["mean_diff_a_minus_b"] - 0.10) < 1e-4

    # Verify causality check catches a leaky predictor (off-by-one leak of w_t!)
    class LeakyPredictor(KN5Predictor):
        def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
            p = super().predict_doc_probs(doc_tokens).copy()
            if len(doc_tokens) > 5:
                # Leak w_5 into row 5
                p[5, int(doc_tokens[5])] += 1e-3
                p[5] /= p[5].sum()
            return p

    leaky = LeakyPredictor()
    leaky.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    with pytest.raises(CausalityError):
        verify_causality(leaky, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=len(enc.gate_docs[0]))


# ---------------------------------------------------------------------------
# 5. 1 MB local throughput benchmark (BPE train/encode + KN-5 fit/eval + coder)
# ---------------------------------------------------------------------------
def test_1mb_throughput_benchmark() -> None:
    if WIKI_TRAIN.exists():
        with WIKI_TRAIN.open("rb") as f:
            raw_1mb = f.read(1_048_576)
        docs = split_articles_clean(raw_1mb, require_blank_before=True)
        if len(docs) > 3:
            docs = docs[:-1]  # drop truncated tail article
        fit_raw = docs[:-2]
        gate_raw = docs[-2:]
    else:
        split = build_smoke_split(None, fit_bytes=900_000, dev_bytes=100_000, gate_bytes=100_000)
        fit_raw, gate_raw = split.fit_raw, split.gate_raw

    fit_bytes = b"".join(fit_raw)
    gate_bytes = b"".join(gate_raw)

    t0 = time.perf_counter()
    bpe = ByteBPE.train(fit_bytes, vocab_size=2048)
    t_bpe_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    fit_docs = bpe.encode_docs(fit_raw)
    gate_docs = bpe.encode_docs(gate_raw)
    t_bpe_enc = time.perf_counter() - t0

    # Assert exact losslessness
    for r, d in zip(gate_raw, gate_docs):
        assert bpe.decode(d) == r

    t0 = time.perf_counter()
    kn5 = KN5Predictor()
    kn5.fit(fit_docs, [], bpe.vocab_size)
    t_kn5_fit = time.perf_counter() - t0

    cert = certify_round_trip(gate_docs, gate_raw, kn5, bpe)
    assert cert.passed

    # Sanity speed budgets (very generous for cold JIT, tight enough to catch Python fallback regressions)
    assert t_bpe_train < 30.0
    assert t_bpe_enc < 10.0
    assert t_kn5_fit < 10.0
    print(
        f"\n[1MB BENCH] fit={len(fit_bytes):,}B gate={len(gate_bytes):,}B V={bpe.vocab_size}: "
        f"bpe_train={t_bpe_train:.2f}s bpe_enc={t_bpe_enc:.2f}s kn5_fit={t_kn5_fit:.2f}s "
        f"cert_enc={cert.encode_secs:.2f}s cert_dec={cert.decode_secs:.2f}s "
        f"bpb={cert.bits_per_byte:.4f} nats/B={cert.nats_per_byte:.4f}"
    )
