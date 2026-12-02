"""Unified Abacus v2 Predictor protocol, causality verification, and evaluation harness.

Provides:
- `Predictor`: shared Protocol implemented by KN-5, DA-SAN (1A/1B), and Transformer controls.
- `verify_causality`: randomized prefix-perturbation check asserting bit-identical CDFs/probs.
- `verify_batch_stream_equiv`: checks `predict_doc_probs` vs `step_predict_batch` (plus multi-doc
  slot isolation so uneven-length batching cannot leak state across docs).
- `compute_m4_excess`: exact `m4_analyze.py` unit-masked excess over the 440 M4 streams
  (7,997,157 canonical non-prompt bytes, 0.86811 teacher baseline) + 2000-resample bootstrap SE.
- `paired_block_se`: paired block / document standard errors comparing two `.f32` per-byte dumps.
- `evaluate_predictor`: end-to-end causality + stream-equiv + fail-closed round-trip certification
  + `.f32` per-byte dump + M4/WT-103 summary metrics.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from .bpe import ByteBPE
from .coder import (
    CERT_FAIL_EXIT_CODE,
    CertResult,
    CertificationError,
    certify_round_trip,
    probs_to_cdf,
)
from .data_prep import M4EvalMeta


class CausalityError(AssertionError):
    """Raised when mutating token w_t or future tokens alters prediction at position <= t."""


@runtime_checkable
class Predictor(Protocol):
    name: str
    tier: str  # "tier0" | "tier1" | "baseline_nn"

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None: ...

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """float32 (len(doc_tokens), V); row t is P(w_t | w_0..w_{t-1})."""
        ...

    def reset_batch(self, batch_size: int) -> None: ...

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """float32 (len(active_idx), V); predicts next token w_t for each active doc."""
        ...

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        """Observes newly decoded token w_t for each active doc."""
        ...


@dataclass
class EvalResult:
    name: str
    tier: str
    split_name: str
    passed_round_trip: bool
    passed_causality: bool
    passed_stream_equiv: bool
    n_docs: int
    total_tokens: int
    total_bytes: int
    total_whitespace_tokens: int
    header_bytes: int
    stream_bytes: int
    compressed_bytes: int
    bits_per_byte: float
    certified_nats_per_byte: float
    model_nats_per_byte: float
    cdf_nats_per_byte: float
    bpe_token_ppl: float
    whitespace_token_ppl: float
    encode_secs: float
    decode_secs: float
    archive_sha256: str
    probe_max_abs_diff: float
    dump_path: str | None = None
    m4_excess: dict[str, Any] | None = None
    paired_vs_baseline: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_causality(
    predictor: Predictor,
    doc_tokens: np.ndarray,
    *,
    vocab_size: int | None = None,
    n_probes: int = 32,
    seed: int = 0,
    max_doc_len: int = 512,
) -> dict[str, Any]:
    """Mutate doc_tokens[t:] at random t and assert bit-identical predictions at rows 0..t.

    Row t predicts w_t from w_0..w_{t-1}, so mutating w_t (ensuring mut[t] != orig[t]) and all
    subsequent tokens must leave rows 0..t bit-for-bit identical. Also verifies row 0 under
    full-sequence mutation.
    """
    toks = np.asarray(doc_tokens, dtype=np.int32)
    if max_doc_len > 0 and len(toks) > max_doc_len:
        toks = toks[:max_doc_len]
    t_len = len(toks)
    if t_len == 0:
        raise ValueError("Cannot verify causality on empty doc_tokens")

    orig = np.asarray(predictor.predict_doc_probs(toks), dtype=np.float32)
    if orig.ndim != 2 or orig.shape[0] != t_len:
        raise CausalityError(
            f"predict_doc_probs returned shape {orig.shape}, expected ({t_len}, V)"
        )
    v = int(orig.shape[1]) if vocab_size is None else int(vocab_size)
    if orig.shape[1] != v:
        raise CausalityError(f"predict_doc_probs vocab dim {orig.shape[1]} != {v}")
    if not np.all(np.isfinite(orig)):
        raise CausalityError("predict_doc_probs produced non-finite values")
    if float(orig.min()) < 0.0:
        raise CausalityError(f"predict_doc_probs produced negative probability {float(orig.min())}")
    row_sums = orig.astype(np.float64).sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3, rtol=0.0):
        bad = int(np.argmax(np.abs(row_sums - 1.0)))
        raise CausalityError(
            f"predict_doc_probs row {bad} sums to {row_sums[bad]:.6f} (expected 1.0)"
        )

    rng = np.random.default_rng(seed)

    # Probe t = 0: mutating the entire sequence must not change row 0
    mut0 = rng.integers(0, v, size=t_len, dtype=np.int32)
    if v > 1 and mut0[0] == toks[0]:
        mut0[0] = (int(toks[0]) + 1) % v
    pred0 = np.asarray(predictor.predict_doc_probs(mut0), dtype=np.float32)
    if not np.array_equal(orig[:1], pred0[:1]):
        diff = float(np.max(np.abs(orig[:1].astype(np.float64) - pred0[:1].astype(np.float64))))
        raise CausalityError(f"Causality leak at t=0: row 0 changed (max_abs_diff={diff:.3e})")

    if t_len == 1:
        return {"passed": True, "n_probes": 1, "doc_len": t_len}

    # Choose probe positions in [1, t_len - 1], always including boundaries t=1 and t=t_len-1
    candidates = np.arange(1, t_len, dtype=np.int32)
    k = min(int(n_probes), len(candidates))
    probes_set = {1, t_len - 1}
    if k > len(probes_set):
        rem = [int(x) for x in candidates if int(x) not in probes_set]
        chosen = rng.choice(rem, size=min(k - len(probes_set), len(rem)), replace=False)
        for c in chosen.tolist():
            probes_set.add(int(c))
    probes = sorted(probes_set)

    for t in probes:
        mut = toks.copy()
        suffix = rng.integers(0, v, size=t_len - t, dtype=np.int32)
        if v > 1 and suffix[0] == toks[t]:
            suffix[0] = (int(toks[t]) + 1) % v
        mut[t:] = suffix
        pred_mut = np.asarray(predictor.predict_doc_probs(mut), dtype=np.float32)
        if not np.array_equal(orig[: t + 1], pred_mut[: t + 1]):
            diffs = np.abs(orig[: t + 1].astype(np.float64) - pred_mut[: t + 1].astype(np.float64))
            bad_row = int(np.nonzero(diffs.max(axis=1) > 0)[0][0])
            max_d = float(diffs[bad_row].max())
            raise CausalityError(
                f"Causality leak when mutating w[{t}:]: row {bad_row} (<= {t}) changed "
                f"(max_abs_diff={max_d:.3e})"
            )

    return {"passed": True, "n_probes": len(probes) + 1, "doc_len": t_len}


def verify_batch_stream_equiv(
    predictor: Predictor,
    doc_tokens: np.ndarray,
    *,
    atol: float = 1e-5,
    strict_cdf: bool | None = None,
    max_doc_len: int = 256,
) -> dict[str, Any]:
    """Verify predict_doc_probs matches step_predict_batch (B=1 and uneven B=2 slot isolation).

    Per verifier guardrail : asserts np.allclose(..., atol=1e-5) everywhere, plus exact int32
    CDF equality on CPU (or when strict_cdf=True).
    """
    toks = np.asarray(doc_tokens, dtype=np.int32)
    if max_doc_len > 0 and len(toks) > max_doc_len:
        toks = toks[:max_doc_len]
    t_len = len(toks)
    if t_len == 0:
        raise ValueError("Cannot verify stream equivalence on empty doc_tokens")

    if strict_cdf is None:
        dev = str(getattr(predictor, "device", "cpu")).lower()
        strict_cdf = not dev.startswith("cuda")

    p_doc = np.asarray(predictor.predict_doc_probs(toks), dtype=np.float32)
    v = p_doc.shape[1]

    # Single-doc streaming (B=1)
    predictor.reset_batch(1)
    p_step = np.empty((t_len, v), dtype=np.float32)
    idx0 = np.array([0], dtype=np.int32)
    for t in range(t_len):
        p_step[t] = predictor.step_predict_batch(idx0)[0]
        predictor.step_observe_batch(idx0, np.array([toks[t]], dtype=np.int32))

    max_diff = float(np.max(np.abs(p_doc.astype(np.float64) - p_step.astype(np.float64))))
    if not np.allclose(p_doc, p_step, atol=atol, rtol=0.0):
        raise AssertionError(
            f"Batch-vs-stream mismatch (B=1): max_abs_diff={max_diff:.3e} > {atol:.3e}"
        )
    if strict_cdf:
        c_doc = probs_to_cdf(p_doc)
        c_step = probs_to_cdf(p_step)
        if not np.array_equal(c_doc, c_step):
            bad_rows = np.nonzero(np.any(c_doc != c_step, axis=1))[0]
            raise AssertionError(
                f"Exact CDF mismatch (B=1) at row {int(bad_rows[0])} (max_prob_diff={max_diff:.3e})"
            )

    # Uneven multi-doc batching isolation test (B=2, doc 1 shorter than doc 0)
    short_len = max(1, t_len // 2)
    toks_short = toks[:short_len]
    predictor.reset_batch(2)
    p_slot0 = np.empty((t_len, v), dtype=np.float32)
    for t in range(t_len):
        if t < short_len:
            act = np.array([0, 1], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p_slot0[t] = out[0]
            obs = np.array([toks[t], toks_short[t]], dtype=np.int32)
            predictor.step_observe_batch(act, obs)
        else:
            act = np.array([0], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p_slot0[t] = out[0]
            predictor.step_observe_batch(act, np.array([toks[t]], dtype=np.int32))

    slot_diff = float(np.max(np.abs(p_step.astype(np.float64) - p_slot0.astype(np.float64))))
    if not np.allclose(p_step, p_slot0, atol=atol, rtol=0.0):
        raise AssertionError(
            f"Multi-doc batch slot isolation failure (B=2 uneven): max_abs_diff={slot_diff:.3e}"
        )
    if strict_cdf and not np.array_equal(probs_to_cdf(p_step), probs_to_cdf(p_slot0)):
        raise AssertionError("Multi-doc batch exact CDF mismatch under uneven active_idx")

    return {
        "passed": True,
        "doc_len": t_len,
        "max_abs_diff": max_diff,
        "slot_isolation_diff": slot_diff,
        "strict_cdf_checked": bool(strict_cdf),
    }


def tokens_to_per_byte_losses(
    docs: Sequence[np.ndarray],
    doc_token_nats: Sequence[np.ndarray],
    token_byte_lens: np.ndarray,
) -> np.ndarray:
    """Distribute each BPE token's NLL uniformly across its bytes -> float32 per-byte array."""
    lens = np.asarray(token_byte_lens, dtype=np.int32)
    doc_bytes = [int(lens[np.asarray(d, dtype=np.int32)].sum()) for d in docs]
    total_bytes = sum(doc_bytes)
    per_byte = np.empty(total_bytes, dtype=np.float32)
    pos = 0
    for d, nats in zip(docs, doc_token_nats):
        d_arr = np.asarray(d, dtype=np.int32)
        n_arr = np.asarray(nats, dtype=np.float64)
        t_lens = lens[d_arr]
        if len(d_arr) > 0:
            per_tok_per_byte = (n_arr / t_lens.astype(np.float64)).astype(np.float32)
            expanded = np.repeat(per_tok_per_byte, t_lens)
            end = pos + len(expanded)
            per_byte[pos:end] = expanded
            pos = end
    return per_byte


def paired_block_se(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    *,
    block_size: int = 1024,
    block_boundaries: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    """Paired standard error between two per-byte loss dumps (diff = a - b; >0 means b is better)."""
    a = np.asarray(losses_a, dtype=np.float64)
    b = np.asarray(losses_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Loss dump lengths differ: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        raise ValueError("Empty loss arrays")

    mean_a = float(a.mean())
    mean_b = float(b.mean())
    mean_diff = mean_a - mean_b

    if block_boundaries is not None and len(block_boundaries) >= 2:
        bounds = np.asarray(block_boundaries, dtype=np.int64)
        cum_d = np.concatenate([[0.0], np.cumsum(a - b)])
        blk_sums = cum_d[bounds[1:]] - cum_d[bounds[:-1]]
        blk_lens = (bounds[1:] - bounds[:-1]).astype(np.float64)
        n_blocks = len(blk_sums)
        if n_blocks >= 2:
            rng = np.random.default_rng(seed)
            boot = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
            boot_diff = blk_sums[boot].sum(axis=1) / blk_lens[boot].sum(axis=1)
            se = float(boot_diff.std(ddof=0))
        else:
            se = 0.0
    else:
        n_blocks = n // block_size
        if n_blocks < 2:
            block_size = max(1, n // 2)
            n_blocks = n // block_size
        trimmed = n_blocks * block_size
        diff_blocks = (a[:trimmed] - b[:trimmed]).reshape(n_blocks, block_size).mean(axis=1)
        se = float(diff_blocks.std(ddof=1) / math.sqrt(n_blocks)) if n_blocks >= 2 else 0.0

    z = mean_diff / se if se > 0.0 else float("inf") if mean_diff != 0.0 else 0.0
    return {
        "n_bytes": int(n),
        "n_blocks": int(n_blocks),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff_a_minus_b": mean_diff,
        "se": se,
        "z_score": z,
    }


def compute_m4_excess(
    per_byte_losses: np.ndarray,
    m4_meta: M4EvalMeta,
    *,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    """Compute exact m4_analyze.py prompt-masked excess & 440-stream bootstrap SE.

    Matches m4_analyze.py:80-90, 113-126 verbatim
    (7,997,157 canonical non-prompt bytes, teacher baseline 0.86811 nats/byte), and also
    reports raw [prompt_end[s], stream_end[s]) excess (8,001,513 bytes, teacher 0.867933).
    """
    c = np.asarray(per_byte_losses, dtype=np.float64)
    if len(c) != m4_meta.fresh_bytes:
        raise ValueError(
            f"per_byte_losses length {len(c)} != m4_meta.fresh_bytes {m4_meta.fresh_bytes}"
        )

    cum = np.concatenate([[0.0], np.cumsum(c)])
    ub = m4_meta.unit_bounds
    model_u = cum[ub[1:]] - cum[ub[:-1]]
    src_u = m4_meta.unit_src_nats
    nb_u = m4_meta.unit_nbytes
    ok = m4_meta.unit_ok
    sid_u = m4_meta.unit_stream_id
    nst = m4_meta.n_streams

    canon_bytes = int(nb_u[ok].sum())
    canon_model_nats = float(model_u[ok].sum())
    canon_src_nats = float(src_u[ok].sum())
    canon_model_pb = canon_model_nats / float(canon_bytes)
    canon_src_pb = canon_src_nats / float(canon_bytes)
    canon_excess_pb = (canon_model_nats - canon_src_nats) / float(canon_bytes)

    per_model = np.bincount(sid_u[ok], weights=model_u[ok], minlength=nst)
    per_src = np.bincount(sid_u[ok], weights=src_u[ok], minlength=nst)
    per_bytes = np.bincount(sid_u[ok], weights=nb_u[ok].astype(np.float64), minlength=nst)
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, nst, size=(n_boot, nst))
    eb = (per_model[boot].sum(axis=1) - per_src[boot].sum(axis=1)) / per_bytes[boot].sum(axis=1)
    excess_se = float(eb.std())

    # Raw byte-range [prompt_end[s], stream_end[s]) non-prompt excess (contract )
    raw_model_nats = float((cum[m4_meta.stream_ends] - cum[m4_meta.prompt_ends]).sum())
    raw_bytes = m4_meta.raw_nonprompt_bytes
    raw_model_pb = raw_model_nats / float(raw_bytes)
    raw_excess_pb = (raw_model_nats - m4_meta.raw_teacher_nats) / float(raw_bytes)

    return {
        "canonical_nonprompt_bytes": canon_bytes,
        "canonical_nonprompt_units": int(ok.sum()),
        "model_nonprompt_nats_per_byte": canon_model_pb,
        "teacher_nonprompt_nats_per_byte": canon_src_pb,
        "excess_nats_per_byte": canon_excess_pb,
        "excess_se": excess_se,
        "n_streams": nst,
        "raw_nonprompt_bytes": raw_bytes,
        "raw_model_nats_per_byte": raw_model_pb,
        "raw_teacher_nats_per_byte": m4_meta.raw_teacher_nats_per_byte,
        "raw_excess_nats_per_byte": raw_excess_pb,
    }


def evaluate_predictor(
    predictor: Predictor,
    docs: Sequence[np.ndarray],
    raw_docs: Sequence[bytes],
    bpe: ByteBPE,
    *,
    split_name: str = "",
    m4_meta: M4EvalMeta | None = None,
    dump_path: str | Path | None = None,
    baseline_dump: np.ndarray | str | Path | None = None,
    run_causality: bool = True,
    run_stream_equiv: bool = True,
    causality_probes: int = 32,
    verify_probe_docs: int = 2,
    probe_atol: float = 1e-5,
    exit_on_cert_fail: bool = False,
) -> EvalResult:
    """Run full v2 certification: causality + stream-equiv + round-trip decode + dumps + metrics."""
    if len(docs) == 0:
        raise ValueError("Cannot evaluate on empty docs")

    passed_causality = False
    if run_causality:
        verify_causality(
            predictor,
            docs[0],
            vocab_size=bpe.vocab_size,
            n_probes=causality_probes,
        )
        passed_causality = True

    passed_stream_equiv = False
    if run_stream_equiv:
        verify_batch_stream_equiv(predictor, docs[0], atol=probe_atol)
        passed_stream_equiv = True

    try:
        cert: CertResult = certify_round_trip(
            docs,
            raw_docs,
            predictor,
            bpe,
            verify_probe_docs=verify_probe_docs,
            probe_atol=probe_atol,
        )
    except CertificationError as exc:
        if exit_on_cert_fail:
            print(f"abacus-v2: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
            sys.exit(CERT_FAIL_EXIT_CODE)
        raise

    per_byte = tokens_to_per_byte_losses(docs, cert.doc_token_nats, bpe.token_byte_lengths())
    if len(per_byte) != cert.total_bytes:
        raise CertificationError(
            f"Per-byte loss vector length {len(per_byte)} != total_bytes {cert.total_bytes}"
        )

    dump_str: str | None = None
    if dump_path is not None:
        dp = Path(dump_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        per_byte.astype("<f4", copy=False).tofile(dp)
        dump_str = str(dp)

    m4_metrics: dict[str, Any] | None = None
    if m4_meta is not None:
        m4_metrics = compute_m4_excess(per_byte, m4_meta)

    paired_metrics: dict[str, Any] | None = None
    if baseline_dump is not None:
        if isinstance(baseline_dump, (str, Path)):
            base_arr = np.fromfile(baseline_dump, dtype="<f4")
        else:
            base_arr = np.asarray(baseline_dump, dtype=np.float32)
        doc_bounds = np.concatenate([[0], np.cumsum([len(r) for r in raw_docs], dtype=np.int64)])
        paired_metrics = paired_block_se(
            base_arr,
            per_byte,
            block_boundaries=doc_bounds if len(raw_docs) >= 8 else None,
        )

    ws_tokens = sum(len(r.split()) for r in raw_docs)
    cert_total_nats = cert.compressed_bytes * 8.0 * math.log(2.0)
    ws_ppl = math.exp(cert_total_nats / float(ws_tokens)) if ws_tokens > 0 else float("nan")

    return EvalResult(
        name=getattr(predictor, "name", type(predictor).__name__),
        tier=getattr(predictor, "tier", "unknown"),
        split_name=split_name,
        passed_round_trip=cert.passed,
        passed_causality=passed_causality,
        passed_stream_equiv=passed_stream_equiv,
        n_docs=cert.n_docs,
        total_tokens=cert.total_tokens,
        total_bytes=cert.total_bytes,
        total_whitespace_tokens=ws_tokens,
        header_bytes=cert.header_bytes,
        stream_bytes=cert.stream_bytes,
        compressed_bytes=cert.compressed_bytes,
        bits_per_byte=cert.bits_per_byte,
        certified_nats_per_byte=cert.nats_per_byte,
        model_nats_per_byte=cert.model_nats_per_byte,
        cdf_nats_per_byte=cert.cdf_nats_per_byte,
        bpe_token_ppl=cert.token_ppl,
        whitespace_token_ppl=ws_ppl,
        encode_secs=cert.encode_secs,
        decode_secs=cert.decode_secs,
        archive_sha256=cert.archive_sha256,
        probe_max_abs_diff=cert.probe_max_abs_diff,
        dump_path=dump_str,
        m4_excess=m4_metrics,
        paired_vs_baseline=paired_metrics,
    )
