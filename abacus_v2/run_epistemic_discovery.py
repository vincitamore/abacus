"""Stage B — Unified Epistemic-Abacus Discovery Runner, LLM Adapter & Sealed Confirm Promoter.

Implements Epistemic-Abacus Contract v2 LOCKED (§1, §3.2, §4.2, §5):
- Strictly additive new module under `abacus_v2/`; ZERO edits to `src/`, Steps 1–7,
  or external runner scripts.
- Strict `eval-split isolation` firewall: ZERO reads, opens, or references to held-out benchmark splits
  (all text comes strictly from `wiki.train.tokens` via `data_prep.assert_training_path_only`).
- Strict Tier-1 non-neural discipline: ZERO `torch` imports, ZERO neural networks, ZERO autograd/SGD.
- Strict `strict_confirm` seal:
  * During search (`--mutator-mode structured` or `--mutator-mode llm`), `DiscoveryContext` does NOT
    even load `strict_confirm` docs or `.f32` byte ranges!
  * `strict_confirm` (`133` untouched docs) is accessed EXCLUSIVELY inside explicit `--promote-confirm`
    (OFF by default), which refuses to overwrite an existing `confirm_promotion.json` unless
    `--force-reconfirm` is explicitly passed (recording `"reconfirmed": true`).
- Chained additive byte-weighted `SpecEval` probes:
  * `stage0_guard` (`is_validation=True`, returns `{"stage0_guard": 1.0}` on PASS, `0.0` + `invalid=True`
    on FAIL) -> `shard_1` -> `shard_2` -> `shard_3` -> `shard_4`, each with exact byte fraction
    `shard_weight = B_i / B_search` (sum == `1.0`), returning `+1000 * (base_nats_i - mix_nats_i) / B_i`
    (millinats/B gain over base), emitting `meta[f"{stage}_regimes"]` at every shard and
    `meta["regime_means"]`, `meta["item_scores"]`, `meta["failure_traces"]`, `meta["eval_cpu_s"]`
    on final shard completion.
- Dual mutator engines:
  * `--mutator-mode structured`: sans-I/O `SpecEvolve` (`ask()`/`tell()`, `auto_ast_niches=False`)
    driving `evaluate_via_speceval(..., specialist_shard_elites=...)` over JSON `ExpertSpec` genomes
    (8 diverse seeds across all 5 families + 3 composites; parametric + structural + complementary
    crossover + clean-slate explore; crash-safe JSONL journal + `--resume` idempotency).
  * `--mutator-mode llm`: `AbacusResidualDomainAdapter` (full `DomainAdapter` + `build_speceval`)
    driving `EpistemicEvolution` over AST-gated subprocess-sandboxed Python residual experts
    (`epistemic_guard.run_llm_expert_sandbox`) with stdlib OpenAI-compatible HTTP `LLMFn` or mock `LLMFn`.
- Promotion (`--promote-confirm`):
  * Top-`K` finalists (`K=1` default, max `K=3`), `verify_combined_promotion_cert` (standalone `RT=PASS`
    + `s6b_a`-combined `RT=PASS` on `500m` + `.f32`-vs-CDF `< 2e-4` nats/B), single-shot evaluation on
    sealed `strict_confirm` with paired doc-block bootstrap (`B=2000, seed=20261201`) + Holm-Bonferroni
    step-down correction, and Stage B kill-bars (`KB-E1`, `KB-E2 PASS`, `KB-E3 Promote`).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import copy
import datetime as dt
import functools
import hashlib
import heapq
import itertools
import json
import math
import operator
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numba
import numpy as np

from .bpe import ByteBPE
from .data_prep import assert_training_path_only, load_wt103_v2_64m, load_wt103_v2_500m
from .epistemic_guard import (
    BPE_500M_SHA256,
    CERT_LEVEL_LOCAL_64M,
    CERT_LEVEL_LOCAL_COMBINED,
    DEFAULT_S6B_A_F32_PATH,
    DEFAULT_S6B_A_WEIGHTS_PATH,
    F32_VS_CDF_MAX_DIFF,
    MAX_SPARSE_ROW_NNZ,
    BinnedResidualMixerSpec,
    CombinedPromotionCert,
    ComplianceViolationError,
    JointSimplexMixerSpec,
    ResidualExpert,
    SparseProbDoc,
    SparseProbRow,
    UnigramCacheBasePredictor,
    assert_source_ast_clean,
    audit_source_ast,
    build_stage0_validation_probe,
    file_sha256,
    is_joint_simplex_mixer,
    mixer_spec_from_dict,
    run_llm_expert_sandbox,
    validate_bg_probs,
    verify_combined_promotion_cert,
)
from .epistemic_residual import (
    FAMILY_REGISTRY,
    CompositeResidualExpert,
    FitArtifactPack,
    build_expert_from_spec,
    build_fit_artifact_pack,
    crossover_expert_specs,
    default_seed_specs,
    fit_convex_residual_mixer,
    fit_joint_simplex_residual_mixer,
    load_fit_artifact_pack,
    mutate_expert_spec,
    score_residual_docs,
)
from .epistemic_shards import (
    BPE_64M_SHA256,
    GATE_EXACT_BYTES,
    GATE_EXACT_DOCS,
    GATE_EXACT_F32_BYTES,
    OVERLAP_MANIFEST_SHA256,
    REGIME_NAMES,
    PartitionPlan,
    ShardPlan,
    bpe_canonical_sha256,
    build_chained_shard_probes,
    build_strict331_partition,
    discover_historical_wt103_dumps,
    fit_epistemic_shard_plan,
    load_shard_plan,
    per_doc_nats_from_f32,
    save_shard_plan,
    verify_gate_raw_exhibits,
)


# ---------------------------------------------------------------------------
# Constants & Epistemic Subsystem Path Setup
# ---------------------------------------------------------------------------

DEFAULT_BASE_ARM_BY_SPLIT: dict[str, str] = {
    "500m": "s6b_c_acbl_v2_polish",
    "64m": "s6_c_acbl_v2_polish",
}
MAX_PROMOTE_TOP_K: int = 3
BOOTSTRAP_RESAMPLES: int = 2000
BOOTSTRAP_SEED: int = 20261201
KB_E2_GAIN_MNB: float = 3.0       # >= +0.003 nats/B
KB_E3_GAIN_MNB: float = 10.0      # >= +0.010 nats/B
KB_Z_MIN: float = 3.0
ALPHA_Z3_ONE_SIDED: float = 0.5 * math.erfc(KB_Z_MIN / math.sqrt(2.0))  # ~0.001349898


class ConfirmAlreadyPromotedError(RuntimeError):
    """Raised when `--promote-confirm` sees an existing `confirm_promotion.json` without `--force-reconfirm`."""


def _import_epistemic_runtime() -> dict[str, Any]:
    """Import optional `epistemicevolution` runtime classes."""
    try:
        from epistemicevolution import (
            AdaptiveVOIPolicy,
            Candidate,
            CandidateRecord,
            CascadeResult,
            EpistemicConfig,
            EpistemicEvolution,
            Probe,
            ProbeOutput,
            ProbeState,
            ProposalContext,
            ReplyCutOff,
            SpecEval,
            SpecEvolve,
            ThresholdSpec,
            evaluate_via_speceval,
        )
    except ImportError as exc:
        raise ImportError(
            "Optional package `epistemicevolution` is required for epistemic discovery; "
            "install with `pip install -e '.[epistemic]'`."
        ) from exc
    return {
        "AdaptiveVOIPolicy": AdaptiveVOIPolicy,
        "Candidate": Candidate,
        "CandidateRecord": CandidateRecord,
        "CascadeResult": CascadeResult,
        "EpistemicConfig": EpistemicConfig,
        "EpistemicEvolution": EpistemicEvolution,
        "Probe": Probe,
        "ProbeOutput": ProbeOutput,
        "ProbeState": ProbeState,
        "ProposalContext": ProposalContext,
        "ReplyCutOff": ReplyCutOff,
        "SpecEval": SpecEval,
        "SpecEvolve": SpecEvolve,
        "ThresholdSpec": ThresholdSpec,
        "evaluate_via_speceval": evaluate_via_speceval,
    }


def configure_local_threads(n_threads: int = 4) -> int:
    """Clamp local CPU thread pools strictly to `[1, 4]` per house compute policy.

    Note: Never mutate `os.environ['NUMBA_NUM_THREADS']` after `numba` is imported —
    Numba's JIT `config.reload_config()` raises RuntimeError if the env var differs from
    the launched threadpool; use `numba.set_num_threads(...)` cleanly instead.
    """
    eff = max(1, min(int(n_threads), 4))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(eff)
    try:
        max_nb = int(numba.config.NUMBA_NUM_THREADS)
        numba.set_num_threads(max(1, min(eff, max_nb)))
    except Exception:
        pass
    return eff


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# §1 Sealed Data Containers (Confirm NEVER Loaded in DiscoveryContext!)
# ---------------------------------------------------------------------------


@dataclass
class DiscoveryContext:
    """Read-only search & calibration workspace (`strict_confirm` docs & NLLs are PHYSICALLY ABSENT!)."""

    base_split: str                     # "500m" or "64m"
    base_arm: str                       # e.g. "s6b_c_acbl_v2_polish" or "s6_c_acbl_v2_polish"
    mode: str                           # "full" or "smoke"
    bpe: ByteBPE
    bpe_sha256: str
    bpe_path: Path | None
    pack: FitArtifactPack
    partition: PartitionPlan
    shard_plan: ShardPlan

    # Calibration subset (`strict_cal` ONLY)
    cal_docs: list[np.ndarray]
    cal_raw_docs: list[bytes]
    cal_base_tok_nlls: list[np.ndarray]
    cal_doc_byte_offsets: list[int]

    # Search subset (`strict_search` ONLY — aligned 1:1 with `partition.search_indices`)
    search_docs: list[np.ndarray]
    search_raw_bytes: list[int]
    search_base_tok_nlls: list[np.ndarray]
    search_regimes: list[str]
    search_doc_ids: list[int]

    # Provenance paths for deferred promotion (confirm NOT read until explicit `--promote-confirm`!)
    data_dir: Path | None = None
    runs_dir: Path | None = None
    wiki_train: Path | None = None
    base_dump_path: Path | None = None
    s6b_a_weights_path: Path | None = None
    s6b_a_f32_path: Path | None = None
    smoke_seed: int | None = None
    smoke_base_predictor: Any = None


@dataclass(frozen=True)
class SealedConfirmBundle:
    """Loaded EXCLUSIVELY inside explicit `--promote-confirm` AFTER refuse-overwrite check passes."""

    confirm_indices: tuple[int, ...]
    confirm_docs: list[np.ndarray]
    confirm_raw_docs: list[bytes]
    confirm_raw_bytes: list[int]
    confirm_base_tok_nlls: list[np.ndarray]
    confirm_regimes: list[str]
    confirm_doc_ids: list[int]
    base_dump_sha256: str


def _recover_subset_token_nlls_from_f32(
    dump_path: Path,
    gate_enc_docs: Sequence[np.ndarray],
    gate_raw_bytes: Sequence[int],
    subset_indices: Sequence[int],
    bpe: ByteBPE,
    expected_bpe_sha256: str,
    *,
    bpe_path: Path | None = None,
) -> tuple[list[np.ndarray], list[int]]:
    """Fail-closed token-NLL recovery ONLY for `subset_indices` (never decodes other doc slices!)."""
    actual_sha = file_sha256(bpe_path) if bpe_path is not None else bpe_canonical_sha256(bpe)
    if actual_sha != str(expected_bpe_sha256):
        raise ComplianceViolationError(
            f"Fail-closed BPE SHA-256 mismatch: got {actual_sha}, expected {expected_bpe_sha256}"
        )

    dp = assert_training_path_only(dump_path)
    if not dp.is_file():
        raise FileNotFoundError(f"Base arm .f32 dump not found: {dp}")

    tok_lens_lut = np.asarray([len(v) for v in bpe.vocab], dtype=np.int64)
    offsets: list[int] = []
    pos = 0
    for nb in gate_raw_bytes:
        offsets.append(pos)
        pos += int(nb)
    expected_total_bytes = pos

    f32_size = dp.stat().st_size
    if f32_size != expected_total_bytes * 4:
        raise ComplianceViolationError(
            f"Fail-closed .f32 byte-length mismatch on {dp}: file has {f32_size} B, "
            f"expected {expected_total_bytes * 4} B ({expected_total_bytes} floats)"
        )

    out_nlls: list[np.ndarray] = []
    out_offsets: list[int] = []
    with open(dp, "rb") as fh:
        for g_idx in subset_indices:
            gi = int(g_idx)
            b0 = offsets[gi]
            nb = int(gate_raw_bytes[gi])
            arr = np.ascontiguousarray(gate_enc_docs[gi], dtype=np.int32)
            tl = tok_lens_lut[arr]
            if int(tl.sum()) != nb:
                raise ComplianceViolationError(
                    f"Gate doc {gi} BPE token lengths sum {int(tl.sum())} != raw bytes {nb}"
                )
            fh.seek(b0 * 4)
            seg = np.frombuffer(fh.read(nb * 4), dtype="<f4").astype(np.float64)
            n_tok = len(arr)
            if n_tok == 0:
                out_nlls.append(np.empty(0, dtype=np.float64))
            else:
                starts = np.empty(n_tok, dtype=np.int64)
                starts[0] = 0
                if n_tok > 1:
                    np.cumsum(tl[:-1], out=starts[1:])
                tok_nlls = np.add.reduceat(seg, starts)
                out_nlls.append(np.ascontiguousarray(tok_nlls, dtype=np.float64))
            out_offsets.append(b0)
    return out_nlls, out_offsets


def _resolve_bpe_path(runs_dir: Path, base_split: str) -> tuple[Path, str]:
    split_dir_name = f"wt103_v2_{base_split}"
    expected_sha = BPE_500M_SHA256 if base_split == "500m" else BPE_64M_SHA256
    preferred = (
        runs_dir
        / "20261127-step6b-acblv2-wt103-500m-r2"
        / "results"
        / "artifacts"
        / "wt103_v2_500m"
        / "bpe_v16384.json"
        if base_split == "500m"
        else runs_dir
        / "20261127-step6a-acblv2-wt103-64m"
        / "results"
        / "artifacts"
        / "wt103_v2_64m"
        / "bpe_v16384.json"
    )
    candidates = [preferred] + sorted(runs_dir.rglob(f"{split_dir_name}/bpe_v16384.json"))
    for p in candidates:
        if p.is_file():
            sha = file_sha256(p)
            if sha == expected_sha:
                return p, sha
    raise FileNotFoundError(
        f"Could not locate pinned {base_split} bpe_v16384.json (expected sha256={expected_sha[:16]}...) under {runs_dir}"
    )


def _resolve_overlap_manifest_path(runs_dir: Path) -> Path:
    pref = (
        runs_dir
        / "20261127-step6b-acblv2-wt103-500m-r2"
        / "results"
        / "artifacts"
        / "wt103_v2_500m"
        / "fit_overlap_manifest.json"
    )
    candidates = [pref] + sorted(runs_dir.rglob("fit_overlap_manifest.json"))
    for p in candidates:
        if p.is_file() and file_sha256(p) == OVERLAP_MANIFEST_SHA256:
            return p
    raise FileNotFoundError(
        f"Could not locate pinned fit_overlap_manifest.json (sha256={OVERLAP_MANIFEST_SHA256[:16]}...) under {runs_dir}"
    )


def _resolve_base_dump_path(runs_dir: Path, base_split: str, base_arm: str) -> Path:
    split_full = f"wt103_v2_{base_split}"
    arms = discover_historical_wt103_dumps(runs_dir)
    for a in arms:
        if a.split == split_full and (a.arm_id == base_arm or a.raw_arm_name == base_arm):
            return a.path
    # Fallback direct glob
    hits = sorted(runs_dir.rglob(f"{split_full}__{base_arm}.f32"))
    if hits:
        return hits[-1]
    raise FileNotFoundError(f"Base arm .f32 dump not found for split={split_full}, arm={base_arm} under {runs_dir}")


def _build_synthetic_smoke_corpus(
    *,
    seed: int = 20261201,
    n_fit_docs: int = 24,
    n_gate_docs: int = 40,
) -> dict[str, Any]:
    """Deterministic synthetic BPE + docs + base predictor for fast CPU `--mode smoke` & tests.

    Returns fit docs, gate docs/raw, overlaps, bpe, base predictor, and base doc NLLs.
    """
    rng = np.random.default_rng(int(seed))
    # Build tiny synthetic corpus covering all 4 regimes (short/long, rare/common, repetitive/structured)
    topics = [
        [b" alpha", b" beta", b" gamma", b" delta", b" reactor", b" turbine", b" 1984", b" 1985"],
        [b" river", b" valley", b" mountain", b" summit", b" glacier", b" plateau", b" 1991", b" 1992"],
        [b" symphony", b" concerto", b" violin", b" orchestra", b" sonata", b" opera", b" 1824", b" 1825"],
        [b" orbital", b" comet", b" pulsar", b" nebula", b" telescope", b" spectrum", b" 2003", b" 2004"],
    ]
    common = [b" the", b" of", b" and", b" in", b" to", b" a", b" is", b" was", b" for", b" with", b" on", b" by"]
    struct = [b"\n= ", b" =\n", b" (", b")", b",", b".", b" [", b"]"]

    def _gen_doc(idx: int, is_long: bool, is_rare_or_rep: bool) -> bytes:
        top = topics[idx % len(topics)]
        parts: list[bytes] = [b"= ", top[0].strip(), b" =\n"]
        n_sents = 22 if is_long else 8
        for s in range(n_sents):
            if is_long and not is_rare_or_rep and (s % 4 == 0):
                parts.extend([b"\n= ", top[1].strip(), b" ", top[-2].strip(), b" =\n"])
            for _ in range(10):
                u = float(rng.random())
                if is_rare_or_rep:
                    tok = top[int(rng.integers(0, len(top)))] if u < 0.58 else common[int(rng.integers(0, len(common)))]
                else:
                    tok = common[int(rng.integers(0, len(common)))] if u < 0.65 else top[int(rng.integers(0, len(top)))]
                parts.append(tok)
            if (s % 3) == 1:
                parts.extend([b" (", top[2].strip(), b" ", top[-1].strip(), b")"])
            parts.append(b".\n" if (s % 2 == 0) else b", ")
        return b"".join(parts)

    fit_raw: list[bytes] = [_gen_doc(i, is_long=(i % 2 == 1), is_rare_or_rep=(i % 4 < 2)) for i in range(n_fit_docs)]
    gate_raw: list[bytes] = [_gen_doc(100 + i, is_long=(i % 2 == 1), is_rare_or_rep=((i // 2) % 2 == 0)) for i in range(n_gate_docs)]

    bpe = ByteBPE.train(b"".join(fit_raw), vocab_size=320)
    bpe_sha = bpe_canonical_sha256(bpe)
    fit_enc = [bpe.encode(r) for r in fit_raw]
    gate_enc = [bpe.encode(r) for r in gate_raw]
    gate_overlaps = np.zeros(n_gate_docs, dtype=np.float64)

    pack = build_fit_artifact_pack(
        fit_enc,
        bpe,
        split_name="64m",
        bpe_sha256=bpe_sha,
        s6b_a_weights_path=None,
        d_r=16,
        trigger_top_k=16,
        trigger_window=32,
        seed=seed,
    )
    base_pred = UnigramCacheBasePredictor(pack.bg_probs, alpha_cache=0.08, decay=0.96, name="smoke_base")
    return {
        "bpe": bpe,
        "bpe_sha256": bpe_sha,
        "pack": pack,
        "fit_enc": fit_enc,
        "gate_enc": gate_enc,
        "gate_raw": gate_raw,
        "gate_overlaps": gate_overlaps,
        "base_pred": base_pred,
    }


def _compute_base_tok_nlls_for_subset(
    base_pred: UnigramCacheBasePredictor,
    gate_enc: Sequence[np.ndarray],
    subset_indices: Sequence[int],
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for gi in subset_indices:
        arr = np.ascontiguousarray(gate_enc[int(gi)], dtype=np.int32)
        probs = np.asarray(base_pred.predict_doc_probs(arr), dtype=np.float32)
        t_idx = np.arange(len(arr), dtype=np.int64)
        p_t = np.maximum(probs[t_idx, arr].astype(np.float64), 1e-30)
        out.append(np.ascontiguousarray(-np.log(p_t), dtype=np.float64))
    return out


def prepare_discovery_context(
    *,
    base_split: str = "500m",
    mode: str = "full",
    out_dir: str | Path,
    base_arm: str | None = None,
    shards_json: str | Path | None = None,
    data_dir: str | Path = "data",
    runs_dir: str | Path = "data/v2-runs",
    wiki_train: str | Path | None = None,
    pack_cache: str | Path | None = None,
    seed: int = 20261201,
) -> DiscoveryContext:
    """Prepare read-only `DiscoveryContext` containing ONLY `strict_cal` + `strict_search` (ZERO `strict_confirm`!)."""
    split_norm = str(base_split).strip().lower()
    if split_norm not in ("500m", "64m"):
        raise ValueError(f"base_split must be '500m' or '64m', got {base_split!r}")
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("full", "smoke"):
        raise ValueError(f"mode must be 'full' or 'smoke', got {mode!r}")

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    arm_name = base_arm or DEFAULT_BASE_ARM_BY_SPLIT[split_norm]

    if mode_norm == "smoke":
        sm = _build_synthetic_smoke_corpus(seed=seed)
        bpe = sm["bpe"]
        bpe_sha = sm["bpe_sha256"]
        pack = sm["pack"]
        gate_enc = sm["gate_enc"]
        gate_raw = sm["gate_raw"]
        gate_overlaps = sm["gate_overlaps"]
        base_pred = sm["base_pred"]

        partition = build_strict331_partition(
            gate_enc,
            gate_raw,
            gate_overlaps,
            pack.idf,
            cal_frac=0.20,
            min_regime_search=2,
            enforce_min_regime=False,
        )
        partition.assert_disjoint_and_sealed()

        # Score base ONLY on cal & search (NEVER confirm!)
        cal_nlls = _compute_base_tok_nlls_for_subset(base_pred, gate_enc, partition.cal_indices)
        search_nlls = _compute_base_tok_nlls_for_subset(base_pred, gate_enc, partition.search_indices)

        gate_doc_bytes = np.asarray([len(r) for r in gate_raw], dtype=np.int64)
        # Synthesize 6 fake historical arms STRICTLY on search_indices for IRT ShardPlan fitting
        s_rng = np.random.default_rng(int(seed) + 77)
        base_s_nats = np.array([float(n.sum()) for n in search_nlls], dtype=np.float64)
        hist_mat = np.stack(
            [base_s_nats * (1.15 - 0.04 * k + s_rng.normal(0.0, 0.02, size=len(base_s_nats))) for k in range(6)],
            axis=0,
        )
        if shards_json is not None and Path(shards_json).is_file():
            shard_plan = load_shard_plan(shards_json)
        else:
            shard_plan = fit_epistemic_shard_plan(
                partition.search_indices,
                gate_doc_bytes,
                partition.regimes_by_doc,
                hist_mat,
                fitted_on="smoke_6arms",
                partition_name=partition.name,
            )
        if tuple(shard_plan.search_doc_indices) != tuple(partition.search_indices):
            raise ComplianceViolationError("ShardPlan search_doc_indices does not match PartitionPlan.search_indices")

        byte_offs = np.cumsum([0] + [len(r) for r in gate_raw[:-1]])
        cal_offs = [int(byte_offs[i]) for i in partition.cal_indices]

        return DiscoveryContext(
            base_split="64m",  # smoke uses synthetic BPE + lightweight base (never 500m s6b_a)
            base_arm="smoke_base",
            mode="smoke",
            bpe=bpe,
            bpe_sha256=bpe_sha,
            bpe_path=None,
            pack=pack,
            partition=partition,
            shard_plan=shard_plan,
            cal_docs=[gate_enc[i] for i in partition.cal_indices],
            cal_raw_docs=[gate_raw[i] for i in partition.cal_indices],
            cal_base_tok_nlls=cal_nlls,
            cal_doc_byte_offsets=cal_offs,
            search_docs=[gate_enc[i] for i in partition.search_indices],
            search_raw_bytes=[len(gate_raw[i]) for i in partition.search_indices],
            search_base_tok_nlls=search_nlls,
            search_regimes=[partition.regimes_by_doc[i] for i in partition.search_indices],
            search_doc_ids=list(partition.search_indices),
            smoke_seed=int(seed),
            smoke_base_predictor=base_pred,
        )

    # Full real WikiText-103 mode (strictly inside wiki.train.tokens!)
    dd = Path(data_dir)
    rd = Path(runs_dir)
    wt_path = (
        assert_training_path_only(Path(wiki_train))
        if wiki_train is not None
        else assert_training_path_only(dd / "wikitext103" / "wiki.train.tokens")
    )
    bpe_path, bpe_sha = _resolve_bpe_path(rd, split_norm)
    ov_path = _resolve_overlap_manifest_path(rd)
    bpe = ByteBPE.load(bpe_path)
    ov_manifest = json.loads(ov_path.read_text(encoding="utf-8"))
    gate_overlaps = np.asarray(ov_manifest["gate_doc_overlaps"], dtype=np.float64)

    split_obj = load_wt103_v2_500m(wt_path) if split_norm == "500m" else load_wt103_v2_64m(wt_path)
    gate_ex = verify_gate_raw_exhibits(split_obj.gate_raw)
    if gate_ex["n_docs"] != GATE_EXACT_DOCS or gate_ex["total_bytes"] != GATE_EXACT_BYTES:
        raise ComplianceViolationError(f"Unexpected gate geometry: {gate_ex}")

    s6b_a_wp: Path | None = DEFAULT_S6B_A_WEIGHTS_PATH if split_norm == "500m" else None
    s6b_a_f32: Path | None = DEFAULT_S6B_A_F32_PATH if split_norm == "500m" else None
    cache_p = Path(pack_cache) if pack_cache is not None else (od / f"fit_pack_{split_norm}_{bpe_sha[:12]}.npz")

    # Load valid cached FitArtifactPack or build strictly from fit_docs (ZERO dev/gate touch!)
    pack = (
        load_fit_artifact_pack(cache_p, expected_split=split_norm, expected_bpe_sha256=bpe_sha)
        if cache_p.is_file()
        else None
    )
    if pack is None or pack.vocab_size != bpe.vocab_size or pack.d_r != 32:
        fit_enc = [bpe.encode(r) for r in split_obj.fit_raw]
        pack = build_fit_artifact_pack(
            fit_enc,
            bpe,
            split_name=split_norm,
            bpe_sha256=bpe_sha,
            s6b_a_weights_path=s6b_a_wp,
            cache_path=cache_p,
            d_r=32,
            seed=seed,
        )
        del fit_enc

    gate_enc = [bpe.encode(r) for r in split_obj.gate_raw]
    gate_doc_bytes = [len(r) for r in split_obj.gate_raw]
    partition = build_strict331_partition(gate_enc, split_obj.gate_raw, gate_overlaps, pack.idf)
    partition.assert_disjoint_and_sealed()
    _atomic_write_json(od / "partition_strict331.json", partition.to_dict())

    if shards_json is not None:
        shard_plan = load_shard_plan(shards_json)
    else:
        arms = discover_historical_wt103_dumps(rd)
        s_idx_list = list(partition.search_indices)
        gdb_arr = np.asarray(gate_doc_bytes, dtype=np.int64)
        byte_starts = np.zeros(len(gate_doc_bytes), dtype=np.int64)
        if len(gate_doc_bytes) > 1:
            np.cumsum(gdb_arr[:-1], out=byte_starts[1:])
        search_doc_nats = np.empty((len(arms), len(s_idx_list)), dtype=np.float64)
        for m, arm in enumerate(arms):
            with open(assert_training_path_only(arm.path), "rb") as fh:
                for loc_i, gi in enumerate(s_idx_list):
                    b0 = int(byte_starts[gi])
                    nb = int(gdb_arr[gi])
                    fh.seek(b0 * 4)
                    seg = np.frombuffer(fh.read(nb * 4), dtype="<f4").astype(np.float64)
                    search_doc_nats[m, loc_i] = float(seg.sum())
        shard_plan = fit_epistemic_shard_plan(
            partition.search_indices,
            gdb_arr,
            partition.regimes_by_doc,
            search_doc_nats,
            fitted_on=f"all_{len(arms)}_for_stage_b",
            partition_name=partition.name,
            meta={"all_arms": [a.arm_id for a in arms]},
        )
        save_shard_plan(shard_plan, od / "shard_plan.json")

    if tuple(shard_plan.search_doc_indices) != tuple(partition.search_indices):
        raise ComplianceViolationError(
            f"Loaded ShardPlan search_doc_indices ({len(shard_plan.search_doc_indices)}) "
            f"does not match canonical PartitionPlan.search_indices ({len(partition.search_indices)})"
        )
    if set(shard_plan.search_doc_indices) & set(partition.confirm_indices):
        raise ComplianceViolationError("ShardPlan overlaps sealed strict_confirm!")

    base_dump_path = _resolve_base_dump_path(rd, split_norm, arm_name)
    # Recover ONLY strict_cal and strict_search slices (physically NEVER reading strict_confirm!)
    cal_nlls, cal_offs = _recover_subset_token_nlls_from_f32(
        base_dump_path, gate_enc, gate_doc_bytes, partition.cal_indices, bpe, bpe_sha, bpe_path=bpe_path
    )
    search_nlls, _ = _recover_subset_token_nlls_from_f32(
        base_dump_path, gate_enc, gate_doc_bytes, partition.search_indices, bpe, bpe_sha, bpe_path=bpe_path
    )

    return DiscoveryContext(
        base_split=split_norm,
        base_arm=arm_name,
        mode="full",
        bpe=bpe,
        bpe_sha256=bpe_sha,
        bpe_path=bpe_path,
        pack=pack,
        partition=partition,
        shard_plan=shard_plan,
        cal_docs=[gate_enc[i] for i in partition.cal_indices],
        cal_raw_docs=[split_obj.gate_raw[i] for i in partition.cal_indices],
        cal_base_tok_nlls=cal_nlls,
        cal_doc_byte_offsets=cal_offs,
        search_docs=[gate_enc[i] for i in partition.search_indices],
        search_raw_bytes=[gate_doc_bytes[i] for i in partition.search_indices],
        search_base_tok_nlls=search_nlls,
        search_regimes=[partition.regimes_by_doc[i] for i in partition.search_indices],
        search_doc_ids=list(partition.search_indices),
        data_dir=dd,
        runs_dir=rd,
        wiki_train=wt_path,
        base_dump_path=base_dump_path,
        s6b_a_weights_path=s6b_a_wp,
        s6b_a_f32_path=s6b_a_f32,
    )


def load_sealed_confirm_bundle(ctx: DiscoveryContext) -> SealedConfirmBundle:
    """Load the sealed `strict_confirm` split — called EXCLUSIVELY inside `--promote-confirm`!"""
    ctx.partition.assert_disjoint_and_sealed()
    c_idx = ctx.partition.confirm_indices
    if set(c_idx) & (set(ctx.partition.cal_indices) | set(ctx.partition.search_indices)):
        raise ComplianceViolationError("Partition invariant violated: confirm overlaps cal/search!")

    if ctx.mode == "smoke":
        assert ctx.smoke_seed is not None
        sm = _build_synthetic_smoke_corpus(seed=ctx.smoke_seed)
        gate_enc = sm["gate_enc"]
        gate_raw = sm["gate_raw"]
        base_pred = ctx.smoke_base_predictor or sm["base_pred"]
        c_nlls = _compute_base_tok_nlls_for_subset(base_pred, gate_enc, c_idx)
        return SealedConfirmBundle(
            confirm_indices=c_idx,
            confirm_docs=[gate_enc[i] for i in c_idx],
            confirm_raw_docs=[gate_raw[i] for i in c_idx],
            confirm_raw_bytes=[len(gate_raw[i]) for i in c_idx],
            confirm_base_tok_nlls=c_nlls,
            confirm_regimes=[ctx.partition.regimes_by_doc[i] for i in c_idx],
            confirm_doc_ids=list(c_idx),
            base_dump_sha256="smoke_synthetic_base",
        )

    assert ctx.wiki_train is not None and ctx.base_dump_path is not None
    split_obj = load_wt103_v2_500m(ctx.wiki_train) if ctx.base_split == "500m" else load_wt103_v2_64m(ctx.wiki_train)
    gate_enc = [ctx.bpe.encode(r) for r in split_obj.gate_raw]
    gate_doc_bytes = [len(r) for r in split_obj.gate_raw]
    c_nlls, _ = _recover_subset_token_nlls_from_f32(
        ctx.base_dump_path,
        gate_enc,
        gate_doc_bytes,
        c_idx,
        ctx.bpe,
        ctx.bpe_sha256,
        bpe_path=ctx.bpe_path,
    )
    return SealedConfirmBundle(
        confirm_indices=c_idx,
        confirm_docs=[gate_enc[i] for i in c_idx],
        confirm_raw_docs=[split_obj.gate_raw[i] for i in c_idx],
        confirm_raw_bytes=[gate_doc_bytes[i] for i in c_idx],
        confirm_base_tok_nlls=c_nlls,
        confirm_regimes=[ctx.partition.regimes_by_doc[i] for i in c_idx],
        confirm_doc_ids=list(c_idx),
        base_dump_sha256=file_sha256(ctx.base_dump_path),
    )


# ---------------------------------------------------------------------------
# §2 Shared Chained Byte-Weighted `SpecEval` Builder
# ---------------------------------------------------------------------------


def _update_shard_regime_elites(
    shard_elites: dict[str, dict[str, float]],
    meta: Mapping[str, Any] | None,
) -> None:
    if not meta:
        return
    for k, val in meta.items():
        if not (isinstance(k, str) and k.endswith("_regimes") and isinstance(val, Mapping)):
            continue
        stage = k[: -len("_regimes")]
        if not stage:
            continue
        cur = shard_elites.setdefault(stage, {})
        for reg, sc in val.items():
            try:
                fv = float(sc)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and (reg not in cur or fv > cur[reg]):
                cur[str(reg)] = round(fv, 6)


def _format_failure_trace(d: Mapping[str, Any]) -> str:
    return (
        f"doc={d['doc_id']} regime={d['regime']} gain={float(d['gain_mnb']):+.3f}mnb "
        f"worst_tok={int(d['worst_tok_id'])}@{int(d['worst_pos'])}"
        f"({float(d['worst_tok_delta_nats']):+.3f}n) act={float(d['active_frac']):.2f}"
    )


@numba.njit(cache=False)
def _doc_residual_anatomy_numba(
    toks: np.ndarray,
    bnll: np.ndarray,
    tok_to_stem: np.ndarray,
    vocab_size: int,
    n_stems: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify every token causally into 5 buckets:
    0: repeat lag<=512 (exact in-doc)
    1: repeat lag>512  (exact in-doc)
    2: first_use morph_cousin_seen
    3: first_use pure_novel
    4: exact bigram repeat (prev, cur) seen anywhere earlier in doc (W=inf)
    Returns `(counts[5], nll_sums[5])`.
    """
    counts = np.zeros(5, dtype=np.int64)
    nlls = np.zeros(5, dtype=np.float64)
    last_pos = np.full(vocab_size, -1, dtype=np.int32)
    stem_seen = np.zeros(max(n_stems, 1), dtype=np.uint8)
    # Compact open-addressed bigram set for exact W=inf bigram hit check
    t_len = len(toks)
    cap = 16
    while cap < t_len * 2 + 8:
        cap <<= 1
    mask = cap - 1
    bi_keys = np.full(cap, -1, dtype=np.int64)

    for t in range(t_len):
        v = int(toks[t])
        nl = float(bnll[t])
        lp = int(last_pos[v])
        if lp >= 0:
            if (t - lp) <= 512:
                counts[0] += 1
                nlls[0] += nl
            else:
                counts[1] += 1
                nlls[1] += nl
        else:
            sid = int(tok_to_stem[v])
            if sid >= 0 and sid < n_stems and stem_seen[sid] != 0:
                counts[2] += 1
                nlls[2] += nl
            else:
                counts[3] += 1
                nlls[3] += nl

        if t > 0:
            prev_v = int(toks[t - 1])
            key = (np.int64(prev_v) << np.int64(20)) | np.int64(v)
            h_val = (key * np.int64(2654435761)) ^ (key >> np.int64(16))
            slot = int(h_val & np.int64(mask))
            hit = False
            while True:
                cur_k = bi_keys[slot]
                if cur_k == -1:
                    bi_keys[slot] = key
                    break
                if cur_k == key:
                    hit = True
                    break
                slot = (slot + 1) & mask
            if hit:
                counts[4] += 1
                nlls[4] += nl

        last_pos[v] = np.int32(t)
        sid = int(tok_to_stem[v])
        if sid >= 0 and sid < n_stems:
            stem_seen[sid] = np.uint8(1)
    return counts, nlls


def compute_search_residual_anatomy(ctx: DiscoveryContext) -> dict[str, Any]:
    """Compute strictly `strict_search`-only base residual error ceiling table (ZERO `strict_confirm` touch!)."""
    V = int(ctx.pack.vocab_size)
    n_stems = max(int(len(ctx.pack.stem_offsets) - 1), 0)
    t2s = np.ascontiguousarray(ctx.pack.tok_to_stem, dtype=np.int32)
    tot_counts = np.zeros(5, dtype=np.int64)
    tot_nlls = np.zeros(5, dtype=np.float64)
    tot_bytes = int(sum(ctx.search_raw_bytes))
    tot_toks = 0
    for d, bnll in zip(ctx.search_docs, ctx.search_base_tok_nlls):
        arr = np.ascontiguousarray(d, dtype=np.int32)
        nl = np.ascontiguousarray(bnll, dtype=np.float64)
        if len(arr) == 0:
            continue
        tot_toks += len(arr)
        c, s = _doc_residual_anatomy_numba(arr, nl, t2s, V, n_stems)
        tot_counts += c
        tot_nlls += s

    tot_base_nats = float(tot_nlls[:4].sum())
    denom_b = float(max(tot_bytes, 1))
    denom_t = float(max(tot_toks, 1))
    denom_n = max(tot_base_nats, 1e-12)
    labels = (
        "repeat_lag_le_512",
        "repeat_lag_gt_512",
        "first_use_morph_cousin",
        "first_use_novel",
        "exact_bigram_repeat_w_inf",
    )
    buckets: dict[str, dict[str, Any]] = {}
    for idx, lbl in enumerate(labels):
        cnt = int(tot_counts[idx])
        ns = float(tot_nlls[idx])
        buckets[lbl] = {
            "tokens": cnt,
            "tok_share_pct": round(100.0 * float(cnt) / denom_t, 3),
            "nll_share_pct": round(100.0 * ns / denom_n, 3),
            "mean_tok_nll": round(ns / float(max(cnt, 1)), 4),
            "mnb_ceiling": round(1000.0 * ns / denom_b, 3),
        }
    return {
        "split": "strict_search_only",
        "confirm_touched": False,
        "n_docs": len(ctx.search_docs),
        "total_tokens": int(tot_toks),
        "total_bytes": int(tot_bytes),
        "base_nats_per_byte": round(tot_base_nats / denom_b, 6),
        "buckets": buckets,
    }


def build_stage_b_speceval(
    ctx: DiscoveryContext,
    *,
    resolve_expert: Callable[[Any, Any], tuple[ResidualExpert, str | None]],
    ev_ratio: float = 0.25,
    min_warmup: int = 6,
    seed: int = 20261201,
    n_workers: int = 4,
    precompute_sdocs_fn: Callable[[Any, Sequence[np.ndarray], str], Sequence[SparseProbDoc]] | None = None,
    candidate_bins: tuple[int, ...] = (1, 4, 8, 10, 12, 16),
    mixer_reg: float = 1e-4,
) -> Any:
    """Build chained `stage0_guard -> shard_1 -> ... -> shard_4` `SpecEval` ( B4 exact wiring).

    - `stage0_guard` (`is_validation=True`): returns `{"stage0_guard": 1.0}` on PASS and `0.0` + `invalid=True`
      on FAIL.
    - Every `shard_i` has exact `shard_weight = B_i / B_search` (sum == 1.0), `depends_on=(prev,)`,
      returns byte-weighted millinats/B gain `+1000 * (base_i - mix_i) / B_i`, emits
      `meta[f"{stage}_regimes"]`, and on final shard emits `meta["regime_means"]`,
      `meta["item_scores"]`, `meta["failure_traces"]`, `meta["eval_cpu_s"]`, and `meta["extra"]`.
    """
    ep = _import_epistemic_runtime()
    AdaptiveVOIPolicy = ep["AdaptiveVOIPolicy"]
    Probe = ep["Probe"]
    ProbeOutput = ep["ProbeOutput"]
    SpecEval = ep["SpecEval"]
    ThresholdSpec = ep["ThresholdSpec"]

    ctx.shard_plan.verify_additive_invariants()
    bg_f64 = validate_bg_probs(ctx.pack.bg_probs, vocab_size=ctx.bpe.vocab_size)
    n_shards = len(ctx.shard_plan.shard_names)

    raw_stage0 = build_stage0_validation_probe(
        bg_probs=bg_f64,
        bpe=ctx.bpe,
        cal_docs=ctx.cal_docs[:2],
        cal_raw_docs=ctx.cal_raw_docs[:2],
        resolve_expert=resolve_expert,
        max_rt_tokens=512,
        max_rt_docs=2,
        cost_prior=0.25,
        name="stage0_guard",
    )

    def _coerce_stage0_fn(candidate: Any, state: Any) -> Any:
        out = raw_stage0.fn(candidate, state)
        if isinstance(out, ProbeOutput):
            return out
        return ProbeOutput(
            values=dict(out.values),
            cost=out.cost,
            failed=bool(out.failed),
            invalid=bool(out.invalid),
            fail_reason=str(out.fail_reason),
            meta=dict(out.meta),
        )

    stage0_probe = Probe(
        name=raw_stage0.name,
        fn=_coerce_stage0_fn,
        cost_prior=float(raw_stage0.cost_prior),
        depends_on=tuple(raw_stage0.depends_on),
        is_target=bool(raw_stage0.is_target),
        shard_weight=raw_stage0.shard_weight,
        hard_min=raw_stage0.hard_min,
        hard_max=raw_stage0.hard_max,
        is_validation=bool(raw_stage0.is_validation),
        gate_only=bool(raw_stage0.gate_only),
        description=str(raw_stage0.description),
    )

    # Pre-slice search shard inputs cleanly once
    shard_slices: list[dict[str, Any]] = []
    for s_idx in range(n_shards):
        loc = ctx.shard_plan.shards_local[s_idx]
        shard_slices.append(
            {
                "name": ctx.shard_plan.shard_names[s_idx],
                "cost_prior": float(ctx.shard_plan.shard_cost_priors[s_idx]),
                "docs": [ctx.search_docs[i] for i in loc],
                "bytes": [ctx.search_raw_bytes[i] for i in loc],
                "base_nlls": [ctx.search_base_tok_nlls[i] for i in loc],
                "regimes": [ctx.search_regimes[i] for i in loc],
                "doc_ids": [ctx.search_doc_ids[i] for i in loc],
            }
        )

    def _make_shard_probe_fn(s_idx: int) -> Callable[[Any, Any], Any]:
        sl = shard_slices[s_idx]
        sname = str(sl["name"])
        s_cost = float(sl["cost_prior"])
        is_last = s_idx == (n_shards - 1)

        def _run_shard(candidate: Any, state: Any) -> Any:
            t0 = time.perf_counter()
            try:
                expert: ResidualExpert | None = state.scratch.get("expert")
                if expert is None:
                    raise ComplianceViolationError("stage0_guard did not produce a certified ResidualExpert")

                # Fit strictly convex mixer ONCE strictly on `strict_cal` when entering shard_1!
                if "mixer" not in state.scratch:
                    t_cal0 = time.perf_counter()
                    use_joint = (
                        isinstance(expert, CompositeResidualExpert)
                        and len(expert.components) >= 2
                        and precompute_sdocs_fn is None
                    )
                    if use_joint:
                        mixer, fit_info = fit_joint_simplex_residual_mixer(
                            expert,
                            ctx.cal_docs,
                            ctx.cal_base_tok_nlls,
                            bg_f64,
                            candidate_bins=candidate_bins,
                            reg=float(mixer_reg),
                            n_workers=n_workers,
                        )
                    else:
                        cal_pre = (
                            precompute_sdocs_fn(candidate, ctx.cal_docs, "strict_cal")
                            if precompute_sdocs_fn is not None
                            else None
                        )
                        mixer, fit_info = fit_convex_residual_mixer(
                            expert,
                            ctx.cal_docs,
                            ctx.cal_base_tok_nlls,
                            bg_f64,
                            candidate_bins=candidate_bins,
                            reg=float(mixer_reg),
                            precomputed_cal_sdocs=cal_pre,
                            n_workers=n_workers,
                        )
                    cal_dt = time.perf_counter() - t_cal0
                    state.scratch["mixer"] = mixer
                    state.scratch["mixer_fit_info"] = {
                        "best_n_bins": int(fit_info["best_n_bins"]),
                        "bin_mode": str(fit_info.get("bin_mode", "conf")),
                        "is_joint_simplex": bool(is_joint_simplex_mixer(mixer)),
                        "n_experts": int(fit_info.get("n_experts", 1)),
                        "max_kkt_residual": float(fit_info["max_kkt_residual"]),
                        "bin_counts": [int(c) for c in fit_info["bin_counts"]],
                        "cv_nlls": {str(k): float(v) for k, v in fit_info["cv_nlls"].items()},
                        "cal_cpu_s": float(cal_dt),
                    }
                    stage0_cost = float(state.probe_costs.get("stage0_guard", 0.0))
                    state.scratch["acc_cpu_s"] = stage0_cost + cal_dt
                    state.scratch["acc_item_scores"] = {}
                    state.scratch["acc_failures"] = []
                    state.scratch["acc_reg_base"] = {}
                    state.scratch["acc_reg_mix"] = {}
                    state.scratch["acc_reg_bytes"] = {}

                mixer = state.scratch["mixer"]
                t_sc0 = time.perf_counter()
                sh_pre = (
                    precompute_sdocs_fn(candidate, sl["docs"], sname)
                    if precompute_sdocs_fn is not None
                    else None
                )
                sc = score_residual_docs(
                    expert,
                    mixer,
                    sl["docs"],
                    sl["bytes"],
                    sl["base_nlls"],
                    bg_f64,
                    doc_regimes=sl["regimes"],
                    doc_ids=sl["doc_ids"],
                    precomputed_sdocs=sh_pre,
                    top_k_failures=5,
                    n_workers=n_workers,
                )
                sc_dt = time.perf_counter() - t_sc0
                state.scratch["acc_cpu_s"] = float(state.scratch["acc_cpu_s"]) + sc_dt

                # Accumulate exact per-regime byte sums & doc scores across completed shards
                acc_items: dict[str, float] = state.scratch["acc_item_scores"]
                for did, val in sc["item_scores"].items():
                    acc_items[str(did)] = float(val)

                acc_fail: list[dict[str, Any]] = state.scratch["acc_failures"]
                acc_fail.extend(sc["failure_traces"])

                reg_b: dict[str, float] = state.scratch["acc_reg_base"]
                reg_m: dict[str, float] = state.scratch["acc_reg_mix"]
                reg_by: dict[str, int] = state.scratch["acc_reg_bytes"]
                for i_doc, rname in enumerate(sl["regimes"]):
                    reg_b[rname] = reg_b.get(rname, 0.0) + float(sc["per_doc_base_nats"][i_doc])
                    reg_m[rname] = reg_m.get(rname, 0.0) + float(sc["per_doc_mix_nats"][i_doc])
                    reg_by[rname] = reg_by.get(rname, 0) + int(sc["per_doc_bytes"][i_doc])

                v_i = float(sc["millinats_per_byte_gain"])
                if not math.isfinite(v_i):
                    raise ComplianceViolationError(f"{sname} produced non-finite gain {v_i!r}")

                meta: dict[str, Any] = {
                    f"{sname}_regimes": {str(r): round(float(v), 6) for r, v in sc["regime_means"].items()},
                    "eval_cpu_s": round(float(state.scratch["acc_cpu_s"]), 4),
                }
                if is_last:
                    full_reg = {
                        r: round(1000.0 * (reg_b[r] - reg_m[r]) / float(max(reg_by[r], 1)), 6)
                        for r in sorted(reg_by.keys())
                    }
                    acc_fail_sorted = sorted(acc_fail, key=lambda d: (float(d["gain_mnb"]), str(d["doc_id"])))
                    fail_strs = [_format_failure_trace(d) for d in acc_fail_sorted[:5]]
                    spec_d = expert.spec_dict() if hasattr(expert, "spec_dict") and callable(expert.spec_dict) else {}
                    meta["regime_means"] = full_reg
                    meta["item_scores"] = dict(acc_items)
                    meta["failure_traces"] = fail_strs
                    meta["extra"] = {
                        "mixer": mixer.to_dict(),
                        "mixer_fit_info": dict(state.scratch["mixer_fit_info"]),
                        "family": str(getattr(expert, "family", "unknown")),
                        "name": str(getattr(expert, "name", "expert")),
                        "spec": spec_d,
                        "stage0_cert": dict(state.scratch.get("stage0_cert") or {}),
                    }

                return ProbeOutput(
                    values={sname: v_i},
                    cost=s_cost,
                    failed=False,
                    invalid=False,
                    meta=meta,
                )
            except Exception as exc:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                return ProbeOutput(
                    values={},
                    cost=elapsed,
                    failed=True,
                    invalid=True,
                    fail_reason=f"{sname} failed: {type(exc).__name__}: {exc}",
                    meta={"eval_cpu_s": round(float(state.scratch.get("acc_cpu_s", 0.0)) + elapsed, 4)},
                )

        return _run_shard

    shard_fns = [_make_shard_probe_fn(i) for i in range(n_shards)]
    raw_shard_probes = build_chained_shard_probes(
        ctx.shard_plan,
        prefix_depends_on=("stage0_guard",),
        fns=shard_fns,
    )
    shard_probes = [
        Probe(
            name=p.name,
            fn=p.fn,
            cost_prior=float(p.cost_prior),
            depends_on=tuple(p.depends_on),
            is_target=bool(p.is_target),
            shard_weight=p.shard_weight,
            hard_min=p.hard_min,
            hard_max=p.hard_max,
            is_validation=bool(p.is_validation),
            gate_only=bool(p.gate_only),
            description=str(p.description),
        )
        for p in raw_shard_probes
    ]
    policy = AdaptiveVOIPolicy(
        exit_mode="expected_value",
        ev_ratio=float(ev_ratio),
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=4),
        min_warmup=int(min_warmup),
        audit_rate=0.10,
        use_leverage_scaling=True,
        protect_new_context=True,
    )
    return SpecEval(
        [stage0_probe] + shard_probes,
        policy=policy,
        min_warmup=int(min_warmup),
        seed=int(seed),
    )


# ---------------------------------------------------------------------------
# §3 `--mutator-mode structured` (`SpecEvolve` sans-I/O `ask`/`tell`)
# ---------------------------------------------------------------------------


def _canonicalize_spec_for_fp(spec: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(spec.get("kind", "single"))
    if kind == "composite":
        comps = []
        for c in spec.get("components") or []:
            params = {str(k): v for k, v in sorted((c.get("params") or {}).items())}
            # JointSimplexMixerSpec learns optimal per-bin component lambdas on strict_cal,
            # so canonicalize composite fingerprints strictly by (family, params) to prevent no-op duplicates!
            comps.append(
                {
                    "family": str(c["family"]),
                    "params": params,
                }
            )
        comps.sort(key=lambda x: (x["family"], json.dumps(x["params"], sort_keys=True)))
        return {"kind": "composite", "k_max": int(spec.get("k_max", MAX_SPARSE_ROW_NNZ)), "components": comps}
    params = {str(k): v for k, v in sorted((spec.get("params") or {}).items())}
    return {"kind": "single", "family": str(spec["family"]), "params": params}


def structured_spec_fingerprint(cand: Any) -> str:
    payload = cand.payload if hasattr(cand, "payload") else cand
    norm = _canonicalize_spec_for_fp(payload)
    blob = json.dumps(norm, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def structured_spec_niche(cand: Any, _res: Any) -> str:
    payload = cand.payload if hasattr(cand, "payload") else cand
    if str(payload.get("kind", "single")) == "composite":
        fams = sorted({str(c["family"]) for c in (payload.get("components") or [])})
        n_c = len(payload.get("components") or [])
        return f"comp{n_c}:" + "+".join(fams)
    return f"single:{payload.get('family', 'unknown')}"


def structured_spec_context(spec: Mapping[str, Any]) -> str:
    if str(spec.get("kind", "single")) == "composite":
        fams = sorted({str(c["family"]) for c in (spec.get("components") or [])})
        return "comp_" + "_".join(f[:4] for f in fams)
    return str(spec.get("family", "single"))


def structured_spec_similarity(cand_a: Any, cand_b: Any) -> float:
    pa = cand_a.payload if hasattr(cand_a, "payload") else cand_a
    pb = cand_b.payload if hasattr(cand_b, "payload") else cand_b
    na = _canonicalize_spec_for_fp(pa)
    nb = _canonicalize_spec_for_fp(pb)

    def _fams(d: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if d["kind"] == "composite":
            out: dict[str, dict[str, Any]] = {}
            for c in d["components"]:
                out[c["family"]] = c["params"]
            return out
        return {d["family"]: d["params"]}

    fa = _fams(na)
    fb = _fams(nb)
    sa, sb = set(fa.keys()), set(fb.keys())
    union = sa | sb
    if not union:
        return 1.0
    inter = sa & sb
    fam_jac = len(inter) / float(len(union))
    if not inter:
        return 0.0

    # Compare numeric params across shared families
    param_sims: list[float] = []
    for fam in inter:
        p1, p2 = fa[fam], fb[fam]
        keys = sorted(set(p1.keys()) | set(p2.keys()))
        if not keys:
            param_sims.append(1.0)
            continue
        diffs = []
        for k in keys:
            v1 = float(p1.get(k, 0.0))
            v2 = float(p2.get(k, 0.0))
            denom = max(abs(v1), abs(v2), 1.0)
            diffs.append(min(1.0, abs(v1 - v2) / denom))
        param_sims.append(1.0 - float(np.mean(diffs)))
    return float(0.55 * fam_jac + 0.45 * float(np.mean(param_sims)))


_REGIME_FAMILY_HINTS: dict[str, tuple[str, ...]] = {
    "short_dense_entity": ("indoc_suffix_copy", "morph_stem_cache", "fit_trigger_pmi"),
    "short_narrative": ("indoc_suffix_copy", "multiscale_cache", "linear_rkhs"),
    "long_repetitive": ("indoc_suffix_copy", "multiscale_cache", "bursty_py_struct"),
    "long_structured": ("indoc_suffix_copy", "bursty_py_struct", "multiscale_cache"),
}


def _random_explore_spec(rng: np.random.Generator, scale: float = 0.50) -> dict[str, Any]:
    singles = [s for s in default_seed_specs() if s["kind"] == "single"]
    n_comp = int(rng.choice([1, 2, 2, 3, 4]))
    idxs = rng.choice(len(singles), size=n_comp, replace=False).tolist()
    if n_comp == 1:
        base = copy.deepcopy(singles[idxs[0]])
        return mutate_expert_spec(base, rng, scale=scale)
    raw_w = rng.dirichlet(np.ones(n_comp, dtype=np.float64))
    comps = []
    for k, si in enumerate(idxs):
        s_mut = mutate_expert_spec(copy.deepcopy(singles[si]), rng, scale=scale)
        p_mut = s_mut["params"] if s_mut["kind"] == "single" else s_mut["components"][0]["params"]
        fam = s_mut["family"] if s_mut["kind"] == "single" else s_mut["components"][0]["family"]
        comps.append({"family": fam, "params": p_mut, "weight": round(float(raw_w[k]), 6)})
    return {
        "kind": "composite",
        "family": "composite",
        "name": "exp_" + "_".join(str(c["family"])[:4] for c in comps),
        "k_max": MAX_SPARSE_ROW_NNZ,
        "components": comps,
    }


def _propose_structured_spec(
    ctx_p: Any,
    rng: np.random.Generator,
    seen_fps: set[str],
    *,
    max_retries: int = 5,
) -> tuple[dict[str, Any], str]:
    role = str(ctx_p.role)
    parents = list(ctx_p.parents or [])
    vel = float(ctx_p.diversity.get("improvement_velocity", 0.5)) if isinstance(ctx_p.diversity, Mapping) else 0.5
    clustered = bool(ctx_p.diversity.get("clustering_detected", False)) if isinstance(ctx_p.diversity, Mapping) else False

    spec: dict[str, Any] = copy.deepcopy(default_seed_specs()[0])
    hyp = f"structured_{role}_g{ctx_p.generation}_s{ctx_p.slot}"

    for attempt in range(max_retries):
        bump = 1.0 + 0.35 * attempt
        if role == "explore" or bool(ctx_p.hide_champion) or not parents:
            spec = _random_explore_spec(rng, scale=0.45 * bump)
            hyp = f"clean_slate_explore(g{ctx_p.generation},s{ctx_p.slot})"
        elif role == "crossover" and len(parents) >= 2:
            pa = copy.deepcopy(parents[0].candidate.payload)
            pb = copy.deepcopy(parents[1].candidate.payload)
            spec = crossover_expert_specs(pa, pb, rng)
            if attempt > 0:
                spec = mutate_expert_spec(spec, rng, scale=0.22 * bump)
            n_comp_items = len(ctx_p.complementary_items or ())
            hyp = (
                f"crossover({parents[0].candidate.candidate_id} x {parents[1].candidate.candidate_id}, "
                f"comp_items={n_comp_items})"
            )
        elif role == "niche":
            p0 = copy.deepcopy(parents[0].candidate.payload)
            scale = (0.35 if clustered else 0.28) * bump
            spec = mutate_expert_spec(p0, rng, scale=scale)
            # Nudge toward regime-matched family when niche_target is a slice specialist
            nt = str(ctx_p.niche_target or "")
            if nt.startswith("slice:"):
                reg = nt[len("slice:") :]
                hints = _REGIME_FAMILY_HINTS.get(reg)
                if hints and float(rng.random()) < 0.35:
                    singles = {s["family"]: s for s in default_seed_specs() if s["kind"] == "single"}
                    hint_fam = str(rng.choice(list(hints)))
                    if hint_fam in singles:
                        spec = crossover_expert_specs(spec, singles[hint_fam], rng)
            hyp = f"niche_mutate({nt or 'niche'} from {parents[0].candidate.candidate_id})"
        else:  # exploit
            p0 = copy.deepcopy(parents[0].candidate.payload)
            base_scale = 0.18 if (vel > 0.25 and not clustered) else 0.32
            spec = mutate_expert_spec(p0, rng, scale=base_scale * bump)
            hyp = f"exploit_refine({parents[0].candidate.candidate_id}, scale={base_scale * bump:.2f})"

        spec["name"] = f"st_g{ctx_p.generation:02d}_s{ctx_p.slot:02d}_{role[:4]}"
        fp = structured_spec_fingerprint(spec)
        if fp not in seen_fps:
            return spec, hyp

    return spec, hyp


def _extract_ranked_finalists_from_specevolve(
    evo: Any,
    *,
    mutator_mode: str,
    max_keep: int = 10,
) -> list[dict[str, Any]]:
    valid = [
        e
        for e in evo.history
        if (not e.result.invalid) and (not e.result.exited_early) and (e.score is not None)
    ]
    valid.sort(key=lambda e: float(e.score), reverse=True)
    out: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    for e in valid:
        extra = dict(e.result.meta.get("extra") or {})
        if mutator_mode == "structured":
            fp = structured_spec_fingerprint(e.candidate.payload)
        else:
            fp = hashlib.sha256(" ".join(str(e.candidate.payload).split()).encode("utf-8")).hexdigest()
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        rec: dict[str, Any] = {
            "candidate_id": str(e.candidate.candidate_id),
            "mutator_mode": str(mutator_mode),
            "generation": int(e.generation),
            "role": str(e.role),
            "niche": str(e.niche),
            "search_score_mnb": float(e.score),
            "regime_means": {str(k): float(v) for k, v in e.slice_scores.items()},
            "fingerprint": fp,
            "mixer": extra.get("mixer"),
            "mixer_fit_info": extra.get("mixer_fit_info"),
            "family": extra.get("family"),
            "stage0_cert": extra.get("stage0_cert"),
            "hypothesis": str(e.candidate.hypothesis or ""),
        }
        if mutator_mode == "structured":
            rec["spec"] = copy.deepcopy(e.candidate.payload)
        else:
            rec["code"] = str(e.candidate.payload)
            rec["spec"] = extra.get("spec")
        out.append(rec)
        if len(out) >= int(max_keep):
            break
    return out


def run_structured_discovery(
    ctx: DiscoveryContext,
    *,
    out_dir: str | Path,
    generations: int = 12,
    batch_size: int = 4,
    seed: int = 20261201,
    ev_ratio: float = 0.25,
    resume: bool = True,
    n_workers: int = 4,
    min_warmup: int = 6,
) -> dict[str, Any]:
    """Run `--mutator-mode structured` via sans-I/O `SpecEvolve` `ask`/`tell` + `evaluate_via_speceval`."""
    t_start = time.perf_counter()
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ep = _import_epistemic_runtime()
    Candidate = ep["Candidate"]
    SpecEvolve = ep["SpecEvolve"]
    evaluate_via_speceval = ep["evaluate_via_speceval"]

    def _resolve_spec_expert(spec_payload: Any, _state: Any) -> tuple[ResidualExpert, str | None]:
        if not isinstance(spec_payload, Mapping):
            raise ComplianceViolationError(f"Expected ExpertSpec dict, got {type(spec_payload).__name__}")
        expert = build_expert_from_spec(dict(spec_payload), ctx.pack)
        return expert, None

    se = build_stage_b_speceval(
        ctx,
        resolve_expert=_resolve_spec_expert,
        ev_ratio=ev_ratio,
        min_warmup=min_warmup,
        seed=seed,
        n_workers=n_workers,
    )

    journal_path = od / "specevolve_journal.jsonl"
    state_path = od / "structured_state.json"
    can_resume = bool(resume and journal_path.is_file() and state_path.is_file())
    if not can_resume:
        for stale in (journal_path, Path(f"{journal_path}.speceval.jsonl"), state_path):
            if stale.is_file():
                stale.unlink()

    evo = SpecEvolve(
        se,
        seeds=None,  # Seeds driven explicitly through evaluate_via_speceval(..., force_full_eval=True)!
        batch_size=int(batch_size),
        auto_ast_niches=False,
        niche_fn=structured_spec_niche,
        slice_scores_fn=lambda _c, r: r.meta.get("regime_means"),
        item_scores_fn=lambda _c, r: r.meta.get("item_scores"),
        failure_traces_fn=lambda _c, r: r.meta.get("failure_traces"),
        fingerprint_fn=structured_spec_fingerprint,
        similarity_fn=structured_spec_similarity,
        journal_path=journal_path,
        resume=can_resume,
        seed=int(seed),
    )

    shard_regime_elites: dict[str, dict[str, float]] = {}
    completed_generations = 0
    n_specialist_rescues = 0
    n_new_evals = 0
    rng = np.random.default_rng(int(seed))

    if can_resume:
        st = json.loads(state_path.read_text(encoding="utf-8"))
        completed_generations = int(st.get("completed_generations", 0))
        n_specialist_rescues = int(st.get("n_specialist_rescues", 0))
        shard_regime_elites = {
            str(stage): {str(r): float(v) for r, v in regs.items()}
            for stage, regs in (st.get("shard_regime_elites") or {}).items()
            if isinstance(regs, Mapping)
        }
        # Advance deterministic RNG cleanly to match resumed generation
        rng = np.random.default_rng(int(seed) + 1009 * completed_generations)
        # Re-hydrate shard_regime_elites from journal entries too in case of mid-gen crash
        for e in evo.history:
            if not e.result.invalid and not e.result.exited_early and e.score is not None:
                _update_shard_regime_elites(shard_regime_elites, e.result.meta)

    seen_cids = {str(e.candidate.candidate_id) for e in evo.history}
    seen_fps = {structured_spec_fingerprint(e.candidate.payload) for e in evo.history}

    # 1. Seed Phase (8 diverse specs across all 5 families + 3 pairwise/triple composites)
    for idx_s, seed_spec in enumerate(default_seed_specs()):
        cid = f"seed_{idx_s:02d}_{seed_spec['name']}"
        if cid in seen_cids:
            continue
        ctx_lbl = structured_spec_context(seed_spec)
        cand = Candidate(
            payload=copy.deepcopy(seed_spec),
            candidate_id=cid,
            context=ctx_lbl,
            hypothesis=f"canonical_seed:{seed_spec['name']}",
            meta={"source": "seed", "family": seed_spec.get("family")},
        )
        res = evaluate_via_speceval(
            se,
            cand.payload,
            candidate_id=cid,
            context=ctx_lbl,
            force_full_eval=True,
        )
        n_new_evals += 1
        if not res.invalid and not res.exited_early and res.score is not None:
            _update_shard_regime_elites(shard_regime_elites, res.meta)
        evo.tell(
            cand,
            res,
            role="seed",
            generation=0,
            slice_scores=res.meta.get("regime_means"),
            item_scores=res.meta.get("item_scores"),
            failure_traces=res.meta.get("failure_traces"),
        )
        seen_cids.add(cid)
        seen_fps.add(structured_spec_fingerprint(cand.payload))

    def _persist_structured_state(done_gen: int) -> None:
        _atomic_write_json(
            state_path,
            {
                "mutator_mode": "structured",
                "base_split": ctx.base_split,
                "base_arm": ctx.base_arm,
                "seed": int(seed),
                "completed_generations": int(done_gen),
                "n_specialist_rescues": int(n_specialist_rescues),
                "shard_regime_elites": shard_regime_elites,
                "best_score_mnb": float(evo.best_entry.score) if evo.best_entry and evo.best_entry.score is not None else None,
            },
        )

    _persist_structured_state(completed_generations)

    # 2. Sans-I/O SpecEvolve ask -> evaluate_via_speceval(..., specialist_shard_elites=...) -> tell
    for gen in range(completed_generations + 1, int(generations) + 1):
        evo._gen_start_best = evo._best_score
        contexts = evo.ask(batch_size=int(batch_size), generation=gen)
        for ctx_p in contexts:
            spec, hyp = _propose_structured_spec(ctx_p, rng, seen_fps)
            cid = f"gen{gen:02d}_s{ctx_p.slot:02d}_{ctx_p.role[:4]}"
            while cid in seen_cids:
                cid = cid + "_r"
            ctx_lbl = structured_spec_context(spec)
            cand = Candidate(
                payload=spec,
                candidate_id=cid,
                context=ctx_lbl,
                hypothesis=hyp,
                meta={"role": ctx_p.role, "generation": gen, "niche_target": ctx_p.niche_target},
            )
            res = evaluate_via_speceval(
                se,
                cand.payload,
                candidate_id=cid,
                context=ctx_lbl,
                specialist_shard_elites=shard_regime_elites or None,
            )
            n_new_evals += 1
            if res.meta.get("specialist_rescued"):
                n_specialist_rescues += 1
            if not res.invalid and not res.exited_early and res.score is not None:
                _update_shard_regime_elites(shard_regime_elites, res.meta)
            evo.tell(
                cand,
                res,
                role=ctx_p.role,
                generation=gen,
                slice_scores=res.meta.get("regime_means"),
                item_scores=res.meta.get("item_scores"),
                failure_traces=res.meta.get("failure_traces"),
                niche_target=ctx_p.niche_target,
            )
            seen_cids.add(cid)
            seen_fps.add(structured_spec_fingerprint(cand.payload))

        evo._update_velocity_after_generation()
        completed_generations = gen
        _persist_structured_state(completed_generations)

    evo_sum = evo.summary(stopped_reason="completed_generations")
    finalists = _extract_ranked_finalists_from_specevolve(evo, mutator_mode="structured", max_keep=10)
    anatomy = compute_search_residual_anatomy(ctx)
    results = {
        "runner": "run_epistemic_discovery.py",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mutator_mode": "structured",
        "mode": ctx.mode,
        "base_split": ctx.base_split,
        "base_arm": ctx.base_arm,
        "bpe_sha256": ctx.bpe_sha256,
        "partition_name": ctx.partition.name,
        "partition_sha256": ctx.partition.manifest_sha256,
        "n_cal_docs": len(ctx.cal_docs),
        "n_search_docs": len(ctx.search_docs),
        "n_confirm_docs_sealed": len(ctx.partition.confirm_indices),
        "confirm_touched": False,
        "auto_ast_niches": False,
        "search_residual_anatomy": anatomy,
        "seed": int(seed),
        "generations_requested": int(generations),
        "generations_completed": int(completed_generations),
        "batch_size": int(batch_size),
        "resumed": bool(can_resume),
        "n_new_evals_this_call": int(n_new_evals),
        "n_total_history": len(evo.history),
        "n_valid_full": sum(1 for e in evo.history if not e.result.invalid and not e.result.exited_early),
        "n_early_exits": sum(1 for e in evo.history if e.result.exited_early),
        "n_invalid": sum(1 for e in evo.history if e.result.invalid),
        "n_specialist_rescues": int(n_specialist_rescues),
        "n_niches": len(evo_sum.elites),
        "n_pareto_front": len(evo_sum.pareto_front),
        "best_candidate_id": finalists[0]["candidate_id"] if finalists else None,
        "best_search_score_mnb": finalists[0]["search_score_mnb"] if finalists else None,
        "best_regime_means": finalists[0]["regime_means"] if finalists else {},
        "shard_regime_elites": shard_regime_elites,
        "speceval_stats": dict(evo_sum.eval_stats),
        "role_counts": dict(evo_sum.role_counts),
        "role_improvements": dict(evo_sum.role_improvements),
        "wall_secs": round(time.perf_counter() - t_start, 3),
        "top_finalists": finalists[:5],
    }
    _atomic_write_json(od / "best_finalists.json", finalists)
    _atomic_write_json(od / "discovery_results.json", results)
    _atomic_write_text(od / "summary.md", render_discovery_summary_md(results, promo=None))
    return results


# ---------------------------------------------------------------------------
# §4 `--mutator-mode llm` (`AbacusResidualDomainAdapter` + `EpistemicEvolution`)
# ---------------------------------------------------------------------------


def make_openai_compat_llm_fn(
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    model: str = "local-model",
    api_key_env: str = "",
    timeout_s: float = 120.0,
    max_tokens: int = 4096,
) -> Callable[[str, str, str], str]:
    """Stdlib OpenAI-compatible HTTP `LLMFn(user_prompt, system_prompt, effort) -> text`."""
    ep = _import_epistemic_runtime()
    ReplyCutOff = ep["ReplyCutOff"]
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _call(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
        eff_temp = 0.25 if effort == "low" else (0.55 if effort == "high" else 0.40)
        eff_max_tok = int(max_tokens if effort != "low" else min(max_tokens, 2048))
        body = {
            "model": str(model),
            "messages": [
                {"role": "system", "content": str(system_prompt)},
                {"role": "user", "content": str(user_prompt)},
            ],
            "temperature": eff_temp,
            "max_tokens": eff_max_tok,
        }
        headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(str(api_key_env), "").strip()
            if key:
                headers["Authorization"] = f"Bearer {key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:400]
            raise RuntimeError(f"LLM endpoint HTTP {exc.code} at {endpoint}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"LLM request to {endpoint} failed: {exc}") from exc

        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            raise ReplyCutOff("LLM returned empty choices list")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        finish_reason = str(choices[0].get("finish_reason") or "")
        if finish_reason == "length" and not content.strip():
            raise ReplyCutOff("LLM hit max_tokens with empty content")
        return content

    return _call


# Restricted in-process allowlisted importer matching `epistemic_guard._SANDBOX_WORKER_DRIVER`
_RESTRICTED_ALLOWED_MODULES: dict[str, Any] = {
    "bisect": bisect,
    "collections": collections,
    "copy": copy,
    "functools": functools,
    "heapq": heapq,
    "itertools": itertools,
    "json": json,
    "math": math,
    "numpy": np,
    "operator": operator,
    "statistics": statistics,
}


def _restricted_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0:
        raise ImportError("Relative imports are forbidden")
    if name in _RESTRICTED_ALLOWED_MODULES:
        mod = _RESTRICTED_ALLOWED_MODULES[name]
    else:
        raise ImportError(f"Module {name!r} is forbidden")
    if fromlist:
        for item in fromlist:
            if not hasattr(mod, item):
                raise ImportError(f"Cannot import {item!r} from {name!r}")
        return mod
    return _RESTRICTED_ALLOWED_MODULES.get(name.split(".")[0], mod)


_RESTRICTED_BUILTINS: dict[str, Any] = {
    "__build_class__": __build_class__,
    "__import__": _restricted_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "bytes": bytes,
    "bytearray": bytearray,
    "callable": callable,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hash": hash,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "object": object,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "AssertionError": AssertionError,
}


def _build_readonly_llm_expert_inputs(ctx: DiscoveryContext) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build read-only `FitArtifactPack` context arrays for sandbox & restricted LLM expert execution."""
    p = ctx.pack
    meta = {
        "vocab_size": int(p.vocab_size),
        "split_name": str(p.split_name),
        "d_r": int(p.d_r),
    }
    raw_arrs: dict[str, np.ndarray] = {
        "bg_probs": np.array(p.bg_probs, dtype=np.float64, copy=True),
        "idf": np.array(p.idf, dtype=np.float64, copy=True),
        "tok_counts": np.array(p.tok_counts, dtype=np.int64, copy=True),
        "u_proj_f32": np.array(p.u_proj_f64, dtype=np.float32, copy=True),
        "v_proj_f32": np.array(p.v_proj_f64, dtype=np.float32, copy=True),
        "tok_to_stem": np.array(p.tok_to_stem, dtype=np.int32, copy=True),
        "stem_offsets": np.array(p.stem_offsets, dtype=np.int32, copy=True),
        "stem_members": np.array(p.stem_members, dtype=np.int32, copy=True),
        "stem_cond_p": np.array(p.stem_cond_p, dtype=np.float64, copy=True),
        "is_newline": np.array(p.is_newline, dtype=np.uint8, copy=True),
        "is_heading_delim": np.array(p.is_heading_delim, dtype=np.uint8, copy=True),
        "is_year_tok": np.array(p.is_year_tok, dtype=np.uint8, copy=True),
        "year_val": np.array(p.year_val, dtype=np.int32, copy=True),
        "year_to_tok": np.array(p.year_to_tok, dtype=np.int32, copy=True),
        "is_open_delim": np.array(p.is_open_delim, dtype=np.uint8, copy=True),
        "open_to_close_id": np.array(p.open_to_close_id, dtype=np.int32, copy=True),
        "is_close_delim": np.array(p.is_close_delim, dtype=np.uint8, copy=True),
        "top_content_pool": np.array(p.top_content_pool, dtype=np.int32, copy=True),
    }
    for arr in raw_arrs.values():
        arr.setflags(write=False)
    return meta, raw_arrs


def _build_readonly_llm_diagnostic_inputs(ctx: DiscoveryContext) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build read-only diagnostic sandbox context strictly over `strict_cal` + `strict_search` (ZERO confirm!)."""
    meta, arrs = _build_readonly_llm_expert_inputs(ctx)
    n_cal_cap = min(len(ctx.cal_docs), 16)
    n_sea_cap = min(len(ctx.search_docs), 32)
    diag_meta = {
        **meta,
        "base_arm": str(ctx.base_arm),
        "n_cal_docs": n_cal_cap,
        "n_search_docs": n_sea_cap,
        "search_regimes": [str(r) for r in ctx.search_regimes[:n_sea_cap]],
        "search_doc_ids": [int(i) for i in ctx.search_doc_ids[:n_sea_cap]],
        "search_raw_bytes": [int(b) for b in ctx.search_raw_bytes[:n_sea_cap]],
    }
    diag_arrs = dict(arrs)
    for i in range(n_cal_cap):
        a_tok = np.array(ctx.cal_docs[i], dtype=np.int32, copy=True)
        a_nll = np.array(ctx.cal_base_tok_nlls[i], dtype=np.float64, copy=True)
        a_tok.setflags(write=False)
        a_nll.setflags(write=False)
        diag_arrs[f"cal_doc_{i}"] = a_tok
        diag_arrs[f"cal_base_nll_{i}"] = a_nll
    for i in range(n_sea_cap):
        a_tok = np.array(ctx.search_docs[i], dtype=np.int32, copy=True)
        a_nll = np.array(ctx.search_base_tok_nlls[i], dtype=np.float64, copy=True)
        a_tok.setflags(write=False)
        a_nll.setflags(write=False)
        diag_arrs[f"search_doc_{i}"] = a_tok
        diag_arrs[f"search_base_nll_{i}"] = a_nll
    return diag_meta, diag_arrs


def instantiate_sandbox_verified_llm_expert(
    code: str,
    ctx: DiscoveryContext,
    *,
    timeout_s: float = 30.0,
) -> ResidualExpert:
    """Verify AST + isolated subprocess sandbox FIRST, then instantiate in restricted namespace for RT=PASS."""
    assert_source_ast_clean(code)
    meta, arrs = _build_readonly_llm_expert_inputs(ctx)
    rt_slices = [np.ascontiguousarray(d[:512], dtype=np.int32) for d in ctx.cal_docs[:2]]
    sb = run_llm_expert_sandbox(
        code,
        mode="expert",
        context_meta=meta,
        context_arrays=arrs,
        bg_probs=ctx.pack.bg_probs,
        eval_docs=rt_slices,
        timeout_s=float(timeout_s),
        verify_stream=True,
    )
    if not sb.ok:
        raise ComplianceViolationError(f"Subprocess sandbox rejected LLM expert: {sb.error}")

    # Sandbox proved AST safety, finite runtime, sparse contract & stream parity on rt_slices.
    # Instantiate with identical restricted builtins & read-only context for full-V RT certification.
    context_dict: dict[str, Any] = dict(meta)
    context_dict["arrays"] = arrs
    for k, v in arrs.items():
        if k not in context_dict:
            context_dict[k] = v

    env: dict[str, Any] = {
        "__builtins__": _RESTRICTED_BUILTINS,
        "__name__": "abacus_llm_expert",
        "SparseProbRow": SparseProbRow,
        "SparseProbDoc": SparseProbDoc,
        "np": np,
        "math": math,
    }
    compiled = compile(code, "<llm_expert>", "exec")
    exec(compiled, env, env)
    builder = env.get("build_expert") or env.get("create_expert")
    if not callable(builder):
        raise ComplianceViolationError("LLM expert must define build_expert(context) -> ResidualExpert")
    expert = builder(context_dict)
    if not isinstance(expert, ResidualExpert):
        raise ComplianceViolationError(f"build_expert returned {type(expert).__name__}, not ResidualExpert")
    return expert


_LLM_SEED_1_RECENCY_CODE: str = '''import math
import numpy as np


class DecayedRecencyCacheExpert:
    name = "llm_seed_recency_cache"
    family = "llm_recency_cache"

    def __init__(self, idf, gamma=0.985, w_bi=0.45, alpha_mass=0.72, k_max=48):
        self.idf = idf
        self.gamma = float(gamma)
        self.w_bi = float(w_bi)
        self.alpha_mass = float(alpha_mass)
        self.k_max = int(k_max)

    def spec_dict(self):
        return {
            "family": self.family,
            "gamma": self.gamma,
            "w_bi": self.w_bi,
            "alpha_mass": self.alpha_mass,
            "k_max": self.k_max,
        }

    def new_stream_state(self):
        return {"uni": {}, "bi": {}, "prev": -1, "scale": 1.0}

    def step_predict(self, state, bg_probs):
        uni = state["uni"]
        if not uni:
            return SparseProbRow(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                0.0,
                0.0,
                0,
            )
        scores = {}
        scale = state["scale"]
        for tid, raw_v in uni.items():
            scores[tid] = (raw_v * scale) * (1.0 - self.w_bi)
        prev = state["prev"]
        if prev >= 0 and prev in state["bi"]:
            for nxt, bv in state["bi"][prev].items():
                scores[nxt] = scores.get(nxt, 0.0) + (bv * scale) * self.w_bi
        tot = 0.0
        for v in scores.values():
            if v > 0.0:
                tot += v
        if tot <= 1e-30:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k_max]
        ranked.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in ranked], dtype=np.int32)
        probs = np.array([(v / tot) * self.alpha_mass for _, v in ranked], dtype=np.float64)
        mass = float(probs.sum())
        if mass > 1.0:
            probs *= (1.0 - 1e-13) / mass
            mass = float(probs.sum())
        return SparseProbRow(ids, probs, mass, float(probs.max()), 1)

    def step_observe(self, state, tok_id):
        t = int(tok_id)
        state["scale"] *= self.gamma
        if state["scale"] < 1e-100:
            s = state["scale"]
            state["uni"] = {k: v * s for k, v in state["uni"].items() if v * s > 1e-30}
            for pk in list(state["bi"].keys()):
                d = {k: v * s for k, v in state["bi"][pk].items() if v * s > 1e-30}
                if d:
                    state["bi"][pk] = d
                else:
                    del state["bi"][pk]
            state["scale"] = 1.0
        inv_s = 1.0 / state["scale"]
        w = float(self.idf[t])
        state["uni"][t] = state["uni"].get(t, 0.0) + w * inv_s
        prev = state["prev"]
        if prev >= 0:
            sub = state["bi"].get(prev)
            if sub is None:
                sub = {}
                state["bi"][prev] = sub
            sub[t] = sub.get(t, 0.0) + (1.0 + 0.5 * w) * inv_s
        state["prev"] = t

    def predict_doc_dist(self, doc_tokens, bg_probs):
        T = len(doc_tokens)
        offsets = np.zeros(T + 1, dtype=np.int32)
        ids_l = []
        probs_l = []
        mass = np.zeros(T, dtype=np.float64)
        fmax = np.zeros(T, dtype=np.float64)
        fact = np.zeros(T, dtype=np.uint8)
        st = self.new_stream_state()
        nnz = 0
        for t in range(T):
            row = self.step_predict(st, bg_probs)
            m = len(row.ids)
            if m > 0:
                ids_l.append(row.ids)
                probs_l.append(row.probs)
                nnz += m
            offsets[t + 1] = nnz
            mass[t] = row.mass
            fmax[t] = row.feat_max_p
            fact[t] = row.feat_active
            self.step_observe(st, int(doc_tokens[t]))
        ids_all = np.concatenate(ids_l) if ids_l else np.empty(0, dtype=np.int32)
        probs_all = np.concatenate(probs_l) if probs_l else np.empty(0, dtype=np.float64)
        return SparseProbDoc(T, offsets, ids_all, probs_all, mass, fmax, fact)


def build_expert(context):
    return DecayedRecencyCacheExpert(context["idf"])
'''

_LLM_SEED_2_STEM_CODE: str = '''import math
import numpy as np


class StemExpansionCacheExpert:
    name = "llm_seed_stem_cache"
    family = "llm_stem_cache"

    def __init__(self, tok_to_stem, stem_offsets, stem_members, stem_cond_p, idf, gamma=0.992, alpha_mass=0.60, k_max=48):
        self.tok_to_stem = tok_to_stem
        self.stem_offsets = stem_offsets
        self.stem_members = stem_members
        self.stem_cond_p = stem_cond_p
        self.idf = idf
        self.gamma = float(gamma)
        self.alpha_mass = float(alpha_mass)
        self.k_max = int(k_max)

    def spec_dict(self):
        return {"family": self.family, "gamma": self.gamma, "alpha_mass": self.alpha_mass, "k_max": self.k_max}

    def new_stream_state(self):
        return {"stems": {}, "seen": set(), "scale": 1.0}

    def step_predict(self, state, bg_probs):
        stems = state["stems"]
        if not stems:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        top_st = sorted(stems.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        scores = {}
        seen = state["seen"]
        for sid, sval in top_st:
            o0 = int(self.stem_offsets[sid])
            o1 = int(self.stem_offsets[sid + 1])
            for j in range(o0, o1):
                tid = int(self.stem_members[j])
                boost = 1.6 if tid not in seen else 1.0
                scores[tid] = scores.get(tid, 0.0) + sval * float(self.stem_cond_p[j]) * boost
        tot = sum(scores.values())
        if tot <= 1e-30:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k_max]
        ranked.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in ranked], dtype=np.int32)
        probs = np.array([(v / tot) * self.alpha_mass for _, v in ranked], dtype=np.float64)
        mass = float(probs.sum())
        if mass > 1.0:
            probs *= (1.0 - 1e-13) / mass
            mass = float(probs.sum())
        return SparseProbRow(ids, probs, mass, float(probs.max()), 1)

    def step_observe(self, state, tok_id):
        t = int(tok_id)
        state["seen"].add(t)
        state["scale"] *= self.gamma
        if state["scale"] < 1e-100:
            s = state["scale"]
            state["stems"] = {k: v * s for k, v in state["stems"].items() if v * s > 1e-30}
            state["scale"] = 1.0
        sid = int(self.tok_to_stem[t])
        if sid >= 0:
            state["stems"][sid] = state["stems"].get(sid, 0.0) + float(self.idf[t]) / state["scale"]

    def predict_doc_dist(self, doc_tokens, bg_probs):
        T = len(doc_tokens)
        offsets = np.zeros(T + 1, dtype=np.int32)
        ids_l = []
        probs_l = []
        mass = np.zeros(T, dtype=np.float64)
        fmax = np.zeros(T, dtype=np.float64)
        fact = np.zeros(T, dtype=np.uint8)
        st = self.new_stream_state()
        nnz = 0
        for t in range(T):
            row = self.step_predict(st, bg_probs)
            m = len(row.ids)
            if m > 0:
                ids_l.append(row.ids)
                probs_l.append(row.probs)
                nnz += m
            offsets[t + 1] = nnz
            mass[t] = row.mass
            fmax[t] = row.feat_max_p
            fact[t] = row.feat_active
            self.step_observe(st, int(doc_tokens[t]))
        ids_all = np.concatenate(ids_l) if ids_l else np.empty(0, dtype=np.int32)
        probs_all = np.concatenate(probs_l) if probs_l else np.empty(0, dtype=np.float64)
        return SparseProbDoc(T, offsets, ids_all, probs_all, mass, fmax, fact)


def build_expert(context):
    return StemExpansionCacheExpert(
        context["tok_to_stem"],
        context["stem_offsets"],
        context["stem_members"],
        context["stem_cond_p"],
        context["idf"],
    )
'''

_LLM_SEED_3_CENTROID_CODE: str = '''import math
import numpy as np


class LinearCentroidExpert:
    name = "llm_seed_linear_centroid"
    family = "llm_linear_centroid"

    def __init__(self, u_proj, v_proj, idf, top_pool, gamma=0.99, tau=5.0, alpha_mass=0.55, k_max=32):
        self.u_proj = np.asarray(u_proj, dtype=np.float64)
        self.v_proj = np.asarray(v_proj, dtype=np.float64)
        self.idf = idf
        self.top_pool = [int(x) for x in top_pool[:32]]
        self.d_r = int(self.u_proj.shape[1])
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.alpha_mass = float(alpha_mass)
        self.k_max = int(k_max)

    def spec_dict(self):
        return {"family": self.family, "gamma": self.gamma, "tau": self.tau, "alpha_mass": self.alpha_mass}

    def new_stream_state(self):
        return {"cent": np.zeros(self.d_r, dtype=np.float64), "z": 0.0, "recent": []}

    def step_predict(self, state, bg_probs):
        if state["z"] <= 1e-12:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        q = state["cent"] / state["z"]
        nrm = float(np.sqrt(np.dot(q, q)))
        if nrm <= 1e-12:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        q = q / nrm
        cands = []
        seen = set()
        for tid in state["recent"]:
            if tid not in seen:
                seen.add(tid)
                cands.append(tid)
        for tid in self.top_pool:
            if tid not in seen and len(cands) < 64:
                seen.add(tid)
                cands.append(tid)
        if not cands:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        c_arr = np.array(cands, dtype=np.int32)
        dots = self.v_proj[c_arr] @ q
        logits = self.tau * dots
        m_log = float(logits.max())
        ws = np.exp(logits - m_log)
        tot = float(ws.sum())
        if tot <= 1e-30:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        pairs = [(int(c_arr[i]), float(ws[i]) / tot * self.alpha_mass) for i in range(len(c_arr))]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        pairs = pairs[: self.k_max]
        pairs.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in pairs], dtype=np.int32)
        probs = np.array([v for _, v in pairs], dtype=np.float64)
        mass = float(probs.sum())
        if mass > 1.0:
            probs *= (1.0 - 1e-13) / mass
            mass = float(probs.sum())
        return SparseProbRow(ids, probs, mass, float(probs.max()), 1)

    def step_observe(self, state, tok_id):
        t = int(tok_id)
        w = float(self.idf[t])
        state["cent"] = state["cent"] * self.gamma + w * self.u_proj[t]
        state["z"] = state["z"] * self.gamma + w
        rec = state["recent"]
        rec.append(t)
        if len(rec) > 48:
            del rec[0]

    def predict_doc_dist(self, doc_tokens, bg_probs):
        T = len(doc_tokens)
        offsets = np.zeros(T + 1, dtype=np.int32)
        ids_l = []
        probs_l = []
        mass = np.zeros(T, dtype=np.float64)
        fmax = np.zeros(T, dtype=np.float64)
        fact = np.zeros(T, dtype=np.uint8)
        st = self.new_stream_state()
        nnz = 0
        for t in range(T):
            row = self.step_predict(st, bg_probs)
            m = len(row.ids)
            if m > 0:
                ids_l.append(row.ids)
                probs_l.append(row.probs)
                nnz += m
            offsets[t + 1] = nnz
            mass[t] = row.mass
            fmax[t] = row.feat_max_p
            fact[t] = row.feat_active
            self.step_observe(st, int(doc_tokens[t]))
        ids_all = np.concatenate(ids_l) if ids_l else np.empty(0, dtype=np.int32)
        probs_all = np.concatenate(probs_l) if probs_l else np.empty(0, dtype=np.float64)
        return SparseProbDoc(T, offsets, ids_all, probs_all, mass, fmax, fact)


def build_expert(context):
    return LinearCentroidExpert(
        context["u_proj_f32"],
        context["v_proj_f32"],
        context["idf"],
        context["top_content_pool"],
    )
'''


class AbacusResidualDomainAdapter:
    """`DomainAdapter` + `build_speceval` bridging `EpistemicEvolution` to Abacus v2 (`§4.2`)."""

    def __init__(
        self,
        ctx: DiscoveryContext,
        *,
        ev_ratio: float = 0.25,
        seed: int = 20261201,
        n_workers: int = 4,
        sandbox_timeout_s: float = 30.0,
        sandbox_shards: bool = True,
        min_warmup: int = 4,
    ) -> None:
        self.ctx = ctx
        self.ev_ratio = float(ev_ratio)
        self.seed = int(seed)
        self.n_workers = int(n_workers)
        self.sandbox_timeout_s = float(sandbox_timeout_s)
        self.sandbox_shards = bool(sandbox_shards)
        self.min_warmup = int(min_warmup)

        self._expert_meta, self._expert_arrays = _build_readonly_llm_expert_inputs(ctx)
        self._diag_meta, self._diag_arrays = _build_readonly_llm_diagnostic_inputs(ctx)
        self._se: Any = None
        self._seed_records: list[Any] | None = None
        self._seed_pairs: list[tuple[Any, Any]] | None = None

    @property
    def domain_name(self) -> str:
        return f"abacus_v2_residual_{self.ctx.base_split}_{self.ctx.base_arm}"

    @property
    def regime_names(self) -> list[str]:
        return list(REGIME_NAMES)

    @property
    def regime_weights(self) -> dict[str, float]:
        reg_b: dict[str, int] = {r: 0 for r in REGIME_NAMES}
        for reg, nb in zip(self.ctx.search_regimes, self.ctx.search_raw_bytes):
            reg_b[str(reg)] = reg_b.get(str(reg), 0) + int(nb)
        tot = float(max(sum(reg_b.values()), 1))
        return {r: float(reg_b[r]) / tot for r in REGIME_NAMES}

    @property
    def domain_system_prompt(self) -> str:
        return (
            "You are designing a STRICTLY NON-NEURAL (Tier-1) causal residual language-modeling expert "
            "for Abacus v2 (WikiText-103 ByteBPE, V="
            f"{self.ctx.bpe.vocab_size}, base={self.ctx.base_arm}).\n"
            "HARD RULES (Stage-0 fail-closed AST + RT=PASS gate):\n"
            "1. ZERO neural networks, ZERO torch/jax/keras/tensorflow/sklearn.neural_network, ZERO backprop/SGD.\n"
            "2. ZERO filesystem/network/system I/O (`os`, `sys`, `io`, `open`, `pathlib`, `subprocess`, `np.load`, `eval`, `exec`, dunders).\n"
            "3. Define `def build_expert(context):` returning an object implementing:\n"
            "   - `name: str`, `family: str`, `spec_dict() -> dict`\n"
            "   - `predict_doc_dist(doc_tokens, bg_probs) -> SparseProbDoc`\n"
            "   - `new_stream_state()`, `step_predict(state, bg_probs) -> SparseProbRow`, `step_observe(state, tok_id)`\n"
            "4. `SparseProbRow(ids, probs, mass, feat_max_p, feat_active)` and `SparseProbDoc` are pre-imported in globals.\n"
            "   - Every row MUST have <= 128 strictly ascending unique token `ids` in `[0, V)`, finite `probs >= 0`, "
            "exact `mass == float(probs.sum()) <= 1.0`, `feat_active = 1 if m > 0 else 0`, `feat_max_p = max(probs)`.\n"
            "   - `predict_doc_dist` MUST be bit-identical (`0.0` ULP) to sequential `step_predict`/`step_observe` and strictly causal!\n"
            "5. Available read-only `context` arrays: `bg_probs`, `idf`, `tok_counts`, `u_proj_f32`, `v_proj_f32`, "
            "`tok_to_stem`, `stem_offsets`, `stem_members`, `stem_cond_p`, `is_newline`, `is_heading_delim`, "
            "`is_year_tok`, `year_val`, `year_to_tok`, `is_open_delim`, `open_to_close_id`, `is_close_delim`, `top_content_pool`.\n"
            "Score is byte-weighted millinats/B gain over the frozen base model (higher is better; 0.0 = no-op)."
        )

    @property
    def diagnostic_api_docs(self) -> str:
        return (
            "Write `def run_diagnostic(context) -> dict:` using ONLY `math`, `numpy`, and stdlib containers.\n"
            "Read-only `context` keys (strictly `strict_cal` and `strict_search` subsets; hold-out is physically absent):\n"
            "- `n_cal_docs`, `n_search_docs`, `search_regimes`, `search_doc_ids`, `search_raw_bytes`, `vocab_size`, `d_r`\n"
            "- `cal_doc_{i}`, `cal_base_nll_{i}` (`i < n_cal_docs`)\n"
            "- `search_doc_{i}`, `search_base_nll_{i}` (`i < n_search_docs`)\n"
            "- `bg_probs`, `idf`, `tok_counts`, `u_proj_f32`, `v_proj_f32`, `tok_to_stem`, `stem_offsets`, `stem_members`, `stem_cond_p`, `is_year_tok`, `is_heading_delim`, `is_newline`.\n"
            "Return a concise JSON-serializable dict summarizing your empirical measurements."
        )

    def extract_candidate_code(self, text: str) -> str:
        if not text:
            return ""
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            for blk in reversed(blocks):
                if "def build_expert" in blk or "def create_expert" in blk:
                    return blk.strip()
            return blocks[-1].strip()
        if "def build_expert" in text or "def create_expert" in text:
            return text.strip()
        return ""

    def validate_candidate_code(self, code: str) -> str | None:
        audit = audit_source_ast(code)
        if not audit.passed:
            return f"AST firewall rejected code: {audit.reason}"
        if "def build_expert" not in code and "def create_expert" not in code:
            return "Candidate code must define `def build_expert(context)`"
        return None

    def run_diagnostic(
        self,
        code: str,
        archive: Sequence[Any],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[bool, Any, str, str | None, float]:
        del archive
        res = run_llm_expert_sandbox(
            code,
            mode="diagnostic",
            context_meta=self._diag_meta,
            context_arrays=self._diag_arrays,
            timeout_s=float(timeout_s),
        )
        return res.as_diagnostic_tuple()

    def _make_speceval(self, *, ev_ratio: float | None = None, seed: int | None = None) -> Any:
        def _resolve_llm(code_payload: Any, _state: Any) -> tuple[ResidualExpert, str | None]:
            if not isinstance(code_payload, str):
                raise ComplianceViolationError(f"LLM candidate must be Python source str, got {type(code_payload).__name__}")
            expert = instantiate_sandbox_verified_llm_expert(
                code_payload,
                self.ctx,
                timeout_s=self.sandbox_timeout_s,
            )
            return expert, code_payload

        def _sandbox_eval_docs(code_payload: Any, docs: Sequence[np.ndarray], _tag: str) -> Sequence[SparseProbDoc]:
            sb = run_llm_expert_sandbox(
                str(code_payload),
                mode="expert",
                context_meta=self._expert_meta,
                context_arrays=self._expert_arrays,
                bg_probs=self.ctx.pack.bg_probs,
                eval_docs=docs,
                timeout_s=self.sandbox_timeout_s,
                verify_stream=False,
            )
            if not sb.ok:
                raise ComplianceViolationError(f"Sandbox shard execution failed: {sb.error}")
            return sb.sparse_docs

        return build_stage_b_speceval(
            self.ctx,
            resolve_expert=_resolve_llm,
            ev_ratio=self.ev_ratio if ev_ratio is None else float(ev_ratio),
            min_warmup=self.min_warmup,
            seed=self.seed if seed is None else int(seed),
            n_workers=self.n_workers,
            precompute_sdocs_fn=_sandbox_eval_docs if self.sandbox_shards else None,
        )

    def _cascade_to_candidate_record(
        self,
        *,
        code: str,
        cid: str,
        res: Any,
        round_idx: int,
        parent_cid: str | None = None,
        hypothesis: str = "",
    ) -> Any:
        ep = _import_epistemic_runtime()
        CandidateRecord = ep["CandidateRecord"]
        reg_means = {str(k): float(v) for k, v in (res.meta.get("regime_means") or {}).items()}
        item_scores = {str(k): float(v) for k, v in (res.meta.get("item_scores") or {}).items()}
        fail_traces = list(res.meta.get("failure_traces") or [])
        extra = dict(res.meta.get("extra") or {})
        return CandidateRecord(
            cid=cid,
            round_idx=int(round_idx),
            code=code,
            score=float(res.score) if (res.score is not None and not res.invalid and not res.exited_early) else None,
            regime_scores=reg_means,
            item_scores=item_scores,
            parent_cid=parent_cid,
            hypothesis=hypothesis,
            invalid=bool(res.invalid),
            exited_early=bool(res.exited_early),
            exit_stage=str(res.exit_stage) if res.exit_stage else None,
            exit_reason=str(res.exit_reason or ""),
            predicted_score=float(res.predicted_score) if res.predicted_score is not None else None,
            error=str(res.exit_reason) if res.invalid else None,
            eval_cpu_s=float(res.meta.get("eval_cpu_s") or res.total_cost),
            eval_items_used=round(float(res.total_cost)) if not res.invalid else 0,
            failure_traces=fail_traces,
            extra=extra,
        )

    def _ensure_seeds_evaluated(self, *, ev_ratio: float | None = None, seed: int | None = None) -> None:
        if self._se is not None and self._seed_records is not None and self._seed_pairs is not None:
            return
        ep = _import_epistemic_runtime()
        evaluate_via_speceval = ep["evaluate_via_speceval"]

        self._se = self._make_speceval(ev_ratio=ev_ratio, seed=seed)
        seed_defs = [
            ("seed_00_recency_cache", _LLM_SEED_1_RECENCY_CODE, "Decayed unigram+bigram recency cache"),
            ("seed_01_stem_cache", _LLM_SEED_2_STEM_CODE, "Decayed morphological stem expansion cache"),
            ("seed_02_linear_centroid", _LLM_SEED_3_CENTROID_CODE, "Running IDF-weighted linear semantic centroid"),
        ]
        recs: list[Any] = []
        pairs: list[tuple[Any, Any]] = []
        for cid, code, hyp in seed_defs:
            cres = evaluate_via_speceval(self._se, code, candidate_id=cid, force_full_eval=True)
            rec = self._cascade_to_candidate_record(
                code=code, cid=cid, res=cres, round_idx=0, parent_cid=None, hypothesis=hyp
            )
            recs.append(rec)
            pairs.append((rec, cres))
        self._seed_records = recs
        self._seed_pairs = pairs

    def seed_candidates(self) -> list[Any]:
        self._ensure_seeds_evaluated()
        assert self._seed_records is not None
        return list(self._seed_records)

    def build_speceval(self, ev_ratio: float = 0.25, seed: int = 20261201) -> tuple[Any, list[tuple[Any, Any]]]:
        self._ensure_seeds_evaluated(ev_ratio=ev_ratio, seed=seed)
        assert self._se is not None and self._seed_pairs is not None
        return self._se, list(self._seed_pairs)

    def evaluate_candidate(
        self,
        code: str,
        cid: str,
        archive: Sequence[Any],
        *,
        parent_cid: str | None = None,
    ) -> Any:
        del archive
        ep = _import_epistemic_runtime()
        evaluate_via_speceval = ep["evaluate_via_speceval"]
        if self._se is None:
            self._se = self._make_speceval()
        cres = evaluate_via_speceval(self._se, code, candidate_id=cid, force_full_eval=True)
        return self._cascade_to_candidate_record(
            code=code, cid=cid, res=cres, round_idx=1, parent_cid=parent_cid
        )


def run_llm_discovery(
    ctx: DiscoveryContext,
    *,
    out_dir: str | Path,
    llm_fn: Callable[[str, str, str], str],
    generations: int = 4,
    batch_size: int = 2,
    seed: int = 20261201,
    ev_ratio: float = 0.25,
    resume: bool = True,
    n_workers: int = 4,
    backbone_mode: str = "auto",
    eval_cpu_budget_s: float | None = None,
    max_llm_calls: int | None = None,
    diagnostic_timeout_s: float = 15.0,
    sandbox_timeout_s: float = 30.0,
    sandbox_shards: bool = True,
) -> dict[str, Any]:
    """Run `--mutator-mode llm` via `AbacusResidualDomainAdapter` + `EpistemicEvolution`."""
    t_start = time.perf_counter()
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ep = _import_epistemic_runtime()
    EpistemicConfig = ep["EpistemicConfig"]
    EpistemicEvolution = ep["EpistemicEvolution"]

    adapter = AbacusResidualDomainAdapter(
        ctx,
        ev_ratio=ev_ratio,
        seed=seed,
        n_workers=n_workers,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_shards=sandbox_shards,
    )
    cfg = EpistemicConfig(
        max_cycles=int(generations),
        batch_size=int(batch_size),
        eval_cpu_budget_s=eval_cpu_budget_s,
        max_llm_calls=max_llm_calls,
        ev_ratio=float(ev_ratio),
        diagnostic_timeout_s=float(diagnostic_timeout_s),
        parallel_diagnostics=False,
        max_llm_workers=1,
        backbone_mode=str(backbone_mode),
        seed=int(seed),
        out_dir=od / "epistemic_llm",
    )
    engine = EpistemicEvolution(adapter, llm_fn, cfg, resume=bool(resume))
    ep_summary = engine.run()

    # Export canonical finalists list from EpistemicEvolution's SpecEvolve archive (compatible with --promote-confirm!)
    finalists = _extract_ranked_finalists_from_specevolve(engine.evo, mutator_mode="llm", max_keep=10)
    results = {
        "runner": "run_epistemic_discovery.py",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mutator_mode": "llm",
        "mode": ctx.mode,
        "base_split": ctx.base_split,
        "base_arm": ctx.base_arm,
        "bpe_sha256": ctx.bpe_sha256,
        "partition_name": ctx.partition.name,
        "partition_sha256": ctx.partition.manifest_sha256,
        "n_cal_docs": len(ctx.cal_docs),
        "n_search_docs": len(ctx.search_docs),
        "n_confirm_docs_sealed": len(ctx.partition.confirm_indices),
        "confirm_touched": False,
        "seed": int(seed),
        "generations_requested": int(generations),
        "cycles_completed": int(ep_summary.get("cycles_completed", 0)),
        "batch_size": int(batch_size),
        "n_diagnostics": int(ep_summary.get("n_diagnostics", 0)),
        "n_diagnostics_ok": int(ep_summary.get("n_diagnostics_ok", 0)),
        "theory_versions": int(ep_summary.get("theory_versions", 0)),
        "n_specialist_rescues": int(ep_summary.get("n_specialist_rescues", 0)),
        "best_candidate_id": finalists[0]["candidate_id"] if finalists else None,
        "best_search_score_mnb": finalists[0]["search_score_mnb"] if finalists else None,
        "best_regime_means": finalists[0]["regime_means"] if finalists else {},
        "epistemic_summary": ep_summary,
        "wall_secs": round(time.perf_counter() - t_start, 3),
        "top_finalists": finalists[:5],
    }
    _atomic_write_json(od / "best_finalists.json", finalists)
    _atomic_write_json(od / "discovery_results.json", results)
    _atomic_write_text(od / "summary.md", render_discovery_summary_md(results, promo=None))
    return results


# ---------------------------------------------------------------------------
# §5 Single-Shot Sealed Promotion (`--promote-confirm`, Paired Bootstrap + Holm)
# ---------------------------------------------------------------------------


def _inv_norm_sf(p: float) -> float:
    """Exact inverse standard normal survival function `Phi^{-1}(1 - p)` via bisection (`< 1e-13`)."""
    pf = float(p)
    if pf <= 0.0:
        return float("inf")
    if pf >= 1.0:
        return float("-inf")
    if pf == 0.5:
        return 0.0
    sign = 1.0 if pf < 0.5 else -1.0
    target = pf if pf < 0.5 else (1.0 - pf)
    lo, hi = 0.0, 40.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        sf = 0.5 * math.erfc(mid * inv_sqrt2)
        if sf > target:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def paired_doc_block_bootstrap(
    per_doc_base_nats: np.ndarray,
    per_doc_mix_nats: np.ndarray,
    per_doc_bytes: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired document-block bootstrap for exact byte-weighted `delta_nats_per_byte`."""
    b_nats = np.asarray(per_doc_base_nats, dtype=np.float64)
    m_nats = np.asarray(per_doc_mix_nats, dtype=np.float64)
    d_bytes = np.asarray(per_doc_bytes, dtype=np.float64)
    n_docs = len(d_bytes)
    if n_docs == 0 or float(d_bytes.sum()) <= 0.0:
        raise ValueError("Cannot bootstrap empty document set")

    delta_doc = b_nats - m_nats  # positive => improvement (lower NLL)
    tot_b = float(d_bytes.sum())
    obs_delta_npb = float(delta_doc.sum() / tot_b)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_docs, size=(int(n_resamples), n_docs))
    boot_num = delta_doc[idx].sum(axis=1)
    boot_den = d_bytes[idx].sum(axis=1)
    boot_npb = boot_num / np.maximum(boot_den, 1.0)

    se_npb = float(np.std(boot_npb, ddof=1)) if len(boot_npb) > 1 else 0.0
    if se_npb > 1e-15:
        z_stat = float(obs_delta_npb / se_npb)
    elif obs_delta_npb > 1e-15:
        z_stat = 50.0
    elif obs_delta_npb < -1e-15:
        z_stat = -50.0
    else:
        z_stat = 0.0

    inv_s2 = 1.0 / math.sqrt(2.0)
    p_one_sided = float(0.5 * math.erfc(z_stat * inv_s2))
    p_two_sided = float(math.erfc(abs(z_stat) * inv_s2))
    p_boot_one = float((1 + int(np.sum(boot_npb <= 0.0))) / float(len(boot_npb) + 1))
    ci_lo, ci_hi = np.quantile(boot_npb, [0.025, 0.975]).tolist()

    return {
        "n_docs": int(n_docs),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta_nats_per_byte": obs_delta_npb,
        "delta_millinats_per_byte": obs_delta_npb * 1000.0,
        "se_nats_per_byte": se_npb,
        "se_millinats_per_byte": se_npb * 1000.0,
        "paired_z": z_stat,
        "p_one_sided": p_one_sided,
        "p_two_sided": p_two_sided,
        "p_boot_one_sided": p_boot_one,
        "ci95_delta_mnb": [float(ci_lo) * 1000.0, float(ci_hi) * 1000.0],
        "n_docs_improved": int(np.sum(delta_doc > 1e-12)),
        "n_docs_regressed": int(np.sum(delta_doc < -1e-12)),
    }


def apply_holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original index order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (float(p_values[i]), i))
    adj = [1.0] * m
    running_max = 0.0
    for rank, orig_i in enumerate(order):
        val = min(1.0, float(m - rank) * float(p_values[orig_i]))
        if val > running_max:
            running_max = val
        adj[orig_i] = running_max
    return adj


def run_promote_confirm(
    ctx: DiscoveryContext,
    *,
    out_dir: str | Path,
    top_k: int = 1,
    force_reconfirm: bool = False,
    n_workers: int = 4,
    sandbox_timeout_s: float = 30.0,
    confirm_loader: Callable[[DiscoveryContext], SealedConfirmBundle] | None = None,
) -> dict[str, Any]:
    """Single-shot sealed `strict_confirm` promotion with refuse-overwrite guard, RT=PASS, & Holm ( #8)."""
    t0 = time.perf_counter()
    od = Path(out_dir)
    promo_path = od / "confirm_promotion.json"

    # 1. Fail-closed refuse-overwrite guard BEFORE ever touching strict_confirm!
    already_exists = promo_path.is_file()
    if already_exists and not force_reconfirm:
        raise ConfirmAlreadyPromotedError(
            f"Refusing to overwrite existing sealed promotion record at {promo_path}! "
            "Pass --force-reconfirm explicitly to re-evaluate (records reconfirmed=true in audit JSON)."
        )

    k = int(top_k)
    if k < 1 or k > MAX_PROMOTE_TOP_K:
        raise ValueError(f"--top-k-promote must be in [1, {MAX_PROMOTE_TOP_K}], got {k}")

    finalists_path = od / "best_finalists.json"
    if not finalists_path.is_file():
        raise FileNotFoundError(f"No best_finalists.json found at {finalists_path}; run discovery first.")
    all_finalists: list[dict[str, Any]] = json.loads(finalists_path.read_text(encoding="utf-8"))
    if not all_finalists:
        raise RuntimeError(f"best_finalists.json at {finalists_path} contains zero valid finalists.")
    selected = all_finalists[:k]

    # 2. Rebuild each finalist & certify standalone + combined RT=PASS strictly on strict_cal slices!
    rebuilt: list[
        tuple[dict[str, Any], ResidualExpert, BinnedResidualMixerSpec | JointSimplexMixerSpec, CombinedPromotionCert]
    ] = []
    for fin in selected:
        mmode = str(fin.get("mutator_mode", "structured"))
        mixer = mixer_spec_from_dict(fin["mixer"])
        source_code: str | None = None
        if mmode == "structured":
            expert = build_expert_from_spec(fin["spec"], ctx.pack)
        elif mmode == "llm":
            source_code = str(fin["code"])
            expert = instantiate_sandbox_verified_llm_expert(source_code, ctx, timeout_s=sandbox_timeout_s)
        else:
            raise ValueError(f"Unknown finalist mutator_mode={mmode!r}")

        if ctx.mode == "full" and ctx.base_split == "500m":
            cert = verify_combined_promotion_cert(
                expert,
                mixer,
                ctx.pack.bg_probs,
                ctx.bpe,
                ctx.bpe_sha256,
                ctx.cal_docs[:2],
                ctx.cal_raw_docs[:2],
                base_split="500m",
                s6b_a_weights_path=ctx.s6b_a_weights_path,
                s6b_a_f32_path=ctx.s6b_a_f32_path,
                doc_byte_offsets=ctx.cal_doc_byte_offsets[:2],
                # acbl_features.py uses log((N+1)/(df+1)) without the +1 shift in pack.idf!
                fit_idf_tok=ctx.pack.idf - 1.0,
                fit_tok_counts=ctx.pack.tok_counts,
                max_tokens_per_doc=512,
                source_code=source_code,
            )
        else:
            cert = verify_combined_promotion_cert(
                expert,
                mixer,
                ctx.pack.bg_probs,
                ctx.bpe,
                ctx.bpe_sha256,
                ctx.cal_docs[:2],
                ctx.cal_raw_docs[:2],
                base_split="64m",
                s6b_a_weights_path=None,
                base_predictor=ctx.smoke_base_predictor,
                max_tokens_per_doc=512,
                source_code=source_code,
            )
        rebuilt.append((fin, expert, mixer, cert))

    # 3. Load sealed `strict_confirm` EXACTLY ONCE and score top-K finalists with frozen mixers!
    loader = confirm_loader if confirm_loader is not None else load_sealed_confirm_bundle
    bundle = loader(ctx)

    ws_words_confirm = sum(len(r.split()) for r in bundle.confirm_raw_docs)
    raw_entries: list[dict[str, Any]] = []
    raw_p_one: list[float] = []

    for fin, expert, mixer, cert in rebuilt:
        sc = score_residual_docs(
            expert,
            mixer,
            bundle.confirm_docs,
            bundle.confirm_raw_bytes,
            bundle.confirm_base_tok_nlls,
            ctx.pack.bg_probs,
            doc_regimes=bundle.confirm_regimes,
            doc_ids=bundle.confirm_doc_ids,
            top_k_failures=5,
            n_workers=n_workers,
        )
        boot = paired_doc_block_bootstrap(
            sc["per_doc_base_nats"],
            sc["per_doc_mix_nats"],
            sc["per_doc_bytes"],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        raw_p_one.append(float(boot["p_one_sided"]))

        base_ws_ppl = math.exp(float(sc["total_base_nats"]) / float(max(ws_words_confirm, 1)))
        mix_ws_ppl = math.exp(float(sc["total_mix_nats"]) / float(max(ws_words_confirm, 1)))
        kb_e1 = bool(
            cert.passed
            and cert.standalone_passed_rt
            and cert.combined_passed_rt
            and cert.combined_passed_causality
            and cert.combined_passed_stream_equiv
            and cert.standalone_probe_max_abs_diff == 0.0
            and cert.combined_probe_max_abs_diff == 0.0
            and cert.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF
            and (cert.s6b_a_combined_checked if (ctx.mode == "full" and ctx.base_split == "500m") else True)
        )
        raw_entries.append(
            {
                "candidate_id": fin["candidate_id"],
                "mutator_mode": fin.get("mutator_mode", "structured"),
                "family": fin.get("family"),
                "search_score_mnb": float(fin["search_score_mnb"]),
                "mixer": mixer.to_dict(),
                "cert": cert.to_dict(),
                "cert_level": cert.cert_level,
                "confirm_metrics": {
                    "base_nats_per_byte": float(sc["base_nats_per_byte"]),
                    "mix_nats_per_byte": float(sc["mix_nats_per_byte"]),
                    "delta_nats_per_byte": float(boot["delta_nats_per_byte"]),
                    "delta_millinats_per_byte": float(boot["delta_millinats_per_byte"]),
                    "base_ws_ppl": float(base_ws_ppl),
                    "mix_ws_ppl": float(mix_ws_ppl),
                    "delta_ws_ppl": float(base_ws_ppl - mix_ws_ppl),
                    "total_bytes": int(sc["total_bytes"]),
                    "total_ws_words": int(ws_words_confirm),
                    "regime_means_mnb": dict(sc["regime_means"]),
                },
                "bootstrap": boot,
                "kb_e1_cert_pass": kb_e1,
            }
        )

    # 4. Holm-Bonferroni correction across the K finalists & KB-E1/E2/E3 grading
    p_holm_list = apply_holm_bonferroni(raw_p_one)
    for idx_e, entry in enumerate(raw_entries):
        p_h = float(p_holm_list[idx_e])
        z_h = float(_inv_norm_sf(p_h))
        gain_mnb = float(entry["confirm_metrics"]["delta_millinats_per_byte"])
        z_raw = float(entry["bootstrap"]["paired_z"])
        holm_z_pass = bool(p_h <= ALPHA_Z3_ONE_SIDED + 1e-15 and z_raw >= KB_Z_MIN)
        kb_e1 = bool(entry["kb_e1_cert_pass"])
        kb_e2 = bool(kb_e1 and gain_mnb >= KB_E2_GAIN_MNB and holm_z_pass)
        kb_e3 = bool(kb_e1 and gain_mnb >= KB_E3_GAIN_MNB and holm_z_pass)

        entry["holm_bonferroni"] = {
            "m_finalists": len(raw_entries),
            "p_one_sided_raw": float(raw_p_one[idx_e]),
            "p_one_sided_holm": p_h,
            "z_holm_equiv": z_h if math.isfinite(z_h) else 50.0,
            "alpha_z3_threshold": ALPHA_Z3_ONE_SIDED,
            "passes_holm_z3": holm_z_pass,
        }
        entry["kill_bars"] = {
            "KB_E1_full_cert": kb_e1,
            "KB_E2_pass_ge_3mnb_z3": kb_e2,
            "KB_E3_promote_gpu_ge_10mnb_z3": kb_e3,
        }

    # Winner is highest confirm delta among certified finalists
    best_entry = max(
        raw_entries,
        key=lambda e: (1 if e["kb_e1_cert_pass"] else 0, float(e["confirm_metrics"]["delta_millinats_per_byte"])),
    )
    promo_payload = {
        "runner": "run_epistemic_discovery.py",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reconfirmed": bool(already_exists and force_reconfirm),
        "mode": ctx.mode,
        "base_split": ctx.base_split,
        "base_arm": ctx.base_arm,
        "base_dump_sha256": bundle.base_dump_sha256,
        "bpe_sha256": ctx.bpe_sha256,
        "partition_name": ctx.partition.name,
        "partition_sha256": ctx.partition.manifest_sha256,
        "n_confirm_docs": len(bundle.confirm_indices),
        "confirm_boundary_note": (
            f"Evaluated strictly ONCE on sealed strict_confirm ({len(bundle.confirm_indices)} untouched docs); "
            f"separate from strict_cal ({len(ctx.partition.cal_indices)}) + strict_search ({len(ctx.partition.search_indices)})."
        ),
        "cert_level": best_entry["cert_level"],
        "top_k_evaluated": len(raw_entries),
        "winner_candidate_id": best_entry["candidate_id"],
        "winner_kill_bars": dict(best_entry["kill_bars"]),
        "finalists": raw_entries,
        "wall_secs": round(time.perf_counter() - t0, 3),
    }
    _atomic_write_json(promo_path, promo_payload)

    disc_path = od / "discovery_results.json"
    disc_res = json.loads(disc_path.read_text(encoding="utf-8")) if disc_path.is_file() else {}
    _atomic_write_text(od / "summary.md", render_discovery_summary_md(disc_res, promo=promo_payload))
    return promo_payload


# ---------------------------------------------------------------------------
# §6 Summary Markdown Renderer & CLI
# ---------------------------------------------------------------------------


def render_discovery_summary_md(
    results: Mapping[str, Any] | None,
    *,
    promo: Mapping[str, Any] | None = None,
) -> str:
    lines: list[str] = ["# Abacus v2 — Epistemic Stage B Discovery Summary", ""]
    if results:
        lines.append(
            f"- **Mode**: `mutator={results.get('mutator_mode')}`, `split={results.get('base_split')}`, "
            f"`base_arm={results.get('base_arm')}`, `run_mode={results.get('mode')}`"
        )
        lines.append(
            f"- **Partition**: `{results.get('partition_name')}` (`cal={results.get('n_cal_docs')}`, "
            f"`search={results.get('n_search_docs')}`, `confirm={results.get('n_confirm_docs_sealed')}` SEALED)"
        )
        lines.append(
            f"- **Best `strict_search` candidate**: `{results.get('best_candidate_id')}` "
            f"(`{results.get('best_search_score_mnb')}` millinats/B gain), "
            f"`specialist_rescues={results.get('n_specialist_rescues', 0)}`, "
            f"`confirm_touched={results.get('confirm_touched', False)}`"
        )
        reg = results.get("best_regime_means") or {}
        if reg:
            reg_txt = ", ".join(f"{k}={float(v):+.3f}mnb" for k, v in sorted(reg.items()))
            lines.append(f"- **Best `strict_search` regimes**: {reg_txt}")
        lines.append("")
        fins = results.get("top_finalists") or []
        if fins:
            lines.append("## Top `strict_search` Finalists")
            lines.append("| Rank | Candidate | Family / Niche | Gen | Role | Search Gain (mnb) | Mixer (Bins / Mode / K) |")
            lines.append("|---:|---|---|---:|---|---:|---|")
            for idx, f in enumerate(fins, start=1):
                mx = f.get("mixer") or {}
                nb = mx.get("n_bins", "-")
                bm = mx.get("bin_mode", "conf")
                ke = mx.get("n_experts", 1)
                lbl_fam = f.get("niche") or f.get("family")
                lines.append(
                    f"| {idx} | `{f['candidate_id']}` | `{lbl_fam}` | {f.get('generation')} | "
                    f"`{f.get('role')}` | **{float(f['search_score_mnb']):+.4f}** | `{nb} ({bm}, K={ke})` |"
                )
            lines.append("")
        anat = results.get("search_residual_anatomy") or {}
        buckets = anat.get("buckets") or {}
        if buckets:
            lines.append(
                f"## `strict_search` Base Residual Anatomy (`{anat.get('base_nats_per_byte')}` n/B, "
                f"`{anat.get('total_tokens'):,}` toks, `confirm_touched=False`)"
            )
            lines.append("| Bucket | Tok% | NLL% | Mean Tok NLL | Ceiling (`mnb`) |")
            lines.append("|---|---:|---:|---:|---:|")
            for bname, brow in buckets.items():
                lines.append(
                    f"| `{bname}` | {brow['tok_share_pct']:.2f}% | {brow['nll_share_pct']:.2f}% | "
                    f"{brow['mean_tok_nll']:.4f} | {brow['mnb_ceiling']:.2f} |"
                )
            lines.append("")

    if promo:
        lines.append("## Sealed `strict_confirm` Promotion Scorecard")
        lines.append(
            f"- **Winner**: `{promo.get('winner_candidate_id')}` | `cert_level={promo.get('cert_level')}` | "
            f"`reconfirmed={promo.get('reconfirmed')}` | `n_confirm_docs={promo.get('n_confirm_docs')}`"
        )
        lines.append(f"- **Kill-Bars**: `{promo.get('winner_kill_bars')}`")
        lines.append("")
        lines.append("| Candidate | Confirm Gain (mnb) | Paired z | p_holm | WS PPL (base -> mix) | KB-E1 | KB-E2 | KB-E3 |")
        lines.append("|---|---:|---:|---:|---|:---:|:---:|:---:|")
        for f in promo.get("finalists") or []:
            cm = f["confirm_metrics"]
            bt = f["bootstrap"]
            hb = f["holm_bonferroni"]
            kb = f["kill_bars"]
            lines.append(
                f"| `{f['candidate_id']}` | **{cm['delta_millinats_per_byte']:+.4f}** | "
                f"{bt['paired_z']:+.2f} | {hb['p_one_sided_holm']:.4g} | "
                f"{cm['base_ws_ppl']:.2f} -> {cm['mix_ws_ppl']:.2f} ({cm['delta_ws_ppl']:+.2f}) | "
                f"{'PASS' if kb['KB_E1_full_cert'] else 'FAIL'} | "
                f"{'PASS' if kb['KB_E2_pass_ge_3mnb_z3'] else 'FAIL'} | "
                f"{'PROMOTE' if kb['KB_E3_promote_gpu_ge_10mnb_z3'] else 'HOLD'} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Abacus v2 Stage B Unified Epistemic Discovery Runner & Sealed Confirm Promoter."
    )
    p.add_argument("--base-split", choices=("500m", "64m"), default="500m")
    p.add_argument("--base-arm", type=str, default=None)
    p.add_argument("--mutator-mode", choices=("structured", "llm"), default="structured")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--shards-json", type=str, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mutator-url", type=str, default="http://127.0.0.1:8080/v1")
    p.add_argument("--mutator-model", type=str, default="local-model")
    p.add_argument("--api-key-env", type=str, default="")
    p.add_argument("--llm-backbone-mode", choices=("auto", "timing_only", "deductive", "evolutionary"), default="auto")
    p.add_argument("--eval-cpu-budget-s", type=float, default=None)
    p.add_argument("--max-llm-calls", type=int, default=None)
    p.add_argument("--diagnostic-timeout-s", type=float, default=15.0)
    p.add_argument("--sandbox-timeout-s", type=float, default=30.0)
    p.add_argument("--ev-ratio", type=float, default=0.25)
    p.add_argument("--promote-confirm", action="store_true", default=False)
    p.add_argument("--force-reconfirm", action="store_true", default=False)
    p.add_argument("--top-k-promote", type=int, default=1)
    p.add_argument("--skip-search", action="store_true", default=False)
    p.add_argument("--mode", choices=("smoke", "full"), default="full")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--runs-dir", type=str, default="data/v2-runs")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--pack-cache", type=str, default=None)
    p.add_argument("--n-threads", type=int, default=4)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    eff_threads = configure_local_threads(args.n_threads)

    ctx = prepare_discovery_context(
        base_split=args.base_split,
        mode=args.mode,
        out_dir=args.out_dir,
        base_arm=args.base_arm,
        shards_json=args.shards_json,
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        wiki_train=args.wiki_train,
        pack_cache=args.pack_cache,
        seed=args.seed,
    )

    if not args.skip_search:
        if args.mutator_mode == "structured":
            res = run_structured_discovery(
                ctx,
                out_dir=args.out_dir,
                generations=args.generations,
                batch_size=args.batch_size,
                seed=args.seed,
                ev_ratio=args.ev_ratio,
                resume=args.resume,
                n_workers=eff_threads,
            )
            print(
                f"[epistemic_discovery] structured complete: best={res['best_candidate_id']} "
                f"search_gain={res['best_search_score_mnb']} mnb (confirm_touched=False)",
                flush=True,
            )
        else:
            llm_fn = make_openai_compat_llm_fn(
                base_url=args.mutator_url,
                model=args.mutator_model,
                api_key_env=args.api_key_env,
            )
            res = run_llm_discovery(
                ctx,
                out_dir=args.out_dir,
                llm_fn=llm_fn,
                generations=args.generations,
                batch_size=args.batch_size,
                seed=args.seed,
                ev_ratio=args.ev_ratio,
                resume=args.resume,
                n_workers=eff_threads,
                backbone_mode=args.llm_backbone_mode,
                eval_cpu_budget_s=args.eval_cpu_budget_s,
                max_llm_calls=args.max_llm_calls,
                diagnostic_timeout_s=args.diagnostic_timeout_s,
                sandbox_timeout_s=args.sandbox_timeout_s,
            )
            print(
                f"[epistemic_discovery] llm complete: best={res['best_candidate_id']} "
                f"search_gain={res['best_search_score_mnb']} mnb (confirm_touched=False)",
                flush=True,
            )

    if args.promote_confirm:
        promo = run_promote_confirm(
            ctx,
            out_dir=args.out_dir,
            top_k=args.top_k_promote,
            force_reconfirm=args.force_reconfirm,
            n_workers=eff_threads,
            sandbox_timeout_s=args.sandbox_timeout_s,
        )
        print(
            f"[epistemic_discovery] sealed strict_confirm promotion: winner={promo['winner_candidate_id']} "
            f"kill_bars={promo['winner_kill_bars']} reconfirmed={promo['reconfirmed']}",
            flush=True,
        )

    return 0


__all__ = [
    "ALPHA_Z3_ONE_SIDED",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "DEFAULT_BASE_ARM_BY_SPLIT",
    "KB_E2_GAIN_MNB",
    "KB_E3_GAIN_MNB",
    "KB_Z_MIN",
    "MAX_PROMOTE_TOP_K",
    "AbacusResidualDomainAdapter",
    "ConfirmAlreadyPromotedError",
    "DiscoveryContext",
    "SealedConfirmBundle",
    "apply_holm_bonferroni",
    "build_arg_parser",
    "build_stage_b_speceval",
    "compute_search_residual_anatomy",
    "configure_local_threads",
    "instantiate_sandbox_verified_llm_expert",
    "load_sealed_confirm_bundle",
    "main",
    "make_openai_compat_llm_fn",
    "paired_doc_block_bootstrap",
    "prepare_discovery_context",
    "render_discovery_summary_md",
    "run_llm_discovery",
    "run_promote_confirm",
    "run_structured_discovery",
    "structured_spec_context",
    "structured_spec_fingerprint",
    "structured_spec_niche",
    "structured_spec_similarity",
]


if __name__ == "__main__":
    raise SystemExit(main())
