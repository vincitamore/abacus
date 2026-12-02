"""Stage A — Offline IRT Doc-Sharding, 3-Way Partition & Out-of-Sample Replay (`epistemic_shards.py`).

Implements Epistemic-Abacus Contract v2 §0–§2 (strictly additive):
- Strict `eval-split isolation` firewall: ZERO references or touches of any validation/test splits
  (all text comes strictly from training text via `assert_training_path_only`).
- Canonical deterministic 3-way partitions:
  1. `strict331_3way` inside `wt103_v2_500m.gate` `STRICT331` (`gate_doc_overlaps <= 0.05`, 331 docs):
     - `strict_cal` (20%, 66 docs): fits convex mixer weights & freezes 4-regime median cutoffs.
     - `strict_search` (40%, 132 docs): used by Stage A `AdaptiveShardSplitter` & replay benchmark,
       and Stage B `SpecEval` / `SpecEvolve` / `EpistemicEvolution`.
     - `strict_confirm` (40%, 133 docs): SEALED hold-out — NEVER touched during Stage A sharding,
       replay, cutoff calculation, calibration, or Stage B search.
  2. `dev_clean_3way` inside `wt103_v2_500m.dev` (`dev_m5_fit_clean -> cal`, stratified halves of
     `dev_val_clean -> search / confirm`) for future live full-`V` GPU runs.
- Historical WT-103 `.f32` dump discovery across `data/v2-runs/`, fail-closed
  byte-alignment & BPE SHA-256 verification, and exact `fp64` token-NLL recovery.
- Strictly out-of-sample Stage A benchmark: fits `AdaptiveShardSplitter` strictly on
  the first `11` pre-ACBL `64m` arms (`kn5..s4_d_m5b_v2`), evaluates OOD Shard-1 Spearman and
  chronological `compare_policies` (`AlwaysFullPolicy`, `FixedCascadePolicy`, `AdaptiveVOIPolicy`
  conformal & expected_value) on the `13` held-out unseen arms (`8` `ACBL/tf_16m` + `5` `500m`),
  compares against 20-seed random shard ordering, and scores Kill-Bars `KA1–KA4`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import ByteBPE
from .data_prep import assert_training_path_only, load_wt103_v2_500m, load_wt103_v2_64m


# ---------------------------------------------------------------------------
# Pinned On-Disk Exhibits & Constants (Contract v2 §0, §1, §2)
# ---------------------------------------------------------------------------
BPE_64M_SHA256 = "b6524f9bf6e9ba4c6203a446634ac46126324a84c282de016c4642c79a0826c5"
BPE_500M_SHA256 = "eeb513e7a46cf11898d099fab5d6c78421fde78d7099161b19001006d0315eab"
OVERLAP_MANIFEST_SHA256 = "fefa4e25cb4fc0ece5b84526f946ffdb1ef02209f9a0c749fdcb6bfd21b8d52f"
GATE_EXACT_BYTES = 8_206_432
GATE_EXACT_F32_BYTES = GATE_EXACT_BYTES * 4  # 32,825,728 bytes
GATE_EXACT_DOCS = 429
GATE_RAW_CONCAT_SHA256_PREFIX = "65a66bc24c034a49"
GATE_DOC_SHA_CONCAT_PREFIX = "ceb6cf33c6a850d2"
PARTITION_SEED_PREFIX = "abacus-epistemic-v1"

REGIME_NAMES: tuple[str, str, str, str] = (
    "short_dense_entity",
    "short_narrative",
    "long_repetitive",
    "long_structured",
)

# Exact chronological development ordering separating the 11 pre-ACBL 64m fit arms from
# the 13 held-out unseen OOD arms (8 64m ACBL/wkn/tf_16m + 5 500m scale-jump arms).
PRE_ACBL_11_ARMS: tuple[str, ...] = (
    "kn5",
    "s2_a_cache",
    "s2_b_sparse",
    "s2_c_pmi_blend",
    "s2_e_maxent_t1",
    "s3_a_hmm_stand",
    "s3_b_hmm_blend",
    "s3_c_m5a_oof",
    "s3_d_m5b_boost",
    "s4_c_m5a_v2",
    "s4_d_m5b_v2",
)

HELD_OUT_64M_8_ARMS: tuple[str, ...] = (
    "s5_a_acbl_stand",
    "s5_b_acbl_gated",
    "s5_c_acbl_res_polish",
    "s6_wkn",
    "s6_a_acbl_v2_stand",
    "s6_b_acbl_v2_gated",
    "s6_c_acbl_v2_polish",
    "tf_16m",
)

HELD_OUT_500M_5_ARMS: tuple[str, ...] = (
    "s2_b_sparse_500m",
    "s4_b_sparse_ig",
    "s6b_a_acbl_v2_stand",
    "s6b_b_acbl_v2_gated",
    "s6b_c_acbl_v2_polish",
)

ALL_CHRONO_24_ARMS: tuple[str, ...] = (
    PRE_ACBL_11_ARMS + HELD_OUT_64M_8_ARMS + HELD_OUT_500M_5_ARMS
)

BREAKTHROUGH_MILESTONES: tuple[str, ...] = (
    "s5_b_acbl_gated",
    "s5_c_acbl_res_polish",
    "s6_b_acbl_v2_gated",
    "s6_c_acbl_v2_polish",
    "tf_16m",
    "s6b_b_acbl_v2_gated",
    "s6b_c_acbl_v2_polish",
)

_ARM_CONTEXT_MAP: dict[str, str] = {
    "kn5": "ngram_cache",
    "s2_a_cache": "ngram_cache",
    "s2_b_sparse": "ngram_cache",
    "s2_c_pmi_blend": "ngram_cache",
    "s2_e_maxent_t1": "ngram_cache",
    "s3_a_hmm_stand": "hmm",
    "s3_b_hmm_blend": "hmm",
    "s3_c_m5a_oof": "logitboost",
    "s3_d_m5b_boost": "logitboost",
    "s4_c_m5a_v2": "logitboost",
    "s4_d_m5b_v2": "logitboost",
    "s5_a_acbl_stand": "acbl_v1",
    "s5_b_acbl_gated": "acbl_v1",
    "s5_c_acbl_res_polish": "acbl_v1",
    "s6_wkn": "ngram_cache",
    "s6_a_acbl_v2_stand": "acbl_v2",
    "s6_b_acbl_v2_gated": "acbl_v2",
    "s6_c_acbl_v2_polish": "acbl_v2",
    "tf_16m": "neural",
    "s2_b_sparse_500m": "ngram_500m",
    "s4_b_sparse_ig": "infinigram_500m",
    "s6b_a_acbl_v2_stand": "acbl_v2_500m",
    "s6b_b_acbl_v2_gated": "acbl_v2_500m",
    "s6b_c_acbl_v2_polish": "acbl_v2_500m",
}


def _import_epistemic() -> dict[str, Any]:
    try:
        from epistemicevolution import (
            AdaptiveShardSplitter,
            AdaptiveVOIPolicy,
            AlwaysFullPolicy,
            FixedCascadePolicy,
            Probe,
            ReplayItem,
            ReplayReport,
            ThresholdSpec,
            compare_policies,
            replay_archive,
        )
    except ImportError as exc:
        raise ImportError(
            "Optional package `epistemicevolution` is required for epistemic sharding; "
            "install with `pip install -e '.[epistemic]'`."
        ) from exc

    return {
        "AdaptiveShardSplitter": AdaptiveShardSplitter,
        "AdaptiveVOIPolicy": AdaptiveVOIPolicy,
        "AlwaysFullPolicy": AlwaysFullPolicy,
        "FixedCascadePolicy": FixedCascadePolicy,
        "Probe": Probe,
        "ReplayItem": ReplayItem,
        "ReplayReport": ReplayReport,
        "ThresholdSpec": ThresholdSpec,
        "compare_policies": compare_policies,
        "replay_archive": replay_archive,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def bpe_canonical_sha256(bpe: ByteBPE) -> str:
    """Exact SHA-256 matching `ByteBPE.save(...)` JSON serialization on disk."""
    payload = {
        "version": 1,
        "vocab_size": int(bpe.vocab_size),
        "merges": [[int(a), int(b)] for a, b in bpe.merges],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_gate_raw_exhibits(gate_raw: Sequence[bytes]) -> dict[str, Any]:
    """Compute exact gate byte-count and SHA-256 exhibits matching Contract v2 §0 E2."""
    total_b = sum(len(r) for r in gate_raw)
    raw_concat_sha = hashlib.sha256(b"".join(gate_raw)).hexdigest()
    h_docs = hashlib.sha256()
    for r in gate_raw:
        h_docs.update(hashlib.sha256(r).digest())
    doc_sha_concat = h_docs.hexdigest()
    return {
        "n_docs": len(gate_raw),
        "total_bytes": int(total_b),
        "max_doc_bytes": max((len(r) for r in gate_raw), default=0),
        "raw_concat_sha256": raw_concat_sha,
        "doc_sha_concat_sha256": doc_sha_concat,
    }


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
# §2.1 Fit-Only IDF, 4-Regime Doc Stratification & Canonical 3-Way Partitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeCutoffs:
    """Frozen median cutoffs computed strictly on the `cal` partition (never `confirm`)."""

    med_bytes: float
    med_idf_short: float
    med_rep_long: float

    def classify(self, doc_bytes: int, rare_idf_rate: float, self_repeat_rate: float) -> str:
        if float(doc_bytes) <= self.med_bytes:
            return "short_dense_entity" if rare_idf_rate >= self.med_idf_short else "short_narrative"
        return "long_repetitive" if self_repeat_rate >= self.med_rep_long else "long_structured"

    def to_dict(self) -> dict[str, float]:
        return {
            "med_bytes": float(self.med_bytes),
            "med_idf_short": float(self.med_idf_short),
            "med_rep_long": float(self.med_rep_long),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RegimeCutoffs:
        return cls(
            med_bytes=float(d["med_bytes"]),
            med_idf_short=float(d["med_idf_short"]),
            med_rep_long=float(d["med_rep_long"]),
        )


@dataclass(frozen=True)
class PartitionPlan:
    """Canonical deterministic 3-way partition (`cal` / `search` / sealed `confirm`)."""

    name: str
    cal_indices: tuple[int, ...]
    search_indices: tuple[int, ...]
    confirm_indices: tuple[int, ...]
    regimes_by_doc: dict[int, str]
    regime_cutoffs: RegimeCutoffs
    doc_bytes: dict[int, int]
    manifest_sha256: str = ""
    regime_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def assert_disjoint_and_sealed(self) -> None:
        s_cal = set(self.cal_indices)
        s_sea = set(self.search_indices)
        s_con = set(self.confirm_indices)
        if (s_cal & s_sea) or (s_cal & s_con) or (s_sea & s_con):
            raise AssertionError(f"PartitionPlan {self.name!r} has overlapping splits!")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cal_indices": list(self.cal_indices),
            "search_indices": list(self.search_indices),
            "confirm_indices": list(self.confirm_indices),
            "regimes_by_doc": {str(k): v for k, v in sorted(self.regimes_by_doc.items())},
            "regime_cutoffs": self.regime_cutoffs.to_dict(),
            "doc_bytes": {str(k): int(v) for k, v in sorted(self.doc_bytes.items())},
            "manifest_sha256": self.manifest_sha256,
            "regime_counts": self.regime_counts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PartitionPlan:
        return cls(
            name=str(d["name"]),
            cal_indices=tuple(int(x) for x in d["cal_indices"]),
            search_indices=tuple(int(x) for x in d["search_indices"]),
            confirm_indices=tuple(int(x) for x in d["confirm_indices"]),
            regimes_by_doc={int(k): str(v) for k, v in d["regimes_by_doc"].items()},
            regime_cutoffs=RegimeCutoffs.from_dict(d["regime_cutoffs"]),
            doc_bytes={int(k): int(v) for k, v in d["doc_bytes"].items()},
            manifest_sha256=str(d.get("manifest_sha256", "")),
            regime_counts={str(k): dict(v) for k, v in (d.get("regime_counts") or {}).items()},
        )


def compute_fit_unigram_idf(fit_docs: Sequence[np.ndarray], vocab_size: int) -> np.ndarray:
    """Compute fit-only smooth document-level IDF `(V,) float64` strictly from `fit_docs`."""
    V = int(vocab_size)
    df = np.zeros(V, dtype=np.int64)
    n_docs = 0
    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) == 0:
            continue
        n_docs += 1
        uniq = np.unique(arr)
        valid = uniq[(uniq >= 0) & (uniq < V)]
        df[valid] += 1
    idf = np.log((float(n_docs) + 1.0) / (df.astype(np.float64) + 1.0)) + 1.0
    return np.ascontiguousarray(idf, dtype=np.float64)


def compute_doc_regime_features(
    enc_docs: Sequence[np.ndarray],
    raw_docs: Sequence[bytes],
    fit_idf: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute doc-intrinsic + fit-only IDF features `(doc_bytes, rare_idf_rate, self_repeat_rate)`."""
    n = len(raw_docs)
    if len(enc_docs) != n:
        raise ValueError(f"enc_docs len ({len(enc_docs)}) != raw_docs len ({n})")
    idf = np.asarray(fit_idf, dtype=np.float64)
    V = len(idf)
    doc_bytes = np.empty(n, dtype=np.int64)
    rare_idf_rate = np.empty(n, dtype=np.float64)
    self_repeat_rate = np.empty(n, dtype=np.float64)

    for i in range(n):
        doc_bytes[i] = len(raw_docs[i])
        arr = np.asarray(enc_docs[i], dtype=np.int32)
        t_len = len(arr)
        if t_len == 0:
            rare_idf_rate[i] = 0.0
            self_repeat_rate[i] = 0.0
            continue
        clipped = np.clip(arr, 0, V - 1)
        rare_idf_rate[i] = float(idf[clipped].mean())
        n_unique = int(np.unique(arr).size)
        # Exact fraction of token occurrences repeating an earlier in-doc token: (T - U) / T
        self_repeat_rate[i] = float(t_len - n_unique) / float(t_len)

    return {
        "doc_bytes": doc_bytes,
        "rare_idf_rate": rare_idf_rate,
        "self_repeat_rate": self_repeat_rate,
    }


def _doc_partition_hash_key(doc_idx: int, raw: bytes) -> bytes:
    d_sha = hashlib.sha256(raw).digest()
    return hashlib.sha256(f"{PARTITION_SEED_PREFIX}|{int(doc_idx)}|".encode("ascii") + d_sha).digest()


def _fit_cutoffs_strictly_on_cal(
    cal_indices: Sequence[int],
    doc_bytes: np.ndarray,
    rare_idf_rate: np.ndarray,
    self_repeat_rate: np.ndarray,
) -> RegimeCutoffs:
    """Freeze the 3 regime median cutoffs STRICTLY on `cal_indices` (ZERO touch of search/confirm!)."""
    if not cal_indices:
        raise ValueError("cal_indices cannot be empty when fitting regime cutoffs")
    idx = np.asarray(cal_indices, dtype=np.int64)
    cb = doc_bytes[idx].astype(np.float64)
    ci = rare_idf_rate[idx]
    cr = self_repeat_rate[idx]
    med_b = float(np.median(cb))
    short_m = cb <= med_b
    long_m = cb > med_b
    med_idf = float(np.median(ci[short_m])) if np.any(short_m) else float(np.median(ci))
    med_rep = float(np.median(cr[long_m])) if np.any(long_m) else float(np.median(cr))
    return RegimeCutoffs(med_bytes=med_b, med_idf_short=med_idf, med_rep_long=med_rep)


def _count_regimes_by_split(
    cal_idx: Sequence[int],
    search_idx: Sequence[int],
    confirm_idx: Sequence[int],
    regimes_by_doc: dict[int, str],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for sname, sidx in (("cal", cal_idx), ("search", search_idx), ("confirm", confirm_idx)):
        cnts = {r: 0 for r in REGIME_NAMES}
        for i in sidx:
            cnts[regimes_by_doc[int(i)]] += 1
        out[sname] = cnts
    return out


def build_strict331_partition(
    gate_enc_docs: Sequence[np.ndarray],
    gate_raw_docs: Sequence[bytes],
    gate_overlaps: np.ndarray,
    fit_idf: np.ndarray,
    *,
    strict_thresh: float = 0.05,
    cal_frac: float = 0.20,
    min_regime_search: int = 15,
    enforce_min_regime: bool = True,
) -> PartitionPlan:
    """Build canonical deterministic `strict331_3way` partition (`cal=20%`, `search=40%`, `confirm=40%`).

    Zero-leakage construction:
    1. Filter `STRICT331` (`gate_overlaps <= strict_thresh`).
    2. Sort all strict docs by deterministic `sha256("abacus-epistemic-v1|<idx>|" + sha256(raw))`.
    3. Take the first `round(cal_frac * N_strict)` docs as `strict_cal` (66 docs for N=331) and
       freeze the 4-regime median cutoffs STRICTLY on `strict_cal` (never touching search/confirm!).
    4. Classify all strict docs via those frozen `strict_cal` cutoffs, then split the remaining
       docs (`strict_search ∪ strict_confirm`) alternating `confirm / search` within each regime
       in hash order so `strict_search` (132) and `strict_confirm` (133) are regime-balanced to ±1 doc!
    """
    ov = np.asarray(gate_overlaps, dtype=np.float64)
    if len(ov) != len(gate_raw_docs):
        raise ValueError(f"gate_overlaps len ({len(ov)}) != gate_raw_docs len ({len(gate_raw_docs)})")
    strict_all = [int(i) for i in np.nonzero(ov <= float(strict_thresh))[0].tolist()]
    n_strict = len(strict_all)
    if n_strict < 6:
        raise ValueError(f"Too few strict docs ({n_strict}) to form a 3-way partition")

    feats = compute_doc_regime_features(gate_enc_docs, gate_raw_docs, fit_idf)
    db = feats["doc_bytes"]
    ri = feats["rare_idf_rate"]
    sr = feats["self_repeat_rate"]

    # Deterministic hash order across strict docs
    hash_keys = {i: _doc_partition_hash_key(i, gate_raw_docs[i]) for i in strict_all}
    ordered = sorted(strict_all, key=lambda i: (hash_keys[i], i))

    n_cal = max(2, int(round(float(cal_frac) * n_strict)))
    n_cal = min(n_cal, n_strict - 2)
    cal_list = sorted(ordered[:n_cal])
    rem_list = ordered[n_cal:]

    # Freeze median cutoffs STRICTLY on strict_cal (zero touch of search or confirm!)
    cutoffs = _fit_cutoffs_strictly_on_cal(cal_list, db, ri, sr)

    regimes_by_doc: dict[int, str] = {}
    for i in strict_all:
        regimes_by_doc[i] = cutoffs.classify(int(db[i]), float(ri[i]), float(sr[i]))

    # Regime-stratified 50/50 split of remaining docs into strict_search and strict_confirm
    search_list: list[int] = []
    confirm_list: list[int] = []
    by_reg: dict[str, list[int]] = {r: [] for r in REGIME_NAMES}
    for i in rem_list:
        by_reg[regimes_by_doc[i]].append(i)

    # Alternate assignment globally across regimes so total confirm = ceil(rem/2) = 133, search = floor(rem/2) = 132
    toggle = 0
    for r in REGIME_NAMES:
        for i in by_reg[r]:
            if toggle % 2 == 0:
                confirm_list.append(i)
            else:
                search_list.append(i)
            toggle += 1

    search_list.sort()
    confirm_list.sort()

    rc = _count_regimes_by_split(cal_list, search_list, confirm_list, regimes_by_doc)
    if enforce_min_regime:
        for r in REGIME_NAMES:
            if rc["search"][r] < int(min_regime_search):
                raise RuntimeError(
                    f"Regime {r!r} has only {rc['search'][r]} docs in strict_search (< {min_regime_search})"
                )

    h = hashlib.sha256()
    for tag, arr in (("cal", cal_list), ("search", search_list), ("confirm", confirm_list)):
        h.update(f"{tag}:{','.join(str(x) for x in arr)}|".encode("ascii"))

    plan = PartitionPlan(
        name="strict331_3way",
        cal_indices=tuple(cal_list),
        search_indices=tuple(search_list),
        confirm_indices=tuple(confirm_list),
        regimes_by_doc=regimes_by_doc,
        regime_cutoffs=cutoffs,
        doc_bytes={i: int(db[i]) for i in strict_all},
        manifest_sha256=h.hexdigest(),
        regime_counts=rc,
    )
    plan.assert_disjoint_and_sealed()
    return plan


def build_dev_clean_3way_partition(
    dev_fit_clean_indices: Sequence[int],
    dev_val_clean_indices: Sequence[int],
    dev_enc_docs: Sequence[np.ndarray],
    dev_raw_docs: Sequence[bytes],
    fit_idf: np.ndarray,
) -> PartitionPlan:
    """Build secondary `dev_clean_3way` partition (`dev_m5_fit_clean -> cal`, stratified halves of `dev_val_clean`)."""
    cal_list = sorted(int(i) for i in dev_fit_clean_indices)
    val_all = [int(i) for i in dev_val_clean_indices]
    if set(cal_list) & set(val_all):
        raise ValueError("dev_fit_clean_indices and dev_val_clean_indices must be disjoint")
    all_idx = sorted(cal_list + val_all)

    feats = compute_doc_regime_features(dev_enc_docs, dev_raw_docs, fit_idf)
    db = feats["doc_bytes"]
    ri = feats["rare_idf_rate"]
    sr = feats["self_repeat_rate"]

    # Cutoffs frozen strictly on cal (dev_fit_clean)
    cutoffs = _fit_cutoffs_strictly_on_cal(cal_list, db, ri, sr)
    regimes_by_doc = {i: cutoffs.classify(int(db[i]), float(ri[i]), float(sr[i])) for i in all_idx}

    val_ordered = sorted(val_all, key=lambda i: (_doc_partition_hash_key(i, dev_raw_docs[i]), i))
    by_reg: dict[str, list[int]] = {r: [] for r in REGIME_NAMES}
    for i in val_ordered:
        by_reg[regimes_by_doc[i]].append(i)

    search_list: list[int] = []
    confirm_list: list[int] = []
    toggle = 0
    for r in REGIME_NAMES:
        for i in by_reg[r]:
            if toggle % 2 == 0:
                confirm_list.append(i)
            else:
                search_list.append(i)
            toggle += 1
    search_list.sort()
    confirm_list.sort()

    rc = _count_regimes_by_split(cal_list, search_list, confirm_list, regimes_by_doc)
    h = hashlib.sha256()
    for tag, arr in (("cal", cal_list), ("search", search_list), ("confirm", confirm_list)):
        h.update(f"{tag}:{','.join(str(x) for x in arr)}|".encode("ascii"))

    plan = PartitionPlan(
        name="dev_clean_3way",
        cal_indices=tuple(cal_list),
        search_indices=tuple(search_list),
        confirm_indices=tuple(confirm_list),
        regimes_by_doc=regimes_by_doc,
        regime_cutoffs=cutoffs,
        doc_bytes={i: int(db[i]) for i in all_idx},
        manifest_sha256=h.hexdigest(),
        regime_counts=rc,
    )
    plan.assert_disjoint_and_sealed()
    return plan


# ---------------------------------------------------------------------------
# §2.2 Historical WT-103 `.f32` Dump Discovery & Fail-Closed Token Recovery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HistoricalArmDump:
    """One deduplicated historical WT-103 gate `.f32` dump aligned to the 429 gate docs."""

    arm_id: str
    raw_arm_name: str
    split: str
    run_id: str
    path: Path
    sha256: str
    context: str
    chrono_rank: int
    is_pre_acbl_prefix: bool
    is_breakthrough_milestone: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "raw_arm_name": self.raw_arm_name,
            "split": self.split,
            "run_id": self.run_id,
            "path": str(self.path),
            "sha256": self.sha256,
            "context": self.context,
            "chrono_rank": int(self.chrono_rank),
            "is_pre_acbl_prefix": bool(self.is_pre_acbl_prefix),
            "is_breakthrough_milestone": bool(self.is_breakthrough_milestone),
        }


def _canonical_arm_id(split: str, raw_arm: str) -> str:
    if split == "wt103_v2_500m" and raw_arm == "s2_b_sparse":
        return "s2_b_sparse_500m"
    return raw_arm


def discover_historical_wt103_dumps(
    runs_dir: str | Path = "data/v2-runs",
    *,
    expected_f32_bytes: int = GATE_EXACT_F32_BYTES,
) -> list[HistoricalArmDump]:
    """Scan `runs_dir/*/results/dumps/{wt103_v2_64m,wt103_v2_500m}__*.f32`, verify length, deduplicate, and sort."""
    root = Path(runs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Historical runs_dir not found: {root}")

    # Collect candidates sorted by run directory name ascending (earliest chronological run first)
    raw_hits: list[tuple[str, str, str, Path]] = []
    for run_path in sorted(p for p in root.iterdir() if p.is_dir()):
        dumps_dir = run_path / "results" / "dumps"
        if not dumps_dir.is_dir():
            continue
        for f32_path in sorted(dumps_dir.glob("*.f32")):
            fname = f32_path.name
            if "__" not in fname:
                continue
            split, rest = fname.split("__", 1)
            if split not in ("wt103_v2_64m", "wt103_v2_500m"):
                continue
            raw_arm = rest[:-4]  # strip .f32
            if f32_path.stat().st_size != int(expected_f32_bytes):
                raise RuntimeError(
                    f"Byte-length mismatch on {f32_path}: got {f32_path.stat().st_size}, expected {expected_f32_bytes}"
                )
            raw_hits.append((run_path.name, split, raw_arm, f32_path))

    seen_sha_by_split: set[tuple[str, str]] = set()
    seen_arm_id: set[str] = set()
    chrono_pos = {name: i for i, name in enumerate(ALL_CHRONO_24_ARMS)}
    deduped: list[HistoricalArmDump] = []

    for run_id, split, raw_arm, f32_path in raw_hits:
        sha = _file_sha256(f32_path)
        arm_id = _canonical_arm_id(split, raw_arm)
        if (split, sha) in seen_sha_by_split or arm_id in seen_arm_id:
            continue
        seen_sha_by_split.add((split, sha))
        seen_arm_id.add(arm_id)
        rank = chrono_pos.get(arm_id, 10_000 + len(deduped))
        ctx = _ARM_CONTEXT_MAP.get(arm_id, f"{split}_other")
        deduped.append(
            HistoricalArmDump(
                arm_id=arm_id,
                raw_arm_name=raw_arm,
                split=split,
                run_id=run_id,
                path=f32_path,
                sha256=sha,
                context=ctx,
                chrono_rank=rank,
                is_pre_acbl_prefix=(arm_id in PRE_ACBL_11_ARMS),
                is_breakthrough_milestone=(arm_id in BREAKTHROUGH_MILESTONES),
            )
        )

    deduped.sort(key=lambda d: (d.chrono_rank, d.run_id, d.arm_id))
    return deduped


def per_doc_nats_from_f32(
    f32_or_path: str | Path | np.ndarray,
    gate_doc_bytes: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Exact `fp64` sum of per-byte losses for every gate doc from a `.f32` dump."""
    if isinstance(f32_or_path, (str, Path)):
        f32 = np.fromfile(Path(f32_or_path), dtype="<f4")
    else:
        f32 = np.asarray(f32_or_path, dtype="<f4")
    db = np.asarray(gate_doc_bytes, dtype=np.int64)
    tot_b = int(db.sum())
    if len(f32) != tot_b:
        raise ValueError(f"f32 len ({len(f32)}) != sum(gate_doc_bytes) ({tot_b})")
    out = np.zeros(len(db), dtype=np.float64)
    pos = 0
    for i, nb in enumerate(db.tolist()):
        if nb > 0:
            out[i] = float(f32[pos : pos + nb].astype(np.float64).sum())
            pos += nb
    return out


def recover_token_nlls_from_f32_dump(
    dump_path: str | Path,
    enc_docs: Sequence[np.ndarray],
    bpe: ByteBPE,
    expected_bpe_sha256: str,
    *,
    bpe_path: str | Path | None = None,
) -> list[np.ndarray]:
    """Fail-closed exact `fp64` token-level NLL recovery `nll_tok[t] = sum(per_byte[b0:b1])` (§0 E4, §2.2).

    Verifies BOTH exact `bpe_sha256` (refusing cross-BPE contamination between 64m and 500m!) AND
    exact total byte length match before returning per-doc `float64` arrays.
    """
    actual_sha = _file_sha256(Path(bpe_path)) if bpe_path is not None else bpe_canonical_sha256(bpe)
    if actual_sha != str(expected_bpe_sha256):
        raise RuntimeError(
            f"Fail-closed BPE SHA-256 mismatch in recover_token_nlls_from_f32_dump: "
            f"got {actual_sha}, expected {expected_bpe_sha256}"
        )

    f32 = np.fromfile(Path(dump_path), dtype="<f4")
    tok_lens_lut = np.asarray([len(v) for v in bpe.vocab], dtype=np.int64)

    expected_bytes = 0
    doc_tok_lens: list[np.ndarray] = []
    for d in enc_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) == 0:
            doc_tok_lens.append(np.empty(0, dtype=np.int64))
            continue
        tl = tok_lens_lut[arr]
        doc_tok_lens.append(tl)
        expected_bytes += int(tl.sum())

    if len(f32) != expected_bytes:
        raise RuntimeError(
            f"Fail-closed byte-alignment mismatch for {dump_path}: "
            f"f32 has {len(f32)} bytes, encoded docs decode to {expected_bytes} bytes"
        )

    f64 = f32.astype(np.float64, copy=False)
    out: list[np.ndarray] = []
    pos = 0
    for tl in doc_tok_lens:
        n_tok = len(tl)
        if n_tok == 0:
            out.append(np.empty(0, dtype=np.float64))
            continue
        n_b = int(tl.sum())
        seg = f64[pos : pos + n_b]
        pos += n_b
        starts = np.empty(n_tok, dtype=np.int64)
        starts[0] = 0
        if n_tok > 1:
            np.cumsum(tl[:-1], out=starts[1:])
        tok_nlls = np.add.reduceat(seg, starts)
        out.append(np.ascontiguousarray(tok_nlls, dtype=np.float64))
    return out


# ---------------------------------------------------------------------------
# §2.3 `AdaptiveShardSplitter`, Exact Byte-Weighted Probes & OOD Replay
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShardPlan:
    """Zero-overhead byte-weighted additive shard partition over `search` docs."""

    fitted_on: str
    partition_name: str
    search_doc_indices: tuple[int, ...]
    shards: list[list[int]]            # absolute doc indices into gate_docs (or dev_docs)
    shards_local: list[list[int]]      # local indices 0..len(search_doc_indices)-1
    shard_names: tuple[str, ...]
    shard_bytes: list[int]
    shard_weights: list[float]         # exact B_i / B_search summing to 1.0
    shard_cost_priors: list[float]     # B_i / 1000.0
    regimes_by_doc: dict[int, str]
    regime_counts_per_shard: list[dict[str, int]]
    item_stats: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def verify_additive_invariants(self) -> None:
        flat_local = [idx for sh in self.shards_local for idx in sh]
        if sorted(flat_local) != list(range(len(self.search_doc_indices))):
            raise AssertionError("ShardPlan shards_local do not form a clean partition of search docs")
        tot_b = sum(self.shard_bytes)
        if tot_b <= 0:
            raise AssertionError("ShardPlan total bytes must be > 0")
        if abs(sum(self.shard_weights) - 1.0) > 1e-12:
            raise AssertionError(f"ShardPlan shard_weights sum {sum(self.shard_weights)} != 1.0")
        for b, w in zip(self.shard_bytes, self.shard_weights):
            if abs(w - (float(b) / float(tot_b))) > 1e-12:
                raise AssertionError("ShardPlan shard_weight does not equal exact byte fraction B_i / B_search")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted_on": self.fitted_on,
            "partition_name": self.partition_name,
            "search_doc_indices": list(self.search_doc_indices),
            "shards": [list(s) for s in self.shards],
            "shards_local": [list(s) for s in self.shards_local],
            "shard_names": list(self.shard_names),
            "shard_bytes": [int(x) for x in self.shard_bytes],
            "shard_weights": [float(x) for x in self.shard_weights],
            "shard_cost_priors": [float(x) for x in self.shard_cost_priors],
            "regimes_by_doc": {str(k): v for k, v in sorted(self.regimes_by_doc.items())},
            "regime_counts_per_shard": [dict(c) for c in self.regime_counts_per_shard],
            "item_stats": list(self.item_stats),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ShardPlan:
        plan = cls(
            fitted_on=str(d["fitted_on"]),
            partition_name=str(d["partition_name"]),
            search_doc_indices=tuple(int(x) for x in d["search_doc_indices"]),
            shards=[[int(x) for x in s] for s in d["shards"]],
            shards_local=[[int(x) for x in s] for s in d["shards_local"]],
            shard_names=tuple(str(x) for x in d["shard_names"]),
            shard_bytes=[int(x) for x in d["shard_bytes"]],
            shard_weights=[float(x) for x in d["shard_weights"]],
            shard_cost_priors=[float(x) for x in d["shard_cost_priors"]],
            regimes_by_doc={int(k): str(v) for k, v in d["regimes_by_doc"].items()},
            regime_counts_per_shard=[{str(k): int(v) for k, v in c.items()} for c in d["regime_counts_per_shard"]],
            item_stats=list(d.get("item_stats") or []),
            meta=dict(d.get("meta") or {}),
        )
        plan.verify_additive_invariants()
        return plan


def save_shard_plan(plan: ShardPlan, path: str | Path) -> str:
    p = Path(path)
    _atomic_write_json(p, plan.to_dict())
    return _file_sha256(p)


def load_shard_plan(path: str | Path) -> ShardPlan:
    return ShardPlan.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _default_shard_sizes(n_items: int) -> tuple[int, ...]:
    if n_items >= 80:
        return (16, 16, 32, n_items - 64)
    if n_items >= 16:
        s1 = max(2, n_items // 8)
        s2 = max(2, n_items // 8)
        s3 = max(2, n_items // 4)
        s4 = n_items - (s1 + s2 + s3)
        return (s1, s2, s3, s4)
    if n_items >= 4:
        q = n_items // 4
        return (q, q, q, n_items - 3 * q)
    return (n_items,)


def _build_shard_plan_from_local_shards(
    search_doc_indices: Sequence[int],
    gate_doc_bytes: Sequence[int] | np.ndarray,
    regimes_by_doc: dict[int, str],
    shards_local: list[list[int]],
    *,
    fitted_on: str,
    partition_name: str = "strict331_3way",
    item_stats: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> ShardPlan:
    s_idx = tuple(int(i) for i in search_doc_indices)
    db = np.asarray(gate_doc_bytes, dtype=np.int64)
    shards_abs: list[list[int]] = [[s_idx[loc] for loc in sh] for sh in shards_local]
    shard_bytes = [int(sum(int(db[g_i]) for g_i in sh)) for sh in shards_abs]
    tot_b = sum(shard_bytes)
    if tot_b <= 0:
        raise ValueError("Total search bytes must be > 0")
    shard_weights = [float(b) / float(tot_b) for b in shard_bytes]
    shard_cost_priors = [float(b) / 1000.0 for b in shard_bytes]
    shard_names = tuple(f"shard_{k + 1}" for k in range(len(shards_abs)))
    regime_counts_per_shard: list[dict[str, int]] = []
    for sh in shards_abs:
        cnts = {r: 0 for r in REGIME_NAMES}
        for g_i in sh:
            reg = regimes_by_doc.get(g_i, "unknown")
            cnts[reg] = cnts.get(reg, 0) + 1
        regime_counts_per_shard.append(cnts)
    plan = ShardPlan(
        fitted_on=fitted_on,
        partition_name=partition_name,
        search_doc_indices=s_idx,
        shards=shards_abs,
        shards_local=[list(s) for s in shards_local],
        shard_names=shard_names,
        shard_bytes=shard_bytes,
        shard_weights=shard_weights,
        shard_cost_priors=shard_cost_priors,
        regimes_by_doc={g_i: regimes_by_doc[g_i] for g_i in s_idx},
        regime_counts_per_shard=regime_counts_per_shard,
        item_stats=list(item_stats or []),
        meta=dict(meta or {}),
    )
    plan.verify_additive_invariants()
    return plan


def fit_epistemic_shard_plan(
    search_doc_indices: Sequence[int],
    gate_doc_bytes: Sequence[int] | np.ndarray,
    regimes_by_doc: dict[int, str],
    fit_doc_nats_matrix: np.ndarray,
    *,
    shard_sizes: Sequence[int] | None = None,
    cost_power: float = 0.75,
    diversity: bool = True,
    fitted_on: str = "pre_acbl_11",
    partition_name: str = "strict331_3way",
    meta: dict[str, Any] | None = None,
) -> ShardPlan:
    """Fit `AdaptiveShardSplitter` on `fit_doc_nats_matrix` `(n_fit_arms, n_search_docs)` strictly on `search`."""
    ep = _import_epistemic()
    AdaptiveShardSplitter = ep["AdaptiveShardSplitter"]

    s_idx = tuple(int(i) for i in search_doc_indices)
    n_items = len(s_idx)
    db = np.asarray(gate_doc_bytes, dtype=np.int64)
    s_bytes = db[np.asarray(s_idx, dtype=np.int64)].astype(np.float64)
    if np.any(s_bytes <= 0):
        raise ValueError("All search docs must have byte length > 0")
    mat = np.asarray(fit_doc_nats_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != n_items:
        raise ValueError(f"fit_doc_nats_matrix shape {mat.shape} != (*, {n_items})")

    sizes = tuple(int(x) for x in shard_sizes) if shard_sizes is not None else _default_shard_sizes(n_items)
    regimes_list = [regimes_by_doc[g_i] for g_i in s_idx]

    # Exact Contract v2 §2.3 scoring:
    # outcome_matrix[m, d] = -100.0 * doc_nats_per_byte[m, d]
    # total_scores[m] = -100.0 * byte_weighted_search_nats_per_byte[m]
    # item_costs[d] = doc_bytes[d] / 1000.0
    outcome_matrix = (-100.0 * (mat / s_bytes[None, :])).tolist()
    tot_b = float(s_bytes.sum())
    total_scores = (-100.0 * (mat.sum(axis=1) / tot_b)).tolist()
    item_costs = (s_bytes / 1000.0).tolist()

    splitter = AdaptiveShardSplitter(
        n_items=n_items,
        shard_sizes=sizes,
        diversity=bool(diversity),
        cost_power=float(cost_power),
        groups=regimes_list,
    ).fit(outcome_matrix, total_scores, item_costs=item_costs, groups=regimes_list)

    stats_rows = [
        {
            "local_idx": int(st.item_idx),
            "gate_doc_idx": int(s_idx[st.item_idx]),
            "regime": regimes_list[st.item_idx],
            "doc_bytes": int(s_bytes[st.item_idx]),
            "mean_score": float(st.solve_rate),
            "variance": float(st.variance),
            "discrimination": float(st.discrimination),
            "priority": float(st.priority),
        }
        for st in splitter.item_stats
    ]
    return _build_shard_plan_from_local_shards(
        s_idx,
        db,
        regimes_by_doc,
        splitter.shards(),
        fitted_on=fitted_on,
        partition_name=partition_name,
        item_stats=stats_rows,
        meta=meta,
    )


def make_random_shard_plan(
    search_doc_indices: Sequence[int],
    gate_doc_bytes: Sequence[int] | np.ndarray,
    regimes_by_doc: dict[int, str],
    *,
    shard_sizes: Sequence[int] | None = None,
    seed: int = 20261201,
    partition_name: str = "strict331_3way",
) -> ShardPlan:
    """Build a deterministic random shard ordering baseline with identical shard sizes."""
    n_items = len(search_doc_indices)
    sizes = tuple(int(x) for x in shard_sizes) if shard_sizes is not None else _default_shard_sizes(n_items)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_items).tolist()
    shards_local: list[list[int]] = []
    pos = 0
    for sz in sizes:
        shards_local.append(perm[pos : pos + sz])
        pos += sz
    return _build_shard_plan_from_local_shards(
        search_doc_indices,
        gate_doc_bytes,
        regimes_by_doc,
        shards_local,
        fitted_on=f"random_seed_{seed}",
        partition_name=partition_name,
    )


def build_chained_shard_probes(
    shard_plan: ShardPlan,
    *,
    prefix_depends_on: Sequence[str] = (),
    fns: Sequence[Any] | None = None,
) -> list[Any]:
    """Build strictly chained `SpecEval` `Probe`s ( B4: `stage0_guard -> shard_1 -> ... -> shard_4`)."""
    ep = _import_epistemic()
    Probe = ep["Probe"]
    shard_plan.verify_additive_invariants()

    probes: list[Any] = []
    prev_deps = tuple(str(x) for x in prefix_depends_on)
    for i, name in enumerate(shard_plan.shard_names):
        fn = fns[i] if fns is not None else None
        probes.append(
            Probe(
                name=name,
                fn=fn,
                cost_prior=float(shard_plan.shard_cost_priors[i]),
                depends_on=prev_deps,
                shard_weight=float(shard_plan.shard_weights[i]),
                description=(
                    f"IRT additive byte-weighted {name} "
                    f"({len(shard_plan.shards[i])} docs, {shard_plan.shard_bytes[i]:,} B, "
                    f"w={shard_plan.shard_weights[i]:.4f})"
                ),
            )
        )
        prev_deps = (name,)
    return probes


def _rankdata_average_ties(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def spearman_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Exact deterministic Spearman rank correlation (average ties, no SciPy dependency)."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if len(ax) != len(ay) or len(ax) < 2:
        return float("nan")
    rx = _rankdata_average_ties(ax)
    ry = _rankdata_average_ties(ay)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def build_stage_a_replay_items(
    arms: Sequence[HistoricalArmDump],
    all_search_doc_nats: np.ndarray,
    shard_plan: ShardPlan,
    search_doc_bytes: np.ndarray,
) -> list[Any]:
    """Convert historical arms + `search` per-doc nats into exact byte-weighted `ReplayItem`s."""
    ep = _import_epistemic()
    ReplayItem = ep["ReplayItem"]
    shard_plan.verify_additive_invariants()
    s_bytes = np.asarray(search_doc_bytes, dtype=np.float64)
    tot_b = float(s_bytes.sum())

    items: list[Any] = []
    for m, arm in enumerate(arms):
        doc_nats = all_search_doc_nats[m]
        target_score = float(-100.0 * (doc_nats.sum() / tot_b))
        probe_outputs: dict[str, float] = {}
        probe_costs: dict[str, float] = {}
        recon = 0.0
        for s_i, sname in enumerate(shard_plan.shard_names):
            loc = shard_plan.shards_local[s_i]
            sh_b = float(shard_plan.shard_bytes[s_i])
            sh_score = float(-100.0 * (doc_nats[loc].sum() / sh_b))
            probe_outputs[sname] = sh_score
            probe_costs[sname] = float(shard_plan.shard_cost_priors[s_i])
            recon += float(shard_plan.shard_weights[s_i]) * sh_score
        if abs(recon - target_score) > 1e-11:
            raise AssertionError(
                f"Additive byte-weighted reconstruction mismatch on {arm.arm_id}: {recon} vs {target_score}"
            )
        items.append(
            ReplayItem(
                candidate_id=arm.arm_id,
                context=arm.context,
                target_score=target_score,
                probe_outputs=probe_outputs,
                probe_costs=probe_costs,
            )
        )
    return items


def _make_stage_a_policies(shard_names: Sequence[str], *, min_warmup: int = 6) -> dict[str, Any]:
    ep = _import_epistemic()
    AlwaysFullPolicy = ep["AlwaysFullPolicy"]
    FixedCascadePolicy = ep["FixedCascadePolicy"]
    AdaptiveVOIPolicy = ep["AdaptiveVOIPolicy"]
    ThresholdSpec = ep["ThresholdSpec"]
    return {
        "always_full": AlwaysFullPolicy(),
        "fixed_cascade_conformal": FixedCascadePolicy(
            list(shard_names),
            use_conformal=True,
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=4),
            min_warmup=int(min_warmup),
        ),
        "voi_conformal": AdaptiveVOIPolicy(
            exit_mode="conformal",
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=4),
            min_warmup=int(min_warmup),
            audit_rate=0.10,
            use_leverage_scaling=True,
            protect_new_context=True,
        ),
        "voi_ev": AdaptiveVOIPolicy(
            exit_mode="expected_value",
            ev_ratio=0.25,
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=4),
            min_warmup=int(min_warmup),
            audit_rate=0.10,
            use_leverage_scaling=True,
            protect_new_context=True,
        ),
    }


def _replay_report_to_dict(
    rep: Any,
    items: Sequence[Any],
    plan: ShardPlan,
    milestones: Sequence[str],
    *,
    min_warmup: int = 6,
) -> dict[str, Any]:
    by_cid = {r.candidate_id: r for r in rep.results}
    milestone_status: dict[str, dict[str, Any]] = {}
    all_milestones_survived = True
    for m_id in milestones:
        if m_id not in by_cid:
            continue
        res = by_cid[m_id]
        survived = (not res.exited_early) and (not res.invalid)
        if not survived:
            all_milestones_survived = False
        milestone_status[m_id] = {
            "survived_full_eval": survived,
            "exited_early": bool(res.exited_early),
            "exit_stage": res.exit_stage,
            "exit_reason": res.exit_reason,
            "score": res.score,
            "total_cost": round(float(res.total_cost), 4),
        }

    # Exact post-warmup oracle ceiling (if every post-warmup candidate with target < tau exits at shard_1)
    n_below_pw = 0
    for idx_i, (it, res) in enumerate(zip(items, rep.results)):
        if idx_i >= int(min_warmup) and res.threshold is not None and float(it.target_score) < float(res.threshold):
            n_below_pw += 1
    tot_c = float(sum(plan.shard_cost_priors))
    sh1_c = float(plan.shard_cost_priors[0])
    n_tot = len(items)
    oracle_cost = float(n_tot - n_below_pw) * tot_c + float(n_below_pw) * sh1_c
    oracle_ceiling = (float(n_tot) * tot_c / oracle_cost) if oracle_cost > 0.0 else 1.0
    oracle_capture_pct = (
        100.0 * (float(rep.speedup_x) - 1.0) / (oracle_ceiling - 1.0)
        if oracle_ceiling > 1.0 + 1e-12
        else 100.0
    )

    return {
        "policy": rep.policy_name,
        "n_candidates": int(rep.n_candidates),
        "total_cost": round(float(rep.total_cost), 4),
        "always_full_cost": round(float(rep.always_full_cost), 4),
        "speedup_x": float(rep.speedup_x),
        "oracle_ceiling_speedup_x": float(oracle_ceiling),
        "oracle_capture_pct": float(oracle_capture_pct),
        "below_tau_post_warmup": int(n_below_pw),
        "cost_saved_pct": float(rep.cost_saved_pct),
        "early_exits": int(rep.early_exits),
        "early_exit_rate_pct": float(rep.early_exit_rate_pct),
        "top1_found": bool(rep.top1_found),
        "top_k": int(rep.top_k),
        "topk_recall": float(rep.topk_recall),
        "false_negatives_above_tau": int(rep.false_negatives_above_tau),
        "candidates_above_tau_post_warmup": int(rep.candidates_above_tau_post_warmup),
        "empirical_fnr": None if rep.empirical_fnr is None else float(rep.empirical_fnr),
        "all_milestones_survived": all_milestones_survived,
        "milestones": milestone_status,
    }


def evaluate_stage_a_replay_on_matrix(
    arms: Sequence[HistoricalArmDump],
    search_doc_nats: np.ndarray,
    partition: PartitionPlan,
    gate_doc_bytes: Sequence[int] | np.ndarray,
    *,
    fit_arm_indices: Sequence[int],
    ood_arm_indices: Sequence[int],
    n_random_seeds: int = 20,
    base_seed: int = 20261201,
    min_warmup: int = 6,
    shard_sizes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Core strictly-out-of-sample Stage A replay benchmark (callable on both real 24-arm and smoke tests!).

    Strictly uses ONLY `partition.search_indices` — `partition.confirm_indices` is NEVER accessed.
    """
    ep = _import_epistemic()
    compare_policies = ep["compare_policies"]
    replay_archive = ep["replay_archive"]

    partition.assert_disjoint_and_sealed()
    s_idx = partition.search_indices
    db = np.asarray(gate_doc_bytes, dtype=np.int64)
    s_bytes = db[np.asarray(s_idx, dtype=np.int64)]

    mat = np.asarray(search_doc_nats, dtype=np.float64)
    if mat.shape != (len(arms), len(s_idx)):
        raise ValueError(f"search_doc_nats shape {mat.shape} != ({len(arms)}, {len(s_idx)})")

    fit_idx = list(fit_arm_indices)
    ood_idx = list(ood_arm_indices)

    # 1. Fit Primary OOD ShardPlan STRICTLY on `fit_arm_indices` (pre-ACBL 11 arms in production!)
    plan_primary = fit_epistemic_shard_plan(
        s_idx,
        db,
        partition.regimes_by_doc,
        mat[fit_idx],
        shard_sizes=shard_sizes,
        cost_power=0.75,
        diversity=True,
        fitted_on=f"pre_acbl_{len(fit_idx)}",
        partition_name=partition.name,
        meta={"fit_arms": [arms[i].arm_id for i in fit_idx], "ood_arms": [arms[i].arm_id for i in ood_idx]},
    )

    probes_primary = build_chained_shard_probes(plan_primary)
    items_all = build_stage_a_replay_items(arms, mat, plan_primary, s_bytes)

    # Split into 64m-only chronological subset & full 64m->500m subset
    idx_64m = [i for i, a in enumerate(arms) if a.split == "wt103_v2_64m"]
    items_64m = [items_all[i] for i in idx_64m] if idx_64m else list(items_all)

    # Run all 4 policies on BOTH 19-arm 64m and 24-arm 64m->500m replays
    reports_24 = compare_policies(
        items_all,
        probes_primary,
        _make_stage_a_policies(plan_primary.shard_names, min_warmup=min_warmup),
        top_k=4,
        seed=base_seed,
    )
    reports_19 = compare_policies(
        items_64m,
        probes_primary,
        _make_stage_a_policies(plan_primary.shard_names, min_warmup=min_warmup),
        top_k=4,
        seed=base_seed,
    )
    rep_24_map = {
        r.policy_name: _replay_report_to_dict(r, items_all, plan_primary, BREAKTHROUGH_MILESTONES, min_warmup=min_warmup)
        for r in reports_24
    }
    rep_19_map = {
        r.policy_name: _replay_report_to_dict(r, items_64m, plan_primary, BREAKTHROUGH_MILESTONES, min_warmup=min_warmup)
        for r in reports_19
    }

    # 1b. Realistic Evolutionary Arrival-Order Diagnostic: 20-seed shuffled permutations of the EXACT
    # same 24 real arms (since chronological history was monotonically ascending -> only 4 below-tau arms!).
    shuf_irt_spd: list[float] = []
    shuf_irt_top1: list[bool] = []
    shuf_irt_top4: list[float] = []
    shuf_irt_fnr: list[float] = []
    shuf_rand_spd: list[float] = []
    for s in range(int(n_random_seeds)):
        perm_rng = np.random.default_rng(int(base_seed) + 500 + s)
        perm_order = perm_rng.permutation(len(items_all)).tolist()
        perm_items = [items_all[i] for i in perm_order]
        pol_sh = _make_stage_a_policies(plan_primary.shard_names, min_warmup=min_warmup)["voi_ev"]
        rep_sh = replay_archive(perm_items, probes_primary, policy=pol_sh, policy_name="voi_ev", top_k=4, seed=base_seed + s)
        shuf_irt_spd.append(float(rep_sh.speedup_x))
        shuf_irt_top1.append(bool(rep_sh.top1_found))
        shuf_irt_top4.append(float(rep_sh.topk_recall))
        shuf_irt_fnr.append(0.0 if rep_sh.empirical_fnr is None else float(rep_sh.empirical_fnr))

        r_plan_s = make_random_shard_plan(
            s_idx, db, partition.regimes_by_doc, shard_sizes=shard_sizes, seed=int(base_seed) + 100 + s, partition_name=partition.name
        )
        r_items_s = build_stage_a_replay_items(arms, mat, r_plan_s, s_bytes)
        r_perm_items = [r_items_s[i] for i in perm_order]
        r_pol_sh = _make_stage_a_policies(r_plan_s.shard_names, min_warmup=min_warmup)["voi_ev"]
        r_rep_sh = replay_archive(
            r_perm_items, build_chained_shard_probes(r_plan_s), policy=r_pol_sh, policy_name="voi_ev", top_k=4, seed=base_seed + s
        )
        shuf_rand_spd.append(float(r_rep_sh.speedup_x))

    shuffled_24arm_diagnostic = {
        "n_permutations": int(n_random_seeds),
        "irt_shard1_byte_frac": float(plan_primary.shard_weights[0]),
        "irt_voi_ev_speedup_mean": float(np.mean(shuf_irt_spd)),
        "irt_voi_ev_speedup_std": float(np.std(shuf_irt_spd, ddof=1)) if len(shuf_irt_spd) > 1 else 0.0,
        "irt_voi_ev_top1_rate": float(np.mean(shuf_irt_top1)),
        "irt_voi_ev_top4_mean": float(np.mean(shuf_irt_top4)),
        "irt_voi_ev_fnr_mean": float(np.mean(shuf_irt_fnr)),
        "random_voi_ev_speedup_mean": float(np.mean(shuf_rand_spd)),
        "random_voi_ev_speedup_std": float(np.std(shuf_rand_spd, ddof=1)) if len(shuf_rand_spd) > 1 else 0.0,
        "irt_beats_random_shuffled_speedup": bool(float(np.mean(shuf_irt_spd)) > float(np.mean(shuf_rand_spd))),
    }

    # 2. Strictly Out-of-Sample Shard-1 Spearman & 20-seed Random Ordering Baseline on `ood_arm_indices`
    def _ood_shard1_spearman(plan: ShardPlan) -> float:
        loc1 = plan.shards_local[0]
        sh1_b = float(plan.shard_bytes[0])
        tot_b = float(s_bytes.sum())
        sh1_scores = [-100.0 * float(mat[i, loc1].sum() / sh1_b) for i in ood_idx]
        full_scores = [-100.0 * float(mat[i].sum() / tot_b) for i in ood_idx]
        return spearman_corr(sh1_scores, full_scores)

    irt_ood_spearman = _ood_shard1_spearman(plan_primary)
    rand_spearmans: list[float] = []
    rand_ev_speedups: list[float] = []
    rand_ev_top1: list[bool] = []
    rand_ev_top4: list[float] = []
    rand_conf_speedups: list[float] = []

    for s in range(int(n_random_seeds)):
        r_seed = int(base_seed) + 100 + s
        r_plan = make_random_shard_plan(
            s_idx, db, partition.regimes_by_doc, shard_sizes=shard_sizes, seed=r_seed, partition_name=partition.name
        )
        rand_spearmans.append(_ood_shard1_spearman(r_plan))
        r_probes = build_chained_shard_probes(r_plan)
        r_items = build_stage_a_replay_items(arms, mat, r_plan, s_bytes)
        pols = _make_stage_a_policies(r_plan.shard_names, min_warmup=min_warmup)
        r_ev = replay_archive(r_items, r_probes, policy=pols["voi_ev"], policy_name="voi_ev", top_k=4, seed=base_seed)
        r_cf = replay_archive(
            r_items, r_probes, policy=pols["voi_conformal"], policy_name="voi_conformal", top_k=4, seed=base_seed
        )
        rand_ev_speedups.append(float(r_ev.speedup_x))
        rand_ev_top1.append(bool(r_ev.top1_found))
        rand_ev_top4.append(float(r_ev.topk_recall))
        rand_conf_speedups.append(float(r_cf.speedup_x))

    # 3. Secondary diagnostics: fit on all 64m (19 arms) -> OOD test on 500m (5 arms), AND all-24 Stage B shards
    idx_500m = [i for i, a in enumerate(arms) if a.split == "wt103_v2_500m"]
    secondary_64m_to_500m: dict[str, Any] | None = None
    if len(idx_64m) >= 3 and len(idx_500m) >= 2:
        plan_64m = fit_epistemic_shard_plan(
            s_idx,
            db,
            partition.regimes_by_doc,
            mat[idx_64m],
            shard_sizes=shard_sizes,
            cost_power=0.75,
            diversity=True,
            fitted_on=f"all_64m_{len(idx_64m)}",
            partition_name=partition.name,
        )
        loc1_64 = plan_64m.shards_local[0]
        sh1_b_64 = float(plan_64m.shard_bytes[0])
        tot_b = float(s_bytes.sum())
        sp_500m = spearman_corr(
            [-100.0 * float(mat[i, loc1_64].sum() / sh1_b_64) for i in idx_500m],
            [-100.0 * float(mat[i].sum() / tot_b) for i in idx_500m],
        )
        secondary_64m_to_500m = {
            "fitted_on": plan_64m.fitted_on,
            "n_500m_ood_arms": len(idx_500m),
            "ood_500m_shard1_spearman": float(sp_500m),
            "shard_bytes": plan_64m.shard_bytes,
            "shard_weights": plan_64m.shard_weights,
        }

    plan_all24 = fit_epistemic_shard_plan(
        s_idx,
        db,
        partition.regimes_by_doc,
        mat,
        shard_sizes=shard_sizes,
        cost_power=0.75,
        diversity=True,
        fitted_on=f"all_{len(arms)}_for_stage_b",
        partition_name=partition.name,
        meta={"all_arms": [a.arm_id for a in arms]},
    )

    # 4. Stage A Kill-Bars KA1–KA4 (evaluated strictly on the Primary OOD Benchmark!)
    ev24 = rep_24_map["voi_ev"]
    ev19 = rep_19_map["voi_ev"]
    cf24 = rep_24_map["voi_conformal"]
    cf19 = rep_19_map["voi_conformal"]
    best_voi_24 = ev24 if ev24["speedup_x"] >= cf24["speedup_x"] else cf24
    best_voi_name = best_voi_24["policy"]
    best_voi_19 = rep_19_map[best_voi_name]

    ka1_pass = bool(
        best_voi_24["top1_found"]
        and best_voi_24["topk_recall"] >= 0.75
        and best_voi_19["top1_found"]
        and best_voi_19["topk_recall"] >= 0.75
    )
    fnr_24 = 0.0 if best_voi_24["empirical_fnr"] is None else float(best_voi_24["empirical_fnr"])
    fnr_19 = 0.0 if best_voi_19["empirical_fnr"] is None else float(best_voi_19["empirical_fnr"])
    ka2_pass = bool(
        best_voi_24["all_milestones_survived"]
        and best_voi_19["all_milestones_survived"]
        and fnr_24 <= 0.05
        and fnr_19 <= 0.05
    )
    ka3_pass = bool(best_voi_24["speedup_x"] >= 1.40)

    rand_sp_mean = float(np.mean(rand_spearmans)) if rand_spearmans else float("nan")
    rand_sp_std = float(np.std(rand_spearmans, ddof=1)) if len(rand_spearmans) > 1 else 0.0
    rand_spd_list = rand_ev_speedups if best_voi_name == "voi_ev" else rand_conf_speedups
    rand_spd_mean = float(np.mean(rand_spd_list)) if rand_spd_list else float("nan")
    rand_spd_std = float(np.std(rand_spd_list, ddof=1)) if len(rand_spd_list) > 1 else 0.0
    ka4_pass = bool(
        (math.isfinite(irt_ood_spearman) and math.isfinite(rand_sp_mean) and irt_ood_spearman > rand_sp_mean)
        or (best_voi_24["speedup_x"] > rand_spd_mean and best_voi_24["top1_found"])
    )

    return {
        "primary_policy": best_voi_name,
        "n_fit_arms": len(fit_idx),
        "n_ood_arms": len(ood_idx),
        "n_search_docs": len(s_idx),
        "n_confirm_docs_untouched": len(partition.confirm_indices),
        "confirm_touched": False,
        "primary_shard_plan": plan_primary.to_dict(),
        "stage_b_shard_plan": plan_all24.to_dict(),
        "replay_24arm": rep_24_map,
        "replay_19arm_64m": rep_19_map,
        "shuffled_24arm_evolutionary_replay": shuffled_24arm_diagnostic,
        "ood_irt_vs_random": {
            "n_ood_arms": len(ood_idx),
            "n_random_seeds": int(n_random_seeds),
            "irt_ood_shard1_spearman": float(irt_ood_spearman),
            "random_ood_shard1_spearman_mean": rand_sp_mean,
            "random_ood_shard1_spearman_std": rand_sp_std,
            "irt_beats_random_spearman": bool(irt_ood_spearman > rand_sp_mean),
            "irt_24arm_voi_ev_speedup_x": float(ev24["speedup_x"]),
            "random_24arm_voi_ev_speedup_mean": float(np.mean(rand_ev_speedups)),
            "random_24arm_voi_ev_speedup_std": float(np.std(rand_ev_speedups, ddof=1)) if len(rand_ev_speedups) > 1 else 0.0,
            "random_24arm_voi_ev_top1_rate": float(np.mean(rand_ev_top1)),
            "random_24arm_voi_ev_top4_mean": float(np.mean(rand_ev_top4)),
            "irt_24arm_voi_conformal_speedup_x": float(cf24["speedup_x"]),
            "random_24arm_voi_conformal_speedup_mean": float(np.mean(rand_conf_speedups)),
            "irt_beats_random_speedup": bool(best_voi_24["speedup_x"] > rand_spd_mean),
            "random_speedup_for_primary_mean": rand_spd_mean,
            "random_speedup_for_primary_std": rand_spd_std,
        },
        "secondary_64m_to_500m": secondary_64m_to_500m,
        "kill_bars": {
            "KA1_rank_recall": {
                "passed": ka1_pass,
                "policy": best_voi_name,
                "top1_24arm": best_voi_24["top1_found"],
                "top4_24arm": best_voi_24["topk_recall"],
                "top1_19arm": best_voi_19["top1_found"],
                "top4_19arm": best_voi_19["topk_recall"],
            },
            "KA2_ood_milestone_survival": {
                "passed": ka2_pass,
                "policy": best_voi_name,
                "all_milestones_24arm": best_voi_24["all_milestones_survived"],
                "all_milestones_19arm": best_voi_19["all_milestones_survived"],
                "empirical_fnr_24arm": best_voi_24["empirical_fnr"],
                "empirical_fnr_19arm": best_voi_19["empirical_fnr"],
            },
            "KA3_speedup_ge_1_40x": {
                "passed": ka3_pass,
                "policy": best_voi_name,
                "speedup_24arm": best_voi_24["speedup_x"],
                "oracle_ceiling_24arm": best_voi_24["oracle_ceiling_speedup_x"],
                "oracle_capture_pct_24arm": best_voi_24["oracle_capture_pct"],
                "below_tau_post_warmup_24arm": best_voi_24["below_tau_post_warmup"],
                "speedup_19arm": best_voi_19["speedup_x"],
                "shuffled_24arm_voi_ev_speedup_mean": shuffled_24arm_diagnostic["irt_voi_ev_speedup_mean"],
                "voi_ev_24arm": ev24["speedup_x"],
                "voi_conformal_24arm": cf24["speedup_x"],
            },
            "KA4_irt_beats_random_ood": {
                "passed": ka4_pass,
                "irt_ood_spearman": float(irt_ood_spearman),
                "random_ood_spearman_mean": rand_sp_mean,
                "irt_speedup_24arm": float(best_voi_24["speedup_x"]),
                "random_speedup_mean": rand_spd_mean,
            },
            "all_kill_bars_passed": bool(ka1_pass and ka2_pass and ka3_pass and ka4_pass),
        },
    }


def render_stage_a_summary_markdown(bench: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Abacus v2 — Epistemic Stage A Offline IRT Sharding & OOD Replay Benchmark")
    lines.append("")
    meta = bench.get("meta") or {}
    lines.append(
        f"- **Partition**: `{meta.get('partition_name')}` (`cal={meta.get('n_cal')}`, "
        f"`search={meta.get('n_search')}`, `confirm={meta.get('n_confirm')}` **SEALED / UNTOUCHED**)"
    )
    lines.append(
        f"- **Primary OOD Split**: fitted strictly on **`{bench['n_fit_arms']}` pre-ACBL `64m` arms** -> "
        f"evaluated OOD on **`{bench['n_ood_arms']}` held-out unseen arms** (`8` `64m` ACBL/wkn/tf_16m + `5` `500m`)."
    )
    lines.append("")
    lines.append("## 24-Arm Chronological Replay (`64m -> 500m`, Primary Pre-ACBL-11 Shards)")
    lines.append("| Policy | Cost | Full Cost | Speedup | Oracle Ceiling | Oracle Capture | Exits | Top-1 | Top-4 | FNR | Milestones |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|")
    for pname in ("always_full", "fixed_cascade_conformal", "voi_conformal", "voi_ev"):
        r = (bench.get("replay_24arm") or {}).get(pname)
        if not r:
            continue
        fnr_s = "0.0000" if r["empirical_fnr"] is None else f"{r['empirical_fnr']:.4f}"
        lines.append(
            f"| `{pname}` | {r['total_cost']:.1f} | {r['always_full_cost']:.1f} | "
            f"**{r['speedup_x']:.3f}x** | {r.get('oracle_ceiling_speedup_x', 1.0):.3f}x | "
            f"{r.get('oracle_capture_pct', 0.0):.1f}% | {r['early_exits']} | "
            f"{'PASS' if r['top1_found'] else 'FAIL'} | {r['topk_recall']:.3f} | {fnr_s} | "
            f"{'ALL' if r['all_milestones_survived'] else 'MISS'} |"
        )
    lines.append("")
    shuf = bench.get("shuffled_24arm_evolutionary_replay") or {}
    if shuf:
        lines.append("## 20-Seed Shuffled 24-Arm Evolutionary-Stream Replay (Exact Same 24 Real Dumps)")
        lines.append(
            f"- **IRT `voi_ev` (Shard-1 = `{shuf['irt_shard1_byte_frac']*100:.2f}%` of search bytes)**: "
            f"**`{shuf['irt_voi_ev_speedup_mean']:.2f}x ± {shuf['irt_voi_ev_speedup_std']:.2f}x`** "
            f"(Top-1 rate `{shuf['irt_voi_ev_top1_rate']:.2f}`, Top-4 `{shuf['irt_voi_ev_top4_mean']:.3f}`, "
            f"FNR `{shuf['irt_voi_ev_fnr_mean']:.4f}`) vs 20-seed random shards "
            f"`{shuf['random_voi_ev_speedup_mean']:.2f}x ± {shuf['random_voi_ev_speedup_std']:.2f}x`!"
        )
        lines.append("")
    ood = bench.get("ood_irt_vs_random") or {}
    lines.append("## Strictly Out-of-Sample IRT vs 20-Seed Random (`13` Unseen Arms)")
    lines.append(
        f"- **OOD Shard-1 Spearman**: IRT = **`{ood.get('irt_ood_shard1_spearman', float('nan')):.4f}`** vs "
        f"20-seed random = `{ood.get('random_ood_shard1_spearman_mean', float('nan')):.4f} ± {ood.get('random_ood_shard1_spearman_std', float('nan')):.4f}`"
    )
    lines.append(
        f"- **24-Arm `voi_ev` Speedup**: IRT = **`{ood.get('irt_24arm_voi_ev_speedup_x', float('nan')):.2f}x`** vs "
        f"20-seed random = `{ood.get('random_24arm_voi_ev_speedup_mean', float('nan')):.2f}x ± {ood.get('random_24arm_voi_ev_speedup_std', float('nan')):.2f}x` "
        f"(random top-1 rate `{ood.get('random_24arm_voi_ev_top1_rate', float('nan')):.2f}`, top-4 `{ood.get('random_24arm_voi_ev_top4_mean', float('nan')):.3f}`)"
    )
    lines.append("")
    kb = bench.get("kill_bars") or {}
    lines.append("## Stage A Kill-Bar Scorecard")
    for k in ("KA1_rank_recall", "KA2_ood_milestone_survival", "KA3_speedup_ge_1_40x", "KA4_irt_beats_random_ood"):
        lines.append(f"- **{k}**: `{kb.get(k)}`")
    lines.append(f"- **ALL KILL BARS PASSED**: `{kb.get('all_kill_bars_passed')}`")
    lines.append("")
    return "\n".join(lines) + "\n"


def _resolve_default_run13b_dir(runs_dir: Path) -> Path:
    cand = runs_dir / "20261127-step6b-acblv2-wt103-500m-r2" / "results" / "artifacts" / "wt103_v2_500m"
    if cand.is_dir():
        return cand
    for p in sorted(runs_dir.rglob("fit_overlap_manifest.json")):
        return p.parent
    raise FileNotFoundError(f"Could not locate Run 13b fit_overlap_manifest.json under {runs_dir}")


def run_stage_a_benchmark(
    *,
    data_dir: str | Path = "data",
    runs_dir: str | Path = "data/v2-runs",
    out_dir: str | Path = "results/epistemic_stage_a",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    n_random_seeds: int = 20,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Run the full real-data Stage A OOD IRT sharding & replay benchmark (zero `strict_confirm` touch!)."""
    dd = Path(data_dir)
    rd = Path(runs_dir)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    art_dir = Path(run13b_artifacts) if run13b_artifacts is not None else _resolve_default_run13b_dir(rd)
    bpe_path = art_dir / "bpe_v16384.json"
    ov_path = art_dir / "fit_overlap_manifest.json"
    if _file_sha256(bpe_path) != BPE_500M_SHA256:
        raise RuntimeError(f"Fail-closed 500m BPE SHA-256 mismatch at {bpe_path}")
    if _file_sha256(ov_path) != OVERLAP_MANIFEST_SHA256:
        raise RuntimeError(f"Fail-closed overlap manifest SHA-256 mismatch at {ov_path}")

    bpe = ByteBPE.load(bpe_path)
    ov_manifest = json.loads(ov_path.read_text(encoding="utf-8"))
    gate_overlaps = np.asarray(ov_manifest["gate_doc_overlaps"], dtype=np.float64)

    wt_path = (
        assert_training_path_only(Path(wiki_train))
        if wiki_train is not None
        else assert_training_path_only(dd / "wikitext103" / "wiki.train.tokens")
    )
    # Load wt103_v2_64m (only 64 MB fit to compute fit-only IDF cleanly in seconds; gate is bit-identical to 500m!)
    split64 = load_wt103_v2_64m(wt_path)
    gate_exhibits = verify_gate_raw_exhibits(split64.gate_raw)
    if gate_exhibits["n_docs"] != GATE_EXACT_DOCS or gate_exhibits["total_bytes"] != GATE_EXACT_BYTES:
        raise RuntimeError(f"Unexpected gate geometry: {gate_exhibits}")
    if not gate_exhibits["raw_concat_sha256"].startswith(GATE_RAW_CONCAT_SHA256_PREFIX):
        raise RuntimeError(f"Gate raw SHA mismatch: {gate_exhibits['raw_concat_sha256']}")

    # Compute fit-only IDF strictly on 500m fit or 64m fit? Contract §2.1: fit_docs + pinned 500m BPE!
    # Load wt103_v2_500m split to compute fit-only IDF on exact 500m fit_docs (or encode gate + fit with 500m BPE).
    split500 = load_wt103_v2_500m(wt_path)
    ex500 = verify_gate_raw_exhibits(split500.gate_raw)
    if ex500["raw_concat_sha256"] != gate_exhibits["raw_concat_sha256"]:
        raise RuntimeError("64m and 500m gate_raw are not bit-identical!")

    gate_enc = [bpe.encode(r) for r in split500.gate_raw]
    fit_enc_idf_docs = [bpe.encode(r) for r in split500.fit_raw]
    fit_idf = compute_fit_unigram_idf(fit_enc_idf_docs, bpe.vocab_size)
    del fit_enc_idf_docs

    # Canonical 3-way partition of STRICT331 (cal=66, search=132, confirm=133 SEALED!)
    partition = build_strict331_partition(gate_enc, split500.gate_raw, gate_overlaps, fit_idf)
    _atomic_write_json(od / "partition_strict331.json", partition.to_dict())

    # Also build & export secondary dev_clean_3way partition for future live GPU runs (§1.4)
    dev_enc = [bpe.encode(r) for r in split500.dev_raw]
    n_dev_fit = int(round(0.8 * len(dev_enc)))
    dev_fit_kept = [int(i) for i in ov_manifest["dev_fit_meta"]["kept_indices"]]
    dev_val_kept = [n_dev_fit + int(i) for i in ov_manifest["dev_val_meta"]["kept_indices"]]
    dev_part = build_dev_clean_3way_partition(dev_fit_kept, dev_val_kept, dev_enc, split500.dev_raw, fit_idf)
    _atomic_write_json(od / "partition_dev_clean.json", dev_part.to_dict())

    # Discover all 24 historical WT-103 .f32 dumps
    arms = discover_historical_wt103_dumps(rd)
    gate_doc_bytes = np.asarray([len(r) for r in split500.gate_raw], dtype=np.int64)
    s_idx_arr = np.asarray(partition.search_indices, dtype=np.int64)

    # Extract per-doc nats STRICTLY on partition.search_indices (NEVER strict_confirm!)
    search_doc_nats = np.empty((len(arms), len(s_idx_arr)), dtype=np.float64)
    for m, arm in enumerate(arms):
        all_nats = per_doc_nats_from_f32(arm.path, gate_doc_bytes)
        search_doc_nats[m] = all_nats[s_idx_arr]

    fit_arm_indices = [i for i, a in enumerate(arms) if a.is_pre_acbl_prefix]
    ood_arm_indices = [i for i, a in enumerate(arms) if not a.is_pre_acbl_prefix]

    bench = evaluate_stage_a_replay_on_matrix(
        arms,
        search_doc_nats,
        partition,
        gate_doc_bytes,
        fit_arm_indices=fit_arm_indices,
        ood_arm_indices=ood_arm_indices,
        n_random_seeds=n_random_seeds,
        base_seed=seed,
        min_warmup=6,
    )
    bench["meta"] = {
        "runner": "epistemic_shards.py",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bpe_500m_sha256": BPE_500M_SHA256,
        "overlap_manifest_sha256": OVERLAP_MANIFEST_SHA256,
        "gate_exhibits": gate_exhibits,
        "partition_name": partition.name,
        "partition_sha256": partition.manifest_sha256,
        "n_cal": len(partition.cal_indices),
        "n_search": len(partition.search_indices),
        "n_confirm": len(partition.confirm_indices),
        "regime_counts": partition.regime_counts,
        "n_historical_arms": len(arms),
        "arms": [a.to_dict() for a in arms],
    }

    # Persist both primary OOD shards & Stage B all-24 shards cleanly
    save_shard_plan(ShardPlan.from_dict(bench["primary_shard_plan"]), od / "shards_pre_acbl_11.json")
    save_shard_plan(ShardPlan.from_dict(bench["stage_b_shard_plan"]), od / "shards_all24_for_stage_b.json")
    _atomic_write_json(od / "replay_benchmark.json", bench)
    _atomic_write_text(od / "summary.md", render_stage_a_summary_markdown(bench))
    print(f"[epistemic_shards] Wrote Stage A replay benchmark & shards to {od}", flush=True)
    return bench


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Abacus v2 Epistemic Stage A Offline IRT Sharding & OOD Replay.")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--runs-dir", type=str, default="data/v2-runs")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n-random-seeds", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261201)
    args = p.parse_args(argv)

    run_stage_a_benchmark(
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        n_random_seeds=args.n_random_seeds,
        seed=args.seed,
    )
    return 0


__all__ = [
    "ALL_CHRONO_24_ARMS",
    "BPE_500M_SHA256",
    "BPE_64M_SHA256",
    "BREAKTHROUGH_MILESTONES",
    "GATE_EXACT_BYTES",
    "GATE_EXACT_DOCS",
    "GATE_EXACT_F32_BYTES",
    "HELD_OUT_500M_5_ARMS",
    "HELD_OUT_64M_8_ARMS",
    "OVERLAP_MANIFEST_SHA256",
    "PRE_ACBL_11_ARMS",
    "REGIME_NAMES",
    "HistoricalArmDump",
    "PartitionPlan",
    "RegimeCutoffs",
    "ShardPlan",
    "bpe_canonical_sha256",
    "build_chained_shard_probes",
    "build_dev_clean_3way_partition",
    "build_stage_a_replay_items",
    "build_strict331_partition",
    "compute_doc_regime_features",
    "compute_fit_unigram_idf",
    "discover_historical_wt103_dumps",
    "evaluate_stage_a_replay_on_matrix",
    "fit_epistemic_shard_plan",
    "load_shard_plan",
    "make_random_shard_plan",
    "per_doc_nats_from_f32",
    "recover_token_nlls_from_f32_dump",
    "render_stage_a_summary_markdown",
    "run_stage_a_benchmark",
    "save_shard_plan",
    "spearman_corr",
    "verify_gate_raw_exhibits",
]


if __name__ == "__main__":
    raise SystemExit(main())
