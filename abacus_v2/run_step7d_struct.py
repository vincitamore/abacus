"""Step 7 Track 7D Runner: Structural Shootout (D2 HPYP-∞, D3 Online Causal LDA, D1 Input-Dependent EMA).

Implements Step 7 locked contract v2 ( §1–§3 7D, §5):
- Strictly Tier-0 / Tier-1 (ZERO neural networks, ZERO hidden nonlinear activations,
  ZERO backpropagation, ZERO SGD/Adam, ZERO `index_add_`/`scatter_add_`, ZERO valid/test touch).
- Runs on the pinned nested `16m, 64m` scaling-slope ladder strictly inside `wt103_v2_500m.fit`
  via `slope_lab.py` (fixed Run 13b `bpe_v16384.json` + `fit_overlap_manifest.json` 387/331 masks).
- Per rung (`16m`, `64m`):
  * Loads `acbl_v2_{rung}_weights.npz` (shipped via `--extra-upload` in full mode; auto-fitted in
    smoke mode), refits `s2_b_sparse` and `wkn4` on the exact rung fit docs, and builds `mix3`
    (`GatedExpertMix` vs `BinnedLinearMix` selected strictly on `dev_val_clean` per §5 & R7;
    BOTH reported on `strict331`).
  * **Priority 1 — D2 (`d2_hpyp_inf`, `tier0`)**: All-Suffix Hierarchical Pitman-Yor Sequence
    Memoizer (depths 0..4 exact packed-uint64 CSR continuation tables + depths 5..64
    `ReversedSuffixArrayIndex` ranges with `<= 4096` scan / true-range scaling + golden-section
    20-scalar tuning on `dev_fit_clean`). Certifies standalone + `mix3_plus_d2` (both MV variants).
    Kill KD2 (64m): standalone `strict331 <= s2_b - 0.015` OR `MV >= 0.008` (`z >= 3`).
  * **Priority 2 — D3 (`d3_online_lda`, `tier1`)**: Deterministic full-batch variational EM LDA
    (`K=256`, 30 iters, CPU `fp64`, frozen `phi` `.npz` with SHA-256) + `O(K)` causal fold-in
    recursion. Certifies standalone + `mix3_plus_d3` (both MV variants) + first-use-type bucket
    anatomy on `strict331`.
    Kill KD3 (64m): `MV >= 0.006` (`z >= 3`) AND first-use-type gain `>= 2.0x` overall mean gain.
  * **Priority 3 — D1 (`d1_mult_state`, `tier1`, `16m` ONLY, time-boxed at 2h)**: Input-dependent
    decay EMA channel (`a_c in {0.5, 0.9, 0.98, 0.998}` over `<= 32` k-means clusters of `U_tok`,
    1 greedy coordinate pass with `<= 5` warm-started convex readout refit iters on `<= 2M`
    subsample, evaluated on `dev_all_clean`). Certifies standalone vs `acbl_v2(16m)`.
    Kill KD1 (16m): standalone `strict331 <= acbl_v2(16m) - 0.010` (`z >= 3`).
- Reports `slope_report` (`alpha_D` + paired 2000-resample bootstrap SE), paired `MV(64m) - MV(16m)`
  growth SE (`§5`), Holm-Bonferroni corrected p-values (`R7`), and full Markdown scorecard.

CLI usage:
    python -m abacus_v2.run_step7d_struct --mode smoke --data-dir data --out-dir <out> --device cpu --no-resume
    python -m abacus_v2.run_step7d_struct --mode full --data-dir <dir> --out-dir <out> --device cuda --rungs 16m,64m
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
    from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.mult_state import MultStateConfig, MultStateDecayPredictor
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.seq_memoizer import HPYPConfig, HPYPSequenceMemoizerPredictor
    from abacus_v2.slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SLOPE_BOOT_RESAMPLES,
        SLOPE_BOOT_SEED,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        lazy_sa_index,
        load_acbl_v2_weights,
        load_slope_context,
        paired_view_bootstrap,
        rung_fit_docs,
        save_acbl_v2_weights,
        slope_report,
    )
    from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from abacus_v2.topic_factor import (
        OnlineCausalLDAPredictor,
        OnlineLDAConfig,
        compute_first_use_anatomy,
    )
    from abacus_v2.word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor
else:
    from .acbl_v2 import ACBLv2Config, ACBLv2Predictor
    from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from .dasan import configure_determinism
    from .mult_state import MultStateConfig, MultStateDecayPredictor
    from .oof_logitboost import _rss_gb
    from .seq_memoizer import HPYPConfig, HPYPSequenceMemoizerPredictor
    from .slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SLOPE_BOOT_RESAMPLES,
        SLOPE_BOOT_SEED,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        lazy_sa_index,
        load_acbl_v2_weights,
        load_slope_context,
        paired_view_bootstrap,
        rung_fit_docs,
        save_acbl_v2_weights,
        slope_report,
    )
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from .topic_factor import (
        OnlineCausalLDAPredictor,
        OnlineLDAConfig,
        compute_first_use_anatomy,
    )
    from .word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor

# Pre-registered Track 7D Kill-Bar Thresholds (Step 7 contract v2 §3 7D)
KD2_STANDALONE_MIN_GAIN: float = 0.015  # strict331(64m) <= s2_b(64m) - 0.015 nats/B
KD2_MV_MIN_GAIN: float = 0.008          # MV(64m) >= 0.008 nats/B
KD3_MV_MIN_GAIN: float = 0.006          # MV(64m) >= 0.006 nats/B
KD3_FIRST_USE_MIN_RATIO: float = 2.0    # first-use-type gain >= 2.0x overall mean gain
KD1_STANDALONE_MIN_GAIN: float = 0.010  # strict331(16m) <= acbl_v2(16m) - 0.010 nats/B
DECISION_MIN_Z: float = 3.0             # Rule R6: paired doc-bootstrap z >= 3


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


def _resolve_run13b_artifacts(arg_val: str | None, inputs_dir: str | None) -> Path:
    cands: list[Path] = []
    if arg_val:
        cands.append(Path(arg_val))
    if inputs_dir:
        cands.append(Path(inputs_dir))
    cands.extend([
        Path("inputs"),
        Path("inputs"),
        Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m"),
    ])
    for c in cands:
        if (c / "bpe_v16384.json").is_file() and (c / "fit_overlap_manifest.json").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate Run 13b pinned artifacts (bpe_v16384.json, fit_overlap_manifest.json); "
        "pass --run13b-artifacts <dir> or --inputs-dir <dir>"
    )


def _locate_acbl_weights(
    rung: str,
    inputs_dir: str | None,
    out_dir: Path,
) -> Path | None:
    fname = f"acbl_v2_{rung}_weights.npz"
    cands: list[Path] = []
    if inputs_dir:
        p = Path(inputs_dir)
        cands.extend([p / fname, p / "artifacts" / fname, p / "results" / "artifacts" / fname])
    cands.extend([
        Path("inputs") / fname,
        Path("inputs") / fname,
        out_dir / "artifacts" / fname,
    ])
    for c in cands:
        if c.is_file():
            return c
    return None


def _load_ckpt_if_valid(
    ckpt_dir: Path, out_dir: Path, rung: str, arm: str, resume: bool
) -> tuple[dict[str, Any] | None, Path]:
    dump_path = out_dir / "dumps" / f"{rung}__{arm}.f32"
    ckpt_path = ckpt_dir / rung / f"{arm}.json"
    if resume and ckpt_path.is_file() and dump_path.is_file():
        rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if rec.get("passed_round_trip") and float(rec.get("probe_max_abs_diff", 1.0)) == 0.0:
            return rec, dump_path
    return None, dump_path


def _per_doc_nats(f32_path: Path, doc_bytes: np.ndarray) -> np.ndarray:
    f32 = np.fromfile(f32_path, dtype="<f4")
    out = np.zeros(len(doc_bytes), dtype=np.float64)
    pos = 0
    for i, nb in enumerate(doc_bytes.tolist()):
        if nb > 0:
            out[i] = float(f32[pos : pos + nb].astype(np.float64).sum())
            pos += nb
    return out


def compute_mv_growth_bootstrap(
    base_16_dump: Path,
    cand_16_dump: Path,
    base_64_dump: Path,
    cand_64_dump: Path,
    doc_bytes: np.ndarray,
    mask: np.ndarray,
    *,
    n_boot: int = SLOPE_BOOT_RESAMPLES,
    seed: int = SLOPE_BOOT_SEED,
) -> dict[str, Any]:
    """Exact paired doc-block bootstrap for `MV(64m) - MV(16m)` (§5 MV growth criterion)."""
    idx = np.nonzero(np.asarray(mask, dtype=np.bool_))[0]
    m = len(idx)
    if m == 0:
        return {
            "n_docs": 0,
            "mv_16m": float("nan"),
            "mv_64m": float("nan"),
            "mv_growth": float("nan"),
            "se": float("nan"),
            "z": float("nan"),
            "grows_with_D": False,
        }
    db = doc_bytes[idx].astype(np.float64)
    tot_b = float(db.sum())
    d16 = (_per_doc_nats(base_16_dump, doc_bytes) - _per_doc_nats(cand_16_dump, doc_bytes))[idx]
    d64 = (_per_doc_nats(base_64_dump, doc_bytes) - _per_doc_nats(cand_64_dump, doc_bytes))[idx]
    mv_16 = float(d16.sum() / tot_b)
    mv_64 = float(d64.sum() / tot_b)
    growth = mv_64 - mv_16

    rng = np.random.default_rng(int(seed))
    boot = rng.integers(0, m, size=(int(n_boot), m))
    b_sum = db[boot].sum(axis=1)
    g_boot = (d64[boot].sum(axis=1) - d16[boot].sum(axis=1)) / b_sum
    se = float(np.std(g_boot, ddof=1)) if n_boot > 1 else 0.0
    z = float(growth / se) if se > 0.0 else (float("inf") if growth > 0.0 else 0.0)
    return {
        "n_docs": int(m),
        "mv_16m": mv_16,
        "mv_64m": mv_64,
        "mv_growth": growth,
        "se": se,
        "z": z,
        "grows_with_D": bool(se > 0.0 and growth > 2.0 * se),
    }


def holm_bonferroni_adjust(z_by_name: dict[str, float]) -> dict[str, dict[str, float]]:
    """Compute two-sided normal p-values and Holm-Bonferroni adjusted p-values (Rule R7)."""
    items: list[tuple[str, float, float]] = []
    for name, z in z_by_name.items():
        zf = float(z)
        p_raw = math.erfc(abs(zf) / math.sqrt(2.0)) if math.isfinite(zf) else 1.0
        items.append((name, zf, p_raw))
    items.sort(key=lambda x: (x[2], x[0]))
    m = len(items)
    out: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for rank, (name, zf, p_raw) in enumerate(items):
        p_adj = min(1.0, p_raw * float(m - rank))
        if p_adj < running_max:
            p_adj = running_max
        else:
            running_max = p_adj
        out[name] = {
            "z": zf,
            "p_raw": float(p_raw),
            "p_holm": float(p_adj),
            "n_tests": int(m),
        }
    return out


def _top_freq_vocab_mask(fit_docs: Sequence[np.ndarray], vocab_size: int, top_k: int = 256) -> np.ndarray:
    counts = np.zeros(vocab_size, dtype=np.int64)
    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) > 0:
            counts += np.bincount(arr, minlength=vocab_size)
    k = min(int(top_k), vocab_size)
    # Ascending token-ID tie break via lexsort
    order = np.lexsort((np.arange(vocab_size, dtype=np.int32), -counts))
    mask = np.zeros(vocab_size, dtype=np.bool_)
    mask[order[:k]] = True
    return mask


def evaluate_step7d_kill_bars(
    results: dict[str, Any],
    all_dumps: dict[tuple[str, str], Path],
    ctx: SlopeContext | None = None,
    *,
    doc_bytes: np.ndarray | None = None,
    doc_ws: np.ndarray | None = None,
    strict_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate KD2 (64m), KD3 (64m), KD1 (16m), MV growth (`16m->64m`), and Holm correction."""
    if doc_bytes is None:
        assert ctx is not None
        doc_b = np.asarray([len(r) for r in ctx.enc.gate_raw], dtype=np.int64)
    else:
        doc_b = np.asarray(doc_bytes, dtype=np.int64)
    if doc_ws is None:
        assert ctx is not None
        doc_w = np.asarray([len(r.split()) for r in ctx.enc.gate_raw], dtype=np.int64)
    else:
        doc_w = np.asarray(doc_ws, dtype=np.int64)
    if strict_mask is None:
        assert ctx is not None
        strict = ctx.strict_mask
    else:
        strict = np.asarray(strict_mask, dtype=np.bool_)

    def _selected_variant(base_arm: str, rung: str) -> str | None:
        arms = (results.get("rungs", {}).get(rung) or {}).get("arms", {})
        rec = arms.get(base_arm) or {}
        sel_v = (rec.get("arm_meta") or {}).get("selected_variant")
        return str(sel_v) if sel_v in ("gated_two_stage", "binned_linear") else None

    def _resolve_variant_dump(base_arm: str, variant: str, rung: str) -> Path | None:
        sel_v = _selected_variant(base_arm, rung)
        if sel_v == variant:
            return all_dumps.get((base_arm, rung))
        return all_dumps.get((f"{base_arm}_{variant}", rung))

    def _matched_mv_dumps(cand_arm: str, rung: str) -> tuple[str | None, Path | None, Path | None]:
        """Resolve matched-machinery `(v*, mix3[v*], cand_arm[v*])`; fail closed if either dump missing."""
        v_star = _selected_variant(cand_arm, rung)
        if v_star is None:
            return None, None, None
        db = _resolve_variant_dump("mix3", v_star, rung)
        dc = _resolve_variant_dump(cand_arm, v_star, rung)
        if db is None or dc is None or not db.is_file() or not dc.is_file():
            return v_star, None, None
        return v_star, db, dc

    def _pair_paths(da: Path | None, db: Path | None) -> dict[str, Any] | None:
        if da is None or db is None or not da.is_file() or not db.is_file():
            return None
        return paired_view_bootstrap(
            np.fromfile(da, dtype="<f4"),
            np.fromfile(db, dtype="<f4"),
            doc_b,
            doc_w,
            strict,
        )

    def _pair(a_arm: str, b_arm: str, rung: str) -> dict[str, Any] | None:
        return _pair_paths(all_dumps.get((a_arm, rung)), all_dumps.get((b_arm, rung)))

    scorecard: dict[str, Any] = {}
    holm_z: dict[str, float] = {}

    # ---- KD2 (D2 HPYP-∞ at 64m, fallback to last rung if 64m absent) ----
    target_rung = "64m" if "64m" in results.get("rungs", {}) else (
        results["rung_order"][-1] if results.get("rung_order") else "16m"
    )
    target_arms = (results.get("rungs", {}).get(target_rung) or {}).get("arms", {})
    d2_stand = _pair("s2_b_sparse", "d2_hpyp_inf", target_rung)
    d2_v_star, d2_base_dump, d2_cand_dump = _matched_mv_dumps("mix3_plus_d2", target_rung)
    d2_mv = _pair_paths(d2_base_dump, d2_cand_dump)
    d2_mv_missing = ("mix3_plus_d2" in target_arms) and (d2_mv is None)
    if d2_stand is not None or d2_mv is not None or d2_mv_missing:
        stand_delta = float(d2_stand["delta_nats_per_byte"]) if d2_stand else float("nan")
        stand_z = float(d2_stand["z"]) if d2_stand else float("nan")
        mv_delta = float(d2_mv["delta_nats_per_byte"]) if d2_mv else float("nan")
        mv_z = float(d2_mv["z"]) if d2_mv else float("nan")
        if math.isfinite(stand_z):
            holm_z[f"d2_standalone_vs_s2b_{target_rung}"] = stand_z
        if math.isfinite(mv_z):
            holm_z[f"d2_mv_vs_mix3_{target_rung}"] = mv_z

        stand_pass = bool(math.isfinite(stand_delta) and stand_delta >= KD2_STANDALONE_MIN_GAIN and stand_z >= DECISION_MIN_Z)
        mv_pass = bool(math.isfinite(mv_delta) and mv_delta >= KD2_MV_MIN_GAIN and mv_z >= DECISION_MIN_Z)
        stand_point = bool(math.isfinite(stand_delta) and stand_delta >= KD2_STANDALONE_MIN_GAIN)
        mv_point = bool(math.isfinite(mv_delta) and mv_delta >= KD2_MV_MIN_GAIN)
        if stand_pass or mv_pass:
            verdict = "PASS"
        elif d2_mv_missing or (stand_point and abs(stand_z) < DECISION_MIN_Z) or (mv_point and abs(mv_z) < DECISION_MIN_Z):
            verdict = "INCONCLUSIVE"
        else:
            verdict = "KILL"

        mv_growth = None
        v16_d2, b16_d2, c16_d2 = _matched_mv_dumps("mix3_plus_d2", "16m")
        v64_d2, b64_d2, c64_d2 = _matched_mv_dumps("mix3_plus_d2", "64m")
        if (
            b16_d2 is not None and c16_d2 is not None and b64_d2 is not None and c64_d2 is not None
            and b16_d2.is_file() and c16_d2.is_file() and b64_d2.is_file() and c64_d2.is_file()
        ):
            mv_growth = compute_mv_growth_bootstrap(b16_d2, c16_d2, b64_d2, c64_d2, doc_b, strict)
            mv_growth["variant_16m"] = v16_d2
            mv_growth["variant_64m"] = v64_d2

        d2_mv_gated = _pair_paths(
            _resolve_variant_dump("mix3", "gated_two_stage", target_rung),
            _resolve_variant_dump("mix3_plus_d2", "gated_two_stage", target_rung),
        )
        d2_mv_linear = _pair_paths(
            _resolve_variant_dump("mix3", "binned_linear", target_rung),
            _resolve_variant_dump("mix3_plus_d2", "binned_linear", target_rung),
        )

        scorecard["kd2_hpyp_inf"] = {
            "rung": target_rung,
            "verdict": verdict,
            "selected_mv_variant": d2_v_star,
            "missing_matched_variant_dump": bool(d2_mv_missing),
            "standalone_vs_s2b_strict331": d2_stand,
            "mv_vs_mix3_strict331": d2_mv,
            "mv_gated_strict331": d2_mv_gated,
            "mv_linear_strict331": d2_mv_linear,
            "thresholds": {
                "standalone_min_gain": KD2_STANDALONE_MIN_GAIN,
                "mv_min_gain": KD2_MV_MIN_GAIN,
                "min_z": DECISION_MIN_Z,
            },
            "mv_growth_16m_to_64m": mv_growth,
        }

    # ---- KD3 (D3 Online Causal LDA at 64m) ----
    d3_v_star, d3_base_dump, d3_cand_dump = _matched_mv_dumps("mix3_plus_d3", target_rung)
    d3_mv = _pair_paths(d3_base_dump, d3_cand_dump)
    d3_mv_missing = ("mix3_plus_d3" in target_arms) and (d3_mv is None)
    d3_anat = (
        (results.get("rungs", {}).get(target_rung) or {})
        .get("d3_first_use_anatomy_strict331")
    )
    if d3_mv is not None or d3_mv_missing:
        mv_delta = float(d3_mv["delta_nats_per_byte"]) if d3_mv else float("nan")
        mv_z = float(d3_mv["z"]) if d3_mv else float("nan")
        if math.isfinite(mv_z):
            holm_z[f"d3_mv_vs_mix3_{target_rung}"] = mv_z
        fu_ratio = float(d3_anat.get("first_use_to_mean_ratio", float("nan"))) if d3_anat else float("nan")
        fu_ok = bool(math.isfinite(fu_ratio) and fu_ratio >= KD3_FIRST_USE_MIN_RATIO)
        mv_point = bool(math.isfinite(mv_delta) and mv_delta >= KD3_MV_MIN_GAIN)
        if d3_mv_missing:
            verdict = "INCONCLUSIVE"
        elif mv_point and mv_z >= DECISION_MIN_Z and fu_ok:
            verdict = "PASS"
        elif mv_point and fu_ok and abs(mv_z) < DECISION_MIN_Z:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "KILL"

        mv_growth = None
        v16_d3, b16_d3, c16_d3 = _matched_mv_dumps("mix3_plus_d3", "16m")
        v64_d3, b64_d3, c64_d3 = _matched_mv_dumps("mix3_plus_d3", "64m")
        if (
            b16_d3 is not None and c16_d3 is not None and b64_d3 is not None and c64_d3 is not None
            and b16_d3.is_file() and c16_d3.is_file() and b64_d3.is_file() and c64_d3.is_file()
        ):
            mv_growth = compute_mv_growth_bootstrap(b16_d3, c16_d3, b64_d3, c64_d3, doc_b, strict)
            mv_growth["variant_16m"] = v16_d3
            mv_growth["variant_64m"] = v64_d3

        d3_mv_gated = _pair_paths(
            _resolve_variant_dump("mix3", "gated_two_stage", target_rung),
            _resolve_variant_dump("mix3_plus_d3", "gated_two_stage", target_rung),
        )
        d3_mv_linear = _pair_paths(
            _resolve_variant_dump("mix3", "binned_linear", target_rung),
            _resolve_variant_dump("mix3_plus_d3", "binned_linear", target_rung),
        )

        scorecard["kd3_online_lda"] = {
            "rung": target_rung,
            "verdict": verdict,
            "selected_mv_variant": d3_v_star,
            "missing_matched_variant_dump": bool(d3_mv_missing),
            "mv_vs_mix3_strict331": d3_mv,
            "mv_gated_strict331": d3_mv_gated,
            "mv_linear_strict331": d3_mv_linear,
            "first_use_anatomy_strict331": d3_anat,
            "first_use_ratio_ok": fu_ok,
            "thresholds": {
                "mv_min_gain": KD3_MV_MIN_GAIN,
                "first_use_min_ratio": KD3_FIRST_USE_MIN_RATIO,
                "min_z": DECISION_MIN_Z,
            },
            "mv_growth_16m_to_64m": mv_growth,
        }

    # ---- KD1 (D1 Input-Dependent Decay at 16m ONLY) ----
    d1_stand = _pair("acbl_v2", "d1_mult_state", "16m")
    if d1_stand is not None:
        d1_delta = float(d1_stand["delta_nats_per_byte"])
        d1_z = float(d1_stand["z"])
        if math.isfinite(d1_z):
            holm_z["d1_standalone_vs_acbl_16m"] = d1_z
        d1_point = bool(math.isfinite(d1_delta) and d1_delta >= KD1_STANDALONE_MIN_GAIN)
        if d1_point and d1_z >= DECISION_MIN_Z:
            verdict = "PASS"
        elif d1_point and abs(d1_z) < DECISION_MIN_Z:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "KILL"
        scorecard["kd1_mult_state"] = {
            "rung": "16m",
            "verdict": verdict,
            "standalone_vs_acbl_strict331": d1_stand,
            "thresholds": {
                "standalone_min_gain": KD1_STANDALONE_MIN_GAIN,
                "min_z": DECISION_MIN_Z,
            },
        }

    scorecard["holm_bonferroni"] = holm_bonferroni_adjust(holm_z)
    return scorecard


def render_step7d_summary_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 7 Track 7D Structural Shootout Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')}) | "
        f"**Rungs**: `{meta.get('rungs')}` | **Variants**: `{meta.get('variants')}`"
    )
    lines.append(
        f"- **Pinned BPE SHA-256**: `{meta.get('bpe_sha256', '')[:16]}...` | "
        f"**Overlap Manifest SHA-256**: `{meta.get('overlap_manifest_sha256', '')[:16]}...`"
    )
    lines.append("")
    lines.append("| Rung | Arm | Tier | RT | DevVal nats/B | Raw WS PPL | Clean387 WS PPL | Strict331 WS PPL | Strict nats/B | Fit s | Cert s |")
    lines.append("|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|")

    for rung in results.get("rung_order", []):
        arms = (results.get("rungs", {}).get(rung) or {}).get("arms", {})
        for arm, rec in arms.items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            cg = rec.get("clean_gate_metrics") or {}
            c_ws = float((cg.get("clean_fit_dedup") or {}).get("ws_ppl", float("nan")))
            s_sub = cg.get("strict_fit_dedup") or {}
            s_ws = float(s_sub.get("ws_ppl", float("nan")))
            s_npb = float(s_sub.get("cdf_nats_per_byte", float("nan")))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            lines.append(
                f"| `{rung}` | `{arm}` | `{rec.get('tier')}` | {rt} | "
                f"{float(rec.get('dev_nats_per_byte', float('nan'))):.5f} | "
                f"{float(rec.get('whitespace_token_ppl', float('nan'))):.2f} | "
                f"{c_ws:.2f} | {s_ws:.2f} | {s_npb:.5f} | "
                f"{float(rec.get('fit_secs', 0.0)):.1f} | {cert_s:.1f} |"
            )
    lines.append("")

    kb = results.get("kill_bars") or {}
    lines.append("## Track 7D Kill-Bar Scorecard (`strict331`, paired doc-bootstrap `z >= 3`)")
    if "kd2_hpyp_inf" in kb:
        k2 = kb["kd2_hpyp_inf"]
        st = k2.get("standalone_vs_s2b_strict331") or {}
        mv = k2.get("mv_vs_mix3_strict331") or {}
        gr = k2.get("mv_growth_16m_to_64m") or {}
        lines.append(
            f"- **KD2 (`d2_hpyp_inf`, rung `{k2['rung']}`)**: **{k2['verdict']}** — "
            f"standalone vs `s2_b`: `{float(st.get('delta_nats_per_byte', float('nan'))):+.5f}` nats/B "
            f"(z=`{float(st.get('z', float('nan'))):.2f}`) | "
            f"MV vs `mix3`: `{float(mv.get('delta_nats_per_byte', float('nan'))):+.5f}` nats/B "
            f"(z=`{float(mv.get('z', float('nan'))):.2f}`, dPPL=`{float(mv.get('delta_ws_ppl', float('nan'))):+.2f}`)"
        )
        if gr:
            lines.append(
                f"  - MV growth `16m -> 64m`: `{gr['mv_growth']:+.5f}` +/- `{gr['se']:.5f}` "
                f"(z=`{gr['z']:.2f}`, grows_with_D=`{gr['grows_with_D']}`)"
            )
    if "kd3_online_lda" in kb:
        k3 = kb["kd3_online_lda"]
        mv = k3.get("mv_vs_mix3_strict331") or {}
        an = k3.get("first_use_anatomy_strict331") or {}
        gr = k3.get("mv_growth_16m_to_64m") or {}
        lines.append(
            f"- **KD3 (`d3_online_lda`, rung `{k3['rung']}`)**: **{k3['verdict']}** — "
            f"MV vs `mix3`: `{float(mv.get('delta_nats_per_byte', float('nan'))):+.5f}` nats/B "
            f"(z=`{float(mv.get('z', float('nan'))):.2f}`, dPPL=`{float(mv.get('delta_ws_ppl', float('nan'))):+.2f}`) | "
            f"first-use/mean ratio=`{float(an.get('first_use_to_mean_ratio', float('nan'))):.2f}x` "
            f"(need `>= 2.0x`: `{k3.get('first_use_ratio_ok')}`)"
        )
        if gr:
            lines.append(
                f"  - MV growth `16m -> 64m`: `{gr['mv_growth']:+.5f}` +/- `{gr['se']:.5f}` "
                f"(z=`{gr['z']:.2f}`, grows_with_D=`{gr['grows_with_D']}`)"
            )
    if "kd1_mult_state" in kb:
        k1 = kb["kd1_mult_state"]
        st = k1.get("standalone_vs_acbl_strict331") or {}
        lines.append(
            f"- **KD1 (`d1_mult_state`, rung `16m`)**: **{k1['verdict']}** — "
            f"standalone vs `acbl_v2(16m)`: `{float(st.get('delta_nats_per_byte', float('nan'))):+.5f}` nats/B "
            f"(z=`{float(st.get('z', float('nan'))):.2f}`, dPPL=`{float(st.get('delta_ws_ppl', float('nan'))):+.2f}`)"
        )
    holm = kb.get("holm_bonferroni") or {}
    if holm:
        lines.append("")
        lines.append("### Holm-Bonferroni Corrected p-values (Rule R7)")
        for name, hrec in holm.items():
            lines.append(
                f"- `{name}`: z=`{hrec['z']:.2f}`, p_raw=`{hrec['p_raw']:.3e}`, p_holm=`{hrec['p_holm']:.3e}`"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def _certify_mv_pair(
    ctx: SlopeContext,
    dense_experts: Sequence[Any],
    arm_name: str,
    rung: str,
    od: Path,
    cd: Path,
    baseline_dump: Path,
    *,
    mode: str,
    fit_device: str,
    resume: bool,
    rung_arms: dict[str, dict[str, Any]],
    all_recs: dict[tuple[str, str], dict[str, Any]],
    all_dumps: dict[tuple[str, str], Path],
) -> tuple[dict[str, Any], Path]:
    """Fit both §5 MV variants strictly on `dev_fit_clean`/`dev_val_clean`, certify BOTH on strict331."""
    rec_sel, dump_sel = _load_ckpt_if_valid(cd, od, rung, arm_name, resume)
    if rec_sel is not None:
        rung_arms[arm_name] = rec_sel
        all_recs[(arm_name, rung)] = rec_sel
        all_dumps[(arm_name, rung)] = dump_sel
        sel_v = (rec_sel.get("arm_meta") or {}).get("selected_variant")
        if sel_v in ("gated_two_stage", "binned_linear"):
            alt_v = "binned_linear" if sel_v == "gated_two_stage" else "gated_two_stage"
            rec_alt, dump_alt = _load_ckpt_if_valid(cd, od, rung, f"{arm_name}_{alt_v}", resume)
            if rec_alt is not None:
                rung_arms[f"{arm_name}_{alt_v}"] = rec_alt
                all_recs[(f"{arm_name}_{alt_v}", rung)] = rec_alt
                all_dumps[(f"{arm_name}_{alt_v}", rung)] = dump_alt
        return rec_sel, dump_sel

    t0 = time.perf_counter()
    max_dt = 8_192 if mode == "smoke" else 160_000
    chosen_var, chosen_mix, mv_summary = fit_and_select_mv_combiner(
        dense_experts,
        [],
        ctx.dev_fit_clean,
        ctx.dev_val_clean,
        ctx.bpe.vocab_size,
        name_prefix=f"{arm_name}_{rung}",
        max_dev_tokens=max_dt,
        fit_device=fit_device,
    )
    mix_fit_s = time.perf_counter() - t0
    chosen_mix.name = arm_name
    alt_var = "binned_linear" if chosen_var == "gated_two_stage" else "gated_two_stage"
    alt_mix = mv_summary["variants"][alt_var]
    alt_mix.name = f"{arm_name}_{alt_var}"

    rec_sel = certify_arm(
        ctx,
        chosen_mix,
        arm_name,
        rung,
        od,
        cd,
        baseline_dump=baseline_dump,
        extra_meta={
            "selected_variant": chosen_var,
            "gated_two_stage_val_nll": mv_summary["gated_two_stage_val_nll"],
            "binned_linear_val_nll": mv_summary["binned_linear_val_nll"],
            "gated_diagnostics": mv_summary["gated_diagnostics"],
            "linear_diagnostics": mv_summary["linear_diagnostics"],
        },
        fit_secs=mix_fit_s,
    )
    rec_alt = certify_arm(
        ctx,
        alt_mix,
        f"{arm_name}_{alt_var}",
        rung,
        od,
        cd,
        baseline_dump=baseline_dump,
        extra_meta={"variant": alt_var, "is_alternate_mv_variant": True},
        fit_secs=mix_fit_s,
    )
    rung_arms[arm_name] = rec_sel
    all_recs[(arm_name, rung)] = rec_sel
    all_dumps[(arm_name, rung)] = dump_sel
    rung_arms[f"{arm_name}_{alt_var}"] = rec_alt
    all_recs[(f"{arm_name}_{alt_var}", rung)] = rec_alt
    all_dumps[(f"{arm_name}_{alt_var}", rung)] = od / "dumps" / f"{rung}__{arm_name}_{alt_var}.f32"
    return rec_sel, dump_sel


def run_step7d_struct(
    *,
    mode: str = "smoke",
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    inputs_dir: str | Path | None = None,
    out_dir: str | Path = "results/step7d_struct",
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    rungs: tuple[str, ...] = ("16m", "64m"),
    variants: tuple[str, ...] = ("d2", "d3", "d1"),
    d1_time_budget_secs: float | None = None,
    fit_acbl_if_missing: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    configure_determinism(20261201)
    od = Path(out_dir)
    cd = Path(checkpoint_dir) if checkpoint_dir is not None else (od / "checkpoints")
    od.mkdir(parents=True, exist_ok=True)
    cd.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        ctx = build_smoke_slope_context(data_dir=data_dir, out_dir=od, wiki_train=wiki_train, vocab_size=512)
    else:
        art_dir = _resolve_run13b_artifacts(
            str(run13b_artifacts) if run13b_artifacts else None,
            str(inputs_dir) if inputs_dir else None,
        )
        ctx = load_slope_context(data_dir, od, art_dir, wiki_train=wiki_train, verify_bpe_sha256=True)

    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    v_set = {v.lower() for v in variants}

    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7d_struct.py",
            "mode": mode,
            "device": device,
            "gpu_name": gpu_name,
            "rungs": list(rungs),
            "variants": list(variants),
            "bpe_sha256": ctx.bpe_sha256,
            "overlap_manifest_sha256": ctx.overlap_manifest_sha256,
            "vocab_size": int(ctx.bpe.vocab_size),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": platform.platform(),
        },
        "rung_order": list(rungs),
        "rungs": {},
        "slope_report": None,
        "kill_bars": None,
    }

    all_recs: dict[tuple[str, str], dict[str, Any]] = {}
    all_dumps: dict[tuple[str, str], Path] = {}

    for rung in rungs:
        print(
            f"\n========== Step 7D Structural Shootout Rung: {rung} "
            f"(mode={mode}, device={device}, rss={_rss_gb():.2f} GiB) ==========",
            flush=True,
        )
        fit_docs = rung_fit_docs(ctx, rung)
        rm = build_rung_manifest(ctx, rung)
        _atomic_write_json(od / "artifacts" / f"rung_{rung}_manifest.json", rm)

        rung_arms: dict[str, dict[str, Any]] = {}
        rung_entry: dict[str, Any] = {"manifest": rm, "arms": rung_arms}
        results["rungs"][rung] = rung_entry

        # ---- Base3: 1. acbl_v2 (loaded from slope_lab artifact; auto-fitted in smoke) ----
        acbl_cfg = ACBLv2Config.smoke(device=device) if mode == "smoke" else ACBLv2Config.full(device=device)
        acbl = ACBLv2Predictor(acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2")
        w_src = _locate_acbl_weights(rung, str(inputs_dir) if inputs_dir else None, od)
        loaded_w = False
        w_sha = ""
        acbl_fit_s = 0.0
        if w_src is not None:
            loaded_w = load_acbl_v2_weights(
                acbl, w_src, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map
            )
            if loaded_w:
                w_sha = hashlib.sha256(w_src.read_bytes()).hexdigest()
                acbl_fit_s = float(acbl.fit_diagnostics.get("fit_secs", 0.0))
                print(f"[step7d] Loaded frozen {w_src} (sha={w_sha[:12]}...)", flush=True)
        if not loaded_w:
            if mode == "full" and not fit_acbl_if_missing:
                raise FileNotFoundError(
                    f"Missing acbl_v2_{rung}_weights.npz in inputs_dir={inputs_dir!r}; "
                    "ship via --extra-upload or pass --fit-acbl-if-missing"
                )
            t0 = time.perf_counter()
            acbl.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
            acbl_fit_s = time.perf_counter() - t0
            w_dst = od / "artifacts" / f"acbl_v2_{rung}_weights.npz"
            w_sha = save_acbl_v2_weights(acbl, w_dst)
            w_src = w_dst

        rec_acbl, dump_acbl = _load_ckpt_if_valid(cd, od, rung, "acbl_v2", resume)
        if rec_acbl is None:
            rec_acbl = certify_arm(
                ctx, acbl, "acbl_v2", rung, od, cd,
                extra_meta={"weights_path": str(w_src), "weights_sha256": w_sha},
                fit_secs=acbl_fit_s,
            )
        rung_arms["acbl_v2"] = rec_acbl
        all_recs[("acbl_v2", rung)] = rec_acbl
        all_dumps[("acbl_v2", rung)] = dump_acbl

        # ---- Base3: 2. s2_b_sparse (use unfiltered dev_m5_fit when present, matching Run 13b) ----
        s2_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
        m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
        m1 = ArticleCachePredictor(m1_cfg, name="m1_cache_kn6")
        s2b = CompositionalSparsePredictor(s2_cfg, m1=m1, name="s2_b_sparse")
        s2b_dev = getattr(ctx, "dev_m5_fit", None) or ctx.dev_fit_clean
        t0 = time.perf_counter()
        s2b.fit(fit_docs, s2b_dev, ctx.bpe.vocab_size)
        s2b_fit_s = time.perf_counter() - t0
        rec_s2b, dump_s2b = _load_ckpt_if_valid(cd, od, rung, "s2_b_sparse", resume)
        if rec_s2b is None:
            rec_s2b = certify_arm(ctx, s2b, "s2_b_sparse", rung, od, cd, fit_secs=s2b_fit_s)
        rung_arms["s2_b_sparse"] = rec_s2b
        all_recs[("s2_b_sparse", rung)] = rec_s2b
        all_dumps[("s2_b_sparse", rung)] = dump_s2b

        # ---- Base3: 3. wkn4 ----
        wkn_cfg = WordBoundaryKNConfig.smoke(max_order=4) if mode == "smoke" else WordBoundaryKNConfig.full(max_order=4)
        wkn4 = WordBoundaryKNPredictor(cfg=wkn_cfg, piece_map=ctx.piece_map, name="wkn4")
        t0 = time.perf_counter()
        wkn4.fit(fit_docs, [], ctx.bpe.vocab_size)
        wkn_fit_s = time.perf_counter() - t0
        rec_wkn, dump_wkn = _load_ckpt_if_valid(cd, od, rung, "wkn4", resume)
        if rec_wkn is None:
            rec_wkn = certify_arm(ctx, wkn4, "wkn4", rung, od, cd, baseline_dump=dump_s2b, fit_secs=wkn_fit_s)
        rung_arms["wkn4"] = rec_wkn
        all_recs[("wkn4", rung)] = rec_wkn
        all_dumps[("wkn4", rung)] = dump_wkn

        # ---- Base3: 4. mix3 (baseline combiner for MV computation) ----
        _, dump_mix3 = _certify_mv_pair(
            ctx, [s2b, acbl, wkn4], "mix3", rung, od, cd, dump_s2b,
            mode=mode, fit_device=device, resume=resume,
            rung_arms=rung_arms, all_recs=all_recs, all_dumps=all_dumps,
        )

        # ---- Priority 1: D2 — HPYP-∞ Sequence Memoizer (`tier0`) ----
        if "d2" in v_set:
            d2_cfg = HPYPConfig.smoke() if mode == "smoke" else HPYPConfig.full()
            sa_idx = lazy_sa_index(ctx, rung)
            d2 = HPYPSequenceMemoizerPredictor(d2_cfg, sa_index=sa_idx, name="d2_hpyp_inf")
            t0 = time.perf_counter()
            d2.fit(fit_docs, ctx.dev_fit_clean, ctx.bpe.vocab_size)
            d2_fit_s = time.perf_counter() - t0
            d2_art_path = od / "artifacts" / f"d2_hpyp_{rung}_params.npz"
            d2_art_sha = d2.save_params(d2_art_path)

            rec_d2, dump_d2 = _load_ckpt_if_valid(cd, od, rung, "d2_hpyp_inf", resume)
            if rec_d2 is None:
                rec_d2 = certify_arm(
                    ctx, d2, "d2_hpyp_inf", rung, od, cd,
                    baseline_dump=dump_s2b,
                    extra_meta={
                        "artifact_path": str(d2_art_path),
                        "artifact_sha256": d2_art_sha,
                        "diagnostics": d2.diagnostics(),
                    },
                    fit_secs=d2_fit_s,
                )
            rung_arms["d2_hpyp_inf"] = rec_d2
            all_recs[("d2_hpyp_inf", rung)] = rec_d2
            all_dumps[("d2_hpyp_inf", rung)] = dump_d2

            _certify_mv_pair(
                ctx, [s2b, acbl, wkn4, d2], "mix3_plus_d2", rung, od, cd, dump_mix3,
                mode=mode, fit_device=device, resume=resume,
                rung_arms=rung_arms, all_recs=all_recs, all_dumps=all_dumps,
            )
            del d2
            ctx._sa_cache.pop(rung, None)
            gc.collect()

        # ---- Priority 2: D3 — Online Causal Topic LDA (`tier1`) ----
        if "d3" in v_set:
            d3_cfg = OnlineLDAConfig.smoke() if mode == "smoke" else OnlineLDAConfig.full()
            d3 = OnlineCausalLDAPredictor(d3_cfg, name="d3_online_lda")
            d3_art_path = od / "artifacts" / f"d3_lda_{rung}_phi.npz"
            if resume and d3_art_path.is_file():
                d3_art_sha = d3.load_artifact(d3_art_path)
                d3_fit_s = float(d3.fit_diagnostics.get("fit_secs", 0.0))
                print(f"[step7d] Loaded frozen {d3_art_path} (sha={d3_art_sha[:12]}...)", flush=True)
            else:
                t0 = time.perf_counter()
                d3.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
                d3_fit_s = time.perf_counter() - t0
                d3_art_sha = d3.save_artifact(d3_art_path)
                # Verify frozen artifact round-trip load (Rule R2)
                d3.load_artifact(d3_art_path, expected_sha256=d3_art_sha)

            rec_d3, dump_d3 = _load_ckpt_if_valid(cd, od, rung, "d3_online_lda", resume)
            if rec_d3 is None:
                rec_d3 = certify_arm(
                    ctx, d3, "d3_online_lda", rung, od, cd,
                    baseline_dump=dump_s2b,
                    extra_meta={
                        "artifact_path": str(d3_art_path),
                        "artifact_sha256": d3_art_sha,
                        "diagnostics": d3.diagnostics(),
                    },
                    fit_secs=d3_fit_s,
                )
            rung_arms["d3_online_lda"] = rec_d3
            all_recs[("d3_online_lda", rung)] = rec_d3
            all_dumps[("d3_online_lda", rung)] = dump_d3

            rec_mix_d3, dump_mix_d3 = _certify_mv_pair(
                ctx, [s2b, acbl, wkn4, d3], "mix3_plus_d3", rung, od, cd, dump_mix3,
                mode=mode, fit_device=device, resume=resume,
                rung_arms=rung_arms, all_recs=all_recs, all_dumps=all_dumps,
            )

            # Match base3 combiner variant to mix3_plus_d3's dev_val_clean-selected variant v* (fail closed)
            v_d3 = (rec_mix_d3.get("arm_meta") or {}).get("selected_variant")
            v_base = (rung_arms["mix3"].get("arm_meta") or {}).get("selected_variant")
            if v_d3 is None or v_d3 == v_base:
                anat_base_dump: Path | None = dump_mix3
            else:
                anat_base_dump = all_dumps.get((f"mix3_{v_d3}", rung))
            if anat_base_dump is None or not anat_base_dump.is_file():
                raise FileNotFoundError(
                    f"Fail-closed: missing matched mix3 dump for variant {v_d3!r} at rung {rung!r}"
                )
            top256 = _top_freq_vocab_mask(fit_docs, ctx.bpe.vocab_size, top_k=256)
            rung_entry["d3_first_use_anatomy_strict331"] = compute_first_use_anatomy(
                anat_base_dump,
                dump_mix_d3,
                ctx.enc.gate_docs,
                ctx.enc.gate_raw,
                ctx.bpe.token_byte_lengths(),
                doc_mask=ctx.strict_mask,
                top_freq_mask=top256,
            )
            del d3
            gc.collect()

        # ---- Priority 3: D1 — Input-Dependent Decay EMA (`16m` ONLY, time-boxed at 2h) ----
        if "d1" in v_set and rung == "16m":
            d1_cfg = MultStateConfig.smoke(device=device) if mode == "smoke" else MultStateConfig.full(device=device)
            if d1_time_budget_secs is not None:
                d1_cfg.time_budget_secs = float(d1_time_budget_secs)
            d1 = MultStateDecayPredictor(base=acbl, cfg=d1_cfg, name="d1_mult_state")
            d1_art_path = od / "artifacts" / "d1_mult_state_16m.npz"
            if resume and d1_art_path.is_file():
                d1_art_sha = d1.load_artifact(d1_art_path)
                d1_fit_s = float(d1.fit_diagnostics.get("fit_secs", 0.0))
                print(f"[step7d] Loaded frozen {d1_art_path} (sha={d1_art_sha[:12]}...)", flush=True)
            else:
                t0 = time.perf_counter()
                d1.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
                d1_fit_s = time.perf_counter() - t0
                d1_art_sha = d1.save_artifact(d1_art_path)
                d1.load_artifact(d1_art_path, expected_sha256=d1_art_sha)

            rec_d1, dump_d1 = _load_ckpt_if_valid(cd, od, rung, "d1_mult_state", resume)
            if rec_d1 is None:
                rec_d1 = certify_arm(
                    ctx, d1, "d1_mult_state", rung, od, cd,
                    baseline_dump=dump_acbl,
                    extra_meta={
                        "artifact_path": str(d1_art_path),
                        "artifact_sha256": d1_art_sha,
                        "diagnostics": d1.diagnostics(),
                    },
                    fit_secs=d1_fit_s,
                )
            rung_arms["d1_mult_state"] = rec_d1
            all_recs[("d1_mult_state", rung)] = rec_d1
            all_dumps[("d1_mult_state", rung)] = dump_d1
            del d1
            gc.collect()

        del acbl, s2b, m1, wkn4
        gc.collect()
        _atomic_write_json(od / "results.json", results)

    # Multi-rung slope report + Kill-Bar Scorecard + Holm Correction
    results["slope_report"] = slope_report(
        all_recs,
        all_dumps,
        gate_raw=ctx.enc.gate_raw,
        gate_overlaps=ctx.gate_overlaps,
        s2b_500m_strict_ws_ppl=RUN13B_S2B_500M_STRICT_WS_PPL,
    )
    results["kill_bars"] = evaluate_step7d_kill_bars(results, all_dumps, ctx)
    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_step7d_summary_markdown(results))
    print(f"[step7d] Complete — wrote {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return results


def merge_step7d_runs(
    merge_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    inputs_dir: str | Path | None = None,
    mode: str = "full",
) -> dict[str, Any]:
    """Merge harvested per-rung Step 7D run directories (`16m` + `64m`) into one unified report (0 CU)."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    merged_rungs: dict[str, Any] = {}
    all_recs: dict[tuple[str, str], dict[str, Any]] = {}
    all_dumps: dict[tuple[str, str], Path] = {}
    meta_first: dict[str, Any] = {}
    sample_rec: dict[str, Any] | None = None

    for mdir_raw in merge_dirs:
        mdir = Path(mdir_raw)
        res_p = mdir / "results.json"
        if not res_p.is_file():
            res_p = mdir / "results" / "results.json"
        if not res_p.is_file():
            raise FileNotFoundError(f"Could not find results.json under {mdir}")
        root_dir = res_p.parent
        payload = json.loads(res_p.read_text(encoding="utf-8"))
        if not meta_first:
            meta_first = dict(payload.get("meta") or {})
        for rung, rdata in (payload.get("rungs") or {}).items():
            if rung not in merged_rungs:
                merged_rungs[rung] = {
                    "manifest": rdata.get("manifest"),
                    "arms": {},
                }
            if "d3_first_use_anatomy_strict331" in rdata:
                merged_rungs[rung]["d3_first_use_anatomy_strict331"] = rdata["d3_first_use_anatomy_strict331"]
            for arm, rec in (rdata.get("arms") or {}).items():
                merged_rungs[rung]["arms"][arm] = rec
                all_recs[(arm, rung)] = rec
                if sample_rec is None:
                    sample_rec = rec
                cand_dump = root_dir / "dumps" / f"{rung}__{arm}.f32"
                if cand_dump.is_file():
                    all_dumps[(arm, rung)] = cand_dump
                elif rec.get("dump_path") and Path(rec["dump_path"]).is_file():
                    all_dumps[(arm, rung)] = Path(rec["dump_path"])

    if not merged_rungs or sample_rec is None:
        raise ValueError("No rung records found across merge_dirs")

    rung_order = sorted(
        merged_rungs.keys(),
        key=lambda r: int((merged_rungs[r].get("manifest") or {}).get("tokens", 0)),
    )
    doc_bytes = np.asarray(sample_rec["gate_doc_bytes"], dtype=np.int64)
    doc_ws = np.asarray(sample_rec["gate_doc_ws"], dtype=np.int64)
    overlaps = np.asarray((sample_rec.get("clean_gate_metrics") or {}).get("overlaps") or np.zeros(len(doc_bytes)), dtype=np.float64)
    strict_mask = np.ascontiguousarray(overlaps <= 0.05, dtype=np.bool_)
    if not np.any(strict_mask):
        strict_mask[:] = True

    merged: dict[str, Any] = {
        "meta": {
            **meta_first,
            "mode": mode,
            "merged_from": [str(Path(d)) for d in merge_dirs],
            "rungs": rung_order,
            "merged_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "rung_order": rung_order,
        "rungs": merged_rungs,
        "slope_report": slope_report(
            all_recs,
            all_dumps,
            gate_overlaps=overlaps,
            s2b_500m_strict_ws_ppl=RUN13B_S2B_500M_STRICT_WS_PPL,
        ),
        "kill_bars": None,
    }
    merged["kill_bars"] = evaluate_step7d_kill_bars(
        merged, all_dumps, doc_bytes=doc_bytes, doc_ws=doc_ws, strict_mask=strict_mask
    )
    _atomic_write_json(od / "results.json", merged)
    _atomic_write_text(od / "summary.md", render_step7d_summary_markdown(merged))
    print(f"[step7d] Merged {len(merge_dirs)} run(s) -> {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return merged


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Abacus v2 Step 7 Track 7D Structural Shootout Runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--inputs-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rungs", type=str, default="16m,64m")
    p.add_argument("--variants", type=str, default="d2,d3,d1")
    p.add_argument("--d1-time-budget-secs", type=float, default=None)
    p.add_argument("--fit-acbl-if-missing", action="store_true", default=False)
    p.add_argument("--report-only", action="store_true", default=False)
    p.add_argument("--merge", nargs="+", default=None)
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args(argv)

    if args.report_only:
        if not args.merge:
            raise ValueError("--report-only requires --merge <dir1> [<dir2> ...]")
        merge_step7d_runs(
            args.merge,
            args.out_dir,
            data_dir=args.data_dir,
            wiki_train=args.wiki_train,
            run13b_artifacts=args.run13b_artifacts,
            inputs_dir=args.inputs_dir,
            mode=args.mode,
        )
        return 0

    rungs = tuple(r.strip() for r in args.rungs.split(",") if r.strip())
    variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    run_step7d_struct(
        mode=args.mode,
        data_dir=args.data_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        inputs_dir=args.inputs_dir,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        rungs=rungs,
        variants=variants,
        d1_time_budget_secs=args.d1_time_budget_secs,
        fit_acbl_if_missing=args.fit_acbl_if_missing,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
