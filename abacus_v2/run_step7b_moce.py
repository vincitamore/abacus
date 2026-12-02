"""Step 7 Track 7B Runner: Hierarchical Sparse Mixture of Convex Experts (`MoCE-Tree`).

Implements the locked Step 7 Contract v2 (§2 R1–R7, §3 Track 7B, §4 Kill Bars, §5 MV Combiner Rule):
- Loads Run 13b's pinned `bpe_v16384.json` and `fit_overlap_manifest.json` via `slope_lab` (zero SA rebuild,
  zero valid/test touch).
- Per nested rung (`16m, 64m` in full; `16m, 64m` smoke subsets in smoke):
  1. Loads frozen Layer-1 `ACBL v2` weights (`acbl_v2_{rung}_weights.npz` from `--weights-dir` / `inputs/`),
     or fits smoke `ACBLv2Predictor` in `--mode smoke` / `--fit-acbl-if-missing`.
  2. Extracts frozen `H_fit_f16` once -> fits `MoCETreePredictor` (`K = 1 -> 8 -> 32 -> 128` full;
     `K = 1 -> 2 -> 4 -> 8` smoke) with 4-point `lambda_Delta` grid and `K*` selected strictly on
     `ctx.dev_all_clean` (R7).
  3. Saves complete frozen `.npz` artifact (`tree`, `router`, `K=1..128`) with SHA-256 provenance (R2),
     then RELOADS it from disk into a fresh `MoCETreePredictor` before ANY gate evaluation!
  4. Benchmarks apples-to-apples KB1 readout loss+grad speed (`s/Mtok`, full-softmax Block V vs 2-level
     factored MoCE `K=1`) on the exact same GPU, `TF32=False`, `det=True`, and identical CPU `H_f16`.
  5. Certifies `acbl_v2`, `s7b_moce_k1`, `s7b_moce_kstar`, `s2_b_sparse`, `wkn4`, `s7b_base3_mix` (+ alt MV),
     and `s7b_base3_plus_moce` (+ alt MV) via `slope_lab.certify_arm` (fail-closed `RT=PASS`, `0.0` ULP,
     `raw` / `clean387` / `strict331`, paired doc-block bootstraps).
  6. Computes cross-rung `slope_report` (`16m -> 64m` `alpha_D` + paired 2000-resample bootstrap SE) and
     evaluates all 4 decoupled Track 7B Kill Bars (**KB1 speed**, **KB2 factorization cost**,
     **KB3 capacity + MV**, **KB4 slope**).

CLI usage:
    python -m abacus_v2.run_step7b_moce --mode smoke --data-dir data/no_external --out-dir <out> --device cpu --no-resume
    python -m abacus_v2.run_step7b_moce --mode full --data-dir data --out-dir results/out --device cuda --rungs 16m,64m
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
from typing import Any

import numpy as np
import torch

if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
    from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.moce_tree import (
        MoCETreeConfig,
        MoCETreePredictor,
        benchmark_kb1_speed,
        extract_frozen_h_cache_f16,
        file_sha256,
        load_frozen_acbl_v2,
    )
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        load_slope_context,
        paired_view_bootstrap,
        rung_fit_docs,
        save_acbl_v2_weights,
        slope_report,
    )
    from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from abacus_v2.word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor
else:
    from .acbl_v2 import ACBLv2Config, ACBLv2Predictor
    from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from .dasan import configure_determinism
    from .moce_tree import (
        MoCETreeConfig,
        MoCETreePredictor,
        benchmark_kb1_speed,
        extract_frozen_h_cache_f16,
        file_sha256,
        load_frozen_acbl_v2,
    )
    from .oof_logitboost import _rss_gb
    from .slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        load_slope_context,
        paired_view_bootstrap,
        rung_fit_docs,
        save_acbl_v2_weights,
        slope_report,
    )
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from .word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor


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


def _resolve_run13b_artifacts(arg_val: str | None) -> Path:
    if arg_val:
        p = Path(arg_val)
        if p.exists():
            return p
    for cand in (
        Path("inputs"),
        Path("inputs"),
        Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m"),
    ):
        if (cand / "bpe_v16384.json").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate Run 13b pinned artifacts (bpe_v16384.json, fit_overlap_manifest.json); "
        "pass --run13b-artifacts <dir>"
    )


def _find_acbl_weights(rung: str, weights_dir: str | Path | None, out_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if weights_dir is not None:
        wd = Path(weights_dir)
        candidates.append(wd / f"acbl_v2_{rung}_weights.npz")
        if rung == "500m":
            candidates.append(wd / "s6b_a_weights.npz")
    for base in (Path("inputs"), Path("inputs"), out_dir / "artifacts"):
        candidates.append(base / f"acbl_v2_{rung}_weights.npz")
        if rung == "500m":
            candidates.append(base / "s6b_a_weights.npz")
    for c in candidates:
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


def _strict_npb(rec: dict[str, Any]) -> float:
    return float(rec["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"])


def _strict_ws(rec: dict[str, Any]) -> float:
    return float(rec["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"])


def _resolve_variant_dump(
    all_dumps: dict[tuple[str, str], Path],
    rung_arms: dict[str, dict[str, Any]],
    rung: str,
    arm_prefix: str,
    target_variant: str,
) -> Path | None:
    """Resolve the `.f32` dump for `arm_prefix` under exact `target_variant` (fail-closed, zero silent fallback)."""
    if not target_variant:
        return None
    rec_main = rung_arms.get(arm_prefix) or {}
    sel_v = str((rec_main.get("arm_meta") or {}).get("selected_variant", ""))
    if sel_v == target_variant:
        dp = all_dumps.get((arm_prefix, rung))
    else:
        dp = all_dumps.get((f"{arm_prefix}_{target_variant}", rung))
    if dp is None or not dp.is_file():
        return None
    return dp


def _per_doc_nats_strict(dump_path: Path, doc_b: np.ndarray, idx: np.ndarray) -> np.ndarray:
    f = np.fromfile(dump_path, dtype="<f4")
    out = np.zeros(len(doc_b), dtype=np.float64)
    pos = 0
    for i_d, nb in enumerate(doc_b.tolist()):
        if nb > 0:
            out[i_d] = float(f[pos : pos + nb].astype(np.float64).sum())
            pos += nb
    return out[idx]


def _evaluate_track7b_kill_bars(
    results: dict[str, Any],
    all_dumps: dict[tuple[str, str], Path],
    *,
    doc_bytes: np.ndarray,
    doc_ws: np.ndarray,
    strict_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute explicit Track 7B KB1–KB4 verdict from certified arms + slope_report (strict331, matched MV, z-gated!)."""
    rungs = results.get("rungs", {})
    headline_rung = "64m" if "64m" in rungs else (results.get("rung_order")[-1] if results.get("rung_order") else "")
    hr_data = rungs.get(headline_rung) or {}
    hr_arms = hr_data.get("arms") or {}
    doc_b = np.asarray(doc_bytes, dtype=np.int64)
    doc_w = np.asarray(doc_ws, dtype=np.int64)
    s_mask = np.asarray(strict_mask, dtype=np.bool_)
    s_idx = np.nonzero(s_mask)[0]

    # KB1: Speed (>= 5x faster readout loss+grad s/Mtok vs ACBL v2 full-softmax Block V)
    kb1_bench = hr_data.get("kb1_speed_benchmark") or {}
    kb1_speedup = float(kb1_bench.get("speedup", float("nan")))
    kb1 = {
        "rung": headline_rung,
        "speedup": kb1_speedup,
        "threshold": 5.0,
        "full_softmax_s_per_mtok": kb1_bench.get("full_softmax_s_per_mtok"),
        "factored_s_per_mtok": kb1_bench.get("factored_s_per_mtok"),
        "passed": bool(math.isfinite(kb1_speedup) and kb1_speedup >= 5.0),
    }

    # KB2: Factorization cost (K=1 standalone strict <= acbl_v2 + 0.010 nats/B)
    kb2: dict[str, Any] = {"rung": headline_rung, "threshold_max_overhead_npb": 0.010, "passed": False}
    if "acbl_v2" in hr_arms and "s7b_moce_k1" in hr_arms:
        l_acbl = _strict_npb(hr_arms["acbl_v2"])
        l_k1 = _strict_npb(hr_arms["s7b_moce_k1"])
        overhead = l_k1 - l_acbl
        kb2.update(
            {
                "acbl_v2_strict_npb": l_acbl,
                "k1_strict_npb": l_k1,
                "acbl_v2_strict_ws_ppl": _strict_ws(hr_arms["acbl_v2"]),
                "k1_strict_ws_ppl": _strict_ws(hr_arms["s7b_moce_k1"]),
                "overhead_npb": float(overhead),
                "passed": bool(overhead <= 0.010),
            }
        )

    # KB3: Capacity (K* standalone strict <= K1 - 0.025 at z >= 3 AND matched-variant MV >= 0.010 at z >= 3)
    kb3: dict[str, Any] = {
        "rung": headline_rung,
        "threshold_kstar_gain_npb": 0.025,
        "threshold_kstar_z": 3.0,
        "threshold_mv_npb": 0.010,
        "threshold_mv_z": 3.0,
        "kstar_status": "INCONCLUSIVE",
        "mv_status": "INCONCLUSIVE",
        "passed": False,
    }
    kstar_pass = False
    mv_pass = False
    if "s7b_moce_k1" in hr_arms and "s7b_moce_kstar" in hr_arms:
        l_k1 = _strict_npb(hr_arms["s7b_moce_k1"])
        l_ks = _strict_npb(hr_arms["s7b_moce_kstar"])
        gain_k = l_k1 - l_ks
        d_k1 = all_dumps.get(("s7b_moce_k1", headline_rung))
        d_ks = all_dumps.get(("s7b_moce_kstar", headline_rung))
        boot_k = None
        kstar_z = float("nan")
        if d_k1 is not None and d_ks is not None and d_k1.is_file() and d_ks.is_file():
            boot_k = paired_view_bootstrap(
                np.fromfile(d_k1, dtype="<f4"),
                np.fromfile(d_ks, dtype="<f4"),
                doc_b,
                doc_w,
                s_mask,
            )
            gain_k = float(boot_k["delta_nats_per_byte"])
            kstar_z = float(boot_k["z"])
            kstar_pass = bool(math.isfinite(gain_k) and gain_k >= 0.025 and kstar_z >= 3.0)
            kstar_status = "PASS" if kstar_pass else "FAIL"
        else:
            kstar_status = "INCONCLUSIVE"
        kb3.update(
            {
                "selected_K": int((hr_arms["s7b_moce_kstar"].get("arm_meta") or {}).get("selected_K", 0)),
                "k1_strict_npb": l_k1,
                "kstar_strict_npb": l_ks,
                "kstar_strict_ws_ppl": _strict_ws(hr_arms["s7b_moce_kstar"]),
                "kstar_gain_over_k1_npb": float(gain_k),
                "kstar_vs_k1_z": kstar_z,
                "kstar_vs_k1_paired_strict331": boot_k,
                "kstar_status": kstar_status,
                "kstar_standalone_passed": kstar_pass,
            }
        )
    if "s7b_base3_mix" in hr_arms and "s7b_base3_plus_moce" in hr_arms:
        # Cross-track rule: take v* = dev_val_clean-selected variant of `base3 + moce`
        # and compare against the EXACT SAME variant v* of `base3`; fail closed as INCONCLUSIVE if missing!
        v_star = str((hr_arms["s7b_base3_plus_moce"].get("arm_meta") or {}).get("selected_variant", ""))
        base3_sel_v = str((hr_arms["s7b_base3_mix"].get("arm_meta") or {}).get("selected_variant", ""))
        d_b3 = _resolve_variant_dump(all_dumps, hr_arms, headline_rung, "s7b_base3_mix", v_star)
        d_pm = _resolve_variant_dump(all_dumps, hr_arms, headline_rung, "s7b_base3_plus_moce", v_star)
        if d_b3 is not None and d_pm is not None:
            boot_mv = paired_view_bootstrap(
                np.fromfile(d_b3, dtype="<f4"),
                np.fromfile(d_pm, dtype="<f4"),
                doc_b,
                doc_w,
                s_mask,
            )
            mv_npb = float(boot_mv["delta_nats_per_byte"])
            mv_z = float(boot_mv["z"])
            mv_pass = bool(math.isfinite(mv_npb) and mv_npb >= 0.010 and mv_z >= 3.0)
            kb3.update(
                {
                    "mv_variant": v_star,
                    "base3_selected_variant": base3_sel_v,
                    "base3_matched_strict_ws_ppl": float(boot_mv["ws_ppl_a"]),
                    "base3_plus_moce_strict_ws_ppl": float(boot_mv["ws_ppl_b"]),
                    "mv_strict_npb": mv_npb,
                    "mv_strict_z": mv_z,
                    "mv_paired_strict331": boot_mv,
                    "mv_status": "PASS" if mv_pass else "FAIL",
                    "mv_passed": mv_pass,
                }
            )
        else:
            kb3.update(
                {
                    "mv_variant": v_star,
                    "base3_selected_variant": base3_sel_v,
                    "mv_status": "INCONCLUSIVE",
                    "mv_passed": False,
                }
            )
    kb3["passed"] = bool(kstar_pass and mv_pass)

    # Paired matched-variant MV growth (`MV(64m) - MV(16m)`) on strict331
    mv_growth: dict[str, Any] | None = None
    if "16m" in rungs and "64m" in rungs and len(s_idx) > 0:
        arms_16 = rungs["16m"].get("arms") or {}
        arms_64 = rungs["64m"].get("arms") or {}
        v16 = str(((arms_16.get("s7b_base3_plus_moce") or {}).get("arm_meta") or {}).get("selected_variant", ""))
        v64 = str(((arms_64.get("s7b_base3_plus_moce") or {}).get("arm_meta") or {}).get("selected_variant", ""))
        d_b16 = _resolve_variant_dump(all_dumps, arms_16, "16m", "s7b_base3_mix", v16)
        d_p16 = _resolve_variant_dump(all_dumps, arms_16, "16m", "s7b_base3_plus_moce", v16)
        d_b64 = _resolve_variant_dump(all_dumps, arms_64, "64m", "s7b_base3_mix", v64)
        d_p64 = _resolve_variant_dump(all_dumps, arms_64, "64m", "s7b_base3_plus_moce", v64)
        if all(p is not None for p in (d_b16, d_p16, d_b64, d_p64)):
            assert d_b16 is not None and d_p16 is not None and d_b64 is not None and d_p64 is not None
            db_s = doc_b[s_idx].astype(np.float64)
            d16 = _per_doc_nats_strict(d_b16, doc_b, s_idx) - _per_doc_nats_strict(d_p16, doc_b, s_idx)
            d64 = _per_doc_nats_strict(d_b64, doc_b, s_idx) - _per_doc_nats_strict(d_p64, doc_b, s_idx)
            tot_b = float(db_s.sum())
            mv16 = float(d16.sum() / tot_b)
            mv64 = float(d64.sum() / tot_b)
            growth = mv64 - mv16
            rng_b = np.random.default_rng(20261201)
            boot_i = rng_b.integers(0, len(s_idx), size=(2000, len(s_idx)))
            b_sum = db_s[boot_i].sum(axis=1)
            g_boot = (d64[boot_i].sum(axis=1) - d16[boot_i].sum(axis=1)) / b_sum
            se = float(np.std(g_boot, ddof=1))
            mv_growth = {
                "variant_16m": v16,
                "variant_64m": v64,
                "mv_16m_strict_npb": mv16,
                "mv_64m_strict_npb": mv64,
                "delta_mv_strict_npb": float(growth),
                "se": se,
                "z": float(growth / se) if se > 0.0 else (float("inf") if growth > 0.0 else float("-inf") if growth < 0.0 else 0.0),
            }

    # KB4: Slope (`alpha_D,strict(16m -> 64m) >= 0.03` AND paired `delta_alpha = alpha_moce - alpha_acbl > 0` at `z >= 2`)
    sr = results.get("slope_report") or {}
    sr_arms = sr.get("arms") or {}
    arms_16 = (rungs.get("16m") or {}).get("arms") or {}
    arms_64 = (rungs.get("64m") or {}).get("arms") or {}
    k_16 = int(((arms_16.get("s7b_moce_kstar") or {}).get("arm_meta") or {}).get("selected_K", 0))
    k_64 = int(((arms_64.get("s7b_moce_kstar") or {}).get("arm_meta") or {}).get("selected_K", 0))
    kb4: dict[str, Any] = {
        "pair": "16m->64m",
        "threshold_min_alpha": 0.03,
        "threshold_delta_alpha_z": 2.0,
        "target_alpha": 0.06,
        "selected_K_16m": k_16,
        "selected_K_64m": k_64,
        "status": "INCONCLUSIVE",
        "passed": False,
    }
    moce_pair = ((sr_arms.get("s7b_moce_kstar") or {}).get("strict331") or {}).get("pairs", {}).get("16m->64m")
    acbl_pair = ((sr_arms.get("acbl_v2") or {}).get("strict331") or {}).get("pairs", {}).get("16m->64m")
    if moce_pair is not None and acbl_pair is not None:
        a_moce = float(moce_pair["alpha_D"])
        a_acbl = float(acbl_pair["alpha_D"])
        delta_a = a_moce - a_acbl
        delta_a_se = float("nan")
        delta_a_z = float("nan")

        # Paired shared-boot_idx bootstrap for `alpha_moce - alpha_acbl` ( Fix 2!)
        dm16 = all_dumps.get(("s7b_moce_kstar", "16m"))
        dm64 = all_dumps.get(("s7b_moce_kstar", "64m"))
        da16 = all_dumps.get(("acbl_v2", "16m"))
        da64 = all_dumps.get(("acbl_v2", "64m"))
        d1_m = int(moce_pair.get("D1_tokens", 0))
        d2_m = int(moce_pair.get("D2_tokens", 0))
        d1_a = int(acbl_pair.get("D1_tokens", 0))
        d2_a = int(acbl_pair.get("D2_tokens", 0))
        if (
            len(s_idx) > 0
            and d1_m > 0 and d2_m > d1_m
            and d1_a > 0 and d2_a > d1_a
            and all(p is not None and p.is_file() for p in (dm16, dm64, da16, da64))
        ):
            assert dm16 is not None and dm64 is not None and da16 is not None and da64 is not None
            db_s = doc_b[s_idx].astype(np.float64)
            nm16 = _per_doc_nats_strict(dm16, doc_b, s_idx)
            nm64 = _per_doc_nats_strict(dm64, doc_b, s_idx)
            na16 = _per_doc_nats_strict(da16, doc_b, s_idx)
            na64 = _per_doc_nats_strict(da64, doc_b, s_idx)
            log_rm = math.log(float(d2_m) / float(d1_m))
            log_ra = math.log(float(d2_a) / float(d1_a))
            rng_k4 = np.random.default_rng(20261201)
            b_idx = rng_k4.integers(0, len(s_idx), size=(2000, len(s_idx)))
            b_sum = db_s[b_idx].sum(axis=1)
            am_b = np.log(np.maximum(nm16[b_idx].sum(axis=1) / b_sum, 1e-30) / np.maximum(nm64[b_idx].sum(axis=1) / b_sum, 1e-30)) / log_rm
            aa_b = np.log(np.maximum(na16[b_idx].sum(axis=1) / b_sum, 1e-30) / np.maximum(na64[b_idx].sum(axis=1) / b_sum, 1e-30)) / log_ra
            da_b = am_b - aa_b
            delta_a_se = float(np.std(da_b, ddof=1))
            if delta_a_se > 0.0:
                delta_a_z = float(delta_a / delta_a_se)
            elif delta_a != 0.0:
                delta_a_z = float("inf") if delta_a > 0.0 else float("-inf")
            else:
                delta_a_z = 0.0
            kb4_pass = bool(
                math.isfinite(a_moce) and math.isfinite(a_acbl) and a_moce >= 0.03 and delta_a > 0.0 and delta_a_z >= 2.0
            )
            kb4_status = "PASS" if kb4_pass else "FAIL"
        else:
            kb4_pass = False
            kb4_status = "INCONCLUSIVE"

        kb4.update(
            {
                "moce_kstar_alpha_D_strict": a_moce,
                "moce_kstar_alpha_D_se": float(moce_pair["alpha_D_se"]),
                "acbl_v2_alpha_D_strict": a_acbl,
                "acbl_v2_alpha_D_se": float(acbl_pair["alpha_D_se"]),
                "delta_alpha": float(delta_a),
                "delta_alpha_se": delta_a_se,
                "delta_alpha_z": delta_a_z,
                "status": kb4_status,
                "passed": kb4_pass,
            }
        )

    return {
        "kb1_speed": kb1,
        "kb2_factorization_cost": kb2,
        "kb3_capacity_and_mv": kb3,
        "kb4_slope": kb4,
        "mv_growth_16m_to_64m": mv_growth,
        "all_passed": bool(kb1["passed"] and kb2["passed"] and kb3["passed"] and kb4["passed"]),
    }


def render_step7b_summary_markdown(results: dict[str, Any]) -> str:
    def _fmt(v: Any, spec: str = ".5f") -> str:
        if v is None:
            return "n/a"
        try:
            fv = float(v)
            return format(fv, spec) if math.isfinite(fv) else "nan"
        except (TypeError, ValueError):
            return str(v)

    lines: list[str] = []
    lines.append("# Abacus v2 — Step 7 Track 7B (`MoCE-Tree`) Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')}) | "
        f"**Rungs**: `{meta.get('rungs')}`"
    )
    lines.append(
        f"- **Pinned BPE SHA-256**: `{meta.get('bpe_sha256', '')[:16]}...` | "
        f"**Overlap Manifest SHA-256**: `{meta.get('overlap_manifest_sha256', '')[:16]}...`"
    )
    lines.append("")
    lines.append("| Rung | Arm | Tier | RT | DevVal nats/B | Raw WS PPL | Clean387 WS PPL | Strict331 WS PPL | Fit s | Cert s |")
    lines.append("|---|---|---|:---:|---:|---:|---:|---:|---:|---:|")
    for rung in results.get("rung_order", []):
        arms = (results.get("rungs", {}).get(rung) or {}).get("arms", {})
        for arm, rec in arms.items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            cg = rec.get("clean_gate_metrics") or {}
            c_ws = float((cg.get("clean_fit_dedup") or {}).get("ws_ppl", float("nan")))
            s_ws = float((cg.get("strict_fit_dedup") or {}).get("ws_ppl", float("nan")))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            lines.append(
                f"| `{rung}` | `{arm}` | `{rec.get('tier')}` | {rt} | {float(rec.get('dev_nats_per_byte', float('nan'))):.5f} | "
                f"{float(rec.get('whitespace_token_ppl', float('nan'))):.2f} | {c_ws:.2f} | {s_ws:.2f} | "
                f"{float(rec.get('fit_secs', 0.0)):.1f} | {cert_s:.1f} |"
            )
    lines.append("")

    kb = results.get("kill_bars") or {}
    if kb:
        lines.append("## Track 7B Kill-Bar Scorecard (`strict331`, Matched-Variant MV + Apples-to-Apples GPU Speed)")
        kb1 = kb.get("kb1_speed") or {}
        kb2 = kb.get("kb2_factorization_cost") or {}
        kb3 = kb.get("kb3_capacity_and_mv") or {}
        kb4 = kb.get("kb4_slope") or {}
        lines.append(
            f"- **KB1 Speed (`>= 5.0×`)**: `{_fmt(kb1.get('speedup'), '.2f')}×` "
            f"(full={_fmt(kb1.get('full_softmax_s_per_mtok'), '.4f')} vs factored={_fmt(kb1.get('factored_s_per_mtok'), '.4f')} s/Mtok) -> "
            f"**{'PASS' if kb1.get('passed') else 'FAIL'}**"
        )
        lines.append(
            f"- **KB2 Factorization Cost (`K=1 <= acbl_v2 + 0.010`)**: overhead `{_fmt(kb2.get('overhead_npb'), '+.5f')}` nats/B "
            f"(acbl={_fmt(kb2.get('acbl_v2_strict_ws_ppl'), '.2f')} vs K1={_fmt(kb2.get('k1_strict_ws_ppl'), '.2f')} WS PPL) -> "
            f"**{'PASS' if kb2.get('passed') else 'FAIL'}**"
        )
        lines.append(
            f"- **KB3 Capacity (`K* <= K1 - 0.025, z >= 3` AND matched-variant `MV >= 0.010, z >= 3`)**: "
            f"selected `K*={kb3.get('selected_K')}`, K*-vs-K1 gain `{_fmt(kb3.get('kstar_gain_over_k1_npb'), '+.5f')}` nats/B "
            f"(`z={_fmt(kb3.get('kstar_vs_k1_z'), '.2f')}`, {kb3.get('kstar_status')}), "
            f"matched-variant `{kb3.get('mv_variant')}` MV `{_fmt(kb3.get('mv_strict_npb'), '+.5f')}` nats/B "
            f"(`z={_fmt(kb3.get('mv_strict_z'), '.2f')}`, {kb3.get('mv_status')}) -> "
            f"**{'PASS' if kb3.get('passed') else 'FAIL'}**"
        )
        lines.append(
            f"- **KB4 Slope (`alpha_D,strict >= 0.03` & paired `delta_alpha > 0, z >= 2`)**: "
            f"MoCE (`K*_16m={kb4.get('selected_K_16m')}`, `K*_64m={kb4.get('selected_K_64m')}`) "
            f"`alpha_D={_fmt(kb4.get('moce_kstar_alpha_D_strict'), '.4f')}` (±{_fmt(kb4.get('moce_kstar_alpha_D_se'), '.4f')}) vs "
            f"ACBL `alpha_D={_fmt(kb4.get('acbl_v2_alpha_D_strict'), '.4f')}` | "
            f"paired `delta_alpha={_fmt(kb4.get('delta_alpha'), '+.4f')}` ± {_fmt(kb4.get('delta_alpha_se'), '.4f')} "
            f"(`z={_fmt(kb4.get('delta_alpha_z'), '.2f')}`, {kb4.get('status')}) -> "
            f"**{'PASS' if kb4.get('passed') else 'FAIL'}**"
        )
        mvg = kb.get("mv_growth_16m_to_64m")
        if mvg:
            lines.append(
                f"- **Matched-Variant MV Growth (`16m -> 64m`)**: "
                f"`{_fmt(mvg.get('mv_16m_strict_npb'), '+.5f')}` ({mvg.get('variant_16m')}) -> "
                f"`{_fmt(mvg.get('mv_64m_strict_npb'), '+.5f')}` ({mvg.get('variant_64m')}), "
                f"delta `{_fmt(mvg.get('delta_mv_strict_npb'), '+.5f')}` ± {_fmt(mvg.get('se'), '.5f')} (`z={_fmt(mvg.get('z'), '.2f')}`)"
            )
        lines.append(f"- **OVERALL TRACK 7B**: **{'PASS' if kb.get('all_passed') else 'FAIL'}**")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_step7b_moce(
    *,
    mode: str = "smoke",
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    weights_dir: str | Path | None = None,
    out_dir: str | Path = "results/step7b_moce",
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    rungs: tuple[str, ...] = ("16m", "64m"),
    fit_acbl_if_missing: bool = False,
    certify_base_components: bool = False,
    run_kb1: bool = True,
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
        art_dir = _resolve_run13b_artifacts(str(run13b_artifacts) if run13b_artifacts else None)
        ctx = load_slope_context(data_dir, od, art_dir, wiki_train=wiki_train, verify_bpe_sha256=True)

    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7b_moce.py",
            "track": "7B_moce_tree",
            "mode": mode,
            "device": device,
            "gpu_name": gpu_name,
            "rungs": list(rungs),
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
    doc_b = np.asarray([len(r) for r in ctx.enc.gate_raw], dtype=np.int64)
    doc_w = np.asarray([len(r.split()) for r in ctx.enc.gate_raw], dtype=np.int64)

    for rung in rungs:
        print(
            f"\n========== Step 7 Track 7B (MoCE-Tree) Rung: {rung} (mode={mode}, device={device}, rss={_rss_gb():.2f} GiB) ==========",
            flush=True,
        )
        fit_docs = rung_fit_docs(ctx, rung)
        rm = build_rung_manifest(ctx, rung)
        _atomic_write_json(od / "artifacts" / f"rung_{rung}_manifest.json", rm)

        rung_arms: dict[str, dict[str, Any]] = {}
        rung_entry: dict[str, Any] = {
            "manifest": rm,
            "arms": rung_arms,
            "kb1_speed_benchmark": None,
            "mv_matched_variants": {},
        }
        results["rungs"][rung] = rung_entry

        # ---- 1. Load Frozen Layer-1 ACBL v2 Weights (or fit smoke / fallback if allowed) ----
        w_path = _find_acbl_weights(rung, weights_dir, od)
        acbl_fit_s = 0.0
        if w_path is None:
            if mode == "smoke" or fit_acbl_if_missing:
                acbl_cfg = ACBLv2Config.smoke(device=device) if mode == "smoke" else ACBLv2Config.full(device=device)
                tmp_acbl = ACBLv2Predictor(acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2")
                t0 = time.perf_counter()
                tmp_acbl.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
                acbl_fit_s = time.perf_counter() - t0
                w_path = od / "artifacts" / f"acbl_v2_{rung}_weights.npz"
                save_acbl_v2_weights(tmp_acbl, w_path)
                del tmp_acbl
                gc.collect()
            else:
                raise FileNotFoundError(
                    f"Missing frozen ACBL v2 weights for rung={rung!r} (expected acbl_v2_{rung}_weights.npz "
                    f"in --weights-dir / inputs/). Run run_step7_slope.py first or pass --fit-acbl-if-missing."
                )
        acbl_w_sha = file_sha256(w_path)
        acbl = load_frozen_acbl_v2(w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map, device=device)
        acbl.name = "acbl_v2"
        print(
            f"[step7b] Loaded frozen Layer-1 ACBL v2 from {w_path} (sha={acbl_w_sha[:12]}..., "
            f"d_out={acbl.cfg.d_out}, n_lags={acbl.cfg.n_lags}, n_bilin_lags={acbl.cfg.n_bilin_lags})",
            flush=True,
        )

        # ---- 2. Fit (or Resume) Frozen MoCE-Tree Artifact (R2 + R7) ----
        moce_cfg = MoCETreeConfig.smoke(device=device) if mode == "smoke" else MoCETreeConfig.full(device=device)
        moce_art_path = od / "artifacts" / f"moce_tree_{rung}.npz"
        kb1_ckpt_path = cd / rung / "kb1_speed_benchmark.json"
        moce_fit_secs = 0.0

        moce_loaded = False
        moce = MoCETreePredictor(acbl=acbl, cfg=moce_cfg, name="s7b_moce")
        if resume and moce_art_path.is_file():
            moce_loaded = moce.load_artifact(moce_art_path)
            if moce_loaded:
                moce_fit_secs = float(moce.fit_diagnostics.get("total_fit_secs", 0.0))
                print(
                    f"[step7b] Loaded frozen MoCE-Tree artifact {moce_art_path} "
                    f"(selected_K={moce.fit_diagnostics.get('selected_K')}, sha={file_sha256(moce_art_path)[:12]}...)",
                    flush=True,
                )

        h_fit_f16: np.ndarray | None = None
        y_fit: np.ndarray | None = None
        need_h = (not moce_loaded) or (run_kb1 and not (resume and kb1_ckpt_path.is_file()))
        if need_h:
            t_h = time.perf_counter()
            h_fit_f16, y_fit = extract_frozen_h_cache_f16(acbl, fit_docs)
            print(
                f"[step7b] Extracted frozen H_fit_f16 {h_fit_f16.shape} ({h_fit_f16.nbytes / (1024**3):.2f} GiB) "
                f"in {time.perf_counter() - t_h:.1f}s (rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

        if not moce_loaded:
            assert h_fit_f16 is not None and y_fit is not None
            t0 = time.perf_counter()
            moce.fit(
                fit_docs,
                ctx.dev_all_clean,
                precomputed_h_fit_f16=h_fit_f16,
                precomputed_y_fit=y_fit,
                verbose=True,
            )
            moce_fit_secs = time.perf_counter() - t0
            moce_file_sha = moce.save_artifact(moce_art_path)
            print(
                f"[step7b] Saved frozen MoCE-Tree artifact {moce_art_path} (file_sha={moce_file_sha[:12]}..., "
                f"selected_level={moce.selected_level}, selected_K={moce.fit_diagnostics.get('selected_K')})",
                flush=True,
            )
        else:
            moce_file_sha = file_sha256(moce_art_path)

        # ---- 3. KB1 Apples-to-Apples Speed Benchmark (Same GPU, Same H_fit_f16) ----
        if run_kb1:
            if resume and kb1_ckpt_path.is_file():
                kb1_res = json.loads(kb1_ckpt_path.read_text(encoding="utf-8"))
            else:
                assert h_fit_f16 is not None and y_fit is not None
                kb1_max_toks = 4_096 if mode == "smoke" else 1_048_576
                kb1_res = benchmark_kb1_speed(
                    acbl,
                    moce,
                    h_fit_f16,
                    y_fit,
                    max_tokens=kb1_max_toks,
                    n_warmup=1,
                    n_repeats=3,
                )
                _atomic_write_json(kb1_ckpt_path, kb1_res)
            rung_entry["kb1_speed_benchmark"] = kb1_res
            print(
                f"[step7b] KB1 Speed ({rung}): full={kb1_res['full_softmax_s_per_mtok']:.4f} vs "
                f"factored={kb1_res['factored_s_per_mtok']:.4f} s/Mtok -> {kb1_res['speedup']:.2f}x "
                f"(PASS={kb1_res['kb1_passed']})",
                flush=True,
            )

        # Free training H_fit_f16 immediately before eval/combiners!
        del h_fit_f16, y_fit
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # ---- Rule R2 Verification: ALWAYS Reload Frozen Artifact From Disk Before Eval! ----
        moce_eval = MoCETreePredictor(acbl=acbl, cfg=moce_cfg, name="s7b_moce")
        if not moce_eval.load_artifact(moce_art_path):
            raise RuntimeError(f"Failed reloading saved MoCE-Tree artifact from {moce_art_path}")
        del moce
        gc.collect()

        moce_k1 = moce_eval.as_level_view(0, name="s7b_moce_k1")
        moce_kstar = moce_eval.as_level_view(moce_eval.selected_level, name="s7b_moce_kstar")
        selected_k = 1 if moce_eval.selected_level == 0 else int(moce_eval.levels[moce_eval.selected_level - 1].n_experts)

        common_moce_meta = {
            "acbl_weights_path": str(w_path),
            "acbl_weights_sha256": acbl_w_sha,
            "moce_artifact_path": str(moce_art_path),
            "moce_artifact_file_sha256": moce_file_sha,
            "moce_artifact_sha256": moce_eval.artifact_sha256,
            "tree_sha256": moce_eval.tree.sha256 if moce_eval.tree is not None else "",
            "router_sha256": moce_eval.router.sha256 if moce_eval.router is not None else "",
            "selected_level": int(moce_eval.selected_level),
            "selected_K": int(selected_k),
            "fit_diagnostics": moce_eval.fit_diagnostics,
        }

        # ---- 4. Certify Reference `acbl_v2`, `s7b_moce_k1`, and `s7b_moce_kstar` ----
        rec_acbl, dump_acbl = _load_ckpt_if_valid(cd, od, rung, "acbl_v2", resume)
        if rec_acbl is None:
            rec_acbl = certify_arm(
                ctx, acbl, "acbl_v2", rung, od, cd,
                extra_meta={"weights_path": str(w_path), "weights_sha256": acbl_w_sha},
                fit_secs=acbl_fit_s,
            )
        rung_arms["acbl_v2"] = rec_acbl
        all_recs[("acbl_v2", rung)] = rec_acbl
        all_dumps[("acbl_v2", rung)] = dump_acbl

        rec_k1, dump_k1 = _load_ckpt_if_valid(cd, od, rung, "s7b_moce_k1", resume)
        if rec_k1 is None:
            rec_k1 = certify_arm(
                ctx, moce_k1, "s7b_moce_k1", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={**common_moce_meta, "active_level": 0, "active_K": 1},
                fit_secs=float(moce_eval.fit_diagnostics.get("k1_fit_secs", moce_fit_secs)),
            )
        rung_arms["s7b_moce_k1"] = rec_k1
        all_recs[("s7b_moce_k1", rung)] = rec_k1
        all_dumps[("s7b_moce_k1", rung)] = dump_k1

        rec_kstar, dump_kstar = _load_ckpt_if_valid(cd, od, rung, "s7b_moce_kstar", resume)
        if rec_kstar is None:
            rec_kstar = certify_arm(
                ctx, moce_kstar, "s7b_moce_kstar", rung, od, cd,
                baseline_dump=dump_k1,
                extra_meta={
                    **common_moce_meta,
                    "active_level": int(moce_eval.selected_level),
                    "active_K": int(selected_k),
                },
                fit_secs=moce_fit_secs,
            )
        rung_arms["s7b_moce_kstar"] = rec_kstar
        all_recs[("s7b_moce_kstar", rung)] = rec_kstar
        all_dumps[("s7b_moce_kstar", rung)] = dump_kstar

        # ---- 5. Fit Tier-0 `s2_b_sparse` (on unfiltered `dev_m5_fit`, matching Run 13b / B2!) + `wkn4` ----
        s2_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
        m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
        m1 = ArticleCachePredictor(m1_cfg, name="m1_cache_kn6")
        s2b = CompositionalSparsePredictor(s2_cfg, m1=m1, name="s2_b_sparse")
        s2_dev_fit = getattr(ctx, "dev_m5_fit", ctx.dev_fit_clean)
        t0 = time.perf_counter()
        s2b.fit(fit_docs, s2_dev_fit, ctx.bpe.vocab_size)
        s2b_fit_s = time.perf_counter() - t0
        dump_s2b: Path | None = None
        if certify_base_components:
            rec_s2b, dump_s2b = _load_ckpt_if_valid(cd, od, rung, "s2_b_sparse", resume)
            if rec_s2b is None:
                rec_s2b = certify_arm(ctx, s2b, "s2_b_sparse", rung, od, cd, fit_secs=s2b_fit_s)
            rung_arms["s2_b_sparse"] = rec_s2b
            all_recs[("s2_b_sparse", rung)] = rec_s2b
            all_dumps[("s2_b_sparse", rung)] = dump_s2b

        wkn_cfg = WordBoundaryKNConfig.smoke(max_order=4) if mode == "smoke" else WordBoundaryKNConfig.full(max_order=4)
        wkn4 = WordBoundaryKNPredictor(cfg=wkn_cfg, piece_map=ctx.piece_map, name="wkn4")
        t0 = time.perf_counter()
        wkn4.fit(fit_docs, [], ctx.bpe.vocab_size)
        wkn_fit_s = time.perf_counter() - t0
        if certify_base_components:
            rec_wkn, dump_wkn = _load_ckpt_if_valid(cd, od, rung, "wkn4", resume)
            if rec_wkn is None:
                rec_wkn = certify_arm(ctx, wkn4, "wkn4", rung, od, cd, baseline_dump=dump_s2b, fit_secs=wkn_fit_s)
            rung_arms["wkn4"] = rec_wkn
            all_recs[("wkn4", rung)] = rec_wkn
            all_dumps[("wkn4", rung)] = dump_wkn

        max_dt = 8_192 if mode == "smoke" else 160_000

        # ---- 6. MV Combiner Baseline `base3 = {s2_b, acbl_v2, wkn4}` (§5 MV Variant Rule, R7!) ----
        rec_b3, dump_b3 = _load_ckpt_if_valid(cd, od, rung, "s7b_base3_mix", resume)
        b3_var_dumps: dict[str, Path] = {}
        rec_b3_alt: dict[str, Any] | None = None
        if rec_b3 is not None:
            chosen_v3 = str((rec_b3.get("arm_meta") or {}).get("selected_variant", "gated_two_stage"))
            alt_v3 = "binned_linear" if chosen_v3 == "gated_two_stage" else "gated_two_stage"
            rec_b3_alt, dump_b3_alt = _load_ckpt_if_valid(cd, od, rung, f"s7b_base3_mix_{alt_v3}", resume)
            if rec_b3_alt is None:
                rec_b3 = None  # force recompute if alternate MV checkpoint is missing ( Minor 1)
            else:
                rung_arms[f"s7b_base3_mix_{alt_v3}"] = rec_b3_alt
                all_recs[(f"s7b_base3_mix_{alt_v3}", rung)] = rec_b3_alt
                all_dumps[(f"s7b_base3_mix_{alt_v3}", rung)] = dump_b3_alt
                b3_var_dumps[chosen_v3] = dump_b3
                b3_var_dumps[alt_v3] = dump_b3_alt

        if rec_b3 is None:
            t0 = time.perf_counter()
            chosen_v3, chosen_m3, mv3 = fit_and_select_mv_combiner(
                [s2b, acbl, wkn4],
                [],
                ctx.dev_fit_clean,
                ctx.dev_val_clean,
                ctx.bpe.vocab_size,
                name_prefix=f"s7b_base3_{rung}",
                max_dev_tokens=max_dt,
                fit_device=device,
            )
            m3_fit_s = time.perf_counter() - t0
            chosen_m3.name = "s7b_base3_mix"
            alt_v3 = "binned_linear" if chosen_v3 == "gated_two_stage" else "gated_two_stage"
            alt_m3 = mv3["variants"][alt_v3]
            alt_m3.name = f"s7b_base3_mix_{alt_v3}"
            rec_b3 = certify_arm(
                ctx, chosen_m3, "s7b_base3_mix", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={
                    "selected_variant": chosen_v3,
                    "gated_two_stage_val_nll": mv3["gated_two_stage_val_nll"],
                    "binned_linear_val_nll": mv3["binned_linear_val_nll"],
                    "gated_diagnostics": mv3["gated_diagnostics"],
                    "linear_diagnostics": mv3["linear_diagnostics"],
                },
                fit_secs=m3_fit_s,
            )
            rec_b3_alt = certify_arm(
                ctx, alt_m3, f"s7b_base3_mix_{alt_v3}", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={"variant": alt_v3, "is_alternate_mv_variant": True},
                fit_secs=m3_fit_s,
            )
            rung_arms[f"s7b_base3_mix_{alt_v3}"] = rec_b3_alt
            all_recs[(f"s7b_base3_mix_{alt_v3}", rung)] = rec_b3_alt
            all_dumps[(f"s7b_base3_mix_{alt_v3}", rung)] = od / "dumps" / f"{rung}__s7b_base3_mix_{alt_v3}.f32"
            b3_var_dumps[chosen_v3] = dump_b3
            b3_var_dumps[alt_v3] = all_dumps[(f"s7b_base3_mix_{alt_v3}", rung)]
        rung_arms["s7b_base3_mix"] = rec_b3
        all_recs[("s7b_base3_mix", rung)] = rec_b3
        all_dumps[("s7b_base3_mix", rung)] = dump_b3

        # ---- 7. MV Combiner Candidate `base3 ∪ {s7b_moce_kstar}` (§5 MV Variant Rule, R7!) ----
        rec_pm, dump_pm = _load_ckpt_if_valid(cd, od, rung, "s7b_base3_plus_moce", resume)
        pm_var_dumps: dict[str, Path] = {}
        if rec_pm is not None:
            chosen_vp = str((rec_pm.get("arm_meta") or {}).get("selected_variant", "gated_two_stage"))
            alt_vp = "binned_linear" if chosen_vp == "gated_two_stage" else "gated_two_stage"
            rec_pm_alt, dump_pm_alt = _load_ckpt_if_valid(cd, od, rung, f"s7b_base3_plus_moce_{alt_vp}", resume)
            if rec_pm_alt is None:
                rec_pm = None
            else:
                rung_arms[f"s7b_base3_plus_moce_{alt_vp}"] = rec_pm_alt
                all_recs[(f"s7b_base3_plus_moce_{alt_vp}", rung)] = rec_pm_alt
                all_dumps[(f"s7b_base3_plus_moce_{alt_vp}", rung)] = dump_pm_alt
                pm_var_dumps[chosen_vp] = dump_pm
                pm_var_dumps[alt_vp] = dump_pm_alt

        if rec_pm is None:
            t0 = time.perf_counter()
            chosen_vp, chosen_mp, mvp = fit_and_select_mv_combiner(
                [s2b, acbl, wkn4, moce_kstar],
                [],
                ctx.dev_fit_clean,
                ctx.dev_val_clean,
                ctx.bpe.vocab_size,
                name_prefix=f"s7b_plus_moce_{rung}",
                max_dev_tokens=max_dt,
                fit_device=device,
            )
            mp_fit_s = time.perf_counter() - t0
            chosen_mp.name = "s7b_base3_plus_moce"
            alt_vp = "binned_linear" if chosen_vp == "gated_two_stage" else "gated_two_stage"
            alt_mp = mvp["variants"][alt_vp]
            alt_mp.name = f"s7b_base3_plus_moce_{alt_vp}"
            rec_pm = certify_arm(
                ctx, chosen_mp, "s7b_base3_plus_moce", rung, od, cd,
                baseline_dump=dump_b3,
                extra_meta={
                    "selected_variant": chosen_vp,
                    "selected_K": int(selected_k),
                    "gated_two_stage_val_nll": mvp["gated_two_stage_val_nll"],
                    "binned_linear_val_nll": mvp["binned_linear_val_nll"],
                    "gated_diagnostics": mvp["gated_diagnostics"],
                    "linear_diagnostics": mvp["linear_diagnostics"],
                },
                fit_secs=mp_fit_s,
            )
            rec_pm_alt = certify_arm(
                ctx, alt_mp, f"s7b_base3_plus_moce_{alt_vp}", rung, od, cd,
                baseline_dump=b3_var_dumps.get(alt_vp, dump_b3),
                extra_meta={"variant": alt_vp, "selected_K": int(selected_k), "is_alternate_mv_variant": True},
                fit_secs=mp_fit_s,
            )
            rung_arms[f"s7b_base3_plus_moce_{alt_vp}"] = rec_pm_alt
            all_recs[(f"s7b_base3_plus_moce_{alt_vp}", rung)] = rec_pm_alt
            all_dumps[(f"s7b_base3_plus_moce_{alt_vp}", rung)] = od / "dumps" / f"{rung}__s7b_base3_plus_moce_{alt_vp}.f32"
            pm_var_dumps[chosen_vp] = dump_pm
            pm_var_dumps[alt_vp] = all_dumps[(f"s7b_base3_plus_moce_{alt_vp}", rung)]
        rung_arms["s7b_base3_plus_moce"] = rec_pm
        all_recs[("s7b_base3_plus_moce", rung)] = rec_pm
        all_dumps[("s7b_base3_plus_moce", rung)] = dump_pm

        # Matched-variant MV paired strict331 bootstraps (§5 full transparency!)
        for vname in ("gated_two_stage", "binned_linear"):
            db = b3_var_dumps.get(vname)
            dp = pm_var_dumps.get(vname)
            if db is not None and dp is not None and db.is_file() and dp.is_file():
                rung_entry["mv_matched_variants"][vname] = paired_view_bootstrap(
                    np.fromfile(db, dtype="<f4"),
                    np.fromfile(dp, dtype="<f4"),
                    doc_b,
                    doc_w,
                    ctx.strict_mask,
                )

        # Free rung models cleanly before next rung
        del acbl, moce_eval, moce_k1, moce_kstar, s2b, m1, wkn4
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        _atomic_write_json(od / "results.json", results)

    # Final cross-rung slope_report & Track 7B KB1–KB4 scorecard
    results["slope_report"] = slope_report(
        all_recs,
        all_dumps,
        gate_raw=ctx.enc.gate_raw,
        gate_overlaps=ctx.gate_overlaps,
        s2b_500m_strict_ws_ppl=RUN13B_S2B_500M_STRICT_WS_PPL,
    )
    results["kill_bars"] = _evaluate_track7b_kill_bars(
        results, all_dumps, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=ctx.strict_mask
    )
    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_step7b_summary_markdown(results))
    print(f"[step7b] Complete — wrote {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return results


def merge_step7b_runs(
    merge_dirs: list[str | Path],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Offline merge of split single-rung Track 7B result dirs (`16m` + `64m`) into unified slope + KB1–KB4 report."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if not merge_dirs:
        raise ValueError("merge_step7b_runs requires >= 1 input directory")

    merged_rungs: dict[str, dict[str, Any]] = {}
    all_recs: dict[tuple[str, str], dict[str, Any]] = {}
    all_dumps: dict[tuple[str, str], Path] = {}
    base_meta: dict[str, Any] = {}
    rung_order_seen: list[str] = []

    for d_raw in merge_dirs:
        src = Path(d_raw)
        rj = src / "results.json"
        if not rj.is_file():
            raise FileNotFoundError(f"Missing results.json in merge dir: {src}")
        data = json.loads(rj.read_text(encoding="utf-8"))
        if not base_meta:
            base_meta = dict(data.get("meta") or {})
        for rk in data.get("rung_order", list((data.get("rungs") or {}).keys())):
            if rk not in rung_order_seen:
                rung_order_seen.append(rk)
            rentry = (data.get("rungs") or {}).get(rk) or {}
            dst = merged_rungs.setdefault(
                rk,
                {
                    "manifest": rentry.get("manifest"),
                    "arms": {},
                    "kb1_speed_benchmark": rentry.get("kb1_speed_benchmark"),
                    "mv_matched_variants": dict(rentry.get("mv_matched_variants") or {}),
                },
            )
            if rentry.get("kb1_speed_benchmark") is not None:
                dst["kb1_speed_benchmark"] = rentry["kb1_speed_benchmark"]
            dst["mv_matched_variants"].update(rentry.get("mv_matched_variants") or {})
            for arm_name, rec in (rentry.get("arms") or {}).items():
                dst["arms"][arm_name] = rec
                all_recs[(arm_name, rk)] = rec
                dp = src / "dumps" / f"{rk}__{arm_name}.f32"
                if dp.is_file():
                    all_dumps[(arm_name, rk)] = dp

    # Sort rung order by fit_tokens ascending
    def _rk_tokens(rk: str) -> int:
        man = (merged_rungs.get(rk) or {}).get("manifest") or {}
        return int(man.get("tokens", 0))

    rung_order = sorted(rung_order_seen, key=_rk_tokens)
    sample_rec = next(iter(all_recs.values()))
    doc_b = np.asarray(sample_rec["gate_doc_bytes"], dtype=np.int64)
    doc_w = np.asarray(sample_rec["gate_doc_ws"], dtype=np.int64)
    overlaps = np.asarray((sample_rec.get("clean_gate_metrics") or {}).get("overlaps", np.zeros(len(doc_b))), dtype=np.float64)
    strict_mask = overlaps <= 0.05
    if not np.any(strict_mask):
        strict_mask[:] = True

    base_meta["rungs"] = list(rung_order)
    base_meta["merged_from"] = [str(Path(d)) for d in merge_dirs]
    base_meta["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

    merged: dict[str, Any] = {
        "meta": base_meta,
        "rung_order": rung_order,
        "rungs": {rk: merged_rungs[rk] for rk in rung_order},
        "slope_report": slope_report(
            all_recs,
            all_dumps,
            s2b_500m_strict_ws_ppl=RUN13B_S2B_500M_STRICT_WS_PPL,
        ),
        "kill_bars": None,
    }
    merged["kill_bars"] = _evaluate_track7b_kill_bars(
        merged, all_dumps, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=strict_mask
    )
    _atomic_write_json(od / "results.json", merged)
    _atomic_write_text(od / "summary.md", render_step7b_summary_markdown(merged))
    print(f"[step7b] Merged {len(merge_dirs)} runs -> {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return merged


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Abacus v2 Step 7 Track 7B (MoCE-Tree) Runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--weights-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rungs", type=str, default="16m,64m")
    p.add_argument("--fit-acbl-if-missing", action="store_true", default=False)
    p.add_argument("--certify-base-components", action="store_true", default=False)
    p.add_argument("--skip-kb1", dest="run_kb1", action="store_false", default=True)
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--report-only", action="store_true", default=False)
    p.add_argument("--merge", nargs="+", default=None, help="Harvested single-rung Track 7B dirs to merge.")
    args = p.parse_args(argv)

    if args.report_only:
        if not args.merge:
            raise ValueError("--report-only requires --merge <dir1> [<dir2> ...]")
        merge_step7b_runs(args.merge, args.out_dir)
        return 0

    rungs = tuple(r.strip() for r in args.rungs.split(",") if r.strip())
    run_step7b_moce(
        mode=args.mode,
        data_dir=args.data_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        weights_dir=args.weights_dir,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        rungs=rungs,
        fit_acbl_if_missing=args.fit_acbl_if_missing,
        certify_base_components=args.certify_base_components,
        run_kb1=args.run_kb1,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
