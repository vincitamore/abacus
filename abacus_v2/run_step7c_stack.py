"""Step 7 Track 7C Runner: Stagewise Deep Convex Stack (`run_step7c_stack.py`, contract v2 §3 7C ).

Runs Track 7C across nested `16m, 64m` rungs strictly inside `wt103_v2_500m.fit` using pinned
Run 13b BPE + overlap manifest and frozen Layer-1 `acbl_v2_{rung}_weights.npz` (from `run_step7_slope.py`):
- Per rung (`16m`, `64m`):
  1. Load frozen Layer-1 `acbl_v2_{rung}_weights.npz` (or fit smoke Layer-1 ACBL v2 in `--mode smoke`)
     and certify `acbl_v2` reference if not already cached.
  2. Fit & certify `s7c_stack` (`DeepConvexStackPredictor`, `d2=608`, 3 alternating convex L-BFGS-B sweeps),
     saving `deep_stack_{rung}_weights.npz` + SHA-256 + `train_dev_gap` (KC4).
  3. Fit `s2_b_sparse` and `wkn4` at the rung; evaluate `mix_base3` vs `mix_base3_plus_7c` under BOTH
     §5 MV variants (`GatedExpertMix` & `BinnedLinearMix`, selecting strictly on `dev_val_clean` per R7),
     certifying BOTH on strict331 with paired 331-doc bootstrap `z`!
- Evaluates Track 7C kill bars at `64m` (`KC1`, `KC2`, `KC3`, `KC4`) and §5 MV growth (`MV(64m) - MV(16m)`).

CLI usage:
    python -m abacus_v2.run_step7c_stack --mode smoke --data-dir data/no_external --out-dir <out> --device cpu --no-resume
    python -m abacus_v2.run_step7c_stack --mode full --data-dir <dir> --out-dir <out> --device cuda --rungs 16m,64m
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
    from abacus_v2.deep_convex_stack import DeepConvexStackConfig, DeepConvexStackPredictor
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.slope_lab import (
        SLOPE_BOOT_RESAMPLES,
        SLOPE_BOOT_SEED,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        load_acbl_v2_weights,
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
    from .deep_convex_stack import DeepConvexStackConfig, DeepConvexStackPredictor
    from .oof_logitboost import _rss_gb
    from .slope_lab import (
        SLOPE_BOOT_RESAMPLES,
        SLOPE_BOOT_SEED,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        load_acbl_v2_weights,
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


def _locate_dir_with(arg_val: str | None, filename: str, defaults: tuple[Path, ...]) -> Path | None:
    if arg_val:
        p = Path(arg_val)
        if (p / filename).is_file():
            return p
    for cand in defaults:
        if (cand / filename).is_file():
            return cand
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


def _paired_mv_growth_bootstrap(
    f32_base_16: np.ndarray,
    f32_plus_16: np.ndarray,
    f32_base_64: np.ndarray,
    f32_plus_64: np.ndarray,
    doc_bytes: np.ndarray,
    strict_mask: np.ndarray,
) -> dict[str, Any]:
    """Paired doc-block bootstrap for `MV_growth = MV(64m) - MV(16m)` on the same `331` strict docs."""
    idx = np.nonzero(np.asarray(strict_mask, dtype=np.bool_))[0]
    m = len(idx)
    if m == 0:
        return {"mv_16m": float("nan"), "mv_64m": float("nan"), "mv_growth": float("nan"), "se": float("nan"), "grows": False}

    def _doc_nats(f32: np.ndarray) -> np.ndarray:
        out = np.zeros(len(doc_bytes), dtype=np.float64)
        pos = 0
        for i, nb in enumerate(doc_bytes.tolist()):
            if nb > 0:
                out[i] = float(f32[pos : pos + nb].astype(np.float64).sum())
                pos += nb
        return out[idx]

    db = doc_bytes[idx].astype(np.float64)
    tot_b = float(db.sum())
    d16 = _doc_nats(f32_base_16) - _doc_nats(f32_plus_16)
    d64 = _doc_nats(f32_base_64) - _doc_nats(f32_plus_64)
    mv16 = float(d16.sum() / tot_b)
    mv64 = float(d64.sum() / tot_b)
    growth = mv64 - mv16

    rng = np.random.default_rng(SLOPE_BOOT_SEED)
    boot = rng.integers(0, m, size=(SLOPE_BOOT_RESAMPLES, m))
    bsum = db[boot].sum(axis=1)
    g_b = (d64[boot].sum(axis=1) - d16[boot].sum(axis=1)) / bsum
    se = float(np.std(g_b, ddof=1))
    return {
        "n_docs": int(m),
        "mv_16m_nats_per_byte": mv16,
        "mv_64m_nats_per_byte": mv64,
        "mv_growth_nats_per_byte": growth,
        "se": se,
        "z": float(growth / se) if se > 0.0 else float("nan"),
        "grows_gt_2se": bool(se > 0.0 and growth > 2.0 * se),
    }


def _resolve_variant_dump(
    arms: dict[str, Any],
    all_dumps: dict[tuple[str, str], Path],
    rung: str,
    prefix: str,
    variant: str,
) -> Path | None:
    """Resolve the dump path for `prefix` under exact MV combiner `variant` (`gated_two_stage` | `binned_linear`)."""
    rec_main = arms.get(prefix)
    if rec_main is not None:
        sel = str((rec_main.get("arm_meta") or {}).get("selected_variant", ""))
        if sel == variant:
            p = all_dumps.get((prefix, rung))
            if p is not None and p.is_file():
                return p
    p_alt = all_dumps.get((f"{prefix}_{variant}", rung))
    if p_alt is not None and p_alt.is_file():
        return p_alt
    return None


def evaluate_track7c_kill_bars(
    results: dict[str, Any],
    all_dumps: dict[tuple[str, str], Path],
    doc_bytes: np.ndarray,
    strict_mask: np.ndarray,
    *,
    doc_ws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate Track 7C Kill Bars KC1, KC2, KC3, KC4 at 64m + matched-variant §5 MV growth."""
    r16 = (results.get("rungs") or {}).get("16m") or {}
    arms16 = r16.get("arms") or {}
    r64 = (results.get("rungs") or {}).get("64m") or {}
    arms64 = r64.get("arms") or {}
    sr = results.get("slope_report") or {}
    sr_arms = sr.get("arms") or {}

    if doc_ws is None:
        sample_rec = next(iter(arms64.values()), None) or next(iter(arms16.values()), None)
        if sample_rec and "gate_doc_ws" in sample_rec:
            doc_ws_arr = np.asarray(sample_rec["gate_doc_ws"], dtype=np.int64)
        else:
            doc_ws_arr = np.maximum(doc_bytes // 5, 1)
    else:
        doc_ws_arr = np.asarray(doc_ws, dtype=np.int64)

    acbl64 = arms64.get("acbl_v2")
    s7c64 = arms64.get("s7c_stack")
    mix_base64 = arms64.get("mix_base3")
    mix_plus64 = arms64.get("mix_base3_plus_7c")

    kc1: dict[str, Any] = {"passed": None}
    if acbl64 and s7c64:
        pv = (s7c64.get("paired_views_vs_baseline") or {}).get("strict331") or {}
        delta_kc1 = float(pv.get("delta_nats_per_byte", float("nan")))
        z_kc1 = float(pv.get("z", float("nan")))
        kc1 = {
            "acbl_strict_npb": float(acbl64["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"]),
            "s7c_strict_npb": float(s7c64["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"]),
            "delta_nats_per_byte": delta_kc1,
            "z": z_kc1,
            "threshold_delta": 0.030,
            "passed": bool(math.isfinite(delta_kc1) and delta_kc1 >= 0.030 and z_kc1 >= 3.0),
        }

    # KC2 ( cross-track rule): ALWAYS pair matched variants using v* = selected_variant(mix_base3_plus_7c)!
    kc2: dict[str, Any] = {"passed": None}
    if mix_base64 and mix_plus64:
        v_star_64 = str((mix_plus64.get("arm_meta") or {}).get("selected_variant", ""))
        matched_variants: dict[str, dict[str, Any]] = {}
        for var in ("gated_two_stage", "binned_linear"):
            pb = _resolve_variant_dump(arms64, all_dumps, "64m", "mix_base3", var)
            pp = _resolve_variant_dump(arms64, all_dumps, "64m", "mix_base3_plus_7c", var)
            if pb is not None and pp is not None:
                matched_variants[var] = paired_view_bootstrap(
                    np.fromfile(pb, dtype="<f4"),
                    np.fromfile(pp, dtype="<f4"),
                    doc_bytes,
                    doc_ws_arr,
                    strict_mask,
                )
        chosen_mv = matched_variants.get(v_star_64)
        if chosen_mv is not None:
            mv64 = float(chosen_mv.get("delta_nats_per_byte", float("nan")))
            z_kc2 = float(chosen_mv.get("z", float("nan")))
            base_ws_64 = float(chosen_mv.get("ws_ppl_a", float("nan")))
            plus_ws_64 = float(chosen_mv.get("ws_ppl_b", float("nan")))
            kc2 = {
                "status": "EVALUATED",
                "selected_variant": v_star_64,
                "matched_variant_pairing": True,
                "mix_base3_strict_ws_ppl": base_ws_64,
                "mix_plus7c_strict_ws_ppl": plus_ws_64,
                "mv_strict_nats_per_byte": mv64,
                "z": z_kc2,
                "threshold_mv": 0.010,
                "matched_variants": matched_variants,
                "passed": bool(math.isfinite(mv64) and mv64 >= 0.010 and z_kc2 >= 3.0),
            }
        else:
            # Fail closed: never silently pair unmatched MV variants!
            kc2 = {
                "status": "INCONCLUSIVE_MISSING_MATCHED_DUMP",
                "selected_variant": v_star_64,
                "matched_variant_pairing": False,
                "matched_variants": matched_variants,
                "passed": None,
            }

    kc3: dict[str, Any] = {"status": "INCONCLUSIVE_MISSING_RUNGS", "passed": None}
    p_acbl = ((sr_arms.get("acbl_v2") or {}).get("strict331") or {}).get("pairs", {}).get("16m->64m")
    p_s7c = ((sr_arms.get("s7c_stack") or {}).get("strict331") or {}).get("pairs", {}).get("16m->64m")
    if p_acbl and p_s7c:
        a_acbl = float(p_acbl["alpha_D"])
        a_s7c = float(p_s7c["alpha_D"])
        delta_alpha = a_s7c - a_acbl
        delta_alpha_se = float("nan")
        delta_alpha_z = float("nan")
        # Paired shared-boot_idx bootstrap for `alpha_s7c - alpha_acbl` ( fail-closed!)
        req_k = [("acbl_v2", "16m"), ("acbl_v2", "64m"), ("s7c_stack", "16m"), ("s7c_stack", "64m")]
        d1_a = float(p_acbl.get("D1_tokens", 0))
        d2_a = float(p_acbl.get("D2_tokens", 0))
        d1_s = float(p_s7c.get("D1_tokens", 0))
        d2_s = float(p_s7c.get("D2_tokens", 0))
        idx_s = np.nonzero(np.asarray(strict_mask, dtype=np.bool_))[0]
        if (
            all(k in all_dumps and all_dumps[k].is_file() for k in req_k)
            and d1_a > 0.0 and d2_a > d1_a
            and d1_s > 0.0 and d2_s > d1_s
            and len(idx_s) > 0
        ):
            def _dn(p_f: Path) -> np.ndarray:
                f32 = np.fromfile(p_f, dtype="<f4")
                out = np.zeros(len(doc_bytes), dtype=np.float64)
                pos = 0
                for i, nb in enumerate(doc_bytes.tolist()):
                    if nb > 0:
                        out[i] = float(f32[pos : pos + nb].astype(np.float64).sum())
                        pos += nb
                return out[idx_s]

            na16 = _dn(all_dumps[("acbl_v2", "16m")])
            na64 = _dn(all_dumps[("acbl_v2", "64m")])
            ns16 = _dn(all_dumps[("s7c_stack", "16m")])
            ns64 = _dn(all_dumps[("s7c_stack", "64m")])
            db_s = doc_bytes[idx_s].astype(np.float64)
            rng_a = np.random.default_rng(SLOPE_BOOT_SEED)
            b_idx = rng_a.integers(0, len(idx_s), size=(SLOPE_BOOT_RESAMPLES, len(idx_s)))
            bsum = db_s[b_idx].sum(axis=1)
            lr_a = math.log(d2_a / d1_a)
            lr_s = math.log(d2_s / d1_s)
            aa_b = np.log(np.maximum(na16[b_idx].sum(axis=1) / bsum, 1e-30) / np.maximum(na64[b_idx].sum(axis=1) / bsum, 1e-30)) / lr_a
            as_b = np.log(np.maximum(ns16[b_idx].sum(axis=1) / bsum, 1e-30) / np.maximum(ns64[b_idx].sum(axis=1) / bsum, 1e-30)) / lr_s
            diff_a = as_b - aa_b
            delta_alpha_se = float(np.std(diff_a, ddof=1))
            if delta_alpha_se > 0.0:
                delta_alpha_z = float(delta_alpha / delta_alpha_se)

        if not math.isfinite(delta_alpha_se):
            # Fail closed: NEVER pass KC3 without paired bootstrap evidence from all 4 dumps!
            kc3 = {
                "status": "INCONCLUSIVE_MISSING_DUMPS",
                "alpha_D_acbl_16_64": a_acbl,
                "alpha_D_s7c_16_64": a_s7c,
                "delta_alpha": float(delta_alpha),
                "delta_alpha_se": delta_alpha_se,
                "delta_alpha_z": delta_alpha_z,
                "ratio": float(a_s7c / a_acbl) if a_acbl > 0.0 else float("nan"),
                "passed": None,
            }
        else:
            sig_ok = (delta_alpha_se == 0.0 and delta_alpha > 0.0) or (math.isfinite(delta_alpha_z) and delta_alpha_z >= 2.0)
            kc3 = {
                "status": "EVALUATED",
                "alpha_D_acbl_16_64": a_acbl,
                "alpha_D_s7c_16_64": a_s7c,
                "delta_alpha": float(delta_alpha),
                "delta_alpha_se": delta_alpha_se,
                "delta_alpha_z": delta_alpha_z,
                "ratio": float(a_s7c / a_acbl) if a_acbl > 0.0 else float("nan"),
                "passed": bool(math.isfinite(a_s7c) and math.isfinite(a_acbl) and a_s7c >= 1.5 * a_acbl and a_s7c > 0.0 and sig_ok),
            }

    kc4: dict[str, Any] = {}
    if s7c64:
        diag = (s7c64.get("arm_meta") or {}).get("diagnostics") or {}
        kc4 = {
            "final_train_nll": diag.get("final_train_nll"),
            "final_dev_nll": diag.get("final_dev_nll"),
            "train_dev_gap": diag.get("train_dev_gap"),
        }

    # Matched-variant MV growth (`16m -> 64m`)
    mv_growth = None
    mix_plus16 = arms16.get("mix_base3_plus_7c")
    if mix_plus16 and mix_plus64:
        v16 = str((mix_plus16.get("arm_meta") or {}).get("selected_variant", ""))
        v64 = str((mix_plus64.get("arm_meta") or {}).get("selected_variant", ""))
        pb16 = _resolve_variant_dump(arms16, all_dumps, "16m", "mix_base3", v16)
        pp16 = _resolve_variant_dump(arms16, all_dumps, "16m", "mix_base3_plus_7c", v16)
        pb64 = _resolve_variant_dump(arms64, all_dumps, "64m", "mix_base3", v64)
        pp64 = _resolve_variant_dump(arms64, all_dumps, "64m", "mix_base3_plus_7c", v64)
        if pb16 is not None and pp16 is not None and pb64 is not None and pp64 is not None:
            mv_growth = _paired_mv_growth_bootstrap(
                np.fromfile(pb16, dtype="<f4"),
                np.fromfile(pp16, dtype="<f4"),
                np.fromfile(pb64, dtype="<f4"),
                np.fromfile(pp64, dtype="<f4"),
                doc_bytes,
                strict_mask,
            )
            mv_growth["variant_16m"] = v16
            mv_growth["variant_64m"] = v64
            mv_growth["matched_variant_pairing"] = True

    all_passed = bool(kc1.get("passed") and kc2.get("passed") and kc3.get("passed"))
    return {
        "KC1_standalone_gain": kc1,
        "KC2_marginal_value": kc2,
        "KC3_slope_ratio": kc3,
        "KC4_train_dev_gap": kc4,
        "mv_growth_16m_to_64m": mv_growth,
        "all_kill_bars_passed": all_passed,
    }


def render_step7c_summary_markdown(results: dict[str, Any]) -> str:
    lines = ["# Abacus v2 — Step 7 Track 7C (Stagewise Deep Convex Stack) Summary", ""]
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')}) | "
        f"**Rungs**: `{meta.get('rungs')}`"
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
    lines.append("## Track 7C Kill-Bar Scorecard")
    lines.append(f"- **KC1 (`s7c_stack <= acbl_v2 - 0.030`, z>=3)**: `{kb.get('KC1_standalone_gain')}`")
    lines.append(f"- **KC2 (`MV >= 0.010`, z>=3)**: `{kb.get('KC2_marginal_value')}`")
    lines.append(f"- **KC3 (`alpha_D >= 1.5x acbl_v2`)**: `{kb.get('KC3_slope_ratio')}`")
    lines.append(f"- **KC4 (`train-dev gap`)**: `{kb.get('KC4_train_dev_gap')}`")
    lines.append(f"- **MV Growth (`16m -> 64m`)**: `{kb.get('mv_growth_16m_to_64m')}`")
    lines.append(f"- **ALL KILL BARS PASSED**: `{kb.get('all_kill_bars_passed')}`")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_step7c_stack(
    *,
    mode: str = "smoke",
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    slope_artifacts: str | Path | None = None,
    out_dir: str | Path = "results/step7c_stack",
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    rungs: tuple[str, ...] = ("16m", "64m"),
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
        art_dir = _locate_dir_with(
            str(run13b_artifacts) if run13b_artifacts else None,
            "bpe_v16384.json",
            (
                Path("inputs"),
                Path("inputs"),
                Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m"),
            ),
        )
        if art_dir is None:
            raise FileNotFoundError("Could not locate Run 13b pinned artifacts; pass --run13b-artifacts")
        ctx = load_slope_context(data_dir, od, art_dir, wiki_train=wiki_train, verify_bpe_sha256=True)

    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7c_stack.py",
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

    for rung in rungs:
        print(f"\n========== Step 7 Track 7C Rung: {rung} (mode={mode}, device={device}, rss={_rss_gb():.2f} GiB) ==========", flush=True)
        fit_docs = rung_fit_docs(ctx, rung)
        rm = build_rung_manifest(ctx, rung)
        _atomic_write_json(od / "artifacts" / f"rung_{rung}_manifest.json", rm)

        rung_arms: dict[str, dict[str, Any]] = {}
        results["rungs"][rung] = {"manifest": rm, "arms": rung_arms}

        # ---- 1. Load frozen Layer-1 ACBL v2 weights (fail-closed in full mode if missing!) ----
        l1_cfg = ACBLv2Config.smoke(device=device) if mode == "smoke" else ACBLv2Config.full(device=device)
        acbl = ACBLv2Predictor(l1_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2")
        l1_fname = f"acbl_v2_{rung}_weights.npz"
        l1_dir = _locate_dir_with(
            str(slope_artifacts) if slope_artifacts else None,
            l1_fname,
            (Path("inputs"), Path("inputs"), od / "artifacts"),
        )
        if l1_dir is not None:
            l1_w_path = l1_dir / l1_fname
            ok = load_acbl_v2_weights(acbl, l1_w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map)
            if not ok:
                raise RuntimeError(f"Failed to load frozen Layer-1 weights from {l1_w_path}")
            l1_fit_s = float(acbl.fit_diagnostics.get("fit_secs", 0.0))
            l1_sha = hashlib.sha256(l1_w_path.read_bytes()).hexdigest()
            print(f"[7c_stack] Loaded frozen Layer-1 {l1_w_path} (sha={l1_sha[:12]}...)", flush=True)
        elif mode == "smoke":
            t0 = time.perf_counter()
            acbl.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
            l1_fit_s = time.perf_counter() - t0
            l1_w_path = od / "artifacts" / l1_fname
            l1_sha = save_acbl_v2_weights(acbl, l1_w_path)
        else:
            raise FileNotFoundError(
                f"Track 7C full mode requires frozen {l1_fname} from run_step7_slope.py (--slope-artifacts or inputs/)"
            )

        rec_acbl, dump_acbl = _load_ckpt_if_valid(cd, od, rung, "acbl_v2", resume)
        if rec_acbl is None:
            rec_acbl = certify_arm(
                ctx, acbl, "acbl_v2", rung, od, cd,
                extra_meta={"weights_sha256": l1_sha, "frozen_layer1": True},
                fit_secs=l1_fit_s,
            )
        rung_arms["acbl_v2"] = rec_acbl
        all_recs[("acbl_v2", rung)] = rec_acbl
        all_dumps[("acbl_v2", rung)] = dump_acbl

        # ---- 2. Fit & certify Track 7C DeepConvexStackPredictor ----
        s7c_cfg = DeepConvexStackConfig.smoke(device=device) if mode == "smoke" else DeepConvexStackConfig.full(device=device)
        s7c = DeepConvexStackPredictor(acbl, s7c_cfg, piece_map=ctx.piece_map, name="s7c_stack")
        s7c_w_path = od / "artifacts" / f"deep_stack_{rung}_weights.npz"
        rec_s7c, dump_s7c = _load_ckpt_if_valid(cd, od, rung, "s7c_stack", resume)
        loaded_7c = resume and s7c_w_path.is_file() and s7c.load_weights(s7c_w_path)
        if not loaded_7c:
            t0 = time.perf_counter()
            s7c.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
            s7c_fit_s = time.perf_counter() - t0
            s7c_sha = s7c.save_weights(s7c_w_path)
            # R2 fail-closed: always evaluate the reloaded frozen .npz artifact!
            if not s7c.load_weights(s7c_w_path):
                raise RuntimeError(f"Fail-closed R2 reload failed on freshly saved {s7c_w_path}")
            rec_s7c = None
        else:
            s7c_fit_s = float((rec_s7c or {}).get("fit_secs", s7c.fit_diagnostics.get("fit_secs", 0.0)))
            s7c_sha = hashlib.sha256(s7c_w_path.read_bytes()).hexdigest()

        if rec_s7c is None:
            rec_s7c = certify_arm(
                ctx, s7c, "s7c_stack", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={
                    "weights_path": str(s7c_w_path),
                    "weights_sha256": s7c_sha,
                    "layer1_weights_sha256": l1_sha,
                    "diagnostics": s7c.fit_diagnostics,
                },
                fit_secs=s7c_fit_s,
            )
        rung_arms["s7c_stack"] = rec_s7c
        all_recs[("s7c_stack", rung)] = rec_s7c
        all_dumps[("s7c_stack", rung)] = dump_s7c

        # ---- 3. Local refit of s2_b_sparse & wkn4 for exact MV(base3 vs base3 ∪ 7C) ----
        s2_dev = ctx.dev_m5_fit if ctx.dev_m5_fit else ctx.dev_fit_clean
        m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
        m1 = ArticleCachePredictor(m1_cfg, name="m1_cache_kn6")
        s2_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
        s2b = CompositionalSparsePredictor(s2_cfg, m1=m1, name="s2_b_sparse")
        m1.fit(fit_docs, s2_dev, ctx.bpe.vocab_size)
        s2b.fit(fit_docs, s2_dev, ctx.bpe.vocab_size)
        wkn_cfg = WordBoundaryKNConfig.smoke(max_order=4) if mode == "smoke" else WordBoundaryKNConfig.full(max_order=4)
        wkn4 = WordBoundaryKNPredictor(cfg=wkn_cfg, piece_map=ctx.piece_map, name="wkn4")
        wkn4.fit(fit_docs, [], ctx.bpe.vocab_size)

        max_dt = 8_192 if mode == "smoke" else 160_000
        # 3a. mix_base3 (certify BOTH variants so MV pairing is always matched-variant/!)
        rec_m3, dump_m3 = _load_ckpt_if_valid(cd, od, rung, "mix_base3", resume)
        rec_m3_alt: dict[str, Any] | None = None
        dump_m3_alt: Path | None = None
        alt_b3 = ""
        if rec_m3 is not None:
            ch_b3_cached = str((rec_m3.get("arm_meta") or {}).get("selected_variant", ""))
            if ch_b3_cached in ("gated_two_stage", "binned_linear"):
                alt_b3 = "binned_linear" if ch_b3_cached == "gated_two_stage" else "gated_two_stage"
                rec_m3_alt, dump_m3_alt = _load_ckpt_if_valid(cd, od, rung, f"mix_base3_{alt_b3}", resume)
            if rec_m3_alt is None:
                rec_m3 = None

        if rec_m3 is None:
            t0 = time.perf_counter()
            ch_b3, mix_b3, sum_b3 = fit_and_select_mv_combiner(
                [s2b, acbl, wkn4], [], ctx.dev_fit_clean, ctx.dev_val_clean, ctx.bpe.vocab_size,
                name_prefix=f"mix_base3_{rung}", max_dev_tokens=max_dt, fit_device=device,
            )
            m3_fit_s = time.perf_counter() - t0
            mix_b3.name = "mix_base3"
            alt_b3 = "binned_linear" if ch_b3 == "gated_two_stage" else "gated_two_stage"
            alt_mix_b3 = sum_b3["variants"][alt_b3]
            alt_mix_b3.name = f"mix_base3_{alt_b3}"
            rec_m3 = certify_arm(
                ctx, mix_b3, "mix_base3", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={
                    "selected_variant": ch_b3,
                    "gated_two_stage_val_nll": sum_b3["gated_two_stage_val_nll"],
                    "binned_linear_val_nll": sum_b3["binned_linear_val_nll"],
                },
                fit_secs=m3_fit_s,
            )
            rec_m3_alt = certify_arm(
                ctx, alt_mix_b3, f"mix_base3_{alt_b3}", rung, od, cd,
                baseline_dump=dump_acbl,
                extra_meta={"variant": alt_b3, "is_alternate_mv_variant": True},
                fit_secs=m3_fit_s,
            )
            dump_m3_alt = od / "dumps" / f"{rung}__mix_base3_{alt_b3}.f32"

        if rec_m3_alt is not None and alt_b3 and dump_m3_alt is not None:
            rung_arms[f"mix_base3_{alt_b3}"] = rec_m3_alt
            all_recs[(f"mix_base3_{alt_b3}", rung)] = rec_m3_alt
            all_dumps[(f"mix_base3_{alt_b3}", rung)] = dump_m3_alt
        rung_arms["mix_base3"] = rec_m3
        all_recs[("mix_base3", rung)] = rec_m3
        all_dumps[("mix_base3", rung)] = dump_m3

        # 3b. mix_base3_plus_7c (both §5 variants certified, paired against MATCHED base3 variant/!)
        rec_mp, dump_mp = _load_ckpt_if_valid(cd, od, rung, "mix_base3_plus_7c", resume)
        rec_alt: dict[str, Any] | None = None
        dump_alt: Path | None = None
        alt_var = ""
        if rec_mp is not None:
            ch_cached = str((rec_mp.get("arm_meta") or {}).get("selected_variant", ""))
            if ch_cached in ("gated_two_stage", "binned_linear"):
                alt_var = "binned_linear" if ch_cached == "gated_two_stage" else "gated_two_stage"
                rec_alt, dump_alt = _load_ckpt_if_valid(cd, od, rung, f"mix_base3_plus_7c_{alt_var}", resume)
            if rec_alt is None:
                rec_mp = None

        if rec_mp is None:
            t0 = time.perf_counter()
            ch_p, mix_p, sum_p = fit_and_select_mv_combiner(
                [s2b, acbl, wkn4, s7c], [], ctx.dev_fit_clean, ctx.dev_val_clean, ctx.bpe.vocab_size,
                name_prefix=f"mix_plus7c_{rung}", max_dev_tokens=max_dt, fit_device=device,
            )
            mp_fit_s = time.perf_counter() - t0
            mix_p.name = "mix_base3_plus_7c"
            alt_var = "binned_linear" if ch_p == "gated_two_stage" else "gated_two_stage"
            alt_mix = sum_p["variants"][alt_var]
            alt_mix.name = f"mix_base3_plus_7c_{alt_var}"
            matched_base_main = _resolve_variant_dump(rung_arms, all_dumps, rung, "mix_base3", ch_p)
            matched_base_alt = _resolve_variant_dump(rung_arms, all_dumps, rung, "mix_base3", alt_var)
            if matched_base_main is None or matched_base_alt is None:
                raise RuntimeError(
                    f"Fail-closed: missing matched mix_base3 dump for rung={rung} (main={ch_p}, alt={alt_var})"
                )
            rec_mp = certify_arm(
                ctx, mix_p, "mix_base3_plus_7c", rung, od, cd,
                baseline_dump=matched_base_main,
                extra_meta={
                    "selected_variant": ch_p,
                    "matched_base_dump": str(matched_base_main),
                    "gated_two_stage_val_nll": sum_p["gated_two_stage_val_nll"],
                    "binned_linear_val_nll": sum_p["binned_linear_val_nll"],
                },
                fit_secs=mp_fit_s,
            )
            rec_alt = certify_arm(
                ctx, alt_mix, f"mix_base3_plus_7c_{alt_var}", rung, od, cd,
                baseline_dump=matched_base_alt,
                extra_meta={"variant": alt_var, "matched_base_dump": str(matched_base_alt), "is_alternate_mv_variant": True},
                fit_secs=mp_fit_s,
            )
            dump_alt = od / "dumps" / f"{rung}__mix_base3_plus_7c_{alt_var}.f32"

        if rec_alt is not None and alt_var and dump_alt is not None:
            rung_arms[f"mix_base3_plus_7c_{alt_var}"] = rec_alt
            all_recs[(f"mix_base3_plus_7c_{alt_var}", rung)] = rec_alt
            all_dumps[(f"mix_base3_plus_7c_{alt_var}", rung)] = dump_alt
        rung_arms["mix_base3_plus_7c"] = rec_mp
        all_recs[("mix_base3_plus_7c", rung)] = rec_mp
        all_dumps[("mix_base3_plus_7c", rung)] = dump_mp

        del acbl, s7c, s2b, m1, wkn4
        gc.collect()
        _atomic_write_json(od / "results.json", results)

    doc_bytes = np.asarray([len(r) for r in ctx.enc.gate_raw], dtype=np.int64)
    doc_ws = np.asarray([len(r.split()) for r in ctx.enc.gate_raw], dtype=np.int64)
    results["slope_report"] = slope_report(
        all_recs, all_dumps, gate_raw=ctx.enc.gate_raw, gate_overlaps=ctx.gate_overlaps
    )
    results["kill_bars"] = evaluate_track7c_kill_bars(
        results, all_dumps, doc_bytes, ctx.strict_mask, doc_ws=doc_ws
    )
    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_step7c_summary_markdown(results))
    print(f"[7c_stack] Complete — wrote {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return results


def merge_step7c_runs(merge_dirs: list[str | Path], out_dir: str | Path) -> dict[str, Any]:
    """Merge split-launch Track 7C runs (`16m` + `64m`) offline into unified `slope_report` + `KC1..KC4`."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    merged_rungs: dict[str, dict[str, Any]] = {}
    all_recs: dict[tuple[str, str], dict[str, Any]] = {}
    all_dumps: dict[tuple[str, str], Path] = {}
    merged_sources: list[str] = []
    meta_first: dict[str, Any] = {}

    for src in merge_dirs:
        p = Path(src)
        res_path = p if p.is_file() else (p / "results.json")
        if not res_path.is_file():
            raise FileNotFoundError(f"merge_step7c_runs: missing results.json at {res_path}")
        src_dir = res_path.parent
        merged_sources.append(str(src_dir))
        data = json.loads(res_path.read_text(encoding="utf-8"))
        if not meta_first:
            meta_first = dict(data.get("meta") or {})
        for rung, rblob in (data.get("rungs") or {}).items():
            entry = merged_rungs.setdefault(rung, {"manifest": rblob.get("manifest"), "arms": {}})
            if entry.get("manifest") is None and rblob.get("manifest") is not None:
                entry["manifest"] = rblob["manifest"]
            for arm, rec in (rblob.get("arms") or {}).items():
                entry["arms"][arm] = rec
                all_recs[(arm, rung)] = rec
                for cand in (
                    src_dir / "dumps" / f"{rung}__{arm}.f32",
                    Path(rec["dump_path"]) if rec.get("dump_path") else Path("__missing__"),
                ):
                    if cand.is_file():
                        all_dumps[(arm, rung)] = cand
                        break

    rung_order = sorted(
        merged_rungs.keys(),
        key=lambda r: int((merged_rungs[r].get("manifest") or {}).get("bytes", 0)),
    )
    sample_rec = next(iter(all_recs.values()))
    doc_bytes = np.asarray(sample_rec["gate_doc_bytes"], dtype=np.int64)
    overlaps = np.asarray((sample_rec.get("clean_gate_metrics") or {}).get("overlaps", []), dtype=np.float64)
    strict_mask = (overlaps <= 0.05) if len(overlaps) == len(doc_bytes) else np.ones(len(doc_bytes), dtype=np.bool_)

    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7c_stack.py",
            "mode": meta_first.get("mode", "merged"),
            "device": meta_first.get("device", "merged"),
            "gpu_name": meta_first.get("gpu_name", "merged"),
            "rungs": rung_order,
            "merged_from": merged_sources,
            "bpe_sha256": meta_first.get("bpe_sha256", ""),
            "overlap_manifest_sha256": meta_first.get("overlap_manifest_sha256", ""),
            "vocab_size": meta_first.get("vocab_size"),
            "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": platform.platform(),
        },
        "rung_order": rung_order,
        "rungs": {r: merged_rungs[r] for r in rung_order},
        "slope_report": slope_report(all_recs, all_dumps),
        "kill_bars": None,
    }
    results["kill_bars"] = evaluate_track7c_kill_bars(results, all_dumps, doc_bytes, strict_mask)
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_step7c_summary_markdown(results))
    print(f"[7c_stack] Merged {len(merged_sources)} run(s) -> {od / 'results.json'} & summary.md", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Abacus v2 Step 7 Track 7C (Stagewise Deep Convex Stack) Runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--slope-artifacts", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rungs", type=str, default="16m,64m")
    p.add_argument("--report-only", action="store_true", default=False)
    p.add_argument("--merge", nargs="+", default=None, help="Run dirs (or results.json paths) to merge in --report-only mode.")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args(argv)

    if args.report_only:
        raw_merge: list[str] = []
        for item in (args.merge or [args.out_dir]):
            raw_merge.extend(s.strip() for s in item.split(",") if s.strip())
        merge_step7c_runs(raw_merge, args.out_dir)
        return 0

    rungs = tuple(r.strip() for r in args.rungs.split(",") if r.strip())
    run_step7c_stack(
        mode=args.mode,
        data_dir=args.data_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        slope_artifacts=args.slope_artifacts,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        rungs=rungs,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
