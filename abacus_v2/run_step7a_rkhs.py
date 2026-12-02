"""Step 7 Track 7A Runner: Zero-Retrain 100M-State RKHS Non-Parametric Kernel Retrieval.

Implements Step 7 protocol (§1.4, §2 R1–R7, §3 Track 7A, §5 MV variant rule):
- Loads Run 13b's frozen `s6b_a_weights.npz` (`sha256=5a299dc2...`), pinned `bpe_v16384.json`
  (`sha256=eeb513e7...`), and `fit_overlap_manifest.json` (`sha256=fefa4e25...`) with fail-closed
  SHA-256 verification (zero retrain of ACBL v2; zero valid/test touch).
- Builds the frozen IVF-Flat RKHS datastore (`d_key=64`, `fp32` keys, `nlist=32,768`, `nprobe=8`,
  `K=256`) at scratch `work_dir` (`work/knn/` outside `out/`),
  saves lightweight provenance (`proj_P_f64.npy`, `centroids_f32.npy`, `store_manifest.json` with
  SHA-256 of every store file and `measurement_kind="same_job_certified_measurement"`) in `out/`,
  frees build buffers, and reloads verified frozen bytes before tuning/eval.
- Refits `s2_b_sparse` (unfiltered `dev_m5_fit`, matching Run 13b), `wkn4` (`max_order=4`), and
  `ReversedSuffixArrayIndex` (`ig`) in memory-safe order (`< 55 GiB` peak on 167 GiB High-RAM).
- Tunes `tau` on an 8-point log grid relative to `median(d_1)` on `dev_fit_clean`, selected strictly
  on `dev_val_clean` (R7).
- Fits BOTH §5 MV variants (`GatedExpertMix` two-stage and `BinnedLinearMix` fully linear) for
  `base5 = {s2_b, acbl, wkn} + {ind, ig}` and `base5 U knn`, selecting the primary variant strictly
  on `dev_val_clean` BEFORE reading the gate (R7).
- Enforces **Staged Kill K0** (`MV_dev_val_clean >= 0.008 nats/B`) BEFORE gate certification; if
  failed, writes a KILL record and skips gate cert.
- When K0 passes: certifies primary + secondary pairs via `slope_lab.certify_arm` (`RT=PASS`,
  `causality=PASS`, `stream_equiv=PASS`, `probe_max_abs_diff == 0.0`), checks base calibration
  (`|mix(base5)_strict - 98.08| <= 1.0`), evaluates **K1 PASS** (`strict331 <= mix(base5) - 4.0 WS PPL`
  with paired doc-bootstrap `z >= 3`, also reported vs certified `s6b_c` `95.59` & target `<= 83.6`),
  computes strict331 MV anatomy from `.f32` dumps (first-use/repeat, repetition lag, fit frequency),
  and writes `results.json` + `summary.md`.

CLI usage:
    python -m abacus_v2.run_step7a_rkhs --mode smoke --data-dir data --out-dir <out> --device cpu --no-resume
    python -m abacus_v2.run_step7a_rkhs --mode full --data-dir data --out-dir results/out --device cuda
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
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.acbl_v2_scale import ACBLv2ScaleConfig, ACBLv2ScalePredictor
    from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.residual_maxent import split_dev_docs
    from abacus_v2.rkhs_knn import (
        RKHSKNNConfig,
        RKHSKNNSparseExpert,
        RKHSKNNStore,
        STORE_REQUIRED_FILES,
        SharedACBLDenseAdapter,
        SharedACBLIndSparseAdapter,
        SharedACBLv2EvalHub,
        build_and_save_rkhs_store,
        compute_strict_mv_anatomy,
        tune_rkhs_tau_on_dev,
    )
    from abacus_v2.run_step6b import compute_dev_nats_per_byte
    from abacus_v2.slope_lab import (
        RUN13B_OVERLAP_SHA256,
        RUN13B_S6B_B_500M_STRICT_WS_PPL,
        RUN13B_S6B_C_500M_STRICT_WS_PPL,
        InfiniGramSparseExpertAdapter,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        lazy_sa_index,
        load_acbl_v2_weights,
        load_slope_context,
        rung_fit_docs,
        save_acbl_v2_weights,
    )
    from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from abacus_v2.word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor
else:
    from .acbl_v2_scale import ACBLv2ScaleConfig, ACBLv2ScalePredictor
    from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from .dasan import configure_determinism
    from .residual_maxent import split_dev_docs
    from .rkhs_knn import (
        RKHSKNNConfig,
        RKHSKNNSparseExpert,
        RKHSKNNStore,
        STORE_REQUIRED_FILES,
        SharedACBLDenseAdapter,
        SharedACBLIndSparseAdapter,
        SharedACBLv2EvalHub,
        build_and_save_rkhs_store,
        compute_strict_mv_anatomy,
        tune_rkhs_tau_on_dev,
    )
    from .run_step6b import compute_dev_nats_per_byte
    from .slope_lab import (
        RUN13B_OVERLAP_SHA256,
        RUN13B_S6B_B_500M_STRICT_WS_PPL,
        RUN13B_S6B_C_500M_STRICT_WS_PPL,
        InfiniGramSparseExpertAdapter,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        fit_and_select_mv_combiner,
        lazy_sa_index,
        load_acbl_v2_weights,
        load_slope_context,
        rung_fit_docs,
        save_acbl_v2_weights,
    )
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from .word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor


RUN13B_S6BA_WEIGHTS_SHA256 = "5a299dc2013425d4ae5abae9b5c339d98f908dc3a88673d906a23171704505de"
K0_DEFAULT_THRESHOLD_NPB = 0.008
K1_BASE_CALIB_TOL_WS_PPL = 1.0
K1_PASS_DELTA_WS_PPL = 4.0
K1_PASS_MIN_Z = 3.0
K1_TARGET_WS_PPL = 83.6


def _rss_gb() -> float:
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / float(1024**3)
    except Exception:
        return 0.0


def _stream_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(path.suffix + ".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(path.suffix + ".tmp")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _resolve_default_work_dir(out_dir: Path, mode: str, explicit_work_dir: Optional[str]) -> Path:
    """Resolve scratch `work_dir` STRICTLY outside `out_dir` (never archive 26 GB keys in `out/`)."""
    if explicit_work_dir:
        wdir = Path(explicit_work_dir).resolve()
    else:
        od_res = out_dir.resolve()
        wdir = od_res.parent / f".rkhs_work_{od_res.name}"

    od_res = out_dir.resolve()
    try:
        wdir.relative_to(od_res)
        raise ValueError(
            f"work_dir ({wdir}) MUST NOT reside inside out_dir ({od_res}) so large IVF keys are never archived"
        )
    except ValueError as exc:
        if "MUST NOT reside inside out_dir" in str(exc):
            raise
    return wdir


def _resolve_run13b_artifacts(
    explicit: Optional[str],
    inputs_dir: Optional[str],
    out_dir: Path,
    data_dir: Path,
) -> Path:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    if inputs_dir:
        cands.append(Path(inputs_dir))
    cands.extend(
        [
            Path("inputs"),
            out_dir.parent / "inputs",
            data_dir / "inputs",
            data_dir / "v2-runs" / "20261127-step6b-acblv2-wt103-500m-r2" / "results" / "artifacts" / "wt103_v2_500m",
            Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m"),
        ]
    )
    for c in cands:
        if (c / "bpe_v16384.json").is_file() and (c / "fit_overlap_manifest.json").is_file():
            return c
        sub = c / "artifacts" / "wt103_v2_500m"
        if (sub / "bpe_v16384.json").is_file() and (sub / "fit_overlap_manifest.json").is_file():
            return sub
    raise FileNotFoundError(
        "Could not locate Run 13b bpe_v16384.json and fit_overlap_manifest.json; "
        "pass --run13b-artifacts or --inputs-dir."
    )


def _resolve_s6ba_weights_path(
    explicit: Optional[str],
    inputs_dir: Optional[str],
    out_dir: Path,
    data_dir: Path,
) -> Path:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    if inputs_dir:
        cands.append(Path(inputs_dir) / "s6b_a_weights.npz")
    cands.extend(
        [
            Path("inputs/s6b_a_weights.npz"),
            out_dir.parent / "inputs" / "s6b_a_weights.npz",
            data_dir / "inputs" / "s6b_a_weights.npz",
            data_dir / "v2-runs" / "20261127-step6b-acblv2-wt103-500m-r2" / "results" / "checkpoints" / "wt103_v2_500m" / "s6b_a_weights.npz",
            Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/checkpoints/wt103_v2_500m/s6b_a_weights.npz"),
        ]
    )
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not locate Run 13b s6b_a_weights.npz; pass --weights-path or --inputs-dir "
        ""
    )


def _load_ckpt_if_valid(
    ckpt_dir: Path,
    out_dir: Path,
    rung: str,
    arm: str,
    resume: bool,
) -> tuple[Optional[dict[str, Any]], Path]:
    ckpt_p = ckpt_dir / rung / f"{arm}.json"
    dump_p = out_dir / "dumps" / f"{rung}__{arm}.f32"
    if resume and ckpt_p.is_file() and dump_p.is_file():
        rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
        if rec.get("passed_round_trip") and float(rec.get("probe_max_abs_diff", 1.0)) == 0.0:
            print(f"[step7a_rkhs] Resume hit: {rung}::{arm}", flush=True)
            return rec, dump_p
    return None, dump_p


def _store_can_resume(work_dir: Path, weights_sha: str, cfg: RKHSKNNConfig) -> bool:
    mpath = work_dir / "store_manifest.json"
    if not mpath.is_file():
        return False
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return False
    if str(m.get("weights_sha256", "")) != str(weights_sha):
        return False
    m_cfg = m.get("config") or {}
    if (
        int(m_cfg.get("d_key", -1)) != int(cfg.d_key)
        or int(m_cfg.get("nlist", -1)) != int(cfg.nlist)
        or int(m_cfg.get("kmeans_iters", -1)) != int(cfg.kmeans_iters)
        or int(m_cfg.get("seed", -1)) != int(cfg.seed)
    ):
        return False
    for fname in STORE_REQUIRED_FILES:
        if not (work_dir / fname).is_file():
            return False
    return True


def _two_sided_normal_p(z: float) -> float:
    if not math.isfinite(z):
        return 0.0 if math.isinf(z) else float("nan")
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def _evaluate_k1_verdict(
    *,
    mode: str,
    primary_variant: str,
    alt_variant: str,
    arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate pre-registered K1 PASS / INCONCLUSIVE / KILL + Holm note across MV variants."""
    base_p = arms[f"s7a_base5_{primary_variant}"]
    knn_p = arms[f"s7a_base5_knn_{primary_variant}"]
    base_a = arms.get(f"s7a_base5_{alt_variant}")
    knn_a = arms.get(f"s7a_base5_knn_{alt_variant}")

    def _strict_ws(rec: dict[str, Any]) -> float:
        return float(rec["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"])

    def _strict_npb(rec: dict[str, Any]) -> float:
        return float(rec["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"])

    b_ws = _strict_ws(base_p)
    k_ws = _strict_ws(knn_p)
    b_npb = _strict_npb(base_p)
    k_npb = _strict_npb(knn_p)
    paired_p = (knn_p.get("paired_views_vs_baseline") or {}).get("strict331") or {}
    z_p = float(paired_p.get("z", float("nan")))
    se_p = float(paired_p.get("se", float("nan")))
    delta_ws = b_ws - k_ws
    delta_npb = b_npb - k_npb

    calib_err = abs(b_ws - RUN13B_S6B_B_500M_STRICT_WS_PPL)
    base_calibrated = bool(calib_err <= K1_BASE_CALIB_TOL_WS_PPL)
    rt_ok = bool(base_p.get("passed_round_trip")) and bool(knn_p.get("passed_round_trip"))
    pdiff_ok = (
        float(base_p.get("probe_max_abs_diff", 1.0)) == 0.0
        and float(knn_p.get("probe_max_abs_diff", 1.0)) == 0.0
    )

    if mode == "full" and not base_calibrated:
        verdict = "INCONCLUSIVE"
        reason = (
            f"Base calibration violated: |mix(base5)_strict ({b_ws:.2f}) - 98.08| = {calib_err:.2f} > 1.0"
        )
    elif not (rt_ok and pdiff_ok):
        verdict = "FAIL_CERT"
        reason = "Certification or 0.0 ULP batch==stream parity failed"
    elif delta_ws >= K1_PASS_DELTA_WS_PPL and math.isfinite(z_p) and z_p >= K1_PASS_MIN_Z:
        verdict = "PASS"
        reason = (
            f"strict331 improved by {delta_ws:+.2f} WS PPL ({b_ws:.2f} -> {k_ws:.2f}, z={z_p:.2f} >= 3.0)"
        )
    elif (not math.isfinite(z_p)) or abs(z_p) < K1_PASS_MIN_Z:
        verdict = "INCONCLUSIVE"
        reason = f"|z|={abs(z_p):.2f} < 3.0 (delta={delta_ws:+.2f} WS PPL)"
    else:
        verdict = "KILL"
        reason = (
            f"strict331 delta={delta_ws:+.2f} WS PPL < +{K1_PASS_DELTA_WS_PPL:.1f} threshold (z={z_p:.2f})"
        )

    alt_report: Optional[dict[str, Any]] = None
    if base_a is not None and knn_a is not None:
        ba_ws = _strict_ws(base_a)
        ka_ws = _strict_ws(knn_a)
        paired_a = (knn_a.get("paired_views_vs_baseline") or {}).get("strict331") or {}
        z_a = float(paired_a.get("z", float("nan")))
        p_raw_a = _two_sided_normal_p(z_a)
        alt_report = {
            "variant": alt_variant,
            "base5_strict331_ws_ppl": ba_ws,
            "base5_knn_strict331_ws_ppl": ka_ws,
            "delta_ws_ppl": float(ba_ws - ka_ws),
            "delta_nats_per_byte": float(_strict_npb(base_a) - _strict_npb(knn_a)),
            "z": z_a,
            "p_two_sided_raw": p_raw_a,
            "p_holm_m2": min(1.0, 2.0 * p_raw_a) if math.isfinite(p_raw_a) else float("nan"),
        }

    return {
        "verdict": verdict,
        "reason": reason,
        "primary_variant": primary_variant,
        "base5_strict331_ws_ppl": b_ws,
        "base5_knn_strict331_ws_ppl": k_ws,
        "delta_ws_ppl": float(delta_ws),
        "delta_nats_per_byte": float(delta_npb),
        "paired_se_npb": se_p,
        "paired_z": z_p,
        "base_calibration_target_ws_ppl": RUN13B_S6B_B_500M_STRICT_WS_PPL,
        "base_calibration_abs_err_ws_ppl": float(calib_err),
        "base_calibrated_within_1_0": base_calibrated,
        "certified_s6bc_ref_ws_ppl": RUN13B_S6B_C_500M_STRICT_WS_PPL,
        "delta_vs_s6bc_ws_ppl": float(RUN13B_S6B_C_500M_STRICT_WS_PPL - k_ws),
        "target_ws_ppl": K1_TARGET_WS_PPL,
        "meets_target_83_6": bool(k_ws <= K1_TARGET_WS_PPL),
        "passed_round_trip": rt_ok,
        "probe_max_abs_diff_zero": pdiff_ok,
        "secondary_variant_holm_report": alt_report,
    }


def render_step7a_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Track 7A summary Markdown (K0/K1 scorecard, arms table, tau sweep, anatomy)."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 7 Track 7A (Zero-Retrain 100M-State RKHS kNN) Summary")
    lines.append("")
    meta = results.get("meta") or {}
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')}) | "
        f"**Measurement Kind**: `{meta.get('measurement_kind')}`"
    )
    lines.append(
        f"- **Pinned SHA-256s**: weights=`{str(meta.get('weights_sha256', ''))[:16]}...` | "
        f"BPE=`{str(meta.get('bpe_sha256', ''))[:16]}...` | "
        f"overlap=`{str(meta.get('overlap_manifest_sha256', ''))[:16]}...`"
    )
    lines.append(f"- **Final Status / Verdict**: **`{results.get('status')}`**")
    lines.append("")

    sm = results.get("store_manifest") or {}
    ls = sm.get("list_size_stats") or {}
    ts = results.get("tau_sweep") or {}
    qt = ts.get("dev_val_clean_query_telemetry") or {}
    if ls or qt:
        lines.append("## IVF Store Balance & Measured `dev_val_clean` Query Telemetry")
        if ls:
            lines.append(
                f"- **IVF List Sizes (`nlist={ls.get('nlist')}`)**: mean=`{ls.get('mean', 0.0):.1f}`, "
                f"p50=`{ls.get('p50', 0.0):.1f}`, p95=`{ls.get('p95', 0.0):.1f}`, "
                f"p99=`{ls.get('p99', 0.0):.1f}`, max=`{ls.get('max', 0):,}`, "
                f"`Σs²/Σs`=`{ls.get('sum_s2_over_sum_s', 0.0):.1f}` "
                f"(imbalance=`{ls.get('imbalance_ratio', 1.0):.2f}×`, "
                f"empty=`{ls.get('n_empty', 0)}`)"
            )
        if qt:
            lines.append(
                f"- **Measured `dev_val_clean` Queries (`N={qt.get('n_queries', 0):,}`, "
                f"`threads={qt.get('threads', 0)}`)**: "
                f"mean_cands=`{qt.get('mean_candidates_per_query', 0.0):.1f}`, "
                f"p95_cands=`{qt.get('p95_candidates_per_query', 0.0):.1f}`, "
                f"max_cands=`{qt.get('max_candidates_per_query', 0):,}`, "
                f"ms/query=`{qt.get('ms_per_query', 0.0):.4f}`"
            )
        lines.append("")

    k0 = results.get("k0_staged_kill") or {}
    if k0:
        lines.append("## Staged Kill K0 (`dev_val_clean`, pre-gate R7)")
        lines.append(
            f"- **Primary MV Variant** (selected on `dev_val_clean`): `{k0.get('primary_variant')}` | "
            f"**Selected `tau`**: `{k0.get('selected_tau', float('nan')):.6f}` "
            f"(`median_d1={k0.get('median_d1', float('nan')):.4f}`)"
        )
        lines.append(
            f"- **Primary `dev_val_clean` MV**: `{k0.get('primary_mv_dev_val_npb', float('nan')):+.5f}` nats/B "
            f"(base5 `{k0.get('primary_base5_dev_val_npb', float('nan')):.5f}` -> "
            f"base5+knn `{k0.get('primary_knn_dev_val_npb', float('nan')):.5f}`; "
            f"threshold `>= {k0.get('threshold_npb', K0_DEFAULT_THRESHOLD_NPB):.4f}`) -> "
            f"**`{'PASS' if k0.get('passed') else 'KILL'}`**"
        )
        lines.append(
            f"- **Alternate Variant (`{k0.get('alt_variant')}`) `dev_val_clean` MV**: "
            f"`{k0.get('alt_mv_dev_val_npb', float('nan')):+.5f}` nats/B"
        )
        lines.append("")

    arms = results.get("arms") or {}
    if arms:
        lines.append("## Certified Gate Arms (`wt103_v2_500m`, 429 raw / 387 clean / 331 strict)")
        lines.append(
            "| Arm | Tier | RT | DevVal nats/B | Raw WS PPL | Clean387 WS PPL | Strict331 WS PPL | Fit s | Cert s | RSS GiB |"
        )
        lines.append("|---|---|---|:---:|---:|---:|---:|---:|---:|---:|")
        for arm_name, rec in arms.items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            cg = rec.get("clean_gate_metrics") or {}
            c_ws = float((cg.get("clean_fit_dedup") or {}).get("ws_ppl", float("nan")))
            s_ws = float((cg.get("strict_fit_dedup") or {}).get("ws_ppl", float("nan")))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            lines.append(
                f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {float(rec.get('dev_nats_per_byte', float('nan'))):.5f} | "
                f"{float(rec.get('whitespace_token_ppl', float('nan'))):.2f} | {c_ws:.2f} | {s_ws:.2f} | "
                f"{float(rec.get('fit_secs', 0.0)):.1f} | {cert_s:.1f} | {float(rec.get('rss_gb', 0.0)):.2f} |"
            )
        lines.append("")

    k1 = results.get("k1_verdict")
    if k1:
        lines.append("## K1 Scorecard (`strict331`)")
        lines.append(
            f"- **Verdict**: **`{k1.get('verdict')}`** — {k1.get('reason')}"
        )
        lines.append(
            f"- **Base Calibration (§1.4)**: `mix(base5)_strict = {k1['base5_strict331_ws_ppl']:.2f}` vs "
            f"Run 13b `s6b_b` `98.08` (abs err `{k1['base_calibration_abs_err_ws_ppl']:.2f}`, "
            f"within `<= 1.0`: `{k1['base_calibrated_within_1_0']}`)"
        )
        lines.append(
            f"- **Primary MV (`{k1['primary_variant']}`)**: `{k1['base5_strict331_ws_ppl']:.2f}` -> "
            f"`{k1['base5_knn_strict331_ws_ppl']:.2f}` WS PPL (`{k1['delta_ws_ppl']:+.2f}` WS PPL, "
            f"`{k1['delta_nats_per_byte']:+.5f}` nats/B, paired `z={k1['paired_z']:.2f}`)"
        )
        lines.append(
            f"- **Vs Certified Run 13b `s6b_c` (`95.59`)**: `{k1['delta_vs_s6bc_ws_ppl']:+.2f}` WS PPL "
            f"(target `<= 83.6`: `{k1['meets_target_83_6']}`)"
        )
        alt_r = k1.get("secondary_variant_holm_report")
        if alt_r:
            lines.append(
                f"- **Secondary Variant (`{alt_r['variant']}`, Holm m=2)**: "
                f"`{alt_r['base5_strict331_ws_ppl']:.2f}` -> `{alt_r['base5_knn_strict331_ws_ppl']:.2f}` WS PPL "
                f"(`{alt_r['delta_ws_ppl']:+.2f}`, `z={alt_r['z']:.2f}`, `p_holm={alt_r['p_holm_m2']:.4g}`)"
            )
        lines.append("")

    anat = results.get("strict331_mv_anatomy")
    if anat:
        lines.append("## Strict-331 MV Anatomy (from certified `.f32` dumps)")
        for sec_title, sec_key in (
            ("First-Use vs Repeat", "first_use_vs_repeat"),
            ("Repetition Lag Buckets", "repetition_lag_buckets"),
            ("Fit-Frequency Bands", "fit_frequency_bands"),
        ):
            lines.append(f"### {sec_title}")
            lines.append("| Bucket | Tokens | Frac | Base nats/B | kNN nats/B | MV nats/B | MV Share |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for bk, rec in (anat.get(sec_key) or {}).items():
                lines.append(
                    f"| `{bk}` | {rec['n_tokens']:,} | {rec['frac_tokens']*100:.1f}% | "
                    f"{rec['base_nats_per_byte']:.5f} | {rec['cand_nats_per_byte']:.5f} | "
                    f"{rec['mv_nats_per_byte']:+.5f} | {rec['share_of_total_mv']*100:+.1f}% |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def run_step7a_rkhs(
    *,
    mode: str = "smoke",
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    weights_path: str | Path | None = None,
    inputs_dir: str | Path | None = None,
    out_dir: str | Path = "results/step7a_rkhs",
    checkpoint_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    device: str = "cpu",
    d_key: Optional[int] = None,
    nlist: Optional[int] = None,
    nprobe: Optional[int] = None,
    top_k: Optional[int] = None,
    k0_threshold: float = K0_DEFAULT_THRESHOLD_NPB,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute Track 7A end-to-end with K0 pre-gate kill, K1 certification, and strict331 anatomy."""
    configure_determinism(20261201)
    od = Path(out_dir)
    cd = Path(checkpoint_dir) if checkpoint_dir is not None else (od / "checkpoints")
    dd = Path(data_dir)
    od.mkdir(parents=True, exist_ok=True)
    cd.mkdir(parents=True, exist_ok=True)
    wdir = _resolve_default_work_dir(od, mode, str(work_dir) if work_dir is not None else None)
    wdir.mkdir(parents=True, exist_ok=True)

    knn_cfg = RKHSKNNConfig.smoke(device=device) if mode == "smoke" else RKHSKNNConfig.full(device=device)
    if d_key is not None:
        knn_cfg.d_key = int(d_key)
    if nlist is not None:
        knn_cfg.nlist = int(nlist)
    if nprobe is not None:
        knn_cfg.nprobe = int(nprobe)
    if top_k is not None:
        knn_cfg.top_k = int(top_k)

    rung = "500m"
    t_run_start = time.perf_counter()

    # ---- Step 1: Load pinned SlopeContext + frozen Run 13b ACBL v2 weights ----
    if mode == "smoke":
        ctx = build_smoke_slope_context(data_dir=dd, out_dir=od, wiki_train=wiki_train, vocab_size=512)
        fit_docs = rung_fit_docs(ctx, rung)
        acbl_cfg = ACBLv2ScaleConfig.smoke(device=device)
        acbl = ACBLv2ScalePredictor(cfg=acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="s6b_a_acbl_v2_stand")
        smoke_w_path = cd / rung / "s6b_a_smoke_weights.npz"
        if resume and smoke_w_path.is_file() and load_acbl_v2_weights(
            acbl, smoke_w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map
        ):
            w_sha = _stream_sha256(smoke_w_path)
        else:
            acbl.fit(fit_docs, ctx.dev_fit_clean, ctx.bpe.vocab_size, vocab_bytes=ctx.bpe.vocab, piece_map=ctx.piece_map)
            acbl.release_fit_caches()
            w_sha = save_acbl_v2_weights(acbl, smoke_w_path)
        resolved_w_path = smoke_w_path
    else:
        art_dir = _resolve_run13b_artifacts(
            str(run13b_artifacts) if run13b_artifacts else None,
            str(inputs_dir) if inputs_dir else None,
            od,
            dd,
        )
        ctx = load_slope_context(dd, od, art_dir, wiki_train=wiki_train, verify_bpe_sha256=True)
        if ctx.overlap_manifest_sha256 != RUN13B_OVERLAP_SHA256:
            raise RuntimeError(
                f"Fail-closed overlap manifest SHA-256 mismatch: got {ctx.overlap_manifest_sha256}, "
                f"expected {RUN13B_OVERLAP_SHA256}"
            )
        fit_docs = rung_fit_docs(ctx, rung)
        resolved_w_path = _resolve_s6ba_weights_path(
            str(weights_path) if weights_path else None,
            str(inputs_dir) if inputs_dir else None,
            od,
            dd,
        )
        w_sha = _stream_sha256(resolved_w_path)
        if w_sha != RUN13B_S6BA_WEIGHTS_SHA256:
            raise RuntimeError(
                f"Fail-closed s6b_a_weights.npz SHA-256 mismatch: got {w_sha}, "
                f"expected {RUN13B_S6BA_WEIGHTS_SHA256}"
            )
        acbl_cfg = ACBLv2ScaleConfig.full(device=device)
        acbl = ACBLv2ScalePredictor(cfg=acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="s6b_a_acbl_v2_stand")
        if not load_acbl_v2_weights(acbl, resolved_w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map):
            raise RuntimeError(f"Failed to load ACBLv2ScalePredictor weights from {resolved_w_path}")

    V = int(ctx.bpe.vocab_size)
    rm = build_rung_manifest(ctx, rung)
    _atomic_write_json(od / "artifacts" / f"rung_{rung}_manifest.json", rm)
    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7a_rkhs.py",
            "mode": mode,
            "device": device,
            "gpu_name": gpu_name,
            "rung": rung,
            "measurement_kind": "same_job_certified_measurement",
            "vocab_size": V,
            "weights_path": str(resolved_w_path),
            "weights_sha256": w_sha,
            "bpe_sha256": ctx.bpe_sha256,
            "overlap_manifest_sha256": ctx.overlap_manifest_sha256,
            "work_dir": str(wdir),
            "knn_config": knn_cfg.to_dict(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": platform.platform(),
        },
        "status": "RUNNING",
        "rung_manifest": rm,
        "store_manifest": None,
        "tau_sweep": None,
        "k0_staged_kill": None,
        "arms": {},
        "k1_verdict": None,
        "strict331_mv_anatomy": None,
    }

    def _save_progress() -> None:
        _atomic_write_json(od / "results.json", results)
        _atomic_write_text(od / "summary.md", render_step7a_summary_markdown(results))

    # ---- Step 2: Build or verify frozen RKHS store at work_dir (freed before s2_b refit!) ----
    out_meta_dir = od / "artifacts" / rung / "knn"
    out_meta_dir.mkdir(parents=True, exist_ok=True)
    if resume and _store_can_resume(wdir, w_sha, knn_cfg):
        store_manifest = json.loads((wdir / "store_manifest.json").read_text(encoding="utf-8"))
        # Ensure lightweight provenance is copied into out/artifacts/500m/knn/
        for lf in ("proj_P_f64.npy", "centroids_f32.npy", "store_manifest.json"):
            if (wdir / lf).is_file():
                shutil.copyfile(wdir / lf, out_meta_dir / lf)
        print(
            f"[step7a_rkhs] Reusing existing frozen RKHS store at {wdir} "
            f"(n_keys={store_manifest['n_keys']:,}, nlist={store_manifest['nlist']})",
            flush=True,
        )
    else:
        print(
            f"[step7a_rkhs] Building frozen RKHS store at {wdir} "
            f"(d_key={knn_cfg.d_key}, nlist={knn_cfg.nlist}, nprobe={knn_cfg.nprobe}, K={knn_cfg.top_k}, rss={_rss_gb():.2f} GiB)",
            flush=True,
        )
        store_manifest = build_and_save_rkhs_store(
            acbl,
            fit_docs,
            wdir,
            out_meta_dir,
            knn_cfg,
            vocab_size=V,
            weights_sha256=w_sha,
        )
        print(
            f"[step7a_rkhs] Built frozen store in {store_manifest['timings_secs']['total']:.1f}s "
            f"(n_keys={store_manifest['n_keys']:,}, rss={_rss_gb():.2f} GiB)",
            flush=True,
        )
    results["store_manifest"] = store_manifest
    _save_progress()

    # Exact fit token unigram counts for strict331 MV anatomy
    fit_tok_counts = np.zeros(V, dtype=np.int64)
    for d in fit_docs:
        if len(d) > 0:
            fit_tok_counts += np.bincount(np.asarray(d, dtype=np.int32), minlength=V)

    # ---- Step 3: Fit base experts BEFORE loading 26 GB store into RAM (low peak RAM!) ----
    dev_m5_fit, _ = split_dev_docs(ctx.enc.dev_docs, frac_fit=0.8)

    t_s2b = time.perf_counter()
    m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
    m1 = ArticleCachePredictor(cfg=m1_cfg, name="s2_a_cache")
    m1.fit(fit_docs, dev_m5_fit, V)
    s2b_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2_b_sparse")
    s2b.fit(fit_docs, dev_m5_fit, V)
    s2b_fit_s = time.perf_counter() - t_s2b
    print(f"[step7a_rkhs] Refit s2_b_sparse in {s2b_fit_s:.1f}s (rss={_rss_gb():.2f} GiB)", flush=True)

    t_wkn = time.perf_counter()
    wkn_cfg = WordBoundaryKNConfig.smoke(max_order=4) if mode == "smoke" else WordBoundaryKNConfig.full(max_order=4)
    wkn = WordBoundaryKNPredictor(cfg=wkn_cfg, vocab_bytes=ctx.bpe.vocab, name="wkn4")
    wkn.fit(fit_docs, ctx.dev_fit_clean, V)
    wkn_fit_s = time.perf_counter() - t_wkn
    print(f"[step7a_rkhs] Fit wkn4 in {wkn_fit_s:.1f}s (rss={_rss_gb():.2f} GiB)", flush=True)

    t_sa = time.perf_counter()
    sa_idx = lazy_sa_index(ctx, rung)
    sa_fit_s = time.perf_counter() - t_sa
    print(f"[step7a_rkhs] Ready ReversedSuffixArrayIndex in {sa_fit_s:.1f}s (rss={_rss_gb():.2f} GiB)", flush=True)

    ig_sparse = InfiniGramSparseExpertAdapter(
        sa_idx, min_match_len=7, max_match_len=64, max_scan=256, name="ig"
    )
    hub = SharedACBLv2EvalHub(acbl)
    acbl_dense = SharedACBLDenseAdapter(hub, name="acbl_v2")
    ind_sparse = SharedACBLIndSparseAdapter(hub, name="ind")

    base_dense = [s2b, acbl_dense, wkn]
    base_sparse = [ind_sparse, ig_sparse]

    # ---- Step 4: Reload frozen RKHS store with fail-closed SHA-256 verification (R2) ----
    t_ld = time.perf_counter()
    store = RKHSKNNStore.load(wdir, verify_sha256=True)
    print(
        f"[step7a_rkhs] Reloaded SHA-256-verified frozen RKHS store ({store.nbytes / (1024**3):.2f} GiB) "
        f"in {time.perf_counter() - t_ld:.1f}s (rss={_rss_gb():.2f} GiB)",
        flush=True,
    )

    # ---- Step 5: Fit base5 combiners (GatedExpertMix + BinnedLinearMix) ----
    max_dt = 8_192 if mode == "smoke" else 160_000
    t_b5 = time.perf_counter()
    base5_chosen_var, _, base5_summary = fit_and_select_mv_combiner(
        base_dense,
        base_sparse,
        ctx.dev_fit_clean,
        ctx.dev_val_clean,
        V,
        name_prefix="s7a_base5",
        max_dev_tokens=max_dt,
        fit_device=device,
    )
    base5_fit_s = time.perf_counter() - t_b5
    base5_variants = base5_summary["variants"]
    base5_gated = base5_variants["gated_two_stage"]
    base5_linear = base5_variants["binned_linear"]
    print(
        f"[step7a_rkhs] Fit base5 combiners in {base5_fit_s:.1f}s: "
        f"gated_val_nll={base5_summary['gated_two_stage_val_nll']:.5f}, "
        f"linear_val_nll={base5_summary['binned_linear_val_nll']:.5f} (selected={base5_chosen_var})",
        flush=True,
    )

    # ---- Step 6: Tune tau over 8-point log grid on dev_fit_clean, select on dev_val_clean (R7) ----
    t_tau = time.perf_counter()
    best_tau, median_d1, tau_records, dev_val_q_telemetry = tune_rkhs_tau_on_dev(
        hub,
        store,
        base5_gated,
        base_sparse,
        ctx.dev_fit_clean,
        ctx.dev_val_clean,
        nprobe=int(knn_cfg.nprobe),
        top_k=int(knn_cfg.top_k),
        tau_rel_grid=knn_cfg.tau_rel_grid,
        max_dev_tokens=max_dt,
        return_telemetry=True,
    )
    tau_fit_s = time.perf_counter() - t_tau
    results["tau_sweep"] = {
        "median_d1_dev_fit_clean": float(median_d1),
        "selected_tau": float(best_tau),
        "sweep_secs": round(tau_fit_s, 2),
        "dev_val_clean_query_telemetry": dev_val_q_telemetry,
        "points": tau_records,
    }
    _save_progress()

    # ---- Step 7: Fit base5 U knn combiners (GatedExpertMix + BinnedLinearMix) ----
    knn_sparse = RKHSKNNSparseExpert(
        hub,
        store,
        nprobe=int(knn_cfg.nprobe),
        top_k=int(knn_cfg.top_k),
        tau=float(best_tau),
        median_d1=float(median_d1),
        name="knn",
    )
    t_b5k = time.perf_counter()
    primary_var, _, knn_summary = fit_and_select_mv_combiner(
        base_dense,
        base_sparse + [knn_sparse],
        ctx.dev_fit_clean,
        ctx.dev_val_clean,
        V,
        name_prefix="s7a_base5_knn",
        max_dev_tokens=max_dt,
        fit_device=device,
    )
    knn_mix_fit_s = time.perf_counter() - t_b5k
    knn_variants = knn_summary["variants"]
    alt_var = "binned_linear" if primary_var == "gated_two_stage" else "gated_two_stage"
    print(
        f"[step7a_rkhs] Fit base5+knn combiners in {knn_mix_fit_s:.1f}s: "
        f"gated_val_nll={knn_summary['gated_two_stage_val_nll']:.5f}, "
        f"linear_val_nll={knn_summary['binned_linear_val_nll']:.5f} (primary={primary_var})",
        flush=True,
    )

    # ---- Step 8: Staged Kill K0 on dev_val_clean BEFORE touching gate (R7) ----
    n_val_docs = max(1, len(ctx.dev_val_clean))
    dev_val_npb_base_p = compute_dev_nats_per_byte(
        base5_variants[primary_var], ctx.dev_val_clean, ctx.dev_val_raw_clean, max_eval_docs=n_val_docs
    )
    dev_val_npb_knn_p = compute_dev_nats_per_byte(
        knn_variants[primary_var], ctx.dev_val_clean, ctx.dev_val_raw_clean, max_eval_docs=n_val_docs
    )
    mv_dev_p = dev_val_npb_base_p - dev_val_npb_knn_p

    dev_val_npb_base_a = compute_dev_nats_per_byte(
        base5_variants[alt_var], ctx.dev_val_clean, ctx.dev_val_raw_clean, max_eval_docs=n_val_docs
    )
    dev_val_npb_knn_a = compute_dev_nats_per_byte(
        knn_variants[alt_var], ctx.dev_val_clean, ctx.dev_val_raw_clean, max_eval_docs=n_val_docs
    )
    mv_dev_a = dev_val_npb_base_a - dev_val_npb_knn_a

    k0_passed = bool(mv_dev_p >= float(k0_threshold))
    results["k0_staged_kill"] = {
        "threshold_npb": float(k0_threshold),
        "primary_variant": primary_var,
        "alt_variant": alt_var,
        "selected_tau": float(best_tau),
        "median_d1": float(median_d1),
        "primary_base5_dev_val_npb": float(dev_val_npb_base_p),
        "primary_knn_dev_val_npb": float(dev_val_npb_knn_p),
        "primary_mv_dev_val_npb": float(mv_dev_p),
        "alt_base5_dev_val_npb": float(dev_val_npb_base_a),
        "alt_knn_dev_val_npb": float(dev_val_npb_knn_a),
        "alt_mv_dev_val_npb": float(mv_dev_a),
        "passed": k0_passed,
        "gate_cert_skipped": not k0_passed,
    }
    print(
        f"[step7a_rkhs] K0 Staged Kill ({primary_var}): dev_val_clean MV = {mv_dev_p:+.5f} nats/B "
        f"(threshold >= {float(k0_threshold):.4f}) -> {'PASS' if k0_passed else 'KILL (skipping gate cert)'}",
        flush=True,
    )

    if not k0_passed:
        results["status"] = "KILL_K0"
        results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        results["meta"]["total_secs"] = round(time.perf_counter() - t_run_start, 2)
        _save_progress()
        return results

    # ---- Step 9: Certify primary pair FIRST, then secondary pair (§5 MV variant rule) ----
    base_prep_s = s2b_fit_s + wkn_fit_s + sa_fit_s + base5_fit_s
    store_build_s = float((store_manifest.get("timings_secs") or {}).get("total", 0.0))
    knn_prep_s = base_prep_s + store_build_s + tau_fit_s + knn_mix_fit_s

    store_files_sha = store_manifest.get("store_files_sha256") or {}
    common_knn_meta = {
        "measurement_kind": "same_job_certified_measurement",
        "weights_sha256": w_sha,
        "store_files_sha256": store_files_sha,
        "selected_tau": float(best_tau),
        "median_d1": float(median_d1),
        "knn_config": knn_cfg.to_dict(),
    }

    arms: dict[str, dict[str, Any]] = results["arms"]
    dumps: dict[str, Path] = {}

    for var_name, is_primary in ((primary_var, True), (alt_var, False)):
        base_arm = f"s7a_base5_{var_name}"
        knn_arm = f"s7a_base5_knn_{var_name}"

        rec_b, dump_b = _load_ckpt_if_valid(cd, od, rung, base_arm, resume)
        if rec_b is None:
            hub.clear_doc_cache()
            rec_b = certify_arm(
                ctx,
                base5_variants[var_name],
                base_arm,
                rung,
                od,
                cd,
                extra_meta={
                    "variant": var_name,
                    "is_primary_mv_variant": is_primary,
                    "weights_sha256": w_sha,
                    "combiner_diagnostics": base5_variants[var_name].fit_diagnostics,
                },
                fit_secs=base_prep_s,
            )
        arms[base_arm] = rec_b
        dumps[base_arm] = dump_b
        _save_progress()

        rec_k, dump_k = _load_ckpt_if_valid(cd, od, rung, knn_arm, resume)
        if rec_k is None:
            hub.clear_doc_cache()
            rec_k = certify_arm(
                ctx,
                knn_variants[var_name],
                knn_arm,
                rung,
                od,
                cd,
                baseline_dump=dump_b,
                extra_meta={
                    **common_knn_meta,
                    "variant": var_name,
                    "is_primary_mv_variant": is_primary,
                    "combiner_diagnostics": knn_variants[var_name].fit_diagnostics,
                },
                fit_secs=knn_prep_s,
            )
        arms[knn_arm] = rec_k
        dumps[knn_arm] = dump_k
        _save_progress()

    # ---- Step 10: K1 Verdict + Strict-331 MV Anatomy ----
    k1 = _evaluate_k1_verdict(
        mode=mode,
        primary_variant=primary_var,
        alt_variant=alt_var,
        arms=arms,
    )
    results["k1_verdict"] = k1
    results["status"] = str(k1["verdict"])

    base_p_dump = dumps[f"s7a_base5_{primary_var}"]
    knn_p_dump = dumps[f"s7a_base5_knn_{primary_var}"]
    if base_p_dump.is_file() and knn_p_dump.is_file():
        results["strict331_mv_anatomy"] = compute_strict_mv_anatomy(
            np.fromfile(base_p_dump, dtype="<f4"),
            np.fromfile(knn_p_dump, dtype="<f4"),
            ctx.enc.gate_docs,
            ctx.enc.gate_raw,
            ctx.strict_mask,
            ctx.bpe.vocab,
            fit_tok_counts,
        )

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_secs"] = round(time.perf_counter() - t_run_start, 2)
    _save_progress()

    print(
        f"[step7a_rkhs] DONE ({results['status']}): primary={primary_var} | "
        f"strict331 {k1['base5_strict331_ws_ppl']:.2f} -> {k1['base5_knn_strict331_ws_ppl']:.2f} WS PPL "
        f"({k1['delta_ws_ppl']:+.2f}, z={k1['paired_z']:.2f}) | total={results['meta']['total_secs']:.1f}s",
        flush=True,
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Abacus v2 Step 7 Track 7A: Zero-Retrain 100M-State RKHS Non-Parametric Kernel Retrieval."
    )
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--weights-path", type=str, default=None)
    p.add_argument("--inputs-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Scratch directory for large IVF keys/lists (default sibling .rkhs_work_<out>; never inside out-dir).",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--d-key", type=int, default=None)
    p.add_argument("--nlist", type=int, default=None)
    p.add_argument("--nprobe", type=int, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--k0-threshold", type=float, default=K0_DEFAULT_THRESHOLD_NPB)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_step7a_rkhs(
        mode=args.mode,
        data_dir=args.data_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        weights_path=args.weights_path,
        inputs_dir=args.inputs_dir,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        work_dir=args.work_dir,
        device=args.device,
        d_key=args.d_key,
        nlist=args.nlist,
        nprobe=args.nprobe,
        top_k=args.top_k,
        k0_threshold=args.k0_threshold,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
