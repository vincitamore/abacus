"""Step 7 Shared Multi-Scale Baseline Rung Runner (`run_step7_slope.py`, contract v2 §1.5 ).

Runs the nested `16m, 64m` baseline ladder strictly inside `wt103_v2_500m.fit` using Run 13b's
pinned `bpe_v16384.json` and `fit_overlap_manifest.json` (zero SA rebuild, zero valid/test touch):
- Per rung (`16m`, `64m`):
  1. `s2_b_sparse` (`tier0`, exact `SparseSkipConfig.full()` / `.smoke()`, fitted on unfiltered
     `dev_m5_fit` matching Run 13b's measured `138.45` strict331 calibration protocol!)
  2. `acbl_v2` (`tier1`, exact Run 12 `ACBLv2Config.full()`, `d_out=384`) — saves `acbl_v2_{rung}_weights.npz`
     for Tracks 7B, 7C, and 7D!
  3. `wkn4` (`tier0`, `WordBoundaryKNPredictor(max_order=4)`)
  4. `mix3` (`tier1`, convex `GatedExpertMix` vs `BinnedLinearMix` over `base3 = {s2_b, acbl_v2, wkn4}`,
     variant selected strictly on `dev_val_clean` per §5 MV variant rule, BOTH reported on strict331!)
- Extra arm at `16m`: **Optimization-saturation probe (`acbl_v2_sat3x`)** — `ACBLv2Config` with all
  maxiters `× 3`, reporting `alpha_C` and whether `dev_all_clean` improves by `>= 0.02` nats/B.
  Supports split-launch execution (`S1-16m`: `--rungs 16m --no-sat-probe`; `S1-64m`:
  `--rungs 64m --no-sat-probe`; `sat3x`: `--rungs 16m --sat-probe-only`) and offline merging
  (`--report-only --merge <dir1> <dir2> [<dir3> ...]`) to fit comfortably inside a 12 h GPU session window.
- Produces `slope_report` (`alpha_D` + paired 2000-resample doc-bootstrap SE + pre-registered `s2_b`
  16m->64m->500m projection calibration check against Run 13b's measured `138.45` strict WS PPL!).

CLI usage:
    python -m abacus_v2.run_step7_slope --mode smoke --data-dir data --out-dir <out> --device cpu --no-resume
    python -m abacus_v2.run_step7_slope --mode full --data-dir <dir> --out-dir <out> --device cuda --rungs 16m --no-sat-probe
    python -m abacus_v2.run_step7_slope --mode full --data-dir <dir> --out-dir <out> --device cuda --rungs 64m --no-sat-probe
    python -m abacus_v2.run_step7_slope --mode full --data-dir <dir> --out-dir <out> --device cuda --rungs 16m --sat-probe-only
    python -m abacus_v2.run_step7_slope --report-only --merge <dir_16m> <dir_64m> <dir_sat3x> --out-dir <merged_out>
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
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
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.run_step6b import compute_dev_nats_per_byte
    from abacus_v2.slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        compute_alpha_c,
        fit_and_select_mv_combiner,
        load_acbl_v2_weights,
        load_slope_context,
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
    from .oof_logitboost import _rss_gb
    from .run_step6b import compute_dev_nats_per_byte
    from .slope_lab import (
        RUN13B_S2B_500M_STRICT_WS_PPL,
        SlopeContext,
        build_rung_manifest,
        build_smoke_slope_context,
        certify_arm,
        compute_alpha_c,
        fit_and_select_mv_combiner,
        load_acbl_v2_weights,
        load_slope_context,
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


def _make_sat3x_config(base_cfg: ACBLv2Config) -> ACBLv2Config:
    """Clone `ACBLv2Config` with all maxiters × 3 for the §1.5 16m optimization-saturation probe."""
    return ACBLv2Config(
        d_u=base_cfg.d_u,
        d_add=base_cfg.d_add,
        d_bilin=base_cfg.d_bilin,
        d_attn=base_cfg.d_attn,
        z_dim=base_cfg.z_dim,
        n_lags=base_cfg.n_lags,
        n_bilin_lags=base_cfg.n_bilin_lags,
        w1=base_cfg.w1,
        w2=base_cfg.w2,
        d_k=base_cfg.d_k,
        top_k=base_cfg.top_k,
        rep_window=base_cfg.rep_window,
        n_sweeps=base_cfg.n_sweeps,
        half_corpus_sweeps=base_cfg.half_corpus_sweeps,
        sweep0_v_maxiter=base_cfg.sweep0_v_maxiter * 3,
        half_maxiters=tuple(int(x) * 3 for x in base_cfg.half_maxiters),
        full_maxiters=tuple(int(x) * 3 for x in base_cfg.full_maxiters),
        polish_lam_v_grid=base_cfg.polish_lam_v_grid,
        final_v_polish_maxiter=base_cfg.final_v_polish_maxiter * 3,
        lbfgs_maxcor=base_cfg.lbfgs_maxcor,
        lam_v=base_cfg.lam_v,
        lam_u=base_cfg.lam_u,
        lam_q=base_cfg.lam_q,
        lam_ops=base_cfg.lam_ops,
        lam_b=base_cfg.lam_b,
        max_attn_cache_tokens=base_cfg.max_attn_cache_tokens,
        doc_batch_tokens=base_cfg.doc_batch_tokens,
        gpu_chunk_tokens=base_cfg.gpu_chunk_tokens,
        det_chunk_rows=base_cfg.det_chunk_rows,
        s6b_max_dev_tokens=base_cfg.s6b_max_dev_tokens,
        s6c_max_dev_tokens=base_cfg.s6c_max_dev_tokens,
        s6c_lambdas=base_cfg.s6c_lambdas,
        s6c_eta_grid=base_cfg.s6c_eta_grid,
        wkn_max_order=base_cfg.wkn_max_order,
        device=base_cfg.device,
        seed=base_cfg.seed,
    )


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


def _build_saturation_probe_record(
    rec_acbl: dict[str, Any],
    rec_sat: dict[str, Any],
    *,
    default_device_class: str = "",
) -> dict[str, Any]:
    base_meta = rec_acbl.get("arm_meta") or {}
    sat_meta = rec_sat.get("arm_meta") or {}
    base_dev_all = float(base_meta.get("dev_all_clean_nats_per_byte", rec_acbl["dev_nats_per_byte"]))
    sat_dev_all = float(sat_meta.get("dev_all_clean_nats_per_byte", rec_sat["dev_nats_per_byte"]))
    gain_dev_all = base_dev_all - sat_dev_all
    base_s_npb = float(rec_acbl["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"])
    sat_s_npb = float(rec_sat["clean_gate_metrics"]["strict_fit_dedup"]["cdf_nats_per_byte"])
    dc1 = str(base_meta.get("device_class") or default_device_class)
    dc2 = str(sat_meta.get("device_class") or default_device_class)
    return {
        "base_dev_all_npb": base_dev_all,
        "sat3x_dev_all_npb": sat_dev_all,
        "dev_all_gain_npb": float(gain_dev_all),
        "under_optimization_material": bool(gain_dev_all >= 0.02),
        "base_strict_ws_ppl": float(rec_acbl["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"]),
        "sat3x_strict_ws_ppl": float(rec_sat["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"]),
        "alpha_C": compute_alpha_c(
            base_s_npb,
            max(float(rec_acbl["fit_secs"]), 1e-6),
            sat_s_npb,
            max(float(rec_sat["fit_secs"]), 1e-6),
            unit="fit_secs",
            device_class_1=dc1,
            device_class_2=dc2,
        ),
    }


def merge_slope_runs(
    merge_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    s2b_500m_strict_ws_ppl: float = RUN13B_S2B_500M_STRICT_WS_PPL,
) -> dict[str, Any]:
    """Merge split-launch `run_step7_slope` directories (`S1-16m`, `S1-64m`, `sat3x`) offline."""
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
            raise FileNotFoundError(f"merge_slope_runs: missing results.json at {res_path}")
        src_dir = res_path.parent
        merged_sources.append(str(src_dir))
        data = json.loads(res_path.read_text(encoding="utf-8"))
        if not meta_first:
            meta_first = dict(data.get("meta") or {})
        src_gpu = str((data.get("meta") or {}).get("gpu_name", ""))

        for rung, rblob in (data.get("rungs") or {}).items():
            entry = merged_rungs.setdefault(rung, {"manifest": rblob.get("manifest"), "arms": {}})
            if entry.get("manifest") is None and rblob.get("manifest") is not None:
                entry["manifest"] = rblob["manifest"]
            for arm, rec in (rblob.get("arms") or {}).items():
                rec_copy = dict(rec)
                if src_gpu:
                    am = dict(rec_copy.get("arm_meta") or {})
                    am.setdefault("device_class", src_gpu)
                    rec_copy["arm_meta"] = am
                entry["arms"][arm] = rec_copy
                all_recs[(arm, rung)] = rec_copy
                # Locate per-byte .f32 dump relative to source dir or recorded path
                cand_dumps = [
                    src_dir / "dumps" / f"{rung}__{arm}.f32",
                    Path(rec_copy["dump_path"]) if rec_copy.get("dump_path") else Path("__missing__"),
                ]
                for cd_p in cand_dumps:
                    if cd_p.is_file():
                        all_dumps[(arm, rung)] = cd_p
                        break

    rung_order = sorted(
        merged_rungs.keys(),
        key=lambda r: int((merged_rungs[r].get("manifest") or {}).get("bytes", 0)),
    )
    sat_probe: dict[str, Any] | None = None
    if ("acbl_v2", "16m") in all_recs and ("acbl_v2_sat3x", "16m") in all_recs:
        sat_probe = _build_saturation_probe_record(
            all_recs[("acbl_v2", "16m")],
            all_recs[("acbl_v2_sat3x", "16m")],
        )

    sr = slope_report(
        all_recs,
        all_dumps,
        s2b_500m_strict_ws_ppl=s2b_500m_strict_ws_ppl,
    )
    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7_slope.py",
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
        "saturation_probe_16m": sat_probe,
        "slope_report": sr,
    }
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_slope_summary_markdown(results))
    print(f"[step7_slope] Merged {len(merged_sources)} run(s) -> {od / 'results.json'} & summary.md", flush=True)
    return results


def render_slope_summary_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 7 Shared Multi-Scale Slope Baseline Summary")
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

    sr = results.get("slope_report") or {}
    calib = sr.get("s2b_projection_calibration")
    if calib:
        lines.append("## Pre-Registered `s2_b` Projection Calibration (§1.3)")
        lines.append(
            f"- `16m -> 64m` projected `500m strict331` WS PPL = **{calib['projected_500m_ws_ppl']:.2f}** "
            f"vs measured `{calib['measured_500m_ws_ppl']:.2f}` -> rel_err = **{calib['relative_error']*100:.2f}%** "
            f"(`projections_banned={calib['projections_banned']}`)"
        )
        lines.append("")

    sat = results.get("saturation_probe_16m")
    if sat:
        lines.append("## 16m Optimization-Saturation Probe (`acbl_v2_sat3x`, §1.5)")
        lines.append(
            f"- `dev_all_clean` NLL: base `{sat['base_dev_all_npb']:.5f}` -> sat3x `{sat['sat3x_dev_all_npb']:.5f}` "
            f"(gain `{sat['dev_all_gain_npb']:+.5f}` nats/B; material `>= 0.02`: `{sat['under_optimization_material']}`)"
        )
        lines.append(
            f"- `strict331` WS PPL: base `{sat['base_strict_ws_ppl']:.2f}` -> sat3x `{sat['sat3x_strict_ws_ppl']:.2f}` | "
            f"`alpha_C` = `{sat['alpha_C']['alpha_C']:.4f}` (unit=`{sat['alpha_C'].get('compute_unit', 'fit_secs')}`)"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_step7_slope(
    *,
    mode: str = "smoke",
    data_dir: str | Path = "data",
    wiki_train: str | Path | None = None,
    run13b_artifacts: str | Path | None = None,
    out_dir: str | Path = "results/step7_slope",
    checkpoint_dir: str | Path | None = None,
    device: str = "cpu",
    rungs: tuple[str, ...] = ("16m", "64m"),
    run_sat_probe: bool = True,
    sat_probe_only: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    configure_determinism(20261201)
    od = Path(out_dir)
    cd = Path(checkpoint_dir) if checkpoint_dir is not None else (od / "checkpoints")
    od.mkdir(parents=True, exist_ok=True)
    cd.mkdir(parents=True, exist_ok=True)

    if sat_probe_only:
        rungs = ("16m",)
        run_sat_probe = True

    if mode == "smoke":
        ctx = build_smoke_slope_context(data_dir=data_dir, out_dir=od, wiki_train=wiki_train, vocab_size=512)
    else:
        art_dir = _resolve_run13b_artifacts(str(run13b_artifacts) if run13b_artifacts else None)
        ctx = load_slope_context(data_dir, od, art_dir, wiki_train=wiki_train, verify_bpe_sha256=True)

    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7_slope.py",
            "mode": mode,
            "device": device,
            "gpu_name": gpu_name,
            "rungs": list(rungs),
            "sat_probe_only": bool(sat_probe_only),
            "bpe_sha256": ctx.bpe_sha256,
            "overlap_manifest_sha256": ctx.overlap_manifest_sha256,
            "vocab_size": int(ctx.bpe.vocab_size),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": platform.platform(),
        },
        "rung_order": list(rungs),
        "rungs": {},
        "saturation_probe_16m": None,
        "slope_report": None,
    }

    all_recs: dict[tuple[str, str], dict[str, Any]] = {}
    all_dumps: dict[tuple[str, str], Path] = {}

    for rung in rungs:
        print(f"\n========== Step 7 Slope Baseline Rung: {rung} (mode={mode}, device={device}, sat_probe_only={sat_probe_only}, rss={_rss_gb():.2f} GiB) ==========", flush=True)
        fit_docs = rung_fit_docs(ctx, rung)
        rm = build_rung_manifest(ctx, rung)
        _atomic_write_json(od / "artifacts" / f"rung_{rung}_manifest.json", rm)

        rung_arms: dict[str, dict[str, Any]] = {}
        results["rungs"][rung] = {"manifest": rm, "arms": rung_arms}

        acbl_cfg = ACBLv2Config.smoke(device=device) if mode == "smoke" else ACBLv2Config.full(device=device)
        acbl: ACBLv2Predictor | None = None
        rec_acbl: dict[str, Any] | None = None
        dump_acbl: Path | None = None

        if not sat_probe_only:
            # ---- 1. ACBL v2 (fit FIRST so fit caches drop before s2_b + wkn4 + mix3!) ----
            acbl = ACBLv2Predictor(acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2")
            w_path = od / "artifacts" / f"acbl_v2_{rung}_weights.npz"
            rec_acbl, dump_acbl = _load_ckpt_if_valid(cd, od, rung, "acbl_v2", resume)
            loaded_w = resume and w_path.is_file() and load_acbl_v2_weights(
                acbl, w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map
            )
            if not loaded_w:
                t0 = time.perf_counter()
                acbl.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
                acbl_fit_s = time.perf_counter() - t0
                w_sha = save_acbl_v2_weights(acbl, w_path)
                rec_acbl = None  # force re-cert if weights were freshly fitted
            else:
                acbl_fit_s = float((rec_acbl or {}).get("fit_secs", acbl.fit_diagnostics.get("fit_secs", 0.0)))
                w_sha = hashlib.sha256(w_path.read_bytes()).hexdigest()
                print(f"[step7_slope] Loaded cached {w_path} (sha={w_sha[:12]}...)", flush=True)

            if rec_acbl is None:
                dev_all_npb_acbl = compute_dev_nats_per_byte(
                    acbl, ctx.dev_all_clean, ctx.dev_all_raw_clean, max_eval_docs=128
                )
                rec_acbl = certify_arm(
                    ctx, acbl, "acbl_v2", rung, od, cd,
                    extra_meta={
                        "weights_path": str(w_path),
                        "weights_sha256": w_sha,
                        "dev_all_clean_nats_per_byte": float(dev_all_npb_acbl),
                        "device_class": gpu_name,
                        "diagnostics": acbl.fit_diagnostics,
                    },
                    fit_secs=acbl_fit_s,
                )
            rung_arms["acbl_v2"] = rec_acbl
            all_recs[("acbl_v2", rung)] = rec_acbl
            assert dump_acbl is not None
            all_dumps[("acbl_v2", rung)] = dump_acbl
        else:
            rec_acbl, cand_dump = _load_ckpt_if_valid(cd, od, rung, "acbl_v2", True)
            dump_acbl = cand_dump if cand_dump.is_file() else None

        # ---- Optional 16m Optimization-Saturation Probe (all maxiters × 3, §1.5) ----
        if run_sat_probe and rung == "16m":
            sat_cfg = _make_sat3x_config(acbl_cfg)
            sat_model = ACBLv2Predictor(sat_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2_sat3x")
            sat_w_path = od / "artifacts" / "acbl_v2_16m_sat3x_weights.npz"
            rec_sat, dump_sat = _load_ckpt_if_valid(cd, od, rung, "acbl_v2_sat3x", resume)
            if rec_sat is None:
                loaded_sat = resume and sat_w_path.is_file() and load_acbl_v2_weights(
                    sat_model, sat_w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map
                )
                if not loaded_sat:
                    t0 = time.perf_counter()
                    sat_model.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
                    sat_fit_s = time.perf_counter() - t0
                    sat_w_sha = save_acbl_v2_weights(sat_model, sat_w_path)
                else:
                    sat_fit_s = float(sat_model.fit_diagnostics.get("fit_secs", 0.0))
                    sat_w_sha = hashlib.sha256(sat_w_path.read_bytes()).hexdigest()
                dev_all_npb_sat = compute_dev_nats_per_byte(
                    sat_model, ctx.dev_all_clean, ctx.dev_all_raw_clean, max_eval_docs=128
                )
                rec_sat = certify_arm(
                    ctx, sat_model, "acbl_v2_sat3x", rung, od, cd,
                    baseline_dump=dump_acbl,
                    extra_meta={
                        "weights_path": str(sat_w_path),
                        "weights_sha256": sat_w_sha,
                        "dev_all_clean_nats_per_byte": float(dev_all_npb_sat),
                        "device_class": gpu_name,
                        "diagnostics": sat_model.fit_diagnostics,
                    },
                    fit_secs=sat_fit_s,
                )
            rung_arms["acbl_v2_sat3x"] = rec_sat
            all_recs[("acbl_v2_sat3x", rung)] = rec_sat
            all_dumps[("acbl_v2_sat3x", rung)] = dump_sat

            if rec_acbl is not None:
                results["saturation_probe_16m"] = _build_saturation_probe_record(
                    rec_acbl, rec_sat, default_device_class=gpu_name
                )
            del sat_model
            gc.collect()

        if sat_probe_only:
            _atomic_write_json(od / "results.json", results)
            continue

        assert acbl is not None
        # ---- 2. s2_b_sparse (Tier 0 anchor; tuned on unfiltered dev_m5_fit matching Run 13b 138.45!) ----
        s2_dev = ctx.dev_m5_fit if ctx.dev_m5_fit else ctx.dev_fit_clean
        m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
        m1 = ArticleCachePredictor(m1_cfg, name="m1_cache_kn6")
        s2_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
        s2b = CompositionalSparsePredictor(s2_cfg, m1=m1, name="s2_b_sparse")
        t0 = time.perf_counter()
        m1.fit(fit_docs, s2_dev, ctx.bpe.vocab_size)
        s2b.fit(fit_docs, s2_dev, ctx.bpe.vocab_size)
        s2b_fit_s = time.perf_counter() - t0
        rec_s2b, dump_s2b = _load_ckpt_if_valid(cd, od, rung, "s2_b_sparse", resume)
        if rec_s2b is None:
            rec_s2b = certify_arm(ctx, s2b, "s2_b_sparse", rung, od, cd, fit_secs=s2b_fit_s)
        rung_arms["s2_b_sparse"] = rec_s2b
        all_recs[("s2_b_sparse", rung)] = rec_s2b
        all_dumps[("s2_b_sparse", rung)] = dump_s2b

        # ---- 3. wkn4 (WordBoundaryKN max_order=4, Tier 0) ----
        wkn_cfg = WordBoundaryKNConfig.smoke(max_order=4) if mode == "smoke" else WordBoundaryKNConfig.full(max_order=4)
        wkn4 = WordBoundaryKNPredictor(cfg=wkn_cfg, piece_map=ctx.piece_map, name="wkn4")
        t0 = time.perf_counter()
        wkn4.fit(fit_docs, [], ctx.bpe.vocab_size)
        wkn_fit_s = time.perf_counter() - t0
        rec_wkn, dump_wkn = _load_ckpt_if_valid(cd, od, rung, "wkn4", resume)
        if rec_wkn is None:
            rec_wkn = certify_arm(
                ctx, wkn4, "wkn4", rung, od, cd, baseline_dump=dump_s2b, fit_secs=wkn_fit_s
            )
        rung_arms["wkn4"] = rec_wkn
        all_recs[("wkn4", rung)] = rec_wkn
        all_dumps[("wkn4", rung)] = dump_wkn

        # ---- 4. mix3 (Convex GatedExpertMix vs BinnedLinearMix over base3, selected on dev_val_clean) ----
        rec_mix, dump_mix = _load_ckpt_if_valid(cd, od, rung, "mix3", resume)
        rec_alt: dict[str, Any] | None = None
        dump_alt: Path | None = None
        alt_var = ""
        if rec_mix is not None:
            chosen_cached = str((rec_mix.get("arm_meta") or {}).get("selected_variant", ""))
            if chosen_cached in ("gated_two_stage", "binned_linear"):
                alt_var = "binned_linear" if chosen_cached == "gated_two_stage" else "gated_two_stage"
                rec_alt, dump_alt = _load_ckpt_if_valid(cd, od, rung, f"mix3_{alt_var}", resume)
            if rec_alt is None:
                rec_mix = None  # ensure both mix3 and mix3_<alt> are always present together

        if rec_mix is None:
            t0 = time.perf_counter()
            max_dt = 8_192 if mode == "smoke" else 160_000
            chosen_var, chosen_mix, mv_summary = fit_and_select_mv_combiner(
                [s2b, acbl, wkn4],
                [],
                ctx.dev_fit_clean,
                ctx.dev_val_clean,
                ctx.bpe.vocab_size,
                name_prefix=f"mix3_{rung}",
                max_dev_tokens=max_dt,
                fit_device=device,
            )
            mix_fit_s = time.perf_counter() - t0
            chosen_mix.name = "mix3"
            alt_var = "binned_linear" if chosen_var == "gated_two_stage" else "gated_two_stage"
            alt_mix = mv_summary["variants"][alt_var]
            alt_mix.name = f"mix3_{alt_var}"
            rec_mix = certify_arm(
                ctx, chosen_mix, "mix3", rung, od, cd,
                baseline_dump=dump_s2b,
                extra_meta={
                    "selected_variant": chosen_var,
                    "gated_two_stage_val_nll": mv_summary["gated_two_stage_val_nll"],
                    "binned_linear_val_nll": mv_summary["binned_linear_val_nll"],
                    "gated_diagnostics": mv_summary["gated_diagnostics"],
                    "linear_diagnostics": mv_summary["linear_diagnostics"],
                },
                fit_secs=mix_fit_s,
            )
            # Also certify the alternate MV variant so BOTH are reported on strict331 (§5)
            rec_alt = certify_arm(
                ctx, alt_mix, f"mix3_{alt_var}", rung, od, cd,
                baseline_dump=dump_s2b,
                extra_meta={"variant": alt_var, "is_alternate_mv_variant": True},
                fit_secs=mix_fit_s,
            )
            dump_alt = od / "dumps" / f"{rung}__mix3_{alt_var}.f32"

        if rec_alt is not None and alt_var and dump_alt is not None:
            rung_arms[f"mix3_{alt_var}"] = rec_alt
            all_recs[(f"mix3_{alt_var}", rung)] = rec_alt
            all_dumps[(f"mix3_{alt_var}", rung)] = dump_alt
        rung_arms["mix3"] = rec_mix
        all_recs[("mix3", rung)] = rec_mix
        all_dumps[("mix3", rung)] = dump_mix

        # Free rung models before next rung
        del acbl, s2b, m1, wkn4
        gc.collect()
        _atomic_write_json(od / "results.json", results)

    # Final multi-rung slope report + s2_b projection calibration (§1.3)
    results["slope_report"] = slope_report(
        all_recs,
        all_dumps,
        gate_raw=ctx.enc.gate_raw,
        gate_overlaps=ctx.gate_overlaps,
        s2b_500m_strict_ws_ppl=RUN13B_S2B_500M_STRICT_WS_PPL,
    )
    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _atomic_write_json(od / "results.json", results)
    _atomic_write_text(od / "summary.md", render_slope_summary_markdown(results))
    print(f"[step7_slope] Complete — wrote {od / 'results.json'} and {od / 'summary.md'}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Abacus v2 Step 7 Shared Multi-Scale Slope Baseline Runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--run13b-artifacts", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rungs", type=str, default="16m,64m")
    p.add_argument("--run-sat-probe", dest="run_sat_probe", action="store_true", default=True)
    p.add_argument("--no-sat-probe", dest="run_sat_probe", action="store_false")
    p.add_argument("--sat-probe-only", action="store_true", default=False)
    p.add_argument("--report-only", action="store_true", default=False)
    p.add_argument("--merge", nargs="+", default=None, help="Run dirs (or results.json paths) to merge in --report-only mode.")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args(argv)

    if args.report_only:
        raw_merge: list[str] = []
        for item in (args.merge or [args.out_dir]):
            raw_merge.extend(s.strip() for s in item.split(",") if s.strip())
        merge_slope_runs(raw_merge, args.out_dir)
        return 0

    rungs = tuple(r.strip() for r in args.rungs.split(",") if r.strip())
    run_step7_slope(
        mode=args.mode,
        data_dir=args.data_dir,
        wiki_train=args.wiki_train,
        run13b_artifacts=args.run13b_artifacts,
        out_dir=args.out_dir,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        rungs=rungs,
        run_sat_probe=args.run_sat_probe,
        sat_probe_only=args.sat_probe_only,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
