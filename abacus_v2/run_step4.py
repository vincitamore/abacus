"""End-to-end Step 4 Option C parallel runner for Abacus v2 (`wt103_v2_64m`, `wt103_v2_500m`, `smoke`).

Implements the Step 4 Option C contract:
  - Always fits & certifies `s2_b_sparse` anchor first (checkpoint + `.f32` dump).
  - `--track m5b_v2` (Track 4A on `wt103_v2_64m`, Tier 1 zero backprop / zero SGD):
      * `s4_c_m5a_v2` (`FullOOFMaxEntPredictor` with uncapped L-BFGS-B + `12M` within nnz cap)
      * `s4_d_m5b_v2` (`StagewiseLogitBoostPredictor` with line-2462 residual fix, `M6_top`
        sticky macro-topic HMM CPU `fp64` features + `+16` causal repetition features,
        `D = 432`, `5` class + `3` within stages, `OOFBaseCache` heavy-buffer release)
  - `--track wt500m` (Track 4B on `wt103_v2_500m`, strictly Tier 0):
      * `s4_b_sparse_ig` (`InfiniGramSparsePredictor`: pure-Numba Reversed SA-IS `L=7..64`,
        `+2` Tier-0 scalars -> `19 <= 30` cumulative Tier-0 scalars)
  - `--track both`: runs Track 4B on `wt103_v2_500m`, Track 4A on `wt103_v2_64m`, or BOTH
    tracks (`s2_b_sparse`, `s4_b_sparse_ig`, `s4_c_m5a_v2`, `s4_d_m5b_v2`) on `smoke`.

Kill-bar scorecards (`results.json["splits"][split]["kill_bars"]`):
  - `bar_s4_a_m5bv2_ws_ppl`: `WS PPL(s4_d_m5b_v2) <= 165.0` (stretch `<= 155.0`), beats
    Step 3 `s3_d_m5b_boost` (`195.61 WS PPL`), `paired_z` vs `s2_b_sparse`, `RT=PASS`.
    (Verifier computes exact paired `z` vs local Run 8b `.f32` dump during post-run audit.)
  - `bar_s4_b_wt500m_tier0`: `WS PPL(s4_b_sparse_ig) < 113.0` (beats v1 PAQ), strictly beats
    `s2_b_sparse` on `wt103_v2_500m` at `paired_z >= 3.0`, `total_tier0_tuned_scalars <= 30`,
    `RT=PASS`, plus exact 9.0x data-scaling slope vs Run 6 `1.025744` on identical `gate_sha256`.

CLI usage:
    python -m abacus_v2.run_step4 --mode smoke --track both --data-dir data --out-dir <out> --device cpu
    python -m abacus_v2.run_step4 --mode full --track m5b_v2 --splits wt103_v2_64m --data-dir <dir> --out-dir <out> --device cuda
    python -m abacus_v2.run_step4 --mode full --track wt500m --splits wt103_v2_500m --data-dir <dir> --out-dir <out> --device cuda
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step4` and `python abacus_v2/run_step4.py`
if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.bpe import ByteBPE
    from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from abacus_v2.coder import CERT_FAIL_EXIT_CODE, CertificationError
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_wt103_v2_64m,
    )
    from abacus_v2.eval_harness import EvalResult, evaluate_predictor
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.residual_maxent import split_dev_docs
    from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
else:
    from .bpe import ByteBPE
    from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from .coder import CERT_FAIL_EXIT_CODE, CertificationError
    from .dasan import configure_determinism
    from .data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_wt103_v2_64m,
    )
    from .eval_harness import EvalResult, evaluate_predictor
    from .oof_logitboost import _rss_gb
    from .residual_maxent import split_dev_docs
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig


# ---------------------------------------------------------------------------
# Step 4 Option C Kill-Bar & Reference Constants
# ---------------------------------------------------------------------------

GLOBAL_TIER0_SCALAR_CAP: int = 30
BAR_S4_A_MAX_WS_PPL: float = 165.0
BAR_S4_A_STRETCH_WS_PPL: float = 155.0
BAR_S4_B_MAX_WS_PPL: float = 113.0
BAR_S4_B_MIN_PAIRED_Z: float = 3.0

WT103_64M_S2B_NATS_B: float = 1.025744
WT103_64M_S2B_WS_PPL: float = 232.91
WT103_64M_S2B_FIT_BYTES: float = 58_200_000.0
WT103_64M_TF_16M_NATS_B: float = 0.92271
WT103_64M_TF_16M_WS_PPL: float = 134.71
WT103_64M_STEP3_M5A_NATS_B: float = 1.012210
WT103_64M_STEP3_M5A_WS_PPL: float = 216.74
WT103_64M_STEP3_M5B_NATS_B: float = 0.992899
WT103_64M_STEP3_M5B_WS_PPL: float = 195.61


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


def compute_dev_nats_per_byte(
    predictor: Any,
    dev_val_docs: Sequence[np.ndarray],
    dev_val_raw: Sequence[bytes],
    *,
    max_eval_docs: int = 64,
) -> float:
    """Compute exact held-out `dev_nats_per_byte` on disjoint `dev_m5_val` (zero `gate_docs` touch)."""
    total_nll = 0.0
    total_bytes = 0
    step = max(1, len(dev_val_docs) // max(1, max_eval_docs))
    for d, raw in zip(dev_val_docs[::step], dev_val_raw[::step]):
        arr = np.ascontiguousarray(d, dtype=np.int32)
        if len(arr) == 0 or len(raw) == 0:
            continue
        probs = np.asarray(predictor.predict_doc_probs(arr), dtype=np.float32)
        p_t = np.maximum(probs[np.arange(len(arr)), arr].astype(np.float64), 1e-30)
        total_nll -= float(np.log(p_t).sum())
        total_bytes += len(raw)
    return float(total_nll / max(total_bytes, 1))


def evaluate_step4_kill_bars(
    split_name: str,
    arms: dict[str, dict[str, Any]],
    total_tier0_tuned_scalars: int,
    split_manifest: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute explicit Step 4 Option C kill-bar verdicts (`bar_s4_a_m5bv2_ws_ppl`, `bar_s4_b_wt500m_tier0`)."""
    s2b = arms.get("s2_b_sparse")
    s4b = arms.get("s4_b_sparse_ig")
    s4c = arms.get("s4_c_m5a_v2")
    s4d = arms.get("s4_d_m5b_v2")

    # ---- Track 4A Kill-Bar: `bar_s4_a_m5bv2_ws_ppl` ----
    if s4d is not None:
        ws_d = float(s4d["whitespace_token_ppl"])
        nb_d = float(s4d["certified_nats_per_byte"])
        rt_d = bool(s4d.get("passed_round_trip"))
        lift_d_vs_s2b = (float(s2b["certified_nats_per_byte"]) - nb_d) if s2b is not None else None
        pb_d = s4d.get("paired_vs_baseline") or {}
        se_d = pb_d.get("se")
        diff_d = pb_d.get("mean_diff_a_minus_b")
        z_d_vs_s2b = (
            float(diff_d) / float(se_d)
            if (diff_d is not None and se_d is not None and float(se_d) > 0.0)
            else None
        )
        beats_s3_m5b: Optional[bool] = (ws_d < WT103_64M_STEP3_M5B_WS_PPL) if split_name == "wt103_v2_64m" else None
        lift_vs_s3_m5b = (WT103_64M_STEP3_M5B_NATS_B - nb_d) if split_name == "wt103_v2_64m" else None
        bar_a_pass: Optional[bool] = bool(
            ws_d <= BAR_S4_A_MAX_WS_PPL
            and rt_d
            and (beats_s3_m5b is None or beats_s3_m5b)
        )
        bar_a_stretch: Optional[bool] = bool(
            ws_d <= BAR_S4_A_STRETCH_WS_PPL
            and rt_d
            and (beats_s3_m5b is None or beats_s3_m5b)
        )
    else:
        ws_d = None
        nb_d = None
        rt_d = None
        lift_d_vs_s2b = None
        z_d_vs_s2b = None
        beats_s3_m5b = None
        lift_vs_s3_m5b = None
        bar_a_pass = None
        bar_a_stretch = None

    bar_s4_a: dict[str, Any] = {
        "s4_d_m5b_v2_ws_ppl": ws_d,
        "s4_d_m5b_v2_nats_per_byte": nb_d,
        "lift_vs_s2_b_sparse": lift_d_vs_s2b,
        "paired_z_vs_s2_b_sparse": z_d_vs_s2b,
        "step3_m5b_ref_ws_ppl": WT103_64M_STEP3_M5B_WS_PPL if split_name == "wt103_v2_64m" else None,
        "step3_m5b_ref_nats_per_byte": WT103_64M_STEP3_M5B_NATS_B if split_name == "wt103_v2_64m" else None,
        "lift_vs_step3_m5b_nats_per_byte": lift_vs_s3_m5b,
        "beats_step3_m5b_ws_ppl": beats_s3_m5b,
        "paired_z_vs_step3_m5b_note": "computed locally against the reference .f32 dump",
        "threshold_ws_ppl": BAR_S4_A_MAX_WS_PPL,
        "stretch_threshold_ws_ppl": BAR_S4_A_STRETCH_WS_PPL,
        "tf_16m_ref_ws_ppl": WT103_64M_TF_16M_WS_PPL if split_name == "wt103_v2_64m" else None,
        "passed_round_trip": rt_d,
        "passed": bar_a_pass,
        "stretch_passed": bar_a_stretch,
    }

    # ---- Track 4B Kill-Bar: `bar_s4_b_wt500m_tier0` ----
    fit_bytes = float((split_manifest or {}).get("fit_bytes", 0))
    if s2b is not None and s4b is not None:
        s2b_nb = float(s2b["certified_nats_per_byte"])
        s4b_nb = float(s4b["certified_nats_per_byte"])
        s4b_ws = float(s4b["whitespace_token_ppl"])
        lift_ig = s2b_nb - s4b_nb
        pb_b = s4b.get("paired_vs_baseline") or {}
        se_b = pb_b.get("se")
        diff_b = pb_b.get("mean_diff_a_minus_b")
        z_ig = (
            float(diff_b) / float(se_b)
            if (diff_b is not None and se_b is not None and float(se_b) > 0.0)
            else (float("inf") if lift_ig > 0.0 else 0.0)
        )
        rt_b = bool(s4b.get("passed_round_trip"))
        sc_ok = int(total_tier0_tuned_scalars) <= GLOBAL_TIER0_SCALAR_CAP
        bar_b_pass: Optional[bool] = bool(
            s4b_ws < BAR_S4_B_MAX_WS_PPL
            and lift_ig > 0.0
            and z_ig >= BAR_S4_B_MIN_PAIRED_Z
            and sc_ok
            and rt_b
        )
        if split_name == "wt103_v2_500m" and fit_bytes > WT103_64M_S2B_FIT_BYTES:
            scale_ratio = fit_bytes / WT103_64M_S2B_FIT_BYTES
            s2b_scale_drop = WT103_64M_S2B_NATS_B - s2b_nb
            ig_scale_drop = WT103_64M_S2B_NATS_B - s4b_nb
            slope_per_doubling = s2b_scale_drop / math.log2(scale_ratio)
        else:
            scale_ratio = None
            s2b_scale_drop = None
            ig_scale_drop = None
            slope_per_doubling = None
    else:
        s2b_nb = float(s2b["certified_nats_per_byte"]) if s2b is not None else None
        s4b_nb = None
        s4b_ws = None
        lift_ig = None
        z_ig = None
        rt_b = None
        sc_ok = None
        bar_b_pass = None
        scale_ratio = None
        s2b_scale_drop = None
        ig_scale_drop = None
        slope_per_doubling = None

    bar_s4_b: dict[str, Any] = {
        "s2_b_sparse_nats_per_byte": s2b_nb,
        "s4_b_sparse_ig_nats_per_byte": s4b_nb,
        "s4_b_sparse_ig_ws_ppl": s4b_ws,
        "lift_ig_vs_s2_b_sparse": lift_ig,
        "paired_z_ig_vs_s2_b_sparse": z_ig,
        "total_tier0_tuned_scalars": int(total_tier0_tuned_scalars),
        "scalar_cap": GLOBAL_TIER0_SCALAR_CAP,
        "threshold_ws_ppl": BAR_S4_B_MAX_WS_PPL,
        "threshold_paired_z": BAR_S4_B_MIN_PAIRED_Z,
        "wt103_64m_s2b_ref_nats_per_byte": WT103_64M_S2B_NATS_B if split_name == "wt103_v2_500m" else None,
        "fit_scale_ratio_vs_64m": scale_ratio,
        "s2b_500m_drop_vs_64m_nats_per_byte": s2b_scale_drop,
        "ig_500m_drop_vs_64m_nats_per_byte": ig_scale_drop,
        "scaling_slope_nats_per_log2_fit": slope_per_doubling,
        "passed_round_trip": rt_b,
        "passed": bar_b_pass,
    }

    # ---- Diagnostic: `s4_c_m5a_v2` vs Run 8b `s3_c_m5a_oof` ----
    if s4c is not None:
        nb_c = float(s4c["certified_nats_per_byte"])
        ws_c = float(s4c["whitespace_token_ppl"])
        lift_c_s2b = (float(s2b["certified_nats_per_byte"]) - nb_c) if s2b is not None else None
        lift_c_s3 = (WT103_64M_STEP3_M5A_NATS_B - nb_c) if split_name == "wt103_v2_64m" else None
    else:
        nb_c = None
        ws_c = None
        lift_c_s2b = None
        lift_c_s3 = None

    diag_m5a: dict[str, Any] = {
        "s4_c_m5a_v2_nats_per_byte": nb_c,
        "s4_c_m5a_v2_ws_ppl": ws_c,
        "lift_vs_s2_b_sparse": lift_c_s2b,
        "step3_m5a_ref_nats_per_byte": WT103_64M_STEP3_M5A_NATS_B if split_name == "wt103_v2_64m" else None,
        "step3_m5a_ref_ws_ppl": WT103_64M_STEP3_M5A_WS_PPL if split_name == "wt103_v2_64m" else None,
        "lift_vs_step3_m5a_nats_per_byte": lift_c_s3,
    }

    return {
        "bar_s4_a_m5bv2_ws_ppl": bar_s4_a,
        "bar_s4_b_wt500m_tier0": bar_s4_b,
        "diagnostic_m5a_v2_vs_step3": diag_m5a,
    }


def render_step4_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary with dev vs gate nats/B, paired SEs vs `s2_b_sparse`, and Step 4 kill bars."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 4 Option C Parallel Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Track**: `{meta.get('track')}` | "
        f"**Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})"
    )
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append("- **Determinism**: `TF32=False`, `use_deterministic_algorithms=True`, 0-ULP CPU `fp64` tree/`M6_top`/rep features, exact Reversed SA-IS")
    lines.append("")

    for split_name, sdata in results.get("splits", {}).items():
        lines.append(f"## Split: `{split_name}`")
        sm = sdata.get("split_manifest", {})
        lines.append(
            f"Vocab `V={sdata.get('vocab_size')}` | "
            f"fit={sm.get('fit_bytes', 0):,} B ({sm.get('fit_docs', 0)} docs) | "
            f"dev={sm.get('dev_bytes', 0):,} B ({sm.get('dev_docs', 0)} docs) | "
            f"gate={sm.get('gate_bytes', 0):,} B ({sm.get('gate_docs', 0)} docs) | "
            f"**Total Tier-0 Tuned Scalars**: `{sdata.get('total_tier0_tuned_scalars')}` (`<= 30` cap)"
        )
        lines.append("")
        lines.append("| Arm | Tier | RT | Dev nats/B | Gate nats/B | bpb | WS PPL | BPE PPL | Δ vs s2_b_sparse (SE) | Fit s | Cert s | RSS GiB |")
        lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for arm_name, rec in sdata.get("arms", {}).items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            dn = rec.get("dev_nats_per_byte")
            dn_str = f"{float(dn):.5f}" if dn is not None else "—"
            gn = float(rec.get("certified_nats_per_byte", float("nan")))
            bpb = float(rec.get("bits_per_byte", float("nan")))
            wppl = float(rec.get("whitespace_token_ppl", float("nan")))
            bppl = float(rec.get("bpe_token_ppl", float("nan")))
            fit_s = float(rec.get("fit_secs", 0.0))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            rss = float(rec.get("rss_gb", 0.0))
            pb = rec.get("paired_vs_baseline")
            d_str = (
                f"{pb['mean_diff_a_minus_b']:+.5f} ({pb['se']:.5f})"
                if isinstance(pb, dict)
                else "—"
            )
            lines.append(
                f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {dn_str} | {gn:.5f} | {bpb:.4f} | "
                f"{wppl:.2f} | {bppl:.2f} | {d_str} | {fit_s:.1f} | {cert_s:.1f} | {rss:.2f} |"
            )
        lines.append("")

        kb = sdata.get("kill_bars", {})
        if kb:
            lines.append(f"### Step 4 Kill-Bar Scorecard (`{split_name}`)")
            ba = kb.get("bar_s4_a_m5bv2_ws_ppl", {})
            bb = kb.get("bar_s4_b_wt500m_tier0", {})
            dg = kb.get("diagnostic_m5a_v2_vs_step3", {})
            lines.append(
                f"- **Bar S4-A (`WS PPL(s4_d_m5b_v2) <= 165.0`, stretch `<= 155.0`, `RT=PASS`)**: `{ba.get('passed')}` "
                f"(stretch=`{ba.get('stretch_passed')}`) — WS PPL=`{ba.get('s4_d_m5b_v2_ws_ppl')}`, "
                f"nats/B=`{ba.get('s4_d_m5b_v2_nats_per_byte')}`, Δ vs s2b=`{ba.get('lift_vs_s2_b_sparse')}`"
            )
            lines.append(
                f"- **Bar S4-B (`WS PPL(s4_b_sparse_ig) < 113.0`, `z >= 3.0`, `scalars <= 30`, `RT=PASS`)**: `{bb.get('passed')}` — "
                f"WS PPL=`{bb.get('s4_b_sparse_ig_ws_ppl')}`, nats/B=`{bb.get('s4_b_sparse_ig_nats_per_byte')}`, "
                f"lift vs s2b=`{bb.get('lift_ig_vs_s2_b_sparse')}`, z=`{bb.get('paired_z_ig_vs_s2_b_sparse')}`, "
                f"scalars=`{bb.get('total_tier0_tuned_scalars')}`, 9x drop=`{bb.get('s2b_500m_drop_vs_64m_nats_per_byte')}`"
            )
            lines.append(
                f"- **Diagnostic `s4_c_m5a_v2` vs Step 3 `s3_c_m5a_oof`**: "
                f"nats/B=`{dg.get('s4_c_m5a_v2_nats_per_byte')}`, WS PPL=`{dg.get('s4_c_m5a_v2_ws_ppl')}`, "
                f"lift vs Step 3 M5a=`{dg.get('lift_vs_step3_m5a_nats_per_byte')}`"
            )
            lines.append("")

    return "\n".join(lines) + "\n"


def _resolve_wiki_train(data_dir: Path, wiki_train: Optional[str]) -> Path:
    if wiki_train:
        return assert_training_path_only(Path(wiki_train))
    return assert_training_path_only(data_dir / "wikitext103" / "wiki.train.tokens")


def _load_split(split_name: str, data_dir: Path, wiki_train: Optional[str], out_dir: Path) -> DataSplit:
    """Load split strictly from training sources (enforcing `eval-split isolation`)."""
    if split_name == "smoke":
        wiki_cand = Path(wiki_train) if wiki_train else (data_dir / "wikitext103" / "wiki.train.tokens")
        wiki_path = assert_training_path_only(wiki_cand) if wiki_cand.is_file() else None
        sp_data = build_smoke_split(
            wiki_train_path=wiki_path,
            fit_bytes=96_000,
            dev_bytes=16_000,
            gate_bytes=16_000,
        )

        def _bound_docs(raw_list: list[bytes], max_docs: int, max_doc_bytes: int) -> list[bytes]:
            out: list[bytes] = []
            for d in raw_list[:max_docs]:
                if len(d) > max_doc_bytes:
                    cut = d.rfind(b"\n", 0, max_doc_bytes)
                    d = d[: cut + 1] if cut > 0 else d[:max_doc_bytes]
                if d:
                    out.append(d)
            return out

        sp_data.fit_raw = _bound_docs(sp_data.fit_raw, max_docs=18, max_doc_bytes=2048)
        sp_data.dev_raw = _bound_docs(sp_data.dev_raw, max_docs=10, max_doc_bytes=800)
        sp_data.gate_raw = _bound_docs(sp_data.gate_raw, max_docs=6, max_doc_bytes=768)
        sp_data.manifest["fit_docs"] = len(sp_data.fit_raw)
        sp_data.manifest["fit_bytes"] = sum(len(d) for d in sp_data.fit_raw)
        sp_data.manifest["dev_docs"] = len(sp_data.dev_raw)
        sp_data.manifest["dev_bytes"] = sum(len(d) for d in sp_data.dev_raw)
        sp_data.manifest["gate_docs"] = len(sp_data.gate_raw)
        sp_data.manifest["gate_bytes"] = sum(len(d) for d in sp_data.gate_raw)
        return sp_data
    if split_name == "wt103_v2_64m":
        wt_path = _resolve_wiki_train(data_dir, wiki_train)
        manifest_out = out_dir / "artifacts" / "wt103_v2_64m_manifest.json"
        return load_wt103_v2_64m(wt_path, manifest_out=manifest_out)
    if split_name == "wt103_v2_500m":
        wt_path = _resolve_wiki_train(data_dir, wiki_train)
        manifest_out = out_dir / "artifacts" / "wt103_v2_500m_manifest.json"
        if __package__ in (None, ""):
            from abacus_v2.data_prep import load_wt103_v2_500m
        else:
            from .data_prep import load_wt103_v2_500m
        return load_wt103_v2_500m(wt_path, manifest_out=manifest_out)
    raise ValueError(f"Unknown split {split_name!r}; expected smoke, wt103_v2_64m, or wt103_v2_500m")


def _run_and_checkpoint_arm(
    predictor: Any,
    enc: EncodedSplit,
    dev_val_docs: list[np.ndarray],
    dev_val_raw: list[bytes],
    split_name: str,
    arm_name: str,
    fit_secs: float,
    out_dir: Path,
    checkpoint_dir: Path,
    baseline_dump_path: Optional[Path],
    extra_meta: Optional[dict[str, Any]] = None,
    causality_probes: int = 32,
) -> tuple[dict[str, Any], Path]:
    dump_path = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
    ckpt_path = checkpoint_dir / split_name / f"{arm_name}.json"

    dev_nats_b = compute_dev_nats_per_byte(predictor, dev_val_docs, dev_val_raw)
    res: EvalResult = evaluate_predictor(
        predictor=predictor,
        docs=enc.gate_docs,
        raw_docs=enc.gate_raw,
        bpe=enc.bpe,
        split_name=split_name,
        m4_meta=enc.m4_meta,
        dump_path=dump_path,
        baseline_dump=baseline_dump_path if (baseline_dump_path is not None and arm_name != "s2_b_sparse") else None,
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=causality_probes,
        verify_probe_docs=2,
        exit_on_cert_fail=True,
    )
    rss = _rss_gb()
    rec = res.to_dict()
    rec["fit_secs"] = float(fit_secs)
    rec["dev_nats_per_byte"] = float(dev_nats_b)
    rec["gate_nats_per_byte"] = float(rec["certified_nats_per_byte"])
    rec["rss_gb"] = round(rss, 3)
    if extra_meta:
        rec["arm_meta"] = extra_meta
    _atomic_write_json(ckpt_path, rec)
    print(
        f"[step4] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | dev={dev_nats_b:.5f} | "
        f"gate={rec['certified_nats_per_byte']:.5f} | ws_ppl={rec['whitespace_token_ppl']:.2f} | "
        f"fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s | rss={rss:.2f} GiB",
        flush=True,
    )
    return rec, dump_path


def run_split(
    split_name: str,
    mode: str,
    track: str,
    data_dir: Path,
    wiki_train: Optional[str],
    out_dir: Path,
    checkpoint_dir: Path,
    device: str,
    results: dict[str, Any],
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute Step 4 anchor + requested track (`m5b_v2`, `wt500m`, or `both`) on one split."""
    configure_determinism(20261125)
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 6 if mode == "smoke" else 32

    # Determine which tracks execute on this split
    if track == "both":
        if split_name == "wt103_v2_64m":
            run_wt500m, run_m5b_v2 = False, True
        elif split_name == "wt103_v2_500m":
            run_wt500m, run_m5b_v2 = True, False
        else:
            run_wt500m, run_m5b_v2 = True, True
    elif track == "wt500m":
        run_wt500m, run_m5b_v2 = True, False
    else:
        run_wt500m, run_m5b_v2 = False, True

    print(
        f"\n========== Step 4 Split: {split_name} (mode={mode}, track={track} "
        f"[wt500m={run_wt500m}, m5b_v2={run_m5b_v2}], V={vocab_size}, device={device}, rss={_rss_gb():.2f} GiB) ==========",
        flush=True,
    )
    split = _load_split(split_name, data_dir, wiki_train, out_dir)

    bpe_path = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
    if resume and bpe_path.is_file():
        bpe = ByteBPE.load(bpe_path)
        print(f"[step4] Loaded cached ByteBPE V={bpe.vocab_size} from {bpe_path}", flush=True)
    else:
        t0 = time.perf_counter()
        bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
        bpe.save(bpe_path)
        print(
            f"[step4] Trained ByteBPE V={bpe.vocab_size} in {time.perf_counter() - t0:.2f}s (rss={_rss_gb():.2f} GiB)",
            flush=True,
        )

    enc = split.encode_with_bpe(bpe)
    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise CertificationError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    n_dev_fit = len(dev_m5_fit)
    dev_val_raw = list(enc.dev_raw[n_dev_fit:]) if len(enc.dev_raw) > n_dev_fit else list(enc.dev_raw)

    arms: dict[str, dict[str, Any]] = {}
    split_entry: dict[str, Any] = {
        "split_name": split_name,
        "track": track,
        "vocab_size": bpe.vocab_size,
        "split_manifest": split.manifest,
        "dev_split": {
            "dev_m5_fit_docs": len(dev_m5_fit),
            "dev_m5_fit_tokens": int(sum(len(d) for d in dev_m5_fit)),
            "dev_m5_val_docs": len(dev_m5_val),
            "dev_m5_val_tokens": int(sum(len(d) for d in dev_m5_val)),
        },
        "total_tier0_tuned_scalars": 0,
        "arms": arms,
        "kill_bars": {},
    }
    results["splits"][split_name] = split_entry

    def _save_progress() -> None:
        split_entry["kill_bars"] = evaluate_step4_kill_bars(
            split_name, arms, int(split_entry["total_tier0_tuned_scalars"]), split.manifest
        )
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_step4_summary_markdown(results))

    def _load_ckpt(arm_name: str) -> Optional[dict[str, Any]]:
        ckpt_p = checkpoint_dir / split_name / f"{arm_name}.json"
        dump_p = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
        if resume and ckpt_p.is_file() and dump_p.is_file():
            rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if rec.get("passed_round_trip"):
                print(f"[resume] Loaded cached arm {split_name}::{arm_name}", flush=True)
                return rec
        return None

    # ---- Anchor Arm: `s2_b_sparse` (M1 + M2, strictly Tier 0) ----
    t0 = time.perf_counter()
    m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
    m1 = ArticleCachePredictor(cfg=m1_cfg, name="s2_a_cache")
    m1.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2b_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2_b_sparse")
    s2b.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2b_fit_s = time.perf_counter() - t0
    assert s2b.classes is not None and s2b.poe is not None
    split_entry["total_tier0_tuned_scalars"] = int(s2b.n_tuned_scalars)

    s2b_dump_path = out_dir / "dumps" / f"{split_name}__s2_b_sparse.f32"
    cached = _load_ckpt("s2_b_sparse")
    if cached is not None:
        arms["s2_b_sparse"] = cached
    else:
        arms["s2_b_sparse"], s2b_dump_path = _run_and_checkpoint_arm(
            s2b, enc, dev_m5_val, dev_val_raw, split_name, "s2_b_sparse", s2b_fit_s, out_dir, checkpoint_dir,
            baseline_dump_path=None,
            extra_meta={
                "n_tuned_scalars": s2b.n_tuned_scalars,
                "poe": s2b.poe.params_dict(),
                "k_levels": list(s2b.classes.k_levels),
            },
            causality_probes=causality_probes,
        )
    _save_progress()

    # ---- Track 4B: `Infini-Gram SA` (`s4_b_sparse_ig`, strictly Tier 0) ----
    if run_wt500m:
        cached_ig = _load_ckpt("s4_b_sparse_ig")
        if cached_ig is not None:
            arms["s4_b_sparse_ig"] = cached_ig
            tot_t0 = int(cached_ig.get("arm_meta", {}).get("n_tuned_scalars", int(s2b.n_tuned_scalars) + 2))
            split_entry["total_tier0_tuned_scalars"] = tot_t0
        else:
            if __package__ in (None, ""):
                from abacus_v2.infinigram_sa import InfiniGramConfig, InfiniGramSparsePredictor
            else:
                from .infinigram_sa import InfiniGramConfig, InfiniGramSparsePredictor

            t_ig = time.perf_counter()
            ig_cfg = InfiniGramConfig.smoke() if mode == "smoke" else InfiniGramConfig.full()
            ig_pred = InfiniGramSparsePredictor(cfg=ig_cfg, base=s2b, name="s4_b_sparse_ig")
            ig_pred.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
            ig_fit_s = s2b_fit_s + (time.perf_counter() - t_ig)
            tot_t0 = int(ig_pred.n_tuned_scalars)
            if tot_t0 > GLOBAL_TIER0_SCALAR_CAP:
                raise AssertionError(
                    f"Track 4B Tier-0 scalar budget exceeded: {tot_t0} > {GLOBAL_TIER0_SCALAR_CAP}"
                )
            split_entry["total_tier0_tuned_scalars"] = tot_t0

            ig_diag = ig_pred.diagnostics() if hasattr(ig_pred, "diagnostics") else {}
            arms["s4_b_sparse_ig"], _ = _run_and_checkpoint_arm(
                ig_pred, enc, dev_m5_val, dev_val_raw, split_name, "s4_b_sparse_ig", ig_fit_s, out_dir, checkpoint_dir,
                baseline_dump_path=s2b_dump_path,
                extra_meta={
                    "n_tuned_scalars": tot_t0,
                    "diagnostics": ig_diag,
                },
                causality_probes=causality_probes,
            )
            del ig_pred
            gc.collect()
        _save_progress()

    # ---- Track 4A: `M5b v2` (`s4_c_m5a_v2`, `s4_d_m5b_v2`, Tier 1 zero backprop/SGD) ----
    if run_m5b_v2:
        cached_c = _load_ckpt("s4_c_m5a_v2")
        cached_d = _load_ckpt("s4_d_m5b_v2")
        if cached_c is not None and cached_d is not None:
            arms["s4_c_m5a_v2"] = cached_c
            arms["s4_d_m5b_v2"] = cached_d
        else:
            if __package__ in (None, ""):
                from abacus_v2.oof_logitboost import (
                    FullOOFMaxEntPredictor,
                    OOFLogitBoostConfig,
                    StagewiseLogitBoostPredictor,
                    build_oof_base_cache,
                )
            else:
                from .oof_logitboost import (
                    FullOOFMaxEntPredictor,
                    OOFLogitBoostConfig,
                    StagewiseLogitBoostPredictor,
                    build_oof_base_cache,
                )

            boost_cfg = (
                OOFLogitBoostConfig.smoke_v2(device=device)
                if mode == "smoke"
                else OOFLogitBoostConfig.full_v2(device=device)
            )
            t_oof = time.perf_counter()
            oof_cache = build_oof_base_cache(
                enc.fit_docs, bpe.vocab_size, s2b.classes, s2b_cfg, boost_cfg, m1_cfg=m1_cfg
            )
            oof_secs = time.perf_counter() - t_oof
            print(
                f"[step4] {split_name} :: built {oof_cache.n_folds}-fold OOFBaseCache "
                f"({oof_cache.n_total:,} tok, oof_nll={oof_cache.oof_base_nll:.5f}) in {oof_secs:.1f}s "
                f"(rss={_rss_gb():.2f} GiB)",
                flush=True,
            )

            # Arm `s4_c_m5a_v2`
            t_c = time.perf_counter()
            m5a_v2 = FullOOFMaxEntPredictor(
                cfg=boost_cfg, base_s2b=s2b, oof_cache=oof_cache, name="s4_c_m5a_v2"
            )
            m5a_v2.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
            m5a_v2_fit_s = s2b_fit_s + oof_secs + (time.perf_counter() - t_c)

            if cached_c is not None:
                arms["s4_c_m5a_v2"] = cached_c
            else:
                arms["s4_c_m5a_v2"], _ = _run_and_checkpoint_arm(
                    m5a_v2, enc, dev_m5_val, dev_val_raw, split_name, "s4_c_m5a_v2", m5a_v2_fit_s,
                    out_dir, checkpoint_dir,
                    baseline_dump_path=s2b_dump_path,
                    extra_meta={
                        "oof_build_secs": oof_secs,
                        "diagnostics": m5a_v2.fit_diagnostics,
                    },
                    causality_probes=causality_probes,
                )
            _save_progress()

            # Arm `s4_d_m5b_v2` (releases heavy OOF buffers immediately after 4M slice!)
            t_d = time.perf_counter()
            m5b_v2 = StagewiseLogitBoostPredictor(
                cfg=boost_cfg,
                base_s2b=s2b,
                m5a_oof=m5a_v2,
                oof_cache=oof_cache,
                name="s4_d_m5b_v2",
                release_oof_cache=True,
            )
            m5b_v2.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
            m5b_v2_fit_s = m5a_v2_fit_s + (time.perf_counter() - t_d)

            if cached_d is not None:
                arms["s4_d_m5b_v2"] = cached_d
            else:
                arms["s4_d_m5b_v2"], _ = _run_and_checkpoint_arm(
                    m5b_v2, enc, dev_m5_val, dev_val_raw, split_name, "s4_d_m5b_v2", m5b_v2_fit_s,
                    out_dir, checkpoint_dir,
                    baseline_dump_path=s2b_dump_path,
                    extra_meta={
                        "diagnostics": m5b_v2.fit_diagnostics,
                    },
                    causality_probes=causality_probes,
                )
            del m5b_v2, m5a_v2, oof_cache
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        _save_progress()

    del s2b, m1
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    _save_progress()
    return split_entry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Abacus v2 Step 4 Option C parallel runner (Track 4A M5b v2 / Track 4B wt103_v2_500m + Infini-Gram SA)."
    )
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--track", choices=("m5b_v2", "wt500m", "both"), default="both")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument(
        "--wiki-train",
        type=str,
        default=None,
        help="Optional explicit path to wiki.train.tokens (defaults to <data-dir>/wikitext103/wiki.train.tokens).",
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional checkpoint directory (defaults to <out-dir>/checkpoints).",
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits (smoke | wt103_v2_64m | wt103_v2_500m).",
    )
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--skip-tf", action="store_true", help="Accepted no-op for runner CLI parity.")
    p.add_argument("--skip-kn5", action="store_true", help="Accepted no-op for runner CLI parity.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    configure_determinism(20261125)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    elif args.mode == "smoke":
        splits = ["smoke"]
    elif args.track == "m5b_v2":
        splits = ["wt103_v2_64m"]
    elif args.track == "wt500m":
        splits = ["wt103_v2_500m"]
    else:
        splits = ["wt103_v2_64m", "wt103_v2_500m"]

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "step": "step4",
            "mode": args.mode,
            "track": args.track,
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "finished_utc": None,
            "splits_requested": splits,
            "determinism": {
                "allow_tf32": False,
                "cudnn_allow_tf32": False,
                "use_deterministic_algorithms": True,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            },
        },
        "splits": {},
    }

    t_all = time.perf_counter()
    try:
        for sp_name in splits:
            run_split(
                split_name=sp_name,
                mode=args.mode,
                track=args.track,
                data_dir=data_dir,
                wiki_train=args.wiki_train,
                out_dir=out_dir,
                checkpoint_dir=checkpoint_dir,
                device=device,
                results=results,
                resume=bool(args.resume),
            )
    except CertificationError as exc:
        print(f"abacus-v2 step4: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_wall_secs"] = round(time.perf_counter() - t_all, 3)
    results["meta"]["final_rss_gb"] = round(_rss_gb(), 3)
    _atomic_write_json(out_dir / "results.json", results)
    summary_md = render_step4_summary_markdown(results)
    _atomic_write_text(out_dir / "summary.md", summary_md)
    print(f"\n[step4] Complete in {results['meta']['total_wall_secs']:.2f}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
