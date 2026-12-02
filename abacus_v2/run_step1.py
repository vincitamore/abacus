"""End-to-end Step 0 + Step 1 experiment runner for Abacus v2 (local smoke & GPU full).

Runs and certifies (fail-closed exit 70 on any byte mismatch):
  Step 0:
    - Deterministic Lossless Byte-Level BPE (V=16,384 full / V=512 smoke, fit_docs ONLY)
    - Exact Collision-Free BPE Suffix-Array Modified Kneser-Ney 5-gram (`kn5`, Tier 0)
    - Matched-data 16M Causal Transformer control (`tf_16m`, baseline_nn)
  Step 1 (`DA-SAN`):
    - Shared Layer 0 (multi-order SPPMI-SVD + balanced spectral binary tree)
    - `attention_on=True` for L = 1, 2, 3 (full) / L = 1, 2 (smoke)
    - `attention_on=False` (EMA/lags-only ablation) at L = 2 (full & smoke)
    - Side-by-side on IDENTICAL frozen z^(L):
        * Arm 1A (Strictly Tier 0): Ridge + pooled 1D PAVA (`standalone` & `blended` w/ kn5)
        * Arm 1B (Tier 1): Exact damped Newton-IRLS (`standalone` & `blended` w/ kn5)
    - Explicit evaluation of all 3 decoupled kill bars:
        (a) Class-change gate: M4-64MB DA-SAN-1A excess <= 0.229 AND beats KN-5 by >= 0.06
        (b) Depth-stacking gate: L=2 beats L=1 by >= 0.025 nats/byte
        (c) Bilinear-attention ablation: heads ON beats EMA/lags-only by >= 0.015 nats/byte

CLI usage:
    python -m abacus_v2.run_step1 --mode smoke --data-dir data --out-dir <out> --device cpu
    python -m abacus_v2.run_step1 --mode full  --data-dir data --out-dir results/out --device cuda
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step1` and `python abacus_v2/run_step1.py`
if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.baseline_tf import BaselineTransformer, TransformerConfig
    from abacus_v2.bpe import ByteBPE
    from abacus_v2.coder import CERT_FAIL_EXIT_CODE, CertificationError
    from abacus_v2.dasan import (
        DASANBackbone,
        DASANConfig,
        DASANPredictor,
        TreeReadoutTier0,
        TreeReadoutTier1,
        _collect_shifted_features_and_targets,
        build_presorted_features_direct,
        configure_determinism,
    )
    from abacus_v2.data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_m4_split,
        load_wt103_v2_64m,
    )
    from abacus_v2.eval_harness import (
        EvalResult,
        evaluate_predictor,
        paired_block_se,
    )
    from abacus_v2.kn5 import KN5Predictor
else:
    from .baseline_tf import BaselineTransformer, TransformerConfig
    from .bpe import ByteBPE
    from .coder import CERT_FAIL_EXIT_CODE, CertificationError
    from .dasan import (
        DASANBackbone,
        DASANConfig,
        DASANPredictor,
        TreeReadoutTier0,
        TreeReadoutTier1,
        _collect_shifted_features_and_targets,
        build_presorted_features_direct,
        configure_determinism,
    )
    from .data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_m4_split,
        load_wt103_v2_64m,
    )
    from .eval_harness import (
        EvalResult,
        evaluate_predictor,
        paired_block_se,
    )
    from .kn5 import KN5Predictor


# ---------------------------------------------------------------------------
# Kill-Bar Thresholds
# ---------------------------------------------------------------------------

PAQ_M4_64M_EXCESS: float = 0.329
PAQ_M4_ASYMPTOTE: float = 0.265
KILL_BAR_A_MAX_EXCESS: float = 0.229
KILL_BAR_A_MIN_MARGIN_VS_KN5: float = 0.060
KILL_BAR_B_MIN_DEPTH_GAIN: float = 0.025
KILL_BAR_C_MIN_ATTN_GAIN: float = 0.015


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


def _primary_metric(arm_rec: dict[str, Any]) -> float:
    """Return canonical M4 prompt-masked excess if present, else certified_nats_per_byte."""
    m4 = arm_rec.get("m4_excess")
    if isinstance(m4, dict) and "excess_nats_per_byte" in m4:
        return float(m4["excess_nats_per_byte"])
    return float(arm_rec["certified_nats_per_byte"])


def evaluate_kill_bars(split_name: str, arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute explicit verdicts for all 3 decoupled kill bars."""
    is_m4 = split_name.startswith("m4-")
    metric_name = "m4_excess_nats_per_byte" if is_m4 else "certified_nats_per_byte"

    kn5_val = _primary_metric(arms["kn5"]) if "kn5" in arms else None

    # Find best Tier-0 (1A) depth across L=1,2,3 (both standalone and blended)
    def _best_arm(pattern_list: list[str]) -> tuple[Optional[str], Optional[float]]:
        best_k: Optional[str] = None
        best_v: Optional[float] = None
        for k in pattern_list:
            if k in arms:
                v = _primary_metric(arms[k])
                if best_v is None or v < best_v:
                    best_v = v
                    best_k = k
        return best_k, best_v

    best_1a_blend_k, best_1a_blend_v = _best_arm(
        [f"dasan_L{L}_attn1_1a_blended" for L in (1, 2, 3)]
    )
    best_1a_stand_k, best_1a_stand_v = _best_arm(
        [f"dasan_L{L}_attn1_1a_standalone" for L in (1, 2, 3)]
    )
    best_1b_blend_k, best_1b_blend_v = _best_arm(
        [f"dasan_L{L}_attn1_1b_blended" for L in (1, 2, 3)]
    )
    best_1b_stand_k, best_1b_stand_v = _best_arm(
        [f"dasan_L{L}_attn1_1b_standalone" for L in (1, 2, 3)]
    )

    # Bar (a): Class-change gate (official bar on m4-64m; diagnostic on other splits)
    bar_a: dict[str, Any] = {
        "metric": metric_name,
        "best_1a_blended_arm": best_1a_blend_k,
        "best_1a_blended_val": best_1a_blend_v,
        "best_1a_standalone_arm": best_1a_stand_k,
        "best_1a_standalone_val": best_1a_stand_v,
        "best_1b_blended_arm": best_1b_blend_k,
        "best_1b_blended_val": best_1b_blend_v,
        "best_1b_standalone_arm": best_1b_stand_k,
        "best_1b_standalone_val": best_1b_stand_v,
        "kn5_val": kn5_val,
    }
    if best_1a_blend_v is not None and kn5_val is not None:
        margin_blend_vs_kn5 = kn5_val - best_1a_blend_v
        margin_stand_vs_kn5 = (kn5_val - best_1a_stand_v) if best_1a_stand_v is not None else None
        bar_a["margin_1a_blended_vs_kn5"] = margin_blend_vs_kn5
        bar_a["margin_1a_standalone_vs_kn5"] = margin_stand_vs_kn5
        if is_m4:
            beats_paq_floor = best_1a_blend_v <= KILL_BAR_A_MAX_EXCESS
            beats_kn5_bar = margin_blend_vs_kn5 >= KILL_BAR_A_MIN_MARGIN_VS_KN5
            bar_a["beats_paq_bar_0.229"] = beats_paq_floor
            bar_a["beats_kn5_by_0.06"] = beats_kn5_bar
            bar_a["passed"] = bool(beats_paq_floor and beats_kn5_bar)
        else:
            bar_a["beats_kn5_by_0.06"] = margin_blend_vs_kn5 >= KILL_BAR_A_MIN_MARGIN_VS_KN5
            bar_a["passed"] = bool(margin_blend_vs_kn5 >= KILL_BAR_A_MIN_MARGIN_VS_KN5)
    else:
        bar_a["passed"] = None

    # Bar (b): Depth-stacking gate (L2 beats L1 by >= 0.025 nats/byte)
    depth_deltas: dict[str, Any] = {}
    for variant in ("1a_standalone", "1a_blended", "1b_standalone", "1b_blended"):
        k1 = f"dasan_L1_attn1_{variant}"
        k2 = f"dasan_L2_attn1_{variant}"
        k3 = f"dasan_L3_attn1_{variant}"
        if k1 in arms and k2 in arms:
            d12 = _primary_metric(arms[k1]) - _primary_metric(arms[k2])
            rec: dict[str, Any] = {
                "L1": _primary_metric(arms[k1]),
                "L2": _primary_metric(arms[k2]),
                "gain_L1_to_L2": d12,
                "passed_0.025": bool(d12 >= KILL_BAR_B_MIN_DEPTH_GAIN),
            }
            if k3 in arms:
                rec["L3"] = _primary_metric(arms[k3])
                rec["gain_L2_to_L3"] = _primary_metric(arms[k2]) - _primary_metric(arms[k3])
                rec["gain_L1_to_L3"] = _primary_metric(arms[k1]) - _primary_metric(arms[k3])
            depth_deltas[variant] = rec

    bar_b_passed = None
    if "1a_standalone" in depth_deltas:
        bar_b_passed = bool(
            depth_deltas["1a_standalone"]["passed_0.025"]
            or depth_deltas.get("1a_blended", {}).get("passed_0.025", False)
        )
    bar_b = {
        "metric": metric_name,
        "threshold": KILL_BAR_B_MIN_DEPTH_GAIN,
        "variants": depth_deltas,
        "passed": bar_b_passed,
    }

    # Bar (c): Bilinear-attention ablation gate (attn1 beats attn0 by >= 0.015 nats/byte)
    attn_deltas: dict[str, Any] = {}
    for L in (2, 1, 3):
        for variant in ("1a_standalone", "1a_blended", "1b_standalone", "1b_blended"):
            k_on = f"dasan_L{L}_attn1_{variant}"
            k_off = f"dasan_L{L}_attn0_{variant}"
            if k_on in arms and k_off in arms:
                gain = _primary_metric(arms[k_off]) - _primary_metric(arms[k_on])
                attn_deltas[f"L{L}_{variant}"] = {
                    "attn_on": _primary_metric(arms[k_on]),
                    "attn_off": _primary_metric(arms[k_off]),
                    "gain_attn_on": gain,
                    "passed_0.015": bool(gain >= KILL_BAR_C_MIN_ATTN_GAIN),
                }
    bar_c_passed = None
    if attn_deltas:
        t0_keys = [k for k in attn_deltas if "1a_" in k]
        if t0_keys:
            bar_c_passed = any(attn_deltas[k]["passed_0.015"] for k in t0_keys)
    bar_c = {
        "metric": metric_name,
        "threshold": KILL_BAR_C_MIN_ATTN_GAIN,
        "variants": attn_deltas,
        "passed": bar_c_passed,
    }

    # Tier 0 vs Tier 1 side-by-side deltas on identical frozen z^(L)
    tier_deltas: dict[str, Any] = {}
    for L in (1, 2, 3):
        for suffix in ("standalone", "blended"):
            k0 = f"dasan_L{L}_attn1_1a_{suffix}"
            k1 = f"dasan_L{L}_attn1_1b_{suffix}"
            if k0 in arms and k1 in arms:
                v0 = _primary_metric(arms[k0])
                v1 = _primary_metric(arms[k1])
                tier_deltas[f"L{L}_{suffix}"] = {
                    "tier0_1a": v0,
                    "tier1_1b": v1,
                    "tier1_gain_over_tier0": v0 - v1,
                }

    return {
        "bar_a_class_change": bar_a,
        "bar_b_depth_stacking": bar_b,
        "bar_c_attention_ablation": bar_c,
        "tier0_vs_tier1_deltas": tier_deltas,
    }


def render_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary tables + explicit kill-bar scorecards."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 0 + Step 1 (`DA-SAN`) Experiment Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})")
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append(f"- **Determinism**: `TF32=False`, `use_deterministic_algorithms=True`, `fp32` inference")
    lines.append("")

    for split_name, sdata in results.get("splits", {}).items():
        lines.append(f"## Split: `{split_name}`")
        sm = sdata.get("split_manifest", {})
        lines.append(
            f"Vocab `V={sdata.get('vocab_size')}` | "
            f"fit={sm.get('fit_bytes', 0):,} B ({sm.get('fit_docs', 0)} docs) | "
            f"dev={sm.get('dev_bytes', 0):,} B ({sm.get('dev_docs', 0)} docs) | "
            f"gate={sm.get('gate_bytes', 0):,} B ({sm.get('gate_docs', 0)} docs)"
        )
        lines.append("")
        is_m4 = split_name.startswith("m4-")
        if is_m4:
            lines.append("| Arm | Tier | RT | Cert nats/B | bpb | BPE PPL | M4 Excess (SE) | Δ vs KN-5 (SE) | Fit s | Cert s |")
            lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append("| Arm | Tier | RT | Cert nats/B | bpb | WS PPL | BPE PPL | Δ vs KN-5 (SE) | Fit s | Cert s |")
            lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|")

        arms = sdata.get("arms", {})
        for arm_name, rec in arms.items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            cn = float(rec.get("certified_nats_per_byte", float("nan")))
            bpb = float(rec.get("bits_per_byte", float("nan")))
            bppl = float(rec.get("bpe_token_ppl", float("nan")))
            wppl = float(rec.get("whitespace_token_ppl", float("nan")))
            fit_s = float(rec.get("fit_secs", 0.0))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))

            p_kn5 = rec.get("paired_vs_baseline")
            if isinstance(p_kn5, dict):
                d_str = f"{p_kn5['mean_diff_a_minus_b']:+.4f} ({p_kn5['se']:.4f})"
            else:
                d_str = "—"

            if is_m4:
                m4 = rec.get("m4_excess") or {}
                ex = m4.get("excess_nats_per_byte")
                ex_se = m4.get("excess_se")
                ex_str = f"{ex:.5f} ({ex_se:.5f})" if ex is not None else "—"
                lines.append(
                    f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {cn:.5f} | {bpb:.4f} | "
                    f"{bppl:.2f} | {ex_str} | {d_str} | {fit_s:.1f} | {cert_s:.1f} |"
                )
            else:
                lines.append(
                    f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {cn:.5f} | {bpb:.4f} | "
                    f"{wppl:.2f} | {bppl:.2f} | {d_str} | {fit_s:.1f} | {cert_s:.1f} |"
                )
        lines.append("")

        kb = sdata.get("kill_bars", {})
        if kb:
            lines.append(f"### Kill-Bar Scorecard (`{split_name}`)")
            ba = kb.get("bar_a_class_change", {})
            bb = kb.get("bar_b_depth_stacking", {})
            bc = kb.get("bar_c_attention_ablation", {})
            lines.append(
                f"- **Bar (a) Class-Change (`<= 0.229` & `>= 0.06` over KN-5)**: "
                f"`{ba.get('passed')}` — best 1A blended `{ba.get('best_1a_blended_arm')}` = `{ba.get('best_1a_blended_val')}`, "
                f"margin vs KN-5 = `{ba.get('margin_1a_blended_vs_kn5')}`"
            )
            lines.append(f"- **Bar (b) Depth Stacking (`L2 - L1 >= 0.025`)**: `{bb.get('passed')}`")
            for vname, vd in (bb.get("variants") or {}).items():
                lines.append(
                    f"  - `{vname}`: L1={vd['L1']:.5f}, L2={vd['L2']:.5f}, "
                    f"gain={vd['gain_L1_to_L2']:+.5f} (pass={vd['passed_0.025']})"
                )
            lines.append(f"- **Bar (c) Bilinear Attention Ablation (`ON - OFF >= 0.015`)**: `{bc.get('passed')}`")
            for vname, vd in (bc.get("variants") or {}).items():
                lines.append(
                    f"  - `{vname}`: ON={vd['attn_on']:.5f}, OFF={vd['attn_off']:.5f}, "
                    f"gain={vd['gain_attn_on']:+.5f} (pass={vd['passed_0.015']})"
                )
            td = kb.get("tier0_vs_tier1_deltas") or {}
            if td:
                lines.append("- **Tier 0 (1A) vs Tier 1 (1B) on Identical Frozen `z^(L)`**:")
                for k, v in td.items():
                    lines.append(
                        f"  - `{k}`: 1A={v['tier0_1a']:.5f}, 1B={v['tier1_1b']:.5f}, "
                        f"Tier1 gain={v['tier1_gain_over_tier0']:+.5f}"
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


def _load_split(split_name: str, data_dir: Path, out_dir: Path, mode: str) -> DataSplit:
    """Load requested split strictly from training/M4 sources (enforcing eval-split isolation)."""
    if split_name == "smoke":
        wiki_cand = data_dir / "wikitext103" / "wiki.train.tokens"
        wiki_path = wiki_cand if wiki_cand.is_file() else None
        sp = build_smoke_split(
            wiki_train_path=wiki_path,
            fit_bytes=96_000,
            dev_bytes=16_000,
            gate_bytes=16_000,
        )
        # Keep smoke docs bounded in length (~300 tokens/doc) so parallel step-by-step
        # round-trip certification across all 14 arms completes cleanly in < 30s on CPU!
        def _bound_docs(raw_list: list[bytes], max_docs: int, max_doc_bytes: int) -> list[bytes]:
            out: list[bytes] = []
            for d in raw_list[:max_docs]:
                if len(d) > max_doc_bytes:
                    cut = d.rfind(b"\n", 0, max_doc_bytes)
                    d = d[: cut + 1] if cut > 0 else d[:max_doc_bytes]
                if d:
                    out.append(d)
            return out

        sp.fit_raw = _bound_docs(sp.fit_raw, max_docs=24, max_doc_bytes=2048)
        sp.dev_raw = _bound_docs(sp.dev_raw, max_docs=8, max_doc_bytes=1200)
        sp.gate_raw = _bound_docs(sp.gate_raw, max_docs=8, max_doc_bytes=1024)
        sp.manifest["fit_docs"] = len(sp.fit_raw)
        sp.manifest["fit_bytes"] = sum(len(d) for d in sp.fit_raw)
        sp.manifest["dev_docs"] = len(sp.dev_raw)
        sp.manifest["dev_bytes"] = sum(len(d) for d in sp.dev_raw)
        sp.manifest["gate_docs"] = len(sp.gate_raw)
        sp.manifest["gate_bytes"] = sum(len(d) for d in sp.gate_raw)
        return sp
    if split_name == "m4-16m":
        m4_path = assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz")
        return load_m4_split(m4_path, size="16m")
    if split_name == "m4-64m":
        m4_path = assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz")
        return load_m4_split(m4_path, size="64m")
    if split_name == "wt103_v2_64m":
        wt_path = assert_training_path_only(data_dir / "wikitext103" / "wiki.train.tokens")
        manifest_out = out_dir / "artifacts" / "wt103_v2_64m_manifest.json"
        return load_wt103_v2_64m(wt_path, manifest_out=manifest_out)
    raise ValueError(f"Unknown split {split_name!r}; expected smoke, m4-16m, m4-64m, or wt103_v2_64m")


def _run_and_checkpoint_arm(
    predictor: Any,
    enc: EncodedSplit,
    split_name: str,
    arm_name: str,
    fit_secs: float,
    out_dir: Path,
    kn5_dump_path: Optional[Path],
    tf_dump_path: Optional[Path],
    extra_meta: Optional[dict[str, Any]] = None,
    causality_probes: int = 32,
) -> tuple[dict[str, Any], Path]:
    """Certify predictor via eval_harness (fail-closed exit 70) and atomically checkpoint."""
    dump_path = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
    ckpt_path = out_dir / "checkpoints" / split_name / f"{arm_name}.json"

    res: EvalResult = evaluate_predictor(
        predictor=predictor,
        docs=enc.gate_docs,
        raw_docs=enc.gate_raw,
        bpe=enc.bpe,
        split_name=split_name,
        m4_meta=enc.m4_meta,
        dump_path=dump_path,
        baseline_dump=kn5_dump_path if (kn5_dump_path is not None and arm_name != "kn5") else None,
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=causality_probes,
        verify_probe_docs=2,
        exit_on_cert_fail=True,
    )
    rec = res.to_dict()
    rec["fit_secs"] = float(fit_secs)
    if extra_meta:
        rec["arm_meta"] = extra_meta

    # Also compute paired SE vs tf_16m if available
    if tf_dump_path is not None and tf_dump_path.is_file() and arm_name != "tf_16m":
        tf_arr = np.fromfile(tf_dump_path, dtype="<f4")
        cur_arr = np.fromfile(dump_path, dtype="<f4")
        doc_bounds = np.concatenate([[0], np.cumsum([len(r) for r in enc.gate_raw], dtype=np.int64)])
        rec["paired_vs_tf_16m"] = paired_block_se(
            tf_arr,
            cur_arr,
            block_boundaries=doc_bounds if len(enc.gate_raw) >= 8 else None,
        )

    _atomic_write_json(ckpt_path, rec)
    metric_tag = (
        f"excess={rec['m4_excess']['excess_nats_per_byte']:.5f}"
        if rec.get("m4_excess")
        else f"nats/B={rec['certified_nats_per_byte']:.5f}"
    )
    print(
        f"[step1] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | {metric_tag} | "
        f"bpb={rec['bits_per_byte']:.4f} | fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s",
        flush=True,
    )
    return rec, dump_path


def run_split(
    split_name: str,
    mode: str,
    data_dir: Path,
    out_dir: Path,
    device: str,
    results: dict[str, Any],
    *,
    skip_tf: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute Step 0 + Step 1 sweep on one split with per-arm checkpointing."""
    configure_determinism(20261123)
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 8 if mode == "smoke" else 32

    print(f"\n========== Split: {split_name} (mode={mode}, V={vocab_size}, device={device}) ==========", flush=True)
    split = _load_split(split_name, data_dir, out_dir, mode)

    # 1. Deterministic lossless BPE trained strictly on fit_raw ONLY
    bpe_path = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
    if resume and bpe_path.is_file():
        bpe = ByteBPE.load(bpe_path)
        print(f"[step0] Loaded cached ByteBPE V={bpe.vocab_size} from {bpe_path}", flush=True)
    else:
        t0 = time.perf_counter()
        bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
        bpe.save(bpe_path)
        print(f"[step0] Trained ByteBPE V={bpe.vocab_size} in {time.perf_counter() - t0:.2f}s", flush=True)

    enc = split.encode_with_bpe(bpe)
    # Fail-closed check: exact byte-for-byte BPE reconstruction on gate_raw
    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise CertificationError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    arms: dict[str, dict[str, Any]] = {}
    split_entry: dict[str, Any] = {
        "split_name": split_name,
        "vocab_size": bpe.vocab_size,
        "split_manifest": split.manifest,
        "arms": arms,
        "kill_bars": {},
    }
    results["splits"][split_name] = split_entry

    def _save_progress() -> None:
        split_entry["kill_bars"] = evaluate_kill_bars(split_name, arms)
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_summary_markdown(results))

    def _load_ckpt(arm_name: str) -> Optional[dict[str, Any]]:
        ckpt_p = out_dir / "checkpoints" / split_name / f"{arm_name}.json"
        dump_p = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
        if resume and ckpt_p.is_file() and dump_p.is_file():
            rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if rec.get("passed_round_trip"):
                print(f"[resume] Loaded cached arm {split_name}::{arm_name}", flush=True)
                return rec
        return None

    # 2. Step 0a: Exact Collision-Free BPE Suffix-Array Modified Kneser-Ney 5-gram (Tier 0)
    # Always fit KN-5 in memory because DA-SAN blended arms use it as backoff expert.
    t0 = time.perf_counter()
    kn5 = KN5Predictor(name="kn5")
    kn5.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    kn5_fit_secs = time.perf_counter() - t0
    kn5_dump_path = out_dir / "dumps" / f"{split_name}__kn5.f32"

    cached_kn5 = _load_ckpt("kn5")
    if cached_kn5 is not None:
        arms["kn5"] = cached_kn5
    else:
        arms["kn5"], kn5_dump_path = _run_and_checkpoint_arm(
            kn5, enc, split_name, "kn5", kn5_fit_secs, out_dir,
            kn5_dump_path=None, tf_dump_path=None,
            extra_meta={"table_stats": kn5.table_stats},
            causality_probes=causality_probes,
        )
    _save_progress()

    # 3. Step 0b: Matched-data 16M Causal Transformer Control (baseline_nn)
    tf_dump_path: Optional[Path] = out_dir / "dumps" / f"{split_name}__tf_16m.f32"
    if not skip_tf:
        cached_tf = _load_ckpt("tf_16m")
        if cached_tf is not None:
            arms["tf_16m"] = cached_tf
        else:
            if mode == "smoke":
                tf_cfg = TransformerConfig.smoke(device=device)
            else:
                max_steps = 600 if split_name == "m4-16m" else 1500
                tf_cfg = TransformerConfig.full(device=device, max_steps=max_steps)
            tf_pred = BaselineTransformer(cfg=tf_cfg, name="tf_16m")
            t0 = time.perf_counter()
            tf_pred.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
            tf_fit_secs = time.perf_counter() - t0
            arms["tf_16m"], tf_dump_path = _run_and_checkpoint_arm(
                tf_pred, enc, split_name, "tf_16m", tf_fit_secs, out_dir,
                kn5_dump_path=kn5_dump_path, tf_dump_path=None,
                extra_meta={
                    "param_count": tf_pred.param_count,
                    "trained_steps": tf_pred.trained_steps,
                    "best_dev_loss": tf_pred.best_dev_loss,
                    "ctx_len": tf_cfg.ctx_len,
                },
                causality_probes=causality_probes,
            )
            del tf_pred
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        _save_progress()
    else:
        tf_dump_path = None

    # 4. Step 1: DA-SAN — Shared Layer 0 + Attn ON (L=1..L_max) + Attn OFF ablation (L_abl)
    max_layers = 2 if mode == "smoke" else 3
    ablation_depth = 2
    base_cfg_on = (
        DASANConfig.smoke(device=device, n_layers=max_layers, attention_on=True)
        if mode == "smoke"
        else DASANConfig.full(device=device, n_layers=max_layers, attention_on=True)
    )
    base_cfg_off = (
        DASANConfig.smoke(device=device, n_layers=ablation_depth, attention_on=False)
        if mode == "smoke"
        else DASANConfig.full(device=device, n_layers=ablation_depth, attention_on=False)
    )

    def _needed_arms_for(depths: list[int], attn_on: bool) -> list[str]:
        atag = "attn1" if attn_on else "attn0"
        names: list[str] = []
        for L in depths:
            for arm_t in ("1a", "1b"):
                for btag in ("standalone", "blended"):
                    names.append(f"dasan_L{L}_{atag}_{arm_t}_{btag}")
        return names

    on_depths = list(range(1, max_layers + 1))
    off_depths = [ablation_depth]
    all_dasan_names = _needed_arms_for(on_depths, True) + _needed_arms_for(off_depths, False)

    # Pre-load any cached DA-SAN arms
    missing_dasan = []
    for aname in all_dasan_names:
        c = _load_ckpt(aname)
        if c is not None:
            arms[aname] = c
        else:
            missing_dasan.append(aname)
    if missing_dasan:
        # Fit shared Layer 0 + SpectralBinaryTree once for both attn=ON and attn=OFF
        t_l0 = time.perf_counter()
        backbone_on = DASANBackbone(base_cfg_on)
        backbone_on.fit_layer0(enc.fit_docs, bpe.vocab_size)
        l0_secs = time.perf_counter() - t_l0
        assert backbone_on.layer0 is not None and backbone_on.tree is not None
        print(
            f"[step1] Layer 0 SPPMI-SVD + SpectralBinaryTree (H={backbone_on.tree.max_depth}, "
            f"U={backbone_on.tree.n_internal}) fitted in {l0_secs:.2f}s",
            flush=True,
        )

        def _make_layer_callback(
            backbone: DASANBackbone, target_depths: set[int], attn_on: bool
        ):
            atag = "attn1" if attn_on else "attn0"

            def _on_layer_ready(
                L: int, z_fit: list[np.ndarray], z_dev: list[np.ndarray], backbone_secs: float
            ) -> None:
                if L not in target_depths:
                    return
                assert backbone.tree is not None
                depth_names = _needed_arms_for([L], attn_on)
                if all(n in arms for n in depth_names):
                    return

                print(
                    f"[step1] Layer {L} (attn={'ON' if attn_on else 'OFF'}) ready at {backbone_secs:.2f}s; "
                    f"building single shared leaf-sorted feature array...",
                    flush=True,
                )
                # Build ONE leaf-sorted X_sorted directly from (fit_docs, z_fit) — no X_fit copy!
                X_sorted, leaf_offs = build_presorted_features_direct(
                    enc.fit_docs, z_fit, backbone.tree, backbone.cfg.d_model
                )
                X_dev, y_dev = _collect_shifted_features_and_targets(
                    enc.dev_docs, z_dev, backbone.cfg.d_model
                )
                # If this is the final layer of this backbone, drop z_fit immediately to halve RAM!
                if L == backbone.cfg.n_layers:
                    z_fit.clear()
                    z_dev.clear()
                    gc.collect()

                # --- Arm 1A (Strictly Tier 0: Ridge + Pooled 1D PAVA) ---
                t_r0 = time.perf_counter()
                ro_1a = TreeReadoutTier0(backbone.tree, backbone.cfg)
                ro_1a.fit_presorted(X_sorted, leaf_offs, X_dev, y_dev)
                r0_secs = time.perf_counter() - t_r0

                for btag, kn5_ref in (("standalone", None), ("blended", kn5)):
                    aname = f"dasan_L{L}_{atag}_1a_{btag}"
                    if aname in arms:
                        continue
                    t_b = time.perf_counter()
                    pred = DASANPredictor.from_components(
                        backbone=backbone,
                        readout=ro_1a,
                        depth=L,
                        readout_tier="tier0",
                        dev_docs=enc.dev_docs,
                        kn5_predictor=kn5_ref,
                        name=aname,
                    )
                    b_secs = time.perf_counter() - t_b
                    arms[aname], _ = _run_and_checkpoint_arm(
                        pred, enc, split_name, aname,
                        fit_secs=l0_secs + backbone_secs + r0_secs + b_secs,
                        out_dir=out_dir,
                        kn5_dump_path=kn5_dump_path,
                        tf_dump_path=tf_dump_path,
                        extra_meta={
                            "depth": L,
                            "attention_on": attn_on,
                            "readout_lambda": ro_1a.best_lambda,
                            "blend": pred.blend.__dict__,
                            "layer_lambdas": [ly.best_lambda for ly in backbone.layers[:L]],
                        },
                        causality_probes=causality_probes,
                    )
                    _save_progress()
                del ro_1a

                # --- Arm 1B (Tier 1: Exact Newton-IRLS on IDENTICAL frozen z^(L) & X_sorted) ---
                t_r1 = time.perf_counter()
                ro_1b = TreeReadoutTier1(backbone.tree, backbone.cfg)
                ro_1b.fit_presorted(X_sorted, leaf_offs, X_dev, y_dev)
                r1_secs = time.perf_counter() - t_r1

                for btag, kn5_ref in (("standalone", None), ("blended", kn5)):
                    aname = f"dasan_L{L}_{atag}_1b_{btag}"
                    if aname in arms:
                        continue
                    t_b = time.perf_counter()
                    pred = DASANPredictor.from_components(
                        backbone=backbone,
                        readout=ro_1b,
                        depth=L,
                        readout_tier="tier1",
                        dev_docs=enc.dev_docs,
                        kn5_predictor=kn5_ref,
                        name=aname,
                    )
                    b_secs = time.perf_counter() - t_b
                    arms[aname], _ = _run_and_checkpoint_arm(
                        pred, enc, split_name, aname,
                        fit_secs=l0_secs + backbone_secs + r1_secs + b_secs,
                        out_dir=out_dir,
                        kn5_dump_path=kn5_dump_path,
                        tf_dump_path=tf_dump_path,
                        extra_meta={
                            "depth": L,
                            "attention_on": attn_on,
                            "readout_lambda": ro_1b.best_lambda,
                            "blend": pred.blend.__dict__,
                            "layer_lambdas": [ly.best_lambda for ly in backbone.layers[:L]],
                        },
                        causality_probes=causality_probes,
                    )
                    _save_progress()
                del ro_1b, X_sorted, leaf_offs, X_dev, y_dev
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                gc.collect()

            return _on_layer_ready

        # Stream attention_on=True sweep layer-by-layer (keep_z_cache=False -> only 1 depth in RAM!)
        if any(n not in arms for n in _needed_arms_for(on_depths, True)):
            t_on = time.perf_counter()
            backbone_on.fit_layers(
                enc.fit_docs, enc.dev_docs, bpe.vocab_size,
                keep_z_cache=False,
                on_layer_ready=_make_layer_callback(backbone_on, set(on_depths), True),
            )
            print(f"[step1] Completed DA-SAN attn=ON layers 1..{max_layers} in {time.perf_counter() - t_on:.2f}s", flush=True)

        # Stream attention_on=False ablation (L = ablation_depth) sharing exact same Layer 0 & tree
        if any(n not in arms for n in _needed_arms_for(off_depths, False)):
            backbone_off = DASANBackbone(base_cfg_off)
            backbone_off.set_shared_layer0(backbone_on.layer0, backbone_on.tree)
            t_off = time.perf_counter()
            backbone_off.fit_layers(
                enc.fit_docs, enc.dev_docs, bpe.vocab_size,
                keep_z_cache=False,
                on_layer_ready=_make_layer_callback(backbone_off, set(off_depths), False),
            )
            print(f"[step1] Completed DA-SAN attn=OFF layers 1..{ablation_depth} in {time.perf_counter() - t_off:.2f}s", flush=True)
            del backbone_off

        del backbone_on
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    _save_progress()
    return split_entry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Abacus v2 Step 0 + Step 1 (DA-SAN) runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits (default: smoke for --mode smoke; m4-16m,m4-64m,wt103_v2_64m for --mode full).",
    )
    p.add_argument("--skip-tf", action="store_true", help="Skip matched 16M Transformer control.")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and re-run from scratch.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    configure_determinism(20261123)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    elif args.mode == "smoke":
        splits = ["smoke"]
    else:
        splits = ["m4-16m", "m4-64m", "wt103_v2_64m"]

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "mode": args.mode,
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
                data_dir=data_dir,
                out_dir=out_dir,
                device=device,
                results=results,
                skip_tf=args.skip_tf,
                resume=not args.no_resume,
            )
    except CertificationError as exc:
        print(f"abacus-v2: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_wall_secs"] = round(time.perf_counter() - t_all, 3)
    _atomic_write_json(out_dir / "results.json", results)
    summary_md = render_summary_markdown(results)
    _atomic_write_text(out_dir / "summary.md", summary_md)
    print(f"\n[step1] Complete in {results['meta']['total_wall_secs']:.2f}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
