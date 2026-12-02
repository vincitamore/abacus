"""End-to-end Step 3 parallel kill-test runner for Abacus v2 (`wt103_v2_64m` & `smoke`).

Implements the exact Step 3 contract:
  - Always fits & certifies `s2_b_sparse` anchor first (checkpoint + `.f32` dump).
  - `--track hmm` (Track A, strictly `tier0`):
      * `s3_a_hmm_stand` (`MultiTimescaleHMMPredictor`: `M6_syn` + `M6_top`)
      * `s3_b_hmm_blend` (`HMMBlendPredictor`: neutral PoE `[s2_b_sparse, M6_syn, M6_top]`, `<= 30` scalars)
  - `--track logitboost` (Track B, `tier1`, zero backprop / zero SGD):
      * `s3_c_m5a_oof` (`FullOOFMaxEntPredictor`: 5-fold whole-doc OOF over shared `ClassHierarchy`)
      * `s3_d_m5b_boost` (`StagewiseLogitBoostPredictor`: `ctx=512` 0-ULP oblivious trees + rank-valid smooth basis + L-BFGS-B)
  - `--track both`: runs `s2_b_sparse` + all 4 Step 3 arms (5 total).

Kill-bar scorecards (`results.json["splits"][split]["kill_bars"]`):
  - `bar_s3_a_hmm_lift`: `(s2_b_sparse - s3_b_hmm_blend) >= 0.020 nats/B` AND `paired_z >= 3.0`
    AND `total_tier0_tuned_scalars <= 30` AND `RT=PASS`.
  - `bar_s3_b_boost_ws_ppl`: `WS PPL(s3_d_m5b_boost) <= 155.0` (`<= 0.94911 nats/B` on `wt103_v2_64m`,
    vs `tf_16m = 134.71`) AND `RT=PASS`.
  - `diagnostic_oof_vs_step2_m5a`: compares `s3_c_m5a_oof` against Run 6 `s2_e_maxent_t1`
    (`1.01927 nats/B` / `225.03 WS PPL`).

CLI:
    python -m abacus_v2.run_step3 --mode smoke --track both --data-dir data --out-dir <out> --device cpu
    python -m abacus_v2.run_step3 --mode full --track hmm --splits wt103_v2_64m --data-dir <dir> --out-dir <out> --device cuda
    python -m abacus_v2.run_step3 --mode full --track logitboost --splits wt103_v2_64m --data-dir <dir> --out-dir <out> --device cuda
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
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step3` and `python abacus_v2/run_step3.py`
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
        load_m4_split,
        load_wt103_v2_64m,
    )
    from abacus_v2.eval_harness import EvalResult, evaluate_predictor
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
        load_m4_split,
        load_wt103_v2_64m,
    )
    from .eval_harness import EvalResult, evaluate_predictor
    from .residual_maxent import split_dev_docs
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig


# ---------------------------------------------------------------------------
# Step 3 Kill-Bar Constants
# ---------------------------------------------------------------------------

GLOBAL_TIER0_SCALAR_CAP: int = 30
BAR_S3_A_MIN_HMM_LIFT: float = 0.020
BAR_S3_A_MIN_PAIRED_Z: float = 3.0
BAR_S3_B_MAX_WS_PPL: float = 155.0
WT103_64M_TF_16M_WS_PPL: float = 134.71
WT103_64M_TF_16M_NATS_B: float = 0.92271
WT103_64M_STEP2_M5A_NATS_B: float = 1.01927
WT103_64M_STEP2_M5A_WS_PPL: float = 225.03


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


def evaluate_step3_kill_bars(
    split_name: str,
    arms: dict[str, dict[str, Any]],
    total_tier0_tuned_scalars: int,
) -> dict[str, Any]:
    """Compute explicit Step 3 kill-bar verdicts (`bar_s3_a_hmm_lift`, `bar_s3_b_boost_ws_ppl`, `diagnostic_oof_vs_step2_m5a`)."""
    s2b = arms.get("s2_b_sparse")
    s3b = arms.get("s3_b_hmm_blend")
    s3c = arms.get("s3_c_m5a_oof")
    s3d = arms.get("s3_d_m5b_boost")

    # Track A Kill-Bar: s2_b_sparse - s3_b_hmm_blend >= 0.020 nats/B AND paired_z >= 3.0 AND scalars <= 30 AND RT=PASS
    if s2b is not None and s3b is not None:
        s2b_nb = float(s2b["certified_nats_per_byte"])
        s3b_nb = float(s3b["certified_nats_per_byte"])
        lift_hmm = s2b_nb - s3b_nb
        pb = s3b.get("paired_vs_baseline") or {}
        se = pb.get("se")
        diff_pb = pb.get("mean_diff_a_minus_b")
        paired_z = (
            float(diff_pb) / float(se)
            if (diff_pb is not None and se is not None and float(se) > 0.0)
            else (float("inf") if lift_hmm > 0.0 else 0.0)
        )
        rt_ok = bool(s3b.get("passed_round_trip"))
        sc_ok = int(total_tier0_tuned_scalars) <= GLOBAL_TIER0_SCALAR_CAP
        bar_a_pass: Optional[bool] = bool(
            lift_hmm >= BAR_S3_A_MIN_HMM_LIFT and paired_z >= BAR_S3_A_MIN_PAIRED_Z and sc_ok and rt_ok
        )
    else:
        s2b_nb = float(s2b["certified_nats_per_byte"]) if s2b is not None else None
        s3b_nb = None
        lift_hmm = None
        paired_z = None
        rt_ok = None
        sc_ok = None
        bar_a_pass = None

    bar_s3_a: dict[str, Any] = {
        "s2_b_sparse_nats_per_byte": s2b_nb,
        "s3_b_hmm_blend_nats_per_byte": s3b_nb,
        "lift_nats_per_byte": lift_hmm,
        "paired_z": paired_z,
        "total_tier0_tuned_scalars": int(total_tier0_tuned_scalars),
        "threshold_lift": BAR_S3_A_MIN_HMM_LIFT,
        "threshold_paired_z": BAR_S3_A_MIN_PAIRED_Z,
        "scalar_cap": GLOBAL_TIER0_SCALAR_CAP,
        "passed_round_trip": rt_ok,
        "passed": bar_a_pass,
    }

    # Track B Kill-Bar: WS PPL(s3_d_m5b_boost) <= 155.0 AND RT=PASS
    if s3d is not None:
        ws_ppl_d = float(s3d["whitespace_token_ppl"])
        nb_d = float(s3d["certified_nats_per_byte"])
        rt_d = bool(s3d.get("passed_round_trip"))
        lift_d_vs_s2b = (float(s2b["certified_nats_per_byte"]) - nb_d) if s2b is not None else None
        bar_b_pass: Optional[bool] = bool(ws_ppl_d <= BAR_S3_B_MAX_WS_PPL and rt_d)
    else:
        ws_ppl_d = None
        nb_d = None
        rt_d = None
        lift_d_vs_s2b = None
        bar_b_pass = None

    bar_s3_b: dict[str, Any] = {
        "s3_d_m5b_boost_ws_ppl": ws_ppl_d,
        "s3_d_m5b_boost_nats_per_byte": nb_d,
        "lift_vs_s2_b_sparse": lift_d_vs_s2b,
        "threshold_ws_ppl": BAR_S3_B_MAX_WS_PPL,
        "tf_16m_ref_ws_ppl": WT103_64M_TF_16M_WS_PPL if split_name == "wt103_v2_64m" else None,
        "passed_round_trip": rt_d,
        "passed": bar_b_pass,
    }

    # Diagnostic: s3_c_m5a_oof vs Run 6 s2_e_maxent_t1 (1.01927 / 225.03 WS PPL)
    if s3c is not None:
        nb_c = float(s3c["certified_nats_per_byte"])
        ws_c = float(s3c["whitespace_token_ppl"])
        lift_c_s2b = (float(s2b["certified_nats_per_byte"]) - nb_c) if s2b is not None else None
        lift_c_m5a = (WT103_64M_STEP2_M5A_NATS_B - nb_c) if split_name == "wt103_v2_64m" else None
    else:
        nb_c = None
        ws_c = None
        lift_c_s2b = None
        lift_c_m5a = None

    diag_oof: dict[str, Any] = {
        "s3_c_m5a_oof_nats_per_byte": nb_c,
        "s3_c_m5a_oof_ws_ppl": ws_c,
        "lift_vs_s2_b_sparse": lift_c_s2b,
        "step2_m5a_ref_nats_per_byte": WT103_64M_STEP2_M5A_NATS_B if split_name == "wt103_v2_64m" else None,
        "step2_m5a_ref_ws_ppl": WT103_64M_STEP2_M5A_WS_PPL if split_name == "wt103_v2_64m" else None,
        "lift_vs_step2_m5a_nats_per_byte": lift_c_m5a,
    }

    return {
        "bar_s3_a_hmm_lift": bar_s3_a,
        "bar_s3_b_boost_ws_ppl": bar_s3_b,
        "diagnostic_oof_vs_step2_m5a": diag_oof,
    }


def render_step3_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary with dev vs gate nats/B, paired SEs vs `s2_b_sparse`, and Step 3 kill bars."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 3 Parallel Kill-Test Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Track**: `{meta.get('track')}` | "
        f"**Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})"
    )
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append("- **Determinism**: `TF32=False`, `use_deterministic_algorithms=True`, 0-ULP CPU `fp64` tree features, `fp64` HMM filter")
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
        lines.append("| Arm | Tier | RT | Dev nats/B | Gate nats/B | bpb | WS PPL | BPE PPL | Δ vs s2_b_sparse (SE) | Fit s | Cert s |")
        lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")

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
            pb = rec.get("paired_vs_baseline")
            d_str = (
                f"{pb['mean_diff_a_minus_b']:+.5f} ({pb['se']:.5f})"
                if isinstance(pb, dict)
                else "—"
            )
            lines.append(
                f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {dn_str} | {gn:.5f} | {bpb:.4f} | "
                f"{wppl:.2f} | {bppl:.2f} | {d_str} | {fit_s:.1f} | {cert_s:.1f} |"
            )
        lines.append("")

        kb = sdata.get("kill_bars", {})
        if kb:
            lines.append(f"### Step 3 Kill-Bar Scorecard (`{split_name}`)")
            ba = kb.get("bar_s3_a_hmm_lift", {})
            bb = kb.get("bar_s3_b_boost_ws_ppl", {})
            dg = kb.get("diagnostic_oof_vs_step2_m5a", {})
            lines.append(
                f"- **Bar S3-A (`s2_b_sparse - s3_b_hmm_blend >= 0.020`, `z >= 3.0`, `scalars <= 30`)**: `{ba.get('passed')}` — "
                f"lift=`{ba.get('lift_nats_per_byte')}`, z=`{ba.get('paired_z')}`, scalars=`{ba.get('total_tier0_tuned_scalars')}`"
            )
            lines.append(
                f"- **Bar S3-B (`WS PPL(s3_d_m5b_boost) <= 155.0`)**: `{bb.get('passed')}` — "
                f"WS PPL=`{bb.get('s3_d_m5b_boost_ws_ppl')}`, nats/B=`{bb.get('s3_d_m5b_boost_nats_per_byte')}`"
            )
            lines.append(
                f"- **Diagnostic `s3_c_m5a_oof` vs Step 2 `s2_e_maxent_t1`**: "
                f"nats/B=`{dg.get('s3_c_m5a_oof_nats_per_byte')}`, WS PPL=`{dg.get('s3_c_m5a_oof_ws_ppl')}`, "
                f"lift vs Step 2 M5a=`{dg.get('lift_vs_step2_m5a_nats_per_byte')}`"
            )
            lines.append("")

    return "\n".join(lines) + "\n"


def _load_split(split_name: str, data_dir: Path, out_dir: Path) -> DataSplit:
    """Load split strictly from training sources (enforcing eval-split isolation)."""
    if split_name == "smoke":
        wiki_cand = data_dir / "wikitext103" / "wiki.train.tokens"
        wiki_path = wiki_cand if wiki_cand.is_file() else None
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
        wt_path = assert_training_path_only(data_dir / "wikitext103" / "wiki.train.tokens")
        manifest_out = out_dir / "artifacts" / "wt103_v2_64m_manifest.json"
        return load_wt103_v2_64m(wt_path, manifest_out=manifest_out)
    if split_name == "m4-16m":
        return load_m4_split(assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz"), size="16m")
    if split_name == "m4-64m":
        return load_m4_split(assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz"), size="64m")
    raise ValueError(f"Unknown split {split_name!r}; expected smoke, wt103_v2_64m, m4-16m, or m4-64m")


def _run_and_checkpoint_arm(
    predictor: Any,
    enc: EncodedSplit,
    dev_val_docs: list[np.ndarray],
    dev_val_raw: list[bytes],
    split_name: str,
    arm_name: str,
    fit_secs: float,
    out_dir: Path,
    baseline_dump_path: Optional[Path],
    extra_meta: Optional[dict[str, Any]] = None,
    causality_probes: int = 32,
) -> tuple[dict[str, Any], Path]:
    dump_path = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
    ckpt_path = out_dir / "checkpoints" / split_name / f"{arm_name}.json"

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
    rec = res.to_dict()
    rec["fit_secs"] = float(fit_secs)
    rec["dev_nats_per_byte"] = float(dev_nats_b)
    rec["gate_nats_per_byte"] = float(rec["certified_nats_per_byte"])
    if extra_meta:
        rec["arm_meta"] = extra_meta
    _atomic_write_json(ckpt_path, rec)
    print(
        f"[step3] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | dev={dev_nats_b:.5f} | "
        f"gate={rec['certified_nats_per_byte']:.5f} | ws_ppl={rec['whitespace_token_ppl']:.2f} | "
        f"fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s",
        flush=True,
    )
    return rec, dump_path


def run_split(
    split_name: str,
    mode: str,
    track: str,
    data_dir: Path,
    out_dir: Path,
    device: str,
    results: dict[str, Any],
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute Step 3 anchor + requested track (`hmm`, `logitboost`, or `both`) on one split."""
    configure_determinism(20261124)
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 6 if mode == "smoke" else 32

    print(
        f"\n========== Step 3 Split: {split_name} (mode={mode}, track={track}, V={vocab_size}, device={device}) ==========",
        flush=True,
    )
    split = _load_split(split_name, data_dir, out_dir)

    bpe_path = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
    if resume and bpe_path.is_file():
        bpe = ByteBPE.load(bpe_path)
        print(f"[step3] Loaded cached ByteBPE V={bpe.vocab_size} from {bpe_path}", flush=True)
    else:
        t0 = time.perf_counter()
        bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
        bpe.save(bpe_path)
        print(f"[step3] Trained ByteBPE V={bpe.vocab_size} in {time.perf_counter() - t0:.2f}s", flush=True)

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
        split_entry["kill_bars"] = evaluate_step3_kill_bars(
            split_name, arms, int(split_entry["total_tier0_tuned_scalars"])
        )
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_step3_summary_markdown(results))

    def _load_ckpt(arm_name: str) -> Optional[dict[str, Any]]:
        ckpt_p = out_dir / "checkpoints" / split_name / f"{arm_name}.json"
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
            s2b, enc, dev_m5_val, dev_val_raw, split_name, "s2_b_sparse", s2b_fit_s, out_dir,
            baseline_dump_path=None,
            extra_meta={
                "n_tuned_scalars": s2b.n_tuned_scalars,
                "poe": s2b.poe.params_dict(),
                "k_levels": list(s2b.classes.k_levels),
            },
            causality_probes=causality_probes,
        )
    _save_progress()

    # ---- Track A: `M6-HMM` (`s3_a_hmm_stand`, `s3_b_hmm_blend`, strictly Tier 0) ----
    if track in ("hmm", "both"):
        if __package__ in (None, ""):
            from abacus_v2.hmm_em import (
                HMMBlendPredictor,
                HMMEmConfig,
                MultiTimescaleHMMPredictor,
            )
        else:
            from .hmm_em import (
                HMMBlendPredictor,
                HMMEmConfig,
                MultiTimescaleHMMPredictor,
            )

        t0 = time.perf_counter()
        hmm_cfg = HMMEmConfig.smoke(device=device) if mode == "smoke" else HMMEmConfig.full(device=device)
        hmm_stand = MultiTimescaleHMMPredictor(
            cfg=hmm_cfg, classes=s2b.classes, name="s3_a_hmm_stand"
        )
        hmm_stand.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
        hmm_fit_s = time.perf_counter() - t0

        cached = _load_ckpt("s3_a_hmm_stand")
        if cached is not None:
            arms["s3_a_hmm_stand"] = cached
        else:
            arms["s3_a_hmm_stand"], _ = _run_and_checkpoint_arm(
                hmm_stand, enc, dev_m5_val, dev_val_raw, split_name, "s3_a_hmm_stand", hmm_fit_s, out_dir,
                baseline_dump_path=s2b_dump_path,
                extra_meta={
                    "n_tuned_scalars": int(getattr(hmm_stand, "n_tuned_scalars", 2)),
                    "diagnostics": getattr(hmm_stand, "fit_diagnostics", {}),
                },
                causality_probes=causality_probes,
            )
        _save_progress()

        t_b = time.perf_counter()
        poe_sample = 2_048 if mode == "smoke" else int(hmm_cfg.poe_dev_sample_tokens)
        hmm_blend = HMMBlendPredictor(
            s2b=s2b, hmm=hmm_stand, name="s3_b_hmm_blend", poe_dev_sample_tokens=poe_sample
        )
        hmm_blend.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
        hmm_blend_fit_s = s2b_fit_s + hmm_fit_s + (time.perf_counter() - t_b)
        tot_t0 = int(hmm_blend.n_tuned_scalars)
        if tot_t0 > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(
                f"Track A Tier-0 scalar budget exceeded: {tot_t0} > {GLOBAL_TIER0_SCALAR_CAP}"
            )
        split_entry["total_tier0_tuned_scalars"] = tot_t0

        cached = _load_ckpt("s3_b_hmm_blend")
        if cached is not None:
            arms["s3_b_hmm_blend"] = cached
        else:
            arms["s3_b_hmm_blend"], _ = _run_and_checkpoint_arm(
                hmm_blend, enc, dev_m5_val, dev_val_raw, split_name, "s3_b_hmm_blend", hmm_blend_fit_s, out_dir,
                baseline_dump_path=s2b_dump_path,
                extra_meta={
                    "total_tier0_tuned_scalars": tot_t0,
                    "fell_back_to_s2b": bool(getattr(hmm_blend, "fell_back_to_s2b", False)),
                    "base_dev_fit_nll": getattr(hmm_blend, "base_dev_fit_nll", None),
                    "poe_dev_fit_nll": getattr(hmm_blend, "poe_dev_fit_nll", None),
                    "poe": hmm_blend.poe.params_dict() if hasattr(hmm_blend, "poe") else None,
                },
                causality_probes=causality_probes,
            )
        del hmm_blend, hmm_stand
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()
        _save_progress()

    # ---- Track B: `M5a-FullOOF + M5b` (`s3_c_m5a_oof`, `s3_d_m5b_boost`, strictly Tier 1) ----
    if track in ("logitboost", "both"):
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

        boost_cfg = OOFLogitBoostConfig.smoke(device=device) if mode == "smoke" else OOFLogitBoostConfig.full(device=device)
        t_oof = time.perf_counter()
        oof_cache = build_oof_base_cache(
            enc.fit_docs, bpe.vocab_size, s2b.classes, s2b_cfg, boost_cfg, m1_cfg=m1_cfg
        )
        oof_secs = time.perf_counter() - t_oof
        print(
            f"[step3] {split_name} :: built {oof_cache.n_folds}-fold OOFBaseCache "
            f"({oof_cache.n_total:,} tok, oof_nll={oof_cache.oof_base_nll:.5f}) in {oof_secs:.1f}s",
            flush=True,
        )

        # Arm `s3_c_m5a_oof`
        t_c = time.perf_counter()
        m5a_oof = FullOOFMaxEntPredictor(
            cfg=boost_cfg, base_s2b=s2b, oof_cache=oof_cache, name="s3_c_m5a_oof"
        )
        m5a_oof.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        m5a_oof_fit_s = s2b_fit_s + oof_secs + (time.perf_counter() - t_c)

        cached = _load_ckpt("s3_c_m5a_oof")
        if cached is not None:
            arms["s3_c_m5a_oof"] = cached
        else:
            arms["s3_c_m5a_oof"], _ = _run_and_checkpoint_arm(
                m5a_oof, enc, dev_m5_val, dev_val_raw, split_name, "s3_c_m5a_oof", m5a_oof_fit_s, out_dir,
                baseline_dump_path=s2b_dump_path,
                extra_meta={
                    "oof_build_secs": oof_secs,
                    "diagnostics": m5a_oof.fit_diagnostics,
                },
                causality_probes=causality_probes,
            )
        _save_progress()

        # Arm `s3_d_m5b_boost`
        t_d = time.perf_counter()
        m5b = StagewiseLogitBoostPredictor(
            cfg=boost_cfg, base_s2b=s2b, m5a_oof=m5a_oof, oof_cache=oof_cache, name="s3_d_m5b_boost"
        )
        m5b.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        m5b_fit_s = m5a_oof_fit_s + (time.perf_counter() - t_d)

        cached = _load_ckpt("s3_d_m5b_boost")
        if cached is not None:
            arms["s3_d_m5b_boost"] = cached
        else:
            arms["s3_d_m5b_boost"], _ = _run_and_checkpoint_arm(
                m5b, enc, dev_m5_val, dev_val_raw, split_name, "s3_d_m5b_boost", m5b_fit_s, out_dir,
                baseline_dump_path=s2b_dump_path,
                extra_meta={
                    "diagnostics": m5b.fit_diagnostics,
                },
                causality_probes=causality_probes,
            )
        del m5b, m5a_oof, oof_cache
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
    p = argparse.ArgumentParser(description="Abacus v2 Step 3 Parallel Kill-Test runner (Track A HMM / Track B LogitBoost).")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--track", choices=("hmm", "logitboost", "both"), default="both")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits (default: smoke for --mode smoke; wt103_v2_64m for --mode full).",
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

    configure_determinism(20261124)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    elif args.mode == "smoke":
        splits = ["smoke"]
    else:
        splits = ["wt103_v2_64m"]

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "step": "step3",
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
                out_dir=out_dir,
                device=device,
                results=results,
                resume=bool(args.resume),
            )
    except CertificationError as exc:
        print(f"abacus-v2 step3: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_wall_secs"] = round(time.perf_counter() - t_all, 3)
    _atomic_write_json(out_dir / "results.json", results)
    summary_md = render_step3_summary_markdown(results)
    _atomic_write_text(out_dir / "summary.md", summary_md)
    print(f"\n[step3] Complete in {results['meta']['total_wall_secs']:.2f}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
