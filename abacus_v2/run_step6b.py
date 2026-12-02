"""End-to-end Stage 6B runner (`wt103_v2_500m`, 539 MB Bar-6 Push: Scaled `ACBL v2` + `WordKN-4` + Fit-Deduped 5-Expert `Infini-Gram`).

Implements the exact Stage 6B contract:
  Exact  Memory-Safe Execution Order:
    1. Load split (`wt103_v2_500m` in full / `smoke` in smoke), train `ByteBPE(V=16384)` (bit-identical to Run 10b),
       build `sa_idx = ReversedSuffixArrayIndex(fit_docs, V)` FIRST (`~2.5m, 0.60 GiB`), compute & save
       deterministic `fit_overlap_manifest` (`dev_m5_fit_clean`, `dev_m5_val_clean`, `gate` overlap array).
    2. Fit & certify `s6b_a_acbl_v2_stand` (`ACBLv2ScalePredictor`, progressive `15% -> 35% -> 100%`, clean deduped `dev`
       selection) -> immediately `release_fit_caches()` (`drops to ~2.8 GiB`).
    3. Fit & certify `s2_b_sparse` on UNFILTERED `dev_m5_fit` (bit-exact Run 10b `100.82` parity!) + backfill
       `s6b_a` `paired_block_se` vs `s2_b_sparse`; fit `s6b_wkn` (`WordBoundaryKNPredictor`, `max_order=4`, fit-only).
    4. Fit & certify `s6b_b_acbl_v2_gated` (`ContextGated5ExpertCombinerPredictor` on clean deduped `dev`).
    5. Fit & certify `s6b_c_acbl_v2_polish` (`ResidualOutputPolish5ExpertPredictor` on clean deduped `dev`;
       exact alias shortcut if `eta == 0.0`).

  Reports BOTH raw 429-doc certified gate PPL AND all 5 deterministic `sa_idx` fit-overlap gate views
  (`raw_all`, `clean_fit_dedup <= 0.15`, `strict_fit_dedup <= 0.05`, `trim_top10_overlap`, `trim_top20_overlap`),
  evaluating `bar_s6b_500m_clean_ws_ppl` (`<= 65.0`) and `bar6_readiness_gate` (`<= 42.0`).

CLI usage:
    python -m abacus_v2.run_step6b --mode smoke --data-dir data --out-dir <out> --device cpu
    python -m abacus_v2.run_step6b --mode full --splits wt103_v2_500m --data-dir <dir> --out-dir <out> --device cuda
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step6b` and `python abacus_v2/run_step6b.py`
if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.acbl_v2_scale import (
        ACBLv2ScaleConfig,
        ACBLv2ScalePredictor,
        ContextGated5ExpertCombinerPredictor,
        ResidualOutputPolish5ExpertPredictor,
    )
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
        load_wt103_v2_500m,
    )
    from abacus_v2.dedup_gate import (
        compute_clean_gate_metrics,
        compute_doc_fit_overlap,
        filter_clean_docs,
    )
    from abacus_v2.eval_harness import EvalResult, evaluate_predictor, paired_block_se
    from abacus_v2.infinigram_sa import ReversedSuffixArrayIndex
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.residual_maxent import split_dev_docs
    from abacus_v2.sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from abacus_v2.word_boundary_kn import (
        WordBoundaryKNConfig,
        WordBoundaryKNPredictor,
        build_vocab_piece_map,
    )
else:
    from .acbl_v2_scale import (
        ACBLv2ScaleConfig,
        ACBLv2ScalePredictor,
        ContextGated5ExpertCombinerPredictor,
        ResidualOutputPolish5ExpertPredictor,
    )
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
        load_wt103_v2_500m,
    )
    from .dedup_gate import (
        compute_clean_gate_metrics,
        compute_doc_fit_overlap,
        filter_clean_docs,
    )
    from .eval_harness import EvalResult, evaluate_predictor, paired_block_se
    from .infinigram_sa import ReversedSuffixArrayIndex
    from .oof_logitboost import _rss_gb
    from .residual_maxent import split_dev_docs
    from .sparse_skip import CompositionalSparsePredictor, SparseSkipConfig
    from .word_boundary_kn import (
        WordBoundaryKNConfig,
        WordBoundaryKNPredictor,
        build_vocab_piece_map,
    )


# ---------------------------------------------------------------------------
# Stage 6B Kill-Bar & Reference Constants
# ---------------------------------------------------------------------------

BAR_S6B_CLEAN_MAX_WS_PPL: float = 65.0
BAR6_READINESS_CLEAN_WS_PPL: float = 42.0
WT103_500M_RUN10B_S2B_RAW_WS_PPL: float = 100.82
WT103_500M_RUN10B_S2B_CLEAN_EST_WS_PPL: float = 117.0
WT103_64M_RUN12_S6C_WS_PPL: float = 133.88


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
    """Compute exact held-out `dev_nats_per_byte` on disjoint clean `dev_m5_val` (zero `gate_docs` touch)."""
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


def evaluate_step6b_kill_bars(
    split_name: str,
    arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate `bar_s6b_500m_clean_ws_ppl` (`<= 65.0`) and `bar6_readiness_gate` (`<= 42.0`)."""
    s2b = arms.get("s2_b_sparse")
    cand_names = ("s6b_a_acbl_v2_stand", "s6b_b_acbl_v2_gated", "s6b_c_acbl_v2_polish")
    present = [(k, arms[k]) for k in cand_names if k in arms]

    def _clean_ws(rec: dict[str, Any]) -> float:
        cg = rec.get("clean_gate_metrics") or {}
        cfd = cg.get("clean_fit_dedup") or {}
        if "ws_ppl" in cfd and cfd["ws_ppl"] is not None:
            return float(cfd["ws_ppl"])
        return float(rec["whitespace_token_ppl"])

    def _clean_nb(rec: dict[str, Any]) -> float:
        cg = rec.get("clean_gate_metrics") or {}
        cfd = cg.get("clean_fit_dedup") or {}
        if "cdf_nats_per_byte" in cfd and cfd["cdf_nats_per_byte"] is not None:
            return float(cfd["cdf_nats_per_byte"])
        return float(rec["certified_nats_per_byte"])

    if present:
        best_name, best_rec = min(present, key=lambda kv: _clean_ws(kv[1]))
        best_clean_ws = _clean_ws(best_rec)
        best_clean_nb = _clean_nb(best_rec)
        best_raw_ws = float(best_rec["whitespace_token_ppl"])
        best_raw_nb = float(best_rec["certified_nats_per_byte"])
        rt_ok = bool(best_rec.get("passed_round_trip"))
        pdiff = float(best_rec.get("probe_max_abs_diff", 1.0))
        pdiff_ok = pdiff == 0.0
        s2b_clean_ws = _clean_ws(s2b) if s2b is not None else None
        beats_s2b_clean = (best_clean_ws < s2b_clean_ws) if s2b_clean_ws is not None else None
        beats_run12_64m = (best_clean_ws < WT103_64M_RUN12_S6C_WS_PPL) if split_name == "wt103_v2_500m" else None
        pb = best_rec.get("paired_vs_baseline") or {}
        se = pb.get("se")
        diff_pb = pb.get("mean_diff_a_minus_b")
        z_s2b = (
            float(diff_pb) / float(se)
            if (diff_pb is not None and se is not None and float(se) > 0.0)
            else None
        )
        passed_s6b = bool(
            best_clean_ws <= BAR_S6B_CLEAN_MAX_WS_PPL
            and rt_ok
            and pdiff_ok
            and (beats_s2b_clean is None or beats_s2b_clean)
            and (beats_run12_64m is None or beats_run12_64m)
        )
        passed_bar6_ready = bool(
            best_clean_ws <= BAR6_READINESS_CLEAN_WS_PPL
            and rt_ok
            and pdiff_ok
            and (beats_s2b_clean is None or beats_s2b_clean)
        )
    else:
        best_name = None
        best_clean_ws = None
        best_clean_nb = None
        best_raw_ws = None
        best_raw_nb = None
        rt_ok = None
        pdiff = None
        s2b_clean_ws = None
        beats_s2b_clean = None
        beats_run12_64m = None
        z_s2b = None
        passed_s6b = None
        passed_bar6_ready = None

    return {
        "bar_s6b_500m_clean_ws_ppl": {
            "best_arm": best_name,
            "best_clean_ws_ppl": best_clean_ws,
            "best_clean_cdf_nats_per_byte": best_clean_nb,
            "best_raw_ws_ppl": best_raw_ws,
            "best_raw_cert_nats_per_byte": best_raw_nb,
            "s2b_clean_ws_ppl": s2b_clean_ws,
            "beats_s2b_clean": beats_s2b_clean,
            "beats_run12_64m_133_88": beats_run12_64m,
            "paired_z_vs_s2b_raw": z_s2b,
            "threshold_clean_ws_ppl": BAR_S6B_CLEAN_MAX_WS_PPL,
            "passed_round_trip": rt_ok,
            "probe_max_abs_diff": pdiff,
            "passed": passed_s6b,
        },
        "bar6_readiness_gate": {
            "best_arm": best_name,
            "best_clean_ws_ppl": best_clean_ws,
            "threshold_clean_ws_ppl": BAR6_READINESS_CLEAN_WS_PPL,
            "passed_round_trip": rt_ok,
            "probe_max_abs_diff": pdiff,
            "passed": passed_bar6_ready,
        },
    }


def render_step6b_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary with BOTH raw 429-doc AND clean fit-deduped gate metrics."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 6B (`wt103_v2_500m` Scaled `ACBL v2` + Fit-Deduped 5-Expert) Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})"
    )
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append(
        "- **Determinism**: `TF32=False`, `use_deterministic_algorithms=True`, "
        "0-ULP CPU `fp64` states/features/W=512 top_k=32/Infini-Gram/5-expert combiner, fixed-row `det_mm`"
    )
    lines.append("")

    for split_name, sdata in results.get("splits", {}).items():
        lines.append(f"## Split: `{split_name}`")
        sm = sdata.get("split_manifest", {})
        dm = sdata.get("dedup_manifest", {})
        lines.append(
            f"Vocab `V={sdata.get('vocab_size')}` | "
            f"fit={sm.get('fit_bytes', 0):,} B ({sm.get('fit_docs', 0)} docs) | "
            f"dev={sm.get('dev_bytes', 0):,} B ({sm.get('dev_docs', 0)} docs) | "
            f"gate={sm.get('gate_bytes', 0):,} B ({sm.get('gate_docs', 0)} docs)"
        )
        if dm:
            lines.append(
                f"Fit-Dedup (`L*>={dm.get('match_len_thresh')}, frac<={dm.get('max_frac')}`): "
                f"dev_fit clean={dm.get('dev_fit_clean_docs')}/{dm.get('dev_fit_total_docs')}, "
                f"dev_val clean={dm.get('dev_val_clean_docs')}/{dm.get('dev_val_total_docs')}, "
                f"gate clean={dm.get('gate_clean_docs')}/{dm.get('gate_total_docs')} "
                f"(strict<={0.05}: {dm.get('gate_strict_docs')}/{dm.get('gate_total_docs')})"
            )
        lines.append("")
        lines.append(
            "| Arm | Tier | RT | DevClean nats/B | Raw Gate nats/B | Raw WS PPL | Clean Dedup WS PPL | Strict Dedup WS PPL | Trim-10 WS PPL | Trim-20 WS PPL | Fit s | Cert s | RSS GiB |"
        )
        lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        arm_order = (
            "s2_b_sparse",
            "s6b_a_acbl_v2_stand",
            "s6b_b_acbl_v2_gated",
            "s6b_c_acbl_v2_polish",
        )
        arms_map = sdata.get("arms", {})
        ordered_keys = [k for k in arm_order if k in arms_map] + [k for k in arms_map if k not in arm_order]
        for arm_name in ordered_keys:
            rec = arms_map[arm_name]
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            dn = rec.get("dev_nats_per_byte")
            dn_str = f"{float(dn):.5f}" if dn is not None else "—"
            gn = float(rec.get("certified_nats_per_byte", float("nan")))
            wppl = float(rec.get("whitespace_token_ppl", float("nan")))
            cg = rec.get("clean_gate_metrics") or {}
            c_ws = float((cg.get("clean_fit_dedup") or {}).get("ws_ppl", float("nan")))
            s_ws = float((cg.get("strict_fit_dedup") or {}).get("ws_ppl", float("nan")))
            t10_ws = float((cg.get("trim_top10_overlap") or {}).get("ws_ppl", float("nan")))
            t20_ws = float((cg.get("trim_top20_overlap") or {}).get("ws_ppl", float("nan")))
            fit_s = float(rec.get("fit_secs", 0.0))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            rss = float(rec.get("rss_gb", 0.0))
            lines.append(
                f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {dn_str} | {gn:.5f} | {wppl:.2f} | "
                f"{c_ws:.2f} | {s_ws:.2f} | {t10_ws:.2f} | {t20_ws:.2f} | {fit_s:.1f} | {cert_s:.1f} | {rss:.2f} |"
            )
        lines.append("")

        kbs = sdata.get("kill_bars", {})
        kb = kbs.get("bar_s6b_500m_clean_ws_ppl", {})
        b6 = kbs.get("bar6_readiness_gate", {})
        if kb:
            lines.append(f"### Step 6B Kill-Bar Scorecard (`{split_name}`)")
            lines.append(
                f"- **Bar S6B (`clean_fit_dedup WS PPL <= 65.0`, `RT=PASS`, `probe_diff=0.0`)**: "
                f"`{kb.get('passed')}` — best_arm=`{kb.get('best_arm')}`, clean_WS_PPL=`{kb.get('best_clean_ws_ppl')}`, "
                f"raw_WS_PPL=`{kb.get('best_raw_ws_ppl')}`, s2b_clean_WS_PPL=`{kb.get('s2b_clean_ws_ppl')}`"
            )
            lines.append(
                f"- **Bar-6 Readiness Gate (`clean_fit_dedup WS PPL <= 42.0`)**: `{b6.get('passed')}`"
            )
            lines.append("")

    return "\n".join(lines) + "\n"


def _resolve_wiki_train(data_dir: Path, wiki_train: Optional[str]) -> Path:
    if wiki_train:
        return assert_training_path_only(Path(wiki_train))
    return assert_training_path_only(data_dir / "wikitext103" / "wiki.train.tokens")


def _load_split(split_name: str, data_dir: Path, wiki_train: Optional[str], out_dir: Path) -> DataSplit:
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
        return load_wt103_v2_500m(wt_path, manifest_out=manifest_out)
    raise ValueError(f"Unknown split {split_name!r}; expected smoke, wt103_v2_64m, or wt103_v2_500m")


def _attach_clean_gate_metrics(
    rec: dict[str, Any],
    dump_path: Path,
    enc: EncodedSplit,
    sa_idx: ReversedSuffixArrayIndex,
    match_len_thresh: int,
    *,
    max_match_len: int = 64,
    precomputed_overlaps: Optional[np.ndarray] = None,
) -> None:
    if dump_path.is_file():
        f32 = np.fromfile(dump_path, dtype="<f4")
        rec["clean_gate_metrics"] = compute_clean_gate_metrics(
            f32,
            enc.gate_raw,
            enc.gate_docs,
            sa_idx,
            match_len_thresh=match_len_thresh,
            max_match_len=max_match_len,
            precomputed_overlaps=precomputed_overlaps,
        )


def _run_and_checkpoint_arm(
    predictor: Any,
    enc: EncodedSplit,
    dev_val_docs: list[np.ndarray],
    dev_val_raw: list[bytes],
    sa_idx: ReversedSuffixArrayIndex,
    dedup_match_len: int,
    split_name: str,
    arm_name: str,
    fit_secs: float,
    out_dir: Path,
    checkpoint_dir: Path,
    baseline_dump_path: Optional[Path],
    extra_meta: Optional[dict[str, Any]] = None,
    causality_probes: int = 32,
    max_match_len: int = 64,
    gate_overlaps: Optional[np.ndarray] = None,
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
    _attach_clean_gate_metrics(
        rec,
        dump_path,
        enc,
        sa_idx,
        dedup_match_len,
        max_match_len=max_match_len,
        precomputed_overlaps=gate_overlaps,
    )
    if extra_meta:
        rec["arm_meta"] = extra_meta
    _atomic_write_json(ckpt_path, rec)
    c_ws = float((rec.get("clean_gate_metrics") or {}).get("clean_fit_dedup", {}).get("ws_ppl", float("nan")))
    print(
        f"[step6b] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | dev_clean={dev_nats_b:.5f} | "
        f"raw_gate={rec['certified_nats_per_byte']:.5f} (ws_ppl={rec['whitespace_token_ppl']:.2f}) | "
        f"clean_ws_ppl={c_ws:.2f} | fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s | rss={rss:.2f} GiB",
        flush=True,
    )
    return rec, dump_path


def run_split(
    split_name: str,
    mode: str,
    data_dir: Path,
    wiki_train: Optional[str],
    out_dir: Path,
    checkpoint_dir: Path,
    device: str,
    results: dict[str, Any],
    *,
    resume: bool = True,
    wkn_max_order: Optional[int] = None,
) -> dict[str, Any]:
    """Execute Stage 6B in exact memory-safe order."""
    configure_determinism(20261127)
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 6 if mode == "smoke" else 32
    cfg = ACBLv2ScaleConfig.smoke(device=device) if mode == "smoke" else ACBLv2ScaleConfig.full(device=device)
    if wkn_max_order is not None:
        cfg.wkn_max_order = int(wkn_max_order)

    print(
        f"\n========== Step 6B Split: {split_name} (mode={mode}, V={vocab_size}, device={device}, rss={_rss_gb():.2f} GiB) ==========",
        flush=True,
    )
    split = _load_split(split_name, data_dir, wiki_train, out_dir)

    bpe_path = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
    if resume and bpe_path.is_file():
        bpe = ByteBPE.load(bpe_path)
        print(f"[step6b] Loaded cached ByteBPE V={bpe.vocab_size} from {bpe_path}", flush=True)
    else:
        t0 = time.perf_counter()
        # Default max_train_bytes=67_108_864 matches Run 10b bit-for-bit!
        bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
        bpe.save(bpe_path)
        print(
            f"[step6b] Trained ByteBPE V={bpe.vocab_size} in {time.perf_counter() - t0:.2f}s (rss={_rss_gb():.2f} GiB)",
            flush=True,
        )

    enc = split.encode_with_bpe(bpe)
    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise CertificationError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    n_dev_fit = len(dev_m5_fit)
    dev_val_raw_all = list(enc.dev_raw[n_dev_fit:]) if len(enc.dev_raw) > n_dev_fit else list(enc.dev_raw)
    piece_map = build_vocab_piece_map(bpe.vocab)

    # ---- Step 1: Build `sa_idx` FIRST & compute deterministic `fit_overlap_manifest` ----
    t_sa = time.perf_counter()
    sa_idx = ReversedSuffixArrayIndex(enc.fit_docs, bpe.vocab_size)
    sa_secs = time.perf_counter() - t_sa
    print(
        f"[step6b] Built ReversedSuffixArrayIndex ({sa_idx.nbytes / (1024**3):.2f} GiB) in {sa_secs:.1f}s (rss={_rss_gb():.2f} GiB)",
        flush=True,
    )

    dev_fit_clean, dev_fit_meta = filter_clean_docs(
        dev_m5_fit,
        sa_idx,
        max_frac=float(cfg.dedup_max_frac),
        match_len_thresh=int(cfg.dedup_match_len),
        max_match_len=int(cfg.ig_max_match_len),
    )
    dev_val_ov = compute_doc_fit_overlap(
        dev_m5_val, sa_idx, match_len_thresh=int(cfg.dedup_match_len), max_match_len=int(cfg.ig_max_match_len)
    )
    dev_val_clean, dev_val_meta = filter_clean_docs(
        dev_m5_val,
        sa_idx,
        max_frac=float(cfg.dedup_max_frac),
        match_len_thresh=int(cfg.dedup_match_len),
        max_match_len=int(cfg.ig_max_match_len),
        precomputed_overlaps=dev_val_ov,
    )
    dev_val_raw_clean = [dev_val_raw_all[int(i)] for i in dev_val_meta["kept_indices"]]

    gate_ov = compute_doc_fit_overlap(
        enc.gate_docs, sa_idx, match_len_thresh=int(cfg.dedup_match_len), max_match_len=int(cfg.ig_max_match_len)
    )
    dedup_manifest: dict[str, Any] = {
        "match_len_thresh": int(cfg.dedup_match_len),
        "max_frac": float(cfg.dedup_max_frac),
        "sa_build_secs": round(sa_secs, 2),
        "sa_nbytes": int(sa_idx.nbytes),
        "dev_fit_total_docs": len(dev_m5_fit),
        "dev_fit_clean_docs": len(dev_fit_clean),
        "dev_fit_clean_tokens": int(sum(len(d) for d in dev_fit_clean)),
        "dev_fit_meta": dev_fit_meta,
        "dev_val_total_docs": len(dev_m5_val),
        "dev_val_clean_docs": len(dev_val_clean),
        "dev_val_clean_tokens": int(sum(len(d) for d in dev_val_clean)),
        "dev_val_meta": dev_val_meta,
        "gate_total_docs": len(enc.gate_docs),
        "gate_clean_docs": int(np.sum(gate_ov <= float(cfg.dedup_max_frac))),
        "gate_strict_docs": int(np.sum(gate_ov <= 0.05)),
        "gate_overlap_max": float(gate_ov.max()) if len(gate_ov) > 0 else 0.0,
        "gate_overlap_mean": float(gate_ov.mean()) if len(gate_ov) > 0 else 0.0,
        "gate_doc_overlaps": [round(float(x), 6) for x in gate_ov],
    }
    _atomic_write_json(out_dir / "artifacts" / split_name / "fit_overlap_manifest.json", dedup_manifest)

    arms: dict[str, dict[str, Any]] = {}
    split_entry: dict[str, Any] = {
        "split_name": split_name,
        "vocab_size": bpe.vocab_size,
        "split_manifest": split.manifest,
        "dedup_manifest": {k: v for k, v in dedup_manifest.items() if k != "gate_doc_overlaps"},
        "piece_map_summary": {
            "n_pieces": int(piece_map.n_pieces),
            "n_mw_tokens": int(piece_map.is_mw.sum()),
            "n_shared_first": int(piece_map.n_shared_first),
            "n_shared_last": int(piece_map.n_shared_last),
        },
        "arms": arms,
        "kill_bars": {},
    }
    results["splits"][split_name] = split_entry

    def _save_progress() -> None:
        split_entry["kill_bars"] = evaluate_step6b_kill_bars(split_name, arms)
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_step6b_summary_markdown(results))

    def _load_ckpt(arm_name: str) -> Optional[dict[str, Any]]:
        ckpt_p = checkpoint_dir / split_name / f"{arm_name}.json"
        dump_p = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
        if resume and ckpt_p.is_file() and dump_p.is_file():
            rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if rec.get("passed_round_trip"):
                if "clean_gate_metrics" not in rec:
                    _attach_clean_gate_metrics(
                        rec,
                        dump_p,
                        enc,
                        sa_idx,
                        int(cfg.dedup_match_len),
                        max_match_len=int(cfg.ig_max_match_len),
                        precomputed_overlaps=gate_ov,
                    )
                    _atomic_write_json(ckpt_p, rec)
                print(f"[resume] Loaded cached arm {split_name}::{arm_name}", flush=True)
                return rec
        return None

    # ---- Step 2: Fit & certify `s6b_a_acbl_v2_stand` FIRST (clean deduped `dev`) -> free caches! ----
    t_acbl = time.perf_counter()
    acbl = ACBLv2ScalePredictor(cfg=cfg, vocab_bytes=bpe.vocab, name="s6b_a_acbl_v2_stand")
    acbl_weights_path = checkpoint_dir / split_name / "s6b_a_weights.npz"
    if resume and acbl.load_weights(acbl_weights_path, enc.fit_docs, bpe.vocab, piece_map=piece_map):
        acbl_fit_s = float(acbl.fit_diagnostics.get("fit_secs", time.perf_counter() - t_acbl))
        print(
            f"[resume] Loaded fitted ACBLv2ScalePredictor weights from {acbl_weights_path} "
            f"(fit_secs={acbl_fit_s:.1f}s, rss={_rss_gb():.2f} GiB)",
            flush=True,
        )
    else:
        acbl.fit(
            enc.fit_docs,
            dev_fit_clean,
            bpe.vocab_size,
            vocab_bytes=bpe.vocab,
            piece_map=piece_map,
            stage_ckpt_dir=checkpoint_dir / split_name,
            resume=resume,
        )
        acbl_fit_s = float(acbl.fit_diagnostics.get("fit_secs", time.perf_counter() - t_acbl))
        acbl.release_fit_caches()
        acbl.save_weights(acbl_weights_path)

    s6ba_dump_path = out_dir / "dumps" / f"{split_name}__s6b_a_acbl_v2_stand.f32"
    cached_a = _load_ckpt("s6b_a_acbl_v2_stand")
    if cached_a is not None:
        arms["s6b_a_acbl_v2_stand"] = cached_a
    else:
        arms["s6b_a_acbl_v2_stand"], s6ba_dump_path = _run_and_checkpoint_arm(
            acbl, enc, dev_val_clean, dev_val_raw_clean, sa_idx, int(cfg.dedup_match_len),
            split_name, "s6b_a_acbl_v2_stand", acbl_fit_s, out_dir, checkpoint_dir,
            baseline_dump_path=None,
            extra_meta={"diagnostics": acbl.fit_diagnostics},
            causality_probes=causality_probes,
            max_match_len=int(cfg.ig_max_match_len),
            gate_overlaps=gate_ov,
        )
    _save_progress()

    # ---- Step 3: Fit & certify `s2_b_sparse` on UNFILTERED `dev_m5_fit` (bit-exact Run 10b `100.82` parity!) ----
    t_s2b = time.perf_counter()
    m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
    m1 = ArticleCachePredictor(cfg=m1_cfg, name="s2_a_cache")
    m1.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2b_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2_b_sparse")
    s2b.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2b_fit_s = time.perf_counter() - t_s2b
    assert s2b.classes is not None and s2b.poe is not None

    s2b_dump_path = out_dir / "dumps" / f"{split_name}__s2_b_sparse.f32"
    cached_s2b = _load_ckpt("s2_b_sparse")
    if cached_s2b is not None:
        arms["s2_b_sparse"] = cached_s2b
    else:
        arms["s2_b_sparse"], s2b_dump_path = _run_and_checkpoint_arm(
            s2b, enc, dev_val_clean, dev_val_raw_clean, sa_idx, int(cfg.dedup_match_len),
            split_name, "s2_b_sparse", s2b_fit_s, out_dir, checkpoint_dir,
            baseline_dump_path=None,
            extra_meta={
                "n_tuned_scalars": s2b.n_tuned_scalars,
                "poe": s2b.poe.params_dict(),
                "k_levels": list(s2b.classes.k_levels),
            },
            causality_probes=causality_probes,
            max_match_len=int(cfg.ig_max_match_len),
            gate_overlaps=gate_ov,
        )

    # Backfill paired SE on `s6b_a_acbl_v2_stand` vs `s2_b_sparse` matching eval_harness.py:487-492 verbatim
    if s2b_dump_path.is_file() and s6ba_dump_path.is_file() and arms["s6b_a_acbl_v2_stand"].get("paired_vs_baseline") is None:
        a_f32 = np.fromfile(s2b_dump_path, dtype="<f4")
        b_f32 = np.fromfile(s6ba_dump_path, dtype="<f4")
        doc_bounds = np.concatenate([[0], np.cumsum([len(r) for r in enc.gate_raw], dtype=np.int64)])
        arms["s6b_a_acbl_v2_stand"]["paired_vs_baseline"] = paired_block_se(
            a_f32, b_f32, block_boundaries=doc_bounds if len(enc.gate_raw) >= 8 else None
        )
        _atomic_write_json(checkpoint_dir / split_name / "s6b_a_acbl_v2_stand.json", arms["s6b_a_acbl_v2_stand"])
    _save_progress()

    # Fit `s6b_wkn` (`WordBoundaryKNPredictor`, `max_order=4`, fit-only — no redundant standalone cert!)
    t_wkn = time.perf_counter()
    wkn_cfg = (
        WordBoundaryKNConfig.smoke(max_order=cfg.wkn_max_order)
        if mode == "smoke"
        else WordBoundaryKNConfig.full(max_order=cfg.wkn_max_order)
    )
    wkn = WordBoundaryKNPredictor(cfg=wkn_cfg, vocab_bytes=bpe.vocab, name="s6b_wkn")
    wkn.fit(enc.fit_docs, dev_fit_clean, bpe.vocab_size)
    wkn_fit_s = time.perf_counter() - t_wkn
    print(
        f"[step6b] Fit WordBoundaryKN (max_order={wkn_cfg.max_order}, n_pieces={piece_map.n_pieces}) "
        f"in {wkn_fit_s:.1f}s (rss={_rss_gb():.2f} GiB)",
        flush=True,
    )

    # ---- Step 4: Fit & certify `s6b_b_acbl_v2_gated` (336-param 5-expert combiner on clean deduped `dev`) ----
    t_b = time.perf_counter()
    combiner = ContextGated5ExpertCombinerPredictor(
        s2b=s2b,
        acbl=acbl,
        wkn=wkn,
        sa_idx=sa_idx,
        vocab_bytes=bpe.vocab,
        piece_map=piece_map,
        cfg=cfg,
        name="s6b_b_acbl_v2_gated",
    )
    combiner.fit(enc.fit_docs, dev_fit_clean, bpe.vocab_size, dev_val_docs=dev_val_clean)
    s6bb_fit_s = acbl_fit_s + s2b_fit_s + wkn_fit_s + sa_secs + (time.perf_counter() - t_b)

    s6bb_dump_path = out_dir / "dumps" / f"{split_name}__s6b_b_acbl_v2_gated.f32"
    cached_b = _load_ckpt("s6b_b_acbl_v2_gated")
    if cached_b is not None:
        arms["s6b_b_acbl_v2_gated"] = cached_b
    else:
        arms["s6b_b_acbl_v2_gated"], s6bb_dump_path = _run_and_checkpoint_arm(
            combiner, enc, dev_val_clean, dev_val_raw_clean, sa_idx, int(cfg.dedup_match_len),
            split_name, "s6b_b_acbl_v2_gated", s6bb_fit_s, out_dir, checkpoint_dir,
            baseline_dump_path=s2b_dump_path,
            extra_meta={"diagnostics": combiner.fit_diagnostics},
            causality_probes=causality_probes,
            max_match_len=int(cfg.ig_max_match_len),
            gate_overlaps=gate_ov,
        )
    _save_progress()

    # ---- Step 5: Fit & certify `s6b_c_acbl_v2_polish` (strictly convex polish on clean deduped `dev`) ----
    t_c = time.perf_counter()
    adapter = ResidualOutputPolish5ExpertPredictor(combiner=combiner, cfg=cfg, name="s6b_c_acbl_v2_polish")
    adapter.fit(enc.fit_docs, dev_fit_clean, bpe.vocab_size, dev_val_docs=dev_val_clean)
    s6bc_fit_s = s6bb_fit_s + (time.perf_counter() - t_c)

    cached_c = _load_ckpt("s6b_c_acbl_v2_polish")
    if cached_c is not None:
        arms["s6b_c_acbl_v2_polish"] = cached_c
    elif adapter.is_noop:
        s6bc_dump_path = out_dir / "dumps" / f"{split_name}__s6b_c_acbl_v2_polish.f32"
        shutil.copyfile(s6bb_dump_path, s6bc_dump_path)
        rec_c = json.loads(json.dumps(arms["s6b_b_acbl_v2_gated"]))
        rec_c["name"] = "s6b_c_acbl_v2_polish"
        rec_c["dump_path"] = str(s6bc_dump_path)
        rec_c["fit_secs"] = float(s6bc_fit_s)
        rec_c["rss_gb"] = round(_rss_gb(), 3)
        rec_c["arm_meta"] = {
            "is_noop_alias_of": "s6b_b_acbl_v2_gated",
            "diagnostics": adapter.fit_diagnostics,
        }
        _atomic_write_json(checkpoint_dir / split_name / "s6b_c_acbl_v2_polish.json", rec_c)
        arms["s6b_c_acbl_v2_polish"] = rec_c
        print(
            f"[step6b] {split_name} :: s6b_c_acbl_v2_polish (tier1) — NO-OP ALIAS of s6b_b_acbl_v2_gated "
            f"(eta=0.0, raw_ws_ppl={rec_c['whitespace_token_ppl']:.2f})",
            flush=True,
        )
    else:
        arms["s6b_c_acbl_v2_polish"], _ = _run_and_checkpoint_arm(
            adapter, enc, dev_val_clean, dev_val_raw_clean, sa_idx, int(cfg.dedup_match_len),
            split_name, "s6b_c_acbl_v2_polish", s6bc_fit_s, out_dir, checkpoint_dir,
            baseline_dump_path=s2b_dump_path,
            extra_meta={"diagnostics": adapter.fit_diagnostics},
            causality_probes=causality_probes,
            max_match_len=int(cfg.ig_max_match_len),
            gate_overlaps=gate_ov,
        )

    del adapter, combiner, wkn, s2b, m1, acbl, sa_idx
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    _save_progress()
    return split_entry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Abacus v2 Stage 6B runner (539 MB Scaled ACBL v2 + WordKN-4 + Fit-Deduped 5-Expert Infini-Gram)."
    )
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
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
        help="Comma-separated splits (default: smoke for --mode smoke; wt103_v2_500m for --mode full).",
    )
    p.add_argument("--wkn-max-order", type=int, default=None, help="Override WordBoundaryKN max n-gram order.")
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

    configure_determinism(20261127)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    elif args.mode == "smoke":
        splits = ["smoke"]
    else:
        splits = ["wt103_v2_500m"]

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "step": "step6b",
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
                wiki_train=args.wiki_train,
                out_dir=out_dir,
                checkpoint_dir=checkpoint_dir,
                device=device,
                results=results,
                resume=bool(args.resume),
                wkn_max_order=args.wkn_max_order,
            )
    except CertificationError as exc:
        print(f"abacus-v2 step6b: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_wall_secs"] = round(time.perf_counter() - t_all, 3)
    results["meta"]["final_rss_gb"] = round(_rss_gb(), 3)
    _atomic_write_json(out_dir / "results.json", results)
    summary_md = render_step6b_summary_markdown(results)
    _atomic_write_text(out_dir / "summary.md", summary_md)
    print(f"\n[step6b] Complete in {results['meta']['total_wall_secs']:.2f}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
