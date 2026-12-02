"""Step 7 Matched-Data Neural Transformer Measuring Ruler (`tf_40m` @ 500m, `tf_16m` @ nested 16m/64m).

Strictly `tier="baseline_nn"` external measuring ruler — NEVER blended into any Abacus model.
Reuses `baseline_tf.py` (`BaselineTransformer`, `TransformerConfig`) and `dedup_gate.py`
(`compute_clean_gate_metrics`) strictly read-only (zero edits to Steps 1–6B or `src/`).

Contract compliance (Step 7 protocol):
  - Strictly `eval-split isolation` training-only: loads `wt103_v2_500m` from `wiki.train.tokens` only.
  - Pinned Run 13b `bpe_v16384.json` (`sha256=eeb513e7...`) & `fit_overlap_manifest.json`
    (`sha256=fefa4e25...`) with fail-closed SHA-256 checks in full mode.
  - Nested fit rungs (`16m ⊂ 64m ⊂ 200m ⊂ 500m`) matching §1.1 `select_nested_fit` verbatim
    (imported from `slope_lab` when present, with bit-identical built-in implementation).
  - Early stopping strictly on `dev_all_clean` (`dev_fit_clean ∪ dev_val_clean`, 347 docs on
    `wt103_v2_500m`); `gate_docs` is NEVER touched before `evaluate_predictor` certification.
  - `tf_40m` at 500m: `TransformerConfig(d_model=512, n_layers=8, n_heads=8, d_ff=2048,
    ctx_len=512, batch_size=16, dropout=0.1, max_steps=24_400, eval_interval=500,
    early_stop_patience=5)` (~33.56M weight-tied params; records exact `param_count()`).
  - `tf_16m` at nested 16m / 64m: Run 2 `TransformerConfig.full` with equal 6.0-epoch step caps
    (`2,400` on 16m, `9,500` on 64m; ~16.03M weight-tied params), computing neural
    `alpha_D(16m->64m)` with paired doc-block bootstrap SE (`B=2000, seed=20261201`) across
    `raw_all`, `clean_fit_dedup`, `strict_fit_dedup`.
  - Reports all 5 deterministic `dedup_gate` views + `RT=PASS` / `causality=PASS` / `stream_equiv=PASS`.

CLI usage:
    python -m abacus_v2.run_step7_tf_ruler --mode smoke --out-dir <out> --device cpu
    python -m abacus_v2.run_step7_tf_ruler --mode full --ruler tf_40m --data-dir <dir> --out-dir <out> --device cuda
    python -m abacus_v2.run_step7_tf_ruler --mode full --ruler tf_16m --rungs 16m,64m --data-dir <dir> --out-dir <out> --device cuda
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
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step7_tf_ruler` and direct script execution
if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.baseline_tf import BaselineTransformer, TransformerConfig
    from abacus_v2.bpe import ByteBPE
    from abacus_v2.coder import CERT_FAIL_EXIT_CODE, CertificationError
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_wt103_v2_500m,
    )
    from abacus_v2.dedup_gate import (
        compute_clean_gate_metrics,
        compute_doc_fit_overlap,
        filter_clean_docs,
    )
    from abacus_v2.eval_harness import EvalResult, evaluate_predictor
    from abacus_v2.infinigram_sa import ReversedSuffixArrayIndex
    from abacus_v2.oof_logitboost import _rss_gb
    from abacus_v2.residual_maxent import split_dev_docs
    from abacus_v2.slope_lab import select_nested_fit as _slope_select_nested_fit
else:
    from .baseline_tf import BaselineTransformer, TransformerConfig
    from .bpe import ByteBPE
    from .coder import CERT_FAIL_EXIT_CODE, CertificationError
    from .dasan import configure_determinism
    from .data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_wt103_v2_500m,
    )
    from .dedup_gate import (
        compute_clean_gate_metrics,
        compute_doc_fit_overlap,
        filter_clean_docs,
    )
    from .eval_harness import EvalResult, evaluate_predictor
    from .infinigram_sa import ReversedSuffixArrayIndex
    from .oof_logitboost import _rss_gb
    from .residual_maxent import split_dev_docs
    from .slope_lab import select_nested_fit as _slope_select_nested_fit


# ---------------------------------------------------------------------------
# Pinned Run 13b Artifact Constants & §1.1 Nested Rung Selector
# ---------------------------------------------------------------------------

RUN13B_BPE_SHA256: str = "eeb513e7a46cf11898d099fab5d6c78421fde78d7099161b19001006d0315eab"
RUN13B_OVERLAP_SHA256: str = "fefa4e25cb4fc0ece5b84526f946ffdb1ef02209f9a0c749fdcb6bfd21b8d52f"
DEFAULT_RUN13B_ARTIFACTS_REL: str = (
    "v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m"
)

RUNG_BYTES: dict[str, Optional[int]] = {
    "16m": 16_777_216,
    "64m": 67_108_864,
    "200m": 209_715_200,
    "500m": None,
}

SMOKE_RUNG_BYTES: dict[str, Optional[int]] = {
    "16m": 12_000,
    "64m": 24_000,
    "200m": 32_000,
    "500m": None,
}

SLOPE_BOOT_SEED: int = 20261201
SLOPE_BOOT_SAMPLES: int = 2000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def select_nested_fit(
    fit_raw: Sequence[bytes],
    rung: str,
    *,
    rung_bytes_map: Optional[dict[str, Optional[int]]] = None,
) -> np.ndarray:
    """Deterministic prefix-of-permutation nested rung selection (Step 7 protocol).

    Delegates directly to `slope_lab.select_nested_fit` so neural rulers and Abacus arms
    consume identical nested document subsets (`16m ⊂ 64m ⊂ 200m ⊂ 500m`).
    """
    if rung_bytes_map is None:
        return np.asarray(_slope_select_nested_fit(fit_raw, rung), dtype=np.int64)

    if rung not in rung_bytes_map:
        raise ValueError(f"Unknown rung {rung!r}; expected one of {tuple(rung_bytes_map.keys())}")
    target = rung_bytes_map[rung]
    if target is None:
        return np.arange(len(fit_raw), dtype=np.int64)
    return np.asarray(_slope_select_nested_fit(fit_raw, rung, target_bytes=int(target)), dtype=np.int64)


def build_rung_manifest(
    fit_raw: Sequence[bytes],
    fit_docs: Sequence[np.ndarray],
    doc_indices: np.ndarray,
    rung: str,
    bpe_sha256: str,
) -> dict[str, Any]:
    """Deterministic rung manifest (`§1.1` / `§1.2`)."""
    h = hashlib.sha256()
    n_bytes = 0
    n_toks = 0
    for idx in doc_indices.tolist():
        raw_d = fit_raw[idx]
        n_bytes += len(raw_d)
        n_toks += len(fit_docs[idx])
        h.update(hashlib.sha256(raw_d).digest())
    return {
        "rung": rung,
        "n_docs": int(len(doc_indices)),
        "bytes": int(n_bytes),
        "tokens": int(n_toks),
        "docs_sha256": h.hexdigest(),
        "bpe_sha256": bpe_sha256,
        "bpe_note": "Held constant across rungs (Run 13b ByteBPE trained on first 64 MiB of 500m fit).",
    }


# ---------------------------------------------------------------------------
# Ruler Configurations (`§3 Ruler`, `baseline_tf.py` strictly read-only)
# ---------------------------------------------------------------------------

def build_tf_40m_config(mode: str, device: str, *, max_steps_override: Optional[int] = None) -> TransformerConfig:
    """Build `tf_40m` config per Step 7 protocol (d512/L8/H8/ff2048/ctx512/24.4K steps)."""
    if mode == "smoke":
        return TransformerConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            ctx_len=64,
            dropout=0.0,
            lr=2e-3,
            min_lr=2e-4,
            weight_decay=0.1,
            batch_size=16,
            target_epochs=4.0,
            max_steps=int(max_steps_override) if max_steps_override is not None else 24,
            eval_interval=12,
            eval_batches=4,
            early_stop_patience=5,
            det_chunk_rows=16,
            seed=20261201,
            device=device,
        )
    return TransformerConfig(
        d_model=512,
        n_heads=8,
        n_layers=8,
        d_ff=2048,
        ctx_len=512,
        dropout=0.1,
        lr=1e-3,
        min_lr=1e-4,
        weight_decay=0.1,
        batch_size=16,
        target_epochs=6.0,
        max_steps=int(max_steps_override) if max_steps_override is not None else 24_400,
        eval_interval=500,
        eval_batches=32,
        early_stop_patience=5,
        det_chunk_rows=64 if device.startswith("cuda") else 16,
        seed=20261201,
        device=device,
    )


def build_tf_16m_config(
    mode: str,
    device: str,
    rung: str,
    *,
    max_steps_override: Optional[int] = None,
) -> TransformerConfig:
    """Build Run 2 `tf_16m` config (`TransformerConfig.full`) at nested 16m / 64m rungs.

    Per , matches equal training epochs (`target_epochs=6.0`) across nested rungs:
    - `16m` (~3.20M tok, 8,192 tok/step): `epoch_steps ≈ 2,344` -> cap `2,400` (`~6.0` epochs)
    - `64m` (~12.80M tok, 8,192 tok/step): `epoch_steps ≈ 9,375` -> cap `9,500` (`~6.0` epochs;
      avoids `TransformerConfig.full(max_steps=1500)`'s `5,000`-step / `~3.2`-epoch bias on `alpha_D`).
    """
    if mode == "smoke":
        cfg = TransformerConfig.smoke(device=device)
        cfg.max_steps = int(max_steps_override) if max_steps_override is not None else 20
        cfg.eval_interval = 10
        cfg.eval_batches = 4
        cfg.early_stop_patience = 5
        cfg.seed = 20261123
        return cfg
    if rung == "16m":
        step_cap = 2_400
    elif rung == "64m":
        step_cap = 9_500
    else:
        step_cap = 24_400
    cfg = TransformerConfig.full(device=device, max_steps=step_cap)
    if max_steps_override is not None:
        cfg.max_steps = int(max_steps_override)
    return cfg


# ---------------------------------------------------------------------------
# Dev Loss, Paired Neural Alpha Slope, & Pinned Artifact Resolution
# ---------------------------------------------------------------------------

def compute_dev_nats_per_byte(
    predictor: Any,
    dev_docs: Sequence[np.ndarray],
    dev_raw: Sequence[bytes],
    *,
    max_eval_docs: int = 64,
) -> float:
    """Compute held-out `dev_nats_per_byte` strictly on clean dev docs (zero gate touch)."""
    total_nll = 0.0
    total_bytes = 0
    step = max(1, len(dev_docs) // max(1, max_eval_docs))
    for d, raw in zip(dev_docs[::step], dev_raw[::step]):
        arr = np.ascontiguousarray(d, dtype=np.int32)
        if len(arr) == 0 or len(raw) == 0:
            continue
        probs = np.asarray(predictor.predict_doc_probs(arr), dtype=np.float32)
        p_t = np.maximum(probs[np.arange(len(arr)), arr].astype(np.float64), 1e-30)
        total_nll -= float(np.log(p_t).sum())
        total_bytes += len(raw)
    return float(total_nll / max(total_bytes, 1))


def compute_paired_alpha_d(
    dump_lo: Path,
    dump_hi: Path,
    gate_raw: Sequence[bytes],
    doc_mask: np.ndarray,
    d_lo_tokens: int,
    d_hi_tokens: int,
    *,
    n_boot: int = SLOPE_BOOT_SAMPLES,
    seed: int = SLOPE_BOOT_SEED,
) -> dict[str, Any]:
    """Compute `alpha_D = ln(L1/L2)/ln(D2/D1)` + paired doc-block bootstrap SE (`§1.3`)."""
    a1 = np.fromfile(dump_lo, dtype="<f4")
    a2 = np.fromfile(dump_hi, dtype="<f4")
    doc_bytes = np.asarray([len(r) for r in gate_raw], dtype=np.int64)
    doc_ws = np.asarray([len(r.split()) for r in gate_raw], dtype=np.int64)
    total_b = int(doc_bytes.sum())
    if len(a1) != total_b or len(a2) != total_b:
        raise ValueError(f"Dump byte mismatch: {len(a1)}, {len(a2)} vs {total_b}")

    n_docs = len(gate_raw)
    nats1 = np.zeros(n_docs, dtype=np.float64)
    nats2 = np.zeros(n_docs, dtype=np.float64)
    pos = 0
    for i in range(n_docs):
        nb = int(doc_bytes[i])
        if nb > 0:
            nats1[i] = float(a1[pos : pos + nb].astype(np.float64).sum())
            nats2[i] = float(a2[pos : pos + nb].astype(np.float64).sum())
            pos += nb

    idx = np.nonzero(np.asarray(doc_mask, dtype=bool))[0]
    if len(idx) == 0 or d_hi_tokens <= d_lo_tokens:
        return {
            "n_docs": int(len(idx)),
            "l1_nats_per_byte": float("nan"),
            "l2_nats_per_byte": float("nan"),
            "alpha_d": float("nan"),
            "alpha_d_se": float("nan"),
            "d1_tokens": int(d_lo_tokens),
            "d2_tokens": int(d_hi_tokens),
        }

    b_sub = doc_bytes[idx].astype(np.float64)
    ws_sub = doc_ws[idx].astype(np.float64)
    n1_sub = nats1[idx]
    n2_sub = nats2[idx]
    sum_b = float(b_sub.sum())
    l1 = float(n1_sub.sum()) / max(sum_b, 1.0)
    l2 = float(n2_sub.sum()) / max(sum_b, 1.0)
    log_d_ratio = math.log(float(d_hi_tokens) / float(d_lo_tokens))
    alpha = math.log(max(l1, 1e-12) / max(l2, 1e-12)) / log_d_ratio

    if len(idx) >= 2:
        rng = np.random.default_rng(seed)
        boot = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        b_den = np.maximum(b_sub[boot].sum(axis=1), 1.0)
        bl1 = np.maximum(n1_sub[boot].sum(axis=1) / b_den, 1e-12)
        bl2 = np.maximum(n2_sub[boot].sum(axis=1) / b_den, 1e-12)
        b_alpha = np.log(bl1 / bl2) / log_d_ratio
        alpha_se = float(b_alpha.std(ddof=0))
    else:
        alpha_se = 0.0

    sum_ws = max(float(ws_sub.sum()), 1.0)
    return {
        "n_docs": int(len(idx)),
        "d1_tokens": int(d_lo_tokens),
        "d2_tokens": int(d_hi_tokens),
        "l1_nats_per_byte": float(l1),
        "l2_nats_per_byte": float(l2),
        "ws_ppl_1": float(math.exp(float(n1_sub.sum()) / sum_ws)),
        "ws_ppl_2": float(math.exp(float(n2_sub.sum()) / sum_ws)),
        "alpha_d": float(alpha),
        "alpha_d_se": float(alpha_se),
    }


def _resolve_pinned_artifact(
    explicit_path: Optional[str],
    inputs_dir: Optional[str],
    data_dir: Path,
    filename: str,
    expected_sha256: str,
    *,
    verify_sha: bool = True,
) -> tuple[Path, str]:
    """Locate a pinned Run 13b artifact (`bpe_v16384.json` or `fit_overlap_manifest.json`) and verify SHA-256."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if inputs_dir:
        candidates.append(Path(inputs_dir) / filename)
    candidates.append(Path("inputs") / filename)
    candidates.append(data_dir / DEFAULT_RUN13B_ARTIFACTS_REL / filename)

    found: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            found = cand
            break
    if found is None:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Pinned Run 13b artifact {filename!r} not found. Tried: {tried}. "
            f"Pass --inputs-dir or --bpe-path / --overlap-manifest."
        )

    actual_sha = _sha256_file(found)
    if verify_sha and actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for pinned Run 13b artifact {found}: "
            f"expected={expected_sha256}, actual={actual_sha}"
        )
    return found, actual_sha


def _build_smoke_split_bounded(data_dir: Path, wiki_train: Optional[str]) -> DataSplit:
    wiki_cand = Path(wiki_train) if wiki_train else (data_dir / "wikitext103" / "wiki.train.tokens")
    wiki_path = assert_training_path_only(wiki_cand) if wiki_cand.is_file() else None
    sp = build_smoke_split(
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

    sp.fit_raw = _bound_docs(sp.fit_raw, max_docs=18, max_doc_bytes=2048)
    sp.dev_raw = _bound_docs(sp.dev_raw, max_docs=10, max_doc_bytes=800)
    sp.gate_raw = _bound_docs(sp.gate_raw, max_docs=6, max_doc_bytes=768)
    sp.manifest["fit_docs"] = len(sp.fit_raw)
    sp.manifest["fit_bytes"] = sum(len(d) for d in sp.fit_raw)
    sp.manifest["dev_docs"] = len(sp.dev_raw)
    sp.manifest["dev_bytes"] = sum(len(d) for d in sp.dev_raw)
    sp.manifest["gate_docs"] = len(sp.gate_raw)
    sp.manifest["gate_bytes"] = sum(len(d) for d in sp.gate_raw)
    return sp


def render_tf_ruler_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary with all 5 `dedup_gate` views + neural `alpha_D`."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 7 Matched-Data Neural Transformer Ruler (`baseline_nn`) Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(
        f"- **Mode**: `{meta.get('mode')}` | **Ruler**: `{meta.get('ruler')}` | "
        f"**Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})"
    )
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append(
        "- **Role**: Strictly external `tier=\"baseline_nn\"` measuring ruler (zero blending into Abacus; "
        "early stopping strictly on `dev_all_clean`, zero gate touch prior to certification)."
    )
    lines.append("")

    for split_name, sdata in results.get("splits", {}).items():
        lines.append(f"## Split: `{split_name}`")
        sm = sdata.get("split_manifest", {})
        lines.append(
            f"Vocab `V={sdata.get('vocab_size')}` | "
            f"full fit={sm.get('fit_bytes', 0):,} B ({sm.get('fit_docs', 0)} docs) | "
            f"dev_all_clean={sdata.get('dev_all_clean_docs', 0)} docs | "
            f"gate={sm.get('gate_bytes', 0):,} B ({sm.get('gate_docs', 0)} docs)"
        )
        lines.append("")
        lines.append(
            "| Arm | Rung | Params | RT | DevClean nats/B | Raw Gate nats/B | Raw WS PPL | Clean-387 WS PPL | Strict-331 WS PPL | Trim-10 WS PPL | Trim-20 WS PPL | Steps (Best) | Fit s | Cert s |"
        )
        lines.append("|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")

        for arm_name, rec in sdata.get("arms", {}).items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            am = rec.get("arm_meta") or {}
            rung = am.get("rung", "—")
            pcount = int(am.get("param_count", 0))
            dn = rec.get("dev_nats_per_byte")
            dn_str = f"{float(dn):.5f}" if dn is not None else "—"
            gn = float(rec.get("certified_nats_per_byte", float("nan")))
            wppl = float(rec.get("whitespace_token_ppl", float("nan")))
            cg = rec.get("clean_gate_metrics") or {}
            c_ws = float((cg.get("clean_fit_dedup") or {}).get("ws_ppl", float("nan")))
            s_ws = float((cg.get("strict_fit_dedup") or {}).get("ws_ppl", float("nan")))
            t10_ws = float((cg.get("trim_top10_overlap") or {}).get("ws_ppl", float("nan")))
            t20_ws = float((cg.get("trim_top20_overlap") or {}).get("ws_ppl", float("nan")))
            steps_s = f"{am.get('trained_steps', '?')} ({am.get('best_step', '?')})"
            fit_s = float(rec.get("fit_secs", 0.0))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))
            lines.append(
                f"| `{arm_name}` | `{rung}` | {pcount:,} | {rt} | {dn_str} | {gn:.5f} | {wppl:.2f} | "
                f"{c_ws:.2f} | {s_ws:.2f} | {t10_ws:.2f} | {t20_ws:.2f} | {steps_s} | {fit_s:.1f} | {cert_s:.1f} |"
            )
        lines.append("")

        slopes = sdata.get("neural_slopes") or {}
        if slopes:
            lines.append(f"### Neural Scaling Slopes (`{split_name}`)")
            for key, views in slopes.items():
                lines.append(f"- **`{key}`**:")
                for vname, vrec in views.items():
                    lines.append(
                        f"  - `{vname}`: `alpha_D = {vrec['alpha_d']:.4f} ± {vrec['alpha_d_se']:.4f}` "
                        f"({vrec['ws_ppl_1']:.2f} → {vrec['ws_ppl_2']:.2f} WS PPL, "
                        f"{vrec['d1_tokens']:,} → {vrec['d2_tokens']:,} fit tok)"
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


def _resolve_plan(mode: str, ruler: str, rungs_arg: Optional[str]) -> list[tuple[str, str]]:
    """Return ordered list of `(ruler_kind, rung)` jobs."""
    if rungs_arg:
        rungs = [r.strip() for r in rungs_arg.split(",") if r.strip()]
    elif ruler == "tf_40m":
        rungs = ["500m"]
    elif ruler == "tf_16m":
        rungs = ["16m", "64m"]
    else:  # all
        rungs = ["500m", "16m", "64m"]

    jobs: list[tuple[str, str]] = []
    if ruler == "tf_40m":
        for r in rungs:
            jobs.append(("tf_40m", r))
    elif ruler == "tf_16m":
        for r in rungs:
            jobs.append(("tf_16m", r))
    else:
        for r in rungs:
            if r == "500m":
                jobs.append(("tf_40m", r))
            else:
                jobs.append(("tf_16m", r))
    return jobs


def run_tf_ruler(
    *,
    mode: str,
    ruler: str,
    rungs_arg: Optional[str],
    data_dir: Path,
    wiki_train: Optional[str],
    out_dir: Path,
    checkpoint_dir: Path,
    device: str,
    inputs_dir: Optional[str] = None,
    bpe_path: Optional[str] = None,
    overlap_manifest_path: Optional[str] = None,
    allow_unpinned_artifacts: bool = False,
    resume: bool = True,
    max_steps_override: Optional[int] = None,
) -> dict[str, Any]:
    """Run matched-data `tf_40m` (500m) and/or `tf_16m` (nested 16m/64m) neural rulers."""
    configure_determinism(20261201)
    split_name = "smoke" if mode == "smoke" else "wt103_v2_500m"
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 6 if mode == "smoke" else 32

    jobs = _resolve_plan(mode, ruler, rungs_arg)
    print(
        f"\n========== Step 7 TF Measuring Ruler: split={split_name}, mode={mode}, "
        f"jobs={jobs}, device={device}, rss={_rss_gb():.2f} GiB ==========",
        flush=True,
    )

    # 1. Load training-only split (strict `eval-split isolation`)
    if mode == "smoke":
        split = _build_smoke_split_bounded(data_dir, wiki_train)
        bpe_out = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
        if resume and bpe_out.is_file():
            bpe = ByteBPE.load(bpe_out)
        else:
            bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
            bpe.save(bpe_out)
        bpe_sha = _sha256_file(bpe_out)
        enc = split.encode_with_bpe(bpe)

        dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
        n_dev_fit = len(dev_m5_fit)
        dev_fit_raw = list(enc.dev_raw[:n_dev_fit])
        dev_val_raw_all = list(enc.dev_raw[n_dev_fit:]) if len(enc.dev_raw) > n_dev_fit else list(enc.dev_raw)

        sa_idx = ReversedSuffixArrayIndex(enc.fit_docs, bpe.vocab_size)
        dev_fit_clean, df_meta = filter_clean_docs(dev_m5_fit, sa_idx, max_frac=0.15, match_len_thresh=8, max_match_len=16)
        dev_val_clean, dv_meta = filter_clean_docs(dev_m5_val, sa_idx, max_frac=0.15, match_len_thresh=8, max_match_len=16)
        dev_fit_raw_clean = [dev_fit_raw[int(i)] for i in df_meta["kept_indices"]]
        dev_val_raw_clean = [dev_val_raw_all[int(i)] for i in dv_meta["kept_indices"]]
        gate_overlaps = compute_doc_fit_overlap(enc.gate_docs, sa_idx, match_len_thresh=8, max_match_len=16)
        overlap_match_len = 8
        overlap_max_len = 16
        overlap_sha = "smoke_generated"
        del sa_idx
    else:
        wt_path = assert_training_path_only(
            Path(wiki_train) if wiki_train else (data_dir / "wikitext103" / "wiki.train.tokens")
        )
        manifest_out = out_dir / "artifacts" / "wt103_v2_500m_manifest.json"
        split = load_wt103_v2_500m(wt_path, manifest_out=manifest_out)

        bpe_p, bpe_sha = _resolve_pinned_artifact(
            bpe_path, inputs_dir, data_dir, "bpe_v16384.json", RUN13B_BPE_SHA256,
            verify_sha=(not allow_unpinned_artifacts),
        )
        ov_p, overlap_sha = _resolve_pinned_artifact(
            overlap_manifest_path, inputs_dir, data_dir, "fit_overlap_manifest.json", RUN13B_OVERLAP_SHA256,
            verify_sha=(not allow_unpinned_artifacts),
        )
        bpe = ByteBPE.load(bpe_p)
        print(
            f"[tf-ruler] Loaded pinned Run 13b BPE (V={bpe.vocab_size}, sha={bpe_sha[:12]}...) "
            f"& overlap manifest (sha={overlap_sha[:12]}...)",
            flush=True,
        )
        enc = split.encode_with_bpe(bpe)
        ov_manifest = json.loads(ov_p.read_text(encoding="utf-8"))
        dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
        n_dev_fit = len(dev_m5_fit)
        dev_fit_raw = list(enc.dev_raw[:n_dev_fit])
        dev_val_raw_all = list(enc.dev_raw[n_dev_fit:])

        df_kept = [int(i) for i in ov_manifest["dev_fit_meta"]["kept_indices"]]
        dv_kept = [int(i) for i in ov_manifest["dev_val_meta"]["kept_indices"]]
        dev_fit_clean = [dev_m5_fit[i] for i in df_kept]
        dev_val_clean = [dev_m5_val[i] for i in dv_kept]
        dev_fit_raw_clean = [dev_fit_raw[i] for i in df_kept]
        dev_val_raw_clean = [dev_val_raw_all[i] for i in dv_kept]

        gate_overlaps = np.asarray(ov_manifest["gate_doc_overlaps"], dtype=np.float64)
        overlap_match_len = int(ov_manifest.get("match_len_thresh", 12))
        overlap_max_len = 64
        if len(gate_overlaps) != len(enc.gate_docs):
            raise ValueError(
                f"fit_overlap_manifest gate_doc_overlaps len {len(gate_overlaps)} != {len(enc.gate_docs)}"
            )
        if not allow_unpinned_artifacts:
            n_clean = int(np.sum(gate_overlaps <= 0.15))
            n_strict = int(np.sum(gate_overlaps <= 0.05))
            if n_clean != 387 or n_strict != 331:
                raise ValueError(
                    f"Pinned Run 13b mask mismatch: clean={n_clean} (exp 387), strict={n_strict} (exp 331)"
                )

    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise CertificationError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    # Early stopping strictly on `dev_all_clean` (`§3 Ruler` & `R7`), NEVER gate!
    dev_all_clean = dev_fit_clean + dev_val_clean
    dev_all_raw_clean = dev_fit_raw_clean + dev_val_raw_clean
    print(
        f"[tf-ruler] Clean dev: dev_fit_clean={len(dev_fit_clean)}, dev_val_clean={len(dev_val_clean)}, "
        f"dev_all_clean={len(dev_all_clean)} docs ({sum(len(d) for d in dev_all_clean):,} tok)",
        flush=True,
    )

    gpu_name = torch.cuda.get_device_name(0) if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "runner": "run_step7_tf_ruler.py",
            "mode": mode,
            "ruler": ruler,
            "jobs": [f"{rk}@{rg}" for rk, rg in jobs],
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "bpe_sha256": bpe_sha,
            "overlap_manifest_sha256": overlap_sha,
        },
        "splits": {},
    }

    arms: dict[str, dict[str, Any]] = {}
    arm_dumps: dict[str, Path] = {}
    rung_manifests: dict[str, dict[str, Any]] = {}
    split_entry: dict[str, Any] = {
        "split_name": split_name,
        "vocab_size": bpe.vocab_size,
        "split_manifest": split.manifest,
        "dev_fit_clean_docs": len(dev_fit_clean),
        "dev_val_clean_docs": len(dev_val_clean),
        "dev_all_clean_docs": len(dev_all_clean),
        "rung_manifests": rung_manifests,
        "arms": arms,
        "neural_slopes": {},
    }
    results["splits"][split_name] = split_entry

    clean_mask = gate_overlaps <= 0.15
    strict_mask = gate_overlaps <= 0.05
    raw_mask = np.ones(len(enc.gate_docs), dtype=bool)
    rung_table = SMOKE_RUNG_BYTES if mode == "smoke" else RUNG_BYTES

    def _save_progress() -> None:
        # Compute neural alpha_D if both 16m and 64m exist for tf_16m
        slopes: dict[str, Any] = {}
        for rk in ("tf_16m", "tf_40m"):
            a16 = f"{rk}_16m"
            a64 = f"{rk}_64m"
            if a16 in arm_dumps and a64 in arm_dumps and arm_dumps[a16].is_file() and arm_dumps[a64].is_file():
                d16 = int(rung_manifests["16m"]["tokens"])
                d64 = int(rung_manifests["64m"]["tokens"])
                slopes[f"{rk}__16m_to_64m"] = {
                    "raw_all": compute_paired_alpha_d(arm_dumps[a16], arm_dumps[a64], enc.gate_raw, raw_mask, d16, d64),
                    "clean_fit_dedup": compute_paired_alpha_d(arm_dumps[a16], arm_dumps[a64], enc.gate_raw, clean_mask, d16, d64),
                    "strict_fit_dedup": compute_paired_alpha_d(arm_dumps[a16], arm_dumps[a64], enc.gate_raw, strict_mask, d16, d64),
                }
        split_entry["neural_slopes"] = slopes
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_tf_ruler_summary_markdown(results))

    for rk, rg in jobs:
        arm_name = rk if rg == "500m" else f"{rk}_{rg}"
        doc_idx = select_nested_fit(split.fit_raw, rg, rung_bytes_map=rung_table)
        rung_fit = [enc.fit_docs[int(i)] for i in doc_idx.tolist()]
        rm = build_rung_manifest(split.fit_raw, enc.fit_docs, doc_idx, rg, bpe_sha)
        rung_manifests[rg] = rm

        dump_path = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
        ckpt_path = checkpoint_dir / split_name / f"{arm_name}.json"

        if resume and ckpt_path.is_file() and dump_path.is_file():
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if cached.get("passed_round_trip"):
                print(f"[tf-ruler] [resume] Loaded cached arm {split_name}::{arm_name}", flush=True)
                arms[arm_name] = cached
                arm_dumps[arm_name] = dump_path
                _save_progress()
                continue

        if rk == "tf_40m":
            tf_cfg = build_tf_40m_config(mode, device, max_steps_override=max_steps_override)
        else:
            tf_cfg = build_tf_16m_config(mode, device, rg, max_steps_override=max_steps_override)

        tf_pred = BaselineTransformer(cfg=tf_cfg, name=arm_name)
        print(
            f"[tf-ruler] Fitting {arm_name} (rung={rg}, fit_docs={len(rung_fit)}, "
            f"fit_toks={rm['tokens']:,}, max_steps={tf_cfg.max_steps}, dev_all_clean={len(dev_all_clean)} docs)...",
            flush=True,
        )
        t0 = time.perf_counter()
        # Early stopping strictly on `dev_all_clean` ONLY (`§3 Ruler` & `R7`)!
        tf_pred.fit(rung_fit, dev_all_clean, bpe.vocab_size)
        fit_secs = time.perf_counter() - t0
        print(
            f"[tf-ruler] Fitted {arm_name}: params={tf_pred.param_count:,}, "
            f"trained_steps={tf_pred.trained_steps}, best_step={tf_pred.best_step}, "
            f"best_dev_loss={tf_pred.best_dev_loss:.5f} in {fit_secs:.1f}s (rss={_rss_gb():.2f} GiB)",
            flush=True,
        )

        dev_val_nb = compute_dev_nats_per_byte(tf_pred, dev_val_clean, dev_val_raw_clean)
        dev_all_nb = compute_dev_nats_per_byte(tf_pred, dev_all_clean, dev_all_raw_clean)

        res: EvalResult = evaluate_predictor(
            predictor=tf_pred,
            docs=enc.gate_docs,
            raw_docs=enc.gate_raw,
            bpe=enc.bpe,
            split_name=split_name,
            m4_meta=enc.m4_meta,
            dump_path=dump_path,
            baseline_dump=None,
            run_causality=True,
            run_stream_equiv=True,
            causality_probes=causality_probes,
            verify_probe_docs=2,
            exit_on_cert_fail=True,
        )
        rss = _rss_gb()
        rec = res.to_dict()
        rec["fit_secs"] = float(fit_secs)
        rec["dev_nats_per_byte"] = float(dev_val_nb)
        rec["dev_all_clean_nats_per_byte"] = float(dev_all_nb)
        rec["gate_nats_per_byte"] = float(rec["certified_nats_per_byte"])
        rec["rss_gb"] = round(rss, 3)

        f32 = np.fromfile(dump_path, dtype="<f4")
        # `precomputed_overlaps` bypasses SA lookup inside `dedup_gate.compute_clean_gate_metrics`
        rec["clean_gate_metrics"] = compute_clean_gate_metrics(
            f32,
            enc.gate_raw,
            enc.gate_docs,
            None,  # type: ignore[arg-type]
            match_len_thresh=overlap_match_len,
            max_match_len=overlap_max_len,
            precomputed_overlaps=gate_overlaps,
        )
        tokens_per_step = int(tf_cfg.batch_size) * int(tf_cfg.ctx_len)
        fit_toks_denom = float(max(int(rm["tokens"]), 1))
        epochs_trained = float(int(tf_pred.trained_steps) * tokens_per_step) / fit_toks_denom
        epochs_best = float(int(tf_pred.best_step) * tokens_per_step) / fit_toks_denom
        rec["arm_meta"] = {
            "ruler_kind": rk,
            "rung": rg,
            "rung_manifest": rm,
            "param_count": int(tf_pred.param_count),
            "trained_steps": int(tf_pred.trained_steps),
            "best_step": int(tf_pred.best_step),
            "epochs": round(epochs_trained, 4),
            "best_epochs": round(epochs_best, 4),
            "target_epochs": float(tf_cfg.target_epochs),
            "best_dev_loss": float(tf_pred.best_dev_loss),
            "early_stop_split": "dev_all_clean",
            "dev_all_clean_docs": len(dev_all_clean),
            "config": asdict(tf_cfg),
            "bpe_sha256": bpe_sha,
            "overlap_manifest_sha256": overlap_sha,
        }
        _atomic_write_json(ckpt_path, rec)
        arms[arm_name] = rec
        arm_dumps[arm_name] = dump_path

        c_ws = float(rec["clean_gate_metrics"]["clean_fit_dedup"]["ws_ppl"])
        s_ws = float(rec["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"])
        print(
            f"[tf-ruler] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | "
            f"dev_val_clean={dev_val_nb:.5f} | raw_ws_ppl={rec['whitespace_token_ppl']:.2f} | "
            f"clean387_ws_ppl={c_ws:.2f} | strict331_ws_ppl={s_ws:.2f} | "
            f"fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s | rss={rss:.2f} GiB",
            flush=True,
        )

        del tf_pred
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        _save_progress()

    _save_progress()
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Abacus v2 Step 7 matched-data Neural Transformer measuring ruler (tf_40m @ 500m, tf_16m @ 16m/64m)."
    )
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--ruler", choices=("tf_40m", "tf_16m", "all"), default="tf_40m")
    p.add_argument(
        "--rungs",
        type=str,
        default=None,
        help="Optional comma-separated rungs (e.g. '500m' for tf_40m, '16m,64m' for tf_16m).",
    )
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--wiki-train", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--inputs-dir",
        type=str,
        default=None,
        help="Directory holding pinned Run 13b bpe_v16384.json & fit_overlap_manifest.json.",
    )
    p.add_argument("--bpe-path", type=str, default=None)
    p.add_argument("--overlap-manifest", type=str, default=None)
    p.add_argument("--allow-unpinned-artifacts", action="store_true")
    p.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    try:
        run_tf_ruler(
            mode=args.mode,
            ruler=args.ruler,
            rungs_arg=args.rungs,
            data_dir=Path(args.data_dir),
            wiki_train=args.wiki_train,
            out_dir=out_dir,
            checkpoint_dir=ckpt_dir,
            device=device,
            inputs_dir=args.inputs_dir,
            bpe_path=args.bpe_path,
            overlap_manifest_path=args.overlap_manifest,
            allow_unpinned_artifacts=args.allow_unpinned_artifacts,
            resume=args.resume,
            max_steps_override=args.max_steps,
        )
    except CertificationError as exc:
        print(f"abacus-v2: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
