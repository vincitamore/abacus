"""Step 7 Shared Multi-Scale Slope Lab (`slope_lab.py`, contract v2 LOCKED ).

Strictly Tier-1 / zero edits to `src/` or Steps 1–6B files:
1. Nested Rungs (`RUNG_BYTES`, `select_nested_fit`, `build_rung_manifest`):
   - Prefix of deterministic SHA-256 document permutation strictly inside `wt103_v2_500m.fit_raw`,
     guaranteeing `16m ⊂ 64m ⊂ 200m ⊂ 500m` and byte-exact reproducibility.
2. Pinned Shared Context (`SlopeContext`, `load_slope_context`, `build_smoke_slope_context`,
   `rung_fit_docs`, `lazy_sa_index`, `certify_arm`, `save_acbl_v2_weights`, `load_acbl_v2_weights`):
   - Reuses Run 13b's pinned `bpe_v16384.json` (fail-closed SHA-256 `eeb513e7...`) and
     `fit_overlap_manifest.json` (`387` clean / `331` strict gate docs fixed across rungs) with
     ZERO SA rebuild on load.
3. Slope Reporter (`slope_report`, `paired_view_bootstrap`, `compute_alpha_c`):
   - Exact `L(rung)`, `alpha_D(r1->r2)` with paired 2000-resample doc-block bootstrap SE
     (seed `20261201`), `projected_500m` (always labelled projection), and pre-registered
     `s2_b` 16m->64m->500m projection calibration (`err > 3%` bans projections from §5).
4. Convex Two-Stage `GatedExpertMix` & `BinnedLinearMix` + `select_mv_combiner_on_dev` (§1.4, §5):
   - Stage 1: strictly convex log-linear pool over dense experts with `<= 16` causal features `g_t`.
   - Stage 2: 12-bin (4 sparse-confidence × 3 entropy) strictly convex simplex linear mixture
     with sparse experts (exact identity when 0 sparse experts; inactive-sparse mass redirected).
   - Fully linear `BinnedLinearMix` variant over all experts; variant chosen strictly on
     `dev_val_clean` BEFORE reading the gate (R7).
   - Both variants share ONE row-independent CPU `fp64` eval kernel -> exact `0.0` ULP parity.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numba
import numpy as np
import scipy.optimize
import torch

from .acbl_v2_features import build_vocab_syntax_tables_v2
from .bpe import ByteBPE
from .cache_kn6 import _dispatch_nogil_chunks
from .dasan import configure_determinism
from .data_prep import (
    DataSplit,
    EncodedSplit,
    assert_training_path_only,
    build_smoke_split,
    load_wt103_v2_500m,
)
from .dedup_gate import (
    InfiniGramStreamState,
    compute_clean_gate_metrics,
    compute_doc_fit_overlap,
    filter_clean_docs,
    query_doc_ig_sparse,
)
from .eval_harness import EvalResult, evaluate_predictor
from .infinigram_sa import ReversedSuffixArrayIndex
from .oof_logitboost import _rss_gb
from .residual_maxent import split_dev_docs
from .run_step6b import compute_dev_nats_per_byte
from .word_boundary_kn import VocabPieceMap, build_vocab_piece_map

# ---------------------------------------------------------------------------
# Pinned Run 13b Reference Constants (Step 7 Contract v2 )
# ---------------------------------------------------------------------------
RUNG_BYTES: dict[str, int | None] = {
    "16m": 16_777_216,
    "64m": 67_108_864,
    "200m": 209_715_200,
    "500m": None,
}
RUNG_ORDER: tuple[str, ...] = ("16m", "64m", "200m", "500m")

RUN13B_BPE_SHA256: str = "eeb513e7a46cf11898d099fab5d6c78421fde78d7099161b19001006d0315eab"
RUN13B_OVERLAP_SHA256: str = "fefa4e25cb4fc0ece5b84526f946ffdb1ef02209f9a0c749fdcb6bfd21b8d52f"
RUN13B_500M_FIT_TOKENS: int = 100_010_233
RUN13B_S2B_500M_STRICT_WS_PPL: float = 138.45
RUN13B_S6B_B_500M_STRICT_WS_PPL: float = 98.08
RUN13B_S6B_C_500M_STRICT_WS_PPL: float = 95.59

SLOPE_BOOT_SEED: int = 20261201
SLOPE_BOOT_RESAMPLES: int = 2000


def _file_sha256(path: Path) -> str:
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


# ---------------------------------------------------------------------------
# 1.1 Nested Rungs (`select_nested_fit`, `build_rung_manifest`)
# ---------------------------------------------------------------------------
def select_nested_fit(
    fit_raw: Sequence[bytes],
    rung: str,
    *,
    target_bytes: int | None = None,
) -> np.ndarray:
    """Return ascending `int64` doc indices forming nested prefix of SHA-256 doc permutation."""
    if target_bytes is None:
        if rung not in RUNG_BYTES:
            raise ValueError(f"Unknown rung {rung!r}; expected one of {tuple(RUNG_BYTES.keys())}")
        tb = RUNG_BYTES[rung]
    else:
        tb = int(target_bytes)

    n = len(fit_raw)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if tb is None:
        return np.arange(n, dtype=np.int64)

    keys: list[bytes] = []
    for i in range(n):
        d_sha = hashlib.sha256(fit_raw[i]).digest()
        k = hashlib.sha256(f"abacus-s7|{i}|".encode("ascii") + d_sha).digest()
        keys.append(k)

    pi = sorted(range(n), key=lambda idx: keys[idx])
    chosen: list[int] = []
    cum = 0
    for idx in pi:
        chosen.append(idx)
        cum += len(fit_raw[idx])
        if cum >= tb:
            break
    chosen.sort()
    return np.asarray(chosen, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1.2 Pinned Shared Context (`SlopeContext`, `load_slope_context`, `certify_arm`)
# ---------------------------------------------------------------------------
@dataclass
class SlopeContext:
    bpe: ByteBPE
    enc: EncodedSplit
    dev_fit_clean: list[np.ndarray]
    dev_val_clean: list[np.ndarray]
    dev_val_raw_clean: list[bytes]
    gate_overlaps: np.ndarray        # (N_gate,) float64
    clean_mask: np.ndarray           # (N_gate,) bool (<= 0.15)
    strict_mask: np.ndarray          # (N_gate,) bool (<= 0.05)
    piece_map: VocabPieceMap
    dev_fit_raw_clean: list[bytes] = field(default_factory=list)
    dev_all_clean: list[np.ndarray] = field(default_factory=list)
    dev_all_raw_clean: list[bytes] = field(default_factory=list)
    dev_m5_fit: list[np.ndarray] = field(default_factory=list)
    bpe_sha256: str = ""
    overlap_manifest_sha256: str = ""
    mode: str = "full"
    rung_bytes_map: dict[str, int | None] = field(default_factory=lambda: dict(RUNG_BYTES))
    _rung_idx_cache: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _sa_cache: dict[str, ReversedSuffixArrayIndex] = field(default_factory=dict, repr=False)


def _locate_artifact(base: Path, filename: str) -> Path:
    cands = [
        base / filename,
        base / "artifacts" / "wt103_v2_500m" / filename,
        base / "results" / "artifacts" / "wt103_v2_500m" / filename,
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate {filename!r} under {base}")


def load_slope_context(
    data_dir: str | Path,
    out_dir: str | Path,
    run13b_artifacts: str | Path,
    *,
    wiki_train: str | Path | None = None,
    verify_bpe_sha256: bool = True,
) -> SlopeContext:
    """Load pinned Run 13b BPE + overlap manifest + `wt103_v2_500m` split (ZERO SA rebuild)."""
    dd = Path(data_dir)
    od = Path(out_dir)
    art = Path(run13b_artifacts)

    bpe_path = _locate_artifact(art, "bpe_v16384.json")
    bpe_sha = _file_sha256(bpe_path)
    if verify_bpe_sha256 and bpe_sha != RUN13B_BPE_SHA256:
        raise RuntimeError(
            f"Fail-closed BPE SHA-256 mismatch: got {bpe_sha}, expected {RUN13B_BPE_SHA256}"
        )
    bpe = ByteBPE.load(bpe_path)

    ov_path = _locate_artifact(art, "fit_overlap_manifest.json")
    ov_sha = _file_sha256(ov_path)
    ov_manifest = json.loads(ov_path.read_text(encoding="utf-8"))

    wt_path = (
        assert_training_path_only(Path(wiki_train))
        if wiki_train is not None
        else assert_training_path_only(dd / "wikitext103" / "wiki.train.tokens")
    )
    split = load_wt103_v2_500m(
        wt_path, manifest_out=od / "artifacts" / "wt103_v2_500m_manifest.json"
    )
    enc = split.encode_with_bpe(bpe)
    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise RuntimeError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    n_fit = len(dev_m5_fit)
    dev_fit_raw_all = list(enc.dev_raw[:n_fit])
    dev_val_raw_all = list(enc.dev_raw[n_fit:]) if len(enc.dev_raw) > n_fit else list(enc.dev_raw)

    fit_kept = [int(i) for i in ov_manifest["dev_fit_meta"]["kept_indices"]]
    val_kept = [int(i) for i in ov_manifest["dev_val_meta"]["kept_indices"]]

    dev_fit_clean = [np.ascontiguousarray(dev_m5_fit[i], dtype=np.int32) for i in fit_kept]
    dev_fit_raw_clean = [dev_fit_raw_all[i] for i in fit_kept]
    dev_val_clean = [np.ascontiguousarray(dev_m5_val[i], dtype=np.int32) for i in val_kept]
    dev_val_raw_clean = [dev_val_raw_all[i] for i in val_kept]
    dev_all_clean = dev_fit_clean + dev_val_clean
    dev_all_raw_clean = dev_fit_raw_clean + dev_val_raw_clean

    gate_overlaps = np.asarray(ov_manifest["gate_doc_overlaps"], dtype=np.float64)
    if len(gate_overlaps) != len(enc.gate_docs):
        raise RuntimeError(
            f"gate_doc_overlaps len ({len(gate_overlaps)}) != gate_docs ({len(enc.gate_docs)})"
        )
    clean_mask = np.ascontiguousarray(gate_overlaps <= 0.15, dtype=np.bool_)
    strict_mask = np.ascontiguousarray(gate_overlaps <= 0.05, dtype=np.bool_)
    piece_map = build_vocab_piece_map(bpe.vocab)

    return SlopeContext(
        bpe=bpe,
        enc=enc,
        dev_fit_clean=dev_fit_clean,
        dev_val_clean=dev_val_clean,
        dev_val_raw_clean=dev_val_raw_clean,
        gate_overlaps=gate_overlaps,
        clean_mask=clean_mask,
        strict_mask=strict_mask,
        piece_map=piece_map,
        dev_fit_raw_clean=dev_fit_raw_clean,
        dev_all_clean=dev_all_clean,
        dev_all_raw_clean=dev_all_raw_clean,
        dev_m5_fit=[np.ascontiguousarray(d, dtype=np.int32) for d in dev_m5_fit],
        bpe_sha256=bpe_sha,
        overlap_manifest_sha256=ov_sha,
        mode="full",
        rung_bytes_map=dict(RUNG_BYTES),
    )


def build_smoke_slope_context(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    *,
    wiki_train: str | Path | None = None,
    vocab_size: int = 512,
    fit_max_docs: int = 24,
    fit_max_doc_bytes: int = 2048,
) -> SlopeContext:
    """Build a fast CPU-only `SlopeContext` for unit tests and `--mode smoke` runs."""
    wiki_path: Path | None = None
    if wiki_train is not None and Path(wiki_train).is_file():
        wiki_path = assert_training_path_only(Path(wiki_train))
    elif data_dir is not None:
        cand = Path(data_dir) / "wikitext103" / "wiki.train.tokens"
        if cand.is_file():
            wiki_path = assert_training_path_only(cand)

    sp = build_smoke_split(
        wiki_train_path=wiki_path,
        fit_bytes=120_000,
        dev_bytes=24_000,
        gate_bytes=24_000,
    )

    def _bound(raw_list: Sequence[bytes], max_docs: int, max_doc_bytes: int) -> list[bytes]:
        out: list[bytes] = []
        for d in list(raw_list)[:max_docs]:
            if len(d) > max_doc_bytes:
                cut = d.rfind(b"\n", 0, max_doc_bytes)
                d = d[: cut + 1] if cut > 0 else d[:max_doc_bytes]
            if d:
                out.append(d)
        return out

    sp.fit_raw = _bound(sp.fit_raw, max_docs=fit_max_docs, max_doc_bytes=fit_max_doc_bytes)
    sp.dev_raw = _bound(sp.dev_raw, max_docs=10, max_doc_bytes=1024)
    sp.gate_raw = _bound(sp.gate_raw, max_docs=8, max_doc_bytes=1024)
    sp.manifest["fit_docs"] = len(sp.fit_raw)
    sp.manifest["fit_bytes"] = sum(len(d) for d in sp.fit_raw)
    sp.manifest["dev_docs"] = len(sp.dev_raw)
    sp.manifest["dev_bytes"] = sum(len(d) for d in sp.dev_raw)
    sp.manifest["gate_docs"] = len(sp.gate_raw)
    sp.manifest["gate_bytes"] = sum(len(d) for d in sp.gate_raw)

    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=int(vocab_size))
    bpe_sha = hashlib.sha256(b"".join(bpe.vocab)).hexdigest()
    if out_dir is not None:
        bp = Path(out_dir) / "artifacts" / f"bpe_v{bpe.vocab_size}.json"
        bpe.save(bp)
        bpe_sha = _file_sha256(bp)

    enc = sp.encode_with_bpe(bpe)
    sa_full = ReversedSuffixArrayIndex(enc.fit_docs, bpe.vocab_size)
    dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    n_fit = len(dev_m5_fit)
    dev_fit_raw_all = list(enc.dev_raw[:n_fit])
    dev_val_raw_all = list(enc.dev_raw[n_fit:]) if len(enc.dev_raw) > n_fit else list(enc.dev_raw)

    dev_fit_clean, fit_meta = filter_clean_docs(dev_m5_fit, sa_full, max_frac=0.15, match_len_thresh=12, max_match_len=16)
    dev_val_clean, val_meta = filter_clean_docs(dev_m5_val, sa_full, max_frac=0.15, match_len_thresh=12, max_match_len=16)
    dev_fit_raw_clean = [dev_fit_raw_all[int(i)] for i in fit_meta["kept_indices"]]
    dev_val_raw_clean = [dev_val_raw_all[int(i)] for i in val_meta["kept_indices"]]

    gate_overlaps = compute_doc_fit_overlap(enc.gate_docs, sa_full, match_len_thresh=12, max_match_len=16)
    clean_mask = np.ascontiguousarray(gate_overlaps <= 0.15, dtype=np.bool_)
    strict_mask = np.ascontiguousarray(gate_overlaps <= 0.05, dtype=np.bool_)
    if not np.any(clean_mask):
        clean_mask[:] = True
    if not np.any(strict_mask):
        strict_mask[:] = True

    total_fit_b = sum(len(d) for d in sp.fit_raw)
    smoke_rungs: dict[str, int | None] = {
        "16m": max(1, int(round(total_fit_b * 0.45))),
        "64m": max(1, int(round(total_fit_b * 0.85))),
        "200m": total_fit_b,
        "500m": None,
    }
    return SlopeContext(
        bpe=bpe,
        enc=enc,
        dev_fit_clean=dev_fit_clean,
        dev_val_clean=dev_val_clean,
        dev_val_raw_clean=dev_val_raw_clean,
        gate_overlaps=gate_overlaps,
        clean_mask=clean_mask,
        strict_mask=strict_mask,
        piece_map=build_vocab_piece_map(bpe.vocab),
        dev_fit_raw_clean=dev_fit_raw_clean,
        dev_all_clean=dev_fit_clean + dev_val_clean,
        dev_all_raw_clean=dev_fit_raw_clean + dev_val_raw_clean,
        dev_m5_fit=[np.ascontiguousarray(d, dtype=np.int32) for d in dev_m5_fit],
        bpe_sha256=bpe_sha,
        overlap_manifest_sha256="smoke",
        mode="smoke",
        rung_bytes_map=smoke_rungs,
        _sa_cache={"500m": sa_full},
    )


def rung_doc_indices(ctx: SlopeContext, rung: str) -> np.ndarray:
    """Cached ascending `int64` doc indices for `rung` inside `ctx.enc.fit_raw`."""
    if rung not in ctx._rung_idx_cache:
        if rung not in ctx.rung_bytes_map:
            raise ValueError(f"Unknown rung {rung!r}; expected one of {tuple(ctx.rung_bytes_map.keys())}")
        tb = ctx.rung_bytes_map[rung]
        ctx._rung_idx_cache[rung] = select_nested_fit(ctx.enc.fit_raw, rung, target_bytes=tb)
    return ctx._rung_idx_cache[rung]


def rung_fit_docs(ctx: SlopeContext, rung: str) -> list[np.ndarray]:
    """Return tokenized fit documents for nested `rung` (`16m ⊂ 64m ⊂ 200m ⊂ 500m`)."""
    idxs = rung_doc_indices(ctx, rung)
    return [ctx.enc.fit_docs[int(i)] for i in idxs.tolist()]


def rung_fit_raw(ctx: SlopeContext, rung: str) -> list[bytes]:
    """Return raw byte fit documents for nested `rung`."""
    idxs = rung_doc_indices(ctx, rung)
    return [ctx.enc.fit_raw[int(i)] for i in idxs.tolist()]


def build_rung_manifest(ctx: SlopeContext, rung: str) -> dict[str, Any]:
    """Build exact rung manifest (`n_docs, bytes, tokens, sha256(concat(doc_sha256))`)."""
    idxs = rung_doc_indices(ctx, rung)
    h = hashlib.sha256()
    total_b = 0
    total_tok = 0
    for i in idxs.tolist():
        raw = ctx.enc.fit_raw[i]
        h.update(hashlib.sha256(raw).digest())
        total_b += len(raw)
        total_tok += len(ctx.enc.fit_docs[i])
    return {
        "rung": str(rung),
        "target_bytes": ctx.rung_bytes_map[rung],
        "n_docs": int(len(idxs)),
        "bytes": int(total_b),
        "tokens": int(total_tok),
        "sha256": h.hexdigest(),
        "bpe_vocab_size": int(ctx.bpe.vocab_size),
        "bpe_sha256": ctx.bpe_sha256,
        "bpe_note": "BPE trained on first 64 MiB of wt103_v2_500m fit; held constant across all rungs.",
        "overlap_manifest_sha256": ctx.overlap_manifest_sha256,
        "gate_total_docs": int(len(ctx.enc.gate_docs)),
        "gate_clean_docs": int(np.count_nonzero(ctx.clean_mask)),
        "gate_strict_docs": int(np.count_nonzero(ctx.strict_mask)),
    }


def lazy_sa_index(ctx: SlopeContext, rung: str) -> ReversedSuffixArrayIndex:
    """Build and cache `ReversedSuffixArrayIndex` on demand for `rung` (only 7D / IG call this)."""
    if rung not in ctx._sa_cache:
        ctx._sa_cache[rung] = ReversedSuffixArrayIndex(rung_fit_docs(ctx, rung), ctx.bpe.vocab_size)
    return ctx._sa_cache[rung]


def save_acbl_v2_weights(model: Any, path: str | Path) -> str:
    """Atomically save `ACBLv2Predictor` / `ACBLv2ScalePredictor` fp64 weights -> SHA-256 hex."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    cfg = model.cfg
    meta = {
        "vocab_size": int(model.vocab_size),
        "d_u": int(cfg.d_u),
        "d_add": int(cfg.d_add),
        "d_bilin": int(cfg.d_bilin),
        "d_attn": int(cfg.d_attn),
        "n_lags": int(cfg.n_lags),
        "n_bilin_lags": int(cfg.n_bilin_lags),
        "n_sf": int(model.n_sf),
        "n_sl": int(model.n_sl),
        "w1": int(cfg.w1),
        "w2": int(cfg.w2),
        "d_k": int(cfg.d_k),
        "top_k": int(cfg.top_k),
        "rep_window": int(cfg.rep_window),
        "fit_diagnostics": getattr(model, "fit_diagnostics", {}),
    }
    payload = model._snapshot_state()
    payload["meta_json"] = np.frombuffer(json.dumps(meta, default=str).encode("utf-8"), dtype=np.uint8)
    with open(tmp_p, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp_p, out_p)
    return _file_sha256(out_p)


def load_acbl_v2_weights(
    model: Any,
    path: str | Path,
    fit_docs: Sequence[np.ndarray],
    vocab_bytes: Sequence[bytes],
    *,
    piece_map: VocabPieceMap | None = None,
) -> bool:
    """Restore exact `fp64` weights into `ACBLv2Predictor` or `ACBLv2ScalePredictor`."""
    in_p = Path(path)
    if not in_p.is_file():
        return False
    pmap = piece_map if piece_map is not None else build_vocab_piece_map(vocab_bytes)
    v = len(vocab_bytes)
    cfg = model.cfg
    with np.load(in_p, allow_pickle=False) as zf:
        if "meta_json" not in zf:
            return False
        meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
        if (
            int(meta.get("vocab_size", -1)) != v
            or int(meta.get("d_u", -1)) != int(cfg.d_u)
            or int(meta.get("d_add", -1)) != int(cfg.d_add)
            or int(meta.get("d_bilin", -1)) != int(cfg.d_bilin)
            or int(meta.get("d_attn", -1)) != int(cfg.d_attn)
            or int(meta.get("n_lags", -1)) != int(cfg.n_lags)
            or int(meta.get("n_bilin_lags", -1)) != int(cfg.n_bilin_lags)
            or int(meta.get("n_sf", -1)) != int(pmap.n_shared_first)
            or int(meta.get("n_sl", -1)) != int(pmap.n_shared_last)
        ):
            return False
        snap = {k: np.ascontiguousarray(zf[k], dtype=np.float64) for k in zf.files if k != "meta_json"}

    model.vocab_size = v
    model.bos_id = v
    model.piece_map = pmap
    model.sf_id = np.ascontiguousarray(pmap.shared_first_id, dtype=np.int32)
    model.sl_id = np.ascontiguousarray(pmap.shared_last_id, dtype=np.int32)
    model.n_sf = int(pmap.n_shared_first)
    model.n_sl = int(pmap.n_shared_last)
    fit_arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in fit_docs if len(d) > 0]
    model.tables = build_vocab_syntax_tables_v2(vocab_bytes, fit_arrs)
    model._restore_state(snap)
    model.fit_diagnostics = dict(meta.get("fit_diagnostics") or {})
    model._fitted = True
    return True


def certify_arm(
    ctx: SlopeContext,
    predictor: Any,
    arm: str,
    rung: str,
    out_dir: str | Path,
    ckpt_dir: str | Path,
    baseline_dump: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
    *,
    fit_secs: float = 0.0,
    causality_probes: int | None = None,
) -> dict[str, Any]:
    """Run full fail-closed certification + 5 dedup views + dev_clean NLL (`run_step6b` semantics)."""
    od = Path(out_dir)
    cd = Path(ckpt_dir)
    dump_path = od / "dumps" / f"{rung}__{arm}.f32"
    ckpt_path = cd / rung / f"{arm}.json"

    n_probes = (6 if ctx.mode == "smoke" else 32) if causality_probes is None else int(causality_probes)
    dev_val_npb = compute_dev_nats_per_byte(
        predictor, ctx.dev_val_clean, ctx.dev_val_raw_clean, max_eval_docs=65
    )

    res: EvalResult = evaluate_predictor(
        predictor=predictor,
        docs=ctx.enc.gate_docs,
        raw_docs=ctx.enc.gate_raw,
        bpe=ctx.bpe,
        split_name=rung,
        m4_meta=ctx.enc.m4_meta,
        dump_path=dump_path,
        baseline_dump=baseline_dump,
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=n_probes,
        verify_probe_docs=2,
        exit_on_cert_fail=True,
    )
    rss = _rss_gb()
    rec = res.to_dict()
    rec["arm"] = str(arm)
    rec["rung"] = str(rung)
    rec["fit_secs"] = float(fit_secs)
    rec["dev_nats_per_byte"] = float(dev_val_npb)
    rec["gate_nats_per_byte"] = float(rec["certified_nats_per_byte"])
    rec["rss_gb"] = round(rss, 3)

    rm = build_rung_manifest(ctx, rung)
    rec["fit_docs"] = int(rm["n_docs"])
    rec["fit_bytes"] = int(rm["bytes"])
    rec["fit_tokens"] = int(rm["tokens"])
    rec["gate_doc_bytes"] = [len(r) for r in ctx.enc.gate_raw]
    rec["gate_doc_ws"] = [len(r.split()) for r in ctx.enc.gate_raw]

    f32 = np.fromfile(dump_path, dtype="<f4")
    # Pass precomputed_overlaps so sa_idx is never touched (zero SA rebuild!)
    rec["clean_gate_metrics"] = compute_clean_gate_metrics(
        f32,
        ctx.enc.gate_raw,
        ctx.enc.gate_docs,
        None,  # type: ignore[arg-type]
        match_len_thresh=12,
        max_match_len=64,
        precomputed_overlaps=ctx.gate_overlaps,
    )
    if baseline_dump is not None and Path(baseline_dump).is_file():
        base_f32 = np.fromfile(baseline_dump, dtype="<f4")
        doc_b = np.asarray(rec["gate_doc_bytes"], dtype=np.int64)
        doc_w = np.asarray(rec["gate_doc_ws"], dtype=np.int64)
        rec["paired_views_vs_baseline"] = {
            "raw": paired_view_bootstrap(base_f32, f32, doc_b, doc_w, np.ones(len(doc_b), dtype=np.bool_)),
            "clean387": paired_view_bootstrap(base_f32, f32, doc_b, doc_w, ctx.clean_mask),
            "strict331": paired_view_bootstrap(base_f32, f32, doc_b, doc_w, ctx.strict_mask),
        }

    if extra_meta:
        rec["arm_meta"] = extra_meta
    _atomic_write_json(ckpt_path, rec)
    c_ws = float(rec["clean_gate_metrics"]["clean_fit_dedup"]["ws_ppl"])
    s_ws = float(rec["clean_gate_metrics"]["strict_fit_dedup"]["ws_ppl"])
    print(
        f"[slope_lab] {rung} :: {arm} ({rec['tier']}) — RT=PASS | dev_val={dev_val_npb:.5f} | "
        f"raw={rec['whitespace_token_ppl']:.2f} | clean={c_ws:.2f} | strict={s_ws:.2f} | "
        f"fit={fit_secs:.1f}s | cert={res.encode_secs + res.decode_secs:.1f}s | rss={rss:.2f} GiB",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# 1.3 Slope Reporter (`slope_report`, `paired_view_bootstrap`, `compute_alpha_c`)
# ---------------------------------------------------------------------------
def _per_doc_nats_from_f32(f32: np.ndarray, doc_bytes: np.ndarray) -> np.ndarray:
    if int(doc_bytes.sum()) != len(f32):
        raise ValueError(f"f32 len ({len(f32)}) != sum(doc_bytes) ({int(doc_bytes.sum())})")
    out = np.zeros(len(doc_bytes), dtype=np.float64)
    pos = 0
    for i, nb in enumerate(doc_bytes.tolist()):
        if nb > 0:
            out[i] = float(f32[pos : pos + nb].astype(np.float64).sum())
            pos += nb
    return out


def paired_view_bootstrap(
    f32_a: np.ndarray,
    f32_b: np.ndarray,
    doc_bytes: np.ndarray,
    doc_ws: np.ndarray,
    mask: np.ndarray,
    *,
    n_boot: int = SLOPE_BOOT_RESAMPLES,
    seed: int = SLOPE_BOOT_SEED,
) -> dict[str, Any]:
    """Paired doc-block bootstrap comparing baseline `a` vs candidate `b` (`delta = L_a - L_b > 0` => `b` better)."""
    idx = np.nonzero(np.asarray(mask, dtype=np.bool_))[0]
    m = len(idx)
    if m == 0:
        return {"n_docs": 0, "delta_nats_per_byte": float("nan"), "se": float("nan"), "z": float("nan")}

    na = _per_doc_nats_from_f32(f32_a, doc_bytes)[idx]
    nb = _per_doc_nats_from_f32(f32_b, doc_bytes)[idx]
    db = doc_bytes[idx].astype(np.float64)
    dw = doc_ws[idx].astype(np.float64)

    tot_b = float(db.sum())
    tot_w = float(dw.sum())
    la = float(na.sum() / tot_b)
    lb = float(nb.sum() / tot_b)
    delta = la - lb
    w_a = math.exp(float(na.sum() / tot_w))
    w_b = math.exp(float(nb.sum() / tot_w))

    rng = np.random.default_rng(int(seed))
    boot = rng.integers(0, m, size=(int(n_boot), m))
    b_sum = db[boot].sum(axis=1)
    diff_b = (na[boot].sum(axis=1) - nb[boot].sum(axis=1)) / b_sum
    se = float(np.std(diff_b, ddof=1)) if n_boot > 1 else 0.0
    z = float(delta / se) if se > 0.0 else float("inf") if delta != 0.0 else 0.0
    docs_won = int(np.count_nonzero(nb < na))

    return {
        "n_docs": int(m),
        "nats_per_byte_a": la,
        "nats_per_byte_b": lb,
        "delta_nats_per_byte": float(delta),
        "se": se,
        "z": z,
        "ws_ppl_a": float(w_a),
        "ws_ppl_b": float(w_b),
        "delta_ws_ppl": float(w_a - w_b),
        "docs_won_by_b": docs_won,
    }


def compute_alpha_c(
    l1_nats_per_byte: float,
    c1: float,
    l2_nats_per_byte: float,
    c2: float,
    *,
    unit: str = "fit_secs",
    device_class_1: str = "",
    device_class_2: str = "",
) -> dict[str, Any]:
    """Compute compute-scaling exponent `alpha_C = ln(L1/L2) / ln(c2/c1)` within same device class."""
    if device_class_1 and device_class_2 and device_class_1 != device_class_2:
        raise ValueError(
            f"alpha_C requires matching device classes, got {device_class_1!r} vs {device_class_2!r}"
        )
    if c1 <= 0.0 or c2 <= 0.0 or c1 == c2 or l1_nats_per_byte <= 0.0 or l2_nats_per_byte <= 0.0:
        alpha = float("nan")
    else:
        alpha = float(math.log(l1_nats_per_byte / l2_nats_per_byte) / math.log(c2 / c1))
    return {
        "alpha_C": alpha,
        "L1_nats_per_byte": float(l1_nats_per_byte),
        "L2_nats_per_byte": float(l2_nats_per_byte),
        "c1": float(c1),
        "c2": float(c2),
        "compute_unit": str(unit),
        "device_class": device_class_1 or device_class_2,
    }


def slope_report(
    recs: dict[tuple[str, str], dict[str, Any]],
    dumps: dict[tuple[str, str], str | Path],
    *,
    gate_raw: Sequence[bytes] | None = None,
    gate_overlaps: np.ndarray | None = None,
    d_500m_tokens: int | None = None,
    s2b_500m_strict_ws_ppl: float = RUN13B_S2B_500M_STRICT_WS_PPL,
    n_boot: int = SLOPE_BOOT_RESAMPLES,
    seed: int = SLOPE_BOOT_SEED,
) -> dict[str, Any]:
    """Compute exact per-arm, per-view scaling slopes (`alpha_D`), paired bootstrap SE, and `s2_b` calibration."""
    if not recs:
        return {"arms": {}, "s2b_projection_calibration": None, "projections_banned": False}

    # Resolve doc byte/ws lengths and gate overlaps from arguments or embedded record metadata
    sample_rec = next(iter(recs.values()))
    if gate_raw is not None:
        doc_bytes = np.asarray([len(r) for r in gate_raw], dtype=np.int64)
        doc_ws = np.asarray([len(r.split()) for r in gate_raw], dtype=np.int64)
    elif "gate_doc_bytes" in sample_rec and "gate_doc_ws" in sample_rec:
        doc_bytes = np.asarray(sample_rec["gate_doc_bytes"], dtype=np.int64)
        doc_ws = np.asarray(sample_rec["gate_doc_ws"], dtype=np.int64)
    else:
        raise ValueError("Provide gate_raw or ensure recs contain gate_doc_bytes and gate_doc_ws")

    if gate_overlaps is not None:
        overlaps = np.asarray(gate_overlaps, dtype=np.float64)
    elif "clean_gate_metrics" in sample_rec and "overlaps" in sample_rec["clean_gate_metrics"]:
        overlaps = np.asarray(sample_rec["clean_gate_metrics"]["overlaps"], dtype=np.float64)
    else:
        overlaps = np.zeros(len(doc_bytes), dtype=np.float64)

    view_masks: dict[str, np.ndarray] = {
        "raw": np.ones(len(doc_bytes), dtype=np.bool_),
        "clean387": overlaps <= 0.15,
        "strict331": overlaps <= 0.05,
    }
    # Determine D500 reference token count
    d500 = int(d_500m_tokens) if d_500m_tokens is not None else RUN13B_500M_FIT_TOKENS
    for (_, rk), rrec in recs.items():
        if rk == "500m" and rrec.get("fit_tokens"):
            d500 = int(rrec["fit_tokens"])
            break

    # Load per-doc nats for every (arm, rung) with a dump
    per_doc_nats: dict[tuple[str, str], np.ndarray] = {}
    for key, dp in dumps.items():
        p = Path(dp)
        if p.is_file():
            f32 = np.fromfile(p, dtype="<f4")
            per_doc_nats[key] = _per_doc_nats_from_f32(f32, doc_bytes)

    # Group rungs per arm, sorted by fit_tokens ascending
    arms_rungs: dict[str, list[str]] = {}
    for arm, rung in recs:
        arms_rungs.setdefault(arm, []).append(rung)

    def _rung_tokens(arm: str, rung: str) -> int:
        rec = recs[(arm, rung)]
        if rec.get("fit_tokens"):
            return int(rec["fit_tokens"])
        tb = RUNG_BYTES.get(rung)
        return int(tb // 5) if tb is not None else d500

    out_arms: dict[str, Any] = {}
    for arm, rlist in sorted(arms_rungs.items()):
        r_sorted = sorted(set(rlist), key=lambda r: _rung_tokens(arm, r))
        arm_views: dict[str, Any] = {}

        for vname, vmask in view_masks.items():
            v_idx = np.nonzero(vmask)[0]
            m = len(v_idx)
            v_db = doc_bytes[v_idx].astype(np.float64)
            v_dw = doc_ws[v_idx].astype(np.float64)
            v_bytes_tot = float(v_db.sum())
            v_ws_tot = float(v_dw.sum())
            bytes_per_ws = (v_bytes_tot / v_ws_tot) if v_ws_tot > 0.0 else float("nan")

            levels: dict[str, dict[str, Any]] = {}
            for r in r_sorted:
                key = (arm, r)
                d_tok = _rung_tokens(arm, r)
                if key in per_doc_nats and m > 0:
                    dn = per_doc_nats[key][v_idx]
                    l_val = float(dn.sum() / v_bytes_tot)
                    w_val = float(math.exp(dn.sum() / v_ws_tot))
                else:
                    cg = (recs[key].get("clean_gate_metrics") or {})
                    sub_key = {"raw": "raw_all", "clean387": "clean_fit_dedup", "strict331": "strict_fit_dedup"}[vname]
                    sub = cg.get(sub_key) or {}
                    l_val = float(sub.get("cdf_nats_per_byte", recs[key].get("certified_nats_per_byte", float("nan"))))
                    w_val = float(sub.get("ws_ppl", recs[key].get("whitespace_token_ppl", float("nan"))))
                levels[r] = {
                    "fit_tokens": int(d_tok),
                    "nats_per_byte": l_val,
                    "ws_ppl": w_val,
                }

            # Compute consecutive pair slopes alpha_D(r1 -> r2) with paired doc bootstrap
            pairs: dict[str, dict[str, Any]] = {}
            rng = np.random.default_rng(int(seed))
            boot_idx = rng.integers(0, m, size=(int(n_boot), m)) if m > 0 else None
            b_sum_boot = v_db[boot_idx].sum(axis=1) if boot_idx is not None else None

            for i in range(len(r_sorted) - 1):
                r1, r2 = r_sorted[i], r_sorted[i + 1]
                d1, d2 = levels[r1]["fit_tokens"], levels[r2]["fit_tokens"]
                l1, l2 = levels[r1]["nats_per_byte"], levels[r2]["nats_per_byte"]
                log_ratio_d = math.log(float(d2) / float(d1)) if (d1 > 0 and d2 > d1) else float("nan")
                if math.isfinite(log_ratio_d) and l1 > 0.0 and l2 > 0.0:
                    alpha = float(math.log(l1 / l2) / log_ratio_d)
                else:
                    alpha = float("nan")

                alpha_se = float("nan")
                delta_se = float("nan")
                delta_z = float("nan")
                if (
                    boot_idx is not None
                    and b_sum_boot is not None
                    and (arm, r1) in per_doc_nats
                    and (arm, r2) in per_doc_nats
                    and math.isfinite(log_ratio_d)
                ):
                    n1 = per_doc_nats[(arm, r1)][v_idx]
                    n2 = per_doc_nats[(arm, r2)][v_idx]
                    l1_b = n1[boot_idx].sum(axis=1) / b_sum_boot
                    l2_b = n2[boot_idx].sum(axis=1) / b_sum_boot
                    a_b = np.log(np.maximum(l1_b, 1e-30) / np.maximum(l2_b, 1e-30)) / log_ratio_d
                    alpha_se = float(np.std(a_b, ddof=1)) if n_boot > 1 else 0.0
                    diff_b = l1_b - l2_b
                    delta_se = float(np.std(diff_b, ddof=1)) if n_boot > 1 else 0.0
                    delta_z = float((l1 - l2) / delta_se) if delta_se > 0.0 else float("nan")

                proj_npb = float("nan")
                proj_ws = float("nan")
                if math.isfinite(alpha) and d2 > 0 and d500 > 0:
                    proj_npb = float(l2 * ((float(d500) / float(d2)) ** (-alpha)))
                    if math.isfinite(bytes_per_ws):
                        proj_ws = float(math.exp(proj_npb * bytes_per_ws))

                pairs[f"{r1}->{r2}"] = {
                    "r1": r1,
                    "r2": r2,
                    "D1_tokens": int(d1),
                    "D2_tokens": int(d2),
                    "alpha_D": alpha,
                    "alpha_D_se": alpha_se,
                    "delta_nats_per_byte": float(l1 - l2),
                    "delta_se": delta_se,
                    "delta_z": delta_z,
                    "schedule_confounded": bool("acbl" in arm and r1 == "64m" and r2 == "500m"),
                    "projection": {
                        "label": "projection_not_measurement",
                        "target_rung": "500m",
                        "D500_tokens": int(d500),
                        "projected_500m_nats_per_byte": proj_npb,
                        "projected_500m_ws_ppl": proj_ws,
                    },
                }

            arm_views[vname] = {"n_docs": int(m), "levels": levels, "pairs": pairs}
        out_arms[arm] = arm_views

    # Pre-registered §1.3 s2_b projection calibration (16m -> 64m projected to 500m vs measured 138.45)
    calib: dict[str, Any] | None = None
    projections_banned = False
    if "s2_b_sparse" in out_arms:
        s2_strict = out_arms["s2_b_sparse"]["strict331"]
        pair_16_64 = s2_strict["pairs"].get("16m->64m")
        if pair_16_64 is not None:
            proj_ws = float(pair_16_64["projection"]["projected_500m_ws_ppl"])
            proj_npb = float(pair_16_64["projection"]["projected_500m_nats_per_byte"])
            meas_ws = float(
                s2_strict["levels"].get("500m", {}).get("ws_ppl", s2b_500m_strict_ws_ppl)
            )
            rel_err = abs(proj_ws - meas_ws) / meas_ws if meas_ws > 0.0 else float("nan")
            projections_banned = bool(math.isfinite(rel_err) and rel_err > 0.03)
            calib = {
                "arm": "s2_b_sparse",
                "view": "strict331",
                "projected_500m_ws_ppl": proj_ws,
                "projected_500m_nats_per_byte": proj_npb,
                "measured_500m_ws_ppl": meas_ws,
                "relative_error": float(rel_err),
                "threshold": 0.03,
                "projections_banned": projections_banned,
            }

    return {
        "boot_resamples": int(n_boot),
        "boot_seed": int(seed),
        "D500_tokens": int(d500),
        "arms": out_arms,
        "s2b_projection_calibration": calib,
        "projections_banned": projections_banned,
    }


# ---------------------------------------------------------------------------
# 1.4 Sparse Expert Protocol + Built-in Adapters + Two-Stage Convex Combiner
# ---------------------------------------------------------------------------
@dataclass
class SparseQueryBatch:
    toks: np.ndarray        # (B, K_max) int32 (-1 unused)
    probs: np.ndarray       # (B, K_max) float64 (row sums to 1.0 iff lens > 0)
    lens: np.ndarray        # (B,) int32 (0 iff inactive)
    confidence: np.ndarray  # (B,) float64 (>= 0; 0.0 iff lens == 0)


@runtime_checkable
class SparseExpert(Protocol):
    name: str
    max_k: int

    def query_doc_sparse(self, doc_tokens: np.ndarray) -> SparseQueryBatch: ...
    def reset_batch(self, batch_size: int) -> None: ...
    def step_query_sparse(self, active_idx: np.ndarray) -> SparseQueryBatch: ...
    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None: ...


class InfiniGramSparseExpertAdapter:
    """Zero-copy `SparseExpert` adapter around `dedup_gate.query_doc_ig_sparse` & `InfiniGramStreamState`."""

    def __init__(
        self,
        sa_idx: ReversedSuffixArrayIndex,
        *,
        min_match_len: int = 7,
        max_match_len: int = 64,
        max_scan: int = 256,
        name: str = "ig",
    ) -> None:
        self.name = str(name)
        self.sa_idx = sa_idx
        self.min_match_len = int(min_match_len)
        self.max_match_len = int(max_match_len)
        self.max_k = int(max_scan)
        self._stream = InfiniGramStreamState(
            sa_idx, min_match_len=self.min_match_len, max_match_len=self.max_match_len, max_scan=self.max_k
        )

    @staticmethod
    def _pack(res: dict[str, np.ndarray]) -> SparseQueryBatch:
        lens = res["ig_lens"]
        ml = res["ig_match_len"].astype(np.float64)
        top1 = res["ig_top1_mass"]
        # Monotone non-negative confidence combining match depth & empirical concentration (0.0 when lens==0)
        conf = np.where(lens > 0, (np.minimum(np.maximum(ml - 6.0, 0.0), 32.0) / 32.0) * (0.5 + 0.5 * top1), 0.0)
        return SparseQueryBatch(
            toks=res["ig_toks"],
            probs=res["ig_probs"],
            lens=lens,
            confidence=np.ascontiguousarray(conf, dtype=np.float64),
        )

    def query_doc_sparse(self, doc_tokens: np.ndarray) -> SparseQueryBatch:
        res = query_doc_ig_sparse(
            doc_tokens, self.sa_idx,
            min_match_len=self.min_match_len, max_match_len=self.max_match_len, max_scan=self.max_k,
        )
        return self._pack(res)

    def reset_batch(self, batch_size: int) -> None:
        self._stream.reset_batch(batch_size)

    def step_query_sparse(self, active_idx: np.ndarray) -> SparseQueryBatch:
        return self._pack(self._stream.step_query_f64(active_idx))

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self._stream.step_observe_batch(active_idx, tokens)


# ---------------------------------------------------------------------------
# Exact Convex Simplex Solver (Euclidean Simplex Projection + BB-PGD + Armijo)
# ---------------------------------------------------------------------------
def _project_simplex_with_floor(v: np.ndarray, floor_0: float = 1e-6) -> np.ndarray:
    """Exact Euclidean projection onto `{pi >= 0, pi[0] >= floor_0, sum(pi) == 1.0}` in `fp64`."""
    m = len(v)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    # Shift coordinate 0 by floor_0 -> project onto simplex of radius (1 - floor_0)
    r = 1.0 - float(floor_0)
    w = v.astype(np.float64, copy=True)
    w[0] -= float(floor_0)
    u = np.sort(w)[::-1]
    cssv = np.cumsum(u) - r
    ind = np.arange(1, m + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1]) if np.any(cond) else 0
    theta = float(cssv[rho] / float(rho + 1))
    out = np.maximum(w - theta, 0.0)
    out[0] += float(floor_0)
    out /= float(out.sum())
    return out


def solve_convex_simplex_mix(
    p_tgt: np.ndarray,
    *,
    lam: float = 1e-4,
    prior_idx: int = 0,
    floor_0: float = 1e-6,
    max_iter: int = 250,
    tol: float = 1e-11,
) -> tuple[np.ndarray, float]:
    """Solve `min_{pi in Delta} -mean log(P_tgt @ pi) + 0.5*lam*||pi - e_prior||^2` to global optimality."""
    P = np.ascontiguousarray(np.maximum(p_tgt, 1e-30), dtype=np.float64)
    n, m = P.shape
    if m == 1 or n == 0:
        pi = np.zeros(m, dtype=np.float64)
        pi[0] = 1.0
        return pi, 0.0

    e_prior = np.zeros(m, dtype=np.float64)
    e_prior[int(prior_idx)] = 1.0

    # Deterministic interior initialization (favoring dense expert(s) cleanly)
    pi = np.full(m, 0.2 / float(max(1, m - 1)), dtype=np.float64)
    pi[0] = 0.8
    pi = _project_simplex_with_floor(pi, floor_0=floor_0)

    def _obj_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        mix = np.maximum(P @ x, 1e-30)
        nll = -float(np.mean(np.log(mix)))
        diff = x - e_prior
        reg = 0.5 * float(lam) * float(np.dot(diff, diff))
        grad = -(P.T @ (1.0 / mix)) / float(n) + float(lam) * diff
        return nll + reg, grad

    f_val, g = _obj_grad(pi)
    step = 1.0
    for _ in range(int(max_iter)):
        # Frank-Wolfe / projected-gradient gap on constrained simplex
        p_test = _project_simplex_with_floor(pi - g, floor_0=floor_0)
        if float(np.linalg.norm(p_test - pi)) <= tol:
            break

        # Armijo backtracking along projected feasible direction
        cur_step = step
        accepted = False
        for _ls in range(30):
            cand = _project_simplex_with_floor(pi - cur_step * g, floor_0=floor_0)
            d = cand - pi
            gd = float(np.dot(g, d))
            f_cand, g_cand = _obj_grad(cand)
            if f_cand <= f_val + 1e-4 * gd + 1e-15:
                s_vec = cand - pi
                y_vec = g_cand - g
                sy = float(np.dot(s_vec, y_vec))
                if sy > 1e-16:
                    step = min(max(float(np.dot(s_vec, s_vec)) / sy, 1e-4), 1e3)
                else:
                    step = min(cur_step * 1.5, 100.0)
                pi, f_val, g = cand, f_cand, g_cand
                accepted = True
                break
            cur_step *= 0.5
        if not accepted:
            break

    return np.ascontiguousarray(pi, dtype=np.float64), float(f_val)


# ---------------------------------------------------------------------------
# Row-Independent CPU fp64 Kernels for GatedExpertMix & BinnedLinearMix (0.0 ULP)
# ---------------------------------------------------------------------------
@numba.njit(cache=True)
def _compute_dense_row_features_f64(
    p_dense_row: np.ndarray,  # (K_dense, V) float32/float64
    doc_pos: np.int32,
    inv_log_v: float,
    out_g: np.ndarray,        # (2 + 2*K_dense,) float64
) -> None:
    """Strictly causal, row-independent `g_t` (`<= 16` dims) in CPU `fp64`."""
    K_d = p_dense_row.shape[0]
    V = p_dense_row.shape[1]
    out_g[0] = 1.0
    lp = math.log1p(float(doc_pos)) / 9.0
    if lp > 1.5:
        lp = 1.5
    out_g[1] = lp
    for k in range(K_d):
        ent = 0.0
        mx = 0.0
        for v in range(V):
            pv = float(p_dense_row[k, v])
            if pv > 1e-30:
                ent -= pv * math.log(pv)
            if pv > mx:
                mx = pv
        h_norm = ent * inv_log_v
        if h_norm < 0.0:
            h_norm = 0.0
        elif h_norm > 1.5:
            h_norm = 1.5
        out_g[2 + 2 * k] = h_norm
        out_g[2 + 2 * k + 1] = mx


@numba.njit(cache=True)
def _digitize_bin_f64(val: float, edges: np.ndarray) -> np.int32:
    b = np.int32(0)
    for i in range(len(edges)):
        if val > edges[i]:
            b += np.int32(1)
        else:
            break
    return b


@numba.njit(nogil=True, cache=True)
def _eval_gated_mix_range_f64(
    p_dense: np.ndarray,       # (B, K_dense, V) float32
    doc_pos_arr: np.ndarray,   # (B,) int32
    W: np.ndarray,             # (K_dense, F) float64
    sp_toks: np.ndarray,       # (S, B, K_max) int32
    sp_probs: np.ndarray,      # (S, B, K_max) float64
    sp_lens: np.ndarray,       # (S, B) int32
    sp_conf: np.ndarray,       # (S, B) float64
    has_sparse: bool,
    conf_edges: np.ndarray,    # (3,) float64
    ent_edges: np.ndarray,     # (2,) float64
    pi_bins: np.ndarray,       # (12, 1 + S) float64
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,     # (B, V) float32
) -> None:
    """Single row-independent CPU `fp64` kernel for `GatedExpertMix` (0.0 ULP batch == stream!)."""
    K_d = p_dense.shape[1]
    V = p_dense.shape[2]
    S = sp_lens.shape[0]
    F = W.shape[1]
    inv_log_v = 1.0 / math.log(float(V)) if V > 1 else 1.0

    g_row = np.empty(F, dtype=np.float64)
    w_k = np.empty(K_d, dtype=np.float64)
    buf = np.empty(V, dtype=np.float64)

    for b in range(start_b, end_b):
        _compute_dense_row_features_f64(p_dense[b], doc_pos_arr[b], inv_log_v, g_row)
        for k in range(K_d):
            acc = 0.0
            for fi in range(F):
                acc += W[k, fi] * g_row[fi]
            w_k[k] = acc

        # Stage 1: log-linear pool over dense experts
        mx = -1e300
        for v in range(V):
            lg = 0.0
            for k in range(K_d):
                pv = float(p_dense[b, k, v])
                if pv < 1e-30:
                    pv = 1e-30
                lg += w_k[k] * math.log(pv)
            buf[v] = lg
            if lg > mx:
                mx = lg

        s_exp = 0.0
        for v in range(V):
            ev = math.exp(buf[v] - mx)
            buf[v] = ev
            s_exp += ev
        inv_s = 1.0 / s_exp
        pool_ent = 0.0
        for v in range(V):
            pv = buf[v] * inv_s
            buf[v] = pv
            if has_sparse and pv > 1e-30:
                pool_ent -= pv * math.log(pv)

        # Stage 2: 12-bin simplex linear mixture with sparse experts (identity if S == 0)
        if has_sparse and S > 0:
            c_max = 0.0
            for si in range(S):
                if sp_lens[si, b] > 0 and sp_conf[si, b] > c_max:
                    c_max = sp_conf[si, b]
            cb = _digitize_bin_f64(c_max, conf_edges)
            eb = _digitize_bin_f64(pool_ent * inv_log_v, ent_edges)
            bin_id = cb * np.int32(3) + eb

            pi0 = pi_bins[bin_id, 0]
            # Redirect inactive sparse expert mass strictly to p_pool so sum == 1.0 exact!
            for si in range(S):
                if sp_lens[si, b] <= 0:
                    pi0 += pi_bins[bin_id, 1 + si]

            for v in range(V):
                buf[v] = pi0 * buf[v]

            for si in range(S):
                ln = sp_lens[si, b]
                if ln > 0:
                    pis = pi_bins[bin_id, 1 + si]
                    if pis > 0.0:
                        for j in range(ln):
                            tok = sp_toks[si, b, j]
                            buf[tok] += pis * sp_probs[si, b, j]

            # Final exact fp64 normalization + floor
            s_fin = 0.0
            for v in range(V):
                pv = buf[v]
                if pv < 1e-30:
                    pv = 1e-30
                    buf[v] = pv
                s_fin += pv
            inv_f = 1.0 / s_fin
            for v in range(V):
                out_probs[b, v] = np.float32(buf[v] * inv_f)
        else:
            for v in range(V):
                pv = buf[v]
                if pv < 1e-30:
                    pv = 1e-30
                out_probs[b, v] = np.float32(pv)


@numba.njit(nogil=True, cache=True)
def _eval_linear_mix_range_f64(
    p_dense: np.ndarray,       # (B, K_dense, V) float32
    sp_toks: np.ndarray,       # (S, B, K_max) int32
    sp_probs: np.ndarray,      # (S, B, K_max) float64
    sp_lens: np.ndarray,       # (S, B) int32
    sp_conf: np.ndarray,       # (S, B) float64
    has_sparse: bool,
    conf_edges: np.ndarray,    # (3,) float64
    ent_edges: np.ndarray,     # (2,) float64
    pi_bins: np.ndarray,       # (12, K_dense + S) float64
    start_b: np.int32,
    end_b: np.int32,
    out_probs: np.ndarray,     # (B, V) float32
) -> None:
    """Single row-independent CPU `fp64` kernel for `BinnedLinearMix` (0.0 ULP batch == stream!)."""
    K_d = p_dense.shape[1]
    V = p_dense.shape[2]
    S = sp_lens.shape[0]
    inv_log_v = 1.0 / math.log(float(V)) if V > 1 else 1.0
    buf = np.empty(V, dtype=np.float64)
    w_d = np.empty(K_d, dtype=np.float64)

    for b in range(start_b, end_b):
        # Binning features from dense[0] entropy + sparse confidence (or dense[0] max-prob when S==0)
        ent0 = 0.0
        mx0 = 0.0
        for v in range(V):
            pv = float(p_dense[b, 0, v])
            if pv > 1e-30:
                ent0 -= pv * math.log(pv)
            if pv > mx0:
                mx0 = pv
        if has_sparse and S > 0:
            c_val = 0.0
            for si in range(S):
                if sp_lens[si, b] > 0 and sp_conf[si, b] > c_val:
                    c_val = sp_conf[si, b]
        else:
            c_val = mx0

        cb = _digitize_bin_f64(c_val, conf_edges)
        eb = _digitize_bin_f64(ent0 * inv_log_v, ent_edges)
        bin_id = cb * np.int32(3) + eb

        # Exact match with convex fit objective: inactive sparse mass goes equally to dense experts (mean_k p_dense[k])
        inact = 0.0
        if has_sparse and S > 0:
            for si in range(S):
                if sp_lens[si, b] <= 0:
                    inact += pi_bins[bin_id, K_d + si]
        inact_share = (inact / float(K_d)) if (inact > 0.0 and K_d > 0) else 0.0
        for k in range(K_d):
            w_d[k] = pi_bins[bin_id, k] + inact_share

        for v in range(V):
            acc = 0.0
            for k in range(K_d):
                acc += w_d[k] * float(p_dense[b, k, v])
            buf[v] = acc

        if has_sparse and S > 0:
            for si in range(S):
                ln = sp_lens[si, b]
                if ln > 0:
                    pis = pi_bins[bin_id, K_d + si]
                    if pis > 0.0:
                        for j in range(ln):
                            buf[sp_toks[si, b, j]] += pis * sp_probs[si, b, j]

        s_fin = 0.0
        for v in range(V):
            pv = buf[v]
            if pv < 1e-30:
                pv = 1e-30
                buf[v] = pv
            s_fin += pv
        inv_f = 1.0 / s_fin
        for v in range(V):
            out_probs[b, v] = np.float32(buf[v] * inv_f)


def _compute_quantile_edges_4(vals: np.ndarray) -> np.ndarray:
    """Compute 3 deterministic ascending bin edges for 4 bins (handles zero-inflated sparse conf)."""
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return np.array([0.0, 0.33, 0.67], dtype=np.float64)
    pos = v[v > 0.0]
    frac_zero = 1.0 - (float(len(pos)) / float(len(v)))
    if len(pos) > 0 and frac_zero > 0.25:
        q1, q2 = np.quantile(pos, [1.0 / 3.0, 2.0 / 3.0])
        return np.array([0.0, float(q1), float(q2)], dtype=np.float64)
    q = np.quantile(v, [0.25, 0.50, 0.75])
    return np.asarray(q, dtype=np.float64)


def _compute_quantile_edges_3(vals: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return np.array([0.33, 0.67], dtype=np.float64)
    q = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
    return np.asarray(q, dtype=np.float64)


def _pack_sparse_batches(
    batches: Sequence[SparseQueryBatch], B: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    S = len(batches)
    if S == 0:
        return (
            np.empty((0, B, 1), dtype=np.int32),
            np.empty((0, B, 1), dtype=np.float64),
            np.empty((0, B), dtype=np.int32),
            np.empty((0, B), dtype=np.float64),
        )
    k_max = max(max(1, int(sb.toks.shape[1])) for sb in batches)
    sp_toks = np.full((S, B, k_max), -1, dtype=np.int32)
    sp_probs = np.zeros((S, B, k_max), dtype=np.float64)
    sp_lens = np.zeros((S, B), dtype=np.int32)
    sp_conf = np.zeros((S, B), dtype=np.float64)
    for si, sb in enumerate(batches):
        kw = sb.toks.shape[1]
        if B > 0 and kw > 0:
            sp_toks[si, :, :kw] = sb.toks
            sp_probs[si, :, :kw] = sb.probs
        sp_lens[si] = sb.lens
        sp_conf[si] = sb.confidence
    return sp_toks, sp_probs, sp_lens, sp_conf


@numba.njit(cache=True)
def _sparse_target_probs_numba(
    toks: np.ndarray,
    probs: np.ndarray,
    lens: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    n = len(targets)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ln = lens[i]
        if ln > 0:
            y = targets[i]
            for j in range(ln):
                if toks[i, j] == y:
                    out[i] += probs[i, j]
    return out


class GatedExpertMix:
    """Two-stage convex combiner (§1.4): Stage 1 dense log-linear pool + Stage 2 12-bin sparse linear mix."""

    tier: str = "tier1"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        dense_experts: Sequence[Any],
        sparse_experts: Sequence[SparseExpert] = (),
        *,
        name: str = "gated_expert_mix",
        max_dev_tokens: int = 160_000,
        stage1_lam_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1),
        stage2_lam_grid: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2),
        fit_device: str = "cpu",
    ) -> None:
        if len(dense_experts) < 1 or len(dense_experts) > 6:
            raise ValueError(f"GatedExpertMix requires 1..6 dense experts, got {len(dense_experts)}")
        self.name = str(name)
        self.tier = "tier1"
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self.dense_experts: list[Any] = list(dense_experts)
        self.sparse_experts: list[SparseExpert] = list(sparse_experts)
        self.max_dev_tokens = int(max_dev_tokens)
        self.stage1_lam_grid = tuple(float(x) for x in stage1_lam_grid)
        self.stage2_lam_grid = tuple(float(x) for x in stage2_lam_grid)
        self.fit_device = str(fit_device)

        self.vocab_size: int = 0
        self.n_dense: int = len(self.dense_experts)
        self.n_sparse: int = len(self.sparse_experts)
        self.g_dim: int = 2 + 2 * self.n_dense
        assert self.g_dim <= 16
        self.W: np.ndarray = np.zeros((self.n_dense, self.g_dim), dtype=np.float64)
        self.W[:, 0] = 1.0 / float(self.n_dense)
        self.conf_edges: np.ndarray = np.array([0.0, 0.33, 0.67], dtype=np.float64)
        self.ent_edges: np.ndarray = np.array([0.33, 0.67], dtype=np.float64)
        self.pi_bins: np.ndarray = np.zeros((12, 1 + self.n_sparse), dtype=np.float64)
        self.pi_bins[:, 0] = 1.0
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False
        self._stream_pos: np.ndarray = np.empty(0, dtype=np.int32)

    def _stage1_obj_grad(
        self,
        w_flat: np.ndarray,
        log_p_cache: np.ndarray,  # (N, K_d, V) float16 or float64
        g_mat: np.ndarray,        # (N, F) float64
        targets: np.ndarray,      # (N,) int32
        lam: float,
        *,
        use_gpu: bool = False,
        chunk_size: int = 2048,
    ) -> tuple[float, np.ndarray]:
        N, K_d, V = log_p_cache.shape
        F = g_mat.shape[1]
        W = w_flat.reshape(K_d, F)
        A = g_mat @ W.T  # (N, K_d) float64

        total_nll = 0.0
        grad_a = np.zeros((N, K_d), dtype=np.float64)

        if use_gpu and torch.cuda.is_available():
            dev = torch.device("cuda")
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                B = s1 - s0
                lp_t = torch.from_numpy(np.ascontiguousarray(log_p_cache[s0:s1])).to(dev).to(torch.float32)
                a_t = torch.from_numpy(np.ascontiguousarray(A[s0:s1], dtype=np.float32)).to(dev)
                y_t = torch.from_numpy(np.ascontiguousarray(targets[s0:s1], dtype=np.int64)).to(dev)
                logits = torch.einsum("bk,bkv->bv", a_t, lp_t)
                log_q = torch.log_softmax(logits, dim=-1)
                idx = torch.arange(B, device=dev)
                total_nll -= float(log_q[idx, y_t].sum(dtype=torch.float64).item())
                q = torch.exp(log_q)
                eq_lp = torch.einsum("bv,bkv->bk", q, lp_t)
                tgt_lp = lp_t[idx, :, y_t]
                grad_a[s0:s1] = (eq_lp - tgt_lp).to(torch.float64).cpu().numpy()
                del lp_t, a_t, y_t, logits, log_q, q, eq_lp, tgt_lp
        else:
            for s0 in range(0, N, chunk_size):
                s1 = min(N, s0 + chunk_size)
                B = s1 - s0
                lp = np.asarray(log_p_cache[s0:s1], dtype=np.float64)  # (B, K_d, V)
                a = A[s0:s1]  # (B, K_d)
                y = targets[s0:s1]
                logits = np.einsum("bk,bkv->bv", a, lp)
                mx = logits.max(axis=1, keepdims=True)
                ex = np.exp(logits - mx)
                s_ex = ex.sum(axis=1, keepdims=True)
                q = ex / s_ex
                lse = mx[:, 0] + np.log(s_ex[:, 0])
                ar = np.arange(B)
                total_nll += float(np.sum(lse - logits[ar, y]))
                eq_lp = np.einsum("bv,bkv->bk", q, lp)
                tgt_lp = lp[ar, :, y]
                grad_a[s0:s1] = eq_lp - tgt_lp

        inv_n = 1.0 / float(N)
        nll = total_nll * inv_n
        grad_w = (grad_a.T @ g_mat) * inv_n  # (K_d, F)

        # Strictly convex L2: lam on W[:, 1:], light 1e-4*lam on W[:, 0] centered at 1/K_d
        c0 = 1.0 / float(K_d)
        reg = 0.5 * float(lam) * float(np.sum(W[:, 1:] ** 2)) + 0.5 * (1e-4 * float(lam) + 1e-8) * float(
            np.sum((W[:, 0] - c0) ** 2)
        )
        grad_w[:, 1:] += float(lam) * W[:, 1:]
        grad_w[:, 0] += (1e-4 * float(lam) + 1e-8) * (W[:, 0] - c0)
        return float(nll + reg), np.ascontiguousarray(grad_w.ravel(), dtype=np.float64)

    def _collect_doc_dense_and_sparse(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, list[SparseQueryBatch]]:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(arr)
        p_dense = np.empty((T, self.n_dense, self.vocab_size), dtype=np.float32)
        for k, exp in enumerate(self.dense_experts):
            p_dense[:, k, :] = np.asarray(exp.predict_doc_probs(arr), dtype=np.float32)
        sp_list = [se.query_doc_sparse(arr) for se in self.sparse_experts]
        return p_dense, sp_list

    def fit(
        self,
        dev_fit_docs: Sequence[np.ndarray],
        dev_val_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit Stage 1 (log-linear dense pool) + Stage 2 (12-bin simplex mix) on `dev_fit_clean`, select λ on `dev_val_clean`."""
        V = int(vocab_size)
        self.vocab_size = V
        K_d = self.n_dense
        S = self.n_sparse
        inv_log_v = 1.0 / math.log(float(V)) if V > 1 else 1.0

        # Cap dev_fit tokens deterministically across whole docs
        sel_docs: list[np.ndarray] = []
        n_tot = 0
        for d in dev_fit_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            if n_tot > 0 and n_tot + len(arr) > self.max_dev_tokens:
                rem = self.max_dev_tokens - n_tot
                if rem >= 64:
                    sel_docs.append(arr[:rem])
                    n_tot += rem
                break
            sel_docs.append(arr)
            n_tot += len(arr)
            if n_tot >= self.max_dev_tokens:
                break
        if n_tot == 0:
            raise ValueError("GatedExpertMix.fit received zero dev_fit tokens")

        # Use exact fp64 cache on small/smoke fits (<=16K toks), compact fp16 on full 160K fits
        cache_dtype = np.float64 if (n_tot <= 16_384 and V <= 2048) else np.float16
        log_p_cache = np.empty((n_tot, K_d, V), dtype=cache_dtype)
        g_mat = np.empty((n_tot, self.g_dim), dtype=np.float64)
        targets = np.empty(n_tot, dtype=np.int32)
        sp_tgt_mat = np.zeros((n_tot, S), dtype=np.float64)
        sp_active_mat = np.zeros((n_tot, S), dtype=np.bool_)
        sp_conf_max = np.zeros(n_tot, dtype=np.float64)

        pos = 0
        for arr in sel_docs:
            T = len(arr)
            p_dense, sp_list = self._collect_doc_dense_and_sparse(arr)
            log_p_cache[pos : pos + T] = np.log(np.maximum(p_dense.astype(np.float64), 1e-30)).astype(cache_dtype)
            targets[pos : pos + T] = arr
            for t in range(T):
                _compute_dense_row_features_f64(p_dense[t], np.int32(t), inv_log_v, g_mat[pos + t])
            for si, sb in enumerate(sp_list):
                sp_tgt_mat[pos : pos + T, si] = _sparse_target_probs_numba(sb.toks, sb.probs, sb.lens, arr)
                sp_active_mat[pos : pos + T, si] = sb.lens > 0
                sp_conf_max[pos : pos + T] = np.maximum(
                    sp_conf_max[pos : pos + T], np.where(sb.lens > 0, sb.confidence, 0.0)
                )
            pos += T
            del p_dense, sp_list

        # Stage 1: fit W for each lambda in stage1_lam_grid via exact L-BFGS-B
        use_gpu = self.fit_device.startswith("cuda") and torch.cuda.is_available() and cache_dtype == np.float16
        w0 = np.zeros((K_d, self.g_dim), dtype=np.float64)
        w0[:, 0] = 1.0 / float(K_d)
        cand_W: dict[float, np.ndarray] = {}
        cur_x = w0.ravel().copy()
        for lam in sorted(self.stage1_lam_grid, reverse=True):
            res_opt = scipy.optimize.minimize(
                lambda x, _l=lam: self._stage1_obj_grad(
                    x, log_p_cache, g_mat, targets, _l, use_gpu=use_gpu
                ),
                cur_x,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 80, "ftol": 1e-11, "gtol": 1e-8},
            )
            cur_x = np.ascontiguousarray(res_opt.x, dtype=np.float64)
            cand_W[lam] = cur_x.reshape(K_d, self.g_dim).copy()

        # Select Stage 1 lambda strictly on dev_val_clean (streaming doc-by-doc, zero gate touch!)
        val_docs_clean = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_val_docs if len(d) > 0]
        best_lam1 = self.stage1_lam_grid[0]
        best_val_nll1 = float("inf")
        s1_val_nlls: dict[str, float] = {}
        if val_docs_clean:
            # Evaluate all Stage 1 candidates in a SINGLE pass over dev_val_clean docs!
            lam_list = list(cand_W.keys())
            tot_nlls = {l: 0.0 for l in lam_list}
            tot_val_toks = 0
            for arr in val_docs_clean:
                T = len(arr)
                p_d, _ = self._collect_doc_dense_and_sparse(arr)
                pos_arr = np.arange(T, dtype=np.int32)
                empty_sp = _pack_sparse_batches([], T)
                out_p = np.empty((T, V), dtype=np.float32)
                ar = np.arange(T)
                for l in lam_list:
                    _eval_gated_mix_range_f64(
                        p_d, pos_arr, cand_W[l], *empty_sp, False,
                        self.conf_edges, self.ent_edges, self.pi_bins,
                        np.int32(0), np.int32(T), out_p,
                    )
                    pt = np.maximum(out_p[ar, arr].astype(np.float64), 1e-30)
                    tot_nlls[l] -= float(np.log(pt).sum())
                tot_val_toks += T
                del p_d
            for l in lam_list:
                vn = tot_nlls[l] / float(max(1, tot_val_toks))
                s1_val_nlls[str(l)] = float(vn)
                if vn < best_val_nll1:
                    best_val_nll1 = vn
                    best_lam1 = l
        self.W = cand_W[best_lam1].copy()

        # Stage 2: 12-bin strictly convex simplex mixture with sparse experts (identity if S == 0)
        s2_val_nlls: dict[str, float] = {}
        best_lam2 = 0.0
        best_val_nll2 = best_val_nll1
        if S > 0:
            # Compute Stage 1 pool target prob + pool normalized entropy on dev_fit_clean
            pool_tgt_fit = np.empty(n_tot, dtype=np.float64)
            pool_ent_fit = np.empty(n_tot, dtype=np.float64)
            A_fit = g_mat @ self.W.T
            for s0 in range(0, n_tot, 2048):
                s1 = min(n_tot, s0 + 2048)
                B = s1 - s0
                lp = np.asarray(log_p_cache[s0:s1], dtype=np.float64)
                logits = np.einsum("bk,bkv->bv", A_fit[s0:s1], lp)
                mx = logits.max(axis=1, keepdims=True)
                ex = np.exp(logits - mx)
                q = ex / ex.sum(axis=1, keepdims=True)
                ar = np.arange(B)
                pool_tgt_fit[s0:s1] = np.maximum(q[ar, targets[s0:s1]], 1e-30)
                ent = -np.sum(np.where(q > 1e-30, q * np.log(np.maximum(q, 1e-30)), 0.0), axis=1)
                pool_ent_fit[s0:s1] = ent * inv_log_v

            # Free large Stage 1 log_p_cache IMMEDIATELY before Stage 2!
            del log_p_cache
            gc.collect()

            self.conf_edges = _compute_quantile_edges_4(sp_conf_max)
            self.ent_edges = _compute_quantile_edges_3(pool_ent_fit)

            # Build effective target prob matrix P_eff (n_tot, 1 + S):
            # When sparse expert s is inactive, its probability weight redirects to pool (col 0),
            # so effective contribution of pi_s at inactive t is pi_s * p_pool_t!
            P_eff = np.empty((n_tot, 1 + S), dtype=np.float64)
            P_eff[:, 0] = pool_tgt_fit
            for si in range(S):
                P_eff[:, 1 + si] = np.where(sp_active_mat[:, si], sp_tgt_mat[:, si], pool_tgt_fit)

            c_bins = np.searchsorted(self.conf_edges, sp_conf_max, side="left")
            e_bins = np.searchsorted(self.ent_edges, pool_ent_fit, side="left")
            bin_ids = c_bins * 3 + e_bins

            cand_pi: dict[float, np.ndarray] = {}
            for lam2 in self.stage2_lam_grid:
                pi_global, _ = solve_convex_simplex_mix(P_eff, lam=lam2, prior_idx=0)
                pi_tbl = np.empty((12, 1 + S), dtype=np.float64)
                for b_id in range(12):
                    idx_b = np.nonzero(bin_ids == b_id)[0]
                    if len(idx_b) >= 16:
                        pi_b, _ = solve_convex_simplex_mix(P_eff[idx_b], lam=lam2, prior_idx=0)
                        pi_tbl[b_id] = pi_b
                    else:
                        pi_tbl[b_id] = pi_global
                cand_pi[lam2] = pi_tbl

            # Select Stage 2 lambda strictly on dev_val_clean (single streaming pass!)
            if val_docs_clean:
                lam2_list = list(cand_pi.keys())
                tot_nlls2 = {l: 0.0 for l in lam2_list}
                tot_val_toks = 0
                for arr in val_docs_clean:
                    T = len(arr)
                    p_d, sp_l = self._collect_doc_dense_and_sparse(arr)
                    pos_arr = np.arange(T, dtype=np.int32)
                    sp_packed = _pack_sparse_batches(sp_l, T)
                    out_p = np.empty((T, V), dtype=np.float32)
                    ar = np.arange(T)
                    for l in lam2_list:
                        _eval_gated_mix_range_f64(
                            p_d, pos_arr, self.W, *sp_packed, True,
                            self.conf_edges, self.ent_edges, cand_pi[l],
                            np.int32(0), np.int32(T), out_p,
                        )
                        pt = np.maximum(out_p[ar, arr].astype(np.float64), 1e-30)
                        tot_nlls2[l] -= float(np.log(pt).sum())
                    tot_val_toks += T
                    del p_d, sp_l
                best_val_nll2 = float("inf")
                for l in lam2_list:
                    vn = tot_nlls2[l] / float(max(1, tot_val_toks))
                    s2_val_nlls[str(l)] = float(vn)
                    if vn < best_val_nll2:
                        best_val_nll2 = vn
                        best_lam2 = l
                # No-op safeguard: if sparse Stage 2 didn't beat Stage 1 pool on dev_val_clean, set pi[:,0]=1
                if best_val_nll2 > best_val_nll1 + 1e-12:
                    self.pi_bins = np.zeros((12, 1 + S), dtype=np.float64)
                    self.pi_bins[:, 0] = 1.0
                    best_val_nll2 = best_val_nll1
                else:
                    self.pi_bins = cand_pi[best_lam2].copy()
            else:
                best_lam2 = self.stage2_lam_grid[0]
                self.pi_bins = cand_pi[best_lam2].copy()
        else:
            del log_p_cache
            gc.collect()
            self.pi_bins = np.ones((12, 1), dtype=np.float64)

        self.fit_diagnostics = {
            "variant": "gated_two_stage",
            "n_fit_tokens": int(n_tot),
            "n_dense": int(K_d),
            "n_sparse": int(S),
            "g_dim": int(self.g_dim),
            "selected_stage1_lam": float(best_lam1),
            "stage1_val_nlls": s1_val_nlls,
            "stage1_best_val_nll": float(best_val_nll1),
            "selected_stage2_lam": float(best_lam2),
            "stage2_val_nlls": s2_val_nlls,
            "best_val_nll": float(best_val_nll2),
            "W": self.W.tolist(),
            "conf_edges": self.conf_edges.tolist(),
            "ent_edges": self.ent_edges.tolist(),
            "pi_bins": self.pi_bins.tolist(),
        }
        self._fitted = True

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("GatedExpertMix.fit() must be called before predicting")
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(arr)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_d, sp_l = self._collect_doc_dense_and_sparse(arr)
        pos_arr = np.arange(T, dtype=np.int32)
        sp_packed = _pack_sparse_batches(sp_l, T)
        out = np.empty((T, self.vocab_size), dtype=np.float32)
        _dispatch_nogil_chunks(
            T,
            lambda s, e: _eval_gated_mix_range_f64(
                p_d, pos_arr, self.W, *sp_packed, self.n_sparse > 0,
                self.conf_edges, self.ent_edges, self.pi_bins,
                np.int32(s), np.int32(e), out,
            ),
            min_per_worker=16,
        )
        return out

    def reset_batch(self, batch_size: int) -> None:
        if not self._fitted:
            raise RuntimeError("GatedExpertMix.fit() must be called before streaming")
        B = int(batch_size)
        self._stream_pos = np.zeros(B, dtype=np.int32)
        for exp in self.dense_experts:
            exp.reset_batch(B)
        for se in self.sparse_experts:
            se.reset_batch(B)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        if B == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_d = np.empty((B, self.n_dense, self.vocab_size), dtype=np.float32)
        for k, exp in enumerate(self.dense_experts):
            p_d[:, k, :] = np.asarray(exp.step_predict_batch(idx), dtype=np.float32)
        sp_l = [se.step_query_sparse(idx) for se in self.sparse_experts]
        sp_packed = _pack_sparse_batches(sp_l, B)
        pos_arr = np.ascontiguousarray(self._stream_pos[idx], dtype=np.int32)
        out = np.empty((B, self.vocab_size), dtype=np.float32)
        _dispatch_nogil_chunks(
            B,
            lambda s, e: _eval_gated_mix_range_f64(
                p_d, pos_arr, self.W, *sp_packed, self.n_sparse > 0,
                self.conf_edges, self.ent_edges, self.pi_bins,
                np.int32(s), np.int32(e), out,
            ),
            min_per_worker=16,
        )
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        for exp in self.dense_experts:
            exp.step_observe_batch(idx, toks)
        for se in self.sparse_experts:
            se.step_observe_batch(idx, toks)
        self._stream_pos[idx] += np.int32(1)


class BinnedLinearMix:
    """Fully linear 12-bin convex simplex mixture over ALL dense + sparse experts (§5 MV variant rule)."""

    tier: str = "tier1"
    device: str = "cpu"
    exact_batch_stream_cdf: bool = True

    def __init__(
        self,
        dense_experts: Sequence[Any],
        sparse_experts: Sequence[SparseExpert] = (),
        *,
        name: str = "binned_linear_mix",
        max_dev_tokens: int = 160_000,
        lam_grid: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2),
    ) -> None:
        if len(dense_experts) < 1:
            raise ValueError("BinnedLinearMix requires >= 1 dense expert")
        self.name = str(name)
        self.tier = "tier1"
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self.dense_experts: list[Any] = list(dense_experts)
        self.sparse_experts: list[SparseExpert] = list(sparse_experts)
        self.max_dev_tokens = int(max_dev_tokens)
        self.lam_grid = tuple(float(x) for x in lam_grid)
        self.vocab_size: int = 0
        self.n_dense: int = len(self.dense_experts)
        self.n_sparse: int = len(self.sparse_experts)
        self.conf_edges: np.ndarray = np.array([0.0, 0.33, 0.67], dtype=np.float64)
        self.ent_edges: np.ndarray = np.array([0.33, 0.67], dtype=np.float64)
        self.pi_bins: np.ndarray = np.zeros((12, self.n_dense + self.n_sparse), dtype=np.float64)
        self.pi_bins[:, 0] = 1.0
        self.fit_diagnostics: dict[str, Any] = {}
        self._fitted: bool = False

    def _collect_doc(self, doc_tokens: np.ndarray) -> tuple[np.ndarray, list[SparseQueryBatch]]:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(arr)
        p_d = np.empty((T, self.n_dense, self.vocab_size), dtype=np.float32)
        for k, exp in enumerate(self.dense_experts):
            p_d[:, k, :] = np.asarray(exp.predict_doc_probs(arr), dtype=np.float32)
        sp_l = [se.query_doc_sparse(arr) for se in self.sparse_experts]
        return p_d, sp_l

    def fit(
        self,
        dev_fit_docs: Sequence[np.ndarray],
        dev_val_docs: Sequence[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit 12-bin strictly convex linear mixture on `dev_fit_clean`, select λ on `dev_val_clean`."""
        V = int(vocab_size)
        self.vocab_size = V
        K_d = self.n_dense
        S = self.n_sparse
        M = K_d + S
        inv_log_v = 1.0 / math.log(float(V)) if V > 1 else 1.0

        sel_docs: list[np.ndarray] = []
        n_tot = 0
        for d in dev_fit_docs:
            arr = np.ascontiguousarray(d, dtype=np.int32)
            if len(arr) == 0:
                continue
            if n_tot > 0 and n_tot + len(arr) > self.max_dev_tokens:
                rem = self.max_dev_tokens - n_tot
                if rem >= 64:
                    sel_docs.append(arr[:rem])
                    n_tot += rem
                break
            sel_docs.append(arr)
            n_tot += len(arr)
            if n_tot >= self.max_dev_tokens:
                break
        if n_tot == 0:
            raise ValueError("BinnedLinearMix.fit received zero dev_fit tokens")

        # Streaming collection of ONLY (n_tot, M) target probs + 2 binning scalars (< 20 MB RAM!)
        P_tgt = np.empty((n_tot, M), dtype=np.float64)
        ent0_arr = np.empty(n_tot, dtype=np.float64)
        conf_arr = np.zeros(n_tot, dtype=np.float64)
        pos = 0
        for arr in sel_docs:
            T = len(arr)
            p_d, sp_l = self._collect_doc(arr)
            ar = np.arange(T)
            for k in range(K_d):
                P_tgt[pos : pos + T, k] = np.maximum(p_d[ar, k, arr].astype(np.float64), 1e-30)
            p0 = p_d[:, 0, :].astype(np.float64)
            ent0_arr[pos : pos + T] = -np.sum(
                np.where(p0 > 1e-30, p0 * np.log(np.maximum(p0, 1e-30)), 0.0), axis=1
            ) * inv_log_v
            if S > 0:
                c_doc = np.zeros(T, dtype=np.float64)
                p_d_mean = P_tgt[pos : pos + T, :K_d].mean(axis=1)
                for si, sb in enumerate(sp_l):
                    sp_p = _sparse_target_probs_numba(sb.toks, sb.probs, sb.lens, arr)
                    P_tgt[pos : pos + T, K_d + si] = np.where(sb.lens > 0, sp_p, p_d_mean)
                    c_doc = np.maximum(c_doc, np.where(sb.lens > 0, sb.confidence, 0.0))
                conf_arr[pos : pos + T] = c_doc
            else:
                conf_arr[pos : pos + T] = p0.max(axis=1)
            pos += T
            del p_d, sp_l

        self.conf_edges = _compute_quantile_edges_4(conf_arr)
        self.ent_edges = _compute_quantile_edges_3(ent0_arr)
        c_bins = np.searchsorted(self.conf_edges, conf_arr, side="left")
        e_bins = np.searchsorted(self.ent_edges, ent0_arr, side="left")
        bin_ids = c_bins * 3 + e_bins

        cand_pi: dict[float, np.ndarray] = {}
        for lam in self.lam_grid:
            pi_glob, _ = solve_convex_simplex_mix(P_tgt, lam=lam, prior_idx=0)
            pi_tbl = np.empty((12, M), dtype=np.float64)
            for b_id in range(12):
                idx_b = np.nonzero(bin_ids == b_id)[0]
                if len(idx_b) >= 16:
                    pi_b, _ = solve_convex_simplex_mix(P_tgt[idx_b], lam=lam, prior_idx=0)
                    pi_tbl[b_id] = pi_b
                else:
                    pi_tbl[b_id] = pi_glob
            cand_pi[lam] = pi_tbl

        val_docs_clean = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_val_docs if len(d) > 0]
        best_lam = self.lam_grid[0]
        best_val_nll = float("inf")
        val_nlls: dict[str, float] = {}
        if val_docs_clean:
            lam_list = list(cand_pi.keys())
            tot_nlls = {l: 0.0 for l in lam_list}
            tot_val_toks = 0
            for arr in val_docs_clean:
                T = len(arr)
                p_d, sp_l = self._collect_doc(arr)
                sp_packed = _pack_sparse_batches(sp_l, T)
                out_p = np.empty((T, V), dtype=np.float32)
                ar = np.arange(T)
                for l in lam_list:
                    _eval_linear_mix_range_f64(
                        p_d, *sp_packed, S > 0, self.conf_edges, self.ent_edges, cand_pi[l],
                        np.int32(0), np.int32(T), out_p,
                    )
                    pt = np.maximum(out_p[ar, arr].astype(np.float64), 1e-30)
                    tot_nlls[l] -= float(np.log(pt).sum())
                tot_val_toks += T
                del p_d, sp_l
            for l in lam_list:
                vn = tot_nlls[l] / float(max(1, tot_val_toks))
                val_nlls[str(l)] = float(vn)
                if vn < best_val_nll:
                    best_val_nll = vn
                    best_lam = l
        self.pi_bins = cand_pi[best_lam].copy()
        self.fit_diagnostics = {
            "variant": "binned_linear",
            "n_fit_tokens": int(n_tot),
            "n_dense": int(K_d),
            "n_sparse": int(S),
            "selected_lam": float(best_lam),
            "val_nlls": val_nlls,
            "best_val_nll": float(best_val_nll),
            "conf_edges": self.conf_edges.tolist(),
            "ent_edges": self.ent_edges.tolist(),
            "pi_bins": self.pi_bins.tolist(),
        }
        self._fitted = True

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("BinnedLinearMix.fit() must be called before predicting")
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(arr)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_d, sp_l = self._collect_doc(arr)
        sp_packed = _pack_sparse_batches(sp_l, T)
        out = np.empty((T, self.vocab_size), dtype=np.float32)
        _dispatch_nogil_chunks(
            T,
            lambda s, e: _eval_linear_mix_range_f64(
                p_d, *sp_packed, self.n_sparse > 0, self.conf_edges, self.ent_edges, self.pi_bins,
                np.int32(s), np.int32(e), out,
            ),
            min_per_worker=16,
        )
        return out

    def reset_batch(self, batch_size: int) -> None:
        if not self._fitted:
            raise RuntimeError("BinnedLinearMix.fit() must be called before streaming")
        B = int(batch_size)
        for exp in self.dense_experts:
            exp.reset_batch(B)
        for se in self.sparse_experts:
            se.reset_batch(B)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        B = len(idx)
        if B == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        p_d = np.empty((B, self.n_dense, self.vocab_size), dtype=np.float32)
        for k, exp in enumerate(self.dense_experts):
            p_d[:, k, :] = np.asarray(exp.step_predict_batch(idx), dtype=np.float32)
        sp_l = [se.step_query_sparse(idx) for se in self.sparse_experts]
        sp_packed = _pack_sparse_batches(sp_l, B)
        out = np.empty((B, self.vocab_size), dtype=np.float32)
        _dispatch_nogil_chunks(
            B,
            lambda s, e: _eval_linear_mix_range_f64(
                p_d, *sp_packed, self.n_sparse > 0, self.conf_edges, self.ent_edges, self.pi_bins,
                np.int32(s), np.int32(e), out,
            ),
            min_per_worker=16,
        )
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        if len(idx) == 0:
            return
        for exp in self.dense_experts:
            exp.step_observe_batch(idx, toks)
        for se in self.sparse_experts:
            se.step_observe_batch(idx, toks)


def fit_and_select_mv_combiner(
    dense_experts: Sequence[Any],
    sparse_experts: Sequence[SparseExpert],
    dev_fit_clean: Sequence[np.ndarray],
    dev_val_clean: Sequence[np.ndarray],
    vocab_size: int,
    *,
    name_prefix: str = "mix",
    max_dev_tokens: int = 160_000,
    fit_device: str = "cpu",
) -> tuple[str, Any, dict[str, Any]]:
    """Fit both §5 MV variants on `dev_fit_clean`, select strictly by lower `dev_val_clean` NLL (R7)."""
    gated = GatedExpertMix(
        dense_experts,
        sparse_experts,
        name=f"{name_prefix}_gated",
        max_dev_tokens=max_dev_tokens,
        fit_device=fit_device,
    )
    gated.fit(dev_fit_clean, dev_val_clean, vocab_size)
    nll_gated = float(gated.fit_diagnostics["best_val_nll"])

    linear = BinnedLinearMix(
        dense_experts,
        sparse_experts,
        name=f"{name_prefix}_linear",
        max_dev_tokens=max_dev_tokens,
    )
    linear.fit(dev_fit_clean, dev_val_clean, vocab_size)
    nll_linear = float(linear.fit_diagnostics["best_val_nll"])

    if nll_gated <= nll_linear:
        chosen_name = "gated_two_stage"
        chosen = gated
    else:
        chosen_name = "binned_linear"
        chosen = linear

    summary = {
        "selected_variant": chosen_name,
        "gated_two_stage_val_nll": nll_gated,
        "binned_linear_val_nll": nll_linear,
        "gated_diagnostics": gated.fit_diagnostics,
        "linear_diagnostics": linear.fit_diagnostics,
        "variants": {"gated_two_stage": gated, "binned_linear": linear},
    }
    return chosen_name, chosen, summary


__all__ = [
    "RUN13B_500M_FIT_TOKENS",
    "RUN13B_BPE_SHA256",
    "RUN13B_OVERLAP_SHA256",
    "RUN13B_S2B_500M_STRICT_WS_PPL",
    "RUN13B_S6B_B_500M_STRICT_WS_PPL",
    "RUN13B_S6B_C_500M_STRICT_WS_PPL",
    "RUNG_BYTES",
    "RUNG_ORDER",
    "BinnedLinearMix",
    "GatedExpertMix",
    "InfiniGramSparseExpertAdapter",
    "SlopeContext",
    "SparseExpert",
    "SparseQueryBatch",
    "build_rung_manifest",
    "build_smoke_slope_context",
    "certify_arm",
    "compute_alpha_c",
    "fit_and_select_mv_combiner",
    "lazy_sa_index",
    "load_acbl_v2_weights",
    "load_slope_context",
    "paired_view_bootstrap",
    "rung_doc_indices",
    "rung_fit_docs",
    "rung_fit_raw",
    "save_acbl_v2_weights",
    "select_nested_fit",
    "slope_report",
    "solve_convex_simplex_mix",
]
