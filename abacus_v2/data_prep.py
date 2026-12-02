"""Clean training-only data splits & exact M4 bundle/prompt-masking loader.

STRICT eval-split isolation INVARIANT:
This module NEVER opens or reads validation/test files (`wiki.valid.tokens`,
`wiki.test.tokens`, `wt103.trainvalid`, `wt103.traintest`, `validation-*.parquet`,
`test-*.parquet`, `enwik8`, or Shakespeare validation). Any forbidden path fails closed.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .bpe import ByteBPE

WT103_TRAIN_EXACT_BYTES: int = 539_209_157
WT103_V2_SEED: int = 20261123

_FORBIDDEN_PATH_RE = re.compile(
    r"(?:wiki\.(?:valid|test)\.tokens|wt103\.train(?:valid|test)|"
    r"(?:validation|test)-\d+-of-\d+\.parquet|enwik8|shakespeare)",
    re.IGNORECASE,
)

# Level-1 heading line at byte 0 or immediately following '\n': " = <Title> = \n"
# Note: excludes sub-headings " = = ... = = \n" via negative lookahead (?!=).
_LEVEL1_HEADING_RE = re.compile(rb"(?:^|(?<=\n)) = (?!=)[^\n]* = \n")

# Mid-line spliced heading detector: catches `sample_across.py:74-75`-style splices where
# a line does NOT start with " = " yet ends with an appended level-1 heading " = Title = \n".
_SPLICED_HEADING_LINE_RE = re.compile(rb"[^\n] = (?!=)[^=\n]+ = \r?$")


def assert_training_path_only(path: str | Path) -> Path:
    """Fail-closed guard enforcing eval-split isolation (never read validation/test splits)."""
    p = Path(path)
    target = f"{p.parent.name}/{p.name}" if p.parent.name else p.name
    if _FORBIDDEN_PATH_RE.search(target):
        raise PermissionError(
            f"eval-split isolation VIOLATION: refusing to open forbidden validation/test file {p}"
        )
    return p


@dataclass
class M4EvalMeta:
    """Exact m4_analyze.py unit-level prompt mask & teacher costs for 8 MB m4/fresh.txt."""

    fresh_bytes: int
    n_streams: int
    stream_starts: np.ndarray  # int64 (440,)
    stream_ends: np.ndarray  # int64 (440,)
    prompt_ends: np.ndarray  # int64 (440,) end byte of last prompt token in each stream
    # Canonical m4_analyze.py unit arrays (matching 7,997,157 bytes / 0.86811 teacher nats/B):
    unit_bounds: np.ndarray  # int64 (nu + 1,) [0, *we]
    unit_nbytes: np.ndarray  # int64 (nu,)
    unit_src_nats: np.ndarray  # float64 (nu,)
    unit_ok: np.ndarray  # bool (nu,) True for non-prompt units
    unit_stream_id: np.ndarray  # int64 (nu,)
    # Precomputed canonical teacher summary:
    canonical_nonprompt_bytes: int
    canonical_teacher_nats: float
    canonical_teacher_nats_per_byte: float
    # Exact raw-token non-prompt summary (8,001,513 bytes / 0.867933):
    raw_nonprompt_bytes: int
    raw_teacher_nats: float
    raw_teacher_nats_per_byte: float


@dataclass
class DataSplit:
    name: str
    fit_raw: list[bytes]
    dev_raw: list[bytes]
    gate_raw: list[bytes]
    m4_meta: M4EvalMeta | None = None
    manifest: dict = field(default_factory=dict)

    def encode_with_bpe(self, bpe: ByteBPE) -> EncodedSplit:
        return EncodedSplit(
            name=self.name,
            bpe=bpe,
            fit_docs=bpe.encode_docs(self.fit_raw),
            dev_docs=bpe.encode_docs(self.dev_raw),
            gate_docs=bpe.encode_docs(self.gate_raw),
            fit_raw=self.fit_raw,
            dev_raw=self.dev_raw,
            gate_raw=self.gate_raw,
            m4_meta=self.m4_meta,
            manifest=self.manifest,
        )


@dataclass
class EncodedSplit:
    name: str
    bpe: ByteBPE
    fit_docs: list[np.ndarray]
    dev_docs: list[np.ndarray]
    gate_docs: list[np.ndarray]
    fit_raw: list[bytes]
    dev_raw: list[bytes]
    gate_raw: list[bytes]
    m4_meta: M4EvalMeta | None = None
    manifest: dict = field(default_factory=dict)


def units_of(text: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Exact copy of m4_analyze.py:33-44."""
    g = np.frombuffer(text, dtype=np.uint8)
    nb = (g != 32) & (g != 10)
    start = np.zeros(len(g), dtype=bool)
    if len(g) > 0:
        start[0] = nb[0]
        start[1:] = nb[1:] & ~nb[:-1]
    wstart = np.nonzero(start)[0]
    isb = ~nb
    idx = np.nonzero(isb)[0]
    pos = np.searchsorted(idx, wstart, side="left")
    if len(idx) > 0:
        wend = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)], len(g))
    else:
        wend = np.full(len(wstart), len(g), dtype=np.int64)
    return wstart.astype(np.int64), wend.astype(np.int64)


def build_m4_eval_meta(fresh: bytes, npz_data: dict[str, np.ndarray]) -> M4EvalMeta:
    """Build exact m4_analyze.py prompt mask and teacher non-prompt baseline from fresh.txt/npz."""
    tstart = npz_data["start"].astype(np.int64)
    tcost = npz_data["cost"].astype(np.float64)
    tprompt = npz_data["prompt"].astype(bool)
    streams = npz_data["stream"].astype(np.int64)
    nst = len(streams)
    stream_ends = np.append(streams[1:], len(fresh)).astype(np.int64)
    tend = np.append(tstart[1:], len(fresh)).astype(np.int64)

    # Exact m4_analyze.py:80-90 unit construction
    ws, we = units_of(fresh)
    nu = len(ws)
    ubound = np.concatenate([np.zeros(1, dtype=np.int64), we])
    nbytes_u = ubound[1:] - ubound[:-1]
    tu = np.searchsorted(we, tstart, side="right")
    src_u = np.bincount(tu, weights=tcost, minlength=nu + 1)[:nu].astype(np.float64)
    prm_u = np.bincount(tu, weights=tprompt.astype(np.float64), minlength=nu + 1)[:nu] > 0
    ok = ~prm_u
    sid_u = np.searchsorted(streams, ws, side="right") - 1

    canon_bytes = int(nbytes_u[ok].sum())
    canon_nats = float(src_u[ok].sum())

    # Exact per-stream raw prompt_end[s] (contract )
    prompt_ends = np.empty(nst, dtype=np.int64)
    for s in range(nst):
        lo, hi = int(streams[s]), int(stream_ends[s])
        i0 = int(np.searchsorted(tstart, lo, side="left"))
        i1 = int(np.searchsorted(tstart, hi, side="left"))
        pr_idx = np.nonzero(tprompt[i0:i1])[0]
        if len(pr_idx) == 0:
            prompt_ends[s] = lo
        else:
            prompt_ends[s] = int(tend[i0 + int(pr_idx[-1])])

    raw_prompt_bytes = int((prompt_ends - streams).sum())
    raw_nonprompt_bytes = len(fresh) - raw_prompt_bytes
    raw_teacher_nats = float(tcost[~tprompt].sum())

    return M4EvalMeta(
        fresh_bytes=len(fresh),
        n_streams=nst,
        stream_starts=streams,
        stream_ends=stream_ends,
        prompt_ends=prompt_ends,
        unit_bounds=ubound,
        unit_nbytes=nbytes_u,
        unit_src_nats=src_u,
        unit_ok=ok,
        unit_stream_id=sid_u,
        canonical_nonprompt_bytes=canon_bytes,
        canonical_teacher_nats=canon_nats,
        canonical_teacher_nats_per_byte=canon_nats / float(canon_bytes),
        raw_nonprompt_bytes=raw_nonprompt_bytes,
        raw_teacher_nats=raw_teacher_nats,
        raw_teacher_nats_per_byte=raw_teacher_nats / float(raw_nonprompt_bytes),
    )


def split_articles_clean(data: bytes, *, require_blank_before: bool = False) -> list[bytes]:
    """Split WikiText-103 or M4 text cleanly into whole articles at level-1 heading lines.

    Each returned article begins at byte 0 with ' = <Title> = \\n' and ends at a newline.
    If `require_blank_before` is True, splits only at headings preceded by ' \\n' (or byte 0),
    matching WikiText-103 article separators cleanly.
    """
    if require_blank_before:
        pat = re.compile(rb"(?:^|(?<=\n \n)) = (?!=)[^\n]* = \n")
        starts = [m.start() for m in pat.finditer(data)]
        # Also catch byte 2 after leading b" \n" at start of wiki.train.tokens
        if data.startswith(b" \n = ") and (not starts or starts[0] != 2):
            m0 = _LEVEL1_HEADING_RE.match(data, 2)
            if m0 is not None:
                starts.insert(0, 2)
    else:
        starts = [m.start() for m in _LEVEL1_HEADING_RE.finditer(data)]

    if not starts:
        return [data] if data else []

    articles: list[bytes] = []
    n = len(data)
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else n
        chunk = data[s:e]
        if chunk:
            articles.append(chunk)
    return articles


def count_spliced_headings(docs: Sequence[bytes]) -> int:
    """Count lines that do not start with ' = ' yet contain a mid-line spliced ' = Title = '."""
    spliced = 0
    for doc in docs:
        for line in doc.split(b"\n"):
            if not line or line.startswith(b" = ") or b" = " not in line:
                continue
            if _SPLICED_HEADING_LINE_RE.search(line) is not None:
                spliced += 1
    return spliced


def assert_no_spliced_headings(docs: Sequence[bytes], label: str = "split") -> None:
    """Assert zero mid-line spliced ' = Title = ' headings and clean line/heading boundaries."""
    bad = count_spliced_headings(docs)
    if bad != 0:
        raise AssertionError(f"{label}: found {bad} mid-line spliced ' = Title = ' headings")
    for idx, doc in enumerate(docs):
        if not doc.startswith(b" = "):
            raise AssertionError(
                f"{label}: doc {idx} does not start with level-1 heading: {doc[:40]!r}"
            )
        if doc.startswith(b" = = "):
            raise AssertionError(
                f"{label}: doc {idx} starts with sub-heading instead of level-1 heading: {doc[:40]!r}"
            )
        if not doc.endswith(b"\n"):
            raise AssertionError(f"{label}: doc {idx} does not end at a newline boundary")


def _sha256_docs(docs: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(len(d).to_bytes(8, "little"))
        h.update(d)
    return h.hexdigest()


def _read_m4_member(bundle_or_dir: Path, member_name: str, max_bytes: int | None = None) -> bytes:
    if bundle_or_dir.is_dir():
        p = bundle_or_dir / member_name
        with p.open("rb") as f:
            return f.read() if max_bytes is None else f.read(max_bytes)
    with tarfile.open(bundle_or_dir, "r:gz") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            raise FileNotFoundError(f"Missing {member_name} inside {bundle_or_dir}")
        return f.read() if max_bytes is None else f.read(max_bytes)


def load_m4_split(
    bundle_or_dir: str | Path,
    size: str = "16m",
    *,
    dev_fraction: float = 1.0 / 9.0,
) -> DataSplit:
    """Load `m4-16m` or `m4-64m` from m4-bundle.tgz (or extracted directory).

    Train pool = m4/pile256.txt[:fit_bytes], split cleanly into whole streams on level-1
    heading lines. First 8/9 of whole streams -> fit_raw, last 1/9 -> dev_raw.
    gate_raw = all 440 streams of m4/fresh.txt sliced verbatim by m4/fresh.npz['stream'].
    """
    src = assert_training_path_only(bundle_or_dir)
    key = size.lower().replace("m4-", "").replace("m", "")
    if key not in ("16", "64", "256"):
        raise ValueError(f"Unsupported M4 split size {size!r}; expected '16m', '64m', or '256m'")

    meta = json.loads(_read_m4_member(src, "m4/meta.json").decode("utf-8"))
    fit_bytes = int(meta["fit"][key])

    pile_raw = _read_m4_member(src, "m4/pile256.txt", max_bytes=fit_bytes)
    if len(pile_raw) != fit_bytes:
        raise ValueError(f"Short read of m4/pile256.txt: got {len(pile_raw)}, expected {fit_bytes}")

    fresh_raw = _read_m4_member(src, "m4/fresh.txt")
    if len(fresh_raw) != int(meta["fresh_bytes"]):
        raise ValueError(
            f"m4/fresh.txt size {len(fresh_raw)} != meta.json fresh_bytes {meta['fresh_bytes']}"
        )
    fresh_npz_bytes = _read_m4_member(src, "m4/fresh.npz")
    with np.load(io.BytesIO(fresh_npz_bytes)) as z:
        npz_dict = {k: z[k] for k in z.files}

    m4_meta = build_m4_eval_meta(fresh_raw, npz_dict)

    # Split train pool cleanly at level-1 heading lines into whole stream/article docs
    train_docs = split_articles_clean(pile_raw, require_blank_before=False)
    n_train = len(train_docs)
    n_dev = max(1, int(round(n_train * dev_fraction)))
    n_fit = n_train - n_dev
    if n_fit < 1:
        raise ValueError(f"Too few M4 train docs ({n_train}) for dev_fraction={dev_fraction}")
    fit_raw = train_docs[:n_fit]
    dev_raw = train_docs[n_fit:]

    # Slice fresh.txt verbatim by m4/fresh.npz["stream"] (440 streams)
    gate_raw = [
        fresh_raw[int(m4_meta.stream_starts[s]) : int(m4_meta.stream_ends[s])]
        for s in range(m4_meta.n_streams)
    ]
    assert sum(len(g) for g in gate_raw) == len(fresh_raw)

    manifest = {
        "name": f"m4-{key}m",
        "source": str(src),
        "fit_pool_bytes": fit_bytes,
        "fit_docs": len(fit_raw),
        "fit_bytes": sum(len(d) for d in fit_raw),
        "dev_docs": len(dev_raw),
        "dev_bytes": sum(len(d) for d in dev_raw),
        "gate_docs": len(gate_raw),
        "gate_bytes": len(fresh_raw),
        "canonical_nonprompt_bytes": m4_meta.canonical_nonprompt_bytes,
        "canonical_teacher_nats_per_byte": m4_meta.canonical_teacher_nats_per_byte,
        "raw_nonprompt_bytes": m4_meta.raw_nonprompt_bytes,
        "raw_teacher_nats_per_byte": m4_meta.raw_teacher_nats_per_byte,
        "fit_sha256": _sha256_docs(fit_raw),
        "dev_sha256": _sha256_docs(dev_raw),
        "gate_sha256": _sha256_docs(gate_raw),
    }
    return DataSplit(
        name=f"m4-{key}m",
        fit_raw=fit_raw,
        dev_raw=dev_raw,
        gate_raw=gate_raw,
        m4_meta=m4_meta,
        manifest=manifest,
    )


def load_wt103_v2_64m(
    wiki_train_path: str | Path,
    *,
    fit_target_bytes: int = 58_200_000,
    dev_target_bytes: int = 7_300_000,
    gate_target_bytes: int = 8_200_000,
    n_strata: int = 64,
    seed: int = WT103_V2_SEED,
    manifest_out: str | Path | None = None,
    verify_exact_wt103_size: bool = True,
) -> DataSplit:
    """Build clean whole-article wt103_v2_64m split strictly from wiki.train.tokens.

    Samples 3 disjoint whole-article sets (fit ~58.2 MB, dev ~7.3 MB, gate ~8.2 MB)
    evenly across n_strata corpus strata with deterministic seed=20261123, asserting
    ZERO mid-line spliced ' = Title = ' headings in every article.
    """
    src = assert_training_path_only(wiki_train_path)
    raw = src.read_bytes()
    if verify_exact_wt103_size and len(raw) != WT103_TRAIN_EXACT_BYTES:
        raise ValueError(
            f"Expected exact wiki.train.tokens size {WT103_TRAIN_EXACT_BYTES} B, got {len(raw)} B"
        )

    articles = split_articles_clean(raw, require_blank_before=True)
    n_art = len(articles)
    if n_art < 3:
        raise ValueError(f"Expected >= 3 articles in {src}, found {n_art}")

    eff_strata = min(n_strata, max(1, n_art // 3))
    rng = np.random.default_rng(seed)

    fit_idx: list[int] = []
    dev_idx: list[int] = []
    gate_idx: list[int] = []
    fit_b = 0
    dev_b = 0
    gate_b = 0

    for k in range(eff_strata):
        lo = (k * n_art) // eff_strata
        hi = ((k + 1) * n_art) // eff_strata
        pool = np.arange(lo, hi, dtype=np.int64)
        rng.shuffle(pool)

        # Cumulative stratum targets prevent drift across strata
        want_gate = ((k + 1) * gate_target_bytes) // eff_strata
        want_dev = ((k + 1) * dev_target_bytes) // eff_strata
        want_fit = ((k + 1) * fit_target_bytes) // eff_strata

        for a_i in pool.tolist():
            alen = len(articles[a_i])
            if gate_b < want_gate:
                gate_idx.append(a_i)
                gate_b += alen
            elif dev_b < want_dev:
                dev_idx.append(a_i)
                dev_b += alen
            elif fit_b < want_fit:
                fit_idx.append(a_i)
                fit_b += alen
            else:
                break

    # Preserve corpus order within each disjoint split
    fit_idx.sort()
    dev_idx.sort()
    gate_idx.sort()

    set_fit, set_dev, set_gate = set(fit_idx), set(dev_idx), set(gate_idx)
    if not (set_fit.isdisjoint(set_dev) and set_fit.isdisjoint(set_gate) and set_dev.isdisjoint(set_gate)):
        raise AssertionError("Article overlap detected between fit, dev, and gate splits")

    fit_raw = [articles[i] for i in fit_idx]
    dev_raw = [articles[i] for i in dev_idx]
    gate_raw = [articles[i] for i in gate_idx]

    assert_no_spliced_headings(fit_raw, "wt103_v2_64m.fit")
    assert_no_spliced_headings(dev_raw, "wt103_v2_64m.dev")
    assert_no_spliced_headings(gate_raw, "wt103_v2_64m.gate")

    manifest = {
        "name": "wt103_v2_64m",
        "source": str(src),
        "source_bytes": len(raw),
        "total_articles_parsed": n_art,
        "seed": seed,
        "n_strata": eff_strata,
        "fit_docs": len(fit_raw),
        "fit_bytes": fit_b,
        "dev_docs": len(dev_raw),
        "dev_bytes": dev_b,
        "gate_docs": len(gate_raw),
        "gate_bytes": gate_b,
        "fit_sha256": _sha256_docs(fit_raw),
        "dev_sha256": _sha256_docs(dev_raw),
        "gate_sha256": _sha256_docs(gate_raw),
        "fit_indices": fit_idx,
        "dev_indices": dev_idx,
        "gate_indices": gate_idx,
    }
    if manifest_out is not None:
        mp = Path(manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return DataSplit(
        name="wt103_v2_64m",
        fit_raw=fit_raw,
        dev_raw=dev_raw,
        gate_raw=gate_raw,
        m4_meta=None,
        manifest=manifest,
    )


def load_wt103_v2_500m(
    wiki_train_path: str | Path,
    *,
    dev_target_bytes: int = 7_300_000,
    gate_target_bytes: int = 8_200_000,
    n_strata: int = 64,
    seed: int = WT103_V2_SEED,
    manifest_out: str | Path | None = None,
    verify_exact_wt103_size: bool = True,
) -> DataSplit:
    """Build full training-only wt103_v2_500m split strictly inside wiki.train.tokens.

    Uses the EXACT same stratified gate (~8.2 MB) then dev (~7.3 MB) selection loop as
    `load_wt103_v2_64m` (producing bit-identical `dev_sha256` and `gate_sha256` for
    zero-confounder scaling comparisons), then assigns ALL remaining whole articles in
    every stratum to `fit_raw` (~523.7 MB, ~9.00x fit scale). Zero valid/test touch.
    """
    src = assert_training_path_only(wiki_train_path)
    raw = src.read_bytes()
    source_bytes = len(raw)
    if verify_exact_wt103_size and source_bytes != WT103_TRAIN_EXACT_BYTES:
        raise ValueError(
            f"Expected exact wiki.train.tokens size {WT103_TRAIN_EXACT_BYTES} B, got {source_bytes} B"
        )

    articles = split_articles_clean(raw, require_blank_before=True)
    del raw
    n_art = len(articles)
    if n_art < 3:
        raise ValueError(f"Expected >= 3 articles in {src}, found {n_art}")

    eff_strata = min(n_strata, max(1, n_art // 3))
    rng = np.random.default_rng(seed)

    fit_idx: list[int] = []
    dev_idx: list[int] = []
    gate_idx: list[int] = []
    fit_b = 0
    dev_b = 0
    gate_b = 0

    for k in range(eff_strata):
        lo = (k * n_art) // eff_strata
        hi = ((k + 1) * n_art) // eff_strata
        pool = np.arange(lo, hi, dtype=np.int64)
        rng.shuffle(pool)

        want_gate = ((k + 1) * gate_target_bytes) // eff_strata
        want_dev = ((k + 1) * dev_target_bytes) // eff_strata

        for a_i in pool.tolist():
            alen = len(articles[a_i])
            if gate_b < want_gate:
                gate_idx.append(a_i)
                gate_b += alen
            elif dev_b < want_dev:
                dev_idx.append(a_i)
                dev_b += alen
            else:
                fit_idx.append(a_i)
                fit_b += alen

    fit_idx.sort()
    dev_idx.sort()
    gate_idx.sort()

    set_fit, set_dev, set_gate = set(fit_idx), set(dev_idx), set(gate_idx)
    if not (set_fit.isdisjoint(set_dev) and set_fit.isdisjoint(set_gate) and set_dev.isdisjoint(set_gate)):
        raise AssertionError("Article overlap detected between fit, dev, and gate splits")
    if len(set_fit) + len(set_dev) + len(set_gate) != n_art:
        raise AssertionError("wt103_v2_500m failed to partition all training articles")

    fit_raw = [articles[i] for i in fit_idx]
    dev_raw = [articles[i] for i in dev_idx]
    gate_raw = [articles[i] for i in gate_idx]
    del articles

    assert_no_spliced_headings(fit_raw, "wt103_v2_500m.fit")
    assert_no_spliced_headings(dev_raw, "wt103_v2_500m.dev")
    assert_no_spliced_headings(gate_raw, "wt103_v2_500m.gate")

    manifest = {
        "name": "wt103_v2_500m",
        "source": str(src),
        "source_bytes": source_bytes,
        "total_articles_parsed": n_art,
        "seed": seed,
        "n_strata": eff_strata,
        "fit_docs": len(fit_raw),
        "fit_bytes": fit_b,
        "dev_docs": len(dev_raw),
        "dev_bytes": dev_b,
        "gate_docs": len(gate_raw),
        "gate_bytes": gate_b,
        "fit_sha256": _sha256_docs(fit_raw),
        "dev_sha256": _sha256_docs(dev_raw),
        "gate_sha256": _sha256_docs(gate_raw),
        "fit_indices": fit_idx,
        "dev_indices": dev_idx,
        "gate_indices": gate_idx,
    }
    if manifest_out is not None:
        mp = Path(manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return DataSplit(
        name="wt103_v2_500m",
        fit_raw=fit_raw,
        dev_raw=dev_raw,
        gate_raw=gate_raw,
        m4_meta=None,
        manifest=manifest,
    )


def build_smoke_split(
    wiki_train_path: str | Path | None = None,
    *,
    fit_bytes: int = 180_000,
    dev_bytes: int = 36_000,
    gate_bytes: int = 36_000,
) -> DataSplit:
    """Build a fast (~256 KB) clean whole-article smoke split from wiki.train.tokens or synthetic text."""
    if wiki_train_path is not None and Path(wiki_train_path).exists():
        src = assert_training_path_only(wiki_train_path)
        # Read only the first 2 MB of wiki.train.tokens (fast, low RAM, training-only!)
        with src.open("rb") as f:
            chunk = f.read(2_000_000)
        articles = split_articles_clean(chunk, require_blank_before=True)
        # Drop last article since 2 MB cut may truncate it mid-line
        if len(articles) > 4:
            articles = articles[:-1]
        fit_raw: list[bytes] = []
        dev_raw: list[bytes] = []
        gate_raw: list[bytes] = []
        fb = db = gb = 0
        for art in articles:
            if fb < fit_bytes:
                fit_raw.append(art)
                fb += len(art)
            elif db < dev_bytes:
                dev_raw.append(art)
                db += len(art)
            elif gb < gate_bytes:
                gate_raw.append(art)
                gb += len(art)
            else:
                break
        if fit_raw and dev_raw and gate_raw:
            assert_no_spliced_headings(fit_raw, "smoke.fit")
            assert_no_spliced_headings(dev_raw, "smoke.dev")
            assert_no_spliced_headings(gate_raw, "smoke.gate")
            return DataSplit(
                name="smoke",
                fit_raw=fit_raw,
                dev_raw=dev_raw,
                gate_raw=gate_raw,
                m4_meta=None,
                manifest={
                    "name": "smoke",
                    "source": str(src),
                    "fit_docs": len(fit_raw),
                    "fit_bytes": fb,
                    "dev_docs": len(dev_raw),
                    "dev_bytes": db,
                    "gate_docs": len(gate_raw),
                    "gate_bytes": gb,
                },
            )

    # Pure deterministic synthetic Wikipedia-like articles fallback
    rng = np.random.default_rng(20261123)
    vocab_words = [
        b"the", b"of", b"and", b"in", b"to", b"was", b"is", b"for", b"on", b"with",
        b"canal", b"bridge", b"river", b"history", b"city", b"built", b"century",
        b"north", b"south", b"west", b"east", b"battle", b"kingdom", b"empire",
        b"railway", b"station", b"line", b"route", b"island", b"harbor", b"<unk>",
        b"1840", b"1912", b"2011", b",", b".", b";", b"@-@",
    ]
    def _make_article(idx: int, n_sent: int) -> bytes:
        title = f" = Synthetic Article {idx} = \n \n ".encode("utf-8")
        parts = [title]
        for _ in range(n_sent):
            w_idx = rng.integers(0, len(vocab_words), size=18)
            sent = b" ".join(vocab_words[i] for i in w_idx) + b" . \n"
            parts.append(sent)
        parts.append(b" \n")
        return b"".join(parts)

    fit_raw = [_make_article(i, 40) for i in range(40)]
    dev_raw = [_make_article(40 + i, 35) for i in range(8)]
    gate_raw = [_make_article(48 + i, 35) for i in range(8)]
    assert_no_spliced_headings(fit_raw, "smoke.fit")
    assert_no_spliced_headings(dev_raw, "smoke.dev")
    assert_no_spliced_headings(gate_raw, "smoke.gate")
    return DataSplit(
        name="smoke",
        fit_raw=fit_raw,
        dev_raw=dev_raw,
        gate_raw=gate_raw,
        m4_meta=None,
        manifest={
            "name": "smoke",
            "source": "synthetic",
            "fit_docs": len(fit_raw),
            "fit_bytes": sum(len(d) for d in fit_raw),
            "dev_docs": len(dev_raw),
            "dev_bytes": sum(len(d) for d in dev_raw),
            "gate_docs": len(gate_raw),
            "gate_bytes": sum(len(d) for d in gate_raw),
        },
    )
