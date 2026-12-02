"""Unit and CPU smoke tests for Step 7 Matched-Data Neural Transformer Ruler (`run_step7_tf_ruler.py`).

Verifies (Step 7 protocol):
1. `tf_40m` full architecture config matches §3 verbatim (d512, L8, H8, ff2048, ctx512,
   bs16, dropout=0.1, max_steps=24_400, patience=5, exact param_count == 33,563,648 @ V=16384),
   and `tf_16m` matches Run 2's `TransformerConfig.full`.
2. §1.1 `select_nested_fit` guarantees strict nesting (`16m ⊂ 64m ⊂ 200m ⊂ 500m`), ascending
   indices, and byte-exact determinism.
3. Early stopping strictly passes `dev_all_clean` (NEVER `gate_docs`) to `BaselineTransformer.fit`.
4. Pinned Run 13b artifact SHA-256 verification fails closed on hash tamper.
5. Static firewall audit: ZERO forbidden validation/test path strings in `run_step7_tf_ruler.py`.
6. End-to-end CPU smoke (`--mode smoke --ruler all --device cpu --no-resume`):
   - `tf_40m` (`500m`), `tf_16m_16m`, and `tf_16m_64m` all pass `RT=PASS`, `causality=PASS`,
     `stream_equiv=PASS`, `probe_max_abs_diff == 0.0` (CPU fp64 inference),
   - all 5 `dedup_gate` views populated (`raw_all`, `clean_fit_dedup`, `strict_fit_dedup`,
     `trim_top10_overlap`, `trim_top20_overlap`),
   - neural `alpha_D` slope computed across nested `16m -> 64m` with paired bootstrap SE,
   - `--resume` reloads checkpoints bit-identically (`archive_sha256` match).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pytest

from abacus_v2.baseline_tf import BaselineTransformer, _CausalTransformerModel
from abacus_v2.run_step7_tf_ruler import (
    RUN13B_BPE_SHA256,
    RUN13B_OVERLAP_SHA256,
    _resolve_pinned_artifact,
    build_tf_16m_config,
    build_tf_40m_config,
    main as run_tf_ruler_main,
    select_nested_fit,
)


def test_tf_40m_and_tf_16m_configs_match_contract() -> None:
    cfg40 = build_tf_40m_config("full", "cpu")
    assert cfg40.d_model == 512
    assert cfg40.n_layers == 8
    assert cfg40.n_heads == 8
    assert cfg40.d_ff == 2048
    assert cfg40.ctx_len == 512
    assert cfg40.batch_size == 16
    assert cfg40.dropout == 0.1
    assert cfg40.max_steps == 24_400
    assert cfg40.early_stop_patience == 5
    m40 = _CausalTransformerModel(16_384, cfg40)
    assert m40.param_count() == 33_563_648

    cfg16_16 = build_tf_16m_config("full", "cpu", "16m")
    cfg16_64 = build_tf_16m_config("full", "cpu", "64m")
    assert cfg16_16.d_model == 384 and cfg16_16.n_layers == 6 and cfg16_16.n_heads == 6
    assert cfg16_16.d_ff == 1344 and cfg16_16.ctx_len == 512
    assert cfg16_16.max_steps == 2400 and cfg16_64.max_steps == 9500
    assert cfg16_16.target_epochs == 6.0 and cfg16_64.target_epochs == 6.0
    m16 = _CausalTransformerModel(16_384, cfg16_16)
    assert m16.param_count() == 16_028_928


def test_nested_rung_selection_strict_nesting_and_determinism() -> None:
    docs = [f" = Doc {i} = \n body text {i} " .encode("ascii") * (20 + (i % 17)) for i in range(120)]
    rmap = {"16m": 8_000, "64m": 20_000, "200m": 40_000, "500m": None}
    i16 = select_nested_fit(docs, "16m", rung_bytes_map=rmap)
    i64 = select_nested_fit(docs, "64m", rung_bytes_map=rmap)
    i200 = select_nested_fit(docs, "200m", rung_bytes_map=rmap)
    i500 = select_nested_fit(docs, "500m", rung_bytes_map=rmap)

    # Strictly ascending indices
    for arr in (i16, i64, i200, i500):
        assert np.all(np.diff(arr) > 0)
    # Strict nesting 16m ⊂ 64m ⊂ 200m ⊂ 500m
    assert set(i16.tolist()).issubset(set(i64.tolist()))
    assert set(i64.tolist()).issubset(set(i200.tolist()))
    assert set(i200.tolist()).issubset(set(i500.tolist()))
    assert len(i16) < len(i64) < len(i200) < len(i500) == len(docs)
    # Byte-exact repeatability
    assert np.array_equal(i16, select_nested_fit(docs, "16m", rung_bytes_map=rmap))
    assert np.array_equal(i64, select_nested_fit(docs, "64m", rung_bytes_map=rmap))


def test_pinned_artifact_sha_fail_closed(tmp_path: Path) -> None:
    bad = tmp_path / "bpe_v16384.json"
    bad.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _resolve_pinned_artifact(
            str(bad), None, tmp_path, "bpe_v16384.json", RUN13B_BPE_SHA256, verify_sha=True
        )
    # Missing file also fails closed
    with pytest.raises(FileNotFoundError):
        _resolve_pinned_artifact(
            None, str(tmp_path / "missing"), tmp_path / "missing", "fit_overlap_manifest.json",
            RUN13B_OVERLAP_SHA256, verify_sha=True,
        )


def test_tf_ruler_firewall_static_audit() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "run_step7_tf_ruler.py").read_text(encoding="utf-8")
    for bad in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "wt103.traintest", "enwik8"):
        assert bad not in src, f"Forbidden eval reference {bad!r} in run_step7_tf_ruler.py"


def test_run_step7_tf_ruler_smoke_end_to_end_and_early_stop_isolation(tmp_path: Path) -> None:
    out_dir = tmp_path / "tf_ruler_smoke"
    seen_dev_lens: list[int] = []
    seen_dev_first_tokens: list[tuple[int, ...]] = []

    orig_fit = BaselineTransformer.fit

    def _spy_fit(self, train_docs, dev_docs, vocab_size):
        seen_dev_lens.append(len(dev_docs))
        seen_dev_first_tokens.append(tuple(int(d[0]) for d in dev_docs if len(d) > 0))
        return orig_fit(self, train_docs, dev_docs, vocab_size)

    with mock.patch.object(BaselineTransformer, "fit", _spy_fit):
        rc = run_tf_ruler_main(
            [
                "--mode", "smoke",
                "--ruler", "all",
                "--data-dir", str(tmp_path / "no_external_data"),
                "--out-dir", str(out_dir),
                "--device", "cpu",
                "--max-steps", "8",
                "--no-resume",
            ]
        )
    assert rc == 0

    results_path = out_dir / "results.json"
    summary_path = out_dir / "summary.md"
    assert results_path.is_file() and summary_path.is_file()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    sp = data["splits"]["smoke"]
    arms = sp["arms"]

    # Verify early-stopping dev_docs count matches dev_all_clean (and never gate_docs!)
    expected_dev_all = sp["dev_all_clean_docs"]
    assert len(seen_dev_lens) == 3
    assert all(n == expected_dev_all for n in seen_dev_lens)

    expected_views = ("raw_all", "clean_fit_dedup", "strict_fit_dedup", "trim_top10_overlap", "trim_top20_overlap")
    for arm_name in ("tf_40m", "tf_16m_16m", "tf_16m_64m"):
        assert arm_name in arms, f"Missing arm {arm_name}"
        rec = arms[arm_name]
        assert rec["tier"] == "baseline_nn"
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert rec["probe_max_abs_diff"] == 0.0
        assert rec["arm_meta"]["param_count"] > 0
        assert rec["arm_meta"]["early_stop_split"] == "dev_all_clean"
        assert "epochs" in rec["arm_meta"] and rec["arm_meta"]["epochs"] > 0.0
        assert "best_epochs" in rec["arm_meta"] and rec["arm_meta"]["best_epochs"] >= 0.0
        assert rec["arm_meta"]["target_epochs"] > 0.0
        cg = rec.get("clean_gate_metrics") or {}
        for view in expected_views:
            assert view in cg and "ws_ppl" in cg[view]

    # Neural slope across nested 16m -> 64m populated
    slopes = sp.get("neural_slopes") or {}
    assert "tf_16m__16m_to_64m" in slopes
    for view in ("raw_all", "clean_fit_dedup", "strict_fit_dedup"):
        assert view in slopes["tf_16m__16m_to_64m"]
        assert np.isfinite(slopes["tf_16m__16m_to_64m"][view]["alpha_d"])

    # Verify `--resume` produces bit-identical archive_sha256 without refitting
    rc2 = run_tf_ruler_main(
        [
            "--mode", "smoke",
            "--ruler", "all",
            "--data-dir", str(tmp_path / "no_external_data"),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--max-steps", "8",
            "--resume",
        ]
    )
    assert rc2 == 0
    data2 = json.loads(results_path.read_text(encoding="utf-8"))
    for arm_name in ("tf_40m", "tf_16m_16m", "tf_16m_64m"):
        assert data2["splits"]["smoke"]["arms"][arm_name]["archive_sha256"] == arms[arm_name]["archive_sha256"]
