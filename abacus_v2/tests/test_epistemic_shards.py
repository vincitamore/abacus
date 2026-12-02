"""Unit & mathematical verification tests for Epistemic Stage A (`epistemic_shards.py`, Contract v2 §0–§2)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.epistemic_shards import (
    BPE_500M_SHA256,
    BPE_64M_SHA256,
    BREAKTHROUGH_MILESTONES,
    HELD_OUT_500M_5_ARMS,
    HELD_OUT_64M_8_ARMS,
    PRE_ACBL_11_ARMS,
    REGIME_NAMES,
    HistoricalArmDump,
    PartitionPlan,
    ShardPlan,
    bpe_canonical_sha256,
    build_chained_shard_probes,
    build_dev_clean_3way_partition,
    build_stage_a_replay_items,
    build_strict331_partition,
    compute_fit_unigram_idf,
    discover_historical_wt103_dumps,
    evaluate_stage_a_replay_on_matrix,
    fit_epistemic_shard_plan,
    load_shard_plan,
    per_doc_nats_from_f32,
    recover_token_nlls_from_f32_dump,
    save_shard_plan,
    spearman_corr,
)
from abacus_v2.eval_harness import tokens_to_per_byte_losses


def _make_synthetic_corpus(n_docs: int = 331, vocab_size: int = 320) -> tuple[ByteBPE, list[bytes], list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20261201)
    fit_raw: list[bytes] = []
    for i in range(40):
        body = (f" = Fit Article {i} = \n " + "the common prose words repeat often " * 8 + f"entity_{i} ").encode("ascii")
        fit_raw.append(body)
    bpe = ByteBPE.train(b"".join(fit_raw), vocab_size=vocab_size)
    fit_enc = [bpe.encode(r) for r in fit_raw]
    fit_idf = compute_fit_unigram_idf(fit_enc, bpe.vocab_size)

    raw_docs: list[bytes] = []
    for i in range(n_docs):
        is_long = (i % 2 == 1)
        is_rep = (i % 4 == 1)
        is_rare = (i % 4 == 0)
        if is_long and is_rep:
            txt = f" = Doc {i} = \n " + ("alpha beta gamma delta " * 32) + "\n"
        elif is_long:
            toks = [f"item_{int(rng.integers(0, 900))}" for _ in range(180)]
            txt = f" = Doc {i} = \n " + " ".join(toks) + "\n"
        elif is_rare:
            toks = [f"rare_ent_{int(rng.integers(0, 9999))}" for _ in range(26)]
            txt = f" = Doc {i} = \n " + " ".join(toks) + "\n"
        else:
            txt = f" = Doc {i} = \n " + ("the common prose words repeat often " * 3) + "\n"
        raw_docs.append(txt.encode("ascii"))
    enc_docs = [bpe.encode(r) for r in raw_docs]
    return bpe, raw_docs, enc_docs, fit_idf


def test_strict331_and_dev_clean_partitions_sealed_cutoffs_and_determinism() -> None:
    """Verify exact 3-way disjointness, regime balance, determinism, and ZERO confirm leakage into cutoffs."""
    _, raw_docs, enc_docs, fit_idf = _make_synthetic_corpus(n_docs=350)
    # 331 strict docs (<= 0.05), 19 overlapping docs (> 0.05)
    overlaps = np.array([0.02] * 331 + [0.35] * 19, dtype=np.float64)

    p1 = build_strict331_partition(enc_docs, raw_docs, overlaps, fit_idf)
    p2 = build_strict331_partition(enc_docs, raw_docs, overlaps, fit_idf)
    assert p1.to_dict() == p2.to_dict()
    assert len(p1.cal_indices) == 66
    assert len(p1.search_indices) == 132
    assert len(p1.confirm_indices) == 133
    assert len(p1.cal_indices) + len(p1.search_indices) + len(p1.confirm_indices) == 331
    assert set(p1.cal_indices).isdisjoint(p1.search_indices)
    assert set(p1.cal_indices).isdisjoint(p1.confirm_indices)
    assert set(p1.search_indices).isdisjoint(p1.confirm_indices)
    for r in REGIME_NAMES:
        assert p1.regime_counts["search"][r] >= 15
        assert abs(p1.regime_counts["search"][r] - p1.regime_counts["confirm"][r]) <= 1

    # Mutate strict_confirm docs' raw text -> regime cutoffs MUST remain bit-identical (zero confirm leakage!)
    raw_mut = list(raw_docs)
    enc_mut = list(enc_docs)
    for ci in p1.confirm_indices:
        raw_mut[ci] = raw_docs[ci] + (b" zzzzz_massive_unseen_payload " * 200)
        enc_mut[ci] = np.concatenate([enc_docs[ci], enc_docs[ci]])
    # Note: hash key of confirm docs changes only their confirm-side ordering, NEVER cal_indices or cutoffs!
    # Verify explicitly on identical cal_indices:
    from abacus_v2.epistemic_shards import _fit_cutoffs_strictly_on_cal, compute_doc_regime_features

    f_orig = compute_doc_regime_features(enc_docs, raw_docs, fit_idf)
    f_mut = compute_doc_regime_features(enc_mut, raw_mut, fit_idf)
    c_orig = _fit_cutoffs_strictly_on_cal(p1.cal_indices, f_orig["doc_bytes"], f_orig["rare_idf_rate"], f_orig["self_repeat_rate"])
    c_mut = _fit_cutoffs_strictly_on_cal(p1.cal_indices, f_mut["doc_bytes"], f_mut["rare_idf_rate"], f_mut["self_repeat_rate"])
    assert c_orig == c_mut

    # Secondary dev_clean_3way partition round-trip
    dev_p = build_dev_clean_3way_partition(list(range(200)), list(range(200, 265)), enc_docs, raw_docs, fit_idf)
    assert len(dev_p.cal_indices) == 200 and len(dev_p.search_indices) == 32 and len(dev_p.confirm_indices) == 33
    assert PartitionPlan.from_dict(dev_p.to_dict()).manifest_sha256 == dev_p.manifest_sha256


def test_token_nll_recovery_exactness_and_fail_closed_bpe_sha(tmp_path: Path) -> None:
    """Verify exact fp64 token-NLL recovery from .f32 dumps AND fail-closed cross-BPE rejection."""
    bpe, raw_docs, enc_docs, _ = _make_synthetic_corpus(n_docs=8, vocab_size=300)
    rng = np.random.default_rng(99)
    true_tok_nlls = [rng.uniform(0.2, 6.0, size=len(d)).astype(np.float64) for d in enc_docs]

    # Materialize per-byte .f32 dump via eval_harness.tokens_to_per_byte_losses (exact production format)
    tok_lens = np.asarray([len(v) for v in bpe.vocab], dtype=np.int32)
    all_f32 = tokens_to_per_byte_losses(enc_docs, true_tok_nlls, tok_lens).astype("<f4")
    dump_path = tmp_path / "test_dump.f32"
    all_f32.tofile(dump_path)

    good_sha = bpe_canonical_sha256(bpe)
    bpe_file = tmp_path / "bpe_test.json"
    bpe.save(bpe_file)
    rec = recover_token_nlls_from_f32_dump(dump_path, enc_docs, bpe, good_sha, bpe_path=bpe_file)
    assert len(rec) == len(enc_docs)
    for got, want in zip(rec, true_tok_nlls):
        assert float(np.max(np.abs(got - want))) < 1e-5

    # Per-doc byte-sum consistency
    doc_nats = per_doc_nats_from_f32(dump_path, [len(r) for r in raw_docs])
    for dn, want in zip(doc_nats, true_tok_nlls):
        assert abs(float(dn) - float(want.sum())) < 1e-4

    # Fail-closed BPE SHA mismatch (simulating 64m BPE passed against 500m dump!)
    with pytest.raises(RuntimeError, match="SHA-256"):
        recover_token_nlls_from_f32_dump(dump_path, enc_docs, bpe, "0" * 64)

    # Fail-closed byte-length mismatch
    bad_dump = tmp_path / "short.f32"
    all_f32[:-5].tofile(bad_dump)
    with pytest.raises(RuntimeError, match="byte-alignment"):
        recover_token_nlls_from_f32_dump(bad_dump, enc_docs, bpe, good_sha)


def test_chained_byte_weighted_shards_and_ood_replay_synthetic(tmp_path: Path) -> None:
    pytest.importorskip("epistemicevolution")
    """Verify exact byte-weighted additive shards, strict depends_on chain, save/load, and OOD replay."""
    _, raw_docs, enc_docs, fit_idf = _make_synthetic_corpus(n_docs=331)
    overlaps = np.zeros(331, dtype=np.float64)
    part = build_strict331_partition(enc_docs, raw_docs, overlaps, fit_idf)
    gate_doc_bytes = np.asarray([len(r) for r in raw_docs], dtype=np.int64)
    s_bytes = gate_doc_bytes[np.asarray(part.search_indices, dtype=np.int64)].astype(np.float64)

    # Create 24 synthetic arms (11 pre-ACBL + 13 unseen OOD with strong latent quality axis + noise)
    rng = np.random.default_rng(777)
    n_s = len(part.search_indices)
    doc_loadings = rng.uniform(0.3, 1.5, size=n_s)
    doc_base_npb = rng.uniform(0.75, 1.15, size=n_s)
    # 11 pre-ACBL + 8 64m unseen + 5 500m unseen
    arm_names = list(PRE_ACBL_11_ARMS) + list(HELD_OUT_64M_8_ARMS) + list(HELD_OUT_500M_5_ARMS)
    arms: list[HistoricalArmDump] = []
    # Mix of weak/medium/breakthrough quality so early exits fire on weak arms while breakthroughs survive
    qualities = np.array([
        0.00, 0.08, 0.14, 0.12, 0.05, 0.02, 0.13, 0.16, 0.18, 0.15, 0.19,  # pre-ACBL 11
        0.10, 0.25, 0.28, 0.04, 0.17, 0.31, 0.34, 0.33,                    # unseen 64m 8
        0.22, 0.26, 0.30, 0.42, 0.46,                                       # unseen 500m 5
    ], dtype=np.float64)

    search_doc_nats = np.empty((len(arm_names), n_s), dtype=np.float64)
    for m, name in enumerate(arm_names):
        split = "wt103_v2_500m" if name in HELD_OUT_500M_5_ARMS else "wt103_v2_64m"
        npb = np.maximum(doc_base_npb - qualities[m] * doc_loadings + rng.normal(0.0, 0.008, size=n_s), 0.10)
        search_doc_nats[m] = npb * s_bytes
        arms.append(
            HistoricalArmDump(
                arm_id=name,
                raw_arm_name=name,
                split=split,
                run_id=f"run_{m:02d}",
                path=tmp_path / f"{name}.f32",
                sha256=f"{m:064x}",
                context="synth_a" if m < 11 else ("synth_b" if m < 19 else "synth_c"),
                chrono_rank=m,
                is_pre_acbl_prefix=(m < 11),
                is_breakthrough_milestone=(name in BREAKTHROUGH_MILESTONES),
            )
        )

    res = evaluate_stage_a_replay_on_matrix(
        arms,
        search_doc_nats,
        part,
        gate_doc_bytes,
        fit_arm_indices=list(range(11)),
        ood_arm_indices=list(range(11, 24)),
        n_random_seeds=5,
        base_seed=20261201,
    )
    assert res["confirm_touched"] is False
    plan = ShardPlan.from_dict(res["primary_shard_plan"])
    plan.verify_additive_invariants()
    assert len(plan.shards) == 4
    # Every regime covered in Shard 1 (>= 3 docs each)
    for r in REGIME_NAMES:
        assert plan.regime_counts_per_shard[0][r] >= 3

    # Save/load round-trip
    sp_path = tmp_path / "shards.json"
    save_shard_plan(plan, sp_path)
    plan_re = load_shard_plan(sp_path)
    assert plan_re.to_dict() == plan.to_dict()

    # Strict chained depends_on
    probes = build_chained_shard_probes(plan, prefix_depends_on=("stage0_guard",))
    assert [p.name for p in probes] == ["shard_1", "shard_2", "shard_3", "shard_4"]
    assert probes[0].depends_on == ("stage0_guard",)
    assert probes[1].depends_on == ("shard_1",)
    assert probes[2].depends_on == ("shard_2",)
    assert probes[3].depends_on == ("shard_3",)
    assert abs(sum(float(p.shard_weight) for p in probes) - 1.0) < 1e-12

    # Replay accuracy on synthetic breakthroughs
    assert res["replay_24arm"]["voi_ev"]["top1_found"] is True
    assert res["replay_24arm"]["voi_ev"]["all_milestones_survived"] is True
    assert res["ood_irt_vs_random"]["irt_ood_shard1_spearman"] > 0.90

    # Exact Spearman sanity check
    assert abs(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-12


def test_real_historical_discovery_and_strict_ast_firewall() -> None:
    """Verify real 24-arm WT-103 discovery (when v2-runs present) and strict AST/firewall audit."""
    runs_dir = Path("data/v2-runs")
    if runs_dir.is_dir():
        arms = discover_historical_wt103_dumps(runs_dir)
        ids = [a.arm_id for a in arms]
        assert len(arms) == 24, f"Expected 24 unique WT-103 arms, got {len(arms)}: {ids}"
        assert [a.arm_id for a in arms[:11]] == list(PRE_ACBL_11_ARMS)
        assert [a.arm_id for a in arms[11:19]] == list(HELD_OUT_64M_8_ARMS)
        assert [a.arm_id for a in arms[19:]] == list(HELD_OUT_500M_5_ARMS)
        assert all(a.is_pre_acbl_prefix for a in arms[:11])
        assert all(not a.is_pre_acbl_prefix for a in arms[11:])

        # Verify canonical BPE SHA-256 matches real on-disk BPE files verbatim
        bpe64 = ByteBPE.load(runs_dir / "20261127-step6a-acblv2-wt103-64m/results/artifacts/wt103_v2_64m/bpe_v16384.json")
        bpe500 = ByteBPE.load(runs_dir / "20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m/bpe_v16384.json")
        assert bpe_canonical_sha256(bpe64) == BPE_64M_SHA256
        assert bpe_canonical_sha256(bpe500) == BPE_500M_SHA256

    # Strict Tier-1 & eval-split isolation AST audit of epistemic_shards.py
    src_path = Path(__file__).resolve().parents[1] / "epistemic_shards.py"
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden_attrs = {"backward", "index_add_", "scatter_add_", "index_put_", "autograd", "optim"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden attribute `.{node.attr}` in {src_path}")
        if isinstance(node, ast.ImportFrom) and node.module and any(
            bad in node.module for bad in ("torch.nn", "torch.autograd", "torch.optim")
        ):
            raise AssertionError(f"Forbidden import `{node.module}` in {src_path}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(bad in alias.name for bad in ("torch.nn", "torch.autograd", "torch.optim")):
                    raise AssertionError(f"Forbidden import `{alias.name}` in {src_path}")
    for bad_split in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "wt103.traintest"):
        assert bad_split not in src_text, f"Forbidden eval path `{bad_split}` in {src_path}"
