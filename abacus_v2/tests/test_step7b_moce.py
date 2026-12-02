"""Comprehensive local CPU unit, FD, parity, causality, R2-reload, AST, and smoke tests for Track 7B (MoCE-Tree)."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
from abacus_v2.dasan import configure_determinism
from abacus_v2.eval_harness import evaluate_predictor, verify_batch_stream_equiv, verify_causality
from abacus_v2.moce_tree import (
    FrequencyClassTree,
    HierarchicalKMeansRouter,
    MoCETreeConfig,
    MoCETreePredictor,
    _argmin_lexsort_f64,
    _build_class_grouped_h_and_y,
    benchmark_kb1_speed,
    build_frequency_class_tree,
    extract_doc_h_f64_exact,
    extract_frozen_h_cache_f16,
    fit_hierarchical_router,
    load_frozen_acbl_v2,
)
from abacus_v2.run_step7b_moce import (
    _evaluate_track7b_kill_bars,
    merge_step7b_runs,
    run_step7b_moce,
)
from abacus_v2.slope_lab import build_smoke_slope_context, rung_fit_docs, save_acbl_v2_weights


def _make_tiny_acbl_and_data(tmp_path: Path):
    configure_determinism(20261201)
    ctx = build_smoke_slope_context(
        data_dir="data/no_external",
        out_dir=tmp_path / "ctx",
        vocab_size=256,
        fit_max_docs=10,
        fit_max_doc_bytes=768,
    )
    fit_docs = rung_fit_docs(ctx, "64m")
    acbl_cfg = ACBLv2Config.smoke(device="cpu")
    acbl_cfg.n_sweeps = 1
    acbl_cfg.half_corpus_sweeps = 0
    acbl_cfg.sweep0_v_maxiter = 3
    acbl_cfg.full_maxiters = (3, 3, 3, 4)
    acbl_cfg.final_v_polish_maxiter = 2
    acbl_base = ACBLv2Predictor(acbl_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2_tiny")
    acbl_base.fit(fit_docs, ctx.dev_all_clean, ctx.bpe.vocab_size)
    w_path = tmp_path / "acbl_v2_tiny.npz"
    save_acbl_v2_weights(acbl_base, w_path)
    acbl = load_frozen_acbl_v2(w_path, fit_docs, ctx.bpe.vocab, piece_map=ctx.piece_map, device="cpu")
    return ctx, fit_docs, acbl


def test_tree_and_router_determinism_and_ties(tmp_path: Path) -> None:
    """R2 + R3: Deterministic FrequencyClassTree & HierarchicalKMeansRouter + exact lexsort tie-breaking."""
    rng = np.random.default_rng(7)
    docs = [rng.integers(0, 128, size=200, dtype=np.int32) for _ in range(5)]

    t1 = build_frequency_class_tree(docs, vocab_size=128, n_classes=16)
    t2 = build_frequency_class_tree(docs, vocab_size=128, n_classes=16)
    assert t1.sha256 == t2.sha256
    assert t1.n_classes == 16
    # Exact partition of 0..V-1
    assert np.array_equal(np.sort(t1.class_members), np.arange(128, dtype=np.int32))
    for w in range(128):
        c = int(t1.tok_to_class[w])
        sl = int(t1.tok_to_slot[w])
        assert int(t1.class_members[int(t1.class_offsets[c]) + sl]) == w

    # .npz round-trip preserves SHA-256 and exact arrays
    p_tree = tmp_path / "tree.npz"
    np.savez(p_tree, **t1.to_npz_dict())
    with np.load(p_tree, allow_pickle=False) as zf:
        t3 = FrequencyClassTree.from_npz(zf)
    assert t3.sha256 == t1.sha256
    assert np.array_equal(t3.tok_to_class, t1.tok_to_class)

    # Exact lexsort tie-breaking: equidistant distances must pick LOWEST global index
    dists = np.array([[1.5, 1.5, 1.5], [2.0, 0.5, 0.5], [3.0, 2.0, 1.0]], dtype=np.float64)
    picks = _argmin_lexsort_f64(dists)
    assert np.array_equal(picks, np.array([0, 1, 2], dtype=np.int32))

    # HierarchicalKMeansRouter determinism, 0.0 ULP batch == stream routing, & .npz reload
    h_f16 = rng.standard_normal((1200, 16)).astype(np.float16)
    r1 = fit_hierarchical_router(h_f16, branching=(2, 2, 2), sample_tokens=600, lloyd_iters=6, seed=123)
    r2 = fit_hierarchical_router(h_f16, branching=(2, 2, 2), sample_tokens=600, lloyd_iters=6, seed=123)
    assert r1.sha256 == r2.sha256
    assert r1.level_ks == (2, 4, 8)

    h_test = rng.standard_normal((73, 16)).astype(np.float64)
    rp_batch = r1.route_h_f64(h_test)
    rp_single = np.hstack([r1.route_h_f64(h_test[i : i + 1]) for i in range(len(h_test))])
    assert np.array_equal(rp_batch, rp_single)

    p_r = tmp_path / "router.npz"
    np.savez(p_r, **r1.to_npz_dict())
    with np.load(p_r, allow_pickle=False) as zf:
        r3 = HierarchicalKMeansRouter.from_npz(zf)
    assert r3.sha256 == r1.sha256
    assert np.array_equal(r3.route_h_f64(h_test), rp_batch)


def test_convex_readout_gradients_fd_and_nll_parity(tmp_path: Path) -> None:
    """Exact fp64 central FD (< 1e-6) for base cls/word/fused & expert cls/word + Jacobi invariance + NLL parity."""
    ctx, fit_docs, acbl = _make_tiny_acbl_and_data(tmp_path)
    h_fit_f16, y_fit = extract_frozen_h_cache_f16(acbl, fit_docs[:4])
    h_sub_f64 = h_fit_f16[:256].astype(np.float64)
    y_sub = y_fit[:256]

    cfg = MoCETreeConfig.smoke(device="cpu")
    cfg.n_classes = 8
    cfg.router_branching = (2, 2, 2)
    cfg.support_caps = (16, 12, 8)
    moce = MoCETreePredictor(acbl=acbl, cfg=cfg, name="fd_moce")
    moce.tree = build_frequency_class_tree(fit_docs, acbl.vocab_size, n_classes=8)
    moce.router = fit_hierarchical_router(h_fit_f16, branching=(2, 2, 2), sample_tokens=256, lloyd_iters=4, seed=9)
    h_grp, cls_ptr, y_slot_grp = _build_class_grouped_h_and_y(h_sub_f64, y_sub, moce.tree)

    rng = np.random.default_rng(42)
    c_num, v, d = moce.tree.n_classes, moce.vocab_size, moce.d_out
    moce.W_c0 = rng.normal(0.0, 0.1, size=(c_num, d))
    moce.b_c0 = rng.normal(0.0, 0.1, size=(c_num,))
    moce.V_tok0 = rng.normal(0.0, 0.05, size=(v, d))
    moce.V_first0 = rng.normal(0.0, 0.05, size=(moce.n_sf, d))
    moce.V_last0 = rng.normal(0.0, 0.05, size=(moce.n_sl, d))
    moce.b0 = rng.normal(0.0, 0.1, size=(v,))
    moce._sync_v0_eff()

    eps = 1e-6

    # 1. Base class FD + Jacobi preconditioning invariance
    x_cls = moce._pack_base_cls()
    l_c, g_c = moce.base_cls_loss_and_grad(x_cls, h_grp, cls_ptr, force_fp64=True)
    sc_c = rng.uniform(0.5, 2.0, size=len(x_cls))
    l_cp, g_cp = moce.base_cls_loss_and_grad(x_cls / sc_c, h_grp, cls_ptr, force_fp64=True, precond_scale=sc_c)
    assert abs(l_c - l_cp) < 1e-12
    assert float(np.max(np.abs(g_cp - sc_c * g_c))) < 1e-12
    for idx in rng.choice(len(x_cls), size=12, replace=False):
        xp, xm = x_cls.copy(), x_cls.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (
            moce.base_cls_loss_and_grad(xp, h_grp, cls_ptr, force_fp64=True)[0]
            - moce.base_cls_loss_and_grad(xm, h_grp, cls_ptr, force_fp64=True)[0]
        ) / (2.0 * eps)
        assert abs(fd - g_c[idx]) <= 1e-8 + 1e-6 * max(abs(fd), abs(g_c[idx]))

    # 2. Base word FD (covering V_tok, V_first, V_last, b) + exact additivity with base_fused!
    x_w = moce._pack_base_word()
    l_w, g_w = moce.base_word_loss_and_grad(x_w, h_grp, cls_ptr, y_slot_grp, force_fp64=True)
    l_f, gf_c, gf_w = moce.base_fused_loss_and_grad(x_cls, x_w, h_grp, cls_ptr, y_slot_grp, force_fp64=True)
    assert abs((l_c + l_w) - l_f) < 1e-12
    assert float(np.max(np.abs(gf_c - g_c))) < 1e-12
    assert float(np.max(np.abs(gf_w - g_w))) < 1e-12

    # Probe coordinates across V_tok, V_first, V_last, and b
    offsets = [0, v * d, v * d + moce.n_sf * d, v * d + (moce.n_sf + moce.n_sl) * d, len(x_w)]
    probe_w: list[int] = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        if b > a:
            probe_w.extend(rng.choice(np.arange(a, b), size=min(4, b - a), replace=False).tolist())
    for idx in probe_w:
        xp, xm = x_w.copy(), x_w.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (
            moce.base_word_loss_and_grad(xp, h_grp, cls_ptr, y_slot_grp, force_fp64=True)[0]
            - moce.base_word_loss_and_grad(xm, h_grp, cls_ptr, y_slot_grp, force_fp64=True)[0]
        ) / (2.0 * eps)
        assert abs(fd - g_w[idx]) <= 1e-8 + 1e-6 * max(abs(fd), abs(g_w[idx]))

    # 3. Expert class FD & support-restricted expert word FD
    lam_eff = 2.5e-3
    x_ec = rng.normal(0.0, 0.05, size=c_num * d + c_num)
    _, g_ec = moce.expert_cls_loss_and_grad(x_ec, moce.W_c0, moce.b_c0, h_grp, cls_ptr, lam_eff, force_fp64=True)
    for idx in rng.choice(len(x_ec), size=10, replace=False):
        xp, xm = x_ec.copy(), x_ec.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (
            moce.expert_cls_loss_and_grad(xp, moce.W_c0, moce.b_c0, h_grp, cls_ptr, lam_eff, force_fp64=True)[0]
            - moce.expert_cls_loss_and_grad(xm, moce.W_c0, moce.b_c0, h_grp, cls_ptr, lam_eff, force_fp64=True)[0]
        ) / (2.0 * eps)
        assert abs(fd - g_ec[idx]) <= 1e-8 + 1e-6 * max(abs(fd), abs(g_ec[idx]))

    stoks = np.sort(rng.choice(v, size=16, replace=False).astype(np.int32))
    sup_ord_idx = moce._build_sup_ord_idx(stoks)
    v_par_ord = moce.V_eff0[moce.tree.class_members]
    x_ew = rng.normal(0.0, 0.05, size=len(stoks) * d + v)
    _, g_ew = moce.expert_word_loss_and_grad(
        x_ew, v_par_ord, moce.b0, stoks, sup_ord_idx, h_grp, cls_ptr, y_slot_grp, lam_eff, force_fp64=True
    )
    probe_ew = (
        rng.choice(len(stoks) * d, size=6, replace=False).tolist()
        + rng.choice(np.arange(len(stoks) * d, len(x_ew)), size=6, replace=False).tolist()
    )
    for idx in probe_ew:
        xp, xm = x_ew.copy(), x_ew.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (
            moce.expert_word_loss_and_grad(
                xp, v_par_ord, moce.b0, stoks, sup_ord_idx, h_grp, cls_ptr, y_slot_grp, lam_eff, force_fp64=True
            )[0]
            - moce.expert_word_loss_and_grad(
                xm, v_par_ord, moce.b0, stoks, sup_ord_idx, h_grp, cls_ptr, y_slot_grp, lam_eff, force_fp64=True
            )[0]
        ) / (2.0 * eps)
        assert abs(fd - g_ew[idx]) <= 1e-8 + 1e-6 * max(abs(fd), abs(g_ew[idx]))

    # 4. Exact parity between fast target-class dev NLL and full eval_moce_probs_from_h_f64!
    moce.fit(fit_docs, ctx.dev_all_clean, verbose=False)
    h_doc = extract_doc_h_f64_exact(acbl, ctx.dev_val_clean[0])
    y_doc = np.ascontiguousarray(ctx.dev_val_clean[0], dtype=np.int32)
    r_doc = moce.router.route_h_f64(h_doc)
    for lvl_i in (0, moce.selected_level):
        view = moce.as_level_view(lvl_i)
        p_full = view.eval_moce_probs_from_h_f64(h_doc)
        assert np.allclose(p_full.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)
        nll_from_probs = float(-np.mean(np.log(np.maximum(p_full[np.arange(len(y_doc)), y_doc].astype(np.float64), 1e-30))))
        nll_fast = moce._eval_h_target_nll_f64(h_doc, y_doc, r_doc, level_idx=lvl_i)
        assert abs(nll_from_probs - nll_fast) < 1e-6


def test_moce_zero_ulp_parity_causality_rt_and_r2_reload(tmp_path: Path) -> None:
    """R1 + R2 + R6: 0.0 ULP batch==stream (uneven/permuted), causality, RT=PASS, & exact .npz reload for K=1 & K*."""
    ctx, fit_docs, acbl = _make_tiny_acbl_and_data(tmp_path)
    cfg = MoCETreeConfig.smoke(device="cpu")
    cfg.n_classes = 8
    cfg.router_branching = (2, 2, 2)
    cfg.support_caps = (16, 12, 8)
    cfg.base_cls_maxiter = 6
    cfg.base_word_maxiter = 6
    cfg.expert_cls_maxiter = 5
    cfg.expert_word_maxiter = 5
    moce = MoCETreePredictor(acbl=acbl, cfg=cfg, name="test_moce")
    moce.fit(fit_docs, ctx.dev_all_clean, verbose=False)

    # R2: Save & reload into fresh instance -> 0.0 ULP identical predictions
    art_p = tmp_path / "moce_frozen.npz"
    sha_file = moce.save_artifact(art_p)
    assert len(sha_file) == 64

    reloaded = MoCETreePredictor(acbl=acbl, cfg=cfg, name="test_moce_reloaded")
    assert reloaded.load_artifact(art_p)
    assert reloaded.artifact_sha256 == moce.artifact_sha256
    assert reloaded.selected_level == moce.selected_level

    sample_docs = list(ctx.enc.gate_docs[:4])
    for lvl_i in (0, reloaded.selected_level):
        v_orig = moce.as_level_view(lvl_i)
        v_rel = reloaded.as_level_view(lvl_i)
        for doc in sample_docs[:2]:
            p1 = v_orig.predict_doc_probs(doc)
            p2 = v_rel.predict_doc_probs(doc)
            assert float(np.max(np.abs(p1 - p2))) == 0.0

        # Exact single-doc & B=2 uneven streaming parity (strict_cdf=True, 0.0 ULP!)
        eq_res = verify_batch_stream_equiv(v_rel, sample_docs[0], strict_cdf=True)
        assert eq_res["passed"] and float(eq_res["max_abs_diff"]) == 0.0

        # Explicit 4-doc uneven & permuted multi-doc streaming parity (0.0 ULP!)
        uneven = [sample_docs[0][:19], sample_docs[1][:55], sample_docs[2][:7], sample_docs[3][:64]]
        batch_ref = [v_rel.predict_doc_probs(u) for u in uneven]
        v_rel.reset_batch(4)
        max_len = max(len(u) for u in uneven)
        stream_got = [np.empty_like(r) for r in batch_ref]
        for t in range(max_len):
            act = np.asarray([i for i, u in enumerate(uneven) if t < len(u)], dtype=np.int32)
            # Reverse order of active slots on odd steps to stress slot-order permutation invariance!
            if t % 2 == 1:
                act = act[::-1].copy()
            p_t = v_rel.step_predict_batch(act)
            for k_i, slot in enumerate(act.tolist()):
                stream_got[slot][t] = p_t[k_i]
            obs = np.asarray([uneven[slot][t] for slot in act.tolist()], dtype=np.int32)
            v_rel.step_observe_batch(act, obs)
        for r_b, r_s in zip(batch_ref, stream_got):
            assert float(np.max(np.abs(r_b - r_s))) == 0.0

        # Causality check
        caus_res = verify_causality(v_rel, sample_docs[0], n_probes=8)
        assert caus_res["passed"]

        # Full fail-closed arithmetic encode + decode RT=PASS
        res = evaluate_predictor(
            predictor=v_rel,
            docs=sample_docs,
            raw_docs=ctx.enc.gate_raw[:4],
            bpe=ctx.bpe,
            split_name="unit_moce",
            run_causality=True,
            run_stream_equiv=True,
            causality_probes=6,
            verify_probe_docs=2,
            exit_on_cert_fail=True,
        )
        assert res.passed_round_trip
        assert res.probe_max_abs_diff == 0.0

    # KB1 benchmark runs cleanly on CPU smoke
    h_f16, y_fit = extract_frozen_h_cache_f16(acbl, fit_docs[:3])
    kb1 = benchmark_kb1_speed(acbl, reloaded, h_f16, y_fit, max_tokens=512, n_warmup=1, n_repeats=2)
    assert kb1["n_tokens"] > 0 and kb1["speedup"] > 0.0


def test_track7b_ast_audit_zero_forbidden_ops_and_strings() -> None:
    """R5 + eval-split isolation: ZERO autograd/backward/optim/nn.Module/index_add/scatter_add/torch.topk or val/test strings."""
    files = [
        Path(__file__).resolve().parents[1] / "moce_tree.py",
        Path(__file__).resolve().parents[1] / "run_step7b_moce.py",
    ]
    forbidden_attrs = {
        "backward",
        "autograd",
        "optim",
        "Module",
        "Linear",
        "index_add_",
        "scatter_add_",
        "index_put_",
        "topk",
    }
    forbidden_text_re = re.compile(
        r"wiki\.valid\.tokens|wiki\.test\.tokens|wt103\.trainvalid|wt103\.traintest|enwik8|shakespeare",
        re.IGNORECASE,
    )

    for fp in files:
        src = fp.read_text(encoding="utf-8")
        assert not forbidden_text_re.search(src), f"Forbidden eval-split isolation corpus string in {fp}"
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"Forbidden attribute .{node.attr} in {fp}:{node.lineno}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in ("torch.autograd", "torch.optim", "torch.nn.modules"):
                    assert not node.module.startswith(bad), f"Forbidden import {node.module} in {fp}:{node.lineno}"


def test_run_step7b_moce_smoke_and_resume_bit_exact(tmp_path: Path) -> None:
    """End-to-end smoke `--no-resume` + `--resume` proves RT=PASS, 0.0 ULP, KB1-KB4 schema, and bit-exact resume."""
    out_dir = tmp_path / "step7b_smoke"
    res1 = run_step7b_moce(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        resume=False,
    )
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "summary.md").is_file()

    expected_arms = {"acbl_v2", "s7b_moce_k1", "s7b_moce_kstar", "s7b_base3_mix", "s7b_base3_plus_moce"}
    for rung in ("16m", "64m"):
        arms = res1["rungs"][rung]["arms"]
        assert expected_arms.issubset(set(arms.keys()))
        for arm_name, rec in arms.items():
            assert rec["passed_round_trip"] is True, f"{rung}/{arm_name} failed RT"
            assert float(rec["probe_max_abs_diff"]) == 0.0, f"{rung}/{arm_name} non-zero probe diff"
        assert res1["rungs"][rung]["kb1_speed_benchmark"]["speedup"] > 0.0
        assert (out_dir / "artifacts" / f"moce_tree_{rung}.npz").is_file()
        assert set(res1["rungs"][rung]["mv_matched_variants"].keys()) == {"gated_two_stage", "binned_linear"}

    kb = res1["kill_bars"]
    for key in ("kb1_speed", "kb2_factorization_cost", "kb3_capacity_and_mv", "kb4_slope", "all_passed"):
        assert key in kb

    # Bit-exact resume preserves archive_sha256 for every certified arm (incl. alternate MV variants!)
    res2 = run_step7b_moce(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        resume=True,
    )
    for rung in ("16m", "64m"):
        assert set(res2["rungs"][rung]["arms"].keys()) == set(res1["rungs"][rung]["arms"].keys())
        for arm_name in res1["rungs"][rung]["arms"]:
            assert (
                res2["rungs"][rung]["arms"][arm_name]["archive_sha256"]
                == res1["rungs"][rung]["arms"][arm_name]["archive_sha256"]
            )

    # Split single-rung runs (`16m` + `64m`) -> offline merge produces exact bit-identical alpha_D & kill_bars!
    out_16 = tmp_path / "split_16m"
    out_64 = tmp_path / "split_64m"
    out_m = tmp_path / "split_merged"
    run_step7b_moce(
        mode="smoke", data_dir="data/no_external", out_dir=out_16, device="cpu", rungs=("16m",), resume=False
    )
    run_step7b_moce(
        mode="smoke", data_dir="data/no_external", out_dir=out_64, device="cpu", rungs=("64m",), resume=False
    )
    merged = merge_step7b_runs([out_16, out_64], out_m)
    a1 = float(res1["slope_report"]["arms"]["s7b_moce_kstar"]["strict331"]["pairs"]["16m->64m"]["alpha_D"])
    am = float(merged["slope_report"]["arms"]["s7b_moce_kstar"]["strict331"]["pairs"]["16m->64m"]["alpha_D"])
    assert abs(a1 - am) <= 1e-12
    assert merged["kill_bars"]["kb2_factorization_cost"]["overhead_npb"] == res1["kill_bars"]["kb2_factorization_cost"]["overhead_npb"]


def test_kb3_matched_variant_mv_when_base_and_candidate_differ(tmp_path: Path) -> None:
    """/ Cross-Track Rule: MV MUST compare v* = selected_variant(base+X) against SAME v* of base!"""
    doc_b = np.array([100, 100, 100, 100], dtype=np.int64)
    doc_w = np.array([20, 20, 20, 20], dtype=np.int64)
    s_mask = np.array([True, True, True, True], dtype=np.bool_)

    # Construct synthetic .f32 per-byte losses:
    # - base3 selects gated_two_stage (loss=1.00) while its binned_linear alt has loss=1.10
    # - base3+moce selects binned_linear (loss=1.05) while its gated alt has loss=0.99
    # Unmatched (WRONG) MV = 1.00 - 1.05 = -0.05 (false FAIL!).
    # Matched (RIGHT, v*=binned_linear) MV = 1.10 - 1.05 = +0.05!
    p_b3_gated = tmp_path / "64m__s7b_base3_mix.f32"
    p_b3_lin = tmp_path / "64m__s7b_base3_mix_binned_linear.f32"
    p_pm_lin = tmp_path / "64m__s7b_base3_plus_moce.f32"
    p_pm_gated = tmp_path / "64m__s7b_base3_plus_moce_gated_two_stage.f32"

    np.full(400, 1.00, dtype="<f4").tofile(p_b3_gated)
    np.full(400, 1.10, dtype="<f4").tofile(p_b3_lin)
    np.full(400, 1.05, dtype="<f4").tofile(p_pm_lin)
    np.full(400, 0.99, dtype="<f4").tofile(p_pm_gated)

    def _rec(sel_v: str, npb: float) -> dict:
        return {
            "arm_meta": {"selected_variant": sel_v},
            "clean_gate_metrics": {"strict_fit_dedup": {"cdf_nats_per_byte": npb, "ws_ppl": float(np.exp(npb * 5.0))}},
        }

    results = {
        "rung_order": ["64m"],
        "rungs": {
            "64m": {
                "kb1_speed_benchmark": {"speedup": 6.5, "full_softmax_s_per_mtok": 1.3, "factored_s_per_mtok": 0.2},
                "arms": {
                    "s7b_base3_mix": _rec("gated_two_stage", 1.00),
                    "s7b_base3_mix_binned_linear": _rec("binned_linear", 1.10),
                    "s7b_base3_plus_moce": _rec("binned_linear", 1.05),
                    "s7b_base3_plus_moce_gated_two_stage": _rec("gated_two_stage", 0.99),
                },
            }
        },
        "slope_report": {"arms": {}},
    }
    all_dumps = {
        ("s7b_base3_mix", "64m"): p_b3_gated,
        ("s7b_base3_mix_binned_linear", "64m"): p_b3_lin,
        ("s7b_base3_plus_moce", "64m"): p_pm_lin,
        ("s7b_base3_plus_moce_gated_two_stage", "64m"): p_pm_gated,
    }
    kb = _evaluate_track7b_kill_bars(results, all_dumps, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)
    kb3 = kb["kb3_capacity_and_mv"]
    assert kb3["mv_variant"] == "binned_linear"
    assert kb3["base3_selected_variant"] == "gated_two_stage"
    assert abs(float(kb3["mv_strict_npb"]) - 0.05) < 1e-6
    assert kb3["mv_status"] == "PASS"
    assert kb3["mv_passed"] is True

    # Minor: missing matched-variant base dump MUST fail closed as INCONCLUSIVE (zero silent fallback!)
    all_dumps_missing = dict(all_dumps)
    del all_dumps_missing[("s7b_base3_mix_binned_linear", "64m")]
    kb_inc = _evaluate_track7b_kill_bars(results, all_dumps_missing, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)
    assert kb_inc["kb3_capacity_and_mv"]["mv_status"] == "INCONCLUSIVE"
    assert kb_inc["kb3_capacity_and_mv"]["mv_passed"] is False


def test_kb3_z_gate_and_kb4_paired_delta_alpha_bootstrap(tmp_path: Path) -> None:
    """ Fixes 1 & 2: KB3 standalone requires paired z >= 3; KB4 bootstraps paired alpha_moce - alpha_acbl (z >= 2)."""
    n_docs = 20
    doc_b = np.full(n_docs, 100, dtype=np.int64)
    doc_w = np.full(n_docs, 20, dtype=np.int64)
    s_mask = np.ones(n_docs, dtype=np.bool_)

    # 1. KB3 standalone: high-variance +0.030 point gain (half docs +0.23, half docs -0.17) -> z < 3 -> FAIL!
    p_k1 = tmp_path / "k1.f32"
    p_ks_noisy = tmp_path / "ks_noisy.f32"
    p_ks_clean = tmp_path / "ks_clean.f32"
    np.full(n_docs * 100, 1.00, dtype="<f4").tofile(p_k1)
    noisy = np.concatenate([np.full(10 * 100, 0.77, dtype="<f4"), np.full(10 * 100, 1.17, dtype="<f4")])
    noisy.tofile(p_ks_noisy)
    # Low-variance +0.030 gain (all docs 0.97 +/- 0.002) -> z >> 3 -> PASS!
    clean = np.concatenate([np.full(100, 0.97 + 0.001 * ((i % 3) - 1), dtype="<f4") for i in range(n_docs)])
    clean.tofile(p_ks_clean)

    # 2. KB4 paired delta_alpha: 16m -> 64m (D2/D1 = 4 -> ln(4) = 1.38629)
    # ACBL: 1.10 -> 1.05 (alpha ~ 0.0336); MoCE: 1.10 -> 0.98 (alpha ~ 0.0834, delta_alpha ~ +0.0498, z >> 2!)
    p_a16 = tmp_path / "a16.f32"
    p_a64 = tmp_path / "a64.f32"
    p_m16 = tmp_path / "m16.f32"
    p_m64 = tmp_path / "m64.f32"
    np.concatenate([np.full(100, 1.10 + 0.005 * (i % 4), dtype="<f4") for i in range(n_docs)]).tofile(p_a16)
    np.concatenate([np.full(100, 1.05 + 0.005 * (i % 4), dtype="<f4") for i in range(n_docs)]).tofile(p_a64)
    np.concatenate([np.full(100, 1.10 + 0.005 * (i % 4), dtype="<f4") for i in range(n_docs)]).tofile(p_m16)
    np.concatenate([np.full(100, 0.98 + 0.005 * (i % 4), dtype="<f4") for i in range(n_docs)]).tofile(p_m64)

    def _rec(npb: float, sel_k: int = 0) -> dict:
        return {
            "arm_meta": {"selected_K": sel_k},
            "clean_gate_metrics": {"strict_fit_dedup": {"cdf_nats_per_byte": npb, "ws_ppl": float(np.exp(npb * 5.0))}},
        }

    # Exact point alphas from the dumps
    log4 = float(np.log(4.0))
    l_a16, l_a64 = float(np.fromfile(p_a16, dtype="<f4").mean()), float(np.fromfile(p_a64, dtype="<f4").mean())
    l_m16, l_m64 = float(np.fromfile(p_m16, dtype="<f4").mean()), float(np.fromfile(p_m64, dtype="<f4").mean())
    a_acbl = float(np.log(l_a16 / l_a64) / log4)
    a_moce = float(np.log(l_m16 / l_m64) / log4)

    res_base = {
        "rung_order": ["16m", "64m"],
        "rungs": {
            "16m": {"arms": {"acbl_v2": _rec(l_a16), "s7b_moce_kstar": _rec(l_m16, sel_k=8)}},
            "64m": {
                "kb1_speed_benchmark": {"speedup": 8.0},
                "arms": {
                    "acbl_v2": _rec(l_a64),
                    "s7b_moce_k1": _rec(1.00),
                    "s7b_moce_kstar": _rec(0.97, sel_k=32),
                },
            },
        },
        "slope_report": {
            "arms": {
                "acbl_v2": {"strict331": {"pairs": {"16m->64m": {"D1_tokens": 1000, "D2_tokens": 4000, "alpha_D": a_acbl, "alpha_D_se": 0.002}}}},
                "s7b_moce_kstar": {"strict331": {"pairs": {"16m->64m": {"D1_tokens": 1000, "D2_tokens": 4000, "alpha_D": a_moce, "alpha_D_se": 0.002}}}},
            }
        },
    }

    # Noisy KB3 -> point gain == +0.030 >= 0.025, but z < 3 -> FAIL!
    dumps_noisy = {
        ("s7b_moce_k1", "64m"): p_k1,
        ("s7b_moce_kstar", "64m"): p_ks_noisy,
        ("acbl_v2", "16m"): p_a16,
        ("acbl_v2", "64m"): p_a64,
        ("s7b_moce_kstar", "16m"): p_m16,
    }
    # Use clean m64 for KB4 test separately while testing noisy KB3
    kb_n = _evaluate_track7b_kill_bars(res_base, dumps_noisy, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)
    assert kb_n["kb3_capacity_and_mv"]["kstar_gain_over_k1_npb"] >= 0.025
    assert kb_n["kb3_capacity_and_mv"]["kstar_vs_k1_z"] < 3.0
    assert kb_n["kb3_capacity_and_mv"]["kstar_standalone_passed"] is False
    assert kb_n["kb3_capacity_and_mv"]["kstar_status"] == "FAIL"

    # Clean KB3 + Clean KB4 -> BOTH PASS with paired z & recorded K*_16m=8, K*_64m=32!
    dumps_clean = {
        ("s7b_moce_k1", "64m"): p_k1,
        ("s7b_moce_kstar", "64m"): p_ks_clean,
        ("acbl_v2", "16m"): p_a16,
        ("acbl_v2", "64m"): p_a64,
        ("s7b_moce_kstar", "16m"): p_m16,
    }
    kb_c = _evaluate_track7b_kill_bars(res_base, dumps_clean, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)
    assert kb_c["kb3_capacity_and_mv"]["kstar_vs_k1_z"] >= 3.0
    assert kb_c["kb3_capacity_and_mv"]["kstar_standalone_passed"] is True
    assert kb_c["kb3_capacity_and_mv"]["kstar_status"] == "PASS"

    # Now test KB4 directly with p_m64
    dumps_kb4 = {
        ("acbl_v2", "16m"): p_a16,
        ("acbl_v2", "64m"): p_a64,
        ("s7b_moce_kstar", "16m"): p_m16,
        ("s7b_moce_kstar", "64m"): p_m64,
    }
    kb_4 = _evaluate_track7b_kill_bars(res_base, dumps_kb4, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)["kb4_slope"]
    assert kb_4["selected_K_16m"] == 8 and kb_4["selected_K_64m"] == 32
    assert kb_4["delta_alpha"] > 0.04 and kb_4["delta_alpha_z"] >= 2.0
    assert kb_4["status"] == "PASS" and kb_4["passed"] is True

    # Identical alpha dumps -> delta_alpha == 0 -> KB4 FAIL!
    dumps_kb4_tie = {
        ("acbl_v2", "16m"): p_a16,
        ("acbl_v2", "64m"): p_a64,
        ("s7b_moce_kstar", "16m"): p_a16,
        ("s7b_moce_kstar", "64m"): p_a64,
    }
    res_tie = dict(res_base)
    res_tie["slope_report"] = {
        "arms": {
            "acbl_v2": {"strict331": {"pairs": {"16m->64m": {"D1_tokens": 1000, "D2_tokens": 4000, "alpha_D": a_acbl, "alpha_D_se": 0.002}}}},
            "s7b_moce_kstar": {"strict331": {"pairs": {"16m->64m": {"D1_tokens": 1000, "D2_tokens": 4000, "alpha_D": a_acbl, "alpha_D_se": 0.002}}}},
        }
    }
    kb_4_tie = _evaluate_track7b_kill_bars(res_tie, dumps_kb4_tie, doc_bytes=doc_b, doc_ws=doc_w, strict_mask=s_mask)["kb4_slope"]
    assert kb_4_tie["passed"] is False and kb_4_tie["status"] == "FAIL"
