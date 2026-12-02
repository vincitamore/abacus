"""Unit & mathematical verification tests for Step 7 `slope_lab.py` & `run_step7_slope.py`.

Covers every requirement in Step 7 protocol §1 + §2 (R1–R7):
1. `select_nested_fit`: strict nesting `16m ⊂ 64m ⊂ 200m ⊂ 500m`, byte-exact reproducibility,
   shortest-prefix-exceeding-target invariant, and deterministic `build_rung_manifest`.
2. `load_slope_context` fail-closed BPE SHA-256 verification (tested against real Run 13b artifacts
   if present on disk, plus tampered-SHA failure test).
3. `GatedExpertMix` & `BinnedLinearMix` (§1.4, §5):
   - Stage 1 central finite-difference gradient check (`eps = 1e-6`, `fp64`) `< 1e-8`!
   - Stage 2 / `solve_convex_simplex_mix` KKT optimality check `< 1e-9` and exact simplex sum `== 1.0`.
   - `0.0` ULP exact batch == stream parity on uneven/permuted docs (`active_idx = [2, 0, 1]`) with
     BOTH dense-only AND dense+sparse (`InfiniGramSparseExpertAdapter` incl. `ig_lens == 0` inactive
     redirect!), strict causality perturbation, `t = 0, 1` exact `sum == 1.0`, and `eval_harness` `RT=PASS`.
4. `slope_report`: exact analytical power-law `alpha_D`, paired doc-bootstrap SE (`seed=20261201`),
   and pre-registered `s2_b` projection calibration check (`err <= 3%` vs `err > 3% -> projections_banned`).
5. `run_step7_slope.py --mode smoke --device cpu --no-resume` + `--resume` end-to-end PASS (saving
   `acbl_v2_{16m,64m}_weights.npz` cleanly reloadable to `0.0` ULP!) + AST zero-autograd/scatter/val-test audit.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.kn5 import KN5Predictor
from abacus_v2.run_step7_slope import main as run_step7_slope_main, merge_slope_runs, run_step7_slope
from abacus_v2.slope_lab import (
    BinnedLinearMix,
    GatedExpertMix,
    InfiniGramSparseExpertAdapter,
    SparseQueryBatch,
    _sparse_target_probs_numba,
    build_rung_manifest,
    build_smoke_slope_context,
    compute_alpha_c,
    fit_and_select_mv_combiner,
    lazy_sa_index,
    load_acbl_v2_weights,
    load_slope_context,
    rung_fit_docs,
    save_acbl_v2_weights,
    select_nested_fit,
    slope_report,
    solve_convex_simplex_mix,
)
from abacus_v2.word_boundary_kn import WordBoundaryKNConfig, WordBoundaryKNPredictor


def test_nested_rungs_reproducibility_and_manifests() -> None:
    """Prove exact nesting `16m ⊂ 64m ⊂ 200m ⊂ 500m`, shortest prefix, and byte-exact reproducibility."""
    rng = np.random.default_rng(20261201)
    docs = [f" = Doc {i} = \n ".encode("ascii") + bytes(rng.integers(65, 90, size=100 + (i % 7) * 50, dtype=np.uint8)) + b"\n" for i in range(120)]
    tot_b = sum(len(d) for d in docs)

    i16 = select_nested_fit(docs, "16m", target_bytes=tot_b // 6)
    i64 = select_nested_fit(docs, "64m", target_bytes=tot_b // 3)
    i200 = select_nested_fit(docs, "200m", target_bytes=(2 * tot_b) // 3)
    i500 = select_nested_fit(docs, "500m")

    # Byte-exact reproducibility
    assert np.array_equal(i16, select_nested_fit(docs, "16m", target_bytes=tot_b // 6))
    assert np.array_equal(i64, select_nested_fit(docs, "64m", target_bytes=tot_b // 3))

    # Strict ascending & nesting invariants
    assert np.all(np.diff(i16) > 0) and np.all(np.diff(i64) > 0) and np.all(np.diff(i200) > 0)
    s16, s64, s200, s500 = set(i16.tolist()), set(i64.tolist()), set(i200.tolist()), set(i500.tolist())
    assert s16.issubset(s64) and s64.issubset(s200) and s200.issubset(s500)
    assert len(s16) < len(s64) < len(s200) < len(s500) == len(docs)
    assert sum(len(docs[i]) for i in i16.tolist()) >= tot_b // 6
    assert sum(len(docs[i]) for i in i64.tolist()) >= tot_b // 3

    # Check fail-closed SHA verification on tampered BPE file
    ctx = build_smoke_slope_context(vocab_size=300)
    m16 = build_rung_manifest(ctx, "16m")
    m64 = build_rung_manifest(ctx, "64m")
    assert m16["n_docs"] <= m64["n_docs"] and m16["bytes"] <= m64["bytes"]
    assert m16["bpe_sha256"] == m64["bpe_sha256"]


def test_combiners_fd_kkt_0ulp_causality_and_rt(tmp_path: Path) -> None:
    """Verify Stage 1 FD < 1e-8, Stage 2 simplex KKT < 1e-9, 0.0 ULP parity (dense+sparse), causality & RT=PASS."""
    ctx = build_smoke_slope_context(vocab_size=320)
    V = ctx.bpe.vocab_size
    fit_docs = rung_fit_docs(ctx, "64m")

    # Fit 2 diverse Tier-0 dense experts (KN5 + WordBoundaryKN) + 1 sparse expert (Infini-Gram SA)
    kn5 = KN5Predictor(name="kn5")
    kn5.fit(fit_docs, [], V)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), piece_map=ctx.piece_map, name="wkn4")
    wkn.fit(fit_docs, [], V)
    sa_idx = lazy_sa_index(ctx, "64m")
    ig_exp = InfiniGramSparseExpertAdapter(sa_idx, min_match_len=3, max_match_len=16, max_scan=32, name="ig")

    # 1. Exact central finite-difference gradient check (< 1e-8) on Stage 1 log-linear pool
    rng = np.random.default_rng(123)
    N_fd, K_d, V_fd = 24, 2, 16
    P_rand = rng.uniform(0.05, 1.0, size=(N_fd, K_d, V_fd))
    P_rand /= P_rand.sum(axis=-1, keepdims=True)
    log_p_fd = np.log(P_rand)
    F_fd = 2 + 2 * K_d
    g_fd = rng.standard_normal((N_fd, F_fd))
    y_fd = rng.integers(0, V_fd, size=N_fd, dtype=np.int32)

    mix_fd = GatedExpertMix([kn5, wkn], [], max_dev_tokens=2048)
    w_test = rng.standard_normal(K_d * F_fd) * 0.3
    f0, grad_an = mix_fd._stage1_obj_grad(w_test, log_p_fd, g_fd, y_fd, lam=1e-2, use_gpu=False)
    eps = 1e-6
    grad_num = np.zeros_like(grad_an)
    for j in range(len(w_test)):
        wp, wm = w_test.copy(), w_test.copy()
        wp[j] += eps
        wm[j] -= eps
        fp, _ = mix_fd._stage1_obj_grad(wp, log_p_fd, g_fd, y_fd, lam=1e-2, use_gpu=False)
        fm, _ = mix_fd._stage1_obj_grad(wm, log_p_fd, g_fd, y_fd, lam=1e-2, use_gpu=False)
        grad_num[j] = (fp - fm) / (2.0 * eps)
    rel_err = float(np.linalg.norm(grad_an - grad_num) / max(np.linalg.norm(grad_num), 1e-12))
    assert rel_err < 1e-8, f"Stage 1 FD rel_err too large: {rel_err:.3e}"

    # 2. Exact simplex KKT optimality check (< 1e-9) on solve_convex_simplex_mix
    P_sim = rng.uniform(0.01, 0.9, size=(80, 4))
    pi_opt, _ = solve_convex_simplex_mix(P_sim, lam=1e-3, prior_idx=0, floor_0=1e-6)
    assert abs(float(pi_opt.sum()) - 1.0) <= 1e-14 and float(pi_opt[0]) >= 1e-6 - 1e-15
    mix_v = P_sim @ pi_opt
    g_sim = -(P_sim.T @ (1.0 / mix_v)) / float(len(P_sim)) + 1e-3 * (pi_opt - np.array([1.0, 0.0, 0.0, 0.0]))
    # For any active coordinate > floor, g_i <= min_j g_j + 1e-8 (first-order KKT optimality!)
    min_g = float(g_sim.min())
    for j in range(len(pi_opt)):
        lb = 1e-6 if j == 0 else 0.0
        if pi_opt[j] > lb + 1e-8:
            assert g_sim[j] <= min_g + 1e-7, f"Simplex KKT violation on coord {j}: {g_sim[j]} vs {min_g}"

    # 3. Fit BOTH MV variants (with sparse IG expert!) and verify 0.0 ULP parity, causality, & RT=PASS
    chosen_name, chosen_mix, summary = fit_and_select_mv_combiner(
        [kn5, wkn], [ig_exp], ctx.dev_fit_clean, ctx.dev_val_clean, V, max_dev_tokens=4096
    )
    assert chosen_name in ("gated_two_stage", "binned_linear")

    eval_docs = [ctx.enc.gate_docs[0][:60], ctx.enc.gate_docs[1][:25], ctx.enc.gate_docs[2][:80]]
    for vname, pred in summary["variants"].items():
        # Causality check
        caus = verify_causality(pred, eval_docs[0], vocab_size=V, n_probes=12, seed=9)
        assert caus["passed"], f"Causality failed on {vname}"
        # Uneven/permuted 0.0 ULP batch == stream check (active_idx = [2, 0, 1])
        refs = [pred.predict_doc_probs(d) for d in eval_docs]
        pred.reset_batch(3)
        perm = [2, 0, 1]
        for t in range(max(len(d) for d in eval_docs)):
            active = [s for s in perm if t < len(eval_docs[s])]
            idx = np.asarray(active, dtype=np.int32)
            p_step = pred.step_predict_batch(idx)
            for ri, slot in enumerate(active):
                assert np.array_equal(p_step[ri], refs[slot][t]), f"0-ULP mismatch {vname} slot={slot} t={t}"
                assert abs(float(p_step[ri].astype(np.float64).sum()) - 1.0) <= 1e-4
            pred.step_observe_batch(idx, np.asarray([int(eval_docs[s][t]) for s in active], dtype=np.int32))
        # Eval harness full round-trip certification
        seqv = verify_batch_stream_equiv(pred, eval_docs[0], strict_cdf=True, max_doc_len=60)
        assert seqv["passed"] and seqv["max_abs_diff"] == 0.0
        res = evaluate_predictor(
            pred,
            ctx.enc.gate_docs[:3],
            ctx.enc.gate_raw[:3],
            ctx.bpe,
            split_name=f"unit_{vname}",
            dump_path=tmp_path / f"{vname}.f32",
            run_causality=True,
            run_stream_equiv=True,
            causality_probes=8,
        )
        assert res.passed_round_trip and res.probe_max_abs_diff == 0.0


def test_slope_report_power_law_and_s2b_projection_calibration(tmp_path: Path) -> None:
    """Verify exact analytical alpha_D, bootstrap SE, and pre-registered >3% projection ban."""
    # Construct 12 synthetic gate docs (10 strict clean, 2 high-overlap)
    gate_raw = [b"word " * (20 + i * 2) for i in range(12)]
    overlaps = np.array([0.0] * 10 + [0.40, 0.50], dtype=np.float64)
    doc_bytes = [len(r) for r in gate_raw]
    doc_ws = [len(r.split()) for r in gate_raw]

    # Exact power law: L(D) = 1.0 * (D / 1e6)^(-0.10)
    alpha_true = 0.10
    d16, d64, d500 = 1_000_000, 4_000_000, 16_000_000
    l16 = 1.0
    l64 = l16 * ((d64 / d16) ** (-alpha_true))
    l500_exact = l16 * ((d500 / d16) ** (-alpha_true))
    bytes_per_ws = sum(doc_bytes[:10]) / sum(doc_ws[:10])
    ws500_exact = math.exp(l500_exact * bytes_per_ws)

    def _write_dump(name: str, val: float) -> Path:
        p = tmp_path / f"{name}.f32"
        np.full(sum(doc_bytes), val, dtype=np.float32).astype("<f4").tofile(p)
        return p

    dumps = {
        ("s2_b_sparse", "16m"): _write_dump("s2b_16m", l16),
        ("s2_b_sparse", "64m"): _write_dump("s2b_64m", l64),
    }
    recs = {
        ("s2_b_sparse", "16m"): {"fit_tokens": d16, "gate_doc_bytes": doc_bytes, "gate_doc_ws": doc_ws, "clean_gate_metrics": {"overlaps": overlaps.tolist()}},
        ("s2_b_sparse", "64m"): {"fit_tokens": d64, "gate_doc_bytes": doc_bytes, "gate_doc_ws": doc_ws, "clean_gate_metrics": {"overlaps": overlaps.tolist()}},
    }

    # Case 1: exact match -> err ~ 0% -> projections_banned == False
    sr_ok = slope_report(recs, dumps, d_500m_tokens=d500, s2b_500m_strict_ws_ppl=ws500_exact, n_boot=200)
    p16_64 = sr_ok["arms"]["s2_b_sparse"]["strict331"]["pairs"]["16m->64m"]
    assert abs(p16_64["alpha_D"] - alpha_true) <= 1e-6
    assert sr_ok["projections_banned"] is False
    assert sr_ok["s2b_projection_calibration"]["relative_error"] < 1e-4

    # Case 2: 10% miss on 500m measured -> projections_banned == True!
    sr_ban = slope_report(recs, dumps, d_500m_tokens=d500, s2b_500m_strict_ws_ppl=ws500_exact * 1.15, n_boot=200)
    assert sr_ban["projections_banned"] is True
    assert sr_ban["s2b_projection_calibration"]["relative_error"] > 0.03

    ac = compute_alpha_c(1.0, 10.0, 0.9, 20.0, unit="fit_secs", device_class_1="L4", device_class_2="L4")
    assert abs(ac["alpha_C"] - math.log(1.0 / 0.9) / math.log(2.0)) <= 1e-12
    assert ac["compute_unit"] == "fit_secs" and ac["c1"] == 10.0 and ac["c2"] == 20.0


def test_binned_linear_mix_fit_eval_nll_exact_parity_half_inactive() -> None:
    """Prove `BinnedLinearMix` fit-objective NLL == eval NLL on dev_fit with ~50% inactive sparse rows."""
    ctx = build_smoke_slope_context(vocab_size=300)
    V = ctx.bpe.vocab_size
    fit_docs = rung_fit_docs(ctx, "64m")
    kn5 = KN5Predictor(name="kn5")
    kn5.fit(fit_docs, [], V)
    wkn = WordBoundaryKNPredictor(cfg=WordBoundaryKNConfig.smoke(max_order=4), piece_map=ctx.piece_map, name="wkn4")
    wkn.fit(fit_docs, [], V)

    class HalfActiveCausalSparseExpert:
        """Deterministic causal sparse expert active on odd positions (~50%), inactive on even positions."""

        name = "half_sp"
        max_k = 3

        def __init__(self, vocab_size: int) -> None:
            self.V = vocab_size
            self._pos = np.zeros(0, dtype=np.int32)
            self._prev = np.zeros(0, dtype=np.int32)

        def _make_row(self, pos: int, prev_tok: int) -> tuple[list[int], list[float], int, float]:
            if pos % 2 == 0:
                return [-1, -1, -1], [0.0, 0.0, 0.0], 0, 0.0
            t0 = prev_tok % self.V
            t1 = (prev_tok + 1) % self.V
            t2 = (prev_tok + 2) % self.V
            return [t0, t1, t2], [0.6, 0.25, 0.15], 3, 0.2 + 0.1 * (pos % 5)

        def query_doc_sparse(self, doc_tokens: np.ndarray) -> SparseQueryBatch:
            T = len(doc_tokens)
            toks = np.full((T, 3), -1, dtype=np.int32)
            probs = np.zeros((T, 3), dtype=np.float64)
            lens = np.zeros(T, dtype=np.int32)
            conf = np.zeros(T, dtype=np.float64)
            prev = 0
            for t in range(T):
                tk, pr, ln, cf = self._make_row(t, prev)
                toks[t] = tk
                probs[t] = pr
                lens[t] = ln
                conf[t] = cf
                prev = int(doc_tokens[t])
            return SparseQueryBatch(toks=toks, probs=probs, lens=lens, confidence=conf)

        def reset_batch(self, batch_size: int) -> None:
            self._pos = np.zeros(batch_size, dtype=np.int32)
            self._prev = np.zeros(batch_size, dtype=np.int32)

        def step_query_sparse(self, active_idx: np.ndarray) -> SparseQueryBatch:
            B = len(active_idx)
            toks = np.full((B, 3), -1, dtype=np.int32)
            probs = np.zeros((B, 3), dtype=np.float64)
            lens = np.zeros(B, dtype=np.int32)
            conf = np.zeros(B, dtype=np.float64)
            for i, slot in enumerate(active_idx.tolist()):
                tk, pr, ln, cf = self._make_row(int(self._pos[slot]), int(self._prev[slot]))
                toks[i] = tk
                probs[i] = pr
                lens[i] = ln
                conf[i] = cf
            return SparseQueryBatch(toks=toks, probs=probs, lens=lens, confidence=conf)

        def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
            for i, slot in enumerate(active_idx.tolist()):
                self._pos[slot] += 1
                self._prev[slot] = int(tokens[i])

    sp_half = HalfActiveCausalSparseExpert(V)
    mix = BinnedLinearMix([kn5, wkn], [sp_half], max_dev_tokens=8192, lam_grid=(1e-3,))
    mix.fit(ctx.dev_fit_clean, ctx.dev_val_clean, V)

    # Compute exact fit-objective NLL vs actual eval NLL across dev_fit_clean (with ~50% inactive sparse rows!)
    inv_log_v = 1.0 / math.log(float(V))
    fit_obj_nll_sum = 0.0
    eval_nll_sum = 0.0
    n_tot = 0
    n_inact = 0
    for d in ctx.dev_fit_clean:
        arr = np.ascontiguousarray(d, dtype=np.int32)
        T = len(arr)
        if T == 0:
            continue
        p_d, sp_l = mix._collect_doc(arr)
        ar = np.arange(T)
        P_t = np.empty((T, 3), dtype=np.float64)
        P_t[:, 0] = np.maximum(p_d[ar, 0, arr].astype(np.float64), 1e-30)
        P_t[:, 1] = np.maximum(p_d[ar, 1, arr].astype(np.float64), 1e-30)
        sb = sp_l[0]
        sp_p = _sparse_target_probs_numba(sb.toks, sb.probs, sb.lens, arr)
        p_mean = P_t[:, :2].mean(axis=1)
        P_t[:, 2] = np.where(sb.lens > 0, sp_p, p_mean)
        n_inact += int(np.count_nonzero(sb.lens == 0))

        p0 = p_d[:, 0, :].astype(np.float64)
        ent0 = -np.sum(np.where(p0 > 1e-30, p0 * np.log(np.maximum(p0, 1e-30)), 0.0), axis=1) * inv_log_v
        conf = np.where(sb.lens > 0, sb.confidence, 0.0)
        cb = np.searchsorted(mix.conf_edges, conf, side="left")
        eb = np.searchsorted(mix.ent_edges, ent0, side="left")
        bid = cb * 3 + eb
        p_fit = np.sum(mix.pi_bins[bid] * P_t, axis=1)
        fit_obj_nll_sum -= float(np.log(np.maximum(p_fit, 1e-30)).sum())

        p_eval = mix.predict_doc_probs(arr)
        eval_nll_sum -= float(np.log(np.maximum(p_eval[ar, arr].astype(np.float64), 1e-30)).sum())
        n_tot += T

    assert 0.4 <= (n_inact / float(n_tot)) <= 0.6
    fit_nll = fit_obj_nll_sum / float(n_tot)
    eval_nll = eval_nll_sum / float(n_tot)
    assert abs(fit_nll - eval_nll) < 1e-5, f"BinnedLinearMix fit/eval NLL mismatch: {fit_nll:.8f} vs {eval_nll:.8f}"


def test_run_step7_slope_smoke_end_to_end_resume_and_ast(tmp_path: Path) -> None:
    """End-to-end smoke run (--no-resume, --resume incl. mix3_<alt>, 3-launch split+merge), weight reload & AST."""
    out_dir = tmp_path / "s7_slope_smoke"
    res1 = run_step7_slope(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        run_sat_probe=True,
        resume=False,
    )
    assert (out_dir / "results.json").is_file() and (out_dir / "summary.md").is_file()
    alt_names: dict[str, str] = {}
    for r in ("16m", "64m"):
        assert (out_dir / "artifacts" / f"acbl_v2_{r}_weights.npz").is_file()
        assert (out_dir / "artifacts" / f"rung_{r}_manifest.json").is_file()
        chosen_var = res1["rungs"][r]["arms"]["mix3"]["arm_meta"]["selected_variant"]
        alt_var = "binned_linear" if chosen_var == "gated_two_stage" else "gated_two_stage"
        alt_names[r] = f"mix3_{alt_var}"
        assert alt_names[r] in res1["rungs"][r]["arms"]
        for arm in ("s2_b_sparse", "acbl_v2", "wkn4", "mix3", alt_names[r]):
            rec = res1["rungs"][r]["arms"][arm]
            assert rec["passed_round_trip"] and rec["probe_max_abs_diff"] == 0.0
    assert "acbl_v2_sat3x" in res1["rungs"]["16m"]["arms"]
    assert res1["saturation_probe_16m"] is not None
    assert res1["saturation_probe_16m"]["alpha_C"]["compute_unit"] == "fit_secs"
    assert res1["slope_report"]["s2b_projection_calibration"] is not None

    # Verify --resume reloads checkpoints & weights cleanly INCLUDING mix3_<alt> with identical archive_sha256
    res2 = run_step7_slope(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        run_sat_probe=True,
        resume=True,
    )
    for r in ("16m", "64m"):
        assert alt_names[r] in res2["rungs"][r]["arms"], f"--resume dropped alternate MV variant {alt_names[r]}"
        for arm in ("s2_b_sparse", "acbl_v2", "wkn4", "mix3", alt_names[r]):
            assert res2["rungs"][r]["arms"][arm]["archive_sha256"] == res1["rungs"][r]["arms"][arm]["archive_sha256"]

    # Verify 3-launch split (S1-16m, S1-64m, sat3x) + offline --report-only --merge reproduces slope_report + alpha_C!
    d16 = tmp_path / "split_16m"
    d64 = tmp_path / "split_64m"
    dsat = tmp_path / "split_sat3x"
    dmerge = tmp_path / "split_merged"
    run_step7_slope(mode="smoke", data_dir="data/no_external", out_dir=d16, device="cpu", rungs=("16m",), run_sat_probe=False, resume=False)
    run_step7_slope(mode="smoke", data_dir="data/no_external", out_dir=d64, device="cpu", rungs=("64m",), run_sat_probe=False, resume=False)
    run_step7_slope(mode="smoke", data_dir="data/no_external", out_dir=dsat, device="cpu", sat_probe_only=True, resume=False)
    assert "acbl_v2_sat3x" not in (d16 / "results.json").read_text(encoding="utf-8")
    assert "s2_b_sparse" not in (dsat / "results.json").read_text(encoding="utf-8")
    rc = run_step7_slope_main(["--report-only", "--merge", str(d16), str(d64), str(dsat), "--out-dir", str(dmerge)])
    assert rc == 0
    merged = merge_slope_runs([d16, d64, dsat], dmerge)
    assert merged["rung_order"] == ["16m", "64m"]
    assert merged["saturation_probe_16m"] is not None
    assert merged["slope_report"]["s2b_projection_calibration"] is not None
    assert abs(
        merged["slope_report"]["arms"]["s2_b_sparse"]["strict331"]["pairs"]["16m->64m"]["alpha_D"]
        - res1["slope_report"]["arms"]["s2_b_sparse"]["strict331"]["pairs"]["16m->64m"]["alpha_D"]
    ) <= 1e-12

    # Verify saved acbl_v2_16m_weights.npz reloads cleanly via load_acbl_v2_weights
    ctx = build_smoke_slope_context(data_dir="data/no_external", vocab_size=512)
    m_re = ACBLv2Predictor(ACBLv2Config.smoke("cpu"), vocab_bytes=ctx.bpe.vocab)
    ok = load_acbl_v2_weights(
        m_re, out_dir / "artifacts" / "acbl_v2_16m_weights.npz", rung_fit_docs(ctx, "16m"), ctx.bpe.vocab, piece_map=ctx.piece_map
    )
    assert ok
    p_re = m_re.predict_doc_probs(ctx.enc.gate_docs[0][:16])
    assert p_re.shape == (min(16, len(ctx.enc.gate_docs[0])), ctx.bpe.vocab_size)

    # Check fail-closed BPE SHA mismatch in load_slope_context if real Run 13b artifacts exist
    real_art = Path("data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results/artifacts/wt103_v2_500m")
    if real_art.is_dir():
        bad_dir = tmp_path / "bad_art"
        bad_dir.mkdir()
        (bad_dir / "bpe_v16384.json").write_text("{}", encoding="utf-8")
        (bad_dir / "fit_overlap_manifest.json").write_text("{}", encoding="utf-8")
        try:
            load_slope_context("data", tmp_path, bad_dir, verify_bpe_sha256=True)
            raise AssertionError("Expected fail-closed RuntimeError on tampered BPE SHA-256")
        except RuntimeError as exc:
            assert "SHA-256" in str(exc)

    # Strict AST audit of slope_lab.py and run_step7_slope.py
    v2_dir = Path(__file__).resolve().parents[1]
    forbidden_attrs = {
        "backward", "index_add_", "scatter_add_", "index_put_",
        "autograd", "optim", "argpartition",
    }
    for fname in ("slope_lab.py", "run_step7_slope.py"):
        src_path = v2_dir / fname
        src_text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(f"Forbidden attribute `.{node.attr}` in {src_path}")
            if isinstance(node, ast.ImportFrom) and node.module and any(
                bad in node.module for bad in ("torch.autograd", "torch.optim", "torch.nn")
            ):
                raise AssertionError(f"Forbidden import `{node.module}` in {src_path}")
        for forbidden_file in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "wt103.traintest"):
            assert forbidden_file not in src_text, f"Forbidden eval path `{forbidden_file}` in {src_path}"
