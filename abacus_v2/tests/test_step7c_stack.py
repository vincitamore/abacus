"""Unit & mathematical verification tests for Step 7 Track 7C (`deep_convex_stack.py` & `run_step7c_stack.py`, ` 7C`).

Covers every requirement in Step 7 protocol §2 (R1–R7) & §3 7C:
1. Readout-Gram closed-form projection `K_mat = E Λ^{1/2}`: exact `K_mat @ K_mat.T` top-k spectral match
   + sign-canonical determinism.
2. Exact 4-block `fp64` central finite-difference gradient check (`eps = 1e-6`, rel_err `< 1e-6`) on ALL
   4 convex blocks: `V2` (incl. `V2_tok, V2_first, V2_last, b2` + Jacobi scaling invariance `< 1e-13`),
   `W_a`, `P_q`, and `P_r`!
3. Targeted `j = t` Layer-2 causality test (` 7C`): proves `a_t` ONLY attends to
   `j in [t - w2, t - 1]` (never `j = t`), mutating `x_t` leaves Layer-2 `a_t`, `h2_t`, and row `t`
   predicted probabilities bit-identical (`0.0` diff), AND verifies exact `np.lexsort` brute-force oracle
   (`<= 1e-13`) on `a_t` (including `t = 0` exact zero-lag and tie-breaking)!
4. `0.0` ULP exact batch == stream parity (`predict_doc_probs` vs `step_predict_batch`/`step_observe_batch`)
   on uneven/permuted docs (`active_idx = [2, 0, 1]`), idempotent repeated `step_predict_batch`,
   `len = 0, 1, 2` edge cases, save/load `0.0` ULP parity, and `eval_harness` `RT=PASS`.
5. GPU/Torch vs CPU Numba Layer-2 induction cache parity (`<= 1e-4`), end-to-end `run_step7c_stack.py`
   smoke test (`--no-resume` & `--resume` bit-exact `archive_sha256`, `KC1..KC4` + `mv_growth` populated),
   and strict AST zero-autograd/NN/SGD/scatter/val-test audit.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
from abacus_v2.deep_convex_stack import (
    DeepConvexStackConfig,
    DeepConvexStackPredictor,
    _compute_l2_attn_batch_torch,
    compute_readout_gram_projection,
)
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.run_step7c_stack import (
    evaluate_track7c_kill_bars,
    main as run_step7c_main,
    merge_step7c_runs,
    run_step7c_stack,
)
from abacus_v2.slope_lab import build_smoke_slope_context, rung_fit_docs


def _make_fitted_layer1_smoke(seed: int = 20261201) -> tuple[Any, ACBLv2Predictor, list[np.ndarray]]:
    ctx = build_smoke_slope_context(vocab_size=288, fit_max_docs=10, fit_max_doc_bytes=768)
    fit_docs = rung_fit_docs(ctx, "64m")
    l1_cfg = ACBLv2Config.smoke("cpu")
    l1_cfg.n_sweeps = 1
    l1_cfg.half_corpus_sweeps = 0
    l1_cfg.sweep0_v_maxiter = 4
    l1_cfg.full_maxiters = (3, 3, 3, 4)
    l1_cfg.polish_lam_v_grid = (1e-5,)
    l1_cfg.final_v_polish_maxiter = 3
    l1_cfg.seed = seed
    l1 = ACBLv2Predictor(l1_cfg, vocab_bytes=ctx.bpe.vocab, name="acbl_v2")
    l1.fit(fit_docs, ctx.dev_all_clean[:4], ctx.bpe.vocab_size)
    return ctx, l1, fit_docs


def test_readout_gram_and_four_block_fp64_central_fd() -> None:
    """Verify closed-form readout-Gram K_mat + exact fp64 central FD (< 1e-6) on V2, W_a, P_q, P_r."""
    ctx, l1, fit_docs = _make_fitted_layer1_smoke(71)
    V = ctx.bpe.vocab_size

    # 1. Closed-form readout-Gram K_mat spectral & sign-canonical check
    K1, lam1 = compute_readout_gram_projection(l1.V_eff, 8)
    K2, lam2 = compute_readout_gram_projection(l1.V_eff, 8)
    assert np.array_equal(K1, K2) and np.array_equal(lam1, lam2)
    assert K1.shape == (l1.cfg.d_out, 8)
    # Columns of K_mat are orthogonal with squared norms equal to top eigenvalues
    gram_k = K1.T @ K1
    assert np.allclose(gram_k, np.diag(lam1), atol=1e-10)

    # 2. Exact 4-block fp64 central finite-difference check
    cfg = DeepConvexStackConfig.smoke("cpu")
    s7c = DeepConvexStackPredictor(l1, cfg, piece_map=ctx.piece_map)
    s7c._init_layer2_params()
    s7c._fitted = True
    # Perturb V2_tok/first/last/b2 slightly so all 4 blocks have rich nonzero gradients
    rng = np.random.default_rng(701)
    s7c.V2_tok += rng.standard_normal(s7c.V2_tok.shape) * 0.05
    if s7c.n_sf > 0:
        s7c.V2_first += rng.standard_normal(s7c.V2_first.shape) * 0.04
    if s7c.n_sl > 0:
        s7c.V2_last += rng.standard_normal(s7c.V2_last.shape) * 0.04
    s7c._sync_v2_eff()

    sub_docs = [d[:24] for d in fit_docs[:3] if len(d) >= 8]
    tok_ids, doc_starts, h1_f64 = s7c._extract_layer1_h1_corpus_f16(sub_docs, force_fp64=True)
    a_f64 = s7c._compute_corpus_l2_attn(tok_ids, doc_starts, h1_f64, s7c.tau2, s7c.gamma, force_fp64=True)
    prev_idx, has_prev = s7c._build_prev_h1_indices(doc_starts, len(tok_ids))
    scale_v2 = s7c._compute_jacobi_v2(tok_ids)
    s_vt, s_vf, s_vl, s_b = scale_v2
    eps = 1e-6

    # 2a. Block V2 (unscaled & Jacobi-scaled invariance + sampled central FD across tok, first, last, b2!)
    x_v2_raw = np.concatenate([s7c.V2_tok.ravel(), s7c.V2_first.ravel(), s7c.V2_last.ravel(), s7c.b2.ravel()])
    x_v2_sc = np.concatenate([
        (s7c.V2_tok / s_vt[:, None]).ravel(),
        (s7c.V2_first / s_vf[:, None]).ravel() if s7c.n_sf > 0 else np.empty(0),
        (s7c.V2_last / s_vl[:, None]).ravel() if s7c.n_sl > 0 else np.empty(0),
        (s7c.b2 / s_b).ravel(),
    ])
    f_raw, g_raw = s7c._block_v2_obj_grad(
        x_v2_raw, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, cfg.lam_v, None, force_fp64=True
    )
    f_sc, g_sc = s7c._block_v2_obj_grad(
        x_v2_sc, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, cfg.lam_v, scale_v2, force_fp64=True
    )
    assert abs(f_raw - f_sc) <= 1e-13, f"Jacobi scaling objective mismatch: {abs(f_raw - f_sc):.3e}"

    # Sample coordinates across V2_tok, V2_first, V2_last, and b2
    d2 = s7c.d2
    sz_vt, sz_vf, sz_vl = V * d2, s7c.n_sf * d2, s7c.n_sl * d2
    probe_idx = list(rng.choice(sz_vt, size=8, replace=False))
    if sz_vf > 0:
        probe_idx += [sz_vt + int(i) for i in rng.choice(sz_vf, size=min(6, sz_vf), replace=False)]
    if sz_vl > 0:
        probe_idx += [sz_vt + sz_vf + int(i) for i in rng.choice(sz_vl, size=min(6, sz_vl), replace=False)]
    probe_idx += [sz_vt + sz_vf + sz_vl + int(i) for i in rng.choice(V, size=6, replace=False)]

    an_sub, nu_sub = [], []
    for idx in probe_idx:
        xp, xm = x_v2_sc.copy(), x_v2_sc.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fp, _ = s7c._block_v2_obj_grad(xp, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, cfg.lam_v, scale_v2, force_fp64=True)
        fm, _ = s7c._block_v2_obj_grad(xm, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, cfg.lam_v, scale_v2, force_fp64=True)
        an_sub.append(g_sc[idx])
        nu_sub.append((fp - fm) / (2.0 * eps))
    rel_v2 = float(np.linalg.norm(np.array(an_sub) - np.array(nu_sub)) / max(np.linalg.norm(nu_sub), 1e-12))
    assert rel_v2 < 1e-6, f"Block V2 FD rel_err={rel_v2:.3e}"

    # 2a-bis. Cached-h2 Polish Block V2 matches full Block V2 identically (<= 1e-13 in fp64)
    h2_f64 = s7c._build_cached_h2_f16(tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, force_fp64=True)
    f_h2, g_h2 = s7c._block_v2_obj_grad_from_h2(x_v2_raw, tok_ids, h2_f64, cfg.lam_v, None, force_fp64=True)
    assert abs(f_h2 - f_raw) <= 1e-13
    assert float(np.max(np.abs(g_h2 - g_raw))) <= 1e-13

    # 2b. Blocks W_a, P_q, P_r exact central FD (< 1e-6)
    for bname, mat, lam in (("wa", s7c.W_a, cfg.lam_wa), ("pq", s7c.P_q, cfg.lam_pq), ("pr", s7c.P_r, cfg.lam_pr)):
        x0 = mat.ravel().copy()
        _, g_an = s7c._block_proj_obj_grad(
            bname, x0, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, lam, force_fp64=True
        )
        p_idx = rng.choice(len(x0), size=min(16, len(x0)), replace=False)
        an_b, nu_b = [], []
        for idx in p_idx:
            xp, xm = x0.copy(), x0.copy()
            xp[idx] += eps
            xm[idx] -= eps
            fp, _ = s7c._block_proj_obj_grad(bname, xp, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, lam, force_fp64=True)
            fm, _ = s7c._block_proj_obj_grad(bname, xm, tok_ids, doc_starts, h1_f64, a_f64, prev_idx, has_prev, lam, force_fp64=True)
            an_b.append(g_an[idx])
            nu_b.append((fp - fm) / (2.0 * eps))
        rel_b = float(np.linalg.norm(np.array(an_b) - np.array(nu_b)) / max(np.linalg.norm(nu_b), 1e-12))
        assert rel_b < 1e-6, f"Block {bname} FD rel_err={rel_b:.3e}"


def test_targeted_j_eq_t_causality_lexsort_oracle_0ulp_and_torch_parity(tmp_path: Path) -> None:
    """Prove j=t targeted causality, np.lexsort oracle <=1e-13, 0.0 ULP parity, Torch parity & RT=PASS."""
    ctx, l1, fit_docs = _make_fitted_layer1_smoke(83)
    V = ctx.bpe.vocab_size
    cfg = DeepConvexStackConfig.smoke("cpu")
    s7c = DeepConvexStackPredictor(l1, cfg, piece_map=ctx.piece_map)
    s7c.fit(fit_docs, ctx.dev_all_clean[:4], V)

    # Confirm all Layer-2 blocks learned nonzero weights
    assert s7c.fit_diagnostics["norms"]["V2_attn"] > 0.0
    assert s7c.fit_diagnostics["norms"]["V2_bilin"] > 0.0
    assert s7c.fit_diagnostics["norms"]["W_a"] > 0.0

    doc = ctx.enc.gate_docs[0][:50].copy()
    h1_orig = s7c._extract_layer1_h1_doc_f64(doc)
    a_orig = s7c._compute_corpus_l2_attn(
        doc, np.array([0, len(doc)], dtype=np.int64), h1_orig, s7c.tau2, s7c.gamma, force_fp64=True
    )
    p_orig = s7c.predict_doc_probs(doc)

    # 1. TARGETED j == t CAUSALITY TEST ( 7C):
    # Mutating ONLY x_t (with identical prefix x_0..x_{t-1}) MUST leave a_t (Layer 2) AND p_t BIT-IDENTICAL!
    for t_probe in (0, 1, 2, 10, 24, 25, 49):
        mod = doc.copy()
        mod[t_probe] = (int(mod[t_probe]) + 13) % V
        h1_mod = s7c._extract_layer1_h1_doc_f64(mod)
        a_mod = s7c._compute_corpus_l2_attn(
            mod, np.array([0, len(mod)], dtype=np.int64), h1_mod, s7c.tau2, s7c.gamma, force_fp64=True
        )
        p_mod = s7c.predict_doc_probs(mod)
        assert np.array_equal(h1_mod[: t_probe + 1], h1_orig[: t_probe + 1]), f"L1 leak at t={t_probe}"
        assert np.array_equal(a_mod[: t_probe + 1], a_orig[: t_probe + 1]), f"L2 j=t attn leak at t={t_probe}!"
        assert np.array_equal(p_mod[: t_probe + 1], p_orig[: t_probe + 1]), f"L2 probs leak at t={t_probe}!"

    # 2. Exact np.lexsort brute-force oracle for Layer-2 state-addressed induction (R3!)
    assert np.all(a_orig[0] == 0.0)
    Q_all = h1_orig @ s7c.K_mat
    Q_hat = Q_all / np.maximum(np.linalg.norm(Q_all, axis=-1, keepdims=True), 1e-12)
    for t in (1, 2, 12, 30, 49):
        nc = min(cfg.w2, t)
        lags = np.arange(1, nc + 1, dtype=np.int32)
        scores = np.array(
            [s7c.tau2 * float(np.dot(Q_hat[t], Q_hat[t - d])) - s7c.gamma * math.log(float(d)) for d in lags],
            dtype=np.float64,
        )
        # Exact R3 lexsort: primary key -scores, tie-break ascending lag d
        order = np.lexsort((lags, -scores))[: min(cfg.top_k, nc)]
        top_s = scores[order]
        w = np.exp(top_s - top_s[0])
        w /= w.sum()
        exp_h = sum(w[i] * h1_orig[t - int(lags[order[i]])] for i in range(len(order)))
        exp_v = sum(w[i] * l1.V_eff[int(doc[t - int(lags[order[i]])])] for i in range(len(order)))
        assert float(np.max(np.abs(a_orig[t, : s7c.d1] - exp_h))) <= 1e-13
        assert float(np.max(np.abs(a_orig[t, s7c.d1 :] - exp_v))) <= 1e-13

    # 3. GPU/Torch vs CPU Numba Layer-2 induction parity
    a_torch = _compute_l2_attn_batch_torch(
        doc,
        np.array([0, len(doc)], dtype=np.int64),
        torch.from_numpy(h1_orig.astype(np.float32)),
        torch.from_numpy(s7c.K_mat.astype(np.float32)),
        torch.from_numpy(l1.V_eff.astype(np.float32)),
        w2=cfg.w2,
        top_k=cfg.top_k,
        tau2=s7c.tau2,
        gamma=s7c.gamma,
        chunk_tokens=16,
    ).numpy()
    assert float(np.max(np.abs(a_torch.astype(np.float64) - a_orig))) <= 1e-4

    # 3b. GPU/Torch vs CPU fp64 Layer-1 h1 extraction path parity (exercises CUDA branch locally!)
    _, _, h1_cpu_f64 = s7c._extract_layer1_h1_corpus_f16([doc, ctx.enc.gate_docs[1][:24]], force_fp64=True)
    _, _, h1_torch_f16 = s7c._extract_layer1_h1_corpus_f16(
        [doc, ctx.enc.gate_docs[1][:24]], force_fp64=False, _force_torch_path=True
    )
    assert float(np.max(np.abs(h1_cpu_f64 - h1_torch_f16.astype(np.float64)))) < 1e-2

    # 4. 0.0 ULP uneven/permuted batch == stream parity + idempotent step_predict_batch + len=0,1,2
    eval_docs = [ctx.enc.gate_docs[0][:45], ctx.enc.gate_docs[1][:18], ctx.enc.gate_docs[2][:55]]
    refs = [s7c.predict_doc_probs(d) for d in eval_docs]
    s7c.reset_batch(3)
    perm = [2, 0, 1]
    for t in range(max(len(d) for d in eval_docs)):
        active = [s for s in perm if t < len(eval_docs[s])]
        idx = np.asarray(active, dtype=np.int32)
        p_st = s7c.step_predict_batch(idx)
        if t in (0, 1, 12, 30):
            assert np.array_equal(p_st, s7c.step_predict_batch(idx)), "Non-idempotent step_predict_batch"
        for ri, slot in enumerate(active):
            assert np.array_equal(p_st[ri], refs[slot][t]), f"0-ULP mismatch slot={slot} t={t}"
        s7c.step_observe_batch(idx, np.asarray([int(eval_docs[s][t]) for s in active], dtype=np.int32))

    for edge_len in (0, 1, 2):
        pe = s7c.predict_doc_probs(doc[:edge_len])
        assert pe.shape == (edge_len, V)

    # 5. Save/load weights 0.0 ULP parity + pure unreg KC4 train_nll check + eval_harness full certification (RT=PASS)
    # Verify KC4 final_train_nll is pure UNREGULARIZED NLL matching best_snap (zero L2 / rejected-sweep bias!)
    tot_tr_nll = 0.0
    tot_tr_tok = 0
    for d_tr in fit_docs:
        p_tr = s7c.predict_doc_probs(d_tr)
        pt_tr = np.maximum(p_tr[np.arange(len(d_tr)), d_tr].astype(np.float64), 1e-30)
        tot_tr_nll -= float(np.log(pt_tr).sum())
        tot_tr_tok += len(d_tr)
    exact_unreg_train_nll = tot_tr_nll / float(tot_tr_tok)
    diag = s7c.fit_diagnostics
    assert abs(float(diag["final_train_nll"]) - exact_unreg_train_nll) < 2e-2, (
        f"KC4 final_train_nll contaminated: diag={diag['final_train_nll']:.5f} vs exact={exact_unreg_train_nll:.5f}"
    )
    assert abs(float(diag["train_dev_gap"]) - (float(diag["final_dev_nll"]) - float(diag["final_train_nll"]))) <= 1e-12

    wp = tmp_path / "s7c_w.npz"
    s7c.save_weights(wp)
    s7c_re = DeepConvexStackPredictor(l1, cfg, piece_map=ctx.piece_map)
    assert s7c_re.load_weights(wp)
    assert np.array_equal(s7c_re.predict_doc_probs(doc), p_orig)

    caus = verify_causality(s7c, doc, vocab_size=V, n_probes=12, seed=5)
    assert caus["passed"]
    seqv = verify_batch_stream_equiv(s7c, doc, strict_cdf=True, max_doc_len=45)
    assert seqv["passed"] and seqv["max_abs_diff"] == 0.0
    res = evaluate_predictor(
        s7c, ctx.enc.gate_docs[:3], ctx.enc.gate_raw[:3], ctx.bpe,
        split_name="s7c_unit", dump_path=tmp_path / "s7c.f32",
        run_causality=True, run_stream_equiv=True, causality_probes=8,
    )
    assert res.passed_round_trip and res.probe_max_abs_diff == 0.0


def test_matched_variant_mv_kc2_and_growth_mismatched_winners(tmp_path: Path) -> None:
    """Prove / matched-variant rule when `mix_base3` & `mix_base3_plus_7c` select different variants."""
    n_docs = 12
    doc_bytes = np.full(n_docs, 100, dtype=np.int64)
    doc_ws = np.full(n_docs, 20, dtype=np.int64)
    strict_mask = np.ones(n_docs, dtype=np.bool_)
    tot_b = int(doc_bytes.sum())

    def _dump(name: str, per_doc_vals: list[float]) -> Path:
        p = tmp_path / f"{name}.f32"
        arr = np.concatenate([np.full(100, v, dtype=np.float32) for v in per_doc_vals])
        assert len(arr) == tot_b
        arr.astype("<f4").tofile(p)
        return p

    # At BOTH 16m & 64m: mix_base3 selects gated_two_stage, while mix_base3_plus_7c selects binned_linear!
    # True matched binned_linear MV: 0.015 at 16m -> 0.045 at 64m (growth = +0.030).
    # Mismatched (base_gated vs plus_linear) would falsely read 0.200 at 16m -> 0.000 at 64m!
    jitter = [0.001 * ((i % 3) - 1) for i in range(n_docs)]
    all_dumps = {
        ("mix_base3", "16m"): _dump("b16_gated", [1.200 + j for j in jitter]),
        ("mix_base3_binned_linear", "16m"): _dump("b16_lin", [1.015 + j for j in jitter]),
        ("mix_base3_plus_7c", "16m"): _dump("p16_lin", [1.000 + j for j in jitter]),
        ("mix_base3_plus_7c_gated_two_stage", "16m"): _dump("p16_gated", [1.190 + j for j in jitter]),
        ("mix_base3", "64m"): _dump("b64_gated", [0.900 + j for j in jitter]),
        ("mix_base3_binned_linear", "64m"): _dump("b64_lin", [0.945 + j for j in jitter]),
        ("mix_base3_plus_7c", "64m"): _dump("p64_lin", [0.900 + j for j in jitter]),
        ("mix_base3_plus_7c_gated_two_stage", "64m"): _dump("p64_gated", [0.895 + j for j in jitter]),
    }

    def _rec(sel: str | None = None) -> dict[str, Any]:
        return {
            "gate_doc_bytes": doc_bytes.tolist(),
            "gate_doc_ws": doc_ws.tolist(),
            "clean_gate_metrics": {"strict_fit_dedup": {"ws_ppl": 100.0, "cdf_nats_per_byte": 1.0}},
            "arm_meta": {"selected_variant": sel} if sel else {},
        }

    results = {
        "rungs": {
            "16m": {
                "arms": {
                    "mix_base3": _rec("gated_two_stage"),
                    "mix_base3_binned_linear": _rec(),
                    "mix_base3_plus_7c": _rec("binned_linear"),
                    "mix_base3_plus_7c_gated_two_stage": _rec(),
                }
            },
            "64m": {
                "arms": {
                    "mix_base3": _rec("gated_two_stage"),
                    "mix_base3_binned_linear": _rec(),
                    "mix_base3_plus_7c": _rec("binned_linear"),
                    "mix_base3_plus_7c_gated_two_stage": _rec(),
                }
            },
        },
        "slope_report": {"arms": {}},
    }
    kb = evaluate_track7c_kill_bars(results, all_dumps, doc_bytes, strict_mask, doc_ws=doc_ws)
    kc2 = kb["KC2_marginal_value"]
    assert kc2["matched_variant_pairing"] is True
    assert kc2["selected_variant"] == "binned_linear"
    # Must match binned_linear MV = 0.045 (NOT mismatched 0.000!)
    assert abs(kc2["mv_strict_nats_per_byte"] - 0.045) < 1e-5
    assert abs(kc2["matched_variants"]["gated_two_stage"]["delta_nats_per_byte"] - 0.005) < 1e-5
    assert abs(kc2["matched_variants"]["binned_linear"]["delta_nats_per_byte"] - 0.045) < 1e-5

    mvg = kb["mv_growth_16m_to_64m"]
    assert mvg is not None and mvg["matched_variant_pairing"] is True
    assert mvg["variant_16m"] == "binned_linear" and mvg["variant_64m"] == "binned_linear"
    assert abs(mvg["mv_16m_nats_per_byte"] - 0.015) < 1e-5
    assert abs(mvg["mv_64m_nats_per_byte"] - 0.045) < 1e-5
    assert abs(mvg["mv_growth_nats_per_byte"] - 0.030) < 1e-5

    # Fail-closed check: missing matched base dump -> INCONCLUSIVE (never silently cross-variant!)
    bad_dumps = {k: v for k, v in all_dumps.items() if k != ("mix_base3_binned_linear", "64m")}
    kb_bad = evaluate_track7c_kill_bars(results, bad_dumps, doc_bytes, strict_mask, doc_ws=doc_ws)
    assert kb_bad["KC2_marginal_value"]["status"] == "INCONCLUSIVE_MISSING_MATCHED_DUMP"
    assert kb_bad["KC2_marginal_value"]["passed"] is None

    # KC3 fail-closed check: missing dump must NOT pass KC3; all 4 dumps with clean gain must PASS!
    results_kc3 = dict(results)
    results_kc3["slope_report"] = {
        "arms": {
            "acbl_v2": {"strict331": {"pairs": {"16m->64m": {"alpha_D": 0.05, "D1_tokens": 1000, "D2_tokens": 4000}}}},
            "s7c_stack": {"strict331": {"pairs": {"16m->64m": {"alpha_D": 0.12, "D1_tokens": 1000, "D2_tokens": 4000}}}},
        }
    }
    # Without the 4 KC3 dumps -> MUST fail closed (INCONCLUSIVE_MISSING_DUMPS, passed is None)!
    kb_kc3_miss = evaluate_track7c_kill_bars(results_kc3, all_dumps, doc_bytes, strict_mask, doc_ws=doc_ws)
    assert kb_kc3_miss["KC3_slope_ratio"]["status"] == "INCONCLUSIVE_MISSING_DUMPS"
    assert kb_kc3_miss["KC3_slope_ratio"]["passed"] is None

    # With all 4 dumps where s7c scales cleanly faster than acbl across docs -> PASS!
    kc3_dumps = dict(all_dumps)
    kc3_dumps[("acbl_v2", "16m")] = _dump("acbl16", [1.000 + 0.002 * (i % 3) for i in range(n_docs)])
    kc3_dumps[("acbl_v2", "64m")] = _dump("acbl64", [0.933 + 0.002 * (i % 3) for i in range(n_docs)])
    kc3_dumps[("s7c_stack", "16m")] = _dump("s7c16", [1.000 + 0.002 * (i % 3) for i in range(n_docs)])
    kc3_dumps[("s7c_stack", "64m")] = _dump("s7c64", [0.846 + 0.002 * (i % 3) for i in range(n_docs)])
    kb_kc3_ok = evaluate_track7c_kill_bars(results_kc3, kc3_dumps, doc_bytes, strict_mask, doc_ws=doc_ws)
    assert kb_kc3_ok["KC3_slope_ratio"]["status"] == "EVALUATED"
    assert kb_kc3_ok["KC3_slope_ratio"]["passed"] is True
    assert kb_kc3_ok["KC3_slope_ratio"]["delta_alpha_z"] >= 2.0


def test_run_step7c_stack_smoke_resume_and_ast(tmp_path: Path) -> None:
    """End-to-end smoke run (--no-resume, --resume incl. alt variants, split+merge), KC1..KC4 & AST audit."""
    out_dir = tmp_path / "s7c_smoke"
    res1 = run_step7c_stack(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        resume=False,
    )
    assert (out_dir / "results.json").is_file() and (out_dir / "summary.md").is_file()
    alt_b3_names: dict[str, str] = {}
    alt_p_names: dict[str, str] = {}
    for r in ("16m", "64m"):
        assert (out_dir / "artifacts" / f"deep_stack_{r}_weights.npz").is_file()
        ch_b3 = res1["rungs"][r]["arms"]["mix_base3"]["arm_meta"]["selected_variant"]
        alt_b3_names[r] = f"mix_base3_{'binned_linear' if ch_b3 == 'gated_two_stage' else 'gated_two_stage'}"
        ch_p = res1["rungs"][r]["arms"]["mix_base3_plus_7c"]["arm_meta"]["selected_variant"]
        alt_p_names[r] = f"mix_base3_plus_7c_{'binned_linear' if ch_p == 'gated_two_stage' else 'gated_two_stage'}"
        assert alt_b3_names[r] in res1["rungs"][r]["arms"]
        assert alt_p_names[r] in res1["rungs"][r]["arms"]
        for arm in ("acbl_v2", "s7c_stack", "mix_base3", alt_b3_names[r], "mix_base3_plus_7c", alt_p_names[r]):
            rec = res1["rungs"][r]["arms"][arm]
            assert rec["passed_round_trip"] and rec["probe_max_abs_diff"] == 0.0

    kb = res1["kill_bars"]
    for k in ("KC1_standalone_gain", "KC2_marginal_value", "KC3_slope_ratio", "KC4_train_dev_gap", "mv_growth_16m_to_64m"):
        assert kb[k] is not None
    assert kb["KC2_marginal_value"]["matched_variant_pairing"] is True
    assert kb["mv_growth_16m_to_64m"]["matched_variant_pairing"] is True

    # Resume bit-exact archive_sha256 INCLUDING both alternate MV variants
    res2 = run_step7c_stack(
        mode="smoke",
        data_dir="data/no_external",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        resume=True,
    )
    for r in ("16m", "64m"):
        for arm in ("acbl_v2", "s7c_stack", "mix_base3", alt_b3_names[r], "mix_base3_plus_7c", alt_p_names[r]):
            assert arm in res2["rungs"][r]["arms"], f"--resume dropped {arm}"
            assert res2["rungs"][r]["arms"][arm]["archive_sha256"] == res1["rungs"][r]["arms"][arm]["archive_sha256"]

    # Split-launch (--rungs 16m + --rungs 64m) + offline --report-only --merge matches KC1..KC4!
    d16 = tmp_path / "s7c_16m"
    d64 = tmp_path / "s7c_64m"
    dm = tmp_path / "s7c_merged"
    run_step7c_stack(mode="smoke", data_dir="data/no_external", out_dir=d16, device="cpu", rungs=("16m",), resume=False)
    run_step7c_stack(mode="smoke", data_dir="data/no_external", out_dir=d64, device="cpu", rungs=("64m",), resume=False)
    assert run_step7c_main(["--report-only", "--merge", str(d16), str(d64), "--out-dir", str(dm)]) == 0
    merged = merge_step7c_runs([d16, d64], dm)
    assert merged["rung_order"] == ["16m", "64m"]
    assert abs(
        merged["kill_bars"]["KC2_marginal_value"]["mv_strict_nats_per_byte"]
        - kb["KC2_marginal_value"]["mv_strict_nats_per_byte"]
    ) <= 1e-12

    # Strict AST audit of BOTH deep_convex_stack.py and run_step7c_stack.py
    v2_dir = Path(__file__).resolve().parents[1]
    forbidden_attrs = {
        "backward", "index_add_", "scatter_add_", "index_put_",
        "autograd", "optim", "argpartition",
    }
    for fname in ("deep_convex_stack.py", "run_step7c_stack.py"):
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
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(bad in alias.name for bad in ("torch.autograd", "torch.optim", "torch.nn")):
                        raise AssertionError(f"Forbidden import `{alias.name}` in {src_path}")
        for forbidden_file in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "wt103.traintest"):
            assert forbidden_file not in src_text, f"Forbidden eval path `{forbidden_file}` in {src_path}"
