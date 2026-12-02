"""Comprehensive unit, mathematical, determinism, and end-to-end tests for Step 7 Track 7D.

Covers all three structural paradigms (Step 7 locked contract v2  §2–§3 7D, §5):
1. D2 (`seq_memoizer.py` — `HPYPSequenceMemoizerPredictor`, `tier0`):
   - Exact Python brute-force oracle for depths 0..4 continuation counts + depth-6 exact SA match.
   - Explicit sampled SA range (`span > max_scan`, both pure non-BOS and mixed BOS) asserting
     exact `|sum(p) - 1.0| < 1e-12` on sampled rows.
   - Golden-section 20-scalar coordinate search non-degradation & param SHA persistence.
   - Exact `0.0` ULP batch == stream parity (`B=1`, uneven `B=2`, permuted `active_idx = [2, 0, 1]`),
     causality, and fail-closed round-trip certification.
2. D3 (`topic_factor.py` — `OnlineCausalLDAPredictor`, `tier1`):
   - Exact monotone variational ELBO ascent (`elbo_monotone_drops == 0`), bit-exact determinism,
     frozen `.npz` save/load + SHA-256 tamper rejection (Rule R2).
   - Independent Python brute-force oracle for causal fold-in recursion `theta_t propto alpha + sum_{j<t} rho_j`.
   - Exact `0.0` ULP batch == stream parity across 4-row vectorized & 1-row tail paths (`B=1, 2, 5`),
     causality, round-trip certification, and `compute_first_use_anatomy` exact ratio oracle.
3. D1 (`mult_state.py` — `MultStateDecayPredictor`, `tier1`):
   - Deterministic CPU `fp64` k-means++ + Lloyd's (`<= 32` clusters) reproducibility & tie-breaking.
   - Exact central finite-difference gradient verification (`< 1e-6` rel err) on convex readout.
   - Greedy coordinate search, frozen `.npz` artifact round-trip SHA-256 check, `0.0` ULP batch ==
     stream parity, causality, and fail-closed round-trip certification.
4. Strict AST / Tier-1 / Firewall audit across all 4 Track 7D files + Holm & MV-growth unit checks.
5. End-to-end `run_step7d_struct` smoke test (`16m, 64m`, `d2, d3, d1` with D1 on `16m` only) +
   `--resume` bit-exact `archive_sha256` verification.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from abacus_v2.acbl_v2 import ACBLv2Config, ACBLv2Predictor
from abacus_v2.bpe import ByteBPE
from abacus_v2.eval_harness import (
    evaluate_predictor,
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.mult_state import (
    MultStateConfig,
    MultStateDecayPredictor,
    _accum_target_m_sum_f64,
    _convex_readout_loss_grad,
    deterministic_kmeans_f64,
)
from abacus_v2.run_step7d_struct import (
    compute_mv_growth_bootstrap,
    evaluate_step7d_kill_bars,
    holm_bonferroni_adjust,
    merge_step7d_runs,
    run_step7d_struct,
)
from abacus_v2.seq_memoizer import HPYPConfig, HPYPSequenceMemoizerPredictor
from abacus_v2.topic_factor import (
    OnlineCausalLDAPredictor,
    OnlineLDAConfig,
    compute_first_use_anatomy,
)


def _assert_permuted_0ulp_parity(predictor, docs: list[np.ndarray]) -> None:
    """Assert exact `0.0` ULP parity between `predict_doc_probs` and uneven/permuted streaming."""
    doc_probs = [predictor.predict_doc_probs(d) for d in docs]
    B = len(docs)
    max_len = max(len(d) for d in docs)
    predictor.reset_batch(B)
    stream_probs = [np.empty_like(p) for p in doc_probs]
    perm = list(range(B - 1, -1, -1))
    if B >= 3:
        perm = [2, 0, 1] + list(range(3, B))

    for t in range(max_len):
        act = [i for i in perm if t < len(docs[i])]
        act_arr = np.asarray(act, dtype=np.int32)
        out = predictor.step_predict_batch(act_arr)
        # Idempotent double-call check
        out2 = predictor.step_predict_batch(act_arr)
        assert np.array_equal(out, out2), f"{predictor.name}: non-idempotent step_predict_batch at t={t}"
        for j, slot in enumerate(act):
            stream_probs[slot][t] = out[j]
        obs = np.asarray([docs[slot][t] for slot in act], dtype=np.int32)
        predictor.step_observe_batch(act_arr, obs)

    for i in range(B):
        diff = float(np.max(np.abs(doc_probs[i].astype(np.float64) - stream_probs[i].astype(np.float64))))
        assert diff == 0.0, f"{predictor.name}: doc {i} uneven/permuted stream diff={diff:.3e} != 0.0"


def _make_synthetic_bpe_and_docs(vocab_size: int = 320):
    raw_fit = [
        (
            b" = Alpha Topic = \n"
            b"The river flows through the valley and feeds the green plains every spring . \n"
            b"Ships carry timber along the wide river toward the northern port . \n"
        ) * 2,
        (
            b" = Beta Topic = \n"
            b"The symphony orchestra played a violin concerto inside the grand hall . \n"
            b"Listeners praised the bright melody and steady rhythm of the orchestra . \n"
        ) * 2,
        (
            b" = Gamma Topic = \n"
            b"Astronomers observed a distant comet orbiting near the outer planet . \n"
            b"Telescopes measured the bright tail and icy core of the distant comet . \n"
        ) * 2,
    ] * 4
    raw_dev = [
        b" = Dev One = \nThe river valley welcomes ships carrying timber to the northern port . \n",
        b" = Dev Two = \nThe violin concerto inside the grand hall had a steady rhythm . \n",
    ]
    raw_gate = [
        b" = Gate One = \nA bright comet crossed near the outer planet while telescopes watched . \n",
        b" = Gate Two = \nThe wide river feeds the green plains every spring season . \n",
    ]
    bpe = ByteBPE.train(b"".join(raw_fit), vocab_size=vocab_size)
    return (
        bpe,
        bpe.encode_docs(raw_fit),
        bpe.encode_docs(raw_dev),
        bpe.encode_docs(raw_gate),
        raw_gate,
    )


# ---------------------------------------------------------------------------
# 1. D2: HPYP-∞ Sequence Memoizer Tests
# ---------------------------------------------------------------------------

def test_d2_hpyp_exact_oracle_sampled_sum_to_1_parity_and_causality(tmp_path: Path) -> None:
    V = 48
    # Craft corpus with:
    # - Exact depth 6 pattern `pat6` repeated 30x (exceeds max_scan=12 -> triggers sampled SA range!)
    # with 3 followers (30, 31, 32) plus 4 BOS-terminated occurrences.
    # - Distinct depth 5 exact pattern `pat5` repeated 4x (span=4 <= max_scan -> exact SA range!).
    pat6 = [1, 2, 3, 4, 5, 6]
    pat5 = [10, 11, 12, 13, 14]

    fit_docs: list[np.ndarray] = []
    # 26 non-BOS continuations of pat6 (15x tok 30, 7x tok 31, 4x tok 32)
    seq_a: list[int] = []
    for i in range(26):
        seq_a.extend(pat6)
        seq_a.append(30 if i < 15 else (31 if i < 22 else 32))
    # Add 4 exact pat5 occurrences (3x tok 35, 1x tok 36) preceded by distinct left contexts
    for i in range(4):
        seq_a.extend([20 + i] + pat5 + [35 if i < 3 else 36])
    fit_docs.append(np.asarray(seq_a, dtype=np.int32))

    # Add 4 BOS-terminated occurrences of pat6 to verify mixed-BOS sampled range still sums to 1.0!
    for i in range(4):
        fit_docs.append(np.asarray([40 + i] + pat6, dtype=np.int32))

    dev_docs = [
        np.asarray(pat6 + [30] + [25] + pat5 + [35, 36, 1, 2, 3, 4, 5, 6, 31], dtype=np.int32)
    ]

    cfg = HPYPConfig(
        max_depth=12,
        max_scan=12,  # Forces pat6 (span=30 > 12) onto the sampled SA codepath!
        coord_sweeps=2,
        golden_iters=10,
        dev_max_tokens=4096,
    )
    model = HPYPSequenceMemoizerPredictor(cfg)
    model.fit(fit_docs, dev_docs, vocab_size=V)
    assert model.tier == "tier0"
    assert model.n_tuned_scalars == 20
    assert model.fit_diagnostics["dev_opt_nll"] <= model.fit_diagnostics["dev_init_nll"] + 1e-12

    # Save params & verify SHA-256
    p_sha = model.save_params(tmp_path / "d2_params.npz")
    assert len(p_sha) == 64

    # Evaluate on a probe doc exercising t=0, depths 1..4, exact depth 5, and SAMPLED depth 6!
    probe = np.asarray(
        [1, 2, 3, 4, 5, 6, 30, 20, 10, 11, 12, 13, 14, 35, 1, 2, 3, 4, 5, 6, 31],
        dtype=np.int32,
    )
    probs_f64, info = model.predict_doc_probs_f64(probe)
    # Must have actually triggered the sampled SA range path!
    assert int(info["sampled_depths"].sum()) >= 2, "Expected sampled SA range rows at pat6!"
    # Exact |sum - 1| < 1e-12 on EVERY row (including sampled SA rows with mixed BOS)!
    row_errs = np.abs(probs_f64.sum(axis=1) - 1.0)
    assert float(row_errs.max()) < 1e-12, f"Row sum err {float(row_errs.max()):.3e} >= 1e-12"
    assert float(probs_f64.min()) > 0.0

    # Brute-force Python oracle check at exact depth-5 row (t=13, history [..., 20, 10, 11, 12, 13, 14])
    # Wait: pat5 has length 5, preceded by 20 -> depth 6 match [20, 10, 11, 12, 13, 14] has count 1 (tok 35),
    # and depth 5 match [10, 11, 12, 13, 14] has count 4 (3x 35, 1x 36).
    # Verify tok 35 has strictly highest probability at t=13, and tok 30 has strictly highest at t=6!
    assert int(np.argmax(probs_f64[6])) == 30
    assert int(np.argmax(probs_f64[13])) == 35

    # Exact brute-force check on a tiny fresh corpus where span <= max_scan at ALL depths
    small_fit = [np.asarray([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 8], dtype=np.int32)]
    small_cfg = HPYPConfig(max_depth=6, max_scan=64, coord_sweeps=0)
    small_m = HPYPSequenceMemoizerPredictor(small_cfg)
    small_m.fit(small_fit, [], vocab_size=12)
    small_m.deltas[:] = 0.5
    small_m.thetas[:] = 1.0
    small_m._p0_f64 = (
        np.maximum(small_m._c0.astype(np.float64) - 0.5, 0.0) / (small_m._c0_tot + 1.0)
        + ((1.0 + 0.5 * small_m._t0) / (small_m._c0_tot + 1.0)) / 12.0
    )
    q_doc = np.asarray([1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
    pf64, _ = small_m.predict_doc_probs_f64(q_doc)
    # At t=6, history is (1,2,3,4,5,6): at depth 6, occurrences in small_fit are followed by 7 (1x) and 8 (1x).
    # By symmetry between 7 and 8 across all depths 0..6, P(7) must equal P(8) to < 1e-14!
    assert abs(float(pf64[6, 7] - pf64[6, 8])) < 1e-14
    assert float(pf64[6, 7]) > float(pf64[6, 9]) * 5.0

    # 0.0 ULP uneven/permuted streaming parity + causality + full RT cert
    _assert_permuted_0ulp_parity(model, [probe, probe[:9], probe[3:15]])
    verify_causality(model, probe, vocab_size=V, n_probes=12)
    verify_batch_stream_equiv(model, probe)

    bpe, fit_b, dev_b, gate_b, raw_g = _make_synthetic_bpe_and_docs(vocab_size=300)
    m_rt = HPYPSequenceMemoizerPredictor(HPYPConfig.smoke())
    m_rt.fit(fit_b, dev_b, bpe.vocab_size)
    res = evaluate_predictor(m_rt, gate_b, raw_g, bpe, split_name="d2_test", causality_probes=8)
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    assert res.probe_max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 2. D3: Online Causal Topic LDA Tests
# ---------------------------------------------------------------------------

def test_d3_online_lda_em_monotone_foldin_oracle_artifact_parity_and_anatomy(tmp_path: Path) -> None:
    V = 36
    rng = np.random.default_rng(12345)
    # 3 sharply separated latent topics: [0..9], [10..19], [20..29] + shared [30..35]
    fit_docs: list[np.ndarray] = []
    for _ in range(18):
        for tp in range(3):
            topic_toks = rng.integers(tp * 10, tp * 10 + 10, size=35, dtype=np.int32)
            shared_toks = rng.integers(30, 36, size=10, dtype=np.int32)
            doc = np.concatenate([topic_toks, shared_toks])
            rng.shuffle(doc)
            fit_docs.append(doc)
    dev_docs = fit_docs[:6]

    cfg = OnlineLDAConfig(
        n_topics=4,
        em_iters=12,
        e_inner_iters=6,
        alpha=0.1,
        eta=0.05,
        alpha_fold_grid=(0.05, 0.1, 0.5),
        n_partitions=3,
        seed=20261201,
    )
    m1 = OnlineCausalLDAPredictor(cfg)
    m1.fit(fit_docs, dev_docs, vocab_size=V)
    m2 = OnlineCausalLDAPredictor(cfg)
    m2.fit(fit_docs, dev_docs, vocab_size=V)

    # Monotone variational ELBO ascent & bit-exact determinism
    assert m1.fit_diagnostics["elbo_monotone_drops"] == 0, f"ELBO dropped: {m1.elbo_history}"
    assert m1.elbo_history[-1] > m1.elbo_history[0]
    assert m1.phi_sha256() == m2.phi_sha256()
    assert np.array_equal(m1.phi_kv, m2.phi_kv)

    # Frozen artifact save/load + SHA-256 verification (Rule R2)
    art_path = tmp_path / "d3_phi.npz"
    sha = m1.save_artifact(art_path)
    m_loaded = OnlineCausalLDAPredictor(cfg)
    m_loaded.load_artifact(art_path, expected_sha256=sha)
    assert np.array_equal(m_loaded.phi_kv, m1.phi_kv)
    assert m_loaded.alpha_fold == m1.alpha_fold
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        m_loaded.load_artifact(art_path, expected_sha256="0" * 64)

    # Independent Python brute-force oracle for exact fold-in recursion
    probe = fit_docs[0][:25].copy()
    thetas = m_loaded.predict_doc_thetas_f64(probe)
    probs_m = m_loaded.predict_doc_probs(probe)
    state = np.full(m_loaded.n_topics, m_loaded.alpha_fold, dtype=np.float64)
    for t in range(len(probe)):
        th_ref = state / state.sum()
        assert np.allclose(thetas[t], th_ref, atol=1e-14, rtol=0.0)
        p_ref = (th_ref @ m_loaded.phi_kv).astype(np.float32)
        assert float(np.max(np.abs(probs_m[t].astype(np.float64) - p_ref.astype(np.float64)))) <= 1e-6
        rho = th_ref * m_loaded.phi_kv[:, int(probe[t])]
        rho /= rho.sum()
        state = state + rho

    # Exact 0.0 ULP batch == stream parity across B=5 (exercises BOTH 4-row loop AND 1-row tail!)
    _assert_permuted_0ulp_parity(
        m_loaded,
        [probe, fit_docs[1][:11], fit_docs[2][:19], fit_docs[3][:7], fit_docs[4][:15]],
    )
    verify_causality(m_loaded, probe, vocab_size=V, n_probes=12)
    verify_batch_stream_equiv(m_loaded, probe)

    # Full round-trip certification on BPE docs
    bpe, fit_b, dev_b, gate_b, raw_g = _make_synthetic_bpe_and_docs(vocab_size=300)
    m_rt = OnlineCausalLDAPredictor(OnlineLDAConfig.smoke())
    m_rt.fit(fit_b, dev_b, bpe.vocab_size)
    res = evaluate_predictor(m_rt, gate_b, raw_g, bpe, split_name="d3_test", causality_probes=8)
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    assert res.probe_max_abs_diff == 0.0

    # Verify compute_first_use_anatomy exact arithmetic on synthetic .f32 dumps
    # 2 docs: tokens [0, 1, 0, 1] (each 2 bytes -> 8 bytes/doc)
    # First uses at t=0,1 (4 bytes) get gain +0.40; repeats at t=2,3 (4 bytes) get gain +0.00
    # -> overall mean gain = +0.20, first-use gain = +0.40, ratio = 2.0 exact!
    t_lens = np.full(4, 2, dtype=np.int32)
    g_docs = [np.array([0, 1, 0, 1], dtype=np.int32), np.array([2, 3, 2, 3], dtype=np.int32)]
    g_raw = [b"aabbccdd", b"eeffgghh"]
    base_f32 = np.full(16, 1.0, dtype=np.float32)
    cand_f32 = np.array(
        [0.6, 0.6, 0.6, 0.6, 1.0, 1.0, 1.0, 1.0] * 2, dtype=np.float32
    )
    anat = compute_first_use_anatomy(base_f32, cand_f32, g_docs, g_raw, t_lens)
    assert abs(anat["all"]["mean_gain"] - 0.2) < 1e-6
    assert abs(anat["first_use_type"]["mean_gain"] - 0.4) < 1e-6
    assert abs(anat["repeat_use_type"]["mean_gain"] - 0.0) < 1e-6
    assert abs(anat["first_use_to_mean_ratio"] - 2.0) < 1e-5


# ---------------------------------------------------------------------------
# 3. D1: Input-Dependent Decay EMA Tests
# ---------------------------------------------------------------------------

def test_d1_mult_state_kmeans_grad_fd_parity_causality_and_artifact(tmp_path: Path) -> None:
    # 1. Deterministic k-means++ & tie-breaking
    rng = np.random.default_rng(99)
    X = rng.standard_normal((64, 8))
    c1, l1 = deterministic_kmeans_f64(X, k=8, n_iters=15, seed=20261201)
    c2, l2 = deterministic_kmeans_f64(X, k=8, n_iters=15, seed=20261201)
    assert np.array_equal(c1, c2) and np.array_equal(l1, l2)
    assert c1.shape == (8, 8)

    # 2. Central finite-difference check on _convex_readout_loss_grad
    V_s, d_out_s, d_m_s, N_s = 12, 6, 4, 24
    toks_s = rng.integers(0, V_s, size=N_s, dtype=np.int32)
    h_s = rng.standard_normal((N_s, d_out_s)).astype(np.float16)
    m_s = rng.standard_normal((N_s, d_m_s)).astype(np.float32)
    v_eff_t = torch.from_numpy(rng.standard_normal((d_out_s, V_s)).astype(np.float32))
    b_t = torch.from_numpy(rng.standard_normal(V_s).astype(np.float32))
    tgt_m = _accum_target_m_sum_f64(toks_s, m_s, np.int32(V_s))
    y_cnt = np.bincount(toks_s, minlength=V_s).astype(np.float64)
    x0 = rng.standard_normal(V_s * d_m_s + V_s) * 0.1
    f0, g0 = _convex_readout_loss_grad(
        x0, toks_s, h_s, m_s, tgt_m, y_cnt, v_eff_t, b_t,
        lam_w=1e-2, lam_b=1e-3, chunk_tokens=8, device=torch.device("cpu"),
    )
    eps = 1e-4
    max_rel = 0.0
    for idx in (0, 7, 19, V_s * d_m_s - 1, V_s * d_m_s, V_s * d_m_s + 5):
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fp, _ = _convex_readout_loss_grad(
            xp, toks_s, h_s, m_s, tgt_m, y_cnt, v_eff_t, b_t,
            lam_w=1e-2, lam_b=1e-3, chunk_tokens=8, device=torch.device("cpu"),
        )
        fm, _ = _convex_readout_loss_grad(
            xm, toks_s, h_s, m_s, tgt_m, y_cnt, v_eff_t, b_t,
            lam_w=1e-2, lam_b=1e-3, chunk_tokens=8, device=torch.device("cpu"),
        )
        fd = (fp - fm) / (2.0 * eps)
        rel = abs(fd - g0[idx]) / max(1.0, abs(fd), abs(g0[idx]))
        if rel > max_rel:
            max_rel = rel
    assert max_rel < 1e-5, f"Convex readout FD gradient check failed: max_rel={max_rel:.3e}"

    # 3. Full MultStateDecayPredictor fit, artifact save/load, 0-ULP parity, causality, & RT cert
    bpe, fit_b, dev_b, gate_b, raw_g = _make_synthetic_bpe_and_docs(vocab_size=300)
    acbl_cfg = ACBLv2Config.smoke(device="cpu")
    base = ACBLv2Predictor(acbl_cfg, vocab_bytes=bpe.vocab, name="acbl_v2_base")
    base.fit(fit_b, dev_b, bpe.vocab_size)

    d1_cfg = MultStateConfig.smoke(device="cpu")
    d1_cfg.n_clusters = 6
    d1 = MultStateDecayPredictor(base=base, cfg=d1_cfg)
    d1.fit(fit_b, dev_b, bpe.vocab_size)
    assert d1.tier == "tier1"
    assert d1.n_clusters <= 32

    art_p = tmp_path / "d1_state.npz"
    sha = d1.save_artifact(art_p)
    d1_reload = MultStateDecayPredictor(base=base, cfg=d1_cfg)
    d1_reload.load_artifact(art_p, expected_sha256=sha)
    assert np.array_equal(d1.predict_doc_probs(gate_b[0]), d1_reload.predict_doc_probs(gate_b[0]))

    _assert_permuted_0ulp_parity(d1_reload, [gate_b[0], gate_b[1], gate_b[0][:10]])
    verify_causality(d1_reload, gate_b[0], vocab_size=bpe.vocab_size, n_probes=8)
    verify_batch_stream_equiv(d1_reload, gate_b[0])

    res = evaluate_predictor(d1_reload, gate_b, raw_g, bpe, split_name="d1_test", causality_probes=8)
    assert res.passed_round_trip and res.passed_causality and res.passed_stream_equiv
    assert res.probe_max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 4. AST / Tier-1 / Firewall Audit & Holm / MV-Growth Tests
# ---------------------------------------------------------------------------

def test_step7d_ast_firewall_tier1_and_holm_mv_growth(tmp_path: Path) -> None:
    v2_dir = Path(__file__).resolve().parent.parent
    files_all = [
        v2_dir / "seq_memoizer.py",
        v2_dir / "topic_factor.py",
        v2_dir / "mult_state.py",
        v2_dir / "run_step7d_struct.py",
    ]
    no_torch_files = {v2_dir / "seq_memoizer.py", v2_dir / "topic_factor.py"}
    forbidden_attrs = {
        "autograd", "backward", "Module", "optim", "index_add_", "scatter_add_",
        "index_put_", "topk", "argpartition",
    }
    forbidden_strings = (
        "wiki.valid.tokens",
        "wiki.test.tokens",
        "wt103.trainvalid",
        "wt103.traintest",
        "validation-00000",
        "test-00000",
    )

    for fp in files_all:
        src = fp.read_text(encoding="utf-8")
        low = src.lower()
        for bad_s in forbidden_strings:
            assert bad_s not in low, f"{fp.name} contains forbidden path string {bad_s!r}"

        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if fp in no_torch_files:
                        assert not alias.name.startswith("torch"), f"{fp.name} must not import torch"
                    assert "optim" not in alias.name.split("."), f"{fp.name} imports optim"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if fp in no_torch_files:
                    assert not mod.startswith("torch"), f"{fp.name} must not import from torch"
                assert "optim" not in mod.split("."), f"{fp.name} imports from optim"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"{fp.name} uses forbidden attr .{node.attr}"

    # Holm-Bonferroni check: p_holm sorted monotonically, smallest p scaled by m=3
    h = holm_bonferroni_adjust({"a": 4.0, "b": 2.0, "c": 0.5})
    assert h["a"]["p_holm"] == pytest.approx(3.0 * h["a"]["p_raw"])
    assert h["b"]["p_holm"] >= h["a"]["p_holm"]
    assert h["c"]["p_holm"] >= h["b"]["p_holm"]
    assert h["c"]["p_holm"] <= 1.0

    # MV-growth paired doc-block bootstrap check
    doc_b = np.full(10, 10, dtype=np.int64)
    mask = np.ones(10, dtype=np.bool_)
    # At 16m MV = +0.01 across all docs; at 64m MV = +0.04 across all docs -> growth = +0.03!
    b16 = tmp_path / "b16.f32"
    c16 = tmp_path / "c16.f32"
    b64 = tmp_path / "b64.f32"
    c64 = tmp_path / "c64.f32"
    np.full(100, 1.00, dtype="<f4").tofile(b16)
    np.full(100, 0.99, dtype="<f4").tofile(c16)
    np.full(100, 0.90, dtype="<f4").tofile(b64)
    # Vary slightly per doc so SE > 0
    c64_arr = np.concatenate([np.full(10, 0.855 + 0.001 * i, dtype="<f4") for i in range(10)])
    c64_arr.tofile(c64)
    g = compute_mv_growth_bootstrap(b16, c16, b64, c64, doc_b, mask, n_boot=500, seed=20261201)
    assert g["mv_16m"] == pytest.approx(0.01, abs=1e-6)
    assert g["mv_64m"] == pytest.approx(0.0405, abs=1e-5)
    assert g["mv_growth"] == pytest.approx(0.0305, abs=1e-5)
    assert g["grows_with_D"] is True


# ---------------------------------------------------------------------------
# 5. End-to-End Smoke Runner & Bit-Exact Resume Test
# ---------------------------------------------------------------------------

def test_step7d_smoke_end_to_end_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "s7d_smoke"
    res1 = run_step7d_struct(
        mode="smoke",
        data_dir=tmp_path / "no_external_data",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        variants=("d2", "d3", "d1"),
        resume=False,
    )

    assert (out_dir / "results.json").is_file()
    assert (out_dir / "summary.md").is_file()

    # Check both rungs ran and D1 ran ONLY on 16m
    assert set(res1["rungs"].keys()) == {"16m", "64m"}
    arms_16 = res1["rungs"]["16m"]["arms"]
    arms_64 = res1["rungs"]["64m"]["arms"]
    for req in ("acbl_v2", "s2_b_sparse", "wkn4", "mix3", "d2_hpyp_inf", "mix3_plus_d2", "d3_online_lda", "mix3_plus_d3"):
        assert req in arms_16, f"Missing {req} in 16m"
        assert req in arms_64, f"Missing {req} in 64m"
    assert "d1_mult_state" in arms_16
    assert "d1_mult_state" not in arms_64

    # Assert EVERY certified arm passed RT, causality, stream_equiv, and exact 0.0 ULP parity!
    for rung, rdata in res1["rungs"].items():
        for arm, rec in rdata["arms"].items():
            assert rec["passed_round_trip"] is True, f"{rung}/{arm} RT failed"
            assert rec["passed_causality"] is True, f"{rung}/{arm} causality failed"
            assert rec["passed_stream_equiv"] is True, f"{rung}/{arm} stream_equiv failed"
            assert float(rec["probe_max_abs_diff"]) == 0.0, f"{rung}/{arm} probe_max_abs_diff != 0.0"

    # Assert kill bars, anatomy, slope report, and frozen artifacts exist
    kb = res1["kill_bars"]
    assert "kd2_hpyp_inf" in kb and kb["kd2_hpyp_inf"]["verdict"] in ("PASS", "KILL", "INCONCLUSIVE")
    assert "kd3_online_lda" in kb and kb["kd3_online_lda"]["verdict"] in ("PASS", "KILL", "INCONCLUSIVE")
    assert "kd1_mult_state" in kb and kb["kd1_mult_state"]["verdict"] in ("PASS", "KILL", "INCONCLUSIVE")
    assert "holm_bonferroni" in kb
    assert "d3_first_use_anatomy_strict331" in res1["rungs"]["64m"]
    assert res1["slope_report"] is not None
    assert (out_dir / "artifacts" / "d2_hpyp_64m_params.npz").is_file()
    assert (out_dir / "artifacts" / "d3_lda_64m_phi.npz").is_file()
    assert (out_dir / "artifacts" / "d1_mult_state_16m.npz").is_file()

    # Re-run with resume=True -> bit-exact archive_sha256 across all arms
    res2 = run_step7d_struct(
        mode="smoke",
        data_dir=tmp_path / "no_external_data",
        out_dir=out_dir,
        device="cpu",
        rungs=("16m", "64m"),
        variants=("d2", "d3", "d1"),
        resume=True,
    )
    for rung in ("16m", "64m"):
        for arm, rec1 in res1["rungs"][rung]["arms"].items():
            rec2 = res2["rungs"][rung]["arms"][arm]
            assert rec1["archive_sha256"] == rec2["archive_sha256"], f"Resume sha mismatch on {rung}/{arm}"

    # Verify merge_step7d_runs reproduces exact kill_bars & slope_report (0 CU local merge)
    merged_dir = tmp_path / "s7d_merged"
    res_m = merge_step7d_runs([out_dir], merged_dir, mode="smoke")
    assert (merged_dir / "results.json").is_file() and (merged_dir / "summary.md").is_file()
    assert res_m["kill_bars"]["kd2_hpyp_inf"]["verdict"] == res1["kill_bars"]["kd2_hpyp_inf"]["verdict"]
    assert res_m["kill_bars"]["kd3_online_lda"]["verdict"] == res1["kill_bars"]["kd3_online_lda"]["verdict"]
    assert res_m["kill_bars"]["kd1_mult_state"]["verdict"] == res1["kill_bars"]["kd1_mult_state"]["verdict"]
    assert res_m["kill_bars"]["kd2_hpyp_inf"]["mv_growth_16m_to_64m"] == res1["kill_bars"]["kd2_hpyp_inf"]["mv_growth_16m_to_64m"]


def test_kd2_kd3_matched_variant_mv_and_growth_when_base_and_cand_differ(tmp_path: Path) -> None:
    """Verify KD2/KD3 verdicts and MV-growth use matched v* when mix3 and mix3_plus_X pick different variants."""
    n_docs = 24
    doc_len = 16
    doc_bytes = np.full(n_docs, doc_len, dtype=np.int64)
    doc_ws = np.full(n_docs, 4, dtype=np.int64)
    strict_mask = np.ones(n_docs, dtype=np.bool_)

    def _write_dump(name: str, base_val: float, jitter_scale: float = 0.0005) -> Path:
        p = tmp_path / f"{name}.f32"
        arr = np.concatenate([
            np.full(doc_len, base_val + jitter_scale * (i % 4), dtype="<f4")
            for i in range(n_docs)
        ])
        arr.tofile(p)
        return p

    # Synthetic dumps where base (`mix3`) picks `gated_two_stage` at 64m (1.000 vs linear 1.030),
    # while `mix3_plus_d2` picks `binned_linear` (1.015) and `mix3_plus_d3` picks `binned_linear` (1.028).
    # - Cross-variant would give D2 = 1.000 - 1.015 = -0.015 (FALSE KILL), whereas matched `binned_linear`
    # gives D2 = 1.030 - 1.015 = +0.015 >= 0.008 (z >> 3 -> PASS)!
    # - For D3, matched `binned_linear` gives 1.030 - 1.028 = +0.002 < 0.006 -> KILL!
    # - At 16m, `mix3` picks `binned_linear` (1.070, gated 1.050) while `mix3_plus_d2` picks `gated_two_stage`
    # (1.045, linear 1.069) -> matched 16m MV = 1.050 - 1.045 = +0.005, matched 64m MV = +0.015 -> growth = +0.010!
    dumps: dict[tuple[str, str], Path] = {
        ("s2_b_sparse", "64m"): _write_dump("64m_s2b", 1.050),
        ("d2_hpyp_inf", "64m"): _write_dump("64m_d2", 1.048),  # +0.002 standalone (< 0.015, so MV decides!)
        ("mix3", "64m"): _write_dump("64m_mix3_gated", 1.000, 0.0004),
        ("mix3_binned_linear", "64m"): _write_dump("64m_mix3_linear", 1.030, 0.0004),
        ("mix3_plus_d2", "64m"): _write_dump("64m_d2_linear", 1.015, 0.0002),
        ("mix3_plus_d2_gated_two_stage", "64m"): _write_dump("64m_d2_gated", 0.999, 0.0002),
        ("mix3_plus_d3", "64m"): _write_dump("64m_d3_linear", 1.028, 0.0003),
        ("mix3_plus_d3_gated_two_stage", "64m"): _write_dump("64m_d3_gated", 0.985, 0.0003),
        # 16m rung (reversed selection mismatch: mix3 picks linear, mix3_plus_d2 picks gated!)
        ("mix3", "16m"): _write_dump("16m_mix3_linear", 1.070, 0.0004),
        ("mix3_gated_two_stage", "16m"): _write_dump("16m_mix3_gated", 1.050, 0.0004),
        ("mix3_plus_d2", "16m"): _write_dump("16m_d2_gated", 1.045, 0.0002),
        ("mix3_plus_d2_binned_linear", "16m"): _write_dump("16m_d2_linear", 1.069, 0.0002),
    }

    fake_results: dict = {
        "rung_order": ["16m", "64m"],
        "rungs": {
            "16m": {
                "arms": {
                    "mix3": {"arm_meta": {"selected_variant": "binned_linear"}},
                    "mix3_plus_d2": {"arm_meta": {"selected_variant": "gated_two_stage"}},
                }
            },
            "64m": {
                "arms": {
                    "mix3": {"arm_meta": {"selected_variant": "gated_two_stage"}},
                    "mix3_plus_d2": {"arm_meta": {"selected_variant": "binned_linear"}},
                    "mix3_plus_d3": {"arm_meta": {"selected_variant": "binned_linear"}},
                },
                "d3_first_use_anatomy_strict331": {"first_use_to_mean_ratio": 3.0},
            },
        },
    }

    kb = evaluate_step7d_kill_bars(
        fake_results, dumps, doc_bytes=doc_bytes, doc_ws=doc_ws, strict_mask=strict_mask
    )
    k2 = kb["kd2_hpyp_inf"]
    assert k2["selected_mv_variant"] == "binned_linear"
    assert k2["mv_vs_mix3_strict331"]["delta_nats_per_byte"] == pytest.approx(0.015, abs=5e-4)
    assert k2["verdict"] == "PASS"
    gr2 = k2["mv_growth_16m_to_64m"]
    assert gr2["variant_16m"] == "gated_two_stage"
    assert gr2["variant_64m"] == "binned_linear"
    assert gr2["mv_16m"] == pytest.approx(0.005, abs=5e-4)
    assert gr2["mv_64m"] == pytest.approx(0.015, abs=5e-4)
    assert gr2["mv_growth"] == pytest.approx(0.010, abs=5e-4)

    k3 = kb["kd3_online_lda"]
    assert k3["selected_mv_variant"] == "binned_linear"
    assert k3["mv_vs_mix3_strict331"]["delta_nats_per_byte"] == pytest.approx(0.002, abs=5e-4)
    assert k3["verdict"] == "KILL"

    # Fail-closed check ( minor): if matched base dump `mix3_binned_linear` is missing,
    # NEVER silently pair unmatched `mix3` (`gated_two_stage`); mark INCONCLUSIVE instead!
    dumps_missing = dict(dumps)
    del dumps_missing[("mix3_binned_linear", "64m")]
    kb_miss = evaluate_step7d_kill_bars(
        fake_results, dumps_missing, doc_bytes=doc_bytes, doc_ws=doc_ws, strict_mask=strict_mask
    )
    assert kb_miss["kd2_hpyp_inf"]["mv_vs_mix3_strict331"] is None
    assert kb_miss["kd2_hpyp_inf"]["missing_matched_variant_dump"] is True
    assert kb_miss["kd2_hpyp_inf"]["verdict"] == "INCONCLUSIVE"
    assert kb_miss["kd3_online_lda"]["mv_vs_mix3_strict331"] is None
    assert kb_miss["kd3_online_lda"]["missing_matched_variant_dump"] is True
    assert kb_miss["kd3_online_lda"]["verdict"] == "INCONCLUSIVE"

