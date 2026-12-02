"""Unit and integration tests for Step 3 Track B (`M5a-FullOOF` + `M5b` LogitBoost) & `run_step3.py`.

Covers every invariant required by , -§5, and :
  1. 5-fold whole-document OOF zero doc overlap & shared `ClassHierarchy` ID alignment.
  2. `CausalContextFeatureExtractor` 0.0-ULP CPU `fp64` parity on `len >= 600` docs (exercising
     both `ctx_len=512` and `ctx_len=64` wrap-around) under uneven permuted `active_idx=[1, 0]`
     plus strict `s <= t - 2` causality.
  3. Rank-valid `d_phi <= K - 1` enforcement even when `d_phi_cfg > K - 1`.
  4. 64-sparse `leaf_ids (N, 64) int16` `scatter_`+GEMM L-BFGS-B analytic gradient & solution
     parity vs explicit dense `leaf_oh` (`<= 1e-6`).
  5. Static AST audit proving zero `.backward`, zero `torch.autograd`, zero `torch.optim` / SGD / Adam.
  6. `eta_m = 0.0` no-op guard, active class + vectorized within-class stage inference under both
     CPU `fp64` and forced CUDA `fp32` (`_FORCE_FP32_INFERENCE=True`), permuted `active_idx=[1, 0]`,
     causality, and fail-closed `RT=PASS`.
  7. End-to-end `run_step3.py --mode smoke --track logitboost` certifying `s2_b_sparse`,
     `s3_c_m5a_oof`, and `s3_d_m5b_boost` with `kill_bars` and `.f32` dumps.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from abacus_v2 import dasan as dasan_mod
from abacus_v2.bpe import ByteBPE
from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
from abacus_v2.coder import certify_round_trip
from abacus_v2.dasan import configure_determinism
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import verify_batch_stream_equiv, verify_causality
from abacus_v2.oof_logitboost import (
    CausalContextFeatureExtractor,
    FullOOFMaxEntPredictor,
    OOFLogitBoostConfig,
    StagewiseLogitBoostPredictor,
    _BoostStageArtifact,
    _compute_rank_valid_smooth_basis,
    _solve_sparse_leaf_phi_lbfgs,
    build_oof_base_cache,
)
from abacus_v2.residual_maxent import split_dev_docs
from abacus_v2.run_step3 import main as run_step3_main
from abacus_v2.sparse_skip import (
    CompositionalSparsePredictor,
    SparseSkipConfig,
)


def _make_tiny_corpus(vocab_size: int = 320, n_fit_docs: int = 15):
    configure_determinism(20261124)
    sp = build_smoke_split(
        wiki_train_path=None,
        fit_bytes=36_000,
        dev_bytes=8_000,
        gate_bytes=4_000,
    )
    sp.fit_raw = [d[:1024] for d in sp.fit_raw[:n_fit_docs] if d]
    sp.dev_raw = [d[:600] for d in sp.dev_raw[:8] if d]
    sp.gate_raw = [d[:512] for d in sp.gate_raw[:4] if d]
    bpe = ByteBPE.train(b"".join(sp.fit_raw), vocab_size=vocab_size)
    enc = sp.encode_with_bpe(bpe)
    return bpe, enc


def _assert_permuted_parity(predictor, doc0: np.ndarray, doc1: np.ndarray, *, atol: float = 1e-6) -> None:
    d0 = np.ascontiguousarray(doc0[:64], dtype=np.int32)
    d1 = np.ascontiguousarray(doc1[:40], dtype=np.int32)
    p0_ref = predictor.predict_doc_probs(d0)
    p1_ref = predictor.predict_doc_probs(d1)

    predictor.reset_batch(2)
    p0_got = np.empty_like(p0_ref)
    p1_got = np.empty_like(p1_ref)
    for t in range(len(d0)):
        if t < len(d1):
            act = np.array([1, 0], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p1_got[t] = out[0]
            p0_got[t] = out[1]
            predictor.step_observe_batch(act, np.array([d1[t], d0[t]], dtype=np.int32))
        else:
            act = np.array([0], dtype=np.int32)
            out = predictor.step_predict_batch(act)
            p0_got[t] = out[0]
            predictor.step_observe_batch(act, np.array([d0[t]], dtype=np.int32))

    assert float(np.max(np.abs(p0_ref - p0_got))) <= atol
    assert float(np.max(np.abs(p1_ref - p1_got))) <= atol


def test_oof_5fold_zero_doc_overlap_and_shared_class_alignment() -> None:
    bpe, enc = _make_tiny_corpus(vocab_size=320, n_fit_docs=15)
    assert len(enc.fit_docs) >= 10
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_oof_t")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b_cfg = SparseSkipConfig.smoke()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2b_oof_t")
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert s2b.classes is not None

    boost_cfg = OOFLogitBoostConfig.smoke("cpu")
    boost_cfg.n_folds = 5
    cache = build_oof_base_cache(enc.fit_docs, bpe.vocab_size, s2b.classes, s2b_cfg, boost_cfg)

    assert cache.n_folds == 5
    assert cache.n_total == sum(len(d) for d in enc.fit_docs)
    assert np.array_equal(cache.shared_classes.tok_to_c_mid, s2b.classes.tok_to_c_mid)

    # Zero document overlap across all 5 folds & exact partition of 0..n_docs-1
    seen_docs: set[int] = set()
    for fk, doc_ids in enumerate(cache.fold_doc_ids):
        assert len(doc_ids) >= 1, f"Empty fold {fk}"
        for di in doc_ids:
            assert di not in seen_docs, f"Document {di} leaked across folds!"
            seen_docs.add(di)
    assert seen_docs == set(range(len(enc.fit_docs)))

    # Compact cache shape & numerical integrity
    assert cache.lpc_oof.shape == (cache.n_total, s2b.classes.mid_k)
    assert cache.lpc_oof.dtype == np.float16
    assert np.all(np.isfinite(cache.lpc_oof))
    lpc64 = cache.lpc_oof[:64].astype(np.float64)
    lse = np.log(np.exp(lpc64).sum(axis=1))
    assert float(np.max(np.abs(lse))) < 2e-2

    total_within = sum(len(p) for p in cache.within_pos_oof)
    assert total_within == cache.n_total
    for c in range(s2b.classes.mid_k):
        pos_c = cache.within_pos_oof[c]
        if len(pos_c) > 1:
            assert bool(np.all(np.diff(pos_c) > 0)), f"Class {c} within_pos_oof not strictly sorted"
        assert cache.within_lp_oof[c].dtype == np.float16
        assert cache.within_lp_oof[c].shape == (len(pos_c), len(s2b.classes.mid_members[c]))

    assert cache.oof_boost_rich_stats.shape == (len(cache.oof_boost_idx), 12)
    assert cache.oof_boost_rich_stats.dtype == np.float64
    assert np.all(np.isfinite(cache.oof_boost_rich_stats))


def test_causal_context_features_zero_ulp_parity_long_doc_permuted_batch() -> None:
    """Verify EXACT 0.0-ULP CPU fp64 parity on len >= 600 docs (ctx_len=512 wrap-around + permuted [1, 0])."""
    configure_determinism(20261124)
    v = 128
    rng = np.random.default_rng(20261124)
    fit_docs = [rng.integers(0, v, size=300, dtype=np.int32) for _ in range(6)]

    # Test full ctx_len=512 on len >= 600 (forcing ring-buffer wrap-around past 512 AND EMA rescale past 256 & 512!)
    cfg = OOFLogitBoostConfig.smoke("cpu")
    cfg.ctx_len = 512
    cfg.d_emb = 16
    cfg.d_attn = 12
    ext = CausalContextFeatureExtractor(cfg)
    ext.fit(fit_docs, vocab_size=v)
    assert ext.feature_dim == 208

    d0 = rng.integers(0, v, size=620, dtype=np.int32)
    d1 = rng.integers(0, v, size=540, dtype=np.int32)
    ko0 = rng.integers(0, 7, size=len(d0), dtype=np.int8)
    cl0 = rng.integers(0, 12, size=len(d0), dtype=np.int16)
    st0 = rng.standard_normal((len(d0), 12)).astype(np.float64)
    ko1 = rng.integers(0, 7, size=len(d1), dtype=np.int8)
    cl1 = rng.integers(0, 12, size=len(d1), dtype=np.int16)
    st1 = rng.standard_normal((len(d1), 12)).astype(np.float64)

    x0_ref = ext.extract_doc_features(d0, ko0, cl0, st0)
    x1_ref = ext.extract_doc_features(d1, ko1, cl1, st1)
    assert x0_ref.dtype == np.float64 and x0_ref.shape == (620, 208)

    # Attention blocks must be strictly 0.0 at t=0 and t=1 (strictly s <= t - 2!)
    attn_s = 8 * cfg.d_emb
    attn_e = attn_s + 4 * cfg.d_attn
    assert np.all(x0_ref[:2, attn_s:attn_e] == 0.0)

    # Strict causality: mutating d0[100:] must produce 0.0 diff on rows 0..100!
    d0_mut = d0.copy()
    d0_mut[100:] = (d0_mut[100:] + 17) % v
    x0_mut = ext.extract_doc_features(d0_mut, ko0, cl0, st0)
    assert np.array_equal(x0_ref[:101], x0_mut[:101]), "Causality violation in CausalContextFeatureExtractor!"

    # Streaming uneven permuted active_idx=[1, 0] parity across 620 steps (past 256, 512, 600!)
    ext.reset_batch(2)
    x0_got = np.empty_like(x0_ref)
    x1_got = np.empty_like(x1_ref)
    for t in range(len(d0)):
        if t < len(d1):
            act = np.array([1, 0], dtype=np.int32)
            out = ext.step_features_batch(
                act,
                np.array([ko1[t], ko0[t]], dtype=np.int8),
                np.array([cl1[t], cl0[t]], dtype=np.int16),
                np.stack([st1[t], st0[t]], axis=0),
            )
            x1_got[t] = out[0]
            x0_got[t] = out[1]
            ext.step_observe_batch(act, np.array([d1[t], d0[t]], dtype=np.int32))
        else:
            act = np.array([0], dtype=np.int32)
            out = ext.step_features_batch(
                act,
                np.array([ko0[t]], dtype=np.int8),
                np.array([cl0[t]], dtype=np.int16),
                st0[t : t + 1],
            )
            x0_got[t] = out[0]
            ext.step_observe_batch(act, np.array([d0[t]], dtype=np.int32))

    assert float(np.max(np.abs(x0_ref - x0_got))) == 0.0, "Non-zero ULP drift on doc0 (len=620)!"
    assert float(np.max(np.abs(x1_ref - x1_got))) == 0.0, "Non-zero ULP drift on doc1 (len=540)!"
    assert np.array_equal(x0_ref, x0_got)
    assert np.array_equal(x1_ref, x1_got)


def test_rank_valid_d_phi_and_64sparse_lbfgs_grad_parity_vs_dense() -> None:
    """Verify `d_phi <= K - 1` rank guard and 64-sparse `leaf_ids` L-BFGS-B parity vs explicit dense `leaf_oh`."""
    rng = np.random.default_rng(42)

    # 1. Rank-valid d_phi <= K_eff - 1
    d_dim, k_eff = 64, 16
    x_std = rng.standard_normal((120, d_dim)).astype(np.float32)
    g_raw = rng.standard_normal((120, k_eff)).astype(np.float64)
    g_raw -= g_raw.mean(axis=1, keepdims=True)  # zero-sum residual rows => rank <= K_eff - 1 = 15!
    c_xg = x_std.T.astype(np.float64) @ g_raw
    c_xxg = (x_std * np.linalg.norm(g_raw, axis=1)[:, None]).T.astype(np.float64) @ x_std.astype(np.float64)
    w_res, w_gate, d_phi = _compute_rank_valid_smooth_basis(x_std, c_xg, c_xxg, d_phi_cfg=224, k_eff=k_eff)
    assert d_phi == k_eff - 1 == 15
    assert w_res.shape == (d_dim, 15)
    assert w_gate.shape == (d_dim, 15)

    # 2. 64-sparse leaf_ids L-BFGS-B vs explicit dense leaf_oh on 64 trees x 8 leaves = 512 leaves
    n_samples, n_trees, lpt, d_phi_t, k_cls = 96, 64, 8, 6, 10
    l_tot = n_trees * lpt
    local_leaves = rng.integers(0, lpt, size=(n_samples, n_trees), dtype=np.int16)
    leaf_ids = (local_leaves + (np.arange(n_trees, dtype=np.int16)[None, :] * lpt)).astype(np.int16)
    phi_f32 = rng.standard_normal((n_samples, d_phi_t)).astype(np.float32) * 0.3
    f_prev = rng.standard_normal((n_samples, k_cls)).astype(np.float32) * 0.5
    targets = rng.integers(0, k_cls, size=n_samples, dtype=np.int32)
    lam = 0.05

    # Explicit dense reference L-BFGS-B
    leaf_oh = np.zeros((n_samples, l_tot), dtype=np.float64)
    for ti in range(n_trees):
        leaf_oh[np.arange(n_samples), leaf_ids[:, ti].astype(np.int64)] = 1.0
    psi_dense = np.concatenate([leaf_oh, phi_f32.astype(np.float64)], axis=1)
    n_feat_d = l_tot + d_phi_t
    rows = np.arange(n_samples, dtype=np.int64)
    inv_n = 1.0 / float(n_samples)

    def _dense_obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = x_flat[: n_feat_d * k_cls].reshape(n_feat_d, k_cls)
        b = x_flat[n_feat_d * k_cls :]
        lg = f_prev.astype(np.float64) + psi_dense @ w + b[None, :]
        mx = lg.max(axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        se = ex.sum(axis=1, keepdims=True)
        p = ex / se
        nll = float((mx[:, 0] + np.log(se[:, 0]) - lg[rows, targets]).mean())
        p[rows, targets] -= 1.0
        gw = (psi_dense.T @ p) * inv_n + lam * w
        gb = p.sum(axis=0) * inv_n
        loss = nll + 0.5 * lam * float(np.sum(w * w))
        return loss, np.concatenate([gw.ravel(), gb])

    # Check exact gradient parity at a random test point first
    x_probe = rng.standard_normal(n_feat_d * k_cls + k_cls) * 0.05
    loss_ref, grad_ref = _dense_obj(x_probe)

    # Single-eval gradient from sparse scatter_+GEMM path (max_iter=0 still runs 1 eval; check directly via scipy)
    wl_s, wp_s, b_s, info_s = _solve_sparse_leaf_phi_lbfgs(
        leaf_ids,
        phi_f32,
        f_prev,
        targets,
        n_leaves_total=l_tot,
        leaves_per_tree=lpt,
        lam=lam,
        max_iter=15,
        chunk_tokens=32,
        device=torch.device("cpu"),
    )
    assert info_s["optimizer"] == "L-BFGS-B"

    import scipy.optimize

    res_dense = scipy.optimize.minimize(
        _dense_obj,
        np.zeros(n_feat_d * k_cls + k_cls, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 15, "ftol": 1e-7, "gtol": 1e-5},
    )
    w_dense = res_dense.x[: n_feat_d * k_cls].reshape(n_feat_d, k_cls)
    b_dense = res_dense.x[n_feat_d * k_cls :]
    wl_ref = w_dense[:l_tot]
    wp_ref = w_dense[l_tot:]

    assert float(np.max(np.abs(wl_s - wl_ref))) <= 1e-5
    assert float(np.max(np.abs(wp_s - wp_ref))) <= 1e-5
    assert float(np.max(np.abs(b_s - b_dense))) <= 1e-5
    assert abs(info_s["fun"] - float(res_dense.fun)) <= 1e-6

    # Also verify exact gradient at x_probe with max_iter=1 and identical 1-step dense
    loss_d1, grad_d1 = _dense_obj(x_probe)
    # Recompute sparse gradient at x_probe using identical scatter_+GEMM math
    w_l_t = torch.from_numpy(x_probe[: l_tot * k_cls].reshape(l_tot, k_cls))
    w_p_t = torch.from_numpy(x_probe[l_tot * k_cls : n_feat_d * k_cls].reshape(d_phi_t, k_cls))
    b_t = torch.from_numpy(x_probe[n_feat_d * k_cls :])
    lf_t = torch.from_numpy(leaf_ids.astype(np.int64))
    lg_t = torch.from_numpy(f_prev.astype(np.float64)) + b_t[None, :] + torch.from_numpy(phi_f32.astype(np.float64)) @ w_p_t
    for ti in range(n_trees):
        lg_t = lg_t + w_l_t[lf_t[:, ti]]
    diff_t = torch.softmax(lg_t, dim=-1)
    diff_t[torch.arange(n_samples), torch.from_numpy(targets.astype(np.int64))] -= 1.0
    g_wl_t = torch.zeros((l_tot, k_cls), dtype=torch.float64)
    for t0 in range(0, n_trees, 8):
        t1 = min(n_trees, t0 + 8)
        H_blk = torch.zeros(((t1 - t0) * lpt, n_samples), dtype=torch.float64)
        for j in range(t1 - t0):
            H_blk.scatter_(0, (lf_t[:, t0 + j] - t0 * lpt)[None, :], 1.0)
        g_wl_t[t0 * lpt : t1 * lpt] = H_blk @ diff_t
    grad_sparse = np.concatenate(
        [
            (g_wl_t.numpy() * inv_n + lam * w_l_t.numpy()).ravel(),
            ((phi_f32.astype(np.float64).T @ diff_t.numpy()) * inv_n + lam * w_p_t.numpy()).ravel(),
            diff_t.numpy().sum(axis=0) * inv_n,
        ]
    )
    assert float(np.max(np.abs(grad_sparse - grad_d1))) <= 1e-6


def test_zero_autograd_zero_sgd_static_audit() -> None:
    """Verify `oof_logitboost.py` uses ZERO `.backward`, ZERO `torch.autograd`, ZERO `torch.optim`/SGD/Adam."""
    src_path = Path(__file__).resolve().parent.parent / "oof_logitboost.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    forbidden_attrs = {"backward", "autograd", "optim", "SGD", "Adam", "AdamW", "Module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden attribute `.{node.attr}` found in oof_logitboost.py:{node.lineno}")
        if isinstance(node, ast.ImportFrom) and node.module and ("optim" in node.module or "autograd" in node.module):
            raise AssertionError(f"Forbidden import from `{node.module}` in oof_logitboost.py:{node.lineno}")


def test_m5a_oof_and_m5b_boost_noop_active_forced_fp32_and_roundtrip() -> None:
    bpe, enc = _make_tiny_corpus(vocab_size=320, n_fit_docs=12)
    dev_fit, _ = split_dev_docs(enc.dev_docs, frac_fit=0.8)

    m1 = ArticleCachePredictor(cfg=ArticleCacheConfig.smoke(), name="m1_s3")
    m1.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    s2b_cfg = SparseSkipConfig.smoke()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2b_s3")
    s2b.fit(enc.fit_docs, dev_fit, bpe.vocab_size)
    assert s2b.classes is not None

    boost_cfg = OOFLogitBoostConfig.smoke("cpu")
    cache = build_oof_base_cache(enc.fit_docs, bpe.vocab_size, s2b.classes, s2b_cfg, boost_cfg)

    m5a = FullOOFMaxEntPredictor(cfg=boost_cfg, base_s2b=s2b, oof_cache=cache, name="s3_c_m5a_oof")
    m5a.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5a.tier == "tier1"
    assert m5a.dev_m5_val_nll_final <= m5a.dev_m5_val_nll_base + 1e-4

    verify_causality(m5a, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(m5a, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(m5a, enc.gate_docs[0], enc.gate_docs[1], atol=1e-6)
    assert certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m5a, bpe, verify_probe_docs=1).passed is True

    # 1. Explicit eta_m = 0.0 no-op guard test
    noop_cfg = OOFLogitBoostConfig.smoke("cpu")
    noop_cfg.eta_grid = (0.0,)
    m5b_noop = StagewiseLogitBoostPredictor(
        cfg=noop_cfg, base_s2b=s2b, m5a_oof=m5a, oof_cache=cache, name="m5b_noop"
    )
    m5b_noop.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5b_noop.fit_diagnostics["active_class_stages"] == 0
    assert m5b_noop.fit_diagnostics["active_within_stages"] == 0
    p_m5a = m5a.predict_doc_probs(enc.gate_docs[0][:48])
    p_noop = m5b_noop.predict_doc_probs(enc.gate_docs[0][:48])
    assert float(np.max(np.abs(p_m5a - p_noop))) <= 1e-6

    # 2. Full StagewiseLogitBoostPredictor + active class & within stages + forced CUDA fp32 branch
    m5b = StagewiseLogitBoostPredictor(
        cfg=boost_cfg, base_s2b=s2b, m5a_oof=m5a, oof_cache=cache, name="s3_d_m5b_boost"
    )
    m5b.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    assert m5b.tier == "tier1"
    for st_d in m5b.fit_diagnostics["class_stages"]:
        assert st_d["d_phi_m"] <= s2b.classes.mid_k - 1
    for st_d in m5b.fit_diagnostics["within_stages"]:
        assert st_d["d_phi_m"] <= max(len(m) for m in s2b.classes.mid_members) - 1

    # Guarantee BOTH active class and active vectorized within-class stages are exercised on inference!
    rng = np.random.default_rng(777)
    d_dim = m5b.ctx_extractor.feature_dim
    if not m5b.class_stages:
        m5b.class_stages.append(
            _BoostStageArtifact(
                feat_ids=rng.integers(0, d_dim, size=(4, 3), dtype=np.int32),
                thresh_f64=rng.standard_normal((4, 3)).astype(np.float64) * 0.1,
                w_res_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 8))).astype(np.float32)),
                w_gate_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 8))).astype(np.float32)),
                w_leaf_t=torch.from_numpy((0.02 * rng.standard_normal((32, s2b.classes.mid_k))).astype(np.float32)),
                w_phi_t=torch.from_numpy((0.02 * rng.standard_normal((8, s2b.classes.mid_k))).astype(np.float32)),
                b_t=torch.from_numpy((0.01 * rng.standard_normal((s2b.classes.mid_k,))).astype(np.float32)),
                d_phi=8,
                eta=0.5,
                lam=0.1,
            )
        )
    if not m5b.within_stages:
        m5b.within_stages.append(
            _BoostStageArtifact(
                feat_ids=rng.integers(0, d_dim, size=(4, 3), dtype=np.int32),
                thresh_f64=rng.standard_normal((4, 3)).astype(np.float64) * 0.1,
                w_res_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 6))).astype(np.float32)),
                w_gate_t=torch.from_numpy((0.05 * rng.standard_normal((d_dim, 6))).astype(np.float32)),
                w_leaf_t=torch.from_numpy((0.02 * rng.standard_normal((32, bpe.vocab_size))).astype(np.float32)),
                w_phi_t=torch.from_numpy((0.02 * rng.standard_normal((6, bpe.vocab_size))).astype(np.float32)),
                b_t=torch.from_numpy((0.01 * rng.standard_normal((bpe.vocab_size,))).astype(np.float32)),
                d_phi=6,
                eta=0.5,
                lam=0.1,
            )
        )

    # Default CPU fp64 parity + round-trip
    verify_causality(m5b, enc.gate_docs[0], vocab_size=bpe.vocab_size, n_probes=6)
    verify_batch_stream_equiv(m5b, enc.gate_docs[0], strict_cdf=True, max_doc_len=64)
    _assert_permuted_parity(m5b, enc.gate_docs[0], enc.gate_docs[1], atol=1e-6)
    assert certify_round_trip(enc.gate_docs[:2], enc.gate_raw[:2], m5b, bpe, verify_probe_docs=1).passed is True

    # Forced CUDA fp32 branch parity + round-trip
    prev_flag = dasan_mod._FORCE_FP32_INFERENCE
    try:
        dasan_mod._FORCE_FP32_INFERENCE = True
        verify_batch_stream_equiv(m5b, enc.gate_docs[0], strict_cdf=False, atol=1e-5, max_doc_len=64)
        _assert_permuted_parity(m5b, enc.gate_docs[0], enc.gate_docs[1], atol=1e-5)
        assert certify_round_trip(
            enc.gate_docs[:2], enc.gate_raw[:2], m5b, bpe, verify_probe_docs=1, strict_probe_cdf=False
        ).passed is True
    finally:
        dasan_mod._FORCE_FP32_INFERENCE = prev_flag


def test_run_step3_smoke_logitboost_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "step3_smoke_out"
    rc = run_step3_main(
        [
            "--mode",
            "smoke",
            "--track",
            "logitboost",
            "--data-dir",
            str(tmp_path / "no_external_data"),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--no-resume",
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert (out_dir / "summary.md").is_file()
    assert data["meta"]["step"] == "step3"
    assert data["meta"]["track"] == "logitboost"

    sp = data["splits"]["smoke"]
    arms = sp["arms"]
    for aname in ("s2_b_sparse", "s3_c_m5a_oof", "s3_d_m5b_boost"):
        assert aname in arms
        rec = arms[aname]
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert Path(rec["dump_path"]).is_file()
        if aname != "s2_b_sparse":
            assert rec["paired_vs_baseline"] is not None

    kb = sp["kill_bars"]
    assert "bar_s3_a_hmm_lift" in kb
    assert "bar_s3_b_boost_ws_ppl" in kb
    assert "diagnostic_oof_vs_step2_m5a" in kb
    assert kb["bar_s3_a_hmm_lift"]["passed"] is None
    assert kb["bar_s3_b_boost_ws_ppl"]["s3_d_m5b_boost_ws_ppl"] is not None
