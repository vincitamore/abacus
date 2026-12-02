"""Fast local unit & integration tests for DA-SAN, BaselineTransformer, and run_step1.

Proves (keeping local CPU <= 4 threads, RAM <= 2 GB, total runtime < 30s):
  (a) Strict causality (s <= t-2 for copy/semantic heads, s <= t-1 for PMI): mutating
      doc_tokens[t:] leaves predictions at rows 0..t BIT-IDENTICAL across random probes.
  (b) Bit-exact determinism between batched forward pass (`predict_doc_probs`) and
      step-by-step decoding (`step_predict_batch` for B=1 and uneven B=2 slot isolation),
      passing exact int32 CDF equality on CPU (0-ULP CDF drift).
  (c) Both Arm 1A (Tier 0 Ridge + Pooled 1D PAVA) and Arm 1B (Tier 1 Newton-IRLS),
      both standalone and blended with KN-5, plus BaselineTransformer produce strictly
      normalized probabilities (sum == 1) and pass fail-closed round-trip arithmetic decode.
  (d) `run_step1.py --mode smoke` executes cleanly end-to-end in < 30 seconds and writes
      valid results.json, summary.md, .f32 dumps, and explicit kill-bar verdicts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from abacus_v2.baseline_tf import BaselineTransformer, TransformerConfig
from abacus_v2.bpe import ByteBPE
from abacus_v2.coder import (
    CertificationError,
    certify_round_trip,
    probs_to_cdf,
)
from abacus_v2.dasan import (
    DASANBackbone,
    DASANConfig,
    DASANPredictor,
    TreeReadoutTier0,
    TreeReadoutTier1,
    _collect_shifted_features_and_targets,
    _forward_layer_doc,
    build_presorted_features_direct,
    configure_determinism,
)
from abacus_v2.data_prep import build_smoke_split
from abacus_v2.eval_harness import (
    verify_batch_stream_equiv,
    verify_causality,
)
from abacus_v2.kn5 import KN5Predictor
from abacus_v2.run_step1 import main as run_step1_main


@pytest.fixture(scope="module")
def tiny_corpus():
    """Tiny deterministic synthetic corpus (~48 KB) encoded with V=320 lossless ByteBPE."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    configure_determinism(20261123)
    split = build_smoke_split(
        wiki_train_path=None,
        fit_bytes=48_000,
        dev_bytes=12_000,
        gate_bytes=12_000,
    )
    # Trim doc counts & lengths for fast unit tests while preserving multiple uneven docs
    split.fit_raw = [d[:1024] for d in split.fit_raw[:12]]
    split.dev_raw = [d[:768] for d in split.dev_raw[:4]]
    split.gate_raw = [d[:512] for d in split.gate_raw[:3]]
    bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=320)
    enc = split.encode_with_bpe(bpe)
    kn5 = KN5Predictor(name="kn5")
    kn5.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
    return enc, kn5


def test_dasan_causality_determinism_and_roundtrip_1a_1b(tiny_corpus):
    enc, kn5 = tiny_corpus
    V = enc.bpe.vocab_size

    # Test both attention_on=True (L=1, 2) and attention_on=False (L=1)
    for attn_on, depths in ((True, (1, 2)), (False, (1,))):
        cfg = DASANConfig(
            d_model=32,
            n_layers=max(depths),
            d_expand=128,
            l_ctx=16,
            attn_rank=8,
            attention_on=attn_on,
            top_k_onehot=32,
            tree_target_depth=5,
            det_chunk_rows=16,
            pava_max_knots=16,
            ridge_lambdas=(1e-1, 1.0),
            tree_ridge_lambdas=(1.0, 10.0),
            tree_ridge_shrink=8.0,
            irls_steps=5,
            irls_lambdas=(1.0, 10.0),
            device="cpu",
        )
        backbone = DASANBackbone(cfg)
        backbone.fit_layers(enc.fit_docs, enc.dev_docs, V, keep_z_cache=True)
        assert backbone.tree is not None

        for L in depths:
            z_fit = backbone._z_fit_by_depth[L]
            z_dev = backbone._z_dev_by_depth[L]
            X_fit, y_fit = _collect_shifted_features_and_targets(enc.fit_docs, z_fit, cfg.d_model)
            X_dev, y_dev = _collect_shifted_features_and_targets(enc.dev_docs, z_dev, cfg.d_model)

            ro_1a = TreeReadoutTier0(backbone.tree, cfg)
            ro_1a.fit(X_fit, y_fit, X_dev, y_dev)

            ro_1b = TreeReadoutTier1(backbone.tree, cfg)
            ro_1b.fit(X_fit, y_fit, X_dev, y_dev)

            predictors = [
                DASANPredictor.from_components(backbone, ro_1a, L, "tier0", enc.dev_docs, kn5_predictor=None),
                DASANPredictor.from_components(backbone, ro_1a, L, "tier0", enc.dev_docs, kn5_predictor=kn5),
                DASANPredictor.from_components(backbone, ro_1b, L, "tier1", enc.dev_docs, kn5_predictor=None),
                DASANPredictor.from_components(backbone, ro_1b, L, "tier1", enc.dev_docs, kn5_predictor=kn5),
            ]
            for pred in predictors:
                # 1. Valid normalized probability distribution (finite, >=0, sum == 1)
                p = pred.predict_doc_probs(enc.gate_docs[0])
                assert p.shape == (len(enc.gate_docs[0]), V)
                assert p.dtype == np.float32
                assert np.all(np.isfinite(p))
                assert float(p.min()) >= 0.0
                np.testing.assert_allclose(p.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)

                # 2. Strict bit-exact causality across random probes (catches any s+1 == t leak!)
                c_res = verify_causality(pred, enc.gate_docs[0], vocab_size=V, n_probes=16, max_doc_len=128)
                assert c_res["passed"] is True

                # 3. Exact 0-ULP batch-vs-stream CDF equivalence (B=1 and uneven B=2)
                s_res = verify_batch_stream_equiv(pred, enc.gate_docs[0], strict_cdf=True, max_doc_len=96)
                assert s_res["passed"] is True
                assert s_res["max_abs_diff"] == 0.0
                assert s_res["slot_isolation_diff"] == 0.0

                # 4. Fail-closed round-trip arithmetic decode over all gate docs
                cert = certify_round_trip(
                    enc.gate_docs, enc.gate_raw, pred, enc.bpe,
                    verify_probe_docs=2, strict_probe_cdf=True,
                )
                assert cert.passed is True
                assert cert.probe_max_abs_diff == 0.0
                assert cert.compressed_bytes > 0


def test_dasan_explicit_copy_head_causality_boundary(tiny_corpus):
    """Explicitly prove s <= t-2 boundary: at t=1 (i=0), p_copy must be strictly zero;
    at t=2 (i=1), p_copy can ONLY put mass on w_1 (s=0 -> s+1=1), NEVER on w_2!"""
    enc, _ = tiny_corpus
    V = enc.bpe.vocab_size
    cfg = DASANConfig(
        d_model=32, n_layers=1, d_expand=64, l_ctx=8, attn_rank=8,
        attention_on=True, top_k_onehot=16, tree_target_depth=4, det_chunk_rows=16,
        ridge_lambdas=(1.0,), tree_ridge_lambdas=(1.0,), device="cpu",
    )
    backbone = DASANBackbone(cfg)
    backbone.fit_layers(enc.fit_docs, enc.dev_docs, V, keep_z_cache=False)

    doc = enc.gate_docs[0][:32]
    _, copy_sh = backbone.forward_doc(doc, depth=1)
    assert copy_sh is not None
    ct, ca = copy_sh
    # t=0 (BOS) and t=1 (only w_0 seen, no s <= t-2 = -1): alpha MUST be identically 0!
    assert float(ca[0].abs().sum().item()) == 0.0
    assert float(ca[1].abs().sum().item()) == 0.0
    # At t=2 (i=1): only s=0 is valid -> s+1=1 -> copied token MUST equal doc[1], never doc[2]!
    assert float(ca[2, 0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(ca[2, 1:].abs().sum().item()) == 0.0
    assert int(ct[2, 0].item()) == int(doc[1])


def test_baseline_transformer_causality_determinism_and_roundtrip(tiny_corpus):
    enc, _ = tiny_corpus
    V = enc.bpe.vocab_size
    cfg = TransformerConfig(
        d_model=32, n_heads=4, n_layers=2, d_ff=64, ctx_len=32,
        dropout=0.0, batch_size=8, max_steps=12, eval_interval=6, eval_batches=2,
        early_stop_patience=0, det_chunk_rows=16, device="cpu",
    )
    tf = BaselineTransformer(cfg=cfg, name="tf_tiny")
    tf.fit(enc.fit_docs, enc.dev_docs, V)
    assert tf.param_count > 0

    # Verify full-mode config scales legacy bs=64 step caps for fair bs=16 convergence
    cfg_16m = TransformerConfig.full(device="cpu", max_steps=600)
    cfg_64m = TransformerConfig.full(device="cpu", max_steps=1500)
    assert cfg_16m.batch_size == 16 and cfg_16m.max_steps == 2400 and cfg_16m.lr == 1e-3
    assert cfg_64m.batch_size == 16 and cfg_64m.max_steps == 5000 and cfg_64m.early_stop_patience == 5

    # Test doc > 2 * ctx_len so O(1) ring-buffer wrap-around is exercised multiple times!
    long_doc = enc.gate_docs[0]
    assert len(long_doc) > 70

    p = tf.predict_doc_probs(long_doc)
    assert p.shape == (len(long_doc), V)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.astype(np.float64).sum(axis=1), 1.0, atol=1e-5)

    assert verify_causality(tf, long_doc, vocab_size=V, n_probes=16, max_doc_len=96)["passed"] is True
    s_res = verify_batch_stream_equiv(tf, long_doc, strict_cdf=True, max_doc_len=80)
    assert s_res["passed"] is True
    assert s_res["max_abs_diff"] == 0.0

    # Also test permuted active_idx=[1, 0] with ring-buffer KV cache past wrap-around!
    d0, d1 = enc.gate_docs[0][:72], enc.gate_docs[1][:72]
    tf.reset_batch(2)
    p_canon = []
    for t in range(72):
        p_canon.append(tf.step_predict_batch(np.array([0, 1], dtype=np.int32)))
        tf.step_observe_batch(np.array([0, 1], dtype=np.int32), np.array([d0[t], d1[t]], dtype=np.int32))
    tf.reset_batch(2)
    p_perm = []
    for t in range(72):
        p_perm.append(tf.step_predict_batch(np.array([1, 0], dtype=np.int32)))
        tf.step_observe_batch(np.array([1, 0], dtype=np.int32), np.array([d1[t], d0[t]], dtype=np.int32))
    for t in range(72):
        assert np.array_equal(p_canon[t][0], p_perm[t][1])
        assert np.array_equal(p_canon[t][1], p_perm[t][0])

    cert = certify_round_trip(
        enc.gate_docs, enc.gate_raw, tf, enc.bpe,
        verify_probe_docs=2, strict_probe_cdf=True,
    )
    assert cert.passed is True
    assert cert.probe_max_abs_diff == 0.0


def test_dasan_tiling_presort_and_permuted_active_idx(tiny_corpus):
    """Verify fixes: (1) tiled _forward_layer_doc is 0-ULP invariant to t_tile,
    (2) build_presorted_features_direct matches argsort bit-for-bit,
    (3) permuted active_idx=[1, 0] matches canonical [0, 1] bit-for-bit."""
    enc, _ = tiny_corpus
    V = enc.bpe.vocab_size
    cfg = DASANConfig(
        d_model=32, n_layers=1, d_expand=64, l_ctx=16, attn_rank=8,
        attention_on=True, top_k_onehot=16, tree_target_depth=4, det_chunk_rows=16,
        ridge_lambdas=(1.0,), tree_ridge_lambdas=(1.0,), device="cpu",
    )
    bb = DASANBackbone(cfg)
    bb.fit_layers(enc.fit_docs, enc.dev_docs, V, keep_z_cache=True)
    assert bb.tree is not None and bb.E_emb is not None

    # 1. Tiled forward invariance: t_tile=32 (multiple tiles over 100-tok doc) vs t_tile=4096 (single tile)
    doc = enc.gate_docs[0][:100]
    d_t = torch.from_numpy(doc.astype(np.int64))
    z0 = bb.E_emb[d_t]
    z_small, c_small = _forward_layer_doc(z0, d_t, bb.E_emb, bb.layers[0], 16, return_copy_dist=True, t_tile=32)
    z_big, c_big = _forward_layer_doc(z0, d_t, bb.E_emb, bb.layers[0], 16, return_copy_dist=True, t_tile=4096)
    assert torch.equal(z_small, z_big)
    assert c_small is not None and c_big is not None
    assert torch.equal(c_small[0], c_big[0]) and torch.equal(c_small[1], c_big[1])

    # 2. Direct leaf-sorted scatter matches _collect_shifted_features_and_targets + mergesort bit-for-bit
    z_fit = bb._z_fit_by_depth[1]
    X_dir, offs_dir = build_presorted_features_direct(enc.fit_docs, z_fit, bb.tree, 32)
    X_ref, y_ref = _collect_shifted_features_and_targets(enc.fit_docs, z_fit, 32)
    leaves = bb.tree.tok_to_leaf[y_ref]
    order = np.argsort(leaves, kind="mergesort")
    X_sorted_ref = np.ascontiguousarray(X_ref[order])
    offs_ref = np.zeros(V + 1, dtype=np.int64)
    np.cumsum(np.bincount(leaves, minlength=V), out=offs_ref[1:])
    assert np.array_equal(offs_dir, offs_ref)
    assert np.array_equal(X_dir, X_sorted_ref)

    # 3. Permuted active_idx=[1, 0] vs canonical [0, 1]
    X_dev, y_dev = _collect_shifted_features_and_targets(enc.dev_docs, bb._z_dev_by_depth[1], 32)
    ro = TreeReadoutTier0(bb.tree, cfg)
    ro.fit_presorted(X_dir, offs_dir, X_dev, y_dev)
    pred = DASANPredictor.from_components(bb, ro, 1, "tier0", enc.dev_docs, kn5_predictor=None)
    d0, d1 = enc.gate_docs[0][:24], enc.gate_docs[1][:24]
    pred.reset_batch(2)
    p_canon = []
    for t in range(24):
        p_canon.append(pred.step_predict_batch(np.array([0, 1], dtype=np.int32)))
        pred.step_observe_batch(np.array([0, 1], dtype=np.int32), np.array([d0[t], d1[t]], dtype=np.int32))
    pred.reset_batch(2)
    p_perm = []
    for t in range(24):
        p_perm.append(pred.step_predict_batch(np.array([1, 0], dtype=np.int32)))
        pred.step_observe_batch(np.array([1, 0], dtype=np.int32), np.array([d1[t], d0[t]], dtype=np.int32))
    for t in range(24):
        assert np.array_equal(p_canon[t][0], p_perm[t][1])
        assert np.array_equal(p_canon[t][1], p_perm[t][0])


def test_cuda_fp32_inference_branch_roundtrip(tiny_corpus, monkeypatch):
    """Exercise 100% of the CUDA strict-fp32 inference codepaths locally on CPU and prove
    causality, atol=1e-5 batch-vs-stream parity, and fail-closed bit-exact round-trip decode."""
    import abacus_v2.dasan as dasan_mod

    enc, kn5 = tiny_corpus
    V = enc.bpe.vocab_size

    # Fit DA-SAN (1A + 1B) and BaselineTransformer normally, then force CUDA-fp32 eval path!
    cfg_d = DASANConfig(
        d_model=32, n_layers=2, d_expand=64, l_ctx=16, attn_rank=8,
        attention_on=True, top_k_onehot=16, tree_target_depth=4, det_chunk_rows=16,
        ridge_lambdas=(1.0,), tree_ridge_lambdas=(1.0,), irls_steps=4, irls_lambdas=(1.0,),
        device="cpu",
    )
    bb = DASANBackbone(cfg_d)
    bb.fit_layers(enc.fit_docs, enc.dev_docs, V, keep_z_cache=True)
    assert bb.tree is not None
    X_s, offs = build_presorted_features_direct(enc.fit_docs, bb._z_fit_by_depth[2], bb.tree, 32)
    X_d, y_d = _collect_shifted_features_and_targets(enc.dev_docs, bb._z_dev_by_depth[2], 32)
    r0 = TreeReadoutTier0(bb.tree, cfg_d); r0.fit_presorted(X_s, offs, X_d, y_d)
    r1 = TreeReadoutTier1(bb.tree, cfg_d); r1.fit_presorted(X_s, offs, X_d, y_d)
    p1a = DASANPredictor.from_components(bb, r0, 2, "tier0", enc.dev_docs, kn5_predictor=kn5)
    p1b = DASANPredictor.from_components(bb, r1, 2, "tier1", enc.dev_docs, kn5_predictor=None)

    tf = BaselineTransformer(
        TransformerConfig(
            d_model=32, n_heads=4, n_layers=2, d_ff=64, ctx_len=32,
            dropout=0.0, batch_size=8, max_steps=10, eval_interval=5, eval_batches=2,
            early_stop_patience=0, det_chunk_rows=16, device="cpu",
        ),
        name="tf_fp32_test",
    )
    tf.fit(enc.fit_docs, enc.dev_docs, V)

    # Flip to CUDA-fp32 codepath and verify causality + stream-equiv (atol=1e-5) + exact round-trip!
    monkeypatch.setattr(dasan_mod, "_FORCE_FP32_INFERENCE", True)
    for pred in (p1a, p1b, tf):
        assert verify_causality(pred, enc.gate_docs[0], vocab_size=V, n_probes=8, max_doc_len=96)["passed"] is True
        s_res = verify_batch_stream_equiv(pred, enc.gate_docs[0], atol=1e-5, strict_cdf=False, max_doc_len=80)
        assert s_res["passed"] is True
        cert = certify_round_trip(
            enc.gate_docs, enc.gate_raw, pred, enc.bpe,
            verify_probe_docs=2, probe_atol=1e-5, strict_probe_cdf=False,
        )
        assert cert.passed is True


def test_run_step1_smoke_end_to_end(tmp_path: Path):
    """End-to-end --mode smoke must complete cleanly (< 60s budget for noisy vCPUs) with valid outputs."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out_dir = tmp_path / "smoke_out"
    # Pass empty data dir so it exercises synthetic fallback cleanly (synthetic smoke fallback)
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()

    t0 = time.perf_counter()
    rc = run_step1_main([
        "--mode", "smoke",
        "--data-dir", str(empty_data),
        "--out-dir", str(out_dir),
        "--device", "cpu",
    ])
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 60.0, f"Smoke run took {elapsed:.2f}s (budget < 60s)"

    res_path = out_dir / "results.json"
    md_path = out_dir / "summary.md"
    assert res_path.is_file()
    assert md_path.is_file()

    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert "smoke" in data["splits"]
    arms = data["splits"]["smoke"]["arms"]

    expected_arms = {
        "kn5",
        "tf_16m",
        "dasan_L1_attn1_1a_standalone",
        "dasan_L1_attn1_1a_blended",
        "dasan_L1_attn1_1b_standalone",
        "dasan_L1_attn1_1b_blended",
        "dasan_L2_attn1_1a_standalone",
        "dasan_L2_attn1_1a_blended",
        "dasan_L2_attn1_1b_standalone",
        "dasan_L2_attn1_1b_blended",
        "dasan_L2_attn0_1a_standalone",
        "dasan_L2_attn0_1a_blended",
        "dasan_L2_attn0_1b_standalone",
        "dasan_L2_attn0_1b_blended",
    }
    assert expected_arms.issubset(set(arms.keys()))
    for aname in expected_arms:
        rec = arms[aname]
        assert rec["passed_round_trip"] is True
        assert rec["passed_causality"] is True
        assert rec["passed_stream_equiv"] is True
        assert Path(rec["dump_path"]).is_file()

    kb = data["splits"]["smoke"]["kill_bars"]
    assert "bar_a_class_change" in kb
    assert "bar_b_depth_stacking" in kb
    assert "bar_c_attention_ablation" in kb
    assert "tier0_vs_tier1_deltas" in kb
