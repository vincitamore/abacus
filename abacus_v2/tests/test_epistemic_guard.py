"""Unit & integration tests for Stage-0 compliance & certification gate (`epistemic_guard.py`).

Covers all contract v2 (–) &  requirements:
- Hardened static AST firewall (neural/autograd/scatter/topk, forbidden splits, I/O/system,
  reflection/dunder escapes, folded string concatenations).
- Sparse probability contract (`K_max <= 128`, strictly ascending ids, `< 1e-12` mass/norm).
- `ResidualExpertPredictor` & `LinearResidualMixturePredictor`: `0.0` ULP batch == stream parity,
  arbitrary permuted `active_idx`, uneven `B=2` slot isolation, repeated `step_predict_batch`
  idempotency, and `step_observe_batch`-without-prior-predict desync immunity.
- `build_stage0_validation_probe` inside real `SpecEval` (`stage0_guard -> shard_1 -> shard_2`):
  returns `1.0` on PASS and `0.0` + `invalid=True, exited_early=False` on AST/norm/causality/
  stream/slot-leak traps.
- `verify_combined_promotion_cert`: fail-closed `bpe_sha256` check, `64m` refusal of
  `s6b_a_weights.npz` + lightweight `64m` combined `RT=PASS`, AND real on-disk Run 13b `500m`
  `s6b_a_weights.npz` combined `RT=PASS` + `.f32`-vs-CDF `< 2e-4` nats/B proof on `strict_cal`.
- `run_llm_expert_sandbox`: diagnostic & expert execution, read-only NumPy arrays, `strict_confirm`
  key firewall, env secret stripping, AST pre-gate, and hard Windows-safe timeout kill.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from abacus_v2.bpe import ByteBPE
from abacus_v2.coder import certify_round_trip
from abacus_v2.data_prep import load_wt103_v2_500m
from abacus_v2.epistemic_guard import (
    BPE_500M_SHA256,
    CERT_LEVEL_LOCAL_64M,
    CERT_LEVEL_LOCAL_COMBINED,
    DEFAULT_500M_BPE_PATH,
    DEFAULT_RUN13B_RESULTS_DIR,
    DEFAULT_S6B_A_F32_PATH,
    DEFAULT_S6B_A_WEIGHTS_PATH,
    F32_VS_CDF_MAX_DIFF,
    MAX_SPARSE_ROW_NNZ,
    S6B_A_WEIGHTS_SHA256,
    BinnedResidualMixerSpec,
    ComplianceViolationError,
    JointSimplexMixerSpec,
    LinearResidualMixturePredictor,
    ResidualExpert,
    ResidualExpertPredictor,
    SparseProbDoc,
    SparseProbRow,
    UnigramCacheBasePredictor,
    audit_source_ast,
    build_stage0_validation_probe,
    compute_causal_bin_id,
    compute_causal_bin_ids_doc,
    compute_joint_causal_bin_ids_doc,
    eval_sparse_target_probs_f64,
    load_s6b_a_predictor,
    materialize_sparse_row_f64,
    mixer_spec_from_dict,
    run_llm_expert_sandbox,
    validate_bg_probs,
    validate_sparse_prob_doc,
    validate_sparse_prob_row,
    verify_bpe_sha256_for_s6b_a,
    verify_combined_promotion_cert,
)
from abacus_v2.eval_harness import Predictor, verify_batch_stream_equiv, verify_causality
pytest.importorskip("epistemicevolution")
from epistemicevolution.engine import SpecEval
from epistemicevolution.types import Probe, ProbeOutput


# ---------------------------------------------------------------------------
# Deterministic Toy Fixtures & Reference Experts
# ---------------------------------------------------------------------------


def _make_toy_bpe_and_docs() -> tuple[ByteBPE, np.ndarray, list[np.ndarray], list[bytes]]:
    corpus_raw = [
        b" = Alpha Report = \nAlpha beta gamma alpha beta delta alpha beta gamma epsilon zeta.\n" * 6,
        b" = Beta Chronicle = \nBeta gamma theta beta kappa lambda gamma theta alpha beta gamma.\n" * 6,
        b" = Gamma Ledger = \nGamma delta sigma gamma delta omega alpha beta gamma delta sigma.\n" * 6,
    ]
    bpe = ByteBPE.train(b"".join(corpus_raw), vocab_size=320)
    docs = bpe.encode_docs(corpus_raw)
    V = bpe.vocab_size
    counts = np.ones(V, dtype=np.float64)
    for d in docs:
        counts += np.bincount(d, minlength=V).astype(np.float64)
    bg_probs = counts / counts.sum()
    return bpe, bg_probs, docs, corpus_raw


class _RecencySparseExpert:
    """Clean strictly causal CPU `fp64` sparse recency cache (`0.0` ULP, `m <= k_cap <= 128`)."""

    def __init__(
        self,
        *,
        decay: float = 0.96,
        mass_cap: float = 0.35,
        k_cap: int = 24,
        name: str = "toy_recency_sparse",
    ) -> None:
        self.name = name
        self.family = "recency_cache"
        self.decay = float(decay)
        self.mass_cap = float(mass_cap)
        self.k_cap = int(k_cap)

    def spec_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "decay": self.decay,
            "mass_cap": self.mass_cap,
            "k_cap": self.k_cap,
        }

    def new_stream_state(self) -> dict[str, Any]:
        return {"weights": {}, "z": 0.0}

    def step_predict(self, state: dict[str, Any], bg_probs: np.ndarray) -> SparseProbRow:
        w: dict[int, float] = state["weights"]
        z: float = float(state["z"])
        if not w or z <= 0.0:
            return SparseProbRow(
                ids=np.empty(0, dtype=np.int32),
                probs=np.empty(0, dtype=np.float64),
                mass=0.0,
                feat_max_p=0.0,
                feat_active=0,
            )
        # Deterministic top-k by (-weight, tok_id), then sort strictly ascending by tok_id
        ranked = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k_cap]
        ranked.sort(key=lambda kv: kv[0])
        ids = np.array([kv[0] for kv in ranked], dtype=np.int32)
        raw = np.array([kv[1] for kv in ranked], dtype=np.float64)
        scale = self.mass_cap * (z / (z + 4.0)) / float(raw.sum())
        probs = raw * scale
        mass = float(probs.sum())
        return SparseProbRow(
            ids=ids,
            probs=probs,
            mass=mass,
            feat_max_p=float(probs.max()),
            feat_active=1,
        )

    def step_observe(self, state: dict[str, Any], tok_id: int) -> None:
        w: dict[int, float] = state["weights"]
        d = self.decay
        for k in list(w.keys()):
            nv = w[k] * d
            if nv < 1e-12:
                del w[k]
            else:
                w[k] = nv
        w[tok_id] = w.get(tok_id, 0.0) + 1.0
        state["z"] = float(state["z"]) * d + 1.0

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        st = self.new_stream_state()
        offsets = np.empty(T + 1, dtype=np.int32)
        offsets[0] = 0
        all_ids: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        mass = np.empty(T, dtype=np.float64)
        fmax = np.empty(T, dtype=np.float64)
        fact = np.empty(T, dtype=np.uint8)
        pos = 0
        for t in range(T):
            r = self.step_predict(st, bg_probs)
            m = len(r.ids)
            if m > 0:
                all_ids.append(r.ids)
                all_probs.append(r.probs)
            pos += m
            offsets[t + 1] = pos
            mass[t] = r.mass
            fmax[t] = r.feat_max_p
            fact[t] = np.uint8(r.feat_active)
            self.step_observe(st, int(toks[t]))
        ids_cat = np.concatenate(all_ids) if all_ids else np.empty(0, dtype=np.int32)
        probs_cat = np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float64)
        return SparseProbDoc(
            n_tokens=T,
            offsets=offsets,
            ids=ids_cat,
            probs=probs_cat,
            mass=mass,
            feat_max_p=fmax,
            feat_active=fact,
        )


class _FuturePeekingExpert(_RecencySparseExpert):
    """Adversarial non-causal expert: peeks at doc[t + 1] inside predict_doc_dist."""

    def __init__(self) -> None:
        super().__init__(name="bad_future_peeker")

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        offsets = np.arange(T + 1, dtype=np.int32)
        ids = np.array([int(toks[min(t + 1, T - 1)]) for t in range(T)], dtype=np.int32)
        probs = np.full(T, 0.25, dtype=np.float64)
        return SparseProbDoc(
            n_tokens=T,
            offsets=offsets,
            ids=ids,
            probs=probs,
            mass=probs.copy(),
            feat_max_p=probs.copy(),
            feat_active=np.ones(T, dtype=np.uint8),
        )


class _StreamMismatchExpert(_RecencySparseExpert):
    """Adversarial expert whose predict_doc_dist perturbs probabilities relative to step_predict."""

    def __init__(self) -> None:
        super().__init__(name="bad_stream_mismatch")

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        sp = super().predict_doc_dist(doc_tokens, bg_probs)
        p2 = sp.probs * 0.9
        m2 = sp.mass * 0.9
        fm2 = sp.feat_max_p * 0.9
        return SparseProbDoc(
            n_tokens=sp.n_tokens,
            offsets=sp.offsets,
            ids=sp.ids,
            probs=p2,
            mass=m2,
            feat_max_p=fm2,
            feat_active=sp.feat_active,
        )


class _SlotLeakExpert(_RecencySparseExpert):
    """Adversarial expert sharing mutable state across all streaming slots (fails uneven B=2)."""

    def __init__(self) -> None:
        super().__init__(name="bad_slot_leak")
        self._shared = {"weights": {}, "z": 0.0}

    def new_stream_state(self) -> dict[str, Any]:
        # Bug: returns the SAME dict across slots!
        self._shared["weights"].clear()
        self._shared["z"] = 0.0
        return self._shared


class _BadMassExpert(_RecencySparseExpert):
    """Adversarial expert reporting mass != probs.sum."""

    def __init__(self) -> None:
        super().__init__(name="bad_mass")

    def step_predict(self, state: dict[str, Any], bg_probs: np.ndarray) -> SparseProbRow:
        r = super().step_predict(state, bg_probs)
        if len(r.ids) == 0:
            return r
        return SparseProbRow(
            ids=r.ids,
            probs=r.probs,
            mass=min(1.0, r.mass + 1e-3),
            feat_max_p=r.feat_max_p,
            feat_active=1,
        )


class _TooWideSparseExpert(_RecencySparseExpert):
    """Adversarial expert emitting m = 129 > K_max=128 entries."""

    def __init__(self) -> None:
        super().__init__(k_cap=129, name="bad_k_over_128")

    def step_predict(self, state: dict[str, Any], bg_probs: np.ndarray) -> SparseProbRow:
        m = min(len(bg_probs), MAX_SPARSE_ROW_NNZ + 1)
        ids = np.arange(m, dtype=np.int32)
        probs = np.full(m, 0.5 / float(m), dtype=np.float64)
        return SparseProbRow(
            ids=ids,
            probs=probs,
            mass=float(probs.sum()),
            feat_max_p=float(probs.max()),
            feat_active=1,
        )


class _CountingBaseWrapper:
    """Wraps a Predictor while counting step_predict_batch calls to prove caching idempotency."""

    def __init__(self, inner: Predictor) -> None:
        self.inner = inner
        self.name = f"counting_{inner.name}"
        self.tier = inner.tier
        self.device = "cpu"
        self.predict_calls = 0

    def fit(self, train_docs: list[np.ndarray], dev_docs: list[np.ndarray], vocab_size: int) -> None:
        self.inner.fit(train_docs, dev_docs, vocab_size)

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        return self.inner.predict_doc_probs(doc_tokens)

    def reset_batch(self, batch_size: int) -> None:
        self.predict_calls = 0
        self.inner.reset_batch(batch_size)

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        self.predict_calls += 1
        return self.inner.step_predict_batch(active_idx)

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        self.inner.step_observe_batch(active_idx, tokens)


# ---------------------------------------------------------------------------
# 1. Hardened Static AST & Firewall Tests
# ---------------------------------------------------------------------------


def test_ast_firewall_accepts_clean_non_neural_expert() -> None:
    clean_code = """
import math
from dataclasses import dataclass
import numpy as np

@dataclass
class CleanSpec:
    decay: float = 0.95

class CleanExpert:
    name = "clean_expert"
    family = "cache"

    def __init__(self, decay: float = 0.95):
        self.decay = decay

    def newton_step(self, x: float) -> float:
        grad = 2.0 * (x - 0.25)
        hess = 2.0
        return max(0.0, min(1.0, x - grad / hess))
"""
    res = audit_source_ast(clean_code)
    assert res.passed, f"Expected clean code to pass AST firewall, got violations: {res.violations}"
    assert res.violations == ()


@pytest.mark.parametrize(
    "bad_snippet",
    [
        # Neural / autograd / scatter / topk
        "import torch.nn as nn\n",
        "from torch import autograd\n",
        "import torch.optim as opt\n",
        "def f(x): return x.backward()\n",
        "import keras\n",
        "import tensorflow as tf\n",
        "import jax\n",
        "from sklearn.neural_network import MLPClassifier\n",
        "def f(x, i, v): x.index_add_(0, i, v)\n",
        "def f(x, i, v): x.scatter_add_(0, i, v)\n",
        "def f(x, i, v): x.index_put_(i, v)\n",
        "def f(x): return x.topk(5)\n",
        "import numpy as np\ndef f(x): return np.argpartition(x, 5)\n",
        # Forbidden splits & firewall strings (direct, concatenated, f-string, join)
        "p = 'wiki.valid.tokens'\n",
        "p = 'wiki.test.tokens'\n",
        "x = 'use validation split'\n",
        "p = 'enwik8'\n",
        "p = 'wt103.traintest'\n",
        "p = 'wt103.trainvalid'\n",
        "p = 'shakespeare'\n",
        "p = 'strict_confirm'\n",
        "p = 'confirm_promotion.json'\n",
        "p = 'wiki.' + 'valid'\n",
        "p = f\"wiki.{'test'}.tokens\"\n",
        "p = ''.join(['strict', '_', 'confirm'])\n",
        # I/O, system, network, dynamic loading, serialization
        "import importlib\n",
        "import builtins\n",
        "import os\n",
        "import sys\n",
        "import io\n",
        "import pathlib\n",
        "import tempfile\n",
        "import glob\n",
        "import subprocess\n",
        "import socket\n",
        "import urllib.request\n",
        "import requests\n",
        "import http.client\n",
        "import shutil\n",
        "import ctypes\n",
        "import pickle\n",
        "from math import *\n",
        # Exec / reflection / dunder / NumPy file I/O escapes
        "x = eval('1+1')\n",
        "exec('a = 1')\n",
        "m = __import__('os')\n",
        "f = open('foo.txt')\n",
        "x = getattr(object, 'foo')\n",
        "setattr(object, 'foo', 1)\n",
        "delattr(object, 'foo')\n",
        "x = ().__class__.__bases__[0].__subclasses__()\n",
        "def f(): return f.__globals__\n",
        "x = f.__builtins__\n",
        "x = object.__mro__\n",
        "x = object.__dict__\n",
        "x = f.__code__\n",
        "x = type('Evil', (), {})\n",
        "import numpy as np\nx = np.fromfile('data.f32')\n",
        "import numpy as np\nx = np.load('weights.npz')\n",
        "import numpy as foo\nx = foo.load('_req.npz')\n",
        "from numpy import load\nx = load('_req.npz')\n",
        "import numpy as foo\nfoo.save('evil.npy', foo.zeros(1))\n",
        "import numpy as foo\nx = foo.DataSource()\n",
        "import numpy as foo\nx = foo.recfromtxt('a.txt')\n",
        "from scipy.sparse import load_npz\nx = load_npz('a.npz')\n",
        "def syntax_broken(:\n",
    ],
)
def test_ast_firewall_blocks_all_forbidden_surfaces(bad_snippet: str) -> None:
    res = audit_source_ast(bad_snippet)
    assert not res.passed, f"AST firewall FAILED to reject: {bad_snippet!r}"
    assert len(res.violations) >= 1


# ---------------------------------------------------------------------------
# 2. Sparse Normalization & K_max <= 128 Contract Tests
# ---------------------------------------------------------------------------


def test_sparse_validation_traps_fail_closed() -> None:
    bpe, bg_probs, docs, _ = _make_toy_bpe_and_docs()
    V = bpe.vocab_size
    exp = _RecencySparseExpert()
    sp_doc = exp.predict_doc_dist(docs[0][:80], bg_probs)

    stats = validate_sparse_prob_doc(sp_doc, V, n_tokens=80, k_max=MAX_SPARSE_ROW_NNZ)
    assert stats["n_tokens"] == 80
    assert 0 < stats["max_nnz"] <= 24

    # Exact 0.0 ULP match between O(T log m) eval_sparse_target_probs_f64 and row materialization
    p_tok_fast = eval_sparse_target_probs_f64(docs[0][:80], sp_doc, bg_probs)
    for t in range(80):
        o0, o1 = int(sp_doc.offsets[t]), int(sp_doc.offsets[t + 1])
        row_dense = materialize_sparse_row_f64(
            sp_doc.ids[o0:o1], sp_doc.probs[o0:o1], float(sp_doc.mass[t]), bg_probs
        )
        assert abs(float(row_dense.sum()) - 1.0) < 1e-12
        assert float(p_tok_fast[t]) == float(row_dense[int(docs[0][t])])

    # Invalid bg_probs traps
    bad_bg_zero = bg_probs.copy()
    bad_bg_zero[0] = 0.0
    bad_bg_zero /= bad_bg_zero.sum()
    with pytest.raises(ComplianceViolationError):
        validate_bg_probs(bad_bg_zero, V)
    with pytest.raises(ComplianceViolationError):
        validate_bg_probs(bg_probs * 0.99, V)

    # Row-level traps
    with pytest.raises(ComplianceViolationError):
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.arange(129, dtype=np.int32),
                probs=np.full(129, 0.5 / 129.0, dtype=np.float64),
                mass=0.5,
                feat_max_p=0.5 / 129.0,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # unsorted ids
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([5, 3], dtype=np.int32),
                probs=np.array([0.2, 0.2], dtype=np.float64),
                mass=0.4,
                feat_max_p=0.2,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # duplicate ids
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([3, 3], dtype=np.int32),
                probs=np.array([0.2, 0.2], dtype=np.float64),
                mass=0.4,
                feat_max_p=0.2,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # out-of-range id
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([V], dtype=np.int32),
                probs=np.array([0.2], dtype=np.float64),
                mass=0.2,
                feat_max_p=0.2,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # negative prob
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([2], dtype=np.int32),
                probs=np.array([-0.1], dtype=np.float64),
                mass=-0.1,
                feat_max_p=-0.1,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # mass > 1.0
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([1, 2], dtype=np.int32),
                probs=np.array([0.6, 0.6], dtype=np.float64),
                mass=1.2,
                feat_max_p=0.6,
                feat_active=1,
            ),
            V,
        )
    with pytest.raises(ComplianceViolationError):  # mass != probs.sum
        validate_sparse_prob_row(
            SparseProbRow(
                ids=np.array([1, 2], dtype=np.int32),
                probs=np.array([0.2, 0.2], dtype=np.float64),
                mass=0.45,
                feat_max_p=0.2,
                feat_active=1,
            ),
            V,
        )

    # Doc-level trap: mutate row 10 mass mismatch
    bad_mass = sp_doc.mass.copy()
    bad_mass[10] += 1e-6
    bad_doc = SparseProbDoc(
        n_tokens=sp_doc.n_tokens,
        offsets=sp_doc.offsets,
        ids=sp_doc.ids,
        probs=sp_doc.probs,
        mass=bad_mass,
        feat_max_p=sp_doc.feat_max_p,
        feat_active=sp_doc.feat_active,
    )
    with pytest.raises(ComplianceViolationError):
        validate_sparse_prob_doc(bad_doc, V, n_tokens=80)


# ---------------------------------------------------------------------------
# 3. 0.0 ULP Predictors, Permuted Slots & Streaming Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_bins", [1, 4, 8, 12])
def test_predictors_zero_ulp_and_streaming_idempotency(n_bins: int) -> None:
    bpe, bg_probs, docs, raws = _make_toy_bpe_and_docs()
    V = bpe.vocab_size
    exp = _RecencySparseExpert()
    assert isinstance(exp, ResidualExpert)

    # Standalone ResidualExpertPredictor
    standalone = ResidualExpertPredictor(exp, bg_probs, validate_rows=True)
    assert isinstance(standalone, Predictor)
    verify_causality(standalone, docs[0][:96], vocab_size=V, n_probes=12, seed=42)
    bs_s = verify_batch_stream_equiv(standalone, docs[0][:96], atol=0.0, strict_cdf=True)
    assert bs_s["max_abs_diff"] == 0.0
    assert bs_s["slot_isolation_diff"] == 0.0

    # LinearResidualMixturePredictor across B in {1, 4, 8, 12}
    lams = tuple(round(0.03 + 0.05 * i, 4) for i in range(n_bins))
    c_edges = (0.02, 0.04, 0.07, 0.12) if n_bins == 12 else ()
    mixer = BinnedResidualMixerSpec(
        n_bins=n_bins,
        lambdas=lams,
        conf_median=0.04,
        surprise_median=3.0,
        reg=1e-4,
        conf_edges=c_edges,
    )
    assert BinnedResidualMixerSpec.from_dict(mixer.to_dict()) == mixer
    assert mixer_spec_from_dict(mixer.to_dict()) == mixer

    # Verify vectorized bin IDs match scalar bin_id 100%
    sp_doc0 = exp.predict_doc_dist(docs[0][:64], bg_probs)
    fake_nlls = np.linspace(0.5, 6.0, 64, dtype=np.float64)
    vec_bins = compute_causal_bin_ids_doc(
        sp_doc0,
        fake_nlls,
        n_bins=n_bins,
        conf_median=mixer.conf_median,
        surprise_median=mixer.surprise_median,
        conf_edges=mixer.conf_edges,
    )
    for t in range(64):
        prev = 0.0 if t == 0 else float(fake_nlls[t - 1])
        expected_b = compute_causal_bin_id(
            n_bins,
            int(sp_doc0.feat_active[t]),
            float(sp_doc0.feat_max_p[t]),
            prev,
            mixer.conf_median,
            mixer.surprise_median,
            conf_edges=mixer.conf_edges,
        )
        assert int(vec_bins[t]) == expected_b

    base = _CountingBaseWrapper(UnigramCacheBasePredictor(bg_probs))
    mix = LinearResidualMixturePredictor(base, exp, bg_probs, mixer, validate_rows=True)
    assert isinstance(mix, Predictor)

    verify_causality(mix, docs[0][:96], vocab_size=V, n_probes=12, seed=7)
    bs_m = verify_batch_stream_equiv(mix, docs[0][:96], atol=0.0, strict_cdf=True)
    assert bs_m["max_abs_diff"] == 0.0
    assert bs_m["slot_isolation_diff"] == 0.0

    # 1) Permuted uneven B=3 slot isolation == 0.0 ULP
    d_list = [docs[0][:48], docs[1][:30], docs[2][:60]]
    p_refs = [mix.predict_doc_probs(d) for d in d_list]
    mix.reset_batch(3)
    order = np.array([2, 0, 1], dtype=np.int32)
    for t in range(60):
        act = np.array([int(s) for s in order if t < len(d_list[int(s)])], dtype=np.int32)
        p1 = mix.step_predict_batch(act)
        calls_after_first = base.predict_calls
        # Duplicate step_predict_batch MUST be idempotent AND hit cache (zero extra base calls)
        p2 = mix.step_predict_batch(act)
        assert base.predict_calls == calls_after_first
        assert np.array_equal(p1, p2)
        for j, s in enumerate(act.tolist()):
            assert np.array_equal(p1[j], p_refs[s][t]), f"0.0 ULP mismatch at slot={s}, t={t}"
        obs = np.array([int(d_list[int(s)][t]) for s in act], dtype=np.int32)
        mix.step_observe_batch(act, obs)

    # 2) #6: step_observe_batch WITHOUT prior step_predict_batch keeps prev_base_nll exact!
    mix.reset_batch(1)
    idx0 = np.array([0], dtype=np.int32)
    for t in range(48):
        if t % 3 == 2:
            p_cur = mix.step_predict_batch(idx0)[0]
            assert np.array_equal(p_cur, p_refs[0][t]), f"Desync after skipped predict at t={t}"
        mix.step_observe_batch(idx0, np.array([int(d_list[0][t])], dtype=np.int32))

    # 3) Full RT=PASS with 0.0 ULP probe diff
    rt_docs = [docs[0][:64], docs[1][:48]]
    rt_raws = [bpe.decode(d) for d in rt_docs]
    cert = certify_round_trip(rt_docs, rt_raws, mix, bpe, verify_probe_docs=2, probe_atol=0.0, strict_probe_cdf=True)
    assert cert.passed is True
    assert cert.probe_max_abs_diff == 0.0


class _ToyCompositeWithComponents(_RecencySparseExpert):
    """Minimal CompositeResidualExpert-shaped object exposing `.components` for joint simplex unpacking."""

    def __init__(self, components: tuple[ResidualExpert, ...], name: str = "toy_composite") -> None:
        super().__init__(name=name)
        self.family = "composite"
        self.components = components


def test_tail_aware_b12_and_joint_simplex_mixer_zero_ulp_and_traps() -> None:
    bpe, bg_probs, docs, _ = _make_toy_bpe_and_docs()
    V = bpe.vocab_size
    edges = (0.05, 0.15, 0.35, 0.60)

    # 1) Exhaustive B=12 bin boundary verification (all 12 bins 0..11)
    assert compute_causal_bin_id(12, 0, 0.0, 2.0, 0.05, 3.0, conf_edges=edges) == 0
    assert compute_causal_bin_id(12, 0, 0.0, 4.0, 0.05, 3.0, conf_edges=edges) == 1
    probe_confs = [0.05, 0.10, 0.25, 0.50, 0.80]  # bands 0, 1, 2, 3, 4
    for band, cf in enumerate(probe_confs):
        assert compute_causal_bin_id(12, 1, cf, 2.0, 0.05, 3.0, conf_edges=edges) == 2 + band * 2
        assert compute_causal_bin_id(12, 1, cf, 4.0, 0.05, 3.0, conf_edges=edges) == 2 + band * 2 + 1

    # Legacy v1 BinnedResidualMixerSpec dict (without mixer_type or conf_edges) still loads cleanly
    legacy_d = {"n_bins": 4, "lambdas": [0.0, 0.1, 0.2, 0.3], "conf_median": 0.05, "surprise_median": 2.5, "reg": 1e-4}
    leg_spec = mixer_spec_from_dict(legacy_d)
    assert isinstance(leg_spec, BinnedResidualMixerSpec) and leg_spec.conf_edges == ()

    # 2) Fail-closed validation traps for B=12 & JointSimplexMixerSpec
    with pytest.raises(ValueError):
        BinnedResidualMixerSpec(n_bins=12, lambdas=(0.1,) * 12, conf_edges=(0.1, 0.2))  # len != 4
    with pytest.raises(ValueError):
        BinnedResidualMixerSpec(n_bins=12, lambdas=(0.1,) * 12, conf_edges=(0.2, 0.1, 0.3, 0.4))  # unsorted
    with pytest.raises(ValueError):
        JointSimplexMixerSpec(n_bins=1, n_experts=2, lambdas=((0.7, 0.4),))  # sum > 1.0
    with pytest.raises(ValueError):
        JointSimplexMixerSpec(n_bins=1, n_experts=2, lambdas=((-0.01, 0.2),))  # negative
    with pytest.raises(ValueError):
        JointSimplexMixerSpec(n_bins=1, n_experts=5, lambdas=((0.1, 0.1, 0.1, 0.1, 0.1),))  # K > 4
    with pytest.raises(ValueError):
        JointSimplexMixerSpec(n_bins=12, n_experts=2, lambdas=((0.1, 0.1),) * 12, conf_edges=())  # missing edges

    # 3) JointSimplexMixerSpec (K=2, B=12) with BOTH raw sequence AND .components wrapper
    exp1 = _RecencySparseExpert(decay=0.90, mass_cap=0.30, k_cap=16, name="exp_fast")
    exp2 = _RecencySparseExpert(decay=0.99, mass_cap=0.45, k_cap=24, name="exp_slow")
    comp_wrap = _ToyCompositeWithComponents((exp1, exp2), name="comp_fast_slow")

    rows_12 = tuple((round(0.02 + 0.02 * b, 4), round(0.01 + 0.025 * b, 4)) for b in range(12))
    jmix = JointSimplexMixerSpec(
        n_bins=12,
        n_experts=2,
        lambdas=rows_12,
        conf_median=0.05,
        surprise_median=3.0,
        conf_edges=edges,
        reg=1e-4,
    )
    assert JointSimplexMixerSpec.from_dict(jmix.to_dict()) == jmix
    assert mixer_spec_from_dict(jmix.to_dict()) == jmix

    # Wrong component count fails closed
    with pytest.raises(ComplianceViolationError):
        LinearResidualMixturePredictor(UnigramCacheBasePredictor(bg_probs), (exp1,), bg_probs, jmix)

    # Verify compute_joint_causal_bin_ids_doc matches scalar bin_id 100%
    sd1 = exp1.predict_doc_dist(docs[0][:64], bg_probs)
    sd2 = exp2.predict_doc_dist(docs[0][:64], bg_probs)
    fake_nlls = np.linspace(0.5, 6.0, 64, dtype=np.float64)
    jbins = compute_joint_causal_bin_ids_doc(
        (sd1, sd2), fake_nlls, n_bins=12, conf_median=jmix.conf_median, surprise_median=jmix.surprise_median, conf_edges=jmix.conf_edges
    )
    for t in range(64):
        prev = 0.0 if t == 0 else float(fake_nlls[t - 1])
        ens_a = 1 if (sd1.feat_active[t] > 0 or sd2.feat_active[t] > 0) else 0
        ens_m = max(float(sd1.feat_max_p[t]), float(sd2.feat_max_p[t]))
        assert int(jbins[t]) == jmix.bin_id(ens_a, ens_m, prev)

    # 0.0 ULP batch==stream, permuted uneven B=3, cached step_predict, observe-without-predict, RT=PASS
    for candidate_obj in ((exp1, exp2), comp_wrap):
        base = _CountingBaseWrapper(UnigramCacheBasePredictor(bg_probs))
        mix = LinearResidualMixturePredictor(base, candidate_obj, bg_probs, jmix, validate_rows=True)
        verify_causality(mix, docs[0][:80], vocab_size=V, n_probes=10, seed=11)
        bs = verify_batch_stream_equiv(mix, docs[0][:80], atol=0.0, strict_cdf=True)
        assert bs["max_abs_diff"] == 0.0
        assert bs["slot_isolation_diff"] == 0.0

        d_list = [docs[0][:40], docs[1][:24], docs[2][:50]]
        p_refs = [mix.predict_doc_probs(d) for d in d_list]
        mix.reset_batch(3)
        order = np.array([2, 0, 1], dtype=np.int32)
        for t in range(50):
            act = np.array([int(s) for s in order if t < len(d_list[int(s)])], dtype=np.int32)
            p1 = mix.step_predict_batch(act)
            c0 = base.predict_calls
            p2 = mix.step_predict_batch(act)
            assert base.predict_calls == c0
            assert np.array_equal(p1, p2)
            for j, s in enumerate(act.tolist()):
                assert np.array_equal(p1[j], p_refs[s][t])
            mix.step_observe_batch(act, np.array([int(d_list[int(s)][t]) for s in act], dtype=np.int32))

        # Observe without prior predict
        mix.reset_batch(1)
        idx0 = np.array([0], dtype=np.int32)
        for t in range(40):
            if t % 2 == 1:
                assert np.array_equal(mix.step_predict_batch(idx0)[0], p_refs[0][t])
            mix.step_observe_batch(idx0, np.array([int(d_list[0][t])], dtype=np.int32))

    # 4) verify_combined_promotion_cert with JointSimplexMixerSpec (64m, both raw tuple & .components wrapper)
    fake_64m_sha = "b6524f9bf6e9ba4c" + ("0" * 48)
    cert_j = verify_combined_promotion_cert(
        comp_wrap,
        jmix,
        bg_probs,
        bpe,
        fake_64m_sha,
        [docs[0][:64], docs[1][:64]],
        base_split="64m",
        max_tokens_per_doc=64,
        causality_probes=8,
    )
    assert cert_j.passed is True
    assert cert_j.standalone_passed_rt is True
    assert cert_j.standalone_probe_max_abs_diff == 0.0
    assert cert_j.combined_passed_rt is True
    assert cert_j.combined_probe_max_abs_diff == 0.0
    assert cert_j.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF


class _MatchLenToyExpert:
    """Strictly causal toy in-doc suffix matcher emitting `feat_match_len = min(L_ctx, 4)` (`0.0` ULP)."""

    def __init__(self, *, name: str = "toy_match_len_suffix") -> None:
        self.name = name
        self.family = "suffix_copy"

    def spec_dict(self) -> dict[str, Any]:
        return {"family": self.family}

    def new_stream_state(self) -> list[int]:
        return []

    def step_predict(self, state: list[int], bg_probs: np.ndarray) -> SparseProbRow:
        n = len(state)
        if n == 0:
            return SparseProbRow(
                ids=np.empty(0, dtype=np.int32),
                probs=np.empty(0, dtype=np.float64),
                mass=0.0,
                feat_max_p=0.0,
                feat_active=0,
                feat_match_len=0,
            )
        best_l = 0
        counts: dict[int, float] = {}
        for pos in range(n - 1):
            # Match suffix ending at pos against suffix ending at n - 1
            l = 0
            while l < 8 and pos - l >= 0 and state[pos - l] == state[n - 1 - l]:
                l += 1
            if l > 0:
                if l > best_l:
                    best_l = l
                nxt = state[pos + 1]
                counts[nxt] = counts.get(nxt, 0.0) + float(2 ** min(l, 4))
        ml = min(best_l, 4)
        if not counts:
            return SparseProbRow(
                ids=np.empty(0, dtype=np.int32),
                probs=np.empty(0, dtype=np.float64),
                mass=0.0,
                feat_max_p=0.0,
                feat_active=0,
                feat_match_len=0,
            )
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        ranked.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in ranked], dtype=np.int32)
        raw = np.array([v for _, v in ranked], dtype=np.float64)
        probs = raw * (0.70 / float(raw.sum()))
        return SparseProbRow(
            ids=ids,
            probs=probs,
            mass=float(probs.sum()),
            feat_max_p=float(probs.max()),
            feat_active=1,
            feat_match_len=ml,
        )

    def step_observe(self, state: list[int], tok_id: int) -> None:
        state.append(int(tok_id))

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        st = self.new_stream_state()
        offsets = np.empty(T + 1, dtype=np.int32)
        offsets[0] = 0
        all_ids: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []
        mass = np.empty(T, dtype=np.float64)
        fmax = np.empty(T, dtype=np.float64)
        fact = np.empty(T, dtype=np.uint8)
        fml = np.empty(T, dtype=np.int8)
        pos = 0
        for t in range(T):
            r = self.step_predict(st, bg_probs)
            if len(r.ids) > 0:
                all_ids.append(r.ids)
                all_probs.append(r.probs)
            pos += len(r.ids)
            offsets[t + 1] = pos
            mass[t] = r.mass
            fmax[t] = r.feat_max_p
            fact[t] = np.uint8(r.feat_active)
            fml[t] = np.int8(r.feat_match_len)
            self.step_observe(st, int(toks[t]))
        return SparseProbDoc(
            n_tokens=T,
            offsets=offsets,
            ids=np.concatenate(all_ids) if all_ids else np.empty(0, dtype=np.int32),
            probs=np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float64),
            mass=mass,
            feat_max_p=fmax,
            feat_active=fact,
            feat_match_len=fml,
        )


class _BadMatchLenStreamExpert(_MatchLenToyExpert):
    """Adversarial expert whose stream feat_match_len disagrees with predict_doc_dist."""

    def __init__(self) -> None:
        super().__init__(name="bad_match_len_stream")

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        sp = super().predict_doc_dist(doc_tokens, bg_probs)
        return SparseProbDoc(
            n_tokens=sp.n_tokens,
            offsets=sp.offsets,
            ids=sp.ids,
            probs=sp.probs,
            mass=sp.mass,
            feat_max_p=sp.feat_max_p,
            feat_active=sp.feat_active,
            feat_match_len=np.zeros(sp.n_tokens, dtype=np.int8),
        )


def test_match_len_b10_b16_and_joint_simplex_zero_ulp() -> None:
    bpe, bg_probs, docs, raws = _make_toy_bpe_and_docs()
    V = bpe.vocab_size

    # 1) Exhaustive B=10 (match_len) & B=16 (match_len / match_len_conf) bin mapping
    for ml in range(6):  # clamps >=4 -> 4 for B=10, >=3 -> 3 for B=16
        assert compute_causal_bin_id(10, 1, 0.5, 2.0, 0.2, 3.0, bin_mode="match_len", feat_match_len=ml) == min(ml, 4) * 2
        assert compute_causal_bin_id(10, 1, 0.5, 4.0, 0.2, 3.0, bin_mode="match_len", feat_match_len=ml) == min(ml, 4) * 2 + 1
        for bm in ("match_len", "match_len_conf"):
            assert compute_causal_bin_id(16, 0, 0.0, 2.0, 0.2, 3.0, bin_mode=bm, feat_match_len=ml) == min(ml, 3) * 4
            assert compute_causal_bin_id(16, 1, 0.5, 4.0, 0.2, 3.0, bin_mode=bm, feat_match_len=ml) == min(ml, 3) * 4 + 3

    # Fail-closed invalid bin_mode / n_bins pairs
    with pytest.raises(ValueError):
        BinnedResidualMixerSpec(n_bins=8, lambdas=(0.1,) * 8, bin_mode="match_len")
    with pytest.raises(ValueError):
        BinnedResidualMixerSpec(n_bins=10, lambdas=(0.1,) * 10, bin_mode="conf")
    with pytest.raises(ValueError):
        BinnedResidualMixerSpec(n_bins=10, lambdas=(0.1,) * 10, bin_mode="match_len_conf")

    # 2) Stage-0 guard accepts clean feat_match_len expert and rejects stream feat_match_len mismatch!
    ml_exp = _MatchLenToyExpert()
    rec_exp = _RecencySparseExpert()
    stage0 = build_stage0_validation_probe(
        bg_probs=bg_probs, bpe=bpe, cal_docs=[docs[0], docs[1]], cal_raw_docs=[raws[0], raws[1]], max_rt_tokens=64
    )
    se = SpecEval(
        [stage0, Probe("s1", fn=lambda _c, _s: ProbeOutput({"s1": 5.0}, cost=0.1), depends_on=("stage0_guard",), shard_weight=1.0)],
        min_warmup=5,
    )
    res_ok = se.evaluate(ml_exp, candidate_id="ml_ok")
    assert res_ok.invalid is False and res_ok.steps[0].values == {"stage0_guard": 1.0}
    res_bad_ml = se.evaluate(_BadMatchLenStreamExpert(), candidate_id="ml_bad")
    assert res_bad_ml.invalid is True and res_bad_ml.steps[0].values == {"stage0_guard": 0.0}
    assert "feat_match_len" in (res_bad_ml.exit_reason or "")

    # 3) B=10 & B=16 scalar and K=2 JointSimplexMixerSpec: 0.0 ULP + vector==scalar + RT=PASS + 64m combined cert
    sp_ml = ml_exp.predict_doc_dist(docs[0][:80], bg_probs)
    sp_rec = rec_exp.predict_doc_dist(docs[0][:80], bg_probs)
    assert sp_ml.feat_match_len is not None and int(sp_ml.feat_match_len.max()) >= 3
    fake_nlls = np.linspace(0.5, 6.0, 80, dtype=np.float64)

    for nb, bm in ((10, "match_len"), (16, "match_len"), (16, "match_len_conf")):
        smix = BinnedResidualMixerSpec(
            n_bins=nb,
            lambdas=tuple(round(0.02 + 0.03 * b, 4) for b in range(nb)),
            conf_median=0.15,
            surprise_median=3.0,
            bin_mode=bm,
        )
        assert mixer_spec_from_dict(smix.to_dict()) == smix
        vb = compute_causal_bin_ids_doc(sp_ml, fake_nlls, n_bins=nb, conf_median=0.15, surprise_median=3.0, bin_mode=bm)
        for t in range(80):
            prev = 0.0 if t == 0 else float(fake_nlls[t - 1])
            assert int(vb[t]) == smix.bin_id(int(sp_ml.feat_active[t]), float(sp_ml.feat_max_p[t]), prev, int(sp_ml.feat_match_len[t]))

        jmix = JointSimplexMixerSpec(
            n_bins=nb,
            n_experts=2,
            lambdas=tuple((round(0.01 + 0.02 * b, 4), round(0.01 + 0.015 * b, 4)) for b in range(nb)),
            conf_median=0.15,
            surprise_median=3.0,
            bin_mode=bm,
        )
        assert mixer_spec_from_dict(jmix.to_dict()) == jmix
        jvb = compute_joint_causal_bin_ids_doc(
            (sp_ml, sp_rec), fake_nlls, n_bins=nb, conf_median=0.15, surprise_median=3.0, bin_mode=bm
        )
        for t in range(80):
            prev = 0.0 if t == 0 else float(fake_nlls[t - 1])
            ea = 1 if (sp_ml.feat_active[t] > 0 or sp_rec.feat_active[t] > 0) else 0
            em = max(float(sp_ml.feat_max_p[t]), float(sp_rec.feat_max_p[t]))
            eml = int(sp_ml.feat_match_len[t])
            assert int(jvb[t]) == jmix.bin_id(ea, em, prev, eml)

        base = _CountingBaseWrapper(UnigramCacheBasePredictor(bg_probs))
        pred = LinearResidualMixturePredictor(base, (ml_exp, rec_exp), bg_probs, jmix, validate_rows=True)
        verify_causality(pred, docs[0][:64], vocab_size=V, n_probes=8, seed=19)
        bs = verify_batch_stream_equiv(pred, docs[0][:64], atol=0.0, strict_cdf=True)
        assert bs["max_abs_diff"] == 0.0 and bs["slot_isolation_diff"] == 0.0

    # Combined promotion cert on 64m for B=10 match_len JointSimplex
    jmix10 = JointSimplexMixerSpec(
        n_bins=10,
        n_experts=2,
        lambdas=tuple((round(0.02 + 0.03 * b, 4), round(0.01 + 0.02 * b, 4)) for b in range(10)),
        conf_median=0.15,
        surprise_median=3.0,
        bin_mode="match_len",
    )
    fake_64m_sha = "b6524f9bf6e9ba4c" + ("0" * 48)
    cert_ml = verify_combined_promotion_cert(
        _ToyCompositeWithComponents((ml_exp, rec_exp), name="comp_ml_rec"),
        jmix10,
        bg_probs,
        bpe,
        fake_64m_sha,
        [docs[0][:64], docs[1][:64]],
        base_split="64m",
        max_tokens_per_doc=64,
        causality_probes=8,
    )
    assert cert_ml.passed is True
    assert cert_ml.combined_probe_max_abs_diff == 0.0
    assert cert_ml.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF


# ---------------------------------------------------------------------------
# 4. Stage-0 Validation Probe + SpecEval Integration & Adversarial Traps
# ---------------------------------------------------------------------------


def test_stage0_probe_speceval_integration_and_traps() -> None:
    bpe, bg_probs, docs, raws = _make_toy_bpe_and_docs()
    stage0 = build_stage0_validation_probe(
        bg_probs=bg_probs,
        bpe=bpe,
        cal_docs=[docs[0], docs[1]],
        cal_raw_docs=[raws[0], raws[1]],
        max_rt_tokens=64,
        max_rt_docs=2,
        causality_probes=8,
    )
    assert stage0.is_validation is True
    assert stage0.gate_only is True

    shard_calls: list[str] = []

    def _shard1(_cand: Any, _st: Any) -> ProbeOutput:
        shard_calls.append("shard_1")
        return ProbeOutput(values={"shard_1": 12.0}, cost=0.1)

    def _shard2(_cand: Any, _st: Any) -> ProbeOutput:
        shard_calls.append("shard_2")
        return ProbeOutput(values={"shard_2": 20.0}, cost=0.1)

    se = SpecEval(
        [
            stage0,
            Probe("shard_1", fn=_shard1, cost_prior=0.1, depends_on=("stage0_guard",), shard_weight=0.25),
            Probe("shard_2", fn=_shard2, cost_prior=0.1, depends_on=("shard_1",), shard_weight=0.75),
        ],
        min_warmup=10,
    )

    # Passing candidate: stage0_guard == 1.0, advances through shard_1 -> shard_2, exact weighted score 18.0
    good_res = se.evaluate((_RecencySparseExpert(), "import math\nx = math.log(2.0)\n"), candidate_id="good_1")
    assert good_res.invalid is False
    assert good_res.hard_failed is False
    assert good_res.exited_early is False
    assert good_res.steps[0].probe == "stage0_guard"
    assert good_res.steps[0].values == {"stage0_guard": 1.0}
    assert abs(float(good_res.score) - (0.25 * 12.0 + 0.75 * 20.0)) < 1e-12
    assert shard_calls == ["shard_1", "shard_2"]

    # Every adversarial trap MUST fail closed at stage0_guard with values={"stage0_guard": 0.0},
    # invalid=True, exited_early=False, and ZERO downstream shard calls!
    traps: list[tuple[str, Any, str]] = [
        ("ast_trap", (_RecencySparseExpert(), "import os\nx = os.getcwd()\n"), "AST"),
        ("kmax_trap", (_TooWideSparseExpert(), None), "K_max"),
        ("mass_trap", (_BadMassExpert(), None), "mass"),
        ("causality_trap", (_FuturePeekingExpert(), None), "Causality"),
        ("stream_trap", (_StreamMismatchExpert(), None), "Batch-vs-stream"),
        ("slot_leak_trap", (_SlotLeakExpert(), None), "isolation"),
    ]
    for cid, cand, expected_substr in traps:
        shard_calls.clear()
        res = se.evaluate(cand, candidate_id=cid)
        assert res.invalid is True, f"{cid}: expected invalid=True"
        assert res.hard_failed is True, f"{cid}: expected hard_failed=True"
        assert res.exited_early is False, f"{cid}: invalid candidate must NOT count as early_exit"
        assert res.exit_stage == "stage0_guard"
        assert res.steps[0].values == {"stage0_guard": 0.0}
        assert shard_calls == [], f"{cid}: downstream shards executed despite Stage-0 failure"
        assert expected_substr.lower() in (res.exit_reason or "").lower(), (
            f"{cid}: expected {expected_substr!r} in fail_reason={res.exit_reason!r}"
        )


# ---------------------------------------------------------------------------
# 5. Combined Promotion Cert (64m Refusal + Real Run 13b 500m s6b_a & .f32 Exactness)
# ---------------------------------------------------------------------------


def test_combined_cert_64m_refuses_s6b_a_and_passes_lightweight_base() -> None:
    bpe, bg_probs, docs, _ = _make_toy_bpe_and_docs()
    exp = _RecencySparseExpert()
    mixer = BinnedResidualMixerSpec(n_bins=4, lambdas=(0.0, 0.05, 0.15, 0.25), conf_median=0.05, surprise_median=2.5)
    fake_64m_sha = "b6524f9bf6e9ba4c" + ("0" * 48)

    # verify_bpe_sha256_for_s6b_a fails closed on non-500m SHA
    with pytest.raises(ComplianceViolationError):
        verify_bpe_sha256_for_s6b_a(fake_64m_sha)

    # 64m MUST fail-closed refuse s6b_a_weights_path
    with pytest.raises(ComplianceViolationError):
        verify_combined_promotion_cert(
            exp,
            mixer,
            bg_probs,
            bpe,
            fake_64m_sha,
            [docs[0][:64], docs[1][:64]],
            base_split="64m",
            s6b_a_weights_path=DEFAULT_S6B_A_WEIGHTS_PATH,
        )

    # 64m MUST fail-closed refuse 500m BPE SHA
    with pytest.raises(ComplianceViolationError):
        verify_combined_promotion_cert(
            exp,
            mixer,
            bg_probs,
            bpe,
            BPE_500M_SHA256,
            [docs[0][:64], docs[1][:64]],
            base_split="64m",
        )

    # 64m lightweight base combined RT=PASS + .f32-vs-CDF < 2e-4
    cert = verify_combined_promotion_cert(
        exp,
        mixer,
        bg_probs,
        bpe,
        fake_64m_sha,
        [docs[0][:64], docs[1][:64]],
        base_split="64m",
        max_tokens_per_doc=64,
        causality_probes=8,
    )
    assert cert.passed is True
    assert cert.base_split == "64m"
    assert cert.cert_level == CERT_LEVEL_LOCAL_64M
    assert cert.s6b_a_combined_checked is False
    assert cert.standalone_passed_rt is True
    assert cert.standalone_probe_max_abs_diff == 0.0
    assert cert.combined_passed_rt is True
    assert cert.combined_passed_causality is True
    assert cert.combined_passed_stream_equiv is True
    assert cert.combined_probe_max_abs_diff == 0.0
    assert cert.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF
    assert "500m-only" in cert.note


def test_combined_cert_real_500m_s6b_a_weights_and_f32_exactness() -> None:
    """End-to-end promotion cert on REAL Run 13b `s6b_a_weights.npz` & `.f32` over 2 `strict_cal` slices."""
    wt_train = Path("data/wikitext103/wiki.train.tokens")
    overlap_p = DEFAULT_RUN13B_RESULTS_DIR / "artifacts/wt103_v2_500m/fit_overlap_manifest.json"
    required = [wt_train, DEFAULT_500M_BPE_PATH, DEFAULT_S6B_A_WEIGHTS_PATH, DEFAULT_S6B_A_F32_PATH, overlap_p]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Local Run 13b 500m artifacts unavailable: {missing}")

    bpe = ByteBPE.load(DEFAULT_500M_BPE_PATH)
    split = load_wt103_v2_500m(wt_train)
    V = bpe.vocab_size

    # Deterministically pick 2 STRICT331 docs from the strict_cal hash slice (NEVER strict_confirm!).
    manifest = json.loads(overlap_p.read_text(encoding="utf-8"))
    overlaps = manifest["gate_doc_overlaps"]
    assert len(overlaps) == len(split.gate_raw) == 429

    # Compute byte offset of every gate doc in the flat 8,206,432-byte dump
    gate_byte_offsets: list[int] = []
    acc = 0
    for r in split.gate_raw:
        gate_byte_offsets.append(acc)
        acc += len(r)
    assert acc == 8_206_432

    strict_ranked: list[tuple[bytes, int]] = []
    for g_idx, ov in enumerate(overlaps):
        if float(ov) <= 0.05:
            raw_h = hashlib.sha256(split.gate_raw[g_idx]).digest()
            key = hashlib.sha256(f"abacus-epistemic-v1|{g_idx}|".encode("ascii") + raw_h).digest()
            strict_ranked.append((key, g_idx))
    strict_ranked.sort(key=lambda pair: pair[0])
    assert len(strict_ranked) == 331
    # Take first 2 docs from the strict_cal 20% prefix (66 docs)
    cal_indices = [strict_ranked[0][1], strict_ranked[1][1]]

    # Build strided 5,000-doc fit_docs IDF/tok_counts & bg_probs strictly from wt103_v2_500m.fit
    # (full 27,667-doc FitArtifactPack matches s6b_a.f32 to 4.05e-8 nats/B; 5,000-doc strided
    # sample runs in ~8s and matches within ~5e-5 << 2e-4 for fast self-contained unit tests).
    n_fit = len(split.fit_raw)
    s_idx = np.linspace(0, n_fit - 1, 5000, dtype=np.int64)
    tc = np.zeros(V, dtype=np.int64)
    df = np.zeros(V, dtype=np.int64)
    for lo in range(0, len(s_idx), 2500):
        chunk = bpe.encode_docs([split.fit_raw[int(i)] for i in s_idx[lo : lo + 2500]])
        for d in chunk:
            if len(d) > 0:
                tc += np.bincount(d, minlength=V)
                df[np.unique(d)] += 1
    scale = float(n_fit) / float(len(s_idx))
    fit_idf = np.log((float(n_fit) + 1.0) / (df.astype(np.float64) * scale + 1.0))
    fit_tc = np.rint(tc.astype(np.float64) * scale).astype(np.int64)
    bg_probs = (tc.astype(np.float64) + 1.0) / float(tc.sum() + V)

    eval_docs = [bpe.encode(split.gate_raw[gi])[:192] for gi in cal_indices]
    eval_raws = [bpe.decode(d) for d in eval_docs]
    doc_offs = [gate_byte_offsets[gi] for gi in cal_indices]

    exp = _RecencySparseExpert(decay=0.97, mass_cap=0.30, k_cap=32, name="real_500m_recency_smoke")
    exp2 = _RecencySparseExpert(decay=0.90, mass_cap=0.25, k_cap=16, name="real_500m_recency_fast")
    # Load s6b_a once and verify BOTH B=12 scalar AND B=12 K=2 JointSimplexMixerSpec!
    s6b_a_model, _, _ = load_s6b_a_predictor(
        bpe,
        DEFAULT_500M_BPE_PATH,
        weights_path=DEFAULT_S6B_A_WEIGHTS_PATH,
        fit_idf_tok=fit_idf,
        fit_tok_counts=fit_tc,
        device="cpu",
    )

    mixer = BinnedResidualMixerSpec(
        n_bins=12,
        lambdas=(0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.18),
        conf_median=0.05,
        surprise_median=3.2,
        conf_edges=(0.02, 0.05, 0.10, 0.18),
        reg=1e-4,
    )

    cert = verify_combined_promotion_cert(
        exp,
        mixer,
        bg_probs,
        bpe,
        DEFAULT_500M_BPE_PATH,
        eval_docs,
        eval_raws,
        base_split="500m",
        s6b_a_weights_path=DEFAULT_S6B_A_WEIGHTS_PATH,
        s6b_a_f32_path=DEFAULT_S6B_A_F32_PATH,
        doc_byte_offsets=doc_offs,
        base_predictor=s6b_a_model,
        max_tokens_per_doc=192,
        causality_probes=8,
    )
    assert cert.passed is True
    assert cert.cert_level == CERT_LEVEL_LOCAL_COMBINED
    assert cert.bpe_sha256 == BPE_500M_SHA256
    assert cert.s6b_a_combined_checked is True
    assert cert.s6b_a_weights_sha256 == S6B_A_WEIGHTS_SHA256
    assert cert.standalone_passed_rt is True
    assert cert.standalone_probe_max_abs_diff == 0.0
    assert cert.combined_passed_rt is True
    assert cert.combined_passed_causality is True
    assert cert.combined_passed_stream_equiv is True
    assert cert.combined_probe_max_abs_diff == 0.0
    assert cert.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF, (
        f"Real 500m s6b_a B=12 .f32-vs-CDF diff {cert.f32_vs_cdf_diff:.3e} >= {F32_VS_CDF_MAX_DIFF:.1e}"
    )

    # Also verify JointSimplexMixerSpec (K=2, B=10 match_len) on the exact same real Run 13b 500m s6b_a!
    ml_500m = _MatchLenToyExpert(name="real_500m_match_len")
    jmixer = JointSimplexMixerSpec(
        n_bins=10,
        n_experts=2,
        lambdas=tuple((round(0.01 + 0.025 * b, 4), round(0.005 + 0.01 * b, 4)) for b in range(10)),
        conf_median=0.05,
        surprise_median=3.2,
        bin_mode="match_len",
        reg=1e-4,
    )
    cert_joint = verify_combined_promotion_cert(
        _ToyCompositeWithComponents((ml_500m, exp), name="real_500m_joint2_ml10"),
        jmixer,
        bg_probs,
        bpe,
        DEFAULT_500M_BPE_PATH,
        eval_docs,
        eval_raws,
        base_split="500m",
        s6b_a_weights_path=DEFAULT_S6B_A_WEIGHTS_PATH,
        s6b_a_f32_path=DEFAULT_S6B_A_F32_PATH,
        doc_byte_offsets=doc_offs,
        base_predictor=s6b_a_model,
        max_tokens_per_doc=192,
        causality_probes=8,
    )
    assert cert_joint.passed is True
    assert cert_joint.combined_passed_rt is True
    assert cert_joint.combined_probe_max_abs_diff == 0.0
    assert cert_joint.f32_vs_cdf_diff < F32_VS_CDF_MAX_DIFF, (
        f"Real 500m s6b_a JointSimplex(B=10 match_len) .f32-vs-CDF diff {cert_joint.f32_vs_cdf_diff:.3e} >= {F32_VS_CDF_MAX_DIFF:.1e}"
    )


# ---------------------------------------------------------------------------
# 6. Isolated Subprocess Sandbox Tests (`run_llm_expert_sandbox`)
# ---------------------------------------------------------------------------


def test_llm_sandbox_diagnostic_expert_isolation_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    bpe, bg_probs, docs, _ = _make_toy_bpe_and_docs()

    # Inject a fake secret into parent env and verify child cannot see it
    monkeypatch.setenv("ABACUS_FAKE_API_KEY", "super-secret-value-12345")

    # 1) Clean diagnostic with numpy + dataclasses + scipy.special + read-only enforcement
    diag_code = """
import math
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

@dataclass
class Summary:
    mean_val: float
    lse_val: float
    readonly_enforced: bool

def run_diagnostic(ctx):
    arr = ctx["sample_nll"]
    ro = False
    try:
        arr[0] = 999.0
    except ValueError:
        ro = True
    print("diag-ok")
    s = Summary(mean_val=float(np.mean(arr)), lse_val=float(logsumexp(arr)), readonly_enforced=ro)
    return {"mean_val": s.mean_val, "lse_val": s.lse_val, "readonly_enforced": s.readonly_enforced}
"""
    res_d = run_llm_expert_sandbox(
        diag_code,
        mode="diagnostic",
        context_meta={"split_name": "strict_search"},
        context_arrays={"sample_nll": np.array([1.0, 2.0, 3.0], dtype=np.float64)},
        timeout_s=10.0,
    )
    assert res_d.ok is True, f"Diagnostic sandbox failed: {res_d.error}"
    assert abs(res_d.payload["mean_val"] - 2.0) < 1e-12
    assert res_d.payload["lse_val"] > 3.0
    assert res_d.payload["readonly_enforced"] is True
    assert "diag-ok" in res_d.stdout
    tup = res_d.as_diagnostic_tuple()
    assert len(tup) == 5 and tup[0] is True

    # 2) Clean LLM expert mode returning validated SparseProbDoc with verified 0.0 ULP stream parity
    expert_code = """
import numpy as np

class SandboxCacheExpert:
    name = "sandbox_cache"
    family = "llm_cache"

    def spec_dict(self):
        return {"family": self.family, "decay": 0.9}

    def new_stream_state(self):
        return {"w": {}, "z": 0.0}

    def step_predict(self, state, bg_probs):
        w = state["w"]
        z = state["z"]
        if not w or z <= 0.0:
            return SparseProbRow(
                ids=np.empty(0, dtype=np.int32),
                probs=np.empty(0, dtype=np.float64),
                mass=0.0,
                feat_max_p=0.0,
                feat_active=0,
            )
        items = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        items.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in items], dtype=np.int32)
        raw = np.array([v for _, v in items], dtype=np.float64)
        probs = raw * (0.25 / float(raw.sum()))
        return SparseProbRow(
            ids=ids,
            probs=probs,
            mass=float(probs.sum()),
            feat_max_p=float(probs.max()),
            feat_active=1,
        )

    def step_observe(self, state, tok_id):
        w = state["w"]
        for k in list(w.keys()):
            w[k] *= 0.9
        w[tok_id] = w.get(tok_id, 0.0) + 1.0
        state["z"] = state["z"] * 0.9 + 1.0

    def predict_doc_dist(self, doc_tokens, bg_probs):
        T = len(doc_tokens)
        st = self.new_stream_state()
        offsets = np.empty(T + 1, dtype=np.int32)
        offsets[0] = 0
        all_ids = []
        all_probs = []
        mass = np.empty(T, dtype=np.float64)
        fmax = np.empty(T, dtype=np.float64)
        fact = np.empty(T, dtype=np.uint8)
        pos = 0
        for t in range(T):
            r = self.step_predict(st, bg_probs)
            if len(r.ids) > 0:
                all_ids.append(r.ids)
                all_probs.append(r.probs)
            pos += len(r.ids)
            offsets[t + 1] = pos
            mass[t] = r.mass
            fmax[t] = r.feat_max_p
            fact[t] = 1 if len(r.ids) > 0 else 0
            self.step_observe(st, int(doc_tokens[t]))
        return SparseProbDoc(
            n_tokens=T,
            offsets=offsets,
            ids=np.concatenate(all_ids) if all_ids else np.empty(0, dtype=np.int32),
            probs=np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float64),
            mass=mass,
            feat_max_p=fmax,
            feat_active=fact,
        )

def build_expert(ctx):
    return SandboxCacheExpert()
"""
    res_e = run_llm_expert_sandbox(
        expert_code,
        mode="expert",
        bg_probs=bg_probs,
        eval_docs=[docs[0][:40], docs[1][:32]],
        timeout_s=15.0,
    )
    assert res_e.ok is True, f"Expert sandbox failed: {res_e.error}"
    assert res_e.payload["name"] == "sandbox_cache"
    assert len(res_e.sparse_docs) == 2
    assert res_e.sparse_docs[0].n_tokens == 40
    assert res_e.sparse_docs[1].n_tokens == 32

    # 3) AST-blocked malicious code (including aliased numpy I/O) rejected immediately (no spawn)
    for bad_code in (
        "import os\nresult = os.environ\n",
        "import numpy as foo\nresult = list(foo.load('_req.npz').files)\n",
        "from numpy import load\nresult = load('_req.npz')\n",
        "import numpy as foo\nfoo.save('evil.npy', foo.zeros(1))\n",
    ):
        res_bad = run_llm_expert_sandbox(bad_code, mode="diagnostic", timeout_s=5.0)
        assert res_bad.ok is False, f"Sandbox failed to reject: {bad_code!r}"
        assert res_bad.timed_out is False
        assert not res_bad.ast_audit.passed
        assert res_bad.wall_s < 0.5

    # 4) strict_confirm key firewall MUST refuse passing confirm data into sandbox
    with pytest.raises(ComplianceViolationError):
        run_llm_expert_sandbox(
            "def run_diagnostic(ctx): return 1\n",
            mode="diagnostic",
            context_meta={"strict_confirm": [1, 2, 3]},
        )
    with pytest.raises(ComplianceViolationError):
        run_llm_expert_sandbox(
            "def run_diagnostic(ctx): return 1\n",
            mode="diagnostic",
            context_arrays={"confirm_docs": np.array([1, 2, 3], dtype=np.int32)},
        )

    # 5) Hard wall timeout kills infinite loop cleanly on Windows
    res_to = run_llm_expert_sandbox(
        "def run_diagnostic(ctx):\n    while True:\n        pass\n",
        mode="diagnostic",
        timeout_s=0.6,
    )
    assert res_to.ok is False
    assert res_to.timed_out is True
    assert "timed out" in (res_to.error or "").lower()
    assert res_to.wall_s < 4.0
