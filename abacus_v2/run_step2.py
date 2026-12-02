"""End-to-end Step 2A experiment runner for Abacus v2 (local smoke & GPU full).

Certifies all 8 Step 2A arms with fail-closed 24-bit
arithmetic round-trip decoding (exit code 70 on any byte mismatch):
  1. `kn5`             (`tier0`)  — Exact BPE Suffix-Array KN-5 anchor for local `.f32` continuity
  2. `s2_a_cache`      (`tier0`)  — M1: Exact KN-6 (75-bit 2-word keys) + Whole-Article Cache/Induction
  3. `s2_b_sparse`     (`tier0`)  — M1 + M2: Model-M + SNM-Skip + Triggers + CountGatedPoE
  4. `s2_c_pmi_stand`  (`tier0`)  — M3 (`mode="raw"`): Multi-Context SPPMI-SVD (direct V-way softmax)
  5. `s2_c_pmi_blend`  (`tier0`)  — M1 + M2 + M3 (`mode="residual"`, M1-surprise-weighted)
  6. `s2_d_knn_stand`  (`tier0`)  — M4: Cluster-Major GPU Metric kNN + In-Article Hopfield (`s <= t-2`)
  7. `s2_d_full_tier0` (`tier0`)  — Flagship Strictly Tier 0: M1 + M2 + M3_res + M4 (`<= 28` scalars)
  8. `s2_e_maxent_t1`  (`tier1`)  — M1..M4 + M5a: Strictly Convex Full-Batch L-BFGS-B Residual MaxEnt

Statistical hygiene ( Rule 1 /  #2-#3):
  - `dev_docs` is split deterministically 80% / 20% by whole documents into `dev_m5_fit`
    and `dev_m5_val`.
  - ALL Tier-0 Powell tuning (`M1..M4` + PoE, strictly `<= 28 <= 30` scalars) and BOTH
    `M5a` L-BFGS-B sub-stages fit strictly on `dev_m5_fit` (completely out-of-sample vs
    `fit_docs` -> ZERO `M4` `dist=0` self-match bias!).
  - `M5a` L2 `lambda` selection and `dev_nats_per_byte` reporting for ALL 8 arms use
    disjoint `dev_m5_val` (zero `gate_docs` touch!).

CLI usage:
    python -m abacus_v2.run_step2 --mode smoke --data-dir data --out-dir <out> --device cpu
    python -m abacus_v2.run_step2 --mode full  --data-dir data --out-dir results/out --device cuda --splits m4-64m
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Support both `python -m abacus_v2.run_step2` and `python abacus_v2/run_step2.py`
if __package__ in (None, ""):
    _repo_pkg_parent = str(Path(__file__).resolve().parent.parent.parent.parent)
    if _repo_pkg_parent not in sys.path:
        sys.path.insert(0, _repo_pkg_parent)
    from abacus_v2.bpe import ByteBPE
    from abacus_v2.cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from abacus_v2.coder import CERT_FAIL_EXIT_CODE, CertificationError
    from abacus_v2.dasan import configure_determinism
    from abacus_v2.data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_m4_split,
        load_wt103_v2_64m,
    )
    from abacus_v2.eval_harness import EvalResult, evaluate_predictor
    from abacus_v2.kn5 import KN5Predictor
    from abacus_v2.logpmi_svd import LogPMIConfig, LogPMISVDPredictor
    from abacus_v2.metric_knn import MetricKNNConfig, MetricKNNPredictor
    from abacus_v2.residual_maxent import (
        ResidualMaxEntConfig,
        ResidualMaxEntPredictor,
        split_dev_docs,
    )
    from abacus_v2.sparse_skip import (
        CompositionalSparsePredictor,
        CountGatedPoE,
        SparseSkipConfig,
    )
else:
    from .bpe import ByteBPE
    from .cache_kn6 import ArticleCacheConfig, ArticleCachePredictor
    from .coder import CERT_FAIL_EXIT_CODE, CertificationError
    from .dasan import configure_determinism
    from .data_prep import (
        DataSplit,
        EncodedSplit,
        assert_training_path_only,
        build_smoke_split,
        load_m4_split,
        load_wt103_v2_64m,
    )
    from .eval_harness import EvalResult, evaluate_predictor
    from .kn5 import KN5Predictor
    from .logpmi_svd import LogPMIConfig, LogPMISVDPredictor
    from .metric_knn import MetricKNNConfig, MetricKNNPredictor
    from .residual_maxent import (
        ResidualMaxEntConfig,
        ResidualMaxEntPredictor,
        split_dev_docs,
    )
    from .sparse_skip import (
        CompositionalSparsePredictor,
        CountGatedPoE,
        SparseSkipConfig,
    )


# ---------------------------------------------------------------------------
# Step 2A Kill-Bar Constants
# ---------------------------------------------------------------------------

PAQ_M4_64M_EXCESS: float = 0.329
PAQ_M4_ASYMPTOTE: float = 0.265
TF_16M_M4_64M_EXCESS: float = 0.22529
BAR_S2_1_MAX_SPARSE: float = 0.305
BAR_S2_2_MAX_TIER0: float = 0.265
BAR_S2_2_MIN_LIFT_OVER_SPARSE: float = 0.025
BAR_S2_3A_MAX_MAXENT: float = 0.235
BAR_A_ORIGINAL_MAX: float = 0.229
BAR_S2_4_STOP_TIER0: float = 0.275
BAR_S2_4_STOP_MAXENT: float = 0.245
GLOBAL_TIER0_SCALAR_CAP: int = 30
TARGET_TIER0_SCALAR_CAP: int = 28


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _safe_log_probs_f32(probs: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.asarray(probs, dtype=np.float32), np.float32(1e-30)))


def _primary_metric(arm_rec: dict[str, Any]) -> float:
    m4 = arm_rec.get("m4_excess")
    if isinstance(m4, dict) and "excess_nats_per_byte" in m4:
        return float(m4["excess_nats_per_byte"])
    return float(arm_rec["certified_nats_per_byte"])


# ---------------------------------------------------------------------------
# Tier-0 Composable PoE Predictor (`s2_c_pmi_blend` & `s2_d_full_tier0`)
# ---------------------------------------------------------------------------

class Tier0BlendPredictor:
    """Composable Tier-0 combiner over `[s2_b_sparse, M3_res]` or `[s2_b_sparse, M3_res, M4]`.

    Uses `CountGatedPoE(..., fit_bin_scales=False)` with neutral `[1.0, 1.0, 1.0, 1.0]`
    bin anchor scales so calibrated `s2_b_sparse` is never distorted and falls back cleanly
    to exact `s2_b_sparse` (`w = [1.0, 0.0, ...]`) if extra experts do not beat `s2_b_sparse`
    strictly on `dev_m5_fit`, while keeping cumulative tuned scalars `<= 28 <= 30`.
    """

    def __init__(
        self,
        *,
        s2b: CompositionalSparsePredictor,
        m3_res: LogPMISVDPredictor,
        m4: Optional[MetricKNNPredictor] = None,
        name: str = "s2_d_full_tier0",
        poe_dev_sample_tokens: int = 16_384,
    ) -> None:
        self.s2b = s2b
        self.m3_res = m3_res
        self.m4 = m4
        self.name = name
        self.tier: str = "tier0"
        self.device: str = str(m3_res.device)
        self.poe_dev_sample_tokens = int(poe_dev_sample_tokens)
        self.vocab_size: int = int(s2b.vocab_size)

        n_exp = 3 if m4 is not None else 2
        init_w = [1.0, 0.05, 0.05] if m4 is not None else [1.0, 0.05]
        # Neutral [1, 1, 1, 1] preserves calibrated s2_b_sparse without distorting any bin!
        self.poe = CountGatedPoE(
            n_experts=n_exp,
            expert_weights=init_w,
            bin_anchor_scales=[1.0, 1.0, 1.0, 1.0],
            fit_bin_scales=False,
        )
        self.base_dev_fit_nll: float = float("nan")
        self.poe_dev_fit_nll: float = float("nan")
        self.fell_back_to_s2b: bool = False
        self.prior_scalars: int = int(s2b.n_tuned_scalars) + int(m3_res.n_tuned_scalars) + (
            int(m4.n_tuned_scalars) if m4 is not None else 0
        )
        self.n_tuned_scalars: int = self.prior_scalars + int(self.poe.n_tuned_scalars)

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        """Fit only the PoE expert weights strictly on `dev_docs` (`dev_m5_fit`)."""
        del train_docs
        self.vocab_size = int(vocab_size)
        if self.n_tuned_scalars > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(
                f"{self.name}: cumulative Tier-0 scalars {self.n_tuned_scalars} > {GLOBAL_TIER0_SCALAR_CAP}"
            )
        non_empty = [np.ascontiguousarray(d, dtype=np.int32) for d in dev_docs if len(d) > 0]
        if not non_empty:
            return

        step_d = max(1, len(non_empty) // 32)
        chosen = non_empty[::step_d]
        total_chosen = sum(len(d) for d in chosen)
        tok_stride = max(1, total_chosen // max(1, self.poe_dev_sample_tokens))

        lp_s2b_l: list[np.ndarray] = []
        lp_m3_l: list[np.ndarray] = []
        lp_m4_l: list[np.ndarray] = []
        tgt_l: list[np.ndarray] = []
        ko_l: list[np.ndarray] = []
        cl_l: list[np.ndarray] = []

        for d in chosen:
            p_s2b, ko, cl = self.s2b.predict_doc_components(d)
            q_d, lp_m3 = self.m3_res.extract_doc_keys_and_logprobs(d)
            sl = slice(0, len(d), tok_stride)
            lp_s2b_l.append(_safe_log_probs_f32(p_s2b[sl]))
            lp_m3_l.append(np.ascontiguousarray(lp_m3[sl], dtype=np.float32))
            if self.m4 is not None:
                p_m4 = self.m4.predict_doc_probs_from_keys(d, q_d)
                lp_m4_l.append(_safe_log_probs_f32(p_m4[sl]))
            tgt_l.append(d[sl])
            ko_l.append(ko[sl])
            cl_l.append(cl[sl])

        lp_s2b_all = np.concatenate(lp_s2b_l, axis=0)
        tgt_all = np.concatenate(tgt_l)
        ko_all = np.concatenate(ko_l)
        cl_all = np.concatenate(cl_l)
        experts = [lp_s2b_all, np.concatenate(lp_m3_l, axis=0)]
        if self.m4 is not None:
            experts.append(np.concatenate(lp_m4_l, axis=0))

        # Exact calibrated s2_b_sparse baseline NLL strictly on dev_m5_fit sample
        base_nll = float(
            -lp_s2b_all[np.arange(len(tgt_all)), tgt_all].astype(np.float64).mean()
        )
        poe_nll = float(
            self.poe.fit_powell(
                experts,
                tgt_all,
                ko_all,
                cl_all,
                prior_scalars=self.prior_scalars,
                max_total_scalars=GLOBAL_TIER0_SCALAR_CAP,
                maxiter=25,
                maxfev=90,
            )
        )
        self.base_dev_fit_nll = base_nll
        if poe_nll >= base_nll - 1e-6:
            w_fb = np.zeros(self.poe.n_experts, dtype=np.float64)
            w_fb[0] = 1.0
            self.poe.expert_weights = w_fb
            self.poe.bin_anchor_scales = np.ones(4, dtype=np.float64)
            self.poe_dev_fit_nll = base_nll
            self.fell_back_to_s2b = True
        else:
            self.poe_dev_fit_nll = poe_nll
            self.fell_back_to_s2b = False

    def predict_doc_tier0_full(
        self, doc_tokens: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass `(p_comb fp32 (N,V), kn_order i8, cache_len i16, q_doc fp32 (N,r))`."""
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        if len(arr) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
                np.empty((0, self.m3_res.rank), dtype=np.float32),
            )
        p_s2b, ko, cl = self.s2b.predict_doc_components(arr)
        if self.fell_back_to_s2b:
            q_doc = self.m3_res.extract_doc_keys(arr)
            return np.asarray(p_s2b, dtype=np.float32), ko, cl, q_doc
        q_doc, lp_m3 = self.m3_res.extract_doc_keys_and_logprobs(arr)
        exps = [_safe_log_probs_f32(p_s2b), lp_m3]
        if self.m4 is not None:
            p_m4 = self.m4.predict_doc_probs_from_keys(arr, q_doc)
            exps.append(_safe_log_probs_f32(p_m4))
        p_comb = self.poe.combine_logprobs(exps, ko, cl)
        return np.asarray(p_comb, dtype=np.float32), ko, cl, q_doc

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        p, _, _, _ = self.predict_doc_tier0_full(doc_tokens)
        return p

    def reset_batch(self, batch_size: int) -> None:
        self.s2b.reset_batch(batch_size)
        self.m3_res.reset_batch(batch_size)
        if self.m4 is not None:
            self.m4.reset_batch(batch_size, reset_m3=False)

    def step_predict_tier0_full(
        self, active_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass streaming `(p_comb, kn_order, cache_len, q_step)`."""
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        if len(idx) == 0:
            return (
                np.empty((0, self.vocab_size), dtype=np.float32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int16),
                np.empty((0, self.m3_res.rank), dtype=np.float32),
            )
        p_s2b, ko, cl = self.s2b.step_predict_components(idx)
        if self.fell_back_to_s2b:
            q_step = self.m3_res.step_keys_batch(idx)
            return np.asarray(p_s2b, dtype=np.float32), ko, cl, q_step
        q_step, lp_m3 = self.m3_res.step_keys_and_logprobs_batch(idx)
        exps = [_safe_log_probs_f32(p_s2b), lp_m3]
        if self.m4 is not None:
            p_m4 = self.m4.step_predict_batch_from_keys(idx, q_step)
            exps.append(_safe_log_probs_f32(p_m4))
        p_comb = self.poe.combine_logprobs(exps, ko, cl)
        return np.asarray(p_comb, dtype=np.float32), ko, cl, q_step

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        p, _, _, _ = self.step_predict_tier0_full(active_idx)
        return p

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        idx = np.ascontiguousarray(active_idx, dtype=np.int32)
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        self.s2b.step_observe_batch(idx, toks)
        if self.m4 is not None:
            self.m4.step_observe_batch(idx, toks, observe_m3=False)
        self.m3_res.step_observe_batch(idx, toks)


# ---------------------------------------------------------------------------
# Held-Out `dev_m5_val` Evaluation & Kill-Bar Scorecard
# ---------------------------------------------------------------------------

def compute_dev_nats_per_byte(
    predictor: Any,
    dev_val_docs: Sequence[np.ndarray],
    dev_val_raw: Sequence[bytes],
    *,
    max_eval_docs: int = 64,
) -> float:
    """Compute exact held-out `dev_nats_per_byte` on disjoint `dev_m5_val` (zero `gate_docs` touch)."""
    total_nll = 0.0
    total_bytes = 0
    step = max(1, len(dev_val_docs) // max(1, max_eval_docs))
    for d, raw in zip(dev_val_docs[::step], dev_val_raw[::step]):
        arr = np.ascontiguousarray(d, dtype=np.int32)
        if len(arr) == 0 or len(raw) == 0:
            continue
        probs = np.asarray(predictor.predict_doc_probs(arr), dtype=np.float32)
        p_t = np.maximum(probs[np.arange(len(arr)), arr].astype(np.float64), 1e-30)
        total_nll -= float(np.log(p_t).sum())
        total_bytes += len(raw)
    return float(total_nll / max(total_bytes, 1))


def evaluate_step2_kill_bars(
    split_name: str, arms: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compute explicit Step 2A kill-bar verdicts (`S2-1`, `S2-2`, `S2-3a`, `S2-4`)."""
    is_m4 = split_name.startswith("m4-")
    metric_name = "m4_excess_nats_per_byte" if is_m4 else "certified_nats_per_byte"

    def _m(name: str) -> Optional[float]:
        return _primary_metric(arms[name]) if name in arms else None

    v_kn5 = _m("kn5")
    v_cache = _m("s2_a_cache")
    v_sparse = _m("s2_b_sparse")
    v_pmi_s = _m("s2_c_pmi_stand")
    v_pmi_b = _m("s2_c_pmi_blend")
    v_knn_s = _m("s2_d_knn_stand")
    v_tier0 = _m("s2_d_full_tier0")
    v_maxent = _m("s2_e_maxent_t1")

    # Bar S2-1: s2_b_sparse <= 0.305 on m4-64m (beats PAQ 0.329 by >= 0.024, beats KN-5 by >= 0.093)
    s2_1: dict[str, Any] = {
        "metric": metric_name,
        "s2_b_sparse": v_sparse,
        "kn5": v_kn5,
        "margin_vs_kn5": (v_kn5 - v_sparse) if (v_kn5 is not None and v_sparse is not None) else None,
        "margin_vs_paq_0.329": (PAQ_M4_64M_EXCESS - v_sparse) if (is_m4 and v_sparse is not None) else None,
        "threshold": BAR_S2_1_MAX_SPARSE if is_m4 else None,
        "passed": (bool(v_sparse <= BAR_S2_1_MAX_SPARSE) if (is_m4 and v_sparse is not None) else None),
    }

    # Bar S2-2: s2_d_full_tier0 <= 0.265 AND (s2_b_sparse - s2_d_full_tier0) >= 0.025
    lift_over_sparse = (v_sparse - v_tier0) if (v_sparse is not None and v_tier0 is not None) else None
    s2_2: dict[str, Any] = {
        "metric": metric_name,
        "s2_d_full_tier0": v_tier0,
        "s2_b_sparse": v_sparse,
        "lift_over_sparse": lift_over_sparse,
        "threshold_abs": BAR_S2_2_MAX_TIER0 if is_m4 else None,
        "threshold_lift": BAR_S2_2_MIN_LIFT_OVER_SPARSE,
        "passed_abs": (bool(v_tier0 <= BAR_S2_2_MAX_TIER0) if (is_m4 and v_tier0 is not None) else None),
        "passed_lift": (bool(lift_over_sparse >= BAR_S2_2_MIN_LIFT_OVER_SPARSE) if lift_over_sparse is not None else None),
        "passed": (
            bool(v_tier0 <= BAR_S2_2_MAX_TIER0 and lift_over_sparse >= BAR_S2_2_MIN_LIFT_OVER_SPARSE)
            if (is_m4 and v_tier0 is not None and lift_over_sparse is not None)
            else (bool(lift_over_sparse >= BAR_S2_2_MIN_LIFT_OVER_SPARSE) if lift_over_sparse is not None else None)
        ),
    }

    # Bar S2-3a: s2_e_maxent_t1 <= 0.235 (and original Bar (a) <= 0.229)
    v_t0_anchor = v_tier0 if v_tier0 is not None else (v_pmi_b if v_pmi_b is not None else v_sparse)
    tier1_gain = (v_t0_anchor - v_maxent) if (v_t0_anchor is not None and v_maxent is not None) else None
    s2_3a: dict[str, Any] = {
        "metric": metric_name,
        "s2_e_maxent_t1": v_maxent,
        "s2_d_full_tier0": v_tier0,
        "tier0_anchor_metric": v_t0_anchor,
        "tier1_gain_over_tier0": tier1_gain,
        "gap_vs_tf_16m_0.22529": (v_maxent - TF_16M_M4_64M_EXCESS) if (is_m4 and v_maxent is not None) else None,
        "clears_original_bar_a_0.229": (bool(v_maxent <= BAR_A_ORIGINAL_MAX) if (is_m4 and v_maxent is not None) else None),
        "threshold": BAR_S2_3A_MAX_MAXENT if is_m4 else None,
        "passed": (bool(v_maxent <= BAR_S2_3A_MAX_MAXENT) if (is_m4 and v_maxent is not None) else None),
    }

    # Bar S2-4: Stop / Re-Align gate
    stop_triggered = (
        bool(v_t0_anchor > BAR_S2_4_STOP_TIER0 and v_maxent > BAR_S2_4_STOP_MAXENT)
        if (is_m4 and v_t0_anchor is not None and v_maxent is not None)
        else None
    )
    s2_4: dict[str, Any] = {
        "stop_realign_triggered": stop_triggered,
        "component_deltas": {
            "cache_over_kn5": (v_kn5 - v_cache) if (v_kn5 is not None and v_cache is not None) else None,
            "sparse_over_cache": (v_cache - v_sparse) if (v_cache is not None and v_sparse is not None) else None,
            "pmi_over_sparse": (v_sparse - v_pmi_b) if (v_sparse is not None and v_pmi_b is not None) else None,
            "knn_over_pmi_blend": (v_pmi_b - v_tier0) if (v_pmi_b is not None and v_tier0 is not None) else None,
            "maxent_over_tier0": tier1_gain,
            "pmi_standalone": v_pmi_s,
            "knn_standalone": v_knn_s,
        },
    }

    return {
        "bar_s2_1_sparse_beats_paq": s2_1,
        "bar_s2_2_tier0_breaks_asymptote": s2_2,
        "bar_s2_3a_maxent_closes_on_tf16m": s2_3a,
        "bar_s2_4_gate_decision": s2_4,
    }


def render_step2_summary_markdown(results: dict[str, Any]) -> str:
    """Render concise Markdown summary with dev vs gate nats/B, scalar counts, and S2 kill bars."""
    lines: list[str] = []
    lines.append("# Abacus v2 — Step 2A (Compositional-Retrieval-MaxEnt) Experiment Summary")
    lines.append("")
    meta = results.get("meta", {})
    lines.append(f"- **Mode**: `{meta.get('mode')}` | **Device**: `{meta.get('device')}` ({meta.get('gpu_name', 'cpu')})")
    lines.append(f"- **PyTorch**: `{meta.get('torch_version')}` | **Started UTC**: `{meta.get('started_utc')}`")
    lines.append("- **Determinism**: `TF32=False`, `use_deterministic_algorithms=True`, strict `fp32` CUDA / `fp64` CPU")
    lines.append("- **Hygiene**: Tier-0 Powell & M5a L-BFGS-B fit strictly on `dev_m5_fit` (80% of `dev_docs`); `dev` column is disjoint `dev_m5_val` (20%); zero `gate_docs` touch; zero SGD/Adam.")
    lines.append("")

    for split_name, sdata in results.get("splits", {}).items():
        lines.append(f"## Split: `{split_name}`")
        sm = sdata.get("split_manifest", {})
        lines.append(
            f"Vocab `V={sdata.get('vocab_size')}` | "
            f"fit={sm.get('fit_bytes', 0):,} B ({sm.get('fit_docs', 0)} docs) | "
            f"dev={sm.get('dev_bytes', 0):,} B ({sm.get('dev_docs', 0)} docs) | "
            f"gate={sm.get('gate_bytes', 0):,} B ({sm.get('gate_docs', 0)} docs) | "
            f"**Total Tier-0 Tuned Scalars**: `{sdata.get('total_tier0_tuned_scalars')}` (`<= 30` cap)"
        )
        lines.append("")
        is_m4 = split_name.startswith("m4-")
        if is_m4:
            lines.append("| Arm | Tier | RT | Dev nats/B | Gate nats/B | bpb | BPE PPL | M4 Excess (SE) | Δ vs KN-5 (SE) | Fit s | Cert s |")
            lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append("| Arm | Tier | RT | Dev nats/B | Gate nats/B | bpb | WS PPL | BPE PPL | Δ vs KN-5 (SE) | Fit s | Cert s |")
            lines.append("|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        arms = sdata.get("arms", {})
        for arm_name, rec in arms.items():
            rt = "PASS" if rec.get("passed_round_trip") else "FAIL"
            dn = rec.get("dev_nats_per_byte")
            dn_str = f"{float(dn):.5f}" if dn is not None else "—"
            gn = float(rec.get("certified_nats_per_byte", float("nan")))
            bpb = float(rec.get("bits_per_byte", float("nan")))
            bppl = float(rec.get("bpe_token_ppl", float("nan")))
            wppl = float(rec.get("whitespace_token_ppl", float("nan")))
            fit_s = float(rec.get("fit_secs", 0.0))
            cert_s = float(rec.get("encode_secs", 0.0)) + float(rec.get("decode_secs", 0.0))

            p_kn5 = rec.get("paired_vs_baseline")
            d_str = (
                f"{p_kn5['mean_diff_a_minus_b']:+.4f} ({p_kn5['se']:.4f})"
                if isinstance(p_kn5, dict)
                else "—"
            )

            if is_m4:
                m4 = rec.get("m4_excess") or {}
                ex = m4.get("excess_nats_per_byte")
                ex_se = m4.get("excess_se")
                ex_str = f"{ex:.5f} ({ex_se:.5f})" if ex is not None else "—"
                lines.append(
                    f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {dn_str} | {gn:.5f} | {bpb:.4f} | "
                    f"{bppl:.2f} | {ex_str} | {d_str} | {fit_s:.1f} | {cert_s:.1f} |"
                )
            else:
                lines.append(
                    f"| `{arm_name}` | `{rec.get('tier')}` | {rt} | {dn_str} | {gn:.5f} | {bpb:.4f} | "
                    f"{wppl:.2f} | {bppl:.2f} | {d_str} | {fit_s:.1f} | {cert_s:.1f} |"
                )
        lines.append("")

        kb = sdata.get("kill_bars", {})
        if kb:
            lines.append(f"### Step 2A Kill-Bar Scorecard (`{split_name}`)")
            b1 = kb.get("bar_s2_1_sparse_beats_paq", {})
            b2 = kb.get("bar_s2_2_tier0_breaks_asymptote", {})
            b3 = kb.get("bar_s2_3a_maxent_closes_on_tf16m", {})
            b4 = kb.get("bar_s2_4_gate_decision", {})
            lines.append(
                f"- **Bar S2-1 (`s2_b_sparse <= 0.305`)**: `{b1.get('passed')}` — "
                f"`s2_b_sparse={b1.get('s2_b_sparse')}`, Δ vs KN-5=`{b1.get('margin_vs_kn5')}`"
            )
            lines.append(
                f"- **Bar S2-2 (`s2_d_full_tier0 <= 0.265` & lift `>= 0.025` over sparse)**: `{b2.get('passed')}` — "
                f"`s2_d_full_tier0={b2.get('s2_d_full_tier0')}`, lift=`{b2.get('lift_over_sparse')}`"
            )
            lines.append(
                f"- **Bar S2-3a (`s2_e_maxent_t1 <= 0.235`)**: `{b3.get('passed')}` — "
                f"`s2_e_maxent_t1={b3.get('s2_e_maxent_t1')}`, Tier-1 gain=`{b3.get('tier1_gain_over_tier0')}`, "
                f"clears original Bar (a) `<=0.229`=`{b3.get('clears_original_bar_a_0.229')}`"
            )
            lines.append(f"- **Bar S2-4 (Stop/Re-Align Trigger)**: `{b4.get('stop_realign_triggered')}`")
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Split Loading & Per-Arm Checkpointed Certification
# ---------------------------------------------------------------------------

def _load_split(split_name: str, data_dir: Path, out_dir: Path, mode: str) -> DataSplit:
    """Load split strictly from training/M4 sources (enforcing eval-split isolation)."""
    del mode
    if split_name == "smoke":
        wiki_cand = data_dir / "wikitext103" / "wiki.train.tokens"
        wiki_path = wiki_cand if wiki_cand.is_file() else None
        sp = build_smoke_split(
            wiki_train_path=wiki_path,
            fit_bytes=96_000,
            dev_bytes=16_000,
            gate_bytes=16_000,
        )

        def _bound_docs(raw_list: list[bytes], max_docs: int, max_doc_bytes: int) -> list[bytes]:
            out: list[bytes] = []
            for d in raw_list[:max_docs]:
                if len(d) > max_doc_bytes:
                    cut = d.rfind(b"\n", 0, max_doc_bytes)
                    d = d[: cut + 1] if cut > 0 else d[:max_doc_bytes]
                if d:
                    out.append(d)
            return out

        sp.fit_raw = _bound_docs(sp.fit_raw, max_docs=20, max_doc_bytes=2048)
        sp.dev_raw = _bound_docs(sp.dev_raw, max_docs=10, max_doc_bytes=800)
        sp.gate_raw = _bound_docs(sp.gate_raw, max_docs=6, max_doc_bytes=768)
        sp.manifest["fit_docs"] = len(sp.fit_raw)
        sp.manifest["fit_bytes"] = sum(len(d) for d in sp.fit_raw)
        sp.manifest["dev_docs"] = len(sp.dev_raw)
        sp.manifest["dev_bytes"] = sum(len(d) for d in sp.dev_raw)
        sp.manifest["gate_docs"] = len(sp.gate_raw)
        sp.manifest["gate_bytes"] = sum(len(d) for d in sp.gate_raw)
        return sp
    if split_name == "m4-16m":
        return load_m4_split(assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz"), size="16m")
    if split_name == "m4-64m":
        return load_m4_split(assert_training_path_only(data_dir / "teacher" / "m4-bundle.tgz"), size="64m")
    if split_name == "wt103_v2_64m":
        wt_path = assert_training_path_only(data_dir / "wikitext103" / "wiki.train.tokens")
        manifest_out = out_dir / "artifacts" / "wt103_v2_64m_manifest.json"
        return load_wt103_v2_64m(wt_path, manifest_out=manifest_out)
    raise ValueError(f"Unknown split {split_name!r}; expected smoke, m4-16m, m4-64m, or wt103_v2_64m")


def _run_and_checkpoint_arm(
    predictor: Any,
    enc: EncodedSplit,
    dev_val_docs: list[np.ndarray],
    dev_val_raw: list[bytes],
    split_name: str,
    arm_name: str,
    fit_secs: float,
    out_dir: Path,
    kn5_dump_path: Optional[Path],
    extra_meta: Optional[dict[str, Any]] = None,
    causality_probes: int = 32,
) -> tuple[dict[str, Any], Path]:
    """Evaluate `dev_m5_val` + certify `gate_docs` (fail-closed exit 70) + atomic checkpoint."""
    dump_path = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
    ckpt_path = out_dir / "checkpoints" / split_name / f"{arm_name}.json"

    dev_nats_b = compute_dev_nats_per_byte(predictor, dev_val_docs, dev_val_raw)

    res: EvalResult = evaluate_predictor(
        predictor=predictor,
        docs=enc.gate_docs,
        raw_docs=enc.gate_raw,
        bpe=enc.bpe,
        split_name=split_name,
        m4_meta=enc.m4_meta,
        dump_path=dump_path,
        baseline_dump=kn5_dump_path if (kn5_dump_path is not None and arm_name != "kn5") else None,
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=causality_probes,
        verify_probe_docs=2,
        exit_on_cert_fail=True,
    )
    rec = res.to_dict()
    rec["fit_secs"] = float(fit_secs)
    rec["dev_nats_per_byte"] = float(dev_nats_b)
    rec["gate_nats_per_byte"] = float(rec["certified_nats_per_byte"])
    if extra_meta:
        rec["arm_meta"] = extra_meta

    _atomic_write_json(ckpt_path, rec)
    metric_tag = (
        f"excess={rec['m4_excess']['excess_nats_per_byte']:.5f}"
        if rec.get("m4_excess")
        else f"gate={rec['certified_nats_per_byte']:.5f}"
    )
    print(
        f"[step2] {split_name} :: {arm_name} ({rec['tier']}) — RT=PASS | dev={dev_nats_b:.5f} | "
        f"{metric_tag} | bpb={rec['bits_per_byte']:.4f} | fit={fit_secs:.1f}s | "
        f"cert={res.encode_secs + res.decode_secs:.1f}s",
        flush=True,
    )
    return rec, dump_path


def run_split(
    split_name: str,
    mode: str,
    data_dir: Path,
    out_dir: Path,
    device: str,
    results: dict[str, Any],
    *,
    skip_kn5: bool = False,
    skip_knn: bool = False,
    skip_pmi_stand: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute all 8 Step 2A arms on one split with atomic checkpoints & out-of-sample dev hygiene."""
    configure_determinism(20261123)
    vocab_size = 512 if mode == "smoke" else 16_384
    causality_probes = 6 if mode == "smoke" else 32

    print(
        f"\n========== Step 2A Split: {split_name} (mode={mode}, V={vocab_size}, device={device}) ==========",
        flush=True,
    )
    split = _load_split(split_name, data_dir, out_dir, mode)

    # 1. Deterministic lossless BPE trained strictly on fit_raw ONLY
    bpe_path = out_dir / "artifacts" / split_name / f"bpe_v{vocab_size}.json"
    if resume and bpe_path.is_file():
        bpe = ByteBPE.load(bpe_path)
        print(f"[step2] Loaded cached ByteBPE V={bpe.vocab_size} from {bpe_path}", flush=True)
    else:
        t0 = time.perf_counter()
        bpe = ByteBPE.train(b"".join(split.fit_raw), vocab_size=vocab_size)
        bpe.save(bpe_path)
        print(f"[step2] Trained ByteBPE V={bpe.vocab_size} in {time.perf_counter() - t0:.2f}s", flush=True)

    enc = split.encode_with_bpe(bpe)
    for idx, (toks, raw) in enumerate(zip(enc.gate_docs, enc.gate_raw)):
        if bpe.decode(toks) != raw:
            raise CertificationError(f"BPE encode/decode round-trip mismatch on gate doc {idx}")

    # Mandatory 80% / 20% whole-document dev split ( Rule 1 / #2-#3):
    # - dev_m5_fit: Tier-0 Powell tuning + M5a L-BFGS-B training
    # - dev_m5_val: M5a lambda selection + held-out dev_nats_per_byte for ALL 8 arms
    dev_m5_fit, dev_m5_val = split_dev_docs(enc.dev_docs, frac_fit=0.8)
    n_dev_fit = len(dev_m5_fit)
    dev_val_raw = list(enc.dev_raw[n_dev_fit:]) if len(enc.dev_raw) > n_dev_fit else list(enc.dev_raw)

    arms: dict[str, dict[str, Any]] = {}
    split_entry: dict[str, Any] = {
        "split_name": split_name,
        "vocab_size": bpe.vocab_size,
        "split_manifest": split.manifest,
        "dev_split": {
            "dev_m5_fit_docs": len(dev_m5_fit),
            "dev_m5_fit_tokens": int(sum(len(d) for d in dev_m5_fit)),
            "dev_m5_val_docs": len(dev_m5_val),
            "dev_m5_val_tokens": int(sum(len(d) for d in dev_m5_val)),
        },
        "total_tier0_tuned_scalars": 0,
        "arms": arms,
        "kill_bars": {},
    }
    results["splits"][split_name] = split_entry

    def _save_progress() -> None:
        split_entry["kill_bars"] = evaluate_step2_kill_bars(split_name, arms)
        _atomic_write_json(out_dir / "results.json", results)
        _atomic_write_text(out_dir / "summary.md", render_step2_summary_markdown(results))

    def _load_ckpt(arm_name: str) -> Optional[dict[str, Any]]:
        ckpt_p = out_dir / "checkpoints" / split_name / f"{arm_name}.json"
        dump_p = out_dir / "dumps" / f"{split_name}__{arm_name}.f32"
        if resume and ckpt_p.is_file() and dump_p.is_file():
            rec = json.loads(ckpt_p.read_text(encoding="utf-8"))
            if rec.get("passed_round_trip"):
                print(f"[resume] Loaded cached arm {split_name}::{arm_name}", flush=True)
                return rec
        return None

    # Arm 1: `kn5` anchor for local `.f32` paired SE continuity
    kn5_dump_path: Optional[Path] = out_dir / "dumps" / f"{split_name}__kn5.f32"
    if not skip_kn5:
        cached = _load_ckpt("kn5")
        if cached is not None:
            arms["kn5"] = cached
        else:
            t0 = time.perf_counter()
            kn5 = KN5Predictor(name="kn5")
            kn5.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
            fit_s = time.perf_counter() - t0
            arms["kn5"], kn5_dump_path = _run_and_checkpoint_arm(
                kn5, enc, dev_m5_val, dev_val_raw, split_name, "kn5", fit_s, out_dir,
                kn5_dump_path=None,
                extra_meta={"table_stats": kn5.table_stats},
                causality_probes=causality_probes,
            )
            del kn5
        _save_progress()
    else:
        kn5_dump_path = kn5_dump_path if kn5_dump_path.is_file() else None

    # Arm 2: `s2_a_cache` (M1: KN-6 + Whole-Article Dynamic Cache + prev_occ Induction)
    t0 = time.perf_counter()
    m1_cfg = ArticleCacheConfig.smoke() if mode == "smoke" else ArticleCacheConfig.full()
    m1 = ArticleCachePredictor(cfg=m1_cfg, name="s2_a_cache")
    m1.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    m1_fit_s = time.perf_counter() - t0
    split_entry["total_tier0_tuned_scalars"] = int(m1.n_tuned_scalars)
    cached = _load_ckpt("s2_a_cache")
    if cached is not None:
        arms["s2_a_cache"] = cached
    else:
        arms["s2_a_cache"], _ = _run_and_checkpoint_arm(
            m1, enc, dev_m5_val, dev_val_raw, split_name, "s2_a_cache", m1_fit_s, out_dir,
            kn5_dump_path=kn5_dump_path,
            extra_meta={"n_tuned_scalars": m1.n_tuned_scalars, "params": m1.params_dict()},
            causality_probes=causality_probes,
        )
    _save_progress()

    # Arm 3: `s2_b_sparse` (M1 + M2: ClassHierarchy + ModelM + SNMSkip + Triggers + CountGatedPoE)
    t0 = time.perf_counter()
    s2b_cfg = SparseSkipConfig.smoke() if mode == "smoke" else SparseSkipConfig.full()
    s2b = CompositionalSparsePredictor(cfg=s2b_cfg, m1=m1, name="s2_b_sparse")
    s2b.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2b_fit_s = m1_fit_s + (time.perf_counter() - t0)
    assert s2b.classes is not None and s2b.poe is not None
    split_entry["total_tier0_tuned_scalars"] = int(s2b.n_tuned_scalars)
    cached = _load_ckpt("s2_b_sparse")
    if cached is not None:
        arms["s2_b_sparse"] = cached
    else:
        arms["s2_b_sparse"], _ = _run_and_checkpoint_arm(
            s2b, enc, dev_m5_val, dev_val_raw, split_name, "s2_b_sparse", s2b_fit_s, out_dir,
            kn5_dump_path=kn5_dump_path,
            extra_meta={
                "n_tuned_scalars": s2b.n_tuned_scalars,
                "poe": s2b.poe.params_dict(),
                "k_levels": list(s2b.classes.k_levels),
            },
            causality_probes=causality_probes,
        )
    _save_progress()

    # Arm 4: `s2_c_pmi_stand` (M3 mode="raw" standalone; optional via --skip-pmi-stand)
    if not skip_pmi_stand:
        cached = _load_ckpt("s2_c_pmi_stand")
        if cached is not None:
            arms["s2_c_pmi_stand"] = cached
        else:
            t0 = time.perf_counter()
            m3_raw_cfg = LogPMIConfig.smoke(device=device) if mode == "smoke" else LogPMIConfig.full(device=device)
            m3_raw = LogPMISVDPredictor(cfg=m3_raw_cfg, mode="raw", classes=s2b.classes, m1=None, name="s2_c_pmi_stand")
            m3_raw.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
            m3_raw_fit_s = time.perf_counter() - t0
            arms["s2_c_pmi_stand"], _ = _run_and_checkpoint_arm(
                m3_raw, enc, dev_m5_val, dev_val_raw, split_name, "s2_c_pmi_stand", m3_raw_fit_s, out_dir,
                kn5_dump_path=kn5_dump_path,
                extra_meta={
                    "mode": "raw",
                    "rank": m3_raw.rank,
                    "n_features": int(len(m3_raw.feat_keys)),
                    "dirichlet_alpha": m3_raw.cfg.dirichlet_alpha,
                    "tau_pmi": m3_raw.tau_pmi,
                    "alpha_uni": m3_raw.alpha_uni,
                    "w_long": m3_raw.w_long,
                    "w_ema": m3_raw.w_ema,
                    "n_tuned_scalars": m3_raw.n_tuned_scalars,
                },
                causality_probes=causality_probes,
            )
            del m3_raw
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        _save_progress()

    # Arm 5: `s2_c_pmi_blend` (M1 + M2 + M3 mode="residual")
    t0 = time.perf_counter()
    m3_res_cfg = LogPMIConfig.smoke(device=device) if mode == "smoke" else LogPMIConfig.full(device=device)
    m3_res = LogPMISVDPredictor(cfg=m3_res_cfg, mode="residual", classes=s2b.classes, m1=m1, name="m3_res")
    m3_res.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    m3_res_fit_s = time.perf_counter() - t0

    poe_sample = 1_024 if mode == "smoke" else 16_384
    t_b3 = time.perf_counter()
    s2c_blend = Tier0BlendPredictor(
        s2b=s2b, m3_res=m3_res, m4=None, name="s2_c_pmi_blend", poe_dev_sample_tokens=poe_sample
    )
    s2c_blend.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
    s2c_blend_fit_s = s2b_fit_s + m3_res_fit_s + (time.perf_counter() - t_b3)
    split_entry["total_tier0_tuned_scalars"] = int(s2c_blend.n_tuned_scalars)
    cached = _load_ckpt("s2_c_pmi_blend")
    if cached is not None:
        arms["s2_c_pmi_blend"] = cached
    else:
        arms["s2_c_pmi_blend"], _ = _run_and_checkpoint_arm(
            s2c_blend, enc, dev_m5_val, dev_val_raw, split_name, "s2_c_pmi_blend", s2c_blend_fit_s, out_dir,
            kn5_dump_path=kn5_dump_path,
            extra_meta={
                "cumulative_tier0_scalars": s2c_blend.n_tuned_scalars,
                "fell_back_to_s2b": s2c_blend.fell_back_to_s2b,
                "base_dev_fit_nll": s2c_blend.base_dev_fit_nll,
                "poe_dev_fit_nll": s2c_blend.poe_dev_fit_nll,
                "m3_res_n_features": int(len(m3_res.feat_keys)),
                "m3_res_tau": m3_res.tau_pmi,
                "m3_res_alpha_uni": m3_res.alpha_uni,
                "m3_res_w_long": m3_res.w_long,
                "m3_res_w_ema": m3_res.w_ema,
                "poe": s2c_blend.poe.params_dict(),
            },
            causality_probes=causality_probes,
        )
    _save_progress()

    m4: Optional[MetricKNNPredictor] = None
    s2d_full: Optional[Tier0BlendPredictor] = None
    if not skip_knn:
        del s2c_blend
        s2c_blend_ref: Optional[Tier0BlendPredictor] = None
        # Arm 6: `s2_d_knn_stand` (M4: Cluster-Major GPU Metric kNN + In-Article Hopfield)
        t0 = time.perf_counter()
        m4_cfg = MetricKNNConfig.smoke(device=device) if mode == "smoke" else MetricKNNConfig.full(device=device)
        m4 = MetricKNNPredictor(cfg=m4_cfg, m3=m3_res, name="s2_d_knn_stand")
        m4.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
        m4_fit_s = m3_res_fit_s + (time.perf_counter() - t0)
        cached = _load_ckpt("s2_d_knn_stand")
        if cached is not None:
            arms["s2_d_knn_stand"] = cached
        else:
            arms["s2_d_knn_stand"], _ = _run_and_checkpoint_arm(
                m4, enc, dev_m5_val, dev_val_raw, split_name, "s2_d_knn_stand", m4_fit_s, out_dir,
                kn5_dump_path=kn5_dump_path,
                extra_meta={
                    "n_db": m4.n_db,
                    "n_clusters": m4.n_clusters_actual,
                    "n_probe": m4.cfg.n_probe,
                    "top_k": m4.cfg.top_k,
                    "stopword_cap": m4.cfg.stopword_cap,
                    "n_stopwords": int(m4.is_stopword.sum()),
                    "w_e1": m4.w_e1,
                    "w_e2": m4.w_e2,
                    "tau_knn": m4.tau_knn,
                    "tau_hop": m4.tau_hop,
                    "mix_hop": m4.mix_hop,
                    "eps_uni": m4.eps_uni,
                    "n_tuned_scalars": m4.n_tuned_scalars,
                },
                causality_probes=causality_probes,
            )
        _save_progress()

        # Arm 7: `s2_d_full_tier0` (Flagship Strictly Tier 0: M1 + M2 + M3_res + M4)
        t_b4 = time.perf_counter()
        s2d_full = Tier0BlendPredictor(
            s2b=s2b, m3_res=m3_res, m4=m4, name="s2_d_full_tier0", poe_dev_sample_tokens=poe_sample
        )
        s2d_full.fit(enc.fit_docs, dev_m5_fit, bpe.vocab_size)
        s2d_full_fit_s = s2b_fit_s + m4_fit_s + (time.perf_counter() - t_b4)
        split_entry["total_tier0_tuned_scalars"] = int(s2d_full.n_tuned_scalars)
        if s2d_full.n_tuned_scalars > GLOBAL_TIER0_SCALAR_CAP:
            raise AssertionError(
                f"Tier-0 scalar budget exceeded: {s2d_full.n_tuned_scalars} > {GLOBAL_TIER0_SCALAR_CAP}"
            )
        cached = _load_ckpt("s2_d_full_tier0")
        if cached is not None:
            arms["s2_d_full_tier0"] = cached
        else:
            arms["s2_d_full_tier0"], _ = _run_and_checkpoint_arm(
                s2d_full, enc, dev_m5_val, dev_val_raw, split_name, "s2_d_full_tier0", s2d_full_fit_s, out_dir,
                kn5_dump_path=kn5_dump_path,
                extra_meta={
                    "total_tier0_tuned_scalars": s2d_full.n_tuned_scalars,
                    "fell_back_to_s2b": s2d_full.fell_back_to_s2b,
                    "base_dev_fit_nll": s2d_full.base_dev_fit_nll,
                    "poe_dev_fit_nll": s2d_full.poe_dev_fit_nll,
                    "poe": s2d_full.poe.params_dict(),
                },
                causality_probes=causality_probes,
            )
        _save_progress()
        base_for_m5a: Tier0BlendPredictor = s2d_full
        base_fit_s: float = s2d_full_fit_s
        m5a_anchor_name = "s2_b_sparse" if s2d_full.fell_back_to_s2b else "s2_d_full_tier0"
    else:
        s2c_blend_ref = s2c_blend
        base_for_m5a = s2c_blend
        base_fit_s = s2c_blend_fit_s
        m5a_anchor_name = "s2_b_sparse" if s2c_blend.fell_back_to_s2b else "s2_c_pmi_blend"
        print(
            f"[step2] {split_name} :: --skip-knn active -> anchoring s2_e_maxent_t1 on {m5a_anchor_name} "
            f"(dev_m5_fit NLL: s2b={s2c_blend.base_dev_fit_nll:.5f}, blend={s2c_blend.poe_dev_fit_nll:.5f})",
            flush=True,
        )

    # Arm 8: `s2_e_maxent_t1` (Tier 1: Strictly Convex Full-Batch L-BFGS-B Residual MaxEnt)
    cached = _load_ckpt("s2_e_maxent_t1")
    if cached is not None:
        arms["s2_e_maxent_t1"] = cached
    else:
        t0 = time.perf_counter()
        m5a_cfg = ResidualMaxEntConfig.smoke(device=device) if mode == "smoke" else ResidualMaxEntConfig.full(device=device)
        m5a = ResidualMaxEntPredictor(
            cfg=m5a_cfg,
            base_predictor=base_for_m5a,
            m3=m3_res,
            classes=s2b.classes,
            name="s2_e_maxent_t1",
        )
        # Pass full enc.dev_docs; ResidualMaxEntPredictor deterministically splits 80% dev_m5_fit / 20% dev_m5_val!
        m5a.fit(enc.fit_docs, enc.dev_docs, bpe.vocab_size)
        m5a_fit_s = base_fit_s + (time.perf_counter() - t0)
        arms["s2_e_maxent_t1"], _ = _run_and_checkpoint_arm(
            m5a, enc, dev_m5_val, dev_val_raw, split_name, "s2_e_maxent_t1", m5a_fit_s, out_dir,
            kn5_dump_path=kn5_dump_path,
            extra_meta={
                "m5a_anchor": m5a_anchor_name,
                "skip_knn": bool(skip_knn),
                "use_class_sparse": m5a.use_class_sparse,
                "use_within_sparse": m5a.use_within_sparse,
                "use_flat_dense": m5a.use_flat_dense,
                "diagnostics": m5a.fit_diagnostics,
            },
            causality_probes=causality_probes,
        )
        del m5a

    del base_for_m5a, s2d_full, s2c_blend_ref, m4, m3_res, s2b, m1
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    _save_progress()
    return split_entry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Abacus v2 Step 2A (Compositional-Retrieval-MaxEnt) runner.")
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits (default: smoke for --mode smoke; m4-64m for --mode full).",
    )
    p.add_argument("--skip-kn5", action="store_true", help="Skip KN-5 anchor arm (not recommended).")
    p.add_argument(
        "--skip-knn",
        action="store_true",
        help="Skip M4 kNN arms (s2_d_knn_stand & s2_d_full_tier0) and anchor M5a on best of s2_c_pmi_blend/s2_b_sparse on dev_m5_fit.",
    )
    p.add_argument(
        "--skip-pmi-stand",
        action="store_true",
        help="Skip standalone raw M3 arm (s2_c_pmi_stand).",
    )
    p.add_argument("--skip-tf", action="store_true", help="Accepted no-op for runner CLI parity.")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and re-run from scratch.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    configure_determinism(20261123)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.splits:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    elif args.mode == "smoke":
        splits = ["smoke"]
    else:
        splits = ["m4-64m"]

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    results: dict[str, Any] = {
        "meta": {
            "step": "step2a",
            "mode": args.mode,
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "finished_utc": None,
            "splits_requested": splits,
            "skip_knn": bool(args.skip_knn),
            "skip_pmi_stand": bool(args.skip_pmi_stand),
            "determinism": {
                "allow_tf32": False,
                "cudnn_allow_tf32": False,
                "use_deterministic_algorithms": True,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            },
        },
        "splits": {},
    }

    t_all = time.perf_counter()
    try:
        for sp_name in splits:
            run_split(
                split_name=sp_name,
                mode=args.mode,
                data_dir=data_dir,
                out_dir=out_dir,
                device=device,
                results=results,
                skip_kn5=args.skip_kn5,
                skip_knn=args.skip_knn,
                skip_pmi_stand=args.skip_pmi_stand,
                resume=not args.no_resume,
            )
    except CertificationError as exc:
        print(f"abacus-v2 step2a: CERTIFICATION FAILED (exit {CERT_FAIL_EXIT_CODE}): {exc}", file=sys.stderr)
        return CERT_FAIL_EXIT_CODE

    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    results["meta"]["total_wall_secs"] = round(time.perf_counter() - t_all, 3)
    _atomic_write_json(out_dir / "results.json", results)
    summary_md = render_step2_summary_markdown(results)
    _atomic_write_text(out_dir / "summary.md", summary_md)
    print(f"\n[step2] Complete in {results['meta']['total_wall_secs']:.2f}s -> {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
