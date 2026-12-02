"""Unit & end-to-end tests for `abacus_v2/run_epistemic_discovery.py` (Contract v2 §4.2, §5)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("epistemicevolution")

from abacus_v2 import run_epistemic_discovery as disc
from abacus_v2.epistemic_guard import (
    F32_VS_CDF_MAX_DIFF,
    SparseProbDoc,
    SparseProbRow,
)
from abacus_v2.epistemic_residual import (
    BinnedResidualMixerSpec,
    build_expert_from_spec,
    default_seed_specs,
    fit_convex_residual_mixer,
    fit_joint_simplex_residual_mixer,
    score_residual_docs,
)
from abacus_v2.epistemic_shards import REGIME_NAMES


@pytest.fixture(scope="module")
def smoke_ctx(tmp_path_factory: pytest.TempPathFactory) -> disc.DiscoveryContext:
    disc.configure_local_threads(4)
    out = tmp_path_factory.mktemp("smoke_ctx")
    return disc.prepare_discovery_context(
        base_split="64m",
        mode="smoke",
        out_dir=out,
        seed=20261201,
    )


# ---------------------------------------------------------------------------
# 1. Chained `SpecEval` probes (`stage0_guard -> shard_1..4`) & additive exactness
# ---------------------------------------------------------------------------


def test_chained_speceval_probes_stage0_and_additive_byte_weights(
    smoke_ctx: disc.DiscoveryContext,
) -> None:
    ep = disc._import_epistemic_runtime()
    evaluate_via_speceval = ep["evaluate_via_speceval"]

    def _resolve(spec: Any, _state: Any):
        if isinstance(spec, dict) and spec.get("force_noncausal"):
            class _LeakyExpert:
                name = "leaky_trap"
                family = "leaky"

                def spec_dict(self):
                    return {"family": "leaky"}

                def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
                    T = len(doc_tokens)
                    offsets = np.arange(T + 1, dtype=np.int32)
                    # Deliberately leaks future token doc_tokens[-1] into row 0!
                    ids = np.full(T, int(doc_tokens[-1]) if T > 0 else 0, dtype=np.int32)
                    probs = np.full(T, 0.5, dtype=np.float64)
                    return SparseProbDoc(
                        T, offsets, ids, probs,
                        np.full(T, 0.5, dtype=np.float64),
                        np.full(T, 0.5, dtype=np.float64),
                        np.ones(T, dtype=np.uint8),
                    )

                def new_stream_state(self):
                    return {}

                def step_predict(self, state, bg_probs):
                    return SparseProbRow(np.array([0], dtype=np.int32), np.array([0.5], dtype=np.float64), 0.5, 0.5, 1)

                def step_observe(self, state, tok_id):
                    pass

            return _LeakyExpert(), None
        return build_expert_from_spec(spec, smoke_ctx.pack), None

    se = disc.build_stage_b_speceval(
        smoke_ctx,
        resolve_expert=_resolve,
        ev_ratio=0.25,
        min_warmup=4,
        seed=20261201,
        n_workers=2,
    )

    # Verify exact chained depends_on topology
    pnames = list(se.probes.keys())
    assert pnames[0] == "stage0_guard"
    assert se.probes["stage0_guard"].is_validation is True
    assert se.probes["stage0_guard"].depends_on == ()
    expected_prev = "stage0_guard"
    w_sum = 0.0
    for sname in smoke_ctx.shard_plan.shard_names:
        pr = se.probes[sname]
        assert pr.depends_on == (expected_prev,)
        assert pr.shard_weight is not None and pr.shard_weight > 0.0
        w_sum += float(pr.shard_weight)
        expected_prev = sname
    assert abs(w_sum - 1.0) < 1e-12

    # 1a. Valid seed expert passes stage0_guard (1.0) and reconstructs full-search gain to < 1e-12
    spec0 = default_seed_specs()[0]
    res_ok = evaluate_via_speceval(se, spec0, candidate_id="ok_seed_0", force_full_eval=True)
    assert res_ok.invalid is False
    assert res_ok.exited_early is False
    assert res_ok.probe_scalars["stage0_guard"] == 1.0
    assert res_ok.score is not None

    # Independent direct full-search scoring must match SpecEval additive reconstruction to < 1e-12!
    exp0 = build_expert_from_spec(spec0, smoke_ctx.pack)
    mixer0, _ = fit_convex_residual_mixer(
        exp0, smoke_ctx.cal_docs, smoke_ctx.cal_base_tok_nlls, smoke_ctx.pack.bg_probs, n_workers=2
    )
    direct = score_residual_docs(
        exp0,
        mixer0,
        smoke_ctx.search_docs,
        smoke_ctx.search_raw_bytes,
        smoke_ctx.search_base_tok_nlls,
        smoke_ctx.pack.bg_probs,
        doc_regimes=smoke_ctx.search_regimes,
        doc_ids=smoke_ctx.search_doc_ids,
        n_workers=2,
    )
    assert abs(float(res_ok.score) - float(direct["millinats_per_byte_gain"])) < 1e-12

    for sname in smoke_ctx.shard_plan.shard_names:
        assert f"{sname}_regimes" in res_ok.meta
    assert "regime_means" in res_ok.meta
    assert "item_scores" in res_ok.meta and len(res_ok.meta["item_scores"]) == len(smoke_ctx.search_docs)
    assert "failure_traces" in res_ok.meta and len(res_ok.meta["failure_traces"]) >= 1
    assert float(res_ok.meta["eval_cpu_s"]) > 0.0
    for r, val in direct["regime_means"].items():
        assert abs(float(res_ok.meta["regime_means"][r]) - float(val)) < 1e-5

    # 1b. Non-causal trap fails closed at stage0_guard (0.0, invalid=True, exited_early=False, 0 shards run!)
    res_bad = evaluate_via_speceval(se, {"force_noncausal": True}, candidate_id="bad_leaky", force_full_eval=True)
    assert res_bad.invalid is True
    assert res_bad.exited_early is False
    assert res_bad.exit_stage == "stage0_guard"
    assert res_bad.probe_scalars["stage0_guard"] == 0.0
    assert "shard_1" not in res_bad.probe_scalars


# ---------------------------------------------------------------------------
# 2. `specialist_shard_elites` rescue via `evaluate_via_speceval`
# ---------------------------------------------------------------------------


def test_specialist_shard_elites_rescue_via_evaluate_via_speceval() -> None:
    ep = disc._import_epistemic_runtime()
    AdaptiveVOIPolicy = ep["AdaptiveVOIPolicy"]
    Probe = ep["Probe"]
    ProbeOutput = ep["ProbeOutput"]
    SpecEval = ep["SpecEval"]
    ThresholdSpec = ep["ThresholdSpec"]
    evaluate_via_speceval = ep["evaluate_via_speceval"]

    def _make_se():
        def p0(_c, _s):
            return ProbeOutput({"stage0_guard": 1.0}, cost=0.1)

        def p1(c, _s):
            return ProbeOutput(
                {"shard_1": float(c["s1"])},
                cost=10.0,
                meta={"shard_1_regimes": dict(c["r1"])},
            )

        def p2(c, _s):
            return ProbeOutput(
                {"shard_2": float(c["s2"])},
                cost=90.0,
                meta={"shard_2_regimes": dict(c["r2"]), "regime_means": dict(c["r2"])},
            )

        probes = [
            Probe("stage0_guard", fn=p0, cost_prior=0.1, is_validation=True, gate_only=True, hard_min=0.5),
            Probe("shard_1", fn=p1, cost_prior=10.0, depends_on=("stage0_guard",), shard_weight=0.1),
            Probe("shard_2", fn=p2, cost_prior=90.0, depends_on=("shard_1",), shard_weight=0.9),
        ]
        pol = AdaptiveVOIPolicy(
            exit_mode="expected_value",
            ev_ratio=0.25,
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=2),
            min_warmup=4,
            audit_rate=0.0,
        )
        return SpecEval(probes, policy=pol, min_warmup=4, seed=7)

    # Warm up two identical SpecEvals with 6 strongly correlated arms (score ~ 10..60)
    se_no_rescue = _make_se()
    se_rescue = _make_se()
    shard_elites: dict[str, dict[str, float]] = {}
    for k in range(6):
        sc = float(10 + 10 * k)
        payload = {
            "s1": sc,
            "s2": sc,
            "r1": {"short_narrative": sc, "long_repetitive": 5.0},
            "r2": {"short_narrative": sc, "long_repetitive": 5.0},
        }
        r_a = evaluate_via_speceval(se_no_rescue, payload, candidate_id=f"w{k}", force_full_eval=True)
        r_b = evaluate_via_speceval(se_rescue, payload, candidate_id=f"w{k}", force_full_eval=True)
        assert not r_a.exited_early and not r_b.exited_early
        disc._update_shard_regime_elites(shard_elites, r_b.meta)

    # Specialist candidate: terrible overall on shard_1 (-20 << tau), BUT dominates `long_repetitive` (+95 >> 5)!
    specialist = {
        "s1": -20.0,
        "s2": 30.0,
        "r1": {"short_narrative": -30.0, "long_repetitive": 95.0},
        "r2": {"short_narrative": 20.0, "long_repetitive": 95.0},
    }
    res_pruned = evaluate_via_speceval(se_no_rescue, specialist, candidate_id="spec_cand", specialist_shard_elites=None)
    assert res_pruned.exited_early is True
    assert res_pruned.exit_stage == "shard_1"

    res_saved = evaluate_via_speceval(
        se_rescue, specialist, candidate_id="spec_cand", specialist_shard_elites=shard_elites
    )
    assert res_saved.exited_early is False
    assert res_saved.meta.get("specialist_rescued") is True
    assert "shard_2" in res_saved.probe_scalars


# ---------------------------------------------------------------------------
# 3. `--mutator-mode structured` smoke, `--resume` idempotency, ZERO confirm touch
# ---------------------------------------------------------------------------


def test_structured_discovery_smoke_resume_and_zero_confirm_touch(
    smoke_ctx: disc.DiscoveryContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _poison_confirm(_ctx: Any):
        raise AssertionError("strict_confirm MUST NEVER be loaded during structured search!")

    monkeypatch.setattr(disc, "load_sealed_confirm_bundle", _poison_confirm)

    out_dir = tmp_path / "structured_run"
    res1 = disc.run_structured_discovery(
        smoke_ctx,
        out_dir=out_dir,
        generations=2,
        batch_size=3,
        seed=20261201,
        resume=False,
        n_workers=2,
        min_warmup=4,
    )
    n_seeds = len(default_seed_specs())
    assert n_seeds == 10
    assert res1["confirm_touched"] is False
    assert res1["auto_ast_niches"] is False
    assert res1["generations_completed"] == 2
    assert res1["n_total_history"] == n_seeds + 2 * 3
    assert res1["n_invalid"] == 0
    assert res1["best_search_score_mnb"] is not None
    anat = res1["search_residual_anatomy"]
    assert anat["confirm_touched"] is False
    bks = anat["buckets"]
    tok_sum = sum(bks[k]["tokens"] for k in ("repeat_lag_le_512", "repeat_lag_gt_512", "first_use_morph_cousin", "first_use_novel"))
    assert tok_sum == anat["total_tokens"]
    assert (out_dir / "best_finalists.json").is_file()
    assert (out_dir / "discovery_results.json").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "specevolve_journal.jsonl").is_file()
    assert not (out_dir / "confirm_promotion.json").exists()

    # Re-running same generations with resume=True must be 100% idempotent (0 new evals!)
    res_idem = disc.run_structured_discovery(
        smoke_ctx,
        out_dir=out_dir,
        generations=2,
        batch_size=3,
        seed=20261201,
        resume=True,
        n_workers=2,
        min_warmup=4,
    )
    assert res_idem["resumed"] is True
    assert res_idem["n_new_evals_this_call"] == 0
    assert res_idem["n_total_history"] == res1["n_total_history"]
    assert res_idem["best_candidate_id"] == res1["best_candidate_id"]
    assert abs(float(res_idem["best_search_score_mnb"]) - float(res1["best_search_score_mnb"])) < 1e-12

    # Extending generations=3 with resume=True evaluates ONLY 1 new generation (+3 evals)
    res_ext = disc.run_structured_discovery(
        smoke_ctx,
        out_dir=out_dir,
        generations=3,
        batch_size=3,
        seed=20261201,
        resume=True,
        n_workers=2,
        min_warmup=4,
    )
    assert res_ext["resumed"] is True
    assert res_ext["n_new_evals_this_call"] == 3
    assert res_ext["generations_completed"] == 3
    assert res_ext["n_total_history"] == n_seeds + 3 * 3


def test_stage_b_v2_indoc_suffix_copy_joint_simplex_and_promote_rt(
    smoke_ctx: disc.DiscoveryContext,
    tmp_path: Path,
) -> None:
    """Verify Family #6 `InDocSuffixCopyExpert`, `B in {10,12,16}`, and 4-expert `JointSimplexMixerSpec` end-to-end."""
    ep = disc._import_epistemic_runtime()
    evaluate_via_speceval = ep["evaluate_via_speceval"]

    seeds_by_name = {s["name"]: s for s in default_seed_specs()}
    lcp_spec = seeds_by_name["seed_indoc_suffix_copy"]
    comp4_spec = seeds_by_name["seed_comp_lcp_ms_py_morph"]

    # Composite fingerprint deduplicates specs that differ ONLY in unused pre-blend weights
    comp4_alt = json.loads(json.dumps(comp4_spec))
    comp4_alt["components"][0]["weight"] = 0.91
    comp4_alt["components"][1]["weight"] = 0.03
    assert disc.structured_spec_fingerprint(comp4_spec) == disc.structured_spec_fingerprint(comp4_alt)

    se = disc.build_stage_b_speceval(
        smoke_ctx,
        resolve_expert=lambda spec, _st: (build_expert_from_spec(spec, smoke_ctx.pack), None),
        ev_ratio=0.25,
        min_warmup=4,
        seed=20261201,
        n_workers=2,
        candidate_bins=(1, 4, 8, 10, 12, 16),
    )

    # 1. Single InDocSuffixCopyExpert passes stage0_guard & exact additive byte reconstruction
    res_lcp = evaluate_via_speceval(se, lcp_spec, candidate_id="v2_lcp", force_full_eval=True)
    assert res_lcp.invalid is False
    assert res_lcp.probe_scalars["stage0_guard"] == 1.0
    ex_lcp = res_lcp.meta["extra"]
    assert ex_lcp["mixer_fit_info"]["is_joint_simplex"] is False
    assert ex_lcp["mixer_fit_info"]["best_n_bins"] in (1, 4, 8, 10, 12, 16)

    # 2. 4-expert CompositeResidualExpert automatically uses JointSimplexMixerSpec & matches direct scoring < 1e-12
    res_c4 = evaluate_via_speceval(se, comp4_spec, candidate_id="v2_comp4", force_full_eval=True)
    assert res_c4.invalid is False
    assert res_c4.probe_scalars["stage0_guard"] == 1.0
    ex_c4 = res_c4.meta["extra"]
    assert ex_c4["mixer_fit_info"]["is_joint_simplex"] is True
    assert ex_c4["mixer_fit_info"]["n_experts"] == 4
    assert ex_c4["mixer_fit_info"]["best_n_bins"] in (1, 4, 8, 10, 12, 16)

    exp_c4 = build_expert_from_spec(comp4_spec, smoke_ctx.pack)
    jm_direct, _ = fit_joint_simplex_residual_mixer(
        exp_c4,
        smoke_ctx.cal_docs,
        smoke_ctx.cal_base_tok_nlls,
        smoke_ctx.pack.bg_probs,
        candidate_bins=(1, 4, 8, 10, 12, 16),
        n_workers=2,
    )
    sc_direct = score_residual_docs(
        exp_c4,
        jm_direct,
        smoke_ctx.search_docs,
        smoke_ctx.search_raw_bytes,
        smoke_ctx.search_base_tok_nlls,
        smoke_ctx.pack.bg_probs,
        doc_regimes=smoke_ctx.search_regimes,
        doc_ids=smoke_ctx.search_doc_ids,
        n_workers=2,
    )
    assert abs(float(res_c4.score) - float(sc_direct["millinats_per_byte_gain"])) < 1e-12

    # 3. Promote 4-expert JointSimplexMixerSpec finalist via run_promote_confirm -> RT=PASS + 0.0 ULP + < 2e-4!
    promo_dir = tmp_path / "promo_joint"
    promo_dir.mkdir(parents=True, exist_ok=True)
    finalists_payload = [
        {
            "candidate_id": "v2_comp4",
            "mutator_mode": "structured",
            "generation": 0,
            "role": "seed",
            "niche": disc.structured_spec_niche(comp4_spec, res_c4),
            "search_score_mnb": float(res_c4.score),
            "regime_means": dict(res_c4.meta["regime_means"]),
            "fingerprint": disc.structured_spec_fingerprint(comp4_spec),
            "mixer": ex_c4["mixer"],
            "mixer_fit_info": ex_c4["mixer_fit_info"],
            "family": "composite",
            "spec": comp4_spec,
        }
    ]
    (promo_dir / "best_finalists.json").write_text(json.dumps(finalists_payload, indent=2), encoding="utf-8")
    promo = disc.run_promote_confirm(smoke_ctx, out_dir=promo_dir, top_k=1, force_reconfirm=False, n_workers=2)
    assert promo["winner_kill_bars"]["KB_E1_full_cert"] is True
    cert = promo["finalists"][0]["cert"]
    assert cert["standalone_passed_rt"] is True
    assert cert["combined_passed_rt"] is True
    assert cert["combined_probe_max_abs_diff"] == 0.0
    assert cert["f32_vs_cdf_diff"] < F32_VS_CDF_MAX_DIFF


# ---------------------------------------------------------------------------
# 4. `--mutator-mode llm` mock-LLM `EpistemicEvolution` + AST/sandbox firewall
# ---------------------------------------------------------------------------


_MOCK_VALID_LLM_EXPERT_CODE = '''import math
import numpy as np


class DualScaleRecencyExpert:
    name = "llm_dual_scale_recency"
    family = "llm_dual_scale"

    def __init__(self, idf, g_fast=0.92, g_slow=0.996, w_bi=0.50, alpha_mass=0.78, k_max=48):
        self.idf = idf
        self.g_fast = float(g_fast)
        self.g_slow = float(g_slow)
        self.w_bi = float(w_bi)
        self.alpha_mass = float(alpha_mass)
        self.k_max = int(k_max)

    def spec_dict(self):
        return {"family": self.family, "g_fast": self.g_fast, "g_slow": self.g_slow, "w_bi": self.w_bi}

    def new_stream_state(self):
        return {"uf": {}, "us": {}, "bi": {}, "prev": -1, "sf": 1.0, "ss": 1.0}

    def step_predict(self, state, bg_probs):
        if not state["us"]:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        scores = {}
        sf = state["sf"]
        ss = state["ss"]
        for tid, v in state["uf"].items():
            scores[tid] = scores.get(tid, 0.0) + 0.55 * (v * sf) * (1.0 - self.w_bi)
        for tid, v in state["us"].items():
            scores[tid] = scores.get(tid, 0.0) + 0.45 * (v * ss) * (1.0 - self.w_bi)
        prev = state["prev"]
        if prev >= 0 and prev in state["bi"]:
            for nxt, bv in state["bi"][prev].items():
                scores[nxt] = scores.get(nxt, 0.0) + (bv * ss) * self.w_bi
        tot = sum(v for v in scores.values() if v > 0.0)
        if tot <= 1e-30:
            return SparseProbRow(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), 0.0, 0.0, 0)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k_max]
        ranked.sort(key=lambda kv: kv[0])
        ids = np.array([k for k, _ in ranked], dtype=np.int32)
        probs = np.array([(v / tot) * self.alpha_mass for _, v in ranked], dtype=np.float64)
        mass = float(probs.sum())
        if mass > 1.0:
            probs *= (1.0 - 1e-13) / mass
            mass = float(probs.sum())
        return SparseProbRow(ids, probs, mass, float(probs.max()), 1)

    def step_observe(self, state, tok_id):
        t = int(tok_id)
        state["sf"] *= self.g_fast
        state["ss"] *= self.g_slow
        if state["sf"] < 1e-100:
            s = state["sf"]
            state["uf"] = {k: v * s for k, v in state["uf"].items() if v * s > 1e-30}
            state["sf"] = 1.0
        if state["ss"] < 1e-100:
            s = state["ss"]
            state["us"] = {k: v * s for k, v in state["us"].items() if v * s > 1e-30}
            for pk in list(state["bi"].keys()):
                d = {k: v * s for k, v in state["bi"][pk].items() if v * s > 1e-30}
                if d:
                    state["bi"][pk] = d
                else:
                    del state["bi"][pk]
            state["ss"] = 1.0
        w = float(self.idf[t])
        state["uf"][t] = state["uf"].get(t, 0.0) + w / state["sf"]
        state["us"][t] = state["us"].get(t, 0.0) + w / state["ss"]
        prev = state["prev"]
        if prev >= 0:
            sub = state["bi"].get(prev)
            if sub is None:
                sub = {}
                state["bi"][prev] = sub
            sub[t] = sub.get(t, 0.0) + (1.0 + 0.5 * w) / state["ss"]
        state["prev"] = t

    def predict_doc_dist(self, doc_tokens, bg_probs):
        T = len(doc_tokens)
        offsets = np.zeros(T + 1, dtype=np.int32)
        ids_l = []
        probs_l = []
        mass = np.zeros(T, dtype=np.float64)
        fmax = np.zeros(T, dtype=np.float64)
        fact = np.zeros(T, dtype=np.uint8)
        st = self.new_stream_state()
        nnz = 0
        for t in range(T):
            row = self.step_predict(st, bg_probs)
            m = len(row.ids)
            if m > 0:
                ids_l.append(row.ids)
                probs_l.append(row.probs)
                nnz += m
            offsets[t + 1] = nnz
            mass[t] = row.mass
            fmax[t] = row.feat_max_p
            fact[t] = row.feat_active
            self.step_observe(st, int(doc_tokens[t]))
        ids_all = np.concatenate(ids_l) if ids_l else np.empty(0, dtype=np.int32)
        probs_all = np.concatenate(probs_l) if probs_l else np.empty(0, dtype=np.float64)
        return SparseProbDoc(T, offsets, ids_all, probs_all, mass, fmax, fact)


def build_expert(context):
    return DualScaleRecencyExpert(context["idf"])
'''

_MOCK_DIAG_CODE = '''import numpy as np

def run_diagnostic(context):
    n_s = int(context["n_search_docs"])
    mean_nll = float(np.mean([float(np.mean(context[f"search_base_nll_{i}"])) for i in range(n_s)]))
    return {
        "n_search_docs_seen": n_s,
        "mean_tok_nll": round(mean_nll, 4),
        "paired_champ_mean": 5.0,
        "paired_variant_mean": 6.5,
        "paired_delta": 1.5,
        "paired_regime_deltas": {
            "long_repetitive": 2.0,
            "short_dense_entity": 1.2,
        },
    }
'''


def test_llm_discovery_mock_llm_deductive_and_ast_firewall(
    smoke_ctx: disc.DiscoveryContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _poison_confirm(_ctx: Any):
        raise AssertionError("strict_confirm MUST NEVER be loaded during LLM search or diagnostics!")

    monkeypatch.setattr(disc, "load_sealed_confirm_bundle", _poison_confirm)

    # 4a. Direct adapter AST & sandbox firewall checks
    adapter = disc.AbacusResidualDomainAdapter(smoke_ctx, sandbox_shards=False, min_warmup=2)
    assert adapter.validate_candidate_code("import torch.nn as nn\ndef build_expert(c): pass") is not None
    assert adapter.validate_candidate_code("import os\ndef build_expert(c): pass") is not None
    assert adapter.validate_candidate_code("import numpy as foo\ndef build_expert(c): foo.load('x')") is not None
    assert adapter.validate_candidate_code("x = 'strict_confirm'\ndef build_expert(c): pass") is not None
    assert adapter.validate_candidate_code(_MOCK_VALID_LLM_EXPERT_CODE) is None

    ok_d, payload_d, _out_d, err_d, _wt_d = adapter.run_diagnostic(_MOCK_DIAG_CODE, [], timeout_s=15.0)
    assert ok_d is True, f"Diagnostic failed: {err_d}"
    assert payload_d["n_search_docs_seen"] > 0

    ok_bad_d, _, _, err_bad_d, _ = adapter.run_diagnostic("import os\ndef run_diagnostic(c): return os.listdir('.')", [])
    assert ok_bad_d is False
    assert "AST firewall" in (err_bad_d or "")

    # 4b. Full mock-LLM EpistemicEvolution run (deductive backbone: hypotheses -> sandbox diag -> WorkingTheory -> candidate eval)
    call_counter = {"n": 0, "design_n": 0}

    def _mock_llm_fn(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
        del system_prompt, effort
        call_counter["n"] += 1
        up = user_prompt.lower()
        # 1. Static validation repair prompt (check first!)
        if "static validation failed" in up:
            return f"HYPOTHESIS: Repaired AST-clean dual-scale recency expert\n```python\n{_MOCK_VALID_LLM_EXPERT_CODE}\n```"
        # 2. Candidate design / SpecEvolve slot (emit bad AST once to exercise repair loop, then valid expert!)
        if "design theory-driven iteration" in up or "specevolve slot" in up or "rival solver" in up:
            call_counter["design_n"] += 1
            meta_json = json.dumps(
                {
                    "parent_cid": "seed_00_recency_cache",
                    "laws_used": ["P1", "L1"],
                    "hypothesis": "Dual-timescale recency cache with fast+slow decay",
                    "predicted_overall_delta": 1.5,
                    "predicted_regime_effects": {"long_repetitive": "+2.0"},
                }
            )
            if call_counter["design_n"] == 1:
                return (
                    f"```json\n{meta_json}\n```\n"
                    "```python\nimport torch.nn as nn\ndef build_expert(context): return None\n```"
                )
            return f"```json\n{meta_json}\n```\n```python\n{_MOCK_VALID_LLM_EXPERT_CODE}\n```"
        # 3. WorkingTheory synthesis (Stage 3 — check BEFORE diagnostic keyword!)
        if "working_theory" in up or "hypothesis_verdicts" in up or "synthesize" in up:
            return json.dumps(
                {
                    "hypothesis_verdicts": [
                        {
                            "hid": "H01",
                            "status": "confirmed",
                            "verdict_note": "Paired diagnostic showed +1.5 mnb gain.",
                            "test_takeaways": {"T01": "Dual-timescale recency confirmed positive."},
                        }
                    ],
                    "working_theory": {
                        "changelog": "Confirmed dual-timescale recency signal via sandbox diagnostic.",
                        "summary": "Fast + slow recency caches capture complementary repetition timescales.",
                        "domain_physics": [
                            {"id": "P1", "claim": "Long repetitive docs retain elevated repetition past lag 128."}
                        ],
                        "confirmed_laws": [
                            {"id": "L1", "claim": "Dual-scale unigram+bigram cache reduces token NLL over single decay."}
                        ],
                        "falsified_hypotheses": [],
                        "bottleneck_diagnosis": {"long_repetitive": "Single decay timescale under-weights long-range repeats."},
                        "prediction_audit": [],
                        "open_questions": ["Can stem expansion combine with dual-scale recency?"],
                        "design_principles": ["Keep sparse top-k <= 48 and identical sequential fp64 stream order."],
                    },
                }
            )
        # 4. Hypothesis generation (Stage 1)
        if "exp_class" in up and "hypotheses" in up:
            return json.dumps(
                {
                    "hypotheses": [
                        {
                            "exp_class": "incumbent_patch",
                            "target_regimes": ["long_repetitive", "short_dense_entity"],
                            "claim": "Dual-timescale recency cache improves both bursty and long-range repetition.",
                            "falsifiable_prediction": "Paired delta > +1.0 mnb on long_repetitive.",
                            "proposed_test_idea": "Measure search token NLL distribution and paired dual-scale lift.",
                            "predicted_regime_deltas": {"long_repetitive": 2.0, "short_dense_entity": 1.2},
                            "estimated_upside": "+1.5 mnb overall",
                        }
                    ]
                }
            )
        # 5. Diagnostic script authoring (Stage 2)
        if "run_diagnostic" in up or "diagnostic" in up:
            return f"```python\n{_MOCK_DIAG_CODE}\n```"
        return f"HYPOTHESIS: Dual-scale recency cache\n```python\n{_MOCK_VALID_LLM_EXPERT_CODE}\n```"

    out_dir = tmp_path / "llm_run"
    res_llm = disc.run_llm_discovery(
        smoke_ctx,
        out_dir=out_dir,
        llm_fn=_mock_llm_fn,
        generations=1,
        batch_size=2,
        seed=20261201,
        resume=False,
        n_workers=2,
        backbone_mode="deductive",
        sandbox_shards=False,
    )
    assert res_llm["mutator_mode"] == "llm"
    assert res_llm["confirm_touched"] is False
    assert res_llm["cycles_completed"] >= 1
    assert res_llm["n_diagnostics_ok"] >= 1
    assert res_llm["theory_versions"] >= 1
    assert res_llm["best_candidate_id"] is not None
    assert call_counter["design_n"] >= 1
    assert (out_dir / "best_finalists.json").is_file()
    assert (out_dir / "discovery_results.json").is_file()
    assert not (out_dir / "confirm_promotion.json").exists()

    # Verify sandboxed-shard execution path (`sandbox_shards=True`) end-to-end on valid LLM code
    sb_adapter = disc.AbacusResidualDomainAdapter(smoke_ctx, sandbox_shards=True, min_warmup=2)
    sb_rec = sb_adapter.evaluate_candidate(_MOCK_VALID_LLM_EXPERT_CODE, "sb_eval_0", [])
    assert sb_rec.invalid is False
    assert sb_rec.score is not None

    # Undo the search-only confirm poison spy and verify LLM winner passes `--promote-confirm` RT=PASS!
    monkeypatch.undo()
    promo_llm = disc.run_promote_confirm(
        smoke_ctx,
        out_dir=out_dir,
        top_k=1,
        force_reconfirm=False,
        n_workers=2,
        confirm_loader=disc.load_sealed_confirm_bundle,
    )
    assert promo_llm["reconfirmed"] is False
    assert promo_llm["winner_kill_bars"]["KB_E1_full_cert"] is True


# ---------------------------------------------------------------------------
# 5. `--promote-confirm` refuse-overwrite guard, `--force-reconfirm`, RT=PASS, Holm
# ---------------------------------------------------------------------------


def test_promote_confirm_refuse_overwrite_force_reconfirm_rt_bootstrap_and_holm(
    smoke_ctx: disc.DiscoveryContext,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "promo_run"
    disc.run_structured_discovery(
        smoke_ctx,
        out_dir=out_dir,
        generations=1,
        batch_size=2,
        seed=20261201,
        resume=False,
        n_workers=2,
        min_warmup=4,
    )

    # Reject top_k > 3 fail-closed
    with pytest.raises(ValueError, match="top-k-promote"):
        disc.run_promote_confirm(smoke_ctx, out_dir=out_dir, top_k=4)

    # First sealed promotion (K=2 finalists -> Holm-Bonferroni active!)
    promo1 = disc.run_promote_confirm(
        smoke_ctx,
        out_dir=out_dir,
        top_k=2,
        force_reconfirm=False,
        n_workers=2,
    )
    assert promo1["reconfirmed"] is False
    assert promo1["top_k_evaluated"] == 2
    assert promo1["n_confirm_docs"] == len(smoke_ctx.partition.confirm_indices)
    assert (out_dir / "confirm_promotion.json").is_file()

    for fin in promo1["finalists"]:
        cert = fin["cert"]
        assert cert["passed"] is True
        assert cert["standalone_passed_rt"] is True
        assert cert["combined_passed_rt"] is True
        assert cert["combined_passed_causality"] is True
        assert cert["combined_passed_stream_equiv"] is True
        assert cert["standalone_probe_max_abs_diff"] == 0.0
        assert cert["combined_probe_max_abs_diff"] == 0.0
        assert cert["f32_vs_cdf_diff"] < F32_VS_CDF_MAX_DIFF
        assert fin["kill_bars"]["KB_E1_full_cert"] is True
        hb = fin["holm_bonferroni"]
        assert hb["m_finalists"] == 2
        assert hb["p_one_sided_holm"] >= hb["p_one_sided_raw"] - 1e-15

    # Second call WITHOUT --force-reconfirm MUST REFUSE before touching strict_confirm!
    confirm_calls = {"n": 0}

    def _spy_loader(c: disc.DiscoveryContext) -> disc.SealedConfirmBundle:
        confirm_calls["n"] += 1
        return disc.load_sealed_confirm_bundle(c)

    with pytest.raises(disc.ConfirmAlreadyPromotedError):
        disc.run_promote_confirm(
            smoke_ctx,
            out_dir=out_dir,
            top_k=1,
            force_reconfirm=False,
            confirm_loader=_spy_loader,
        )
    assert confirm_calls["n"] == 0

    # Explicit --force-reconfirm succeeds and logs reconfirmed=True!
    promo2 = disc.run_promote_confirm(
        smoke_ctx,
        out_dir=out_dir,
        top_k=1,
        force_reconfirm=True,
        n_workers=2,
        confirm_loader=_spy_loader,
    )
    assert confirm_calls["n"] == 1
    assert promo2["reconfirmed"] is True
    assert json.loads((out_dir / "confirm_promotion.json").read_text(encoding="utf-8"))["reconfirmed"] is True


# ---------------------------------------------------------------------------
# 6. Holm-Bonferroni & Paired Doc-Block Bootstrap Exact Math
# ---------------------------------------------------------------------------


def test_holm_bonferroni_and_paired_bootstrap_math() -> None:
    adj = disc.apply_holm_bonferroni([0.001, 0.02, 0.03])
    assert abs(adj[0] - 0.003) < 1e-12
    assert abs(adj[1] - 0.04) < 1e-12
    assert abs(adj[2] - 0.04) < 1e-12  # step-down monotonicity: max(0.04, 1*0.03) == 0.04

    # Single finalist (K=1): Holm is identity
    assert disc.apply_holm_bonferroni([0.0005]) == [0.0005]

    # Inverse survival function round-trip at z=3.0
    z_back = disc._inv_norm_sf(disc.ALPHA_Z3_ONE_SIDED)
    assert abs(z_back - 3.0) < 1e-9

    # Paired bootstrap on consistent positive improvement
    rng = np.random.default_rng(123)
    d_bytes = np.full(100, 1000, dtype=np.int64)
    base_n = np.full(100, 800.0, dtype=np.float64)
    mix_n = base_n - (12.0 + rng.normal(0.0, 2.0, size=100))  # ~ +12 mnb gain
    bt = disc.paired_doc_block_bootstrap(base_n, mix_n, d_bytes, n_resamples=2000, seed=20261201)
    assert bt["delta_millinats_per_byte"] > 10.0
    assert bt["paired_z"] > 10.0
    assert bt["p_one_sided"] < disc.ALPHA_Z3_ONE_SIDED

    # Zero-gain exact identity
    bt0 = disc.paired_doc_block_bootstrap(base_n, base_n, d_bytes, n_resamples=500, seed=20261201)
    assert bt0["delta_millinats_per_byte"] == 0.0
    assert bt0["paired_z"] == 0.0


# ---------------------------------------------------------------------------
# 7. CLI Smoke End-to-End (search-only default OFF + deferred `--promote-confirm`)
# ---------------------------------------------------------------------------


def test_cli_smoke_structured_and_promote_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_smoke"
    rc1 = disc.main(
        [
            "--mode",
            "smoke",
            "--mutator-mode",
            "structured",
            "--generations",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "20261201",
            "--out-dir",
            str(out_dir),
            "--no-resume",
            "--n-threads",
            "2",
        ]
    )
    assert rc1 == 0
    assert (out_dir / "discovery_results.json").is_file()
    assert (out_dir / "best_finalists.json").is_file()
    assert not (out_dir / "confirm_promotion.json").exists()

    rc2 = disc.main(
        [
            "--mode",
            "smoke",
            "--seed",
            "20261201",
            "--out-dir",
            str(out_dir),
            "--skip-search",
            "--promote-confirm",
            "--top-k-promote",
            "1",
            "--n-threads",
            "2",
        ]
    )
    assert rc2 == 0
    promo = json.loads((out_dir / "confirm_promotion.json").read_text(encoding="utf-8"))
    assert promo["reconfirmed"] is False
    assert promo["winner_kill_bars"]["KB_E1_full_cert"] is True


# ---------------------------------------------------------------------------
# 8. Static AST & `eval-split isolation` Firewall Audit on `run_epistemic_discovery.py`
# ---------------------------------------------------------------------------


def test_static_ast_and_abacus_firewall_audit() -> None:
    src_path = Path(__file__).resolve().parents[1] / "run_epistemic_discovery.py"
    raw = src_path.read_text(encoding="utf-8")
    low = raw.lower()

    for bad_tok in (
        "wiki.valid",
        "wiki.test",
        "enwik8",
        "traintest",
        "trainvalid",
        "torch.autograd",
        "torch.optim",
        "nn.module",
        "index_add_",
        "scatter_add_",
        "torch.topk",
    ):
        assert bad_tok not in low, f"Forbidden token {bad_tok!r} found in {src_path.name}"

    tree = ast.parse(raw)
    banned_roots = {"torch", "keras", "tensorflow", "jax", "flax", "optax", "transformers"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] not in banned_roots, f"Banned import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod not in banned_roots, f"Banned from-import {node.module}"
