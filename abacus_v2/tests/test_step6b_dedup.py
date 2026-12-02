"""Unit & mathematical verification tests for Stage 6B `dedup_gate.py`.

Covers every requirement + `–§4`:
1. `compute_doc_fit_overlap` & `filter_clean_docs`: exact detection of planted verbatim fit copies
   vs partial overlaps vs clean non-copies, exact reproducibility (`0.0` ULP across runs), order
   preservation, and safe fallback when 0 docs pass `max_frac` in synthetic smoke.
2. `compute_clean_gate_metrics`: exact arithmetic verification (`<= 1e-12`) across all 5 required
   views (`raw_all`, `clean_fit_dedup`, `strict_fit_dedup`, `trim_top10_overlap`,
   `trim_top20_overlap`), incl. reading directly from a `.f32` file on disk.
3. `query_doc_ig_sparse` vs `InfiniGramStreamState`:
   - `0.0` ULP exact parity across ALL 6 output arrays (`ig_toks`, `ig_probs`, `ig_lens`,
     `ig_match_len`, `ig_cnt_eff`, `ig_top1_mass`) under uneven doc lengths, permuted
     `active_idx = [2, 0, 1]`, repeated idempotent calls, `span > max_scan` subsampling, and
     `len = 0, 1, 2` edge cases.
   - Exact edge case: suffix matches `L* >= min_match_len` where EVERY SA occurrence
     precedes `BOS` (`valid == 0`) -> MUST force `ig_lens == 0, ig_match_len == 0, ig_cnt_eff == 0.0,
     ig_top1_mass == 0.0` identically in doc and stream!
   - Exact brute-force Python oracle for empirical `ig_probs`, `sum(ig_probs[:ig_lens]) == 1.0`,
     and `ig_top1_mass == max(ig_probs)`.
   - Strict causality perturbation test across random positions.
4. Strict AST audit: zero `torch`, zero autograd/backward/index_add_/scatter_add_/argpartition,
   and zero forbidden validation/test filenames.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from abacus_v2.dedup_gate import (
    InfiniGramStreamState,
    compute_clean_gate_metrics,
    compute_doc_fit_overlap,
    filter_clean_docs,
    query_doc_ig_sparse,
)
from abacus_v2.infinigram_sa import ReversedSuffixArrayIndex


def test_fit_overlap_detection_filtering_and_reproducibility() -> None:
    """Verify exact detection of planted verbatim copies vs clean docs, filter order, and fallback."""
    V = 128
    rng = np.random.default_rng(20261127)
    fit_doc0 = rng.integers(0, 60, size=200, dtype=np.int32)
    fit_doc1 = rng.integers(0, 60, size=180, dtype=np.int32)
    sa_idx = ReversedSuffixArrayIndex([fit_doc0, fit_doc1], vocab_size=V)

    # Doc 0: exact verbatim copy of fit_doc0[:100] -> positions t=12..99 (88/100 = 0.88 exact!)
    dup_exact = fit_doc0[:100].copy()
    # Doc 1: completely disjoint token IDs [60..127] -> 0.0 overlap exact!
    clean_disjoint = rng.integers(60, V, size=100, dtype=np.int32)
    # Doc 2: 20-tok verbatim prefix copied from fit_doc1[:20] + 80 disjoint -> t=12..20 inclusive = 9/100 = 0.09!
    partial_clean = np.concatenate([fit_doc1[:20], rng.integers(60, V, size=80, dtype=np.int32)])
    # Doc 3: empty doc edge case -> 0.0
    empty_doc = np.empty(0, dtype=np.int32)
    # Doc 4: 40-tok verbatim slice copied from fit_doc1[50:90] + 60 disjoint -> t=12..40 inclusive = 29/100 = 0.29!
    partial_dup = np.concatenate([fit_doc1[50:90], rng.integers(60, V, size=60, dtype=np.int32)])

    docs = [dup_exact, clean_disjoint, partial_clean, empty_doc, partial_dup]
    ov1 = compute_doc_fit_overlap(docs, sa_idx, match_len_thresh=12, max_match_len=64)
    ov2 = compute_doc_fit_overlap(docs, sa_idx, match_len_thresh=12, max_match_len=64)
    assert np.array_equal(ov1, ov2), "compute_doc_fit_overlap is not bit-reproducible!"

    # Verify exact expected overlap fractions (strictly causal prefix d[:t] matches fit for t=12..copy_len)
    assert abs(ov1[0] - 0.88) <= 1e-12, f"Expected 0.88 for exact copy, got {ov1[0]}"
    assert ov1[1] == 0.0
    assert abs(ov1[2] - 0.09) <= 1e-12, f"Expected 0.09 for 20-tok copy, got {ov1[2]}"
    assert ov1[3] == 0.0
    assert abs(ov1[4] - 0.29) <= 1e-12, f"Expected 0.29 for 40-tok copy, got {ov1[4]}"

    # filter_clean_docs at max_frac=0.15 keeps indices [1, 2, 3], drops [0, 4]
    kept, meta = filter_clean_docs(docs, sa_idx, max_frac=0.15, match_len_thresh=12)
    assert not meta["fallback"]
    assert meta["kept_indices"] == [1, 2, 3]
    assert meta["dropped_indices"] == [0, 4]
    assert meta["n_kept_docs"] == 3 and meta["n_dropped_docs"] == 2
    assert meta["n_kept_tokens"] == 200 and meta["n_dropped_tokens"] == 200
    assert len(kept) == 3 and np.array_equal(kept[0], clean_disjoint) and np.array_equal(kept[1], partial_clean)

    # Safe fallback when 0 docs pass max_frac (e.g. all docs are verbatim copies)
    kept_fb, meta_fb = filter_clean_docs([dup_exact, partial_dup], sa_idx, max_frac=0.05, match_len_thresh=12)
    assert meta_fb["fallback"] is True
    assert meta_fb["kept_indices"] == [0, 1]
    assert len(kept_fb) == 2


def test_compute_clean_gate_metrics_exact_five_views(tmp_path: Path) -> None:
    """Verify exact arithmetic (<= 1e-12) across all 5 required gate metric views + disk `.f32` load."""
    V = 200
    rng = np.random.default_rng(777)
    fit_doc = rng.integers(0, 80, size=500, dtype=np.int32)
    sa_idx = ReversedSuffixArrayIndex([fit_doc], vocab_size=V)

    # Build 25 gate docs with controlled overlap tiers:
    # - 3 heavy dups (> 0.15): docs 0, 1, 2
    # - 4 moderate overlaps (0.05 < ov <= 0.15): docs 3, 4, 5, 6
    # - 18 strictly clean docs (ov == 0.0): docs 7..24
    gate_docs: list[np.ndarray] = []
    gate_raw: list[bytes] = []
    doc_loss_vals: list[float] = []

    for i in range(25):
        if i < 3:
            # Copy length 60, 50, 40 out of 100 -> overlaps 0.48, 0.38, 0.28 (> 0.15)
            clen = 60 - 10 * i
            d = np.concatenate([fit_doc[i * 70 : i * 70 + clen], rng.integers(80, V, size=100 - clen, dtype=np.int32)])
            loss_val = 0.25 + 0.05 * i
        elif i < 7:
            # Copy length 22, 20, 19, 18 out of 100 -> overlaps 0.10, 0.08, 0.07, 0.06 (in (0.05, 0.15])
            clen = 22 - (i - 3)
            d = np.concatenate([fit_doc[220 + (i - 3) * 30 : 220 + (i - 3) * 30 + clen], rng.integers(80, V, size=100 - clen, dtype=np.int32)])
            loss_val = 0.70 + 0.02 * i
        else:
            # Clean disjoint -> 0.0 overlap
            d = rng.integers(80, V, size=100, dtype=np.int32)
            loss_val = 0.90 + 0.01 * (i - 7)
        gate_docs.append(d)
        # Distinct byte lengths and ws token counts per doc
        words = [f"w{i}_{k}".encode("ascii") for k in range(20 + i)]
        raw_b = b" ".join(words)
        gate_raw.append(raw_b)
        doc_loss_vals.append(loss_val)

    f32_arr = np.concatenate([
        np.full(len(gate_raw[i]), doc_loss_vals[i], dtype=np.float32) for i in range(25)
    ])
    f32_path = tmp_path / "gate.f32"
    f32_arr.astype("<f4").tofile(f32_path)

    m_arr = compute_clean_gate_metrics(f32_arr, gate_raw, gate_docs, sa_idx, match_len_thresh=12)
    m_path = compute_clean_gate_metrics(f32_path, gate_raw, gate_docs, sa_idx, match_len_thresh=12)
    for k in ("raw_all", "clean_fit_dedup", "strict_fit_dedup", "trim_top10_overlap", "trim_top20_overlap"):
        assert m_arr[k] == m_path[k], f"Mismatch between array and disk .f32 on {k}"

    assert m_arr["raw_all"]["n_docs"] == 25
    assert m_arr["clean_fit_dedup"]["n_docs"] == 22  # drops docs 0, 1, 2
    assert m_arr["strict_fit_dedup"]["n_docs"] == 18  # drops docs 0..6
    assert m_arr["trim_top10_overlap"]["n_docs"] == 15  # 25 - 10
    assert m_arr["trim_top20_overlap"]["n_docs"] == 5   # 25 - 20

    # Independent manual check on clean_fit_dedup (docs 3..24)
    clean_indices = list(range(3, 25))
    exp_bytes = sum(len(gate_raw[i]) for i in clean_indices)
    exp_ws = sum(len(gate_raw[i].split()) for i in clean_indices)
    exp_nats = sum(
        float(np.full(len(gate_raw[i]), doc_loss_vals[i], dtype=np.float32).astype(np.float64).sum())
        for i in clean_indices
    )
    assert m_arr["clean_fit_dedup"]["n_bytes"] == exp_bytes
    assert m_arr["clean_fit_dedup"]["n_ws_tokens"] == exp_ws
    assert abs(m_arr["clean_fit_dedup"]["cdf_nats_per_byte"] - exp_nats / exp_bytes) <= 1e-12
    assert abs(m_arr["clean_fit_dedup"]["ws_ppl"] - math.exp(exp_nats / exp_ws)) <= 1e-11
    # Clean dedup PPL must be strictly higher than raw_all (dups had artificially low loss)
    assert m_arr["clean_fit_dedup"]["ws_ppl"] > m_arr["raw_all"]["ws_ppl"]


def test_ig_sparse_0ulp_parity_all_bos_guard_subsampling_oracle_and_causality() -> None:
    """Prove 0.0 ULP doc==stream parity, all-BOS L*>=min_l -> ig_lens==0 guard, oracle, & causality."""
    V = 64
    # Craft fit docs covering:
    # 1. Multi-continuation pattern [1,2,3,4,5,6,7] -> followed by 10 (3x) and 11 (1x)
    # 2. All-BOS-terminated suffix [20,21,22,23,24,25,26] appearing ONLY at doc ends -> L*=7, valid==0!
    # 3. High-frequency pattern [30,31,32,33,34,35,36] repeated 20x (triggers span > max_scan when max_scan=8!)
    pat_multi = [1, 2, 3, 4, 5, 6, 7]
    pat_bos = [20, 21, 22, 23, 24, 25, 26]
    pat_many = [30, 31, 32, 33, 34, 35, 36]

    fit_docs = [
        np.array(pat_multi + [10] + pat_multi + [10] + pat_multi + [10] + pat_multi + [11] + pat_bos, dtype=np.int32),
        np.array([40, 41, 42] + pat_bos, dtype=np.int32),
        np.array(sum([pat_many + [45 + (k % 3)] for k in range(20)], []), dtype=np.int32),
    ]
    sa_idx = ReversedSuffixArrayIndex(fit_docs, vocab_size=V)

    # 1. Exact empirical oracle + all-BOS guard test
    eval_doc = np.array(
        pat_multi + [12] + pat_bos + [13] + pat_many + [50, 51, 52], dtype=np.int32
    )
    res_full = query_doc_ig_sparse(eval_doc, sa_idx, min_match_len=7, max_match_len=16, max_scan=32)

    # Right after pat_multi (index t=7): L*=7, cnt_eff=4.0, toks=[10, 11], probs=[0.75, 0.25], top1=0.75
    t_multi = 7
    assert int(res_full["ig_lens"][t_multi]) == 2
    assert int(res_full["ig_match_len"][t_multi]) == 7
    assert abs(float(res_full["ig_cnt_eff"][t_multi]) - 4.0) <= 1e-12
    assert res_full["ig_toks"][t_multi, :2].tolist() == [10, 11]
    assert np.allclose(res_full["ig_probs"][t_multi, :2], [0.75, 0.25], atol=1e-14)
    assert abs(float(res_full["ig_top1_mass"][t_multi]) - 0.75) <= 1e-14

    # Right after pat_bos (index t=15): raw SA match HAS L*=7 (2 hits!), BOTH immediately precede BOS!
    # Strict guard MUST zero ALL outputs cleanly!
    t_bos = 8 + len(pat_bos)
    raw_l, raw_lo, raw_hi, raw_samp, _ = sa_idx.query_history(eval_doc[:t_bos], max_match_len=16, max_scan=32)
    assert raw_l == 7 and (raw_hi - raw_lo) == 2 and len(raw_samp) == 0
    assert int(res_full["ig_lens"][t_bos]) == 0
    assert int(res_full["ig_match_len"][t_bos]) == 0
    assert float(res_full["ig_cnt_eff"][t_bos]) == 0.0
    assert float(res_full["ig_top1_mass"][t_bos]) == 0.0
    assert np.all(res_full["ig_toks"][t_bos] == -1)
    assert np.all(res_full["ig_probs"][t_bos] == 0.0)

    # Right after pat_many with max_scan=8 (< span=20): exercises subsampled path & exact sum==1.0
    res_sub = query_doc_ig_sparse(eval_doc, sa_idx, min_match_len=7, max_match_len=16, max_scan=8)
    t_many = t_bos + 1 + len(pat_many)
    il_m = int(res_sub["ig_lens"][t_many])
    assert 1 <= il_m <= 8
    assert int(res_sub["ig_match_len"][t_many]) == 7
    assert abs(float(res_sub["ig_cnt_eff"][t_many]) - 20.0) <= 1e-12
    assert abs(float(res_sub["ig_probs"][t_many, :il_m].sum()) - 1.0) <= 1e-14
    assert abs(float(res_sub["ig_top1_mass"][t_many]) - float(res_sub["ig_probs"][t_many, :il_m].max())) <= 1e-14

    # 2. 0.0 ULP exact batch == stream parity on uneven/permuted docs (active_idx=[2,0,1]) + subsampling
    doc_a = eval_doc
    doc_b = np.array(pat_bos + [9] + pat_multi + [10], dtype=np.int32)
    doc_c = np.array(pat_many + [45] + pat_multi + [11] + pat_bos + [0, 1, 2], dtype=np.int32)
    eval_docs = [doc_a, doc_b, doc_c]
    refs = [query_doc_ig_sparse(d, sa_idx, min_match_len=7, max_match_len=16, max_scan=8) for d in eval_docs]

    stream = InfiniGramStreamState(sa_idx, min_match_len=7, max_match_len=16, max_scan=8)
    stream.reset_batch(3)
    perm_base = [2, 0, 1]
    for t in range(max(len(d) for d in eval_docs)):
        active = [s for s in perm_base if t < len(eval_docs[s])]
        idx = np.asarray(active, dtype=np.int32)
        out = stream.step_query_f64(idx)
        # Idempotence check before observe
        if t in (0, 7, t_bos, t_many):
            out2 = stream.step_query_f64(idx)
            for k in out:
                assert np.array_equal(out[k], out2[k]), f"Non-idempotent {k} at t={t}"
        for ri, slot in enumerate(active):
            rf = refs[slot]
            for k in ("ig_toks", "ig_probs", "ig_lens", "ig_match_len", "ig_cnt_eff", "ig_top1_mass"):
                assert np.array_equal(out[k][ri], rf[k][t]), f"0-ULP mismatch {k} slot={slot} t={t}"
            il = int(out["ig_lens"][ri])
            if il > 0:
                assert abs(float(out["ig_probs"][ri, :il].sum()) - 1.0) <= 1e-14
            else:
                assert int(out["ig_match_len"][ri]) == 0
                assert float(out["ig_cnt_eff"][ri]) == 0.0
                assert float(out["ig_top1_mass"][ri]) == 0.0
        stream.step_observe_batch(idx, np.asarray([int(eval_docs[s][t]) for s in active], dtype=np.int32))

    # Empty active_idx + len=0, 1, 2 doc edge cases
    empty_step = stream.step_query_f64(np.empty(0, dtype=np.int32))
    assert empty_step["ig_toks"].shape == (0, 8) and empty_step["ig_lens"].shape == (0,)
    for edge_len in (0, 1, 2):
        rf = query_doc_ig_sparse(doc_a[:edge_len], sa_idx, min_match_len=7, max_match_len=16, max_scan=8)
        assert rf["ig_toks"].shape == (edge_len, 8)
        assert rf["ig_probs"].shape == (edge_len, 8)
        assert np.all(rf["ig_lens"] == 0)
        assert np.all(rf["ig_match_len"] == 0)
        assert np.all(rf["ig_cnt_eff"] == 0.0)
        assert np.all(rf["ig_top1_mass"] == 0.0)

    # 3. Strict causality perturbation test
    for t_probe in (0, 1, 6, 7, t_bos, t_many, len(doc_a) - 1):
        mod = doc_a.copy()
        mod[t_probe] = (int(mod[t_probe]) + 5) % V
        pert = query_doc_ig_sparse(mod, sa_idx, min_match_len=7, max_match_len=16, max_scan=8)
        for k in refs[0]:
            assert np.array_equal(pert[k][: t_probe + 1], refs[0][k][: t_probe + 1]), (
                f"CAUSALITY LEAK key={k} t_probe={t_probe}"
            )


def test_dedup_gate_ast_audit() -> None:
    """Strict AST audit: zero torch/autograd/scatter/argpartition/val-test file strings."""
    src_path = Path(__file__).resolve().parents[1] / "dedup_gate.py"
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden_attrs = {
        "backward", "index_add_", "scatter_add_", "index_put_",
        "autograd", "optim", "argpartition",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden attribute `.{node.attr}` in {src_path}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            names = [a.name for a in node.names]
            if "torch" in mod or any("torch" in n for n in names):
                raise AssertionError(f"Unexpected torch import in pure-CPU {src_path}")
    for forbidden_file in ("wiki.valid.tokens", "wiki.test.tokens", "wt103.trainvalid", "wt103.traintest"):
        assert forbidden_file not in src_text, f"Forbidden eval path `{forbidden_file}` in {src_path}"
