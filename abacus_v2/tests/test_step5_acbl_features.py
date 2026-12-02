"""Unit & mathematical verification tests for Step 5 `acbl_features.py`.

Covers every requirement + :
1. `0.0` ULP exact batch == stream parity (`extract_doc_eval_features_f64` vs `ACBLStreamState`)
   across uneven document lengths, permuted `active_idx = [2, 0, 1]`, repeated idempotent
   `step_features_f64` calls, and `len = 0, 1, 2` edge cases — verifying ALL 7 output arrays.
2. Strict causality perturbation test: mutating `doc_tokens[t]` changes ZERO outputs at step `t`
   across random positions (including `t = 0, 1, 2`, post-sentence-reset, and post-window).
3. `t = 0, 1` exact `ind_lens == 0`, `a_f64 == 0`, `sum(ind_probs) == 1.0` when `ind_lens > 0`,
   and exact `t - d < 2 -> sim_2 = 0.0` zero-wrap check (against direct reference implementation).
4. Central finite-difference gradient check (`eps = 1e-6`, `fp64`) of `accumulate_state_adjoints_f64`
   + `scatter_batch_grad_csr_f64` (`< 1e-8` relative error across multi-doc batches with multiple
   sentence resets, early `subj_cnt in {0, 1, 2, 3, 4}`, and lagged bilinear states `BILIN_STATE_IDX`).
5. `compute_corpus_attn_cache_f16` CPU Numba vs tiled PyTorch (`_compute_corpus_attn_cache_torch`)
   tolerance parity (plus real CUDA parity when available) and AST forbidden-pattern audit.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import torch

from abacus_v2.acbl_features import (
    ATTN_HEAD_PARAMS,
    BILIN_STATE_IDX,
    EMA_RHOS,
    N_STATE_CHANNELS,
    Z_DIM,
    ACBLStreamState,
    _compute_corpus_attn_cache_torch,
    _normalize_u_rows_f64,
    accumulate_state_adjoints_f64,
    build_flat_corpus,
    build_vocab_syntax_tables,
    compute_corpus_attn_cache_f16,
    compute_doc_batch_states_f32,
    compute_doc_batch_states_f64,
    extract_doc_eval_features_f64,
    scatter_batch_grad_csr_f64,
)


def _make_synthetic_vocab_and_docs(seed: int = 20261126) -> tuple[list[bytes], list[np.ndarray]]:
    """Build a realistic BPE-like byte vocab with punctuation, delimiters, headings, multi-word merges."""
    vocab: list[bytes] = [
        b"the ",         # 0: lower word
        b"was ",         # 1: lower word
        b"were ",        # 2: lower word
        b"The ",         # 3: upper start
        b". ",           # 4: sentence end (punct)
        b". The ",       # 5: multi-word merge + sentence end + alnum
        b", and ",       # 6: multi-word merge + comma
        b"\" ",          # 7: quote
        b"( ",           # 8: open paren
        b") ",           # 9: close paren
        b"[ ",           # 10: open bracket
        b"] ",           # 11: close bracket
        b"= = ",         # 12: heading start + eq
        b" = \n",        # 13: newline + eq + sentence end
        b"1945 ",        # 14: digits
        b"ship ",        # 15: content word
        b"battle ",      # 16: content word
        b"king ",        # 17: content word
        b"! ",           # 18: exclamation sentence end
        b"? ",           # 19: question sentence end
    ]
    # Pad up to V = 64 with varied subwords/words
    for i in range(len(vocab), 64):
        if i % 3 == 0:
            vocab.append(f"tok{i} ".encode("ascii"))
        elif i % 3 == 1:
            vocab.append(f"Sub{i}".encode("ascii"))
        else:
            vocab.append(f"w{i} x ".encode("ascii"))

    rng = np.random.default_rng(seed)
    docs: list[np.ndarray] = []
    # Mix short, medium, and long docs containing headings, quotes, parens, sentence resets, and repeats
    lengths = [25, 64, 180, 95, 220]
    for ln in lengths:
        arr = rng.integers(0, len(vocab), size=ln, dtype=np.int32)
        # Inject explicit heading + quotes + parens + repeated 4-gram induction pattern
        arr[0] = 12  # "= = "
        arr[1] = 3   # "The "
        arr[2] = 15  # "ship "
        arr[3] = 13  # " = \n"
        arr[4] = 7   # '" '
        arr[5] = 8   # '( '
        arr[6] = 16  # 'battle '
        arr[7] = 9   # ') '
        arr[8] = 7   # '" '
        arr[9] = 4   # '. '
        if ln > 40:
            arr[10:15] = np.array([3, 15, 1, 16, 4], dtype=np.int32)
            arr[30:35] = np.array([3, 15, 1, 16, 4], dtype=np.int32)
        docs.append(arr)
    return vocab, docs


def test_stream_vs_doc_0ulp_parity_uneven_permuted_and_edge_cases() -> None:
    """Exact 0.0-ULP parity across ALL 7 feature arrays under uneven docs + permuted active_idx=[2,0,1]."""
    vocab, docs = _make_synthetic_vocab_and_docs(101)
    V = len(vocab)
    d_u = 16
    W = 32
    tables = build_vocab_syntax_tables(vocab, docs)
    rng = np.random.default_rng(202)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)
    U_attn_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)

    # 3 uneven docs (including length > W to exercise window wrap)
    eval_docs = [docs[2][:110], docs[0][:25], docs[4][:155]]
    ref_list = [
        extract_doc_eval_features_f64(d, tables, U_f64, U_attn_f64, attn_window=W, rep_window=W)
        for d in eval_docs
    ]

    # Check FlatCorpus z_f16 matches fp64 cast bit-identically and batch states match doc s_f64
    corpus = build_flat_corpus(eval_docs, tables, rep_window=W)
    for di, d in enumerate(eval_docs):
        t0, t1 = int(corpus.doc_starts[di]), int(corpus.doc_starts[di + 1])
        assert np.array_equal(corpus.z_f16[t0:t1], ref_list[di]["z_f64"].astype(np.float16))
        tb, dsb, srb, spb, scb, _ = corpus.slice_doc_batch(di, di + 1)
        s64_b = compute_doc_batch_states_f64(tb, dsb, srb, spb, scb, U_f64)
        assert np.array_equal(s64_b, ref_list[di]["s_f64"])
        s32_b = compute_doc_batch_states_f32(tb, dsb, srb, spb, scb, U_f64.astype(np.float32))
        assert float(np.max(np.abs(s32_b.astype(np.float64) - s64_b))) <= 1e-5

    # Stream all 3 uneven docs with permuted active_idx order [2, 0, 1]
    stream = ACBLStreamState(tables, U_f64, U_attn_f64, attn_window=W, rep_window=W)
    stream.reset_batch(3)
    perm_base = [2, 0, 1]
    max_t = max(len(d) for d in eval_docs)

    for t in range(max_t):
        active = [slot for slot in perm_base if t < len(eval_docs[slot])]
        idx = np.asarray(active, dtype=np.int32)
        out = stream.step_features_f64(idx)
        # Idempotence check: calling step_features_f64 a second time before observe is bit-identical
        if t in (0, 1, 5, 40):
            out2 = stream.step_features_f64(idx)
            for k in out:
                assert np.array_equal(out[k], out2[k]), f"Non-idempotent step_features_f64 on {k}"

        for row_i, slot in enumerate(active):
            ref = ref_list[slot]
            for k in ("z_f64", "s_f64", "s_lag_f64", "a_f64", "ind_lens"):
                assert np.array_equal(out[k][row_i], ref[k][t]), (
                    f"0-ULP mismatch key={k} slot={slot} t={t}: "
                    f"max_diff={np.max(np.abs(out[k][row_i] - ref[k][t]))}"
                )
            il = int(out["ind_lens"][row_i])
            assert np.array_equal(out["ind_toks"][row_i, :il], ref["ind_toks"][t, :il])
            assert np.array_equal(out["ind_probs"][row_i, :il], ref["ind_probs"][t, :il])
            if il > 0:
                assert abs(float(out["ind_probs"][row_i, :il].sum()) - 1.0) <= 1e-13

        toks = np.asarray([int(eval_docs[slot][t]) for slot in active], dtype=np.int32)
        stream.step_observe_batch(idx, toks)

    # Edge cases: len = 0, 1, 2 docs
    for edge_len in (0, 1, 2):
        de = eval_docs[0][:edge_len]
        rf = extract_doc_eval_features_f64(de, tables, U_f64, U_attn_f64, attn_window=W, rep_window=W)
        assert rf["z_f64"].shape == (edge_len, Z_DIM)
        assert rf["s_f64"].shape == (edge_len, N_STATE_CHANNELS, d_u)
        assert rf["s_lag_f64"].shape == (edge_len, 3, d_u)
        assert rf["a_f64"].shape == (edge_len, 2, d_u)
        assert rf["ind_lens"].shape == (edge_len,)
        if edge_len > 0:
            assert np.all(rf["ind_lens"] == 0)
            assert np.all(rf["a_f64"] == 0.0)


def test_strict_causality_and_head2_zero_wrap_reference() -> None:
    """Perturbing w_t changes ZERO features at step t; t=0,1 empty; t-d<2 has sim_2 == 0.0 exact."""
    vocab, docs = _make_synthetic_vocab_and_docs(303)
    V = len(vocab)
    d_u = 12
    W = 16
    tables = build_vocab_syntax_tables(vocab, docs)
    rng = np.random.default_rng(404)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)
    U_attn_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)
    U_hat = _normalize_u_rows_f64(U_attn_f64)

    doc = docs[2][:60].copy()
    base = extract_doc_eval_features_f64(doc, tables, U_f64, U_attn_f64, attn_window=W, rep_window=W)

    # 1. Strict causality perturbation across key positions (t=0, 1, 2, post-reset, mid, post-W)
    for t_probe in (0, 1, 2, 4, 10, 18, 35, 59):
        mod = doc.copy()
        mod[t_probe] = (int(mod[t_probe]) + 7) % V
        pert = extract_doc_eval_features_f64(mod, tables, U_f64, U_attn_f64, attn_window=W, rep_window=W)
        for k in base:
            assert np.array_equal(pert[k][: t_probe + 1], base[k][: t_probe + 1]), (
                f"CAUSALITY LEAK at key={k}, t_probe={t_probe}!"
            )

    # 2. Independent brute-force Python oracle for Head 1 & Head 2 confirming t-d<2 -> sim_2=0.0 (zero wrap!)
    assert base["ind_lens"][0] == 0 and base["ind_lens"][1] == 0
    assert np.all(base["a_f64"][:2] == 0.0)
    (tau1, gam1), (tau2, gam2) = ATTN_HEAD_PARAMS
    for t in (2, 3, 5, 17, 25):
        nc = min(W, t - 1)
        s1_arr = np.empty(nc, dtype=np.float64)
        s2_arr = np.empty(nc, dtype=np.float64)
        for d in range(1, nc + 1):
            s1 = float(np.dot(U_hat[doc[t - 1]], U_hat[doc[t - d - 1]]))
            # Explicit rule: sim_2 = 0.0 when t - d < 2 (NEVER negative wrap to doc[-1]!)
            s2 = float(np.dot(U_hat[doc[t - 2]], U_hat[doc[t - d - 2]])) if (t - d >= 2) else 0.0
            s1_arr[d - 1] = tau1 * s1 - gam1 * math.log(float(d))
            s2_arr[d - 1] = tau2 * (0.65 * s1 + 0.35 * s2) - gam2 * math.log(float(d))
        p1 = np.exp(s1_arr - s1_arr.max())
        p1 /= p1.sum()
        p2 = np.exp(s2_arr - s2_arr.max())
        p2 /= p2.sum()
        exp_a0 = sum(p1[d - 1] * U_attn_f64[doc[t - d]] for d in range(1, nc + 1))
        exp_a1 = sum(p2[d - 1] * U_attn_f64[doc[t - d]] for d in range(1, nc + 1))
        assert float(np.max(np.abs(base["a_f64"][t, 0] - exp_a0))) <= 1e-13
        assert float(np.max(np.abs(base["a_f64"][t, 1] - exp_a1))) <= 1e-13


def test_state_adjoint_and_csr_scatter_finite_difference_exact() -> None:
    """Central finite-diff check (<1e-8 rel err) of EMA + sentence-reset + count_t subject-pool adjoints."""
    vocab, docs = _make_synthetic_vocab_and_docs(505)
    V = len(vocab)
    d_u = 8
    tables = build_vocab_syntax_tables(vocab, docs)

    # Craft 3 docs specifically exercising subj_cnt in {0, 1, 2, 3, 4}, consecutive sentence resets, and boundaries
    d0 = np.array([4, 15, 4, 15, 16, 4, 15, 16, 17, 4, 15, 16, 17, 0, 1, 2, 13, 3, 15], dtype=np.int32)
    d1 = np.array([12, 13, 7, 15, 8, 16, 9, 17, 0, 1, 18, 2, 3], dtype=np.int32)
    d2 = np.array([15], dtype=np.int32)  # 1-token doc edge case
    batch_docs = [d0, d1, d2]
    corpus = build_flat_corpus(batch_docs, tables, rep_window=16)
    tok_b, ds_b, sr_b, sp_b, sc_b, _ = corpus.slice_doc_batch(0, len(batch_docs))
    B_tok = len(tok_b)

    # Verify all early subject counts {0, 1, 2, 3, 4} are hit in our test batch
    assert set(sc_b.tolist()) == {0, 1, 2, 3, 4}

    rng = np.random.default_rng(606)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)
    W_add = rng.standard_normal((B_tok, N_STATE_CHANNELS, d_u)).astype(np.float64)
    W_bilin_lag = rng.standard_normal((B_tok, 3, d_u)).astype(np.float64)

    def _objective(U_in: np.ndarray) -> float:
        s = compute_doc_batch_states_f64(tok_b, ds_b, sr_b, sp_b, sc_b, U_in)
        # Build exact lagged bilinear states (0 at each doc_start, else s[t-1, BILIN_STATE_IDX])
        s_lag = np.zeros((B_tok, 3, d_u), dtype=np.float64)
        for di in range(len(ds_b) - 1):
            t0, t1 = int(ds_b[di]), int(ds_b[di + 1])
            if t1 - t0 > 1:
                for bi, ch in enumerate(BILIN_STATE_IDX):
                    s_lag[t0 + 1 : t1, bi, :] = s[t0 : t1 - 1, ch, :]
        return float(np.sum(W_add * s) + np.sum(W_bilin_lag * s_lag))

    # Analytic gradient via accumulate_state_adjoints_f64 + scatter_batch_grad_csr_f64
    g_tok = np.zeros((B_tok, d_u), dtype=np.float64)
    accumulate_state_adjoints_f64(W_add, W_bilin_lag, ds_b, sr_b, sp_b, sc_b, g_tok)
    grad_u = np.zeros((V + 1, d_u), dtype=np.float64)
    scatter_batch_grad_csr_f64(tok_b, g_tok, grad_u)

    # Check central finite differences across EVERY nonzero entry of grad_u (and random zero rows!)
    eps = 1e-6
    num_grad = np.zeros_like(grad_u)
    active_toks = sorted(set(tok_b.tolist()) | {0, V})
    for v in active_toks:
        for j in range(d_u):
            U_p = U_f64.copy()
            U_m = U_f64.copy()
            U_p[v, j] += eps
            U_m[v, j] -= eps
            num_grad[v, j] = (_objective(U_p) - _objective(U_m)) / (2.0 * eps)

    sub_an = grad_u[active_toks]
    sub_nu = num_grad[active_toks]
    rel_err = float(np.linalg.norm(sub_an - sub_nu) / max(np.linalg.norm(sub_nu), 1e-12))
    assert rel_err < 1e-8, f"Adjoint finite-diff rel_err too large: {rel_err:.3e}"
    # Exact directional derivative check (machine precision on linear operator)
    dU = rng.standard_normal(U_f64.shape).astype(np.float64)
    lhs = float(np.sum(grad_u * dU))
    rhs = _objective(U_f64 + dU) - _objective(U_f64)
    assert abs(lhs - rhs) / max(abs(rhs), 1e-12) < 1e-13
    # Unused token rows must remain exact 0.0
    unused = [v for v in range(V + 1) if v not in set(tok_b.tolist())]
    assert np.all(grad_u[unused] == 0.0)


def test_corpus_attn_cache_torch_vs_numba_parity_and_ast_audit() -> None:
    """Verify tiled PyTorch induction cache matches CPU Numba within fp16 tolerance + zero forbidden ops."""
    vocab, docs = _make_synthetic_vocab_and_docs(707)
    V = len(vocab)
    d_u = 24
    W = 32
    tables = build_vocab_syntax_tables(vocab, docs)
    corpus = build_flat_corpus(docs, tables, rep_window=W)
    rng = np.random.default_rng(808)
    U_f64 = rng.standard_normal((V + 1, d_u)).astype(np.float64)

    a_numba = compute_corpus_attn_cache_f16(
        corpus.tok_ids, corpus.doc_starts, U_f64, attn_window=W, device="cpu"
    )
    a_torch_cpu = _compute_corpus_attn_cache_torch(
        corpus.tok_ids, corpus.doc_starts, U_f64, attn_window=W, device="cpu", chunk_tokens=64
    )
    assert a_numba.dtype == np.float16 and a_torch_cpu.dtype == np.float16
    assert a_numba.shape == (corpus.n_tokens, 2, d_u)
    max_diff = float(np.max(np.abs(a_numba.astype(np.float32) - a_torch_cpu.astype(np.float32))))
    assert max_diff <= 5e-3, f"Numba vs tiled Torch fp16 mismatch: {max_diff:.4e}"

    if torch.cuda.is_available():
        a_cuda = compute_corpus_attn_cache_f16(
            corpus.tok_ids, corpus.doc_starts, U_f64, attn_window=W, device="cuda"
        )
        max_diff_cu = float(np.max(np.abs(a_numba.astype(np.float32) - a_cuda.astype(np.float32))))
        assert max_diff_cu <= 5e-3, f"Numba vs CUDA fp16 mismatch: {max_diff_cu:.4e}"

    # Verify doc-level eval a_f64 matches compute_corpus_attn_cache_f16 when cast to fp16
    for di, d in enumerate(docs):
        t0, t1 = int(corpus.doc_starts[di]), int(corpus.doc_starts[di + 1])
        ev = extract_doc_eval_features_f64(d, tables, U_f64, U_f64, attn_window=W, rep_window=W)
        assert np.array_equal(ev["a_f64"].astype(np.float16), a_numba[t0:t1])

    # Strict AST audit: zero autograd / backward / nn.Module / torch.optim / index_add_ / scatter_add_
    src_path = Path(__file__).resolve().parents[1] / "acbl_features.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_attrs = {"backward", "index_add_", "scatter_add_", "index_put_", "autograd", "optim"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden attribute `.{node.attr}` in {src_path}")
        if isinstance(node, ast.ImportFrom) and node.module and any(
            bad in node.module for bad in ("torch.autograd", "torch.optim", "torch.nn")
        ):
            raise AssertionError(f"Forbidden import `{node.module}` in {src_path}")
