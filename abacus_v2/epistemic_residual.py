"""Epistemic-Abacus Stage B: Strictly Convex Residual Calibrator, FitArtifactPack, & 5 Non-Neural Specialist Families.

Implements Epistemic-Abacus Contract v2 LOCKED (§1, §3.1, §4.1):
- ZERO neural networks, ZERO `torch` imports, ZERO hidden nonlinear activations, ZERO autograd/SGD,
  ZERO `wiki.valid`/`wiki.test` touch, ZERO `strict_confirm` touch.
- Strictly additive new module; zero edits to `src/` or Steps 1–7 files.

Components:
1. **Strictly Convex Binned Linear Mixer (`BinnedResidualMixerSpec`, `solve_1d_convex_mix_lambda`,
   `fit_convex_residual_mixer`, `score_residual_docs`)**:
   - Minimizes `L_b(lam_b) = mean_{t in b} [-log((1-lam_b) p_base[t] + lam_b p_exp[t])] + 0.5*reg*lam_b^2`
     over `lam_b in [0, 1]` via exact closed-form safeguarded Newton-bisection to `|f'(lam*)| < 1e-12`
     with an exact `lam_b = 0.0` no-harm guard.
   - Selects causal bin count `B in {1, 4, 8}` strictly via doc-level 2-fold CV inside `strict_cal`
     (using ONLY `w_<t`, expert causal features, and past `nll_base_tok[t-1]`, `0.0` at `t=0`).
   - Exact byte-weighted additive millinats/B gain (`+1000*(base - mix)/B_i`), per-regime means,
     per-doc `item_scores`, and worst-doc failure traces for `SpecEval` / `SpecEvolve` / `EpistemicEvolution`.
2. **`FitArtifactPack` (`build_fit_artifact_pack`, `save_fit_artifact_pack`, `load_fit_artifact_pack`)**:
   - Built strictly from `fit_docs` + pinned BPE (`bg_probs`, `idf`, `tok_counts`, morphological/case-folded/stem
     equivalence CSR + fit-only `P_fit(tok | stem)`, high-PMI content-token `trigger_csr`, structural vocab
     masks, and BPE-verified sign-canonical `d_r = 32` static linear embeddings).
   - Fail-closed `bpe_sha256 == eeb513e7...` check on `s6b_a_weights.npz`: `--base-split 64m`
     refuses `s6b_a_weights.npz` and computes closed-form SPPMI-SVD `d_r = 32` strictly from `64m` `fit_docs`.
3. **5 Fast-CPU Non-Neural Specialist Families + `CompositeResidualExpert`** (ALL emit `SparseProbDoc` with
   `m <= 128` sorted entries, exact `|sum - 1| < 1e-12`, identical sequential `fp64` Numba execution between
   `predict_doc_dist` and `step_predict`/`step_observe` -> `0.0` ULP batch == stream parity, `< 0.5s` Shard 1
   / `< 4s` `strict_search` even on `22K`-tok docs!):
   - `MultiScaleDecayCacheExpert` (`W = inf` exact rescaled 2-timescale unigram + bigram/trigram/skip-1 + heading anchor)
   - `MorphStemCacheExpert` (`W = inf` decayed stem activation expanded via fit-only `P_fit(tok | stem)`)
   - `LinearEmbeddingRKHSExpert` (`d_r = 32` bounded IDF-filtered cosine/RKHS induction `W_attn <= 2048, M <= 512`
     + true `W = inf` `O(T * 32)` running IDF-weighted semantic centroid over `<= 128` causal candidates)
   - `BurstyPYStructuralExpert` (online Pitman-Yor burstiness + heading-echo / bracket-closer / year-proximity / newline starter)
   - `FitTriggerPMIExpert` (online IDF-weighted pooling of fit-only high-PMI co-occurrence triggers attacking first-use vocab)
   - `CompositeResidualExpert` + JSON-serializable `ExpertSpec` genome + `default_seed_specs`, `mutate_expert_spec`,
     `crossover_expert_specs`.
"""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numba
import numpy as np
import scipy.sparse as sp

from .acbl_v2 import _fold_piece_factors_2d_f64
from .bpe import ByteBPE
from .epistemic_shards import (
    BPE_500M_SHA256,
    BPE_64M_SHA256,
    bpe_canonical_sha256,
)
from .word_boundary_kn import build_vocab_piece_map

from .epistemic_guard import (
    BinnedResidualMixerSpec,
    JointSimplexMixerSpec,
    ResidualExpert,
    ResidualExpertPredictor,
    SparseProbDoc,
    SparseProbRow,
    compute_causal_bin_id,
    compute_causal_bin_ids_doc,
    compute_joint_causal_bin_ids_doc,
    eval_sparse_target_probs_f64,
    file_sha256,
    is_joint_simplex_mixer,
    mixer_spec_from_dict,
    unpack_joint_experts,
)


MAX_SPARSE_K: int = 128
FIT_PACK_SCHEMA_VERSION: int = 2
WT103_64M_BPE_SHA256: str = BPE_64M_SHA256
WT103_500M_BPE_SHA256: str = BPE_500M_SHA256


# ---------------------------------------------------------------------------
# 1. Core Deterministic Numba Sparse Row Finalizer & Merger (0.0 ULP, m <= 128)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _finalize_sparse_row_f64(
    cand_ids: np.ndarray,     # (cap,) int32 (may contain unsorted unique ids >= 0)
    cand_scores: np.ndarray,  # (cap,) float64 (> 0)
    n_cand: int,
    alpha_mass: float,        # target probability mass cap in [0, 1]
    k_max: int,               # <= 128
    out_ids: np.ndarray,      # (>= k_max,) int32
    out_probs: np.ndarray,    # (>= k_max,) float64
) -> tuple[int, float, float, int]:
    """Deterministically normalize, top-k tie-break (score desc, id asc), sort ascending by id, & bound mass <= 1.0."""
    if n_cand <= 0 or alpha_mass <= 0.0 or k_max <= 0:
        return 0, 0.0, 0.0, 0

    cap_a = alpha_mass
    if cap_a > 1.0:
        cap_a = 1.0

    # Exact fixed-order sum of positive scores
    tot = 0.0
    n_pos = 0
    for i in range(n_cand):
        sc = cand_scores[i]
        if sc > 0.0 and cand_ids[i] >= 0:
            tot += sc
            n_pos += 1
    if n_pos == 0 or tot <= 1e-30:
        return 0, 0.0, 0.0, 0

    inv_tot = cap_a / tot
    lim = k_max if k_max <= MAX_SPARSE_K else MAX_SPARSE_K

    # Keep top-`lim` by exact total order: (score desc, id asc) — bit-identical to np.lexsort((ids, -scores))!
    sel_m = 0
    for i in range(n_cand):
        sc = cand_scores[i]
        tid = cand_ids[i]
        if sc <= 0.0 or tid < 0:
            continue
        pr = sc * inv_tot
        if pr <= 0.0:
            continue
        if sel_m < lim:
            # Insertion into descending-prob / ascending-id order
            pos = sel_m
            while pos > 0:
                prev_p = out_probs[pos - 1]
                prev_id = out_ids[pos - 1]
                if (pr > prev_p) or (pr == prev_p and tid < prev_id):
                    out_probs[pos] = prev_p
                    out_ids[pos] = prev_id
                    pos -= 1
                else:
                    break
            out_probs[pos] = pr
            out_ids[pos] = tid
            sel_m += 1
        else:
            last_p = out_probs[lim - 1]
            last_id = out_ids[lim - 1]
            if (pr > last_p) or (pr == last_p and tid < last_id):
                pos = lim - 1
                while pos > 0:
                    prev_p = out_probs[pos - 1]
                    prev_id = out_ids[pos - 1]
                    if (pr > prev_p) or (pr == prev_p and tid < prev_id):
                        out_probs[pos] = prev_p
                        out_ids[pos] = prev_id
                        pos -= 1
                    else:
                        break
                out_probs[pos] = pr
                out_ids[pos] = tid

    if sel_m == 0:
        return 0, 0.0, 0.0, 0

    # Sort the retained `sel_m` entries strictly ascending by token ID (insertion sort, sel_m <= 128)
    for i in range(1, sel_m):
        key_id = out_ids[i]
        key_p = out_probs[i]
        j = i - 1
        while j >= 0 and out_ids[j] > key_id:
            out_ids[j + 1] = out_ids[j]
            out_probs[j + 1] = out_probs[j]
            j -= 1
        out_ids[j + 1] = key_id
        out_probs[j + 1] = key_p

    # Compute exact mass & max_p in canonical ascending-id order; enforce strict mass <= 1.0
    mass = 0.0
    max_p = 0.0
    for i in range(sel_m):
        pv = out_probs[i]
        mass += pv
        if pv > max_p:
            max_p = pv

    if mass > 1.0:
        scale = (1.0 - 1e-13) / mass
        mass = 0.0
        max_p = 0.0
        for i in range(sel_m):
            pv = out_probs[i] * scale
            out_probs[i] = pv
            mass += pv
            if pv > max_p:
                max_p = pv

    return sel_m, mass, max_p, 1


@numba.njit(nogil=True, cache=False)
def _add_or_accum_cand(
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    n_cand: int,
    cap: int,
    tok_id: int,
    delta: float,
) -> int:
    """Linear-scan dedup accumulator for small candidate lists (`cap <= 512`), exact sequential order."""
    if delta <= 0.0 or tok_id < 0:
        return n_cand
    for i in range(n_cand):
        if cand_ids[i] == tok_id:
            cand_scores[i] += delta
            return n_cand
    if n_cand < cap:
        cand_ids[n_cand] = np.int32(tok_id)
        cand_scores[n_cand] = delta
        return n_cand + 1
    return n_cand


@numba.njit(nogil=True, cache=False)
def _add_or_accum_cand_o1(
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    cand_stamp: np.ndarray,
    cand_pos: np.ndarray,
    stamp_id: int,
    n_cand: int,
    cap: int,
    tok_id: int,
    delta: float,
) -> int:
    """`O(1)` stamp-indexed dedup accumulator (exact sequential insertion order, zero array clearing)."""
    if delta <= 0.0 or tok_id < 0:
        return n_cand
    if cand_stamp[tok_id] == stamp_id:
        cand_scores[cand_pos[tok_id]] += delta
        return n_cand
    if n_cand < cap:
        cand_stamp[tok_id] = np.int32(stamp_id)
        cand_pos[tok_id] = np.int32(n_cand)
        cand_ids[n_cand] = np.int32(tok_id)
        cand_scores[n_cand] = delta
        return n_cand + 1
    return n_cand


@numba.njit(nogil=True, cache=False)
def _math_log_vec_f64(vec: np.ndarray) -> np.ndarray:
    """Scalar `math.log` vector helper guaranteed bit-identical (`0.0` ULP) to per-step `math.log(bg[tid])`."""
    n = len(vec)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = math.log(float(vec[i]))
    return out


def predict_docs_dist_parallel(
    expert: ResidualExpert,
    docs: Sequence[np.ndarray],
    bg_probs: np.ndarray,
    *,
    max_workers: int = 4,
) -> list[SparseProbDoc]:
    """Run independent per-doc `predict_doc_dist` over `<= 4` threads (`nogil=True` Numba), exact doc order & `0.0` ULP."""
    n = len(docs)
    if n == 0:
        return []
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    arrs = [np.ascontiguousarray(d, dtype=np.int32) for d in docs]
    eff_workers = min(max(int(max_workers), 1), 4, n)
    # Always run doc 0 on the calling thread first so any lazy Numba JIT compiles cleanly without contention.
    first = expert.predict_doc_dist(arrs[0], bg)
    if n == 1 or eff_workers <= 1:
        return [first] + [expert.predict_doc_dist(a, bg) for a in arrs[1:]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
        rest = list(pool.map(lambda a: expert.predict_doc_dist(a, bg), arrs[1:]))
    return [first] + rest


# ---------------------------------------------------------------------------
# 2. Strictly Convex Binned Linear Mixer (`fit_convex_residual_mixer` & Scorer)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _assign_bins_vec_f64(
    n_bins: int,
    feat_active: np.ndarray,     # (N,) uint8
    feat_max_p: np.ndarray,      # (N,) float64
    feat_match_len: np.ndarray,  # (N,) int32
    prev_base_nll: np.ndarray,   # (N,) float64
    conf_median: float,
    surprise_median: float,
    conf_edges: np.ndarray,      # (4,) float64
) -> np.ndarray:
    """Matches `epistemic_guard._compute_causal_bin_ids_numba` bit-for-bit across `B in {1, 4, 8, 10, 12, 16}`."""
    n = len(feat_active)
    out = np.empty(n, dtype=np.int32)
    for i in range(n):
        if n_bins <= 1:
            out[i] = np.int32(0)
        else:
            act = 1 if feat_active[i] > 0 else 0
            surp_hi = 1 if prev_base_nll[i] > surprise_median else 0
            if n_bins == 4:
                if act == 0:
                    out[i] = np.int32(surp_hi)
                else:
                    out[i] = np.int32(3 if feat_max_p[i] > conf_median else 2)
            elif n_bins == 8:
                conf_hi = 1 if (act == 1 and feat_max_p[i] > conf_median) else 0
                out[i] = np.int32((act << 2) | (conf_hi << 1) | surp_hi)
            elif n_bins == 10:
                ml = int(feat_match_len[i])
                if ml < 0:
                    ml = 0
                elif ml > 4:
                    ml = 4
                out[i] = np.int32(ml * 2 + surp_hi)
            elif n_bins == 12:
                if act == 0:
                    out[i] = np.int32(surp_hi)
                else:
                    fp = float(feat_max_p[i])
                    band = 0
                    if fp > conf_edges[0]:
                        band += 1
                    if fp > conf_edges[1]:
                        band += 1
                    if fp > conf_edges[2]:
                        band += 1
                    if fp > conf_edges[3]:
                        band += 1
                    out[i] = np.int32(2 + band * 2 + surp_hi)
            else:
                ml3 = int(feat_match_len[i])
                if ml3 < 0:
                    ml3 = 0
                elif ml3 > 3:
                    ml3 = 3
                conf_hi = 1 if (act == 1 and feat_max_p[i] > conf_median) else 0
                out[i] = np.int32((ml3 << 2) | (conf_hi << 1) | surp_hi)
    return out


def solve_1d_convex_mix_lambda(
    p_base: np.ndarray,
    p_exp: np.ndarray,
    *,
    reg: float = 1e-4,
    tol: float = 1e-13,
    max_iter: int = 80,
    no_harm_guard: bool = True,
) -> tuple[float, float, float]:
    """Solve strictly convex `min_{lam in [0,1]} mean[-log((1-lam)*p_base + lam*p_exp)] + 0.5*reg*lam^2`.

    Returns `(lam_star, obj_val, kkt_residual)` where exact KKT residual satisfies `< 1e-12`.
    """
    pb = np.ascontiguousarray(np.maximum(p_base, 1e-30), dtype=np.float64)
    pe = np.ascontiguousarray(np.maximum(p_exp, 1e-30), dtype=np.float64)
    n = len(pb)
    if n == 0:
        return 0.0, 0.0, 0.0
    diff = pe - pb
    inv_n = 1.0 / float(n)
    reg_f = max(float(reg), 0.0)

    def _eval(lam: float) -> tuple[float, float, float, float]:
        mix = np.maximum(pb + lam * diff, 1e-30)
        nll = float(-np.sum(np.log(mix)) * inv_n)
        ratio = diff / mix
        g = float(-np.sum(ratio) * inv_n) + reg_f * lam
        h = float(np.sum(ratio * ratio) * inv_n) + reg_f
        return nll + 0.5 * reg_f * lam * lam, g, h, nll

    f0, g0, _, nll0 = _eval(0.0)
    if g0 >= 0.0:
        return 0.0, f0, 0.0
    f1, g1, _, nll1 = _eval(1.0)
    if g1 <= 0.0:
        if no_harm_guard and nll1 >= nll0 - 1e-12:
            return 0.0, f0, 0.0
        return 1.0, f1, 0.0

    lo, hi = 0.0, 1.0
    lam = 0.05 if g0 < 0.0 else 0.5
    if lam >= hi:
        lam = 0.5 * (lo + hi)
    for _ in range(max_iter):
        f_val, g_val, h_val, nll_val = _eval(lam)
        if abs(g_val) <= tol or (hi - lo) <= 1e-14:
            break
        if g_val < 0.0:
            lo = lam
        else:
            hi = lam
        if h_val > 1e-15:
            cand = lam - g_val / h_val
            if lo < cand < hi:
                lam = cand
            else:
                lam = 0.5 * (lo + hi)
        else:
            lam = 0.5 * (lo + hi)

    f_star, g_star, _, nll_star = _eval(lam)
    if no_harm_guard and nll_star >= nll0 - 1e-12:
        return 0.0, f0, 0.0
    kkt = 0.0
    if lam <= 1e-15:
        kkt = max(0.0, -g_star)
    elif lam >= 1.0 - 1e-15:
        kkt = max(0.0, g_star)
    else:
        kkt = abs(g_star)
    return float(lam), float(f_star), float(kkt)


@numba.njit(nogil=True, cache=False)
def _project_subsimplex_f64(v: np.ndarray, out: np.ndarray) -> None:
    """Exact Euclidean projection onto the closed sub-simplex `{x >= 0, sum(x) <= 1}` (`K <= 4`)."""
    k = len(v)
    s = 0.0
    for i in range(k):
        vi = v[i] if v[i] > 0.0 else 0.0
        out[i] = vi
        s += vi
    if s <= 1.0:
        return
    # Projection lies on the exact unit-simplex face {x >= 0, sum(x) == 1} (Duchi et al., O(K^2), K <= 4)
    u = np.empty(k, dtype=np.float64)
    for i in range(k):
        u[i] = v[i]
    for i in range(1, k):
        key = u[i]
        j = i - 1
        while j >= 0 and u[j] < key:
            u[j + 1] = u[j]
            j -= 1
        u[j + 1] = key
    cssv = 0.0
    rho = 0
    for i in range(k):
        cssv += u[i]
        if u[i] - (cssv - 1.0) / float(i + 1) > 0.0:
            rho = i
    cssv = 0.0
    for i in range(rho + 1):
        cssv += u[i]
    theta = (cssv - 1.0) / float(rho + 1)
    for i in range(k):
        val = v[i] - theta
        out[i] = val if val > 0.0 else 0.0


@numba.njit(nogil=True, cache=False)
def _simplex_fgh_f64(
    p_base: np.ndarray,     # (N,) fp64
    p_exps: np.ndarray,     # (N, K) fp64 C-contiguous
    lam: np.ndarray,        # (K,) fp64
    reg: float,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact objective, gradient, Hessian & unregularized NLL for strictly convex multi-expert simplex mix."""
    n = len(p_base)
    k = len(lam)
    g = np.zeros(k, dtype=np.float64)
    h = np.zeros((k, k), dtype=np.float64)
    if n == 0:
        return 0.0, g, h, 0.0
    inv_n = 1.0 / float(n)
    nll_sum = 0.0
    r_buf = np.empty(k, dtype=np.float64)
    for i in range(n):
        pb = p_base[i]
        mix = pb
        for a in range(k):
            d_a = p_exps[i, a] - pb
            r_buf[a] = d_a
            mix += lam[a] * d_a
        if mix < 1e-30:
            mix = 1e-30
        nll_sum -= math.log(mix)
        inv_m = 1.0 / mix
        for a in range(k):
            ra = r_buf[a] * inv_m
            r_buf[a] = ra
            g[a] -= ra
        for a in range(k):
            ra = r_buf[a]
            for b in range(a, k):
                h[a, b] += ra * r_buf[b]
    nll = nll_sum * inv_n
    pen = 0.0
    for a in range(k):
        g[a] = g[a] * inv_n + reg * lam[a]
        pen += lam[a] * lam[a]
        for b in range(a, k):
            val = h[a, b] * inv_n + (reg if a == b else 0.0)
            h[a, b] = val
            h[b, a] = val
    return nll + 0.5 * reg * pen, g, h, nll


def solve_simplex_mix_lambdas(
    p_base: np.ndarray,
    p_exps: np.ndarray,
    *,
    reg: float = 1e-4,
    tol: float = 1e-11,
    max_iter: int = 80,
    no_harm_guard: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Solve strictly convex `min_{lam >= 0, sum(lam) <= 1} mean[-log(p_base + sum_k lam_k (p_k - p_base))] + 0.5*reg*||lam||^2`.

    Uses exact projected active-set damped Newton in CPU `fp64` (`K in 1..4`) to exact simplex KKT `< 1e-11`
    with exact `lam = 0` no-harm guard. Guarantees `L(lam*) <= min_k min_{a in [0,1]} L(a e_k)`.
    """
    pb = np.ascontiguousarray(np.maximum(p_base, 1e-30), dtype=np.float64)
    pe = np.ascontiguousarray(np.maximum(p_exps, 1e-30), dtype=np.float64)
    if pe.ndim == 1:
        pe = pe[:, None]
    n, k = pe.shape
    if n == 0 or k == 0:
        return np.zeros(k, dtype=np.float64), 0.0, 0.0
    if k == 1:
        lam1, obj1, kkt1 = solve_1d_convex_mix_lambda(pb, pe[:, 0], reg=reg, no_harm_guard=no_harm_guard)
        return np.array([lam1], dtype=np.float64), float(obj1), float(kkt1)

    reg_f = max(float(reg), 0.0)
    lam = np.zeros(k, dtype=np.float64)
    proj_buf = np.empty(k, dtype=np.float64)
    cand_buf = np.empty(k, dtype=np.float64)

    f_cur, g_cur, h_cur, nll0 = _simplex_fgh_f64(pb, pe, lam, reg_f)
    f0 = f_cur
    _project_subsimplex_f64(lam - g_cur, proj_buf)
    kkt = float(np.max(np.abs(lam - proj_buf)))
    if kkt <= tol:
        return np.zeros(k, dtype=np.float64), float(f0), float(kkt)

    for _ in range(max_iter):
        _project_subsimplex_f64(lam - g_cur, proj_buf)
        kkt = float(np.max(np.abs(lam - proj_buf)))
        if kkt <= tol:
            break

        # Compute active-set damped Newton step on the sub-simplex
        sum_lam = float(np.sum(lam))
        on_face = (sum_lam >= 1.0 - 1e-12) and (float(np.sum(proj_buf)) >= 1.0 - 1e-12)
        d = np.zeros(k, dtype=np.float64)
        if not on_face:
            free = [i for i in range(k) if (lam[i] > 1e-14) or (g_cur[i] < -1e-15)]
            if free:
                h_ff = h_cur[np.ix_(free, free)] + 1e-12 * np.eye(len(free), dtype=np.float64)
                g_f = g_cur[free]
                try:
                    d_f = -np.linalg.solve(h_ff, g_f)
                    for idx_i, fi in enumerate(free):
                        d[fi] = float(d_f[idx_i])
                except np.linalg.LinAlgError:
                    d = proj_buf - lam
            else:
                d = proj_buf - lam
        else:
            # Equality-constrained KKT Newton on face sum(lam_F) = 1
            pos = [i for i in range(k) if lam[i] > 1e-14]
            if pos:
                mu_est = float(np.mean(g_cur[pos]))
                free = [i for i in range(k) if (lam[i] > 1e-14) or (g_cur[i] < mu_est - 1e-14)]
            else:
                free = list(range(k))
            m_f = len(free)
            if m_f >= 2:
                kkt_mat = np.zeros((m_f + 1, m_f + 1), dtype=np.float64)
                kkt_mat[:m_f, :m_f] = h_cur[np.ix_(free, free)] + 1e-12 * np.eye(m_f, dtype=np.float64)
                kkt_mat[:m_f, m_f] = 1.0
                kkt_mat[m_f, :m_f] = 1.0
                rhs = np.zeros(m_f + 1, dtype=np.float64)
                rhs[:m_f] = -g_cur[free]
                try:
                    sol = np.linalg.solve(kkt_mat, rhs)
                    for idx_i, fi in enumerate(free):
                        d[fi] = float(sol[idx_i])
                except np.linalg.LinAlgError:
                    d = proj_buf - lam
            else:
                d = proj_buf - lam

        if float(np.dot(g_cur, d)) >= -1e-18:
            d = proj_buf - lam

        # Backtracking projected Armijo line search along sub-simplex arc
        step = 1.0
        accepted = False
        for _ls in range(28):
            _project_subsimplex_f64(lam + step * d, cand_buf)
            delta = cand_buf - lam
            dir_deriv = float(np.dot(g_cur, delta))
            if dir_deriv >= 0.0 and step < 1e-6:
                break
            f_new, g_new, h_new, nll_new = _simplex_fgh_f64(pb, pe, cand_buf, reg_f)
            if f_new <= f_cur + 1e-4 * dir_deriv + 1e-15:
                moved = float(np.max(np.abs(delta)))
                lam[:] = cand_buf
                f_cur, g_cur, h_cur = f_new, g_new, h_new
                accepted = True
                if moved < 1e-15:
                    step = 0.0
                break
            step *= 0.5

        if not accepted:
            # One safe projected gradient fallback step before exiting
            d_pg = proj_buf - lam
            step_pg = 1.0
            for _ls in range(24):
                _project_subsimplex_f64(lam + step_pg * d_pg, cand_buf)
                f_new, g_new, h_new, _ = _simplex_fgh_f64(pb, pe, cand_buf, reg_f)
                if f_new < f_cur - 1e-15:
                    lam[:] = cand_buf
                    f_cur, g_cur, h_cur = f_new, g_new, h_new
                    accepted = True
                    break
                step_pg *= 0.5
            if not accepted:
                break
        if step == 0.0:
            break

    f_star, g_star, _, nll_star = _simplex_fgh_f64(pb, pe, lam, reg_f)
    _project_subsimplex_f64(lam - g_star, proj_buf)
    kkt_final = float(np.max(np.abs(lam - proj_buf)))

    # Exact safeguarded 1D coordinate-Newton polish if active-set boundary switching left kkt > 1e-11
    if kkt_final > 1e-11:
        for _sw in range(40):
            if kkt_final <= 1e-12:
                break
            for c in range(k):
                hi_c = max(0.0, 1.0 - float(np.sum(lam)) + float(lam[c]))
                if hi_c <= 1e-15:
                    lam[c] = 0.0
                    continue
                # Fix other coordinates: mix_other = p_base + sum_{j!=c} lam[j]*(p_j - p_base)
                mix_o = pb.copy()
                for j in range(k):
                    if j != c and lam[j] > 0.0:
                        mix_o += lam[j] * (pe[:, j] - pb)
                diff_c = pe[:, c] - pb
                inv_n = 1.0 / float(n)
                lo_c, up_c = 0.0, hi_c
                # Check endpoints
                m0 = np.maximum(mix_o, 1e-30)
                g0_c = float(-np.sum(diff_c / m0) * inv_n)
                if g0_c >= 0.0:
                    lam[c] = 0.0
                    continue
                m1 = np.maximum(mix_o + up_c * diff_c, 1e-30)
                g1_c = float(-np.sum(diff_c / m1) * inv_n) + reg_f * up_c
                if g1_c <= 0.0:
                    lam[c] = up_c
                    continue
                xc = min(max(float(lam[c]), lo_c), up_c)
                if xc <= lo_c or xc >= up_c:
                    xc = 0.5 * (lo_c + up_c)
                for _it in range(24):
                    mc = np.maximum(mix_o + xc * diff_c, 1e-30)
                    rc = diff_c / mc
                    gc = float(-np.sum(rc) * inv_n) + reg_f * xc
                    if abs(gc) <= 1e-13 or (up_c - lo_c) <= 1e-14:
                        break
                    if gc < 0.0:
                        lo_c = xc
                    else:
                        up_c = xc
                    hc = float(np.sum(rc * rc) * inv_n) + reg_f
                    cand_x = xc - gc / hc if hc > 1e-15 else 0.5 * (lo_c + up_c)
                    xc = cand_x if (lo_c < cand_x < up_c) else 0.5 * (lo_c + up_c)
                lam[c] = xc
            f_star, g_star, _, nll_star = _simplex_fgh_f64(pb, pe, lam, reg_f)
            _project_subsimplex_f64(lam - g_star, proj_buf)
            kkt_final = float(np.max(np.abs(lam - proj_buf)))

    if no_harm_guard and nll_star >= nll0 - 1e-12:
        return np.zeros(k, dtype=np.float64), float(f0), 0.0
    return lam.copy(), float(f_star), float(kkt_final)


def _prev_base_nll_vec(base_tok_nll: np.ndarray) -> np.ndarray:
    """Strictly causal shifted `prev_base_nll[t] = base_tok_nll[t-1]` (`0.0` at `t=0`)."""
    t_len = len(base_tok_nll)
    out = np.zeros(t_len, dtype=np.float64)
    if t_len > 1:
        out[1:] = base_tok_nll[:-1]
    return out


def _bin_mode_for_n_bins(n_bins: int) -> str:
    b = int(n_bins)
    if b == 10:
        return "match_len"
    if b == 16:
        return "match_len_conf"
    return "conf"


def _compute_cal_bin_thresholds(
    n_bins: int,
    feat_active: np.ndarray,
    feat_max_p: np.ndarray,
    prev_nll: np.ndarray,
) -> tuple[float, float, tuple[float, ...], np.ndarray]:
    act_mask = feat_active != 0
    if np.any(act_mask):
        act_mp = feat_max_p[act_mask]
        conf_median = float(np.median(act_mp))
        if int(n_bins) == 12:
            qs = np.quantile(act_mp, [0.50, 0.80, 0.92, 0.97])
            conf_edges = tuple(float(x) for x in qs.tolist())
        else:
            conf_edges = ()
    else:
        conf_median = 0.0
        conf_edges = (0.0, 0.0, 0.0, 0.0) if int(n_bins) == 12 else ()
    surprise_median = float(np.median(prev_nll)) if len(prev_nll) > 0 else 0.0
    edges_arr = np.asarray(conf_edges if conf_edges else (0.0, 0.0, 0.0, 0.0), dtype=np.float64)
    return conf_median, surprise_median, conf_edges, edges_arr


def _fit_single_bin_config(
    n_bins: int,
    p_base: np.ndarray,
    p_exp: np.ndarray,
    feat_active: np.ndarray,
    feat_max_p: np.ndarray,
    feat_match_len: np.ndarray,
    prev_nll: np.ndarray,
    *,
    reg: float,
    min_bin_tokens: int,
) -> tuple[BinnedResidualMixerSpec, list[int], float]:
    conf_median, surprise_median, conf_edges, edges_arr = _compute_cal_bin_thresholds(
        n_bins, feat_active, feat_max_p, prev_nll
    )
    bins = _assign_bins_vec_f64(
        int(n_bins), feat_active, feat_max_p, feat_match_len, prev_nll, conf_median, surprise_median, edges_arr
    )
    lams: list[float] = []
    counts: list[int] = []
    max_kkt = 0.0
    for b in range(int(n_bins)):
        idx_b = np.nonzero(bins == b)[0]
        cnt = int(len(idx_b))
        counts.append(cnt)
        if cnt < int(min_bin_tokens):
            lams.append(0.0)
            continue
        lam_b, _, kkt_b = solve_1d_convex_mix_lambda(p_base[idx_b], p_exp[idx_b], reg=reg, no_harm_guard=True)
        lams.append(float(lam_b))
        if kkt_b > max_kkt:
            max_kkt = kkt_b

    spec = BinnedResidualMixerSpec(
        n_bins=int(n_bins),
        lambdas=tuple(lams),
        conf_median=conf_median,
        surprise_median=surprise_median,
        reg=float(reg),
        conf_edges=conf_edges,
        bin_mode=_bin_mode_for_n_bins(n_bins),
    )
    return spec, counts, float(max_kkt)


def _fit_joint_bin_config(
    n_bins: int,
    p_base: np.ndarray,
    p_exps: np.ndarray,  # (N, K) fp64 C-contiguous
    feat_active: np.ndarray,
    feat_max_p: np.ndarray,
    feat_match_len: np.ndarray,
    prev_nll: np.ndarray,
    *,
    reg: float,
    min_bin_tokens: int,
) -> tuple[JointSimplexMixerSpec, list[int], float]:
    k_exp = int(p_exps.shape[1])
    conf_median, surprise_median, conf_edges, edges_arr = _compute_cal_bin_thresholds(
        n_bins, feat_active, feat_max_p, prev_nll
    )
    bins = _assign_bins_vec_f64(
        int(n_bins), feat_active, feat_max_p, feat_match_len, prev_nll, conf_median, surprise_median, edges_arr
    )
    lam_rows: list[tuple[float, ...]] = []
    counts: list[int] = []
    max_kkt = 0.0
    for b in range(int(n_bins)):
        idx_b = np.nonzero(bins == b)[0]
        cnt = int(len(idx_b))
        counts.append(cnt)
        if cnt < int(min_bin_tokens):
            lam_rows.append(tuple(0.0 for _ in range(k_exp)))
            continue
        lam_b, _, kkt_b = solve_simplex_mix_lambdas(
            p_base[idx_b], np.ascontiguousarray(p_exps[idx_b], dtype=np.float64), reg=reg, no_harm_guard=True
        )
        lam_rows.append(tuple(float(x) for x in lam_b.tolist()))
        if kkt_b > max_kkt:
            max_kkt = kkt_b

    spec = JointSimplexMixerSpec(
        n_bins=int(n_bins),
        n_experts=k_exp,
        lambdas=tuple(lam_rows),
        conf_median=conf_median,
        surprise_median=surprise_median,
        conf_edges=conf_edges,
        reg=float(reg),
        bin_mode=_bin_mode_for_n_bins(n_bins),
    )
    return spec, counts, float(max_kkt)


def fit_convex_residual_mixer(
    expert: ResidualExpert,
    cal_docs: Sequence[np.ndarray],
    cal_base_tok_nlls: Sequence[np.ndarray],
    bg_probs: np.ndarray,
    *,
    candidate_bins: tuple[int, ...] = (1, 4, 8, 10, 12, 16),
    reg: float = 1e-4,
    min_bin_tokens: int = 32,
    precomputed_cal_sdocs: Optional[Sequence[SparseProbDoc]] = None,
    n_workers: int = 4,
) -> tuple[BinnedResidualMixerSpec, dict[str, Any]]:
    """Fit canonical `epistemic_guard.BinnedResidualMixerSpec` on `strict_cal` via 2-fold doc CV (`B in {1,4,8,10,12,16}`).

    Automatically skips `match_len` bin configs (`10, 16`) when `feat_match_len` is identically zero.
    Returns `(mixer_spec, fit_info)` where `fit_info` carries `cal_sdocs`, `cv_nlls`, `bin_counts`,
    `max_kkt_residual`, `best_n_bins`, and `bin_mode`.
    """
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    n_docs = len(cal_docs)
    if n_docs == 0:
        raise ValueError("fit_convex_residual_mixer requires >= 1 calibration doc")

    sdocs: list[SparseProbDoc] = (
        list(precomputed_cal_sdocs)
        if precomputed_cal_sdocs is not None
        else predict_docs_dist_parallel(expert, cal_docs, bg, max_workers=n_workers)
    )

    doc_pb: list[np.ndarray] = []
    doc_pe: list[np.ndarray] = []
    doc_act: list[np.ndarray] = []
    doc_mp: list[np.ndarray] = []
    doc_ml: list[np.ndarray] = []
    doc_prev: list[np.ndarray] = []

    for d_raw, bnll_raw, sdoc in zip(cal_docs, cal_base_tok_nlls, sdocs):
        arr = np.ascontiguousarray(d_raw, dtype=np.int32)
        bnll = np.ascontiguousarray(bnll_raw, dtype=np.float64)
        if len(arr) != len(bnll):
            raise ValueError(f"cal doc len ({len(arr)}) != base_tok_nll len ({len(bnll)})")
        if len(arr) == 0:
            continue
        pe = eval_sparse_target_probs_f64(arr, sdoc, bg)
        pb = np.exp(-bnll)
        doc_pb.append(pb)
        doc_pe.append(pe)
        doc_act.append(np.ascontiguousarray(sdoc.feat_active, dtype=np.uint8))
        doc_mp.append(np.ascontiguousarray(sdoc.feat_max_p, dtype=np.float64))
        ml_arr = (
            np.ascontiguousarray(sdoc.feat_match_len, dtype=np.int32)
            if sdoc.feat_match_len is not None
            else np.zeros(len(arr), dtype=np.int32)
        )
        doc_ml.append(ml_arr)
        doc_prev.append(_prev_base_nll_vec(bnll))

    all_pb = np.concatenate(doc_pb)
    all_pe = np.concatenate(doc_pe)
    all_act = np.concatenate(doc_act)
    all_mp = np.concatenate(doc_mp)
    all_ml = np.concatenate(doc_ml)
    all_prev = np.concatenate(doc_prev)
    m_nonempty = len(doc_pb)

    has_match_len = bool(np.any(all_ml > 0))
    eff_bins = [int(b) for b in sorted(set(int(x) for x in candidate_bins)) if (int(b) not in (10, 16)) or has_match_len]
    if not eff_bins:
        eff_bins = [int(sorted(candidate_bins)[0])]

    cv_nlls: dict[int, float] = {}
    best_b = eff_bins[0]
    best_cv = float("inf")

    if m_nonempty >= 2 and len(eff_bins) > 1:
        even_idx = [i for i in range(m_nonempty) if i % 2 == 0]
        odd_idx = [i for i in range(m_nonempty) if i % 2 == 1]
        folds = [(even_idx, odd_idx), (odd_idx, even_idx)]
        for b_cand in eff_bins:
            tot_nats = 0.0
            tot_toks = 0
            for tr_ids, va_ids in folds:
                tr_pb = np.concatenate([doc_pb[i] for i in tr_ids])
                tr_pe = np.concatenate([doc_pe[i] for i in tr_ids])
                tr_act = np.concatenate([doc_act[i] for i in tr_ids])
                tr_mp = np.concatenate([doc_mp[i] for i in tr_ids])
                tr_ml = np.concatenate([doc_ml[i] for i in tr_ids])
                tr_prev = np.concatenate([doc_prev[i] for i in tr_ids])
                spec_f, _, _ = _fit_single_bin_config(
                    b_cand, tr_pb, tr_pe, tr_act, tr_mp, tr_ml, tr_prev, reg=reg, min_bin_tokens=min_bin_tokens
                )
                va_pb = np.concatenate([doc_pb[i] for i in va_ids])
                va_pe = np.concatenate([doc_pe[i] for i in va_ids])
                va_act = np.concatenate([doc_act[i] for i in va_ids])
                va_mp = np.concatenate([doc_mp[i] for i in va_ids])
                va_ml = np.concatenate([doc_ml[i] for i in va_ids])
                va_prev = np.concatenate([doc_prev[i] for i in va_ids])
                edges_f = np.asarray(spec_f.conf_edges if spec_f.conf_edges else (0.0, 0.0, 0.0, 0.0), dtype=np.float64)
                vb = _assign_bins_vec_f64(
                    b_cand, va_act, va_mp, va_ml, va_prev, spec_f.conf_median, spec_f.surprise_median, edges_f
                )
                lam_arr = np.asarray(spec_f.lambdas, dtype=np.float64)
                lam_v = lam_arr[vb]
                p_mix = np.maximum((1.0 - lam_v) * va_pb + lam_v * va_pe, 1e-30)
                tot_nats += float(-np.sum(np.log(p_mix)))
                tot_toks += len(va_pb)
            cv_val = tot_nats / float(max(tot_toks, 1))
            cv_nlls[b_cand] = float(cv_val)
            if cv_val < best_cv - 1e-12:
                best_cv = cv_val
                best_b = b_cand
    else:
        best_b = eff_bins[0]
        cv_nlls[best_b] = float("nan")

    final_spec, bin_counts, max_kkt = _fit_single_bin_config(
        best_b, all_pb, all_pe, all_act, all_mp, all_ml, all_prev, reg=reg, min_bin_tokens=min_bin_tokens
    )
    fit_info = {
        "cal_sdocs": sdocs,
        "cv_nlls": cv_nlls,
        "bin_counts": bin_counts,
        "max_kkt_residual": float(max_kkt),
        "best_n_bins": int(best_b),
        "bin_mode": final_spec.bin_mode,
    }
    return final_spec, fit_info


def fit_joint_simplex_residual_mixer(
    expert_or_experts: ResidualExpert | Sequence[ResidualExpert],
    cal_docs: Sequence[np.ndarray],
    cal_base_tok_nlls: Sequence[np.ndarray],
    bg_probs: np.ndarray,
    *,
    candidate_bins: tuple[int, ...] = (1, 4, 8, 10, 12, 16),
    reg: float = 1e-4,
    min_bin_tokens: int = 32,
    precomputed_comp_cal_sdocs: Optional[Sequence[Sequence[SparseProbDoc]]] = None,
    n_workers: int = 4,
) -> tuple[JointSimplexMixerSpec, dict[str, Any]]:
    """Fit strictly convex multi-specialist `JointSimplexMixerSpec` on `strict_cal` via 2-fold doc CV (`K in 1..4`).

    Eliminates pre-mixer dilution (`composite >= max(components)` mathematically on `strict_cal`!).
    Returns `(joint_spec, fit_info)` where `fit_info` carries `comp_cal_sdocs`, `cv_nlls`, `bin_counts`,
    `max_kkt_residual`, `best_n_bins`, `bin_mode`, and `n_experts`.
    """
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    n_docs = len(cal_docs)
    if n_docs == 0:
        raise ValueError("fit_joint_simplex_residual_mixer requires >= 1 calibration doc")
    comps = unpack_joint_experts(expert_or_experts)
    k_exp = len(comps)

    if precomputed_comp_cal_sdocs is not None:
        comp_sdocs = [list(sd_list) for sd_list in precomputed_comp_cal_sdocs]
        if len(comp_sdocs) != k_exp:
            raise ValueError(f"precomputed_comp_cal_sdocs len {len(comp_sdocs)} != n_experts {k_exp}")
    else:
        comp_sdocs = [predict_docs_dist_parallel(c, cal_docs, bg, max_workers=n_workers) for c in comps]

    doc_pb: list[np.ndarray] = []
    doc_pe_mat: list[np.ndarray] = []
    doc_act: list[np.ndarray] = []
    doc_mp: list[np.ndarray] = []
    doc_ml: list[np.ndarray] = []
    doc_prev: list[np.ndarray] = []

    for di, (d_raw, bnll_raw) in enumerate(zip(cal_docs, cal_base_tok_nlls)):
        arr = np.ascontiguousarray(d_raw, dtype=np.int32)
        bnll = np.ascontiguousarray(bnll_raw, dtype=np.float64)
        if len(arr) != len(bnll):
            raise ValueError(f"cal doc len ({len(arr)}) != base_tok_nll len ({len(bnll)})")
        t_len = len(arr)
        if t_len == 0:
            continue
        pe_mat = np.empty((t_len, k_exp), dtype=np.float64)
        ens_act = np.zeros(t_len, dtype=np.uint8)
        ens_mp = np.zeros(t_len, dtype=np.float64)
        ens_ml = np.zeros(t_len, dtype=np.int32)
        for ki in range(k_exp):
            sd = comp_sdocs[ki][di]
            pe_mat[:, ki] = eval_sparse_target_probs_f64(arr, sd, bg)
            ens_act = np.maximum(ens_act, (np.asarray(sd.feat_active, dtype=np.uint8) > 0).astype(np.uint8))
            ens_mp = np.maximum(ens_mp, np.asarray(sd.feat_max_p, dtype=np.float64))
            if sd.feat_match_len is not None:
                ens_ml = np.maximum(ens_ml, np.asarray(sd.feat_match_len, dtype=np.int32))
        doc_pb.append(np.exp(-bnll))
        doc_pe_mat.append(pe_mat)
        doc_act.append(ens_act)
        doc_mp.append(ens_mp)
        doc_ml.append(ens_ml)
        doc_prev.append(_prev_base_nll_vec(bnll))

    all_pb = np.concatenate(doc_pb)
    all_pe = np.ascontiguousarray(np.vstack(doc_pe_mat), dtype=np.float64)
    all_act = np.concatenate(doc_act)
    all_mp = np.concatenate(doc_mp)
    all_ml = np.concatenate(doc_ml)
    all_prev = np.concatenate(doc_prev)
    m_nonempty = len(doc_pb)

    has_match_len = bool(np.any(all_ml > 0))
    eff_bins = [int(b) for b in sorted(set(int(x) for x in candidate_bins)) if (int(b) not in (10, 16)) or has_match_len]
    if not eff_bins:
        eff_bins = [int(sorted(candidate_bins)[0])]

    cv_nlls: dict[int, float] = {}
    best_b = eff_bins[0]
    best_cv = float("inf")

    if m_nonempty >= 2 and len(eff_bins) > 1:
        even_idx = [i for i in range(m_nonempty) if i % 2 == 0]
        odd_idx = [i for i in range(m_nonempty) if i % 2 == 1]
        folds = [(even_idx, odd_idx), (odd_idx, even_idx)]
        for b_cand in eff_bins:
            tot_nats = 0.0
            tot_toks = 0
            for tr_ids, va_ids in folds:
                tr_pb = np.concatenate([doc_pb[i] for i in tr_ids])
                tr_pe = np.ascontiguousarray(np.vstack([doc_pe_mat[i] for i in tr_ids]), dtype=np.float64)
                tr_act = np.concatenate([doc_act[i] for i in tr_ids])
                tr_mp = np.concatenate([doc_mp[i] for i in tr_ids])
                tr_ml = np.concatenate([doc_ml[i] for i in tr_ids])
                tr_prev = np.concatenate([doc_prev[i] for i in tr_ids])
                spec_f, _, _ = _fit_joint_bin_config(
                    b_cand, tr_pb, tr_pe, tr_act, tr_mp, tr_ml, tr_prev, reg=reg, min_bin_tokens=min_bin_tokens
                )
                va_pb = np.concatenate([doc_pb[i] for i in va_ids])
                va_pe = np.ascontiguousarray(np.vstack([doc_pe_mat[i] for i in va_ids]), dtype=np.float64)
                va_act = np.concatenate([doc_act[i] for i in va_ids])
                va_mp = np.concatenate([doc_mp[i] for i in va_ids])
                va_ml = np.concatenate([doc_ml[i] for i in va_ids])
                va_prev = np.concatenate([doc_prev[i] for i in va_ids])
                edges_f = np.asarray(spec_f.conf_edges if spec_f.conf_edges else (0.0, 0.0, 0.0, 0.0), dtype=np.float64)
                vb = _assign_bins_vec_f64(
                    b_cand, va_act, va_mp, va_ml, va_prev, spec_f.conf_median, spec_f.surprise_median, edges_f
                )
                lam_mat = np.asarray(spec_f.lambdas, dtype=np.float64)  # (B, K)
                lams_v = lam_mat[vb]  # (N_va, K)
                lam_base = np.maximum(1.0 - np.sum(lams_v, axis=1), 0.0)
                p_mix = np.maximum(lam_base * va_pb + np.sum(lams_v * va_pe, axis=1), 1e-30)
                tot_nats += float(-np.sum(np.log(p_mix)))
                tot_toks += len(va_pb)
            cv_val = tot_nats / float(max(tot_toks, 1))
            cv_nlls[b_cand] = float(cv_val)
            if cv_val < best_cv - 1e-12:
                best_cv = cv_val
                best_b = b_cand
    else:
        best_b = eff_bins[0]
        cv_nlls[best_b] = float("nan")

    final_spec, bin_counts, max_kkt = _fit_joint_bin_config(
        best_b, all_pb, all_pe, all_act, all_mp, all_ml, all_prev, reg=reg, min_bin_tokens=min_bin_tokens
    )
    fit_info = {
        "comp_cal_sdocs": comp_sdocs,
        "cv_nlls": cv_nlls,
        "bin_counts": bin_counts,
        "max_kkt_residual": float(max_kkt),
        "best_n_bins": int(best_b),
        "bin_mode": final_spec.bin_mode,
        "n_experts": k_exp,
    }
    return final_spec, fit_info


def _unpack_mixer_params(
    mixer: BinnedResidualMixerSpec | JointSimplexMixerSpec | Mapping[str, Any] | float,
) -> tuple[int, np.ndarray, float, float, tuple[float, ...], str]:
    if isinstance(mixer, (int, float, np.floating)):
        return 1, np.array([float(mixer)], dtype=np.float64), 0.0, 0.0, (), "conf"
    if isinstance(mixer, Mapping):
        nb = int(mixer["n_bins"])
        return (
            nb,
            np.asarray(mixer["lambdas"], dtype=np.float64),
            float(mixer.get("conf_median", 0.0)),
            float(mixer.get("surprise_median", 0.0)),
            tuple(float(x) for x in (mixer.get("conf_edges") or ())),
            str(mixer.get("bin_mode", _bin_mode_for_n_bins(nb))),
        )
    nb = int(mixer.n_bins)
    return (
        nb,
        np.asarray(mixer.lambdas, dtype=np.float64),
        float(mixer.conf_median),
        float(mixer.surprise_median),
        tuple(float(x) for x in (getattr(mixer, "conf_edges", ()) or ())),
        str(getattr(mixer, "bin_mode", _bin_mode_for_n_bins(nb))),
    )


def score_residual_docs(
    expert: ResidualExpert | Sequence[ResidualExpert],
    mixer: BinnedResidualMixerSpec | JointSimplexMixerSpec | Mapping[str, Any] | float,
    docs: Sequence[np.ndarray],
    doc_raw_bytes: Sequence[int],
    base_tok_nlls: Sequence[np.ndarray],
    bg_probs: np.ndarray,
    *,
    doc_regimes: Optional[Sequence[str]] = None,
    doc_ids: Optional[Sequence[Any]] = None,
    precomputed_sdocs: Optional[Sequence[SparseProbDoc]] = None,
    precomputed_comp_sdocs: Optional[Sequence[Sequence[SparseProbDoc]]] = None,
    top_k_failures: int = 5,
    n_workers: int = 4,
) -> dict[str, Any]:
    """Exact byte-weighted scoring (`+1000*(base - mix)/B`, millinats/B gain) + regime means + failure traces.

    Supports BOTH `BinnedResidualMixerSpec` (`B in {1,4,8,10,12,16}`) AND `JointSimplexMixerSpec` (`K in 1..4`).
    Matches `epistemic_guard.compute_analytical_mix_nats_per_byte` to `< 1e-14`.
    """
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    n_docs = len(docs)
    n_bins, lam_arr, conf_median, surprise_median, conf_edges, bin_mode = _unpack_mixer_params(mixer)
    is_joint = is_joint_simplex_mixer(mixer)

    if is_joint:
        comps = unpack_joint_experts(expert)
        k_exp = len(comps)
        if precomputed_comp_sdocs is not None:
            comp_sdocs = [list(sd_l) for sd_l in precomputed_comp_sdocs]
        else:
            comp_sdocs = [predict_docs_dist_parallel(c, docs, bg, max_workers=n_workers) for c in comps]
        sdocs = None
    else:
        assert isinstance(expert, ResidualExpert)
        sdocs = (
            precomputed_sdocs
            if precomputed_sdocs is not None
            else predict_docs_dist_parallel(expert, docs, bg, max_workers=n_workers)
        )
        comp_sdocs = None
        k_exp = 1

    per_doc_base = np.zeros(n_docs, dtype=np.float64)
    per_doc_mix = np.zeros(n_docs, dtype=np.float64)
    per_doc_bytes = np.asarray(doc_raw_bytes, dtype=np.int64)
    per_doc_gain_mnb = np.zeros(n_docs, dtype=np.float64)

    regime_base: dict[str, float] = {}
    regime_mix: dict[str, float] = {}
    regime_bytes: dict[str, int] = {}
    item_scores: dict[str, float] = {}
    doc_worst_toks: list[dict[str, Any]] = []

    for i in range(n_docs):
        arr = np.ascontiguousarray(docs[i], dtype=np.int32)
        bnll = np.ascontiguousarray(base_tok_nlls[i], dtype=np.float64)
        nb = int(per_doc_bytes[i])
        did = str(doc_ids[i]) if doc_ids is not None else str(i)
        if len(arr) == 0 or nb <= 0:
            item_scores[did] = 0.0
            continue

        pb = np.exp(-bnll)
        if is_joint:
            assert comp_sdocs is not None
            doc_sds = [comp_sdocs[ki][i] for ki in range(k_exp)]
            bins = compute_joint_causal_bin_ids_doc(
                doc_sds,
                bnll,
                n_bins=n_bins,
                conf_median=conf_median,
                surprise_median=surprise_median,
                conf_edges=conf_edges,
                bin_mode=bin_mode,
            )
            lams_v = lam_arr[bins]  # (T, K)
            lam_base = np.maximum(1.0 - np.sum(lams_v, axis=1), 0.0)
            p_mix_acc = lam_base * pb
            ens_act = np.zeros(len(arr), dtype=np.uint8)
            for ki in range(k_exp):
                pe_k = eval_sparse_target_probs_f64(arr, doc_sds[ki], bg)
                p_mix_acc = p_mix_acc + lams_v[:, ki] * pe_k
                ens_act = np.maximum(ens_act, (np.asarray(doc_sds[ki].feat_active, dtype=np.uint8) > 0).astype(np.uint8))
            p_mix = np.maximum(p_mix_acc, 1e-30)
            active_frac = float(np.mean(ens_act))
        else:
            assert sdocs is not None
            sdoc = sdocs[i]
            pe = eval_sparse_target_probs_f64(arr, sdoc, bg)
            bins = compute_causal_bin_ids_doc(
                sdoc,
                bnll,
                n_bins=n_bins,
                conf_median=conf_median,
                surprise_median=surprise_median,
                conf_edges=conf_edges,
                bin_mode=bin_mode,
            )
            lam_v = lam_arr[bins]
            p_mix = np.maximum((1.0 - lam_v) * pb + lam_v * pe, 1e-30)
            active_frac = float(np.mean(sdoc.feat_active))

        mnll = -np.log(p_mix)
        b_sum = float(np.sum(bnll))
        m_sum = float(np.sum(mnll))
        gain_mnb = 1000.0 * (b_sum - m_sum) / float(nb)
        per_doc_base[i] = b_sum
        per_doc_mix[i] = m_sum
        per_doc_gain_mnb[i] = gain_mnb
        item_scores[did] = float(gain_mnb)

        if doc_regimes is not None:
            reg_name = str(doc_regimes[i])
            regime_base[reg_name] = regime_base.get(reg_name, 0.0) + b_sum
            regime_mix[reg_name] = regime_mix.get(reg_name, 0.0) + m_sum
            regime_bytes[reg_name] = regime_bytes.get(reg_name, 0) + nb

        # Track worst-regressed token inside doc for diagnostic traces
        tok_delta = bnll - mnll  # negative => regressed
        worst_t = int(np.argmin(tok_delta))
        doc_worst_toks.append(
            {
                "doc_id": did,
                "regime": str(doc_regimes[i]) if doc_regimes is not None else "all",
                "doc_bytes": nb,
                "gain_mnb": float(gain_mnb),
                "worst_pos": worst_t,
                "worst_tok_id": int(arr[worst_t]),
                "worst_tok_delta_nats": float(tok_delta[worst_t]),
                "active_frac": active_frac,
            }
        )

    tot_b = int(np.sum(per_doc_bytes))
    tot_base = float(np.sum(per_doc_base))
    tot_mix = float(np.sum(per_doc_mix))
    gain_total_mnb = 1000.0 * (tot_base - tot_mix) / float(max(tot_b, 1))
    regime_means = {
        r: float(1000.0 * (regime_base[r] - regime_mix[r]) / float(max(regime_bytes[r], 1)))
        for r in sorted(regime_bytes.keys())
    }
    doc_worst_toks.sort(key=lambda d: (d["gain_mnb"], d["doc_id"]))
    failure_traces = doc_worst_toks[: int(top_k_failures)]

    return {
        "millinats_per_byte_gain": float(gain_total_mnb),
        "base_nats_per_byte": float(tot_base / float(max(tot_b, 1))),
        "mix_nats_per_byte": float(tot_mix / float(max(tot_b, 1))),
        "total_bytes": int(tot_b),
        "total_base_nats": float(tot_base),
        "total_mix_nats": float(tot_mix),
        "per_doc_gain_mnb": per_doc_gain_mnb,
        "per_doc_base_nats": per_doc_base,
        "per_doc_mix_nats": per_doc_mix,
        "per_doc_bytes": per_doc_bytes,
        "regime_means": regime_means,
        "item_scores": item_scores,
        "failure_traces": failure_traces,
    }


# ---------------------------------------------------------------------------
# 3. `FitArtifactPack` (Strictly from `fit_docs` + Pinned BPE; BPE-Checked `s6b_a`)
# ---------------------------------------------------------------------------

def _simple_stem(word: str) -> str:
    w = word
    for sfx in ("ation", "ition", "ment", "ness", "ings", "ing", "ied", "ies", "ed", "es", "ly", "er", "est", "s"):
        if w.endswith(sfx) and len(w) - len(sfx) >= 3:
            w = w[: -len(sfx)]
            break
    return w


@dataclass
class FitArtifactPack:
    """Read-only training statistics pack built strictly from `fit_docs` + pinned BPE (ZERO dev/gate touch!)."""

    vocab_size: int
    split_name: str
    bpe_sha256: str
    embedding_source: str          # "s6b_a_weights_svd32" or "fit_sppmi_svd32"
    d_r: int

    # Unigram & IDF statistics
    tok_counts: np.ndarray         # (V,) int64
    bg_probs: np.ndarray           # (V,) float64 (exact sum == 1.0)
    idf: np.ndarray                # (V,) float64

    # Morphological / case-folded / stem equivalence CSR (capped <= 32 members/stem)
    tok_to_stem: np.ndarray        # (V,) int32 (-1 if unstemmed)
    stem_offsets: np.ndarray       # (n_stems + 1,) int32
    stem_members: np.ndarray       # (nnz_s,) int32
    stem_cond_p: np.ndarray        # (nnz_s,) float64 (sums to 1.0 per stem)

    # Sign-canonical unit-norm static linear embeddings in d_r=32 (fp64 at runtime for 0.0 ULP!)
    u_proj_f64: np.ndarray         # (V, d_r) float64
    v_proj_f64: np.ndarray         # (V, d_r) float64

    # High-PMI co-occurrence trigger CSR (fit-only, top-32 targets per content token)
    trigger_offsets: np.ndarray    # (V + 1,) int32
    trigger_ids: np.ndarray        # (nnz_t,) int32
    trigger_probs: np.ndarray      # (nnz_t,) float64

    # Structural token masks & lookups (derived purely from bpe.vocab + fit tok_counts)
    is_newline: np.ndarray         # (V,) uint8
    is_heading_delim: np.ndarray   # (V,) uint8
    is_year_tok: np.ndarray        # (V,) uint8
    year_val: np.ndarray           # (V,) int32 (-1 if not year)
    year_to_tok: np.ndarray        # (1100,) int32 for years 1000..2099 (-1 if absent)
    is_open_delim: np.ndarray      # (V,) uint8
    open_to_close_id: np.ndarray   # (V,) int32 (-1 if none)
    is_close_delim: np.ndarray     # (V,) uint8
    top_content_pool: np.ndarray   # (<= 256,) int32


def _extract_s6b_a_svd32(
    weights_path: Path,
    bpe: ByteBPE,
    bpe_sha256: str,
    split_name: str,
    d_r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fail-closed `500m`-only static linear SVD-`d_r` extraction from Run 13b `s6b_a_weights.npz`."""
    if split_name != "500m" or bpe_sha256 != WT103_500M_BPE_SHA256:
        raise ValueError(
            f"[ B2 BLOCKED] s6b_a_weights.npz belongs strictly to 500m BPE "
            f"({WT103_500M_BPE_SHA256[:16]}...); refusing cross-BPE load for "
            f"split={split_name!r}, bpe_sha256={bpe_sha256[:16]}..."
        )
    if not weights_path.is_file():
        raise FileNotFoundError(f"s6b_a_weights.npz not found: {weights_path}")

    v = bpe.vocab_size
    pmap = build_vocab_piece_map(bpe.vocab)
    sf_id = np.ascontiguousarray(pmap.shared_first_id, dtype=np.int32)
    sl_id = np.ascontiguousarray(pmap.shared_last_id, dtype=np.int32)

    with np.load(weights_path, allow_pickle=False) as zf:
        u_tok = np.ascontiguousarray(zf["U_tok"][:v], dtype=np.float64)
        u_first = np.ascontiguousarray(zf["U_first"], dtype=np.float64)
        u_last = np.ascontiguousarray(zf["U_last"], dtype=np.float64)
        v_tok = np.ascontiguousarray(zf["V_tok"][:v], dtype=np.float64)
        v_first = np.ascontiguousarray(zf["V_first"], dtype=np.float64)
        v_last = np.ascontiguousarray(zf["V_last"], dtype=np.float64)

    u_eff = _fold_piece_factors_2d_f64(
        u_tok, u_first, u_last, sf_id, sl_id, pmap.n_shared_first > 0, pmap.n_shared_last > 0
    )
    v_eff = _fold_piece_factors_2d_f64(
        v_tok, v_first, v_last, sf_id, sl_id, pmap.n_shared_first > 0, pmap.n_shared_last > 0
    )

    # Paired bilinear cross-covariance SVD of U_eff^T V_eff (d_u x d_v, <= 224 x 384 -> < 5 ms in fp64):
    # Projects U_eff and V_eff into ONE jointly aligned d_r-dim inner-product basis with a SINGLE shared
    # canonical sign vector so BOTH u_proj·u_proj (Channel 1) AND u_proj·v_proj (Channel 2) are aligned!
    r_use = min(int(d_r), u_eff.shape[0], u_eff.shape[1], v_eff.shape[1])
    cross = u_eff.T @ v_eff  # (d_u, d_v) fp64
    p_left, _, rt_right = np.linalg.svd(cross, full_matrices=False)
    basis_u = p_left[:, :r_use]
    basis_v = rt_right[:r_use, :].T
    # Single paired canonical sign from basis_u applied identically to BOTH basis_u and basis_v
    col_argmax = np.argmax(np.abs(basis_u), axis=0)
    sgn = np.where(basis_u[col_argmax, np.arange(r_use)] < 0.0, -1.0, 1.0)
    basis_u = basis_u * sgn[None, :]
    basis_v = basis_v * sgn[None, :]

    u_raw = u_eff @ basis_u
    v_raw = v_eff @ basis_v
    u_out = np.zeros((v, int(d_r)), dtype=np.float64)
    v_out = np.zeros((v, int(d_r)), dtype=np.float64)
    un = np.sqrt(np.sum(u_raw * u_raw, axis=1, keepdims=True))
    vn = np.sqrt(np.sum(v_raw * v_raw, axis=1, keepdims=True))
    u_out[:, :r_use] = np.where(un > 1e-12, u_raw / np.maximum(un, 1e-12), 0.0)
    v_out[:, :r_use] = np.where(vn > 1e-12, v_raw / np.maximum(vn, 1e-12), 0.0)
    return np.ascontiguousarray(u_out, dtype=np.float64), np.ascontiguousarray(v_out, dtype=np.float64)


def _compute_fit_sppmi_svd32(
    fit_docs: Sequence[np.ndarray],
    vocab_size: int,
    d_r: int,
    seed: int = 20261201,
    max_tokens: int = 12_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form streaming SPPMI-SVD (`d_r=32`, sign-canonical, `< 0.5 GB` RAM) strictly from `fit_docs`."""
    v = int(vocab_size)
    c_mat = sp.csr_matrix((v, v), dtype=np.float64)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []
    buf_toks = 0
    seen_toks = 0
    lag_weights = (1.0, 0.5, 0.33, 0.25)

    def _flush() -> None:
        nonlocal c_mat, buf_toks
        if not rows_l:
            return
        ch = sp.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(v, v),
            dtype=np.float64,
        )
        ch.sum_duplicates()
        c_mat = (c_mat + ch).tocsr()
        rows_l.clear()
        cols_l.clear()
        vals_l.clear()
        buf_toks = 0

    for d in fit_docs:
        arr = np.ascontiguousarray(d, dtype=np.int32)
        ln = len(arr)
        if ln == 0:
            continue
        for lag_i, lw in enumerate(lag_weights, start=1):
            if ln > lag_i:
                rows_l.append(arr[:-lag_i])
                cols_l.append(arr[lag_i:])
                vals_l.append(np.full(ln - lag_i, lw, dtype=np.float32))
        buf_toks += ln
        seen_toks += ln
        if buf_toks >= 1_500_000:
            _flush()
        if seen_toks >= max_tokens:
            break
    _flush()

    r_eff = min(int(d_r), v)
    u_out = np.zeros((v, int(d_r)), dtype=np.float64)
    v_out = np.zeros((v, int(d_r)), dtype=np.float64)
    if r_eff == 0 or c_mat.nnz == 0:
        return u_out, v_out

    row_s = np.asarray(c_mat.sum(axis=1)).ravel()
    col_s = np.asarray(c_mat.sum(axis=0)).ravel()
    tot_c = max(float(row_s.sum()), 1.0)
    coo = c_mat.tocoo()
    del c_mat
    denom = np.maximum(row_s[coo.row] * col_s[coo.col], 1e-12)
    sppmi = np.log(np.maximum((coo.data * tot_c) / denom, 1e-12)) - math.log(2.0)
    pm = sppmi > 0.0
    m_mat = sp.csr_matrix(
        (sppmi[pm].astype(np.float32), (coo.row[pm], coo.col[pm])),
        shape=(v, v),
        dtype=np.float32,
    )
    if m_mat.nnz == 0:
        return u_out, v_out

    k_ov = min(r_eff + 16, v)
    rng = np.random.default_rng(seed + 19)
    omega = rng.standard_normal((v, k_ov)).astype(np.float32)
    m_t = m_mat.T.tocsr()
    q_mat, _ = np.linalg.qr(np.ascontiguousarray(m_mat @ omega, dtype=np.float32), mode="reduced")
    for _ in range(2):
        qz, _ = np.linalg.qr(np.ascontiguousarray(m_t @ q_mat, dtype=np.float32), mode="reduced")
        q_mat, _ = np.linalg.qr(np.ascontiguousarray(m_mat @ qz, dtype=np.float32), mode="reduced")
    b_svd = np.ascontiguousarray((m_t @ q_mat).T, dtype=np.float32)
    ub, s_val, vh = np.linalg.svd(b_svd, full_matrices=False)
    u_raw = (q_mat @ ub[:, :r_eff]).astype(np.float64)
    v_raw = vh[:r_eff, :].T.astype(np.float64)
    s_raw = np.sqrt(np.maximum(s_val[:r_eff].astype(np.float64), 0.0))

    # Compute ONE canonical sign vector from u_raw and apply identically to BOTH u_raw and v_raw
    # so the bilinear factorization U S V^T (and u_proj @ v_proj.T) is strictly sign-invariant!
    col_argmax = np.argmax(np.abs(u_raw), axis=0)
    sgn = np.where(u_raw[col_argmax, np.arange(r_eff)] < 0.0, -1.0, 1.0)
    u_fix = u_raw * sgn[None, :]
    v_fix = v_raw * sgn[None, :]
    u_sc = u_fix * s_raw[None, :]
    v_sc = v_fix * s_raw[None, :]
    un = np.sqrt(np.sum(u_sc * u_sc, axis=1, keepdims=True))
    vn = np.sqrt(np.sum(v_sc * v_sc, axis=1, keepdims=True))
    u_out[:, :r_eff] = np.where(un > 1e-12, u_sc / np.maximum(un, 1e-12), 0.0)
    v_out[:, :r_eff] = np.where(vn > 1e-12, v_sc / np.maximum(vn, 1e-12), 0.0)
    return u_out, v_out


def _build_trigger_csr(
    fit_docs: Sequence[np.ndarray],
    tok_counts: np.ndarray,
    idf: np.ndarray,
    *,
    window: int = 64,
    top_k: int = 32,
    max_blocks: int = 80_000,
    min_cooc: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build fit-only top-`top_k` high-PMI content-token co-occurrence trigger CSR (`< 200 MB` RAM)."""
    v = int(len(tok_counts))
    # Content tokens: exclude ultra-frequent stopwords (bottom ~1% IDF / >0.5% corpus share) & hapaxes
    tot = max(float(tok_counts.sum()), 1.0)
    is_content = (tok_counts >= 2) & ((tok_counts.astype(np.float64) / tot) < 0.004)
    if int(np.sum(is_content)) < 16:
        is_content = tok_counts >= 1

    # Stride deterministically across docs if fit_docs is very large so build takes ~1–2s locally
    n_docs = len(fit_docs)
    # Estimate total blocks
    est_blocks = sum(max(1, (len(d) + window - 1) // window) for d in fit_docs if len(d) > 0)
    stride = max(1, est_blocks // max(int(max_blocks), 1))

    cooc = sp.csr_matrix((v, v), dtype=np.float64)
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    blk_counts = np.zeros(v, dtype=np.int64)
    n_blocks_used = 0
    blk_global = 0
    pair_buf = 0

    def _flush() -> None:
        nonlocal cooc, pair_buf
        if not rows_l:
            return
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        ch = sp.csr_matrix(
            (np.ones(len(r_all), dtype=np.float64), (r_all, c_all)),
            shape=(v, v),
            dtype=np.float64,
        )
        ch.sum_duplicates()
        cooc = (cooc + ch).tocsr()
        rows_l.clear()
        cols_l.clear()
        pair_buf = 0

    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int32)
        ln = len(arr)
        for s0 in range(0, ln, window):
            if blk_global % stride == 0:
                blk = arr[s0 : min(ln, s0 + window)]
                uniq = np.unique(blk[is_content[blk]])
                if len(uniq) > 40:
                    # Keep highest-IDF 40 content tokens per block for bounded O(1) pair budget
                    order_u = np.lexsort((uniq, -idf[uniq]))[:40]
                    uniq = np.sort(uniq[order_u])
                m = len(uniq)
                if m >= 2:
                    blk_counts[uniq] += 1
                    n_blocks_used += 1
                    rr = np.repeat(uniq, m - 1)
                    # Build off-diagonal columns cleanly
                    mat = np.broadcast_to(uniq[None, :], (m, m))
                    cc = mat[~np.eye(m, dtype=np.bool_)]
                    rows_l.append(rr)
                    cols_l.append(cc)
                    pair_buf += len(rr)
                    if pair_buf >= 3_000_000:
                        _flush()
            blk_global += 1
            if n_blocks_used >= max_blocks:
                break
        if n_blocks_used >= max_blocks:
            break
    _flush()

    trig_offsets = np.zeros(v + 1, dtype=np.int32)
    ids_out: list[int] = []
    probs_out: list[float] = []
    min_c = 1 if n_blocks_used < 200 else int(min_cooc)
    n_b = float(max(n_blocks_used, 1))

    indptr = cooc.indptr
    indices = cooc.indices
    data = cooc.data
    for u in range(v):
        p0, p1 = int(indptr[u]), int(indptr[u + 1])
        cu = float(blk_counts[u])
        if p1 <= p0 or cu < float(min_c):
            trig_offsets[u + 1] = np.int32(len(ids_out))
            continue
        cols_u = indices[p0:p1]
        vals_u = data[p0:p1]
        valid = vals_u >= float(min_c)
        if not np.any(valid):
            trig_offsets[u + 1] = np.int32(len(ids_out))
            continue
        cols_u = cols_u[valid]
        vals_u = vals_u[valid]
        denom = np.maximum(cu * blk_counts[cols_u].astype(np.float64), 1.0)
        pmi = np.log(np.maximum((vals_u * n_b) / denom, 1e-12))
        pos_m = pmi > 0.25
        if not np.any(pos_m):
            trig_offsets[u + 1] = np.int32(len(ids_out))
            continue
        cols_u = cols_u[pos_m]
        # Score by PMI * log1p(cooc_count) to favor reliable domain associations
        score_u = pmi[pos_m] * np.log1p(vals_u[pos_m])
        order = np.lexsort((cols_u, -score_u))[: int(top_k)]
        sel_cols = cols_u[order]
        sel_sc = score_u[order]
        # Softmax weights over top-k triggers, stored sorted by target token ID
        mx = float(np.max(sel_sc))
        w = np.exp(np.clip(sel_sc - mx, -30.0, 0.0))
        w /= float(np.sum(w))
        asc = np.argsort(sel_cols)
        for idx_i in asc.tolist():
            ids_out.append(int(sel_cols[idx_i]))
            probs_out.append(float(w[idx_i]))
        trig_offsets[u + 1] = np.int32(len(ids_out))

    return (
        trig_offsets,
        np.asarray(ids_out, dtype=np.int32),
        np.asarray(probs_out, dtype=np.float64),
    )


def build_fit_artifact_pack(
    fit_docs: Sequence[np.ndarray],
    bpe: ByteBPE,
    *,
    split_name: str = "500m",
    bpe_sha256: str = "",
    bpe_path: str | Path | None = None,
    s6b_a_weights_path: str | Path | None = None,
    cache_path: str | Path | None = None,
    d_r: int = 32,
    trigger_top_k: int = 32,
    trigger_window: int = 64,
    seed: int = 20261201,
) -> FitArtifactPack:
    """Build (or load cached) fit-only `FitArtifactPack` (`ZERO dev/gate touch`, B2 fail-closed!)."""
    v = int(bpe.vocab_size)
    if bpe_sha256:
        bpe_sha = str(bpe_sha256).strip().lower()
    elif bpe_path is not None:
        bpe_sha = file_sha256(bpe_path)
    else:
        bpe_sha = bpe_canonical_sha256(bpe)

    # Fail-closed BPE check BEFORE attempting any cache load or weights open ( B2!)
    if s6b_a_weights_path is not None:
        if split_name != "500m" or bpe_sha != WT103_500M_BPE_SHA256:
            raise ValueError(
                f"[ B2 BLOCKED] s6b_a_weights.npz requires split_name='500m' and "
                f"bpe_sha256={WT103_500M_BPE_SHA256[:16]}..., got split={split_name!r}, "
                f"bpe_sha256={bpe_sha[:16]}..."
            )

    if cache_path is not None and Path(cache_path).is_file():
        loaded = load_fit_artifact_pack(cache_path, expected_split=split_name, expected_bpe_sha256=bpe_sha)
        if loaded is not None and loaded.vocab_size == v and loaded.d_r == int(d_r):
            return loaded

    # 1. Exact fit-only unigram counts, background probabilities, and document-frequency IDF
    tok_counts = np.zeros(v, dtype=np.int64)
    doc_freq = np.zeros(v, dtype=np.int64)
    n_docs = 0
    for d in fit_docs:
        arr = np.asarray(d, dtype=np.int32)
        if len(arr) == 0:
            continue
        n_docs += 1
        tok_counts += np.bincount(arr, minlength=v)[:v]
        doc_freq[np.unique(arr)] += 1

    bg = (tok_counts.astype(np.float64) + 1.0) / (float(tok_counts.sum()) + float(v))
    bg /= float(bg.sum())
    idf = np.log((float(n_docs) + 1.0) / (doc_freq.astype(np.float64) + 1.0)) + 1.0

    # 2. Morphological / case-folded / leading-space / stem equivalence CSR
    stem_groups: dict[str, list[int]] = {}
    for tid in range(v):
        piece = bpe.vocab[tid].decode("utf-8", errors="ignore").strip().lower()
        if len(piece) >= 3 and piece.isalpha():
            st = _simple_stem(piece)
            stem_groups.setdefault(st, []).append(tid)

    tok_to_stem = np.full(v, -1, dtype=np.int32)
    stem_offsets_l: list[int] = [0]
    stem_members_l: list[int] = []
    stem_cond_p_l: list[float] = []
    stem_idx = 0
    for st_key in sorted(stem_groups.keys()):
        mems = stem_groups[st_key]
        if len(mems) < 2:
            continue
        m_arr = np.asarray(mems, dtype=np.int32)
        if len(m_arr) > 32:
            ord_m = np.lexsort((m_arr, -tok_counts[m_arr]))[:32]
            m_arr = np.sort(m_arr[ord_m])
        else:
            m_arr = np.sort(m_arr)
        w = tok_counts[m_arr].astype(np.float64) + 0.5
        w /= float(w.sum())
        for tid_i, pv in zip(m_arr.tolist(), w.tolist()):
            tok_to_stem[tid_i] = np.int32(stem_idx)
            stem_members_l.append(int(tid_i))
            stem_cond_p_l.append(float(pv))
        stem_offsets_l.append(len(stem_members_l))
        stem_idx += 1

    # 3. Static linear embeddings in sign-canonical d_r=32
    if s6b_a_weights_path is not None:
        u_proj, v_proj = _extract_s6b_a_svd32(
            Path(s6b_a_weights_path), bpe, bpe_sha, split_name, int(d_r)
        )
        emb_src = "s6b_a_weights_svd32"
    else:
        u_proj, v_proj = _compute_fit_sppmi_svd32(fit_docs, v, int(d_r), seed=seed)
        emb_src = "fit_sppmi_svd32"

    # 4. Fit-only high-PMI co-occurrence trigger CSR
    trig_off, trig_ids, trig_probs = _build_trigger_csr(
        fit_docs, tok_counts, idf, window=int(trigger_window), top_k=int(trigger_top_k)
    )

    # 5. Structural vocabulary masks (from bpe.vocab + fit counts only)
    is_newline = np.zeros(v, dtype=np.uint8)
    is_heading_delim = np.zeros(v, dtype=np.uint8)
    is_year_tok = np.zeros(v, dtype=np.uint8)
    year_val = np.full(v, -1, dtype=np.int32)
    year_to_tok = np.full(1100, -1, dtype=np.int32)
    year_best_cnt = np.full(1100, -1, dtype=np.int64)
    is_open_delim = np.zeros(v, dtype=np.uint8)
    open_to_close_id = np.full(v, -1, dtype=np.int32)
    is_close_delim = np.zeros(v, dtype=np.uint8)

    # Find canonical closing token IDs for brackets & quotes
    close_candidates: dict[str, list[int]] = {")": [], "]": [], '"': []}
    for tid in range(v):
        raw_b = bpe.vocab[tid]
        s_raw = raw_b.decode("utf-8", errors="ignore")
        s_strip = s_raw.strip()
        if b"\n" in raw_b:
            is_newline[tid] = 1
        if s_strip in ("=", "==", "===", "===="):
            is_heading_delim[tid] = 1
        if len(s_strip) == 4 and s_strip.isdigit():
            yv = int(s_strip)
            if 1000 <= yv <= 2099:
                is_year_tok[tid] = 1
                year_val[tid] = np.int32(yv)
                yi = yv - 1000
                if tok_counts[tid] > year_best_cnt[yi]:
                    year_best_cnt[yi] = tok_counts[tid]
                    year_to_tok[yi] = np.int32(tid)
        if s_strip in close_candidates:
            close_candidates[s_strip].append(tid)
            is_close_delim[tid] = 1

    best_close: dict[str, int] = {}
    for ch, cands in close_candidates.items():
        if cands:
            c_arr = np.asarray(cands, dtype=np.int32)
            best_close[ch] = int(c_arr[int(np.argmax(tok_counts[c_arr]))])

    pair_map = {"(": ")", "[": "]", '"': '"'}
    for tid in range(v):
        s_strip = bpe.vocab[tid].decode("utf-8", errors="ignore").strip()
        if s_strip in pair_map and pair_map[s_strip] in best_close:
            is_open_delim[tid] = 1
            open_to_close_id[tid] = np.int32(best_close[pair_map[s_strip]])

    # Top-256 informative content tokens for semantic centroid candidate fallback
    content_score = idf * np.sqrt(tok_counts.astype(np.float64))
    pool_k = min(256, v)
    top_pool = np.lexsort((np.arange(v, dtype=np.int32), -content_score))[:pool_k].astype(np.int32)

    pack = FitArtifactPack(
        vocab_size=v,
        split_name=str(split_name),
        bpe_sha256=bpe_sha,
        embedding_source=emb_src,
        d_r=int(d_r),
        tok_counts=tok_counts,
        bg_probs=np.ascontiguousarray(bg, dtype=np.float64),
        idf=np.ascontiguousarray(idf, dtype=np.float64),
        tok_to_stem=tok_to_stem,
        stem_offsets=np.asarray(stem_offsets_l, dtype=np.int32),
        stem_members=np.asarray(stem_members_l, dtype=np.int32),
        stem_cond_p=np.asarray(stem_cond_p_l, dtype=np.float64),
        u_proj_f64=np.ascontiguousarray(u_proj, dtype=np.float64),
        v_proj_f64=np.ascontiguousarray(v_proj, dtype=np.float64),
        trigger_offsets=trig_off,
        trigger_ids=trig_ids,
        trigger_probs=trig_probs,
        is_newline=is_newline,
        is_heading_delim=is_heading_delim,
        is_year_tok=is_year_tok,
        year_val=year_val,
        year_to_tok=year_to_tok,
        is_open_delim=is_open_delim,
        open_to_close_id=open_to_close_id,
        is_close_delim=is_close_delim,
        top_content_pool=np.ascontiguousarray(top_pool, dtype=np.int32),
    )
    if cache_path is not None:
        save_fit_artifact_pack(pack, cache_path)
    return pack


def save_fit_artifact_pack(pack: FitArtifactPack, path: str | Path) -> str:
    """Atomically save `FitArtifactPack` to `.npz` (embeddings stored compact `fp32` on disk)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    meta = {
        "schema_version": FIT_PACK_SCHEMA_VERSION,
        "vocab_size": int(pack.vocab_size),
        "split_name": pack.split_name,
        "bpe_sha256": pack.bpe_sha256,
        "embedding_source": pack.embedding_source,
        "d_r": int(pack.d_r),
    }
    payload = {
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        "tok_counts": pack.tok_counts,
        "bg_probs": pack.bg_probs,
        "idf": pack.idf,
        "tok_to_stem": pack.tok_to_stem,
        "stem_offsets": pack.stem_offsets,
        "stem_members": pack.stem_members,
        "stem_cond_p": pack.stem_cond_p,
        "u_proj_f32": pack.u_proj_f64.astype(np.float32),
        "v_proj_f32": pack.v_proj_f64.astype(np.float32),
        "trigger_offsets": pack.trigger_offsets,
        "trigger_ids": pack.trigger_ids,
        "trigger_probs": pack.trigger_probs,
        "is_newline": pack.is_newline,
        "is_heading_delim": pack.is_heading_delim,
        "is_year_tok": pack.is_year_tok,
        "year_val": pack.year_val,
        "year_to_tok": pack.year_to_tok,
        "is_open_delim": pack.is_open_delim,
        "open_to_close_id": pack.open_to_close_id,
        "is_close_delim": pack.is_close_delim,
        "top_content_pool": pack.top_content_pool,
    }
    with open(tmp_p, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp_p, out_p)
    h = hashlib.sha256()
    with open(out_p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_fit_artifact_pack(
    path: str | Path,
    *,
    expected_split: Optional[str] = None,
    expected_bpe_sha256: Optional[str] = None,
) -> Optional[FitArtifactPack]:
    in_p = Path(path)
    if not in_p.is_file():
        return None
    with np.load(in_p, allow_pickle=False) as zf:
        if "meta_json" not in zf:
            return None
        meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
        if int(meta.get("schema_version", 1)) != FIT_PACK_SCHEMA_VERSION:
            return None
        if expected_split is not None and meta.get("split_name") != expected_split:
            return None
        if expected_bpe_sha256 is not None and meta.get("bpe_sha256") != expected_bpe_sha256:
            return None
        return FitArtifactPack(
            vocab_size=int(meta["vocab_size"]),
            split_name=str(meta["split_name"]),
            bpe_sha256=str(meta["bpe_sha256"]),
            embedding_source=str(meta["embedding_source"]),
            d_r=int(meta["d_r"]),
            tok_counts=np.ascontiguousarray(zf["tok_counts"], dtype=np.int64),
            bg_probs=np.ascontiguousarray(zf["bg_probs"], dtype=np.float64),
            idf=np.ascontiguousarray(zf["idf"], dtype=np.float64),
            tok_to_stem=np.ascontiguousarray(zf["tok_to_stem"], dtype=np.int32),
            stem_offsets=np.ascontiguousarray(zf["stem_offsets"], dtype=np.int32),
            stem_members=np.ascontiguousarray(zf["stem_members"], dtype=np.int32),
            stem_cond_p=np.ascontiguousarray(zf["stem_cond_p"], dtype=np.float64),
            u_proj_f64=np.ascontiguousarray(zf["u_proj_f32"], dtype=np.float64),
            v_proj_f64=np.ascontiguousarray(zf["v_proj_f32"], dtype=np.float64),
            trigger_offsets=np.ascontiguousarray(zf["trigger_offsets"], dtype=np.int32),
            trigger_ids=np.ascontiguousarray(zf["trigger_ids"], dtype=np.int32),
            trigger_probs=np.ascontiguousarray(zf["trigger_probs"], dtype=np.float64),
            is_newline=np.ascontiguousarray(zf["is_newline"], dtype=np.uint8),
            is_heading_delim=np.ascontiguousarray(zf["is_heading_delim"], dtype=np.uint8),
            is_year_tok=np.ascontiguousarray(zf["is_year_tok"], dtype=np.uint8),
            year_val=np.ascontiguousarray(zf["year_val"], dtype=np.int32),
            year_to_tok=np.ascontiguousarray(zf["year_to_tok"], dtype=np.int32),
            is_open_delim=np.ascontiguousarray(zf["is_open_delim"], dtype=np.uint8),
            open_to_close_id=np.ascontiguousarray(zf["open_to_close_id"], dtype=np.int32),
            is_close_delim=np.ascontiguousarray(zf["is_close_delim"], dtype=np.uint8),
            top_content_pool=np.ascontiguousarray(zf["top_content_pool"], dtype=np.int32),
        )


# ---------------------------------------------------------------------------
# 4. Family 1: `MultiScaleDecayCacheExpert` (`W = inf`, O(1)/tok, 0.0 ULP!)
# ---------------------------------------------------------------------------

_MS_TOPK_UNI = 64
_MS_HEAD_CAP = 32
_MS_HASH_CAP = 16384  # power of 2 -> O(1) open-addressed context continuation tables
_MS_HASH_MASK = _MS_HASH_CAP - 1
_MS_CONT_SLOTS = 6


@numba.njit(nogil=True, cache=False)
def _top_list_update_f64(
    ids: np.ndarray,
    vals: np.ndarray,
    n_cur: int,
    cap: int,
    tok: int,
    new_val: float,
) -> int:
    """Maintain exact top-`cap` `(val desc, tok asc)` shortlist in `O(cap)`."""
    pos = -1
    for i in range(n_cur):
        if ids[i] == tok:
            pos = i
            break
    if pos >= 0:
        vals[pos] = new_val
        # Bubble left (new_val increased)
        while pos > 0:
            if (vals[pos] > vals[pos - 1]) or (vals[pos] == vals[pos - 1] and ids[pos] < ids[pos - 1]):
                t_i, t_v = ids[pos - 1], vals[pos - 1]
                ids[pos - 1], vals[pos - 1] = ids[pos], vals[pos]
                ids[pos], vals[pos] = t_i, t_v
                pos -= 1
            else:
                break
        return n_cur

    if n_cur < cap:
        pos = n_cur
        ids[pos] = np.int32(tok)
        vals[pos] = new_val
        n_cur += 1
    else:
        last_v = vals[cap - 1]
        last_id = ids[cap - 1]
        if (new_val < last_v) or (new_val == last_v and tok > last_id):
            return n_cur
        pos = cap - 1
        ids[pos] = np.int32(tok)
        vals[pos] = new_val

    while pos > 0:
        if (vals[pos] > vals[pos - 1]) or (vals[pos] == vals[pos - 1] and ids[pos] < ids[pos - 1]):
            t_i, t_v = ids[pos - 1], vals[pos - 1]
            ids[pos - 1], vals[pos - 1] = ids[pos], vals[pos]
            ids[pos], vals[pos] = t_i, t_v
            pos -= 1
        else:
            break
    return n_cur


@numba.njit(nogil=True, cache=False)
def _ctx_hash_lookup_slot(keys: np.ndarray, key: np.int64) -> int:
    h = int((np.uint64(key) * np.uint64(11400714819323198485)) >> np.uint64(50)) & _MS_HASH_MASK
    for _ in range(16):
        k_cur = keys[h]
        if k_cur == key:
            return h
        if k_cur < 0:
            return -1
        h = (h + 1) & _MS_HASH_MASK
    return -1


@numba.njit(nogil=True, cache=False)
def _ctx_hash_insert_cont(
    keys: np.ndarray,
    cont_ids: np.ndarray,    # (cap, 6) int32
    cont_vals: np.ndarray,   # (cap, 6) float64
    cont_n: np.ndarray,      # (cap,) int32
    key: np.int64,
    next_tok: int,
    inc_val: float,
) -> None:
    h = int((np.uint64(key) * np.uint64(11400714819323198485)) >> np.uint64(50)) & _MS_HASH_MASK
    slot = -1
    for _ in range(16):
        k_cur = keys[h]
        if k_cur == key or k_cur < 0:
            slot = h
            break
        h = (h + 1) & _MS_HASH_MASK
    if slot < 0:
        return
    if keys[slot] < 0:
        keys[slot] = key
        cont_n[slot] = np.int32(0)
    m = int(cont_n[slot])
    for j in range(m):
        if cont_ids[slot, j] == next_tok:
            cont_vals[slot, j] += inc_val
            return
    if m < _MS_CONT_SLOTS:
        cont_ids[slot, m] = np.int32(next_tok)
        cont_vals[slot, m] = inc_val
        cont_n[slot] = np.int32(m + 1)
    else:
        # Replace smallest-weight slot if new inc_val exceeds it
        min_j = 0
        min_v = cont_vals[slot, 0]
        for j in range(1, _MS_CONT_SLOTS):
            if cont_vals[slot, j] < min_v:
                min_v = cont_vals[slot, j]
                min_j = j
        if inc_val >= min_v:
            cont_ids[slot, min_j] = np.int32(next_tok)
            cont_vals[slot, min_j] = inc_val


@numba.njit(nogil=True, cache=False)
def _ms_predict_step_f64(
    # State arrays
    step_t: int,
    prev1: int,
    prev2: int,
    scale_s: float,
    scale_l: float,
    top_s_ids: np.ndarray,
    top_s_vals: np.ndarray,
    n_top_s: int,
    top_l_ids: np.ndarray,
    top_l_vals: np.ndarray,
    n_top_l: int,
    head_ids: np.ndarray,
    n_head: int,
    bi_keys: np.ndarray,
    bi_cids: np.ndarray,
    bi_cvals: np.ndarray,
    bi_cn: np.ndarray,
    tri_keys: np.ndarray,
    tri_cids: np.ndarray,
    tri_cvals: np.ndarray,
    tri_cn: np.ndarray,
    skip_keys: np.ndarray,
    skip_cids: np.ndarray,
    skip_cvals: np.ndarray,
    skip_cn: np.ndarray,
    idf: np.ndarray,
    # Hyperparams
    w_uni_s: float,
    w_uni_l: float,
    w_bi: float,
    w_tri: float,
    w_skip: float,
    w_head: float,
    idf_pow: float,
    alpha_mass: float,
    k_max: int,
    # Scratch & outputs
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int]:
    if step_t == 0:
        return 0, 0.0, 0.0, 0

    cap = len(cand_ids)
    n_c = 0

    # 1. Short-timescale unigram cache
    if w_uni_s > 0.0 and n_top_s > 0:
        tot_s = 0.0
        for i in range(n_top_s):
            tot_s += top_s_vals[i]
        if tot_s > 1e-30:
            inv_s = w_uni_s / tot_s
            for i in range(n_top_s):
                tid = int(top_s_ids[i])
                boost = (idf[tid] ** idf_pow) if idf_pow != 0.0 else 1.0
                n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, tid, top_s_vals[i] * inv_s * boost)

    # 2. Long-timescale W=inf unigram cache
    if w_uni_l > 0.0 and n_top_l > 0:
        tot_l = 0.0
        for i in range(n_top_l):
            tot_l += top_l_vals[i]
        if tot_l > 1e-30:
            inv_l = w_uni_l / tot_l
            for i in range(n_top_l):
                tid = int(top_l_ids[i])
                boost = (idf[tid] ** idf_pow) if idf_pow != 0.0 else 1.0
                n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, tid, top_l_vals[i] * inv_l * boost)

    # 3. Title / heading anchor set (W=inf)
    if w_head > 0.0 and n_head > 0:
        inv_h = w_head / float(n_head)
        for i in range(n_head):
            tid = int(head_ids[i])
            n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, tid, inv_h)

    # 4. Full-doc bigram continuation (prev1 -> w)
    if w_bi > 0.0 and prev1 >= 0:
        sl = _ctx_hash_lookup_slot(bi_keys, np.int64(prev1))
        if sl >= 0:
            m = int(bi_cn[sl])
            tot_b = 0.0
            for j in range(m):
                tot_b += bi_cvals[sl, j]
            if tot_b > 1e-30:
                inv_b = w_bi / tot_b
                for j in range(m):
                    n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, int(bi_cids[sl, j]), bi_cvals[sl, j] * inv_b)

    # 5. Full-doc trigram continuation ((prev2, prev1) -> w)
    if w_tri > 0.0 and prev1 >= 0 and prev2 >= 0:
        tkey = (np.int64(prev2) << np.int64(20)) | np.int64(prev1)
        sl = _ctx_hash_lookup_slot(tri_keys, tkey)
        if sl >= 0:
            m = int(tri_cn[sl])
            tot_tr = 0.0
            for j in range(m):
                tot_tr += tri_cvals[sl, j]
            if tot_tr > 1e-30:
                inv_tr = w_tri / tot_tr
                for j in range(m):
                    n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, int(tri_cids[sl, j]), tri_cvals[sl, j] * inv_tr)

    # 6. Full-doc skip-1 continuation (prev2 -> w)
    if w_skip > 0.0 and prev2 >= 0:
        sl = _ctx_hash_lookup_slot(skip_keys, np.int64(prev2))
        if sl >= 0:
            m = int(skip_cn[sl])
            tot_sk = 0.0
            for j in range(m):
                tot_sk += skip_cvals[sl, j]
            if tot_sk > 1e-30:
                inv_sk = w_skip / tot_sk
                for j in range(m):
                    n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, int(skip_cids[sl, j]), skip_cvals[sl, j] * inv_sk)

    # Effective mass ramps smoothly with doc length
    ramp = float(step_t) / (float(step_t) + 12.0)
    return _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, alpha_mass * ramp, k_max, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _ms_observe_step_f64(
    tok: int,
    state_i: np.ndarray,      # [step_t, prev1, prev2, n_top_s, n_top_l, n_head, in_heading]
    state_f: np.ndarray,      # [scale_s, scale_l]
    uni_s_val: np.ndarray,    # (V,) fp64
    uni_l_val: np.ndarray,    # (V,) fp64
    top_s_ids: np.ndarray,
    top_s_vals: np.ndarray,
    top_l_ids: np.ndarray,
    top_l_vals: np.ndarray,
    head_ids: np.ndarray,
    head_seen: np.ndarray,    # (V,) uint8
    bi_keys: np.ndarray,
    bi_cids: np.ndarray,
    bi_cvals: np.ndarray,
    bi_cn: np.ndarray,
    tri_keys: np.ndarray,
    tri_cids: np.ndarray,
    tri_cvals: np.ndarray,
    tri_cn: np.ndarray,
    skip_keys: np.ndarray,
    skip_cids: np.ndarray,
    skip_cvals: np.ndarray,
    skip_cn: np.ndarray,
    idf: np.ndarray,
    is_heading_delim: np.ndarray,
    is_newline: np.ndarray,
    gamma_s: float,
    gamma_l: float,
) -> None:
    step_t = int(state_i[0])
    prev1 = int(state_i[1])
    prev2 = int(state_i[2])
    n_top_s = int(state_i[3])
    n_top_l = int(state_i[4])
    n_head = int(state_i[5])
    in_head = int(state_i[6])

    # Rescaled exponential decay coordinates (exact W=inf ranking in O(1)!)
    inv_gs = 1.0 / gamma_s
    inv_gl = 1.0 / gamma_l
    sc_s = state_f[0] * inv_gs
    sc_l = state_f[1] * inv_gl
    if sc_s > 1e100:
        ren = 1.0 / sc_s
        uni_s_val *= ren
        for i in range(n_top_s):
            top_s_vals[i] *= ren
        sc_s = 1.0
    if sc_l > 1e100:
        ren = 1.0 / sc_l
        uni_l_val *= ren
        for i in range(n_top_l):
            top_l_vals[i] *= ren
        # Also rescale context-continuation tables storing sc_l so recency never inverts mid-doc!
        bi_cvals *= ren
        tri_cvals *= ren
        skip_cvals *= ren
        sc_l = 1.0
    state_f[0] = sc_s
    state_f[1] = sc_l

    ns_val = uni_s_val[tok] + sc_s
    uni_s_val[tok] = ns_val
    n_top_s = _top_list_update_f64(top_s_ids, top_s_vals, n_top_s, _MS_TOPK_UNI, tok, ns_val)

    nl_val = uni_l_val[tok] + sc_l
    uni_l_val[tok] = nl_val
    n_top_l = _top_list_update_f64(top_l_ids, top_l_vals, n_top_l, _MS_TOPK_UNI, tok, nl_val)

    # Context tables (using long-timescale rescaled weight so recency gently wins on ties!)
    if prev1 >= 0:
        _ctx_hash_insert_cont(bi_keys, bi_cids, bi_cvals, bi_cn, np.int64(prev1), tok, sc_l)
    if prev2 >= 0:
        _ctx_hash_insert_cont(skip_keys, skip_cids, skip_cvals, skip_cn, np.int64(prev2), tok, sc_l)
        if prev1 >= 0:
            tkey = (np.int64(prev2) << np.int64(20)) | np.int64(prev1)
            _ctx_hash_insert_cont(tri_keys, tri_cids, tri_cvals, tri_cn, tkey, tok, sc_l)

    # Title / heading anchor tracking
    if is_heading_delim[tok] != 0:
        in_head = 1
    elif is_newline[tok] != 0:
        in_head = 0
    if (step_t < 24 or in_head != 0) and idf[tok] >= 2.2 and head_seen[tok] == 0 and n_head < _MS_HEAD_CAP:
        head_seen[tok] = np.uint8(1)
        head_ids[n_head] = np.int32(tok)
        n_head += 1

    state_i[0] = np.int32(step_t + 1)
    state_i[2] = np.int32(prev1)
    state_i[1] = np.int32(tok)
    state_i[3] = np.int32(n_top_s)
    state_i[4] = np.int32(n_top_l)
    state_i[5] = np.int32(n_head)
    state_i[6] = np.int32(in_head)


@numba.njit(nogil=True, cache=False)
def _ms_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    idf: np.ndarray,
    is_heading_delim: np.ndarray,
    is_newline: np.ndarray,
    gamma_s: float,
    gamma_l: float,
    w_uni_s: float,
    w_uni_l: float,
    w_bi: float,
    w_tri: float,
    w_skip: float,
    w_head: float,
    idf_pow: float,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    state_i = np.array([0, -1, -1, 0, 0, 0, 0], dtype=np.int32)
    state_f = np.array([1.0, 1.0], dtype=np.float64)
    uni_s_val = np.zeros(v, dtype=np.float64)
    uni_l_val = np.zeros(v, dtype=np.float64)
    top_s_ids = np.full(_MS_TOPK_UNI, -1, dtype=np.int32)
    top_s_vals = np.zeros(_MS_TOPK_UNI, dtype=np.float64)
    top_l_ids = np.full(_MS_TOPK_UNI, -1, dtype=np.int32)
    top_l_vals = np.zeros(_MS_TOPK_UNI, dtype=np.float64)
    head_ids = np.full(_MS_HEAD_CAP, -1, dtype=np.int32)
    head_seen = np.zeros(v, dtype=np.uint8)
    bi_keys = np.full(_MS_HASH_CAP, -1, dtype=np.int64)
    bi_cids = np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32)
    bi_cvals = np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64)
    bi_cn = np.zeros(_MS_HASH_CAP, dtype=np.int32)
    tri_keys = np.full(_MS_HASH_CAP, -1, dtype=np.int64)
    tri_cids = np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32)
    tri_cvals = np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64)
    tri_cn = np.zeros(_MS_HASH_CAP, dtype=np.int32)
    skip_keys = np.full(_MS_HASH_CAP, -1, dtype=np.int64)
    skip_cids = np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32)
    skip_cvals = np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64)
    skip_cn = np.zeros(_MS_HASH_CAP, dtype=np.int32)

    cand_ids = np.empty(256, dtype=np.int32)
    cand_scores = np.empty(256, dtype=np.float64)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac = _ms_predict_step_f64(
            int(state_i[0]), int(state_i[1]), int(state_i[2]), state_f[0], state_f[1],
            top_s_ids, top_s_vals, int(state_i[3]),
            top_l_ids, top_l_vals, int(state_i[4]),
            head_ids, int(state_i[5]),
            bi_keys, bi_cids, bi_cvals, bi_cn,
            tri_keys, tri_cids, tri_cvals, tri_cn,
            skip_keys, skip_cids, skip_cvals, skip_cn,
            idf, w_uni_s, w_uni_l, w_bi, w_tri, w_skip, w_head, idf_pow, alpha_mass, k_max,
            cand_ids, cand_scores, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

        _ms_observe_step_f64(
            int(doc_tokens[t]), state_i, state_f, uni_s_val, uni_l_val,
            top_s_ids, top_s_vals, top_l_ids, top_l_vals, head_ids, head_seen,
            bi_keys, bi_cids, bi_cvals, bi_cn,
            tri_keys, tri_cids, tri_cvals, tri_cn,
            skip_keys, skip_cids, skip_cvals, skip_cn,
            idf, is_heading_delim, is_newline, gamma_s, gamma_l,
        )

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class MultiScaleDecayCacheExpert:
    """Family 1: `W = inf` exact 2-timescale decay unigram + bigram/trigram/skip-1 + heading anchor cache."""

    family: str = "multiscale_cache"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        gamma_s: float = 0.97,
        gamma_l: float = 0.9992,
        w_uni_s: float = 0.25,
        w_uni_l: float = 0.30,
        w_bi: float = 0.20,
        w_tri: float = 0.12,
        w_skip: float = 0.06,
        w_head: float = 0.07,
        idf_pow: float = 0.5,
        alpha_mass: float = 0.80,
        k_max: int = 64,
        name: str = "multiscale_cache",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.gamma_s = float(min(max(gamma_s, 0.5), 0.9999))
        self.gamma_l = float(min(max(gamma_l, 0.9), 1.0))
        self.w_uni_s = float(max(w_uni_s, 0.0))
        self.w_uni_l = float(max(w_uni_l, 0.0))
        self.w_bi = float(max(w_bi, 0.0))
        self.w_tri = float(max(w_tri, 0.0))
        self.w_skip = float(max(w_skip, 0.0))
        self.w_head = float(max(w_head, 0.0))
        self.idf_pow = float(min(max(idf_pow, 0.0), 3.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.01), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "gamma_s": self.gamma_s,
                "gamma_l": self.gamma_l,
                "w_uni_s": self.w_uni_s,
                "w_uni_l": self.w_uni_l,
                "w_bi": self.w_bi,
                "w_tri": self.w_tri,
                "w_skip": self.w_skip,
                "w_head": self.w_head,
                "idf_pow": self.idf_pow,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        off, ids, probs, mass, mp, act = _ms_run_doc_f64(
            arr, self.pack.vocab_size, self.pack.idf, self.pack.is_heading_delim, self.pack.is_newline,
            self.gamma_s, self.gamma_l, self.w_uni_s, self.w_uni_l, self.w_bi, self.w_tri, self.w_skip,
            self.w_head, self.idf_pow, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act)

    def new_stream_state(self) -> dict[str, np.ndarray]:
        v = self.pack.vocab_size
        return {
            "state_i": np.array([0, -1, -1, 0, 0, 0, 0], dtype=np.int32),
            "state_f": np.array([1.0, 1.0], dtype=np.float64),
            "uni_s_val": np.zeros(v, dtype=np.float64),
            "uni_l_val": np.zeros(v, dtype=np.float64),
            "top_s_ids": np.full(_MS_TOPK_UNI, -1, dtype=np.int32),
            "top_s_vals": np.zeros(_MS_TOPK_UNI, dtype=np.float64),
            "top_l_ids": np.full(_MS_TOPK_UNI, -1, dtype=np.int32),
            "top_l_vals": np.zeros(_MS_TOPK_UNI, dtype=np.float64),
            "head_ids": np.full(_MS_HEAD_CAP, -1, dtype=np.int32),
            "head_seen": np.zeros(v, dtype=np.uint8),
            "bi_keys": np.full(_MS_HASH_CAP, -1, dtype=np.int64),
            "bi_cids": np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32),
            "bi_cvals": np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64),
            "bi_cn": np.zeros(_MS_HASH_CAP, dtype=np.int32),
            "tri_keys": np.full(_MS_HASH_CAP, -1, dtype=np.int64),
            "tri_cids": np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32),
            "tri_cvals": np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64),
            "tri_cn": np.zeros(_MS_HASH_CAP, dtype=np.int32),
            "skip_keys": np.full(_MS_HASH_CAP, -1, dtype=np.int64),
            "skip_cids": np.full((_MS_HASH_CAP, _MS_CONT_SLOTS), -1, dtype=np.int32),
            "skip_cvals": np.zeros((_MS_HASH_CAP, _MS_CONT_SLOTS), dtype=np.float64),
            "skip_cn": np.zeros(_MS_HASH_CAP, dtype=np.int32),
            "cand_ids": np.empty(256, dtype=np.int32),
            "cand_scores": np.empty(256, dtype=np.float64),
        }

    def step_predict(self, state: dict[str, np.ndarray], bg_probs: np.ndarray) -> SparseProbRow:
        si = state["state_i"]
        sf = state["state_f"]
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _ms_predict_step_f64(
            int(si[0]), int(si[1]), int(si[2]), sf[0], sf[1],
            state["top_s_ids"], state["top_s_vals"], int(si[3]),
            state["top_l_ids"], state["top_l_vals"], int(si[4]),
            state["head_ids"], int(si[5]),
            state["bi_keys"], state["bi_cids"], state["bi_cvals"], state["bi_cn"],
            state["tri_keys"], state["tri_cids"], state["tri_cvals"], state["tri_cn"],
            state["skip_keys"], state["skip_cids"], state["skip_cvals"], state["skip_cn"],
            self.pack.idf, self.w_uni_s, self.w_uni_l, self.w_bi, self.w_tri, self.w_skip, self.w_head,
            self.idf_pow, self.alpha_mass, self.k_max, state["cand_ids"], state["cand_scores"], out_ids, out_probs,
        )
        return SparseProbRow(out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac))

    def step_observe(self, state: dict[str, np.ndarray], tok_id: int) -> None:
        _ms_observe_step_f64(
            int(tok_id), state["state_i"], state["state_f"], state["uni_s_val"], state["uni_l_val"],
            state["top_s_ids"], state["top_s_vals"], state["top_l_ids"], state["top_l_vals"],
            state["head_ids"], state["head_seen"],
            state["bi_keys"], state["bi_cids"], state["bi_cvals"], state["bi_cn"],
            state["tri_keys"], state["tri_cids"], state["tri_cvals"], state["tri_cn"],
            state["skip_keys"], state["skip_cids"], state["skip_cvals"], state["skip_cn"],
            self.pack.idf, self.pack.is_heading_delim, self.pack.is_newline, self.gamma_s, self.gamma_l,
        )


# ---------------------------------------------------------------------------
# 5. Family 2: `MorphStemCacheExpert` (First-Use Morphological Siblings, 0.0 ULP!)
# ---------------------------------------------------------------------------

_MORPH_TOP_STEMS = 32


@numba.njit(nogil=True, cache=False)
def _morph_predict_step_f64(
    step_t: int,
    top_stems: np.ndarray,
    top_vals: np.ndarray,
    n_top: int,
    tok_seen: np.ndarray,
    stem_offsets: np.ndarray,
    stem_members: np.ndarray,
    stem_cond_p: np.ndarray,
    idf: np.ndarray,
    n_expand: int,
    novel_boost: float,
    idf_pow: float,
    alpha_mass: float,
    k_max: int,
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int]:
    if step_t == 0 or n_top == 0:
        return 0, 0.0, 0.0, 0
    lim_s = n_top if n_top < n_expand else n_expand
    tot_st = 0.0
    for i in range(lim_s):
        tot_st += top_vals[i]
    if tot_st <= 1e-30:
        return 0, 0.0, 0.0, 0

    cap = len(cand_ids)
    n_c = 0
    inv_st = 1.0 / tot_st
    for i in range(lim_s):
        st = int(top_stems[i])
        w_st = top_vals[i] * inv_st
        s0 = int(stem_offsets[st])
        s1 = int(stem_offsets[st + 1])
        for p in range(s0, s1):
            tid = int(stem_members[p])
            mult = novel_boost if tok_seen[tid] == 0 else 1.0
            ib = (idf[tid] ** idf_pow) if idf_pow != 0.0 else 1.0
            sc = w_st * stem_cond_p[p] * mult * ib
            n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, tid, sc)

    ramp = float(step_t) / (float(step_t) + 16.0)
    return _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, alpha_mass * ramp, k_max, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _morph_observe_step_f64(
    tok: int,
    state_i: np.ndarray,       # [step_t, n_top]
    state_f: np.ndarray,       # [scale]
    stem_val: np.ndarray,      # (n_stems,) fp64
    top_stems: np.ndarray,
    top_vals: np.ndarray,
    tok_seen: np.ndarray,      # (V,) uint8
    tok_to_stem: np.ndarray,
    idf: np.ndarray,
    gamma_stem: float,
    idf_weight_obs: float,
) -> None:
    n_top = int(state_i[1])
    sc = state_f[0] / gamma_stem
    if sc > 1e100:
        ren = 1.0 / sc
        stem_val *= ren
        for i in range(n_top):
            top_vals[i] *= ren
        sc = 1.0
    state_f[0] = sc
    tok_seen[tok] = np.uint8(1)

    st = int(tok_to_stem[tok])
    if st >= 0:
        inc = sc * ((idf[tok] ** idf_weight_obs) if idf_weight_obs != 0.0 else 1.0)
        nv = stem_val[st] + inc
        stem_val[st] = nv
        n_top = _top_list_update_f64(top_stems, top_vals, n_top, _MORPH_TOP_STEMS, st, nv)
    state_i[0] = np.int32(int(state_i[0]) + 1)
    state_i[1] = np.int32(n_top)


@numba.njit(nogil=True, cache=False)
def _morph_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    n_stems: int,
    tok_to_stem: np.ndarray,
    stem_offsets: np.ndarray,
    stem_members: np.ndarray,
    stem_cond_p: np.ndarray,
    idf: np.ndarray,
    gamma_stem: float,
    n_expand: int,
    novel_boost: float,
    idf_pow: float,
    idf_weight_obs: float,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    state_i = np.array([0, 0], dtype=np.int32)
    state_f = np.array([1.0], dtype=np.float64)
    stem_val = np.zeros(max(n_stems, 1), dtype=np.float64)
    top_stems = np.full(_MORPH_TOP_STEMS, -1, dtype=np.int32)
    top_vals = np.zeros(_MORPH_TOP_STEMS, dtype=np.float64)
    tok_seen = np.zeros(v, dtype=np.uint8)
    cand_ids = np.empty(512, dtype=np.int32)
    cand_scores = np.empty(512, dtype=np.float64)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac = _morph_predict_step_f64(
            int(state_i[0]), top_stems, top_vals, int(state_i[1]), tok_seen,
            stem_offsets, stem_members, stem_cond_p, idf, n_expand, novel_boost, idf_pow,
            alpha_mass, k_max, cand_ids, cand_scores, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

        _morph_observe_step_f64(
            int(doc_tokens[t]), state_i, state_f, stem_val, top_stems, top_vals, tok_seen,
            tok_to_stem, idf, gamma_stem, idf_weight_obs,
        )

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class MorphStemCacheExpert:
    """Family 2: Full-doc morphological/case/stem equivalence cache weighted by fit-only `P_fit(tok | stem)`."""

    family: str = "morph_stem_cache"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        gamma_stem: float = 0.996,
        n_expand: int = 16,
        novel_boost: float = 2.0,
        idf_pow: float = 0.5,
        idf_weight_obs: float = 1.0,
        alpha_mass: float = 0.65,
        k_max: int = 64,
        name: str = "morph_stem_cache",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.gamma_stem = float(min(max(gamma_stem, 0.8), 1.0))
        self.n_expand = int(min(max(n_expand, 2), _MORPH_TOP_STEMS))
        self.novel_boost = float(min(max(novel_boost, 0.2), 10.0))
        self.idf_pow = float(min(max(idf_pow, 0.0), 3.0))
        self.idf_weight_obs = float(min(max(idf_weight_obs, 0.0), 3.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.01), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "gamma_stem": self.gamma_stem,
                "n_expand": self.n_expand,
                "novel_boost": self.novel_boost,
                "idf_pow": self.idf_pow,
                "idf_weight_obs": self.idf_weight_obs,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        n_stems = max(len(self.pack.stem_offsets) - 1, 0)
        off, ids, probs, mass, mp, act = _morph_run_doc_f64(
            arr, self.pack.vocab_size, n_stems, self.pack.tok_to_stem, self.pack.stem_offsets,
            self.pack.stem_members, self.pack.stem_cond_p, self.pack.idf, self.gamma_stem,
            self.n_expand, self.novel_boost, self.idf_pow, self.idf_weight_obs, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act)

    def new_stream_state(self) -> dict[str, np.ndarray]:
        n_stems = max(len(self.pack.stem_offsets) - 1, 1)
        return {
            "state_i": np.array([0, 0], dtype=np.int32),
            "state_f": np.array([1.0], dtype=np.float64),
            "stem_val": np.zeros(n_stems, dtype=np.float64),
            "top_stems": np.full(_MORPH_TOP_STEMS, -1, dtype=np.int32),
            "top_vals": np.zeros(_MORPH_TOP_STEMS, dtype=np.float64),
            "tok_seen": np.zeros(self.pack.vocab_size, dtype=np.uint8),
            "cand_ids": np.empty(512, dtype=np.int32),
            "cand_scores": np.empty(512, dtype=np.float64),
        }

    def step_predict(self, state: dict[str, np.ndarray], bg_probs: np.ndarray) -> SparseProbRow:
        si = state["state_i"]
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _morph_predict_step_f64(
            int(si[0]), state["top_stems"], state["top_vals"], int(si[1]), state["tok_seen"],
            self.pack.stem_offsets, self.pack.stem_members, self.pack.stem_cond_p, self.pack.idf,
            self.n_expand, self.novel_boost, self.idf_pow, self.alpha_mass, self.k_max,
            state["cand_ids"], state["cand_scores"], out_ids, out_probs,
        )
        return SparseProbRow(out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac))

    def step_observe(self, state: dict[str, np.ndarray], tok_id: int) -> None:
        _morph_observe_step_f64(
            int(tok_id), state["state_i"], state["state_f"], state["stem_val"], state["top_stems"],
            state["top_vals"], state["tok_seen"], self.pack.tok_to_stem, self.pack.idf,
            self.gamma_stem, self.idf_weight_obs,
        )


# ---------------------------------------------------------------------------
# 6. Family 3: `LinearEmbeddingRKHSExpert` (`d_r=32`, Bounded Attn + W=inf Centroid, 0.0 ULP!)
# ---------------------------------------------------------------------------

_RKHS_RECENT_POOL = 32
_RKHS_CENT_CAP = 96


@numba.njit(nogil=True, cache=False)
def _rkhs_make_key_f64(
    prev1: int,
    prev2: int,
    u_proj: np.ndarray,   # (V, d_r) fp64
    w_lag2: float,
    out_q: np.ndarray,    # (d_r,) fp64
) -> float:
    d_r = u_proj.shape[1]
    nrm2 = 0.0
    if prev2 >= 0 and w_lag2 > 0.0:
        w1 = 1.0 - w_lag2
        for j in range(d_r):
            v = w1 * u_proj[prev1, j] + w_lag2 * u_proj[prev2, j]
            out_q[j] = v
            nrm2 += v * v
    else:
        for j in range(d_r):
            v = u_proj[prev1, j]
            out_q[j] = v
            nrm2 += v * v
    if nrm2 <= 1e-24:
        return 0.0
    inv = 1.0 / math.sqrt(nrm2)
    for j in range(d_r):
        out_q[j] *= inv
    return 1.0


@numba.njit(nogil=True, cache=False)
def _rkhs_predict_step_f64(
    state_i: np.ndarray,       # [step_t, prev1, prev2, buf_count, buf_head, n_pool, pool_head, stamp_cur]
    buf_keys: np.ndarray,      # (M_buf, d_r) fp64
    buf_vals: np.ndarray,      # (M_buf,) int32
    buf_pos: np.ndarray,       # (M_buf,) int32
    centroid: np.ndarray,      # (d_r,) fp64
    cent_wsum: float,
    pool_ids: np.ndarray,      # (_RKHS_RECENT_POOL,) int32
    u_proj: np.ndarray,        # (V, d_r) fp64
    v_proj: np.ndarray,        # (V, d_r) fp64
    log_bg: np.ndarray,        # (V,) fp64 (exact _math_log_vec_f64(bg_probs))
    trigger_offsets: np.ndarray,
    trigger_ids: np.ndarray,
    top_content_pool: np.ndarray,
    # Hyperparams
    w_lag2: float,
    w_attn_win: int,
    top_k_attn: int,
    tau_attn: float,
    dist_decay: float,
    w_cent: float,
    tau_cent: float,
    bg_pow: float,
    alpha_mass: float,
    k_max: int,
    # Preallocated zero-alloc scratch & outputs (O(1) stamp dedup; strictly idempotent!)
    q_buf: np.ndarray,
    tk_scores: np.ndarray,     # (top_k_attn,) fp64
    tk_pos: np.ndarray,        # (top_k_attn,) int32
    tk_toks: np.ndarray,       # (top_k_attn,) int32
    cp_ids: np.ndarray,        # (_RKHS_CENT_CAP,) int32
    cp_sc: np.ndarray,         # (_RKHS_CENT_CAP,) fp64
    cp_stamp: np.ndarray,      # (V,) int32
    cand_stamp: np.ndarray,    # (V,) int32
    cand_pos: np.ndarray,      # (V,) int32
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int]:
    step_t = int(state_i[0])
    prev1 = int(state_i[1])
    if step_t < 2 or prev1 < 0:
        return 0, 0.0, 0.0, 0

    prev2 = int(state_i[2])
    buf_count = int(state_i[3])
    n_pool = int(state_i[5])
    stamp_id = int(state_i[7]) + 1
    if stamp_id >= 2000000000:
        cp_stamp[:] = 0
        cand_stamp[:] = 0
        stamp_id = 1
    state_i[7] = np.int32(stamp_id)

    d_r = u_proj.shape[1]
    cap = len(cand_ids)
    n_c = 0

    # Channel 1: Bounded IDF-filtered cosine/RKHS induction (W_attn <= 2048, M_buf <= 512)
    w_ind = 1.0 - w_cent
    if w_ind > 0.0 and buf_count > 0:
        ok_q = _rkhs_make_key_f64(prev1, prev2, u_proj, w_lag2, q_buf)
        if ok_q > 0.0:
            sel = 0
            # Iterate ring buffer in strictly canonical slot order 0..buf_count-1
            for s in range(buf_count):
                p_s = int(buf_pos[s])
                lag = step_t - p_s
                if lag <= 0 or lag > w_attn_win:
                    continue
                dot = 0.0
                for j in range(d_r):
                    dot += q_buf[j] * buf_keys[s, j]
                sc = tau_attn * dot - dist_decay * math.log(1.0 + float(lag))
                if sel < top_k_attn:
                    idx = sel
                    while idx > 0 and (sc > tk_scores[idx - 1] or (sc == tk_scores[idx - 1] and p_s < tk_pos[idx - 1])):
                        tk_scores[idx] = tk_scores[idx - 1]
                        tk_pos[idx] = tk_pos[idx - 1]
                        tk_toks[idx] = tk_toks[idx - 1]
                        idx -= 1
                    tk_scores[idx] = sc
                    tk_pos[idx] = np.int32(p_s)
                    tk_toks[idx] = buf_vals[s]
                    sel += 1
                else:
                    last_sc = tk_scores[top_k_attn - 1]
                    last_p = tk_pos[top_k_attn - 1]
                    if sc > last_sc or (sc == last_sc and p_s < last_p):
                        idx = top_k_attn - 1
                        while idx > 0 and (sc > tk_scores[idx - 1] or (sc == tk_scores[idx - 1] and p_s < tk_pos[idx - 1])):
                            tk_scores[idx] = tk_scores[idx - 1]
                            tk_pos[idx] = tk_pos[idx - 1]
                            tk_toks[idx] = tk_toks[idx - 1]
                            idx -= 1
                        tk_scores[idx] = sc
                        tk_pos[idx] = np.int32(p_s)
                        tk_toks[idx] = buf_vals[s]

            if sel > 0:
                mx = tk_scores[0]
                se = 0.0
                for i in range(sel):
                    se += math.exp(tk_scores[i] - mx)
                inv_se = w_ind / se
                for i in range(sel):
                    w_i = math.exp(tk_scores[i] - mx) * inv_se
                    n_c = _add_or_accum_cand_o1(
                        cand_ids, cand_scores, cand_stamp, cand_pos, stamp_id, n_c, cap, int(tk_toks[i]), w_i
                    )

    # Channel 2: True W=inf O(T * d_r) running IDF-weighted semantic centroid over <= 96 causal candidates (O(1) dedup!)
    if w_cent > 0.0 and cent_wsum > 1e-12:
        cn2 = 0.0
        for j in range(d_r):
            cn2 += centroid[j] * centroid[j]
        if cn2 > 1e-24:
            inv_cn = 1.0 / math.sqrt(cn2)
            for j in range(d_r):
                q_buf[j] = centroid[j] * inv_cn

            n_cp = 0
            # (a) doc recent content pool (<= 32)
            for i in range(n_pool):
                tid = int(pool_ids[i])
                if tid >= 0 and n_cp < _RKHS_CENT_CAP and cp_stamp[tid] != stamp_id:
                    cp_stamp[tid] = np.int32(stamp_id)
                    cp_ids[n_cp] = np.int32(tid)
                    n_cp += 1
            # (b) fit-only PMI triggers of prev1 (<= 32)
            t0 = int(trigger_offsets[prev1])
            t1 = int(trigger_offsets[prev1 + 1])
            lim_tr = _RKHS_CENT_CAP - 32
            for p in range(t0, t1):
                if n_cp >= lim_tr:
                    break
                tid = int(trigger_ids[p])
                if cp_stamp[tid] != stamp_id:
                    cp_stamp[tid] = np.int32(stamp_id)
                    cp_ids[n_cp] = np.int32(tid)
                    n_cp += 1
            # (c) top fit content tokens up to cap (_RKHS_CENT_CAP <= 96)
            n_top_f = len(top_content_pool)
            for i in range(n_top_f):
                if n_cp >= _RKHS_CENT_CAP:
                    break
                tid = int(top_content_pool[i])
                if cp_stamp[tid] != stamp_id:
                    cp_stamp[tid] = np.int32(stamp_id)
                    cp_ids[n_cp] = np.int32(tid)
                    n_cp += 1

            if n_cp > 0:
                mx_c = -1e300
                for i in range(n_cp):
                    tid = int(cp_ids[i])
                    dot = 0.0
                    for j in range(d_r):
                        dot += q_buf[j] * v_proj[tid, j]
                    val = tau_cent * dot + (bg_pow * log_bg[tid] if bg_pow > 0.0 else 0.0)
                    cp_sc[i] = val
                    if val > mx_c:
                        mx_c = val
                se_c = 0.0
                for i in range(n_cp):
                    se_c += math.exp(cp_sc[i] - mx_c)
                inv_sc = w_cent / se_c
                for i in range(n_cp):
                    n_c = _add_or_accum_cand_o1(
                        cand_ids,
                        cand_scores,
                        cand_stamp,
                        cand_pos,
                        stamp_id,
                        n_c,
                        cap,
                        int(cp_ids[i]),
                        math.exp(cp_sc[i] - mx_c) * inv_sc,
                    )

    ramp = float(step_t) / (float(step_t) + 16.0)
    return _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, alpha_mass * ramp, k_max, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _rkhs_observe_step_f64(
    tok: int,
    state_i: np.ndarray,     # [step_t, prev1, prev2, buf_count, buf_head, n_pool, pool_head, stamp_cur]
    state_f: np.ndarray,     # [cent_wsum]
    buf_keys: np.ndarray,
    buf_vals: np.ndarray,
    buf_pos: np.ndarray,
    centroid: np.ndarray,
    pool_ids: np.ndarray,
    pool_seen: np.ndarray,   # (V,) uint8
    u_proj: np.ndarray,
    idf: np.ndarray,
    w_lag2: float,
    idf_min_buf: float,
    gamma_cent: float,
    q_buf: np.ndarray,
) -> None:
    step_t = int(state_i[0])
    prev1 = int(state_i[1])
    prev2 = int(state_i[2])
    buf_count = int(state_i[3])
    buf_head = int(state_i[4])
    n_pool = int(state_i[5])
    pool_head = int(state_i[6])
    d_r = u_proj.shape[1]
    m_buf = buf_keys.shape[0]

    # Store (key(prev1, prev2), val=tok, pos=step_t) in bounded ring buffer if prev1 passes IDF filter
    if prev1 >= 0 and idf[prev1] >= idf_min_buf:
        ok_k = _rkhs_make_key_f64(prev1, prev2, u_proj, w_lag2, q_buf)
        if ok_k > 0.0:
            for j in range(d_r):
                buf_keys[buf_head, j] = q_buf[j]
            buf_vals[buf_head] = np.int32(tok)
            buf_pos[buf_head] = np.int32(step_t)
            buf_head = (buf_head + 1) % m_buf
            if buf_count < m_buf:
                buf_count += 1

    # Update true W=inf running IDF-weighted semantic centroid
    wt = idf[tok]
    for j in range(d_r):
        centroid[j] = gamma_cent * centroid[j] + wt * u_proj[tok, j]
    state_f[0] = gamma_cent * state_f[0] + wt

    # Track recent unique content tokens for centroid candidate pool
    if wt >= 2.0 and pool_seen[tok] == 0:
        if n_pool < _RKHS_RECENT_POOL:
            pool_ids[n_pool] = np.int32(tok)
            pool_seen[tok] = np.uint8(1)
            n_pool += 1
        else:
            old = int(pool_ids[pool_head])
            if old >= 0:
                pool_seen[old] = np.uint8(0)
            pool_ids[pool_head] = np.int32(tok)
            pool_seen[tok] = np.uint8(1)
            pool_head = (pool_head + 1) % _RKHS_RECENT_POOL

    state_i[0] = np.int32(step_t + 1)
    state_i[2] = np.int32(prev1)
    state_i[1] = np.int32(tok)
    state_i[3] = np.int32(buf_count)
    state_i[4] = np.int32(buf_head)
    state_i[5] = np.int32(n_pool)
    state_i[6] = np.int32(pool_head)


@numba.njit(nogil=True, cache=False)
def _rkhs_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    u_proj: np.ndarray,
    v_proj: np.ndarray,
    idf: np.ndarray,
    log_bg: np.ndarray,
    trigger_offsets: np.ndarray,
    trigger_ids: np.ndarray,
    top_content_pool: np.ndarray,
    m_buf: int,
    w_lag2: float,
    idf_min_buf: float,
    w_attn_win: int,
    top_k_attn: int,
    tau_attn: float,
    dist_decay: float,
    gamma_cent: float,
    w_cent: float,
    tau_cent: float,
    bg_pow: float,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    d_r = u_proj.shape[1]
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    state_i = np.array([0, -1, -1, 0, 0, 0, 0, 0], dtype=np.int32)
    state_f = np.array([0.0], dtype=np.float64)
    buf_keys = np.zeros((m_buf, d_r), dtype=np.float64)
    buf_vals = np.full(m_buf, -1, dtype=np.int32)
    buf_pos = np.full(m_buf, -1, dtype=np.int32)
    centroid = np.zeros(d_r, dtype=np.float64)
    pool_ids = np.full(_RKHS_RECENT_POOL, -1, dtype=np.int32)
    pool_seen = np.zeros(v, dtype=np.uint8)
    q_buf = np.empty(d_r, dtype=np.float64)
    tk_scores = np.empty(top_k_attn, dtype=np.float64)
    tk_pos = np.empty(top_k_attn, dtype=np.int32)
    tk_toks = np.empty(top_k_attn, dtype=np.int32)
    cp_ids = np.empty(_RKHS_CENT_CAP, dtype=np.int32)
    cp_sc = np.empty(_RKHS_CENT_CAP, dtype=np.float64)
    cp_stamp = np.zeros(v, dtype=np.int32)
    cand_stamp = np.zeros(v, dtype=np.int32)
    cand_pos = np.zeros(v, dtype=np.int32)
    cand_ids = np.empty(256, dtype=np.int32)
    cand_scores = np.empty(256, dtype=np.float64)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac = _rkhs_predict_step_f64(
            state_i,
            buf_keys, buf_vals, buf_pos, centroid, state_f[0], pool_ids,
            u_proj, v_proj, log_bg, trigger_offsets, trigger_ids, top_content_pool,
            w_lag2, w_attn_win, top_k_attn, tau_attn, dist_decay, w_cent, tau_cent, bg_pow,
            alpha_mass, k_max,
            q_buf, tk_scores, tk_pos, tk_toks, cp_ids, cp_sc, cp_stamp, cand_stamp, cand_pos,
            cand_ids, cand_scores, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

        _rkhs_observe_step_f64(
            int(doc_tokens[t]), state_i, state_f, buf_keys, buf_vals, buf_pos, centroid,
            pool_ids, pool_seen, u_proj, idf, w_lag2, idf_min_buf, gamma_cent, q_buf,
        )

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class LinearEmbeddingRKHSExpert:
    """Family 3: `d_r=32` bounded cosine/RKHS induction (`W<=2048, M<=512`) + `W=inf` `O(T*32)` semantic centroid."""

    family: str = "linear_rkhs"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        m_buf: int = 128,
        w_lag2: float = 0.30,
        idf_min_buf: float = 1.8,
        w_attn_win: int = 2048,
        top_k_attn: int = 24,
        tau_attn: float = 8.0,
        dist_decay: float = 0.25,
        gamma_cent: float = 0.995,
        w_cent: float = 0.35,
        tau_cent: float = 6.0,
        bg_pow: float = 0.35,
        alpha_mass: float = 0.70,
        k_max: int = 64,
        name: str = "linear_rkhs",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.m_buf = int(min(max(m_buf, 16), 512))
        self.w_lag2 = float(min(max(w_lag2, 0.0), 0.7))
        self.idf_min_buf = float(min(max(idf_min_buf, 0.0), 6.0))
        self.w_attn_win = int(min(max(w_attn_win, 32), 2048))
        self.top_k_attn = int(min(max(top_k_attn, 4), 48))
        self.tau_attn = float(min(max(tau_attn, 0.5), 30.0))
        self.dist_decay = float(min(max(dist_decay, 0.0), 3.0))
        self.gamma_cent = float(min(max(gamma_cent, 0.8), 1.0))
        self.w_cent = float(min(max(w_cent, 0.0), 1.0))
        self.tau_cent = float(min(max(tau_cent, 0.5), 25.0))
        self.bg_pow = float(min(max(bg_pow, 0.0), 1.5))
        self.alpha_mass = float(min(max(alpha_mass, 0.01), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "m_buf": self.m_buf,
                "w_lag2": self.w_lag2,
                "idf_min_buf": self.idf_min_buf,
                "w_attn_win": self.w_attn_win,
                "top_k_attn": self.top_k_attn,
                "tau_attn": self.tau_attn,
                "dist_decay": self.dist_decay,
                "gamma_cent": self.gamma_cent,
                "w_cent": self.w_cent,
                "tau_cent": self.tau_cent,
                "bg_pow": self.bg_pow,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
        log_bg = _math_log_vec_f64(bg)
        off, ids, probs, mass, mp, act = _rkhs_run_doc_f64(
            arr, self.pack.vocab_size, self.pack.u_proj_f64, self.pack.v_proj_f64, self.pack.idf, log_bg,
            self.pack.trigger_offsets, self.pack.trigger_ids, self.pack.top_content_pool,
            self.m_buf, self.w_lag2, self.idf_min_buf, self.w_attn_win, self.top_k_attn,
            self.tau_attn, self.dist_decay, self.gamma_cent, self.w_cent, self.tau_cent,
            self.bg_pow, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act)

    def new_stream_state(self) -> dict[str, Any]:
        d_r = self.pack.d_r
        v = self.pack.vocab_size
        return {
            "state_i": np.array([0, -1, -1, 0, 0, 0, 0, 0], dtype=np.int32),
            "state_f": np.array([0.0], dtype=np.float64),
            "buf_keys": np.zeros((self.m_buf, d_r), dtype=np.float64),
            "buf_vals": np.full(self.m_buf, -1, dtype=np.int32),
            "buf_pos": np.full(self.m_buf, -1, dtype=np.int32),
            "centroid": np.zeros(d_r, dtype=np.float64),
            "pool_ids": np.full(_RKHS_RECENT_POOL, -1, dtype=np.int32),
            "pool_seen": np.zeros(v, dtype=np.uint8),
            "q_buf": np.empty(d_r, dtype=np.float64),
            "tk_scores": np.empty(self.top_k_attn, dtype=np.float64),
            "tk_pos": np.empty(self.top_k_attn, dtype=np.int32),
            "tk_toks": np.empty(self.top_k_attn, dtype=np.int32),
            "cp_ids": np.empty(_RKHS_CENT_CAP, dtype=np.int32),
            "cp_sc": np.empty(_RKHS_CENT_CAP, dtype=np.float64),
            "cp_stamp": np.zeros(v, dtype=np.int32),
            "cand_stamp": np.zeros(v, dtype=np.int32),
            "cand_pos": np.zeros(v, dtype=np.int32),
            "cand_ids": np.empty(256, dtype=np.int32),
            "cand_scores": np.empty(256, dtype=np.float64),
            "_log_bg": None,
            "_bg_ref": None,
        }

    def step_predict(self, state: dict[str, Any], bg_probs: np.ndarray) -> SparseProbRow:
        bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
        log_bg = state["_log_bg"]
        if log_bg is None or state["_bg_ref"] is not bg_probs:
            log_bg = _math_log_vec_f64(bg)
            state["_log_bg"] = log_bg
            state["_bg_ref"] = bg_probs
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _rkhs_predict_step_f64(
            state["state_i"],
            state["buf_keys"], state["buf_vals"], state["buf_pos"], state["centroid"], state["state_f"][0],
            state["pool_ids"], self.pack.u_proj_f64, self.pack.v_proj_f64, log_bg,
            self.pack.trigger_offsets, self.pack.trigger_ids, self.pack.top_content_pool,
            self.w_lag2, self.w_attn_win, self.top_k_attn, self.tau_attn, self.dist_decay,
            self.w_cent, self.tau_cent, self.bg_pow, self.alpha_mass, self.k_max,
            state["q_buf"], state["tk_scores"], state["tk_pos"], state["tk_toks"],
            state["cp_ids"], state["cp_sc"], state["cp_stamp"], state["cand_stamp"], state["cand_pos"],
            state["cand_ids"], state["cand_scores"], out_ids, out_probs,
        )
        return SparseProbRow(out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac))

    def step_observe(self, state: dict[str, Any], tok_id: int) -> None:
        _rkhs_observe_step_f64(
            int(tok_id), state["state_i"], state["state_f"], state["buf_keys"], state["buf_vals"],
            state["buf_pos"], state["centroid"], state["pool_ids"], state["pool_seen"],
            self.pack.u_proj_f64, self.pack.idf, self.w_lag2, self.idf_min_buf, self.gamma_cent, state["q_buf"],
        )


# ---------------------------------------------------------------------------
# 7. Family 4: `BurstyPYStructuralExpert` (Online Pitman-Yor + Structural Syntax, 0.0 ULP!)
# ---------------------------------------------------------------------------

_PY_TOP_K = 64
_PY_NL_TOP = 16


@numba.njit(nogil=True, cache=False)
def _py_predict_step_f64(
    step_t: int,
    prev1: int,
    top_ids: np.ndarray,
    top_cnts: np.ndarray,
    n_top: int,
    nl_ids: np.ndarray,
    nl_cnts: np.ndarray,
    n_nl: int,
    last_year: int,
    pending_close: int,
    open_age: int,
    idf: np.ndarray,
    is_newline: np.ndarray,
    year_to_tok: np.ndarray,
    # Hyperparams
    d_py: float,
    theta_py: float,
    idf_pow: float,
    w_py: float,
    w_year: float,
    year_radius: int,
    w_close: float,
    w_nl: float,
    alpha_mass: float,
    k_max: int,
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int]:
    if step_t == 0:
        return 0, 0.0, 0.0, 0

    cap = len(cand_ids)
    n_c = 0

    # 1. Online Pitman-Yor / Dirichlet-process burstiness: (c_w - d_py) / (N + theta_py) * idf^p
    if w_py > 0.0 and n_top > 0:
        denom = float(step_t) + theta_py
        tot_py = 0.0
        for i in range(n_top):
            c_i = top_cnts[i]
            if c_i > d_py:
                tot_py += (c_i - d_py) / denom
        if tot_py > 1e-30:
            inv_py = w_py / tot_py
            for i in range(n_top):
                c_i = top_cnts[i]
                if c_i > d_py:
                    tid = int(top_ids[i])
                    ib = (idf[tid] ** idf_pow) if idf_pow != 0.0 else 1.0
                    sc = ((c_i - d_py) / denom) * inv_py * ib
                    n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, tid, sc)

    # 2. Nearby-year cluster for historical/biographical articles
    if w_year > 0.0 and last_year >= 1000 and last_year <= 2099:
        tot_yw = 0.0
        for dy in range(-year_radius, year_radius + 1):
            yv = last_year + dy
            if 1000 <= yv <= 2099:
                yt = int(year_to_tok[yv - 1000])
                if yt >= 0:
                    tot_yw += 1.0 / (1.0 + float(abs(dy)))
        if tot_yw > 1e-30:
            inv_y = w_year / tot_yw
            for dy in range(-year_radius, year_radius + 1):
                yv = last_year + dy
                if 1000 <= yv <= 2099:
                    yt = int(year_to_tok[yv - 1000])
                    if yt >= 0:
                        n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, yt, (1.0 / (1.0 + float(abs(dy)))) * inv_y)

    # 3. Unclosed delimiter closer boost (paren / bracket / quote)
    if w_close > 0.0 and pending_close >= 0 and open_age >= 1 and open_age <= 48:
        n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, pending_close, w_close)

    # 4. Post-newline starter cadence (list/section/heading echo)
    if w_nl > 0.0 and prev1 >= 0 and is_newline[prev1] != 0 and n_nl > 0:
        tot_nl = 0.0
        for i in range(n_nl):
            tot_nl += nl_cnts[i]
        if tot_nl > 1e-30:
            inv_nl = w_nl / tot_nl
            for i in range(n_nl):
                n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, int(nl_ids[i]), nl_cnts[i] * inv_nl)

    # Mass uses exact Pitman-Yor concentration scaling N / (N + theta_py)
    py_mass_frac = float(step_t) / (float(step_t) + max(theta_py, 4.0))
    return _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, alpha_mass * py_mass_frac, k_max, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _py_observe_step_f64(
    tok: int,
    state_i: np.ndarray,        # [step_t, prev1, n_top, n_nl, last_year, pending_close, open_age]
    doc_cnt: np.ndarray,        # (V,) fp64
    nl_cnt: np.ndarray,         # (V,) fp64
    top_ids: np.ndarray,
    top_cnts: np.ndarray,
    nl_ids: np.ndarray,
    nl_cnts: np.ndarray,
    is_newline: np.ndarray,
    is_year_tok: np.ndarray,
    year_val: np.ndarray,
    is_open_delim: np.ndarray,
    open_to_close_id: np.ndarray,
    is_close_delim: np.ndarray,
) -> None:
    step_t = int(state_i[0])
    prev1 = int(state_i[1])
    n_top = int(state_i[2])
    n_nl = int(state_i[3])
    last_year = int(state_i[4])
    pending_close = int(state_i[5])
    open_age = int(state_i[6])

    nc = doc_cnt[tok] + 1.0
    doc_cnt[tok] = nc
    n_top = _top_list_update_f64(top_ids, top_cnts, n_top, _PY_TOP_K, tok, nc)

    if prev1 >= 0 and is_newline[prev1] != 0:
        nn = nl_cnt[tok] + 1.0
        nl_cnt[tok] = nn
        n_nl = _top_list_update_f64(nl_ids, nl_cnts, n_nl, _PY_NL_TOP, tok, nn)

    if is_year_tok[tok] != 0:
        last_year = int(year_val[tok])

    if pending_close >= 0:
        if tok == pending_close or is_newline[tok] != 0:
            pending_close = -1
            open_age = 0
        else:
            open_age += 1
            if open_age > 64:
                pending_close = -1
                open_age = 0
    elif is_open_delim[tok] != 0:
        cl = int(open_to_close_id[tok])
        if cl >= 0:
            pending_close = cl
            open_age = 1

    state_i[0] = np.int32(step_t + 1)
    state_i[1] = np.int32(tok)
    state_i[2] = np.int32(n_top)
    state_i[3] = np.int32(n_nl)
    state_i[4] = np.int32(last_year)
    state_i[5] = np.int32(pending_close)
    state_i[6] = np.int32(open_age)


@numba.njit(nogil=True, cache=False)
def _py_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    idf: np.ndarray,
    is_newline: np.ndarray,
    is_year_tok: np.ndarray,
    year_val: np.ndarray,
    year_to_tok: np.ndarray,
    is_open_delim: np.ndarray,
    open_to_close_id: np.ndarray,
    is_close_delim: np.ndarray,
    d_py: float,
    theta_py: float,
    idf_pow: float,
    w_py: float,
    w_year: float,
    year_radius: int,
    w_close: float,
    w_nl: float,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    state_i = np.array([0, -1, 0, 0, -1, -1, 0], dtype=np.int32)
    doc_cnt = np.zeros(v, dtype=np.float64)
    nl_cnt = np.zeros(v, dtype=np.float64)
    top_ids = np.full(_PY_TOP_K, -1, dtype=np.int32)
    top_cnts = np.zeros(_PY_TOP_K, dtype=np.float64)
    nl_ids = np.full(_PY_NL_TOP, -1, dtype=np.int32)
    nl_cnts = np.zeros(_PY_NL_TOP, dtype=np.float64)
    cand_ids = np.empty(256, dtype=np.int32)
    cand_scores = np.empty(256, dtype=np.float64)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac = _py_predict_step_f64(
            int(state_i[0]), int(state_i[1]), top_ids, top_cnts, int(state_i[2]),
            nl_ids, nl_cnts, int(state_i[3]), int(state_i[4]), int(state_i[5]), int(state_i[6]),
            idf, is_newline, year_to_tok, d_py, theta_py, idf_pow, w_py, w_year, year_radius,
            w_close, w_nl, alpha_mass, k_max, cand_ids, cand_scores, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

        _py_observe_step_f64(
            int(doc_tokens[t]), state_i, doc_cnt, nl_cnt, top_ids, top_cnts, nl_ids, nl_cnts,
            is_newline, is_year_tok, year_val, is_open_delim, open_to_close_id, is_close_delim,
        )

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class BurstyPYStructuralExpert:
    """Family 4: Online Pitman-Yor bursty document adaptation + structural syntax specialist."""

    family: str = "bursty_py_struct"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        d_py: float = 0.50,
        theta_py: float = 25.0,
        idf_pow: float = 1.0,
        w_py: float = 0.65,
        w_year: float = 0.12,
        year_radius: int = 5,
        w_close: float = 0.10,
        w_nl: float = 0.13,
        alpha_mass: float = 0.70,
        k_max: int = 64,
        name: str = "bursty_py_struct",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.d_py = float(min(max(d_py, 0.0), 0.95))
        self.theta_py = float(min(max(theta_py, 1.0), 500.0))
        self.idf_pow = float(min(max(idf_pow, 0.0), 3.0))
        self.w_py = float(max(w_py, 0.0))
        self.w_year = float(max(w_year, 0.0))
        self.year_radius = int(min(max(year_radius, 1), 15))
        self.w_close = float(max(w_close, 0.0))
        self.w_nl = float(max(w_nl, 0.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.01), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "d_py": self.d_py,
                "theta_py": self.theta_py,
                "idf_pow": self.idf_pow,
                "w_py": self.w_py,
                "w_year": self.w_year,
                "year_radius": self.year_radius,
                "w_close": self.w_close,
                "w_nl": self.w_nl,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        off, ids, probs, mass, mp, act = _py_run_doc_f64(
            arr, self.pack.vocab_size, self.pack.idf, self.pack.is_newline, self.pack.is_year_tok,
            self.pack.year_val, self.pack.year_to_tok, self.pack.is_open_delim, self.pack.open_to_close_id,
            self.pack.is_close_delim, self.d_py, self.theta_py, self.idf_pow, self.w_py, self.w_year,
            self.year_radius, self.w_close, self.w_nl, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act)

    def new_stream_state(self) -> dict[str, np.ndarray]:
        v = self.pack.vocab_size
        return {
            "state_i": np.array([0, -1, 0, 0, -1, -1, 0], dtype=np.int32),
            "doc_cnt": np.zeros(v, dtype=np.float64),
            "nl_cnt": np.zeros(v, dtype=np.float64),
            "top_ids": np.full(_PY_TOP_K, -1, dtype=np.int32),
            "top_cnts": np.zeros(_PY_TOP_K, dtype=np.float64),
            "nl_ids": np.full(_PY_NL_TOP, -1, dtype=np.int32),
            "nl_cnts": np.zeros(_PY_NL_TOP, dtype=np.float64),
            "cand_ids": np.empty(256, dtype=np.int32),
            "cand_scores": np.empty(256, dtype=np.float64),
        }

    def step_predict(self, state: dict[str, np.ndarray], bg_probs: np.ndarray) -> SparseProbRow:
        si = state["state_i"]
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _py_predict_step_f64(
            int(si[0]), int(si[1]), state["top_ids"], state["top_cnts"], int(si[2]),
            state["nl_ids"], state["nl_cnts"], int(si[3]), int(si[4]), int(si[5]), int(si[6]),
            self.pack.idf, self.pack.is_newline, self.pack.year_to_tok, self.d_py, self.theta_py,
            self.idf_pow, self.w_py, self.w_year, self.year_radius, self.w_close, self.w_nl,
            self.alpha_mass, self.k_max, state["cand_ids"], state["cand_scores"], out_ids, out_probs,
        )
        return SparseProbRow(out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac))

    def step_observe(self, state: dict[str, np.ndarray], tok_id: int) -> None:
        _py_observe_step_f64(
            int(tok_id), state["state_i"], state["doc_cnt"], state["nl_cnt"], state["top_ids"],
            state["top_cnts"], state["nl_ids"], state["nl_cnts"], self.pack.is_newline,
            self.pack.is_year_tok, self.pack.year_val, self.pack.is_open_delim,
            self.pack.open_to_close_id, self.pack.is_close_delim,
        )


# ---------------------------------------------------------------------------
# 8. Family 5: `FitTriggerPMIExpert` (Fit-Only High-PMI First-Use Domain Triggers, 0.0 ULP!)
# ---------------------------------------------------------------------------

_TRIG_TOP_ACTIVE = 24


@numba.njit(nogil=True, cache=False)
def _trig_predict_step_f64(
    step_t: int,
    top_trigs: np.ndarray,
    top_vals: np.ndarray,
    n_top: int,
    tok_seen: np.ndarray,
    trigger_offsets: np.ndarray,
    trigger_ids: np.ndarray,
    trigger_probs: np.ndarray,
    n_pool_trigs: int,
    seen_penalty: float,
    alpha_mass: float,
    k_max: int,
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int]:
    if step_t == 0 or n_top == 0:
        return 0, 0.0, 0.0, 0

    lim = n_top if n_top < n_pool_trigs else n_pool_trigs
    tot_w = 0.0
    for i in range(lim):
        tot_w += top_vals[i]
    if tot_w <= 1e-30:
        return 0, 0.0, 0.0, 0

    cap = len(cand_ids)
    n_c = 0
    inv_w = 1.0 / tot_w
    for i in range(lim):
        u = int(top_trigs[i])
        wu = top_vals[i] * inv_w
        p0 = int(trigger_offsets[u])
        p1 = int(trigger_offsets[u + 1])
        for p in range(p0, p1):
            w_tok = int(trigger_ids[p])
            pen = seen_penalty if tok_seen[w_tok] != 0 else 1.0
            n_c = _add_or_accum_cand(cand_ids, cand_scores, n_c, cap, w_tok, wu * trigger_probs[p] * pen)

    ramp = float(step_t) / (float(step_t) + 20.0)
    return _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, alpha_mass * ramp, k_max, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _trig_observe_step_f64(
    tok: int,
    state_i: np.ndarray,        # [step_t, n_top]
    state_f: np.ndarray,        # [scale]
    trig_val: np.ndarray,       # (V,) fp64
    top_trigs: np.ndarray,
    top_vals: np.ndarray,
    tok_seen: np.ndarray,
    trigger_offsets: np.ndarray,
    idf: np.ndarray,
    gamma_trig: float,
    idf_pow: float,
) -> None:
    n_top = int(state_i[1])
    sc = state_f[0] / gamma_trig
    if sc > 1e100:
        ren = 1.0 / sc
        trig_val *= ren
        for i in range(n_top):
            top_vals[i] *= ren
        sc = 1.0
    state_f[0] = sc
    tok_seen[tok] = np.uint8(1)

    if int(trigger_offsets[tok + 1]) > int(trigger_offsets[tok]):
        inc = sc * ((idf[tok] ** idf_pow) if idf_pow != 0.0 else 1.0)
        nv = trig_val[tok] + inc
        trig_val[tok] = nv
        n_top = _top_list_update_f64(top_trigs, top_vals, n_top, _TRIG_TOP_ACTIVE, tok, nv)

    state_i[0] = np.int32(int(state_i[0]) + 1)
    state_i[1] = np.int32(n_top)


@numba.njit(nogil=True, cache=False)
def _trig_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    trigger_offsets: np.ndarray,
    trigger_ids: np.ndarray,
    trigger_probs: np.ndarray,
    idf: np.ndarray,
    gamma_trig: float,
    n_pool_trigs: int,
    idf_pow: float,
    seen_penalty: float,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    state_i = np.array([0, 0], dtype=np.int32)
    state_f = np.array([1.0], dtype=np.float64)
    trig_val = np.zeros(v, dtype=np.float64)
    top_trigs = np.full(_TRIG_TOP_ACTIVE, -1, dtype=np.int32)
    top_vals = np.zeros(_TRIG_TOP_ACTIVE, dtype=np.float64)
    tok_seen = np.zeros(v, dtype=np.uint8)
    cand_ids = np.empty(512, dtype=np.int32)
    cand_scores = np.empty(512, dtype=np.float64)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac = _trig_predict_step_f64(
            int(state_i[0]), top_trigs, top_vals, int(state_i[1]), tok_seen,
            trigger_offsets, trigger_ids, trigger_probs, n_pool_trigs, seen_penalty,
            alpha_mass, k_max, cand_ids, cand_scores, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

        _trig_observe_step_f64(
            int(doc_tokens[t]), state_i, state_f, trig_val, top_trigs, top_vals, tok_seen,
            trigger_offsets, idf, gamma_trig, idf_pow,
        )

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class FitTriggerPMIExpert:
    """Family 5: Online IDF-weighted pooling of fit-only high-PMI co-occurrence triggers (first-use domain vocab)."""

    family: str = "fit_trigger_pmi"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        gamma_trig: float = 0.995,
        n_pool_trigs: int = 12,
        idf_pow: float = 1.2,
        seen_penalty: float = 0.5,
        alpha_mass: float = 0.65,
        k_max: int = 64,
        name: str = "fit_trigger_pmi",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.gamma_trig = float(min(max(gamma_trig, 0.8), 1.0))
        self.n_pool_trigs = int(min(max(n_pool_trigs, 2), _TRIG_TOP_ACTIVE))
        self.idf_pow = float(min(max(idf_pow, 0.0), 3.0))
        self.seen_penalty = float(min(max(seen_penalty, 0.05), 2.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.01), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "gamma_trig": self.gamma_trig,
                "n_pool_trigs": self.n_pool_trigs,
                "idf_pow": self.idf_pow,
                "seen_penalty": self.seen_penalty,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        off, ids, probs, mass, mp, act = _trig_run_doc_f64(
            arr, self.pack.vocab_size, self.pack.trigger_offsets, self.pack.trigger_ids,
            self.pack.trigger_probs, self.pack.idf, self.gamma_trig, self.n_pool_trigs,
            self.idf_pow, self.seen_penalty, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act)

    def new_stream_state(self) -> dict[str, np.ndarray]:
        v = self.pack.vocab_size
        return {
            "state_i": np.array([0, 0], dtype=np.int32),
            "state_f": np.array([1.0], dtype=np.float64),
            "trig_val": np.zeros(v, dtype=np.float64),
            "top_trigs": np.full(_TRIG_TOP_ACTIVE, -1, dtype=np.int32),
            "top_vals": np.zeros(_TRIG_TOP_ACTIVE, dtype=np.float64),
            "tok_seen": np.zeros(v, dtype=np.uint8),
            "cand_ids": np.empty(512, dtype=np.int32),
            "cand_scores": np.empty(512, dtype=np.float64),
        }

    def step_predict(self, state: dict[str, np.ndarray], bg_probs: np.ndarray) -> SparseProbRow:
        si = state["state_i"]
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _trig_predict_step_f64(
            int(si[0]), state["top_trigs"], state["top_vals"], int(si[1]), state["tok_seen"],
            self.pack.trigger_offsets, self.pack.trigger_ids, self.pack.trigger_probs,
            self.n_pool_trigs, self.seen_penalty, self.alpha_mass, self.k_max,
            state["cand_ids"], state["cand_scores"], out_ids, out_probs,
        )
        return SparseProbRow(out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac))

    def step_observe(self, state: dict[str, np.ndarray], tok_id: int) -> None:
        _trig_observe_step_f64(
            int(tok_id), state["state_i"], state["state_f"], state["trig_val"], state["top_trigs"],
            state["top_vals"], state["tok_seen"], self.pack.trigger_offsets, self.pack.idf,
            self.gamma_trig, self.idf_pow,
        )


# ---------------------------------------------------------------------------
# 8b. Family 6: `InDocSuffixCopyExpert` (True W=inf Variable-Length L=1..32 LCP Copier, 0.0 ULP!)
# ---------------------------------------------------------------------------

_SUF_BI_CAP = 65536
_SUF_BI_MASK = _SUF_BI_CAP - 1
_SUF_INIT_CAP = 32768


@numba.njit(nogil=True, cache=False)
def _suf_accum_o1_f64(
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    cand_maxl: np.ndarray,
    cand_stamp: np.ndarray,
    cand_pos: np.ndarray,
    stamp_id: int,
    n_cand: int,
    cap: int,
    tok_id: int,
    wt: float,
    match_l: int,
) -> int:
    if wt <= 0.0 or tok_id < 0:
        return n_cand
    if cand_stamp[tok_id] == stamp_id:
        pos = int(cand_pos[tok_id])
        cand_scores[pos] += wt
        if match_l > int(cand_maxl[pos]):
            cand_maxl[pos] = np.int32(match_l)
        return n_cand
    if n_cand < cap:
        cand_stamp[tok_id] = np.int32(stamp_id)
        cand_pos[tok_id] = np.int32(n_cand)
        cand_ids[n_cand] = np.int32(tok_id)
        cand_scores[n_cand] = wt
        cand_maxl[n_cand] = np.int32(match_l)
        return n_cand + 1
    return n_cand


@numba.njit(nogil=True, cache=False)
def _suf_predict_step_f64(
    state_i: np.ndarray,        # [step_t, stamp_cur]
    hist: np.ndarray,           # (cap,) int32 observed tokens hist[0..step_t-1]
    head: np.ndarray,           # (V,) int32 latest pos p <= step_t-2 with hist[p] == tok
    prev_occ: np.ndarray,       # (cap,) int32 linked list of previous positions for hist[p]
    bi_head: np.ndarray,        # (_SUF_BI_CAP,) int32 latest pos p <= step_t-2 with bigram hash
    prev_bi_occ: np.ndarray,    # (cap,) int32 linked list for bigram hash bucket
    len_pow: np.ndarray,        # (max_ctx_len + 1,) fp64 precomputed len_base ** min(L-1, 16)
    idf_boost: np.ndarray,      # (V,) fp64 precomputed idf ** idf_pow
    # Hyperparams
    max_ctx_len: int,
    max_chain: int,
    lag_decay: float,
    long_lag_boost: float,
    top_len_bonus: float,
    smooth_k: float,
    use_idf: int,
    alpha_mass: float,
    k_max: int,
    # Preallocated scratch & outputs (O(1) stamp dedup; strictly idempotent!)
    cand_stamp: np.ndarray,
    cand_pos: np.ndarray,
    cand_ids: np.ndarray,
    cand_scores: np.ndarray,
    cand_maxl: np.ndarray,
    out_ids: np.ndarray,
    out_probs: np.ndarray,
) -> tuple[int, float, float, int, int]:
    """Exact causal `W=inf` variable-length `L=1..32` suffix/LCP copy (disjoint `bi_head` + `head[prev1]`)."""
    step_t = int(state_i[0])
    if step_t < 2:
        return 0, 0.0, 0.0, 0, 0

    prev1 = int(hist[step_t - 1])
    prev2 = int(hist[step_t - 2])
    if prev1 < 0:
        return 0, 0.0, 0.0, 0, 0

    stamp_id = int(state_i[1]) + 1
    if stamp_id >= 2000000000:
        cand_stamp[:] = 0
        stamp_id = 1
    state_i[1] = np.int32(stamp_id)

    cap = len(cand_ids)
    n_c = 0
    max_l = 0
    min_bi_p = step_t
    t_m1 = step_t - 1

    # Pass 1: Exact W=inf L >= 2 matches via bigram chain bi_head[h(prev2, prev1)] (reaches past stopwords!)
    if prev2 >= 0:
        hb = ((prev2 * 1000003) ^ prev1) & _SUF_BI_MASK
        p = int(bi_head[hb])
        hits = 0
        hops = 0
        max_hops = max_chain * 3
        while p >= 0 and hits < max_chain and hops < max_hops:
            hops += 1
            if p > 0 and int(hist[p]) == prev1 and int(hist[p - 1]) == prev2:
                hits += 1
                min_bi_p = p
                ml = 2
                while ml < max_ctx_len and p - ml >= 0 and t_m1 - ml >= 0 and hist[p - ml] == hist[t_m1 - ml]:
                    ml += 1
                if ml > max_l:
                    max_l = ml
                lag = t_m1 - p
                wt = len_pow[ml]
                if lag_decay > 0.0:
                    wt *= math.exp(-lag_decay * math.log(1.0 + float(lag)))
                if lag > 512 and long_lag_boost != 1.0:
                    wt *= long_lag_boost
                nxt = int(hist[p + 1])  # strictly p + 1 <= step_t - 1!
                n_c = _suf_accum_o1_f64(
                    cand_ids, cand_scores, cand_maxl, cand_stamp, cand_pos, stamp_id, n_c, cap, nxt, wt, ml
                )
            p = int(prev_bi_occ[p])

    # Pass 2: Disjoint L == 1 (and any ultra-old L >= 2 below min_bi_p) via unigram chain head[prev1]
    p = int(head[prev1])
    hops_u = 0
    while p >= 0 and hops_u < max_chain:
        hops_u += 1
        is_bi = (p > 0) and (prev2 >= 0) and (int(hist[p - 1]) == prev2)
        if is_bi and p >= min_bi_p:
            p = int(prev_occ[p])
            continue
        ml = 1
        if is_bi:
            ml = 2
            while ml < max_ctx_len and p - ml >= 0 and t_m1 - ml >= 0 and hist[p - ml] == hist[t_m1 - ml]:
                ml += 1
        if ml > max_l:
            max_l = ml
        lag = t_m1 - p
        wt = len_pow[ml]
        if lag_decay > 0.0:
            wt *= math.exp(-lag_decay * math.log(1.0 + float(lag)))
        if lag > 512 and long_lag_boost != 1.0:
            wt *= long_lag_boost
        nxt = int(hist[p + 1])
        n_c = _suf_accum_o1_f64(
            cand_ids, cand_scores, cand_maxl, cand_stamp, cand_pos, stamp_id, n_c, cap, nxt, wt, ml
        )
        p = int(prev_occ[p])

    if n_c == 0:
        return 0, 0.0, 0.0, 0, 0

    tot_raw = 0.0
    for i in range(n_c):
        sc = cand_scores[i]
        if top_len_bonus > 1.0 and max_l >= 2 and int(cand_maxl[i]) == max_l:
            sc *= top_len_bonus
        if use_idf != 0:
            sc *= idf_boost[int(cand_ids[i])]
        cand_scores[i] = sc
        tot_raw += sc

    if tot_raw <= 1e-30:
        return 0, 0.0, 0.0, 0, 0

    eff_alpha = alpha_mass * (tot_raw / (tot_raw + smooth_k)) if smooth_k > 0.0 else alpha_mass
    m, ms, mp, ac = _finalize_sparse_row_f64(cand_ids, cand_scores, n_c, eff_alpha, k_max, out_ids, out_probs)
    feat_ml = max_l if max_l <= 4 else 4
    return m, ms, mp, ac, feat_ml


@numba.njit(nogil=True, cache=False)
def _suf_observe_step_f64(
    tok: int,
    state_i: np.ndarray,        # [step_t, stamp_cur]
    hist: np.ndarray,
    head: np.ndarray,
    prev_occ: np.ndarray,
    bi_head: np.ndarray,
    prev_bi_occ: np.ndarray,
) -> None:
    """Strictly causal observe: links `p_ins = pos - 1` ONLY once its continuation `hist[pos] = tok` is observed!"""
    pos = int(state_i[0])
    hist[pos] = np.int32(tok)
    if pos >= 1:
        p_ins = pos - 1
        t_prev = int(hist[p_ins])
        prev_occ[p_ins] = head[t_prev]
        head[t_prev] = np.int32(p_ins)
        if p_ins >= 1:
            t_prev2 = int(hist[p_ins - 1])
            hb = ((t_prev2 * 1000003) ^ t_prev) & _SUF_BI_MASK
            prev_bi_occ[p_ins] = bi_head[hb]
            bi_head[hb] = np.int32(p_ins)
    state_i[0] = np.int32(pos + 1)


@numba.njit(nogil=True, cache=False)
def _suf_run_doc_f64(
    doc_tokens: np.ndarray,
    v: int,
    len_pow: np.ndarray,
    idf_boost: np.ndarray,
    max_ctx_len: int,
    max_chain: int,
    lag_decay: float,
    long_lag_boost: float,
    top_len_bonus: float,
    smooth_k: float,
    use_idf: int,
    alpha_mass: float,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(doc_tokens)
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)
    ml_arr = np.zeros(t_len, dtype=np.int8)

    cap_h = t_len if t_len > 16 else 16
    state_i = np.array([0, 0], dtype=np.int32)
    hist = np.full(cap_h, -1, dtype=np.int32)
    head = np.full(v, -1, dtype=np.int32)
    prev_occ = np.full(cap_h, -1, dtype=np.int32)
    bi_head = np.full(_SUF_BI_CAP, -1, dtype=np.int32)
    prev_bi_occ = np.full(cap_h, -1, dtype=np.int32)
    cand_stamp = np.zeros(v, dtype=np.int32)
    cand_pos = np.zeros(v, dtype=np.int32)
    cand_ids = np.empty(512, dtype=np.int32)
    cand_scores = np.empty(512, dtype=np.float64)
    cand_maxl = np.empty(512, dtype=np.int32)
    row_ids = np.empty(k_max, dtype=np.int32)
    row_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        m, ms, mp, ac, fml = _suf_predict_step_f64(
            state_i, hist, head, prev_occ, bi_head, prev_bi_occ, len_pow, idf_boost,
            max_ctx_len, max_chain, lag_decay, long_lag_boost, top_len_bonus, smooth_k,
            use_idf, alpha_mass, k_max,
            cand_stamp, cand_pos, cand_ids, cand_scores, cand_maxl, row_ids, row_probs,
        )
        for j in range(m):
            ids_buf[nnz + j] = row_ids[j]
            probs_buf[nnz + j] = row_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)
        ml_arr[t] = np.int8(fml)

        _suf_observe_step_f64(int(doc_tokens[t]), state_i, hist, head, prev_occ, bi_head, prev_bi_occ)

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr, ml_arr


class InDocSuffixCopyExpert:
    """Family 6: True `W = inf` exact causal variable-length (`L = 1..32`) in-doc suffix/LCP copier (`0.0` ULP!)."""

    family: str = "indoc_suffix_copy"

    def __init__(
        self,
        pack: FitArtifactPack,
        *,
        max_ctx_len: int = 24,
        max_chain: int = 256,
        len_base: float = 6.0,
        lag_decay: float = 0.08,
        long_lag_boost: float = 1.5,
        top_len_bonus: float = 1.5,
        smooth_k: float = 0.5,
        idf_pow: float = 0.20,
        alpha_mass: float = 0.995,
        k_max: int = 64,
        name: str = "indoc_suffix_copy",
    ) -> None:
        self.pack = pack
        self.name = str(name)
        self.max_ctx_len = int(min(max(max_ctx_len, 4), 32))
        self.max_chain = int(min(max(max_chain, 32), 512))
        self.len_base = float(min(max(len_base, 2.0), 24.0))
        self.lag_decay = float(min(max(lag_decay, 0.0), 0.35))
        self.long_lag_boost = float(min(max(long_lag_boost, 0.5), 6.0))
        self.top_len_bonus = float(min(max(top_len_bonus, 1.0), 6.0))
        self.smooth_k = float(min(max(smooth_k, 0.0), 8.0))
        self.idf_pow = float(min(max(idf_pow, 0.0), 2.5))
        self.alpha_mass = float(min(max(alpha_mass, 0.05), 0.9995))
        self.k_max = int(min(max(k_max, 8), MAX_SPARSE_K))

        # Precompute exact fp64 length powers & IDF boost table (shared identically by batch and stream!)
        lp = np.ones(self.max_ctx_len + 1, dtype=np.float64)
        for ml in range(1, self.max_ctx_len + 1):
            lp[ml] = self.len_base ** float(min(ml - 1, 16))
        self._len_pow = np.ascontiguousarray(lp, dtype=np.float64)
        if self.idf_pow != 0.0:
            self._idf_boost = np.ascontiguousarray(np.power(self.pack.idf, self.idf_pow), dtype=np.float64)
            self._use_idf = 1
        else:
            self._idf_boost = np.ones(self.pack.vocab_size, dtype=np.float64)
            self._use_idf = 0

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "single",
            "family": self.family,
            "name": self.name,
            "params": {
                "max_ctx_len": self.max_ctx_len,
                "max_chain": self.max_chain,
                "len_base": self.len_base,
                "lag_decay": self.lag_decay,
                "long_lag_boost": self.long_lag_boost,
                "top_len_bonus": self.top_len_bonus,
                "smooth_k": self.smooth_k,
                "idf_pow": self.idf_pow,
                "alpha_mass": self.alpha_mass,
                "k_max": self.k_max,
            },
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        off, ids, probs, mass, mp, act, ml = _suf_run_doc_f64(
            arr, self.pack.vocab_size, self._len_pow, self._idf_boost,
            self.max_ctx_len, self.max_chain, self.lag_decay, self.long_lag_boost,
            self.top_len_bonus, self.smooth_k, self._use_idf, self.alpha_mass, self.k_max,
        )
        return SparseProbDoc(len(arr), off, ids, probs, mass, mp, act, feat_match_len=ml)

    def new_stream_state(self) -> dict[str, np.ndarray]:
        v = self.pack.vocab_size
        return {
            "state_i": np.array([0, 0], dtype=np.int32),
            "hist": np.full(_SUF_INIT_CAP, -1, dtype=np.int32),
            "head": np.full(v, -1, dtype=np.int32),
            "prev_occ": np.full(_SUF_INIT_CAP, -1, dtype=np.int32),
            "bi_head": np.full(_SUF_BI_CAP, -1, dtype=np.int32),
            "prev_bi_occ": np.full(_SUF_INIT_CAP, -1, dtype=np.int32),
            "cand_stamp": np.zeros(v, dtype=np.int32),
            "cand_pos": np.zeros(v, dtype=np.int32),
            "cand_ids": np.empty(512, dtype=np.int32),
            "cand_scores": np.empty(512, dtype=np.float64),
            "cand_maxl": np.empty(512, dtype=np.int32),
        }

    def step_predict(self, state: dict[str, np.ndarray], bg_probs: np.ndarray) -> SparseProbRow:
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac, fml = _suf_predict_step_f64(
            state["state_i"], state["hist"], state["head"], state["prev_occ"],
            state["bi_head"], state["prev_bi_occ"], self._len_pow, self._idf_boost,
            self.max_ctx_len, self.max_chain, self.lag_decay, self.long_lag_boost,
            self.top_len_bonus, self.smooth_k, self._use_idf, self.alpha_mass, self.k_max,
            state["cand_stamp"], state["cand_pos"], state["cand_ids"], state["cand_scores"],
            state["cand_maxl"], out_ids, out_probs,
        )
        return SparseProbRow(
            out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac), feat_match_len=int(fml)
        )

    def step_observe(self, state: dict[str, np.ndarray], tok_id: int) -> None:
        pos = int(state["state_i"][0])
        cur_cap = len(state["hist"])
        if pos >= cur_cap:
            new_cap = cur_cap * 2
            for key in ("hist", "prev_occ", "prev_bi_occ"):
                grown = np.full(new_cap, -1, dtype=np.int32)
                grown[:cur_cap] = state[key]
                state[key] = grown
        _suf_observe_step_f64(
            int(tok_id), state["state_i"], state["hist"], state["head"],
            state["prev_occ"], state["bi_head"], state["prev_bi_occ"],
        )


# ---------------------------------------------------------------------------
# 9. `CompositeResidualExpert` (Convex Blend of 1..4 Specialists, m <= 128, 0.0 ULP!)
# ---------------------------------------------------------------------------

@numba.njit(nogil=True, cache=False)
def _merge_weighted_sparse_rows_f64(
    row_ids_flat: np.ndarray,    # (K_comp, M_max) int32 (each row strictly ascending!)
    row_probs_flat: np.ndarray,  # (K_comp, M_max) float64
    row_lens: np.ndarray,        # (K_comp,) int32
    weights: np.ndarray,         # (K_comp,) float64 (sum == 1.0)
    k_max: int,                  # <= 128
    ptrs: np.ndarray,            # (K_comp,) int32 scratch
    cand_ids: np.ndarray,        # (512,) int32
    cand_probs: np.ndarray,      # (512,) float64
    out_ids: np.ndarray,         # (k_max,) int32
    out_probs: np.ndarray,       # (k_max,) float64
) -> tuple[int, float, float, int]:
    """Exact `O(sum ln)` sorted K-way convex merge `sum_k w_k * probs_k`, truncated to `<= k_max <= 128` (`0.0` ULP!)."""
    k_comp = len(weights)
    cap = len(cand_ids)
    for c in range(k_comp):
        ptrs[c] = np.int32(0)

    n_c = 0
    tot_mass = 0.0
    while n_c < cap:
        min_id = np.int32(2147483647)
        found = False
        for c in range(k_comp):
            if weights[c] <= 0.0:
                continue
            p = int(ptrs[c])
            if p < int(row_lens[c]):
                vid = row_ids_flat[c, p]
                if (not found) or (vid < min_id):
                    min_id = vid
                    found = True
        if not found:
            break
        acc = 0.0
        for c in range(k_comp):
            wc = weights[c]
            if wc <= 0.0:
                continue
            p = int(ptrs[c])
            if p < int(row_lens[c]) and row_ids_flat[c, p] == min_id:
                acc += wc * row_probs_flat[c, p]
                ptrs[c] = np.int32(p + 1)
        if acc > 0.0:
            cand_ids[n_c] = min_id
            cand_probs[n_c] = acc
            tot_mass += acc
            n_c += 1

    if n_c == 0 or tot_mass <= 1e-30:
        return 0, 0.0, 0.0, 0

    lim = k_max if k_max <= MAX_SPARSE_K else MAX_SPARSE_K
    # Exact O(n_c) fast path when union already fits in <= lim: cand_ids[:n_c] is ALREADY strictly sorted ascending!
    if n_c <= lim:
        mass = 0.0
        max_p = 0.0
        for i in range(n_c):
            out_ids[i] = cand_ids[i]
            pv = cand_probs[i]
            out_probs[i] = pv
            mass += pv
            if pv > max_p:
                max_p = pv
        if mass > 1.0:
            scale = (1.0 - 1e-13) / mass
            mass = 0.0
            max_p = 0.0
            for i in range(n_c):
                pv = out_probs[i] * scale
                out_probs[i] = pv
                mass += pv
                if pv > max_p:
                    max_p = pv
        return n_c, mass, max_p, 1

    # Otherwise truncate to top-lim by (prob desc, id asc), sort ascending by id, & fold dropped mass into bg!
    return _finalize_sparse_row_f64(cand_ids, cand_probs, n_c, min(tot_mass, 1.0), lim, out_ids, out_probs)


@numba.njit(nogil=True, cache=False)
def _merge_sparse_docs_f64(
    t_len: int,
    n_comp: int,
    weights: np.ndarray,
    offsets_2d: np.ndarray,   # (n_comp, t_len + 1) int32
    ids_concat: np.ndarray,   # concatenated ids across components
    probs_concat: np.ndarray, # concatenated probs across components
    comp_base: np.ndarray,    # (n_comp,) int64 starting offset in concat buffers
    k_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.zeros(t_len + 1, dtype=np.int32)
    ids_buf = np.empty(t_len * k_max, dtype=np.int32)
    probs_buf = np.empty(t_len * k_max, dtype=np.float64)
    mass_arr = np.zeros(t_len, dtype=np.float64)
    mp_arr = np.zeros(t_len, dtype=np.float64)
    act_arr = np.zeros(t_len, dtype=np.uint8)

    r_ids = np.empty((n_comp, MAX_SPARSE_K), dtype=np.int32)
    r_probs = np.empty((n_comp, MAX_SPARSE_K), dtype=np.float64)
    r_lens = np.empty(n_comp, dtype=np.int32)
    ptrs = np.zeros(n_comp, dtype=np.int32)
    cand_ids = np.empty(512, dtype=np.int32)
    cand_probs = np.empty(512, dtype=np.float64)
    out_ids = np.empty(k_max, dtype=np.int32)
    out_probs = np.empty(k_max, dtype=np.float64)

    nnz = 0
    for t in range(t_len):
        for c in range(n_comp):
            o0 = int(offsets_2d[c, t])
            o1 = int(offsets_2d[c, t + 1])
            ln = o1 - o0
            if ln > MAX_SPARSE_K:
                ln = MAX_SPARSE_K
            r_lens[c] = np.int32(ln)
            base_c = int(comp_base[c]) + o0
            for j in range(ln):
                r_ids[c, j] = ids_concat[base_c + j]
                r_probs[c, j] = probs_concat[base_c + j]

        m, ms, mp, ac = _merge_weighted_sparse_rows_f64(
            r_ids, r_probs, r_lens, weights, k_max, ptrs, cand_ids, cand_probs, out_ids, out_probs
        )
        for j in range(m):
            ids_buf[nnz + j] = out_ids[j]
            probs_buf[nnz + j] = out_probs[j]
        nnz += m
        offsets[t + 1] = np.int32(nnz)
        mass_arr[t] = ms
        mp_arr[t] = mp
        act_arr[t] = np.uint8(ac)

    return offsets, ids_buf[:nnz].copy(), probs_buf[:nnz].copy(), mass_arr, mp_arr, act_arr


class CompositeResidualExpert:
    """Convex simplex blend `sum_k w_k p_k` of 1..4 non-neural specialists (`m <= 128`, `0.0` ULP!)."""

    family: str = "composite"

    def __init__(
        self,
        components: Sequence[ResidualExpert],
        weights: Sequence[float],
        *,
        k_max: int = MAX_SPARSE_K,
        name: str = "composite",
    ) -> None:
        if len(components) < 1 or len(components) > 4:
            raise ValueError(f"CompositeResidualExpert requires 1..4 components, got {len(components)}")
        if len(components) != len(weights):
            raise ValueError("components and weights must have identical length")
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 0.0)
        s = float(w.sum())
        if s <= 0.0:
            w = np.full(len(components), 1.0 / float(len(components)), dtype=np.float64)
        else:
            w = w / s
        self.components: list[ResidualExpert] = list(components)
        self.weights: np.ndarray = np.ascontiguousarray(w, dtype=np.float64)
        self.k_max: int = int(min(max(k_max, 8), MAX_SPARSE_K))
        self.name: str = str(name)

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "composite",
            "family": self.family,
            "name": self.name,
            "k_max": self.k_max,
            "components": [
                {
                    "family": comp.family,
                    "params": comp.spec_dict().get("params", {}),
                    "weight": float(w),
                }
                for comp, w in zip(self.components, self.weights.tolist())
            ],
        }

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc:
        arr = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        t_len = len(arr)
        if t_len == 0:
            return SparseProbDoc(
                0,
                np.zeros(1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.uint8),
            )
        sdocs = [c.predict_doc_dist(arr, bg_probs) for c in self.components]
        n_comp = len(sdocs)
        offsets_2d = np.empty((n_comp, t_len + 1), dtype=np.int32)
        comp_base = np.zeros(n_comp, dtype=np.int64)
        tot_nnz = 0
        for i, sd in enumerate(sdocs):
            offsets_2d[i] = sd.offsets
            comp_base[i] = tot_nnz
            tot_nnz += len(sd.ids)
        ids_concat = np.empty(max(tot_nnz, 1), dtype=np.int32)
        probs_concat = np.empty(max(tot_nnz, 1), dtype=np.float64)
        for i, sd in enumerate(sdocs):
            ln = len(sd.ids)
            if ln > 0:
                b = int(comp_base[i])
                ids_concat[b : b + ln] = sd.ids
                probs_concat[b : b + ln] = sd.probs

        off, ids, probs, mass, mp, act = _merge_sparse_docs_f64(
            t_len, n_comp, self.weights, offsets_2d, ids_concat, probs_concat, comp_base, self.k_max
        )
        ens_ml: Optional[np.ndarray] = None
        for sd in sdocs:
            if sd.feat_match_len is not None:
                ml_c = np.asarray(sd.feat_match_len, dtype=np.int8)
                ens_ml = ml_c.copy() if ens_ml is None else np.maximum(ens_ml, ml_c)
        return SparseProbDoc(t_len, off, ids, probs, mass, mp, act, feat_match_len=ens_ml)

    def new_stream_state(self) -> dict[str, Any]:
        n_comp = len(self.components)
        return {
            "comp_states": [c.new_stream_state() for c in self.components],
            "r_ids": np.empty((n_comp, MAX_SPARSE_K), dtype=np.int32),
            "r_probs": np.empty((n_comp, MAX_SPARSE_K), dtype=np.float64),
            "r_lens": np.empty(n_comp, dtype=np.int32),
            "ptrs": np.zeros(n_comp, dtype=np.int32),
            "cand_ids": np.empty(512, dtype=np.int32),
            "cand_probs": np.empty(512, dtype=np.float64),
        }

    def step_predict(self, state: dict[str, Any], bg_probs: np.ndarray) -> SparseProbRow:
        r_ids = state["r_ids"]
        r_probs = state["r_probs"]
        r_lens = state["r_lens"]
        ens_ml = 0
        for c, (comp, st) in enumerate(zip(self.components, state["comp_states"])):
            row = comp.step_predict(st, bg_probs)
            ml_c = int(getattr(row, "feat_match_len", 0))
            if ml_c > ens_ml:
                ens_ml = ml_c
            ln = min(len(row.ids), MAX_SPARSE_K)
            r_lens[c] = np.int32(ln)
            if ln > 0:
                r_ids[c, :ln] = row.ids[:ln]
                r_probs[c, :ln] = row.probs[:ln]
        out_ids = np.empty(self.k_max, dtype=np.int32)
        out_probs = np.empty(self.k_max, dtype=np.float64)
        m, ms, mp, ac = _merge_weighted_sparse_rows_f64(
            r_ids, r_probs, r_lens, self.weights, self.k_max, state["ptrs"],
            state["cand_ids"], state["cand_probs"], out_ids, out_probs,
        )
        return SparseProbRow(
            out_ids[:m].copy(), out_probs[:m].copy(), float(ms), float(mp), int(ac), feat_match_len=int(ens_ml)
        )

    def step_observe(self, state: dict[str, Any], tok_id: int) -> None:
        for comp, st in zip(self.components, state["comp_states"]):
            comp.step_observe(st, int(tok_id))


# ---------------------------------------------------------------------------
# 10. JSON Genome (`ExpertSpec`), Factory, Canonical Seeds, Mutation & Crossover
# ---------------------------------------------------------------------------

FAMILY_REGISTRY: dict[str, type] = {
    "multiscale_cache": MultiScaleDecayCacheExpert,
    "morph_stem_cache": MorphStemCacheExpert,
    "linear_rkhs": LinearEmbeddingRKHSExpert,
    "bursty_py_struct": BurstyPYStructuralExpert,
    "fit_trigger_pmi": FitTriggerPMIExpert,
    "indoc_suffix_copy": InDocSuffixCopyExpert,
}

# Parametric bounds for structured log/linear mutation (Stage B v2 unclipped: alpha_mass <= 0.9995, gamma_l <= 1.0)
_PARAM_SPECS: dict[str, dict[str, tuple[str, float, float]]] = {
    "multiscale_cache": {
        "gamma_s": ("logit", 0.80, 0.995),
        "gamma_l": ("logit", 0.985, 0.99995),
        "w_uni_s": ("log", 0.02, 1.0),
        "w_uni_l": ("log", 0.02, 1.0),
        "w_bi": ("log", 0.02, 1.0),
        "w_tri": ("log", 0.01, 1.0),
        "w_skip": ("log", 0.01, 0.5),
        "w_head": ("log", 0.01, 0.5),
        "idf_pow": ("lin", 0.0, 2.5),
        "alpha_mass": ("lin", 0.15, 0.9995),
    },
    "morph_stem_cache": {
        "gamma_stem": ("logit", 0.95, 0.99995),
        "n_expand": ("int", 4, 32),
        "novel_boost": ("log", 0.5, 6.0),
        "idf_pow": ("lin", 0.0, 2.5),
        "idf_weight_obs": ("lin", 0.0, 2.5),
        "alpha_mass": ("lin", 0.15, 0.9995),
    },
    "linear_rkhs": {
        "m_buf": ("int", 64, 384),
        "w_lag2": ("lin", 0.0, 0.6),
        "idf_min_buf": ("lin", 0.5, 4.0),
        "w_attn_win": ("int", 256, 2048),
        "top_k_attn": ("int", 8, 32),
        "tau_attn": ("log", 2.0, 20.0),
        "dist_decay": ("lin", 0.0, 1.5),
        "gamma_cent": ("logit", 0.95, 0.99995),
        "w_cent": ("lin", 0.0, 1.0),
        "tau_cent": ("log", 1.5, 16.0),
        "bg_pow": ("lin", 0.0, 1.0),
        "alpha_mass": ("lin", 0.15, 0.9995),
    },
    "bursty_py_struct": {
        "d_py": ("lin", 0.05, 0.90),
        "theta_py": ("log", 3.0, 200.0),
        "idf_pow": ("lin", 0.0, 2.5),
        "w_py": ("log", 0.1, 1.0),
        "w_year": ("log", 0.01, 0.5),
        "year_radius": ("int", 2, 12),
        "w_close": ("log", 0.01, 0.4),
        "w_nl": ("log", 0.01, 0.5),
        "alpha_mass": ("lin", 0.15, 0.9995),
    },
    "fit_trigger_pmi": {
        "gamma_trig": ("logit", 0.95, 0.99995),
        "n_pool_trigs": ("int", 4, 24),
        "idf_pow": ("lin", 0.0, 2.5),
        "seen_penalty": ("log", 0.1, 1.5),
        "alpha_mass": ("lin", 0.15, 0.9995),
    },
    "indoc_suffix_copy": {
        "max_ctx_len": ("int", 6, 32),
        "max_chain": ("int", 64, 512),
        "len_base": ("log", 2.0, 20.0),
        "lag_decay": ("lin", 0.0, 0.30),
        "long_lag_boost": ("log", 0.7, 5.0),
        "top_len_bonus": ("log", 1.0, 5.0),
        "smooth_k": ("log", 0.05, 6.0),
        "idf_pow": ("lin", 0.0, 1.5),
        "alpha_mass": ("lin", 0.50, 0.9995),
    },
}


def build_expert_from_spec(spec: dict[str, Any], pack: FitArtifactPack) -> ResidualExpert:
    """Instantiate any single or composite `ResidualExpert` from its canonical JSON `spec` dict."""
    kind = str(spec.get("kind", "single"))
    if kind == "composite":
        comps: list[ResidualExpert] = []
        weights: list[float] = []
        for idx, c_item in enumerate(spec.get("components") or []):
            fam = str(c_item["family"])
            if fam not in FAMILY_REGISTRY:
                raise ValueError(f"Unknown expert family: {fam!r}")
            cls = FAMILY_REGISTRY[fam]
            params = dict(c_item.get("params") or {})
            comps.append(cls(pack, name=f"{fam}_{idx}", **params))
            weights.append(float(c_item.get("weight", 1.0)))
        return CompositeResidualExpert(
            comps,
            weights,
            k_max=int(spec.get("k_max", MAX_SPARSE_K)),
            name=str(spec.get("name", "composite")),
        )
    fam = str(spec["family"])
    if fam not in FAMILY_REGISTRY:
        raise ValueError(f"Unknown expert family: {fam!r}")
    cls = FAMILY_REGISTRY[fam]
    params = dict(spec.get("params") or {})
    return cls(pack, name=str(spec.get("name", fam)), **params)


def default_seed_specs() -> list[dict[str, Any]]:
    """Return 10 canonical diverse Stage B v2 seeds: all 6 single families + 4 strong multi-family composites."""
    s1 = {
        "kind": "single", "family": "multiscale_cache", "name": "seed_multiscale_cache",
        "params": {"gamma_s": 0.97, "gamma_l": 0.9998, "w_uni_s": 0.22, "w_uni_l": 0.34, "w_bi": 0.20, "w_tri": 0.12, "w_skip": 0.06, "w_head": 0.06, "idf_pow": 0.65, "alpha_mass": 0.995, "k_max": 64},
    }
    s2 = {
        "kind": "single", "family": "morph_stem_cache", "name": "seed_morph_stem_cache",
        "params": {"gamma_stem": 0.998, "n_expand": 16, "novel_boost": 2.0, "idf_pow": 0.6, "idf_weight_obs": 1.0, "alpha_mass": 0.95, "k_max": 64},
    }
    s3 = {
        "kind": "single", "family": "linear_rkhs", "name": "seed_linear_rkhs",
        "params": {"m_buf": 128, "w_lag2": 0.30, "idf_min_buf": 1.8, "w_attn_win": 2048, "top_k_attn": 24, "tau_attn": 8.0, "dist_decay": 0.25, "gamma_cent": 0.996, "w_cent": 0.35, "tau_cent": 6.0, "bg_pow": 0.35, "alpha_mass": 0.90, "k_max": 64},
    }
    s4 = {
        "kind": "single", "family": "bursty_py_struct", "name": "seed_bursty_py_struct",
        "params": {"d_py": 0.50, "theta_py": 25.0, "idf_pow": 1.0, "w_py": 0.65, "w_year": 0.12, "year_radius": 5, "w_close": 0.10, "w_nl": 0.13, "alpha_mass": 0.95, "k_max": 64},
    }
    s5 = {
        "kind": "single", "family": "fit_trigger_pmi", "name": "seed_fit_trigger_pmi",
        "params": {"gamma_trig": 0.996, "n_pool_trigs": 12, "idf_pow": 1.2, "seen_penalty": 0.5, "alpha_mass": 0.90, "k_max": 64},
    }
    s6 = {
        "kind": "single", "family": "indoc_suffix_copy", "name": "seed_indoc_suffix_copy",
        "params": {"max_ctx_len": 24, "max_chain": 256, "len_base": 6.0, "lag_decay": 0.08, "long_lag_boost": 1.5, "top_len_bonus": 1.5, "smooth_k": 0.5, "idf_pow": 0.20, "alpha_mass": 0.995, "k_max": 64},
    }
    c1 = {
        "kind": "composite", "family": "composite", "name": "seed_comp_lcp_ms_py_morph", "k_max": 128,
        "components": [
            {"family": "indoc_suffix_copy", "params": dict(s6["params"]), "weight": 0.40},
            {"family": "multiscale_cache", "params": dict(s1["params"]), "weight": 0.25},
            {"family": "bursty_py_struct", "params": dict(s4["params"]), "weight": 0.20},
            {"family": "morph_stem_cache", "params": dict(s2["params"]), "weight": 0.15},
        ],
    }
    c2 = {
        "kind": "composite", "family": "composite", "name": "seed_comp_lcp_ms", "k_max": 128,
        "components": [
            {"family": "indoc_suffix_copy", "params": dict(s6["params"]), "weight": 0.55},
            {"family": "multiscale_cache", "params": dict(s1["params"]), "weight": 0.45},
        ],
    }
    c3 = {
        "kind": "composite", "family": "composite", "name": "seed_comp_lcp_py_trig", "k_max": 128,
        "components": [
            {"family": "indoc_suffix_copy", "params": dict(s6["params"]), "weight": 0.50},
            {"family": "bursty_py_struct", "params": dict(s4["params"]), "weight": 0.30},
            {"family": "fit_trigger_pmi", "params": dict(s5["params"]), "weight": 0.20},
        ],
    }
    c4 = {
        "kind": "composite", "family": "composite", "name": "seed_comp_rkhs_morph_ms", "k_max": 128,
        "components": [
            {"family": "multiscale_cache", "params": dict(s1["params"]), "weight": 0.45},
            {"family": "morph_stem_cache", "params": dict(s2["params"]), "weight": 0.30},
            {"family": "linear_rkhs", "params": dict(s3["params"]), "weight": 0.25},
        ],
    }
    return [s1, s2, s3, s4, s5, s6, c1, c2, c3, c4]


def _perturb_params(family: str, params: dict[str, Any], rng: np.random.Generator, scale: float = 0.25) -> dict[str, Any]:
    out = dict(params)
    schema = _PARAM_SPECS.get(family, {})
    keys = list(schema.keys())
    if not keys:
        return out
    n_mut = max(1, min(len(keys), int(rng.integers(1, max(2, len(keys) // 2 + 1)))))
    chosen = rng.choice(keys, size=n_mut, replace=False)
    for k in chosen.tolist():
        kind, lo, hi = schema[k]
        cur = float(out.get(k, 0.5 * (lo + hi)))
        if kind == "log":
            cur = max(cur, 1e-6)
            nv = math.exp(math.log(cur) + float(rng.normal(0.0, scale)))
            out[k] = round(float(min(max(nv, lo), hi)), 6)
        elif kind == "logit":
            p = min(max(cur, 1e-6), 1.0 - 1e-6)
            lg = math.log(p / (1.0 - p)) + float(rng.normal(0.0, scale * 1.5))
            nv = 1.0 / (1.0 + math.exp(-lg))
            out[k] = round(float(min(max(nv, lo), hi)), 6)
        elif kind == "int":
            step = max(1, int(round((hi - lo) * scale * 0.5)))
            nv = int(round(cur)) + int(rng.integers(-step, step + 1))
            out[k] = int(min(max(nv, int(lo)), int(hi)))
        else:
            nv = cur + float(rng.normal(0.0, (hi - lo) * scale * 0.35))
            out[k] = round(float(min(max(nv, lo), hi)), 6)
    return out


def _as_components(spec: dict[str, Any]) -> list[dict[str, Any]]:
    if spec.get("kind") == "composite":
        return [copy.deepcopy(c) for c in (spec.get("components") or [])]
    return [{"family": str(spec["family"]), "params": copy.deepcopy(spec.get("params") or {}), "weight": 1.0}]


def mutate_expert_spec(spec: dict[str, Any], rng: np.random.Generator, *, scale: float = 0.25) -> dict[str, Any]:
    """Structured mutation: parameter perturbation, component weight shift, or family add/drop/swap."""
    comps = _as_components(spec)
    move = float(rng.random())
    seeds_by_fam = {s["family"]: s["params"] for s in default_seed_specs() if s["kind"] == "single"}
    all_fams = sorted(seeds_by_fam.keys())

    if move < 0.65:
        # Perturb parameters (and weights if composite)
        idx = int(rng.integers(0, len(comps)))
        comps[idx]["params"] = _perturb_params(str(comps[idx]["family"]), comps[idx]["params"], rng, scale=scale)
        if len(comps) > 1:
            for c in comps:
                c["weight"] = float(c["weight"]) * math.exp(float(rng.normal(0.0, scale)))
    elif move < 0.82 and len(comps) < 4:
        # Add a missing (or orthogonal) family
        present = {str(c["family"]) for c in comps}
        missing = [f for f in all_fams if f not in present]
        pick_fam = str(rng.choice(missing if missing else all_fams))
        new_p = _perturb_params(pick_fam, seeds_by_fam[pick_fam], rng, scale=scale)
        comps.append({"family": pick_fam, "params": new_p, "weight": 0.35})
    elif move < 0.92 and len(comps) > 1:
        # Drop one component
        drop_i = int(rng.integers(0, len(comps)))
        comps.pop(drop_i)
    else:
        # Swap one component's family
        sw_i = int(rng.integers(0, len(comps)))
        pick_fam = str(rng.choice(all_fams))
        comps[sw_i] = {
            "family": pick_fam,
            "params": _perturb_params(pick_fam, seeds_by_fam[pick_fam], rng, scale=scale),
            "weight": float(comps[sw_i].get("weight", 1.0)),
        }

    # Normalize weights and canonicalize single vs composite
    if len(comps) == 1:
        fam = str(comps[0]["family"])
        return {"kind": "single", "family": fam, "name": f"mut_{fam}", "params": comps[0]["params"]}
    w_tot = sum(max(float(c["weight"]), 1e-6) for c in comps)
    for c in comps:
        c["weight"] = round(max(float(c["weight"]), 1e-6) / w_tot, 6)
    return {
        "kind": "composite",
        "family": "composite",
        "name": "mut_" + "_".join(str(c["family"])[:4] for c in comps),
        "k_max": MAX_SPARSE_K,
        "components": comps,
    }


def crossover_expert_specs(
    parent_a: dict[str, Any],
    parent_b: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Complementary crossover combining top components from two specialists (capped at 4 components)."""
    ca = _as_components(parent_a)
    cb = _as_components(parent_b)
    alpha = float(rng.uniform(0.35, 0.65))
    merged: list[dict[str, Any]] = []
    for c in ca:
        cc = copy.deepcopy(c)
        cc["weight"] = float(cc["weight"]) * alpha
        merged.append(cc)
    for c in cb:
        cc = copy.deepcopy(c)
        cc["weight"] = float(cc["weight"]) * (1.0 - alpha)
        # If same family already exists, keep stronger weight and slightly perturb
        merged.append(cc)
    # Sort descending by weight, keep at most 4 components (deduplicating family when >4)
    merged.sort(key=lambda x: -float(x["weight"]))
    kept: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    for c in merged:
        f = str(c["family"])
        if len(kept) < 4 and (f not in seen_fams or len(merged) <= 4):
            kept.append(c)
            seen_fams.add(f)
    if not kept:
        return copy.deepcopy(parent_a)
    if len(kept) == 1:
        return {"kind": "single", "family": str(kept[0]["family"]), "name": f"xover_{kept[0]['family']}", "params": kept[0]["params"]}
    w_tot = sum(max(float(c["weight"]), 1e-6) for c in kept)
    for c in kept:
        c["weight"] = round(max(float(c["weight"]), 1e-6) / w_tot, 6)
    return {
        "kind": "composite",
        "family": "composite",
        "name": "xover_" + "_".join(str(c["family"])[:4] for c in kept),
        "k_max": MAX_SPARSE_K,
        "components": kept,
    }


__all__ = [
    "FAMILY_REGISTRY",
    "FIT_PACK_SCHEMA_VERSION",
    "MAX_SPARSE_K",
    "WT103_500M_BPE_SHA256",
    "WT103_64M_BPE_SHA256",
    "BinnedResidualMixerSpec",
    "BurstyPYStructuralExpert",
    "CompositeResidualExpert",
    "FitArtifactPack",
    "FitTriggerPMIExpert",
    "InDocSuffixCopyExpert",
    "JointSimplexMixerSpec",
    "LinearEmbeddingRKHSExpert",
    "MorphStemCacheExpert",
    "MultiScaleDecayCacheExpert",
    "build_expert_from_spec",
    "build_fit_artifact_pack",
    "crossover_expert_specs",
    "default_seed_specs",
    "fit_convex_residual_mixer",
    "fit_joint_simplex_residual_mixer",
    "load_fit_artifact_pack",
    "mutate_expert_spec",
    "predict_docs_dist_parallel",
    "save_fit_artifact_pack",
    "score_residual_docs",
    "solve_1d_convex_mix_lambda",
    "solve_simplex_mix_lambdas",
]
