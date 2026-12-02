"""Stage-0 fail-closed compliance & certification gate for Epistemic-Abacus (`epistemic_guard.py`).

Implements §3 of `epistemic_abacus_contract.md` (v2 LOCKED, –):
- Sparse-only search probability contract (`SparseProbRow`, `SparseProbDoc`, `K_max <= 128`,
  `ResidualExpert` protocol) eliminating dense `(T, V)` OOM on `22K`-tok WikiText-103 gate docs.
- Exact CPU `fp64` `0.0` ULP `Predictor` wrappers:
  * `ResidualExpertPredictor`: wraps any `ResidualExpert` + `bg_probs` into `eval_harness.Predictor`.
  * `LinearResidualMixturePredictor`: wraps `(base_predictor, expert, bg_probs, mixer)` with
    exact `fp32 -> fp64` `prev_base_nll = -log(max(p_base[prev_tok], 1e-30))` (`0.0` at `t=0`)
    and streaming idempotency (caches last `step_predict_batch` row per slot and fetches missing
    base rows before advancing base state if `step_observe_batch` runs without prior predict).
- Hardened static AST & sandbox firewall (`audit_source_ast`) rejecting neural/autograd/scatter/
  topk ops, forbidden split strings (`eval-split isolation` + `strict_confirm`), I/O & system modules, and
  reflection/dunder escapes.
- `build_stage0_validation_probe(...) -> Probe(name="stage0_guard", is_validation=True)` returning
  `ProbeOutput(values={"stage0_guard": 1.0})` on PASS and `0.0` + `failed=True, invalid=True` on
  ANY AST, sparse-norm, causality (`0.0`), stream-parity (`0.0` ULP + uneven `B=2` + idempotency),
  or standalone `RT=PASS` violation on 2 `<= 512`-tok `strict_cal` slices.
- `verify_combined_promotion_cert(...)`: fail-closed `bpe_sha256` verification (`eeb513e7...` on
  `500m`, explicit refusal of `s6b_a_weights.npz` on `64m`), live `ACBLv2ScalePredictor` combined
  `evaluate_predictor` (`RT=PASS`, `causality=PASS`, `stream_equiv=PASS`, `probe_max_abs_diff==0.0`),
  and exact `|analytical_nll_mix_from_s6b_a_f32 - full_V_cdf_nats_per_byte| < 2e-4` nats/B proof.
- `run_llm_expert_sandbox(...)`: isolated subprocess worker with AST pre-gate, `strict_confirm`
  key firewall, stripped environment, read-only NumPy arrays, restricted builtins/allowlisted
  imports, and hard wall timeout (`15s` diag / `30s` eval; zero `os.kill(pid, 0)`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numba
import numpy as np

from .acbl_v2_features import build_vocab_syntax_tables_v2
from .acbl_v2_scale import ACBLv2ScaleConfig, ACBLv2ScalePredictor
from .bpe import ByteBPE
from .coder import CertResult, CertificationError, certify_round_trip, probs_to_cdf
from .data_prep import assert_training_path_only
from .eval_harness import (
    CausalityError,
    EvalResult,
    Predictor,
    evaluate_predictor,
    tokens_to_per_byte_losses,
    verify_batch_stream_equiv,
    verify_causality,
)

try:
    from epistemicevolution.types import Probe, ProbeOutput, ProbeState
except ImportError:  # pragma: no cover - optional [epistemic] extra
    Probe = None  # type: ignore[assignment,misc]
    ProbeOutput = None  # type: ignore[assignment,misc]
    ProbeState = Any  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Pinned Constants & Certification Labels
# ---------------------------------------------------------------------------

MAX_SPARSE_ROW_NNZ: int = 128
NORM_TOL: float = 1e-12
F32_VS_CDF_MAX_DIFF: float = 2e-4
PREV_BASE_NLL_FLOOR: float = 1e-30

BPE_500M_SHA256: str = "eeb513e7a46cf11898d099fab5d6c78421fde78d7099161b19001006d0315eab"
S6B_A_WEIGHTS_SHA256: str = "5a299dc2013425d4ae5abae9b5c339d98f908dc3a88673d906a23171704505de"

DEFAULT_RUN13B_RESULTS_DIR: Path = Path(
    "data/v2-runs/20261127-step6b-acblv2-wt103-500m-r2/results"
)
DEFAULT_S6B_A_WEIGHTS_PATH: Path = (
    DEFAULT_RUN13B_RESULTS_DIR / "checkpoints/wt103_v2_500m/s6b_a_weights.npz"
)
DEFAULT_S6B_A_F32_PATH: Path = (
    DEFAULT_RUN13B_RESULTS_DIR / "dumps/wt103_v2_500m__s6b_a_acbl_v2_stand.f32"
)
DEFAULT_500M_BPE_PATH: Path = (
    DEFAULT_RUN13B_RESULTS_DIR / "artifacts/wt103_v2_500m/bpe_v16384.json"
)

CERT_LEVEL_LOCAL_COMBINED: str = "standalone_rt_plus_s6ba_combined_rt_and_exact_s6bc_f32_mixture"
CERT_LEVEL_LOCAL_64M: str = "standalone_rt_plus_64m_combined_rt_and_exact_64m_f32_mixture"
CERT_LEVEL_GPU_LIVE: str = "full_s6bc_live_rt"

_INF = math.inf


class ComplianceViolationError(ValueError):
    """Raised on any Stage-0 AST, firewall, BPE pin, or probability-contract violation."""


# ---------------------------------------------------------------------------
# §3.1 Sparse Probability Contract, ResidualExpert Protocol & Mixer Spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseProbRow:
    """Single causal step sparse probability row over V.

    Exact dense distribution:
        p_expert[v] = (1.0 - mass) * bg_probs[v] + probs_at(v)
    where `ids` are strictly ascending in `[0, V)`, `len(ids) <= 128`,
    `probs >= 0` finite, `mass == float(probs.sum()) in [0.0, 1.0]`.
    """

    ids: np.ndarray       # (m,) int32, strictly ascending in [0, V), m <= 128
    probs: np.ndarray     # (m,) float64, >= 0, finite, sum <= 1.0
    mass: float           # exact float(probs.sum) in [0.0, 1.0]
    feat_max_p: float     # causal max sparse prob (0.0 if m == 0)
    feat_active: int      # 1 if m > 0 else 0
    feat_match_len: int = 0  # causal min(L_ctx, 4) in 0..4 (default 0)


@dataclass(frozen=True)
class SparseProbDoc:
    """Exact normalized causal distribution over V for one doc of T tokens:
       p_expert[t, v] = (1.0 - mass[t]) * bg_probs[v] + probs_at(t, v)
       where CSR offsets[t]:offsets[t+1] hold unique sorted ids in [0, V),
       m <= 128, probs >= 0, mass[t] <= 1.0.
    """

    n_tokens: int
    offsets: np.ndarray      # (T + 1,) int32
    ids: np.ndarray          # (nnz,) int32, strictly ascending within each row
    probs: np.ndarray        # (nnz,) float64, >= 0, row sum <= 1.0
    mass: np.ndarray         # (T,) float64, exact row sum in [0.0, 1.0]
    feat_max_p: np.ndarray   # (T,) float64, causal max sparse prob
    feat_active: np.ndarray  # (T,) uint8, 1 iff nnz_row > 0
    feat_match_len: np.ndarray | None = None  # optional (T,) int8 in 0..4 (treated as zeros when None)


@runtime_checkable
class ResidualExpert(Protocol):
    name: str
    family: str

    def spec_dict(self) -> dict[str, Any]: ...

    def predict_doc_dist(self, doc_tokens: np.ndarray, bg_probs: np.ndarray) -> SparseProbDoc: ...

    def new_stream_state(self) -> Any: ...

    def step_predict(self, state: Any, bg_probs: np.ndarray) -> SparseProbRow: ...

    def step_observe(self, state: Any, tok_id: int) -> None: ...


def _validate_bin_mode_and_edges(
    n_bins: int, bin_mode: str, conf_edges: Sequence[float]
) -> tuple[str, tuple[float, ...]]:
    b = int(n_bins)
    mode = str(bin_mode).strip().lower()
    if mode == "conf":
        if b not in (1, 4, 8, 12):
            raise ValueError(f"bin_mode='conf' requires n_bins in {{1, 4, 8, 12}}, got {b}")
    elif mode == "match_len":
        if b not in (10, 16):
            raise ValueError(f"bin_mode='match_len' requires n_bins in {{10, 16}}, got {b}")
    elif mode == "match_len_conf":
        if b != 16:
            raise ValueError(f"bin_mode='match_len_conf' requires n_bins == 16, got {b}")
    else:
        raise ValueError(
            f"Unsupported bin_mode={bin_mode!r}; expected 'conf', 'match_len', or 'match_len_conf'"
        )
    edges = tuple(float(x) for x in conf_edges)
    for i, e in enumerate(edges):
        if not math.isfinite(e):
            raise ValueError(f"conf_edges[{i}]={e!r} must be finite")
        if i > 0 and e < edges[i - 1]:
            raise ValueError(f"conf_edges must be non-decreasing, got {edges!r}")
    if mode == "conf" and b == 12 and len(edges) != 4:
        raise ValueError(
            f"n_bins=12 (bin_mode='conf') requires exactly 4 sorted conf_edges [q50, q80, q92, q97], got len={len(edges)}"
        )
    return mode, edges


@dataclass(frozen=True)
class BinnedResidualMixerSpec:
    """Strictly convex causal binned linear residual mixture specification (`B in {1, 4, 8, 10, 12, 16}`).

    Bin modes:
    - `bin_mode="conf"` (`B in {1, 4, 8, 12}`): active/confidence/surprise bins (`B=12` uses 4 `conf_edges`).
    - `bin_mode="match_len"` (`B in {10, 16}`): causal `feat_match_len` × surprise (`B=10`) or
      `min(feat_match_len, 3)` × `conf_hi` × `surp_hi` (`B=16`, also accepted as `"match_len_conf"`).
    """

    n_bins: int
    lambdas: tuple[float, ...]
    conf_median: float = 0.0
    surprise_median: float = 0.0
    reg: float = 0.0
    conf_edges: tuple[float, ...] = ()
    bin_mode: str = "conf"

    def __post_init__(self) -> None:
        _validate_bin_mode_and_edges(int(self.n_bins), self.bin_mode, self.conf_edges)
        if len(self.lambdas) != int(self.n_bins):
            raise ValueError(
                f"BinnedResidualMixerSpec.lambdas len {len(self.lambdas)} != n_bins {self.n_bins}"
            )
        for i, lam in enumerate(self.lambdas):
            lf = float(lam)
            if not math.isfinite(lf) or lf < 0.0 or lf > 1.0:
                raise ValueError(f"lambdas[{i}]={lam!r} out of valid range [0.0, 1.0]")
        if not math.isfinite(float(self.conf_median)):
            raise ValueError(f"conf_median must be finite, got {self.conf_median!r}")
        if not math.isfinite(float(self.surprise_median)):
            raise ValueError(f"surprise_median must be finite, got {self.surprise_median!r}")

    def bin_id(
        self,
        feat_active: int,
        feat_max_p: float,
        prev_base_nll: float,
        feat_match_len: int = 0,
    ) -> int:
        return compute_causal_bin_id(
            self.n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            self.conf_median,
            self.surprise_median,
            conf_edges=self.conf_edges,
            bin_mode=self.bin_mode,
            feat_match_len=feat_match_len,
        )

    def lambda_for(
        self,
        feat_active: int,
        feat_max_p: float,
        prev_base_nll: float,
        feat_match_len: int = 0,
    ) -> float:
        b = self.bin_id(feat_active, feat_max_p, prev_base_nll, feat_match_len=feat_match_len)
        return float(self.lambdas[b])

    def to_dict(self) -> dict[str, Any]:
        return {
            "mixer_type": "binned_scalar",
            "n_bins": int(self.n_bins),
            "lambdas": [float(x) for x in self.lambdas],
            "conf_median": float(self.conf_median),
            "surprise_median": float(self.surprise_median),
            "reg": float(self.reg),
            "conf_edges": [float(x) for x in self.conf_edges],
            "bin_mode": str(self.bin_mode),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BinnedResidualMixerSpec":
        raw_edges = d.get("conf_edges") or ()
        nb = int(d["n_bins"])
        default_mode = "match_len" if nb in (10, 16) else "conf"
        return cls(
            n_bins=nb,
            lambdas=tuple(float(x) for x in d["lambdas"]),
            conf_median=float(d.get("conf_median", 0.0)),
            surprise_median=float(d.get("surprise_median", 0.0)),
            reg=float(d.get("reg", 0.0)),
            conf_edges=tuple(float(x) for x in raw_edges),
            bin_mode=str(d.get("bin_mode", default_mode)),
        )


@dataclass(frozen=True)
class JointSimplexMixerSpec:
    """Strictly convex causal multi-specialist simplex mixer (`B in {1, 4, 8, 10, 12, 16}`, `K in {1..4}`).

    Exact mixture at causal step `t`:
        p_mix[t] = (1.0 - sum_k lam[b(t), k]) * p_base[t] + sum_k lam[b(t), k] * p_k[t]
    with `lam[b, k] >= 0.0` and `sum_k lam[b, k] <= 1.0` in every bin `b`.
    """

    n_bins: int
    n_experts: int
    lambdas: tuple[tuple[float, ...], ...]
    conf_median: float = 0.0
    surprise_median: float = 0.0
    conf_edges: tuple[float, ...] = ()
    reg: float = 0.0
    bin_mode: str = "conf"

    def __post_init__(self) -> None:
        b = int(self.n_bins)
        k = int(self.n_experts)
        _validate_bin_mode_and_edges(b, self.bin_mode, self.conf_edges)
        if k < 1 or k > 4:
            raise ValueError(f"JointSimplexMixerSpec.n_experts must be in 1..4, got {k}")
        if len(self.lambdas) != b:
            raise ValueError(f"JointSimplexMixerSpec.lambdas rows {len(self.lambdas)} != n_bins {b}")
        for bi, row in enumerate(self.lambdas):
            if len(row) != k:
                raise ValueError(f"JointSimplexMixerSpec.lambdas[{bi}] len {len(row)} != n_experts {k}")
            s = 0.0
            for ki, val in enumerate(row):
                vf = float(val)
                if not math.isfinite(vf) or vf < 0.0 or vf > 1.0:
                    raise ValueError(f"lambdas[{bi}][{ki}]={val!r} out of valid range [0.0, 1.0]")
                s += vf
            if s > 1.0 + NORM_TOL:
                raise ValueError(f"JointSimplexMixerSpec row {bi} sum={s:.15f} exceeds simplex cap 1.0")
        if not math.isfinite(float(self.conf_median)):
            raise ValueError(f"conf_median must be finite, got {self.conf_median!r}")
        if not math.isfinite(float(self.surprise_median)):
            raise ValueError(f"surprise_median must be finite, got {self.surprise_median!r}")

    def bin_id(
        self,
        feat_active: int,
        feat_max_p: float,
        prev_base_nll: float,
        feat_match_len: int = 0,
    ) -> int:
        return compute_causal_bin_id(
            self.n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            self.conf_median,
            self.surprise_median,
            conf_edges=self.conf_edges,
            bin_mode=self.bin_mode,
            feat_match_len=feat_match_len,
        )

    def lambdas_for(
        self,
        feat_active: int,
        feat_max_p: float,
        prev_base_nll: float,
        feat_match_len: int = 0,
    ) -> tuple[float, ...]:
        b = self.bin_id(feat_active, feat_max_p, prev_base_nll, feat_match_len=feat_match_len)
        return tuple(float(x) for x in self.lambdas[b])

    def to_dict(self) -> dict[str, Any]:
        return {
            "mixer_type": "joint_simplex",
            "n_bins": int(self.n_bins),
            "n_experts": int(self.n_experts),
            "lambdas": [[float(x) for x in row] for row in self.lambdas],
            "conf_median": float(self.conf_median),
            "surprise_median": float(self.surprise_median),
            "conf_edges": [float(x) for x in self.conf_edges],
            "reg": float(self.reg),
            "bin_mode": str(self.bin_mode),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JointSimplexMixerSpec":
        raw_edges = d.get("conf_edges") or ()
        rows = tuple(tuple(float(x) for x in row) for row in d["lambdas"])
        nb = int(d["n_bins"])
        default_mode = "match_len" if nb in (10, 16) else "conf"
        return cls(
            n_bins=nb,
            n_experts=int(d["n_experts"]),
            lambdas=rows,
            conf_median=float(d.get("conf_median", 0.0)),
            surprise_median=float(d.get("surprise_median", 0.0)),
            conf_edges=tuple(float(x) for x in raw_edges),
            reg=float(d.get("reg", 0.0)),
            bin_mode=str(d.get("bin_mode", default_mode)),
        )


def is_joint_simplex_mixer(mixer: Any) -> bool:
    """Return True iff `mixer` is a `JointSimplexMixerSpec` or joint-simplex dict/duck object."""
    if isinstance(mixer, JointSimplexMixerSpec):
        return True
    if isinstance(mixer, Mapping):
        return mixer.get("mixer_type") == "joint_simplex" or ("n_experts" in mixer)
    return hasattr(mixer, "lambdas_for") and callable(getattr(mixer, "lambdas_for"))


def mixer_spec_from_dict(d: Mapping[str, Any]) -> BinnedResidualMixerSpec | JointSimplexMixerSpec:
    """Deserialize either `BinnedResidualMixerSpec` or `JointSimplexMixerSpec` from JSON dict."""
    if is_joint_simplex_mixer(d):
        return JointSimplexMixerSpec.from_dict(d)
    return BinnedResidualMixerSpec.from_dict(d)


def unpack_joint_experts(
    expert_or_experts: ResidualExpert | Sequence[ResidualExpert],
) -> tuple[ResidualExpert, ...]:
    """Unpack `CompositeResidualExpert.components` or a `Sequence[ResidualExpert]` into `1..4` experts."""
    if isinstance(expert_or_experts, ResidualExpert):
        comps = getattr(expert_or_experts, "components", None)
        if comps is not None and isinstance(comps, Sequence) and not isinstance(comps, (str, bytes)):
            items = tuple(comps)
        else:
            items = (expert_or_experts,)
    elif isinstance(expert_or_experts, Sequence) and not isinstance(expert_or_experts, (str, bytes)):
        items = tuple(expert_or_experts)
    else:
        raise ComplianceViolationError(
            f"Expected ResidualExpert or Sequence[ResidualExpert], got {type(expert_or_experts).__name__}"
        )
    if len(items) < 1 or len(items) > 4:
        raise ComplianceViolationError(f"Joint simplex requires 1..4 component experts, got {len(items)}")
    for idx, comp in enumerate(items):
        if not isinstance(comp, ResidualExpert):
            raise ComplianceViolationError(
                f"Joint component[{idx}] ({type(comp).__name__}) does not implement ResidualExpert"
            )
    return items


def compute_causal_bin_id(
    n_bins: int,
    feat_active: int,
    feat_max_p: float,
    prev_base_nll: float,
    conf_median: float,
    surprise_median: float,
    *,
    conf_edges: Sequence[float] | np.ndarray = (),
    bin_mode: str = "conf",
    feat_match_len: int = 0,
) -> int:
    """Canonical strictly causal bin index for `B in {1, 4, 8, 10, 12, 16}` (§4.1 & Stage B v2 ).

    - `bin_mode="conf"`:
        * `B = 1`: always `0`.
        * `B = 4`: `act == 0 -> 0/1` by `prev_base_nll > surprise_median`;
                   `act == 1 -> 2/3` by `feat_max_p > conf_median`.
        * `B = 8`: `(act << 2) | (conf_hi << 1) | surp_hi` (`0..7`).
        * `B = 12`: `act == 0 -> 0/1` by `prev_base_nll > surprise_median`;
                    `act == 1 -> 2 + band * 2 + surp_hi` (`band in 0..4` vs `conf_edges[0..3]`, `0..11`).
    - `bin_mode="match_len"` (and `"match_len_conf"` alias for `B=16`):
        * `B = 10`: `min(max(feat_match_len, 0), 4) * 2 + surp_hi` (`0..9`).
        * `B = 16`: `min(max(feat_match_len, 0), 3) * 4 + conf_hi * 2 + surp_hi` (`0..15`).
    """
    b = int(n_bins)
    mode = str(bin_mode).strip().lower()
    if mode == "conf" and b in (10, 16):
        mode = "match_len"
    _validate_bin_mode_and_edges(b, mode, conf_edges)

    if b == 1:
        return 0
    act = 1 if int(feat_active) > 0 else 0
    surp_hi = 1 if float(prev_base_nll) > float(surprise_median) else 0
    if b == 4:
        if act == 0:
            return surp_hi
        return 3 if float(feat_max_p) > float(conf_median) else 2
    if b == 8:
        conf_hi = 1 if (act == 1 and float(feat_max_p) > float(conf_median)) else 0
        return (act << 2) | (conf_hi << 1) | surp_hi
    if b == 10:
        ml = int(feat_match_len)
        if ml < 0:
            ml = 0
        elif ml > 4:
            ml = 4
        return ml * 2 + surp_hi
    if b == 12:
        if act == 0:
            return surp_hi
        fp = float(feat_max_p)
        band = 0
        if fp > float(conf_edges[0]):
            band += 1
        if fp > float(conf_edges[1]):
            band += 1
        if fp > float(conf_edges[2]):
            band += 1
        if fp > float(conf_edges[3]):
            band += 1
        return 2 + band * 2 + surp_hi
    if b == 16:
        ml3 = int(feat_match_len)
        if ml3 < 0:
            ml3 = 0
        elif ml3 > 3:
            ml3 = 3
        conf_hi = 1 if (act == 1 and float(feat_max_p) > float(conf_median)) else 0
        return (ml3 << 2) | (conf_hi << 1) | surp_hi
    raise ValueError(f"Unsupported n_bins={b}; expected 1, 4, 8, 10, 12, or 16")


def resolve_mixer_lambda(
    mixer: Any,
    feat_active: int,
    feat_max_p: float,
    prev_base_nll: float,
    feat_match_len: int = 0,
) -> float:
    """Resolve scalar mixing weight `lam in [0.0, 1.0]` for single-expert mixer spec/dict/float."""
    if isinstance(mixer, (int, float, np.floating)):
        lam = float(mixer)
    elif hasattr(mixer, "lambda_for") and callable(mixer.lambda_for):
        try:
            lam = float(
                mixer.lambda_for(
                    int(feat_active), float(feat_max_p), float(prev_base_nll), int(feat_match_len)
                )
            )
        except TypeError:
            lam = float(mixer.lambda_for(int(feat_active), float(feat_max_p), float(prev_base_nll)))
    elif isinstance(mixer, Mapping):
        n_bins = int(mixer["n_bins"])
        lams = mixer["lambdas"]
        c_med = float(mixer.get("conf_median", 0.0))
        s_med = float(mixer.get("surprise_median", 0.0))
        c_edges = mixer.get("conf_edges") or ()
        b_mode = str(mixer.get("bin_mode", "match_len" if n_bins in (10, 16) else "conf"))
        b = compute_causal_bin_id(
            n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            c_med,
            s_med,
            conf_edges=c_edges,
            bin_mode=b_mode,
            feat_match_len=feat_match_len,
        )
        lam = float(lams[b])
    else:
        n_bins = int(mixer.n_bins)
        lams = mixer.lambdas
        c_med = float(getattr(mixer, "conf_median", 0.0))
        s_med = float(getattr(mixer, "surprise_median", 0.0))
        c_edges = getattr(mixer, "conf_edges", ()) or ()
        b_mode = str(getattr(mixer, "bin_mode", "match_len" if n_bins in (10, 16) else "conf"))
        b = compute_causal_bin_id(
            n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            c_med,
            s_med,
            conf_edges=c_edges,
            bin_mode=b_mode,
            feat_match_len=feat_match_len,
        )
        lam = float(lams[b])

    if not math.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ComplianceViolationError(f"Mixer produced invalid lambda={lam!r} (expected finite in [0, 1])")
    return lam


def resolve_joint_mixer_lambdas(
    mixer: Any,
    feat_active: int,
    feat_max_p: float,
    prev_base_nll: float,
    feat_match_len: int = 0,
    *,
    expected_n_experts: int | None = None,
) -> tuple[float, ...]:
    """Resolve simplex mixing vector `(lam_0, ..., lam_{K-1})` with `lam_k >= 0, sum <= 1.0`."""
    if hasattr(mixer, "lambdas_for") and callable(mixer.lambdas_for):
        try:
            raw = mixer.lambdas_for(
                int(feat_active), float(feat_max_p), float(prev_base_nll), int(feat_match_len)
            )
        except TypeError:
            raw = mixer.lambdas_for(int(feat_active), float(feat_max_p), float(prev_base_nll))
    elif isinstance(mixer, Mapping):
        n_bins = int(mixer["n_bins"])
        lams = mixer["lambdas"]
        c_med = float(mixer.get("conf_median", 0.0))
        s_med = float(mixer.get("surprise_median", 0.0))
        c_edges = mixer.get("conf_edges") or ()
        b_mode = str(mixer.get("bin_mode", "match_len" if n_bins in (10, 16) else "conf"))
        b = compute_causal_bin_id(
            n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            c_med,
            s_med,
            conf_edges=c_edges,
            bin_mode=b_mode,
            feat_match_len=feat_match_len,
        )
        raw = lams[b]
    else:
        n_bins = int(mixer.n_bins)
        lams = mixer.lambdas
        c_med = float(getattr(mixer, "conf_median", 0.0))
        s_med = float(getattr(mixer, "surprise_median", 0.0))
        c_edges = getattr(mixer, "conf_edges", ()) or ()
        b_mode = str(getattr(mixer, "bin_mode", "match_len" if n_bins in (10, 16) else "conf"))
        b = compute_causal_bin_id(
            n_bins,
            feat_active,
            feat_max_p,
            prev_base_nll,
            c_med,
            s_med,
            conf_edges=c_edges,
            bin_mode=b_mode,
            feat_match_len=feat_match_len,
        )
        raw = lams[b]

    out = tuple(float(x) for x in raw)
    if expected_n_experts is not None and len(out) != int(expected_n_experts):
        raise ComplianceViolationError(
            f"Joint mixer returned {len(out)} lambdas, expected n_experts={expected_n_experts}"
        )
    s = 0.0
    for ki, lf in enumerate(out):
        if not math.isfinite(lf) or lf < 0.0 or lf > 1.0:
            raise ComplianceViolationError(f"Joint mixer invalid lambda[{ki}]={lf!r} outside [0, 1]")
        s += lf
    if s > 1.0 + NORM_TOL:
        raise ComplianceViolationError(f"Joint mixer lambdas sum={s:.15f} exceeds simplex cap 1.0")
    return out


@numba.njit(cache=True)
def _compute_causal_bin_ids_numba(
    n_bins: np.int32,
    feat_active: np.ndarray,
    feat_max_p: np.ndarray,
    feat_match_len: np.ndarray,
    nll_base_tok: np.ndarray,
    conf_median: float,
    surprise_median: float,
    conf_edges: np.ndarray,
) -> np.ndarray:
    T = len(feat_active)
    out = np.empty(T, dtype=np.int32)
    for t in range(T):
        prev_nll = 0.0 if t == 0 else float(nll_base_tok[t - 1])
        if n_bins == 1:
            out[t] = np.int32(0)
        else:
            act = 1 if feat_active[t] > 0 else 0
            surp_hi = 1 if prev_nll > surprise_median else 0
            if n_bins == 4:
                if act == 0:
                    out[t] = np.int32(surp_hi)
                else:
                    out[t] = np.int32(3 if float(feat_max_p[t]) > conf_median else 2)
            elif n_bins == 8:
                conf_hi = 1 if (act == 1 and float(feat_max_p[t]) > conf_median) else 0
                out[t] = np.int32((act << 2) | (conf_hi << 1) | surp_hi)
            elif n_bins == 10:
                ml = int(feat_match_len[t])
                if ml < 0:
                    ml = 0
                elif ml > 4:
                    ml = 4
                out[t] = np.int32(ml * 2 + surp_hi)
            elif n_bins == 12:
                if act == 0:
                    out[t] = np.int32(surp_hi)
                else:
                    fp = float(feat_max_p[t])
                    band = 0
                    if fp > conf_edges[0]:
                        band += 1
                    if fp > conf_edges[1]:
                        band += 1
                    if fp > conf_edges[2]:
                        band += 1
                    if fp > conf_edges[3]:
                        band += 1
                    out[t] = np.int32(2 + band * 2 + surp_hi)
            else:
                ml3 = int(feat_match_len[t])
                if ml3 < 0:
                    ml3 = 0
                elif ml3 > 3:
                    ml3 = 3
                conf_hi = 1 if (act == 1 and float(feat_max_p[t]) > conf_median) else 0
                out[t] = np.int32((ml3 << 2) | (conf_hi << 1) | surp_hi)
    return out


def compute_causal_bin_ids_doc(
    sp_doc: SparseProbDoc,
    nll_base_tok: np.ndarray,
    *,
    n_bins: int,
    conf_median: float = 0.0,
    surprise_median: float = 0.0,
    conf_edges: Sequence[float] | np.ndarray = (),
    bin_mode: str = "conf",
) -> np.ndarray:
    """Compute `(T,) int32` causal bin IDs for a whole document (`prev_base_nll[0] = 0.0`)."""
    b = int(n_bins)
    mode = "match_len" if (str(bin_mode).strip().lower() == "conf" and b in (10, 16)) else str(bin_mode)
    _, edges_t = _validate_bin_mode_and_edges(b, mode, conf_edges)
    edges_arr = np.asarray(edges_t if edges_t else (0.0, 0.0, 0.0, 0.0), dtype=np.float64)
    fa = np.ascontiguousarray(sp_doc.feat_active, dtype=np.uint8)
    fm = np.ascontiguousarray(sp_doc.feat_max_p, dtype=np.float64)
    nb = np.ascontiguousarray(nll_base_tok, dtype=np.float64)
    if len(fa) != len(nb) or len(fm) != len(nb):
        raise ValueError(f"Length mismatch: feat_active={len(fa)}, feat_max_p={len(fm)}, nll_base_tok={len(nb)}")
    if sp_doc.feat_match_len is not None:
        fml = np.ascontiguousarray(sp_doc.feat_match_len, dtype=np.int32)
        if len(fml) != len(nb):
            raise ValueError(f"Length mismatch: feat_match_len={len(fml)} vs nll_base_tok={len(nb)}")
    else:
        fml = np.zeros(len(nb), dtype=np.int32)
    return _compute_causal_bin_ids_numba(
        np.int32(b), fa, fm, fml, nb, float(conf_median), float(surprise_median), edges_arr
    )


def compute_joint_causal_bin_ids_doc(
    sp_docs: Sequence[SparseProbDoc],
    nll_base_tok: np.ndarray,
    *,
    n_bins: int,
    conf_median: float = 0.0,
    surprise_median: float = 0.0,
    conf_edges: Sequence[float] | np.ndarray = (),
    bin_mode: str = "conf",
) -> np.ndarray:
    """Compute `(T,) int32` causal bin IDs for `K` specialists using `ens_active`, `ens_max_p`, `ens_match_len`."""
    if len(sp_docs) == 0:
        raise ValueError("sp_docs must be non-empty")
    b = int(n_bins)
    mode = "match_len" if (str(bin_mode).strip().lower() == "conf" and b in (10, 16)) else str(bin_mode)
    _, edges_t = _validate_bin_mode_and_edges(b, mode, conf_edges)
    edges_arr = np.asarray(edges_t if edges_t else (0.0, 0.0, 0.0, 0.0), dtype=np.float64)
    nb = np.ascontiguousarray(nll_base_tok, dtype=np.float64)
    T = len(nb)
    ens_active = np.zeros(T, dtype=np.uint8)
    ens_max_p = np.zeros(T, dtype=np.float64)
    ens_match_len = np.zeros(T, dtype=np.int32)
    for sd in sp_docs:
        fa = np.ascontiguousarray(sd.feat_active, dtype=np.uint8)
        fm = np.ascontiguousarray(sd.feat_max_p, dtype=np.float64)
        if len(fa) != T or len(fm) != T:
            raise ValueError(f"Joint SparseProbDoc len mismatch: {len(fa)}/{len(fm)} vs nll_base_tok={T}")
        ens_active = np.maximum(ens_active, (fa > 0).astype(np.uint8))
        ens_max_p = np.maximum(ens_max_p, fm)
        if sd.feat_match_len is not None:
            fml = np.ascontiguousarray(sd.feat_match_len, dtype=np.int32)
            if len(fml) != T:
                raise ValueError(f"Joint feat_match_len len {len(fml)} != nll_base_tok={T}")
            ens_match_len = np.maximum(ens_match_len, fml)
    return _compute_causal_bin_ids_numba(
        np.int32(b), ens_active, ens_max_p, ens_match_len, nb, float(conf_median), float(surprise_median), edges_arr
    )


# ---------------------------------------------------------------------------
# Fast Exact Sparse Evaluation, Materialization & Validation Helpers
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _eval_sparse_target_probs_numba(
    doc_tokens: np.ndarray,
    offsets: np.ndarray,
    ids: np.ndarray,
    probs: np.ndarray,
    mass: np.ndarray,
    bg_probs: np.ndarray,
) -> np.ndarray:
    T = len(doc_tokens)
    out = np.empty(T, dtype=np.float64)
    for t in range(T):
        v = np.int32(doc_tokens[t])
        rem = 1.0 - float(mass[t])
        if rem < 0.0:
            rem = 0.0
        p = rem * float(bg_probs[v])
        lo = np.int64(offsets[t])
        hi = np.int64(offsets[t + 1]) - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            mv = ids[mid]
            if mv == v:
                p += float(probs[mid])
                break
            if mv < v:
                lo = mid + 1
            else:
                hi = mid - 1
        out[t] = p
    return out


def eval_sparse_target_probs_f64(
    doc_tokens: np.ndarray,
    sp_doc: SparseProbDoc,
    bg_probs: np.ndarray,
) -> np.ndarray:
    """Exact CPU `fp64` target probabilities `p_expert[t, doc_tokens[t]]` in `O(T log m)` memory `O(T)`."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    if len(toks) != int(sp_doc.n_tokens):
        raise ComplianceViolationError(
            f"doc_tokens len {len(toks)} != SparseProbDoc.n_tokens {sp_doc.n_tokens}"
        )
    if len(toks) == 0:
        return np.empty(0, dtype=np.float64)
    return _eval_sparse_target_probs_numba(
        toks,
        np.ascontiguousarray(sp_doc.offsets, dtype=np.int32),
        np.ascontiguousarray(sp_doc.ids, dtype=np.int32),
        np.ascontiguousarray(sp_doc.probs, dtype=np.float64),
        np.ascontiguousarray(sp_doc.mass, dtype=np.float64),
        bg,
    )


def materialize_sparse_row_f64(
    ids: np.ndarray,
    probs: np.ndarray,
    mass: float,
    bg_probs_f64: np.ndarray,
) -> np.ndarray:
    """Materialize a single sparse row into exact CPU `fp64` dense vector `(V,)`."""
    rem = 1.0 - float(mass)
    if rem < 0.0:
        rem = 0.0
    out = rem * bg_probs_f64
    if len(ids) > 0:
        out[ids] += probs
    return out


def _mix_single_row_f32(
    p_base_row_f32: np.ndarray,
    ids: np.ndarray,
    probs: np.ndarray,
    mass: float,
    bg_probs_f64: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Exact row-independent CPU `fp64` mixture -> `fp32` (`0.0` ULP batch == stream)."""
    lam_f = float(lam)
    if lam_f <= 0.0:
        return np.ascontiguousarray(p_base_row_f32, dtype=np.float32)
    p_exp_f64 = materialize_sparse_row_f64(ids, probs, mass, bg_probs_f64)
    if lam_f >= 1.0:
        return p_exp_f64.astype(np.float32)
    p_base_f64 = p_base_row_f32.astype(np.float64)
    p_mix_f64 = (1.0 - lam_f) * p_base_f64 + lam_f * p_exp_f64
    return p_mix_f64.astype(np.float32)


def _mix_multi_row_f32(
    p_base_row_f32: np.ndarray,
    rows_sparse: Sequence[tuple[np.ndarray, np.ndarray, float]],
    bg_probs_f64: np.ndarray,
    lams: Sequence[float],
) -> np.ndarray:
    """Exact row-independent CPU `fp64` multi-specialist simplex mixture -> `fp32` (`0.0` ULP)."""
    lam_sum = 0.0
    for lk in lams:
        lam_sum += float(lk)
    if lam_sum <= 0.0:
        return np.ascontiguousarray(p_base_row_f32, dtype=np.float32)
    rem_base = 1.0 - lam_sum
    if rem_base < 0.0:
        rem_base = 0.0
    acc = rem_base * p_base_row_f32.astype(np.float64)
    for k, lk in enumerate(lams):
        lf = float(lk)
        if lf <= 0.0:
            continue
        ids_k, probs_k, mass_k = rows_sparse[k]
        p_k = materialize_sparse_row_f64(ids_k, probs_k, mass_k, bg_probs_f64)
        acc += lf * p_k
    return acc.astype(np.float32)


def validate_bg_probs(
    bg_probs: np.ndarray,
    vocab_size: int | None = None,
    *,
    norm_tol: float = NORM_TOL,
) -> np.ndarray:
    """Fail-closed validation of background probability vector `bg_probs (V,) fp64`."""
    bg = np.ascontiguousarray(bg_probs, dtype=np.float64)
    if bg.ndim != 1 or len(bg) == 0:
        raise ComplianceViolationError(f"bg_probs must be non-empty 1D array, got shape {bg.shape}")
    if vocab_size is not None and len(bg) != int(vocab_size):
        raise ComplianceViolationError(f"bg_probs len {len(bg)} != vocab_size {vocab_size}")
    if not np.all(np.isfinite(bg)):
        raise ComplianceViolationError("bg_probs contains non-finite values")
    min_v = float(bg.min())
    if min_v <= 0.0:
        raise ComplianceViolationError(f"bg_probs must be strictly positive (> 0.0), got min={min_v:.3e}")
    s = float(bg.sum())
    if abs(s - 1.0) > float(norm_tol):
        raise ComplianceViolationError(f"bg_probs sum={s:.15f} violates |sum - 1| <= {norm_tol:.1e}")
    return bg


def validate_sparse_prob_row(
    row: SparseProbRow,
    vocab_size: int,
    *,
    k_max: int = MAX_SPARSE_ROW_NNZ,
    norm_tol: float = NORM_TOL,
    row_label: str = "row",
) -> None:
    """Fail-closed validation of a single `SparseProbRow`."""
    if not isinstance(row, SparseProbRow):
        raise ComplianceViolationError(f"{row_label}: expected SparseProbRow, got {type(row).__name__}")
    ids = np.asarray(row.ids)
    probs = np.asarray(row.probs)
    if ids.ndim != 1 or probs.ndim != 1 or len(ids) != len(probs):
        raise ComplianceViolationError(
            f"{row_label}: ids shape {ids.shape} and probs shape {probs.shape} must be matching 1D"
        )
    m = len(ids)
    if m > int(k_max):
        raise ComplianceViolationError(f"{row_label}: nnz={m} exceeds K_max={k_max}")
    mass = float(row.mass)
    if not math.isfinite(mass) or mass < -float(norm_tol) or mass > 1.0 + float(norm_tol):
        raise ComplianceViolationError(f"{row_label}: invalid mass={mass!r} outside [0.0, 1.0]")
    fml = int(getattr(row, "feat_match_len", 0))
    if fml < 0:
        raise ComplianceViolationError(f"{row_label}: feat_match_len={fml} must be >= 0")
    if m == 0:
        if abs(mass) > float(norm_tol):
            raise ComplianceViolationError(f"{row_label}: empty row has non-zero mass={mass:.3e}")
        if int(row.feat_active) != 0:
            raise ComplianceViolationError(f"{row_label}: empty row has feat_active={row.feat_active} != 0")
        if not math.isfinite(float(row.feat_max_p)) or abs(float(row.feat_max_p)) > float(norm_tol):
            raise ComplianceViolationError(f"{row_label}: empty row has feat_max_p={row.feat_max_p!r} != 0.0")
        return

    ids_i = ids.astype(np.int64, copy=False)
    if not np.issubdtype(ids.dtype, np.integer):
        raise ComplianceViolationError(f"{row_label}: ids dtype {ids.dtype} must be integer")
    if int(ids_i[0]) < 0 or int(ids_i[-1]) >= int(vocab_size):
        raise ComplianceViolationError(
            f"{row_label}: ids out of range [0, {vocab_size}) (min={int(ids_i.min())}, max={int(ids_i.max())})"
        )
    if m > 1 and not bool(np.all(ids_i[1:] > ids_i[:-1])):
        raise ComplianceViolationError(f"{row_label}: ids must be strictly ascending without duplicates")
    probs_f = probs.astype(np.float64, copy=False)
    if not np.all(np.isfinite(probs_f)):
        raise ComplianceViolationError(f"{row_label}: probs contains non-finite values")
    if float(probs_f.min()) < 0.0:
        raise ComplianceViolationError(f"{row_label}: negative probability {float(probs_f.min()):.3e}")
    row_sum = float(probs_f.sum())
    if row_sum > 1.0 + float(norm_tol):
        raise ComplianceViolationError(f"{row_label}: probs sum {row_sum:.15f} > 1.0")
    if abs(mass - row_sum) > float(norm_tol):
        raise ComplianceViolationError(
            f"{row_label}: mass={mass:.15f} disagrees with probs.sum()={row_sum:.15f} (tol={norm_tol:.1e})"
        )
    if int(row.feat_active) != 1:
        raise ComplianceViolationError(f"{row_label}: non-empty row has feat_active={row.feat_active} != 1")
    fmax = float(row.feat_max_p)
    true_max = float(probs_f.max())
    if not math.isfinite(fmax) or abs(fmax - true_max) > float(norm_tol):
        raise ComplianceViolationError(
            f"{row_label}: feat_max_p={fmax:.15f} != max(probs)={true_max:.15f}"
        )


@numba.njit(cache=True)
def _validate_sparse_doc_rows_numba(
    n_tokens: np.int64,
    vocab_size: np.int64,
    k_max: np.int64,
    norm_tol: float,
    offsets: np.ndarray,
    ids: np.ndarray,
    probs: np.ndarray,
    mass: np.ndarray,
    feat_max_p: np.ndarray,
    feat_active: np.ndarray,
) -> tuple[np.int32, np.int64, float, np.int64]:
    """Return `(err_code, bad_row, bad_val, max_nnz)`. err_code == 0 means PASS."""
    max_nnz = np.int64(0)
    if offsets[0] != 0:
        return np.int32(1), np.int64(0), float(offsets[0]), max_nnz
    total_nnz = np.int64(len(ids))
    if offsets[n_tokens] != total_nnz:
        return np.int32(2), n_tokens, float(offsets[n_tokens]), max_nnz

    for t in range(n_tokens):
        o0 = np.int64(offsets[t])
        o1 = np.int64(offsets[t + 1])
        if o1 < o0 or o0 < 0 or o1 > total_nnz:
            return np.int32(3), t, float(o1 - o0), max_nnz
        m = o1 - o0
        if m > max_nnz:
            max_nnz = m
        if m > k_max:
            return np.int32(4), t, float(m), max_nnz

        mt = float(mass[t])
        if not (mt >= -norm_tol and mt <= 1.0 + norm_tol):
            return np.int32(5), t, mt, max_nnz

        fa = int(feat_active[t])
        fm = float(feat_max_p[t])
        if m == 0:
            if abs(mt) > norm_tol:
                return np.int32(6), t, mt, max_nnz
            if fa != 0:
                return np.int32(7), t, float(fa), max_nnz
            if not (fm >= -norm_tol and fm <= norm_tol):
                return np.int32(8), t, fm, max_nnz
            continue

        if fa != 1:
            return np.int32(9), t, float(fa), max_nnz
        prev_id = np.int64(-1)
        row_sum = 0.0
        row_max = -1.0
        for j in range(o0, o1):
            vid = np.int64(ids[j])
            if vid < 0 or vid >= vocab_size:
                return np.int32(10), t, float(vid), max_nnz
            if vid <= prev_id:
                return np.int32(11), t, float(vid), max_nnz
            prev_id = vid
            pv = float(probs[j])
            if not (pv >= 0.0 and pv < _INF):
                return np.int32(12), t, pv, max_nnz
            row_sum += pv
            if pv > row_max:
                row_max = pv
        if row_sum > 1.0 + norm_tol:
            return np.int32(13), t, row_sum, max_nnz
        if abs(mt - row_sum) > norm_tol:
            return np.int32(14), t, abs(mt - row_sum), max_nnz
        if not (abs(fm - row_max) <= norm_tol):
            return np.int32(15), t, abs(fm - row_max), max_nnz

    return np.int32(0), np.int64(-1), 0.0, max_nnz


def validate_sparse_prob_doc(
    sp_doc: SparseProbDoc,
    vocab_size: int,
    *,
    n_tokens: int | None = None,
    k_max: int = MAX_SPARSE_ROW_NNZ,
    norm_tol: float = NORM_TOL,
) -> dict[str, Any]:
    """Fail-closed validation of `SparseProbDoc` returning summary stats (`max_nnz`, `total_nnz`)."""
    if not isinstance(sp_doc, SparseProbDoc):
        raise ComplianceViolationError(f"Expected SparseProbDoc, got {type(sp_doc).__name__}")
    T = int(sp_doc.n_tokens)
    if T < 0:
        raise ComplianceViolationError(f"SparseProbDoc.n_tokens must be >= 0, got {T}")
    if n_tokens is not None and T != int(n_tokens):
        raise ComplianceViolationError(f"SparseProbDoc.n_tokens={T} != expected {n_tokens}")

    offsets = np.asarray(sp_doc.offsets)
    ids = np.asarray(sp_doc.ids)
    probs = np.asarray(sp_doc.probs)
    mass = np.asarray(sp_doc.mass)
    feat_max_p = np.asarray(sp_doc.feat_max_p)
    feat_active = np.asarray(sp_doc.feat_active)

    if offsets.ndim != 1 or len(offsets) != T + 1 or not np.issubdtype(offsets.dtype, np.integer):
        raise ComplianceViolationError(
            f"SparseProbDoc.offsets must be 1D int of len {T + 1}, got shape={offsets.shape}, dtype={offsets.dtype}"
        )
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ComplianceViolationError(
            f"SparseProbDoc.ids must be 1D int, got shape={ids.shape}, dtype={ids.dtype}"
        )
    if probs.ndim != 1 or len(probs) != len(ids):
        raise ComplianceViolationError(
            f"SparseProbDoc.probs shape {probs.shape} does not match ids shape {ids.shape}"
        )
    if mass.ndim != 1 or len(mass) != T:
        raise ComplianceViolationError(f"SparseProbDoc.mass must be 1D len {T}, got {mass.shape}")
    if feat_max_p.ndim != 1 or len(feat_max_p) != T:
        raise ComplianceViolationError(f"SparseProbDoc.feat_max_p must be 1D len {T}, got {feat_max_p.shape}")
    if feat_active.ndim != 1 or len(feat_active) != T:
        raise ComplianceViolationError(f"SparseProbDoc.feat_active must be 1D len {T}, got {feat_active.shape}")
    if sp_doc.feat_match_len is not None:
        fml_arr = np.asarray(sp_doc.feat_match_len)
        if fml_arr.ndim != 1 or len(fml_arr) != T or not np.issubdtype(fml_arr.dtype, np.integer):
            raise ComplianceViolationError(
                f"SparseProbDoc.feat_match_len must be 1D int len {T}, got shape={fml_arr.shape}, dtype={fml_arr.dtype}"
            )
        if T > 0 and int(fml_arr.min()) < 0:
            raise ComplianceViolationError(
                f"SparseProbDoc.feat_match_len contains negative value {int(fml_arr.min())}"
            )

    err, bad_row, bad_val, max_nnz = _validate_sparse_doc_rows_numba(
        np.int64(T),
        np.int64(vocab_size),
        np.int64(k_max),
        float(norm_tol),
        np.ascontiguousarray(offsets, dtype=np.int64),
        np.ascontiguousarray(ids, dtype=np.int64),
        np.ascontiguousarray(probs, dtype=np.float64),
        np.ascontiguousarray(mass, dtype=np.float64),
        np.ascontiguousarray(feat_max_p, dtype=np.float64),
        np.ascontiguousarray(feat_active, dtype=np.uint8),
    )
    if err != 0:
        msgs = {
            1: f"offsets[0]={int(bad_val)} != 0",
            2: f"offsets[T]={int(bad_val)} != len(ids)={len(ids)}",
            3: f"row {bad_row}: non-monotonic or out-of-bounds offsets (delta={int(bad_val)})",
            4: f"row {bad_row}: nnz={int(bad_val)} exceeds K_max={k_max}",
            5: f"row {bad_row}: mass={bad_val!r} outside [0.0, 1.0]",
            6: f"row {bad_row}: empty row has non-zero mass={bad_val:.3e}",
            7: f"row {bad_row}: empty row has feat_active={int(bad_val)} != 0",
            8: f"row {bad_row}: empty row has feat_max_p={bad_val!r} != 0.0",
            9: f"row {bad_row}: non-empty row has feat_active={int(bad_val)} != 1",
            10: f"row {bad_row}: token id {int(bad_val)} outside [0, {vocab_size})",
            11: f"row {bad_row}: token id {int(bad_val)} not strictly ascending (unsorted or duplicate)",
            12: f"row {bad_row}: invalid/negative/non-finite prob={bad_val!r}",
            13: f"row {bad_row}: row prob sum={bad_val:.15f} > 1.0",
            14: f"row {bad_row}: |mass - probs.sum()|={bad_val:.3e} > tol={norm_tol:.1e}",
            15: f"row {bad_row}: |feat_max_p - max(probs)|={bad_val:.3e} > tol={norm_tol:.1e}",
        }
        raise ComplianceViolationError(f"SparseProbDoc violation: {msgs.get(int(err), f'code {err}')}")

    return {"n_tokens": T, "total_nnz": int(len(ids)), "max_nnz": int(max_nnz)}


# ---------------------------------------------------------------------------
# §3.1 Exact 0.0 ULP Predictors (ResidualExpertPredictor & LinearResidualMixturePredictor)
# ---------------------------------------------------------------------------


class ResidualExpertPredictor:
    """Wrap any `ResidualExpert` + `bg_probs` into `eval_harness.Predictor` (`0.0` ULP CPU `fp64`)."""

    def __init__(
        self,
        expert: ResidualExpert,
        bg_probs: np.ndarray,
        *,
        name: str | None = None,
        tier: str = "tier1",
        k_max: int = MAX_SPARSE_ROW_NNZ,
        validate_rows: bool = False,
    ) -> None:
        self.expert = expert
        self.bg_probs = validate_bg_probs(bg_probs)
        self.vocab_size = int(len(self.bg_probs))
        self.name = str(name if name is not None else getattr(expert, "name", type(expert).__name__))
        self.tier = str(tier)
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self.k_max = int(k_max)
        self.validate_rows = bool(validate_rows)

        self._batch_size: int = 0
        self._states: list[Any] = []
        self._cached_rows: list[np.ndarray | None] = []

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        if int(vocab_size) != self.vocab_size:
            raise ValueError(f"vocab_size={vocab_size} != bg_probs len {self.vocab_size}")

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        sp_doc = self.expert.predict_doc_dist(toks, self.bg_probs)
        if self.validate_rows:
            validate_sparse_prob_doc(sp_doc, self.vocab_size, n_tokens=T, k_max=self.k_max)
        out = np.empty((T, self.vocab_size), dtype=np.float32)
        offsets = sp_doc.offsets
        ids = sp_doc.ids
        probs = sp_doc.probs
        mass = sp_doc.mass
        for t in range(T):
            o0 = int(offsets[t])
            o1 = int(offsets[t + 1])
            row_f64 = materialize_sparse_row_f64(
                ids[o0:o1], probs[o0:o1], float(mass[t]), self.bg_probs
            )
            out[t] = row_f64.astype(np.float32)
        return out

    def reset_batch(self, batch_size: int) -> None:
        bs = int(batch_size)
        if bs < 0:
            raise ValueError(f"batch_size must be >= 0, got {bs}")
        self._batch_size = bs
        self._states = [self.expert.new_stream_state() for _ in range(bs)]
        self._cached_rows = [None for _ in range(bs)]

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        if self._batch_size == 0 and len(active_idx) > 0:
            raise RuntimeError("reset_batch must be called before step_predict_batch")
        act = np.asarray(active_idx, dtype=np.int32)
        B = len(act)
        out = np.empty((B, self.vocab_size), dtype=np.float32)
        for j, s in enumerate(act.tolist()):
            if s < 0 or s >= self._batch_size:
                raise IndexError(f"active slot {s} out of range [0, {self._batch_size})")
            cached = self._cached_rows[s]
            if cached is None:
                row = self.expert.step_predict(self._states[s], self.bg_probs)
                if self.validate_rows:
                    validate_sparse_prob_row(row, self.vocab_size, k_max=self.k_max, row_label=f"slot[{s}]")
                cached = materialize_sparse_row_f64(
                    row.ids, row.probs, float(row.mass), self.bg_probs
                ).astype(np.float32)
                self._cached_rows[s] = cached
            out[j] = cached
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        act = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        if len(act) != len(toks):
            raise ValueError(f"active_idx len {len(act)} != tokens len {len(toks)}")
        for j, s in enumerate(act.tolist()):
            if s < 0 or s >= self._batch_size:
                raise IndexError(f"active slot {s} out of range [0, {self._batch_size})")
            self._cached_rows[s] = None
            self.expert.step_observe(self._states[s], int(toks[j]))


class LinearResidualMixturePredictor:
    """Exact CPU `fp64` causal linear/simplex residual mixture (`0.0` ULP).

    Supports BOTH:
    - Single-expert (`BinnedResidualMixerSpec`, `B in {1, 4, 8, 12}`):
        `p_mix[t] = (1 - lam_b(t)) * p_base[t] + lam_b(t) * p_expert[t]`
    - Joint multi-specialist simplex (`JointSimplexMixerSpec`, `K in 1..4`, `B in {1, 4, 8, 12}`):
        `p_mix[t] = (1 - sum_k lam_{b(t),k}) * p_base[t] + sum_k lam_{b(t),k} * p_k[t]`
      automatically unpacking `CompositeResidualExpert.components` or `Sequence[ResidualExpert]`!

    Guarantees:
    1. `prev_base_nll = -math.log(max(float(p_base_f32[prev_tok]), 1e-30))` (`0.0` at `t=0`) is
       computed identically in both `predict_doc_probs` and streaming.
    2. Repeated `step_predict_batch` calls on an unchanged slot are strictly idempotent (return the
       cached `fp32` mixture row without re-invoking base/expert).
    3. Calling `step_observe_batch` on a slot without a prior `step_predict_batch` automatically
       fetches `base.step_predict_batch` for that slot BEFORE advancing `base.step_observe_batch`,
       preventing `prev_base_nll` desynchronization!
    """

    def __init__(
        self,
        base_predictor: Predictor,
        expert: ResidualExpert | Sequence[ResidualExpert],
        bg_probs: np.ndarray,
        mixer: BinnedResidualMixerSpec | JointSimplexMixerSpec | Mapping[str, Any] | float,
        *,
        name: str | None = None,
        tier: str = "tier1",
        k_max: int = MAX_SPARSE_ROW_NNZ,
        validate_rows: bool = False,
    ) -> None:
        self.base = base_predictor
        self.expert = expert
        self.bg_probs = validate_bg_probs(bg_probs)
        self.vocab_size = int(len(self.bg_probs))
        self.mixer = mixer
        self._is_joint = is_joint_simplex_mixer(mixer)
        if self._is_joint:
            self._joint_experts = unpack_joint_experts(expert)
            exp_k = (
                int(mixer["n_experts"])
                if isinstance(mixer, Mapping)
                else int(getattr(mixer, "n_experts", len(self._joint_experts)))
            )
            if len(self._joint_experts) != exp_k:
                raise ComplianceViolationError(
                    f"JointSimplexMixerSpec expects n_experts={exp_k}, got {len(self._joint_experts)} component experts"
                )
            default_exp_name = (
                getattr(expert, "name", None)
                if isinstance(expert, ResidualExpert)
                else "+".join(getattr(e, "name", "expert") for e in self._joint_experts)
            )
        else:
            if not isinstance(expert, ResidualExpert):
                raise ComplianceViolationError(
                    f"Single-expert mixer requires ResidualExpert, got {type(expert).__name__}"
                )
            self._joint_experts = ()
            default_exp_name = getattr(expert, "name", "expert")

        self.name = str(
            name
            if name is not None
            else f"{getattr(base_predictor, 'name', 'base')}_plus_{default_exp_name}"
        )
        self.tier = str(tier)
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self.k_max = int(k_max)
        self.validate_rows = bool(validate_rows)

        self._batch_size: int = 0
        self._states: list[Any] = []
        self._prev_base_nll: list[float] = []
        self._cached_base_row: list[np.ndarray | None] = []
        self._cached_mix_row: list[np.ndarray | None] = []

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        if int(vocab_size) != self.vocab_size:
            raise ValueError(f"vocab_size={vocab_size} != bg_probs len {self.vocab_size}")

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        if T == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        p_base = np.asarray(self.base.predict_doc_probs(toks), dtype=np.float32)
        if p_base.shape != (T, self.vocab_size):
            raise ComplianceViolationError(
                f"base.predict_doc_probs shape {p_base.shape} != expected ({T}, {self.vocab_size})"
            )

        out = np.empty((T, self.vocab_size), dtype=np.float32)
        if not self._is_joint:
            assert isinstance(self.expert, ResidualExpert)
            sp_doc = self.expert.predict_doc_dist(toks, self.bg_probs)
            if self.validate_rows:
                validate_sparse_prob_doc(sp_doc, self.vocab_size, n_tokens=T, k_max=self.k_max)

            offsets = sp_doc.offsets
            ids = sp_doc.ids
            probs = sp_doc.probs
            mass = sp_doc.mass
            feat_active = sp_doc.feat_active
            feat_max_p = sp_doc.feat_max_p
            feat_match_len = sp_doc.feat_match_len

            prev_base_nll = 0.0
            for t in range(T):
                o0 = int(offsets[t])
                o1 = int(offsets[t + 1])
                ml_t = int(feat_match_len[t]) if feat_match_len is not None else 0
                lam = resolve_mixer_lambda(
                    self.mixer,
                    int(feat_active[t]),
                    float(feat_max_p[t]),
                    prev_base_nll,
                    ml_t,
                )
                out[t] = _mix_single_row_f32(
                    p_base[t],
                    ids[o0:o1],
                    probs[o0:o1],
                    float(mass[t]),
                    self.bg_probs,
                    lam,
                )
                tok_t = int(toks[t])
                prev_base_nll = -math.log(max(float(p_base[t, tok_t]), PREV_BASE_NLL_FLOOR))
            return out

        # Joint multi-specialist simplex mode (K in 1..4)
        K = len(self._joint_experts)
        sp_docs = [comp.predict_doc_dist(toks, self.bg_probs) for comp in self._joint_experts]
        if self.validate_rows:
            for sd in sp_docs:
                validate_sparse_prob_doc(sd, self.vocab_size, n_tokens=T, k_max=self.k_max)

        prev_base_nll = 0.0
        for t in range(T):
            ens_act = 0
            ens_max_p = 0.0
            ens_ml = 0
            rows_k: list[tuple[np.ndarray, np.ndarray, float]] = []
            for sd in sp_docs:
                if int(sd.feat_active[t]) > 0:
                    ens_act = 1
                fm = float(sd.feat_max_p[t])
                if fm > ens_max_p:
                    ens_max_p = fm
                if sd.feat_match_len is not None:
                    ml_k = int(sd.feat_match_len[t])
                    if ml_k > ens_ml:
                        ens_ml = ml_k
                o0 = int(sd.offsets[t])
                o1 = int(sd.offsets[t + 1])
                rows_k.append((sd.ids[o0:o1], sd.probs[o0:o1], float(sd.mass[t])))
            lams_k = resolve_joint_mixer_lambdas(
                self.mixer,
                ens_act,
                ens_max_p,
                prev_base_nll,
                ens_ml,
                expected_n_experts=K,
            )
            out[t] = _mix_multi_row_f32(p_base[t], rows_k, self.bg_probs, lams_k)
            tok_t = int(toks[t])
            prev_base_nll = -math.log(max(float(p_base[t, tok_t]), PREV_BASE_NLL_FLOOR))
        return out

    def reset_batch(self, batch_size: int) -> None:
        bs = int(batch_size)
        if bs < 0:
            raise ValueError(f"batch_size must be >= 0, got {bs}")
        self.base.reset_batch(bs)
        self._batch_size = bs
        if self._is_joint:
            self._states = [[comp.new_stream_state() for comp in self._joint_experts] for _ in range(bs)]
        else:
            assert isinstance(self.expert, ResidualExpert)
            self._states = [self.expert.new_stream_state() for _ in range(bs)]
        self._prev_base_nll = [0.0 for _ in range(bs)]
        self._cached_base_row = [None for _ in range(bs)]
        self._cached_mix_row = [None for _ in range(bs)]

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        if self._batch_size == 0 and len(active_idx) > 0:
            raise RuntimeError("reset_batch must be called before step_predict_batch")
        act = np.asarray(active_idx, dtype=np.int32)
        B = len(act)
        if B == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        # Deduplicate uncached slots in order of appearance so each slot is queried at most once.
        uncached_slots: list[int] = []
        seen: set[int] = set()
        for s in act.tolist():
            if s < 0 or s >= self._batch_size:
                raise IndexError(f"active slot {s} out of range [0, {self._batch_size})")
            if self._cached_mix_row[s] is None and s not in seen:
                uncached_slots.append(s)
                seen.add(s)

        if uncached_slots:
            unc_arr = np.array(uncached_slots, dtype=np.int32)
            p_base_unc = np.asarray(self.base.step_predict_batch(unc_arr), dtype=np.float32)
            if p_base_unc.shape != (len(uncached_slots), self.vocab_size):
                raise ComplianceViolationError(
                    f"base.step_predict_batch shape {p_base_unc.shape} != expected ({len(uncached_slots)}, {self.vocab_size})"
                )
            for idx_u, s in enumerate(uncached_slots):
                p_b = np.ascontiguousarray(p_base_unc[idx_u], dtype=np.float32)
                self._cached_base_row[s] = p_b
                if not self._is_joint:
                    assert isinstance(self.expert, ResidualExpert)
                    row = self.expert.step_predict(self._states[s], self.bg_probs)
                    if self.validate_rows:
                        validate_sparse_prob_row(row, self.vocab_size, k_max=self.k_max, row_label=f"slot[{s}]")
                    lam = resolve_mixer_lambda(
                        self.mixer,
                        int(row.feat_active),
                        float(row.feat_max_p),
                        self._prev_base_nll[s],
                        int(getattr(row, "feat_match_len", 0)),
                    )
                    self._cached_mix_row[s] = _mix_single_row_f32(
                        p_b,
                        row.ids,
                        row.probs,
                        float(row.mass),
                        self.bg_probs,
                        lam,
                    )
                else:
                    K = len(self._joint_experts)
                    ens_act = 0
                    ens_max_p = 0.0
                    ens_ml = 0
                    rows_k: list[tuple[np.ndarray, np.ndarray, float]] = []
                    for ki, comp in enumerate(self._joint_experts):
                        rk = comp.step_predict(self._states[s][ki], self.bg_probs)
                        if self.validate_rows:
                            validate_sparse_prob_row(
                                rk, self.vocab_size, k_max=self.k_max, row_label=f"slot[{s}].comp[{ki}]"
                            )
                        if int(rk.feat_active) > 0:
                            ens_act = 1
                        fm = float(rk.feat_max_p)
                        if fm > ens_max_p:
                            ens_max_p = fm
                        ml_k = int(getattr(rk, "feat_match_len", 0))
                        if ml_k > ens_ml:
                            ens_ml = ml_k
                        rows_k.append((rk.ids, rk.probs, float(rk.mass)))
                    lams_k = resolve_joint_mixer_lambdas(
                        self.mixer,
                        ens_act,
                        ens_max_p,
                        self._prev_base_nll[s],
                        ens_ml,
                        expected_n_experts=K,
                    )
                    self._cached_mix_row[s] = _mix_multi_row_f32(p_b, rows_k, self.bg_probs, lams_k)

        out = np.empty((B, self.vocab_size), dtype=np.float32)
        for j, s in enumerate(act.tolist()):
            row_m = self._cached_mix_row[s]
            assert row_m is not None
            out[j] = row_m
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        act = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        if len(act) != len(toks):
            raise ValueError(f"active_idx len {len(act)} != tokens len {len(toks)}")
        if len(act) == 0:
            return

        # Idempotency & desync guard: fetch base row before advancing base state
        # whenever step_observe_batch is called on a slot without a cached step_predict_batch row.
        missing_slots: list[int] = []
        seen_miss: set[int] = set()
        for s in act.tolist():
            if s < 0 or s >= self._batch_size:
                raise IndexError(f"active slot {s} out of range [0, {self._batch_size})")
            if self._cached_base_row[s] is None and s not in seen_miss:
                missing_slots.append(s)
                seen_miss.add(s)

        if missing_slots:
            miss_arr = np.array(missing_slots, dtype=np.int32)
            p_base_miss = np.asarray(self.base.step_predict_batch(miss_arr), dtype=np.float32)
            for k, s in enumerate(missing_slots):
                self._cached_base_row[s] = np.ascontiguousarray(p_base_miss[k], dtype=np.float32)

        for j, s in enumerate(act.tolist()):
            tok_t = int(toks[j])
            p_b = self._cached_base_row[s]
            if p_b is None:
                raise ValueError(f"Duplicate slot {s} in single step_observe_batch call")
            self._prev_base_nll[s] = -math.log(max(float(p_b[tok_t]), PREV_BASE_NLL_FLOOR))
            self._cached_base_row[s] = None
            self._cached_mix_row[s] = None

        self.base.step_observe_batch(act, toks)
        if self._is_joint:
            for j, s in enumerate(act.tolist()):
                tok_t = int(toks[j])
                for ki, comp in enumerate(self._joint_experts):
                    comp.step_observe(self._states[s][ki], tok_t)
        else:
            assert isinstance(self.expert, ResidualExpert)
            for j, s in enumerate(act.tolist()):
                self.expert.step_observe(self._states[s], int(toks[j]))


class UnigramCacheBasePredictor:
    """Lightweight `tier="tier0"` CPU `fp64` unigram + exponential recency cache base predictor.

    Used for `64m` combined-RT certification (where `s6b_a_weights.npz` is fail-closed refused
    because it belongs strictly to `500m` BPE) and fast deterministic tests.
    """

    def __init__(
        self,
        bg_probs: np.ndarray,
        *,
        alpha_cache: float = 0.15,
        decay: float = 0.99,
        name: str = "unigram_cache_base",
    ) -> None:
        self.bg_probs = validate_bg_probs(bg_probs)
        self.vocab_size = int(len(self.bg_probs))
        self.alpha_cache = float(alpha_cache)
        self.decay = float(decay)
        if not (0.0 <= self.alpha_cache <= 1.0):
            raise ValueError(f"alpha_cache must be in [0, 1], got {alpha_cache}")
        if not (0.0 < self.decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.name = str(name)
        self.tier = "tier0"
        self.device = "cpu"
        self.exact_batch_stream_cdf = True
        self._states: list[tuple[dict[int, float], float]] = []

    def fit(
        self,
        train_docs: list[np.ndarray],
        dev_docs: list[np.ndarray],
        vocab_size: int,
    ) -> None:
        if int(vocab_size) != self.vocab_size:
            raise ValueError(f"vocab_size={vocab_size} != bg_probs len {self.vocab_size}")

    def _row_from_state(self, counts: dict[int, float], z_tot: float) -> np.ndarray:
        if z_tot <= 0.0 or self.alpha_cache <= 0.0:
            return self.bg_probs.astype(np.float32)
        scale_bg = 1.0 - self.alpha_cache
        out = scale_bg * self.bg_probs
        inv_z = self.alpha_cache / z_tot
        for tok_id in sorted(counts.keys()):
            out[tok_id] += counts[tok_id] * inv_z
        return out.astype(np.float32)

    def _observe_state(self, counts: dict[int, float], z_tot: float, tok_id: int) -> float:
        d = self.decay
        for k in list(counts.keys()):
            nv = counts[k] * d
            if nv < 1e-15:
                del counts[k]
            else:
                counts[k] = nv
        z_tot = z_tot * d + 1.0
        counts[tok_id] = counts.get(tok_id, 0.0) + 1.0
        return z_tot

    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
        T = len(toks)
        out = np.empty((T, self.vocab_size), dtype=np.float32)
        counts: dict[int, float] = {}
        z_tot = 0.0
        for t in range(T):
            out[t] = self._row_from_state(counts, z_tot)
            z_tot = self._observe_state(counts, z_tot, int(toks[t]))
        return out

    def reset_batch(self, batch_size: int) -> None:
        self._states = [({}, 0.0) for _ in range(int(batch_size))]

    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        act = np.asarray(active_idx, dtype=np.int32)
        out = np.empty((len(act), self.vocab_size), dtype=np.float32)
        for j, s in enumerate(act.tolist()):
            counts, z_tot = self._states[s]
            out[j] = self._row_from_state(counts, z_tot)
        return out

    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        act = np.asarray(active_idx, dtype=np.int32)
        toks = np.asarray(tokens, dtype=np.int32)
        for j, s in enumerate(act.tolist()):
            counts, z_tot = self._states[s]
            z_tot = self._observe_state(counts, z_tot, int(toks[j]))
            self._states[s] = (counts, z_tot)


# ---------------------------------------------------------------------------
# §3.2 #1 Hardened Static AST & Sandbox Firewall
# ---------------------------------------------------------------------------

_BANNED_IMPORT_ROOTS: frozenset[str] = frozenset({
    # Neural / autograd frameworks
    "keras", "tensorflow", "tf", "jax", "flax", "optax", "haiku", "equinox",
    "mxnet", "paddle", "theano", "chainer", "lasagne", "pytorch_lightning",
    "lightning", "transformers", "timm", "diffusers", "accelerate", "peft",
    "bitsandbytes", "onnx", "onnxruntime",
    # System / OS / I/O / filesystem / network / dynamic loading / serialization
    "importlib", "builtins", "os", "posix", "nt", "sys", "io", "_io",
    "pathlib", "tempfile", "glob", "fnmatch", "subprocess", "multiprocessing",
    "concurrent", "threading", "socket", "ssl", "urllib", "requests", "httpx",
    "aiohttp", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc", "shutil",
    "ctypes", "cffi", "pickle", "_pickle", "shelve", "marshal", "dill",
    "cloudpickle", "joblib", "sqlite3", "inspect", "gc", "signal", "resource",
    "fcntl", "pty", "tty", "mmap", "codecs", "webbrowser", "code", "codeop",
    "compileall", "runpy", "pkgutil", "zipimport", "site", "sysconfig",
    "platform", "getpass", "pwd", "grp", "winreg", "msvcrt", "winsound",
    "venv", "ensurepip", "pip", "distutils", "setuptools", "tarfile",
    "zipfile", "gzip", "bz2", "lzma", "logging", "linecache", "tokenize",
    "traceback", "pdb", "bdb", "faulthandler",
})

_BANNED_IMPORT_PREFIXES: tuple[str, ...] = (
    "torch.nn",
    "torch.autograd",
    "torch.optim",
    "torch.fx",
    "torch.jit",
    "torch.compile",
    "torch.cuda",
    "torch.distributed",
    "sklearn.neural_network",
)

_BANNED_IDENTIFIERS: frozenset[str] = frozenset({
    # Neural / autograd / nondeterministic scatter & topk
    "autograd", "optim", "backward", "requires_grad", "requires_grad_",
    "index_add_", "index_add", "scatter_add_", "scatter_add",
    "index_put_", "index_put", "argpartition",
    "MLPClassifier", "MLPRegressor", "BernoulliRBM",
    "AdamW", "RMSprop",
    # Exec / reflection / file I/O / dynamic code
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "dir",
    "getattr", "setattr", "delattr", "hasattr", "memoryview",
    # Dunder / frame / reflection escapes
    "__subclasses__", "__globals__", "__builtins__", "__class__",
    "__bases__", "__base__", "__mro__", "__dict__", "__code__",
    "__closure__", "__loader__", "__spec__", "__getattribute__",
    "__setattr__", "__delattr__", "__reduce__", "__reduce_ex__",
    "__getstate__", "__setstate__", "__init_subclass__", "__prepare__",
    "__metaclass__", "__wrapped__", "__func__", "__self__",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "gi_frame", "cr_frame", "ag_frame", "tb_frame",
})

_BANNED_ATTRIBUTES: frozenset[str] = _BANNED_IDENTIFIERS | frozenset({
    "nn", "Module", "Parameter", "Sequential", "topk", "SGD", "Adam",
    # NumPy / SciPy / file / process I/O escapes on attributes (unconditional, defeats aliasing)
    "load", "save", "load_npz", "save_npz", "mmread", "mmwrite",
    "DataSource", "recfromtxt", "recfromcsv", "mafromtxt", "ndfromtxt", "fromregex",
    "fromfile", "tofile", "memmap", "loadtxt", "savetxt", "genfromtxt",
    "savez", "savez_compressed", "read_bytes", "write_bytes",
    "read_text", "write_text", "popen", "system", "unlink", "rmdir",
    "mkdir", "rename", "replace", "chmod", "chown", "symlink",
})

_BANNED_SPLIT_TOKENS: tuple[str, ...] = (
    "wiki.valid",
    "wiki.test",
    "validation",
    "enwik8",
    "traintest",
    "trainvalid",
    "shakespeare",
    "strict_confirm",
    "confirm_promotion",
    "test-00000",
    "validation-00000",
)

_BANNED_SPLIT_RE = re.compile(
    "|".join(re.escape(tok) for tok in _BANNED_SPLIT_TOKENS),
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ASTAuditResult:
    passed: bool
    violations: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.passed

    @property
    def reason(self) -> str:
        return "; ".join(self.violations)


def _fold_const_str(node: ast.AST) -> str | None:
    """Fold simple constant string/bytes expressions (`'wiki.' + 'valid'`, f-strings) for firewall checks."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin1", errors="ignore")
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str(node.left)
        right = _fold_const_str(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                sub = _fold_const_str(val.value)
                if sub is not None:
                    parts.append(sub)
        return "".join(parts) if parts else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join":
        sep = _fold_const_str(node.func.value)
        if sep is not None and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            items: list[str] = []
            for elt in node.args[0].elts:
                s = _fold_const_str(elt)
                if s is None:
                    return None
                items.append(s)
            return sep.join(items)
    return None


def _check_banned_module_name(mod_name: str) -> str | None:
    if not mod_name:
        return None
    root = mod_name.split(".")[0]
    if root in _BANNED_IMPORT_ROOTS:
        return f"banned module import '{mod_name}'"
    for pref in _BANNED_IMPORT_PREFIXES:
        if mod_name == pref or mod_name.startswith(pref + "."):
            return f"banned neural/autograd module import '{mod_name}'"
    return None


def audit_source_ast(code: str) -> ASTAuditResult:
    """Hardened static AST & firewall audit for candidate/diagnostic Python source."""
    if not isinstance(code, str) or not code.strip():
        return ASTAuditResult(passed=False, violations=("empty source code",))

    violations: list[str] = []

    # 1. Raw source firewall scan (catches comments, identifiers, docstrings, split filenames).
    for m in _BANNED_SPLIT_RE.finditer(code):
        violations.append(f"forbidden split/firewall token {m.group(0)!r} in source")
        break

    # 2. Parse AST.
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        violations.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
        return ASTAuditResult(passed=False, violations=tuple(violations))

    # 3. Walk AST checking imports, attributes, calls, names, and folded string constants.
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                err = _check_banned_module_name(alias.name)
                if err:
                    violations.append(f"line {lineno}: {err}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            err = _check_banned_module_name(mod)
            if err:
                violations.append(f"line {lineno}: {err}")
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                err2 = _check_banned_module_name(full)
                if err2:
                    violations.append(f"line {lineno}: {err2}")
                if alias.name in _BANNED_ATTRIBUTES or alias.name == "*":
                    if alias.name == "*":
                        violations.append(f"line {lineno}: wildcard import 'from {mod} import *' forbidden")
                    else:
                        violations.append(f"line {lineno}: banned imported symbol '{alias.name}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_ATTRIBUTES:
                violations.append(f"line {lineno}: banned attribute '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in _BANNED_IDENTIFIERS:
                violations.append(f"line {lineno}: banned identifier '{node.id}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name == "type" and len(node.args) != 1:
                    violations.append(f"line {lineno}: 3-arg dynamic type(...) creation forbidden")
                elif fn_name in ("nn", "topk", "SGD", "Adam"):
                    violations.append(f"line {lineno}: banned call '{fn_name}(...)'")

        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
            folded = _fold_const_str(node)
            if folded:
                m = _BANNED_SPLIT_RE.search(folded)
                if m:
                    violations.append(f"line {lineno}: forbidden split literal {m.group(0)!r}")
                # Catch dynamic dunder / reflection string probes passed to helper functions
                if any(
                    tok in folded
                    for tok in (
                        "__subclasses__",
                        "__globals__",
                        "__builtins__",
                        "__import__",
                        "__bases__",
                        "__mro__",
                    )
                ):
                    violations.append(f"line {lineno}: banned reflection string literal {folded!r}")

    # Deduplicate preserving order
    dedup = tuple(dict.fromkeys(violations))
    return ASTAuditResult(passed=(len(dedup) == 0), violations=dedup)


def assert_source_ast_clean(code: str) -> None:
    """Raise `ComplianceViolationError` if `audit_source_ast(code)` reports any violation."""
    res = audit_source_ast(code)
    if not res.passed:
        raise ComplianceViolationError(f"AST firewall violation: {res.reason}")


# ---------------------------------------------------------------------------
# §3.2 Stage-0 Fail-Closed Validation Probe (`build_stage0_validation_probe`)
# ---------------------------------------------------------------------------


def _verify_targeted_causality(
    predictor: Predictor,
    doc_tokens: np.ndarray,
    vocab_size: int,
    *,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Check targeted suffix-perturbation boundaries `k in {0, 1, 2, T//2, T-1}` with `0.0` tol."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    T = len(toks)
    if T == 0:
        raise ValueError("Cannot verify causality on empty doc")
    orig = np.asarray(predictor.predict_doc_probs(toks), dtype=np.float32)
    if orig.shape != (T, vocab_size):
        raise CausalityError(f"predict_doc_probs shape {orig.shape} != ({T}, {vocab_size})")

    rng = np.random.default_rng(seed)
    targets = sorted({k for k in (0, 1, 2, T // 2, T - 1) if 0 <= k < T})
    for k in targets:
        mut = toks.copy()
        suffix = rng.integers(0, vocab_size, size=T - k, dtype=np.int32)
        if vocab_size > 1 and suffix[0] == toks[k]:
            suffix[0] = (int(toks[k]) + 1) % vocab_size
        mut[k:] = suffix
        pred_mut = np.asarray(predictor.predict_doc_probs(mut), dtype=np.float32)
        if not np.array_equal(orig[: k + 1], pred_mut[: k + 1]):
            diffs = np.abs(orig[: k + 1].astype(np.float64) - pred_mut[: k + 1].astype(np.float64))
            bad_row = int(np.nonzero(diffs.max(axis=1) > 0.0)[0][0])
            raise CausalityError(
                f"Targeted causality leak at k={k}: row {bad_row} changed "
                f"(max_abs_diff={float(diffs[bad_row].max()):.3e})"
            )
    return {"passed": True, "targeted_k": targets, "doc_len": T}


def _verify_streaming_idempotency(
    predictor: Predictor,
    doc_tokens: np.ndarray,
    *,
    max_steps: int = 16,
) -> None:
    """Assert repeated `step_predict_batch` is bit-identical and `step_observe_batch` without
    prior `step_predict_batch` stays bit-identical to normal stepping."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    L = min(len(toks), int(max_steps))
    if L <= 1:
        return
    idx0 = np.array([0], dtype=np.int32)

    # Path A: normal step_predict + duplicate step_predict + step_observe
    predictor.reset_batch(1)
    rows_a: list[np.ndarray] = []
    for t in range(L):
        p1 = np.asarray(predictor.step_predict_batch(idx0)[0], dtype=np.float32).copy()
        p2 = np.asarray(predictor.step_predict_batch(idx0)[0], dtype=np.float32).copy()
        if not np.array_equal(p1, p2):
            diff = float(np.max(np.abs(p1.astype(np.float64) - p2.astype(np.float64))))
            raise AssertionError(f"Non-idempotent step_predict_batch at t={t}: max_abs_diff={diff:.3e}")
        rows_a.append(p1)
        predictor.step_observe_batch(idx0, np.array([toks[t]], dtype=np.int32))

    # Path B: skip step_predict on even steps (observe directly), predict on odd steps
    predictor.reset_batch(1)
    for t in range(L):
        if t % 2 == 1:
            pb = np.asarray(predictor.step_predict_batch(idx0)[0], dtype=np.float32)
            if not np.array_equal(rows_a[t], pb):
                diff = float(np.max(np.abs(rows_a[t].astype(np.float64) - pb.astype(np.float64))))
                raise AssertionError(
                    f"Streaming observe-without-predict desync at t={t}: max_abs_diff={diff:.3e}"
                )
        predictor.step_observe_batch(idx0, np.array([toks[t]], dtype=np.int32))


def _default_resolve_expert(candidate: Any, _state: ProbeState) -> tuple[ResidualExpert, str | None]:
    if isinstance(candidate, ResidualExpert):
        return candidate, None
    if isinstance(candidate, tuple) and len(candidate) == 2 and isinstance(candidate[0], ResidualExpert):
        code = candidate[1]
        if code is not None and not isinstance(code, str):
            raise ComplianceViolationError(f"Expected source code str or None, got {type(code).__name__}")
        return candidate[0], code
    if isinstance(candidate, Mapping) and "expert" in candidate:
        exp = candidate["expert"]
        if not isinstance(exp, ResidualExpert):
            raise ComplianceViolationError(f"candidate['expert'] does not implement ResidualExpert")
        code = candidate.get("source_code", candidate.get("code"))
        return exp, (str(code) if code is not None else None)
    raise ComplianceViolationError(
        f"Cannot resolve ResidualExpert from candidate of type {type(candidate).__name__}; "
        "pass resolve_expert=... to build_stage0_validation_probe"
    )


def build_stage0_validation_probe(
    *,
    bg_probs: np.ndarray,
    bpe: ByteBPE,
    cal_docs: Sequence[np.ndarray],
    cal_raw_docs: Sequence[bytes] | None = None,
    resolve_expert: Callable[[Any, ProbeState], tuple[ResidualExpert, str | None]] | None = None,
    max_rt_tokens: int = 512,
    max_rt_docs: int = 2,
    k_max: int = MAX_SPARSE_ROW_NNZ,
    causality_probes: int = 16,
    causality_seed: int = 20261201,
    cost_prior: float = 0.25,
    name: str = "stage0_guard",
) -> Probe:
    """Build Stage-0 fail-closed validation `Probe` (`is_validation=True`, `gate_only=True`).

    Contract ( B4 + §3.2):
    - On PASS: returns `ProbeOutput(values={name: 1.0}, failed=False, invalid=False, ...)`.
    - On ANY FAIL: returns `ProbeOutput(values={name: 0.0}, failed=True, invalid=True, fail_reason=...)`.
    - Runs 5 mandatory checks strictly on `<= max_rt_tokens` (`512`) slices from `cal_docs`
      (`strict_cal`, NEVER `strict_confirm`):
      1. Hardened static AST & firewall check (when candidate carries source code).
      2. Sparse normalization & `K_max <= 128` contract (doc + streaming rows).
      3. Randomized + targeted `{0, 1, 2, T//2, T-1}` suffix-perturbation causality (`0.0`).
      4. Exact `0.0` ULP batch == stream parity (`B=1`, uneven `B=2`, streaming idempotency).
      5. Bit-exact arithmetic coding round-trip (`certify_round_trip` `RT=PASS`, `probe_max_abs_diff==0.0`).
    """
    if Probe is None or ProbeOutput is None:
        raise ImportError("Optional package `epistemicevolution` is required; install with `pip install -e '.[epistemic]'`.")

    V = int(bpe.vocab_size)
    bg_f64 = validate_bg_probs(bg_probs, vocab_size=V)
    if len(cal_docs) == 0:
        raise ValueError("cal_docs must contain at least 1 calibration document (from strict_cal)")

    # Prepare deterministic bounded slices from strict_cal (<= max_rt_tokens each).
    rt_docs: list[np.ndarray] = []
    rt_raws: list[bytes] = []
    for i, doc in enumerate(cal_docs):
        if len(rt_docs) >= int(max_rt_docs):
            break
        arr = np.ascontiguousarray(doc, dtype=np.int32)
        if len(arr) == 0:
            continue
        sl = arr[: int(max_rt_tokens)] if int(max_rt_tokens) > 0 else arr
        raw_sl = bpe.decode(sl)
        if cal_raw_docs is not None and i < len(cal_raw_docs):
            full_raw = bytes(cal_raw_docs[i])
            if not full_raw.startswith(raw_sl):
                raise ValueError(
                    f"cal_raw_docs[{i}] does not match bpe.decode(cal_docs[{i}][:{len(sl)}])"
                )
        rt_docs.append(sl)
        rt_raws.append(raw_sl)
    if not rt_docs:
        raise ValueError("No non-empty calibration documents available in cal_docs")

    resolver = resolve_expert if resolve_expert is not None else _default_resolve_expert

    def _run_stage0(candidate: Any, state: ProbeState) -> ProbeOutput:
        t0 = time.perf_counter()
        try:
            # Pre-check raw source code if candidate itself is Python source (before resolver runs it).
            if isinstance(candidate, str) and resolver is _default_resolve_expert:
                assert_source_ast_clean(candidate)

            expert, source_code = resolver(candidate, state)
            if not isinstance(expert, ResidualExpert):
                raise ComplianceViolationError(
                    f"Resolved object {type(expert).__name__} does not implement ResidualExpert protocol"
                )

            # Check 1: Hardened Static AST & Firewall
            if source_code is not None:
                assert_source_ast_clean(source_code)

            # Check 2: Sparse Normalization & K_max <= 128 Contract (doc + stream rows)
            max_nnz_seen = 0
            for idx_d, d in enumerate(rt_docs):
                sp_doc = expert.predict_doc_dist(d, bg_f64)
                stats = validate_sparse_prob_doc(
                    sp_doc,
                    V,
                    n_tokens=len(d),
                    k_max=int(k_max),
                    norm_tol=NORM_TOL,
                )
                if stats["max_nnz"] > max_nnz_seen:
                    max_nnz_seen = int(stats["max_nnz"])

                # Validate streaming SparseProbRow contract & feat_match_len parity on first min(32, len(d)) tokens
                st = expert.new_stream_state()
                for t in range(min(32, len(d))):
                    row = expert.step_predict(st, bg_f64)
                    validate_sparse_prob_row(
                        row,
                        V,
                        k_max=int(k_max),
                        norm_tol=NORM_TOL,
                        row_label=f"doc[{idx_d}].stream[{t}]",
                    )
                    doc_ml = int(sp_doc.feat_match_len[t]) if sp_doc.feat_match_len is not None else 0
                    row_ml = int(getattr(row, "feat_match_len", 0))
                    if row_ml != doc_ml:
                        raise ComplianceViolationError(
                            f"doc[{idx_d}].stream[{t}]: feat_match_len mismatch (stream={row_ml} != doc={doc_ml})"
                        )
                    expert.step_observe(st, int(d[t]))

            pred = ResidualExpertPredictor(
                expert,
                bg_f64,
                name=expert.name,
                tier="tier1",
                k_max=int(k_max),
                validate_rows=False,
            )

            # Check 3: Randomized + targeted {0, 1, 2, T//2, T-1} Causality (0.0 exact)
            verify_causality(
                pred,
                rt_docs[0],
                vocab_size=V,
                n_probes=int(causality_probes),
                seed=int(causality_seed),
                max_doc_len=int(max_rt_tokens),
            )
            _verify_targeted_causality(pred, rt_docs[0], V, seed=int(causality_seed) + 17)

            # Check 4: Exact 0.0 ULP Batch == Stream Parity + Uneven B=2 + Idempotency
            bs = verify_batch_stream_equiv(
                pred,
                rt_docs[0],
                atol=0.0,
                strict_cdf=True,
                max_doc_len=int(max_rt_tokens),
            )
            if float(bs["max_abs_diff"]) != 0.0 or float(bs["slot_isolation_diff"]) != 0.0:
                raise ComplianceViolationError(
                    f"Non-zero batch/stream diff: max_abs_diff={bs['max_abs_diff']:.3e}, "
                    f"slot_isolation_diff={bs['slot_isolation_diff']:.3e}"
                )
            _verify_streaming_idempotency(pred, rt_docs[0], max_steps=min(16, len(rt_docs[0])))

            # Check 5: Standalone Arithmetic Coding Round-Trip (RT=PASS, 0.0 ULP)
            cert = certify_round_trip(
                rt_docs,
                rt_raws,
                pred,
                bpe,
                verify_probe_docs=len(rt_docs),
                probe_atol=0.0,
                strict_probe_cdf=True,
            )
            if not cert.passed or float(cert.probe_max_abs_diff) != 0.0:
                raise CertificationError(
                    f"Standalone RT failed: passed={cert.passed}, "
                    f"probe_max_abs_diff={cert.probe_max_abs_diff:.3e}"
                )

            elapsed = max(time.perf_counter() - t0, 1e-6)
            state.scratch["expert"] = expert
            state.scratch["stage0_cert"] = {
                "passed": True,
                "archive_sha256": cert.archive_sha256,
                "nats_per_byte": float(cert.nats_per_byte),
                "cdf_nats_per_byte": float(cert.cdf_nats_per_byte),
                "probe_max_abs_diff": float(cert.probe_max_abs_diff),
                "max_nnz": int(max_nnz_seen),
                "n_docs": len(rt_docs),
                "total_tokens": int(cert.total_tokens),
            }
            return ProbeOutput(
                values={name: 1.0},
                cost=elapsed,
                failed=False,
                invalid=False,
                meta={
                    "stage0_passed": True,
                    "stage0_rt_archive_sha256": cert.archive_sha256,
                    "stage0_rt_nats_per_byte": float(cert.nats_per_byte),
                    "stage0_rt_probe_max_abs_diff": float(cert.probe_max_abs_diff),
                    "stage0_max_nnz": int(max_nnz_seen),
                },
            )
        except Exception as exc:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            reason = f"{type(exc).__name__}: {exc}"
            return ProbeOutput(
                values={name: 0.0},
                cost=elapsed,
                failed=True,
                invalid=True,
                fail_reason=reason,
                meta={
                    "stage0_passed": False,
                    "stage0_error": reason,
                },
            )

    return Probe(
        name=name,
        fn=_run_stage0,
        cost_prior=float(cost_prior),
        depends_on=(),
        is_target=False,
        shard_weight=None,
        hard_min=0.5,
        is_validation=True,
        gate_only=True,
        description=(
            "Stage-0 fail-closed AST firewall, sparse-norm (K<=128, <1e-12), "
            "causality (0.0), 0.0-ULP stream parity, and standalone RT=PASS gate."
        ),
    )


# ---------------------------------------------------------------------------
# §3.2 Promotion-Time Combined Certification (`verify_combined_promotion_cert`)
# ---------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    """Compute exact SHA-256 hex digest of a file (enforcing `eval-split isolation` training-path guard)."""
    p = assert_training_path_only(path)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_bpe_sha256_for_s6b_a(
    bpe_path_or_sha: str | Path,
    *,
    expected_sha256: str = BPE_500M_SHA256,
) -> str:
    """Fail-closed verify `bpe_sha256 == eeb513e7...` before loading `s6b_a_weights.npz`."""
    s = str(bpe_path_or_sha).strip()
    if len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s):
        actual = s.lower()
    else:
        p = assert_training_path_only(bpe_path_or_sha)
        if not p.is_file():
            raise FileNotFoundError(f"BPE file not found: {p}")
        actual = file_sha256(p)
    if actual != expected_sha256.lower():
        raise ComplianceViolationError(
            f"BPE SHA-256 mismatch for s6b_a_weights.npz: got {actual}, "
            f"expected 500m BPE {expected_sha256} (fail-closed B2)"
        )
    return actual


def load_s6b_a_predictor(
    bpe: ByteBPE,
    bpe_path_or_sha: str | Path,
    *,
    weights_path: str | Path = DEFAULT_S6B_A_WEIGHTS_PATH,
    fit_idf_tok: np.ndarray | None = None,
    fit_tok_counts: np.ndarray | None = None,
    fit_docs: Sequence[np.ndarray] | None = None,
    expected_bpe_sha256: str = BPE_500M_SHA256,
    device: str = "cpu",
    name: str = "s6b_a_acbl_v2_stand",
) -> tuple[ACBLv2ScalePredictor, str, str]:
    """Fail-closed load Run 13b `s6b_a_weights.npz` on CPU for promotion-time combined RT=PASS.

    Requires BOTH:
    1. Exact `bpe_sha256 == eeb513e7...` (`500m` BPE), AND
    2. Either precomputed `(fit_idf_tok, fit_tok_counts)` from `500m` `FitArtifactPack` OR
       `fit_docs` from `wt103_v2_500m.fit` (so `VocabSyntaxTablesV2` `idf_tok` & `is_freq_10k`
       match Run 13b's `s6b_a` `.f32` dump to `< 2e-4` nats/B).

    Returns `(predictor, bpe_sha256, weights_sha256)`.
    """
    bpe_sha = verify_bpe_sha256_for_s6b_a(bpe_path_or_sha, expected_sha256=expected_bpe_sha256)
    wp = assert_training_path_only(weights_path)
    if not wp.is_file():
        raise FileNotFoundError(f"s6b_a weights not found: {wp}")

    has_precomp = (fit_idf_tok is not None) and (fit_tok_counts is not None)
    if not has_precomp and fit_docs is None:
        raise ValueError(
            "load_s6b_a_predictor requires either (fit_idf_tok, fit_tok_counts) or fit_docs "
            "from wt103_v2_500m.fit so VocabSyntaxTablesV2 matches s6b_a.f32"
        )

    weights_sha = file_sha256(wp)
    cfg = ACBLv2ScaleConfig.full(device=device)
    model = ACBLv2ScalePredictor(cfg, name=name)
    load_fit = [] if has_precomp else list(fit_docs)  # type: ignore[arg-type]
    ok = model.load_weights(wp, load_fit, bpe.vocab)
    if not ok:
        raise ComplianceViolationError(f"ACBLv2ScalePredictor.load_weights failed for {wp}")

    if has_precomp:
        V = int(bpe.vocab_size)
        idf_arr = np.asarray(fit_idf_tok, dtype=np.float64)
        tc_arr = np.asarray(fit_tok_counts, dtype=np.int64)
        if len(idf_arr) < V or len(tc_arr) != V:
            raise ValueError(
                f"Precomputed fit stats shape mismatch: idf={idf_arr.shape}, tok_counts={tc_arr.shape}, V={V}"
            )
        model.tables.idf_tok[:V] = idf_arr[:V]
        model.tables.tok_counts[:] = tc_arr
        model.tables.is_freq_10k[:V] = (tc_arr >= 10_000).astype(np.float64)

    return model, bpe_sha, weights_sha


def _recover_slice_token_nlls_from_f32(
    f32_arr: np.ndarray,
    doc_tokens: np.ndarray,
    token_byte_lens: np.ndarray,
    doc_byte_offset: int,
) -> np.ndarray:
    """Recover exact `float64` per-token NLLs for a prefix slice from a flat per-byte `.f32` dump."""
    toks = np.ascontiguousarray(doc_tokens, dtype=np.int32)
    lens = token_byte_lens[toks]
    n_bytes = int(lens.sum())
    b0 = int(doc_byte_offset)
    b1 = b0 + n_bytes
    if b0 < 0 or b1 > len(f32_arr):
        raise ValueError(
            f"Slice byte range [{b0}, {b1}) out of bounds for f32 dump of len {len(f32_arr)}"
        )
    sub = f32_arr[b0:b1].astype(np.float64)
    out = np.empty(len(toks), dtype=np.float64)
    pos = 0
    for t in range(len(toks)):
        L = int(lens[t])
        out[t] = float(sub[pos : pos + L].sum())
        pos += L
    return out


def compute_analytical_mix_nats_per_byte(
    docs: Sequence[np.ndarray],
    raw_docs: Sequence[bytes],
    base_doc_token_nlls: Sequence[np.ndarray],
    expert: ResidualExpert | Sequence[ResidualExpert],
    bg_probs: np.ndarray,
    mixer: BinnedResidualMixerSpec | JointSimplexMixerSpec | Mapping[str, Any] | float,
) -> float:
    """Compute exact analytical `fp64` mixture nats/B from base token NLLs (`.f32`) + sparse expert(s).

    Supports BOTH single-expert (`BinnedResidualMixerSpec`, `B in {1, 4, 8, 12}`) and joint
    multi-specialist simplex (`JointSimplexMixerSpec`, `K in 1..4`, unpacking `.components` or
    `Sequence[ResidualExpert]`).
    """
    bg_f64 = validate_bg_probs(bg_probs)
    joint = is_joint_simplex_mixer(mixer)
    joint_experts = unpack_joint_experts(expert) if joint else ()
    if joint:
        exp_k = (
            int(mixer["n_experts"])
            if isinstance(mixer, Mapping)
            else int(getattr(mixer, "n_experts", len(joint_experts)))
        )
        if len(joint_experts) != exp_k:
            raise ComplianceViolationError(
                f"JointSimplexMixerSpec expects n_experts={exp_k}, got {len(joint_experts)} experts"
            )
    elif not isinstance(expert, ResidualExpert):
        raise ComplianceViolationError(
            f"Single-expert analytical mixture requires ResidualExpert, got {type(expert).__name__}"
        )

    total_nats = 0.0
    total_bytes = 0
    for toks, raw, base_nll in zip(docs, raw_docs, base_doc_token_nlls):
        t_arr = np.ascontiguousarray(toks, dtype=np.int32)
        n_arr = np.ascontiguousarray(base_nll, dtype=np.float64)
        if len(t_arr) != len(n_arr):
            raise ValueError(f"doc_tokens len {len(t_arr)} != base_nll len {len(n_arr)}")
        p_base = np.exp(-n_arr)
        prev_nll = 0.0
        if not joint:
            assert isinstance(expert, ResidualExpert)
            sp_doc = expert.predict_doc_dist(t_arr, bg_f64)
            p_exp = eval_sparse_target_probs_f64(t_arr, sp_doc, bg_f64)
            fml = sp_doc.feat_match_len
            for t in range(len(t_arr)):
                ml_t = int(fml[t]) if fml is not None else 0
                lam = resolve_mixer_lambda(
                    mixer,
                    int(sp_doc.feat_active[t]),
                    float(sp_doc.feat_max_p[t]),
                    prev_nll,
                    ml_t,
                )
                p_mix = (1.0 - lam) * float(p_base[t]) + lam * float(p_exp[t])
                total_nats += -math.log(max(p_mix, PREV_BASE_NLL_FLOOR))
                prev_nll = float(n_arr[t])
        else:
            K = len(joint_experts)
            sp_docs = [comp.predict_doc_dist(t_arr, bg_f64) for comp in joint_experts]
            p_exps = [eval_sparse_target_probs_f64(t_arr, sd, bg_f64) for sd in sp_docs]
            for t in range(len(t_arr)):
                ens_act = 0
                ens_max_p = 0.0
                ens_ml = 0
                for sd in sp_docs:
                    if int(sd.feat_active[t]) > 0:
                        ens_act = 1
                    fm = float(sd.feat_max_p[t])
                    if fm > ens_max_p:
                        ens_max_p = fm
                    if sd.feat_match_len is not None:
                        ml_k = int(sd.feat_match_len[t])
                        if ml_k > ens_ml:
                            ens_ml = ml_k
                lams_k = resolve_joint_mixer_lambdas(
                    mixer, ens_act, ens_max_p, prev_nll, ens_ml, expected_n_experts=K
                )
                rem_base = max(0.0, 1.0 - sum(lams_k))
                p_mix = rem_base * float(p_base[t])
                for ki, lk in enumerate(lams_k):
                    if lk > 0.0:
                        p_mix += lk * float(p_exps[ki][t])
                total_nats += -math.log(max(p_mix, PREV_BASE_NLL_FLOOR))
                prev_nll = float(n_arr[t])
        total_bytes += len(raw)
    if total_bytes <= 0:
        raise ValueError("total_bytes must be > 0")
    return float(total_nats / float(total_bytes))


@dataclass(frozen=True)
class CombinedPromotionCert:
    passed: bool
    base_split: str
    cert_level: str
    bpe_sha256: str
    s6b_a_combined_checked: bool
    s6b_a_weights_sha256: str | None
    standalone_passed_rt: bool
    standalone_probe_max_abs_diff: float
    standalone_archive_sha256: str
    combined_passed_rt: bool
    combined_passed_causality: bool
    combined_passed_stream_equiv: bool
    combined_probe_max_abs_diff: float
    combined_archive_sha256: str
    analytical_nats_per_byte: float
    live_cdf_nats_per_byte: float
    f32_vs_cdf_diff: float
    f32_vs_cdf_max_tol: float
    n_docs: int
    total_tokens: int
    total_bytes: int
    wall_secs: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_combined_promotion_cert(
    expert: ResidualExpert | Sequence[ResidualExpert],
    mixer: BinnedResidualMixerSpec | JointSimplexMixerSpec | Mapping[str, Any] | float,
    bg_probs: np.ndarray,
    bpe: ByteBPE,
    bpe_path_or_sha: str | Path,
    eval_docs: Sequence[np.ndarray],
    eval_raw_docs: Sequence[bytes] | None = None,
    *,
    base_split: str = "500m",
    s6b_a_weights_path: str | Path | None = None,
    s6b_a_f32_path: str | Path | None = None,
    doc_byte_offsets: Sequence[int] | None = None,
    base_doc_token_nlls: Sequence[np.ndarray] | None = None,
    fit_idf_tok: np.ndarray | None = None,
    fit_tok_counts: np.ndarray | None = None,
    fit_docs: Sequence[np.ndarray] | None = None,
    base_predictor: Predictor | None = None,
    max_tokens_per_doc: int = 512,
    causality_probes: int = 16,
    f32_vs_cdf_tol: float = F32_VS_CDF_MAX_DIFF,
    source_code: str | None = None,
) -> CombinedPromotionCert:
    """Promotion-time standalone + combined `RT=PASS` & `.f32`-vs-CDF `< 2e-4` certification (§3.2).

    Supports BOTH single-expert (`BinnedResidualMixerSpec`, `B in {1, 4, 8, 12}`) and joint
    multi-specialist simplex (`JointSimplexMixerSpec`, `K in 1..4`, unpacking `.components` or
    `Sequence[ResidualExpert]`).

    - On `base_split == "500m"`:
      * Fail-closed verifies `bpe_sha256 == eeb513e7...` (`BPE_500M_SHA256`).
      * Loads Run 13b's local `s6b_a_weights.npz` (unless `base_predictor` is already provided).
      * Runs full `evaluate_predictor` on `LinearResidualMixturePredictor(s6b_a, expert, bg_probs, mixer)`
        over the `<= 512`-tok `strict_cal` prefix slices (`RT=PASS`, `causality=PASS`,
        `stream_equiv=PASS`, `probe_max_abs_diff == 0.0`).
      * Asserts `|analytical_nll_mix_from_s6b_a_f32 - full_V_cdf_nats_per_byte| < 2e-4` nats/B!
    - On `base_split == "64m"`:
      * Fail-closed REFUSES `s6b_a_weights.npz` (raises `ComplianceViolationError` if passed!).
      * Runs standalone `RT=PASS` + combined `LinearResidualMixturePredictor` `RT=PASS` against a
        lightweight `64m` unigram/cache base (`UnigramCacheBasePredictor` or caller `base_predictor`)
        and verifies `.f32`-vs-CDF `< 2e-4` against that base's own per-byte `.f32` dump, recording
        `s6b_a_combined_checked=False` and explicit note that `s6b_a` combined-RT is `500m`-only.
    """
    t0 = time.perf_counter()
    split_norm = str(base_split).strip().lower()
    if split_norm not in ("500m", "64m"):
        raise ValueError(f"base_split must be '500m' or '64m', got {base_split!r}")

    if source_code is not None:
        assert_source_ast_clean(source_code)

    V = int(bpe.vocab_size)
    bg_f64 = validate_bg_probs(bg_probs, vocab_size=V)

    if len(eval_docs) == 0:
        raise ValueError("eval_docs must be non-empty (2 <= 512-tok strict_cal slices)")

    joint = is_joint_simplex_mixer(mixer)
    experts_to_validate: tuple[ResidualExpert, ...]
    if joint:
        experts_to_validate = unpack_joint_experts(expert)
        exp_k = (
            int(mixer["n_experts"])
            if isinstance(mixer, Mapping)
            else int(getattr(mixer, "n_experts", len(experts_to_validate)))
        )
        if len(experts_to_validate) != exp_k:
            raise ComplianceViolationError(
                f"JointSimplexMixerSpec expects n_experts={exp_k}, got {len(experts_to_validate)} experts"
            )
    else:
        if not isinstance(expert, ResidualExpert):
            raise ComplianceViolationError(
                f"Single-expert certification requires ResidualExpert, got {type(expert).__name__}"
            )
        experts_to_validate = (expert,)

    # Slice docs cleanly and verify byte decode match + sparse contract on every component.
    docs_sl: list[np.ndarray] = []
    raws_sl: list[bytes] = []
    for i, d in enumerate(eval_docs):
        arr = np.ascontiguousarray(d, dtype=np.int32)
        if len(arr) == 0:
            raise ValueError(f"eval_docs[{i}] is empty")
        sl = arr[: int(max_tokens_per_doc)] if int(max_tokens_per_doc) > 0 else arr
        dec = bpe.decode(sl)
        if eval_raw_docs is not None:
            if not bytes(eval_raw_docs[i]).startswith(dec):
                raise ComplianceViolationError(
                    f"eval_raw_docs[{i}] does not match bpe.decode(eval_docs[{i}][:{len(sl)}])"
                )
        for comp in experts_to_validate:
            validate_sparse_prob_doc(
                comp.predict_doc_dist(sl, bg_f64), V, n_tokens=len(sl), k_max=MAX_SPARSE_ROW_NNZ
            )
        if isinstance(expert, ResidualExpert) and expert not in experts_to_validate:
            validate_sparse_prob_doc(
                expert.predict_doc_dist(sl, bg_f64), V, n_tokens=len(sl), k_max=MAX_SPARSE_ROW_NNZ
            )
        docs_sl.append(sl)
        raws_sl.append(dec)

    # 1. Standalone RT=PASS on every component (and composite wrapper if provided)
    standalone_targets: list[ResidualExpert] = list(experts_to_validate)
    if isinstance(expert, ResidualExpert) and expert not in standalone_targets:
        standalone_targets.append(expert)

    standalone_max_diff = 0.0
    standalone_sha = ""
    for comp in standalone_targets:
        standalone_pred = ResidualExpertPredictor(comp, bg_f64, name=comp.name, tier="tier1")
        st_eval: EvalResult = evaluate_predictor(
            standalone_pred,
            docs_sl,
            raws_sl,
            bpe,
            split_name=f"epistemic_standalone_{split_norm}",
            run_causality=True,
            run_stream_equiv=True,
            causality_probes=int(causality_probes),
            verify_probe_docs=len(docs_sl),
            probe_atol=0.0,
        )
        if (
            not st_eval.passed_round_trip
            or not st_eval.passed_causality
            or not st_eval.passed_stream_equiv
            or float(st_eval.probe_max_abs_diff) != 0.0
        ):
            raise CertificationError(
                f"Standalone certification failed for {comp.name}: rt={st_eval.passed_round_trip}, "
                f"caus={st_eval.passed_causality}, stream={st_eval.passed_stream_equiv}, "
                f"diff={st_eval.probe_max_abs_diff:.3e}"
            )
        standalone_max_diff = max(standalone_max_diff, float(st_eval.probe_max_abs_diff))
        standalone_sha = str(st_eval.archive_sha256)

    # 2. Base predictor & exact .f32 token NLLs for combined certification
    weights_sha: str | None = None
    s6b_a_checked = False
    note = ""
    if split_norm == "500m":
        bpe_sha = verify_bpe_sha256_for_s6b_a(bpe_path_or_sha, expected_sha256=BPE_500M_SHA256)
        wp = Path(s6b_a_weights_path) if s6b_a_weights_path is not None else DEFAULT_S6B_A_WEIGHTS_PATH
        if base_predictor is None:
            base_pred, bpe_sha, weights_sha = load_s6b_a_predictor(
                bpe,
                bpe_sha,
                weights_path=wp,
                fit_idf_tok=fit_idf_tok,
                fit_tok_counts=fit_tok_counts,
                fit_docs=fit_docs,
                device="cpu",
            )
        else:
            base_pred = base_predictor
            if wp.is_file():
                weights_sha = file_sha256(wp)

        if base_doc_token_nlls is not None:
            base_nlls = [
                np.ascontiguousarray(n[: len(d)], dtype=np.float64)
                for n, d in zip(base_doc_token_nlls, docs_sl)
            ]
        else:
            f32_p = assert_training_path_only(
                s6b_a_f32_path if s6b_a_f32_path is not None else DEFAULT_S6B_A_F32_PATH
            )
            if not f32_p.is_file():
                raise FileNotFoundError(f"s6b_a .f32 dump not found: {f32_p}")
            if doc_byte_offsets is None or len(doc_byte_offsets) != len(docs_sl):
                raise ValueError(
                    "500m combined cert requires either base_doc_token_nlls or doc_byte_offsets matching eval_docs"
                )
            f32_arr = np.fromfile(f32_p, dtype="<f4")
            tok_lens = bpe.token_byte_lengths()
            base_nlls = [
                _recover_slice_token_nlls_from_f32(f32_arr, d, tok_lens, int(off))
                for d, off in zip(docs_sl, doc_byte_offsets)
            ]
        s6b_a_checked = True
        cert_level = CERT_LEVEL_LOCAL_COMBINED
        note = "Verified live s6b_a_weights.npz combined RT=PASS + .f32-vs-CDF exactness on 500m BPE."
    else:
        # 64m: fail-closed refuse s6b_a_weights.npz!
        if s6b_a_weights_path is not None:
            raise ComplianceViolationError(
                f"Refusing s6b_a_weights.npz ({s6b_a_weights_path}) on base_split='64m': "
                "s6b_a_weights.npz belongs strictly to 500m BPE (eeb513e7...)"
            )
        s = str(bpe_path_or_sha).strip()
        bpe_sha = s.lower() if (len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)) else file_sha256(bpe_path_or_sha)
        if bpe_sha == BPE_500M_SHA256:
            raise ComplianceViolationError(
                "Received 500m BPE SHA-256 (eeb513e7...) under base_split='64m'; split/BPE mismatch"
            )
        base_pred = (
            base_predictor
            if base_predictor is not None
            else UnigramCacheBasePredictor(bg_f64, name="base_64m_unigram_cache")
        )
        # Certify the 64m lightweight base to produce exact .f32 per-byte losses matching eval_harness.
        base_cert = certify_round_trip(
            docs_sl, raws_sl, base_pred, bpe, verify_probe_docs=len(docs_sl), probe_atol=0.0, strict_probe_cdf=True
        )
        tok_lens = bpe.token_byte_lengths()
        base_f32 = tokens_to_per_byte_losses(docs_sl, base_cert.doc_token_nats, tok_lens)
        offs: list[int] = []
        acc = 0
        for r in raws_sl:
            offs.append(acc)
            acc += len(r)
        base_nlls = [
            _recover_slice_token_nlls_from_f32(base_f32, d, tok_lens, off)
            for d, off in zip(docs_sl, offs)
        ]
        s6b_a_checked = False
        cert_level = CERT_LEVEL_LOCAL_64M
        note = "s6b_a_weights.npz combined-RT is 500m-only; verified combined RT=PASS against lightweight 64m base."

    # 3. Combined LinearResidualMixturePredictor live certification + idempotency
    exp_label = (
        getattr(expert, "name", "expert")
        if isinstance(expert, ResidualExpert)
        else "+".join(c.name for c in experts_to_validate)
    )
    mix_pred = LinearResidualMixturePredictor(
        base_pred,
        expert,
        bg_f64,
        mixer,
        name=f"{getattr(base_pred, 'name', 'base')}_plus_{exp_label}",
        tier="tier1",
    )
    _verify_streaming_idempotency(mix_pred, docs_sl[0], max_steps=min(12, len(docs_sl[0])))

    combined_eval: EvalResult = evaluate_predictor(
        mix_pred,
        docs_sl,
        raws_sl,
        bpe,
        split_name=f"epistemic_combined_{split_norm}",
        run_causality=True,
        run_stream_equiv=True,
        causality_probes=int(causality_probes),
        verify_probe_docs=len(docs_sl),
        probe_atol=0.0,
    )
    if (
        not combined_eval.passed_round_trip
        or not combined_eval.passed_causality
        or not combined_eval.passed_stream_equiv
        or float(combined_eval.probe_max_abs_diff) != 0.0
    ):
        raise CertificationError(
            f"Combined certification failed: rt={combined_eval.passed_round_trip}, "
            f"caus={combined_eval.passed_causality}, stream={combined_eval.passed_stream_equiv}, "
            f"diff={combined_eval.probe_max_abs_diff:.3e}"
        )

    # 4. Exact analytical `.f32` mixture NLL vs live full-V 24-bit CDF NLL (< 2e-4 nats/B)
    analytical_npb = compute_analytical_mix_nats_per_byte(
        docs_sl, raws_sl, base_nlls, expert, bg_f64, mixer
    )
    live_cdf_npb = float(combined_eval.cdf_nats_per_byte)
    f32_diff = abs(analytical_npb - live_cdf_npb)
    if not math.isfinite(f32_diff) or f32_diff >= float(f32_vs_cdf_tol):
        raise CertificationError(
            f".f32-vs-CDF mismatch exceeds {f32_vs_cdf_tol:.1e} nats/B: "
            f"analytical={analytical_npb:.6f}, live_cdf={live_cdf_npb:.6f}, diff={f32_diff:.3e}"
        )

    return CombinedPromotionCert(
        passed=True,
        base_split=split_norm,
        cert_level=cert_level,
        bpe_sha256=bpe_sha,
        s6b_a_combined_checked=s6b_a_checked,
        s6b_a_weights_sha256=weights_sha,
        standalone_passed_rt=True,
        standalone_probe_max_abs_diff=standalone_max_diff,
        standalone_archive_sha256=standalone_sha,
        combined_passed_rt=bool(combined_eval.passed_round_trip),
        combined_passed_causality=bool(combined_eval.passed_causality),
        combined_passed_stream_equiv=bool(combined_eval.passed_stream_equiv),
        combined_probe_max_abs_diff=float(combined_eval.probe_max_abs_diff),
        combined_archive_sha256=str(combined_eval.archive_sha256),
        analytical_nats_per_byte=analytical_npb,
        live_cdf_nats_per_byte=live_cdf_npb,
        f32_vs_cdf_diff=f32_diff,
        f32_vs_cdf_max_tol=float(f32_vs_cdf_tol),
        n_docs=len(docs_sl),
        total_tokens=int(combined_eval.total_tokens),
        total_bytes=int(combined_eval.total_bytes),
        wall_secs=float(time.perf_counter() - t0),
        note=note,
    )


# ---------------------------------------------------------------------------
# §3.2 Subprocess Sandbox (`run_llm_expert_sandbox`)
# ---------------------------------------------------------------------------

_FORBIDDEN_SANDBOX_KEY_RE = re.compile(
    r"(?:confirm|valid|test|enwik8|shakespeare)",
    re.IGNORECASE,
)

_SANDBOX_WORKER_DRIVER: str = r'''
import io as _io
import json as _json
import sys as _sys
import contextlib as _contextlib
import traceback as _traceback

# Preload strictly allowlisted modules BEFORE locking down candidate builtins.
import array as _mod_array
import bisect as _mod_bisect
import collections as _mod_collections
import copy as _mod_copy
import dataclasses as _mod_dataclasses
import fractions as _mod_fractions
import functools as _mod_functools
import heapq as _mod_heapq
import itertools as _mod_itertools
import math as _mod_math
import numbers as _mod_numbers
import numpy as _mod_numpy
import operator as _mod_operator
import statistics as _mod_statistics
import typing as _mod_typing

_ALLOWED_MODULES = {
    "array": _mod_array,
    "bisect": _mod_bisect,
    "collections": _mod_collections,
    "copy": _mod_copy,
    "dataclasses": _mod_dataclasses,
    "fractions": _mod_fractions,
    "functools": _mod_functools,
    "heapq": _mod_heapq,
    "itertools": _mod_itertools,
    "json": _json,
    "math": _mod_math,
    "numbers": _mod_numbers,
    "numpy": _mod_numpy,
    "operator": _mod_operator,
    "statistics": _mod_statistics,
    "typing": _mod_typing,
}

try:
    import scipy as _mod_scipy
    import scipy.linalg as _mod_scipy_linalg
    import scipy.optimize as _mod_scipy_optimize
    import scipy.sparse as _mod_scipy_sparse
    import scipy.special as _mod_scipy_special
    _ALLOWED_MODULES["scipy"] = _mod_scipy
    _ALLOWED_MODULES["scipy.linalg"] = _mod_scipy_linalg
    _ALLOWED_MODULES["scipy.optimize"] = _mod_scipy_optimize
    _ALLOWED_MODULES["scipy.sparse"] = _mod_scipy_sparse
    _ALLOWED_MODULES["scipy.special"] = _mod_scipy_special
except Exception:
    pass


_ALLOWED_MODULE_PREFIXES = (
    "numpy._core",
    "numpy.core",
    "numpy.linalg",
    "numpy.fft",
    "numpy.random",
    "scipy.special",
    "scipy.optimize",
    "scipy.sparse",
    "scipy.linalg",
)

# Pre-warm numpy internal reduction methods so C-level lookups hit sys.modules cleanly.
_warm_arr = _mod_numpy.array([1.0, 2.0], dtype=_mod_numpy.float64)
float(_warm_arr.sum())
float(_warm_arr.max())
float(_warm_arr.min())
float(_warm_arr.mean())
del _warm_arr


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are forbidden in sandbox")
    if name in _ALLOWED_MODULES:
        mod = _ALLOWED_MODULES[name]
    elif name in _sys.modules and any(name == p or name.startswith(p + ".") for p in _ALLOWED_MODULE_PREFIXES):
        mod = _sys.modules[name]
    else:
        raise ImportError(f"Module {name!r} is forbidden in sandbox")
    if fromlist:
        for item in fromlist:
            sub = f"{name}.{item}"
            if sub in _ALLOWED_MODULES or (
                sub in _sys.modules and any(sub == p or sub.startswith(p + ".") for p in _ALLOWED_MODULE_PREFIXES)
            ):
                continue
            if not hasattr(mod, item):
                raise ImportError(f"Cannot import {item!r} from {name!r}")
        return mod
    root = name.split(".")[0]
    return _ALLOWED_MODULES.get(root, mod)


@_mod_dataclasses.dataclass(frozen=True)
class SparseProbRow:
    ids: _mod_numpy.ndarray
    probs: _mod_numpy.ndarray
    mass: float
    feat_max_p: float
    feat_active: int
    feat_match_len: int = 0


@_mod_dataclasses.dataclass(frozen=True)
class SparseProbDoc:
    n_tokens: int
    offsets: _mod_numpy.ndarray
    ids: _mod_numpy.ndarray
    probs: _mod_numpy.ndarray
    mass: _mod_numpy.ndarray
    feat_max_p: _mod_numpy.ndarray
    feat_active: _mod_numpy.ndarray
    feat_match_len: _mod_typing.Optional[_mod_numpy.ndarray] = None


_SAFE_BUILTINS = {
    "__build_class__": __build_class__,
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "bytes": bytes,
    "bytearray": bytearray,
    "callable": callable,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hash": hash,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "object": object,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "StopIteration": StopIteration,
    "AssertionError": AssertionError,
    "NotImplementedError": NotImplementedError,
}


def _to_jsonable(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, _mod_numpy.generic):
        return obj.item()
    if isinstance(obj, _mod_numpy.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return repr(obj)


def _validate_row_local(row, V, k_max):
    ids = _mod_numpy.asarray(row.ids, dtype=_mod_numpy.int32)
    probs = _mod_numpy.asarray(row.probs, dtype=_mod_numpy.float64)
    m = len(ids)
    if m > k_max:
        raise ValueError(f"stream row nnz={m} > K_max={k_max}")
    mass = float(row.mass)
    if not _mod_math.isfinite(mass) or mass < -1e-12 or mass > 1.0 + 1e-12:
        raise ValueError(f"invalid stream row mass={mass}")
    if m == 0:
        if abs(mass) > 1e-12 or int(row.feat_active) != 0 or abs(float(row.feat_max_p)) > 1e-12:
            raise ValueError("invalid empty stream row fields")
        return ids, probs, mass
    if int(ids[0]) < 0 or int(ids[-1]) >= V:
        raise ValueError("stream row ids out of vocab range")
    if m > 1 and not bool(_mod_numpy.all(ids[1:] > ids[:-1])):
        raise ValueError("stream row ids not strictly ascending")
    if not bool(_mod_numpy.all(_mod_numpy.isfinite(probs))) or float(probs.min()) < 0.0:
        raise ValueError("stream row probs invalid")
    s = float(probs.sum())
    if s > 1.0 + 1e-12 or abs(s - mass) > 1e-12:
        raise ValueError(f"stream row mass mismatch: mass={mass}, sum={s}")
    return ids, probs, mass


def _main():
    import os as _os
    req_json_path, req_npz_path, code_path, resp_json_path, resp_npz_path = _sys.argv[1:6]
    with open(req_json_path, "r", encoding="utf-8") as fh:
        req = _json.load(fh)
    with open(code_path, "r", encoding="utf-8") as fh:
        code = fh.read()

    arrays = {}
    with _mod_numpy.load(req_npz_path, allow_pickle=False) as zf:
        for k in zf.files:
            arr = _mod_numpy.array(zf[k], copy=True)
            arr.setflags(write=False)
            arrays[k] = arr

    # Remove request artifacts from cwd before executing untrusted candidate code (defense in depth).
    for _p in (req_json_path, req_npz_path, code_path):
        try:
            _os.remove(_p)
        except OSError:
            pass
    del _os

    mode = str(req["mode"])
    context = dict(req.get("meta") or {})
    context["arrays"] = arrays
    for k, v in arrays.items():
        if k not in context:
            context[k] = v

    env = {
        "__builtins__": _SAFE_BUILTINS,
        "__name__": "abacus_sandbox_candidate",
        "SparseProbRow": SparseProbRow,
        "SparseProbDoc": SparseProbDoc,
        "np": _mod_numpy,
        "math": _mod_math,
    }

    stdout_buf = _io.StringIO()
    out_arrays = {}
    try:
        with _contextlib.redirect_stdout(stdout_buf):
            compiled = compile(code, "<sandbox_candidate>", "exec")
            exec(compiled, env, env)

            if mode == "diagnostic":
                fn = env.get("run_diagnostic")
                if callable(fn):
                    payload = fn(context)
                elif "result" in env:
                    payload = env["result"]
                else:
                    payload = {"stdout_only": True}
                resp = {"ok": True, "payload": _to_jsonable(payload), "error": None}
            elif mode == "expert":
                builder = env.get("build_expert") or env.get("create_expert")
                if not callable(builder):
                    raise ValueError("Expert code must define build_expert(context) -> ResidualExpert")
                expert = builder(context)
                bg_probs = arrays["bg_probs"]
                V = int(len(bg_probs))
                k_max = int(req.get("k_max", 128))
                n_eval = int(req.get("n_eval_docs", 0))
                summaries = []
                for di in range(n_eval):
                    toks = arrays[f"eval_doc_{di}"]
                    sp_doc = expert.predict_doc_dist(toks, bg_probs)
                    T = int(len(toks))
                    if int(sp_doc.n_tokens) != T:
                        raise ValueError(f"doc {di}: n_tokens={sp_doc.n_tokens} != {T}")
                    offsets = _mod_numpy.ascontiguousarray(sp_doc.offsets, dtype=_mod_numpy.int32)
                    ids = _mod_numpy.ascontiguousarray(sp_doc.ids, dtype=_mod_numpy.int32)
                    probs = _mod_numpy.ascontiguousarray(sp_doc.probs, dtype=_mod_numpy.float64)
                    mass = _mod_numpy.ascontiguousarray(sp_doc.mass, dtype=_mod_numpy.float64)
                    fmax = _mod_numpy.ascontiguousarray(sp_doc.feat_max_p, dtype=_mod_numpy.float64)
                    fact = _mod_numpy.ascontiguousarray(sp_doc.feat_active, dtype=_mod_numpy.uint8)
                    out_arrays[f"doc_{di}_offsets"] = offsets
                    out_arrays[f"doc_{di}_ids"] = ids
                    out_arrays[f"doc_{di}_probs"] = probs
                    out_arrays[f"doc_{di}_mass"] = mass
                    out_arrays[f"doc_{di}_feat_max_p"] = fmax
                    out_arrays[f"doc_{di}_feat_active"] = fact
                    fml_doc = getattr(sp_doc, "feat_match_len", None)
                    if fml_doc is not None:
                        out_arrays[f"doc_{di}_feat_match_len"] = _mod_numpy.ascontiguousarray(fml_doc, dtype=_mod_numpy.int8)

                    # Verify streaming parity inside sandbox on doc 0 (up to 64 tokens)
                    if di == 0 and bool(req.get("verify_stream", True)):
                        st = expert.new_stream_state()
                        L_chk = min(T, 64)
                        for t in range(L_chk):
                            r = expert.step_predict(st, bg_probs)
                            r_ids, r_probs, r_mass = _validate_row_local(r, V, k_max)
                            o0, o1 = int(offsets[t]), int(offsets[t + 1])
                            if not _mod_numpy.array_equal(r_ids, ids[o0:o1]):
                                raise AssertionError(f"Sandbox stream ids mismatch at t={t}")
                            if not _mod_numpy.array_equal(r_probs, probs[o0:o1]):
                                raise AssertionError(f"Sandbox stream probs mismatch at t={t}")
                            if float(r_mass) != float(mass[t]):
                                raise AssertionError(f"Sandbox stream mass mismatch at t={t}")
                            r_ml = int(getattr(r, "feat_match_len", 0))
                            d_ml = int(fml_doc[t]) if fml_doc is not None else 0
                            if r_ml != d_ml:
                                raise AssertionError(f"Sandbox stream feat_match_len mismatch at t={t}: {r_ml} != {d_ml}")
                            expert.step_observe(st, int(toks[t]))
                    summaries.append({"doc_idx": di, "n_tokens": T, "nnz": int(len(ids))})
                spec = expert.spec_dict() if hasattr(expert, "spec_dict") and callable(expert.spec_dict) else {}
                resp = {
                    "ok": True,
                    "payload": {
                        "name": str(getattr(expert, "name", type(expert).__name__)),
                        "family": str(getattr(expert, "family", "llm_sandbox")),
                        "spec": _to_jsonable(spec),
                        "docs": summaries,
                    },
                    "error": None,
                }
            else:
                raise ValueError(f"Unknown sandbox mode: {mode!r}")
    except Exception as exc:
        resp = {
            "ok": False,
            "payload": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": _traceback.format_exc(limit=8),
        }

    resp["stdout"] = stdout_buf.getvalue()[:16384]
    if out_arrays:
        _mod_numpy.savez(resp_npz_path, **out_arrays)
    with open(resp_json_path, "w", encoding="utf-8") as fh:
        _json.dump(resp, fh)


if __name__ == "__main__":
    _main()
'''


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    payload: Any
    stdout: str
    error: str | None
    wall_s: float
    timed_out: bool = False
    ast_audit: ASTAuditResult = field(default_factory=lambda: ASTAuditResult(passed=True))
    sparse_docs: tuple[SparseProbDoc, ...] = ()

    def as_diagnostic_tuple(self) -> tuple[bool, Any, str, str | None, float]:
        """Exact 5-tuple expected by `DomainAdapter.run_diagnostic`."""
        return (self.ok, self.payload, self.stdout, self.error, self.wall_s)


def _assert_sandbox_keys_safe(mapping: Mapping[str, Any], label: str) -> None:
    """Fail-closed ensure `strict_confirm` or any forbidden split cannot enter the sandbox."""
    for k in mapping.keys():
        ks = str(k)
        if _FORBIDDEN_SANDBOX_KEY_RE.search(ks):
            raise ComplianceViolationError(
                f"Sandbox key firewall violation in {label}: forbidden key {ks!r} "
                "(strict_confirm / validation / test splits may NEVER enter sandbox)"
            )
        v = mapping[k]
        if isinstance(v, Mapping):
            _assert_sandbox_keys_safe(v, f"{label}.{ks}")


def _stripped_sandbox_env() -> dict[str, str]:
    """Build minimal clean subprocess environment (no API keys or credentials)."""
    keep = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "PATHEXT", "HOME", "USERPROFILE")
    env: dict[str, str] = {}
    for k in keep:
        val = os.environ.get(k)
        if val is not None:
            env[k] = val
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["ABACUS_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_llm_expert_sandbox(
    code: str,
    *,
    mode: str = "diagnostic",
    context_meta: Mapping[str, Any] | None = None,
    context_arrays: Mapping[str, np.ndarray] | None = None,
    bg_probs: np.ndarray | None = None,
    eval_docs: Sequence[np.ndarray] | None = None,
    timeout_s: float | None = None,
    k_max: int = MAX_SPARSE_ROW_NNZ,
    verify_stream: bool = True,
) -> SandboxResult:
    """Execute LLM-authored diagnostic or expert code inside an isolated subprocess sandbox (§3.2).

    - Hard timeout: defaults to `15.0s` (`mode="diagnostic"`) or `30.0s` (`mode="expert"`).
    - Pre-gates EVERY invocation with hardened `audit_source_ast(code)` before spawning.
    - Physically enforces zero `strict_confirm` / validation / test keys in sandbox inputs.
    - Runs child Python with stripped environment (zero API keys), read-only NumPy arrays,
      restricted `__builtins__`, and strictly allowlisted imports.
    - On Windows & POSIX, uses `subprocess.run(..., timeout=...)` (ZERO `os.kill(pid, 0)`).
    """
    t0 = time.perf_counter()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("diagnostic", "expert"):
        raise ValueError(f"Sandbox mode must be 'diagnostic' or 'expert', got {mode!r}")

    eff_timeout = float(timeout_s if timeout_s is not None else (15.0 if mode_norm == "diagnostic" else 30.0))
    if eff_timeout <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {eff_timeout}")

    # 1. Static AST firewall BEFORE spawning any subprocess.
    audit = audit_source_ast(code)
    if not audit.passed:
        return SandboxResult(
            ok=False,
            payload=None,
            stdout="",
            error=f"AST firewall violation: {audit.reason}",
            wall_s=max(time.perf_counter() - t0, 1e-6),
            timed_out=False,
            ast_audit=audit,
        )

    # 2. Key firewall guaranteeing strict_confirm / validation / test never cross into sandbox.
    meta_dict: dict[str, Any] = dict(context_meta or {})
    arr_dict: dict[str, np.ndarray] = {str(k): np.asarray(v) for k, v in (context_arrays or {}).items()}
    _assert_sandbox_keys_safe(meta_dict, "context_meta")
    _assert_sandbox_keys_safe(arr_dict, "context_arrays")

    n_eval_docs = 0
    bg_f64: np.ndarray | None = None
    if bg_probs is not None:
        bg_f64 = validate_bg_probs(bg_probs)
        arr_dict["bg_probs"] = bg_f64
    if mode_norm == "expert":
        if bg_f64 is None:
            raise ValueError("mode='expert' requires bg_probs")
        if eval_docs is not None:
            n_eval_docs = len(eval_docs)
            for di, d in enumerate(eval_docs):
                arr_dict[f"eval_doc_{di}"] = np.ascontiguousarray(d, dtype=np.int32)

    with tempfile.TemporaryDirectory(prefix="abacus_epistemic_sandbox_") as tmpdir:
        td = Path(tmpdir)
        driver_p = td / "_driver.py"
        code_p = td / "_candidate.py"
        req_json_p = td / "_req.json"
        req_npz_p = td / "_req.npz"
        resp_json_p = td / "_resp.json"
        resp_npz_p = td / "_resp.npz"

        driver_p.write_text(_SANDBOX_WORKER_DRIVER, encoding="utf-8")
        code_p.write_text(code, encoding="utf-8")
        req_payload = {
            "mode": mode_norm,
            "meta": meta_dict,
            "k_max": int(k_max),
            "n_eval_docs": int(n_eval_docs),
            "verify_stream": bool(verify_stream),
        }
        req_json_p.write_text(json.dumps(req_payload), encoding="utf-8")
        np.savez(req_npz_p, **arr_dict)

        cmd = [
            sys.executable,
            "-E",
            "-u",
            str(driver_p),
            str(req_json_p),
            str(req_npz_p),
            str(code_p),
            str(resp_json_p),
            str(resp_npz_p),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                env=_stripped_sandbox_env(),
                cwd=str(td),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="ignore")
            return SandboxResult(
                ok=False,
                payload=None,
                stdout=out_s[:16384],
                error=f"Sandbox timed out after {eff_timeout:.2f}s",
                wall_s=max(time.perf_counter() - t0, 1e-6),
                timed_out=True,
                ast_audit=audit,
            )

        wall_s = max(time.perf_counter() - t0, 1e-6)
        if not resp_json_p.is_file():
            err_tail = (proc.stderr or proc.stdout or f"worker exited with code {proc.returncode}")[-2000:]
            return SandboxResult(
                ok=False,
                payload=None,
                stdout=(proc.stdout or "")[:16384],
                error=f"Sandbox worker failed without output (rc={proc.returncode}): {err_tail}",
                wall_s=wall_s,
                timed_out=False,
                ast_audit=audit,
            )

        resp = json.loads(resp_json_p.read_text(encoding="utf-8"))
        if not bool(resp.get("ok")):
            return SandboxResult(
                ok=False,
                payload=None,
                stdout=str(resp.get("stdout") or ""),
                error=str(resp.get("error") or "Unknown sandbox error"),
                wall_s=wall_s,
                timed_out=False,
                ast_audit=audit,
            )

        sparse_docs: list[SparseProbDoc] = []
        if mode_norm == "expert" and n_eval_docs > 0:
            if not resp_npz_p.is_file():
                return SandboxResult(
                    ok=False,
                    payload=None,
                    stdout=str(resp.get("stdout") or ""),
                    error="Sandbox expert returned no sparse array archive",
                    wall_s=wall_s,
                    timed_out=False,
                    ast_audit=audit,
                )
            assert bg_f64 is not None
            V = len(bg_f64)
            try:
                with np.load(resp_npz_p, allow_pickle=False) as zf:
                    for di in range(n_eval_docs):
                        T = len(eval_docs[di])  # type: ignore[index]
                        ml_key = f"doc_{di}_feat_match_len"
                        fml_arr = (
                            np.ascontiguousarray(zf[ml_key], dtype=np.int8)
                            if ml_key in zf.files
                            else None
                        )
                        sp_doc = SparseProbDoc(
                            n_tokens=T,
                            offsets=np.ascontiguousarray(zf[f"doc_{di}_offsets"], dtype=np.int32),
                            ids=np.ascontiguousarray(zf[f"doc_{di}_ids"], dtype=np.int32),
                            probs=np.ascontiguousarray(zf[f"doc_{di}_probs"], dtype=np.float64),
                            mass=np.ascontiguousarray(zf[f"doc_{di}_mass"], dtype=np.float64),
                            feat_max_p=np.ascontiguousarray(zf[f"doc_{di}_feat_max_p"], dtype=np.float64),
                            feat_active=np.ascontiguousarray(zf[f"doc_{di}_feat_active"], dtype=np.uint8),
                            feat_match_len=fml_arr,
                        )
                        validate_sparse_prob_doc(sp_doc, V, n_tokens=T, k_max=int(k_max))
                        sparse_docs.append(sp_doc)
            except Exception as exc:
                return SandboxResult(
                    ok=False,
                    payload=None,
                    stdout=str(resp.get("stdout") or ""),
                    error=f"Sandbox expert output failed parent sparse validation: {exc}",
                    wall_s=wall_s,
                    timed_out=False,
                    ast_audit=audit,
                )

        return SandboxResult(
            ok=True,
            payload=resp.get("payload"),
            stdout=str(resp.get("stdout") or ""),
            error=None,
            wall_s=wall_s,
            timed_out=False,
            ast_audit=audit,
            sparse_docs=tuple(sparse_docs),
        )


__all__ = [
    "ASTAuditResult",
    "BPE_500M_SHA256",
    "BinnedResidualMixerSpec",
    "CERT_LEVEL_GPU_LIVE",
    "CERT_LEVEL_LOCAL_64M",
    "CERT_LEVEL_LOCAL_COMBINED",
    "CombinedPromotionCert",
    "ComplianceViolationError",
    "DEFAULT_500M_BPE_PATH",
    "DEFAULT_RUN13B_RESULTS_DIR",
    "DEFAULT_S6B_A_F32_PATH",
    "DEFAULT_S6B_A_WEIGHTS_PATH",
    "F32_VS_CDF_MAX_DIFF",
    "JointSimplexMixerSpec",
    "LinearResidualMixturePredictor",
    "MAX_SPARSE_ROW_NNZ",
    "NORM_TOL",
    "PREV_BASE_NLL_FLOOR",
    "ResidualExpert",
    "ResidualExpertPredictor",
    "S6B_A_WEIGHTS_SHA256",
    "SandboxResult",
    "SparseProbDoc",
    "SparseProbRow",
    "UnigramCacheBasePredictor",
    "assert_source_ast_clean",
    "audit_source_ast",
    "build_stage0_validation_probe",
    "compute_analytical_mix_nats_per_byte",
    "compute_causal_bin_id",
    "compute_causal_bin_ids_doc",
    "compute_joint_causal_bin_ids_doc",
    "eval_sparse_target_probs_f64",
    "file_sha256",
    "is_joint_simplex_mixer",
    "load_s6b_a_predictor",
    "materialize_sparse_row_f64",
    "mixer_spec_from_dict",
    "resolve_joint_mixer_lambdas",
    "resolve_mixer_lambda",
    "run_llm_expert_sandbox",
    "unpack_joint_experts",
    "validate_bg_probs",
    "validate_sparse_prob_doc",
    "validate_sparse_prob_row",
    "verify_bpe_sha256_for_s6b_a",
    "verify_combined_promotion_cert",
]
