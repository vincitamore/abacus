"""Abacus v2 shared lossless substrate (Step 0).

Modules:
- bpe: Deterministic lossless byte-level BPE (ByteBPE).
- coder: Deterministic 64-bit-state multi-symbol 24-bit-CDF range coder + fail-closed certification.
- data_prep: Training-only clean article splits (wt103_v2_64m) and M4 bundle/prompt-mask loader.
- kn5: Exact collision-free BPE suffix-array Modified Kneser-Ney 5-gram predictor (Tier 0).
- eval_harness: Unified Predictor protocol, causality checks, paired block SEs, M4 excess & dumps.
"""

from .bpe import ByteBPE
from .coder import (
    ARCHIVE_MAGIC,
    CDF_BITS,
    CDF_TOTAL,
    CERT_FAIL_EXIT_CODE,
    CertResult,
    CertificationError,
    RangeDecoder,
    RangeEncoder,
    certify_round_trip,
    probs_to_cdf,
)
from .data_prep import (
    DataSplit,
    EncodedSplit,
    M4EvalMeta,
    assert_no_spliced_headings,
    build_smoke_split,
    load_m4_split,
    load_wt103_v2_64m,
    split_articles_clean,
)
from .eval_harness import (
    CausalityError,
    EvalResult,
    Predictor,
    compute_m4_excess,
    evaluate_predictor,
    paired_block_se,
    tokens_to_per_byte_losses,
    verify_batch_stream_equiv,
    verify_causality,
)
from .kn5 import KN5Predictor

__all__ = [
    "ARCHIVE_MAGIC",
    "ByteBPE",
    "CDF_BITS",
    "CDF_TOTAL",
    "CERT_FAIL_EXIT_CODE",
    "CausalityError",
    "CertResult",
    "CertificationError",
    "DataSplit",
    "EncodedSplit",
    "EvalResult",
    "KN5Predictor",
    "M4EvalMeta",
    "Predictor",
    "RangeDecoder",
    "RangeEncoder",
    "assert_no_spliced_headings",
    "build_smoke_split",
    "certify_round_trip",
    "compute_m4_excess",
    "evaluate_predictor",
    "load_m4_split",
    "load_wt103_v2_64m",
    "paired_block_se",
    "probs_to_cdf",
    "split_articles_clean",
    "tokens_to_per_byte_losses",
    "verify_batch_stream_equiv",
    "verify_causality",
]
