# abacus_v2

Python and CUDA research engine for Abacus v2: non-neural, zero-backpropagation sequence modeling
over a 16,384-token byte-level BPE vocabulary, certified by exact 24-bit integer arithmetic-coded
round trips.

## Requirements and install

- Python 3.11+
- PyTorch (CPU works for `pytest` and `--mode smoke`; a CUDA GPU with 16+ GB VRAM is recommended
  for full 64 MB runs and 40+ GB RAM / 24 to 80 GB VRAM for full 539 MB runs)

Install in editable mode with PyTorch and test dependencies (if a CUDA-matched PyTorch is already
installed in your environment, use `pip install -e ".[dev]"` to avoid overwriting it):

```bash
pip install -e ".[torch,dev]"
pytest
```

Optional extras: `[epistemic]` installs `epistemicevolution` for `run_epistemic_discovery.py`, and
`[rkhs]` installs `faiss-cpu` for `run_step7a_rkhs.py`:

```bash
pip install -e ".[torch,dev,epistemic]"
```

If `epistemicevolution` is not installed, `pytest` skips the optional epistemic test files cleanly
and runs the entire core suite.

## Preparing WikiText-103 (train-only discipline)

Download the `wikitext-103-v1` parquet files from `huggingface.co/datasets/Salesforce/wikitext`
into `data/wikitext103/`, then rebuild and checksum the standard token files:

```bash
python bench/wikitext103_prepare.py data/wikitext103
```

Every `abacus_v2` runner reads **`data/wikitext103/wiki.train.tokens` only** (`539,209,157` bytes,
`28,477` articles) and never opens `wiki.valid.tokens` or `wiki.test.tokens`. Deterministic
article-level splits (`wt103_v2_64m`, `wt103_v2_500m`, and nested `16m`/`64m`/`500m` rungs) are
carved strictly from training articles and SHA-256 verified at runtime.

## Package map

- **Exact certification and data**: `coder.py` (24-bit integer CDF arithmetic coder),
  `eval_harness.py` (bit-exact round-trip, causality, streaming-equivalence, and CPU `fp64` probe
  verification), `bpe.py` (train-only byte-level BPE), `data_prep.py` (deterministic splits),
  `dedup_gate.py` (12-token fit/gate lexical overlap stratification: `raw429`, `clean387`,
  `strict331`).
- **Tier-0 exact counting and retrieval**: `kn5.py`, `word_boundary_kn.py`, `cache_kn6.py`,
  `sparse_skip.py` (`s2_b`), `infinigram_sa.py`, `seq_memoizer.py`.
- **Tier-1 spectral and convex models**: `logpmi_svd.py`, `residual_maxent.py`, `acbl.py`,
  `acbl_features.py`, `acbl_v2.py`, `acbl_v2_features.py`, `acbl_v2_scale.py`, `dasan.py`,
  `moce_tree.py`, `deep_convex_stack.py`, `rkhs_knn.py`, `metric_knn.py`, `topic_factor.py`,
  `mult_state.py`, `hmm_em.py`, `oof_logitboost.py`.
- **Scaling lab and neural reference rulers**: `slope_lab.py`, `baseline_tf.py`.
- **Optional residual discovery**: `epistemic_shards.py`, `epistemic_guard.py`,
  `epistemic_residual.py`, `run_epistemic_discovery.py`.

## Reproduction commands

### 1. Fast smoke test (CPU or GPU)

Verifies end-to-end BPE training, `ACBL v2` convex fitting, mixture calibration, and arithmetic
encode/decode round trips on a small slice:

```bash
python -m abacus_v2.run_step6 --mode smoke --data-dir data --out-dir runs/smoke-acblv2
```

### 2. Full 64 MB and 539 MB ACBL v2 benchmarks

64 MB (`wt103_v2_64m`, 58.2 MB fit / 429-article raw gate):

```bash
python -m abacus_v2.run_step6 \
  --mode full \
  --data-dir data \
  --out-dir runs/wt103-64m \
  --device cuda
```

539 MB (`wt103_v2_500m`, 523.7 MB fit / 100.01M BPE tokens, produces pinned BPE, overlap manifest,
and frozen `s6b_a_weights.npz`):

```bash
python -m abacus_v2.run_step6b \
  --mode full \
  --data-dir data \
  --out-dir runs/wt103-500m \
  --device cuda
```

### 3. Calibrated multi-scale slope lab and neural reference rulers

Fit nested `16m` (3.22M tokens) and `64m` (12.84M tokens) rungs under the pinned 539 MB BPE and
overlap manifest:

```bash
python -m abacus_v2.run_step7_slope \
  --mode full \
  --rungs 16m,64m \
  --data-dir data \
  --run13b-artifacts runs/wt103-500m \
  --out-dir runs/slope-16m64m \
  --device cuda
```

Train and round-trip certify the matched neural Transformer reference rulers (`tf_16m` at 16 MB and
64 MB; `tf_40m` / 33.6M parameters at 539 MB) on the exact same tokens and gate:

```bash
python -m abacus_v2.run_step7_tf_ruler \
  --mode full \
  --ruler tf_16m \
  --rungs 16m,64m \
  --data-dir data \
  --inputs-dir runs/wt103-500m/artifacts \
  --out-dir runs/tf16m \
  --device cuda

python -m abacus_v2.run_step7_tf_ruler \
  --mode full \
  --ruler tf_40m \
  --rungs 500m \
  --data-dir data \
  --inputs-dir runs/wt103-500m/artifacts \
  --out-dir runs/tf40m \
  --device cuda
```

Merge multiple rung runs into a unified bootstrap scaling report:

```bash
python -m abacus_v2.run_step7_slope \
  --report-only \
  --merge runs/slope-16m64m runs/wt103-500m runs/tf16m runs/tf40m \
  --out-dir runs/slope-merged
```

### 4. Architecture probes (MoCE-Tree, Deep Convex Stack, RKHS kNN, structured priors)

Hierarchical Mixture of Convex Experts (`MoCE-Tree`):

```bash
python -m abacus_v2.run_step7b_moce \
  --mode full \
  --rungs 16m,64m \
  --data-dir data \
  --run13b-artifacts runs/wt103-500m \
  --out-dir runs/moce \
  --device cuda \
  --fit-acbl-if-missing
```

Two-layer Deep Convex Stack:

```bash
python -m abacus_v2.run_step7c_stack \
  --mode full \
  --rungs 16m,64m \
  --data-dir data \
  --run13b-artifacts runs/wt103-500m \
  --slope-artifacts runs/slope-16m64m \
  --out-dir runs/stack \
  --device cuda
```

Full-corpus 100M-state RKHS kNN retrieval (keeps large IVF tables in `--work-dir`):

```bash
python -m abacus_v2.run_step7a_rkhs \
  --mode full \
  --data-dir data \
  --run13b-artifacts runs/wt103-500m \
  --out-dir runs/rkhs \
  --work-dir work/knn \
  --device cuda
```

Structured non-neural priors (Pitman-Yor sequence memoizer `d2`, topic factors `d3`, multiplicative
state `d1`):

```bash
python -m abacus_v2.run_step7d_struct \
  --mode full \
  --rungs 16m,64m \
  --data-dir data \
  --run13b-artifacts runs/wt103-500m \
  --out-dir runs/struct \
  --device cuda \
  --fit-acbl-if-missing
```

### 5. Optional residual discovery (requires `.[epistemic]`)

Runs structured causal residual-expert discovery over a frozen 539 MB base dump (splitting
`strict331` deterministically into calibration, search, and a single-use sealed `strict_confirm`
holdout):

```bash
python -m abacus_v2.run_epistemic_discovery \
  --mode full \
  --base-split 500m \
  --mutator-mode structured \
  --generations 16 \
  --batch-size 4 \
  --data-dir data \
  --runs-dir runs \
  --out-dir runs/epistemic-500m \
  --promote-confirm
```

## Certification invariants

Every reported v2 metric enforces the same invariants inside `eval_harness.py`:

1. **Exact round trip (`RT=PASS`):** encode the entire gate stream with the 24-bit integer
   arithmetic coder, decode from the compressed bytes alone, and assert byte-for-byte identity.
2. **Causality (`causality=PASS`):** perturb future tokens and assert zero change in all earlier
   probability distributions.
3. **Streaming equivalence (`stream_equiv=PASS`) and CPU `fp64` exactness:** assert row-independent
   evaluation matches token-by-token decoding with `probe_max_abs_diff == 0.0` across every
   non-neural Abacus arm.
4. **Holdout isolation:** select all hyperparameters strictly on `dev` (or `dev_all_clean` /
   `dev_val_clean`) and score the gate once.
