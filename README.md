# abacus

A language model with no neural network, no hidden nonlinear activations, no backpropagation, and no
SGD or Adam. In v1 (Rust), every parameter is a count of something that happened in the training
text, and discrete search chooses what to count. In v2 (Python and CUDA), exact counting and
retrieval are paired with closed-form spectral features and exact full-batch convex optimization
over a 16,384-token byte-level BPE vocabulary. Every reported number in both engines is the size of
an arithmetic-coded file that has been decoded back bit-for-bit to the original text.

| Benchmark | abacus | For scale |
|---|---|---|
| Shakespeare, 1 MB, character level: validation loss, nats per character (v1) | **1.3110** | nanoGPT, six-layer transformer: 1.4542 trained here and scored the same way; 1.4697 as published |
| enwik8, 100 MB of Wikipedia: whole file, compressed bytes (v1) | **17,959,106** | xz 24,703,772; PPMd 21,388,296; lpaq9m 17,964,751; paq8px 15,849,084; cmix 14,623,723 |
| WikiText-103, 64 MB train-only raw gate: whitespace perplexity (v2) | **133.88** | matched 16.0M-parameter transformer (5,000 steps): 134.71 |
| WikiText-103, 16 MB train-only strict gate: whitespace perplexity (v2) | **280.92** | matched 16.0M-parameter transformer (6 epochs): 403.21 |
| WikiText-103, 539 MB train-only gate: whitespace perplexity (v2, valid/test untouched) | **95.59** strict / **87.55** clean / **66.76** raw (sealed holdout residual: 95.89 to **93.14**) | matched 33.6M-parameter transformer (2 epochs): 59.63 strict / 57.95 clean / 57.10 raw; v1 byte-chain on official valid: 113 in 100 GB RAM; GPT-2 small zero-shot test: 37.5 |

On one megabyte of character text, v1 is ahead of a small transformer trained on the same text. On
a hundred megabytes of Wikipedia, v1 compresses better than the dictionary and PPM compressors and
level with a light context-mixing compressor that trains a neural mixer. On WikiText-103, v2 beats
a matched 16M transformer at 16 MB, edges out a 5,000-step 16M transformer at 64 MB, and cuts v1's
539 MB footprint from 100 GB to 30.3 GB while lowering train-only gate perplexity to 95.59 strict
(93.14 on a sealed holdout with residual discovery). The heavy compressors on enwik8, the matched
33.6M transformer at 539 MB (59.63 strict), and GPT-2 small on WikiText-103 test (37.5) remain well
ahead. The sections below say where the gaps are, what our scaling diagnostics isolated, and how
every change is judged.

## The question

Victor Taelin's argument for symbolic AI runs: a neural network is a very slow program, and we use
one because gradient descent can train it. A plain program would be far faster, and what is missing
is a way to train one. Abacus is a concrete attempt at the missing piece for language modeling. In
v1, counting sets the parameters and discrete search, scored by code length on text the model has
not fitted, sets the structure. In v2, exact counting and retrieval are combined with closed-form
linear algebra and exact convex optimization, testing how far non-neural sequence modeling can scale
without neural layers or backpropagation.

## What v1 stands on

The v1 model belongs to a line of work in data compression that predicts one bit at a time from the
bytes before it: prediction by partial matching, and the context-mixing compressors of the PAQ
family, from which it takes the layout of a byte as eight binary decisions, hashed tables of small
counters, a model of long repeats, and the practice of correcting one probability by looking it up
in a table of observed outcomes. Its word classes come from exchange clustering, long used for
class-based n-gram language models.

Those compressors got two things right that carry over whole: a bit is the unit that lets counts
from different contexts be combined, and a prediction should be judged by the bytes it saves. Two
things are different here.

- **Nothing is trained by descent.** PAQ-style compressors combine their models with a small neural
  network trained online. Abacus has no mixer. Each stage hands its probability to the next, which
  looks up what that probability has been worth in its own context and answers with a count. On the
  same stages a gradient-trained mixer does worse (see below).
- **The structure is searched, not written.** A compressor's contexts are chosen by its author over
  years. Here a program picks them, a stage at a time, from every combination it can build, and a
  second text it never saw decides whether a change is kept.

## How v1 works

**A byte is eight yes-or-no questions.** The model predicts each bit of the next byte in turn.

**Atoms** are the model's readings of the text so far: each of the last eight bytes, the word being
written and the three before it, the byte above in the previous line, the column, the last
punctuation mark, the byte that followed the last occurrence of the recent text, the learned class
of each recent word, the learned state of the last few bytes, the next letter of a name spoken
earlier in the scene, the byte that followed the previous word the last time it was written.
There are eighty-four, all in `src/atoms.rs`. They are everything the model can look at.

**A context program** is a set of atoms. `b1,b2,b3` is the familiar context of three previous
bytes; `b1,w0,k1` is the previous byte, the word so far, and the class of the word before.

**A stage** owns one program and two tables of counts: for each context and bit position, how often
a 0 and a 1 followed; and for each pair (the probability handed in by the stage before, the state
of this stage's counters), how often the bit turned out to be 1. A stage answers with the frequency
its second table has seen. A stage that knows nothing about a context passes its input through.
One that has seen the context a hundred times with one outcome has learned, by counting, how far
to trust that.

**A stage may have a selector**, one more atom that picks which of sixteen copies of the second
table it reads. A stage can then learn that its counters deserve more trust after a full stop than
inside a word. A selected cell starts from what the stage's general table says and moves away only
as its own counts accumulate, so a selector value seen a few times does little harm.

**The model is a chain of stages.** Training is one pass: predict each bit, then count it.

**The chain is searched.** Stages are added one at a time. For each, about two to three thousand
programs are tried (every atom, every pair, then the best grown atom by atom), and the one kept is
the one that most shortens the code length of text held out from the fitting. The search stops
when the best candidate gains less than 0.002 bits per character.

**Word classes are found, not given.** Before the pass, the frequent words are sorted into classes
by exchange: each word in turn moves to the class that most raises the likelihood of the text
under a class-to-class model, until nothing moves. No class is named or seeded. On Shakespeare,
thirty-two classes over three thousand words settle in under half a second, and the classes are
recognisable: one holds `thou`; one holds `art hast dost wilt shalt canst didst`; one holds
`my thy` and the possessives of names; others hold the prepositions, the auxiliaries, the titles.
`abacus classes <text> 32 3000` prints them. The search then uses the class of the previous word
in its third stage.

**Byte states are found the same way.** Each pair of bytes is sorted into one of 256 states by what
tends to follow it, and each pair of those states into one of 256 again, so four bytes of context
become one small number that the model can combine with a word or a class. The search took one up
only late in the chain: offered from the start, the states are chosen first and the chain built on
them ends worse.

**Atoms can be written by a model.** Four were written this way. A language model was given the
source and the training text, and nothing else. It measured where the losses were: speaker headings in
plays the model had not fitted, names and words already used in the scene, and the place where a
line of verse ends. It wrote four atoms for them: the byte that a recent speaker, name, phrase or
word predicts; where that prediction came from; whether the speech is verse or prose; and the
count of vowel groups so far in the line. The search then used the first of these in most of its
twenty-two stages. The four are specific to the layout of plays. This is the nearest thing here to
the programme the question describes: one program writes candidate programs, a search chooses among
them, and held-out code length decides.

What is set by judgment and not by search: the size of the tables, and three numbers in
`src/model.rs`. Two of the three were compared across a wide range on the search text and move
the result by 0.003 nats; the third, a decay of the counters, is better on than off. The first
thirty-five atoms came with the design; the other forty-nine were proposed in the climb
described below and admitted on held-out text.

## How a number is earned

**Three texts.** In v1, the search reads the first eight ninths of the training text. A second text,
the last ninth, is never shown to a search and decides whether a change is admitted. The
benchmark's own validation text is read by one command, `abacus eval`, which appends every run to
`bench/validation-ledger.jsonl`. The middle text matters: a chain scores 0.0098 nats better on the
text that selected it than a later, better chain scores there (five standard errors), which is
what choosing the best of two thousand candidates on one text does. In v2, the same firewall is
enforced even more strictly: every development and scaling run reads `wiki.train.tokens` only and
never opens `wiki.valid.tokens` or `wiki.test.tokens`.

**A round trip.** `gate` and `eval` (and the v2 certification harness) do not merely sum
logarithms. They code the held-out text with an arithmetic coder driven by the model's predictions,
hand the coded bytes to a decoder that has only the text before each symbol, and refuse to report
unless the decoder reproduces the exact original bytes. The reported figure is the size of the
coded bytes. A prediction that had seen the symbol it was predicting could not be repeated by the
decoder.

**A second decoder.** `SPEC.md` describes the v1 archive format exactly, in integers. A decoder was
written from that page alone by a model of another family, in a directory with no access to the
source. It decodes nine archives to their original bytes. It lives in `witness/decode.py`. The
format has grown twice since (selectors and byte states; then the atoms for plays). Each time the
page was revised and the decoder extended from it, and each time the new archives decoded on the
first attempt. The page covers the model that gives the frozen Shakespeare number below. The atoms
that read back over the text are newer than the page: an archive that uses them is certified by the
round trip alone until the page and the second decoder catch up.

## Shakespeare (v1)

Tiny Shakespeare, 1,115,394 bytes; nanoGPT's split (the first 90% trains, the last 111,540
characters validate); the counts frozen at the end of the training text.

| Model | Validation, nats per character |
|---|---|
| abacus, 22 searched stages, with the four atoms for plays | **1.3110** |
| abacus, 19 searched stages with word classes, byte states and selectors | 1.4129 |
| abacus, 17 searched stages with word classes | 1.4239 |
| abacus, first version: 15 searched stages, no classes | 1.4431 |
| abacus, hand-written contexts of 1 to 6 previous bytes, no search | 1.5107 |
| nanoGPT (6 layers, 10.7 M parameters), trained here, 256 characters of context at every position | 1.4542 |
| the same checkpoint over non-overlapping 256-character windows | 1.4613 |
| the same checkpoint by nanoGPT's own estimate | 1.4642 |
| nanoGPT as published | 1.4697 |

Character by character on the same validation text, abacus is lower than nanoGPT with full
context by 0.144 nats, with a standard error of 0.016 from the means of 108 blocks.

Two things about that comparison. The atoms for plays look further back than nanoGPT does: they
keep the last 256 words, the last 128 distinct words, 32 names and 16 speakers, where nanoGPT
reads its last 256 characters. And they were written for this kind of text. Without them the
margin is 0.042 (standard error 0.0069).

Past the training text the counts do not move. What the model may do with the text in front of
it comes in three strengths, each with its counterpart among neural models.

| What the model may do with the text it is reading | Validation, nats per character | Counterpart |
|---|---|---|
| read a window of it: the counts are frozen and the atoms see the recent text, in a few thousand bytes of state | 1.3110 | frozen weights reading a context window |
| look anything up in it: every index keeps recording, without limit | 1.2920 | frozen weights with retrieval over all they have read |
| learn from it: counting never stops | 1.2606 | weights updated at test time ("dynamic evaluation") |

The last two rows come from a chain searched for reading on: the first row's chain with four more
stages that use the atoms of the second wave. The last row is the model's natural way of working:
learning from a character costs the same lookups as predicting it, so there is no separate
training run to pay for.

What each step was worth, measured on the text reserved for that purpose:

| Change | Gain, nats per character | Standard error |
|---|---|---|
| word classes found by exchange, available to the search | 0.0144 | 0.0014 |
| byte states found by exchange, two stages added | 0.0039 | 0.0006 |
| selectors on the calibration tables | 0.0055 | 0.0006 |
| the last two together | 0.0090 | 0.0008 |
| four atoms for plays, written by a model, with a fresh search | 0.0829 | 0.0083 |

The reserved text does not see the validation text, and what it admitted held there. States and
selectors together lowered the validation loss by 0.0113 (standard error 0.0011); the atoms for
plays lowered it by a further 0.1020 (0.0099).

**Counting against a trained mixer.** The seventeen stages of the previous chain, each predicting
alone and combined by a logistic mixer trained online by gradient descent (255 weight sets, the
learning rate chosen on the search text), read 1.4494 on the reserved text against 1.4046 for the
chain. A mixer placed on top of the chain's own outputs reads 1.4034. On these stages a simple
trained mixer does no better than counting.

## enwik8 (v1)

The first 10^8 bytes of an English Wikipedia dump, the text of the Hutter Prize and of Matt
Mahoney's Large Text Compression Benchmark, from which the reference sizes below are taken.

| Compressor | enwik8, bytes | Kind |
|---|---|---|
| gzip -9 | 36,445,248 | dictionary |
| bzip2 -9 | 29,008,736 | block sorting |
| zstd -22 --ultra | 25,405,601 | dictionary |
| xz (LZMA2, preset 9e) | 24,703,772 | dictionary |
| PPMd J1 | 21,388,296 | prediction by partial matching |
| abacus, the chain searched on Shakespeare, never on this text | 19,368,981 | counting |
| ppmonstr J | 19,055,092 | prediction by partial matching |
| abacus, a chain of 28 stages searched on the first 4 MB of this text | 18,448,752 | counting |
| lpaq9m with a dictionary preprocessor | 17,964,751 | context mixing, trained mixer |
| **abacus**, that chain with five stages added from the atoms of the second wave | **17,959,106** | counting |
| paq8px v206 | 15,849,084 | context mixing, trained mixers |
| nncp v3.2 | 14,915,298 | transformer |
| cmix v21 | 14,623,723 | context mixing |

All three archives decode to the original file. The chains for this text were searched with the
model counting throughout, which is how a compressor runs. Byte states matter more here than on
Shakespeare: one stage that reads nothing but the state of the last four bytes shortens the code
by 0.012 bits per character. The atoms written for plays turned out to carry over: the byte a
recently used word or name predicts is read by four of the 28 stages. The last five stages read
the atoms written for this text and the atoms that read back over it, and are worth 2.7% of the
file between them. Compressing takes fifteen to thirty minutes on one core and decompressing the
same. The sizes count the model description, the two word-class tables and the state tables an
archive carries. Like the other rows, they leave out the size of the program. Every atom the
28-stage chain uses is in `SPEC.md`; the 33-stage chain uses newer ones, so its archive is
certified by the round trip alone.

A chain searched from the start with every atom on offer reaches the same size with 27 stages
(17,961,007 bytes, decoded back identical). On the 4 MB the search reads it was 0.5% ahead of
the 33-stage chain; on the whole file it is 1,901 bytes behind. Chains this close are no longer
ranked by the first 4 MB of the file.

Language-modelling papers use the same file another way: fit on the first 90 MB and report bits
per character on the last 5 MB.

| What the model may do with the test text | abacus | For scale |
|---|---|---|
| read a window of it: the counts stop at the end of the fitting text | 1.62 | a 64-layer transformer trained on this split, 1.06; Transformer-XL, 0.99; GPT-2 reading it without training on it, 1.16 for the smallest model and 0.93 for the largest |
| learn from it: counting never stops | 1.36 | |

This is where the distance is. With its counts frozen the model is 0.56 bits per character behind
a transformer trained on the same text, and nearly half of that comes back the moment it is
allowed to go on counting. The frozen figure uses the atoms written for this text; before them it
was 1.75. The other figure comes from the 28-stage chain of the table above, which has none of
them.

## Speed and size (v1)

On one core of a Ryzen 9 7950X: a seventeen-stage chain trains and predicts at about 290,000
characters per second on enwik8 and faster on a small text; the Shakespeare model trains on its
megabyte and scores the validation text in 5.5 seconds, decode included. A search for a chain on
one megabyte takes 15 minutes on eleven threads. The tables are hash tables of 2^19 to 2^22
64-byte buckets per stage: 32 MB per stage on Shakespeare, 256 MB on enwik8.

## The climb (v1)

A change to v1 is a proposal judged under a strict holdout protocol: it is built in a workspace
that holds training text only, measured independently on the reserved text with a round trip, and
admitted at three standard errors. A proposal's own account of its merit decides nothing.

The first wave ran five proposers in parallel against the seventeen-stage chain:

| Proposal | Measured on the reserved text | Outcome |
|---|---|---|
| byte states learned by exchange | 0.0039 lower, standard error 0.0006 | admitted |
| selectors on the calibration tables | 0.0055 lower, standard error 0.0006 | admitted |
| backfitting the finished chain: swapping, deleting and reordering stages | 0.0018 lower, standard error 0.0006 | at the bar; not merged, to be repeated on a later chain |
| a decay rule chosen for each stage | 0.0041 lower by one way of choosing the rules, 0.0010 by another | refused: the gain depended on the procedure |
| the order of the last bits kept in each counter's state | 0.0015 to 0.0025 higher | refused |
| four atoms for plays | 0.0903 lower, standard error 0.0086 | admitted |

The selector proposal as first specified gained nothing. Its author found why (a fresh table for
each selector value starves) and proposed the backoff that made it work. The backfitting proposal
found that the first thirteen stages of the chain are a local optimum under single swaps, and
that no stage can be deleted without loss.

A second wave worked from what the first showed, that readings of the text are worth more than
changes to the counting. Twenty-seven atoms read back over the text already seen (lowered reserved
loss by 0.053 nats on Shakespeare, SE 0.0046, and 0.136 on Wikipedia, SE 0.0046, with counts
frozen), and seven atoms read encyclopedia markup and structure (worth 0.126 nats frozen, SE
0.0037, and 0.023 counting throughout, SE 0.0008).

## Abacus v2: WikiText-103

On WikiText-103 validation, v1's bit-level counting chain reached a perplexity of 113 (1.28 bits
per byte), but only by growing to 100 GB of hash tables sized stage by stage. Counting tables over
discrete byte histories cannot share statistical strength across a large vocabulary or compose
distant syntactic and topical context without running out of memory.

`abacus_v2/` is a clean architectural shift built to test whether non-neural language modeling can
break past that ceiling while keeping the core constraint intact: **no neural networks, no hidden
nonlinear activations, no backpropagation, and no SGD or Adam**.

- **Subword vocabulary.** A 16,384-token byte-level BPE tokenizer fitted strictly on training text.
- **Tier-0 exact counting and retrieval.** Variable-order sparse skip-grams (`s2_b`), word-boundary
  Kneser-Ney n-grams (`wkn4`), and causal in-document suffix-copy and Pitman-Yor caches.
- **Tier-1 closed-form and convex linear algebra.** Spectral SVD/CCA embeddings, causal multi-scale
  exponential, bilinear, and linear-attention context summaries, and exact full-batch convex or
  alternating block-convex `L-BFGS-B` readouts (`ACBL v2`, 13.7M to 13.8M parameters, `d = 384`),
  combined with the Tier-0 predictors by strictly convex causal mixtures.
- **Strict holdout and certification.** Every v2 run reads `wiki.train.tokens` (539,209,157 bytes,
  28,477 articles) and never touches `wiki.valid.tokens` or `wiki.test.tokens`. A fixed 429-article
  (8.21 MB, 1,544,352 whitespace tokens) internal gate is carved from training articles and scored
  across three lexical-overlap strata against the full 523.7 MB fit set: `raw429` (all 429
  articles), `clean387` (under 15% 12-token overlap, 7.39 MB), and `strict331` (under 5% overlap,
  6.42 MB, 1,207,177 whitespace tokens). Every arm is certified by a 24-bit integer arithmetic
  coder that encodes and decodes the full gate bit-for-bit (`RT=PASS`), verifies causality and
  streaming equivalence, and checks bit-exact CPU `fp64` determinism (`probe_max_abs_diff = 0.0`
  on every Abacus arm).

### Audited WikiText-103 v2 results

All figures below are certified whitespace-token perplexities (and bits per byte) from exact
arithmetic-coded round trips on train-only internal gates.

#### 64 MB benchmark (`wt103_v2_64m`: 58.2 MB fit, 429-article raw gate)

| Model | Whitespace PPL | Bits/byte | Notes |
|---|---:|---:|---|
| Abacus v2 (`s6_c_acbl_v2_polish`) | **133.88** | **1.3295** | ACBL v2 + sparse skip-grams + wkn4 + convex mixture, `RT=PASS`, `0.0` probe diff |
| Matched 16.0M neural Transformer | 134.71 | 1.3312 | 5,000 steps, context 512, trained on the same 58.2 MB split and certified with the same coder |

#### Calibrated nested scaling ladder (`16 MB -> 64 MB -> 539 MB`, pinned BPE, `strict331` gate)

To separate model-class scaling from data overlap, we evaluate nested fit rungs (`16 MB = 3.22M`
BPE tokens, `64 MB = 12.84M`, `539 MB = 100.01M`) under one pinned BPE tokenizer on `strict331`
against neural Transformer rulers trained cleanly on the exact same tokens.

| Rung (fit tokens) | Abacus v2 | Matched neural Transformer ruler | Comparison on `strict331` |
|---|---|---|---|
| 16 MB (3.22M) | `mix3`: **280.92** (1.5305 bpb) | 16.0M Transformer (6 epochs): 403.21 (1.6286 bpb) | Abacus leads by +68.0 millinats/B (`z = +24.2`, wins 323/331 docs) |
| 64 MB (12.84M) | `mix3`: 159.84 (1.3774 bpb); standalone `ACBL v2`: 232.27; `s2_b`: 233.17 | 16.0M Transformer (6 epochs, 9,402 steps): **107.12** (1.2688 bpb) | Transformer leads by 75.3 millinats/B (`z = -66.4`) |
| 539 MB (100.01M) | `s6b_c_acbl_v2_polish` (30.3 GB RAM): **95.59** strict (1.2379 bpb) / **87.55** clean387 (1.2140 bpb) / **66.76** raw429 (1.1406 bpb) | 33.6M Transformer (2 epochs, 24,400 steps, ctx 512): **59.63** strict (1.1097 bpb) / 57.95 clean387 / 57.10 raw429 | Transformer leads by 88.8 millinats/B on `strict331` (`z = -54.3`) |
| 539 MB sealed holdout (133 untouched `strict_confirm` docs) | `s6b_c` base: 95.89 -> with causal suffix-copy + Pitman-Yor residual discovery: **93.14** | same split base vs residual | **-2.75 PPL** (+5.49 millinats/B, `z = +12.05`, improves 126/133 docs, `RT=PASS`) |

### What the scaling diagnostics isolated

Measuring the exact nested scaling exponents `alpha_D = -Delta(log(nats/byte)) / Delta(log D)`
across the three rungs exposed two concrete walls rather than leaving the gap as a black box:

1. **A 14x capacity collapse past 64 MB.** Standalone `ACBL v2` (fixed 13.7M to 13.8M parameters,
   13.8M at 539 MB, `d = 384`) scaled at `alpha_D = 0.0996 +/- 0.0011` from 16 MB to 64 MB (519.29
   to 232.27, 1.79x steeper than sparse skip-grams `s2_b` at `0.0557`), then collapsed **13.9x** to
   `alpha_D = 0.0072 +/- 0.0004` from 64 MB to 539 MB (232.27 to 214.50). By contrast, sparse
   skip-grams stayed steady (`0.0557 -> 0.0490`, 360.64 to 233.17 to 138.45), and the 16M neural
   Transformer scaled at `0.1806 +/- 0.0021` from 16 MB to 64 MB. A fixed 384-dimensional dense
   readout saturates past 64 MB.
2. **Where the remaining 88.8 millinats/B gap to the 33.6M Transformer actually sits.** Token-level
   dissection shows that on predictable local text (`s2_b` NLL under 3.0, 30% of bytes) and exact
   phrase repeats, Abacus v2 already beats the 33.6M Transformer. More than 100% of the net deficit
   lies on high-entropy compositional positions (`s2_b >= 3.0`). That gap is already at full height
   by token positions 16 to 63 (it is not primarily a >512 context-length problem), is nearly flat
   across frequent function words and rare tail vocabulary, and peaks on two-hop semantic/entity
   retrieval and clause openings.

Three live architecture probes tested specific ways past these walls:

- **100M-state RKHS kNN retrieval.** Built an exact inverted-file index (32,768 centroids) over all
  100,010,233 fit token states. Queries ran at **0.27 ms/query** with a 64.8% hit rate and gained
  +6.49 millinats/B on clean dev. Because that fell below our pre-registered +8.0 millinats/B
  promotion threshold, the track was halted cleanly before touching the gate.
- **Hierarchical Mixture of Convex Experts (`MoCE-Tree`, live 64 MB run, pending final harvest
  audit).** Routing contexts into `K = 1` to `128` local convex leaf experts ran **12.1x faster**
  than dense full-vocabulary solves and dropped certified `strict331` perplexity by **-168.4** from
  `K = 1` (493.70) to `K = 128` (325.31, `RT=PASS`), with monotonic gains still unsaturated at
  `K = 128`. Its `K = 1` score paid a large penalty from frequency class-tree factorization (493.70
  vs 232.27 for exact full-vocabulary `ACBL v2`), directly showing why the next version must anchor
  leaf residuals onto an exact full-vocabulary base.
- **Unshared Layer-2 convex stacking.** Produced small gains at 16 MB (519.29 to 517.46 standalone;
  280.92 to 280.48 mixed) and overfitted on dev across sweeps at 64 MB, pointing away from large
  unshared second-layer readout tables toward weight-shared refinement.

### Open roadmap toward GPT-2 small (37.5)

What is solved today: v1 beats nanoGPT on 1 MB character modeling and beats PPMd and lpaq9m on
enwik8; v2 beats a matched 16M Transformer at 16 MB, edges out a 5,000-step 16M Transformer at
64 MB, cuts v1's WikiText-103 memory by more than 3x while reaching 95.59 strict (93.14 on the
sealed residual holdout), and has isolated the exact capacity and representation bottlenecks.

What is not solved yet: closing the gap from 93 to 95 down to the matched 33.6M Transformer
(59.63 strict) and down to GPT-2 small (37.5 on frozen test), or crossing paq8px (15.85 MB) and
1.06 bpc on enwik8. Nothing here claims those bars are guaranteed to fall without neural networks.
The next strictly non-neural directions under active design are:

1. **Base-anchored boosted `MoCE-Forest`.** Replace class-tree factorization with a frozen
   out-of-support log-sum-exp residual term so `K = 1` pays zero penalty while each leaf solves the
   exact 16,384-way softmax over its active support across `M` orthogonal trees (`K^M` regions),
   paired with Cholesky-whitened block QR solvers to widen `d` from 384 to 2,048+.
2. **Wider non-neural sequence representations.** Cross-factor polynomial TensorSketches, closed-form
   causal graph diffusion `(I - alpha P)^{-1} X` in one forward pass, multi-head positive-kernel
   Nystrom linear attention over unbounded documents, non-commutative block-diagonal spectral
   weighted finite automata (`CB-WFA`), and zero-parameter canonical-BPE structural masking.
3. **Weight-shared looped causal refinement.** Prelude to `R = 2..3` shared state-dependent causal
   kernel/diffusion passes (and two-pass posterior expectation re-routing) to gain multi-hop depth
   without unshared Layer-2 parameter bloat.
4. **Candidate-aware floored product-of-experts combiners.** Prevent rare-word n-gram backoff from
   vetoing semantic predictors while preserving local n-gram wins on predictable phrases.

## What it is aiming at

A list of numbers, in order, each one somebody else's published result.

| | Bar | State |
|---|---|---|
| 1 | Shakespeare validation below nanoGPT scored the same way, by three standard errors | met (v1: 1.3110 vs 1.4542) |
| 2 | enwik8 below PPMd (21,388,296 bytes) | met (v1) |
| 3 | enwik8 below lpaq9m (17,964,751) | met (v1: 17,959,106) |
| 4 | enwik8 below paq8px (15,849,084) | open |
| 5 | enwik8 test split at 1.06 bits per character, a 64-layer transformer trained on it | open (v1: 1.62 frozen, 1.36 counting on) |
| 6 | WikiText-103 test perplexity at 37.5 with counts/weights frozen: the smallest GPT-2, zero-shot | open (v1: 113 on official valid in 100 GB; v2: 95.59 strict / 87.55 clean / 66.76 raw on train-only gate, sealed residual 93.14, official valid/test untouched) |
| 7 | WikiText-103 at 17.5: the largest GPT-2 | open |

Bar 6 is counted as follows. The model reads the standard tokenized files as bytes and is fitted
on the whole training file. The perplexity is the code length of the test file divided among its
241,211 whitespace-separated tokens; 37.5 is then 0.98 bits per byte. A byte or byte-BPE model has
to spell every token, which a word-level perplexity does not ask, and it has trained on this text,
which GPT-2 had not; both are stated wherever the number is quoted.

On the official validation file with v1: a chain borrowed from Shakespeare reads 271; a chain
searched on a sample of this text, 185; that chain with four stages reading seven atoms written
for this text, 154; a chain searched from the start with those atoms on offer, 141; and a chain
searched again with two more atoms, with 100 GB of tables sized stage by stage, 113 (1.28 bits per
byte). The v1 atoms look back 65,535 bytes and keep a lexicon of the current article, where GPT-2
has four to five thousand bytes in view; with the window cut to 5,000 bytes the 154 becomes 163.

## Running it

### v1 (Rust)

```bash
cargo test
cargo build --release
mkdir -p data
curl -L -o data/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
head -c 1003854 data/shakespeare.txt > data/shakespeare.train      # the training text
head -c 892314  data/shakespeare.txt > data/shakespeare.search     # its first eight ninths

./target/release/abacus search data/shakespeare.search models/mine.txt --prior 8 --classes 64,4000 --classes 16,4000
./target/release/abacus gate   data/shakespeare.train  models/shakespeare-v4.txt --check
./target/release/abacus eval   data/shakespeare.txt    models/shakespeare-v4.txt
./target/release/abacus sample data/shakespeare.txt    models/shakespeare-v4.txt --n 700 --seed 7
./target/release/abacus compress data/enwik8 enwik8.abc models/shakespeare-v2b.txt --bits 22
./target/release/abacus decompress enwik8.abc enwik8.out
```

A v1 model file is a few `@` lines for the hand-set numbers and one context program per line.
`bench/nanogpt_eval.py` scores a nanoGPT checkpoint the way the table above describes, and
`witness/decode.py` is the independent decoder written from `SPEC.md`.

### v2 (Python and CUDA)

```bash
pip install -e ".[torch,dev]"   # use ".[dev]" if PyTorch is already installed
pytest
```

See [abacus_v2/README.md](abacus_v2/README.md) for WikiText-103 data preparation and exact
reproduction commands for `ACBL v2`, the multi-scale slope lab, matched Transformer rulers,
`MoCE-Tree`, deep convex stacking, `100M`-state RKHS retrieval, structured priors, and optional
residual discovery.
