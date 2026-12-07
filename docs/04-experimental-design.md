# Experimental Design — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Status:** Operational specification for a project that has **not started implementation**. No run in this document has been executed. No number in this document is a measurement unless it is explicitly labeled.
**Companions:** `methodology.md` (research logic) · `decision_log.md` (decision status) · `open_questions.md` (unresolved slots) · `project_roadmap.md` (when each piece is built)

---

## 0. How to use this document

This file converts the methodology into something an implementation assistant can execute. It defines:

- the experiment matrix and run identities,
- the dataset roles and manifest format,
- a **model-configuration worksheet with empty slots**,
- the training, checkpointing, and evaluation procedures,
- the correctness tests that must pass before any main run,
- the metrics and the statistical plan,
- a compute-budget worksheet and a feasibility check,
- the artifact checklist.

### 0.1 The blank-slot rule

> **A blank in this document means “not decided.” It does not mean “use the default.”**

Every configuration value that has not been chosen is written as `TBD` and linked to a question in `open_questions.md`. An implementation assistant must not fill a `TBD` silently. It must either:

1. ask the student, or
2. propose a value in `decision_log.md` with status **PROPOSED**, and wait for adoption.

This rule exists because the source record contains **no model configuration, no hyperparameters, no tokenizer settings, no split ratios, and no seed count**. Inventing them would create a fake specification.

### 0.2 Status vocabulary used here

| Status | Meaning in this document |
|---|---|
| **FIXED** | A student decision or a verified constraint. Do not change without the student. |
| **WORKING** | The current plan. It can change after measurement or advisor review. |
| **OPEN** | No decision exists. The slot is blank on purpose. |
| **CONDITIONAL** | Executed only if a stated condition holds (compute, advisor approval, Q2 decision). |
| **OUT OF SCOPE** | Explicitly excluded. Do not add it without a new decision. |

### 0.3 What is already fixed

These come from `decision_log.md` and are not re-opened here:

- Topic: block sparse attention for Bangla (D-01).
- Primary mechanism: MoBA-style top-k block selection; NSA is a reference design (D-02).
- Q1: sentence-aligned vs ruler-cut blocks at matched budget (D-03).
- Q2: does content-based selection absorb boundary sensitivity (D-04).
- Q3: matched EN↔BN attention forensics (D-05).
- Core arms: dense, MoBA-ruler, MoBA-aligned (D-06).
- Block size 512, top-k 3, context 8,192 (D-07).
- Aligned-block rule: greedy sentence accumulation, target 512, range [410, 614], whole sentences atomic (D-08).
- Matching by average block size and tokens attended; report distribution (D-09).
- Block formation fixed, selection dynamic (D-10).
- Model sizes 30M and 125M (D-16); 2–4B tokens each (D-17); six main runs (D-18). **Superseded by D-57 (2026-12-05): three 30M runs × 500M tokens; 125M dropped to future work.**
- Home PC for preprocessing/toy; lab RTX 3060 for main runs, 6–7 h/day (D-20).
- IndicCorp v2 primary; VĀCASPATI complement (D-22, D-23).
- RULER-Bn synthetic benchmark, 2K–64K, depth × length (D-30, D-31).
- Research prototypes, not a chatbot (D-36).
- Wall-clock efficiency reporting (D-50).

### 0.4 What is not fixed

At minimum: model architecture, tokenizer, optimizer settings, batch size, seeds, split ratios, packing, Q2 arms, matching procedure, benchmark task list, Q3 anchor, success thresholds. Details in `open_questions.md`.

---

## 1. Experiment matrix

### 1.1 The six committed runs

The core matrix is three arms × two sizes. Run IDs below are **templates**; the final registry ID includes the seed and config hash (§2).

| Run ID (template) | Arm | Params | Attention | Block formation | Block size `B` | Selected blocks `k` | Context | Tokens | Seeds | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense-30m` | Dense twin | ~30M | Full causal | none | — | all | 8,192 | **500M** (D-57) | 0 (single run, D-57) | CONFIG READY |
| `ruler-30m` | MoBA-ruler | ~30M | Top-k block gate | Fixed every `B` tokens | 512 | 3 total (own + 2) ⚠️ Q-23 | 8,192 | **500M** (D-57) | 0 (single run, D-57) | CONFIG READY |
| `align-30m` | MoBA-aligned | ~30M | Top-k block gate | Greedy sentence accumulation | mean ≈512, range [410, 614] | 3 total (own + 2) ⚠️ Q-23 | 8,192 | **500M** (D-57) | 0 (single run, D-57) | BLOCKED: variable-block kernel (D-59) |
| `dense-125m` | Dense twin | ~125M | Full causal | none | — | all | 8,192 | ~~2–4B~~ | — | **DROPPED — future work (D-57)** |
| `ruler-125m` | MoBA-ruler | ~125M | Top-k block gate | Fixed every `B` tokens | 512 | 3 total (own + 2) | 8,192 | ~~2–4B~~ | — | **DROPPED — future work (D-57)** |
| `align-125m` | MoBA-aligned | ~125M | Top-k block gate | Greedy sentence accumulation | mean ≈512, range [410, 614] | 3 total (own + 2) | 8,192 | ~~2–4B~~ | — | **DROPPED — future work (D-57)** |

**Matching invariants.** Within a size, all three runs must share:

- parameter count (to within a reported tolerance, TBD),
- tokenizer (same frozen files and hash),
- training corpus and document order (same manifest hash),
- token budget (same number of tokens seen),
- context length,
- batch size in tokens,
- learning-rate schedule, warmup, optimizer, weight decay, gradient clipping,
- precision and gradient-checkpointing setting,
- evaluation checkpoints and prompts,
- seed set.

If any invariant cannot be held, the run registry records the deviation and the thesis reports it. **A deviation is not silently absorbed.**

### 1.2 What each comparison answers

| Comparison | Answers | Main confound to control |
|---|---|---|
| `align` vs `ruler` at same size | Q1: does sentence alignment help at matched budget? | average block size, tokens attended, segmentation quality |
| `dense` vs `ruler` at same size | Claim A / mechanism cost: what does gating lose or gain? | attention budget (dense sees all tokens) |
| `dense` vs `align` at same size | best-case sparse arm vs full attention | same |
| 30M vs 125M for each arm | does the effect persist with scale? | only two points; do not overfit a “law” |
| `align`/`ruler` at multiple `k` (conditional) | Q2: does gate strength absorb boundary sensitivity? | training distribution at `k=3`; off-distribution evaluation |

### 1.3 Conditional and optional experiments

None of these are committed. Each has an explicit trigger.

| ID | Experiment | Purpose | Extra runs | Trigger / condition | Status |
|---|---|---|---|---|---|
| X-Q2-A | Gate-strength inference sweep on the six trained models: evaluate at `k = 0, 1, 2, 3, 5, all` | Cheap test of whether the alignment gap shrinks as `k` grows | 0 new runs | Always possible; off-distribution caveat | CONDITIONAL |
| X-Q2-B | Static gate-off arms: own block + 2 fixed previous blocks, at both boundary rules | Clean 2×2 boundary × gate design | +4 runs (both sizes) or +2 (30M only) | Q-18 decision; compute available | CONDITIONAL |
| X-Q2-C | Full 2×2 training matrix (static/gated × ruler/aligned) | Strongest Q2 identification | +4 runs if gated arms reused | Advisor requires full identification | CONDITIONAL |
| X-BS | Block-size sweep: 128, 256, 512, 1024 at 30M | Does the Q1 effect depend on granularity? | up to +4 runs | Time after core six | CONDITIONAL |
| X-K | Top-k sweep training: `k = 1, 2, 5` at 30M | Gate-strength training effects, not just inference | up to +3 runs | Q2 or reviewer request | CONDITIONAL |
| X-HYB | 90% sparse → 10% full hybrid on the sparse arms | Stability/quality recovery check | +2 runs (replace core sparse arms? no — separate) | Sparse training instability observed | CONDITIONAL |
| X-16K | Continue best sparse arm 8K→16K with RoPE/YaRN | Long-context extension demonstration | +1–2 runs | Core six complete and time remains | CONDITIONAL |
| X-STRETCH | 300–500M model, 6–12B tokens | Stronger scaling point | +1 run | Extra GPU time; D-19 | CONDITIONAL |
| X-SEED | Extra training seeds for main arms | Variance estimate | +N runs | Q-36 decision; compute | CONDITIONAL |

**Rule:** the six core runs are the thesis commitment. Optional runs must never delay them, and no optional run may be reported as if it were part of the pre-registered core.

### 1.4 Explicitly out of scope

- Full NSA three-branch implementation (reference only).
- 1M-token context training.
- Instruction tuning / SFT as a core requirement (optional; D-14).
- A production chatbot or API (D-36).
- Multilingual training beyond the EN control needed for Q3.
- Custom CUDA/Triton kernel development beyond adapting existing kernels. If existing kernels cannot support aligned blocks efficiently, that becomes an efficiency finding, not a kernel-engineering thesis.

---

## 2. Run registry and naming

### 2.1 Run ID template

```
{size}-{arm}-s{seed}-{config_hash8}
```

Examples (illustrative only):

```
030m-dense-s0-a1b2c3d4
030m-ruler-s0-a1b2c3d4
030m-align-s0-a1b2c3d4
125m-dense-s0-e5f6a7b8
125m-ruler-s0-e5f6a7b8
125m-align-s0-e5f6a7b8
```

`config_hash8` is the first eight hex characters of the SHA-256 of the resolved config file **after** all `TBD`s are filled. It changes whenever a training-relevant value changes. This prevents two runs from being compared when their “same” configuration differs silently.

### 2.2 Required registry fields

The run registry is a machine-readable file (CSV or JSONL) plus a human-readable table. Every run, including failed runs, gets an entry.

| Field | Type | Why |
|---|---|---|
| `run_id` | string | Unique identity |
| `status` | enum: planned / running / paused / completed / failed / aborted | Lifecycle |
| `arm` | dense / ruler / aligned / static-ruler / static-aligned / ablation | Analysis grouping |
| `size_label` | 30m / 125m / other | Reporting |
| `param_count_actual` | integer | Verify the size target |
| `seed` | integer | Reproducibility |
| `config_path` | path | Exact configuration |
| `config_hash` | hex | Comparability |
| `git_commit` | hex | Code version |
| `dataset_manifest_hash` | hex | Data version |
| `tokenizer_hash` | hex | Tokenizer version |
| `train_tokens_planned` | integer | Budget |
| `train_tokens_seen` | integer | Actual |
| `context_length` | integer | 8,192 for core |
| `block_size` | integer or `aligned-mean` | Mechanism |
| `top_k` | integer | Mechanism |
| `batch_tokens` | integer | Optimization |
| `learning_rate_peak` | float | Optimization |
| `hardware` | string | GPU model, memory |
| `software` | string | PyTorch/CUDA/kernel versions |
| `started_at` / `ended_at` | timestamp | Duration |
| `wall_clock_hours` | float | Compute accounting |
| `checkpoint_dir` | path | Artifacts |
| `final_val_loss` | float | Result |
| `best_val_loss` | float | Result |
| `notes` | string | Deviations, failures |

### 2.3 Status transition rules

- `planned → running` only after the pre-flight gate (§5.1) passes.
- `running → paused` at the end of a lab day; `paused → running` only after a resume verification (§5.5).
- `running → failed` on NaN/Inf that survives the recovery procedure; the last good checkpoint is recorded.
- `completed` requires the planned token budget or an explicitly recorded early-stop decision.
- A run that is restarted from scratch gets a **new** `run_id`; it does not overwrite the failed entry.

### 2.4 The comparison set

A comparison is valid only if the registry shows the same `dataset_manifest_hash`, `tokenizer_hash`, and matched optimization fields. The analysis script must refuse to compare runs that violate this, unless the analyst explicitly overrides with a written reason.

---

## 3. Data specification

### 3.1 Source table

| Role | Source | Access / license | Verified status | Used for training? | Used for evaluation? |
|---|---|---|---|---|---|
| Primary pretraining | `ai4bharat/IndicCorpV2`, subset `ben_Beng` | CC-0, public | ✅ downloaded + packed on the lab (2026-12-06): 1.11B tokens | Yes (train split) | Yes (held-out val/test documents) |
| Long-document complement | `Vacaspati/Vacaspati` | MIT, gated | ✅ card verified; **not used in the 4-week window (D-57)** | Not yet (future work) | Yes, held-out long-doc pool |
| Benchmark haystack | Bangla Wikipedia, Banglapedia, VĀCASPATI excerpts | source-specific; verify | ✅ sources exist; decontamination required | **No** | Yes, benchmark only |
| Evaluation anchor | bnContextQA (`github.com/labiba02/bnContextQA`) | no license file found | ✅ repo checked; permission pending | **No** | Yes, ≤5.3K natural QA |
| Short-context sanity | hishab public eval sets (`boolq_bn`, `commonsenseqa-bn`, `openbookqa-bn`, `piqa-bn`) | verify per set | ✅ public as recorded | **No** | Yes |
| English control | SlimPajama-627B sample or `allenai/c4` English | SlimPajama unverified (HTTP 401 via tool); C4 license to verify | ❓ Q-14 | Possibly, for EN twins only | Yes, Q3 inputs |
| English anchor texts | English Wikipedia | CC-BY-SA; verify | ✅ generally available | No | Yes, Q3 inputs |

**IndicCorp is downloaded and packed (2026-12-06); the other rows are not yet on disk.** “Verified” means the card/repository was checked, not that the data is on disk.

### 3.2 Splits and roles

Splits are **by document**, never by random chunk (D-46).

| Split | Contents | Used for | Notes |
|---|---|---|---|
| `train` | IndicCorp + VĀCASPATI documents, deduplicated | Parameter updates | Never overlaps val/test |
| `val` | Held-out documents | Hyperparameter/checkpoint selection | Long-doc subset included |
| `test` | Held-out documents, touched once at the end | Final reported loss/perplexity | Never used for tuning |
| `longdoc_test` | Documents ≥32K tokens, disjoint from train/val | Trailing loss, long-context perplexity | Minimum count TBD (Q-28) |
| `bench_haystack` | Wikipedia/Banglapedia/VĀCASPATI excerpts | RULER-Bn haystack | Decontaminated against train/test |
| `forensics_bn` | Bangla Wikipedia/news samples | Q3 attention extraction | Token-matched with EN |
| `forensics_en` | English Wikipedia/news samples | Q3 attention extraction | Token-matched with BN |

**Split ratios are not fixed** (Q-25). They must guarantee enough validation/test tokens and a long-document pool. A ratio that leaves fewer than the planned evaluation tokens is invalid even if it is conventional.

### 3.3 Manifest schema

Every document gets one JSONL record. The manifest is versioned and hashed; the hash goes into every run registry entry.

```json
{
  "doc_id": "indiccorp-ben-000000001",
  "source": "indiccorp_v2/ben_Beng",
  "source_revision": "TBD",
  "split": "train",
  "license": "CC-0",
  "text_path": "shards/train/00000.jsonl.gz",
  "line_index": 17,
  "char_count": 4821,
  "token_count": null,
  "content_sha256": "...",
  "minhash_signature": "...",
  "lang_score": null,
  "script_ratio_beng": null,
  "n_sentences": null,
  "flags": []
}
```

`token_count` is `null` until the tokenizer is frozen. A second manifest pass fills token counts without changing document identity.

### 3.4 Preprocessing stages and acceptance checks

| Stage | Operation | Output | Acceptance check |
|---|---|---|---|
| P1 | Download and checksum | raw shards | Row counts match the card within a recorded tolerance |
| P2 | Unicode NFC normalization | normalized text | Idempotence test; sample audit |
| P3 | Script/language filtering | filtered docs | Reject rate recorded; false-reject sample audit |
| P4 | Boilerplate removal | cleaned text | Manual sample of 100 docs; no content loss |
| P5 | Sentence segmentation | sentence spans | ~200-sentence audit; error rate recorded (Q-49) |
| P6 | Exact + MinHash dedup | deduplicated docs | Duplicate rate before/after; threshold recorded (Q-26) |
| P7 | Document assembly and splitting | train/val/test manifests | No `doc_id` crosses splits; counts reported |
| P8 | Length histogram | stats | Long-doc pool identified (Q-28) |
| P9 | Tokenizer training and freeze | tokenizer files + hash | Fertility audit (Q-29); round-trip test |
| P10 | Tokenization and packing | token shards | Token count per split; no truncation without flag |
| P11 | Contamination scan | report | n-gram overlap below threshold (Q-27) |
| P12 | English control preparation | EN shards | Token count matched; license recorded |

**Ordering dependency:** P5 (segmentation) must precede P10 for the aligned arm, because aligned blocks are built from sentence spans. If the tokenizer changes, P9–P12 repeat. P5 should not be re-run with different rules between arms.

### 3.5 Dedup and contamination

- **Within-corpus dedup:** exact hash match plus MinHash near-duplicate detection. Threshold and shingle size are open (Q-26).
- **Cross-split dedup:** no document may appear in two splits; near-duplicates across splits are removed from the later split.
- **Benchmark decontamination:** the haystack must not contain training or test documents; needles must not appear in training text; n-gram overlap is measured and reported (Q-27).
- **bnContextQA:** evaluation only, never training. Its passages must not be used as RULER-Bn haystack if that would create an evaluation-to-evaluation overlap that confuses the two benchmarks.
- **Failure rule:** if contamination is found, remove documents from **training**, not from the benchmark. Removing benchmark items to protect a contaminated model is not acceptable.

### 3.6 Packing policy — open (Q-24)

Language-model training packs documents into fixed-length sequences. The choice affects what “long context” means.

| Option | Description | Advantage | Risk |
|---|---|---|---|
| A. Document-only windows | One document per 8K sequence; pad/drop shorter ones | Clean document boundaries; no cross-doc attention | Wastes tokens; many Bangla docs may be short |
| B. Packed with document masks | Multiple docs per sequence; attention masked across docs | Efficient; clean boundaries if implemented correctly | Mask bugs; kernel complexity |
| C. Concatenate with separators | Multiple docs per sequence, attention allowed across them | Simple; maximizes token use | Model learns artificial cross-doc attention; confounds long-context evaluation |

**No choice is made.** The thesis must state the policy and, if C is used, acknowledge the confound. For RULER-Bn, the haystack is a single synthetic document, so the packing policy does not change the benchmark input, but it does change what the model learned.

### 3.7 Token-budget arithmetic

The budget is **500M tokens per model** (D-57, superseding the earlier 2–4B/D-17 after measured throughput). The exact number is identical across arms.

```
tokens_per_step = batch_sequences × context_length
steps = total_tokens / tokens_per_step
```

If the corpus does not contain enough unique tokens after dedup, do not silently repeat data for multiple epochs. Report the number of epochs; repetition changes the interpretation.

### 3.8 Long-document pool

- Target: documents ≥32K tokens for trailing-loss and long-context perplexity evaluation (D-47).
- Sources: VĀCASPATI literary texts; concatenated news only if natural long documents are insufficient, and clearly labeled as artificial.
- Minimum count is open (Q-28). A pool of a few dozen documents is too small for a stable estimate; the thesis must report the count and the confidence interval.
- The pool is disjoint from training and from the benchmark haystack.

### 3.9 English control

- Purpose: Q3 matched-language attention comparison; optionally, an English dense/sparse twin if compute allows (not in the core six).
- Matching: token count, context length, domain (Wikipedia vs Wikipedia; news vs news), and document count.
- The tokenizer differs by language; report fertility and use relative attention statistics (entropy, Gini) rather than raw mass where possible.
- **SlimPajama is unverified** (HTTP 401 through the tool). Check in a browser; if unavailable, use C4 English and record the change (Q-14).

---

## 4. Model configuration worksheet

### 4.1 Size targets

| Label | Target parameters | Tolerance | Exact count | Status |
|---|---|---|---|---|
| 30M | ~30,000,000 | TBD | **32,119,296** (as built) | **FROZEN** — `configs/training/real_*.yaml` |
| 125M | ~125,000,000 | TBD | TBD | DROPPED — future work (D-57) |

“Approximately” is not a specification. Before the first main run, the exact parameter count must be computed from the chosen configuration and recorded. The tolerance (for example, ±5%) is itself an open decision (Q-32).

### 4.2 Architecture slots

Every row is `TBD` unless a decision log entry says otherwise. **The 30M row is now frozen (2026-12-05) in `configs/training/real_ruler_30m.yaml` / `real_dense_30m.yaml`**: Llama-style decoder, L=6, d_model=512, H=8 (d_head=64), MHA, d_ff=1024 GELU, RMSNorm pre-norm, no bias, tied embeddings, RoPE θ=10000, dropout 0.0, V=32,000 (frozen metaspace tokenizer, `<pad>/<bos>/<eos>/<unk>` = 0/1/2/3), bf16, gradient checkpointing on, fused Triton attention. The table below is the original worksheet; do not re-open frozen rows without a new decision entry.

| Slot | Symbol | Candidate options | Decision | Notes |
|---|---|---|---|---|
| Architecture family | — | Llama-style decoder; GPT-2-style decoder; custom | TBD | Must be identical across arms |
| Layers | `L` | integer | TBD | Determines params with `d_model` |
| Model width | `d_model` | integer | TBD | |
| Attention heads | `H` | integer | TBD | `d_head = d_model / H` |
| Head dimension | `d_head` | derived | TBD | |
| Attention variant | — | MHA / GQA / MQA | TBD | GQA changes KV cache and selection sharing; MHA simpler |
| FFN hidden size | `d_ff` | integer or multiplier | TBD | SwiGLU vs GELU changes parameter count |
| FFN activation | — | SwiGLU / GELU / ReLU | TBD | |
| Normalization | — | RMSNorm / LayerNorm | TBD | |
| Norm placement | — | pre-norm / post-norm | TBD | Pre-norm is the modern default but is still a choice |
| Bias terms | — | yes / no | TBD | |
| Tied embeddings | — | yes / no | TBD | Strongly affects 30M parameter budget with a 32K vocab |
| Position encoding | — | RoPE / learned / ALiBi | TBD | RoPE is the literature default; YaRN for extension |
| RoPE theta | `θ` | numeric | TBD | |
| Context length | `n` | 8,192 | **FIXED** (D-07, D-15) | |
| Dropout | `p` | numeric | TBD | Pretraining often 0.0; must be matched |
| Vocabulary size | `V` | ~32K proposed (D-28) | TBD (Q-33) | |
| Special tokens | — | BOS/EOS/PAD/UNK | TBD | |
| Precision | — | BF16 / FP16 / FP32 | TBD | BF16 on RTX 3060; GTX 1660 lacks BF16 |
| Gradient checkpointing | — | on / off / partial | TBD | Needed for 8K on 12 GB |
| Flash-attention kernel | — | which implementation/version | TBD | Must be tested on both GPUs |

### 4.3 Parameter-count formula

For a decoder-only transformer with vocabulary `V`, width `d`, `L` layers, FFN hidden `f`, and multi-head attention:

```
embedding parameters      = V · d
per-layer attention       = 4 · d²          (W_Q, W_K, W_V, W_O)
per-layer FFN             = 2 · d · f       (up-projection + down-projection)
per-layer norms           ≈ 2 · d to 4 · d  (small; include for exactness)
final norm                ≈ d
LM head                   = V · d           (0 if embeddings are tied)
```

So:

```
N ≈ V·d + L·(4d² + 2df) + small terms + (V·d if untied)
```

For SwiGLU, the FFN has an extra gate projection, roughly `3·d·f` instead of `2·d·f`, depending on the exact hidden size.

**Illustrative arithmetic only — not a proposed configuration.** With `V = 32,000`, `d = 512`, `L = 6`, `f = 4d = 2,048`, tied embeddings:

```
embedding        = 32,000 × 512           = 16.38M
per layer        = 4×512² + 2×512×2,048   = 1.05M + 2.10M = 3.15M
6 layers         = 18.9M
total            ≈ 35.3M
```

With `V = 32,000`, `d = 768`, `L = 13`, `f = 4d = 3,072`, tied embeddings:

```
embedding        = 24.58M
per layer        = 4×768² + 2×768×3,072   = 2.36M + 4.72M = 7.08M
13 layers        = 92.0M
total            ≈ 116.6M
```

These are arithmetic demonstrations. **Do not adopt these values.** The actual configuration must be chosen to hit the target counts, with the tokenizer vocabulary known, and then verified by instantiating the model and counting parameters.

### 4.4 Memory worksheet

Training memory has four components:

```
weights            ≈ N × bytes_per_weight
gradients          ≈ N × bytes_per_gradient
optimizer states   ≈ N × bytes_per_optimizer_state
activations        ≈ f(batch_tokens, n_layers, d_model, checkpointing)
```

For mixed-precision AdamW with FP32 master weights and two moments, a common accounting is:

```
weights (BF16)          2 bytes/param
gradients (BF16)        2 bytes/param
master weights (FP32)   4 bytes/param
Adam m (FP32)           4 bytes/param
Adam v (FP32)           4 bytes/param
------------------------------------
subtotal               16 bytes/param
```

So a 125M model needs roughly **2.0 GB** for model + optimizer state before activations; a 30M model needs roughly **0.5 GB**. Activations at 8K context can dominate and must be measured, not guessed. Gradient checkpointing trades compute for memory. The 12 GB RTX 3060 budget must include the CUDA context, kernel workspace, and fragmentation.

**Acceptance rule:** the chosen configuration must complete a 100-step training run at 8K on the lab RTX 3060 without OOM, with the planned effective batch size, before M6 starts. If it cannot, reduce micro-batch size and increase gradient accumulation; if it still cannot, the model configuration or context must change, and that is a recorded decision.

### 4.5 Tokenizer slots (Q-33)

| Slot | Options | Decision | Notes |
|---|---|---|---|
| Library | HF `tokenizers`; SentencePiece; custom | **FROZEN: HF `tokenizers`, metaspace** (2026-12-05) | artifact at `data/processed/tokenizer/` |
| Algorithm | BPE / unigram | **BPE (metaspace)** | D-28 says BPE |
| Vocabulary size | ~32K proposed | **32,000** | Affects embedding parameters and fertility |
| Initial alphabet | bytes / characters / graphemes | TBD | Grapheme initialization is the BengaliBPE recommendation; implementation cost |
| Normalization | NFC | **FIXED** for Bangla text (D-27) | Must match preprocessing |
| Byte fallback | yes / no | TBD | Affects UNK behavior |
| Special tokens | BOS/EOS/PAD/UNK/… | TBD | Must be excluded or included consistently in loss |
| Merge rules | learned / morphology-aware | TBD | Morphology-aware merges are a research component, not a default |

The tokenizer must be trained on the **training split only**, then frozen. Training it on validation/test text leaks information. Record the training sample size and seed.

### 4.6 Position encoding and context

- Main context: 8,192 tokens (D-15).
- Position encoding must support at least 8K. If RoPE is used, the base frequency and any scaling must be recorded.
- Optional 16K continuation uses a documented extension method (RoPE/YaRN-style). It is a separate conditional run, not part of the core six (Q-38).
- Do not claim 32K or 64K capability for the thesis models. RULER-Bn fills those cells with external open models (D-49).

### 4.7 Configuration freeze

Before the first core run:

1. Fill every architecture slot.
2. Instantiate the model and count parameters.
3. Run the correctness tests in §7.
4. Run a 100-step memory/throughput check at 8K.
5. Write the resolved config to a file.
6. Hash it.
7. Record the hash in `decision_log.md` and in every run registry entry.

Any later change to a training-relevant value creates a new config hash and invalidates comparability with earlier runs.

---

## 5. Training procedure

### 5.1 Pre-flight gate

A run may start only if **all** of the following are true:

- [ ] Dataset manifest is frozen and hashed.
- [ ] Tokenizer is frozen and hashed.
- [ ] Config file is complete (no `TBD` in training-relevant fields) and hashed.
- [ ] Code commit is recorded.
- [ ] Unit tests T1–T9 (§7) pass on the target hardware.
- [ ] Dense equivalence test passes within tolerance.
- [ ] Causality leak test passes.
- [ ] Checkpoint/resume test passes.
- [ ] 100-step OOM/throughput check passes at 8K.
- [ ] Evaluation harness runs end-to-end on a tiny model.
- [ ] Run registry entry exists with status `planned`.
- [ ] Disk space for checkpoints and logs is available.

If any box is unchecked, the run does not start. “We will fix it during training” is not allowed for correctness tests.

### 5.2 Launch checklist

- Set the seed explicitly.
- Log the full resolved config, git commit, dataset manifest hash, tokenizer hash, GPU model, driver, CUDA, PyTorch, and kernel versions.
- Log the exact command line.
- Write logs to a run-specific directory, not a shared file.
- Enable periodic validation at a fixed token interval (not a fixed wall-clock interval).
- Enable checkpointing at a fixed step interval (Q-37).
- Start with a short warmup and verify the loss is finite for the first 20 steps.

### 5.3 Initialization sanity

At step 0, a randomly initialized language model should have average loss close to `ln(V)` (the uniform distribution over the vocabulary), modulo token-frequency effects and the exact initialization. A loss far from this value indicates a bug in the loss, labels, masking, or vocabulary.

Record:

- initial loss,
- loss after 10 steps,
- gradient norm,
- learning rate,
- tokens/sec,
- peak memory.

### 5.4 Monitoring dashboard

Log at every step (or every N steps):

| Metric | Why |
|---|---|
| Training loss | Basic progress |
| Learning rate | Schedule correctness |
| Gradient norm (pre-clip) | Stability |
| Tokens/sec | Throughput and budget tracking |
| Peak memory | OOM risk |
| Attention/gate statistics (sparse arms): mean selected-block distance, gate entropy, own-block share | Detect degenerate gating |
| NaN/Inf count | Fail fast |
| Validation loss at intervals | Quality and overfitting |

**Degenerate-gate alarm:** if the gate selects only the own block and its immediate neighbor for most queries, or if the selected-block distance collapses to zero, the model may be ignoring long-range blocks. This is a diagnostic, not automatically a failure, but it must be investigated and reported.

### 5.5 Checkpoint and resume

Checkpoint contents:

- model weights,
- optimizer state (both moments),
- learning-rate scheduler state,
- gradient scaler state if FP16,
- current step and tokens seen,
- data loader position / shard index / sample index,
- RNG states (Python, NumPy, PyTorch, CUDA),
- config hash and git commit.

Rules:

- Write atomically (temporary file, then rename) to avoid corrupt checkpoints.
- Keep at least the last two checkpoints plus the best-validation checkpoint plus the final checkpoint.
- Record a checksum for each checkpoint.
- Back up to a second physical disk or remote storage if available.
- Test resume before the main runs: stop at step X, resume, and verify the loss curve continues within a small tolerance for the next 100 steps.

**Resume verification:** after loading, check that `tokens_seen`, step, and data position match the checkpoint metadata. A resume that silently restarts the data loader at the beginning is a data-order bug.

### 5.6 Daily lab routine (6–7 hours/day)

A suggested routine, not a decision:

1. Start the machine and verify GPU health and free disk.
2. Resume the run from the last checkpoint; verify step/tokens.
3. Run for the available window.
4. At the end of the window, stop cleanly and write a final checkpoint.
5. Copy the log and checkpoint metadata to the project record.
6. Run any scheduled evaluation that fits in the remaining time.
7. Record wall-clock hours and tokens seen in the registry.

Never leave a run to be killed by shutdown without a checkpoint. If the lab policy forces a shutdown, set the checkpoint interval so the loss is bounded.

### 5.7 Failure handling

| Failure | Immediate action | Record |
|---|---|---|
| NaN/Inf loss | Stop; inspect the step; restore last good checkpoint; reduce LR or adjust precision only with a recorded decision | Incident log, config change |
| OOM | Reduce micro-batch, increase accumulation; if still OOM, reduce context or model; record | Memory note, config change |
| Corrupt checkpoint | Fall back to previous checkpoint; verify checksum | Incident log |
| Data loader error | Stop; fix; resume from checkpoint; verify no skipped/duplicated shard | Data log |
| Hardware/driver crash | Restart; resume; verify | Incident log |
| Disk full | Stop; archive old checkpoints; never delete the only copy of the best checkpoint | Storage log |

### 5.8 Matched-training audit

Before interpreting results, produce an audit table:

| Field | dense-30m | ruler-30m | align-30m | dense-125m | ruler-125m | align-125m |
|---|---|---|---|---|---|---|
| Params actual | | | | | | |
| Tokenizer hash | | | | | | |
| Manifest hash | | | | | | |
| Tokens seen | | | | | | |
| Batch tokens | | | | | | |
| Peak LR | | | | | | |
| Schedule | | | | | | |
| Warmup | | | | | | |
| Weight decay | | | | | | |
| Grad clip | | | | | | |
| Precision | | | | | | |
| Seed(s) | | | | | | |
| Eval steps | | | | | | |

Any mismatch is a finding, not a footnote. If the sparse arms required a smaller micro-batch, the effective batch must still match through gradient accumulation, and that must be recorded.

---

## 6. Evaluation procedures

### 6.1 Checkpoint selection

Two checkpoints are evaluated for every run:

- **final** checkpoint at the planned token budget,
- **best-validation** checkpoint.

The **primary** result should be the final checkpoint at matched tokens, because best-validation selection can favor one arm and complicate comparison. Best-validation is reported as a secondary result. This is a 💡 recommendation, not a decision; it must be pre-registered.

Do not evaluate many checkpoints and report the best test score. That is test-set selection.

### 6.2 Language-model loss and perplexity

- Compute token-level cross-entropy on held-out documents.
- Report the **token-weighted average** loss, not the average of per-document averages (which overweights short documents).
- State whether special tokens are included; exclude padding and ignore-index tokens.
- Report loss in nats/token. Perplexity = `exp(loss)`.
- Report per-domain breakdown (news vs literary vs Wikipedia) where the metadata allows.
- Report the number of tokens and documents evaluated.
- Use the same evaluation windows and batch size for all arms.

### 6.3 Trailing loss

Trailing loss isolates the ability to use distant context.

Definition (proposed; exact suffix length is open, Q-30):

```
For each document d with length >= n:
  take the last L_trail tokens (e.g., 512 or 1,024)
  compute loss only on those tokens
  with the preceding context available to the model
Average over documents, token-weighted.
```

Report:

- suffix length,
- minimum document length,
- number of documents,
- whether the context was truncated to 8K,
- the same metric for the dense twin.

A trailing-loss gap that appears only at long suffixes is the signal the thesis is looking for.

### 6.4 Long-document sliding-window perplexity

For documents longer than the context window:

- Slide an 8K window with a fixed stride.
- Compute loss only on the non-overlapping “new” tokens of each window (standard practice) or on the full window with overlap; state which.
- Report stride and overlap.
- Do not let windows cross document boundaries.

The stride is a parameter; it must be the same for all arms and reported.

### 6.5 RULER-Bn evaluation

For each model and each cell `(length, depth, task, seed)`:

1. Build the prompt from the frozen generator with the frozen seed.
2. Use a fixed decoding configuration. For exact retrieval, greedy decoding is the default proposal; if sampling is used, fix temperature/top-p and the number of samples.
3. Extract the answer with the frozen scorer.
4. Score exact match / F1 / numeric match / “none” detection as appropriate.
5. Record the raw output for audit.

Aggregation:

- Per-task accuracy at each length.
- Average over tasks at each length.
- Depth × length heatmap per task and averaged.
- Effective context length at the pre-specified threshold.
- Wilson confidence intervals for per-cell proportions.
- Number of examples per cell (≥20, D-49).

**Prompt sensitivity:** the prompt template is part of the benchmark. Freeze it, version it, and release it. A model that fails because of an unusual prompt is a benchmark-validity problem, not a model result.

### 6.6 Short-context sanity suite

- Use the same prompt format and few-shot setting for all arms.
- Report per-task accuracy, not only an average.
- Verify licenses and formats before use (Q-43).
- Include at least one task that is not multiple-choice, if available, to avoid format overfitting.
- Report chance baselines.

### 6.7 Attention forensics (Q3)

Procedure:

1. Select matched Bangla and English documents by token count, domain, and document count.
2. Run the model in evaluation mode with attention extraction enabled.
3. Extract per-layer, per-head statistics **streaming**, not full matrices, to control memory.
4. Store: entropy, Gini, top-p mass, effective support, positional histogram, top-k token identities, and per-head pattern features.
5. Repeat for multiple documents and report distributions, not single examples.
6. Compare Bangla vs English with matched token counts and relative metrics.
7. For the thesis twins, repeat at 30M and 125M to see whether the pattern is scale-dependent.

Do not claim that attention statistics explain behavior causally. They are descriptive and correlational unless an intervention is run.

### 6.8 Efficiency measurement

Measure on the actual hardware, with the actual kernel, at the actual context lengths.

| Measurement | Procedure | Report |
|---|---|---|
| Prefill latency | Forward pass on a prompt of length `n`; warmup; repeat; CUDA events | Median, IQR, tokens/sec |
| Decode latency | Generate `m` tokens; measure per-token time | Median, IQR, tokens/sec |
| Attention forward/backward | Isolated kernel timing at `n` = 2K, 4K, 8K, 16K | ms, speedup vs dense |
| Peak memory | `torch.cuda.max_memory_allocated` and reserved | GB |
| End-to-end training step | Full forward/backward/optimizer step | ms, tokens/sec |
| Padding/overhead | Aligned-block padding and gather/scatter cost | % of time |

Rules:

- Report batch size, sequence length, precision, kernel version, GPU, driver, and CUDA version.
- Separate prefill and decode; do not average them into one “speedup.”
- Use wall-clock, not FLOPs-only (D-50).
- Repeat at least 5 times after warmup; report variance.
- If a kernel is unavailable on the GTX 1660, say so; do not extrapolate from the RTX 3060 without labeling it.

### 6.9 Block and gate diagnostics

For the sparse arms, report:

- block-size distribution (mean, median, min, max, standard deviation, percentiles),
- oversized-block count and size,
- number of blocks per document,
- effective sparsity: `1 − (tokens attended / context length)`,
- padding overhead,
- gate entropy per layer/head,
- selected-block distance distribution,
- own-block share,
- frequency of selecting the first block / last block / global blocks,
- correlation between gate entropy and loss/retrieval (exploratory).

These diagnostics are how the thesis distinguishes “alignment helped” from “alignment changed the effective budget.”

### 6.10 Metric table and primary/secondary status

Primary metrics are **not yet fixed** (Q-30). The table records candidates.

| Metric | Definition | Unit | Candidate status | Notes |
|---|---|---|---|---|
| Validation loss | Token-weighted CE on val | nats/token | Primary candidate | Same tokenizer across arms |
| Test loss | Token-weighted CE on test | nats/token | Primary candidate | Touched once |
| Perplexity | `exp(loss)` | — | Secondary | Tokenizer-dependent |
| Trailing loss | CE on last `L_trail` tokens | nats/token | Primary candidate | Long-context signal |
| Long-doc PPL | Sliding-window PPL | — | Secondary | Report stride |
| RULER-Bn average | Mean over tasks at each length | accuracy | Primary candidate | Depth × length |
| RULER-Bn per-task | Per-task accuracy | accuracy | Secondary | No cherry-picking |
| “None” detection | Correct rejection rate | accuracy | Secondary | Guards guessing |
| Short-context suite | Per-task accuracy | accuracy | Secondary | Sanity |
| Effective sparsity | `1 − attended/context` | % | Diagnostic | Must be matched |
| Prefill latency | Time to process prompt | ms | Secondary | Hardware-specific |
| Decode latency | Time per generated token | ms | Secondary | Hardware-specific |
| Peak memory | Max allocated | GB | Secondary | Hardware-specific |
| Gate entropy | Entropy of gate distribution | nats | Diagnostic | Q2/Q3 |
| Block-size distribution | Mean/SD/range | tokens | Diagnostic | Q1 validity |

The thesis must pre-register which metrics are primary and which are secondary before the main runs. If it does not, every metric becomes a fishing expedition.

---

## 7. Validation and correctness tests

These tests are the difference between a thesis result and a debugging story. They must pass before M6.

### 7.1 Test table

| ID | Test | What it catches | Pass criterion | When |
|---|---|---|---|---|
| T1 | Dense equivalence | Gate/mask bug | Sparse output equals dense when all blocks are selected, within tolerance | Before any sparse run |
| T2 | Causality leak | Future information leaking through block selection or mask | Changing future tokens does not change past logits | Before any run |
| T3 | Renormalization | Softmax over wrong set | Selected-set attention weights sum to 1; matches manual gather | Before any run |
| T4 | Own-block inclusion | Query cannot see its own block | Every query attends its own block | Before any run |
| T5 | Gradient flow | Detached or missing gradients | All trainable parameters have finite, nonzero gradients | Before any run |
| T6 | Resume determinism | Data/RNG state bug | Stop/resume reproduces the loss trajectory within tolerance | Before M6 |
| T7 | Padding masking | Padding affects loss/attention | Changing padding does not change non-padding outputs/loss | Before M2/M3 |
| T8 | Aligned invariants | Block formation bug | No mid-sentence cuts except oversized; sizes in range or flagged; order preserved; token total preserved | Before M2 freeze |
| T9 | Ruler invariants | Off-by-one cuts | Blocks are exactly 512 except the final block; boundaries at token indices | Before M3 |
| T10 | Tokenizer round-trip | Normalization/encoding bug | Decode(encode(x)) matches normalized x; fertility computed | Before P10 |
| T11 | Split leakage | Document crossing splits | No `doc_id` in two splits; near-duplicate check | Before training |
| T12 | Benchmark decontamination | Train/test overlap | n-gram overlap below threshold; needles absent from train | Before M5 release |
| T13 | Dense baseline sanity | Broken labels/loss | Initial loss ≈ `ln(V)`; tiny overfit batch reaches near-zero loss | Before M6 |
| T14 | Numerical stability | NaN/Inf at scale | 1,000 steps at target config without NaN; BF16 vs FP32 gap reported | Before M6 |
| T15 | Throughput calibration | Wrong compute plan | Tokens/sec measured for each config on each GPU | M1 |

### 7.2 T1 — Dense equivalence, in detail

This is the single most important test.

Procedure:

1. Instantiate a small model with the block-sparse attention layer.
2. Force the gate to select **all accessible blocks** (or set `k` equal to the number of blocks).
3. Run a forward pass on a fixed input.
4. Run the same weights through a reference dense causal attention implementation.
5. Compare outputs.

Tolerance:

- FP32: max absolute difference ≤ `1e-5` (or a stated tolerance appropriate to the implementation).
- BF16/FP16: max absolute difference ≤ `1e-3`, with the comparison done in FP32.

If the test fails, do not proceed. Common causes: the causal mask is applied to blocks rather than tokens; the current block is excluded; the softmax is computed over all blocks instead of the selected set; the value gather uses the wrong indices; padding is included.

### 7.3 T2 — Causality leak, in detail

Procedure:

1. Run the model on a sequence.
2. Change tokens **after** position `i`.
3. Re-run.
4. Compare logits at positions `≤ i`.

Pass criterion: identical within numerical tolerance. Test at several `i`, including positions just before and after block boundaries. A block-level gate can leak future information if it scores blocks that contain future tokens, or if the block summary is computed over the whole block without masking.

### 7.4 T3 — Renormalization, in detail

For a query `i` with selected token set `S_i`, the attention weights must satisfy:

```
Σ_{j ∈ S_i} a_ij = 1
```

and the output must equal:

```
O_i = Σ_{j ∈ S_i} a_ij v_j
```

Compare against a slow, explicit gather-and-softmax implementation on a small input. This catches fast-kernel bugs that T1 might miss when all blocks are selected.

### 7.5 T8 — Aligned-block invariants, in detail

Given a document and its sentence segmentation:

- Every block boundary coincides with a sentence boundary, except the document start/end.
- No sentence is split across blocks, except that an oversized sentence forms its own block.
- Block sizes are within `[410, 614]` unless flagged as oversized.
- Concatenating blocks reproduces the original token sequence in order.
- The total token count is unchanged.

Report:

- number of blocks,
- mean/median/min/max size,
- number of oversized blocks and their sizes,
- number of blocks below 410 (should be zero except the final block of a document),
- sentence count per block.

If segmentation is wrong, Q1 is confounded. The manual audit of ~200 sentences is part of the acceptance criteria, not an optional nicety.

### 7.6 Test harness requirements

- Tests run on CPU for logic and on the target GPU for kernels.
- Tests use fixed seeds and fixed inputs; they are reproducible.
- Tests are part of the repository's CI or a pre-flight script.
- A failing test blocks the run; it is not “known failure” without a written exception and a plan.
- Test results are stored with the run artifacts.

---

## 8. Statistical analysis plan

### 8.1 Estimands

| Question | Estimand | Unit |
|---|---|---|
| Q1 | Difference in validation loss (aligned − ruler) at matched budget | Run-level mean across seeds |
| Q1 | Difference in RULER-Bn average (aligned − ruler) | Run-level mean, per length |
| Q2 | Interaction: (aligned − ruler) under gating vs under static selection | Difference of differences |
| Q3 | Difference in attention statistics (BN − EN) | Document-level, matched tokens |
| Claim A | Sparse − dense quality gap and compute saving | Run-level and hardware-level |

### 8.2 Seeds and replication

- **Training seeds:** number open (Q-36). One seed per condition cannot estimate variance. If only one seed is possible, the thesis must say so and must not report confidence intervals as if they were estimated.
- **Benchmark examples:** ≥20 per cell (D-49). These are not training seeds; they estimate task difficulty.
- **Forensics documents:** enough documents to report a distribution, not a single sample. The exact count is open (Q-44).

### 8.3 Tests

| Comparison | Suggested test | Caveat |
|---|---|---|
| Two conditions, matched seeds | Paired t-test on per-seed differences | Small `n`; check normality |
| Two conditions, small `n` or non-normal | Wilcoxon signed-rank | Very low power with 2–3 seeds |
| Multiple conditions/sizes | Mixed-effects model with size and arm as fixed effects, seed as random | Needs enough runs |
| Proportions per benchmark cell | Wilson interval | Does not account for example correlation |
| Equivalence claim | TOST with a pre-specified margin | Margin must be justified, not chosen post hoc |
| Many metrics | Holm–Bonferroni or Benjamini–Hochberg | Pre-register the family |

These are recommendations. The final tests and thresholds are open (Q-30).

### 8.4 Effect sizes and reporting

Report:

- absolute difference,
- relative difference (with the baseline stated),
- confidence interval,
- standardized effect size where meaningful,
- number of seeds/runs,
- all runs, including failures and aborts.

A p-value without an effect size is not enough. A “significant” difference of 0.001 nats may be statistically detectable with many tokens but practically meaningless; say so.

### 8.5 Equivalence and null results

Q1 may produce a null result. The design must be able to say “aligned and ruler are equivalent within a pre-specified margin,” not only “we failed to find a significant difference.”

Before the runs, define:

- the equivalence margin for loss (for example, a fraction of the seed standard deviation),
- the equivalence margin for RULER-Bn (for example, a few accuracy points),
- the confidence level.

These margins are open (Q-30). A null result with a credible equivalence test is a publishable finding: it would show that content-based selection absorbs boundary effects.

### 8.6 Benchmark statistics

- Per-cell accuracy with Wilson intervals.
- Aggregate by length: average over tasks and seeds, with a confidence interval that reflects both task and example variance.
- Depth × length heatmap with cells annotated by `n`.
- Effective context length with a bootstrap confidence interval over tasks/examples.
- Do not compare models on different prompt templates or decoding settings.

### 8.7 Multiplicity

The thesis will measure many things. Pre-register a small primary family:

- validation loss,
- trailing loss,
- RULER-Bn average.

Correct within that family. Treat the rest as secondary/exploratory and label them as such. Do not promote an exploratory metric to primary after seeing the results.

### 8.8 Pre-registration template

Before M6, write a short pre-registration:

```
Primary question: Q1
Primary metric(s): ...
Primary comparison: aligned vs ruler at **30M** (D-57: 125M dropped to future work), final checkpoint, matched tokens
Secondary metrics: ...
Seeds: ...
Equivalence margin: ...
Statistical test: ...
Multiplicity correction: ...
Stopping rule: ...
Exclusion rule: ...
```

Store it in the repository and reference it in the thesis. If the plan changes, record the change and the reason; do not silently rewrite history.

---

## 9. Compute budget

### 9.1 Formulas

Training compute is approximated by:

```
FLOPs ≈ 6 × N_parameters × N_tokens
```

This includes forward and backward, and is a rough rule of thumb, not an exact count. Sparse attention reduces the attention portion; the dense run is the upper bound.

Wall-clock time:

```
GPU-hours = FLOPs / (effective_FLOPS_per_second × 3600)
lab-days  = GPU-hours / hours_available_per_day
```

Effective throughput is **not** the GPU's peak specification. It depends on model size, batch size, sequence length, kernel efficiency, memory bandwidth, and utilization. It must be measured (M1).

### 9.2 Calibration procedure (M1)

1. Instantiate the exact 30M and 125M configurations (or the closest available placeholders).
2. Run 50 warmup steps and 100 measured steps at 8K on the lab RTX 3060.
3. Record tokens/sec, peak memory, and step time.
4. Repeat with the sparse attention kernel.
5. Repeat on the GTX 1660 for the toy configuration.
6. Store the measurements in the run registry / calibration report.

Do not use the numbers below as measurements. They are planning arithmetic.

### 9.3 Six-run worksheet

Measured values fill the table above; the older placeholder version of this worksheet is superseded (see `14-compute-and-hardware.md`).

| Run | Params | Tokens | FLOPs (6ND) | Measured tok/s | Estimated GPU-hours (measured) | Lab-days at 9.5 h/day | Status |
|---|---|---|---|---|---|---|---|
| dense-30m | 30M | **500M** (D-57) | 9.6×10^16 | **2,100** | **66** | **7 sessions** | CONFIG READY |
| ruler-30m | 30M | **500M** (D-57) | ≤9.6×10^16 | **2,100** | **66** | **7 sessions** | **TRAINING (started 2026-12-06)** |
| align-30m | 30M | **500M** (D-57) | ≤9.6×10^16 | TBD | TBD | TBD | BLOCKED: variable-block kernel (D-59) |
| ~~dense-125m~~ | — | — | — | — | — | — | **DROPPED — future work (D-57)** |
| ~~ruler-125m~~ | — | — | — | — | — | — | **DROPPED — future work (D-57)** |
| ~~align-125m~~ | — | — | — | — | — | — | **DROPPED — future work (D-57)** |
| **Total** | — | **1.5B** | — | — | **~198 + smoke** | **~22 sessions** | fits the 24-session window |

Measured throughput is 2,100 tok/s at 8K (batch 1, bf16, fused Triton kernels; see `14-compute-and-hardware.md`). The original six-run × 2–4B worksheet (below, kept for the record) needed 240+ sessions and was never feasible; the old “2–6 weeks” estimate is superseded.

**Dense runs are the cost driver.** Sparse runs should be cheaper, but the table uses the dense upper bound until measured. Do not plan the schedule on the assumption that sparse training is free.

### 9.4 Storage

Checkpoint size for AdamW mixed precision:

```
checkpoint bytes ≈ N × (2 weights + 4 master + 4 m + 4 v) + optimizer/scheduler overhead
                 ≈ N × 14–16 bytes
```

- 30M: ~0.36 GB per checkpoint (measured; 61 per run ≈ 22 GB).

With 61 checkpoints per run (every 1,000 steps):

- 30M: ~22 GB per run × 3 runs = ~66 GB.
- Plus tokenized data (~5 GB), logs, evaluation outputs, and benchmark artifacts.

Fits the lab's ~196 GB free space (see `14-compute-and-hardware.md`); delete intermediate checkpoints after a run if space gets tight.

### 9.5 Feasibility decision rule

After M1 calibration, compare measured GPU-hours to available lab hours. If the six-run plan does not fit:

1. Reduce the token budget uniformly to the lower bound (2B), not per-arm.
2. If still infeasible, run the full matrix at 30M and only the dense/one-sparse comparison at 125M.
3. If still infeasible, drop the 125M scale and state the limitation clearly. **← This option was taken (D-57, 2026-12-05): three 30M runs × 500M tokens.**
4. Do not reduce tokens for one arm only; that destroys the comparison.

Any reduction is a recorded decision, not an improvised schedule change.

### 9.6 A warning about the “1–2 days per 125M run” estimate

The project record contains an estimate of 1–2 days of continuous GPU time for a 125M run. The arithmetic above suggests that this requires an effective throughput of roughly 13–26 TFLOPS, which is optimistic for a 125M model at 8K on an RTX 3060. At a more conservative 5 TFLOPS, a 3B-token run takes ~125 GPU-hours, or ~19 lab-days at 6.5 h/day.

This does not mean the project is infeasible. It means:

- the estimate is uncalibrated and may be 2–5× optimistic,
- the token budget may need to be 2B rather than 4B,
- the 30M matrix may need to carry more of the thesis,
- M1 calibration is a go/no-go gate, not a formality.

Do not present the 1–2 day figure as a fact in the thesis or to the advisor until it is measured.

---

## 10. Artifact checklist

### 10.1 Per run

- [ ] Registry entry (all fields, including failures)
- [ ] Resolved config file + hash
- [ ] Git commit
- [ ] Dataset manifest hash
- [ ] Tokenizer hash
- [ ] Launch command
- [ ] Environment record (GPU, driver, CUDA, PyTorch, kernels)
- [ ] Training log (loss, LR, grad norm, tok/s, memory)
- [ ] Validation log
- [ ] Checkpoints (last, best, final) + checksums
- [ ] Evaluation outputs (raw predictions, scores)
- [ ] Plots (loss curve, RULER heatmap)
- [ ] Notes on deviations/incidents

### 10.2 Project-level

- [ ] Dataset cards for IndicCorp, VĀCASPATI, English control
- [ ] Preprocessing scripts and manifests
- [ ] Tokenizer files, training script, fertility report
- [ ] Model code and configs
- [ ] Correctness test suite and results
- [ ] RULER-Bn generator, dataset, scorer, datasheet
- [ ] Decontamination report
- [ ] Baseline results table
- [ ] Short-context evaluation scripts and results
- [ ] Efficiency harness and measurements
- [ ] Attention-forensics code and statistics
- [ ] Reproducibility instructions
- [ ] License inventory
- [ ] Model cards for the released checkpoints (if released)

### 10.3 Suggested repository layout

```
project/
├── configs/
│   ├── model/
│   ├── train/
│   └── eval/
├── data/
│   ├── manifests/
│   ├── tokenizer/
│   └── shards/            (not in git)
├── src/
│   ├── data/
│   ├── model/
│   ├── attention/
│   ├── train/
│   ├── eval/
│   └── benchmark/
├── tests/
├── scripts/
├── runs/                  (not in git; registry + logs)
├── reports/
└── README.md
```

This is a suggestion, not a decision. The important property is that configs, manifests, and hashes are versioned together.

### 10.4 Reproducibility test

Before submission, a second person (or a clean environment) should be able to:

1. Install the environment from the lockfile.
2. Rebuild the tokenizer from the recorded sample and verify the hash.
3. Rebuild the manifests and verify the hash.
4. Run the correctness tests.
5. Reproduce the evaluation numbers from the released checkpoints.
6. Regenerate the main tables from the raw evaluation outputs.

If any step fails, the artifact is not reproducible. Fix it before claiming reproducibility.

---

## 11. Handoff to the implementation chat

An implementation assistant starting from this folder should:

1. Read `README.md`, `decision_log.md`, and `open_questions.md` first.
2. Check the current milestone in `project_roadmap.md`.
3. Not fill any `TBD` in this document without a recorded decision.
4. Start with M1 environment and correctness tests, not with the main training runs.
5. Build the dense baseline and the block-sparse layer with T1–T5 passing before adding data complexity.
6. Build the data pipeline on the home PC while the lab GPU is used for calibration.
7. Treat the six-run matrix as the commitment and every optional experiment as conditional.
8. Update the registry and decision log after every run.

### 11.1 First implementation tasks (suggested order)

1. Create the repository skeleton and environment lockfile.
2. Implement a dense causal transformer that matches the chosen architecture slots (once filled).
3. Implement the block-sparse layer with a force-all-blocks switch for T1.
4. Implement T1–T5 tests.
5. Implement the aligned and ruler block formers; test T8/T9 on synthetic documents.
6. Implement checkpoint/resume; test T6.
7. Implement the evaluation harness for loss/perplexity on a tiny model.
8. Measure throughput on both GPUs (T15).
9. Report measurements; only then finalize the token budget and config.
10. Start M2 preprocessing in parallel.

---

## 12. Change control

- Any change to the experiment matrix, model configuration, tokenizer, data split, or primary metric is a **decision**, not an implementation detail.
- Record it in `decision_log.md` with an ID, date, status, source, and consequence.
- If it supersedes an earlier decision, keep the old entry and add a superseded link.
- If it changes a config hash, earlier runs are not comparable; say so.
- If it changes a primary metric after the runs have started, the result becomes exploratory and must be labeled as such.
- Do not edit this document to make a result look pre-planned. Add a dated amendment section instead.

---

*End of experimental design. For the research rationale, read `methodology.md`. For every unresolved slot, read `open_questions.md`. For the build order, read `project_roadmap.md`.*
