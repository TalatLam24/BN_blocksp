# Decision Log — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Companion documents:** `README.md` · `open_questions.md` · `methodology.md` · `experimental_design.md`
**Purpose:** a single, auditable record of every important research decision in this project — what was decided, by whom, when, why, what alternatives were considered, and whether the decision is still current.

This file is the **source of truth for decision status**. If any other document disagrees with it, this file wins until it is itself updated.

---

## 0. How to read this log

### 0.1 Status vocabulary

| Status | Meaning |
|---|---|
| **LOCKED** | An explicit student decision, or a fact fixed by the student's constraints. Do not change without the student's explicit instruction. |
| **WORKING** | A planning decision accepted for now. It can change after advisor review, measurement, or new evidence. It is still the current plan. |
| **PROVISIONAL** | A recommendation under consideration. It is not yet adopted. Do not build on it as if it were settled. |
| **OPEN** | No decision exists. The item is tracked in `open_questions.md`. |
| **SUPERSEDED** | An earlier decision that has been replaced. Kept for history; never use as current guidance. |
| **WITHDRAWN** | Considered and explicitly dropped. |

### 0.2 Provenance vocabulary

- **Student** — stated by the student in the recorded conversation.
- **Assistant** — proposed by the AI assistant.
- **Literature** — derived from a published paper or technical report.
- **Live check** — verified against a primary source on a stated date.
- **Checkpoint** — recorded in the post-archive conversation summary, not in a verbatim transcript.

### 0.3 The most important record-level fact

> **D-00 — No supervisor instructions are recorded.**
> **Status:** RECORD FACT (not a research decision).
> **Evidence:** none of the four source files contains a supervisor statement, approval, requirement, or deadline. The proposal is explicitly marked “Draft for advisor review.”
> **Consequence:** no document in this knowledge base may attribute a choice to the supervisor. Advisor sign-off is an open item (`open_questions.md` Q-01). If the student later reports supervisor instructions, add them here with a date and exact wording.

---

## 1. Decision summary table

| ID | Decision | Status | Date | Owner / source |
|---|---|---|---|---|
| D-00 | **Record fact:** no supervisor instructions are recorded. Nothing may be attributed to the supervisor. | RECORD FACT | 2026-11-21 | Source files (§0.3) |
| D-01 | Thesis topic: block sparse attention for Bangla | LOCKED | 2026-11-05 | Student |
| D-02 | Primary mechanism: MoBA-style top-k block selection; NSA as design reference | WORKING | 2026-11-21 | Student + assistant |
| D-03 | Q1: sentence-boundary-aligned blocks vs ruler-cut blocks at matched budget | LOCKED (question) | 2026-11-05 | Student's own analysis |
| D-04 | Q2: does content-based selection absorb boundary sensitivity? | WORKING (question) | 2026-11-05 | Student + assistant |
| D-05 | Q3: matched EN↔BN attention forensics | WORKING (question) | 2026-11-05 | Student + assistant |
| D-06 | Three main arms: dense, MoBA-ruler, MoBA-aligned | WORKING | 2026-11-21 | Assistant proposal, accepted for planning |
| D-07 | Main block size 512, top-k 3, context 8K | WORKING | 2026-11-21 | Literature default + planning |
| D-08 | Q1 aligned-block greedy algorithm, target 512, ±20%, [410, 614] | LOCKED (design) | 2026-11-21 | Student accepted design |
| D-09 | Match average block size and tokens attended between arms; report distribution | WORKING | 2026-11-21 | Assistant proposal |
| D-10 | Block formation fixed; selection dynamic | LOCKED (conceptual) | 2026-11-06 | Corrected student understanding |
| D-11 | Dense twin uses full causal attention | WORKING | 2026-11-21 | Assistant proposal |
| D-12 | Sparse arms trained natively with sparsity from step 0 | WORKING | 2026-11-21 | Literature recommendation |
| D-13 | Optional MoBA hybrid 90% sparse → 10% full | PROVISIONAL | 2026-11-21 | Literature |
| D-14 | Optional last-layers-full for SFT | PROVISIONAL | 2026-11-21 | Literature |
| D-15 | 8K context; optional 8K→16K continuation | WORKING | 2026-11-21 | Assistant proposal |
| D-16 | Core model sizes: 30M and 125M parameters | WORKING | 2026-11-21 | Assistant proposal, accepted for planning |
| D-17 | Training tokens: 2–4B per model | WORKING | 2026-11-21 | Assistant proposal |
| D-18 | Six main runs: 3 arms × 2 sizes | WORKING | 2026-11-21 | Assistant proposal |
| D-19 | Optional stretch: 300–500M params, 6–12B tokens | PROVISIONAL | 2026-11-21 | Assistant suggestion |
| D-20 | Hardware split: home GTX 1660 for preprocessing/toy; lab RTX 3060 for main training | LOCKED (constraints) / WORKING (split) | 2026-11-21 | Student constraints + assistant plan |
| D-21 | Checkpoint every 1k–5k steps; resume daily on lab PC | WORKING | 2026-11-21 | Assistant plan |
| D-22 | Primary corpus: IndicCorp v2 `ben_Beng` | LOCKED (final dataset set) | 2026-11-07 | Student |
| D-23 | Long-document complement: VĀCASPATI | LOCKED (final dataset set; access granted) | 2026-11-21 | Assistant proposal + student access |
| D-24 | English control: C4 `en` matched subsample (SlimPajama dropped) | LOCKED (final dataset set) | 2026-11-28 | Student approved replacement |
| D-25 | Avoid OSCAR/mC4 for controlled training | WORKING | 2026-11-21 | Assistant proposal |
| D-26 | bnContextQA cite-only anchor; do not reuse data | LOCKED (final dataset set) | 2026-11-28 | Student approved |
| D-35 | Short-context suite: boolq_bn, commonsenseqa-bn, piqa-bn only | LOCKED (final dataset set) | 2026-11-28 | Student approved |
| D-27 | Preprocessing: NFC, Bangla sentence segmentation, MinHash dedup, document-based splits | WORKING | 2026-11-21 | Assistant proposal |
| D-28 | Train a Bengali-optimized BPE, ~32K vocab, grapheme initialization | WORKING | 2026-11-21 | Assistant proposal |
| D-29 | Fertility audits: tokens/word, tokens/char, tokens/sentence per split | WORKING | 2026-11-21 | Assistant proposal |
| D-30 | RULER-Bn synthetic benchmark, 2K–64K, depth × length grid | WORKING | 2026-11-21 | Assistant proposal |
| D-31 | RULER-Bn includes a “none” option and Bangla-native needles | WORKING | 2026-11-21 | Literature + assistant |
| D-32 | Benchmark released publicly with generator and scorer | WORKING | 2026-11-21 | Assistant proposal |
| D-33 | Q3 forensics on TituLLM (≤4K) plus an English anchor | WORKING | 2026-11-21 | Assistant proposal |
| D-34 | Evaluation: LM loss, trailing loss, RULER-Bn, short-context suite, speed, attention stats | WORKING | 2026-11-21 | Assistant proposal |
| D-35 | Short-context sanity suite from hishab public eval sets | WORKING | 2026-11-21 | Assistant proposal |
| D-36 | Models are research prototypes, not a chatbot | LOCKED (scope) | 2026-11-21 | Student accepted framing |
| D-37 | Claims A/B/C in narrowed wording | WORKING | 2026-11-21 | Assistant analysis |
| D-38 | Working title | WORKING | 2026-11-21 | Assistant draft |
| D-39 | Timeline: ~9 months relative | PROVISIONAL | 2026-11-21 | Assistant estimate |
| D-40 | Module plan M0–M9 | WORKING | 2026-11-21 | Assistant plan |
| D-41 | Manual verification tasks remain outstanding | OPEN | 2026-11-21 | Record |
| D-42 | No implementation in the reasoning chat; implementation starts in a new chat | LOCKED (process) | 2026-11-21 | Student |
| D-43 | This knowledge base replaces the old files as the consolidated reference | LOCKED (process) | 2026-11-21 | Student request |
| D-44 | “First” claims are provisional until manual search | WORKING (policy) | 2026-11-21 | Assistant + evidence |
| D-45 | Q3 is a core research question but may be downgraded if compute/time fails | WORKING | 2026-11-21 | Assistant risk plan |
| D-46 | Train/val/test split by document, not by random chunk | WORKING | 2026-11-21 | Assistant proposal |
| D-47 | Long-document pool ≥32K tokens for held-out perplexity | WORKING | 2026-11-21 | Assistant proposal |
| D-48 | Contamination guards between benchmark haystack/needles and training/test documents | WORKING | 2026-11-21 | Assistant proposal |
| D-49 | RULER-Bn grid: 2K–64K; own twins 2K–16K; open models fill 32K–64K | WORKING | 2026-11-21 | Assistant proposal |
| D-50 | Efficiency claims must be wall-clock, not FLOPs-only | WORKING | 2026-11-21 | Literature (FlashAttention/NSA/MoBA) |
| D-51 | Proposal accepted by advisor; implementation may proceed | LOCKED | 2026-11-28 | Student statement |
| D-52 | Home PC environment: Python 3.12.3 venv, torch 2.6.0+cu124, CUDA verified on GTX 1660 | LOCKED (verified) | 2026-11-28 | Student instruction + live check |
| D-53 | requirements.txt frozen to exact versions (pip freeze) | LOCKED (process) | 2026-11-28 | Assistant action |
| D-54 | First implementation target: M1 environment (home) + M3 correctness-tested dense/block-sparse core before any training | WORKING | 2026-11-28 | Assistant plan, accepted |
| D-55 | Model architecture decided: Llama-style decoder; 30M=512/8/6/1024, 125M=768/12/14/2048; tied emb, SwiGLU, RMSNorm, RoPE, MHA | LOCKED (architecture) | 2026-11-28 | Student delegated to assistant; computed exactly |
| D-56 | Final dataset set: IndicCorp ben_Beng + VĀCASPATI + C4-en subsample + 3 hishab eval sets + Wikipedia subsets; drop SlimPajama, openbookqa-bn, Banglapedia; bnContextQA cite-only | LOCKED (final) | 2026-11-28 | Student approved |
| D-57 | VĀCASPATI access granted; evidence (acceptance date, account, terms, revision) still to be recorded | LOCKED (access) / evidence pending | 2026-11-28 | Student statement |

---

## 2. Detailed decision entries

### D-01 — Thesis topic: block sparse attention for Bangla

- **Status:** LOCKED.
- **Date:** 2026-11-05 (first statement), confirmed through 2026-11-21.
- **Source:** Student, Turn 2: “The main focus of my task would be to implement Block Sparse Attention to Bangla language.”
- **Decision:** The thesis investigates block sparse attention in the setting of Bangla text. The mechanism itself is language-agnostic; Bangla is the corpus, tokenizer, training, and evaluation setting.
- **Why:** Student chosen topic. The mechanism is established at frontier scale in English/Chinese; no Bangla adaptation exists in the collected literature.
- **Alternatives considered:** Static Longformer-style encoder; inference-time sparsity on an existing multilingual model; a pure benchmark thesis. All were discussed as fallbacks or scope reductions, not adopted as the main topic.
- **Consequences:** The thesis must include a Bangla corpus, a Bangla tokenizer, Bangla-trained models, and Bangla evaluation. It cannot be only a code port of MoBA.
- **Supersedes:** —
- **Superseded by:** —

### D-02 — Primary mechanism: MoBA-style top-k block selection; NSA as reference

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, based on the literature; student's plan accepted for planning.
- **Decision:** The primary implementation is a MoBA-style mechanism: fixed contiguous blocks, a parameter-free mean-Key block summary, a top-k gate, the query's own block always attended, causal gating, and exact softmax attention over the real tokens in the selected blocks. NSA is the design reference and comparison vocabulary, not the implementation target.
- **Why:** MoBA is the simplest modern natively trainable block-sparse design, has an official open repository, and its scaling experiments use exactly the block size/top-k regime planned here (512/top-3 at 8K). NSA is a larger three-branch system whose full reproduction is out of scope for a master's on one RTX 3060.
- **Alternatives considered:** Full NSA three-branch implementation; static Longformer/BigBird patterns; Quest-style inference-only selection; Reformer/Routing Transformer clustering. NSA remains a comparison/reference; the others are related work or possible baselines.
- **Consequences:** The thesis's novelty is not the mechanism. It is the Bangla adaptation, the boundary-alignment ablation, the attention forensics, and the benchmark. Any claim that the thesis “invents” block sparse attention is false.
- **Supersedes:** —
- **Superseded by:** —

### D-03 — Q1: sentence-boundary-aligned blocks versus ruler-cut blocks

- **Status:** LOCKED as the research question; the exact operational design is WORKING (D-08, D-09).
- **Date:** 2026-11-05.
- **Source:** Student's own analysis in Turn 5, refined by the assistant.
- **Decision:** Test whether blocks whose boundaries snap to sentence/clause ends improve perplexity or long-context retrieval on Bangla compared with blocks cut at fixed token intervals, at the same token budget.
- **Why:** MoBA's granularity ablation showed “finer is better” but varied only token counts. It never asked *which linguistic unit* should define a block. Bangla's token inflation makes token-space boundaries diverge from linguistic boundaries more than in English.
- **Alternatives considered:** Word-boundary-aligned blocks; morpheme-aware blocks; semantic clustering (Reformer/Routing Transformer style). Sentence alignment was chosen as the cleanest, cheapest, most defensible first test. Word/morpheme variants remain possible extensions (G7).
- **Consequences:** Requires high-quality Bangla sentence segmentation, a manual audit, and a block-size distribution report. If segmentation is noisy, Q1 is confounded.
- **Supersedes:** —
- **Superseded by:** —

### D-04 — Q2: does content-based selection absorb boundary sensitivity?

- **Status:** WORKING as a research question; the operational design is not fully specified (see Q-18 in `open_questions.md`).
- **Date:** 2026-11-05.
- **Source:** Student + assistant.
- **Decision:** Ask whether MoBA-style content-based selection makes block alignment unnecessary — that is, whether aligned and ruler-cut blocks converge in quality once the gate is strong enough.
- **Why:** If selection is content-based, a query can find the relevant block regardless of where the cut fell. If true, Q1's alignment effect should shrink or vanish under gating. If false, boundary alignment matters even with selection.
- **Alternatives considered:** Treat Q2 as a secondary analysis rather than a separate experiment. The current plan keeps it as a question but may answer it with a gate-strength manipulation rather than new training runs.
- **Consequences:** The current three arms (dense, ruler-gated, aligned-gated) answer Q1 but do **not** fully isolate Q2, because there is no “static block-sparse, gate off” arm at the same boundaries. A full 2×2 design would need extra runs. This is an open design gap, not a settled method.
- **Supersedes:** —
- **Superseded by:** —

### D-05 — Q3: matched EN↔BN attention forensics

- **Status:** WORKING.
- **Date:** 2026-11-05.
- **Source:** Student + assistant.
- **Decision:** Measure where attention mass concentrates in Bangla versus English under matched conditions: concentration, heavy-hitter behavior, per-head pattern shapes, positional bias, and the morphological content of selected blocks.
- **Why:** Every major concentration claim in the sparse-attention literature was measured on English. Whether Bangla behaves the same is unmeasured and falsifiable.
- **Alternatives considered:** A purely linguistic study without models; a black-box benchmark-only study. The attention-internals study was chosen because it links the efficiency mechanism to language structure and is cheap relative to training.
- **Consequences:** Requires open models with accessible attention (TituLLM at ≤4K; an English anchor), attention-extraction hooks, and a morphology/function-word annotation scheme. If TituLLM is unsuitable, the fallback is the thesis's own trained twins plus an English anchor.
- **Supersedes:** —
- **Superseded by:** —

### D-06 — Three main arms: dense, MoBA-ruler, MoBA-aligned

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, accepted for planning.
- **Decision:** Main experiment matrix = {dense full-attention twin, MoBA with ruler-cut blocks, MoBA with sentence-aligned blocks} × {30M, 125M}.
- **Why:** Gives a dense quality reference and isolates the boundary rule within the same gated mechanism. Three arms × two sizes is the smallest matrix that answers Q1 with a scaling check.
- **Alternatives considered:** A 2×2 gate × boundary design (four arms per size); a static block-sparse arm; a Longformer/BigBird baseline. These are possible extensions or Q2 refinements, not in the core six runs.
- **Consequences:** Six main runs. If Q2 requires gate-off arms, the matrix grows. If compute is short, the 30M matrix is the fallback that still answers Q1/Q2 at reduced scale.
- **Supersedes:** —
- **Superseded by:** —

### D-07 — Main block size 512, top-k 3, context 8K

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Literature default (MoBA scaling experiments: B=512, top-3, 8K) + planning.
- **Decision:** Use 512-token blocks and `k = 3` **total** selected blocks at an 8,192-token context for the main runs, where the total includes the query's own block (own block + 2 highest-scoring history blocks). This wording corrects the earlier ambiguous phrase “top-3 selected blocks (plus the query's own block).”
- **Why:** This is MoBA's published scaling-law configuration, giving a direct literature anchor. At 8K, 3 × 512 = 1,536 attended tokens, so at most 81.25% of attention pairs are skipped; this is a conservative sparsity level appropriate for a first Bangla adaptation.
- **Alternatives considered:** 128/256/1024/2048/4096 block sizes; top-k 1/2/8/12. These are ablation dimensions, not the main setting. Reading `k = 3` as 3 history blocks **plus** the own block (4 total, 75% sparsity) is the alternative tracked in Q-23.
- **Consequences:** The main result is at a modest sparsity. A block-size sweep is still needed to test whether the Q1 effect depends on granularity. The chosen 512 is also the Q1 target, which couples the two decisions. The `k` interpretation must be verified against the official MoBA code before M3; if the code counts the own block separately, the configuration and sparsity claim change.
- **Supersedes:** —
- **Superseded by:** —

### D-08 — Q1 aligned-block greedy algorithm

- **Status:** LOCKED as the design; implementation details remain WORKING.
- **Date:** 2026-11-21.
- **Source:** Student accepted the design after the block-boundary teaching round; recorded in the proposal and gap analysis.
- **Decision:** Form aligned blocks by greedy sentence accumulation:
  1. Start a new block at the first sentence of the document.
  2. Add whole sentences one by one while the cumulative token count stays ≤ 614.
  3. When adding the next sentence would exceed 614, close the block and start a new block at that sentence.
  4. If a single sentence alone exceeds 614 tokens, it becomes its own oversized block. The sentence is the atomic unit and is **not** split mid-sentence.
  5. Small sentences (<410 tokens) are absorbed into neighboring blocks naturally through steps 2–3.
- **Why:** Target 512 tokens with ±20% tolerance gives the aligned arm room to respect sentence boundaries while staying comparable to the 512-token ruler arm. Whole-sentence blocks preserve linguistic units; splitting an oversized sentence would reintroduce arbitrary cuts.
- **Alternatives considered:** Fixed number of sentences per block; dynamic programming to minimize deviation from 512; clause-level segmentation; splitting oversized sentences. Greedy accumulation was chosen for simplicity and reproducibility.
- **Consequences:** Block sizes will vary; the distribution must be reported. A document with one enormous sentence can produce a block far above 614 tokens; this must be documented and handled consistently. The exact treatment of document boundaries, headings, and very short documents is still an implementation detail.
- **Supersedes:** —
- **Superseded by:** —

### D-09 — Match average block size and tokens attended; report the distribution

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, accepted in the Q1 design discussion.
- **Decision:** The ruler and aligned arms must be compared at the same average block size and the same total tokens attended per query. Report mean, min, max, and standard deviation of block size for both arms.
- **Why:** Otherwise a quality difference could be caused by a difference in budget rather than boundary placement. This is the core control for Q1.
- **Alternatives considered:** Match only the nominal block size (512) and accept that aligned blocks vary; match block count rather than average size; match total attention FLOPs. Average size plus tokens attended was chosen as the most interpretable.
- **Consequences:** If the aligned arm's mean is not exactly 512, the ruler arm may need a matched block size (e.g., 480 or 530) or the comparison must be reported as a budget-matched regression. **The exact matching procedure is not yet fixed** (Q-17 in `open_questions.md`). This is a potential reviewer objection.
- **Supersedes:** —
- **Superseded by:** —

### D-10 — Block formation fixed; selection dynamic

- **Status:** LOCKED as a conceptual correction.
- **Date:** 2026-11-06 (Turn 6/11 correction), reaffirmed 2026-11-21.
- **Source:** Assistant correction, accepted by the student.
- **Decision:** Blocks are formed by a fixed rule before any query exists (ruler cuts or sentence-aligned greedy accumulation). What is dynamic is **which blocks each query selects**. The sequence order is never rearranged; tokens are never clustered by meaning at runtime.
- **Why:** The student's earlier mental model conflated block formation with block selection. The distinction is essential to the thesis: Q1 changes formation, while selection stays dynamic in both arms.
- **Alternatives considered:** Dynamically clustering tokens by content (Reformer/Routing Transformer). That is a different family, rejected for hardware and training-stability reasons and kept as related work.
- **Consequences:** All descriptions of the method must say “fixed blocks, dynamic selection.” Any text that says “dynamically created blocks” is wrong and should be corrected.
- **Supersedes:** The earlier “dynamically create blocks by meaning” idea.
- **Superseded by:** —

### D-11 — Dense twin uses full causal attention

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** The dense control is an otherwise identical model trained with full causal self-attention.
- **Why:** It provides the quality reference against which both sparse arms are judged. Without it, a sparse-vs-sparse difference cannot be interpreted as a quality loss or gain.
- **Alternatives considered:** Use a published dense Bangla model as the control. Rejected because architecture, data, tokenizer, and training budget would not be matched.
- **Consequences:** Requires a third training run per size. The dense twin must share tokenizer, data order, parameter count, and training schedule with the sparse arms.
- **Supersedes:** —
- **Superseded by:** —

### D-12 — Native sparse training from step 0

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Literature (NSA's argument; MoBA's training recipe).
- **Decision:** The sparse arms are trained with sparsity active from the first step, not dense-trained and pruned afterward.
- **Why:** NSA reports that retrofit/inference-time sparsity plateaus below native sparse training (LongBench staircase: H2O 0.303 < Quest 0.392 < dense 0.437 < NSA 0.469). Training natively lets the model adapt to the restricted audience.
- **Alternatives considered:** Dense pretraining followed by sparse fine-tuning; inference-time selection only. These are cheaper but answer a different question and are not the main method.
- **Consequences:** Sparse training may be less stable at small scale; this is a risk to monitor. The dense twin remains the control.
- **Supersedes:** —
- **Superseded by:** —

### D-13 — Optional MoBA hybrid 90% sparse → 10% full

- **Status:** PROVISIONAL.
- **Date:** 2026-11-21.
- **Source:** Literature (MoBA).
- **Decision:** Consider training the sparse arms with MoBA for 90% of tokens and full attention for the final 10%, as MoBA reports this matches pure dense training without a loss spike.
- **Why:** A possible quality recovery or stability aid. It is part of MoBA's published recipe.
- **Alternatives considered:** Pure sparse training for all tokens; pure dense training. The hybrid is optional because the thesis's core question is about block boundaries, not curriculum.
- **Consequences:** If used, the hybrid schedule must be identical across sparse arms and reported. It changes the interpretation of “sparse from step 0” slightly (the last 10% is dense), so the thesis must describe it precisely.
- **Supersedes:** —
- **Superseded by:** —

### D-14 — Optional last-layers-full for SFT

- **Status:** PROVISIONAL.
- **Date:** 2026-11-21.
- **Source:** Literature (MoBA).
- **Decision:** If the thesis does supervised fine-tuning, consider keeping the last few layers full-attention while the rest are sparse, following MoBA's SFT finding.
- **Why:** MoBA reports that sparse attention underperforms during SFT because prompt-token loss masking constrains gradient flow through the context; keeping the last layers dense fixes it.
- **Alternatives considered:** All layers sparse during SFT; no SFT at all. The thesis is primarily a pretraining/retrieval study; SFT is optional.
- **Consequences:** Adds architecture complexity and another variable. Do not adopt unless the thesis actually includes an SFT stage.
- **Supersedes:** —
- **Superseded by:** —

### D-15 — 8K context; optional 8K→16K continuation

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Main training and evaluation use 8,192-token context. An optional continuation extends the best sparse arm to 16K using RoPE/YaRN-style position interpolation.
- **Why:** 8K is the literature anchor and is feasible on a 12 GB RTX 3060 with small models. It is long enough for the block-sparse mechanism to matter but short enough to train.
- **Alternatives considered:** 4K (too short for the long-context story), 32K (too expensive at this scale), 16K as the main context (riskier on 12 GB).
- **Consequences:** RULER-Bn evaluates the thesis's own models to 16K, not 64K; 32K–64K cells are filled by open dense models. This is a deliberate scope choice, not a claim that the thesis models handle 64K.
- **Supersedes:** —
- **Superseded by:** —

### D-16 — Core model sizes: 30M and 125M parameters

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, accepted for planning after the compute discussion.
- **Decision:** Train two model sizes: approximately 30M and approximately 125M parameters.
- **Why:** These are feasible on an RTX 3060 with 6–7 hours/day and 2–4B tokens. They provide a two-point scaling check without pretending to be frontier-scale. The earlier 0.3–0.5B plan was judged infeasible.
- **Alternatives considered:** 10M/30M only (too small for a scaling story); 0.3B/0.5B (too slow); 1.5B replication (out of scope). The exact layer/head/d_model configuration is still open.
- **Consequences:** The results will be small-model results. The thesis must not overclaim that conclusions transfer to 7B+ models. A mini scaling-law figure (two points, maybe three if a 60M middle size is added) is the honest framing.
- **Supersedes:** The 0.3–1.5B replication plan and the 0.5B primary plan.
- **Superseded by:** —

### D-17 — Training tokens: 2–4B per model

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Train each model on 2–4B tokens, with the exact number chosen after measuring tokens/sec and the available lab time.
- **Why:** Enough tokens for a meaningful language model at 30M–125M scale, while fitting the 6–7 hours/day lab constraint. MoBA's smallest scaling models used roughly 10–37B tokens, but that is out of scope here.
- **Alternatives considered:** 1B (too little for stable scaling), 8–12B (the earlier plan, now judged too expensive), 30B (out of scope).
- **Consequences:** Token count must be identical across arms at a given size. If the lab time is shorter than expected, the fallback is the lower end (2B), not different token counts per arm.
- **Supersedes:** The earlier 8–12B token plan.
- **Superseded by:** —

### D-18 — Six main runs

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** The core matrix is six runs: dense/30M, ruler/30M, aligned/30M, dense/125M, ruler/125M, aligned/125M.
- **Why:** Three arms × two sizes is the minimum for a boundary comparison plus a scaling check.
- **Alternatives considered:** Three runs at 125M only; six runs plus a 60M middle size; a 2×2 gate design with eight runs. The six-run core is the current compromise.
- **Consequences:** Planning arithmetic gives roughly 310–620 GPU-hours, or 6–14 weeks of scheduled lab time at 6.5 h/day, depending on measured throughput (`experimental_design.md` §9.3). The earlier “2–6 weeks” estimate was optimistic and is superseded. Checkpointing and daily resumption are mandatory. Q2 may require extra runs later.
- **Supersedes:** —
- **Superseded by:** —

### D-19 — Optional stretch: 300–500M parameters, 6–12B tokens

- **Status:** PROVISIONAL.
- **Date:** 2026-11-21.
- **Source:** Assistant suggestion.
- **Decision:** If extra GPU time becomes available, train a 300–500M parameter model on 6–12B tokens at 8K–16K context.
- **Why:** It would provide a stronger scaling point and a closer comparison to published small long-context models.
- **Alternatives considered:** A 1.5B replication (rejected as infeasible), a third core size (60M), or more seeds at 125M (arguably more valuable than a bigger model).
- **Consequences:** Not required for the thesis. Do not let it delay the core six runs. Any stretch run is a bonus, not a success criterion.
- **Supersedes:** The 0.3–1.5B “master's replication” framing.
- **Superseded by:** —

### D-20 — Hardware split: home PC versus lab PC

- **Status:** LOCKED constraints; WORKING split.
- **Date:** 2026-11-21.
- **Source:** Student-provided hardware facts; assistant proposed the role split.
- **Decision:**
  - **Home PC:** GTX 1660, 6 GB VRAM, i3-7100, 16 GB RAM. Used for CPU preprocessing, tokenizer training, code debugging, toy smoke runs (~10–30M parameters), and tokens/sec calibration.
  - **Lab PC:** RTX 3060, 12 GB VRAM. Used for all six main training runs. Available at most 6–7 hours/day.
- **Why:** The home GPU cannot hold the main runs; the lab GPU can, but only for part of each day. Splitting CPU-heavy data work to the home machine protects lab GPU time for training.
- **Alternatives considered:** Rent cloud GPUs (cost/access unknown); use only the lab PC (data work would compete with training); use only the home PC (infeasible for 125M at 8K).
- **Consequences:** Data pipeline and tokenizer must be portable between machines. Checkpoints must be copied/backed up. The lab's exact software stack and usage policy are still open questions. The GTX 1660 has no Tensor Cores and limited memory; flash-attention compatibility must be tested in M1.
- **Supersedes:** The earlier assumption that a single “good GPU” would be enough.
- **Superseded by:** —

### D-21 — Checkpoint every 1k–5k steps; resume daily

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant plan.
- **Decision:** Save checkpoints every 1,000–5,000 optimizer steps so a run can stop at the end of the lab day and resume the next day without losing more than a few thousand steps.
- **Why:** The lab PC is available only 6–7 hours/day. A 125M run estimated at 1–2 days of continuous GPU time will span multiple sessions.
- **Alternatives considered:** Run only at night; use a cloud spot instance; reduce tokens to fit one day. Checkpoint/resume was chosen as the most robust.
- **Consequences:** Checkpoint storage and resume logic must be tested in M1/M3. The exact interval depends on step time and storage. Optimizer state must be saved, not just weights.
- **Supersedes:** —
- **Superseded by:** —

### D-22 — Primary corpus: IndicCorp v2 `ben_Beng`

- **Status:** LOCKED as student intent; the exact subset/sampling is WORKING.
- **Date:** 2026-11-07.
- **Source:** Student stated intent; live check confirmed the card.
- **Decision:** Use `ai4bharat/IndicCorpV2`, subset `ben_Beng`, as the primary pretraining corpus.
- **Why:** ✅ VERIFIED FACT: public, CC-0, ~29.6M Bengali rows. Clean, licensed, monolingual news/web text used by the IndicBERT v2 lineage. Large enough to subsample 2–4B tokens.
- **Alternatives considered:** OSCAR/mC4 Bengali (noisy, duplication, licensing/quality concerns); KUMono (news-heavy, access/license unclear); VĀCASPATI alone (literary, not a general pretraining corpus); Wikipedia alone (too small).
- **Consequences:** The exact token count, document-length distribution, and dedup level must be measured. The corpus is news/web-heavy, so register bias must be acknowledged.
- **Supersedes:** The earlier OSCAR/mC4 suggestion.
- **Superseded by:** —

### D-23 — Long-document complement: VĀCASPATI

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal; live check.
- **Decision:** Use VĀCASPATI as the long-document complement for 8K–32K training/evaluation documents and for the held-out long-document perplexity pool.
- **Why:** ✅ VERIFIED FACT: `Vacaspati/Vacaspati`, ~4.67M rows, MIT license, gated. Literary texts provide naturally long Bangla documents, which IndicCorp news/web may not.
- **Alternatives considered:** Concatenating news streams to reach 32K (standard practice, but artificial); Wikipedia (not long enough); KUMono (not long-form).
- **Consequences:** Gated access must be accepted and the license terms recorded. Literary register differs from news; the mixture ratio must be reported. If access fails, the fallback is concatenated news streams, clearly labeled.
- **Supersedes:** —
- **Superseded by:** —

### D-24 — English control: SlimPajama sample or C4-en fallback

- **Status:** OPEN.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal; verification incomplete.
- **Decision (proposed):** Use a matched-token sample of SlimPajama-627B as the English control for Q3. If SlimPajama is inaccessible, use `allenai/c4` English.
- **Why:** Q3 needs a matched English corpus to compare attention statistics. SlimPajama is deduplicated and commonly used; C4 is a fallback.
- **Alternatives considered:** Wikipedia English (clean but narrow), OpenWebText (license/size), Pile (larger, mixed).
- **Consequences:** ⚠️ The SlimPajama card fetch returned HTTP 401 through the tool. The license and access must be verified in a browser. If C4 is used, its ODC-BY license and filtering must be recorded. The English sample must be matched in token count and, ideally, register.
- **Supersedes:** —
- **Superseded by:** —

### D-25 — Avoid OSCAR/mC4 for controlled training

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, based on data-quality reasoning.
- **Decision:** Do not use OSCAR or mC4 Bengali as the primary training corpus.
- **Why:** Noisy web duplication and unclear preprocessing would confound a controlled boundary ablation. IndicCorp v2 is cleaner and licensed.
- **Alternatives considered:** Use mC4 as an additional pretraining source for scale. Rejected for the core controlled experiment; it could be a robustness check later.
- **Consequences:** The corpus may be smaller or more news-heavy than a web crawl. This is an acceptable trade-off for control.
- **Supersedes:** The early Phase 1 suggestion to use “Bangla Wikipedia + OSCAR/mC4.”
- **Superseded by:** —

### D-26 — bnContextQA used for evaluation anchoring only

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal; live repo check.
- **Decision:** Use bnContextQA only as an external evaluation anchor at ≤5.3K tokens, with full credit. Do not train on it. Do not claim it as the thesis's benchmark.
- **Why:** ✅ VERIFIED FACT: public repo `github.com/labiba02/bnContextQA`; 350 QA × 30 passages, ~5.3K tokens; no license file found. It is the prior Bangla long-context QA benchmark.
- **Alternatives considered:** Ignore it (weak positioning); use it as training data (contamination and license risk); build only a natural-QA benchmark (pre-empted).
- **Consequences:** Must email the authors about license/terms. The thesis's benchmark claim is narrowed to synthetic retrieval, complementing bnContextQA.
- **Supersedes:** The broad “first Bangla long-context benchmark” claim.
- **Superseded by:** —

### D-27 — Preprocessing: NFC, segmentation, MinHash dedup, document splits

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, informed by bnContextQA/BanglaByT5 practice.
- **Decision:** Apply Unicode NFC normalization; Bangla sentence segmentation (danda rules plus a BNLP/tool pass); MinHash deduplication within web subsets; document-preserving assembly; train/val/test split by document.
- **Why:** NFC reduces script-form variance. Segmentation is load-bearing for the aligned arm. Dedup reduces memorization/contamination. Document-based splits prevent leakage.
- **Alternatives considered:** No normalization (inconsistent); sentencepiece-only preprocessing; random chunk splits (leakage risk); exact-match dedup only (weaker).
- **Consequences:** Segmentation quality must be audited on ~200 sentences. The dedup threshold and MinHash parameters are not yet fixed. Document boundaries must be preserved through tokenization/packing.
- **Supersedes:** —
- **Superseded by:** —

### D-28 — Bengali-optimized BPE, ~32K vocabulary, grapheme initialization

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, based on BengaliBPE and BanglaByT5.
- **Decision:** Train a Bengali-specific BPE tokenizer with roughly 32K vocabulary and grapheme-level initialization, rather than using a generic multilingual tokenizer.
- **Why:** 📚 LITERATURE: BengaliBPE reports 0.363 tokens/char (about 2× generic BPE) and argues for grapheme initialization and morphology-aware merges. A Bangla-specific tokenizer reduces fragmentation and makes block content more linguistically meaningful.
- **Alternatives considered:** Llama/TituLLM tokenizer (170K vocab, transferable but not matched to the corpus); byte-level tokenizer (BanglaByT5 fertility 7.96 tokens/word, very long sequences); SentencePiece unigram.
- **Consequences:** The exact tokenizer library, vocabulary size, special tokens, normalization, and merge rules are open. Fertility audits are mandatory. A tokenizer mismatch with pretrained models limits transfer experiments.
- **Supersedes:** —
- **Superseded by:** —

### D-29 — Fertility audits

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Report tokens/word, tokens/char, and tokens/sentence for every data split, and use these numbers in the Q1 motivation and block-size interpretation.
- **Why:** The thesis's central linguistic premise is that Bangla token inflation changes what a 512-token block contains. Fertility numbers make that premise quantitative and auditable.
- **Alternatives considered:** Report only tokens/char; rely on published BengaliBPE/BanglaByT5 numbers. Own-corpus audits are needed because the tokenizer and domain differ.
- **Consequences:** Requires a word/sentence tokenizer or gold segmentation for counting. The definition of “word” in Bangla is not trivial; document the convention.
- **Supersedes:** —
- **Superseded by:** —

### D-30 — RULER-Bn synthetic benchmark, 2K–64K, depth × length

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, based on RULER/OneRuler.
- **Decision:** Build a Bangla synthetic long-range retrieval benchmark in the RULER/NIAH family, covering 2K–64K context lengths with a depth × length grid.
- **Why:** Bengali is absent from LongBench, RULER, and OneRuler. bnContextQA covers natural QA only at ≤5.3K. A synthetic retrieval benchmark is the missing instrument for Q1/Q2 and a standalone contribution.
- **Alternatives considered:** A natural-text benchmark only (pre-empted); a translation of RULER (needle machinery is English-specific); a small NIAH-only set (too narrow).
- **Consequences:** Requires a generator, scoring code, haystack decontamination, and a public release. The exact task list beyond NIAH/variable tracking/aggregation/QA is open.
- **Supersedes:** The broad “first Bangla long-context benchmark” claim.
- **Superseded by:** —

### D-31 — RULER-Bn includes a “none” option and Bangla-native needles

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Literature (OneRuler; RULER) + assistant.
- **Decision:** Include nonexistent-needle (“none”) cases and derive needles from Bangla numerals, names, dates, and common words rather than translating English lexical machinery.
- **Why:** OneRuler shows models wrongly answer “none” even in high-resource languages; the option guards against degenerate presence-guessing. RULER's FWE/common-word machinery is English-specific and must be re-derived for Bangla.
- **Alternatives considered:** Direct translation of RULER; English needles in Bangla haystack (confounded); no none-option (easier but weaker).
- **Consequences:** Needle design is itself a contribution and must be documented. The common-word list source (KUMono frequency tables vs Wikipedia frequency) is open.
- **Supersedes:** —
- **Superseded by:** —

### D-32 — Benchmark released publicly with generator and scorer

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Release the RULER-Bn dataset, generator, scoring code, and heatmap harness publicly, with a license to be chosen.
- **Why:** A benchmark gains value through reuse and citation. The thesis claims a resource contribution; a public release substantiates it.
- **Alternatives considered:** Keep it internal (weaker contribution); release only the dataset without code (less reproducible).
- **Consequences:** License choice, maintenance, anonymization, and decontamination must be handled. The release must not include copyrighted haystack text beyond permitted terms.
- **Supersedes:** —
- **Superseded by:** —

### D-33 — Q3 forensics on TituLLM plus an English anchor

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal; live model check.
- **Decision:** Use TituLLM (`hishab/titulm-llama-3.2-{1b,3b}-v2.0`, context 4,096) for Bangla attention forensics, with an English anchor model (Llama-3.1-8B or Qwen2.5-7B) for comparison.
- **Why:** ✅ VERIFIED FACT: TituLLM is open-weight, Llama-3.2-based, 37B Bangla tokens, 170K vocab, context 4,096. It is the most established open Bangla LLM family in the record.
- **Alternatives considered:** BongLLaMA, TigerLLM (not yet located/verified); the thesis's own twins (later, lower capacity); mBERT/XLM-R (512-token encoders, unsuitable for long context).
- **Consequences:** TituLLM's 4K context limits the forensic window. A matched English control is not exact because TituLLM is a fine-tune of a different base size. The ideal control would be Llama-3.2-3B versus TituLLM-3B; this is an open design question. Attention extraction may require eager attention and significant memory.
- **Supersedes:** The earlier idea of using only 8B-class models.
- **Superseded by:** —

### D-34 — Evaluation: loss, trailing loss, RULER-Bn, short-context suite, speed, attention statistics

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal, based on MoBA/NSA/RULER.
- **Decision:** Evaluate with:
  - LM loss and perplexity on held-out text;
  - trailing LM loss on long documents;
  - RULER-Bn retrieval scores with depth × length heatmaps;
  - short-context Bangla sanity suite;
  - attention forward/backward wall-clock and memory;
  - attention-forensics statistics for Q3.
- **Why:** Loss alone does not show long-context retrieval; retrieval alone does not show general language quality; speed alone does not show quality. The combination mirrors the source papers.
- **Alternatives considered:** Only perplexity; only RULER; only speed. Each is insufficient.
- **Consequences:** Many evaluation artifacts to build. The short-context suite's licenses and exact subsets are open. Statistical significance procedures are not yet fixed.
- **Supersedes:** —
- **Superseded by:** —

### D-35 — Short-context sanity suite from hishab public eval sets

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal; live check.
- **Decision:** Use hishab's public Bangla evaluation sets — boolq_bn (15,942 examples), commonsenseqa-bn, openbookqa-bn, piqa-bn — plus BanglaRQA/SQuAD_Bn if verified, to show that sparsity did not damage short-range competence.
- **Why:** A sparse model that loses short-context ability is not a good language model, even if it retrieves long needles.
- **Alternatives considered:** Only perplexity; only long-context tasks. The sanity suite guards against a narrow optimization.
- **Consequences:** Task formats and licenses must be checked. Some sets may require conversion to a common prompt format. Results should be reported per task, not only averaged.
- **Supersedes:** —
- **Superseded by:** —

### D-36 — Models are research prototypes, not a chatbot

- **Status:** LOCKED as scope.
- **Date:** 2026-11-21.
- **Source:** Student accepted the framing after the chatbot/application teaching round.
- **Decision:** The thesis trains small research models to test a mechanism. It does not build a production Bangla chatbot.
- **Why:** 30M–125M models cannot support a useful chatbot. Claiming otherwise would be dishonest and would invite unanswerable questions about instruction following, safety, and deployment.
- **Alternatives considered:** Frame the work as a chatbot prototype (rejected); add instruction tuning (optional, not core).
- **Consequences:** The thesis's result statement is narrow: “block sparse attention reduces compute by X% while losing Y% quality on next-word prediction and long-context retrieval.” The introduction must explain why this is still valuable.
- **Supersedes:** Any earlier chatbot/application framing.
- **Superseded by:** —

### D-37 — Claims A/B/C in narrowed wording

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant novelty analysis; evidence from arXiv scans and the 18-paper review.
- **Decision:**
  - **Claim A:** First training and evaluation of a block-sparse-attention LM for Bangla. The original wording added “and for any low-resource/Indo-Aryan language”; that extension is not supported by the current search and Q-07 recommends dropping it unless the manual search covers those venues. *(Provisional.)*
  - **Claim B:** First Bangla *synthetic long-range retrieval* benchmark with depth × length control across 2K–64K. *(Narrowed from “first Bangla long-context benchmark.”)*
  - **Claim C:** First controlled matched-language EN↔BN attention-forensics study. *(Provisional.)*
- **Why:** bnContextQA pre-empts the broad benchmark claim. The literature contains no Bangla sparse-attention work, but the search is not exhaustive. Narrow wording is defensible.
- **Alternatives considered:** Keep the broad “first Bangla long-context benchmark” (rejected as inaccurate); drop all “first” language (safer but weaker); claim “among the first” (vague).
- **Consequences:** Manual ACL Anthology/Google Scholar search is still required. If prior work is found, revise the claims before the proposal is finalized.
- **Supersedes:** The broad Claim B wording.
- **Superseded by:** —

### D-38 — Working title

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant draft.
- **Decision:** “Block Sparse Attention for Bangla: Linguistically Aligned Block Boundaries, Attention Forensics, and the First Bangla Long-Context Retrieval Benchmark.”
- **Why:** It names the mechanism, the three contributions, and the language.
- **Alternatives considered:** Shorter titles focused only on Q1; a title avoiding “first.” The current title may still overclaim because Claim B is narrowed to synthetic retrieval; this is an open wording issue.
- **Consequences:** The title should be revisited after advisor feedback and the manual novelty search. If Claim B is narrowed, consider “...and a Synthetic Long-Context Retrieval Benchmark for Bangla.”
- **Supersedes:** Draft v1 title (same structure).
- **Superseded by:** —

### D-39 — Timeline: ~9 months relative

- **Status:** PROVISIONAL.
- **Date:** 2026-11-21.
- **Source:** Assistant estimate.
- **Decision:** Plan around nine months of effort: M0–M1 in month 1; M2–M3 in months 2–3; M4/M5 in months 3–4; M6 in months 4–6; M7 in months 6–7; M8/M9 in months 7–9.
- **Why:** A realistic master's timeline with buffer for data, training, and writing.
- **Alternatives considered:** Six months (too tight); twelve months (possible but not assumed).
- **Consequences:** The timeline is relative, not tied to a defense date. It assumes lab access and no major dataset/licensing delays. It must be rebaselined after M1 measurements.
- **Supersedes:** —
- **Superseded by:** —

### D-40 — Module plan M0–M9

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant plan.
- **Decision:** Organize the work into M0 proposal/checks, M1 environment/smoke, M2 corpus/tokenizer, M3 implementation, M4 forensics, M5 RULER-Bn, M6 training, M7 ablations/eval, M8 efficiency, M9 writing.
- **Why:** Each module has a deliverable and a dependency; M4/M5 are cheap and can run before the expensive training; M6 depends on M3/M5.
- **Alternatives considered:** A data-first waterfall; a training-first plan; a paper-first plan. The module plan balances risk and publishability.
- **Consequences:** Detailed acceptance criteria are in `project_roadmap.md`. The plan is not a contract; it will change after measurements.
- **Supersedes:** —
- **Superseded by:** —

### D-41 — Manual verification tasks remain outstanding

- **Status:** OPEN.
- **Date:** 2026-11-21.
- **Source:** Record of what could not be completed.
- **Decision:** Track the following as explicit outstanding tasks: advisor review; VĀCASPATI acceptance/download; bnContextQA repo inspection and author email; SlimPajama browser check; manual novelty search; hardware calibration; model-configuration decisions.
- **Why:** They block confident claims, data access, or implementation. Hiding them would make the knowledge base unreliable.
- **Alternatives considered:** Treat the draft as final (rejected); postpone all verification to writing (risky).
- **Consequences:** See the M0 section of `project_roadmap.md` and `open_questions.md`.
- **Supersedes:** —
- **Superseded by:** —

### D-42 — No implementation in the reasoning chat

- **Status:** LOCKED as process.
- **Date:** 2026-11-21.
- **Source:** Student instruction.
- **Decision:** This chat/project record is for understanding and documentation only. Implementation starts in a separate chat, with this knowledge base as context.
- **Why:** The student wants to learn the concepts before building. Mixing implementation into the reasoning chat would blur the record.
- **Alternatives considered:** Start a toy implementation now. Rejected by the student.
- **Consequences:** The knowledge base must be self-contained enough for a new assistant to start M1 without the original chat.
- **Supersedes:** —
- **Superseded by:** —

### D-43 — This knowledge base is the consolidated reference

- **Status:** LOCKED as process.
- **Date:** 2026-11-21.
- **Source:** Student request.
- **Decision:** The nine Markdown files in `thesis-knowledge-base/` are the consolidated reference. The four parent-folder files remain as historical sources.
- **Why:** The old files were updated piecemeal and contain outdated sections. A single labeled knowledge base is easier for a new AI assistant to audit.
- **Alternatives considered:** Keep updating the old files only; merge everything into one giant file. The folder structure was chosen for navigability.
- **Consequences:** If a fact changes, update the knowledge base and, where relevant, the parent source. Do not create a third competing version.
- **Supersedes:** —
- **Superseded by:** —

### D-44 — “First” claims are provisional until manual search

- **Status:** WORKING policy.
- **Date:** 2026-11-21.
- **Source:** Assistant + evidence.
- **Decision:** No “first” claim may be treated as established until a manual ACL Anthology/Google Scholar/Semantic Scholar/Papers with Code search is completed and recorded.
- **Why:** The arXiv API scans are non-exhaustive. BARD10 was found only through a broader query. Absence of evidence is not proof of absence.
- **Alternatives considered:** Rely on the arXiv scans (insufficient); remove all “first” claims (safer but loses positioning).
- **Consequences:** The proposal can use “to our knowledge” and cite the search date. Camera-ready claims require a fresh search.
- **Supersedes:** —
- **Superseded by:** —

### D-45 — Q3 is core but may be downgraded

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant risk plan.
- **Decision:** Q3 (attention forensics) is a core research question, but if TituLLM is unusable or compute/time collapses, it can be downgraded to a smaller study on the thesis's own twins plus an English anchor.
- **Why:** Q3 is the most ambitious and depends on external models/attention access. Q1/Q2 can still carry the thesis without it.
- **Alternatives considered:** Make Q3 purely optional from the start; drop it entirely. Keeping it core with a fallback preserves ambition and protects feasibility.
- **Consequences:** The thesis must state clearly which Q3 analyses were completed and which were dropped. Do not present a degraded Q3 as a full matched-language study.
- **Supersedes:** The earlier label of Q3 as a “stretch” question.
- **Superseded by:** —

### D-46 — Train/val/test split by document

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Split the corpus by document, not by random chunks, so no document contributes text to more than one split.
- **Why:** Random chunk splits leak near-duplicate text and inflate validation/test performance. Document-based splits are standard for language-model pretraining.
- **Alternatives considered:** Random token split; temporal split; source-based split. Document-based is the minimum guard; temporal/source checks can be added.
- **Consequences:** Document boundaries must survive preprocessing. Deduplication must run before splitting. The split ratio is not yet fixed.
- **Supersedes:** —
- **Superseded by:** —

### D-47 — Long-document pool ≥32K tokens

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Guarantee a held-out pool of documents at least 32K tokens long for long-document perplexity/trailing-loss evaluation.
- **Why:** Short documents cannot test long-context ability. VĀCASPATI provides literary long documents; concatenated news streams can supplement.
- **Alternatives considered:** Evaluate only on 8K windows (weaker); synthetically concatenate unrelated documents (confounded).
- **Consequences:** The pool must be disjoint from training. If natural long documents are scarce, concatenation must be documented and its artificiality acknowledged.
- **Supersedes:** —
- **Superseded by:** —

### D-48 — Contamination guards

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Ensure benchmark haystack text and needles are disjoint from all training and test documents; keep bnContextQA strictly for evaluation; de-duplicate before benchmark construction.
- **Why:** Contamination would invalidate retrieval scores. A benchmark that overlaps training data measures memorization, not retrieval.
- **Alternatives considered:** Rely on source separation only (insufficient); post-hoc n-gram overlap check only (necessary but not sufficient).
- **Consequences:** Requires document IDs, MinHash/n-gram overlap checks, and a documented decontamination procedure. The exact thresholds are open.
- **Supersedes:** —
- **Superseded by:** —

### D-49 — RULER-Bn grid and model coverage

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Assistant proposal.
- **Decision:** Benchmark grid = lengths {2K, 4K, 8K, 16K, 32K, 64K} × depths {0%, 12.5%, ..., 100%}, ≥20 independent examples/cell. The thesis's own twins are evaluated at 2K–16K; open dense long-context models fill 32K–64K.
- **Why:** The full grid makes the benchmark useful beyond the thesis's compute. The split coverage is honest about what the small models can do.
- **Alternatives considered:** Only evaluate the twins' range (less useful); only evaluate open models (no thesis contribution).
- **Consequences:** The benchmark's 32K–64K cells depend on external model access and inference cost. The exact open-model list is not fixed.
- **Supersedes:** —
- **Superseded by:** —

### D-50 — Efficiency claims must be wall-clock, not FLOPs-only

- **Status:** WORKING.
- **Date:** 2026-11-21.
- **Source:** Literature (FlashAttention; NSA; MoBA).
- **Decision:** Report attention forward/backward wall-clock, memory, and decode traffic on the actual hardware, not only theoretical FLOP savings.
- **Why:** Sparse attention can reduce FLOPs without reducing wall-clock if memory access is scattered. FlashAttention's central lesson is that IO/memory traffic dominates. MoBA/NSA both report kernel timings.
- **Alternatives considered:** FLOPs-only analysis; theoretical complexity only. Rejected as insufficient for an efficiency thesis.
- **Consequences:** M8 must include a real timing harness. The GTX 1660 and RTX 3060 may behave differently; report both where possible. Aligned blocks may add padding/overhead; report it honestly.
- **Supersedes:** —
- **Superseded by:** —

### D-51 — Proposal accepted by advisor

- **Status:** LOCKED.
- **Date:** 2026-11-28.
- **Source:** Student statement: "The proposal is already accepted by my advisor."
- **Decision:** The proposal is approved; implementation may proceed. The exact feedback/wording from the advisor is not yet recorded and should still be captured when available.
- **Why:** This resolves open question Q-01 (advisor sign-off), the P0 gate on M6.
- **Alternatives considered:** — (not applicable).
- **Consequences:** M0 is effectively closed for the advisor-review item. Remaining M0 items (VĀCASPATI access, bnContextQA email, novelty search) are still open and must be completed. The six-run plan can proceed once M1–M3 pass their gates.
- **Supersedes:** D-00 (no supervisor instruction recorded) — partially; now a supervisor acceptance exists.
- **Superseded by:** —

### D-52 — Home PC environment established

- **Status:** LOCKED (verified).
- **Date:** 2026-11-28.
- **Source:** Student instruction + live check.
- **Decision:** Home PC uses a Python 3.12.3 venv with torch 2.6.0+cu124. CUDA is verified working on the GTX 1660 (6 GB).
- **Why:** Python 3.15.2 (system default) has no PyTorch wheels. 3.12.3 was already installed and is the supported path.
- **Alternatives considered:** Python 3.11 (also present); 3.12 chosen for recency + wheel support.
- **Consequences:** The GTX 1660 has no Tensor Cores and no BF16 support; use FP16/FP32 on home, BF16 on lab. CUDA 12.4 runtime is required on the lab PC to match the torch wheel.
- **Supersedes:** —
- **Superseded by:** —

### D-53 — requirements.txt frozen

- **Status:** LOCKED (process).
- **Date:** 2026-11-28.
- **Source:** Assistant action.
- **Decision:** `requirements.txt` now contains exact pinned versions via `pip freeze`, including `torch==2.6.0+cu124`.
- **Why:** Reproducibility between home and lab PCs.
- **Consequences:** The lab PC must install torch from the CUDA index (`--index-url https://download.pytorch.org/whl/cu124`), not plain PyPI, because `+cu124` is not on PyPI. This is documented in the README.
- **Supersedes:** The earlier placeholder requirements.txt.
- **Superseded by:** —

### D-54 — First implementation target

- **Status:** WORKING.
- **Date:** 2026-11-28.
- **Source:** Assistant plan, accepted by the student.
- **Decision:** Implement the M3 core first — dense transformer, MoBA-style block-sparse layer, ruler/aligned block formers, and correctness tests T1–T5, T8, T9 — before any data work or training. Home PC (CPU for logic tests, GTX 1660 for smoke tests) is the target; lab PC joins for M1 calibration.
- **Why:** Correctness is the gate that protects every later result. It needs no dataset and no lab access, so it can start immediately.
- **Alternatives considered:** Start with M2 data/tokenizer; start with M1 calibration only. Both are deferred or run in parallel, not first.
- **Consequences:** Architecture slots are still OPEN, so the transformer must be parameterized (config-driven), not hard-coded, until D-55+ fills the config.
- **Supersedes:** —
- **Superseded by:** —

### D-55 — Model architecture configuration

- **Status:** LOCKED (architecture). The remaining open slots are special tokens, precision, gradient checkpointing, and the flash-attention kernel (all listed in `06-models-and-hyperparameters.md`).
- **Date:** 2026-11-28.
- **Source:** Student delegated the choice ("analyze and pick the numbers"); assistant computed exact counts.
- **Decision:**
  - Architecture family: Llama-style decoder-only transformer (RMSNorm pre-norm, SwiGLU, RoPE θ=10,000, no bias, tied embeddings, MHA with `d_head=64`).
  - **30M:** `V=32,000`, `d_model=512`, `H=8`, `L=6`, `d_ff=1,024` → **32,119,296 params** (formula + instantiated count verified).
  - **125M:** `V=32,000`, `d_model=768`, `H=12`, `L=14`, `d_ff=2,048` → **123,688,704 params** (formula + instantiated count verified).
- **Why:** Matches the MoBA/NSA lineage (Llama-style), mature tooling, supports RoPE/YaRN extension. Tied embeddings are mandatory or the 32K vocab dominates the 30M budget. MHA over GQA for simplicity at this scale. Exact counts were computed, not estimated.
- **Alternatives considered:** GPT-2-style (rejected — no RoPE); GQA/MQA (rejected — optimization not needed here); different widths/depths (rejected in favor of the clean `d_head=64` scaling).
- **Consequences:**
  - Both sizes use `d_head=64`, giving a clean scaling story.
  - The exact parameter counts are 32.12M and 123.69M, within ±7% of the nominal labels. Cross-arm matching uses these exact counts, not the labels.
  - The `V=32,000` value is still coupled to the tokenizer decision (Q-33); if the trained tokenizer's vocab differs, the embedding count and therefore the exact total shift. The config hash captures this.
  - The 125M config must still pass the 8K memory test on the RTX 3060 (Q-51).
- **Supersedes:** Q-32 open status (architecture now decided); the illustrative arithmetic in `06-models-and-hyperparameters.md` §6.
- **Superseded by:** —

### D-56 — Final dataset set

- **Status:** LOCKED (final). Student approved 2026-11-28.
- **Date:** 2026-11-28.
- **Source:** Student approval of the assistant's final dataset decision table.
- **Decision:**
  - **Keep:** IndicCorp v2 `ben_Beng` (primary Bangla pretraining, CC0), VĀCASPATI (long-document complement, MIT, gated access granted), C4 `en` matched subsample (English control, ODC-BY), `hishab/boolq_bn` + `hishab/commonsenseqa-bn` + `hishab/piqa-bn` (short-context eval, MIT), Bangla Wikipedia + English Wikipedia subsets (RULER-Bn haystack / Q3, CC BY-SA + GFDL).
  - **Drop:** SlimPajama-627B (license unclear, source inaccessible), `hishab/openbookqa-bn` (license unknown), Banglapedia (no clear reusable license).
  - **bnContextQA:** cite-only anchor; do not download/copy/reuse/redistribute its data without written permission.
- **Why:** A final, defensible, license-clear dataset set. Every kept item has a clear license/terms and a specific role; every risky item is excluded or cite-only.
- **Alternatives considered:** SlimPajama (rejected — license not clear), openbookqa-bn (rejected — license unknown), Banglapedia (rejected — no license), bnContextQA as eval data (rejected — no license).
- **Consequences:** The dataset selection is now frozen. Remaining work is evidence bookkeeping (exact HF revisions, dump dates, subsample rule, checksums), not reopening the selection. Full C4 `en` and full multilingual IndicCorp are explicitly forbidden.
- **Supersedes:** D-24 (SlimPajama-or-C4 open) — now resolved to C4; D-26 (bnContextQA working) — now cite-only locked; D-35 (full hishab suite) — now 3 of 4 sets only.
- **Superseded by:** —

### D-57 — VĀCASPATI access granted

- **Status:** LOCKED (access) / evidence pending.
- **Date:** 2026-11-28.
- **Source:** Student statement: logged in to Hugging Face and granted access.
- **Decision:** VĀCASPATI access is granted and the dataset is usable for the project.
- **Why:** Removes the P0 access blocker (Q-12).
- **Consequences:** Still must record the acceptance date, HF account, terms shown, and exact revision/commit at download time. The `.env` HF token on the lab PC is required to download gated data; never commit it.
- **Supersedes:** Q-12 open status (access pending).
- **Superseded by:** —

---

## 3. Superseded decisions and outdated statements

This section preserves history. Do not use these as current guidance.

| ID | Superseded statement | Why it changed | Replaced by |
|---|---|---|---|
| S-01 | “Build the first Bangla long-context benchmark.” | bnContextQA (BLP-2025) already provides natural multi-document Bangla QA at ≤5.3K. | D-30, D-37 (narrowed to synthetic retrieval) |
| S-02 | “Replicate MoBA at 0.3–1.5B parameters.” | Infeasible on an RTX 3060 at 6–7 hours/day. | D-16 (30M/125M), D-19 (optional stretch) |
| S-03 | “0.5B primary model, 8–12B tokens.” | Same compute infeasibility; the plan was demoted. | D-16, D-17 |
| S-04 | “Use Bangla Wikipedia + OSCAR/mC4 for pretraining.” | Noisy web data would confound the controlled ablation; better licensed corpora exist. | D-22, D-23, D-25 |
| S-05 | “Dynamically create blocks by meaning so related words stay together.” | Blocks are fixed for hardware and reproducibility; selection is dynamic. Content clustering is a different family (Reformer/RT). | D-10 |
| S-06 | “Block summaries generate the output value.” | Summaries are used for selection only; exact attention reads real tokens. | D-02, methodology §5 |
| S-07 | “The user sends a query, and the token compares…” | A Query is computed for every token every forward pass; the user prompt is not the Query. | methodology §2 |
| S-08 | Quest arXiv ID 2406.10747. | Typo; the correct ID is 2406.10774. | literature_review.md |
| S-09 | NSA pretraining on 260B tokens. | The paper's §4.1 says 270B; the introduction's 260B is an internal discrepancy. Cite 270B and note it. | literature_review.md |
| S-10 | “MoBA speedups apply to generation.” | MoBA evaluates generation with full attention; the speedups are prefill-side. | literature_review.md, methodology §12 |
| S-11 | “A 30–125M model needs an A100/RTX 4090.” | The revised plan uses an RTX 3060 with checkpointing; the estimate was not calibrated. | D-20, D-21; M1 calibration |
| S-12 | “Q3 is a stretch question.” | It is now a core research question with a fallback. | D-05, D-45 |
| S-13 | “The thesis builds a Bangla chatbot/application.” | Scope corrected to research prototypes. | D-36 |
| S-14 | “The model remembers tokens in its parameters.” | Parameters store statistical patterns, not token memory. | research_foundations.md §4 |
| S-15 | “A trained model knows blocks/sentence boundaries.” | Blocks are a slicing rule applied to the input; the model does not store them. | research_foundations.md §5 |
| S-16 | “O(n·d) is the complexity.” | Correct form is O(n·k·d) with k constant, plus O(n²·d/b) selection residual. | research_foundations.md §7 |
| S-17 | “Novelty is implementing block sparse attention in Bangla.” | The mechanism is established; novelty is adaptation + boundary ablation + forensics + benchmark. | D-02, D-37 |

| D-57 | **2026-12-05** — Training scope revised: three 30M runs × 500M tokens (dense, MoBA-ruler, MoBA-aligned) at 8K, batch 1, bf16, within a 4-week / 24-session lab window; the 125M runs are dropped to future work. | Lab calibration (T15): 2,100 tok/s measured, 2-4B tokens per run infeasible; 500M keeps each 30M run at ~16.7× params with slack for one lost session. Evaluation runs on the home GPU from USB checkpoints. | `16-work-log.md` 2026-12-05, `17-lab-runbook.md` §15 |
| D-58 | **2026-12-05** — Run statistics are captured automatically: `train_log.csv` (step, loss, lr, tokens) is appended and flushed every step; resumed runs append without rewriting the header. Manual transcription of training numbers is forbidden (error risk). | Taste/process decision; implemented in `src/training/trainer.py`. | `17-lab-runbook.md` §15.3 |
| D-59 | **2026-12-05** — The fused Triton kernels are the production attention path for uniform 512-token blocks (fp16/bf16, CUDA); the aligned arm waits for variable-block kernel support before its run starts. Ruler and dense runs are not blocked. | `16-work-log.md` 2026-12-02/05; aligned blocks are 410-614 tokens and would otherwise fall back to the per-token reference path. | `00-overview.md` §5 |

---

## 4. Pending decisions (not yet made)

These are not decisions. They are listed here so no one mistakes a blank for an implicit choice. Details and resolution paths are in `open_questions.md`.

| Area | What is still undecided | Why it matters |
|---|---|---|
| Model architecture | Layers, heads, `d_model`, feedforward size, tied embeddings, position encoding, GQA vs MHA | Determines parameter count, memory, and comparability |
| Tokenizer | Library, exact vocab size, special tokens, normalization, merge rules | Determines fertility and block content |
| Training | Batch size, learning rate, schedule, warmup, optimizer, weight decay, precision, gradient checkpointing, seeds | Determines reproducibility and quality |
| Data | Exact token count, mixture ratio, dedup threshold, split ratios, VĀCASPATI access | Determines corpus and contamination control |
| Q2 design | Whether to add gate-off/static arms; how to manipulate gate strength | The current three arms do not fully isolate Q2 |
| Matching | How to match aligned and ruler arms if mean block sizes differ | Reviewer-facing validity of Q1 |
| Evaluation | Success thresholds, statistical tests, number of training seeds, short-context subsets | Determines whether a result is credible |
| Benchmark | Full task list, needle types, haystack sources, decontamination thresholds, release license | Determines the benchmark contribution |
| Q3 | Exact English anchor, attention-extraction method, morphology annotation scheme | Determines whether Q3 is feasible |
| Hardware | Lab software stack, CUDA/PyTorch versions, flash-attention compatibility, storage, backup | Determines whether M1 succeeds |
| Supervision | Advisor approval, thesis format, defense date, lab policy | Determines scope and timeline |

---

## 5. Decision-making rules for future work

1. **A decision is not real until it is in this file.** Chat messages, code comments, and slide decks are not the source of truth.
2. **Every entry needs a status, a date, a source, and a consequence.** “We decided X” without provenance is not enough.
3. **Supersede, don't delete.** Keep the old entry and point to the new one. This is how the project avoids repeating old mistakes.
4. **Separate the research decision from the implementation detail.** “Use sentence-aligned blocks” is a research decision; “use this Python library” is an implementation choice that belongs in the code repository, though it should still be recorded if it affects reproducibility.
5. **Do not let an AI assistant promote a suggestion to a decision.** Only the student (or supervisor, when recorded) can do that.
6. **Revisit decisions when measurements arrive.** The compute plan is provisional until M1 reports tokens/sec. The model configs are provisional until M3 smoke tests.
7. **Record negative results and abandoned paths.** They are part of the research record and prevent wasted re-exploration.

---

*End of decision log. For unresolved items, see `open_questions.md`. For the operational consequences of these decisions, see `methodology.md` and `experimental_design.md`.*
