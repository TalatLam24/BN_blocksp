# Methodology — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Status:** Proposed methodology. Not supervisor-approved. No implementation has begun.
**Companion documents:** `research_foundations.md` · `experimental_design.md` · `decision_log.md` · `open_questions.md`

---

## 1. Purpose and scope

This document explains **how the thesis will answer its research questions**. It covers the research design, the block-formation rules, the three experimental arms, the training curriculum, the data pipeline, the benchmark construction, the evaluation protocol, and the threats to validity.

It does **not** specify the final model architecture, hyperparameters, or code. Those are operational details in `experimental_design.md` and are still partly undecided. Where a choice is not settled, this document says so and points to `open_questions.md`.

The thesis is a **controlled empirical study**, not a new mechanism paper. The mechanism (MoBA-style block sparse attention) is established. The thesis contributes:

1. the first systematic adaptation and evaluation of block sparse attention for Bangla (provisional claim),
2. a Bangla synthetic long-range retrieval benchmark (RULER-Bn),
3. a controlled study of linguistic block boundaries (Q1),
4. an analysis of whether content-based selection absorbs boundary sensitivity (Q2),
5. a matched-language attention-forensics study (Q3).

---

## 2. Research questions and working hypotheses

### 2.1 The questions

**Q1 — Boundary alignment.**
Do sentence/clause-boundary-aligned blocks improve perplexity or long-context retrieval on Bangla compared with ruler-cut blocks at the same token budget?

**Q2 — Selection versus boundary.**
Does content-based selection (MoBA-style gating) absorb boundary sensitivity, making alignment unnecessary?

**Q3 — Attention forensics.**
Do Bangla's morphology and relatively free word order shift where attention mass concentrates — that is, does Bangla “want” different sparsity patterns than English?

### 2.2 Working hypotheses (AI-drafted, not student- or supervisor-approved)

These are **testable expectations**, not conclusions. They are labeled as working hypotheses so that a negative result is still a result.

| ID | Hypothesis | Basis | What would falsify it |
|---|---|---|---|
| H1 | Sentence-aligned blocks will match or slightly improve loss/retrieval over ruler-cut blocks at equal average block size, especially on retrieval tasks that require multi-sentence reasoning. | Linguistic boundaries should reduce mid-word/mid-clause cuts; Bangla token inflation makes ruler cuts more damaging than in English. | Aligned blocks are worse than ruler blocks beyond seed variance, or the difference disappears when block size is matched. |
| H2 | The alignment advantage will shrink as gate strength increases (larger k or stronger content selection), because the gate can find relevant content regardless of boundaries. | MoBA/NSA selection is content-based; boundaries matter less if the right block is selected. | The aligned-vs-ruler gap is constant or grows with k. |
| H3 | Bangla attention will show different concentration and per-head pattern distributions than English at matched token counts. | Morphology, tokenization, and function-word statistics differ; bnContextQA shows a Bangla positional pathology at ~5K. | The matched-language distributions are statistically indistinguishable after controlling for tokenizer and domain. |

**Important:** H1–H3 are plausible but not guaranteed. The thesis must be designed to report a null result honestly. A well-controlled null result on Q1 is still a contribution, because it would show that linguistic alignment does not matter once selection is content-based.

### 2.3 What would count as success

Success criteria are **not yet fixed** (`open_questions.md` Q-30). Candidate criteria, to be discussed with the advisor and pre-registered before the main runs:

- **Q1:** a statistically credible difference (or equivalence) between aligned and ruler arms on at least one primary metric (validation loss, trailing loss, or RULER-Bn average), with the other metrics reported.
- **Q2:** a credible interaction between boundary rule and gate strength; or a clear equivalence result showing the boundary effect vanishes under gating.
- **Q3:** a credible difference in at least one pre-specified attention statistic (concentration, heavy-hitter distribution, or per-head pattern mix) between matched Bangla and English inputs.
- **Claim A:** a trained Bangla block-sparse model that is competitive with its dense twin at a measurable compute reduction.
- **Claim B:** a released RULER-Bn benchmark with a documented generator, scorer, and baseline results.

These are **suggestions**, not decisions. Do not write them into the thesis as fixed thresholds until the advisor agrees.

---

## 3. Research design

### 3.1 The logic

The thesis uses a **controlled ablation** design:

- Hold the model architecture, parameter count, tokenizer, training data, token budget, context length, and training schedule fixed.
- Vary **one** factor at a time:
  - **Boundary rule:** ruler-cut vs sentence-aligned.
  - **Attention mechanism:** dense vs block-sparse.
  - **Language:** Bangla vs English (for Q3).
- Compare the resulting models on pre-specified metrics.

The core matrix is:

| Arm | Attention | Block formation | Purpose |
|---|---|---|---|
| **Dense** | Full causal attention | None | Quality reference |
| **MoBA-ruler** | Top-k block gate | Fixed cuts every 512 tokens | Mechanism baseline |
| **MoBA-aligned** | Top-k block gate | Sentence-boundary greedy accumulation | Q1 treatment |

Each arm is trained at **30M** parameters (D-57: the 125M size was dropped for the 4-week lab window and becomes future work). That gives three main runs at 500M tokens each.

### 3.2 Why these arms

- **Dense** answers: “What would the model achieve with full attention at this scale?” Without it, a sparse-vs-sparse difference cannot be interpreted.
- **MoBA-ruler** answers: “What does the mechanism achieve with arbitrary boundaries?” It is the standard MoBA configuration.
- **MoBA-aligned** answers: “What happens if the boundaries follow sentences?” It is the Q1 treatment.

The comparison of interest for Q1 is **ruler vs aligned**, because both use the same gate and the same nominal block size. The comparison of interest for Claim A is **dense vs each sparse arm**.

### 3.3 Why 8K context

- 8K is the context used in MoBA's scaling-law experiments (B=512, top-3), giving a direct literature anchor.
- 8K is long enough for block sparsity to matter, but short enough to train on a 12 GB RTX 3060 with small models.
- The benchmark extends to 64K, but the thesis's own models are evaluated at 2K–16K. This is an explicit scope choice, not a claim that the models handle 64K.

### 3.4 Why 512-token blocks and top-3

- 512/top-3 is MoBA's published scaling configuration.
- At 8K, it yields at most 81.25% sparsity (current + two history blocks of 512), a conservative level for a first adaptation.
- 512 is also the Q1 target block size, so the boundary experiment and the mechanism baseline share the same scale.

The block size and top-k will be ablated (128/256/512/1024; k=1/2/3/5) in M7, but the main runs use 512/top-3.

### 3.5 What is fixed and what varies

| Factor | Fixed? | Notes |
|---|---|---|
| Model architecture family | Fixed | Same transformer family across arms. Exact config TBD. |
| Parameter count | Fixed within a size | 30M or 125M, same across arms. |
| Tokenizer | Fixed | Same tokenizer for all arms. |
| Training data | Fixed | Same corpus, same order, same token count. |
| Context length | Fixed | 8,192 tokens for main runs. |
| Training schedule | Fixed | Same batch size, LR schedule, optimizer, steps. |
| Attention mechanism | **Varies** | Dense vs MoBA. |
| Block formation | **Varies** | Ruler vs aligned. |
| Language | **Varies for Q3** | Bangla vs English forensic inputs. |
| Seeds | Fixed count, TBD | Same seed set across arms. |

If any of these cannot be held fixed, the deviation must be reported and its effect discussed.

---

## 4. Block formation — the Q1 specification

### 4.1 The ruler arm

The ruler arm cuts the token sequence at fixed intervals:

```
Block 1: tokens 1–512
Block 2: tokens 513–1024
Block 3: tokens 1025–1536
...
```

The final block may be shorter. Cuts can fall inside words, clauses, or sentences. This is the standard MoBA block formation.

**Implementation note:** if the sequence is shorter than 512 tokens, it is one block. If the final block is very small, the implementation must decide whether to keep it or merge it; this is an open detail (`open_questions.md` Q-19).

### 4.2 The aligned arm — greedy sentence accumulation

**Target:** average block size T = 512 tokens.
**Tolerance:** ±20%, giving a legal range of [410, 614] tokens.

The algorithm:

1. Start a new block at the first sentence of the document.
2. Add whole sentences one by one while the cumulative token count stays ≤ 614.
3. When adding the next sentence would exceed 614, close the current block and start a new block at that sentence.
4. If a single sentence alone exceeds 614 tokens, it becomes its own **oversized block**. The sentence is the atomic unit; it is **not** split mid-sentence.
5. Small sentences (<410 tokens) are naturally absorbed into neighboring blocks through steps 2–3, because they do not push the block over the ceiling.

**Pseudocode (specification, not implementation):**

```
blocks = []
current = []
current_len = 0
for sentence in document_sentences:
    sentence_len = token_length(sentence)
    if current_len + sentence_len <= 614:
        current.append(sentence)
        current_len += sentence_len
    else:
        if current is not empty:
            blocks.append(current)
        current = [sentence]
        current_len = sentence_len
if current is not empty:
    blocks.append(current)
```

This pseudocode does **not** handle every edge case. The implementation must define:

- how document boundaries force a block close,
- whether headings/titles are sentences,
- how empty or whitespace-only sentences are handled,
- what happens when a document is shorter than 410 tokens,
- how tokenization is counted (with or without special tokens),
- whether the final block is merged backward if it is very small.

These are open implementation details (`open_questions.md` Q-19 to Q-22). They must be fixed before M2/M3 and applied identically to both arms where relevant.

### 4.3 The oversized-sentence rule

A sentence longer than 614 tokens becomes its own block, even though it exceeds the target range. This preserves the sentence as the atomic unit. The alternative — splitting the sentence mid-way — would reintroduce an arbitrary cut and undermine the point of the aligned arm.

**Consequence:** the aligned arm's block-size distribution will have a tail of oversized blocks. Report the count and size of these blocks. If a document is dominated by one enormous sentence, the aligned arm is effectively a different mechanism; this must be documented.

### 4.4 Matching the arms

The Q1 comparison is only valid if the two arms have the same **average block size** and the same **tokens attended per query**. The plan is:

1. Compute the aligned arm's mean block size on the training corpus.
2. If it is not 512, adjust the ruler arm's block size to match the mean (for example, 480 or 530), or report the comparison as budget-matched with a regression control.
3. Match top-k and the own-block rule.
4. Report the block-size distribution (mean, min, max, standard deviation) for both arms.

**This procedure is not yet fixed** (`open_questions.md` Q-17). There are three candidate approaches:

- **A. Tune the ruler block size** so its mean equals the aligned mean. Cleanest, but changes the literature anchor.
- **B. Keep the ruler at 512 and report a budget-matched analysis** with average block size as a covariate. More complex statistically, but preserves the anchor.
- **C. Subsample or rebalance the aligned blocks** to force a mean of 512. Risks distorting the linguistic boundaries.

The advisor should choose before the main runs. Whatever the choice, the thesis must explain it and report the distribution.

### 4.5 What Q1 changes and what it does not

- **Changes:** how blocks are formed (ruler vs sentence-aligned).
- **Does not change:** how blocks are selected (the MoBA gate is identical), how many blocks are selected (top-3), whether the own block is always attended (yes, in both), or the causal rule (no future blocks in both).

This is the cleanest possible test of the boundary hypothesis. If the aligned arm wins, the boundary rule is the likely cause — provided matching is correct.

---

## 5. The MoBA mechanism — specification

### 5.1 Block summaries

For a block `j` with token keys `k_t`, the summary is the mean key:

```
s_j = (1 / |block_j|) Σ_{t ∈ block_j} k_t
```

This is parameter-free and computed on the fly. It is **not** a token in the sequence and **not** a stored parameter.

### 5.2 Gate scores

For a query `q_i`, the score for block `j` is:

```
score(i, j) = q_i · s_j
```

Optionally, a softmax over accessible blocks converts scores to weights. MoBA's selection is top-k; the softmax is used for the gate distribution, not for the final attention weights.

### 5.3 Selection

- Select the top-`k` blocks by score under the constraint that the total selected set, **including the query's own block**, contains `k` blocks. Under the current working interpretation, `k = 3` means the own block plus the two highest-scoring history blocks.
- Always include the query's own block, without gating.
- Exclude future blocks (causality).
- The selected set therefore contains the own block plus the top-`(k−1)` history blocks.

**Top-k interpretation:** the published 512/top-3 configuration is described as the current block plus two history blocks, yielding at most 3 × 512 = 1,536 attended tokens at 8K (81.25% sparsity). The exact interpretation in the paper (whether the current block counts toward `k`) must be re-checked against the MoBA source before implementation. This is an open detail (`open_questions.md` Q-23). If the code counts the own block separately, the configuration becomes 4 total blocks and 75% sparsity, and all sparsity claims must be updated.

### 5.4 Exact attention

Inside the selected blocks, compute ordinary scaled dot-product attention over the real tokens:

```
O_i = Σ_{j ∈ selected} softmax_{t ∈ selected}(q_i · k_t / sqrt(d)) · v_t
```

The softmax is renormalized over the selected set, so the weights sum to 1. No summary values are used in the output.

### 5.5 Causality

The gate may only score blocks that are entirely or partially before the current position. Future blocks are masked. Within the current block, the standard causal mask applies. This is both a correctness requirement and a training-stability requirement.

### 5.6 No new parameters

MoBA introduces no new learned parameters. The block summary is a mean; the gate is a dot product. This is why it can be dropped into an existing transformer without changing the parameter count. The thesis's dense and sparse arms therefore have the **same parameter count**, which is essential for a controlled comparison.

### 5.7 Optional hybrid curriculum

If used, the sparse arms train with MoBA for 90% of tokens and full attention for the final 10%. The schedule must be identical across the ruler and aligned arms. The thesis must describe the hybrid precisely; “sparse from step 0” is then only 90% true.

### 5.8 Optional last-layers-full

If the thesis includes SFT, the last few layers may remain full-attention. This is a response to MoBA's finding that sparse layers underperform when prompt tokens are loss-masked. It is not needed for pretraining-only experiments.

---

## 6. The three arms in detail

### 6.1 Dense twin

- Full causal self-attention at every layer.
- Same parameter count, tokenizer, data, and schedule as the sparse arms.
- No block formation.
- Serves as the quality reference.

### 6.2 MoBA-ruler

- Blocks cut every 512 tokens.
- Mean-Key gate, top-3, own block always on, causal mask.
- Exact attention inside selected blocks.
- Serves as the mechanism baseline and the Q1 control.

### 6.3 MoBA-aligned

- Blocks formed by greedy sentence accumulation (target 512, range [410, 614], oversized sentences atomic).
- Same gate, top-3, own block, causal mask.
- Serves as the Q1 treatment.

### 6.4 What the comparison can and cannot show

- **Can show:** whether boundary alignment changes quality at matched budget.
- **Cannot show:** whether alignment would help at a different block size, a different language, or a much larger model. Those are scope limitations.
- **Cannot show:** whether the gate “understands” sentences. The gate scores mean keys; it has no explicit syntactic knowledge.

---

## 7. Q1 — Analysis plan

### 7.1 Primary metrics

- Validation loss on held-out Bangla documents.
- Trailing loss on long documents (last 512–1,024 tokens).
- RULER-Bn average retrieval score at 2K–16K.

### 7.2 Secondary metrics

- Per-task RULER-Bn scores (NIAH, multi-needle, variable tracking, aggregation, QA).
- Short-context sanity suite.
- Block-size distribution and effective sparsity.
- Wall-clock and memory.

### 7.3 Analysis

1. Compare aligned vs ruler at each size, with the same seed set.
2. Report mean ± standard deviation and confidence intervals.
3. Use a paired test across seeds if the seed sets are matched.
4. Check whether the difference is consistent across metrics and sizes.
5. Report the block-size distribution and any mismatch.
6. If the aligned arm's mean block size differs from 512, include average block size as a covariate or use the pre-selected matching procedure.

### 7.4 Interpretation rules

- If aligned > ruler beyond seed variance on at least one primary metric and not worse on the others: evidence for H1.
- If aligned ≈ ruler within variance: evidence that alignment does not matter at this scale; still a useful result.
- If aligned < ruler: evidence against H1; investigate segmentation quality, block-size mismatch, and padding overhead before concluding.
- If the effect flips between 30M and 125M: report the interaction; do not average it away.

---

## 8. Q2 — The selection-versus-boundary question

### 8.1 The problem with the current design

The three arms answer Q1 cleanly: ruler vs aligned, both gated. But Q2 asks whether **content-based selection absorbs boundary sensitivity**. To answer that, you need to vary boundary alignment **and** gate strength. The current design has only one gate strength (top-3) and no gate-off arm.

This is a genuine design gap, not a detail. It is recorded as `open_questions.md` Q-18.

### 8.2 Candidate designs

**Option A — Gate-strength sweep at inference.**
Train the ruler and aligned models once at top-3, then evaluate at k = 0 (own block only), 1, 2, 3, 5, and all blocks. If the aligned-vs-ruler gap shrinks as k grows, H2 is supported. Caveat: the model was trained at k=3, so behavior at other k is off-distribution. This is cheap but weaker evidence.

**Option B — Train a 2×2 matrix.**
Train four arms per size: {ruler, aligned} × {gate off (static own+neighbor blocks), gate on (top-3)}. This directly tests the interaction. Cost: four extra runs (two per size) if the gate-on arms are the existing ones; eight runs total per size if all four are new. This is the cleanest design but doubles the training budget.

**Option C — Static block-sparse baseline only.**
Add one static block-sparse arm at each boundary rule (gate off, own block + fixed neighbors). Compare the boundary effect with and without the gate. Cost: two extra runs per size. A compromise between A and B.

**Option D — Treat Q2 as an analysis, not a separate experiment.**
Use the existing arms plus the gate-strength sweep, and explicitly state that the interaction is estimated, not fully identified. This is the cheapest and most honest if compute is tight.

### 8.3 Recommendation (AI suggestion, not a decision)

If compute allows, **Option C** is the best value: it adds a static block-sparse baseline at each boundary rule, which directly tests whether the gate absorbs the boundary effect. If compute does not allow, **Option D** with a pre-registered limitation is acceptable. Option B is the cleanest but likely too expensive for the six-run core.

The decision must be made before M6, because it changes the run matrix. It is currently **OPEN**.

### 8.4 Analysis if Option C is chosen

- Four conditions per size: ruler-static, aligned-static, ruler-gated, aligned-gated.
- Compute the boundary effect (aligned − ruler) separately for static and gated.
- Test the interaction: does the boundary effect shrink under gating?
- Report all four conditions, not just the significant ones.

---

## 9. Q3 — Attention forensics

### 9.1 Goal

Measure whether Bangla attention behaves differently from English at matched token counts, using open models with accessible attention.

### 9.2 Models

- **Bangla:** TituLLM (`hishab/titulm-llama-3.2-{1b,3b}-v2.0`), context 4,096. Use the largest feasible checkpoint.
- **English anchor:** Llama-3.1-8B or Qwen2.5-7B.
- **Ideal matched control (open question):** Llama-3.2-3B (the base architecture family) vs TituLLM-3B. This would control architecture better than Llama-3.1-8B, but the English model may not be the strongest anchor. This choice is not settled (`open_questions.md` Q-31).
- **Own twins:** the thesis's trained 30M/125M models, for a smaller-scale replication.

### 9.3 Inputs

- Bangla Wikipedia text and English Wikipedia text, matched by **token count**, not word count.
- Optionally, matched news text (IndicCorp vs an English news corpus) as a domain control.
- Prompts should be plain continuation text, not instructions, to avoid instruction-tuning confounds.
- Use the same number of documents, the same context length (≤4K), and the same layer/head extraction.

### 9.4 Attention extraction

- Use eager attention or hooks to capture attention probabilities per layer and head.
- Store aggregated statistics, not full matrices, to keep memory manageable.
- For each layer/head, compute:
  - attention entropy,
  - Gini coefficient,
  - top-p mass (e.g., fraction of mass in the top 1%, 5%, 10% of positions),
  - effective number of attended positions,
  - positional distribution of mass,
  - heavy-hitter token identities and frequencies.
- For per-head pattern classification, adapt MInference's A-shape / vertical-slash / block-sparse taxonomy to the extracted maps.
- For selected-block morphology, run the MoBA gate on Bangla text and record the morphological/function-word content of the selected blocks.

### 9.5 The three core statistics

The checkpoint record specifies three Q3 statistics:

1. **Concentration:** how much of the attention mass is concentrated on a few positions. Metrics: entropy, Gini, top-p mass, effective support size.
2. **Heavy hitters:** which tokens receive disproportionate mass. Metrics: frequency, position, morphological role, overlap across layers/heads.
3. **Per-head shapes:** whether heads cluster into distinct patterns. Metrics: MInference-style classification, distribution across layers, comparison of Bangla vs English.

Additional analyses (positional U-shape, selected-block morphology) are valuable but secondary.

### 9.6 Controls and confounds

- **Tokenizer:** Bangla and English tokenizers differ; match token count, not character count. Report fertility.
- **Model:** TituLLM is a fine-tune of Llama-3.2; the English anchor may be a different size. Use relative metrics (entropy, Gini) rather than raw mass where possible.
- **Data:** Wikipedia vs news differences can confound language. Use matched domains where possible.
- **Instruction tuning:** use base/pretrained checkpoints for attention analysis, not instruct variants, unless the research question is about instruct models.
- **Context length:** TituLLM is limited to 4K; do not compare it to an English model at 32K.

### 9.7 Fallback

If TituLLM's attention cannot be extracted or the model is unsuitable, Q3 falls back to:

- the thesis's own trained twins (Bangla) vs a small English model trained on matched data, or
- a smaller-scale analysis on TituLLM-1B only.

The fallback must be stated in the thesis; it is not a full matched-language study.

---

## 10. Training curriculum

### 10.1 Dense twin

- Full causal attention.
- Standard next-token prediction.
- Same data, tokenizer, batch size, learning rate, and token budget as the sparse arms.

### 10.2 Sparse arms

- Native sparse training from step 0 (D-12).
- MoBA gate active in every layer, unless the optional last-layers-full variant is used.
- Optional 90/10 hybrid (D-13): 90% of tokens with MoBA, 10% with full attention. If used, apply identically to both sparse arms.
- Optional last-layers-full only if SFT is included (D-14).

### 10.3 Matched training

Everything that can be matched must be matched:

- parameter count,
- tokenizer,
- data order,
- number of tokens,
- batch size,
- learning rate and schedule,
- warmup,
- weight decay,
- gradient clipping,
- precision,
- number of steps,
- evaluation intervals,
- seed set.

If a constraint forces a difference (for example, the sparse arm uses more memory and needs a smaller batch), report it and adjust the gradient accumulation to keep the effective batch size matched.

### 10.4 Context extension

Optional: continue the best sparse arm from 8K to 16K using a RoPE/YaRN-style extension. This is a bonus experiment, not part of the core six runs. If done, the dense twin should receive the same extension for a fair comparison.

### 10.5 Checkpointing

- Save weights, optimizer state, scheduler state, and data position every 1,000–5,000 steps.
- Keep the best validation checkpoint and the final checkpoint.
- Test resume in M1/M3 before relying on it.

---

## 11. Data pipeline

### 11.1 Sources

| Role | Source | Status |
|---|---|---|
| Primary pretraining | IndicCorp v2 `ben_Beng` | ✅ CC-0, ~29.6M rows |
| Long-document complement | VĀCASPATI | ✅ MIT, gated |
| English control | SlimPajama sample or C4-en | ❓ unverified |
| Benchmark haystack | Bangla Wikipedia, Banglapedia, VĀCASPATI excerpts | ✅ sources; decontamination needed |
| Evaluation anchor | bnContextQA | ✅ repo; license unclear |
| Short-context sanity | hishab eval sets | ✅ public; licenses to verify |

### 11.2 Preprocessing steps

1. **Unicode NFC normalization.** Apply consistently to all Bangla text.
2. **Language/script filtering.** Remove non-Bangla documents or passages where appropriate.
3. **Boilerplate removal.** Strip navigation, headers, repeated legal text, and obvious web artifacts.
4. **Sentence segmentation.** Danda rules + BNLP/tool pass. Audit ~200 sentences manually.
5. **MinHash deduplication.** Within web subsets; exact duplicates removed.
6. **Document assembly.** Preserve document boundaries and separators.
7. **Split by document.** Train/validation/test, with no document crossing splits. Ratios TBD.
8. **Length histogram.** Measure document lengths; identify the long-document pool.
9. **Tokenizer training.** Bengali BPE, ~32K vocab, grapheme initialization.
10. **Tokenization and packing.** Convert documents to token sequences; decide packing policy.
11. **Fertility audit.** Tokens/word, tokens/char, tokens/sentence per split.
12. **Long-document pool.** ≥32K-token documents from VĀCASPATI and concatenated news.
13. **Contamination checks.** Benchmark haystack/needles disjoint from train/test; bnContextQA held out.
14. **English control.** Match token count; verify license and preprocessing.

### 11.3 Packing policy

Language-model training usually packs multiple documents into a fixed-length sequence. This is efficient but can create artificial cross-document attention. Options:

- **Document-only windows:** each 8K sequence contains one document; pad or drop short documents. Clean but wastes tokens.
- **Packed sequences with document masks:** multiple documents per sequence, with attention masked across document boundaries. Efficient but more complex.
- **Concatenation with separators:** simple, but the model can attend across documents; this is a confound for long-context evaluation.

The choice is **open** (`open_questions.md` Q-24). It affects both training and the interpretation of long-context ability. The thesis must document it.

### 11.4 Split ratios

Not fixed. A typical language-model split is 98–99% train, 0.5–1% validation, 0.5–1% test. For a 2–4B-token corpus, even 0.5% is 10–20M tokens, enough for evaluation. The final ratio must ensure a long-document test pool. This is an open decision (`open_questions.md` Q-25).

### 11.5 Contamination

- De-duplicate train/test by document ID and MinHash.
- Check n-gram overlap between benchmark haystack and training text.
- Keep bnContextQA entirely out of training.
- Record the decontamination procedure and thresholds.
- If contamination is found, remove the affected documents from training, not from the benchmark.

---

## 12. RULER-Bn — benchmark methodology

### 12.1 What it is

A synthetic long-context retrieval benchmark in the RULER/NIAH family, built for Bangla. It is **not** a natural-text QA benchmark; bnContextQA already covers that at ≤5.3K.

### 12.2 Task families

The benchmark should retain RULER's four categories, adapted to Bangla:

1. **Retrieval:** single-needle, multi-needle, multi-key, multi-query, and “none” cases.
2. **Multi-hop tracing:** variable tracking/substitution across the context.
3. **Aggregation:** common-word extraction (CWE) and frequent-word extraction (FWE), adapted to Bangla.
4. **QA:** synthetic questions whose answers depend on planted facts.

The exact task list, number of tasks, and scoring rules are **open** (`open_questions.md` Q-35). The goal is a benchmark that is hard, automatic, and comparable across models.

### 12.3 Haystack

- Bangla Wikipedia and Banglapedia passages, plus VĀCASPATI prose for long coherent tails.
- Disjoint from all training and test documents.
- Controlled length from 2K to 64K tokens.
- Natural prose, not repeated filler, to avoid an unrealistic task.
- Distractors curated for topical/lexical similarity where feasible.

### 12.4 Needles

- Bangla numerals (০–৯), names, dates, and common words.
- “Magic number” facts, multi-fact chains, and negative (“none”) cases.
- Needle templates must be natural Bangla, not translated English.
- The common-word list can be derived from KUMono frequency tables or Wikipedia frequency counts.
- Needle positions controlled by depth (0%, 12.5%, ..., 100%).

### 12.5 Grid

- Lengths: 2K, 4K, 8K, 16K, 32K, 64K.
- Depths: 0%, 12.5%, 25%, ..., 100%.
- At least 20 independent examples per cell (these are benchmark examples, not training seeds).
- Report per-task and averaged scores.
- Draw the effective-context threshold line as RULER does.

### 12.6 Scoring

- Exact match and F1 for QA/retrieval.
- Numeric match for number needles.
- “None” detection rate as a separate metric.
- Effective context: the maximum length at which the average score stays above a pre-specified threshold (RULER uses 85.6%, the Llama2-7B@4K average). The thesis can report both the RULER threshold and a model-relative threshold.

### 12.7 Models on the grid

- Thesis twins: 2K–16K.
- Open dense long-context models: 32K–64K (for example, Llama-3.1-8B class).
- Optionally, TituLLM at ≤4K as a Bangla reference.
- Report claimed context vs effective context for every model.

### 12.8 Release

- Dataset, generator, scorer, and heatmap harness.
- A license to be chosen (open).
- A datasheet documenting construction, decontamination, and limitations.
- A baseline results table.

### 12.9 Decontamination

- Remove any haystack document that overlaps training/test text.
- Check n-gram overlap with the pretraining corpus.
- Ensure needles are synthetic and not present in training.
- Document the procedure.

---

## 13. Evaluation protocol

### 13.1 Primary metrics

1. **Validation loss** on held-out Bangla text.
2. **Perplexity** (same tokenizer, so comparable across arms).
3. **Trailing loss** on long documents.
4. **RULER-Bn** average and per-task scores at 2K–16K.

### 13.2 Secondary metrics

5. **Short-context sanity suite:** boolq_bn, commonsenseqa-bn, openbookqa-bn, piqa-bn, plus BanglaRQA/SQuAD_Bn if verified.
6. **Attention statistics (Q3):** concentration, heavy hitters, per-head patterns.
7. **Efficiency:** prefill latency, decode latency, throughput, peak memory, attention forward/backward time.
8. **Block statistics:** block-size distribution, effective sparsity, padding overhead.

### 13.3 Equal-budget comparisons

There are two budgets to match:

- **Training budget:** same number of tokens seen.
- **Evaluation attention budget:** same number of tokens attended per query.

For dense vs sparse, the natural comparison is **not** equal attention budget: dense attends to all tokens, sparse attends to a subset. Report both:

- **Natural comparison:** each model uses its own mechanism. This answers “what does the model achieve at its own cost?”
- **Budget-matched comparison:** restrict the dense model or the sparse model to the same number of attended tokens (NSA's 2,560-token protocol is the model). This answers “which mechanism uses a fixed budget better?”

Do not compare a sparse model at 1,536 attended tokens to a dense model at 8,192 attended tokens and attribute the difference to the mechanism alone. Report the budgets explicitly.

### 13.4 Efficiency measurement

- Measure on the actual hardware (RTX 3060 and, where possible, GTX 1660).
- Report prefill and decode separately.
- Report attention-only and end-to-end.
- Include batch size, sequence length, precision, and software versions.
- Use wall-clock, not FLOPs-only (D-50).
- Repeat measurements and report variance.

### 13.5 Statistical protocol

- **Training seeds:** the number is open. At least two per condition if compute allows; otherwise state the limitation.
- **Benchmark seeds:** ≥20 per cell.
- **Report:** mean, standard deviation, confidence intervals.
- **Tests:** paired t-test or Wilcoxon for two conditions; mixed-effects models if there are multiple sizes and seeds; correction for multiple comparisons.
- **Effect sizes:** report them, not only p-values.
- **Pre-registration:** write the primary metrics and analysis plan before the main runs. Do not fish for significant results.

---

## 14. Threats to validity

### 14.1 Internal validity

| Threat | Why it matters | Mitigation |
|---|---|---|
| Segmentation errors | Q1's aligned arm depends on sentence boundaries. | Manual audit of ~200 sentences; report inter-annotator agreement if possible; sensitivity analysis with a second segmenter. |
| Block-size mismatch | A quality difference could be a budget difference. | Match average block size and tokens attended; report distributions; include block size as a covariate. |
| Implementation bugs | A subtle mask or gate bug invalidates all results. | Unit tests: dense equivalence at k≥B, causality leak test, gradient checks, comparison to a reference implementation. |
| Data leakage | Contaminated test data inflates scores. | Document-based splits, MinHash dedup, n-gram overlap checks. |
| Hyperparameter confound | Sparse and dense models may need different LRs/batch sizes. | Use the same schedule; if a difference is necessary, tune both fairly and report it. |
| Seed variance | Small differences may be noise. | Multiple seeds; confidence intervals; pre-registered analysis. |
| Tokenizer confound | Bangla and English tokenizers differ. | Match token count, report fertility, use relative metrics for Q3. |

### 14.2 External validity

| Threat | Why it matters | Mitigation |
|---|---|---|
| Small models | 30M–125M results may not transfer to 7B+. | State the scope; use a two-point scaling check; avoid overgeneralizing. |
| News-heavy corpus | IndicCorp is news/web-heavy. | Include VĀCASPATI literary text; report domain breakdown; test on Wikipedia. |
| One language variety | Bangla has regional/register variation. | Document the corpus composition; avoid claims about “all Bangla.” |
| Tokenizer specificity | Results may depend on the Bengali BPE. | Report fertility; consider a second tokenizer as a robustness check if cheap. |
| Benchmark artificiality | Synthetic retrieval is not natural reading. | Pair with bnContextQA and short-context tasks; frame as a stress test. |

### 14.3 Construct validity

| Threat | Why it matters | Mitigation |
|---|---|---|
| Loss ≠ capability | Lower loss does not guarantee better downstream behavior. | Include retrieval and short-context tasks. |
| NIAH ≠ general long-context | Needle retrieval is a narrow stress test. | State the scope; add multi-hop and aggregation tasks. |
| Attention stats ≠ language structure | Attention patterns are correlational. | Use controlled inputs and multiple statistics; avoid causal claims. |
| “First” claims | The search may miss prior work. | Manual search; “to our knowledge” wording; update before camera-ready. |

### 14.4 Conclusion validity

| Threat | Why it matters | Mitigation |
|---|---|---|
| Multiple comparisons | Many metrics increase false positives. | Pre-register primary metrics; correct for multiple tests. |
| Small seed count | Cannot estimate variance reliably. | More seeds if compute allows; otherwise report uncertainty and limitations. |
| Compute-driven scope | The lab PC may limit the number of runs. | Prioritize the core six; treat extras as optional; document any dropped conditions. |

---

## 15. What is fixed and what is still open

### 15.1 Fixed (current working plan)

- Q1–Q3.
- Three arms: dense, MoBA-ruler, MoBA-aligned.
- Two sizes: 30M, 125M.
- 512-token blocks, top-3, 8K context.
- 2–4B tokens per model.
- Six main runs.
- IndicCorp v2 primary; VĀCASPATI complement.
- RULER-Bn synthetic benchmark, 2K–64K, depth × length.
- Home/lab hardware split.
- Research-prototype scope.
- Document-based splits, NFC, sentence segmentation, fertility audits.
- Wall-clock efficiency reporting.

### 15.2 Open (must be resolved before or during implementation)

- Exact model architecture (layers, heads, `d_model`, FFN, position encoding).
- Tokenizer library, exact vocab, special tokens, merge rules.
- Batch size, learning rate, schedule, optimizer, weight decay, precision.
- Number of training seeds.
- Data mixture ratio and exact token count.
- Split ratios and packing policy.
- Q2 design (gate-off/static arms or inference-time sweep).
- Matching procedure if aligned mean block size ≠ 512.
- RULER-Bn task list, needle templates, scoring rules, release license.
- Q3 English anchor and attention-extraction method.
- Statistical tests and success thresholds.
- Advisor approval and defense timeline.

See `open_questions.md` for the full list with priorities.

---

## 16. Execution order

This is the methodological order, not the detailed project schedule (see `project_roadmap.md`).

1. **Advisor review.** Confirm Q1–Q3, claims, compute ladder, and scope.
2. **Data access.** Accept VĀCASPATI terms; verify SlimPajama/C4; inspect bnContextQA.
3. **Corpus preprocessing.** NFC, filtering, segmentation, dedup, splits, length histogram.
4. **Tokenizer.** Train Bengali BPE; fertility audit; freeze tokenizer.
5. **Implementation.** Dense baseline, block-sparse mask, MoBA gate; correctness tests.
6. **Smoke tests.** Toy model on a small corpus; verify loss decreases; measure tokens/sec.
7. **Benchmark.** Build RULER-Bn generator, scorer, and decontamination pipeline.
8. **Forensics (early result).** Q3 on TituLLM and an English anchor; workshop-scale analysis.
9. **Main training.** Six runs with checkpointing and daily resume.
10. **Evaluation.** Loss, trailing loss, RULER-Bn, short-context suite, efficiency.
11. **Ablations.** Block size, top-k, optional gate-off/Q2 arms.
12. **Writing and release.** Thesis, benchmark, code, reproducibility pack.

The sequencing rationale: data and implementation must be correct before expensive training; the benchmark and forensics are cheap and can produce early results; the main training is the long pole.

---

## 17. Reproducibility

The thesis should release or document:

- corpus preprocessing scripts and exact source revisions,
- tokenizer files and training configuration,
- model code and configuration files,
- training scripts and hardware/software versions,
- random seeds and data order,
- evaluation scripts and prompts,
- RULER-Bn generator, dataset, and scorer,
- the decontamination procedure,
- a table of all runs with hyperparameters and final metrics.

A result that cannot be reproduced is not a thesis result. Budget time for packaging, not just for running.

---

## 18. Methodological summary in one page

- The thesis compares three models — dense, MoBA with ruler-cut blocks, and MoBA with sentence-aligned blocks — at two sizes, on Bangla, at 8K context.
- Q1 is the aligned-vs-ruler comparison at matched average block size and tokens attended.
- Q2 asks whether gating absorbs the boundary effect; the current three-arm design does not fully identify it, so a gate-off/static arm or a gate-strength sweep is needed.
- Q3 compares Bangla and English attention statistics on open models at matched token counts, with a fallback to the thesis's own twins.
- The benchmark, RULER-Bn, is a synthetic long-range retrieval suite from 2K to 64K with a depth × length grid, Bangla-native needles, and a “none” option.
- The data pipeline uses IndicCorp v2, VĀCASPATI, NFC, sentence segmentation, MinHash dedup, document-based splits, and a Bengali BPE.
- Evaluation uses loss, trailing loss, RULER-Bn, short-context sanity tasks, attention statistics, and wall-clock efficiency.
- The main threats are segmentation quality, block-size matching, implementation bugs, data leakage, seed variance, and scope creep.
- The main open decisions are the model configuration, tokenizer details, Q2 design, matching procedure, benchmark task list, Q3 anchor, and statistical thresholds.

---

*End of methodology. For the operational experiment matrix, see `experimental_design.md`. For unresolved design choices, see `open_questions.md`.*
