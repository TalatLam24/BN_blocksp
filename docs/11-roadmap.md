# Project Roadmap — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Status:** Planning document. **No implementation, data download, training run, or benchmark build has started.** M0 is partially complete (documentation); every manual task is still open.
**Companions:** `experimental_design.md` (what to build) · `open_questions.md` (what is undecided) · `decision_log.md` (what is settled)

---

## 0. How to use this roadmap

- Read the current milestone before every work session.
- A milestone is **DONE** only when its acceptance criteria are met and the evidence is stored.
- A milestone marked **BLOCKED** means a question or access issue must be resolved first; do not work around it silently.
- The timeline is **relative**, not tied to a defense date. No institutional deadline is recorded.
- The effort estimates are planning estimates, not measurements. They must be rebaselined after M1.

### 0.1 Status legend

| Status | Meaning |
|---|---|
| **DONE** | Acceptance criteria met; evidence stored. |
| **IN PROGRESS** | Work has started; not yet accepted. |
| **READY** | Dependencies met; can start now. |
| **BLOCKED** | Waiting on a decision, access, or another milestone. |
| **NOT STARTED** | No work yet. |
| **CONDITIONAL** | Only if a stated condition holds. |
| **OUT OF SCOPE** | Not part of the thesis. |

### 0.2 Snapshot at compilation

| Milestone | Status | One-line state |
|---|---|---|
| M0 — Proposal, access, novelty, decisions | **IN PROGRESS** | Advisor accepted (D-51); dataset access + novelty search still pending |
| M1 — Environment and calibration | **IN PROGRESS** | Home env set (torch cu124, CUDA verified); lab calibration pending |
| M2 — Corpus and tokenizer | NOT STARTED | No data downloaded; no tokenizer trained |
| M3 — Implementation and correctness | NOT STARTED | No code; no tests |
| M4 — Q3 forensics (early result) | NOT STARTED | No attention extraction |
| M5 — RULER-Bn benchmark | NOT STARTED | No generator, scorer, or dataset |
| M6 — Main training (six runs) | NOT STARTED | Depends on M1–M3, M5 |
| M7 — Ablations, Q2, full evaluation | NOT STARTED | Depends on M6 |
| M8 — Efficiency measurement | NOT STARTED | Depends on M3, M6 |
| M9 — Writing, release, defense | NOT STARTED | Depends on M7, M8 |

---

## 1. Timeline (relative, provisional)

The timeline is a 💡 planning estimate (D-39), not a commitment. It assumes lab access at 6–7 h/day and no major access failure.

| Month | Milestones (fast path) | Notes |
|---|---|---|
| 1 | M0 complete; M1 complete; M2 start | Advisor review is the gate; calibration is the go/no-go |
| 2 | M2 complete; M3 start | Data and tokenizer must be frozen before main runs |
| 3 | M3 complete; M4 and M5 start | Correctness tests before any expensive training |
| 4 | M5 complete; M6 start | Benchmark must be ready before main evaluation |
| 4–6 | M6 (six runs) | 6–8 weeks on the fast path; 12–14 weeks on the slow path |
| 6–7 | M7 (Q2, ablations, full evaluation) | Starts when M6 ends; on the slow path this moves to month 8 |
| 7–8 | M8 (efficiency) | Can overlap with M7 |
| 8–9 | M9 (writing, release, defense prep) | On the slow path this moves to months 9–10 |
| 9 | Defense (fast path) | Slow path: month 10 |

The table shows the **fast path**. If M1 measures low throughput or the 4B-token budget is used, M6 takes 12–14 weeks and M7–M9 shift by roughly one month. The spread is compute uncertainty, not a scheduling preference. **Do not commit to a defense date until M1 calibration replaces the planning estimate with a measured tokens/sec figure.**

**Buffer rule:** the timeline has no slack if M2/M3 slip by more than two weeks. The first thing to cut is optional experiments, not correctness tests.

---

## 2. Dependency graph

```
M0 (proposal, access, novelty, decisions)
 ├──> M1 (environment, calibration)
 │     ├──> M3 (implementation, correctness)
 │     │     ├──> M5 (benchmark harness integration)
 │     │     ├──> M6 (main training)
 │     │     └──> M8 (efficiency)
 │     └──> M4 (Q3 forensics)
 ├──> M2 (corpus, tokenizer)
 │     ├──> M3 (tokenizer integration)
 │     ├──> M5 (haystack, decontamination)
 │     └──> M6 (training data)
 └──> M5 (benchmark design can start before M1/M2)

M6 ──> M7 (ablations, Q2, full evaluation)
M3 ──> M8
M7 ──> M9
M8 ──> M9
M4 ──> M9 (Q3 chapter)
M5 ──> M9 (benchmark chapter/release)
```

### 2.1 Critical path

```
M0 advisor/access
  → M2 corpus+tokenizer
  → M3 correctness
  → M6 six runs
  → M7 evaluation
  → M9 writing
```

M1 calibration is the **go/no-go** for the compute plan. If it fails, the critical path changes (fewer tokens, fewer sizes, or a scope reduction).

### 2.2 Parallelization opportunities

- M1 (lab GPU calibration) and M2 (home CPU preprocessing) can run in parallel.
- M4 (Q3 forensics) can run before M3 is complete; it needs the environment and model access, not the thesis models.
- M5 (benchmark generation/scoring) can start once the haystack and task design are settled; it does not need the thesis models.
- M9 related-work writing can start in month 1; do not leave all writing to the end.

---

## 3. Milestones

### M0 — Proposal, access, novelty, and core decisions

**Objective:** settle the research scope, verify access and novelty, and produce a proposal that an advisor can review.

**Status:** IN PROGRESS. The documentation is done; none of the manual verifications is done.

**Depends on:** nothing.
**Blocks:** M1 (partly), M2, M4, M5, and any claim in M9.

#### Tasks

- [x] Consolidate the conversation, literature, gaps, and decisions into a knowledge base (this folder).
- [x] Draft the v2 proposal with Q1–Q3, claims A–C, method, data plan, compute plan, and risks.
- [x] Draft the bnContextQA author email (in `thesis-proposal.md`, Appendix A).
- [ ] Send the proposal to the advisor and request a meeting.
- [ ] Record the advisor's feedback verbatim and update `decision_log.md`.
- [ ] Ask the advisor the questions in `open_questions.md` §5.
- [ ] Accept the VĀCASPATI gated conditions and download the corpus.
- [ ] Inspect the bnContextQA repository (`data/`, `scripts/`) and confirm the license situation.
- [ ] Send the bnContextQA author email; record the response.
- [ ] Check SlimPajama-627B in a browser; if unavailable, adopt C4 English.
- [ ] Run the manual novelty search (ACL Anthology, Google Scholar, Semantic Scholar, Papers with Code) and log every query/result.
- [ ] Verify BARD10, HyScale, INTRA, TituLLM paper metadata, BongLLaMA, TigerLLM, and DeepSeek DSA citations.
- [ ] Confirm lab access policy: hours, storage, software installation rights, network, backup.
- [ ] Confirm thesis format, submission requirements, and defense timeline.
- [ ] Reconcile the title with the narrowed Claim B.

#### Deliverables

- Advisor-reviewed proposal (or a recorded list of requested changes).
- Access confirmation for IndicCorp, VĀCASPATI, bnContextQA.
- Novelty search log with dates and queries.
- Updated `decision_log.md` and `open_questions.md`.

#### Acceptance criteria

- The advisor has responded, and their feedback is recorded with a date.
- Every claim in the proposal is either verified or explicitly marked provisional.
- Every dataset used in the core plan has confirmed access or a documented fallback.
- The novelty search covers the queries in `open_questions.md` Q-06 (at minimum the ten listed there), plus the adjacent papers.
- No document attributes a decision to the supervisor without a recorded statement.

#### Risks

- Advisor rejects the scope or asks for a different mechanism.
- VĀCASPATI access is denied or delayed.
- Prior work is found that pre-empts Claim A or C.
- The lab imposes restrictions that invalidate the training plan.

#### Effort

2–4 weeks, part-time, dominated by waiting for the advisor and access approvals.

---

### M1 — Environment, calibration, and go/no-go

**Objective:** prove that the hardware and software can run the planned models, measure real throughput, and decide whether the six-run plan is feasible.

**Status:** NOT STARTED.
**Depends on:** M0 (lab access, at least partial).
**Blocks:** M3, M6, M8, and the token-budget decision.

#### Tasks

- [ ] Inventory the lab PC: GPU model and VRAM, CPU, RAM, disk free space, driver, CUDA, Python.
- [ ] Inventory the home PC: GTX 1660 6 GB, i3-7100, 16 GB RAM, disk.
- [ ] Create a reproducible Python environment (lockfile) with PyTorch and the attention kernels.
- [ ] Test FlashAttention-2 compatibility on the RTX 3060 (Ampere) and GTX 1660 (Turing TU116).
- [ ] Test the MoBA reference implementation / Triton kernel on the RTX 3060; record whether it runs, and at what block size.
- [ ] Implement a microbenchmark for matmul, attention forward/backward, and a full training step.
- [ ] Measure tokens/sec and peak memory for the 30M configuration at 8K.
- [ ] Measure tokens/sec and peak memory for the 125M configuration at 8K.
- [ ] Repeat on the GTX 1660 for the toy configuration; record the limitations.
- [ ] Test checkpoint save/resume and measure checkpoint size/time.
- [ ] Test BF16 and FP16 stability for 1,000 steps at the target configuration.
- [ ] Write the calibration report with all measurements and the resulting feasible token budget.
- [ ] Make the go/no-go decision: six runs at 2–4B, reduced plan, or scope change.

#### Deliverables

- `reports/m1_calibration.md` with a table of measured tokens/sec, memory, and kernel support.
- Environment lockfile and install notes.
- A recorded decision on the token budget and run plan.
- A list of any configuration changes forced by hardware.

#### Acceptance criteria

- Tokens/sec is measured, not estimated, for both model sizes on the lab GPU.
- The 125M configuration either fits at 8K with the planned effective batch or has a documented fallback.
- Checkpoint/resume works and is verified.
- The attention kernel runs on the lab GPU, or the fallback kernel is identified and timed.
- The calibration report states whether the six-run plan fits the available lab hours.
- `decision_log.md` records the token-budget decision and any hardware-forced changes.

#### Risks

- The MoBA kernel does not support the RTX 3060 or the chosen block size.
- 125M at 8K does not fit even with gradient checkpointing.
- Measured throughput is far below the planning estimate (see `experimental_design.md` §9.6).
- The lab PC has restrictions on installing CUDA/Triton.
- Storage is insufficient for checkpoints.

#### Effort

1–2 weeks, assuming no driver/kernel blockers.

---

### M2 — Corpus, preprocessing, and tokenizer

**Objective:** produce a frozen, deduplicated, document-split Bangla corpus and a frozen Bengali tokenizer, with auditable manifests and fertility statistics.

**Status:** NOT STARTED.
**Depends on:** M0 (access), M1 (environment, for tokenizer training on the home PC).
**Blocks:** M3 integration, M5 haystack, M6.

#### Tasks

- [ ] Download or stream a reproducible IndicCorp v2 `ben_Beng` sample; record the revision and row count.
- [ ] Download VĀCASPATI after accepting the gated terms; record the license text at acceptance time.
- [ ] Apply NFC normalization and script filtering.
- [ ] Remove boilerplate; audit 100 documents.
- [ ] Implement Bangla sentence segmentation (danda rules + BNLP/tool pass).
- [ ] Audit ~200 sentences manually; record the error rate and the failure types.
- [ ] Run exact dedup and MinHash near-dedup; record parameters and duplicate rates.
- [ ] Split by document into train/val/test; record ratios and counts.
- [ ] Build the long-document pool (≥32K tokens); record the count and source mix.
- [ ] Train 2–3 tokenizer candidates (vocab ~32K, different initialization/normalization).
- [ ] Compute fertility (tokens/word, tokens/char, tokens/sentence) for each candidate and each split.
- [ ] Choose and freeze the tokenizer; record the hash.
- [ ] Tokenize and pack the corpus according to the chosen packing policy (Q-24).
- [ ] Build the manifest with `doc_id`, hashes, token counts, and split labels.
- [ ] Run the contamination scan against benchmark sources.
- [ ] Prepare the English control corpus (SlimPajama or C4) and record the license.
- [ ] Write the data card: sources, licenses, preprocessing, counts, limitations.

#### Deliverables

- Frozen tokenizer files + hash + training config.
- Train/val/test manifests + hashes.
- Long-document pool manifest.
- Fertility report.
- Segmentation audit report.
- Dedup and contamination report.
- Data card.

#### Acceptance criteria

- The tokenized training split contains at least the chosen token budget (2–4B) without undocumented repetition.
- No `doc_id` appears in more than one split; near-duplicate cross-split matches are removed.
- The ~200-sentence audit is complete, with an error rate and examples.
- Fertility is reported for every split and every tokenizer candidate.
- The tokenizer is frozen and hashed; a round-trip test passes.
- The long-document pool has enough documents for a stable estimate, and the count is reported.
- The packing policy is documented (even if it is “document-only windows”).
- The data card records licenses and access conditions.

#### Risks

- IndicCorp Bengali is more news-heavy and shorter than expected.
- VĀCASPATI access fails or the literary register is too different.
- Sentence segmentation quality is poor, which would confound Q1.
- Dedup removes more data than expected, leaving less than the token budget.
- The tokenizer produces very high fertility, making 8K contexts too short linguistically.
- The packing policy leaks cross-document attention.

#### Effort

3–5 weeks, mostly CPU work on the home PC; can overlap with M1.

---

### M3 — Implementation and correctness

**Objective:** implement a dense baseline and a MoBA-style block-sparse attention layer that are numerically correct, then integrate the data pipeline and training loop.

**Status:** NOT STARTED.
**Depends on:** M1 (environment, kernel support), M2 (tokenizer for integration).
**Blocks:** M5 harness integration, M6, M8.

#### Tasks

- [ ] Create the repository skeleton and config system.
- [ ] Implement the dense causal transformer with the chosen architecture slots.
- [ ] Instantiate 30M and 125M configurations; count parameters; record exact counts.
- [ ] Implement the block-sparse attention layer with:
  - fixed block formation,
  - mean-Key block summaries,
  - top-k gate,
  - own-block inclusion,
  - causal masking,
  - exact attention over selected tokens,
  - a force-all-blocks switch for testing.
- [ ] Implement the ruler block former.
- [ ] Implement the aligned block former (greedy sentence accumulation).
- [ ] Implement the training loop with gradient accumulation, mixed precision, and gradient checkpointing.
- [ ] Implement checkpoint/resume with optimizer, scheduler, data position, and RNG state.
- [ ] Implement the evaluation harness for loss/perplexity on a tiny model.
- [ ] Write and pass T1–T9, T13, T14 (`experimental_design.md` §7).
- [ ] Run a tiny overfit test: one batch, loss → near zero.
- [ ] Run a 1,000-step stability test at the target configuration.
- [ ] Run a 100-step 8K memory test on the lab GPU.
- [ ] Freeze the model config and hash it.
- [ ] Document the implementation and the test results.

#### Deliverables

- Working code for dense and block-sparse attention.
- Test suite with results.
- Exact parameter counts for both sizes.
- Frozen model config + hash.
- A short implementation note explaining the mask, gate, and block formers.

#### Acceptance criteria

- T1 dense equivalence passes within tolerance.
- T2 causality leak test passes at block boundaries.
- T3 renormalization matches a manual gather-and-softmax implementation.
- T4 own-block inclusion holds for every query.
- T5 all parameters receive finite, nonzero gradients.
- T8 aligned invariants hold on synthetic and real documents.
- T9 ruler invariants hold.
- T13 initial loss ≈ `ln(V)` and the tiny overfit test reaches near-zero loss.
- T14 no NaN/Inf for 1,000 steps.
- The 100-step 8K run completes on the lab GPU without OOM.
- The config is frozen; no `TBD` remains in training-relevant fields.

#### Risks

- A subtle mask bug invalidates all results.
- The aligned block former mishandles oversized sentences or document boundaries.
- The MoBA kernel cannot handle variable block sizes efficiently.
- The 125M model does not fit at 8K.
- Checkpoint/resume does not reproduce the data order.
- The gate is degenerate from initialization.

#### Effort

3–5 weeks. Do not compress the correctness tests to save time; they save more time than they cost.

---

### M4 — Q3 attention forensics (early result)

**Objective:** produce a first, publishable comparison of Bangla and English attention statistics using open models, before the expensive training runs.

**Status:** NOT STARTED.
**Depends on:** M1 (environment), M0 (model access).
**Blocks:** M7 (Q3 analysis), M9 (Q3 chapter).

#### Tasks

- [ ] Confirm access to TituLLM (`hishab/titulm-llama-3.2-{1b,3b}-v2.0`) and an English anchor.
- [ ] Decide the English anchor (Q-31): Llama-3.2-3B for architecture matching, or Llama-3.1-8B/Qwen2.5-7B for a stronger anchor.
- [ ] Build matched Bangla and English document sets (token count, domain, document count).
- [ ] Implement streaming attention extraction (no full-matrix storage).
- [ ] Compute the three core statistics: concentration, heavy hitters, per-head patterns.
- [ ] Add positional histograms and selected-block morphology as secondary analyses.
- [ ] Repeat across layers, heads, and documents; report distributions.
- [ ] Run a sanity check on a small model where full attention can be inspected directly.
- [ ] Write the forensics report with limitations.

#### Deliverables

- Attention-extraction code.
- Matched BN/EN document manifests.
- Statistics tables and plots.
- A report with the three core findings (or null results) and limitations.

#### Acceptance criteria

- Attention is extracted correctly on a model where the full matrix can be checked.
- The BN and EN sets are matched in token count (and domain where possible).
- Statistics are reported as distributions over documents, not single examples.
- The report states the tokenizer, model, layer/head coverage, and context length.
- Any mismatch (model size, architecture, domain) is disclosed.
- The fallback plan is stated if TituLLM is unsuitable.

#### Risks

- Attention extraction runs out of memory at 4K.
- TituLLM's architecture or tokenizer makes a matched comparison impossible.
- The English anchor is a different size/family, confounding the language comparison.
- The statistics show no difference, which weakens the Q3 story (but is still a result).
- The model license restricts use.

#### Effort

2–3 weeks. This is the cheapest path to an early result and should not wait for M6.

---

### M5 — RULER-Bn benchmark

**Objective:** build, validate, and decontaminate a Bangla synthetic long-range retrieval benchmark with a depth × length grid, then run baselines.

**Status:** NOT STARTED.
**Depends on:** M2 (haystack), M3 (harness integration for the thesis models; the generator/scorer can be built independently).
**Blocks:** M6 evaluation, M7 analysis, M9 benchmark chapter.

#### Tasks

- [ ] Decide the task list (Q-35): start with single-needle, multi-needle, multi-key, “none,” and one aggregation/tracking task.
- [ ] Design Bangla-native needle templates (numerals, names, dates, places, common words).
- [ ] Build the haystack from decontaminated Bangla Wikipedia/Banglapedia/VĀCASPATI excerpts.
- [ ] Implement the generator with fixed seeds and a manifest per example.
- [ ] Implement the scorer (exact match, F1, numeric match, “none” detection).
- [ ] Generate the 2K–64K × depth grid; verify all cells exist.
- [ ] Run a human validation sample: check that questions are answerable, needles are findable, and “none” cases are correct.
- [ ] Measure scorer agreement with human answers; record the agreement rate.
- [ ] Run decontamination checks against train/val/test and bnContextQA.
- [ ] Run at least one open dense model as a baseline.
- [ ] Write the dataset card and release plan (license open, Q-42).
- [ ] Freeze generator and scorer versions.

#### Deliverables

- RULER-Bn generator, dataset, scorer, and baseline results.
- Dataset card with construction, decontamination, and limitations.
- Human-validation report.
- Frozen version hashes.

#### Acceptance criteria

- Every length × depth cell is generated with ≥20 examples (D-49).
- The scorer agrees with human answers on the validation sample at a recorded rate.
- No haystack document overlaps training/test; needles are absent from training.
- “None” cases are included and scored separately.
- At least one external model has a baseline heatmap.
- The dataset card documents sources, licenses, and known failure modes.
- The release license is chosen or explicitly deferred with a date.

#### Risks

- Bangla needle design is harder than expected (morphology, numerals, date formats).
- Models solve the tasks by surface shortcuts rather than retrieval.
- The haystack is too easy or too hard, compressing the heatmap.
- Decontamination removes too much text.
- Human validation is expensive.
- The benchmark overlaps bnContextQA conceptually.

#### Effort

3–5 weeks. Can start early and run in parallel with M3.

---

### M6 — Main training: six runs

**Objective:** train the six core models to the planned token budget with matched configurations, checkpointing, and complete logs.

**Status:** NOT STARTED.
**Depends on:** M1 (calibration), M2 (data/tokenizer), M3 (implementation/tests), M5 (evaluation readiness), Q-18/Q-36 decisions.
**Blocks:** M7, M8.

#### Tasks

- [ ] Write the pre-registration: primary metrics, seeds, tests, equivalence margins (Q-30).
- [ ] Freeze all configs and hashes.
- [ ] Verify the pre-flight gate for each run.
- [ ] Train `dense-30m`.
- [ ] Train `ruler-30m`.
- [ ] Train `align-30m`.
- [ ] Train `dense-125m`.
- [ ] Train `ruler-125m`.
- [ ] Train `align-125m`.
- [ ] Run scheduled validation and save checkpoints.
- [ ] Monitor gate statistics and loss stability.
- [ ] Record every run in the registry, including interruptions.
- [ ] Complete the matched-training audit table.
- [ ] Run the initial evaluation on final and best-validation checkpoints.

#### Deliverables

- Six completed runs (or a documented reduction).
- Full run registry.
- Checkpoints, logs, and loss curves.
- Matched-training audit.
- Initial evaluation results.

#### Acceptance criteria

- All six runs reach the planned token budget, or every shortfall is documented and justified.
- Matching invariants hold (or deviations are recorded).
- No run has an unresolved NaN/Inf or data-order failure.
- Checkpoints are backed up and checksummed.
- The matched-training audit shows no silent mismatch.
- The pre-registration predates the first main run.
- The run registry is complete, including failed/aborted runs.

#### Risks

- Throughput is lower than calibrated; the token budget must shrink.
- Lab access is interrupted.
- Sparse training is unstable at small scale.
- A checkpoint corrupts or a disk fails.
- The aligned arm's block sizes make the comparison invalid.
- The dense 125M run consumes most of the lab time.
- Power/thermal throttling reduces throughput.

#### Effort

6–14 weeks of lab time, depending on measured throughput. This is the long pole; everything else should be ready before it starts.

---

### M7 — Ablations, Q2, and full evaluation

**Objective:** answer Q1 and Q2 with the pre-registered analysis, run the full evaluation suite, and produce the results chapter.

**Status:** NOT STARTED.
**Depends on:** M6, M5, Q-18 decision.
**Blocks:** M9.

#### Tasks

- [ ] Execute the Q2 design chosen in Q-18 (static arms, gate sweep, or documented limitation).
- [ ] Run block-size and top-k ablations if compute allows (X-BS, X-K).
- [ ] Evaluate validation/test loss, perplexity, and trailing loss.
- [ ] Evaluate RULER-Bn at 2K–16K for the twins; collect external baselines for 32K–64K.
- [ ] Evaluate the short-context sanity suite.
- [ ] Run the statistical analysis per the pre-registration.
- [ ] Run error analysis on RULER-Bn failures (depth, length, task, needle type).
- [ ] Analyze gate behavior (entropy, selected distance, own-block share).
- [ ] Produce the results tables and heatmaps.
- [ ] Write the results and discussion chapter draft.
- [ ] Record all deviations from the pre-registration.

#### Deliverables

- Complete results tables and figures.
- Statistical analysis report.
- Q2 answer or documented limitation.
- Error-analysis report.
- Results/discussion chapter draft.

#### Acceptance criteria

- The pre-registered primary analysis is completed as specified.
- All six runs are included; no cherry-picking.
- Confidence intervals and effect sizes are reported.
- Q2 is either answered with the chosen design or explicitly limited.
- RULER-Bn results include per-task and averaged heatmaps.
- Negative and null results are reported.
- The discussion separates evidence from speculation.

#### Risks

- Q2 cannot be identified with the available runs.
- The aligned-vs-ruler difference is within noise.
- RULER-Bn is too easy or too hard for the twins.
- Multiple-comparison correction erases marginal effects.
- Time runs out before the ablations.

#### Effort

3–5 weeks, overlapping with M8.

---

### M8 — Efficiency measurement

**Objective:** measure wall-clock cost and memory on the actual hardware, and report the efficiency story honestly.

**Status:** NOT STARTED.
**Depends on:** M3 (kernels), M6 (trained models).
**Blocks:** M9 (efficiency chapter).

#### Tasks

- [ ] Build the timing harness with warmup and repeated measurements.
- [ ] Measure prefill latency at 2K, 4K, 8K, 16K.
- [ ] Measure decode latency per token at the same lengths.
- [ ] Measure attention forward/backward time in isolation.
- [ ] Measure end-to-end training step time.
- [ ] Measure peak memory.
- [ ] Measure aligned-block padding/gather overhead.
- [ ] Repeat on the RTX 3060 and, where possible, the GTX 1660.
- [ ] Compare against dense and, if available, a reference kernel.
- [ ] Write the efficiency chapter with hardware/software details.

#### Deliverables

- Timing harness and raw measurements.
- Efficiency tables and plots.
- A note on kernel limitations and padding overhead.
- Efficiency chapter draft.

#### Acceptance criteria

- All measurements include GPU, driver, CUDA, PyTorch, kernel version, batch size, sequence length, and precision.
- Prefill and decode are reported separately.
- Results are wall-clock, not FLOPs-only (D-50).
- Variance across repeats is reported.
- Any kernel that does not run on a GPU is stated, not extrapolated.
- The aligned arm's overhead is reported honestly.

#### Risks

- The sparse kernel is slower than dense at 8K because of overhead.
- The GTX 1660 cannot run the kernel.
- Timing is noisy on a shared lab machine.
- The efficiency story contradicts the quality story.

#### Effort

1–2 weeks.

---

### M9 — Writing, release, and defense

**Objective:** produce the thesis, release the benchmark and code, and defend the work.

**Status:** NOT STARTED.
**Depends on:** M7, M8, M4, M5.
**Blocks:** graduation.

#### Tasks

- [ ] Write the thesis outline and chapter plan.
- [ ] Write the introduction and motivation (with the Bangla tokenization evidence).
- [ ] Write the related work (from `literature_review.md`, with corrections).
- [ ] Write the methodology (from `methodology.md` and `experimental_design.md`).
- [ ] Write the results and discussion (from M7).
- [ ] Write the efficiency chapter (from M8).
- [ ] Write the Q3 chapter (from M4).
- [ ] Write the benchmark chapter (from M5).
- [ ] Write the limitations and threats to validity.
- [ ] Prepare the reproducibility pack.
- [ ] Release RULER-Bn (dataset, generator, scorer, datasheet).
- [ ] Release code and configs; release checkpoints if licenses permit.
- [ ] Run the reproducibility test in a clean environment.
- [ ] Prepare the defense slides and practice.
- [ ] Submit and defend.

#### Deliverables

- Complete thesis draft.
- Reproducibility pack.
- Public benchmark release.
- Code release.
- Defense slides.

#### Acceptance criteria

- Every claim has a citation or an experiment.
- Every “first” claim is backed by the recorded search and worded as “to our knowledge.”
- The limitations chapter states the scale, corpus, and benchmark constraints.
- The reproducibility test passes.
- The benchmark and code are released with licenses.
- The advisor approves the final draft.
- The defense answers the likely questions about Q2 identification, matching, and scale.

#### Risks

- Writing takes longer than planned.
- The advisor requests major revisions.
- The benchmark release has a license problem.
- A result is weaker than hoped; the framing must adjust without overclaiming.
- The defense committee challenges the “first” claims or the small scale.

#### Effort

8–12 weeks, starting earlier for related work and methods.

---

## 4. Critical path and decision gates

| Gate | Decision | Deadline | Consequence if missed |
|---|---|---|---|
| G1 | Advisor approves scope and claims | End of M0 | Do not start M6; revise scope |
| G2 | VĀCASPATI access confirmed | M0/M2 | Use concatenated news; document |
| G3 | M1 calibration says six runs fit | End of M1 | Reduce tokens/sizes; update plan |
| G4 | Correctness tests pass | End of M3 | Do not start M6 |
| G5 | Q2 design chosen | Before M6 | Q2 becomes a documented limitation |
| G6 | Matching procedure chosen | Before M6 | Q1 comparison may be invalid |
| G7 | Pre-registration written | Before first M6 run | Results become exploratory |
| G8 | Benchmark decontaminated and validated | Before M6 evaluation | Retrieval results are not credible |
| G9 | Seeds decided | Before M6 | No variance estimate; state limitation |
| G10 | Storage/backup confirmed | Before M6 | Risk of losing long runs |

---

## 5. Risk register

Likelihood and impact are qualitative (Low/Medium/High).

| ID | Risk | Likelihood | Impact | Mitigation | Trigger |
|---|---|---|---|---|---|
| R-01 | Advisor rejects the scope or claims | Medium | High | Early meeting; bring alternatives; narrow claims | Advisor feedback |
| R-02 | VĀCASPATI access denied/delayed | Medium | Medium | Use concatenated news; document; proceed with IndicCorp | Access response |
| R-03 | Sentence segmentation is poor | Medium | High | Manual audit; second segmenter sensitivity check; improve rules | Audit error rate |
| R-04 | Implementation bug invalidates results | Medium | High | T1–T9 tests; reference comparison; code review | Test failure |
| R-05 | Throughput far below estimate | High | High | M1 calibration; reduce tokens; 30M-first fallback | Calibration |
| R-06 | Lab access reduced or interrupted | Medium | High | Checkpoint frequently; plan 30M matrix; cloud fallback if funded | Access log |
| R-07 | 125M OOM at 8K | Medium | Medium | Gradient checkpointing; micro-batch 1; reduce context; record | 100-step test |
| R-08 | Sparse training unstable | Medium | Medium | Monitor; hybrid 90/10; lower LR; dense warmup (recorded) | Loss spikes/NaN |
| R-09 | Benchmark contamination | Medium | High | Document-level splits; n-gram scan; decontamination report | Scan result |
| R-10 | Q2 not identified by the design | High | Medium | Add static arms if compute; otherwise state limitation | Q-18 decision |
| R-11 | TituLLM attention extraction fails | Medium | Medium | Fallback to own twins; smaller model; alternative open model | M4 test |
| R-12 | Novelty pre-empted by prior work | Medium | High | Manual search early; narrow claims; cite generously | Search result |
| R-13 | Data license problem | Low | High | Verify licenses; keep evidence; do not release restricted text | License check |
| R-14 | Checkpoint/disk failure | Low | High | Atomic writes; checksums; two copies; backup | Storage check |
| R-15 | Scope creep (chatbot, SFT, kernels) | Medium | Medium | Refer to D-36; defer to “future work” | New feature request |
| R-16 | Only one training seed | High | Medium | Estimate variance at 30M; state limitation; avoid overclaiming | Q-36 decision |
| R-17 | Benchmark release license unclear | Medium | Medium | Choose a license early; document; ask advisor | M5 release |
| R-18 | Timeline slips past defense | Medium | High | Monthly rebaseline; cut optional runs first; write early | Monthly review |
| R-19 | Aligned mean block size far from 512 | Medium | High | Q-17 matching procedure; report distribution; covariate | M2 measurement |
| R-20 | Gate degenerates to local blocks | Medium | Medium | Monitor gate entropy/distance; report; diagnose | Training logs |

---

## 6. Manual task checklist

These tasks cannot be completed by an AI assistant with the current tools. They are the student's responsibility.

### 6.1 Access and administration

- [ ] Send the proposal to the advisor.
- [ ] Meet the advisor; record feedback.
- [ ] Confirm thesis format, submission rules, and defense date.
- [ ] Confirm lab usage policy (hours, storage, software, network).
- [ ] Confirm whether cloud compute is available or funded.
- [ ] Accept VĀCASPATI terms; download; record the license text.
- [ ] Verify SlimPajama-627B in a browser; fallback to C4.
- [ ] Clone and inspect bnContextQA; confirm license status.
- [ ] Email bnContextQA authors; record the response.
- [ ] Verify the licenses of the hishab short-context eval sets.
- [ ] Verify the licenses of English Wikipedia/C4/SlimPajama samples.
- [ ] Confirm backup storage for checkpoints.

### 6.2 Verification

- [ ] Run the manual novelty search; log queries, dates, and results.
- [ ] Verify BARD10 metadata.
- [ ] Verify HyScale and INTRA metadata.
- [ ] Verify TituLLM paper title/authors.
- [ ] Locate BongLLaMA and TigerLLM; record licenses and context lengths.
- [ ] Verify DeepSeek-V3.2/DSA citation.
- [ ] Verify LongBench subset caveats before quoting NSA scores.
- [ ] Verify VĀCASPATI and IndicCorp paper citations.

### 6.3 Hardware and measurement

- [ ] Record lab GPU model, VRAM, driver, CUDA, PyTorch.
- [ ] Record home GPU/CPU/RAM/disk.
- [ ] Measure tokens/sec for 30M and 125M at 8K.
- [ ] Measure peak memory.
- [ ] Test FlashAttention/Triton/MoBA kernel compatibility.
- [ ] Test checkpoint/resume.
- [ ] Test BF16/FP16 stability.
- [ ] Record storage available for checkpoints.

### 6.4 Decisions

- [ ] Architecture configuration (Q-32).
- [ ] Tokenizer configuration (Q-33).
- [ ] Optimization settings (Q-34).
- [ ] Token budget after calibration (Q-34/M1).
- [ ] Training seeds (Q-36).
- [ ] Split ratios (Q-25).
- [ ] Packing policy (Q-24).
- [ ] Q2 design (Q-18).
- [ ] Matching procedure (Q-17).
- [ ] Success criteria and equivalence margins (Q-30).
- [ ] Benchmark task list (Q-35).
- [ ] Q3 anchor (Q-31).
- [ ] Release license (Q-42).

---

## 7. Next concrete actions

In order. Do not skip the advisor gate.

1. **Send the advisor a short message** with the proposal link and the five highest-priority questions (scope, Q2 design, matching, compute, Q3). Ask for a meeting.
2. **Accept VĀCASPATI terms** and download the corpus; record the license text.
3. **Open SlimPajama-627B in a browser**; if it is inaccessible, record C4 as the English control.
4. **Clone bnContextQA**, inspect `data/` and `scripts/`, and send the author email.
5. **Run the manual novelty search** with the seven queries; save the results.
6. **Inventory the lab PC** and record the exact GPU/driver/CUDA/PyTorch versions.
7. **Run a minimal throughput microbenchmark** on the lab PC (even a dense transformer at 8K) to replace the planning estimate.
8. **Fill the architecture worksheet** with a candidate configuration; count parameters; check it hits 30M/125M.
9. **Choose a tokenizer candidate** and run a fertility pilot on a small IndicCorp sample.
10. **Start M2 preprocessing** on the home PC while the lab calibration is pending.

Items 1–5 are M0. Items 6–10 begin M1/M2. None requires the main training runs.

---

## 8. Weekly cadence and tracking

A suggested routine, not a decision:

- **Monday:** review the roadmap; pick one milestone task; write the week's expected output.
- **Daily:** append to a work log: what was done, what broke, what was measured, what decision is needed.
- **Wednesday:** check the run registry and any long-running jobs; verify checkpoints.
- **Friday:** update the milestone status; record decisions; back up logs and configs.
- **Biweekly:** advisor update with a one-page summary: progress, blockers, decisions needed.
- **Monthly:** rebaseline the timeline against measured throughput and remaining tasks.

### 8.1 Work log template

```
Date:
Milestone:
Task:
What was done:
Evidence (files, hashes, measurements):
What broke / what is uncertain:
Decision needed:
Next action:
```

### 8.2 Decision-needed template

```
Question:
Why now:
Options:
Recommendation:
Who decides:
Deadline:
```

---

## 9. Definition of done

The thesis is done when:

1. **The core six runs exist** (or a documented reduction), with matched configurations and complete logs.
2. **Q1 is answered** with a pre-registered comparison, effect sizes, and uncertainty.
3. **Q2 is answered or explicitly limited**, with the design gap disclosed.
4. **Q3 is completed or explicitly downgraded**, with the fallback documented.
5. **RULER-Bn is built, validated, decontaminated, and released** with a datasheet and baseline results.
6. **The efficiency story is measured on real hardware**, not extrapolated.
7. **The limitations chapter** states the scale, corpus, tokenizer, benchmark, and single-language constraints.
8. **Every “first” claim** is backed by a recorded search and worded provisionally.
9. **The reproducibility pack** passes a clean-environment test.
10. **The advisor approves** the final draft.
11. **The defense** is completed.

A thesis with a well-controlled null result on Q1, a validated benchmark, and an honest efficiency analysis is a successful thesis. A thesis with an overclaimed positive result and a broken control is not.

---

## 10. Change control

- Update this roadmap when a milestone's status or acceptance criteria change.
- Record the reason and date, not just the new state.
- Do not delete a missed milestone; mark it and explain.
- If the timeline slips, cut optional experiments before cutting correctness tests or the core six runs.
- If a decision changes the run matrix, update `decision_log.md`, `experimental_design.md`, and this roadmap together.

---

*End of roadmap. For the operational details behind each milestone, read `experimental_design.md`. For unresolved questions, read `open_questions.md`.*
