# Open Questions, Assumptions, and Contradictions — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Status:** Living register. Every unresolved item in the project should appear here. If an item is not here and not in `decision_log.md`, it is probably being assumed silently — which is a bug.
**Companions:** `decision_log.md` (settled/provisional decisions) · `experimental_design.md` (where the blanks are used) · `project_roadmap.md` (what each item blocks)

---

## 0. How to use this document

### 0.1 The rule

> **A question is not resolved by choosing the most convenient answer. It is resolved by evidence, an explicit student decision, or a recorded advisor instruction.**

When a question is resolved:

1. Add the decision to `decision_log.md` with an ID, date, status, source, and consequence.
2. Change the question's status here to **RESOLVED**, with a pointer to the decision ID.
3. Do not delete the question. Keep the history.

### 0.2 Priority legend

| Priority | Meaning | Consequence of leaving it open |
|---|---|---|
| **P0** | Blocks a milestone or invalidates a core comparison | Do not start the blocked work |
| **P1** | Blocks a major deliverable or a credible result | Can start preparatory work, but not the deliverable |
| **P2** | Affects quality, framing, or reproducibility | Can proceed with a recorded assumption |
| **P3** | Nice to resolve; low immediate impact | Defer |

### 0.3 Status legend

| Status | Meaning |
|---|---|
| **OPEN** | No resolution. |
| **INVESTIGATING** | Work is underway; no answer yet. |
| **PROPOSED** | A recommendation exists, recorded in `decision_log.md` as PROPOSED; not adopted. |
| **RESOLVED** | Answered by evidence or an explicit decision; pointer to decision ID. |
| **DEFERRED** | Consciously postponed; must state the consequence. |
| **MOOT** | No longer relevant because the underlying plan changed; keep for history. |

### 0.4 What is *not* open

See §4. Do not reopen settled decisions without new evidence. Re-litigating the topic, the mechanism, or the block-formation rule wastes the project's time.

---

## 1. Active assumptions register

These are working assumptions currently used to keep planning moving. **None is verified.** Each must be tested or replaced. An assumption is not a decision.

| ID | Assumption | Why it is assumed | How to verify | Deadline | If false |
|---|---|---|---|---|---|
| A-01 | Bangla sentence segmentation (danda rules + BNLP/tool) is accurate enough for the aligned arm. | No segmenter audit has been run. | Manual audit of ~200 sentences; error rate and failure types. | M2 | Q1 is confounded; improve rules or change the design (Q-49). |
| A-02 | IndicCorp v2 `ben_Beng` is representative enough of general Bangla for a mechanism study. | It is the cleanest licensed large corpus available. | Register/domain breakdown; compare with Wikipedia/news samples; length histogram. | M2 | Add VĀCASPATI/Wikipedia, or narrow the claim to news/web Bangla. |
| A-03 | VĀCASPATI access will be granted under MIT terms. | The card says MIT but gated; access not yet accepted. | Accept the gate; record the license text. | M0/M2 | Use concatenated news as the long-document fallback; document. |
| A-04 | A 125M model at 8K fits on the 12 GB RTX 3060 with gradient checkpointing and micro-batch 1–2. | Arithmetic suggests it is possible; no test. | 100-step 8K memory test in M1/M3. | M1 | Reduce context, use GQA/activation offload, or drop 125M (Q-51). |
| A-05 | Effective training throughput is roughly 5–10 TFLOPS on the RTX 3060. | Consumer Ampere peak is higher; small models rarely reach peak. | Measure tokens/sec in M1. | M1 | Token budget or model matrix shrinks (Q-34). |
| A-06 | 2–4B tokens is enough to train a stable, meaningful 30M/125M Bangla LM. | Common small-model practice; no local evidence. | Loss curves, validation loss, comparison across token budgets if possible. | M6 | Increase tokens (expensive) or narrow claims; report undertraining. |
| A-07 | A Bengali BPE with ~32K vocab yields roughly 1.9 tokens/word. | Derived from BengaliBPE's 0.363 tokens/char × KUMono's 5.34 chars/word. | Fertility audit on the actual corpus. | M2 | Block-size interpretation changes; token budget in words changes. |
| A-08 | A 512-token block holds roughly 260–270 Bangla words. | Derived from A-07. | Measure words per 512 tokens on the corpus. | M2 | Q1 motivation and block-size discussion must be revised. |
| A-09 | “Top-3” means 3 total blocks including the query's own block. | 81.25% sparsity = 1,536/8,192 = 3×512; but MoBA's wording is ambiguous. | Check the official MoBA code and paper footnote (Q-23). | M3 | Sparsity changes to 75%; must fix before training. |
| A-10 | TituLLM attention can be extracted at 4K within memory. | It is a 1B/3B Llama-style model; eager attention is expensive but possible with streaming. | Prototype extraction in M4. | M4 | Fallback to smaller model or own twins (Q-31). |
| A-11 | bnContextQA can be used for evaluation without a formal license. | The repo is public but has no license file. | Inspect repo; email authors; record permission (Q-13). | M0/M5 | Do not use it; rely on RULER-Bn and short-context suite. |
| A-12 | The hishab short-context eval sets are usable and correctly formatted. | They are public on HF. | Check cards, licenses, and a sample batch (Q-43). | M5 | Replace with verified Bangla tasks or drop the suite. |
| A-13 | An English control corpus can be matched to the Bangla corpus in token count and domain. | C4/SlimPajama/Wikipedia are available in principle. | Verify access, license, and domain; build matched sample (Q-14). | M4 | Q3 becomes a weaker, unmatched comparison; disclose. |
| A-14 | One training seed per main run may be the only feasible option. | Compute is tight. | Decide after M1 calibration (Q-36). | M6 | No variance estimate; cannot claim small differences. |
| A-15 | The aligned arm's mean block size will be close enough to 512 that a simple matching procedure works. | The greedy algorithm targets 512 ±20%. | Measure on the corpus in M2; apply Q-17. | M2 | Matching procedure changes; Q1 validity at risk. |
| A-16 | RULER-Bn synthetic tasks will not be solvable by trivial shortcuts. | Needle retrieval is designed to require context access. | Human validation; baseline model results; adversarial checks. | M5 | Redesign tasks/haystack; benchmark claim weakens. |
| A-17 | Training at 8K will produce measurable long-context differences at 30M–125M. | MoBA/NSA show effects at larger scale; small-scale evidence is absent. | M6/M7 results. | M7 | Null result at small scale; report honestly and discuss scale. |
| A-18 | Lab access will remain at 6–7 h/day for the training period. | Student-provided constraint; no written guarantee. | Confirm with lab/admin (Q-03). | M1 | Extend timeline or reduce runs (Q-52). |
| A-19 | Enough storage exists for data, checkpoints, and logs (~200–300 GB). | Not measured. | Inventory disk in M1. | M1 | Reduce checkpoint retention or buy/attach storage. |
| A-20 | The advisor will approve the scope without major changes. | The proposal is a draft; no feedback yet. | Advisor meeting in M0. | M0 | Revise scope, claims, or timeline (Q-01). |

### 1.1 Assumption hygiene

- An assumption that survives past its deadline without verification becomes a **risk**, not a plan.
- Do not cite an assumption as a fact in the thesis. Either verify it or label it as a limitation.
- If an assumption is falsified, record the consequence in `decision_log.md`; do not quietly change the plan.

---

## 2. Open questions

### Group A — Supervision, scope, and resources

---

#### Q-01 — Advisor sign-off on the research questions, claims, and scope

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M0 completion, M6 (main runs), M9 (defense)
- **Question:** Does the advisor approve Q1–Q3, Claims A–C, the 30M/125M compute ladder, the RULER-Bn benchmark, and the research-prototype scope?
- **Why it matters:** No supervisor instruction or approval is recorded anywhere. The entire plan is a student/AI draft. Starting six training runs before approval risks spending months on a scope the advisor rejects.
- **Current state:** Proposal v2 exists. No meeting recorded. No feedback recorded.
- **Options:** (a) approve as written; (b) approve with narrower claims; (c) require a different mechanism or a larger model; (d) require SFT/chatbot evaluation; (e) require a different benchmark.
- **AI suggestion:** Ask for a 30-minute review of the one-page summary, not the full proposal. Bring three explicit decisions: scope, Q2 design, and compute.
- **Resolution path:** Send the proposal; meet; record the advisor's exact wording and date in `decision_log.md`.
- **Owner:** Student.
- **Record in:** `decision_log.md` (new D-ID), this file (status → RESOLVED).

---

#### Q-02 — Thesis format, submission rules, and defense date

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M9, the timeline, and the scope
- **Question:** What are the institutional requirements for format, length, submission, plagiarism checks, data/code release, and defense timing?
- **Why it matters:** The roadmap is relative, not tied to a deadline. A fixed defense date changes what is feasible.
- **Current state:** No deadline or format is recorded.
- **Resolution path:** Obtain the official handbook and confirm dates with the department.
- **Owner:** Student.
- **Record in:** `decision_log.md`; `project_roadmap.md` timeline.

---

#### Q-03 — Lab access policy and software stack

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M1, M6
- **Question:** What are the exact lab hours, GPU allocation, storage quota, network access, software installation rights, and backup policy? What GPU/driver/CUDA/PyTorch versions are installed?
- **Why it matters:** The plan assumes 6–7 h/day on an RTX 3060 and the ability to install kernels. Neither is verified.
- **Current state:** Student-provided hardware facts only. No policy or software inventory.
- **Resolution path:** Inventory the machine; ask the lab administrator; record the answers.
- **Owner:** Student.
- **Record in:** `decision_log.md`; M1 calibration report.

---

#### Q-04 — Cloud compute fallback and funding

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** Contingency only
- **Question:** If lab access shrinks or throughput is too low, is cloud GPU credit available? What budget, and which provider?
- **Why it matters:** A fallback prevents a single hardware failure from ending the thesis.
- **Current state:** No budget or account is recorded.
- **AI suggestion:** Price a small run (e.g., one 125M/3B-token run on an A100/4090 rental) as a contingency, not as the primary plan.
- **Resolution path:** Ask the advisor/department; record the answer.
- **Owner:** Student.
- **Record in:** `decision_log.md` if a fallback is adopted.

---

#### Q-05 — Publication target, authorship, and release approvals

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M5 release, M9
- **Question:** Is a workshop paper or benchmark release expected? Who are the authors? Does the institution require approval before releasing data/code?
- **Why it matters:** The benchmark is a claimed contribution; releasing it requires permission and a license.
- **Current state:** No target or authorship is recorded.
- **Resolution path:** Discuss with the advisor; record the decision.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`; benchmark datasheet.

---

### Group B — Novelty and positioning

---

#### Q-06 — Manual novelty search

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** Proposal finalization, Claims A/B/C, M9
- **Question:** Has any prior work already done Bangla block-sparse attention, a Bangla synthetic long-range benchmark, or a matched EN↔BN attention-forensics study?
- **Why it matters:** The “first” claims are based on non-exhaustive arXiv API scans. Absence of evidence is not proof of absence.
- **Current state:** arXiv scans found no Bangla sparse-attention work; BARD10 was found as adjacent; bnContextQA pre-empts the broad benchmark claim. No manual ACL Anthology/Google Scholar/Semantic Scholar/Papers with Code search is recorded.
- **Queries to run (at minimum):**
  - “Bengali sparse attention”
  - “Bangla sparse attention”
  - “Bengali long-context benchmark”
  - “Bangla long-context”
  - “Bengali Longformer”
  - “block sparse Indic”
  - “Indic long-context benchmark”
  - “Bangla block attention”
  - “Bengali efficient attention”
  - “low-resource sparse attention”
- **Adjacent items to verify:** BARD10 (arXiv:2511.08085), HyScale, INTRA, DeepSeek-V3.2/DSA, BongLLaMA, TigerLLM, TituLLM paper.
- **AI suggestion:** Log the query, database, date, and top results. A search that is not logged cannot be cited.
- **Resolution path:** Run the searches; save screenshots/URLs; update the claims.
- **Owner:** Student.
- **Record in:** `literature_review.md` §6, `decision_log.md` D-44, this file.

---

#### Q-07 — Claim A wording and prior Bangla model check

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** Proposal, introduction, defense
- **Question:** Is “first training and evaluation of a block-sparse-attention LM for Bangla — and for any low-resource/Indo-Aryan language” defensible?
- **Why it matters:** The claim is broad. TituLLM, BongLLaMA, and TigerLLM are Bangla LLMs; they use dense attention (as far as the record shows), but this must be verified. A single prior sparse-Bangla paper would falsify the claim.
- **Current state:** No prior work found in the 18-paper set or arXiv scans; not manually verified.
- **AI suggestion:** Narrow to “to our knowledge, the first systematic adaptation and evaluation of block sparse attention for Bangla” and cite the search date. Avoid “any low-resource language” unless the search covers Indic and low-resource venues.
- **Resolution path:** Manual search (Q-06); verify the three Bangla models; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-37.

---

#### Q-08 — Claim B and the relationship to bnContextQA

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** Benchmark chapter, positioning
- **Question:** Is the narrowed Claim B — “first Bangla synthetic long-range retrieval benchmark with depth × length control across 2K–64K” — accurate and fairly positioned relative to bnContextQA?
- **Why it matters:** bnContextQA already covers natural multi-document Bangla QA at ≤5.3K. The thesis must complement it, not pretend it does not exist.
- **Current state:** bnContextQA paper and repo checked; license unclear; no author contact.
- **AI suggestion:** Cite bnContextQA prominently, explain the difference (natural QA vs synthetic retrieval; ≤5.3K vs 2K–64K; closed API vs open models/attention access), and use it as an external evaluation anchor.
- **Resolution path:** Q-06/Q-13; write the positioning paragraph; advisor review.
- **Owner:** Student.
- **Record in:** `literature_review.md` §4.6, `decision_log.md` D-37.

---

#### Q-09 — Claim C verification

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** Q3 chapter, abstract
- **Question:** Is “first controlled matched-language EN↔BN attention-forensics study” defensible?
- **Why it matters:** Attention analysis across languages may exist in multilingual interpretability work that is not in the 18-paper set.
- **Current state:** No matched-language study found in the collected literature; not manually searched.
- **AI suggestion:** Search “multilingual attention analysis,” “cross-lingual attention heads,” “attention patterns low-resource languages,” and “Bengali attention.” If prior work exists, narrow to “first for Bangla with matched tokenizer/domain controls.”
- **Resolution path:** Manual search; record; revise.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-37.

---

#### Q-10 — Metadata for adjacent papers

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** Related work, bibliography
- **Question:** What are the correct titles, authors, venues, and claims for BARD10, HyScale, INTRA, DeepSeek-V3.2/DSA, BongLLaMA, and TigerLLM?
- **Why it matters:** The literature review flags them as unverified. Citing an arXiv ID without metadata is not acceptable in a thesis.
- **Current state:** Names/IDs only.
- **Resolution path:** Fetch each paper/model card; record the metadata; add to the bibliography or remove.
- **Owner:** Student.
- **Record in:** `literature_review.md` §6.

---

#### Q-11 — Title wording

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** Proposal cover, thesis title page
- **Question:** Does the title overclaim by saying “the First Bangla Long-Context Retrieval Benchmark” when the claim is narrowed to synthetic retrieval?
- **Current state:** Working title includes “the First Bangla Long-Context Retrieval Benchmark.”
- **AI suggestion:** “Block Sparse Attention for Bangla: Linguistically Aligned Blocks, Attention Forensics, and a Synthetic Long-Context Retrieval Benchmark.” This is accurate but longer.
- **Resolution path:** Decide after Q-06 and advisor feedback.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-38.

---

### Group C — Data and preprocessing

---

#### Q-12 — VĀCASPATI access and license terms

- **Priority:** P0
- **Status:** RESOLVED (access) / evidence pending (D-57, 2026-11-28)
- **Blocks:** M2, long-document evaluation
- **Question:** Will gated access be granted, and what exact terms apply at acceptance time?
- **Why it matters:** The long-document complement and the held-out long-document pool depend on it. The license is recorded as MIT on the card, but gated access can add conditions.
- **Current state:** Student reported access granted (2026-11-28). Exact acceptance date, HF account, terms shown, and revision/commit still to be recorded at download time.
- **Resolution path:** Record acceptance evidence and download; save the license text and date.
- **Owner:** Student.
- **Record in:** Data card; `decision_log.md` D-23, D-57.

---

#### Q-13 — bnContextQA license and author contact

- **Priority:** P1
- **Status:** RESOLVED (policy: cite-only) (D-56, 2026-11-28)
- **Blocks:** Evaluation anchor, release
- **Question:** Can bnContextQA be used and redistributed? Is there a license on the paper or repository?
- **Why it matters:** The repo has no license file. Using it without permission is a legal and ethical risk.
- **Current state:** Decision made: **cite-only anchor**. Do not download/copy/reuse/redistribute data without written permission. Optional: still email the authors for a cleaner citation/permission record, but the project does not depend on it.
- **Resolution path:** Not required for the project to proceed. Cite the paper/repo; explain the difference vs RULER-Bn.
- **Owner:** Student.
- **Record in:** Data card; `decision_log.md` D-26, D-56.

---

#### Q-14 — English control corpus

- **Priority:** P0
- **Status:** RESOLVED (C4 `en` matched subsample) (D-56, 2026-11-28)
- **Blocks:** Q3, M4
- **Question:** Which English corpus will be used for the matched comparison: SlimPajama, C4, or English Wikipedia?
- **Why it matters:** Q3 needs a matched English sample. SlimPajama was not verifiable; C4 is the replacement with a clear ODC-BY license.
- **Current state:** Decided: **C4 `en`, matched subsample only** (never the full ~326 GB). SlimPajama dropped. English Wikipedia may still be used as a secondary domain-matched option if needed.
- **Resolution path:** Pin the exact C4 subset/rule/seed/revision in `data/manifest.md` at download time; record ODC-BY attribution.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-24, D-56.

---

#### Q-15 — IndicCorp sampling, revision, and token count

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M2, M6
- **Question:** Which IndicCorp v2 revision/subset will be used, how will documents be sampled, and how many Bangla tokens are actually available after cleaning?
- **Why it matters:** The 29.6M-row figure is not a token count. The 2–4B token budget must come from measured data, not an assumption.
- **Current state:** Card checked; no download; no token count.
- **AI suggestion:** Stream a reproducible sample, record the revision hash, count tokens after tokenizer freeze, and verify the training split meets the budget without repetition.
- **Resolution path:** M2 P1–P10.
- **Owner:** Student.
- **Record in:** Data card; `decision_log.md` D-22.

---

#### Q-16 — IndicCorp:VĀCASPATI mixture ratio

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2, M6
- **Question:** What proportion of training tokens should come from VĀCASPATI (literary) versus IndicCorp (news/web)?
- **Why it matters:** The mixture affects register, long-document exposure, and comparability. Too much literary text may hurt news/web performance; too little may leave the model without long documents.
- **Current state:** No ratio is recorded.
- **Options:** 0% (IndicCorp only), 5%, 10%, 20%, or a curriculum (literary later).
- **AI suggestion:** Start with a small literary fraction (e.g., 5–10%) and report the exact ratio; do not tune it per arm. The ratio is a data decision, not a Q1 variable.
- **Resolution path:** Measure document lengths and token counts; choose; record; keep fixed across arms.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`.

---

#### Q-17 — Matching ruler and aligned arms if the aligned mean block size differs from 512

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M3 config freeze, M6, Q1 validity
- **Question:** If the aligned arm's mean block size is not 512, how should the ruler arm be matched so that Q1 compares boundary placement rather than budget?
- **Why it matters:** This is the core control for Q1. A quality difference caused by attending to more or fewer tokens would be misattributed to alignment.
- **Current state:** D-09 says match average block size and tokens attended and report the distribution. The exact procedure is not fixed.
- **Options:**

| Option | Procedure | Pros | Cons |
|---|---|---|---|
| **A. Retune ruler `B`** | Set ruler block size to the aligned mean (rounded), keep top-k adjusted | Interpretable; equal budget; same mechanism | Loses the 512 literature anchor; changes tokenization/block config; corpus-dependent |
| **B. Keep 512, model the covariate** | Report aligned vs ruler at natural sizes; include average block size as a covariate or run a budget-matched regression | Preserves the anchor; uses all data | Statistically more complex; reviewers may see an unmatched comparison |
| **C. Rebalance aligned blocks** | Merge/subsample aligned blocks to force mean 512 | Superficially matched | Merging changes boundaries; dropping blocks changes data; undermines the treatment |
| **D. Matched subsample** | Compare only on documents where the aligned mean is within ±5% of 512 | Clean comparison | Selection bias; smaller sample; may not represent the corpus |

- **AI suggestion:** Measure first in M2, then apply a pre-registered rule:
  - If `|mean − 512| / 512 ≤ 5%`: keep 512 for both, report the distribution, and treat the small difference as a reported covariate.
  - If 5–15%: use Option A (set ruler `B = round(mean)`), adjust top-k so `k_ruler × B_ruler ≈ k_aligned × mean_aligned`, and report both the natural-512 and matched results.
  - If >15%: do not force a match; use Option B/D and reconsider whether the aligned rule is producing usable blocks.
- **Matching formula:** with `k` total blocks including the own block, tokens attended ≈ `k × B`. Match `k_ruler × B_ruler` to `k_aligned × mean_aligned` within ±5%. Report the exact numbers.
- **Resolution path:** M2 measures the distribution; student + advisor choose; record the rule **before** M6.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-09 update; `experimental_design.md` §1.1.

---

#### Q-18 — Q2 design: how to identify whether gating absorbs boundary sensitivity

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M6 run matrix, M7 analysis
- **Question:** What experiment identifies the interaction between boundary alignment and gate strength?
- **Why it matters:** The three core arms answer Q1 but not Q2. Without a gate-off/static condition or a gate-strength manipulation, Q2 is only an interpretation, not an identified effect.
- **Current state:** D-04 records Q2 as a working question; the design gap is explicit. No choice among the options.
- **Options:**

| Option | Design | Extra runs | Identification | Cost |
|---|---|---|---|---|
| **A. Inference sweep** | Evaluate the six trained models at `k = 0,1,2,3,5,all` | 0 | Weak: models trained at `k=3`, so other `k` are off-distribution | Low |
| **B. Full 2×2** | Train {ruler, aligned} × {static, gated} at each size | +4 (if gated arms reused) | Strong: direct interaction | High |
| **C. Static arms at 30M only** | Add static-ruler and static-aligned at 30M; compare with the 30M gated arms | +2 | Moderate: interaction at one scale | Medium |
| **D. Analysis only** | Use the core arms + sweep; state the limitation | 0 | Weak but honest | Low |

- **AI suggestion:** If compute allows, **Option C plus A**: two static arms at 30M (own block + 2 previous blocks, no content gate, same token budget) and a gate-strength sweep on all six. This gives a credible interaction at the scale where seeds/variance are affordable, and a descriptive sweep at 125M. If compute is tight, **Option D** with a pre-registered limitation is acceptable, but the thesis must not claim to have “shown” that gating absorbs boundary sensitivity.
- **Static-arm definition (if chosen):** each query attends its own block plus the two immediately preceding blocks, no content scoring. This matches the top-3 budget of the gated arms. It is a structural baseline, not a trained gate.
- **Resolution path:** Decide before M6; add the runs to the matrix; record.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-04 update; `experimental_design.md` §1.3.

---

#### Q-19 — Ruler arm: final and very short blocks

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2/M3
- **Question:** What happens to the final block of a document when it is shorter than 512 tokens? Is it kept, merged backward, padded, or dropped?
- **Why it matters:** The choice changes the number of blocks, padding overhead, and the comparability with the aligned arm.
- **Current state:** D-08 specifies whole sentences and oversized blocks for the aligned arm; the ruler arm's tail is unspecified.
- **Options:** keep as a short block; merge into the previous block; pad to 512 with a mask; drop if below a minimum.
- **AI suggestion:** Keep it as a short block with a mask, and report the distribution. Do not drop tokens; dropping the tail loses data and biases the document end.
- **Resolution path:** Decide before P10; apply identically to both arms where relevant.
- **Owner:** Student.
- **Record in:** `decision_log.md`.

---

#### Q-20 — Aligned arm: document boundaries

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2
- **Question:** Does a document boundary force a block close, or can blocks span documents?
- **Why it matters:** Spanning documents would mix unrelated content and break the “sentence-aligned” interpretation.
- **Current state:** Not specified.
- **AI suggestion:** Force a block close at every document boundary. Never form a block across documents.
- **Resolution path:** Implement; test T8; record.
- **Owner:** Student.
- **Record in:** `decision_log.md`.

---

#### Q-21 — Headings, titles, lists, and empty sentences

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2
- **Question:** Are headings/titles treated as sentences? How are bullet lists, tables, and whitespace-only spans handled?
- **Why it matters:** Segmentation determines block boundaries; a heading merged with a paragraph changes the linguistic unit.
- **Current state:** Not specified.
- **AI suggestion:** Treat headings as their own sentence-like units; strip tables/boilerplate; drop empty spans; document the rules.
- **Resolution path:** Implement; audit; record.
- **Owner:** Student.
- **Record in:** Data card.

---

#### Q-22 — Documents shorter than 410 tokens and special-token counting

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2
- **Question:** What happens to documents shorter than the lower bound? Are special tokens (BOS/EOS) counted in the 512 target?
- **Why it matters:** Short documents may produce tiny blocks; special tokens shift the effective block content.
- **Current state:** Not specified.
- **AI suggestion:** Define the target on content tokens only, excluding special tokens; allow a single short block for a short document; report the count of such documents.
- **Resolution path:** Implement; test; record.
- **Owner:** Student.
- **Record in:** Data card; `decision_log.md`.

---

#### Q-23 — Does “top-3” include the query's own block?

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M3 implementation, M6, sparsity reporting
- **Question:** In the 512/top-3 configuration, is the query's own block one of the three, or is it additional (three history blocks + own = four)?
- **Why it matters:** The sparsity changes from 81.25% (3 total blocks = 1,536 tokens) to 75% (4 blocks = 2,048 tokens). The literature anchor and the budget comparison depend on this.
- **Current state:** The project record is internally inconsistent. D-07 originally said “top-3 selected blocks (plus the query's own block),” which implies 4 total. The same paragraph then uses “512×3 = 81.25% sparsity,” which implies 3 total. Methodology §5.3 describes “own + two history blocks,” also 3 total. MoBA's footnote (as recorded in the literature review) says each query attends to ≤2 history blocks + current block, supporting 3 total. The ambiguity is recorded as C-22.
- **Options:**
  - **A. 3 total blocks** (own + 2 selected): 18.75% attended, 81.25% sparse.
  - **B. 3 history + own = 4 total**: 25% attended, 75% sparse.
- **AI suggestion:** Adopt **A** because it matches the 81.25% figure used throughout the plan and the scaling configuration. Verify against the official MoBA code before implementation. Record the interpretation explicitly in the config (`k_total=3`, `k_history=2`).
- **Resolution path:** Read the MoBA code/paper; test the implementation; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-07 update.

---

#### Q-24 — Packing policy

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M2, M6
- **Question:** Should training sequences contain one document each, multiple documents with attention masks, or concatenated documents without masks?
- **Why it matters:** Packing changes what the model learns about long context and can create artificial cross-document attention.
- **Current state:** Not decided. The options and trade-offs are in `experimental_design.md` §3.6.
- **AI suggestion:** Document-only windows for the core experiment if enough long documents exist; otherwise packed sequences with correct document masks. Avoid unmasked concatenation for the main runs because it confounds long-context evaluation.
- **Resolution path:** Measure the document-length distribution in M2; choose; implement; test T7; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-27 update.

---

#### Q-25 — Train/validation/test split ratios

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M2
- **Question:** What ratios guarantee enough validation/test tokens and a long-document pool without wasting training data?
- **Why it matters:** The split determines evaluation stability and the long-document pool size.
- **Current state:** Not fixed. Typical 98–99% / 0.5–1% / 0.5–1% is a starting point, not a decision.
- **AI suggestion:** Choose ratios so that validation and test each contain enough tokens for a stable loss estimate (e.g., tens of millions of tokens) and enough long documents. Report absolute token counts, not only percentages.
- **Resolution path:** After token counting in M2; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-46 update.

---

#### Q-26 — Dedup thresholds and MinHash parameters

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2
- **Question:** What shingle size, number of hash functions, and Jaccard threshold define a near-duplicate?
- **Why it matters:** Too aggressive dedup removes data; too weak leaves leakage and memorization.
- **Current state:** MinHash is planned; parameters are not fixed.
- **AI suggestion:** Start with word/character shingles, 5–10 hashes, and a documented threshold; measure duplicate rate; audit samples. Tune once, then freeze.
- **Resolution path:** Pilot on a sample; record; apply to all sources.
- **Owner:** Student.
- **Record in:** Data card.

---

#### Q-27 — Contamination thresholds

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M5, M6 evaluation
- **Question:** What n-gram overlap counts as contamination between benchmark haystack/needles and training/test text?
- **Why it matters:** A contaminated benchmark measures memorization, not retrieval.
- **Current state:** Decontamination is planned; thresholds are not fixed.
- **AI suggestion:** Use multiple checks (document ID, MinHash, n-gram overlap at several `n`), report all of them, and remove the training document if there is a strong match. Do not rely on a single threshold.
- **Resolution path:** Implement in M5; record.
- **Owner:** Student.
- **Record in:** Benchmark datasheet.

---

#### Q-28 — Long-document pool size and source

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2, M7
- **Question:** How many ≥32K-token documents are needed for a stable trailing-loss/perplexity estimate, and are there enough natural ones?
- **Why it matters:** A pool of a few documents gives unstable estimates; concatenating unrelated documents is artificial.
- **Current state:** VĀCASPATI is the intended source; count unknown.
- **AI suggestion:** Measure the length distribution; set a minimum count based on the confidence interval you need; if natural documents are insufficient, use concatenation but label it and report both.
- **Resolution path:** M2 length histogram; record.
- **Owner:** Student.
- **Record in:** Data card; `decision_log.md` D-47.

---

#### Q-29 — Definition of “word” for fertility

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M2 fertility report
- **Question:** What counts as a Bangla word for tokens/word and words/sentence?
- **Why it matters:** Bangla morphology and clitics make whitespace tokenization ambiguous; fertility numbers are only comparable if the definition is fixed.
- **Current state:** The 1.94 tokens/word estimate uses whitespace-separated words and KUMono's average length.
- **AI suggestion:** Report two definitions: whitespace-delimited tokens and a linguistically motivated word count (if a tokenizer/segmenter is available). State which one is used in the headline number.
- **Resolution path:** M2; record.
- **Owner:** Student.
- **Record in:** Data card.

---

### Group D — Model, training, and evaluation design

---

#### Q-30 — Success criteria, equivalence margins, and statistical thresholds

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** Pre-registration, M7 analysis
- **Question:** What difference counts as evidence for Q1/Q2/Q3, and what counts as equivalence?
- **Why it matters:** Without pre-specified criteria, any difference can be narrated as a success, and a null result can be narrated as a failure.
- **Current state:** Candidate criteria are listed in `methodology.md` §2.3; no thresholds are fixed.
- **Options:**
  - **A. Fixed absolute margins:** e.g., Δloss ≥ 0.01 nats is meaningful; ΔRULER ≥ 3 points.
  - **B. Variance-relative margins:** e.g., Δ ≥ 0.5× seed standard deviation.
  - **C. Hybrid:** absolute floor plus variance-relative rule.
  - **D. Purely inferential:** report confidence intervals and let readers judge.
- **AI suggestion:** Pre-register a hybrid: primary metric = validation loss at 125M; equivalence margin = the larger of 0.01 nats or 0.5× the 30M seed SD; RULER margin = 3 points. These are **placeholders** until the advisor approves. With one seed, do not report a seed-based CI; report token-level uncertainty and state that run-to-run variance is unknown.
- **Resolution path:** Decide before M6; write the pre-registration; record.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`; pre-registration file.

---

#### Q-31 — Q3 English anchor and matched control

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M4
- **Question:** Which English model is the comparison anchor, and how matched can it be to TituLLM?
- **Why it matters:** A language comparison confounded by model size, architecture, tokenizer, or training data is not credible.
- **Current state:** TituLLM 1B/3B is the Bangla model; Llama-3.1-8B/Qwen2.5-7B are proposed English anchors; Llama-3.2-3B is the architecture-matched option. Not decided.
- **Options:**
  - **A. Llama-3.2-3B vs TituLLM-3B:** best architecture match (TituLLM is Llama-3.2-based), but the English model is weaker/less studied.
  - **B. Llama-3.1-8B or Qwen2.5-7B:** stronger anchor, but size/architecture mismatch.
  - **C. Both:** architecture-matched primary, stronger anchor secondary.
  - **D. Own twins:** Bangla and English models trained on matched data; best control, but expensive and small.
- **AI suggestion:** Use **C** if compute allows: Llama-3.2-3B vs TituLLM-3B as the primary matched comparison; one stronger English model as a secondary reference. Report relative statistics (entropy, Gini) and disclose the mismatch.
- **Resolution path:** Check model access/licenses; pilot extraction; choose; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-33 update.

---

#### Q-32 — Model architecture configuration

- **Priority:** P0
- **Status:** RESOLVED (D-55, 2026-11-28)
- **Blocks:** M3, M6
- **Question:** What exact architecture (layers, width, heads, FFN, norms, position encoding, tied embeddings, MHA/GQA) produces the 30M and 125M models?
- **Why it matters:** The parameter count, memory, throughput, and comparability all depend on it. The record contains no configuration.
- **Current state:** Empty worksheet in `experimental_design.md` §4.2.
- **Options:**
  - **A. Llama-style:** pre-norm RMSNorm, SwiGLU, RoPE, no bias, tied embeddings, MHA (GQA optional).
  - **B. GPT-2-style:** pre-norm LayerNorm, GELU, learned position embeddings, biases, tied embeddings.
  - **C. Custom:** any variation, but must be justified.
- **AI suggestion:** **A**, because it matches the MoBA/NSA lineage, has mature tooling, and supports RoPE extension. Use MHA for simplicity; GQA is an optimization, not a requirement at this scale. Tie embeddings because a 32K vocabulary otherwise dominates the 30M budget. These are suggestions, not decisions.
- **Parameter-count constraint:** with `V ≈ 32K`, `d = 512`, `L = 6`, `f = 4d`, tied embeddings, the model is ~35M (illustrative). The exact configuration must be solved to hit the targets and verified by counting.
- **Resolution path:** Fill the worksheet; instantiate; count; test memory; freeze; hash.
- **Owner:** Student.
- **Record in:** `decision_log.md`; resolved config file.

---

#### Q-33 — Tokenizer configuration

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M2, M3 integration
- **Question:** Which tokenizer library, algorithm, vocabulary size, initialization, special tokens, and normalization?
- **Why it matters:** Fertility determines what a 512-token block contains; the tokenizer must be frozen before data tokenization and shared by all arms.
- **Current state:** D-28 proposes Bengali BPE, ~32K vocab, grapheme initialization. Library, exact vocab, special tokens, and merge rules are open.
- **Options:**
  - **A. HF `tokenizers` BPE, byte-level or character-level initialization, 32K vocab, NFC, byte fallback.**
  - **B. SentencePiece BPE/unigram, 32K vocab, NFC.**
  - **C. Grapheme-initialized BPE with morphology-aware merges (BengaliBPE-style).**
- **AI suggestion:** Pilot **A** and **C** on a small sample; compare fertility, morphological intactness, and implementation cost. Choose the best trade-off; do not spend weeks building a custom tokenizer if the fertility difference is small. Freeze the winner.
- **Resolution path:** M2 tokenizer pilot; fertility report; freeze; hash.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-28 update.

---

#### Q-34 — Optimization settings and token budget after calibration

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M3, M6
- **Question:** What batch size, learning rate, schedule, warmup, optimizer, weight decay, gradient clipping, precision, and final token budget?
- **Why it matters:** These determine training stability and comparability. The record has none of them.
- **Current state:** All open. The token budget is 2–4B pending M1 throughput.
- **AI suggestion (not decisions; must be pilot-tuned):**
  - AdamW with `β = (0.9, 0.95)`, weight decay 0.1, gradient clip 1.0.
  - Cosine schedule with 1–2% warmup.
  - BF16 on the RTX 3060; FP16 with loss scaling on the GTX 1660 if needed.
  - Effective batch 0.25–0.5M tokens, via gradient accumulation if memory is tight.
  - LR pilot at 30M over a small grid (e.g., 3e-4, 6e-4, 1e-3) for ~200M tokens; choose by validation loss; scale for 125M and verify.
  - Token budget: 4B if measured throughput supports it; otherwise 2B uniformly. Never different budgets per arm.
- **Resolution path:** M1 calibration; short LR pilot; record all values; freeze.
- **Owner:** Student.
- **Record in:** `decision_log.md`; resolved config files.

---

#### Q-35 — RULER-Bn task list and scoring rules

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M5
- **Question:** Which tasks, how many, and how are they scored?
- **Why it matters:** The benchmark is a claimed contribution; an underspecified task list produces an underspecified paper.
- **Current state:** RULER's four categories are the template; the exact list is open.
- **Options:**
  - **A. Minimal:** single-needle NIAH + multi-needle + “none” (3 tasks). Fast, defensible, narrow.
  - **B. RULER-lite:** retrieval (4 variants), variable tracking, one aggregation, synthetic QA (7 tasks). Balanced.
  - **C. Full RULER adaptation:** 13 tasks. Expensive and may exceed the thesis scope.
- **AI suggestion:** **B**, with the retrieval variants and “none” cases prioritized. Add tasks only if M5 finishes early. Freeze the task list before baselines.
- **Resolution path:** M5 design; advisor review; freeze; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-30 update; benchmark datasheet.

---

#### Q-36 — Number of training seeds

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M6, pre-registration
- **Question:** How many independent training runs per condition?
- **Why it matters:** One seed cannot estimate run-to-run variance; small differences may be noise.
- **Current state:** Not decided. The compute plan assumes six main runs (one per condition).
- **Options:**

| Option | Runs | Variance estimate | Cost |
|---|---|---|---|
| **A. One seed per condition** | 6 | None | Baseline |
| **B. Two seeds all conditions** | 12 | Yes, weak | 2× |
| **C. Three seeds at 30M, one at 125M** | 9 + 3 = 12 | Good at 30M; none at 125M | ~1.5× |
| **D. Two seeds at 30M, one at 125M** | 6 + 3 = 9 | Weak at 30M; none at 125M | ~1.25× |

- **AI suggestion:** **C** if compute allows, because 30M runs are cheap and give a variance estimate that informs the interpretation of the 125M results. If not, **D**. If only **A**, the thesis must state that run-to-run variance is unknown and avoid claims about small differences.
- **Resolution path:** Decide after M1 calibration; record; pre-register.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`; pre-registration.

---

#### Q-37 — Checkpoint interval and retention

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M6
- **Question:** How often to checkpoint, how many to keep, and where to back them up?
- **Why it matters:** The lab PC is available 6–7 h/day; losing a day of training is costly.
- **Current state:** D-21 says every 1k–5k steps; exact interval and retention are open.
- **AI suggestion:** Checkpoint every 30–60 minutes of wall-clock time (converted to steps after calibration), keep the last two plus best-validation plus final, checksum, and copy to a second disk. Test resume before M6.
- **Resolution path:** M1/M3; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-21 update.

---

#### Q-38 — Context extension 8K→16K

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** Optional experiment only
- **Question:** Is the 16K continuation worth doing, and with which position-encoding method?
- **Why it matters:** It would strengthen the long-context story but adds runs and complexity.
- **Current state:** D-15 lists it as optional.
- **AI suggestion:** Defer until the core six are complete. If done, extend both the best sparse arm and its dense twin, using the same method and token budget.
- **Resolution path:** Post-M6 decision.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-15 update.

---

#### Q-39 — Hybrid 90/10 and last-layers-full

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** Optional training variants
- **Question:** Should the sparse arms use MoBA's 90% sparse → 10% full hybrid? Should SFT keep the last layers full?
- **Why it matters:** The hybrid may improve stability/quality but changes the interpretation of “sparse from step 0.” Last-layers-full matters only if SFT is included.
- **Current state:** D-13/D-14 are PROVISIONAL.
- **AI suggestion:** Do not use the hybrid in the core six unless sparse training is unstable; if used, apply it identically to both sparse arms and report it. Do not include SFT in the core.
- **Resolution path:** Decide after M3/M6 stability results.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-13/D-14.

---

#### Q-40 — Stretch model 300–500M

- **Priority:** P3
- **Status:** OPEN
- **Blocks:** Nothing core
- **Question:** Is a 300–500M model feasible, and would it add enough value to justify the time?
- **Why it matters:** It would strengthen the scaling story but is not required.
- **Current state:** D-19 PROVISIONAL.
- **AI suggestion:** Treat as a bonus after the core six, the benchmark, and the writing are on track. Do not let it delay the thesis.
- **Resolution path:** Post-M7 decision.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-19.

---

### Group E — Evaluation, benchmark, and forensics

---

#### Q-41 — RULER-Bn needle, haystack, depth, and prompt definitions

- **Priority:** P0
- **Status:** OPEN
- **Blocks:** M5
- **Question:** What exactly is a “needle,” how is depth defined, what haystack is used, how many distractors, and what prompt/answer format?
- **Why it matters:** These definitions are the benchmark. If they are ad hoc, the results are not comparable or reusable.
- **Current state:** Design principles exist; exact definitions are open.
- **Proposed definitions (not decisions):**
  - **Depth:** the token position of the needle's first token divided by the total context length, bucketed to the nearest 12.5% (0%, 12.5%, …, 100%).
  - **Haystack:** one coherent Bangla document assembled from decontaminated Wikipedia/Banglapedia/VĀCASPATI excerpts; no cross-document jumps inside one example.
  - **Needles:** Bangla numerals, person names, place names, dates, and common words; single-fact and multi-fact; 0–3 distractor needles.
  - **“None” cases:** the question asks for a fact that is not present; the correct answer is a fixed Bangla “none” string; the scorer accepts a small set of equivalent forms.
  - **Prompt:** a fixed Bangla instruction template with the context, question, and answer marker; versioned and released.
  - **Answer extraction:** exact match after normalization; numeric match for numerals; F1 for free-form.
- **Major sub-question — base vs instruct scoring:** The thesis twins are base models and may not follow an instruction prompt. RULER scores base models by the likelihood of the correct answer, while API/instruct baselines generate text. The benchmark should support **both modes**:
  - **likelihood mode** for base models (score the gold answer's tokens given the prompt),
  - **generation mode** for instruct/API models (greedy decode, exact match).
  Do not average the two modes into one score; report them separately.
- **Resolution path:** M5 design; human validation; freeze; release.
- **Owner:** Student.
- **Record in:** Benchmark datasheet; `decision_log.md` D-31 update.

---

#### Q-42 — Benchmark release license and datasheet

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M5 release, M9
- **Question:** Under what license will RULER-Bn be released, and what does the datasheet contain?
- **Why it matters:** The benchmark's value depends on reuse; source texts may have their own licenses.
- **Current state:** D-32 says release publicly; license is open.
- **AI suggestion:** Release the generator/scorer under a permissive code license (e.g., MIT/Apache-2.0) and the generated data under a license compatible with the haystack sources. Do not redistribute text that the source license forbids; provide a generator that rebuilds from licensed sources if necessary.
- **Resolution path:** Check source licenses; choose; write the datasheet; advisor approval.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-32 update.

---

#### Q-43 — Short-context suite licenses and formats

- **Priority:** P1
- **Status:** RESOLVED (final set) / prompt format still open (D-56, 2026-11-28)
- **Blocks:** M7 evaluation
- **Question:** Are boolq_bn, commonsenseqa-bn, openbookqa-bn, piqa-bn usable, and in what prompt format?
- **Why it matters:** A sanity suite with unverified licenses or mismatched formats is not usable evidence.
- **Current state:** Final set = **boolq_bn, commonsenseqa-bn, piqa-bn** (all MIT). **openbookqa-bn dropped** (license unknown). Prompt format still to be decided at M5/M7.
- **AI suggestion:** Use a single standardized prompt format; report per-task accuracy and chance baselines.
- **Resolution path:** Pin prompt format at M5/M7; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-35, D-56.

---

#### Q-44 — Q3 extraction method, document count, and statistic definitions

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M4
- **Question:** How will attention be extracted without storing full matrices, how many documents are needed, and how exactly are entropy/Gini/top-p mass defined?
- **Why it matters:** Full attention matrices at 4K are large: a single head's 4,096×4,096 FP32 matrix is ~67 MB; 32 heads across 28 layers would be tens of GB. The method must stream and aggregate.
- **Current state:** The three statistics are named; definitions and extraction plan are open.
- **AI suggestion:**
  - Extract attention one layer at a time (or a sampled subset of layers), one head at a time.
  - Aggregate streaming statistics: entropy, Gini, top-1%/5%/10% mass, effective support, positional histogram, top-k token IDs.
  - Sample layers (e.g., every 4th) if all layers are too expensive; document the sampling.
  - Use enough documents to report a distribution (the exact count is open; start with tens per language, not one).
  - Define entropy in nats, Gini on the normalized attention vector, and top-p mass as the fraction of mass in the top `p` fraction of positions.
- **Resolution path:** M4 prototype; memory test; record definitions.
- **Owner:** Student.
- **Record in:** `methodology.md` §9 update; `decision_log.md` D-05.

---

#### Q-45 — Q3 morphology annotation scheme

- **Priority:** P2
- **Status:** OPEN
- **Blocks:** M4 secondary analysis
- **Question:** How will selected tokens/blocks be annotated for morphological role (root, suffix, function word, punctuation)?
- **Why it matters:** The “morphology content of selected blocks” analysis needs a reproducible annotation.
- **Current state:** KUMono function-word list and IJIDM morphology are cited; no scheme.
- **AI suggestion:** Use a small, explicit tag set (function word, content word, suffix/affix, numeral, punctuation, other), a fixed function-word list, and a manual audit of a sample. Report inter-annotator agreement if a second annotator is available; otherwise state single-annotator limitation.
- **Resolution path:** M4; record.
- **Owner:** Student.
- **Record in:** Q3 report.

---

#### Q-46 — Efficiency harness details

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M8
- **Question:** What exactly is timed, at which batch sizes and lengths, with what warmup/repeats, and how is memory measured?
- **Why it matters:** Speed claims are only meaningful with a reproducible protocol.
- **Current state:** Principles are fixed (wall-clock, prefill/decode separate, real hardware); details are open.
- **AI suggestion:** Use CUDA events, 5 warmup iterations, ≥20 measured iterations, report median/IQR, fixed batch sizes (1 and the training batch), lengths 2K–16K, BF16, and record GPU/driver/CUDA/PyTorch/kernel versions. Measure attention-only and end-to-end separately.
- **Resolution path:** M8; record.
- **Owner:** Student.
- **Record in:** Efficiency report.

---

#### Q-47 — Open models for 32K–64K cells

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M5/M7 external baselines
- **Question:** Which open long-context models fill the 32K–64K cells of RULER-Bn?
- **Why it matters:** The thesis twins are evaluated at 2K–16K; the benchmark's upper range needs external models.
- **Current state:** D-49 says open dense models fill 32K–64K; the list is not fixed.
- **Options:** Llama-3.1-8B (128K claimed), Qwen2.5-7B/14B, Mistral variants, TituLLM at ≤4K as a Bangla reference.
- **AI suggestion:** Use 2–3 open models with different claimed context lengths, all with accessible licenses and feasible inference. Report claimed vs effective context. Do not promise a model you cannot run.
- **Resolution path:** Check access/hardware; choose; record.
- **Owner:** Student.
- **Record in:** Benchmark datasheet.

---

#### Q-48 — Baseline model list for the benchmark

- **Priority:** P1
- **Status:** OPEN
- **Blocks:** M5 baseline table
- **Question:** Which models are the official baselines for RULER-Bn?
- **Why it matters:** A benchmark without baselines is hard to interpret.
- **Current state:** At least one open dense model is planned; the full list is open.
- **AI suggestion:** Include one strong open English-centric long-context model, one Bangla-specific model (TituLLM at ≤4K), and the thesis twins. Report the language/context mismatch honestly.
- **Resolution path:** M5; record.
- **Owner:** Student.
- **Record in:** Benchmark datasheet.

---

### Group F — Contingencies and process

---

#### Q-49 — What if sentence segmentation quality is poor?

- **Priority:** P0
- **Status:** OPEN (contingency)
- **Blocks:** Q1 validity
- **Question:** What is the fallback if the ~200-sentence audit shows high segmentation error?
- **Why it matters:** The aligned arm is only meaningful if sentence boundaries are real.
- **Current state:** No threshold or fallback is fixed.
- **AI suggestion:**
  1. If the error rate is low/moderate, improve rules (abbreviations, quotes, decimals) and re-audit.
  2. Try a second segmenter and measure agreement; use the intersection/high-confidence sentences.
  3. If quality remains poor, restrict Q1 to documents with high-confidence segmentation, or redefine the treatment as “clause/punctuation-aligned” with an explicit caveat.
  4. Do not proceed with a noisy aligned arm and call it sentence alignment.
- **Resolution path:** M2 audit; decide; record.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`.

---

#### Q-50 — What if sparse training is unstable at small scale?

- **Priority:** P1
- **Status:** OPEN (contingency)
- **Blocks:** M6
- **Question:** What is the recovery plan for loss spikes/NaN in the sparse arms?
- **Why it matters:** Native sparse training is less tested at 30M–125M; instability could consume the lab budget.
- **Current state:** No plan beyond monitoring.
- **AI suggestion:** Lower LR, longer warmup, stronger gradient clipping, and the 90/10 hybrid as a recorded deviation. Do not initialize from a dense checkpoint and call it native sparse training; that changes the experiment.
- **Resolution path:** M6 incident log; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-12/D-13.

---

#### Q-51 — What if 125M does not fit at 8K?

- **Priority:** P0
- **Status:** OPEN (contingency)
- **Blocks:** M1/M3/M6
- **Question:** What is the fallback if the 125M model cannot train at 8K on 12 GB?
- **Why it matters:** The two-size scaling check is part of the core plan.
- **Current state:** No fallback is fixed.
- **AI suggestion:** In order: gradient checkpointing; micro-batch 1 with accumulation; GQA/activation offload; reduce context to 4K for a pilot and then extend; or drop 125M and run the full matrix at 30M with a documented limitation. Record the choice.
- **Resolution path:** M1/M3; record.
- **Owner:** Student.
- **Record in:** `decision_log.md` D-16 update.

---

#### Q-52 — What if lab access shrinks?

- **Priority:** P1
- **Status:** OPEN (contingency)
- **Blocks:** M6
- **Question:** What is the priority order if only half the expected GPU hours are available?
- **Why it matters:** The plan must degrade gracefully, not collapse.
- **Current state:** No priority order is fixed.
- **AI suggestion:** 30M dense/ruler/aligned first (Q1 at one scale), then benchmark and Q3, then 125M if time. Never drop correctness tests or the benchmark to save a training run.
- **Resolution path:** M1/M6; record.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md`.

---

#### Q-53 — What if a prior work pre-empts a claim?

- **Priority:** P1
- **Status:** OPEN (contingency)
- **Question:** What happens if the manual search finds a Bangla sparse-attention paper or a Bangla synthetic benchmark?
- **Why it matters:** The thesis must reposition, not ignore the prior work.
- **Current state:** No plan.
- **AI suggestion:** Cite it prominently; narrow the claim to the remaining contribution (e.g., boundary alignment, forensics, matched controls); if the core contribution is pre-empted, pivot to a replication/extension or a different question. Tell the advisor immediately.
- **Resolution path:** Q-06; record.
- **Owner:** Student + advisor.
- **Record in:** `decision_log.md` D-37/D-44.

---

## 3. Priority and dependency table

| Question | Priority | Blocks | Decision owner | Earliest resolution |
|---|---|---|---|---|
| Q-01 advisor sign-off | P0 | M6, M9 | Advisor | M0 |
| Q-02 format/deadline | P0 | M9, timeline | Student | M0 |
| Q-03 lab policy | P0 | M1, M6 | Student | M0 |
| Q-06 novelty search | P0 | claims | Student | M0 |
| Q-07 Claim A | P0 | proposal | Student + advisor | M0 |
| Q-12 VĀCASPATI | P0 (resolved access; evidence pending) | M2 | Student | M0 |
| Q-14 English control | P0 (resolved: C4 en subsample) | M4 | Student | M0/M1 |
| Q-15 IndicCorp sampling | P0 | M2 | Student | M2 |
| Q-17 matching | P0 | M6 | Student + advisor | M2 |
| Q-18 Q2 design | P0 | M6 | Student + advisor | M3 |
| Q-23 top-k meaning | P0 | M3/M6 | Student | M3 |
| Q-24 packing | P0 | M2/M6 | Student | M2 |
| Q-25 split ratios | P0 | M2 | Student | M2 |
| Q-30 success criteria | P0 | M7 | Student + advisor | M3 |
| Q-31 Q3 anchor | P0 | M4 | Student | M4 |
| Q-32 architecture | P0 | M3/M6 | Student | M1 |
| Q-33 tokenizer | P0 | M2 | Student | M2 |
| Q-34 optimization/budget | P0 | M3/M6 | Student | M1 |
| Q-35 benchmark tasks | P0 | M5 | Student | M5 |
| Q-36 seeds | P0 | M6 | Student + advisor | M1 |
| Q-41 benchmark definitions | P0 | M5 | Student | M5 |
| Q-49 segmentation fallback | P0 | Q1 | Student + advisor | M2 |
| Q-51 125M OOM fallback | P0 | M6 | Student | M1 |
| Q-05 publication | P1 | M5/M9 | Student + advisor | M0 |
| Q-08 Claim B | P1 | benchmark | Student | M0 |
| Q-09 Claim C | P1 | Q3 | Student | M0 |
| Q-13 bnContextQA license | P1 (resolved: cite-only) | eval | Student | M0 |
| Q-16 mixture ratio | P1 | M2 | Student + advisor | M2 |
| Q-19 ruler tail | P1 | M2 | Student | M2 |
| Q-20 doc boundaries | P1 | M2 | Student | M2 |
| Q-21 headings | P1 | M2 | Student | M2 |
| Q-22 short docs | P1 | M2 | Student | M2 |
| Q-26 dedup | P1 | M2 | Student | M2 |
| Q-27 contamination | P1 | M5 | Student | M5 |
| Q-28 long-doc pool | P1 | M7 | Student | M2 |
| Q-29 word definition | P1 | M2 | Student | M2 |
| Q-37 checkpointing | P1 | M6 | Student | M1 |
| Q-42 release license | P1 | M5/M9 | Student + advisor | M5 |
| Q-43 short-context suite | P1 (resolved set; prompt format open) | M7 | Student | M5 |
| Q-44 Q3 extraction | P1 | M4 | Student | M4 |
| Q-46 efficiency harness | P1 | M8 | Student | M7 |
| Q-47 32K–64K models | P1 | M5 | Student | M5 |
| Q-48 baselines | P1 | M5 | Student | M5 |
| Q-50 sparse stability | P1 | M6 | Student | M6 |
| Q-52 lab shrink | P1 | M6 | Student + advisor | M1 |
| Q-53 claim pre-emption | P1 | claims | Student + advisor | M0 |
| Q-04 cloud fallback | P2 | contingency | Student | M1 |
| Q-10 adjacent metadata | P2 | related work | Student | M3 |
| Q-11 title | P2 | proposal | Student + advisor | M0 |
| Q-38 16K extension | P2 | optional | Student | M7 |
| Q-39 hybrid/SFT | P2 | optional | Student | M6 |
| Q-45 morphology scheme | P2 | Q3 secondary | Student | M4 |
| Q-40 stretch model | P3 | optional | Student + advisor | M7 |

---

## 4. Questions that are closed (do not reopen)

These are settled. Reopening them without new evidence wastes time. If new evidence appears, record it as a new decision that supersedes the old one; do not silently reverse.

| Closed question | Current answer | Decision |
|---|---|---|
| What is the thesis topic? | Block sparse attention for Bangla | D-01 |
| What is the primary mechanism? | MoBA-style top-k block selection; NSA is a reference | D-02 |
| Are blocks formed dynamically by meaning? | No. Formation is fixed; selection is dynamic | D-10 |
| Does Q1 change block selection? | No. It changes block formation; selection is identical in both arms | D-03, D-10 |
| Are blocks summaries that generate values? | No. Summaries are for selection only; exact attention reads real tokens | D-02 |
| Does the model “know” sentence boundaries? | No. Blocks are a runtime slicing rule | D-10; research foundations §2.5 |
| Do 30M parameters mean 30M memory slots? | No. Parameters are statistical weights | research foundations §4 |
| Is the thesis building a chatbot? | No. Research prototypes only | D-36 |
| Are the model sizes 0.3–1.5B? | No. Core is 30M/125M; larger is optional stretch | D-16, D-19 |
| Is the token budget 8–12B? | No. Core is 2–4B | D-17 |
| Is Claim B “first Bangla long-context benchmark”? | No. Narrowed to synthetic long-range retrieval with depth × length | D-37, S-01 |
| Is Q3 a stretch question? | No. Core, with a fallback | D-05, D-45 |
| Can the aligned arm split an oversized sentence? | No. The sentence is atomic; it becomes an oversized block | D-08 |
| Is the dense twin a different size? | No. Same parameter count, tokenizer, data, and schedule | D-11 |
| Is OSCAR/mC4 the primary corpus? | No. IndicCorp v2 is primary; OSCAR/mC4 is avoided for the controlled experiment | D-22, D-25 |
| Is the benchmark natural-text QA? | No. It is synthetic long-range retrieval, complementing bnContextQA | D-30, D-37 |
| Is supervisor approval recorded? | No. Nothing may be attributed to the supervisor | D-00 |
| Are the datasets downloaded? | No. Access is partly verified, not acquired | README §5 |
| Has implementation started? | No. This is a planning knowledge base | D-42 |

---

## 5. Contradiction and outdated-statement register

This register expands the short index in `README.md` §10. It records statements that appear in the source material but are **wrong, outdated, or superseded**. Do not use them as current guidance.

| # | Statement in the record | Why it is wrong/outdated | Current resolution | Source |
|---|---|---|---|---|
| C-01 | “Replicate MoBA at 0.3–1.5B parameters.” | Infeasible on the available hardware at 6–7 h/day. | Core sizes 30M/125M; 0.3–0.5B only as optional stretch. | D-16, D-19, S-02 |
| C-02 | “0.5B primary model, 8–12B tokens.” | Same compute infeasibility. | 30M/125M and 2–4B tokens. | D-16, D-17, S-03 |
| C-03 | “First Bangla long-context benchmark.” | bnContextQA already provides natural multi-document Bangla QA at ≤5.3K. | “First Bangla synthetic long-range retrieval benchmark with depth × length control.” | D-37, S-01 |
| C-04 | Quest arXiv ID `2406.10747`. | Typo. | Correct ID is `2406.10774`. | Literature review, S-08 |
| C-05 | NSA trained on 260B tokens. | The introduction says 260B; §4.1 says 270B. | Cite 270B and note the internal discrepancy. | Literature review, S-09 |
| C-06 | “Use Bangla Wikipedia + OSCAR/mC4 for pretraining.” | Noisy web duplication would confound the controlled ablation; better licensed corpora exist. | IndicCorp v2 primary; VĀCASPATI complement; avoid OSCAR/mC4 for the core. | D-22, D-23, D-25, S-04 |
| C-07 | “Block summaries generate the output value.” | Output values come from exact attention over real tokens; summaries are only for selection. | Two-stage rule: summaries select, exact attention reads. | D-02, S-06 |
| C-08 | “Blocks are created dynamically by meaning.” | Formation is fixed; selection is dynamic. Semantic clustering is a different family. | Fixed formation, dynamic selection. | D-10, S-05 |
| C-09 | “Complexity is O(n·d).” | The correct form is O(n·k·d) plus a selection residual O(n²·d/b). | Use the precise form. | Research foundations §6.5, S-16 |
| C-10 | “The user sends a query, and the token compares…” | A Query is computed for every token every forward pass; the user prompt is not the Query. | Distinguish prompt from Query. | Research foundations §2.1, S-07 |
| C-11 | MoBA speedups apply to generation. | MoBA evaluates generation with full attention; its speedups are prefill-side. | Say “prefill-only MoBA” when quoting them. | Literature review, S-10 |
| C-12 | Timeline and compute estimates are facts. | They are planning estimates, not measurements. | M1 must replace them with measured tokens/sec. | D-39, M1 |
| C-13 | “A 30–125M model needs an A100/RTX 4090.” | The revised plan uses an RTX 3060 with checkpointing; the estimate was uncalibrated. | RTX 3060 is the target; verify in M1. | D-20, D-21, S-11 |
| C-14 | “Q3 is a stretch question.” | It is now core, with a fallback. | Q3 is core; may be downgraded if compute/time fails. | D-05, D-45, S-12 |
| C-15 | “The thesis builds a Bangla chatbot/application.” | 30M–125M research models cannot support a chatbot. | Research prototypes only; no chatbot claim. | D-36, S-13 |
| C-16 | “30M parameters = memory slots for 30M tokens.” | Parameters are learned statistical weights, not token memory. | Parameters ≠ memory; context length is separate. | Research foundations §4, S-14 |
| C-17 | “A trained model knows blocks/sentence boundaries.” | Blocks are a slicing rule applied to the input; the model does not store them. | Blocks are imposed by the implementation. | Research foundations §2.5, S-15 |
| C-18 | “An oversized sentence should be split mid-sentence to fit the block ceiling.” | Splitting reintroduces an arbitrary cut and undermines the aligned arm. | The sentence is atomic; it becomes an oversized block. | D-08 |
| C-19 | “Q1 changes block selection.” | Q1 changes block formation; selection is identical in both arms. | Formation varies; selection is held constant. | D-03, D-10 |
| C-20 | MoBA's 90/10 hybrid and last-layers-full are required parts of the method. | They are optional/provisional in this project and change the “sparse from step 0” interpretation. | D-13/D-14 are PROVISIONAL; use only with a recorded decision. | D-12, D-13, D-14 |
| C-21 | “Block size is 1024” (from early illustrative examples). | The main runs use 512; 1024 is an ablation/illustration. | Main `B = 512`; 1024 is an optional ablation. | D-07 |
| C-22 | “Top-3 selected blocks plus the query's own block” (D-07 original wording, README §5.2 original wording). | The same text uses `3 × 512` to compute 81.25% sparsity, which counts the own block inside the 3. The two readings differ: 4 total blocks = 75% sparsity, 3 total = 81.25%. | Working interpretation: 3 total blocks (own + 2 selected history). D-07 wording corrected. Verify against MoBA code before M3 (Q-23). | D-07, Q-23 |

---

## 6. Advisor questions

Bring these to the first advisor meeting. Ask them in this order; record the answers verbatim.

1. **Scope:** “Is a controlled study of block sparse attention for Bangla, with a 30M/125M compute ladder and a synthetic long-range benchmark, an acceptable master's scope?”
2. **Q2 identification:** “The three-arm design answers Q1, but Q2 needs a gate-off/static condition or a gate-strength sweep. Would you require the static arms, or accept a documented limitation?”
3. **Matching:** “If the sentence-aligned blocks average, say, 540 tokens, should we retune the ruler block size to match, or keep 512 and model the difference as a covariate?”
4. **Claims:** “Are the narrowed claims A/B/C defensible, or should we drop the ‘first’ language entirely?”
5. **Compute:** “Given the lab RTX 3060 at 6–7 hours/day, is the six-run plan realistic, or should we plan a 30M-first matrix?”
6. **Q3:** “Is the matched EN↔BN attention analysis core or optional? Which English anchor would you trust?”
7. **Benchmark:** “Should RULER-Bn be released publicly, and what license/authorship arrangement do you prefer?”
8. **Evaluation:** “What would you consider a credible effect size for Q1 at this scale, and how many seeds should we run?”
9. **Data:** “Is IndicCorp v2 plus VĀCASPATI an acceptable corpus, and do you see a register-bias problem?”
10. **Licensing:** “bnContextQA has no license file. May we use it for internal evaluation, or should we avoid it?”
11. **SFT:** “Should the thesis include any supervised fine-tuning, or is pretraining plus retrieval enough?”
12. **Timeline:** “What is the hard deadline, and what would you cut first if the training slips?”

---

## 7. Resolution log template

When a question is resolved, append a row here and update the question's status.

| Date | Question | Resolution | Evidence | Decision ID | Approved by |
|---|---|---|---|---|---|
| | | | | | |

### 7.1 Rules for resolution

- “We discussed it” is not evidence. Record the source: a paper, a measurement, an email, a meeting note, or an explicit student decision.
- If the resolution changes a previous decision, mark the old one SUPERSEDED and link to the new one.
- If the resolution is provisional, say so and set a review date.
- If the question is deferred, state the consequence and the milestone at which it must be revisited.

---

## 8. Verification deadlines

These are the assumptions and questions that must be resolved before specific milestones. A missed deadline is a project risk, not a scheduling detail.

| Deadline | Must be resolved | Why |
|---|---|---|
| Before M0 closes | Q-01, Q-02, Q-03, Q-06, Q-07, Q-12, Q-14 | Scope, access, and claims |
| Before M1 starts | Q-03 (lab policy), Q-34 (initial config for calibration) | Can't calibrate without a machine/config |
| Before M2 starts | Q-12 (VĀCASPATI), Q-15 (IndicCorp), Q-24 (packing), Q-25 (splits) | Data pipeline design |
| Before M2 freeze | Q-17 (matching measurement), Q-19–Q-22 (block edge cases), Q-26 (dedup), Q-29 (word definition), Q-33 (tokenizer), Q-49 (segmentation fallback) | Freeze the corpus/tokenizer |
| Before M3 | Q-23 (top-k), Q-32 (architecture), Q-34 (optimization) | Implementation |
| Before M4 | Q-31 (Q3 anchor), Q-44 (extraction) | Forensics |
| Before M5 | Q-35 (tasks), Q-41 (definitions), Q-42 (license), Q-47/Q-48 (baselines) | Benchmark |
| Before M6 | Q-01 (approval), Q-18 (Q2), Q-30 (criteria), Q-36 (seeds), Q-37 (checkpoints), Q-51 (OOM fallback) | Main runs |
| Before M9 | Q-05 (publication), Q-08/Q-09 (claims), Q-42 (release), Q-43 (suite) | Writing and release |

---

## 9. Cross-reference: open questions by decision area

This is a convenience index for `decision_log.md` §4.

| Decision area | Open questions |
|---|---|
| Supervision | Q-01, Q-02, Q-05 |
| Claims/novelty | Q-06, Q-07, Q-08, Q-09, Q-10, Q-11, Q-53 |
| Corpus | Q-12, Q-13, Q-14, Q-15, Q-16, Q-26, Q-27, Q-28, Q-29 |
| Dataset construction | Q-19, Q-20, Q-21, Q-22, Q-24, Q-25 |
| Model architecture | Q-32, Q-51 |
| Tokenizer | Q-33 |
| Optimization | Q-34, Q-36, Q-37 |
| Q1 design | Q-17, Q-19, Q-49 |
| Q2 design | Q-18 |
| Q3 design | Q-31, Q-44, Q-45 |
| Benchmark | Q-35, Q-41, Q-42, Q-47, Q-48 |
| Evaluation | Q-30, Q-43, Q-46 |
| Optional extensions | Q-38, Q-39, Q-40 |
| Contingencies | Q-04, Q-49, Q-50, Q-51, Q-52, Q-53 |

---

## 10. Final note

The purpose of this file is not to make the project look uncertain. It is to make the uncertainty **visible and manageable**. A thesis that knows which questions it has not answered is stronger than one that has silently assumed answers and cannot defend them.

When in doubt:

- If it is a fact, verify it and date it.
- If it is a choice, record it and own it.
- If it is a guess, label it as an assumption.
- If it is unknown, leave it unknown until it is resolved.

---

*End of open questions. For the decisions that are settled, read `decision_log.md`. For where the blanks are used, read `experimental_design.md`. For when they must be resolved, read `project_roadmap.md`.*
