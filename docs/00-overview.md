# Thesis Knowledge Base — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Last reviewed:** 2026-11-23 (consistency pass; no research state changed)
**Status:** Consolidated project record. No implementation has begun. No dataset has been downloaded. No model has been trained. No supervisor sign-off is recorded.
**Audience:** the student, the supervisor (when reviewing), and any AI coding assistant that will work on the project after this document set.

---

## 1. What this folder is

This folder is a **reliable, self-contained knowledge base** for a master's thesis on adapting block sparse attention to the Bangla language. It consolidates:

- the original mentorship conversation (Turns 1–13, 2026-11-05/06),
- the follow-up working sessions of 2026-11-07 and 2026-11-21 (recorded in the conversation checkpoint and in the updated project files),
- the 18-paper literature review,
- the gap analysis and dataset plan,
- the draft thesis proposal (v2),
- all corrections, superseded decisions, and unresolved questions that emerged along the way.

It is **not** a new research proposal invented by an AI. Every substantive research decision in this folder is traceable to the project record. Where the record contains no decision, this folder says so explicitly instead of filling the gap.

---

## 2. The single most important warning

> **No supervisor-provided instructions are recorded anywhere in the source material.**
>
> The thesis proposal is a **student/AI draft** awaiting advisor review. Nothing in this knowledge base should be presented to anyone as “the supervisor said,” “the supervisor approved,” or “the lab requires” unless the student supplies that instruction separately and it is added to `decision_log.md` with a date and source.

The same rule applies to:

- **“First” claims.** They are based on limited arXiv API scans and one literature pass. A manual ACL Anthology / Google Scholar / Semantic Scholar search is still owed. See `open_questions.md` §2, Group B.
- **Dataset access.** IndicCorp v2 is verified public/CC-0. VĀCASPATI is gated and requires login plus acceptance of conditions. SlimPajama was not verifiable through the tool (HTTP 401). bnContextQA has no license file.
- **Hyperparameters and model configurations.** They are **not yet decided**. `experimental_design.md` contains a configuration worksheet with empty decision slots; it deliberately does not invent numbers.
- **Compute estimates.** Measured 2026-12-05 on the lab RTX 3060: 2,100 tokens/sec at 8K (batch 1, bf16, fused Triton kernel). A 500M-token 30M run ≈ 66 GPU-hours ≈ 7 lab sessions. The old “1–2 days per 125M run” estimate was never realistic and is superseded (see `16-work-log.md`, M8b/T15 rounds).

---

## 3. Evidence labels used in every document

Every non-trivial statement in this folder carries one of these labels:

| Label | Meaning |
|---|---|
| ✅ **VERIFIED FACT** | Checked against a live primary source (Hugging Face card, GitHub repository, arXiv API, or extracted paper text) on the date stated. |
| 📚 **LITERATURE** | Reported in a paper or technical report. The number was re-read from the extracted paper text where the literature review says so. It is not independently reproduced by this project. |
| 🧭 **STUDENT DECISION** | An explicit choice made by the student in the recorded conversation. |
| 🧪 **WORKING PLAN** | A plan the student accepted for planning purposes, but which is not supervisor-approved and may change. |
| 💡 **AI SUGGESTION** | A recommendation from the assistant. It is not a decision unless the decision log says it was adopted. |
| ❓ **UNRESOLVED** | No decision or verification exists. |
| ⚠️ **ASSUMPTION** | A working assumption currently used to keep planning moving. It must be verified or replaced. |
| 🕰️ **SUPERSEDED** | An earlier decision or statement that has been replaced. Kept for history; do not use as current guidance. |
| 📝 **NOTE** | Clarification, terminology, or process information. |

A sentence without a label is usually a structural statement (“this section lists the datasets”) or a direct quotation from a source. When in doubt, assume it is **not** a verified fact.

---

## 4. Source hierarchy and conflict rule

The source material is not all equally current. When two documents disagree, use this order:

1. **`decision_log.md`** — the current status of every decision (locked, provisional, superseded, open).
2. **`open_questions.md`** — unresolved items and the assumptions currently in force.
3. **`methodology.md` and `experimental_design.md`** — the current method and experiment specification.
4. **`thesis-proposal.md` (v2, 2026-11-21)** — the current proposal draft.
5. **`gap-analysis-and-dataset-plan.md` (2026-11-21)** — the current gap/dataset plan.
6. **`literature-review-master.md` (2026-11-21)** — the verified literature record.
7. **`block-sparse-attention-bangla-thesis-conversation.md` (2026-11-05/06)** — a historical mentorship archive. Useful for reasoning and definitions; not authoritative on current plans.

The original four files remain in the parent folder and are **not modified** by this knowledge base. This folder is the consolidated layer on top of them.

### Provenance of the post-archive sessions

The original conversation archive ends at Turn 13 (2026-11-06). The follow-up sessions of **2026-11-07** and **2026-11-21** are recorded in:

- the conversation checkpoint summary supplied at the start of this consolidation task,
- the updated `thesis-proposal.md`, `gap-analysis-and-dataset-plan.md`, and `literature-review-master.md`.

Those sessions include teaching rounds, live verification checks, the M0 proposal draft, and corrections to the student's check answers. **Full verbatim transcripts of those sessions are not present in the source files.** `conversation_archive.md` therefore marks them as *reconstructed from the checkpoint*, not as verbatim dialogue. This distinction matters: do not quote a reconstructed statement as if it were the student's exact wording.

---

## 5. Current state at a glance (2026-11-21)

### 5.1 What exists

| Item | State |
|---|---|
| Thesis topic | Chosen: block sparse attention for Bangla. |
| Research questions | Q1–Q3 drafted and repeatedly refined. |
| Literature review | 18 papers collected as PDFs, extracted to text, and reviewed with numbers checked against the extracted text. |
| Gap register | G1–G8 drafted. |
| Dataset plan | IndicCorp v2 (`ben_Beng`) primary; VĀCASPATI long-document complement; SlimPajama/C4 English control pending verification. |
| Proposal | Draft v2, 2026-11-21. Awaiting advisor review. |
| Compute plan | **REVISED 2026-12-05 (D-57):** three 30M runs × 500M tokens (dense / MoBA-ruler / MoBA-aligned), 8K context, ~4 weeks of lab time. 125M runs dropped to future work. Supersedes the original 6 × 2-4B plan. |
| Hardware split | Home PC (GTX 1660, 6 GB, i3-7100, 16 GB RAM): preprocessing, tokenizer, debugging, toy runs, evaluation. Lab PC (RTX 3060, 12 GB, ~9-10 hours/day, 6 days/week): the three 30M training runs. |
| Benchmark plan | RULER-Bn: synthetic long-range retrieval, 2K–64K, depth × length grid, Bangla needles, “none” option. |
| Implementation | **In progress.** Model, training loop, checkpoints, data pipeline, and fused Triton attention built and tested (86 tests); real training runs start on the lab; evaluation scripts pending. |
| Supervisor sign-off | **Not recorded.** |
| Manual verification | Several items outstanding (see §9). |

### 5.2 Core numbers to keep straight

| Quantity | Current working value | Status |
|---|---|---|
| Primary method | MoBA-style top-k block selection (mean-Key gate) | 🧪 WORKING PLAN |
| Reference design | NSA three-branch native sparse attention | 📚 LITERATURE / design reference only |
| Block size in main runs | 512 tokens | 🧪 WORKING PLAN |
| Top-k blocks | 3 total, including the query's own block (own + 2 selected history blocks); interpretation pending verification (Q-23) | 🧪 WORKING PLAN |
| Context length | 8,192 tokens | 🧪 WORKING PLAN |
| Q1 aligned-block target | 512 tokens, tolerance ±20% → [410, 614] | 🧭 STUDENT DECISION (design settled) |
| Model sizes (core) | 30M (125M dropped to future work, D-57) | 🧪 WORKING PLAN — revised 2026-12-05 |
| Training tokens per model | **500M** (revised from 2-4B, D-57) | 🧪 WORKING PLAN — revised 2026-12-05 |
| Main training runs | **3 = {dense, MoBA-ruler, MoBA-aligned} × 30M** (was 6, D-57) | 🧪 WORKING PLAN — revised 2026-12-05 |
| Optional stretch | 300–500M parameters, 6–12B tokens | 💡 AI SUGGESTION / optional |
| Benchmark grid | 2K, 4K, 8K, 16K, 32K, 64K × depths 0%–100% in 12.5% steps, ≥20 examples/cell | 🧪 WORKING PLAN |
| Own models evaluated on | 2K–16K (32K–64K filled by open dense models) | 🧪 WORKING PLAN |
| Primary corpus | IndicCorp v2 `ben_Beng` (~29.6M rows, CC-0) | ✅ VERIFIED FACT |
| Long-document corpus | VĀCASPATI (~4.67M rows, MIT, gated) | ✅ VERIFIED FACT (card only; access pending) |
| English control | SlimPajama sample or C4-en fallback | ❓ UNRESOLVED |
| Timeline | ~9–10 months of effort, relative | 💡 AI SUGGESTION / planning estimate |

### 5.3 What the thesis is *not*

The models in this thesis are **research prototypes** at 30M–125M parameters. They are not a production Bangla chatbot. The thesis measures whether block sparse attention preserves quality while reducing compute on next-token prediction and long-context retrieval. Building a chatbot would require much larger models, instruction tuning, safety tuning, and product engineering — none of which is in scope.

This scope note is a student decision and should be repeated in the thesis introduction and defense.

---

## 6. Document map

| File | What it answers | Read it when |
|---|---|---|
| `README.md` | Orientation, evidence labels, source hierarchy, current snapshot. | First. |
| `conversation_archive.md` | What was discussed, in what order, what was corrected, and what the student actually decided. | When you need the reasoning history or a quotation. |
| `research_foundations.md` | Beginner-to-intermediate explanation of every technical concept needed to understand the thesis. | Before reading the methodology, or when a term is unclear. |
| `literature_review.md` | The 18 papers, their methods, verified numbers, limitations, the gap register, and the novelty audit. | Before writing related work or positioning a claim. |
| `methodology.md` | The research design: questions, variables, block formation, arms, training curriculum, evaluation logic, threats. | Before designing or reviewing any experiment. |
| `experimental_design.md` | The operational experiment matrix, datasets, model-configuration worksheet, training/inference procedures, metrics, statistics, and compute budget. | Before writing code or launching a run. |
| `project_roadmap.md` | M0–M9 modules, dependencies, deliverables, acceptance criteria, timeline, risks, and the next concrete actions. | At the start of every work session. |
| `open_questions.md` | Every unresolved question, missing fact, and assumption requiring verification, with priority and resolution path. | Before making any decision not already in the decision log. |
| `decision_log.md` | Every important decision, its status, rationale, alternatives, and consequences — including superseded decisions. | Before changing the plan; update it after every new decision. |

---

## 7. Reading order for an AI coding assistant

If you are an AI assistant about to implement any part of this project, read in this order:

1. **`README.md`** (this file) — constraints and labels.
2. **`decision_log.md`** — what is locked, provisional, superseded, or open.
3. **`open_questions.md`** — what you must not assume.
4. **`methodology.md`** — the research logic you must preserve.
5. **`experimental_design.md`** — the operational specification.
6. **`project_roadmap.md`** — the current module and its acceptance criteria.
7. **`research_foundations.md`** — only the sections relevant to your module.
8. **`literature_review.md`** — for citation accuracy and to avoid re-inventing known results.
9. **`conversation_archive.md`** — for historical context, not as a current specification.

Then, before writing code:

- Check whether the module you are about to build is marked **READY** in `project_roadmap.md`. If it is blocked by an open question, stop and surface the question.
- Do not choose model sizes, hyperparameters, tokenizer settings, dataset splits, or benchmark task details that are marked ❓ UNRESOLVED. Record a proposed choice in `decision_log.md` as **PROPOSED**, not as done.
- Do not claim supervisor approval.
- Do not claim a “first” result without checking `open_questions.md` §2, Group B.
- Preserve the evidence labels in any document you edit.
- If you discover a contradiction, add it to `open_questions.md` §5 and to `decision_log.md` as a superseded/updated entry. Do not silently “fix” history.

---

## 8. The research questions in one page

These are the current working formulations. They are elaborated in `methodology.md` and traced in `decision_log.md` (D-03 to D-05).

**Q1 — Boundary alignment.**
Do sentence/clause-boundary-aligned blocks improve perplexity or long-context retrieval on Bangla compared with ruler-cut blocks at the same token budget?

Why it is open: MoBA's published granularity ablation varied only *token-count* granularity (fewer/larger blocks versus more/smaller blocks). It never tested whether block boundaries should snap to linguistic units. No paper in the collected literature tests linguistic alignment of sparse-attention blocks in any language. For Bangla the question is acute because token-space and word/sentence-space diverge more than in English: Bengali-style BPE yields roughly 1.94 tokens per word (0.363 tokens/char × 5.34 chars/word), and byte-level modeling yields 7.96 tokens per word. A 512-token block therefore carries far less linguistic content in Bangla than in English.

**Q2 — Selection versus boundary.**
Does content-based selection (MoBA-style gating) absorb boundary sensitivity, making alignment unnecessary?

Why it is open: the modern design lets each query choose blocks by content, so a badly placed boundary might matter less. But no study varies boundary alignment and gate strength together. The current three-arm plan can answer Q1 cleanly, but a full Q2 test may require additional static block-sparse arms (gate off) at the same boundaries. That design gap is flagged in `open_questions.md` (Q-18).

**Q3 — Attention forensics.**
Do Bangla's morphology and relatively free word order shift where attention mass concentrates — that is, does Bangla “want” different sparsity patterns than English?

Why it is open: every major concentration claim in the sparse-attention literature (H2O's >95% sparsity, heavy-hitter power laws, MInference's three per-head pattern shapes) was measured on English. No matched-language, matched-token study exists. The thesis proposes a controlled EN↔BN forensic study using open models with accessible attention, plus the thesis's own trained twins.

**The three claims, in their current narrowed wording:**

- **Claim A:** First training and evaluation of a block-sparse-attention language model for Bangla. The original wording added “and for any low-resource/Indo-Aryan language”; that extension is not supported by the current search and Q-07 recommends dropping it unless the manual search covers those venues. *(Provisional; depends on the manual novelty search.)*
- **Claim B:** The first Bangla *synthetic long-range retrieval* (RULER/NIAH-style) benchmark with depth × length control across 2K–64K. *(Narrowed because bnContextQA already covers natural multi-document QA at ≤5.3K.)*
- **Claim C:** The first controlled matched-language (EN↔BN) attention-forensics study covering attention-mass concentration, per-head pattern shapes, and selected-block morphology content. *(Provisional.)*

---

## 9. Outstanding manual tasks (carry these forward)

These are the tasks that could not be completed with the tools available during consolidation. They are repeated in `project_roadmap.md` and `open_questions.md`.

1. **Advisor review.** Get explicit feedback and sign-off on Q1–Q3, the claims, the compute ladder, and the scope. Record the date and wording in `decision_log.md`.
2. **VĀCASPATI access.** Log in to Hugging Face, accept the gated conditions, and download the corpus. Confirm the license terms as displayed at acceptance time.
3. **bnContextQA repository.** Clone `github.com/labiba02/bnContextQA`, inspect `data/` and `scripts/`, and confirm whether a license file exists in the repository or only on the paper.
4. **Email the bnContextQA authors.** Use the draft in `thesis-proposal.md` Appendix A. Ask about license/terms, Hugging Face release plans, and preferred citation. Record the response.
5. **SlimPajama card.** Check `cerebras/SlimPajama-627B` in a browser (the tool returned HTTP 401). If unavailable, adopt `allenai/c4` English as the control and record the change.
6. **Manual novelty search.** ACL Anthology, Google Scholar, Semantic Scholar, and Papers with Code for at least the ten queries in `open_questions.md` Q-06: “Bengali sparse attention,” “Bangla sparse attention,” “Bengali long-context benchmark,” “Bangla long-context,” “Bengali Longformer,” “block sparse Indic,” “Indic long-context benchmark,” “Bangla block attention,” “Bengali efficient attention,” and “low-resource sparse attention.” Also search for BARD10, HyScale, INTRA, and DeepSeek-V3.2/DSA.
7. **Hardware calibration.** Measure tokens/sec, memory use, and flash-attention compatibility on both the GTX 1660 and the RTX 3060 before trusting any training-time estimate.
8. **Model-configuration decisions.** Fill the empty slots in `experimental_design.md` §4 (layers, heads, d_model, tokenizer, position encoding, batch size, learning rate, seeds). None of these is decided yet.

---

## 10. Known contradictions and outdated statements

This is a short index. The full register extends to C-22 in `open_questions.md` §5 and `decision_log.md` §3.

| # | Contradiction / outdated statement | Current resolution |
|---|---|---|
| C-01 | Earlier plan: 0.3–1.5B parameter replication; later plan: 30M/125M. | 30M/125M is the core; 0.3–1.5B is superseded as a core plan and survives only as optional stretch. |
| C-02 | Earlier plan: 0.5B primary, 8–12B tokens. | Superseded by 30M/125M and 2–4B tokens. |
| C-03 | Early conversation: “first Bangla long-context benchmark.” | Narrowed to “first Bangla synthetic long-range retrieval benchmark with depth × length control,” because bnContextQA exists. |
| C-04 | Quest arXiv ID appears as 2406.10747 in the archive. | Correct ID is **2406.10774**. |
| C-05 | NSA token count appears as 260B in the introduction and 270B in §4.1. | Cite **270B** and note the paper's internal discrepancy. |
| C-06 | Early data suggestion: Bangla Wikipedia + OSCAR/mC4. | Superseded by IndicCorp v2 + VĀCASPATI; OSCAR/mC4 is avoided for controlled training. |
| C-07 | Early explanation: blocks are “summaries” that generate values. | Corrected: block summaries are used for **selection only**; exact attention reads the real tokens. |
| C-08 | Early explanation: blocks are created dynamically by meaning. | Corrected: block **formation** is fixed; block **selection** is dynamic. |
| C-09 | Early complexity: O(n·d). | Corrected: O(n·k·d) with k constant, plus the selection residual O(n²·d/b). |
| C-10 | Early wording: “user sends a query, the token compares…” | Corrected: a Query is computed for every token every forward pass; the user prompt is not the Query. |
| C-11 | MoBA speedups quoted without qualification. | MoBA evaluates generation with full attention; its speedups are prefill-side. Say “prefill-only MoBA” when quoting them. |
| C-12 | Timeline and compute estimates treated as facts. | They are planning estimates; M1 must replace them with measurements. |

---

## 11. File inventory and naming

Current folder contents (intended):

```
thesis-knowledge-base/
├── README.md
├── conversation_archive.md
├── research_foundations.md
├── literature_review.md
├── methodology.md
├── experimental_design.md
├── project_roadmap.md
├── open_questions.md
└── decision_log.md
```

Parent-folder source files (unchanged):

```
New folder/
├── thesis-proposal.md
├── gap-analysis-and-dataset-plan.md
├── literature-review-master.md
├── block-sparse-attention-bangla-thesis-conversation.md
└── Literature/            (18 PDFs + _extracted/ text)
```

---

## 12. Maintenance rule

This knowledge base is only reliable if it is updated when decisions change.

- **Every new decision** goes into `decision_log.md` with an ID, date, status, source, and consequences.
- **Every new open question** goes into `open_questions.md` with a priority and a resolution path.
- **Every correction** to a previous statement is recorded as a superseded entry, not silently deleted.
- **Every verified fact** gets a date and a source.
- **Every AI suggestion** is labeled as such until the student or supervisor adopts it.

If you are an AI assistant editing these files, do not remove the evidence labels. Do not convert a 💡 AI SUGGESTION into a 🧭 STUDENT DECISION without an explicit statement from the student. Do not convert a ⚠️ ASSUMPTION into a ✅ VERIFIED FACT without a live check.

---

*End of README. Start with `decision_log.md` before changing any plan.*
