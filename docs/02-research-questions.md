# Research Questions and Claims

**Status:** Current working formulations. Not supervisor-approved.
**Companions:** `01-project-understanding.md` · `03-methodology.md` · `09-decisions-log.md` (D-03, D-04, D-05, D-37)

---

## 1. Q1 — Boundary alignment

**Question:** Do sentence/clause-boundary-aligned blocks improve perplexity or long-context retrieval on Bangla compared with ruler-cut blocks at the same token budget?

**Why it is open:** MoBA's granularity ablation varied only *token count* (more/smaller vs fewer/larger blocks). It never asked whether block boundaries should snap to linguistic units. Bangla's token inflation makes token-space boundaries diverge from linguistic boundaries more than in English.

**Working hypothesis (H1):** Sentence-aligned blocks match or slightly improve loss/retrieval over ruler-cut blocks at equal average block size, especially on multi-sentence retrieval.

**What would falsify it:** aligned blocks are worse than ruler blocks beyond seed variance, or the difference vanishes when block size is matched.

## 2. Q2 — Selection versus boundary

**Question:** Does content-based selection (MoBA-style gating) absorb boundary sensitivity, making alignment unnecessary?

**Why it is open:** if the gate selects by content, a query can find the relevant block regardless of where the cut fell. If true, Q1's alignment effect should shrink or vanish under gating.

**Working hypothesis (H2):** the alignment advantage shrinks as gate strength increases.

**Design gap (important):** the three core arms answer Q1 cleanly, but do **not** fully identify Q2 because there is no gate-off/static condition at the same boundaries. This is `10-open_questions.md` Q-18. Options range from an inference-time gate sweep (cheap, weak) to a full 2×2 training matrix (expensive, strong).

## 3. Q3 — Attention forensics

**Question:** Do Bangla's morphology and relatively free word order shift where attention mass concentrates — does Bangla "want" different sparsity patterns than English?

**Why it is open:** every major concentration claim in the sparse-attention literature was measured on English. Whether Bangla behaves the same is unmeasured and falsifiable.

**Working hypothesis (H3):** Bangla attention shows different concentration and per-head pattern distributions than English at matched token counts.

**Design note:** Q3 uses open models with accessible attention (TituLLM ≤4K + an English anchor), and later the thesis's own trained twins. If external models are unusable, Q3 can be downgraded to the own-twins study only (D-45).

## 4. The three claims (narrowed wording)

- **Claim A:** First training and evaluation of a block-sparse-attention LM for Bangla. *(Provisional — pending manual novelty search. The broader "and for any low-resource/Indo-Aryan language" extension is not currently supported and is dropped unless the manual search covers those venues.)*
- **Claim B:** The first Bangla *synthetic long-range retrieval* (RULER/NIAH-style) benchmark with depth × length control across 2K–64K. *(Narrowed from "first Bangla long-context benchmark" because bnContextQA already covers natural multi-document QA at ≤5.3K.)*
- **Claim C:** The first controlled matched-language (EN↔BN) attention-forensics study covering attention-mass concentration, per-head pattern shapes, and selected-block morphology content. *(Provisional.)*

**Rule:** no "first" claim is treated as established until the manual ACL Anthology / Google Scholar / Semantic Scholar / Papers-with-Code search is completed and logged (D-44, Q-06).

## 5. What success looks like (candidate, not fixed)

- **Q1:** a credible difference (or equivalence) between aligned and ruler arms on at least one primary metric.
- **Q2:** a credible interaction between boundary rule and gate strength, or a clear equivalence result.
- **Q3:** a credible difference in at least one pre-specified attention statistic.
- **Claim A:** a trained Bangla block-sparse model competitive with its dense twin at a measurable compute reduction.
- **Claim B:** a released RULER-Bn benchmark with generator, scorer, and baseline results.

Exact success thresholds and equivalence margins are **open** (`10-open_questions.md` Q-30). They must be pre-registered before the main training runs.
