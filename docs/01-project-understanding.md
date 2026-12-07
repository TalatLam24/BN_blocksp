# Project Understanding — Block Sparse Attention for Bangla

**Status:** Current working understanding. Not supervisor-approved.
**Companions:** `00-overview.md` · `02-research-questions.md` · `03-methodology.md` · `13-research-foundations.md`

---

## 1. What the project is

This is a **controlled empirical master's thesis**. It adapts an existing attention mechanism — **MoBA-style block sparse attention** — to the **Bangla** language and tests whether the way blocks are cut matters.

The thesis does **not** invent a new sparse-attention mechanism. It contributes:

1. the first systematic adaptation and evaluation of block sparse attention for Bangla (provisional, pending manual novelty search),
2. a Bangla synthetic long-range retrieval benchmark (RULER-Bn),
3. a controlled test of whether linguistically-aligned block boundaries help (Q1),
4. an analysis of whether content-based selection makes alignment unnecessary (Q2),
5. a matched-language Bangla-vs-English attention-forensics study (Q3).

## 2. What the models are (and are not)

The models are **research prototypes at 30M parameters** (125M was dropped to future work, D-57). They are trained to do next-token prediction on Bangla text, then evaluated on language-model loss and long-context retrieval.

They are **not**:

- a production Bangla chatbot,
- an instruction-following assistant,
- a frontier-scale model.

This is a deliberate scope decision (D-36). The thesis measures whether block sparsity preserves quality while reducing compute — nothing more.

## 3. The core idea in plain terms

A normal transformer lets every token attend to every earlier token. That cost grows with sequence length.

Block sparse attention instead:

1. **Partitions** the sequence into fixed contiguous blocks (fixed = decided by a rule before any query exists; D-10).
2. Gives each block a cheap **summary** (the mean of its Key vectors).
3. Lets each token's Query **score** those summaries and select only the top-`k` blocks.
4. The token's **own block is always included** and is never gated out.
5. Computes **exact attention only over the real tokens in the selected blocks**.

With `k` held constant, cost becomes linear in sequence length instead of quadratic. The summaries are used for **selection only**; the output is always computed from the real tokens.

## 4. The one new question this thesis asks

Prior work varied *how many tokens* a block holds. This thesis asks a different question: **should a block's boundaries follow linguistic units (sentences) rather than arbitrary token counts?**

For Bangla this question is especially relevant because Bangla tokenizes to roughly **1.94 tokens per word** under a Bengali-style BPE (versus ~1.3 for common English). A fixed 512-token block therefore holds far less *linguistic content* in Bangla than in English. That means arbitrary cuts may fall inside words, clauses, or sentences more often.

This is the quantitative opening of Q1 and is recorded in `08-research-gaps.md` and `03-methodology.md`.

## 5. The three experimental arms

| Arm | Attention | Block formation | Purpose |
|---|---|---|---|
| **Dense** | Full causal attention | none | Quality reference |
| **MoBA-ruler** | Top-k block gate | Fixed cuts every 512 tokens | Mechanism baseline |
| **MoBA-aligned** | Top-k block gate | Sentence-boundary greedy accumulation | Q1 treatment |

Each arm is trained at **30M** parameters → three main runs (D-57: the 125M size was dropped for the 4-week lab window and becomes future work).

The Q1 comparison is **ruler vs aligned** (both gated, same budget). The Claim-A comparison is **dense vs each sparse arm**.

## 6. Where things stand

- **Implementation in progress (2026-12-07):** model, fused Triton attention (2,100 tok/s at 8K), data pipeline (1.11B packed Bangla tokens), and real-run configs are built and tested (86 tests); run 1 (MoBA-ruler) is training on the lab. Supervisor sign-off still pending.
- The topic, mechanism, Q1–Q3, the three arms, the 512/top-3/8K configuration, and the 30M size are the current working plan (D-57, 2026-12-05).
- The model architecture, hyperparameters, tokenizer, and split ratios are **frozen in `configs/training/real_*.yaml` and `data/processed/tokenizer/`** (2026-12-05); see `09-decisions-log.md` D-55/D-57 and `16-work-log.md`.

## 7. Evidence-label discipline

Every non-trivial claim in this project carries one of these labels:

- ✅ VERIFIED FACT — checked against a live primary source.
- 📚 LITERATURE — reported in a paper; not independently reproduced here.
- 🧭 STUDENT DECISION — explicit student choice.
- 🧪 WORKING PLAN — accepted for planning, not supervisor-approved.
- 💡 AI SUGGESTION — recommendation, not a decision.
- ❓ UNRESOLVED — no decision or verification.
- ⚠️ ASSUMPTION — working assumption; must be verified.
- 🕰️ SUPERSEDED — replaced; kept for history.

Do not promote a 💡 suggestion or ⚠️ assumption into a 🧭 decision or ✅ fact without an explicit student statement or a live check.
