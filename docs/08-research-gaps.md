# Research Gaps and Novelty Position

**Status:** Gap register G1–G8, current as of 2026-11-21. "First" claims remain provisional pending manual search.
**Companions:** `07-literature-review.md` · `02-research-questions.md` · `09-decisions-log.md` (D-37, D-44)

---

## 1. The five literature clusters

The 18 papers fall into five clusters:

1. **Fixed-structure sparse attention** — BigBird, Reformer, Routing Transformer.
2. **Training-free inference sparsity** — H2O, MInference, Quest.
3. **Natively trainable block-sparse** — NSA, MoBA (the recipe donor for this thesis).
4. **Long-context benchmarks** — LongBench, RULER, OneRuler, bnContextQA.
5. **Bangla resources** — IndicCorp v2, VĀCASPATI, bnContextQA, KUMono, BengaliBPE.

## 2. The gap register

| ID | Gap | Exploited by | Thesis contribution |
|---|---|---|---|
| G1 | MoBA says "finer blocks are better" but never asks *which linguistic unit* defines a block | Q1 | Sentence-aligned vs ruler-cut blocks at matched budget |
| G2 | All attention-concentration claims are English-only | Q3 | Matched EN↔BN attention-forensics study |
| G3 | Bengali absent from every synthetic long-context battery; bnContextQA caps at ≤5.3K | Claim B | RULER-Bn synthetic benchmark, 2K–64K, depth × length |
| G4 | No block-sparse LM trained for a low-resource/Indo-Aryan language | Claim A | First Bangla block-sparse LM (30M/125M) |
| G5 | No cross-language sparsity-quality frontier | Q2+Q3 synthesis | Bangla vs English quality-vs-sparsity curve |
| G6 | Token-space vs linguistic-space block semantics unexplored | Q1 benchmark layer | Fertility audits + retrieval-failure attribution |
| G7 | Mean-pooled gate may fail differently on agglutinative text | optional | Gate-pooling ablation (mean vs min/max/morpheme-aware) |
| G8 | Bangla positional bias only shown ≤5.3K on closed API models | side paper / motivation | Extend U-shape study to 2K–64K on open models |

## 3. Why the mechanism itself is not the novelty

MoBA-style block sparse attention is **established** (D-02). The thesis must never claim to invent it. The novelty is:

- the Bangla adaptation,
- the boundary-alignment ablation (Q1),
- the attention forensics (Q3),
- the RULER-Bn benchmark (Claim B).

## 4. Claim status

| Claim | Current status | Blocker |
|---|---|---|
| A — first Bangla block-sparse LM | PROVISIONAL | manual novelty search (Q-06, Q-07) |
| B — first Bangla synthetic long-range benchmark | PROVISIONAL (narrowed) | bnContextQA pre-empts broad "benchmark" claim |
| C — first matched EN↔BN forensics | PROVISIONAL | manual search (Q-09) |

The manual search must cover at minimum: ACL Anthology, Google Scholar, Semantic Scholar, and Papers with Code, using the query list in `10-open_questions.md` Q-06. Log query, database, date, and top results. A search that is not logged cannot be cited.

## 5. Positioning rule

Use "to our knowledge" and cite the search date. If prior work is found, narrow the claim to the remaining contribution and tell the advisor — do not ignore the prior work (Q-53).
