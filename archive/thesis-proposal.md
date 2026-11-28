# Thesis Proposal (Draft v2) — Block Sparse Attention for the Bangla Language

**Drafted:** 2026-11-21 · **Status:** Updated after method clarification · **Compute setup:** Home PC (GTX 1660, 6 GB VRAM, i3-7100, 16 GB RAM) for preprocessing + toy runs; Lab PC (RTX 3060, 12 GB VRAM, 6–7 hours/day) for all training runs
**Companions:** `literature-review-master.md` (18 verified papers) · `gap-analysis-and-dataset-plan.md` (gap register G1–G8, dataset plan) · `block-sparse-attention-bangla-thesis-conversation.md` (mechanism mentorship archive)
**Environment note:** live checks run 2026-11-07 and 2026-11-21 — IndicCorp v2 card, VĀCASPATI card, bnContextQA repo, hishab/TituLLM family, arXiv API novelty scans. See §9 verification log.

---

## 1. Working title

> **Block Sparse Attention for Bangla: Linguistically Aligned Block Boundaries, Attention Forensics, and the First Bangla Long-Context Retrieval Benchmark**

---

## 2. Problem statement

Autoregressive LLMs pay O(n²·d) attention: every token compares against every other token, per layer, per head. Block sparse attention (MoBA, Moonshot 2025; NSA, DeepSeek 2025) keeps exact softmax attention but restricts each token to a small, constant audience of fixed contiguous blocks — cost falls to **O(n·k·d), linear in n** — and is validated at frontier scale (Kimi; DSA in DeepSeek-V3.2).

Two facts make the Bangla adaptation non-trivial and publishable:

1. **Token inflation.** Bangla is morphologically dense (a verb root takes up to 168 inflected forms; IJIDM 2013) and tokenizes to ≈ **1.94 tokens/word** under Bengali-style BPE (0.363 tokens/char × 5.34 chars/word) and **7.96 tokens/word** byte-level — so the same block size carries ~1.5–6× less *linguistic content* than English. Block boundaries defined in token space diverge from linguistic boundaries far more than in English.
2. **Zero coverage.** No sparse-attention LM exists for any low-resource or Indo-Aryan language; Bengali appears in **no** synthetic long-context battery (LongBench EN+ZH; RULER EN; OneRuler 26 languages without Bengali); the only Bangla long-context test (bnContextQA, BLP-2025) caps at ~5.3K tokens with closed dense API models.

**Research questions.**

- **Q1.** Do *sentence/clause-boundary-aligned* blocks improve perplexity or long-context retrieval on Bangla versus ruler-cut blocks at the same token budget? (MoBA proved *finer* blocks win but only ablated token-count granularity — never linguistic alignment, in any language.)
- **Q2.** Does content-based selection (MoBA-style gating) absorb boundary sensitivity, making alignment unnecessary?
- **Q3.** Do Bangla's morphology and free word order shift where attention mass concentrates — i.e., does Bangla "want" different sparsity patterns than English?

**Contributions (novelty-audited wording).**

- **Claim A:** First training and evaluation of a block-sparse-attention LM for Bangla — and for any low-resource/Indo-Aryan language.
- **Claim B:** The first Bangla *synthetic long-range retrieval* (RULER/NIAH-style) benchmark with full depth×length control across 2K–64K. *(bnContextQA covers natural multi-doc QA ≤5.3K; we complement it, and anchor to it.)*
- **Claim C:** The first controlled matched-language (EN↔BN) attention-forensics study — attention mass concentration, per-head pattern shapes, and selected-block morphology content.

---

## 3. Core definitions (for the thesis document)

### Weights vs. attention matrices
- **Weights (parameters):** learned numbers stored in the model file after training. Examples: entries of projection matrices `W_Q`, `W_K`, `W_V`, feedforward matrices, embedding table. Fixed after training; same for every input.
- **Attention matrix:** computed **fresh every forward pass** from the current input text. Entry `[i,j]` = how much token `i` attends to token `j`. Not stored in the model file. Different input → different matrix.
- **Conclusion:** a trained model does **not** "know" blocks or sentence boundaries. Blocks are a slicing rule your code applies to the input length before feeding it to the model.

### Forward pass
One complete run of input through the model: tokens → embeddings → per layer (attention + feedforward) → final layer → probability distribution over the next token. During training, a forward pass is followed by computing loss, backward pass, and weight updates.

### Parameters
30M parameters = 30 million learnable numbers. They are **not** memory slots for tokens. They store compressed statistical patterns. A model does not "remember" one token per parameter.

### Context length
The maximum number of tokens the model can look at in **one forward pass**. If context length is 8,192 and you feed 10,000 tokens, only 8,192 are visible to attention (the rest truncated or handled in chunks).

### Scope note
The models trained in this thesis are **research prototypes** (30M–125M parameters). They are not a production-quality Bengali chatbot. Building a chatbot requires larger models, instruction tuning, safety fine-tuning, etc. The thesis demonstrates the mechanism works for Bangla at small scale; the novel result is: *"block sparse attention reduces compute by X% while losing Y% quality on next-word prediction and long-context retrieval."*

---

## 4. Method (the recipe)

### Mechanism — MoBA, drop-in
Sequence → blocks of B tokens (formation rule fixed per arm; see §4.1); each block's "name tag" = mean of its Keys (parameter-free, computed on the fly); every query scores all tags → top-k blocks (+ own block always ungated; no future blocks — causal gate); exact attention inside chosen blocks, softmax renormalized. Transformer codebase: fork of the official MoBA repo (`github.com/MoonshotAI/MoBA`) on top of a FlashAttention-style tile implementation.

### 4.1 Block formation — Q1 boundary experiment

Two arms at identical average token budget:

| Arm | Attention | Block formation rule |
|---|---|---|
| Dense twin | full attention | — |
| MoBA-ruler | top-k block gate | fixed arithmetic cuts every B tokens |
| MoBA-aligned | top-k block gate | sentence-boundary-aligned greedy accumulation |

**MoBA-aligned procedure (greedy, target T = 512 tokens, tolerance ±20% → legal range [410, 614]):**
1. Start a new block at the first sentence of the document.
2. Add whole sentences one by one while the total stays ≤ 614 tokens.
3. When adding the next sentence would exceed 614, close the current block and start a new one at that sentence.
4. If a single sentence alone exceeds 614 tokens, it becomes its own oversized block (sentence is the atomic unit; it is **not** split mid-sentence).
5. Small sentences (< 410 tokens) are naturally absorbed into neighboring blocks via step 2–3 because they do not push the block over the ceiling.

**What must be matched between arms:** average block size and total tokens attended per query. Report the size distribution (mean, min, max, std) so reviewers can verify the arms are comparable in budget, only different in where cuts fall.

**What is fixed vs. dynamic:** block **formation** is fixed before any query exists (ruler-cut every 512, or sentence-aligned greedy). Block **selection** is dynamic at inference — each query picks the top-k most relevant blocks. Your Q1 changes how blocks are formed; selection stays dynamic in both arms.

### Training curriculum (verified from source papers)
Dense training for the twin; sparse arms trained *with* sparsity from step 0 (native, per NSA's argument that retrofits plateau below native training); MoBA's hybrid recipe (90% sparse → 10% full) and last-layers-full-for-SFT as an option; context continuation 8K → 16K with RoPE/YaRN-style position extension on the best sparse arm.

### Evaluation protocol
LM loss + trailing LM loss on held-out long documents; **RULER-Bn** (§5) retrieval scores with depth×length heatmaps; equal-activation-budget comparisons (NSA's 2,560-token discipline); short-context sanity suite (hishab's public Bangla eval sets: boolq_bn 15,942 examples, commonsenseqa-bn, openbookqa-bn, piqa-bn; plus BanglaRQA/SQuAD_Bn if verified) to prove sparsity did not damage short-range competence; per-head attention forensics (Q3) on both pretrained open models and our own trained twins; attention forward/backward wall-clock table on our GPU.

---

## 5. RULER-Bn — the benchmark (Claim B)

- **Haystack:** Bangla Wikipedia + Banglapedia + VĀCASPATI excerpts; **disjoint from all training/test documents** (decontamination guard).
- **Needles:** Bangla numerals (০–৯), name/date keys, common-word keys from KUMono frequency tables (replaces RULER's English lexical machinery — the re-derivation is itself a contribution).
- **Tasks:** NIAH variants (single + multi-needle), variable tracking, aggregation (CWE/FWE adapted), QA; **"none" answer option** (OneRuler's discipline against degenerate presence-guessing).
- **Grid:** lengths {2K, 4K, 8K, 16K, 32K, 64K} × depths {0%, 12.5%, …, 100%}, ≥20 seeds/cell; effective-context threshold line per RULER.
- **Models on the grid:** our twins evaluate 2K–16K; open long-context dense models (Llama-3.1-8B class) fill 32K–64K cells so the benchmark is useful to the community independent of our compute.
- **Deliverable:** public dataset + generator + scoring code + heatmap harness; anchor run against bnContextQA at ≤5.3K if access confirms.

---

## 6. Corpus plan (locked on IndicCorp v2-Bengali)

| Role | Source | Status |
|---|---|---|
| Primary pretraining | **IndicCorp v2, subset `ben_Beng`** (`ai4bharat/IndicCorpV2`, ACL 2023) | ✅ **CC-0** confirmed; ~29.6M Bengali rows; 275 GB total corpus |
| Long-document complement | **VĀCASPATI** (`Vacaspati/Vacaspati`, IJCNLP-AACL 2023) | ✅ **MIT** license on card — but **gated** (login + accept conditions required) |
| English control (Q3 matched pairs) | SlimPajama sample *or* C4-en fallback | ⚠️ card fetch returned 401 via tool; verify in browser; fallback: `allenai/c4` (ODC-BY) |
| Forensics anchors | `hishab/titulm-llama-3.2-3b-v2.0`, `-1b-v2.0` | ✅ **Llama-3.2 license**, open weights, attention access; **card states 4096 context**; 37B Bangla tokens; vocab 170k |
| Short-context sanity suite | hishab public eval sets (boolq_bn, commonsenseqa-bn, openbookqa-bn, piqa-bn) | ✅ public on HF |
| Prior Bangla long-context QA (anchor only) | **bnContextQA** | ✅ **public repo:** `github.com/labiba02/bnContextQA` (data/ + scripts/); no license file — email authors |

**Preprocessing pipeline:** Unicode NFC → Bangla sentence segmentation (danda rules + BNLP pass; manual audit ~200 sentences — load-bearing for aligned-blocks arm) → MinHash dedup → **document-based** train/val/test split → length histogram → ≥32K-token long-doc pool from VĀCASPATI (+ concatenated news streams) → train Bengali-optimized BPE (~32K vocab, grapheme init) → **fertility audits** (tok/word, tok/char, tok/sentence) per split → contamination guards (haystack/needles disjoint from test docs).

---

## 7. Module plan (M0–M9) — sized for home PC + lab PC

### Hardware roles

| Machine | Specs | Role |
|---|---|---|
| **Home PC** | GTX 1660, 6 GB VRAM, i3-7100, 16 GB RAM | Preprocessing (CPU), tokenizer training, code debugging, toy smoke runs (~10–30M params), tokens/sec calibration |
| **Lab PC** | RTX 3060, 12 GB VRAM | **All six training runs** (3 arms × 2 sizes). Available **6–7 hours/day** |

### Compute honesty (core plan)
- **Guaranteed core:** 30M and 125M parameter models, 2–4B training tokens each, 8K context, block 512/top-3. Each 125M run estimated ~1–2 days of continuous GPU time on the 3060; 30M runs much faster. Six runs total ≈ 2–6 weeks of scheduled lab time depending on measured tokens/sec. All three research questions answered at this scale; mini scaling-law figure produced.
- **Optional stretch:** 300–500M params, 6–12B tokens, 8K→16K continuation — only if extra GPU time becomes available. Not required for the thesis.

### Run scheduling on lab PC (6–7 hours/day constraint)
- One training job per day per arm, saving checkpoints frequently (every 1,000–5,000 steps) so jobs can resume the next day.
- Six runs: dense/125M, ruler/125M, aligned/125M, dense/30M, ruler/30M, aligned/30M.
- Evaluation between runs (loss curves, RULER-Bn, speed tests) on home PC or lab PC during off-hours.

| Module | Purpose | Key outputs | Depends on | Est. |
|---|---|---|---|---|
| **M0** Proposal & checks | this document; verify "first" claims; contact bnContextQA authors | proposal + verification log | — | 2–3 wks |
| **M1** Env & smoke | CUDA/PyTorch env on home + lab PC; fork MoBA repo; run toy demo; calibrate tok/s on 1660 | verified environment on both machines | M0 | 1 wk |
| **M2** Corpus & tokenizer | IndicCorp v2 + VĀCASPATI pipeline; segmentation; BPE; fertility audit; SlimPajama/C4 control subset; contamination guards | corpus pack; tokenizer; audit table | M1 | 2–3 wks |
| **M3** Implementation | dense baseline → static block-sparse mask → MoBA gate; correctness tests (dense-equivalence at k≥B, causality-leak test); instrumentation hooks (attention maps, selection histograms, gate scores) | tested codebase | M2 | 3–4 wks |
| **M4** Forensics pre-training | matched-token EN↔BN study on open models (TituLLM ≤4K; Llama-3.1-8B anchor): mass distribution, per-head patterns (MInference-style), selected-content morphology, positional U-shape | "Bangla attention wants X" + workshop paper | M2, M3 hooks | 3–4 wks |
| **M5** RULER-Bn build | generator + needles + "none" option + depth×length harness + decontamination | public benchmark + resource paper | M2 | 4–6 wks |
| **M6** Training runs | dense/ruler/aligned twins at ladder sizes; mini scaling-law figure; 8K→16K continuation | checkpoints + scaling law (Claim A) | M3, M5 | 6–10 wks |
| **M7** Ablations & eval | Q1 (aligned vs ruler at equal budget), Q2 (gate × boundary interaction), Q3-final (forensics on own twins); trailing loss; RULER-Bn heatmaps; short-context sanity | the thesis results | M5, M6 | 4–6 wks |
| **M8** Efficiency | attention fwd/bwd wall-clock table; decode memory-traffic estimate; quality-vs-sparsity frontier; optional gate-pooling ablation (G7) | efficiency chapter | M6 | 3–4 wks |
| **M9** Writing | chapters from modules; reproducibility pack; papers (M4 → workshop; M5 → resource; M7 → main) | thesis + submissions | all | 3–4 wks |

**Sequencing logic.** M4 and M5 run *before* the big training: they are cheap (no training compute), publishable early, and RULER-Bn must exist before M7 can score anything. Data preprocessing (M2) happens on the home PC; training (M6) happens on the lab PC.

---

## 8. Timeline (relative, ~9 months of effort)

```
Month 1      M0 → M1                     proposal signed off; both environments live
Month 2–3    M2 → M3 (parallel M4/M5 start on readiness)
Month 3–4    M4 forensics (workshop §)   ·   M5 RULER-Bn build
Month 4–6    M6 training (core ladder on lab PC, 6–7 hrs/day)
Month 6–7    M7 ablations + evaluation
Month 7–8    M8 efficiency + M9 writing (ongoing)
Month 8–9    M9 finalize, defense prep, submissions
```

---

## 9. Risk register

| Risk | Mitigation |
|---|---|
| Lab PC only 6–7 hrs/day limits training | Checkpoint every 1k–5k steps; resume next day; six runs ≈ 2–6 weeks |
| 125M model too slow on 3060 | 30M model is the fallback; all Q1/Q2 answered at smaller scale |
| TituLLM context = 4,096 limits forensics | Run matched EN↔BN at ≤4K; optional YaRN-style RoPE extension to 8–16K |
| SlimPajama inaccessible | Fallback English control: `allenai/c4` en subset, matched token count |
| bnContextQA license unclear | Email authors; use only for anchoring; benchmark claim independent |
| "First" claims challenged | Claims narrowed (Claim B = synthetic retrieval); manual ACL Anthology + Google Scholar pass before camera-ready |
| Aligned blocks hurt wall-clock (padding) | Measure and report overhead in M8; cost reported honestly either way |
| Home PC GPU crashes during toy runs | 1660 is only for smoke tests; failures there do not block lab training |

---

## 10. Verification log — live checks run 2026-11-07 and 2026-11-21

**Novelty scans (arXiv API metadata search; non-exhaustive — manual ACL Anthology/Google Scholar pass still owed before camera-ready):**

| Query | Result |
|---|---|
| all:"Bengali" AND all:"sparse attention" | **0 results** ✅ |
| all:"Bangla" AND all:"sparse attention" | **0 results** ✅ |
| all:"Bengali"/"Bangla" AND all:"long context" | 1 result — **BARD10** (arXiv:2511.08085, authorship attribution, Nov 2025; defers long-context Bangla benchmarks to future work → supports, does not preempt) |
| all:"Indic" AND all:"sparse attention" | 47 incidental hits; none language-focused (HyScale, INTRA, LLSA, Louver, LoSA, MC-Sparse…) → Q1/Claim C remain open |

**Dataset/model verification:**

| Item | Result |
|---|---|
| IndicCorp v2 | ✅ CC-0 on card; `ben_Beng` split ~29.6M rows confirmed |
| VĀCASPATI | ✅ MIT license · ⚠️ **gated** — login + accept conditions before download; 337 MB |
| bnContextQA | ✅ Public repo `github.com/labiba02/bnContextQA` (data/ + scripts/) · ⚠️ no license file → email authors |
| TituLLM | ✅ Official org **hishab**; `titulm-llama-3.2-{1b,3b}-v{1.0,1.1,2.0}`; paper arXiv:2502.11187; **context 4096**; Llama-3.2 Community License; 37B Bangla tokens; vocab 170k |
| SlimPajama-627B | ⚠️ 401 via tool; verify in browser; fallback `allenai/c4` |
| Short-context suite | ✅ hishab public: boolq_bn (15,942 ex.), commonsenseqa-bn, openbookqa-bn, piqa-bn |

**Still owed manually:** ① browser check SlimPajama (or adopt C4 fallback); ② accept VĀCASPATI conditions and download; ③ clone + inspect bnContextQA repo; ④ email bnContextQA authors (Appendix A); ⑤ ACL Anthology + Google Scholar pass: "Bengali sparse attention", "Bengali long-context benchmark", "Bengali longformer", "block sparse Indic".

---

## Appendix A — Draft email to bnContextQA authors

> Subject: Bangla long-context benchmark follow-up (thesis use + extension study)
>
> Dear Prof./Dr. Ahmad and colleagues,
>
> I am a graduate student working on long-context efficiency for Bangla (block sparse attention). Your bnContextQA (BLP-2025) is the first Bangla long-context evaluation I have found, and I would like to (1) use it **only for anchoring/evaluation** of my models at ≤5.3K tokens, with full credit, and (2) share my RULER-Bn synthetic retrieval harness (2K–64K, depth×length) once released, as a complement to your natural-text benchmark.
>
> I found the public repo `github.com/labiba02/bnContextQA` — could you confirm the intended license/terms for the data, and whether you plan a HuggingFace release? Happy to share our benchmark protocol in return and to acknowledge the dataset per your preferred citation.
>
> Thank you — [name, program, advisor, university]

---

## Appendix B — The two-stage rule (thesis-incorporation paragraph)

> Block sparse attention keeps exact softmax attention but partitions the sequence into fixed contiguous blocks; each block carries a cheap summary (MoBA: parameter-free mean-Key vector) used for **selection only**; every token's Query scores all summaries and the top-k blocks win — with the token's own block always attended ungated and future blocks causally masked; exact attention then runs over the **real tokens** inside the chosen blocks. With k constant the cost is O(n·k·d), linear in n (selection adds a heavily discounted residual O(n²·d/b)). The mechanism is language-agnostic; this thesis performs its first adaptation to Bangla — where morphology yields long token sequences and no long-context benchmark exists — contributing the first Bangla synthetic long-range retrieval evaluation suite and testing linguistically-aligned block boundaries (Q1–Q3).

---

*End of draft v2. Next actions: advisor sign-off on Q1–Q3 wording + compute ladder → M1 environment setup on home and lab PCs.*
