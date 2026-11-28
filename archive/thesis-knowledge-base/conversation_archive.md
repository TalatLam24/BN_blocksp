# Conversation Archive — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Primary source:** `block-sparse-attention-bangla-thesis-conversation.md` (Turns 1–13, extracted 2026-11-05, extended 2026-11-06)
**Secondary source:** the conversation checkpoint summary for the sessions of 2026-11-07 and 2026-11-21
**Purpose:** an organized, traceable record of what was discussed, what the student originally believed, what was corrected, and which decisions emerged. This is a historical document. For current plans, use `decision_log.md`, `methodology.md`, and `experimental_design.md`.

---

## 0. How to read this archive

### 0.1 What is verbatim and what is reconstructed

| Part | Status |
|---|---|
| Turns 1–13 | Based on the extracted archive. Quotations are taken from that file. The assistant's long explanations are summarized by topic and key claim, not reproduced in full. |
| Sessions of 2026-11-07 and 2026-11-21 | **Reconstructed from the checkpoint summary and the updated project files.** There is no verbatim transcript in the source material. Treat these notes as a faithful summary, not as exact dialogue. |
| Student's later check answers | Recorded only through the checkpoint's description of what was corrected. The exact wording is not preserved. Do not quote it as verbatim. |

### 0.2 The cast

- **Student:** the thesis author, a master's student in NLP, new to sparse attention and learning the topic from scratch. The student's own words are marked 👤.
- **Assistant:** the AI mentor/assistant. Its explanations are marked 🤖.
- **Supervisor:** **not present in any recorded conversation.** No supervisor instruction, approval, or requirement is recorded. This is a critical gap, not an omission to be filled by assumption.

### 0.3 The three phases of the record

1. **Phase A — Conceptual mentorship (Turns 1–13, 2026-11-05/06).** The student learns what block sparse attention is, corrects several misconceptions, reads MoBA and NSA, and formulates Q1–Q3.
2. **Phase B — Literature and verification (2026-11-07).** The 18-paper literature review is built, PDFs are extracted, live dataset/model checks are run, and novelty scans are performed.
3. **Phase C — Method clarification and documentation (2026-11-21).** The Q1 block algorithm is settled, hardware reality is incorporated, model sizes are revised, teaching rounds continue, and the proposal/gap/literature files are updated to v2.

---

## 1. Chronological overview

| Turn / session | Date | Main topic | Lasting output |
|---|---|---|---|
| Turn 1 | 2026-11-05 | Orientation; what the thesis is about | Assistant asks about degree, timeline, compute, intended contribution |
| Turn 2 | 2026-11-05 | Student's first model of block sparse attention | Correction: tokens are not compressed; attention pairs are skipped |
| Turn 3 | 2026-11-05 | Comprehensive mechanism and complexity | Q/K/V math, mask formulation, static patterns, dynamic selection, O(n²·d/b) residual |
| Turn 4 | 2026-11-05 | Re-teach from zero, intuition first | Token/attention/training basics; project phases; compute reality |
| Turn 5 | 2026-11-05 | Student's second recap; block-boundary worry | Two-stage selection/reading rule; Q1–Q3 first articulated |
| Turn 6 | 2026-11-05 | How blocks are selected and “created” | Blocks fixed by slicing; selection dynamic; position/relevance/hierarchy/optimism layers |
| Turn 7 | 2026-11-05 | MoBA and NSA explained; is the idea already done? | MoBA/NSA comparison; Tier 1 done, Tier 2 open; positioning sentence |
| Turn 8 | 2026-11-06 | MoBA/NSA experiments in detail | Verified numbers; experiment menu for a Bangla thesis |
| Turn 9 | 2026-11-06 | Everything from scratch | LLM training, loss, SFT, prefill/decode, benchmarks, MoE, distillation, glossary |
| Turn 10 | 2026-11-06 | Extraction request | First version of the mentorship archive |
| Turn 11 | 2026-11-06 | Student's third recap | “Identity token” corrected to block summary; query≠prompt; safety net; O(n·k·d) |
| Turn 12 | 2026-11-06 | Terms, MoBA/NSA deep dive, benchmark contribution | Sliding window/global blocks/gate defined; benchmark-as-instrument explained |
| Turn 13 | 2026-11-06 | Archive extension | Turns 11–12 appended |
| Session S2a | 2026-11-07 | Literature review and live checks | 18-paper master review; dataset/model verification; novelty scans |
| Session S2b | 2026-11-21 | Method clarification and file update | Q1 algorithm, hardware split, 30M/125M plan, v2 proposal/gap/review |

---

## 2. Detailed turn notes

### Turn 1 — Orientation

👤 The student opens: “Can I talk to you about my thesis topic? I want to learn more about what I will be working on.”

🤖 The assistant asks for the topic, field/degree, existing knowledge, and intended contribution. It offers help with orientation, scoping, background reading, feasibility, and pitfalls.

**No research decisions.** The only lasting point is that the student self-identifies as new to the area and wants to learn before building.

---

### Turn 2 — The first mental model, and its corrections

👤 The student's first statement:

> “Current LLMs use Self attention mechanism which compares every word with every word of the context to generate relation. This causes a lot of tokens to be cost. Block sparse attention creates context blocks for example, it takes a number of words and summarises them to one word and generates token from that and then compares that to other summarised token. this way the token count is much less than self attention.”

This contains three separate claims:

1. Self-attention compares every word with every other word. **(Correct.)**
2. The cost is “a lot of tokens.” **(Wrong framing: the number of tokens does not grow; the attention matrix does.)**
3. Block sparse attention summarizes blocks into one token and compares summaries. **(Wrong: that is a different family — Perceiver, Compressive Transformer, token merging, Landmark Attention. Block sparse attention keeps all tokens and skips query–key pairs.)**

🤖 The assistant corrects all three and gives the canonical landscape:

| Family | Method | Pattern |
|---|---|---|
| Fixed patterns | Sparse Transformer (Child et al., 2019) | strided + local |
| | Longformer | sliding window + global tokens |
| | BigBird | window + random + global |
| Learned/clustered | Reformer | LSH token buckets |
| | Routing Transformer | k-means clusters |
| Query-aware, inference-time | Quest, MInference, H2O | select KV blocks per query |
| Natively trainable | MoBA (Moonshot), NSA (DeepSeek) | block mixture / hardware-aligned sparse |

**Important nuance introduced here:** MoBA uses a mean-pooled summary of a block's keys as a routing score, but the summary is used **only for selection**; the final attention runs on the block's real tokens. This nuance becomes the central correction in later turns.

**Bangla motivation introduced:** Bangla is morphologically rich, tokenizers produce more subword tokens per sentence, long-context Bangla resources are under-served, and a Bangla long-context benchmark could itself be a contribution.

**No decisions yet**, but the topic direction is clear.

---

### Turn 3 — Comprehensive mechanism and complexity

👤 The student asks for a full explanation of block sparse attention and how O(n²) becomes close to O(n).

🤖 The assistant builds the explanation in layers:

1. **Where O(n²) lives.** For input `X ∈ R^(n×d)`:
   - `Q = X·W_Q`, `K = X·W_K`, `V = X·W_V` → O(n·d²)
   - `S = Q·Kᵀ/√d` → O(n²·d)
   - `A = softmax(S)` → O(n²·d)
   - `O = A·V` → O(n²·d)
   The quadratic term is the `n×n` score matrix, not the token count.

2. **Attention as a masked operation.**
   - `O_i = Σ_j M[i,j] · softmax_{j: M[i,j]=1}(Q_i·K_j/√d) · V_j`
   - Total scores = `Σ_i k_i` → O(n·k·d), where `k` is the average number of keys attended.
   - If `k` is constant, the cost is linear in `n`.

3. **Static mask families.**
   - Sliding window: O(n·w·d), pure linear.
   - Dilated/strided: sub-quadratic, growing receptive field with depth.
   - Global tokens: still O(n) in `n`, any-to-any in two hops.
   - Random: O(n), bridges disconnected regions (BigBird).
   - Stride √n: O(n·√n) (Sparse Transformer).

4. **Why block granularity.** GPUs prefer dense tiles; token-level gather/scatter is slow. Blocks of 64–1024 tokens let each selected query-block/key-block pair run as an ordinary dense matmul. Block-sparse FlashAttention is “FlashAttention plus a tile mask.”

5. **Dynamic block selection.**
   - Quest: inference-time, page-level, min/max summaries.
   - MoBA: trainable, mean-pooled key gate, top-k blocks.
   - NSA: trainable, three branches (compressed, selected, sliding window), learned blend.

6. **The residual quadratic term.** Selection itself costs O(n²·d/b): still quadratic in form, but divided by block size `b`. With `b=1024`, it is roughly 1000× cheaper than dense attention. NSA's compressed branch reduces it further. The “linear” claim is honest only if this residual is acknowledged.

7. **Worked example.** At `n=65,536`, `b=512`, top-k=8:
   - Dense: ~4.3×10⁹ scores per head per layer.
   - Sparse: 65,536 × (512 + 4,096) ≈ 3.0×10⁸ scores → ~14× fewer.
   - At `n=4,096`, sparse saves only ~1%; at 65K, ~93%. **Sparsity only pays in the long-context regime.**

8. **Failure mode.** Sparse attention degrades exact long-distance retrieval. Remedies are hybrids: globals, random edges, compressed-then-selected branches.

9. **Reading order.** Sparse Transformer → Longformer → BigBird → FlashAttention → MoBA → NSA.

**Lasting output:** the complexity ladder and the honesty paragraph about the selection residual.

---

### Turn 4 — Re-teach from zero, intuition first

👤 The student says the math was hard without context and asks for the whole project from scratch, starting from the initial misunderstanding.

🤖 The assistant uses seven levels:

- **Level 0 — Token.** A fixed slice of text. The number of tokens never grows; attention consumes computation, not tokens.
- **Level 1 — Attention.** Query (“what I am looking for”), Key (“what I advertise”), Value (“what I hand over”). Scores → softmax → weighted blend of Values.
- **Level 2 — O(n²).** Every token compares with every other; doubling context quadruples comparisons. The KV cache also grows with context.
- **Level 3 — The sparsity observation.** Trained models put most attention weight near zero; a few nearby tokens and “heavy hitters” dominate. Sparse attention stops paying for conversations that matter little.
- **Level 4 — Block sparse attention.** Nothing is summarized into one token. All tokens remain. Whole blocks of conversations are skipped. Blocks are the granularity of skipping, not a compression of content.
- **Level 5 — Where the summary intuition is right.** Modern methods use per-block summaries as a **directory**, not as the content. Flow: flip through the index → pick chapters → read the actual pages.
- **Level 6 — Complexity ladder.** Dense: n comparisons per token. Block sparse: b·k + b, constant. Block scoring: n/b per token, still quadratic but with a small constant.
- **Level 7 — The project.** Phase 0 foundations; Phase 1 toy reproduction (~10–30M params on Bangla text, dense vs static block-sparse); Phase 2 dynamic selection (MoBA/NSA-style); Phase 3 Bangla contributions (benchmark, attention analysis, scaling plot). Compute reality check: a 30–125M model on 1–3B tokens needs roughly one good GPU for days-to-weeks; with less compute, inference-time selection is the fallback.

**Note:** the Phase 1 data suggestion here was “Bangla Wikipedia dump + OSCAR/mC4 Bangla.” This is **superseded** by the later IndicCorp v2 + VĀCASPATI decision (D-22, D-23, D-25).

**Lasting output:** the two-stage directory/reading intuition and the first project phases.

---

### Turn 5 — Second recap, the block-boundary worry, and Q1–Q3

👤 The student gives a long recap:

> “...instead of comparing each tokens with every other tokens, the mechanism creates blocks of tokens. these blocks represent a summary of the tokens inside the blocks... the model then compares the query token with the blocks which are closest to the query and then generates a value...”

The student then raises a genuine worry: if blocks are arbitrary, a relevant word may be separated from the words it needs. Example: “I will be going to school so I can study and play” might be cut into “I will be” / “going to school” / “so I can study” / “and play.”

🤖 The assistant scores the recap at ~80% and makes five corrections:

1. **Blocks are containers, not summaries.** Two-stage rule:
   - **Stage A (selection):** cheap per-block summaries rank blocks.
   - **Stage B (attention):** the output is always computed from the real tokens inside the selected blocks.
   - “Summaries never generate values. They only decide where to look.”
2. **Complexity is O(n·k·d), not O(n·d).** `k` = blocks per token, constant. The selection stage costs O(n²·d/b).
3. **“Closest” is ambiguous.** If it means sequence position, that is the old local-window trick. Dynamic selection means most relevant by **content**, which may be 30,000 tokens away.
4. **“User sends a query” conflates two meanings.** The user's message is the prompt. A Query is computed for every token in the context, every forward pass, including during training.
5. **The block-boundary worry has the wrong address.** The field's answer is not to build semantically better blocks; it is to let each query choose blocks by content over arbitrary distances, while coverage tricks (overlap, global tokens, random blocks, depth) guarantee reachability.

The assistant explains why semantically clustered blocks (Reformer/Routing Transformer) lost to contiguous-block selection: scattered memory access breaks the hardware contract, and training is less stable.

**Q1–Q3 emerge here for the first time:**

- **Q1:** Do sentence/clause-boundary-aligned blocks improve perplexity or long-context retrieval on Bangla versus arbitrary fixed-size cuts?
- **Q2:** Does content-based selection (MoBA-style) eliminate boundary sensitivity, making aligned blocks unnecessary?
- **Q3 (stretch/novel):** Does Bangla's morphology and free word order shift where attention mass concentrates — does Bangla “want” different sparsity patterns than English?

The assistant also gives the “on Bangla” scoping: the mechanism is language-agnostic; Bangla means corpus, tokenizer, training, and evaluation.

**Lasting output:** Q1–Q3 and the two-stage rule.

---

### Turn 6 — How blocks are selected and “created”

👤 The student asks: how does block sparse attention know which blocks to select, and how are blocks created dynamically? (No full math.)

🤖 The assistant's key correction:

> “Are the blocks created dynamically? No — and this is the key correction to your mental model. Blocks are always fixed, contiguous, equal-sized chunks cut from the sequence... What's dynamic is not how blocks are formed but which ones each token asks to read.”

The explanation has four selection layers:

- **Layer A — position rules.** Own block, neighbors, every h-th block, global tokens. No learning.
- **Layer B — relevance scoring (MoBA).** Each block's mean Key is a “name tag.” Each query compares itself to all tags; top-k win. The scoring is learned, not programmed. Relevance is by content, not distance.
- **Layer C — hierarchical zoom (NSA).** A coarse “map” of the document is scored first; then fine blocks are opened. Map → neighborhood → street.
- **Layer D — optimism-based estimates (Quest).** Each block stores its strongest possible match; a query skips blocks whose upper bound is too low.

The assistant then explains why selection mistakes are recoverable: the local window is always on, global blocks are reachable, depth allows later layers to correct, top-k gives redundancy, and training teaches recovery.

**Query lifecycle example:** the token নদী (river) projects a Query, gets its own block and neighbors, scores block tags, selects far-away water-related blocks, reads their real tokens, and rewrites its representation. Its audience is a fixed handspan regardless of document length.

**Lasting output:** “Blocks are cut with a ruler; selection is a learned matchmaker.”

---

### Turn 7 — MoBA and NSA explained; is the thesis already done?

👤 The student asks for a clear explanation of MoBA and NSA and whether the thesis idea is already done.

🤖 MoBA:

- Problem: full attention versus lossy linear variants.
- Recipe: fixed blocks; own block always readable; mean-Key tag; top-k gate; exact attention on real tokens; causal gate; no new parameters.
- Evidence: 15B-scale training, quality matching full attention, strong length extrapolation, deployment in Kimi (announced).
- One-liner: “MoE routing, but for shelves.”

🤖 NSA:

- Two accusations: bolted-on sparsity does not teach the model; token-level sparsity wastes the GPU.
- Three branches: compressed coarse view, selected exact blocks, sliding window; learned blend.
- Evidence: 27B model, matches/beats dense, ~9× faster prefill and ~11× faster decode at long contexts; distillation from a dense model is possible.
- Production lineage: DSA in DeepSeek-V3.2.

**“Has it been done?” — the three-tier answer:**

- **Tier 1 — the mechanism:** yes, done by Moonshot and DeepSeek at 15–27B scale. It is reference literature, not competition.
- **Tier 2 — the thesis as scoped:** no, not to the assistant's knowledge. Nobody has trained small block-sparse models on Bangla, built a Bangla long-context benchmark, or run the linguistic ablations.
- **Tier 3 — honesty caveat:** absence of evidence is not proof. The student must search arXiv, ACL Anthology, Semantic Scholar, and Papers with Code, and ask the advisor about unpublished group work.

**Positioning sentence:**

> “The block-sparse attention mechanism is established state of the art, validated at frontier scale in English/multilingual settings. This thesis performs the first systematic adaptation, training, and evaluation of block sparse attention for Bangla — including the construction of the first Bangla long-context evaluation suite — and investigates whether the sparsity decisions transfer to a morphologically rich, relatively low-resource language.”

This sentence is later narrowed because bnContextQA exists (D-37).

---

### Turn 8 — The papers through their experiments

👤 The student asks for detailed explanations with examples, not just steps.

🤖 The assistant fetches both papers live and explains them experiment by experiment.

**Evaluation vocabulary introduced:**

- LM loss / validation loss.
- Trailing LM loss (loss on the last tokens of long documents).
- NIAH (needle in a haystack), scored as a depth × length heatmap.
- RULER / LongBench (multi-value needles, multi-hop QA, passage retrieval, code).
- MMLU, GSM8K, BBH, MBPP (general capabilities).
- Speed/timing (forward, backward, decode memory traffic).

**MoBA experiments:**

1. **Scaling law:** five model sizes (568M, 822M, 1.1B, 1.5B, 2.1B), each at its compute optimum (~10–37B tokens), 8K context, B=512, top-3 → 81% of attention pairs skipped. Validation loss within 0.001 of full attention at every size.
2. **Granularity ablation:** at 32K and fixed 75% sparsity, compare 8 blocks/pick 2, 16/4, 32/8, 64/16, 128/32. More, smaller blocks win; the coarsest config is measurably worse (~0.01 loss gap). **This is the direct ancestor of Q1.**
3. **Hybrid:** 90% MoBA → 10% full attention matches pure dense trailing loss with no loss spike. SFT underperforms with sparse layers because prompt-token loss masking constrains gradient flow; keeping the last few layers full fixes it.
4. **Deployment:** Llama-3.1-8B extended to 1M context, B=4096, top-12, 29 MoBA layers + last 3 full. MMLU 0.4903 vs 0.4904; GSM8K 0.7278 vs 0.7142; LongBench 0.4828 vs 0.4821; RULER@128K 0.7818 vs 0.7849 at 62% sparsity; NIAH green to 1M; 6.5× prefill at 1M, 16× at 10M.

**NSA experiments:**

0. **Why retrofit is not enough:**
   - Phase restriction: H2O speeds decode but not prefill; MInference speeds prefill but not decode.
   - GQA collision: if each head picks its own blocks, the group reads the union, so memory traffic barely drops.
   - Information argument: the top 20% of attention covers only ~70% of score mass; pruning destroys precise signals.
1. **Pretraining loss:** sparse from scratch on 270B tokens; loss consistently below dense.
2. **General benchmarks:** better on 7 of 9; GSM8K +0.034, DROP +0.042, BBH +0.024; MMLU ~tied.
3. **NIAH at 64K:** perfect at every depth × length.
4. **LongBench staircase at equal 2,560-token budget:** H2O 0.303 < InfLLM 0.383 < Quest 0.392 < Exact-Top 0.423 < Full 0.437 < NSA 0.469.
5. **Long chain-of-thought:** after R1 distillation, AIME24 0.121 vs dense 0.046 at 8K generation.
6. **Speed:** 9.0× forward, 6.0× backward at 64K; decode reads 5,632 token-equivalents instead of 65,536 → ~11.6×.

**Experiment menu for the Bangla thesis:**

1. Mini scaling law: dense vs block-sparse at 2–3 sizes on Bangla.
2. Trailing LM loss on long Bangla documents.
3. Bangla NIAH benchmark (depth × length).
4. Granularity ablation: block size sweep plus the novel sentence-aligned arm.
5. Speed table on the actual GPU.
6. Optional retrofit-vs-native mini comparison.

**Note:** the menu says “30–100M params” here; the later plan settles on 30M/125M (D-16).

---

### Turn 9 — Everything from absolute scratch

👤 The student says the numbers and resources are not enough; they need the underlying concepts explained from the beginning.

🤖 The assistant builds a ladder:

1. **What a language model is.** It predicts a probability for every next token; softmax turns scores into percentages.
2. **Training.** Show all tokens except the last; measure `loss = −log(probability of the correct token)`; nudge weights by gradient descent. Validation loss is the fair test on unseen text. Trailing loss isolates long-context ability. Scaling laws show loss falling predictably with scale.
3. **SFT.** Fine-tuning on prompt → answer pairs; loss is counted only on answer tokens. Long-context adaptation extends the position encoding (RoPE/YaRN).
4. **Inference.** Prefill reads the prompt (compute-heavy); decode generates one token at a time and re-reads the KV cache (memory-bandwidth-heavy). At 64K, attention is 70–80% of decode latency.
5. **Benchmarks.** MMLU, GSM8K, BBH, HumanEval/MBPP, DROP, NIAH, RULER, LongBench, AIME; 5-shot vs 0-shot; calibration (0.001 is noise, 0.01 small, 0.03+ real).
6. **MoE and distillation.** Many experts, a router fires a few per token; a teacher model generates training traces for a student.
7. **MoBA as a plain story.** Five-size calibration; 32K trailing-loss experiment; granularity ablation; hybrid; 1M deployment.
8. **NSA as a plain story.** Two accusations; map/shelves/window; blend gate; 270B-token training; LongBench staircase; AIME; speed.
9. **Glossary.** Token, vocab, LM loss, validation loss, trailing loss, scaling law, pretraining, SFT, long-context adaptation, prefill/decode, KV cache, MoE, distillation, benchmark, NIAH, pass@1.

**Checkpoint questions:** What does a trailing-loss gap measure? Why can loss be computed only on answer tokens during SFT, and why did that hurt sparse layers? Why does sparse attention speed up decoding more than prefilling?

**Lasting output:** the beginner glossary and the prefill/decode memory-bandwidth explanation.

---

### Turn 10 — Extraction request

👤 The student asks to extract the conversation into a Markdown file.

🤖 The assistant produces the archive and a quick-reference index:

- Corrected understanding: tokens do not shrink; attention pairs do; summaries are for selection only; “dynamic” applies to selection, not re-segmentation.
- Q1–Q3.
- Load-bearing papers: Sparse Transformer, Longformer, BigBird, FlashAttention, Quest, MoBA, NSA.
- Concrete experiment menu (six items).
- Open to-do: verify via searches, ask the advisor, confirm compute budget and timeline, then draft the proposal.

**Note:** the Quest ID in this index is 2406.10747, which is later corrected to 2406.10774 (S-08).

---

### Turn 11 — Third recap and five precision fixes

👤 The student recaps:

> “...Each block has a number of token inside and has an identity token. So when the user sends a prompt, the token is not compared with every token of the context but rather compared with the identity token of each block and then when done comparing, the top k blocks are selected and the token is compared to all the tokens inside that block to generate a value. The complexity... is reduced to O(n.d.k)... My unique thesis proposal is to implement this mechanism in Bengali language to reduce computational cost.”

🤖 The assistant says this is meaningfully better — the “summarize into one token” misconception is gone and the two-stage routing/reading structure is right — then makes five fixes:

1. **“Identity token” → block summary / name tag.** MoBA's tag is the mean of the block's Keys, computed on the fly, no learned parameters, not a token in the sequence. NSA uses learned pooled coarse tokens. Landmark Attention is the different family that inserts an actual token per block.
2. **“When the user sends a prompt” →** the user's message is the prompt, not the Query. A Query is computed for every token in the context, every forward pass, including during training.
3. **The recap omitted the always-on safety net.** Own block always attended (MoBA), sliding window always on (NSA), global/hub blocks reachable, depth recovers wrong guesses.
4. **Write the complexity precisely:** O(n·k·d), where k is tokens attended per token and is constant independent of n. The selection stage costs O(n²·d/b). If k grows with n, you are back to quadratic.
5. **“Unique proposal is to implement this in Bengali” needs unpacking.** The mechanism is language-agnostic. “For Bangla” means corpus + tokenizer + training + evaluation. The novelty is the first systematic adaptation/evaluation, the first Bangla long-context benchmark, and the linguistic ablations Q1–Q3. Verify “first” by search before writing it.

The assistant gives the corrected paragraph that later becomes the proposal's framing.

---

### Turn 12 — Terms, MoBA/NSA deep dive, and the benchmark contribution

👤 The student asks about three terms (gate, global blocks, sliding window), wants MoBA/NSA explained again, asks whether MoBA is exactly their described mechanism, and does not understand the second contribution (the benchmark).

🤖 **The three terms:**

- **Sliding window.** Every token always reads the last `w` tokens. Cheap, linear, local. Blind beyond `w`; far information can only arrive through depth. MoBA's own block is a form of this; NSA uses a 512-token window.
- **Global blocks.** Designated hub blocks everyone can read. Any token can reach any other in two hops through a hub. Longformer/BigBird use global tokens; NSA forces 1 start-of-document block + 2 local blocks into its selection.
- **Gate — two senses.**
  1. **Routing/selection gate:** scores blocks and picks top-k (MoBA). Learned, MoE-style.
  2. **Blending gate:** mixes the outputs of several branches (NSA's three readers).
  - “Ungated” means always-on by rule, never scored.

🤖 **MoBA verdict:** the student's recap is “~90% yes.” MoBA = the described mechanism + own-block rule + causal discipline + renormalized exact reading + the empirical proof at scale. The four experiments: five-size scaling, granularity ablation, hybrid/SFT, 1M deployment.

🤖 **NSA from zero:** two accusations; three readers (compressed map ~6,250 coarse tokens for 100K; selected top-16 blocks of 64 tokens with 1 start + 2 local forced; 512-token window); blend gate; GQA head-group-shared selection; hardware contiguity. Evidence: loss below dense over 270B tokens; 7/9 general benchmarks better; NIAH 64K all green; LongBench staircase; AIME 0.121 vs 0.046; ~9× forward / ~11.6× decode at 64K.

🤖 **Contribution 2 explained:** a benchmark is a standardized exam with an automatic grader. NIAH/RULER/LongBench are English-only, so the question “can a model find a fact buried 80K tokens deep in a Bengali document?” cannot currently be measured. Building the instrument means: Bangla filler text at controlled lengths; planted Bangla needles (names, dates, magic numbers, multi-hop pairs); automatic scoring; depth × length sweep; release dataset + scorer + harness.

Why it is a thesis contribution:

1. You cannot measure Q1–Q3 without it.
2. Benchmarks are first-class NLP publications.
3. First-mover value for Bangla long-context work.

Scope guard: NIAH measures exact long-range retrieval — the capacity sparse attention most endangers — not general understanding.

**Synthesis:** sliding window = local reader; global blocks = notice boards; gate = allocator; MoBA = flat directory; NSA = hierarchy + safety net; the benchmark is the measuring instrument.

---

### Turn 13 — Archive extension

👤 The student asks to update the Markdown file with the current chat.

🤖 The assistant appends Turns 11–12 and writes the extension quick-reference index. This is the end of the original archive (2026-11-06).

---

## 3. Post-archive session S2a — 2026-11-07: literature and verification

**Provenance:** reconstructed from the updated `literature-review-master.md`, `gap-analysis-and-dataset-plan.md`, and the checkpoint summary. No verbatim transcript.

### 3.1 What was built

- **18 papers collected as PDFs** in `Literature/`, extracted to plain text in `Literature/_extracted/` with an extraction script.
- **`literature-review-master.md`**: per-paper cards with problem, method, setup, verified headline numbers, “cite it for,” thesis relevance, gaps, and a pointer to the source `.txt`.
- **Five clusters:**
  1. Fixed-structure sparse attention (BigBird, Reformer, Routing Transformer).
  2. Training-free inference sparsity (H2O, MInference, Quest).
  3. Natively trainable block-sparse (NSA, MoBA).
  4. Long-context benchmarks (LongBench, RULER, OneRuler, bnContextQA).
  5. Bangla infrastructure and linguistics (BNLP, KUMono, IJIDM, BengaliBPE, BanglaByT5).
- **Gap register G1–G8** and a dataset plan with roles, sources, and status.
- **Novelty audit §3.6:** Claim A defensible with caveats; Claim B pre-empted in broad form by bnContextQA; Claim C the strongest novelty.

### 3.2 Live checks recorded

- **IndicCorp v2:** ✅ CC-0; `ben_Beng` ~29.6M rows; 275 GB total corpus.
- **VĀCASPATI:** ✅ MIT license; ⚠️ gated (login + accept conditions); 337 MB.
- **bnContextQA:** ✅ public repo `github.com/labiba02/bnContextQA` (data/ + scripts/); ⚠️ no license file.
- **TituLLM:** ✅ official org `hishab`; `titulm-llama-3.2-{1b,3b}-v{1.0,1.1,2.0}`; paper arXiv:2502.11187; context 4096; Llama-3.2 Community License; 37B Bangla tokens; vocab 170k.
- **SlimPajama-627B:** ⚠️ HTTP 401 via tool; browser check still owed; fallback `allenai/c4`.
- **Short-context suite:** ✅ hishab public: boolq_bn (15,942 examples), commonsenseqa-bn, openbookqa-bn, piqa-bn.

### 3.3 arXiv novelty scans

| Query | Result |
|---|---|
| `all:"Bengali" AND all:"sparse attention"` | 0 results ✅ |
| `all:"Bangla" AND all:"sparse attention"` | 0 results ✅ |
| `all:"Bengali"/"Bangla" AND all:"long context"` | 1 result: BARD10 (arXiv:2511.08085, authorship attribution, Nov 2025; defers long-context Bangla benchmarks → supports, does not preempt) |
| `all:"Indic" AND all:"sparse attention"` | 47 incidental hits; none language-focused (HyScale, INTRA, LLSA, Louver, LoSA, MC-Sparse, etc.) |

**Caveat:** arXiv API metadata search is non-exhaustive. A manual ACL Anthology/Google Scholar pass is still required.

### 3.4 M0 proposal draft

The assistant produced `thesis-proposal.md` with:

- working title,
- problem statement,
- Q1–Q3,
- Claims A–C,
- core definitions,
- method and block-formation spec,
- RULER-Bn design,
- corpus plan,
- M0–M9 modules,
- timeline,
- risk register,
- verification log,
- bnContextQA email draft,
- “two-stage rule” paragraph.

---

## 4. Post-archive session S2b — 2026-11-21: method clarification and v2 files

**Provenance:** reconstructed from the checkpoint summary and the v2 files. No verbatim transcript.

### 4.1 Teaching rounds completed

The checkpoint records that the following topics were taught and discussed:

1. **Q1 block-boundary logic** — block formation versus dynamic selection; why the aligned arm needs whole sentences; the greedy accumulation rule.
2. **Weights versus attention matrices** — weights are stored after training; attention matrices are computed fresh every forward pass; the model does not “know” blocks or sentence boundaries.
3. **The forward pass** — tokens → embeddings → layers → next-token distribution; training adds loss, backward pass, and weight updates.
4. **Q3 attention statistics** — three measurements: attention-mass concentration, heavy-hitter behavior, and per-head pattern shapes.
5. **Chatbot/application framing** — the thesis is a research prototype, not a production chatbot.
6. **Parameters versus context length** — parameters are learned numbers, not token memory; context length is the maximum tokens visible in one forward pass.
7. **Model/dataset/GPU relations** — model size, data size, and hardware constraints are coupled; a 12 GB GPU limits model size, batch size, and context.
8. **Home-vs-lab pipeline** — home PC for preprocessing/toy runs; lab PC for main training.

### 4.2 Corrections to the student's check answers

The checkpoint records three specific corrections. These are important because they show what the student had misunderstood at the end of the teaching rounds:

| Student's answer / assumption | Correction |
|---|---|
| Confused block **formation** with block **selection**. | Formation is fixed before any query exists (ruler cut or sentence-aligned greedy). Selection is dynamic: each query picks top-k blocks. Q1 changes formation; selection stays dynamic in both arms. |
| Thought parameters store token memory (“30M parameters = memory slots for tokens”). | Parameters are learned numbers storing compressed statistical patterns. They are not one-token-per-parameter memory. Context length is a separate limit on tokens visible in one forward pass. |
| Thought an oversized sentence should be split mid-sentence to fit the block ceiling. | The sentence is the atomic unit. A sentence longer than 614 tokens becomes its own **oversized block**; it is not split mid-sentence. |

### 4.3 Decisions settled in this session

- **Q1 algorithm:** greedy accumulation, target 512, tolerance ±20% → [410, 614], whole sentences, oversized sentence becomes its own block. (D-08)
- **Matching:** compare arms at the same average block size and tokens attended; report the distribution. (D-09)
- **Models:** 30M and 125M parameters, 2–4B tokens, 8K context. (D-16, D-17)
- **Hardware:** home GTX 1660 for preprocessing/toy; lab RTX 3060 for six main runs, 6–7 hours/day. (D-20)
- **Scope:** research prototypes, not a chatbot. (D-36)
- **Q3:** three statistics — concentration, heavy hitters, per-head shapes. (D-05)
- **Dataset:** IndicCorp v2 primary; VĀCASPATI long-document complement; SlimPajama/C4 control pending. (D-22 to D-24)

### 4.4 Files updated

The assistant updated three parent-folder files to v2 on 2026-11-21:

- `thesis-proposal.md` — Draft v2 with the new method, hardware, compute ladder, definitions, and verification log.
- `gap-analysis-and-dataset-plan.md` — updated tiers, G1 spec, hardware roles, and a new Part 5 with the Q1 implementation spec.
- `literature-review-master.md` — updated §0 framing, §6 “Method clarifications,” and the Q1 specification.

The conversation archive itself was intentionally left untouched as a historical record.

---

## 5. Quote bank — the student's own formulations

These quotations are useful for the thesis introduction and for understanding how the research question emerged. They are the student's words, not the assistant's.

### 5.1 The initial misconception (Turn 2)

> “Block sparse attention creates context blocks for example, it takes a number of words and summarises them to one word and generates token from that and then compares that to other summarised token. this way the token count is much less than self attention.”

**Status:** corrected. Blocks are containers; token count does not shrink; summaries are for selection only.

### 5.2 The block-boundary worry (Turn 5)

> “Now creating these blocks could result in not taking the suitable word inside a block that is relevant to the other words. for example, take the sentence ‘I will be going to school so I can study and play’. now the blocks may be ‘I will be’ and ‘going to school’ and ‘so I can study’ and ‘and play’. this makes the blocks unsuitable for token comparison. therefore I need to find a way to dynamically create the blocks so the correct contexts are inside a specific block.”

**Status:** the worry is valid but the proposed solution (dynamic semantic blocks) is not the modern approach. The thesis turns the worry into Q1 (sentence-aligned vs ruler-cut) and Q2 (does selection absorb boundary sensitivity).

### 5.3 The third recap (Turn 11)

> “Each block has a number of token inside and has an identity token. So when the user sends a prompt, the token is not compared with every token of the context but rather compared with the identity token of each block and then when done comparing, the top k blocks are selected and the token is compared to all the tokens inside that block to generate a value.”

**Status:** structurally correct; terminology corrected (“identity token” → block summary; “user prompt” → Query computed per token).

### 5.4 The final corrected formulation (Turn 11, assistant's paragraph, adopted as the thesis framing)

> “Current LLMs use exact self-attention: each token computes a Query and is compared against every other token's Keys, then blends their Values — O(n²·d), per layer per head. Block sparse attention keeps this math exact but partitions the sequence into fixed, contiguous, equal-sized blocks. Each block has a cheap summary (MoBA: mean-Key vector; NSA: learned pooled coarse tokens) used for **selection only**. Every token's Query is scored against all block summaries; the top-k blocks are chosen — with the token's own block (and a local window) always attended ungated, plus global blocks for reachability. Exact attention then runs over the real tokens inside the chosen blocks. With k constant, cost is O(n·k·d), linear in n (selection adds O(n²·d/b), a heavily discounted residual). The mechanism is language-agnostic; this thesis performs its first adaptation to Bangla — where morphology yields long token sequences and no long-context benchmark exists — contributing the first Bangla long-context evaluation suite and testing linguistically-aligned block boundaries (Q1–Q3).”

**Status:** current conceptual framing, with the Claim B caveat that the benchmark is narrowed to synthetic retrieval and “first” claims are provisional.

---

## 6. Corrections ledger

This table records every important misconception or outdated statement and where it was corrected. It is the fastest way to understand the intellectual history.

| # | Original statement | Correction | Where corrected |
|---|---|---|---|
| 1 | Block sparse attention summarizes blocks into one token, reducing token count. | Tokens are not compressed; the attention score matrix is reduced by skipping query–key pairs. Summaries are used only for selection. | Turn 2, Turn 4, Turn 5 |
| 2 | The cost is “a lot of tokens.” | The cost is the O(n²) pairwise comparison matrix, plus the KV cache. Token count is fixed by the input. | Turn 2, Turn 4 |
| 3 | Blocks are created dynamically by meaning so related words stay together. | Block formation is fixed (ruler cut or sentence-aligned greedy); selection is dynamic. Semantic clustering is a different family (Reformer/Routing Transformer). | Turn 6, Turn 11, D-10 |
| 4 | The model compares the user's query to blocks. | A Query is computed for every token in the context, every forward pass; the user prompt is not the Query. | Turn 5, Turn 11 |
| 5 | Complexity is O(n·d). | Correct form is O(n·k·d) with k constant, plus the selection residual O(n²·d/b). | Turn 5, Turn 11 |
| 6 | A block summary generates the output value. | Output values always come from exact attention over the real tokens in the selected blocks. | Turn 5, Turn 11 |
| 7 | The model “knows” blocks and sentence boundaries. | Weights store statistical patterns; blocks are a slicing rule applied to the input at runtime. | 2026-11-21 teaching round; research_foundations §5 |
| 8 | 30M parameters = memory slots for 30M tokens. | Parameters are learned numbers, not token memory. Context length is a separate limit. | 2026-11-21 teaching round; research_foundations §4 |
| 9 | An oversized sentence should be split mid-sentence to fit the block ceiling. | The sentence is atomic; a sentence longer than 614 tokens becomes its own oversized block. | 2026-11-21 teaching round; D-08 |
| 10 | Q1 changes block selection. | Q1 changes block formation. Selection remains dynamic in both arms. | 2026-11-21 teaching round; D-10 |
| 11 | The thesis builds a Bangla chatbot. | The models are research prototypes; the thesis measures quality-versus-compute. | 2026-11-21 teaching round; D-36 |
| 12 | “First Bangla long-context benchmark.” | Narrowed to first Bangla synthetic long-range retrieval benchmark; bnContextQA covers natural QA at ≤5.3K. | Novelty audit; D-37 |
| 13 | Quest arXiv ID 2406.10747. | Correct ID 2406.10774. | Literature review; S-08 |
| 14 | NSA trained on 260B tokens. | §4.1 says 270B; cite 270B and note the discrepancy. | Literature review; S-09 |
| 15 | MoBA speedups apply to generation. | MoBA evaluates generation with full attention; quote prefill-side speedups. | Literature review; S-10 |
| 16 | A 30–125M model needs an A100/RTX 4090. | The plan uses an RTX 3060 with checkpointing; the estimate was uncalibrated. | D-20, D-21; M1 |
| 17 | Q3 is a stretch question. | Q3 is a core research question with a fallback. | D-05, D-45 |
| 18 | Use Wikipedia + OSCAR/mC4 for pretraining. | Use IndicCorp v2 + VĀCASPATI; avoid OSCAR/mC4 for the controlled experiment. | D-22, D-23, D-25 |
| 19 | Replicate MoBA at 0.3–1.5B parameters. | Core plan is 30M/125M; 0.3–1.5B is optional stretch. | D-16, D-19, S-02 |
| 20 | 0.5B primary, 8–12B tokens. | Superseded by 30M/125M and 2–4B tokens. | D-16, D-17, S-03 |

---

## 7. Decision trace — where each major decision came from

| Decision | First appearance | Finalized / revised | Current status |
|---|---|---|---|
| Topic: block sparse attention for Bangla | Turn 2 (student) | Throughout | LOCKED |
| Q1 boundary alignment | Turn 5 (student's worry + assistant framing) | 2026-11-21 algorithm | LOCKED question / WORKING design |
| Q2 selection absorption | Turn 5 | 2026-11-21 | WORKING, design gap |
| Q3 forensics | Turn 5 | 2026-11-21 | WORKING, fallback |
| MoBA as primary mechanism | Turn 7 | 2026-11-21 | WORKING |
| Three arms | Turn 7/8 experiment menu | 2026-11-21 | WORKING |
| 512/top-3/8K | Turn 8 (MoBA scaling) | 2026-11-21 | WORKING |
| 30M/125M | Turn 4 (30–125M mention) | 2026-11-21 | WORKING |
| 2–4B tokens | 2026-11-21 | 2026-11-21 | WORKING |
| Home/lab split | 2026-11-21 | 2026-11-21 | LOCKED constraints |
| IndicCorp v2 | 2026-11-07 | 2026-11-21 | LOCKED student intent |
| VĀCASPATI | 2026-11-07 | 2026-11-21 | WORKING |
| RULER-Bn | Turn 8/12 idea | 2026-11-21 | WORKING |
| Claim narrowing | 2026-11-07 novelty audit | 2026-11-21 | WORKING |
| Research-prototype scope | 2026-11-21 | 2026-11-21 | LOCKED |
| M0–M9 roadmap | 2026-11-21 | 2026-11-21 | WORKING |

---

## 8. What is missing from the archive

This section exists so that no future reader mistakes the archive for a complete record.

1. **No supervisor conversation.** There is no record of the advisor's feedback, approval, constraints, or preferred thesis format.
2. **No verbatim transcript of the 2026-11-07 and 2026-11-21 sessions.** Only the checkpoint summary and the updated files survive.
3. **No exact wording of the student's later check answers.** The corrections are recorded, but not the student's original sentences.
4. **No measurements.** No tokens/sec, no memory usage, no dataset token counts, no training curves.
5. **No code.** No implementation, no repository, no environment lockfile.
6. **No license acceptance evidence.** VĀCASPATI access is still gated; the terms at acceptance time are not recorded.
7. **No bnContextQA author response.** The email is drafted, not sent.
8. **No manual novelty search.** The arXiv scans are not a substitute.
9. **No final model configuration.** Layers, heads, `d_model`, batch size, learning rate, and seeds are all open.
10. **No defense date or institutional deadline.** The timeline is relative.

---

## 9. How to use this archive correctly

- Use it to understand **why** a decision was made, not to override `decision_log.md`.
- Use the quote bank for the thesis introduction, but verify the exact wording against the original archive before quoting.
- Use the corrections ledger when writing the “limitations” or “methodology” chapter; it shows which naive designs were considered and rejected.
- Do not treat the assistant's explanations as peer-reviewed facts. Where a number matters, follow the citation into `literature_review.md` and the source paper.
- Do not treat the reconstructed post-archive notes as verbatim. If exact wording matters, ask the student or re-run the session.

---

*End of conversation archive. For the current plan, read `decision_log.md` and `project_roadmap.md`.*
