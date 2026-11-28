# Literature Review — Block Sparse Attention for Bangla

**Compiled:** 2026-11-21
**Papers in the core set:** 18
**Source PDFs:** `../Literature/`
**Extracted text:** `../Literature/_extracted/`
**Companion documents:** `research_foundations.md` · `methodology.md` · `open_questions.md`

---

## 1. Scope and method

This review covers the 18 papers collected for the thesis. Each paper was read from its source PDF, converted to text, and its headline numbers were checked against the extracted text during the review pass. The per-paper cards below record:

- the problem the paper addresses,
- the method,
- the experimental setup,
- the headline numbers (as reported by the paper),
- what the thesis can cite the paper for,
- the paper's relevance to this thesis,
- the gaps it leaves open,
- the source text file.

The review is organized into five clusters:

1. **Fixed-structure sparse attention** — Reformer, Routing Transformer, BigBird.
2. **Training-free inference sparsity** — H2O, MInference, Quest.
3. **Natively trainable block-sparse attention** — NSA, MoBA.
4. **Long-context benchmarks** — LongBench, RULER, OneRuler, bnContextQA.
5. **Bangla infrastructure and linguistics** — BNLP, KUMono, IJIDM morphology, BengaliBPE, BanglaByT5.

A sixth section records related work that is referenced but **not** in the 18-paper core set, with explicit verification status. A final section gives the bibliography and citation corrections.

### 1.1 Evidence labels

- ✅ **VERIFIED (project-level):** the paper's PDF was read and the number was checked against the extracted text. This does not mean the number was independently reproduced.
- 📚 **REPORTED:** the paper reports the number; it is quoted as the paper's claim.
- ⚠️ **UNVERIFIED:** metadata or claim not checked against a primary source in this project.
- ❓ **OPEN:** a question the literature does not answer.

### 1.2 What this review does not claim

- It does not claim to be an exhaustive survey. It is a curated set of 18 papers plus related work.
- It does not claim that every number is independently replicated.
- It does not claim that the “first” claims are proven. Absence of evidence in this set is not proof of absence. A manual ACL Anthology / Google Scholar / Semantic Scholar search is still required (`open_questions.md` §2, Group B).

---

## 2. Master index

| # | Paper | ID / venue | Family | Load-bearing for | Number to quote |
|---|---|---|---|---|---|
| 1 | Reformer | arXiv:2001.04451 · ICLR 2020 | Content-based sparse (hash) | Related work; Q2 lineage | O(L·log L) LSH attention |
| 2 | Routing Transformer | arXiv:2003.05997 · 2020 (Google) | Content-based sparse (clustering) | Q2 ancestor; ablation template | WikiText-103 ppl 15.8 vs 18.3 |
| 3 | BigBird | arXiv:2007.14062 · NeurIPS 2020 | Structural sparse (global+random+window) | Structural baseline + theory | SOTA: NQ-LA 77.7, TriviaQA-Ver. 90.8, WikiHop 82.3 |
| 4 | FlashAttention | arXiv:2205.14135 · NeurIPS 2022 | Exact attention, IO-aware | Implementation backbone | 15% e2e BERT-large; 3× GPT-2@1K; 2.4× LRA |
| 5 | H2O | arXiv:2306.14048 · NeurIPS 2023 | KV-cache eviction (inference) | Q3 premise (concentration) | >95% of attention is sparse; 20% budget ≈ full |
| 6 | MInference | arXiv:2407.02490 · NeurIPS 2024 | Prefill pattern sparsity | Q3 per-head patterns; kernels | 10× prefill @1M; block-sparse-only collapses (18.7 vs 38.8) |
| 7 | Quest | **arXiv:2406.10774** · ICML 2024 | Training-free query-aware page selection | Q2 training-free baseline | 7.03× self-attention; 2.23× e2e |
| 8 | NSA | arXiv:2502.11089v2 · 2025 (DeepSeek) | Natively trainable block-sparse | Main recipe + comparison protocol | LongBench 0.469 > Full 0.437; AIME 0.121 vs 0.046 |
| 9 | MoBA | arXiv:2502.13189 · 2025 (Moonshot) | Trainable top-k block attention | Primary method for the thesis | RULER@128K 0.7818 vs 0.7849 (Full) |
| 10 | LongBench | arXiv:2308.14508 · 2023 (Tsinghua/Zhipu) | Real-text long-context benchmark | Benchmark gap (no Bengali) | 21 tasks, EN+ZH, 4,750 instances |
| 11 | RULER | arXiv:2404.06654 · COLM 2024 | Synthetic long-context benchmark | Benchmark blueprint | Effective ≪ claimed context (LongChat 32K→<4K) |
| 12 | OneRuler | arXiv:2503.01996 · COLM 2025 | Multilingual synthetic benchmark | Benchmark gap (no Bengali); design | Low/high-resource gap 11%@8K → 34%@128K |
| 13 | bnContextQA | 2025.banglalp-1.29 · BLP-2025 (ACL), Dec 2025 | Bangla long-context QA benchmark | Claim-narrowing; positional bias | U-shape: GPT-4.1-nano EM 60.63%→38.73% |
| 14 | BNLP | arXiv:2102.00405 · 2021 | Bangla NLP toolkit | Data-prep infrastructure | toolkit: tokenize/embed/POS/NER |
| 15 | KUMono | DOI 10.1109/ACCESS.2022.3195236 · IEEE Access 2022 | Bangla corpus + statistics | Q3 motivation data | 353.55M tokens; sparser than English |
| 16 | Bangla morphology (IJIDM) | IJIDM 4(3), 2013, ISSN 2289-4098 | Lexicon morphology | Q3 motivation (“168 forms”) | 83.05% segmentation; ≤168 verb forms/root |
| 17 | BengaliBPE | arXiv:2511.05324 · Nov 2025 | Bengali tokenizer benchmark | Q3 token-inflation evidence | 0.363 tokens/char ≈ 2× generic BPE |
| 18 | BanglaByT5 | arXiv:2505.17102 · 2025 (IIT Kanpur) | Byte-level Bangla model | Context-collapse argument (Q3) | fertility 7.96 tok/word; 512 bytes ≈ 5 sentences |

---

## 3. Per-paper cards — Methods and benchmarks

### Group A — Efficient attention foundations

---

#### 1. Reformer: The Efficient Transformer

**Kitaev, Kaiser, Levskaya (UC Berkeley & Google) · ICLR 2020 · arXiv:2001.04451** · source: `2001.04451v2.txt`

- **Problem.** Attention time/memory is O(L²) in sequence length L; activation memory also scales with the number of layers.
- **Method.** Locality-sensitive-hashing (LSH) attention: queries and keys are hashed into buckets by random projections; attention is computed only within buckets → O(L·log L). Chunked (1-hop / 2-hop chains) for batching; shared QK projections so hashing is self-consistent (query ≈ key). *Reversible residual layers* store activations once instead of once per layer; axial positional embeddings.
- **Setup.** A synthetic lookup task; **enwik8 at 64K** character length; **ImageNet-64 generation at 12K** sequences; up to 20-layer Reformers. Ablates accuracy as a function of hash rounds.
- **Headline numbers (verified against extracted text).** “Performs on par with Transformer models while being much more memory-efficient and much faster on long sequences” (abstract). Accuracy approaches/needs many hash rounds (they sweep 1–8; more rounds = closer to full attention).
- **Cite it for.** (a) The founding idea that attention is effectively a nearest-neighbor lookup, so content-based sparsity is principled; (b) content-based selection costs (multi-round noisy hashing) — motivation for deterministic gates like MoBA's; (c) reversible layers if the implementation is memory-bound.
- **Thesis relevance.** §2 related work lineage for Q2 (“select by content, not by position”). Not a block method (token-level hashing), so it frames *why blocks* are the practical middle ground.
- **Gaps.** Hash-based selection is language-agnostic and stochastic; no linguistic or multilingual claims; memory tricks predate modern kernel practice.

---

#### 2. Efficient Content-Based Sparse Attention with Routing Transformers

**Roy, Saffar, Vaswani, Grangier (Google Research) · arXiv:2003.05997 (v5, 2020)** · source: `2003.05997v5.txt`

- **Problem.** Local/sliding-window sparsity is content-independent; prior content-based methods were too slow to train or gave no wall-clock win.
- **Method.** **Online spherical k-means**: keys are dynamically clustered during training; “routing” heads attend only to a query's nearby clusters; the other half of heads remain local. Complexity ≈ O(n^1.5·d) with ≈√n-scale cluster/window sizes. Routing layers/heads added at the top of the stack.
- **Setup.** enwik8, WikiText-103, PG-19 (books; average context ~69K words), CIFAR-10 + ImageNet-64; 128 TPUv3s.
- **Headline numbers (verified).** New SOTA with comparable/fewer layers: **WikiText-103 15.8 vs 18.3** ppl, **PG-19 33.2 vs 33.6** (22 layers, 8 heads, 8192-token context), ImageNet-64 **3.43 vs 3.44** bits/dim; enwik8 0.99 vs 0.98 (competitive). **CIFAR-10 ablation: replacing routing heads with random heads hurts** (Random Transformer 3.076 vs RT variants 2.95–3.01 bits/dim; dense 3072-window 2.983 vs local-512 3.009). Attention-distribution analysis: JSD between local and routing heads ≈ the 0.6931 upper bound (routing heads learn nearly disjoint distributions), local-vs-local ≈ 0.
- **Cite it for.** *(The direct conceptual ancestor of MoBA/NSA top-k block selection.)* (a) Block/cluster-level content routing wins on real LM tasks; (b) the random-head ablation template the thesis should replicate for Q2/Q3 (“random vs content gating” on Bangla); (c) evidence that content-routed and local heads are functionally complementary.
- **Thesis relevance.** Q2 (content selection beats/needs complementing local attention); Q3 (measuring *which* clusters absorb attention in Bangla vs English).
- **Gaps.** k-means adds training instability/overhead; cluster counts ignore linguistic unit boundaries; English/monolingual only.

---

#### 3. Big Bird: Transformers for Longer Sequences

**Zaheer, Guruganesh, Dubey, et al. (Google) · NeurIPS 2020 · arXiv:2007.14062** · source: `2007.14062v1.txt`

- **Problem.** BERT-style quadratic memory limits context length; also, is sparse attention *theoretically* sound or a lossy hack?
- **Method.** Sparse attention graph per query = **O(1) global tokens + sliding window + r random connections** → linear complexity (`w` and `r` are small constants in all headline configs). Proves sparse-BigBird is a **universal approximator** of sequence functions and **Turing complete** — the global-token set is indispensable to the proof.
- **Setup.** QA: HotpotQA, Natural Questions (long & short answer, ensembling attempt), TriviaQA (full wiki + verified), WikiHop (up to 8K contexts); summarization: arXiv/PubMed long documents; genomics: long DNA sequences. Ablations: global/window/random decomposition, ITC/ETC masking schedules, number of global tokens.
- **Headline numbers (verified).** Test set (BigBird-etc, single model): **new SOTA on NaturalQ Long Answer 77.7, TriviaQA-Verified 90.8, WikiHop 82.3**; HotpotQA 3rd by F1 (81.2), 2nd by EM; Dev (base): beats Longformer (e.g., HotpotQA joint 67.7 vs 64.4; TriviaQA 79.5 vs 75.2; WikiHop 75.9 vs 75.0). RoBERTa lower still. SOTA ROUGE on long-doc summarization; wins genomic tasks.
- **Cite it for.** (a) The theoretical license for sparse attention as the thesis's structural baseline: “global+random+window matches full attention”; (b) **global tokens** = the always-attend set (analogy: sentence-aligned “anchor” tokens in Q1); (c) the random-relation ablation rationale.
- **Thesis relevance.** Defines the structural floor of the search space for Q1/Q2; a “BigBird-style” fixed-pattern baseline is cheap and mandatory.
- **Gaps.** All-English; no content-based selection; global-token count fixed; no attention-behavior analysis by language.

---

#### 4. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

**Dao, Fu, Ermon, Rudra, Ré (Stanford / Buffalo) · NeurIPS 2022 · arXiv:2205.14135 · DOI 10.52202/068431-1189** · source: `068431-1189open.txt`

- **Problem.** Approximate sparse methods cut FLOPs but often do not cut *wall-clock* — HBM reads/writes dominate. Quadratic memory traffic is the real bottleneck.
- **Method.** IO-aware *exact* attention via tiling + online softmax (single-pass rescaling, no giant intermediate); HBM access complexity Θ(N²d²/M) (standard attention: ~Θ(Nd + N²d²), M = SRAM size). Also defines the **block-sparse FlashAttention** extension (approximate; enables longer contexts).
- **Setup/end-to-end results.** BERT-large MLPerf, GPT-2/3, Long Range Arena, Path-X/Path-256.
- **Headline numbers (verified).** Training: **15% end-to-end BERT-large @512** vs MLPerf 1.1 record; **3× GPT-2 @1K**; **2.4× LRA @1K–4K**. Block-sparse FA enables longer-context BERT/GPT: **0.7 lower GPT-2 perplexity**, **+6.4 points long-document classification**, and the first better-than-chance Path-X (**61.4% @16K**) and Path-256 (**63.1% @64K**).
- **Cite it for.** (a) Every efficiency claim in the thesis must be wall-clock, not FLOPs-only; (b) why block granularity is *kernel-shaped* (64–128-token tiles match SRAM) — the reason “ruler blocks” exist at all; (c) the kernel baseline used by NSA's own speed tests (Triton vs FA-2).
- **Thesis relevance.** Implementation chapter foundation for Q1–Q3: any linguistic re-blocking must compile to tile-shaped kernels or it will lose at wall-clock even if it wins on FLOPs.
- **Gaps.** No content adaptivity; no linguistic angle; exact attention at exhaustive cost.

---

### Group B — Sparse attention at LLM scale

---

#### 5. H2O: Heavy-Hitter Oracle for Efficient Generative Inference

**Zhang, Sheng, Zhou, Chen, Zheng, Cai, Song, Tian, Ré, Barrett, Wang, Chen · NeurIPS 2023 · arXiv:2306.14048** · source: `2306.14048v3.txt`

- **Problem.** Generation must re-read the entire KV cache per token; cache size scales linearly with context → memory/throughput wall.
- **Method.** Two empirical laws + a greedy online policy: attention at inference is **>95% sparse in almost all layers**; a small set of **Heavy Hitters** (consistent large-mass tokens, roughly power-law) plus recent tokens dominate. Evict non-HH, non-recent KV dynamically during generation.
- **Setup.** OPT-6.7B / OPT-30B (plus LLaMA-family settings), T4 & A100, batch/beam; tasks including summarization and chain-of-thought.
- **Headline numbers (verified).** Keeping ~**20%** of KV matches full quality; throughput **up to 29×, 29×, and 3×** vs three leading inference systems (DeepSpeed, FlexGen, and a mainstream baseline) on OPT-6.7B/30B.
- **Cite it for.** (a) The empirical *premise* of Q3: attention mass concentrates on a tiny token set — the thesis measures **where** in Bangla (position? morphology? function words?) instead of only *whether*; (b) the HH+local keep-set pattern (structural half matches NSA/MoBA's forced initial+local selections); (c) KV-budget evaluation protocol.
- **Thesis relevance.** Q3 (concentration statistics), methodology for sparsity audits at inference.
- **Gaps.** Inference-only (no native training); evictions are token-level and language-agnostic; no structural or linguistic claims.

---

#### 6. MInference 1.0: Accelerating Pre-filling via Dynamic Sparse Attention

**Jiang, Li, Zhang, Wu, Luo, Ahn, Han, Abdi, Li, Lin, Yang, Qiu (Microsoft / Surrey) · NeurIPS 2024 · arXiv:2407.02490** · source: `2407.02490v2.txt`

- **Problem.** Prefill is quadratic: an 8B LLM takes **~30 minutes** to process a 1M-token prompt on one A100.
- **Method.** Assign each attention head one of three sparsity patterns chosen by a search: **A-shape**, **Vertical-Slash**, or **Block-Sparse**; offline per-head pattern estimation + online index search at inference; dedicated GPU kernels per pattern family.
- **Setup.** LLaMA-family long-context models (e.g., LLaMA-3-8B-262K), InfiniteBench suites, A100 ×8.
- **Headline numbers (verified).** Prefill latency: **~10× @1M, 1.8× @100K** while maintaining accuracy. **InfiniteBench ablation (Table 4): full system avg 38.8 vs “only block-sparse” 18.7** (En.QA 3.4; Retr.KV 0.0) vs “only vertical-slash” 37.1 → **block-sparse alone collapses; pattern diversity per head is what holds quality**.
- **Cite it for.** (a) Per-head heterogeneity of attention shapes — the natural instrument panel for a Q3 cross-language study (“does Bangla shift per-head pattern assignment?”); (b) the block-sparse-is-not-sufficient result (= argument for keeping the structural floor; echoes LongBench/RULER lesson); (c) prefill-speed comparison points.
- **Thesis relevance.** Q3 (pattern distribution measurement), Q1 (boundary placement inside the Block-Sparse branch), efficiency chapter.
- **Gaps.** Prefill-only; patterns estimated on English corpora; training-free → same ceiling as Quest (per NSA).

---

#### 7. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference

**Tang, Zhao, Zhu, Xiao, Kasikci, Han (SJTU / MIT / UW / NVIDIA) · ICML 2024 (PMLR 235) · arXiv:2406.10774** ⚠ *(the archive lists 2406.10747 — incorrect; correct ID is 2406.10774)* · source: `2406.10774v2.txt`

- **Problem.** Decode bottleneck is KV-cache loading: Llama-7B @32K cache ≈ 16 GB, >50% of inference latency.
- **Method.** Training-free, query-aware, **page-level** selection: KV is divided into pages of **16 tokens**; per page store element-wise **min and max** of K; a page's criticality ≈ ⟨q, element-wise max(|min|, |max|)⟩ (upper-bounds q·k over the page); attend to **top-K pages only**; selected pages are fetched to on-chip memory.
- **Headline numbers (verified).** Self-attention speedup up to **7.03×**; end-to-end latency **2.23×** lower; negligible accuracy loss on long-dependency tasks.
- **Cite it for.** (a) The cheapest content-based selector — mandatory training-free baseline in any Q2 comparison; (b) page granularity precedent (16-token pages work); the min/max metadata trick (MoBA v2 later uses min & max pooling).
- **Thesis relevance.** Q2 (upper-bound question: how strong is *selection* before any retraining? the NSA staircase answers); efficiency chapter baseline.
- **Gaps.** Decode-only (prefill unchanged); inference-stage sparsity plateaus well below natively trained NSA/MoBA (NSA LongBench: Quest 0.392 < NSA 0.469).

---

#### 8. NSA: Native Sparse Attention — Hardware-Aligned and Natively Trainable

**Yuan, Gao, Dai, Luo, Zhao, Zhang, Xie, Wei, Wang, Xiao, Wang, Ruan, Zhang, Liang, Zeng (DeepSeek-AI / PKU) · arXiv:2502.11089 (v2, 2025)** · source: `2502.11089v2.txt`

- **Problem.** Training-free sparsity sacrifices quality; approximate sparse methods trained natively lose end-to-end trainability or kernel efficiency.
- **Method.** Three parallel branches fused per query, all *natively trainable*:
  - **Compression branch:** pool KV into 32-token blocks with stride 16 (global scan at low cost);
  - **Selection branch:** top-**16** of 64-token blocks selected from compressed-block scores — with **1 initial + 2 local blocks always forced** (order-preserving attention sink);
  - **Sliding window w=512**;
  - fused by learnable gates, made *per-GQA-group* (not per-head) to avoid the partial-memory problem; Triton kernels aligned to Tensor Cores.
- **Setup (verified §4.1).** 27B total / 3B-active MoE (72 routed + 2 shared experts, top-6), 30 layers, d_model 2560; GQA: 4 groups, 64 heads, d_k=192, d_v=128. Pretrained on **270B tokens of 8K-length text** (*the introduction cites 260B — cite the §4.1 number*), then continued training + YaRN extension to 32K and SFT. Baselines (H2O, InfLLM, Quest, Exact-Top) run at an equal **2560-token activation budget** (128 leading + 512 local + rest).
- **Headline numbers (verified).** **Pretraining loss lower than full attention** throughout. General avg **0.456 vs 0.443** (Full Attn; wins 7/9: BBH +0.024, GSM8K +0.034, DROP +0.042; MMLU 0.565 vs 0.567). LongBench avg **0.469 > Full 0.437 (+0.032) > Exact-Top 0.423 (+0.046)**; staircase: H2O 0.303 < InfLLM 0.383 < Quest 0.392. Multi-hop QA +0.087 (HPQ) / +0.051 (2Wiki), LCC +0.069, PassR-en +0.075. **100% NIAH retrieval at all depths @64K.** AIME24 after R1-distilled math SFT (10B tokens @32K): **0.121 vs 0.046 @8K generation, 0.146 vs 0.092 @16K** (sparse *beats* dense on long reasoning chains). Kernel vs Triton-FA2: forward 2.1×/3.8×/6.3×/**9.0×** @8K→64K; backward 1.1×→**6.0×**; decode **11.6×** @64K.
- **Cite it for.** (a) The flagship proof that *trained* block-sparse ≥ dense (loss, quality, speed); (b) the exact three-branch hyperparameter recipe the thesis will use as a reference; (c) the fairest known comparison protocol (equal token budget 2560; matching GQA group gating); (d) kernel-speed numbers as the efficiency yardstick.
- **Thesis relevance.** Q2 implemented at state of the art (top-k blocks selected by compressed scores = same family as MoBA's gate); reference architecture for the Bangla adaptation; Q3 should copy its attention-map visualization practice.
- **Gaps.** English/Chinese corpora only; no linguistic hypothesis; hyperparameters tuned at 8K; the 260B-vs-270B intro/§4.1 inconsistency (cite 270B).

---

#### 9. MoBA: Mixture of Block Attention for Long-Context LLMs

**Lu, Jiang, Liu, Du, Jiang, Hong, …, Zhou, Zhang, Qiu + Tsinghua, ZJU · Moonshot AI technical report, 2025 · arXiv:2502.13189** · source: `2502.13189v1.txt`

- **Problem.** Existing long-context solutions are either rigidly structural (sink/window) or convert attention into linear approximations with unexplored reasoning trade-offs; the authors want a mechanism **interchangeable with full attention** in existing pipelines.
- **Method.** Split history into blocks of size B; a lightweight gate scores every block by ⟨q, mean-pooled block K⟩ (softmax over accessible blocks); select **top-k blocks, with the current block always included**. The paper's wording can be read as k history blocks plus the current one; the 8K scaling footnote says **≤2 history blocks + current block**, i.e., 3 total (the interpretation is tracked in `open_questions.md` Q-23). Future blocks masked. No extra parameters; any full-attention layer can be swapped to MoBA and back. For SFT, keep the **last layers full**; for pretraining, a **90/10 MoBA→full hybrid schedule**.
- **Setup + verified numbers.**
  - **Scaling law:** five Chinchilla-calibrated LMs, 8K seq, **B=512, top-3** → sparsity ≤ **1 − (512×3)/8192 = 81.25%** (text also cites ~75% average): validation loss within **1e-3** of full attention at all sizes. (Footnote: each query attends to ≤2 history blocks + current block.)
  - **Hybrid:** 1.5B models @30B tokens, 32K ctx, **B=2048, top-3**; stage-1 MoBA for 90% tokens → stage-2 full attention for 10% beats both pure variants (position-wise LM loss).
  - **Granularity:** finer block segmentation gives better validation loss — MoBA ablated *token-count* granularity only, never linguistic alignment (**→ Q1 is genuinely open**).
  - **Long model:** Llama-8B continued pretraining to 1M context + 100B activated tokens, **B=4096, top-12** (95.31% sparsity @1M), last 3 of 32 layers full; SFT context ramp 32K→1M.
- **Headline numbers (verified).** **RULER @128K: 0.7818 vs 0.7849** (Full) at 62.5% sparsity during eval; NIAH passing to 1M; attention-layer prefill speedup up to **6.5× @1M** (sub-quadratic; tested to 10M tokens with tensor parallelism).
- **Cite it for.** (a) The thesis's primary method: the gate formulation ⟨q, mean-pooled block K⟩, the block-size/top-k menu (512×3 · 2048×3 · 4096×12), and the hybrid curriculum; (b) the “finer blocks are better” ablation that Q1 pushes in the linguistic direction; (c) open-source implementation.
- **Thesis relevance.** Q1 (block boundaries are the one orthodoxy they never questioned); Q2 (by construction, gating is content-based — does boundary sensitivity vanish under top-k selection?); implementation (drop-in).
- **Gaps.** No multilingual evaluation; crude mean-pooled gate; generation at eval uses full attention; granularity never tied to linguistic units; English data.

---

### Group C — Long-context benchmarks

---

#### 10. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding

**Bai, Lv, Zhang, et al. (Tsinghua / Zhipu.AI / CAS) · 2023 · arXiv:2308.14508** · source: `2308.14508v2.txt`

- **Problem.** No benchmark existed for long-context understanding comparable to the short-context suite.
- **Method.** **21 datasets across 6 categories** — single-doc QA, multi-doc QA, summarization, few-shot learning, synthetic tasks, code completion — in **English and Chinese**, standardized format + unified automatic evaluation.
- **Headline numbers (verified).** **4,750 test instances**; average length **6,711 words (EN) / 13,386 characters (ZH)**. Evaluation of 8 LLMs: (1) GPT-3.5-Turbo-16k is the best commercial model but still struggles on longer contexts; (2) scaled positional embeddings + fine-tuning on longer text help most; (3) retrieval helps weak models but still trails strong long-context models.
- **Cite it for.** (a) Bilingual benchmark precedent — but **no Bengali**; (b) justification that *training-time* interventions (native sparse attention) beat retrieval patch-ups; (c) methodology for unified evaluation.
- **Thesis relevance.** Benchmark chapter: LongBench's category structure informs what the Bangla benchmark should eventually grow into beyond synthetic retrieval.
- **Gaps.** Two high-resource languages only; real-text distribution, not depth-controlled; no synthetic long-range battery as a ladder.

---

#### 11. RULER: What's the Real Context Size of Your Long-Context Language Models?

**Hsieh et al. (NVIDIA et al.) · COLM 2024 · arXiv:2404.06654** · source: `2404.06654v3.txt`

- **Problem.** Getting 100% on naive NIAH does not mean usable long contexts. Context window ≠ effective context.
- **Method.** Synthetic generator of **13 tasks in 4 categories — retrieval, multi-hop tracing, aggregation, and QA** (NIAH variants including multi-value/multi-needle-keyword/multi-query, variable tracking/substitution, CWE/FWE aggregation, QA) at **4K→128K** ladder lengths.
- **Headline numbers (verified).** Qualification threshold = **13-task average ≥85.6% (= Llama2-7B @4K)**; *effective context length* = max length passing it. **17 LMs**: almost all fail to maintain performance on RULER's harder tasks despite perfect NIAH. Claimed ≫ effective: **Llama3.1-8B 128K→32K; Mistral-v0.2 32K→16K; DBRX 32K→8K; LongChat-7B 32K→<4K; LWM (1M)→<4K**. Model scaling helps (Yi-34B ≫ Yi-6B on same data). RWKV-v5 and Mamba degrade beyond 8K and underperform Llama2-7B ≤4K. Explicitly lists as a limitation: single-number-per-length without **depth-level** reporting → the depth×length grid must be made explicit.
- **Cite it for.** (a) The task taxonomy blueprint for the Bangla benchmark; (b) the “effective vs claimed context” framing; (c) threshold methodology; (d) the argument for depth×length heatmaps (RULER's own limitation = thesis's added angle).
- **Thesis relevance.** Benchmark contribution (#2): the Bangla benchmark = RULER-style tasks, Bangla text, 2K–64K, depth×length grid.
- **Gaps.** English text only; needle-generation machinery is English lexical/statistical (needs re-derivation for Bangla agglutinative morphology — a non-trivial, publishable adaptation in itself).

---

#### 12. One ruler to measure them all (OneRuler): Benchmarking Multilingual Long-Context LMs

**Kim, Russell, Karpinska, Iyyer (UMD / Microsoft / UMass) · COLM 2025 · arXiv:2503.01996** · source: `2503.01996v3.txt`

- **Problem.** RULER-type tests are English-only or cover a handful of languages; multilingual/cross-lingual long-context behavior is unmeasured.
- **Method.** **7 synthetic tasks (5 NIAH variants + 2 aggregation), 26 languages**; instructions written in English and translated by native speakers; **NIAH variants allow a “nonexistent needle”** (“none” answer option); designed for *post-trained* instruction-following models (unlike base-model-oriented RULER). **Bengali is not among the 26 languages** (verified from the language list).
- **Headline numbers (verified).** The low- vs high-resource gap **widens with length: ~11% @8K → ~34% @128K** (bottom-5 vs top-5 Wikipedia-resource groups). **English ranks only 6th of 26; Polish is #1.** Models (especially o3-mini-high) wrongly predict *absence* of answer even in high-resource languages; cross-lingual instruction-language swaps shift accuracy **up to 20%**.
- **Cite it for.** (a) Quantified multilingual long-context gap that widens exactly where the thesis operates; (b) benchmark-design lessons (the “none” option discipline; native translation protocol); (c) explicit proof that **Bengali is missing** from the multilingual long-context map.
- **Thesis relevance.** Benchmark gap justification (#2); design of the Bangla tasks (include “none” options to prevent degenerate guessing).
- **Gaps.** Bangla excluded; only 2 aggregation tasks; no morphology angle; aggregate level hides head-level pattern behavior.

---

#### 13. bnContextQA: Benchmarking Long-Context Question Answering and Challenges in Bangla

**Ahmad, Adiba, Rasul, Laskar, Ahmed (IUT Dhaka / York U) · BLP-2025 Workshop (ACL Anthology 2025.banglalp-1.29), pp. 357–365, Dec 23 2025** · source: `2025.banglalp-1.29.txt`

- **Problem.** Whether the “lost in the middle” positional bias extends beyond English is untested; existing Bangla QA datasets (BanglaRQA, Bengali-SQuAD, SQuAD_Bn, BanglaQA) are short-passage single-document.
- **Method.** **350 questions × 30 passages each**, passages ~**175 tokens** (→ ~5.2–5.3K average context), built from Bangla Wikipedia/Banglapedia; one gold passage with position explicitly controlled (placements at lengths 5/10/20/30, e.g., positions 1/3/5/7/10 @ length 10); distractors manually curated for topical + lexical + structural similarity (native-speaker filtering); questions ChatGPT-drafted then hand-filtered to require grounding.
- **Setup.** Two cost-effective API models: **GPT-4.1-nano** and **Gemini-2.5-Flash-Lite** (EM + F1). TituLLM/BongLLaMA excluded because they overgenerate / answer from parametric knowledge; TigerLLM suggested as grounded-eval future work.
- **Headline numbers (verified).** Robust Bangla U-shaped positional bias. At length 10: GPT-4.1-nano EM **60.63% (pos 1) → 51.11 → 40.95 → 38.73 (pos 7) → 41.59 (pos 10)** (F1 67.40→43.86→48.00); Gemini EM 61.59→57.78→56.19→56.83→54.29 (F1 76.32→73.13→72.29→72.16→71.30) — smoother but same shape. At lengths 20/30 GPT-4.1-nano mid-positions fall to **EM 34.92% (len 20) / 30.16% (len 30)**; Gemini stays 54.6–55.56% EM / 64.49–70.93% F1. Gemini consistently the stronger model; the authors credit (inter alia) its **better subword coverage for Indo-Aryan languages → less Bangla word fragmentation → more reliable middle positions**. *That last sentence is a direct echo of the thesis's tokenization hypothesis — cite it as third-party evidence.*
- **Cite it for.** (a) **Narrow the thesis's benchmark claim**: Bangla long-context QA *exists* at ≤~5.3K tokens, natural multi-doc only; (b) early Bangla positional-bias evidence and the fact that degradation is *worse* as context grows in Bangla even for frontier API models; (c) tokenizer-coverage ↔ retrieval-quality argument (supports Q3).
- **Thesis relevance.** Benchmark chapter positioning (bnContextQA = natural-text QA at ~5K; the thesis = synthetic long-range retrieval, depth×length, 2K–64K); motivation: *the U-shape is already visible at 5K tokens in Bangla.*
- **Gaps.** Two closed-source dense models only; ≤5.3K tokens; no open/attention-accessible models; no synthetic retrieval/aggregation tasks; small per-cell counts of questions.

---

### Group D — Bangla NLP infrastructure and linguistics

---

#### 14. BNLP: NLP Toolkit for Bengali

**Sagor Sarker (Begum Rokeya University, Rangpur) · arXiv:2102.00405 (v2 Dec 2021)** · source: `2102.00405v2.txt`

- **Problem.** Bangla tooling is scarce vs English toolkits (NLTK/spaCy/stanza); Indic-aggregated toolkits (iNLTK) lack Bengali-specific attention.
- **Method.** Open-source (MIT) toolkit: tokenization (including model-based), word embeddings, POS tagging (CRF), NER, preprocessing utilities (stopword/punctuation/foreign-word removal); provides pre-trained models and a train-from-scratch API.
- **Headline numbers (verified).** 25K downloads, 138 stars, 31 forks at publication; “high accuracy” POS/NER/tokenization claims.
- **Cite it for.** Data-prep infrastructure citation (normalizer/tokenizer utilities) + the historical tool-scarcity framing for Bangla NLP.
- **Thesis relevance.** Utility usage in the pipeline; small role — a “we use BNLP's normalizer/segmenter for corpus preprocessing” citation.
- **Gaps.** Pre-LLM era; no long-context or attention relevance; no byte-level or morphology-coverage argument.

---

#### 15. KUMono: Compilation, Analysis and Application of a Comprehensive Bangla Corpus

**Akther, Islam, Sultana, Rahman, Saha, Alam, Debnath (Khulna University) · IEEE Access 2022 · DOI 10.1109/ACCESS.2022.3195236** · source: `Compilation_...KUMono.txt`

- **Problem.** Bangla lacks a good-quality representative corpus for NLP/computational linguistics.
- **Method.** Corpus compilation from Bangla newspapers (+ other print/digital sources), word- and character-level statistical analysis (Zipf, hapax legomena, function-word homogeneity across corpus chunks), prototype application (article classification).
- **Headline numbers (verified).** **353.55M tokens; 1,686,270 unique words; 1,292,527 articles; 18 categories.** Average **5.34 characters/word**; **273.53 words/article**; function words **≈35.57%** of running text. Zipf-like distribution; hapax-legomena behavior; function words homogeneous across chunks. **Type-token sparseness: Bangla is sparser than English and less sparse than Arabic**. Classification app: 8 categories × 30K articles, TF-IDF + Naive Bayes/SVM/KNN/LR/DT/RF; RF & DT best; outperforms prior SOTA except a BiLSTM.
- **Cite it for.** (a) Q3 motivation numbers: long unsegmented morphology (5.34 chars/word mean, unique-word lengths higher) + 35.6% function-word share and sparser type-token behavior → concrete, Bangla-specific grounds for “Bangla attention concentrates differently”; (b) pretraining/fine-tuning data sourcing discussion; (c) standard stats for the thesis intro's “Bangla NLP resource” paragraph.
- **Thesis relevance.** Q3 statistics; corpus choice justification; benchmark text-sourcing sanity (Wikipedia vs newspapers distribution matches bnContextQA and KUMono alike).
- **Gaps.** Purely descriptive — no attention/model analysis; news-heavy register bias; no long-context annotations; license for LM pretraining unclear (verify if used at scale).

---

#### 16. Morphological Segmentation and Analysis of Bangla Text

**G. C. Saha, Hasi Saha, Ruzinoor Che Mat, Nur Hossain Khan, Bappa Sarker · International Journal of Interactive Digital Media, Vol. 4(3), 2013, ISSN 2289-4098** · source: `IJIDM_MorphologicalSegmentationandAnalysis.edited.txt`

- **Problem.** Bangla is highly inflectional; morphological segmentation requires annotated resources that did not exist.
- **Method.** Hand-segmented lexicon of **5,000 popular words (root+prefix+suffix)** from one month of the *Ittefaq* newspaper; C-language matcher; unsupervised-style two-phase induction + matching.
- **Headline numbers (verified).** 89.6% on correctly-spelled test words, 76.5% on misspelled → **83.05% overall**. Example: অনাধুনিকতার = a(PREFIX)+adhunIk(ROOT)+tA(SUFFIX)+r(INFLECTION). The paper's stated linguistic fact: **a Bangla verb root can take up to 168 distinct forms**; multi-root compounds plentiful.
- **Cite it for.** (a) A citable, quantitative morphology statement — “**up to 168 inflected forms per verb root**” — for the Q3 motivation paragraph; (b) the historical arc of Bangla morphology NLP (2013 lexicon → 2025 byte-level models).
- **Thesis relevance.** Q3 motivation (morphological richness ⇒ tokens explode ⇒ blocks in *word/sentence* space vs morphology space diverge).
- **Gaps.** Small lexicon; modest evaluation rigor; dated; low-impact venue — cite sparingly, prefer BengaliBPE/BanglaByT5 for tokenization claims, but the 168-forms stat is uniquely citable here.

---

#### 17. BengaliBPE: A Benchmark Study with a Bengali-Specific BPE

**Firoj Ahmmed Patwary (FU Berlin), Abdullah Al Noman (BIBA / Uni Bremen) · Nov 2025 · arXiv:2511.05324** · source: `2511.05324v1.txt`

- **Problem.** Generic subword tokenizers (SentencePiece/HF BPE) fit Latin/multilingual statistics, degrading morphological consistency for Bengali.
- **Method.** Bengali-script-specific BPE with **Unicode normalization, grapheme-level initialization, morphology-aware merge rules**; benchmark across tokenizer types (granularities).
- **Headline numbers (verified).** **Finest segmentation 0.363 tokens/char ≈ 2× generic BPE (~0.18)**; slightly lower TF-IDF F1 than reference; strongest consistency/morphological intactness.
- **Cite it for.** The token-inflation argument for long context: at ~2× segmentation granularity, the same *linguistic* context costs ~2× the tokens → sparse/block planning choices are language-dependent even before attention is trained (**supports Q3's premise at the tokenizer layer**, and motivates reporting all block sizes in both tokens and words/sentences).
- **Thesis relevance.** Q3 (morphology-driven segmentation pressure); Q1 (token-level vs word/sentence-level block equivalence tests).
- **Gaps.** No LM is trained (tokenizer-metric paper); TF-IDF proxy weak; brand new (Nov 2025) — verify final venue.

---

#### 18. BanglaByT5: Byte-Level Modelling for Bangla

**Pramit Bhattacharyya, Arnab Bhattacharya (IIT Kanpur) · 2025 · arXiv:2505.17102** · source: `2505.17102v1.txt`

- **Problem.** BPE/SentencePiece fail to capture the nuances of morphologically rich Bangla; no byte-level Bangla model existed.
- **Method.** **First byte-level encoder-decoder for Bangla** (ByT5-small variant): 14GB merged corpus (VĀCASPATI literary + IndicCorp news); byte tokenizer vocab 384 (100 special); 7.53B byte tokens; span-corruption denoising; 3M steps on 2×A100-40GB; **~300M params**.
- **Headline numbers (verified).** **Fertility 7.96 tokens per word** (vs Google-byt5-small 15.02, BanglaT5 1.20); **context 512 tokens ≈ ~5 sentences**; **token-to-parameter ratio ≈25.14**. Beats google-byt5-small generatively (e.g., 8.60 vs 6.60 zero-shot gradings) and on classification (78.21% vs 71.10 ByT5-small vs 49.31 mT5-small); competitive with far larger multilingual models.
- **Cite it for.** (a) The **context-collapse argument**: 512 tokens ≈ five sentences → even modest long-context targets require real efficiency in Bangla (and a byte-level Bangla model would need BSA the most); (b) the fertility number as the header statistic of the “Bangla token economics” paragraph; (c) precedent that Bangla-specific model adaptations attract attention (and none of them touch sparse attention).
- **Thesis relevance.** Q3 (tokenization economics); general introduction (state of Bangla LLM architecture research); potential evaluation target if scaled later.
- **Gaps.** Dense attention only; 512-token ceiling; no long-context claims; no efficiency work.

---

## 4. Cross-paper synthesis

### 4.1 Evolution timeline

1. **2016–2020 — structural sparsity era.** Fixed patterns (BigBird's global+random+window) got theory (universal approximation, Turing completeness) and empirical parity with full attention on QA/summarization/genomics.
2. **2020 — content-based sparsity era.** Reformer (LSH, token-level) and Routing Transformer (cluster routing, block-level) showed *content-adaptive* selection wins on language modeling (RT: 15.8 ppl WikiText-103) but at trainer-overhead costs.
3. **2022 — kernel era.** FlashAttention: exact attention rethought as an IO problem; from here, every efficiency claim must be wall-clock; kernels became the currency.
4. **2023–2024 — inference-time sparsity era.** H2O (KV eviction, >95% sparsity, ~20% budget), MInference (per-head pattern classification for prefill, 10× @1M), Quest (query-aware pages, 7.03× decode) — all training-free, all bounded below natively trained methods.
5. **2025 — natively trainable block-sparse era.** NSA and MoBA (both Feb 2025) made sparse attention *natively trainable with hardware-aligned kernels*; both report loss/quality at-or-above full attention plus large speedups — **the platform the thesis builds on**.
6. **Benchmarks parallel track.** LongBench (2023, EN+ZH real text) → RULER (2024, synthetic ladder + effective-context accounting) → OneRuler (2025, multilingual, 26 languages, gap widens to 34%, **no Bengali**) → bnContextQA (2025, first Bangla long-context text, ~5.3K, U-shape confirmed). The Bangla synthetic long-range ladder at 2K–64K does not exist = the target of thesis contribution #2.

### 4.2 Families of sparse attention and where the thesis sits

| Family | Representative | Selection unit | Trained? | Thesis role |
|---|---|---|---|---|
| Fixed-graph | BigBird | O(1) global + window + random | yes | Structural baseline (mandatory) |
| Content-based (no-threshold) | Reformer | token buckets | yes | Lineage citation |
| Cluster routing | Routing Transformer | cluster blocks (k-means) | yes | Lineage + ablation template |
| Query-aware pages | Quest | 16-token pages (min/max) | training-free | Q2 training-free baseline |
| Head patterns | MInference | A-shape / VS / BS per head | training-free | Q3 per-head pattern instrument |
| KV eviction | H2O | token (HH+local) | training-free | Q3 concentration premise |
| **Native block-sparse** | **NSA** | 3 branches (64×16 select + 32/16 compress + 512 window) | yes | Recipe donor / reference |
| **Native top-k blocks** | **MoBA** | B-token blocks + mean-K gate | yes | **Primary method for Bangla adaptation (Q1/Q2)** |

Thesis position: **MoBA-lineage content-based block-sparse attention**, with (i) linguistically aligned block boundaries (Q1 — untested anywhere), (ii) a careful selection-vs-boundary interaction study (Q2), and (iii) concentration-pattern measurement in Bangla vs structural baselines (Q3). All competitive systems keep a forced *structural floor* (NSA: 1 initial + 2 local + 512 window; MoBA: current block; H2O: recent tokens) — the thesis should preserve exactly that invariance while changing boundaries.

### 4.3 Verified implementation cheat-sheet

| System | Blocks | Selector | Forced floor | Sparsity | Best published speed (verified) |
|---|---|---|---|---|---|
| NSA | compress 32/stride 16; select 64×16 | top-16 of 64-token blocks via compressed scores (per GQA group) | 1 initial + 2 local + 512 window | budgeted (~2560 active @32K) | fwd 9.0× / bwd 6.0× / decode 11.6× @64K |
| MoBA (scaling) | 512 | top-3 total (current + 2 history) per the 8K footnote (⚠️ Q-23) via ⟨q, mean block-K⟩ | current block | ≤81.25% @8K | — |
| MoBA (hybrid) | 2048 | top-3 | current | n/a | — |
| MoBA (1M) | 4096 | top-12 | current + last 3 layers full | 95.31% @1M; 62.5% @128K eval | prefill ≤6.5× @1M |
| Quest | 16-token pages | top-K pages via ⟨q, min/max⟩ | none | configurable | ≤7.03× self-attn; 2.23× e2e |
| MInference | per-head pattern | static A-shape / VS / BS | pattern-dependent | pattern-dependent | prefill ~10× @1M, 1.8× @100K |
| H2O | token-level | greedy HH + recent | recent window | keep 20% | ≤29×/29×/3× throughput |
| BigBird | structural | — | O(1) global + w window | O(n) | — |
| FlashAttention | tiling | — | — | 0 (exact) | e2e: 15% BERT / 3× GPT-2 / 2.4× LRA |

**Training-curriculum menu (both verified):** NSA trains sparse from scratch (loss < dense); MoBA uses **90/10 MoBA→full hybrid pretraining** + **last layers full for SFT**; NSA extends 8K→32K with YaRN + math SFT.

**Comparison protocol (NSA §4.3):** hold sparse baselines at an equal activation budget (2560 tokens) — the fairest staircase known: H2O 0.303 < InfLLM 0.383 < Quest 0.392 < Exact-Top 0.423 < Full 0.437 < **NSA 0.469**.

### 4.4 Benchmark situation for the thesis

| Benchmark | Languages | Synthetic? | Length range | Depth×length grid? | Bangla? |
|---|---|---|---|---|---|
| LongBench | EN+ZH | partial (synthetic subset) | ~≤16K | no | **no** |
| RULER | EN | yes (13 tasks, 4 categories) | 4K–128K | (limitation: no) | **no** |
| OneRuler | 26 | yes (7 tasks) | 8K–128K | plots, not controlled | **no — Bengali missing** |
| bnContextQA | Bangla | no (natural multi-doc QA) | ~1.7K–5.3K | partial (position-controlled at passage level) | **yes** |
| **Thesis target** | Bangla | **yes (RULER/NIAH-style)** | **2K–64K** | **yes — full depth×length heatmap** | **yes** |

Additional design lessons: include the **“nonexistent needle / none” option** (OneRuler: many models wrongly predict absence even in rich languages); put the effective-context threshold at the **85.6% Llama2-7B@4K-equivalent** line or report both per-task and averaged; enumerate RULER's four categories; use *Bangla Wikipedia* + curated distractors (bnContextQA's protocol) for the haystack; remember RULER's needle-generation lexical machinery must be re-derived for Bangla morphology (a contribution in itself).

### 4.5 Bangla language facts for the motivation section

| Fact | Number | Source |
|---|---|---|
| Semantic content per token (subword BPE) | **0.363 tokens/char** ≈ 2× generic BPE's ~0.18 | BengaliBPE (arXiv:2511.05324) |
| Tokens per word (byte-level) | **fertility 7.96** (Google-byt5-small: 15.02; BanglaT5: 1.20) | BanglaByT5 (arXiv:2505.17102) |
| Modeling context collapse | 512-token context ≈ **~5 sentences** | BanglaByT5 |
| Morphological productivity | verb root takes up to **168 forms** | IJIDM 2013 |
| Average word length | **5.34 chars** (unique-word lengths higher) | KUMono (IEEE Access 2022) |
| Function-word share | **≈35.57%** of running text | KUMono |
| Article stats | 273.53 words/article; 353.55M tokens; 1.69M unique | KUMono |
| Type-token sparseness | Bangla **sparser than English**, less sparse than Arabic | KUMono |
| Positional bias at small scale | U-shape confirmed on GPT-4.1-nano & Gemini-2.5-Flash-Lite at ~5K tokens; GPT-4.1-nano EM 60.63%→30.16% pos 1→mid | bnContextQA (BLP-2025) |
| Multilingual long-context gap | grows 11% → 34% over 8K→128K; Bengali unmeasured | OneRuler (COLM 2025) |

Net implication for the thesis: at any *token* budget, Bangla text carries less semantic coverage and enters with greater fragmentation (7.96 tok/word · 0.363 tok/char), so **(a)** the efficiency rationale is stronger per token in Bangla than in English, **(b)** block boundaries defined in token space vs language space diverge more, and **(c)** attention-concentration hypotheses must be measured rather than transplanted from English. *(Quote Gemini's subword-coverage finding from bnContextQA §5 as third-party support.)*

### 4.6 Novelty audit (claim-by-claim with recommended wording)

- **Claim A — “First adaptation of block sparse attention to Bangla.”** Defensible across this corpus: no Bangla sparse-attention work exists here; bnContextQA uses closed-source dense models; BanglaByT5 is dense @512. **But** bnContextQA names Bangla-specific long-context LLMs *outside* this corpus (TituLLM, BongLLaMA, TigerLLM) — fetch and cite them, and frame A precisely: they *use* long/dense contexts; nobody (reported) has made Bengali's *attention itself* sparse or adapted block-sparse bytes/word boundaries to Bangla specifically.
- **Claim B — “First Bangla long-context benchmark.”** **Pre-empted in a broad form** by bnContextQA (BLP-2025, ACL, Dec 2025). Reword to: *“the first Bangla synthetic long-range retrieval (RULER/NIAH-style) benchmark, with depth×length control across 2K–64K.”* Correctly citing and generously discussing bnContextQA strengthens rather than weakens the positioning (= complement, not competitor).
- **Claim C — linguistic ablations (Q1/Q3).** No prior work (RULER–OneRuler–NSA–MoBA lineage) tests linguistic alignment of sparse-attention blocks, or attention-concentration differences across languages/morphology. MoBA ablated *numeric* granularity only (“finer is better”), which sets up Q1 as a clean, open question. **This is the thesis's strongest novelty claim.**
- **Corrections to propagate:** **Quest = arXiv:2406.10774** (archive has 2406.10747); NSA token count = **270B** (§4.1; the intro's “260B” is a discrepancy; cite 270B); MoBA *evaluates with full attention during generation* (say “prefill-only MoBA” when quoting its speedups); LongBench/NSA LongBench scores exclude a few weak subsets — say “NSA's selected LongBench subsets (2560-token budget).”

### 4.7 Gaps the thesis answers (map)

| Gap (verified in the above) | Thesis move |
|---|---|
| MoBA: “finer is better” — no linguistic hypothesis | **Q1**: sentence/clause-boundary-aligned blocks at equal token size |
| MoBA/NSA: no data or evaluation outside EN(±ZH) | **Q3 + benchmark**: Bangla concentration measurements + Bangla benchmark |
| bnContextQA: ≤5.3K tokens, closed dense API models only | **Benchmark**: 2K–64K synthetic ladder, depth×length, open models with attention access |
| OneRuler: 26 languages exclude Bengali | Benchmark plugging + Q3 design |
| RULER: single number per length, no depth-by-default | Depth×length heatmap methodology |
| MInference/Quest/H2O: training-free plateau (NSA staircase) | Native-training stance in related work |
| BigBird/RT: structural vs content windows without linguistic anchor | Q1 anchors global tokens/selections to sentence units |
| BanglaByT5/BengaliBPE: dense attention, tiny contexts | First Bangla efficiency-adaptation argument (Claim A) |

### 4.8 Experiment menu tie-ins

- **Q1 ablation:** MoBA baseline (B=512, top-3, 8K) vs same B snapped to sentence boundaries (Bangla tokenizer; rule-based danda segmentation), at equal average block size and token budget; measure LM loss + RULER-Bn retrieval; add KUMono-derived morphology blocks as a third condition if cheap.
- **Q2:** vary boundary alignment under (a) fixed uniform attention to blocks (structural), (b) MoBA top-k gate, (c) NSA-style compress+select; expect gate strength to modulate sensitivity. The current three-arm plan does not include (a); this is an open design gap.
- **Q3:** (a) attention-mass histograms vs position/morphological role (KUMono function-word list), comparing a matched-size EN model vs a BN model; (b) MInference-style per-head pattern classification on Bangla vs English; (c) GQA-group concentration analysis.
- **Benchmark:** RULER-Bn with 13 adapted tasks (multi-needle, variable tracking, aggregation, QA), 2K–64K, depth×length heatmap, “none” option, distractor curation per bnContextQA, effective-context threshold per RULER. Baselines: claimed-vs-effective context for every evaluated model.

---

## 5. Exploitable-gap register (G1–G8)

| # | Gap (with source paper) | What the thesis exploits | Maps to | Cost |
|---|---|---|---|---|
| **G1** | MoBA says “finer (more) blocks better” and stops before asking *which finer unit* — token, word, clause? (arXiv:2502.13189 ablations) | Sentence/clause-boundary-aligned blocks vs ruler-cut at equal token budget, on Bangla. Nobody anywhere has done this. | **Q1**, thesis claim 1 | Medium (needs trained models) |
| **G2** | All attention-concentration claims (H2O >95% sparse, HH power-law; MInference 3-shape heterogeneity) are English-only | Matched-language, matched-attention **controlled 2×n study** (same architecture, same token count, EN vs BN): mass distribution, per-head shapes, selected-block content morphology | **Q3**, paper-grade headline result | **Low** (analysis of pretrained + own models; no new training) |
| **G3** | Bengali absent from every synthetic long-context battery; bnContextQA caps at ≤5.3K natural QA | **RULER-Bn**: 2K–64K, depth×length heatmap, “none” option, Bangla-native needle machinery | Thesis contribution 2 (narrowed) | Medium |
| **G4** | No block-sparse LM trained for any low-resource/Indo-Aryan language | Train the first Bangla BSA LM (MoBA recipe at 30M/125M params, 2–4B tokens, 8K context); compare against matched dense | **Claim A**, Q1/Q2 substrate | **High** (big training run on lab PC 3060) |
| **G5** | No cross-language sparsity-efficiency language frontier exists | Bangla vs English quality-vs-sparsity curve at matched budget — “does Bangla tolerate equal/less sparsity?” | Q2+Q3 synthesis | Medium (rides on G4) |
| **G6** | Token-space vs linguistic-space block semantics unexplored | Quantify block-content divergence per tokenizer (BPE/byte); measure RULER-Bn retrieval failure attribution | Q1 benchmark layer | Low |
| **G7** | Mean-pooled block gate may fail differently on agglutinative text | Gate ablation: mean vs min/max vs morpheme-aware pooling | Stretch (optional chapter) | Medium |
| **G8** | Bangla positional bias only shown at ≤5.3K on closed API models | Extend the U-shape study to 2K–64K on open Bangla LLMs (cheap, immediate, publishable as a workshop paper) | Side paper / motivation section | **Low** |

**Read of the register:** G2 + G3 + G8 are computable **before any big training run** (weeks, not months). G4 is the capital investment that unlocks G1 and G5. This split defines the project's sequencing.

---

## 6. Related work not in the 18-paper core set

The following items are referenced in the project or were found during novelty scans. They are **not** part of the verified 18-paper set unless stated. Metadata is marked accordingly.

### 6.1 Adjacent sparse-attention work found in novelty scans

| Item | What is known | Verification status |
|---|---|---|
| **BARD10** — arXiv:2511.08085, Nov 2025 | Authorship attribution for Bangla; explicitly defers long-context Bangla benchmarks to future work. It does not pre-empt the benchmark claim. | ⚠️ arXiv ID and topic recorded; full title/authors not captured in the project files — verify before citing. |
| **HyScale** — arXiv:2610.32057 | Appears in an “Indic + sparse attention” query; benchmarks against MoBA/NSA. No language-focused claim recorded. | ⚠️ Only name/ID from a novelty scan; details unverified. |
| **INTRA** — arXiv:2610.34056 | Same query; benchmarked against MoBA/NSA. | ⚠️ Only name/ID; details unverified. |
| **DeepSeek Sparse Attention (DSA)** in DeepSeek-V3.2 | Production lineage of NSA-style sparse attention. Cited in the conversation as evidence that learned sparse attention is deployed at scale. | ⚠️ No paper citation captured; verify the technical report/model card before citing. |
| **Kimi / Moonshot deployment of MoBA** | Moonshot announced MoBA was deployed in Kimi. | ⚠️ Announced, not independently verified. |

### 6.2 Bangla models and datasets outside the core 18

| Item | What is known | Verification status |
|---|---|---|
| **TituLLM** | Official HF org `hishab`; models `hishab/titulm-llama-3.2-{1b,3b}-v{1.0,1.1,2.0}`; Llama-3.2 Community License; context 4096; 37B Bangla tokens; vocab 170k; paper arXiv:2502.11187. | ✅ HF card/model family checked 2026-11-07/21. ⚠️ Paper title/authors not recorded — verify. |
| **BongLLaMA** | Named by bnContextQA as a Bangla LLM. | ⚠️ Not independently located in this project. |
| **TigerLLM** | Named by bnContextQA as a recommended grounded-evaluation model. | ⚠️ Not independently located. |
| **BanglaRQA** | Bangla reading-comprehension dataset; 3,000 passages / 14,889 QA (sizes per bnContextQA). | ⚠️ Availability/license to verify. |
| **Bengali-SQuAD / SQuAD_Bn / BanglaQA** | Short-passage Bangla QA datasets named by bnContextQA. | ⚠️ Availability/license to verify. |
| **hishab short-context eval sets** | boolq_bn (15,942 examples), commonsenseqa-bn, openbookqa-bn, piqa-bn. | ✅ public on HF as recorded; ⚠️ licenses and task formats to verify. |
| **IndicCorp v2** | `ai4bharat/IndicCorpV2`; CC-0; `ben_Beng` ~29.6M rows; 275 GB total; ACL 2023. | ✅ HF card checked. ⚠️ Full paper citation not recorded. |
| **VĀCASPATI** | `Vacaspati/Vacaspati`; ~4.67M rows; MIT license; gated; 337 MB; IJCNLP-AACL 2023. | ✅ HF card checked. ⚠️ Full paper title/authors not recorded. |
| **SlimPajama-627B** | Public deduplicated RedPajama continuation; proposed English control. | ⚠️ Card fetch returned HTTP 401 via tool; verify in browser. |
| **C4** | `allenai/c4`; proposed English fallback; license recorded as ODC-BY in project notes. | ⚠️ Verify license on card. |
| **bnContextQA** | `github.com/labiba02/bnContextQA`; data/ + scripts/; no license file found; BLP-2025 paper. | ✅ repo checked; ⚠️ license/terms unresolved. |

### 6.3 Foundational and referenced work not collected as PDFs

These are cited in the conversation or the master review but were **not** part of the 18 extracted PDFs. Full citations should be verified before the thesis bibliography is finalized.

- **Sparse Transformer** — Child, Gray, Radford, Sutskever (2019), arXiv:1904.10509.
- **Longformer** — Beltagy, Peters, Cohan (2020), arXiv:2004.05150.
- **Landmark Attention** — Mohtashami & Jaggi (2023), arXiv:2305.16300 (verify).
- **Perceiver / Perceiver IO** — Jaegle et al. (2021/2022).
- **Compressive Transformer** — Rae et al. (2019).
- **Memorizing Transformer** — Wu et al. (2022).
- **StreamingLLM / attention sinks** — Xiao et al. (2023), arXiv:2309.17453 (verify).
- **InfLLM** — Xiao et al. (2024), arXiv:2402.04617 (verify).
- **YaRN** — Peng et al. (2023), arXiv:2309.00071 (verify).
- **Chinchilla** — Hoffmann et al. (2022), arXiv:2203.15556.
- **Mamba / Mamba-2** — Gu & Dao (2023/2024).
- **RWKV-v5** — Peng et al. (2024).
- **DeepSeek-V2 / V3 / R1** — DeepSeek-AI technical reports.
- **mT5 / BanglaT5** — Xue et al. (2020/2021).
- **ETC** — Ainslie et al. (2020).
- **Path-X / Path-256** — Long Range Arena tasks.
- **ByT5** — Xue et al. (2022), arXiv:2105.13626 (verify).
- **Lost in the Middle** — Liu et al. (2023), arXiv:2307.03172 (verify).
- **LongBench v2** — Bai et al. (2024).
- **LV-Eval** — Yuan et al. (2024) (verify).
- **FlashAttention-2 / FlashAttention-3** — Dao (2023/2024).
- **Kamradt's NIAH** — informal needle-in-a-haystack evaluation; cite as the origin of the popular NIAH format if used.

---

## 7. Bibliography (18 core papers)

1. N. Kitaev, Ł. Kaiser, A. Levskaya. **Reformer: The Efficient Transformer.** ICLR 2020. arXiv:2001.04451. https://arxiv.org/abs/2001.04451
2. A. Roy, M. Saffar, A. Vaswani, D. Grangier. **Efficient Content-Based Sparse Attention with Routing Transformers.** Google Research, 2020. arXiv:2003.05997. https://arxiv.org/abs/2003.05997
3. M. Zaheer, G. Guruganesh, A. Dubey, et al. **Big Bird: Transformers for Longer Sequences.** NeurIPS 2020. arXiv:2007.14062. https://arxiv.org/abs/2007.14062
4. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.** NeurIPS 2022. arXiv:2205.14135. DOI 10.52202/068431-1189. https://arxiv.org/abs/2205.14135
5. Z. Zhang, Y. Sheng, T. Zhou, et al. **H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.** NeurIPS 2023. arXiv:2306.14048. https://arxiv.org/abs/2306.14048
6. H. Jiang, Y. Li, C. Zhang, et al. **MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention.** NeurIPS 2024. arXiv:2407.02490. https://arxiv.org/abs/2407.02490
7. J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, S. Han. **Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference.** ICML 2024 (PMLR 235). **arXiv:2406.10774.** https://arxiv.org/abs/2406.10774
8. J. Yuan, H. Gao, D. Dai, et al. (DeepSeek-AI; PKU; UW). **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention.** 2025. arXiv:2502.11089 (v2). https://arxiv.org/abs/2502.11089 · code: https://github.com/deepseek-ai/NSA
9. E. Lu, Z. Jiang, J. Liu, et al. (Moonshot AI; Tsinghua; ZJU). **MoBA: Mixture of Block Attention for Long-Context LLMs.** Technical report, 2025. arXiv:2502.13189. https://arxiv.org/abs/2502.13189 · code: https://github.com/MoonshotAI/MoBA
10. Y. Bai, X. Lv, J. Zhang, et al. **LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.** 2023. arXiv:2308.14508. https://arxiv.org/abs/2308.14508
11. C.-P. Hsieh et al. **RULER: What's the Real Context Size of Your Long-Context Language Models?** COLM 2024. arXiv:2404.06654. https://arxiv.org/abs/2404.06654
12. Y. Kim, J. Russell, M. Karpinska, M. Iyyer. **One ruler to measure them all: Benchmarking multilingual long-context language models (OneRuler).** COLM 2025. arXiv:2503.01996. https://arxiv.org/abs/2503.01996
13. A. Ahmad, L. Adiba, N. Rasul, M. T. R. Laskar, S. Ahmed. **bnContextQA: Benchmarking Long-Context Question Answering and Challenges in Bangla.** BLP-2025 Workshop, pp. 357–365, Dec 23 2025. ACL Anthology 2025.banglalp-1.29. https://aclanthology.org/2025.banglalp-1.29/
14. S. Sarker. **BNLP: NLP Toolkit for Bengali.** 2021. arXiv:2102.00405. https://arxiv.org/abs/2102.00405
15. A. Akther, M. S. Islam, H. Sultana, A. K. Z. R. Rahman, S. Saha, K. M. Alam, R. Debnath. **Compilation, Analysis and Application of a Comprehensive Bangla Corpus KUMono.** IEEE Access, vol. 10, 2022. DOI 10.1109/ACCESS.2022.3195236. https://doi.org/10.1109/ACCESS.2022.3195236
16. G. C. Saha, H. Saha, R. Che Mat, N. H. Khan, B. Sarker. **Morphological Segmentation and Analysis of Bangla Text.** International Journal of Interactive Digital Media, Vol. 4(3), 2013. ISSN 2289-4098. *(No DOI recorded; verify the exact article URL.)*
17. F. A. Patwary, A. Al Noman. **Evaluating Subword Tokenization Techniques for Bengali: A Benchmark Study with BengaliBPE.** 2025. arXiv:2511.05324. https://arxiv.org/abs/2511.05324
18. P. Bhattacharyya, A. Bhattacharya. **BanglaByT5: Byte-Level Modelling for Bangla.** 2025. arXiv:2505.17102. https://arxiv.org/abs/2505.17102

---

## 8. Citation corrections and hygiene

| # | Issue | Correction |
|---|---|---|
| 1 | Quest arXiv ID listed as 2406.10747 in the archive | Correct ID is **2406.10774**. |
| 2 | NSA token count “260B” in the introduction | §4.1 says **270B**; cite 270B and note the internal discrepancy. |
| 3 | MoBA speedups quoted as general generation speedups | MoBA evaluates generation with **full attention**; quote prefill-side speedups and say so. |
| 4 | “First Bangla long-context benchmark” | Narrow to **first Bangla synthetic long-range retrieval benchmark with depth×length control**. bnContextQA covers natural QA at ≤5.3K. |
| 5 | “First block-sparse LM for any low-resource language” | Provisional. The literature search is not exhaustive; phrase as “to our knowledge” and record the search date. |
| 6 | LongBench scores compared without subset caveats | LongBench has 21 datasets; NSA reports selected subsets. Say which subsets and what budget. |
| 7 | TituLLM paper cited without title/authors | Verify arXiv:2502.11187 metadata before adding it to the bibliography. |
| 8 | VĀCASPATI and IndicCorp paper citations incomplete | The HF cards are verified; the paper citations need full metadata. |
| 9 | BARD10, HyScale, INTRA cited only by arXiv ID | Fetch and verify title/authors/claims before citing them as related work. |
| 10 | DeepSeek-V3.2 / DSA cited as production evidence | No technical report citation captured; verify before using as a factual claim. |

**Hygiene rule:** every number in the thesis should have a citation to a specific paper section/table, and every “first” claim should have a recorded search date. The per-paper cards are the source for the numbers; the bibliography is the source for the metadata.

---

*End of literature review. For how the gaps become experiments, see `methodology.md` and `experimental_design.md`. For unresolved novelty questions, see `open_questions.md` §2, Group B.*

