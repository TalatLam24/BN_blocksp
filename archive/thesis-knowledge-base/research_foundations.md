# Research Foundations — Technical Concepts for the Bangla Block Sparse Attention Thesis

**Compiled:** 2026-11-21
**Purpose:** explain, from the ground up, every technical concept needed to understand and defend this thesis. Written for a beginner researcher. Definitions are plain; formulas are included only where they make the idea more precise.
**Companion documents:** `methodology.md` · `experimental_design.md` · `literature_review.md`

**Style note:** this document avoids metaphorical explanations. When a term is introduced, it is defined directly, then illustrated with a concrete example from the project.

---

## 1. The language-model pipeline

### 1.1 Text, tokens, and token IDs

A **token** is a unit of text produced by a tokenizer. It can be a whole word, a word piece, a character, or a byte, depending on the tokenizer. A **vocabulary** is the fixed set of tokens the model can read and produce. Each token has an integer **ID**.

Example: the English sentence “I will go to school” might become:

```
["I", " will", " go", " to", " school"]  →  [40, 482, 271, 284, 1327]
```

A Bangla sentence may split more aggressively because the tokenizer's vocabulary was not designed for Bangla:

```
"আমি স্কুলে যাব"  →  ["আমি", " স্ক", "ুলে", " যাব"]  →  [ ... ]
```

The exact split depends on the tokenizer. **Tokenization is not a neutral preprocessing step**: it determines how many tokens a sentence costs, and therefore what fits inside a block or a context window.

### 1.2 Embeddings

Each token ID is mapped to a vector of `d_model` numbers, called an **embedding**. The embedding is learned during training. Positional information is added or injected separately (see §10.7 on RoPE).

At this point the input is a matrix:

```
X ∈ R^(n × d_model)
```

where `n` is the number of tokens and `d_model` is the width of the model.

### 1.3 Transformer layers

A transformer is a stack of identical **layers**. Each layer typically contains:

1. **Self-attention** — mixes information across token positions.
2. **Feed-forward network (FFN)** — a small MLP applied independently to each position.
3. **Residual connections** — adds the input of a sublayer to its output: `x + f(x)`.
4. **Normalization** — LayerNorm or RMSNorm, applied before or after the sublayers depending on architecture.

The output of the final layer is passed through a linear **language-model head** that produces one score (logit) per vocabulary item. A **softmax** converts those scores into probabilities:

```
p(token_t | token_<t) = softmax(logits_t)
```

The model is trained to assign high probability to the actual next token.

---

## 2. Self-attention, precisely

### 2.1 Queries, keys, and values

For each token position `i`, the model computes three vectors from its hidden state `x_i`:

```
q_i = x_i W_Q
k_i = x_i W_K
v_i = x_i W_V
```

- **Query (`q_i`):** what position `i` is looking for.
- **Key (`k_i`):** what position `i` offers to other positions.
- **Value (`v_i`):** the content position `i` passes on if it is attended to.

`W_Q`, `W_K`, and `W_V` are learned weight matrices. They are part of the model's parameters and are fixed after training.

Stacking all positions gives matrices `Q`, `K`, `V` of shape `n × d_k` (where `d_k` is the head dimension).

### 2.2 Scaled dot-product attention

The standard formula for one attention head is:

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + M ) V
```

- `Q K^T` is an `n × n` matrix of dot products. Entry `(i, j)` measures how much query `i` matches key `j`.
- `/ sqrt(d_k)` keeps the dot products from growing too large as the head dimension increases.
- `M` is a mask. For causal language modeling, `M[i,j] = -∞` for `j > i` (future positions) and `0` otherwise. After softmax, future positions get probability zero.
- `softmax` is applied **row by row**, so each query's attention weights sum to 1.
- Multiplying by `V` produces a weighted average of the value vectors.

The result is an `n × d_k` matrix: one new representation per token.

### 2.3 Why the cost is O(n²·d)

The matrix `Q K^T` has `n²` entries. Computing each entry costs `O(d_k)` operations. Therefore the score computation is `O(n²·d_k)`. The softmax and the multiplication by `V` are also `O(n²·d_k)`.

Memory is also a problem: a naive implementation stores the `n × n` attention matrix. For `n = 65,536`, that is over 4 billion entries per head per layer. This is why exact attention at long context is expensive even on modern GPUs.

Causality does not change the asymptotic cost. It zeroes out roughly half the matrix, but the remaining half is still quadratic.

### 2.4 Multi-head attention

Instead of one attention operation, the model runs `h` **heads** in parallel. Each head has its own smaller `W_Q`, `W_K`, `W_V` projections. The head outputs are concatenated and projected by an output matrix `W_O`.

Heads allow the model to learn different relation types at different positions. In the sparse-attention literature, different heads often learn different attention patterns (for example, local, vertical, or block-sparse patterns). This is why per-head analysis matters for Q3.

### 2.5 Attention weights versus model weights

This distinction is essential and was a specific teaching point in the project.

- **Model weights (parameters):** the learned numbers stored in the model file after training — `W_Q`, `W_K`, `W_V`, `W_O`, FFN matrices, embeddings, normalization parameters. They are fixed for a given checkpoint and are the same for every input.
- **Attention weights (attention matrix):** the `n × n` matrix computed **fresh on every forward pass** from the current input. Entry `(i,j)` says how much token `i` attends to token `j` for this particular input. It is not stored in the model file.

A trained model does **not** “know” blocks or sentence boundaries. Blocks are a slicing rule that the code applies to the input sequence before or during the attention computation. The model's weights contain statistical patterns that make some attention patterns more likely, but the block structure is imposed by the implementation.

### 2.6 A concrete attention example

Consider a three-token sequence: `["সে", "স্কুলে", "গেল"]` (“he went to school”). For the token `গেল` (“went”), the query may match strongly with `স্কুলে` (“school”) and weakly with `সে` (“he”). After softmax, the weights might be:

```
গেল attends to:   সে 0.15,  স্কুলে 0.80,  গেল 0.05
```

The new representation of `গেল` is a weighted blend of the three value vectors. This is the entire operation: compare, normalize, blend. Everything else in attention is engineering around this operation.

---

## 3. Training a language model

### 3.1 Next-token prediction

Given a token sequence `x_1, ..., x_T`, the model is trained to predict `x_t` from `x_<t`. At each position it produces a probability distribution over the vocabulary. The loss for that position is the negative log-probability of the correct token:

```
loss_t = -log p(x_t | x_<t)
```

The total loss is the average over positions (and over the batch).

### 3.2 Cross-entropy and perplexity

The average negative log-probability is the **cross-entropy loss**. **Perplexity** is the exponential of the average loss:

```
perplexity = exp(average_loss)
```

Perplexity has an interpretation: it is roughly the effective number of equally likely choices the model is uncertain among. Lower is better. A perplexity of 20 means the model's uncertainty is roughly equivalent to choosing among 20 equally likely tokens.

Loss and perplexity are monotonic transformations of each other, so a lower loss always means a lower perplexity. Papers often report loss because it is numerically stable and comparable across tokenizers; perplexity is more interpretable but tokenizer-dependent.

### 3.3 Gradient descent

Training adjusts the parameters to reduce the loss. The gradient of the loss with respect to each parameter is computed by backpropagation. An optimizer (for example AdamW) updates each parameter in the direction that reduces the loss:

```
θ ← θ - η · ∇θ L
```

where `η` is the learning rate. In practice, modern training uses adaptive optimizers, learning-rate schedules (warmup then decay), weight decay, and gradient clipping.

### 3.4 Batches, steps, and epochs

- **Batch:** a group of sequences processed together in one forward/backward pass.
- **Step:** one optimizer update.
- **Epoch:** one pass over the training dataset.

For large language-model pretraining, “epochs” are less meaningful because the corpus is huge and the model rarely sees the same document twice. Training is usually measured in **tokens seen** or **steps**.

### 3.5 Training, validation, and test splits

- **Training set:** used to update parameters.
- **Validation set:** used to tune hyperparameters and select checkpoints. The model does not train on it.
- **Test set:** used once, at the end, to report final performance.

For language modeling, splits must be **document-based**. If random chunks of the same document appear in both training and validation, the model can memorize and the validation score becomes optimistic. This is why D-46 requires document-based splits.

### 3.6 Overfitting and underfitting

- **Overfitting:** the model performs well on training data but poorly on unseen data. It has memorized rather than generalized.
- **Underfitting:** the model performs poorly on both. It is too small, undertrained, or misconfigured.

A validation loss curve that rises while training loss falls is a sign of overfitting. In large-scale language-model pretraining, the model is often stopped before overfitting becomes severe, using a held-out validation set.

### 3.7 Scaling laws

A **scaling law** describes how loss falls as model size, data size, and compute increase. Empirically, the curve is smooth and predictable over several orders of magnitude. The exact constants depend on data and architecture; the shape is the useful part.

For this thesis, a **mini scaling law** means training the same architecture at two or three sizes (for example, 30M and 125M) and plotting loss against size. The point is not to derive a new law; it is to check that the sparse-vs-dense gap does not grow with scale.

The Chinchilla result (Hoffmann et al., 2022) is often cited for the idea that model size and training tokens should be scaled together. It is not a requirement for this thesis; it is context for why 2–4B tokens at 30M–125M parameters is a reasonable small-scale regime.

### 3.8 Supervised fine-tuning (SFT)

**Pretraining** teaches next-token prediction on raw text. **Supervised fine-tuning** continues training on prompt → answer pairs. The loss is usually computed only on the answer tokens, not the prompt tokens, because the goal is to learn the answer distribution.

This detail matters for MoBA: when prompt tokens are masked from the loss, gradients must flow through the context to reach the answer. Sparse attention can constrain that flow. MoBA's fix — keep the last few layers full-attention during SFT — is a practical response.

### 3.9 Long-context adaptation

A model pretrained at 8K tokens may not generalize to 32K or 128K. **Long-context adaptation** continues training on longer documents, often with a modified position-encoding scheme. **RoPE** (rotary position embedding) encodes relative position through rotations; **YaRN** and similar methods rescale or interpolate RoPE frequencies to extend the effective context.

The thesis plans 8K as the main context and an optional 8K→16K continuation. The details of the position-encoding extension are open (`open_questions.md`).

---

## 4. Parameters, context length, and what a model “remembers”

### 4.1 Parameters are not token memory

A 30M-parameter model has 30 million learned numbers. These numbers encode statistical patterns: which token sequences are likely, how to transform representations, how to attend. They are **not** one memory slot per token, and the model does not store the training corpus verbatim in its weights.

This was a specific correction in the project. The statement “30M parameters = memory for 30M tokens” is false.

### 4.2 Context length

**Context length** is the maximum number of tokens the model can process in one forward pass. If a model has an 8,192-token context and you feed it 10,000 tokens, the implementation must truncate, chunk, or use a sliding window; attention cannot see all 10,000 at once unless the architecture supports it.

Context length is a property of the architecture and the position-encoding scheme, not of the parameter count. A 30M model can have an 8K context; a 7B model can have a 128K context. The two numbers are independent, though both affect memory.

### 4.3 Memory grows with context

During inference, the model stores the keys and values of past tokens in a **KV cache**. Its size is approximately:

```
KV cache bytes ≈ 2 × n_layers × n_heads × d_head × n_tokens × bytes_per_value
```

The factor 2 is for keys and values. At long context, the KV cache can dominate memory. This is why sparse attention and KV-cache eviction are active research areas.

### 4.4 Compute rule of thumb

A commonly used approximation for transformer training compute is:

```
training FLOPs ≈ 6 × N_parameters × N_tokens
```

and for forward inference:

```
forward FLOPs ≈ 2 × N_parameters × N_tokens
```

These are rough rules of thumb, not exact counts. They are useful for sanity-checking a training plan, not for claiming precise speedups.

---

## 5. Inference: prefill and decode

### 5.1 Two phases

- **Prefill:** the model processes the entire prompt at once. All tokens are known, so the computation is a large matrix multiplication. This phase is compute-heavy and parallelizable.
- **Decode:** the model generates one token at a time. To produce token `t`, it must read the KV cache of all previous tokens. This phase is memory-bandwidth-heavy: the GPU spends more time moving data than doing arithmetic.

### 5.2 Why decode is memory-bound

A GPU has two relevant budgets: arithmetic throughput (FLOPs/s) and memory bandwidth (bytes/s). During decode, each generated token requires reading the entire KV cache, but only a small amount of arithmetic per byte. The result is that decode is limited by memory bandwidth, not by FLOPs.

This is why sparse attention can speed up decode dramatically: if a query attends to fewer KV entries, the model reads less memory. NSA reports reading the equivalent of 5,632 tokens instead of 65,536 at 64K context, which is the basis of its ~11.6× decode speedup estimate.

### 5.3 Latency and throughput

- **Latency:** time to produce one token or one request.
- **Throughput:** tokens or requests per second across a batch.

A method can improve one and hurt the other. The thesis should report both where possible, and always report wall-clock time on the actual hardware (D-50).

---

## 6. Sparsity: the core idea

### 6.1 Attention with a mask

Instead of computing all `n²` query–key pairs, sparse attention computes only a subset. This is expressed with a binary mask `M`:

```
O_i = Σ_j M[i,j] · softmax_{j : M[i,j]=1}(q_i · k_j / sqrt(d)) · v_j
```

The softmax is taken only over the allowed positions, so the weights still sum to 1. The output is still an exact weighted average of the selected values. The only change is **which pairs are allowed**.

### 6.2 What “sparse” does and does not mean

- It does **not** mean tokens are deleted or compressed.
- It does **not** mean the remaining attention is approximate. Inside the selected set, softmax attention is exact.
- It **does** mean many query–key pairs are never computed, and their values are never read.

This distinction is the difference between block sparse attention and compression methods such as Perceiver or Compressive Transformer, which summarize content into fewer vectors.

### 6.3 Static versus dynamic masks

- **Static mask:** the allowed pattern is fixed by position. Examples: sliding window, dilated pattern, global tokens, random edges, BigBird's combination.
- **Dynamic mask:** the allowed pattern depends on the input content. Each query scores candidate blocks and selects the top-k. MoBA and NSA are dynamic.

The thesis uses a **fixed block formation** (ruler or sentence-aligned) and **dynamic selection** within that formation. This distinction is D-10.

### 6.4 Block sparsity

Token-level sparsity is theoretically fine but slow on GPUs, because scattered memory access prevents efficient dense matrix operations. **Block sparsity** groups tokens into contiguous blocks of size `b` and decides at the block level:

- A query block either attends to an entire key block or skips it.
- Inside a selected block pair, attention is computed as an ordinary dense `b × b` tile.
- The tiles are contiguous in memory, so tensor cores can process them efficiently.

If `B = n/b` blocks and each query block selects `k_b` key blocks, the number of computed scores is approximately `n · b · k_b`. With `b` and `k_b` constant, this is linear in `n`.

### 6.5 The complexity ladder

| Design | Work per token | Growth when context doubles |
|---|---|---|
| Dense attention | `n` comparisons | ~4× (quadratic) |
| Block sparse exact attention | `b · k_b` comparisons | ~2× (linear) |
| Block scoring for selection | `n/b` block scores | ~4× in form, but divided by `b` |
| Sliding window only | `w` comparisons | ~2× (linear) |

The selection stage is still quadratic in form: `O(n²·d/b)`. It is a residual quadratic term with a small constant. A thesis that claims “O(n)” must state this honestly. The exact-attention stage is linear; the selection stage is a discounted quadratic.

### 6.6 Why sparsity only pays at long context

At `n = 4,096`, a 512-token block is 1/8 of the sequence. Skipping most blocks saves relatively little because the sequence is short. At `n = 65,536`, a 512-token block is 1/128 of the sequence, and skipping most blocks saves an order of magnitude. This is why the thesis targets 8K–16K and why the benchmark goes to 64K.

### 6.7 Coverage and failure modes

Sparse attention can fail on exact long-distance retrieval. A sliding-window model physically cannot see a token 30,000 positions back in one layer. The standard remedies are:

- **Local window:** always attend to nearby tokens.
- **Global blocks/tokens:** a few positions everyone can read, providing two-hop reachability.
- **Random edges:** random connections that keep the attention graph connected (BigBird).
- **Depth:** information can propagate through multiple layers, so a token can reach a distant region indirectly.
- **Top-k redundancy:** selecting several blocks reduces the chance that all relevant content is missed.

The thesis's benchmark (RULER-Bn) is specifically designed to stress exact retrieval, because that is the capability sparse attention most endangers.

---

## 7. MoBA: Mixture of Block Attention

### 7.1 The core recipe

MoBA (Lu et al., 2025, arXiv:2502.13189) keeps exact softmax attention but restricts each query to a small set of blocks:

1. **Partition** the sequence into contiguous blocks of `B` tokens.
2. **Summarize** each block by the mean of its key vectors:
   ```
   s_j = (1/B) Σ_{t in block j} k_t
   ```
   This summary is parameter-free and computed on the fly.
3. **Score** each query against each block summary: `score(i,j) = q_i · s_j` (optionally with a softmax over blocks).
4. **Select** the top-k blocks, with the query's own block always included without gating. Under the working interpretation, `k` counts the own block, so `k = 3` means the own block plus two history blocks (Q-23).
5. **Mask** future blocks to preserve causality.
6. **Attend exactly** to the real tokens in the selected blocks, renormalizing the softmax over the selected set.

No new parameters are introduced. MoBA is a drop-in replacement for a full-attention layer.

### 7.2 The three rules that are easy to miss

1. **Own block always on.** The query's current block is attended without any gate. This guarantees local context is never lost to a bad selection.
2. **No future blocks.** The gate may only score blocks before the current position. This is a causality requirement, not an optional detail.
3. **Renormalized softmax.** The softmax is computed only over the selected tokens, so the weights sum to 1 within the selected set.

### 7.3 Sparsity calculation

At 8K context, `B = 512`, and a top-3 configuration that includes the current block plus two history blocks, each query attends at most `3 × 512 = 1,536` tokens out of 8,192. The fraction attended is 18.75%, so the sparsity is 81.25%.

At 1M context with `B = 4096` and top-12, each query attends at most 12 blocks of 4,096 = 49,152 tokens out of 1,048,576, which is 4.69% — a sparsity of 95.31%.

### 7.4 Published evidence

- **Scaling:** five model sizes (568M–2.1B), 8K context, B=512, top-3. Validation loss within 0.001 of full attention at every size.
- **Granularity:** at 32K and fixed 75% sparsity, more/smaller blocks beat fewer/larger blocks. The coarsest configuration is measurably worse (~0.01 loss gap). This is the ablation Q1 extends to linguistic boundaries.
- **Hybrid:** 90% MoBA → 10% full attention matches dense trailing loss without a loss spike.
- **SFT:** sparse layers underperform when prompt tokens are loss-masked; keeping the last few layers full fixes it.
- **Deployment:** Llama-3.1-8B extended to 1M context, B=4096, top-12, 29 MoBA layers + last 3 full. MMLU 0.4903 vs 0.4904; GSM8K 0.7278 vs 0.7142; LongBench 0.4828 vs 0.4821; RULER@128K 0.7818 vs 0.7849; NIAH green to 1M; 6.5× prefill at 1M.

**Important qualification:** MoBA evaluates generation with full attention, so its reported speedups are prefill-side. Do not quote them as end-to-end generation speedups (S-10).

### 7.5 Why MoBA is the primary method here

- It is the simplest modern natively trainable block-sparse design.
- It has an official open repository (github.com/MoonshotAI/MoBA).
- Its scaling configuration (512/top-3 at 8K) matches the thesis's planned regime.
- It isolates the variable the thesis cares about: block boundaries.

NSA is more powerful but more complex; it is the reference design, not the implementation target (D-02).

---

## 8. NSA: Native Sparse Attention

### 8.1 The two critiques

NSA (Yuan et al., 2025, arXiv:2502.11089) begins with two arguments:

1. **Bolted-on sparsity does not teach the model.** Training dense and masking at inference starves a model that learned to use full access. Quality collapses. The fix is to train with sparsity from step 0 (“natively trainable”).
2. **Token-level sparsity wastes the GPU.** Scattered reads are memory-bound. Sparsity must produce large contiguous chunks that tensor cores can process.

### 8.2 The three branches

For each query, NSA computes three outputs and blends them with learned weights:

1. **Compressed branch (“map”).** Keys and values are pooled into coarse tokens. In the paper, blocks of 32 keys are compressed with a small learnable MLP, with stride 16 (overlapping windows so nothing falls between pools), plus positional tags. A 100K-token document becomes roughly 6,250 coarse tokens. The query sweeps this coarse map cheaply.
2. **Selected branch (“shelves”).** The top 16 blocks of 64 real tokens are selected using scores derived from the compressed branch. One initial block and two local blocks are always forced in. The selected blocks are read exactly, token by token.
3. **Sliding window (“safety net”).** The last 512 tokens are always attended, ungated. The branches are deliberately isolated during training so the model does not lazily rely on the window.

### 8.3 The blend gate

A small learned projection produces three weights per token per head, mixing the compressed, selected, and window outputs. This is the **blending** sense of “gate,” distinct from the **routing/selection** sense used in MoBA (§9.3).

### 8.4 GQA-group selection

Modern models use **grouped-query attention (GQA)**: several query heads share one key/value group. If each head selected its own blocks, the GPU would have to read the union of all heads' selections, destroying the memory saving. NSA forces all heads in a group to share one selection, so the kernel reads one contiguous KV chunk per group. This is a hardware-alignment detail that makes the speedup real.

### 8.5 Published evidence

- **Pretraining:** 27B-parameter MoE (3B active), 270B tokens, 8K context, sparse from scratch. Loss consistently below dense.
- **General benchmarks:** better on 7 of 9; GSM8K +0.034, DROP +0.042, BBH +0.024; MMLU essentially tied (0.565 vs 0.567).
- **NIAH at 64K:** perfect at every depth × length.
- **LongBench at equal 2,560-token budget:** H2O 0.303 < InfLLM 0.383 < Quest 0.392 < Exact-Top 0.423 < Full 0.437 < NSA 0.469.
- **Long chain-of-thought:** after R1 distillation, AIME24 0.121 vs dense 0.046 at 8K generation.
- **Speed at 64K:** 9.0× forward, 6.0× backward, ~11.6× decode.

**Token-count discrepancy:** the introduction says 260B tokens; §4.1 says 270B. Cite 270B and note the internal discrepancy (S-09).

### 8.6 MoBA versus NSA

| Dimension | MoBA | NSA |
|---|---|---|
| Philosophy | Minimal change: one routing gate | Full redesign: three readers + hardware engineering |
| Selection | Query vs mean-Key block tag, top-k | Coarse map scores, top blocks, rankings reused |
| Local guarantee | Own block always on | 512-token window always on; 1 start + 2 local blocks forced |
| Blending | One selection, no branch blend | Learned blend of three branch outputs |
| Training | Sparse pretraining, optional dense finish | Natively sparse from step 0, branches isolated |
| Complexity | Lower | Higher |
| Role in this thesis | Primary implementation | Reference design and comparison vocabulary |

---

## 9. Related machinery and terminology

### 9.1 Sliding window

A fixed local attention pattern: each token attends to the previous `w` tokens (and itself). Cost is `O(n·w·d)`, linear in `n`. It is cheap and handles local grammar, but it cannot see beyond `w` in one layer. MoBA's own-block rule and NSA's 512-token branch are forms of local attention.

### 9.2 Global blocks / global tokens

A small set of positions or blocks that every token can attend to. They act as hubs: any token can reach any other in two hops (token → hub → token). Longformer and BigBird use global tokens; NSA forces a start-of-document block and two local blocks into its selection.

### 9.3 Gate: two senses

- **Routing/selection gate:** decides which blocks a query reads. MoBA's top-k gate is this sense.
- **Blending gate:** decides how to combine the outputs of several branches. NSA's three-way blend is this sense.

“Ungated” means a component is always on by rule, not scored. MoBA's own block and NSA's window are ungated.

### 9.4 Mixture of Experts (MoE)

A transformer layer with many parallel FFN “experts” and a learned router that activates only a few experts per token. This increases parameter count without increasing compute per token. MoBA borrows the routing idea for blocks: blocks are the “experts,” and the gate selects a few. NSA uses an MoE backbone (72 experts, 6 active per token) and reports 3B active parameters out of 27B total.

### 9.5 Distillation

Training a smaller “student” model on outputs generated by a larger “teacher” model. NSA distills reasoning traces from DeepSeek-R1 into its sparse model for the AIME experiment. Distillation is optional for this thesis; it is mentioned because it appears in the source papers.

### 9.6 FlashAttention and IO-awareness

FlashAttention (Dao et al., 2022) computes exact attention in tiles, keeping intermediate results in fast on-chip memory (SRAM) and minimizing reads/writes to high-bandwidth memory (HBM). It does not change the mathematical result; it changes the memory traffic. Block-sparse FlashAttention adds a tile mask on top of the same tiling strategy.

The lesson for this thesis: **FLOPs are not the whole story.** A method that reduces FLOPs but increases memory traffic can be slower in wall-clock time. This is why D-50 requires wall-clock measurements.

### 9.7 Tensor cores, FP16, and BF16

Tensor cores are GPU units specialized for dense matrix multiplication. They operate on low-precision formats such as FP16 and BF16, with accumulation in FP32. Models are typically trained in mixed precision: weights and activations in FP16/BF16, some accumulations in FP32.

- The **RTX 3060** (Ampere) has Tensor Cores and supports BF16.
- The **GTX 1660** (Turing TU116) does **not** have Tensor Cores and does not support BF16. FP16 is supported, but throughput is lower. FlashAttention support on this GPU is limited and must be tested.

These are hardware notes to verify in M1, not project decisions.

### 9.8 GQA, MQA, and MHA

- **MHA (multi-head attention):** each head has its own Q, K, V.
- **MQA (multi-query attention):** all heads share one K/V.
- **GQA (grouped-query attention):** groups of heads share one K/V.

GQA reduces KV-cache size and memory traffic. It also creates the “selection-sharing” issue described in §8.4. Small thesis models may use MHA; this is an open configuration decision.

### 9.9 RoPE and YaRN

**RoPE (rotary position embedding)** encodes position by rotating query/key vectors by an angle proportional to position. **YaRN** is a method for extending RoPE to longer contexts by rescaling frequencies. The thesis's main context is 8K; an optional continuation may use a RoPE/YaRN-style extension to 16K.

---

## 10. Evaluation: what the numbers mean

### 10.1 Language-modeling loss and perplexity

The primary quality metric is next-token loss on held-out text. Lower is better. Perplexity is `exp(loss)`. Because perplexity depends on the tokenizer, comparisons across tokenizers are not meaningful; comparisons between models using the same tokenizer are.

### 10.2 Trailing loss

Trailing loss computes the loss only on the last few tokens of long documents. It isolates whether the model can use information from deep inside the context. A model that ignores the beginning of a document may still have low average loss, because most tokens are local; trailing loss exposes this.

### 10.3 NIAH (Needle in a Haystack)

A synthetic retrieval test:

1. Fill a long context with filler text.
2. Plant a small fact (“the magic number is 723194”) at a chosen depth.
3. Ask a question whose answer is that fact.
4. Score exact match.

The result is usually a **heatmap**: one axis is context length, the other is needle depth. Each cell is pass/fail or accuracy. A perfect result is green everywhere.

### 10.4 RULER

RULER (Hsieh et al., 2024) generalizes NIAH to 13 tasks in four categories: retrieval, multi-hop tracing, aggregation, and QA. It introduces the idea of **effective context length**: the maximum length at which the model's average score stays above a threshold (the paper uses 85.6%, the average of Llama2-7B at 4K). A model may claim 128K context but have an effective context of 32K.

RULER's own limitation is that it often reports a single number per length rather than a depth × length grid. The thesis's RULER-Bn makes the grid explicit.

### 10.5 LongBench

LongBench (Bai et al., 2023) is a bilingual (English + Chinese) real-text benchmark with 21 datasets across six categories: single-document QA, multi-document QA, summarization, few-shot learning, synthetic tasks, and code completion. It has no Bengali. It is useful as a methodological template, not as an evaluation target for Bangla.

### 10.6 OneRuler

OneRuler (Kim et al., 2025) is a multilingual synthetic benchmark covering 26 languages. It includes a “nonexistent needle” option to prevent models from always answering “present.” Bengali is **not** among the 26 languages. Its key finding — the low-resource vs high-resource gap widens from ~11% at 8K to ~34% at 128K — is a major motivation for the thesis.

### 10.7 Exact match (EM) and F1

- **Exact match:** the model's answer string exactly equals the gold answer (after normalization). Strict.
- **F1:** token-level overlap between the predicted and gold answers, balancing precision and recall. More forgiving.

Retrieval benchmarks often report both. A model can have high F1 but low EM if it produces the right content in a different form.

### 10.8 Short-context benchmarks

Long-context ability should not come at the cost of short-context competence. The thesis plans a sanity suite of Bangla tasks: boolq_bn, commonsenseqa-bn, openbookqa-bn, piqa-bn, and possibly BanglaRQA/SQuAD_Bn. These are multiple-choice or QA tasks with automatic scoring.

### 10.9 Speed and memory metrics

- **Prefill latency:** time to process the prompt.
- **Decode latency per token:** time to generate one token.
- **Throughput:** tokens/second.
- **Peak memory:** maximum GPU memory used.
- **Attention forward/backward time:** isolated kernel timing.
- **Memory traffic:** bytes read/written, especially during decode.

Report the hardware, batch size, sequence length, precision, and software versions. A speedup without these details is not reproducible.

### 10.10 Statistical significance

A single training run cannot distinguish a real effect from random seed variation. The thesis should report:

- number of seeds per condition,
- mean and standard deviation,
- confidence intervals,
- paired comparisons where possible,
- effect sizes, not only p-values,
- correction for multiple comparisons if many tests are run.

The benchmark plan uses ≥20 independent examples per cell. The number of **training** seeds is not yet decided (open question). At minimum, the main arms should be compared with more than one training seed if compute allows; otherwise, the limitation must be stated explicitly.

### 10.11 A calibration heuristic

In the source papers, differences of ~0.001 are usually noise, ~0.01 is small, and ~0.03+ is a real difference on benchmark averages. This is a heuristic, not a universal rule. Always report variance.

---

## 11. Bangla linguistics and tokenization

### 11.1 Morphological richness

Bangla is described in the project's sources as morphologically rich and highly inflectional. A single verb root can take many inflected forms; the IJIDM 2013 paper states **up to 168 distinct forms per verb root**. This matters because a tokenizer that splits inflectional suffixes produces more tokens per word, and a fixed token block then contains fewer words.

### 11.2 Corpus statistics from KUMono

KUMono (IEEE Access 2022) reports:

- 353.55M tokens,
- 1,686,270 unique words,
- 1,292,527 articles,
- 18 categories,
- average word length 5.34 characters,
- 273.53 words per article,
- function words ≈35.57% of running text,
- Bangla is type-token sparser than English but less sparse than Arabic.

These numbers motivate the hypothesis that Bangla attention may concentrate differently from English, but they do not prove it. That is what Q3 is for.

### 11.3 Token inflation

Two published measurements frame the problem:

- **BengaliBPE (arXiv:2511.05324):** a Bengali-specific BPE with Unicode normalization, grapheme-level initialization, and morphology-aware merges yields **0.363 tokens per character**, about 2× the generic BPE rate of ~0.18.
- **BanglaByT5 (arXiv:2505.17102):** byte-level modeling yields **7.96 tokens per word** (Google-byt5-small: 15.02; BanglaT5: 1.20). A 512-token context is roughly **5 sentences**.

A derived estimate used in the thesis:

```
0.363 tokens/char × 5.34 chars/word ≈ 1.94 tokens/word
```

So a 512-token block holds roughly:

```
512 / 1.94 ≈ 264 Bangla words
```

Under a common English BPE rate of ~1.3 tokens/word, 512 tokens hold roughly:

```
512 / 1.3 ≈ 394 English words
```

Under byte-level Bangla, 512 tokens hold roughly:

```
512 / 7.96 ≈ 64 words
```

These are approximations, not exact constants. Their purpose is to show that **the same token block carries different amounts of linguistic content in different languages and tokenizers**. That is the quantitative opening for Q1.

### 11.4 The danda and sentence segmentation

Traditional Bangla text uses the **danda** (`।`) as a sentence-ending punctuation mark, alongside modern punctuation such as `?` and `!`. Sentence segmentation is not trivial because:

- danda usage is inconsistent in web text,
- abbreviations and decimal numbers can contain periods,
- quotations and nested punctuation complicate boundaries,
- some documents use newlines instead of punctuation.

The thesis plans a rule-based danda segmenter plus a BNLP/tool pass, followed by a manual audit of ~200 sentences. Segmentation quality is **load-bearing** for Q1: if the aligned arm's sentence boundaries are wrong, the experiment does not test linguistic alignment.

### 11.5 Unicode normalization

Bangla script has multiple Unicode representations for some visually similar sequences. **NFC (Normalization Form C)** is the standard composed form. Applying NFC before tokenization and segmentation reduces spurious variation. bnContextQA reportedly normalized script forms; the thesis should adopt a documented normalization policy and keep it identical across arms.

### 11.6 Why this matters for block design

A ruler-cut block at token 512 may fall in the middle of a word, a clause, or a sentence. A sentence-aligned block ends at a linguistic boundary. In English, a 512-token block is already several sentences; in Bangla, it may be fewer sentences and more fragmented words. The thesis asks whether snapping boundaries to sentences improves the model's ability to use the block. That is a testable, language-specific question.

---

## 12. Experimental logic for beginners

### 12.1 Variables

- **Independent variable:** the thing you change. In Q1, it is the block-formation rule (ruler vs sentence-aligned). In Q3, it is the language (Bangla vs English).
- **Dependent variable:** the thing you measure. Loss, perplexity, retrieval accuracy, attention concentration, wall-clock time.
- **Control variable:** the thing you hold fixed. Model size, tokenizer, data, token budget, context length, top-k, training schedule, seeds.

### 12.2 Controlled ablation

An **ablation** removes or changes one component to see its effect. Q1 is an ablation of block formation: same model, same data, same budget, different boundary rule. If the aligned arm wins, the boundary rule is the likely cause — provided everything else is matched.

### 12.3 Confounding

A **confound** is a variable that changes alongside the independent variable and could explain the result. Example: if the aligned arm also gets more tokens or a different tokenizer, a quality difference cannot be attributed to alignment. The matching protocol (D-09) exists to prevent this.

### 12.4 Baselines

A **baseline** is the reference point. The dense twin is the quality baseline. The ruler-cut sparse arm is the mechanism baseline. Without both, the result is uninterpretable: a sparse model that beats a weak baseline may still be worse than dense.

### 12.5 Matched budgets

When comparing sparse and dense models, match the **token budget** (tokens seen during training) and the **attention budget** (tokens attended per query at evaluation). Otherwise, a sparse model may win simply because it was trained longer or attends to more tokens. NSA's equal 2,560-token comparison is the model to follow.

### 12.6 Seeds and variance

A **seed** controls random initialization, data order, and dropout. Different seeds produce different results. If the difference between arms is smaller than the seed-to-seed variation, the result is not credible. Report mean ± standard deviation and the number of seeds.

### 12.7 Statistical tests

For two conditions across multiple seeds, a paired t-test or a non-parametric alternative (Wilcoxon) can test whether the mean difference is distinguishable from zero. For many conditions, correct for multiple comparisons (Holm–Bonferroni or Benjamini–Hochberg). Report effect sizes and confidence intervals, not only p-values. These are recommendations; the final analysis plan is open (`open_questions.md`).

### 12.8 Contamination

**Contamination** occurs when evaluation data overlaps training data. A model can then “retrieve” a needle it has already seen. The thesis must de-duplicate benchmark haystack and needles against training/test documents, and keep bnContextQA strictly for evaluation.

### 12.9 Reproducibility

A result is reproducible if another researcher can obtain the same numbers from the released code, data, configuration, and seeds. The thesis should release:

- code and configuration files,
- tokenizer,
- data preprocessing scripts,
- benchmark generator and scorer,
- model checkpoints where licenses permit,
- a table of hardware/software versions,
- exact commands to reproduce the main tables.

---

## 13. Hardware foundations

### 13.1 GPU memory (VRAM)

VRAM holds model weights, activations, gradients, optimizer state, and the KV cache. Training memory is much larger than inference memory because gradients and optimizer state are stored. A 125M-parameter model in FP16 needs ~0.25 GB for weights alone; training with AdamW can need several times that, plus activations. This is why 12 GB is workable for small models at 8K with mixed precision and gradient checkpointing, but not for large models.

### 13.2 Mixed precision

Training in FP16 or BF16 reduces memory and speeds up matrix multiplication on Tensor Cores. **BF16** has a wider exponent range and is more stable; **FP16** has more mantissa precision but can overflow. The RTX 3060 supports BF16; the GTX 1660 does not. Loss scaling may be needed for FP16.

### 13.3 Gradient checkpointing

Instead of storing all activations for the backward pass, gradient checkpointing recomputes some of them. This saves memory at the cost of extra compute. It is a standard tool for fitting long-context training into a small GPU.

### 13.4 FlashAttention compatibility

FlashAttention kernels require specific GPU architectures and software versions. The RTX 3060 (Ampere) is supported by FlashAttention-2. The GTX 1660 (Turing TU116) has limited or no support depending on the version. M1 must test this before assuming the MoBA kernel will run on the home machine.

### 13.5 Tokens per second (tok/s)

The practical measure of training throughput. It depends on model size, sequence length, batch size, precision, kernel implementation, and GPU. The thesis's compute estimates are not credible until tok/s is measured on both machines. M1 is designed to produce this number.

### 13.6 Checkpointing and resume

A checkpoint saves model weights, optimizer state, scheduler state, and the data position. Resuming from a checkpoint must reproduce the same training trajectory (or close to it). The lab PC's 6–7 hours/day availability makes checkpoint/resume a hard requirement, not a convenience.

---

## 14. Glossary

| Term | Definition |
|---|---|
| **Attention matrix** | The `n × n` matrix of query–key scores/weights computed per forward pass. Not stored in the model file. |
| **Autoregressive** | Generating one token at a time, each conditioned on the previous tokens. |
| **Baseline** | A reference model or method used for comparison. |
| **Batch** | A group of sequences processed together in one training step. |
| **BF16** | Brain floating point 16-bit; a low-precision format with a wide exponent range. |
| **Block** | A contiguous group of `b` tokens used as the unit of sparse attention. |
| **Block summary** | A cheap vector representing a block, used for selection only (MoBA: mean Key; NSA: pooled coarse tokens). |
| **Causal mask** | A mask that prevents a token from attending to future tokens. |
| **Checkpoint** | A saved model state (weights, optimizer, scheduler) used for resuming or evaluation. |
| **Context length** | The maximum number of tokens visible in one forward pass. |
| **Contamination** | Overlap between evaluation and training data. |
| **Cross-entropy loss** | The negative log-probability of the correct next token, averaged over positions. |
| **Decode** | The generation phase, one token at a time; memory-bandwidth-bound. |
| **Dense attention** | Full `n × n` attention over all token pairs. |
| **Distillation** | Training a student model on a teacher model's outputs. |
| **Effective context length** | The maximum length at which a model still passes a long-context threshold. |
| **EM (exact match)** | A strict string-match metric. |
| **F1** | A token-overlap metric balancing precision and recall. |
| **FFN** | Feed-forward network; the per-position MLP inside a transformer layer. |
| **FlashAttention** | An IO-aware exact attention implementation using tiling and online softmax. |
| **Fertility** | Tokens per word (or per character), a tokenizer efficiency measure. |
| **Gate** | A mechanism that allocates access (routing gate) or blends outputs (blending gate). |
| **Global block/token** | A position or block everyone can attend to, providing reachability. |
| **GQA** | Grouped-query attention; groups of heads share K/V. |
| **Gradient checkpointing** | Recomputing activations during backward to save memory. |
| **Head** | One parallel attention computation with its own projections. |
| **KV cache** | Stored keys and values of past tokens used during decoding. |
| **LM loss** | Next-token prediction loss. |
| **MoE** | Mixture of Experts; many FFN experts with a sparse router. |
| **MoBA** | Mixture of Block Attention; top-k block selection with a mean-Key gate. |
| **NIAH** | Needle in a Haystack; synthetic long-context retrieval test. |
| **NSA** | Native Sparse Attention; three-branch trainable sparse attention. |
| **NFC** | Unicode Normalization Form C (composed). |
| **Parameter** | A learned number in the model. |
| **Perplexity** | `exp(loss)`; an interpretable uncertainty measure. |
| **Prefill** | The prompt-processing phase; compute-heavy. |
| **RoPE** | Rotary position embedding. |
| **RULER** | A synthetic long-context benchmark with 13 tasks and effective-context accounting. |
| **Scaling law** | A predictable relationship between scale and loss. |
| **Seed** | A random-number setting controlling initialization/data order. |
| **SFT** | Supervised fine-tuning on prompt–answer pairs. |
| **Sliding window** | A local attention pattern over the last `w` tokens. |
| **Sparse attention** | Attention over a subset of query–key pairs, with exact softmax inside the subset. |
| **Tensor core** | A GPU unit for dense low-precision matrix multiplication. |
| **Token** | A unit of text produced by a tokenizer. |
| **Top-k** | Selecting the `k` highest-scoring items. |
| **Trailing loss** | Loss computed only on the last tokens of long documents. |
| **VRAM** | GPU memory. |
| **YaRN** | A RoPE scaling method for context extension. |

---

## 15. Self-check questions

Answer these before moving to `methodology.md`. If any answer is unclear, revisit the cited section.

1. What exactly is quadratic in self-attention: the number of tokens, the number of layers, or the number of query–key pairs? (§2.3)
2. What is the difference between a model weight and an attention weight? (§2.5)
3. Why does block sparse attention not reduce the number of tokens? (§6.2)
4. What are the two stages of MoBA, and which one uses block summaries? (§7.1)
5. Why is the selection stage still quadratic, and why is that acceptable? (§6.5)
6. What does “own block always on” guarantee, and what failure mode does it prevent? (§7.2)
7. What are NSA's three branches, and what does each contribute? (§8.2)
8. Why does sparse attention speed up decoding more than prefilling? (§5.2)
9. What does trailing loss measure that average loss does not? (§10.2)
10. Why is document-based splitting necessary? (§3.5)
11. What is the difference between a routing gate and a blending gate? (§9.3)
12. Why does Bangla tokenization make a 512-token block carry less linguistic content than English? (§11.3)
13. What is the difference between block formation and block selection? (§6.3, §7.1)
14. Why must efficiency claims be wall-clock rather than FLOPs-only? (§9.6)
15. What is a confound, and what is the main confound Q1 must avoid? (§12.3)

---

*End of research foundations. For how these concepts are operationalized, read `methodology.md` and `experimental_design.md`.*
