# Block Sparse Attention for Bangla — Thesis Mentorship Archive

> **Extracted from an OpenCode chat session — 2026-11-05** (extended 2026-11-06)
>
> Purpose: a complete record of the conversation in which the thesis topic — **implementing Block Sparse Attention for the Bangla language** — was explored from first principles all the way to a concrete research plan and experiment menu. Turns 11–13 extend the record: the student's recap is validated as MoBA's exact recipe, the gate/global-blocks/sliding-window vocabulary is grounded, NSA is taught from zero, and the second unique contribution — building the first Bangla long-context benchmark — is explained in full.
>
> Live sources consulted mid-conversation (full text fetched from arXiv; raw tool output omitted from this archive):
> - **MoBA** — *Mixture of Block Attention for Long-Context LLMs*, Moonshot AI, arXiv:2502.13189 — github.com/MoonshotAI/MoBA
> - **NSA** — *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*, DeepSeek-AI, arXiv:2502.11089 — github.com/deepseek-ai/NSA

## Table of Contents

- **Turn 1** — Getting started / orientation questions
- **Turn 2** — First statement of understanding (validated & corrected)
- **Turn 3** — Comprehensive mechanics: from O(n²) toward O(n)
- **Turn 4** — Full re-teach from zero, intuition first, math attached
- **Turn 5** — Verification of the new understanding; research questions emerge
- **Turn 6** — How blocks are selected and "created" (intuition, no math)
- **Turn 7** — MoBA & NSA explained; is the thesis idea already done?
- **Turn 8** — MoBA & NSA through their *actual experiments* (papers fetched live)
- **Turn 9** — Everything from absolute scratch (LLM training, loss, benchmarks)
- **Turn 10** — Extraction request (the archive itself)
- **Turn 11** — Understanding recap validated (~90% = MoBA); five precision fixes
- **Turn 12** — Sliding window, global blocks, gate; MoBA verdict; NSA from zero; the Bangla benchmark contribution explained
- **Turn 13** — Archive extension request (this update)

---

## Turn 1

### 👤 Student

Can I talk to you about my thesis topic? I want to learn more about what I will be working on

### 🤖 Assistant

Absolutely — I'd be happy to talk through your thesis with you.

To get us started, tell me a bit about it:

1. **What's the topic or working title?** Even a rough idea is fine (e.g., "machine learning for flood prediction," "romanization in colonial Korea," "graphene-based sensors").
2. **What field/discipline** is it in, and is it an undergrad, master's, or PhD thesis?
3. **What do you already know** about it — did you choose it yourself, or was it assigned/proposed by an advisor?

Once I know that, I can help you with things like:

- **Big-picture orientation** — what the key concepts, debates, and terminology in the area are
- **Scoping** — turning a broad topic into a focused, answerable research question
- **Background reading** — the major theories, methods, and seminal works people usually cite
- **Feasibility** — what data, experiments, or sources you'd realistically need
- **Common pitfalls** — what makes theses in that area succeed or stall

So, what are you working on?

---

## Turn 2

### 👤 Student

I am working on NLP domain. The main focus of my task would be to implement Block Sparse Attention to Bangla language. To my understanding, current LLMs use Self attention mechanism which compares every word with every word of the context to generate relation. This causes a lot of tokens to be cost. Block sparse attention creates context blocks for example, it takes a number of words and summarises them to one word and generates token from that and then compares that to other summarised token. this way the token count is much less than self attention. (this is my understanding so far) please clarify if my understanding is correct or not?

### 🤖 Assistant

Good topic choice — and your understanding is *partially* right, but it mixes together two different families of methods. Let me untangle it.

#### What you got right

- Self-attention indeed compares every token with every other token: each query attends to all keys/values, giving **O(n²)** compute and memory in sequence length, plus a KV cache that grows linearly with context.
- Blocking/bucketing tokens is indeed the core trick of "block sparse" attention.

#### Where it needs correcting

**1. The cost isn't "extra tokens."** The number of tokens doesn't grow — the *attention matrix* does. With 4,000 tokens you compute 16 million scores per head, per layer, every forward pass. Sparse attention doesn't shrink the token count; it reduces **how many of those comparisons are actually computed**.

**2. Block sparse attention does not summarize blocks into single tokens.** This is the main misconception. What it actually does:

- Split the sequence into fixed-size blocks (e.g., 64–128 tokens each).
- Decide, per query, **which blocks it's allowed to attend to** (a sparsity pattern) — local window, strided/dilated, random, a few global blocks, or dynamically selected.
- Compute *exact, normal attention using the real tokens inside the selected blocks*, skipping masked blocks entirely.

No token ever gets compressed into another token. You keep all tokens; you just stop computing most query–block pairs. If done right, this drops attention from O(n²) to roughly O(n·k), where k is the number of attended tokens.

**3. What you described is a different (real!) research family.** "Take a chunk of words, compress it into one representation, and compare compressed units" is the idea behind:

- **Perceiver / Perceiver IO** — latent tokens cross-attend over all inputs (true summarization)
- **Compressive Transformer / Memorizing Transformer** — compress or retrieve old memory chunks
- **Token merging** — merge similar tokens
- **Landmark Attention** (Mohtashami & Jaggi) — inserts a special "landmark" token per block; queries first attend to landmarks to decide which block's real contents to attend to. Closest to your intuition, and it uses an actual generated token per block.

So: not wrong as a mechanism — just a different thesis than "block sparse attention."

#### The actual block-sparse landscape (canonical reading list)

| Family | Method | Pattern |
|---|---|---|
| Fixed patterns | **Sparse Transformer** (Child et al., 2019, arXiv:1904.10509) | strided + local |
| | **Longformer** (arXiv:2004.05150) | sliding window + global tokens |
| | **BigBird** (arXiv:2007.14062) | window + random + global blocks |
| Learned/clustered | **Reformer** (arXiv:2001.04451) | LSH-hash tokens into buckets |
| | **Routing Transformer** (arXiv:2003.05997) | k-means clusters |
| Query-aware, inference-time | **Quest** (arXiv:2406.10747), **MInference** (arXiv:2407.02490), **H2O** (arXiv:2306.14048) | dynamically select KV blocks per query |
| Natively trainable, hardware-aligned | **MoBA** (Moonshot, arXiv:2502.13189), **NSA / DeepSeek** (arXiv:2502.11089) | block mixture / hardware-optimized sparse |

Two notes worth knowing:

- **MoBA has a nuance that almost matches your intuition**: when deciding whether a query should attend to a block, it computes a cheap *mean-pooled* summary of the block's keys as a routing score. But that summary is only used for *selection* — the final attention still runs on the block's real tokens.
- The 2025 wave (NSA, MoBA) is the current state of the art and makes an excellent thesis anchor, since these are "native" sparse attention designs for LLMs rather than retrofitted BERT-era tricks.

#### Why this is interesting specifically for Bangla

- Bangla is morphologically rich and agglutinative, so tokenizers produce **more subword tokens per sentence** than English for the same text — meaning dollar-for-dollar, efficiency methods matter more for Bangla.
- Long-context tasks in Bangla (legal documents, literature, news archives) are under-served; there's no well-established Bangla long-context benchmark, so **building a Bangla needle-in-a-haystack/long-doc evaluation set could itself be a thesis contribution**.
- Low-resource reality: you can't compete with frontier labs on dense attention, so cheaper attention is exactly where a small research group can contribute.

#### Questions before we go further

1. **What's your degree and timeline** (master's? and when is the defense)?
2. **What compute do you have?** This decides everything: pretraining even a 50–125M parameter Bangla model takes days-to-weeks of GPU time. Alternatives that cost far less: pretraining a Longformer-style *encoder*, or implementing sparse attention at *inference time* on an existing multilingual model.
3. **What's the intended contribution** — a novel method, a comparative study (dense vs. sparse on Bangla), or building Bangla resources/benchmarks?

Answer those three and I can help you scope it into a concrete research question and work plan.

---

## Turn 3

### 👤 Student

before we get into anything. i need to learn more about my topic. I understand my misconception from before. please give me more comprehensive explanation so I can understand the block sparse attention mechanism and reducing the complexity O(n^2) to as close to O(n).

### 🤖 Assistant

Block sparse attention, from the ground up. I'll build it in layers so you can see exactly where each idea comes from and where the O(n²) actually disappears.

#### 1. First, precisely locate the O(n²)

Given input `X ∈ R^(n×d)`, self-attention does:

```
Q = X·W_Q,  K = X·W_K,  V = X·W_V          → O(n·d²)  (the "cheap" part)
S = Q·Kᵀ / √d                              → O(n²·d)  ← the score matrix
A = softmax(S)                             → O(n²·d)
O = A·V                                    → O(n²·d)
```

The projections are linear in n. Everything quadratic comes from that one `n×n` matrix `S` — you compute a dot product for **every (query, key) pair**, multiply `n²` pairs each costing `d` FLOPs → **O(n²·d)**, and naively store all of it → **O(n²)** memory. (This is also why causality doesn't help asymptotically — it only zeroes out half the matrix.)

So the goal of sparse attention is narrow and clear: **never compute the (i, j) pairs that don't matter.** You keep softmax attention itself exactly as defined, but only over a selected subset of pairs. It's *exactly the same operation*, just with a support mask.

#### 2. The general form: attention with a mask

Introduce a binary mask `M ∈ {0,1}^(n×n)`. Attention becomes:

```
O_i = Σ_j M[i,j] · softmax-over-{j : M[i,j]=1}(Q_i·K_j / √d) · V_j
```

- `k_i` = number of keys query `i` attends to.
- Total computed scores = `Σᵢ kᵢ` → **O(n·k·d)** where `k = avg(kᵢ)`.
- If `k` is a constant independent of `n` (like a window), this is **linear in n**.

So "reducing O(n²) toward O(n)" concretely means: **find a mask whose average row-support `k` stays small (constant) even as `n` grows** — while still letting information flow across the whole sequence.

The entire literature is answers to one question: *how do you choose M?*

#### 3. Static mask families (how it started)

| Pattern | M[i,j] rule | k per query | Complexity | Notes |
|---|---|---|---|---|
| **Sliding window** | \|i−j\| < w | w | O(n·w·d) — exact **O(n)** in n | Local context only; Longformer's base |
| **Dilated/strided** | every h-th token inside a window | ~w/h + w | sub-quadratic | Grows receptive field ~exponentially across layers (like dilated CNNs) |
| **Global tokens** | j ∈ G, plus everyone reads G | w + \|G\| | still **O(n)** in n | Any token reaches any token in 2 hops |
| **Random** | j random per query | r | **O(n)** | Bridges disconnected regions; BigBird's key ingredient |
| **Stride (√n)** | local + every √n-th token | ~√n | **O(n·√n)** | Sparse Transformer's factorized attention |

Two results worth understanding deeply, because they justify the design:

- **BigBird's theorem:** local + random + global makes the attention pattern equivalent to a *connected graph* with short paths — which is what preserves the expressive power claims (universal approximation, Turing completeness). The random edges are not decoration; they're what keeps the "reachability graph" from splitting into isolated islands.
- **Longformer's dilated windows:** one layer sees w tokens, two layers see ~2w, L layers see ~L·w — knowledge of distant tokens arrives progressively through depth rather than in one hop.

#### 4. Why *block* granularity

Token-level sparsity (attend to these 17 scattered tokens) is theoretically fine but terrible on hardware: GPUs get their speed from dense matrix tiles (tensor cores), not from gathering scattered elements. So:

1. Split the sequence into blocks of size `b` (typically 64–1024 tokens).
2. Define the mask **at block level**: `M ∈ {0,1}^(B×B)` where `B = n/b`. A query block either attends to an entire key block or skips it entirely.
3. For each selected (query block, key block) pair, compute **ordinary dense attention on b×b tokens** — a batched dense matmul, tensor-core friendly, no gather/scatter, no index arrays.

Cost accounting: `B` query blocks × `k_b` selected key blocks × `b²` scores each = `n·b·k_b` score entries → **O(n·b·k_b·d)**. Linear in n for fixed `b` and `k_b`. The block structure is exactly what FlashAttention already uses internally for I/O efficiency — block-sparse FlashAttention is literally "FlashAttention plus a tile mask."

Visually, for n=16, b=4 (B=4 blocks), a local-window block mask looks like:

```
        key blocks
       0   1   2   3
q 0 [ ██  .   .   . ]
b 1 [ ██  ██  .   . ]
l 2 [ .   ██  ██  . ]
k 3 [ .   .   ██  ██ ]     (causal: only previous + own block)
```

vs. dense:

```
       0   1   2   3
   0 [ ██  ██  ██  ██ ]
   1 [ ██  ██  ██  ██ ]      ← you compute (and store) all of this
   2 [ ██  ██  ██  ██ ]
   3 [ ██  ██  ██  ██ ]
```

#### 5. The modern part: *dynamic* block selection

The static patterns above treat all tokens as equally likely to matter. But the empirically important fact — and the reason this thesis area is hot right now — is that **trained LLMs are already extremely sparse in practice**: attention mass concentrates on a few "heavy hitter" tokens, adjacent tokens, and periodic positional sinks (measured in the H2O and streaming-LLM papers). So instead of a fixed pattern, let each query **choose** its blocks at runtime.

Three designs to know, roughly a lineage:

**Quest (inference-time).** Precompute per key block a cheap summary: `max(|K_j|)` across channels. For each incoming query, estimate its would-be score against each block via those summaries, take top-k blocks, run exact attention only inside them, softmax over the selected entries. No retraining — it's a KV-cache management trick on an existing dense model.

**MoBA (Moonshot, trainable).** Sequence → blocks. Each query attends to (a) its own block without gating, plus (b) **top-k blocks selected by a gate**. The gate is MoE-style: score each block by the dot product of the query with the block's **mean-pooled key**, softmax-gate over blocks. Gating, not re-routing weights. This is where the "cheap per-block summary" idea becomes natively learned.

**NSA (DeepSeek, trainable).** Three parallel branches per head, merged by learned scalar gates:

1. **Compressed branch** — tokens pooled into coarse tokens (token pooling + positional encoding to a compressed map for selection),
2. **Selected branch** — fine-grained exact attention to the top blocks,
3. **Sliding window branch** — the cheap local/by-default pattern.

Plus hardware-aware details: block-contiguous KV layout, and **grouping the selection across heads** (GQA load-balancing fits tensor cores). "Natively trainable" is its headline: the model is trained with sparsity from step 0, so it learns *when* it needs which branch — no dense-train/sparse-infer quality gap.

#### 6. An honesty check: where the residual quadratic term hides

This is the part most summaries skip, and it's a great thing to be precise about in a thesis.

Selection itself costs something. Per query, scoring `B = n/b` blocks costs `O(B·d)` → over all queries: `O(n²·d/b)`. Still quadratic — but with constant 1/b, so for `b = 1024` it's **~1000× smaller** than dense attention. NSA's compressed branch pushes this further: coarse tokens are pooled by factor s, so scoring happens against `n/s` tokens instead of `n/b`. The trick is to make selection *sub-quadratic in practice* while exact attention is **truly linear** inside selected blocks. That's how the "O(n)" claim is honestly earned.

So the real complexity ladder:

```
dense attention          O(n²·d)
selection (per-block)    O(n²·d/b)      ← small constant on the quadratic term
exact attention (sparse) O(n·b·k_b·d)   ← Linear in n
sliding window alone     O(n·w·d)       ← pure linear
```

Note the distinction from **linear attention / SSMs (Mamba, Performer)**: those *rewrite the math* (kernel trick, recurrence) into genuinely O(n·d²) or O(n·d) but **approximate** the attention function. Block sparse attention keeps softmax attention exactly — it just changes the *support set*. That's the cleanest one-line motivation for your thesis topic.

#### 7. Worked example with real numbers

Take n = 65,536 tokens (long-context regime), block b = 512, B = 128 blocks.

- **Dense:** 65,536² ≈ 4.3 × 10⁹ scores per head per layer.
- **Sparse, MoBA-style:** own block (512) + top-k = 8 blocks (4,096) + nothing else → k = 4,608 tokens. Scores = 65,536 × 4,608 ≈ 3.0 × 10⁸ → **~14× fewer** scores, linear in n instead of quadratic, and the selected exact-attention part is the only "real" work.
- **Memory:** O(n·k) activations instead of O(n²) — this is often the binding constraint, not FLOPs.

At n = 4,096 the sparse version saves ~1%; at n = 65,536 it saves ~93%. **Sparsity only pays off in the long-context regime** — a key framing point, because your Bangla experiments should therefore target long sequences, not short sentences.

#### 8. What sparsity costs (know the failure mode)

Sparse attention is not free lunch. The quality you lose is precisely on tasks requiring **exact retrieval over long distance**: needle-in-a-haystack, keys–values memorization, copying, counting. A sliding-window-only model physically cannot see a needle 30k tokens back in one layer. Remedies are all hybrid patterns: **globals (Longformer), random edges (BigBird), compressed-then-selected branches (NSA)** — give each query a cheap coarse view of the whole context, then let it zoom into a few blocks.

#### 9. Suggested reading order (this *is* the thesis syllabus, roughly)

1. **Sparse Transformer** (Child et al., 2019, arXiv:1904.10509) — the original factorized patterns
2. **Longformer** (arXiv:2004.05150) — practical patterns + the readable block attention kernel
3. **BigBird** (arXiv:2007.14062) — the theory chapter you'll need for strong claims
4. **FlashAttention** (arXiv:2205.14135) — the tiling machinery your implementation will sit on
5. **MoBA** (arXiv:2502.13189) — simplest modern trainable block-sparse design
6. **NSA** (arXiv:2502.11089) — the current state of the art, hardware-aligned

The Longformer self-attention implementation inside HuggingFace `transformers` is, by the way, a very readable reference implementation of block/local attention — a good thing to study in code, not just on paper.

---

**The one-sentence version of everything above:** attention's O(n²) exists only because it computes scores for pairs that don't matter; block sparse attention groups tokens into tiles, picks a small constant number of tiles per query (statically, or dynamically via cheap per-block summaries), and runs exact attention only inside those tiles — turning the score matrix into `n × (b·k)` instead of `n × n`, i.e., **O(n²·d) → O(n·k·d)** with `k` constant.

When you've chewed through these papers, the next natural step is deciding *which* of these designs you'll implement for Bangla (static Longformer-style is the cheapest and most tractable; MoBA-style dynamic gating is the more novel/score-worthy one) — and what experiment would show the mechanism actually working on Bangla text. Want to start sketching that plan?

---

## Turn 4

### 👤 Student

okay. you explained everything in mathematical terms which is a bit hard for me to understand without context. I want to understand the whole thing in respect to my understanding. start from the beginning. address what I said in my initial plan and start from there where I was wrong and then explain the project comprehensively including the mathematical terms. I want to know from scratch the entire concept and details of the project

### 🤖 Assistant

Let's do it properly this time. I'll start from your exact sentences, fix them one by one, and build the full picture — with the math arriving only *after* the intuition it describes.

#### Level 0 — What a "token" actually is (this fixes misconception #1)

You said self-attention "causes a lot of tokens to be cost." Here's the first correction: **the number of tokens never grows.**

A token is just a fixed slice of text — a word or word-piece — produced by a tokenizer. If your prompt is 1,000 tokens long, the model processes exactly 1,000 tokens, produces exactly 1,000 output representations, and predicts exactly one next token. Tokens aren't consumed by attention.

What does get consumed? **Computation.** And the thing that explodes is not the token count — it's the number of *pair-wise comparisons* attention has to perform. Let's see why.

#### Level 1 — What attention actually does (your sentence #1, corrected)

You said: *"self attention compares every word with every word of the context to generate relation."*

That part is **correct** — let's just make it concrete, because the details are what your thesis lives in.

Imagine each token in the context is a person in a room. To write the next word, every token needs to gather relevant information from the others. Attention formalizes this with **three copies** of each token's representation (a learned vector, think of it as a list of numbers describing the token):

- **Query (Q)** — "what I am looking for." The word *river* might query: "does anyone carry information about water, geography, or boats?"
- **Key (K)** — "what I advertise." The word *fishing* advertises: "I'm about water activities." If my Key strongly matches your Query, I'm relevant to you.
- **Value (V)** — "what I actually hand over if you decide to listen to me" — the content that gets copied into your new representation.

Mechanically, for one token:

1. Compare its **Query** against every token's **Key** → one relevance score per token.
2. Turn the scores into percentages that sum to 1 (that's the **softmax** — it converts raw scores into "how much attention do I pay to each token").
3. Blend the **Values** of all tokens using those percentages → the token's new, context-enriched representation.

So attention output isn't a "relation" stored somewhere — it's each token getting **rewritten as a weighted blend of the tokens it looked at**. The word *river* becomes 40% *fishing* + 20% *bank* + 5% *monsoon* + ...

Now the formal version of steps 1–3, in math, with the words attached:

```
S = Q·Kᵀ/√d        ← "compare every Query with every Key"  (score table)
A = softmax(S)     ← "turn scores into percentages, row by row"
O = A·V            ← "blend the Values using those percentages"
```

(`d` = the size of each vector. The √d is just a scaling knob that keeps scores from getting wildly large as vectors get long.)

#### Level 2 — Where the O(n²) really lives

Step 1 is the culprit. Every one of the `n` tokens must compare against all `n` others. That's an `n × n` table of scores — **one comparison per cell**, each comparison involving `d` multiplications.

Count the conversations:

| Context size | Pair comparisons needed |
|---|---|
| 1,000 tokens | ~1,000,000 |
| 10,000 tokens | ~100,000,000 |
| 100,000 tokens | ~10,000,000,000 |

Each 10× increase in text length = **100× increase in comparisons**. That's what "quadratic, O(n²)" means, in plain words: *double the words → four times the work.*

And it's not only FLOPs — during generation, the model must **remember** every Key and Value of past tokens (the KV cache), so memory also grows with context.

#### Level 3 — The observation that makes sparsity possible

Here is the empirically important fact the whole field rests on: **in a trained model, most of those conversations are useless.**

When you read the word *river* in a 100,000-token document, you do not consult all 100,000 tokens. You consult a handful — nearby words, the geography paragraph, that earlier mention of *monsoon*. Measured attention maps confirm this: after softmax, the vast majority of attention weights are nearly zero, concentrated on a few tokens (nearby ones + a few "heavy hitters").

So attention is *conceptually* dense (everyone *could* matter) but *practically* sparse (few actually do). **Sparse attention's entire thesis: stop paying for conversations that end up mattering almost not at all.**

#### Level 4 — Block sparse attention (fixing misconception #2, point by point)

You said: *"it takes a number of words and summarises them to one word and generates token from that and then compares that to other summarised token. this way the token count is much less."*

Now I can correct this precisely, and we can keep your intuition parts that are actually right:

1. **Nothing is summarized into one token, and the token count does not go down.** All n tokens remain, whole, in their original form. Sparsity never deletes or compresses content tokens.
2. **What's skipped is whole conversations.** We decide, per token: "you don't need to compare against *those* sections." The pairs are removed from the score table before computation — you never compute those cells at all.
3. **"Blocks" are just the granularity of skipping.** Instead of saying "token 37 skips token 9,412 but not 9,413" (messy, and GPUs hate scattered memory access), we chop the sequence into chunks — e.g., 512 tokens each — and skip **whole chunks**: "token 37 may consult chunks 1, 2, and 7; skip the rest." Inside an allowed chunk, attention is computed *fully and exactly*, the ordinary step 1–2–3 above, just on a smaller audience.

So the corrected one-liner for your thesis: **Block sparse attention = same attention math, but every token consults a small, constant number of *whole blocks* instead of all tokens.**

First-generation methods picked those blocks with **fixed rules** : always your neighboring blocks , every h-th block , a few chunks containing special "global" tokens that everyone can ask . **Longformer, BigBird, Sparse Transformer** are the classics here; the readable ones to implement first.

#### Level 5 — Where your "summary" intuition turns out to be RIGHT (just in a different role)

Here's the twist: the newest methods (Quest, **MoBA**, **NSA** — 2024–2025 state of the art) *do* use per-block summaries — but as a **directory, not as the content**. This is the part of your understanding that was aiming at something real.

- For each chunk, compute a tiny cheap signature — e.g., the **average of all Keys in the block** (MoBA does exactly this), or pooled "coarse tokens" (NSA does this).
- A query compares itself against these few hundred block-signatures → "which chunks are worth reading?"
- Then it attends **exactly** to the real tokens inside those chosen chunks.

So the flow is: *flip through the index → pick the chapters → read the actual pages.* Your version was "flip through summaries of chapters and only ever read the summaries" — that's a different (real but separate) family , which loses detail. Block-sparse methods keep the summaries purely for *deciding where to look*, and always read real tokens inside the chosen blocks. Precision matters here; state it this way in your thesis and you'll be correct against any reviewer.

**NSA** (DeepSeek, 2025) is the current reference design worth aiming at. Three things per query: a compressed coarse view of the whole context , exact attention into top-scoring blocks,  and  a small local window as a safety net. A learned gate blends the three outputs. And it's trained *with* sparsity from the start ("natively trainable"), which avoids the quality drop you get when you train dense and switch to sparse later.

#### Level 6 — The complexity ladder, in your new vocabulary

Per layer, per head (heads = several parallel attention "specialists" with their own small Q/K/V projections; nothing conceptual is added by them beyond `d` being split across them):

| Design | Comparisons per token | Behavior when context doubles/triples |
|---|---|---|
| Dense attention | n | work ×9 |
| Block sparse (k blocks + own block per token) | b·k + b (constant!) | work ×3 — **linear, O(n)** |
| Block scoring to *choose* blocks | n/b per token | work ×9, but ~500–1000× cheaper constant than dense, and NSA's compressed view shrinks it further |

That middle row is your project's headline: **each token does a *fixed* handspan of work regardless of how long the document is.** And the depth nuance: information *flows* across the document through stacking — layer by layer, tokens forward what they gathered, so the "effective range" grows with depth , exactly like image filters stacking local views into a full-scene understanding.

And the honest cost (your thesis needs this critical paragraph): sparsity degrades **exact far-retrieval** — "what was the exact sentence about X back on page 1?" That's why every serious modern design is a *hybrid* (local + selected + coarse/global): give each query a cheap coarse view of the whole context, then let it zoom into a few blocks.

#### Level 7 — What YOUR thesis project concretely looks like

Translated into a build plan:

**Phase 0 — Foundations.** Read: Sparse Transformer · Longformer · BigBird · FlashAttention (mechanics of the kernel you'll sit on) · MoBA · NSA, in that order. Understand softmax attention cold by implementing a tiny dense attention in Python/PyTorch (~30 lines).

**Phase 1 — Toy reproduction.** Train a nanoGPT-scale model (~10–30M params) on a few hundred MB of Bangla text (Bangla Wikipedia dump + OSCAR/mC4 Bangla). Implement dense vs. **Longformer-style static block-sparse** attention and train both. Measure: perplexity at various context lengths, memory, speed. This alone is a complete thesis skeleton.

**Phase 2 — The interesting part.** Add **dynamic block selection** (MoBA-style: mean-key block gating, or NSA-style compressed branch). Compare static vs. dynamic, each against your dense baseline, trained identically. Study: does dynamic selection recover quality on retrieval-style tasks?

**Phase 3 — The Bangla-specific contributions.**

- **Benchmark:** build a **Bangla needle-in-a-haystack / long-document comprehension set** — no standard one exists for Bangla; creating it *is* a publishable contribution.
- **Analysis:** measure how concentrated Bangla attention patterns are; Bangla's morphology yields longer token sequences per sentence, which means efficiency tricks matter *more* per unit of meaning — a genuinely low-resource-flavored argument.
- **Scaling law plot:** perplexity and cost as context length grows, dense vs. sparse — the money figure of every sparse-attention paper.

**Compute reality check.** A 30–125M-param model on 1–3B Bangla tokens needs roughly one good GPU (A100/RTX 4090-class) for days-to-weeks total. If you have less, Phase 2 can be adapted to inference-time selection (Quest-style, no retraining) on an off-the-shelf model — cheaper, less novel, still defensible.

---

**The whole story in five sentences:** Tokens are fixed slices of text whose *representations* get rewritten by attention. The cost of attention isn't the tokens — it's the n² pairwise Query–Key comparisons in the score table. Trained models barely use most of those comparisons, so we keep the exact softmax math but restrict each token's audience to a few whole **blocks**. Modern designs pick those blocks **dynamically** using cheap per-block summaries as an *index*  — your original intuition, now with the right job description. Result: comparisons per token become a constant, so total work grows **linearly in n** — that's the O(n²) → O(n) story, and your thesis is making it work for Bangla, where long documents and rich morphology make the win matter most.

When this picture feels solid, the immediate hands-on step is Phase 0's tiny dense-attention implementation — say the word and we'll build it together, block-sparse mask and all, so you can *watch* the score table shrink.

---

## Turn 5

### 👤 Student

so let me tell you my understanding. Current LLMs use self attention. self attention is a process of comparing each token in a context with every other token to form a relation and then output the value. as self attention is a computationally heavy mechanism which has a complexity of O(n^2), a solution for this would be to implement block sparse attention. what happens here is that instead of comparing each tokens with every other tokens, the mechanism creates blocks of tokens. these blocks represent a summary of the tokens inside the blocks. so after this when user sends a query, the model then compares the query token with the blocks which are closest to the query and then generates a value, which reduces computational cost to O(n.d). Now creating these blocks could result in not taking the suitable word inside a block that is relevant to the other words. for example, take the sentence "I will be going to school so I can study and play". now the blocks may be "I will be" and "going to school" and "so I can study" and "and play". this makes the blocks unsuitable for token comparison. therefore I need to find a way to dynamically create the blocks so the correct contexts are inside a specific block. And after figuring this out, i need to implement the mechanism on Bangla language. Is my understanding correct?

### 🤖 Assistant

You're about 80% there, and — importantly — the remaining 20% now includes a genuinely good research instinct rather than a misconception. Let me score you, then fix the remaining three gaps.

#### Scorecard: what you got right ✅

- Self-attention compares every token with every other token → correct.
- It produces a value (a context-enriched representation per token) → correct.
- Dense attention is O(n²) → correct.
- Blocks reduce the number of comparisons → correct.
- Block assignment is arbitrary relative to meaning, and that *could* hurt → correct, and this is a real research question, not a naive worry. We'll get to it.
- "Implement on Bangla" → fine; one scoping note at the end.

#### Fix 1 — Blocks are *containers*, not summaries (this one keeps coming back!)

You wrote: *"these blocks represent a summary of the tokens inside the blocks... the model compares the query token with the blocks... and then generates a value."*

This is the last remaining piece of your original misconception, and it's worth burning into memory as a clean two-stage rule:

> **Stage A (selection):** the model may use cheap per-block summaries — block mean-keys in MoBA, pooled coarse tokens in NSA — to *rank* blocks and pick the relevant ones.
> **Stage B (attention):** the output value is **always** computed from the *real tokens* inside the selected blocks, with normal exact attention. **Summaries never generate values. They only decide where to look.**

Library metaphor, India: the catalog writeup card tells you which shelf to walk to . You then read the actual books on that shelf. You never write your answer from the catalog cards.

Why does this distinction matter so much? Because if values were generated from summaries, every block would contribute exactly one blended "gist" vector and all internal detail would be lost — that's a *different*, lossier method family. In the papers you'll implement, the flow is always: **token → scores against block signatures → pick top-k blocks → exact token-level attention inside those blocks → value.** Two separate operations: routing and reading.

#### Fix 2 — The complexity, written precisely

You said O(n·d). The honest form is **O(n·k·d)**, where `k` = number of blocks each token selects. Since `k` is a fixed hyperparameter (constant, independent of document length), O(n·k·d) *is* linear in n — so your O(n·d) has the right *shape*. But in your thesis document, write O(n·k·d): it tells the examiner you know efficiency comes from keeping `k` small, and it's the basis of your ablations .

(For completeness: the selection stage itself costs `O(n²·d/b)`: still quadratic in form, but divided by block size `b` — hundreds of times cheaper than dense, and NSA's compressed coarse view shrinks it further. One sentence on this makes the "toward O(n)" claim bulletproof.)

Two other precision points hiding in your sentence:

- **"Closest to the query" is ambiguous, and the ambiguity matters.** If you mean *closest in sequence position*, that's the old local-window trick. Dynamic selection means *most relevant by content* — the matching block might be 30,000 tokens away. Relevance ≠ proximity.
- **"User sends a query"** — careful: the *user's message* is just the prompt. In attention, a "Query" is computed for **every token in the context**, every forward pass, including during training where there is no user at all. Query is a vector each token projects from its own representation. Keep these two meanings separate in your writing; conflating them will confuse readers.

#### Fix 3 — Your block-boundary worry: right instinct, wrong address

Your example: blocks like "I will be" / "going to school" / "so I can study" / "and play" — and your conclusion was: *therefore I need to dynamically create blocks so related words end up together.*

First, a counterpoint: your specific example doesn't actually break — attention blocks are **adjacent and windows overlap** , so "study" reaching "and play" is trivial. And since each query sees *several* blocks, a word split off from its phrase usually still gets attended. The genuine failure mode of bad blocks is different, and bigger: **long-distance relevance**. E.g., a document says `সে মা-কে প্রতিশ্রুতি দিয়েছিল কখনো ক্লাস মিস করবে না` … and 500 tokens later says `সে এমনিতেই স্কুল এড়িয়ে গেল`. For "স্কুল" to resolve, it must reach the promise made many blocks earlier. *No arrangement of small contiguous blocks fixes that with a local rule* — and a local rule was never the answer. Which leads to the key insight:

**The field's solution to "blocks don't align with meaning" is NOT to build better blocks — it's to let each query CHOOSE its blocks by content, over arbitrarily distant regions (MoBA/NSA), while coverage tricks (overlap, global tokens, random blocks — BigBird's connectivity argument) guarantee nothing is unreachable.**

Why not semantically constructed blocks instead? Two reasons — and the second is thesis gold for you:

1. **You'd break the hardware contract.** Blocks are fast precisely because they're *contiguous* chunks of the KV cache — consecutive memory, tensor-core-friendly dense tiles. Regrouping tokens by meaning creates scattered access, which is exactly what GPUs punish.
2. **Your idea already exists as a family — it's called clustered / hash-based sparse attention.** Reformer sorts tokens into buckets by LSH hashing ("tokens attend to their most-similar tokens"), Routing Transformer clusters them with k-means. Content-defined blocks — your exact proposal, 2019–2020 vintage. It lost out to selection-over-contiguous-blocks largely due to point 1 (irregular gather/scatter, training instability), but as a *comparison point* in your thesis it's gold: you can cite it, explain why selection won, and then ask the question nobody has answered for Bangla.

Which suggests concrete, testable research questions from your own instinct — this is exactly how a thesis topic crystallizes:

- **Q1:** Do *sentence/clause-boundary-aligned* blocks (instead of arbitrary fixed-size cuts) improve perplexity or long-context retrieval on Bangla? (A clean, cheap ablation: same block size, boundaries snapped to sentence ends.)
- **Q2:** Does content-based *selection* (MoBA-style) eliminate the boundary sensitivity, making aligned blocks unnecessary?
- **Q3 (stretch / novel):** Does Bangla's rich morphology and relatively free word order shift where attention mass concentrates, i.e., does Bangla "want" different sparsity patterns than English?

#### What "implement on Bangla" actually means (scoping note)

Attention itself is language-agnostic — there's no Bangla-specific modification inside the attention math. "On Bangla" means three things: (1) the **corpus and tokenizer** are Bangla , (2) the trained models are Bangla, (3) the **evaluation** — perplexity, needle-in-a-haystack, long-document tasks — is in Bangla, where you have the chance to build the first long-context benchmark. The mechanism is one codebase; Bangla is the experimental setting. That framing keeps the project finite.

#### Your understanding, corrected (adopt this paragraph)

> Self-attention lets every token gather information from every other token by comparing Queries against Keys and blending Values — exact but O(n²). Block sparse attention partitions the sequence into fixed contiguous blocks and lets each token attend to only a few of them, chosen either by fixed patterns or dynamically — by scoring the token's query against cheap per-block summaries. Selection may use summaries; **attention itself always reads the real tokens inside the chosen blocks**. With k blocks per token, cost is O(n·k·d) — linear in n. Since arbitrary block boundaries may misalign with linguistic structure, the design must guarantee coverage (overlap/global/random and deep stacking); content-based selection is the modern answer, and whether block boundaries should align with sentences — particularly for a morphologically rich language like Bangla — is an open question my thesis investigates empirically.

That last clause *is* your thesis statement. You arrived at a research question through your own analysis — that's worth noticing.

Next step options: (a) draft the full thesis proposal with these three research questions, or (b) go hands-on — build the tiny dense-attention implementation with a block-sparse mask so you can *see* the score table shrink. Which one?

---

## Turn 6

### 👤 Student

how does the Block Sparse Attention know which blocks to select? and how are the blocks created dynamically? (Do not give me full mathematical explanation. Having only the math will not make me understand)

### 🤖 Assistant

Two questions, two crisp answers up front, then the intuition underneath:

1. **How does it know which blocks to select?** It doesn't "know" — it *guesses fast*: every block carries a tiny learned signature, each query token compares itself against all the signatures, and the top-scoring few blocks win. The rule for scoring is learned during training.
2. **Are the blocks created dynamically? No — and this is the key correction to your mental model.** Blocks are always fixed, contiguous, equal-sized chunks cut from the sequence (like slices of a loaf: one cut every, say, 512 tokens). What's dynamic is not *how blocks are formed* but *which ones each token asks to read*. The sequence order never changes; no tokens ever get rearranged.

Now the intuition, layer by layer.

#### 1. Blocks exist by slicing, not by organizing

The sequence is just chopped with a ruler: Block 1 = tokens 1–512, Block 2 = tokens 513–1024, and so on. Content is irrelevant; adjacency is everything. This is deliberate — those chunks sit next to each other in the computer's memory, which is what makes them cheap to read (the earlier "hardware contract").

If you *did* want to form blocks dynamically by meaning ("put all water-related words in one block"), that design exists — Reformer and Routing Transformer cluster tokens by similarity — and it pays a heavy price: scattered memory reads and finicky training. The modern school inverted the idea: **keep blocks boring and fixed; make the *asking* smart and dynamic.**

#### 2. The selection mechanism, from simplest to smartest

**Layer A — position rules (no learning at all).** "Always attend to your own block plus the neighbors" , "every h-th block" , "always attend to the blocks containing a few designated 'global' tokens that everyone can reach." These need no intelligence because relevance is often positional: grammar, pronouns, and phrases mostly live *near* you.

**Layer B — relevance scoring, the actual answer to your question (MoBA-style).** This is the clever part, and it's surprisingly simple:

- During training, each block learns to write a **tiny "advertisement"** — its average Key vector. Think: the block containing *বর্ষা, নদী, বাঁধ, প্লাবন* (monsoon, river, dam, flood) will, averaged together, advertise "water and geography."
- Every query token carries its Query — "what I'm looking for" (the token **নদী** queries: river, water, flood context).
- Selection = one simple "do-we-match" check between the query and each block's advertisement — think of it as counting the overlap between two lists of interests. High overlap → high score.
- Rank blocks by that score, keep the **top-k** (plus your own block and immediate neighbors — those are free defaults, no check needed).

A few notes that make this click:

- This is the same trick as **Mixture-of-Experts routing** in LLMs like DeepSeek/Mixtral: a small "gate" looks at an input and decides which few experts (here: blocks) it should consult. MoBA is literally called *mixture of block attention* for this reason. Block = expert.
- The scoring is **learned, not programmed**. During training, if a block the gate skipped would have helped, the error gradient nudges the advertisements and the queries so they match better next time. The gate gets smarter simply because the whole network is being trained as one system.
- The match is **by content, not distance**. The winning block might be 30,000 tokens away — that's exactly the point: proximity is what layer A covers, relevance is what layer B finds.

**Layer C — the hierarchical zoom (NSA-style).** Scoring every block directly still scales with the number of blocks. NSA shortens that too: it *summarizes the summaries* — blocks are pooled twice into a coarse "map" of the whole document (like a city map where each neighborhood is one dot). The query first prices itself against *the map* (only a few hundred dots to check), zooms into the best neighborhoods, and only then reads the fine blocks. Three zoom levels: **map → neighborhood → street**, with exact reading only at the street level. Same principle, tiered.

**Layer D — optimism-based estimates (Quest-style, inference-only).** Instead of an average, each block stores its *strongest possible* match to any query (per-signal max). A query compares against these "best-case appeals": if even a block's bold claim can't impress you, skip the block. It's an upper-bound filter — cheap, and used on already-trained dense models without any retraining.

#### 3. What happens if selection is wrong?

This is why every real design is a belt-and-suspenders hybrid — selection *never* operates alone:

- **The local window is always on.** Whatever the gate does, neighbors are always attended — mistakes can only *lose far-away* content, never near content.
- **A few global blocks are always readable.** Some "information hubs" (tokens everyone can consult) guarantee that anything anywhere is at most two hops away: far content can still flow to you *through* the hub, one layer later.
- **Depth covers you.** Layer 3's output contains some information about blocks it chose; layer 4 may choose differently and pick it up. Wrong guesses can be corrected in later layers.
- **k > 1 redundancy.** You pick several blocks, not one — a false negative requires *all* your picks to miss. And when a design needs exploration, random blocks (BigBird) give it a lottery ticket.
- **Training teaches recovery.** Because gates and representations co-train, the system learns to hedge — often the "backup" relevance shows up in the block advertisement itself, so a near-miss block still gets scored high enough.

So selection doesn't have to be perfect. It has to make *bounded* mistakes that the always-on local window, global hubs, and depth can compensate for — and the top-k design does exactly that.

#### 4. The whole life of a query token, in one pass

For the token **নদী** (river) mid-document:

1. It projects its Query: "I'm looking for water, flood, geography."
2. Layer A grants it: own block + neighbors, always.
3. Layer B (gate): compares Query against every block's average-Key card → scores like `[block1: 0.02, block7: 0.61, block2: 0.05, block19: 0.44, …]` — picks top-k, say blocks 7 and 19 (both far away, both water-heavy).
4. Exact attention then runs token-by-token against the **real** tokens of {own block, neighbors, 7, 19}, softmax renormalized over just those.
5. Output: নদী's representation is rewritten — now it carries what those blocks' water-words said. Depth repeats it.

And the cost picture to hold onto: its audience was ~4–10 blocks instead of all 200 (for a 100k-token document) — a fixed handspan, no matter how long the document grows.

**One-liner to carry into your thesis:** *Blocks are cut with a ruler; selection is a learned matchmaker — every block wears a name tag, every query reads the tags, and the top-k matches get a real conversation. If the matchmaker errs, the always-on neighborhood, a few global hubs, and stacking depth make the error recoverable.*

Next natural step is the hands-on one: build the tiny dense attention, mask it block-wise, and then switch the gate on. Say when.

---

## Turn 7

### 👤 Student

can you explain the MoBA and NSA style in comprehension? I want to learn more clearly on what they did and how is it working. In the end, please clarify if my thesis idea is already been done or not.

### 🤖 Assistant

Both papers landed within **days of each other (February 2025)**, from the two labs currently at the frontier of open LLM engineering — Moonshot AI (Kimi) and DeepSeek. Same problem, same block-based skeleton, but very different philosophies: **MoBA is a minimal retrofit (one elegant gate), NSA is a full system redesign (three branches + hardware engineering).** I'll explain them using our established library metaphor: blocks = shelves, per-block summaries = name tags, queries = what a token is looking for.

#### MoBA — "Mixture of Block Attention" (Moonshot)

**What problem did they pick?** MoBA was written against a live debate: should long-context models use full attention (exact, quadratic) or switch to linear variants (cheap but lossy)? Their stance, in one slogan: *full-attention capability, sparse on average* — no ceiling on what the model can reach, but most of the time it should hardly pay anything.

**The recipe, step by step:**

1. **Cut the sequence into fixed blocks** — e.g., 1024 tokens each. Nothing clever here; a ruler cut.
2. **Your own block is always readable.** A query token always attends fully inside its own block, with no gate at all. This one rule (they call it *invariance*) quietly does a lot: local relevance is never left to a gamble, and doesn't depend on how many blocks exist.
3. **Every other block wears a name tag: its mean Key.** Average the keys of all tokens in a block → one vector per block, computed on the fly, no learned parameters, dirt cheap.
4. **A gate does the matchmaker job.** Each query token compares itself against every block's name tag (one simple similarity check each) → a score per block → **select the top-k blocks**. This is exactly the router logic of Mixture-of-Experts models — hence "Mixture of Block Attention": blocks behave like experts, the gate picks a few. Top-k is a tunable knob; k=0 gives you a pure local model, k=very large approaches (behaviorally) full attention. The sparsity becomes a *sliding dial*, and that's the design's whole personality.
5. **Real attention, once.** The chosen blocks' actual tokens are attended exactly, softmax renormalized over that smaller audience. Selection is routing; reading is exact.
6. **Causality discipline.** During training, the gate must only ever see tags from *earlier* blocks — a subtle implementation trap they call out explicitly, so knowing it shows you read the paper properly.

Because it changes only *which* pairs get computed, it drops into existing FlashAttention-style tile kernels: each (query block, key block) pair is an ordinary dense tile on tensor cores.

**What they reported:** training runs scaling up to ~15B-parameter models on hundreds of billions of tokens, where MoBA **matched full attention on quality benchmarks while using dramatically less compute**, outperformed plain local-window attention on long-context needle-style tasks, and showed strong length-extrapolation . Moonshot announced it was deployed in their Kimi production system.

**In five words:** *MoE routing, but for shelves.*

#### NSA — "Native Sparse Attention" (DeepSeek)

**What problem did they pick?** NSA's paper opens with two blunt accusations against prior sparse attention — and together they define why this paper matters:

- **"Bolted-on sparsity doesn't teach anything."** Nearly all older methods train a dense model, then quietly mask at inference (or fine-tune briefly). The model spent its whole life learning to *use* dense access; at inference you starve it and quality dives . NSA's answer: train *with* sparsity from step 0 — "natively trainable."
- **"Token-level sparsity wastes the GPU."** GPUs only earn their name on big dense matrix tiles. Scattered per-token access has to gather a few numbers from all over memory — you spend more time on memory traffic than math. NSA's answer: arithmetic must arrive in block-shaped chunks big enough to feed tensor cores. So blocks, and *contiguity inside blocks*, is not a detail — it's the core engineering spec.

**The recipe — three branches, one learned blend:**

1. **The compressed branch — a floor plan.** Keys/values are pooled into a few hundred "coarse tokens." Two nice touches: pooling is *logarithmic* — recent context pooled finely, older context pooled progressively coarser (your last hour in minutes, last month in days — matching how relevance actually decays); and the coarse queries carry a learned **positional encoding**, so the query can *ask a question of position, not just content* . Result: a cheap way to score the entire document's relevance.
2. **The selected branch — zoom into neighborhoods.** The floor-plan scores decide which fine blocks to open. Extra engineering: the selection is **shared across a whole group of attention heads** (GQA-style), so all heads in a group read the same shelves — one big contiguous memory load per group instead of dozens of conflicting scattered ones. This is exactly the hardware-alignment difference that made NSA competitive in practice.
3. **The sliding window — belt-and-suspenders.** Always on, covering the "relevance is mostly nearby" regime for free.
4. **A learned gate blends the three outputs.** A small learned projection from each token produces three mixing weights — the model itself decides, per token, per head, how much to trust *the floor plan vs. chosen shelves vs. the window*.

**What they reported:** training runs up to 27B parameters, where NSA matched or beat *dense full attention* on general benchmarks , clearly won on long-context suites (RULER, NIAH), and delivered on the order of **~9× faster prefill and ~11× faster decode** at long contexts — plus a bonus result: distilling a pretrained dense model into NSA form works, so there's a retrofit path too.

**Deployment line to know:** this lineage continues as **DSA (DeepSeek Sparse Attention), which shipped in DeepSeek-V3.2** — meaning one of the world's strongest open model families now runs native sparse attention in production. And note the timeline: this is all *this year*. You'd be writing a thesis in a field whose reference architecture was published months ago — great timing, and also a strong signal that your job is **adaptation and evaluation**, not invention, which is the natural shape of a master's thesis anyway.

#### Side by side

| | **MoBA** | **NSA** |
|---|---|---|
| Philosophy | Minimal change, one clean gate | Full redesign, three branches |
| How blocks get selected | Query ↔ mean-Key tag, top-k gate | Scores from a learned coarse "floor plan," then top blocks |
| Local guarantee | Own block always attended | Window branch always on |
| Blending | One softmax over chosen blocks | Learned per-branch gates |
| Hardware story | Reuses FlashAttention tiles | Custom Triton kernel, head-group shared reads, contiguity as a spec |
| Best understood as | "MoE routing for shelves" | "Map → neighborhood → street, with a safety net" |
| Deployed in | Kimi (announced) | DeepSeek V3.2 (as DSA) |

Both share the skeleton you've now mastered: fixed contiguous blocks, cheap block-level summaries for *selection only*, exact attention on real tokens, top-k per query, linear cost in n. If you can explain both papers in the vocabulary from our last exchange, you genuinely understand the state of the art.

#### So — has your thesis idea already been done?

Split the question into the same three tiers we've used all along, because the honest answer differs per tier:

**Tier 1 — the mechanism (block sparse attention, MoBA/NSA-style): YES, done.** By Moonshot and DeepSeek, at 15–27B scale. You are not, and should not be, trying to invent this. This is your *reference literature*, not your competition.

**Tier 2 — your actual thesis as scoped: NO, not to my knowledge.** Nobody, as far as I know (checked against the 2025 sparse-attention literature; I'll flag the limits below), has:

- trained small block-sparse models **on Bangla** and characterized how the mechanism behaves on Bengali text,
- built the **first Bangla long-context benchmark** (needle-in-haystack-style evaluation for Bangla),
- run your **linguistic ablations** (sentence/clause-boundary-aligned blocks vs. ruler-cut blocks; whether Bangla's morphology and word order shift where attention concentrates),
- studied whether low-resource, morphology-heavy languages need *different sparsity patterns* than English.

**Important honesty caveat:** absence of evidence from my training data is not proof of absence. Before you write your proposal, spend one afternoon verifying with exactly these searches — arXiv, ACL Anthology, Semantic Scholar, Papers with Code: *"Bengali sparse attention"*, *"Bengali long-context LLM"*, *"block sparse attention Bengali"*, *"Indic long-context benchmark"*, *"Bengali longformer"* (check whether multilingual Longformer variants cover Bengali), and check whether existing long-context suites (LongBench, RULER) have any Bengali track. Ask your advisor too — advisor-level "we tried this in our group" knowledge is invisible to search engines. I expect you'll find adjacent-but-not-the-same work (dense Bengali models like BanglaBERT; multilingual long-context encoders), and that's actually ideal: you need *neighbors* to cite and compare against, but open territory to stand on.

**The positioning sentence for your proposal, and I'd argue it's strong rather than defensive:** *"The block-sparse attention mechanism is established state of the art, validated at frontier scale in English/multilingual settings. This thesis performs the first systematic adaptation, training, and evaluation of block sparse attention for Bangla — including the construction of the first Bangla long-context evaluation suite — and investigates whether the sparsity decisions transfer to a morphologically rich, relatively low-resource language."* Nobody has done that, and it's exactly the right size for a master's thesis: real work, real novelty, bounded risk.

The concrete next move from here is either (a) I help you draft the full thesis proposal — research questions, methodology, timeline, expected contributions, in the standard proposal structure — or (b) we go hands-on immediately with the toy implementation. My honest recommendation for *thesis momentum*: the proposal, because it forces every remaining decision early. Which one?

---

## Turn 8

### 👤 Student

can you provide the detailed explanation of the MoBA and NSA research but this time with some reference/examples for me to properly understand their tasks? Having just the step by step details of their research does not entirely help me understand

### 🤖 Assistant

*(In this turn the full texts of both papers were fetched live from arXiv — everything below carries the papers' actual numbers and setups, not approximations. Raw tool output omitted from this archive.)*

Papers fetched — so everything below now carries their *actual* numbers and setups. I'll explain each paper as a sequence of **experiments** (the part you're missing: what question each experiment asks, how it's run, what the numbers say in plain words), with one running example threading through both: a ~100,000-token document where the sentence *"রাহিম তার মাকে প্রতিশ্রুতি দিয়েছিল কখনো ক্লাস মিস করবে না"* (Rahim promised his mother he'd never miss class) sits 12% into the text, and the final question is *"why did he skip school?"* — a needle 88% deep into a haystack.

#### Part 0: What "evaluation" means in these papers (the tasks, concretely)

Every long-context paper answers two questions: **(a) is quality preserved? (b) is it actually faster?** They measure quality with:

- **LM loss / validation loss** — next-token prediction error on held-out text. Lower = better language model.
- **Trailing LM loss** — loss on only the *last few tokens* of long sequences. This isolates long-context ability, because overall loss is dominated by short documents. In our running example: how well does the model predict the token right after "why did the boy skip school?" — the one that requires remembering block 12 from 88% earlier.
- **NIAH (Needle In A Haystack)** — plant a small fact inside boring filler text, ask the model to retrieve it. Score = a heatmap: every (needle-depth, context-length) cell colored by whether the answer came back. All green = perfect recall everywhere in the document.
- **RULER / LongBench** — harder crafted suites: multi-value needles (find *five* numbers), multi-hop QA (bridge two facts that only connect through each other), passage retrieval, code completion. In **LongBench**, our running example belongs in the "multi-document QA (HPQ/2Wiki)" columns — the model must *link* the promise to the skipping.
- **MMLU / GSM8K / BBH / MBPP** — standard general-knowledge, grade-school-math, reasoning, and coding benchmarks; included to prove sparsity didn't damage ordinary abilities.
- **Speed / timing** — attention-layer forward and backward time, decode memory traffic.

Both papers answer (a) at small scale first (cheap experiments to de-risk the design), then at deployment scale. Now watch them do it.

#### Part 1: MoBA, experiment by experiment (arXiv:2502.13189)

**Experiment 1 — Can MoBA equal dense attention from scratch? (the de-risk)**
They trained five model sizes — 568M, 822M, 1.1B, 1.5B, 2.1B — each to its compute optimum (~10–37B tokens), at 8K context. Configuration: block size 512, **top-k = 3** (your block + 2 selected history blocks) → **81% of attention pairs skipped**. Result: validation loss curves of MoBA and full attention are **within 0.001 of each other at every size**. In words: *throwing away 4 out of 5 comparisons cost essentially nothing* — and the gap didn't widen as models grew.

**Experiment 2 — Fine-grained block segmentation (this one is YOUR question!)**
Recall your "bad blocks" worry. MoBA tested exactly the granularity trade-off: at 32K context, holding sparsity fixed at 75%, they compare cutting the context into **8 blocks and picking 2** vs. **16/4** vs. **32/8** vs. **64/16** vs. **128/32**. Result: **more, smaller blocks beat fewer, bigger ones** — the coarsest config was measurably worse (~0.01 loss gap, which in LLM training is a lot). The field's answer to your instinct: don't try to build semantically "correct" blocks — **make blocks small and numerous so each query can cherry-pick precisely**. Your thesis question becomes: *does sentence-boundary-aligned granularity beat ruler-cut granularity?* — MoBA says smaller is better but never tested *linguistically aligned* cuts. That's clean open territory.

**Experiment 3 — The hybrid switch (a cost–quality dial)**
Recipe: train 90% of tokens with MoBA, switch to full attention for the final 10%. Result: position-wise trailing loss **matches pure full-attention training**, with **no loss spikes at the switch moment**. Plus a genuinely clever subsidiary finding: during SFT (instruction fine-tuning), MoBA underperformed — because SFT masks prompt tokens from the loss, so gradients must flow back through the whole context, and sparse attention chokes that flow. Their fix: **keep only the last few layers full attention, everything else sparse.** Note this for your thesis: it means sparse layers + a small full-attention tail is the practical pattern everywhere.

**Experiment 4 — Deployment scale: 8B model, 1,000,000-token context**
They took Llama-3.1-8B, continually pretrained it from 128K → 256K → 512K → **1M context** (block size 4096, top-k = 12 — only **4.7% of pairs kept** — and a layer-hybrid: 29 layers MoBA, last 3 full). Results against a full-attention twin trained identically:

| Benchmark | MoBA | Full Attention | Words |
|---|---|---|---|
| MMLU | 0.4903 | 0.4904 | a dead tie |
| GSM8K (math) | 0.7278 | 0.7142 | MoBA *wins* |
| LongBench | 0.4828 | 0.4821 | tie |
| RULER @128K | 0.7818 | 0.7849 | tie, at 62% sparsity |
| NIAH up to **1M** | full heatmap | — | recall works at 1M depth |

And the speed payoff at the attention layer: **6.5× faster prefill at 1M context, 16× at 10M tokens** (the 10M test keeping sparsity constant by growing block size).

Mechanism recap, exact: each block's name tag is the **average of its Keys** (computed on the fly, no parameters); score = one dot product per block; **top-k binary gate** (score = 1 if in top-k, else 0), impossible to select future blocks, and your own block is *forced always-on* with causal masking inside. Two unifying observations from their related-work section that tidy the mental filing cabinet: **sliding-window attention and attention-sink are just special gating functions of MoBA** (always-nearest / always-first+nearest), and **Quest is MoBA with smaller blocks and min-max pooled tags**. One framework, many instantiations.

#### Part 2: NSA, experiment by experiment (arXiv:2502.11089)

**Experiment 0 (their Section 2) — Why retrofit sparse attention isn't enough. This critique is the paper's spine.** Three checks, each with a named casualty:

1. **Phase restriction:** H2O accelerates decoding but needs expensive prefill bookkeeping; MInference accelerates prefill but not decoding. Either way one phase pays full price.
2. **GQA collision:** in modern models, several query heads share one KV group. If **each head picks its own blocks** (Quest-style), the group must still read the *union* of everyone's picks — so KV memory traffic barely drops, and the "savings" evaporate.
3. **The information argument:** they cite that the top 20% of attention covers only ~70% of total score mass — pruning the rest destroys the ~30% that carries precise signals; retrieval heads break.

Their conclusion: sparsity must be **natively trained** (model learns to live inside sparse access from step 0) and **hardware-aligned** (no scattered reads).

**The design, with their real hyperparameters.** Model: 27B-parameter MoE (3B active), 64 heads in 4 GQA groups; pretrained on **270B tokens** of 8K-length text, then long-context adapted to 32K. Three branches per query:

- **Compressed:** blocks of 32 keys pooled by a small *learnable* MLP (with intra-block position tags) — one detail worth correcting: these pooling windows actually **overlap** (stride 16 < size 32) so nothing falls in the crack between pools. For our 100K example → ~6,250 coarse tokens.
- **Selected:** top **16 blocks of 64 tokens each** (always including the 1 initial block and 2 local blocks — belt-and-suspenders), with **block importance scores borrowed free** from the compression branch's attention scores — the same floor-plan reading that found relevance also ranks shelves. No separate routing cost.
- **Sliding window:** **512 tokens**, always on — they found the local branch otherwise "shortcuts" learning , so branches are deliberately isolated.
- Fusion: a tiny learned per-head gate (three sigmoid weights) blends the branch outputs — in the spirit of: "this token: 70% chosen shelves, 15% map, 15% window." And the GQA answer to critique #2: **all 16 heads in a group share one selection**, so the kernel performs one big contiguous KV load per group.

**Experiment 1 — Pretraining loss: the headline.** NSA's loss curve is not equal to full attention's — it's **consistently lower** through 270B tokens of training. Losing 95%+ of attention pairs *and winning* simultaneously (rationale: sparsity forces the model to spend capacity on relevant information and filter noise).

**Experiment 2 — General benchmarks (27B):** NSA beats the dense model on **7 of 9** tasks: GSM8K **+0.034**, DROP **+0.042**, BBH +0.024 — MMLU essentially tied (0.565 vs 0.567). Same message as MoBA's table.

**Experiment 3 — NIAH at 64K:** **perfect accuracy at every (depth × length) cell** — the design (map → shelves → window) specifically covers the failure mode you now know: exact far-retrieval. Our Rahim needle lands square in a selected block.

**Experiment 4 — LongBench vs. all retrofit methods (the punchline table).** Same token budget for every sparse method (2,560 tokens per query):

| Method | Avg | Who | Meaning |
|---|---|---|---|
| H2O | 0.303 | KV-eviction | retrofit loses a lot |
| Quest | 0.392 | query-aware, inference-only | better, still behind |
| InfLLM | 0.383 | retrieval | — |
| Exact-Top | 0.423 | oracle-ish | — |
| Full Attention | 0.437 | dense baseline | — |
| **NSA** | **0.469** | **native sparse** | **beats dense by +0.032**, multi-hop QA +0.087 |

That single table is the entire argument of "natively trainable": *dense-trained-then-pruned < dense < sparse-trained-from-scratch*. Multi-hop QA is exactly "promise ⊕ skipping → answer," and native sparsity is the only family that gets stronger on it, not weaker.

**Experiment 5 — Long chain-of-thought.** Distilled from DeepSeek-R1 (SFT on 10B tokens of math reasoning traces), AIME 24: NSA-R **0.121 vs** Full Attention-R **0.046** at an 8k generation limit. Long reasoning chains are a *decoding-heavy long-context workload* — exactly where selective reading should shine.

**Experiment 6 — Real speed.** At 64K: **9.0× forward, 6.0× backward** kernel speedups; decoding memory traffic drops from 65,536 equivalent tokens to 5,632 per attention → **~11.6× expected decode speedup** . One architectural stat to quote in your thesis when motivating everything: they cite that attention is **70–80% of total decode latency** at 64K.

#### Part 3: The experiment menu to steal for your Bangla thesis

Reading them as a template, here's your scaled-down mirror — each item sized for a master's budget:

1. **Mini scaling law:** dense vs. block-sparse at 2–3 model sizes (e.g., 30–100M params) on Bangla corpus → a small version of MoBA Fig. 3. This is your headline figure.
2. **Trailing LM loss at long Bangla context** — the precise metric MoBA used; you build the Bangla version = long Bangla documents + loss on last tokens.
3. **Bangla NIAH** that *you design* — Bengali filler text, Bengali needles (dates, names, magic numbers), depth × length heatmap. First-of-its-kind resource.
4. **Granularity ablation (MoBA-style, upgraded by your question):** fixed sparsity; vary block size 128→512→1024; then add your novel arm — **sentence-boundary-aligned blocks vs. ruler-cut blocks**. MoBA proved finer is better; nobody tested *linguistically aligned*.
5. **Speed table on your own GPU** — attention forward time, dense vs. sparse, log scale. Mid-report credibility booster.
6. *(Stretch)* The NSA-style comparison direction for cheap: adapt an existing dense multilingual checkpoint toward sparse attention (their distillation pathway, mini version) — i.e., "retrofit" arm vs. "native train" arm at toy scale; even a weak version of that gradiented story is interesting.

**References to actually open:** MoBA paper + code at `arXiv:2502.13189` / `github.com/MoonshotAI/MoBA` (the repo is a clean FlashAttention-style implementation and the most readable entry point); NSA at `arXiv:2502.11089` / `github.com/deepseek-ai/NSA` (Triton kernels). For the papers, read Sections 3–4 (experiments) against the checklists above; the implementations are optional reading at this stage but great for later.

Given everything now on the table — mechanism, SOTA experiments, and the open Bangla-shaped gaps — the natural next artifact is the thesis proposal itself: research questions (Q1–Q3 from our earlier session + the granularity twist above), method plan, experiment list, and timeline. Want me to draft it?

---

## Turn 9

### 👤 Student

Just writing the numbers and resources they used are not enough. Since I knew nothing about this and I am trying to learn everything about this project from scratch, I need you to explain everything from scratch starting from the beginning. Everything that you are explaining about these papers are something that I am not familiar with in the first place

### 🤖 Assistant

You're right, and I'm glad you said it — I've been handing you chapter summaries when you needed chapter one. So let's build the ladder from the ground, brick by brick. **Everything the papers do is built on about a dozen basic concepts, most of which are simpler than they sound.** By the end of this, reread my previous message and it will feel like plain language.

#### 1. What a language model actually is

An LLM does exactly one job: **look at some tokens and predict a probability for every possible next token.**

Take the context: *"আমি স্কুলে যাব এবং"* ("I will go to school and"). The model outputs a score for **every token in its vocabulary** (tens of thousands of possible next pieces of text), then applies **softmax**, which converts those scores into percentages that sum to 100%:

```
study  → 32%     play  → 22%     learn  → 8%     banana → 0.001%   ...
```

That's the whole model. Everything else — layers, attention, 175B parameters — is machinery to make those percentages **good**: so that "study" beats "banana" after "go to school." (You already understand the attention part: attention lets each token's percentage be computed while *looking at the right parts of the context*, like "school" raising the odds of "study." That's all attention is for.)

#### 2. Training: how those percentages get good

**Pretraining** means: feed the model billions of text snippets from the internet. For each snippet:

1. Show the model all tokens except the last one.
2. Look at the probability it assigned to the *actual* last token.
3. Score that guess with the **loss**: `loss = −log(probability of the correct token)`.

Concrete numbers so "loss" stops being abstract:

| Probability model gave the right next token | Loss |
|---|---|
| 90% (very confident, correct) | 0.11 — small |
| 50% | 0.69 |
| 12% | 2.1 |
| 0.1% (confidently wrong) | 6.9 — huge |

Lower loss = the model's percentages match reality better. **Loss is the single ruler all the papers measure with.**

Then **gradient descent** nudges every model weight in the direction that would have made the correct token slightly more probable. That's it: billions of tiny nudges. When papers quote "validation loss 2.62," it's the average loss over text the model has *never seen* — unseen text is the fair test, because a model can memorize training text but can't memorize the future.

Two variants you'll see in these papers, now demystified:

- **Trailing LM loss**: same thing, but counted only on the *last few tokens of long documents*. Why? Because overall loss is dominated by short texts. Trailing loss answers precisely: *"does the model actually use information from deep inside a long document?"* — our Rahim meter.
- **Scaling law**: plot "model size / training compute" (x) against "loss" (y) and you get a smooth falling curve, like loss = 2.6 × (compute)^−0.06. You don't need the formula — the shape is the message: *loss falls predictably as you scale*. That gives researchers a clean new test for any architecture: **plot its curve against the standard architecture's curve.** Same curve or lower = you didn't break anything; above the curve = you lost quality. When I wrote "MoBA loss within 1e-3 of full attention, exponent −0.063 vs −0.063," that sentence just means: *the two curves are visually on top of each other.*

#### 3. The model's second life: fine-tuning (SFT)

A pretrained model is an autocomplete engine — brilliant at continuing text, terrible at *answering*. **Supervised fine-tuning (SFT)** continues training on curated pairs:

```
Prompt: "Explain why the sky is blue."     → loss NOT counted here
Answer: "Scattered sunlight has..."        → loss only counted on these tokens
```

Important detail that will matter for MoBA: **during SFT, the loss is computed only on the answer tokens, not the prompt tokens.** Remember that; it becomes a plot point later.

Also part of the lifecycle: **long-context adaptation** — after pretraining at 8,000 tokens per document, models are further trained on longer documents (100K+) so they can handle them. Names like RoPE/YaRN in the papers are just tools for adjusting how token positions are encoded during this extension; know the concept "position-encoding adjustment for longer contexts" and move on.

#### 4. Inference: the two phases (this is where speed numbers come from)

When you use a model:

- **Prefill** = reading your whole prompt at once (all of Rahim's document). Compute-heavy, mostly efficient on GPUs.
- **Decode** = generating one token at a time. To predict token #10,001, the model must re-read the Keys and Values (KV cache) of *all 10,000 previous tokens*. That's mostly **moving numbers from memory**, not math.

Why this matters: a GPU has two budgets — calculations per second, and numbers moved per second. Prefill uses the math budget; decode is limited by the *moving* budget. Now the NSA numbers I quoted become readable: at 64K context NSA reads the equivalent of **5,632 tokens instead of 65,536** per step → **~11.6× faster decoding**, because decoding gets its speed from *memory traffic*, and NSA deletes memory traffic. (And the context for all of it: at 64K, attention is 70–80% of decode time — delete it, win big.)

#### 5. Benchmarks: standardized exams with auto-graders

Loss proves a model is a good *text-predictor*. Benchmarks prove it's a good *assistant*, and they're standardized so different papers' numbers are comparable. Each is a fixed question set + automatic scoring. The ones in your papers, with real examples:

- **MMLU** — knowledge quiz: 57 subjects, 4-choice questions, answer letter compared automatically.
- **GSM8K** — grade-school word problems, exact-number grading: *"Natalia sold clips to 48 friends in April and half as many in May. How many altogether?"* → model must output **72**.
- **BBH** — a suite of 23 tricky reasoning puzzle types.
- **HumanEval / MBPP** — *"write a function that returns the largest even number in a list"*; the code is **actually executed against hidden test cases**; score = **pass@1** = fraction solved on first attempt.
- **DROP** — reading comprehension requiring counting/comparison over a long passage (*"how many total yards were the field goals?"*).
- **NIAH — the one your thesis must copy.** Plant a fact inside filler text (long repetitions of unremarkable sentences): [900 words of boring filler] … *"One of the special magic numbers for Rahim's promise is 723194."* … [more filler]. Then ask: *"What is the special magic number for Rahim's promise?"* A correct answer requires finding 3 tokens among 65,000. The score is a **heatmap**: one axis = how deep the needle sits in the document, other axis = total document length; each cell is pass/fail. **All-green heatmap = perfect recall at every depth and length.**
- **RULER and LongBench** — harder, more realistic versions of the same idea. RULER: plant *five* numbers, track variables, etc. LongBench uses *real* documents, and its **multi-document QA** subtask is literally our Rahim case: fact A in one document, fact B in another, the answer needs both stitched together — exactly where the papers show sparse models *winning*, which we'll return to.
- **AIME** — olympiad math, brutally hard; scores like 0.12 mean "solved 12%," which for this exam is respectable.
- **"5-shot"** you kept seeing = "we show the model 5 worked examples first"; **0-shot** = no examples, raw skill.

Calibration for reading result tables later: on these exams, a **0.001 difference is noise; 0.01 is small; 0.03+ is a real difference.** And any cell ≥ 0.99 on NIAH means "retrieved it."

#### 6. Two pieces of machinery only NSA needs

**Mixture-of-Experts (MoE).** Inside each layer there's a feedforward block ("the brain's muscle"). In an MoE model, instead of one muscle there are **many parallel "experts,"** and a tiny learned **router** fires only the top few per token. NSA's backbone: 72 experts, 6 fire per token. Result: a 27B-parameter model where only ~3B actually compute per token — big brain, small electricity bill. Hold this, because it's the exact analogy MoBA transfers to attention: **the router philosophy** — a cheap learned decision about *where resources go*, made per token.

**Distillation.** Instead of inventing training labels, let a smarter **teacher** model do the work and learn from its outputs. In NSA's reasoning experiment: DeepSeek-R1 (DeepSeek's reasoning model) generates full worked solutions to math problems; that harvest of "reasoning traces" (10B tokens' worth) becomes SFT data for the smaller student models. Nothing mystical: same next-token training, but on teacher-produced solutions instead of internet text.

#### 7. MoBA, now reread as a plain story

MoBA is a minimal-change idea: instead of letting every query consult every shelf , give each query a cheap directory (each block's **average Key** = one vector representing the block's contents), let it pick the **top-k shelves**, and run normal attention only inside those. Fixed rules: your own block always included; future blocks impossible. No new parameters — it's a *usage pattern* of attention, which is exactly why it can be swapped in/out freely.

- **The 5-model scaling experiment** was calibration on the ladder: for 5 sizes (0.57B–2.1B), train both dense and MoBA on the same data; the loss curves lie on top of each other → *the cheap pattern costs no quality at research scale.*
- **The 32K trailing-loss experiment** was the long-context meter: MoBA slightly behind on predicting the *deep* tokens of long documents (the Rahim meter), but the gap *shrinks* rather than grows with scale → "this will close at deployment scale."
- **The granularity ablation** is your "bad blocks" worry, answered empirically: hold the skipping budget constant (75%), vary shelf size — 8 big shelves pick 2, vs. 128 small shelves pick 32. **More small shelves win**, because a fine directory lets a query aim precisely. Translation for your thesis: not "build semantically perfect blocks," but *smaller and more numerous*, and — your open question — *linguistically aligned* on top.
- **The hybrid experiments** are pragmatic engineering: pretrain 90% cheap/SUBJECT-driven, finish 10% at full quality — trailing loss matches 100%-dense training, no instability at the switch. And the SFT discovery (sparse layers struggle because *loss-masked* prompts constrict gradient flow back through the context — recall Section 3's detail) is fixed by keeping **only the last few layers** dense: a pattern you'll see everywhere.
- **The 1M-context deployment test** (8B model, trained at 12 blocks of 4,096 each — 95% of pairs skipped): MMLU 0.4903 vs 0.4904 — the two models finished in a dead heat; NIAH heatmap green up to a million tokens; prefill 6.5× faster at 1M context, 16× at 10M.

#### 8. NSA, now reread as a plain story

NSA starts from an accusation and builds the fix. The accusation: retrofitting sparsity onto a dense-trained model is a broken plan — (a) you starve a model that spent its whole life expecting to see everything (they cite that skipping 80% of pairs destroys ~30% of the score mass), (b) and the "savings" don't even materialize on real hardware, because scattered small reads never saturate a GPU. Their fix: **train the model while sparse, from step 0** ("natively trainable"), and make every skipped-and-kept region a nice big contiguous chunk the GPU can process as one.

Per query, three parallel readers, blended by a learned gate :

1. **Map**: the entire document squeezed into ~6K coarse tokens (every 32 keys pooled into one by a small learned filter, with overlapping strides so nothing falls between pools) → a cheap global glance that answers "which neighborhoods matter to me?"
2. **Shelves**: the top **16 blocks of 64 tokens** (with 1 start-of-document and 2 local blocks always kept as insurance) — read exactly, token-level.
3. **Window**: last 512 tokens, always — the safety net for local grammar and phrasing.

The elegant trick: finding which shelves matter **costs nothing extra** — the map-reading already produces per-neighborhood scores, which double as shelf rankings. (One correction to how I described it earlier: NSA's pooling windows overlap — I previously described them as non-overlapping; the overlap detail is minor but now you can read it correctly in the paper.)

The experiments, reread with your vocabulary: **27B-MoE (3B active), 270B tokens pretrained sparse from scratch** → training loss *below* the dense control (the model gets *better* when forced to filter — sparsity as a noise filter). General exams: better on **7 of 9** (GSM8K +0.034, DROP +0.042; MMLU a hair behind at one decimal — noise). NIAH at 64K: all green. **LongBench — the money table**: with every sparse method given the same read budget (2,560 tokens per query), inference-only retrofits score H2O 0.303, Quest 0.392; dense full attention 0.437; **NSA 0.469** — the sparse-trained model *beats dense*, especially on multi-hop QA (+0.087), where stitching scattered facts is everything — which is our Rahim case exactly, and precisely where your thesis analysis with boundary-aligned blocks will live. Then AIME via distillation: 0.121 vs 0.046 — long reasoning chains are extremely selective readers, so the natively sparse student out-reads the dense student at the same size. Speed: **9× forward / 6× backward at 64K; ~11.6× decode** (back to Section 4's memory-traffic logic: 5,632 tokens read instead of 65,536).

#### 9. The compact glossary (keep this as your study card)

| Term | One-line meaning |
|---|---|
| Token | Slice of text; the atom of processing |
| Vocab | All possible tokens the model can emit |
| LM loss | −log(probability model gave the true next token) |
| Validation loss | Loss on unseen text; the fairness ruler |
| Trailing loss | Loss on last tokens of long docs; the "did you read the whole thing" meter |
| Scaling law | Loss falls on a smooth curve as model/data/compute grow |
| Pretraining | Next-token training on massive raw text (internet-scale corpus) |
| SFT | Fine-tuning on prompt→answer pairs; loss only on answer tokens |
| Long-context adaptation | Continued training with longer documents |
| Prefill / Decode | Reading the prompt / generating one token at a time |
| KV cache | Stored Keys+Values of past tokens; decoded tokens reread it every step |
| MoE | Many experts + router firing a few per token; big capacity, partial cost |
| Distillation | Learning from a teacher model's generated solutions |
| Benchmark | Fixed exam set with automatic scoring, comparable across papers |
| NIAH | Plant a needle fact in filler; measure retrieval (depth × length heatmap) |
| pass@1 | Fraction of coding problems solved on the first attempt |

**Checkpoint for you** — answer these three from memory, and you're past the prerequisite wall:  What does a trailing-loss gap measure?  Why can a loss be computed only on answer tokens during SFT, and why did that hurt sparse layers?  Why does sparse attention speed up *decoding* more than it speeds up *prefilling*, per the memory-bandwidth logic?

If any of the three feels shaky, tell me which one and we'll zoom into just that. And once these are solid, everything I wrote in the last two messages — the MoBA tables, the NSA pipeline, and the menu of Bangla experiments you can mirror — becomes a plan you own rather than a paper you're scared of. Ready for the quiz answers or for drafting your proposal?

---

## Turn 10

### 👤 Student

can you extract this entire conversation into a Markdown file in "C:\Users\User\Desktop\NLP" this directory?

### 🤖 Assistant

> This document was produced in response to that request.

---

## Quick-reference index of everything decided/established in this conversation

**Corrected understanding (final form):**
- Self-attention compares every token with every other (O(n²·d)); the cost is the *score matrix*, not "consumed tokens."
- Block sparse attention keeps exact softmax attention but restricts each token's audience to a few fixed contiguous blocks → O(n·k·d), linear in n.
- Block summaries (MoBA's mean-key, NSA's compressed map) are used for **selection only** — real values always come from real tokens inside chosen blocks.
- "Dynamic" applies to *selection*, never to re-segmenting blocks; semantically-clustered blocks exist (Reformer/Routing Transformer) but lost to contiguous-block selection for hardware reasons.

**The student's own research questions (thesis gold):**
- **Q1** — Do sentence/clause-boundary-aligned blocks beat ruler-cut blocks on Bangla? (MoBA proved *finer* blocks win; linguistic alignment is untested anywhere.)
- **Q2** — Does content-based selection (MoBA-style) eliminate boundary sensitivity?
- **Q3** — Does Bangla's rich morphology / word order shift attention concentration, i.e., does Bangla want different sparsity patterns?

**Loading-bearing papers:** Sparse Transformer (1904.10509) → Longformer (2004.05150) → BigBird (2007.14062) → FlashAttention (2205.14135) → Quest (2406.10747) → **MoBA (2502.13189)** → **NSA (2502.11089)**.

**Concrete Bangla experiment menu (sized for a master's budget):**
1. Mini scaling law: dense vs. sparse at 2–3 model sizes on a Bangla corpus.
2. Trailing LM loss at long Bangla context (dense vs. sparse).
3. Build the **first Bangla NIAH / long-context benchmark**.
4. Granularity ablation: block size sweep + sentence-boundary-aligned arm (novel).
5. Attention-time speed table on own GPU.
6. *(Stretch)* Retrofit vs. native-train mini comparison (NSA's distillation pathway, toy scale).

**Open to-do for the student:** verify via searches (arXiv / ACL Anthology / Semantic Scholar) that no prior Bengali block-sparse or Bengali long-context work exists; ask advisor for hidden prior work; confirm compute budget and degree/timeline; then draft the thesis proposal (next planned artifact in the conversation).

---

## Turn 11

### 👤 Student

Let me recap my understanding of my thesis project: Current LLMs use self attention mechanism where every token is compared with every other token to generate a value. This is computationally heavy. My thesis project is to implement block sparse attention mechanism. This is where the context is sliced into blocks. Each block has a number of token inside and has a identity token. So when the user sends a prompt, the token is not compared with every token of the context but rather compared with the identity token of each block and then when done comparing, the top k blocks are selected and the token is compared to all the tokens inside that block to generate a value. The complexity of self attention was O(n^2) where every token was compared with every token to create a relation. but using block sparse attention, the complexity is reduced to O(n.d.k) which is significantly less computationally heavy compared to self attention. My unique thesis proposal is to implement this mechanism in Bengali language to reduce computational cost. Am I correct?

### 🤖 Assistant

Good progress — this is meaningfully better than the Turn 2 understanding (the "blocks summarize into one token" misconception is gone, and the two-stage routing→reading structure is right). Let me score the recap precisely, then fix the remaining gaps.

#### What you got right ✅

- Self-attention compares every token against every token, and it's computationally heavy → correct.
- Blocks are slices of the context containing many tokens → correct.
- **Selection then exact reading:** query scores against per-block summaries → top-k blocks chosen → attention then runs over the *real tokens inside those chosen blocks* → correct. This is the two-stage rule that took several attempts to land, and you now have it.
- O(n²) → roughly O(n·k·d)-shaped reduction → correct in shape.

#### The remaining corrections

**Fix 1 — "identity token" → call it a block summary (or "name tag").**
MoBA's tag is the **mean of the block's Keys** — computed on the fly, no learned parameters, no token stored in the sequence. NSA's is pooled "coarse tokens" (a small learnable MLP with overlapping windows). It's a mathematical vector used for **routing only**, not a token. The design that inserts an actual generated token per block is a different family (Landmark Attention) — worth one sentence in the thesis so a reviewer can't be tripped by terminology.

**Fix 2 — "when the user sends a prompt, the token…"**
The **user's message is the prompt, not the Query**. A Query is computed for *every token in the context, every forward pass* — including during training, where no user exists at all. Write it as: *each token in the context scores its Query against every block's summary*. Conflating these two meanings of "query" will confuse examiners.

**Fix 3 — the recap omitted the always-on safety net.**
Selection is never trusted alone. In every serious design: **your own block is always attended with no gate at all** (MoBA's "invariance"), a sliding window is always on (NSA), a few global/hub blocks remain reachable, and stacking depth lets later layers recover wrong guesses. Selection handles *distant content relevance*; the local window covers *near relevance for free*.

**Fix 4 — write the complexity precisely.**
O(n·d·k) has the right shape; write it **O(n·k·d), where k = tokens attended per token (or blocks × block size), a constant independent of n**. Two footnotes that make it bulletproof:

- The selection stage itself still costs O(n²·d/b) — quadratic in form but divided by block size b (hundreds-to-thousands of times cheaper). One sentence on this earns the "toward O(n)" claim honestly.
- If k grows with n, you're back to quadratic — linearity *comes from* keeping k fixed.

**Fix 5 — "unique proposal is to implement this in Bengali to reduce cost" needs unpacking.**

- **The mechanism is language-agnostic.** There is no Bangla-specific modification inside attention math. "For Bangla" means: Bangla corpus + tokenizer, Bangla-trained models, and Bangla *evaluation* (perplexity, NIAH, long-document tasks). Mechanism = one codebase; Bangla = the experimental setting.
- **What's unique is not the mechanism** — MoBA/NSA did that at 15–27B scale. The novelty is: (1) first systematic adaptation/training/evaluation of block sparse attention *on Bangla*, (2) the **first Bangla long-context benchmark**, (3) the linguistic ablations — sentence-boundary-aligned vs. ruler-cut blocks (Q1), content-based selection vs. boundary sensitivity (Q2), whether Bangla's morphology shifts attention concentration (Q3). Honesty rule: verify with actual searches (arXiv, ACL Anthology) that no prior Bengali work exists *before* writing "first/unique" in the proposal.

#### Your recap, corrected (adopt this version)

> Current LLMs use exact self-attention: each token computes a Query and is compared against every other token's Keys, then blends their Values — O(n²·d), per layer per head. Block sparse attention keeps this math exact but partitions the sequence into fixed, contiguous, equal-sized blocks. Each block has a cheap summary (MoBA: mean-Key vector; NSA: learned pooled coarse tokens) used for **selection only**. Every token's Query is scored against all block summaries; the top-k blocks are chosen — with the token's own block (and a local window) always attended ungated, plus global blocks for reachability. Exact attention then runs over the real tokens inside the chosen blocks. With k constant, cost is O(n·k·d), linear in n (selection adds O(n²·d/b), a heavily discounted residual). The mechanism is language-agnostic; this thesis performs its first adaptation to Bangla — where morphology yields long token sequences and no long-context benchmark exists — contributing the first Bangla long-context evaluation suite and testing linguistically-aligned block boundaries (Q1–Q3).

You're past the conceptual wall — the remaining work is precision, not understanding. Next step options: (a) draft the full thesis proposal with Q1–Q3, or (b) build the tiny dense-attention + block-sparse-mask implementation to *watch* the score table shrink. Which one?

---

## Turn 12

### 👤 Student

Okay. There are still some things I need to understand. First of all I did not understand the terms Gate, Global blocks and Sliding window. Secondly, I still need to learn what the MoBA and NSA did exactly. I understood that MoBA did exactly what I told in my previous prompt about my understanding of the project. Correct me if I am wrong in this. And I did not understand what NSA did at all. Then finally, from my unique contribution, I understood your first point but did not get the 2nd point. I need you to give me full detailed and comprehensive explanation of both the papers MoBA and NSA on what they did suited for my understanding, explain my contribution and also explain the terms which I had trouble understanding.

### 🤖 Assistant

Three questions, three full lessons. Intuition first, math after, and the running example (Rahim's promise, buried 12% into a 100,000-token Bengali document, question asked at the end: *"why did he skip school?"*) threading through everything.

## 1. The three terms

### Sliding window (also: local window, neighborhood)

**What it is:** when a token computes its representation, it always gets to read the last `w` tokens before it — its nearest neighbors.

```
token positions:  …  8   9   10  11  12  13  14 …
                              └─────┬─────┘
token 12 attends to:          10, 11, 12, 13, 14      (w = 5, only nearby tokens)
```

**Why it exists:** most of what language needs is *local*. Grammar, pronouns ("he," "সে"), the phrase you're mid-way through, the sentence just read — all within a window of a few dozen tokens. It's "Layer A" from Turn 6 — a purely positional relevance rule that needs zero intelligence: *your neighbors are almost always relevant.*

**Cost:** every token does `w` comparisons, total O(n·w·d) — genuinely linear, the cheapest useful attention that exists.

**Its fatal limitation:** it can only see `w` tokens back. If the needle — Rahim's promise — is 80,000 tokens back, a sliding-window model *physically cannot see it in one layer*, no matter how large the model. Information from far away can only arrive gradually, relayed token-to-token through many layers. That limitation is exactly what the other two terms fix.

### Global blocks (also: global tokens, hubs)

**The problem with only-local:** if every token sees only its neighbors, how does the beginning of a 100k-token document ever communicate with the end?

**The fix:** designate a few blocks (or tokens) that *everyone is allowed to attend to* — information hubs, like a public notice board every visitor can read. Any token can consult a hub, so anything written anywhere can reach anywhere in **two hops**:

```
    far token ──> hub ──> you      (2 hops instead of 80,000 relays)
```

**Where it appears:** Longformer and BigBird build their patterns around always-attending-to global tokens. NSA uses a reduced version as cheap insurance: among the 16 blocks its selection opens, **1 "start-of-document" block and 2 local blocks are forced in no matter what the gate says** — hubs and neighbors are never left to a gamble.

**In one line:** sliding window = "you always hear the people next to you"; global blocks = "there's a notice board everyone can read, so news travels across the whole document."

### Gate — two different senses; keep them separate

**General meaning:** a gate is a tiny, cheap mechanism that decides *where scarce resources go* — instead of giving every token access to everything, a gate allocates access.

**Sense 1 — the routing/selection gate (MoBA's core).**
For each query token, the gate scores every block and picks the winners:

```
score block 1: 0.02   block 7: 0.61   block 19: 0.44   …   block 51: 0.01
→ keep the top-k (blocks 7 and 19), mask everything else
```

This is literally the same trick as **Mixture-of-Experts routing** inside models like DeepSeek/Mixtral: a small router looks at the input and decides which few "experts" to consult. MoBA is called *Mixture of Block* attention because blocks play the experts' role. The scoring rule is learned during training, not programmed.

**Sense 2 — the blending gate (NSA's fusion).**
NSA doesn't just *select* blocks; it computes three separate outputs (three "readers," Part 3 below) and a tiny learned function produces three mixing weights, per token, per head:

> "this token: 70% exact-shelves output + 15% compressed-map output + 15% window output"

So: **Sense 1 decides *which blocks to read*; Sense 2 decides *how to combine* the results.** When papers say "gated," check which sense applies.

Also note the word **"ungated"**: your own block is attended *without* any scoring — always on by rule, not by decision. That's MoBA's "invariance" and NSA's forced local blocks.

## 2. MoBA — "MoBA did exactly what I described." Verdict: **~90% yes**

The recap — *slice context into blocks → query compares against each block's summary → top-k chosen → exact attention inside the real tokens of those blocks* — **is MoBA's recipe.** The student has correctly identified that MoBA is the direct realization of the described mechanism. The missing 10% is three rules and the *proof*:

**The three rules the recap omitted:**

1. **Your own block is always attended, ungated.** No scoring, no gamble — you always read your own neighborhood. This single rule guarantees local relevance is never lost.
2. **No future blocks, ever.** During training and generation, the gate may only score blocks *before* the current position (causality discipline — a subtle trap the paper calls out explicitly).
3. **Exact attention, renormalized.** Inside the chosen blocks, softmax runs over *only* the selected tokens — percentages recomputed so they still sum to 100%.

Plus the terminology alignment from Fix 1: the "identity token" is the **mean of the block's Keys** — computed on the fly, zero learned parameters, dirt cheap.

**What MoBA's contribution actually was** — pieces of the mechanism existed before; MoBA's claim was *"this is good enough that you don't need full attention at all."* Four experiments prove it:

| # | Experiment | What it established, in plain words |
|---|---|---|
| 1 | Train 5 model sizes (568M–2.1B), MoBA vs dense side by side (`block 512, top-3` → **81% of comparisons thrown away**) | Loss curves within 0.001 of each other at every size — skipping 4 out of 5 comparisons cost essentially nothing, and the gap didn't grow with scale |
| 2 | At 32K, same sparsity budget, vary granularity: 8 big blocks pick 2 … up to 128 small blocks pick 32 | **More, smaller blocks beat fewer, bigger ones** — "don't build smarter blocks; slice finer and let queries cherry-pick." The empirical answer to the old bad-blocks worry |
| 3 | Hybrid training: 90% of tokens sparse, final 10% full attention | Matches pure-dense quality, no instability at the switch; SFT (loss-masked prompts constrict gradient flow) needs the **last few layers full** |
| 4 | Deployment: Llama-3.1-8B extended to **1M tokens** (block 4096, top-12 → only 4.7% of pairs kept, last 3 layers full) | Ties dense on quality; perfect needle recall up to 1M depth; **6.5× faster prefill**, 16× at 10M |

**One-line verdict:** *MoBA = the described mechanism + the own-block rule + causal discipline + the empirical proof that it costs no quality at scale.*

## 3. NSA — from zero

### The problem NSA attacks — two accusations

NSA opens by accusing the rest of the field of two failures:

1. **"Bolted-on sparsity doesn't teach anything."** Almost all older methods train a model densely, then mask attention at inference. The model spent its entire life learning to *use full access* — then you starve it 95%, and quality collapses. NSA's answer: **train the model while it is already sparse, from step 0** ("natively trainable"). The model learns to live with sparse access as part of its nature.
2. **"Token-level sparsity wastes the GPU."** GPUs only earn their name on big dense matrix tiles; scattered per-token reads are bound by memory traffic, not math. NSA's answer: selection must produce **big contiguous chunks** — blocks — so the hardware stays fed.

### The design: three readers, one blend

Where MoBA has **one** selection mechanism, NSA gives every query **three parallel readers**, each a different granularity. The established metaphor: **map → neighborhood → street**.

```
                    your query: "why did he skip school?"
                            │
     ┌──────────────────────┼──────────────────────┐
     ▼                      ▼                      ▼
 COMPRESSED BRANCH     SELECTED BRANCH        SLIDING WINDOW
 ("the map")           ("the shelves")        ("the safety net")
 whole document        the 16 blocks          last 512 tokens
 squeezed to ~6,250     the map recommends,    always on, never
 coarse tokens; sweep   read their real        gated
 it all, cheaply        tokens exactly
     │                      │                      │
     └──────────── blend-gate (Sense 2!) ──────────┘
                     ▼
            final output per token
```

**Reader 1 — Compressed branch (the map).** Keys and values are pooled: every **32 tokens squeezed into one coarse token** by a small learned filter, with **overlapping windows** (stride 16 < size 32, so nothing falls in the gap between two pools) and positional tags attached. A 100,000-token document becomes ~**6,250 coarse tokens**. The query sweeps all of them cheaply — a glance at the whole document. (The coarse queries carry positional encoding, so a query can ask *position-questions* like "what was said near the start?")

**Reader 2 — Selected branch (the shelves).** The map's scores are reused: the top **16 blocks of 64 real tokens** are opened and read exactly, with 1 start-of-document block and 2 local blocks force-included (the insurance from 1(b)). The elegance: **finding which shelves matter costs nothing extra** — the map-reading already produced per-neighborhood scores, reused as shelf rankings. No separate routing step like MoBA needs.

**Reader 3 — Sliding window (the safety net).** Always on, ungated. Deliberately **isolated** from the other branches during training — if mixed in from the start, the model lazily leans on the window and never learns to use selection. Branches are seeded from different sources.

**The blend gate.** A tiny learned function produces three weights per token per head — Sense 2 of "gate": *70% shelves + 15% map + 15% window* for our query.

**The hardware clincher.** Query heads come in groups that share one key/value set (GQA — "several parallel attention specialists share one library card"). NSA forces **all 16 heads in a group to make the same selection**, so the GPU loads one big contiguous KV chunk per group instead of dozens of conflicting scattered reads. This detail is *why* the claimed speedups actually materialize.

### Walkthrough of the running example

Rahim's document: 100,000 tokens; the promise ("রাহিম তার মাকে প্রতিশ্রুতি দিয়েছিল কখনো ক্লাস মিস করবে না" — *Rahim promised his mother he'd never miss class*) sits at token ~12,000. The question arrives at token 99,999.

1. **The map:** 100,000 real tokens → 6,250 coarse dots. The query sweeps all 6,250. Dots near the start (where the promise lives) score high — school/class/promise content matches.
2. **The shelves:** the map's scores rank the 64-token blocks; the block containing the promise is opened, and the query reads its *real* tokens precisely — the dependency gets resolved here.
3. **The window:** the last 512 tokens, always — keeping local phrasing and flow intact.
4. **The blend:** the gate mixes the three outputs; here, heavily shelves-weighted.

**MoBA could do this too** (its gate would pick the promise-block directly). The NSA-specific claims are the *hierarchy* (sweeping 6,250 map dots beats scoring every block directly), the *reuse* of map scores, and the *hardware-native blend* of three granularities.

### What NSA proved

- **Trained sparse from scratch on 270B tokens (27B MoE, 3B active per token): training loss sat BELOW the dense control.** Not "equal to dense" — *better*. Rationale: forced filtering acts as a noise filter.
- General benchmarks: better on 7 of 9 (GSM8K +0.034, DROP +0.042; MMLU essentially tied).
- NIAH at 64K: perfect, all green — the needle lands squarely in a selected block.
- **LongBench — the money table.** Every method given the same 2,560-token read budget:

| Method | Type | Score |
|---|---|---|
| H2O | dense-trained, KV-evicted at inference | 0.303 |
| Quest | dense-trained, query-aware at inference | 0.392 |
| Full attention (dense) | — | 0.437 |
| **NSA** | **native sparse (trained from step 0)** | **0.469** |

Retrofits that prune a dense model land *below* dense; a natively sparse model lands *above* it — strongest on multi-hop QA (+0.087), the promise ⊕ skip-school pattern exactly. That staircase is the whole argument for "natively trainable."
- Long reasoning: distilled math traces, AIME 0.121 vs dense 0.046 — long chain-of-thought is an extremely selective reader.
- Speed at 64K: 9× forward, 6× backward, decode reads **5,632 token-equivalents instead of 65,536** → ~11.6× faster decoding (decode speed = memory traffic; sparse attention deletes memory traffic). Attention is ~70–80% of decode time at 64K — which is why deleting most of it matters so much.

### MoBA vs NSA, compressed

| | **MoBA** | **NSA** |
|---|---|---|
| Philosophy | minimal change: one routing gate | full redesign: three readers + hardware engineering |
| Selection | query ↔ mean-Key tag of each block, top-k | coarse "map" scores the document; top blocks read exactly; block rankings borrowed from the map |
| Local guarantee | own block, always, ungated | 512-token window, always, ungated (+1 start +2 local blocks forced) |
| Blending | none needed — one selection | learned blend gate over the 3 branch outputs |
| Trained | sparse in pretraining, with dense-finish/hybrid options | natively sparse from step 0, branches isolated |
| One-liner | MoE routing for shelves | map → neighborhood → street, with a safety net |

**Where the recap sits:** the described mechanism is MoBA (one flat directory, one gate). NSA is the same skeleton grown into a hierarchy: don't score every shelf directly — first price the *map* of the building, then zoom. Both papers share the skeleton already mastered: fixed contiguous blocks, summaries for selection only, exact reading of real tokens, linear cost in n.

## 4. Contribution point 2: "the first Bangla long-context benchmark" — explained

Point 2 sounds abstract — "build a benchmark" — but it is concrete once you see what a benchmark *is* and what the experiments silently require.

### What a benchmark actually is

A benchmark = **a fixed, standardized exam with an automatic grader.** That is what makes the tables in Part 3 meaningful: MoBA and NSA compare on the *same* exam — NIAH's depth × length heatmap, LongBench's multi-hop QA. Standardized exam + automatic scoring = any paper's number can be put next to any other paper's number.

Now the problem: **NIAH, RULER, and LongBench are all English.** There is no equivalent exam in Bangla. So the question *"does sparse attention preserve the ability to find information buried 80,000 tokens deep in a Bengali document?"* cannot currently be *measured* — the instrument does not exist. **You build the instrument.**

### What building it concretely means (a recipe copied from the papers' own evaluations)

Not a mysterious "resource": a small dataset + scoring script + harness. The template:

1. **Filler text:** long runs of ordinary Bengali prose — e.g., Bangla Wikipedia articles or news text, concatenated into documents of controlled lengths (2k → 64k tokens).
2. **Needles:** at chosen positions (10%, 50%, 88% of the way in…), plant small factual sentences — the Bengali analog of *"One of the special magic numbers for Rahim's promise is 723194"*. A handful of needle types is enough: a known name, a date, a "magic number", and a fact that pairs with a second fact elsewhere (the multi-hop case: promise ⊕ skipping-class must be stitched).
3. **Questions + autograder:** ask *"What is the special magic number for Rahim's promise?"* and score automatically — exact match / numeric match. No human judgment anywhere, so thousands of cells can be scored cheaply.
4. **The sweep & the heatmap:** vary needle depth × document length; each cell = did the model find it?
5. **Deliverable:** the dataset, the scoring code, the harness — the benchmark. (The Bengali variant of exactly what two frontier papers used.)

A master's-sized version is a few hundred planted needles across a depth × length grid — days of work once the training pipeline exists, because the same evaluation loop is reused for every model.

### Why this counts as a *thesis contribution* — three reasons

1. **You cannot measure your other claims without it.** Q1 (sentence-aligned vs ruler-cut blocks), Q2 (does dynamic selection remove boundary sensitivity), Q3 (does Bangla concentrate attention differently) are all claims about *long Bengali documents*. To compare any two models on those questions, a Bengali long-context yardstick is needed. The benchmark is not a side project bolted onto the thesis — **it's the measuring instrument every experiment in the thesis uses.**
2. **Benchmarks are first-class publications in NLP.** A benchmark later researchers sit for their own Bangla long-context models gets cited by every paper that uses it — often as heavily as a method paper. And it's the kind of contribution realistic on a master's budget (no frontier compute required).
3. **First-mover value.** Whoever creates the Bangla long-context benchmark becomes the reference point for everyone who works on Bangla LLMs afterwards — the same way the English NIAH made every long-context paper after it comparable.

**Scope guard** for stating it precisely in the proposal: NIAH-style tasks measure *exact long-range retrieval* — the capacity that sparse attention puts most at risk (window-only models physically can't see a needle 30k back). It is a stress test of the riskiest part of the design, not a claim of general understanding. Framed that way, it's unassailable.

## The synthesis in six sentences

- The **sliding window** is the always-on local reader (cheap, linear, blind past its width); **global blocks** are notice-board hubs granting every-to-every reachability in two hops; a **gate** is a tiny learned allocator — the *routing* sense picks which blocks a query reads (MoBA), the *blending* sense mixes several readers' outputs (NSA).
- The recap **is MoBA** — the described mechanism plus three added rules (own-block always-on, causal gate, renormalized exact reading) and the empirical proof at scale.
- **NSA** is the same skeleton grown upward: instead of one flat gate over all blocks, a cheap compressed *map* of the whole document prices relevance, its scores pick fine blocks for exact reading, an always-on window catches the near stuff, and a learned blend-gate mixes the three — all trained sparse from step 0, which is why it *beats* dense instead of merely matching it.
- Contribution point 2 is **building the Bengali version of the standardized exam** those papers used to prove themselves — filler Bengali text, planted needles, automatic scoring, a depth × length heatmap.
- That benchmark is not a side artifact: it is the yardstick the Q1–Q3 experiments are measured with, and a publishable standalone resource.
- Mechanism (MoBA/NSA): done by Moonshot and DeepSeek. Mechanism + Bangla corpus + Bangla benchmark + Bangla linguistic ablations: nobody — this thesis.

Next step, as before: (a) draft the full thesis proposal now that every piece is on the table, or (b) build the tiny dense attention + block-sparse mask to *watch* the gate and the map working in code. Which one?

---

## Turn 13

### 👤 Student

can you update the markdown file to include this current chat?

### 🤖 Assistant

> This extension was produced in response to that request — Turns 11–12 appended to the archive on 2026-11-06.

## Extension quick-reference index (Turns 11–13)

**Recap verdict (Turn 11):** the student's description of block sparse attention now matches **MoBA's recipe** (slice → per-block summaries → top-k → exact attention inside real tokens) with three missing rules restored (own block attended ungated; causal gate — no future blocks; softmax renormalized over selected tokens). Terminology fixed: "identity token" → **block summary / name tag** (MoBA: parameter-free mean-Key vector; NSA: learned pooled coarse tokens). Query ≠ user prompt. Complexity written **O(n·k·d)** with k a constant, plus the honest selection residual O(n²·d/b). Scoping: the mechanism is language-agnostic; the novelty is Bangla adaptation + the first Bangla long-context benchmark + linguistic ablations (novelty to be verified by search before claiming "first").

**Terms resolved (Turn 12):**
- **Sliding window** — every token always attends its last w tokens; cheapest useful attention; blind beyond w; always on and ungated in both papers (MoBA: own block; NSA: 512-token branch).
- **Global blocks** — designated hub blocks everyone can reach; any-to-any reachability in two hops; the Longformer/BigBird trick; NSA keeps a reduced version as insurance (1 start + 2 local blocks forced into the selection).
- **Gate** — two senses: (1) *routing/selection gate* (MoBA: query scores each block's mean-Key tag, top-k selected — MoE-style, learned in training); (2) *blending gate* (NSA: learned per-head weights mix the three branch outputs). "Ungated" = always-on by rule, never scored.

**MoBA verdict:** the student's recap is MoBA = described mechanism + own-block rule + causal discipline + renormalized exact reading. MoBA's contribution is the proof at scale: 5 sizes with loss within 0.001 of dense at 81% skipped; finer blocks beat coarser at equal sparsity; hybrid 90%-sparse/10%-dense training with the last layers dense (SFT gradient-flow fix); Llama-3.1-8B at 1M context — MMLU tie, perfect NIAH heatmap, 6.5×–16× prefill speedups.

**NSA, taught from zero:** two accusations (bolt-on sparsity starves a dense-trained model; scattered token-level reads waste the GPU) → three readers per query (compressed "map" — 100k context → ~6,250 coarse tokens via learned overlapping 32-key pooling with positional tags; selected branch — top 16 blocks × 64 real tokens with map scores reused as rankings, 1 start + 2 local blocks forced; sliding window — 512 tokens, isolated during training so branches don't shortcut) → learned blend gate → GQA head-group–shared selection = one contiguous KV load per group → hardware-native speedups. Evidence: pretraining loss *below* dense over 270B tokens; 7/9 general benchmarks better; NIAH 64K all green; LongBench budget-matched staircase (H2O 0.303 < Quest 0.392 < dense 0.437 < NSA 0.469, multi-hop QA +0.087); AIME 0.121 vs 0.046; ~9× forward / ~11.6× decode at 64K. Production lineage: DSA in DeepSeek-V3.2.

**Contribution point 2 explained:** a benchmark = standardized exam + automatic grader — the thing that made MoBA/NSA results comparable; NIAH/RULER/LongBench are English-only, so no Bangla long-context instrument exists. Building it: Bangla filler corpus at controlled 2k–64k lengths; planted Bengali needles (names, dates, magic numbers, multi-hop pairs like promise ⊕ skipping) at chosen depths; auto-graded retrieval; depth × length sweep → heatmap; deliverable = dataset + scoring code + harness. It is (a) the measuring instrument all three research questions require, (b) a first-class NLP publication at master's budget, (c) first-mover citation value for Bangla long-context work. Scope frame: NIAH measures exact long-range retrieval — the capacity sparse attention most endangers — a stress test, not a claim of general understanding.

**State after Turn 12:** understanding complete at the level needed to write the proposal. Next planned artifact unchanged: the full thesis proposal (research questions, methodology, experiment menu, timeline) or the hands-on toy implementation (dense attention + block-sparse mask + MoBA-style gate), student's choice.

*End of archive. Extracted 2026-11-05; extended with Turns 11–13 on 2026-11-06.*
