# Models and Hyperparameters (Decision Slots)

**Status:** All values are OPEN unless marked otherwise. Do not fill a slot silently.
**Companions:** `04-experimental-design.md` §4 (full worksheet) · `10-open_questions.md` (Q-32, Q-33, Q-34, Q-36)

---

## 1. The blank-slot rule

A blank here means **"not decided"**, not "use the default." Before the first main run, every slot must be filled and recorded in `09-decisions-log.md` as a decision (or explicitly PROPOSED and adopted). Then the resolved config is hashed, and that hash goes into every run registry entry.

## 2. Fixed (from the decision log)

| Item | Value | Status |
|---|---|---|
| Model sizes | 30M and 125M params | 🧪 WORKING (D-16) |
| Block size `B` | 512 tokens | 🧪 WORKING (D-07) |
| Top-k `k` | 3 total (own + 2 history) | 🧪 WORKING; verify against MoBA code (Q-23) |
| Context length | 8,192 | 🧪 WORKING (D-15) |
| Training tokens | 2–4B per model | 🧪 WORKING (D-17) |
| Architecture family | Llama-style decoder | 🧭 DECIDED (D-55) |
| Position encoding | RoPE (θ=10,000) | 🧭 DECIDED (D-55) |
| Attention variant | MHA (no GQA) | 🧭 DECIDED (D-55) |
| Tied embeddings | yes | 🧭 DECIDED (D-55) |
| Normalization | RMSNorm, pre-norm | 🧭 DECIDED (D-55) |
| FFN activation | SwiGLU | 🧭 DECIDED (D-55) |
| Bias | no | 🧭 DECIDED (D-55) |
| Dropout | 0.0 | 🧭 DECIDED (D-55) |

## 3. Decided configuration (D-55)

| Slot | 30M model | 125M model |
|---|---|---|
| Vocabulary `V` | 32,000 | 32,000 |
| Width `d_model` | 512 | 768 |
| Heads `H` (`d_head=64`) | 8 | 12 |
| Layers `L` | 6 | 14 |
| FFN hidden `d_ff` | 1,024 | 2,048 |
| **Exact parameters** | **32,118,784** | **123,687,936** |

Remaining open slots (not yet decided — do not fill silently):

| Slot | Options | Status |
|---|---|---|
| Special tokens | BOS/EOS/PAD/UNK | ❓ OPEN (set with tokenizer, Q-33) |
| Precision | BF16 / FP16 / FP32 | ❓ OPEN (RTX 3060 BF16; GTX 1660 FP16/FP32) |
| Gradient checkpointing | on / off | ❓ OPEN (likely needed at 8K/12 GB) |
| Flash-attention kernel | version | ❓ OPEN (must test on both GPUs) |

## 4. Open slots — tokenizer

| Slot | Options | Status |
|---|---|---|
| Library | HF `tokenizers` / SentencePiece / custom | ❓ OPEN |
| Algorithm | BPE (proposed D-28) | 🧪 WORKING |
| Vocab size | ~32K | ❓ OPEN |
| Initial alphabet | bytes / chars / graphemes | ❓ OPEN (grapheme init recommended) |
| Byte fallback | yes / no | ❓ OPEN |
| Merge rules | learned / morphology-aware | ❓ OPEN |

## 5. Open slots — optimization

| Slot | Options / candidates | Status |
|---|---|---|
| Optimizer | AdamW (candidate) | 💡 AI SUGGESTION |
| Learning rate | pilot grid (e.g., 3e-4 / 6e-4 / 1e-3) | ❓ OPEN |
| Schedule | cosine + 1–2% warmup (candidate) | 💡 AI SUGGESTION |
| Batch size (effective) | 0.25–0.5M tokens (candidate) | ❓ OPEN |
| Weight decay | 0.1 (candidate) | 💡 AI SUGGESTION |
| Gradient clip | 1.0 (candidate) | 💡 AI SUGGESTION |
| Seeds per condition | 1–3 (candidate) | ❓ OPEN (Q-36) |

## 6. Illustration only — do not adopt

With `V = 32,000`, `d = 512`, `L = 6`, `f = 4d`, tied embeddings → roughly 35M params. With `d = 768`, `L = 13` → roughly 117M params. These are arithmetic demonstrations, **not** decisions. The real configuration must be chosen to hit the targets, then verified by instantiating and counting parameters.

## 7. What must happen before training

1. Fill every slot (architecture, tokenizer, optimization, seeds).
2. Instantiate the model and count actual parameters.
3. Pass correctness tests T1–T5 (see `04-experimental-design.md` §7).
4. Pass a 100-step 8K memory/throughput check on the RTX 3060.
5. Freeze the config, hash it, record the hash in the decision log and run registry.
