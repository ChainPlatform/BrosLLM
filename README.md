# BrosLLM

**BrosLLM** is a small Vietnamese–English language model trained **from
scratch** — no fine-tuning, no distillation from existing models. The goal
is a lightweight model that runs well on low-spec machines without a GPU,
with a focus on Vietnamese, finance, and technology.

> **Current status (2026-12-15):** the pipeline-verification model
> **moe-tiny** (62.7M total / 24.9M active parameters) has completed
> 20,000 training steps and is published on Hugging Face:
> [santran686/BrosLLM](https://huggingface.co/santran686/BrosLLM).
> The main model, **moe-1b** (~1.13B total / ~304M active parameters),
> has its training data ready (4.75B tokens) and is waiting for enough
> GPU time to pretrain (an estimated 150–170 GPU-hours).
> This repository currently contains documentation only; model weights
> live on Hugging Face.

## Why BrosLLM

Large models cannot run on the machines most people actually have, and
small models usually cannot do hard work. BrosLLM attacks both sides:

- **Mixture of Experts (MoE)** separates capacity from compute. The main
  model holds the knowledge of ~1.13B parameters but activates only
  ~304M per token, so it trains and runs at roughly the cost of a 300M
  dense model. On CPU, speed follows active parameters and memory follows
  total parameters after quantization (Q4 ≈ 616 MB, Q8 ≈ 1.16 GB for
  moe-1b) — a machine with 4–8 GB RAM and no GPU is enough.
- **Hard work comes from the system, not from memorization.** The model
  understands requests, plans, calls tools, and explains results. Exact
  calculation is done by tools (calculator, Python, a financial-statement
  engine), current facts come from retrieval, and answers are checked by
  a verifier before they are shown. Concepts and formulas live in the
  weights; prices, latest financial statements, and interest rates do not.

## Models

| Model | Role | Total params | Active/token | Status |
|---|---|---:|---:|---|
| **moe-1b** | Main model | 1,134.1M | 303.6M | Data ready, pretraining pending |
| moe-tiny | Pipeline verification | 62.7M | 24.9M | Trained 20,000 steps, [published](https://huggingface.co/santran686/BrosLLM) |
| 300m | Dense fallback | 303.4M | 303.4M | Designed |
| 150m-deep | Deep-narrow dense | 149.5M | 149.5M | Designed |
| pilot | Smoke test | 10.4M | 10.4M | Done |

### moe-1b configuration

| Item | Value |
|---|---|
| Architecture | Decoder-only Transformer, Mixtral layout |
| Layers / hidden size | 24 / 1,024 |
| Attention | GQA, 16 Q-heads / 4 KV-heads, RoPE (theta = 10,000) |
| Experts | 10 per layer, top-2 routing, expert FFN 1,408 (SwiGLU) |
| Normalization | RMSNorm pre-norm, no bias, tied embeddings |
| Vocabulary | 32,000 SentencePiece BPE, byte fallback, digit splitting |
| Context | 1,024 tokens in pretraining, extended to 4,096 afterwards |

---

## Published checkpoint: moe-tiny

## Model details

| Item | Value |
|---|---|
| Architecture | Decoder-only Transformer, Mixtral layout (RoPE, SwiGLU, RMSNorm pre-norm, GQA, tied embeddings, no bias) |
| Total parameters | 62.7M |
| Active parameters per token | 24.9M (10 experts per layer, top-2 routing) |
| Layers / hidden size | 8 / 384 |
| Attention heads (Q / KV) | 6 / 2 (head dim 64) |
| Expert FFN size | 512 |
| Vocabulary | 32,000 (SentencePiece BPE, byte fallback, digit splitting) |
| Context length | 1,024 tokens |
| Languages | Vietnamese, English |
| Precision in this repo | fp16 safetensors, single file `model.safetensors` (~150 MB) |
| Training steps | 20,000 (163.84M tokens seen) |
| Best validation loss | 2.4672 recorded in checkpoint (2.7038 at step 15,500) |

The router is computed in fp32, with a Switch-style load-balancing loss
(coefficient 0.01) and router z-loss (0.001) during training. Parameter names
follow the Hugging Face Mixtral convention exactly, and logits were verified
to match `MixtralForCausalLM` on identical weights, so the checkpoint loads
directly with `transformers` and converts to GGUF through the standard
Mixtral path.

## Intended use

- Research and experimentation with small MoE models for Vietnamese.
- A starting point for continued pretraining, fine-tuning, or quantization
  experiments (Q4 would be ~34 MB, Q8 ~64 MB).
- Studying how much Vietnamese/English a ~25M-active-parameter model can
  learn from a heavily filtered corpus.

## Out-of-scope use

- **Not a chatbot or assistant.** There is no instruction tuning (SFT/DPO)
  yet, so it will not reliably answer questions and can state falsehoods
  confidently.
- Not suitable for factual, financial, medical, or legal advice. In the
  BrosLLM design, exact numbers and current facts come from tools and
  retrieval, never from model memory.
- Not a replacement for large models on knowledge-heavy tasks.

## Training data

The model was trained on the BrosLLM v1 corpus: **5,221,710 documents after
filtering, 4.75B training tokens and 56.5M validation tokens** (uint16,
EOS after each document). This checkpoint saw the first 163.84M tokens of
that corpus. Designed domain mix:

| Domain | Share |
|---|---:|
| General knowledge and education (Vietnamese) | 22% |
| General knowledge and education (English) | 18% |
| Finance, economics, accounting, law | 15% |
| Technology | 15% |
| Code | 12% |
| Mathematics | 8% |
| Reasoning and tool use (program-generated) | 10% |

Sources are open-license or public-domain only: Wikipedia (CC BY-SA),
FineWeb / FineWeb-2 / FineWeb-Edu (ODC-By), GSM8K and MATH (MIT),
Stack Exchange (CC BY-SA), SEC EDGAR filings (public), Vietnamese legal
texts (not copyright-protected under Vietnam's IP Law, Article 15),
official technical documentation under each source's license, and
open-source code under each project's license. Synthetic math, finance,
and tool-use traces are program-generated with answers recomputed by code,
so their numbers are exact by construction.

Processing pipeline: multi-source fetch with per-source rate limits →
program-generated synthetic data → quality/domain filtering with a
self-trained fastText classifier (no external model) → PII filtering →
evaluation-set decontamination → exact-hash deduplication → SentencePiece
tokenization → verification of sizes, token ranges, domain ratios, and
decoded samples. Known v1 limitations: OpenStax and arXiv were dropped for
a later round, deduplication is exact-hash only, and the tokenizer was
trained on a small sample.

## Training procedure

- Hand-written training code (PyTorch): AdamW, WSD learning-rate schedule,
  gradient accumulation, atomic checkpoints with full resume state.
- Trained on Kaggle CPU across many sessions of up to ~10 hours each,
  resuming from the latest verified checkpoint every time; completed
  20,000/20,000 steps on 2026-12-15.
- Sequence length 1,024, effective batch 8,192 tokens per step.
- Validation loss is pure language-modeling loss on a fixed held-out set;
  auxiliary MoE losses apply during training only.

## Evaluation

- Validation loss fell steadily to a best recorded **2.4672**
  (perplexity ≈ 11.8); at step 15,500 it was 2.7038 (perplexity ≈ 15).
- For a 24.9M-active-parameter model this corresponds to short, readable
  Vietnamese/English sentences, not usable assistant behavior. That is the
  expected outcome for a pipeline-verification run at this scale.
- Planned evaluation for the main model: per-domain perplexity
  (Vietnamese, English, code, math, finance), VMLU, GSM8K, MBPP, ARC,
  a purpose-built Vietnamese finance question set checked against a
  financial-statement engine, tool-calling success rate, and latency/RAM
  on a reference low-spec machine (4 CPU cores, 4 GB RAM, no GPU).

## How to use

```python
from transformers import AutoModelForCausalLM
import sentencepiece as spm
import torch

model = AutoModelForCausalLM.from_pretrained("santran686/BrosLLM")
sp = spm.SentencePieceProcessor(model_file="tokenizer.model")  # from this repo

prompt = "Thủ đô của Việt Nam là"
ids = torch.tensor([[sp.bos_id()] + sp.encode(prompt, out_type=int)])
out = model.generate(ids, max_new_tokens=32, do_sample=False)
print(sp.decode(out[0].tolist()))
```

The tokenizer is a SentencePiece model (`tokenizer.model`, vocab 32,000,
byte fallback, digits split individually, pad=0, unk=1, bos=2, eos=3).

## Limitations

- Small model, partial training: limited knowledge, weak reasoning,
  repetition and confident errors are expected.
- Base model only — no instruction following, no refusal behavior, no
  safety tuning.
- Context is 1,024 tokens in this checkpoint.
- Current facts (prices, latest financial statements, interest rates) are
  deliberately not memorized; the full BrosLLM system answers those through
  tools and retrieval.

## Project roadmap

1. ✅ Data v1 built (4.75B training tokens) and moe-tiny pipeline verified
   (this checkpoint).
2. Pretrain **moe-1b** (~1.13B total / ~304M active, 24 layers × 1024,
   10 experts top-2) for ~10B training tokens — an estimated 150–170
   GPU-hours.
3. Extend context 1,024 → 4,096.
4. Instruction tuning (including teaching the model to say "I don't know"),
   tool-use protocol, then preference optimization with verifiable rewards.
5. Package for low-spec machines: GGUF Q4/Q8 (~616 MB / ~1.16 GB for
   moe-1b) and MLX, measured on the reference machine above.

## License

Model weights are released for research use; the project has not yet chosen
a formal open-source license for its code. Training data remains under the
licenses of its sources listed above.
