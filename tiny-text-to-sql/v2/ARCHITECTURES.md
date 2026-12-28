# Architecture Blueprints & Parameter-Budget Math (5M–300M)

**Version:** v2.0 (draft spec) · **Date:** 2026-12-26  
**Parent:** [Version 2 overview](README.md) · [IR & compiler spec](IR_SPEC.md)

This document pins down exact parameter accounting (no omitted embeddings, norms, or heads), candidate model architectures across the **5M → 60M** core ladder (plus **100M / 300M** controls), pretrained-encoder hybrids, and fixed-disk-budget deployment tradeoffs for the **~30 MB** browser target.

---

## 1. Exact Parameter Accounting Formulas

Per [EXPERIMENTS.md](../EXPERIMENTS.md), **total parameters** include token embeddings, projection matrices, relation biases, transformer layers, LayerNorms, and all output/pointer heads.

### 1.1 Input Embedding Cost (Standard vs. Factorized)
- **Standard:** $\text{Params}_{\text{emb}} = V \cdot d$
- **Factorized (ALBERT-style):** $\text{Params}_{\text{emb}} = V \cdot E + E \cdot d$ where $E \ll d$.

**Why this matters at 5M–15M (the Embedding Budget Trap):**
A naive 5M-scale encoder-decoder (`d=192, d_ff=768, L_enc=6, L_dec=3`) with a standard 32,768-token vocabulary actually has **10.93M parameters**, of which **6.29M (57.5%)** sit in the embedding table alone. Factorizing with $V = 8192, E = 96$ drops embedding cost to **0.80M (16.1%)**, restoring compute depth inside a true **5.00M** total budget.

### 1.2 Schema-Aware Transformer Encoder (with RAT-SQL Relation Biases)
Each encoder layer uses multi-head self-attention with relative schema-graph biases (key and value relation embeddings per head, $d_h = d / n_{\text{heads}}$, across $R = 32$ discrete relation types: table-owns-column, PK/FK forward/reverse, same-table, question-column exact/partial match, question-table exact/partial match, etc.):

$$\text{Params}_{\text{enc\_layer}} = \underbrace{4d^2 + 4d}_{\text{MHA } Q,K,V,O} + \underbrace{2 d \cdot d_{\text{ff}} + d + d_{\text{ff}}}_{\text{GELU FFN}} + \underbrace{4d}_{\text{2 LayerNorms}}$$

$$\text{Params}_{\text{RAT}} = 2 \cdot R \cdot d_h \cdot L_{\text{enc}} \quad (\text{typically } < 0.05\text{M — nearly free!})$$

### 1.3 Pointer-IR Transformer Decoder & Output Heads
Each decoder layer adds cross-attention over the encoded `[question + schema]` memory:

$$\text{Params}_{\text{dec\_layer}} = \underbrace{2(4d^2 + 4d)}_{\text{Self-Attn + Cross-Attn}} + \underbrace{2 d \cdot d_{\text{ff}} + d + d_{\text{ff}}}_{\text{GELU FFN}} + \underbrace{6d}_{\text{3 LayerNorms}}$$

Because Pointer-IR never generates English or SQL subwords from vocabulary $V$, its decoder vocabulary is tiny ($|V_{\text{IR}}| = 64$) plus three lightweight pointer/span projection heads:
- Fixed IR vocab embedding + classifier: $2 \cdot |V_{\text{IR}}| \cdot d$
- Schema pointer head (`PTR_TABLE` / `PTR_COL` bilinear query-key projection): $2 d^2$
- Literal span extractor (`Q_START`, `Q_END` query-key projections over question tokens): $2 d^2$
- Final norms: $4d$

$$\text{Params}_{\text{heads}} = 2 \cdot 64 \cdot d + 4 d^2 + 4d$$

---

## 2. Architecture Family A — From-Scratch Schema-Aware Encoder-Decoder (Primary Scaling Ladder)

All configurations below use exact formulas from Section 1 (`R=32`, `|V_IR|=64`, GELU FFN with $d_{\text{ff}} = 4d$, encoder deeper than decoder because schema grounding is encoder-heavy while Pointer-IR outputs are short — typically 8–20 tokens).

| Config ID | Target | Vocab $V$ | Emb $E$ | $d$ | $d_{\text{ff}}$ | Heads | $L_{\text{enc}}$ / $L_{\text{dec}}$ | Emb (M / %) | Enc (M) | Dec (M) | Heads (M) | **Total Params** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| *Naive-32k (anti-pattern)* | *~5M* | *32,768* | *192* | *192* | *768* | *4* | *6 / 3* | *6.29 (57.5%)* | *2.69* | *1.78* | *0.17* | ***10.93M*** |
| **EncDec-5M** | 5M | 8,192 | 96 | 192 | 768 | 4 | 5 / 3 | 0.80 (16.1%) | 2.24 | 1.78 | 0.17 | **5.00M** |
| **EncDec-10M** | 10M | 12,288 | 128 | 256 | 1,024 | 4 | 6 / 3 | 1.61 (16.3%) | 4.76 | 3.16 | 0.30 | **9.83M** |
| **EncDec-30M** | 30M | 16,384 | 192 | 384 | 1,536 | 6 | 8 / 5 | 3.22 (10.8%) | 14.23 | 11.83 | 0.64 | **29.92M** |
| **EncDec-60M** | 60M | 24,576 | 256 | 512 | 2,048 | 8 | 9 / 6 | 6.42 (10.5%) | 28.41 | 25.22 | 1.12 | **61.17M** |
| **EncDec-100M** *(ctrl)* | 100M | 32,768 | 512 | 512 | 2,048 | 8 | 13 / 10 | 16.78 (16.6%) | 41.03 | 42.04 | 1.12 | **100.97M** |
| **EncDec-300M** *(ctrl)* | 300M | 32,768 | 768 | 768 | 3,072 | 12 | 18 / 15 | 25.17 (8.5%) | 127.66 | 141.78 | 2.46 | **297.06M** |

**Key observation:** Keeping embedding overhead at 10–16% across the entire ladder ensures that moving from 5M → 10M → 30M → 60M scales *reasoning capacity* smoothly rather than scaling vocabulary lookup tables.

---

## 3. Architecture Family B — Pretrained-Encoder Hybrids (Lexical-Grounding Frontier)

To test **H5**, pair an off-the-shelf tiny pretrained English encoder (frozen or low-LR fine-tuned, optionally augmented with lightweight RAT-SQL relation bias adapters in the top 2–4 layers) with a freshly initialized 3–4 layer Pointer-IR decoder.

| Hybrid Config | Pretrained Encoder (Total Params incl. Emb) | Added Pointer Decoder | **Total Params** | Notes / Caveats |
| --- | --- | --- | ---: | --- |
| **Hybrid-17M** | `ELECTRA-small` (13.5M: $V=30.5\text{k}, E=128, d=256, L=12$) | 3L PtrDec ($d=256$) = 3.46M | **16.96M** | Already uses factorized embeddings natively! Strongest sub-20M pretrained candidate. |
| **Hybrid-27M** | `MiniLM-L6-v2` (22.7M: $V=30.5\text{k}, d=384, L=6$) | Proj + 4L PtrDec ($d=256$) = 4.61M | **27.31M** | Very fast 6-layer encoder; narrow decoder saves RAM & decode latency. |
| **Hybrid-30M** | `MiniLM-L6-v2` (22.7M: $V=30.5\text{k}, d=384, L=6$) | 3L PtrDec ($d=384$) = 7.74M | **30.44M** | Matched total budget to **EncDec-30M** (29.92M) for the pilot A/B test. |
| **Hybrid-44M** | `MiniLM-L12-v2` (33.4M: $V=30.5\text{k}, d=384, L=12$) | 4L PtrDec ($d=384$) = 10.11M | **43.51M** | Deeper lexical encoder; still fits ~30 MB at INT4/mixed precision. |

> [!WARNING]
> **Hidden vocabulary trap in pretrained models:** Checkpoints like `DeBERTa-v3-xsmall` are commonly advertised as "22M parameters", but that counts only the backbone — its 128k SentencePiece vocabulary adds **49M embedding parameters** (~71M total). Similarly, small Qwen/Gemma checkpoints carry 100M–250M parameters in their embeddings alone. Never plot such models at their backbone-only size; either report true total parameters or explicitly evaluate a **vocab-pruned** variant and count the pruned total.

---

## 4. Architecture Family C — Matched Decoder-Only Controls (Direct / Constrained SQL)

To test **H2** (encoder-decoder + Pointer-IR vs. decoder-only transformer generating SQL text with/without CFG constraints) at matched total parameter counts using modern SwiGLU + RMSNorm + weight-tied factorized embeddings:

| Config ID | Vocab $V$ | Emb $E$ | $d$ | $d_{\text{ff}}$ (SwiGLU) | Layers $L$ | Emb (M / %) | Transformer (M) | **Total Params** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DecOnly-5M** | 8,192 | 96 | 192 | 512 | 9 | 0.80 (16.8%) | 3.98 | **4.79M** |
| **DecOnly-10M** | 12,288 | 128 | 256 | 768 | 10 | 1.61 (15.8%) | 8.52 | **10.13M** |
| **DecOnly-30M** | 16,384 | 192 | 384 | 1,024 | 15 | 3.22 (10.8%) | 26.55 | **29.77M** |
| **DecOnly-60M** | 24,576 | 256 | 512 | 1,376 | 17 | 6.42 (10.7%) | 53.77 | **60.20M** |

*(Note: For a Tier-1-only non-autoregressive ceiling/floor check, also include a **Slot-Filling / Sketch Head** baseline (~14–24M) using `ELECTRA-small` or `MiniLM-L6` + linear slot heads for fixed SQL sketches, mirroring SQLNet/HydraNet.)*

---

## 5. Fixed-Disk-Budget Deployment Matrix (~30 MB Browser Target)

Parameter count alone does not determine browser feasibility. The deployment Pareto study holds **total artifact download size** near ~30 MB (weights + tokenizer JSON/vocab + ONNX graph metadata, excluding shared browser WASM/WebGPU runtime) and compares precision vs. capacity:

| Candidate | Total Params | Precision | Est. Weights | Est. Tokenizer & Meta | **Est. Download** | Quantization Risk |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **EncDec-10M** | 9.83M | FP16 | 19.7 MB | ~0.5 MB | **~20.2 MB** | None (reference precision) |
| **Hybrid-17M** (`ELECTRA-small`) | 16.96M | INT8 | 17.0 MB | ~0.7 MB | **~17.7 MB** | Low (INT8 typically <0.5% drop) |
| **EncDec-30M** / **Hybrid-30M** | ~30.0M | INT8 (W8A8/W8A16) | ~30.0 MB | ~0.7 MB | **~30.7 MB** | Low–Moderate (sweet spot to test first) |
| **Hybrid-44M** (`MiniLM-L12`) | 43.51M | Mixed (Emb INT8, MatMul INT4) | ~26.5 MB | ~0.7 MB | **~27.2 MB** | Moderate–High (watch pointer/operator drift) |
| **EncDec-60M** | 61.17M | INT4 (Q4, ~0.55 B/param) | ~33.6 MB | ~0.9 MB | **~34.5 MB** | High (tiny-model INT4 cliff risk) |

### Why Pointer-IR helps browser latency disproportionately
For a schema of 8 tables / 60 columns (~250 encoder tokens):
- **Prefill (encoder pass):** runs **once** per query (and can even be partially cached per static schema if cross-attention is decoupled, though full joint encoding with RAT-SQL takes only a few milliseconds at 17M–30M on WebGPU/WASM).
- **Decode steps:** Pointer-IR emits **8–20 tokens** vs. **35–90 subword tokens** for raw SQL or JSON IR — cutting autoregressive decode latency by **~3–5×** and avoiding large-vocabulary softmax bottlenecks (`|V_IR| + M + N <= 200` vs. `|V| = 16k–32k`).
