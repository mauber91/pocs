# Journal Entry #018 — Phase 7b (`E8b`): Roadmap Audit (`v2.5`/`v3`) & Standard-ONNX Block-32 INT4 Embedding Compression for `UltraBERT-150M` (`227.29 MB → 103.54 MB`)

| Field | Value |
| --- | --- |
| **Entry ID** | `018` |
| **Date** | `2026-12-31` / `2027-01-01T01:02Z` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 7b — `E8b` Embedding Compression & `v2.5`/`v3` Protocol Revision (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (`E8b` PASSED — All Gates Crushed; Sealed Test Frozen)** — Audited and reordered the side-thread `v2.5`/`v3` roadmap (commits `6ace4d6`, `88e2f1e`): demoted input-side hashed Engram (`RQ6`/`H4`) to an optional negative-control ablation in favor of **zero-byte synonym-paraphrase augmentation** (`E8c`), replaced redundant causal fine-tuning from scratch with **zero-shot modern `0.6B–2B` causal baselines** (`E9b`), and sequenced work by ROI (`E8b → E9a/E9b → E8a/E8c → E8d`, keeping `E10` as a deployment playbook). On **`E8b`**, diagnosed that `p3a_encoder_w4a32.onnx` (`216.71 MB` encoder / `227.29 MB` total bundle) contained **one untouched `144.00 MB` FP32 `Gather` initializer** (`encoder.backbone.embed_tokens.weight`, `[49152, 768]`), while every quantized 4-bit `MatMulNBits` tensor was `≤ 0.375 MB`. Across a controlled 3-way **100% standard-ONNX-op** ablation (keeping all SwiGLU activations strictly FP32), **Block-32 packed symmetric INT4 (`onnx_w4a32_emb_int4_cpu`)** shrank the full bundle to **`103.54 MB`** (`enc=92.96 MB`, **`6.1×`** smaller than FP32 `629.95 MB`, **`2.2×`** smaller than base `W4A32` `227.29 MB`, **`163×`** smaller than `26.4B` `Inkling-2-Mini`) while achieving **`100.0%`** `val_iid`, **`79.67%`** `val_unseen_schema` (`+0.34 pp` vs. base `W4A32`), **`78.90%`** Official Spider Dev Greedy EX (`0.00 pp` vs. `W4A32`, `-0.17 pp` vs. FP32; **`99.94 ms` p50**), and **`64.04%`** Official Spider-Syn Greedy EX (**`+1.23 pp`** vs. base `W4A32`; **`96.23 ms` p50 / `215.22 ms` p95**), outperforming per-row symmetric INT8 (`119.48 MB` / `78.39%` Dev / `62.46%` Syn). **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) (`H10` Modern Encoders & `W4A32` Rescue) · [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) (`H9` `16,350` Schemas & `MBR+NE`) · [`014`](014-final-sealed-test-capstone-evaluation.md) (Final Sealed-Test Capstone, untouched) · Commits `6ace4d6` (`RQ6`/`H4` Engram future work note), `88e2f1e` (`v2.5`/`v3` protocol & integration guide) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core scripts & updated docs** | [`../scripts/compress_ultrabert_embeddings.py`](../scripts/compress_ultrabert_embeddings.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../README.md`](../README.md) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../INTEGRATION_GUIDE.md`](../INTEGRATION_GUIDE.md) · [`../research.json`](../research.json) |
| **Result JSON, ONNX & chart artifacts** | [`../data/results/h10_ultrabert150m_onnx_report.json`](../data/results/h10_ultrabert150m_onnx_report.json) · [`../results/charts/12_h10_modern_encoders_frontier.png`](../results/charts/12_h10_modern_encoders_frontier.png) (`663,082` B) · `checkpoints/onnx_h10_ultrabert150m/p3a_encoder_w4a32.onnx` (`227,239,104` B) · `p3a_encoder_w4a32_emb_fp16.onnx` (`151,740,114` B) · `p3a_encoder_w4a32_emb_int8.onnx` (`114,188,243` B) · **`p3a_encoder_w4a32_emb_int4.onnx` (`97,477,884` B)** |

---

## Abstract

Following Phase 7 (`H10`, Entry [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md)), we performed two tightly coupled milestones: **(1)** a critical audit and ROI-based revision of the side-thread `v2.5`/`v3` roadmap (commits `6ace4d6` and `88e2f1e`), and **(2)** Experiment **`E8b`**, compressing `M4_UltraBERT_150M_GRPO`'s untouched `144.00 MB` FP32 `Gather` token embedding table inside `p3a_encoder_w4a32.onnx` using **100% standard ONNX ops** while keeping all SwiGLU activations strictly FP32. Among three controlled variants (`FP16`, `Per-Row INT8`, and `Block-32 INT4`), **`onnx_w4a32_emb_int4_cpu`** crushed every `E8b` gate (`≤ 125 MB` target): it shrank the complete pure-CPU bundle (including decoder, `FP16` pointer heads, and `3.36 MB` tokenizer) from **`227.29 MB → 103.54 MB`** (**`6.1×`** smaller than FP32 `629.95 MB`) while retaining **`78.90%` Official Spider Dev Greedy EX** (`0.00 pp` vs. base `W4A32`, `-0.17 pp` vs. FP32; `99.94 ms` p50), improving **`val_unseen_schema` to `79.67%` (`+0.34 pp`)**, and lifting **Official Spider-Syn Greedy EX to `64.04%` (`+1.23 pp` vs. base `W4A32`, `96.23 ms` p50)**. Notably, Block-32 INT4 outperformed Per-Row INT8 (`78.39%` Dev / `62.46%` Syn) despite a larger raw L1 tensor diff (`0.0155` vs. `0.0011`) because 24 independent per-block scales isolate outlier hidden dimensions rather than letting a single channel starve all 768 dimensions.

---

## 1. Research Context, Roadmap Audit & Hypotheses

### 1.1 Part 1 — Audit & Revision of the `v2.5` / `v3` Protocol (Commits `6ace4d6` & `88e2f1e`)
Before executing `E8b`, we audited two side-thread commits added after Entry [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md):
- **`6ace4d6`** (`2026-12-31 17:03:15 -0600`): *Document input-side Engram n-gram future work (`RQ6`/`H4`) in `v2/REPORT.md`*.
- **`88e2f1e`** (`2026-12-31 18:42:24 -0600`): *Add developer integration guide, 2-track model family proposition, and `v2.5`/`v3` experimental protocol* (`EXPERIMENTS.md`, `INTEGRATION_GUIDE.md`, `README.md`, `v2/REPORT.md`).

We identified three structural weaknesses in the draft roadmap and revised [`EXPERIMENTS.md`](../EXPERIMENTS.md), [`README.md`](../README.md), and [`v2/REPORT.md`](../v2/REPORT.md) accordingly:

1. **Demoted input-side hashed Engram (`RQ6`/`H4`) → Replaced `E8c` with Zero-Byte Synonym-Paraphrase Augmentation:**
   - Static hashed 2-gram/3-gram input tables only memorize *seen* surface phrases and therefore cannot generalize to truly unseen Spider-Syn synonyms (e.g., `"singers" → "vocalists"`), while bloating a `21.39 MB` browser bundle by `~10–30+ MB` of sparse weights.
   - Engram (`RQ6`/`H4`) is demoted to an optional low-priority negative-control ablation, and **output-side** SQL n-gram tables remain explicitly rejected as redundant with our 54-token Pointer-IR + EBNF grammar mask (`100%` syntax validity, `100%` `H3`, `92.11%` Beam-8 Oracle; only revisit SQL-keyword n-grams as a speculative draft cache for raw-SQL `T5Gemma 2`).
   - New **`E8c`**: generate schema-grounded synonym paraphrases across Spider Train + BIRD Train + Gretel (our `18,693` external `H9` rows currently have *zero* synonym augmentation), targeting `≥ +3.0 pp` Official Spider-Syn EX and `≥ +5.0 pp` `val_unseen_paraphrase` at **`0 MB` extra model size**.
2. **Replaced redundant `E9b` causal LLM fine-tuning from scratch → Zero-Shot / Few-Shot Modern `0.6B–2B` Causal Baselines:**
   - Fine-tuning a causal LLM from scratch before measuring modern 2025/2026 open models wastes GPU hours.
   - Revised **`E9b`** benchmarks off-the-shelf models verified ungated on Hugging Face (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3-0.6B/1.7B`, `google/gemma-4-E2B-it`, `LiquidAI/LFM2-1.2B`) on the exact same Spider Dev / Spider-Syn splits. Only pursue causal fine-tuning if `E9a` (`T5Gemma 2`) fails to beat Track A or if an `Ollama`/`llama.cpp` drop-in proves necessary.
   - Meanwhile, the session's HF hub check confirmed `google/t5gemma-2-270m-270m` and `google/t5gemma-s-s-prefixlm` are `gated=manual` on Hugging Face (`HF logged in: False` locally), requiring user license acceptance and `hf auth login` before running `E9a`.
3. **Reordered execution priority strictly by ROI and architectural dependency:**
   - **`1. E8b`** *(Track A, ~15 min)*: Compress `UltraBERT-150M` `144 MB` FP32 `Gather` embedding table → verify `≤ 125 MB` gate.
   - **`2. E9a / E9b`** *(Track B)*: Run `T5Gemma 2` (`E9a`, once HF gated access is granted) + ungated modern zero-shot causal baselines (`E9b`) to test the `85%+` unseen-DB EX & Tier-2 SQL ceiling.
   - **`3. E8a / E8c`** *(Track A, optional `0 MB` push)*: Cross-architecture soft-logit KD (`UltraBERT → 21.39 MB P3a_H9`) and zero-byte synonym-paraphrase augmentation.
   - **`4. E8d`** *(Product — deferred)*: Thin Python/JS SDK + Stage-1 Schema Pruner (`BM25` + tiny embeddings + 1-hop FK expansion + glossary aliases + Postgres/MySQL emitters), deferred until after `E9a` settles Track A vs. Track B so we do not package twice.
   - **Deployment Playbook (not an active research gate):** `E10` (Shared Domain LoRA / GRPO) remains documented in [`INTEGRATION_GUIDE.md §4`](../INTEGRATION_GUIDE.md#4-when-should-someone-use-a-small-lora-or-short-grpo-fine-tune) for concrete enterprise DBs providing `≥200–2,000` verified `(question, SQL)` logs.

### 1.2 Part 2 — Root Diagnosis & Hypothesis for Experiment `E8b`
Entry [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) noted that `M4_UltraBERT_150M_GRPO` `W4A32` stayed at `227.29 MB` (`enc=216.71 MB`) because ORT's `MatMulNBitsQuantizer` compresses only `MatMul` weights. Direct initializer inspection of `p3a_encoder_w4a32.onnx` (`227,239,104` B) confirmed the bottleneck:

- **Top-1 initializer:** `encoder.backbone.embed_tokens.weight` — shape `[49152, 768]`, `FLOAT` (FP32, `data_type=1`), **`144.00 MiB`** (`150,994,944` B), consumed by a single ONNX node: `('node_embedding', 'Gather')`.
- **Top-2 through Top-5 initializers:** `val_151_Q4` (`[1024, 24, 16]`, `UINT8`, `0.375 MiB`), `val_153_Q4` (`0.375 MiB`), `val_154_Q4` (`[768, 32, 16]`, `0.375 MiB`), `val_231_Q4` (`0.375 MiB`) — **every quantized 4-bit `MatMulNBits` tensor is `≤ 0.375 MB`**.

**Hypothesis (`E8b`):** Compressing that single FP32 `Gather` table (`144.00 MB`) using **100% standard ONNX ops** while leaving all Transformer/SwiGLU layers and activations untouched (`W4A32`) will shrink the complete pure-CPU bundle below **`125 MB`** with `≤ 0.5 pp` Spider Dev EX loss and negligible CPU latency overhead (`< +10 ms` p50).

**Strict hygiene:** Zero Spider Dev peeking; `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23.5880563Z`) remained permanently untouched.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Runtime
- **OS / Runtime:** Windows · Pure CPU (`ONNX Runtime CPUExecutionProvider`, `intra_op_num_threads=4`, `ORT_ENABLE_ALL`, zero PyTorch at inference time)
- **Versions (verified via `.venv`):** Python `3.13.13` · ONNX `1.24.0` · ONNX Runtime `1.32.0` · SQLite `3.50.4`
- **Parity Probe Seed:** `np.random.default_rng(42)` on dynamic input shape `(1, 37)` (`input_ids`, `rel_ids`, `attention_mask`), comparing encoder outputs directly against `p3a_encoder_w4a32.onnx`.
- **Fixed Non-Encoder Bundle Components:** `p3a_decoder_w4a32.onnx` (`4.60 MB`) + `p3a_heads_fp16.npz` (`2.62 MB`) + `tokenizer/` (`3.36 MB`) = **`10.58 MB`**.

### 2.2 Three-Way Controlled Standard-ONNX Embedding Compression Ablation
Implemented in [`../scripts/compress_ultrabert_embeddings.py`](../scripts/compress_ultrabert_embeddings.py). All three variants replace only `encoder.backbone.embed_tokens.weight` and `node_embedding`, preserving the exact `W4A32` `MatMulNBits` graph and FP32 SwiGLU activations:

1. **`onnx_w4a32_emb_fp16_cpu` (`FP16 Gather`):**
   - Stores `encoder.backbone.embed_tokens.weight_fp16` (`float16`, `[49152, 768]` = `72.00 MB`).
   - Graph rewrite: `Gather(fp16) → Cast(FLOAT)`.
2. **`onnx_w4a32_emb_int8_cpu` (`Per-Row Symmetric INT8 Gather`):**
   - For each token row $v \in [0, 49152)$: $s_v = \max(\max_h |E_{v,h}| / 127.0,\ 10^{-8})$ (`float32`, `[49152, 1]` = `0.19 MB`), $Q_{v,h} = \text{clip}(\text{round}(E_{v,h} / s_v), -127, 127)$ (`int8`, `[49152, 768]` = `36.00 MB`).
   - Graph rewrite: `Gather(int8) → Cast(FLOAT)` and `Gather(row_scale)` → `Mul`.
3. **`onnx_w4a32_emb_int4_cpu` (`Block-32 Packed Symmetric INT4 Gather`):**
   - Reshapes `[49152, 768]` into `[49152, 24, 32]` (`n_blocks = 24`, `block_size = 32`).
   - Computes per-block scales $s_{v,b} = \text{fp16}(\max(\max_j |E_{v,b,j}| / 7.0,\ 10^{-8}))$ (`float16`, `[49152, 24]` = **`2.25 MB`**), quantizes using the rounded FP16 scale to match runtime dequantization (`q_signed ∈ [-7..7]`, offset `+8 → q_u4 ∈ [1..15]`), and packs two nibbles per byte (`lo | (hi << 4)`): `uint8` **`[49152, 24, 16]`** = **`18.00 MB`**.
   - **Total embedding footprint:** **`20.25 MB`** (**`7.1×`** smaller than `144.00 MB` FP32, saving **`123.75 MB`**!).
   - **Exact 16-node standard-ONNX graph rewrite** (replacing `node_embedding`; verified in saved `.onnx` graph):
     `Gather(pk)` → `Cast(INT32)` → `Div(16)` (`hi`) → `Mul(16)` → `Sub` (`lo = p - hi * 16`) → `Unsqueeze(lo)` / `Unsqueeze(hi)` → `Concat(axis=-1)` → `Reshape([0, 0, 24, 32])` → `Cast(FLOAT)` → `Sub(8.0)` → `Gather(sc_f16)` → `Cast(FLOAT)` → `Unsqueeze(axis=-1)` → `Mul` → `Reshape([0, 0, 768])`.
   - Zero custom ops introduced; the saved `.onnx` op set uses only standard ONNX operators plus the existing `MatMulNBits` already present in `p3a_encoder_w4a32.onnx` (`Abs`, `Add`, `And`, `Cast`, `Concat`, `Cos`, `Div`, `Equal`, `Erf`, `Expand`, `Gather`, `GatherND`, `GreaterOrEqual`, `LayerNormalization`, `LessOrEqual`, `MatMul`, `MatMulNBits`, `Max`, `Mul`, `Neg`, `Pow`, `Range`, `Reciprocal`, `ReduceMean`, `Reshape`, `Shape`, `Sigmoid`, `Sin`, `Slice`, `Softmax`, `Sqrt`, `Squeeze`, `Sub`, `Transpose`, `Unsqueeze`, `Where`).

### 2.3 Files Created / Modified in This Milestone
- **Created:** [`../scripts/compress_ultrabert_embeddings.py`](../scripts/compress_ultrabert_embeddings.py), `checkpoints/onnx_h10_ultrabert150m/p3a_encoder_w4a32_emb_{fp16,int8,int4}.onnx`
- **Updated:** [`../data/results/h10_ultrabert150m_onnx_report.json`](../data/results/h10_ultrabert150m_onnx_report.json), [`../scripts/generate_charts.py`](../scripts/generate_charts.py), [`../results/charts/12_h10_modern_encoders_frontier.png`](../results/charts/12_h10_modern_encoders_frontier.png) (`663,082` B), [`../EXPERIMENTS.md`](../EXPERIMENTS.md), [`../README.md`](../README.md), [`../v2/REPORT.md`](../v2/REPORT.md), [`../INTEGRATION_GUIDE.md`](../INTEGRATION_GUIDE.md), [`../research.json`](../research.json)

---

## 3. Verification & Results

### 3.1 Pure-CPU ONNX Ablation vs. `FP32` & Base `W4A32` (`M4_UltraBERT_150M_GRPO`)
All metrics read verbatim from [`../data/results/h10_ultrabert150m_onnx_report.json`](../data/results/h10_ultrabert150m_onnx_report.json) (`CPUExecutionProvider`, `4` threads, Greedy decoding; Spider/Syn evaluated with `abstain_threshold=1.01` matching `export_p3a_onnx.py` protocol):

| Variant | Bundle MB (incl. Tok) | Enc MB | On-Disk Enc Bytes | Tensor Diff vs. `W4A32` (max / mean) | `val_iid` (`p50 ms`) | `val_unseen_schema` (`p50 ms`) | Spider Dev EX Raw / IR (`comp%`, `p50 / p95 ms`) | Spider-Syn EX Raw / IR (`comp%`, `p50 / p95 ms`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `onnx_fp32_cpu` *(ref)* | `629.95` | `593.94` | — | — | `100.0%` (`80.11`) | `79.00%` (`83.62`) | `79.07%` / `80.10%` (`97.43%`, `92.19 / 174.00`) | `64.56%` / `64.74%` (`95.09%`, `89.36 / 186.83`) |
| `onnx_w4a32_cpu` *(base)* | `227.29` | `216.71` | `227,239,104` | `0 / 0` | `100.0%` (`79.67`) | `79.33%` (`86.80`) | `78.90%` / `79.93%` (`97.08%`, `94.31 / 190.40`) | `62.81%` / `63.16%` (`95.26%`, `94.04 / 190.44`) |
| `onnx_w4a32_emb_fp16_cpu` | `155.29` | `144.71` | `151,740,114` | `0.000150` / `0.000023` | `100.0%` (`83.14`) | `79.33%` (`88.04`) | `78.90%` / `79.93%` (`97.08%`, `97.33 / 194.83`) | `62.81%` / `63.16%` (`95.26%`, `95.58 / 193.17`) |
| `onnx_w4a32_emb_int8_cpu` | `119.48` | `108.90` | `114,188,243` | `0.006709` / `0.001088` | `100.0%` (`82.77`) | `79.33%` (`87.62`) | `78.39%` / `79.42%` (`97.08%`, `99.49 / 197.90`) | `62.46%` / `62.81%` (`95.26%`, `99.15 / 199.66`) |
| **`onnx_w4a32_emb_int4_cpu`** | **`103.54`** | **`92.96`** | **`97,477,884`** | `0.099873` / `0.015539` | **`100.0%`** (`85.07`) | **`79.67%`** (`89.91`) | **`78.90%` / `79.93%`** (`97.08%`, **`99.94 / 199.65`**) | **`64.04%` / `64.39%`** (`95.44%`, **`96.23 / 215.22`**) |

*(Synthetic `exec_acc_pct` on `val_unseen_schema`: `74.39%` FP32, `74.80%` base `W4A32` / `emb_fp16` / `emb_int8`, **`75.20%`** `emb_int4`. All three compressed variants retained `100.0%` `exec_acc_pct` on `val_iid`. Spider Dev `enc_p50_ms`: `71.04 ms` base `W4A32` → `72.01 ms` `emb_fp16` → `74.27 ms` `emb_int8` → `74.52 ms` `emb_int4`, i.e., only **`+3.48 ms`** encoder unpack overhead!)*

### 3.2 `E8b` Gate Verification & Key Ratios

| Gate / Comparator | Target | Measured (`onnx_w4a32_emb_int4_cpu`) | Verdict |
| --- | :---: | :---: | :---: |
| Total CPU bundle size (incl. tokenizer) | `≤ 125 MB` | **`103.54 MB`** (`-123.75 MB` vs. `W4A32`) | **PASSED (`-21.46 MB` under gate)** |
| Compression vs. FP32 (`629.95 MB`) | — | **`6.1×`** smaller (`629.95 / 103.54 = 6.08×`) | **PASSED** |
| Compression vs. base `W4A32` (`227.29 MB`) | — | **`2.2×`** smaller (`227.29 / 103.54 = 2.20×`) | **PASSED** |
| Compression vs. `Inkling-2-Mini` (`16,845 MB`) | — | **`163×`** smaller (`16,845 / 103.54 = 162.7×`) | **PASSED** |
| Spider Dev Greedy EX vs. `W4A32` (`78.90%`) | `≥ -0.5 pp` | **`78.90%`** (**`0.00 pp`** delta; `-0.17 pp` vs. FP32) | **PASSED** |
| Spider-Syn Greedy EX vs. `W4A32` (`62.81%`) | No collapse | **`64.04%`** (**`+1.23 pp`** vs. `W4A32`, `-0.52 pp` vs. FP32) | **PASSED (gain)** |
| `val_iid` / `val_unseen_schema` | Hold parity | **`100.0%` / `79.67%`** (`+0.34 pp` vs. `W4A32`) | **PASSED (gain)** |
| Pure-CPU latency overhead vs. `W4A32` (`94.31 ms`) | `< +10 ms` p50 | **`99.94 ms` p50** (`+5.63 ms` Dev; `+2.19 ms` Syn; **`107×` faster** than `10,716 ms` `Inkling`) | **PASSED** |

### 3.3 Mechanistic Finding: Why Block-32 INT4 Beat Per-Row INT8
Counter-intuitively, `onnx_w4a32_emb_int4_cpu` (`78.90%` Dev / `64.04%` Syn / `79.67%` Unseen) **beat** `onnx_w4a32_emb_int8_cpu` (`78.39%` Dev / `62.46%` Syn / `79.33%` Unseen) despite having **`14.9×` larger** raw encoder max-abs diff (`0.099873` vs. `0.006709`) and **`14.3×` larger** mean-abs diff (`0.015539` vs. `0.001088`):

- **Per-row INT8 shares 1 dynamic-range scale across all `768` hidden dimensions** of a token embedding vector. Whenever a single outlier dimension in a token row has large magnitude, it forces $s_v$ upward and crushes the effective precision of the remaining `767` dimensions.
- **Block-32 INT4 assigns `24` independent FP16 scales per token** (1 scale per `32` dimensions). Outlier channels are completely isolated inside their own 32-dim block, preserving relative fidelity across the other 23 blocks *while* shrinking the embedding table **`7.1×`** (`144.00 MB → 20.25 MB`).
- On `Spider-Syn`, the `+1.23 pp` bump over base `W4A32` (`62.81% → 64.04%`) and `+0.34 pp` bump on `val_unseen_schema` (`79.33% → 79.67%`) are within normal quantization-jitter magnitude (`n=570–583` → 7 queries = `1.23 pp`), so we treat the Spider-Syn delta conservatively as **parity / modest regularization benefit**, not a claimed architectural boost over FP32 (`64.56%`).

---

## 4. Discussion & Limitations

1. **Greedy CPU vs. Beam-8 PyTorch Precision Distinction (Transparency):** The **`78.90%`** Spider Dev EX and **`64.04%`** Spider-Syn EX numbers were measured **directly on `onnx_w4a32_emb_int4_cpu` (`103.54 MB`, pure-CPU Greedy)**. The headline **`80.62%`** Compile-Verified Beam-8 Spider Dev EX (`470/583`) and **`67.19%`** Spider-Syn Beam-8 EX from Entry [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) were measured in PyTorch FP32; running Beam-8 directly on the `W4A32+Emb4` CPU bundle has not yet been executed and remains an easy verification.
2. **`val_unseen_paraphrase` and cross-schema `xSynth`/`xSpider` not re-run on `emb_int4`:** `compress_ultrabert_embeddings.py` evaluated `val_iid`, `val_unseen_schema`, `spider_dev_tier1`, and `spider_syn_dev_tier1` (matching `quantize_ultrabert_weight_only.py` scope). Full `xSynth`/`xSpider` abstention and `val_unseen_paraphrase` verification should accompany any future release tag.
3. **Minor docstring & doc-drift notes:**
   - The inline comment in `build_emb_int4_block32` (`compress_ultrabert_embeddings.py` line `118`) says `Div/Mod` as shorthand, whereas the actual emitted ONNX graph implements `lo = p - (p // 16) * 16` via `Div`/`Mul`/`Sub`.
   - Two references in [`../INTEGRATION_GUIDE.md`](../INTEGRATION_GUIDE.md) (`lines 154, 276`) still mention `227 MB W4A32` alongside updated `103.5 MB W4A32+Emb4` text (`lines 3, 308`).
4. **Immutable capstone & sealed test:** `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `2026-12-27T04:13:23.5880563Z`) was never opened or modified.
5. **External gated model blocker for `E9a`:** `google/t5gemma-2-270m-270m` and `google/t5gemma-s-s-prefixlm` are `gated=manual` on Hugging Face (`HF logged in: False` locally), blocking `E9a` until manual license acceptance and `hf auth login`.

---

## 5. Next Steps / Open Questions

1. **Immediate — `E9b` Ungated Zero-Shot Modern Causal Baselines:** Run a fast zero-shot / few-shot benchmark on Spider Dev (`n=583` Tier-1 & full `n=1,034`) and Spider-Syn (`n=570`) using ungated 2025/2026 `0.6B–2B` open causal models (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3-0.6B/1.7B`, `google/gemma-4-E2B-it`, `LiquidAI/LFM2-1.2B`) to anchor Track B with zero GPU training cost.
2. **`E9a` — `T5Gemma 2` (`google/t5gemma-2-270m-270m`):** Once Google's gated HF license is accepted and `hf auth login` is completed, fine-tune + RLVR `T5Gemma 2` (`DDL + cell hints + English → raw SQL`) to test whether a `~200–350 MB` stock-`transformers` encoder-decoder breaks **`85%+`** unseen-DB EX and unlocks Tier-2 SQL (`LEFT JOIN`, subqueries, `UNION`/`INTERSECT`/`EXCEPT`, window functions).
3. **Optional `W4A32+Emb4` Beam-8 & Safety Check:** Run Compile-Verified Beam-8 + `xSynth`/`xSpider` + `val_unseen_paraphrase` directly on `p3a_encoder_w4a32_emb_int4.onnx` (`103.54 MB`) to confirm `~80.4%–80.6%` CPU Beam-8 EX and `0` false-confident safety regressions before SDK packaging (`E8d`).
4. **Track A `0 MB` Push (`E8a` / `E8c`):** If Track A remains the primary browser/edge line after `E9a`, run `E8a` (soft-logit KD from `M4_UltraBERT_150M_GRPO` → `21.39 MB P3a_H9`) and `E8c` (zero-byte synonym-paraphrase augmentation across Spider + BIRD + Gretel).
5. **Cleanup (deferred with next docs pass):** Sync the two remaining `227 MB W4A32` references in [`../INTEGRATION_GUIDE.md`](../INTEGRATION_GUIDE.md#L154) and [`#L276`](../INTEGRATION_GUIDE.md#L276) to `103.54 MB W4A32+Emb4`, and verify `python3 .github/build-index.py > /tmp/index.json` once chart/manifest changes are staged.
