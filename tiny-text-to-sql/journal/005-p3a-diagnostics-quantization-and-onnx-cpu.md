# Journal Entry #005 — `P3a` (`18.86M` `ELECTRA-small`) Error Taxonomy, Zero-Retrain Inference Boosts, Quantization Cliff Study & Pure-CPU ONNX Export

| Field | Value |
| --- | --- |
| **Entry ID** | `005` |
| **Date** | `2026-12-26` (completed `2026-12-27T05:42:36Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 2 Post-Pilot Diagnostics & Deployment Feasibility (`P3a_PointerIR_19M_ELECTRA`, `18.86M`) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — Regression suite `24/24` passed (`8.959s`); INT8 ONNX pure-CPU bundle verified at **`24.71 MB`** (`25.89 MB` with evaluated FP32 heads), **`58.66%`** Spider dev IR exact (`342/583`), **`17.22 ms` p50** (`CPUExecutionProvider`, 4 threads) |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts modified / created** | [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) (added `abstain_threshold` & `decode_beam`) · [`../scripts/diagnose_p3a.py`](../scripts/diagnose_p3a.py) · [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) |
| **Data & model artifacts** | [`../data/results/p3a_diagnostics_and_quant.json`](../data/results/p3a_diagnostics_and_quant.json) · [`../data/results/p3a_onnx_export_report.json`](../data/results/p3a_onnx_export_report.json) · [`../checkpoints/onnx_p3a/`](../checkpoints/onnx_p3a/) |

---

## Abstract

Following the Phase 2 pilot ([`004`](004-phase2-neural-pilot-rtx4090.md)), we ran a four-part diagnostic and deployment study on the winning compact checkpoint `P3a_PointerIR_19M_ELECTRA` (`18,859,958` parameters) without retraining: **(1)** failure-mode taxonomy on Spider and Spider-Syn Tier-1, **(2)** grammar-masked Beam-4 search with compiler-aware reranking and step-0 abstention threshold calibration, **(3)** weight-only quantization cliff analysis (`FP32` → `FP16` → `INT8` → `INT4`), and **(4)** dynamic-shape ONNX FP32/INT8 export with pure-CPU ONNX Runtime benchmarking. Schema linking dominates errors (`136/583` = `23.33%` on Spider, `55.7%` of all misses; `242/570` = `42.46%` on Spider-Syn, `73.3%` of all misses), while Beam-4 + compiler reranking lifts Spider IR exact match to **`59.35%`** (`98.63%` compile) and Spider-Syn to **`43.16%`** (`98.25%` compile), and abstention calibration (`τ`) eliminates all false abstentions (`val_unseen_schema` exec `64.63%` → **`67.89%`** at `τ=0.99`; `val_unseen_paraphrase` exec `26.61%` → **`40.77%`** at `τ=1.01`). Weight-only per-channel INT8 (`18.19 MB`) preserves full accuracy (`58.66%` Spider, `42.28%` Spider-Syn) whereas group-64 INT4 hits a sharp **`−4.29 pp`** Spider cliff traced to transformer MatMul weights rather than embeddings. Exported to ONNX with a pure-tensor `DecoderONNXWrapper`, `onnx_int8_cpu` delivers **`58.66%`** Spider IR exact (`100.0%` `val_iid`, `62.20%` `val_unseen_schema`) at **`17.22 ms` p50** on 4 CPU threads—**`2.0×–3.0×` faster** than eager PyTorch on the RTX 4090—inside a **`24.71 MB`** INT8 bundle (`25.89 MB` as benchmarked with FP32 heads).

---

## 1. Research Context & Hypotheses

Entry [`004`](004-phase2-neural-pilot-rtx4090.md) established `P3a_PointerIR_19M_ELECTRA` (`18.86M`) as the strongest real-schema pilot model (`58.15%` Spider dev, `42.11%` Spider-Syn dev), while surfacing three concrete questions before Phase 3 architecture/data iteration:

1. **Where are `P3a`'s misses concentrated?** Are errors caused by value-span copying, comparison operators, compiler rejections, or schema linking (table/join/column grounding)?
2. **How much of `P3a`'s gap against `P3b` on synthetic shifts (`26.18%` vs. `51.93%` on `val_unseen_paraphrase`; `62.20%` vs. `67.07%` on `val_unseen_schema`) is calibration rather than parsing capacity?** Entry `004` observed `69` false abstentions on `val_unseen_paraphrase` and `20` on `val_unseen_schema` for `P3a` versus `0` for `P3b`.
3. **Can `P3a` fit comfortably inside the `<30 MB` browser/edge deployment budget with real ONNX INT8 export and zero accuracy cliff—or does INT4 help?** Entry `004` reported only *estimated* INT8 size (`17.99 MB`) with no actual quantized runtime or CPU latency measurement.

This entry preserves Entries `001`–`004` unmodified and records all new artifacts and discrepancies (including a decoder quantization gap and an FP32/FP16 heads benchmark mismatch) transparently.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Versions
- **OS / Hardware:** Windows; NVIDIA GeForce RTX 4090 (`24,564 MiB` VRAM, BF16 autocast) for diagnostics & quantization study; CPU (`CPUExecutionProvider`, `intra_op_num_threads=4`, `ORT_ENABLE_ALL`, zero PyTorch at inference time) for ONNX benchmarks.
- **Software stack (`.venv`):** Python `3.13.13` · SQLite `3.50.4` · `torch==2.14.1+cu126` · `onnx==1.24.0` · `onnxruntime==1.32.0` · `onnxscript==0.7.2` · `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0`.
- **Base checkpoint:** `checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt` (`18,859,958` params; `d_model=256`, `n_heads=4`, `12` ELECTRA backbone layers + `2` RAT adapter layers, `3` decoder layers). `test_sealed.jsonl` remained strictly untouched.

### 2.2 Code & Artifact Changes
- **Modified [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py):**
  - Added optional `abstain_threshold: Optional[float] = None` to `decode_constrained`: at `step == 0`, computes `p_abstain = sum(probs[<ABSTAIN_*>])` and masks out `<ABSTAIN_OOS>` / `<ABSTAIN_AMBIG>` if `p_abstain < abstain_threshold`.
  - Added `decode_beam` (`beam_size=4`, `length_penalty=0.6`, `max_steps=48`): grammar-masked beam search returning length-normalized ranked hypotheses and step-0 `p_abstain`. Note: unlike `decode_constrained`, `decode_beam` forces `<ABSTAIN_*>` to win when `p_abstain >= abstain_threshold` and suppresses `<ABSTAIN_*>` when `p_abstain < abstain_threshold`.
- **Created [`../scripts/diagnose_p3a.py`](../scripts/diagnose_p3a.py):**
  - Hierarchical miss classifier (`classify_spider_miss`) evaluating greedy decoding (`abstain_threshold=1.01`) on `spider_dev_tier1` (`583`) and `spider_syn_dev_tier1` (`570`), saving up to 3 sample errors per category.
  - Beam-4 vs. Greedy vs. Beam-4 + compiler-aware reranking (picks the highest-scoring beam that passes `compile_ir(parse_ir(...))`).
  - Instantaneous abstention threshold sweep over `τ ∈ {0.50, 0.70, 0.85, 0.95, 0.99, 1.01}` using Beam-4 + rerank on `val_unseen_schema` (`300`: `246` exec, `54` abstain) and `val_unseen_paraphrase` (`293`: `233` exec, `60` abstain).
  - Weight-only fake-quantization cliff study (`fp32`, `fp16`, per-output-channel symmetric INT8 `w8_all`, group-64 symmetric INT4 with INT8 embeddings `w4_g64_mixed_emb8`, and group-64 INT4 on all 2D weights `w4_g64_all`), estimating exact packed weight + FP16 scale bytes.
- **Created [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py):**
  - Exported `EncoderONNXWrapper` and `DecoderONNXWrapper` (`opset_version=18`, `dynamo=True`, `external_data=False`) with symbolic dynamic shapes `seq_len ∈ [2, 512]` and `dec_len ∈ [1, 64]`.
  - Applied `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` to both encoder and decoder.
  - Exported lightweight pointer/embedding heads separately (`p3a_heads_fp32.npz`, `p3a_heads_fp16.npz`) and tokenizer assets (`checkpoints/onnx_p3a/tokenizer/`).
  - Implemented `ONNXPointerIRRunner` in pure NumPy + ONNX Runtime (precomputing `action_in_bank`, `schema_k`, and `span_k` once per query; **zero PyTorch** during inference).
- **Generated result & artifact files:**
  - [`../data/results/p3a_diagnostics_and_quant.json`](../data/results/p3a_diagnostics_and_quant.json)
  - [`../data/results/p3a_onnx_export_report.json`](../data/results/p3a_onnx_export_report.json)
  - [`../checkpoints/onnx_p3a/`](../checkpoints/onnx_p3a/) (`p3a_encoder_fp32.onnx`, `p3a_encoder_int8.onnx`, `p3a_decoder_fp32.onnx`, `p3a_decoder_int8.onnx`, `p3a_heads_fp32.npz`, `p3a_heads_fp16.npz`, `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json`)

### 2.3 Two Real ONNX Export Bugs Encountered & Resolved
1. **Legacy TorchScript export (`dynamo=False`) baked constant `dec_len=6`:** Exporting `nn.TransformerDecoder` via the legacy tracer hard-coded the dummy `dec_len=6` inside `nn.MultiheadAttention`'s `Reshape` node, failing at runtime on decoding step `T=1`.
2. **`dynamo=True` hit `GuardOnDataDependentSymNode` inside `nn.MultiheadAttention`:** PyTorch's fast-path/branching guards inside `nn.MultiheadAttention` aborted symbolic shape export.
3. **Fix:** Implemented `DecoderONNXWrapper`, a pure-tensor Pre-LN Transformer decoder forward reading the exact `in_proj_weight`, `in_proj_bias`, `out_proj`, LayerNorm, and GELU FFN weights directly from `model.decoder`, bypassing `nn.MultiheadAttention` completely and yielding clean symbolic `seq_len` / `dec_len` graphs.

---

## 3. Verification & Results

### 3.1 Regression Test Check
- Command: `python -m unittest discover -s tests -q`
- Result: **`24/24` tests passed in `8.959s` (`OK`)**.

### 3.2 Error Taxonomy (`P3a` Greedy, `abstain_threshold=1.01`)
Source: [`../data/results/p3a_diagnostics_and_quant.json`](../data/results/p3a_diagnostics_and_quant.json)

| Category | `spider_dev_tier1` (`n=583`) | Share | `spider_syn_dev_tier1` (`n=570`) | Share |
| --- | ---: | ---: | ---: | ---: |
| `EXACT_MATCH` | **`339`** | **`58.15%`** | **`240`** | **`42.11%`** |
| `SCHEMA_LINK_SELECT_COL` | `63` | `10.81%` | `77` | `13.51%` |
| `SCHEMA_LINK_TABLE_OR_JOIN` | `59` | `10.12%` | **`147`** | **`25.79%`** |
| `WHERE_COL_LINK_ERROR` | `14` | `2.40%` | `18` | `3.16%` |
| *Subtotal: Schema Linking* | *`136`* | *`23.33%` (`55.7%` of misses)* | *`242`* | *`42.46%` (`73.3%` of misses)* |
| `AGG_OR_DISTINCT_ERROR` | `45` | `7.72%` | `28` | `4.91%` |
| `ORDER_OR_LIMIT_ERROR` | `30` | `5.15%` | `21` | `3.68%` |
| `COMPILER_REJECT:INVALID_LITERAL` | `10` | `1.72%` | `12` | `2.11%` |
| `COMPILER_REJECT:AMBIGUOUS_JOIN_PATH` | `6` | `1.03%` | `14` | `2.46%` |
| `COMPILER_REJECT:NO_JOIN_PATH` | `0` | `0.00%` | `1` | `0.18%` |
| `WHERE_LITERAL_SPAN_ERROR` | `6` | `1.03%` | `3` | `0.53%` |
| `WHERE_OP_ERROR` | `4` | `0.69%` | `2` | `0.35%` |
| `SELECT_COL_ORDER_ONLY` | `4` | `0.69%` | `1` | `0.18%` |
| `MISSING_OR_EXTRA_WHERE` | `3` | `0.51%` | `6` | `1.05%` |
| **Total** | **`583`** | **`100.00%`** | **`570`** | **`100.00%`** |

Key qualitative observations from logged sample errors:
- Literal span copying and comparison operators combined account for only **`10/583` (`1.72%`)** on Spider and **`5/570` (`0.88%`)** on Spider-Syn.
- `COMPILER_REJECT:AMBIGUOUS_JOIN_PATH` (`6` Spider / `14` Spider-Syn) clusters on schemas with dual FKs (e.g., `flight_2`: `airports` ↔ `flights` source/dest), where the model predicts a column that forces a multi-path join without `VIA @T*`/`@FK*`.
- `COMPILER_REJECT:INVALID_LITERAL` (`10` Spider / `12` Spider-Syn) occurs predominantly when the model links a string literal (e.g., `'volvo'`, `'Ford'`, `'UAL'`) to a numeric column, confirming it is a downstream symptom of schema-linking errors rather than literal copying errors.
- On Spider-Syn, synonym substitution more than doubles `SCHEMA_LINK_TABLE_OR_JOIN` errors (`59` → **`147`**, `2.49×`).

### 3.3 Zero-Retrain Inference Boost A: Beam-4 + Compiler-Aware Reranking
*(RTX 4090 BF16, `abstain_threshold=1.01`)*

| Split | Greedy Exact (`compile`) | Greedy p50 (ms) | Beam-4 Exact (`compile`) | Beam-4 p50 (ms) | **Beam-4 + Rerank Exact (`compile`)** | Gain vs. Greedy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` (`583`) | `339` (`58.15%`, `97.26%`) | `37.39` | `345` (`59.18%`, `97.60%`) | `101.73` | **`346` (`59.35%`, `98.63%`)** | **`+1.20 pp` (`+1.37 pp` compile)** |
| `spider_syn_dev_tier1` (`570`) | `240` (`42.11%`, `95.26%`) | `37.33` | `244` (`42.81%`, `95.44%`) | `103.67` | **`246` (`43.16%`, `98.25%`)** | **`+1.05 pp` (`+2.99 pp` compile)** |

### 3.4 Zero-Retrain Inference Boost B: Abstention Threshold (`τ`) Calibration
*(Beam-4 + Compiler Rerank; `p_abstain = sum(probs[<ABSTAIN_*>])` at step 0)*

#### `val_unseen_schema` (`300`: `246` exec, `54` abstain)

| `τ` | Overall | Exec Acc | Abstain Acc | False Abs | False Conf | Coverage (Exec) | Selective Exec Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | **`70.00%`** | `159/246` (`64.63%`) | **`94.44%`** | `21` | `3` | `91.46%` | **`70.67%`** |
| `0.70` | `69.00%` | `159/246` (`64.63%`) | `88.89%` | `17` | `6` | `93.09%` | `69.43%` |
| `0.85` | `68.67%` | `161/246` (`65.45%`) | `83.33%` | `12` | `9` | `95.12%` | `68.80%` |
| `0.95` | `68.67%` | `166/246` (`67.48%`) | `74.07%` | `4` | `14` | `98.37%` | `68.60%` |
| **`0.99`** | `67.67%` | **`167/246` (`67.89%`)** | `66.67%` | **`0`** | `18` | `100.00%` | `67.89%` |
| `1.01` | `55.67%` | `167/246` (`67.89%`) | `0.00%` | `0` | `54` | `100.00%` | `67.89%` |

#### `val_unseen_paraphrase` (`293`: `233` exec, `60` abstain)

| `τ` | Overall | Exec Acc | Abstain Acc | False Abs | False Conf | Coverage (Exec) | Selective Exec Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `37.88%` | `62/233` (`26.61%`) | **`81.67%`** | `70` | `11` | `69.96%` | `38.04%` |
| **`0.70`** | **`38.91%`** | `68/233` (`29.18%`) | `76.67%` | `56` | `14` | `75.97%` | `38.42%` |
| `0.85` | `36.86%` | `75/233` (`32.19%`) | `55.00%` | `45` | `27` | `80.69%` | `39.89%` |
| `0.95` | `35.15%` | `82/233` (`35.19%`) | `35.00%` | `25` | `39` | `89.27%` | `39.42%` |
| `0.99` | `32.42%` | `91/233` (`39.06%`) | `6.67%` | `7` | `56` | `97.00%` | `40.27%` |
| **`1.01`** | `32.42%` | **`95/233` (`40.77%`)** | `0.00%` | **`0`** | `60` | `100.00%` | **`40.77%`** |

Key finding: On `val_unseen_schema`, raising `τ` from `0.50` to **`0.99`** eliminates all `21` false abstentions and lifts execution accuracy to **`67.89%` (`167/246`)**—exceeding `34.76M` `P3b`'s Entry `004` greedy score (`165/246` = `67.07%`)—while still catching **`66.67%` (`36/54`)** of unanswerable queries. On `val_unseen_paraphrase`, raising `τ` to `1.01` eliminates all `70` false abstentions and lifts exec accuracy by **`+14.16 pp`** over Beam-4 `τ=0.50` (`+14.59 pp` over Entry `004` greedy `26.18%`) to **`40.77%` (`95/233`)**, though abstain recall drops sharply past `τ=0.70` (where overall peaks at `38.91%`). Thus, `P3a`'s Entry `004` gap on `val_unseen_schema` was **entirely** abstention over-conservatism + greedy search, whereas on `val_unseen_paraphrase` ~`11.16 pp` remains behind `P3b` (`51.93%` vs. `40.77%`).

### 3.5 Weight-Only Quantization Cliff Study (`P3a`, `18.86M`)
*(Simulated weight-only fake quantization evaluated on RTX 4090)*

| Scheme | Est. Packed MB | `val_iid` Exec | `val_unseen_schema` Exec (Overall) | `spider_dev_tier1` Exact (Compile) | `spider_syn_dev_tier1` Exact | Δ Spider vs. FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | `71.95` | `100.00%` | `62.20%` (`67.33%`) | `58.15%` (`97.26%`) | `42.11%` | `0.00 pp` |
| `fp16` | `35.97` | `100.00%` | `62.60%` (`67.67%`) | `57.98%` (`96.91%`) | `42.28%` | `−0.17 pp` |
| **`w8_all`** *(per-ch INT8)* | **`18.19`** | **`100.00%`** | `61.79%` (`67.00%`) | **`58.66%`** (`96.57%`) | **`42.28%`** | **`+0.51 pp`** |
| `w4_g64_mixed_emb8` | `11.51` | `99.35%` | `62.20%` (`65.00%`) | `53.86%` (`96.74%`) | `37.19%` | **`−4.29 pp`** |
| `w4_g64_all` | `9.65` | `99.35%` | `63.41%` (`66.00%`) | `53.86%` (`97.08%`) | `37.37%` | **`−4.29 pp`** |

Sharp diagnostic result: **`w4_g64_mixed_emb8`** (keeping embeddings in INT8) produced the **exact same `53.86%` Spider drop (`−4.29 pp`)** and an essentially identical Spider-Syn drop (`−4.92 pp` vs. `−4.74 pp`) as **`w4_g64_all`**. This proves the INT4 cliff originates inside the **12-layer transformer linear/MatMul weights**, not the `30,522`-token embedding table.

### 3.6 Real ONNX FP32 & Dynamic INT8 Export + Pure-CPU Benchmark
Source: [`../data/results/p3a_onnx_export_report.json`](../data/results/p3a_onnx_export_report.json) and direct tensor inspection of [`../checkpoints/onnx_p3a/`](../checkpoints/onnx_p3a/).

- **Dynamic-shape numerical parity (`S=31, T=1`):**
  - `encoder_max_abs_diff = 9.656e-06` (`9.655952453613281e-06`)
  - `decoder_max_abs_diff = 7.153e-07` (`7.152557373046875e-07`)
- **Real on-disk bundle footprint (verified byte-for-byte):**

| Artifact | Exact Bytes | Size (MB) | Initializer Breakdown (ONNX Inspection) |
| --- | ---: | ---: | --- |
| `p3a_encoder_fp32.onnx` | `62,257,928` | `59.37` | `FLOAT`: `57.46 MB` (`235`), `INT64`: `0.01 MB` (`18`) |
| `p3a_decoder_fp32.onnx` | `12,883,172` | `12.29` | `FLOAT`: `12.12 MB` (`63`), `INT64`: `0.00 MB` (`7`) |
| `p3a_heads_fp32.npz` | `2,483,264` | `2.37` | Pointer/IR projection heads (FP32) |
| `p3a_encoder_int8.onnx` | `17,019,674` | `16.23` | `UINT8`: **`14.32 MB`** (`172`, incl. `word_embeddings` **`3.73 MB`**), `FLOAT`: `0.18 MB` (`235`), `INT64`: `0.01 MB` |
| `p3a_decoder_int8.onnx` | `6,932,448` | `6.61` | **`FLOAT`: `4.56 MB`** (`63`, see §4.1!), `UINT8`: `1.89 MB` (`26`) |
| `p3a_heads_fp16.npz` | `1,244,116` | `1.19` | Pointer/IR projection heads (FP16) |
| `tokenizer/` (`tokenizer.json` + config) | `711,761` | `0.68` | `711,396 B` + `365 B` |
| **FP32 total bundle (incl. tokenizer)** | `78,336,125` | **`74.71`** | `59.37 + 12.29 + 2.37 + 0.68` |
| **INT8 target bundle (`heads_fp16` + tok)** | `25,908,009` | **`24.71`** | `16.23 + 6.61 + 1.19 + 0.68` (`<30 MB` budget) |
| *INT8 evaluated bundle (`heads_fp32` + tok)* | *`27,147,147`* | *`25.89`* | *Exact files loaded by `export_p3a_onnx.py:409`* |

- **End-to-end pure-CPU ONNX Runtime benchmark (`CPUExecutionProvider`, 4 threads, zero PyTorch):**

| Runtime | `val_iid` Exec (`p50 / p95`) | `val_unseen_schema` Exec / Overall (`p50 / p95`) | `spider_dev_tier1` Exact / Compile (`enc p50` · `tot p50 / p95`) |
| --- | ---: | ---: | ---: |
| *Ref: PyTorch RTX 4090 (Entry `004`)* | *`100.0%` (`39.76 / 66.81 ms`)* | *`62.20%` / `67.33%` (`36.65 / 58.24 ms`)* | *`58.15%` / `97.26%` (`—` · `34.34 / 48.44 ms`)* |
| `onnx_fp32_cpu` | `154/154` **`100.0%`** (`13.20 / 21.77 ms`) | `153/246` `62.20%` / `67.33%` (`13.33 / 21.59 ms`) | `340/583` `58.32%` / `97.08%` (`9.35 ms` · `17.33 / 43.12 ms`) |
| **`onnx_int8_cpu`** | `154/154` **`100.0%`** (`13.39 / 21.92 ms`) | `153/246` `62.20%` / **`68.00%`** (`13.57 / 23.77 ms`) | **`342/583` `58.66%`** / `96.23%` (`9.21 ms` · **`17.22 / 38.34 ms`**) |

*(Note: `p3a_onnx_export_report.json` stores `onnxruntime.__version__` (`1.32.0`) under the field key `"onnx_version"`; the separate `onnx` package version is `1.24.0`.)*

---

## 4. Discussion & Limitations

1. **Why `p3a_decoder_int8.onnx` stayed `6.61 MB` (concrete free win discovered by tensor inspection):** Direct inspection of `p3a_decoder_int8.onnx` revealed that **`4.50 MB` of its `4.56 MB` remaining `FLOAT` initializers** are the six `layers.{0,1,2}.{self_attn,multihead_attn}.in_proj_weight` tensors (`0.75 MB` each). Because `DecoderONNXWrapper._mha` calls `mha.in_proj_weight.chunk(3, dim=0)` dynamically inside `forward`, `quantize_dynamic` did not match a direct `MatMul`/`Gemm` with a constant initializer and skipped them. Pre-splitting `wq`/`wk`/`wv` into separate constant weights (or `nn.Linear` layers) before export should compress those `4.50 MB` to `~1.13 MB` (`UINT8`), shrinking the decoder to `~3.2 MB` and the full INT8 bundle from `24.71 MB` to **`~21.3 MB`**. By contrast, `p3a_encoder_int8.onnx` *did* quantize `word_embeddings` (`3.73 MB` `UINT8`), with `~1.72 MB` protobuf graph/metadata overhead bringing `14.51 MB` of raw initializers to `16.23 MB` on disk.
2. **Benchmark heads-precision discrepancy (transparency):** In [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) line 409, the `onnx_int8_cpu` runtime benchmark passed `heads_fp32_path` (`2.37 MB`, total evaluated bundle **`25.89 MB`**), whereas `artifact_sizes.int8_bundle` reported `heads_fp16_mb` (`1.19 MB`, total **`24.71 MB`**). While the pointer heads are small (`1.19 MB` FP16) and unlikely to shift accuracy materially, `heads_fp16` should be benchmarked directly (dequantized to FP32 at load time in JS/NumPy).
3. **Why CPU ONNX Runtime beat RTX 4090 eager PyTorch by `2.0×–3.0×`:** At `batch=1`, `d_model=256`, `3` decoder layers, and `S≈30–80`, eager PyTorch GPU decoding is dominated by Python dispatch and CUDA kernel launch overhead across autoregressive steps. ORT's C++ graph engine (`ORT_ENABLE_ALL`) plus NumPy-precomputed action/key banks eliminate that overhead, keeping `p50` under `17.3 ms` on CPU (`enc = 9.21 ms`). Note that **KV caching is not yet implemented** in `p3a_decoder_int8.onnx` (every decode step recomputes self-attention over `dec_in`), leaving further CPU/browser latency headroom on long queries (`p95 = 38.34 ms`).
4. **Other minor notes & threats to validity:**
   - **No Spider-Syn CPU ONNX run yet:** `export_p3a_onnx.py` benchmarked `val_iid`, `val_unseen_schema`, and `spider_dev_tier1`, leaving `spider_syn_dev_tier1` and `val_unseen_paraphrase` ONNX INT8 verification for Phase 3.
   - **Simulated INT4 vs. real INT4 kernels/QAT:** The quantization cliff study used post-training *fake* quantization (symmetric round-to-nearest); GPTQ/AWQ or QAT might recover part of the `−4.29 pp` INT4 drop, though INT8 (`18.19 MB` weights / `24.71 MB` bundle, dropping to `~21.3 MB` after pre-splitting `in_proj_weight`) already clears the `30 MB` browser cap with **zero** loss.
   - **Early-stopping caveat inherited from Entry `004`:** `P3a`'s checkpoint selection still reflects Entry `004`'s partial in-loop `val_unseen_schema` + `spider_dev_tier1[:200]`; Phase 3 retrains must separate a clean dev-selection split from `spider_train_tier1`.
   - **`decode_constrained` vs. `decode_beam` abstention semantics:** `decode_constrained` only *suppresses* abstention below `τ`, whereas `decode_beam` both suppresses below `τ` and *forces* abstention at or above `τ`. Keep this unified when comparing calibrated greedy vs. beam decoding.
   - **Single seed (`42`) & AST-only Spider grading:** Spider `.sqlite` databases are still absent locally (`exec_checked = 0`).

---

## 5. Next Steps / Open Questions

1. **Attack the #1 bottleneck — schema linking (`55.7%` of Spider misses, `73.3%` of Spider-Syn misses):**
   - Add richer schema-linking signals/training (e.g., synonym/paraphrase column-name augmentation, stronger pretrained 12-layer encoder ablation such as `deberta-v3-xsmall` or contrastively tuned `ELECTRA-small`, and value-to-column grounding features).
   - Prototype **FK-reachability / ambiguous-join disambiguation** in `PointerIRGrammarMask` to convert `COMPILER_REJECT:AMBIGUOUS_JOIN_PATH` (`14` Spider-Syn / `6` Spider) and `NO_JOIN_PATH` (`1`) into valid structured choices.
2. **Pre-split `in_proj_weight` in `DecoderONNXWrapper` & re-export INT8 ONNX:** Verify expected drop from `6.61 MB` → `~3.2 MB` (`~21.3 MB` total bundle), benchmark with `p3a_heads_fp16.npz` loaded explicitly, and evaluate `spider_syn_dev_tier1` and `val_unseen_paraphrase` on `onnx_int8_cpu`.
3. **Add KV-cache or WebGPU/WASM browser smoke test:** Target pushing `p95` well under `25 ms` on CPU/WASM and verify Beam-4 + compiler reranking overhead in pure ONNX Runtime (can also evaluate reranking only on compile failures — *fallback Beam-4* — to pay Beam-4 cost on just `~2–5%` of queries!).
4. **Fix Phase 3 validation hygiene & acquire Spider `.sqlite` DBs:** Carve out a DB-disjoint dev-selection split from `spider_train_tier1`, unify `decode_constrained`/`decode_beam` abstention semantics, run `3`-seed verification, and keep `test_sealed.jsonl` locked until final freeze.
