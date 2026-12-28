# Journal Entry #006 — Step 1A Leak-Free Schema-Linking Ablation (`AuxLink` + `45%` RAT Lexical Dropout) & Pre-Split Q/K/V ONNX INT8 Bundle (`21.39 MB`)

| Field | Value |
| --- | --- |
| **Entry ID** | `006` |
| **Date** | `2026-12-28` (completed `2026-12-28T18:06:06Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 Entry — Step 1A Training Ablation & ONNX Bundle Hardening (`P3a`, `18.86M`) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Mixed / Honest Negative (Part A) + Confirmed Positive (Part B)** — Regression suite `24/24` passed (`9.067s`). **Part A:** `AuxLink + 45% RATDrop` failed to beat original `P3a` (`57.12%`/`40.88%` on `full131` and `56.60%`/`42.98%` on `clean112` vs. `P3a` `59.35%`/`43.16%` Beam-4+rerank). **Part B:** Pre-split Q/K/V ONNX INT8 bundle hit **`21.39 MB`** (incl. `heads_fp16.npz` & tokenizer), preserving **`58.66%`** Spider dev (`342/583`) at **`17.60 ms` p50** pure CPU |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts modified / created** | [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) (`use_aux_linking`, `aux_table_link`/`aux_col_link`, `rat_lex_drop_prob`) · [`../scripts/train_p3a_v2.py`](../scripts/train_p3a_v2.py) · [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) (`_PreSplitMHA`, `_PreSplitDecoderLayer`, runtime `heads_fp16.npz`) |
| **Data & model artifacts** | [`../data/results/p3a_v2_step1a_results.json`](../data/results/p3a_v2_step1a_results.json) · [`../data/results/p3a_onnx_presplit_report.json`](../data/results/p3a_onnx_presplit_report.json) · [`../checkpoints/onnx_p3a_presplit/`](../checkpoints/onnx_p3a_presplit/) · [`../checkpoints/pilot/P3a_v2_clean112_AuxLink_RATDrop.pt`](../checkpoints/pilot/P3a_v2_clean112_AuxLink_RATDrop.pt) · [`../checkpoints/pilot/P3a_v2_full131_AuxLink_RATDrop.pt`](../checkpoints/pilot/P3a_v2_full131_AuxLink_RATDrop.pt) |

---

## Abstract

We executed the first two concrete follow-ups from Entry [`005`](005-p3a-diagnostics-quantization-and-onnx-cpu.md): **(A) Step 1A** — a leak-free schema-linking training ablation on `P3a` (`18.86M` `ELECTRA-small`) combining training-only auxiliary table/column linking BCE loss (`514` zero-inference-cost params, `λ=0.5`), `45%` RAT lexical-match edge dropout (`rel_ids 7..13`), and stronger regularization (`dropout=0.15`, `weight_decay=0.02`, `enc_lr=3e-5`); and **(B) Pre-Split Q/K/V ONNX INT8 export** of the winning Entry `004` `P3a_PointerIR_19M_ELECTRA.pt` checkpoint with runtime `p3a_heads_fp16.npz` casting. **Part A yielded an honest negative/mixed result:** under a strict `112/19` DB-disjoint Spider holdout split (zero `spider_dev` peeking), `P3a_v2_clean112` nearly tied 131-DB `P3a` on Spider-Syn (`42.98%` vs. `43.16%`, `245` vs. `246/570`) and set a new Spider compile-rate high (`99.31%`), but fell `−2.75 pp` on Spider dev (`56.60%` vs. `59.35%`); refitting `full131` on a compressed `6`-epoch cosine schedule degraded further on Spider-Syn (`40.88%`, `233/570`) due to premature LR collapse and bundled over-regularization. **Part B confirmed Entry `005`'s prediction within `0.09 MB`:** pre-splitting `in_proj_weight` shrank `p3a_decoder_int8.onnx` from `6.61 MB` → **`3.29 MB`** (`−50.3%`, eliminating all `4.50 MB` of unquantized FP32 attention weights) and the full pure-CPU INT8 bundle (incl. `heads_fp16.npz` and tokenizer) from `24.71 MB` (`25.89 MB` evaluated) → **`21.39 MB`** (`22,420,406` bytes), with zero accuracy loss (**`58.66%`** Spider dev, **`100.0%`** `val_iid`, **`62.20%`** `val_unseen_schema`) at **`17.60 ms` p50** on 4 CPU threads.

---

## 1. Research Context & Hypotheses

Entry [`005`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) established two high-leverage targets entering Phase 3:

1. **Part A — Schema-linking bottleneck (`H5b` / Step 1A):** Because schema-linking errors caused **`55.7%`** of `P3a`'s Spider misses (`136/583` greedy) and **`73.3%`** of its Spider-Syn misses (`242/570` greedy, with `SCHEMA_LINK_TABLE_OR_JOIN` jumping `59 → 147`), we hypothesized that **zero-inference-bloat training-side pressure** — auxiliary binary linking supervision on `@T*`/`@C*` encoder anchors plus aggressive `45%` dropout on RAT lexical-match edges (`rel_ids 7..13`) — would force the 12-layer `ELECTRA-small` backbone to rely on semantic schema grounding rather than brittle exact string overlap. Simultaneously, we fixed Entry `004`'s early-stopping caveat by carving a **100% leak-free `112/19` DB-disjoint holdout** out of `spider_train_tier1`'s `131` DBs so `spider_dev_tier1` (`583`) and `spider_syn_dev_tier1` (`570`) were never touched during checkpoint selection.
2. **Part B — Pre-split Q/K/V ONNX INT8 bundle hardening:** Direct tensor inspection in Entry `005` (§4.1) found `4.50 MB` of unquantized `FLOAT` `in_proj_weight` tensors inside `p3a_decoder_int8.onnx` (`6.61 MB`) caused by dynamic `.chunk(3, dim=0)` calls, and flagged that `export_p3a_onnx.py` had benchmarked `heads_fp32.npz` (`2.37 MB`) rather than `heads_fp16.npz` (`1.19 MB`). We hypothesized that pre-splitting `q_proj`/`k_proj`/`v_proj`/`out_proj` into standalone `nn.Linear` layers before export would cut the decoder to `~3.2 MB` and the total INT8 bundle to **`~21.3 MB`** while retaining full accuracy using `p3a_heads_fp16.npz` at runtime.

This entry preserves Entries `001`–`005` unmodified (including Entry `005`'s original `checkpoints/onnx_p3a/` artifacts) and writes the new export to `checkpoints/onnx_p3a_presplit/`.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Versions
- **Hardware:** Windows · NVIDIA GeForce RTX 4090 (BF16 autocast) for Step 1A training/eval · CPU (`CPUExecutionProvider`, `intra_op_num_threads=4`, `ORT_ENABLE_ALL`, zero PyTorch at inference time) for ONNX benchmarking.
- **Software stack:** Python `3.13.13` · SQLite `3.50.4` · `torch==2.14.1+cu126` · `onnx==1.24.0` · `onnxruntime==1.32.0` · `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0`.
- **Sealed split:** `data/synthetic_v2/test_sealed.jsonl` remained strictly untouched.

### 2.2 Part A — Step 1A Architecture & Leak-Free Training Recipe
- **Modified [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py):**
  - Added `PointerIRModelConfig.use_aux_linking: bool = False`. When enabled, instantiates `aux_table_link = nn.Linear(d, 1)` and `aux_col_link = nn.Linear(d, 1)` (`2 × (256 + 1) = 514` training-only parameters; total params `18,860,472` vs. Entry `004`'s `18,859,958`, zero inference/ONNX export cost).
  - Extended `forward_batch_loss` with `aux_table_targets`, `aux_col_targets`, `aux_loss_weight=0.5`, and `rat_lex_drop_prob=0.0`.
    - Auxiliary BCE loss uses `pos_weight=2.0` (tables) and `pos_weight=3.0` (columns), averaged as `0.5 * (lt + lc)` and added with weight `λ=0.5`.
    - RAT lexical-match dropout masks `is_lex = (rel_ids >= 7) & (rel_ids <= 13)` (covering exact stem table/col matches, PK col matches, and partial substring matches in [`../tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py); structural edges `1..6` and self-loops `14..15` remain intact) to `0` independently per directed edge during `self.training`.
- **Created [`../scripts/train_p3a_v2.py`](../scripts/train_p3a_v2.py):**
  - **Exact leak-free DB split (`seed=42`):** Deterministically shuffled the `131` DBs of `spider_train_tier1` into **`112` train-core DBs (`3,394` rows)** + **`19` held-out selection DBs (`410` rows)**:
    `aircraft`, `body_builder`, `browser_web`, `coffee_shop`, `company_employee`, `cre_Docs_and_Epenses`, `document_management`, `entrepreneur`, `farm`, `game_injury`, `music_4`, `news_report`, `products_for_hire`, `restaurant_1`, `school_finance`, `ship_mission`, `small_bank_1`, `soccer_1`, `tracking_software_problems`.
    Runtime assertions verified **`0` overlap** among `core_dbs`, `holdout_dbs`, and `spider_dev_tier1` (`20` DBs) / `spider_syn_dev_tier1` (`20` DBs).
  - **Selection set (`clean_val_sel`):** `val_unseen_schema` (`300` rows) + `19`-DB Spider holdout (`410` rows) = `710` rows, evaluated with decoder Pointer-IR CE only (`label_smoothing=0.0`, `aux_loss_weight=0.0`, `rat_lex_drop_prob=0.0`).
  - **Target construction (`compute_aux_schema_targets`):** Extracts exact table/column usage labels including compiler-synthesized FK bridge tables and join FK columns. Note: for `AbstainIR` rows, targets are all-zero vectors.
  - **Hyperparameters (`clean112` & `full131`):** `dropout=0.15` (up from `0.10`), `weight_decay=0.02` (up from `0.01`), `enc_lr=3e-5` (down from `5e-5`), `dec_lr=3e-4`, `batch_size=32`, `label_smoothing=0.05`, `aux_loss_weight=0.5`, `rat_lex_drop_prob=0.45`, cosine schedule (`8%` warmup, `0.05×` floor), `seed=42`.
    - `P3a_v2_clean112_AuxLink_RATDrop`: `4,760` train rows (`1,366` `synth_v2` + `3,394` Spider core), `15`-epoch schedule (`best_epoch=6`).
    - `P3a_v2_full131_AuxLink_RATDrop`: `5,170` train rows (`1,366` `synth_v2` + `3,804` full Spider train), fixed `6`-epoch schedule (`epochs = best_epoch = 6`).

### 2.3 Part B — Pre-Split Q/K/V ONNX Export
- **Modified [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py):**
  - Added `_PreSplitMHA` and `_PreSplitDecoderLayer` to split each `nn.MultiheadAttention`'s `in_proj_weight`/`in_proj_bias` into standalone `q_proj`, `k_proj`, `v_proj`, and `out_proj` `nn.Linear` modules prior to `torch.onnx.export(..., opset_version=18, dynamo=True, external_data=False)`.
  - Added CLI flags (`--ckpt`, `--out-dir`, `--report`, `--model-label`) so Entry `005`'s `checkpoints/onnx_p3a/` stayed immutable while writing the new bundle to `checkpoints/onnx_p3a_presplit/`.
  - Passed `heads_fp16_path` (`p3a_heads_fp16.npz`, cast to `np.float32` at load time in `ONNXPointerIRRunner`) into the `onnx_int8_cpu` benchmark, closing Entry `005`'s FP32/FP16 heads discrepancy.
  - Fixed the JSON version-key bug noted in Entry `005`, logging both `"onnx_version": "1.24.0"` and `"onnxruntime_version": "1.32.0"`.

---

## 3. Verification & Results

### 3.1 Regression Test Check
- Command: `python -m unittest discover -s tests -q`
- Result: **`24/24` tests passed in `9.067s` (`OK`)**.

### 3.2 Part A — Step 1A Schema-Linking Ablation Results
Sources: [`../data/results/p3a_v2_step1a_results.json`](../data/results/p3a_v2_step1a_results.json), with Entry [`004`](004-phase2-neural-pilot-rtx4090.md)/[`005`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) `P3a` baseline for comparison.

#### Training & Holdout Summary
| Model | Train Rows | Epochs Run (`best_ep`) | `best_holdout_val_loss` | Train Time (s) | Peak VRAM (MB) | Params (`inf` / `total`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `P3a` (Entry `004`, `enc_lr=5e-5`, partial dev ES)* | `5,170` | `20` | `0.3620`* | `500.1` | `2,462.8` | `18,859,958 / 18,859,958` |
| `P3a_v2_clean112_AuxLink_RATDrop` | `4,760` | `15` (`6`) | `0.3730` | `448.1` | `1,812.2` | `18,859,958 / 18,860,472` |
| `P3a_v2_full131_AuxLink_RATDrop` | `5,170` | `6` (`6`, fixed) | `—` | `192.7` | `2,514.0` | `18,859,958 / 18,860,472` |

*\*Entry `004`'s `0.3620` used `val_unseen_schema` + `spider_dev_tier1[:200]`; `clean112`'s `0.3730` used `val_unseen_schema` + `19` Spider train-holdout DBs (`410` rows) and is not strictly apples-to-apples.*

#### Synthetic v2 Validation (Greedy, 3-Fixture SQLite Execution Grading)
| Model | `val_iid` Exec / Overall (`comp`) | `val_unseen_schema` Exec / Overall (`false_abs`, `comp`) | `val_unseen_skeleton` Exec (`comp`) | `val_unseen_paraphrase` Exec / Overall (`false_abs`, `comp`) |
| --- | ---: | ---: | ---: | ---: |
| *Ref: `P3a` (Entry `004`)* | `154/154` **`100.0%`** / `100.0%` (`100.0%`) | `153/246` **`62.20%`** / **`67.33%`** (`20`, `99.67%`) | `15/90` `16.67%` (`100.0%`) | `61/233` `26.18%` / **`37.20%`** (`69`, `97.95%`) |
| `clean112` | `153/154` `99.35%` / `99.48%` (`100.0%`) | `149/246` `60.57%` / `65.67%` (**`13`**, `97.67%`) | `15/90` `16.67%` (`100.0%`) | `62/233` **`26.61%`** / `33.79%` (**`42`**, `97.61%`) |
| `full131` | `154/154` **`100.0%`** / **`100.0%`** (`100.0%`) | `149/246` `60.57%` / `66.00%` (`26`, **`99.67%`**) | `15/90` `16.67%` (`100.0%`) | `54/233` `23.18%` / `36.18%` (`64`, **`99.32%`**) |

*(Note: `clean112` cut `val_unseen_paraphrase` false abstentions from `69` → **`42`**, though abstain accuracy dropped from `80.00%` → `61.67%`, giving lower overall accuracy `33.79%` vs. `37.20%`. `full131` hit `86.67%` abstain accuracy (`52/60`) on `val_unseen_paraphrase` and `90.74%` (`49/54`) on `val_unseen_schema`.)*

#### Spider & Spider-Syn Tier-1 Slices (Greedy & Beam-4 + Compiler Rerank)
| Slice | Model | Greedy Exact (`comp`) | Beam-4 Exact | **Beam-4 + Rerank Exact (`comp`)** | Schema-Link Errs (`%`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` (`583`) | *Ref: `P3a` (Entries `004`/`005`)* | **`339` (`58.15%`, `97.26%`)** | **`345` (`59.18%`)** | **`346` (`59.35%`, `98.63%`)** | `136` (`23.33%`)* |
| `spider_dev_tier1` (`583`) | `clean112` (`4,760` rows) | `326` (`55.92%`, `97.43%`) | `327` (`56.09%`) | `330` (`56.60%`, **`99.31%`**) | `154` (`26.42%`) |
| `spider_dev_tier1` (`583`) | `full131` (`5,170` rows) | `325` (`55.75%`, `97.26%`) | `330` (`56.60%`) | `333` (`57.12%`, `98.97%`) | `152` (`26.07%`) |
| `spider_syn_dev_tier1` (`570`) | *Ref: `P3a` (Entries `004`/`005`)* | **`240` (`42.11%`, `95.26%`)** | **`244` (`42.81%`)** | **`246` (`43.16%`, **`98.25%`**)** | `242` (`42.46%`)* |
| `spider_syn_dev_tier1` (`570`) | `clean112` (`4,760` rows) | `235` (`41.23%`, `94.21%`) | `236` (`41.40%`) | `245` (`42.98%`, `97.89%`) | **`238` (`41.75%`)** |
| `spider_syn_dev_tier1` (`570`) | `full131` (`5,170` rows) | `226` (`39.65%`, **`95.44%`**) | `228` (`40.00%`) | `233` (`40.88%`, `98.07%`) | `261` (`45.79%`) |

*\*Taxonomy caveat: Entry `005` classified **`P3a` greedy** predictions (`136` Spider, `242` Spider-Syn), whereas `train_p3a_v2.py` classified **Beam-4 + rerank** predictions. Notice on Spider-Syn specifically, `clean112` still cut `SCHEMA_LINK_TABLE_OR_JOIN` from **`147` → `114`** (`−33`), while `SCHEMA_LINK_SELECT_COL` rose from **`77` → `108`** (`+31`) and `WHERE_COL_LINK_ERROR` moved from `18` → `16`.*

#### Full Beam-4 + Rerank Error Taxonomy (`p3a_v2_step1a_results.json`)
| Category | `clean112` Spider (`583`) | `full131` Spider (`583`) | `clean112` Syn (`570`) | `full131` Syn (`570`) |
| --- | ---: | ---: | ---: | ---: |
| `EXACT_MATCH` | `330` | `333` | `245` | `233` |
| `SCHEMA_LINK_SELECT_COL` | `76` | `76` | `108` | `114` |
| `SCHEMA_LINK_TABLE_OR_JOIN` | `58` | `61` | `114` | `131` |
| `WHERE_COL_LINK_ERROR` | `20` | `15` | `16` | `16` |
| `AGG_OR_DISTINCT_ERROR` | `34` | `38` | `27` | `26` |
| `ORDER_OR_LIMIT_ERROR` | `34` | `31` | `28` | `25` |
| `WHERE_OP_ERROR` | `13` | `7` | `7` | `3` |
| `WHERE_LITERAL_SPAN_ERROR` | `7` | `9` | `7` | `5` |
| `MISSING_OR_EXTRA_WHERE` | `4` | `3` | `4` | `5` |
| `SELECT_COL_ORDER_ONLY` | `3` | `4` | `2` | `1` |
| `COMPILER_REJECT:INVALID_LITERAL` | `2` | `5` | `2` | `8` |
| `COMPILER_REJECT:AMBIGUOUS_JOIN_PATH` | `1` | `1` | `8` | `3` |
| `COMPILER_REJECT:NO_JOIN_PATH` | `1` | `0` | `2` | `0` |

### 3.3 Part B — Pre-Split Q/K/V ONNX INT8 Export Verification
Sources: [`../data/results/p3a_onnx_presplit_report.json`](../data/results/p3a_onnx_presplit_report.json) and direct ONNX initializer inspection of [`../checkpoints/onnx_p3a_presplit/p3a_decoder_int8.onnx`](../checkpoints/onnx_p3a_presplit/p3a_decoder_int8.onnx).

- **Dynamic-shape parity (`S=31, T=1`):**
  - `encoder_max_abs_diff = 1.097e-05` (`1.0967254638671875e-05`)
  - `decoder_max_abs_diff = 9.537e-07` (`9.5367431640625e-07`)
- **On-disk size comparison (Entry `005` vs. Pre-Split):**

| Artifact | Entry `005` Bytes (MB) | **Pre-Split Bytes (MB)** | Initializer Check (`p3a_decoder_int8.onnx`) |
| --- | ---: | ---: | --- |
| `p3a_encoder_fp32.onnx` | `62,257,928` (`59.37`) | `62,257,928` (`59.37`) | unchanged |
| `p3a_decoder_fp32.onnx` | `12,883,172` (`12.29`) | `12,953,460` (`12.35`) | `+0.06 MB` from split Q/K/V nodes |
| `p3a_heads_fp32.npz` | `2,483,264` (`2.37`) | `2,483,264` (`2.37`) | unchanged |
| `p3a_encoder_int8.onnx` | `17,019,674` (`16.23`) | `17,019,674` (`16.23`) | unchanged |
| **`p3a_decoder_int8.onnx`** | `6,932,448` (`6.61`) | **`3,444,855` (`3.29`)** | `uint8`: **`3.02 MB`** (`62` tensors; was `1.89 MB` / `26`) · `float32`: **`0.06 MB`** (`87` tensors; was `4.56 MB` / `63`) · `int64`: `104 B` (`7`) |
| `p3a_heads_fp16.npz` *(now loaded!)* | `1,244,116` (`1.19`) | `1,244,116` (`1.19`) | Cast to `fp32` at runtime load |
| `tokenizer/` (`tokenizer.json` + config) | `711,761` (`0.68`) | `711,761` (`0.68`) | `711,396 B` + `365 B` |
| **FP32 total bundle (incl. tokenizer)** | `78,336,125` (`74.71`) | `78,406,413` (`74.77`) | `59.37 + 12.35 + 2.37 + 0.68` |
| **INT8 total bundle (100% matched runtime)** | `24.71 MB` target / `25.89 MB` eval | **`21.39 MB`** (`22,420,406 B` = `21.38 MiB`) | **`−3.32 MB` vs. Entry `005` target; `−4.50 MB` vs. evaluated** |

- **Pure-CPU ONNX Runtime end-to-end benchmark (`CPUExecutionProvider`, 4 threads, `heads_fp16.npz` actually loaded):**

| Runtime | `val_iid` Exec / Overall (`p50 / p95`) | `val_unseen_schema` Exec / Overall (`comp`, `p50 / p95`) | `spider_dev_tier1` Exact / Comp (`enc p50` · `tot p50 / p95`) |
| --- | ---: | ---: | ---: |
| *Ref: PyTorch RTX 4090 (Entry `004`)* | *`100.0%` / `100.0%` (`39.76 / 66.81 ms`)* | *`62.20%` / `67.33%` (`99.67%`, `36.65 / 58.24 ms`)* | *`58.15%` / `97.26%` (`—` · `34.34 / 48.44 ms`)* |
| *Ref: Entry `005` INT8 (`heads_fp32`, `25.89 MB`)* | *`154/154` `100.0%` (`13.39 / 21.92 ms`)* | *`153/246` `62.20%` / `68.00%` (`99.33%`, `13.57 / 23.77 ms`)* | *`342/583` `58.66%` / `96.23%` (`9.21` · `17.22 / 38.34 ms`)* |
| Pre-Split `onnx_fp32_cpu` (`74.77 MB`) | `154/154` `100.0%` (`15.56 / 25.24 ms`) | `153/246` `62.20%` / `67.33%` (`99.67%`, `14.58 / 23.82 ms`) | `340/583` `58.32%` / `97.08%` (`9.91` · `18.56 / 39.80 ms`) |
| **Pre-Split `onnx_int8_cpu` (`21.39 MB`)** | **`154/154` `100.0%`** (`15.21 / 26.13 ms`) | **`153/246` `62.20%` / `68.00%`** (`99.33%`, `13.25 / 22.00 ms`) | **`342/583` `58.66%`** / `96.23%` (`9.52` · **`17.60 / 40.87 ms`**) |

*(Note: Every single accuracy count on `onnx_int8_cpu` matches Entry `005` **exactly** — `154/154`, `153/246` / `68.00%`, `342/583` — confirming zero loss from both pre-split INT8 attention quantization and `heads_fp16.npz` casting.)*

---

## 4. Discussion & Limitations

1. **Root-cause diagnosis of why Step 1A (`AuxLink + RATDrop`) underperformed original `P3a`:**
   - **Confounded cosine-schedule compression on `full131`:** `clean112` ran a **`15`-epoch** cosine schedule (`warmup=0.08`, `min=0.05`) and stopped at epoch `6`, when the LR multiplier was still **`0.7300`** (`73.0%` of peak: `enc_lr ≈ 2.19e-5`, `dec_lr ≈ 2.19e-4`). By contrast, `full131` ran a **compressed `6`-epoch** cosine schedule (`total_steps = 6 * steps_per_epoch`), collapsing LR down to **`0.0788`** at epoch `5` and **`0.0500`** at epoch `6` (`enc_lr = 1.5e-6`). Consistent with this, session logs recorded `full131` finishing undertrained at **`train_loss = 0.6511`** (versus `P3a`'s epoch-5 `train_loss = 0.5588`; *note: per-epoch training losses were logged to stdout and are not stored inside the JSON reports*).
   - **Bundled multi-change intervention / over-regularization:** Step 1A changed **five** variables simultaneously (`aux_loss_weight=0.5`, `rat_lex_drop_prob=0.45`, `dropout=0.15`, `weight_decay=0.02`, `enc_lr=3e-5`). Dropping `45%` of exact/stem lexical-match edges likely weakened precision on standard Spider dev (`−2.23 pp` Beam-4+rerank on `full131`, `−2.75 pp` on `clean112`), even though `clean112` showed a promising **robustness signal** on Spider-Syn (`42.98%` vs. `43.16%` despite `15%` fewer Spider DBs and `410` fewer rows, cutting `SCHEMA_LINK_TABLE_OR_JOIN` from `147 → 114`).
   - **Partial early-stopping optimism in original `P3a`:** Recall from Entry `004` (§4.1) that `P3a` used `spider_dev_tier1[:200]` for checkpoint selection, whereas Step 1A kept `spider_dev_tier1` 100% out-of-loop.
2. **Notable subtle methodological findings:**
   - `val_unseen_schema` (`300` rows) was still included inside `clean_val_sel` (`710` rows), so only `spider_dev_tier1`, `spider_syn_dev_tier1`, `val_unseen_skeleton`, and `val_unseen_paraphrase` were 100% out-of-loop.
   - `rat_lex_drop_prob` dropped each directed entry `(i, j)` and `(j, i)` independently rather than symmetrically per pair, and `compute_aux_schema_targets` assigned all-zero labels on `AbstainIR` rows.
   - Entry `005` reported `25,908,009` bytes for the old `int8` bundle; summing the exact verified file sizes (`17,019,674 + 6,932,448 + 1,244,116 + 711,396 + 365`) yields `25,907,999` bytes (a 10-byte rounding/transcription typo in Entry `005`, left immutable per policy).
3. **Why Step 1A points away from loss-only tweaks:** On `5,170` rows, `AuxLink` + `45%` `RATDrop` improved compile rate (`99.31%` on `clean112` Spider) and shifted Spider-Syn errors away from table/join misses (`147 → 114`), but **did not unlock a step-change** in overall exact match. Loss regularization alone cannot manufacture unseen lexical synonym coverage.
4. **Still-open measurement gaps:** Single seed (`42`); no Spider-Syn or `val_unseen_paraphrase` pure-CPU ONNX run yet; no KV cache inside `p3a_decoder_int8.onnx` (`p95 = 40.87 ms` on Spider); and Spider `.sqlite` DBs remain absent locally (`exec_checked = 0`).

---

## 5. Next Steps / Open Questions

1. **Test `H6` — Data diversity / synonym paraphrase augmentation (highest priority):** Rather than stacking more loss regularizers on `5,170` static rows, generate schema-column / table-name synonym & phrasing augmentations (preserving Pointer-IR targets identically via `@T*`/`@C*` indices) to directly attack Spider-Syn's `SCHEMA_LINK_TABLE_OR_JOIN` and `SCHEMA_LINK_SELECT_COL` bottleneck.
2. **Disentangle Step 1A as single-variable ablations (fix the cosine-schedule bug):** Keep a fixed `15`-epoch (or `20`-epoch) cosine schedule — never compress `total_steps` to `best_epoch` — and test `aux_loss_weight=0.25` *alone* at `enc_lr=5e-5` (no `45%` RAT drop), and separately `rat_lex_drop_prob ∈ {0.15, 0.25}` with symmetric pair masking.
3. **Extend pure-CPU ONNX verification (`21.39 MB` bundle):** Benchmark `checkpoints/onnx_p3a_presplit/` on `spider_syn_dev_tier1` (`570`) and `val_unseen_paraphrase` (`293`), and prototype **fallback Beam-4 + compiler reranking** (only invoking Beam-4 on the `~3.8%` of Spider queries that fail greedy compilation) plus optional KV caching to pull `p95` under `25 ms`.
4. **Multi-seed & execution grading hygiene:** Keep `spider_dev_tier1` out-of-loop via the `112/19` split (or cross-validated selection), acquire Spider `.sqlite` databases for true execution accuracy, and keep `test_sealed.jsonl` locked until final model freeze.
