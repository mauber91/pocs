# Journal Entry #007 — Step 1B (`H6` Confirmed): Local `Inkling-2-Mini-Thinkingless` Reverse-Paraphrase Teacher Data on GX10 (`5,197` Verified Rewrites), Controlled `P3a_H6` (`18.86M`) Training & `21.39 MB` Pure-CPU ONNX INT8 Champion

| Field | Value |
| --- | --- |
| **Entry ID** | `007` |
| **Date** | `2026-12-28` (completed `2026-12-28T20:46:12Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Step 1B (`H6`: Reverse-Paraphrase Teacher Data Scaling & Pure-CPU Deployment) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Hypothesis `H6` Confirmed (Lexical Grounding) · `H3` Unchanged (Skeletons)** — `5,197/5,259` (`98.82%`) verified teacher rewrites (`0` compile rejects); leak-free `P3a_H6_full131` (`18.86M`) reached `65.67%` `val_unseen_paraphrase` (`+39.49 pp` vs. baseline `P3a`, `+13.74 pp` vs. 34.76M `P3b`) and `48.77%` Spider-Syn Beam-4+rerank (`+5.61 pp`); pure-CPU ONNX INT8 (`21.39 MB`) hit **`59.01%`** Spider dev (`14.80 ms` p50), **`47.02%`** Spider-Syn (`14.66 ms` p50), and **`70.73%`** `val_unseen_schema` (`12.16 ms` p50) |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created** | [`../scripts/generate_teacher_paraphrases.py`](../scripts/generate_teacher_paraphrases.py) · [`../scripts/train_p3a_h6.py`](../scripts/train_p3a_h6.py) (reusing [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py)) |
| **Data & model artifacts** | [`../data/teacher_paraphrases_v1/paraphrases.jsonl`](../data/teacher_paraphrases_v1/paraphrases.jsonl) · [`../data/teacher_paraphrases_v1/summary.json`](../data/teacher_paraphrases_v1/summary.json) · [`../data/results/p3a_h6_teacher_results.json`](../data/results/p3a_h6_teacher_results.json) · [`../data/results/p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json) · [`../checkpoints/pilot/P3a_H6_clean112_Inkling2Mini.pt`](../checkpoints/pilot/P3a_H6_clean112_Inkling2Mini.pt) · [`../checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt`](../checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt) · [`../checkpoints/onnx_p3a_h6/`](../checkpoints/onnx_p3a_h6/) |

---

## Abstract

Following Entry [`006`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md)'s honest negative result on loss-only regularization (`AuxLink` + `45%` `RATDrop`), we tested **`H6`**: scaling **lexical and phrasing diversity** via deterministic-verified reverse-paraphrase generation from a local open-weight teacher (`Inkling-2-Mini-Thinkingless-NVFP4.gguf` served on a remote GX10 over Tailscale) while holding the winning `18.86M` `P3a` architecture and optimizer hyperparameters strictly constant — and fixing Entry `006`'s cosine-schedule compression confounder. Across `1,753/1,800` completed training-only parents (`329` batched same-DB prompts, `1h50m15.9s`), **`5,197/5,259` (`98.82%`)** generated `synonym`/`conversational`/`terse` rewrites passed our 4-stage deterministic gate with **`0` compiler rejections** and **`0` DB overlap** with dev/validation splits. On the leak-free `112/19` DB-disjoint holdout, `best_holdout_val_loss` dropped from `0.3730` (Entry `006`) to **`0.2858`** (`best_epoch=3`); refitting `full131` (`10,367` rows) on the matched `15`-epoch cosine schedule stopped cleanly at `ep=3` with **zero `spider_dev` peeking** drove **`val_unseen_paraphrase` exec accuracy from `26.18%` → `65.67%` (`+39.49 pp`, beating 2× larger 34.76M `P3b` by `+13.74 pp`)**, **`val_unseen_schema` exec accuracy from `62.20%` → `69.11%`**, and **`spider_syn_dev_tier1` Beam-4+rerank from `43.16%` → `48.77%` (`+5.61 pp`, schema-link errors `242 → 206`)**, while leaving `val_unseen_skeleton` flat at `16.67%` (confirming `H3` remains a structural bottleneck). Exported via pre-split Q/K/V ONNX INT8 + `heads_fp16.npz` (**`21.39 MB`** total incl. tokenizer, pure CPU, 4 threads), the new champion reaches **`59.01%`** Spider dev (`14.80 ms` p50), **`47.02%`** Spider-Syn (`14.66 ms` p50), **`70.73%`** `val_unseen_schema` (`12.16 ms` p50), and **`64.81%`** `val_unseen_paraphrase` (`11.64 ms` p50) — with a minor `−1.30 pp` quantization dip on `val_iid` (`99.35% → 98.05%`).

---

## 1. Research Context & Hypotheses

Entry [`006`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) showed that loss-side regularization (`AuxLink` + `45%` `RATDrop`) on `5,170` static rows shifted Spider-Syn errors slightly without lifting exact match above original `P3a` (`59.35%`/`43.16%` Beam-4+rerank), and revealed a cosine-schedule compression confounder on its `full131` refit. This motivated **`H6` (Step 1B)**:

- **Primary hypothesis (`H6`):** Generating diverse `synonym`, `conversational`, and `terse` paraphrases of **training-only** `(question, Pointer-IR)` pairs using a strong local LLM teacher — and filtering every rewrite through exact literal span re-alignment, incremental EBNF grammar validation, `compile_ir`, and SQL/parameter equivalence — will directly break the lexical schema-linking bottleneck (`spider_syn_dev_tier1`, `val_unseen_paraphrase`, `val_unseen_schema`) **without adding a single parameter** to the `18.86M` student or sacrificing pure-CPU latency.
- **Secondary hypothesis / boundary (`H3` retained):** Because reverse-paraphrasing preserves the existing training SQL/IR skeletons verbatim, we expected **minimal or zero gain** on `val_unseen_skeleton` (unseen compositional SQL structures).
- **Controlled design fixes vs. Entry `006`:**
  1. Restore original `P3a` hyperparameters (`enc_lr=5e-5`, `dec_lr=3e-4`, `dropout=0.10`, `weight_decay=0.01`, `use_aux_linking=False`, no RAT lexical dropout) so teacher data is the sole experimental variable.
  2. Compute the cosine LR schedule against `schedule_epochs=15` for **both** `clean112` and `full131`, stopping `full131` at `clean112`'s `best_epoch` without compressing `total_steps` — eliminating Entry `006`'s premature LR collapse while keeping `spider_dev_tier1` and `spider_syn_dev_tier1` 100% out-of-loop during model selection.

Earlier entries (`001`–`006`) and their checkpoints/ONNX exports remain immutable; new outputs live in `data/teacher_paraphrases_v1/` and `checkpoints/onnx_p3a_h6/`.

---

## 2. Methodology & Artifacts

### 2.1 Environment, Hardware & Versions
- **Teacher inference:** Remote **GX10 (DGX Spark / GB10)** over Tailscale (`http://100.82.97.34:8001/v1`) running `llama-server` with `Inkling-2-Mini-Thinkingless-NVFP4.gguf` (`16.45 GiB`, `-ngl 99`, `4` concurrent slots, `--jinja`, `chat_template_kwargs: {"reasoning_effort": "minimal"}`, `temperature=0.85`).
- **Student training & evaluation:** Local Windows · **NVIDIA GeForce RTX 4090** (BF16 autocast) · Python `3.13.13` · `torch==2.14.1+cu126` · `transformers==5.27.1` · `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0`.
- **Pure-CPU deployment benchmark:** `onnx==1.24.0` · `onnxruntime==1.32.0` (`CPUExecutionProvider`, `intra_op_num_threads=4`, zero GPU).
- **Sealed split:** `data/synthetic_v2/test_sealed.jsonl` remained strictly untouched.

### 2.2 Teacher Generation Pipeline & Operational Discovery
- **Created [`../scripts/generate_teacher_paraphrases.py`](../scripts/generate_teacher_paraphrases.py):**
  - **Operational setup discovery (logged transparently):** An initial `25`-query smoke test failed on **`23/25`** queries because `--jinja` emitted `reasoning_content` tokens by default, exhausting `max_tokens=320` and leaving `content=""`. Inspecting `/props` revealed the Jinja `effort_map` (`{"none": 0.0, "minimal": 0.1, ...}`). Setting `chat_template_kwargs={"reasoning_effort": "minimal"}`, raising `max_tokens = 360 * len(batch_rows) + 400`, and batching up to **`6` same-DB queries per shared schema prompt** immediately raised smoke-test acceptance to **`74/75` (`98.7%`, `0 api_err`)**.
  - **Stratified training-only sampling (`seed=42`):** Selected `1,800` parents strictly from `build_training_corpus`: `1,400` stratified across all `131` Spider train DBs + `400` stratified across Synthetic v2 train domains (`70` variants targeted; accepted rows span `65` unique Synthetic v2 `db_id`s and all `131` Spider train DBs = `196` unique DBs total), packed into `329` batched prompts across `4` concurrent slots.
  - **3 requested styles per parent:** `synonym` (avoids exact table/column names using realistic human synonyms), `conversational` (casual business/analyst phrasing), and `terse` (4–10 word search-bar style).
  - **4-stage deterministic verification gate (plus duplicate/length check):**
    1. Case-insensitive span re-alignment (`_find_span_ci` / `_realign_program`) for every gold `SpanLiteral` (including `LIMIT` spans).
    2. Incremental EBNF + type validation via `PointerIRGrammarMask(schema, len(new_tokens), type_constrained=True).validate_sequence(...)`.
    3. Deterministic SQL compilation via `compile_ir(...)`.
    4. Exact compiled SQL string equality and case-insensitive (for `str`) bound-parameter equivalence against gold (`_params_equivalent`). (`AbstainIR` rows bypass literal/SQL stages and inherit their abstain target verbatim.)

### 2.3 Controlled Student Training (`train_p3a_h6.py`) & ONNX Export
- **Created [`../scripts/train_p3a_h6.py`](../scripts/train_p3a_h6.py):**
  - Identical `P3a` model (`PointerIRModelConfig(mode="pretrained", pretrained_name="google/electra-small-discriminator", d_model=256, d_ff=1024, n_heads=4, n_rat_adapter_layers=2, n_dec_layers=3, dropout=0.10, use_aux_linking=False)` → **`18,859,958`** parameters, all trainable).
  - Optimizer: AdamW (`enc_lr=5e-5`, `dec_lr=3e-4`, `weight_decay=0.01`), `batch_size=32`, `label_smoothing=0.05`, grad clip `1.0`, `seed=42`, cosine schedule over `schedule_epochs=15` (`8%` warmup, `0.05×` floor).
  - **Strict leak-free DB assertions:** Reused the exact `112/19` Spider train DB split (`seed=42`) from Entry `006`, filtering teacher paraphrases for `clean112` to exclude all `19` holdout DBs and asserting every teacher `db_id` belongs to `allowed_full_dbs`.
    - `P3a_H6_clean112_Inkling2Mini`: `9,362` train rows (`4,760` base + `4,602` teacher), early-stopped on `clean_val_sel` (`val_unseen_schema` + `19`-DB holdout).
    - `P3a_H6_full131_Inkling2Mini`: `10,367` train rows (`5,170` base + `5,197` teacher), trained with `schedule_epochs=15` and stopped at `stop_at_epoch=best_epoch` (`3`) — zero `spider_dev` peeking.
- **Reused pre-split ONNX export ([`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py)):** Exported `P3a_H6_full131_Inkling2Mini.pt` to [`../checkpoints/onnx_p3a_h6/`](../checkpoints/onnx_p3a_h6/) with pre-split Q/K/V decoder attention and evaluated runtime `p3a_heads_fp16.npz` casting across `val_iid`, `val_unseen_schema`, `val_unseen_paraphrase`, `spider_dev_tier1`, and `spider_syn_dev_tier1`.

---

## 3. Verification & Results

### 3.1 Teacher Paraphrase Dataset Verification (`data/teacher_paraphrases_v1/`)
Sources: [`../data/teacher_paraphrases_v1/summary.json`](../data/teacher_paraphrases_v1/summary.json) and direct audit of [`../data/teacher_paraphrases_v1/paraphrases.jsonl`](../data/teacher_paraphrases_v1/paraphrases.jsonl) / `done_parents.txt`.

| Metric | Value | Notes |
| --- | ---: | --- |
| `parents_selected` / `parents_completed_this_run` | `1,800` / **`1,753`** | `1,752` unique `parent_id`s yielded ≥1 rewrite (`spider_984` yielded `0`) |
| `elapsed_seconds` (throughput) | **`6,615.9 s`** (`1h50m15.9s`) | `0.265 parents/s` across `4` concurrent slots (`batch_per_prompt=6`) |
| `requested` / **`accepted`** (`%`) | `5,259` / **`5,197` (`98.82%`)** | `1,753 × 3 = 5,259` exact style requests |
| Rejections (`compile` / `lit` / `dup` / `api_err`) | **`0`** / `33` / `29` / `47` | `5,197 + 33 + 29 = 5,259`; `0` compile rejects after literal alignment |
| Breakdown by `source` | `4,119` Spider / `1,078` Synth v2 | `131` Spider train DBs · `65` Synth v2 train `db_id`s (`243` `abstained`) |
| Breakdown by `paraphrase_style` | `1,734` `syn` / `1,727` `conv` / `1,736` `terse` | Balanced across all 3 target registers |
| DB overlap vs. `spider_dev` / `spider_syn_dev` / `val_unseen_schema` | **`0`** / **`0`** / **`0`** | Direct set-intersection audit passed |

### 3.2 Controlled `H6` Student Training Results (RTX 4090, BF16)
Source: [`../data/results/p3a_h6_teacher_results.json`](../data/results/p3a_h6_teacher_results.json), compared against Entry [`004`](004-phase2-neural-pilot-rtx4090.md)/[`005`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) baselines (`P3a`, `P3b`) and Entry [`006`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) Step 1A (`clean112`).

#### Training & Holdout Summary
| Model | Params | Train Rows | Sched / Best Ep | `best_holdout_val_loss` | Train Time (s) | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `P3a` baseline (Entry `004`, partial dev ES)* | `18.86M` | `5,170` | `20` / `—` | `0.3620`* | `500.1` | `2,462.8` |
| *Ref: `P3b` MiniLM baseline (Entry `004`)* | `34.76M` | `5,170` | `20` / `—` | `0.3864`* | `489.7` | `2,572.0` |
| *Ref: Step 1A `clean112` (Entry `006`, leak-free ES)* | `18.86M` | `4,760` | `15` / `6` | `0.3730` | `448.1` | `1,812.2` |
| **`P3a_H6_clean112_Inkling2Mini`** | `18.86M` | `9,362` | `15` / **`3`** | **`0.2858`** | `687.8` | `1,792.6` |
| **`P3a_H6_full131_Inkling2Mini`** | `18.86M` | `10,367` | `15` / **`3`** (fixed) | `—` | `150.8` | `2,464.2` |

*\*Entry `004` used `val_unseen_schema + spider_dev_tier1[:200]`; `clean112` runs in Entries `006`/`007` used the strictly leak-free `val_unseen_schema + 19` Spider train-holdout DBs (`410` rows), making `0.3730 → 0.2858` a strict apples-to-apples improvement (`−0.0872`).*

#### Synthetic v2 Validation (Greedy, 3-Fixture SQLite Execution Grading)
| Model | `val_iid` Exec / Overall | `val_unseen_schema` Exec / Overall (`abs`, `false_abs`, `false_conf`) | `val_unseen_skeleton` Exec (`comp`) | `val_unseen_paraphrase` Exec / Overall (`abs`, `false_abs`, `false_conf`, `comp`) |
| --- | ---: | ---: | ---: | ---: |
| *Ref: `P3a` baseline* | `154/154` **`100.0%`** / `100.0%` | `153/246` `62.20%` / `67.33%` (`90.74%`, `20`, `5`) | `15/90` `16.67%` (`100.0%`) | `61/233` `26.18%` / `37.20%` (`80.00%`, `69`, `12`, `97.95%`) |
| *Ref: `P3b` `34.76M`* | `154/154` **`100.0%`** / `100.0%` | `165/246` `67.07%` / `67.67%` (`70.37%`, `0`, `14`) | `19/90` **`21.11%`** (`100.0%`) | `121/233` `51.93%` / `47.44%` (`30.00%`, `0`, `37`, `94.54%`) |
| **`P3a_H6_clean112`** | `154/154` **`100.0%`** / **`100.0%`** | `169/246` **`68.70%`** / **`73.67%`** (**`96.30%`**, `13`, **`2`**) | `14/90` `15.56%` (`100.0%`) | `123/233` `52.79%` / `61.43%` (**`95.00%`**, `48`, **`3`**, `98.29%`) |
| **`P3a_H6_full131`** | `153/154` `99.35%` / `99.48%` | `170/246` **`69.11%`** / `72.00%` (`85.19%`, **`2`**, `8`) | `15/90` `16.67%` (`98.89%`) | `153/233` **`65.67%`** / **`63.48%`** (`55.00%`, **`3`**, `23`, `90.44%`) |

Key deltas for `P3a_H6_full131`:
- **`val_unseen_paraphrase` exec:** **`+39.49 pp`** vs. baseline `P3a` (`26.18% → 65.67%`) and **`+13.74 pp`** vs. 2× larger `34.76M` `P3b` MiniLM (`51.93% → 65.67%`).
- **`val_unseen_schema` exec:** **`+6.91 pp`** vs. baseline `P3a` (`62.20% → 69.11%`), with `false_abstain` dropping `20 → 2` (and `clean112` hitting **`73.67%` overall** thanks to `96.30%` abstain accuracy and only `2` false-confident errors).
- **`val_unseen_skeleton`:** flat at `16.67%` (`15/90`), matching baseline `P3a` (`15/90`).

#### Spider & Spider-Syn Tier-1 Slices (Greedy & Beam-4 + Compiler Rerank)
| Slice | Model | Greedy Exact (`comp`) | Beam-4 Exact | **Beam-4 + Rerank Exact (`comp`)** | Schema-Link Errs (`%`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` (`583`) | *Ref: `P3a` baseline* | `339` (`58.15%`, `97.26%`) | **`345` (`59.18%`)** | **`346` (`59.35%`, `98.63%`)** | `136` (`23.33%`)* |
| `spider_dev_tier1` (`583`) | `P3a_H6_clean112` | `333` (`57.12%`, `97.77%`) | `337` (`57.80%`) | `341` (`58.49%`, **`99.14%`**) | `137` (`23.50%`) |
| `spider_dev_tier1` (`583`) | **`P3a_H6_full131`** | **`341` (`58.49%`, `98.46%`)** | `340` (`58.32%`) | `342` (`58.66%`, `98.97%`) | `146` (`25.04%`) |
| `spider_syn_dev_tier1` (`570`) | *Ref: `P3a` baseline* | `240` (`42.11%`, `95.26%`) | `244` (`42.81%`) | `246` (`43.16%`, `98.25%`) | `242` (`42.46%`)* |
| `spider_syn_dev_tier1` (`570`) | `P3a_H6_clean112` | `254` (`44.56%`, `93.51%`) | `259` (`45.44%`) | `267` (`46.84%`, `97.54%`) | `212` (`37.19%`) |
| `spider_syn_dev_tier1` (`570`) | **`P3a_H6_full131`** | **`272` (`47.72%`, `96.84%`)** | **`274` (`48.07%`)** | **`278` (`48.77%`, **`98.60%`**)** | **`206` (`36.14%`)** |

*\*Taxonomy caveat (same as Entry `006`): baseline Entry `005` classified **greedy** predictions (`136` Spider, `242` Spider-Syn), whereas `train_p3a_h6.py` classified **Beam-4 + rerank** predictions. Notably, on Spider-Syn, `P3a_H6_full131` cut total schema-linking errors from `242 → 206` (`−36`), slashing `SCHEMA_LINK_TABLE_OR_JOIN` from **`147 → 114`** (`−33`) and `WHERE_COL_LINK_ERROR` from **`18 → 9`** (`−9`), while `SCHEMA_LINK_SELECT_COL` rose slightly `77 → 83`.*

#### Full Beam-4 + Rerank Error Taxonomy (`p3a_h6_teacher_results.json`)
| Category | `clean112` Spider (`583`) | `full131` Spider (`583`) | `clean112` Syn (`570`) | `full131` Syn (`570`) |
| --- | ---: | ---: | ---: | ---: |
| `EXACT_MATCH` | `341` | `342` | `267` | **`278`** |
| `SCHEMA_LINK_SELECT_COL` | `57` | `56` | `76` | `83` |
| `SCHEMA_LINK_TABLE_OR_JOIN` | `57` | `77` | `121` | `114` |
| `WHERE_COL_LINK_ERROR` | `23` | `13` | `15` | `9` |
| `AGG_OR_DISTINCT_ERROR` | `48` | `36` | `29` | `28` |
| `ORDER_OR_LIMIT_ERROR` | `30` | `32` | `24` | `27` |
| `WHERE_OP_ERROR` | `10` | `7` | `9` | `10` |
| `WHERE_LITERAL_SPAN_ERROR` | `6` | `6` | `5` | `5` |
| `MISSING_OR_EXTRA_WHERE` | `2` | `4` | `7` | `3` |
| `SELECT_COL_ORDER_ONLY` | `3` | `4` | `3` | `5` |
| `SEMANTIC_EQUIV_DIFF_IR` | `1` | `0` | `0` | `0` |
| `COMPILER_REJECT:AMBIGUOUS_JOIN_PATH` | `4` | `2` | `5` | `4` |
| `COMPILER_REJECT:INVALID_LITERAL` | `1` | `4` | `7` | `4` |
| `COMPILER_REJECT:NO_JOIN_PATH` | `0` | `0` | `2` | `0` |

### 3.3 Pre-Split `21.39 MB` Pure-CPU ONNX INT8 Champion (`checkpoints/onnx_p3a_h6/`)
Source: [`../data/results/p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json) and direct file-size verification.

- **Dynamic-shape parity (`S=31, T=1`):** `encoder_max_abs_diff = 1.693e-05` (`1.6927719116210938e-05`), `decoder_max_abs_diff = 8.345e-07` (`8.344650268554688e-07`).
- **On-disk bundle sizes (zero GPU, `p3a_heads_fp16.npz` loaded at runtime):**
  - `p3a_encoder_int8.onnx`: `17,019,674 B` (`16.23 MB`) · `p3a_decoder_int8.onnx`: `3,444,861 B` (`3.29 MB`) · `p3a_heads_fp16.npz`: `1,244,116 B` (`1.19 MB`) · `tokenizer/`: `711,761 B` (`0.68 MB`) → **`22,420,412 B`** (`21.38 MiB` exact; **`21.39 MB`** as JSON rounded sum).
  - FP32 bundle (incl. tokenizer): `62,257,928 + 12,953,460 + 2,483,264 + 711,761 = 78,406,413 B` (**`74.77 MB`**).

#### Pure-CPU ONNX Runtime Benchmark (`CPUExecutionProvider`, 4 threads, zero GPU)
| Split | Metric | *Baseline `P3a` INT8 (`21.39 MB`, Entry `006`)* | `H6` ONNX FP32 (`74.77 MB`) | **`H6` ONNX INT8 (`21.39 MB`)** | `enc p50` / `tot p50` / `p95` (INT8) |
| --- | --- | ---: | ---: | ---: | ---: |
| `val_iid` (`154` exec) | Exec / Overall (`comp`) | `154/154` **`100.0%`** / `100.0%` | `153/154` `99.35%` / `99.48%` | `151/154` `98.05%` / `98.45%` (`100.0%`) | `6.08` / **`11.65`** / `23.88 ms` |
| `val_unseen_schema` (`246` exec) | Exec / Overall (`comp`) | `153/246` `62.20%` / `68.00%` | `171/246` `69.51%` / `72.33%` | `174/246` **`70.73%`** / **`73.33%`** (`98.00%`) | `6.06` / **`12.16`** / `25.64 ms` |
| `val_unseen_paraphrase` (`233` exec) | Exec / Overall (`comp`) | `—` *(not run)* | `153/233` **`65.67%`** / `63.48%` | `151/233` **`64.81%`** / `62.46%` (`89.76%`) | `5.89` / **`11.64`** / `21.90 ms` |
| `spider_dev_tier1` (`583`) | Exact IR (`comp`) | `342/583` `58.66%` (`96.23%`) | `340/583` `58.32%` (`98.46%`) | **`344/583` `59.01%`** (**`98.63%`**) | `7.44` / **`14.80`** / `34.89 ms` |
| `spider_syn_dev_tier1` (`570`) | Exact IR (`comp`) | `—` *(not run)* | `271/570` **`47.54%`** (`96.84%`) | `268/570` **`47.02%`** (`96.67%`) | `7.49` / **`14.66`** / `36.84 ms` |

Noteworthy quantization shifts on `H6`:
- `spider_dev_tier1`: INT8 **`+0.69 pp`** over ONNX FP32 (`340 → 344/583`), setting a new pure-CPU single-pass greedy high (`59.01%`, beating even baseline `P3a`'s Entry `006` INT8 `58.66%` and closing within `0.34 pp` of baseline `P3a`'s Beam-4+rerank `59.35%`).
- `val_unseen_schema`: INT8 **`+1.22 pp`** over ONNX FP32 (`171 → 174/246`) and **`+8.53 pp`** over baseline `P3a` INT8 (`62.20% → 70.73%`).
- `val_iid`: Honest minor **`−1.30 pp`** drop (`153 → 151/154`) vs. FP32/ONNX FP32; `spider_syn_dev_tier1` dipped `−0.52 pp` (`271 → 268/570`) and `val_unseen_paraphrase` dipped `−0.86 pp` (`153 → 151/233`).

---

## 4. Discussion & Limitations

1. **Why `H6` succeeded decisively where Step 1A (`006`) stalled:** Keeping architecture, capacity (`18.86M`), and optimizer settings constant — and fixing Entry `006`'s compressed cosine schedule — cleanly isolated **teacher-generated lexical diversity** as the primary lever. The `1.75k`-parent Inkling 2 Mini sample cut holdout loss from `0.3730 → 0.2858`, lifted `val_unseen_paraphrase` by `+39.49 pp`, lifted Spider-Syn Beam-4+rerank by `+5.61 pp`, and improved `val_unseen_schema` ONNX INT8 by `+8.53 pp` with **zero runtime size increase** (`21.39 MB`).
2. **Abstain calibration tradeoff on `full131` (honest finding):** While `P3a_H6_clean112` achieved superb abstention (`95.0%` on `val_unseen_paraphrase`, `96.3%` on `val_unseen_schema`), `P3a_H6_full131` swung toward higher answerable recall (`false_abstain`: `69 → 3` on `val_unseen_paraphrase`, `20 → 2` on `val_unseen_schema`) at the cost of **`abstain_acc_pct` falling `80.0% → 55.0%`** on `val_unseen_paraphrase` (`false_confident: 12 → 23`, `compile_ok_pct: 97.95% → 90.44%`, carrying through to `89.76%` ONNX INT8) and `90.74% → 85.19%` on `val_unseen_schema`. Because only `243/5,197` (`4.7%`) of teacher rewrites were `abstained` rows, doubling answerable paraphrases shifted the empirical class prior toward answering.
3. **Why `val_unseen_skeleton` stayed flat (`16.67%`):** As predicted by `H3`, reverse-paraphrasing existing training queries expands **surface-to-schema lexical coverage** but adds **zero novel SQL AST skeletons**. Structural generalization requires compositional AST/skeleton synthesis, not paraphrasing alone.
4. **Remaining gaps & threats to validity:**
   - Only `1,753/5,170` (`33.9%`) of training parents were paraphrased (`47` `api_err`, `1` zero-yield parent `spider_984`).
   - Single seed (`42`); `val_unseen_schema` remained inside `clean_val_sel` during `clean112` epoch selection (only `spider_dev_tier1`, `spider_syn_dev_tier1`, `val_unseen_skeleton`, and `val_unseen_paraphrase` were 100% out-of-loop).
   - Spider `.sqlite` DBs remain absent locally (`exec_checked = 0` on Spider/Spider-Syn); `p95` latency on Spider/Spider-Syn is `34.9–36.8 ms` without decoder KV caching.

---

## 5. Next Steps / Open Questions

1. **Scale teacher generation to the remaining `~3,400` training parents** (fixing `47` retryable `api_err` rows and **balancing `abstained` teacher rewrites** to match the ~`20%` base prior), then test whether `spider_syn_dev_tier1` crosses `52%+` and whether `abstain_acc` recovers to `≥90%` without hurting answerable recall.
2. **Attack `H3` (`val_unseen_skeleton`, `16.67%`):** Build a grammar-valid **compositional AST / skeleton generator** (multi-predicate conjunctions, `HAVING`, nested/unseen `ORDER`/`GROUP`/`LIMIT` combinations, multi-hop joins) and reverse-verbalize those synthetic skeletons with `Inkling-2-Mini-Thinkingless` on GX10.
3. **Abstain recalibration / temperature scaling & selective Beam-4:** Sweep the `<ABSTAIN>` logit threshold on `clean_val_sel` (zero dev peeking) to fix `full131`'s `55.0%` paraphrase abstention dip, and evaluate fallback Beam-4 + compiler reranking solely on the `1.4%–3.3%` of ONNX INT8 queries that fail greedy compilation.
4. **Execution grading & multi-seed freeze:** Confirm gains across ≥3 seeds, obtain Spider `.sqlite` databases for real execution grading, and keep `test_sealed.jsonl` locked until final model freeze.
