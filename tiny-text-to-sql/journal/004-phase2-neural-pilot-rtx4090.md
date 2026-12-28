# Journal Entry #004 — Phase 2 Neural Pilot (`P1`, `P2`, `P3a`, `P3b` vs. `P0`) on RTX 4090

| Field | Value |
| --- | --- |
| **Entry ID** | `004` |
| **Date** | `2026-12-26` (pilot completed `2026-12-27T05:20:45Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 2 Neural Pilot (~`19M`–`35M` params; `P1`–`P3b` vs. `P0`) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — `P3a_PointerIR_19M_ELECTRA` (`18.86M`, ~`17.99 MB` INT8) reached `100.00%` `val_iid` exec, `58.15%` Spider dev IR exact (`339/583`), and `42.11%` Spider-Syn dev IR exact (`240/570`); `H1-v2`, `H5`, and `H3` confirmed (with noted caveats) |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`../../AGENTS.md`](../../AGENTS.md) · [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) · [`../v2/README.md`](../v2/README.md) |
| **Implementation artifacts** | [`../tiny_text_to_sql/models/__init__.py`](../tiny_text_to_sql/models/__init__.py) · [`../tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py) · [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) · [`../tiny_text_to_sql/models/direct_sql_model.py`](../tiny_text_to_sql/models/direct_sql_model.py) · [`../tiny_text_to_sql/models/tokenization.py`](../tiny_text_to_sql/models/tokenization.py) · [`../scripts/run_pilot.py`](../scripts/run_pilot.py) · [`../scripts/prefetch_pilot_assets.py`](../scripts/prefetch_pilot_assets.py) |
| **Data & result artifacts** | [`../data/results/pilot_results.json`](../data/results/pilot_results.json) · [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json) · [`../data/spider_v1_slice/spider_train_coverage.json`](../data/spider_v1_slice/spider_train_coverage.json) · [`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json) · [`../checkpoints/pilot/`](../checkpoints/pilot/) |

---

## Abstract

We executed the Phase 2 neural pilot comparing four compact encoder–decoder architectures (`P1` direct-SQL scratch `27.92M`, `P2` Pointer-IR scratch `29.18M`, `P3a` pretrained `ELECTRA-small` + RAT adapter + Pointer-IR `18.86M`, and `P3b` pretrained `all-MiniLM-L6-v2` + RAT adapter + Pointer-IR `34.76M`) against the Entry #003 zero-parameter floor (`P0`) on an RTX 4090 using `5,170` combined training examples (`1,366` `synthetic_v2` + `3,804` DB-disjoint `spider_train_tier1`). At matched scratch capacity (`~28–29M`), Pointer-IR (`P2`) decisively outperformed unconstrained greedy Direct SQL (`P1`) across unseen schemas (`46.75%` vs. `0.00%` `val_unseen_schema` exec; `29.33%` Spider dev IR exact vs. `0.51%` SQL EM) while cutting `p50` decode latency `~2.6×`. Adding tiny pretrained encoders amplified generalization dramatically: `P3a` (`18.86M`, `35%` smaller than `P2`) reached **`100.00%`** `val_iid` exec (`154/154`), **`58.15%`** Spider dev IR exact (`339/583`), and **`42.11%`** Spider-Syn dev IR exact (`240/570`), while `P3b` (`34.76M`) excelled on terse synthetic shifts (`67.07%` `val_unseen_schema` exec; `51.93%` vs. `26.18%` on `val_unseen_paraphrase`) yet trailed `P3a` on Spider (`-4.81 pp`) and Spider-Syn (`-6.15 pp`). All neural models remained weak on held-out compositional skeletons (`val_unseen_skeleton`: `0.00%`–`21.11%` vs. `P0` `47.78%`), confirming **`H3`**, while `P3a`/`P3b` divergence revealed a stark abstention-calibration and depth-vs.-embedding tradeoff.

---

## 1. Research Context & Hypotheses

Following [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md), this pilot directly tests three core v2 hypotheses from [`../v2/README.md`](../v2/README.md) while keeping Entries #001–#003, `data/synthetic_v1/`, and `data/synthetic_v2/test_sealed.jsonl` (`306` examples) strictly immutable/untouched:

- **`H1-v2` (Pointer-IR vs. Direct SQL at matched `~28–29M` scratch budget):** Does constrained dynamic Pointer-IR decoding (`P2`) outperform direct BPE SQLite generation (`P1`) on the exact same `FactorizedRATEncoder` backbone? *Scope caveat:* `P1` used **unconstrained** greedy decoding rather than CFG/PICARD-constrained SQL (Section 4.1).
- **`H5` (Pretrained lexical grounding dominates unseen-schema & synonym generalization):** Given Entry #003's finding that lexical shift collapsed `P0` (`61.04%` → `9.87%` on `style_C_synonym`; `-18.12 pp` table-set on Spider-Syn), do tiny pretrained encoders (`P3a`: `google/electra-small-discriminator`; `P3b`: `sentence-transformers/all-MiniLM-L6-v2`) paired with a lightweight 2-layer RAT-SQL adapter outperform a larger from-scratch RAT-SQL encoder (`P2`)?
- **`H3` (Compositional skeleton generalization barrier):** Even at near-`100%` IID accuracy, do compact neural decoders fail to compose held-out structural combinations (`S07_groupby_top_k`, `S10_join3_multihop`) in `val_unseen_skeleton`?

---

## 2. Methodology & Artifacts

### 2.1 Hardware & Software Environment
- **OS / GPU:** Windows · **NVIDIA GeForce RTX 4090** (`24,564 MiB` VRAM, driver `621.24`)
- **Isolated `.venv`:** Python `3.13.13` · `torch==2.14.1+cu126` (BF16 autocast) · `transformers==5.27.1` · `tokenizers==0.23.3` · `safetensors==0.8.0` · `huggingface-hub==2.8.0` · SQLite `3.50.4`
- **Determinism & training hyperparameters:** `seed=42`, `epochs=20`, `batch_size=32`, AdamW (`weight_decay=0.01`), cosine LR schedule (`8%` linear warmup, `0.05×` floor), `label_smoothing=0.05` (train; `0.0` on val selection), gradient norm clip `1.0`.
  - Scratch models (`P1`, `P2`): `lr=3e-4` across all parameters.
  - Pretrained hybrids (`P3a`, `P3b`): differential LR — **`5e-5`** on `encoder.backbone.*`, **`3e-4`** on projection / RAT adapter / decoder / pointer heads.

### 2.2 Training Data, Provenance & Leakage Controls
- **Spider train ingestion (`train_spider.json`, `taoyds/spider`, CC BY-SA 4.0):** `24,928,884` bytes, `7,000` entries, SHA-256 `c43d0d72e59e1a9e1a60837da9bf70d5a6277226bdb7f634d544f380646f527a` ([`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json)).
- **Spider train Tier-1 coverage** ([`../data/spider_v1_slice/spider_train_coverage.json`](../data/spider_v1_slice/spider_train_coverage.json), `7,000` total, `exec_checked = 0`):

| Category | Count | Share |
| --- | ---: | ---: |
| `SUPPORTED_TIER1` *(used in training)* | **`3,804`** | **`54.34%`** |
| `SUPPORTED_TIER1_UNALIGNED_LIT` *(excluded)* | `151` | `2.16%` |
| `EXCLUDED_ENVELOPE` | `645` | `9.21%` |
| `EXCLUDED_UNPROJECTED_ORDER_AGG` | `512` | `7.31%` |
| `EXCLUDED_TIER2_SUBQUERY` | `467` | `6.67%` |
| `EXCLUDED_OOS_SET_OP` | `452` | `6.46%` |
| `EXCLUDED_TIER2_HAVING` | `351` | `5.01%` |
| `EXCLUDED_COMPILER_REJECT` | `231` | `3.30%` |
| `EXCLUDED_TIER2_OR` | `169` | `2.41%` |
| `EXCLUDED_EXPLICIT_GROUPBY` | `121` | `1.73%` |
| `EXCLUDED_TIER2_BETWEEN_OR_NOT` | `52` | `0.74%` |
| `EXCLUDED_TIER2_ARITHMETIC` | `18` | `0.26%` |
| `EXCLUDED_SELF_JOIN` | `16` | `0.23%` |
| `EXCLUDED_COL_TO_COL_PRED` | `11` | `0.16%` |
| **Total (`SUPPORTED_TIER1` + unaligned = `3,955` / `56.50%`)** | **`7,000`** | **`100.00%`** |

- **Grammar recall & DB disjointness verification (re-verified read-only):**
  - `PointerIRGrammarMask(..., type_constrained=True).validate_sequence` passed **`3,804/3,804` (`100.0%` recall, `0` rejected)** on `spider_train_tier1.jsonl`.
  - Schema overlap across `131` `spider_train_tier1` DBs vs. `20` `spider_dev_tier1` DBs and `20` `spider_syn_dev_tier1` DBs: **`0` overlap** (also asserted at runtime in `build_training_corpus`).
- **Combined training corpus:** **`5,170` examples** (`1,366` `synthetic_v2` train + `3,804` `spider_train_tier1`). Note: `spider_train_tier1` rows have `abstained=False`.
- **Max expanded Pointer-IR length** (`expand_ir_tokens`, splitting `LIT_SPAN(s,e)` into 3 tokens): **`21`** (`spider_train_tier1`: `21`; `spider_dev_tier1`: `18`; `spider_syn_dev_tier1`: `18`; all 5 non-sealed `synthetic_v2` splits: `16`).
- **Tokenizer leakage guard:** `CustomBPETokenizer` (`P1`/`P2`) was trained strictly on training questions, training `direct_sql_target`, and training `schema.describe_indices()` (`ByteLevel`, target `8,192`, `min_frequency=1`), producing **`vocab_size = 7,982`** (`checkpoints/pilot/bpe_train_only.json`, `543,027` bytes). Zero val/test text touched.
- **Sealed split:** `data/synthetic_v2/test_sealed.jsonl` (`306` examples) remained strictly unopened and untouched.

### 2.3 Architectures & Exact Parameter Accounting

All Pointer-IR models share a **`54`-token** closed `FIXED_IR_VOCAB` (`<= 64` spec budget), **`16`** RAT-SQL discrete relation IDs (`NUM_RAT_RELATIONS = 16`, covering question-internal, table↔column, same-table, PK/FK, and exact/stem/substring lexical links), dynamic anchor banks (`@T*`, `@C*`, `@FK*`, question tokens), and `PointerIRGrammarMask` (`type_constrained=True`) greedy decoding (`max_steps=48`). `P1` reuses the exact `FactorizedRATEncoder` with a weight-tied factorized LM head decoding BPE SQLite strings (`max_steps=120`, unconstrained greedy).

| Model | Backbone / Mode | Layers (`enc + rat / dec`) | `d_model` / `d_ff` / `heads` | Total Params | Emb / Enc / Dec / Heads | FP32 Ckpt | Est. FP16 / INT8 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| **`P0`** | Lexical + char-3-gram heuristic | — | — | `0` | — | — | — |
| **`P1`** (`P1_DirectSQL_30M_Scratch`) | Scratch `FactorizedRATEncoder` + Direct SQL (`emb=192`, BPE `7,982`) | `8 / 5` | `384 / 1536 / 6` | **`27,919,872`** | `1.82M / 14.20M / 11.83M / 0.07M` | `106.57 MB` | `53.25 / 26.63 MB` |
| **`P2`** (`P2_PointerIR_30M_Scratch`) | Scratch `FactorizedRATEncoder` + Pointer-IR (`emb=192`, BPE `7,982`) | `8 / 5` | `384 / 1536 / 6` | **`29,180,982`** | `1.78M / 14.20M / 11.83M / 1.37M` | `111.39 MB` | `55.66 / 27.83 MB` |
| **`P3a`** (`P3a_PointerIR_19M_ELECTRA`) | `google/electra-small-discriminator` (`emb=128`, WordPiece `30,522`) + RAT + Pointer-IR | `12 + 2 / 3` | `256 / 1024 / 4` | **`18,859,958`** | `4.02M / 11.06M / 3.16M / 0.62M` | `72.05 MB` | `35.97 / 17.99 MB` |
| **`P3b`** (`P3b_PointerIR_34M_MiniLM`) | `sentence-transformers/all-MiniLM-L6-v2` (unfactorized, WordPiece `30,522`) + RAT + Pointer-IR | `6 + 2 / 3` | `384 / 1536 / 6`* | **`34,759,926`** | `11.94M / 14.34M / 7.10M / 1.37M` | `132.67 MB` | `66.30 / 33.15 MB` |

*\*Actual HF backbone config inspected from `data/hf_cache`: `all-MiniLM-L6-v2` uses `num_attention_heads=12`, `hidden_size=384`, `num_hidden_layers=6`, `vocab_size=30,522`; the `6` heads listed above apply to the 2-layer RAT adapter and 3-layer decoder. Note also that `pilot_results.json` records unused `PointerIRModelConfig` dataclass defaults (`vocab_size=16384`, `emb_dim=192`, `n_enc_layers=8`) inside `P3a`/`P3b` `config` dicts when `mode="pretrained"`.*

### 2.4 Operational Issue Encountered & Fixed Mid-Pilot
- **Crash on first combined run:** `P1` and `P2` trained and saved checkpoints cleanly (`checkpoints/pilot/P1_DirectSQL_30M_Scratch.pt` = `111,746,442` B; `P2_PointerIR_30M_Scratch.pt` = `116,796,440` B), but `P3a` crashed at `model.train()` because `transformers 5.27.1` attempted a remote Hugging Face Hub lookup to `kernels-community/activation` inside the offline environment.
- **Fix applied:** Passed `use_kernels=False` to `AutoModel.from_pretrained(...)` and called `backbone.set_use_kernels(False)` in [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py), set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `USE_KERNELS=0` in [`../scripts/run_pilot.py`](../scripts/run_pilot.py), and added incremental JSON persistence after each model.
- **Resume & merge:** Ran `--models P3a P3b` (`19m52s` total on RTX 4090: `P3a` `500.1s` / `2,462.8 MiB` peak VRAM, `P3b` `489.7s` / `2,572.0 MiB` peak VRAM), then merged re-evaluated metrics from the saved `P1` and `P2` checkpoints (`6m34s`) into [`../data/results/pilot_results.json`](../data/results/pilot_results.json).
- **Missing telemetry note:** `train_seconds` and `peak_vram_mb` were **not** preserved on disk for `P1` and `P2` from the interrupted initial run; only their saved checkpoints, `best_val_loss`, and exact re-evaluated test metrics are recorded in `pilot_results.json`.

### 2.5 Files Created / Modified
- **Created:** `tiny_text_to_sql/models/{__init__.py, encoding.py, pointer_ir_model.py, direct_sql_model.py, tokenization.py}`, `scripts/run_pilot.py`, `scripts/prefetch_pilot_assets.py`, `checkpoints/pilot/{bpe_train_only.json, P1_DirectSQL_30M_Scratch.pt, P2_PointerIR_30M_Scratch.pt, P3a_PointerIR_19M_ELECTRA.pt, P3b_PointerIR_34M_MiniLM.pt}`, `data/results/pilot_results.json`, `data/spider_v1_slice/{spider_train_tier1.jsonl, spider_train_coverage.json}`.
- **Updated:** `data/raw/spider/PROVENANCE.json` (added `train_spider.json` entry).

---

## 3. Verification & Results

Sources: [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json) and [`../data/results/pilot_results.json`](../data/results/pilot_results.json). `test_sealed.jsonl` was **NOT** opened or evaluated.

### 3.1 Training Convergence & Footprint Summary

| Model | Params | `best_val_loss` | Train Time (s) | Peak VRAM (MiB) | FP32 Ckpt (MB) | Est. INT8 (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P1_DirectSQL_30M_Scratch` | `27,919,872` | `4.2824` | *not saved* | *not saved* | `106.57` | `26.63` |
| `P2_PointerIR_30M_Scratch` | `29,180,982` | `0.6628` | *not saved* | *not saved* | `111.39` | `27.83` |
| `P3a_PointerIR_19M_ELECTRA` | `18,859,958` | **`0.3620`** | `500.1` | `2,462.8` | **`72.05`** | **`17.99`** |
| `P3b_PointerIR_34M_MiniLM` | `34,759,926` | `0.3864` | `489.7` | `2,572.0` | `132.67` | `33.15` |

### 3.2 Synthetic v2 Validation (3-Fixture SQLite Execution Grading)

#### A. `val_iid` (`194` total: `154` exec, `40` abstain)

| Model | Overall | Exec Acc | Abstain Acc | False Abs / Conf | IR Exact | Compile / Policy OK | Mask Valid | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0` | `69.07%` | `94/154` (`61.04%`) | `40/40` (`100.00%*`) | `0 / 0` | `110` | `100.00%` | `100.00%` | `0.302 / 0.437` |
| `P1` | `89.18%` | `133/154` (`86.36%`) | `40/40` (`100.00%`) | `—` | `—` | `100.00%` (policy) | `—` | `128.76 / 309.74` |
| `P2` | `98.45%` | `151/154` (`98.05%`) | `40/40` (`100.00%`) | `0 / 0` | `190` | `100.00%` | `100.00%` | `44.46 / 71.37` |
| **`P3a`** | **`100.00%`** | **`154/154` (`100.00%`)** | **`40/40` (`100.00%`)** | `0 / 0` | **`194`** | `100.00%` | `100.00%` | `39.76 / 66.81` |
| **`P3b`** | **`100.00%`** | **`154/154` (`100.00%`)** | **`40/40` (`100.00%`)** | `0 / 0` | **`194`** | `100.00%` | `100.00%` | `32.77 / 53.96` |

#### B. `val_unseen_schema` (`300` total: `246` exec, `54` abstain) — *partially used in `best_val_loss` selection*

| Model | Overall | Exec Acc | Abstain Acc | False Abs / Conf | IR Exact | Compile / Policy OK | Mask Valid | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0` | `56.00%` | `114/246` (`46.34%`) | `54/54` (`100.00%*`) | `0 / 0` | `139` | `100.00%` | `100.00%` | `0.303 / 0.448` |
| `P1` | `11.00%` | `0/246` (`0.00%`) | `33/54` (`61.11%`) | `—` | `—` | `93.00%` (policy) | `—` | `131.72 / 219.08` |
| `P2` | `50.33%` | `115/246` (`46.75%`) | `36/54` (`66.67%`) | `2 / 16` | `136` | `85.67%` | `100.00%` | `48.91 / 74.39` |
| `P3a` | `67.33%` | `153/246` (`62.20%`) | **`49/54` (`90.74%`)** | **`20` / `5`** | **`196`** | **`99.67%`** | `100.00%` | `36.65 / 58.24` |
| **`P3b`** | **`67.67%`** | **`165/246` (`67.07%`)** | `38/54` (`70.37%`) | **`0` / `14`** | **`196`** | `98.00%` | `100.00%` | `40.24 / 69.14` |

#### C. `val_unseen_skeleton` (`90` total: `90` exec, `0` abstain; `S07_groupby_top_k`, `S10_join3_multihop`)

| Model | Overall | Exec Acc | False Abs / Conf | IR Exact | Compile / Policy OK | Mask Valid | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`P0`** | **`47.78%`** | **`43/90` (`47.78%`)** | `0 / 0` | **`43`** | `100.00%` | `100.00%` | `0.359 / 0.461` |
| `P1` | `0.00%` | `0/90` (`0.00%`) | `—` | `—` | `100.00%` (policy) | `—` | `138.38 / 199.74` |
| `P2` | `1.11%` | `1/90` (`1.11%`) | `1 / 0` | `0` | **`28.89%`** | `100.00%` | `50.18 / 73.51` |
| `P3a` | `16.67%` | `15/90` (`16.67%`) | `0 / 0` | `15` | `100.00%` | `100.00%` | `40.18 / 49.34` |
| `P3b` | `21.11%` | `19/90` (`21.11%`) | `0 / 0` | `19` | `100.00%` | `100.00%` | `49.11 / 62.26` |

#### D. `val_unseen_paraphrase` (`293` total: `233` exec, `60` abstain; `style_C_synonym`)

| Model | Overall | Exec Acc | Abstain Acc | False Abs / Conf | IR Exact | Compile / Policy OK | Mask Valid | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0` | `28.33%` | `23/233` (`9.87%`) | `60/60` (`100.00%*`) | `0 / 0` | `71` | `100.00%` | `100.00%` | `0.284 / 0.403` |
| `P1` | `22.53%` | `66/233` (`28.33%`) | `0/60` (`0.00%`) | `—` | `—` | `79.52%` (policy) | `—` | `130.56 / 178.38` |
| `P2` | `8.87%` | `25/233` (`10.73%`) | `1/60` (`1.67%`) | `30 / 42` | `19` | `75.77%` | `100.00%` | `49.71 / 72.83` |
| `P3a` | `37.20%` | `61/233` (`26.18%`) | **`48/60` (`80.00%`)** | **`69` / `12`** | `77` | **`97.95%`** | `100.00%` | `21.71 / 41.05`† |
| **`P3b`** | **`47.44%`** | **`121/233` (`51.93%`)** | `18/60` (`30.00%`) | **`0` / `37`** | **`125`** | `94.54%` | `100.00%` | `35.26 / 59.51` |

*\*`P0` `100.00%` synthetic abstention is a regex-template artifact (Entry #003, Section 4.1).*  
*†`P3a`'s lower `p50` (`21.71 ms`) on `val_unseen_paraphrase` reflects early termination on `48 + 69 = 117` abstained outputs (`<BOS> <ABSTAIN_*> <EOS>`).*

### 3.3 Real Spider & Spider-Syn Tier-1 Slices (AST / Component Metrics; No Local SQLite DBs)

`abstained_count = 0` for `P2`, `P3a`, and `P3b` on both slices. Note `P1` reports normalized SQL exact match (`_normalize_sql_for_em`), not Pointer-IR exact match.

| Slice | Model | Total | Exact Match (`IR` / `SQL*`) | Select Agg | Select Col | Table Set | Compile / Policy OK | Mask Valid | p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` | `P0` | `583` | `102` (`17.50%`) | `49.74%` | `37.39%` | `66.72%` | `98.80%` | `100.00%` | `0.313 / 0.810` |
| `spider_dev_tier1` | `P1*` | `583` | `3` (`0.51%*`) | `—` | `—` | `—` | `100.00%` (policy) | `—` | `110.41 / 222.38` |
| `spider_dev_tier1` | `P2` | `583` | `171` (`29.33%`) | `77.53%` | `55.75%` | `65.18%` | `91.60%` | `100.00%` | `44.30 / 61.11` |
| `spider_dev_tier1` | **`P3a`** | `583` | **`339` (`58.15%`)** | **`85.93%`** | **`82.16%`** | **`87.14%`** | `97.26%` | `100.00%` | `34.34 / 48.44` |
| `spider_dev_tier1` | `P3b` | `583` | `311` (`53.34%`) | `84.91%` | `78.04%` | `81.82%` | `98.63%` | `100.00%` | `31.98 / 44.40` |
| `spider_syn_dev_tier1` | `P0` | `570` | `62` (`10.88%`) | `48.77%` | `29.82%` | `48.60%` | `96.32%` | `100.00%` | `0.322 / 0.850` |
| `spider_syn_dev_tier1` | `P1*` | `570` | `1` (`0.18%*`) | `—` | `—` | `—` | `100.00%` (policy) | `—` | `112.49 / 250.23` |
| `spider_syn_dev_tier1` | `P2` | `570` | `100` (`17.54%`) | `77.37%` | `41.58%` | `49.65%` | `89.30%` | `100.00%` | `44.31 / 59.35` |
| `spider_syn_dev_tier1` | **`P3a`** | `570` | **`240` (`42.11%`)** | **`83.86%`** | **`68.07%`** | **`69.47%`** | `95.26%` | `100.00%` | `34.58 / 47.24` |
| `spider_syn_dev_tier1` | `P3b` | `570` | `205` (`35.96%`) | `81.75%` | `63.68%` | `68.77%` | `96.49%` | `100.00%` | `31.02 / 44.77` |

- **Spider → Spider-Syn robustness drop (exact IR):** `P0` `-6.62 pp` (`17.50%` → `10.88%`), `P2` `-11.79 pp` (`29.33%` → `17.54%`), `P3a` `-16.04 pp` (`58.15%` → `42.11%`), `P3b` `-17.38 pp` (`53.34%` → `35.96%`). Notice `P3a` maintains a **`+6.15 pp`** edge over `P3b` on Spider-Syn (`42.11%` vs. `35.96%`) and **`+4.81 pp`** on Spider (`58.15%` vs. `53.34%`).

---

## 4. Discussion & Limitations

1. **CRITICAL — Partial in-loop early stopping on `spider_dev_tier1[:200]`:** In [`../scripts/run_pilot.py`](../scripts/run_pilot.py) (line 403 / `train_and_eval_direct_sql_model`), `val_sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(spider_dev_rows[:200])` was used for epoch-level `best_val_loss` checkpoint selection. Consequently, `val_unseen_schema` and the first `200` rows of `spider_dev_tier1` are **partially in-loop for early stopping** (though never trained on via gradients). By contrast, `spider_dev_tier1[200:]`, `spider_syn_dev_tier1`, `val_unseen_skeleton`, `val_unseen_paraphrase`, and `test_sealed.jsonl` were strictly outside checkpoint selection. Future runs should carve a dedicated DB-disjoint dev-selection split from `spider_train_tier1` so `spider_dev_tier1` remains `100%` held out.
2. **CRITICAL — Unconstrained `P1` vs. grammar-masked `P2` (`H1-v2` caveat):** `P1` used *unconstrained* greedy SQL decoding (no CFG/PICARD mask), which accounts for policy violations on `val_unseen_paraphrase` (`79.52%`) and `val_unseen_schema` (`93.00%`) and makes strict SQL EM on Spider/Spider-Syn (`0.51%` / `0.18%`) harder than Pointer-IR exact match (e.g., alias/formatting drift). Nevertheless, `P1`'s `0/246` (`0.00%`) execution accuracy on `val_unseen_schema` and `86.36%` → `98.05%` gap on `val_iid` demonstrate a massive structural disadvantage for unconstrained direct BPE SQL at `~28–29M` scratch scale; a CFG-constrained Direct-SQL ablation remains necessary before claiming Pointer-IR beats *constrained* SQL (`IR_SPEC.md` Section 6).
3. **Why did `18.86M` `P3a` (`ELECTRA-small`) beat `34.76M` `P3b` (`all-MiniLM-L6-v2`) on Spider (`+4.81 pp`) and Spider-Syn (`+6.15 pp`), yet lose by `-25.75 pp` on `val_unseen_paraphrase`?** Two interacting mechanisms are directly visible in the data:
   - **Depth & token-level pretraining vs. unfactorized sentence embeddings:** `ELECTRA-small` allocates **`12` Transformer layers** with factorized embeddings (`4.02M` emb, `128`-dim, `30,522` vocab) pretrained via token-level replaced-token detection—ideal for fine-grained column/table/operator alignment across unseen multi-table schemas (`87.14%` tbl, `82.16%` col on Spider). `all-MiniLM-L6-v2` spends **`11.94M` params (34% of the model!) on embeddings** and has only **`6` backbone layers**, distilled for sentence-level semantic similarity—giving it a strong boost on terse synonym paraphrases in `synthetic_v2` (`val_unseen_paraphrase`: `121/233` vs. `61/233`; `val_unseen_schema`: `165/246` vs. `153/246`).
   - **Asymmetric abstention bias confounds synthetic exec accuracy:** On `val_unseen_paraphrase`, `P3a` emitted **`69` false abstentions** (`69/233 = 29.61%` of executable queries; `48/60 = 80.00%` abstain recall), while `P3b` emitted **`0` false abstentions** across *every* split (only `18/60 = 30.00%` abstain recall). Similarly on `val_unseen_schema`, `P3a` had `20` false abstentions (`90.74%` abstain acc) vs. `0` for `P3b` (`70.37%` abstain acc). Arithmetic note: on non-abstained executable queries (`164` on `val_unseen_paraphrase`, `226` on `val_unseen_schema`), `P3a` answered `61/164` (`37.20%`) and `153/226` (`67.70%`)—never extrapolating to the abstained items, this proves that **raw single-threshold accuracy conflates abstention calibration with parsing ability**. Risk–coverage curves over `<ABSTAIN_*>` probability/margin are required.
4. **Confirmed compositional generalization barrier (`H3`):** Both `P3a` and `P3b` hit **`100.00%` (`194/194` exact IR)** on `val_iid`, yet fell to **`16.67%`** (`P3a`) and **`21.11%`** (`P3b`) on held-out `S07_groupby_top_k` & `S10_join3_multihop` (`val_unseen_skeleton`), trailing heuristic `P0` (`47.78%`). Meanwhile `P2` hit `1.11%` with only `28.89%` `compile_ok_pct` (likely disconnected table predictions), confirming Entry #003's observation that grammar validity (`100.00%`) does not guarantee FK-connected join paths.
5. **Other minor limitations & threats to validity:**
   - **Missing `P1`/`P2` training telemetry:** `train_seconds` and `peak_vram_mb` were lost on the interrupted first run before incremental saving was added.
   - **Spider `.sqlite` DBs still absent:** All Spider/Spider-Syn metrics remain AST/component checks (`exec_checked = 0`); semantic equivalence is undercounted relative to execution accuracy.
   - **Single seed (`42`) & single training run:** No multi-seed variance bounds yet; small differences (`P3b` `67.67%` vs. `P3a` `67.33%` overall on `val_unseen_schema`) should not be over-interpreted.
   - **`P3a`/`P3b` `asdict(cfg)` logging quirk:** Unused dataclass defaults (`vocab_size=16384`, `emb_dim=192`, `n_enc_layers=8`) are serialized in `pilot_results.json` for pretrained runs; actual HF architectures are documented in Section 2.3.
   - **Minor `encoding.py` truncation & `P1` `abstain_acc` edge cases:** `encode_example` caps `max_seq_len=384` (padding rare overflow anchors to the last position); `P1`'s `abstain_acc_pct` reports `0.00%` on `val_unseen_paraphrase` (`0/60`) and `100.00%` on `val_iid` (`40/40`) without separating `false_abstain`/`false_confident` fields in its JSON block.

---

## 5. Next Steps / Open Questions

1. **Fix validation hygiene before Phase 3 sweeps:** Hold out a DB-disjoint dev-selection split from `spider_train_tier1` (e.g., 10–15 DBs) so `spider_dev_tier1` (`583`) is `100%` out-of-loop, and log actual HF backbone fields instead of unused dataclass defaults in `pilot_results.json`.
2. **Threshold / risk–coverage calibration (`P3a` vs. `P3b`):** Sweep `<ABSTAIN_*>` logit bias / confidence threshold on `val_unseen_schema` and `val_unseen_paraphrase` to decouple abstention conservativeness (`69` false abstentions in `P3a`) from semantic parsing accuracy, and report risk–coverage AUC.
3. **Architecture ablation — why `ELECTRA-small` won Spider:** Test **(a)** `P3c`: `microsoft/deberta-v3-xsmall` or `ELECTRA-base` / contrastive-pretrained 12-layer encoder (combining depth + contrastive lexical grounding), **(b)** **value/schema-linking features** beyond stem match, and **(c)** **`P1` + CFG/PICARD-constrained decoding** to close the `H1-v2` fairness gap.
4. **Download Spider `.sqlite` DBs & evaluate real execution accuracy:** Replace AST-only exact-IR scoring on `spider_dev_tier1` (`583`) and `spider_syn_dev_tier1` (`570`) with genuine SQLite execution grading.
5. **Address `H3` & FK-connectivity:** Prototype FK-reachability lookahead inside `PointerIRGrammarMask` (testing whether it lifts `P2` `compile_ok` from `28.89%`/`85.67%`/`91.60%` and `P3a`/`P3b` from `95.26%`–`98.63%` toward `100%`), and add targeted compositional augmentation (or synthetic-to-Spider curriculum) for `ORDER BY` + `GROUP BY` + 3-hop joins.
6. **Multi-seed verification & quantization check:** Re-run the winning Phase 3 candidate across `3` seeds, verify INT8 quantization (`~18 MB` target for `P3a`) preserves accuracy and latency on CPU/target edge hardware, and keep `test_sealed.jsonl` locked until final model freeze.
