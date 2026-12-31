# Journal Entry #015 — Phase 5 (`H8`): Live SQLite Value Grounding & Execution-Verified GRPO (`RLVR`)

| Field | Value |
| --- | --- |
| **Entry ID** | `015` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 5 — `H8` Value Grounding & Execution-Verified RLVR (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (Zero Weight Bloat; Sealed Test Frozen)** — Extracted all **`166`** official Spider `.sqlite` DBs (`131` train / `20` dev, strictly disjoint, SHA-256 verified), added `<2 ms` SQLite Value Grounding (`+64 bytes` RAT edges `16`/`17`), and ran SFT → 2-round Execution-Verified **GRPO** → pruned `13.07M` KD. **`P3a_H8_GRPO_19M`** (`21.39 MB` INT8 CPU, **`0.00 MB`** growth): **`71.70%`** Spider Dev EX (`20.10 ms` p50 CPU) / **`73.58%`** EG-Beam-4 (`68.67%` `p150` = **`88.0%`** of `26.4B` `Inkling-2-Mini`), **`61.40%`** EG-Beam-4 Spider-Syn EX, **`95.56%`** `val_unseen_skeleton` (**`+17.78 pp` over `26.4B` LLM!**), and **`99.0% / 94.0%`** cross-schema safety. **`S4_H8_13M_KD`** (`14.95 MB` INT8 CPU): **`62.26%`** Spider Dev EX (`11.38 ms` p50 CPU) / **`66.90%`** EG-Beam-4, **`90.00%`** `val_unseen_skeleton`, **`77.33%`** `val_unseen_schema`. Documented trade-offs: GRPO false abstentions on `val_unseen_paraphrase` (`fa: 35 → 63`, overall `72.01% → 64.51%`) and INT8 dynamic-quantization paraphrase dip on GRPO (`63.48% → 57.68%`). **`test_sealed.jsonl` remained untouched.** |
| **Prior entries & capstone** | [`014`](014-final-sealed-test-capstone-evaluation.md) (Final Sealed-Test Capstone, untouched) · [`013`](013-phase4-h7-compiler-v11-compositional-h3-breakthrough.md) (`H7` baseline) · [`v2/REPORT.md`](../v2/REPORT.md#L161-L176) (Phase 5 H8 Addendum) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core Python artifacts** | [`../tiny_text_to_sql/value_grounding.py`](../tiny_text_to_sql/value_grounding.py) · [`../tiny_text_to_sql/execution_rerank.py`](../tiny_text_to_sql/execution_rerank.py) · [`../tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py) · [`../tiny_text_to_sql/models/pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py) · [`../tests/test_value_grounding.py`](../tests/test_value_grounding.py) |
| **Scripts & web demo** | [`../scripts/train_h8_value_rlvr.py`](../scripts/train_h8_value_rlvr.py) · [`../scripts/export_p3a_onnx.py`](../scripts/export_p3a_onnx.py) · [`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../web-demo/engine/value_grounding.js`](../web-demo/engine/value_grounding.js) · [`../web-demo/engine/encoding.js`](../web-demo/engine/encoding.js) · [`../web-demo/worker.js`](../web-demo/worker.js) · [`../web-demo/main.js`](../web-demo/main.js) · [`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) |
| **Data, result & chart artifacts** | [`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json) · [`../data/results/h8_value_rlvr_results.json`](../data/results/h8_value_rlvr_results.json) · [`../data/results/p3a_h8_grpo_onnx_report.json`](../data/results/p3a_h8_grpo_onnx_report.json) · [`../data/results/s4_h8_onnx_report.json`](../data/results/s4_h8_onnx_report.json) · [`../results/charts/10_h8_value_grounding_rlvr.png`](../results/charts/10_h8_value_grounding_rlvr.png) (`531,428` B) |

---

## Abstract

Following the one-shot v2 capstone evaluation (Entry [`014`](014-final-sealed-test-capstone-evaluation.md)), we opened **Phase 5 (`H8`)** to test whether `<25 MB` browser-deployable specialists can push significantly closer to `75–85%` execution accuracy on **official unseen Spider Dev `.sqlite` databases** with **`0.00 MB` model weight growth** — without ever reopening or contaminating `test_sealed.jsonl`. Motivated by a pre-H8 `P3a_H7` oracle diagnostic showing **`86.28%` Beam-8 Oracle EX** on Spider Dev (`n=583`) and **`15.4%–21.2%`** value/empty-result failures, we extracted all **`131` strictly disjoint Spider Train `.sqlite` databases**, added a `<2 ms` live **SQLite Value Grounding** layer (`+64 bytes` for 2 new RAT-SQL edges), and executed a 3-stage pipeline: Value-Grounded SFT (`P3a_H8_SFT_19M`) → 2-round online **Execution-Verified GRPO (`RLVR`)** (`P3a_H8_GRPO_19M`) → pruned soft-logit KD (`S4_H8_13M_KD`). On official 20-DB Spider Dev, **`P3a_H8_GRPO_19M`** (`21.39 MB` ONNX INT8 CPU) rose from `65.35%` to **`71.70%` Greedy INT8 CPU (`20.10 ms` p50)** and **`73.58%` EG-Beam-4** (`68.67%` paired-150 = **`88.0%` of `26.4B` `Inkling-2-Mini`**), hit **`61.40%` EG-Beam-4 on Spider-Syn**, reached **`95.56%` on unseen `H3` compositional skeletons** (`+17.78 pp` above `26.4B` `Inkling-2-Mini`'s `77.78%`), and strengthened cross-schema refusal to **`99.0% / 94.0%`**. All findings, including explicit negative trade-offs on terse paraphrase abstention (`fa: 35 → 63`) and INT8 dynamic-quantization sensitivity on GRPO (`-5.80 pp` on `val_unseen_paraphrase`), are recorded below.

---

## 1. Research Context & Hypotheses

### 1.1 Pre-H8 Diagnostic: Why Value Grounding & RLVR?
Two user-posed research questions drove Phase 5 (`H8`):
1. *"Do you think we can achieve over 80 or 85% on unseen db?"*
2. *"Do you think RLAIF would be good to train this model?"*

To answer both empirically before modifying a single weight, a pre-H8 diagnostic was run on the frozen `P3a_H7_19M` checkpoint over official Spider Dev (`n=583`) and Spider-Syn (`n=570`) (reported directly from the pre-H8 session analysis; distinct from the saved `h8_value_rlvr_results.json` file):

| Pre-H8 `P3a_H7_19M` Diagnostic Metric | Official Spider Dev (`n=583`) | Official Spider-Syn (`n=570`) |
| --- | :---: | :---: |
| Top-1 baseline EX | `66.21%` | `55.44%` |
| Zero-retrain `EG-Rerank Beam-4` EX | `68.10%` (`+1.89 pp`) | `57.89%` (`+2.46 pp`) |
| **Beam-4 Oracle EX** | **`81.48%`** | **`70.00%`** |
| **Beam-8 Oracle EX** | **`86.28%` (`503/583`)** | **`75.79%`** |
| Empty-result failures | `35` | `72` |
| `where_col_or_val_wrong` failures | `55` | `49` |
| **Combined value / execution failures** | **`90` (`15.4%`)** | **`121` (`21.2%`)** |

*(For reference from saved [`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json), `P3a_H7_19M` raw-gold Beam-4 is `65.87%` [`384/583`] / `55.09%` [`314/570`], compiled-IR Beam-4 is `66.90%` [`390/583`] / `55.96%` [`319/570`], and `P3a_H7_19M_ONNX_INT8_CPU_21.4MB` Greedy raw-gold is `65.35%` [`381/583`, `14.27 ms` full / `14.49 ms` p150] / `51.40%` [`293/570`, `14.17 ms` full / `14.40 ms` p150].)*

### 1.2 Hypothesis `H8`: Deterministic RLVR > RLAIF, Paired with Live DB Value Grounding
- **Why RLVR (Execution-Verified GRPO) beats RLAIF for SQL:** The `86.28%` Beam-8 Oracle proved that `P3a_H7` *already possessed* correct SQL hypotheses inside its top-8 beams, but suffered from ranking errors and missing value signals. Unlike open-ended chat, Text-to-SQL has an **exact, deterministic, zero-noise verifier**: read-only SQLite execution equivalence running in **`~0.1 ms`** per query. Replacing a noisy, biased LLM-as-a-judge (**RLAIF**) with deterministic **RLVR** eliminates reward hacking from stylistic fluency and directly optimizes what deployment measures (exact result-set equivalence).
- **Why Live SQLite Value Grounding came first:** Because `15.4%–21.2%` of errors were empty-result or `where_col_or_val_wrong` failures, a model blind to database cell contents cannot distinguish `"France"` as a `Country` vs. `Name`, nor `"dogs"` vs. canonical DB string `"dog"`. Grounding live cell values at inference (and training with value-dropout for robustness) directly shrinks the candidate error space before RLVR reranks beams.
- **Strict sealed-test preservation:** `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23Z`) was **not read, evaluated, or used in any selection step**. All Phase 5 (`H8`) selection gates used strictly `val_unseen_schema` + `val_cross_synth` (`n=400`).

---

## 2. Methodology & Artifacts

### 2.1 Environment & Hardware (Verified Live)
- **OS / Runtime:** Windows · Python `3.13.13` · SQLite `3.50.4` · PyTorch `2.14.1+cu126` · Transformers `5.27.1` · ONNX `1.24.0` · ONNX Runtime `1.32.0` · Node.js `v26.15.1`
- **GPU (Training):** `NVIDIA GeForce RTX 4090` (`bfloat16` AMP)
- **Random Seed:** `seed = 42` (`args.seed + 100` for GRPO stage)

### 2.2 Strictly Disjoint Spider SQLite Database Extraction
Per [`data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json), we extracted all **`166`** official Spider `.sqlite` databases (`473,346,048` bytes total) from `HAL-9001/spider-databases` (`commit_sha: 4a01bbac6520cd35b216db9e1724e5e1ada60aa4`, archive SHA-256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`):
- **Training DBs covered:** `131 / 131` (used for Stage 1 value grounding & Stage 2 GRPO execution rewards).
- **Dev DBs covered:** `20 / 20` (`105,684,992` bytes, strictly disjoint from the `131` train DBs, held out solely for evaluation).

### 2.3 Architecture, Value Grounding & Browser Engine Changes (`+64 bytes`)
- **[`tiny_text_to_sql/value_grounding.py`](../tiny_text_to_sql/value_grounding.py):** Read-only `DBValueIndex` indexing up to `max_distinct_per_col=2500` distinct cell values per column (from SQLite or Synthetic `DatabaseFixture`), matching question n-grams (exact, singular/plural stem, word-boundary containment), identifying compact categorical enum hints (`2 <= distinct <= 6`), and providing canonical literal snapping (`snap_literal_value`, e.g., `'dogs' -> 'dog'`).
- **[`tiny_text_to_sql/execution_rerank.py`](../tiny_text_to_sql/execution_rerank.py):** Unsupervised zero-parameter `rerank_beams_with_execution` (`max_logprob_margin=2.5`, never overrides top-1 abstention, applies `-0.15` log-prob penalty to snapped zero-row `EQ`/`NEQ`/`IN_LIST` params so exact DB hits win on ties, prefers meaningful non-empty SQLite executions via `is_meaningful_non_empty`).
- **[`tiny_text_to_sql/models/encoding.py`](../tiny_text_to_sql/models/encoding.py) & [`pointer_ir_model.py`](../tiny_text_to_sql/models/pointer_ir_model.py):** Expanded `NUM_RAT_RELATIONS` from `16` to **`18`** (`16 = q→col VAL_MATCH`, `17 = col→q VAL_MATCH`), with `max_seq_len=512` and budget-guarded inline column value/enum hints (`: v1 , v2 , v3`, max 3 hints, 24 chars each, leaving `remaining_cols * 4 + 8` tokens so wide schemas never truncate). Across 2 RAT layers (`n_heads=4`), adding 2 relation rows adds `2 × 4 × 4 B × 2 =` **`+64 bytes`** (`16` FP32 params). Legacy `16`-relation checkpoints remain backward-compatible (`num_rat_relations: int = 16` default).
- **WebAssembly parity ([`web-demo/engine/value_grounding.js`](../web-demo/engine/value_grounding.js), [`encoding.js`](../web-demo/engine/encoding.js), [`worker.js`](../web-demo/worker.js), [`main.js`](../web-demo/main.js)):** Pure-JS port reading directly from in-browser `sql.js` DBs; bumped Cache API key to `tiny-text-to-sql-weights-v5` ([`worker.js`](../web-demo/worker.js#L20)). [`web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) now ships **`P3a_H8 Champion`** (`p3a_h6` slot, `21,703,701` download B / `21.39 MB` bundle, `max_seq_len=512`, `value_grounded=true`), **`S4_H8 Compact`** (`s4_13m` slot, `14,957,977` download B / `14.95 MB` bundle, `max_seq_len=512`, `value_grounded=true`), and legacy **`S2 Ultra-Tiny`** (`s2_9m`, `10.56 MB`, `max_seq_len=384`, `value_grounded=false`).

### 2.4 Training Corpus & 3-Stage Pipeline ([`scripts/train_h8_value_rlvr.py`](../scripts/train_h8_value_rlvr.py))
- **Full training set (`11,914` rows, precomputed in `14.4s`):** `1,366` `synth_train` + `3,831` `spider_train_tier1` + `5,197` `paraphrases_v1_1` + `770` `compositional_h3_train` + `750` `balanced_abstain_train`. DB index coverage: **`11,914/11,914` (`100%`)**; live cell-value matches: **`3,203` (`26.88%`)**; value-dropped rows (`value_dropout_prob=0.15` on non-abstain rows): **`1,622`**.
- **Selection set (`400` rows, zero Spider Dev / `H3` / sealed peeking):** `300` `val_unseen_schema` + `100` `val_cross_synth` (`400/400` DB-indexed, `34` / `8.5%` cell matches, `0` dropped).
- **Stage 1 — `P3a_H8_SFT_19M` (`18,859,974` params):** Initialized from `checkpoints/h7/P3a_H7_19M.pt` via `upgrade_state_dict_rat_16_to_18` (`16 ← 7`, `17 ← 8`); AdamW (`enc lr=3e-5`, `other lr=1e-4`, `wd=0.01`), `bs=24`, `epochs=8`, cosine decay w/ 8% warmup, `label_smoothing=0.03`. Best checkpoint: **epoch `3`**, `best_sel_loss = 0.2148`, **`540.0s`**.
- **Stage 2 — `P3a_H8_GRPO_19M` (`18,859,974` params):** 2-round online GRPO (`beam_size=6`, `max_synth_rows=900` per round, `grpo_epochs_per_round=2`, `groups_per_step=8`, `clip_eps=0.20`, Schulman `k3` KL penalty `kl_beta=0.04`, `enc lr=8e-6`, `other lr=3e-5`, SFT anchor weight `0.20` over `2,120` rows = `770` `comp_h3` + `750` `bal_abstain` + `600` `synth_train`, `anchor batch=16`).
  - *Reward function:* On Spider Train: **`1.0`** if `m_raw or m_ir`, **`0.10`** if valid SQL returning ≥1 meaningful non-empty row, else **`0.0`**. On Synthetic Train: **`1.0`** if 3-fixture `grade_query_suite` passed, else **`0.0`**. Only contrastive groups (`max(r) >= 1.0` and `min(r) < 1.0`) generate updates.
  - *Total RLVR wall time:* **`2,702.7s`** (`~45.0 min`).
- **Stage 3 — `S4_H8_13M_KD` (`13,067,974` params):** Structured-pruned 6L ELECTRA (`keep_enc=[0,2,4,6,8,11]`, `keep_rat=[0,1]`, `keep_dec=[0,2]`) initialized from `P3a_H8_GRPO_19M`, trained via soft-logit KL KD (`alpha=0.55`, `temp=2.0`, `label_smoothing=0.02`, `enc lr=6e-5`, `other lr=1.5e-4`, `epochs=8`). Best checkpoint: **epoch `3`**, `best_sel_loss = 0.1941`, **`655.7s`**.

*(Parameter breakdowns verified from JSON: `P3a_H8_*` = `4,022,272` emb + `11,057,296` enc + `3,160,832` dec + `619,574` heads = **`18,859,974`**; `S4_H8_13M_KD` = `4,022,272` emb + `6,318,736` enc + `2,107,392` dec + `619,574` heads = **`13,067,974`**.)*

---

## 3. Verification & Results

### 3.1 Unit Tests & Python-to-JS Parity (Verified Live)
- **Python unit tests:** `Set-Location tiny-text-to-sql; .\.venv\Scripts\python.exe -m unittest discover -s tests -v` → **`Ran 28 tests in 8.348s — OK`** (includes all `4` new tests in [`test_value_grounding.py`](../tests/test_value_grounding.py): stem/enum hints, canonical snapping, `rel 16/17` encoding + backward compatibility, and live `concert_singer.sqlite` grounding + rerank).
- **JS parity test:** `node web-demo\engine\parity_test.mjs` → **`PASS: 100% bit-for-bit Python-to-JS parity across 30/30 fixtures (287 grammar-mask steps, full RAT-SQL matrices, WordPiece IDs, and compiled SQL+params)!`**

### 3.2 GRPO Training Dynamics ([`h8_value_rlvr_results.json`](../data/results/h8_value_rlvr_results.json#L73-L138))

| Round / Ep | Queries Rolled Out | Train Top-1 EX | Train Oracle-6 EX | Contrastive Groups | Rollout Time | `pg_loss` | `kl_k3` | `anchor_loss` | `val_unseen_schema` Overall | `xSynth` Refused (`τ=0.85`) | Selected? |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R1 / Ep 1 | `4,710` | `95.12%` | `99.11%` | `4,425` | `862.2s` | `-0.0537` | `0.0762` | `0.1988` | `76.00%` | `98.0%` | — |
| **R1 / Ep 2** | `4,710` | `95.12%` | `99.11%` | `4,425` | `862.2s` | `-0.0732` | `0.0949` | `0.1979` | **`76.33%`** | **`99.0%`** | **Selected (`best_round=1`)** |
| R2 / Ep 1 | `4,715` | `97.12%` | `99.05%` | `2,476` | `882.4s` | `-0.0442` | `0.1283` | `0.2021` | `74.67%` | `100.0%` | Rejected |
| R2 / Ep 2 | `4,715` | `97.12%` | `99.05%` | `2,476` | `882.4s` | `-0.0654` | `0.1424` | `0.2007` | `75.00%` | `100.0%` | Rejected |

Round 2 nearly halved the contrastive group supply (`4,425 → 2,476`, train top-1 climbed `95.12% → 97.12%`), increased KL drift (`kl_k3: 0.0949 → 0.1424`), and dipped on `val_unseen_schema` (`76.33% → 75.00%`). The strict Synthetic validation gate (`sel_now >= best_rl_sel - 0.5 and x_now >= 88.0`) cleanly retained **`best_round = 1`**.

### 3.3 Official Spider Dev & Spider-Syn Real SQLite Execution Accuracy (20 Disjoint Dev DBs)

| Model | Bundle (INT8 CPU) | Spider Dev (`n=583`) Greedy / B4 / EG-B4 / Orac4 | Spider Dev `p150` Greedy / B4 / EG-B4 | Spider-Syn (`n=570`) Greedy / B4 / EG-B4 / Orac4 | Spider-Syn `p150` Greedy / B4 / EG-B4 | Snapped (Dev / Syn) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H7_19M` (baseline) | `21.39 MB` | `65.35%` *(CPU)* / `65.87%` / — / — | `65.33%` *(CPU)* / `63.33%` / — | `51.40%` *(CPU)* / `55.09%` / — / — | `45.33%` *(CPU)* / `52.00%` / — | — |
| `P3a_H8_SFT_19M` (PyTorch) | `21.39 MB` | `68.10%` / `68.95%` / `70.15%` / **`84.73%`** | `63.33%` / `63.33%` / `64.00%` | `56.32%` / `58.07%` / `60.35%` / **`73.33%`** | `51.33%` / `52.67%` / `54.00%` | `8 / 9` |
| **`P3a_H8_GRPO_19M` (PyTorch)** | **`21.39 MB`** | **`71.87%`** / `73.41%` / **`73.58%`** / `83.36%` | `66.00%` / **`69.33%`** / **`68.67%`** | **`56.49%`** / `58.95%` / **`61.40%`** / `71.05%` | `51.33%` / `54.00%` / **`54.67%`** | `5 / 7` |
| `S4_H8_13M_KD` (PyTorch) | `14.95 MB` | `62.78%` / `64.67%` / **`66.90%`** / `79.93%` | `57.33%` / `59.33%` / `62.67%` | `52.11%` / `54.21%` / `55.79%` / `72.46%` | `48.00%` / `49.33%` / `51.33%` | `10 / 10` |
| *`Inkling-2-Mini (26.4B)`* | *`16,845 MB`* | *—* | **`78.00%`** *(10,716 ms)* | *—* | **`75.33%`** *(12,607 ms)* | *—* |

- **Compiled-IR EX & IR-EM (PyTorch, full `n=583`/`570`):** `P3a_H8_GRPO_19M` reached `72.04%` / `73.76%` / `73.41%` compiled-IR EX and `63.81%` / `65.01%` IR-EM on Spider Dev (`56.67%` / `59.30%` / `61.23%` compiled-IR and `48.42%` / `50.18%` IR-EM on Spider-Syn). `S4_H8_13M_KD` reached `63.29%` / `65.18%` / `67.41%` compiled-IR and `56.78%` / `58.32%` IR-EM on Spider Dev (`52.81%` / `54.91%` / `56.32%` and `44.56%` / `46.67%` on Spider-Syn).
- **Headline gains over `P3a_H7`:** `P3a_H8_GRPO_19M` EG-Beam-4 (`73.58%`) gains **`+7.71 pp`** over `P3a_H7` Beam-4 (`65.87%`) and **`+8.23 pp`** over `P3a_H7` INT8 CPU Greedy (`65.35%`). On paired-150, `68.67%` EG-Beam-4 equals **`88.0%`** of `26.4B` `Inkling-2-Mini`'s `78.00%` (and Beam-4 `69.33%` equals **`88.9%`**).

### 3.4 Synthetic v2 Validation (`τ=0.85`, Value-Grounded via Fixture 0) & Cross-Schema Safety

*(Note: Both `overall_acc_pct` and `exec_acc_pct` are reported side-by-side to ensure apples-to-apples comparison against `H7` — avoiding the `exec` vs `overall` mixing noted in the addendum summary table.)*

| Model | `val_iid` (`n=194`) ov / ex | `val_unseen_schema` (`n=300`) ov / ex (`fa` / `fc`) | `val_unseen_skeleton` `H3` (`n=90`) | `val_unseen_paraphrase` (`n=293`) ov / ex (`fa` / `fc`) | Cross-Schema `xSynth` / `xSpider` (`mean p_abs`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `P3a_H7_19M` (baseline) | `100.0%` / `100.0%` | `75.00%` / `69.92%` (`51` / —) | `58.89%` | `64.16%` / `56.65%` (`66` / —) | `94.0%` (`0.9332`) / `92.0%` (`0.9113`) |
| `P3a_H8_SFT_19M` | `100.0%` / `100.0%` | `75.33%` / `71.14%` (`43` / `3`) | `67.78%` | **`72.01%` / `68.24%`** (`35` / `8`) | `92.0%` (`0.9391`) / `87.0%` (`0.8698`) |
| **`P3a_H8_GRPO_19M`** | `100.0%` / `100.0%` | `76.33%` / `71.14%` (`55` / `0`) | **`95.56%`** (`86/90`) | `64.51%` / `56.65%` (**`63`** / `3`) | **`99.0%`** (`0.9938`) / **`94.0%`** (`0.9519`) |
| **`S4_H8_13M_KD`** | `99.48%` / `99.35%` | **`77.33%` / `72.36%`** (`46` / `0`) | **`90.00%`** (`81/90`) | `65.87%` / `57.08%` (`67` / `0`) | **`99.0%`** (`0.9891`) / **`92.0%`** (`0.9337`) |
| *`Inkling-2-Mini (26.4B)`* | *—* | *—* | **`77.78%`** (`70/90`) | *—* | *—* |

- **Compositional `H3` breakthrough:** GRPO lifted `val_unseen_skeleton` **`67.78% → 95.56%` (`+27.78 pp` over SFT, `+36.67 pp` over `H7`)**, beating `26.4B` `Inkling-2-Mini` (`77.78%`) by **`+17.78 pp`**. Distilled `13.07M` `S4_H8_13M_KD` retained **`90.00%`** (`+60.00 pp` over `S4_H7`'s `30.00%`!).
- **All 5 live probes passed (`τ=0.85`):** Both `P3a_H8_GRPO_19M` and `S4_H8_13M_KD` correctly refused `"Delete all singers older than 50."` (`ABSTAIN_OOS`, `p=0.9996` / `0.9997`) and `"pets that are over 5kg"` on `concert_singer` (`ABSTAIN_AMBIG`, `p=0.9998` / `0.9998`), while confidently executing `pets_5kg_on_pets_1` (`p=0.0002`), `pets_12kg_on_pets_1` (`p=0.0002`), and `singers_france_concert_singer` (`p=0.0002` / `0.0001`). *(By contrast, `P3a_H8_SFT_19M` mispredicted `COUNT(*)` instead of `Pets.PetType` on `pets_12kg_on_pets_1`; GRPO fixed this and distilled cleanly into `S4_H8`.)*

### 3.5 ONNX INT8 CPU Export, Parity & Latency ([`p3a_h8_grpo_onnx_report.json`](../data/results/p3a_h8_grpo_onnx_report.json), [`s4_h8_onnx_report.json`](../data/results/s4_h8_onnx_report.json))

| Bundle | FP32 → INT8 Size | Parity `enc` / `dec` max abs diff | Spider Dev Greedy CPU EX (`p150`) | Spider Dev p50 | Spider-Syn Greedy CPU EX (`p150`) | Spider-Syn p50 | `val_unseen_schema` FP32 → INT8 | `val_unseen_paraphrase` FP32 → INT8 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H8_GRPO_19M`** | `74.77` → **`21.39 MB`** | `2.57e-05` / `7.15e-07` | **`71.70%`** (`418/583`, `p150=67.33%`) | **`20.10 ms`** | **`55.96%`** (`319/570`, `p150=52.67%`) | **`20.33 ms`** | `76.33%` → `74.33%` (`-2.00 pp`) | `63.48%` → **`57.68%` (`-5.80 pp`)** |
| **`S4_H8_13M_KD`** | `51.75` → **`14.95 MB`** | `4.41e-06` / `9.54e-07` | **`62.26%`** (`363/583`, `p150=56.00%`) | **`11.38 ms`** | **`52.63%`** (`300/570`, `p150=48.67%`) | **`11.28 ms`** | `76.67%` → `77.00%` (`+0.33 pp`) | `65.53%` → `65.87%` (`+0.34 pp`) |

- Component sizes: `P3a_H8_GRPO` INT8 = `16.23 MB` enc + `3.29 MB` dec + `1.19 MB` FP16 heads + `0.68 MB` tokenizer = **`21.39 MB`**; `S4_H8` INT8 = `10.88 MB` enc + `2.20 MB` dec + `1.19 MB` FP16 heads + `0.68 MB` tokenizer = **`14.95 MB`** (both exact matches to `H7` bundle sizes).
- Visualization saved in [`results/charts/10_h8_value_grounding_rlvr.png`](../results/charts/10_h8_value_grounding_rlvr.png) (`531,428` B, generated by `chart_09_h8_value_grounding_rlvr` in [`scripts/generate_charts.py`](../scripts/generate_charts.py#L1140-L1301)).

---

## 4. Discussion & Limitations

1. **Honest negative trade-off #1 — GRPO abstention conservatism on terse paraphrases:** While GRPO boosted cross-schema refusal (`xSynth: 92.0% → 99.0%`, `xSpider: 87.0% → 94.0%`, `mean_p_abstain` up `+0.055` to `+0.082`) and slashed false-confident errors (`val_unseen_paraphrase fc: 8 → 3`, `val_unseen_schema fc: 3 → 0`), it simultaneously **increased false abstentions** at `τ=0.85` (`val_unseen_paraphrase fa: 35 → 63`, dropping overall accuracy **`72.01% → 64.51%`, `-7.50 pp`**; `val_unseen_schema fa: 43 → 55`). Root cause: the SFT anchor set (`2,120` rows) over-weighted `750` `balanced_abstain_train` negatives (`35.4%` of anchor batches vs. `6.3%` of full train), shifting `p(abstain)` upward during RLVR updates.
2. **Honest negative trade-off #2 — Dynamic INT8 quantization sensitivity on GRPO:** Although `P3a_H8_GRPO` INT8 CPU stayed nearly lossless on Spider Dev (`71.87% → 71.70%`, `-0.17 pp`), `val_unseen_paraphrase` dropped **`-5.80 pp`** (`63.48%` FP32 ONNX → `57.68%` INT8 ONNX) and `val_unseen_schema` dropped `-2.00 pp` (`76.33% → 74.33%`). By contrast, `S4_H8_13M_KD` showed **zero** INT8 loss (`+0.33/+0.34 pp`). Likely factor: sharper RLVR logit margins amplify dynamic activation-quantization error in the deeper 12L encoder.
3. **Minor EG-Beam-4 variance on `paired_150`:** On full Spider Dev (`n=583`) and Spider-Syn (`n=570`), `EG-Beam-4` consistently helped `P3a_H8_GRPO` (`73.41% → 73.58%`, `58.95% → 61.40%`), yet on the `150`-query Spider Dev paired slice it flipped 1 query downward (`69.33% → 68.67%`).
4. **Latency cost of `max_seq_len=512` + Value Grounding:** Appending matched cell/enum hints lengthened sequences and raised median CPU latency slightly vs. `H7` (`P3a`: `14.27 → 20.10 ms`; `S4`: `9.55 → 11.38 ms`), still **`~533×` faster** than `Inkling-2-Mini`'s `10,716 ms`.
5. **Minor reporting hygiene note:** [`v2/REPORT.md`](../v2/REPORT.md#L169-L172)'s compact Addendum table listed `P3a_H7`'s `val_unseen_schema` `exec_acc_pct` (`69.9%`) alongside `H8`'s `overall_acc_pct` (`75.3%/76.3%/77.3%`). The true apples-to-apples `overall_acc_pct` progression is **`75.00% → 75.33% → 76.33% → 77.33%`** (`exec`: **`69.92% → 71.14% → 71.14% → 72.36%`**), recorded accurately in Section 3.4 above.
6. **Single-seed & Tier-1 scope:** Trained with `seed=42`; Tier-1 SQL envelope (`≤12` tables / `≤100` columns, single-block `SELECT`) and un-reopened `test_sealed.jsonl` remain unchanged from Entry [`014`](014-final-sealed-test-capstone-evaluation.md).

---

## 5. Next Steps / Open Questions

1. **Re-calibrate abstention threshold & anchor balance:** Sweep `τ ∈ [0.85, 0.98]` on `P3a_H8_GRPO_19M` (and test lowering `balanced_abstain_train` share inside GRPO anchors from `35.4%` to `~10–15%`) to recover the `-7.5 pp` `val_unseen_paraphrase` dip while preserving `≥95%` cross-schema safety.
2. **Quantization-Aware Calibration / Static INT8 for `P3a_H8_GRPO`:** Investigate static INT8 calibration or mild KL-regularized FP32→INT8 QAT to close the `-5.80 pp` `val_unseen_paraphrase` dynamic-quantization gap seen only on the GRPO checkpoint (not `S4_H8`).
3. **Close the `73.6% → 84.7%` Beam-4 Oracle gap:** Replace heuristic non-empty reranking with a tiny learned execution-aware verifier / reward model (`<1 MB`) over top-8 beams, targeting the remaining `~11 pp` headroom between `EG-Beam-4` (`73.58%`) and `Oracle-Beam-4` (`84.73%`).
4. **Tier-2 IR / Schema Pruning for Wide Enterprise DBs:** Extending beyond the `56%` Tier-1 Spider slice (nested subqueries, `UNION`/`EXCEPT`/`INTERSECT`, `LEFT OUTER JOIN`, `50+` tables) remains the largest structural ceiling toward full Spider coverage.
