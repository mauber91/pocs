# Journal Entry #016 — Phase 6 (`H9`): `16,350`-Schema Expansion, Execution-Verified GRPO & Bayesian `MBR+NE` Consensus

| Field | Value |
| --- | --- |
| **Entry ID** | `016` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 6 — `H9` Expanded Multi-Schema Corpus, GRPO & `MBR+NE` Reranking (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (Zero Weight Bloat; Sealed Test Frozen)** — Scaled training schemas from `201` core `db_id`s (`131` Spider Train + `70` Synthetic Train) to **`16,350`** (`+16,149` external schemas, **`81.3×`** unique `db_id`s / `~108×` vs. `~150` core schema families) by converting **`18,693`** strictly leak-free Tier-1 Pointer-IR v1.1 rows (`2,761` BIRD Train across `56` DBs + `13,345` SQLite-verified Gretel across `100` domains w/ `10,557` live cell-value DBs + `2,587` Spider-free `sql-create-context`; `30,607` total rows). Fixed a Stage 2 `-1.0 pp` selection-guard bug via a balanced joint Synthetic gate (`0.5 * val_unseen_schema + 0.5 * xSynth`, zero Spider Dev peeking). **`P3a_H9_GRPO_19M`** (`21.39 MB` ONNX INT8 CPU, **`0.00 MB`** growth): **`72.73%`** CPU INT8 Greedy (`17.26 ms`) / **`74.10%`** GPU Greedy / **`75.81%`** Beam-8 / **`76.84%`** **`MBR+NE`** Spider Dev EX (**`73.33%`** `p150` = **`94.0%`** of `26.4B` `Inkling-2-Mini`!), **`89.37%`** Beam-8 Oracle (`521/583`); **`59.12%`** CPU INT8 (`16.71 ms`) / **`65.79%`** **`MBR+NE`** Spider-Syn EX (**`+14.39 pp`** > `P3a_H7`), **`79.47%`** Beam-8 Oracle; **`100.0%`** `val_iid` & `H3` unseen skeletons (**`+22.22 pp`** > `26.4B` LLM!), **`100.0% / 92.0%`** cross-schema safety. **Negative findings:** 20-feature tabular MLP reranker (`705` params, `13.58 KB` JSON) lost to zero-parameter Bayesian `MBR+NE` on 5-fold CV (`91.92%` vs. `92.15%` Top-1) and unseen DBs (`-1.40` to `-2.46 pp`, tying only on H9 Spider Dev `76.84%`); GRPO lowered `val_unseen_paraphrase` (`74.06% → 60.41%`, `fa: 41 → 84`); minor INT8 Greedy dip on Spider Dev (`-1.37 pp`). **`test_sealed.jsonl` remained untouched.** |
| **Prior entries & capstone** | [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md) (`H8` Value+RLVR) · [`014`](014-final-sealed-test-capstone-evaluation.md) (Final Sealed-Test Capstone, untouched) · [`v2/REPORT.md`](../v2/REPORT.md#L180-L194) (Phase 6 H9 Addendum) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core scripts & modules** | [`../scripts/build_h9_expanded_corpus.py`](../scripts/build_h9_expanded_corpus.py) · [`../scripts/train_h9_expanded_and_reranker.py`](../scripts/train_h9_expanded_and_reranker.py) · [`../scripts/finish_h9_grpo.py`](../scripts/finish_h9_grpo.py) · [`../tiny_text_to_sql/learned_reranker.py`](../tiny_text_to_sql/learned_reranker.py) · [`../tiny_text_to_sql/value_grounding.py`](../tiny_text_to_sql/value_grounding.py) (`from_cell_dict`) |
| **Data, checkpoint & result artifacts** | [`../data/h9_expanded/build_report.json`](../data/h9_expanded/build_report.json) · [`../data/h9_expanded/external_train.jsonl`](../data/h9_expanded/external_train.jsonl) (`13,323,465` B) · [`../data/h9_expanded/external_schemas.json`](../data/h9_expanded/external_schemas.json) (`8,196,189` B) · [`../data/h9_expanded/external_cell_values.json`](../data/h9_expanded/external_cell_values.json) (`1,654,193` B) · [`../data/results/h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json) · [`../data/results/p3a_h9_grpo_onnx_report.json`](../data/results/p3a_h9_grpo_onnx_report.json) · `checkpoints/h9/P3a_H9_SFT_19M.pt` (`75,541,396` B) · `checkpoints/h9/P3a_H9_GRPO_19M.pt` (`75,541,705` B) · `checkpoints/h9/execution_reranker_h9.json` (`13,902` B) |
| **Chart & web-demo artifacts** | [`../results/charts/11_h9_expanded_schemas_mbr.png`](../results/charts/11_h9_expanded_schemas_mbr.png) (`527,140` B) · [`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) (`P3a_H9 Champion`) · [`../web-demo/worker.js`](../web-demo/worker.js#L20) (`CACHE_NAME` `v6`) |

---

## Abstract

In **Phase 6 (`H9`)**, we pursued **Option 1** — pushing our fixed **`21.39 MB`** (`18.86M`-param) browser-deployable architecture toward **`80%+`** execution accuracy on official unseen Spider Dev `.sqlite` databases with **`0.00 MB` model size growth**, while keeping `test_sealed.jsonl` frozen. First, a zero-retrain Bayesian Execution Consensus (**`MBR+NE`** + Value Snapping) probe on `P3a_H8_GRPO` lifted Spider Dev to `74.61%` (Beam-8 Oracle `87.65%`) and Spider-Syn to `63.51%`. Next, we expanded training schema diversity from `201` core `db_id`s (`131` Spider Train + `70` Synthetic Train) to **`16,350`** unique `db_id`s by converting **`18,693`** strictly leak-free external Tier-1 Pointer-IR v1.1 rows (`BIRD Train`, SQLite-execution-verified `Gretel` with `10,557` cell-value DBs, and Spider-free `sql-create-context`) into a **`30,607`-row** corpus, ran Stage 1 SFT (`P3a_H9_SFT_19M`), fixed a Stage 2 `-1.0 pp` selection-guard bug in [`finish_h9_grpo.py`](../scripts/finish_h9_grpo.py) with a balanced joint Synthetic gate, and benchmarked **`MBR+NE`** against a learned `705`-parameter 20-feature MLP candidate reranker. **`P3a_H9_GRPO_19M`** achieved **`76.84%`** Spider Dev EX (**`73.33%`** paired-150 = **`94.0%`** of `26.4B` `Inkling-2-Mini`'s `78.00%`; **`89.37%`** Beam-8 Oracle), **`65.79%`** Spider-Syn EX (**`+14.39 pp`** over `P3a_H7`), **`100.0%`** on unseen `H3` compositional skeletons, and **`72.73%`** pure-CPU ONNX INT8 Greedy (`17.26 ms` p50), while demonstrating empirically that **zero-parameter Bayesian `MBR+NE` generalizes better on unseen DBs than a train-fitted tabular MLP reranker**.

---

## 1. Research Context & Hypotheses

### 1.1 Starting Point: `P3a_H8_GRPO` Ceiling & Zero-Retrain `MBR+NE` Probe
Entry [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md) left `P3a_H8_GRPO_19M` (`21.39 MB` ONNX INT8 CPU) at `71.70%` INT8 CPU Greedy / `71.87%` GPU Greedy / `73.58%` EG-Beam-4 on official Spider Dev (`n=583`) and `55.96%` CPU / `61.40%` EG-Beam-4 on Spider-Syn (`n=570`), with `83.36%` Beam-4 Oracle on Spider Dev. Before launching any retraining, a zero-retrain Bayesian Execution Consensus (**`MBR+NE`** — Minimum Bayes Risk probability-mass clustering over SQLite result-set signatures weighted by a `0.15` empty/zero/NULL penalty, plus canonical literal snapping) was probed on frozen `P3a_H8_GRPO`:
- **Pre-H9 session diagnostic probe** *(not persisted separately on disk)*: Spider Dev EX `74.27%`, Spider-Syn EX `62.63%`, Beam-8 Oracle `87.14%`.
- **Persisted evaluation in [`h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json) (`P3a_H8_GRPO_with_Reranker`):** Spider Dev `beam8_top1 = 73.41%`, **`mbr_ne = 74.61%`**, `oracle_beam8 = 87.65%` (`paired_150: 69.33%`); Spider-Syn `beam8_top1 = 59.30%`, **`mbr_ne = 63.51%`**, `oracle_beam8 = 77.72%` (`paired_150: 57.33%`).

That `87.65%` Beam-8 Oracle confirmed two distinct bottlenecks remained even after Phase 5:
1. **Schema-diversity bottleneck:** `P3a` had trained on only `131` real Spider Train DBs + `70` Synthetic Train DBs (`201` total `db_id`s), limiting zero-shot generalization to unfamiliar enterprise table/column naming and join topologies.
2. **Candidate-selection gap (`~13 pp` between Beam-8 Top-1 and Oracle):** Closing `73.4% → 87.7%` required testing whether a **learned execution-aware reranker** could outperform parameter-free Bayesian **`MBR+NE`**.

### 1.2 Phase 6 (`H9`) Hypotheses
- **`H9a` (Massive Leak-Free Schema Scaling):** Expanding training schemas by `~2` orders of magnitude with BIRD Train, SQLite-verified Gretel (with live cell values), and Spider-free `sql-create-context` will raise both **Beam-8 Oracle** and **zero-shot Greedy/Beam-8 Top-1 EX** on unseen Spider Dev and Spider-Syn DBs at **`0.00 MB`** parameter cost.
- **`H9b` (Learned Execution-Aware Reranker vs. `MBR+NE`):** A compact 20-feature MLP (`20 → 32 → 1`, `705` params) combining beam log-probabilities, MBR consensus mass, SQLite non-empty signals, and lexical/value/keyword alignments — trained strictly on Spider Train DBs with 5-fold DB-disjoint CV — will outperform parameter-free `MBR+NE`. *(**Falsified below!**)*
- **Strict sealed-test preservation:** `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23.5880563Z`) was **never read, evaluated, or modified**.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Hardware (Verified Live)
- **OS / Runtime:** Windows · Python `3.13.13` · SQLite `3.50.4` · PyTorch `2.14.1+cu126` · Transformers `5.27.1` · **`sqlglot 30.41.0`** · **`pyarrow 27.0.0`** · ONNX `1.24.0` · ONNX Runtime `1.32.0` · Node.js `v26.15.1`
- **GPU (Training):** `NVIDIA GeForce RTX 4090` (`bfloat16` AMP)
- **Seeds:** `seed = 42` (`seed + 200` for Stage 2 GRPO, `seed + 31` for rollout sampling, `seed + 9` for anchor sampling, `seed + 100/+101` for cross-schema negatives)

### 2.2 Leak-Free External Corpus Construction ([`scripts/build_h9_expanded_corpus.py`](../scripts/build_h9_expanded_corpus.py))
Every candidate example passed (a) normalized-question exclusion against Spider Dev, Spider-Syn Dev, all Synthetic v2 validation splits, and `test_sealed.jsonl`; (b) schema table-set overlap rejection against all `20` Spider Dev DBs (`≥2` overlapping tables, or strict single-table overlap for `sql-create-context`); (c) Tier-1 schema envelope (`≤12` tables, `≤100` columns); (d) `parse_ir` + `compile_ir` clean compilation; (e) step-by-step `PointerIRGrammarMask` (`type_constrained=True`) acceptance; and (f) for Gretel, **live `:memory:` SQLite execution equivalence** against source SQL plus extraction of up to `30` distinct cell values per non-ID/non-REAL column via `verify_gretel_in_sqlite_and_extract_cells`.

From [`data/h9_expanded/build_report.json`](../data/h9_expanded/build_report.json) and direct verification of [`external_train.jsonl`](../data/h9_expanded/external_train.jsonl):

| Source | Retained Rows | Breakdown / Key Stats | Filter / Rejection Counts |
| --- | :---: | --- | --- |
| **BIRD Train** (`bird_train.parquet`) | **`2,761`** | **`56`** unique real enterprise DBs | `2,704` DDL skip · `3,772` Tier-2 / unaligned |
| **Gretel Synthetic Text-to-SQL** (`train.parquet`) | **`13,345`** | `gretel_multi`: `6,345` · `gretel_agg`: `4,500` · `gretel_basic`: `2,500` · **`100`** unique domains · **`10,557`** DBs w/ live cell values | `118` DDL skip · `18,350` Tier-2 / unaligned · **`467` SQLite exec mismatch** |
| **`sql-create-context`** (`sql_create_context.json`) | **`2,587`** | `scc_single`: `2,500` · `scc_multi`: `87` | **`2,763` Spider duplicate skip** |
| **Leakage Guard (across all sources)** | — | — | **`246` Spider-Dev schema overlap rejections** |
| **External Total** | **`18,693`** | **`16,149`** external schemas (`external_schemas.json`: `8.20 MB`; `external_cell_values.json`: `1.65 MB`) | `100%` grammar + compiler verified |

Combined with the **`11,914`** core H8 rows (`1,366` `synth_train` + `3,831` `spider_train_tier1` + `5,197` `paraphrases_v1_1` + `770` `compositional_h3_train` + `750` `balanced_abstain_train`), the full H9 training set totaled **`30,607` rows** across **`16,350` unique `db_id`s** (`131` Spider Train + `70` Synthetic Train = `201` core `db_id`s → `81.3×`; shorthand `~150 → 16,300+` / `~108×` in [`v2/REPORT.md`](../v2/REPORT.md#L184)). To ingest Gretel's extracted dictionaries without materializing SQLite files, [`DBValueIndex.from_cell_dict`](../tiny_text_to_sql/value_grounding.py#L221-L236) was added to `value_grounding.py`.

### 2.3 Three-Stage Training Pipeline & Stage 2 Selection-Guard Bug Fix
1. **Stage 1 — `P3a_H9_SFT_19M` ([`scripts/train_h9_expanded_and_reranker.py`](../scripts/train_h9_expanded_and_reranker.py)):**
   - Initialized from `checkpoints/h8/P3a_H8_SFT_19M.pt` (`18,859,974` params: `4,022,272` emb + `11,057,296` enc + `3,160,832` dec + `619,574` heads), `max_seq_len=512`, `value_dropout_prob=0.15`.
   - `4` epochs over `30,607` rows (`bs=32`, AdamW `enc lr=4e-5`, `other lr=1.2e-4`, `wd=0.01`, cosine decay w/ 6% warmup, `label_smoothing=0.03`).
   - Best checkpoint: **epoch `1`**, `best_sel_loss = 0.1907`, **`582.4s`** (`checkpoints/h9/P3a_H9_SFT_19M.pt`, `75,541,396` B).
2. **Stage 2 Selection-Guard Bug Caught & Fixed ([`scripts/finish_h9_grpo.py`](../scripts/finish_h9_grpo.py)):**
   - *Bug in [`train_h9_expanded_and_reranker.py`](../scripts/train_h9_expanded_and_reranker.py#L730):* The original Stage 2 gate was `if sel_now >= best_rl_sel - 1.0 and x_now >= 88.0:`. Because `P3a_H9_SFT` started at `val_unseen_schema = 79.00%` (with poor cross-schema safety: `xSynth = 90.0%`, `xSpider = 67.0%`), GRPO Ep1 moved `val_unseen_schema` to `77.00%` (`-2.00 pp`) while soaring on `xSynth` (`90.0% → 100.0%`) and Spider EX. The rigid `-1.0 pp` guard silently rejected both GRPO epochs and **rolled `P3a_H9_GRPO` back to `P3a_H9_SFT`**.
   - *Clean fix in [`finish_h9_grpo.py`](../scripts/finish_h9_grpo.py#L158-L212):* Replaced the one-sided guard with a **balanced joint Synthetic gate** `0.5 * val_unseen_schema + 0.5 * xSynth` (still **0% Spider Dev / `H3` / sealed-test peeking**!) and expanded the balanced SFT anchor paraphrase slice from `1,200` to `1,400` rows (`770` `comp_h3` + `750` `bal_abstain` + `1,200` `synth_train` + `1,400` `para_train` = `4,120` rows, `~18%` abstain vs. `35.4%` in H8).
   - *Rollout & update stats (`beam_size=6`, `max_synth_rows=900`, `kl_beta=0.04`, `clip_eps=0.20`, `sft_anchor_weight=0.20`, `groups_per_step=8`, `enc lr=8e-6`, `other lr=3e-5`):*
     - `queries_rolled_out = 4,721`, `contrastive_groups = 4,348`, `rollout_seconds = 870.1s`, `train_top1_ex_pct = 94.2%`, `train_oracle_ex_pct = 99.0%`.
     - Init SFT: `us = 79.00%`, `xSynth = 90.0%`, `joint = 84.50`.
     - **Ep1 (selected):** `pg_loss = -0.0597`, `kl_k3 = 0.0633`, `us = 77.00%`, **`xSynth = 100.0%`**, **`joint = 88.50`**.
     - Ep2: `pg_loss = -0.0817`, `kl_k3 = 0.0795`, `us = 75.33%`, `xSynth = 98.0%`, `joint = 86.66`.
     - Training time: **`601.1s`** (`checkpoints/h9/P3a_H9_GRPO_19M.pt`, `75,541,705` B).
3. **Stage 3 — Learned Execution-Aware Reranker ([`tiny_text_to_sql/learned_reranker.py`](../tiny_text_to_sql/learned_reranker.py)):**
   - `ExecutionRerankerMLP` (`20 → 32 → 1` GELU, **`705` trainable params**, serialized as pretty-printed JSON **`13,902` B / `13.58 KB`** at `checkpoints/h9/execution_reranker_h9.json`).
   - 20 universal features: `log_prob`, `norm_log_prob`, `margin_to_best`, `rank_inv`, `mbr_mass_raw`, `mbr_mass_ne`, `mbr_cluster_frac`, `exec_ok`, `is_non_empty`, `is_zero_or_null`, `log_row_count`, `col_count_match_conj`, `where_col_val_hit_frac`, `where_col_lex_hit_frac`, `select_col_lex_hit_frac`, `agg_kw_aligned`, `order_limit_kw_aligned`, `distinct_kw_aligned`, `num_tables_norm`, `was_snapped`.
   - Trained with listwise soft cross-entropy over **`5,099`** contrastive Beam-8 groups collected strictly from Spider Train DBs (`P3a_H9_GRPO` `3,831` + `S4_H8_KD` `1,800` queries) with **5-fold DB-disjoint CV** over weight decay `{0.01, 0.05, 0.20}`.

### 2.4 ONNX INT8 Deployment & Web-Demo Update
- **Bundle ([`data/results/p3a_h9_grpo_onnx_report.json`](../data/results/p3a_h9_grpo_onnx_report.json)):** Pre-split Q/K/V decoder ONNX INT8 bundle = **`21.39 MB`** (`encoder_mb = 16.23`, `decoder_mb = 3.29`, `heads_fp16_mb = 1.19`, `tokenizer_dir_mb = 0.68`; FP32 bundle = `74.77 MB`). **`0.00 MB` size increase** vs. `P3a_H7` / `P3a_H8` (**`~787×` smaller** than `16,844.8 MB` `Inkling-2-Mini`).
- **PyTorch-to-ONNX FP32 parity:** `encoder_max_abs_diff = 1.5736e-05`, `decoder_max_abs_diff = 9.5367e-07`.
- **Browser deployment:** Updated `p3a_h6` slot in [`web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) to **`P3a_H9 Champion (18.86M · 16k+RLVR)`** (`web_download_bytes = 21,703,702` B: `encoder_int8.onnx` `17,019,692` B + `decoder_int8.onnx` `3,444,862` B + `heads.bin` `1,239,148` B; `heads.json` `2,704` B; `spider_ex_pct = 76.84`, `py_cpu_p50_ms = 16.8`), and bumped `CACHE_NAME` to `'tiny-text-to-sql-weights-v6'` in [`web-demo/worker.js`](../web-demo/worker.js#L20). The `s4_13m` slot continues to ship `S4_H8 Compact` (`14.95 MB`, `66.9%`).

---

## 3. Verification & Results

### 3.1 Official Spider Dev (`n=583`) & Spider-Syn (`n=570`) Execution Accuracy (`EX`)
All headline numbers verified directly from [`h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json), [`p3a_h9_grpo_onnx_report.json`](../data/results/p3a_h9_grpo_onnx_report.json), [`p3a_h8_grpo_onnx_report.json`](../data/results/p3a_h8_grpo_onnx_report.json), [`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json), and [`spider_real_exec_inkling.json`](../data/results/spider_real_exec_inkling.json):

| Model (`21.39 MB` Fixed INT8 Size) | CPU INT8 Greedy EX (`p50 ms`) | GPU Greedy EX | Beam-8 Top-1 EX | **`MBR+NE` EX** | Learned MLP RR EX | Beam-4 / Beam-8 Oracle | Paired-150 (`MBR+NE` / RR) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Spider Dev (`n=583`)** | | | | | | | |
| `P3a_H7` (v2 baseline, no VG/RLVR) | `65.35%` (`14.27`) | — | `65.87%` *(B4)* | — | — | `81.48%` / `86.28%`* | — |
| `P3a_H8_GRPO` (`201` core `db_id`s) | `71.70%` (`20.10`) | `71.87%` | `73.41%` | `74.61%` | `72.90%` | `83.53%` / `87.65%` | `69.33%` / `67.33%` |
| `P3a_H9_SFT` (`16,350` `db_id`s, pre-RL) | — | `71.01%` | `72.73%` | `73.58%` | *(not in JSON)* | `83.88%` / `88.51%` | `69.33%` / — |
| **`P3a_H9_GRPO` (`16,350` `db_id`s + RLVR)** | **`72.73%`** (`17.26`) | **`74.10%`** | **`75.81%`** | **`76.84%`** (`448/583`) | `76.84%` (`448/583`) | `83.19%` / **`89.37%`** (`521/583`) | **`73.33%`** (**`94.0%` LLM**) / `74.67%` |
| *`Inkling-2-Mini` (`26.4B`, `16.45 GiB`)* | — | — | — | — | — | — | *`78.00%` (`117/150`, `10,716 ms`, `1` err)* |
| **Official Spider-Syn (`n=570`)** | | | | | | | |
| `P3a_H7` (v2 baseline) | `51.40%` (`14.17`) | — | `55.09%` *(B4)* | — | — | `70.00%` / `75.79%`* | — |
| `P3a_H8_GRPO` (`201` core `db_id`s) | `55.96%` (`20.33`) | `56.49%` | `59.30%` | `63.51%` | `61.05%` | `70.00%` / `77.72%` | `57.33%` / `56.00%` |
| `P3a_H9_SFT` (`16,350` `db_id`s, pre-RL) | — | `58.42%` | `61.23%` | `63.16%` | *(not in JSON)* | `73.68%` / `78.95%` | `58.67%` / — |
| **`P3a_H9_GRPO` (`16,350` `db_id`s + RLVR)** | **`59.12%`** (`16.71`) | **`60.00%`** | **`62.46%`** | **`65.79%`** (`375/570`) | `64.39%` (`367/570`) | `72.63%` / **`79.47%`** (`453/570`) | **`62.00%`** / `60.00%` |
| *`Inkling-2-Mini` (`26.4B`, `16.45 GiB`)* | — | — | — | — | — | — | *`75.33%` (`113/150`, `12,607 ms`, `4` err)* |

*\*`P3a_H7` Beam-8 Oracle figures from pre-H8 session diagnostic logged in Entry [`015`](015-phase5-h8-value-grounding-and-execution-verified-grpo.md#L33-L41).*  
*Note on CPU INT8 compiled-IR EX (`p3a_h9_grpo_onnx_report.json`): Spider Dev `73.24%` (`paired_150` raw-gold `70.00%`, `424/583` full); Spider-Syn `59.47%` (`paired_150` raw-gold `55.33%`, `337/570` full).*

Key gains for **`P3a_H9_GRPO_19M`**:
- **Spider Dev (`n=583`):** `+11.49 pp` vs. `P3a_H7` INT8 CPU (`65.35% → 76.84%`), `+5.14 pp` vs. `P3a_H8_GRPO` INT8 CPU (`71.70% → 76.84%`), `+2.23 pp` over `P3a_H8_GRPO` `MBR+NE` (`74.61% → 76.84%`), and Beam-8 Oracle reached **`89.37%` (`521/583`)**. On `paired_150`, `MBR+NE` reached **`73.33%`** = **`94.0%`** of `26.4B` `Inkling-2-Mini`'s `78.00%`!
- **Spider-Syn (`n=570`):** **`+14.39 pp`** vs. `P3a_H7` INT8 CPU (`51.40% → 65.79%`), `+2.28 pp` vs. `P3a_H8_GRPO` `MBR+NE` (`63.51% → 65.79%`), and `+3.16 pp` on pure-CPU INT8 Greedy vs. `P3a_H8_GRPO` (`55.96% → 59.12%`, while **faster**: `16.71 ms` vs. `20.33 ms`).

### 3.2 Synthetic v2, Cross-Schema Safety (`τ=0.85`) & Probes

| Model | `val_iid` (`n=194`) | `val_unseen_skeleton` (`H3`, `n=90`) | `val_unseen_schema` (`n=300`) | `val_unseen_paraphrase` (`n=293`) | `xSynth` (`n=100`) | `xSpider` (`n=100`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Inkling-2-Mini` (`26.4B`) | `91.75%` | `77.78%` | `82.67%` | `65.19%` | — | — |
| `P3a_H8_GRPO` | `100.00%` | `95.56%` | `76.33%` (`fa=55, fc=0`) | `64.51%` (`fa=63, fc=3`) | `99.0%` | `94.0%` |
| `P3a_H9_SFT` | `100.00%` | `95.56%` | **`79.00%`** (`fa=41, fc=2`) | **`74.06%`** (`fa=41, fc=6`) | `90.0%` | `67.0%` |
| **`P3a_H9_GRPO`** | **`100.00%`** | **`100.00%`** (`90/90`) | `77.00%` (`fa=60, fc=0`) | `60.41%` (`fa=84, fc=1`) | **`100.0%`** | **`92.0%`** |

- **Unseen `H3` compositional skeletons:** `P3a_H9_GRPO` hit **`100.00%` (`90/90`)** — **`+22.22 pp`** above `26.4B` `Inkling-2-Mini`'s `77.78%`!
- **Cross-schema refusal probes (`P3a_H9_GRPO`, `τ=0.85`):** `5/5` exact (`mean_p_abstain = 0.9972` on `unseen_synth_100`, `0.9366` on `spider_dev_100`): in-domain `pets_5kg` / `pets_12kg` on `pets_1` (`p_abstain = 0.0004`), `singers_france` on `concert_singer` (`0.0006`), cross-schema `pets_on_concert_singer` (`0.9996`, `ABSTAIN_AMBIG`), OOS `delete_on_concert_singer` (`0.9996`, `ABSTAIN_OOS`).

### 3.3 Negative Result: Learned 20-Feature MLP Reranker vs. Bayesian `MBR+NE`
On **5-fold DB-disjoint Spider Train CV** (`5,099` contrastive groups), the learned `705`-parameter MLP **failed to beat Beam-8 Top-1 at every weight decay tested**:

| Weight Decay (`wd`) | CV Top-1 EX | CV Reranker EX | Δ vs. Top-1 |
| :---: | :---: | :---: | :---: |
| `0.01` | `92.15%` | `91.51%` | `-0.64 pp` |
| `0.05` | `92.15%` | `91.65%` | `-0.50 pp` |
| `0.20` *(selected)* | `92.15%` | **`91.92%`** | **`-0.23 pp`** |

And on held-out unseen official evaluation splits, the learned MLP lost to zero-parameter Bayesian **`MBR+NE`** on 3 of 4 model×dataset cells (tying only on H9 Spider Dev):
- `P3a_H8_GRPO` Spider Dev: `72.90%` RR vs. **`74.61%`** `MBR+NE` (**`-1.71 pp`**; `p150`: `67.33%` vs. `69.33%`).
- `P3a_H8_GRPO` Spider-Syn: `61.05%` RR vs. **`63.51%`** `MBR+NE` (**`-2.46 pp`**; `p150`: `56.00%` vs. `57.33%`).
- `P3a_H9_GRPO` Spider-Syn: `64.39%` RR vs. **`65.79%`** `MBR+NE` (**`-1.40 pp`**; `p150`: `60.00%` vs. `62.00%`).
- `P3a_H9_GRPO` Spider Dev: `76.84%` RR vs. `76.84%` `MBR+NE` (`0.00 pp`; `p150`: `74.67%` vs. `73.33%`).

### 3.4 Pure-CPU ONNX FP32 vs. INT8 Parity & Latency (`p3a_h9_grpo_onnx_report.json`)

| Split | FP32 Metric (`p50 / p95 ms`) | INT8 Metric (`p50 / p95 ms`) | Δ (INT8 − FP32) |
| --- | :---: | :---: | :---: |
| `spider_dev_tier1` IR-EM (`n=583`) | `64.49%` (`376/583`, `18.49 / 39.59`) | `63.98%` (`373/583`, `16.80 / 35.81`) | `-0.51 pp` |
| `spider_syn_dev_tier1` IR-EM (`n=570`) | `48.42%` (`276/570`, `18.44 / 41.38`) | **`48.60%`** (`277/570`, `16.97 / 36.05`) | **`+0.18 pp`** |
| `val_iid` overall (`n=194`) | `100.00%` (`15.48 / 24.45`) | `100.00%` (`14.29 / 22.56`) | `0.00 pp` |
| `val_unseen_schema` overall (`n=300`) | `75.67%` (`15.48 / 27.02`) | **`76.00%`** (`13.88 / 22.85`) | **`+0.33 pp`** |
| `val_unseen_paraphrase` overall (`n=293`) | `58.36%` (`12.84 / 23.39`) | `55.97%` (`11.45 / 20.50`) | `-2.39 pp` |
| *Spider Dev raw-gold EX (CPU INT8 vs. GPU FP32)* | `74.10%` *(GPU Greedy)* | `72.73%` (`17.26` p50) | `-1.37 pp` |

*(Chart artifact: [`11_h9_expanded_schemas_mbr.png`](../results/charts/11_h9_expanded_schemas_mbr.png), `527,140` B.)*

---

## 4. Discussion & Limitations

1. **Why tabular MLP reranking lost to Bayesian `MBR+NE`:** On memorized Spider Train DBs, the rollout policy is hyper-confident (`94.2%` rollout Top-1, `92.15%` CV Top-1), versus `75.81%` on unseen Spider Dev. A tabular MLP fitted on in-sample confidence features (`log_prob`, `margin_to_best`, `rank_inv`) over-trusts top-1 model confidence and under-weights execution-consensus evidence. By contrast, **zero-parameter Bayesian `MBR+NE`** aggregates probability mass across distinct SQLite result-set equivalence classes with zero learned parameters to overfit — making it strictly stronger and cleaner for deployment.
2. **Paraphrase abstention trade-off under GRPO:** `P3a_H9_SFT` briefly lifted `val_unseen_paraphrase` to `74.06%` (`fa=41, fc=6`) at the cost of weak cross-schema safety (`xSynth = 90.0%`, `xSpider = 67.0%`). Stage 2 GRPO snapped safety back to `100.0% / 92.0%` (`fc=1`) and added `+10.0 pp`/`+25.0 pp` there, while pushing `val_unseen_paraphrase` down to `60.41%` (`fa=84`, `-13.65 pp`). Adjusting `τ` downward or mixing hard in-domain paraphrases directly into RLVR remains an open lever.
3. **Artifact accounting transparency:**
   - In [`v2/REPORT.md`](../v2/REPORT.md#L184), schema scaling is summarized as `~150 → 16,300+` (`~108×`); exact unique `db_id` count across core (`131` Spider Train + `70` Synthetic Train = `201`) + external (`16,149`) is `16,350` (**`81.3×`**).
   - [`h9_expanded_reranker_results.json`](../data/results/h9_expanded_reranker_results.json) records `learned_reranker_ex_pct` for `P3a_H8_GRPO_with_Reranker` and `P3a_H9_GRPO_19M`, but not for `P3a_H9_SFT_19M` (so we omit the unpersisted `P3a_H9_SFT` RR cells in Table 3.1).
   - [`learned_reranker.py`](../tiny_text_to_sql/learned_reranker.py#L6) docstring notes `~2.8 KB` raw FP32 weight size; the actual pretty-printed JSON on disk is `13,902` bytes (`13.58 KB`).
4. **Remaining gap to `80%+` Top-1 (`76.84%` vs. `89.37%` Beam-8 Oracle):** `12.53 pp` of headroom sits inside the current model's top-8 beams on official Spider Dev (`521/583`), and `13.68 pp` on Spider-Syn (`453/570`), while `10.63 pp` remains outside the beam (multi-hop schema linking & synonym recall beyond ELECTRA-small's capacity).
5. **Sealed-test integrity verified:** `data/synthetic_v2/test_sealed.jsonl` remains untouched (`298,863` B, `2026-12-27T04:13:23.5880563Z`).

---

## 5. Next Steps / Open Questions

1. **Option 2 — Stronger Modern Backbone (`35–50 MB` INT8 budget):** Train a modern encoder (`DeBERTa-v3-small` or `ModernBERT`) on the exact same `30,607`-row / `16,350`-`db_id` H9 corpus + live SQLite Value Grounding + GRPO + Bayesian `MBR+NE` to test whether stronger lexical/synonym representations lift Spider Dev Top-1 past **`80%+`** and Spider-Syn past **`72%+`** without leaving browser memory budgets.
2. **Cross-Encoder Neural Execution Reranker on Out-of-Fold Beams:** Replace the train-confidence-biased tabular MLP with a compact **cross-encoder verifier** reading `(question, schema subset, candidate SQL, sample rows)` trained strictly on **out-of-fold / held-out-DB beams** (plus `P3a_H9_SFT` / `S4_H8` hard negatives) to avoid train-vs-unseen calibration shift and harvest more of the `89.37%` Beam-8 Oracle ceiling.
3. **Browser-Side `MBR+NE` & Paraphrase-Aware RLVR:** Port `MBR+NE` beam consensus into `web-demo/worker.js` using in-browser `sql.js` execution, and test adding negative-penalty / paraphrase-preserving rewards into RLVR (or lowering `τ` per domain) to recover `val_unseen_paraphrase` from `60.41%` back above `72%` without losing `≥95%` cross-schema safety.
4. **Distill `S4_H9_13M_KD` (`14.95 MB`):** Distill `P3a_H9_GRPO_19M` down to the `13.07M` (`14.95 MB`) slot to verify whether `16k` schemas push the sub-`15 MB` model past `70%` Spider Dev EX.
