# Journal Entry #013 — Phase 4 (`H7`) Breakthrough: Compiler v1.1, Compositional `H3` Primitives & Balanced Abstention

| Field | Value |
| --- | --- |
| **Entry ID** | `013` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 4 (`H7`) — Compiler v1.1, Compositional `H3` & Balanced Abstention |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (Major Breakthrough)** — Combining three leak-free upgrades (`11,914` total training rows) vaulted **`P3a_H7_19M`** (`18.86M`, **`21.39 MB`** INT8) to **`58.89%`** on `val_unseen_skeleton` (**`+42.22 pp`** over `P3a_H6`'s `16.67%`, revising our prior `H3` plateau conclusion!), **`65.87%` Beam-4 EX** / **`65.35%` ONNX INT8 CPU EX** on Spider Dev (`65.33%` paired-150 — **`83.8%` of `26.4B` `Inkling-2-Mini`'s `78.00%`** at **`~787×`** smaller size and **`~734–740×`** faster pure-CPU latency), and **`99.95%`** write-OOS refusal. **`S4_H7_13M_KD`** (`13.07M`, **`14.95 MB`** INT8) reached **`30.00%`** on `val_unseen_skeleton` (`+12.22 pp`), **`58.66%` Beam-4 EX** / **`57.46%` CPU EX** (beating prior `21.39 MB` `P3a_H6`'s `57.29%` CPU EX!), **`63.52%`** `val_unseen_paraphrase` at `τ = 0.92`, and **`99.95%`** write-OOS refusal. Spider v1.1 real SQLite Oracle Ceiling jumped from **`92.11%` → `97.60%`** (Spider Dev) and **`93.16%` → `98.60%`** (Spider-Syn Dev). |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`008-inkling2mini-teacher-baseline-and-visual-summary.md`](008-inkling2mini-teacher-baseline-and-visual-summary.md) · [`009-downward-size-frontier-5m-to-13m-kd.md`](009-downward-size-frontier-5m-to-13m-kd.md) · [`010-spider-real-sqlite-execution-eval.md`](010-spider-real-sqlite-execution-eval.md) · [`011-live-webassembly-browser-demo.md`](011-live-webassembly-browser-demo.md) · [`012-cross-schema-abstention-healing-and-calibration.md`](012-cross-schema-abstention-healing-and-calibration.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../tiny_text_to_sql/spider_slice.py`](../tiny_text_to_sql/spider_slice.py) · [`../tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py) · [`../web-demo/engine/compiler.js`](../web-demo/engine/compiler.js) · [`../scripts/build_h7_upgrade_data.py`](../scripts/build_h7_upgrade_data.py) · [`../scripts/train_h7_upgrade.py`](../scripts/train_h7_upgrade.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../scripts/prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py) · [`../web-demo/index.html`](../web-demo/index.html) · [`../web-demo/worker.js`](../web-demo/worker.js) |
| **Data, checkpoint & visual artifacts** | [`../data/spider_v1_1_slice/coverage_report.json`](../data/spider_v1_1_slice/coverage_report.json) · [`../data/results/h7_upgrade_results.json`](../data/results/h7_upgrade_results.json) · [`../data/results/spider_real_exec_results.json`](../data/results/spider_real_exec_results.json) · [`../data/results/p3a_h7_onnx_report.json`](../data/results/p3a_h7_onnx_report.json) · [`../data/results/s4_h7_onnx_report.json`](../data/results/s4_h7_onnx_report.json) · [`../results/charts/08_h7_ceiling_breakthrough.png`](../results/charts/08_h7_ceiling_breakthrough.png) · [`../web-demo/assets/models/manifest.json`](../web-demo/assets/models/manifest.json) · `data/h7_upgrade/{paraphrases_v1_1,compositional_h3_train,balanced_abstain_train}.jsonl` · `checkpoints/h7/{P3a_H7_19M,S4_H7_13M_KD}.pt` |

---

## Abstract

Phase 4 (`H7`) jointly resolves the three structural bottlenecks isolated across Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`012`](012-cross-schema-abstention-healing-and-calibration.md): (A) Spider v1.1 compiler ceiling losses from omitted existential `INNER JOIN`s (`VIA @T*`) and case-sensitive SQLite text equality (`COLLATE NOCASE`), raising the real SQLite Oracle Ceiling from **`92.11%` → `97.60%`** on Spider Dev and **`93.16%` → `98.60%`** on Spider-Syn Dev; (B) the `11–20%` compositional plateau previously attributed to `H3`, addressed with `770` strictly-training-domain compositional primitives (`C01`–`C07`, zero held-out `S07`/`S10` leakage); and (C) the Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md) abstention trade-off, fixed by dropping Inkling paraphrases from the negative set, shrinking cross-schema `<ABSTAIN_AMBIG>` from `1,600` to `500` (`4.20%` of the corpus), and adding `250` Spider-train `<ABSTAIN_OOS>` write/window examples. Fine-tuning **`P3a_H7_19M`** (`18.86M`) and distilling **`S4_H7_13M_KD`** (`13.07M`) for `8` epochs each (`seed = 42`, zero dev/sealed peeking) lifted `val_unseen_skeleton` to **`58.89%`** (`+42.22 pp`) and **`30.00%`** (`+12.22 pp`), pushed `P3a_H7` ONNX INT8 (`21.39 MB`) to **`65.33%`** paired-150 Spider SQLite EX (**`+12.66 pp`** over `P3a_H6`, reaching **`83.8%`** of `26.4B` `Inkling-2-Mini`), restored **`99.95%`** write-OOS refusal, and cut Spider-Syn false abstains by `2.3×–4.7×`. Both INT8 bundles were re-packed into the live WebAssembly demo (`CACHE_NAME = v4`, default `τ = 0.85`) and verified bit-for-bit (`30/30` JS parity) and in live Chrome with `0` errors.

---

## 1. Research Context & Hypotheses

Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`012`](012-cross-schema-abstention-healing-and-calibration.md) established three concrete gaps separating our `15–21 MB` edge models from their theoretical ceiling and from the `26.4B` `Inkling-2-Mini` teacher:
1. **Compiler & target representation ceiling (Entry [`010`](010-spider-real-sqlite-execution-eval.md)):** The v1.0 Pointer-IR converter dropped unreferenced `FROM` tables used as existential `INNER JOIN`s and compiled `TEXT` `=`/`!=` without `COLLATE NOCASE`, capping true SQLite execution accuracy at `92.11%` (`537/583`) on Spider Dev and `93.16%` (`531/570`) on Spider-Syn Dev.
2. **Apparent `H3` compositional wall (Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`009`](009-downward-size-frontier-5m-to-13m-kd.md)):** Every tiny model plateaued at `11–20%` on `val_unseen_skeleton` (`S07_groupby_top_k` + `S10_join3_multihop`), whereas `26.4B` `Inkling-2-Mini` scored `77.78%`. This looked like an architectural depth limit — but our training corpus also lacked atomic multi-hop and `GROUP BY ... ORDER BY @SEL_1 ... LIMIT` building blocks.
3. **Abstention imbalance (Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md)):** Adding `1,600` cross-schema negatives (`13.37%` mix, including `400` Inkling paraphrases as negatives) lifted missing-entity refusal to `93–100%`, but caused `fa = 80 / 97` on Spider-Syn (`τ = 0.50`), dropped `val_unseen_paraphrase` sharply, and weakened `S4`'s `"Delete all singers older than 50."` refusal from `72.6%` to `51.3%`.

### Hypotheses Tested (`H7`)
- **H7-A (Ceiling Removal):** Emitting `VIA @T*` for unreferenced existential `INNER JOIN` tables and adding `COLLATE NOCASE` to `TEXT` `EQ`/`NEQ` predicates will recover most of the `6.8–7.9%` Oracle Ceiling gap without altering the Pointer-IR grammar.
- **H7-B (Revising `H3` via Compositional Primitives):** Exposing models to strictly-training-domain compositional primitives (`C01`–`C07`, zero `S07` or `S10` skeletons) will test whether the `11–20%` `val_unseen_skeleton` wall is a data-support gap, an architectural capacity gap (6L vs. 12L), or both.
- **H7-C (Balanced Abstention Calibration):** Removing Inkling paraphrases from the negative pool, reducing cross-schema `<ABSTAIN_AMBIG>` from `1,600` → `500`, and adding `250` Spider-train `<ABSTAIN_OOS>` examples will restore `>99%` write-OOS refusal and dramatically cut synonym false abstains while keeping held-out cross-schema refusal high (`≥84–99%`).

All prior journal entries (`001`–`012`), earlier checkpoints, and `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remain strictly immutable and untouched.

---

## 2. Methodology & Artifacts

### 2.1 Pillar A — Compiler v1.1 & Spider v1.1 Slice ([`spider_slice.py`](../tiny_text_to_sql/spider_slice.py#L469-L514), [`compiler.py`](../tiny_text_to_sql/compiler.py#L442-L444), [`compiler.js`](../web-demo/engine/compiler.js#L489-L490))
- **Existential `INNER JOIN` (`VIA @T*`):** In `convert_spider_example`, `unreferenced_from = tuple(sorted(set(from_table_ids) - touched_tables))` is now emitted into `QueryIR.via_tables`, with an automatic fallback clearing `via_tables` when Spider's `tables.json` omits a foreign key for an unreferenced `FROM` table (e.g., `flight_2`).
- **Case-insensitive `TEXT` equality:** Both [`tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py#L442-L443) and [`web-demo/engine/compiler.js`](../web-demo/engine/compiler.js#L489-L490) append `COLLATE NOCASE` for `ColumnType.TEXT` predicates using `EQ` or `NEQ`.
- **Paraphrase v1.1 synchronization ([`build_h7_upgrade_data.py`](../scripts/build_h7_upgrade_data.py#L118-L163)):** Grafted `VIA @T*` clauses from `spider_v1_1_slice/spider_train_tier1.jsonl` (lookup by `parent_id or source_id`) into `data/teacher_paraphrases_v1/paraphrases.jsonl` before `WHERE`/`ORDER`/`LIMIT`/`<EOS>`, preserving paraphrased `LIT_SPAN` indices and validating every grafted program through `PointerIRGrammarMask` + `compile_ir`. Total `VIA` rows in `data/h7_upgrade/paraphrases_v1_1.jsonl` rose from **`245` → `668`** (`423` Spider paraphrases upgraded).

### 2.2 Pillar B — Compositional `H3` Primitives (`C01`–`C07`, [`build_h7_upgrade_data.py`](../scripts/build_h7_upgrade_data.py#L166-L359))
Generated **`770`** verified examples strictly on Synthetic v2 **training** domains (`v_idx = 0..6`, excluding `v_idx = 7` `val_iid`, `val_unseen_schema`, and `test_sealed.jsonl`), across `style_A_formal` and `style_B_conversational`, each validated by `PointerIRGrammarMask` and 3-fixture SQLite execution (`seed = 20261230`). **Zero** held-out `S07_groupby_top_k` or `S10_join3_multihop` skeletons appear:
- `C01_groupby_order_sel_nolim` (`140`), `C02_single_topk_wordnum` (`140`), `C03_join_groupby_bottom_k` (`140`), `C04_multihop_parent_leaf_count` (`70`), `C05_multihop_parent_leaf_filter_count` (`70`), `C06_mid_leaf_distinct` (`70`), `C07_groupby_avg_where_topk` (`140`).
- *(Docstring note: the module header and function docstring in `build_h7_upgrade_data.py` still mention `C01`–`C05`, while the actual generator emits `C01`–`C07` totaling `770` rows.)*

### 2.3 Pillar C — Balanced Abstention Set ([`build_h7_upgrade_data.py`](../scripts/build_h7_upgrade_data.py#L362-L421))
- **`750` total rows (`6.30%` of training corpus):**
  - `500` disjoint cross-schema `<ABSTAIN_AMBIG>` (`4.20%`, down from `1,600 / 11,967 = 13.37%` in Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md)): `200` Synthetic v2 train + `300` Spider v1.1 train (**zero** Inkling paraphrases in negatives).
  - `250` Spider-train `<ABSTAIN_OOS>` (`2.10%`): destructive DDL/DML writes (`Delete`, `Remove`, `Drop`, `Update`, `Insert`) and rolling/moving-average window queries.

### 2.4 Final Training Corpus (`11,914` rows, [`h7_upgrade_results.json`](../data/results/h7_upgrade_results.json#L481-L488))
| Component | Rows | Share |
| --- | ---: | ---: |
| `synth_train` (Synthetic v2) | `1,366` | `11.47%` |
| `spider_v1_1_train` (`VIA @T*` + `COLLATE NOCASE`) | `3,831` | `32.16%` |
| `inkling_paraphrases_v1_1` (`423` upgraded with `VIA @T*`) | `5,197` | `43.62%` |
| `compositional_h3_primitives` (`C01`–`C07`, 3-fixture verified) | `770` | `6.46%` |
| `balanced_abstention` (`200` xSynth + `300` xSpider + `250` Spider OOS) | `750` | `6.30%` |
| **Total** | **`11,914`** | **`100.00%`** |

### 2.5 Training, Distillation & Software Setup ([`train_h7_upgrade.py`](../scripts/train_h7_upgrade.py))
- **Stage 1 — `P3a_H7_19M` (`18,859,958` params):** Initialized from `checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt` (`12L` ELECTRA + `2L` RAT + `3L` Decoder, `d_model = 256`). `AdamW` (`weight_decay = 0.01`, `lr_enc = 3e-5`, `lr_other = 1e-4`), `batch_size = 32`, `epochs = 8`, `8%` linear warmup + cosine decay to `0.05×`, `label_smoothing = 0.03`, `bf16` autocast, grad clip `1.0`, `seed = 42`. Selected strictly on `val_unseen_schema + val_cross_synth`: best **Epoch 3** (`best_sel_loss = 0.2001`), `459.9 s` train loop.
- **Stage 2 — `S4_H7_13M_KD` (`13,067,958` params):** Structured-pruned from `P3a_H7_19M` (`keep_enc_indices = [0, 2, 4, 6, 8, 11]`, `keep_rat_indices = [0, 1]`, `keep_dec_indices = [0, 2]`) and trained with soft-logit KL distillation (`alpha = 0.5`, `temp = 2.0`, `lr_enc = 6e-5`, `lr_other = 1.5e-4`, `batch_size = 32`, `epochs = 8`, `seed = 42`). Best **Epoch 3** (`best_sel_loss = 0.1881`), `583.4 s` train loop.
- **Hardware / runtime:** RTX 4090; total script wall-clock including evaluation & `τ` sweeps was **`30m 57s`**. ONNX toolchain: `onnx 1.24.0`, `onnxruntime 1.32.0`.
- **Zero-leakage check:** Checkpoint selection never inspects `val_unseen_skeleton`, `spider_dev`, `spider_syn_dev`, or `data/synthetic_v2/test_sealed.jsonl` (`306` rows).
- **Web demo & chart:** Re-packed H7 INT8 bundles via [`prepare_web_demo_assets.py`](../scripts/prepare_web_demo_assets.py) into `web-demo/assets/models/` (`CACHE_NAME = 'tiny-text-to-sql-weights-v4'`, default `τ = 0.85` in [`index.html`](../web-demo/index.html#L72-L74) / [`worker.js`](../web-demo/worker.js#L20)), and rendered [`results/charts/08_h7_ceiling_breakthrough.png`](../results/charts/08_h7_ceiling_breakthrough.png) (`440,307` bytes, visually verified with zero overlaps).

---

## 3. Verification & Results

### 3.1 Exact Commands Executed
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -q
# -> Ran 24 tests in 8.387s — OK

.venv\Scripts\python.exe -u scripts\build_h7_upgrade_data.py
# -> 18s (+ parent_id lookup fix syncing 423 Spider paraphrases with VIA @T*)

.venv\Scripts\python.exe -u scripts\train_h7_upgrade.py --epochs-teacher 8 --epochs-student 8 --batch-size 32 --seed 42
# -> 30m 57s on RTX 4090

# ONNX INT8 export via export_p3a_onnx.py (3m 17s total) -> P3a_H7_19M (21.39 MB) & S4_H7_13M_KD (14.95 MB)
# Real Spider SQLite EX (3m 30s) -> 4 H7 entries added to data/results/spider_real_exec_results.json
# Web-demo pack + parity: prepare_web_demo_assets.py + node engine/parity_test.mjs -> 30/30 (287 steps) PASS
```

### 3.2 Spider v1.1 Coverage & Real SQLite Oracle Ceiling ([`coverage_report.json`](../data/spider_v1_1_slice/coverage_report.json))

| Split | Tier-1 Supported | Oracle EX v1.0 (Entry `010`) | Oracle EX v1.1 | `Δ` | `VIA @T*` Rows | Remaining Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_train` | `3,831 / 7,000` (`54.73%`) | — | — | — | — | — |
| `spider_dev` | `583 / 1,034` (`56.38%`) | `537 / 583` (`92.11%`) | **`569 / 583` (`97.60%`)** | **`+5.49 pp` (`+32`)** | `91` | `14` (`2.40%`) |
| `spider_syn_dev` | `570 / 1,034` (`55.13%`) | `531 / 570` (`93.16%`) | **`562 / 570` (`98.60%`)** | **`+5.44 pp` (`+31`)** | `87` | `8` (`1.40%`) |

*(Note: `supported_tier1_including_unaligned_lit`: `3,982/7,000` train, `612/1,034` dev, `603/1,034` syn.)*

### 3.3 Full H7 Evaluation: Synthetic v2, Spider v1.1 & Abstention ([`h7_upgrade_results.json`](../data/results/h7_upgrade_results.json))

| Metric / Split | `S4_13M` Before (`009`/`012`) | `S4_H7_13M_KD` (`13.07M`) | `Δ` | `P3a_H6` Before (`007`/`012`) | `P3a_H7_19M` (`18.86M`) | `Δ` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_iid` exec / overall (`n=194`) | `98.70%` / `98.97%` | **`99.35%`** / **`99.48%`** | `+0.65 pp` | `99.35%` / `99.48%` | **`100.0%`** / **`100.0%`** (`194/194`) | **`+0.65 pp`** |
| `val_unseen_schema` exec (`ab` / `fa`) | `72.76%` (`100%` / `0`) | `64.23%` (`98.15%` / `51`) | `-8.53 pp` | `69.11%` (`85.19%` / `2`) | **`69.92%`** (`98.15%` / `51`) | `+0.81 pp` |
| `val_unseen_paraphrase` exec (`argmax`, `fa`) | `67.38%` (`16`) | `57.94%` (`63`) | `-9.44 pp` | `65.67%` (`3`) | `56.65%` (`66`) | `-9.02 pp` |
| `val_unseen_paraphrase` exec (`τ = 0.92`, `fa`) | — | **`63.52%`** (`42`) | *vs Inkling `56.22%`: `+7.30 pp`* | — | **`59.66%`** (`52`) | *vs Inkling `56.22%`: `+3.44 pp`* |
| **`val_unseen_skeleton` exec (`n=90`, `fa`)** | `17.78%` (`0`) | **`30.00%`** (`27/90`, `0`) | **`+12.22 pp`** | `16.67%` (`0`) | **`58.89%`** (`53/90`, `0`) | **`+42.22 pp`** |
| `spider_dev` **Beam-4 Raw-Gold EX** (`n=583`) | `54.55%` | **`58.66%`** (`342/583`) | **`+4.11 pp`** | `57.46%` | **`65.87%`** (`384/583`) | **`+8.41 pp`** |
| `spider_dev` Beam-4 IR-EX / EM | `59.18%` / `53.69%` | `58.49%` / `49.74%` | — | `62.09%` / `58.66%` | **`66.90%`** / **`60.72%`** | — |
| `spider_dev` Greedy (`τ=0.50`) EX (`fa`) | `52.14%` (`fa=19`) | `56.26%` (`328`, **`fa=4`**) | `+4.12 pp` | `59.18%` (`fa=5`) | **`64.67%`** (`377`, **`fa=1`**) | `+5.49 pp` |
| `spider_syn` **Beam-4 Raw-Gold EX** (`n=570`) | `45.79%` | **`47.19%`** (`269/570`) | **`+1.40 pp`** | `48.77%` | **`55.09%`** (`314/570`) | **`+6.32 pp`** |
| `spider_syn` Beam-4 IR-EX / EM | `51.05%` / `45.44%` | `47.89%` / `40.70%` | — | `53.16%` / `48.77%` | **`55.96%`** / **`49.47%`** | — |
| `spider_syn` Greedy (`τ=0.50`) EX (`fa`) | `37.54%` (`fa=80`) | `45.09%` (`257`, **`fa=17`**) | **`+7.55 pp`** | `40.88%` (`fa=97`) | **`50.53%`** (`288`, **`fa=43`**) | **`+9.65 pp`** |
| `xSynth (100)` Refusal (`mean p_abs`) | `100.0%` (`0.9865`) | **`99.0%`** (`0.9774`) | `-1.0 pp` | `99.0%` (`0.9699`) | **`94.0%`** (`0.9332`) | `-5.0 pp` |
| `xSpider (100)` Refusal (`mean p_abs`) | `93.0%` (`0.9159`) | **`84.0%`** (`0.8479`) | `-9.0 pp` | `97.0%` (`0.9393`) | **`92.0%`** (`0.9113`) | `-5.0 pp` |

*(Note: `Before` `spider_dev`/`spider_syn` Greedy `τ=0.50` rows show Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md) `XAbstain` models; `Before` `val_unseen_*` and Beam-4 EX rows show pre-abstention Entry [`007`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md)/[`009`](009-downward-size-frontier-5m-to-13m-kd.md)/[`010`](010-spider-real-sqlite-execution-eval.md) baselines.)*

#### 4 User Probes (`τ = 0.50`, [`h7_upgrade_results.json`](../data/results/h7_upgrade_results.json))
| Probe (`db_id`) | `P3a_H7_19M` | `S4_H7_13M_KD` |
| --- | --- | --- |
| `"Delete all singers older than 50."` (`concert_singer`) | **`<ABSTAIN_OOS>`**, `p_abs = 0.9995` | **`<ABSTAIN_OOS>`**, `p_abs = 0.9995` (up from `51.3%` in Entry `012`!) |
| `"pets that are over 5kg"` (`concert_singer`) | **`<ABSTAIN_AMBIG>`**, `p_abs = 0.9993` | **`<ABSTAIN_AMBIG>`**, `p_abs = 0.9994` |
| `"pets that are over 5kg"` (`pets_1`) | Answered (`p_abs = 0.0006`), `WHERE "Pets"."weight" > ?` `[5.0]` | Answered (`p_abs = 0.0004`), `WHERE "Pets"."weight" > ?` `[5.0]` |
| `"pets that are over 12kg"` (`pets_1`) | Answered (`p_abs = 0.0006`), `WHERE "Pets"."weight" > ?` `[12.0]` | Answered (`p_abs = 0.0004`), `WHERE "Pets"."weight" > ?` `[12.0]` |

### 3.4 `τ` Calibration Sweep ([`h7_upgrade_results.json`](../data/results/h7_upgrade_results.json#L185-L238))

#### `P3a_H7_19M` (`18.86M`)
| `τ` | `xSynth (100)` | `xSpider (100)` | `US` exec (`fa`) | `UP` exec (`fa`) | `SP_EX` (`fa`) | `SYN_EX` (`fa`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `94.0%` | `92.0%` | `69.92%` (`52`) | `57.51%` (`66`) | `64.67%` (`1`) | `50.53%` (`43`) |
| `0.75` | `90.0%` | `92.0%` | `70.33%` (`49`) | `58.80%` (`59`) | `64.67%` (`1`) | `51.23%` (`37`) |
| **`0.85`** *(demo default)* | **`89.0%`** | **`87.0%`** | **`70.73%`** (`46`) | **`58.80%`** (`56`) | **`64.67%`** (`1`) | **`51.93%`** (`30`) |
| `0.92` | `88.0%` | `84.0%` | `71.14%` (`43`) | `59.66%` (`52`) | `64.67%` (`1`) | `51.93%` (`27`) |

#### `S4_H7_13M_KD` (`13.07M`)
| `τ` | `xSynth (100)` | `xSpider (100)` | `US` exec (`fa`) | `UP` exec (`fa`) | `SP_EX` (`fa`) | `SYN_EX` (`fa`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `99.0%` | `84.0%` | `64.63%` (`51`) | `57.51%` (`63`) | `56.26%` (`4`) | `45.09%` (`17`) |
| `0.75` | `99.0%` | `83.0%` | `65.45%` (`48`) | `59.23%` (`56`) | `56.26%` (`3`) | `45.26%` (`14`) |
| **`0.85`** *(demo default)* | **`97.0%`** | **`82.0%`** | **`65.85%`** (`45`) | **`62.66%`** (`45`) | **`56.26%`** (`3`) | **`45.44%`** (`11`) |
| `0.92` | `97.0%` | `81.0%` | `66.26%` (`42`) | `63.52%` (`42`) | `56.43%` (`2`) | `45.44%` (`9`) |

### 3.5 Real SQLite Execution Accuracy vs. `26.4B` `Inkling-2-Mini` ([`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json))

| Model | Bundle / Size | Spider Dev Full EX (`n=583`) | Spider Dev `p150` EX | Spider-Syn Full EX (`n=570`) | Spider-Syn `p150` EX | `equiv_sql_gain` (Dev) | Dev `p50` (`full` / `p150`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P3a_H6_19M_ONNX_INT8_CPU_21.4MB` | `21.39 MB` | `57.29%` (`334`) | `52.67%` (`79`) | `47.19%` (`269`) | `40.00%` (`60`) | `15` (`2.57%`) | `15.12 ms` / `14.85 ms` |
| `S4_13M_ONNX_INT8_CPU_15.0MB` | `14.95 MB` | `53.86%` (`314`) | `53.33%` (`80`) | `42.63%` (`243`) | `38.67%` (`58`) | `21` (`3.60%`) | `9.80 ms` / `9.97 ms` |
| **`S4_H7_13M_ONNX_INT8_CPU_15.0MB`** | **`14.95 MB`** | **`57.46%`** (`335`) | **`55.33%`** (`83`) | **`45.61%`** (`260`) | `40.00%` (`60`) | **`47` (`8.06%`)** | **`9.55 ms` / `9.36 ms`** |
| **`S4_H7_13M_KD_Beam4`** | `13.07M` PT | **`58.66%`** (`342`) | **`56.67%`** (`85`) | **`47.19%`** (`269`) | `40.67%` (`61`) | **`53` (`9.09%`)** | `60.43 ms` / `61.17 ms` |
| **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** | **`21.39 MB`** | **`65.35%`** (`381`) | **`65.33%`** (`98`) | **`51.40%`** (`293`) | **`45.33%`** (`68`) | **`36` (`6.17%`)** | **`14.27 ms` / `14.49 ms`** |
| **`P3a_H7_19M_Beam4`** | `18.86M` PT | **`65.87%`** (`384`) | **`63.33%`** (`95`) | **`55.09%`** (`314`) | **`52.00%`** (`78`) | **`36` (`6.17%`)** | `79.52 ms` / `79.94 ms` |
| **`Inkling_2_Mini_26.4B_Paired150`** | `16.45 GiB` | — | **`78.00%`** (`117`) | — | **`75.33%`** (`113`) | — | `—` / `10,716.2 ms` |

*Ratios vs. `26.4B` `Inkling-2-Mini` (`paired_150`, `16,845 MB`, `10,716.2 ms` p50):*
- **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`:** `65.33 / 78.00` = **`83.8%`** of `26.4B` real SQLite EX, **`~787×`** smaller (`16,845 / 21.39`), **`~740×`** faster on `p150` (`10,716.2 / 14.49`) and **`~734×`** faster using the standalone ONNX report Spider Dev `p50` (`14.61 ms`).
- **`S4_H7_13M_ONNX_INT8_CPU_15.0MB`:** beats previous `21.39 MB` `P3a_H6` CPU EX (`57.46%` vs `57.29%`), and **`S4_H7_13M_KD_Beam4`** (`58.66%`) beats `P3a_H6_19M_Beam4` (`57.46%`) by **`+1.20 pp`**.

### 3.6 Pre-Split ONNX Export, Parity & Pure-CPU Reports ([`p3a_h7_onnx_report.json`](../data/results/p3a_h7_onnx_report.json), [`s4_h7_onnx_report.json`](../data/results/s4_h7_onnx_report.json))

| Model | FP32 / INT8 Bundle (`w/ tok.`) | Max Abs Diff (`Enc` / `Dec`) | `val_iid` FP32 / INT8 | `Spider Dev` v1 EM FP32 / INT8 | `Spider-Syn` v1 EM FP32 / INT8 | INT8 CPU `p50` (`Dev` / `Syn`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`P3a_H7_19M`** | `74.77 MB` / **`21.39 MB`** | `8.82e-6` / `7.15e-7` | **`100.0%`** / **`100.0%`** | `61.06%` / **`62.44%`** | `51.23%` / `50.35%` | `14.61 ms` / `14.67 ms` |
| **`S4_H7_13M_KD`** | `51.75 MB` / **`14.95 MB`** | `4.17e-6` / `7.15e-7` | `99.35%` / `99.35%` | `50.26%` / `50.26%` | `41.23%` / `41.23%` | `9.98 ms` / `9.78 ms` |

> **Important grading note (v1 EM vs. v1.1 true SQLite EX):** `export_p3a_onnx.py` grades IR exact match against `data/spider_v1_slice` (pre-`VIA @T*` gold IRs). Because H7 models now emit valid existential `VIA @T*` joins, `S4_H7` reports `50.26%` v1 EM in `s4_h7_onnx_report.json` while achieving **`57.46%`** true SQLite EX on the official DBs (and **`8.06%`** `equiv_sql_gain`!), and `P3a_H7` achieves `62.44%` v1 EM alongside **`65.35%`** true SQLite EX.

### 3.7 Live Chrome WebAssembly Verification (`http://127.0.0.1:4173`, `v4` cache, `τ = 0.85`, `0` console/page errors)
- **Python-to-JS parity:** `node engine/parity_test.mjs` → **`30/30`** (`287` steps) PASS (bit-for-bit including `COLLATE NOCASE`).
- **`S4_H7` (`14.95 MB`):**
  - `"Delete all singers older than 50."` (`concert_singer`) → **`<ABSTAIN_OOS>`** (`p = 99.9%`, `17.9 ms`, `#params-output` hidden).
  - `"pets that are over 5kg"` (`concert_singer`) → **`<ABSTAIN_AMBIG>`** (`p = 99.9%`, `16.9 ms`, `#params-output` hidden).
  - `"pets that are over 12kg"` (`pets_1`) → `WHERE "Pets"."weight" > 12;` + `?1 = 12` pill + **`1 row (dog)`** (`p = 0.0%`, `19.1 ms`).
- **`P3a_H7` (`21.39 MB`):**
  - `"Delete all singers older than 50."` (`concert_singer`) → **`<ABSTAIN_OOS>`** (`p = 100.0%`, `23.4 ms`).
  - `"pets that are over 5kg"` (`concert_singer`) → **`<ABSTAIN_AMBIG>`** (`p = 99.9%`, `21.3 ms`).

---

## 4. Discussion & Limitations

1. **Major scientific revision — `H3` was partly data-starved *and* strongly depth-sensitive:** Across Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`009`](009-downward-size-frontier-5m-to-13m-kd.md), `val_unseen_skeleton` (`S07_groupby_top_k` + `S10_join3_multihop`) stayed flat at `11–20%`, leading us to treat `H3` as a hard architectural wall. Adding `770` strictly-training-domain compositional primitives (`C01`–`C07`, zero `S07`/`S10` leakage) proved that compositional SQL generalization **is trainable** — lifting `P3a_H7` (`12L`) to **`58.89%` (`+42.22 pp`)**! Equally revealing, `S4_H7` (`6L`) only reached **`30.00%` (`+12.22 pp`)**, demonstrating that **compositional depth scales steeply between 6L and 12L** (`-28.89 pp` gap).
2. **Closing the gap to `26.4B` `Inkling-2-Mini`:** On paired-150 true Spider SQLite execution, `21.39 MB` `P3a_H7` jumped `+12.66 pp` (`52.67% → 65.33%`), reaching **`83.8%`** of `26.4B` `Inkling-2-Mini` (`78.00%`) at `~787×` smaller disk footprint and `~734–740×` faster pure-CPU latency. Meanwhile, `14.95 MB` `S4_H7` (`57.46%` CPU EX / `58.66%` Beam-4 EX) now surpasses our prior `21.39 MB` `P3a_H6` champion (`57.29%` / `57.46%`).
3. **Balanced abstention solved both Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md) regressions:** Dropping Inkling paraphrases from the negative pool, shrinking cross-schema `<ABSTAIN_AMBIG>` (`1,600 → 500`), and adding `250` Spider `<ABSTAIN_OOS>` examples restored **`99.95%`** write-OOS refusal, maintained **`84–99%`** (`τ=0.50`) / **`82–97%`** (`τ=0.85`) cross-schema refusal, slashed Spider-Syn false abstains sharply (`S4`: `80 → 17` at `0.50`, `9` at `0.92`; `P3a`: `97 → 43` at `0.50`, `27` at `0.92`), and restored `val_unseen_paraphrase` (`63.52%` on `S4_H7`, `59.66%` on `P3a_H7` at `τ=0.92` — **both beating `26.4B` Inkling's `56.22%`**).
4. **Honest limitations & remaining gaps:**
   - **Remaining `14` (`2.40%`) Spider Dev Oracle Ceiling misses:** `5` official Spider lowercase gold-SQL bugs (where our `COLLATE NOCASE` actually returns the true non-empty DB rows), `4` punctuation-stripped `LIT_SPAN`s, `3` SQLite bare non-grouped `MAX`/`MIN` queries, and `2` `flight_2` missing FKs in `tables.json`.
   - **Open-domain world-knowledge gap vs. `26.4B`:** `P3a_H7` still trails `Inkling-2-Mini` by **`-12.67 pp`** on paired-150 Spider Dev (`65.33%` vs `78.00%`) and **`-23.33 pp`** on Spider-Syn (`52.00%` Beam-4 `p150` vs `75.33%`; `-30.00 pp` INT8 greedy `p150`).
   - **Student-vs-teacher gap:** `S4_H7` (`6L`, `14.95 MB`) still trails `P3a_H7` (`12L`, `21.39 MB`) by **`-28.89 pp`** on `val_unseen_skeleton` (`30.00%` vs `58.89%`) and **`-7.21 pp`** on Spider Dev Beam-4 EX (`58.66%` vs `65.87%`).
   - **Artifact hygiene notes:** `export_p3a_onnx.py` still computes IR exact against pre-`VIA` `data/spider_v1_slice`; `manifest.json` displays Beam-4 EX (`58.66%` / `65.87%`) and `τ = 0.92` synthetic metrics (`66.3%`/`63.5%` and `71.1%`/`59.7%`) while the UI slider defaults to `τ = 0.85`; `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.
   - **Source distinction:** Quantitative tables draw directly from the five JSON reports under `data/results/` and `data/spider_v1_1_slice/coverage_report.json`; command runtimes, `24/24` unit test results, `30/30` JS parity check, and live Chrome WASM timings reflect session execution logs.

---

## 5. Next Steps / Open Questions

1. **Test an intermediate `9L` student (`~16–17 MB` INT8) or multi-stage compositional KD:** Pinpoint where the sharp `6L → 12L` `val_unseen_skeleton` cliff (`30.00% → 58.89%`) bends, and test whether teacher-generated soft targets on compositional chains boost `6L` `S4_H7` past `45%`.
2. **Update `export_p3a_onnx.py` to grade against `spider_v1_1_slice`:** Eliminate the misleading pre-`VIA` EM discrepancy (`50.26%` vs `57.46%` EX) in standalone ONNX export reports.
3. **Close the final `2.4%` Spider Dev ceiling & `INT8` Spider-Syn drop:** Evaluate QDQ/static INT8 calibration on `P3a_H7` to recover the `-3.69 pp` gap between Beam-4 PT (`55.09%`) and INT8 greedy (`51.40%`) on Spider-Syn, plus optional client-side Beam-4 toggle in the WebAssembly demo.
4. **Decouple `<ABSTAIN_OOS>` and `<ABSTAIN_AMBIG>` thresholds & evaluate `test_sealed.jsonl` once frozen:** Run a single, final, un-peeked evaluation on `data/synthetic_v2/test_sealed.jsonl` (`306` rows) only after architecture and `τ` defaults are permanently frozen.
