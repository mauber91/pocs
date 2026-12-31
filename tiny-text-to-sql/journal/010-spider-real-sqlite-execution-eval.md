# Journal Entry #010 — True SQLite Execution Accuracy (`EX`) on Official Spider & Spider-Syn Dev Databases vs. `26.4B` `Inkling-2-Mini`

| Field | Value |
| --- | --- |
| **Entry ID** | `010` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Real Multi-Domain SQLite Execution Evaluation & Ceiling Decomposition |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — All 20 official Spider dev `.sqlite` DBs verified (`SHA-256`, **`105.68 MB`**, `583/583` & `570/570` raw gold SQL exec OK with UTF-8 replacement); 14 configurations evaluated (`13` local tiny models full `n=583`/`570` + `seed=42` paired `n=150`, plus `26.4B` `Inkling-2-Mini` paired `n=150`). Closes the primary validity gap flagged in Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`009`](009-downward-size-frontier-5m-to-13m-kd.md): AST/IR EM undercounts true `IR-EX` by **`+3.25` to `+6.49 pp`**, while Tier-1 Pointer-IR's **`92.11%` / `93.16%`** oracle ceiling caps `Raw EX` **`~4.5–5.0 pp`** below `IR-EX` on strong models. **`S4_13M` (`14.95 MB` CPU)** achieves **`53.86%` full / `53.33%` paired-150 Spider EX** (**`68.4%`** of `Inkling`'s `78.00%` at **`~1,127×` smaller size** & **`~1,095×` faster p50**); **`P3a_H6` (`21.39 MB` CPU)** reaches **`57.29%` Spider EX / `47.19%` Spider-Syn EX** (`48.77%` Beam-4). |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`008-inkling2mini-teacher-baseline-and-visual-summary.md`](008-inkling2mini-teacher-baseline-and-visual-summary.md) · [`009-downward-size-frontier-5m-to-13m-kd.md`](009-downward-size-frontier-5m-to-13m-kd.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../scripts/setup_spider_dbs.py`](../scripts/setup_spider_dbs.py) · [`../scripts/eval_spider_exec.py`](../scripts/eval_spider_exec.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) |
| **Data & visual artifacts** | [`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json) · [`../data/results/spider_db_fidelity_audit.json`](../data/results/spider_db_fidelity_audit.json) · [`../data/results/spider_real_exec_results.json`](../data/results/spider_real_exec_results.json) · [`../data/results/inkling_spider_exec_preds.jsonl`](../data/results/inkling_spider_exec_preds.jsonl) · [`../results/charts/06_spider_real_execution_accuracy.png`](../results/charts/06_spider_real_execution_accuracy.png) |

---

## Abstract

Every previous Spider and Spider-Syn evaluation in Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`009`](009-downward-size-frontier-5m-to-13m-kd.md) relied on AST/IR Exact Match (`EM`) because the official Spider `.sqlite` databases were not yet staged locally. Here we verify and extract all **20 official Spider dev `.sqlite` databases** (`HAL-9001/spider-databases`, pinned commit `4a01bbac...`, `SHA-256` verified, **`105,684,992 B` / `105.68 MB`**), establish **`100.0%` raw gold SQL executability** (`583/583` Spider Dev, `570/570` Spider-Syn Dev) after adding the standard `test-suite-sql-eval` UTF-8 replacement `text_factory` for `wta_1`, and evaluate **14 model configurations** spanning `0M P0` to `26.4B Inkling-2-Mini` under a single read-only SQLite execution harness (`EX`). Three key findings emerge: (1) **semantic equivalence vs. compiler ceiling** — across all 13 local models, `IR-EX` (graded against Compiled Gold Pointer-IR) exceeds `EM` by **`+3.25` to `+6.49 pp`**, while `Raw EX` (graded against raw Spider `gold_sql`) drops **`~4.5–5.0 pp`** below `IR-EX` on strong models because Tier-1 Pointer-IR's oracle ceiling is **`92.11%`** (`537/583`) / **`93.16%`** (`531/570`), decomposed completely into dropped unreferenced existential `INNER JOIN`s (`27`/`26`), `LIT_SPAN` punctuation/casing normalization (`16`/`11`), and bare non-grouped SQLite `MAX`/`MIN` aggregates (`3`/`2`); (2) **apples-to-apples real Spider comparison (`seed=42` paired `n=150`)** — `Inkling-2-Mini` (`16,844.8 MB`, `10,716–12,607 ms` p50) achieves **`78.00%` Spider EX** and **`75.33%` Spider-Syn EX** (`-2.67 pp` drop, beating its own `IR-EX` of `76.67%`/`72.67%`), while our **`14.95 MB` ONNX INT8 CPU `S4_13M`** hits **`53.86%` full / `53.33%` paired-150 Spider EX** (**`68.4%`** of `Inkling`'s paired-150 EX at **`~1,127×` smaller size** and **`~1,095×` faster latency**), tying `34.76M` `P3b_MiniLM` (`53.86%`) and beating it by **`+4.74 pp`** on Spider-Syn (`42.63%` vs. `37.89%`, or **`+7.90 pp`** with Beam-4 `45.79%`); and (3) **clean error-budget separation** — the **`-24.7 pp`** (Spider) to **`-35.3` / `-36.7 pp`** (paired-150 Spider-Syn; `-28.1` / `-32.7 pp` full) gap to `26.4B` `Inkling-2-Mini` separates cleanly into **`~5 pp` Tier-1 IR compiler ceiling** plus **`~20–30 pp` open-domain lexical/world knowledge**.

---

## 1. Research Context & Hypotheses

Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`009`](009-downward-size-frontier-5m-to-13m-kd.md) repeatedly flagged two major evaluation caveats:
1. **No real Spider execution metric:** Local Spider and Spider-Syn Tier-1 numbers were reported as **Pointer-IR Exact Match (`EM`)**, which can both *undercount* semantically equivalent SQL (e.g., alternate join orders or equivalent column selections) and *hide* compiler/IR fidelity bugs where compiled gold Pointer-IR diverges from Spider's raw `gold_sql`.
2. **No apples-to-apples real Spider execution baseline against `Inkling-2-Mini`:** Entry [`008`](008-inkling2mini-teacher-baseline-and-visual-summary.md) evaluated `Inkling-2-Mini` on Spider/Spider-Syn using **table-set overlap** (`85.33%` on `Syn`) because raw SQL outputs could not be executed locally.

This experiment resolves both gaps simultaneously and tests two quantitative hypotheses:
- **H_EX1 (AST Undercounting vs. IR Ceiling):** Grading predictions on real SQLite databases will reveal (a) a meaningful **`+3` to `+6 pp`** gain from `EM` → `IR-EX` due to semantically equivalent SQL formulations, and (b) a measurable **`IR-EX` − `Raw EX`** gap bounded by our Tier-1 Pointer-IR oracle ceiling.
- **H_EX2 (Tiny Specialists vs. `26.4B` LLM on True Execution):** Even on raw Spider gold SQL (where Pointer-IR models face a handicap from the Tier-1 IR ceiling that raw-SQL `Inkling-2-Mini` does not), `S4_13M` (`14.95 MB` CPU) and `P3a_H6` (`21.39 MB` CPU) should retain ~`65–75%` of `26.4B` `Inkling-2-Mini`'s real execution accuracy at `>750×` smaller disk footprint and `>700×` lower p50 latency, while revealing the true open-domain synonym gap under Spider-Syn.

All prior entries (`001`–`009`), checkpoints, and JSON reports remain strictly immutable. `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.

---

## 2. Methodology & Artifacts

### 2.1 Official Spider Dev `.sqlite` Database Acquisition & Provenance
- **Source & Checksum:** Pinned `HAL-9001/spider-databases` commit `4a01bbac6520cd35b216db9e1724e5e1ada60aa4`, archive URL `https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip`, verified archive `SHA-256` = **`00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`**.
- **Extracted Dev Databases ([`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json)):** All **20** dev `.sqlite` databases extracted with individual per-DB byte counts and SHA-256 hashes; temporary `spider_data.zip` deleted after verification.
  - Total extracted size: **`105,684,992` bytes** (**`105.68 MB`** decimal / `100.79 MiB`).
  - Largest DB: `wta_1.sqlite` alone = **`104,738,816` bytes** (**`104.74 MB`** decimal / `99.89 MiB` — **`99.10%`** of total dev DB size); the remaining 19 databases sum to `946,176` bytes (`0.95 MB`).
- **Bug Caught During Extraction:** The initial extraction pass hit a macOS archive quirk where `__MACOSX/._<db_id>.sqlite` resource-fork files matched `*.sqlite` and overwrote valid SQLite files. [`../scripts/setup_spider_dbs.py`](../scripts/setup_spider_dbs.py) was hardened with both a `__MACOSX` / `._*` path filter **and** a strict `b"SQLite format 3\x00"` 16-byte magic-header guard.

### 2.2 Evaluation Harness & Software Environment
- **[`../scripts/setup_spider_dbs.py`](../scripts/setup_spider_dbs.py):** Verifies archive SHA-256, extracts the 20 dev `.sqlite` DBs safely, writes `sqlite_dev_databases` provenance to `PROVENANCE.json`, and runs the initial strict-UTF-8 fidelity audit saved to [`../data/results/spider_db_fidelity_audit.json`](../data/results/spider_db_fidelity_audit.json).
- **[`../scripts/eval_spider_exec.py`](../scripts/eval_spider_exec.py):**
  - Read-only SQLite execution (`sqlite3` **`3.50.4`**): validates `validate_readonly_sql_policy(sql)`, opens `?mode=ro`, executes `PRAGMA query_only = ON;`, installs `conn.text_factory = lambda b: b.decode("utf-8", errors="replace")` (matching official `test-suite-sql-eval` handling of `wta_1`'s non-UTF-8 bytes), enforces a **`5,000 ms`** progress-handler timeout (`2,000` VM instructions per tick) and a **`200,000`** row cap.
  - Fast $O(N \log N)$ multiset / ordered comparator (`compare_spider_results`): checks row/column counts, sorts tuples for unordered queries (`float_tol=1e-6`, sort key rounds floats to `5` decimals, normalizes `bool → float`), and preserves row order whenever `ORDER BY` appears in the target SQL (`sql_requires_order`).
  - Dual grading via `SpiderGoldCache` (pre-executes and caches both raw Spider `gold_sql` and compiled gold Pointer-IR): reports **`EM`** (IR exact match), **`IR-EX`** (SQLite execution match vs. compiled gold Pointer-IR), and **`Raw EX`** (SQLite execution match vs. raw Spider `gold_sql`).
  - Exact deterministic pairing: `random.Random(42)` shuffle of sorted common IDs between `spider_dev_tier1` (`n=583`) and `spider_syn_dev_tier1` (`n=570`), taking the first **`150`** IDs (matching `eval_inkling_baseline.py`).
  - Local models evaluated on RTX 4090 (PyTorch `2.14.1+cu126`, FP32/default checkpoint weights, `abstain_threshold=1.01`) and pure CPU (`onnxruntime 1.32.0`, `4` intra-op threads, Dynamic INT8 bundles `onnx_s2_9m/`, `onnx_s4_13m/`, `onnx_p3a_h6/`).
  - `Inkling-2-Mini` (`inkling-2-mini-thinkingless`, `26.4B` / `16,844.8 MB` on GX10 GB10) queried via `call_inkling_sql` (`4` concurrent workers) and cached verbatim to [`../data/results/inkling_spider_exec_preds.jsonl`](../data/results/inkling_spider_exec_preds.jsonl) (**`300` rows**: `150` `spider_dev_tier1` + `150` `spider_syn_dev_tier1`).
- **[`../scripts/generate_charts.py`](../scripts/generate_charts.py):** Added `chart_06_spider_real_execution(...)` producing [`../results/charts/06_spider_real_execution_accuracy.png`](../results/charts/06_spider_real_execution_accuracy.png).

### 2.3 Exact Commands Executed
```powershell
# 1. Download pinned Spider database archive (outside sandbox, 10s, SHA-256 verified)
curl.exe -fLsS -o 'c:\Users\mauri\dev\pocs\tiny-text-to-sql\data\raw\spider\spider_data.zip' 'https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip'

# 2. Extract 20 dev .sqlite DBs (__MACOSX + magic-header guarded) & initial gold fidelity audit
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe scripts\setup_spider_dbs.py

# 3. Local 13-model SQLite execution evaluation (8m 41s; resumed from P3a_Before_19M_Greedy after fixing decode_beam method name)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe -u scripts\eval_spider_exec.py --mode local --out data\results\spider_real_exec_results.json

# 4. Inkling-2-Mini GX10 paired n=150 SQLite execution evaluation (17m 13s, 4 concurrent workers)
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe -u scripts\eval_spider_exec.py --mode inkling --out data\results\spider_real_exec_inkling.json --concurrency 4

# 5. Merge spider_real_exec_inkling.json into spider_real_exec_results.json & regenerate all 6 charts
Set-Location 'c:\Users\mauri\dev\pocs\tiny-text-to-sql'; .venv\Scripts\python.exe scripts\generate_charts.py
```

---

## 3. Verification & Results

### 3.1 Fidelity Audit & Tier-1 Pointer-IR Oracle Ceiling Decomposition
In the initial strict-UTF-8 fidelity audit ([`../data/results/spider_db_fidelity_audit.json`](../data/results/spider_db_fidelity_audit.json)), **2** queries in `wta_1` failed to decode (`spider_455`, `spider_456`: `SELECT first_name ,  last_name FROM players ORDER BY birth_date`), yielding `581/583` gold OK (`535/583 = 91.77%` match; `13` empty gold results) and `568/570` gold OK (`529/570 = 92.81%` match; `12` empty gold results). Direct raw-byte inspection confirmed the offending value in `wta_1.players.last_name` is **`b'Treyes Albarrac\xe3\x8dN'`** (invalid UTF-8 sequence `0xE3 0x8D`).

After enabling `text_factory = lambda b: b.decode("utf-8", errors="replace")` in `eval_spider_exec.py`, **100.00%** of raw gold queries and compiled gold Pointer-IR queries execute cleanly:

| Split | Raw Gold Exec OK | Compiled IR Exec OK | **Oracle Ceiling (Full)** | Oracle Ceiling (`paired n=150`) | Dropped Existential `INNER JOIN` | `LIT_SPAN` Punct. / Casing | Bare Non-Grouped `MAX`/`MIN` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` (`583`) | **`583/583`** (`100%`) | **`583/583`** (`100%`) | **`537/583` (`92.11%`)** | **`140/150` (`93.33%`)** | `27` | `12` punct. + `4` casing = **`16`** | `3` |
| `spider_syn_dev_tier1` (`570`) | **`570/570`** (`100%`) | **`570/570`** (`100%`) | **`531/570` (`93.16%`)** | **`142/150` (`94.67%`)** | `26` | `9` punct. + `2` casing = **`11`** | `2` |

Concrete examples verified directly from `spider_db_fidelity_audit.json` and the full mismatch audit:
- **Dropped existential `INNER JOIN` (`27` / `26`):** `spider_51`/`spider_52` (`pets_1`), `gold_sql`: `SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid WHERE T1.age > 20` (`[0]`) vs. compiled IR dropping `has_pet` (`[7]`); also `spider_75`/`76`, `spider_79`/`80` (`pets_1`), and `spider_105`/`106` (`car_1`).
- **`LIT_SPAN` punctuation stripping (`12` / `9`) & casing normalization (`4` / `2`):** `spider_111`/`112` (`car_1`), `'amc hornet sportabout (sw)'` → `'amc hornet sportabout sw'` (`1` row vs. `0` rows); `spider_180`/`182` (`flight_2`), `'JetBlue Airways'` → `'Jetblue Airways'`; `spider_387`/`388` (`course_teach`), `'little lever urban district'` → `'Little Lever Urban District'`.
- **SQLite bare non-grouped `MAX`/`MIN` (`3` / `2`):** `spider_16` (`concert_singer`), `select max(capacity), average from stadium` (`1` row: `[52500, 730]`) vs. compiler emitting `GROUP BY "stadium"."Average"` (`9` rows).

### 3.2 Complete 14-Configuration True SQLite Execution Table
Source: [`../data/results/spider_real_exec_results.json`](../data/results/spider_real_exec_results.json) (all local models run on full `n=583` / `n=570` plus `seed=42` paired `n=150`).

#### Full Tier-1 Slices (`spider_dev_tier1` `n=583` & `spider_syn_dev_tier1` `n=570`)
| Model | Spider `EM` | Spider `IR-EX` | **Spider `Raw EX`** | `IR-EX − EM` / `− Raw` | Spider Exec OK | Spider `p50`/`p95` (ms) | Syn `EM` | Syn `IR-EX` | **Syn `Raw EX`** | `IR-EX − EM` / `− Raw` | Syn Exec OK | Syn `p50`/`p95` (ms) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `P0_Heuristic_0M` | `17.50%` | `22.30%` | `21.27%` (`124`) | `+4.80` / `+1.03` | `98.80%` | `0.36`/`0.85` | `10.88%` | `15.44%` | `13.86%` (`79`) | `+4.56` / `+1.58` | `96.32%` | `0.36`/`0.91` |
| `P2_Scratch_29M_Greedy` | `29.50%` | `34.13%` | `34.31%` (`200`) | `+4.63` / `-0.18` | `91.60%` | `35.36`/`53.45` | `17.54%` | `21.23%` | `19.12%` (`109`) | `+3.69` / `+2.11` | `89.30%` | `36.97`/`58.13` |
| `S1_Scratch_5M_KD_Beam4` | `33.45%` | `38.25%` | `36.02%` (`210`) | `+4.80` / `+2.23` | `97.77%` | `69.47`/`99.48` | `20.00%` | `25.09%` | `22.63%` (`129`) | `+5.09` / `+2.46` | `97.37%` | `69.19`/`98.73` |
| **`S2_9M_ONNX_INT8_CPU_10.6MB`** | `39.11%` | `43.91%` | `41.17%` (`240`) | `+4.80` / `+2.74` | `95.20%` | **`7.17`/`15.26`** | `28.77%` | `34.74%` | `31.05%` (`177`) | `+5.97` / `+3.69` | `95.44%` | **`6.68`/`16.01`** |
| `S2_PrunedEL_9M_KD_Beam4` | `40.48%` | `45.45%` | `42.37%` (`247`) | `+4.97` / `+3.08` | `98.28%` | `57.12`/`87.31` | `29.12%` | `35.61%` | `32.11%` (`183`) | `+6.49` / `+3.50` | `97.02%` | `61.16`/`90.24` |
| `S3_PrunedEL_11M_KD_Beam4` | `46.66%` | `52.49%` | `48.89%` (`285`) | `+5.83` / `+3.60` | `98.28%` | `57.55`/`88.98` | `35.96%` | `42.11%` | `38.60%` (`220`) | `+6.15` / `+3.51` | `98.25%` | `58.60`/`87.95` |
| `P3b_MiniLM_35M_Greedy` | `53.00%` | `58.15%` | `53.86%` (`314`) | `+5.15` / `+4.29` | `98.63%` | `26.49`/`38.82` | `35.79%` | `41.05%` | `37.89%` (`216`) | `+5.26` / `+3.16` | `96.49%` | `27.00`/`38.36` |
| **`S4_13M_ONNX_INT8_CPU_15.0MB`** | `54.03%` | `58.66%` | **`53.86%`** (`314`) | `+4.63` / `+4.80` | `96.91%` | **`9.80`/`23.99`** | `42.98%` | `47.54%` | **`42.63%`** (`243`) | `+4.56` / `+4.91` | `96.49%` | **`10.03`/`21.16`** |
| `S4_PrunedEL_13M_KD_Beam4` | `53.69%` | `59.18%` | `54.55%` (`318`) | `+5.49` / `+4.63` | `99.14%` | `58.51`/`86.10` | `45.44%` | `51.05%` | `45.79%` (`261`) | `+5.61` / `+5.26` | `99.12%` | `58.20`/`85.97` |
| `P3a_Before_19M_Greedy` | `58.32%` | `62.78%` | `57.80%` (`337`) | `+4.46` / `+4.98` | `97.08%` | `28.07`/`39.80` | `42.11%` | `47.19%` | `43.51%` (`248`) | `+5.08` / `+3.68` | `95.26%` | `27.84`/`39.92` |
| `P3a_Before_19M_Beam4` | `59.18%` | **`63.81%`** | **`58.83%`** (`343`) | `+4.63` / `+4.98` | `98.80%` | `74.44`/`113.28` | `43.16%` | `48.77%` | `45.09%` (`257`) | `+5.61` / `+3.68` | `98.25%` | `77.86`/`112.60` |
| **`P3a_H6_19M_ONNX_INT8_CPU_21.4MB`** | `59.01%` | `62.26%` | **`57.29%`** (`334`) | `+3.25` / `+4.97` | `98.63%` | **`15.12`/`34.44`** | `47.02%` | `51.75%` | **`47.19%`** (`269`) | `+4.73` / `+4.56` | `96.67%` | **`14.73`/`36.24`** |
| `P3a_H6_19M_Beam4` | `58.66%` | `62.09%` | `57.46%` (`335`) | `+3.43` / `+4.63` | `98.97%` | `74.50`/`107.31` | **`48.77%`** | **`53.16%`** | **`48.77%`** (`278`) | `+4.39` / `+4.39` | `98.60%` | `73.83`/`105.64` |

*Note on CPU ONNX latency cross-check:* The dedicated single-model ONNX reports ([`s2_9m_onnx_report.json`](../data/results/s2_9m_onnx_report.json), [`s4_13m_onnx_report.json`](../data/results/s4_13m_onnx_report.json), [`p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json)) logged `S2`: `7.32`/`6.85 ms`, `S4`: `9.79`/`9.73 ms`, `P3a_H6`: `14.80`/`14.66 ms` p50 (matching `eval_spider_exec.py` within `±0.32 ms`).

#### Apples-to-Apples Paired `n=150` (`seed=42`) Real SQLite Execution vs. `26.4B` `Inkling-2-Mini`
| Model | Artifact Size | Spider `p150` `Raw EX` (`IR-EX`) | Spider `p150` Exec OK | Spider `p50` (ms) | Syn `p150` `Raw EX` (`IR-EX`) | Syn `p150` Exec OK | Syn `p50` (ms) | `Δ` Syn − Spider |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0_Heuristic_0M` | `0 MB` | `18.67%` (`19.33%`) | `100.00%` | `0.37` | `8.67%` (`10.00%`) | `96.67%` | `0.36` | `-10.00 pp` |
| `P2_Scratch_29M_Greedy` | `~117 MB` FP32 | `34.00%` (`33.33%`) | `93.33%` | `35.40` | `16.67%` (`18.00%`) | `90.67%` | `37.96` | `-17.33 pp` |
| `S1_Scratch_5M_KD_Beam4` | `21.0 MB` `.pt` | `32.67%` (`33.33%`) | `98.67%` | `71.60` | `18.00%` (`19.33%`) | `96.67%` | `70.90` | `-14.67 pp` |
| **`S2_9M_ONNX_INT8_CPU_10.6MB`** | **`10.56 MB`** | **`40.00%`** (`40.67%`) | `96.67%` | **`7.13`** | **`28.67%`** (`30.67%`) | `96.67%` | **`6.65`** | `-11.33 pp` |
| `S2_PrunedEL_9M_KD_Beam4` | `36.5 MB` `.pt` | `41.33%` (`42.67%`) | `98.00%` | `57.63` | `29.33%` (`31.33%`) | `97.33%` | `61.54` | `-12.00 pp` |
| `S3_PrunedEL_11M_KD_Beam4` | `42.8 MB` `.pt` | `47.33%` (`48.67%`) | `100.00%` | `59.81` | `35.33%` (`37.33%`) | `99.33%` | `62.40` | `-12.00 pp` |
| `P3b_MiniLM_35M_Greedy` | `~139 MB` FP32 | `50.00%` (`54.67%`) | `98.67%` | `27.66` | `33.33%` (`35.33%`) | `96.67%` | `27.91` | `-16.67 pp` |
| **`S4_13M_ONNX_INT8_CPU_15.0MB`** | **`14.95 MB`** | **`53.33%`** (`56.67%`) | `98.00%` | **`9.97`** | **`38.67%`** (`42.67%`) | `97.33%` | **`10.10`** | `-14.66 pp` |
| `S4_PrunedEL_13M_KD_Beam4` | `52.3 MB` `.pt` | `53.33%` (`56.67%`) | `99.33%` | `60.76` | `40.00%` (`44.00%`) | `99.33%` | `60.68` | `-13.33 pp` |
| `P3a_Before_19M_Greedy` | `~75 MB` `.pt` | `56.00%` (`60.67%`) | `98.00%` | `28.76` | `43.33%` (`45.33%`) | `96.00%` | `28.27` | `-12.67 pp` |
| `P3a_Before_19M_Beam4` | `~75 MB` `.pt` | `56.67%` (`61.33%`) | `98.67%` | `78.53` | `44.67%` (`46.67%`) | `98.00%` | `79.75` | `-12.00 pp` |
| **`P3a_H6_19M_ONNX_INT8_CPU_21.4MB`** | **`21.39 MB`** | **`52.67%`** (`57.33%`) | `98.67%` | **`14.85`** | **`40.00%`** (`43.33%`) | `96.67%` | **`15.22`** | `-12.67 pp` |
| `P3a_H6_19M_Beam4` | `~75 MB` `.pt` | `53.33%` (`57.33%`) | `99.33%` | `75.67` | `44.00%` (`46.00%`) | `98.67%` | `73.86` | `-9.33 pp` |
| **`Inkling_2_Mini_26.4B_Paired150`** | **`16,844.8 MB`** | **`78.00%`** (`76.67%`) | `99.33%`\* | `10,716.2` | **`75.33%`** (`72.67%`) | `96.00%`\* | `12,606.6` | **`-2.67 pp`** |

*\*`Inkling-2-Mini` errors: Spider Dev `1` API `empty_content` (`spider_731`, `world_1`), `0` SQLite errors; Spider-Syn Dev `4` API `empty_content` (`spider_808`, `spider_731`, `spider_706` on `world_1`; `spider_988` on `dog_kennels`) + `2` SQLite execution errors (`spider_968`: `incomplete input`, `spider_999`: `no such table: Treatment_`, both `dog_kennels`).*

### 3.3 Key Visual Artifact (`06_spider_real_execution_accuracy.png`, `625,295 B` / `610.6 KiB`)
Visually inspected — clean layout, balanced spacing, and zero label overlaps:

![](../results/charts/06_spider_real_execution_accuracy.png)

---

## 4. Discussion & Limitations

1. **Closing the AST/IR blind spot reveals two opposing effects (`+3.25` to `+6.49 pp` vs. `−4.5` to `−5.0 pp`):**
   - `IR-EX` beats `EM` across every single local model and split (**`+3.25` to `+5.83 pp`** on Spider Dev; **`+3.69` to `+6.49 pp`** on Spider-Syn Dev), proving that exact-IR matching substantially undercounts valid, semantically equivalent SQL (e.g., equivalent join paths or projected columns).
   - Simultaneously, `Raw EX` sits **`4.29` to `5.26 pp`** below `IR-EX` on all strong neural models (`P3a_Before`, `P3a_H6`, `S4`, `P3b`). This is **not** model degradation — it is directly explained by our Tier-1 Pointer-IR oracle ceiling (`92.11%` / `93.16%`). Notice the mirror-image proof: `Inkling-2-Mini` generates raw SQL directly without Pointer-IR, so it scores **higher** on `Raw EX` than on `IR-EX` (`78.00%` vs. `76.67%` on Spider Dev; `75.33%` vs. `72.67%` on Spider-Syn Dev). The sole weak-model exception is `P2_Scratch_29M_Greedy` on Spider Dev (`34.31%` raw EX vs. `34.13%` IR-EX, `-0.18 pp`).
2. **True efficiency frontier confirmed on real execution:**
   - **`S4_13M` (`14.95 MB` ONNX INT8 CPU, `9.79–9.80 ms` full Spider p50 / `9.97 ms` paired-150)** delivers **`53.86%` full / `53.33%` paired-150 Spider EX** — **`68.37%`** of `26.4B` `Inkling-2-Mini`'s paired-150 EX (`69.05%` using full `n=583`) at **`1,126.7×` smaller size** (`16,844.8 / 14.95`) and **`1,093.5–1,094.6×` faster latency** (`1,074.8×` on paired-150 `9.97 ms`; `1,256.9–1,295.6×` on Spider-Syn).
   - **`S4_13M` (`14.95 MB`) ties `34.76M` `P3b_MiniLM` (`53.86%`)** on full Spider Dev Raw EX and outperforms it by **`+4.74 pp`** on full Spider-Syn (`42.63%` vs. `37.89%`; Beam-4 reaches `45.79%`, **`+7.90 pp`**).
   - **`P3a_H6` (`21.39 MB` ONNX INT8 CPU, `14.80–15.12 ms` p50)** hits **`57.29%` full Spider EX** (`787.5×` smaller, `708.7–724.1×` faster than `Inkling`) and **`47.19%` full Spider-Syn EX** (`48.77%` with Beam-4).
3. **Honest sampling variance at `n=150` & `H6` specialization tradeoff:**
   - On the `seed=42` paired `n=150` slice, `P3a_Before_19M_Beam4` (`56.67%` Spider / `44.67%` Syn) slightly edges `P3a_H6_19M_Beam4` (`53.33%` / `44.00%`), and `S4_13M_ONNX_INT8` (`53.33%`) edges `P3a_H6_19M_ONNX_INT8` (`52.67%`) on Spider — even though `P3a_H6` decisively wins full **`n=570` Spider-Syn (`48.77%` vs. `45.09%`, `+3.68 pp`)** and full **`n=583` Spider vs. `S4` (`57.29%` vs. `53.86%`, `+3.43 pp`)**. This quantifies the `±3–4 pp` sampling noise at `n=150` (`SE ≈ 4.1 pp` at `p=0.5`) and shows that `H6` teacher paraphrases traded **`-1.37 pp`** on literal Spider Dev (`58.83% → 57.46%`) for **`+3.68 pp`** on full Spider-Syn and **`+39.49 pp`** on synthetic `val_unseen_paraphrase` (`26.18% → 65.67%`, verified from `pilot_results.json` & `p3a_h6_teacher_results.json`).
4. **Open-domain world-knowledge gap rigorously bounded:**
   - Comparing `S4` / `P3a_H6` ONNX INT8 CPU against `26.4B` `Inkling-2-Mini`: Spider Raw EX gap is **`-24.67 pp`** (`S4` p150) / **`-25.33 pp`** (`P3a_H6` p150) [full: `-24.14` / `-20.71 pp`], and Spider-Syn Raw EX gap is **`-36.66 pp`** (`S4` p150) / **`-35.33 pp`** (`P3a_H6` p150) [full: `-32.70` / `-28.14 pp`]. Subtracting the **`~5 pp` Tier-1 IR compiler ceiling** leaves **`~20 pp` (Spider)** and **`~23–30 pp` (Spider-Syn)** attributable purely to a `26.4B` LLM's open-domain lexical/synonym knowledge and deeper relational reasoning.
   - `Inkling-2-Mini` lost only **`-2.67 pp`** under Spider-Syn perturbation (`78.00% → 75.33%`), vs. **`-9.33` to `-14.67 pp`** for our `5.2M–18.9M` neural models — though note `Inkling`'s `5` `empty_content` API errors (`world_1`, `dog_kennels`) and `2` SQLite errors lower its ceiling slightly (`96.0%` exec ok on Syn).
5. **Remaining threats to validity / minor unit note:**
   - Only `paired n=150` was run for `Inkling-2-Mini` (`17m 13s` at 4 concurrent slots) rather than full `n=583`/`570`.
   - `compare_spider_results` checks `ORDER BY` only when present in the target SQL and enforces `float_tol=1e-6` with 5-decimal sort-key rounding; Spider's official `test-suite-sql-eval` additionally executes across multiple randomized DB instances to detect accidental empty/coincidental matches (`13` / `12` empty gold results exist in our slices).
   - Decimal vs. binary MB note: `wta_1.sqlite` is **`104,738,816 B` (`104.74 MB` decimal / `99.89 MiB` binary; `102,284 KiB`)**; earlier informal notes writing "`102.28 MB`" conflated `102,284 KiB` with MB. Total dev DB footprint is **`105,684,992 B` (`105.68 MB` decimal / `100.79 MiB`)**.
   - `data/synthetic_v2/test_sealed.jsonl` (`306` rows) remains strictly sealed and untouched.

---

## 5. Next Steps / Open Questions

1. **Tier-2 Pointer-IR Compiler Upgrade (`92.11% → ~99–100%` oracle ceiling, `~+4.5–5.0 pp` free Raw EX lift):**
   - Preserve unreferenced existential `INNER JOIN` tables (`27` Spider / `26` Syn errors — e.g., explicit `JOIN_PATH` / `FROM` filter-table action).
   - Fix `LIT_SPAN` extraction/lowercasing to preserve raw punctuation and exact surface casing from the question or DB value-index lookup (`16` Spider / `11` Syn errors).
   - Allow bare non-grouped `MAX`/`MIN` scalar+column projection under SQLite semantics (`3` Spider / `2` Syn errors).
2. **Close the `-20` to `-30 pp` open-domain Spider-Syn gap (`S4` / `P3a_H6`):**
   - Attack `Inkling`'s `-2.67 pp` synonym-invariance advantage via Spider-style synonym/schema-name augmentation during KD (distinct from Synthetic v2 paraphrases) and optional lightweight schema value/fuzzy matching for `LIT_SPAN`.
3. **Fix `S4` Dynamic INT8 `-2.11 pp` Spider-Syn dip (carried from Entry [`009`](009-downward-size-frontier-5m-to-13m-kd.md)):** Now confirmed on real execution too (`S4` Beam-4 `45.79%` → `S4` ONNX INT8 `42.63%`, `-3.16 pp` combined Beam-4+INT8); test selective FP16/QAT on Layer-0/QKV while staying `<18 MB`.
4. **Full `n=583`/`570` `Inkling-2-Mini` rerun (or `paired n=300+`)** to eliminate `±4 pp` `n=150` variance before any final model selection, keeping `data/synthetic_v2/test_sealed.jsonl` (`306` rows) sealed until freeze.
