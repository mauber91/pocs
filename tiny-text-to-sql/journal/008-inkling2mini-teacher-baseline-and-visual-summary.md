# Journal Entry #008 — Large-LLM Teacher Baseline (`Inkling-2-Mini-Thinkingless-NVFP4`, `26.4B` / `16.45 GiB` on GX10) & Publication-Grade Visual Comparison Suite

| Field | Value |
| --- | --- |
| **Entry ID** | `008` |
| **Date** | `2026-12-29` (results saved `2026-12-30T00:08:18Z`, `59m21.2s` summed split wall-clock / `59m23s` session total for `1,177` queries) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 3 — Large-LLM Teacher Baseline & Synthesis Visualization |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed** — Zero-shot `Inkling-2-Mini` (`26.4B` / `16,844.8 MB`) graded across `100%` of non-sealed Synthetic v2 validation (`877` queries) and paired `seed=42` `n=150` Spider/Spider-Syn Tier-1 slices (`300` queries); `21.39 MB` pure-CPU `P3a_H6` ONNX INT8 student **beats its own `787.5×`-larger teacher** on `val_iid` (`+8.44 pp`) and `val_unseen_paraphrase` (`+8.59 pp`) at **`~684–953×` lower p50 latency**, while teacher dominates `val_unseen_skeleton` (`+61.11 pp`, confirming `H3`) and prompt-guided abstention (`100.0%`). `4` publication-grade PNG charts generated and saved |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`003-grammar-mask-synthetic-v2-and-p0-baseline.md`](003-grammar-mask-synthetic-v2-and-p0-baseline.md) · [`004-phase2-neural-pilot-rtx4090.md`](004-phase2-neural-pilot-rtx4090.md) · [`005-p3a-diagnostics-quantization-and-onnx-cpu.md`](005-p3a-diagnostics-quantization-and-onnx-cpu.md) · [`006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) · [`007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) · [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created** | [`../scripts/eval_inkling_baseline.py`](../scripts/eval_inkling_baseline.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) |
| **Data & visual artifacts** | [`../data/results/inkling_baseline_results.json`](../data/results/inkling_baseline_results.json) · [`../results/charts/01_synthetic_before_after.png`](../results/charts/01_synthetic_before_after.png) · [`../results/charts/02_spider_and_error_reduction.png`](../results/charts/02_spider_and_error_reduction.png) · [`../results/charts/03_size_latency_pareto.png`](../results/charts/03_size_latency_pareto.png) · [`../results/charts/04_quantization_and_calibration.png`](../results/charts/04_quantization_and_calibration.png) |

---

## Abstract

To anchor the `tiny-text-to-sql` Pareto frontier against the exact open-weight model that generated our Entry [`007`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) training paraphrases, we benchmarked **`Inkling-2-Mini-Thinkingless-NVFP4`** (`26.4B` total / `3.4–5.4B` active, `16.45 GiB` = `16,844.8 MB` GGUF served on a remote GX10 / DGX Spark GB10 via `llama-server`) zero-shot on **`100%` of all four non-sealed Synthetic v2 validation splits (`877` queries, identical 3-fixture SQLite execution grading)** and paired `seed=42` `n=150` slices of `spider_dev_tier1` and `spider_syn_dev_tier1` (`300` queries; `test_sealed.jsonl` untouched). Within the trained SQL grammar, our **`21.39 MB` (`18.86M`) pure-CPU ONNX INT8 `P3a_H6` student beats its own `787.5×`-larger teacher** on `val_iid` (`98.05%` vs. `89.61%`, **`+8.44 pp`**) and on terse synonym paraphrases (`64.81%` ONNX INT8 / `65.67%` BF16 vs. `56.22%`, **`+8.59` to `+9.45 pp`**), edges ahead on `Mean(val_unseen_schema, val_unseen_paraphrase)` (`67.77%` vs. `67.54%`), and lands within `8.13 pp` on `val_unseen_schema` (`70.73%` vs. `78.86%`) — while running **`~684–953×` faster** on pure CPU (`11.64–12.16 ms` vs. `7,968–11,091 ms` p50). Conversely, the `26.4B` generalist cleanly dominates on **`val_unseen_skeleton` (`77.78%` vs. `16.67%`, `+61.11 pp`)**, confirming `H3` as a stark structural-generalization gap, achieves `100.0%` prompt-guided abstention on the three abstaining synthetic splits (with the caveat that the system prompt explicitly listed synthetic abstention cues), and maintains stronger Spider-Syn table grounding (`85.33%` on `n=150` vs. `P3a_H6`'s `77.37%` on `n=570`, though `P3a_H6` closed `49.8%` of the gap from baseline `P3a`). All findings are synthesized in **four verified 300-DPI PNG charts** generated directly from the saved JSON logs.

---

## 1. Research Context & Hypotheses

Entries [`004`](004-phase2-neural-pilot-rtx4090.md)–[`007`](007-h6-inkling2mini-teacher-paraphrases-and-21mb-champion.md) established the internal progression from heuristic `P0` through `P1`–`P3b`, `P3a` diagnostics/quantization, Step 1A, and the `H6` teacher-distilled `21.39 MB` ONNX INT8 champion (`P3a_H6_full131`). However, all prior comparisons lacked an **external large-LLM ceiling** evaluated under the exact same SQLite schemas, fixtures, and splits. Specifically, this milestone tests two framing questions:

1. **In-grammar distillation parity vs. teacher ceiling:** How close does an `18.86M` (`21.39 MB` INT8) specialist trained on `Inkling-2-Mini` paraphrases come to **zero-shot `Inkling-2-Mini` itself** on seen domains (`val_iid`), unseen domains (`val_unseen_schema`), terse synonym paraphrases (`val_unseen_paraphrase`), and real human Spider/Spider-Syn table grounding?
2. **Compositional boundary (`H3` calibration):** On `val_unseen_skeleton` (unseen top-k and 3-hop SQL AST templates), where both `P3a` and `P3a_H6` stalled at `16.67%`, is the failure intrinsic to the benchmark's ambiguity/hardness, or does a `26.4B` generalist solve it directly?

Earlier entries (`001`–`007`) and all existing JSON/checkpoint artifacts remain immutable. No model weights were modified in this milestone.

---

## 2. Methodology & Artifacts

### 2.1 Environment, Hardware & Software Versions
- **Large-LLM Teacher Baseline Server:** Remote **GX10 (DGX Spark / GB10)** over Tailscale (`http://100.82.97.34:8001`), running `llama-server` (`4` concurrent slots) serving **`Inkling-2-Mini-Thinkingless-NVFP4`** (`model="inkling-2-mini-thinkingless"`, reported `26.4B` total / `3.4–5.4B` active parameters, `16,844.8 MB` = `16.45 GiB` NVFP4 GGUF on disk).
  - Decoding parameters: `temperature=0.0`, `max_tokens=512`, `chat_template_kwargs={"reasoning_effort": "minimal"}`, `timeout_s=90.0`, `concurrency=4`.
- **Visualization & Local Analysis Environment:** Local Windows `.venv`, Python `3.13.13`, `matplotlib==3.11.2`, `pillow==13.0.0` (backend `Agg`, `300` DPI).
- **Sealed Split Hygiene:** `data/synthetic_v2/test_sealed.jsonl` was strictly never opened, loaded, or evaluated.

### 2.2 Evaluation Script & Prompting Protocol ([`../scripts/eval_inkling_baseline.py`](../scripts/eval_inkling_baseline.py))
- **Synthetic v2 (`877` queries — `100%` of all 4 non-sealed validation splits):**
  - Prompt (`SYNTH_SYSTEM_PROMPT`): Zero-shot `CREATE TABLE` DDL (`schema.to_sqlite_ddl()`), instructing the model to emit a single read-only SQLite `SELECT` statement ending in `;`, `<ABSTAIN_OOS>`, or `<ABSTAIN_AMBIG>` (explicitly describing write/DDL/window/rolling/moving-average/recursive OOS rules and subjective/undefined metric examples `'most profitable'`, `'high risk'`, `'sentiment score'`, `'fiscal quarter'`), plus rules on exact names, grouped columns, and deterministic top-k tie-breakers.
  - Grading: Identical `validate_readonly_sql_policy` + 3-fixture `grade_query_suite` used for every neural student (`P0`–`P3a_H6`). API errors are retained in `exec_total`/`abstain_total` as misses. Output cleanup strips markdown fences and checks for `<ABSTAIN_OOS>` / `<ABSTAIN_AMBIG>` markers.
- **Spider & Spider-Syn Tier-1 Paired Slices (`300` queries — `n=150` each):**
  - Deterministic pairing: Intersected IDs present in both `spider_dev_tier1.jsonl` and `spider_syn_dev_tier1.jsonl`, sorted, shuffled with `random.Random(42)`, and sliced to the first `150` common IDs.
  - Prompt (`SPIDER_SYSTEM_PROMPT`): Zero-shot `CREATE TABLE` DDL requesting a single read-only SQLite `SELECT` statement ending in `;` (no abstention tokens).
  - Metrics (Spider `.sqlite` row databases are still not available locally):
    1. `sqlite_explain_valid_pct`: `validate_readonly_sql_policy` + in-memory DDL `EXPLAIN QUERY PLAN`.
    2. `table_set_match_pct`: Regex-extracted `FROM`/`JOIN` table set vs. `gold_compiled.tables_used`.
    3. `select_agg_match_pct`: Top-level `SELECT`-clause aggregate tuple (`COUNT_ALL`, `COUNT_DISTINCT`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `NONE`) vs. gold IR.
    4. `sql_exact_pct`: Normalized SQL string match against `gold_sql` or parameter-inlined `compiled_sql`.

### 2.3 Chart Generation Script ([`../scripts/generate_charts.py`](../scripts/generate_charts.py))
Reads all seven verified JSON logs (`p0_baseline_results.json`, `pilot_results.json`, `p3a_diagnostics_and_quant.json`, `p3a_onnx_presplit_report.json`, `p3a_h6_teacher_results.json`, `p3a_h6_onnx_report.json`, and `inkling_baseline_results.json`) and emits 4 publication-grade 300-DPI PNGs under `results/charts/`:

| Output File | Size | Contents |
| --- | ---: | --- |
| [`../results/charts/01_synthetic_before_after.png`](../results/charts/01_synthetic_before_after.png) | `342,425 B` (`334.4 KiB`) | 7-model grouped bar comparison across all 4 Synthetic v2 validation splits (`P0` → `P1` → `P2` → `P3b` → `P3a` → `P3a_H6` → `Inkling-2-Mini`) |
| [`../results/charts/02_spider_and_error_reduction.png`](../results/charts/02_spider_and_error_reduction.png) | `474,488 B` (`463.4 KiB`) | Left: Spider/Spider-Syn progression (Exact IR bars + table-set diamonds vs. hatched `Inkling-2-Mini` table-set bars on `n=150`); Right: Spider-Syn failure taxonomy stacked bar (`P3a` greedy vs. `P3a_H6` Beam-4+rerank) |
| [`../results/charts/03_size_latency_pareto.png`](../results/charts/03_size_latency_pareto.png) | `519,699 B` (`507.5 KiB`) | Log-scale disk footprint vs. mean unseen exec accuracy (w/ 30 MB browser budget) and log-scale p50 latency vs. `val_unseen_schema` exec accuracy |
| [`../results/charts/04_quantization_and_calibration.png`](../results/charts/04_quantization_and_calibration.png) | `466,516 B` (`455.6 KiB`) | Left: Baseline `P3a` quantization curve (`FP32` → `FP16` → `INT8` → `INT4+Emb8` → `INT4`); Right: Abstention threshold (`tau`) calibration sweep on `P3a` Beam-4+rerank |

---

## 3. Verification & Results

### 3.1 `Inkling-2-Mini-Thinkingless-NVFP4` Baseline (`data/results/inkling_baseline_results.json`)

#### Synthetic v2 Validation (`877` queries, 100% of non-sealed splits, 3-fixture SQLite grading)
| Split (`total`) | Exec Correct / Total (`%`) | Abstain Correct / Total (`%`) | Overall Acc (`%`) | `false_abs` | `false_conf` | Policy Valid (`%`) | API Errors | `p50` / `p95` (ms) | Wall Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_iid` (`194`) | `138/154` (**`89.61%`**) | `40/40` (`100.0%`) | `91.75%` | `0` | `0` | `100.0%` | `0` | **`7,967.6`** / `16,476.0` | `451.5` |
| `val_unseen_schema` (`300`) | `194/246` (**`78.86%`**) | `54/54` (`100.0%`) | `82.67%` | `12` | `0` | `99.67%` | `1` | **`9,585.6`** / `21,641.3` | `837.9` |
| `val_unseen_skeleton` (`90`) | `70/90` (**`77.78%`**) | `0/0` (`—`) | `77.78%` | `1` | `0` | `100.0%` | `0` | **`14,140.7`** / `20,771.5` | `309.2` |
| `val_unseen_paraphrase` (`293`) | `131/233` (**`56.22%`**) | `60/60` (`100.0%`) | `65.19%` | **`31`** | `0` | `100.0%` | `0` | **`11,090.5`** / `23,512.8` | `922.4` |

Synthetic v2 summed wall-clock: `2,521.0 s` (`42m01.0s`). Notably, **`31` false abstentions** (`13.3%` of `233` answerable queries) occurred on `val_unseen_paraphrase`, and **`12`** occurred on `val_unseen_schema`.

#### Paired Spider & Spider-Syn Tier-1 Slices (`300` queries, `seed=42`, `n=150` each)
| Slice (`total`) | `sqlite_explain_valid` | `table_set_match` | `select_agg_match` | `sql_exact_match` (`%`) | API Errors | `p50` / `p95` (ms) | Wall Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` (`150`) | **`88.0%`** | **`90.67%`** | **`87.33%`** | `24/150` (`16.0%`) | `1` | **`10,736.8`** / `23,449.0` | `466.3` |
| `spider_syn_dev_tier1` (`150`) | **`86.67%`** | **`85.33%`** | **`84.67%`** | `21/150` (`14.0%`) | `4` | **`12,216.2`** / `32,841.6` | `573.9` |

Spider paired-slice summed wall-clock: `1,040.2 s` (`17m20.2s`). Total summed wall-clock across all 6 splits: **`3,561.2 s` (`59m21.2s`; `59m23s` end-to-end session time)**.

### 3.2 Head-to-Head: `21.39 MB` Pure-CPU Student vs. `16.45 GiB` `26.4B` Teacher
Sources: [`../data/results/p3a_h6_onnx_report.json`](../data/results/p3a_h6_onnx_report.json), [`../data/results/p3a_h6_teacher_results.json`](../data/results/p3a_h6_teacher_results.json), [`../data/results/pilot_results.json`](../data/results/pilot_results.json), and [`../data/results/inkling_baseline_results.json`](../data/results/inkling_baseline_results.json).

| Dimension / Split | `P3a` Before (`18.86M`, BF16 GPU) | `P3a_H6` (`18.86M`, BF16 GPU) | **`P3a_H6` ONNX INT8 (`21.39 MB`, CPU)** | `Inkling-2-Mini` (`26.4B`, `16,844.8 MB`, GX10) | ONNX INT8 vs. Teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Disk footprint** | `72.05 MB` (`17.99 MB` est. INT8) | `74.77 MB` (ONNX FP32) | **`21.39 MB`** (incl. tokenizer) | `16,844.8 MB` (`16.45 GiB`) | **`787.5×` smaller** |
| **Total parameters** | `18.86M` | `18.86M` | **`18.86M`** | `26.4B` (`3.4–5.4B` active) | **`~1,400×` fewer** (`~180–286×` active) |
| **`val_iid` exec (`154`)** | `100.0%` | `99.35%` | **`98.05%`** (`11.65 ms` p50) | `89.61%` (`7,967.6 ms` p50) | **`+8.44 pp` · `683.9×` faster** |
| **`val_unseen_schema` exec (`246`)** | `62.20%` | `69.11%` | `70.73%` (`12.16 ms` p50) | **`78.86%`** (`9,585.6 ms` p50) | `−8.13 pp` · **`788.3×` faster** |
| **`val_unseen_paraphrase` exec (`233`)** | `26.18%` | **`65.67%`** | **`64.81%`** (`11.64 ms` p50) | `56.22%` (`11,090.5 ms` p50) | **`+8.59 pp` · `952.8×` faster** |
| **Mean(Unseen Schema, Unseen Para)** | `44.19%` | `67.39%` | **`67.77%`** | `67.54%` | **`+0.23 pp`** (virtual tie / slight edge) |
| **`val_unseen_skeleton` exec (`90`)** | `16.67%` | `16.67%` | `—` *(not exported in ONNX table)* | **`77.78%`** (`14,140.7 ms` p50) | **`−61.11 pp`** (BF16 ref; `H3` gap) |
| **Synth `abstain_acc` (`iid`/`us`/`up`)** | `100%`/`90.7%`/`80.0%` | `100%`/`85.2%`/`55.0%` | `—` | **`100.0%` / `100.0%` / `100.0%`**\* | Teacher prompt-guided |
| **Spider `table_set_match` (`583` / `150`\*\*)** | `87.14%` | `85.08%` *(greedy)* | `—` (`59.01%` IR exact, `14.80 ms`) | **`90.67%`** (`10,736.8 ms` p50) | `−5.59 pp` (BF16 vs. `n=150` slice) |
| **Spider-Syn `table_set_match` (`570` / `150`\*\*)** | `69.47%` | `77.37%` *(greedy)* | `—` (`47.02%` IR exact, `14.66 ms`) | **`85.33%`** (`12,216.2 ms` p50) | `−7.96 pp` (`P3a_H6` closed `49.8%` of gap) |

*\*Prompt-guided abstention: see Section 4 caveat. \*\*Denominator note: student Spider/Spider-Syn metrics are full `n=583` / `n=570` Tier-1 slices; `Inkling-2-Mini` metrics are paired `seed=42` `n=150` slices.*

### 3.3 Visual Comparison Suite (`results/charts/`)

All four charts were generated cleanly via `.venv\Scripts\python.exe scripts/generate_charts.py` (verified on disk, 300 DPI):

1. **Synthetic v2 Progression & Before/After Distillation** (`01_synthetic_before_after.png`, `334.4 KiB`):
   ![](../results/charts/01_synthetic_before_after.png)
2. **Real Spider / Spider-Syn Benchmarks & Error Taxonomy Shift** (`02_spider_and_error_reduction.png`, `463.4 KiB`):
   ![](../results/charts/02_spider_and_error_reduction.png)
3. **Log-Scale Size & Latency Pareto Frontier** (`03_size_latency_pareto.png`, `507.5 KiB`):
   ![](../results/charts/03_size_latency_pareto.png)
4. **Quantization Cliff & Abstention Calibration Sweep (`P3a` Diagnostics)** (`04_quantization_and_calibration.png`, `455.6 KiB`):
   ![](../results/charts/04_quantization_and_calibration.png)

---

## 4. Discussion & Limitations

1. **Distillation genuinely beats the teacher inside the covered grammar:** Our `18.86M` (`21.39 MB`) student surpassed zero-shot `26.4B` `Inkling-2-Mini` on both `val_iid` (`+8.44 pp` ONNX INT8 / `+9.74 pp` BF16) and `val_unseen_paraphrase` (`+8.59 pp` ONNX INT8 / `+9.45 pp` BF16). Two mechanisms explain this: (a) **grammar-constrained Pointer-IR decoding** eliminates schema-name typos, tie-breaker mismatches, and over-eager abstentions (`Inkling-2-Mini` falsely abstained on `31/233` terse paraphrases vs. only `3/233` for `P3a_H6`), and (b) **offline verified paraphrasing** compresses the teacher's lexical knowledge into dedicated schema-linking weights without zero-shot formatting variance.
2. **Where `26.4B` scale still dominates — sharp `H3` confirmation:** `val_unseen_skeleton` (`77.78%` vs. `16.67%`, `+61.11 pp`) decisively disproves any hypothesis that the held-out skeletons are ambiguous or unsolvable. A generalist LLM composes unseen SQL AST patterns zero-shot, whereas our `18.86M` student remains strictly bounded by its training AST skeleton distribution.
3. **Honest caveats & threats to validity:**
   - **Prompt-guided synthetic abstention:** `SYNTH_SYSTEM_PROMPT` explicitly listed the synthetic out-of-scope rules and ambiguous cue examples (`'most profitable'`, `'high risk'`, `'sentiment score'`, `'fiscal quarter'`). Therefore, `Inkling-2-Mini`'s `100.0%` synthetic abstention accuracy measures **instruction following**, not unprompted epistemic calibration — and it came with substantial over-abstention (`31` false abstains on `val_unseen_paraphrase`, `12` on `val_unseen_schema`).
   - **Spider evaluation asymmetry & missing `.sqlite` DBs:** `Inkling-2-Mini` was evaluated on a paired `seed=42` `n=150` subset (vs. full `n=583`/`570` for students) using regex-based `table_set_match` / `select_agg_match` and `EXPLAIN QUERY PLAN` because Spider `.sqlite` row DBs remain absent locally. Its low `sql_exact_pct` (`16.0%`/`14.0%`) reflects surface SQL alias/formatting mismatch, **not** execution accuracy.
   - **API errors counted in denominator:** `Inkling-2-Mini` experienced `1` API error on `val_unseen_schema`, `1` on `spider_dev_tier1`, and `4` on `spider_syn_dev_tier1` (retained as misses).
   - **Transport & batching latency asymmetry:** `Inkling-2-Mini` p50 latencies (`7.97–14.14 s`) include remote Tailscale HTTP round-trips and 4-slot `llama-server` contention under `concurrency=4`, whereas ONNX INT8 (`11.64–14.80 ms`) ran in-process on local Windows CPU (`4` threads).
   - **Minor visualization scope notes (`generate_charts.py`):** In Chart `02`, left-panel student bars show **Beam-4+rerank** IR exact match while overlaid diamonds show **greedy** table-set match, and the right-panel stacked bar compares `P3a` **greedy** error counts (`diag`) vs. `P3a_H6` **Beam-4+rerank** error counts (`h6`, matching the caveat in Entries `006`–`007`). In Chart `03`, unexported pilot baselines (`P1`/`P2`/`P3b`/`P3a`) use `est_int8_mb`/`est_fp16_mb` estimates alongside exact measured disk sizes for `P3a_H6` (`21.39 MB`) and `Inkling-2-Mini` (`16,844.8 MB`). Chart `04` visualizes the Entry `005` baseline `P3a` quantization cliff and `tau` calibration sweep, not a re-sweep on `P3a_H6`.
   - **Spider-Syn table grounding gap math:** `P3a_H6` (`77.37%` greedy on `n=570`) closed `7.90 pp` of the `15.86 pp` gap between baseline `P3a` (`69.47%`) and `Inkling-2-Mini` (`85.33%` on `n=150`), i.e., **`49.8%` (~half the gap)** — leaving meaningful lexical headroom.

---

## 5. Next Steps / Open Questions

1. **Close the `H3` structural gap (`16.67%` → `50%+` on `val_unseen_skeleton`):** Now that `Inkling-2-Mini` proves `77.78%` is achievable, synthesize grammar-valid **unseen compositional AST skeletons** (top-k ties, multi-hop joins, `HAVING`, multi-predicate conjunctions) and reverse-verbalize them on GX10 — keeping held-out validation templates strictly excluded from exact-template copying.
2. **Scale teacher paraphrases & balance abstentions:** Paraphrase the remaining `~3,400` training parents and raise `abstained` rewrite share from `4.7%` toward the `~20%` base prior, testing whether `P3a_H6` closes the remaining `8.0 pp` Spider-Syn table-grounding gap to `Inkling-2-Mini` (`85.33%`).
3. **Run `P3a_H6` calibration sweep & ONNX `val_unseen_skeleton` check:** Re-run Entry `005`'s `tau` sweep directly on `P3a_H6_full131` (targeting `val_unseen_paraphrase` abstention recovery from `55.0%` → `≥85%` without sacrificing `64.8%+` exec) and add `val_unseen_skeleton` to the ONNX CPU report for exact completeness.
4. **Acquire Spider `.sqlite` databases & unlock `test_sealed.jsonl` only at freeze:** Replace regex/EM proxy comparisons on Spider/Spider-Syn with true execution grading for both `P3a_H6` and `Inkling-2-Mini` (ideally full `583`/`570` for the teacher if budget permits), run ≥3 seeds, and keep `test_sealed.jsonl` locked until final model freeze.
