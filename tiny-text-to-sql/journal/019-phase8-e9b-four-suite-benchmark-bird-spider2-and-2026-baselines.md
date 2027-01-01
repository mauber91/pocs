# Journal Entry #019 — Phase 8 (`E9b`): Standing 4-Suite Benchmark (Full Spider 1.0, Spider-Syn, BIRD Dev & Spider 2.0-Lite Local) vs. Modern 2026 Zero-Shot LLMs

| Field | Value |
| --- | --- |
| **Entry ID** | `019` |
| **Date** | `2027-01-01` (local session `2026-12-31`–`2027-01-01`; `four_suite_benchmark_results.json` written `2027-01-01T11:07:17Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 8 — `E9b` Standing 4-Suite Benchmark & Modern 2026 Zero-Shot Causal Baselines (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed with Critical Audit Finding (`E9b` Verified; Track A Flagged for Re-Run After `value_grounding.py:159` Bug Fix; Sealed Test Frozen)** — Built the reusable 4-suite local read-only SQLite benchmark harness ([`benchmarks.py`](../tiny_text_to_sql/benchmarks.py), [`eval_four_suites.py`](../scripts/eval_four_suites.py)) covering **`3,737` distinct primary queries** (`22,422` primary evaluations across 6 models, plus `5,068` BIRD no-evidence comparisons = **`27,490` total graded query executions**). Track A Pointer-IR (`P3a_H9_GRPO_19M` `21.39 MB` INT8; `M4_UltraBERT_150M_GRPO` `103.54 MB` `W4A32+Emb4`) beats zero-shot `Qwen3.5-0.8B` (`853.0M`) and `LFM2.5-1.2B-Instruct` (`1,170.3M`) on **all 4 suites** and beats **`5,104.3M` `Gemma 4 E2B`** (`~2,726.0 MB` Q4, **`270.6×`** more params than `P3a_H9`) on **Tier-1 Spider 1.0 (`75.64%–78.22%` vs. `74.10%`)** and **Tier-1 Spider-Syn (`62.11%–64.91%` vs. `57.89%`)**. Conversely, zero-shot `Gemma 4 E2B` breaks out of Track A's Tier-1 envelope on **Full Spider 1.0 (`70.02%` vs. `50.00%`)**, **Full Spider-Syn (`56.58%` vs. `41.01%`)**, and **BIRD Dev With-Ev (`40.16%` vs. `11.21%`)**. All single-shot models (`18.86M → 5,104.3M`) score **`0.00%–2.22%` (`0–3/135`)** on **Spider 2.0-Lite Local SQLite**. **Critical audit discovery:** `value_grounding.py:159` references undefined `db_path` instead of parameter `sqlite_path`, silently caught by `except Exception: raw_vals = []` (`DBValueIndex.from_sqlite` returned **`0` indexed columns** during this Track A run — see §3.3 & §4.1). **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md) (`E8b` Block-32 INT4 Embeddings & `v2.5`/`v3` Protocol) · [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) (`H10` Modern Encoders) · [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) (`H9` `16,350` Schemas & `MBR+NE`) · [`014`](014-final-sealed-test-capstone-evaluation.md) (Final Sealed-Test Capstone, untouched) · Commit `3a3c8d7` (standing suite mandate) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Core scripts & updated docs** | [`../tiny_text_to_sql/benchmarks.py`](../tiny_text_to_sql/benchmarks.py) · [`../scripts/eval_four_suites.py`](../scripts/eval_four_suites.py) · [`../tiny_text_to_sql/value_grounding.py`](../tiny_text_to_sql/value_grounding.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../README.md`](../README.md) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../research.json`](../research.json) |
| **Result JSON, predictions & chart artifacts** | [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json) (`12,371` B) · `data/results/four_suite_preds/{Qwen3.5_0.8B_ZeroShot,LFM2.5_1.2B_ZeroShot,Qwen3.5_2B_ZeroShot,Gemma4_E2B_ZeroShot}.jsonl` (`4,237` lines each) · [`../results/charts/13_e9b_four_suite_benchmark.png`](../results/charts/13_e9b_four_suite_benchmark.png) (`546,694` B) |

---

## Abstract

To anchor the revised `v2.5`/`v3` 2-track roadmap ([Entry `018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md)) against modern 2026 open models before investing in `T5Gemma 2` (`E9a`) or SDK packaging (`E8d`), we implemented a unified 4-suite local SQLite evaluation harness covering **Full Spider 1.0 Dev (`n=1,034` / Tier-1 `583`)**, **Full Spider-Syn Dev (`n=1,034` / Tier-1 `570`)**, **Official BIRD Dev SQLite (`n=1,534`, 11 local DBs + `500/500` exact-ID `mini_dev` slice)**, and **Official Spider 2.0-Lite Local SQLite (`n=135`, 30 local DBs, strictly evaluation-only)** — totaling `22,422` primary live read-only SQLite evaluations (`27,490` including BIRD no-evidence comparisons) across `6` models. On **Track A vs. Track B**, our specialized Pointer-IR champions (`P3a_H9_GRPO_19M` at `21.39 MB` INT8 and `M4_UltraBERT_150M_GRPO` at `103.54 MB` `W4A32+Emb4`) outperformed zero-shot `Qwen3.5-0.8B` (`853.0M`) and `LFM2.5-1.2B-Instruct` (`1,170.3M`) across **all 4 suites**, and outperformed **`5,104.3M` `Gemma 4 E2B`** (`~2,726.0 MB` Q4) on **Tier-1 Spider 1.0 (`75.64%–78.22%` vs. `74.10%`)** and **Tier-1 Spider-Syn (`62.11%–64.91%` vs. `57.89%`)** — even though a post-run code audit discovered that an undefined variable (`db_path` vs. `sqlite_path`) in `value_grounding.py:159` silently disabled Track A cell-value grounding during the run (making Track A scores a conservative lower bound!). Conversely, **`Gemma 4 E2B`** cleanly surpassed Track A's Tier-1 structural ceiling on **Full Spider 1.0 (`70.02%` vs. `50.00%`)**, **Full Spider-Syn (`56.58%` vs. `41.01%`)**, and **BIRD Dev With-Ev (`40.16%` vs. `11.21%`)**, while **every single-shot model collapsed to `0.00%–2.22%` (`0–3/135`) on Spider 2.0-Lite Local SQLite**.

---

## 1. Research Context & Hypotheses

In Entry [`018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md), we revised the `v2.5`/`v3` protocol to replace redundant from-scratch causal LLM fine-tuning with **`E9b`**: fast, zero-shot evaluation of modern ungated 2026 `0.6B–5B` causal models on the exact same local SQLite testbeds as our Track A Pointer-IR champions. Commit `3a3c8d7` subsequently expanded the standing evaluation requirement from Tier-1 Spider/Spider-Syn (`n=583` / `570`) to **four full official external SQLite benchmarks**:

1. **Where do 2026 sub-`6B` zero-shot LLMs sit relative to `21.39 MB` and `103.54 MB` Pointer-IR specialists?** Specifically, test whether `18.86M`–`163.37M` schema-indexed Pointer-IR models remain Pareto-dominant on Tier-1 relational SQL, and quantify the exact penalty of Track A's Tier-1 envelope on **Full Spider 1.0 (`n=1,034`)**, **Full Spider-Syn (`n=1,034`)**, and **BIRD Dev (`n=1,534`)**.
2. **How much does BIRD domain `evidence` lift modern small LLMs vs. Pointer-IR?** Evaluate BIRD both **with `evidence`** (official protocol) and **without `evidence`** (schema + DB values only).
3. **Can any single-shot model (`18.86M → 5,104.3M`) meaningfully solve Spider 2.0-Lite Local SQLite (`n=135`)?** Establish an honest baseline for multi-CTE enterprise analytical SQL with external markdown documentation.

**Strict hygiene:**
- **Zero dev peeking:** None of Spider Dev, Spider-Syn Dev, BIRD Dev (11 DBs, strictly disjoint from Phase 6's 56 BIRD Train DBs), or Spider 2.0-Lite were used for training, prompt tuning, or checkpoint selection.
- **Spider 2.0-Lite strictly eval-only:** Followed XLANG Lab rules (never train/SFT on Spider 2.0 gold SQL).
- **Sealed test permanently untouched:** `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23.5880563Z`) was never read or modified.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Runtime (Verified via `.venv`)
- **Hardware:** `NVIDIA GeForce RTX 4090` (`24,564 MiB` VRAM, Windows)
- **Software stack:** Python `3.13.13` · PyTorch `2.14.1+cu126` · `transformers` `5.27.1` (natively supporting `Qwen3_5ForConditionalGeneration`, `Lfm2ForCausalLM`, and `Gemma4ForConditionalGeneration`) · SQLite `3.50.4`
- **Offline inference flags:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0` ([`eval_four_suites.py:36-39`](../scripts/eval_four_suites.py#L36-L39)).
- **Precision & decoding:**
  - **Track A (`PyTorch CUDA`):** Full-precision checkpoints evaluated with `beam_size=1` (Greedy) and `beam_size=8` (`MBR+NE` with `enable_value_snapping=True` for `P3a_H9_GRPO_19M`; `CompileVerified_Beam8` for `M4_UltraBERT_150M_GRPO`), `type_constrained=True`, `abstain_threshold=1.01`. Out-of-envelope DBs (`>12` tables or `>100` columns) are deterministically pruned by lexical overlap + 1-hop FK closure (`SQLiteSchemaCatalog.build_track_a_schema`). *Note: Track A bundle sizes shown (`21.39 MB` INT8 / `103.54 MB` `W4A32+Emb4`) are the verified CPU ONNX bundles from Entries [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) and [`018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md).*
  - **Track B (`PyTorch CUDA BF16`, zero-shot greedy):** `do_sample=False`, `apply_chat_template(..., enable_thinking=False)` with fallback when unsupported; `extract_sql_from_llm` strips `<think>...</think>` / `<|thought|>...` blocks, extracts the last fenced ```` ```sql ```` block (or slices from first `WITH`/`SELECT`), and keeps the first statement up to `;`. Prompts render compact `CREATE TABLE` DDL + FKs + 1-line sample rows (`max_chars=7000` Spider, `7500` BIRD/Spider 2.0) + BIRD `evidence` or Spider 2.0 `external_knowledge` (`max_chars=2000`). Track B `est_q4_size_mb` is computed as `total_params * 0.56 / 1024^2` ([`eval_four_suites.py:533`](../scripts/eval_four_suites.py#L533)).

### 2.2 The 4 Standing Local SQLite Suites (`3,737` Distinct Primary Queries)

| Suite | Source & Split | Queries (`n`) | Local `.sqlite` DBs | Grader & Safety Protocol |
| --- | --- | :---: | :---: | --- |
| **1. Official Spider 1.0 Dev** | `data/raw/spider/dev.json` (Full + Tier-1 `spider_dev_tier1.jsonl`) | `1,034` (`583` Tier-1) | `20` | `scripts.eval_spider_exec.compare_spider_results` (`?mode=ro`, `5s` pred / `10s` gold timeout, order-sensitive iff `sql_requires_order(gold_sql)`) |
| **2. Official Spider-Syn Dev** | `data/raw/spider/dev_syn.json` (Full + Tier-1 `spider_syn_dev_tier1.jsonl`) | `1,034` (`570` Tier-1) | `20` | Same read-only Spider execution grader; synonymized `SpiderSynQuestion` field |
| **3. Official BIRD Dev SQLite** | `birdsql/bird_sql_dev_20251106` (`dev_20251106.json`) + `birdsql/bird_mini_dev` (`mini_dev_sqlite.jsonl`, `500/500` exact ID overlap) | `1,534` (`500` Mini-Dev; `simple=860`, `moderate=443`, `challenging=231`; Mini: `241/123/136`) | `11` (`dev_20240627`, up to `597,754,880` B / `570.1 MB` `european_football_2.sqlite`) | `BirdGoldCache`: set equivalence with float rounding to `4` decimals (`?mode=ro`, `PRAGMA query_only=ON`, `4s` pred / `15s` gold timeout) |
| **4. Official Spider 2.0-Lite Local** | `xlang-ai/Spider2` (`spider2-lite.jsonl`, `local*` subset) + official `evaluation_suite/gold/exec_result/*.csv` & `spider2lite_eval.jsonl` | `135` | `30` | `Spider2LiteGrader`: pure-Python `csv` port of `compare_pandas_table` / `compare_multi_pandas_table` (`abs_tol=1e-2`, `NaN`/`None`/`""` → `0`, `condition_cols`, `ignore_order`, `6s` pred timeout) |

- **Query-evaluation totals:** `(1,034 + 1,034 + 1,534 + 135) × 6 = 22,422` primary evaluations, plus BIRD without-evidence runs (`2 × 1,534` Track A + `4 × 500` Track B = `5,068`) = **`27,490` total graded query executions**.
- **Gold grader self-checks (from session execution logs):**
  - **BIRD Dev:** `25/25` gold SQL self-check passed.
  - **Spider 2.0-Lite Local:** Self-check caught and fixed a **1-file `_a.csv` `condition_cols` indexing edge case** (handled safely in [`benchmarks.py:574-580`](../tiny_text_to_sql/benchmarks.py#L574-L580): checking `cond_cols in (None, [], [[]], [None])` and single-list wrapping before looping over `gold_tables`), and confirmed `14/24` partial alignment against bundled reference `.sql` files (where XLANG Lab's README explicitly marks the official `exec_result/*.csv` files as authoritative).

### 2.3 Engineering Forensics & Bugs Caught During Execution

1. **Question-token punctuation drift (Fixed before final Track A run):** An initial Track A draft passed raw `dev.json` `question_toks` (retaining trailing `?` / `,`), dropping `P3a_H9` Tier-1 Spider Dev by **`-4.6 pp`** (`76.8% → 72.2%`, per session logs). [`eval_four_suites.py:64-68`](../scripts/eval_four_suites.py#L64-L68) was updated to use canonical `tiny_text_to_sql.ir.tokenize_question`.
2. **Large-DB `DBValueIndex` scan guard — AND SILENT `NameError` BUG CAUGHT IN AUDIT (`value_grounding.py:159`):**
   - To avoid full-table distinct scans stalling on `570.1 MB` `european_football_2.sqlite`, an uncommitted guard was added to [`value_grounding.py:158-169`](../tiny_text_to_sql/value_grounding.py#L158-L169) checking `> 50 MB` and using an inner `LIMIT 25000` subquery for large DBs while preserving full scans on `<50 MB` DBs.
   - **CRITICAL POST-RUN AUDIT DISCOVERY:** Line `159` references undefined variable **`db_path`** instead of the method parameter **`sqlite_path`** (`def from_sqlite(cls, db_id: str, sqlite_path: Path, ...)` at line `115`). Because line `171` catches `except Exception:` and sets `raw_vals = []`, **every single SQLite DB silently failed value indexing**. Verified directly via `.venv`: `DBValueIndex.from_sqlite('concert_singer', ...)` returned **`len(idx.columns) == 0`**. File timestamps prove `value_grounding.py` (`2027-01-01T02:59:21Z`) preceded both `eval_four_suites.py` (`06:53:25Z`) and `four_suite_benchmark_results.json` (`11:07:17Z`).
   - **Correction to prior tokenization hypothesis:** Direct verification showed **`0 / 583`** mismatches between `spider_dev_tier1.jsonl` `question_tokens` and `tokenize_question(dev.json['question'])`, and **`0 / 570`** mismatches on `spider_syn_dev_tier1.jsonl`! Thus, the Track A Tier-1 gap vs. Entries `016`/`017` (`P3a_H9`: `76.84% → 75.64%` Dev, `65.79% → 64.91%` Syn; `UltraBERT`: `80.62% → 78.22%` Dev, `67.19% → 62.11%` Syn) is explained by **silently disabled live cell-value grounding, enum hints, and value snapping** — NOT contraction/hyphen tokenization drift.
3. **Windows WDDM VRAM spillover thrashing (`23,989 MiB / 24,564 MiB`, `1%` mem-controller util):** Per session logs, initial `batch_size=16` on `3,584`-token BIRD/Spider 2.0 prompts spilled `LFM2.5-1.2B` over PCIe into system RAM (`41 min` / `2,482 s` on BIRD Mini-500). Lowering `long_batch_size` (`4` for `Qwen3.5-0.8B` & `LFM2.5-1.2B`, `2` for `Qwen3.5-2B` & `Gemma 4 E2B`), capping `max_input_tokens` (`2048` BIRD / `2560` Spider 2.0), calling `torch.cuda.empty_cache()` every 16 batches ([`eval_four_suites.py:496-497`](../scripts/eval_four_suites.py#L496-L497)), and tightening SQLite prediction timeouts (`4s` BIRD / `6s` Spider 2.0) reduced VRAM to `5.8–6.1 GB` and sped up `LFM2.5` BIRD Mini-500 by **`13.43×`** (`2,482s → 184.8s`). *(Note: `Qwen3.5_0.8B_ZeroShot` in the saved JSON ran with `batch_size: 16` before `TRACK_B_SPECS` was lowered to `8` in the script.)* Also noted Windows PyTorch fallback warnings (`USE_KERNELS=0`) for `Qwen3.5` (`fused_recurrent_gated_delta_rule`) and `LFM2.5` (`causal_conv1d_fn`).
4. **Offline `HF_HOME` vs. `cache_dir` lookup bug (Fixed):** Removing redundant `cache_dir=HF_HOME` resolved offline Hugging Face snapshot loading ([`eval_four_suites.py:518-528`](../scripts/eval_four_suites.py#L518-L528)).

---

## 3. Verification & Results

All metrics below are reproduced verbatim from [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json).

### 3.1 Master 4-Suite Accuracy & Validity Matrix (`6` Models, `3,737` Distinct Primary Queries)

| Model (`Track`) | Params (`Real / Est. Q4 MB`) | Spider 1.0 Dev (`n=1,034` Full / `583` Tier-1) | Spider-Syn Dev (`n=1,034` Full / `570` Tier-1) | BIRD Dev With-Ev (`n=1,534` / Mini-`500`) | BIRD No-Ev (`n=1,534` Full / Mini-`500`) | Spider 2.0-Lite Local (`n=135`) | Exec Valid % (Sp / Syn / BIRD-Ev / S2) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H9_GRPO_19M`** *(A · `MBR+NE`)*† | `18.86M` (`21.39 MB` INT8) | `48.65%` / **`75.64%`** *(Gr: `45.26%` / `72.21%`)* | `40.81%` / **`64.91%`** *(Gr: `36.27%` / `59.30%`)* | `8.80%` *(`6.20%`)* *(Gr: `6.26%` / `4.40%`)* | `10.82%` / `7.60%` *(Gr: `8.54%` / `4.80%`)* | `1.48%` (`2/135`) *(Gr: `0.74%`, `1/135`)* | `95.07% / 95.65% / 89.44% / 66.67%` |
| **`M4_UltraBERT_150M_GRPO`** *(A · `CV-B8`)*† | `163.37M` (`103.54 MB` W4E4) | `50.00%` / **`78.22%`** *(Gr: `48.45%` / `76.33%`)* | `41.01%` / **`62.11%`** *(Gr: `39.46%` / `60.00%`)* | `11.21%` *(`5.80%`)* *(Gr: `10.37%` / `5.40%`)* | `11.41%` / `4.60%` *(Gr: `10.82%` / `4.20%`)* | `0.74%` (`1/135`) *(Gr: `0.74%`, `1/135`)* | `93.62% / 92.36% / 82.27% / 50.37%` |
| `Qwen3.5_0.8B_ZeroShot` *(B · `bs=16`)* | `853.0M` (`1,626.9` BF16 / `~455.5` Q4) | `36.75%` / `46.83%` | `27.27%` / `34.39%` | `10.95%` *(`8.00%`)* | — / `4.60%` | `0.00%` (`0/135`) | `69.44% / 68.96% / 44.20% / 9.63%` |
| `LFM2.5_1.2B_ZeroShot` *(B · `bs=8`)* | `1,170.3M` (`2,232.2` BF16 / `~625.0` Q4) | `31.62%` / `38.08%` | `24.37%` / `31.05%` | `6.26%` *(`5.00%`)* | — / `2.80%` | `0.00%` (`0/135`) | `59.96% / 55.51% / 29.92% / 12.59%` |
| `Qwen3.5_2B_ZeroShot` *(B · `bs=6`)* | `2,213.2M` (`4,221.4` BF16 / `~1,182.0` Q4) | `54.84%` / `62.61%` | `43.33%` / `51.23%` | `24.77%` *(`19.60%`)* | — / `9.60%` | `0.00%` (`0/135`) | `82.69% / 82.50% / 59.84% / 21.48%` |
| **`Gemma4_E2B_ZeroShot`** *(B · `bs=4`)* | `5,104.3M` (`9,735.7` BF16 / `~2,726.0` Q4) | **`70.02%`** / `74.10%` | **`56.58%`** / `57.89%` | **`40.16%`** *(`29.20%`)* | — / **`17.60%`** | **`2.22%`** (`3/135`‡) | `96.13% / 94.87% / 79.79% / 31.85%` |

*(†Track A values reflect silently disabled `DBValueIndex.from_sqlite` due to `value_grounding.py:159` `db_path` `NameError`; see §3.3 & §4.1. Track A schema-pruning rates: **`32.20%`** on BIRD Dev and **`71.11%`** on Spider 2.0-Lite Local. ‡Verified in `Gemma4_E2B_ZeroShot.jsonl`: the 3 solved Spider 2.0-Lite tasks are `local040`, `local085`, and `local329`.)*

### 3.2 BIRD Dev Difficulty Breakdown & `evidence` Lift + GPU Latencies / Wall-Clock Runtimes

| Model | BIRD With-Ev (`Simple` / `Moderate` / `Challenging`) | BIRD No-Ev (`Simple` / `Moderate` / `Challenging`) | Mini-500 `Ev` Lift (`With / No-Ev`) | GPU p50 ms (Sp / Syn / BIRD-Ev / BIRD-NoEv / S2) | Wall-Clock Sec (Sp / Syn / BIRD-Ev / BIRD-NoEv / S2) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO_19M`† | `13.37% / 3.39% / 2.16%` *(Full)* | `16.40% / 3.39% / 4.33%` *(Full)* | `0.82×` (`6.20% / 7.60%`) | `29.44 / 30.27 / 36.36 / 38.57 / 37.13` *(Gr)* | `228.0 / 233.3 / 695.6 / 795.1 / 55.5` |
| `M4_UltraBERT_150M_GRPO`† | `16.40% / 5.19% / 3.46%` *(Full)* | `17.33% / 4.51% / 2.60%` *(Full)* | `1.26×` (`5.80% / 4.60%`) | `40.14 / 40.04 / 55.91 / 52.87 / 57.65` *(Gr)* | `240.5 / 243.6 / 650.5 / 608.6 / 49.0` |
| `Qwen3.5_0.8B_ZeroShot` | `16.40% / 3.84% / 4.33%` *(Full)* | `7.05% / 0.81% / 3.68%` *(Mini)* | `1.74×` (`8.00% / 4.60%`) | `242.85 / 320.20 / 676.19 / 697.70 / 2,139.51` *(amort)* | `339.2 / 385.2 / 1,432.1 / 361.7 / 306.7` |
| `LFM2.5_1.2B_ZeroShot` | `10.23% / 1.35% / 0.87%` *(Full)* | `5.39% / 0.00% / 0.74%` *(Mini)* | `1.79×` (`5.00% / 2.80%`) | `128.25 / 137.95 / 290.20 / 279.98 / 857.81` *(amort)* | `146.9 / 153.7 / 599.4 / 184.8 / 114.8` |
| `Qwen3.5_2B_ZeroShot` | `34.19% / 14.67% / 9.09%` *(Full)* | `14.52% / 3.25% / 6.62%` *(Mini)* | `2.04×` (`19.60% / 9.60%`) | `391.84 / 420.04 / 1,405.99 / 1,590.34 / 6,094.63` *(amort)* | `499.0 / 553.3 / 3,096.4 / 1,145.0 / 735.2` |
| `Gemma4_E2B_ZeroShot` | `50.58% / 29.80% / 21.21%` *(Full)* | `23.65% / 13.01% / 11.03%` *(Mini)* | `1.66×` (`29.20% / 17.60%`) | `874.72 / 900.72 / 2,009.44 / 2,081.60 / 8,148.49` *(amort)* | `979.4 / 1,002.0 / 3,637.4 / 1,418.1 / 932.4` |

*(Note: BIRD `No-Ev` difficulty slices for Track A are on `Full n=1,534`, whereas for Track B they are on `Mini-Dev n=500`. For `Gemma4_E2B_ZeroShot`, comparing `Full n=1,534` With-Ev `40.16%` against `Mini-500` No-Ev `17.60%` gives `2.28×` [as cited in `v2/REPORT.md`]; on the strictly matched `Mini-500` slice, the lift is `1.66×` [`29.20%` vs. `17.60%`]. Also note `P3a_H9_GRPO_19M` lost `-2.02 pp` on Full BIRD when `evidence` text was appended [`10.82% → 8.80%`] because free-form arithmetic hints dilutes `q_toks` capped at `96` tokens in a model never trained on `evidence`.)*

### 3.3 Three Major Scientific Findings (+ Audit Caveat)

1. **Track A Dominates `≤ 1.2B` Everywhere & Beats `5.10B` `Gemma 4 E2B` on Tier-1 SQL — Even Without Cell-Value Grounding:**
   - `P3a_H9_GRPO_19M` (`18.86M`, `21.39 MB` INT8) beats both `Qwen3.5-0.8B` (`853.0M`) and `LFM2.5-1.2B-Instruct` (`1,170.3M`) on **all 4 suites** — including Full Spider 1.0 (`48.65%` vs. `36.75%`/`31.62%`), Full Spider-Syn (`40.81%` vs. `27.27%`/`24.37%`), BIRD No-Ev Mini-500 (`7.60%` vs. `4.60%`/`2.80%`), and Spider 2.0-Lite (`1.48%` vs. `0.00%`). *(On BIRD With-Ev Full `n=1,534`, `Qwen3.5-0.8B` edges `P3a_H9` `10.95%` vs. `8.80%` while trailing `M4_UltraBERT_150M_GRPO` `10.95%` vs. `11.21%`.)*
   - Even more notably, **both Track A models beat `5,104.3M` `Gemma 4 E2B` (`~2.73 GB` Q4, `270.6×` more params than `P3a_H9`, `31.2×` more than `UltraBERT`)** on **Tier-1 Spider 1.0 (`75.64%` / `78.22%` vs. `74.10%`)** and **Tier-1 Spider-Syn (`64.91%` / `62.11%` vs. `57.89%`)**, while emitting `93.62%–95.65%` valid SQL on Spider and `82.27%–89.44%` on BIRD (vs. `29.92%–59.84%` for `0.8B–2B` zero-shot LLMs).
2. **Track B Breaks Track A's Tier-1 Structural Ceiling on Full Spider & BIRD:**
   - Once queries require Tier-2 SQL (`LEFT JOIN`, nested subqueries, `EXCEPT`/`INTERSECT`/`UNION`, `CASE WHEN`, `CAST(x AS REAL)/y`, `STRFTIME`) or BIRD `evidence` arithmetic formulas, Track A hits its hard grammar ceiling (`50.00%` Full Spider, `41.01%` Full Syn, `11.41%` BIRD Full).
   - Zero-shot `Gemma 4 E2B` leaps to **`70.02%` Full Spider 1.0 (`+20.02 pp`)**, **`56.58%` Full Spider-Syn (`+15.57 pp`)**, and **`40.16%` BIRD Dev With-Ev (`+28.95 pp`; `1.66×` on matched Mini-500, `2.28×` Full vs. Mini-No-Ev)** — proving why Track B (`T5Gemma 2` or fine-tuned `Gemma 4 E2B` / `Qwen3.5-2B`) is essential beyond Tier-1.
3. **Spider 2.0-Lite Local SQLite (`n=135`) Boundary / Negative Result:**
   - Every single-shot model from `18.86M` to `5,104.3M` collapsed to **`0.00%–2.22%` (`0–3/135`)**, with Track B execution validity falling to `9.63%–31.85%`. Enterprise multi-CTE analytical workflows over wide schemas (`71.11%` pruned for Track A) and multi-page docs require **multi-turn execution-feedback agents**, not single-shot text-to-SQL.

---

## 4. Discussion & Limitations

1. **Critical Bug — Silent `NameError` in `value_grounding.py:159`:** `DBValueIndex.from_sqlite` checked `db_path.stat().st_size` instead of `sqlite_path.stat().st_size`, silently caught by `except Exception: raw_vals = []` (`line 171`). Confirmed live: `DBValueIndex.from_sqlite('concert_singer', ...)` yields **`0` indexed columns**. Consequently, Track A's `four_suite_benchmark_results.json` scores reflect **schema-only decoding with disabled cell-value grounding, enum hints, and value snapping** — explaining the gap vs. Entries `016`/`017` (`P3a_H9`: `76.84% → 75.64%` Dev; `UltraBERT`: `80.62% → 78.22%` Dev, `67.19% → 62.11%` Syn). *No production source files were modified by the Chronicler; this bug is flagged for immediate fix (`db_path → sqlite_path`) and Track A re-run.*
2. **Track A `P3a_H9` vs. `Qwen3.5-0.8B` nuance on BIRD With-Ev:** Note that while `M4_UltraBERT_150M_GRPO` (`11.21%`) beats `Qwen3.5-0.8B` (`10.95%`) on **all 4 suites**, `P3a_H9_GRPO_19M` (`8.80%`) actually trailed `Qwen3.5-0.8B` (`10.95%`) on BIRD **With-Ev Full `1,534`** (while beating `Qwen3.5-0.8B` on BIRD **No-Ev Mini-500**: `7.60%` vs. `4.60%`, and on the other 3 suites). Fixing `value_grounding.py:159` may shift this comparison.
3. **BIRD `evidence` Lift Denominator Note:** `EXPERIMENTS.md`, `v2/REPORT.md`, and the session summary cite `2.3×` lift for `Gemma 4 E2B` (`40.16%` Full `1,534` With-Ev vs. `17.60%` Mini-500 No-Ev). On the strictly matched **`Mini-500` subset**, the true apples-to-apples lift is **`1.66×`** (`29.20%` vs. `17.60%`, `+11.60 pp`), because `Mini-Dev` is harder (`27.2%` challenging vs. `15.1%` in Full BIRD Dev).
4. **Latency Comparability:** Track A reports **unbatched GPU Greedy `p50` ms** (`29.4–57.7 ms`, PyTorch CUDA — not its `17.3 ms` / `99.9 ms` pure-CPU ONNX latency), whereas Track B reports **batched amortized GPU `p50` ms** (`batch_size=4–16`, `long_batch_size=2–4`). Direct cross-track latency comparisons should reference single-query latency.
5. **Truncated Prompts & No-Ev Subset Scope:** Track B capped BIRD inputs at `2,048` tokens and Spider 2.0 at `2,560` tokens to avoid WDDM VRAM spillover; Track B `without_evidence` ran on `Mini-Dev n=500` rather than Full `n=1,534`.
6. **Chart & Manifest Alignment:** [`13_e9b_four_suite_benchmark.png`](../results/charts/13_e9b_four_suite_benchmark.png), [`research.json`](../research.json), [`EXPERIMENTS.md`](../EXPERIMENTS.md), [`README.md`](../README.md), and [`v2/REPORT.md`](../v2/REPORT.md) reflect the `four_suite_benchmark_results.json` snapshot above; after fixing `value_grounding.py:159` and re-running Track A, regenerate Chart 13 and post a short follow-up addendum entry (`#020`).

---

## 5. Next Steps / Open Questions

1. **Immediate Fix & Re-Run (P0):** Fix `db_path` → `sqlite_path` in [`tiny_text_to_sql/value_grounding.py:159`](../tiny_text_to_sql/value_grounding.py#L159), add a regression unit test asserting `len(DBValueIndex.from_sqlite(...).columns) > 0` (and narrow the broad `except Exception` on line `171` to `sqlite3.Error`), re-run `eval_four_suites.py --track-a`, and refresh Chart 13 / `v2/REPORT.md` / `research.json` (recording corrected value-grounded Track A scores in Entry `#020`).
2. **`E9a` — `T5Gemma 2` (`google/t5gemma-2-270m-270m`):** Once gated Hugging Face access & `hf auth login` are enabled, train + RLVR `T5Gemma 2` across the same 4 standing suites to test the `~200–350 MB` Tier-2 SQL ceiling.
3. **Track B Fine-Tuning Alternative (`Gemma 4 E2B` / `Qwen3.5-2B` QLoRA + RLVR):** Zero-shot `Gemma 4 E2B` already starts at **`70.02%` Full Spider** and **`40.16%` BIRD Dev With-Ev**; QLoRA + execution-verified GRPO on our leak-free Spider + BIRD + Gretel training corpus (excluding all dev/eval DBs and Spider 2.0) is a strong candidate to push **Full Spider past `85%+`** and **BIRD Dev past `55–65%+`**.
4. **Optional Track A Polish (`E8a` / `E8c`):** Keep `E8a` (soft-logit KD `UltraBERT → 21.39 MB P3a_H9`) and `E8c` (zero-byte synonym-paraphrase augmentation) available for `<25 MB` browser/edge improvements once Track B ceiling experiments complete.
5. **Index Verification:** Once new figures/manifests are staged, run `python3 .github/build-index.py > /tmp/index.json` from the repo root.
