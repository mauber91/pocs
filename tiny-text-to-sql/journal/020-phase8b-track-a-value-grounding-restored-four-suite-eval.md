# Journal Entry #020 — Phase 8b: Restored Track A SQLite Value Grounding & Updated 4-Suite Benchmark

| Field | Value |
| --- | --- |
| **Entry ID** | `020` |
| **Date** | `2027-01-01` (`four_suite_benchmark_results.json` written `2027-01-01T15:55:52Z`; `13_e9b_four_suite_benchmark.png` written `2027-01-01T15:57:02Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 8b — Track A Value-Grounding Restoration, Telemetry & Controlled Natural Ablation (Post-Capstone) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed & Verified (`0.00 pp` Parity Restored with `#016`/`#017`; Sealed Test Frozen)** — Re-evaluated both Track A Pointer-IR champions (`P3a_H9_GRPO_19M` & `M4_UltraBERT_150M_GRPO`) across all 4 standing local read-only SQLite suites after fixing the silent `db_path` → `sqlite_path` `NameError` in `value_grounding.py:159` (commit `a27495b`), narrowing the broad `except Exception` to `sqlite3.Error`, adding `len(idx.columns) > 0` regression testing, and instrumenting `value_grounding_active` + `vg_cell_hit_pct` telemetry in `eval_four_suites.py` (total Track A runtime `4,018.9 s` / `1h6m59s` summed per suite; `~1h7m7s` wall-clock). Restoring live SQLite value grounding created a **controlled natural ablation** (exact same checkpoints, `VG OFF` in `#019` vs. `VG ON` in `#020`): **`M4_UltraBERT_150M_GRPO`** (`103.54 MB` W4E4) surged **`+6.91 pp` (`+61.6%` rel.)** on BIRD Dev With-Ev (`11.21% → 18.12%`), **`+5.87 pp`** on BIRD Dev No-Ev (`11.41% → 17.28%`; Mini-500 `4.60% → 11.00%`, **surpassing `2.21B` `Qwen3.5-2B` `9.60%`**), **`+5.08 pp`** on Tier-1 Spider-Syn (`62.11% → 67.19%`), **`+3.19 pp`** on Full Spider-Syn (`41.01% → 44.20%`, **surpassing `2.21B` `Qwen3.5-2B` `43.33%`**), **`+2.40 pp`** on Tier-1 Spider 1.0 (`78.22% → 80.62%`), and **`2×`** on Spider 2.0-Lite (`0.74% → 1.48%`, `2/135`). **`P3a_H9_GRPO_19M`** (`21.39 MB` INT8) gained **`+3.13 pp`** on BIRD No-Ev (`10.82% → 13.95%`), **`+1.76 pp`** on BIRD With-Ev (`8.80% → 10.56%`), **`+1.20 pp`** on Tier-1 Spider (`75.64% → 76.84%`), and **`+0.88 pp`** on Tier-1 Syn (`64.91% → 65.79%`). Both models achieved **exact `0.00 pp` parity** with Entries [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) and [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) across all 8 Tier-1 Greedy/Best numbers. **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) (`E9b` baseline + audit discovery) · [`018`](018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md) (`E8b` `103.54 MB` bundle) · [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) (`H10` `M4_UltraBERT_150M_GRPO`) · [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) (`H9` `P3a_H9_GRPO_19M`) · Commit `a27495b` (`value_grounding.py` fix & test) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Code & updated docs** | [`../tiny_text_to_sql/value_grounding.py`](../tiny_text_to_sql/value_grounding.py) · [`../tests/test_value_grounding.py`](../tests/test_value_grounding.py) · [`../scripts/eval_four_suites.py`](../scripts/eval_four_suites.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../README.md`](../README.md) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../research.json`](../research.json) |
| **Result JSON & chart artifact** | [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json) (`12,810` B) · [`../results/charts/13_e9b_four_suite_benchmark.png`](../results/charts/13_e9b_four_suite_benchmark.png) (`558,696` B) |

---

## Abstract

Following Entry [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md)'s post-run audit discovery that an undefined variable (`db_path` instead of `sqlite_path`) in `value_grounding.py:159` had silently disabled `DBValueIndex.from_sqlite` across all Track A evaluations, we fixed the defect (commit `a27495b`), added regression verification and explicit `value_grounding_active` / `vg_cell_hit_pct` telemetry in [`eval_four_suites.py`](../scripts/eval_four_suites.py), and re-ran both Track A champions (`P3a_H9_GRPO_19M` and `M4_UltraBERT_150M_GRPO`) across the exact same 4 standing local SQLite suites (`4,018.9 s` summed per-suite runtime; `~1h7m7s` wall-clock on RTX 4090; Track B results carried over verbatim from `#019`). Because the checkpoints, schemas, prompts, and graders were identical, `#019` vs. `#020` forms a **clean controlled natural ablation** of live SQLite value grounding (`OFF` vs. `ON`): cell-value hits reached `42.26%` (Spider 1.0), `41.88%` (Spider-Syn), `79.40%` (BIRD No-Ev), `86.70%` (BIRD With-Ev), and `74.81%` (Spider 2.0-Lite). Every previously observed Tier-1 gap vs. Entries [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) and [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) vanished to **`0.00 pp`**, while **`M4_UltraBERT_150M_GRPO` (`103.54 MB` W4E4)** captured **`1.8×–5.8×` larger gains** than `P3a_H9_GRPO_19M` (`21.39 MB` INT8) — surging **`+6.91 pp` on BIRD Dev With-Ev (`11.21% → 18.12%`)**, flipping its BIRD `evidence` delta positive (`-0.20 pp → +0.84 pp`), and **surpassing `2.21B` zero-shot `Qwen3.5-2B`** on both **Full Spider-Syn (`44.20%` vs. `43.33%`)** and **BIRD Mini-500 No-Ev (`11.00%` vs. `9.60%`)**.

---

## 1. Research Context & Hypotheses

In Entry [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) (§2.3 & §4.1), a post-run code audit established that `DBValueIndex.from_sqlite` had checked `db_path.stat().st_size` instead of the parameter `sqlite_path.stat().st_size` inside a broad `except Exception:` block (`value_grounding.py:159, 171`). Consequently, `len(idx.columns)` was silently `0` for every database in the `#019` Track A run — stripping out matched cell-value tokens, categorical enum hints, RAT-SQL value-match edges (`16` / `17`), and canonical DB value snapping.

This Phase 8b follow-up directly tests three falsifiable expectations before committing compute to Track B (`E9a` `T5Gemma 2` or `Gemma 4 E2B` fine-tuning):

1. **Parity restoration (`#016` / `#017`):** Once `DBValueIndex.from_sqlite` is genuinely active, do `P3a_H9_GRPO_19M` (`74.10%` Gr / `76.84%` Best Spider; `60.00%` Gr / `65.79%` Best Syn) and `M4_UltraBERT_150M_GRPO` (`79.07%` Gr / `80.62%` Best Spider; `64.56%` Gr / `67.19%` Best Syn) reproduce their Phase 6/7 Tier-1 SQLite execution accuracies exactly?
2. **Value-grounding lift on wide, messy schemas (BIRD & Spider 2.0-Lite):** How large is the causal lift of live DB cell-value grounding on BIRD Dev (`n=1,534`, with and without `evidence`) and Spider 2.0-Lite Local (`n=135`) when measured with **exact same checkpoints** (`#019` `VG OFF` vs. `#020` `VG ON`)?
3. **Capacity × value-grounding interaction:** Does the 24-layer `H=768` `M4_UltraBERT_150M_GRPO` encoder exploit injected cell-value tokens and RAT edges `16–17` substantially better than the 12-layer `H=256` `P3a_H9_GRPO_19M` encoder on noisy real-world schemas and BIRD `evidence` text?

**Strict hygiene:**
- **Zero dev peeking:** Checkpoints [`P3a_H9_GRPO_19M.pt`](../checkpoints/h9/P3a_H9_GRPO_19M.pt) and [`M4_UltraBERT_150M_GRPO.pt`](../checkpoints/h10/M4_UltraBERT_150M_GRPO.pt) were unmodified; no Spider, Spider-Syn, BIRD Dev, or Spider 2.0-Lite examples were used for training, tuning, or selection.
- **Sealed test permanently untouched:** Verified on disk — `data/synthetic_v2/test_sealed.jsonl` remains `298,863` B with `LastWriteTimeUtc: 2026-12-27T04:13:23Z`.
- **Track B unchanged:** All four zero-shot Track B entries (`Qwen3.5_0.8B_ZeroShot`, `LFM2.5_1.2B_ZeroShot`, `Qwen3.5_2B_ZeroShot`, `Gemma4_E2B_ZeroShot`) are preserved verbatim from commit `a27495b` (Entry `#019`).

---

## 2. Methodology & Artifacts

### 2.1 Root-Cause Fix & Instrumentation (`a27495b` + Working-Tree Telemetry)

1. **Bug fix & exception narrowing (committed in `a27495b`):**
   - [`tiny_text_to_sql/value_grounding.py:159`](../tiny_text_to_sql/value_grounding.py#L159): Replaced undefined `db_path.stat().st_size` with `sqlite_path.stat().st_size` (full `SELECT DISTINCT` scan for DBs `≤ 50 MB`; bounded inner `LIMIT 25000` subquery for `> 50 MB` BIRD/Spider 2.0 DBs).
   - [`tiny_text_to_sql/value_grounding.py:171`](../tiny_text_to_sql/value_grounding.py#L171): Narrowed `except Exception:` to `except sqlite3.Error:` so programming errors (like `NameError`) can never again fail silently.
2. **Regression test (committed in `a27495b`):**
   - [`tests/test_value_grounding.py:98`](../tests/test_value_grounding.py#L98): Added `self.assertGreater(len(idx.columns), 0)` in `test_real_spider_concert_singer_sqlite_and_rerank`.
3. **Explicit telemetry & safe tokenizer guard (working tree changes in [`scripts/eval_four_suites.py`](../scripts/eval_four_suites.py)):**
   - `_decode_track_a_one` ([lines `181–236`](../scripts/eval_four_suites.py#L181-L236)): Now returns `had_cell_hit = bool(vg is not None and vg.col_matched_values)`.
   - `evaluate_track_a_model` ([lines `277, 316, 367, 407`](../scripts/eval_four_suites.py#L277)): Records `"value_grounding_active": true` at the model level and `"vg_cell_hit_pct"` on every suite (Spider 1.0 Dev, Spider-Syn Dev, BIRD Dev `without_evidence` & `with_evidence`, and Spider 2.0-Lite Local).
   - Suite 4 tokenization consistency ([line `385`](../scripts/eval_four_suites.py#L385), previously line `377` in `a27495b`): Switched `tokenize_question(q_text)[:96]` to `_safe_qtoks(q_text, cap=96)` ([lines `64–68`](../scripts/eval_four_suites.py#L64-L68)) so empty/punctuation-only strings fall back safely to `["select"]`, matching Spider 1.0, Spider-Syn, and BIRD handling.

### 2.2 Evaluation Environment (Verified via `tiny-text-to-sql/.venv`)
- **Hardware:** `NVIDIA GeForce RTX 4090` (`24,564 MiB` VRAM, Windows)
- **Software stack:** Python `3.13.13` · PyTorch `2.14.1+cu126` · SQLite `3.50.4` · Offline HF mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_KERNELS=0`)
- **Suites & counts:** Identical to Entry [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) (`3,737` distinct primary queries: Spider 1.0 Dev `1,034`/`583`, Spider-Syn Dev `1,034`/`570`, BIRD Dev `1,534`/`500`, Spider 2.0-Lite Local `135`; Track A evaluates both `without_evidence` and `with_evidence` on full BIRD `n=1,534`).
- **Track A runtime:** Summed `eval_seconds` across all 10 Track A suite passes = **`4,018.9 s` (`1h6m59s`)**, up `+219.2 s` (`+5.8%`) from `#019`'s `3,799.7 s` (`1h3m20s`) due to live SQLite value indexing/matching (`~1h7m7s` total process wall-clock including model/DB loading).

---

## 3. Verification & Results

All `#019` (`VG OFF`) figures are reproduced from `git show a27495b:tiny-text-to-sql/data/results/four_suite_benchmark_results.json`; all `#020` (`VG ON`) figures are reproduced from [`../data/results/four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json).

### 3.1 Controlled Natural Ablation: Value Grounding OFF (`#019`) vs. ON (`#020`)

*Exact same checkpoints, schemas, question tokenization, and graders — the sole functional difference is live `DBValueIndex.from_sqlite` (`0` indexed columns in `#019` vs. active indexing & value snapping in `#020`).*

| Model | Suite / Metric | `#019` (`VG OFF`) | `#020` (`VG ON`) | Delta (`pp`) | `vg_cell_hit_pct` | Valid SQL (`#019 → #020`) | GPU Greedy p50 ms (`#019 → #020`) | `eval_seconds` (`#019 → #020`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H9_GRPO_19M`** *(MBR+NE)* | Spider 1.0 Full (`1,034`) Best / Gr | `48.65%` / `45.26%` | **`49.71%`** / `46.81%` | **`+1.06`** / `+1.55` | `42.26%` | `95.07% → 95.26%` | `29.44 → 28.57` | `228.0 → 225.1` |
| | Spider 1.0 Tier-1 (`583`) Best / Gr | `75.64%` / `72.21%` | **`76.84%`** / **`74.10%`**★ | **`+1.20`** / `+1.89` | *(in full)* | — | — | — |
| | Spider-Syn Full (`1,034`) Best / Gr | `40.81%` / `36.27%` | **`41.39%`** / `36.85%` | **`+0.58`** / `+0.58` | `41.88%` | `95.65% → 95.26%` | `30.27 → 28.61` | `233.3 → 223.8` |
| | Spider-Syn Tier-1 (`570`) Best / Gr | `64.91%` / `59.30%` | **`65.79%`** / **`60.00%`**★ | **`+0.88`** / `+0.70` | *(in full)* | — | — | — |
| | BIRD No-Ev Full (`1,534`) Best / Gr | `10.82%` / `8.54%` | **`13.95%`** / `10.69%` | **`+3.13`** / `+2.15` | `79.40%` | `85.92% → 87.61%` | `38.57 → 38.50` | `795.1 → 876.8` |
| | BIRD No-Ev Mini-`500` Best / Gr | `7.60%` / `4.80%` | **`8.60%`** / `6.40%` | **`+1.00`** / `+1.60` | *(in full)* | — | — | — |
| | BIRD With-Ev Full (`1,534`) Best / Gr | `8.80%` / `6.26%` | **`10.56%`** / `8.02%` | **`+1.76`** / `+1.76` | `86.70%` | `89.44% → 89.11%` | `36.36 → 37.76` | `695.6 → 742.2` |
| | BIRD With-Ev Mini-`500` Best / Gr | `6.20%` / `4.40%` | **`6.80%`** / `4.80%` | **`+0.60`** / `+0.40` | *(in full)* | — | — | — |
| | Spider 2.0-Lite (`135`) Best / Gr | `1.48%` (`2`) / `0.74%` (`1`) | `1.48%` (`2`) / `0.74%` (`1`) | `0.00` / `0.00` | `74.81%` | `66.67% → 62.22%` | `37.13 → 43.19` | `55.5 → 81.6` |
| **`M4_UltraBERT_150M_GRPO`** *(CV-B8)* | Spider 1.0 Full (`1,034`) Best / Gr | `50.00%` / `48.45%` | **`51.93%`** / `50.48%` | **`+1.93`** / `+2.03` | `42.26%` | `93.62% → 94.29%` | `40.14 → 39.85` | `240.5 → 234.3` |
| | Spider 1.0 Tier-1 (`583`) Best / Gr | `78.22%` / `76.33%` | **`80.62%`** / **`79.07%`**★ | **`+2.40`** / `+2.74` | *(in full)* | — | — | — |
| | Spider-Syn Full (`1,034`) Best / Gr | `41.01%` / `39.46%` | **`44.20%`** / `41.88%` | **`+3.19`** / `+2.42` | `41.88%` | `92.36% → 93.23%` | `40.04 → 40.08` | `243.6 → 239.8` |
| | Spider-Syn Tier-1 (`570`) Best / Gr | `62.11%` / `60.00%` | **`67.19%`** / **`64.56%`**★ | **`+5.08`** / `+4.56` | *(in full)* | — | — | — |
| | BIRD No-Ev Full (`1,534`) Best / Gr | `11.41%` / `10.82%` | **`17.28%`** / `16.56%` | **`+5.87`** / `+5.74` | `79.40%` | `81.42% → 83.38%` | `52.87 → 54.05` | `608.6 → 651.7` |
| | BIRD No-Ev Mini-`500` Best / Gr | `4.60%` / `4.20%` | **`11.00%`** / `10.20%` | **`+6.40`** / `+6.00` | *(in full)* | — | — | — |
| | BIRD With-Ev Full (`1,534`) Best / Gr | `11.21%` / `10.37%` | **`18.12%`** / `17.08%` | **`+6.91`** / `+6.71` | `86.70%` | `82.27% → 82.92%` | `55.91 → 57.05` | `650.5 → 671.8` |
| | BIRD With-Ev Mini-`500` Best / Gr | `5.80%` / `5.40%` | **`11.80%`** / `11.60%` | **`+6.00`** / `+6.20` | *(in full)* | — | — | — |
| | Spider 2.0-Lite (`135`) Best / Gr | `0.74%` (`1`) / `0.74%` (`1`) | **`1.48%`** (`2`) / **`1.48%`** (`2`) | **`+0.74`** / `+0.74` | `74.81%` | `50.37% → 52.59%` | `57.65 → 61.48` | `49.0 → 71.8` |

*(★ **Exact `0.00 pp` parity check:** Verified against [`016`](016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md) — `P3a_H9_GRPO` `76.84%` Best / `74.10%` Gr Spider Dev, `65.79%` Best / `60.00%` Gr Spider-Syn — and [`017`](017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) — `M4_UltraBERT_150M_GRPO` `80.62%` Best / `79.07%` Gr Spider Dev, `67.19%` Best / `64.56%` Gr Spider-Syn.)*

**BIRD Dev difficulty-slice shifts (`#019 VG OFF → #020 VG ON`, Full `n=1,534` Best):**
- **`P3a_H9_GRPO_19M`:**
  - `No-Ev`: Simple `16.40% → 21.51%` (`+5.11 pp`), Moderate `3.39% → 3.61%` (`+0.22 pp`), Challenging `4.33% → 5.63%` (`+1.30 pp`).
  - `With-Ev`: Simple `13.37% → 16.51%` (`+3.14 pp`), Moderate `3.39% → 4.06%` (`+0.67 pp`), Challenging `2.16% → 0.87%` (**`-1.29 pp`**, minor negative).
- **`M4_UltraBERT_150M_GRPO`:**
  - `No-Ev`: Simple `17.33% → 25.81%` (`+8.48 pp`), Moderate `4.51% → 7.00%` (`+2.49 pp`), Challenging `2.60% → 5.19%` (`+2.59 pp`).
  - `With-Ev`: Simple `16.40% → 26.51%` (`+10.11 pp`), Moderate `5.19% → 8.80%` (`+3.61 pp`), Challenging `3.46% → 4.76%` (`+1.30 pp`).

### 3.2 Updated Complete 6-Model Head-to-Head Matrix (Track A Value-Grounded vs. Track B `E9b`)

| Model (`Track`) | Params (`Real / Est. Q4 MB`) | Spider 1.0 Dev (`n=1,034` Full / `583` Tier-1) | Spider-Syn Dev (`n=1,034` Full / `570` Tier-1) | BIRD Dev With-Ev (`n=1,534` / Mini-`500`) | BIRD No-Ev (`n=1,534` Full / Mini-`500`) | Spider 2.0-Lite Local (`n=135`) | Exec Valid % (Sp / Syn / BIRD-Ev / S2) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H9_GRPO_19M`** *(A · `MBR+NE` · VG ON)* | `18.86M` (`21.39 MB` INT8) | `49.71%` / **`76.84%`** | `41.39%` / **`65.79%`** | `10.56%` *(`6.80%`)* | `13.95%` / `8.60%` | `1.48%` (`2/135`) | `95.26% / 95.26% / 89.11% / 62.22%` |
| **`M4_UltraBERT_150M_GRPO`** *(A · `CV-B8` · VG ON)* | `163.37M` (`103.54 MB` W4E4) | `51.93%` / **`80.62%`** | `44.20%` / **`67.19%`** | `18.12%` *(`11.80%`)* | **`17.28%`** / `11.00%` | `1.48%` (`2/135`) | `94.29% / 93.23% / 82.92% / 52.59%` |
| `Qwen3.5_0.8B_ZeroShot` *(B · `bs=16`)* | `853.0M` (`~455.5 MB` Q4) | `36.75%` / `46.83%` | `27.27%` / `34.39%` | `10.95%` *(`8.00%`)* | — / `4.60%` | `0.00%` (`0/135`) | `69.44% / 68.96% / 44.20% / 9.63%` |
| `LFM2.5_1.2B_ZeroShot` *(B · `bs=8`)* | `1,170.3M` (`~625.0 MB` Q4) | `31.62%` / `38.08%` | `24.37%` / `31.05%` | `6.26%` *(`5.00%`)* | — / `2.80%` | `0.00%` (`0/135`) | `59.96% / 55.51% / 29.92% / 12.59%` |
| `Qwen3.5_2B_ZeroShot` *(B · `bs=6`)* | `2,213.2M` (`~1,182.0 MB` Q4) | `54.84%` / `62.61%` | `43.33%` / `51.23%` | `24.77%` *(`19.60%`)* | — / `9.60%` | `0.00%` (`0/135`) | `82.69% / 82.50% / 59.84% / 21.48%` |
| **`Gemma4_E2B_ZeroShot`** *(B · `bs=4`)* | `5,104.3M` (`~2,726.0 MB` Q4) | **`70.02%`** / `74.10%` | **`56.58%`** / `57.89%` | **`40.16%`** *(`29.20%`)* | — / **`17.60%`** | **`2.22%`** (`3/135`) | `96.13% / 94.87% / 79.79% / 31.85%` |

*(Track A schema-pruning rates unchanged: `32.20%` on BIRD Dev, `71.11%` on Spider 2.0-Lite Local. Track B `bf16_size_mb` and latency metrics are unchanged from Entry [`019`](019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) §3.1–3.2.)*

### 3.3 Key Comparative & Mechanistic Findings

1. **Updated Leaderboard Positioning vs. `0.8B → 5.1B` 2026 Zero-Shot LLMs:**
   - **vs. `Qwen3.5-0.8B` (`853.0M`) & `LFM2.5-1.2B` (`1,170.3M`):** `103.54 MB` `M4_UltraBERT_150M_GRPO` now dominates both models on **every single suite and mode**, including BIRD Dev With-Ev (`18.12%` vs. `10.95%` / `6.26%`, **`+7.17 pp` / `+11.86 pp`**) and Mini-500 No-Ev (`11.00%` vs. `4.60%` / `2.80%`). `21.39 MB` `P3a_H9_GRPO_19M` beats `LFM2.5-1.2B` on every suite/mode and beats `Qwen3.5-0.8B` everywhere except BIRD With-Ev (`10.56%` vs. `10.95%`, `-0.39 pp`; Mini-500 `6.80%` vs. `8.00%`).
   - **vs. `2.21B` `Qwen3.5-2B` (`~1,182.0 MB` Q4, `13.5×` more params / `11.4×` larger than `UltraBERT` W4E4):** `M4_UltraBERT_150M_GRPO` **now surpasses `Qwen3.5-2B`** on **Full Spider-Syn (`44.20%` vs. `43.33%`, `+0.87 pp`)**, **BIRD Mini-500 No-Ev (`11.00%` vs. `9.60%`, `+1.40 pp`)**, **Tier-1 Spider 1.0 (`80.62%` vs. `62.61%`)**, **Tier-1 Spider-Syn (`67.19%` vs. `51.23%`)**, and **Spider 2.0-Lite (`1.48%` vs. `0.00%`)** — while trailing only on Full Spider (`51.93%` vs. `54.84%`) and BIRD With-Ev (`18.12%` vs. `24.77%`).
   - **vs. `5.10B` `Gemma 4 E2B` (`~2,726.0 MB` Q4, `270.6×` more params / `127.4×` larger than `P3a_H9`; `31.2×` / `26.3×` vs. `UltraBERT`):** Both Track A champions widen their **Tier-1** leads: `M4_UltraBERT_150M_GRPO` beats `Gemma 4 E2B` by **`+6.52 pp` on Tier-1 Spider 1.0 (`80.62%` vs. `74.10%`)** and **`+9.30 pp` on Tier-1 Spider-Syn (`67.19%` vs. `57.89%`)**; `P3a_H9_GRPO_19M` beats `Gemma 4 E2B` by **`+2.74 pp` (`76.84%`)** and **`+7.90 pp` (`65.79%`)**. Meanwhile, `Gemma 4 E2B` retains clear Track B leadership on **Full Spider 1.0 (`70.02%`)**, **Full Spider-Syn (`56.58%`)**, **BIRD With-Ev (`40.16%`; `1.66×` lift on matched Mini-500)**, and **Spider 2.0-Lite (`2.22%`, `3/135`)**.
2. **Capacity × Value-Grounding Synergy (`UltraBERT-150M` Gained `1.8×–5.8×` More Than `P3a_H9-19M`):**
   - Ratio of `M4_UltraBERT_150M_GRPO` gain to `P3a_H9_GRPO_19M` gain under identical `vg_cell_hit_pct`: **`1.82×`** Spider Full (`+1.93` vs. `+1.06`), **`2.00×`** Spider Tier-1 (`+2.40` vs. `+1.20`), **`5.50×`** Syn Full (`+3.19` vs. `+0.58`), **`5.77×`** Syn Tier-1 (`+5.08` vs. `+0.88`), **`1.88×`** BIRD No-Ev Full (`+5.87` vs. `+3.13`), and **`3.93×`** BIRD With-Ev Full (`+6.91` vs. `+1.76`).
   - **Flipped BIRD `evidence` interaction:** Under live value grounding (`vg_hit` jumped from `79.40%` → `86.70%` when `evidence` text added matchable entity strings!), **`M4_UltraBERT_150M_GRPO` flipped from `-0.20 pp` (`#019`: `11.41% → 11.21%`) to `+0.84 pp` (`#020`: `17.28% → 18.12%`; Mini-500 `+0.80 pp` / `1.07×`)**. By contrast, `18.86M` `P3a_H9_GRPO_19M` still **dropped `-3.39 pp` (`13.95% → 10.56%`; Mini-500 `-1.80 pp` / `0.79×`)** when noisy `evidence` formulas were appended into `q_toks` capped at `96` tokens — widening from `#019`'s `-2.02 pp` drop. The 24-layer `H=768` encoder absorbs longer cell-annotated sequences and RAT edges `16–17` over messy BIRD schemas without losing core column-linking fidelity, whereas the 12-layer `H=256` encoder is easily distracted by untrained free-form `evidence` arithmetic text.
3. **Spider 2.0-Lite Local (`n=135`) Unchanged Ceiling:** Even with `74.81%` cell-value hits, Track A peaked at **`1.48%` (`2/135`)** for both models (`UltraBERT` doubled `1 → 2/135`; `P3a_H9` unchanged at `2/135`). Single-shot models from `18.86M → 5,104.3M` all remain in `0.00%–2.22%` (`0–3/135`).

---

## 4. Discussion & Limitations

1. **Negative / Nuance Observations:**
   - `P3a_H9_GRPO_19M` loses `-3.39 pp` on BIRD Full (`-1.29 pp` on `challenging` when `VG ON` + `evidence` enabled) and trails `Qwen3.5-0.8B` by `-0.39 pp` on BIRD With-Ev Full `1,534` (`10.56%` vs. `10.95%`). Never append raw free-form BIRD `evidence` to `P3a_H9_GRPO_19M` unless fine-tuned on it.
   - On Spider 2.0-Lite Local, `P3a_H9_GRPO_19M`'s `exec_valid_pct` dipped `-4.45 pp` (`66.67% → 62.22%`) with live value grounding active (likely from extra literal-snapping / cell-token length pressure on pruned wide schemas), though accuracy stayed flat (`2/135`).
2. **Large-DB Scan Cap (`>50 MB`):** `value_grounding.py:159-164` uses an inner `LIMIT 25000` subquery for SQLite files over `50 MB` (affecting huge BIRD/Spider 2.0 DBs like `570.1 MB` `european_football_2.sqlite`), so rare cell values past row `25,000` may be missed — meaning even `86.70%` / `74.81%` hit rates are slightly conservative.
3. **Cross-Track Measurement Differences (Carried Over from `#019`):** Track A reports unbatched PyTorch CUDA Greedy `p50` ms (`28.6–61.5 ms`, distinct from its `17.3 ms` / `99.9 ms` pure-CPU ONNX latency), whereas Track B reports batched amortized GPU `p50` ms (`bs=4–16`, `long_bs=2–4`). Track B capped BIRD inputs at `2,048` tokens / Spider 2.0 at `2,560` tokens and ran `without_evidence` on `Mini-Dev 500` only; Track A capped `q_toks` at `96` tokens on BIRD/Spider 2.0.
4. **Updated Portal Artifacts:** [`13_e9b_four_suite_benchmark.png`](../results/charts/13_e9b_four_suite_benchmark.png), [`research.json`](../research.json), [`v2/REPORT.md`](../v2/REPORT.md), [`EXPERIMENTS.md`](../EXPERIMENTS.md), and [`README.md`](../README.md) are all refreshed to match this Phase 8b value-grounded snapshot.

---

## 5. Next Steps / Open Questions

1. **Decision Gate — Track B Ceiling (`E9a` vs. Ungated `Gemma 4 E2B` Fine-Tuning):**
   - **Option A (`E9a` — `T5Gemma 2` `270M-270M`):** Once gated Hugging Face access and `hf auth login` are configured, run SFT + Execution-Verified GRPO (`RLVR`) across the exact same 4 standing suites to test whether a `~200–350 MB` encoder-decoder breaks **`85%+` Full Spider** and **`50%+` BIRD Dev**.
   - **Option B (Ungated `google/gemma-4-E2B-it` / `Qwen3.5-2B` QLoRA + RLVR):** Zero-shot `Gemma 4 E2B` already starts at **`70.02%` Full Spider** and **`40.16%` BIRD Dev With-Ev** with zero gated auth required; QLoRA + SQLite-execution-verified GRPO on our leak-free Spider + BIRD + Gretel training corpus (excluding all dev/eval DBs and Spider 2.0) offers the fastest immediate path toward **`85%+` Full Spider** and **`55–65%+` BIRD Dev**.
2. **Optional Track A Polish (`E8a` / `E8c`):** Keep `E8a` (soft-logit KD `UltraBERT → 21.39 MB P3a_H9`) and `E8c` (zero-byte synonym-paraphrase augmentation to narrow the `-13.4 pp` Spider-Syn gap at `0 MB` overhead) queued for `<25 MB` browser/edge improvements.
3. **Spider 2.0-Lite Track (Future):** Multi-turn execution-feedback agent loop (error-trace repair + schema browsing + CTE decomposition) rather than single-shot decoding.
4. **Portal Index Verification:** Stage updated Chart 13 and run `python3 .github/build-index.py > /tmp/index.json` from the repo root after committing Phase 8b.
