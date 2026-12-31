# Journal Entry #014 — Final One-Shot Sealed-Test Capstone Evaluation (`0M` → `26.4B`) & Research Report

| Field | Value |
| --- | --- |
| **Entry ID** | `014` |
| **Date** | `2026-12-30` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 4 — Final Sealed-Test Capstone & Report |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed (One-Shot Capstone Unsealed)** — `data/synthetic_v2/test_sealed.jsonl` (`306` rows: `252` executable + `54` abstain across 3 strictly unseen domains `agriculture`, `conference`, `sports_league`) was unsealed **once** across all **17 models** (`0M` → `26.4B`) with zero post-hoc tuning. **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** (`21.39 MB`, `12.66 ms` p50 CPU) achieved **`70.59%` overall** (`[65.36, 75.49]`), **`66.67%` exec** (`[61.11, 72.62]`, **`98.8%`** of `26.4B` `Inkling-2-Mini`'s `67.46%`), **`88.89%` abstain**, and **`38.10%` unseen `H3`** (`5.33×` over `P3a_H6`'s `7.14%`), vs. **`Inkling_2_Mini_26.4B`** (`16.45 GiB`, `10,764.24 ms` p50 GB10) at **`73.20%` overall** (`[68.30, 78.10]`), **`67.46%` exec** (`[61.51, 73.41]`), **`100.0%` abstain**, and **`61.90%` unseen `H3`** (`~787×` smaller, **`~850×`** faster on sealed test). Capstone synthesis published in [`v2/REPORT.md`](../v2/REPORT.md) and Chart 9 rendered in [`09_sealed_test_capstone.png`](../results/charts/09_sealed_test_capstone.png). |
| **Git baseline & prior entries** | All work through Entry [`013`](013-phase4-h7-compiler-v11-compositional-h3-breakthrough.md) pushed to `origin/main` as commit `8f8688b` **prior to unsealing** `test_sealed.jsonl` · Prior entries: [`001`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md)–[`013`](013-phase4-h7-compiler-v11-compositional-h3-breakthrough.md) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Code artifacts created / modified** | [`../scripts/eval_sealed_test_capstone.py`](../scripts/eval_sealed_test_capstone.py) · [`../scripts/generate_charts.py`](../scripts/generate_charts.py) (`chart_08_sealed_test_capstone`) |
| **Data, report & visual artifacts** | [`../v2/REPORT.md`](../v2/REPORT.md) · [`../data/results/sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json) (`110,510` B) · [`../data/results/sealed_test_capstone_inkling.json`](../data/results/sealed_test_capstone_inkling.json) (`6,909` B) · [`../data/results/inkling_sealed_test_preds.jsonl`](../data/results/inkling_sealed_test_preds.jsonl) (`74,227` B) · [`../results/charts/09_sealed_test_capstone.png`](../results/charts/09_sealed_test_capstone.png) (`577,789` B / `564.2 KB`) · [`../data/synthetic_v2/test_sealed.jsonl`](../data/synthetic_v2/test_sealed.jsonl) (`298,863` B, immutable since `2026-12-26`) |

---

## Abstract

After committing all model weights, Compiler v1.1 code, ONNX INT8 bundles, and Phase 4 (`H7`) results through Entry [`013`](013-phase4-h7-compiler-v11-compositional-h3-breakthrough.md) to `origin/main` (`8f8688b`), we executed a **strictly one-shot, zero-tuning capstone evaluation** on the previously untouched `data/synthetic_v2/test_sealed.jsonl` (`306` rows across 3 unseen domains: `agriculture`, `conference`, `sports_league`). All **17 models** spanning `0M` heuristics to `26.4B` `Inkling-2-Mini` — including PyTorch FP32 checkpoints and self-contained pure-CPU ONNX INT8 bundles (`10.56 MB`, `14.95 MB`, `21.39 MB`) — were graded by 3-fixture SQLite execution equivalence with `2,000`-resample 95% bootstrap confidence intervals. The final **`21.39 MB` pure-CPU specialist `P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** reached **`70.59%` overall / `66.67%` exec** in **`12.66 ms` p50** (`98.8%` of `26.4B` `Inkling-2-Mini`'s `67.46%` exec at `~787×` smaller size and `~850×` lower latency), beating the `26.4B` LLM on seen skeletons (`72.38%` vs `68.57%`), conversational phrasing (`85.71%` vs `73.81%`), and terse synonyms (`33.33%` vs `32.14%`), while confirming that `26.4B` scale still dominates formal SQL-like phrasing (`96.43%` vs `80.95%`) and unseen compositional `H3` skeletons (`61.90%` vs `38.10%`). All findings across v1 → v2 → `H6` → Size Frontier → Official Spider SQLite EX → WebAssembly Demo → `H7` → Sealed Test are synthesized in [`v2/REPORT.md`](../v2/REPORT.md) and visualized in [`09_sealed_test_capstone.png`](../results/charts/09_sealed_test_capstone.png).

---

## 1. Research Context & Hypotheses

Every model design, distillation run, pruning ablation, compiler upgrade, and abstention threshold (`τ = 0.85` for `H7` models) was frozen and pushed in commit `8f8688b` **before** reading or evaluating `data/synthetic_v2/test_sealed.jsonl` (file modification timestamp preserved from `2026-12-26`). This one-shot unsealing eliminates test-set leakage, checkpoint peeking, and threshold overfitting, providing the project's definitive unbiased verdict on every hypothesis from v1 through Phase 4 (`H7`):

| Hypothesis | Question Targeted | Sealed-Test & Cross-Benchmark Verdict |
| --- | --- | --- |
| **`H1-v2`** | Pointer-IR + FK Steiner-tree compiler + EBNF grammar mask outperforms Direct-SQL below `30M` on unseen schemas. | **Strongly Confirmed:** `P1_DirectSQL_28M_Scratch` collapses to **`0.00%`** exec (`8.82%` overall), whereas `P2_PointerIR_29M_Scratch` reaches **`38.49%`** exec (`42.48%` overall) and `5.23M` `S1_Scratch_5M_KD` reaches **`50.40%`** exec (`55.56%` overall). |
| **`H2`** | RAT-SQL relation bias prevents unseen-schema collapse; dynamic INT8 is lossless while INT4 cliffs. | **Confirmed (Nuanced):** ONNX dynamic INT8 preserves or slightly beats FP32 on `test_sealed.jsonl` (`P3a_H7`: `+0.66 pp` overall / `+0.80 pp` exec; `S2`: `-0.33 pp` / `0.00 pp`; `P3a_H6`: `-0.33 pp` / `-0.40 pp`; `S4_H7`: `-0.98 pp` / `-1.19 pp`), while prior INT4 cliffs (Entry [`005`](005-p3a-diagnostics-quantization-and-onnx-cpu.md)) and `Step 1A` negative ablation (Entry [`006`](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md)) remain documented. |
| **`H3`** | Held-out compositional SQL skeletons (`S07_groupby_top_k`, `S10_join3_multihop`) generalize without explicit compositional support. | **Falsified (Pre-`H7`) → Partially Rescued (`H7`):** Pre-`H7` neural models scored `0.00%–14.29%` on sealed `H3` (`n=42`). Adding `770` distinct training primitives (`C01–C07`) raised `P3a_H7` INT8 **`7.14% → 38.10%` (`5.33×`, `+30.95 pp`)** and `S4_H7` INT8 to `21.43%` (PT `23.81%`), though `26.4B` `Inkling-2-Mini` still leads at **`61.90%`**. |
| **`H5`** | Below `30M`, pretrained lexical encoders (`ELECTRA-small` / `MiniLM`) substantially beat from-scratch models on unseen domains and paraphrases. | **Strongly Confirmed:** `P3a_Before_19M_ELECTRA` beats `P2_PointerIR_29M_Scratch` by **`+22.88 pp`** overall (`65.36%` vs `42.48%`) and **`+35.71 pp`** on `style_B_conversational` (`77.38%` vs `41.67%`). Even 2L-pruned `S2_PrunedEL_9M_KD` (`9.12M`) beats `5.23M` from-scratch `S1` by **`+16.34 pp`** overall and **`+33.33 pp`** on `style_C_synonym`. |
| **`H6`** | Distilling `5,197` verified `Inkling-2-Mini` teacher paraphrases shifts the tiny frontier more than parameter scaling alone. | **Strongly Confirmed:** On fixed `18.86M` (`21.39 MB` INT8), `H6` jumped `style_C_synonym` exec from **`23.81%` → `42.86%` (`+19.05 pp`)** and eliminated all `16` false abstentions (`fa: 16 → 0`), while `13.07M` `S4` outperformed `34.76M` `P3b_MiniLM` overall (`70.59%` vs `66.99%`). |
| **`H7`** | Co-optimizing Compiler v1.1 (`VIA @T*` + `COLLATE NOCASE`), `770` `C01–C07` primitives, and `750` balanced abstention negatives breaks Phase 3 ceilings simultaneously. | **Confirmed w/ Documented Terse-Prompt Trade-Off:** Sealed `H3` jumped `7.14% → 38.10%` (`5.33×`), `P3a_H7` INT8 reached `70.59%` overall / `66.67%` exec / `88.89%` abstain alongside `65.35%` full Spider SQLite EX (`83.8%` of `26.4B` on paired-150). Trade-off: `22–28` false abstentions on terse `style_C_synonym` prompts (mirroring `Inkling`'s own `19` false abstentions, all on `style_C_synonym`). |

---

## 2. Methodology & Artifacts

### 2.1 Sealed Test Dataset Composition (`data/synthetic_v2/test_sealed.jsonl`, `n = 306`)
Directly verified from disk:
- **Total rows:** `306` (`252` executable + `54` abstain: `27` `ABSTAIN_OOS`, `27` `ABSTAIN_AMBIG`).
- **Strictly unseen domains:** `agriculture` (`105`), `conference` (`102`), `sports_league` (`99`).
- **Topologies:** `star_4` (`108`: `90` exec + `18` abs), `chain_4` (`72`: `60` exec + `12` abs), `chain_3` (`66`: `54` exec + `12` abs), `pair_2` (`60`: `48` exec + `12` abs).
- **Paraphrase styles:** `style_A_formal` (`102`: `84` exec + `18` abs), `style_B_conversational` (`102`: `84` exec + `18` abs), `style_C_synonym` (`102`: `84` exec + `18` abs).
- **Skeleton distribution:**
  - *Seen skeletons (`n = 264`: `210` exec + `54` abstain):* `S01_simple_distinct` (`27`), `S02_single_filter_eq` (`27`), `S03_multi_filter_and` (`27`), `S04_like_and_bool` (`27`), `S05_global_agg_notnull` (`27`), `S06_groupby_sum` (`27`), `S08_join1_filter` (`27`), `S09_join_groupby_agg` (`21`), `S11_abstain_oos` (`27`), `S12_abstain_ambig` (`27`).
  - *Held-out unseen `H3` skeletons (`n = 42`, all exec):* `S07_groupby_top_k` (`27`), `S10_join3_multihop` (`15`).

### 2.2 Evaluation Harness, Statistical Method & Runtimes ([`eval_sealed_test_capstone.py`](../scripts/eval_sealed_test_capstone.py))
- **Grading:** Strict 3-fixture SQLite execution equivalence via `grade_query_suite` (with `require_order=row["requires_order"]`), plus read-only SQL validation via `validate_readonly_sql_policy` for Direct-SQL (`P1`) and `Inkling-2-Mini`. Abstain rows pass iff `compile_ok and pred_abstained`.
- **Bootstrap confidence intervals:** Percentile 95% CIs computed with **`B = 2,000` resamples, `seed = 42`** (`bootstrap_ci95` in [`eval_sealed_test_capstone.py`](../scripts/eval_sealed_test_capstone.py#L61-L73)).
- **Decoding thresholds:** Pre-`H7` Pointer-IR models used `tau = None` (argmax); `H7` models (`S4_H7_13M_KD_tau085`, `P3a_H7_19M_tau085`, `S4_H7_13M_ONNX_INT8_CPU_15.0MB`, `P3a_H7_19M_ONNX_INT8_CPU_21.4MB`) used the frozen demo default **`tau = 0.85`**.
- **Local runtime (`--mode local`, `16` models):** RTX 4090 GPU for PyTorch FP32 checkpoints (`P1`, `P2`, `P3a*`, `P3b`, `S1–S4`, `S4_H7`, `P3a_H7`) and pure-CPU `onnxruntime` (`intra_op_threads = 4`, offline `HF_HUB_OFFLINE = 1`) for the 4 quantized INT8 bundles (`onnx_s2_9m`, `onnx_s4_h7`, `onnx_p3a_h6`, `onnx_p3a_h7`), plus CPU Python for `P0_Heuristic_0M`.
- **Teacher LLM runtime (`--mode inkling`, `1` model):** GX10 serving endpoint `http://100.82.97.34:8001/v1`, model alias `inkling-2-mini-thinkingless` (`26.4B`, NVFP4 `16.45 GiB` / `16,845 MB`), `--concurrency 4`, wall-clock **`16m 23s`** across `306` uncached queries (`SYNTH_SYSTEM_PROMPT`). Raw SQL outputs cached in [`inkling_sealed_test_preds.jsonl`](../data/results/inkling_sealed_test_preds.jsonl), summarized in [`sealed_test_capstone_inkling.json`](../data/results/sealed_test_capstone_inkling.json), and merged into [`sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json) (all `17` models).
- **Chart generation:** Added `chart_08_sealed_test_capstone` to [`generate_charts.py`](../scripts/generate_charts.py#L967-L1137), outputting [`results/charts/09_sealed_test_capstone.png`](../results/charts/09_sealed_test_capstone.png) (`577,789` bytes / `564.2 KB`, `300 DPI`). Capstone prose consolidated in [`v2/REPORT.md`](../v2/REPORT.md).

---

## 3. Verification & Results

### 3.1 Exact Commands Run
```powershell
# Local sealed-test run (16 models: P0, P1, P2, P3b, P3a*, S1-S4, H7 PT & 4 ONNX INT8 CPU bundles)
.venv\Scripts\python.exe -u scripts\eval_sealed_test_capstone.py --mode local

# GX10 Inkling-2-Mini 26.4B sealed-test run (306 queries, concurrency=4, 16m23s)
.venv\Scripts\python.exe -u scripts\eval_sealed_test_capstone.py --mode inkling --base-url http://100.82.97.34:8001 --model inkling-2-mini-thinkingless --concurrency 4 --out data/results/sealed_test_capstone_inkling.json

# Merged sealed_test_capstone_inkling.json into sealed_test_capstone_results.json (17 models total)
# Regenerated all 8 publication charts including 09_sealed_test_capstone.png (564.2 KB)
.venv\Scripts\python.exe scripts\generate_charts.py
```
*(Per-model metrics below are extracted verbatim from [`sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json) and [`inkling_sealed_test_preds.jsonl`](../data/results/inkling_sealed_test_preds.jsonl); `16m23s` runtime reflects session execution log.)*

### 3.2 Complete 17-Model Sealed-Test Results Table (`test_sealed.jsonl`, `n = 306`, `B = 2,000` 95% CIs)

| Model | Runtime / Format | Overall (`n=306`) [95% CI] | Exec (`n=252`) [95% CI] | Abstain (`n=54`) | FA / FC | Compile OK | `p50` / `p95` (ms) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P0_Heuristic_0M` | CPU rules (`0M`) | `44.44%` (`136/306`) `[38.89, 50.00]` | `32.54%` (`82/252`) `[26.98, 38.10]` | `100.00%` (`54/54`) | `0 / 0` | `100.00%` | `0.31` / `0.43` |
| `P1_DirectSQL_28M_Scratch` | GPU FP32 (`28M`) | `8.82%` (`27/306`) `[5.88, 12.09]` | **`0.00%`** (`0/252`) `[0.00, 0.00]` | `50.00%` (`27/54`) | `0 / 27` | `100.00%` | `100.61` / `189.18` |
| `P2_PointerIR_29M_Scratch` | GPU FP32 (`29.2M`) | `42.48%` (`130/306`) `[36.93, 48.37]` | `38.49%` (`97/252`) `[32.54, 44.44]` | `61.11%` (`33/54`) | `0 / 21` | `81.70%` | `34.66` / `51.79` |
| `S1_Scratch_5M_KD` | GPU FP32 (`5.23M`) | `55.56%` (`170/306`) `[50.00, 61.11]` | `50.40%` (`127/252`) `[44.44, 56.35]` | `79.63%` (`43/54`) | `0 / 11` | `96.41%` | `26.31` / `47.86` |
| `S2_PrunedEL_9M_KD` | GPU FP32 (`9.12M`) | **`71.90%`** (`220/306`) `[66.67, 77.12]` | **`68.25%`** (`172/252`) `[62.30, 73.81]` | `88.89%` (`48/54`) | `2 / 6` | `100.00%` | `26.27` / `41.08` |
| **`S2_9M_ONNX_INT8_CPU_10.6MB`** | **CPU INT8 (`10.56 MB`)** | **`71.57%`** (`219/306`) `[66.34, 76.80]` | **`68.25%`** (`172/252`) `[62.30, 73.81]` | `87.04%` (`47/54`) | `3 / 7` | `100.00%` | **`6.42`** / `11.49` |
| `S3_PrunedEL_11M_KD` | GPU FP32 (`10.70M`) | `69.93%` (`214/306`) `[64.38, 75.16]` | `63.49%` (`160/252`) `[57.54, 69.44]` | `100.00%` (`54/54`) | `5 / 0` | `99.35%` | `27.87` / `44.33` |
| `S4_PrunedEL_13M_KD` | GPU FP32 (`13.07M`) | `70.59%` (`216/306`) `[65.03, 75.49]` | `64.68%` (`163/252`) `[59.13, 70.63]` | `98.15%` (`53/54`) | `2 / 1` | `100.00%` | `29.47` / `45.45` |
| `S4_H7_13M_KD_tau085` | GPU FP32 (`13.07M`, `τ=0.85`) | `65.36%` (`200/306`) `[59.80, 70.59]` | `57.94%` (`146/252`) `[51.98, 63.89]` | `100.00%` (`54/54`) | `24 / 0` | `100.00%` | `25.91` / `44.58` |
| **`S4_H7_13M_ONNX_INT8_CPU_15.0MB`** | **CPU INT8 (`14.95 MB`, `τ=0.85`)** | `64.38%` (`197/306`) `[58.82, 69.61]` | `56.75%` (`143/252`) `[50.40, 62.70]` | **`100.00%`** (`54/54`) | `24 / 0` | `100.00%` | **`8.07`** / `14.61` |
| `P3a_Before_19M_ELECTRA` | GPU FP32 (`18.86M`) | `65.36%` (`200/306`) `[59.80, 70.92]` | `61.11%` (`154/252`) `[55.16, 67.06]` | `85.19%` (`46/54`) | `16 / 8` | `99.67%` | `27.89` / `45.98` |
| `P3a_H6_19M_InklingDistill` | GPU FP32 (`18.86M`) | `66.34%` (`203/306`) `[61.11, 71.90]` | `62.70%` (`158/252`) `[56.75, 68.25]` | `83.33%` (`45/54`) | `0 / 9` | `97.39%` | `29.13` / `47.02` |
| `P3a_H6_19M_ONNX_INT8_CPU_21.4MB` | CPU INT8 (`21.39 MB`) | `66.01%` (`202/306`) `[60.46, 71.24]` | `62.30%` (`157/252`) `[56.35, 68.25]` | `83.33%` (`45/54`) | `0 / 9` | `97.39%` | `12.38` / `22.96` |
| `P3a_H7_19M_tau085` | GPU FP32 (`18.86M`, `τ=0.85`) | `69.93%` (`214/306`) `[64.71, 75.16]` | `65.87%` (`166/252`) `[60.32, 71.43]` | `88.89%` (`48/54`) | `22 / 6` | `99.02%` | `35.51` / `60.64` |
| **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** | **CPU INT8 (`21.39 MB`, `τ=0.85`)** | **`70.59%`** (`216/306`) `[65.36, 75.49]` | **`66.67%`** (`168/252`) `[61.11, 72.62]` | `88.89%` (`48/54`) | `28 / 6` | `99.02%` | **`12.66`** / `21.42` |
| `P3b_PointerIR_35M_MiniLM` | GPU FP32 (`34.76M`) | `66.99%` (`205/306`) `[61.44, 72.22]` | `66.67%` (`168/252`) `[60.71, 72.22]` | `68.52%` (`37/54`) | `0 / 17` | `98.37%` | `30.95` / `47.30` |
| **`Inkling_2_Mini_26.4B`** | **GX10 NVFP4 (`16.45 GiB`)** | **`73.20%`** (`224/306`) `[68.30, 78.10]` | **`67.46%`** (`170/252`) `[61.51, 73.41]` | **`100.00%`** (`54/54`) | `19 / 0` | `99.67%` | `10,764.24` / `26,419.79` |

*(Note: `Inkling_2_Mini_26.4B` recorded `api_errors = 1` out of `306`: `sports_league__star_4__v0__r0__S04_like_and_bool__style_C_synonym` returned `error: "empty_content"` after `39,945.48 ms`.)*

### 3.3 Breakdown by Skeleton Bucket (`seen_skeletons` vs `unseen_skeletons_h3`) and Paraphrase Style (`A`/`B`/`C`)

| Model | Seen Skel Exec (`n=210`) [95% CI] | Unseen `H3` Exec (`n=42`) [95% CI] | Formal `A` Exec (`n=84`) / Abs (`n=18`) | Conv `B` Exec (`n=84`) / Abs (`n=18`) | Synonym `C` Exec (`n=84`) / Abs (`n=18`) / `fa_C` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `P0_Heuristic_0M` | `33.81%` (`71/210`) `[27.62, 40.00]` | `26.19%` (`11/42`) `[14.29, 40.48]` | `54.76%` / `100.0%` | `34.52%` / `100.0%` | `8.33%` / `100.0%` / `0` |
| `P1_DirectSQL_28M_Scratch` | `0.00%` (`0/210`) `[0.00, 0.00]` | `0.00%` (`0/42`) `[0.00, 0.00]` | `0.00%` / `100.0%` | `0.00%` / `50.00%` | `0.00%` / `0.00%` / `0` |
| `P2_PointerIR_29M_Scratch` | `46.19%` (`97/210`) `[39.52, 52.86]` | `0.00%` (`0/42`) `[0.00, 0.00]` | `66.67%` / `100.0%` | `41.67%` / `83.33%` | `7.14%` / `0.00%` / `0` |
| `S1_Scratch_5M_KD` | `58.57%` (`123/210`) `[51.90, 65.71]` | `9.52%` (`4/42`) `[2.38, 19.05]` | `77.38%` / `100.0%` | `58.33%` / `100.0%` | `15.48%` / `38.89%` / `0` |
| `S2_PrunedEL_9M_KD` | `80.48%` (`169/210`) `[75.24, 85.71]` | `7.14%` (`3/42`) `[0.00, 16.67]` | `78.57%` / `100.0%` | `77.38%` / `100.0%` | `48.81%` / `66.67%` / `2` |
| **`S2_9M_ONNX_INT8_CPU_10.6MB`** | **`80.48%`** (`169/210`) `[75.24, 85.71]` | `7.14%` (`3/42`) `[0.00, 16.67]` | `77.38%` / `100.0%` | `78.57%` / `100.0%` | **`48.81%`** / `61.11%` / `3` |
| `S3_PrunedEL_11M_KD` | `73.33%` (`154/210`) `[67.14, 79.05]` | `14.29%` (`6/42`) `[4.76, 26.19]` | `78.57%` / `100.0%` | `69.05%` / `100.0%` | `42.86%` / `100.0%` / `5` |
| `S4_PrunedEL_13M_KD` | `75.24%` (`158/210`) `[69.52, 80.95]` | `11.90%` (`5/42`) `[2.38, 21.43]` | `83.33%` / `100.0%` | `67.86%` / `100.0%` | `42.86%` / `94.44%` / `2` |
| `S4_H7_13M_KD_tau085` | `64.76%` (`136/210`) `[58.10, 70.95]` | `23.81%` (`10/42`) `[11.90, 38.10]` | `76.19%` / `100.0%` | `70.24%` / `100.0%` | `27.38%` / `100.0%` / `24` |
| `S4_H7_13M_ONNX_INT8_CPU_15.0MB` | `63.81%` (`134/210`) `[57.14, 70.00]` | `21.43%` (`9/42`) `[9.52, 33.33]` | `75.00%` / `100.0%` | `69.05%` / `100.0%` | `26.19%` / `100.0%` / `24` |
| `P3a_Before_19M_ELECTRA` | `70.95%` (`149/210`) `[65.24, 76.67]` | `11.90%` (`5/42`) `[2.38, 23.81]` | `82.14%` / `100.0%` | `77.38%` / `100.0%` | `23.81%` / `55.56%` / `16` |
| `P3a_H6_19M_InklingDistill` | `73.33%` (`154/210`) `[67.14, 79.05]` | `9.52%` (`4/42`) `[2.38, 19.05]` | `77.38%` / `100.0%` | `69.05%` / `100.0%` | `41.67%` / `50.00%` / `0` |
| `P3a_H6_19M_ONNX_INT8_CPU_21.4MB` | `73.33%` (`154/210`) `[67.14, 79.05]` | `7.14%` (`3/42`) `[0.00, 16.67]` | `76.19%` / `100.0%` | `67.86%` / `100.0%` | `42.86%` / `50.00%` / `0` |
| `P3a_H7_19M_tau085` | `71.43%` (`150/210`) `[65.24, 77.14]` | `38.10%` (`16/42`) `[23.81, 52.38]` | `79.76%` / `100.0%` | `85.71%` / `100.0%` | `32.14%` / `66.67%` / `22` |
| **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** | **`72.38%`** (`152/210`) `[66.19, 78.10]` | **`38.10%`** (`16/42`) `[23.81, 52.38]` | `80.95%` / `100.0%` | **`85.71%`** / `100.0%` | `33.33%` / `66.67%` / `28` |
| `P3b_PointerIR_35M_MiniLM` | `77.14%` (`162/210`) `[71.90, 82.86]` | `14.29%` (`6/42`) `[4.76, 26.19]` | `82.14%` / `100.0%` | `77.38%` / `100.0%` | `40.48%` / `5.56%` / `0` |
| **`Inkling_2_Mini_26.4B`** | `68.57%` (`144/210`) `[62.38, 74.76]` | **`61.90%`** (`26/42`) `[47.62, 76.19]` | **`96.43%`** / `100.0%` | `73.81%` / `100.0%` | `32.14%` / `100.0%` / `19` |

*(Across **all 17 models**, `false_abstain` on `style_A_formal` and `style_B_conversational` was strictly **`0`**. Every single false abstention occurred exclusively inside `style_C_synonym`.)*

### 3.4 Schema Topology Breakdown (`exec_acc_pct`, `n = 252`)

| Model | `pair_2` (`n=48`) | `chain_3` (`n=54`) | `chain_4` (`n=60`) | `star_4` (`n=90`) |
| --- | :---: | :---: | :---: | :---: |
| `P0_Heuristic_0M` | `29.17%` (`14/48`) | `40.74%` (`22/54`) | `21.67%` (`13/60`) | `36.67%` (`33/90`) |
| `P1_DirectSQL_28M_Scratch` | `0.00%` (`0/48`) | `0.00%` (`0/54`) | `0.00%` (`0/60`) | `0.00%` (`0/90`) |
| `P2_PointerIR_29M_Scratch` | `37.50%` (`18/48`) | `44.44%` (`24/54`) | `35.00%` (`21/60`) | `37.78%` (`34/90`) |
| `S1_Scratch_5M_KD` | `68.75%` (`33/48`) | `50.00%` (`27/54`) | `43.33%` (`26/60`) | `45.56%` (`41/90`) |
| `S2_PrunedEL_9M_KD` | `66.67%` (`32/48`) | **`75.93%`** (`41/54`) | `66.67%` (`40/60`) | `65.56%` (`59/90`) |
| `S2_9M_ONNX_INT8_CPU_10.6MB` | `68.75%` (`33/48`) | `74.07%` (`40/54`) | `66.67%` (`40/60`) | `65.56%` (`59/90`) |
| `S3_PrunedEL_11M_KD` | `66.67%` (`32/48`) | `66.67%` (`36/54`) | `58.33%` (`35/60`) | `63.33%` (`57/90`) |
| `S4_PrunedEL_13M_KD` | `70.83%` (`34/48`) | `66.67%` (`36/54`) | `60.00%` (`36/60`) | `63.33%` (`57/90`) |
| `S4_H7_13M_KD_tau085` | `60.42%` (`29/48`) | `62.96%` (`34/54`) | `50.00%` (`30/60`) | `58.89%` (`53/90`) |
| `S4_H7_13M_ONNX_INT8_CPU_15.0MB` | `60.42%` (`29/48`) | `62.96%` (`34/54`) | `48.33%` (`29/60`) | `56.67%` (`51/90`) |
| `P3a_Before_19M_ELECTRA` | `66.67%` (`32/48`) | `64.81%` (`35/54`) | `53.33%` (`32/60`) | `61.11%` (`55/90`) |
| `P3a_H6_19M_InklingDistill` | `68.75%` (`33/48`) | `72.22%` (`39/54`) | `53.33%` (`32/60`) | `60.00%` (`54/90`) |
| `P3a_H6_19M_ONNX_INT8_CPU_21.4MB` | `64.58%` (`31/48`) | `70.37%` (`38/54`) | `56.67%` (`34/60`) | `60.00%` (`54/90`) |
| `P3a_H7_19M_tau085` | `77.08%` (`37/48`) | `70.37%` (`38/54`) | `55.00%` (`33/60`) | `64.44%` (`58/90`) |
| **`P3a_H7_19M_ONNX_INT8_CPU_21.4MB`** | **`79.17%`** (`38/48`) | `70.37%` (`38/54`) | `58.33%` (`35/60`) | `63.33%` (`57/90`) |
| `P3b_PointerIR_35M_MiniLM` | `70.83%` (`34/48`) | `70.37%` (`38/54`) | `60.00%` (`36/60`) | `66.67%` (`60/90`) |
| **`Inkling_2_Mini_26.4B`** | `56.25%` (`27/48`) | `66.67%` (`36/54`) | **`71.67%`** (`43/60`) | **`71.11%`** (`64/90`) |

### 3.5 Headline Comparisons & Visual Verification
- **Direct-SQL collapse vs. tiny Pointer-IR:** `P1_DirectSQL_28M_Scratch` scores **`0.00%` exec (`0/252`)** across every style, skeleton, and topology. Meanwhile, **`S1_Scratch_5M_KD` (`5.23M`)** scores **`55.56%` overall / `50.40%` exec**, beating `29.2M` `P2_PointerIR_29M_Scratch` by **`+13.08 pp` overall / `+11.91 pp` exec** (`+11.9 pp` vs `+13.1 pp` on overall!).
- **`P3a_H7` INT8 CPU vs. `26.4B` `Inkling-2-Mini`:** `P3a_H7_19M_ONNX_INT8_CPU_21.4MB` (`21.39 MB`, `12.66 ms` p50) reaches **`98.8%`** of `Inkling-2-Mini`'s executable accuracy (`66.67%` vs `67.46%`, `168/252` vs `170/252`) and sits within `-2.61 pp` overall (`70.59%` vs `73.20%`, overlapping 95% CIs `[65.36, 75.49]` vs `[68.30, 78.10]`), at **`~787×` smaller size** (`16,845 / 21.39`) and **`~850×` lower sealed-test p50 latency** (`10,764.24 / 12.66 = 850.3×`).
- **Lossless dynamic INT8 vs. PyTorch FP32 confirmed on unseen sealed data:**
  - `P3a_H7_19M`: INT8 `70.59%` / `66.67%` vs. FP32 `69.93%` / `65.87%` (**`+0.66 pp` / `+0.80 pp`**, `2.80×` faster CPU vs GPU batch-1).
  - `S4_H7_13M`: INT8 `64.38%` / `56.75%` vs. FP32 `65.36%` / `57.94%` (**`-0.98 pp` / `-1.19 pp`**, `3.21×` faster).
  - `S2_9M`: INT8 `71.57%` / `68.25%` vs. FP32 `71.90%` / `68.25%` (**`-0.33 pp` / `0.00 pp`**, `4.09×` faster).
  - `P3a_H6_19M`: INT8 `66.01%` / `62.30%` vs. FP32 `66.34%` / `62.70%` (**`-0.33 pp` / `-0.40 pp`**, `2.35×` faster).
- **Chart 9 visual inspection ([`09_sealed_test_capstone.png`](../results/charts/09_sealed_test_capstone.png), `577,789` B / `564.2 KB`):** Dual-panel figure verified visually — clean error bars, crisp callouts, zero overlapping text/annotations, and balanced legends. *(Minor arithmetic note: Chart 9's annotation reads `5.4×` from rounded `38.1/7.1 = 5.37`, while exact counts `16/42 ÷ 3/42 = 5.33×`; [`v2/REPORT.md`](../v2/REPORT.md) reports `~848×` from rounded `10,764/12.7`, while exact JSON values yield `850.3×`.)*

---

## 4. Discussion & Limitations

1. **Why `S2` (`10.56 MB`) beats `P3a_H7` (`21.39 MB`) on `test_sealed.jsonl` overall despite losing badly on real Spider:**
   `S2_9M_ONNX_INT8_CPU_10.6MB` tops all tiny models on `test_sealed.jsonl` at **`71.57%` overall / `68.25%` exec** (`6.42 ms` p50) — `+0.98 pp` above `P3a_H7_19M_ONNX_INT8_CPU_21.4MB` (`70.59%`). However, this advantage stems entirely from `S2` being trained **pre-`H7` without cross-schema abstention negatives**: it rarely refuses terse `style_C_synonym` prompts (`fa = 3`, hitting `48.81%` on `style_C_synonym` and `80.48%` on seen skeletons). That same aggressiveness hurts catastrophically outside synthetic templates: on official Spider Dev real SQLite EX (Entry [`010`](010-spider-real-sqlite-execution-eval.md) / [`013`](013-phase4-h7-compiler-v11-compositional-h3-breakthrough.md)), `S2` scores **`41.17%`** vs `P3a_H7`'s **`65.35%` (`-24.18 pp`)**; on unseen `H3` skeletons, `S2` collapses to **`7.14%`** vs `P3a_H7`'s **`38.10%` (`-30.95 pp`)**; and on cross-schema refusal (Entry [`012`](012-cross-schema-abstention-healing-and-calibration.md)), pre-`H7` models scored `~0–1%` vs `P3a_H7`'s `92–94%` (`99.9%` on probes). Thus `P3a_H7` (`21.39 MB`) remains the unambiguous all-around champion.
2. **Terse `style_C_synonym` prompts drive 100% of false abstentions — even for a `26.4B` LLM:**
   Inspection of [`inkling_sealed_test_preds.jsonl`](../data/results/inkling_sealed_test_preds.jsonl) reveals that **all `19` false abstentions from `26.4B` `Inkling-2-Mini`** occurred in `style_C_synonym` (e.g., `"Total crop weight per farm_id."`, `"Top five by summed crop weight."`, `"Active chemical free estates starting Pra."` — `6` on `S07_groupby_top_k`, `3` on `S06_groupby_sum`, `3` on `S08_join1_filter`, `2` on `S04`, `2` on `S01`, `1` each on `S03`/`S05`/`S02`). Likewise, 100% of `P3a_H7`'s (`28` INT8 / `22` PT) and `S4_H7`'s (`24` INT8 / `24` PT) false abstentions occurred on `style_C_synonym`. Many terse synonym prompts genuinely omit verbs or table referents, making abstention a defensible safety response rather than pure miscalibration.
3. **Remaining `H3` compositional & deep-chain gap vs. `26.4B`:**
   Even after the `H7` breakthrough (`5.33×` jump on sealed `H3`), `P3a_H7` trails `Inkling-2-Mini` by **`-23.80 pp`** on `unseen_skeletons_h3` (`38.10%` vs `61.90%`), **`-15.48 pp`** on `style_A_formal` (`80.95%` vs `96.43%`), **`-13.34 pp`** on `chain_4` (`58.33%` vs `71.67%`), and **`-7.78 pp`** on `star_4` (`63.33%` vs `71.11%`). Conversely, `P3a_H7` outscores `Inkling-2-Mini` by **`+22.92 pp`** on `pair_2` (`79.17%` vs `56.25%`) and **`+11.90 pp`** on `style_B_conversational` (`85.71%` vs `73.81%`).
4. **Threats to validity & minor artifact notes:**
   - **Single `Inkling` API error:** `1/306` queries returned `empty_content` after `39,945.48 ms` (`sports_league__star_4__v0__r0__S04_like_and_bool__style_C_synonym`); even if corrected, `Inkling`'s exec accuracy would shift by only `+0.40 pp` (`171/252 = 67.86%`).
   - **Single training seed (`seed = 42`):** Bootstrap 95% CIs capture evaluation sampling variance over `n = 306` (`n = 252` exec, `n = 42` `H3`), not training-seed variance.
   - **Tier-1 SQL boundary:** Pointer-IR v1.1 covers single-block `SELECT` queries (`~56%` of Spider Dev) on schemas with `≤12` tables / `≤100` columns; nested subqueries (`IN`/`NOT IN`), set ops (`UNION`/`INTERSECT`/`EXCEPT`), outer joins, and wide enterprise schemas remain out of scope.
   - **Report subsetting:** [`v2/REPORT.md`](../v2/REPORT.md) prints a 13-row capstone summary table (omitting the 4 redundant PyTorch FP32 twins of ONNX INT8 models); all 17 models are archived in [`sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json) and Section 3.2 above.

---

## 5. Next Steps / Open Questions

1. **Tier-2 Pointer-IR extension (nested subqueries & set operations):** Extend the grammar mask and deterministic compiler beyond Tier-1 (`~56%` of Spider Dev) to cover `IN`/`NOT IN` subqueries, `UNION`/`INTERSECT`/`EXCEPT`, and `LEFT OUTER JOIN` while preserving `100%` syntactic validity.
2. **Wide-schema pruner (`RESDSQL`-style stage 1):** Add a tiny learned table/column scorer ahead of the `≤12`-table / `≤100`-column Pointer-IR encoder to scale beyond compact Spider/Synthetic schemas to `50+`-table enterprise databases.
3. **Multi-seed variance & compositional tree decoding (`H3` gap):** Train `3–5` seeds on the `S4_H7` / `P3a_H7` recipes to quantify seed variance, and test grammar-guided compositional synthesis or bottom-up (`SmBoP`-style) decoding to close the remaining `-23.80 pp` sealed `H3` gap (`38.10%` vs `61.90%`).
4. **Interactive clarification UX & decoupled abstention thresholds:** Split `<ABSTAIN_OOS>` vs `<ABSTAIN_AMBIG>` calibration and surface lightweight clarification prompts in [`web-demo/`](../web-demo/) when terse `style_C_synonym`-like queries trigger moderate `p(abstain)` rather than hard refusal.
