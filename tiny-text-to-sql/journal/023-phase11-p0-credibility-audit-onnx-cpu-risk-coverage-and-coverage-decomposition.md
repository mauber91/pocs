# Journal Entry #023 — Phase 11 (`P0` Credibility Audit): Shipped ONNX CPU End-to-End Benchmark, Unified Risk–Coverage, Grammar Coverage Decomposition & Fail-Closed Split Guard

| Field | Value |
| --- | --- |
| **Entry ID** | `023` |
| **Date** | `2027-01-02` (`split_provenance_manifest.json` `04:12:43 UTC`; `a2_a5_shipped_onnx_cpu_report.json` `04:51:36 UTC`; `a4_grammar_coverage_decomposition.json` `04:52:48 UTC`; `16_phase11_p0_credibility_audit.png` `04:54:22 UTC`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 11 (`P0` Credibility Sprint — `AUDIT.md` Actions `A2` + `A3` + `A4` + `A5`) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed & Verified (`A2`–`A5` Passed; Honest Latency, Coverage & Compile-Error Findings Recorded; `F4` Queued for Phase 13 `A11`; Sealed Test Frozen)** — Triggered by the independent audit ([`../AUDIT.md`](../AUDIT.md), pinned to commit `7630f9f`, findings `F1`–`F6`) and adoption of the Dual-Goal 3-Milestone Roadmap (`Phase 11 P0 → Phase 12 P1 OSS Beta & Portfolio Kit → Phase 13 P2 Controlled Paper Study`). Evaluated the **exact SHA-256 pinned shipped pure-CPU ONNX bundles** (`4` intra-op threads, Greedy constrained decoding, **`0` DB calls during translation**) across all 4 standing SQLite suites + refusal suites: **`20.97 MB` `P3a_H11_v12_19M_GRPO`** (`INT8`) hits **`63.44%`** Full Spider (`-0.97 pp` vs PyTorch Greedy; `75.13%` T1) at **`19.93 ms` E2E `p50` (`45.02 ms` `p95`)** and `17.28%` BIRD (`57.06 ms` `p50`); **`104.29 MB` `M4_UltraBERT_v12_150M_GRPO`** (`W4A32+Emb4`) hits **`65.96%`** Full Spider (`-0.09 pp`; `79.25%` T1), `51.35%` Syn (`+0.09 pp`), and `22.62%` BIRD (`279.88 ms` `p50`) at an honest **`108.15 ms` E2E Spider `p50` (`225.39 ms` `p95`)**, superseding the earlier 25-row synthetic `69.54 ms` smoke check (`F1`). A single unified refusal gate **`tau=0.50`** resolves the `1.01` vs `0.85` mismatch (`F3`), and zero-retraining greedy token-confidence gating (`seq_mean_prob`, holding `tau=0.85`) lifts accepted Spider EX to **`81.32%` (`61.61%` cov) / `85.74%` (`49.52%` cov)** on `P3a` and **`86.19%` (`54.64%` cov) / `91.42%` (`39.46%` cov)** on `UltraBERT`. Verified v1.2 gold coverage (`A4`/`F2`) is **`757/1,034` (`73.21%`)** on Spider and **`624/1,534` (`40.68%`)** on BIRD (`768 = 50.07%` unsupported); on verified v1.2 queries, **`104.29 MB` `UltraBERT_v12` ONNX CPU Greedy beats `5.1B` `Gemma 4 E2B` on Spider (`73.84%` vs `72.13%`) and beats `368M` `T5Gemma 2 SFT` on BIRD (`45.67%` vs `42.95%`)**. Fail-closed [`split_guard.py`](../tiny_text_to_sql/split_guard.py) (`3/3` unit tests passed) confirms **`0` overlaps with `test_sealed.jsonl`, BIRD Dev, Spider 2.0, and synthetic unseen splits** across all **`68,702`** audited training rows (`A3`/`F5`). **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`022`](022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md) (Phase 10 `E9a` `T5Gemma 2`) · [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md) (Phase 9 `H11` Pointer-IR v1.2) · Audit baseline commit `7630f9f` · Audit doc: [`../AUDIT.md`](../AUDIT.md) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Code & Docs Updated** | [`../tiny_text_to_sql/split_guard.py`](../tiny_text_to_sql/split_guard.py) · [`../tests/test_split_guard.py`](../tests/test_split_guard.py) · [`../scripts/audit_split_provenance.py`](../scripts/audit_split_provenance.py) · [`../scripts/eval_a2_a5_shipped_onnx_cpu.py`](../scripts/eval_a2_a5_shipped_onnx_cpu.py) · [`../scripts/analyze_a4_grammar_coverage.py`](../scripts/analyze_a4_grammar_coverage.py) · [`../scripts/build_h11_v12_corpus.py`](../scripts/build_h11_v12_corpus.py) · [`../scripts/build_e9a_t5gemma_corpus.py`](../scripts/build_e9a_t5gemma_corpus.py) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../README.md`](../README.md) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../research.json`](../research.json) |
| **Reports, Predictions & Chart** | [`../data/results/a2_a5_shipped_onnx_cpu_report.json`](../data/results/a2_a5_shipped_onnx_cpu_report.json) (`99,422` B) · [`../data/results/a4_grammar_coverage_decomposition.json`](../data/results/a4_grammar_coverage_decomposition.json) (`24,400` B) · [`../data/results/split_provenance_manifest.json`](../data/results/split_provenance_manifest.json) (`4,634` B) · `data/results/a2_shipped_onnx_preds/` (`P3a_H11_v12_19M_GRPO_onnx_cpu.jsonl` `1,800,954` B, `M4_UltraBERT_v12_150M_GRPO_onnx_cpu.jsonl` `1,786,754` B, `P3a_H9_GRPO_19M_onnx_cpu.jsonl` `1,669,992` B) · [`../results/charts/16_phase11_p0_credibility_audit.png`](../results/charts/16_phase11_p0_credibility_audit.png) (`670,861` B) |

---

## Abstract

Following the independent technical audit in [`AUDIT.md`](../AUDIT.md) (pinned to Phase 9 commit `7630f9f`), Phase 11 executes the **`P0` Credibility Sprint (`A2`–`A5`)** under the newly adopted Dual-Goal 3-Milestone Roadmap (`Phase 11 P0 → Phase 12 P1 OSS Beta & Portfolio Kit → Phase 13 P2 Controlled Paper Study`) before any public beta packaging or paper scaling study begins. First (`A2`, resolving `F1`), we benchmarked the **exact SHA-256 pinned shipped pure-CPU ONNX bundles** end-to-end (`4` intra-op threads, Greedy constrained decoding, `0` DB calls during translation, strictly separating one-time `DBValueIndex` indexing and final SQLite grading) across all 4 standing SQLite suites and refusal probes — correcting `104.29 MB` `UltraBERT_v12`'s Spider CPU `p50` from the earlier 25-row synthetic `69.54 ms` smoke check to an honest **`108.15 ms` (`225.39 ms` `p95`)** while confirming **`20.97 MB` `P3a_H11_v12`** runs at **`19.93 ms` `p50` (`45.02 ms` `p95`)** within `-0.09` to `-0.97 pp` of PyTorch Greedy (`+0.09 pp` on Full Spider-Syn for `UltraBERT_v12`). Second (`A5`, resolving `F3`), we replaced the conflicting `1.01` vs `0.85` refusal thresholds with a unified **`tau=0.50`** operating gate and mapped zero-retraining `seq_mean_prob` risk–coverage curves (`81.3%–91.4%` accepted Spider EX at `39.5%–61.6%` coverage). Third (`A4`, answering `F2`), AST + execution verification separated verified v1.1/v1.2 coverage from model errors (`73.21%` Spider / `40.68%` BIRD verified v1.2; `50.07%` of BIRD outside v1.2) and proved paired `P3a v1.1 → v1.2` gains came overwhelmingly from newly unlocked v1.2 programs (`+148` of `+177` net Spider hits) plus H11 BIRD supervision (`+113` of `+154` net BIRD hits). Fourth (`A3`, fixing `F5`), a fail-closed [`split_guard.py`](../tiny_text_to_sql/split_guard.py) (`3/3` unit tests) verified `0` leakage against `test_sealed.jsonl`, BIRD Dev, Spider 2.0, and synthetic unseen splits across `68,702` training rows.

---

## 1. Research Context & Audit Traceability

[`AUDIT.md`](../AUDIT.md) (dated 1 January 2027, reviewing commit `7630f9f`) identified six credibility and scientific blockers (`F1`–`F6`) that had to be resolved before releasing an OSS beta or running a main-track scaling paper. In parallel, Phase 10 (`E9a`, Entry [`022`](022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md)) settled the Track B comparison (`T5Gemma2_270M_SFT` wins Full Spider at `74.18%`, but runs at `1,107.9 ms` CPU BF16 and hallucinated a non-existent `pets` table on `concert_singer`). Based on those two inputs, the project adopted the **Post-Audit Dual-Goal Execution Roadmap** in [`EXPERIMENTS.md`](../EXPERIMENTS.md), keeping **`20.97 MB` `P3a_H11_v12`** as the flagship CPU/WASM parser and sequencing `Phase 11 (P0)` → `Phase 12 (P1)` → `Phase 13 (P2)`:

| Audit Finding | Core Problem Identified (`AUDIT.md`) | Phase 11 Action / Resolution Status |
| :---: | --- | --- |
| **`F1`** | Accuracy, size, and latency came from different runs (PyTorch GPU Beam-8 vs. Tier-1 INT8 `18.79 ms` vs. 25-row synthetic `UltraBERT` `69.54 ms`). | **`A2` — Resolved in this entry:** Single-artifact SHA-256 pinned ONNX CPU E2E benchmark (`0` DB calls, cold/warm `p50`/`p95`, full stage breakdown, PyTorch Greedy parity). |
| **`F2`** | Nearly all `H11` Spider gain (`+160` of `+158` net for `P3a`) sat outside the `583`-row Tier-1 list, confounding grammar coverage, converter gaps, and model error. | **`A4` — Resolved in this entry:** AST + SQLite execution decomposition of v1.1/v1.2 coverage, conditional EX, paired `P3a v1.1 → v1.2` win/loss matrices, and miss taxonomy. |
| **`F3`** | Conflicting abstention thresholds (`1.01` in `eval_four_suites.py` vs. `0.85` in `train_h11_v12_models.py`) and no accepted-answer risk–coverage curve. | **`A5` — Resolved in this entry:** Single unified `tau=0.50` sweep + `seq_mean_prob` selective-prediction curves across valid and cross-schema refusal suites. |
| **`F4`** | Legacy `test_sealed.jsonl` (`252` exec prompts) clusters into **`84` gold SQL programs × `3` paraphrases across `3` base domains**; row-level bootstrap understates domain uncertainty. | **Documented & preserved; deferred to Phase 13 (`A11`):** `test_sealed.jsonl` stays frozen as historical evidence; fresh holdout domains + domain-/family-clustered paired bootstrap planned for `A11`. |
| **`F5`** | `build_h11_v12_corpus.py` exclusion docstring promised sealed-test and BIRD Dev table-set filtering that the function did not visibly implement. | **`A3` — Resolved in this entry:** Fail-closed [`split_guard.py`](../tiny_text_to_sql/split_guard.py) wired into both corpus builders, `3/3` fixture tests passing, `68,702`-row provenance manifest emitted. |
| **`F6`** | Earlier `0%` direct-SQL vs. `38.5%` Pointer-IR comparison changed multiple factors simultaneously (copying, grammar, compilation, target length). | **Scoped for Phase 13 (`A10`):** 36-run matched-backbone pilot (`4` representations × `3` sizes × `3` seeds) after diagnosing the legacy `0%` direct-SQL control. |

**Immutability & sealed-test hygiene:** Entries `001`–`022` remain untouched. `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `LastWriteTimeUtc: 2026-12-27T04:13:23Z`, `sha256: 66c7064350980261d3305e08d8c1ac7953d3e94edc3ab1e8f8bdb3fc70ffa45f`) was loaded **strictly** as opaque SHA-256 / normalized exclusion keys inside `split_guard.py` — never decoded into training, tuning, or evaluation output.

---

## 2. Methodology & Artifacts

### 2.1 Execution Environment (`a2_a5_shipped_onnx_cpu_report.json`)

- **OS / CPU:** `Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`, `32` logical CPUs, **`intra_op_threads = 4`**.
- **Runtime:** Python `3.13.13`, `onnxruntime 1.32.0`, `numpy 2.5.5`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- **Decoding:** Strictly **Greedy constrained ONNX CPU decoding** (`db_calls_during_translation = 0`); warm `p50`/`p95` exclude the first `3` warm-up queries per suite (when `len > 10`). One-time per-DB `DBValueIndex.from_sqlite` indexing and final SQLite grading are timed strictly separately.
- **Single-pass risk capture (`_decode_with_risk`):** Step-0 `p_abstain = p_oos + p_ambig` is recorded before masking `<ABSTAIN_OOS>` / `<ABSTAIN_AMBIG>` so the non-abstain SQL and its greedy sequence confidence (`seq_mean_prob = exp(mean(log p_t))`, `seq_min_prob`) are logged for every query in a single pass — enabling offline threshold sweeps with zero extra forward passes.
- **Shared-process RSS caveat:** Because [`eval_a2_a5_shipped_onnx_cpu.py`](../scripts/eval_a2_a5_shipped_onnx_cpu.py) imports `scripts.eval_four_suites` (which imports PyTorch) and evaluates the three ONNX bundles sequentially in one process, `rss_before_mb` reflects an already-warm Python+PyTorch process baseline (`569.7 → 971.4 → 1,004.0 MB`). Both the **incremental load delta** and total process RSS are reported below.

### 2.2 Shipped ONNX CPU Artifact Manifests & SHA-256 Checksums

Exact file inventories recorded in [`data/results/a2_a5_shipped_onnx_cpu_report.json`](../data/results/a2_a5_shipped_onnx_cpu_report.json):

| Model Bundle (`bundle_dir`) | Precision / IR | Total Bytes (`MB`) | Key Files (`MB` · `SHA-256`) |
| --- | --- | :---: | --- |
| **`P3a_H11_v12_19M_GRPO`** (`checkpoints\onnx_p3a_h11_v12`) | `INT8_Dynamic_CPU` / v1.2 | `21,984,014` (`20.97 MB`, tok `0.68 MB`) | `p3a_encoder_int8.onnx` (`15.79 MB` · `5b85fb97c1337e8ecdc8ef2763940e61b6a9f89b1d396bd1a4b5957baf479b81`), `p3a_decoder_int8.onnx` (`3.29 MB` · `afe752a37c4a9862c6a84b19493a7a599f821e9cd78d7c73979f287d8a562478`), `p3a_heads_fp16.npz` (`1.20 MB` · `8830b89b3acb239751a0ca23ea5b3d5974d037cb99d918dd530016302fa5cbb4`), `tokenizer/tokenizer.json` (`0.678 MB` · `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`), `tokenizer/tokenizer_config.json` (`365 B` · `b568faa40e8980cc2daf9019ca9e631972ad6cb9835068fb1106a3b8b4c83c1b`) |
| **`M4_UltraBERT_v12_150M_GRPO`** (`checkpoints\onnx_h11_ultrabert_v12`) | `W4A32_MatMulNBits_EmbINT4_CPU` / v1.2 | `109,354,295` (`104.29 MB`, tok `3.36 MB`) | `p3a_encoder_w4a32_emb_int4.onnx` (`93.63 MB` · `ad5556d31552186fc35722efc2cca6556683b9e87d568546eef415278b8612cc`), `p3a_decoder_w4a32.onnx` (`4.66 MB` · `b2ece6036581d1ce8a0885cf80b3a0ab00b5e50417315b44715e54e9a7e82871`), `p3a_heads_fp16.npz` (`2.65 MB` · `52d9ad4d67e236ae1d2f9f25c9bc68b5374110feb3076272cc02c03e12f76c79`), `tokenizer/tokenizer.json` (`3.36 MB` · `38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08`), `tokenizer/tokenizer_config.json` (`850 B` · `85fdf012791600f23f7d518303900ed52dbdbfe624065e50fff963f2599ac676`) |
| **`P3a_H9_GRPO_19M`** (`checkpoints\onnx_p3a_h9_grpo`) | `INT8_Dynamic_CPU_v11` / v1.1 | `22,420,431` (`21.38 MB`, tok `0.68 MB`) | `p3a_encoder_int8.onnx` (`16.23 MB` · `915566d26da6fc89d1ff8564d5b583d15aac42fdbf4bafd8c457a87348b79a36`), `p3a_decoder_int8.onnx` (`3.29 MB` · `35d2d58bc4a912e92d40ae0a1705aff0333b503228194b881465483fbe08fa11`), `p3a_heads_fp16.npz` (`1.19 MB` · `72c20ae8da9cd75bc7bc71ad306eadd74c2f233e57ce8803bec88f3f4f3d73b4`), `tokenizer/tokenizer.json` (`0.678 MB` · `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`), `tokenizer/tokenizer_config.json` (`365 B` · `b568faa40e8980cc2daf9019ca9e631972ad6cb9835068fb1106a3b8b4c83c1b`) |

*(Note: `P3a_H11_v12` rounded to `20.96 MB` in Phase 9 [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md) before including the `365 B` `tokenizer_config.json` or rounding difference; with all 5 bundle files summed, `21,984,014 / 1,048,576 = 20.9656 MB → 20.97 MB`, and `P3a_H9_GRPO_19M` sums to `22,420,431 B = 21.38 MB`.)*

### 2.3 Grammar Coverage & Provenance Audit Scripts

- **`A4` ([`scripts/analyze_a4_grammar_coverage.py`](../scripts/analyze_a4_grammar_coverage.py)):** Parses every gold SQL in Spider 1.0 Dev (`n=1,034`) and BIRD Dev With-Ev (`n=1,534`) via `sqlglot` (`read="sqlite"`), checks schema-width pruning (`max_tables=12, max_columns=100`), attempts `convert_sql_to_pointer_ir_v12`, and grades compiled SQL against gold SQL on the local SQLite database to assign one of four mutually exclusive buckets: `supported_v11`, `newly_supported_v12`, `converter_or_exec_unresolved` (nominally in grammar, but converter returned `None` or execution mismatched), or `unsupported_construct` (explicit out-of-v1.2 AST node or `schema_width_overflow`). Joins against saved `a2_shipped_onnx_preds/` for Track A models and `four_suite_preds/` for `T5Gemma2_270M_SFT` and `Gemma4_E2B_ZeroShot`.
- **`A3` ([`tiny_text_to_sql/split_guard.py`](../tiny_text_to_sql/split_guard.py), [`scripts/audit_split_provenance.py`](../scripts/audit_split_provenance.py)):** Centralizes fail-closed exclusion (`FileNotFoundError` if any required holdout file is missing), adding previously missing checks for **`test_sealed.jsonl`** (opaque SHA-256 hashes + sealed DB table sets) and **BIRD Dev table sets** (`dev_tables.json` and/or live `dev_databases/*.sqlite` introspection). Wired directly into both [`build_h11_v12_corpus.py`](../scripts/build_h11_v12_corpus.py#L85) (lines `85`, `782–783`) and [`build_e9a_t5gemma_corpus.py`](../scripts/build_e9a_t5gemma_corpus.py#L48) (lines `48`, `144–145`).

---

## 3. Verification & Results

### 3.1 `A2` — Single-Artifact Shipped ONNX CPU End-to-End Accuracy & Latency (Resolving `F1`)

#### Resource & One-Time Indexing Profiles (`61` SQLite DBs)

| Model | Cold Load (`ms`) | `rss_before_mb` → `rss_after_load_mb` (**Load `Δ`**) | `peak_rss_mb` | One-Time `DBValueIndex` `p50` / `p95` (`ms`) | DB Calls / Query |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12_19M_GRPO`** (`20.97 MB`) | `1,183.2` *(1st ORT init)* | `569.7 → 635.6` (**`+65.9 MB`**) | `912.3` | `39.98` / `631.22` | **`0`** |
| **`M4_UltraBERT_v12_150M_GRPO`** (`104.29 MB`) | `296.5` | `971.4 → 1,093.0` (**`+121.6 MB`**) | `1,202.7` | `43.54` / `631.85` | **`0`** |
| **`P3a_H9_GRPO_19M`** (`21.38 MB`) | `106.0` | `1,004.0 → 1,039.4` (**`+35.4 MB`**) | `1,120.4` | `35.14` / `638.13` | **`0`** |

#### Cross-Suite Accuracy & PyTorch Greedy Parity (`a2_a5_shipped_onnx_cpu_report.json`)

| Suite (`n`) | `P3a_H11_v12` (`20.97 MB` INT8) · `Δ vs PT Gr.` | `M4_UltraBERT_v12` (`104.29 MB` `W4A32+E4`) · `Δ vs PT Gr.` | `P3a_H9_GRPO` (`21.38 MB` INT8 v1.1) · `Δ vs PT Gr.` |
| --- | :---: | :---: | :---: |
| **Spider 1.0 Full (`1,034`)** | **`63.44%`** (`-0.97 pp` vs `64.41%`) | **`65.96%`** (`-0.09 pp` vs `66.05%`) | `46.32%` (`-0.49 pp` vs `46.81%`) |
| **Spider 1.0 Tier-1 (`583`)** | **`75.13%`** (`-1.37 pp` vs `76.50%`) | **`79.25%`** (`-0.68 pp` vs `79.93%`) | `72.73%` (`-1.37 pp` vs `74.10%`) |
| **Spider-Syn Full (`1,034`)** | **`53.97%`** (`-0.87 pp` vs `54.84%`) | **`51.35%`** (**`+0.09 pp`** vs `51.26%`) | `35.49%` (`-1.36 pp` vs `36.85%`) |
| **Spider-Syn Tier-1 (`570`)** | **`65.61%`** (`-0.71 pp` vs `66.32%`) | **`65.26%`** (**`+0.70 pp`** vs `64.56%`) | `59.12%` (`-0.88 pp` vs `60.00%`) |
| **BIRD Dev With-Ev (`1,534`)** | **`17.28%`** (`-0.65 pp` vs `17.93%`; Mini `9.20%`) | **`22.62%`** (`-0.52 pp` vs `23.14%`; Mini `14.00%`) | `7.24%` (`-0.78 pp` vs `8.02%`; Mini `4.60%`) |
| **BIRD Mini-500 No-Ev (`500`)** | `7.20%` (`-0.40 pp` vs `7.60%`) | `10.60%` (**`0.00 pp`** vs `10.60%`) | `6.40%` (`0.00 pp` vs `6.40%`) |
| **Spider 2.0-Lite Local (`135`)** | `0.00%` (`0/135`; pruned `71.11%`) | `0.74%` (`1/135`; pruned `71.11%`) | `0.74%` (`1/135`; pruned `71.11%`) |
| **Compile OK % (Sp / Syn / BIRD / No-Ev / S2)** | `92.17 / 90.23 / 75.16 / 80.60 / 35.56` | `92.07 / 91.20 / 74.25 / 76.80 / 35.56` | `89.07 / 86.65 / 75.36 / 79.60 / 37.04` |
| **Exec Valid % (Sp / Syn / BIRD / No-Ev / S2)** | `92.17 / 90.23 / 75.10 / 80.40 / 34.81` | `92.07 / 91.20 / 74.25 / 76.60 / 34.81` | `89.07 / 86.65 / 75.36 / 79.40 / 37.04` |

#### End-to-End CPU Latency Stage Breakdown (`p50 / p95` ms, `4` intra-op threads, `0` DB calls)

| Model · Suite (`eval_s`) | `schema_prep` | `value_ground` | `encode_prep` | `onnx_enc` | `onnx_dec` | `compile` | **Total E2E `p50` / `p95`** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12`** · Spider (`27.8s`) | `0.00 / 0.00` | `0.09 / 0.24` | `0.88 / 2.12` | `8.73 / 22.31` | `9.27 / 23.25` | `0.08 / 0.15` | **`19.93 / 45.02 ms`** |
| **`P3a_H11_v12`** · Syn (`26.8s`) | `0.00 / 0.00` | `0.10 / 0.24` | `0.89 / 2.17` | `8.83 / 23.28` | `8.95 / 23.32` | `0.08 / 0.16` | **`19.62 / 46.22 ms`** |
| **`P3a_H11_v12`** · BIRD Ev (`190.6s`) | `0.52 / 1.01` | `0.60 / 1.68` | `2.74 / 5.80` | `26.65 / 47.17` | `23.92 / 48.35` | `0.11 / 0.36` | **`57.06 / 102.90 ms`** |
| **`P3a_H11_v12`** · BIRD No-Ev (`49.6s`) | `0.52 / 1.00` | `0.47 / 1.58` | `2.86 / 5.94` | `31.11 / 49.16` | `23.85 / 47.61` | `0.11 / 0.23` | `61.80 / 100.95 ms` |
| **`P3a_H11_v12`** · S2 (`17.7s`) | `0.80 / 7.14` | `0.92 / 2.74` | `3.65 / 7.94` | `30.32 / 49.19` | `31.18 / 54.34` | `0.10 / 1.32` | `66.56 / 111.64 ms` |
| **`M4_UltraBERT_v12`** · Spider (`129.7s`) | `0.00 / 0.00` | `0.10 / 0.25` | `0.89 / 1.98` | `75.06 / 183.70` | `27.62 / 54.96` | `0.09 / 0.16` | **`108.15 / 225.39 ms`** |
| **`M4_UltraBERT_v12`** · Syn (`128.4s`) | `0.00 / 0.00` | `0.11 / 0.26` | `0.90 / 2.02` | `76.03 / 185.18` | `25.48 / 53.75` | `0.09 / 0.18` | **`105.54 / 229.81 ms`** |
| **`M4_UltraBERT_v12`** · BIRD Ev (`503.4s`) | `0.52 / 0.91` | `0.60 / 1.56` | `2.52 / 4.39` | `217.91 / 385.07` | `54.70 / 88.78` | `0.12 / 0.30` | **`279.88 / 473.62 ms`** |
| **`M4_UltraBERT_v12`** · BIRD No-Ev (`166.5s`) | `0.53 / 0.85` | `0.49 / 1.55` | `2.54 / 3.78` | `253.94 / 396.58` | `50.86 / 86.83` | `0.11 / 0.21` | `328.80 / 479.10 ms` |
| **`M4_UltraBERT_v12`** · S2 (`53.9s`) | `0.63 / 1.15` | `0.91 / 2.78` | `3.31 / 5.53` | `255.39 / 391.84` | `60.63 / 102.69` | `0.09 / 1.62` | `327.75 / 493.59 ms` |
| **`P3a_H9_GRPO`** · Spider (`27.3s`) | `0.00 / 0.00` | `0.10 / 0.24` | `0.88 / 2.57` | `9.49 / 26.78` | `8.67 / 21.61` | `0.08 / 0.14` | `19.41 / 49.86 ms` |
| **`P3a_H9_GRPO`** · BIRD Ev (`143.9s`) | `0.53 / 1.01` | `0.61 / 1.67` | `2.76 / 5.99` | `34.07 / 64.09` | `20.44 / 35.32` | `0.10 / 0.27` | `60.98 / 107.00 ms` |

**Honest Latency Correction:** Full end-to-end pure-CPU `p50` for `104.29 MB` `UltraBERT_v12` on all `1,034` Spider queries is **`108.15 ms` (`225.39 ms` `p95`, and `279.88 ms` on BIRD)** — **`+38.61 ms` (`+55.5%`) slower** than the 25-row synthetic validation timing check (`69.54 ms`) reported in Entry [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md) and flagged by `AUDIT.md F1`. By contrast, `20.97 MB` `P3a_H11_v12` remained essentially on target at **`19.93 ms`** (`+1.14 ms` vs `18.79 ms` Tier-1 check), proving a **`5.4×`** E2E Spider latency advantage (`4.9×` on BIRD) for the browser flagship. Note also that `P3a_H11_v12` INT8 experienced a minor quantization delta (`-0.65` to `-0.97 pp` full suites, `-1.37 pp` T1 Spider) vs. PyTorch Greedy, whereas `UltraBERT_v12` `W4A32+Emb4` was near-lossless (`-0.09 pp` Spider, **`+0.09 pp`** Full Syn, **`+0.70 pp`** T1 Syn, **`0.00 pp`** BIRD Mini-500 No-Ev).

### 3.2 `A5` — Unified Refusal Gate & Selective Risk–Coverage (Resolving `F3`)

#### Unified Abstention Threshold Operating Points (`abstain_threshold_sweep`)

| Model | `tau` | Spider Cov / Acc. EX | Syn Cov / Acc. EX | BIRD Ev Cov / Acc. EX | BIRD No-Ev Cov | `xSynth` Ref. (`n=100`) | `xSpider` Ref. (`n=100`) | `val_unseen_schema` (Exec Cov / Acc. EX / Ref. Recall / Overall) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12`** | **`0.50`** | **`99.90%` / `63.41%`** | `97.58%` / `54.01%` | **`100.00%` / `17.28%`** | `99.20%` | **`94.0%`** | **`86.0%`** | `80.89%` / `92.46%` / `98.15%` / `79.00%` |
| `P3a_H11_v12` | `0.85` | `100.00%` / `63.44%` | `97.97%` / `54.00%` | `100.00%` / `17.28%` | `99.20%` | `94.0%` | `82.0%` | `82.52%` / `91.63%` / `98.15%` / `79.67%` |
| `P3a_H11_v12` | `1.01` | `100.00%` / `63.44%` | `100.00%` / `53.97%` | `100.00%` / `17.28%` | `100.00%` | `0.0%` | `0.0%` | `100.00%` / `80.49%` / `0.00%` / `66.00%` |
| **`M4_UltraBERT_v12`** | **`0.50`** | **`99.71%` / `65.96%`** | `85.20%` / `52.55%` | **`99.80%` / `22.53%`** | `98.80%` | **`100.0%`** | **`94.0%`** | `79.67%` / `91.33%` / `96.30%` / `77.00%` |
| `M4_UltraBERT_v12` | `0.85` | `99.71%` / `65.96%` | `86.07%` / `52.58%` | `99.87%` / `22.52%` | `99.00%` | `100.0%` | `92.0%` | `79.67%` / `91.33%` / `94.44%` / `76.67%` |
| `M4_UltraBERT_v12` | `1.01` | `100.00%` / `65.96%` | `100.00%` / `51.35%` | `100.00%` / `22.62%` | `100.00%` | `0.0%` | `0.0%` | `100.00%` / `74.39%` / `0.00%` / `61.00%` |
| `P3a_H9_GRPO` | `0.50` | `100.00%` / `46.32%` | `94.39%` / `34.94%` | `98.11%` / `7.38%` | `92.80%` | `100.0%` | `93.0%` | `75.61%` / `94.09%` / `100.00%` / `76.33%` |
| `P3a_H9_GRPO` | `0.85` | `100.00%` / `46.32%` | `96.03%` / `34.94%` | `99.02%` / `7.31%` | `95.80%` | `99.0%` | `88.0%` | `76.83%` / `93.12%` / `100.00%` / `76.67%` |

Moving from `tau=0.85` to a single unified **`tau=0.50`** improves `xSpider` refusal by **`+4.0 pp`** on `P3a_H11_v12` (`82% → 86%`), **`+2.0 pp`** on `UltraBERT_v12` (`92% → 94%`), and **`+5.0 pp`** on `P3a_H9_GRPO` (`88% → 93%`) at near-zero Spider/BIRD coverage cost (`0.00–0.10 pp` on `P3a_H11_v12`). Note a sharp trade-off on `Spider-Syn` for `UltraBERT_v12`: `14.80%` false refusal (`85.20%` cov) at `tau=0.50` vs. `2.42%` (`97.58%` cov) for `P3a_H11_v12`.

#### Zero-Retraining Selective Confidence Gating (`selective_confidence_sweep`, `p_abstain < 0.85` & `seq_mean_prob >= c`)

| `c` (`min_seq_mean_prob`) | `P3a_H11_v12` Spider Cov / Acc. EX | `P3a_H11_v12` Syn Cov / Acc. EX | `P3a_H11_v12` BIRD Cov / Acc. EX | `UltraBERT_v12` Spider Cov / Acc. EX | `UltraBERT_v12` Syn Cov / Acc. EX | `UltraBERT_v12` BIRD Cov / Acc. EX |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `100.00%` / `63.44%` | `97.97%` / `54.00%` | `100.00%` / `17.28%` | `99.71%` / `65.96%` | `86.07%` / `52.58%` | `99.87%` / `22.52%` |
| `0.88` | `86.94%` / `70.41%` | `78.63%` / `63.10%` | `45.31%` / `33.38%` | `83.95%` / `73.73%` | `65.18%` / `63.20%` | `34.55%` / `45.09%` |
| **`0.92`** | **`75.34%` / `75.22%`** | `62.77%` / `70.88%` | `27.57%` / `42.79%` | **`73.60%` / `78.58%`** | `49.81%` / `73.01%` | `17.34%` / `57.14%` |
| **`0.95`** | **`61.61%` / `81.32%`** | `47.68%` / `76.06%` | `14.08%` / `55.56%` | **`54.64%` / `86.19%`** | `34.82%` / `81.39%` | `7.76%` / `70.59%` |
| **`0.97`** | **`49.52%` / `85.74%`** | `37.43%` / `79.84%` | `7.11%` / `67.89%` | **`39.46%` / `91.42%`** | `23.69%` / `89.39%` | `2.67%` / `80.49%` |

*(For comparison, `P3a_H9_GRPO` v1.1 peaks at `81.85%` accepted Spider EX at `27.18%` coverage and `57.69%` accepted BIRD EX at `1.69%` coverage at `c=0.97`.)* Both shipped v1.2 artifacts exhibit monotonic risk–coverage calibration from a **single greedy pass** — giving integrators tunable precision/coverage operating points with zero extra inference cost.

### 3.3 `A4` — Verified Grammar Coverage vs. Model Error Decomposition (Answering `F2`)

#### Verified Coverage & Unsupported AST Taxonomy (`a4_grammar_coverage_decomposition.json`)

| Suite (`n`) | `supported_v11` | `newly_supported_v12` | **Total Verified `v1.2`** | `converter_or_exec_unresolved` | `unsupported_construct` | Primary Unsupported AST Breakdown |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Spider 1.0 Dev (`1,034`)** | `456` (`44.10%`) | **`301` (`29.11%`)** | **`757` (`73.21%`)** | `200` (`19.34%`) | **`77` (`7.45%`)** | `scalar_fn_or_cast: 57`, `from_or_deep_subquery: 18`, `self_join_or_multi_alias: 2` *(all-tags: `57 / 26 / 4`)* |
| **BIRD Dev With-Ev (`1,534`)** | `537` (`35.01%`) | `87` (`5.67%`) | **`624` (`40.68%`)** | `142` (`9.26%`) | **`768` (`50.07%`)** | **`scalar_fn_or_cast: 312`**, **`schema_width_overflow: 237`**, **`case_when: 98`**, **`cte_with: 91`**, `from_or_deep_subquery: 19`, `window_fn: 5`, `self_join_or_multi_alias: 4`, `complex_expr_or_agg_arith: 2` *(all-tags: `691 / 237 / 232 / 126 / 102 / 68 / 46 / 13`)* |

#### Conditional EX by Verified Bucket (`Overall` vs. `Verified v1.2` Support)

| Model | Spider Overall (`1,034`) | **Spider Verified v1.2 (`757`)** | Sp `v1.1` (`456`) / `new v1.2` (`301`) / `unres` (`200`) / `unsup` (`77`) | BIRD Overall (`1,534`) | **BIRD Verified v1.2 (`624`)** | BIRD `v1.1` (`537`) / `new v1.2` (`87`) / `unres` (`142`) / `unsup` (`768`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO_19M` *(ONNX Gr.)* | `46.32%` (`479`) | `48.88%` (`370`) | `72.59% / 12.96% / 50.00% / 11.69%` | `7.24%` (`111`) | `14.74%` (`92`) | `15.46% / 10.34% / 8.45% / 0.91%` |
| **`P3a_H11_v12_19M_GRPO`** *(ONNX Gr.)* | `63.44%` (`656`) | `70.41%` (`533`) | `75.88% / 62.13% / 52.50% / 23.38%` | `17.28%` (`265`) | `34.94%` (`218`) | `36.50% / 25.29% / 14.08% / 3.52%` |
| **`M4_UltraBERT_v12_150M_GRPO`** *(ONNX Gr.)* | `65.96%` (`682`) | **`73.84%` (`559`)** | **`80.70%`** `/ 63.46% / 54.50% / 18.18%` | `22.62%` (`347`) | **`45.67%` (`285`)** | **`47.30%`** `/ 35.63% / 14.08% / 5.47%` |
| `T5Gemma2_270M_SFT` *(GPU EG-B4)* | **`74.18%` (`767`)** | `76.22%` (`577`) | `79.39% / 71.43% / 77.00% / 46.75%` | `26.60%` (`408`) | `42.95%` (`268`) | `45.25% / 28.74% / 35.92% / 11.59%` |
| `Gemma4_E2B_ZeroShot` *(5.1B)* | `70.02%` (`724`) | `72.13%` (`546`) | `74.56% / 68.44% / 72.50% / 42.86%` | **`40.16%` (`616`)** | **`54.33%` (`339`)** | `56.80% / 39.08% / 54.93% / 25.91%` |

**Key Finding (`A4`):** When evaluated **inside verified v1.2 grammar support**, **`104.29 MB` `UltraBERT_v12` pure-CPU ONNX Greedy beats `5.1B` `Gemma 4 E2B` on Spider (`73.84%` vs `72.13%`, `+1.71 pp` / `+13` queries; and `+6.14 pp` on `v1.1` queries)** and **beats `368M` `T5Gemma2_270M_SFT` GPU EG-B4 on BIRD (`45.67%` vs `42.95%`, `+2.72 pp` / `+17` queries)**! Conversely, **`50.07%` of BIRD (`768/1,534`) is strictly outside v1.2**, directly explaining why `T5Gemma 2 SFT` and `Gemma 4 E2B` dominate overall BIRD EX (`26.60%` and `40.16%` vs `22.62%`).

#### Exact Paired `P3a v1.1 → v1.2` ONNX CPU Win/Loss Proof (`P3a_H9_GRPO_19M` → `P3a_H11_v12_19M_GRPO`)

| Suite & Bucket (`n`) | `both_right` | `v12_gained` | `v12_lost` | `both_wrong` | **`net_delta`** |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Spider Overall (`1,034`)** | `435` | **`+221`** | `-44` | `334` | **`+177`** |
| ↳ `supported_v11` (`456`) | `303` | `+43` | `-28` | `82` | **`+15`** (`72.59% → 75.88%`) |
| ↳ `newly_supported_v12` (`301`) | `34` | **`+153`** | **`-5`** | `109` | **`+148`** (`12.96% → 62.13%`) |
| ↳ `converter_or_exec_unresolved` (`200`) | `92` | `+13` | `-8` | `87` | `+5` (`50.00% → 52.50%`) |
| ↳ `unsupported_construct` (`77`) | `6` | `+12` | `-3` | `56` | `+9` (`11.69% → 23.38%`) |
| **BIRD Overall (`1,534`)** | `82` | **`+183`** | `-29` | `1,240` | **`+154`** |
| ↳ `supported_v11` (`537`) | `65` | **`+131`** | `-18` | `323` | **`+113`** (`15.46% → 36.50%`) |
| ↳ `newly_supported_v12` (`87`) | `8` | `+14` | `-1` | `64` | `+13` (`10.34% → 25.29%`) |
| ↳ `converter_or_exec_unresolved` (`142`) | `6` | `+14` | `-6` | `116` | `+8` (`8.45% → 14.08%`) |
| ↳ `unsupported_construct` (`768`) | `3` | `+24` | `-4` | `737` | `+20` (`0.91% → 3.52%`) |

This directly resolves `F2`: on Spider, **`148 / 177` (`83.6%`)** of the net gain comes from **newly unlocked v1.2 programs** while `supported_v11` actually gained `+15` net (contradicting the naive `-2` Tier-1 ID-list approximation in `AUDIT.md`!). On BIRD, **`113 / 154` (`73.4%`)** of the net gain sits in `supported_v11`, driven by adding BIRD Train supervision in `H11`, while `newly_supported_v12` contributed `+13` net.

#### Supported-Miss Failure Taxonomy & Critical `CompileError` Finding

On verified v1.2 queries missed by each model (`a4_grammar_coverage_decomposition.json`):
- **Spider misses (`P3a_H11_v12`: `224` / `UltraBERT_v12`: `198`):** `wrong_col_agg_or_value` (`89` / `86`), `wrong_tables_or_join` (`52` / `39`), `false_refusal_or_empty` (`35` / `32`), `wrong_group_or_having` (`22` / `18`), `wrong_set_op_or_subquery` (`11` / `16`), `wrong_order_or_limit` (`8` / `6`), `wrong_filter_or_literal` (`7` / `1`).
- **BIRD misses (`P3a_H11_v12`: `406` / `UltraBERT_v12`: `339`):** `wrong_col_agg_or_value` (`122` / `91`), `wrong_tables_or_join` (`120` / `87`), `false_refusal_or_empty` (`113` / `122`), `wrong_group_or_having` (`27` / `16`), `wrong_order_or_limit` (`15` / `17`), `wrong_set_op_or_subquery` (`5` / `0`), `wrong_filter_or_literal` (`3` / `6`), `compile_or_exec_error` (`1` / `0`).
- **Diagnostic verification on `false_refusal_or_empty`:** Because `_decode_with_risk` forced non-abstain generation at step 0, inspecting the raw prediction JSONLs shows that **`100%` of `compile_ok=False` failures on Spider/Syn/BIRD are `compile_err:CompileError` returning `sql=None`** — **not** model abstentions:
  - `P3a_H11_v12_19M_GRPO_onnx_cpu.jsonl`: `381` BIRD Ev, `97` BIRD No-Ev, `101` Syn, `81` Spider (`87` S2 `err=None`).
  - `M4_UltraBERT_v12_150M_GRPO_onnx_cpu.jsonl`: `395` BIRD Ev, `116` BIRD No-Ev, `91` Syn, `82` Spider (`87` S2 `err=None`).
  - `P3a_H9_GRPO_19M_onnx_cpu.jsonl`: `378` BIRD Ev, `102` BIRD No-Ev, `138` Syn, `113` Spider (`85` S2 `err=None`).
  
  *(Thus, [`analyze_a4_grammar_coverage.py`](../scripts/analyze_a4_grammar_coverage.py#L143)'s label `"false_refusal_or_empty"` conflates greedy compiler-rejected IR with true refusals; fixing those `CompileError` paths — e.g. disconnected FK Steiner trees or missing mask constraints — is an immediate high-leverage engineering opportunity for Phase 12.)*

### 3.4 `A3` — Fail-Closed Split Guard Tests & Provenance Audit (`split_provenance_manifest.json`)

**Unit test command & exact output:**
```powershell
Set-Location tiny-text-to-sql; .\.venv\Scripts\python.exe -m unittest tests.test_split_guard -v
# Ran 3 tests in 0.091s — OK
#   test_blocks_deliberately_overlapping_fixtures_across_all_channels ... ok
#   test_fails_closed_when_required_sealed_file_missing ... ok
#   test_real_repo_exclusion_set_loads_and_covers_all_required_sources ... ok
```

**Exclusion registry counts & key SHA-256s:** `4,262` normalized forbidden questions, **`218`** opaque `sealed_question_hashes`, **`70`** forbidden DB IDs, **`35`** forbidden table sets (now covering BIRD Dev + sealed DBs), `2,081` canonical SQL diagnostics across `bird_dev` (`1,534`, `ffd80183...`), `spider2_lite` (`135`, `101a09d5...`), `spider_dev` (`1,034`, `30d64a3f...`), `spider_syn` (`1,034`, `c70b19cd...`), `spider_tables` (`61bb20aa...`), `synth_val_{iid,unseen_paraphrase,unseen_schema,unseen_skeleton}` (`194 / 293 / 300 / 90`), and `test_sealed` (`306`, `66c7064350980261d3305e08d8c1ac7953d3e94edc3ab1e8f8bdb3fc70ffa45f`).

| Audited Training Corpus (`SHA-256` prefix) | Rows | `test_sealed` / BIRD / S2 / `val_unseen` / DB / Table-Set Overlaps | `forbidden_question` Hits (Split Breakdown) | `canonical_sql_coincidence_diag` | Interpretation |
| --- | :---: | :---: | :---: | :---: | --- |
| `h11_spider_train_v12.jsonl` (`69f4a933...`) | `4,590` | **`0`** | `10` (`spider_dev: 6`, `spider_syn: 5`*) | `10` | Generic phrasing collisions across disjoint DBs (`flight_1`, `allergy_1`, `match_season`, `riding_club`, `student_1`). |
| `h11_external_train_v12.jsonl` (`b582227c...`) | `24,673` | **`0`** | **`0`** | `0` | Completely clean across all channels. |
| `e9a_t5gemma2/train.jsonl` (`d84ed54e...`) | `39,439` | **`0`** | `617` (`spider_dev: 11`, `spider_syn: 6`*, `synth_val_iid: 601`) | `11` | `601` expected `synth_val_iid` IID template reuse + `16` (`11+6-1`) generic Spider Train collisions on disjoint DBs. |
| **Total Audited** | **`68,702`** | **`0`** | `627` (incl. `601` IID synth) | `21` | **No contamination of `test_sealed`, BIRD Dev, Spider 2.0, or unseen schemas.** |

*\*One normalized question appears in both `spider_dev` and `spider_syn`, so per-split counts sum to `11` for `h11_spider_train_v12` (`10` unique rows) and `618` for `e9a_t5gemma2/train.jsonl` (`617` unique rows).*

### 3.5 Visualization & Documentation Sync

Generated Chart 16 ([`../results/charts/16_phase11_p0_credibility_audit.png`](../results/charts/16_phase11_p0_credibility_audit.png), `670,861` B), promoted it to slot 1 in [`../research.json`](../research.json) (displacing Chart 14 while preserving Chart 14 in the journal), and appended synchronized Phase 11 summaries to [`../EXPERIMENTS.md`](../EXPERIMENTS.md), [`../README.md`](../README.md), and [`../v2/REPORT.md`](../v2/REPORT.md).

---

## 4. Discussion & Limitations

1. **Converter gaps (`19.34%` Spider / `9.26%` BIRD) and greedy `CompileError`s (`~8%` Spider / `~25%` BIRD) are separate from grammar expressivity:** On Spider, only **`77` (`7.45%`)** queries truly fall outside v1.2, yet **`200` (`19.34%`)** remain `converter_or_exec_unresolved` (e.g., `SELECT avg(age), min(age), max(age) ...`, double-quoted literals like `"JetBlue Airways"`, or `LIMIT` / `ORDER` edge cases in [`a4_grammar_coverage_decomposition.json`](../data/results/a4_grammar_coverage_decomposition.json)). Meanwhile, **greedy ONNX `CompileError`s** (`81–82` Spider, `381–395` BIRD Ev) explain virtually the entire `"false_refusal_or_empty"` bucket in `A4` — fixing grammar-mask / compiler alignment for those cases should lift greedy valid-SQL rates from `74–75%` toward `90%+` on BIRD without changing model size.
2. **Peak RSS measurement reflects shared-process imports:** `rss_before_mb` (`569.7–1,004.0 MB`) includes PyTorch loaded transitively via `scripts.eval_four_suites`. Standalone ONNX-only RSS (without PyTorch imported) should be measured cleanly during Phase 12 packaging (`A8`).
3. **Development reuse & `F4` clustered uncertainty remain open:** As noted in `AUDIT.md F4–F5`, Spider and BIRD dev sets are now exploratory engineering benchmarks, and legacy `test_sealed.jsonl` has **`84` clustered query families × `3` paraphrases across `3` domains**. Final confirmatory claims require Phase 13 (`A11`) fresh holdout domains and clustered paired bootstrap CIs.
4. **Wide schemas still cap BIRD & Spider 2.0-Lite:** `237/1,534` (`15.4%`) BIRD queries trigger `schema_width_overflow` (`>12` tables or `>100` cols), and `71.11%` of Spider 2.0-Lite Local schemas are pruned — confirming why a learned/BM25 2-stage schema pruner (`E8d`) matters more for wide enterprise DBs than adding more decoder layers.
5. **Minor reporting artifact rejected/corrected:** The `69.54 ms` `UltraBERT_v12` latency from Entry `021` is formally superseded by the full-suite **`108.15 ms` (`p95 = 225.39 ms`)** measurement in this entry.

---

## 5. Next Steps / Open Questions

1. **Phase 12 (`P1` OSS Beta & Portfolio Kit — `A6` + `A8` + `A1`):**
   - Implement clean `translate()` boundary returning SQL, bound params, referenced tables/columns, `p_abstain`, `seq_mean_prob`, and structured refusal/compiler reasons (defaulting to preview; read-only + allowlists for optional execution).
   - Measure **standalone ONNX-only RSS** (without importing PyTorch) and upgrade the browser WASM demo from `v1.1` to the **`20.97 MB` `P3a_H11_v12`** bundle with SHA-256 model card, SQL Support Matrix (`A4`), license/redistribution inventory, and clean-venv smoke test.
   - Audit & eliminate the top `compile_err:CompileError` failure modes discovered on greedy ONNX decoding (`81` Spider / `381` BIRD) and clarify `"false_refusal_or_empty"` vs. `"compile_error"` in `analyze_a4_grammar_coverage.py`.
   - Record the personal offline walkthrough (`A1`: 1 pass, 1 real failure, 1 refusal).
2. **Phase 13 (`P2` Controlled Paper Study — `A10` + `A11` + `A12`):**
   - Diagnose the legacy `0%` direct-SQL control, then run the **36-run matched-backbone pilot** (`Raw SQL`, `SQL+Copy`, `Constrained SQL+Copy`, `Pointer-IR` × `~5M`, `~19M`, `~75M` × `3` seeds).
   - Construct and freeze **fresh independent holdout domains** (`A11`) with domain- and semantic-family-clustered paired bootstrap CIs + Spider distilled test-suite evaluation (`F4`).
