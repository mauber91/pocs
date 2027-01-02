# Tiny Schema-Conditioned English-to-SQL: Final Research Report (v2 Capstone)

**Status:** Final Capstone Report (One-Shot Sealed Test Completed) · **Date:** `2026-12-30`  
**Repository:** `tiny-text-to-sql/` · **Full Auditable Lab Log:** [`journal/001`–`014`](../journal/README.md)  
**Design Lineage:** [v1 Brief](../README.md) · [v1 Experiments](../EXPERIMENTS.md) · [v2 Proposal](README.md) · [Pointer-IR Spec](IR_SPEC.md) · [Architectures & Param Math](ARCHITECTURES.md)

---

## Abstract

Can a specialized neural semantic parser weighing **10–22 MB on disk** — small enough to cache inside a web browser tab and execute locally in WebAssembly in **~10–25 ms** with zero backend — accurately translate natural English into executable SQLite queries over **strictly unseen relational schemas**?

Across 14 sequential lab-journal milestones, we designed a deterministic **Pointer-IR + Foreign-Key Steiner-Tree Compiler** (v1.0 → v1.1), a relation-aware **ELECTRA + RAT-SQL + Grammar-Masked Pointer Decoder** architecture, and a **three-stage distillation & compositional upgrade pipeline** (`H6` teacher paraphrasing from `26.4B` `Inkling-2-Mini`, tokenizer-agnostic soft-logit KD down to `5.23M` parameters, and `H7` compositional `H3` primitives + balanced abstention). We evaluated the entire `0M → 26.4B` frontier on three strict testbeds: **(1) Official Spider & Spider-Syn Dev** executed against all 20 real `.sqlite` databases (`n=583` / `570`, plus paired `n=150`), **(2) a live zero-backend Chrome WebAssembly demo** (`onnxruntime-web` + `sql.js`), and **(3) a one-shot unsealed held-out test set** (`test_sealed.jsonl`, `n=306` across 3 unseen domains: `agriculture`, `conference`, `sports_league`, with 2,000-resample 95% bootstrap CIs).

**Key empirical findings:**
1. **Direct SQL collapses below 30M on unseen schemas (`0.0%` sealed-test exec for `28M` `P1`), whereas Pointer-IR unlocks the tiny regime:** even a **`5.23M`** from-scratch Pointer-IR model (`S1`) reaches **`50.4%`** sealed-test executable accuracy (`+11.9 pp` over `29.2M` `P2` trained from scratch).
2. **A `21.39 MB` pure-CPU ONNX INT8 specialist (`P3a_H7`, `18.86M`, `12.7–14.6 ms` p50 CPU) reaches `98.8%` of a `26.4B` LLM's sealed-test executable accuracy and `83.8%` of its official Spider SQLite execution accuracy — at `~787×` smaller size and `~734–848×` faster latency:**
   - **Sealed Test (`n=306`, 3 unseen domains):** `P3a_H7` INT8 CPU achieves **`70.6%` overall `[65.4, 75.5]` / `66.7%` exec `[61.1, 72.6]`** in **`12.7 ms`** vs. `Inkling-2-Mini` (`26.4B`, `16.45 GiB`) at **`73.2%` overall `[68.3, 78.1]` / `67.5%` exec `[61.5, 73.4]`** in **`10,764 ms`**.
   - **Official Spider Dev (20 real `.sqlite` DBs):** `P3a_H7` INT8 CPU achieves **`65.35%` full EX** (`65.87%` Beam-4) and **`65.33%` paired-150 EX** vs. `Inkling-2-Mini`'s **`78.00%` paired-150 EX** (`10,716 ms`), while `S4_H7` (**`14.95 MB`**, **`9.4–10.0 ms`** CPU) achieves **`57.46%` full EX** (`58.66%` Beam-4).
3. **Where tiny specialists tie/beat `26.4B` vs. where scale still wins:** On `test_sealed.jsonl`, `21.39 MB` `P3a_H7` **beats `26.4B` `Inkling-2-Mini`** on seen-skeleton unseen-domain queries (`72.4%` vs `68.6%`), conversational phrasing (`85.7%` vs `73.8%`), and terse synonyms (`33.3%` vs `32.1%`), and `10.56 MB` `S2` (`6.4 ms`) reaches `71.6%` overall / `68.2%` exec. Conversely, **`26.4B` scale still clearly wins on out-of-distribution compositional SQL skeletons (`H3`: `61.9%` vs `38.1%` for `P3a_H7`)** and **zero-shot cross-domain synonym robustness on Spider-Syn (`75.3%` vs `45.3%–55.1%`)**.
4. **In-browser proof:** Both `S4_H7` (`14.95 MB`) and `P3a_H7` (`21.39 MB`) execute 100% locally in Chrome (`WASM SIMD`, 4 threads) with **100% bit-for-bit Python-to-JS parity (`30/30` queries, `287` grammar-mask steps)** in **`16.9–23.4 ms`** end-to-end (including `sql.js` execution) and **`99.93–99.95%` abstention** on write-OOS and cross-schema queries.

---

## 1. Research Questions & Hypothesis Verdict Matrix

Every hypothesis formulated in [v1 (`README.md`)](../README.md), [v2 (`v2/README.md`)](README.md), and Phase 4 (`H7`) was tested with falsifiable gates and negative results preserved verbatim:

| ID | Hypothesis | Outcome | Key Quantitative Evidence |
| --- | --- | --- | --- |
| **H1 / H1-v2** | Compact Pointer-IR + deterministic FK Steiner-tree compiler + EBNF grammar mask dominates direct SQL below `30M` on unseen schemas. | **Strongly Confirmed** | On `test_sealed.jsonl`: `28M` Direct-SQL (`P1`) scores **`0.0%`** exec (`8.8%` overall); `29M` Pointer-IR (`P2`) scores **`38.5%`** exec (`42.5%` overall); `5.23M` Pointer-IR (`S1`) scores **`50.4%`** exec (`55.6%` overall). Compiler v1.1 achieves **`97.60%`** Spider / **`98.60%`** Spider-Syn Tier-1 SQLite oracle fidelity. |
| **H2** | Schema-relation biases (`RAT-SQL`) + compact Pointer-IR avoid catastrophic failure on unseen schemas, while `INT4` quantization hits a cliff on tiny models whereas dynamic `INT8` is lossless. | **Confirmed (Nuanced)** | Naive FP32→INT4 suffered severe accuracy cliffs (`-10` to `-30+ pp`), whereas **pre-split Q/K/V ONNX dynamic `INT8`** shrunk `P3a` (`74.77 → 21.39 MB`) and `S4` (`51.75 → 14.95 MB`) with **~0 pp loss** (on `test_sealed`, `P3a_H7` INT8 CPU `70.6%` slightly edged PyTorch FP32 `69.9%`). Meanwhile, `Step 1A` (`AuxLink + 45% RATDrop`) was a **negative result** (`-1.0` to `-1.6 pp` on Spider), proving pretraining + data beat extra encoder regularization at `19M`. |
| **H3** | Held-out compositional SQL skeletons generalize cleanly without explicit compositional coverage. | **Falsified (Pre-H7) → Partially Rescued (`H7`)** | Pre-H7 models stalled at **`7.1%–16.7%`** on unseen skeletons (`val_unseen_skeleton` & `test_sealed` H3), even after `5,197` `Inkling` paraphrases (`H6`). Adding **`770` distinct compositional training primitives (`C01–C07`)** jumped `P3a_H7` **`16.7% → 58.89%`** on `val_unseen_skeleton` (`+42.2 pp`) and **`7.1% → 38.1%`** (`5.4×`) on `test_sealed` unseen-domain H3 — still trailing `26.4B` `Inkling` (`61.9%`). |
| **H5** | Below `30M`, pretrained lexical encoders (`ELECTRA-small` / `MiniLM`) dramatically outperform matched from-scratch models on natural human phrasing & synonyms. | **Strongly Confirmed** | `18.86M` `P3a` (pretrained ELECTRA) beat `29.2M` `P2` (from scratch) by **`+23.8 pp`** on Spider EX (`58.8%` vs `34.3%`), **`+25.9 pp`** on Spider-Syn EX (`45.1%` vs `19.1%`), and **`+22.9 pp`** on `test_sealed` overall (`65.4%` vs `42.5%`). Pruning ELECTRA from 12L → 2L (`S2`, `9.12M`) still retained `+37.7 pp` paraphrase advantage over `5.23M` from-scratch `S1`. |
| **H6** | Teacher paraphrase distillation (`Inkling-2-Mini` `26.4B` → `5,197` verified rewrites) shifts the tiny frontier more than parameter scaling alone. | **Strongly Confirmed** | Within fixed `18.86M` (`21.39 MB`), `H6` boosted `val_unseen_paraphrase` **`46.35% → 64.81%`** (`+18.5 pp`), Spider-Syn IR-EM **`42.11% → 47.02%`**, and sealed-test `style_C_synonym` **`23.8% → 42.9%`**, letting `13.07M` `S4` (`14.95 MB`) match/beat `34.76M` `P3b` (`MiniLM`). |
| **H7** | Co-optimizing Compiler v1.1 (`VIA @T*` + `TEXT COLLATE NOCASE`), `770` compositional `H3` primitives, and `750` balanced abstention negatives breaks all three Phase 3 ceilings simultaneously. | **Confirmed (w/ Documented Calibration Trade-Off)** | Spider Tier-1 oracle ceiling rose **`92.11% → 97.60%`**; `P3a_H7` (`21.39 MB` CPU) rose **`57.29% → 65.35%`** full Spider EX (`65.33%` paired-150 = `83.8%` of `26.4B` LLM), **`16.7% → 58.89%`** `val_unseen_skeleton`, **`7.1% → 38.1%`** sealed H3, and **`99.93–99.95%`** refusal on OOS/cross-schema probes. Trade-off: `22–28` false abstentions on terse `style_C_synonym` sealed queries (matching `Inkling`'s own `19` false abstentions on the same terse slice). |

---

## 2. System Architecture & Engineering Stack

### 2.1 Pointer-IR v1.1 & Deterministic Compiler
Rather than emitting free-form SQL strings (which forces sub-`30M` models to spell arbitrary unseen identifiers and plan multi-hop `JOIN ON` clauses), models emit a compact grammar-constrained **Pointer-IR** sequence:
- **Schema-indexed pointers:** `@T0..@T11` (tables), `@C0..@C99` (columns), and question token spans `LIT_SPAN start end` (plus typed literal fallbacks) for parameterized `?` SQLite bindings — eliminating identifier hallucination and SQL injection by construction.
- **Deterministic FK Steiner-tree join synthesis (`compiler.py` & `web-demo/engine/compiler.js`):** Given referenced columns plus optional **`VIA @T*`** existential join constraints (added in Compiler v1.1, Entry #013), the compiler computes the minimum connecting foreign-key Steiner tree and emits canonical `INNER JOIN ... ON` clauses.
- **Implicit `GROUP BY` & Case-Insensitive `TEXT` Predicates:** Aggregate projections derive `GROUP BY` deterministically; `TEXT` `EQ`/`NEQ` filters append `COLLATE NOCASE` (v1.1), closing Spider casing mismatches without extra decoder tokens.
- **Incremental EBNF Grammar Mask (`grammar_mask.py` & `grammar_mask.js`):** Masks every illegal token logit at every decode step, guaranteeing **`100%` syntactically valid** IR output (verified bit-for-bit across `30/30` queries and `287` steps between Python and browser JS).
- **Explicit Calibrated Abstention Head:** Predicts `p(abstain)` alongside `<ABSTAIN_OOS>` (writes, DDL, window functions, out-of-grammar constructs) and `<ABSTAIN_AMBIG>` (cross-schema mismatches or ungrounded columns), tunable at runtime via threshold `τ` (default `τ=0.85`).

### 2.2 Neural Architecture & Size Ladder (`5.23M → 34.76M`)
All tiny champions share the **Pretrained/Pruned Encoder + RAT-SQL Relation Bias + Pointer Decoder** blueprint:
- **Encoder:** `google/electra-small-discriminator` (`256`-dim hidden, `128`-dim factorized WordPiece embeddings), either full `12L` (`P3a`, `18.86M` total) or layer-pruned to `6L` (`S4`, `13.07M`), `4L` (`S3`, `10.70M`), or `2L` (`S2`, `9.12M`), plus a from-scratch factorized `4L` student (`S1`, `5.23M`, `8k` vocab) and `MiniLM-L6` (`P3b`, `34.76M`).
- **Schema Relation Layer:** `2L` (or `1L` in `S1`/`S2`) RAT-SQL self-attention layers injecting exact/partial token-to-column match features, table-column ownership, and PK/FK graph edges.
- **Pointer Decoder:** `2L–3L` causal decoder with bilinear pointer heads over encoded schema nodes (`@T*`, `@C*`) and question tokens (`LIT_SPAN`).
- **Lossless Pre-Split ONNX INT8 Packaging:** Splitting fused Q/K/V projections before `onnxruntime.quantization.quantize_dynamic` (`QUInt8` weights + `FP16` tiny pointer heads + `0.68 MB` WordPiece vocab) yields complete self-contained CPU/WASM bundles at **`10.56 MB` (`S2`)**, **`14.95 MB` (`S4_H7`)**, and **`21.39 MB` (`P3a_H7`)**.

---

## 3. Capstone Results: One-Shot Sealed Test (`test_sealed.jsonl`)

On `2026-12-30`, `data/synthetic_v2/test_sealed.jsonl` (`306` rows: `252` executable + `54` abstain across **3 strictly unseen domains** — `agriculture`, `conference`, `sports_league` — spanning `pair_2`, `chain_3`, `chain_4`, and `star_4` FK topologies, three phrasing styles `A`/`B`/`C`, and `42` held-out compositional `H3` skeletons) was unsealed **once** with zero subsequent tuning. All 17 models (`0M → 26.4B`) were graded via 3-fixture SQLite execution equivalence with 2,000-resample 95% bootstrap CIs ([`sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json)):

| Model | Params / Bundle | Overall (`n=306`) [95% CI] | Exec (`n=252`) [95% CI] | Abstain (`n=54`) | Seen Skel (`n=210`) | Unseen H3 (`n=42`) | Formal A (`n=84`) | Conv B (`n=84`) | Synonym C (`n=84`) | FA / FC | p50 Latency |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P0_Heuristic_0M` | `0M` (rules) | `44.4%` `[38.9, 50.0]` | `32.5%` `[27.0, 38.1]` | `100.0%` | `33.8%` | `26.2%` | `54.8%` | `34.5%` | `8.3%` | `0 / 0` | `0.3 ms` |
| `P1_DirectSQL_28M_Scratch` | `28.0M` FP32 | `8.8%` `[5.9, 12.1]` | **`0.0%`** `[0.0, 0.0]` | `50.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 27` | `100.6 ms` |
| `P2_PointerIR_29M_Scratch` | `29.2M` FP32 | `42.5%` `[36.9, 48.4]` | `38.5%` `[32.5, 44.4]` | `61.1%` | `46.2%` | `0.0%` | `66.7%` | `41.7%` | `7.1%` | `0 / 21` | `34.7 ms` |
| `S1_Scratch_5M_KD` | `5.23M` FP32 | `55.6%` `[50.0, 61.1]` | `50.4%` `[44.4, 56.4]` | `79.6%` | `58.6%` | `9.5%` | `77.4%` | `58.3%` | `15.5%` | `0 / 11` | `26.3 ms` |
| **`S2_9M_ONNX_INT8_CPU`** | **`10.56 MB` CPU** | **`71.6%`** `[66.3, 76.8]` | **`68.2%`** `[62.3, 73.8]` | `87.0%` | **`80.5%`** | `7.1%` | `77.4%` | `78.6%` | **`48.8%`** | `3 / 7` | **`6.4 ms`** |
| `S3_PrunedEL_11M_KD` | `10.70M` FP32 | `69.9%` `[64.4, 75.2]` | `63.5%` `[57.5, 69.4]` | `100.0%` | `73.3%` | `14.3%` | `78.6%` | `69.0%` | `42.9%` | `5 / 0` | `27.9 ms` |
| `S4_PrunedEL_13M_KD` (pre-H7) | `13.07M` FP32 | `70.6%` `[65.0, 75.5]` | `64.7%` `[59.1, 70.6]` | `98.2%` | `75.2%` | `11.9%` | `83.3%` | `67.9%` | `42.9%` | `2 / 1` | `29.5 ms` |
| **`S4_H7_13M_ONNX_INT8_CPU`** | **`14.95 MB` CPU** | `64.4%` `[58.8, 69.6]` | `56.8%` `[50.4, 62.7]` | **`100.0%`** | `63.8%` | `21.4%` | `75.0%` | `69.0%` | `26.2%` | `24 / 0` | **`8.1 ms`** |
| `P3a_Before_19M_ELECTRA` | `18.86M` FP32 | `65.4%` `[59.8, 70.9]` | `61.1%` `[55.2, 67.1]` | `85.2%` | `71.0%` | `11.9%` | `82.1%` | `77.4%` | `23.8%` | `16 / 8` | `27.9 ms` |
| `P3a_H6_19M_ONNX_INT8_CPU` | `21.39 MB` CPU | `66.0%` `[60.5, 71.2]` | `62.3%` `[56.4, 68.2]` | `83.3%` | `73.3%` | `7.1%` | `76.2%` | `67.9%` | `42.9%` | `0 / 9` | `12.4 ms` |
| **`P3a_H7_19M_ONNX_INT8_CPU`** | **`21.39 MB` CPU** | **`70.6%`** `[65.4, 75.5]` | **`66.7%`** `[61.1, 72.6]` | `88.9%` | `72.4%` | **`38.1%`** | `81.0%` | **`85.7%`** | `33.3%` | `28 / 6` | **`12.7 ms`** |
| `P3b_PointerIR_35M_MiniLM` | `34.76M` FP32 | `67.0%` `[61.4, 72.2]` | `66.7%` `[60.7, 72.2]` | `68.5%` | `77.1%` | `14.3%` | `82.1%` | `77.4%` | `40.5%` | `0 / 17` | `30.9 ms` |
| **`Inkling_2_Mini_26.4B`** | **`16,845 MB` GB10** | **`73.2%`** `[68.3, 78.1]` | **`67.5%`** `[61.5, 73.4]` | **`100.0%`** | `68.6%` | **`61.9%`** | **`96.4%`** | `73.8%` | `32.1%` | `19 / 0` | `10,764.2 ms` |

![One-Shot Sealed Test Capstone](../results/charts/09_sealed_test_capstone.png)

### Three Subtle Scientific Insights Surfaced by the Sealed Test
1. **Statistically overlapping accuracy from `10.6 MB` to `26.4B` on unseen-domain schemas — with completely different strength profiles:** `P3a_H7` (`21.39 MB` CPU, `12.7 ms`) sits within `2.6 pp` overall (`70.6%` vs `73.2%`) and `0.8 pp` executable (`66.7%` vs `67.5%`, **`98.8%` of LLM**) of `26.4B` `Inkling-2-Mini`. Remarkably, `P3a_H7` beats `Inkling-2-Mini` on conversational queries (`85.7%` vs `73.8%`), seen skeletons (`72.4%` vs `68.6%`), and terse synonyms (`33.3%` vs `32.1%`), whereas `Inkling` dominates formal SQL-like prompts (`96.4%` vs `81.0%`) and unseen compositional `H3` skeletons (`61.9%` vs `38.1%`).
2. **Why `S2` (`10.56 MB`) ties `P3a_H7` on `test_sealed` yet trails by `-24.2 pp` on real Spider:** `S2` was trained pre-`H7` without cross-schema negatives, so it rarely falsely abstains (`fa=3`) on terse `style_C_synonym` unseen-domain prompts (`48.8%`), letting it hit `71.6%` overall on `test_sealed`. However, `S2` collapses to `7.1%` on `H3` unseen skeletons, `41.17%` on real Spider Dev EX, and `0–1%` on cross-schema refusal. By contrast, `P3a_H7` is the true all-around champion across **both** real Spider (`65.35%` EX) and sealed unseen domains (`70.6%` overall, `38.1%` H3, `92–99.9%` refusal).
3. **Even `26.4B` `Inkling-2-Mini` had `19` false abstentions — all 19 on `style_C_synonym`:** This confirms that a substantial fraction of `H7`'s `22–28` false abstentions on `style_C_synonym` arise from genuinely under-specified terse synonym phrasing rather than pure calibration misfit.

---

## 4. Official Spider & Spider-Syn Real SQLite Execution Frontier

To eliminate any synthetic-data optimism, all models were executed against all **20 official Spider dev `.sqlite` databases** (`105.68 MB`, SHA-256 verified in [`data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json)) on the full Tier-1 slice (`n=583` Spider Dev, `n=570` Spider-Syn Dev) and an apples-to-apples paired `n=150` slice against `Inkling-2-Mini` ([`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json)):

| Model | Bundle / Size | Spider Dev Full EX (`n=583`) | Spider-Syn Full EX (`n=570`) | Paired-150 Spider EX | Paired-150 Syn EX | Median Latency (p50) | Cross-Schema Refusal |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Tier-1 Oracle Ceiling (v1.0 → v1.1)* | *Compiler* | *`92.11% → 97.60%`* | *`93.16% → 98.60%`* | *`93.33% → 98.0%+`* | *`94.67% → 98.6%+`* | *—* | *—* |
| `P0_Heuristic_0M` | `0 MB` | `21.27%` | `13.86%` | `18.67%` | `8.67%` | `0.4 ms` | — |
| `P2_Scratch_29M` | `~117 MB` FP32 | `34.31%` | `19.12%` | `34.00%` | `16.67%` | `35.4 ms` | — |
| `S1_Scratch_5M_KD` | `~21 MB` FP32 | `36.02%` | `22.63%` | `32.67%` | `18.00%` | `71.6 ms` | — |
| `S2_9M_ONNX_INT8_CPU` | **`10.56 MB` CPU** | `41.17%` | `31.05%` | `40.00%` | `28.67%` | **`7.1 ms`** | `~1%` |
| `P3b_MiniLM_35M` | `~139 MB` FP32 | `53.86%` | `37.89%` | `50.00%` | `33.33%` | `27.7 ms` | — |
| `S4_13M_ONNX_INT8_CPU` (pre-H7) | **`14.95 MB` CPU** | `53.86%` | `42.63%` | `53.33%` | `38.67%` | `10.0 ms` | `0–1%` |
| `P3a_H6_19M_ONNX_INT8_CPU` | `21.39 MB` CPU | `57.29%` | `47.19%` | `52.67%` | `40.00%` | `14.8 ms` | `1%` |
| **`S4_H7_13M_ONNX_INT8_CPU`** | **`14.95 MB` CPU** | **`57.46%`** (`58.66%` B4) | **`45.61%`** (`47.19%` B4) | **`55.33%`** | `40.00%` | **`9.4–10.0 ms`** | **`84–99%`** |
| **`P3a_H7_19M_ONNX_INT8_CPU`** | **`21.39 MB` CPU** | **`65.35%`** (`65.87%` B4) | **`51.40%`** (`55.09%` B4) | **`65.33%`** (`83.8%` LLM) | **`45.33%`** (`52.0%` B4) | **`14.5–14.6 ms`** | **`92–94%`** (`99.9%` probes) |
| **`Inkling-2-Mini (26.4B)`** | `16,845 MB` GB10 | *—* | *—* | **`78.00%`** | **`75.33%`** | `10,716 ms` | *—* |

![Phase 4 H7 Breakthrough](../results/charts/08_h7_ceiling_breakthrough.png)

---

## 5. Live Zero-Backend Browser Verification (`web-demo/`)

To prove the `<30 MB` target is not merely a desktop-CPU benchmark, we built a self-contained browser application ([`web-demo/`](../web-demo/)) running `onnxruntime-web` (`WASM SIMD`, 4 threads via COOP/COEP headers) + `sql.js` (SQLite compiled to WebAssembly) + a pure-JS port of the WordPiece tokenizer, schema encoder, incremental EBNF grammar mask, and Compiler v1.1:
- **Bit-for-bit Python-to-JS parity:** `30/30` (`100%`) across `287` decode steps (`node web-demo/parity_test.mjs`).
- **Live Chrome verification (Entries #011–#013):** Zero console/page errors; `0` `.onnx` bytes fetched until user model load (then cached locally in Cache API); warm end-to-end local latency **`16.9–23.4 ms`** (`S4_H7` `14.95 MB` / `P3a_H7` `21.39 MB`), including live SQLite row rendering and inline bound-parameter inspection (`?1 = 5`).
- **Live safety verification:** `"Delete all singers older than 50."` cleanly refuses as `ABSTAIN_OOS` (`p=99.95%`), `"pets that are over 5kg"` on `concert_singer` cleanly refuses as `ABSTAIN_AMBIG` (`p=99.93%`), while `"pets that are over 5kg"` on `pets_1` executes cleanly (`p=0.06%`) and returns live rows.

---

## 6. Limitations, Threats to Validity & Future Directions

1. **Tier-1 SQL Envelope (`~56%` of Spider Dev):** Pointer-IR v1.1 targets single-block `SELECT` queries with aggregates, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `DISTINCT`, and multi-hop `INNER JOIN`s (including existential `VIA @T*` joins) on schemas with `≤12` tables / `≤100` columns. Nested subqueries (`IN`/`NOT IN`), `EXCEPT`/`INTERSECT`/`UNION`, `LEFT OUTER JOIN`, and wide 50+ table enterprise schemas remain outside Tier-1 and require a Tier-2 IR extension plus a RESDSQL-style schema pruner.
2. **Compositional `H3` Gap (`38.1%` vs `61.9%` on Sealed Unseen Domains):** `H7` achieved a `5.4×` jump on sealed `H3`, yet `26.4B` `Inkling-2-Mini` still leads by `+23.8 pp`. Further closing this gap likely requires structured grammar-guided data synthesis or multi-step neural-symbolic tree decoding (e.g., SmBoP-style bottom-up decoding) rather than scaling training steps alone.
3. **Spider-Syn Lexical Gap & Zero-Byte Synonym Augmentation *(Preferred over Engram `RQ6` / `H4`)*:** Even after `5,197` teacher paraphrases and `16,350` schemas (`H9`/`H10`), unseen domain synonyms still drop `P3a_H9_GRPO` by `-11.0 pp` (`76.8% → 65.8%`) and `M4_UltraBERT_150M_GRPO` by `-13.4 pp` (`80.6% → 67.2%`), compared to only `-2.7 pp` for `26.4B` `Inkling-2-Mini`.
   - **Preferred experiment (`E8c`, `0 MB` extra inference cost):** Generate schema-grounded synonym paraphrases across Spider Train + BIRD Train + Gretel (our `18,693` external `H9` rows currently have *zero* synonym augmentation), teaching the encoder lexical invariance without bloating model size.
   - **Why hashed n-gram Engram (`RQ6` / `H4`) is demoted to an optional negative-control ablation:** Static hashed 2-gram / 3-gram input tables only memorize *seen* surface phrases (failing on truly unseen Spider-Syn synonyms like `"singers" → "vocalists"`) while adding `10–30+ MB` of sparse weights to a `21.4 MB` browser bundle. **Output-side** n-gram tables over SQL actions/keywords remain explicitly rejected as redundant with our 54-token Pointer-IR + EBNF grammar mask (`100%` syntax validity, `100%` `H3`, `92.1%` Beam-8 Oracle; only revisit SQL keyword n-grams as a speculative decoding draft cache for raw-SQL `T5Gemma 2`).
   - **Success gate:** `≥ +3.0 pp` gain on Official Spider-Syn EX and `≥ +5.0 pp` on `val_unseen_paraphrase` at **`0 MB`** extra model size, with strictly zero Spider Dev peeking.
4. **Abstention Precision vs. Terse Prompts:** Cross-schema safety training (`92–99.9%` refusal on mismatched DBs) introduced `22–28` false abstentions on terse `style_C_synonym` sealed queries (mirroring `Inkling`'s `19` false abstentions). Interactive clarification UX or per-deployment `τ` calibration remains important for terse user inputs.
5. **Single-Seed Training:** Most frontier checkpoints were trained with a single fixed seed (`seed=42`) due to compute focus on architectural breadth; bootstrap 95% CIs capture evaluation sampling variance, not training-seed variance.
6. **Future Encoder-Decoder & Zero-SDK Standard-HF Sibling Track (`v3` — `T5Gemma 2` / Small Causal `DDL + Question → SQL`):**
   - **Motivation:** Our Pointer-IR champions (`P3a_H9_GRPO` `21.4 MB` & `M4_UltraBERT_150M_GRPO` `227 MB W4A32`) require a thin SDK (or HF `trust_remote_code=True`) for RAT-SQL graph construction, grammar masking, and deterministic SQL compilation. A separate **zero-SDK sibling release** trained on stock HF architectures (plain-text `CREATE TABLE ...` DDL + matched value hints + English → raw SQL text via standard `model.generate()`) would work out of the box with stock `transformers` (no `trust_remote_code`), `vLLM`, `llama.cpp`, `Ollama`, and `Transformers.js`, while unlocking full Tier-2 SQL (`LEFT JOIN`, nested subqueries, `UNION`/`INTERSECT`/`EXCEPT`, window functions, Postgres/MySQL dialects).
   - **Slated candidates (prioritized before SDK packaging):** Google's **`T5Gemma 2`** (`google/t5gemma-2-270m-270m`, `~370M` tied-embedding Gemma 3 encoder-decoder, gated on HF) and `T5Gemma-Small` (`~310M`) trained with SFT + Execution-Verified GRPO (`RLVR`) on our `16,350`-schema corpus (plus Tier-2 SQL examples), paired with fast **zero-shot / few-shot baselines** from modern 2025/2026 `0.6B–2B` open causal models (**`Qwen3.5-0.8B` / `Qwen3.5-2B`**, **`Qwen3-0.6B` / `Qwen3-1.7B`**, **`Gemma 3 1B` / `Gemma 4 E2B`**, **`LiquidAI LFM2-1.2B`**) rather than redundantly fine-tuning a causal LLM from scratch.
   - **Head-to-head benchmark gate:** Measure exact Pareto trade-offs vs. our `21.4 MB` & `227 MB` Pointer-IR champions across (a) Official Spider Dev & Spider-Syn EX (both Tier-1 and full `n=1,034` Spider Dev), (b) quantized disk footprint & pure-CPU latency, (c) hallucination / invalid-SQL / column-mismatch rate without grammar masking (and optional SQL-keyword n-gram speculative decoding speedup), and (d) cross-schema refusal safety.

---

## 7. Reproducibility & Artifact Index

### Reproducing Verification & Charts
```powershell
# Run full unit & compiler v1.1 test suite (24/24 tests)
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Verify 100% Python-to-JS parity (30/30 queries, 287 grammar-mask steps)
node web-demo\parity_test.mjs

# Regenerate all 8 publication charts from saved JSONs
.venv\Scripts\python.exe scripts\generate_charts.py

# Launch local zero-backend WebAssembly demo at http://127.0.0.1:4173
Set-Location web-demo; node serve.mjs
```

### Complete Artifact Map
- **Charts (`results/charts/`):**
  - `01_synthetic_before_after.png` — Synthetic v2 pilot & `H6` before/after vs `Inkling-2-Mini`
  - `02_spider_and_error_reduction.png` — Spider / Spider-Syn IR-EM & error taxonomy breakdown
  - `03_size_latency_pareto.png` — Parameter count & latency Pareto frontier (`0M → 26.4B`)
  - `04_quantization_and_calibration.png` — INT4 cliff vs lossless pre-split ONNX INT8 & abstention calibration
  - `05_downward_size_frontier.png` — `5.23M → 18.86M` soft-logit KD ladder & `10.6 / 15.0 / 21.4 MB` CPU bundles
  - `06_spider_real_execution_accuracy.png` — Official 20-DB Spider & Spider-Syn real SQLite EX vs `26.4B` LLM
  - `08_h7_ceiling_breakthrough.png` — Phase 4 (`H7`) triple ceiling breakthrough (`P3a_H7` & `S4_H7`)
  - `09_sealed_test_capstone.png` — One-shot `test_sealed.jsonl` (`n=306`) capstone with 95% bootstrap CIs
- **Key Result JSONs (`data/results/`):** [`sealed_test_capstone_results.json`](../data/results/sealed_test_capstone_results.json), [`spider_real_exec_results.json`](../data/results/spider_real_exec_results.json), [`h7_upgrade_results.json`](../data/results/h7_upgrade_results.json), [`p3a_h7_onnx_report.json`](../data/results/p3a_h7_onnx_report.json), [`s4_h7_onnx_report.json`](../data/results/s4_h7_onnx_report.json), [`size_frontier_results.json`](../data/results/size_frontier_results.json).
- **Lab Journal:** Entries [`001`](../journal/001-phase1-pointer-ir-compiler-and-decision-gate-1.md) through [`015`](../journal/015-phase5-h8-value-grounding-and-execution-verified-grpo.md) indexed in [`journal/README.md`](../journal/README.md).

---

## Addendum — Phase 5 (`H8`): Live SQLite Value Grounding + Execution-Verified GRPO (`RLVR`) (`2026-12-30`)

*Added post-capstone without touching `test_sealed.jsonl` (which remains frozen as the v2 capstone benchmark).*

Testing whether a `<25 MB` model can close the remaining gap toward `75–85%` on **real unseen official Spider Dev DBs** with **`0.00 MB` extra model weight size**, we extracted all **`131` Spider Train `.sqlite` databases** (strictly disjoint from the `20` Spider Dev DBs), built a `<2 ms` SQLite Value Grounding engine (`tiny_text_to_sql/value_grounding.py` + `web-demo/engine/value_grounding.js`, injecting matched DB cell values, enum hints, and 2 RAT-SQL value-match edges `+64 bytes`), and trained a 3-stage pipeline (`scripts/train_h8_value_rlvr.py`):

| Model (All `0.00 MB` Size Increase) | Disk Bundle (INT8 CPU) | Spider Dev EX (`n=583`) Greedy / B4 / EG-B4 | Spider-Syn EX (`n=570`) Greedy / B4 / EG-B4 | Unseen `H3` Skeletons | Unseen Schemas (`val`) | Cross-Schema Safety (`xSynth`/`xSpider`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H7` (v2 baseline) | `21.39 MB` | `65.4%` CPU / `65.9%` B4 / `68.1%` EG | `51.4%` CPU / `55.1%` B4 / `57.9%` EG | `58.9%` | `75.0%` (`69.9%` ex) | `94% / 92%` |
| `P3a_H8_SFT` (+Value Grounding) | `21.39 MB` | `68.1%` / `69.0%` / `70.2%` *(Orac4 `84.7%`)* | `56.3%` / `58.1%` / `60.4%` *(Orac4 `73.3%`)* | `67.8%` | `75.3%` (`71.1%` ex) | `92% / 87%` |
| **`P3a_H8_GRPO` (+RLVR)** | **`21.39 MB`** (`20.1 ms` CPU) | **`71.7%` CPU (`71.9%` GPU) / `73.4%` / `73.6%`** | **`56.0%` CPU (`56.5%` GPU) / `59.0%` / `61.4%`** | **`95.6%`** | **`76.3%`** (`71.1%` ex) | **`99% / 94%`** |
| **`S4_H8_13M_KD` (Distilled)** | **`14.95 MB`** (`11.4 ms` CPU) | **`62.3%` CPU (`62.8%` GPU) / `64.7%` / `66.9%`** | **`52.6%` CPU (`52.1%` GPU) / `54.2%` / `55.8%`** | **`90.0%`** | **`77.3%`** (`72.4%` ex) | **`99% / 92%`** |

![Phase 5 H8 Value Grounding and Execution-Verified GRPO](../results/charts/10_h8_value_grounding_rlvr.png)

- **Key Result:** Combining live SQLite Value Grounding with **Execution-Verified GRPO (`RLVR`)** pushed our **`21.39 MB`** pure-CPU/browser model to **`71.70%` Greedy INT8 CPU (`20.1 ms`) / `73.58%` EG-Beam-4** on official Spider Dev (`68.67%` paired-150 = **`88.0%` of `26.4B` `Inkling-2-Mini`**, with `83.4–84.7%` Beam-4 Oracle!), **`61.40%`** EG-Beam-4 on Spider-Syn, **`94–99%`** cross-schema refusal, and **`95.6%`** on unseen `H3` compositional skeletons (**beating `26.4B` `Inkling-2-Mini`'s `77.8%` by `+17.8 pp`**). Full audit in [Journal Entry `#015`](../journal/015-phase5-h8-value-grounding-and-execution-verified-grpo.md).

---

## Addendum — Phase 6 (`H9`): `16,300+` Real Schemas + GRPO + Bayesian `MBR+NE` (`2026-12-30`)

*Pushing our fixed **`21.39 MB`** (`18.86M`) architecture closer to `80%` on real unseen Spider Dev DBs with zero extra model bytes (`test_sealed.jsonl` remains frozen).*

We scaled training schema diversity **`108×`** (`~150 → 16,300+` distinct schemas) by converting **`18,693`** strictly leak-free Tier-1 Pointer-IR v1.1 examples (`2,761` **BIRD Train** across 56 enterprise DBs + `13,345` SQLite-execution-verified **Gretel** examples across 100 domains with `10,557` live cell-value DBs + `2,587` Spider-free **`sql-create-context`**; `2,763` Spider duplicates & `246` Spider-Dev schema overlaps stripped) into a `30,607`-row corpus, followed by 1-round Execution-Verified GRPO (`4,348` contrastive SQLite-graded groups, joint Synthetic selection gate `0.5 * val_unseen_schema + 0.5 * xSynth`) and an ablation of **zero-parameter Bayesian Execution Consensus (`MBR+NE` + Value Snapping)** vs. a **trained 20-feature MLP candidate reranker (`705` params)**:

| Model (`21.39 MB` Fixed Size) | Spider Dev EX (`n=583`) Gr / B8 / MBR+NE / RR | Spider Dev Paired-150 (`MBR+NE`) | Spider-Syn EX (`n=570`) Gr / B8 / MBR+NE / RR | Beam-8 Oracle (Dev / Syn) | Unseen `H3` Skeletons | Cross-Schema (`xSy`/`xSp`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H8_GRPO` (`~150` DBs) | `71.7%` CPU / `73.4%` / `74.6%` / `72.9%` | `68.7%` (`88%` LLM) | `56.0%` CPU / `59.3%` / `63.5%` / `61.1%` | `87.7% / 77.7%` | `95.6%` | `99% / 94%` |
| `P3a_H9_SFT` (`16.3k` DBs, pre-RL) | `71.0%` / `72.7%` / `73.6%` / `72.4%` | `68.7%` | `58.4%` / `61.2%` / `63.2%` / `62.6%` | `88.5% / 79.0%` | `95.6%` | `90% / 67%` |
| **`P3a_H9_GRPO` (`16.3k` DBs + RLVR)** | **`72.7%` CPU (`74.1%` GPU) / `75.8%` / `76.84%` / `76.84%`** | **`73.33%`** (**`94.0%` LLM!**) | **`59.1%` CPU (`60.0%` GPU) / `62.5%` / `65.79%` / `64.39%`** | **`89.37% / 79.47%`** | **`100.0%`** | **`100% / 92%`** |

![Phase 6 H9 Expanded Schemas and MBR Consensus](../results/charts/11_h9_expanded_schemas_mbr.png)

- **Headline Result:** At **`21.39 MB`** (`17.3 ms` pure-CPU INT8 Greedy, `~787×` smaller than `26.4B` `Inkling-2-Mini`), **`P3a_H9_GRPO`** reaches **`76.84%`** full official Spider Dev EX (**`73.33%`** paired-150 = **`94.0%` of `26.4B` `Inkling-2-Mini`'s `78.00%`**), **`65.79%`** full Spider-Syn EX (`+14.4 pp` over `P3a_H7`), **`100.0%`** unseen `H3` compositional skeletons, **`89.37%`** Beam-8 Oracle ceiling, and **`100% / 92%`** cross-schema safety — while proving that zero-parameter Bayesian `MBR+NE` generalizes better on unseen DBs than a train-fitted 20-feature tabular MLP reranker. Full audit in [Journal Entry `#016`](../journal/016-phase6-h9-16k-schemas-grpo-and-mbr-consensus.md).

---

## Addendum — Phase 7 (`H10`): Modern 2025/2026 Encoder Bake-Off + Execution-Verified GRPO + SwiGLU Weight-Only Quantization (`2026-12-31`)

*Breaking the `80%+` barrier on Official Spider Dev (`n=583`, 20 strictly unseen `.sqlite` databases) while establishing a 2-tier pure-CPU Pareto frontier (`test_sealed.jsonl` remains permanently frozen).*

We conducted a controlled 4-way modern encoder bake-off on the exact `30,607`-row / `16,350`-schema Value-Grounded Pointer-IR v1.1 corpus (strictly zero Spider Dev peeking; checkpoint selection on Synthetic v2 `val_unseen_schema + val_cross_synth` only): **`M1_EdgeCoder_31M`** (`knowledgator/EdgeCoder-31M`, DeBERTa-v2 ModernELECTRA, `36.51M`), **`M2_Ettin_32M`** (`jhu-clsp/ettin-encoder-32m`, ModernBERT, `37.36M`), **`M3_Ettin_68M`** (`jhu-clsp/ettin-encoder-68m`, ModernBERT, `80.39M`), and **`M4_UltraBERT_150M`** (`dmis-lab/UltraBERT-150M`, RoPE/SwiGLU, `163.37M`), followed by Execution-Verified **GRPO (`RLVR`)** on the compact (`M1_EdgeCoder_31M`) and overall (`M4_UltraBERT_150M`) winners and full pure-CPU ONNX benchmarking:

| Model (`H10` Bake-Off + `H9` Ref) | Params | Real CPU Bundle (incl. Tok) | Spider Dev EX (`n=583`) Greedy / Best | Spider Dev Orac8 | Spider-Syn EX (`n=570`) Greedy / Best | Unseen `H3` | Cross-Schema (`xSy`/`xSp`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`P3a_H9_GRPO` (Tier-1 Browser Champion)* | *`18.86M`* | *`21.39 MB` INT8 (`17.3 ms`)* | *`74.1%` (`72.7%` CPU) / `76.84%` MBR* | *`89.37%`* | *`60.0%` / `65.79%` MBR* | *`100.0%`* | *`100% / 92%`* |
| `M2_Ettin_32M` (SFT, ModernBERT) | `37.36M` | — | `66.72%` / `68.78%` B8 | `87.99%` | `48.25%` / `51.05%` B8 | `100.0%` | `94% / 76%` |
| `M3_Ettin_68M` (SFT, ModernBERT) | `80.39M` | — | `70.15%` / `71.87%` B8 | `86.45%` | `55.44%` / `57.19%` B8 | `100.0%` | `100% / 71%` |
| `M1_EdgeCoder_31M` (SFT → **GRPO**) | `36.51M` | `53.83 MB` INT8 (`22.2 ms`) | `68.95% → 71.36%` (`69.8%` CPU) / `73.07%` MBR | `88.16%` | `56.49% → 56.32%` / `61.75%` MBR | `100.0%` | `95% / 81%` |
| **`M4_UltraBERT_150M` (SFT → GRPO)** | **`163.37M`** | **`227.29 MB` W4A32 (`94.3 ms`)** / `630 MB` FP32 | **`76.16% → 79.07%` (`78.9%` W4 CPU) / `80.62%` B8!** | **`92.11%`** | **`61.75% → 64.56%` (`62.8%` W4 CPU) / `67.19%` B8** | **`100.0%`** | **`100% / 93%`** |

![Phase 7 H10 Modern Encoders Frontier](../results/charts/12_h10_modern_encoders_frontier.png)

- **Key Scientific Findings:**
  1. **`80%+` Unseen-DB Milestone Broken:** **`M4_UltraBERT_150M_GRPO`** (`163.37M`, `162×` smaller than `26.4B` `Inkling-2-Mini`) reaches **`80.62%` Compile-Verified Beam-8 EX** (`79.07%` Greedy, `92.11%` Beam-8 Oracle) on Official Spider Dev (`n=583`) and **`67.19%`** on Spider-Syn (`n=570`), with `100.0%` `H3` and `100%/93%` cross-schema safety.
  2. **2-Tier Local Pareto Frontier:** At `<45 MB` for browser/WebAssembly, **`P3a_H9_GRPO_19M` (`21.39 MB` INT8, `17.3 ms`, `76.84%` MBR+NE)** beats every 31M–80M modern contender (`EdgeCoder-31M`, `Ettin-32M`, `Ettin-68M`) at `2.5×–4×` smaller size because full global attention + compact 30.5k vocab + multi-stage curriculum outperforms alternating local sliding-window ModernBERT (`Ettin`) and `128k`-vocab `EdgeCoder`. At the desktop/local-edge tier, **`M4_UltraBERT_150M_GRPO` (`227.29 MB` W4A32, `94.3 ms` pure CPU)** delivers `78.90%` Greedy / `80.62%` Beam-8 EX (`114×` faster and `74×` smaller than `16.45 GB` `Inkling-2-Mini`).
  3. **SwiGLU Activation-Outlier Quantization Diagnosis & Fix + `E8b` Block-32 INT4 Embedding Compression (`103.54 MB`!):** Both naive per-tensor `QUInt8` (`25.39%` EX) and per-channel `QInt8` (`24.87%` EX) dynamic activation quantization (`W8A8`) catastrophically collapsed 24-layer SwiGLU `UltraBERT-150M`, whereas keeping activations in FP32 via ORT Block-32 **Weight-Only `W4A32`** (`MatMulNBitsQuantizer`) instantly recovered **`78.90%`** Greedy CPU EX (`-0.17 pp` vs FP32 `79.07%`) at `227.29 MB` (`94.3 ms` CPU p50). In follow-up **`E8b`** (`scripts/compress_ultrabert_embeddings.py`), compressing the untouched `144.00 MB` FP32 `Gather` embedding matrix to **Block-32 packed INT4** using 100% standard ONNX ops further shrank the entire bundle to **`103.54 MB`** (`6.1×` smaller than FP32 `629.95 MB`, `163×` smaller than `26.4B` `Inkling-2-Mini`) while preserving **`78.90%` Spider Dev EX**, **`64.04%` Spider-Syn EX (`+1.23 pp` over base W4A32)**, **`100.0%` IID**, **`79.67%` Unseen Schema**, and **`99.9 ms` CPU p50** (outperforming per-row INT8 `119.48 MB` / `78.39%` because 24 per-block scales isolate embedding outlier channels). Full audits in [Journal Entry `#017`](../journal/017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md) and [Journal Entry `#018`](../journal/018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md).

---

## Addendum — Phase 8 (`E9b`): Standing 4-Suite Benchmark (Full Spider 1.0, Spider-Syn, BIRD Dev & Spider 2.0-Lite) vs. Modern 2026 Zero-Shot LLMs (`2027-01-01`)

*Standing 4-suite local SQLite evaluation (`22,422` live read-only SQLite executions across `6` models; strictly `0%` dev peeking; `test_sealed.jsonl` untouched).*

We built a reusable 4-suite harness ([`tiny_text_to_sql/benchmarks.py`](../tiny_text_to_sql/benchmarks.py), [`scripts/eval_four_suites.py`](../scripts/eval_four_suites.py)) benchmarking our Track A neuro-symbolic champions head-to-head against four ungated 2026 open causal LLMs (**`Qwen/Qwen3.5-0.8B`**, **`LiquidAI/LFM2.5-1.2B-Instruct`**, **`Qwen/Qwen3.5-2B`**, and **`google/gemma-4-E2B-it`**) across **Full Spider 1.0 Dev (`n=1,034`)**, **Full Spider-Syn Dev (`n=1,034`)**, **Official BIRD Dev SQLite (`n=1,534`, 11 local DBs; `dev_20251106` + `mini_dev` `n=500`)**, and **Official Spider 2.0-Lite Local SQLite (`n=135`, 30 local DBs)**:

| Model (Track) | Params (`Real / Est. Q4 Size`) | Spider 1.0 Full (`1,034`) / Tier-1 (`583`) | Spider-Syn Full (`1,034`) / Tier-1 (`570`) | BIRD Dev (`1,534`) With-Ev *(Mini-500)* | BIRD Mini-500 No-Ev | Spider 2.0-Lite Local (`135`) | Valid SQL (Sp / BIRD / S2) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H9_GRPO_19M`** *(Track A · Value-Grounded)* | `18.86M` (`21.39 MB` INT8) | `49.71%` / **`76.84%`** | `41.39%` / **`65.79%`** | `10.56%` *(`6.8%`)* | `8.60%` *(`13.95%` full)* | `1.48%` (`2/135`) | `95.3% / 89.1% / 62.2%` |
| **`M4_UltraBERT_150M_GRPO`** *(Track A · Value-Grounded)* | `163.37M` (`103.54 MB` W4E4) | `51.93%` / **`80.62%`** | `44.20%` / **`67.19%`** | `18.12%` *(`11.8%`)* | `11.00%` *(`17.28%` full)* | `1.48%` (`2/135`) | `94.3% / 82.9% / 52.6%` |
| `Qwen3.5_0.8B_ZeroShot` *(Track B)* | `853.0M` (`~456 MB` Q4) | `36.75%` / `46.83%` | `27.27%` / `34.39%` | `10.95%` *(`8.0%`)* | `4.60%` | `0.00%` (`0/135`) | `69.4% / 44.2% / 9.6%` |
| `LFM2.5_1.2B_ZeroShot` *(Track B)* | `1,170.3M` (`~625 MB` Q4) | `31.62%` / `38.08%` | `24.37%` / `31.05%` | `6.26%` *(`5.0%`)* | `2.80%` | `0.00%` (`0/135`) | `60.0% / 29.9% / 12.6%` |
| `Qwen3.5_2B_ZeroShot` *(Track B)* | `2,213.2M` (`~1.18 GB` Q4) | `54.84%` / `62.61%` | `43.33%` / `51.23%` | `24.77%` *(`19.6%`)* | `9.60%` | `0.00%` (`0/135`) | `82.7% / 59.8% / 21.5%` |
| **`Gemma4_E2B_ZeroShot`** *(Track B)* | `5,104.3M` (`~2.73 GB` Q4) | **`70.02%`** / `74.10%` | **`56.58%`** / `57.89%` | **`40.16%`** *(`29.2%`)* | **`17.60%`** | **`2.22%`** (`3/135`) | `96.1% / 79.8% / 31.9%` |

![Phase 8 Four-Suite Standing Benchmark](../results/charts/13_e9b_four_suite_benchmark.png)

- **Key Scientific Findings (Updated with Phase 8b Restored Value Grounding — [Journal Entry `#020`](../journal/020-phase8b-track-a-value-grounding-restored-four-suite-eval.md)):**
  1. **Massive Controlled Lift from Live SQLite Value Grounding (`#019` OFF → `#020` ON):** Fixing the silent `db_path`/`sqlite_path` `NameError` in `value_grounding.py` boosted `M4_UltraBERT_150M_GRPO` by **`+6.91 pp` on BIRD Dev With-Ev (`11.21% → 18.12%`, `vg_hit=86.7%`)**, **`+5.87 pp` on BIRD Dev No-Ev (`11.41% → 17.28%`)**, **`+5.08 pp` on Spider-Syn Tier-1 (`62.11% → 67.19%`)**, **`+3.19 pp` on Full Spider-Syn (`41.01% → 44.20%`)**, and **`+2.40 pp` on Spider 1.0 Tier-1 (`78.22% → 80.62%`)** — restoring exact `0.00 pp` parity with Phases 6 & 7 (`P3a_H9` `76.84%` / `65.79%`, `UltraBERT` `80.62%` / `67.19%`).
  2. **Track A Beats `2.21B` `Qwen3.5-2B` on Full Spider-Syn & BIRD No-Ev, and Beats `5.10B` `Gemma 4 E2B` on All Tier-1 Suites:** `103.54 MB` `M4_UltraBERT_150M_GRPO` beats `Qwen3.5-0.8B` & `LFM2.5-1.2B` on **all 4 benchmarks**, beats `2.21B` **`Qwen3.5-2B`** on **Full Spider-Syn (`44.20%` vs `43.33%`)** and **BIRD Mini-500 No-Ev (`11.00%` vs `9.60%`)** at `11.4×` smaller size, and beats `5.10B` **`Gemma 4 E2B`** (`~2.73 GB` Q4) by **`+6.52 pp` on Tier-1 Spider 1.0 (`80.62%` vs `74.10%`)** and **`+9.30 pp` on Tier-1 Spider-Syn (`67.19%` vs `57.89%`)** (`21.39 MB` `P3a_H9` beats `Gemma 4 E2B` by `+2.74 pp` / `+7.90 pp` at `271×` fewer params!).
  3. **Why Track B Is Essential Beyond Tier-1:** Once queries require nested subqueries, `EXCEPT`/`INTERSECT`/`UNION`, arithmetic `CAST(x AS REAL)/y`, `CASE WHEN`, `STRFTIME`, or BIRD `evidence` formulas, Track A hits its structural Tier-1 envelope (`51.9%` Full Spider / `18.1%` BIRD Dev), whereas zero-shot `Gemma 4 E2B` reaches **`70.02%` Full Spider** and **`40.16%` BIRD Dev** (`29.2%` vs `17.6%` = `1.66×` / `+11.6 pp` apples-to-apples lift from `evidence` on Mini-500).
  4. **Spider 2.0-Lite Reality Check:** Every single-shot model (`18.9M → 5.10B`) scored **`0.0%–2.22%` (`0–3/135`)** (`P3a_H9` `2/135`, `UltraBERT` `2/135`, `Gemma 4 E2B` `3/135`), confirming enterprise multi-CTE analytical workflows require multi-turn execution-feedback agents rather than single-shot generation. Full audits in [Journal Entry `#019`](../journal/019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) and [Journal Entry `#020`](../journal/020-phase8b-track-a-value-grounding-restored-four-suite-eval.md).

---

## Addendum — Phase 9 (`H11`): Pointer-IR v1.2 ("Tier-1.5") Upgrade Across Both Track A Champions (`2027-01-01`)

*Breaking the Tier-1 grammar ceiling at `~10 KB` extra model weights (`+17` fixed tokens: `54 → 71`, `max_dec_len: 64 → 96`), keeping `20.96 MB` browser and `104.29 MB` desktop CPU footprints while preserving `100%` backward compatibility with legacy v1.1 checkpoints (`test_sealed.jsonl` remains permanently frozen).*

Guided by an empirical Train-only analysis of Spider Train (`n=7,000`) and BIRD Train (`n=9,428`), we extended Pointer-IR (`ir.py`, `compiler.py`, `grammar_mask.py`, and JS WASM engine `web-demo/engine/`) with 17 appended fixed tokens: top-level set ops (`UNION`, `INTERSECT`, `EXCEPT` with grammar-enforced matching column arity and SQLite right-branch `ORDER`/`LIMIT`), 1-level `WHERE` subqueries (`IN_SUBQ`, `NOT_IN_SUBQ`, scalar `SUBQ` … `END_SUBQ`, grammar-enforced 1-column projection & depth ≤ 1), explicit `GROUP`, `HAVING`, `OR` disjunctions, `NOT_IN_LIST` / `NOT_LIKE_CONTAINS` (plus `0`-token `BETWEEN` lowering), `LEFT_JOIN` in `VIA`, flat 1-level `SELECT` arithmetic (`EXPR_ADD`/`SUB`/`MUL`/`DIV` with automatic `CAST(... AS REAL)` division), and `0`-token unprojected aggregates in `ORDER`. We rebuilt a strictly leak-free `40,855`-row v1.2 corpus (`5,563` SQLite-verified Spider Train rows including `+1,647` new v1.2 queries, `7,691` BIRD Train clean+evidence rows, `14,982` SQLite-verified Gretel rows across `11,789` live cell-value DBs, and `2,000` Spider-free SCC rows), warm-started both Track A champions (`0` skipped tensors), ran SFT + Execution-Verified GRPO (`RLVR`, `6,088` / `6,016` contrastive SQLite-graded groups), exported quantized CPU ONNX bundles, verified **`50/50` (`571` steps) bit-for-bit Python-to-JS parity**, and ran the full 4-suite standing benchmark:

| Model (Track A v1.1 → v1.2 vs. Track B) | Quantized Bundle (CPU p50) | Spider 1.0 Full (`1,034`) / Tier-1 (`583`) | Spider-Syn Full (`1,034`) / Tier-1 (`570`) | BIRD Dev (`1,534`) With-Ev *(Mini-500)* | BIRD Dev (`1,534`) No-Ev *(Mini-500)* | Spider 2.0-Lite (`135`) | Valid SQL (Sp / BIRD / S2) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H9_GRPO_19M` *(v1.1)* | `21.39 MB` (`17.3 ms`) | `49.71%` / `76.84%` | `41.39%` / `65.79%` | `10.56%` *(`6.8%`)* | `13.95%` *(`8.6%`)* | `1.48%` (`2/135`) | `95.3% / 89.1% / 62.2%` |
| **`P3a_H11_v12_19M_GRPO`** *(v1.2)* | **`20.96 MB`** (`18.8 ms`) | **`64.99%`** (`+15.3`) / `76.50%` | **`55.71%`** (`+14.3`) / **`66.67%`** | **`22.56%`** (`+12.0` / `2.14×`) *(`12.8%`)* | **`18.06%`** *(`10.8%`)* | `0.74%` (`1/135`) | `95.2% / 86.3% / 51.9%` |
| `M4_UltraBERT_150M_GRPO` *(v1.1)* | `103.54 MB` (`99.9 ms`) | `51.93%` / `80.62%` | `44.20%` / `67.19%` | `18.12%` *(`11.8%`)* | `17.28%` *(`11.0%`)* | `1.48%` (`2/135`) | `94.3% / 82.9% / 52.6%` |
| **`M4_UltraBERT_v12_150M_GRPO`** *(v1.2)* | **`104.29 MB`** (`69.5 ms`) | **`68.86%`** (`+16.9`) / **`81.82%`** | **`54.06%`** (`+9.9`) / `66.67%` | **`26.21%`** (`+8.1`) *(`15.0%`)* | **`20.47%`** *(`11.8%`)* | **`2.22%`** (`3/135`) | **`97.3%`** / `87.2%` / `59.3%` |
| *`Qwen3.5_2B_ZeroShot` (Track B)* | *`~1.18 GB` Q4* | *`54.84%` / `62.61%`* | *`43.33%` / `51.23%`* | *`24.77%` (`19.6%`)* | *— (`9.6%`)* | *`0.00%` (`0/135`)* | *`82.7% / 59.8% / 21.5%`* |
| *`Gemma4_E2B_ZeroShot` (Track B)* | *`~2.73 GB` Q4* | *`70.02%` / `74.10%`* | *`56.58%` / `57.89%`* | *`40.16%` (`29.2%`)* | *— (`17.6%`)* | *`2.22%` (`3/135`)* | *`96.1% / 79.8% / 31.9%`* |

![Phase 9 Pointer-IR v1.2 Tier-1.5 Breakthrough](../results/charts/14_h11_pointer_ir_v12_tier15.png)

- **Key Scientific Findings ([Journal Entry `#021`](../journal/021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md)):**
  1. **Massive Full-Suite Gains at Fixed Tiny Footprint:** Adding 17 structural tokens (`~10 KB` quantized) pushed **`104.29 MB` `M4_UltraBERT_v12_150M_GRPO`** up **`+16.93 pp` on Full Spider 1.0 (`51.93% → 68.86%`, `98.3%` of `5.10B` `Gemma 4 E2B` at `26×` smaller size!)**, **`+1.20 pp` on Tier-1 Spider (`81.82%` new all-time record)**, **`+8.09 pp` on BIRD Dev With-Ev (`18.12% → 26.21%`, beating `2.21B` `Qwen3.5-2B` `24.77%`!)**, and **`2.22%` (`3/135`) on Spider 2.0-Lite** (tying `5.10B` `Gemma 4 E2B`) with **`97.29%` valid SQL on Full Spider** (higher than `Gemma 4 E2B`'s `96.1%`!).
  2. **`20.96 MB` Browser Model Crushes `2.21B` `Qwen3.5-2B` on Full Spider & Nearly Ties `5.10B` `Gemma 4 E2B` on Full Spider-Syn:** **`P3a_H11_v12_19M_GRPO`** (`18.88M`, `18.8 ms` CPU) jumped **`+15.28 pp` on Full Spider (`64.99%` vs `Qwen3.5-2B` `54.84%`)**, **`+14.32 pp` on Full Spider-Syn (`55.71%` vs `Gemma 4 E2B` `56.58%` at `270×` fewer params!)**, and **more than doubled on BIRD Dev With-Ev (`10.56% → 22.56%`, `+12.00 pp`)**, while achieving `100.0%` IID, `79.67%` Unseen Schema, `100.0%` H3, and `99%/83%` safety.
  3. **Honest Remaining Gap (Motivation for Track B `E9a` `T5Gemma 2` Next):** BIRD Dev With-Ev (`26.21%` vs `40.16%` zero-shot `Gemma 4 E2B`) still requires arbitrary SQLite scalar functions (`STRFTIME`, `SUBSTR`, `ROUND`), `CASE WHEN`, and nested formulas outside Tier-1.5 — setting up **`E9a` (`T5Gemma 2` `270M-270M`)** as the exact next milestone to test the full Tier-2 SQL frontier.

---

## Addendum — Phase 10 (`E9a`): Track B `T5Gemma 2` (`270M-270M`) Full-SQL 4-Suite Benchmark & Raw-SQL GRPO Negative Result (`2027-01-02`)

*Testing the zero-SDK standard Hugging Face Track B frontier using `google/t5gemma-2-270m-270m` (`368.42M` active text encoder-decoder params / `~191.6 MB` Q4 text-only + `417.60M` frozen unused SigLIP vision tower = `786.03M` total HF repo / `~408.7 MB` Q4; `test_sealed.jsonl` remains permanently frozen).*

We built a strictly leak-free **`39,439`-row** full-SQL (Tier-1 + Tier-2) Track B corpus (`build_e9a_t5gemma_corpus.py`: 100% of non-leaked Spider Train w/ live SQLite DDL + samples + `DBValueIndex` cell hints, 100% of BIRD Train incl. `CASE`/`CAST`/`STRFTIME`/CTEs w/ 30% no-evidence drop, `12,000` Gretel Tier-1/2 rows, `5,197` H6 paraphrases, `1,366` synth v2, and `750` balanced abstentions; `80` `formula_1` overlap rows stripped by `forbidden_dbs`), froze and parked the `417.60M` vision tower on CPU, and trained all `368.42M` active text parameters with FP32 master weights + BF16 AMP (`lr=4e-5`, eff. batch `32`, 2 epochs: `val_sel_loss: 2.1954 → 0.1529`). We then tested Stage 2 execution-verified GRPO (`RLVR`) over `1,600` Spider Train Beam-4 rollouts (`681` contrastive groups) with a balanced BIRD/Gretel/Abstention anchor, evaluated BOTH checkpoints across all 4 standing SQLite suites (`EG-Beam-4` + Greedy Top-1), safety suites, live user probes, and measured real disk footprint and pure-CPU latency:

| Model (2-Track Family vs. 2026 LLMs) | Active Params (Total) | Deployed Size & Latency (`bs=1`) | Spider 1.0 Full (`1,034`) / Tier-1 (`583`) | Spider-Syn Full (`1,034`) / Tier-1 (`570`) | BIRD Dev (`1,534`) With-Ev *(Mini-500)* | BIRD Mini-500 No-Ev | Spider 2.0-Lite (`135`) | Safety (`xSy`/`xSp`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12_19M_GRPO`** *(Track A)* | `18.88M` | **`20.96 MB`** INT8 · **`18.8 ms`** CPU | `64.99%` / `76.50%` | `55.71%` / **`66.67%`** | `22.56%` *(`12.8%`)* | `10.80%` *(`18.1%` full)* | `0.74%` (`1/135`) | `99% / 83%` |
| **`M4_UltraBERT_v12_150M_GRPO`** *(Track A)* | `163.40M` | **`104.29 MB`** `W4+E4` · **`69.5 ms`** CPU | `68.86%` / **`81.82%`** | `54.06%` / `66.67%` | `26.21%` *(`15.0%`)* | `11.80%` *(`20.5%` full)* | **`2.22%`** (`3/135`) | **`100% / 96%`** |
| **`T5Gemma2_270M_SFT`** *(Track B · **Champion**)* | `368.42M` *(`786.0M`)* | `~192 MB` Q4 text *(`737 MB` BF16)* · `1,108 ms` CPU / `574 ms` GPU | **`74.18%`** (`71.4%` Top-1) / `79.42%` | **`59.09%`** (`53.8%` Top-1) / `65.96%` | **`26.60%`** (`21.8%` Top-1) *(`18.0%`)* | `12.40%` (`8.4%` Top-1) | `1.48%` (`2/135`) | **`100% / 95%`** |
| `T5Gemma2_270M_GRPO` *(Track B · **Negative**)* | `368.42M` *(`786.0M`)* | `~192 MB` Q4 text · `509 ms` GPU | `66.44%` *(`-7.74 pp`)* / `74.96%` | `51.84%` *(`-7.25 pp`)* / `58.60%` | `20.86%` *(`-5.74 pp`)* *(`16.8%`)* | `9.60%` *(`-2.80 pp`)* | `0.74%` (`1/135`) | `100% / 93%` |
| *`Qwen3.5_2B_ZeroShot`* *(Track B)* | *`2,213M`* | *`~1.18 GB` Q4* | *`54.84%` / `62.61%`* | *`43.33%` / `51.23%`* | *`24.77%` (`19.6%`)* | *`9.60%`* | *`0.00%` (`0/135`)* | — |
| *`Gemma4_E2B_ZeroShot`* *(Track B)* | *`5,104M`* | *`~2.73 GB` Q4* | *`70.02%` / `74.10%`* | *`56.58%` / `57.89%`* | *`40.16%` (`29.2%`)* | *`17.60%`* | *`2.22%` (`3/135`)* | — |

![Phase 10 E9a T5Gemma 2 Track B Frontier](../results/charts/15_e9a_t5gemma2_track_b_frontier.png)

- **Key Scientific Findings ([Journal Entry `#022`](../journal/022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md)):**
  1. **Zero-SDK `368M` `T5Gemma 2 SFT` Beats `5.10B` `Gemma 4 E2B` on Full Spider & Full Spider-Syn:** Without any custom SDK or grammar mask, **`T5Gemma2_270M_SFT`** reached **`74.18%` Full Spider 1.0 (`+4.16 pp` over `5.10B` `Gemma 4 E2B` at `13.9×` fewer active params, `97.39%` valid SQL)**, **`59.09%` Full Spider-Syn (`+2.51 pp` over `Gemma 4 E2B`)**, **`26.60%` BIRD Dev With-Ev** (ahead of `2.21B` `Qwen3.5-2B` `24.77%` and `UltraBERT v1.2` `26.21%`), and **`100.0% / 95.0%`** cross-schema refusal safety.
  2. **Material Negative Result — Unconstrained Raw-SQL GRPO Regressed `-5.7` to `-7.7 pp`:** Unlike Pointer-IR GRPO (`71` fixed tokens + hard EBNF mask, where GRPO always improved `+1.5` to `+5.2 pp`), full-parameter offline Beam-4 GRPO over `262,144`-vocab raw SQL (`kl_beta=0.04`, `lr=1.5e-5`, Spider-only rollouts) caused rapid KL drift (`kl_k3=0.213`, `val_sel_loss: 0.1624 → 0.1852`) and terse-query mode collapse (`eval_seconds` shrank `368s → 230s`), dropping Full Spider `-7.74 pp` (`66.44%`) and BIRD `-5.74 pp` (`20.86%`). **`T5Gemma2_270M_SFT` is retained as the Track B champion.**
  3. **Text-Book 2-Track Architectural Complementarity:** Despite winning Full Spider (`74.2%`) and Spider-Syn (`59.1%`), `T5Gemma 2 SFT` runs at **`1,107.9 ms` pure-CPU BF16** (`59×` slower than `21.0 MB` `P3a_H11_v12` at `18.8 ms` and `16×` slower than `104.3 MB` `UltraBERT v1.2` at `69.5 ms`), still lags `UltraBERT v1.2` on **Tier-1 Spider (`79.42%` vs `81.82%`)**, and **hallucinated a non-existent `pets` table** on the `"pets that are over 5kg"` live probe against `concert_singer` — proving why Track A's grammar-masked `@T*/@C*` Pointer-IR (`100%` structural schema safety, sub-70 ms CPU/WASM) and Track B's zero-SDK `T5Gemma 2` (`74.2%` Full SQL) solve genuinely distinct production regimes.

---

## Addendum — Phase 11 (`P0` Audit & Credibility Sprint: `A2` + `A3` + `A4` + `A5`) (`2027-01-02`)

*Directly addressing [AUDIT.md](file:///c:/Users/mauri/dev/pocs/tiny-text-to-sql/AUDIT.md) findings `F1–F5` before shipping the Phase 12 OSS beta and Phase 13 controlled paper study (`test_sealed.jsonl` remains permanently frozen; note per `F4` that its `252` executable prompts cluster into `84` gold SQL programs × `3` paraphrases across `3` base domains, so Phase 13 `A11` will adopt clustered paired statistics on fresh holdout domains).*

### 1. Single-Artifact End-to-End Shipped ONNX CPU Benchmark (`A2` — Fixing `F1`)
Measured the **exact shipped ONNX CPU bundles** (`4` intra-op CPU threads, Greedy constrained decoding, **`0` DB calls during translation**, SHA-256 checksums recorded in `a2_a5_shipped_onnx_cpu_report.json`) end-to-end across **every stage** (`schema_prep + value_grounding + encode_tokenize + onnx_enc + onnx_dec + compile`, strictly separated from SQLite grading):

| Shipped ONNX CPU Artifact (Greedy · `0` DB calls) | Disk Size (Cold Load) | Spider 1.0 Full (`1,034`) *(Δ vs PT Gr.)* | Spider 1.0 E2E `p50` / `p95` | Spider-Syn Full (`1,034`) *(Δ vs PT Gr.)* | BIRD With-Ev (`1,534`) *(Δ vs PT Gr.)* | BIRD E2E `p50` / `p95` | BIRD Mini-500 No-Ev *(Δ vs PT)* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H11_v12_19M_GRPO`** (`INT8`) | **`20.97 MB`** (`1.18 s`) | **`63.44%`** *(`-0.97 pp`)* / `75.13%` T1 | **`19.93 ms` / `45.02 ms`** | **`53.97%`** *(`-0.87 pp`)* | **`17.28%`** *(`-0.65 pp`)* | **`57.06 ms` / `102.90 ms`** | `7.20%` *(`-0.40 pp`)* |
| **`M4_UltraBERT_v12_150M_GRPO`** (`W4A32+Emb4`) | **`104.29 MB`** (`0.30 s`) | **`65.96%`** *(`-0.09 pp`)* / `79.25%` T1 | **`108.15 ms` / `225.39 ms`** | **`51.35%`** *(`+0.09 pp`)* | **`22.62%`** *(`-0.52 pp`)* | **`279.88 ms` / `473.62 ms`** | `10.60%` *(`0.00 pp`)* |
| `P3a_H9_GRPO_19M` *(v1.1 baseline, `INT8`)* | `21.38 MB` (`0.11 s`) | `46.32%` *(`-0.49 pp`)* / `72.73%` T1 | `19.41 ms` / `49.86 ms` | `35.49%` *(`-1.36 pp`)* | `7.24%` *(`-0.78 pp`)* | `60.98 ms` / `107.00 ms` | `6.40%` *(`0.00 pp`)* |

- **Honest Latency Correction:** Full end-to-end CPU `p50` on all `1,034` Spider queries is **`19.93 ms`** for `20.97 MB` `P3a_H11_v12` (`0.09 ms` VG + `0.88 ms` encode + `8.73 ms` enc + `9.27 ms` dec + `0.08 ms` compile) and **`108.15 ms`** (`225.39 ms` `p95`) for `104.29 MB` `UltraBERT_v12` — superseding the earlier 25-row synthetic `69.54 ms` smoke timing caught by `AUDIT.md F1`. One-time per-DB `DBValueIndex` build `p50 = 40.0 ms` (`p95 = 631.2 ms` across `61` SQLite DBs).

### 2. Unified Single-Threshold Risk–Coverage Calibration (`A5` — Fixing `F3`)
- **Single Unified Refusal Gate (`tau = 0.50`):** Resolves the `1.01` vs. `0.85` mismatch completely with zero retraining — **`P3a_H11_v12`** keeps **`99.9%` Spider coverage (`63.4%` accepted EX)** and **`100.0%` BIRD coverage** while refusing **`94.0%` `xSynth` / `86.0%` `xSpider`** (`+4 pp` stronger than `tau = 0.85`!); **`UltraBERT_v12`** keeps **`99.7%` Spider / `99.8%` BIRD coverage** while refusing **`100.0%` `xSynth` / `94.0%` `xSpider`**.
- **Selective Confidence Gating (`seq_mean_prob`, zero extra passes):** Gating accepted queries by greedy mean token probability lifts accepted-answer EX monotonically:
  - **`20.97 MB` `P3a_H11_v12`:** Spider **`75.22%`** (`75.3%` cov @ `c≥0.92`) → **`81.32%`** (`61.6%` cov @ `c≥0.95`) → **`85.74%`** (`49.5%` cov @ `c≥0.97`); BIRD **`42.79%`** (`27.6%` cov) → **`55.56%`** (`14.1%` cov) → **`67.89%`** (`7.1%` cov).
  - **`104.29 MB` `UltraBERT_v12`:** Spider **`78.58%`** (`73.6%` cov @ `c≥0.92`) → **`86.19%`** (`54.6%` cov @ `c≥0.95`) → **`91.42%`** (`39.5%` cov @ `c≥0.97`); BIRD **`57.14%`** (`17.3%` cov) → **`70.59%`** (`7.8%` cov) → **`80.49%`** (`2.7%` cov).

### 3. Grammar Coverage vs. Model Error Decomposition (`A4`) & Provenance Audit (`A3`)
- **Verified Coverage & Conditional Accuracy (`a4_grammar_coverage_decomposition.json`):**
  - **Spider 1.0 Dev (`n=1,034`):** `v1.1` verified = `456` (`44.1%`), newly unlocked `v1.2` = `+301` (`+29.1%`) → **`v1.2` total verified = `757` (`73.2%`)**, `converter_unresolved = 200` (`19.3%`), `unsupported_construct = 77` (`7.5%`: `57` scalar/cast, `18` FROM/deep subq, `2` self-join). On the `757` verified v1.2 queries, **`104.3 MB` `UltraBERT_v12` ONNX CPU Greedy hits `73.84%` — beating `5.10B` `Gemma 4 E2B` (`72.13%`)!** Paired `P3a v1.1 → v1.2` ONNX CPU gained **`+177` net (`+221` won / `-44` lost)**: **`+148` net on newly unlocked v1.2 (`+153` won / `-5` lost)** and **`+15` net on verified v1.1 (`72.59% → 75.88%`)**.
  - **BIRD Dev With-Ev (`n=1,534`):** `v1.1` verified = `537` (`35.0%`), `+v1.2` = `+87` (`+5.7%`) → **`v1.2` verified = `624` (`40.7%`)**, `unresolved = 142` (`9.3%`), **`unsupported = 768` (`50.1%`: `312` scalar/cast, `237` wide schemas, `98` CASE, `91` CTE)**. On the `624` verified v1.2 queries, **`104.3 MB` `UltraBERT_v12` ONNX CPU Greedy hits `45.67%` — beating `368M` `T5Gemma2_270M_SFT` (`42.95%` GPU EG-B4)!**
- **Fail-Closed Split Guard & Provenance Manifest (`A3`, `split_provenance_manifest.json`):** Centralized `tiny_text_to_sql/split_guard.py` (tested by `3/3` fixture tests in `tests/test_split_guard.py`) wired into both `build_h11_v12_corpus.py` and `build_e9a_t5gemma_corpus.py`, confirming **`0` overlaps with `test_sealed.jsonl` (`sha256: 66c70643...`), `0` overlaps with BIRD Dev / Spider 2.0 / synthetic unseen splits**, and `0` dev DB/table-set leakage across all `68,702` audited rows.

![Phase 11 P0 Credibility Audit — Risk-Coverage & Grammar Decomposition](../results/charts/16_phase11_p0_credibility_audit.png)

---

## Addendum — Phase 11b (`E8a` + `E8c` + Adaptive ONNX CPU): Upgrading the Flagship `21 MB` Browser Model at `0 MB` Extra Size (`2027-01-02`)

*Closing `P3a_H11_v12`'s synonym gap, Greedy compile-error loss, and `UltraBERT` distillation gap BEFORE Phase 12 OSS Beta packaging — adding **`0.00 MB`** to the deployed `20.97 MB` ONNX INT8 bundle and keeping **`0` DB calls during translation** (`test_sealed.jsonl` remains permanently frozen).*

1. **High-Precision `E8c` Synonym Augmentation (`build_e8c_synonym_corpus.py`):** First-pass `Qwen3.5-2B` rewrites revealed prompt-example leakage (`"vocalist"` leaking into unrelated schemas) and occasional entity swaps (`album → artist`). Upgrading to offline `google/gemma-4-E2B-it` (`5.1B`) with a zero-example-leakage schema-conditioned prompt, exact `LIT_SPAN(s,e)` re-alignment, fail-closed `split_guard.py` (`5` blocked), and a frozen `M4_UltraBERT_v12` round-trip semantic NLL filter (rejecting `215` drifted rewrites like `youngest → lowest hire date`) produced **`9,723` clean, compile-verified synonym paraphrases** (`4,396` Spider + `2,786` BIRD + `2,541` Gretel, `93.6%` keep rate).
2. **Cross-Architecture `E8a` Soft-Logit KD (`UltraBERT_v12 → P3a_H12`) + Orig/Synonym GRPO (`train_h12_e8a_e8c_browser_champion.py`):** Leveraging Pointer-IR's tokenizer-invariant dynamic action space (`54,817/54,817` exact 1-to-1 aligned steps across ModernBERT BPE and ELECTRA WordPiece), we cached frozen `M4_UltraBERT_v12` top-8 logits, distilled into `18.88M` `P3a_H12_v12_KD` (`kd_alpha=0.35`, `T=1.5`, `rat_lex_drop=0.15`, `val_unseen_schema=80.67%`, `val_unseen_paraphrase=72.01%` `+5.46 pp`), and ran Stage 2 SQLite GRPO (`5,135` contrastive groups across original + synonym Spider Train, `kl_k3=0.0337`).
3. **Zero-DB-Call Adaptive Compile-Verified ONNX CPU (`tiny_text_to_sql/onnx_runner.py`):** Runs fast Greedy first (`0 ms` overhead on `97–98%` of Spider queries) and ONLY triggers pure-CPU Beam-4 over the already-computed encoder memory when Greedy raises `CompileError`, plus in-memory `DBValueIndex` literal snapping (`0` SQLite execution calls).

| Exact Shipped `20.97 MB` Pure-CPU ONNX INT8 Configuration (`0` DB Calls) | Spider 1.0 Full (`1,034`) / T1 (`583`) | Spider 1.0 E2E `p50` | Spider-Syn Full (`1,034`) / T1 (`570`) | BIRD With-Ev (`1,534`) *(Mini-500)* | BIRD Mini-500 No-Ev | Valid SQL (Sp / Syn / BIRD) | Unified `tau=0.50` Safety (`xSy`/`xSp`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H11_v12` Greedy *(Phase 11 baseline)* | `63.44%` / `75.13%` | `19.93 ms` | `53.97%` / `65.61%` | `17.28%` *(`9.2%`)* | `7.20%` | `92.2% / 90.2% / 75.1%` | `94% / 86%` |
| `P3a_H11_v12` + Adaptive B4 & Snap *(runtime-only)* | `64.41%` / `75.81%` | `19.50 ms` | `55.22%` / `66.32%` | `18.77%` *(`10.4%`)* | `8.20%` | `94.0% / 92.9% / 81.6%` | `94% / 86%` |
| `P3a_H12_v12_KD` Greedy *(training-only)* | `64.22%` / `75.99%` | `17.94 ms` | `55.51%` / `66.49%` | `18.51%` *(`11.4%`)* | `8.40%` | `92.0% / 91.2% / 75.8%` | `97% / 82%` |
| **`P3a_H12_v12_KD` + Adaptive B4 & Snap** | **`65.38%`** / `76.67%` | **`19.28 ms`** | **`57.06%`** / **`67.37%`** | **`20.01%`** *(`12.6%`)* | **`9.60%`** | **`95.0%` / `94.2%` / `82.5%`** | `97% / 82%` |
| `P3a_H12_v12_KD_GRPO` Greedy | `65.09%` / `76.84%` | `18.13 ms` | `54.74%` / `66.14%` | `18.32%` *(`10.2%`)* | `8.40%` | `92.2% / 91.5% / 75.2%` | **`98% / 87%`** |
| **`P3a_H12_v12_KD_GRPO` + Adaptive B4 & Snap** | **`65.96%`** / **`77.70%`** | **`19.45 ms`** | **`55.80%`** / `67.19%` | **`20.14%`** *(`11.4%`)* | `9.00%` | `93.9% / 93.8% / 81.8%` | **`98% / 87%`** |
| *Ref: `M4_UltraBERT_v12` (`104.3 MB` ONNX CPU Greedy)* | *`65.96%` / `79.25%`* | *`108.15 ms`* | *`51.35%` / `65.26%`* | *`22.62%` (`14.0%`)* | *`10.60%`* | *`92.1% / 91.2% / 74.3%`* | *`100% / 94%`* |
| *Ref: `Gemma4_E2B_ZeroShot` (`5.10B` / `~2.73 GB` GPU)* | *`70.02%` / `74.10%`* | *`875 ms` GPU* | *`56.58%` / `57.89%`* | *`40.16%` (`29.2%`)* | *`17.60%`* | *`96.1% / 94.9% / 79.8%`* | — |

![Phase 11b H12 Browser Flagship Zero-Byte Upgrade](../results/charts/17_phase11b_h12_e8a_e8c_browser_flagship.png)

- **Standout Results ([Journal Entry `#024`](../journal/024-phase11b-e8a-e8c-ultrabert-kd-synonyms-and-adaptive-onnx-cpu.md)):**
  - **`20.97 MB` `P3a_H12_v12_KD_GRPO` + Adaptive (`19.45 ms` CPU) ties `104.29 MB` `UltraBERT_v12` ONNX CPU on Full Spider (`65.96%` vs `65.96%`) at `5.0×` smaller size and `5.6×` faster CPU latency**, sets a new `21 MB` Tier-1 record (`77.70%`), lifts BIRD With-Ev `+2.86 pp` to `20.14%`, and boosts unified `tau=0.50` refusal safety to **`98% / 87%`** (`82.6%` accepted Spider EX at `56.7%` cov under `c≥0.95`).
  - **`20.97 MB` `P3a_H12_v12_KD` + Adaptive (`19.28 ms` CPU) beats `5.10B` `Gemma 4 E2B` on Full Spider-Syn (`57.06%` vs `56.58%`) at `270×` fewer parameters**, sets a new Track A CPU Tier-1 Spider-Syn record (`67.37%`), and ties `2.21B` `Qwen3.5-2B` on BIRD Mini-500 No-Ev (`9.60%`) — revealing a clean KD-vs-GRPO trade-off (pure KD maximizes unseen synonym/paraphrase generalization, while Spider GRPO boosts Spider EX and cross-Spider refusal `+5 pp`).
