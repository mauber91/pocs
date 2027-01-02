# Tiny text-to-SQL — initial experimental protocol

**Status:** Phases 1–7 executed & verified (see [v2 Report](v2/REPORT.md) and [Lab Journal](journal/README.md)); extended multi-track model family protocol (`v2.5` / `v3`) appended 2026-12-31. Original initial protocol preserved verbatim below. Read the [research brief](README.md) first.

## Define the frontier before testing

Primary target: the smallest model that meets a predeclared semantic correctness floor on a specified set of read-only query types and held-out database schemas. A previously discussed aspirational target is >95% execution accuracy for a narrow, well-defined task distribution and a model artifact under ~30 MB. Neither target is a claim for full Spider or arbitrary SQL. Establish the pass criterion, dataset complexity, and coverage/abstention threshold after a validation-only pilot and before opening the final test set.

Count total parameters (including embeddings and auxiliary learned components), checkpoint/ONNX + tokenizer download size, runtime memory and any external tables; do not claim a 10M model is 10 MB without specifying precision and packaging. The minimum observed passing size in the tested ladder is not a theoretical lower bound.

## Phase 1 — reproducible data and grader

1. Define an explicit supported SQL grammar and typed IR (schema column indices or stable identifiers, joins, filters, aggregations, ordering, limits).
2. Generate synthetic relational schemas with primary/foreign keys and varied identifiers, populate multiple database instances, generate valid query ASTs, produce English questions (templates and independently checked paraphrases), and compile gold SQL.
3. Include a manually reviewed small set to catch ambiguous wording and template artifacts. If using external human-labeled datasets, pin version and license and document any filtering/coverage.
4. Store disjoint splits by schema/database, query skeleton/template family, and paraphrase style. An IID split can be reported as a diagnostic but cannot substitute for cross-schema generalization.
5. Validate compilation, schema identifiers, and single read-only SELECT statement. Execute gold and predicted queries on several seeded database instances when possible, including nulls, duplicates, boundary cases, ties, and empty results. Compare typed rows, ordering when required, and appropriate tolerances for numeric results.

Never count coincidentally identical results on one database as proof of semantic equivalence. Use multiple fixtures/test-suite evaluation where available. Keep the final evaluation sealed until all architecture choices are set.

## Phase 2 — establish a size baseline

| Total neural parameters (target) | Why test |
| --- | --- |
| ~5M | Explore extreme smallness |
| ~10M | Very small schema-conditioned parser |
| ~30M | Initial lightweight baseline |
| ~60M | Initial relatively capable small generator |
| ~100M | Mid-scale control |
| ~300M | Higher-capacity comparator to locate quality frontier |

Start near 30–60M and test adjacent sizes before committing to the full ladder. Adjust exact architecture dimensions to realistic tokenizer and vocabulary costs; count actual parameters rather than rounding away embeddings. A same-family controlled scaling study is the primary size comparison; evaluate pretrained models as a separate practical comparison, since prior data and training compute differ.

Measure a non-neural rule/template baseline and a tiny structured classifier/span-selection baseline. Candidate model families: compact schema-aware encoder-decoder (T5-like or trained controlled transformer), decoder-only generator, and schema-indexed output heads for bounded query grammar. Use direct textual SQL with/without grammar constraints and structured IR with deterministic compilation.

## Phase 3 — ablations

- With vs without full schema metadata (keys/types) and schema-aware linking, standardized context budget.
- Direct unconstrained SQL vs incremental grammar-constrained decoding (PICARD-inspired) vs constrained structured IR.
- Same model and training data, vary output representation; ensure IR has equivalent expressivity for the supported subset.
- Compare custom small models and practical pretrained checkpoints, controlling training/test data and reporting pretraining exposure separately.
- Train/evaluate in both familiar-schema and unseen-schema settings; evaluate renamed columns/tables, held-out operators and query compositions.
- Optional later: 10M backbone + 20M/50M learned memory compared with 10M/30M/60M no-memory controls at fixed backbone and matched total budgets; compare n-gram orders 1, 2, 3 and combined 2+3, 2+3+4 or 2–5 where justified. This is secondary to establishing the size frontier.

## Phase 4 — external benchmarks and deployment

Evaluate full or explicitly scoped subsets of Spider with documented coverage and official test-suite metrics where possible. BIRD is a stretch benchmark; many tasks need database value or external grounding beyond schema alone. Do not compare a schema-only model to a value-assisted system without reporting the extra information. Avoid test-set prompt/model selection.

Export promising compact checkpoints to a browser-compatible format if supported. Compare full precision/quantized versions for execution-accuracy retention, package size, prefill/decode latency and peak RAM on CPU and representative browser/WebGPU environment. Run identical tasks locally on the 4090/DGX Spark for iteration and on laptops for deployment validation.

## Metrics

Primary: execution/test-suite accuracy, with raw counts and confidence intervals, under the specified coverage and correctness floor. Secondary: exact/component match, parsing and schema validity, correct table/column/joins, predicate/value accuracy, aggregation correctness, abstention, false confident answers, runtime errors, inference p50/p95 latency, storage, memory consumption, training cost and model/tokenizer footprint.

Break down by number of joins, nesting, schema width, seen vs unseen tables/query templates and ambiguity. Keep a failure taxonomy (schema linking, operator selection, joins, grouping, literal handling, compilation, under-specified English). Report total supported coverage alongside accuracy; do not inflate accuracy by dropping failures or abstaining without accounting for them.

## Decision gates

- Before size sweep: deterministic compiler/SQL validation and grader pass adversarial semantic fixture tests.
- Before reporting a minimum: compare at least two smaller failing and one passing config if feasible, or clearly describe insufficient coverage; repeat key experiments with several seeds and report uncertainty.
- Before browser claims: exported model meets the declared correctness floor and measured download/latency budget on target hardware.

## Open questions

- What SQL feature set and correctness threshold define “good enough”? Recommended initial target: read-only SELECT/filter/sort/aggregation + simple joins, with separate quality tiers as complexity increases.
- Is unseen-schema generalization mandatory? Recommended yes; also report fixed-schema performance to show how much smaller a feature-specific model can be.
- Are database row values available or only schema metadata? User's initial intent is schema-conditioned; begin schema-only and make value retrieval a separate experiment.
- Should the model generate SQL itself or a query IR? Compare both; do not preselect the winner.
- What is the minimum size objective: total neural parameters, disk download, inference RAM, or latency? Report all, choose primary parameter-count frontier subject to a correctness floor, and report a Pareto frontier for deployments.

---

## Extended Protocol — 2-Track Model Family Roadmap (`v2.5` & `v3`, Revised 2026-12-31)

*Original Phases 1–4 above were completed and extended through Phase 7 (`H10`, [Journal `#017`](journal/017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md)), establishing a verified 2-tier pure-CPU Pointer-IR frontier (`21.39 MB` `P3a_H9_GRPO` at `76.8%` Spider Dev EX and `103.54 MB` `W4A32+Emb4` `M4_UltraBERT_150M_GRPO` at `80.6%` Spider Dev EX; `test_sealed.jsonl` remains permanently frozen). The experiments below are ordered strictly by **ROI and architectural dependency** (validate compression & Track B `85%+` ceiling before committing to SDK packaging) while maintaining `0%` dev/test peeking.*

### Mandatory Standing Evaluation Suite (Required for All Future Models & Baselines)

From `v2.5` / `v3` onward, **every new model, distillation, or zero-shot baseline MUST be evaluated across all 4 official external benchmarks** (plus Synthetic v2 cross-schema refusal `xSynth` / `xSpider` and real quantized CPU size/latency — never touching `test_sealed.jsonl`):

| Benchmark | Split & Local Executable Scope | Strict Hygiene & Reporting Rules |
| --- | --- | --- |
| **1. Official Spider 1.0 Dev** | Tier-1 (`n=583`) **and** Full (`n=1,034`) across 20 local `.sqlite` DBs | Zero dev peeking; report both full `n=1,034` EX (counting out-of-envelope queries as wrong, never dropped) and Tier-1 `n=583` EX for continuity with Phases 1–7. |
| **2. Official Spider-Syn Dev** | Tier-1 (`n=570`) **and** Full (`n=1,034`) across 20 local `.sqlite` DBs | Measures unseen synonym robustness (`Δ` vs. Spider 1.0 Dev). |
| **3. Official BIRD Dev (SQLite)** | Full BIRD Dev (`n=1,534`, 11 local `.sqlite` DBs; `birdsql/bird_sql_dev_20251106`) and/or BIRD Mini-Dev SQLite (`n=500`, `birdsql/bird_mini_dev`) | Strictly disjoint from BIRD Train (56 train DBs used in H9). Report EX **with `evidence`** (official BIRD protocol) **and without `evidence`** (schema + DB values only), plus Tier-1 vs. full breakdown. |
| **4. Official Spider 2.0-Lite (Local SQLite)** | Local SQLite executable subset (**`n=135`** of `547` total tasks from `xlang-ai/Spider2` / `xlangai/spider2-lite`; the remaining 214 BigQuery + 198 Snowflake tasks require cloud credentials) | **Strictly evaluation-only** (never train/SFT on Spider 2.0 gold SQL per XLANG Lab rules). Grade via official `evaluation_suite/evaluate.py` against gold `exec_result/` CSVs; report full `n=135` local SQLite EX, schema-width overflow rate, and CTE/window/Tier-2 failure taxonomy. |

### Execution Order & Priority Gates

| Priority | ID & Track | Experiment | Method & Rationale | Falsifiable Gate |
| :---: | :---: | --- | --- | --- |
| **1** | **`E8b`** *(Track A · **PASSED**)* | **Embedding Table Compression (`UltraBERT-150M`)** | **Completed ([Journal `#018`](journal/018-phase7b-e8b-ultrabert-embedding-compression-and-roadmap-revision.md)):** Replaced the `144 MB` FP32 `Gather` table inside `p3a_encoder_w4a32.onnx` with standard-ONNX Block-32 packed INT4 (`20.25 MB`) while keeping all SwiGLU activations in FP32. | **PASSED (`≤ 125 MB` gate crushed):** **`103.54 MB`** (`6.1×` smaller than FP32), **`78.90%`** Spider Dev EX (`0.00 pp` drop vs W4A32), **`64.04%`** Spider-Syn EX (`+1.23 pp` vs W4A32), `100%` IID, `99.9 ms` CPU p50. |
| **1b** | **`H11`** *(Track A · **PASSED**)* | **Pointer-IR v1.2 ("Tier-1.5") Upgrade** | **Completed ([Journal `#021`](journal/021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md)):** Appended 17 fixed IR tokens (`54 → 71`, `~10 KB`, `max_dec_len=96`) for set ops (`UNION`/`INTERSECT`/`EXCEPT`), 1-level `WHERE` subqueries (`IN_SUBQ`/`NOT_IN_SUBQ`/`SUBQ`), `GROUP`/`HAVING`/`OR`, `LEFT_JOIN`, unprojected `ORDER` aggs, and flat `SELECT` arithmetic (`EXPR_*`); warm-started + SFT + SQLite GRPO on `40,855` leak-free rows + JS WASM engine port (`50/50` parity). | **PASSED:** `104.29 MB` **`M4_UltraBERT_v12`** jumped to **`68.86%`** Full Spider (`+16.93 pp`, `81.82%` Tier-1, `97.3%` valid SQL), **`26.21%`** BIRD With-Ev (`+8.09 pp`, beating `2.21B` `Qwen3.5-2B`), and `2.22%` (`3/135`) Spider 2.0-Lite (tying `5.1B` `Gemma 4 E2B`). `20.96 MB` **`P3a_H11_v12`** jumped to **`64.99%`** Full Spider (`+15.28 pp`), **`55.71%`** Full Spider-Syn (`+14.32 pp`), and **`22.56%`** BIRD With-Ev (`+12.00 pp`, `2.14×`). |
| **2** | **`E9a`** *(Track B · **COMPLETED**)* | **Pretrained Encoder-Decoder (`T5Gemma 2`)** | **Completed ([Journal `#022`](journal/022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md)):** Fine-tuned `google/t5gemma-2-270m-270m` (`368.42M` active text / `~191.6 MB` Q4 text-only; `417.60M` unused SigLIP vision tower frozen on CPU = `786.03M` total) on `39,439` leak-free full-SQL rows (SFT `val_sel: 2.195 → 0.153`) + tested Stage 2 raw-SQL execution-verified GRPO (`681` contrastive Spider Train groups). | **SFT Champion beats `5.1B` `Gemma 4 E2B` on Full Spider & Syn; Raw-SQL GRPO Negative Result:** **`T5Gemma2_270M_SFT`** hit **`74.18%`** Full Spider (`+4.16 pp` > `Gemma 4`, `97.4%` valid), **`59.09%`** Full Spider-Syn (`+2.51 pp` > `Gemma 4`), **`26.60%`** BIRD With-Ev (`> Qwen3.5-2B` & `UltraBERT v1.2`), `1.48%` (`2/135`) Spider 2.0-Lite, and `100%/95%` safety (`1,108 ms` CPU / `574 ms` GPU; hallucinated `pets` table on `concert_singer` probe). Unconstrained 262k-vocab raw-SQL GRPO regressed `-5.7` to `-7.7 pp` (`66.4%` Spider / `20.9%` BIRD) due to KL drift; SFT retained. |
| **2b** | **`E9b`** *(Track B · **COMPLETED**)* | **Zero-Shot Modern Causal Reference Baselines** | **Completed ([Journals `#019`](journal/019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) & [`#020`](journal/020-phase8b-track-a-value-grounding-restored-four-suite-eval.md)):** Benchmarked **`Qwen/Qwen3.5-0.8B`**, **`LiquidAI/LFM2.5-1.2B-Instruct`**, **`Qwen/Qwen3.5-2B`**, and **`google/gemma-4-E2B-it`** head-to-head vs. value-grounded Track A across all 4 standing suites (`27,490` graded SQLite executions). | `M4_UltraBERT` (`103.5 MB`) beats `Qwen3.5-0.8B` & `LFM2.5-1.2B` on **all 4 suites**, beats `2.21B` `Qwen3.5-2B` on Full Spider-Syn (`44.2%` vs `43.3%`) & BIRD Mini-500 No-Ev (`11.0%` vs `9.6%`), and both Track A champions beat `5.1B` `Gemma 4 E2B` on Tier-1 Spider (`76.8–80.6%` vs `74.1%`) & Spider-Syn (`65.8–67.2%` vs `57.9%`); `Gemma 4 E2B` leads Full Spider (`70.0%` vs `51.9%`) & BIRD With-Ev (`40.2%` vs `18.1%`); all single-shot models score `0–2.2%` on Spider 2.0-Lite. |
| **3** | **`E8a`** *(Track A)* | **Cross-Architecture Soft-Logit KD (`UltraBERT → P3a_H9`)** | Orthogonal to the `85%+` ceiling — run specifically to strengthen the `<25 MB` browser/WASM tier at `0 MB` extra weight cost. Soft-logit KL + gold CE from `M4_UltraBERT_150M_GRPO` (`92.1%` Orac8) into `P3a_H9` (`18.86M`) on the `30,607`-row corpus + 1-round SQLite GRPO. | `≥ +1.5 pp` Spider Dev EX or `≥ +2.0 pp` Spider-Syn EX over `P3a_H9_GRPO` (`76.84%` / `65.79%`) at fixed `21.39 MB` INT8. |
| **3b** | **`E8c`** *(Track A)* | **Zero-Byte Synonym-Paraphrase Augmentation *(Preferred over Engram)*** | Closes the `-11.0` to `-13.4 pp` Spider-Syn unseen-synonym gap at **`0 MB` inference overhead**: generate schema-grounded synonym paraphrases across Spider Train + BIRD Train + Gretel (our `18,693` H9 external rows currently have *zero* synonym augmentation). *(Note on `RQ6` / `H4` Engram: hashed input 2-gram/3-gram tables only memorize seen surface phrases and add `10–30+ MB` of sparse weights, so Engram is demoted to an optional low-priority negative-control ablation; output-side SQL n-grams remain explicitly rejected.)* | `≥ +3.0 pp` Official Spider-Syn EX and `≥ +5.0 pp` `val_unseen_paraphrase` at **`0 MB`** extra model size. |
| **4** | **`E8d`** *(Product)* | **2-Stage Schema Pruner, Aliases & Thin Python/JS SDK** | **Deferred until after `E9a` settles Track A vs. Track B** so we don't package twice. Build a `2–5 ms` BM25 + tiny-embedding table pruner (with 1-hop FK expansion + business-glossary column aliases) scaling `max_seq_len=512` models to `50–500+` table enterprise DBs, plus Postgres/MySQL compiler emitters (see [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)). | `≥ 95%` gold-table recall@`8` with `< 5 ms` pruning overhead and zero regression on `≤ 12`-table schemas. |

### Production Deployment Playbook (Not an Active Research Gate)

- **`E10` — Shared Domain LoRA / GRPO:** Documented as a production deployment recipe in [INTEGRATION_GUIDE.md §4](INTEGRATION_GUIDE.md#4-when-should-someone-use-a-small-lora-or-short-grpo-fine-tune) rather than an active synthetic experiment. Only execute when a concrete target enterprise database provides `≥200–2,000` real verified `(question, SQL)` logs — training one shared domain adapter (never per-DB LoRA) while keeping dynamic schema conditioning and `≥ 90%` cross-schema abstention safety intact.

---

## Post-Audit Dual-Goal Execution Roadmap (Phases 11–13: OSS Beta + Publishable Paper, Adopted 2027-01-02)

*Following the independent technical assessment in [AUDIT.md](AUDIT.md) (findings `F1–F6`) and Phase 10's Track B `T5Gemma 2` result (`E9a`), the project commits to **both** an installable open-source beta / portfolio kit (flagship **`20.97 MB` `P3a_H11_v12` ONNX INT8 CPU/WASM parser**) **and** a rigorous publishable research study (targeting EMNLP/ACL/MLSys, or NeurIPS if pilot scaling is decisive), executed in three strict milestones:*

| Milestone & Phase | Audit Items | Scope & Key Deliverables | Status & Exit Gate |
| --- | :---: | --- | --- |
| **Milestone 1 · Phase 11** *(P0 Credibility Sprint)* | **`A2` + `A3` + `A4` + `A5`** | Single-artifact end-to-end shipped ONNX CPU benchmark (SHA-256 pinned, `0` DB calls, cold/warm `p50`/`p95` breakdown, PyTorch Greedy parity), fail-closed split guard (`tiny_text_to_sql/split_guard.py`) + provenance manifest + overlap fixture tests, verified v1.1/v1.2 gold grammar coverage vs. conditional EX & paired `v1.1 → v1.2` win/loss matrices, and unified single-threshold (`tau=0.50`) + `seq_mean_prob` risk–coverage curves. | **COMPLETED ([Journal `#023`](journal/023-phase11-p0-credibility-audit-onnx-cpu-risk-coverage-and-coverage-decomposition.md)):** `20.97 MB` `P3a_H11_v12` (`63.44%` Full Spider / `70.41%` v1.2-sup at `19.93 ms` E2E CPU `p50`, `-0.97 pp` vs PT; `81.3%–85.7%` accepted EX via `seq_mean_prob` gating); `104.29 MB` `UltraBERT_v12` (`65.96%` Full Spider / `73.84%` v1.2-sup > `5.1B` Gemma 4 `72.13%`, `45.67%` v1.2-sup BIRD > `368M` T5Gemma 2 `42.95%`, at honest `108.15 ms` E2E CPU `p50`); `0` sealed/BIRD/unseen leakage verified (`3/3` split-guard tests pass). |
| **Milestone 2 · Phase 12** *(P1 OSS Beta & Portfolio Kit)* | **`A6` + `A8` + `A1`** | Clean translation/execution boundary (`translate()` returning SQL, bound params, referenced tables/cols, `p_abstain`, `seq_mean_prob`, refusal reason; preview-by-default; read-only + table/column allowlists), pinned installable Python package + upgraded `20.97 MB` v1.2 browser WASM demo, model card w/ SHA-256 checksums & license/redistribution inventory, clean-venv smoke test, and a personal technical walkthrough kit (1 pass, 1 real failure, 1 refusal). | **NEXT:** Fresh developer can install a tagged version, run offline translation with confidence/refusal policy, reproduce smoke metrics without private files, and review the verified SQL Support Matrix. |
| **Milestone 3 · Phase 13** *(P2 Controlled Paper Study)* | **`A10` + `A11` + `A12`** | **36-run matched-backbone representation capacity pilot** (`4` outputs: Raw SQL, SQL+Copy, Constrained SQL+Copy, Pointer-IR × `3` matched sizes: `~5M`, `~19M`, `~75M` × `3` seeds, diagnosing the legacy `0%` direct-SQL control first), **fresh independent confirmatory holdout** with domain- & query-family-clustered paired bootstrap CIs (+ Spider distilled test-suite eval, fixing `F4`), and a focused claim–evidence paper draft (*"How Much Neural Capacity Does Text-to-SQL Require? The Role of Structured Output Representations"*). | **PLANNED:** Independent reader can reproduce the central capacity-vs-representation figure with matched controls, seed variance, and clustered paired intervals. |
