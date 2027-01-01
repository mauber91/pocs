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

## Extended Protocol — 2-Track Model Family Roadmap (`v2.5` & `v3`, Added 2026-12-31)

*Original Phases 1–4 above were completed and extended through Phase 7 (`H10`, [Journal `#017`](journal/017-phase7-h10-modern-encoders-edgecoder-ettin-ultrabert.md)), establishing a verified 2-tier pure-CPU Pointer-IR frontier (`21.39 MB` `P3a_H9_GRPO` at `76.8%` Spider Dev EX and `227.29 MB` `W4A32` `M4_UltraBERT_150M_GRPO` at `80.6%` Spider Dev EX; `test_sealed.jsonl` remains permanently frozen). The experiments below formalize the next phases across both tracks of the model family while maintaining strictly zero Spider Dev peeking.*

### Track A Refinements (`v2.5` — Pointer-IR Neuro-Symbolic Family)

| Experiment | Hypothesis / Target | Method | Falsifiable Gate |
| --- | --- | --- | --- |
| **`E8a` — Cross-Architecture Soft-Logit KD** | Transferring `M4_UltraBERT_150M_GRPO` (`80.6%` / `92.1%` Orac8) step-level Pointer-IR distributions into `P3a_H9` (`18.86M`) improves the `<25 MB` browser tier at `0 MB` extra weight cost. | Soft-logit KL + gold CE on the `30,607`-row / `16,350`-schema corpus, followed by 1-round SQLite-verified GRPO; select strictly on Synthetic v2 `val_unseen_schema + xSynth`. | `≥ +1.5 pp` Spider Dev EX or `≥ +2.0 pp` Spider-Syn EX over `P3a_H9_GRPO` (`76.84%` / `65.79%`) at fixed `21.39 MB` INT8. |
| **`E8b` — Embedding Table Compression (`UltraBERT-150M`)** | Quantizing `UltraBERT-150M`'s untouched `144 MB` FP32 `Gather` embedding table to INT8/FP16 halves the `W4A32` CPU bundle without triggering the SwiGLU `A8` collapse. | Compress only embedding lookup weights while keeping all SwiGLU activations in FP32 (`W4A32` MatMuls + `W8` Gather). | Bundle size `≤ 125 MB` (down from `227.29 MB`) with `≤ 0.5 pp` EX drop from `78.90%` Greedy CPU EX and `≤ 100 ms` CPU p50. |
| **`E8c` — Input-Side N-Gram Engram (`RQ6` / `H4`)** | A gated, hashed 2-gram / 3-gram lookup on **encoder input** (English question + schema phrases) closes the `-11.0` to `-13.4 pp` Spider-Syn synonym drop at $O(1)$ lookup cost. *(Output-side SQL action/keyword n-grams are explicitly excluded as redundant with the 54-token Pointer-IR + EBNF mask.)* | Compare matched backbones with vs. without gated input Engram (`5–30 MB` bucket sweep); report total size (weights + Engram table) and RAM. | `≥ +3.0 pp` Official Spider-Syn EX and `≥ +5.0 pp` `val_unseen_paraphrase` at documented disk/RAM overhead. |
| **`E8d` — 2-Stage Schema Pruner, Aliases & Thin SDK** | A `2–5 ms` Stage-1 BM25 + tiny-embedding table pruner (with 1-hop FK expansion and optional business-glossary column aliases) scales `max_seq_len=512` Pointer-IR models to `50–500+` table enterprise DBs. | Benchmark table/column recall@`K` (`K ∈ {5, 8, 10}`) + end-to-end EX on multi-DB / wide-schema suites (incl. BIRD wide schemas & synthetic alias tests); package thin Python/JS SDK + Postgres/MySQL compiler emitters (see [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)). | `≥ 95%` gold-table recall@`8` with `< 5 ms` pruning overhead and zero regression on `≤ 12`-table schemas. |

### Track B — Standard Hugging Face Zero-SDK Family (`v3` — Plain-Text `DDL + Question → SQL`)

*Tests whether stock `transformers`-convention models (zero custom SDK, no `trust_remote_code`, native `transformers` / `Ollama` / `llama.cpp` / `vLLM` / `Transformers.js` compatibility) can push unseen-DB accuracy toward `85%+` and cover Tier-2 SQL (`LEFT JOIN`, nested subqueries, `UNION`/`INTERSECT`/`EXCEPT`, window functions), benchmarked directly against Track A.*

| Experiment | Candidate Models | Training & Decoding Protocol | Head-to-Head Metrics vs. Track A |
| --- | --- | --- | --- |
| **`E9a` — Pretrained Encoder-Decoder** | **`T5Gemma 2`** (`google/t5gemma-2-270m-270m`, `~370M` tied-embedding Gemma 3 seq2seq) & `T5Gemma-Small` (`~310M`) | Plain-text `CREATE TABLE ...` DDL + matched cell hints + English → raw SQL text via stock `model.generate()`. Train SFT + Execution-Verified GRPO (`RLVR`) on `16,350` schemas + Tier-2 SQL examples. Optional ablation: SQL-keyword n-gram speculative draft decoding for latency only. | (1) Official Spider Dev Tier-1 (`n=583`) & **Full Spider Dev (`n=1,034`)** EX; (2) Spider-Syn EX; (3) Quantized disk size & pure-CPU p50/p95 latency; (4) Invalid-SQL / hallucinated-column / unparameterized-safety error rate without EBNF masking; (5) Cross-schema refusal (`xSynth`/`xSpider`). |
| **`E9b` — Compact Causal Drop-In** | `0.5B–1.5B` causal LLM fine-tune (standard HF + GGUF for `Ollama` / `llama.cpp` / `vLLM`) | Identical prompt/data/RLVR protocol to `E9a` for apples-to-apples seq2seq vs. causal comparison. | Same 5 metrics as `E9a`, mapping the complete `10 MB → 1 GB` Pareto curve across both Pointer-IR (Track A) and Standard HF (Track B). |

### Optional Domain Adaptation (`E10` — Shared LoRA / Domain GRPO)

- **Scope:** Validate single shared domain/organization LoRA + 1–2 epochs of Execution-Verified GRPO on `200–2,000` verified domain `(question, SQL)` logs **while keeping dynamic schema conditioning intact** (never per-DB LoRA).
- **Decision gate:** Demonstrate `≥ +8 pp` in-domain lift (e.g., `~80% → 90%+` on proprietary jargon/metrics) with **zero breakage** under simulated `ALTER TABLE` schema migrations and `≥ 90%` retention of cross-schema abstention safety.
