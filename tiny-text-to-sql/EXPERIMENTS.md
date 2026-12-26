# Tiny text-to-SQL — initial experimental protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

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
