# Composable Small-Model Systems — staged integration protocol

**Status:** proposed; no results. Start with the [research brief](README.md).

## Governing principle

Integration is a hypothesis to test, not a mandatory architecture. Use a common task and grader, add one independently validated component at a time, and measure its marginal and interaction effects. Do not conflate an easier task, more training information, or extra compute with a benefit from the new component.

## Milestones and gates

| Stage | System | Primary test | Gate to proceed |
| --- | --- | --- | --- |
| 0 | Tiny specialist + deterministic compiler | English + schema to valid/read-only SQL | Locked held-out data, reference models, reproducible quality/size curve |
| 1A | Specialist + learned conditional memory | Fixed backbone and matched-total-budget comparisons across n-gram orders | Repeatable held-out gains or a documented null result; runtime/table costs measured |
| 1B | Specialist + local personalization | User preference learning on discretionary choices, without semantic drift | Measurable learning curve, no unauthorized actions, reset/rollback, browser feasibility |
| 1C (parallel option) | Browser feature + targeted weight program | Compare explicit state, prompt, ranker, LoRA and verified targeted edits | Repeated target improvement and retention; compatible artifact/export and safe rollback |
| 2 | Best supported pair + third component | Incremental benefit or interference | Positive marginal result at declared quality/resource threshold; otherwise retain simpler configuration |
| 3 | Candidate four-technique system | Pairwise interactions and joint frontier across tasks, users and hardware | Held-out, replicated, cost-accounted comparison; no additional components without evidence of value |

The stages can be reordered based on individual-project readiness. Stage 1A is the recommended first pair because SQL semantics supply automatic grading; Stage 1C provides a separate path using the existing browser dashboard concept. Pairwise null results do not block other paths. If an individual technique is unsuccessful, keep it as a negative control rather than forcing it into production.

## Common task environment: schema-conditioned SQL

Reuse the [tiny text-to-SQL protocol](../tiny-text-to-sql/EXPERIMENTS.md). Use a versioned synthetic relational corpus with multiple database instances per schema and guarded read-only execution. Keep English questions, schema metadata, allowed SQL subset, resource budget and hidden grading comparable.

Separate functional correctness (returns intended result) from discretionary preferences (format, chart, sorting when not specified, saved presentation defaults). If a query demands exact ordering/grouping/filtering, a learned preference must not override it. The application may personalize visual presentation or ask for clarification; it must not quietly change semantic meaning. When ranking user-preferred output is evaluated, label which alternatives are semantically equivalent or explicitly allowed.

Reserve independent final holdouts for unseen schemas, templates, novel compositions, user profiles, paraphrases and future feedback sequences. Reuse the component projects' validation data for exploration only, not the final integration holdout. Include intentionally ambiguous tasks and score safe clarification/abstention under a predeclared coverage policy.

## Baselines and ablation matrix

Keep specialization and the SQL grammar/IR compiler constant within the primary integration study. Compare a same-family no-memory specialist and practical larger dense/general-purpose references. A separate structured-vs-text output ablation can assess the contribution of deterministic compilation.

After individual feasibility, evaluate the following conceptual factors on a compatible model family:

| Configuration | Learned memory | Targeted weight program | Learned personalization |
| --- | --- | --- | --- |
| Specialist | Off | Off | Off |
| Memory | On | Off | Off |
| Weight edit | Off | On | Off |
| Personalization | Off | Off | On |
| Memory + weight edit | On | On | Off |
| Memory + personalization | On | Off | On |
| Weight edit + personalization | Off | On | On |
| All three added | On | On | On |

Explicit user settings and the same deterministic guardrails remain available to every condition. The personalization factor refers to the chosen independently evaluated learned mechanism; a weight-edit condition should use a distinct predeclared capability repair, so that the two factors are not duplicate labels for the same operation. Explore alternative personalized weight adaptation as a separate contrast where the definition remains identifiable.

Start with one pair, not a complete factorial sweep. Only run the full matrix if component results, hardware and compatibility justify it. Use matched data, adaptation feedback, checkpoints/tokenizers within a family, selection/training budget, and decoding settings where feasible. Analyze both fixed neural backbone and matched total-parameter/storage/latency comparisons; training regimes and architectural differences may prevent exact matching, and must be disclosed. Include ordinary RAG, shuffled memory key, prompt/profile, micro-ranker and LoRA controls as appropriate.

For an interaction between two modules A and B, quantify the paired effect on the same score: score(A+B) - score(A) - score(B) + score(base), with uncertainty. A positive accuracy interaction does not imply a favorable resource interaction. Repeat key experiments across seeds and tasks.

## Compatibility contract

- **Specialist:** versioned schema/action representation, deterministic parser/compiler, golden fixtures and test-suite evaluator.
- **Memory:** tokenizer/key definition, learned table and projection/fusion module, table/compute budget, training procedure and frozen revision.
- **Weight program:** required architecture/checkpoint, allowed write scope, deterministic input/output artifact digest, tests, delta metadata, application/undo procedure. Re-run on memory-augmented architectures only after localization and compatibility checks.
- **User adaptation:** structured feedback schema, local consent/state, base-version compatibility metadata, user-specific artifacts, quality/retention gate and reset.
- **End-to-end runner:** isolated read-only databases/action sandbox, resource limits, common logging, and hardware/runtime metadata.

Keep the shared memory distinct from personalized data unless a future isolated user-memory experiment explicitly warrants it. Do not rely on a generated model patch without isolated execution, validation and rollback.

## Measurements

- **Functional quality:** held-out semantic execution/test-suite accuracy, capability acquisition/repair, regression rate, unsupported/ambiguous task coverage and failure categories.
- **Personalization:** discretionary-choice accuracy, corrections per task, generalization to new contexts, learning curves, explicit-request precedence and preference reset.
- **Efficiency:** active vs total parameters/bytes including memory and auxiliary learned components, package size including tokenizer/runtime artifacts, GPU/CPU RAM, cold/warm latency, p50/p95 end-to-end execution, throughput, adaptation wall time and download/update cost.
- **Reliability:** schema validity, compiler/validator rejection, fallback frequency, retention after edits, edit-order effects, model-upgrade/quantization compatibility and reproducibility.
- **Privacy/security:** raw feedback location and consent, user isolation, no authorization bypass; verify SQL single-statement read-only enforcement. No real private data in early experiments.

Set objective accuracy and coverage floors before final tests and show Pareto frontiers rather than claiming a universally best system. Use paired evaluations and repeat seeds with raw counts/uncertainty. Record extra per-component training, retrieval, compiler overhead and engineering complexity, as well as runtime performance.

## Second domain and publication plan

When SQL is stable, port the same evaluation principles to a Mosaic-style constrained UI/workflow feature, using structured actions and deterministic validation. Design a separate held-out task distribution, since task specialization and user-value metrics differ. Test whether conclusions transfer, instead of pooling incompatible metrics.

Potential incremental outputs:

1. Engram + tiny specialist: memory vs backbone scaling, including null results.
2. Browser personalization + WSP: adaptation quality, retention, resource cost and local deployment.
3. Add either independently verified third building block; characterize pair/triple interactions.
4. Consolidated report documenting the best measured configuration and when simpler alternatives win.

## Open decisions

- First integration pair: tiny SQL + Engram (recommended default) or browser adaptation + WSP (independent alternative if ready earlier).
- Whether to target a single composed model or hybrid system. Recommended: hybrid by default, with an integrated checkpoint as a comparison only when feasible.
- Which strictly discretionary preferences meaningfully benefit from personalization in the SQL interface? Start with presentation and explicitly configurable defaults, then validate on a broader feature.
- What total deployment budget and minimum accuracy/coverage are acceptable? Inherit predeclared component limits, measure one pilot and set an integration threshold before held-out testing.
- Does any shared architecture support memory, targeted edits and portable export simultaneously? Discover via compatibility pilots, not an assumed commitment.

No implementation, numerical findings or claimed performance improvements are recorded here; this is the research design.
