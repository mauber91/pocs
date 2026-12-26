# Composable Small-Model Systems

**Status:** cumulative follow-up research proposal · **Last revised:** 2026-12-26  
[Integration and experimental roadmap](EXPERIMENTS.md)

## Central research question

Can small, specialized models become significantly more capable, adaptable and efficient by combining task-specific architecture, learned conditional memory, targeted weight interventions, and user-level adaptation — without depending on brute-force neural scaling?

This is a separate fifth project that synthesizes the other four proposals. It can develop cumulatively as those projects produce reliable components and evaluation results. It does not require all four to be complete to begin, and none of the original projects depends on this integration.

This is a research program about the **composition of techniques**, not a presumption that the four techniques must all reside in the same transformer. A hybrid system is acceptable, and a simpler system winning is a valid result.

## Building blocks

| Independent project | Candidate contribution | Evidence required before integration |
| --- | --- | --- |
| [Tiny text-to-SQL](../tiny-text-to-sql/README.md) | A small task specialist, schema-conditioned structured output, compiler and deterministic grader | A measured accuracy–size baseline on held-out schemas and complexity tiers |
| [Engram conditional memory](../engram-memory/README.md) | Learned n-gram lookups that supplement a small backbone | A causally valid, trained memory module and controlled comparisons against no memory, randomized keys and retrieval |
| [Weight-space mapping](../weight-space-mapping/README.md) | Checkpoint-specific, verifiable programs for targeted capability or behavior edits | Replicated intervention efficacy and retention; compatibility and rollback demonstrated |
| [Browser model personalization](../browser-model-personalization/README.md) | Local feature-scoped inference, explicit user-state controls and lightweight adaptation | Functional correctness, learning curves, local resource measurements and privacy controls |

## Proposed system

```mermaid
flowchart TD
    A[Request and feature-specific context] --> S[Small specialized model]
    E[Shared conditional n-gram memory] --> S
    P[Explicit settings and local user profile] --> S
    W[Optional verified checkpoint-specific weight update] --> S
    S --> I[Constrained structured intent]
    I --> V[Deterministic schema validation / compiler]
    V --> R[Read-only execution or authorized UI action]
    R --> F[Consented user corrections and regression evidence]
    F --> G[Choose cheapest useful adaptation]
    G --> P
    G -->|Only after verification| W
```

The model's shared weights handle feature-specific semantics. Optional learned memory augments reusable patterns; user preferences remain distinct from shared memory. A valid edit may alter a small subset of the network, but an explicit saved setting or micro-ranker should not be replaced by weight editing unless evidence supports the change.

The application owns permissions, schema validation, deterministic SQL compilation or UI actions, and error handling. The feedback loop does not autonomously expand permissions. The initial system can use synthetic feedback without collecting personal data.

## Cumulative integration paths

Recommended default sequence, subject to the earliest available successful component:

1. **Specialist + memory:** use tiny text-to-SQL as a controlled task. Add a learned n-gram memory to a compact semantic parser and measure whether the same accuracy can be achieved with a smaller backbone or better accuracy with matched total cost.
2. **Specialist + personalization:** expose the specialist as a feature of a local browser app. Customize legitimate preferences (display style, explicitly chosen defaults, interaction patterns) without overriding query meaning or permissions.
3. **Targeted weight interventions:** bring validated weight programs into the specialist (or a related feature model) for narrow, clearly defined capability repair or learning a reusable behavior. Compare them with non-weight personalization and LoRA; do not assume causal mapping transfers to a new architecture.
4. **Unified configuration:** test combinations that proved useful separately, compare against simpler and stronger baselines, and identify interactions. Re-evaluate both model correctness and browser resources with the combined configuration.

Steps 1 and 2 can proceed independently. A second complementary path is **weight-space editing + browser adaptation** on the Mosaic-style dashboard before the text-to-SQL specialist is ready. That lets the integration accrue two independent pairwise studies rather than block on a single sequence. Combining all four is a later milestone, not a requirement for valuable intermediate publications.

## Research questions

1. Which techniques are complementary, redundant, or antagonistic when attached to a small specialist?
2. Does learned memory expand useful capacity at a lower total runtime/storage cost than increasing the backbone size?
3. Can targeted edits improve a bounded behavior or novel composition without breaking memory-mediated capabilities, schema grounding or unrelated functionality?
4. When does per-user weight adaptation improve upon explicit settings, prompts and a local preference ranker? Is that benefit worth its upgrade and validation cost?
5. At matched final quality, what is the smallest deployable system — counting backbone, memory, ranker, adapter, tokenizer, compiler and runtime overhead?
6. Can the combined system generalize to unseen schemas, task combinations and users, while preserving user control and safe authorized execution?
7. Do results transfer beyond SQL, e.g. to constrained generative UI/workflow actions, and across device/runtime/model revisions?

## Hypotheses (unverified)

- H1: learned conditional memory and specialized structure can improve some task-quality/resource frontiers, but memory lookup and training overhead may erase gains.
- H2: explicit user state or micro-ranking is sufficient for many personalization needs; targeted weight programs may have incremental value for certain implicit or compositional behaviors.
- H3: interactions between memory and weight interventions can cause regressions or invalidate previously good edits; independent improvements are not automatically additive.
- H4: a staged hybrid configuration can beat a single larger general-purpose model on some narrowly scoped tasks at matched quality or operational cost. Broad general intelligence is not the claim.

## Scope and safeguards

- Begin with the small-model budgets from each constituent project; toy pilots first, preferably a 5M–300M specialist and sub-1B deployment target. Engram components with larger total memory remain research comparators, not an automatic fit for consumer browsers.
- Use the RTX 4090 and DGX Spark for controlled training and experiments; measure actual deployment on representative consumer laptops. No claim of browser-native training or compatibility until measured.
- Build adapters at explicit interfaces rather than requiring all projects to share a checkpoint, tokenizer, or architecture. Pin artifact revisions, memory fusion design, weight-program applicability and browser export capability.
- Use public/synthetic data, reserve held-out evaluation sets, and preserve explicit user consent, reset/rollback, authorized action validation and read-only SQL sandboxing. Shared learned memory must never silently absorb private user history.
- No implementation or experiment results currently exist for this integration project.

## Intended contribution

A reproducible empirical framework for designing composable, small, specialized AI systems. The outcome is a decision matrix and measured quality/resource frontier explaining **which building blocks matter, under which conditions, and how their interactions change the trade-offs**. Useful pairwise findings, failures and negative interactions can each become standalone research outputs.

See the [staged experiments](EXPERIMENTS.md) for progression gates and concrete evaluation methodology. The four linked component briefs contain their primary literature and individual baselines.
