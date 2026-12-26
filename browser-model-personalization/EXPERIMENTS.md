# Browser personalization — initial experimental protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

## Phase 0 — define one narrow feature

Recommended: a Mosaic-style dashboard backed by a component registry and deterministic renderer. A request maps to a validated action/JSON plan (add, remove, configure, resize or rearrange a widget, change chart aggregation, possibly multi-step workflows). Represent explicit user preferences as ordinary state. Use synthetic dashboard data and synthetic user profiles initially; no private logs.

Build a task generator and a deterministic grader. Example: a user frequently compares regions using grouped bar charts and prefers dense layouts; a held-out request about a new dataset should preserve the preference while still respecting the request's semantics. If a user explicitly asks for a line chart, the inferred preference must not override it. A second candidate feature is a constrained multi-step form/workflow action executor, selected only after the dashboard pilot.

## Phase 1 — standalone inference feasibility

Benchmark deterministic rules and non-generative prediction first. Proposed model ladder:

| Regime | Candidate sizes | Intended purpose |
| --- | --- | --- |
| Micro-network | ~10K, 100K, 500K, 1M, up to 10M | Ranker, classifier, preference policy |
| Small encoder | ~20–50M | Schema/action prediction, retrieval |
| Tiny generator | ~100M, ~300M, ~500M, sub-1B | Structured action generation |

These are targets, not fixed checkpoints. Choose browser-compatible licensed checkpoints and record tokenizer, export format, precision and runtime. Start with one model per useful regime. For any generator compare constrained JSON/action output with a fallback validation path. Measure full regeneration against incremental patches, including semantic correctness and preservation of unaffected components. A locally served model can establish a development baseline, but cannot satisfy the browser-local performance claims.

## Phase 2 — isolate personalization

Use an identical base task, model/checkpoint, task sequence, observation budget and output validator where applicable. Let each method see the same permitted feedback. Compare:

| Adaptation method | What changes per user |
| --- | --- |
| No personalization/static prompt | Nothing |
| Explicit settings + deterministic profile | Compact preferences/state |
| Reflective prompt evolution | Small revised instructions/profile (GEPA-style candidate) |
| Local example retrieval | Compact history/index under a fixed budget |
| Local micro-ranker / contextual preference model | Small trained weights, generator stays shared |
| Personalized LoRA | Per-user low-rank adapter |
| Reusable weight-space program | Checkpoint-dependent targeted transformation |
| Hypernetwork | Predicted small custom parameters, optional later |

Start with the first five (including simple controls). Add LoRA and weight edits after a clear baseline; hypernetwork training is a follow-up. If comparing cloud editing with local training, report privacy assumptions, compute location, and adaptation cost separately. Compare equal-feedback as well as equal-time/byte budgets.

A reusable WSP personalization proposal is W_user = W_base + delta(W_base, user_feedback), where the program returns a model-specific delta. Unlike a learned user preference file, the update must be validated for the exact base checkpoint; never assume it survives an upgrade.

## Evaluation design

- Simulated profiles with different marked preferences and interaction sequences. Include a neutral user, sparse feedback, contradictory/noisy feedback, preference drift and changing explicit commands.
- Use disjoint schemas/datasets/template families and future time slices for testing; keep final tasks and profiles out of design/training. Hold out both requests and users to evaluate adaptation to unseen users separately from adapting a known one.
- Control by replaying identical interaction sequences and corrections across methods. Later, an opt-in small user study can validate whether synthetic results translate to real preferences; no private data in this repo.
- Grader checks schema validity, functional action correctness, business constraints, explicit request precedence and preservation of unrelated state. Preference matching is only scored on genuinely discretionary choices. Log refused/invalid actions and fallback use separately.
- Compare ability retention across non-personalized task sets, catastrophic forgetting, and transfer across exported/quantized runtimes and base versions.

## Metrics

Primary: unseen-request functional accuracy, preference agreement on discretionary choices, and interventions/corrections per completed task. Learning curves vs 0, 5, 20 and 50 interactions (initial proposals).

Deployment: model/tokenizer download, per-user storage, cold start, time to first valid render/action (TTFR), warm end-to-end p50/p95 latency, peak memory, energy/battery impact if practical, validity/fallback rates, tokens emitted and device compatibility. Adaptation: training wall time, peak memory, update bytes, user-side and cloud cost, retention and reset/rollback behavior.

Measure on at least a representative laptop CPU and integrated GPU/WebGPU device where feasible, plus development hardware. Distinguish cold model download from cached runtime performance. Sub-100ms for simple micro-network actions is a hypothesis/target, not a promise; generative tasks need separate budgets.

## Gates and deliverables

1. Deterministic UI/action harness and a no-personalization baseline.
2. Local inference feasibility matrix and measured device profile; no weight adaptation yet.
3. Controlled personalization learning curves and a functional correctness floor; add micro-ranker and prompt/profile evolution.
4. Compare user-specific weight adaptation only if the simple mechanisms leave a meaningful deficit.
5. Publish a research report and reproducible browser demo with inspectable, resettable preferences.

## Open decisions

- First feature: dashboard personalization or a more complex multi-step workflow? Recommended dashboard because Mosaic provides a prototype and a testable action registry.
- What is personalization fundamentally supposed to learn? Recommended: implicit chart/layout/workflow choices, not settings the user explicitly specified.
- Is fully local adaptation a hard requirement or just local inference? Recommended: local inference as a hard target and compare local-first adaptation against optional simulated cloud updates.
- Pick a target device and acceptable download size, latency and memory before claiming deployment success.
- Define feedback semantics, minimum quality floor, regression tolerance and opt-in policy before involving actual users.
