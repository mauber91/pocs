# Engram memory — initial experimental protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

## Phase 0 — low-cost retrieval baseline

Implement deterministic unigram/bigram/trigram indexing over a training-only corpus and compare (1) base model, (2) conventional lexical/semantic retrieval, and (3) n-gram lookup returning examples in context. Log retrieval coverage and allocation. This is an engineering sanity check only, not the learned-memory test.

## Phase 1 — learned conditional memory

Use a small causal transformer with a trainable lookup table and a gated/projection-based fusion module. Begin from a tiny controlled model or architecture-compatible checkpoint, choosing the training regime before comparing runs. Start with one insertion layer and fixed representation dimension. Define orders over the same tokenizer; separately test normalized identifier/AST keys for code once the token baseline works.

A suggested implementation hashes the preceding token window (including the current token) into one or more embedding heads, retrieves vectors, and projects/gates them into hidden states. Causal indexing must not expose future tokens, target SQL, or held-out labels. Follow and document deviations from the official architecture. Evaluate collisions explicitly.

| Factor | Initial levels |
| --- | --- |
| Backbone size | Toy 30–300M; subsequent ~0.5B, 1B, 3B; optional 5–7B |
| n-gram order | 1, 2, 3, 4; 5 if coverage warrants |
| Combined orders | 2+3, 2+3+4, optionally 2–5 |
| Table size | Pilot ~10M/50M/100M table parameters; choose a larger ladder after measurement |
| Memory location | On-device first; host memory or quantized storage in later profiling |
| Domains | Synthetic compositional patterns, code or schema-conditioned SQL; optional evidence-grounded legal domain |

Do not run a full factorial grid initially. Establish one working configuration, run one-factor ablations, then test cross-factor interactions around promising settings. At equal table capacity, control allocation across different orders; do not give the combined-order configuration extra parameters accidentally.

## Baselines and comparison budgets

- Same backbone, no added memory.
- Unigram-only learned table; parameter-matched randomized or shuffled keys; a non-memory extra-layer/width control.
- Each order and multi-order learned memory type.
- Same total parameter/storage budget with a denser backbone, where training is feasible. Also report a separate fixed-backbone, matched training-token comparison.
- Conventional RAG/context lookup with matched input budget, optionally combined with learned memory. Do not conflate context retrieval with hidden-state memory.
- Apply identical training corpus, tokenization (unless tokenization is an explicitly varied factor), optimization/tokens, checkpoints, seeds, precision and decoding policy. Report training FLOPs or measured compute rather than assuming parameter matching implies compute matching.

## Tasks, splits and grading

1. **Controlled synthetic:** generated compositional transduction/pattern recall with known grammar; randomize symbol names, hold out patterns or combinations, and include a fresh generator seed.
2. **Code:** HumanEval/MBPP held-out evaluations with hidden unit tests for generation; repository tasks with disjoint repositories (or disjoint module/time snapshots) for symbol resolution, completion and code changes. Include renamed identifiers and formatting variants.
3. **SQL:** restrict to read-only queries and evaluate unseen schemas, query skeletons and paraphrases with deterministic execution; optionally reuse the independent text-to-SQL harness.
4. **Legal evidence, later:** exact evidence/citation retrieval and answer validation against a clearly versioned public corpus; use the same evidence availability across conditions.

Remove duplicates/near-duplicates before splits and document checkpoint pretraining-contamination risks. Use test sets neither for training memory nor for setting hyperparameters. Distinguish seen n-gram keys from unseen keys and report frequency/length buckets.

## Metrics and measurement

Primary: paired task accuracy (exact match, execution/pass@1 or hidden-test success as appropriate), quality at a fixed compute/storage budget. Secondary: perplexity when meaningful, recall of rare patterns, coverage, collision rate, active vs total parameters, table size, training steps/tokens, peak GPU/host memory, decode tokens/s, prefill, TTFT, p50/p95 time per token, cold/warm caching, and energy if equipment permits. Use repeated timings, identical batch/sequence distributions and matched devices. Include failure taxonomy: missed keys, collisions, overfitting, parser/format failure, reasoning failures.

Run multiple seeds for key configurations; report mean/variation and paired confidence intervals across tasks, with raw counts. Plot accuracy vs backbone size, table size, total bytes and latency; show trade-offs rather than claiming universal superiority.

## Decision gates

- Gate A: lookup implementation is causal and deterministic, and no leakage is detected.
- Gate B: learned lookup beats the no-memory and randomized-key controls in at least one held-out setting (or document the null result).
- Gate C: repeated results justify moving from toy models to ~1–3B and a second task.
- Gate D: evaluate a larger dense comparator only if the cost fits the local hardware.

## Open questions before larger runs

- Prefer under 5B total parameters, or under 5B backbone with a larger table? Default pilot: both under 10B.
- First domain: code completion/symbol lookup or text-to-SQL? Recommended: controlled synthetic + code, or SQL if its evaluation harness is already ready.
- Train tiny models from scratch, retrofit/freeze an existing backbone, or both? Recommended: matched from-scratch toy comparison first; retrofit later with a separately matched control.
- How much training time per run and storage is acceptable? Set actual GPU-hour and disk limits after profiling one pilot.
- Does incremental memory updating need to be supported? Not needed for the initial static-memory study.
