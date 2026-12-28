# Lab Journal — `tiny-text-to-sql`

Reverse-chronological index of scientific journal entries documenting design revisions, implementation milestones, verification results, negative findings, and decision gates for `tiny-text-to-sql`.

Authored automatically under the repository rule in [`../../AGENTS.md`](../../AGENTS.md). Earlier entries and v1/v2 proposals are immutable; revisions or retractions are recorded in subsequent sequential entries.

| ID | Date | Title | Phase / Version | Status | Entry |
| --- | --- | --- | --- | --- | --- |
| `006` | `2026-12-28` | Step 1A leak-free schema-linking ablation (`AuxLink` + `45%` RATDrop) & pre-split Q/K/V ONNX INT8 (`21.39 MB`) | v2 / Phase 3 Entry | Mixed (`24/24`, `9.067s`; Step 1A neg.: `full131` `57.12%`/`40.88%`, `clean112` `56.60%`/`42.98%`; ONNX INT8 pos.: **`21.39 MB`**, Spider `58.66%`, `17.60 ms` p50 CPU) | [006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md](006-step1a-schema-linking-ablation-and-presplit-onnx-21mb.md) |
| `005` | `2026-12-26` | `P3a` (`18.86M`) error taxonomy, zero-retrain boosts, INT8/INT4 cliff & pure-CPU ONNX export | v2 / Phase 2 Post-Pilot | Completed (`24/24`, `8.959s`; Beam-4+Rerank `59.35%`/`43.16%`; ONNX INT8 `24.71 MB`, Spider `58.66%`, `17.22 ms` p50 CPU) | [005-p3a-diagnostics-quantization-and-onnx-cpu.md](005-p3a-diagnostics-quantization-and-onnx-cpu.md) |
| `004` | `2026-12-26` | Phase 2 neural pilot (`P1`, `P2`, `P3a`, `P3b` vs. `P0`) on RTX 4090 | v2 / Phase 2 Pilot | Completed (`P3a` `18.86M`: `val_iid` `100.0%` / Spider `58.15%` / Syn `42.11%`; `P3b` `34.76M`: `para` `51.93%` / Spider `53.34%`) | [004-phase2-neural-pilot-rtx4090.md](004-phase2-neural-pilot-rtx4090.md) |
| `003` | `2026-12-26` | Incremental EBNF grammar mask, multi-topology Synthetic v2, and P0 non-neural baseline | v2 / Phase 2 Entry | Passed (`24/24`, `9.055s`; P0 `val_iid` `61.04%` / `para` `9.87%` / Spider `17.50%` / Syn `10.88%`) | [003-grammar-mask-synthetic-v2-and-p0-baseline.md](003-grammar-mask-synthetic-v2-and-p0-baseline.md) |
| `002` | `2026-12-26` | Phase 1 hygiene fixes, synthetic disjoint dataset factory, and real Spider / Spider-Syn Tier-1 coverage analysis | v2 / Phase 1 | Passed (`19/19`, `4.445s`; Spider Tier-1 `56.38%` / `55.13%`) | [002-synthetic-dataset-factory-and-spider-tier1-coverage.md](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) |
| `001` | `2026-12-26` | Phase 1 Pointer-IR deterministic compiler, read-only grader, and Decision Gate 1 | v2 / Phase 1 | Passed (`15/15`, `0.247s`) | [001-phase1-pointer-ir-compiler-and-decision-gate-1.md](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) |
