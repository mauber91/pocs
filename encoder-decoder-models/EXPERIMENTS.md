# Small encoder-decoder models — initial experimental protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

## Phase 1 — tasks, data and baselines

Use a narrow but diverse initial workload with repeatable semantic grading.

| Task | Input | Output | Primary metric |
| --- | --- | --- | --- |
| Intent/slot extraction | Short user request | Fixed labels and typed slots | Joint exact accuracy |
| UI configuration | Natural language + supported widget schema | Valid JSON/typed IR | Semantic field accuracy + validity |
| Text-to-SQL | Question + schema metadata | Read-only SQL or equivalent IR | Test-suite execution accuracy |
| Context-grounded transformation | Increasing-length source text + instructions | Short answer or transformed text | Exact/semantic accuracy on a defined answer set |

Reuse the tiny text-to-SQL evaluation approach with independently held-out schemas and query skeletons. For JSON and intent tasks, split by template family, paraphrase, entity combinations and supported capabilities. Preserve disjoint test splits and log dataset provenance. Vary input length and output complexity independently where possible.

Include simple deterministic rules/template baselines and encoder-only prediction heads with a deterministic compiler for bounded outputs. Ensure all models receive equivalent information and output expressivity. For open-ended transformations, compare only architectures capable of the requested output.

### Practical pretrained comparison

- T5-small (~60M) / FLAN-T5-small as historical references.
- T5Gemma Small (select actual model revision and parameter count) and T5Gemma 2 270M-270M (~370M text parameters).
- Comparable small decoder-only checkpoints (e.g., Qwen or Liquid LFM, with exact revisions and size verified at run time).
- Compact encoder-only checkpoint (e.g., EdgeCoder or Ettin) with trained structured heads for supported tasks.

Normalize fine-tuning/evaluation budgets where practical. Report pretraining differences, licenses, actual model size including embeddings and any vision modules loaded, and tokenizer differences. This practical comparison cannot isolate architecture causally.

## Phase 2 — controlled architecture sweep

Train compact Transformers using a common tokenizer, task data, optimization schedule and matched parameter budgets. For architecture-specific pretraining, use a common source corpus, record tokens and FLOPs separately, and compare both matched-data and matched-compute regimes where feasible. Test randomly initialized supervised models separately from pretrained models.

| Total learned parameter budget (approx.) | Purpose |
| --- | --- |
| 10M | Extreme compactness |
| 30M | Lightweight starting point |
| 60M | Historical T5-small scale |
| 100M | Mid-scale control |
| 300–400M | Modern small pretrained-model scale (optional controlled run) |

Begin near 30–60M. Adjust depths, widths and embeddings to reach feasible parameter targets, and publish actual counts and training FLOPs. Avoid claims that architectures are matched if their budgets diverge materially.

At a fixed budget, vary the encoder / decoder split in the non-shared learned parameters:

| Encoder share | Decoder share | Hypothesis |
| --- | --- | --- |
| 0% | 100% | Causal decoder-only control (no cross-attention) |
| 25% | 75% | Generation-heavy |
| 50% | 50% | Symmetric baseline |
| 75% | 25% | Input-understanding-heavy |
| 90% | 10% | Extremely small decoder, if feasible |

Shared embeddings/output embeddings count once toward total parameters; specify cross-attention allocation and measure actual ratios. A nominal 300M encoder / 50M decoder is an illustrative architecture, not a published result.

Compare depth allocation first at a common supported hidden width, then vary width/depth jointly if the initial sweep warrants it. Use projection layers where needed and count their costs. Include at least three seeds for key comparisons and confidence intervals for task metrics.

## Phase 3 — isolate mechanisms

1. Bidirectional encoder vs causal encoder, holding the rest of the encoder-decoder architecture fixed.
2. Conventional cross-attention vs merged attention where implementation supports it, with parameter and compute accounting.
3. Shared vs separate embedding tables at fixed dimensions; run matched-total-budget comparisons separately.
4. Prefix-LM/span-corruption vs causal objectives, with same-corpus controls and explicit target-token/FLOP accounting.
5. Direct generation vs constrained decoding vs structured prediction + compiler using the same expressivity and grading rules.
6. Input-length / output-length sweeps, including long schema inputs and short outputs, and tasks with longer generated sequences.

Change one mechanism at a time where possible. Retain failed runs and report where clean controls cannot be constructed.

## Phase 4 — deployment and adaptation

Benchmark best configurations on RTX 4090 and DGX Spark using pinned runtimes, then CPU and a representative consumer laptop/browser when export is supported. Report unsupported export paths rather than replacing them silently. Separate encoder time, decoder prefill/cross-attention cache setup, time to first output, inter-token latency and end-to-end task latency. Compare single-request and batched inference, cold start and warmed runs, identical inputs and task-correct output lengths. Measure peak RAM/VRAM including encoder outputs, KV/cross-attention cache, tokenizer and runtime.

Evaluate FP16/BF16 and feasible INT8/INT4 exports; count actual on-disk bytes and quantization metadata, measure accuracy retention rather than assuming equivalent numerical behavior.

Optional follow-ups: freeze encoder vs freeze decoder, matched-trainable-budget LoRA and full fine-tuning, evaluate corrections on new preferences plus held-out original tasks. Conditional memory and targeted weight interventions should first be tested independently with matched total parameter/storage/compute controls.

## Evaluation and reporting

Primary: task correctness at fixed total parameter budget, training compute and task coverage. Secondary: p50/p95 end-to-end latency, TTFT, incremental decode ms/token, tokens/s, peak memory, model download size including tokenizer, training time/compute, validity, calibration and abstention. Report quality/resource Pareto frontiers rather than aggregating unlike tasks into a single unexplained score.

Predeclare relevant quality floors and budget tolerances after validation pilots, before evaluating sealed final tests. Avoid leakage through template overlap, pretrained dataset exposure where identifiable, or repeated test-set tuning. Record seed, checkpoint/data revision, hardware, runtime, precision, batch size, input/output length and actual parameter breakdown.

## Initial deliverables

- A small controlled architecture harness, task generator and evaluation suite.
- A reproducible baseline table and quality-vs-size/latency graphs for the first task.
- A parameter-allocation heatmap across task/input-output regimes and an error analysis.
- A brief report describing where the specialized encoder-decoder approach wins, ties or loses.

## Open questions

- Is the first task SQL or widget JSON? Start with whichever has a verified deterministic grader available.
- Which pretraining recipe can be afforded on the available hardware? Begin with supervised controlled models and a separately labeled pretrained pilot if full pretraining is too expensive.
- How small can the decoder become before compositional generation quality degrades?
- What fraction of measured latency comes from encoder compute, cached cross-attention and autoregressive decoding?
- Can architecture-specific optimization improve small-model efficiency enough to justify maintaining a separate deployment stack?
