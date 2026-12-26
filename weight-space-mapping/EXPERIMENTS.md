# Weight-space mapping — initial experimental protocol

**Status:** proposed; no results. Read the [research brief](README.md) first.

## Phase 1 — reproduce a controlled result

Use SCAN or an independently generated command grammar (e.g., actions, repetitions, ordering and composition). Train a small encoder-decoder or decoder-only transformer with known data construction and multiple seeds. Separate train, edit-design/selection, and sealed test splits. Construct two distinct evaluations:

- **Repair/recombination:** the primitive is known alone, but withheld compositions are not solved.
- **Acquisition:** the capability or primitive is absent from training. Make the unavailable information, rule or demonstrations explicit and give every comparable method an equal information budget.

Pin the public WeightCode paper, code, checkpoint and data revisions if reproducing its 257-weight SCAN experiment; otherwise label the study an independent analogue. Record parameter identities and edit counts, before/after accuracies, old-capability checks and all intervention selection choices.

## Phase 2 — map causal computations

1. Capture hidden states and logits for matched correct/incorrect examples, holding irrelevant factors constant.
2. Run layerwise activation patching from clean to corrupted sequences, then targeted head/MLP or representation-subspace ablations. Include randomly chosen and sham interventions.
3. Rank candidate sites using held-out selection examples; estimate signed effect on the specific behavior and collateral behavior. Do not identify circuits using final test data.
4. Propose weight-program transformations: embedding/output-row construction, constrained rank-one updates, or a small multi-component transformation where the architecture permits. Use explicit task knowledge, not unknown test answers.
5. Validate interventions against untouched target and retention sets.

Map the effects in a layer × component matrix, with separate intervention types and uncertainty. Avoid presenting a low-dimensional visualization of weights as a literal map of semantic meaning; dimensionality reduction is descriptive, and parameter symmetries may obscure comparisons across checkpoints.

## Phase 3 — controlled adaptation comparison

| Method | Purpose |
| --- | --- |
| Unmodified base and sham edit | Regression and efficacy controls |
| Prompting/few-shot examples | Weight-free adaptation baseline |
| Matched SFT | Gradient-based adaptation baseline |
| LoRA (several small ranks) | Parameter-efficient gradient baseline |
| Random matched-size/magnitude edit | Localization null |
| Fixed direct edit | Test reproducibility without recomputation |
| Checkpoint-dependent weight program | Test direct programmable adaptation |
| Rank-one model-editing baseline (where suitable) | Compare with established editing approaches |

Report both matched-data and matched-resource comparisons; an explicit rule is more information than a few input/output pairs and should not silently favor one method. Separate edited/tuned parameter counts, delta norms, rank, model storage, update wall time, inference cost and training/selection budget. Prompts have no weight delta but do carry per-request context cost.

For direct input/output transformations test input-only, output-only, both, and random-site controls at sensible budgets. For standard trained checkpoints, compare repair with a genuinely novel task; do not infer new knowledge acquisition from improvement on an already representable prompt.

## Phase 4 — reusable edits and pretrained-model pilot

Train independent toy checkpoints (at least three seeds). Derive a program from a shared rule and a source checkpoint; rerun it on another compatible checkpoint without accessing the final test labels. Compare recomputation to copying the original delta and LoRA where applicable. Test pairs of edits in different orders and retain rollback snapshots.

Only after the toy result is stable, select a small open-weight model such as a suitable Qwen/Gemma-family checkpoint with an appropriate license, and repeat a narrower behavioral experiment. Verify baseline ability, model-specific representations, and cross-checkpoint limitations rather than assuming compatibility.

## Metrics and success criteria

- Target exact match/task completion, novel compositions and paraphrases, held-out input types.
- Retention on existing behaviors; related-but-untargeted prompts and broad regression samples.
- Locality: unrelated behavioral change, changed scalar weights/modules, L2/Frobenius norm and rank; behavior-level retention is distinct from parameter-level sparsity.
- Transfer across checkpoints, sensitivity to edit ordering, reversibility, and cost.
- Causal prediction: relationship between intervention effect and actual weight-edit effectiveness compared to matched random-site baselines.

Report per-seed results, uncertainty and failures. A successful pilot is a reproducible, leakage-free comparison with meaningful retention evidence; a null causal-localization result is informative too.

## Open questions

- Which behavior is first? Recommendation: SCAN primitive composition or a small synthetic grammar before pretrained-model experiments.
- What counts as an acceptable regression? Predeclare retention tolerance and minimum target improvement using validation only.
- Should edits be manually derived, generated by a frontier LLM, or both? Start manually for interpretability; later compare generated executable programs under identical verification and selection budgets.
- How broadly should a map generalize across seeds and architectures? Start with compatible architectures across seeds, not arbitrary models.
- What counts as newly acquired capability versus repaired competence? Define the contrast in the dataset construction, not after observing results.
