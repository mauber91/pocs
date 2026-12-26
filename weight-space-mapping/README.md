# Weight-space mapping, causal localization and programmable edits

**Status:** research proposal · **Last revised:** 2026-12-26  
[Experimental plan](EXPERIMENTS.md)

## Central question

Can we build an interpretable, experimentally justified map of model computations and use it to design localized, reusable weight programs that change specific behaviors while preserving unrelated capabilities?

This is inspired by our earlier discussion of weight-space geometry, weight-space programming (WSP), supervised fine-tuning (SFT), LoRA, mechanistic interpretability, and the educational article on the subject. The intended contribution is not a claim that arbitrary behavior can be located in one neuron. It is a practical investigation of when causal evidence is useful for designing verifiable interventions.

## Mental model

A model checkpoint is a point in a very high-dimensional parameter space. Training and editing move that point, but different parameter coordinates can affect overlapping computations. Neurons, weights, activations, and parameters are distinct concepts.

- SFT optimizes a supervised objective with gradient-based updates; full SFT generally permits many/all eligible weights to change.
- LoRA constrains adaptation by training low-rank update matrices. It is an optimization method, not inherently a causal or interpretable edit.
- Model editing (ROME/MEMIT are examples) targets changes to selected associations, with measurements of efficacy, locality and generalization.
- WSP generates an executable transformation of weights, potentially derived from explicit rules or examples. A program can compute a checkpoint-dependent edit; unlike a fixed delta, it can in principle be rerun on another compatible trained network.
- Activation inspection measures behavior; ablation and activation patching test causal hypotheses about computations. A useful activation intervention is evidence, not proof that editing the corresponding static weights will have the desired effect.

## Previously discussed research and reference experiment

The discussion covered WeightCode's SCAN compositional-primitive study: an executable program modifies 257 scalar weights to achieve about 99.8% exact match on held-out jump compositions that the baseline did not correctly execute. The count discussed was 128 input embedding values, 128 output values and one bias. Verify all reproduction details against the versioned paper and released code before using them as targets. Those are reported paper results, **not results of this repository**.

We also discussed separating standalone primitive competence from novel composition, input-side versus output-side edit ablations, comparisons to fine-tuning, and Qwen/Gemma experiments where repairing a suppressed known ability is not the same as installing an entirely unfamiliar capability.

This project will extend the educational discussion into reproducible experiments: map, propose an edit, validate on held-out cases, measure collateral effects, and test transfer to new checkpoints.

## Research questions

1. How well do activation differences, ablation and causal patching predict which layer, module or subspace is a useful edit site?
2. Can rule-derived transformations outperform or complement SFT or LoRA when only a few examples are available?
3. Can a targeted edit enable composition of existing primitives or create a capability absent before training, and how can we distinguish these cases?
4. How does edit efficacy trade off against locality, generalization, magnitude, changed-parameter count, and retention?
5. Does a checkpoint-dependent program transfer across independently trained seeds better than a copied static delta?
6. How do repeated edits interact: interfere, commute, accumulate or cause regressions?
7. At what complexity do toy-model findings fail to generalize to small pretrained transformers?

## Hypotheses (untested)

- H1: localized causal information is useful for some narrowly scoped behaviors but does not reliably identify a globally optimal weight edit.
- H2: programmatic edits derived from known model representations or task rules can outperform data-only optimization at low example budgets for some compositional tasks.
- H3: a recomputed network-specific program can transfer better across independent checkpoints than a directly copied delta.
- H4: jointly editing coordinated components may improve target generalization more than an isolated edit at equal or comparable change budgets, but may also increase side effects.

## Scope

Start with small PyTorch transformers trained on a synthetic language with a known grammar, followed by a small open-weight pretrained language model (proposed sub-1B, optionally ~1–3B). Use the RTX 4090 or DGX Spark and prioritize serial iterations and interpretable experiments over model scale.

The desired first contribution is a transparent causal/weight-intervention notebook and research report, not a universal map of an LLM. The [browser personalization project](../browser-model-personalization/README.md) may later consume reusable weight programs, but it is a separate product-oriented experiment.

## Starting references

- Li et al., [WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming](https://arxiv.org/abs/2611.25476), [implementation](https://github.com/Gen-Verse/WeightCode).
- Meng et al., [Locating and Editing Factual Associations in GPT (ROME)](https://arxiv.org/abs/2202.05262).
- Meng et al., [Mass-Editing Memory in a Transformer (MEMIT)](https://arxiv.org/abs/2210.07229).
- Hase et al., [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213).
- Hu et al., [LoRA](https://arxiv.org/abs/2106.09685).
- Tracr (a computationally transparent transformer compilation approach): [DeepMind implementation](https://github.com/google-deepmind/tracr).
