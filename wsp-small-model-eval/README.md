# Evaluating Weight-Space Programming (WSP) for Small Models

**Status:** research proposal · **Last revised:** 2026-12-29  
[Experimental plan](EXPERIMENTS.md)

## Central question

For small neural networks (toy transformers through ~0.5B–3B open-weight models), **what can Weight-Space Programming (WSP) actually do reliably, where does it break down, and how do its practical pros and cons compare against LoRA, SFT, prompting, and closed-form analytic weight edits?**

This project is a hands-on empirical benchmark and trade-off study, not a mechanistic interpretability project. Unlike [weight-space-mapping](../weight-space-mapping/README.md) (which remains an independent proposal focused on whether causal activation localization predicts good edit sites), this study treats internal inspection strictly as an optional tool inside a weight program and evaluates WSP purely on **practical engineering outcomes**: target performance, collateral retention, data/rule efficiency, authoring reliability, inference cost, and cross-checkpoint reuse.

## Motivation

Weight-Space Programming (`W' = p(W, I)`) proposes editing a trained network by writing an executable program `p` (manually or via an LLM) that inspects weights `W`, applies task knowledge `I` (a rule, demonstrations, or labeled examples), and writes a targeted parameter update without backpropagation.

On paper, WSP promises major advantages for small, specialized models:
- tiny, surgical edits with minimal forgetting;
- strong generalization from explicit rules or very few examples;
- zero inference-time prompt overhead and no extra adapter layers;
- checkpoint-dependent programs that can be rerun across retrained checkpoints rather than copying brittle static deltas.

In practice, however, WSP also carries real costs and open risks:
- authoring or LLM-synthesizing valid weight programs can require iterative debugging and frequently fails on complex internal circuits;
- many headline WSP wins (such as SCAN's 257-weight `jump` alignment) operate primarily on input/output embeddings rather than internal attention or MLP circuits;
- explicit symbolic rules carry much more information than a few raw `(x, y)` pairs—making naive low-data comparisons against LoRA or SFT misleading unless gradient baselines also receive that rule information;
- closed-form linear algebra (ridge updates, null-space constrained edits) may capture a large share of WSP's gains at far lower engineering friction.

The goal of this project is an **honest, reproducible decision guide** answering when to choose WSP vs. LoRA vs. SFT vs. prompting vs. analytic edits for small models.

## Research questions

### Primary (Milestone 1)
1. **Capability boundary (I/O repair vs. internal circuits):** Does WSP reliably succeed only when a task reduces to input/output alignment (repairing or recombining known primitives), or can it also install new compositional rules that require internal attention/MLP circuit edits?
2. **Fair trade-offs vs. LoRA, SFT, and prompting:** Under both *matched raw examples* and *matched rule information* (including rule-generated synthetic data for LoRA/SFT and rule-in-prompt), where does WSP genuinely beat gradient fine-tuning or prompting—and where does it lose?
3. **Analytic middle ground:** How much of WSP's accuracy and retention advantage is already achievable with closed-form, retention-protected analytic weight updates (e.g., ridge or null-space projected edits) without custom or LLM-synthesized scripts?
4. **Practical engineering cost & cross-seed reuse:** Accounting for authoring effort, check budgets, failed candidate scripts, wall-clock time, and retention gates, when does rerunning a weight program across independently trained checkpoints pay off over retraining LoRA/SFT?

### Follow-up (Milestone 2, contingent on Milestone 1)
5. **Small open-weight LLM transfer:** Which Milestone 1 findings survive on a real 0.5B–3B pretrained language model (e.g., Qwen or Gemma family) evaluated on a narrow behavioral/formatting rule plus a broad retention suite?
6. **Sequential updates (stretch):** If single edits clear retention gates cleanly, do two consecutive WSP edits compose with less interference than sequential LoRA or null-space edits?

## Hypotheses (falsifiable, untested)

- **H1 (I/O vs. circuit boundary):** On a controlled synthetic grammar, WSP clears target accuracy (≥ 95% exact match) with near-zero regression (≤ 1.0% retention drop) on an I/O recombination task (Task 1A), but exhibits significantly lower success rates, higher authoring/check budgets, or worse retention on an internal-circuit operator task (Task 1B) that cannot be solved by embedding/unembedding edits alone. *Falsified if WSP solves Task 1B at ≥ 90% accuracy with ≤ 1.0% retention drop under comparable edit and check budgets.*
- **H2 (Information-budget parity):** When given an explicit task rule, WSP outperforms LoRA/SFT trained only on sparse raw examples (≤ 16 pairs), **but** once LoRA/SFT is allowed to train on synthetic pairs generated from the same rule (or the rule is placed in-context), the accuracy gap narrows to ≤ 3 percentage points while LoRA/SFT exhibits lower implementation failure rate. *Falsified if WSP retains a > 5 point accuracy advantage or materially better retention under matched rule information.*
- **H3 (Analytic sufficiency on narrow shifts):** On forward-observable linear/head or representation-shift repairs, a closed-form retention-protected analytic edit achieves ≥ 85% of WSP's net target gain with ≤ 1.0% retention drop and zero script-synthesis failures. *Falsified if programmatic multi-layer WSP beats the best analytic baseline by > 10 points at equal retention.*
- **H4 (Reusable program advantage):** Rerunning a validated weight program `p(W, I)` on independently trained compatible checkpoints (≥ 3 seeds) recovers ≥ 80% of source-checkpoint target gain while maintaining the retention gate, whereas copying the static delta `ΔW` recovers < 20%. *Falsified if cross-seed recomputation drops below 50% gain recovery on non-embedding edits or fails retention gates on ≥ 1/3 seeds.*

## Scope & deliverable

- **Hardware:** Local RTX 4090 (24 GB VRAM) and/or DGX Spark for fast, serial, multi-seed iteration.
- **Model progression:**
  1. Small PyTorch transformers (synthetic command grammar, ≥ 3 seeds) — clean ground truth, fast ablations, explicit I/O vs. internal-circuit separation.
  2. Small open-weight pretrained LLM (0.5B–3B, Qwen/Gemma family) — only after the synthetic protocol and baselines are stable.
- **Intended deliverable:** A reproducible benchmark harness and a concrete **WSP vs. LoRA vs. SFT vs. Prompting vs. Analytic Edit decision matrix** (covering accuracy, retention, data/rule efficiency, engineering effort, failure rate, inference cost, and portability) that can inform downstream projects like [browser-model-personalization](../browser-model-personalization/README.md) and [composable-small-models](../composable-small-models/README.md).

## Relationship to other projects

- **Independent from [weight-space-mapping](../weight-space-mapping/README.md):** `weight-space-mapping` investigates mechanistic causal localization and whether activation patching predicts edit sites. `wsp-small-model-eval` leaves that proposal untouched and focuses purely on the practical capabilities and cost/benefit trade-offs of WSP against alternative adaptation methods.
- **Upstream input to [browser-model-personalization](../browser-model-personalization/README.md):** Helps determine whether reusable weight programs are practical enough to consider alongside prompts, preference rankers, and micro-LoRA adapters on small models.

## Starting references

- Li et al., [WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming](https://arxiv.org/abs/2611.25476) (v2, Nov 2026), [code](https://github.com/Gen-Verse/WeightCode), [dataset/checkpoints](https://huggingface.co/datasets/Boom5426/WeightCode).
- Takehi et al., *Sparks of Weight-Space Programming* (2026) — foundational demonstration of LLMs directly reading and modifying neural network weights.
- *Do We Really Need an LLM for Weight-Space Programming? (FWSP)* ([arXiv:2611.34612](https://arxiv.org/abs/2611.34612), Nov 2026) — closed-form retention-protected analytic editing vs. LLM-authored WSP.
- Li et al., [WeightLoop: Weight-Space Programming with Experimental Feedback](https://arxiv.org/abs/2611.07319) (Nov 2026) — iterative experimental-feedback WSP.
- Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models* — null-space projected editing baseline for locality and retention.
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Meng et al., [ROME](https://arxiv.org/abs/2202.05262) and [MEMIT](https://arxiv.org/abs/2210.07229) — classic rank-one/mass factual editing baselines.
