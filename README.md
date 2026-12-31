# POCs — small-model research

A documentation-first collection of independent AI/ML research proposals. The common theme is understanding how far relatively small, specialized models can go when equipped with better memory, targeted weight interventions, personalization, or structured output.

These are research plans, not completed experiments or performance claims. The research briefs capture the December 2026 discussions and distinguish original research questions from proposed implementation choices.

| Project | Core question | Initial scope |
| --- | --- | --- |
| [Engram-style conditional memory](engram-memory/README.md) · [Experiments](engram-memory/EXPERIMENTS.md) | When is learned n-gram memory more useful than additional model computation? | Small backbones, preferably under 5B; hard initial backbone ceiling under 10B |
| [Weight-space mapping and programming](weight-space-mapping/README.md) · [Experiments](weight-space-mapping/EXPERIMENTS.md) | Can causal localization support precise, reusable and verifiable weight interventions? | Toy transformers first, then small open-weight models |
| [Evaluating WSP for small models](wsp-small-model-eval/README.md) · [Experiments](wsp-small-model-eval/EXPERIMENTS.md) | What can Weight-Space Programming reliably do on small models, and how does it compare to LoRA, SFT, prompting, and analytic edits? | Synthetic I/O-vs-circuit grammar first (≥ 3 seeds), then 0.5B–3B open-weight LLM pilot |
| [Personalized browser-based models](browser-model-personalization/README.md) · [Experiments](browser-model-personalization/EXPERIMENTS.md) | What is the cheapest adaptation mechanism that learns feature-specific user behavior and generalizes? | Micro-networks and sub-1B feature-scoped models, consumer laptops |
| [Tiny text-to-SQL](tiny-text-to-sql/README.md) · [Experiments](tiny-text-to-sql/EXPERIMENTS.md) | How small can a schema-conditioned English-to-SQL model be while meeting a specified correctness target? | 5M–300M size ladder; begin around 30–60M |
| [Small encoder-decoder models](encoder-decoder-models/README.md) · [Experiments](encoder-decoder-models/EXPERIMENTS.md) | When do compact or asymmetric encoder-decoder Transformers outperform matched causal decoders on specialized tasks? | 10M–400M controlled models; pretrained T5/T5Gemma and matched baselines; deployment and adaptation follow-ups |
| [Composable small-model systems](composable-small-models/README.md) · [Experiments](composable-small-models/EXPERIMENTS.md) | Which combinations of specialization, conditional memory, verified weight edits and personalization improve small-model quality/resource trade-offs? | Cumulative follow-up; start with independently validated pairs and add components only when justified |

### Cumulative integration

The composable small-model systems project is a synthesis, not a dependency of the independent foundational projects. It can start with tiny text-to-SQL + Engram or browser personalization + weight-space editing, then add the remaining validated components in stages. See the [integration roadmap](composable-small-models/EXPERIMENTS.md).

## Research conventions

- Start with a falsifiable question and a simple baseline; keep scope narrow before adding architecture complexity.
- Predeclare the splits, metrics, acceptance thresholds, compute and storage budgets, and sources of randomness. Never tune on the final test set.
- Report active and total parameters separately where relevant, including external memory, tokenizers and auxiliary modules; measure real wall-clock performance rather than inferring resource efficiency from parameter count.
- Log checkpoint revision, dataset revision/licensing, hardware, runtime, dtype, seed, and configuration. Repeat key runs and report uncertainty and negative results.
- Use public or synthetic data, not proprietary repositories or private user interaction logs. Use the RTX 4090 (24 GB VRAM) and DGX Spark for development and experiments; browser performance must additionally be measured on representative consumer laptops.
- Keep each project independently reproducible. Shared ideas may lead to later follow-up experiments, but the primary research questions should not depend on completing another project first.

Each directory contains a research brief and an initial experiment plan. All decisions marked **proposed** or **open** are subject to revision before implementation.

**Status:** planning (2026-12-26). No experiment results have been generated for these projects in this repository.
