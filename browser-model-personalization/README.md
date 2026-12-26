# Personalized, feature-scoped browser models

**Status:** research proposal · **Last revised:** 2026-12-26  
[Experimental plan](EXPERIMENTS.md)

## Motivation and central question

Can very small AI models running inside an ordinary consumer browser learn how an individual uses a particular application feature, so that future interactions become more accurate, useful and efficient without constantly calling a server?

The goal is not a general chatbot or personal assistant. It is a **feature-scoped model** embedded in an application: arranging dashboard widgets, completing a multi-step workflow, suggesting chart configuration, adapting form fields, or interpreting a narrow action that otherwise requires repeated navigation. Prefer local, low-cost inference on consumer laptops; test models below 1B parameters, including much smaller networks where appropriate.

The research contribution is identifying what actually needs learned adaptation, and when personalizing model weights provides measurable value beyond application state, retrieval or a tiny preference model.

## Previous discussion

Our December conversations considered two size regimes: micro-networks (~10K–10M parameters) and tiny conditional generators (~100M–1B). We explored a dashboard with a local model selecting or producing structured JSON UI configurations over a controlled component/action registry rather than arbitrary React code. The Mosaic prototype initially uses a locally hosted Inkling Mini 2 as a development adapter; its quality and browser-native performance remain unverified. This is an intermediate prototype, not proof that the model runs inside a consumer browser.

We discussed a lightweight prompt/profile, reflective prompt evolution (GEPA-style adaptation as a candidate), on-device preference rankers, LoRA/micro-LoRA adapters, reusable weight programs and optional hypernetworks. The working preference was to separate explicit personalization state from learned behavior, and to avoid retraining each user's generator unless the benefit is demonstrable.

## Architecture

```mermaid
flowchart TD
    U[User request and app context] --> M[Feature-scoped local model]
    P[Explicit preferences and consented local history] --> M
    M --> IR[Schema-validated action or UI JSON]
    IR --> C[Component registry / workflow validator]
    C --> A[Preview or execute authorized action]
    A --> F[User correction or explicit feedback]
    F --> P
    F --> E[Adaptation policy]
    E -->|Optional, consented| D[Local ranker, prompt, adapter or weight program]
    D --> M
```

The app owns authoritative state, available routes, business constraints, access controls and deterministic action validation. A model predicts what the user intends, not what the user is authorized to do. Explicit user choices remain editable immediately; model parameters should not become the sole store of a setting.

Proposed two-model variant: a 300M–sub-1B generator (test smaller, including ~270M, if supported) plus a 10K–500K ranker trained on device using only features needed to predict preferences. Another option is a ~20M–50M encoder/action classifier for features that do not need generation. For a narrowly scoped operation, deterministic rules or a small classifier may beat an LLM outright.

## Research questions

1. What is the smallest feature model that can perform a specified action reliably under consumer-laptop latency and memory budgets?
2. Which adaptation layer learns fastest from sparse corrections: explicit state, prompt evolution, retrieval, a local ranker, a user-specific adapter or a reusable direct weight program?
3. Which mechanisms generalize to unseen inputs and workflows, instead of simply memorizing an earlier interaction?
4. Do user-specific weights provide enough additional benefit to justify storage, training cost, model-version compatibility, and privacy risks?
5. Can browser-based training be practical for micro-networks? Where do cloud-side updates become preferable for larger tiny generators? Actual measurement is required; parameter scale alone is not a guarantee.
6. How does personalization survive a base model upgrade, quantization, or preference drift? Can the user inspect, reset and roll back learned behavior?
7. Can incremental structured actions reduce the latency and output-token cost compared with full interface regeneration?

## Hypotheses (untested)

- H1: most explicit UI preferences are best represented as compact state or a preference policy rather than baked into generative weights.
- H2: a feature-specific micro-network or hybrid generator/ranker can personalize faster and cheaper than adapting every generator.
- H3: learned adaptations provide incremental benefit when preferences involve implicit patterns or generalization to novel contexts.
- H4: per-user weight programs or adapters may offer richer behavior, but risk regression and are more expensive to upgrade and verify.
- H5: emitting schema-constrained incremental changes rather than regenerated code can improve latency and preserve unrelated UI state.

## Deployment and privacy constraints

- Primary deployment target: consumer laptops (CPU fallback and, where supported, WebGPU); test ordinary integrated GPU and Apple Silicon configurations in addition to development GPUs. No assumption of a discrete GPU.
- Use a browser-compatible runtime such as Transformers.js/ONNX Runtime Web or an appropriate equivalent, validating support for the specific model/operator/quantization combination. Start with browser inference; training is a separate capability.
- Cache immutable base checkpoints; keep user-specific state/version tags separate. A model trained in Python must be validated again after export and quantization.
- Use opt-in, minimal structured feedback. Keep raw private interaction data local by default; do not upload it simply to enable editing. For an optional cloud editor use synthetic experiments first, explicit consent, minimal redacted data, authenticated/versioned deltas, and a deterministic validation/rollback gate. Treat generated weight-edit code as untrusted.
- Allow users to view/change explicit preferences, turn learning off, clear personalization and revert to the base model. Do not permit a model to bypass authorization, silently submit an irreversible workflow, or infer sensitive attributes.

## Intended contribution

An empirical decision framework for choosing the right adaptation mechanism based on feature complexity, user feedback volume, generalization, reliability, latency, resource usage and maintenance cost.

## Starting references

- [Transformers.js documentation](https://huggingface.co/docs/transformers.js/index) — local browser inference and quantization.
- [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) — candidate deployment runtime.
- [LoRA](https://arxiv.org/abs/2106.09685), [WeightCode](https://arxiv.org/abs/2611.25476) — candidate adaptation techniques.
- Related but deliberately independent: [weight-space mapping](../weight-space-mapping/README.md).
