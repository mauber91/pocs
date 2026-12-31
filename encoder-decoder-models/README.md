# Small encoder-decoder models and asymmetric architectures

**Status:** research proposal · **Last revised:** 2026-12-31  
[Experimental plan](EXPERIMENTS.md)

## Central research question

Under what conditions do compact encoder-decoder Transformers offer a better quality, memory and latency trade-off than comparably sized decoder-only or encoder-only models for specialized tasks?

Modern generative models overwhelmingly favor causal decoders. T5, UL2 and the more recent T5Gemma family motivate revisiting separately encoded inputs, cross-attention and asymmetric encoder/decoder capacity. Google's T5Gemma 2 release in December 2025 introduced shared embeddings, merged decoder attention and long-context/multimodal support. The lack of a subsequent major public T5Gemma release identified by December 2026 motivates investigation, but is not evidence of technical inferiority or a known internal roadmap.

Focus first on text-only, constrained generation and models under 1B total parameters, including sub-100M custom models where feasible. Use existing checkpoints for practical deployment comparisons and controlled training for architecture comparisons.

## Proposed architecture

```mermaid
flowchart TD
    A["Request + schema / context"] --> B["Bidirectional encoder"]
    B --> C["Contextual token representations"]
    C --> D["Small causal decoder with cross-attention"]
    D --> E["SQL / JSON / short text"]
    E --> F["Task-specific validation"]
```

The encoder may carry most of the capacity when input interpretation is difficult and the output grammar is constrained. A smaller decoder may reduce repeated generation cost, but the encoder, cached cross-attention keys/values and additional attention operations still consume memory and computation.

The inverse configuration (small encoder, larger decoder) and symmetric configurations are essential controls. A shared tokenizer/embedding table also changes actual parameter budgets; compare measured totals.

## Research questions

1. At matched total parameters, training data and compute, when does bidirectional encoding improve quality over a causal decoder-only backbone?
2. What encoder-to-decoder parameter allocation maximizes quality under fixed memory and latency budgets? Does the optimum move as inputs or outputs grow longer?
3. Can a sub-100M encoder-decoder model match a substantially larger causal model on supported schema-conditioned SQL, structured JSON and other feature-scoped transformations?
4. How much of any gain comes from bidirectional attention, cross-attention, the pretraining objective, vocabulary/embedding sharing, or grammar-constrained decoding?
5. How do selective freezing, LoRA and independent encoder/decoder adaptation affect personalization, generalization and forgetting?
6. Does an Engram-inspired conditional memory module reduce required encoder capacity at matched total storage and compute?
7. How much do quantization, cached encoder representations and runtime support change the deployment frontier on CPU, GPU and browser?

## Hypotheses (untested)

- H1: at comparable budgets, encoder-heavy models can achieve higher accuracy on input-intensive tasks with short, constrained outputs, while decoder-heavy models may do better as generation complexity increases.
- H2: a narrow output space and deterministic validation can allow a substantially smaller decoder without sacrificing task correctness.
- H3: separate encoder computation can reduce incremental decoding work, although end-to-end latency and memory depend on cross-attention caches, input length, batching and implementation.
- H4: independently adapting the encoder may improve interpretation of user-specific inputs with less interference in output format, but decoder adaptation may be necessary for changed output preferences.

## Scope and relationship to other projects

- [Tiny text-to-SQL](../tiny-text-to-sql/README.md) supplies a schema-grounded workload and semantic grading protocol. This project studies architecture across multiple tasks rather than only minimum SQL model size.
- [Personalized browser-based models](../browser-model-personalization/README.md) provides a practical deployment and adaptation setting.
- [Weight-space mapping](../weight-space-mapping/README.md) and [Engram memory](../engram-memory/README.md) offer optional follow-up interventions after establishing baselines.
- [Composable small-model systems](../composable-small-models/README.md) can integrate validated results later.

No dependency on completion of these projects. Start with synthetic or licensed public data and reproducible scripts on the RTX 4090 or DGX Spark; validate browser claims using real consumer-device measurements.

## Starting references

- Raffel et al., [T5: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683).
- Google Research, [UL2 20B: An Open Source Unified Language Learner](https://research.google/blog/ul2-20b-an-open-source-unified-language-learner/).
- Google, [T5Gemma: A new collection of encoder-decoder Gemma models](https://developers.googleblog.com/t5gemma/).
- Zhang et al., [Encoder-Decoder or Decoder-Only? Revisiting Encoder-Decoder Large Language Model](https://arxiv.org/abs/2510.26622).
- [T5Gemma 2: Seeing, Reading, and Understanding Longer](https://arxiv.org/abs/2512.14856) and [270M-270M checkpoint](https://huggingface.co/google/t5gemma-2-270m-270m).
- [Seq vs Seq: An Open Suite of Paired Encoders and Decoders](https://arxiv.org/abs/2507.11412), useful for matched encoder-only and decoder-only baselines.

All hypotheses and experiment configurations are proposed. No results have been generated.
