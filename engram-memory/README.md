# Engram-style conditional memory for small specialized language models

**Status:** research proposal · **Last revised:** 2026-12-26  
[Experimental plan](EXPERIMENTS.md)

## Motivation and central research question

Can selectively retrieving learned representations of token sequences allow small language models to become substantially better at specialized tasks without increasing the computation of the neural backbone?

The central interest is not merely whether more parameters improve performance, but **when allocating capacity to conditional memory is preferable to allocating it to neural computation**, for models small enough to iterate on locally. Target backbones are below 10B parameters, preferably below 5B; begin far smaller and treat the ultimate size ceiling as an open question. Report memory capacity separately rather than disguising a large total model as a small one.

## Background and distinctions

- Ordinary token embeddings map individual token IDs to learned vectors. An n-gram represents a contiguous token sequence. Unigram lookups capture token identity, bigrams adjacent pairs, trigrams triples, and higher orders progressively longer local patterns.
- DeepSeek's Engram introduces a learned conditional lookup mechanism: deterministic n-gram addressing retrieves table embeddings which are integrated into hidden states. The table is learned; it does not store a literal searchable copy of external documents. Engram is complementary to conditional computation, not synonymous with it.
- An inference-time n-gram cache or retrieved code examples passed in context is **Engram-inspired**, not a faithful Engram module. A genuine learned memory experiment requires integrating and training its retrieval/fusion mechanism.
- RAG retrieves textual or structured evidence and supplies it to the model. Learned memory and RAG can coexist; retrieval of authoritative evidence is particularly important where exact source text, citations or updates matter.

## Questions

1. **Effectiveness:** At a fixed backbone size, how much does learned memory improve task accuracy over a no-memory control?
2. **Order:** How do individual n-gram orders (1, 2, 3, 4, optionally 5) and combinations (2+3, 2+3+4, 2–5) compare? Are gains explained by lookup coverage, lexical memorization, or genuine generalization?
3. **Allocation:** At fixed total parameter/storage and approximately fixed training compute budgets, when is memory more valuable than a larger dense backbone? How large must the table be?
4. **Specialization:** Do domains dominated by recurring structured patterns (code and SQL) benefit more than knowledge-intensive or compositional reasoning tasks?
5. **Generalization:** Does memory help with unseen repositories, schemas, paraphrases, rare patterns, identifiers and compositional combinations, or mostly seen sequences?
6. **Systems:** What is the actual memory bandwidth, cache behavior, lookup overhead, latency and throughput impact? Can the table remain in host memory economically?
7. **Integration:** When does a learned lookup complement rather than replace conventional RAG? Does AST-normalized memory improve robustness to code renaming and formatting?

## Prior discussion and candidate domains

The December discussion explored using a legal model with learned terminology and citation patterns alongside versioned RAG over authoritative legislation. A valid legal evaluation must supply and verify sources; no claim that Engram can store the constitution as a reliable textual reference. This is an optional later controlled domain, not a factual-advice product.

For coding, we considered whether a 1B backbone with a much larger sparse memory could approach a 7B dense baseline. That is a hypothesis, not an observed result. We also considered AST-normalized patterns, symbol-aware repository retrieval, HumanEval/MBPP, compilation and hidden tests. The separate [text-to-SQL](../tiny-text-to-sql/README.md) project could later provide a controlled structured-language domain.

Recommended first study: one synthetic or tightly scoped structured task plus one coding or SQL domain. Add legal or more complex tasks only after the mechanism is validated.

## Hypotheses (unverified)

- H1: at a fixed backbone size, multi-token memory improves frequent domain-pattern tasks more than a unigram-only or random-key control.
- H2: larger n-grams improve specificity but reduce coverage and increase sparsity; the best order depends on task and tokenization rather than increasing monotonically.
- H3: an optimally sized learned table can move the accuracy/latency frontier on some domains, but lookup bandwidth and training requirements can offset that advantage.
- H4: lexical memory gains shrink under strict held-out pattern/identifier/schema splits; structured keys or RAG may be complementary.

## Scope and constraints

- Current hardware: RTX 4090 (24 GB VRAM) for small-model training; DGX Spark for larger-memory runs and host-memory experiments. Use reproducible checkpoints, efficient precision, small pilots, and measured resource budgets.
- Start with 30M–300M toy/specialized models to validate the method, then ~0.5B/1B/3B backbones where training is feasible; consider 5B–7B comparators only if warranted. No backbone at or above 10B in the initial research scope.
- Whether the **total** model (backbone + table) must also remain below 5B or 10B is open; until resolved, cap pilot totals below 10B and report active and total parameters, storage and bytes transferred.
- Do not pretend a fine-tuned retrofit is directly comparable to Engram trained from scratch. Compare matched procedures, and label retrofits separately.
- Training and releases must use public or appropriately licensed data; no workplace code or private documents.

## Intended contribution

A controlled characterization of which memory orders, sizes, tasks and backbone scales produce meaningful improvements, with reproducible artifacts and a quality/compute/memory frontier rather than a single leaderboard number.

## Starting references

- Cheng et al., [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372); [official Engram implementation](https://github.com/deepseek-ai/Engram).
- [HumanEval](https://github.com/openai/human-eval) and [MBPP](https://github.com/google-research/google-research/tree/master/mbpp), candidate public code benchmarks.
- See [the experimental plan](EXPERIMENTS.md) for controls and open decisions.
