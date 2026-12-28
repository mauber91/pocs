# Tiny schema-conditioned English-to-SQL — Version 2 (Episode 2)

**Status:** research proposal (v2 refinement) · **Date:** 2026-12-26  
**Lineage:** builds on [Version 1 brief](../README.md) and [Version 1 experimental plan](../EXPERIMENTS.md) (preserved unchanged as the original record).  
**Companion specs:** [v1 SQL Subset & Pointer-IR Specification](IR_SPEC.md) · [Architecture Blueprints & Parameter Math](ARCHITECTURES.md)

---

## Why Version 2 exists

Version 1 established the core research question — finding the accuracy–size frontier for a specialized, schema-conditioned English-to-SQL parser — along with a rigorous evaluation protocol (multi-fixture execution grading, strict unseen-schema splits, full parameter accounting).

Version 2 records the architectural, data, and methodological refinements surfaced during design review before writing Phase 1 code. Nothing from Version 1 is deleted; ideas that may later be superseded (such as verbose JSON IR or pure from-scratch 5M models on unseen human phrasing) remain explicitly tracked below so the full evolution of hypotheses is auditable.

---

## Version lineage & decisions log

| Topic | Version 1 (initial idea) | Version 2 (refined direction) | Status |
| --- | --- | --- | --- |
| **Primary scaling axis** | Single from-scratch 5M–300M ladder; pretrained models as secondary comparator. | Explicitly track **two distinct frontiers**: (A) from-scratch structural/compositional capacity, and (B) pretrained/distilled lexical-grounding capacity. | Open — test both in pilot |
| **Tokenization & embeddings** | Standard tokenizer; count embeddings honestly. | Explicitly confront the **embedding budget trap** at 5M–15M via small task vocabs (8k–16k) and ALBERT-style factorized embeddings ($V \times E + E \times H$). Watch out for hidden vocab cost in pretrained encoders (e.g., DeBERTa-v3-xsmall's 49M vocab). | Adopted for v2 specs |
| **Output representation (IR)** | Illustrative JSON IR with table/column names as strings. | Replace verbose JSON IR with a **compact Pointer-IR** (schema-indexed pointers, deterministic FK-graph join synthesis, implicit `GROUP BY`, span-copying for literals). Keep JSON IR and constrained SQL as explicit ablations. | Adopted ([IR_SPEC.md](IR_SPEC.md)) |
| **Schema encoding** | Flattened schema metadata (tables, columns, types, keys). | Add **RAT-SQL-style relation biases** (table-column membership, PK/FK edges, exact/partial string-match features) directly into encoder self-attention at minimal parameter cost. | Proposed for pilot |
| **Schema width** | Unbounded / unspecified ceiling. | Declare an explicit v1 envelope (≤12 tables, ≤100 columns); treat wider schemas as a two-stage **schema-pruner + parser** follow-up (RESDSQL pattern). | Adopted |
| **Evaluation data** | Synthetic schemas/queries first; Spider/BIRD in Phase 4. | Keep synthetic splits for controlled scaling, but pull a **filtered human slice** (Spider Easy/Medium + Spider-Syn / Spider-Realistic) into the Phase 2 pilot early to prevent synthetic-data optimism. | Adopted |
| **Browser / 30 MB budget** | Aspirational <30 MB artifact; quantize promising checkpoints later. | Treat **fixed disk budget (~30 MB)** as its own Pareto study (`60M @ INT4` vs `30M @ INT8` vs `15M @ FP16`), explicitly measuring INT4 quantization cliffs on tiny models. | Proposed |
| **Abstention / ambiguity** | Reject questions missing info in English + schema. | Measure abstention via **risk-coverage curves** (confidence/entropy thresholding) alongside explicit `[ABSTAIN]` outputs, rather than letting calibration errors obscure core parsing accuracy. | Proposed |
| **Engram n-gram memory (RQ6)** | Optional follow-up; H4 skeptical that it helps schema grounding. | Keep optional and secondary; if tested, target it specifically as an **English lexical/synonym memory** in the encoder rather than a SQL-syntax cache. | Deferred / optional |

---

## Core v2 insights & updated hypotheses

### 1. The Lexical Grounding & Embedding Wall (5M–30M)
When shrinking a text-to-SQL model below ~30M parameters on **unseen schemas**, SQL syntax is not what fails first — constrained decoding or a structured IR handles syntax almost for free. Two other bottlenecks dominate:

1. **Embedding parameter dominance:** At 5M–15M total parameters, a standard 32k vocabulary consumes >50% of the entire model before a single transformer layer is added. Factorized embeddings ($V \times E + E \times H$) and compact task vocabularies are required to leave meaningful compute depth at 5M–10M.
2. **Lexical/world-knowledge deficit:** Mapping natural human phrasing (*"top buyers"*, *"revenue"*, *"most expensive"*) onto unseen column names (`customers`, `orders.total`, `price`) requires lexical semantics that a 5M–10M model trained solely from scratch on synthetic + Spider data does not possess.

- **H5 (new):** On unseen schemas with natural human paraphrases (e.g., Spider-Syn), a ~17M–30M pretrained-encoder hybrid (e.g., ELECTRA-small or MiniLM + tiny pointer decoder) will substantially outperform a matched-parameter from-scratch model; the gap will be much smaller on in-vocabulary synthetic schemas.
- **H6 (new):** Sequence-level knowledge distillation from a strong teacher LLM (generating diverse paraphrases and verified Pointer-IR / SQL targets) shifts the tiny-model frontier more than architectural scaling alone within a fixed 10M–30M budget.

### 2. Why Verbose JSON IR Loses, and What Makes Pointer-IR Win
Version 1's illustrative JSON IR (`{"from": "orders", "select": [{"column": "customer_id"}]}`) carries two hidden penalties for tiny models:
- JSON syntax adds boilerplate tokens (braces, colons, quotes, repeated key names) that can exceed raw SQL token length.
- Emitting column names as text strings forces the model to spell arbitrary unseen identifiers (`usr_acct_bal_amt`) out of subwords, reintroducing hallucination errors.

A structured IR outperforms constrained SQL for tiny models when it **eliminates structural entropy and removes string spelling**:
- **Schema-indexed pointers** (`@T0`, `@C7`, or dynamic pointer attention over encoded schema nodes) instead of spelling identifiers.
- **Deterministic FK-graph join synthesis** (inspired by IRNet/SemQL and NatSQL): the model selects columns across tables, and the compiler infers the `JOIN ... ON` chain from the foreign-key graph (requiring model disambiguation only when multiple join paths exist).
- **Implicit `GROUP BY`:** derived deterministically for simple aggregate projections.
- **Question span-copying for literals:** copying literal values via `[start, end]` pointers into the input English tokens (with a compact typed-literal fallback for implicit constants like `0`, `1`, `TRUE`, or normalized dates/numbers).

- **H1-v2 (refines H1):** A pointer-indexed IR with deterministic FK-join synthesis and implicit `GROUP BY` achieves a better accuracy–size frontier than both unconstrained SQL and verbose JSON IR on unseen schemas, especially below 30M parameters; CFG-constrained SQL closes the syntax gap but still pays an identifier-spelling and join-planning tax.

### 3. Pre-LLM Literature to Anchor Against
Version 1 cited Spider, PICARD, and BIRD. Version 2 adds the 2017–2023 specialized small-model semantic parsing literature so we reuse proven inductive biases rather than reinventing them:

- **SQLNet** (Xu et al., 2017) & **HydraNet** (Lyu et al., 2020) — sketch-based slot-filling over bounded SQL grammars; blueprint for the non-autoregressive / discriminative prediction-head baseline.
- **IRNet / SemQL** (Guo et al., 2019) — syntax-free intermediate representation that eliminates `JOIN ON` and `GROUP BY` via deterministic schema-graph compilation.
- **RAT-SQL** (Wang et al., 2020) — Relation-Aware Self-Attention encoding schema graphs (FKs, table-column links) and n-gram string matches as relative attention biases.
- **NatSQL** (Gan et al., 2021) — simplified SQL-like IR removing `GROUP BY`, `HAVING`, and `JOIN ON` while remaining close to natural language structure; strong empirical gains on smaller encoders/decoders.
- **SmBoP** (Rubin & Berant, 2021) — bottom-up semi-autoregressive relational algebra decoding; useful reference for low-latency non-left-to-right decoding.
- **RESDSQL** (Li et al., 2023) — decouples schema-item ranking (cross-encoder pruner) from skeleton + query generation; directly addresses wide-schema degradation.
- **Spider-Syn** (Gan et al., 2021) & **Spider-Realistic** (Deng et al., 2021) — synonym-substituted and column-mention-removed Spider variants; essential stress tests against superficial string-matching models.

### 4. Experimental Pitfalls Explicitly Guarded Against in v2
1. **Synthetic data optimism:** Evaluate on a filtered human slice (Spider Easy/Medium + Spider-Syn restricted to the v1 grammar) starting in the initial pilot, alongside synthetic held-out splits.
2. **Schema-width ceiling:** Declare v1's single-stage envelope as **≤12 tables and ≤100 columns** (covering Spider's typical range). Wide enterprise schemas (50+ tables) require a separate two-stage pruner + parser experiment.
3. **Quantization sensitivity at tiny scales:** Tiny models often suffer sharp accuracy drops at INT4 compared to 7B+ LLMs. At a fixed ~30 MB deployment target, directly compare `~55M @ INT4` vs `~30M @ INT8` vs `~15M @ FP16` (including tokenizer and runtime overhead) rather than assuming INT4 is free.
4. **Abstention calibration:** Track risk–coverage curves (execution accuracy vs. answered fraction as confidence threshold varies) in addition to explicit `ABSTAIN` class accuracy, so calibration failures are diagnosed separately from SQL generation errors.

---

## High-signal de-risking pilot (~17M–30M)

Before running the full 6-size scaling ladder (5M → 300M), run one focused pilot to answer the two highest-leverage unknowns — **(a) whether pretraining dominates lexical grounding**, and **(b) whether Pointer-IR beats constrained SQL**:

1. **Build & freeze Phase 1 infrastructure:** implement the v1 SQLite deterministic compiler + Pointer-IR validator ([IR_SPEC.md](IR_SPEC.md)) and pass the adversarial multi-fixture semantic test suite (Decision Gate 1).
2. **Prepare two validation suites:**
   - Held-out synthetic schemas/skeletons/paraphrases (v1 grammar).
   - Filtered Spider dev + Spider-Syn dev slices that fall cleanly inside the v1 grammar (reporting exact coverage percentage of full Spider dev).
3. **Compare 4 pilot systems at ~17M–30M total parameters:**
   - **P0 (Heuristic / Non-neural baseline):** lexical + embedding schema-linker with rule-based slot-filling.
   - **P1 (From-scratch ~30M Enc-Dec → Constrained SQL):** factorized embeddings + RAT bias + CFG-constrained SQLite decoding.
   - **P2 (From-scratch ~30M Enc-Dec → Pointer-IR):** identical encoder/backbone as P1, predicting Pointer-IR + deterministic compiler.
   - **P3 (Pretrained-Encoder Hybrid ~17M & ~30M → Pointer-IR):** ELECTRA-small (13.5M) + 3L pointer decoder (**16.96M total**) and MiniLM-L6 (22.7M) + 3L pointer decoder (**30.44M total**).
4. **Decision gate out of pilot:**
   - Measure the P2 vs. P1 delta (value of Pointer-IR over constrained SQL) and the P3 vs. P2 delta (value of pretrained lexical representations on Spider-Syn vs. synthetic).
   - Use pilot results to lock the primary representation and set realistic v1 accuracy floors before spending compute on the full 5M–300M sweep and INT4/INT8 browser export benchmarks.
