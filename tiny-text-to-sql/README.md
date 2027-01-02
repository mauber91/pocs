# Tiny schema-conditioned English-to-SQL models

**Status:** active research (Phases 1–11b verified; `20.97 MB` `P3a_H12` ties `104 MB` UltraBERT CPU at `66.0%` Full Spider & beats `5.1B` Gemma 4 on Full Spider-Syn at `57.1%`; Phase 12 OSS Beta next) · **Last revised:** 2027-01-02  
[Experimental plan](EXPERIMENTS.md) · [Technical Audit & Action Plan](AUDIT.md) · [Version 2 (Episode 2)](v2/README.md) · [v2 Report](v2/REPORT.md) · [Developer integration guide](INTEGRATION_GUIDE.md) · [Lab journal](journal/README.md)

## Central research question

How small can a specialized model be while reliably converting English into executable SQL **given a database schema**?

The objective is to identify the accuracy–size frontier for a constrained semantic parser, not to produce another general-purpose chat model. Measure the smallest checkpoint that meets an explicitly defined quality floor for a supported SQL subset and distinguish performance on familiar schemas from generalization to unseen databases.

The original idea was a super-tiny natural-language-to-SQL model with local/browser execution as a potential deployment target. Prior discussion suggested starting around 30–60M parameters and iterating downward through 10M and 5M if feasible, with a ladder through 100M and 300M for comparison. Model architecture is open. A reliable solution may delegate deterministic SQL construction to a compiler rather than learning SQL token syntax.

## Proposed pipeline

```mermaid
flowchart TD
    Q[English question] --> M[Tiny schema-aware model]
    S[Tables, columns, types, keys] --> M
    M --> I[Constrained SQL or structured query IR]
    I --> V[Schema/type/grammar and policy validation]
    V --> C[Deterministic SQL compiler or validated SQL]
    C --> E[Read-only sandbox execution]
    E --> G[Result-set and test-suite grading]
```

Example input:
- Schema: orders(id, customer_id, created_at, total); customers(id, region)
- Request: "Show the three customers with the largest total order amounts."

Possible output IR (illustrative, to define precisely during implementation):
```json
{
  "from": "orders",
  "select": [{"column": "customer_id"}, {"aggregate": "SUM", "column": "total", "alias": "amount"}],
  "group_by": ["customer_id"],
  "order_by": [{"alias": "amount", "direction": "desc"}, {"column": "customer_id", "direction": "asc"}],
  "limit": 3
}
```

A deterministic compiler validates identifiers and allowed operators and produces the equivalent SQL (SQLite dialect):
```sql
SELECT customer_id, SUM(total) AS amount
FROM orders
GROUP BY customer_id
ORDER BY amount DESC, customer_id ASC
LIMIT 3;
```

For conditions involving literal values, bind them as typed parameters. The model must select the correct tables, columns, operators, values, joins and aggregation; grammar validity does not guarantee semantic correctness.

## Research questions

1. What is the smallest trainable architecture meeting a defined execution/test-suite accuracy floor under a fixed task distribution?
2. How does the minimum size change with schema difficulty, query complexity, ambiguity, and unseen databases or query skeletons?
3. Does generating schema-indexed structured IR beat generating SQL tokens directly for very small models?
4. How much of the gain comes from grammar constraints, schema linking, parameterized compilation, or model capacity?
5. Do pretrained small models outperform task-specific compact encoder-decoders or discriminative prediction heads at the same parameter/storage/compute budget?
6. Can n-gram conditional memory further shrink the required neural backbone? This is an optional follow-up linked to the [Engram project](../engram-memory/README.md); not a dependency of the primary minimum-size study.
7. What latency, RAM and download size can the best configurations attain on a consumer CPU/browser?

## Hypotheses (untested)

- H1: a schema-conditioned representation and deterministic compiler yield a better size/accuracy trade-off than unconstrained SQL text generation for a narrow supported grammar.
- H2: a small encoder-decoder or schema-aware structured predictor will be more parameter-efficient than a general decoder-only chat model on sufficiently constrained tasks.
- H3: very small models can reach high accuracy on simple and medium-complexity queries, but unseen-schema and compositional tests reveal a larger minimum capacity.
- H4: n-gram conditional memory may help recurring language/SQL patterns but should not substitute for actual schema grounding or compositional reasoning.

## Scope

Start with English, SQLite-compatible, read-only SELECT queries: projection, typed filters, boolean conjunction, sorting, limit, basic aggregations, GROUP BY, and simple key-based joins. Progressively add disjunction, HAVING, nested queries and more complex joins; explicitly label unsupported out-of-scope tasks rather than suppressing all difficult cases.

Provide table names, columns, data types, primary/foreign keys; initially no row contents or value retrieval. Questions needing information unavailable in English + schema must be rejected or marked ambiguous. A later evidence-assisted condition may retrieve value candidates to cover harder benchmarks such as BIRD; report that separately.

No production database access. A query is executed only in an isolated read-only SQLite database with enforced schema policy, complexity/time/row limits and a validated single statement. Server-side authorization remains independent from the model or browser when deployed elsewhere.

## Proposed 2-Track Model Family (Updated 2026-12-31)

Based on Phases 1–7 empirical results ([v2/REPORT.md](v2/REPORT.md), [Journal `#001`–`#017`](journal/README.md)), the project proposition has evolved into a **2-track, multi-size Tiny Text-to-SQL model family** spanning browser WebAssembly tabs to zero-SDK Hugging Face / `Ollama` drop-ins:

### Track A — Pointer-IR Neuro-Symbolic Family *(Verified Today)*

*Smallest footprint, fastest pure-CPU/WASM latency, `100%` EBNF grammar-valid parameterized `?` SQL, dynamic schema conditioning at inference time ([INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)). Distributed via a thin Python/JS SDK (plus optional HF `trust_remote_code`).*

| Tier | Model | Params | Real Disk Size (incl. Tok) | Pure-CPU Latency (p50) | Spider Dev EX (`n=583`) | Spider-Syn EX (`n=570`) | Unseen `H3` | Cross-Schema Safety (`xSy`/`xSp`) | Target Role |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Nano** *(legacy H6)* | `S2_9M` | `9.12M` | `10.56 MB` INT8 | `7.3 ms` | `43.2%` CPU | `31.6%` CPU | `13.3%` | — | Minimum-viable size PoC |
| **Mini** *(Browser-Light)* | **`S4_H8_13M_KD`** | `13.07M` | **`14.95 MB`** INT8 | **`11.4 ms`** | `62.3%` CPU / **`66.9%`** EG-B4 | `52.6%` / `55.8%` | `90.0%` | `99% / 92%` | Ultra-light browser / mobile embeds |
| **Small** *(Flagship Browser/CPU · v1.2 H12)* | **`P3a_H12_v12_KD_GRPO`** *(+ `H12_KD`)* | `18.88M` | **`20.97 MB`** INT8 | **`19.5 ms` E2E** *(Spider `p50`; `57.4 ms` BIRD · `0` DB calls)* | **`66.0%` CPU** / **`77.7%` T1** *(ties `104 MB` UltraBERT CPU!)* | **`55.8%` CPU** / **`57.1%` (`H12_KD`, > `5.1B` Gemma 4!)** | **`100.0%`** | **`98% / 87%`** *(at unified `tau=0.50`)* | **Flagship embedded CPU / browser WASM (`20.1%` BIRD CPU; `82.6%` accepted Spider EX @ `57%` cov)** |
| **Base** *(Desktop CPU · v1.2)* | **`M4_UltraBERT_v12_150M_GRPO`** | `163.40M` | **`104.29 MB`** `W4A32+Emb4` | **`108.2 ms` E2E** *(Spider `p50`; `279.9 ms` BIRD)* | **`66.0%` CPU** / `68.9%` B8 (`73.8%` v1.2-sup) | **`51.4%` CPU** / `54.1%` B8 (`65.3%` T1) | **`100.0%`** | **`100% / 94%`** *(at unified `tau=0.50`)* | **Local desktop CPU (`22.6%` BIRD CPU / `45.7%` v1.2-sup; `86.2%` accepted Spider EX @ `54.6%` cov)** |
| *Reference LLM* | *`Inkling-2-Mini`* | *`26.4B`* | *`16,845 MB` NVFP4 (GPU)* | *`10,716 ms`* | *`78.0%` (p150)* | *`75.3%` (p150)* | *`77.8%`* | — | *Upper-bound general LLM comparator* |

**Post-Audit Dual-Goal Roadmap (Phases 11–13, see [AUDIT.md](AUDIT.md) & [EXPERIMENTS.md](EXPERIMENTS.md)):**
- **Mandatory Standing Benchmark Suite:** Official **Spider 1.0 Dev** (`n=1,034` Full & `n=583` Tier-1), **Spider-Syn Dev**, **BIRD Dev SQLite** (`n=1,534` / Mini-500, with & without `evidence`), and **Spider 2.0-Lite Local SQLite** (`n=135`, strictly eval-only).
1. **Milestone 1 · Phase 11 *(COMPLETED — `P0` Credibility & Audit Sprint, `A2`+`A3`+`A4`+`A5`, [Journal `#023`](journal/023-phase11-p0-credibility-audit-onnx-cpu-risk-coverage-and-coverage-decomposition.md))*:** Measured the *exact shipped* pure-CPU ONNX bundles end-to-end with `0` DB calls (`20.97 MB` `P3a_H11_v12` at `19.9 ms` p50 / `63.44%` Full Spider; `104.29 MB` `UltraBERT_v12` at `108.2 ms` p50 / `65.96%` Full Spider, correcting the earlier 25-row synthetic `69.5 ms` smoke check), calibrated a single unified `tau=0.50` refusal gate + `seq_mean_prob` selective-prediction curves (`81.3%–91.4%` accepted Spider EX), built fail-closed [split_guard.py](tiny_text_to_sql/split_guard.py) confirming `0` sealed/BIRD/unseen leakage, and decomposed exact v1.1/v1.2 grammar coverage vs. model errors.
2. **Milestone 2 · Phase 12 *(NEXT — `P1` Installable OSS Beta & Portfolio Kit, `A6`+`A8`+`A1`)*:** Ship a clean translation/execution boundary (preview-by-default, read-only & table/column allowlists), pinned installable Python package + upgraded `20.97 MB` v1.2 browser WASM demo, SHA-256 model card + license inventory, and a reproducible personal walkthrough kit.
3. **Milestone 3 · Phase 13 *(PLANNED — `P2` Controlled Paper Study, `A10`+`A11`+`A12`)*:** Run a 36-run matched-backbone representation capacity study (`4` representations × `3` sizes × `3` seeds), evaluate on a fresh confirmatory holdout with domain-/family-clustered paired statistics (+ Spider distilled test-suite eval), and assemble the paper around *"How Much Neural Capacity Does Text-to-SQL Require? The Role of Structured Output Representations"*.

### Track B — Standard Hugging Face Zero-SDK Family *(Verified in Phase 8 & Phase 10)*

*Plain-text `CREATE TABLE ... + Question → SQL` following stock Hugging Face `transformers` conventions — works natively out of the box in `transformers` (no `trust_remote_code`), `Ollama`, `llama.cpp`, `vLLM`, and `Transformers.js`, and unlocks arbitrary Tier-2 SQL (`LEFT JOIN`, nested subqueries, `UNION`/`INTERSECT`/`EXCEPT`, `CASE`, `STRFTIME`, window functions).*

| Tier | Model | Active Params (Total) | Est. Q4 Size & Latency | 4-Suite Verified Performance & Trade-Offs |
| --- | --- | :---: | :---: | --- |
| **Seq2Seq Champion (`E9a` · *Verified*)** | **`T5Gemma2_270M_SFT`** (`google/t5gemma-2-270m-270m`) | `368.4M` *(`786.0M` w/ frozen vision)* | **`~192 MB` Q4 text** *(`~409 MB` w/ vision)* · `1,108 ms` CPU / `574 ms` GPU | **Beats `5.1B` `Gemma 4 E2B` on Full Spider (`74.18%`, `97.4%` valid) & Full Spider-Syn (`59.09%`)**, `26.60%` BIRD With-Ev, `1.48%` (`2/135`) S2, `100%/95%` safety ([Journal `#022`](journal/022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md)). Raw-SQL GRPO regressed `-5.7` to `-7.7 pp` (SFT kept); can hallucinate non-existent tables without Pointer-IR masking. |
| **Zero-Shot Modern Causal Baselines (`E9b` · *Verified*)** | **`Gemma 4 E2B`** (`5.1B`), **`Qwen3.5-2B`**, `LFM2.5-1.2B`, `Qwen3.5-0.8B` | `853M–5.10B` | `~456 MB–2.73 GB` Q4 | Verified 4-suite baseline ([Journals `#019`](journal/019-phase8-e9b-four-suite-benchmark-bird-spider2-and-2026-baselines.md) & [`#020`](journal/020-phase8b-track-a-value-grounding-restored-four-suite-eval.md)): `Gemma 4 E2B` leads BIRD With-Ev (`40.16%`) & ties `UltraBERT v1.2` on Spider 2.0-Lite (`2.22%`, `3/135`), while `T5Gemma 2 SFT` now beats it on Full Spider & Full Spider-Syn and Track A beats it on all Tier-1 SQL (`81.8%` / `66.7%`). |

---

## Starting references

- Yu et al., [Spider: cross-domain text-to-SQL](https://aclanthology.org/D18-1425/), [official benchmark/evaluation](https://github.com/taoyds/spider).
- Scholak et al., [PICARD: constrained decoding](https://aclanthology.org/2021.emnlp-main.779/).
- Li et al., [BIRD: database-grounded text-to-SQL](https://arxiv.org/abs/2305.03111) — optional harder setting with value grounding.
- [SQLite SQL syntax](https://www.sqlite.org/lang.html).
