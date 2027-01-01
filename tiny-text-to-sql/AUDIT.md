# Tiny Text-to-SQL audit and action plan

**Review date** 1 January 2027 · **Scope** [Phase 9, commit 7630f9f](https://github.com/mauber91/pocs/tree/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/) · **Status** Independent technical assessment of work in progress

## Executive decision

**Keep the 19M parser as the flagship. Spend the next milestone proving what one downloadable model can do on an ordinary CPU.** Use that same release as a portfolio demonstration, an integration target for developers and a reproducible baseline for research.

The order of priorities matters. First, demonstrate personal technical mastery. Second, ship useful open-source software that other people can operate. Third, use the resulting evidence to pursue a serious NeurIPS submission. Preserve research records from day one so the third goal remains affordable.

| Objective | Current judgment | Evidence that would change the judgment |
|---|---|---|
| Learning and résumé | Already a strong portfolio project. Individual mastery cannot be inferred from a repository. | A technical walkthrough, a personally defended design decision and a reproducible demonstration. |
| Open-source product | Working prototype with a credible embedded analytics use case. Readiness for unattended use is unproven. | Independent installation, measured correctness at a stated answer rate and successful use on outside schemas. |
| Scientific contribution | Promising observation about representational limits. I would lean **weak reject** on the current main-track case. | Strong matched controls, independent evaluation and evidence explaining when representation changes the required model size. |

This is an advisory assessment, not a Stanford affiliation, conference review or estimate of acceptance probability. The research judgment uses the dimensions in the [NeurIPS reviewer guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines) and [main track handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook).

**First three deliverables** — [a reproducible personal demo](#a1), [a measurement report for the shipped artifact](#a2) and [a frozen evaluation manifest](#a3). A larger model experiment can follow under a fixed budget. A full scaling study can wait until developers have tested the product.

## Evidence and limitations

The review covered the [original research question](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/README.md), [experimental plan](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/EXPERIMENTS.md), [earlier capstone](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/v2/REPORT.md), [research journal](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/journal/README.md), [Phase 9 findings and roadmap](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/journal/021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md), selected training and evaluation code, saved reports, synthetic test records and browser fixtures.

| Evidence class | What this audit establishes |
|---|---|
| Independently checked | Python test discovery ran 35 tests. 33 passed and two skipped because local Spider assets were missing. JavaScript parity passed 30 v1.1 and 20 v1.2 fixtures across 571 grammar-mask steps. These check implementation agreement on fixtures. |
| Recalculated | Counts by Spider subset inferred from rounded percentages and denominators. Synthetic test grouping counted directly from the committed records. |
| Reported by the project | Model accuracy, training outcomes, export sizes, inference latency and comparisons against other models. Full training, GPU evaluation and browser performance were not independently reproduced. |
| Proposed | Release criteria, scheduling, experiments and product positioning below are recommendations. Their thresholds are decisions for the project, not established results. |

The original capstone describes an earlier generation. Its sealed-test claims do not transfer to H11. The [integration guide](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/INTEGRATION_GUIDE.md) also introduces older checkpoints. Absolute links throughout this audit pin the reviewed version.

## Findings

### F1 · High impact — Accuracy, size and speed come from different runs

The [four-suite report](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/data/results/four_suite_benchmark_results.json) gives local execution accuracy (EX), meaning the fraction of questions whose predicted result matches the reference under the project grader. These are development results. The specialist columns below use the project's selected decoders. BIRD includes evidence.

| Model | Spider Dev, 1,034 | BIRD Dev, 1,534 | Evaluation setup |
|---|---:|---:|---|
| P3a H9, 19M | 49.71% | 10.56% | Beam 8, execution-based selection |
| P3a H11, 19M | **64.99%** | **22.56%** | Beam 8, execution-based selection |
| UltraBERT H10, 150M | 51.93% | 18.12% | Compile-verified beam 8 |
| UltraBERT H11, 150M | **68.86%** | **26.21%** | Compile-verified beam 8 |
| Qwen3.5-2B | 54.84% | 24.77% | Zero-shot |
| Gemma 4 E2B | 70.02% | 40.16% | Zero-shot |

The [evaluation code](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/eval_four_suites.py#L181-L276) loads PyTorch checkpoints. Its greedy timer excludes value matching, input preparation, compilation and beam search. P3a H11 greedy scores 64.41% on Spider and 17.93% on BIRD. Switching decoding changes the BIRD result by 4.63 percentage points.

The [P3a INT8 report](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/data/results/p3a_h11_v12_onnx_report.json) supports a **20.96 MB bundle, 75.13% raw-gold EX and 18.79 ms median reported CPU latency on 583 Tier-1 Spider questions**. It does not establish 64.99% full Spider EX at that latency. The [UltraBERT export](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/data/results/ultrabert_v12_onnx_report.json) reports 104.29 MB and 69.54 ms. Its [export script](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/export_ultrabert_v12_onnx.py#L107-L131) describes a 25-row synthetic validation timing check. Neither export establishes full-suite browser performance.

**Consequence** — The most persuasive résumé and product claim presently requires two separate sentences. The distinction also affects scientific comparisons of accuracy per unit of compute. See [A1](#a1) and [A2](#a2).

### F2 · High impact — Nearly all of H11's Spider improvement occurs outside the original Tier-1 slice

The [grader identifies Tier-1 by a fixed list of question IDs](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/eval_four_suites.py#L110-L124). Multiplying each reported percentage by its denominator and rounding to the nearest correct answer gives the following decomposition. The last subset is full correct minus Tier-1 correct.

| Model | Tier-1 / 583 | Other / 451 | Total / 1,034 |
|---|---:|---:|---:|
| P3a H9 | 448 | 66 | 514 |
| P3a H11 | 446 | 226 | 672 |
| **P3a net change** | **−2** | **+160** | **+158** |
| UltraBERT H10 | 470 | 67 | 537 |
| UltraBERT H11 | 477 | 235 | 712 |
| **UltraBERT net change** | **+7** | **+168** | **+175** |

The 19M model gained 15.28 percentage points overall while losing two net correct answers on the old slice. This suggests that increasing the range of expressible programs mattered. The 451 remaining examples are **not** a verified list of formerly inexpressible programs. Counts are net changes and cannot identify individual wins or losses.

H11 also changed training examples, [upweighting](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/train_h11_v12_models.py#L203-L228), sequence limits and optimization. The 19M and 150M systems have different backbones and decoders. The observed 3.87-point H11 difference between them cannot isolate parameter count. See [A4](#a4) and [A10](#a10).

### F3 · High impact — Real-world reliability is the main product uncertainty

The latest journal reports P3a cross-schema refusal falling from 92% to 83%. This diagnostic measures rejection of mismatched inputs. It cannot establish the correctness of accepted answers. The [benchmark decoder](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/eval_four_suites.py#L194-L211) passes an abstention threshold of 1.01, while the [training evaluation](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/train_h11_v12_models.py#L490-L493) uses 0.85 for separate diagnostics. Combining those numbers into a single operating guarantee would mislead integrators.

On the 135 local Spider 2.0-Lite tasks, P3a solves one and UltraBERT solves three. The strongest initial fit is developer-controlled SQLite analytics with known relationships, filters and aggregates. Complex warehouse workflows and autonomous execution remain unproven. See [A5](#a5), [A6](#a6) and [A9](#a9).

### F4 · High impact — The older sealed test provides limited independent evidence

The [306 synthetic records](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/data/synthetic_v2/test_sealed.jsonl) contain 54 refusal cases and 252 executable prompts. Grouping executable prompts by database, gold SQL and parameters yields **84 groups of three paraphrases**, spanning nine database instances and three base domains. The [bootstrap](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/eval_sealed_test_capstone.py#L61-L74) resamples individual flags. It does not account for shared programs and domains.

The earlier 66.7% versus 67.5% execution comparison amounts to roughly two additional correct prompts. Overlapping intervals do not prove equivalence. The headline ratio of 98.8% obscures uncertainty about new domains. See [A11](#a11).

### F5 · High impact — Split controls and benchmark reuse limit generalization claims

The [H11 exclusion function](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/scripts/build_h11_v12_corpus.py#L780-L817) collects Spider Dev questions and table sets, BIRD Dev questions and four synthetic validation files. Despite its description, that function does not visibly collect sealed-test questions or BIRD Dev table sets. This is a gap in the guarantee. **No actual training contamination was established.**

The project has repeatedly used Spider and BIRD development results to guide grammar and model decisions. This is expected during product development. They now provide exploratory evidence. Final confirmation requires separate data. See [A3](#a3) and [A11](#a11).

### F6 · Research blocker — The controls do not identify the mechanism

The [direct SQL control](https://github.com/mauber91/pocs/blob/7630f9f8177a8329e1e9a18af353502f0316873c/tiny-text-to-sql/tiny_text_to_sql/models/direct_sql_model.py) shares a backbone design with the early pointer model. A 0% versus 38.5% sealed execution result compares raw subword generation against a system that also changes identifier copying, target length, grammar and compilation. It cannot establish a universal 30M threshold. The 5.23M student also received distillation.

Prior work already addresses [relation-aware schema encoding](https://aclanthology.org/2020.acl-main.677/), [simplified SQL representations](https://aclanthology.org/2021.findings-emnlp.174/), [constrained decoding](https://aclanthology.org/2021.emnlp-main.779/) and [lightweight text-to-SQL models](https://arxiv.org/abs/2508.04623). These are starting points for positioning, not an exhaustive novelty search.

A useful deployment comparison can pit a fine-tuned specialist against a general zero-shot model. A capacity study needs matched supervision and inference budgets. UltraBERT H11 leads Qwen3.5-2B on full BIRD with evidence, 26.21% versus 24.77%, but trails on the 500-question subset, 15.0% versus 19.6%. The ranking depends on the population. See [A7](#a7), [A10](#a10) and [A12](#a12).

## Recommended actions

The sequence below reflects the three stated goals. P0 protects credibility now, P1 supports a usable release, and P2 funds the scientific investigation once the first two goals have evidence. A7 is optional and should run only if it leaves time for the beta.

| Order | Work | Exit decision |
|---|---|---|
| P0 · Next milestone | A1–A4 · Portfolio, measurement, splits and error analysis | Can someone reproduce a defensible claim and explain its limits? |
| P1 · Before public beta | A5–A8 · Reliability, execution safeguards, optional model comparison and packaging | Can a developer install it and understand when to trust it? |
| P1 · During beta | A9 · External pilots | Is it useful on unfamiliar schemas at an acceptable error rate? |
| P2 · Research | A10–A12 · Controlled study, confirmation and paper | Does the evidence support a general finding beyond one implementation? |

### How to read the outcome scores

Each score estimates how closely the alternative would meet that action's **Done when** criteria if you stopped there. The original action is the 10/10 reference. Scores are qualitative judgments about the result. Time savings, cost and ease of implementation appear separately in the trade-offs. They do not raise the score.

| Score | Expected outcome |
|---|---|
| 9-10 | Nearly the same deliverable, with only a small gap or a change in who does the work. |
| 7-8 | The core result survives, with a meaningful limit on scope or evidence. |
| 5-6 | A useful partial result that leaves a major criterion open. |
| 3-4 | Addresses a related need while leaving the central question unresolved. |
| 1-2 | Very little of the intended result survives. |

Compare scores within one action. For example, keeping one model in A7 can be a sensible product decision even though it scores 3/10 for learning whether a fallback helps. A12 scores reflect the goal of producing a defensible research paper, assuming the relevant evidence is available. They do not predict conference acceptance.

<a id="a1"></a>
### A1 · P0 · Demonstrate personal ownership and publish a portfolio case study

**Action.** Record a short offline demo from English through schema pointers, grammar masks, join inference, parameterized SQL and results. Include one wrong answer and one refusal. Write a technical note that explains a prediction you made, an experiment that challenged it and a decision you changed. Distinguish personal work, agent-assisted implementation and upstream components.

**Why.** The project already spans ML, graph algorithms, databases, compression and deployment. A reviewer or interviewer needs evidence of how you reason about those systems without reading 21 journal entries.

**Pros.** Produces immediate résumé material and exposes gaps in understanding. The same example can serve as onboarding documentation.

**Cons.** Writing and rehearsing take time. A curated demo can conceal weaknesses unless it includes failures.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Publish a runnable notebook with a pointer decoder you implement yourself. | **9/10** | Shows how you reason about schema selection and makes experiments easy to inspect. | A reviewer must run the notebook to see the result. Include a worked failure and explain your own contribution. |
| Build a small join compiler and walk through an ambiguous schema. | **8/10** | Shows algorithmic reasoning and makes incorrect joins easy to diagnose. | Demonstrates less of the neural training and deployment work. A short end-to-end trace would close part of that gap. |

Other learning exercises include relation-aware attention, distillation, quantization and execution-reward training.

**Done when.** You can explain the end-to-end path without assistance, reproduce the example from a clean environment and defend the main trade-off. Publish only claims you can personally substantiate.

Suggested evidence-based résumé wording, subject to your role in the work:

> Developed a 19M-parameter text-to-SQL system with schema pointers and deterministic SQL compilation. Local PyTorch evaluation reached 64.99% execution accuracy on Spider Dev with beam search. A separate 20.96 MB INT8 export reached 75.13% on the 583-question Tier-1 subset at 18.79 ms median reported CPU latency.

<a id="a2"></a>
### A2 · P0 · Measure the exact artifact developers will run

**Action.** Start with P3a H11 INT8 greedy on CPU. Run identical question IDs through the PyTorch reference and ONNX export on full Spider, Spider-Syn and BIRD with and without evidence. Add browser measurements and beam search only for configurations the product actually supports. Keep Spider 2.0-Lite as a separate stress test.

**Why.** F1 shows why accuracy, size and latency currently cannot be combined across experiments. Real costs include schema preparation, value indexing, model inference, compilation and any database work used to choose candidates.

**Pros.** Produces defensible performance claims, detects quantization regressions and reveals where optimization matters.

**Cons.** Full evaluation, database setup and cross-runtime comparisons cost time. Timing depends on hardware, thread count and cache state.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Benchmark the shipped artifact on a frozen sample stratified by schema and query difficulty. | **7/10** | Catches runtime regressions quickly at much lower evaluation cost. | Rare failures may be missed. Publish the sample size and selection method and restrict all performance claims to that sample. |

**Done when.** Each published result has one artifact checksum, precision, decoder, threshold, dataset version, hardware profile and runtime version. Save per-question predictions, errors and timings. Report cold start, warm p50/p95, peak memory, download size, database calls per query and execution accuracy. Separate translation time from final query execution. Count any reranking executions in translation time.

<a id="a3"></a>
### A3 · P0 · Preserve a clean path to later research

**Action.** Version the training sources, filters, schema IDs, splits, model ancestry, seeds and commands. Test the exclusion logic with deliberately overlapping fixtures. Check normalized questions, near duplicates, canonical SQL and renamed schema structures. Record which overlaps are meaningful and which reflect common templates. Separate product development data from a future confirmatory set.

**Why.** F5 documents a mismatch between comments and implemented exclusions. It becomes harder to reconstruct provenance after additional distillation, augmentation and user feedback.

**Pros.** Makes contamination claims auditable and allows future experiments to reuse the same data reliably.

**Cons.** Similarity detection has false positives. Model pretraining data may be unavailable. A strict split reduces available examples.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Use a separate evaluator to maintain split fingerprints and return overlap counts. Keep the run manifests and exclusion tests. | **9/10** | Protects sealed examples from training code while retaining an auditable check. | Requires a maintained evaluator. Exact fingerprints miss paraphrases and renamed schemas, so document any unchecked overlap and unknown provenance. |

**Done when.** The builder fails on missing required exclusion inputs, overlap tests pass, and every run records a manifest. Keep the previously opened test as historical evidence and reserve a fresh holdout for A11.

<a id="a4"></a>
### A4 · P0 · Separate grammar coverage from model errors

**Action.** Classify gold programs under both IR versions as supported by both, newly supported, unsupported or unresolved. Compile and execute conversions on multiple database fixtures where possible. Manually inspect conversion failures before calling a query inexpressible. Compare old and new predictions on the same examples.

**Why.** F2 is the strongest lead for both product scope and scientific novelty. An unsupported operation, a failed converter and an incorrect model prediction require different fixes.

**Pros.** Gives developers a usable support matrix and identifies whether the next investment should go into the compiler, training or schema linking.

**Cons.** Gold SQL can have equivalent rewrites. Execution agreement on one database can mask semantic errors.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Manually review a stratified sample of the 451 questions outside Tier-1. | **6/10** | Quickly identifies expensive missing operations and converter bugs. | Cannot estimate regressions inside Tier-1 or establish full-suite coverage. Report the sampling limits and unresolved cases. |

**Done when.** Report verified coverage, accuracy conditional on verified support and overall accuracy with explicit denominators. Break failures down by grounding, wrong join, unsupported operator, decoding, compiler and false refusal.

<a id="a5"></a>
### A5 · P1 · Set a reliability policy for embedded analytics

**Action.** Pick one initial workflow, such as read-only filters and aggregates over an application-owned SQLite schema. Calibrate a decision to answer, clarify or decline on development data. Test ambiguous dates, missing columns, unknown business terms, wrong schemas, unsupported requests and valid but unusual phrasing.

**Why.** F3 shows why valid SQL and high rejection of mismatched schemas are weak substitutes for correct answers. A developer needs to know the cost of mistakes among questions the system accepts.

**Pros.** Makes reliability measurable and enables conservative deployments. Clarifications can recover useful requests.

**Cons.** Stricter thresholds reject valid questions. Calibration can drift on unfamiliar schemas. An uncalibrated confidence score can give false reassurance.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Use a deterministic operation allowlist and SQL preview while deferring numeric confidence. | **6/10** | Gives developers predictable boundaries without a calibration dataset. | An allowed query can still select the wrong values or join. Users shoulder review work, and accepted-answer reliability remains unmeasured. |

**Done when.** Define acceptable error and minimum coverage with the pilot owner before evaluation. Publish the fraction answered, correctness among answered questions, false acceptance and false refusal by schema, plus a risk–coverage curve. If no threshold meets both targets, narrow the supported scope or retain preview-only mode.

<a id="a6"></a>
### A6 · P1 · Separate translation from database execution

**Action.** Return SQL, bound parameters, referenced objects and a structured refusal or clarification reason. Default to preview. Where execution is offered, enforce read-only access at the database boundary, caller-specific schema and column permissions, statement restrictions, timeouts and row limits. Apply the same controls to value indexing and candidate reranking.

**Why.** The model may inspect or execute candidates before the user sees the final SQL. Local inference alone cannot establish permission to read every table or value.

**Pros.** Simplifies integration, reduces unintended access and makes review possible before execution.

**Cons.** Adds policy configuration and tests. Restricting value access may reduce quality. A preview cannot guarantee the user understands a query.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Ship translation only. Delegate authorization and execution to the host and disable database-dependent reranking. | **9/10** | Creates a clean boundary and reduces database access by the library. | Integrators must implement and test permissions and execution limits. Benchmark this mode separately because removing reranking can change accuracy. |

**Done when.** Integration tests demonstrate that disallowed tables, columns and writes, excessive queries and unauthorized candidate reads are blocked. Document local storage, logs, network behavior and what the application must enforce.

<a id="a7"></a>
### A7 · P1 optional · Run one bounded T5Gemma experiment

**Action.** Set a compute and time cap before training. Compare a fine-tuned raw-SQL encoder-decoder against the 19M specialist on the same examples, with the same accessible schema and cell information. Measure performance on scalar functions, nested queries and other unsupported workloads. Begin with supervised fine-tuning. Add execution-reward training only as a separate ablation.

**Why.** This supports your learning objective and tests whether an optional larger model recovers enough missed requests to justify its cost. A much larger backbone cannot isolate the causal effect of output representation.

**Pros.** Provides practical transfer-learning experience, a stronger product comparator and evidence for or against a fallback model.

**Cons.** Increases compute, distribution size, licensing work and maintenance. Routing can complicate reliability and latency claims.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Fine-tune a smaller T5 model under the same evaluation protocol. | **8/10** | Preserves most of the learning and baseline comparison at lower training cost. | Weak results may reflect capacity. The experiment cannot establish whether T5Gemma would justify its deployment cost. |
| Extend the grammar for one high-frequency unsupported operator identified in A4. | **4/10** | May solve a common user problem without adding a second model. | Tests a narrow compiler improvement and leaves transfer learning and fallback value unexplored. |
| Keep one downloadable model and defer the fallback experiment until pilots show demand. | **3/10** | Protects beta time and keeps installation simple. | Provides no direct evidence about a larger model. Track unmet requests so the decision can be revisited. |

**Done when.** Record additional correct answers, mistakes introduced, memory and latency per routed request. Adopt a fallback only if it meets a predefined pilot need and preserves the offline deployment promise. Keep the negative result if it fails.

<a id="a8"></a>
### A8 · P1 · Publish a reproducible open-source beta

**Action.** Create a product-facing entry point with a short demo, pinned installation, example database, supported SQL matrix, model card, versioned artifacts and checksums. Align the integration guide with the released model. Provide a Python quickstart and browser example, automated installation tests, a contribution guide and a release history. Inventory redistribution rights for code, models, training sources and teacher outputs before distributing artifacts.

**Why.** The current material is easier for a researcher to inspect than for a developer to install. An open-source code license alone leaves model and dataset access unresolved.

**Pros.** Creates a public portfolio asset and enables independent verification, bug reports and contributions.

**Cons.** Packages, documentation and version compatibility require ongoing support. Some artifacts may need replacement or separate acquisition.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Keep the current repository and release one supported package first. | **9/10** | Gets developers to a tested installation quickly and preserves existing history. | The second runtime lacks a supported release. Make the supported platform and version prominent. |
| Move to a standalone repository once the API stabilizes, retaining history and a redirect. | **9/10** | Makes installation and releases easier to find without disrupting early development. | Migration requires updating links, automation and issue tracking. Discovery remains harder until the move. |
| For artifacts you cannot redistribute, publish permitted retrieval or rebuild instructions. | **6/10** | Allows others to inspect the code and recreate eligible components. | Access restrictions or rebuild costs may prevent clean installation. State which components are separately licensed and test the documented path. |

**Done when.** A new developer can install a tagged version, run a known query offline after setup, see an unsupported request handled clearly and reproduce a smoke benchmark without private files. State exactly which components are open source and which are separately licensed.

<a id="a9"></a>
### A9 · P1 · Validate usefulness outside the lab

**Action.** Recruit a small set of independent developers across unfamiliar application schemas. Observe time to first successful query, schema setup, repeated use, wrong answers, refusals and support requests. Include tasks selected by those developers. Agree on expected answers before scoring.

**Why.** A real integration can expose business terminology, ambiguous joins, date conventions and changing schemas that public benchmarks miss.

**Pros.** Generates stronger career evidence than download counts and grounds the roadmap in actual user needs.

**Cons.** Recruitment and support take time. Early adopters are a biased sample. Queries and database values may contain sensitive information.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Use independently authored tasks on public databases without live pilots. | **5/10** | Tests unfamiliar questions cheaply with reproducible examples. | Cannot demonstrate voluntary adoption, integration friction or repeat usage. Identify the study as an offline evaluation. |
| Run external pilots but collect only local aggregate metrics. | **8/10** | Preserves evidence of real use while keeping sensitive examples with participants. | Harder to reproduce individual failures or verify scoring. Agree on metric definitions and local checks before the pilot. |

**Done when.** At least one outside developer can reproduce a useful workflow independently and a second unfamiliar schema has been evaluated. Record consent and permitted uses for any shared data. Keep pilot feedback out of the final holdout.

<a id="a10"></a>
### A10 · P2 · Test whether representation changes the capacity needed

**Action.** Run a pilot with four outputs, three sizes and three training seeds, for 36 runs. Use the raw SQL, constrained SQL with copying, schema-indexed SQL and Pointer-IR rows below. Add the other controls before attributing effects to individual components.

| Output | What the comparison helps isolate |
|---|---|
| Raw SQL | Baseline token generation and identifier spelling |
| SQL with copying | Identifier selection |
| Constrained SQL with copying | Grammar validity |
| Schema-indexed SQL with explicit joins | Indexing versus spelling while preserving join decisions |
| NatSQL-like representation | Simplification and inferred structure relative to prior work |
| Pointer-IR | The combined effect of pointers and compiler decisions |

Use 5M, 19M and 75M as proposed pilot sizes. If the result warrants expansion, add 10M, 35M and 150M. Six representations × six sizes × three seeds gives 108 total runs. Match backbone families, pretraining, examples, training budget, tuning effort, schema access and inference budgets within each size. Log unavoidable differences, including target lengths and actual parameters. Diagnose the old 0% control through training fit, truncation, SQL validity, identifier errors and convergence before relying on it.

**Why.** F2 and F6 motivate the question, *How does output representation change the smallest model that generalizes to unfamiliar schemas?* A controlled design makes an answer interpretable even if copying explains most of the improvement.

**Pros.** Distinguishes compiler coverage, learning efficiency and search effects. The result can guide smaller releases as well as a paper.

**Cons.** A full matrix is expensive. Equal token budgets and equal numbers of examples are different controls when targets have different lengths. The pilot alone cannot identify every mechanism.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Compare constrained SQL with copying against Pointer-IR at two sizes and three seeds. | **7/10** | Requires 12 runs instead of 36 and retains replication for the main comparison. | Two sizes give a weak picture of the capacity curve. Results cannot isolate copying, grammar or compilation effects. Limit claims to the two configurations and defer unrelated sweeps. |

**Done when.** Plot accuracy against parameters and actual inference cost on both shared-support and full data. Report target length, identifier decisions, grammar branching, training cost and results by composition depth. For each preregistered accuracy target, report the smallest tested model that meets it. If no tested model qualifies, mark the target unreached. Only compute size ratios where both representations qualify.

<a id="a11"></a>
### A11 · P2 · Confirm the result on independent data with paired statistics

**Action.** Before unsealing fresh domains, freeze the candidate checkpoints, decoder, rejection policy, metrics and primary comparison. Save paired per-question outcomes. Resample semantic query families together, report database-level differences, examine sensitivity to excluding individual domains and report seed variation separately. For Spider, add [distilled test-suite evaluation](https://aclanthology.org/2020.emnlp-main.29/) where available.

**Why.** One database may give identical results for different SQL programs. Repeated paraphrases and benchmark-guided development further limit the interpretation of row-level intervals. A claim of non-inferiority requires a justified acceptable loss defined in advance.

**Pros.** Tests semantic correctness, robustness and uncertainty without counting paraphrases as independent domains.

**Cons.** New schemas and reference answers are costly. With only a few domains, even clustered intervals can be unstable. Distilled test suites approximate semantic correctness.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Use paired comparisons on existing development databases and label the analysis exploratory. | **4/10** | Reuses saved predictions and reveals which databases drive the effect. | Repeated development use prevents independent confirmation. Avoid equivalence claims and broad generalization to new domains. |

**Done when.** Release the protocol and permitted prediction records, explain missing cases and report the paired difference with uncertainty. Claim non-inferiority only if the appropriate confidence bound clears the predefined margin. Treat Spider-Syn as a related wording stress test.

<a id="a12"></a>
### A12 · P2 · Select the paper around the strongest supported finding

**Action.** Update the literature review, write a one-page claim and evidence table, and choose one primary contribution. The leading candidate is *How Much Neural Capacity Does Text-to-SQL Require? The Role of Structured Output Representations*. Include the strongest competing explanation, failed experiments, limitations and reproducible commands.

**Why.** The implementation combines established ideas. A reusable finding about when deterministic computation helps would give a broader audience a reason to care.

**Pros.** Keeps the paper focused and preserves the value of a negative result. The project remains useful even if publication takes longer.

**Cons.** A narrow paper leaves some engineering contributions outside the main narrative. Further prior work may reduce the novelty of the initial hypothesis.

**Alternatives and trade-offs**

| Alternative | Outcome match | What you gain | What you give up or need to manage |
|---|---:|---|---|
| Study selective prediction using accepted-answer risk and coverage. | **9/10** | Builds on A5 and could explain when a small parser can reliably decline a request. | Requires calibrated comparisons across unseen schemas and changes the central question from capacity to reliability. |
| Study schema adaptation with fixed amounts of supervision. | **8/10** | Connects onboarding costs to measurable learning efficiency. | Requires independent schemas and careful controls for prior exposure and annotation effort. |
| Study model routing under fixed quality and cost targets. | **8/10** | Connects the optional fallback experiment to deployment economics. | Requires multiple maintained models and matched end-to-end timing. Hardware differences may dominate. |
| Study how well benchmark performance predicts outcomes in deployed applications. | **8/10** | Turns external pilots into evidence about benchmark validity. | Requires enough independent applications, compatible metrics and permission to use results. A handful of pilots supports only a case study. |

**Venue fit.** NeurIPS or ICLR suits a general ML finding. ACL or EMNLP gives a semantic parsing contribution a specialist audience. MLSys puts greater weight on measured system trade-offs. A demonstration track highlights a working tool but provides less room for a full scientific argument. The scores above assess the research direction, independent of venue.

**Done when.** An independent reader can reproduce the central figure, explain which intervention changed the outcome and identify the population to which the conclusion applies. If that standard is unmet, release the technical report and product while research continues.

## Progress review

| Goal | Evidence to bring to the next review | Decision it supports |
|---|---|---|
| Personal development | Demo, personal design note, a failure explained and a clean reproduction | Which technical skill needs deliberate practice? |
| Product | Time to first query, useful integrations, answer rate, accepted-answer error, p95 latency, memory and bundle size | Ship, narrow scope or improve a specific failure mode? |
| Research | Split manifest, supported-query decomposition, paired predictions, seed variance and compute log | Expand the study, revise the hypothesis or report a negative result? |

The portfolio milestone can succeed before the first external installation. The product can succeed even if the representation hypothesis fails. A credible paper depends on explaining what changed and how far the evidence generalizes.
