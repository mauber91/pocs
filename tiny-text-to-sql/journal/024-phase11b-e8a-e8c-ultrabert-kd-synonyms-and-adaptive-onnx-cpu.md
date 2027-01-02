# Journal Entry #024 — Phase 11b (`E8a` + `E8c` + Adaptive ONNX CPU): Upgrading the `20.97 MB` Flagship Browser Model at `0 MB` Extra Size

| Field | Value |
| --- | --- |
| **Entry ID** | `024` |
| **Date** | `2027-01-02` |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 11b — `E8a` Cross-Arch KD + `E8c` Zero-Byte Synonyms + Zero-DB-Call Adaptive Compile-Verified ONNX CPU |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Completed & Verified (`E8a` + `E8c` + Adaptive Passed at `0.00 MB` Extra Bundle Size; `KD` vs `GRPO` Trade-Off Documented; First-Pass `Qwen3.5-2B` & Raw-CE Selection Catches Logged; Sealed Test Frozen)** — Upgraded the shipped **`20.97 MB`** (`21,984,014` B) `INT8` pure-CPU Pointer-IR v1.2 bundle without adding a single byte of model weights or a single DB query during translation (`db_calls_during_translation = 0`). Combined (1) **`E8c` synonym augmentation** (`9,723` clean `google/gemma-4-E2B-it` rewrites filtered by fail-closed `split_guard.py` + frozen `M4_UltraBERT_v12` NLL, `93.58%` keep rate, rejecting `215` drifted paraphrases), (2) **`E8a` cross-architecture top-8 soft-logit KD** (`M4_UltraBERT_v12 → P3a_H12`, `54,817/54,817` aligned dynamic action-space rows, `kd_alpha=0.35`, `T=1.5`, `rat_lex_drop=0.15`), (3) **Stage 2 orig+synonym SQLite GRPO** (`5,135` contrastive groups, `kl_k3=0.0337`), and (4) **zero-DB-call adaptive compile-verified Beam-4 + in-memory `DBValueIndex` literal snapping** ([`onnx_runner.py`](../tiny_text_to_sql/onnx_runner.py)). On identical pure-CPU end-to-end benchmarks (`4` intra-op threads), **`P3a_H12_v12_KD_GRPO` + Adaptive (`20.97 MB`, `19.45 ms` Spider `p50`)** hits **`65.96%` Full Spider** (**tying `104.29 MB` `UltraBERT_v12` ONNX CPU at `4.97×` smaller size & `5.56×` faster speed**), **`77.70%` Tier-1 Spider**, **`55.80%` Full Syn**, **`20.14%` BIRD With-Ev**, `9.00%` BIRD Mini-500 No-Ev, `0.74%` (`1/135`) S2, and **`98.0% / 87.0%`** unified `tau=0.50` refusal safety (`82.59%` accepted Spider EX @ `56.67%` cov under `c≥0.95`). Pure **`P3a_H12_v12_KD` + Adaptive (`20.97 MB`, `19.28 ms` Spider `p50`)** hits **`57.06%` Full Spider-Syn** (**beating `5.10B` `Gemma 4 E2B`'s `56.58%` at `270.2×` fewer params & `18.97 ms` CPU**), **`67.37%` Tier-1 Syn** (new Track A CPU record), `65.38%` Full Spider, `20.01%` BIRD With-Ev, **`9.60%` BIRD Mini-500 No-Ev** (tying `2.21B` `Qwen3.5-2B`), and `97.0% / 82.0%` safety. **`test_sealed.jsonl` remained permanently untouched.** |
| **Prior entries & commits** | [`023`](023-phase11-p0-credibility-audit-onnx-cpu-risk-coverage-and-coverage-decomposition.md) (Phase 11 `P0` Credibility Audit) · [`022`](022-phase10-e9a-t5gemma2-track-b-full-sql-four-suite.md) (Phase 10 `E9a` `T5Gemma 2`) · [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md) (Phase 9 `H11` Pointer-IR v1.2) · [`020`](020-phase8b-track-a-value-grounding-restored-four-suite-eval.md) (Phase 8b Value Grounding Restored) · Rule: [`../../AGENTS.md`](../../AGENTS.md) |
| **Code & Docs Updated** | [`../scripts/build_e8c_synonym_corpus.py`](../scripts/build_e8c_synonym_corpus.py) · [`../scripts/train_h12_e8a_e8c_browser_champion.py`](../scripts/train_h12_e8a_e8c_browser_champion.py) · [`../scripts/eval_h12_onnx_cpu_and_adaptive.py`](../scripts/eval_h12_onnx_cpu_and_adaptive.py) · [`../tiny_text_to_sql/onnx_runner.py`](../tiny_text_to_sql/onnx_runner.py) · [`../README.md`](../README.md) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) · [`../v2/REPORT.md`](../v2/REPORT.md) · [`../research.json`](../research.json) |
| **Reports, Artifacts & Chart** | [`../data/e8c_synonyms/build_report.json`](../data/e8c_synonyms/build_report.json) · [`../data/e8c_synonyms/synonym_train_v12.jsonl`](../data/e8c_synonyms/synonym_train_v12.jsonl) (`8,837,580` B) · [`../data/results/h12_e8a_e8c_train_results.json`](../data/results/h12_e8a_e8c_train_results.json) · [`../data/results/h12_e8a_e8c_onnx_cpu_report.json`](../data/results/h12_e8a_e8c_onnx_cpu_report.json) · [`../data/results/p3a_h12_v12_onnx_report.json`](../data/results/p3a_h12_v12_onnx_report.json) · [`../data/results/p3a_h12_v12_kd_onnx_report.json`](../data/results/p3a_h12_v12_kd_onnx_report.json) · [`../data/results/a2_a5_shipped_onnx_cpu_report.json`](../data/results/a2_a5_shipped_onnx_cpu_report.json) · `data/results/a2_shipped_onnx_preds/` (`P3a_H11_v12_19M_GRPO_adaptive_b4_snap_onnx_cpu.jsonl`, `P3a_H12_v12_KD_19M_{greedy,adaptive_b4_snap}_onnx_cpu.jsonl`, `P3a_H12_v12_KD_GRPO_19M_{greedy,adaptive_b4_snap}_onnx_cpu.jsonl`) · [`../results/charts/17_phase11b_h12_e8a_e8c_browser_flagship.png`](../results/charts/17_phase11b_h12_e8a_e8c_browser_flagship.png) (`645,831` B) |

---

## Abstract

Before packaging the Phase 12 OSS Beta and browser WebAssembly demo, Phase 11b executed **`E8c` (zero-byte synonym augmentation)**, **`E8a` (cross-architecture soft-logit KD from `M4_UltraBERT_v12` into `18.88M` `P3a`)**, **orig+synonym SQLite GRPO**, and a **zero-DB-call adaptive compile-verified ONNX CPU engine** — keeping bundle size strictly fixed at **`20.97 MB`** (`+0.00 MB`) and `db_calls_during_translation = 0`. Two critical quality catches shaped the final pipeline: (1) replacing an initial leaky `Qwen/Qwen3.5-2B` paraphraser (`46.4%` keep rate) with zero-example-leakage `google/gemma-4-E2B-it` plus a frozen `M4_UltraBERT_v12` round-trip semantic NLL filter (`93.58%` keep rate, `9,723` verified rewrites), and (2) replacing raw-CE checkpoint selection (which initially reverted to epoch `0` because KD softens logits below an already-sharpened GRPO init) with execution-accuracy selection across epochs `1..4`. On identical pure-CPU end-to-end evaluation, **`P3a_H12_v12_KD_GRPO` + Adaptive** jumped `+2.52 pp` to **`65.96%` Full Spider** (tying `104.29 MB` `UltraBERT_v12` ONNX CPU at `4.97×` smaller size and `5.56×` faster latency: `19.45 ms` vs `108.15 ms`), **`20.14%` BIRD With-Ev** (`+2.86 pp`), and **`98.0% / 87.0%`** unified `tau=0.50` refusal safety, while pure **`P3a_H12_v12_KD` + Adaptive** reached **`57.06%` Full Spider-Syn** (`+3.09 pp`, beating `5.10B` `Gemma 4 E2B`'s `56.58%` at `270.2×` fewer parameters in `18.97 ms` CPU) and `9.60%` BIRD Mini-500 No-Ev.

---

## 1. Research Context & Hypotheses

Phase 11 (`P0` Credibility Audit, Entry [`023`](023-phase11-p0-credibility-audit-onnx-cpu-risk-coverage-and-coverage-decomposition.md)) established the first strictly apples-to-apples pure-CPU ONNX benchmark (`a2_a5_shipped_onnx_cpu_report.json`) for the flagship browser model **`20.97 MB` `P3a_H11_v12_19M_GRPO`**, exposing **three concrete, fixable gaps** that could be targeted at **`0 MB` extra download size** prior to Phase 12 OSS Beta packaging:

1. **Synonym robustness gap (`-9.47 pp` drop on Spider-Syn):** `P3a_H11_v12` ONNX CPU Greedy dropped from `63.44%` Full Spider (`75.13%` Tier-1) to **`53.97%` Full Spider-Syn (`65.61%` Tier-1)**. Lexical memorization of Spider/BIRD column surface strings leaves the `18.88M` encoder brittle to unseen domain synonyms.
2. **Greedy `CompileError` / empty-SQL misses on verified queries:** In `A4` ([`a4_grammar_coverage_decomposition.json`](../data/results/a4_grammar_coverage_decomposition.json)), `P3a_H11_v12` logged **`113` `false_refusal_or_empty` misses on verified v1.2 BIRD Dev queries** (and `35` on Spider Dev), contributing to the gap between `17.28%` CPU Greedy BIRD With-Ev and `22.56%` PyTorch Beam-8 (Entry [`021`](021-phase9-h11-pointer-ir-v12-tier15-four-suite-breakthrough.md)). Full-suite ONNX Greedy compile failure counts in `P3a_H11_v12_19M_GRPO_onnx_cpu.jsonl` were `81` (Spider), `101` (Spider-Syn), `381` (BIRD With-Ev), `97` (BIRD No-Ev Mini-500), and `87` (Spider 2.0-Lite).
3. **Capacity gap to `104.29 MB` `M4_UltraBERT_v12`:** On pure-CPU ONNX Greedy, `20.97 MB` `P3a_H11_v12` trailed `104.29 MB` `M4_UltraBERT_v12` (`W4A32+Emb4`, `108.15 ms` Spider `p50`) by **`-2.52 pp` Full Spider** (`63.44%` vs `65.96%`), **`-4.12 pp` Tier-1 Spider** (`75.13%` vs `79.25%`), and **`-5.34 pp` Full BIRD With-Ev** (`17.28%` vs `22.62%`) — while earlier Phase 9 PyTorch Beam-8 showed an even larger `v1.2`-BIRD gap.

**Hypotheses tested in Phase 11b:**
- **`H-E8c` (Zero-Byte Synonyms):** Adding high-precision, schema-conditioned, semantically NLL-filtered synonym paraphrases over Spider/BIRD/Gretel Train (`+ rat_lex_drop`) improves unseen synonym and paraphrase EX without growing the model.
- **`H-E8a` (Cross-Architecture Action-Space KD):** Because Pointer-IR maps different encoder tokenizers (ModernBERT BPE `~50k` vs ELECTRA WordPiece `~30k`) into the **exact same dynamic action space** (`71` fixed + `@T*`/`@C*`/`@FK*`/`@Q*`), distilling top-8 soft logits from frozen `M4_UltraBERT_v12` transfers `150M`-scale relational linking directly into the `18.88M` student.
- **`H-Adaptive` (Zero-DB-Call Compile-Verified Fallback):** Running fast Greedy first and invoking pure-CPU Beam-4 over the already-computed `enc_memory` *only* on Greedy `CompileError` — paired with in-memory `DBValueIndex` literal snapping — recovers `CompileError` and casing/alias misses with zero added median latency on Spider and zero SQLite calls during translation.

**Immutability & sealed-test hygiene:** Entries `001`–`023` remain immutable. `data/synthetic_v2/test_sealed.jsonl` (`298,863` B, `sha256: 66c7064350980261d3305e08d8c1ac7953d3e94edc3ab1e8f8bdb3fc70ffa45f`) remained strictly locked inside fail-closed [`split_guard.py`](../tiny_text_to_sql/split_guard.py) as opaque exclusion hashes and was never inspected, trained on, or evaluated.

---

## 2. Methodology & Artifacts

### 2.1 `E8c` Synonym Data Curation & Critical Quality Catch ([`build_e8c_synonym_corpus.py`](../scripts/build_e8c_synonym_corpus.py))

#### First-Pass Negative Catch (`Qwen/Qwen3.5-2B` — Discarded)
An initial stdout-verified draft run using `Qwen/Qwen3.5-2B` failed quality inspection and was discarded before training:
- **Prompt-example leakage:** Few-shot examples inside the prompt leaked unrelated domain nouns — specifically injecting **`"vocalist"`** and **`"arena"`** into unrelated schemas (`race_track` and `small_bank_1`).
- **Semantic entity drift:** Rewrites occasionally swapped one schema table for another (e.g. `album → artist`).
- **IR span format mismatch:** Using `LIT_SPAN:s:e` instead of the corpus's actual `LIT_SPAN(s,e)` token syntax failed span re-alignment, dragging overall keep rate down to **`46.4%`**.

*(Note: Because `build_e8c_synonym_corpus.py` was upgraded in place and re-ran cleanly, `data/e8c_synonyms/build_report.json` stores only the final accepted `google/gemma-4-E2B-it` pass; the discarded `Qwen/Qwen3.5-2B` run observations above are preserved here from stdout verification for auditability.)*

#### Winning Pass (`google/gemma-4-E2B-it` + Frozen `M4_UltraBERT_v12` NLL Filter)
The final offline pipeline (`elapsed_seconds = 969.4 s`, `seed = 42`, `temperature = 0.65`, `top_p = 0.90`, `max_new_tokens = 56`, `HF_HUB_OFFLINE = 1`) enforced five strict filters:
1. **Zero-example-leakage schema-conditioned prompt:** Lists only the database's actual table names (`tables[:12]`) and verbatim literal values to keep, with zero domain-specific few-shot nouns.
2. **Exact `LIT_SPAN(s,e)` re-alignment + compilation equivalence:** Supports both `LIT_SPAN(s,e)` and legacy 3-token `LIT_SPAN s e`, requiring `c_orig.sql == c_new.sql`, identical `params`, `not c_new.abstained`, and `PointerIRGrammarMask(allow_v12=True).validate_sequence(exp_toks)`.
3. **Lexical diversity & dedup:** Rejects identical questions, Jaccard similarity `> 0.85`, duplicates per `db_id`, and length violations (`< 8` or `> 260` chars; `< 3` or `> 72` tokens; `> 92` expanded IR tokens).
4. **Fail-closed split guard ([`split_guard.py`](../tiny_text_to_sql/split_guard.py)):** Checks Spider Dev/Syn, BIRD Dev, Spider 2.0, Synthetic v2 val, and `test_sealed.jsonl` hashes — blocking **`5`** candidate rewrites (`skip_guard_forbidden_question: 5`).
5. **Round-trip semantic fidelity filter (`M4_UltraBERT_v12_150M_GRPO`):** Scores teacher gold-IR NLL on original vs paraphrased questions and rejects any rewrite where **`nll_para > max(1.10, nll_orig + 0.70)`**, discarding **`215`** semantically drifted hallucinations (`skip_semantic_nll_drift: 215`).

**Exact `build_report.json` Funnel (`10,390` candidates → `9,723` kept, `93.58%` keep rate):**

| Stage / Bucket | Count | Notes |
| --- | :---: | --- |
| `candidates_total` | `10,390` | Spider Train + BIRD Train + Gretel v1.2/v1.1 |
| `skip_span_lost` | `178` | Verbatim literal span dropped or altered |
| `skip_compile_mismatch` | `136` | Compiled `(sql, params)` differed from gold |
| `skip_dup` | `120` | Duplicate normalized question for `db_id` |
| `skip_too_similar` | `9` | Token Jaccard `> 0.85` |
| `skip_guard_forbidden_question` | `5` | Blocked by fail-closed `split_guard.py` |
| `skip_len` | `3` | Character length outside `[8, 260]` |
| `skip_compile_err` | `1` | Compilation error after re-alignment |
| `pre_filtered_total` | `9,938` | Passed grammar, compile, and split guard |
| `skip_semantic_nll_drift` | **`215`** | Rejected by frozen `M4_UltraBERT_v12` NLL filter |
| **`kept_total` (`keep_rate_pct`)** | **`9,723` (`93.58%`)** | **`4,396` Spider + `2,786` BIRD + `2,541` Gretel** |

**Representative Verbatim Kept Pairs (`nll_para` from `build_report.json`):**
- `race_track` (`nll_para = 0.0147`): *"Show the name and location for all tracks."* → *"Retrieve the name and location for every track."*
- `tracking_orders` (`nll_para = 0.0242`): *"Find the order id and customer id associated with the oldest order."* → *"What is the order ID and customer ID for the earliest recorded order?"*
- `e_learning` (`nll_para = 0.0301`): *"Find the student ID and login name of the student with the most course enrollments"* → *"What is the student ID and login name for the student who has enrolled in the highest number of courses?"*
- `storm_record` (`nll_para = 0.0475`): *"What is the storm name and max speed which affected the greatest number of regions?"* → *"Which storm name and maximum speed impacted the highest quantity of regions?"*
- `chinook_1` (`nll_para = 0.0652`): *"Show the album names, ids and the number of tracks for each album."* → *"Retrieve the album names, their corresponding IDs, and the total count of tracks associated with each album."*

**Representative Verbatim Rejected Semantic-Drift Pairs (`build_report.json`):**
- `store_1` (`nll_orig = 0.035 → nll_para = 1.831`): *"Who is the youngest employee in the company? List employee's first and last name."* → *"Which employee has the lowest hire date, and what are their first and last names?"* *(conflated age with hire date!)*
- `products_for_hire` (`nll_orig = 0.035 → nll_para = 1.573`): *"Are the customers holding coupons with amount 500 bad or good?"* → *"Which customers possess discount coupons with an amount of 500?"* *(dropped the `bad or good` target column!)*
- `college_1` (`nll_orig = 0.070 → nll_para = 3.447`): *"Count different addresses of each school."* → *"How many distinct locations are there for each institution?"* *(ambiguous drift across `address` vs `location`)*
- `hr_1` (`nll_orig = 0.035 → nll_para = 1.533`): *"display the employee ID for each employee and the date on which he ended his previous job."* → *"Show the employee ID along with the date they left their preceding position for every employee."*
- `debate` (`nll_orig = 0.020 → nll_para = 1.467`): *"Show different parties of people along with the number of people in each party."* → *"Display the distinct political affiliations of the individuals and the count of people belonging to each affiliation."*
- `college_1` (`nll_orig = 0.106 → nll_para = 1.309`): *"What are the different locations of the school with the code BUS?"* → *"Which distinct campus locations are associated with the code BUS?"*

---

### 2.2 `E8a` Cross-Architecture Soft-Logit KD & Stage 2 SQLite GRPO ([`train_h12_e8a_e8c_browser_champion.py`](../scripts/train_h12_e8a_e8c_browser_champion.py))

**Why cross-tokenizer KD works cleanly in Pointer-IR:** The teacher (`M4_UltraBERT_v12_150M_GRPO`, ModernBERT BPE `~50k` vocab) and student (`P3a_H12`, ELECTRA WordPiece `~30k` vocab, **`18,876,887` total params**: `4,030,464` embeddings, `11,057,296` encoder body, `3,160,832` decoder body, `628,295` heads) use completely different input tokenizers — yet share an **identical dynamic output action space** (`71` fixed IR tokens + `@T*`/`@C*`/`@FK*`/`@Q*`). By indexing rows identically (`_precompute_aligned`), **`54,817 / 54,817` (`100%`)** training rows achieved exact step-for-step alignment (`teacher_aligned_rows = 54,817`).

**Stage 1 — Teacher Caching + Soft-Logit KD (`P3a_H12_v12_KD_19M`):**
- Frozen `M4_UltraBERT_v12` ran once in `BF16` (batch `24`) to cache compact `(top_ids: uint16, top_logits: float16)` top-8 sparse teacher distributions (**`164 s` on RTX 4090**, per run stdout).
- **Exact executed hyperparameters** (recorded in [`h12_e8a_e8c_train_results.json`](../data/results/h12_e8a_e8c_train_results.json) and script CLI defaults; note the script docstring still mentions earlier draft constants `0.50 / 2.0 / 0.20`): `seed = 42`, warm-started from `checkpoints/h11/P3a_H11_v12_19M_GRPO.pt`, **`kd_alpha = 0.35`**, **`kd_temp = 1.5`**, **`rat_lex_drop = 0.15`**, `label_smoothing = 0.03`, `batch_size = 32`, `OneCycleLR` (`lr_enc = 2.5e-5`, `lr_other = 1.2e-4`, `pct_start = 0.08`, cosine anneal, `weight_decay = 0.01`), `epochs = 4`, `value_dropout_prob = 0.10`.
- **Full-support KL loss:** Computed over the student's **full** `F.log_softmax(lg_f / T, dim=-1)` gathered at the teacher's top-8 indices (`sum(p_t * (log p_t - s_logp_top)) * T^2`), avoiding truncated-softmax normalization distortion.
- **Corpus weighting:** Synthetic v2 Train + Spider Train v1.2 (2× boost on `uses_v12` rows) + `paraphrases_v1_1` + `compositional_h3_train` + `balanced_abstain_train` + external BIRD/Gretel v1.2 (holding out 250 disjoint Gretel v1.2 DBs for selection; 2× boost on BIRD `uses_v12`) + `E8c` synonym rewrites (**2× weight on `spider_syn_aug`**). Total KD training wall time: **`1,287.7 s`** (`~321–323 s/epoch`).

**Critical Methodological Catch — Raw-CE Selection Reverted to Epoch 0:**
Because soft-logit KD intentionally flattens/softens token distributions relative to an already-sharpened GRPO warm-start (`P3a_H11_v12`), raw validation cross-entropy (`sel_loss`) initially favored epoch `0` (`sel_loss = 0.3054` reported during initial debugging; note in the final run table below `sel_loss` actually dropped to `0.2570` at epoch 3 under the final `kd_alpha=0.35, T=1.5` recipe). Switching checkpoint selection to actual SQLite execution accuracy + refusal safety across epochs `1..4` (`joint = 0.45 * val_unseen_schema + 0.45 * val_unseen_paraphrase + 0.10 * val_xsynth`, zero Spider/Syn/BIRD Dev peeking) cleanly selected **epoch `3`** (`joint_score = 78.61`, `val_unseen_schema = 80.67%` — a new `21 MB` record, `val_unseen_paraphrase = 72.01%`, `val_xsynth = 99.0%`).

**Stage 2 — Execution-Verified SQLite GRPO (`P3a_H12_v12_KD_GRPO_19M`):**
- Rollout pool: **`8,952`** queries (`5,563` original Spider Train v1.2 + `2,500` `E8c` Spider synonym rewrites + `900` Synthetic Train rows; `beam_size = 6`, SQLite-graded; `rollout_seconds = 1,778.2 s`).
- Rollout yield: `train_top1_ex_pct = 97.86%`, `train_oracle_ex_pct = 99.55%`, yielding **`5,135` contrastive groups**.
- Policy optimization: `grpo_epochs = 2` (`grpo_seconds = 600.6 s`), `clip_eps = 0.20`, `kl_beta = 0.05` (`k3` estimator), `groups_per_step = 16`, `lr_enc = 8e-6`, `lr_other = 3e-5`, SFT anchor weight `0.25` (`comp_h3_train` + `balanced_abstain_train` + `900` synth + `1,000` para + `1,200` v1.2 boost + `1,600` `E8c` synonyms, `rat_lex_drop = 0.15`, `value_dropout = 0.10`).
- Epoch logs: Epoch 1 (`pg_loss = -0.0396`, `kl_k3 = 0.0273`, `anc_loss = 0.3719`), Epoch 2 (`pg_loss = -0.0613`, **`kl_k3 = 0.0337`**, `anc_loss = 0.3543`).

---

### 2.3 Zero-PyTorch, Zero-DB-Call Adaptive Compile-Verified ONNX CPU ([`onnx_runner.py`](../tiny_text_to_sql/onnx_runner.py))

[`PureONNXPointerIRRunner`](../tiny_text_to_sql/onnx_runner.py) imports **only** `onnxruntime` + `numpy` (zero `torch` import). Its `decode_adaptive_compile_verified(...)` method executes:
1. **Single Encoder Pass + Fast Greedy Constrained Decode:** Computes `enc_memory`, `action_in_bank`, `schema_k`, `span_k` once; runs grammar-masked Greedy decoding (`allow_v12=True`, `max_steps=88`) while capturing step-0 `p_abstain = p_oos + p_ambig` and `seq_mean_prob`.
2. **Compile Check (Zero Overhead on Clean Queries):** Runs `parse_ir` + `compile_ir`. When Greedy compiles cleanly (`97.0%–98.3%` of Spider, `90.4%–93.5%` of BIRD), **zero beam decoding runs (`0.00 ms` `fallback_ms` `p50`)**.
3. **Adaptive Pure-CPU Beam-4 Fallback (CompileError Only):** Only when Greedy fails `compile_ir` (e.g. invalid join/scope/empty output) does `_beam_decode_from_memory` run static-batch=1 pure-CPU Beam-4 **reusing the cached `enc_memory`** (no re-encoding!) and select the highest-scoring beam that compiles cleanly.
4. **In-Memory Canonical Literal Snapping (`0` DB Calls):** Calls `_try_snap_params` against the pre-built in-memory `DBValueIndex` (`<0.05 ms` overhead, zero SQLite execution calls during translation).

**Exact Shipped Pure-CPU ONNX INT8 Bundle Manifests & SHA-256 Checksums (`h12_e8a_e8c_onnx_cpu_report.json`):**

| Bundle (`total_bytes` / `MB`) | `p3a_encoder_int8.onnx` | `p3a_decoder_int8.onnx` | `p3a_heads_fp16.npz` | `tokenizer/tokenizer.json` |
| --- | --- | --- | --- | --- |
| **`P3a_H11_v12`** (`21,984,014` B / `20.97 MB`) | `16,557,642` B · `5b85fb97c1337e8e...` | `3,453,053` B · `afe752a37c4a9862...` | `1,261,558` B · `8830b89b3acb2397...` | `711,396` B · `d241a60d5e8f04cc...` |
| **`P3a_H12_v12_KD`** (`21,984,017` B / `20.97 MB`) | `16,557,643` B · `f44ba039f8c34964...` | `3,453,055` B · `3e5dbf9cdd74cdb6...` | `1,261,558` B · `4141320349a2a906...` | `711,396` B · `d241a60d5e8f04cc...` |
| **`P3a_H12_v12_KD_GRPO`** (`21,984,016` B / `20.97 MB`) | `16,557,643` B · `d0070614a1a3b198...` | `3,453,054` B · `1f1306accc904b82...` | `1,261,558` B · `b30e5dd82a16295e...` | `711,396` B · `d241a60d5e8f04cc...` |

*(Full 64-character SHA-256 digests are preserved in `h12_e8a_e8c_onnx_cpu_report.json`; all three bundles also include `tokenizer/tokenizer_config.json` (`365` B, `b568faa40e8980cc2daf9019ca9e631972ad6cb9835068fb1106a3b8b4c83c1b`). Note the `1–3` byte delta is dynamic INT8 quantization padding — **rounded bundle size is identically `20.97 MB`**; `export_p3a_onnx.py` reports `20.96 MB` because its summary rounds `heads+enc+dec+tok` slightly differently.)*

---

## 3. Verification & Results

### 3.1 Environment
`Windows-11-10.0.26300-SP0`, Python `3.13.13`, `onnxruntime 1.32.0`, `onnx 1.24.0`, **`intra_op_threads = 4`**, `HF_HUB_OFFLINE = 1`.

### 3.2 Stage 1 KD Training Logs & PyTorch Synthetic Validation (`tau = 0.50`, [`h12_e8a_e8c_train_results.json`](../data/results/h12_e8a_e8c_train_results.json))

| Epoch | `total_loss` | `ce_loss` | `kl_loss` | `sel_loss` | `val_unseen_schema` | `val_unseen_paraphrase` | `val_xsynth` | `joint_score` | Wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.4374` | `0.4523` | `0.4097` | `0.2582` | `79.33%` | **`72.35%`** | `97.0%` | `77.96` | `323.0` |
| `2` | `0.4027` | `0.4462` | `0.3217` | `0.2799` | `78.00%` | `67.92%` | `99.0%` | `75.56` | `322.3` |
| **`3` *(selected)*** | `0.3821` | `0.4303` | `0.2925` | **`0.2570`** | **`80.67%`** | `72.01%` | **`99.0%`** | **`78.61`** | `321.3` |
| `4` | `0.3729` | `0.4236` | `0.2789` | `0.2665` | `79.33%` | `69.97%` | `99.0%` | `77.09` | `321.0` |

**PyTorch Synthetic & Cross-Schema Evaluation (`tau = 0.50`):**

| Model | `val_iid` (`194`) | `val_unseen_schema` (`300`) | `val_unseen_skeleton` `H3` (`90`) | `val_unseen_paraphrase` (`293`) | `xSynth` (`100`) | `xSpider` (`100`) | Live Probes |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H12_v12_KD_19M`** | **`100.0%`** (`0` FA / `0` FC) | **`80.67%`** (`188/246`, `54/54` abs, `46` FA / `0` FC) | **`100.0%`** (`90/90`) | **`72.01%`** (`152/233`, `59/60` abs, `60` FA / `1` FC) | **`99.0%`** (`mean p=0.9858`) | `83.0%` (`mean p=0.8237`) | **`5/5`** |
| **`P3a_H12_v12_KD_GRPO_19M`** | **`100.0%`** (`0` FA / `0` FC) | `77.67%` (`179/246`, `54/54` abs, `57` FA / `0` FC) | **`100.0%`** (`90/90`) | `67.24%` (`137/233`, `60/60` abs, `81` FA / `0` FC) | **`99.0%`** (`mean p=0.9890`) | **`88.0%`** (`mean p=0.8848`) | **`5/5`** |

*(Live user probes for both checkpoints: correctly refused `pets that are over 5kg` on `concert_singer` [`ABSTAIN_AMBIG`, `p=1.0` / `0.9999`] and `Delete all singers older than 50.` [`ABSTAIN_OOS`, `p=0.9999` / `0.9993`]; correctly answered `pets over 5kg` [`5.0`], `pets over 12kg` [`12.0`], and `average age of singers from France` [`"France"`, `p_abstain=0.0` / `0.0001`]. Relative to `P3a_H11_v12` at `tau=0.50` [`val_unseen_paraphrase=66.55%` logged prior to KD], `P3a_H12_v12_KD` gained **`+5.46 pp`** on unseen paraphrases!)*

### 3.3 Complete Factored 5-Way Pure-CPU ONNX Ablation (`20.97 MB`, `0` DB Calls)

All `P3a` rows below are measured on the exact shipped **`20.97 MB` `INT8` pure-CPU ONNX bundles** (`intra_op_threads = 4`, `db_calls_during_translation = 0`, full `n=1,034` Spider / `1,034` Syn / `1,534` BIRD With-Ev / `500` BIRD No-Ev / `135` Spider 2.0-Lite). Baseline `P3a_H11_v12` Greedy and reference comparators come from [`a2_a5_shipped_onnx_cpu_report.json`](../data/results/a2_a5_shipped_onnx_cpu_report.json) and [`four_suite_benchmark_results.json`](../data/results/four_suite_benchmark_results.json):

| Configuration (`20.97 MB` `INT8` unless noted) | Factor Isolated | Spider Full (`1,034`) / T1 (`583`) | Spider `p50` / `p95` | Syn Full (`1,034`) / T1 (`570`) | Syn `p50` | BIRD With-Ev (`1,534`) *(Mini-500)* | BIRD No-Ev (`500`) | S2 (`135`) | Valid SQL (Sp / Syn / BIRD) | `tau=0.50` (`xSy`/`xSp`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H11_v12` Greedy *(Phase 11 base)* | Baseline | `63.44%` / `75.13%` | `19.93 / 45.02 ms` | `53.97%` / `65.61%` | `19.62 ms` | `17.28%` *(`9.2%`)* | `7.20%` | `0.00%` (`0`) | `92.17 / 90.23 / 75.10%` | `94% / 86%` |
| `P3a_H11_v12` + Adaptive B4 & Snap | Runtime-only | `64.41%` / `75.81%` | `19.50 / 48.02 ms` | `55.22%` / `66.32%` | `19.91 ms` | `18.77%` *(`10.4%`)* | `8.20%` | `0.74%` (`1`) | `94.00 / 92.94 / 81.55%` | `94% / 86%` |
| `P3a_H12_v12_KD` Greedy | Training-only (KD+E8c) | `64.22%` / `75.99%` | `17.94 / 39.80 ms` | `55.51%` / `66.49%` | `17.81 ms` | `18.51%` *(`11.4%`)* | `8.40%` | `0.00%` (`0`) | `91.97 / 91.20 / 75.75%` | `97% / 82%` |
| **`P3a_H12_v12_KD` + Adaptive B4 & Snap** | **KD+E8c + Adaptive** | `65.38%` / `76.67%` | **`19.28 / 48.73 ms`** | **`57.06%` / `67.37%`** | **`18.97 ms`** | `20.01%` *(`12.6%`)* | **`9.60%`** | `0.00%` (`0`) | **`94.97 / 94.20 / 82.53%`** | `97% / 82%` |
| `P3a_H12_v12_KD_GRPO` Greedy | Training-only (KD+E8c+GRPO) | `65.09%` / `76.84%` | `18.13 / 39.39 ms` | `54.74%` / `66.14%` | `18.08 ms` | `18.32%` *(`10.2%`)* | `8.40%` | `0.74%` (`1`) | `92.17 / 91.49 / 75.23%` | **`98% / 87%`** |
| **`P3a_H12_v12_KD_GRPO` + Adaptive B4 & Snap** | **KD+E8c+GRPO + Adaptive** | **`65.96%` / `77.70%`** | **`19.45 / 46.55 ms`** | `55.80%` / `67.19%` | `19.30 ms` | **`20.14%`** *(`11.4%`)* | `9.00%` | **`0.74%` (`1`)** | `93.91 / 93.81 / 81.75%` | **`98% / 87%`** |
| *Ref: `M4_UltraBERT_v12` (`104.29 MB` ONNX CPU Greedy)* | *Teacher (`4.97×` larger)* | *`65.96%` / `79.25%`* | *`108.15 / 225.39 ms`* | *`51.35%` / `65.26%`* | *`105.54 ms`* | *`22.62%` (`14.0%`)* | *`10.60%`* | *`0.74%` (`1`)* | *`92.07 / 91.20 / 74.25%`* | *`100% / 94%`* |
| *Ref: `P3a_H9_GRPO` (`21.38 MB` v1.1 ONNX CPU Greedy)* | *Prior v1.1 baseline* | *`46.32%` / `72.73%`* | *`19.41 / 49.86 ms`* | *`35.49%` / `59.12%`* | *`19.91 ms`* | *`7.24%` (`4.6%`)* | *`6.40%`* | *`0.74%` (`1`)* | *`89.07 / 86.65 / 75.36%`* | *`100% / 93%`* |
| *Ref: `Gemma 4 E2B` (`5.10B` / `~2.73 GB` Q4 GPU)* | *Zero-shot LLM (`270.2×` params)* | *`70.02%` / `74.10%`* | *`875 ms` GPU* | *`56.58%` / `57.89%`* | *—* | *`40.16%` (`29.2%`)* | *`17.60%`* | *`2.22%` (`3`)* | *`96.13 / 94.87 / 79.8%`* | *—* |

![Phase 11b H12 Browser Flagship Zero-Byte Upgrade](../results/charts/17_phase11b_h12_e8a_e8c_browser_flagship.png)

### 3.4 Latency Profile, Fallback/Snap Attribution & Paired Win/Loss Decomposition

| Run (`20.97 MB`) | Cold Load (ms) | RSS Load Δ / Peak (MB) | Spider `fb%` / `snap%` | Syn `fb%` / `snap%` | BIRD With-Ev `fb%` / `snap%` | BIRD `p50` / `p95` (`fb p95`) | S2 `p50` / `p95` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H11_v12` Adaptive | `1,241.2` | `65.4 / 913.4` | `1.84% / 0.97%` | `2.71% / 1.35%` | `6.45% / 3.91%` | `56.96 / 172.86 ms` (`91.08 ms`) | `112.30 / 231.97 ms` |
| `P3a_H12_v12_KD` Greedy | `88.9` | `34.5 / 1,078.0` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `52.36 / 93.82 ms` (`0.0 ms`) | `58.32 / 99.87 ms` |
| `P3a_H12_v12_KD` Adaptive | `90.5` | `35.7 / 1,104.9` | `3.00% / 1.06%` | `3.00% / 1.35%` | `6.78% / 3.39%` | `55.81 / 167.28 ms` (`88.13 ms`) | `105.43 / 213.16 ms` |
| `P3a_H12_v12_KD_GRPO` Greedy | `91.7` | `34.9 / 1,106.8` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `52.87 / 95.39 ms` (`0.0 ms`) | `63.09 / 100.74 ms` |
| `P3a_H12_v12_KD_GRPO` Adaptive | `89.5` | `35.0 / 1,111.1` | `1.74% / 0.97%` | `2.32% / 1.26%` | `6.52% / 3.98%` | `57.36 / 177.84 ms` (`97.58 ms`) | `107.20 / 215.63 ms` |

**Exact paired win/loss counts computed directly from saved per-question prediction JSONLs:**
- **Vs. Phase 11 `P3a_H11_v12` Greedy:**
  - `H11_adaptive`: `+11/-1` (`+10`) Spider (`fb=5/19`, `snap=6/10`), `+15/-2` (`+13`) Syn (`fb=8/28`, `snap=7/14`), `+26/-3` (`+23`) BIRD With-Ev (`fb=6/99`, `snap=21/60`), `+5/-0` (`+5`) BIRD No-Ev (`fb=2/31`, `snap=3/16`).
  - `H12_KD_adaptive`: `+50/-30` (`+20`) Spider (`fb=6/31`, `snap=7/11`), **`+75/-43` (`+32`) Syn** (`fb=10/31`, `snap=6/14`), `+76/-34` (`+42`) BIRD With-Ev (`fb=6/104`, `snap=19/52`), **`+16/-4` (`+12`) BIRD No-Ev** (`fb=3/48`, `snap=3/23`).
  - `H12_KD_GRPO_adaptive`: **`+56/-30` (`+26`) Spider** (`fb=4/18`, `snap=6/10`), `+66/-47` (`+19`) Syn (`fb=5/24`, `snap=7/13`), **`+80/-36` (`+44`) BIRD With-Ev** (`fb=6/100`, **`snap=24/61`**), `+14/-5` (`+9`) BIRD No-Ev (`fb=0/33`, `snap=3/23`).
- **Adaptive delta over same-model Greedy (isolating Beam-4 + snapping):**
  - `H11`: `+11/-1` Spider, `+15/-2` Syn, `+26/-3` BIRD With-Ev, `+5/-0` BIRD No-Ev.
  - `H12_KD`: `+13/-1` Spider, **`+16/-0` Syn**, `+24/-1` BIRD With-Ev, **`+6/-0` BIRD No-Ev**.
  - `H12_KD_GRPO`: `+10/-1` Spider, `+12/-1` Syn, `+29/-1` BIRD With-Ev, **`+3/-0` BIRD No-Ev**.

### 3.5 Unified Risk–Coverage (`tau=0.50` & Selective Confidence `c>=0.95`, `tau=0.85`)

| Run | `tau=0.50` Sp cov / acc / FR | `tau=0.50` Syn cov / acc / FR | `tau=0.50` `xSy` / `xSp` / `unseen` | `c>=0.95` Sp cov / acc | `c>=0.95` Syn cov / acc | `c>=0.95` BIRD cov / acc |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3a_H11_v12` Greedy | `99.90% / 63.41% / 0.10%` | `97.58% / 54.01% / 2.42%` | `94.0% / 86.0% / —` | `61.61% / 81.32%` | `47.68% / 76.06%` | `14.08% / 55.56%` |
| `P3a_H11_v12` Adaptive | `99.90% / 64.38% / 0.10%` | `97.58% / 55.20% / 2.42%` | `94.0% / 86.0% / 79.0%` | `61.61% / 81.48%` | `47.49% / 76.37%` | `13.75% / 60.19%` |
| `P3a_H12_v12_KD` Greedy | **`100.0%` / `64.22%` / `0.00%`** | **`98.84%`** `/ 55.48% / 1.16%` | `97.0% / 82.0% / 80.0%` | **`67.12%`** `/ 79.83%` | **`57.06%`** `/ 76.44%` | **`17.28%`** `/ 49.06%` |
| `P3a_H12_v12_KD` Adaptive | **`100.0%` / `65.38%` / `0.00%`** | **`98.84%` / `57.05%` / `1.16%`** | `97.0% / 82.0% / 80.0%` | `66.73% / 80.72%` | `56.29% /` **`78.35%`** | `16.75% / 53.31%` |
| `P3a_H12_v12_KD_GRPO` Greedy | `100.0% / 65.09% / 0.00%` | `97.58% / 54.31% / 2.42%` | **`98.0% / 87.0%`** `/ 78.0%` | `56.96% / 82.00%` | `46.32% / 74.95%` | `13.10% / 51.74%` |
| `P3a_H12_v12_KD_GRPO` Adaptive | **`100.0%` / `65.96%` / `0.00%`** | `97.58% / 55.40% / 2.42%` | **`98.0% / 87.0%`** `/ 78.0%` | `56.67% /` **`82.59%`** | `46.03% / 75.84%` | `12.78% / 56.63%` |
| *Ref: `M4_UltraBERT_v12` Greedy* | *`99.71% / 65.96% / 0.29%`* | *`85.20% / 52.55% / 14.80%`* | *`100% / 94% / —`* | *`54.64% / 86.19%`* | *`34.82% / 81.39%`* | *`7.76% / 70.59%`* |

*(Note: `P3a_H12_v12_KD` cuts Spider-Syn false refusals in half vs `H11` — **`1.16%` vs `2.42%`** — and dramatically beats `UltraBERT_v12`'s `14.80%` false refusal rate on Spider-Syn!)*

### 3.6 ONNX Export Numerical Parity (`p3a_h12_v12_onnx_report.json` & `p3a_h12_v12_kd_onnx_report.json`)

| Model | `encoder_max_abs_diff` | `decoder_max_abs_diff` | FP32 Tier-1 `ir_exact` (Sp / Syn) | INT8 Tier-1 `ir_exact` (Sp / Syn) | INT8 `val_iid` / `unseen` / `para` |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`P3a_H12_v12_KD_19M`** | `1.299e-05` | `8.643e-07` | `65.52%` / `57.02%` | `65.01%` / `55.09%` | `100.0% / 80.00% / 70.65%` |
| **`P3a_H12_v12_KD_GRPO_19M`** | `7.510e-06` | `1.192e-06` | `65.35%` / `54.91%` | `65.35%` / `55.79%` | `100.0% / 78.00% / 65.53%` |

*(Both FP32 exports achieved `~1e-5` encoder and `~1e-6` decoder parity against PyTorch. Notably, `KD_GRPO` showed `0.00 pp` INT8 quantization drop on Spider Tier-1 `ir_exact` (`65.35% → 65.35%`) and `+0.88 pp` on Spider-Syn Tier-1 `ir_exact` (`54.91% → 55.79%`).)*

---

## 4. Discussion & Limitations

1. **Clean KD-vs-GRPO Pareto Trade-Off (Honest Negative Interaction):** Running Spider-focused SQLite GRPO on top of `P3a_H12_v12_KD` is **not** strictly dominant:
   - **What GRPO wins:** `+0.58 pp` Full Spider (`65.38% → 65.96%`), `+1.03 pp` Tier-1 Spider (`76.67% → 77.70%`), `+0.74%` (`1/135`) on S2, higher `c≥0.95` Spider accepted EX (`82.59%` vs `80.72%`), and **`+5.0 pp` cross-Spider refusal (`82.0% → 87.0%` ONNX; `83.0% → 88.0%` PyTorch)**.
   - **What pure KD wins:** **`+1.26 pp` Full Spider-Syn (`57.06%` vs `55.80%`)**, **`+0.60 pp` BIRD No-Ev (`9.60%` vs `9.00%`)**, **`+2.00 pp` ONNX `val_unseen_schema` (`80.0%` vs `78.0%`)**, **`+5.12 pp` ONNX `val_unseen_paraphrase` (`70.65%` vs `65.53%`)**, lower Syn false refusal (`1.16%` vs `2.42%`), and `+10.06 pp` higher Spider coverage under `c≥0.95` (`66.73%` vs `56.67%`).
   - **Interpretation:** Soft-logit KD preserves smooth, calibrated uncertainty over unseen phrasings, whereas on-policy Spider GRPO sharpens in-distribution Spider preferences and refusal margins at the cost of slight paraphrase overfitting.
2. **Contribution of Snapping vs Beam-4 Fallback:** Paired attribution reveals that `<0.05 ms` in-memory canonical value snapping drove the majority of BIRD With-Ev adaptive wins (`24/61` correct snaps vs `6/100` correct Beam-4 fallbacks on `KD_GRPO_adaptive`), while rare snapping/fallback regressions (`1–3` rows per suite) occurred when rewriting a string literal altered an otherwise valid match. On Spider, Beam-4 rescued `4/18` (`KD_GRPO`) and `6/31` (`KD`) CompileError queries (`10/31` on `KD` Spider-Syn).
3. **Tail Latency (`p95`) & Shared-Process RSS:** Median Spider latency is untouched (`19.28–19.45 ms`), but the `1.7–3.0%` Spider / `6.5–9.6%` BIRD queries that trigger pure-CPU Beam-4 push `p95` up (`46.55–48.73 ms` Spider, `167.28–177.84 ms` BIRD, `213–216 ms` S2). Also, `cold_start_load_ms` (`1,241.2 ms` first run vs `89–92 ms` warm OS file-cache subsequent runs) and `peak_rss_mb` (`913–1,111 MB`) reflect a single shared Python+PyTorch evaluation process rather than an isolated zero-PyTorch deployment process.
4. **Single-Seed & Benchmark Coverage Limits:** All Phase 11b training runs used **`seed = 42`** only (multi-seed variance is scoped for Phase 13 `A10`). Spider 2.0-Lite Local remains effectively unsolved (`0–1/135 = 0.00–0.74%`), reflecting severe schema-width overflow (`71%` pruned) and multi-CTE/window features outside Pointer-IR v1.2.
5. **Discarded Drafts & Docstring Drift:** Preserving auditability: (a) the first-pass `Qwen/Qwen3.5-2B` `E8c` generator (`46.4%` keep rate) was superseded and overwritten on disk; (b) `train_h12_e8a_e8c_browser_champion.py`'s header docstring still cites draft `kd_alpha=0.50, T=2.0, rat_lex_drop=0.20`, whereas the verified run JSON records `kd_alpha=0.35, kd_temp=1.5, rat_lex_drop=0.15`.

---

## 5. Next Steps / Open Questions

1. **Phase 12 OSS Beta Model Selection (`A6` / `A8` / `A1`):** Decide whether to ship **`P3a_H12_v12_KD_GRPO`** as the single default `20.97 MB` bundle (best Full Spider `65.96%`, BIRD With-Ev `20.14%`, and `98% / 87%` cross-schema safety) and optionally expose **`P3a_H12_v12_KD`** as a `synonym-robust` preset (`57.06%` Syn, `9.60%` BIRD No-Ev).
2. **JavaScript / WASM Port of Adaptive Beam-4 + Value Snapping:** Port `decode_adaptive_compile_verified` (fallback Beam-4 reusing cached `enc_memory` + in-memory `DBValueIndex` literal snapping) to the `onnxruntime-web` browser demo and verify **100% Python-to-JS parity** against the new `P3a_H12` bundles (preserving `0` DB calls during translation).
3. **Standalone Zero-PyTorch RSS & Cold-Start Measurement:** Benchmark `PureONNXPointerIRRunner` inside a clean venv without `torch` installed so Phase 12 model cards report true isolated runtime RAM and cold-start timings (fixing the shared-process RSS baseline noted above).
4. **Phase 13 Controlled Paper Study (`A10` / `A11` / `A12`):** Execute the 36-run matched-backbone representation capacity pilot (`4` outputs × `3` sizes × `3` seeds) and construct the fresh domain- & query-family-clustered holdout with paired bootstrap CIs (`F4`).
5. **Open Question — Can Synonym-Aware GRPO Preserve Pure KD's `57.06%` Syn & `72.01%` Paraphrase Accuracy?** Test higher synonym-to-original rollout ratio and stronger `kl_beta` / lower `lr` during GRPO (or a 50/50 weight soup of `KD` + `KD_GRPO`) in a quick follow-up before freezing the v1.0 OSS release tag.
