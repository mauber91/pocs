# Journal Entry #003 — Incremental EBNF Grammar Mask, Multi-Topology Synthetic v2, and P0 Non-Neural Baseline

| Field | Value |
| --- | --- |
| **Entry ID** | `003` |
| **Date** | `2026-12-26` (run completed `2026-12-27T04:13:47Z`; total wall-clock `43s`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 2 Entry (Constrained Decoding, Anti-Shortcut Data v2 & P0 Floor Baseline) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Passed** — `24/24` tests (`9.055s`), `synthetic_v2` built (`2,549` examples), `P0` evaluated (`val_iid` exec `61.04%`, `val_unseen_paraphrase` exec `9.87%`, `spider_dev_tier1` IR exact `17.50%`, `spider_syn_dev_tier1` IR exact `10.88%`) |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) · [`../../AGENTS.md`](../../AGENTS.md) · [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) · [`../v2/README.md`](../v2/README.md) |
| **Implementation artifacts** | [`../tiny_text_to_sql/grammar_mask.py`](../tiny_text_to_sql/grammar_mask.py) · [`../tiny_text_to_sql/synth_v2.py`](../tiny_text_to_sql/synth_v2.py) · [`../tiny_text_to_sql/baseline_p0.py`](../tiny_text_to_sql/baseline_p0.py) · [`../tiny_text_to_sql/__init__.py`](../tiny_text_to_sql/__init__.py) · [`../scripts/eval_p0_baseline.py`](../scripts/eval_p0_baseline.py) · [`../tests/test_grammar_and_p0.py`](../tests/test_grammar_and_p0.py) |
| **Data & result artifacts** | [`../data/synthetic_v2/manifest.json`](../data/synthetic_v2/manifest.json) · [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json) (prior [`../data/synthetic_v1/manifest.json`](../data/synthetic_v1/manifest.json) preserved untouched) |

---

## Abstract

To establish constrained decoding, fix the fixed-topology / fixed-`@C*` shortcut confounder and `3`-skeleton `val_iid` bottleneck documented in Entry #002, and record a reproducible zero-parameter floor (`P0`) ahead of neural experiments (`P1`–`P3`), we implemented three zero-dependency modules: an incremental EBNF + schema/type state machine (`PointerIRGrammarMask`), a multi-topology slot-permuted dataset factory (`synth_v2.py`, `2,549` verified examples across `4` relational topologies in `data/synthetic_v2/`, seed `20261227`), and a lexical/char-3-gram heuristic baseline (`baseline_p0.py`). The expanded unit test suite passed **`24/24` tests in `9.055s`**, confirming `200/200` valid random grammar-masked rollouts and **`1,153/1,153` (`100%`)** gold recall across real `spider_dev_tier1` (`583`) and `spider_syn_dev_tier1` (`570`) slices. On full `3`-fixture SQLite execution grading (with `test_sealed.jsonl` untouched), `P0` scored **`61.04%`** exec accuracy on `val_iid` (`94/154`), **`46.34%`** on `val_unseen_schema` (`114/246`), **`47.78%`** on `val_unseen_skeleton` (`43/90`), and collapsed to **`9.87%`** on `val_unseen_paraphrase` (`23/233`); on real Spider / Spider-Syn Tier-1 slices (AST/component metrics only, SQLite DBs still absent), `P0` achieved **`17.50%`** vs. **`10.88%`** IR exact match and dropped **`18.12` pp** on table-set match (`66.72%` → `48.60%`), empirically confirming the lexical-grounding bottleneck (`H5`).

---

## 1. Research Context & Hypotheses

This milestone directly resolves two Phase 1 methodological blockers from [`002-synthetic-dataset-factory-and-spider-tier1-coverage.md`](002-synthetic-dataset-factory-and-spider-tier1-coverage.md) and executes the first benchmark row (`P0`) of the v2 pilot plan ([`../v2/README.md`](../v2/README.md)), while preserving Entries #001–#002 and `data/synthetic_v1/` untouched:

- **Eliminating the `synthetic_v1` positional-memorization confounder:** Entry #002 noted that every domain in `synth.py` shared an identical 4-table 3-hop chain (`parent <- mid <- fact <- leaf`) and identical `@C0`..`@C14` column layouts, and that `val_iid` contained only `3` of `10` seen skeletons (`36` examples). `synth_v2.py` supersedes `synthetic_v1` as the training/validation dataset for Phase 2 experiments by introducing `4` relational topologies, table/column permutations, `0–2` random distractor columns per table, expanded volume (`1,366` train vs. `200`), and schema-variant-disjoint `val_iid` coverage across all `10` seen skeletons.
- **Exact grammar + type masking for Pointer-IR:** Before comparing neural decoders (`P1` constrained SQL vs. `P2`/`P3` Pointer-IR), decoders require a sound, complete incremental mask (`PointerIRGrammarMask`) guaranteeing syntactic and column-type legality without rejecting any valid Tier-1 gold sequence.
- **Quantifying lexical grounding via `P0` (`H5` baseline):** Hypothesis **`H5`** ([`../v2/README.md`](../v2/README.md)) predicts that lexical/synonym paraphrase shifts—not syntax—are the primary failure mode for schema-conditioned parsing when pretrained lexical representations are absent. Evaluating a transparent zero-parameter lexical + rule-based baseline (`P0`) on both `synthetic_v2` (including held-out `style_C_synonym`) and real `Spider` vs. `Spider-Syn` Tier-1 slices establishes the exact non-neural floor.

---

## 2. Methodology & Artifacts

### 2.1 Environment & Dependencies
- **OS / Compute:** Windows, CPU-only
- **Runtime:** Python `3.13.13`
- **Database engine:** SQLite `3.50.4` (stdlib `sqlite3`)
- **Dependencies:** Zero external packages (pure Python stdlib + `unittest`)
- **Seeds:** `20261227` (`synthetic_v2` build), `42` (200-rollout grammar soundness test), `99` (smoke split test), `1000 + i * 71` (slot-permutation diversity test)
- **Wall-clock duration:** `43s` total for tests, `synthetic_v2` generation, and full `3`-fixture `P0` SQLite evaluation

### 2.2 Files Created & Modified

| Path | Change | Lines | Role |
| --- | --- | ---: | --- |
| [`../tiny_text_to_sql/grammar_mask.py`](../tiny_text_to_sql/grammar_mask.py) | Created | 518 | `PointerIRGrammarMask` incremental EBNF + schema/type state machine |
| [`../tiny_text_to_sql/synth_v2.py`](../tiny_text_to_sql/synth_v2.py) | Created | 664 | Multi-topology, slot-permuted, distractor-injected `synthetic_v2` factory |
| [`../tiny_text_to_sql/baseline_p0.py`](../tiny_text_to_sql/baseline_p0.py) | Created | 384 | `0`-parameter lexical/stem/char-3-gram linker + rule-based Pointer-IR filler |
| [`../tiny_text_to_sql/__init__.py`](../tiny_text_to_sql/__init__.py) | Modified | 72 | Re-exported `predict_p0`, `PointerIRGrammarMask`, `build_permuted_variant`, `build_synthetic_v2_dataset` (note: `__all__` not yet updated; see Section 4) |
| [`../scripts/eval_p0_baseline.py`](../scripts/eval_p0_baseline.py) | Created | 275 | Builds `data/synthetic_v2/` and evaluates `P0` on non-sealed splits + Spider slices |
| [`../tests/test_grammar_and_p0.py`](../tests/test_grammar_and_p0.py) | Created | 134 | `5` new tests: rollout soundness, type blocking, Spider recall, slot diversity, v2 splits/P0 smoke |
| [`../data/synthetic_v2/`](../data/synthetic_v2/manifest.json) | Generated | — | `6` JSONL splits + `schemas.json` + `fixtures.json` + `manifest.json` (`2,549` examples) |
| [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json) | Generated | 100 | Serialized `P0` validation metrics and latency percentiles |

### 2.3 Incremental Grammar & Type Mask (`grammar_mask.py`)
- Implements `_ParseState` over the full Tier-1 Pointer-IR EBNF (`<BOS>`, `SELECT`/`SELECT_DISTINCT`, `<ABSTAIN_OOS>`/`<ABSTAIN_AMBIG>`, `VIA`, `WHERE`, `ORDER`, `LIMIT`, `<EOS>`).
- Supports factorized autoregressive span decoding (`LIT_SPAN`, `<q_start>`, `<q_end>` with `start <= end < num_question_tokens`) and transparently expands compact `LIT_SPAN(s,e)` tokens when validating serialized gold sequences.
- Default caps: `max_select_items=6`, `max_predicates=6`, `max_order_items=3`, `max_in_list_items=5`.
- Type-constrained rules (`type_constrained=True`):
  - `SUM` / `AVG` restricted to numeric columns; `MIN` / `MAX` restricted to comparable columns.
  - `LIKE_CONTAINS` / `LIKE_PREFIX` / `LIKE_SUFFIX` restricted to `TEXT` columns and require `LIT_SPAN` literal tokens.
  - `LT` / `LTE` / `GT` / `GTE` restricted to comparable columns; `LIMIT` restricted to `LIT_NUM_1..10` or `LIT_SPAN`.
  - When `has_aggregate` is true, `ORDER_ITEM` allows only `@SEL_i` or `bare_select_cols` (preventing illegal ungrouped ordering).
- `validate_sequence` verifies both state-machine completion (`phase == "DONE"`) and canonical `parse_ir` parsing.

### 2.4 Synthetic v2 Multi-Topology Slot-Permuted Factory (`synth_v2.py`)
- Reuses the `16` disjoint domain specifications (`10` `train`, `3` `val_unseen`, `3` `test_unseen`) from `synth.py`, generating `8` schema variants per train domain (`7` train + `1` reserved `val_iid`) and `3` per eval domain, cycling across **`4` relational topologies**:
  - `pair_2`: `mid <- fact` (omits `parent` and `leaf`, so skeletons requiring `p_*`/`l_*` are skipped where absent)
  - `chain_3`: `parent <- mid <- fact`
  - `chain_4`: `parent <- mid <- fact <- leaf`
  - `star_4`: `fact` holds direct FKs to `mid`, `parent` (`<parent>_ref_id`), and `leaf` (`<leaf>_ref_id`)
- Injects **`0–2` random distractor columns per table** sampled from `DISTRACTOR_POOL` (`notes`, `priority_rank`, `audit_tag`, `weight_factor`, `updated_on`, `archived`) and **randomly shuffles both column order within every table and table order within every schema**. Semantic references resolve dynamically via `role_col` (`@C*` indices are never hardcoded).
- `3` SQLite fixtures are rebuilt per variant to match the exact permuted column ordering and topology FK adjustments. In `star_4`, if a base fixture has an empty `leaf` table while `fact` has rows, a single leaf row is injected so `fact`'s FK remains populated.
- **Validation gate at generation time:** Every exported gold example is verified by both `PointerIRGrammarMask.validate_sequence` (`100%`) and execution across all `3` temporary SQLite fixtures (`100%` of executable queries).
- **Split design (`data/synthetic_v2/manifest.json`, seed `20261227`):**

| Split | Total | Exec | Abstain | Base Domains | Schema Variants | Topologies | Skeletons | Styles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | `1,366` | `1,086` | `280` | `10` | `70` | `4` | `10` | `2` (`A`, `B`) |
| `val_iid` | `194` | `154` | `40` | `10` | `10` | `4` | `10` | `2` (`A`, `B`) |
| `val_unseen_schema` | `300` | `246` | `54` | `3` | `9` | `4` | `12` | `3` (`A`, `B`, `C`) |
| `val_unseen_skeleton` | `90` | `90` | `0` | `10` | `30` | `4` | `2` (`S07`, `S10`) | `2` (`A`, `B`) |
| `val_unseen_paraphrase` | `293` | `233` | `60` | `10` | `30` | `4` | `10` | `1` (`C`) |
| `test_sealed` *(untouched)* | `306` | `252` | `54` | `3` | `9` | `4` | `12` | `3` (`A`, `B`, `C`) |
| **Total** | **`2,549`** | **`2,061`** | **`488`** | **`16`** | **`158`** | **`4`** | **`12`** | **`3`** |

*Note:* `val_unseen_skeleton` and `val_unseen_paraphrase` draw from the first `3` non-`val_iid` variants (`v_idx < 3`) of each of the `10` train domains (`30` variants). `test_sealed` base domains are `agriculture`, `conference`, and `sports_league`; `val_unseen_schema` base domains are `aviation`, `banking`, and `saas_billing`.

- **SHA-256 manifest digests (`manifest.json`, seed `20261227`):**
  - `fixtures.json`: `805dc8537e5cdf8b5444023b19fa4830de6fd5008b0fb1a701f8960f7c10b379`
  - `schemas.json`: `fff0d24daf27ed23e96fcbb212d3a8f3e9a0e74418e1f5a40d3d64aa9d2bbe0a`
  - `train.jsonl`: `fea34f7996f737e1da068af6a8a7647b227973a0b78c4aa9d91c97821c61fff1`
  - `val_iid.jsonl`: `6ce23763081d99833a9e14c228a7d6506e82aa869f70c30d3c74ffabffd01c5e`
  - `val_unseen_schema.jsonl`: `ceb3b9cc24ae3039f148397c9e7f9d13c6a8277b0c8e724ca5556cbf99a70e25`
  - `val_unseen_skeleton.jsonl`: `e7f60605a8bc979a42438a19c71cdd2e35bebd3a17a697709649b2be34c5faa7`
  - `val_unseen_paraphrase.jsonl`: `ecf174acbf87e383906588eccb1454afc10b5f07ff3c5825ba3870635bac4f11`
  - `test_sealed.jsonl`: `bfacb77218ced6183e95104ecff69525e19443fb3a253d4afe6193b94d572f04`

### 2.5 P0 Non-Neural Baseline (`baseline_p0.py`)
- **`0` learned parameters.** Uses stopword-filtered stemming, `snake_case`/`camelCase` identifier splitting, exact substring phrase bonuses, and character `3`-gram Jaccard similarity (`score_tables_and_columns`) to score `@T*` and `@C*`.
- Applies deterministic regex/token rules for abstention (`_OOS_PATTERNS`, `_AMBIG_PATTERNS`, enabled only on synthetic splits via `allow_abstain=True`; disabled via `allow_abstain=False` on Spider answerable slices), `DISTINCT`, `LIMIT`, aggregations, `IS [NOT] NULL`, `LIKE_PREFIX`, booleans, ISO dates, numeric comparisons, capitalized text literals, `GROUP BY` cues, `ORDER BY`, and `VIA` (for bare `COUNT(*)`).
- Checks every emitted sequence against `PointerIRGrammarMask.validate_sequence`, falling back to a single bare projection of `ranked_cols[0]` on any heuristic clash.

---

## 3. Verification & Results

### 3.1 Commands Executed
```powershell
python -m unittest discover -s tests -v
python scripts\eval_p0_baseline.py
```

### 3.2 Test Suite Results
- **`python -m unittest discover -s tests -v`:** **`24/24` tests passed in `9.055s` (`OK`)** (19 carried forward from Entries #001–#002 + 5 new tests in `tests/test_grammar_and_p0.py`):
  - `test_soundness_200_random_constrained_rollouts`: `200/200` seeded random rollouts sampled from `PointerIRGrammarMask.allowed_tokens` terminated at `<EOS>`, passed `validate_sequence`, and parsed cleanly via `parse_ir`.
  - `test_type_constraints_block_invalid_agg_and_like`: verified `SUM` masks out all non-numeric columns and `LIKE_CONTAINS` is masked out on `INT` column `@C0` while `EQ`/`GT` remain allowed.
  - `test_100pct_recall_on_real_spider_and_spider_syn_slices`: **`1,153/1,153` (`100.0%`)** recall across ALL `583` `spider_dev_tier1.jsonl` + ALL `570` `spider_syn_dev_tier1.jsonl` real human gold IR sequences.
  - `test_slot_permutation_destroys_fixed_col_shortcut`: verified `f_amt` lands across **`>=6` distinct `@C*` positions** across `16` permuted variants spanning all `4` topologies.
  - `test_synthetic_v2_splits_and_p0_smoke`: verified all `4` topologies in `train`, all `10` seen skeletons in `val_iid` (fixing Entry #002's `3`-skeleton defect), strict base-domain disjointness (`train` / `val_unseen_schema` / `test_sealed`), and mask-valid `P0` outputs.

### 3.3 P0 Baseline — Synthetic v2 Validation (3-Fixture SQLite Execution Accuracy)

`test_sealed.jsonl` was **NOT** opened or evaluated. Source: [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json).

| Split | Total | Overall | Exec Acc | Abstain Acc* | IR Exact | False Abst / Conf | Compile OK | Mask Valid | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_iid` | `194` | `69.07%` | `94/154` (**`61.04%`**) | `40/40` (`100.0%`*) | `110` | `0 / 0` | `100.0%` | `100.0%` | `0.302 / 0.437 ms` |
| `val_unseen_schema` | `300` | `56.00%` | `114/246` (**`46.34%`**) | `54/54` (`100.0%`*) | `139` | `0 / 0` | `100.0%` | `100.0%` | `0.303 / 0.448 ms` |
| `val_unseen_skeleton` | `90` | `47.78%` | `43/90` (**`47.78%`**) | `0/0` (N/A)† | `43` | `0 / 0` | `100.0%` | `100.0%` | `0.359 / 0.461 ms` |
| `val_unseen_paraphrase` | `293` | `28.33%` | `23/233` (**`9.87%`**) | `60/60` (`100.0%`*) | `71` | `0 / 0` | `100.0%` | `100.0%` | `0.284 / 0.403 ms` |

*\*Synthetic `100.0%` abstention is a regex-template artifact (see Section 4.1), NOT a realistic abstention baseline.*  
*†`p0_baseline_results.json` stores `abstain_acc_pct: 0.0` for `val_unseen_skeleton` because `abstain_total == 0` (both held-out skeletons `S07` and `S10` are executable); this is a divide-by-zero default, not an abstention failure.*

### 3.4 P0 Baseline — Real Spider & Spider-Syn Tier-1 Slices (AST / Component Metrics)

Spider `.sqlite` DB files are not local yet, so these are AST/component metrics (not SQLite execution accuracy). `allow_abstain=False`. Source: [`../data/results/p0_baseline_results.json`](../data/results/p0_baseline_results.json).

| Slice | Total | IR Exact | Select Agg | Select Col | Table Set | Compile OK | Mask Valid | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spider_dev_tier1` | `583` | `102` (**`17.50%`**) | `49.74%` | `37.39%` | **`66.72%`** | `98.80%` | `100.0%` | `0.313 / 0.810 ms` |
| `spider_syn_dev_tier1` | `570` | `62` (**`10.88%`**) | `48.77%` | `29.82%` | **`48.60%`** | `96.32%` | `100.0%` | `0.322 / 0.850 ms` |
| *Δ (Spider-Syn − Spider)* | *`-13`* | *`-6.62 pp`* | *`-0.97 pp`* | *`-7.57 pp`* | *`-18.12 pp`* | *`-2.48 pp`* | *`0.00 pp`* | *`+0.009 / +0.040 ms`* |

---

## 4. Discussion & Limitations

1. **CRITICAL — `P0`'s `100.0%` synthetic abstention is a regex-template artifact, NOT calibrated abstention:** In `baseline_p0.py`, `_OOS_PATTERNS` (`rolling|moving average`, leading `delete|drop|update|insert|alter|create`, `recursive`) and `_AMBIG_PATTERNS` (`most profitable`, `high risk`, `sentiment score`, `last fiscal quarter`, `strategic`) directly match the synthetic wording of `S11_abstain_oos` and `S12_abstain_ambig` in `synth_v2.py`. Consequently, the `100.0%` `abstain_acc_pct` (and `0` false-abstentions / `0` false-confident) on `val_iid`, `val_unseen_schema`, and `val_unseen_paraphrase` MUST NOT be cited as a realistic abstention baseline or compared fairly against neural confidence/entropy abstention. Likewise, `IS_NOT_NULL` in `baseline_p0.py` explicitly matches `"non-null"` and `"recorded"`, which align with `S05` phrasing.
2. **Clean empirical confirmation of the lexical-grounding bottleneck (`H5`):** Unlike the abstention regexes, synonym substitution devastates lexical schema linking:
   - On `synthetic_v2`, `P0` executable accuracy drops by **`51.17 pp`** from `val_iid` (`61.04%`) to held-out `style_C_synonym` (`9.87%`). On `val_unseen_paraphrase`, `ir_exact_match` (`71`) comprises `60` regex-matched abstentions plus only `11` executable exact-IR matches (with `12` additional executionally equivalent predictions yielding `23/233` `exec_correct`)—showing that lexical mismatches break query semantics outright.
   - On real human benchmarks, `spider_syn_dev_tier1` drops **`18.12 pp`** on table-set match (`66.72%` → `48.60%`), **`7.57 pp`** on select-column match (`37.39%` → `29.82%`), and **`6.62 pp`** on IR exact match (`17.50%` → `10.88%`) relative to `spider_dev_tier1`, while aggregate detection barely moves (`49.74%` → `48.77%`, `-0.97 pp`) because Spider-Syn primarily substitutes schema-mention nouns/synonyms rather than aggregation words.
3. **Grammar mask validity ≠ FK join-path compilability (`100.0%` mask vs. `98.80%` / `96.32%` compile on Spider):** `PointerIRGrammarMask` enforces syntactic, schema-existence, and column-type constraints, but does **not** track connected components or ambiguous FK paths across tables. Consequently, `P0` produces `100.0%` mask-valid IR on Spider / Spider-Syn, yet `1.20%` (`spider_dev_tier1`, ~7 rows) and `3.68%` (`spider_syn_dev_tier1`, ~21 rows) still fail `compile_ir` (likely `NO_JOIN_PATH` or `AMBIGUOUS_JOIN_PATH` when lexical linking picks disconnected tables). Note that `P0` achieved `100.0%` `compile_ok_pct` on `synthetic_v2` because all `4` synthetic topologies are connected trees with unique FK paths.
4. **Other minor code / methodology caveats noticed during audit:**
   - **No live Spider SQLite execution yet:** Spider/Spider-Syn scores remain AST/component metrics (`exec_checked = 0`); `P0` could produce semantically equivalent queries counted wrong by strict IR exact match (or vice versa on `table_set_match`).
   - **`__all__` drift in `__init__.py`:** `predict_p0`, `PointerIRGrammarMask`, `build_permuted_variant`, `build_synthetic_v2_dataset`, and earlier `synth`/`spider_slice` exports are imported at module level in `tiny_text_to_sql/__init__.py` but missing from `__all__`.
   - **Minor `synth_v2.py` comment / fixture nuance:** Line 147 comment reads `# Inject 1-2 random distractor columns per table`, whereas the code uses `rng.randint(0, 2)` (`0–2` distractors). In `star_4`, an empty `leaf` table in `sparse_edge` gets one synthetic row appended when `fact` is non-empty so the FK stays valid, subtly altering that edge case relative to `chain_4`.
   - **`grammar_mask.py` literal typing nuance:** For `ColumnType.TEXT`, `_allowed_lit_starts` permits `CONST_BOOLS` (`LIT_TRUE`, `LIT_FALSE`); for `ColumnType.DATE`, only `LIT_SPAN` is allowed when `type_constrained=True` (sensible for ISO dates, though implicit rather than explicit).
   - **`abstain_acc_pct: 0.0` reporting quirk:** In `eval_p0_baseline.py`, splits with `abstain_total == 0` (`val_unseen_skeleton`) serialize `abstain_acc_pct` as `0.0` instead of `null`/`N/A`.
   - **Heuristic rule quirks in `baseline_p0.py`:** `has_groupby_cue` matches `\bby\b` broadly and `limit_expr` treats `"which <num>"` as a `LIMIT` trigger; `_STOPWORDS` lists `"at"` twice (harmless).
   - **`synthetic_v2` still uses fixed template phrasing per skeleton/style:** While topology, slot indices, distractors, and literal values are randomized, `train` and `val_iid` share the same wording templates for styles `A` and `B`, making `val_unseen_paraphrase` (`style_C_synonym`) and `spider_syn_dev_tier1` the primary guards against template overfitting.
   - **No neural models installed yet:** Training `P1`–`P3` still requires installing PyTorch (and Hugging Face/tokenizers for `P3`).

---

## 5. Next Steps / Open Questions

1. **Install PyTorch / model stack & run the Phase 2 neural pilot (`P1`, `P2`, `P3`):** Train and compare `P1` (from-scratch enc-dec → CFG-constrained SQL), `P2` (matched backbone → Pointer-IR + `PointerIRGrammarMask`), and `P3` (pretrained encoder hybrid → Pointer-IR) on `synthetic_v2` + `spider_train` (once ingested) and evaluate strictly against `val_unseen_*`, `spider_dev_tier1`, and `spider_syn_dev_tier1` (keeping `test_sealed.jsonl` locked until final selection).
2. **Download Spider SQLite DBs & verify execution accuracy:** Unblocks real execution grading for both `spider_dev_tier1` (`583`) / `spider_syn_dev_tier1` (`570`) gold conversion and `P0`–`P3` predictions.
3. **Add FK-reachability / join-path lookahead to `PointerIRGrammarMask` (optional ablation):** Test whether dynamically restricting column selection to FK-reachable (or `VIA`-disambiguated) tables eliminates the `1.20%` / `3.68%` `compile_ir` rejects observed on multi-table Spider schemas.
4. **Separate realistic abstention benchmarking from `P0` regex rules:** Before evaluating abstention in `P1`–`P3`, add paraphrased/unseen-phrasing OOS & ambiguous prompts (and report risk–coverage curves via confidence/entropy thresholding as planned in [`../v2/README.md`](../v2/README.md)).
5. **Quick hygiene fixes:** Sync `__all__` in `tiny_text_to_sql/__init__.py`, align the `synth_v2.py` distractor comment (`0-2`), and emit `null` instead of `0.0` for `abstain_acc_pct` when `abstain_total == 0` in `eval_p0_baseline.py`.
6. **Resolve Entry #002 open items:** Ingest Spider `train.json` (handling the `11` >12-table schemas) and decide whether Tier-1.1 should add unprojected `ORDER BY <agg>` (`+8.99%` `spider_dev` coverage).
