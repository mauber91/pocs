# Journal Entry #002 — Phase 1 Hygiene Fixes, Synthetic Disjoint Dataset Factory, and Real Spider / Spider-Syn Tier-1 Coverage Analysis

| Field | Value |
| --- | --- |
| **Entry ID** | `002` |
| **Date** | `2026-12-26` (chronicled `2026-12-27T03:31:48Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 1 (Data Factory, Hygiene Closure & Real Benchmark Coverage) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Passed** — `19/19` tests (`4.445s`), `synthetic_v1` built (`592` examples), Spider/Spider-Syn Tier-1 coverage measured (`56.38%` / `55.13%` exact) |
| **Prior entries & rules** | [`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md) · [`../../AGENTS.md`](../../AGENTS.md) · [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) · [`../v2/README.md`](../v2/README.md) |
| **Implementation artifacts** | [`../tiny_text_to_sql/synth.py`](../tiny_text_to_sql/synth.py) · [`../tiny_text_to_sql/spider_slice.py`](../tiny_text_to_sql/spider_slice.py) · [`../tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py) · [`../tiny_text_to_sql/grader.py`](../tiny_text_to_sql/grader.py) · [`../scripts/build_phase1_data.py`](../scripts/build_phase1_data.py) · [`../scripts/fetch_spider_json.py`](../scripts/fetch_spider_json.py) · [`../tests/test_decision_gate_1.py`](../tests/test_decision_gate_1.py) · [`../tests/test_synth_and_spider.py`](../tests/test_synth_and_spider.py) |
| **Data & provenance artifacts** | [`../data/synthetic_v1/manifest.json`](../data/synthetic_v1/manifest.json) · [`../data/raw/spider/PROVENANCE.json`](../data/raw/spider/PROVENANCE.json) · [`../data/spider_v1_slice/coverage_report.json`](../data/spider_v1_slice/coverage_report.json) |

---

## Abstract

Closing the Phase 1 hygiene gaps identified in Entry #001, we hardened the read-only SQL policy gate against `--` and `/* ... */` comments, removed an unused import in `grader.py`, and added regression tests for SQL comment policy, deferred self-referencing foreign-key loading, and progress-handler query timeout enforcement. On top of that zero-dependency standard-library core, we built a reproducible synthetic dataset factory (`data/synthetic_v1/`, seed `20261226`: `16` disjoint 4-table domains × `3` fixtures = `48` SQLite fixtures, `592` verified examples across `6` splits carrying Pointer-IR, JSON-IR, and gold SQL) and a Spider / Spider-Syn AST analyzer (`spider_slice.py`). Across the official `1,034`-example dev sets (without downloading `.sqlite` files yet, so execution verification remains `0`), exact Tier-1 Pointer-IR coverage measured **`583/1,034` (`56.38%`)** on `spider_dev` (`612/1,034`, `59.19%` including `29` unaligned literals) and **`570/1,034` (`55.13%`)** on `spider_syn_dev` (`603/1,034`, `58.32%` including `33` unaligned literals), with `32` Spider-Syn rows explicitly quarantined as `EXCLUDED_REVISION_SQL_DRIFT`. After fixing two defects surfaced in the initial test run, the full test suite passed **`19/19` tests in `4.445s`**.

---

## 1. Research Context & Hypotheses

This milestone operationalizes Phase 1's data and benchmark-slice prerequisites following Decision Gate 1 ([`001-phase1-pointer-ir-compiler-and-decision-gate-1.md`](001-phase1-pointer-ir-compiler-and-decision-gate-1.md)) while preserving all earlier entries and specs unchanged:

- **Closing Entry #001 gaps:** Entry #001 passed `15/15` tests but left three explicit gaps: (a) SQL comment stripping (`--` / `/* ... */`) was absent from `validate_readonly_sql_policy`, (b) self-referencing foreign-key fixture loads and progress-handler timeouts had no automated tests, and (c) `grader.py` retained an unused `Counter` import.
- **Disjoint generalization splits (`H1-v2` readiness):** Before training or comparing Pointer-IR vs. JSON-IR vs. raw SQL, evaluation requires deterministic splits that isolate **unseen schema**, **unseen query skeleton**, and **unseen synonym/paraphrase style**, with a sealed test set and multi-fixture execution verification.
- **Empirical Tier-1 coverage measurement (not assumed):** Because Tier-1 Pointer-IR intentionally omits `HAVING`, `OR`, subqueries, arithmetic, `BETWEEN`/`NOT`, set operations, self-joins, and unprojected `ORDER BY` aggregates, real-world coverage on `Spider` and `Spider-Syn` must be measured and reported alongside accuracy—never hidden inside a curated slice.

*Note on scope:* No neural models were trained, no third-party Python packages were installed, and Spider's `.sqlite` database files were not downloaded during this milestone (`exec_checked = 0` on real Spider slices).

---

## 2. Methodology & Artifacts

### 2.1 Environment & Dependencies
- **OS:** Windows
- **Runtime:** Python `3.13.13`
- **Database engine:** SQLite `3.50.4` (via stdlib `sqlite3`)
- **Test framework:** Python stdlib `unittest`
- **Dependency check:** `datasets`, `torch`, `transformers`, `sqlglot`, `sqlparse`, and `huggingface_hub` are all **NOT_INSTALLED**. The entire Phase 1 pipeline remains zero-dependency Python stdlib.
- **Random seed:** `20261226` (per-domain offsets `seed + idx * 1009`, fixture/example sub-seeds `+17`, `+31`, `+53`, `+7919`).

### 2.2 Files Created & Modified

| Path | Change | Lines | Role |
| --- | --- | ---: | --- |
| [`../tiny_text_to_sql/__init__.py`](../tiny_text_to_sql/__init__.py) | Modified | 69 | Exported `synth` and `spider_slice` public symbols |
| [`../tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py) | Modified | 548 | Updated `_strip_quoted_segments` and `validate_readonly_sql_policy` to strip `--` and `/* ... */` comments before trailing-semicolon and keyword scanning |
| [`../tiny_text_to_sql/grader.py`](../tiny_text_to_sql/grader.py) | Modified | 292 | Removed unused `Counter` import |
| [`../tiny_text_to_sql/synth.py`](../tiny_text_to_sql/synth.py) | Created | 979 | 16-domain catalog, 3-fixture DB generator, 12-skeleton × 3-style generator, JSON-IR converter, disjoint JSONL split builder |
| [`../tiny_text_to_sql/spider_slice.py`](../tiny_text_to_sql/spider_slice.py) | Created | 606 | Spider `tables.json` loader, AST→Tier-1 Pointer-IR converter, Spider-Syn index+SQL drift guard, coverage reporter |
| [`../scripts/build_phase1_data.py`](../scripts/build_phase1_data.py) | Created | 66 | Builds `data/synthetic_v1/` and analyzes `data/raw/spider/` into `data/spider_v1_slice/` |
| [`../scripts/fetch_spider_json.py`](../scripts/fetch_spider_json.py) | Created | 68 | Downloads official Spider & Spider-Syn JSON files with SHA-256 logging in `PROVENANCE.json` |
| [`../tests/test_decision_gate_1.py`](../tests/test_decision_gate_1.py) | Modified | 639 | Added `test_timeout_self_fk_and_sql_comment_policy` (16 tests total in file) |
| [`../tests/test_synth_and_spider.py`](../tests/test_synth_and_spider.py) | Created | 247 | 3 tests covering domain disjointness, split isolation + bit-for-bit SHA-256 reproducibility, and Spider AST classification |

### 2.3 Synthetic Dataset Factory (`synth.py` → `data/synthetic_v1/`)
- **Domain catalog:** `16` disjoint 4-table domains (`10` `train`, `3` `val_unseen`, `3` `test_unseen`) with zero shared `db_id` or table names across buckets. Every domain follows a 4-table 3-hop chain (`parent <- mid <- fact <- leaf`) spanning `INT`, `REAL`, `TEXT`, `BOOL`, and `DATE` columns with nullable attributes.
- **Multi-fixture verification:** `3` seeded `DatabaseFixture` variants per domain (`standard` with NULLs, `ties_dups` with duplicates/ties/exact thresholds, `sparse_edge` with minimal rows and an empty leaf table) = `48` fixture definitions. Every executable synthetic query is compiled and executed against all `3` fixtures in a temporary SQLite DB before export.
- **Skeletons & styles:** `12` skeletons (`S01`–`S10` executable, `S11_abstain_oos`, `S12_abstain_ambig`) × `3` styles (`style_A_formal`, `style_B_conversational`, `style_C_synonym`). Held-out axes: `HELD_OUT_SKELETONS = {"S07_groupby_top_k", "S10_join3_multihop"}` and `HELD_OUT_STYLES = {"style_C_synonym"}`. The `20` train-domain examples intersecting both held-out axes (`10 × 2`) are intentionally dropped to keep validation axes unmixed.
- **Dual representation:** Every row stores `pointer_ir_tokens`, an equivalent v1-style string-identifier `json_ir` (via `query_ir_to_json_ir`), and `gold_sql` + `gold_params`.
- **SHA-256 manifest digests (`manifest.json`, seed `20261226`):**
  - `fixtures.json`: `9a34234b93287b18c301fb961ff27440d54dcc4e8774435eb337a83ac9ea506b`
  - `schemas.json`: `ce9c95c0cae59386f703ed3567354076c4a1895695adc95a6c46d6a84b7ae5c0`
  - `train.jsonl`: `bcc8e84ab9f19a7bfc09cae03c503da910ed8473b0bbd07e87ec55b24d5705ba`
  - `val_iid.jsonl`: `66f550d1c7739687ce3433c2a43d5616cd3b93fe03dafa824f2dd5cfebfa0579`
  - `val_unseen_schema.jsonl`: `657674806f57f45d3cb07a42490cb6f61a3f0247cff64058060ccde58a49dee7`
  - `val_unseen_skeleton.jsonl`: `5dcb3c62ad15b523bcc9f5bdc728bb325a2b81040da795f5bc0e2253dd4f0cd3`
  - `val_unseen_paraphrase.jsonl`: `15f35f9d525ded2bfec698739b54cea4d8372526b62f339f4e3365c659988a56`
  - `test_sealed.jsonl`: `0fc97f27ae58dd377f49a0a47ef97246a45e552802acc2e9de2801859becc376`

### 2.4 Real Spider & Spider-Syn Provenance (`data/raw/spider/PROVENANCE.json`)
All three files are distributed under **CC BY-SA 4.0** (Spider, Yu et al., EMNLP 2018; Spider-Syn, Gan et al., ACL 2021):

| File | Entries | Bytes | SHA-256 | Source URL |
| --- | ---: | ---: | --- | --- |
| `tables.json` | `166` DBs | `810,971` | `61bb20aa401f03164e2d7f3b16509b7b5f79cc9c943ca7bd159046df1159e2ed` | https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json |
| `dev.json` | `1,034` | `3,629,512` | `30d64a3fccde493226df79687aed9e4a1c0129525baf44f29c0573d914d758a4` | https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/dev.json |
| `dev_syn.json` | `1,034` | `364,993` | `c70b19cd000376d46331dce518c2bc5a672950c9bf2ee6ade7de519e373ee38d` | https://raw.githubusercontent.com/ygan/Spider-Syn/main/Spider-Syn/dev.json |

---

## 3. Verification & Results

### 3.1 Commands Executed
```powershell
python -m unittest discover -s tests -v
python scripts\build_phase1_data.py
```

### 3.2 Initial Test Run — Defects Surfaced & Fixed (Negative Results)
The initial `19`-test run produced **`2` errors**:
1. **`compiler.py` semicolon check ordering:** `validate_readonly_sql_policy` checked for semicolons *before* stripping SQL comments, rejecting the valid query `"SELECT /* ok */ orders.id FROM orders; -- trailing"`. Fixed by calling `_strip_quoted_segments` first, stripping at most one trailing semicolon, then rejecting any remaining `;`.
2. **`spider_slice.py` `GROUP BY` vs. `ORDER BY` diagnostic ordering:** The implicit `GROUP BY` compatibility check ran before `ORDER BY` parsing, misclassifying `SELECT Country FROM singer GROUP BY Country ORDER BY count(*) DESC LIMIT 1` as `EXCLUDED_EXPLICIT_GROUPBY` instead of `EXCLUDED_UNPROJECTED_ORDER_AGG`. Fixed by reordering `ORDER BY` validation ahead of the `GROUP BY` check.

Additionally, inspecting real `ygan/Spider-Syn` `dev_syn.json` revealed it omits `sql` ASTs and pairs by index with `taoyds/spider` `dev.json` (`1,034/1,034` exact `db_id` matches), **but `32` entries exhibit Spider revision SQL drift** after whitespace/case/comma/semicolon normalization. Representative examples verified directly from the files:
- Index `16` (`concert_singer`): `dev.json` = `'select max(capacity), average from stadium'` vs. `dev_syn.json` = `'SELECT avg(capacity) ,  max(capacity) FROM stadium'`
- Index `25` (`concert_singer`): `dev.json` `WHERE t1.year > 2013` vs. `dev_syn.json` `WHERE T1.year >= 2014`

We added `EXCLUDED_REVISION_SQL_DRIFT` in `spider_slice.py` so mismatched ASTs are never silently attached to Spider-Syn questions.

### 3.3 Final Test Suite Result
- **`python -m unittest discover -s tests -v`:** **`19/19` tests passed in `4.445s` (`OK`)**, including:
  - `test_timeout_self_fk_and_sql_comment_policy`: blocks `"/* harmless */ DROP TABLE orders;"`, allows `"SELECT /* ok */ orders.id FROM orders; -- trailing"`, loads a child-before-parent self-referencing FK fixture cleanly, and interrupts a 4-way 200-row cross-join (`1.6B` rows) at `timeout_ms=5.0`.
  - `test_domain_catalog_disjointness` and `test_disjoint_splits_reproducibility_and_ir_validity`: verifies zero schema/table/skeleton/style leakage and bit-for-bit identical `manifest.json` SHA-256 hashes across two fresh runs.
  - `test_spider_ast_classification_and_conversion`: verifies supported conversion, `VIA @T0` for `COUNT(*)`, unaligned literal tagging, `HAVING`, unprojected `ORDER BY COUNT(*)`, and >12-table envelope exclusion.

### 3.4 Synthetic v1 Dataset Split Summary (`592` Total Examples)

| Split | Total | Exec | Abstain | Schemas | Skeletons | Styles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `200` | `160` | `40` | `10` | `10` | `2` (`A`, `B`) |
| `val_iid` | `36` | `30` | `6` | `10` | `3` (`S03`: 16, `S09`: 14, `S11`: 6) | `2` (`A`, `B`) |
| `val_unseen_schema` | `108` | `90` | `18` | `3` | `12` | `3` (`A`, `B`, `C`) |
| `val_unseen_skeleton` | `40` | `40` | `0` | `10` | `2` (`S07`, `S10`) | `2` (`A`, `B`) |
| `val_unseen_paraphrase` | `100` | `80` | `20` | `10` | `10` | `1` (`C`) |
| `test_sealed` | `108` | `90` | `18` | `3` | `12` | `3` (`A`, `B`, `C`) |
| **Total** | **`592`** | **`490`** | **`102`** | **`16`** | **`12`** | **`3`** |

### 3.5 Real Spider & Spider-Syn Tier-1 Coverage (`coverage_report.json`)

Output JSONL slices contain `583` lines (`spider_dev_tier1.jsonl`) and `570` lines (`spider_syn_dev_tier1.jsonl`). Because Spider `.sqlite` DB files are not yet downloaded, `exec_checked = 0` and `exec_matched = 0` for both datasets (conversion verified AST compilation and EBNF parsing only).

| Category | `spider_dev` (`1,034`) | `spider_syn_dev` (`1,034`) |
| --- | ---: | ---: |
| **`SUPPORTED_TIER1`** | **`583` (`56.38%`)** | **`570` (`55.13%`)** |
| `SUPPORTED_TIER1_UNALIGNED_LIT` | `29` | `33` |
| *Tier-1 incl. unaligned literals* | *`612` (`59.19%`)* | *`603` (`58.32%`)* |
| `EXCLUDED_UNPROJECTED_ORDER_AGG` | `93` (`8.99%`) | `92` (`8.90%`) |
| `EXCLUDED_TIER2_SUBQUERY` | `83` | `74` |
| `EXCLUDED_OOS_SET_OP` | `76` | `75` |
| `EXCLUDED_TIER2_HAVING` | `71` | `67` |
| `EXCLUDED_TIER2_OR` | `34` | `30` |
| `EXCLUDED_REVISION_SQL_DRIFT` | `0` | `32` |
| `EXCLUDED_COMPILER_REJECT` | `28` | `28` |
| `EXCLUDED_EXPLICIT_GROUPBY` | `25` | `23` |
| `EXCLUDED_TIER2_BETWEEN_OR_NOT` | `6` | `4` |
| `EXCLUDED_SELF_JOIN` | `4` | `4` |
| `EXCLUDED_COL_TO_COL_PRED` | `2` | `2` |
| `EXCLUDED_ENVELOPE` | `0` | `0` |

Exact breakdown of the `28` `EXCLUDED_COMPILER_REJECT` entries on `spider_dev`:
- `[NO_JOIN_PATH]`: **`12`**
- `[TYPE_MISMATCH]`: **`8`**
- `[AMBIGUOUS_JOIN_PATH]`: **`6`**
- `SELECT * without COUNT(*) not supported in Tier-1 Pointer-IR.`: **`2`**

*(Independent verification across all `166` schemas in `tables.json` showed that while all `20` `dev.json` databases fit inside the v1 ≤12-table / ≤100-column envelope, `11` non-dev databases exceed 12 tables: `academic` [15], `assets_maintenance` [14], `baseball_1` [26], `cre_Drama_Workshop_Groups` [18], `cre_Theme_park` [16], `customer_deliveries` [13], `department_store` [14], `formula_1` [13], `hospital_1` [15], `imdb` [16], and `sakila_1` [16].)*

---

## 4. Discussion & Limitations

1. **Identical topology & `@C*` slot layout across all `16` synthetic domains (major threat to validity):** Although `db_id`, table/column names, and value pools are strictly disjoint across train/val/test, every domain in `synth.py` uses the exact same 4-table 3-hop chain (`parent <- mid <- fact <- leaf`) and identical `@C0`..`@C14` column indices and types. A neural model trained solely on `synthetic_v1` could memorize fixed `@C*` positions instead of performing genuine schema-conditioned pointer grounding. Phase 2 synthetic augmentation should randomize table/column counts, column orderings, and FK graph topologies (stars, forks, diamonds, parallel FKs, disconnected distractor tables).
2. **Narrow `val_iid` skeleton coverage (`3` of `10` seen skeletons, `36` rows):** In `generate_examples_for_domain`, only `thresh_amt` (`S03`), `thresh_qty` (`S09`), `cut_date` (`S03` and `S11` `style_B`), and `lim_word` (held-out `S07`) are RNG-sampled; all other seen skeletons use fixed values (`p_cats[0]`, `p_cats[1]`, `m_names[0][:2]`, `l_tags[0]`). Deduplicating against `train_questions` under a fresh seed therefore leaves `val_iid` with only `S03` (`16`), `S09` (`14`), and `S11` (`6`). `val_iid` is currently a sparse literal-perturbation check, not a representative IID slice over all 10 seen skeletons.
3. **No live SQLite execution check on Spider yet (`exec_checked = 0`):** Compiling Spider Tier-1 Pointer-IR without raising `CompileError` proves grammar/schema/type/join validity, not semantic equivalence with Spider's gold SQLite results. In particular, `_map_spider_type` uses column-name heuristics (`id`, `count`, `num`, `year`, `age`, `rank` → `INT`, else `REAL`) for Spider's `"number"` type, and implicit-`GROUP BY` equivalence must be verified executionally.
4. **High single-feature Tier-1 loss from unprojected `ORDER BY` aggregates (`93/1,034`, `8.99%`):** Nearly 9% of `spider_dev` fails Tier-1 solely because SQL orders by an unprojected aggregate (e.g., `ORDER BY COUNT(*) DESC LIMIT 1` without projecting `COUNT(*)`). Adding an optional non-projected `ORDER BY` aggregate production (or deciding explicitly to defer it to Tier 2) is the single highest-leverage coverage lever (+~9% before adding `HAVING` or subqueries).
5. **Minor code-level caveats observed:**
   - `spider_slice.py` sets `via_tables = (from_table_ids[0],)` for bare `COUNT(*)` queries using Spider's raw table index directly; this holds only when no earlier table in `table_names_original` had zero columns and was skipped in `load_spider_tables`.
   - `spider_slice.py` lacks an explicit mapping for Spider `IN` (`op_id=8`) and `IS` (`op_id=10`) inside `WHERE`; currently they fall into `EXCLUDED_TIER2_BETWEEN_OR_NOT` (at most `6` rows on `spider_dev`).
   - `query_ir_to_json_ir` in `synth.py` omits `via_tables`, which is harmless on unique-path 3-hop chains but would lose disambiguation on parallel-FK or diamond schemas.
   - `11` non-dev Spider databases in `tables.json` exceed the v1 12-table envelope, which will matter when ingesting Spider `train.json`.
6. **Dataset scale (`200` train examples):** `synthetic_v1` is a pilot/harness dataset (`200` training examples), sufficient for pipeline debugging and overfit sanity checks, not for training a 5M+ parameter model to generalization.

---

## 5. Next Steps / Open Questions

1. **Download Spider SQLite DBs & run executional verification (`exec_checked = 583`):** Download Spider's `database/` directory (verify provenance/SHA-256) and rerun `scripts/build_phase1_data.py`. Gate: report exact `exec_matched / exec_checked` and inspect every semantic mismatch (e.g., `DISTINCT`, `GROUP BY`, `LIKE`, float/type coercion).
2. **Ingest Spider `train.json` (`~7,000` examples) & resolve the 11 >12-table schemas:** Measure Tier-1 coverage on `spider_train` and decide whether to expand `max_tables` above `12`, prune unused tables in a documented oracle/retriever stage, or explicitly exclude those 11 schemas with reported coverage loss.
3. **Randomize synthetic topology & slot ordering before any model training (`synthetic_v2`):** Generate variable-size schemas with shuffled column orders, distractors, diamond/parallel-FK graphs (exercising `VIA @T*` / `VIA @FK*`), and parameterized literal sampling across *all* 12 skeletons (fixing the `val_iid` `3`-skeleton bottleneck) so `synthetic_v2` prevents positional `@C*` memorization.
4. **Decide on `EXCLUDED_UNPROJECTED_ORDER_AGG` (`+8.99%` coverage):** Run a focused spec decision on whether Tier-1.1 Pointer-IR should allow unprojected `ORDER BY <agg>(@C*)` / `COUNT(*)` (lifting `spider_dev` coverage from `56.38%` toward `~65.38%` before Tier-2) or defer it to Tier 2 alongside `HAVING` (`6.87%`) and subqueries (`8.03%`).
5. **Investigate Spider-Syn `32` drifted SQL rows and `28` compiler rejects:** Decide whether to re-parse drifted `dev_syn.json` SQL strings directly or keep them quarantined, and inspect the `12` `[NO_JOIN_PATH]` + `8` `[TYPE_MISMATCH]` rejects to separate real Spider schema annotation bugs from overly strict compiler rules (e.g., heuristic `_map_spider_type`).
6. **Environment decision for Phase 2 training:** Install PyTorch (and decide tokenizer/pretrained-encoder stack for Family C) once Step 1 and Step 3 close, before benchmarking `Pointer-IR` vs. `JSON-IR` vs. raw SQL baselines.
