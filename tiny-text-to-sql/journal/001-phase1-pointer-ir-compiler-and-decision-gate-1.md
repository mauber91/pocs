# Journal Entry #001 — Phase 1 Pointer-IR Deterministic Compiler, Read-Only Grader, and Decision Gate 1

| Field | Value |
| --- | --- |
| **Entry ID** | `001` |
| **Date** | `2026-12-26` (chronicled `2026-12-27T03:01:51Z`) |
| **Project** | `tiny-text-to-sql` |
| **Version / Phase** | v2 / Phase 1 (Infrastructure & Decision Gate 1) |
| **Author** | `Gemini Helium (High)` subagent (`Scientific Journal Chronicler`) |
| **Status** | **Passed** — Decision Gate 1 cleared (`15/15` tests, `0.247s`) |
| **Relevant specs & rules** | [`../../AGENTS.md`](../../AGENTS.md) · [`../README.md`](../README.md) (v1) · [`../EXPERIMENTS.md`](../EXPERIMENTS.md) (v1) · [`../v2/README.md`](../v2/README.md) · [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) · [`../v2/ARCHITECTURES.md`](../v2/ARCHITECTURES.md) |
| **Implementation artifacts** | [`../tiny_text_to_sql/`](../tiny_text_to_sql/) · [`../tests/test_decision_gate_1.py`](../tests/test_decision_gate_1.py) |

---

## Abstract

To establish reproducible, zero-dependency verification infrastructure before any neural model training begins, we authored Version 2 (Episode 2) specifications for a compact schema-indexed Pointer-IR and implemented the complete Phase 1 Python package (`tiny_text_to_sql`) using only the Python standard library and SQLite. The package comprises a canonical `@T*`/`@C*`-indexed schema model, a Tier-1 Pointer-IR EBNF parser/serializer, a 6-pass deterministic compiler with exact minimum-edge Steiner-tree foreign-key join synthesis and implicit `GROUP BY`, and an isolated read-only multi-fixture SQLite sandbox grader. The initial Decision Gate 1 run uncovered two concrete implementation defects (6 errors across 14 tests): premature foreign-key enforcement during arbitrary-order fixture loading and trailing punctuation retention in the question tokenizer; after fixing both defects and adding regression tests for currency/date spans, row-cap truncation rejection, and broken foreign-key rejection, the test suite passed `15/15` tests in `0.247s`.

---

## 1. Research Context & Hypotheses

This entry initiates the auditable scientific log for `tiny-text-to-sql` under the repository-wide automatic journal rule established in [`../../AGENTS.md`](../../AGENTS.md).

- **Preserved Version 1 foundation:** The original research brief ([`../README.md`](../README.md)) and experimental plan ([`../EXPERIMENTS.md`](../EXPERIMENTS.md)) are preserved unchanged to keep the original hypotheses (`H1`–`H4`) and framing auditable. Version 1 posed the central question of finding the smallest specialized model capable of converting English into executable SQL given a database schema, and sketched an illustrative verbose JSON IR.
- **Version 2 (Episode 2) refinements:** Pre-implementation design review documented in [`../v2/README.md`](../v2/README.md), [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md), and [`../v2/ARCHITECTURES.md`](../v2/ARCHITECTURES.md) identified three high-risk failure modes below ~30M parameters and updated the hypothesis set accordingly:
  1. **Verbose JSON IR vs. Pointer-IR (`H1-v2`, refining `H1`):** String-based table/column identifiers and JSON boilerplate force tiny models to spell unseen identifiers and emit structural tokens. Pointer-IR eliminates identifier spelling via dynamic schema pointers (`@T*`, `@C*`), removes redundant clauses via deterministic FK-graph join synthesis and implicit `GROUP BY`, and copies literal values via question spans `LIT_SPAN(start, end)`.
  2. **Embedding budget trap & lexical grounding (`H5`, `H6`):** Standard 32k vocabularies consume >50% of a 5M–15M model before transformer depth is added; factorized embeddings (`V×E + E×H`) are required for the from-scratch ladder (`EncDec-5M`..`300M`), while a separate pretrained-encoder hybrid frontier (`Hybrid-17M`..`44M`) tests lexical grounding on unseen human paraphrases (e.g., Spider-Syn).
  3. **Decision Gate 1 prerequisite:** Per [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) Section 5.6, no neural training may begin until the deterministic compiler and multi-fixture semantic grader pass an adversarial test suite covering SQL injection, `NULL`/`DISTINCT`/tie-breaking semantics, multi-hop and ambiguous FK graphs, type mismatches, and read-only enforcement.

*Note on scope:* No model training, benchmark evaluation, or synthetic/Spider dataset construction was performed in this milestone. Parameter counts for future architectures are derived analytically in [`../v2/ARCHITECTURES.md`](../v2/ARCHITECTURES.md) (no checkpoints instantiated yet).

---

## 2. Methodology & Artifacts

### 2.1 Environment & Dependencies
- **OS:** Windows
- **Runtime:** Python `3.13.13`
- **Database engine:** SQLite `3.50.4` (via Python stdlib `sqlite3`)
- **Test framework:** Python stdlib `unittest`
- **External dependencies:** None (zero third-party packages required for Phase 1)
- **Random seeds / datasets:** None (deterministic unit/adversarial fixtures defined inline in `tests/test_decision_gate_1.py`)

### 2.2 Files Created & Modified

| Path | Role | Size |
| --- | --- | ---: |
| [`../../AGENTS.md`](../../AGENTS.md) | Repository-wide mandatory scientific journal rule | 37 lines |
| [`../v2/README.md`](../v2/README.md) | Episode 2 overview, version lineage log, updated hypotheses (`H1-v2`, `H5`, `H6`), pilot plan | 91 lines |
| [`../v2/IR_SPEC.md`](../v2/IR_SPEC.md) | Tier-1 SQLite subset, Pointer-IR EBNF (`|V_IR| <= 64`), 6-pass compiler spec, fair comparison protocol | 210 lines |
| [`../v2/ARCHITECTURES.md`](../v2/ARCHITECTURES.md) | Exact parameter-accounting math for Families A/B/C and ~30 MB deployment matrix | 107 lines |
| [`../tiny_text_to_sql/__init__.py`](../tiny_text_to_sql/__init__.py) | Public package exports (`__all__`) | 67 lines |
| [`../tiny_text_to_sql/schema.py`](../tiny_text_to_sql/schema.py) | Typed schema representation, v1 envelope validation, SQLite DDL emitter, `quote_ident` | 272 lines |
| [`../tiny_text_to_sql/ir.py`](../tiny_text_to_sql/ir.py) | Pointer-IR AST, EBNF `parse_ir`/`serialize_ir`, `tokenize_question`, typed `normalize_literal` | 500 lines |
| [`../tiny_text_to_sql/compiler.py`](../tiny_text_to_sql/compiler.py) | 6-pass deterministic compiler, exact Steiner-tree FK join synthesizer, `validate_readonly_sql_policy` | 541 lines |
| [`../tiny_text_to_sql/grader.py`](../tiny_text_to_sql/grader.py) | Fixture DB builder, read-only SQLite sandbox executor, tolerance-aware multiset/list comparator, suite grader | 293 lines |
| [`../tests/test_decision_gate_1.py`](../tests/test_decision_gate_1.py) | 15 adversarial tests spanning 4 `unittest.TestCase` classes | 583 lines |
| [`../README.md`](../README.md) | Minimal navigation link added on line 4 (`[Lab journal](journal/README.md)`); v1 body untouched | 83 lines |

### 2.3 Key Design Choices Implemented

1. **Canonical schema indexing & v1 envelope (`schema.py`):**
   - `ColumnType` enum (`INT`, `REAL`, `TEXT`, `BOOL`, `DATE`, `BLOB`) maps to SQLite affinities (`INTEGER`, `REAL`, `TEXT`, `INTEGER`, `TEXT`, `BLOB`) and enforces numeric/comparable predicates.
   - `Schema.__post_init__` enforces the v1 single-stage envelope (`max_tables=12`, `max_columns=100`), rejects duplicate tables/columns and dangling FK endpoints, and assigns contiguous `@T*`, `@C*`, and `@FK*` indices.
   - `quote_ident` double-quotes identifiers, escapes embedded double quotes, and rejects empty or null-byte identifiers.

2. **Pointer-IR EBNF & literal normalization (`ir.py`):**
   - Strict Tier-1 grammar parsing (`<BOS> ... <EOS>`) supporting `SELECT` / `SELECT_DISTINCT`, `COUNT_ALL`, column aggregates (`NONE`, `COUNT`, `COUNT_DISTINCT`, `SUM`, `AVG`, `MIN`, `MAX`), optional `VIA` (`@T<idx>` and `@FK<idx>` for parallel FK edges), implicit-`AND` `WHERE` predicates (`EQ`, `NEQ`, `LT`, `LTE`, `GT`, `GTE`, `LIKE_CONTAINS`, `LIKE_PREFIX`, `LIKE_SUFFIX`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST ... LIT_END`), `ORDER` (`@C<idx>` or `@SEL_<idx>` with `ASC`/`DESC`), `LIMIT`, and abstention (`<ABSTAIN_OOS>`, `<ABSTAIN_AMBIG>`).
   - `SpanLiteral(start, end)` accepts both tokenized (`LIT_SPAN`, `s`, `e`) and compact (`LIT_SPAN(s,e)`) input forms; `ConstLiteral` covers closed integers `0..10` and booleans.
   - `normalize_literal` handles English word-to-number conversion (including simple two-part tens like `"twenty five"` / `"twenty-five"`), currency/percent/comma stripping (`"$50.50"` → `50.5`), ISO dates and 4-digit years (`YYYY` → `YYYY-01-01`), boolean words, and SQL `LIKE` wildcard wrapping.

3. **6-pass deterministic compiler (`compiler.py`):**
   - Passes 1–2 validate pointer bounds, non-empty clauses, `SUM`/`AVG` numeric checks, `MIN`/`MAX`/range comparability checks, `LIKE` on `TEXT` only, literal parsing, and `LIMIT >= 1`.
   - Pass 3 (`_synthesize_join_tree`) computes an exact minimum-edge Steiner tree over the undirected FK graph (excluding self-loops from automatic synthesis). Disconnected terminal sets raise `NO_JOIN_PATH`; multiple minimum-edge trees or cyclic explicit `VIA @FK*` constraints raise `AMBIGUOUS_JOIN_PATH`.
   - Pass 4 synthesizes implicit `GROUP BY` over deduplicated bare projected columns when aggregates coexist with bare projections, and rejects `ORDER BY` on non-grouped columns under aggregation (`INVALID_ORDER_BY_AGG`).
   - Pass 5 emits double-quoted, table-qualified SQLite `SELECT` statements with `?` parameter binding exclusively.
   - Pass 6 (`validate_readonly_sql_policy`) independently enforces a single-statement, leading-`SELECT`, write/DDL keyword-free policy after stripping quoted segments.

4. **Read-only multi-fixture grader (`grader.py`):**
   - Each `DatabaseFixture` is materialized in a fresh temporary SQLite file inside `tempfile.TemporaryDirectory`.
   - Queries run via URI `mode=ro` with `PRAGMA query_only = ON`, a progress-handler deadline (`timeout_ms=500.0`, polled every 1,000 VM steps), and a `fetchmany(max_rows + 1)` truncation guard (`max_rows=1000`).
   - `compare_result_sets` supports ordered list equality (`require_order=True`) and duplicate-preserving multiset equality (`require_order=False`) with `float_tol=1e-6`, `NaN` canonicalization, and `bool`→numeric equivalence matching SQLite affinity.
   - `grade_query_suite` fails if either gold or predicted execution errors, truncates at `max_rows`, or diverges on **any** fixture.

---

## 3. Verification & Results

### 3.1 Command Executed
```powershell
python -m unittest discover -s tests -v
```

### 3.2 Initial Run — Defects Surfaced (Negative Results)
The initial Decision Gate 1 execution (`14` tests) produced **6 errors** caused by **2 real implementation defects** (exact per-test initial traceback was not archived verbatim; root causes are recorded directly from the session verification log):

1. **Defect 1 — Premature FK enforcement during bulk fixture load (`tiny_text_to_sql/grader.py`):**
   - *Symptom:* `sqlite3.IntegrityError` when inserting fixture rows into schemas where a child table (e.g., `orders`) was declared before its parent table (`customers`).
   - *Root cause:* `build_sqlite_fixture_db` enabled `PRAGMA foreign_keys = ON` prior to executing `INSERT` statements in schema table declaration order.
   - *Fix:* Defer FK checks during bulk load (`PRAGMA foreign_keys = OFF;`), then immediately execute `PRAGMA foreign_keys = ON;` followed by `PRAGMA foreign_key_check;`, raising `sqlite3.IntegrityError` if any violation rows are returned.

2. **Defect 2 — Trailing sentence punctuation retained on tokens (`tiny_text_to_sql/ir.py`):**
   - *Symptom:* Tokens at sentence boundaries retained trailing punctuation (e.g., `"SFO."` instead of `"SFO"`), breaking literal lookup/matching in span tests.
   - *Root cause:* `tokenize_question` regex did not cleanly strip trailing sentence punctuation while preserving structured literals.
   - *Fix:* Updated `tokenize_question` regex to:
     ```python
     r"\d{4}-\d{2}-\d{2}|\$?\d+(?:,\d{3})*(?:\.\d+)?%?|[A-Za-z0-9_]+(?:[-/][A-Za-z0-9_]+)*"
     ```
     preserving ISO dates, decimals, currency/percents, and hyphenated/slashed terms while excluding trailing punctuation.

### 3.3 Post-Fix Verification Run (Decision Gate 1 Cleared)
After applying both fixes and adding the 15th test (`test_currency_date_and_row_cap_and_fk_integrity_check`), re-running `python -m unittest discover -s tests -v` returned:

- **Result:** **`15/15` tests passed in `0.247s` (`OK`)**

| Test class | Test method | Verified behavior / edge case |
| --- | --- | --- |
| `TestIRSpecWorkedExamples` | `test_example_1_agg_implicit_groupby_order_limit_word_number` | EBNF round-trip, implicit `GROUP BY`, `@SEL_1` ordering + `@C1 ASC` tie-breaker, word-number `"three"` → `3`, 3/3 fixtures |
| `TestIRSpecWorkedExamples` | `test_example_2_multi_table_fk_join_synthesis` | 2-table FK join synthesis (`orders`–`customers`), `"West"` param binding, 3/3 fixtures |
| `TestIRSpecWorkedExamples` | `test_example_3_parallel_fk_disambiguation` | Rejects ambiguous parallel FKs (`AMBIGUOUS_JOIN_PATH`); resolves via `@FK0`; `"SFO"` extracted after trailing-period strip |
| `TestIRSpecWorkedExamples` | `test_example_4_abstention` | `<ABSTAIN_OOS>` and `<ABSTAIN_AMBIG>` round-trip and compile with `sql=None` |
| `TestJoinSynthesisEdgeCases` | `test_four_table_three_hop_chain` | 4-table / 3-hop Steiner-tree bridging (`regions`–`countries`–`customers`–`orders`) |
| `TestJoinSynthesisEdgeCases` | `test_cyclic_diamond_ambiguous_until_via_disambiguation` | Rejects cyclic diamond ambiguity; resolves cleanly with `VIA @T2` (`owned`) |
| `TestJoinSynthesisEdgeCases` | `test_disconnected_tables_rejected` | Raises `NO_JOIN_PATH` on unlinked tables |
| `TestValidationAndSecurityAdversarial` | `test_sql_injection_in_span_literal_is_safely_bound` | `"West' OR '1'='1; DROP TABLE orders; --"` bound as parameter, returns 0 rows, `orders` retains 5 rows |
| `TestValidationAndSecurityAdversarial` | `test_readonly_policy_blocks_writes_and_multi_statement` | Blocks `DROP`, `DELETE`, `INSERT`, `UPDATE`, `PRAGMA`, and stacked `SELECT`/`DROP` (`POLICY_VIOLATION`) |
| `TestValidationAndSecurityAdversarial` | `test_type_and_agg_validation_rejections` | Rejects `SUM(TEXT)`, `LIKE` on `INT`, non-grouped `ORDER BY`, `LIMIT 0`, out-of-bounds `@C99` |
| `TestValidationAndSecurityAdversarial` | `test_schema_v1_envelope_enforced` | Rejects 13-table schema exceeding `max_tables=12` |
| `TestValidationAndSecurityAdversarial` | `test_malformed_ir_tokens_rejected` | Rejects missing `<BOS>`/`<EOS>`, empty `SELECT`, unclosed `IN_LIST` |
| `TestMultiFixtureSemanticGrading` | `test_catches_coincidental_single_fixture_match` | `>= 75.5` vs `> 75.5` coincidentally passes 1/1 on `boundaries_and_duplicates`, fails suite (`2/3`) |
| `TestMultiFixtureSemanticGrading` | `test_null_distinct_like_and_in_list_semantics` | `IS NULL`, `DISTINCT` multiplicity check, `IN_LIST` + `LIKE_PREFIX` |
| `TestMultiFixtureSemanticGrading` | `test_currency_date_and_row_cap_and_fk_integrity_check` | `"$50.50"` → `50.5`, `"2026-01-05"`, `max_rows=2` truncation rejection, broken-FK rejection via `PRAGMA foreign_key_check` |

*Unverified / not measured yet:* Progress-handler timeout interruption (`timeout_ms`) does not yet have a dedicated test case. No per-query compilation latency microbenchmark was executed (the `<0.1 ms` figure in `IR_SPEC.md` remains a design estimate, not an empirical measurement).

---

## 4. Discussion & Limitations

### 4.1 Code-Level Gaps & Technical Debt Observed
1. **Tokenizer coverage vs. arbitrary span strings:** `tokenize_question` strips punctuation and splits on spaces/quotes, which fixed `"SFO."`, but apostrophes (e.g., `"O'Brien"`), multi-word quoted literals, and SQL-injection payloads containing spaces/quotes are not kept as single tokens. (In `test_sql_injection_in_span_literal_is_safely_bound`, pre-tokenized `question_tokens` were passed directly.)
2. **Steiner-tree scaling on dense cyclic graphs:** `_synthesize_join_tree` enumerates `itertools.combinations(optional_fks, need_opt)`. While exact and negligible on sparse test schemas, a dense 12-table schema with many FK edges could cause combinatorial slowdown without branch-and-bound pruning or memoization.
3. **Unordered multiset comparison complexity:** `compare_result_sets` in `grader.py` uses an $O(n^2)$ pairwise scan (`unmatched.pop(found_idx)`) for unordered bag equality. This is fast at small fixture sizes and `max_rows=1000`, though quantized bucketing would reduce worst-case grading cost on larger result sets. `from collections import Counter` in `grader.py` is currently an unused import.
4. **SQL comment & CTE edge cases in policy gate:** `_strip_quoted_segments` strips single- and double-quoted literals/identifiers, not `--` or `/* ... */` SQL comments; leading-`SELECT` matching still blocks `WITH` CTEs and non-`SELECT` roots, and compiler-generated SQL contains no comments, so this matters only if untrusted raw SQL is passed directly to `execute_readonly_query`.
5. **Minor spec–code drift to keep tracked:**
   - `IR_SPEC.md` Example 3 prose mentions `@FK_k`, while the concrete syntax implemented in `ir.py` is `@FK<idx>` (e.g., `@FK0`). Update the spec grammar note if `@FK<idx>` becomes canonical for the decoder vocabulary.
   - `IR_SPEC.md` Example 1 omits a tie-breaker (`ORDER @SEL_1 DESC`), whereas the test adds `@C1 ASC` for deterministic grading under ties.

### 4.2 Rejected Alternatives & Rationale
- **Keeping `PRAGMA foreign_keys = ON` during row insertion (rejected):** Breaks valid fixtures whenever child tables precede parent tables in schema order or self-referencing FKs exist. Deferring checks until post-load `PRAGMA foreign_key_check` preserves strict referential integrity without restricting schema declaration order.
- **Verbose JSON IR as primary target (deferred to ablation):** Retained only as a planned fair-comparison ablation in `IR_SPEC.md` Section 6 rather than the default Phase 1 compiler IR, to avoid identifier-spelling and structural-token penalties at 5M–30M parameters.
- **Unrestricted single-fixture execution accuracy (rejected):** Directly refuted by `test_catches_coincidental_single_fixture_match`, where `>` vs `>=` agrees on `boundaries_and_duplicates` (`1/1`) yet fails the 3-fixture suite (`2/3`).

### 4.3 Threats to Validity
- All 15 tests use small hand-crafted schemas (2–4 tables) and synthetic fixtures; real-world SQLite quirks (collations, mixed-type column storage, composite FKs, self-joins, and complex human paraphrases) are not yet exercised.
- Passing Decision Gate 1 validates **compiler/grader soundness**, not Pointer-IR **expressiveness coverage** on human benchmarks like Spider or Spider-Syn.

---

## 5. Next Steps / Open Questions

1. **Add missing edge-case tests to Phase 1 hygiene:**
   - Dedicated timeout test verifying `set_progress_handler` interrupts an expensive query (e.g., Cartesian cross-join) and returns `ok=False, error="Query timed out"`.
   - Self-referencing FK fixture test (e.g., `employees.manager_id -> employees.id`) validating both `build_sqlite_fixture_db` and compiler behavior.
   - Resolve minor cleanup: remove unused `Counter` import in `grader.py` and consider documenting `@FK<idx>` explicitly in `v2/IR_SPEC.md` EBNF.
2. **Build the EBNF Grammar State-Machine Mask (Phase 2 prerequisite):**
   - Implement an incremental decoder mask mirroring `parse_ir` so 100% of neural/heuristic decoded sequences are syntactically valid Pointer-IR (required for fair comparison against CFG-constrained SQL).
3. **Measure Tier-1 Pointer-IR coverage on human benchmarks (Decision Gate 2 prep):**
   - Download/inspect Spider dev and Spider-Syn dev and quantify the exact fraction of queries that round-trip cleanly into Tier-1 Pointer-IR with equivalent multi-fixture execution (explicitly flagging Tier-2 and OOS exclusions).
4. **Construct held-out synthetic & pilot evaluation splits + P0 baseline:**
   - Build synthetic splits separating unseen schemas, unseen query skeletons, and paraphrased phrasing.
   - Implement **P0** (non-neural heuristic/embedding schema-linker + rule-based slot filler) and **P1–P3** pilot models (~17M–30M) to directly measure Pointer-IR vs. constrained SQL (`H1-v2`) and pretrained vs. from-scratch lexical grounding (`H5`).
