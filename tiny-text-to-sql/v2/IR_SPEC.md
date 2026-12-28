# v1 Supported SQL Subset & Pointer-IR Specification

**Version:** v2.0 (draft spec) · **Date:** 2026-12-26  
**Parent:** [Version 2 overview](README.md) · [Architecture & parameter math](ARCHITECTURES.md)

This document specifies the exact v1 read-only SQLite query subset, the compact **Pointer-IR** target representation, the deterministic compiler rules (including foreign-key join synthesis and implicit `GROUP BY`), and the fairness rules for comparing Pointer-IR against constrained SQL and JSON IR.

---

## 1. v1 Supported SQLite Subset

### Tier 1 (v1 core — target for initial pilot and size ladder)
Single read-only `SELECT` statement over a schema with ≤12 tables and ≤100 columns:
- **Projection (`SELECT`):** column projections, optional `DISTINCT`, and basic aggregates (`COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)`).
- **Tables & joins (`FROM` / `JOIN`):** single table, or multi-table `INNER JOIN` chains along declared primary-key / foreign-key edges.
- **Filters (`WHERE`):** conjunctive (`AND`) typed comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`), `IS NULL`, `IS NOT NULL`, `LIKE` (prefix/suffix/contains patterns), and `IN (v1, v2, ...)` over literal lists.
- **Grouping (`GROUP BY`):** implicit grouping over all non-aggregated projected columns when any aggregate is present alongside bare columns.
- **Ordering (`ORDER BY`):** 1–2 sort keys (projected column, aggregate expression, or valid in-scope column) with `ASC` / `DESC`, plus deterministic tie-breaking in grading or canonicalization.
- **Limit (`LIMIT`):** positive integer literal `k` (with optional `OFFSET` deferred to Tier 2).
- **Parameters:** all literal filter/limit values compiled as bound SQLite parameters (`?`) with explicit types (`INT`, `FLOAT`, `TEXT`, `BOOL`, `DATE`).

### Tier 2 (progressive expansion — explicitly tagged in evaluation)
- Boolean disjunction (`OR`) and parenthesized predicate trees in `WHERE`
- `HAVING` clauses over aggregate expressions
- `LEFT JOIN` (explicitly marked when the English implies preserving unmatched rows, e.g., *"including customers with no orders"*)
- Simple non-correlated subqueries (`IN (SELECT ...)`, scalar `= (SELECT MAX(...))`)
- Arithmetic expressions (`col1 - col2`, `SUM(qty * price)`) and `BETWEEN`

### Explicitly out of scope for v1 (must trigger `ABSTAIN`)
- Write/DDL statements (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `PRAGMA`, multi-statement strings)
- Window functions (`OVER`, `PARTITION BY`), recursive CTEs (`WITH RECURSIVE`), `UNION` / `INTERSECT` / `EXCEPT`
- Correlated subqueries, `CASE WHEN` branching
- Questions requiring values, business definitions, or external facts not present in the English question + schema metadata (e.g., *"active enterprise accounts"* when no `tier` or `status` definition exists in schema)

---

## 2. Schema Indexing & Input Encoding Contract

Every database schema passed to the model is canonicalized into an indexed list of schema items:
- Tables: `@T0, @T1, ..., @T{M-1}` (with table name tokens)
- Columns: `@C0, @C1, ..., @C{N-1}` (each carrying owning table `@Ti`, column name tokens, normalized SQLite type tag ∈ `{INT, REAL, TEXT, BOOL, DATE, BLOB}`, `PK` flag, and optional `FK -> @Cj` edge)

The encoder sees:
```text
[CLS] <question tokens q_0 ... q_{L-1}>
[SEP] @T0 <table_0_name> [COL] @C0 <type> <col_0_name> [COL] @C1 <type> <col_1_name> ...
[SEP] @T1 <table_1_name> ...
```
Special schema-item anchor positions (`@T*` and `@C*`) serve as the **pointer targets** for the decoder.

---

## 3. Pointer-IR Design

### Design principles
1. **Zero identifier spelling:** The decoder never spells table or column names as subwords. Every schema reference is a **pointer action** selected via attention over the encoder's `@T*` / `@C*` anchor vectors.
2. **Zero boilerplate punctuation:** No JSON keys, braces, or SQL keywords like `AS`, `ON`, `FROM`, or `GROUP BY` unless semantically needed.
3. **Zero redundant clauses:** `FROM` / `JOIN ... ON` and `GROUP BY` are synthesized deterministically by the compiler from the referenced columns and FK graph, with an optional `VIA` override slot only when multiple valid FK paths exist.
4. **Span-copying for literals:** Filter values copy contiguous token spans `SPAN(start, end)` from the English question, backed by a tiny closed set of normalized value tokens (small integers, booleans, `NULL`, pattern wrappers) so tiny vocabularies don't bottleneck literal strings.

### Fixed IR Vocabulary (`|V_IR| <= 64`)
Every decoder step chooses from one of three unified action spaces (masked by the grammar state machine so **100% of decoded IR sequences are syntactically valid**):

| Action group | Tokens / Pointer space | Purpose |
| --- | --- | --- |
| **Control & status** | `<BOS>`, `<EOS>`, `<ABSTAIN_OOS>`, `<ABSTAIN_AMBIG>`, `<SEP>` | Start, stop, explicit out-of-scope or ambiguous abstention |
| **Clause headers** | `SELECT`, `SELECT_DISTINCT`, `WHERE`, `ORDER`, `LIMIT`, `VIA` | Canonical section markers (always emitted in fixed order) |
| **Aggregators** | `NONE`, `COUNT_ALL`, `COUNT`, `COUNT_DISTINCT`, `SUM`, `AVG`, `MIN`, `MAX` | Applied to a column pointer (or standalone `COUNT_ALL`) |
| **Operators** | `EQ`, `NEQ`, `LT`, `LTE`, `GT`, `GTE`, `LIKE_CONTAINS`, `LIKE_PREFIX`, `LIKE_SUFFIX`, `IS_NULL`, `IS_NOT_NULL`, `IN_LIST` | Filter comparison operators (Tier 1 conjunctions are implicit `AND`) |
| **Sort directions** | `ASC`, `DESC` | Ordering direction |
| **Literal modes** | `LIT_SPAN`, `LIT_NUM_0..10`, `LIT_TRUE`, `LIT_FALSE`, `LIT_END` | Copy span `(q_start, q_end)` from question or emit common implicit constant |
| **Dynamic pointers** | `PTR_TABLE(@T0..@T{M-1})`, `PTR_COL(@C0..@C{N-1})`, `PTR_SELECT_IDX(0..K-1)` | Attention-selected schema item or reference to an earlier projection item (e.g., for `ORDER BY` an aggregate) |

### Formal EBNF of Pointer-IR (Tier 1)
```ebnf
Program      ::= <BOS> ( Query | Abstain ) <EOS>
Abstain      ::= <ABSTAIN_OOS> | <ABSTAIN_AMBIG>

Query        ::= SelectClause [ ViaClause ] [ WhereClause ] [ OrderClause ] [ LimitClause ]

SelectClause ::= ( SELECT | SELECT_DISTINCT ) SelectItem+
SelectItem   ::= COUNT_ALL
               | AggOp PTR_COL
AggOp        ::= NONE | COUNT | COUNT_DISTINCT | SUM | AVG | MIN | MAX

ViaClause    ::= VIA PTR_TABLE+                     (* optional: emitted only to disambiguate multiple FK paths *)

WhereClause  ::= WHERE Predicate+                   (* implicit AND in Tier 1 *)
Predicate    ::= PTR_COL UnaryOp
               | PTR_COL BinaryOp Literal
               | PTR_COL IN_LIST Literal+ LIT_END
UnaryOp      ::= IS_NULL | IS_NOT_NULL
BinaryOp     ::= EQ | NEQ | LT | LTE | GT | GTE
               | LIKE_CONTAINS | LIKE_PREFIX | LIKE_SUFFIX

OrderClause  ::= ORDER OrderItem+
OrderItem    ::= ( PTR_COL | PTR_SELECT_IDX ) ( ASC | DESC )

LimitClause  ::= LIMIT Literal                      (* must resolve to positive integer *)

Literal      ::= LIT_SPAN Q_START Q_END             (* copies question tokens [Q_START..Q_END] *)
               | LIT_NUM_0 | ... | LIT_NUM_10
               | LIT_TRUE | LIT_FALSE
```

*(Note on Tier 2 extension: `OR` / nested predicates add `AND_OPEN` / `OR_OPEN` / `CLOSE`; `HAVING` adds a `HAVING` header using `AggOp PTR_COL` predicates; `LEFT JOIN` adds `LEFT_VIA PTR_TABLE`.)*

---

## 4. Worked Examples

### Example 1 — Aggregation, implicit `GROUP BY`, `ORDER BY`, `LIMIT`
- **Schema:**
  - `@T0`: `orders` (`@C0: id INT PK`, `@C1: customer_id INT FK->@C4`, `@C2: created_at DATE`, `@C3: total REAL`)
  - `@T1`: `customers` (`@C4: id INT PK`, `@C5: region TEXT`)
- **Question:** `"Show the three customers with the largest total order amounts."` (tokens: `0:Show 1:the 2:three 3:customers ...`)
- **Pointer-IR (14 tokens total!):**
  ```text
  <BOS>
    SELECT  NONE @C1  SUM @C3
    ORDER   @SEL_1 DESC
    LIMIT   LIT_SPAN(2, 2)
  <EOS>
  ```
- **Deterministic compiler steps:**
  1. Referenced tables: `{@T0}` (only `orders` is touched → single table, no join needed).
  2. Non-aggregated select items: `[@C1]` + aggregated item `SUM(@C3)` → implicit `GROUP BY orders.customer_id`.
  3. `@SEL_1` resolves to the 2nd projection (`SUM(orders.total)`), aliased `agg_1`.
  4. `LIT_SPAN(2, 2)` extracts `"three"` → deterministic number normalizer parses `3` (bound param `?1 = 3`).
  5. Emitted SQLite:
     ```sql
     SELECT orders.customer_id, SUM(orders.total) AS agg_1
     FROM orders
     GROUP BY orders.customer_id
     ORDER BY agg_1 DESC
     LIMIT ?;  -- params: [3]
     ```

### Example 2 — Multi-table query with deterministic FK join synthesis
- **Question:** `"What is the average order total for customers in West?"`
  (tokens: `... 9:West`)
- **Pointer-IR (11 tokens):**
  ```text
  <BOS>
    SELECT  AVG @C3
    WHERE   @C5 EQ LIT_SPAN(9, 9)
  <EOS>
  ```
- **Deterministic compiler steps:**
  1. Referenced columns: `@C3` (`@T0: orders`) and `@C5` (`@T1: customers`).
  2. Shortest FK path connecting `{@T0, @T1}`: unique edge `orders.customer_id = customers.id`.
  3. No bare columns alongside `AVG` → no `GROUP BY`.
  4. Emitted SQLite:
     ```sql
     SELECT AVG(orders.total) AS agg_0
     FROM orders
     INNER JOIN customers ON orders.customer_id = customers.id
     WHERE customers.region = ?;  -- params: ["West"]
     ```

### Example 3 — Ambiguous multi-FK path disambiguation (`VIA`)
- **Schema:** `flights(origin_airport_id FK->airports.id, dest_airport_id FK->airports.id)` or two paths between `users` and `projects` via `owned_projects` vs `member_projects`.
- **Rule:** If the FK graph has >1 shortest simple path (or >1 FK edge between the same table pair), the Pointer-IR supports `VIA @T_bridge` (or edge pointer `@FK_k` when two FKs connect the same two tables directly). If omitted on an ambiguous edge, the compiler flags `AMBIGUOUS_JOIN_PATH` rather than silently guessing.

### Example 4 — Out-of-scope abstention
- **Question:** `"Compute a 7-day rolling average of daily order totals."`
- **Pointer-IR (3 tokens):**
  ```text
  <BOS> <ABSTAIN_OOS> <EOS>
  ```

---

## 5. Deterministic Compiler Specification

The compiler is a pure, stateless Python/Rust module (no learned weights) implementing six strict passes:

1. **Structural & grammar validation:** verify IR conforms to EBNF, valid pointer indices (`0 <= i < M`, `0 <= j < N`), valid span bounds (`0 <= start <= end < L`), and `LIMIT >= 1`.
2. **Type & operator validation:**
   - Reject `SUM`/`AVG` on `TEXT`/`BLOB` columns.
   - Reject `LIKE_*` on non-`TEXT` columns (unless explicit cast policy is enabled and logged).
   - Parse `LIT_SPAN` into typed SQLite bind value according to target column type (integer/float/word-number parsing like `"three" -> 3`, currency/percent stripping like `"$50" -> 50.0`, ISO/basic date normalization, `LIKE` wildcard wrapping `%val%`).
3. **FK-graph join synthesis (Steiner tree on small graphs):**
   - Collect the set of required tables $R$ from all referenced `@C*` (plus any `VIA` tables).
   - If $|R| = 1$: emit single `FROM t`.
   - If $|R| > 1$: compute minimum-edge connected subtree over the undirected FK graph (for $|V| \le 12$, exact minimum Steiner tree takes <0.1 ms).
   - If disconnected (no FK path exists) → compile error `NO_JOIN_PATH`.
   - If multiple distinct minimum-cost subtrees or parallel FK edges exist without disambiguation → compile error `AMBIGUOUS_JOIN_PATH`.
4. **Implicit `GROUP BY` synthesis:**
   - If `SELECT` mixes bare columns (`NONE @C`) and aggregate items, emit `GROUP BY` over all bare projected columns in canonical order.
   - If `ORDER BY` references a non-aggregated column not in `GROUP BY` when aggregation is active → compile error `INVALID_ORDER_BY_AGG`.
5. **Parameterized SQLite emission:**
   - Double-quote all identifiers (`"orders"."customer_id"`) and qualify every column with its table name.
   - Bind all literals via `?` placeholders; never interpolate strings into SQL.
   - Enforce read-only policy: single statement, `SELECT` root only, SQLite opened in `mode=ro` with query timeout and row-count cap.
6. **Decision Gate 1 (Adversarial Compiler Test Suite):**
   - Before any model training begins, the compiler + multi-fixture grader must pass unit/property tests covering: SQL injection strings in `LIT_SPAN`, `NULL` comparison semantics, duplicate rows (`DISTINCT` vs non-`DISTINCT`), tie-breaking under `LIMIT`, empty tables, multi-hop FK joins (2–4 hops), cyclic FK graphs, parallel FK edges, and type mismatches.

---

## 6. Fair Comparison Protocol (IR vs. Constrained SQL vs. JSON IR)

To test **H1-v2** cleanly without confounding model capacity or decoding constraints:
1. **Identical training examples & splits:** Every example `(schema, question)` has a verified gold Pointer-IR, gold JSON IR, and gold canonical SQLite query that all produce identical results across all test fixtures.
2. **Matched grammar constraints:**
   - *Unconstrained SQL:* standard autoregressive decoding (baseline).
   - *CFG-Constrained SQL:* incremental grammar + schema-identifier masking (PICARD / XGrammar-style) so invalid SQL syntax and nonexistent column names are masked out at every token.
   - *Constrained JSON IR:* JSON schema + identifier masking.
   - *Pointer-IR:* EBNF state-machine masking + pointer attention.
3. **Report output token length & decode latency** alongside execution accuracy — Pointer-IR typically requires **3–5× fewer decoding steps** than SQL/JSON, which directly impacts CPU/browser p95 latency.
