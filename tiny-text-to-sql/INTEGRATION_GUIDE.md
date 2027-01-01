# Developer Integration & Deployment Guide

> **Audience:** Developers, researchers, and teams integrating `tiny-text-to-sql` (`P3a_H9_GRPO` `21.4 MB` Browser/Edge or `M4_UltraBERT_150M_GRPO` `103.5 MB W4A32+Emb4` Desktop/Server) against real SQL databases of arbitrary schemas and sizes.

---

## 1. How the Model Uses Your Schema (Zero Training Required)

`tiny-text-to-sql` is **schema-conditioned at inference time**. The model weights do **not** memorize your table or column names. Instead, on every query you pass:

1. The **English question** (`question_tokens`)
2. A **`Schema` description** (tables, columns, types, primary keys, foreign keys)
3. *(Optional, recommended)* A **Value Grounding index** (`DBValueIndex`) of distinct low-cardinality cell values from your database

The encoder reads `[CLS] question [SEP] table_0 col_0 col_1 ... [SEP] table_1 ...` along with a 18-relation RAT-SQL schema/value graph, and the grammar-masked decoder emits **schema-relative pointers** (`@T0`, `@C4`, `@FK1`) that are deterministically compiled into safe, parameterized, read-only SQLite SQL (`SELECT ... WHERE ... = ?;`).

Because pointers are resolved dynamically per request, **one single frozen model serves 1, 10, or 1,000 different databases with zero retraining**, and survives schema migrations (`ALTER TABLE ADD COLUMN`) automatically.

---

## 2. Passing Schemas Dynamically at Inference Time

There are two ways to supply a schema: **Option A (static schema JSON / DDL file)** or **Option B (live database introspection)**.

### Option A: From a Schema JSON File (Static or CI-Generated)

Define your schema in JSON (or build `Schema` directly in Python using [`tiny_text_to_sql/schema.py`](tiny_text_to_sql/schema.py)):

```json
{
  "db_id": "billing",
  "tables": [
    {
      "name": "customers",
      "columns": [
        {"name": "customer_id", "col_type": "INT", "primary_key": true, "nullable": false},
        {"name": "full_name", "col_type": "TEXT"},
        {"name": "country", "col_type": "TEXT"},
        {"name": "signup_date", "col_type": "DATE"}
      ]
    },
    {
      "name": "orders",
      "columns": [
        {"name": "order_id", "col_type": "INT", "primary_key": true, "nullable": false},
        {"name": "customer_id", "col_type": "INT"},
        {"name": "total_amount", "col_type": "REAL"},
        {"name": "status", "col_type": "TEXT"}
      ]
    }
  ],
  "foreign_keys": [
    {
      "from_table": "orders",
      "from_column": "customer_id",
      "to_table": "customers",
      "to_column": "customer_id"
    }
  ]
}
```

Valid `col_type` values (`ColumnType`): `"INT"`, `"REAL"`, `"TEXT"`, `"BOOL"`, `"DATE"`, `"BLOB"`.

Load it into a `Schema` object in Python:

```python
import json
from tiny_text_to_sql import Column, ColumnType, ForeignKey, Schema, Table

def load_schema_json(path: str) -> Schema:
    raw = json.loads(open(path, encoding="utf-8").read())
    tables = tuple(
        Table(
            name=t["name"],
            columns=tuple(
                Column(
                    name=c["name"],
                    col_type=ColumnType(c["col_type"]),
                    primary_key=bool(c.get("primary_key", False)),
                    nullable=bool(c.get("nullable", True)),
                )
                for c in t["columns"]
            ),
        )
        for t in raw["tables"]
    )
    fks = tuple(
        ForeignKey(
            from_table=fk["from_table"],
            from_column=fk["from_column"],
            to_table=fk["to_table"],
            to_column=fk["to_column"],
        )
        for fk in raw.get("foreign_keys", [])
    )
    return Schema(db_id=raw["db_id"], tables=tables, foreign_keys=fks)
```

### Option B: Live Database Introspection (SQLite & Postgres/MySQL Pattern)

Instead of maintaining a JSON file by hand, introspect the live database once on startup (or whenever your schema changes) in read-only mode:

```python
from pathlib import Path
import sqlite3
from tiny_text_to_sql import Column, ColumnType, ForeignKey, Schema, Table

def _map_sql_type(decl: str) -> ColumnType:
    d = (decl or "").upper()
    if any(k in d for k in ("INT", "SERIAL")):
        return ColumnType.INT
    if any(k in d for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return ColumnType.REAL
    if "BOOL" in d:
        return ColumnType.BOOL
    if any(k in d for k in ("DATE", "TIME")):
        return ColumnType.DATE
    if "BLOB" in d or "BYTE" in d:
        return ColumnType.BLOB
    return ColumnType.TEXT

def introspect_sqlite_schema(db_path: Path, db_id: str | None = None) -> Schema:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only = ON;")
        table_names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        tables, fks = [], []
        for tname in table_names:
            cols = []
            for _cid, cname, ctype, notnull, _dflt, pk in conn.execute(f'PRAGMA table_info("{tname}")'):
                cols.append(
                    Column(
                        name=cname,
                        col_type=_map_sql_type(ctype),
                        primary_key=bool(pk),
                        nullable=(notnull == 0),
                    )
                )
            tables.append(Table(name=tname, columns=tuple(cols)))
            for _id, _seq, ref_table, from_col, to_col, *_ in conn.execute(f'PRAGMA foreign_key_list("{tname}")'):
                if ref_table in table_names and to_col:
                    fks.append(ForeignKey(tname, from_col, ref_table, to_col))
        return Schema(db_id=db_id or db_path.stem, tables=tuple(tables), foreign_keys=tuple(fks))
    finally:
        conn.close()
```

> **Postgres / MySQL / DuckDB:** Query `information_schema.columns` and `information_schema.key_column_usage` / `referential_constraints` into the exact same `Schema` object. *(Note: the current deterministic compiler targets **SQLite** SQL syntax — quoting identifiers with `"..."` and `?` placeholders — so targeting Postgres/MySQL only requires adding a dialect emitter in [`tiny_text_to_sql/compiler.py`](tiny_text_to_sql/compiler.py), not retraining the model.)*

### Adding Live Value Grounding & Running Inference

Pair your introspected `Schema` with [`DBValueIndex`](tiny_text_to_sql/value_grounding.py) (builds in `<2 ms` per DB, cached in memory) so the encoder sees matched database cell values and enum hints (`+5–7 pp` on unseen DBs):

```python
import re
from pathlib import Path
from scripts.export_p3a_onnx import ONNXPointerIRRunner
from tiny_text_to_sql import compile_ir, parse_ir
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndex

db_path = Path("billing.sqlite")
schema = introspect_sqlite_schema(db_path)
db_index = DBValueIndex.from_sqlite(schema.db_id, db_path, schema)

# Example: Tier-1 Browser/CPU Champion (P3a_H9_GRPO, 21.4 MB INT8, ~17 ms)
# or Tier-2 Desktop Champion (M4_UltraBERT_150M_GRPO, 227 MB W4A32, ~94 ms)
tokenizer = HFWordPieceWrapper("google/electra-small-discriminator")
runner = ONNXPointerIRRunner(
    enc_path=Path("checkpoints/onnx_p3a_h9/p3a_encoder_int8.onnx"),
    dec_path=Path("checkpoints/onnx_p3a_h9/p3a_decoder_int8.onnx"),
    heads_npz=Path("checkpoints/onnx_p3a_h9/p3a_heads_fp16.npz"),
    d_model=256,
)

question = "Find the top 5 customers from France by total order amount"
q_tokens = re.findall(r"[A-Za-z0-9_']+|[.,!?;:()<>=\-+/*]", question)

vg = db_index.match_question(q_tokens, schema)
encoded = encode_example(q_tokens, schema, tokenizer, max_seq_len=512, value_grounding=vg)
ir_tokens, enc_ms, total_ms = runner.decode_constrained(
    encoded, schema, len(q_tokens), abstain_threshold=0.85
)
compiled = compile_ir(parse_ir(ir_tokens), schema, q_tokens)

if compiled.abstained:
    print("Abstained:", compiled.abstain_reason)
else:
    print("SQL:", compiled.sql)
    print("Bound params:", compiled.params)  # Always parameterized — never interpolated!
```

---

## 3. Database Size vs. Schema Size Limits (`max_seq_len = 512`) & The 2-Stage Pipeline

### Does `max_seq_len = 512` limit how big my database can be?

**No limit on data size (rows or gigabytes) — YES limit on schema width per query call.**

- **Data size (rows / GB / TB): Unlimited.** A 500 GB database with 1 billion rows uses the *exact same* number of tokens as a 10 KB database, because the model never reads raw table rows — only schema metadata plus up to 3 tiny matched cell-value hints per column (and `encode_example` automatically skips hints if token budget gets tight so columns are never truncated first).
- **Schema width per inference call: Bounded.** Both [`Schema`](tiny_text_to_sql/schema.py#L97-L102) (`max_tables=12`, `max_columns=100`) and the encoder window (`max_seq_len=512` subword tokens) cap how much schema fits in one pass:
  - Question: `~10–30` tokens
  - Each table name: `~2–3` tokens
  - Each column (`type + name`, e.g. `real total amount`): `~3–5` tokens
  - **Practical single-call envelope:** **`≤10–12` tables and `≤70–100` columns** comfortably fit inside `512` tokens.

### The 2-Stage Production Pipeline for Large Databases (`50–500+` Tables / Wide Tables)

When a database exceeds `12` tables or `100` columns, do **not** try to stuff the entire catalog into the encoder. Use the standard **2-stage schema-pruning pipeline**:

```mermaid
flowchart LR
    U[User Question] --> R["Stage 1: Schema Pruner (2-5 ms)\nBM25 + Tiny Embeddings + Value Index\n+ 1-Hop FK Expansion"]
    C[(Full DB Catalog\n50-500+ Tables)] --> R
    R --> S["Pruned Sub-Schema\n(Top 5-10 Tables, <=80 Cols)"]
    S --> M["Stage 2: Tiny Text-to-SQL\n(17-94 ms Pure CPU)\nEncoder + RAT + Grammar Mask"]
    M --> K["Compiler v1.1\nParameterized Read-Only SQL"]
    K --> E["Read-Only DB Execution\n(or Safe Abstention)"]
```

1. **Offline Indexing (once per DB connection / schema migration):**
   - Extract all tables, columns, foreign keys, and distinct low-cardinality cell values.
   - Build a lightweight local search document per table (and per column for very wide tables with `100+` columns): table name + column names + optional descriptions/aliases + top sample values.
   - Index with **BM25** (exact/lexical match) + an optional tiny dense embedding model (semantic synonym match).
2. **Stage 1 — Online Schema Pruning (`~2–5 ms` per query):**
   - Retrieve the **top `K` relevant tables** (typically `K = 4–8`) matching the user question and any matched cell values.
   - **1-Hop Foreign-Key Expansion:** Automatically pull in any bridge/join table needed to connect the retrieved tables along FK edges (e.g., if `customers` and `products` are retrieved, include `order_items` / `orders` so valid multi-table joins remain possible).
   - *(For single wide tables with `>80` columns):* Keep all primary/foreign key columns + the top `30–60` question-relevant columns for that table.
   - Construct a fresh, compact `Schema` object (`≤12` tables, `≤100` columns) for this query.
3. **Stage 2 — Pointer-IR Decoding + Safe Compilation (`17–94 ms`):**
   - Run `tiny-text-to-sql` on the pruned sub-schema + matched cell values.
   - Compile with `compile_ir(...)` (guaranteed read-only, parameterized `?` values, Steiner-tree FK joins) or return `ABSTAIN_AMBIG` / `ABSTAIN_OOS`.

> **Bonus Tip — Human-Friendly Aliases & Business Glossary Descriptions (Zero-Training Accuracy Boost!):**
> Real-world databases often have cryptic names like `tbl_cust_mstr.ltv_amt_usd` or `usr_stat_cd`. In Phase 7 (`H10`), unseen synonyms caused a `-11.0` to `-13.4 pp` drop on Spider-Syn (`76.8% → 65.8%` on `P3a_H9`; `80.6% → 67.2%` on `UltraBERT-150M`).
>
> You can recover a huge chunk of that gap **with zero model training** by maintaining a simple glossary mapping alongside your schema catalog:
> - **In Stage 1 (Schema Pruner):** Index the human-friendly alias/description (`"customer lifetime value in USD"`, `"active / churned / trial user status"`) alongside the raw column name so retrieval finds the right tables even when users speak business English.
> - **In Stage 2 (Model Input):** Expose readable alias tokens to the encoder while mapping `@C*` back to the physical SQL identifier inside `compile_ir`! For example, encode `real customer lifetime value` to the encoder, and emit `"tbl_cust_mstr"."ltv_amt_usd"` in the compiled SQL.

---

## 4. When Should Someone Use a Small LoRA (or Short GRPO Fine-Tune)?

This applies equally to an individual developer, a researcher, or a company team.

### Do **NOT** use LoRA when:
- You just have **new databases or new schemas** with reasonably clear English column names — dynamic schema conditioning + Value Grounding already generalizes zero-shot (`80.6%` Spider Dev EX on 20 completely unseen DBs).
- Your schema changes frequently (`ALTER TABLE`, new microservices/tenants) — baking table names into LoRA weights creates maintenance debt.
- You have fewer than `~100` verified `(question, SQL)` examples — small fine-tunes easily overfit and hurt unseen-schema generalization and cross-schema abstention safety.

### **DO** consider a small LoRA (or 1–2 epochs of Execution-Verified GRPO) when:
1. **Heavy domain jargon / implicit business definitions:** Users ask domain-specific shorthand that cannot be inferred from schema names alone (e.g., *"active churned ARR"* always means `status = 'cancelled' AND mrr > 0 AND ended_at >= ...`, or medical/financial acronyms like *"HbA1c out of range"*).
2. **Non-English or specialized phrasing:** Your users write queries in another language, heavily telegraphic shorthand, or domain-specific templates far outside Spider/BIRD/Gretel phrasing.
3. **You have verified training signal (`≥200–2,000` examples):** You already have logged `(question, gold_sql)` pairs from analysts, BI dashboards, or user feedback — **especially** if you have a read-only staging SQLite/snapshot database to run **1–2 epochs of Execution-Verified GRPO (`RLVR`)** directly on execution accuracy.

### Golden Rule if You Fine-Tune with LoRA
- **Always keep dynamic schema conditioning!** Train **one shared domain/organization adapter** (not one LoRA per database), and keep mixing in `~15–20%` cross-schema abstention examples (as in [`scripts/train_h10_grpo_winners.py`](scripts/train_h10_grpo_winners.py)) so the model retains its `93–100%` refusal safety on out-of-scope or mismatched questions.
- **Expected lift:** Moving from `~77–81%` zero-shot on unseen schemas toward **`~90–95%+`** on your target domain workload while still surviving schema changes cleanly.

---

## 5. Why a Thin Python / JS SDK Is Necessary (for Hugging Face Distribution)

Unlike a general chat LLM (where Hugging Face's `transformers.pipeline("text-generation")` takes a prompt string and outputs text), `tiny-text-to-sql` is a **neuro-symbolic system** with 6 tightly coupled runtime components. Uploading raw `.onnx` or `.pt` weights alone would force every adopter to re-implement hundreds of lines of tricky glue code — and any tiny mismatch breaks accuracy or safety.

A thin Python (`pip install tiny-text-to-sql`) and JS/WASM (`npm install tiny-text-to-sql`) SDK wraps those 6 pieces behind a 3-line API:

| Responsibility | What the SDK Handles Automatically | What Breaks Without It |
| --- | --- | --- |
| **1. Schema Introspection & Serialization** | Reads SQLite/Postgres/MySQL metadata (or schema JSON), validates `ColumnType`s, builds `Schema`, and constructs the exact 18-relation RAT-SQL graph (`rel_matrix`) and token anchor positions (`q_anchor_pos`, `t_anchor_pos`, `c_anchor_pos`, `fk_pairs`). | Raw subword tokenization alone omits all FK/table/column/value graph edges (`rel_matrix`), destroying schema linking. |
| **2. Stage-1 Schema Pruning (Large DBs)** | Indexes wide catalogs (`50–500+` tables) + optional aliases, retrieves top-`K` tables + 1-hop FK neighbors so every call fits cleanly inside `max_seq_len=512`. | Passing `>12` tables or `>100` columns raises an envelope error or truncates columns silently. |
| **3. Live Value Grounding (`DBValueIndex`)** | Extracts & caches distinct low-cardinality cell values in `<2 ms`, matches question n-grams to DB cells, and injects value hints + RAT edges `16–17`. | Loses `+5–7 pp` EX on unseen databases with non-obvious string/code values. |
| **4. Dynamic Action Space & EBNF Grammar Mask** | Builds the per-query dynamic vocabulary (`54` fixed tokens + `@T*` + `@C*` + `@FK*` + question spans), projects encoder anchors into pointer keys, and hard-masks invalid transitions at every decode step (`PointerIRGrammarMask`). | Standard HF `model.generate()` cannot decode dynamic schema pointers or enforce type-safe EBNF grammar rules. |
| **5. Deterministic SQL Compiler v1.1** | Parses Pointer-IR tokens, computes minimal FK Steiner-tree `INNER JOIN` paths, enforces read-only SQL policy, and binds every literal as a typed `?` parameter (zero SQL injection). | Model outputs Pointer-IR (`SELECT NONE @C12 WHERE ...`), not executable SQL text. |
| **6. Model Artifact & Runtime Management** | Downloads the right quantized ONNX bundle (`21.4 MB` INT8 for WASM/browser or `227 MB` `W4A32` for desktop CPU) from Hugging Face Hub, caches it locally, and selects optimal ORT threading / Beam-8 or `MBR+NE` decoding. | Users could accidentally apply naive `W8A8` quantization to `UltraBERT-150M` (causing the SwiGLU outlier collapse from `79% → 25%`!) or misconfigure ORT sessions. |

### Target Developer Experience (3 Lines)

```python
from tiny_text_to_sql import TinyTextToSQL

engine = TinyTextToSQL.from_pretrained("your-org/tiny-text-to-sql-163m-w4a32")
engine.register_database("billing", db_uri="sqlite:///billing.db", aliases="billing_aliases.json")
res = engine.query("billing", "Top 5 customers in France by total spend")
# res.sql, res.params, res.abstained, res.abstain_reason, res.confidence
```

> **Zero-SDK Hugging Face Alternatives:** For Python-only quickstarts on our current Pointer-IR models, the same glue can optionally be bundled inside the HF repo via `auto_map` (`trust_remote_code=True`, though enterprise teams often disable remote code and it won't run in JS/WASM). For a true zero-SDK model compatible with stock `transformers`, `vLLM`, `llama.cpp`, `Ollama`, and `Transformers.js`, see the slated **`v3` Standard-HF `DDL + Question → SQL` sibling track (`T5Gemma 2` + zero-shot `Qwen3.5`/`Gemma 3–4`/`LFM2` comparators)** in [v2/REPORT.md §6.6](v2/REPORT.md#6-limitations-threats-to-validity--future-directions).

---

## 6. Current Scope & Honest Boundaries to Include on Any Model Card

- **Supported Tier-1 SQL:** Single-block read-only `SELECT` / `SELECT DISTINCT`, aggregates (`COUNT(*)`, `COUNT`, `COUNT DISTINCT`, `SUM`, `AVG`, `MIN`, `MAX`), `WHERE` comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`, `LIKE`, `IS NULL`, `IS NOT NULL`, `IN`), `GROUP BY`, `HAVING`, `ORDER BY ASC/DESC`, `LIMIT`, multi-hop `INNER JOIN` (including existential `VIA @T*`), and explicit abstention (`ABSTAIN_OOS` for writes/DML, `ABSTAIN_AMBIG` for unanswerable/mismatched schemas).
- **Not yet in Tier-1:** Nested subqueries (`IN (SELECT ...)`), set operations (`UNION` / `INTERSECT` / `EXCEPT`), `LEFT OUTER JOIN`, window functions, and non-SQLite SQL dialects (dialect emitters belong in `compiler.py`).
- **Two Recommended Checkpoints:**
  - **Tier 1 — Browser / Mobile / Edge (`21.39 MB` INT8, `17.3 ms` CPU / `~25–43 ms` Chrome WASM):** `P3a_H9_GRPO_19M` (`76.84%` Spider Dev `MBR+NE`, `65.79%` Spider-Syn, `100%` `H3`, `100%/92%` safety).
  - **Tier 2 — Desktop / Local Server (`103.54 MB` `W4A32+Emb4`, `99.9 ms` CPU):** `M4_UltraBERT_150M_GRPO` (`78.90%` Greedy CPU / `80.62%` Compile-Verified Beam-8 on Spider Dev, `64.04%` CPU / `67.19%` B8 Spider-Syn, `100%` `H3`, `100%/93%` safety).
