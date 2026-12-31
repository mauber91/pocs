"""
Spider & Spider-Syn Tier-1 Pointer-IR coverage analyzer and benchmark slice extractor.

Parses official Spider `tables.json` and `dev.json` / Spider-Syn `dev_syn.json` structured SQL ASTs,
explicitly classifying every example (supported Tier-1, unaligned literal, Tier-2 excluded, OOS,
or compiler-rejected) so coverage is always reported alongside accuracy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .compiler import CompileError, CompiledQuery, compile_ir
from .grader import compare_result_sets, execute_readonly_query
from .ir import (
    AggOp,
    CompOp,
    ConstLiteral,
    LiteralExpr,
    OrderItem,
    Predicate,
    QueryIR,
    SelectItem,
    SortDir,
    SpanLiteral,
    serialize_ir,
    tokenize_question,
)
from .schema import Column, ColumnType, ForeignKey, Schema, Table


# Spider AST enum constants (official Spider evaluation format)
_SPIDER_AGG = {0: AggOp.NONE, 1: AggOp.MAX, 2: AggOp.MIN, 3: AggOp.COUNT, 4: AggOp.SUM, 5: AggOp.AVG}
_SPIDER_COMP = {
    2: CompOp.EQ,
    3: CompOp.GT,
    4: CompOp.LT,
    5: CompOp.GTE,
    6: CompOp.LTE,
    7: CompOp.NEQ,
}


class CoverageCategory(str):
    SUPPORTED_TIER1 = "SUPPORTED_TIER1"
    SUPPORTED_TIER1_UNALIGNED_LIT = "SUPPORTED_TIER1_UNALIGNED_LIT"
    EXCLUDED_ENVELOPE = "EXCLUDED_ENVELOPE"
    EXCLUDED_OOS_SET_OP = "EXCLUDED_OOS_SET_OP"
    EXCLUDED_TIER2_OR = "EXCLUDED_TIER2_OR"
    EXCLUDED_TIER2_HAVING = "EXCLUDED_TIER2_HAVING"
    EXCLUDED_TIER2_SUBQUERY = "EXCLUDED_TIER2_SUBQUERY"
    EXCLUDED_TIER2_ARITHMETIC = "EXCLUDED_TIER2_ARITHMETIC"
    EXCLUDED_TIER2_BETWEEN_OR_NOT = "EXCLUDED_TIER2_BETWEEN_OR_NOT"
    EXCLUDED_SELF_JOIN = "EXCLUDED_SELF_JOIN"
    EXCLUDED_EXPLICIT_GROUPBY = "EXCLUDED_EXPLICIT_GROUPBY"
    EXCLUDED_UNPROJECTED_ORDER_AGG = "EXCLUDED_UNPROJECTED_ORDER_AGG"
    EXCLUDED_COL_TO_COL_PRED = "EXCLUDED_COL_TO_COL_PRED"
    EXCLUDED_COMPILER_REJECT = "EXCLUDED_COMPILER_REJECT"
    EXCLUDED_REVISION_SQL_DRIFT = "EXCLUDED_REVISION_SQL_DRIFT"


@dataclass(frozen=True)
class SpiderSchemaRecord:
    db_id: str
    schema: Optional[Schema]
    spider_col_to_ir_col: Dict[int, int]  # Spider column_names_original idx -> our @C* idx
    error: Optional[str] = None


@dataclass(frozen=True)
class SpiderConversionResult:
    index: int
    db_id: str
    question: str
    gold_sql: str
    category: str
    detail: str
    pointer_ir_tokens: Optional[Tuple[str, ...]] = None
    compiled_sql: Optional[str] = None
    compiled_params: Tuple[Any, ...] = ()
    exec_verified: Optional[bool] = None


def _map_spider_type(raw_type: str, col_name: str) -> ColumnType:
    t = raw_type.lower().strip()
    low_name = col_name.lower()
    if t == "time":
        return ColumnType.DATE
    if t == "boolean":
        return ColumnType.BOOL
    if t == "number":
        # Heuristic: ids/counts/years are INT, others REAL (SQLite affinity handles numeric comparison)
        if any(k in low_name for k in ("id", "count", "num", "year", "age", "rank")):
            return ColumnType.INT
        return ColumnType.REAL
    return ColumnType.TEXT


def load_spider_tables(tables_json_path: Path) -> Dict[str, SpiderSchemaRecord]:
    """Parse Spider's `tables.json` into canonical `@T*`/`@C*` `Schema` objects."""
    raw_dbs = json.loads(tables_json_path.read_text(encoding="utf-8"))
    records: Dict[str, SpiderSchemaRecord] = {}

    for db in raw_dbs:
        db_id = db["db_id"]
        table_names = db["table_names_original"]
        col_entries = db["column_names_original"]  # [[table_idx, col_name], ...]
        col_types = db["column_types"]
        raw_pks = db.get("primary_keys", [])
        pk_set: set[int] = set()
        for item in raw_pks:
            if isinstance(item, list):
                pk_set.update(int(x) for x in item)
            else:
                pk_set.add(int(item))

        cols_by_table: Dict[int, List[Tuple[int, Column]]] = {i: [] for i in range(len(table_names))}
        for spider_col_idx, (t_idx, col_name) in enumerate(col_entries):
            if t_idx < 0:
                continue  # skip [-1, "*"]
            ctype = _map_spider_type(col_types[spider_col_idx], col_name)
            cols_by_table[t_idx].append(
                (spider_col_idx, Column(name=col_name, col_type=ctype, primary_key=(spider_col_idx in pk_set)))
            )

        tables: List[Table] = []
        spider_col_to_ir_col: Dict[int, int] = {}
        next_ir_col = 0
        for t_idx, t_name in enumerate(table_names):
            t_cols = cols_by_table[t_idx]
            if not t_cols:
                continue
            tables.append(Table(name=t_name, columns=tuple(c for _, c in t_cols)))
            for spider_col_idx, _ in t_cols:
                spider_col_to_ir_col[spider_col_idx] = next_ir_col
                next_ir_col += 1

        fks: List[ForeignKey] = []
        seen_fk_pairs: set[Tuple[int, int]] = set()
        for from_idx, to_idx in db.get("foreign_keys", []):
            if (from_idx, to_idx) in seen_fk_pairs:
                continue
            seen_fk_pairs.add((from_idx, to_idx))
            if from_idx not in spider_col_to_ir_col or to_idx not in spider_col_to_ir_col:
                continue
            ft_idx, fcol_name = col_entries[from_idx]
            tt_idx, tcol_name = col_entries[to_idx]
            fks.append(
                ForeignKey(
                    from_table=table_names[ft_idx],
                    from_column=fcol_name,
                    to_table=table_names[tt_idx],
                    to_column=tcol_name,
                )
            )

        try:
            schema = Schema(db_id=db_id, tables=tuple(tables), foreign_keys=tuple(fks))
            records[db_id] = SpiderSchemaRecord(
                db_id=db_id, schema=schema, spider_col_to_ir_col=spider_col_to_ir_col
            )
        except ValueError as exc:
            records[db_id] = SpiderSchemaRecord(
                db_id=db_id, schema=None, spider_col_to_ir_col={}, error=str(exc)
            )

    return records


def _align_literal_to_question(
    raw_val: Any,
    question_tokens: Sequence[str],
    col_type: ColumnType,
) -> Optional[LiteralExpr]:
    """Try to map a Spider SQL literal to a question SpanLiteral or closed ConstLiteral."""
    # Clean surrounding quotes if present in Spider AST strings
    if isinstance(raw_val, str):
        val_str = raw_val.strip()
        if (val_str.startswith('"') and val_str.endswith('"')) or (
            val_str.startswith("'") and val_str.endswith("'")
        ):
            val_str = val_str[1:-1]
    elif isinstance(raw_val, float) and raw_val.is_integer():
        val_str = str(int(raw_val))
    else:
        val_str = str(raw_val)

    needle_toks = tokenize_question(val_str)
    q_low = [t.lower() for t in question_tokens]
    n_low = [t.lower() for t in needle_toks]

    if n_low:
        m = len(n_low)
        for i in range(len(q_low) - m + 1):
            if q_low[i : i + m] == n_low:
                return SpanLiteral(i, i + m - 1)

    # Numeric fallback: closed ConstLiteral(0..10) or float-as-int match
    if col_type.is_numeric():
        try:
            fval = float(val_str)
            if fval.is_integer() and 0 <= int(fval) <= 10:
                return ConstLiteral(int(fval))
        except ValueError:
            pass
    if col_type == ColumnType.BOOL:
        if val_str.lower() in ("1", "true", "t", "yes"):
            return ConstLiteral(True)
        if val_str.lower() in ("0", "false", "f", "no"):
            return ConstLiteral(False)
    return None


def convert_spider_example(
    index: int,
    example: Dict[str, Any],
    schema_rec: Optional[SpiderSchemaRecord],
    sqlite_db_path: Optional[Path] = None,
) -> SpiderConversionResult:
    """Convert one Spider / Spider-Syn example into Tier-1 Pointer-IR or classify why it is excluded."""
    db_id = example["db_id"]
    question = example.get("SpiderSynQuestion") or example["question"]
    gold_sql = example["query"]
    ast = example["sql"]

    if schema_rec is None or schema_rec.schema is None:
        return SpiderConversionResult(
            index=index,
            db_id=db_id,
            question=question,
            gold_sql=gold_sql,
            category=CoverageCategory.EXCLUDED_ENVELOPE,
            detail=schema_rec.error if schema_rec else f"Schema {db_id} missing.",
        )

    schema = schema_rec.schema
    col_map = schema_rec.spider_col_to_ir_col
    q_tokens = tokenize_question(question)

    # 1. Set operations (INTERSECT / UNION / EXCEPT) -> OOS
    if ast.get("intersect") or ast.get("union") or ast.get("except"):
        return SpiderConversionResult(
            index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_OOS_SET_OP, "Contains set operation."
        )

    # 2. HAVING -> Tier 2
    if ast.get("having"):
        return SpiderConversionResult(
            index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_HAVING, "Contains HAVING clause."
        )

    # 3. FROM checks: subqueries or self-joins
    table_units = ast.get("from", {}).get("table_units", [])
    from_table_ids: List[int] = []
    for unit_type, unit_val in table_units:
        if unit_type == "sql":
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_SUBQUERY, "Subquery in FROM."
            )
        from_table_ids.append(int(unit_val))
    if len(from_table_ids) != len(set(from_table_ids)):
        return SpiderConversionResult(
            index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_SELF_JOIN, "Self-join in FROM."
        )

    # 4. SELECT parsing
    sel_distinct, sel_val_units = ast["select"]
    select_items: List[SelectItem] = []
    # Map (agg_op, ir_col_idx) -> select_idx for matching ORDER BY aggregates
    select_signature_to_idx: Dict[Tuple[AggOp, Optional[int]], int] = {}

    for idx_sel, (outer_agg_id, val_unit) in enumerate(sel_val_units):
        unit_op, col_unit1, _col_unit2 = val_unit
        if unit_op != 0:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_ARITHMETIC, "Arithmetic in SELECT."
            )
        inner_agg_id, sp_col_id, col_is_distinct = col_unit1
        eff_agg_id = outer_agg_id if outer_agg_id != 0 else inner_agg_id
        agg = _SPIDER_AGG.get(eff_agg_id, AggOp.NONE)

        if sp_col_id == 0:
            if agg == AggOp.COUNT:
                item = SelectItem(AggOp.COUNT_ALL, None)
                select_items.append(item)
                select_signature_to_idx[(AggOp.COUNT_ALL, None)] = idx_sel
            else:
                return SpiderConversionResult(
                    index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT,
                    "SELECT * without COUNT(*) not supported in Tier-1 Pointer-IR.",
                )
        else:
            if sp_col_id not in col_map:
                return SpiderConversionResult(
                    index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT,
                    f"Unmapped Spider column id {sp_col_id}.",
                )
            ir_col = col_map[sp_col_id]
            if agg == AggOp.COUNT and col_is_distinct:
                agg = AggOp.COUNT_DISTINCT
            item = SelectItem(agg, ir_col)
            select_items.append(item)
            select_signature_to_idx[(agg, ir_col)] = idx_sel

    # 5. WHERE parsing
    where_list = ast.get("where", [])
    predicates: List[Predicate] = []
    unaligned_lits: List[str] = []

    for elem in where_list:
        if isinstance(elem, str):
            if elem.lower() == "or":
                return SpiderConversionResult(
                    index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_OR, "Disjunction (OR) in WHERE."
                )
            continue

        not_op, op_id, val_unit, val1, val2 = elem
        if isinstance(val1, dict) or isinstance(val2, dict):
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_SUBQUERY, "Subquery in WHERE."
            )
        if isinstance(val1, list):
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COL_TO_COL_PRED,
                "Column-to-column predicate in WHERE.",
            )
        unit_op, col_unit1, _ = val_unit
        if unit_op != 0:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_ARITHMETIC, "Arithmetic in WHERE."
            )
        _agg_id, sp_col_id, _dist = col_unit1
        if sp_col_id not in col_map:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT,
                f"Unmapped WHERE column id {sp_col_id}.",
            )
        ir_col = col_map[sp_col_id]
        col_type = schema.get_column(ir_col).col_type

        if op_id == 1 or not_op:  # BETWEEN or NOT op (e.g., NOT LIKE / NOT IN)
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_BETWEEN_OR_NOT,
                "BETWEEN or negated operator in WHERE.",
            )
        if op_id == 9:  # LIKE
            raw_s = str(val1).strip().strip("'\"")
            if raw_s.startswith("%") and raw_s.endswith("%") and len(raw_s) > 2:
                comp_op = CompOp.LIKE_CONTAINS
                core = raw_s[1:-1]
            elif raw_s.endswith("%") and len(raw_s) > 1:
                comp_op = CompOp.LIKE_PREFIX
                core = raw_s[:-1]
            elif raw_s.startswith("%") and len(raw_s) > 1:
                comp_op = CompOp.LIKE_SUFFIX
                core = raw_s[1:]
            else:
                comp_op = CompOp.LIKE_CONTAINS
                core = raw_s
            lit = _align_literal_to_question(core, q_tokens, col_type)
            if lit is None:
                unaligned_lits.append(core)
                continue
            predicates.append(Predicate(ir_col, comp_op, (lit,)))
        elif op_id in _SPIDER_COMP:
            comp_op = _SPIDER_COMP[op_id]
            lit = _align_literal_to_question(val1, q_tokens, col_type)
            if lit is None:
                unaligned_lits.append(str(val1))
                continue
            predicates.append(Predicate(ir_col, comp_op, (lit,)))
        else:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_BETWEEN_OR_NOT,
                f"Unsupported Spider WHERE op_id={op_id}.",
            )

    if unaligned_lits:
        return SpiderConversionResult(
            index, db_id, question, gold_sql, CoverageCategory.SUPPORTED_TIER1_UNALIGNED_LIT,
            f"Tier-1 structure supported, but literal(s) not verbatim in question: {unaligned_lits}",
        )

    # 6. ORDER BY parsing (run before implicit GROUP BY check so unprojected ORDER BY COUNT(*) is diagnosed accurately)
    order_items: List[OrderItem] = []
    order_raw = ast.get("orderBy", [])
    if order_raw:
        dir_str, order_val_units = order_raw
        direction = SortDir.DESC if dir_str.lower() == "desc" else SortDir.ASC
        for val_unit in order_val_units:
            unit_op, col_unit1, _ = val_unit
            if unit_op != 0:
                return SpiderConversionResult(
                    index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_TIER2_ARITHMETIC,
                    "Arithmetic in ORDER BY.",
                )
            agg_id, sp_col_id, col_dist = col_unit1
            agg = _SPIDER_AGG.get(agg_id, AggOp.NONE)
            if sp_col_id == 0 and agg == AggOp.COUNT:
                sig = (AggOp.COUNT_ALL, None)
                if sig in select_signature_to_idx:
                    order_items.append(OrderItem(direction, select_index=select_signature_to_idx[sig]))
                else:
                    return SpiderConversionResult(
                        index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_UNPROJECTED_ORDER_AGG,
                        "ORDER BY COUNT(*) without projecting COUNT(*).",
                    )
            else:
                if sp_col_id not in col_map:
                    return SpiderConversionResult(
                        index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT,
                        f"Unmapped ORDER BY col {sp_col_id}.",
                    )
                ir_col = col_map[sp_col_id]
                if agg == AggOp.COUNT and col_dist:
                    agg = AggOp.COUNT_DISTINCT
                if agg != AggOp.NONE:
                    sig = (agg, ir_col)
                    if sig in select_signature_to_idx:
                        order_items.append(OrderItem(direction, select_index=select_signature_to_idx[sig]))
                    else:
                        return SpiderConversionResult(
                            index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_UNPROJECTED_ORDER_AGG,
                            f"ORDER BY {agg.value}(@C{ir_col}) not projected in SELECT.",
                        )
                else:
                    order_items.append(OrderItem(direction, col_index=ir_col))

    # 7. GROUP BY compatibility check (must match implicit GROUP BY rule)
    gb_units = ast.get("groupBy", [])
    gb_ir_cols: List[int] = []
    for _a, sp_col_id, _d in gb_units:
        if sp_col_id not in col_map:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT,
                f"Unmapped GROUP BY column {sp_col_id}.",
            )
        gb_ir_cols.append(col_map[sp_col_id])

    has_agg = any(item.agg != AggOp.NONE for item in select_items)
    implicit_gb = []
    if has_agg:
        for item in select_items:
            if item.agg == AggOp.NONE and item.col_index is not None and item.col_index not in implicit_gb:
                implicit_gb.append(item.col_index)

    if gb_ir_cols and set(gb_ir_cols) != set(implicit_gb):
        return SpiderConversionResult(
            index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_EXPLICIT_GROUPBY,
            f"GROUP BY cols {gb_ir_cols} differ from implicit projected cols {implicit_gb}.",
        )

    # 8. LIMIT parsing
    limit_expr: Optional[LiteralExpr] = None
    if ast.get("limit") is not None:
        lim_int = int(ast["limit"])
        limit_expr = _align_literal_to_question(lim_int, q_tokens, ColumnType.INT)
        if limit_expr is None:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.SUPPORTED_TIER1_UNALIGNED_LIT,
                f"LIMIT {lim_int} not alignable to question span or closed const 0..10.",
            )

    # 9. VIA table hints for both COUNT(*)-only queries and unreferenced existential INNER JOIN tables
    via_tables: Tuple[int, ...] = ()
    touched_tables = {schema.get_column(item.col_index).table_index for item in select_items if item.col_index is not None}
    touched_tables |= {schema.get_column(p.col_index).table_index for p in predicates}
    touched_tables |= {schema.get_column(o.col_index).table_index for o in order_items if o.col_index is not None}
    unreferenced_from = tuple(sorted(set(from_table_ids) - touched_tables))
    if unreferenced_from:
        via_tables = unreferenced_from
    elif not touched_tables and len(from_table_ids) == 1:
        via_tables = (from_table_ids[0],)

    prog = QueryIR(
        select_items=tuple(select_items),
        distinct=bool(sel_distinct),
        via_tables=via_tables,
        predicates=tuple(predicates),
        order_by=tuple(order_items),
        limit=limit_expr,
    )

    try:
        ir_tokens = tuple(serialize_ir(prog))
        compiled: CompiledQuery = compile_ir(prog, schema, q_tokens)
    except (CompileError, ValueError) as exc:
        # Fallback when Spider's tables.json omits an FK for an unreferenced FROM table (e.g., flight_2)
        if via_tables and touched_tables:
            prog = QueryIR(
                select_items=tuple(select_items),
                distinct=bool(sel_distinct),
                via_tables=(),
                predicates=tuple(predicates),
                order_by=tuple(order_items),
                limit=limit_expr,
            )
            try:
                ir_tokens = tuple(serialize_ir(prog))
                compiled = compile_ir(prog, schema, q_tokens)
            except (CompileError, ValueError) as exc2:
                return SpiderConversionResult(
                    index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT, str(exc2)
                )
        else:
            return SpiderConversionResult(
                index, db_id, question, gold_sql, CoverageCategory.EXCLUDED_COMPILER_REJECT, str(exc)
            )

    exec_verified: Optional[bool] = None
    if sqlite_db_path is not None and sqlite_db_path.exists() and compiled.sql is not None:
        gold_res = execute_readonly_query(sqlite_db_path, gold_sql)
        pred_res = execute_readonly_query(sqlite_db_path, compiled.sql, compiled.params)
        if gold_res.ok and pred_res.ok:
            matched, _ = compare_result_sets(
                gold_res.rows, pred_res.rows, require_order=compiled.requires_order
            )
            exec_verified = matched
        else:
            exec_verified = False

    return SpiderConversionResult(
        index=index,
        db_id=db_id,
        question=question,
        gold_sql=gold_sql,
        category=CoverageCategory.SUPPORTED_TIER1,
        detail="Converted and compiled cleanly.",
        pointer_ir_tokens=ir_tokens,
        compiled_sql=compiled.sql,
        compiled_params=compiled.params,
        exec_verified=exec_verified,
    )


def analyze_spider_dataset(
    tables_json_path: Path,
    examples_json_path: Path,
    db_root: Optional[Path] = None,
    output_slice_path: Optional[Path] = None,
    base_spider_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full Tier-1 coverage analysis over a Spider or Spider-Syn JSON file."""
    schemas = load_spider_tables(tables_json_path)
    examples = json.loads(examples_json_path.read_text(encoding="utf-8"))

    base_examples: Optional[List[Dict[str, Any]]] = None
    if base_spider_json_path is not None:
        base_examples = json.loads(base_spider_json_path.read_text(encoding="utf-8"))
        if len(base_examples) != len(examples):
            raise ValueError(
                f"Base Spider file length ({len(base_examples)}) != target length ({len(examples)})."
            )

    counts: Counter[str] = Counter()
    supported_rows: List[Dict[str, Any]] = []
    exec_checked = 0
    exec_matched = 0

    for idx, ex in enumerate(examples):
        if "sql" not in ex:
            if base_examples is None:
                raise KeyError(
                    f"Example {idx} in {examples_json_path.name} missing 'sql' AST; pass base_spider_json_path."
                )
            base_ex = base_examples[idx]
            if base_ex["db_id"] != ex["db_id"]:
                raise ValueError(
                    f"db_id mismatch at index {idx}: base={base_ex['db_id']!r} vs target={ex['db_id']!r}"
                )
            norm_base = " ".join(base_ex["query"].lower().split()).replace(" , ", ", ").rstrip(";")
            norm_syn = " ".join(ex["query"].lower().split()).replace(" , ", ", ").rstrip(";")
            if norm_base != norm_syn:
                counts[CoverageCategory.EXCLUDED_REVISION_SQL_DRIFT] += 1
                continue
            ex = {**ex, "sql": base_ex["sql"]}
        db_id = ex["db_id"]
        sqlite_path = (db_root / db_id / f"{db_id}.sqlite") if db_root else None
        res = convert_spider_example(idx, ex, schemas.get(db_id), sqlite_db_path=sqlite_path)
        counts[res.category] += 1
        if res.exec_verified is not None:
            exec_checked += 1
            if res.exec_verified:
                exec_matched += 1
        if res.category == CoverageCategory.SUPPORTED_TIER1:
            supported_rows.append(
                {
                    "id": f"spider_{idx}",
                    "db_id": res.db_id,
                    "question": res.question,
                    "question_tokens": tokenize_question(res.question),
                    "pointer_ir_tokens": list(res.pointer_ir_tokens or ()),
                    "compiled_sql": res.compiled_sql,
                    "compiled_params": list(res.compiled_params),
                    "gold_sql": res.gold_sql,
                    "exec_verified": res.exec_verified,
                }
            )

    if output_slice_path is not None:
        output_slice_path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(json.dumps(r, sort_keys=True) for r in supported_rows) + (
            "\n" if supported_rows else ""
        )
        output_slice_path.write_text(text, encoding="utf-8")

    total = len(examples)
    tier1_full = counts[CoverageCategory.SUPPORTED_TIER1]
    tier1_unaligned = counts[CoverageCategory.SUPPORTED_TIER1_UNALIGNED_LIT]
    return {
        "source_file": examples_json_path.name,
        "total_examples": total,
        "supported_tier1": tier1_full,
        "supported_tier1_pct": round(100.0 * tier1_full / total, 2) if total else 0.0,
        "supported_tier1_including_unaligned_lit": tier1_full + tier1_unaligned,
        "supported_tier1_including_unaligned_lit_pct": (
            round(100.0 * (tier1_full + tier1_unaligned) / total, 2) if total else 0.0
        ),
        "exec_checked": exec_checked,
        "exec_matched": exec_matched,
        "breakdown": dict(sorted(counts.items())),
    }
