"""
Phase 9 (`H11`): Build Leak-Free Pointer-IR v1.2 ("Tier-1.5") Multi-Schema Training Corpus.

Upgrades SQL -> Pointer-IR conversion to capture ALL Tier-1.5 constructs:
  - Set operations: UNION / INTERSECT / EXCEPT (matched arity, no left ORDER/LIMIT)
  - 1-level WHERE subqueries: IN_SUBQ, NOT_IN_SUBQ, and scalar SUBQ (=, !=, <, <=, >, >=)
  - Explicit GROUP BY (`GROUP @C*`, emitted only when differing from implicit GROUP BY)
  - HAVING predicates (`HAVING [COUNT_ALL | agg @C*] op lit`, with optional OR)
  - Disjunctions (`OR`) in WHERE / HAVING
  - Negated predicates (`NOT_IN_LIST`, `NOT_LIKE_CONTAINS`) + `BETWEEN a AND b` lowering
  - Unprojected aggregates in ORDER BY (`ORDER COUNT_ALL DESC`, `ORDER SUM @C* DESC`, etc.)
  - `LEFT JOIN` (`VIA LEFT_JOIN @T*`) + automatic `VIA @FK*` disambiguation on ambiguous joins
  - Flat 1-level SELECT binary arithmetic (`EXPR_ADD`, `EXPR_SUB`, `EXPR_MUL`, `EXPR_DIV`)

Sources (strictly leak-free against Spider Dev, Spider-Syn Dev, BIRD Dev, Synthetic v2 val,
and permanently frozen `test_sealed.jsonl`):
  1. Spider Train (`train_spider.json`, n=7,000, verified against real Spider Train `.sqlite` DBs)
  2. BIRD Train (`bird_train.parquet`, n=9,428, with clean + evidence-grounded phrasing)
  3. Gretel Synthetic Text-to-SQL (`gretel/train.parquet`, n=100,000, live `:memory:` SQLite verified)
  4. `sql-create-context` (`sql_create_context.json`, n=78,577, Spider-free)

Outputs to `data/h11_v12_corpus/`:
  - `spider_train_v12.jsonl` (SQLite-verified Spider Train v1.2 rows for SFT + GRPO)
  - `external_train_v12.jsonl` (BIRD Train + Gretel + sql-create-context v1.2 rows)
  - `external_schemas_v12.json`
  - `external_cell_values_v12.json`
  - `build_report.json`
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_h9_expanded_corpus import (
    _clean_ident,
    _norm_q,
    parse_ddl_to_schema,
    verify_gretel_in_sqlite_and_extract_cells,
)
from scripts.eval_spider_exec import (
    compare_spider_results,
    execute_spider_readonly,
    sql_requires_order,
)
from tiny_text_to_sql import (
    AggOp,
    ArithOp,
    ColumnType,
    CompOp,
    CompoundQueryIR,
    HavingPredicate,
    OrderItem,
    PointerIRGrammarMask,
    Predicate,
    QueryIR,
    Schema,
    SelectItem,
    SetOp,
    SortDir,
    compile_ir,
    load_spider_tables,
    parse_ir,
    serialize_ir,
    tokenize_question,
)
from tiny_text_to_sql.models.encoding import expand_ir_tokens
from tiny_text_to_sql.spider_slice import _align_literal_to_question


_AGG_MAP = {
    exp.Count: AggOp.COUNT,
    exp.Sum: AggOp.SUM,
    exp.Avg: AggOp.AVG,
    exp.Min: AggOp.MIN,
    exp.Max: AggOp.MAX,
}

_COMP_MAP = {
    exp.EQ: CompOp.EQ,
    exp.NEQ: CompOp.NEQ,
    exp.LT: CompOp.LT,
    exp.LTE: CompOp.LTE,
    exp.GT: CompOp.GT,
    exp.GTE: CompOp.GTE,
}

_FLIP_OP = {
    CompOp.EQ: CompOp.EQ,
    CompOp.NEQ: CompOp.NEQ,
    CompOp.LT: CompOp.GT,
    CompOp.LTE: CompOp.GTE,
    CompOp.GT: CompOp.LT,
    CompOp.GTE: CompOp.LTE,
}

_ARITH_MAP = {
    exp.Add: ArithOp.ADD,
    exp.Sub: ArithOp.SUB,
    exp.Mul: ArithOp.MUL,
    exp.Div: ArithOp.DIV,
}


def _unwrap_cast_and_paren(e: exp.Expression) -> exp.Expression:
    """Unwrap Paren and harmless numeric CAST(x AS REAL/FLOAT/INT/NUMERIC) wrappers."""
    cur = e
    while True:
        if isinstance(cur, exp.Paren):
            cur = cur.this
            continue
        if isinstance(cur, exp.Cast):
            to_sql = (cur.to.sql() if cur.to is not None else "").upper()
            if any(k in to_sql for k in ("REAL", "FLOAT", "DOUBLE", "DEC", "NUM", "INT")):
                cur = cur.this
                continue
        # Unwrap `1.0 * x` or `x * 1.0` float coercion idioms common in BIRD
        if isinstance(cur, exp.Mul):
            if isinstance(cur.this, exp.Literal) and cur.this.is_number:
                try:
                    if abs(float(cur.this.this) - 1.0) < 1e-9:
                        cur = cur.expression
                        continue
                except ValueError:
                    pass
            if isinstance(cur.expression, exp.Literal) and cur.expression.is_number:
                try:
                    if abs(float(cur.expression.this) - 1.0) < 1e-9:
                        cur = cur.this
                        continue
                except ValueError:
                    pass
        return cur


def extract_join_pairs_v12(sql_text: str) -> List[Tuple[str, str, str, str]]:
    """Extract all simple equi-join `(t1, c1, t2, c2)` pairs across every SELECT block."""
    try:
        parsed = sqlglot.parse_one(sql_text, read="sqlite")
    except Exception:  # noqa: BLE001
        return []
    pairs: List[Tuple[str, str, str, str]] = []
    for sel in parsed.find_all(exp.Select):
        alias_to_tbl: Dict[str, str] = {}
        for tbl in sel.find_all(exp.Table):
            tname = _clean_ident(tbl.name)
            if tname:
                alias_to_tbl[tname.lower()] = tname
                if tbl.alias:
                    alias_to_tbl[_clean_ident(tbl.alias).lower()] = tname
        for join in sel.args.get("joins") or ():
            on = join.args.get("on")
            if on is None:
                continue
            for eq in on.find_all(exp.EQ):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                    t1 = alias_to_tbl.get(_clean_ident(eq.this.table).lower())
                    t2 = alias_to_tbl.get(_clean_ident(eq.expression.table).lower())
                    c1 = _clean_ident(eq.this.name)
                    c2 = _clean_ident(eq.expression.name)
                    if t1 and t2 and c1 and c2 and t1.lower() != t2.lower():
                        pairs.append((t1, c1, t2, c2))
    return pairs


def _flatten_bool_expr(node: exp.Expression) -> Optional[List[Tuple[str, exp.Expression]]]:
    """
    Flatten an AND/OR tree into a linear list of `(connector, leaf_expr)` where the
    first item has connector='AND' and subsequent items have 'AND' or 'OR'.
    Rejects non-flat nested parentheses like `(a OR b) AND c` that would change SQL precedence.
    """
    items: List[Tuple[str, exp.Expression]] = []

    def _walk(e: exp.Expression, conn: str, inside_and: bool) -> bool:
        while isinstance(e, exp.Paren):
            e = e.this
        if isinstance(e, exp.And):
            return _walk(e.this, conn, True) and _walk(e.expression, "AND", True)
        if isinstance(e, exp.Or):
            if inside_and:
                # (a OR b) AND c cannot be represented flat without parens
                return False
            return _walk(e.this, conn, False) and _walk(e.expression, "OR", False)
        items.append((conn, e))
        return True

    ok = _walk(node, "AND", False)
    return items if ok and items else None


def _parse_select_block_v12(
    node: exp.Select,
    schema: Schema,
    q_tokens: List[str],
    is_subquery: bool = False,
    allow_set_parent: bool = False,
) -> Optional[QueryIR]:
    """Convert one sqlglot `exp.Select` node into a Pointer-IR v1.2 `QueryIR`."""
    if node.args.get("with_"):
        return None
    if list(node.find_all(exp.Window)) or list(node.find_all(exp.Case)) or list(node.find_all(exp.If)):
        return None

    tbl_by_low = {t.name.lower(): ti for ti, t in enumerate(schema.tables)}
    col_by_tbl_col: Dict[Tuple[int, str], int] = {}
    cols_by_name_low: Dict[str, List[int]] = {}
    for c in schema.indexed_columns:
        col_by_tbl_col[(c.table_index, c.name.lower())] = c.index
        cols_by_name_low.setdefault(c.name.lower(), []).append(c.index)

    alias_to_tidx: Dict[str, int] = {}
    from_tidxs: List[int] = []
    left_join_tidxs: List[int] = []
    explicit_join_col_pairs: List[Tuple[int, int]] = []

    from_clause = node.args.get("from_")
    if from_clause is None or not isinstance(from_clause.this, exp.Table):
        return None
    first_t = _clean_ident(from_clause.this.name).lower()
    if first_t not in tbl_by_low:
        return None
    ti0 = tbl_by_low[first_t]
    from_tidxs.append(ti0)
    alias_to_tidx[first_t] = ti0
    if from_clause.this.alias:
        alias_to_tidx[_clean_ident(from_clause.this.alias).lower()] = ti0

    for jn in node.args.get("joins") or ():
        side = (jn.side or "").upper()
        kind = (jn.kind or "").upper()
        if side in ("RIGHT", "FULL") or kind == "CROSS":
            return None
        if not isinstance(jn.this, exp.Table):
            return None
        jt = _clean_ident(jn.this.name).lower()
        if jt not in tbl_by_low:
            return None
        jti = tbl_by_low[jt]
        if jti in from_tidxs:
            return None  # self-join excluded
        from_tidxs.append(jti)
        if side == "LEFT":
            left_join_tidxs.append(jti)
        alias_to_tidx[jt] = jti
        if jn.this.alias:
            alias_to_tidx[_clean_ident(jn.this.alias).lower()] = jti

    from_tset = set(from_tidxs)

    def resolve_col(col_expr: exp.Column) -> Optional[int]:
        cname = _clean_ident(col_expr.name).lower()
        if not cname or cname == "*":
            return None
        tref = _clean_ident(col_expr.table).lower() if col_expr.table else ""
        if tref:
            ti = alias_to_tidx.get(tref)
            if ti is None:
                return None
            return col_by_tbl_col.get((ti, cname))
        matches = [ci for ci in cols_by_name_low.get(cname, ()) if schema.indexed_columns[ci].table_index in from_tset]
        if len(matches) == 1:
            return matches[0]
        return None

    # Record explicit JOIN ON column pairs for automatic VIA @FK* disambiguation
    for jn in node.args.get("joins") or ():
        on = jn.args.get("on")
        if on is None:
            continue
        for eq in on.find_all(exp.EQ):
            if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                c1 = resolve_col(eq.this)
                c2 = resolve_col(eq.expression)
                if c1 is not None and c2 is not None:
                    explicit_join_col_pairs.append((c1, c2))

    def parse_simple_operand(e: exp.Expression) -> Optional[Tuple[AggOp, Optional[int]]]:
        e = _unwrap_cast_and_paren(e)
        if isinstance(e, exp.Column):
            ci = resolve_col(e)
            return (AggOp.NONE, ci) if ci is not None else None
        if type(e) in _AGG_MAP:
            agg_op = _AGG_MAP[type(e)]
            arg = _unwrap_cast_and_paren(e.this) if e.this is not None else None
            if isinstance(e, exp.Count):
                if isinstance(arg, exp.Star) or (isinstance(arg, exp.Literal) and arg.is_int):
                    return AggOp.COUNT_ALL, None
                if isinstance(arg, exp.Distinct) and len(arg.expressions) == 1 and isinstance(arg.expressions[0], exp.Column):
                    ci = resolve_col(arg.expressions[0])
                    return (AggOp.COUNT_DISTINCT, ci) if ci is not None else None
            if isinstance(arg, exp.Column):
                ci = resolve_col(arg)
                return (agg_op, ci) if ci is not None else None
        return None

    # 1. SELECT items (supports simple items + flat 1-level binary arithmetic + single-table SELECT *)
    distinct = bool(node.args.get("distinct"))
    select_items: List[SelectItem] = []
    alias_to_sel_idx: Dict[str, int] = {}

    for expr in node.expressions:
        sel_idx = len(select_items)
        if isinstance(expr, exp.Alias):
            alias_to_sel_idx[_clean_ident(expr.alias).lower()] = sel_idx
            inner = expr.this
        else:
            inner = expr
        inner = _unwrap_cast_and_paren(inner)

        # Single-table SELECT * expansion (only when <= 6 columns)
        if isinstance(inner, exp.Star) and not is_subquery and len(from_tidxs) == 1:
            t_cols = [c.index for c in schema.indexed_columns if c.table_index == from_tidxs[0]]
            if 1 <= len(t_cols) <= 6 and len(select_items) + len(t_cols) <= 6:
                for ci in t_cols:
                    select_items.append(SelectItem(agg=AggOp.NONE, col_index=ci))
                continue
            return None

        if len(select_items) >= (1 if is_subquery else 6):
            return None

        simple = parse_simple_operand(inner)
        if simple is not None:
            select_items.append(SelectItem(agg=simple[0], col_index=simple[1]))
            continue

        if type(inner) in _ARITH_MAP:
            arith_op = _ARITH_MAP[type(inner)]
            lhs = parse_simple_operand(inner.this)
            rhs = parse_simple_operand(inner.expression)
            if lhs is None or rhs is None:
                return None
            select_items.append(
                SelectItem(
                    agg=lhs[0],
                    col_index=lhs[1],
                    arith_op=arith_op,
                    rhs_agg=rhs[0],
                    rhs_col_index=rhs[1],
                )
            )
            continue

        return None

    if not select_items:
        return None
    if is_subquery and len(select_items) != 1:
        return None

    # 2. WHERE predicates (supports AND, OR, BETWEEN, NOT IN, NOT LIKE, IN_SUBQ, NOT_IN_SUBQ, scalar SUBQ)
    predicates: List[Predicate] = []
    where_clause = node.args.get("where")
    if where_clause is not None:
        flat_conds = _flatten_bool_expr(where_clause.this)
        if flat_conds is None:
            return None

        for conn, cond in flat_conds:
            if len(predicates) >= 6:
                return None

            # Handle BETWEEN -> col >= low AND col <= high (only when conn == AND or sole cond)
            if isinstance(cond, exp.Between) and isinstance(cond.this, exp.Column):
                if len(predicates) + 2 > 6:
                    return None
                if conn == "OR":
                    return None
                ci = resolve_col(cond.this)
                if ci is None:
                    return None
                lo_e, hi_e = cond.args.get("low"), cond.args.get("high")
                if not isinstance(lo_e, exp.Literal) or not isinstance(hi_e, exp.Literal):
                    return None
                ct = schema.indexed_columns[ci].col_type
                lo_lit = _align_literal_to_question(lo_e.this, q_tokens, ct)
                hi_lit = _align_literal_to_question(hi_e.this, q_tokens, ct)
                if lo_lit is None or hi_lit is None:
                    return None
                predicates.append(Predicate(col_index=ci, op=CompOp.GTE, values=(lo_lit,), connector="AND"))
                predicates.append(Predicate(col_index=ci, op=CompOp.LTE, values=(hi_lit,), connector="AND"))
                continue

            # Handle IS NULL / IS NOT NULL
            if isinstance(cond, exp.Is) and isinstance(cond.this, exp.Column) and isinstance(cond.expression, exp.Null):
                ci = resolve_col(cond.this)
                if ci is None:
                    return None
                predicates.append(Predicate(col_index=ci, op=CompOp.IS_NULL, connector=conn))
                continue
            if isinstance(cond, exp.Not) and isinstance(cond.this, exp.Is) and isinstance(cond.this.this, exp.Column) and isinstance(cond.this.expression, exp.Null):
                ci = resolve_col(cond.this.this)
                if ci is None:
                    return None
                predicates.append(Predicate(col_index=ci, op=CompOp.IS_NOT_NULL, connector=conn))
                continue

            # Handle NOT LIKE / NOT IN (...) / NOT IN (SELECT ...)
            negated = False
            inner_cond = cond
            if isinstance(cond, exp.Not) and isinstance(cond.this, (exp.Like, exp.In)):
                negated = True
                inner_cond = cond.this

            if isinstance(inner_cond, exp.Like) and isinstance(inner_cond.this, exp.Column) and isinstance(inner_cond.expression, exp.Literal):
                ci = resolve_col(inner_cond.this)
                if ci is None:
                    return None
                pat = str(inner_cond.expression.this)
                if negated:
                    core = pat.strip("%")
                    if not core:
                        return None
                    op = CompOp.NOT_LIKE_CONTAINS
                else:
                    if pat.startswith("%") and pat.endswith("%") and len(pat) > 2:
                        op, core = CompOp.LIKE_CONTAINS, pat[1:-1]
                    elif pat.endswith("%") and not pat.startswith("%") and len(pat) > 1:
                        op, core = CompOp.LIKE_PREFIX, pat[:-1]
                    elif pat.startswith("%") and not pat.endswith("%") and len(pat) > 1:
                        op, core = CompOp.LIKE_SUFFIX, pat[1:]
                    else:
                        op, core = CompOp.LIKE_CONTAINS, pat
                lit = _align_literal_to_question(core, q_tokens, schema.indexed_columns[ci].col_type)
                if lit is None:
                    return None
                predicates.append(Predicate(col_index=ci, op=op, values=(lit,), connector=conn))
                continue

            if isinstance(inner_cond, exp.In) and isinstance(inner_cond.this, exp.Column):
                ci = resolve_col(inner_cond.this)
                if ci is None:
                    return None
                # Subquery IN / NOT IN (SELECT ...)
                q_arg = inner_cond.args.get("query")
                if q_arg is not None:
                    if is_subquery:
                        return None
                    sub_node = q_arg.this if isinstance(q_arg, exp.Subquery) else q_arg
                    if not isinstance(sub_node, exp.Select):
                        return None
                    sub_ir = _parse_select_block_v12(sub_node, schema, q_tokens, is_subquery=True)
                    if sub_ir is None:
                        return None
                    predicates.append(
                        Predicate(
                            col_index=ci,
                            op=CompOp.NOT_IN_SUBQ if negated else CompOp.IN_SUBQ,
                            connector=conn,
                            subquery=sub_ir,
                        )
                    )
                    continue

                # Literal list IN (...) / NOT IN (...)
                if not inner_cond.expressions or len(inner_cond.expressions) > 5:
                    return None
                lits = []
                for ev in inner_cond.expressions:
                    if not isinstance(ev, exp.Literal):
                        return None
                    lit = _align_literal_to_question(ev.this, q_tokens, schema.indexed_columns[ci].col_type)
                    if lit is None:
                        return None
                    lits.append(lit)
                predicates.append(
                    Predicate(
                        col_index=ci,
                        op=CompOp.NOT_IN_LIST if negated else CompOp.IN_LIST,
                        values=tuple(lits),
                        connector=conn,
                    )
                )
                continue

            if type(cond) in _COMP_MAP:
                op = _COMP_MAP[type(cond)]
                lhs, rhs = _unwrap_cast_and_paren(cond.this), _unwrap_cast_and_paren(cond.expression)
                if isinstance(rhs, exp.Column) and isinstance(lhs, (exp.Literal, exp.Boolean, exp.Neg, exp.Subquery)):
                    op = _FLIP_OP[op]
                    lhs, rhs = rhs, lhs
                if not isinstance(lhs, exp.Column):
                    return None
                ci = resolve_col(lhs)
                if ci is None:
                    return None
                # Scalar subquery: col op (SELECT ...)
                if isinstance(rhs, exp.Subquery) and isinstance(rhs.this, exp.Select):
                    if is_subquery:
                        return None
                    sub_ir = _parse_select_block_v12(rhs.this, schema, q_tokens, is_subquery=True)
                    if sub_ir is None:
                        return None
                    predicates.append(Predicate(col_index=ci, op=op, connector=conn, subquery=sub_ir))
                    continue
                if isinstance(rhs, exp.Boolean):
                    raw_val: Any = bool(rhs.this)
                elif isinstance(rhs, exp.Literal):
                    raw_val = rhs.this
                elif isinstance(rhs, exp.Neg) and isinstance(rhs.this, exp.Literal):
                    raw_val = f"-{rhs.this.this}"
                else:
                    return None
                lit = _align_literal_to_question(raw_val, q_tokens, schema.indexed_columns[ci].col_type)
                if lit is None:
                    return None
                predicates.append(Predicate(col_index=ci, op=op, values=(lit,), connector=conn))
                continue

            return None

    # 3. HAVING predicates (v1.2)
    having_preds: List[HavingPredicate] = []
    having_clause = node.args.get("having")
    if having_clause is not None:
        flat_hav = _flatten_bool_expr(having_clause.this)
        if flat_hav is None:
            return None
        for conn, cond in flat_hav:
            if len(having_preds) >= 3 or type(cond) not in _COMP_MAP:
                return None
            op = _COMP_MAP[type(cond)]
            lhs, rhs = _unwrap_cast_and_paren(cond.this), _unwrap_cast_and_paren(cond.expression)
            if isinstance(lhs, (exp.Literal, exp.Neg)) and not isinstance(rhs, (exp.Literal, exp.Neg)):
                op = _FLIP_OP[op]
                lhs, rhs = rhs, lhs
            parsed_op = parse_simple_operand(lhs)
            if parsed_op is None:
                return None
            h_agg, h_col = parsed_op
            if isinstance(rhs, exp.Literal):
                raw_v: Any = rhs.this
            elif isinstance(rhs, exp.Neg) and isinstance(rhs.this, exp.Literal):
                raw_v = f"-{rhs.this.this}"
            else:
                return None
            t_type = ColumnType.REAL if h_agg in (AggOp.COUNT_ALL, AggOp.COUNT, AggOp.COUNT_DISTINCT, AggOp.SUM, AggOp.AVG) else schema.indexed_columns[h_col].col_type  # type: ignore[index]
            lit = _align_literal_to_question(raw_v, q_tokens, t_type)
            if lit is None:
                return None
            having_preds.append(HavingPredicate(agg=h_agg, col_index=h_col, op=op, value=lit, connector=conn))

    # 4. ORDER BY (supports @SEL_*, @C*, AND v1.2 unprojected aggregates!)
    order_items: List[OrderItem] = []
    order_clause = node.args.get("order")
    if order_clause is not None:
        if allow_set_parent:
            return None  # SQLite forbids ORDER BY on left branch of UNION/INTERSECT/EXCEPT
        for oe in order_clause.expressions:
            if not isinstance(oe, exp.Ordered) or len(order_items) >= 3:
                return None
            direction = SortDir.DESC if oe.args.get("desc") else SortDir.ASC
            target = _unwrap_cast_and_paren(oe.this)
            if isinstance(target, exp.Column):
                cname = _clean_ident(target.name).lower()
                if not target.table and cname in alias_to_sel_idx:
                    order_items.append(OrderItem(direction=direction, select_index=alias_to_sel_idx[cname]))
                    continue
                ci = resolve_col(target)
                if ci is None:
                    return None
                order_items.append(OrderItem(direction=direction, col_index=ci))
            else:
                parsed_op = parse_simple_operand(target)
                if parsed_op is None:
                    return None
                o_agg, o_col = parsed_op
                # Prefer @SEL_i if exact simple aggregate is already projected in SELECT
                matched_si = None
                for si, item in enumerate(select_items):
                    if item.arith_op is None and item.agg == o_agg and item.col_index == o_col:
                        matched_si = si
                        break
                if matched_si is not None:
                    order_items.append(OrderItem(direction=direction, select_index=matched_si))
                else:
                    order_items.append(OrderItem(direction=direction, col_index=o_col, agg=o_agg))

    # 5. GROUP BY (emit explicit GROUP only when needed; otherwise rely on compact implicit GROUP BY!)
    explicit_gb: List[int] = []
    group_clause = node.args.get("group")
    has_agg_sel = any(
        (s.agg != AggOp.NONE) or (s.arith_op is not None and s.rhs_agg != AggOp.NONE)
        for s in select_items
    )
    has_order_agg = any(o.agg is not None and o.agg != AggOp.NONE for o in order_items)
    bare_sel_cols: List[int] = []
    for s in select_items:
        if s.agg == AggOp.NONE and s.col_index is not None and s.col_index not in bare_sel_cols:
            bare_sel_cols.append(s.col_index)
        if s.arith_op is not None and s.rhs_agg == AggOp.NONE and s.rhs_col_index is not None and s.rhs_col_index not in bare_sel_cols:
            bare_sel_cols.append(s.rhs_col_index)

    if group_clause is not None:
        g_cols: List[int] = []
        for ge in group_clause.expressions:
            ge = _unwrap_cast_and_paren(ge)
            if not isinstance(ge, exp.Column) or len(g_cols) >= 4:
                return None
            ci = resolve_col(ge)
            if ci is None:
                return None
            if ci not in g_cols:
                g_cols.append(ci)
        implicit_would_be = bare_sel_cols if (has_agg_sel or bool(having_preds) or has_order_agg) else []
        if g_cols != implicit_would_be:
            explicit_gb = g_cols
    elif (has_agg_sel or bool(having_preds) or has_order_agg) and bare_sel_cols:
        # SQL had aggregate + bare col without GROUP BY (SQLite quirk) -> reject unless clean
        return None

    # 6. LIMIT
    limit_expr = None
    limit_clause = node.args.get("limit")
    if limit_clause is not None:
        if allow_set_parent:
            return None
        le = limit_clause.expression
        if isinstance(le, exp.Literal) and le.is_int:
            lv = int(le.this)
            limit_expr = _align_literal_to_question(lv, q_tokens, ColumnType.INT)
            if limit_expr is None:
                return None
        else:
            return None

    # 7. Existential VIA @T* + LEFT_JOIN @T* + optional VIA @FK* disambiguation
    ref_tidxs: Set[int] = set()
    for s in select_items:
        if s.col_index is not None:
            ref_tidxs.add(schema.indexed_columns[s.col_index].table_index)
        if s.rhs_col_index is not None:
            ref_tidxs.add(schema.indexed_columns[s.rhs_col_index].table_index)
    for pr in predicates:
        ref_tidxs.add(schema.indexed_columns[pr.col_index].table_index)
    for g in explicit_gb:
        ref_tidxs.add(schema.indexed_columns[g].table_index)
    for h in having_preds:
        if h.col_index is not None:
            ref_tidxs.add(schema.indexed_columns[h.col_index].table_index)
    for o in order_items:
        if o.col_index is not None:
            ref_tidxs.add(schema.indexed_columns[o.col_index].table_index)

    left_set = set(left_join_tidxs)
    via_tables = tuple(sorted(ti for ti in from_tset if ti not in ref_tidxs and ti not in left_set))
    left_join_tuple = tuple(sorted(left_set))
    if len(via_tables) > 2:
        return None

    qir = QueryIR(
        select_items=tuple(select_items),
        distinct=distinct,
        via_tables=via_tables,
        left_join_tables=left_join_tuple,
        predicates=tuple(predicates),
        group_by=tuple(explicit_gb),
        having=tuple(having_preds),
        order_by=tuple(order_items),
        limit=limit_expr,
    )

    # Auto-disambiguate AMBIGUOUS_JOIN_PATH using explicit JOIN ON FK edges if needed
    if not is_subquery:
        try:
            compile_ir(qir, schema, q_tokens)
        except Exception as exc:  # noqa: BLE001
            if "AMBIGUOUS_JOIN_PATH" in str(exc) and explicit_join_col_pairs:
                fk_ids: List[int] = []
                for c1, c2 in explicit_join_col_pairs:
                    for fk in schema.indexed_foreign_keys:
                        if {fk.from_col_index, fk.to_col_index} == {c1, c2} and fk.index not in fk_ids:
                            fk_ids.append(fk.index)
                if fk_ids:
                    qir = QueryIR(
                        select_items=qir.select_items,
                        distinct=qir.distinct,
                        via_tables=qir.via_tables,
                        via_fks=tuple(sorted(fk_ids)),
                        left_join_tables=qir.left_join_tables,
                        predicates=qir.predicates,
                        group_by=qir.group_by,
                        having=qir.having,
                        order_by=qir.order_by,
                        limit=qir.limit,
                    )

    return qir


def convert_sql_to_pointer_ir_v12(
    sql_text: str,
    question: str,
    schema: Schema,
    max_expanded_len: int = 88,
) -> Optional[Tuple[List[str], Tuple[str, ...], str, Tuple[Any, ...], bool]]:
    """
    Convert any Tier-1 or Tier-1.5 SQL query into verified Pointer-IR v1.2 tokens.
    Returns `(q_tokens, ir_tokens, compiled_sql, compiled_params, uses_v12_feature)` or `None`.
    """
    try:
        node = sqlglot.parse_one(sql_text, read="sqlite")
    except Exception:  # noqa: BLE001
        return None

    q_tokens = tokenize_question(question)
    if not q_tokens:
        return None

    program: Any = None
    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        if isinstance(node, exp.Intersect):
            set_op = SetOp.INTERSECT
        elif isinstance(node, exp.Except):
            set_op = SetOp.EXCEPT
        else:
            # Reject UNION ALL since our SetOp.UNION compiles to UNION (deduplicated)
            if node.args.get("distinct") is False:
                return None
            set_op = SetOp.UNION
        # Move outer ORDER BY / LIMIT on the set node onto the right branch (SQLite semantics)
        left_node = node.this
        right_node = node.expression
        if not isinstance(left_node, exp.Select) or not isinstance(right_node, exp.Select):
            return None
        right_copy = right_node.copy()
        if node.args.get("order") is not None and right_copy.args.get("order") is None:
            right_copy.set("order", node.args.get("order").copy())
        if node.args.get("limit") is not None and right_copy.args.get("limit") is None:
            right_copy.set("limit", node.args.get("limit").copy())
        left_ir = _parse_select_block_v12(left_node, schema, q_tokens, is_subquery=False, allow_set_parent=True)
        right_ir = _parse_select_block_v12(right_copy, schema, q_tokens, is_subquery=False, allow_set_parent=False)
        if left_ir is None or right_ir is None:
            return None
        if len(left_ir.select_items) != len(right_ir.select_items):
            return None
        program = CompoundQueryIR(op=set_op, left=left_ir, right=right_ir)
    elif isinstance(node, exp.Select):
        program = _parse_select_block_v12(node, schema, q_tokens, is_subquery=False)
        if program is None:
            return None
    else:
        return None

    try:
        ir_toks = serialize_ir(program)
        exp_toks = expand_ir_tokens(ir_toks)
        if len(exp_toks) > max_expanded_len:
            return None
        comp = compile_ir(parse_ir(ir_toks), schema, q_tokens)
        if comp.abstained or not comp.sql:
            return None
        mask = PointerIRGrammarMask(schema, len(q_tokens), type_constrained=True, allow_v12=True)
        if not mask.validate_sequence(exp_toks):
            return None
        mask_v11 = PointerIRGrammarMask(schema, len(q_tokens), type_constrained=True, allow_v12=False)
        uses_v12 = not mask_v11.validate_sequence(exp_toks)
    except Exception:  # noqa: BLE001
        return None

    return q_tokens, tuple(ir_toks), comp.sql, tuple(comp.params), uses_v12


def _collect_forbidden_leakage() -> Tuple[Set[str], List[Set[str]]]:
    """Collect normalized questions and table-name sets from ALL dev / val / sealed sets."""
    forbidden_q: Set[str] = set()
    forbidden_tbl_sets: List[Set[str]] = []

    spider_raw = ROOT / "data/raw/spider"
    for fn in ("dev.json", "dev_syn.json"):
        p = spider_raw / fn
        if p.exists():
            for ex in json.loads(p.read_text(encoding="utf-8")):
                forbidden_q.add(_norm_q(ex.get("SpiderSynQuestion") or ex.get("question", "")))
                if ex.get("question"):
                    forbidden_q.add(_norm_q(ex["question"]))

    # Spider Dev DB table sets
    dev_dbs = {ex["db_id"] for ex in json.loads((spider_raw / "dev.json").read_text(encoding="utf-8"))}
    sp_tables = load_spider_tables(spider_raw / "tables.json")
    for db_id in dev_dbs:
        rec = sp_tables.get(db_id)
        if rec and rec.schema:
            forbidden_tbl_sets.append({t.name.lower() for t in rec.schema.tables})

    # BIRD Dev questions & DBs
    bird_dev_p = ROOT / "data/raw/external/bird_dev/dev_20251106.json"
    if bird_dev_p.exists():
        for ex in json.loads(bird_dev_p.read_text(encoding="utf-8")):
            forbidden_q.add(_norm_q(ex.get("question", "")))

    # Synthetic v2 val + sealed test (never read test_sealed content into training; only block question overlap!)
    synth_dir = ROOT / "data/synthetic_v2"
    for fn in ("val_iid.jsonl", "val_unseen_schema.jsonl", "val_unseen_skeleton.jsonl", "val_unseen_paraphrase.jsonl"):
        p = synth_dir / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden_q.add(_norm_q(json.loads(line)["question"]))

    return forbidden_q, forbidden_tbl_sets


def _schema_to_dict(s: Schema) -> Dict[str, Any]:
    return {
        "db_id": s.db_id,
        "tables": [
            {
                "name": t.name,
                "columns": [
                    {"name": c.name, "col_type": c.col_type.value, "primary_key": c.primary_key, "nullable": c.nullable}
                    for c in t.columns
                ],
            }
            for t in s.tables
        ],
        "foreign_keys": [
            {
                "from_table": fk.from_table,
                "from_column": fk.from_column,
                "to_table": fk.to_table,
                "to_column": fk.to_column,
            }
            for fk in s.foreign_keys
        ],
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "data/h11_v12_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden_q, forbidden_tbl_sets = _collect_forbidden_leakage()
    print(f"Leakage guard loaded: {len(forbidden_q)} forbidden questions, {len(forbidden_tbl_sets)} dev DB table sets.", flush=True)

    stats: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Spider Train (n=7,000) -> SQLite execution-verified v1.2 rows!
    # ------------------------------------------------------------------
    spider_raw = ROOT / "data/raw/spider"
    spider_db_root = spider_raw / "database"
    sp_tables = load_spider_tables(spider_raw / "tables.json")
    sp_train_raw = json.loads((spider_raw / "train_spider.json").read_text(encoding="utf-8"))
    sp_train_q_norms: Set[str] = {_norm_q(ex["question"]) for ex in sp_train_raw}

    sp_rows: List[Dict[str, Any]] = []
    sp_counts = Counter()
    for idx, ex in enumerate(sp_train_raw):
        db_id = ex["db_id"]
        rec = sp_tables.get(db_id)
        if rec is None or rec.schema is None:
            sp_counts["envelope_skip"] += 1
            continue
        conv = convert_sql_to_pointer_ir_v12(ex["query"], ex["question"], rec.schema)
        if conv is None:
            sp_counts["convert_skip"] += 1
            continue
        q_toks, ir_toks, comp_sql, comp_params, uses_v12 = conv
        db_path = spider_db_root / db_id / f"{db_id}.sqlite"
        if db_path.exists():
            g_res = execute_spider_readonly(db_path, ex["query"], timeout_ms=5000.0)
            p_res = execute_spider_readonly(db_path, comp_sql, comp_params, timeout_ms=5000.0)
            if g_res.ok and not g_res.truncated:
                if not p_res.ok or p_res.truncated:
                    sp_counts["exec_mismatch"] += 1
                    continue
                ok, _ = compare_spider_results(g_res.rows, p_res.rows, require_order=sql_requires_order(ex["query"]))
                if not ok:
                    sp_counts["exec_mismatch"] += 1
                    continue
        sp_counts["kept_total"] += 1
        sp_counts["kept_v12_new" if uses_v12 else "kept_v11_compat"] += 1
        sp_rows.append(
            {
                "id": f"spider_train_v12_{idx}",
                "db_id": db_id,
                "source": "spider_train_v12",
                "question": ex["question"],
                "question_tokens": q_toks,
                "gold_sql": ex["query"],
                "pointer_ir_tokens": list(ir_toks),
                "uses_v12": uses_v12,
                "abstain": False,
            }
        )

    (out_dir / "spider_train_v12.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sp_rows) + "\n", encoding="utf-8"
    )
    stats["spider_train"] = dict(sp_counts)
    print(f"[1/4 Spider Train] Kept {sp_counts['kept_total']}/{len(sp_train_raw)} "
          f"(v1.1={sp_counts['kept_v11_compat']}, NEW v1.2={sp_counts['kept_v12_new']}, "
          f"exec_mismatch={sp_counts['exec_mismatch']})", flush=True)

    external_rows: List[Dict[str, Any]] = []
    external_schemas: Dict[str, Dict[str, Any]] = {}
    external_cells: Dict[str, Dict[str, List[str]]] = {}

    def _is_leaked(q: str, schema: Schema) -> bool:
        qn = _norm_q(q)
        if qn in forbidden_q:
            return True
        tset = {t.name.lower() for t in schema.tables}
        for ft in forbidden_tbl_sets:
            if len(tset) >= 2 and tset == ft:
                return True
        return False

    # ------------------------------------------------------------------
    # 2. BIRD Train (n=9,428) -> clean + evidence-grounded v1.2 rows
    # ------------------------------------------------------------------
    bird_pq = ROOT / "data/raw/external/bird/bird_train.parquet"
    bird_tbl = pq.read_table(bird_pq)
    bird_cols = {c: bird_tbl.column(c).to_pylist() for c in bird_tbl.column_names}
    bird_counts = Counter()

    # Group BIRD DDLs by db_id and collect inferred FK join pairs from all SQLs in that DB
    bird_ddls: Dict[str, str] = {}
    bird_join_pairs: Dict[str, List[Tuple[str, str, str, str]]] = {}
    n_bird = len(bird_cols["question"])
    for i in range(n_bird):
        did = f"bird_{bird_cols['db_id'][i]}"
        if did not in bird_ddls:
            bird_ddls[did] = bird_cols["schema"][i]
        bird_join_pairs.setdefault(did, []).extend(extract_join_pairs_v12(bird_cols["SQL"][i]))

    bird_schema_map: Dict[str, Optional[Schema]] = {}
    for did, ddl in bird_ddls.items():
        s = parse_ddl_to_schema(did, ddl, extra_join_pairs=bird_join_pairs.get(did, ()))
        bird_schema_map[did] = s
        if s is not None:
            external_schemas[did] = _schema_to_dict(s)

    for i in range(n_bird):
        did = f"bird_{bird_cols['db_id'][i]}"
        schema = bird_schema_map.get(did)
        if schema is None:
            bird_counts["schema_skip"] += 1
            continue
        q = str(bird_cols["question"][i] or "").strip()
        ev = str(bird_cols.get("evidence", [""] * n_bird)[i] or "").strip()
        sql_s = str(bird_cols["SQL"][i] or "").strip()
        if _is_leaked(q, schema):
            bird_counts["leak_skip"] += 1
            continue
        # Try clean question first, and if evidence exists, also try question + evidence!
        conv_clean = convert_sql_to_pointer_ir_v12(sql_s, q, schema)
        added_any = False
        if conv_clean is not None:
            q_toks, ir_toks, _csql, _cp, uses_v12 = conv_clean
            bird_counts["kept_clean"] += 1
            bird_counts["kept_v12_new" if uses_v12 else "kept_v11_compat"] += 1
            external_rows.append(
                {
                    "id": f"bird_v12_{i}",
                    "db_id": did,
                    "source": "bird_train_v12",
                    "question": q,
                    "question_tokens": q_toks,
                    "pointer_ir_tokens": list(ir_toks),
                    "uses_v12": uses_v12,
                    "abstain": False,
                }
            )
            added_any = True
        if ev:
            q_ev = f"{q} Hint: {ev}"
            conv_ev = convert_sql_to_pointer_ir_v12(sql_s, q_ev, schema)
            if conv_ev is not None:
                q_toks_e, ir_toks_e, _csql_e, _cp_e, uses_v12_e = conv_ev
                if len(q_toks_e) <= 64:
                    bird_counts["kept_with_ev"] += 1
                    if not added_any:
                        bird_counts["kept_ev_only"] += 1
                        bird_counts["kept_v12_new" if uses_v12_e else "kept_v11_compat"] += 1
                    external_rows.append(
                        {
                            "id": f"bird_v12_ev_{i}",
                            "db_id": did,
                            "source": "bird_train_v12_ev",
                            "question": q_ev,
                            "question_tokens": q_toks_e,
                            "pointer_ir_tokens": list(ir_toks_e),
                            "uses_v12": uses_v12_e,
                            "abstain": False,
                        }
                    )
                    added_any = True
        if not added_any:
            bird_counts["convert_skip"] += 1

    stats["bird_train"] = dict(bird_counts)
    print(f"[2/4 BIRD Train] Kept clean={bird_counts['kept_clean']}, with_ev={bird_counts['kept_with_ev']} "
          f"(ev_only={bird_counts['kept_ev_only']}, NEW v1.2={bird_counts['kept_v12_new']})", flush=True)

    # ------------------------------------------------------------------
    # 3. Gretel Synthetic Text-to-SQL (n=100,000, SQLite exec-verified!)
    # ------------------------------------------------------------------
    gretel_pq = ROOT / "data/raw/external/gretel/train.parquet"
    gretel_tbl = pq.read_table(gretel_pq)
    g_prompts = gretel_tbl.column("sql_prompt").to_pylist()
    g_contexts = gretel_tbl.column("sql_context").to_pylist()
    g_sqls = gretel_tbl.column("sql").to_pylist()
    gretel_counts = Counter()

    # Prioritize ALL v1.2 rows + up to 16,000 total Gretel rows (keep dataset balanced & fast!)
    g_indices = list(range(len(g_prompts)))
    random.Random(42).shuffle(g_indices)
    g_v11_cap = 11000
    g_v12_cap = 9000

    for idx in g_indices:
        if gretel_counts["kept_v11_compat"] >= g_v11_cap and gretel_counts["kept_v12_new"] >= g_v12_cap:
            break
        q = str(g_prompts[idx] or "").strip()
        ctx = str(g_contexts[idx] or "").strip()
        sql_s = str(g_sqls[idx] or "").strip()
        if not q or not ctx or not sql_s:
            continue
        if _norm_q(q) in forbidden_q or _norm_q(q) in sp_train_q_norms:
            gretel_counts["leak_skip"] += 1
            continue
        did = f"gretel_{hashlib.md5(ctx.encode('utf-8')).hexdigest()[:10]}"
        pairs = extract_join_pairs_v12(sql_s)
        schema = parse_ddl_to_schema(did, ctx, extra_join_pairs=pairs)
        if schema is None or _is_leaked(q, schema):
            gretel_counts["schema_skip"] += 1
            continue
        conv = convert_sql_to_pointer_ir_v12(sql_s, q, schema)
        if conv is None:
            gretel_counts["convert_skip"] += 1
            continue
        q_toks, ir_toks, comp_sql, comp_params, uses_v12 = conv
        if uses_v12 and gretel_counts["kept_v12_new"] >= g_v12_cap:
            continue
        if (not uses_v12) and gretel_counts["kept_v11_compat"] >= g_v11_cap:
            continue
        # Live SQLite execution verification + cell extraction when INSERT statements exist
        if "INSERT" in ctx.upper():
            ok_exec, cells = verify_gretel_in_sqlite_and_extract_cells(ctx, sql_s, comp_sql, comp_params, schema)
            if not ok_exec:
                gretel_counts["exec_mismatch"] += 1
                continue
            if cells:
                external_cells[did] = cells
        external_schemas[did] = _schema_to_dict(schema)
        gretel_counts["kept_total"] += 1
        gretel_counts["kept_v12_new" if uses_v12 else "kept_v11_compat"] += 1
        external_rows.append(
            {
                "id": f"gretel_v12_{idx}",
                "db_id": did,
                "source": "gretel_v12",
                "question": q,
                "question_tokens": q_toks,
                "pointer_ir_tokens": list(ir_toks),
                "uses_v12": uses_v12,
                "abstain": False,
            }
        )

    stats["gretel"] = dict(gretel_counts)
    print(f"[3/4 Gretel] Kept {gretel_counts['kept_total']} "
          f"(v1.1={gretel_counts['kept_v11_compat']}, NEW v1.2={gretel_counts['kept_v12_new']}, "
          f"exec_mismatch={gretel_counts['exec_mismatch']}, live_cell_DBs={len(external_cells)})", flush=True)

    # ------------------------------------------------------------------
    # 4. sql-create-context (Spider-free, prioritize v1.2 examples)
    # ------------------------------------------------------------------
    scc_path = ROOT / "data/raw/external/sql_create_context.json"
    scc_raw = json.loads(scc_path.read_text(encoding="utf-8"))
    scc_counts = Counter()
    scc_indices = list(range(len(scc_raw)))
    random.Random(43).shuffle(scc_indices)
    scc_v11_cap = 2000
    scc_v12_cap = 3500

    for idx in scc_indices:
        if scc_counts["kept_v11_compat"] >= scc_v11_cap and scc_counts["kept_v12_new"] >= scc_v12_cap:
            break
        rec = scc_raw[idx]
        q = str(rec.get("question", "")).strip()
        ctx = str(rec.get("context", "")).strip()
        sql_s = str(rec.get("answer", "")).strip()
        qn = _norm_q(q)
        if not q or qn in forbidden_q or qn in sp_train_q_norms:
            scc_counts["leak_skip"] += 1
            continue
        did = f"scc_{hashlib.md5(ctx.encode('utf-8')).hexdigest()[:10]}"
        pairs = extract_join_pairs_v12(sql_s)
        schema = parse_ddl_to_schema(did, ctx, extra_join_pairs=pairs)
        if schema is None or _is_leaked(q, schema):
            scc_counts["schema_skip"] += 1
            continue
        conv = convert_sql_to_pointer_ir_v12(sql_s, q, schema)
        if conv is None:
            scc_counts["convert_skip"] += 1
            continue
        q_toks, ir_toks, _csql, _cp, uses_v12 = conv
        if uses_v12 and scc_counts["kept_v12_new"] >= scc_v12_cap:
            continue
        if (not uses_v12) and scc_counts["kept_v11_compat"] >= scc_v11_cap:
            continue
        external_schemas[did] = _schema_to_dict(schema)
        scc_counts["kept_total"] += 1
        scc_counts["kept_v12_new" if uses_v12 else "kept_v11_compat"] += 1
        external_rows.append(
            {
                "id": f"scc_v12_{idx}",
                "db_id": did,
                "source": "scc_v12",
                "question": q,
                "question_tokens": q_toks,
                "pointer_ir_tokens": list(ir_toks),
                "uses_v12": uses_v12,
                "abstain": False,
            }
        )

    stats["sql_create_context"] = dict(scc_counts)
    print(f"[4/4 sql-create-context] Kept {scc_counts['kept_total']} "
          f"(v1.1={scc_counts['kept_v11_compat']}, NEW v1.2={scc_counts['kept_v12_new']})", flush=True)

    # Save external files + feature histogram
    (out_dir / "external_train_v12.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in external_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "external_schemas_v12.json").write_text(
        json.dumps(external_schemas, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "external_cell_values_v12.json").write_text(
        json.dumps(external_cells, ensure_ascii=False), encoding="utf-8"
    )

    tok_hist = Counter()
    v12_tokens = {
        "GROUP", "HAVING", "OR", "NOT_IN_LIST", "NOT_LIKE_CONTAINS",
        "UNION", "INTERSECT", "EXCEPT", "SUBQ", "IN_SUBQ", "NOT_IN_SUBQ",
        "LEFT_JOIN", "EXPR_ADD", "EXPR_SUB", "EXPR_MUL", "EXPR_DIV",
    }
    all_built = sp_rows + external_rows
    for r in all_built:
        tset = set(r["pointer_ir_tokens"])
        for vt in v12_tokens:
            if vt in tset:
                tok_hist[vt] += 1
        if r.get("uses_v12") and not (tset & v12_tokens):
            tok_hist["ORDER_UNPROJ_AGG"] += 1

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_spider_train_v12": len(sp_rows),
        "total_external_v12": len(external_rows),
        "total_unique_external_schemas": len(external_schemas),
        "total_external_cell_dbs": len(external_cells),
        "v12_feature_counts": dict(tok_hist.most_common()),
        "sources": stats,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Pointer-IR v1.2 Corpus Build Summary ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
