"""6-pass deterministic Pointer-IR v1.2 (Tier-1.5) to parameterized SQLite compiler."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from .ir import (
    AbstainIR,
    AbstainReason,
    AggOp,
    ArithOp,
    CompOp,
    CompoundQueryIR,
    HavingPredicate,
    OrderItem,
    ProgramIR,
    QueryIR,
    SelectItem,
    normalize_literal,
)
from .schema import ColumnType, IndexedForeignKey, Schema, quote_ident


class CompileErrorCode(str):
    INVALID_POINTER = "INVALID_POINTER"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    INVALID_LITERAL = "INVALID_LITERAL"
    NO_JOIN_PATH = "NO_JOIN_PATH"
    AMBIGUOUS_JOIN_PATH = "AMBIGUOUS_JOIN_PATH"
    INVALID_ORDER_BY_AGG = "INVALID_ORDER_BY_AGG"
    INVALID_LIMIT = "INVALID_LIMIT"
    POLICY_VIOLATION = "POLICY_VIOLATION"


class CompileError(ValueError):
    """Typed deterministic compiler failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CompiledQuery:
    """Result of compiling a ProgramIR into parameterized read-only SQLite SQL."""

    abstained: bool
    abstain_reason: Optional[AbstainReason] = None
    sql: Optional[str] = None
    params: Tuple[Union[int, float, str], ...] = ()
    requires_order: bool = False
    tables_used: Tuple[str, ...] = ()
    join_fks_used: Tuple[int, ...] = ()


_FORBIDDEN_SQL_KEYWORDS_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)

_OP_SQL = {
    CompOp.EQ: "=",
    CompOp.NEQ: "!=",
    CompOp.LT: "<",
    CompOp.LTE: "<=",
    CompOp.GT: ">",
    CompOp.GTE: ">=",
    CompOp.LIKE_CONTAINS: "LIKE",
    CompOp.LIKE_PREFIX: "LIKE",
    CompOp.LIKE_SUFFIX: "LIKE",
    CompOp.NOT_LIKE_CONTAINS: "NOT LIKE",
}

_ARITH_SQL = {
    ArithOp.ADD: "+",
    ArithOp.SUB: "-",
    ArithOp.MUL: "*",
    ArithOp.DIV: "/",
}


def validate_readonly_sql_policy(sql: str) -> None:
    """Pass 6: Independent single-statement read-only SELECT policy gate."""
    stripped = sql.strip()
    if not stripped:
        raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Empty SQL string.")
    sanitized = _strip_quoted_segments(stripped).strip()
    if sanitized.endswith(";"):
        sanitized = sanitized[:-1].strip()
    if ";" in sanitized:
        raise CompileError(
            CompileErrorCode.POLICY_VIOLATION,
            "Multiple SQL statements are prohibited.",
        )
    if not re.match(r"^\s*SELECT\b", sanitized, re.IGNORECASE):
        raise CompileError(
            CompileErrorCode.POLICY_VIOLATION,
            "Only read-only SELECT statements are allowed.",
        )
    m = _FORBIDDEN_SQL_KEYWORDS_RE.search(sanitized)
    if m:
        raise CompileError(
            CompileErrorCode.POLICY_VIOLATION,
            f"Forbidden SQL keyword detected: {m.group(1)}",
        )


def _strip_quoted_segments(sql: str) -> str:
    """Strip single/double-quoted segments as well as -- and /* */ SQL comments before policy scanning."""
    out: List[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            out.append(" ")
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _synthesize_join_tree(
    schema: Schema,
    required_tables: Set[int],
    via_tables: Sequence[int],
    via_fks: Sequence[int],
    left_join_tables: Sequence[int] = (),
) -> Tuple[int, List[Tuple[int, IndexedForeignKey, bool]]]:
    """
    Pass 3: Exact minimum-edge Steiner tree over the undirected FK graph (|V| <= 12).
    Returns (root_table_idx, ordered list of (joined_table_idx, fk_edge, is_left_join)).
    Raises NO_JOIN_PATH or AMBIGUOUS_JOIN_PATH when disconnected or non-unique.
    """
    left_set: Set[int] = set(left_join_tables)
    terminals: Set[int] = set(required_tables) | set(via_tables) | left_set
    explicit_fk_set: Set[int] = set(via_fks)

    for fk_idx in explicit_fk_set:
        if not (0 <= fk_idx < len(schema.indexed_foreign_keys)):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"FK pointer @FK{fk_idx} out of bounds.",
            )
        fk = schema.indexed_foreign_keys[fk_idx]
        terminals.add(fk.from_table_index)
        terminals.add(fk.to_table_index)

    if not terminals:
        if schema.num_tables == 1:
            return 0, []
        raise CompileError(
            CompileErrorCode.AMBIGUOUS_JOIN_PATH,
            "Query references no tables on a multi-table schema; specify VIA @T<idx>.",
        )

    if len(terminals) == 1:
        return next(iter(terminals)), []

    all_fks = list(schema.indexed_foreign_keys)
    candidate_fks = [
        fk for fk in all_fks if fk.from_table_index != fk.to_table_index
    ]

    best_trees: List[Tuple[int, ...]] = []
    min_edges: Optional[int] = None

    forced_fks = [fk for fk in candidate_fks if fk.index in explicit_fk_set]
    optional_fks = [fk for fk in candidate_fks if fk.index not in explicit_fk_set]

    if not _is_acyclic(forced_fks):
        raise CompileError(
            CompileErrorCode.AMBIGUOUS_JOIN_PATH,
            "Explicit VIA @FK pointers form a cycle.",
        )

    start_k = max(len(terminals) - 1, len(forced_fks))
    max_k = min(schema.num_tables - 1, len(candidate_fks))

    for k in range(start_k, max_k + 1):
        need_opt = k - len(forced_fks)
        if need_opt < 0 or need_opt > len(optional_fks):
            continue
        found_at_k: List[Tuple[int, ...]] = []
        for combo in combinations(optional_fks, need_opt):
            edges = forced_fks + list(combo)
            if _is_valid_steiner_tree(edges, terminals):
                sig = tuple(sorted(e.index for e in edges))
                found_at_k.append(sig)
                if len(found_at_k) > 1:
                    break
        if found_at_k:
            min_edges = k
            best_trees = found_at_k
            break

    if not best_trees or min_edges is None:
        names = sorted(schema.get_table(t).name for t in terminals)
        raise CompileError(
            CompileErrorCode.NO_JOIN_PATH,
            f"No foreign-key join path connects tables {names}.",
        )

    if len(best_trees) > 1:
        names = sorted(schema.get_table(t).name for t in terminals)
        raise CompileError(
            CompileErrorCode.AMBIGUOUS_JOIN_PATH,
            f"Multiple minimum-length FK join paths connect tables {names}; disambiguate with VIA @T* or @FK*.",
        )

    chosen_fk_indices = set(best_trees[0])
    chosen_fks = [fk for fk in candidate_fks if fk.index in chosen_fk_indices]

    # Prefer a non-LEFT_JOIN table as the FROM root when LEFT JOIN tables are present
    non_left_req = required_tables - left_set
    non_left_term = terminals - left_set
    if non_left_req:
        root = min(non_left_req)
    elif non_left_term:
        root = min(non_left_term)
    elif required_tables:
        root = min(required_tables)
    else:
        root = min(terminals)

    adj: Dict[int, List[Tuple[int, IndexedForeignKey]]] = {}
    for fk in chosen_fks:
        adj.setdefault(fk.from_table_index, []).append((fk.to_table_index, fk))
        adj.setdefault(fk.to_table_index, []).append((fk.from_table_index, fk))
    for nbrs in adj.values():
        nbrs.sort(key=lambda pair: (pair[0], pair[1].index))

    visited: Set[int] = {root}
    queue: deque[Tuple[int, bool]] = deque([(root, False)])
    join_plan: List[Tuple[int, IndexedForeignKey, bool]] = []
    while queue:
        curr, parent_is_left = queue.popleft()
        for nxt, fk in adj.get(curr, ()):
            if nxt not in visited:
                visited.add(nxt)
                is_left = parent_is_left or (nxt in left_set)
                join_plan.append((nxt, fk, is_left))
                queue.append((nxt, is_left))

    return root, join_plan


def _is_acyclic(edges: Sequence[IndexedForeignKey]) -> bool:
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for e in edges:
        ra, rb = find(e.from_table_index), find(e.to_table_index)
        if ra == rb:
            return False
        parent[ra] = rb
    return True


def _is_valid_steiner_tree(edges: Sequence[IndexedForeignKey], terminals: Set[int]) -> bool:
    if not _is_acyclic(edges):
        return False
    nodes: Set[int] = set()
    adj: Dict[int, List[int]] = {}
    for e in edges:
        u, v = e.from_table_index, e.to_table_index
        nodes.add(u)
        nodes.add(v)
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    if not terminals.issubset(nodes):
        return False
    if len(edges) != len(nodes) - 1:
        return False
    start = next(iter(terminals))
    seen: Set[int] = {start}
    q: deque[int] = deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == len(nodes)


def _qualify_col(schema: Schema, col_index: int) -> str:
    col = schema.get_column(col_index)
    return f"{quote_ident(col.table_name)}.{quote_ident(col.name)}"


def _render_simple_operand(
    agg: AggOp,
    col_index: Optional[int],
    schema: Schema,
    required_tables: Set[int],
    require_numeric: bool = False,
) -> Tuple[str, bool, Optional[int]]:
    """
    Validate and render a simple operand (`COUNT_ALL` or `agg @C*`).
    Returns `(sql_expr, is_aggregate, bare_col_idx_or_none)`.
    """
    if agg == AggOp.COUNT_ALL:
        return "COUNT(*)", True, None

    if col_index is None or not (0 <= col_index < schema.num_columns):
        raise CompileError(
            CompileErrorCode.INVALID_POINTER,
            f"Column pointer @C{col_index} out of bounds.",
        )
    col = schema.get_column(col_index)
    required_tables.add(col.table_index)
    qcol = _qualify_col(schema, col_index)

    if agg == AggOp.NONE:
        if require_numeric and not col.col_type.is_numeric():
            raise CompileError(
                CompileErrorCode.TYPE_MISMATCH,
                f"Arithmetic requires numeric column, got {col.table_name}.{col.name} ({col.col_type.value}).",
            )
        return qcol, False, col_index

    if agg in (AggOp.SUM, AggOp.AVG) and not col.col_type.is_numeric():
        raise CompileError(
            CompileErrorCode.TYPE_MISMATCH,
            f"Cannot apply {agg.value} to non-numeric column {col.table_name}.{col.name} ({col.col_type.value}).",
        )
    if agg in (AggOp.MIN, AggOp.MAX):
        if require_numeric and not col.col_type.is_numeric():
            raise CompileError(
                CompileErrorCode.TYPE_MISMATCH,
                f"Arithmetic on {agg.value} requires numeric column, got {col.table_name}.{col.name} ({col.col_type.value}).",
            )
        if not col.col_type.is_comparable():
            raise CompileError(
                CompileErrorCode.TYPE_MISMATCH,
                f"Cannot apply {agg.value} to non-comparable column {col.table_name}.{col.name} ({col.col_type.value}).",
            )

    if agg == AggOp.COUNT_DISTINCT:
        return f"COUNT(DISTINCT {qcol})", True, None
    return f"{agg.value}({qcol})", True, None


def _compile_query_block(
    program: QueryIR,
    schema: Schema,
    question_tokens: Sequence[str],
    params: List[Union[int, float, str]],
    is_subquery: bool = False,
) -> Tuple[str, bool, List[str], List[int]]:
    """Compile a single QueryIR block (appending bind params in exact SQL order)."""
    if not program.select_items:
        raise CompileError(CompileErrorCode.INVALID_POINTER, "SELECT clause cannot be empty.")
    if is_subquery and len(program.select_items) != 1:
        raise CompileError(
            CompileErrorCode.POLICY_VIOLATION,
            f"Subquery must project exactly 1 column, got {len(program.select_items)}.",
        )

    required_tables: Set[int] = set()

    for t_idx in program.via_tables:
        if not (0 <= t_idx < schema.num_tables):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"VIA table pointer @T{t_idx} out of bounds.",
            )
    for t_idx in program.left_join_tables:
        if not (0 <= t_idx < schema.num_tables):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"LEFT_JOIN table pointer @T{t_idx} out of bounds.",
            )

    has_aggregate = False
    bare_select_col_indices: List[int] = []
    select_exprs: List[str] = []
    select_aliases: List[Optional[str]] = []

    for idx, item in enumerate(program.select_items):
        if item.arith_op is not None:
            if item.rhs_agg is None:
                raise CompileError(CompileErrorCode.INVALID_POINTER, "Arithmetic item missing rhs_agg.")
            lhs_sql, lhs_is_agg, lhs_bare = _render_simple_operand(
                item.agg, item.col_index, schema, required_tables, require_numeric=True
            )
            rhs_sql, rhs_is_agg, rhs_bare = _render_simple_operand(
                item.rhs_agg, item.rhs_col_index, schema, required_tables, require_numeric=True
            )
            if lhs_is_agg or rhs_is_agg:
                has_aggregate = True
            if lhs_bare is not None:
                bare_select_col_indices.append(lhs_bare)
            if rhs_bare is not None:
                bare_select_col_indices.append(rhs_bare)
            alias = f"agg_{idx}"
            if item.arith_op == ArithOp.DIV:
                expr_sql = f"(CAST({lhs_sql} AS REAL) / {rhs_sql})"
            else:
                expr_sql = f"({lhs_sql} {_ARITH_SQL[item.arith_op]} {rhs_sql})"
            select_exprs.append(f"{expr_sql} AS {quote_ident(alias)}")
            select_aliases.append(alias)
            continue

        expr_sql, is_agg, bare_col = _render_simple_operand(
            item.agg, item.col_index, schema, required_tables, require_numeric=False
        )
        if is_agg:
            has_aggregate = True
            alias = f"agg_{idx}"
            select_exprs.append(f"{expr_sql} AS {quote_ident(alias)}")
            select_aliases.append(alias)
        else:
            assert bare_col is not None
            bare_select_col_indices.append(bare_col)
            select_exprs.append(expr_sql)
            select_aliases.append(None)

    # Validate WHERE predicates and resolve bound parameters (including subqueries)
    where_parts: List[Tuple[str, str]] = []  # (connector, clause_sql)
    subquery_tables_used: List[str] = []
    subquery_fks_used: List[int] = []

    for pred in program.predicates:
        if not (0 <= pred.col_index < schema.num_columns):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"WHERE column pointer @C{pred.col_index} out of bounds.",
            )
        col = schema.get_column(pred.col_index)
        required_tables.add(col.table_index)
        qcol = _qualify_col(schema, pred.col_index)
        conn = "OR" if pred.connector == "OR" else "AND"

        if pred.op == CompOp.IS_NULL:
            where_parts.append((conn, f"{qcol} IS NULL"))
        elif pred.op == CompOp.IS_NOT_NULL:
            where_parts.append((conn, f"{qcol} IS NOT NULL"))
        elif pred.op.is_set_subq():
            if is_subquery:
                raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Nested subqueries (depth > 1) prohibited.")
            if pred.subquery is None:
                raise CompileError(CompileErrorCode.INVALID_POINTER, f"{pred.op.value} missing subquery.")
            sub_sql, _sub_ord, sub_tbls, sub_fks = _compile_query_block(
                pred.subquery, schema, question_tokens, params, is_subquery=True
            )
            subquery_tables_used.extend(sub_tbls)
            subquery_fks_used.extend(sub_fks)
            kw = "IN" if pred.op == CompOp.IN_SUBQ else "NOT IN"
            where_parts.append((conn, f"{qcol} {kw} (\n{sub_sql}\n)"))
        elif pred.subquery is not None:
            if is_subquery:
                raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Nested subqueries (depth > 1) prohibited.")
            if not pred.op.is_scalar_comp():
                raise CompileError(CompileErrorCode.TYPE_MISMATCH, f"Scalar subquery invalid for {pred.op.value}.")
            if pred.op in (CompOp.LT, CompOp.LTE, CompOp.GT, CompOp.GTE) and not col.col_type.is_comparable():
                raise CompileError(
                    CompileErrorCode.TYPE_MISMATCH,
                    f"Range operator {pred.op.value} invalid for column {col.name} ({col.col_type.value}).",
                )
            sub_sql, _sub_ord, sub_tbls, sub_fks = _compile_query_block(
                pred.subquery, schema, question_tokens, params, is_subquery=True
            )
            subquery_tables_used.extend(sub_tbls)
            subquery_fks_used.extend(sub_fks)
            where_parts.append((conn, f"{qcol} {_OP_SQL[pred.op]} (\n{sub_sql}\n)"))
        elif pred.op.is_like():
            if col.col_type != ColumnType.TEXT:
                raise CompileError(
                    CompileErrorCode.TYPE_MISMATCH,
                    f"Operator {pred.op.value} requires TEXT column, got {col.col_type.value} ({col.name}).",
                )
            if len(pred.values) != 1:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, "LIKE requires exactly 1 literal.")
            try:
                bound = normalize_literal(pred.values[0], question_tokens, col.col_type, op=pred.op)
            except ValueError as exc:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
            where_parts.append((conn, f"{qcol} {_OP_SQL[pred.op]} ?"))
            params.append(bound)
        elif pred.op.is_list():
            if not pred.values:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, f"{pred.op.value} requires >= 1 value.")
            placeholders: List[str] = []
            for lit in pred.values:
                try:
                    bound = normalize_literal(lit, question_tokens, col.col_type, op=pred.op)
                except ValueError as exc:
                    raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
                params.append(bound)
                placeholders.append("?")
            kw = "IN" if pred.op == CompOp.IN_LIST else "NOT IN"
            where_parts.append((conn, f"{qcol} {kw} ({', '.join(placeholders)})"))
        else:
            if pred.op in (CompOp.LT, CompOp.LTE, CompOp.GT, CompOp.GTE) and not col.col_type.is_comparable():
                raise CompileError(
                    CompileErrorCode.TYPE_MISMATCH,
                    f"Range operator {pred.op.value} invalid for column {col.name} ({col.col_type.value}).",
                )
            if len(pred.values) != 1:
                raise CompileError(
                    CompileErrorCode.INVALID_LITERAL,
                    f"Operator {pred.op.value} requires exactly 1 literal.",
                )
            try:
                bound = normalize_literal(pred.values[0], question_tokens, col.col_type, op=pred.op)
            except ValueError as exc:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
            collate = " COLLATE NOCASE" if col.col_type == ColumnType.TEXT and pred.op in (CompOp.EQ, CompOp.NEQ) else ""
            where_parts.append((conn, f"{qcol} {_OP_SQL[pred.op]} ?{collate}"))
            params.append(bound)

    # Pass 4a: Explicit or implicit GROUP BY
    group_by_cols: List[int] = []
    has_order_agg = any(o.agg is not None and o.agg != AggOp.NONE for o in program.order_by)
    if program.group_by:
        seen_gb: Set[int] = set()
        for c_idx in program.group_by:
            if not (0 <= c_idx < schema.num_columns):
                raise CompileError(
                    CompileErrorCode.INVALID_POINTER,
                    f"GROUP BY column pointer @C{c_idx} out of bounds.",
                )
            col = schema.get_column(c_idx)
            required_tables.add(col.table_index)
            if c_idx not in seen_gb:
                seen_gb.add(c_idx)
                group_by_cols.append(c_idx)
    elif (has_aggregate or bool(program.having) or has_order_agg) and bare_select_col_indices:
        seen_gb = set()
        for c_idx in bare_select_col_indices:
            if c_idx not in seen_gb:
                seen_gb.add(c_idx)
                group_by_cols.append(c_idx)

    # Pass 4b: HAVING predicates (bound params come AFTER WHERE and BEFORE LIMIT)
    having_parts: List[Tuple[str, str]] = []
    for h in program.having:
        if not h.op.is_scalar_comp():
            raise CompileError(CompileErrorCode.TYPE_MISMATCH, f"HAVING requires scalar comp op, got {h.op.value}.")
        h_expr, _is_agg, _bare = _render_simple_operand(
            h.agg, h.col_index, schema, required_tables, require_numeric=False
        )
        if h.agg in (AggOp.COUNT_ALL, AggOp.COUNT, AggOp.COUNT_DISTINCT):
            target_type = ColumnType.INT
        elif h.agg in (AggOp.SUM, AggOp.AVG):
            target_type = ColumnType.REAL
        else:
            assert h.col_index is not None
            target_type = schema.get_column(h.col_index).col_type
        try:
            bound = normalize_literal(h.value, question_tokens, target_type, op=h.op)
        except ValueError as exc:
            # Allow float comparison against COUNT if needed
            if target_type == ColumnType.INT:
                try:
                    bound = normalize_literal(h.value, question_tokens, ColumnType.REAL, op=h.op)
                except ValueError:
                    raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
            else:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
        conn = "OR" if h.connector == "OR" else "AND"
        having_parts.append((conn, f"{h_expr} {_OP_SQL[h.op]} ?"))
        params.append(bound)

    # Pass 4c: ORDER BY validation (supports @SEL_*, @C*, and v1.2 unprojected aggregates)
    order_clauses: List[str] = []
    for o_item in program.order_by:
        if o_item.agg is not None and o_item.agg != AggOp.NONE:
            agg_sql, _is_agg, _bare = _render_simple_operand(
                o_item.agg, o_item.col_index, schema, required_tables, require_numeric=False
            )
            order_clauses.append(f"{agg_sql} {o_item.direction.value}")
        elif o_item.select_index is not None:
            if not (0 <= o_item.select_index < len(program.select_items)):
                raise CompileError(
                    CompileErrorCode.INVALID_POINTER,
                    f"ORDER BY @SEL_{o_item.select_index} out of bounds.",
                )
            alias = select_aliases[o_item.select_index]
            target_expr = quote_ident(alias) if alias else select_exprs[o_item.select_index]
            order_clauses.append(f"{target_expr} {o_item.direction.value}")
        elif o_item.col_index is not None:
            if not (0 <= o_item.col_index < schema.num_columns):
                raise CompileError(
                    CompileErrorCode.INVALID_POINTER,
                    f"ORDER BY column pointer @C{o_item.col_index} out of bounds.",
                )
            col = schema.get_column(o_item.col_index)
            required_tables.add(col.table_index)
            if has_aggregate and not program.group_by and o_item.col_index not in group_by_cols:
                raise CompileError(
                    CompileErrorCode.INVALID_ORDER_BY_AGG,
                    f"ORDER BY column {col.table_name}.{col.name} must appear in GROUP BY when aggregating; use @SEL_<idx> to sort by an aggregate.",
                )
            order_clauses.append(f"{_qualify_col(schema, o_item.col_index)} {o_item.direction.value}")
        else:
            raise CompileError(CompileErrorCode.INVALID_POINTER, "ORDER BY item missing target.")

    # Validate LIMIT
    limit_val: Optional[int] = None
    if program.limit is not None:
        try:
            raw_limit = normalize_literal(program.limit, question_tokens, ColumnType.INT)
        except ValueError as exc:
            raise CompileError(CompileErrorCode.INVALID_LIMIT, str(exc)) from exc
        if not isinstance(raw_limit, int) or raw_limit < 1:
            raise CompileError(
                CompileErrorCode.INVALID_LIMIT,
                f"LIMIT must be a positive integer, got {raw_limit!r}.",
            )
        limit_val = raw_limit

    # --- Pass 3: FK-graph join synthesis ---
    root_table_idx, join_plan = _synthesize_join_tree(
        schema=schema,
        required_tables=required_tables,
        via_tables=program.via_tables,
        via_fks=program.via_fks,
        left_join_tables=program.left_join_tables,
    )

    # --- Pass 5: Parameterized SQLite emission ---
    select_kw = "SELECT DISTINCT" if program.distinct else "SELECT"
    sql_parts: List[str] = [
        f"{select_kw} {', '.join(select_exprs)}",
        f"FROM {quote_ident(schema.get_table(root_table_idx).name)}",
    ]

    tables_used: List[str] = [schema.get_table(root_table_idx).name]
    join_fks_used: List[int] = []
    for joined_t_idx, fk, is_left in join_plan:
        joined_name = schema.get_table(joined_t_idx).name
        tables_used.append(joined_name)
        join_fks_used.append(fk.index)
        left_ref = f"{quote_ident(fk.from_table)}.{quote_ident(fk.from_column)}"
        right_ref = f"{quote_ident(fk.to_table)}.{quote_ident(fk.to_column)}"
        join_kw = "LEFT JOIN" if is_left else "INNER JOIN"
        sql_parts.append(f"{join_kw} {quote_ident(joined_name)} ON {left_ref} = {right_ref}")

    if where_parts:
        w_str = where_parts[0][1]
        for conn, clause in where_parts[1:]:
            w_str += f" {conn} {clause}"
        sql_parts.append("WHERE " + w_str)

    if group_by_cols:
        gb_sql = ", ".join(_qualify_col(schema, c_idx) for c_idx in group_by_cols)
        sql_parts.append(f"GROUP BY {gb_sql}")

    if having_parts:
        h_str = having_parts[0][1]
        for conn, clause in having_parts[1:]:
            h_str += f" {conn} {clause}"
        sql_parts.append("HAVING " + h_str)

    if order_clauses:
        sql_parts.append("ORDER BY " + ", ".join(order_clauses))

    if limit_val is not None:
        sql_parts.append("LIMIT ?")
        params.append(limit_val)

    for t in subquery_tables_used:
        if t not in tables_used:
            tables_used.append(t)
    join_fks_used.extend(subquery_fks_used)

    return "\n".join(sql_parts), bool(order_clauses), tables_used, join_fks_used


def compile_ir(
    program: ProgramIR,
    schema: Schema,
    question_tokens: Sequence[str],
) -> CompiledQuery:
    """Compile a validated ProgramIR into parameterized, read-only SQLite SQL."""
    if isinstance(program, AbstainIR):
        return CompiledQuery(abstained=True, abstain_reason=program.reason)

    params: List[Union[int, float, str]] = []

    if isinstance(program, CompoundQueryIR):
        if len(program.left.select_items) != len(program.right.select_items):
            raise CompileError(
                CompileErrorCode.POLICY_VIOLATION,
                f"Compound {program.op.value} requires matching SELECT column counts "
                f"({len(program.left.select_items)} vs {len(program.right.select_items)}).",
            )
        if program.left.order_by or program.left.limit is not None:
            raise CompileError(
                CompileErrorCode.POLICY_VIOLATION,
                f"SQLite does not permit ORDER BY / LIMIT on the left branch of {program.op.value}.",
            )
        left_sql, left_ord, left_tbls, left_fks = _compile_query_block(
            program.left, schema, question_tokens, params, is_subquery=False
        )
        right_sql, right_ord, right_tbls, right_fks = _compile_query_block(
            program.right, schema, question_tokens, params, is_subquery=False
        )
        sql = f"{left_sql}\n{program.op.value}\n{right_sql};"
        validate_readonly_sql_policy(sql)
        tables_used = list(left_tbls)
        for t in right_tbls:
            if t not in tables_used:
                tables_used.append(t)
        return CompiledQuery(
            abstained=False,
            sql=sql,
            params=tuple(params),
            requires_order=(left_ord or right_ord),
            tables_used=tuple(tables_used),
            join_fks_used=tuple(left_fks + right_fks),
        )

    if not isinstance(program, QueryIR):
        raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Unsupported IR program type.")

    block_sql, req_ord, tables_used, join_fks_used = _compile_query_block(
        program, schema, question_tokens, params, is_subquery=False
    )
    sql = block_sql + ";"
    validate_readonly_sql_policy(sql)

    return CompiledQuery(
        abstained=False,
        sql=sql,
        params=tuple(params),
        requires_order=req_ord,
        tables_used=tuple(tables_used),
        join_fks_used=tuple(join_fks_used),
    )
