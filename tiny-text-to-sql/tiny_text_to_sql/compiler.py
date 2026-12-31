"""6-pass deterministic Pointer-IR to parameterized SQLite compiler."""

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
    CompOp,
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
}


def validate_readonly_sql_policy(sql: str) -> None:
    """Pass 6: Independent single-statement read-only SELECT policy gate."""
    stripped = sql.strip()
    if not stripped:
        raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Empty SQL string.")
    # Strip quoted literals/identifiers and SQL comments first, then allow at most one trailing semicolon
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
        # Line comment -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            out.append(" ")
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
        # Block comment /* ... */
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
) -> Tuple[int, List[Tuple[int, IndexedForeignKey]]]:
    """
    Pass 3: Exact minimum-edge Steiner tree over the undirected FK graph (|V| <= 12).
    Returns (root_table_idx, ordered list of (joined_table_idx, fk_edge)).
    Raises NO_JOIN_PATH or AMBIGUOUS_JOIN_PATH when disconnected or non-unique.
    """
    terminals: Set[int] = set(required_tables) | set(via_tables)
    explicit_fk_set: Set[int] = set(via_fks)

    # Validate explicit FK pointers and include their endpoints as terminals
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
        # e.g., SELECT COUNT(*) with no columns referenced: pick @T0 only if single-table schema
        if schema.num_tables == 1:
            return 0, []
        raise CompileError(
            CompileErrorCode.AMBIGUOUS_JOIN_PATH,
            "Query references no tables on a multi-table schema; specify VIA @T<idx>.",
        )

    if len(terminals) == 1:
        return next(iter(terminals)), []

    # Build undirected edge list (each FK is an edge; parallel FKs are distinct edges!)
    all_fks = list(schema.indexed_foreign_keys)
    # Remove self-loops from join synthesis unless explicitly requested
    candidate_fks = [
        fk for fk in all_fks if fk.from_table_index != fk.to_table_index
    ]

    # Exact minimum Steiner tree search by edge count k from |terminals|-1 up to |V|-1
    # Because |V| <= 12, small-k BFS over spanning trees of induced subsets is exact and fast (<1 ms).
    best_trees: List[Tuple[int, ...]] = []
    min_edges: Optional[int] = None

    # Enumerate valid connected acyclic edge sets containing all terminals & explicit_fk_set.
    # Bound edge count to at most schema.num_tables - 1.
    forced_fks = [fk for fk in candidate_fks if fk.index in explicit_fk_set]
    optional_fks = [fk for fk in candidate_fks if fk.index not in explicit_fk_set]

    # Check forced FKs don't already contain a cycle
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
                    # Already ambiguous at minimum edge count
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

    # Deterministic BFS ordering starting from lowest table index in required_tables (or terminals)
    root = min(required_tables) if required_tables else min(terminals)
    adj: Dict[int, List[Tuple[int, IndexedForeignKey]]] = {}
    for fk in chosen_fks:
        adj.setdefault(fk.from_table_index, []).append((fk.to_table_index, fk))
        adj.setdefault(fk.to_table_index, []).append((fk.from_table_index, fk))
    for nbrs in adj.values():
        nbrs.sort(key=lambda pair: (pair[0], pair[1].index))

    visited: Set[int] = {root}
    queue: deque[int] = deque([root])
    join_plan: List[Tuple[int, IndexedForeignKey]] = []
    while queue:
        curr = queue.popleft()
        for nxt, fk in adj.get(curr, ()):
            if nxt not in visited:
                visited.add(nxt)
                join_plan.append((nxt, fk))
                queue.append(nxt)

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
    # Tree must be a single connected component: |E| == |V| - 1 and BFS reaches all nodes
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


def compile_ir(
    program: ProgramIR,
    schema: Schema,
    question_tokens: Sequence[str],
) -> CompiledQuery:
    """Compile a validated ProgramIR into parameterized, read-only SQLite SQL."""
    if isinstance(program, AbstainIR):
        return CompiledQuery(abstained=True, abstain_reason=program.reason)

    if not isinstance(program, QueryIR):
        raise CompileError(CompileErrorCode.POLICY_VIOLATION, "Unsupported IR program type.")

    # --- Pass 1 & 2: Pointer bounds, type & operator validation ---
    if not program.select_items:
        raise CompileError(CompileErrorCode.INVALID_POINTER, "SELECT clause cannot be empty.")

    required_tables: Set[int] = set()

    for t_idx in program.via_tables:
        if not (0 <= t_idx < schema.num_tables):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"VIA table pointer @T{t_idx} out of bounds.",
            )

    has_aggregate = False
    bare_select_col_indices: List[int] = []
    select_exprs: List[str] = []
    select_aliases: List[Optional[str]] = []

    for idx, item in enumerate(program.select_items):
        if item.agg == AggOp.COUNT_ALL:
            has_aggregate = True
            alias = f"agg_{idx}"
            select_exprs.append(f"COUNT(*) AS {quote_ident(alias)}")
            select_aliases.append(alias)
            continue

        if item.col_index is None or not (0 <= item.col_index < schema.num_columns):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"SELECT column pointer @C{item.col_index} out of bounds.",
            )
        col = schema.get_column(item.col_index)
        required_tables.add(col.table_index)
        qcol = _qualify_col(schema, item.col_index)

        if item.agg == AggOp.NONE:
            bare_select_col_indices.append(item.col_index)
            select_exprs.append(qcol)
            select_aliases.append(None)
        else:
            has_aggregate = True
            if item.agg in (AggOp.SUM, AggOp.AVG) and not col.col_type.is_numeric():
                raise CompileError(
                    CompileErrorCode.TYPE_MISMATCH,
                    f"Cannot apply {item.agg.value} to non-numeric column {col.table_name}.{col.name} ({col.col_type.value}).",
                )
            if item.agg in (AggOp.MIN, AggOp.MAX) and not col.col_type.is_comparable():
                raise CompileError(
                    CompileErrorCode.TYPE_MISMATCH,
                    f"Cannot apply {item.agg.value} to non-comparable column {col.table_name}.{col.name} ({col.col_type.value}).",
                )
            alias = f"agg_{idx}"
            if item.agg == AggOp.COUNT_DISTINCT:
                select_exprs.append(f"COUNT(DISTINCT {qcol}) AS {quote_ident(alias)}")
            else:
                select_exprs.append(f"{item.agg.value}({qcol}) AS {quote_ident(alias)}")
            select_aliases.append(alias)

    # Validate WHERE predicates and resolve bound parameters
    where_clauses: List[str] = []
    params: List[Union[int, float, str]] = []

    for pred in program.predicates:
        if not (0 <= pred.col_index < schema.num_columns):
            raise CompileError(
                CompileErrorCode.INVALID_POINTER,
                f"WHERE column pointer @C{pred.col_index} out of bounds.",
            )
        col = schema.get_column(pred.col_index)
        required_tables.add(col.table_index)
        qcol = _qualify_col(schema, pred.col_index)

        if pred.op == CompOp.IS_NULL:
            where_clauses.append(f"{qcol} IS NULL")
        elif pred.op == CompOp.IS_NOT_NULL:
            where_clauses.append(f"{qcol} IS NOT NULL")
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
            where_clauses.append(f"{qcol} LIKE ?")
            params.append(bound)
        elif pred.op == CompOp.IN_LIST:
            if not pred.values:
                raise CompileError(CompileErrorCode.INVALID_LITERAL, "IN_LIST requires >= 1 value.")
            placeholders: List[str] = []
            for lit in pred.values:
                try:
                    bound = normalize_literal(lit, question_tokens, col.col_type, op=pred.op)
                except ValueError as exc:
                    raise CompileError(CompileErrorCode.INVALID_LITERAL, str(exc)) from exc
                params.append(bound)
                placeholders.append("?")
            where_clauses.append(f"{qcol} IN ({', '.join(placeholders)})")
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
            where_clauses.append(f"{qcol} {_OP_SQL[pred.op]} ?{collate}")
            params.append(bound)

    # Pass 4: Implicit GROUP BY & ORDER BY validation
    group_by_cols: List[int] = []
    if has_aggregate and bare_select_col_indices:
        # Preserve canonical select order, deduplicating
        seen_gb: Set[int] = set()
        for c_idx in bare_select_col_indices:
            if c_idx not in seen_gb:
                seen_gb.add(c_idx)
                group_by_cols.append(c_idx)

    order_clauses: List[str] = []
    for o_item in program.order_by:
        if o_item.select_index is not None:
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
            if has_aggregate and o_item.col_index not in group_by_cols:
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
    )

    # --- Pass 5: Parameterized SQLite emission ---
    select_kw = "SELECT DISTINCT" if program.distinct else "SELECT"
    sql_parts: List[str] = [
        f"{select_kw} {', '.join(select_exprs)}",
        f"FROM {quote_ident(schema.get_table(root_table_idx).name)}",
    ]

    tables_used: List[str] = [schema.get_table(root_table_idx).name]
    join_fks_used: List[int] = []
    for joined_t_idx, fk in join_plan:
        joined_name = schema.get_table(joined_t_idx).name
        tables_used.append(joined_name)
        join_fks_used.append(fk.index)
        left_ref = f"{quote_ident(fk.from_table)}.{quote_ident(fk.from_column)}"
        right_ref = f"{quote_ident(fk.to_table)}.{quote_ident(fk.to_column)}"
        sql_parts.append(f"INNER JOIN {quote_ident(joined_name)} ON {left_ref} = {right_ref}")

    if where_clauses:
        sql_parts.append("WHERE " + " AND ".join(where_clauses))

    if group_by_cols:
        gb_sql = ", ".join(_qualify_col(schema, c_idx) for c_idx in group_by_cols)
        sql_parts.append(f"GROUP BY {gb_sql}")

    if order_clauses:
        sql_parts.append("ORDER BY " + ", ".join(order_clauses))

    if limit_val is not None:
        sql_parts.append("LIMIT ?")
        params.append(limit_val)

    sql = "\n".join(sql_parts) + ";"

    # --- Pass 6: Policy gate ---
    validate_readonly_sql_policy(sql)

    return CompiledQuery(
        abstained=False,
        sql=sql,
        params=tuple(params),
        requires_order=bool(order_clauses),
        tables_used=tuple(tables_used),
        join_fks_used=tuple(join_fks_used),
    )
