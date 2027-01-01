"""
Incremental EBNF grammar + schema/type state-machine mask for Pointer-IR v1.1 & v1.2 (Tier-1.5) decoding.

Guarantees 100% syntactically valid (and optionally type-valid) Pointer-IR token sequences
for neural decoders (P1-P3 / H9 / H10 / H11) and heuristic baselines (P0), supporting both
compact `LIT_SPAN(s,e)` and factorized `LIT_SPAN`, `s`, `e` autoregressive decoding modes.

When `allow_v12=False`, enforces the exact legacy v1.1 Tier-1 grammar (bit-for-bit compatible
with all 54-token v1.0/v1.1 checkpoints). When `allow_v12=True`, enables all 17 v1.2 Tier-1.5
tokens (`GROUP`, `HAVING`, `OR`, `NOT_IN_LIST`, `NOT_LIKE_CONTAINS`, `UNION`, `INTERSECT`,
`EXCEPT`, `SUBQ`, `IN_SUBQ`, `NOT_IN_SUBQ`, `END_SUBQ`, `LEFT_JOIN`, `EXPR_ADD/SUB/MUL/DIV`)
plus unprojected aggregates in `ORDER`, while mathematically guaranteeing:
  - Subquery depth <= 1 and exactly 1 projected column in subqueries
  - Balanced `END_SUBQ`
  - Matching projected column counts across `UNION`/`INTERSECT`/`EXCEPT`
  - No `ORDER BY` / `LIMIT` on the left branch of a compound set operation (SQLite rule)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

from .ir import parse_ir
from .schema import ColumnType, Schema


CLAUSE_HEADERS = ("SELECT", "SELECT_DISTINCT", "VIA", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT")
AGG_COLUMN_OPS = ("NONE", "COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX")
ORDER_AGG_COLUMN_OPS = ("COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX")
ARITH_OPS = ("EXPR_ADD", "EXPR_SUB", "EXPR_MUL", "EXPR_DIV")
SET_OPS = ("UNION", "INTERSECT", "EXCEPT")
UNARY_OPS = ("IS_NULL", "IS_NOT_NULL")
LIKE_OPS_V11 = ("LIKE_CONTAINS", "LIKE_PREFIX", "LIKE_SUFFIX")
LIKE_OPS_V12 = ("LIKE_CONTAINS", "LIKE_PREFIX", "LIKE_SUFFIX", "NOT_LIKE_CONTAINS")
BINARY_COMP_OPS = ("EQ", "NEQ", "LT", "LTE", "GT", "GTE")
SORT_DIRS = ("ASC", "DESC")
CONST_NUMS = tuple(f"LIT_NUM_{i}" for i in range(11))
CONST_BOOLS = ("LIT_TRUE", "LIT_FALSE")
ABSTAIN_TOKENS = ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")


@dataclass(frozen=True)
class _ParseState:
    phase: str
    select_count: int = 0
    has_aggregate: bool = False
    bare_select_cols: Tuple[int, ...] = ()
    group_by_cols: Tuple[int, ...] = ()
    pending_agg: Optional[str] = None
    pending_arith_side: Optional[str] = None  # "lhs" or "rhs"
    pending_pred_col: Optional[int] = None
    pending_pred_op: Optional[str] = None
    pending_having_agg: Optional[str] = None
    pending_having_col: Optional[int] = None
    in_list_count: int = 0
    pending_span_start: int = 0
    return_phase_after_lit: Optional[str] = None
    via_count: int = 0
    where_count: int = 0
    group_count: int = 0
    having_count: int = 0
    order_count: int = 0
    # v1.2 context tracking (finite depth <= 1)
    in_subquery: bool = False
    in_set_rhs: bool = False
    required_select_count: Optional[int] = None
    outer_state: Optional["_ParseState"] = None


class PointerIRGrammarMask:
    """
    Exact incremental state machine over the Pointer-IR v1.1 / v1.2 EBNF.

    Uses factorized span tokens (`LIT_SPAN`, `<q_start>`, `<q_end>`) for autoregressive decoding
    (and also transparently parses compact `LIT_SPAN(s,e)` tokens when validating serialized IR).
    """

    def __init__(
        self,
        schema: Schema,
        num_question_tokens: int,
        type_constrained: bool = True,
        max_select_items: int = 6,
        max_predicates: int = 6,
        max_order_items: int = 3,
        max_in_list_items: int = 5,
        max_group_items: int = 4,
        max_having_items: int = 3,
        allow_v12: bool = True,
    ) -> None:
        self.schema = schema
        self.num_question_tokens = num_question_tokens
        self.type_constrained = type_constrained
        self.max_select_items = max_select_items
        self.max_predicates = max_predicates
        self.max_order_items = max_order_items
        self.max_in_list_items = max_in_list_items
        self.max_group_items = max_group_items
        self.max_having_items = max_having_items
        self.allow_v12 = allow_v12

        self._all_tables = tuple(f"@T{i}" for i in range(schema.num_tables))
        self._all_cols = tuple(f"@C{i}" for i in range(schema.num_columns))
        self._all_fks = tuple(f"@FK{i}" for i in range(len(schema.indexed_foreign_keys)))
        self._numeric_cols = tuple(
            f"@C{c.index}" for c in schema.indexed_columns if c.col_type.is_numeric()
        )
        self._comparable_cols = tuple(
            f"@C{c.index}" for c in schema.indexed_columns if c.col_type.is_comparable()
        )
        self._text_cols = tuple(
            f"@C{c.index}" for c in schema.indexed_columns if c.col_type == ColumnType.TEXT
        )

    def _expand_compact_spans(self, prefix: Sequence[str]) -> List[str]:
        expanded: List[str] = []
        for tok in prefix:
            if tok.startswith("LIT_SPAN(") and tok.endswith(")"):
                inner = tok[len("LIT_SPAN(") : -1]
                s_str, e_str = [p.strip() for p in inner.split(",")]
                expanded.extend(["LIT_SPAN", s_str, e_str])
            else:
                expanded.append(tok)
        return expanded

    def _allowed_cols_for_agg(self, agg: str, require_numeric: bool = False) -> Tuple[str, ...]:
        if not self.type_constrained:
            return self._all_cols
        if require_numeric:
            if agg in ("COUNT", "COUNT_DISTINCT"):
                return self._all_cols
            return self._numeric_cols
        if agg in ("SUM", "AVG"):
            return self._numeric_cols
        if agg in ("MIN", "MAX"):
            return self._comparable_cols
        return self._all_cols

    def _allowed_ops_for_col(self, col_idx: int, in_subquery: bool) -> List[str]:
        if not self.type_constrained:
            ops = list(UNARY_OPS) + list(BINARY_COMP_OPS) + list(LIKE_OPS_V11) + ["IN_LIST"]
            if self.allow_v12:
                ops.extend(["NOT_LIKE_CONTAINS", "NOT_IN_LIST"])
                if not in_subquery:
                    ops.extend(["IN_SUBQ", "NOT_IN_SUBQ"])
            return ops

        col = self.schema.get_column(col_idx)
        ops = list(UNARY_OPS) + ["EQ", "NEQ", "IN_LIST"]
        if self.allow_v12:
            ops.append("NOT_IN_LIST")
            if not in_subquery:
                ops.extend(["IN_SUBQ", "NOT_IN_SUBQ"])
        if col.col_type.is_comparable():
            ops.extend(["LT", "LTE", "GT", "GTE"])
        if col.col_type == ColumnType.TEXT:
            ops.extend(LIKE_OPS_V12 if self.allow_v12 else LIKE_OPS_V11)
        return ops

    def _allowed_lit_starts(self, target_type: Optional[ColumnType], is_limit: bool = False) -> Set[str]:
        allowed: Set[str] = set()
        if self.num_question_tokens > 0:
            allowed.add("LIT_SPAN")
        if is_limit:
            allowed.update(f"LIT_NUM_{i}" for i in range(1, 11))
            return allowed
        if not self.type_constrained or target_type is None:
            allowed.update(CONST_NUMS)
            allowed.update(CONST_BOOLS)
            return allowed
        if target_type in (ColumnType.INT, ColumnType.REAL):
            allowed.update(CONST_NUMS)
        elif target_type == ColumnType.BOOL:
            allowed.update(CONST_BOOLS)
            allowed.update(("LIT_NUM_0", "LIT_NUM_1"))
        elif target_type == ColumnType.TEXT:
            allowed.update(CONST_BOOLS)
        return allowed

    def _closing_tokens(self, st: _ParseState, allow_set_ops: bool = True) -> Set[str]:
        if st.in_subquery:
            return {"END_SUBQ"}
        opts: Set[str] = {"<EOS>"}
        if self.allow_v12 and allow_set_ops and not st.in_set_rhs:
            opts.update(SET_OPS)
        return opts

    def _keep_ctx(self, st: _ParseState, **updates) -> _ParseState:
        """Clone persistent block/subquery context fields while applying explicit updates."""
        base = dict(
            phase=st.phase,
            select_count=st.select_count,
            has_aggregate=st.has_aggregate,
            bare_select_cols=st.bare_select_cols,
            group_by_cols=st.group_by_cols,
            in_subquery=st.in_subquery,
            in_set_rhs=st.in_set_rhs,
            required_select_count=st.required_select_count,
            outer_state=st.outer_state,
        )
        base.update(updates)
        return _ParseState(**base)

    def _advance(self, prefix: Sequence[str]) -> _ParseState:
        tokens = self._expand_compact_spans(prefix)
        st = _ParseState(phase="START")

        for step_idx, tok in enumerate(tokens):
            allowed = self._allowed_from_state(st)
            if tok not in allowed:
                raise ValueError(
                    f"Illegal token {tok!r} at step {step_idx} in phase {st.phase}; allowed={sorted(allowed)[:12]}..."
                )
            st = self._transition(st, tok)
        return st

    def _allowed_from_state(self, st: _ParseState) -> Set[str]:
        p = st.phase
        if p == "START":
            return {"<BOS>"}
        if p == "AFTER_BOS":
            return {"SELECT", "SELECT_DISTINCT", *ABSTAIN_TOKENS}
        if p == "SUBQ_START" or p == "SET_RHS_START":
            return {"SELECT", "SELECT_DISTINCT"}
        if p == "AFTER_ABSTAIN":
            return {"<EOS>"}
        if p == "DONE":
            return set()

        if p == "SELECT_ITEM":
            opts: Set[str] = set()
            max_sel = 1 if st.in_subquery else (
                st.required_select_count if st.required_select_count is not None else self.max_select_items
            )
            if st.select_count < max_sel:
                opts.add("COUNT_ALL")
                for agg in AGG_COLUMN_OPS:
                    if self._allowed_cols_for_agg(agg):
                        opts.add(agg)
                if self.allow_v12:
                    opts.update(ARITH_OPS)
            can_leave_select = (
                st.select_count == st.required_select_count
                if st.required_select_count is not None
                else st.select_count > 0
            )
            if can_leave_select:
                if self._all_tables or self._all_fks:
                    opts.add("VIA")
                opts.update(("WHERE", "ORDER", "LIMIT"))
                if self.allow_v12:
                    opts.update(("GROUP", "HAVING"))
                opts.update(self._closing_tokens(st, allow_set_ops=True))
            return opts

        if p == "SELECT_COL":
            assert st.pending_agg is not None
            return set(self._allowed_cols_for_agg(st.pending_agg))

        if p == "SELECT_ARITH_AGG":
            opts = {"COUNT_ALL"}
            for agg in AGG_COLUMN_OPS:
                if self._allowed_cols_for_agg(agg, require_numeric=True):
                    opts.add(agg)
            return opts

        if p == "SELECT_ARITH_COL":
            assert st.pending_agg is not None
            return set(self._allowed_cols_for_agg(st.pending_agg, require_numeric=True))

        if p == "VIA_ITEM":
            opts = set(self._all_tables) | set(self._all_fks)
            if self.allow_v12 and self._all_tables:
                opts.add("LEFT_JOIN")
            if st.via_count > 0:
                opts.update(("WHERE", "ORDER", "LIMIT"))
                if self.allow_v12:
                    opts.update(("GROUP", "HAVING"))
                opts.update(self._closing_tokens(st, allow_set_ops=True))
            return opts

        if p == "VIA_LEFT_TABLE":
            return set(self._all_tables)

        if p == "WHERE_ITEM":
            opts = set()
            if st.where_count < self.max_predicates:
                opts.update(self._all_cols)
                if self.allow_v12 and st.where_count > 0:
                    opts.add("OR")
            if st.where_count > 0:
                opts.update(("ORDER", "LIMIT"))
                if self.allow_v12:
                    opts.update(("GROUP", "HAVING"))
                opts.update(self._closing_tokens(st, allow_set_ops=True))
            return opts

        if p == "WHERE_AFTER_OR":
            return set(self._all_cols)

        if p == "WHERE_OP":
            assert st.pending_pred_col is not None
            return set(self._allowed_ops_for_col(st.pending_pred_col, in_subquery=st.in_subquery))

        if p == "WHERE_LIT":
            assert st.pending_pred_col is not None
            col_type = self.schema.get_column(st.pending_pred_col).col_type
            if self.type_constrained and st.pending_pred_op in LIKE_OPS_V12:
                return {"LIT_SPAN"} if self.num_question_tokens > 0 else set()
            opts = self._allowed_lit_starts(col_type, is_limit=False)
            if self.allow_v12 and not st.in_subquery and st.pending_pred_op in BINARY_COMP_OPS:
                opts.add("SUBQ")
            return opts

        if p == "WHERE_IN_LIST":
            assert st.pending_pred_col is not None
            col_type = self.schema.get_column(st.pending_pred_col).col_type
            opts = set()
            if st.in_list_count < self.max_in_list_items:
                opts.update(self._allowed_lit_starts(col_type, is_limit=False))
            if st.in_list_count > 0:
                opts.add("LIT_END")
            return opts

        if p == "GROUP_ITEM":
            opts = set()
            if st.group_count < self.max_group_items:
                opts.update(self._all_cols)
            if st.group_count > 0:
                opts.update(("HAVING", "ORDER", "LIMIT"))
                opts.update(self._closing_tokens(st, allow_set_ops=True))
            return opts

        if p == "HAVING_ITEM":
            opts = set()
            if st.having_count < self.max_having_items:
                opts.add("COUNT_ALL")
                for agg in AGG_COLUMN_OPS:
                    if self._allowed_cols_for_agg(agg):
                        opts.add(agg)
                if st.having_count > 0:
                    opts.add("OR")
            if st.having_count > 0:
                opts.update(("ORDER", "LIMIT"))
                opts.update(self._closing_tokens(st, allow_set_ops=True))
            return opts

        if p == "HAVING_AFTER_OR":
            opts = {"COUNT_ALL"}
            for agg in AGG_COLUMN_OPS:
                if self._allowed_cols_for_agg(agg):
                    opts.add(agg)
            return opts

        if p == "HAVING_COL":
            assert st.pending_having_agg is not None
            return set(self._allowed_cols_for_agg(st.pending_having_agg))

        if p == "HAVING_OP":
            return set(BINARY_COMP_OPS)

        if p == "HAVING_LIT":
            if st.pending_having_agg in ("COUNT_ALL", "COUNT", "COUNT_DISTINCT", "SUM", "AVG"):
                return self._allowed_lit_starts(ColumnType.REAL, is_limit=False)
            assert st.pending_having_col is not None
            col_type = self.schema.get_column(st.pending_having_col).col_type
            return self._allowed_lit_starts(col_type, is_limit=False)

        if p == "SPAN_START":
            return {str(i) for i in range(self.num_question_tokens)}

        if p == "SPAN_END":
            return {str(i) for i in range(st.pending_span_start, self.num_question_tokens)}

        if p == "ORDER_ITEM":
            opts = set()
            if st.order_count < self.max_order_items:
                opts.update(f"@SEL_{i}" for i in range(st.select_count))
                if self.type_constrained and st.has_aggregate and not st.group_by_cols:
                    opts.update(f"@C{c}" for c in st.bare_select_cols)
                else:
                    opts.update(self._all_cols)
                if self.allow_v12:
                    opts.add("COUNT_ALL")
                    for agg in ORDER_AGG_COLUMN_OPS:
                        if self._allowed_cols_for_agg(agg):
                            opts.add(agg)
            if st.order_count > 0:
                opts.add("LIMIT")
                # SQLite forbids ORDER BY on the left branch of UNION/INTERSECT/EXCEPT
                opts.update(self._closing_tokens(st, allow_set_ops=False))
            return opts

        if p == "ORDER_AGG_COL":
            assert st.pending_agg is not None
            return set(self._allowed_cols_for_agg(st.pending_agg))

        if p == "ORDER_DIR":
            return set(SORT_DIRS)

        if p == "LIMIT_LIT":
            return self._allowed_lit_starts(ColumnType.INT, is_limit=True)

        if p == "AFTER_LIMIT":
            # SQLite forbids LIMIT on the left branch of UNION/INTERSECT/EXCEPT
            return self._closing_tokens(st, allow_set_ops=False)

        raise RuntimeError(f"Unknown grammar state phase: {p}")

    def _enter_subquery(self, st: _ParseState) -> _ParseState:
        saved_outer = self._keep_ctx(
            st,
            phase="WHERE_ITEM",
            where_count=st.where_count + 1,
        )
        return _ParseState(
            phase="SUBQ_START",
            in_subquery=True,
            in_set_rhs=st.in_set_rhs,
            outer_state=saved_outer,
        )

    def _handle_closing(self, st: _ParseState, tok: str) -> Optional[_ParseState]:
        if tok == "<EOS>":
            return _ParseState(phase="DONE")
        if tok == "END_SUBQ":
            assert st.outer_state is not None
            return st.outer_state
        if tok in SET_OPS:
            return _ParseState(
                phase="SET_RHS_START",
                in_subquery=False,
                in_set_rhs=True,
                required_select_count=st.select_count,
            )
        return None

    def _transition(self, st: _ParseState, tok: str) -> _ParseState:
        p = st.phase
        if p == "START":
            return _ParseState(phase="AFTER_BOS")
        if p == "AFTER_BOS":
            if tok in ABSTAIN_TOKENS:
                return _ParseState(phase="AFTER_ABSTAIN")
            return _ParseState(phase="SELECT_ITEM")
        if p == "SUBQ_START":
            return self._keep_ctx(st, phase="SELECT_ITEM")
        if p == "SET_RHS_START":
            return self._keep_ctx(st, phase="SELECT_ITEM")
        if p == "AFTER_ABSTAIN":
            return _ParseState(phase="DONE")

        if p == "SELECT_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok in ("VIA", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"):
                next_p = {
                    "VIA": "VIA_ITEM",
                    "WHERE": "WHERE_ITEM",
                    "GROUP": "GROUP_ITEM",
                    "HAVING": "HAVING_ITEM",
                    "ORDER": "ORDER_ITEM",
                    "LIMIT": "LIMIT_LIT",
                }[tok]
                return self._keep_ctx(st, phase=next_p)
            if tok == "COUNT_ALL":
                return self._keep_ctx(
                    st,
                    phase="SELECT_ITEM",
                    select_count=st.select_count + 1,
                    has_aggregate=True,
                )
            if tok in ARITH_OPS:
                return self._keep_ctx(st, phase="SELECT_ARITH_AGG", pending_arith_side="lhs")
            return self._keep_ctx(st, phase="SELECT_COL", pending_agg=tok)

        if p == "SELECT_COL":
            col_idx = int(tok[2:])
            is_agg = st.pending_agg != "NONE"
            bare = st.bare_select_cols if is_agg else (st.bare_select_cols + (col_idx,))
            return self._keep_ctx(
                st,
                phase="SELECT_ITEM",
                select_count=st.select_count + 1,
                has_aggregate=(st.has_aggregate or is_agg),
                bare_select_cols=bare,
            )

        if p == "SELECT_ARITH_AGG":
            if tok == "COUNT_ALL":
                if st.pending_arith_side == "lhs":
                    return self._keep_ctx(
                        st, phase="SELECT_ARITH_AGG", has_aggregate=True, pending_arith_side="rhs"
                    )
                return self._keep_ctx(
                    st,
                    phase="SELECT_ITEM",
                    select_count=st.select_count + 1,
                    has_aggregate=True,
                )
            return self._keep_ctx(
                st,
                phase="SELECT_ARITH_COL",
                pending_agg=tok,
                pending_arith_side=st.pending_arith_side,
            )

        if p == "SELECT_ARITH_COL":
            col_idx = int(tok[2:])
            is_agg = st.pending_agg != "NONE"
            bare = st.bare_select_cols if is_agg else (st.bare_select_cols + (col_idx,))
            if st.pending_arith_side == "lhs":
                return self._keep_ctx(
                    st,
                    phase="SELECT_ARITH_AGG",
                    has_aggregate=(st.has_aggregate or is_agg),
                    bare_select_cols=bare,
                    pending_arith_side="rhs",
                )
            return self._keep_ctx(
                st,
                phase="SELECT_ITEM",
                select_count=st.select_count + 1,
                has_aggregate=(st.has_aggregate or is_agg),
                bare_select_cols=bare,
            )

        if p == "VIA_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok in ("WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"):
                next_p = {
                    "WHERE": "WHERE_ITEM",
                    "GROUP": "GROUP_ITEM",
                    "HAVING": "HAVING_ITEM",
                    "ORDER": "ORDER_ITEM",
                    "LIMIT": "LIMIT_LIT",
                }[tok]
                return self._keep_ctx(st, phase=next_p)
            if tok == "LEFT_JOIN":
                return self._keep_ctx(st, phase="VIA_LEFT_TABLE", via_count=st.via_count)
            return self._keep_ctx(st, phase="VIA_ITEM", via_count=st.via_count + 1)

        if p == "VIA_LEFT_TABLE":
            return self._keep_ctx(st, phase="VIA_ITEM", via_count=st.via_count + 1)

        if p == "WHERE_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok in ("GROUP", "HAVING", "ORDER", "LIMIT"):
                next_p = {
                    "GROUP": "GROUP_ITEM",
                    "HAVING": "HAVING_ITEM",
                    "ORDER": "ORDER_ITEM",
                    "LIMIT": "LIMIT_LIT",
                }[tok]
                return self._keep_ctx(st, phase=next_p)
            if tok == "OR":
                return self._keep_ctx(st, phase="WHERE_AFTER_OR", where_count=st.where_count)
            col_idx = int(tok[2:])
            return self._keep_ctx(st, phase="WHERE_OP", where_count=st.where_count, pending_pred_col=col_idx)

        if p == "WHERE_AFTER_OR":
            col_idx = int(tok[2:])
            return self._keep_ctx(st, phase="WHERE_OP", where_count=st.where_count, pending_pred_col=col_idx)

        if p == "WHERE_OP":
            if tok in UNARY_OPS:
                return self._keep_ctx(st, phase="WHERE_ITEM", where_count=st.where_count + 1)
            if tok in ("IN_SUBQ", "NOT_IN_SUBQ"):
                return self._enter_subquery(st)
            if tok in ("IN_LIST", "NOT_IN_LIST"):
                return self._keep_ctx(
                    st,
                    phase="WHERE_IN_LIST",
                    where_count=st.where_count,
                    pending_pred_col=st.pending_pred_col,
                    pending_pred_op=tok,
                    in_list_count=0,
                )
            return self._keep_ctx(
                st,
                phase="WHERE_LIT",
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=tok,
            )

        if p == "WHERE_LIT":
            if tok == "SUBQ":
                return self._enter_subquery(st)
            if tok == "LIT_SPAN":
                return self._keep_ctx(
                    st,
                    phase="SPAN_START",
                    where_count=st.where_count + 1,
                    return_phase_after_lit="WHERE_ITEM",
                )
            return self._keep_ctx(st, phase="WHERE_ITEM", where_count=st.where_count + 1)

        if p == "WHERE_IN_LIST":
            if tok == "LIT_END":
                return self._keep_ctx(st, phase="WHERE_ITEM", where_count=st.where_count + 1)
            if tok == "LIT_SPAN":
                return self._keep_ctx(
                    st,
                    phase="SPAN_START",
                    where_count=st.where_count,
                    pending_pred_col=st.pending_pred_col,
                    pending_pred_op=st.pending_pred_op,
                    in_list_count=st.in_list_count + 1,
                    return_phase_after_lit="WHERE_IN_LIST",
                )
            return self._keep_ctx(
                st,
                phase="WHERE_IN_LIST",
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count + 1,
            )

        if p == "GROUP_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok in ("HAVING", "ORDER", "LIMIT"):
                next_p = {"HAVING": "HAVING_ITEM", "ORDER": "ORDER_ITEM", "LIMIT": "LIMIT_LIT"}[tok]
                return self._keep_ctx(st, phase=next_p)
            col_idx = int(tok[2:])
            return self._keep_ctx(
                st,
                phase="GROUP_ITEM",
                group_by_cols=st.group_by_cols + (col_idx,),
                group_count=st.group_count + 1,
            )

        if p == "HAVING_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok in ("ORDER", "LIMIT"):
                next_p = "ORDER_ITEM" if tok == "ORDER" else "LIMIT_LIT"
                return self._keep_ctx(st, phase=next_p)
            if tok == "OR":
                return self._keep_ctx(st, phase="HAVING_AFTER_OR", having_count=st.having_count)
            if tok == "COUNT_ALL":
                return self._keep_ctx(
                    st,
                    phase="HAVING_OP",
                    having_count=st.having_count,
                    pending_having_agg="COUNT_ALL",
                )
            return self._keep_ctx(
                st,
                phase="HAVING_COL",
                having_count=st.having_count,
                pending_having_agg=tok,
            )

        if p == "HAVING_AFTER_OR":
            if tok == "COUNT_ALL":
                return self._keep_ctx(
                    st,
                    phase="HAVING_OP",
                    having_count=st.having_count,
                    pending_having_agg="COUNT_ALL",
                )
            return self._keep_ctx(
                st,
                phase="HAVING_COL",
                having_count=st.having_count,
                pending_having_agg=tok,
            )

        if p == "HAVING_COL":
            col_idx = int(tok[2:])
            return self._keep_ctx(
                st,
                phase="HAVING_OP",
                having_count=st.having_count,
                pending_having_agg=st.pending_having_agg,
                pending_having_col=col_idx,
            )

        if p == "HAVING_OP":
            return self._keep_ctx(
                st,
                phase="HAVING_LIT",
                having_count=st.having_count,
                pending_having_agg=st.pending_having_agg,
                pending_having_col=st.pending_having_col,
            )

        if p == "HAVING_LIT":
            if tok == "LIT_SPAN":
                return self._keep_ctx(
                    st,
                    phase="SPAN_START",
                    having_count=st.having_count + 1,
                    return_phase_after_lit="HAVING_ITEM",
                )
            return self._keep_ctx(st, phase="HAVING_ITEM", having_count=st.having_count + 1)

        if p == "SPAN_START":
            return self._keep_ctx(
                st,
                phase="SPAN_END",
                where_count=st.where_count,
                having_count=st.having_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count,
                pending_span_start=int(tok),
                return_phase_after_lit=st.return_phase_after_lit,
            )

        if p == "SPAN_END":
            assert st.return_phase_after_lit is not None
            return self._keep_ctx(
                st,
                phase=st.return_phase_after_lit,
                where_count=st.where_count,
                having_count=st.having_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count,
            )

        if p == "ORDER_ITEM":
            closed = self._handle_closing(st, tok)
            if closed is not None:
                return closed
            if tok == "LIMIT":
                return self._keep_ctx(st, phase="LIMIT_LIT")
            if tok in ORDER_AGG_COLUMN_OPS:
                return self._keep_ctx(st, phase="ORDER_AGG_COL", order_count=st.order_count, pending_agg=tok)
            return self._keep_ctx(st, phase="ORDER_DIR", order_count=st.order_count)

        if p == "ORDER_AGG_COL":
            return self._keep_ctx(st, phase="ORDER_DIR", order_count=st.order_count)

        if p == "ORDER_DIR":
            return self._keep_ctx(st, phase="ORDER_ITEM", order_count=st.order_count + 1)

        if p == "LIMIT_LIT":
            if tok == "LIT_SPAN":
                return self._keep_ctx(st, phase="SPAN_START", return_phase_after_lit="AFTER_LIMIT")
            return self._keep_ctx(st, phase="AFTER_LIMIT")

        if p == "AFTER_LIMIT":
            closed = self._handle_closing(st, tok)
            assert closed is not None
            return closed

        raise RuntimeError(f"Unhandled transition from phase={p}, tok={tok}")

    def allowed_tokens(self, prefix: Sequence[str]) -> Set[str]:
        """Return the exact set of legal next Pointer-IR tokens given `prefix`."""
        st = self._advance(prefix)
        return self._allowed_from_state(st)

    def validate_sequence(self, tokens: Sequence[str]) -> bool:
        """Return True iff `tokens` is a complete, mask-legal Pointer-IR sequence."""
        try:
            st = self._advance(tokens)
        except ValueError:
            return False
        if st.phase != "DONE":
            return False
        parse_ir(self._expand_compact_spans(tokens))
        return True
