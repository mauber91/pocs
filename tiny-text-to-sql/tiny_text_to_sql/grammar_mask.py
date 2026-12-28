"""
Incremental EBNF grammar + schema/type state-machine mask for Tier-1 Pointer-IR decoding.

Guarantees 100% syntactically valid (and optionally type-valid) Pointer-IR token sequences
for neural decoders (P1-P3) and heuristic baselines (P0), supporting both compact `LIT_SPAN(s,e)`
and factorized `LIT_SPAN`, `s`, `e` autoregressive decoding modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

from .ir import AggOp, CompOp, parse_ir
from .schema import ColumnType, Schema


CLAUSE_HEADERS = ("SELECT", "SELECT_DISTINCT", "VIA", "WHERE", "ORDER", "LIMIT")
AGG_COLUMN_OPS = ("NONE", "COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX")
UNARY_OPS = ("IS_NULL", "IS_NOT_NULL")
LIKE_OPS = ("LIKE_CONTAINS", "LIKE_PREFIX", "LIKE_SUFFIX")
BINARY_COMP_OPS = ("EQ", "NEQ", "LT", "LTE", "GT", "GTE")
SORT_DIRS = ("ASC", "DESC")
CONST_NUMS = tuple(f"LIT_NUM_{i}" for i in range(11))
CONST_BOOLS = ("LIT_TRUE", "LIT_FALSE")
ABSTAIN_TOKENS = ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")


@dataclass
class _ParseState:
    phase: str
    select_count: int = 0
    has_aggregate: bool = False
    bare_select_cols: Tuple[int, ...] = ()
    pending_agg: Optional[str] = None
    pending_pred_col: Optional[int] = None
    pending_pred_op: Optional[str] = None
    in_list_count: int = 0
    pending_span_phase: Optional[str] = None  # "start" or "end"
    pending_span_start: int = 0
    return_phase_after_lit: Optional[str] = None
    via_count: int = 0
    where_count: int = 0
    order_count: int = 0


class PointerIRGrammarMask:
    """
    Exact incremental state machine over the Tier-1 Pointer-IR EBNF.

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
    ) -> None:
        self.schema = schema
        self.num_question_tokens = num_question_tokens
        self.type_constrained = type_constrained
        self.max_select_items = max_select_items
        self.max_predicates = max_predicates
        self.max_order_items = max_order_items
        self.max_in_list_items = max_in_list_items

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
        """Convert compact `LIT_SPAN(s,e)` tokens into factorized `LIT_SPAN`, `s`, `e`."""
        expanded: List[str] = []
        for tok in prefix:
            if tok.startswith("LIT_SPAN(") and tok.endswith(")"):
                inner = tok[len("LIT_SPAN(") : -1]
                s_str, e_str = [p.strip() for p in inner.split(",")]
                expanded.extend(["LIT_SPAN", s_str, e_str])
            else:
                expanded.append(tok)
        return expanded

    def _allowed_cols_for_agg(self, agg: str) -> Tuple[str, ...]:
        if not self.type_constrained:
            return self._all_cols
        if agg in ("SUM", "AVG"):
            return self._numeric_cols
        if agg in ("MIN", "MAX"):
            return self._comparable_cols
        return self._all_cols

    def _allowed_ops_for_col(self, col_idx: int) -> List[str]:
        if not self.type_constrained:
            return list(UNARY_OPS) + list(BINARY_COMP_OPS) + list(LIKE_OPS) + ["IN_LIST"]
        col = self.schema.get_column(col_idx)
        ops: List[str] = list(UNARY_OPS) + ["EQ", "NEQ", "IN_LIST"]
        if col.col_type.is_comparable():
            ops.extend(["LT", "LTE", "GT", "GTE"])
        if col.col_type == ColumnType.TEXT:
            ops.extend(LIKE_OPS)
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
        if p == "AFTER_ABSTAIN":
            return {"<EOS>"}
        if p == "DONE":
            return set()

        if p == "SELECT_ITEM":
            opts: Set[str] = set()
            if st.select_count < self.max_select_items:
                opts.add("COUNT_ALL")
                for agg in AGG_COLUMN_OPS:
                    if self._allowed_cols_for_agg(agg):
                        opts.add(agg)
            if st.select_count > 0:
                if self._all_tables or self._all_fks:
                    opts.add("VIA")
                opts.update(("WHERE", "ORDER", "LIMIT", "<EOS>"))
            return opts

        if p == "SELECT_COL":
            assert st.pending_agg is not None
            return set(self._allowed_cols_for_agg(st.pending_agg))

        if p == "VIA_ITEM":
            opts = set(self._all_tables) | set(self._all_fks)
            if st.via_count > 0:
                opts.update(("WHERE", "ORDER", "LIMIT", "<EOS>"))
            return opts

        if p == "WHERE_ITEM":
            opts = set()
            if st.where_count < self.max_predicates:
                opts.update(self._all_cols)
            if st.where_count > 0:
                opts.update(("ORDER", "LIMIT", "<EOS>"))
            return opts

        if p == "WHERE_OP":
            assert st.pending_pred_col is not None
            return set(self._allowed_ops_for_col(st.pending_pred_col))

        if p == "WHERE_LIT":
            assert st.pending_pred_col is not None
            col_type = self.schema.get_column(st.pending_pred_col).col_type
            # LIKE only allows span literals (strings)
            if self.type_constrained and st.pending_pred_op in LIKE_OPS:
                return {"LIT_SPAN"} if self.num_question_tokens > 0 else set()
            return self._allowed_lit_starts(col_type, is_limit=False)

        if p == "WHERE_IN_LIST":
            assert st.pending_pred_col is not None
            col_type = self.schema.get_column(st.pending_pred_col).col_type
            opts = set()
            if st.in_list_count < self.max_in_list_items:
                opts.update(self._allowed_lit_starts(col_type, is_limit=False))
            if st.in_list_count > 0:
                opts.add("LIT_END")
            return opts

        if p == "SPAN_START":
            return {str(i) for i in range(self.num_question_tokens)}

        if p == "SPAN_END":
            return {str(i) for i in range(st.pending_span_start, self.num_question_tokens)}

        if p == "ORDER_ITEM":
            opts = set()
            if st.order_count < self.max_order_items:
                opts.update(f"@SEL_{i}" for i in range(st.select_count))
                if self.type_constrained and st.has_aggregate:
                    opts.update(f"@C{c}" for c in st.bare_select_cols)
                else:
                    opts.update(self._all_cols)
            if st.order_count > 0:
                opts.update(("LIMIT", "<EOS>"))
            return opts

        if p == "ORDER_DIR":
            return set(SORT_DIRS)

        if p == "LIMIT_LIT":
            return self._allowed_lit_starts(ColumnType.INT, is_limit=True)

        if p == "AFTER_LIMIT":
            return {"<EOS>"}

        raise RuntimeError(f"Unknown grammar state phase: {p}")

    def _transition(self, st: _ParseState, tok: str) -> _ParseState:
        p = st.phase
        if p == "START":
            return _ParseState(phase="AFTER_BOS")
        if p == "AFTER_BOS":
            if tok in ABSTAIN_TOKENS:
                return _ParseState(phase="AFTER_ABSTAIN")
            return _ParseState(phase="SELECT_ITEM")
        if p == "AFTER_ABSTAIN":
            return _ParseState(phase="DONE")

        if p == "SELECT_ITEM":
            if tok == "<EOS>":
                return _ParseState(phase="DONE")
            if tok == "VIA":
                return _ParseState(
                    phase="VIA_ITEM",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            if tok == "WHERE":
                return _ParseState(
                    phase="WHERE_ITEM",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            if tok == "ORDER":
                return _ParseState(
                    phase="ORDER_ITEM",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            if tok == "LIMIT":
                return _ParseState(
                    phase="LIMIT_LIT",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            if tok == "COUNT_ALL":
                return _ParseState(
                    phase="SELECT_ITEM",
                    select_count=st.select_count + 1,
                    has_aggregate=True,
                    bare_select_cols=st.bare_select_cols,
                )
            # Column agg op
            return _ParseState(
                phase="SELECT_COL",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                pending_agg=tok,
            )

        if p == "SELECT_COL":
            col_idx = int(tok[2:])
            is_agg = st.pending_agg != "NONE"
            bare = st.bare_select_cols if is_agg else (st.bare_select_cols + (col_idx,))
            return _ParseState(
                phase="SELECT_ITEM",
                select_count=st.select_count + 1,
                has_aggregate=(st.has_aggregate or is_agg),
                bare_select_cols=bare,
            )

        if p == "VIA_ITEM":
            if tok == "<EOS>":
                return _ParseState(phase="DONE")
            if tok in ("WHERE", "ORDER", "LIMIT"):
                next_p = {"WHERE": "WHERE_ITEM", "ORDER": "ORDER_ITEM", "LIMIT": "LIMIT_LIT"}[tok]
                return _ParseState(
                    phase=next_p,
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            return _ParseState(
                phase="VIA_ITEM",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                via_count=st.via_count + 1,
            )

        if p == "WHERE_ITEM":
            if tok == "<EOS>":
                return _ParseState(phase="DONE")
            if tok in ("ORDER", "LIMIT"):
                next_p = "ORDER_ITEM" if tok == "ORDER" else "LIMIT_LIT"
                return _ParseState(
                    phase=next_p,
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            col_idx = int(tok[2:])
            return _ParseState(
                phase="WHERE_OP",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count,
                pending_pred_col=col_idx,
            )

        if p == "WHERE_OP":
            if tok in UNARY_OPS:
                return _ParseState(
                    phase="WHERE_ITEM",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    where_count=st.where_count + 1,
                )
            if tok == "IN_LIST":
                return _ParseState(
                    phase="WHERE_IN_LIST",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    where_count=st.where_count,
                    pending_pred_col=st.pending_pred_col,
                    pending_pred_op=tok,
                    in_list_count=0,
                )
            return _ParseState(
                phase="WHERE_LIT",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=tok,
            )

        if p == "WHERE_LIT":
            if tok == "LIT_SPAN":
                return _ParseState(
                    phase="SPAN_START",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    where_count=st.where_count + 1,
                    return_phase_after_lit="WHERE_ITEM",
                )
            return _ParseState(
                phase="WHERE_ITEM",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count + 1,
            )

        if p == "WHERE_IN_LIST":
            if tok == "LIT_END":
                return _ParseState(
                    phase="WHERE_ITEM",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    where_count=st.where_count + 1,
                )
            if tok == "LIT_SPAN":
                return _ParseState(
                    phase="SPAN_START",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    where_count=st.where_count,
                    pending_pred_col=st.pending_pred_col,
                    pending_pred_op=st.pending_pred_op,
                    in_list_count=st.in_list_count + 1,
                    return_phase_after_lit="WHERE_IN_LIST",
                )
            return _ParseState(
                phase="WHERE_IN_LIST",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count + 1,
            )

        if p == "SPAN_START":
            return _ParseState(
                phase="SPAN_END",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count,
                pending_span_start=int(tok),
                return_phase_after_lit=st.return_phase_after_lit,
            )

        if p == "SPAN_END":
            assert st.return_phase_after_lit is not None
            return _ParseState(
                phase=st.return_phase_after_lit,
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                where_count=st.where_count,
                pending_pred_col=st.pending_pred_col,
                pending_pred_op=st.pending_pred_op,
                in_list_count=st.in_list_count,
            )

        if p == "ORDER_ITEM":
            if tok == "<EOS>":
                return _ParseState(phase="DONE")
            if tok == "LIMIT":
                return _ParseState(
                    phase="LIMIT_LIT",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                )
            return _ParseState(
                phase="ORDER_DIR",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                order_count=st.order_count,
            )

        if p == "ORDER_DIR":
            return _ParseState(
                phase="ORDER_ITEM",
                select_count=st.select_count,
                has_aggregate=st.has_aggregate,
                bare_select_cols=st.bare_select_cols,
                order_count=st.order_count + 1,
            )

        if p == "LIMIT_LIT":
            if tok == "LIT_SPAN":
                return _ParseState(
                    phase="SPAN_START",
                    select_count=st.select_count,
                    has_aggregate=st.has_aggregate,
                    bare_select_cols=st.bare_select_cols,
                    return_phase_after_lit="AFTER_LIMIT",
                )
            return _ParseState(phase="AFTER_LIMIT")

        if p == "AFTER_LIMIT":
            return _ParseState(phase="DONE")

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
        # Double-check against canonical EBNF parser
        parse_ir(self._expand_compact_spans(tokens))
        return True
