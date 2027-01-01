"""Pointer-IR v1.2 (Tier-1.5) AST, token sequence serializer/parser, and literal normalization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import List, Optional, Sequence, Tuple, Union

from .schema import ColumnType


class AbstainReason(str, Enum):
    OOS = "ABSTAIN_OOS"
    AMBIG = "ABSTAIN_AMBIG"


class AggOp(str, Enum):
    NONE = "NONE"
    COUNT_ALL = "COUNT_ALL"
    COUNT = "COUNT"
    COUNT_DISTINCT = "COUNT_DISTINCT"
    SUM = "SUM"
    AVG = "AVG"
    MIN = "MIN"
    MAX = "MAX"


class ArithOp(str, Enum):
    ADD = "EXPR_ADD"
    SUB = "EXPR_SUB"
    MUL = "EXPR_MUL"
    DIV = "EXPR_DIV"


class SetOp(str, Enum):
    UNION = "UNION"
    INTERSECT = "INTERSECT"
    EXCEPT = "EXCEPT"


class CompOp(str, Enum):
    EQ = "EQ"
    NEQ = "NEQ"
    LT = "LT"
    LTE = "LTE"
    GT = "GT"
    GTE = "GTE"
    LIKE_CONTAINS = "LIKE_CONTAINS"
    LIKE_PREFIX = "LIKE_PREFIX"
    LIKE_SUFFIX = "LIKE_SUFFIX"
    NOT_LIKE_CONTAINS = "NOT_LIKE_CONTAINS"
    IS_NULL = "IS_NULL"
    IS_NOT_NULL = "IS_NOT_NULL"
    IN_LIST = "IN_LIST"
    NOT_IN_LIST = "NOT_IN_LIST"
    IN_SUBQ = "IN_SUBQ"
    NOT_IN_SUBQ = "NOT_IN_SUBQ"

    def is_unary(self) -> bool:
        return self in (CompOp.IS_NULL, CompOp.IS_NOT_NULL)

    def is_like(self) -> bool:
        return self in (
            CompOp.LIKE_CONTAINS,
            CompOp.LIKE_PREFIX,
            CompOp.LIKE_SUFFIX,
            CompOp.NOT_LIKE_CONTAINS,
        )

    def is_list(self) -> bool:
        return self in (CompOp.IN_LIST, CompOp.NOT_IN_LIST)

    def is_set_subq(self) -> bool:
        return self in (CompOp.IN_SUBQ, CompOp.NOT_IN_SUBQ)

    def is_scalar_comp(self) -> bool:
        return self in (CompOp.EQ, CompOp.NEQ, CompOp.LT, CompOp.LTE, CompOp.GT, CompOp.GTE)


class SortDir(str, Enum):
    ASC = "ASC"
    DESC = "DESC"


@dataclass(frozen=True)
class SpanLiteral:
    """Copies inclusive token span [start, end] from the tokenized English question."""

    start: int
    end: int


@dataclass(frozen=True)
class ConstLiteral:
    """Closed-set implicit constant (small ints 0..10 or booleans)."""

    value: Union[int, bool]


LiteralExpr = Union[SpanLiteral, ConstLiteral]


@dataclass(frozen=True)
class SelectItem:
    agg: AggOp
    col_index: Optional[int] = None  # None iff agg == AggOp.COUNT_ALL
    # Optional v1.2 flat 1-level binary arithmetic: (agg col_index) <arith_op> (rhs_agg rhs_col_index)
    arith_op: Optional[ArithOp] = None
    rhs_agg: Optional[AggOp] = None
    rhs_col_index: Optional[int] = None


@dataclass(frozen=True)
class Predicate:
    col_index: int
    op: CompOp
    values: Tuple[LiteralExpr, ...] = ()
    connector: str = "AND"  # "AND" (default) or "OR" (v1.2)
    subquery: Optional["QueryIR"] = None  # v1.2: 1-level subquery for IN_SUBQ/NOT_IN_SUBQ or scalar SUBQ


@dataclass(frozen=True)
class HavingPredicate:
    """v1.2 aggregate predicate inside HAVING."""

    agg: AggOp
    col_index: Optional[int]  # None iff agg == AggOp.COUNT_ALL
    op: CompOp  # Must be scalar comparison (EQ/NEQ/LT/LTE/GT/GTE)
    value: LiteralExpr
    connector: str = "AND"  # "AND" or "OR"


@dataclass(frozen=True)
class OrderItem:
    direction: SortDir
    col_index: Optional[int] = None
    select_index: Optional[int] = None  # References @SEL_{select_index}
    agg: Optional[AggOp] = None  # v1.2: unprojected aggregate in ORDER BY (e.g. COUNT_ALL or SUM @C*)


@dataclass(frozen=True)
class QueryIR:
    select_items: Tuple[SelectItem, ...]
    distinct: bool = False
    via_tables: Tuple[int, ...] = ()
    via_fks: Tuple[int, ...] = ()  # Optional @FK_{idx} disambiguation for parallel FKs
    left_join_tables: Tuple[int, ...] = ()  # v1.2: tables attached via LEFT JOIN
    predicates: Tuple[Predicate, ...] = ()
    group_by: Tuple[int, ...] = ()  # v1.2: explicit GROUP BY @C* (overrides implicit GROUP BY when non-empty)
    having: Tuple[HavingPredicate, ...] = ()  # v1.2: HAVING predicates
    order_by: Tuple[OrderItem, ...] = ()
    limit: Optional[LiteralExpr] = None


@dataclass(frozen=True)
class CompoundQueryIR:
    """v1.2 top-level set operation (UNION / INTERSECT / EXCEPT) over two QueryIR blocks."""

    op: SetOp
    left: QueryIR
    right: QueryIR


@dataclass(frozen=True)
class AbstainIR:
    reason: AbstainReason


ProgramIR = Union[QueryIR, CompoundQueryIR, AbstainIR]


class IRParseError(ValueError):
    """Raised when a Pointer-IR token sequence violates the Pointer-IR EBNF grammar."""


# Deterministic English word-to-number map for common natural language numerals
_WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}

_TRUE_WORDS = {"true", "yes", "1", "y", "on"}
_FALSE_WORDS = {"false", "no", "0", "n", "off"}

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_YEAR_RE = re.compile(r"^\d{4}$")
_PTR_COL_RE = re.compile(r"^@C(\d+)$")
_PTR_TABLE_RE = re.compile(r"^@T(\d+)$")
_PTR_FK_RE = re.compile(r"^@FK(\d+)$")
_PTR_SEL_RE = re.compile(r"^@SEL_(\d+)$")
_SPAN_RE = re.compile(r"^LIT_SPAN\((\d+),\s*(\d+)\)$")
_LIT_NUM_RE = re.compile(r"^LIT_NUM_(\d+)$")

_SET_OP_TOKS = {"UNION", "INTERSECT", "EXCEPT"}
_ARITH_OP_TOKS = {"EXPR_ADD", "EXPR_SUB", "EXPR_MUL", "EXPR_DIV"}


def tokenize_question(question: str) -> List[str]:
    """Deterministic tokenizer preserving dates, decimals, currency/percents, and hyphenated words while stripping trailing punctuation."""
    return re.findall(
        r"\d{4}-\d{2}-\d{2}|\$?\d+(?:,\d{3})*(?:\.\d+)?%?|[A-Za-z0-9_]+(?:[-/][A-Za-z0-9_]+)*",
        question,
    )


def extract_span_text(question_tokens: Sequence[str], span: SpanLiteral) -> str:
    if span.start < 0 or span.end < span.start or span.end >= len(question_tokens):
        raise ValueError(
            f"Span ({span.start}, {span.end}) out of bounds for {len(question_tokens)} question tokens."
        )
    return " ".join(question_tokens[span.start : span.end + 1])


def _parse_int_text(raw: str) -> int:
    cleaned = raw.strip().strip(".,;:'\"").replace(",", "")
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    lower = cleaned.lower()
    if lower in _WORD_NUMBERS:
        return _WORD_NUMBERS[lower]
    parts = re.split(r"[\s\-]+", lower)
    if len(parts) == 2 and parts[0] in _WORD_NUMBERS and parts[1] in _WORD_NUMBERS:
        a, b = _WORD_NUMBERS[parts[0]], _WORD_NUMBERS[parts[1]]
        if a >= 20 and b < 10:
            return a + b
    try:
        return int(cleaned)
    except ValueError:
        fval = float(cleaned)
        if fval.is_integer():
            return int(fval)
        raise ValueError(f"Cannot parse integer from literal {raw!r}.") from None


def _parse_float_text(raw: str) -> float:
    cleaned = raw.strip().strip(".,;:'\"").replace(",", "")
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    lower = cleaned.lower()
    if lower in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[lower])
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Cannot parse real number from literal {raw!r}.") from exc


def normalize_literal(
    lit: LiteralExpr,
    question_tokens: Sequence[str],
    target_type: ColumnType,
    op: Optional[CompOp] = None,
) -> Union[int, float, str]:
    """Resolve a SpanLiteral or ConstLiteral into a typed SQLite bind parameter."""
    if isinstance(lit, ConstLiteral):
        if isinstance(lit.value, bool):
            if target_type == ColumnType.BOOL:
                return 1 if lit.value else 0
            if target_type == ColumnType.TEXT:
                return "true" if lit.value else "false"
            raise ValueError(f"Boolean constant cannot bind to column type {target_type.value}.")
        if target_type == ColumnType.INT:
            return int(lit.value)
        if target_type == ColumnType.REAL:
            return float(lit.value)
        if target_type == ColumnType.BOOL and lit.value in (0, 1):
            return int(lit.value)
        raise ValueError(f"Integer constant {lit.value} cannot bind to column type {target_type.value}.")

    raw = extract_span_text(question_tokens, lit)

    if op in (CompOp.LIKE_CONTAINS, CompOp.NOT_LIKE_CONTAINS):
        return f"%{raw}%"
    if op == CompOp.LIKE_PREFIX:
        return f"{raw}%"
    if op == CompOp.LIKE_SUFFIX:
        return f"%{raw}"

    if target_type == ColumnType.INT:
        return _parse_int_text(raw)
    if target_type == ColumnType.REAL:
        return _parse_float_text(raw)
    if target_type == ColumnType.BOOL:
        low = raw.strip().lower()
        if low in _TRUE_WORDS:
            return 1
        if low in _FALSE_WORDS:
            return 0
        raise ValueError(f"Cannot parse boolean from literal {raw!r}.")
    if target_type == ColumnType.DATE:
        cleaned = raw.strip().strip("'\"")
        if _ISO_DATE_RE.match(cleaned):
            return cleaned
        if _YEAR_RE.match(cleaned):
            return f"{cleaned}-01-01"
        raise ValueError(f"Unsupported date literal {raw!r}; expected YYYY-MM-DD or YYYY.")
    if target_type == ColumnType.TEXT:
        return raw.strip().strip("'\"")
    raise ValueError(f"Cannot bind literal to column type {target_type.value}.")


def _serialize_literal(lit: LiteralExpr) -> str:
    if isinstance(lit, SpanLiteral):
        return f"LIT_SPAN({lit.start},{lit.end})"
    if isinstance(lit.value, bool):
        return "LIT_TRUE" if lit.value else "LIT_FALSE"
    if 0 <= lit.value <= 10:
        return f"LIT_NUM_{lit.value}"
    raise IRParseError(f"ConstLiteral {lit.value} outside closed range 0..10.")


def _serialize_simple_select_operand(agg: AggOp, col_index: Optional[int]) -> List[str]:
    if agg == AggOp.COUNT_ALL:
        return ["COUNT_ALL"]
    if col_index is None:
        raise IRParseError(f"Select operand with agg={agg} requires col_index.")
    return [agg.value, f"@C{col_index}"]


def _serialize_query_body(program: QueryIR, is_subquery: bool = False) -> List[str]:
    tokens: List[str] = ["SELECT_DISTINCT" if program.distinct else "SELECT"]
    for item in program.select_items:
        if item.arith_op is not None:
            if item.rhs_agg is None:
                raise IRParseError("Arithmetic SelectItem requires rhs_agg.")
            tokens.append(item.arith_op.value)
            tokens.extend(_serialize_simple_select_operand(item.agg, item.col_index))
            tokens.extend(_serialize_simple_select_operand(item.rhs_agg, item.rhs_col_index))
        else:
            tokens.extend(_serialize_simple_select_operand(item.agg, item.col_index))

    if program.via_tables or program.via_fks or program.left_join_tables:
        tokens.append("VIA")
        for t_idx in program.via_tables:
            tokens.append(f"@T{t_idx}")
        for t_idx in program.left_join_tables:
            tokens.extend(["LEFT_JOIN", f"@T{t_idx}"])
        for fk_idx in program.via_fks:
            tokens.append(f"@FK{fk_idx}")

    if program.predicates:
        tokens.append("WHERE")
        for idx, pred in enumerate(program.predicates):
            if idx > 0 and pred.connector == "OR":
                tokens.append("OR")
            tokens.append(f"@C{pred.col_index}")
            tokens.append(pred.op.value)
            if pred.op.is_set_subq():
                if is_subquery:
                    raise IRParseError("Nested subqueries (depth > 1) are not allowed in Pointer-IR v1.2.")
                if pred.subquery is None:
                    raise IRParseError(f"Operator {pred.op.value} requires a subquery.")
                tokens.extend(_serialize_query_body(pred.subquery, is_subquery=True))
                tokens.append("END_SUBQ")
            elif pred.subquery is not None:
                if is_subquery:
                    raise IRParseError("Nested subqueries (depth > 1) are not allowed in Pointer-IR v1.2.")
                if not pred.op.is_scalar_comp():
                    raise IRParseError(f"Scalar subquery invalid for operator {pred.op.value}.")
                tokens.append("SUBQ")
                tokens.extend(_serialize_query_body(pred.subquery, is_subquery=True))
                tokens.append("END_SUBQ")
            elif pred.op.is_list():
                for val in pred.values:
                    tokens.append(_serialize_literal(val))
                tokens.append("LIT_END")
            elif not pred.op.is_unary():
                if len(pred.values) != 1:
                    raise IRParseError(f"Binary operator {pred.op} expects exactly 1 value.")
                tokens.append(_serialize_literal(pred.values[0]))

    if program.group_by:
        tokens.append("GROUP")
        for c_idx in program.group_by:
            tokens.append(f"@C{c_idx}")

    if program.having:
        tokens.append("HAVING")
        for idx, h in enumerate(program.having):
            if idx > 0 and h.connector == "OR":
                tokens.append("OR")
            tokens.extend(_serialize_simple_select_operand(h.agg, h.col_index))
            tokens.append(h.op.value)
            tokens.append(_serialize_literal(h.value))

    if program.order_by:
        tokens.append("ORDER")
        for o in program.order_by:
            if o.agg is not None and o.agg != AggOp.NONE:
                tokens.extend(_serialize_simple_select_operand(o.agg, o.col_index))
            elif o.select_index is not None:
                tokens.append(f"@SEL_{o.select_index}")
            elif o.col_index is not None:
                tokens.append(f"@C{o.col_index}")
            else:
                raise IRParseError("OrderItem must specify col_index, select_index, or agg.")
            tokens.append(o.direction.value)

    if program.limit is not None:
        tokens.append("LIMIT")
        tokens.append(_serialize_literal(program.limit))

    return tokens


def serialize_ir(program: ProgramIR) -> List[str]:
    """Serialize a ProgramIR into its canonical Pointer-IR token list."""
    if isinstance(program, AbstainIR):
        return ["<BOS>", f"<{program.reason.value}>", "<EOS>"]
    if isinstance(program, CompoundQueryIR):
        return (
            ["<BOS>"]
            + _serialize_query_body(program.left, is_subquery=False)
            + [program.op.value]
            + _serialize_query_body(program.right, is_subquery=False)
            + ["<EOS>"]
        )
    return ["<BOS>"] + _serialize_query_body(program, is_subquery=False) + ["<EOS>"]


def parse_ir(tokens: Sequence[str]) -> ProgramIR:
    """Parse a Pointer-IR token list strictly according to the v1.1 / v1.2 EBNF grammar."""
    if len(tokens) < 3 or tokens[0] != "<BOS>" or tokens[-1] != "<EOS>":
        raise IRParseError("Pointer-IR sequence must begin with <BOS> and end with <EOS>.")

    body = list(tokens[1:-1])
    if len(body) == 1 and body[0] in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>"):
        reason = AbstainReason.OOS if body[0] == "<ABSTAIN_OOS>" else AbstainReason.AMBIG
        return AbstainIR(reason=reason)

    pos = 0
    n = len(body)

    def peek() -> Optional[str]:
        return body[pos] if pos < n else None

    def consume() -> str:
        nonlocal pos
        if pos >= n:
            raise IRParseError("Unexpected end of Pointer-IR token sequence.")
        tok = body[pos]
        pos += 1
        return tok

    def parse_lit() -> LiteralExpr:
        tok = consume()
        if tok == "LIT_SPAN":
            start = int(consume())
            end = int(consume())
            return SpanLiteral(start=start, end=end)
        m = _SPAN_RE.match(tok)
        if m:
            return SpanLiteral(start=int(m.group(1)), end=int(m.group(2)))
        m_num = _LIT_NUM_RE.match(tok)
        if m_num:
            val = int(m_num.group(1))
            if not (0 <= val <= 10):
                raise IRParseError(f"Closed constant out of range: {tok}")
            return ConstLiteral(value=val)
        if tok == "LIT_TRUE":
            return ConstLiteral(value=True)
        if tok == "LIT_FALSE":
            return ConstLiteral(value=False)
        raise IRParseError(f"Expected literal token, got {tok!r}.")

    def parse_simple_agg_operand() -> Tuple[AggOp, Optional[int]]:
        tok = consume()
        if tok == "COUNT_ALL":
            return AggOp.COUNT_ALL, None
        try:
            agg = AggOp(tok)
        except ValueError as exc:
            raise IRParseError(f"Invalid aggregator token {tok!r}.") from exc
        col_tok = consume()
        m_col = _PTR_COL_RE.match(col_tok)
        if not m_col:
            raise IRParseError(f"Expected @C<idx> after {agg.value}, got {col_tok!r}.")
        return agg, int(m_col.group(1))

    def parse_query_block(is_subquery: bool = False) -> QueryIR:
        stop_tokens = {"END_SUBQ"} if is_subquery else _SET_OP_TOKS

        # 1. SELECT clause (required)
        hdr = consume()
        if hdr not in ("SELECT", "SELECT_DISTINCT"):
            raise IRParseError(f"Expected SELECT or SELECT_DISTINCT, got {hdr!r}.")
        distinct = hdr == "SELECT_DISTINCT"

        select_stops = {"VIA", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"} | stop_tokens
        select_items: List[SelectItem] = []
        while peek() is not None and peek() not in select_stops:
            if peek() in _ARITH_OP_TOKS:
                arith = ArithOp(consume())
                lhs_agg, lhs_col = parse_simple_agg_operand()
                rhs_agg, rhs_col = parse_simple_agg_operand()
                select_items.append(
                    SelectItem(
                        agg=lhs_agg,
                        col_index=lhs_col,
                        arith_op=arith,
                        rhs_agg=rhs_agg,
                        rhs_col_index=rhs_col,
                    )
                )
            else:
                agg, col_idx = parse_simple_agg_operand()
                select_items.append(SelectItem(agg=agg, col_index=col_idx))

        if not select_items:
            raise IRParseError("SELECT clause must contain at least one item.")

        # 2. Optional VIA clause
        via_tables: List[int] = []
        via_fks: List[int] = []
        left_join_tables: List[int] = []
        via_stops = {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT"} | stop_tokens
        if peek() == "VIA":
            consume()
            while peek() is not None and peek() not in via_stops:
                tok = consume()
                if tok == "LEFT_JOIN":
                    t_tok = consume()
                    m_t = _PTR_TABLE_RE.match(t_tok)
                    if not m_t:
                        raise IRParseError(f"Expected @T<idx> after LEFT_JOIN, got {t_tok!r}.")
                    left_join_tables.append(int(m_t.group(1)))
                    continue
                m_t = _PTR_TABLE_RE.match(tok)
                m_fk = _PTR_FK_RE.match(tok)
                if m_t:
                    via_tables.append(int(m_t.group(1)))
                elif m_fk:
                    via_fks.append(int(m_fk.group(1)))
                else:
                    raise IRParseError(f"Expected @T<idx>, LEFT_JOIN @T<idx>, or @FK<idx> in VIA clause, got {tok!r}.")
            if not via_tables and not via_fks and not left_join_tables:
                raise IRParseError("VIA clause cannot be empty.")

        # 3. Optional WHERE clause
        predicates: List[Predicate] = []
        where_stops = {"GROUP", "HAVING", "ORDER", "LIMIT"} | stop_tokens
        if peek() == "WHERE":
            consume()
            while peek() is not None and peek() not in where_stops:
                connector = "AND"
                if peek() == "OR":
                    if not predicates:
                        raise IRParseError("WHERE clause cannot begin with OR.")
                    consume()
                    connector = "OR"
                col_tok = consume()
                m_col = _PTR_COL_RE.match(col_tok)
                if not m_col:
                    raise IRParseError(f"Expected @C<idx> in WHERE predicate, got {col_tok!r}.")
                col_idx = int(m_col.group(1))
                op_tok = consume()
                try:
                    op = CompOp(op_tok)
                except ValueError as exc:
                    raise IRParseError(f"Invalid comparison operator {op_tok!r}.") from exc
                if op.is_unary():
                    predicates.append(Predicate(col_index=col_idx, op=op, values=(), connector=connector))
                elif op.is_set_subq():
                    if is_subquery:
                        raise IRParseError("Nested subqueries (depth > 1) are not allowed.")
                    subq = parse_query_block(is_subquery=True)
                    if peek() != "END_SUBQ":
                        raise IRParseError(f"Subquery missing END_SUBQ, got {peek()!r}.")
                    consume()
                    predicates.append(
                        Predicate(col_index=col_idx, op=op, values=(), connector=connector, subquery=subq)
                    )
                elif op.is_list():
                    vals: List[LiteralExpr] = []
                    while peek() is not None and peek() != "LIT_END":
                        vals.append(parse_lit())
                    if peek() != "LIT_END":
                        raise IRParseError(f"{op.value} predicate missing terminating LIT_END.")
                    consume()
                    if not vals:
                        raise IRParseError(f"{op.value} predicate must contain at least one value.")
                    predicates.append(
                        Predicate(col_index=col_idx, op=op, values=tuple(vals), connector=connector)
                    )
                else:
                    if peek() == "SUBQ":
                        if is_subquery:
                            raise IRParseError("Nested subqueries (depth > 1) are not allowed.")
                        if not op.is_scalar_comp():
                            raise IRParseError(f"Scalar subquery invalid for operator {op.value}.")
                        consume()
                        subq = parse_query_block(is_subquery=True)
                        if peek() != "END_SUBQ":
                            raise IRParseError(f"Scalar subquery missing END_SUBQ, got {peek()!r}.")
                        consume()
                        predicates.append(
                            Predicate(col_index=col_idx, op=op, values=(), connector=connector, subquery=subq)
                        )
                    else:
                        val = parse_lit()
                        predicates.append(
                            Predicate(col_index=col_idx, op=op, values=(val,), connector=connector)
                        )
            if not predicates:
                raise IRParseError("WHERE clause cannot be empty.")

        # 4. Optional explicit GROUP clause (v1.2)
        group_by: List[int] = []
        group_stops = {"HAVING", "ORDER", "LIMIT"} | stop_tokens
        if peek() == "GROUP":
            consume()
            while peek() is not None and peek() not in group_stops:
                col_tok = consume()
                m_col = _PTR_COL_RE.match(col_tok)
                if not m_col:
                    raise IRParseError(f"Expected @C<idx> in GROUP clause, got {col_tok!r}.")
                group_by.append(int(m_col.group(1)))
            if not group_by:
                raise IRParseError("GROUP clause cannot be empty.")

        # 5. Optional HAVING clause (v1.2)
        having: List[HavingPredicate] = []
        having_stops = {"ORDER", "LIMIT"} | stop_tokens
        if peek() == "HAVING":
            consume()
            while peek() is not None and peek() not in having_stops:
                connector = "AND"
                if peek() == "OR":
                    if not having:
                        raise IRParseError("HAVING clause cannot begin with OR.")
                    consume()
                    connector = "OR"
                agg, col_idx = parse_simple_agg_operand()
                op_tok = consume()
                try:
                    op = CompOp(op_tok)
                except ValueError as exc:
                    raise IRParseError(f"Invalid HAVING comparison operator {op_tok!r}.") from exc
                if not op.is_scalar_comp():
                    raise IRParseError(f"HAVING requires scalar comparison operator, got {op.value}.")
                val = parse_lit()
                having.append(
                    HavingPredicate(agg=agg, col_index=col_idx, op=op, value=val, connector=connector)
                )
            if not having:
                raise IRParseError("HAVING clause cannot be empty.")

        # 6. Optional ORDER clause
        order_by: List[OrderItem] = []
        order_stops = {"LIMIT"} | stop_tokens
        if peek() == "ORDER":
            consume()
            while peek() is not None and peek() not in order_stops:
                key_tok = consume()
                if key_tok == "COUNT_ALL":
                    dir_tok = consume()
                    try:
                        direction = SortDir(dir_tok)
                    except ValueError as exc:
                        raise IRParseError(f"Expected ASC or DESC in ORDER clause, got {dir_tok!r}.") from exc
                    order_by.append(OrderItem(direction=direction, agg=AggOp.COUNT_ALL))
                    continue
                if key_tok in ("COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX"):
                    agg_o = AggOp(key_tok)
                    col_tok = consume()
                    m_col = _PTR_COL_RE.match(col_tok)
                    if not m_col:
                        raise IRParseError(f"Expected @C<idx> after ORDER {agg_o.value}, got {col_tok!r}.")
                    dir_tok = consume()
                    try:
                        direction = SortDir(dir_tok)
                    except ValueError as exc:
                        raise IRParseError(f"Expected ASC or DESC in ORDER clause, got {dir_tok!r}.") from exc
                    order_by.append(OrderItem(direction=direction, col_index=int(m_col.group(1)), agg=agg_o))
                    continue

                dir_tok = consume()
                try:
                    direction = SortDir(dir_tok)
                except ValueError as exc:
                    raise IRParseError(f"Expected ASC or DESC in ORDER clause, got {dir_tok!r}.") from exc
                m_col = _PTR_COL_RE.match(key_tok)
                m_sel = _PTR_SEL_RE.match(key_tok)
                if m_col:
                    order_by.append(OrderItem(direction=direction, col_index=int(m_col.group(1))))
                elif m_sel:
                    order_by.append(OrderItem(direction=direction, select_index=int(m_sel.group(1))))
                else:
                    raise IRParseError(f"Expected @C<idx>, @SEL_<idx>, or aggregate in ORDER clause, got {key_tok!r}.")
            if not order_by:
                raise IRParseError("ORDER clause cannot be empty.")

        # 7. Optional LIMIT clause
        limit: Optional[LiteralExpr] = None
        if peek() == "LIMIT":
            consume()
            limit = parse_lit()

        return QueryIR(
            select_items=tuple(select_items),
            distinct=distinct,
            via_tables=tuple(via_tables),
            via_fks=tuple(via_fks),
            left_join_tables=tuple(left_join_tables),
            predicates=tuple(predicates),
            group_by=tuple(group_by),
            having=tuple(having),
            order_by=tuple(order_by),
            limit=limit,
        )

    left = parse_query_block(is_subquery=False)
    if peek() in _SET_OP_TOKS:
        set_op = SetOp(consume())
        right = parse_query_block(is_subquery=False)
        if pos != n:
            raise IRParseError(f"Unexpected trailing tokens after compound query: {body[pos:]!r}.")
        return CompoundQueryIR(op=set_op, left=left, right=right)

    if pos != n:
        raise IRParseError(f"Unexpected trailing tokens in Pointer-IR: {body[pos:]!r}.")

    return left
