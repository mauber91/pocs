"""
P0 Non-Neural Heuristic Baseline: lexical/char-ngram schema linker + rule-based Pointer-IR slot filler.

Zero learned parameters. Serves as the transparent Phase 2 floor baseline (v2/README.md P0)
to quantify how far pure string matching + rules go on synthetic splits vs. Spider / Spider-Syn.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .grammar_mask import PointerIRGrammarMask
from .ir import (
    AbstainIR,
    AbstainReason,
    AggOp,
    CompOp,
    ConstLiteral,
    OrderItem,
    Predicate,
    ProgramIR,
    QueryIR,
    SelectItem,
    SortDir,
    SpanLiteral,
    _WORD_NUMBERS,
    serialize_ir,
    tokenize_question,
)
from .schema import ColumnType, IndexedColumn, Schema


_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with", "by", "and", "or",
    "is", "are", "was", "were", "be", "have", "has", "had", "do", "does", "did", "all", "their",
    "that", "which", "who", "whose", "what", "show", "list", "find", "return", "select", "give",
    "me", "get", "compute", "values", "value", "entries", "options", "exist", "among", "across",
    "there", "we", "you", "each", "every", "per", "grouped", "where", "having", "ordered", "order",
    "sort", "sorted", "top", "first", "distinct", "unique", "different", "not", "null", "true",
    "false", "than", "more", "less", "over", "under", "above", "below", "at", "least", "most",
    "starting", "starts", "beginning", "begins", "contains", "ending", "ends", "equals", "equal",
    "since", "after", "before", "between", "how", "many", "number", "count", "total", "sum",
    "summed", "combined", "average", "avg", "mean", "maximum", "max", "highest", "largest",
    "biggest", "minimum", "min", "lowest", "smallest", "ascending", "descending", "asc", "desc",
})

_OOS_PATTERNS = (
    re.compile(r"\b(rolling|moving)\s+average\b", re.I),
    re.compile(r"^\s*(delete|drop|update|insert|alter|create)\b", re.I),
    re.compile(r"\brecursive\b", re.I),
)

_AMBIG_PATTERNS = (
    re.compile(r"\b(most\s+profitable|high\s+risk|sentiment\s+score|last\s+fiscal\s+quarter|strategic)\b", re.I),
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUM_RE = re.compile(r"^\$?\d+(?:,\d{3})*(?:\.\d+)?%?$")


def _stem(word: str) -> str:
    w = word.lower().strip("_")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _split_ident(name: str) -> List[str]:
    # Split snake_case and camelCase
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [_stem(p) for p in re.split(r"[^A-Za-z0-9]+", s) if p]


def _char_ngrams(s: str, n: int = 3) -> Set[str]:
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_tables_and_columns(
    question: str,
    q_tokens: Sequence[str],
    schema: Schema,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Lexical + stem + char-3gram schema linker returning scores for @T* and @C*."""
    q_content = [_stem(t) for t in q_tokens if t.lower() not in _STOPWORDS and not _NUM_RE.match(t)]
    q_set = set(q_content)
    q_lower = question.lower()
    q_ngrams = _char_ngrams(" ".join(q_content))

    table_scores: Dict[int, float] = {}
    for t_idx, table in enumerate(schema.tables):
        t_parts = _split_ident(table.name)
        exact = sum(1 for p in t_parts if p in q_set) / max(1, len(t_parts))
        substr = 0.5 if table.name.lower().replace("_", " ") in q_lower else 0.0
        ng = _jaccard(_char_ngrams(table.name), q_ngrams)
        table_scores[t_idx] = 2.0 * exact + substr + 0.8 * ng

    col_scores: Dict[int, float] = {}
    for col in schema.indexed_columns:
        c_parts = _split_ident(col.name)
        t_parts = _split_ident(col.table_name)
        # Filter generic "id" unless explicitly requested
        non_id_parts = [p for p in c_parts if p != "id"]
        if non_id_parts:
            exact = sum(1 for p in non_id_parts if p in q_set) / len(non_id_parts)
        else:
            exact = 1.0 if ("id" in q_set or "ids" in [t.lower() for t in q_tokens]) else 0.0

        # Exact phrase bonus (e.g. "total amount" matches total_amount)
        phrase = col.name.lower().replace("_", " ")
        phrase_bonus = 1.2 if (len(phrase) >= 3 and phrase in q_lower) else 0.0

        # Per-token max 3-gram similarity against question content tokens
        c_ng = _char_ngrams(col.name)
        best_tok_ng = max((_jaccard(c_ng, _char_ngrams(w)) for w in q_content), default=0.0)

        # Mild boost if owning table is also mentioned
        t_boost = 0.35 * table_scores[col.table_index]
        # Penalize pure PK `id` slightly when non-id columns match well
        id_penalty = -0.25 if (col.name.lower() == "id" and "id" not in q_set and "ids" not in [t.lower() for t in q_tokens]) else 0.0
        col_scores[col.index] = 2.2 * exact + phrase_bonus + 1.0 * best_tok_ng + t_boost + id_penalty

    return table_scores, col_scores


def predict_p0(
    question: str,
    schema: Schema,
    allow_abstain: bool = True,
) -> Tuple[ProgramIR, List[str]]:
    """
    Rule-based non-neural Pointer-IR predictor.
    Always verifies its emitted IR sequence against PointerIRGrammarMask (falling back to
    a guaranteed-valid minimal query if any heuristic clash occurs).
    """
    q_tokens = tokenize_question(question)
    q_low = question.lower()
    q_toks_low = [t.lower() for t in q_tokens]
    mask = PointerIRGrammarMask(schema, len(q_tokens), type_constrained=True)

    # 1. Explicit abstention rules
    if allow_abstain:
        for pat in _OOS_PATTERNS:
            if pat.search(question):
                prog = AbstainIR(AbstainReason.OOS)
                return prog, serialize_ir(prog)
        for pat in _AMBIG_PATTERNS:
            if pat.search(question):
                prog = AbstainIR(AbstainReason.AMBIG)
                return prog, serialize_ir(prog)

    table_scores, col_scores = score_tables_and_columns(question, q_tokens, schema)
    ranked_cols = sorted(schema.indexed_columns, key=lambda c: col_scores[c.index], reverse=True)
    ranked_tables = sorted(range(schema.num_tables), key=lambda t: table_scores[t], reverse=True)

    def best_col_of_type(
        allowed_types: Optional[Set[ColumnType]] = None,
        exclude: Set[int] = frozenset(),
        prefer_table: Optional[int] = None,
    ) -> Optional[IndexedColumn]:
        cands = [
            c for c in ranked_cols
            if c.index not in exclude and (allowed_types is None or c.col_type in allowed_types)
        ]
        if not cands:
            return None
        if prefer_table is not None:
            cands.sort(key=lambda c: col_scores[c.index] + (0.4 if c.table_index == prefer_table else 0.0), reverse=True)
        return cands[0]

    # 2. Detect DISTINCT
    distinct = any(w in q_toks_low for w in ("distinct", "unique", "different"))

    # 3. Detect LIMIT (e.g. "top 3", "top three", "first 5", "limit 2")
    limit_expr: Optional[SpanLiteral] = None
    limit_tok_idx: Optional[int] = None
    for i in range(len(q_tokens) - 1):
        if q_toks_low[i] in ("top", "first", "limit"):
            nxt = q_toks_low[i + 1]
            if nxt in _WORD_NUMBERS or nxt.isdigit():
                limit_expr = SpanLiteral(i + 1, i + 1)
                limit_tok_idx = i + 1
                break
        if q_toks_low[i] == "which" and i + 1 < len(q_tokens):
            nxt = q_toks_low[i + 1]
            if (nxt in _WORD_NUMBERS and _WORD_NUMBERS[nxt] >= 2) or nxt.isdigit():
                limit_expr = SpanLiteral(i + 1, i + 1)
                limit_tok_idx = i + 1
                break

    # 4. Detect Aggregation intent
    agg_op: AggOp = AggOp.NONE
    if re.search(r"\b(how\s+many|number\s+of|count\s+of|total\s+number)\b", q_low):
        agg_op = AggOp.COUNT_ALL
    elif re.search(r"\b(average|avg|mean)\b", q_low):
        agg_op = AggOp.AVG
    elif re.search(r"\b(sum|summed|total|combined)\b", q_low):
        agg_op = AggOp.SUM
    elif re.search(r"\b(maximum|max|highest|largest|most|biggest|oldest)\b", q_low) and limit_expr is None:
        agg_op = AggOp.MAX
    elif re.search(r"\b(minimum|min|lowest|smallest|least|youngest)\b", q_low) and limit_expr is None:
        agg_op = AggOp.MIN

    # 5. Detect WHERE predicates (dates, numbers, LIKE prefix, IS NOT NULL / IS NULL, boolean, capitalized text)
    predicates: List[Predicate] = []
    used_pred_cols: Set[int] = set()

    # 5a. IS NOT NULL / IS NULL
    if re.search(r"\b(is\s+not\s+null|non-null|recorded)\b", q_low):
        c = best_col_of_type({ColumnType.REAL, ColumnType.INT, ColumnType.TEXT})
        if c is not None:
            predicates.append(Predicate(c.index, CompOp.IS_NOT_NULL))
            used_pred_cols.add(c.index)
    elif re.search(r"\bis\s+null\b", q_low):
        c = best_col_of_type()
        if c is not None:
            predicates.append(Predicate(c.index, CompOp.IS_NULL))
            used_pred_cols.add(c.index)

    # 5b. LIKE_PREFIX ("starts with X", "beginning with X", "starting X")
    m_like = re.search(r"\b(?:starts\s+with|beginning\s+with|starting)\s+([A-Za-z0-9_]+)", question, re.I)
    if m_like:
        needle = m_like.group(1)
        if needle in q_tokens:
            idx = q_tokens.index(needle)
            c = best_col_of_type({ColumnType.TEXT})
            if c is not None:
                predicates.append(Predicate(c.index, CompOp.LIKE_PREFIX, (SpanLiteral(idx, idx),)))
                used_pred_cols.add(c.index)

    # 5c. Boolean filter ("is true", "enabled", "active")
    if re.search(r"\b(is\s+true|enabled)\b", q_low):
        c = best_col_of_type({ColumnType.BOOL})
        if c is not None:
            predicates.append(Predicate(c.index, CompOp.EQ, (ConstLiteral(True),)))
            used_pred_cols.add(c.index)

    # 5d. Date filter (YYYY-MM-DD token)
    for i, tok in enumerate(q_tokens):
        if _ISO_DATE_RE.match(tok):
            c = best_col_of_type({ColumnType.DATE})
            if c is not None and c.index not in used_pred_cols:
                window = " ".join(q_toks_low[max(0, i - 4) : i])
                if any(k in window for k in ("on or after", "since", "starting from", "at least")):
                    op = CompOp.GTE
                elif any(k in window for k in ("after", "greater", "above")):
                    op = CompOp.GT
                elif any(k in window for k in ("before", "less", "under")):
                    op = CompOp.LT
                else:
                    op = CompOp.EQ
                predicates.append(Predicate(c.index, op, (SpanLiteral(i, i),)))
                used_pred_cols.add(c.index)

    # 5e. Numeric filter (digits not consumed by LIMIT)
    for i, tok in enumerate(q_tokens):
        if i == limit_tok_idx:
            continue
        if _NUM_RE.match(tok):
            window_before = " ".join(q_toks_low[max(0, i - 5) : i])
            window_after = " ".join(q_toks_low[i + 1 : min(len(q_tokens), i + 4)])
            # Pick numeric column whose words appear closest to this number
            num_cols = [c for c in ranked_cols if c.col_type.is_numeric() and c.index not in used_pred_cols]
            if not num_cols:
                continue
            local_ctx = window_before + " " + window_after
            best_num = max(
                num_cols,
                key=lambda c: col_scores[c.index]
                + 2.5 * sum(1 for p in _split_ident(c.name) if p != "id" and p in local_ctx),
            )
            if any(k in window_before for k in ("at least", ">=", "on or after")) or "or more" in window_after:
                op = CompOp.GTE
            elif any(k in window_before for k in ("at most", "<=")) or "or less" in window_after:
                op = CompOp.LTE
            elif any(k in window_before for k in ("greater", "over", "above", "more than", ">")):
                op = CompOp.GT
            elif any(k in window_before for k in ("less", "under", "below", "<")):
                op = CompOp.LT
            else:
                op = CompOp.EQ
            predicates.append(Predicate(best_num.index, op, (SpanLiteral(i, i),)))
            used_pred_cols.add(best_num.index)

    # 5f. Capitalized entity literal filter (e.g., "France", "North", "Honors")
    if not any(p.op in (CompOp.EQ, CompOp.IN_LIST, CompOp.LIKE_PREFIX) for p in predicates):
        cap_spans: List[int] = []
        for i, tok in enumerate(q_tokens):
            if i == 0:
                continue  # skip sentence-initial capitalization
            if tok[0].isupper() and tok.lower() not in _STOPWORDS and not _NUM_RE.match(tok):
                # Exclude words that directly match a table/column name
                if _stem(tok) not in {p for c in schema.indexed_columns for p in _split_ident(c.name)}:
                    cap_spans.append(i)
        if cap_spans:
            c = best_col_of_type({ColumnType.TEXT}, exclude=used_pred_cols)
            if c is not None:
                if len(cap_spans) >= 2 and ("or" in q_toks_low or "/" in question):
                    predicates.append(
                        Predicate(c.index, CompOp.IN_LIST, tuple(SpanLiteral(i, i) for i in cap_spans[:3]))
                    )
                else:
                    predicates.append(Predicate(c.index, CompOp.EQ, (SpanLiteral(cap_spans[0], cap_spans[0]),)))
                used_pred_cols.add(c.index)

    # 6. Build SELECT (+ GROUP BY cue)
    has_groupby_cue = bool(re.search(r"\b(for\s+each|per|grouped\s+by|each|by)\b", q_low))
    select_items: List[SelectItem] = []

    if agg_op == AggOp.COUNT_ALL:
        if has_groupby_cue:
            g_col = best_col_of_type({ColumnType.TEXT, ColumnType.INT}, exclude=used_pred_cols)
            if g_col is not None:
                select_items.append(SelectItem(AggOp.NONE, g_col.index))
        select_items.append(SelectItem(AggOp.COUNT_ALL, None))
    elif agg_op != AggOp.NONE:
        allowed_t = {ColumnType.INT, ColumnType.REAL} if agg_op in (AggOp.SUM, AggOp.AVG) else {
            ColumnType.INT, ColumnType.REAL, ColumnType.DATE, ColumnType.TEXT
        }
        agg_col = best_col_of_type(allowed_t)
        if agg_col is not None:
            if has_groupby_cue or limit_expr is not None:
                g_col = best_col_of_type(exclude={agg_col.index})
                if g_col is not None:
                    select_items.append(SelectItem(AggOp.NONE, g_col.index))
            select_items.append(SelectItem(agg_op, agg_col.index))
    else:
        # Plain projection: pick top-scoring column not already exclusively a filter if possible
        proj_col = best_col_of_type(exclude=used_pred_cols) or ranked_cols[0]
        select_items.append(SelectItem(AggOp.NONE, proj_col.index))

    if not select_items:
        select_items.append(SelectItem(AggOp.NONE, ranked_cols[0].index))

    # 7. ORDER BY detection
    order_by: List[OrderItem] = []
    if limit_expr is not None or re.search(r"\b(order(ed)?\s+by|sort(ed)?\s+by|ascending|descending)\b", q_low):
        desc = bool(re.search(r"\b(desc|descending|highest|largest|biggest|most|top)\b", q_low))
        direction = SortDir.DESC if desc else SortDir.ASC
        has_agg = any(si.agg != AggOp.NONE for si in select_items)
        if has_agg:
            agg_sel_idx = next(i for i, si in enumerate(select_items) if si.agg != AggOp.NONE)
            order_by.append(OrderItem(direction, select_index=agg_sel_idx))
            # Tie-breaker if bare group col present
            bare_cols = [si.col_index for si in select_items if si.agg == AggOp.NONE and si.col_index is not None]
            if bare_cols:
                order_by.append(OrderItem(SortDir.ASC, col_index=bare_cols[0]))
        else:
            ord_col = best_col_of_type({ColumnType.INT, ColumnType.REAL, ColumnType.DATE}) or ranked_cols[0]
            order_by.append(OrderItem(direction, col_index=ord_col.index))

    # 8. VIA table if SELECT COUNT(*) only and multi-table schema
    via_tables: Tuple[int, ...] = ()
    touched_cols = [si.col_index for si in select_items if si.col_index is not None] + [p.col_index for p in predicates]
    if not touched_cols and schema.num_tables > 1:
        via_tables = (ranked_tables[0],)

    prog = QueryIR(
        select_items=tuple(select_items),
        distinct=distinct,
        via_tables=via_tables,
        predicates=tuple(predicates),
        order_by=tuple(order_by),
        limit=limit_expr,
    )
    tokens = serialize_ir(prog)
    if not mask.validate_sequence(tokens):
        # Safe guaranteed-valid fallback
        fallback = QueryIR(select_items=(SelectItem(AggOp.NONE, ranked_cols[0].index),))
        return fallback, serialize_ir(fallback)
    return prog, tokens
