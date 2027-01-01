"""Input tokenization, anchor indexing, RAT-SQL relation matrix, and Pointer-IR action space."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, TYPE_CHECKING

from ..schema import Schema

if TYPE_CHECKING:
    from ..value_grounding import ValueGroundingResult


# Closed fixed Pointer-IR vocabulary:
#   IDs 0..53: legacy v1.0 / v1.1 Tier-1 tokens (frozen for 100% checkpoint backward compatibility)
#   IDs 54..70: v1.2 Tier-1.5 extension tokens (+17 tokens)
V11_IR_VOCAB_SIZE = 54
FIXED_IR_VOCAB: Tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<ABSTAIN_OOS>",
    "<ABSTAIN_AMBIG>",
    "SELECT",
    "SELECT_DISTINCT",
    "VIA",
    "WHERE",
    "ORDER",
    "LIMIT",
    "COUNT_ALL",
    "NONE",
    "COUNT",
    "COUNT_DISTINCT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "EQ",
    "NEQ",
    "LT",
    "LTE",
    "GT",
    "GTE",
    "LIKE_CONTAINS",
    "LIKE_PREFIX",
    "LIKE_SUFFIX",
    "IS_NULL",
    "IS_NOT_NULL",
    "IN_LIST",
    "ASC",
    "DESC",
    "LIT_SPAN",
    "LIT_END",
    "LIT_TRUE",
    "LIT_FALSE",
    "LIT_NUM_0",
    "LIT_NUM_1",
    "LIT_NUM_2",
    "LIT_NUM_3",
    "LIT_NUM_4",
    "LIT_NUM_5",
    "LIT_NUM_6",
    "LIT_NUM_7",
    "LIT_NUM_8",
    "LIT_NUM_9",
    "LIT_NUM_10",
    "@SEL_0",
    "@SEL_1",
    "@SEL_2",
    "@SEL_3",
    "@SEL_4",
    "@SEL_5",
    # --- v1.2 Tier-1.5 extension (IDs 54..70) ---
    "GROUP",
    "HAVING",
    "OR",
    "NOT_IN_LIST",
    "NOT_LIKE_CONTAINS",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "SUBQ",
    "IN_SUBQ",
    "NOT_IN_SUBQ",
    "END_SUBQ",
    "LEFT_JOIN",
    "EXPR_ADD",
    "EXPR_SUB",
    "EXPR_MUL",
    "EXPR_DIV",
)
FIXED_IR_TO_ID: Dict[str, int] = {tok: i for i, tok in enumerate(FIXED_IR_VOCAB)}

NUM_RAT_RELATIONS = 18  # 0..15 core schema/lexical relations; 16=q->col VAL_MATCH, 17=col->q VAL_MATCH


class SubwordTokenizer(Protocol):
    """Minimal protocol satisfied by both HF AutoTokenizer and custom BPE wrapper."""

    cls_token_id: int
    sep_token_id: int
    pad_token_id: int

    def encode_word(self, text: str) -> List[int]: ...


@dataclass(frozen=True)
class ActionSpace:
    """Dynamic unified action-id space for a single (schema, question) example."""

    num_tables: int
    num_columns: int
    num_fks: int
    num_q_tokens: int
    tok_to_id: Dict[str, int]
    id_to_tok: Tuple[str, ...]
    ir_vocab_size: int = len(FIXED_IR_VOCAB)

    @property
    def size(self) -> int:
        return len(self.id_to_tok)

    @property
    def fixed_end(self) -> int:
        return self.ir_vocab_size

    @property
    def table_start(self) -> int:
        return self.fixed_end

    @property
    def col_start(self) -> int:
        return self.table_start + self.num_tables

    @property
    def fk_start(self) -> int:
        return self.col_start + self.num_columns

    @property
    def span_start(self) -> int:
        return self.fk_start + self.num_fks


def build_action_space(
    schema: Schema,
    num_q_tokens: int,
    ir_vocab_size: int = len(FIXED_IR_VOCAB),
) -> ActionSpace:
    id_to_tok: List[str] = list(FIXED_IR_VOCAB[:ir_vocab_size])
    for i in range(schema.num_tables):
        id_to_tok.append(f"@T{i}")
    for j in range(schema.num_columns):
        id_to_tok.append(f"@C{j}")
    for k in range(len(schema.indexed_foreign_keys)):
        id_to_tok.append(f"@FK{k}")
    for q_i in range(num_q_tokens):
        id_to_tok.append(str(q_i))
    tok_to_id = {tok: idx for idx, tok in enumerate(id_to_tok)}
    return ActionSpace(
        num_tables=schema.num_tables,
        num_columns=schema.num_columns,
        num_fks=len(schema.indexed_foreign_keys),
        num_q_tokens=num_q_tokens,
        tok_to_id=tok_to_id,
        id_to_tok=tuple(id_to_tok),
        ir_vocab_size=ir_vocab_size,
    )


def expand_ir_tokens(tokens: Sequence[str]) -> List[str]:
    """Expand compact `LIT_SPAN(s,e)` into factorized `LIT_SPAN`, `s`, `e` for autoregressive decoding."""
    out: List[str] = []
    for tok in tokens:
        if tok.startswith("LIT_SPAN(") and tok.endswith(")"):
            inner = tok[len("LIT_SPAN(") : -1]
            s_str, e_str = [p.strip() for p in inner.split(",")]
            out.extend(["LIT_SPAN", s_str, e_str])
        else:
            out.append(tok)
    return out


@dataclass(frozen=True)
class EncodedInput:
    """Encoded [question + schema] sequence with anchor positions and RAT-SQL relation matrix."""

    input_ids: List[int]
    q_anchor_pos: List[int]
    t_anchor_pos: List[int]
    c_anchor_pos: List[int]
    fk_pairs: List[Tuple[int, int]]  # (from_c_anchor_pos, to_c_anchor_pos)
    rel_matrix: List[List[int]]  # S x S relation IDs in [0, NUM_RAT_RELATIONS-1]


def _stem(w: str) -> str:
    w = w.lower().strip("_")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _ident_stems(name: str) -> set[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return {_stem(p) for p in re.split(r"[^A-Za-z0-9]+", s) if p}


def encode_example(
    question_tokens: Sequence[str],
    schema: Schema,
    tokenizer: SubwordTokenizer,
    max_seq_len: int = 384,
    value_grounding: Optional["ValueGroundingResult"] = None,
) -> EncodedInput:
    """
    Serialize `[CLS] q_0 ... q_{L-1} [SEP] t_0 : type col_0 , ... [SEP]` and construct
    exact anchor positions and RAT-SQL schema-graph + lexical-match + optional DB value-match
    relation matrix. When `value_grounding is None`, output is bit-for-bit identical to v1.
    """
    input_ids: List[int] = [tokenizer.cls_token_id]
    q_anchor_pos: List[int] = []
    t_anchor_pos: List[int] = []
    c_anchor_pos: List[int] = []

    # Encode question words, tracking first subword index as the word anchor
    q_spans: List[Tuple[int, int]] = []
    for word in question_tokens:
        sub_ids = tokenizer.encode_word(word) or [tokenizer.sep_token_id]
        start = len(input_ids)
        if start + len(sub_ids) >= max_seq_len - 16:
            break
        q_anchor_pos.append(start)
        input_ids.extend(sub_ids)
        q_spans.append((start, len(input_ids)))

    # Pad any truncated question anchors to the last question position (rare; max_seq_len=384 covers v1)
    while len(q_anchor_pos) < len(question_tokens):
        q_anchor_pos.append(q_anchor_pos[-1] if q_anchor_pos else 0)

    input_ids.append(tokenizer.sep_token_id)

    # Encode schema tables and columns with explicit anchor positions
    col_to_tbl_idx: List[int] = []
    for t_idx, table in enumerate(schema.tables):
        t_pos = len(input_ids)
        if t_pos >= max_seq_len - 2:
            t_anchor_pos.append(len(input_ids) - 1)
        else:
            t_anchor_pos.append(t_pos)
            t_sub = tokenizer.encode_word(table.name.replace("_", " ")) or [tokenizer.sep_token_id]
            input_ids.extend(t_sub[: max(1, min(len(t_sub), max_seq_len - len(input_ids) - 1))])

        for col in [c for c in schema.indexed_columns if c.table_index == t_idx]:
            c_pos = len(input_ids)
            if c_pos >= max_seq_len - 2:
                c_anchor_pos.append(len(input_ids) - 1)
            else:
                c_anchor_pos.append(c_pos)
                col_text = f"{col.col_type.value.lower()} {col.name.replace('_', ' ')}"
                if value_grounding is not None:
                    hints = value_grounding.col_matched_values.get(col.index)
                    if not hints:
                        hints = value_grounding.col_enum_hints.get(col.index)
                    if hints:
                        # Keep cell-value hints concise so wide schemas never truncate columns
                        remaining_cols = max(1, schema.num_columns - col.index)
                        budget_left = (max_seq_len - 4) - len(input_ids)
                        if budget_left > remaining_cols * 4 + 8:
                            clean_hints = [h[:24] for h in hints[:3]]
                            col_text = f"{col_text} : {' , '.join(clean_hints)}"
                c_sub = tokenizer.encode_word(col_text) or [tokenizer.sep_token_id]
                input_ids.extend(c_sub[: max(1, min(len(c_sub), max_seq_len - len(input_ids) - 1))])
            col_to_tbl_idx.append(t_idx)

        if len(input_ids) < max_seq_len - 1:
            input_ids.append(tokenizer.sep_token_id)

    seq_len = len(input_ids)
    rel: List[List[int]] = [[0] * seq_len for _ in range(seq_len)]

    # 1. Question-internal links
    for i_a in range(len(q_spans)):
        pa = q_anchor_pos[i_a]
        for i_b in range(len(q_spans)):
            pb = q_anchor_pos[i_b]
            if i_a != i_b:
                rel[pa][pb] = 1

    # 2. Schema structure relations (table-owns-col, same-table, PK/FK)
    for col in schema.indexed_columns:
        cp = c_anchor_pos[col.index]
        tp = t_anchor_pos[col.table_index]
        rel[tp][cp] = 2
        rel[cp][tp] = 3
        if col.primary_key:
            rel[cp][cp] = 14
    for c1 in schema.indexed_columns:
        p1 = c_anchor_pos[c1.index]
        for c2 in schema.indexed_columns:
            if c1.index != c2.index and c1.table_index == c2.table_index:
                rel[p1][c_anchor_pos[c2.index]] = 4

    fk_pairs: List[Tuple[int, int]] = []
    for fk in schema.indexed_foreign_keys:
        cf = c_anchor_pos[fk.from_col_index]
        ct = c_anchor_pos[fk.to_col_index]
        tf = t_anchor_pos[fk.from_table_index]
        tt = t_anchor_pos[fk.to_table_index]
        fk_pairs.append((cf, ct))
        rel[cf][ct] = 5
        rel[ct][cf] = 6
        rel[tf][tt] = 5
        rel[tt][tf] = 6
        rel[cf][cf] = 15

    # 3. Lexical / stem matching links between question tokens and schema anchors (RAT-SQL linking!)
    q_stems = [_stem(w) for w in question_tokens]
    t_stems = [_ident_stems(t.name) for t in schema.tables]
    c_stems = [_ident_stems(c.name) for c in schema.indexed_columns]

    for qi, qs in enumerate(q_stems):
        if len(qs) < 2:
            continue
        qp = q_anchor_pos[qi]
        for ti, ts in enumerate(t_stems):
            tp = t_anchor_pos[ti]
            if qs in ts:
                rel[qp][tp] = 9
                rel[tp][qp] = 10
        for ci, cs in enumerate(c_stems):
            cp = c_anchor_pos[ci]
            if qs in cs:
                rel[qp][cp] = 13 if schema.indexed_columns[ci].primary_key else 7
                rel[cp][qp] = 8
            elif len(qs) >= 4 and any(qs in s or s in qs for s in cs if len(s) >= 4):
                if rel[qp][cp] == 0:
                    rel[qp][cp] = 11
                    rel[cp][qp] = 12

    # 4. Optional DB cell-value match edges (RAT-SQL v3 / Phase 5 H8: rel 16 = q->col VAL, 17 = col->q VAL)
    if value_grounding is not None and value_grounding.q_to_col_matches:
        for qi, ci in value_grounding.q_to_col_matches:
            if 0 <= qi < len(q_anchor_pos) and 0 <= ci < len(c_anchor_pos):
                qp = q_anchor_pos[qi]
                cp = c_anchor_pos[ci]
                rel[qp][cp] = 16
                rel[cp][qp] = 17
                tp = t_anchor_pos[schema.indexed_columns[ci].table_index]
                if rel[qp][tp] == 0:
                    rel[qp][tp] = 16
                    rel[tp][qp] = 17

    return EncodedInput(
        input_ids=input_ids,
        q_anchor_pos=q_anchor_pos,
        t_anchor_pos=t_anchor_pos,
        c_anchor_pos=c_anchor_pos,
        fk_pairs=fk_pairs,
        rel_matrix=rel,
    )
