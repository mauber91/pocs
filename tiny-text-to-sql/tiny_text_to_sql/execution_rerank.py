"""
Execution-Guided Beam Reranker & Safe Canonical DB Value Snapper (Phase 5 / H8).

Given top-K grammar-masked Pointer-IR beams, compiles and executes each candidate
against the active read-only SQLite database (or fixture), optionally snaps zero-row
string `WHERE` predicates to canonical DB cell values (e.g., 'dogs' -> 'dog'), and
selects the best execution-verified SQL candidate with zero extra model parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .compiler import compile_ir
from .ir import CompOp, QueryIR, parse_ir
from .schema import Schema
from .value_grounding import DBValueIndex


@dataclass(frozen=True)
class RerankCandidate:
    beam_rank: int
    log_prob: float
    ir_tokens: List[str]
    sql: str
    params: Tuple[Any, ...]
    exec_ok: bool
    non_empty: bool
    snapped: bool
    row_count: int


def is_meaningful_non_empty(rows: Sequence[Tuple[Any, ...]]) -> bool:
    """True when SQLite returns >=1 meaningful row (not empty, not single [0] or [None])."""
    if not rows:
        return False
    if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, None, ""):
        return False
    return True


def execute_sqlite_quick(
    sqlite_path: Path,
    sql: str,
    params: Sequence[Any],
    timeout_ms: float = 1500.0,
) -> Tuple[bool, List[Tuple[Any, ...]]]:
    uri = sqlite_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=max(0.2, timeout_ms / 1000.0))
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.execute("PRAGMA query_only = ON;")
        cur = conn.execute(sql, tuple(params))
        rows = cur.fetchmany(500)
        return True, [tuple(r) for r in rows]
    except Exception:  # noqa: BLE001
        return False, []
    finally:
        conn.close()


def _try_snap_params(
    program: QueryIR,
    sql: str,
    params: Tuple[Any, ...],
    db_index: Optional[DBValueIndex],
) -> Optional[Tuple[Any, ...]]:
    """
    If any EQ/NEQ string filter parameter has a canonical DB match in `db_index`
    that differs from the raw parameter (e.g. 'dogs' -> 'dog'), return updated params.
    """
    if db_index is None or not params or not program.predicates:
        return None

    # Walk program predicates in exact compiler emission order to align `?` slots
    new_params = list(params)
    changed = False
    p_idx = 0
    for f in program.predicates:
        if f.op in (CompOp.IS_NULL, CompOp.IS_NOT_NULL):
            continue
        if f.op == CompOp.IN_LIST:
            for _ in f.values:
                if p_idx < len(new_params) and isinstance(new_params[p_idx], str):
                    snapped = db_index.snap_literal_value(f.col_index, new_params[p_idx])
                    if snapped is not None:
                        new_params[p_idx] = snapped
                        changed = True
                p_idx += 1
            continue
        # Single-value filter
        if p_idx < len(new_params):
            if f.op in (CompOp.EQ, CompOp.NEQ) and isinstance(new_params[p_idx], str):
                snapped = db_index.snap_literal_value(f.col_index, new_params[p_idx])
                if snapped is not None:
                    new_params[p_idx] = snapped
                    changed = True
            p_idx += 1

    return tuple(new_params) if changed else None


def rerank_beams_with_execution(
    beams: Sequence[Tuple[List[str], float]],
    schema: Schema,
    question_tokens: Sequence[str],
    exec_fn: Callable[[str, Tuple[Any, ...]], Tuple[bool, List[Tuple[Any, ...]]]],
    db_index: Optional[DBValueIndex] = None,
    max_logprob_margin: float = 2.5,
    enable_value_snapping: bool = True,
) -> Optional[RerankCandidate]:
    """
    Evaluate compiled beams with local SQLite execution and select the highest-scoring
    execution-verified candidate.

    Selection policy (completely unsupervised & zero-leakage):
      1. Never override an explicit top-1 abstention beam.
      2. If a beam executes with 0 rows and `enable_value_snapping` is True, try snapping
         string EQ/NEQ params to canonical DB values via `db_index` (small penalty `-0.15`
         so exact matches always win over snapped ones).
      3. Prefer valid, non-empty SQLite executions within `max_logprob_margin` of the best
         valid beam's log-prob; otherwise fall back to the highest log-prob valid beam.
    """
    if not beams:
        return None
    top_toks = beams[0][0]
    if len(top_toks) >= 2 and top_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
        return None

    cands: List[RerankCandidate] = []
    for rank, (btoks, score) in enumerate(beams):
        if len(btoks) >= 2 and btoks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            continue
        try:
            prog = parse_ir(btoks)
            comp = compile_ir(prog, schema, question_tokens)
            if comp.abstained or not comp.sql:
                continue
        except Exception:  # noqa: BLE001
            continue

        ok, rows = exec_fn(comp.sql, tuple(comp.params))
        non_empty = ok and is_meaningful_non_empty(rows)
        cands.append(
            RerankCandidate(
                beam_rank=rank,
                log_prob=float(score),
                ir_tokens=list(btoks),
                sql=comp.sql,
                params=tuple(comp.params),
                exec_ok=ok,
                non_empty=non_empty,
                snapped=False,
                row_count=len(rows),
            )
        )

        # If valid SQL returned empty/zero rows, try canonical DB value snapping
        if enable_value_snapping and ok and not non_empty and db_index is not None and isinstance(prog, QueryIR):
            snapped_params = _try_snap_params(prog, comp.sql, tuple(comp.params), db_index)
            if snapped_params is not None:
                ok_s, rows_s = exec_fn(comp.sql, snapped_params)
                if ok_s and is_meaningful_non_empty(rows_s):
                    cands.append(
                        RerankCandidate(
                            beam_rank=rank,
                            log_prob=float(score) - 0.15,
                            ir_tokens=list(btoks),
                            sql=comp.sql,
                            params=snapped_params,
                            exec_ok=True,
                            non_empty=True,
                            snapped=True,
                            row_count=len(rows_s),
                        )
                    )

    if not cands:
        return None

    # Sort valid candidates by log_prob descending (preserving beam rank on ties)
    valid = [c for c in cands if c.exec_ok]
    if not valid:
        return cands[0]
    valid.sort(key=lambda c: (-c.log_prob, c.beam_rank, c.snapped))
    best_lp = valid[0].log_prob

    # Prefer the highest-probability non-empty execution within margin
    non_empty_in_margin = [c for c in valid if c.non_empty and (best_lp - c.log_prob) <= max_logprob_margin]
    if non_empty_in_margin:
        return non_empty_in_margin[0]
    return valid[0]
