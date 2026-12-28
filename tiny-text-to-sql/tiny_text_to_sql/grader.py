"""Read-only SQLite sandbox executor and multi-fixture semantic test-suite grader."""

from __future__ import annotations

from dataclasses import dataclass
import math
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .compiler import CompileError, validate_readonly_sql_policy
from .schema import Schema, quote_ident


@dataclass(frozen=True)
class DatabaseFixture:
    """One concrete database instance (table_name -> list of row tuples matching schema column order)."""

    fixture_id: str
    rows_by_table: Dict[str, Sequence[Tuple[Any, ...]]]


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    rows: Tuple[Tuple[Any, ...], ...] = ()
    column_names: Tuple[str, ...] = ()
    error: Optional[str] = None
    truncated: bool = False
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class FixtureComparison:
    fixture_id: str
    matched: bool
    gold_result: ExecutionResult
    pred_result: ExecutionResult
    reason: str = ""


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    fixtures_passed: int
    fixtures_total: int
    comparisons: Tuple[FixtureComparison, ...]
    failure_reason: Optional[str] = None


def build_sqlite_fixture_db(schema: Schema, fixture: DatabaseFixture, db_path: Path) -> None:
    """Create and populate a SQLite file for a fixture, then verify FK integrity before closing."""
    conn = sqlite3.connect(str(db_path))
    try:
        # Defer FK checks during bulk load so arbitrary table order / self-FKs load cleanly,
        # then strictly verify referential integrity with PRAGMA foreign_key_check.
        conn.execute("PRAGMA foreign_keys = OFF;")
        for ddl in schema.to_sqlite_ddl():
            conn.execute(ddl)
        for table in schema.tables:
            rows = fixture.rows_by_table.get(table.name, ())
            if not rows:
                continue
            placeholders = ", ".join("?" for _ in table.columns)
            cols_sql = ", ".join(quote_ident(c.name) for c in table.columns)
            sql = f"INSERT INTO {quote_ident(table.name)} ({cols_sql}) VALUES ({placeholders});"
            conn.executemany(sql, rows)
        conn.execute("PRAGMA foreign_keys = ON;")
        violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if violations:
            raise sqlite3.IntegrityError(
                f"Fixture '{fixture.fixture_id}' violates foreign keys: {violations[:5]}"
            )
        conn.commit()
    finally:
        conn.close()


def execute_readonly_query(
    db_path: Path,
    sql: str,
    params: Sequence[Any] = (),
    timeout_ms: float = 500.0,
    max_rows: int = 1000,
) -> ExecutionResult:
    """
    Execute a single read-only SELECT query inside an isolated read-only SQLite connection
    enforcing policy validation, PRAGMA query_only, timeout progress handler, and row cap.
    """
    try:
        validate_readonly_sql_policy(sql)
    except CompileError as exc:
        return ExecutionResult(ok=False, error=str(exc))

    t0 = time.perf_counter()
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=max(0.1, timeout_ms / 1000.0))
    try:
        conn.execute("PRAGMA query_only = ON;")
        deadline = t0 + (timeout_ms / 1000.0)

        def _progress_handler() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_progress_handler, 1000)

        cur = conn.execute(sql, tuple(params))
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]
        col_names = tuple(d[0] for d in (cur.description or ()))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(
            ok=True,
            rows=tuple(tuple(r) for r in fetched),
            column_names=col_names,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )
    except sqlite3.OperationalError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        msg = "Query timed out" if "interrupted" in str(exc).lower() else str(exc)
        return ExecutionResult(ok=False, error=msg, elapsed_ms=elapsed_ms)
    except sqlite3.DatabaseError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionResult(ok=False, error=str(exc), elapsed_ms=elapsed_ms)
    finally:
        conn.close()


def _normalize_cell(val: Any, float_tol: float) -> Tuple[str, Any]:
    """Canonicalize typed SQLite cell for exact/tolerance-aware comparison."""
    if val is None:
        return ("NULL", None)
    if isinstance(val, bool):
        return ("NUM", float(int(val)))
    if isinstance(val, (int, float)):
        if math.isnan(val):
            return ("NAN", "nan")
        # Round to tolerance bucket for unordered multiset hashing; pairwise checks use math.isclose
        return ("NUM", float(val))
    if isinstance(val, bytes):
        return ("BLOB", val)
    return ("TEXT", str(val))


def _cells_equal(a: Any, b: Any, float_tol: float) -> bool:
    ta, va = _normalize_cell(a, float_tol)
    tb, vb = _normalize_cell(b, float_tol)
    if ta != tb:
        return False
    if ta == "NUM":
        return math.isclose(va, vb, rel_tol=float_tol, abs_tol=float_tol)
    return va == vb


def _rows_equal(r1: Tuple[Any, ...], r2: Tuple[Any, ...], float_tol: float) -> bool:
    if len(r1) != len(r2):
        return False
    return all(_cells_equal(a, b, float_tol) for a, b in zip(r1, r2))


def compare_result_sets(
    gold_rows: Sequence[Tuple[Any, ...]],
    pred_rows: Sequence[Tuple[Any, ...]],
    require_order: bool = False,
    float_tol: float = 1e-6,
) -> Tuple[bool, str]:
    """
    Compare two typed result sets preserving duplicate multiplicity (bag semantics)
    or exact row sequence (list semantics when ORDER BY is required).
    """
    if len(gold_rows) != len(pred_rows):
        return False, f"Row count mismatch: gold={len(gold_rows)}, pred={len(pred_rows)}."

    if not gold_rows:
        return True, "Both empty."

    if len(gold_rows[0]) != len(pred_rows[0]):
        return (
            False,
            f"Column count mismatch: gold={len(gold_rows[0])}, pred={len(pred_rows[0])}.",
        )

    if require_order:
        for idx, (g_row, p_row) in enumerate(zip(gold_rows, pred_rows)):
            if not _rows_equal(g_row, p_row, float_tol):
                return False, f"Row mismatch at position {idx}: gold={g_row!r}, pred={p_row!r}."
        return True, "Exact ordered match."

    # Unordered multiset matching with float tolerance
    # Fast path: bucket by quantized key, verify with tolerance-aware matching
    unmatched = list(pred_rows)
    for g_row in gold_rows:
        found_idx: Optional[int] = None
        for j, p_row in enumerate(unmatched):
            if _rows_equal(g_row, p_row, float_tol):
                found_idx = j
                break
        if found_idx is None:
            return False, f"Gold row {g_row!r} missing from predicted multiset."
        unmatched.pop(found_idx)
    return True, "Exact multiset match."


def grade_query_suite(
    schema: Schema,
    fixtures: Sequence[DatabaseFixture],
    gold_sql: str,
    pred_sql: str,
    gold_params: Sequence[Any] = (),
    pred_params: Sequence[Any] = (),
    require_order: bool = False,
    float_tol: float = 1e-6,
    timeout_ms: float = 500.0,
    max_rows: int = 1000,
) -> GradeResult:
    """
    Execute gold and predicted SQL on every database fixture in isolated read-only SQLite DBs.
    Passes ONLY if semantic results match across ALL fixtures (preventing single-DB coincidental equality).
    """
    if not fixtures:
        raise ValueError("Test-suite grader requires at least one DatabaseFixture.")

    comparisons: List[FixtureComparison] = []
    passed_count = 0
    first_failure: Optional[str] = None

    with tempfile.TemporaryDirectory(prefix="tiny_sql_grade_") as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, fixture in enumerate(fixtures):
            db_path = tmp_root / f"fixture_{idx}_{fixture.fixture_id}.sqlite"
            build_sqlite_fixture_db(schema, fixture, db_path)

            gold_res = execute_readonly_query(
                db_path, gold_sql, gold_params, timeout_ms=timeout_ms, max_rows=max_rows
            )
            pred_res = execute_readonly_query(
                db_path, pred_sql, pred_params, timeout_ms=timeout_ms, max_rows=max_rows
            )

            if not gold_res.ok:
                reason = f"Gold query failed on fixture '{fixture.fixture_id}': {gold_res.error}"
                comparisons.append(
                    FixtureComparison(fixture.fixture_id, False, gold_res, pred_res, reason)
                )
                if first_failure is None:
                    first_failure = reason
                continue

            if not pred_res.ok:
                reason = f"Predicted query failed on fixture '{fixture.fixture_id}': {pred_res.error}"
                comparisons.append(
                    FixtureComparison(fixture.fixture_id, False, gold_res, pred_res, reason)
                )
                if first_failure is None:
                    first_failure = reason
                continue

            if gold_res.truncated or pred_res.truncated:
                reason = f"Row cap ({max_rows}) truncated results on fixture '{fixture.fixture_id}'."
                comparisons.append(
                    FixtureComparison(fixture.fixture_id, False, gold_res, pred_res, reason)
                )
                if first_failure is None:
                    first_failure = reason
                continue

            matched, msg = compare_result_sets(
                gold_res.rows,
                pred_res.rows,
                require_order=require_order,
                float_tol=float_tol,
            )
            if matched:
                passed_count += 1
            elif first_failure is None:
                first_failure = f"Fixture '{fixture.fixture_id}': {msg}"
            comparisons.append(
                FixtureComparison(fixture.fixture_id, matched, gold_res, pred_res, msg)
            )

    return GradeResult(
        passed=(passed_count == len(fixtures)),
        fixtures_passed=passed_count,
        fixtures_total=len(fixtures),
        comparisons=tuple(comparisons),
        failure_reason=first_failure,
    )
