"""
Fast, zero-parameter SQLite Value / Cell Grounding Engine (Phase 5 / H8).

Extracts distinct cell values from any read-only SQLite database (or in-memory
Synthetic `DatabaseFixture`) in <2 ms per DB (cached), matches question n-grams
against actual DB cell values (exact, singular/plural stem, and word-boundary
containment), identifies compact categorical enum columns, and provides safe
canonical DB value snapping for execution-guided decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .grader import DatabaseFixture
from .schema import ColumnType, Schema


_STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "in", "on", "to", "for", "with", "by", "at", "from",
    "is", "are", "was", "were", "be", "been", "being", "and", "or", "not", "no",
    "all", "any", "what", "which", "who", "whom", "whose", "where", "when", "why",
    "how", "many", "much", "show", "list", "find", "get", "give", "me", "tell",
    "return", "select", "display", "print", "that", "this", "these", "those",
    "have", "has", "had", "do", "does", "did", "can", "could", "would", "should",
    "name", "names", "number", "count", "average", "avg", "total", "sum", "max",
    "maximum", "min", "minimum", "most", "least", "highest", "lowest", "largest",
    "smallest", "biggest", "oldest", "youngest", "newest", "first", "last", "top",
    "order", "ordered", "sort", "sorted", "ascending", "descending", "each", "per",
    "every", "than", "more", "less", "greater", "fewer", "higher", "lower", "over",
    "under", "above", "below", "between", "after", "before", "during", "since",
    "different", "distinct", "unique", "their", "there", "them", "they", "it",
    "its", "also", "only", "both", "one", "two", "three", "four", "five", "id",
    "ids", "type", "types", "year", "years", "date", "time", "age", "ages",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_text(s: str) -> str:
    return " ".join(_NON_ALNUM_RE.sub(" ", s.lower()).split())


def _stem_word(w: str) -> str:
    w = w.lower().strip("_")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("es") and not w.endswith("ees"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _stem_phrase(s: str) -> Tuple[str, ...]:
    norm = _norm_text(s)
    if not norm:
        return ()
    return tuple(_stem_word(tok) for tok in norm.split())


def _clean_cell_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, bytes):
        try:
            s = v.decode("utf-8", errors="replace").strip()
        except Exception:  # noqa: BLE001
            return None
    elif isinstance(v, bool):
        s = "true" if v else "false"
    else:
        s = str(v).strip()
    if not s or len(s) > 48:
        return None
    return s


@dataclass
class ColumnValueInfo:
    col_index: int
    table_name: str
    col_name: str
    col_type: ColumnType
    distinct_values: List[str] = field(default_factory=list)
    exact_map: Dict[str, str] = field(default_factory=dict)  # norm -> canonical DB string
    stem_map: Dict[Tuple[str, ...], str] = field(default_factory=dict)  # stemmed tuple -> canonical
    token_index: Dict[str, List[str]] = field(default_factory=dict)  # single stemmed token -> canonical values containing it
    enum_values: List[str] = field(default_factory=list)  # populated when 2 <= distinct <= 6 and short


@dataclass
class ValueGroundingResult:
    """Matched DB cell values and enum hints for a single (question, schema, DB) query."""

    col_matched_values: Dict[int, List[str]]
    col_enum_hints: Dict[int, List[str]]
    q_to_col_matches: List[Tuple[int, int]]  # (q_token_idx, col_idx) for RAT value-match edges


class DBValueIndex:
    """In-memory index of distinct cell values for one SQLite DB or Synthetic fixture."""

    def __init__(self, db_id: str, columns: Dict[int, ColumnValueInfo]) -> None:
        self.db_id = db_id
        self.columns = columns

    @classmethod
    def from_sqlite(
        cls,
        db_id: str,
        sqlite_path: Path,
        schema: Schema,
        max_distinct_per_col: int = 2500,
    ) -> "DBValueIndex":
        cols: Dict[int, ColumnValueInfo] = {}
        uri = sqlite_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
            conn.execute("PRAGMA query_only = ON;")
            # Map actual SQLite table/column names case-insensitively
            tbl_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
            actual_tables = {r[0].lower(): r[0] for r in tbl_rows}
            actual_cols_by_tbl: Dict[str, Dict[str, str]] = {}
            for tl, t_actual in actual_tables.items():
                try:
                    cinfo = conn.execute(f'PRAGMA table_info("{t_actual}")').fetchall()
                    actual_cols_by_tbl[tl] = {c[1].lower(): c[1] for c in cinfo}
                except Exception:  # noqa: BLE001
                    actual_cols_by_tbl[tl] = {}

            for col in schema.indexed_columns:
                # Focus on TEXT/BOOL/DATE/categorical columns (skip pure numeric PK/FK IDs)
                if col.col_type in (ColumnType.INT, ColumnType.REAL) and (
                    col.primary_key or any(fk.from_col_index == col.index for fk in schema.indexed_foreign_keys)
                ):
                    continue
                if col.col_type == ColumnType.REAL:
                    continue

                t_actual = actual_tables.get(col.table_name.lower())
                if not t_actual:
                    continue
                c_actual = actual_cols_by_tbl.get(col.table_name.lower(), {}).get(col.name.lower())
                if not c_actual:
                    continue

                try:
                    # Full distinct scan for normal DBs (<50 MB); bounded inner scan for 500MB+ BIRD/Spider2 DBs
                    large_db = sqlite_path.stat().st_size > (50 * 1024 * 1024)
                    if large_db:
                        q = (
                            f'SELECT DISTINCT "{c_actual}" FROM (SELECT "{c_actual}" FROM "{t_actual}" LIMIT 25000) '
                            f'WHERE "{c_actual}" IS NOT NULL LIMIT {int(max_distinct_per_col)}'
                        )
                    else:
                        q = (
                            f'SELECT DISTINCT "{c_actual}" FROM "{t_actual}" '
                            f'WHERE "{c_actual}" IS NOT NULL LIMIT {int(max_distinct_per_col)}'
                        )
                    raw_vals = [r[0] for r in conn.execute(q).fetchall()]
                except sqlite3.Error:
                    raw_vals = []

                info = _build_col_info(col.index, col.table_name, col.name, col.col_type, raw_vals)
                if info.distinct_values:
                    cols[col.index] = info
        finally:
            conn.close()
        return cls(db_id=db_id, columns=cols)

    @classmethod
    def from_fixture(
        cls,
        db_id: str,
        fixture: DatabaseFixture,
        schema: Schema,
    ) -> "DBValueIndex":
        cols: Dict[int, ColumnValueInfo] = {}
        rows_by_tbl = {k.lower(): v for k, v in fixture.rows_by_table.items()}
        # Map global col_index -> local column index within its table
        local_pos: Dict[int, int] = {}
        for t_idx, tbl in enumerate(schema.tables):
            t_cols = [c for c in schema.indexed_columns if c.table_index == t_idx]
            for li, c in enumerate(t_cols):
                local_pos[c.index] = li

        for col in schema.indexed_columns:
            if col.col_type == ColumnType.REAL:
                continue
            if col.col_type == ColumnType.INT and (
                col.primary_key or any(fk.from_col_index == col.index for fk in schema.indexed_foreign_keys)
            ):
                continue
            t_rows = rows_by_tbl.get(col.table_name.lower(), ())
            li = local_pos[col.index]
            seen: List[Any] = []
            seen_set: Set[str] = set()
            for r in t_rows:
                val: Any = None
                if isinstance(r, dict):
                    val = r.get(col.name)
                    if val is None:
                        for rk, rv in r.items():
                            if rk.lower() == col.name.lower():
                                val = rv
                                break
                elif isinstance(r, (tuple, list)) and li < len(r):
                    val = r[li]
                if val is not None:
                    sv = str(val)
                    if sv not in seen_set:
                        seen_set.add(sv)
                        seen.append(val)
            info = _build_col_info(col.index, col.table_name, col.name, col.col_type, seen)
            if info.distinct_values:
                cols[col.index] = info
        return cls(db_id=db_id, columns=cols)

    @classmethod
    def from_cell_dict(
        cls,
        db_id: str,
        cells_by_col_str: Dict[str, Sequence[Any]],
        schema: Schema,
    ) -> "DBValueIndex":
        cols: Dict[int, ColumnValueInfo] = {}
        for col in schema.indexed_columns:
            raw_vals = cells_by_col_str.get(str(col.index))
            if not raw_vals:
                continue
            info = _build_col_info(col.index, col.table_name, col.name, col.col_type, raw_vals)
            if info.distinct_values:
                cols[col.index] = info
        return cls(db_id=db_id, columns=cols)

    def match_question(
        self,
        question_tokens: Sequence[str],
        schema: Schema,
        max_vals_per_col: int = 2,
        max_enum_vals: int = 3,
        include_enums: bool = True,
    ) -> ValueGroundingResult:
        """Match question 1..3-grams against DB cell values and collect compact enum hints."""
        # Pre-normalize question tokens
        n_q = len(question_tokens)
        q_raw = [str(t) for t in question_tokens]
        q_norm = [_norm_text(t) for t in q_raw]
        q_stems = [_stem_word(t) if t else "" for t in q_norm]

        # Score matches per (col_idx, canonical_val): (priority, ngram_len, q_indices)
        # priority: 3=exact, 2=stem, 1=word-boundary token inside multi-word value
        col_matches: Dict[int, Dict[str, Tuple[int, int, List[int]]]] = {}
        q_to_col_set: Set[Tuple[int, int]] = set()

        def _record(ci: int, val: str, prio: int, nlen: int, q_idxs: List[int]) -> None:
            bucket = col_matches.setdefault(ci, {})
            prev = bucket.get(val)
            if prev is None or (prio, nlen) > (prev[0], prev[1]):
                bucket[val] = (prio, nlen, q_idxs)
            for qi in q_idxs:
                q_to_col_set.add((qi, ci))

        # Build candidate n-grams (longest first: 3, 2, 1)
        for nlen in (3, 2, 1):
            for start in range(0, n_q - nlen + 1):
                toks_n = [q_norm[k] for k in range(start, start + nlen)]
                if any(not t for t in toks_n):
                    continue
                phrase_norm = " ".join(toks_n)
                # Filter noisy 1-grams
                if nlen == 1:
                    w = toks_n[0]
                    raw_w = q_raw[start]
                    if w in _STOPWORDS:
                        continue
                    # Allow 1-char uppercase single-letter codes like 'F', 'M', 'T', 'A', 'B' if quoted or standalone uppercase,
                    # otherwise require len >= 2
                    if len(w) < 2 and not (len(raw_w) == 1 and raw_w.isupper()):
                        continue
                    # Pure small integers match too many year/count/age columns noisily unless 4-digit year or exact text col
                    is_pure_num = w.isdigit()
                else:
                    # Skip n-grams made entirely of stopwords
                    if all(t in _STOPWORDS for t in toks_n):
                        continue
                    is_pure_num = False

                phrase_stem = tuple(q_stems[k] for k in range(start, start + nlen))
                q_idxs = list(range(start, start + nlen))

                for ci, info in self.columns.items():
                    # For pure integers, only match TEXT columns or 4-digit years (avoid matching "2" to every INT col)
                    if is_pure_num and info.col_type != ColumnType.TEXT:
                        if not (len(phrase_norm) == 4 and phrase_norm.startswith(("19", "20"))):
                            continue

                    # 1. Exact normalized match
                    exact_val = info.exact_map.get(phrase_norm)
                    if exact_val is not None:
                        _record(ci, exact_val, 3, nlen, q_idxs)
                        continue

                    # 2. Stemmed match (only for TEXT cols or multi-word phrases, len >= 3)
                    if info.col_type == ColumnType.TEXT and (nlen >= 2 or len(phrase_norm) >= 3):
                        stem_val = info.stem_map.get(phrase_stem)
                        if stem_val is not None:
                            _record(ci, stem_val, 2, nlen, q_idxs)
                            continue

                    # 3. Single-token boundary match inside multi-word TEXT value (e.g. "France" in "Air France")
                    # Only for distinctive words (len >= 4, not numeric, not stopword) and if few hits (<= 3)
                    if (
                        nlen == 1
                        and info.col_type == ColumnType.TEXT
                        and not is_pure_num
                        and len(phrase_stem[0]) >= 4
                    ):
                        hits = info.token_index.get(phrase_stem[0])
                        if hits and len(hits) <= 3:
                            for hv in hits[:max_vals_per_col]:
                                _record(ci, hv, 1, 1, q_idxs)

        # Finalize top-k matched values per column
        col_matched_values: Dict[int, List[str]] = {}
        for ci, bucket in col_matches.items():
            ranked = sorted(
                bucket.items(),
                key=lambda kv: (-kv[1][0], -kv[1][1], len(kv[0]), kv[0].lower()),
            )
            col_matched_values[ci] = [kv[0] for kv in ranked[:max_vals_per_col]]

        # Collect compact enum hints for TEXT/BOOL columns with no direct match
        col_enum_hints: Dict[int, List[str]] = {}
        if include_enums:
            for ci, info in self.columns.items():
                if ci in col_matched_values:
                    continue
                if info.enum_values:
                    col_enum_hints[ci] = info.enum_values[:max_enum_vals]

        # Only keep q_to_col_matches for priority >= 2 or matched columns (keep precision high)
        filtered_edges: List[Tuple[int, int]] = []
        for ci, bucket in col_matches.items():
            top_vals = set(col_matched_values.get(ci, ()))
            for val, (prio, _nlen, q_idxs) in bucket.items():
                if val in top_vals and prio >= 2:
                    for qi in q_idxs:
                        filtered_edges.append((qi, ci))
                elif val in top_vals and prio == 1 and len(bucket) == 1:
                    for qi in q_idxs:
                        filtered_edges.append((qi, ci))

        filtered_edges = sorted(set(filtered_edges))
        return ValueGroundingResult(
            col_matched_values=col_matched_values,
            col_enum_hints=col_enum_hints,
            q_to_col_matches=filtered_edges,
        )

    def snap_literal_value(self, col_index: int, raw_value: str) -> Optional[str]:
        """
        Safely map a candidate WHERE string literal to its exact canonical value in `col_index`
        when the raw literal yields 0 rows (e.g. 'dogs' -> 'dog', 'france' -> 'France',
        or unique unambiguous token match). Returns None if already exact or ambiguous.
        """
        info = self.columns.get(col_index)
        if info is None or info.col_type != ColumnType.TEXT:
            return None
        s = str(raw_value).strip()
        if not s:
            return None
        norm = _norm_text(s)
        if not norm:
            return None
        # 1. Exact normalized match (handles punctuation/whitespace differences)
        exact = info.exact_map.get(norm)
        if exact is not None and exact.lower() != s.lower():
            return exact
        # 2. Stemmed match (handles singular/plural like 'dogs' -> 'dog', 'students' -> 'student')
        st = _stem_phrase(s)
        if st:
            sm = info.stem_map.get(st)
            if sm is not None and sm.lower() != s.lower():
                return sm
        # 3. Unique unambiguous token match (only if exactly 1 distinct DB value contains this >=4-char stem)
        if len(st) == 1 and len(st[0]) >= 4:
            hits = info.token_index.get(st[0], ())
            if len(hits) == 1 and hits[0].lower() != s.lower():
                return hits[0]
        return None


def _build_col_info(
    col_index: int,
    table_name: str,
    col_name: str,
    col_type: ColumnType,
    raw_vals: Sequence[Any],
) -> ColumnValueInfo:
    distinct: List[str] = []
    exact_map: Dict[str, str] = {}
    stem_map: Dict[Tuple[str, ...], str] = {}
    token_index: Dict[str, List[str]] = {}

    for rv in raw_vals:
        s = _clean_cell_str(rv)
        if s is None:
            continue
        distinct.append(s)
        norm = _norm_text(s)
        if norm and norm not in exact_map:
            exact_map[norm] = s
        if col_type == ColumnType.TEXT:
            st = _stem_phrase(s)
            if st and st not in stem_map:
                stem_map[st] = s
            # Token index for multi-word values (up to 6 tokens)
            if 1 < len(st) <= 6:
                for tok in set(st):
                    if len(tok) >= 4 and tok not in _STOPWORDS:
                        lst = token_index.setdefault(tok, [])
                        if len(lst) < 5 and s not in lst:
                            lst.append(s)

    # Compact enum detection (only for TEXT / BOOL columns with 2..6 short distinct values)
    enum_values: List[str] = []
    if col_type in (ColumnType.TEXT, ColumnType.BOOL) and 2 <= len(distinct) <= 6:
        if all(len(v) <= 18 for v in distinct):
            enum_values = sorted(distinct, key=lambda x: (len(x), x.lower()))

    return ColumnValueInfo(
        col_index=col_index,
        table_name=table_name,
        col_name=col_name,
        col_type=col_type,
        distinct_values=distinct,
        exact_map=exact_map,
        stem_map=stem_map,
        token_index=token_index,
        enum_values=enum_values,
    )


class DBValueIndexCache:
    """Lazy cache of `DBValueIndex` instances keyed by `(source_kind, db_id)`."""

    def __init__(self, spider_db_root: Optional[Path] = None) -> None:
        self.spider_db_root = spider_db_root
        self._cache: Dict[str, Optional[DBValueIndex]] = {}

    def get_for_sqlite(self, db_id: str, schema: Schema, sqlite_path: Optional[Path] = None) -> Optional[DBValueIndex]:
        key = f"sqlite::{db_id}"
        if key not in self._cache:
            path = sqlite_path
            if path is None and self.spider_db_root is not None:
                path = self.spider_db_root / db_id / f"{db_id}.sqlite"
            if path is not None and path.exists():
                self._cache[key] = DBValueIndex.from_sqlite(db_id, path, schema)
            else:
                self._cache[key] = None
        return self._cache[key]

    def get_for_fixture(self, db_id: str, schema: Schema, fixture: DatabaseFixture) -> DBValueIndex:
        key = f"fixture::{db_id}::{fixture.fixture_id}"
        if key not in self._cache:
            self._cache[key] = DBValueIndex.from_fixture(db_id, fixture, schema)
        idx = self._cache[key]
        assert idx is not None
        return idx
