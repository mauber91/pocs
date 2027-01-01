"""
Unified 4-Suite Local SQLite Evaluation Library for `tiny-text-to-sql`:
  1. Official Spider 1.0 Dev (Tier-1 n=583 & Full n=1,034, 20 local .sqlite DBs)
  2. Official Spider-Syn Dev (Tier-1 n=570 & Full n=1,034, 20 local .sqlite DBs)
  3. Official BIRD Dev SQLite (Full n=1,534 & Mini-Dev n=500, 11 local .sqlite DBs)
  4. Official Spider 2.0-Lite Local SQLite (n=135 tasks across 30 local .sqlite DBs,
     exact port of xlang-ai/Spider2/spider2-lite/evaluation_suite/evaluate.py)

All SQLite executions run strictly read-only (`?mode=ro`, `PRAGMA query_only=ON`,
progress-handler timeout, UTF-8 replacement decoding).
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schema import Column, ColumnType, ForeignKey, Schema, Table


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_for_overlap(text: str) -> List[str]:
    out: List[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        for part in raw.split("_"):
            if part:
                out.append(part.lower())
    return out


def map_sqlite_type(decl: str) -> ColumnType:
    d = (decl or "").upper()
    if any(k in d for k in ("INT", "SERIAL")):
        return ColumnType.INT
    if any(k in d for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return ColumnType.REAL
    if "BOOL" in d:
        return ColumnType.BOOL
    if any(k in d for k in ("DATE", "TIME")):
        return ColumnType.DATE
    if "BLOB" in d or "BYTE" in d:
        return ColumnType.BLOB
    return ColumnType.TEXT


def execute_sqlite_ro(
    db_path: Path,
    sql: str,
    params: Sequence[Any] = (),
    timeout_ms: float = 10000.0,
    max_rows: int = 50000,
) -> Tuple[bool, List[Tuple[Any, ...]], List[str], Optional[str], float]:
    """
    Strictly read-only SQLite execution with progress-handler timeout and UTF-8 replacement.
    Returns (ok, rows, col_names, error_msg, elapsed_ms).
    """
    if not sql or not sql.strip():
        return False, [], [], "empty_sql", 0.0
    t0 = time.perf_counter()
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=max(0.5, timeout_ms / 1000.0))
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.execute("PRAGMA query_only = ON;")
        deadline = t0 + (timeout_ms / 1000.0)

        def _progress() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_progress, 5000)
        cur = conn.execute(sql, tuple(params))
        fetched = cur.fetchmany(max_rows + 1)
        if len(fetched) > max_rows:
            fetched = fetched[:max_rows]
        cols = [d[0] for d in (cur.description or ())]
        rows = [tuple(r) for r in fetched]
        return True, rows, cols, None, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:  # noqa: BLE001
        msg = "timeout" if "interrupted" in str(exc).lower() else str(exc)
        return False, [], [], msg, (time.perf_counter() - t0) * 1000.0
    finally:
        conn.close()


class SQLiteSchemaCatalog:
    """Caches raw SQLite table/column/FK introspection and sample values per database."""

    def __init__(self) -> None:
        self._meta: Dict[str, Dict[str, Any]] = {}

    def get_meta(self, db_id: str, db_path: Path) -> Dict[str, Any]:
        key = str(db_path.resolve())
        if key in self._meta:
            return self._meta[key]
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
            conn.execute("PRAGMA query_only = ON;")
            table_names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            tables = []
            fks = []
            seen_fk = set()
            tset = set(table_names)
            for tname in table_names:
                cols = []
                for _cid, cname, ctype, notnull, _dflt, pk in conn.execute(f'PRAGMA table_info("{tname}")'):
                    cols.append(
                        {
                            "name": str(cname),
                            "decl_type": str(ctype or "TEXT"),
                            "col_type": map_sqlite_type(str(ctype or "")),
                            "primary_key": bool(pk),
                            "nullable": (notnull == 0),
                        }
                    )
                # Grab up to 2 compact sample rows
                samples = []
                try:
                    cur = conn.execute(f'SELECT * FROM "{tname}" LIMIT 2')
                    for r in cur.fetchall():
                        samples.append(tuple(str(x)[:40] if x is not None else "NULL" for x in r))
                except Exception:  # noqa: BLE001
                    pass
                tables.append({"name": tname, "columns": cols, "samples": samples})
                for _id, _seq, ref_table, from_col, to_col, *_ in conn.execute(f'PRAGMA foreign_key_list("{tname}")'):
                    if ref_table in tset and from_col and to_col:
                        fk_key = (tname, str(from_col), str(ref_table), str(to_col))
                        if fk_key not in seen_fk:
                            seen_fk.add(fk_key)
                            fks.append(fk_key)
            meta = {"db_id": db_id, "db_path": db_path, "tables": tables, "fks": fks}
            self._meta[key] = meta
            return meta
        finally:
            conn.close()

    def build_track_a_schema(
        self,
        db_id: str,
        db_path: Path,
        question_text: str = "",
        max_tables: int = 12,
        max_columns: int = 100,
    ) -> Tuple[Schema, bool]:
        """
        Build a Track-A compatible `Schema` (<= max_tables, <= max_columns).
        If the DB exceeds the Track-A envelope, applies deterministic lexical overlap
        + 1-hop FK closure pruning and returns `(schema, was_pruned=True)`.
        """
        meta = self.get_meta(db_id, db_path)
        raw_tables = meta["tables"]
        raw_fks = meta["fks"]
        total_cols = sum(len(t["columns"]) for t in raw_tables)
        was_pruned = (len(raw_tables) > max_tables) or (total_cols > max_columns)

        q_toks = set(tokenize_for_overlap(question_text))

        # Rank tables if > max_tables
        if len(raw_tables) > max_tables:
            scored = []
            for idx, t in enumerate(raw_tables):
                ttoks = set(tokenize_for_overlap(t["name"]))
                ctoks = set()
                for c in t["columns"]:
                    ctoks.update(tokenize_for_overlap(c["name"]))
                score = 3.0 * len(q_toks & ttoks) + 1.0 * len(q_toks & ctoks)
                scored.append((score, -len(t["columns"]), -idx, t))
            scored.sort(reverse=True)
            chosen_names = [s[3]["name"] for s in scored[: max(1, max_tables - 2)]]
            chosen_set = set(chosen_names)
            # 1-hop FK neighbor expansion up to max_tables
            for ft, _fc, tt, _tc in raw_fks:
                if len(chosen_set) >= max_tables:
                    break
                if ft in chosen_set and tt not in chosen_set:
                    chosen_set.add(tt)
                elif tt in chosen_set and ft not in chosen_set:
                    chosen_set.add(ft)
            for s in scored:
                if len(chosen_set) >= max_tables:
                    break
                chosen_set.add(s[3]["name"])
            sel_tables = [t for t in raw_tables if t["name"] in chosen_set][:max_tables]
        else:
            sel_tables = list(raw_tables)

        sel_names = {t["name"] for t in sel_tables}
        fk_cols_by_table: Dict[str, set[str]] = {t["name"]: set() for t in sel_tables}
        for ft, fc, tt, tc in raw_fks:
            if ft in sel_names and tt in sel_names:
                fk_cols_by_table[ft].add(fc)
                fk_cols_by_table[tt].add(tc)

        # Prune columns if sum(cols) > max_columns, preserving PKs + FKs + highest overlap columns
        cur_cols = sum(len(t["columns"]) for t in sel_tables)
        table_col_lists: Dict[str, List[Dict[str, Any]]] = {t["name"]: list(t["columns"]) for t in sel_tables}
        if cur_cols > max_columns:
            # First ensure every table keeps PKs, FKs, and at least 1 col, then allocate remaining budget by score
            kept_by_tbl: Dict[str, set[str]] = {}
            candidates = []
            used = 0
            for t in sel_tables:
                tn = t["name"]
                must = set()
                for c in t["columns"]:
                    if c["primary_key"] or c["name"] in fk_cols_by_table[tn]:
                        must.add(c["name"])
                if not must and t["columns"]:
                    must.add(t["columns"][0]["name"])
                # Cap must-keep if a single DB has absurdly many FKs
                if used + len(must) > max_columns:
                    must = set(list(must)[: max(1, max_columns - used)])
                kept_by_tbl[tn] = must
                used += len(must)
                for ci, c in enumerate(t["columns"]):
                    if c["name"] not in must:
                        ov = len(q_toks & set(tokenize_for_overlap(c["name"])))
                        candidates.append((ov, -ci, tn, c["name"]))
            candidates.sort(reverse=True)
            for _ov, _ci, tn, cn in candidates:
                if used >= max_columns:
                    break
                kept_by_tbl[tn].add(cn)
                used += 1
            for t in sel_tables:
                tn = t["name"]
                table_col_lists[tn] = [c for c in t["columns"] if c["name"] in kept_by_tbl[tn]]

        # Deduplicate case-insensitive column/table names safely if weird SQLite schemas exist
        schema_tables = []
        valid_cols: Dict[str, set[str]] = {}
        for t in sel_tables:
            tn = t["name"]
            seen_c = set()
            cols_t = []
            for c in table_col_lists[tn]:
                cn = c["name"]
                if cn.lower() in seen_c:
                    continue
                seen_c.add(cn.lower())
                cols_t.append(
                    Column(
                        name=cn,
                        col_type=c["col_type"],
                        primary_key=c["primary_key"],
                        nullable=c["nullable"],
                    )
                )
            if cols_t:
                schema_tables.append(Table(name=tn, columns=tuple(cols_t)))
                valid_cols[tn] = {c.name for c in cols_t}

        valid_fks = []
        for ft, fc, tt, tc in raw_fks:
            if ft in valid_cols and tt in valid_cols and fc in valid_cols[ft] and tc in valid_cols[tt]:
                valid_fks.append(ForeignKey(from_table=ft, from_column=fc, to_table=tt, to_column=tc))

        return Schema(db_id=db_id, tables=tuple(schema_tables), foreign_keys=tuple(valid_fks)), was_pruned

    def format_ddl_prompt(
        self,
        db_id: str,
        db_path: Path,
        question_text: str = "",
        max_chars: int = 8500,
        include_samples: bool = True,
    ) -> str:
        """
        Format compact SQLite CREATE TABLE DDL + FKs + sample values for Track B zero-shot LLMs.
        Orders most question-relevant tables first if DB DDL exceeds `max_chars`.
        """
        meta = self.get_meta(db_id, db_path)
        tables = list(meta["tables"])
        fks = meta["fks"]
        q_toks = set(tokenize_for_overlap(question_text))

        def _render_table(t: Dict[str, Any], with_samples: bool) -> str:
            tn = t["name"]
            col_lines = []
            for c in t["columns"]:
                pk = " PRIMARY KEY" if c["primary_key"] else ""
                col_lines.append(f'  "{c["name"]}" {c["decl_type"]}{pk}')
            for ft, fc, tt, tc in fks:
                if ft == tn:
                    col_lines.append(f'  FOREIGN KEY ("{fc}") REFERENCES "{tt}"("{tc}")')
            ddl = f'CREATE TABLE "{tn}" (\n' + ",\n".join(col_lines) + "\n);"
            if with_samples and t["samples"]:
                # Compact 1-line sample values
                s0 = t["samples"][0]
                if len(s0) <= 20:
                    ddl += "\n-- Sample row: " + " | ".join(s0[:12])
            return ddl

        full_blocks = [_render_table(t, include_samples) for t in tables]
        joined = "\n\n".join(full_blocks)
        if len(joined) <= max_chars:
            return joined

        # Try without samples first
        no_samp_blocks = [_render_table(t, False) for t in tables]
        joined_ns = "\n\n".join(no_samp_blocks)
        if len(joined_ns) <= max_chars:
            return joined_ns

        # Rank tables by lexical relevance + 1-hop FK neighbors and pack up to max_chars
        scored = []
        for idx, t in enumerate(tables):
            ttoks = set(tokenize_for_overlap(t["name"]))
            ctoks = set()
            for c in t["columns"]:
                ctoks.update(tokenize_for_overlap(c["name"]))
            sc = 3.0 * len(q_toks & ttoks) + 1.0 * len(q_toks & ctoks)
            scored.append((sc, -idx, t))
        scored.sort(reverse=True)
        out_blocks: List[str] = []
        used = 0
        for _sc, _idx, t in scored:
            blk = _render_table(t, False)
            if used + len(blk) + 2 > max_chars:
                if not out_blocks:
                    out_blocks.append(blk[:max_chars])
                break
            out_blocks.append(blk)
            used += len(blk) + 2
        return "\n\n".join(out_blocks)


# ---------------------------------------------------------------------------
# Official BIRD Dev SQLite Grader
# ---------------------------------------------------------------------------

def _norm_cell_bird(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return round(float(v), 4)
    if isinstance(v, str):
        s = v.strip()
        try:
            f = float(s)
            if not (math.isnan(f) or math.isinf(f)):
                return round(f, 4)
        except ValueError:
            pass
        return s
    return str(v)


def compare_bird_results(gold_rows: Sequence[Tuple[Any, ...]], pred_rows: Sequence[Tuple[Any, ...]]) -> bool:
    """Official BIRD Dev set-equivalence grading with float normalization."""
    g_set = {tuple(_norm_cell_bird(c) for c in r) for r in gold_rows}
    p_set = {tuple(_norm_cell_bird(c) for c in r) for r in pred_rows}
    return g_set == p_set


class BirdGoldCache:
    """Caches gold SQLite execution results for BIRD Dev (11 local .sqlite DBs)."""

    def __init__(self, db_root: Path) -> None:
        self.db_root = db_root
        self._cache: Dict[Tuple[str, str], Tuple[bool, List[Tuple[Any, ...]]]] = {}

    def db_path(self, db_id: str) -> Path:
        return self.db_root / db_id / f"{db_id}.sqlite"

    def gold_result(self, db_id: str, gold_sql: str) -> Tuple[bool, List[Tuple[Any, ...]]]:
        key = (db_id, gold_sql)
        if key not in self._cache:
            ok, rows, _cols, _err, _ms = execute_sqlite_ro(self.db_path(db_id), gold_sql, timeout_ms=15000.0)
            self._cache[key] = (ok, rows)
        return self._cache[key]

    def grade(self, db_id: str, gold_sql: str, pred_sql: Optional[str], params: Sequence[Any] = ()) -> Tuple[bool, bool, Optional[str]]:
        """Returns (exec_ok, matched_gold, error_msg)."""
        if not pred_sql:
            return False, False, "empty_sql"
        ok_p, p_rows, _cols, err, _ms = execute_sqlite_ro(self.db_path(db_id), pred_sql, params, timeout_ms=4000.0)
        if not ok_p:
            return False, False, err
        ok_g, g_rows = self.gold_result(db_id, gold_sql)
        if not ok_g:
            return True, False, "gold_exec_failed"
        return True, compare_bird_results(g_rows, p_rows), None


# ---------------------------------------------------------------------------
# Official Spider 2.0-Lite Local SQLite Grader (Exact Port of xlang-ai evaluate.py)
# ---------------------------------------------------------------------------

def _parse_csv_val(s: str) -> Any:
    if s is None or s == "" or s.lower() in ("nan", "null", "none"):
        return 0
    try:
        v = float(s)
        if math.isnan(v):
            return 0
        if v.is_integer():
            return int(v)
        return v
    except ValueError:
        return s


def _norm_spider2_val(v: Any) -> Any:
    if v is None:
        return 0
    if isinstance(v, float):
        if math.isnan(v):
            return 0
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return _parse_csv_val(v)
    return v


def _load_gold_csv_cols(csv_path: Path) -> List[List[Any]]:
    """Load gold CSV as list of column vectors (matching pandas DataFrame.transpose().values.tolist())."""
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return []
    header = rows[0]
    data_rows = rows[1:]
    ncols = len(header)
    cols: List[List[Any]] = [[] for _ in range(ncols)]
    for r in data_rows:
        for ci in range(ncols):
            val = r[ci] if ci < len(r) else ""
            cols[ci].append(_parse_csv_val(val))
    return cols


def _vectors_match_s2(v1: Sequence[Any], v2: Sequence[Any], tol: float = 1e-2, ignore_order: bool = False) -> bool:
    a1 = [_norm_spider2_val(x) for x in v1]
    a2 = [_norm_spider2_val(x) for x in v2]
    if ignore_order:
        a1 = sorted(a1, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
        a2 = sorted(a2, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
    if len(a1) != len(a2):
        return False
    for x, y in zip(a1, a2):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(float(x), float(y), abs_tol=tol):
                return False
        elif x != y:
            return False
    return True


def compare_spider2_table(
    pred_rows: Sequence[Tuple[Any, ...]],
    pred_ncols: int,
    gold_cols: List[List[Any]],
    condition_cols: Any = None,
    ignore_order: bool = False,
) -> bool:
    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        sel_gold_cols = [gold_cols[i] for i in condition_cols if 0 <= i < len(gold_cols)]
    else:
        sel_gold_cols = gold_cols

    if not sel_gold_cols:
        return len(pred_rows) == 0

    pred_cols: List[List[Any]] = [[] for _ in range(pred_ncols)]
    for r in pred_rows:
        for ci in range(pred_ncols):
            pred_cols[ci].append(_norm_spider2_val(r[ci]) if ci < len(r) else 0)

    if not pred_cols:
        return False

    for gv in sel_gold_cols:
        if not any(_vectors_match_s2(gv, pv, ignore_order=ignore_order) for pv in pred_cols):
            return False
    return True


class Spider2LiteGrader:
    """Official Spider 2.0-Lite Local SQLite Grader (n=135 tasks across 30 local .sqlite DBs)."""

    def __init__(self, spider2_lite_root: Path) -> None:
        self.root = spider2_lite_root
        self.db_root = self.root / "resource/databases/spider2-localdb"
        self.doc_root = self.root / "resource/documents"
        self.gold_exec_dir = self.root / "evaluation_suite/gold/exec_result"
        self.eval_std: Dict[str, Dict[str, Any]] = {}
        with (self.root / "evaluation_suite/gold/spider2lite_eval.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.eval_std[rec["instance_id"]] = rec
        self._gold_cache: Dict[str, Tuple[List[List[List[Any]]], bool]] = {}

    def load_local_tasks(self) -> List[Dict[str, Any]]:
        tasks = []
        with (self.root / "spider2-lite.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec["instance_id"].startswith("local"):
                        tasks.append(rec)
        return tasks

    def db_path(self, db_name: str) -> Path:
        return self.db_root / f"{db_name}.sqlite"

    def external_knowledge_text(self, task: Dict[str, Any], max_chars: int = 2500) -> str:
        ek = task.get("external_knowledge")
        if not ek:
            return ""
        p = self.doc_root / str(ek)
        if not p.exists():
            return ""
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        return txt[:max_chars]

    def _get_gold_tables(self, instance_id: str) -> Tuple[List[List[List[Any]]], bool]:
        if instance_id in self._gold_cache:
            return self._gold_cache[instance_id]
        base = self.gold_exec_dir / f"{instance_id}.csv"
        if base.exists():
            res = ([_load_gold_csv_cols(base)], True)
            self._gold_cache[instance_id] = res
            return res
        pat = re.compile(rf"^{re.escape(instance_id)}(_[a-z])?\.csv$")
        paths = sorted(self.gold_exec_dir / fn for fn in os.listdir(self.gold_exec_dir) if pat.match(fn))
        res = ([_load_gold_csv_cols(p) for p in paths], False)
        self._gold_cache[instance_id] = res
        return res

    def grade(self, task: Dict[str, Any], pred_sql: Optional[str], params: Sequence[Any] = ()) -> Tuple[bool, bool, Optional[str]]:
        """Returns (exec_ok, matched_gold, error_msg)."""
        if not pred_sql:
            return False, False, "empty_sql"
        iid = task["instance_id"]
        db_p = self.db_path(task["db"])
        ok, rows, cols, err, _ms = execute_sqlite_ro(db_p, pred_sql, params, timeout_ms=6000.0)
        if not ok:
            return False, False, err
        gold_tables, is_single = self._get_gold_tables(iid)
        if not gold_tables:
            return True, False, "missing_gold_csv"
        std = self.eval_std.get(iid, {})
        cond_cols = std.get("condition_cols")
        ignore_order = bool(std.get("ignore_order", False))
        if is_single:
            hit = compare_spider2_table(rows, len(cols), gold_tables[0], cond_cols, ignore_order)
            return True, hit, None
        # Multi-gold matching (matches compare_multi_pandas_table, also safe when len(gold_tables)==1)
        if cond_cols in (None, [], [[]], [None]):
            m_cond = [[] for _ in range(len(gold_tables))]
        elif not all(isinstance(x, list) for x in cond_cols):
            m_cond = [list(cond_cols) for _ in range(len(gold_tables))]
        else:
            m_cond = cond_cols
        for gi, gt in enumerate(gold_tables):
            cc = m_cond[gi] if gi < len(m_cond) else []
            if compare_spider2_table(rows, len(cols), gt, cc, ignore_order):
                return True, True, None
        return True, False, None


# ---------------------------------------------------------------------------
# Clean SQL Extractor for Track B Zero-Shot LLMs
# ---------------------------------------------------------------------------

def extract_sql_from_llm(text: str) -> str:
    """Extract clean executable SQLite query from LLM chat output (strips <think> & markdown fences)."""
    if not text:
        return ""
    # Strip <think>...</think> or <|thought|>... blocks
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", s, flags=re.DOTALL | re.IGNORECASE)
    # If an unclosed <think> leaked, keep text after last </think> or fall back
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, flags=re.IGNORECASE)[-1]
    # Look for ```sql ... ``` fenced block (take the last one if multiple)
    blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        s = blocks[-1].strip()
    else:
        s = s.strip()
        # Strip leading labels like "SQL:" or "Query:"
        s = re.sub(r"^(?:sql|sqlite|query|answer)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
        # If prose precedes SELECT / WITH, slice from first WITH or SELECT
        m = re.search(r"\b(WITH\s+[A-Za-z_\"`]|SELECT\b)", s, flags=re.IGNORECASE)
        if m:
            s = s[m.start() :]
    # Keep first statement up to semicolon if trailing prose follows
    if ";" in s:
        s = s.split(";", 1)[0].strip() + ";"
    return s.strip()
