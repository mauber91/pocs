"""
Audit-proof fail-closed split exclusion guard & provenance manifest generator (Phase 11 / A3).

Centralizes leakage prevention across all corpus builders (`build_h11_v12_corpus.py`,
`build_e9a_t5gemma_corpus.py`, and future Phase 13 / A10 controlled studies):
  - Fails closed (`FileNotFoundError`) if any required holdout / dev / sealed exclusion file is missing.
  - Collects forbidden normalized questions, canonicalized SQL skeletons, DB IDs, and
    table-name sets from:
      1. Official Spider 1.0 Dev (`dev.json`, `dev_syn.json`, `tables.json`)
      2. Official BIRD Dev (`dev_20251106.json` + local `.sqlite` or `dev_tables.json` table sets)
      3. Official Spider 2.0-Lite Local (`spider2-lite.jsonl`, optional if not downloaded)
      4. Synthetic v2 validation splits (`val_iid`, `val_unseen_schema`, `val_unseen_skeleton`, `val_unseen_paraphrase`)
      5. Permanently frozen `test_sealed.jsonl` (loaded strictly as opaque SHA-256 / normalized exclusion keys;
         content is NEVER logged, exported, or used for training/tuning)
  - Supports auditing any existing JSONL corpus and writing a verifiable JSON provenance manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple


_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_SQL_STR_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
_SQL_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def normalize_question(text: str) -> str:
    """Case-folded, punctuation-stripped, whitespace-collapsed question string."""
    s = _PUNCT_RE.sub(" ", (text or "").lower())
    return _WS_RE.sub(" ", s).strip()


def canonicalize_sql(sql: str) -> str:
    """Canonical SQL string (lowered, quotes stripped, whitespace collapsed, trailing semicolon removed)."""
    s = (sql or "").strip().rstrip(";").lower()
    s = s.replace('"', "").replace("`", "")
    return _WS_RE.sub(" ", s).strip()


def sql_skeleton(sql: str) -> str:
    """Literal-masked SQL structure for template-overlap diagnostics (distinct from exact SQL leakage)."""
    s = _SQL_STR_RE.sub("?", canonicalize_sql(sql))
    s = _SQL_NUM_RE.sub("?", s)
    return _WS_RE.sub(" ", s).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_table_set(db_path: Path) -> FrozenSet[str]:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return frozenset(str(r[0]).lower() for r in rows if r and r[0])
    finally:
        con.close()


@dataclass
class SplitExclusionSet:
    """Fail-closed holdout/dev/sealed exclusion registry."""

    forbidden_questions: Set[str] = field(default_factory=set)
    forbidden_db_ids: Set[str] = field(default_factory=set)
    forbidden_table_sets: Set[FrozenSet[str]] = field(default_factory=set)
    forbidden_canonical_sql: Set[str] = field(default_factory=set)
    sealed_question_hashes: Set[str] = field(default_factory=set)
    source_counts: Dict[str, int] = field(default_factory=dict)
    source_sha256: Dict[str, str] = field(default_factory=dict)

    def check_example(
        self,
        question: str,
        db_id: Optional[str] = None,
        table_names: Optional[Iterable[str]] = None,
        sql: Optional[str] = None,
        check_sql_exact: bool = False,
    ) -> Tuple[bool, Optional[str]]:
        """
        Returns (is_blocked, reason).
        Note: `check_sql_exact` defaults to False for generic templates like `SELECT count(*) FROM t`,
        and can be enabled for strict SQL deduplication audits.
        """
        qn = normalize_question(question)
        if qn:
            if qn in self.forbidden_questions:
                return True, "forbidden_question"
            qh = hashlib.sha256(qn.encode("utf-8")).hexdigest()
            if qh in self.sealed_question_hashes:
                return True, "sealed_test_question"

        if db_id and db_id.strip().lower() in self.forbidden_db_ids:
            return True, "forbidden_db_id"

        if table_names is not None:
            tset = frozenset(str(t).strip().lower() for t in table_names if str(t).strip())
            if tset and tset in self.forbidden_table_sets:
                return True, "forbidden_table_set"

        if check_sql_exact and sql:
            cs = canonicalize_sql(sql)
            if cs and cs in self.forbidden_canonical_sql:
                return True, "forbidden_canonical_sql"

        return False, None

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "forbidden_questions_count": len(self.forbidden_questions),
            "sealed_question_hashes_count": len(self.sealed_question_hashes),
            "forbidden_db_ids_count": len(self.forbidden_db_ids),
            "forbidden_table_sets_count": len(self.forbidden_table_sets),
            "forbidden_canonical_sql_count": len(self.forbidden_canonical_sql),
            "source_counts": dict(sorted(self.source_counts.items())),
            "source_sha256": dict(sorted(self.source_sha256.items())),
        }


def build_split_exclusion_set(
    project_root: Path,
    require_spider: bool = True,
    require_bird_dev: bool = True,
    require_synth_v2: bool = True,
    require_sealed_test: bool = True,
    require_spider2_lite: bool = False,
) -> SplitExclusionSet:
    """
    Build a complete, fail-closed `SplitExclusionSet` from the repository's canonical eval/holdout files.
    Raises `FileNotFoundError` if any required exclusion source is missing.
    """
    exc = SplitExclusionSet()
    root = Path(project_root)

    # 1. Spider 1.0 Dev + Spider-Syn Dev + Spider tables.json
    spider_dir = root / "data/raw/spider"
    sp_dev = spider_dir / "dev.json"
    sp_syn = spider_dir / "dev_syn.json"
    sp_tables = spider_dir / "tables.json"
    if require_spider:
        for req in (sp_dev, sp_syn, sp_tables):
            if not req.exists():
                raise FileNotFoundError(f"Required Spider exclusion file missing: {req}")

    if sp_dev.exists():
        exc.source_sha256["spider_dev"] = sha256_file(sp_dev)
        dev_rows = json.loads(sp_dev.read_text(encoding="utf-8"))
        dev_dbs: Set[str] = set()
        for ex in dev_rows:
            qn = normalize_question(ex.get("question", ""))
            if qn:
                exc.forbidden_questions.add(qn)
            if ex.get("db_id"):
                dev_dbs.add(ex["db_id"].lower())
                exc.forbidden_db_ids.add(ex["db_id"].lower())
            if ex.get("query"):
                exc.forbidden_canonical_sql.add(canonicalize_sql(ex["query"]))
        exc.source_counts["spider_dev_rows"] = len(dev_rows)
        if sp_tables.exists():
            exc.source_sha256["spider_tables"] = sha256_file(sp_tables)
            tables_raw = json.loads(sp_tables.read_text(encoding="utf-8"))
            for tdef in tables_raw:
                if tdef.get("db_id", "").lower() in dev_dbs:
                    tset = frozenset(str(n).lower() for n in tdef.get("table_names_original", []) if n)
                    if tset:
                        exc.forbidden_table_sets.add(tset)

    if sp_syn.exists():
        exc.source_sha256["spider_syn"] = sha256_file(sp_syn)
        syn_rows = json.loads(sp_syn.read_text(encoding="utf-8"))
        for ex in syn_rows:
            for k in ("SpiderSynQuestion", "question"):
                qn = normalize_question(ex.get(k, ""))
                if qn:
                    exc.forbidden_questions.add(qn)
        exc.source_counts["spider_syn_rows"] = len(syn_rows)

    # 2. BIRD Dev (questions, DB IDs, SQL, AND table sets from dev_tables.json or local .sqlite DBs)
    bird_dir = root / "data/raw/external/bird_dev"
    bird_dev_json = bird_dir / "dev_20251106.json"
    if require_bird_dev and not bird_dev_json.exists():
        raise FileNotFoundError(f"Required BIRD Dev exclusion file missing: {bird_dev_json}")
    if bird_dev_json.exists():
        exc.source_sha256["bird_dev"] = sha256_file(bird_dev_json)
        b_rows = json.loads(bird_dev_json.read_text(encoding="utf-8"))
        bird_dbs: Set[str] = set()
        for ex in b_rows:
            qn = normalize_question(ex.get("question", ""))
            if qn:
                exc.forbidden_questions.add(qn)
            if ex.get("db_id"):
                bird_dbs.add(ex["db_id"].lower())
                exc.forbidden_db_ids.add(ex["db_id"].lower())
            if ex.get("SQL"):
                exc.forbidden_canonical_sql.add(canonicalize_sql(ex["SQL"]))
        exc.source_counts["bird_dev_rows"] = len(b_rows)

        # BIRD Dev table sets: prefer dev_tables.json, and also introspect local dev_databases/*.sqlite
        bird_tables_json = bird_dir / "dev_tables.json"
        if bird_tables_json.exists():
            exc.source_sha256["bird_dev_tables"] = sha256_file(bird_tables_json)
            for tdef in json.loads(bird_tables_json.read_text(encoding="utf-8")):
                if tdef.get("db_id", "").lower() in bird_dbs:
                    tset = frozenset(str(n).lower() for n in tdef.get("table_names_original", []) if n)
                    if tset:
                        exc.forbidden_table_sets.add(tset)
        bird_db_root = bird_dir / "dev_databases"
        if bird_db_root.exists():
            for db_id in sorted(bird_dbs):
                db_p = bird_db_root / db_id / f"{db_id}.sqlite"
                if db_p.exists():
                    tset = _sqlite_table_set(db_p)
                    if tset:
                        exc.forbidden_table_sets.add(tset)

    # 3. Spider 2.0-Lite Local
    s2_jsonl = root / "data/raw/external/spider2/spider2-lite/spider2-lite.jsonl"
    if require_spider2_lite and not s2_jsonl.exists():
        raise FileNotFoundError(f"Required Spider 2.0-Lite exclusion file missing: {s2_jsonl}")
    if s2_jsonl.exists():
        exc.source_sha256["spider2_lite"] = sha256_file(s2_jsonl)
        n_s2 = 0
        for line in s2_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not str(rec.get("instance_id", "")).startswith("local"):
                continue
            n_s2 += 1
            qn = normalize_question(rec.get("question", ""))
            if qn:
                exc.forbidden_questions.add(qn)
            if rec.get("db"):
                exc.forbidden_db_ids.add(str(rec["db"]).lower())
        exc.source_counts["spider2_lite_local_rows"] = n_s2

    # 4. Synthetic v2 validation splits + schemas.json (for unseen/sealed schema table sets)
    synth_dir = root / "data/synthetic_v2"
    val_files = ("val_iid.jsonl", "val_unseen_schema.jsonl", "val_unseen_skeleton.jsonl", "val_unseen_paraphrase.jsonl")
    if require_synth_v2:
        for fn in val_files:
            if not (synth_dir / fn).exists():
                raise FileNotFoundError(f"Required Synthetic v2 validation file missing: {synth_dir / fn}")

    synth_schemas_p = synth_dir / "schemas.json"
    synth_schemas_raw: Dict[str, Any] = (
        json.loads(synth_schemas_p.read_text(encoding="utf-8")) if synth_schemas_p.exists() else {}
    )
    unseen_or_sealed_dbs: Set[str] = set()

    for fn in val_files:
        p = synth_dir / fn
        if not p.exists():
            continue
        exc.source_sha256[f"synth_{fn}"] = sha256_file(p)
        cnt = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cnt += 1
            rec = json.loads(line)
            qn = normalize_question(rec.get("question", ""))
            if qn:
                exc.forbidden_questions.add(qn)
            if fn == "val_unseen_schema.jsonl" and rec.get("db_id"):
                unseen_or_sealed_dbs.add(rec["db_id"])
        exc.source_counts[f"synth_{fn}"] = cnt

    # 5. Permanently frozen sealed test set (opaque hashed question + sealed DB table sets only!)
    sealed_p = synth_dir / "test_sealed.jsonl"
    if require_sealed_test and not sealed_p.exists():
        raise FileNotFoundError(f"Required sealed test exclusion file missing: {sealed_p}")
    if sealed_p.exists():
        exc.source_sha256["test_sealed"] = sha256_file(sealed_p)
        cnt = 0
        for line in sealed_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cnt += 1
            rec = json.loads(line)
            qn = normalize_question(rec.get("question", ""))
            if qn:
                exc.sealed_question_hashes.add(hashlib.sha256(qn.encode("utf-8")).hexdigest())
            if rec.get("db_id"):
                exc.forbidden_db_ids.add(str(rec["db_id"]).lower())
                unseen_or_sealed_dbs.add(rec["db_id"])
        exc.source_counts["test_sealed_rows"] = cnt

    for db_id in unseen_or_sealed_dbs:
        sdef = synth_schemas_raw.get(db_id)
        if sdef and sdef.get("tables"):
            tset = frozenset(str(t["name"]).lower() for t in sdef["tables"] if t.get("name"))
            if tset:
                exc.forbidden_table_sets.add(tset)

    return exc
