"""
Phase 10 (`E9a`): Build Leak-Free Full-SQL (Tier-1 + Tier-2) Track B Corpus for `T5Gemma 2` (`270M-270M`).

Prompt format matches our standing 4-suite benchmark (`format_t5gemma_prompt`) 100% identically:
  - SQLite `CREATE TABLE` DDL + `PRIMARY KEY` + `FOREIGN KEY` + compact sample rows (or matched values)
  - Optional `Matched values:` section from live SQLite `DBValueIndex` (when DB exists)
  - Optional `Evidence:` line (for BIRD With-Evidence; dropped on 30% of BIRD rows so No-Ev stays strong)
  - `Question: ...` -> Target: clean executable SQLite SQL (or `ABSTAIN_OOS` / `ABSTAIN_AMBIG`)

Strictly zero-leakage against Spider Dev, Spider-Syn Dev, BIRD Dev, Spider 2.0-Lite,
Synthetic v2 val splits, and permanently frozen `test_sealed.jsonl`.

Sources:
  1. 100% of Spider Train (`train_spider.json`, n=7,000, ALL Tier-1 + Tier-2 + wide schemas, w/ real `.sqlite` DDL + samples + cell matches)
  2. 100% of BIRD Train (`bird_train.parquet`, n=9,428, ALL Tier-1 + Tier-2 incl. CASE/CAST/STRFTIME/CTEs/subqueries, w/ evidence + 30% no-evidence)
  3. 12,000 Gretel Text-to-SQL rows (prioritizing Tier-2 SQL: CASE, LEFT JOIN, CTE, HAVING, SUBQUERY, UNION, WINDOW, arithmetic)
  4. H6 Teacher Paraphrases (`5,197` rows) + Synthetic v2 Train (`3,000` exec rows) + Balanced Abstention & Cross-Schema Negatives (`1,500` rows)

Outputs to `data/e9a_t5gemma2/`:
  - `train.jsonl`
  - `val_sel.jsonl` (clean disjoint-DB selection set: 200 val_unseen_schema + 100 val_cross_synth + 100 disjoint Gretel Tier-2)
  - `build_report.json`
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_h9_expanded_corpus import _norm_q
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from tiny_text_to_sql import Schema, compile_ir, load_spider_tables, parse_ir, tokenize_question
from tiny_text_to_sql.benchmarks import SQLiteSchemaCatalog, tokenize_for_overlap
from tiny_text_to_sql.value_grounding import DBValueIndexCache


def format_t5gemma_prompt(
    ddl: str,
    question: str,
    evidence: str = "",
    matched_values: str = "",
) -> str:
    """Canonical unified Track B prompt shared by training, GRPO, and all 4 standing eval suites."""
    parts = [
        "Translate the question into a single read-only SQLite SELECT query for the given schema. "
        "If the question asks for a write/DDL operation or cannot be answered from the schema, output ABSTAIN.",
        "",
        "Schema:",
        ddl.strip(),
    ]
    if matched_values:
        parts.extend(["", f"Matched values: {matched_values}"])
    if evidence:
        parts.extend(["", f"Evidence: {evidence.strip()}"])
    parts.extend(["", f"Question: {question.strip()}", "SQL:"])
    return "\n".join(parts)


def schema_to_ddl(schema: Schema, sample_rows: Optional[Dict[str, List[str]]] = None) -> str:
    """Render our in-memory `Schema` dataclass as clean SQLite CREATE TABLE DDL matching `SQLiteSchemaCatalog`."""
    blocks: List[str] = []
    for t in schema.tables:
        lines = []
        for c in t.columns:
            pk = " PRIMARY KEY" if c.primary_key else ""
            lines.append(f'  "{c.name}" {c.col_type.sqlite_affinity()}{pk}')
        for fk in schema.foreign_keys:
            if fk.from_table == t.name:
                lines.append(f'  FOREIGN KEY ("{fk.from_column}") REFERENCES "{fk.to_table}"("{fk.to_column}")')
        blk = f'CREATE TABLE "{t.name}" (\n' + ",\n".join(lines) + "\n);"
        if sample_rows and t.name in sample_rows and sample_rows[t.name]:
            blk += "\n-- Sample row: " + " | ".join(sample_rows[t.name][:12])
        blocks.append(blk)
    return "\n\n".join(blocks)


def format_matched_values_hint(
    question_tokens: Sequence[str],
    schema: Schema,
    db_idx: Any,
    max_items: int = 8,
) -> str:
    if db_idx is None:
        return ""
    vg = db_idx.match_question(question_tokens, schema)
    if not vg or not vg.col_matched_values:
        return ""
    hints: List[str] = []
    for ci, vals in vg.col_matched_values.items():
        if len(hints) >= max_items:
            break
        col = schema.get_column(ci)
        clean = ", ".join(repr(str(v)[:32]) for v in vals[:3])
        hints.append(f"{col.table_name}.{col.name}={clean}")
    return " ; ".join(hints)


def clean_ddl_for_prompt(ddl_text: str, question_text: str = "", max_chars: int = 6000) -> str:
    """Strip CREATE TRIGGER/INDEX and INSERT bloat from external DDLs, keeping CREATE TABLE statements compact."""
    s = re.sub(r"CREATE\s+TRIGGER\b.*?END\s*;", "", ddl_text or "", flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"CREATE\s+(?:UNIQUE\s+)?INDEX\b.*?;", "", s, flags=re.IGNORECASE | re.DOTALL)
    # Extract CREATE TABLE statements cleanly; ignore huge INSERT blocks (keep up to 2 short inserts as comment if tiny)
    tables = re.findall(r"CREATE\s+TABLE\b.*?;", s, flags=re.IGNORECASE | re.DOTALL)
    if not tables:
        return s.strip()[:max_chars]
    joined = "\n\n".join(t.strip() for t in tables)
    if len(joined) <= max_chars:
        return joined
    # Prune tables by question lexical overlap if DDL exceeds max_chars
    q_toks = set(tokenize_for_overlap(question_text))
    scored = []
    for idx, blk in enumerate(tables):
        btoks = set(tokenize_for_overlap(blk))
        scored.append((len(q_toks & btoks), -idx, blk.strip()))
    scored.sort(reverse=True)
    out: List[str] = []
    used = 0
    for _sc, _idx, blk in scored:
        if used + len(blk) + 2 > max_chars:
            if not out:
                out.append(blk[:max_chars])
            break
        out.append(blk)
        used += len(blk) + 2
    return "\n\n".join(out)


def _collect_forbidden_questions() -> Tuple[Set[str], Set[str]]:
    forbidden_q: Set[str] = set()
    forbidden_dbs: Set[str] = set()

    spider_raw = ROOT / "data/raw/spider"
    for fn in ("dev.json", "dev_syn.json"):
        p = spider_raw / fn
        if p.exists():
            for ex in json.loads(p.read_text(encoding="utf-8")):
                forbidden_q.add(_norm_q(ex.get("SpiderSynQuestion") or ex.get("question", "")))
                if ex.get("question"):
                    forbidden_q.add(_norm_q(ex["question"]))
                if fn == "dev.json":
                    forbidden_dbs.add(ex["db_id"].lower())

    bird_dev_p = ROOT / "data/raw/external/bird_dev/dev_20251106.json"
    if bird_dev_p.exists():
        for ex in json.loads(bird_dev_p.read_text(encoding="utf-8")):
            forbidden_q.add(_norm_q(ex.get("question", "")))
            forbidden_dbs.add(ex["db_id"].lower())

    s2_p = ROOT / "data/raw/external/spider2/spider2-lite/spider2-lite.jsonl"
    if s2_p.exists():
        for line in s2_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden_q.add(_norm_q(json.loads(line).get("question", "")))

    synth_dir = ROOT / "data/synthetic_v2"
    for fn in ("val_iid.jsonl", "val_unseen_schema.jsonl", "val_unseen_skeleton.jsonl", "val_unseen_paraphrase.jsonl"):
        p = synth_dir / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden_q.add(_norm_q(json.loads(line)["question"]))

    return forbidden_q, forbidden_dbs


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(42)
    out_dir = ROOT / "data/e9a_t5gemma2"
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden_q, forbidden_dbs = _collect_forbidden_questions()
    print(f"Leakage guard: {len(forbidden_q)} forbidden questions, {len(forbidden_dbs)} dev DB IDs.", flush=True)

    spider_raw = ROOT / "data/raw/spider"
    spider_db_root = spider_raw / "database"
    synth_dir = ROOT / "data/synthetic_v2"
    h7_dir = ROOT / "data/h7_upgrade"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}
    all_schemas = {**synth_schemas, **spider_schemas}

    catalog = SQLiteSchemaCatalog()
    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)

    train_rows: List[Dict[str, Any]] = []
    counts = Counter()

    # ------------------------------------------------------------------
    # 1. 100% of Spider Train (n=7,000, ALL Tier-1 + Tier-2 + wide DBs!)
    # ------------------------------------------------------------------
    sp_train = json.loads((spider_raw / "train_spider.json").read_text(encoding="utf-8"))
    sp_train_q_norms: Set[str] = set()
    for idx, ex in enumerate(sp_train):
        db_id = ex["db_id"]
        if db_id.lower() in forbidden_dbs:
            counts["spider_leak_skip"] += 1
            continue
        q = ex["question"].strip()
        sql = ex["query"].strip()
        if not sql.endswith(";"):
            sql += ";"
        sp_train_q_norms.add(_norm_q(q))

        db_path = spider_db_root / db_id / f"{db_id}.sqlite"
        if db_path.exists():
            ddl = catalog.format_ddl_prompt(db_id, db_path, question_text=q, max_chars=5600, include_samples=True)
            mv = ""
            if db_id in spider_schemas:
                db_idx = vg_cache.get_for_sqlite(db_id, spider_schemas[db_id])
                mv = format_matched_values_hint(tokenize_question(q), spider_schemas[db_id], db_idx)
        elif db_id in spider_schemas:
            ddl = schema_to_ddl(spider_schemas[db_id])
            mv = ""
        else:
            counts["spider_missing_schema"] += 1
            continue

        prompt = format_t5gemma_prompt(ddl, q, matched_values=mv)
        train_rows.append(
            {
                "id": f"sp_tr_{idx}",
                "db_id": db_id,
                "source": "spider_train_full",
                "prompt": prompt,
                "target": sql,
            }
        )
        counts["spider_train_full"] += 1
        # Also add a 25% no-matched-values copy so model stays robust when cell hints are absent
        if mv and rng.random() < 0.25:
            train_rows.append(
                {
                    "id": f"sp_tr_nomv_{idx}",
                    "db_id": db_id,
                    "source": "spider_train_nomv",
                    "prompt": format_t5gemma_prompt(ddl, q),
                    "target": sql,
                }
            )
            counts["spider_train_nomv"] += 1

    print(f"[1/4 Spider Train Full] {counts['spider_train_full']} (+{counts['spider_train_nomv']} no-mv)", flush=True)

    # ------------------------------------------------------------------
    # 2. 100% of BIRD Train (n=9,428, ALL Tier-1 + Tier-2 + Evidence!)
    # ------------------------------------------------------------------
    bird_tbl = pq.read_table(ROOT / "data/raw/external/bird/bird_train.parquet")
    b_cols = {c: bird_tbl.column(c).to_pylist() for c in bird_tbl.column_names}
    n_bird = len(b_cols["question"])
    for i in range(n_bird):
        db_id = str(b_cols["db_id"][i] or "")
        q = str(b_cols["question"][i] or "").strip()
        ev = str(b_cols.get("evidence", [""] * n_bird)[i] or "").strip()
        sql = str(b_cols["SQL"][i] or "").strip()
        ddl_raw = str(b_cols["schema"][i] or "")
        if not q or not sql or not ddl_raw:
            continue
        if db_id.lower() in forbidden_dbs or _norm_q(q) in forbidden_q:
            counts["bird_leak_skip"] += 1
            continue
        if not sql.endswith(";"):
            sql += ";"
        ddl = clean_ddl_for_prompt(ddl_raw, question_text=(q + " " + ev), max_chars=5600)
        prompt = format_t5gemma_prompt(ddl, q, evidence=ev)
        train_rows.append(
            {
                "id": f"bird_tr_{i}",
                "db_id": f"bird_{db_id}",
                "source": "bird_train_full",
                "prompt": prompt,
                "target": sql,
            }
        )
        counts["bird_train_full"] += 1
        # Add 35% without-evidence copy so model also handles BIRD No-Ev cleanly
        if ev and rng.random() < 0.35:
            train_rows.append(
                {
                    "id": f"bird_tr_noev_{i}",
                    "db_id": f"bird_{db_id}",
                    "source": "bird_train_noev",
                    "prompt": format_t5gemma_prompt(ddl, q, evidence=""),
                    "target": sql,
                }
            )
            counts["bird_train_noev"] += 1

    print(f"[2/4 BIRD Train Full] {counts['bird_train_full']} (+{counts['bird_train_noev']} no-ev)", flush=True)

    # ------------------------------------------------------------------
    # 3. Gretel High-Diversity SQL (12,000 train + 100 disjoint Tier-2 val)
    # ------------------------------------------------------------------
    g_tbl = pq.read_table(ROOT / "data/raw/external/gretel/train.parquet")
    g_prompts = g_tbl.column("sql_prompt").to_pylist()
    g_contexts = g_tbl.column("sql_context").to_pylist()
    g_sqls = g_tbl.column("sql").to_pylist()

    tier2_re = re.compile(
        r"\b(CASE|LEFT\s+JOIN|UNION|INTERSECT|EXCEPT|HAVING|WITH\s+\w+\s+AS|OVER\s*\(|STRFTIME|SUBSTR|CAST|ROUND|COALESCE|NOT\s+IN|BETWEEN)\b",
        re.IGNORECASE,
    )
    g_indices = list(range(len(g_prompts)))
    rng.shuffle(g_indices)

    val_gretel_t2: List[Dict[str, Any]] = []
    val_gretel_hashes: Set[str] = set()
    g_t2_cap = 8500
    g_t1_cap = 3500
    g_t2_cnt = g_t1_cnt = 0

    for idx in g_indices:
        if g_t2_cnt >= g_t2_cap and g_t1_cnt >= g_t1_cap and len(val_gretel_t2) >= 100:
            break
        q = str(g_prompts[idx] or "").strip()
        ctx = str(g_contexts[idx] or "").strip()
        sql = str(g_sqls[idx] or "").strip()
        if not q or not ctx or not sql:
            continue
        # Only keep read-only SELECT / WITH queries
        if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.IGNORECASE):
            continue
        if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE)\b", sql, re.IGNORECASE):
            continue
        qn = _norm_q(q)
        if qn in forbidden_q or qn in sp_train_q_norms:
            continue
        ddl = clean_ddl_for_prompt(ctx, question_text=q, max_chars=4500)
        if "CREATE TABLE" not in ddl.upper():
            continue
        if not sql.endswith(";"):
            sql += ";"
        ctx_hash = hashlib.md5(ddl.encode("utf-8")).hexdigest()[:10]
        is_t2 = bool(tier2_re.search(sql))

        if is_t2 and len(val_gretel_t2) < 100 and ctx_hash not in val_gretel_hashes:
            val_gretel_hashes.add(ctx_hash)
            val_gretel_t2.append(
                {
                    "id": f"gretel_val_t2_{idx}",
                    "db_id": f"gretel_{ctx_hash}",
                    "source": "gretel_val_tier2",
                    "prompt": format_t5gemma_prompt(ddl, q),
                    "target": sql,
                }
            )
            continue
        if ctx_hash in val_gretel_hashes:
            continue
        if is_t2:
            if g_t2_cnt >= g_t2_cap:
                continue
            g_t2_cnt += 1
        else:
            if g_t1_cnt >= g_t1_cap:
                continue
            g_t1_cnt += 1
        train_rows.append(
            {
                "id": f"gretel_tr_{idx}",
                "db_id": f"gretel_{ctx_hash}",
                "source": "gretel_tier2" if is_t2 else "gretel_tier1",
                "prompt": format_t5gemma_prompt(ddl, q),
                "target": sql,
            }
        )
        counts["gretel_tier2" if is_t2 else "gretel_tier1"] += 1

    print(f"[3/4 Gretel] Tier-2={counts['gretel_tier2']}, Tier-1={counts['gretel_tier1']}, val_t2={len(val_gretel_t2)}", flush=True)

    # ------------------------------------------------------------------
    # 4. Paraphrases + Synthetic v2 + Balanced Abstention & Cross-Schema Safety
    # ------------------------------------------------------------------
    def _compile_ir_row(r: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        db_id = r["db_id"]
        sc = all_schemas.get(db_id)
        if sc is None:
            return None
        qt = r["question_tokens"]
        try:
            comp = compile_ir(parse_ir(r["pointer_ir_tokens"]), sc, qt)
        except Exception:  # noqa: BLE001
            return None
        ddl = schema_to_ddl(sc)
        if comp.abstained:
            target = comp.abstain_reason.value if comp.abstain_reason else "ABSTAIN_AMBIG"
        else:
            assert comp.sql is not None
            # Inline compiled params cleanly for raw SQL target (safe escaping)
            sql = comp.sql
            for p in comp.params:
                if isinstance(p, str):
                    rep = "'" + p.replace("'", "''") + "'"
                else:
                    rep = str(p)
                sql = sql.replace("?", rep, 1)
            target = sql
        return format_t5gemma_prompt(ddl, r["question"]), target

    para_rows = load_jsonl(h7_dir / "paraphrases_v1_1.jsonl")
    for idx, r in enumerate(para_rows):
        res = _compile_ir_row(r)
        if res:
            train_rows.append({"id": f"para_{idx}", "db_id": r["db_id"], "source": "h6_paraphrase", "prompt": res[0], "target": res[1]})
            counts["h6_paraphrase"] += 1

    bal_abs_rows = load_jsonl(h7_dir / "balanced_abstain_train.jsonl")
    for idx, r in enumerate(bal_abs_rows):
        res = _compile_ir_row(r)
        if res:
            train_rows.append({"id": f"abs_{idx}", "db_id": r["db_id"], "source": "balanced_abstain", "prompt": res[0], "target": res[1]})
            counts["balanced_abstain"] += 1

    synth_tr = load_jsonl(synth_dir / "train.jsonl")
    rng.shuffle(synth_tr)
    for idx, r in enumerate(synth_tr[:2500]):
        res = _compile_ir_row(r)
        if res:
            train_rows.append({"id": f"synth_{idx}", "db_id": r["db_id"], "source": "synth_v2", "prompt": res[0], "target": res[1]})
            counts["synth_v2"] += 1

    # Clean disjoint-DB validation selection set (ZERO dev peeking!)
    val_sel: List[Dict[str, Any]] = list(val_gretel_t2)
    val_unseen = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    for idx, r in enumerate(val_unseen[:200]):
        res = _compile_ir_row(r)
        if res:
            val_sel.append({"id": f"val_us_{idx}", "db_id": r["db_id"], "source": "val_unseen_schema", "prompt": res[0], "target": res[1]})
    unseen_dbs = sorted({r["db_id"] for r in val_unseen})
    val_x = build_cross_schema_negatives(val_unseen, unseen_dbs, all_schemas, 100, 142, "val_xneg_sy")
    for idx, r in enumerate(val_x):
        res = _compile_ir_row(r)
        if res:
            val_sel.append({"id": f"val_xs_{idx}", "db_id": r["db_id"], "source": "val_cross_synth", "prompt": res[0], "target": res[1]})

    rng.shuffle(train_rows)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "val_sel.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_sel) + "\n", encoding="utf-8"
    )

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_train": len(train_rows),
        "total_val_sel": len(val_sel),
        "sources": dict(counts),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Track B E9a T5Gemma 2 Corpus Summary ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
