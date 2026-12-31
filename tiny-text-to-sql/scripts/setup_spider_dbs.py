"""
Verify SHA-256 of downloaded `data/raw/spider/spider_data.zip`, extract the 20 official Spider dev
`.sqlite` databases into `data/raw/spider/database/<db_id>/<db_id>.sqlite`, record provenance in
`data/raw/spider/PROVENANCE.json`, and audit Gold SQL vs. Compiled Gold Pointer-IR execution
fidelity across all 583 spider_dev_tier1 and 570 spider_syn_dev_tier1 queries.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import zipfile
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_text_to_sql import (
    compile_ir,
    execute_readonly_query,
    load_spider_tables,
    parse_ir,
)


EXPECTED_ZIP_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
HF_COMMIT_SHA = "4a01bbac6520cd35b216db9e1724e5e1ada60aa4"
HF_ARCHIVE_URL = (
    f"https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/{HF_COMMIT_SHA}/spider_data.zip"
)


def _row_sort_key(row: Tuple[Any, ...]) -> Tuple[Tuple[int, Any], ...]:
    key: List[Tuple[int, Any]] = []
    for v in row:
        if v is None:
            key.append((0, ""))
        elif isinstance(v, bool):
            key.append((1, float(int(v))))
        elif isinstance(v, (int, float)):
            if math.isnan(v):
                key.append((2, 0.0))
            else:
                key.append((1, round(float(v), 5)))
        elif isinstance(v, bytes):
            key.append((3, v))
        else:
            key.append((4, str(v)))
    return tuple(key)


def _cells_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool):
        a = float(int(a))
    if isinstance(b, bool):
        b = float(int(b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(float(a), float(b), rel_tol=float_tol, abs_tol=float_tol)
    return str(a) == str(b)


def compare_spider_results(
    gold_rows: Sequence[Tuple[Any, ...]],
    pred_rows: Sequence[Tuple[Any, ...]],
    require_order: bool = False,
    float_tol: float = 1e-6,
) -> Tuple[bool, str]:
    """Fast O(N log N) multiset or ordered exact comparison for Spider SQLite result sets."""
    if len(gold_rows) != len(pred_rows):
        return False, f"row_count_mismatch:{len(gold_rows)}!={len(pred_rows)}"
    if not gold_rows:
        return True, "both_empty"
    if len(gold_rows[0]) != len(pred_rows[0]):
        return False, f"col_count_mismatch:{len(gold_rows[0])}!={len(pred_rows[0])}"

    if require_order:
        for i, (gr, pr) in enumerate(zip(gold_rows, pred_rows)):
            if not all(_cells_equal(a, b, float_tol) for a, b in zip(gr, pr)):
                return False, f"ordered_mismatch_at_{i}"
        return True, "ordered_match"

    g_sorted = sorted(gold_rows, key=_row_sort_key)
    p_sorted = sorted(pred_rows, key=_row_sort_key)
    for i, (gr, pr) in enumerate(zip(g_sorted, p_sorted)):
        if not all(_cells_equal(a, b, float_tol) for a, b in zip(gr, pr)):
            return False, f"multiset_mismatch_at_{i}"
    return True, "multiset_match"


def sql_requires_order(sql: str) -> bool:
    return bool(re.search(r"\bORDER\s+BY\b", sql, flags=re.IGNORECASE))


def main() -> None:
    spider_raw = ROOT / "data/raw/spider"
    zpath = spider_raw / "spider_data.zip"
    db_root = spider_raw / "database"
    db_root.mkdir(parents=True, exist_ok=True)

    sp_dev = [json.loads(l) for l in (ROOT / "data/spider_v1_slice/spider_dev_tier1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sp_syn = [json.loads(l) for l in (ROOT / "data/spider_v1_slice/spider_syn_dev_tier1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_dbs = sorted({r["db_id"] for r in sp_dev} | {r["db_id"] for r in sp_syn})

    # Step 1: Verify & extract if zip present
    if zpath.exists():
        h = hashlib.sha256()
        with zpath.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        print(f"Archive SHA-256: {sha} | match={sha == EXPECTED_ZIP_SHA256}")
        if sha != EXPECTED_ZIP_SHA256:
            raise RuntimeError(f"Checksum mismatch: got {sha}, expected {EXPECTED_ZIP_SHA256}")

        extracted: Dict[str, Dict[str, Any]] = {}
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.endswith(".sqlite"):
                    continue
                parts = info.filename.replace("\\", "/").split("/")
                if "__MACOSX" in parts or parts[-1].startswith("._"):
                    continue
                if "database" in parts:
                    idx = parts.index("database")
                    if idx + 2 < len(parts):
                        db_id = parts[idx + 1]
                        if db_id in dev_dbs and parts[-1] == f"{db_id}.sqlite":
                            raw_bytes = zf.read(info.filename)
                            if not raw_bytes.startswith(b"SQLite format 3\x00"):
                                continue
                            dst = db_root / db_id / f"{db_id}.sqlite"
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(raw_bytes)
                            extracted[db_id] = {
                                "bytes": len(raw_bytes),
                                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                            }
        print(f"Extracted {len(extracted)}/{len(dev_dbs)} dev SQLite DBs ({sum(v['bytes'] for v in extracted.values())/1e6:.2f} MB total)")
        assert len(extracted) == len(dev_dbs), f"Missing DBs: {sorted(set(dev_dbs) - set(extracted))}"

        # Update PROVENANCE.json
        prov_path = spider_raw / "PROVENANCE.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        prov["sqlite_dev_databases"] = {
            "source_repo": "HAL-9001/spider-databases",
            "commit_sha": HF_COMMIT_SHA,
            "archive_url": HF_ARCHIVE_URL,
            "archive_sha256": EXPECTED_ZIP_SHA256,
            "extracted_dev_dbs_count": len(extracted),
            "extracted_total_bytes": sum(v["bytes"] for v in extracted.values()),
            "databases": dict(sorted(extracted.items())),
        }
        prov_path.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Remove 196 MB zip after verified extraction so repo stays lean
        zpath.unlink()
        print("Updated PROVENANCE.json and removed temporary spider_data.zip.")

    # Step 2: Audit all 20 DBs + Gold SQL vs Compiled Gold Pointer-IR execution fidelity!
    print("\n=== Auditing 20 Dev DBs + Gold SQL vs. Compiled Pointer-IR Fidelity ===")
    for db_id in dev_dbs:
        p = db_root / db_id / f"{db_id}.sqlite"
        assert p.exists(), f"Missing {p}"
        con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True)
        n_tbl = con.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        con.close()
        print(f"  {db_id:30s}: {p.stat().st_size/1024:8.1f} KB | {n_tbl:2d} tables")

    spider_schemas = load_spider_tables(spider_raw / "tables.json")

    audit_summary: Dict[str, Any] = {}
    for split_name, rows in [("spider_dev_tier1", sp_dev), ("spider_syn_dev_tier1", sp_syn)]:
        gold_ok = comp_ok = match_ok = empty_gold = 0
        mismatches: List[Dict[str, Any]] = []
        for r in rows:
            db_path = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
            sc = spider_schemas[r["db_id"]].schema
            g_res = execute_readonly_query(db_path, r["gold_sql"], (), timeout_ms=5000.0, max_rows=50000)
            if g_res.ok:
                gold_ok += 1
                if len(g_res.rows) == 0:
                    empty_gold += 1

            compiled = compile_ir(parse_ir(r["pointer_ir_tokens"]), sc, r["question_tokens"])
            c_res = execute_readonly_query(db_path, compiled.sql, compiled.params, timeout_ms=5000.0, max_rows=50000)
            if c_res.ok:
                comp_ok += 1

            if g_res.ok and c_res.ok:
                req_ord = sql_requires_order(r["gold_sql"])
                ok, reason = compare_spider_results(g_res.rows, c_res.rows, require_order=req_ord)
                if ok:
                    match_ok += 1
                else:
                    mismatches.append({
                        "id": r["id"],
                        "db_id": r["db_id"],
                        "reason": reason,
                        "gold_sql": r["gold_sql"],
                        "compiled_sql": compiled.sql,
                        "compiled_params": compiled.params,
                        "gold_sample": g_res.rows[:2],
                        "comp_sample": c_res.rows[:2],
                    })
            else:
                mismatches.append({
                    "id": r["id"],
                    "db_id": r["db_id"],
                    "reason": f"exec_error(gold={g_res.error}, comp={c_res.error})",
                    "gold_sql": r["gold_sql"],
                    "compiled_sql": compiled.sql,
                })

        print(
            f"\n[{split_name}] total={len(rows)} | gold_exec_ok={gold_ok}/{len(rows)} "
            f"| compiled_ir_exec_ok={comp_ok}/{len(rows)} | gold==compiled_ir={match_ok}/{len(rows)} "
            f"({100.0*match_ok/len(rows):.2f}%) | empty_gold_rows={empty_gold}"
        )
        for m in mismatches[:10]:
            print(f"  MISMATCH {m['id']} ({m['db_id']}): {m['reason']} | gold={m['gold_sql']} | comp={m['compiled_sql']} params={m.get('compiled_params')}")
        audit_summary[split_name] = {
            "total": len(rows),
            "gold_exec_ok": gold_ok,
            "compiled_ir_exec_ok": comp_ok,
            "gold_vs_compiled_ir_match": match_ok,
            "gold_vs_compiled_ir_match_pct": round(100.0 * match_ok / len(rows), 2),
            "empty_gold_results": empty_gold,
            "mismatch_count": len(mismatches),
            "sample_mismatches": mismatches[:10],
        }

    out = ROOT / "data/results/spider_db_fidelity_audit.json"
    out.write_text(json.dumps(audit_summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"\nSaved fidelity audit to {out}")


if __name__ == "__main__":
    main()
