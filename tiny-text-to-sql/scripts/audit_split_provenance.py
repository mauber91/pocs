"""
Phase 11 (`A3`): Audit-Proof Split Provenance & Leakage Verification Manifest.

Audits every existing training corpus (`data/h11_v12_corpus/*` and `data/e9a_t5gemma2/*`)
against the fail-closed `SplitExclusionSet` (Spider Dev, Spider-Syn Dev, BIRD Dev questions +
DB IDs + table sets, Spider 2.0-Lite Local, Synthetic v2 val splits, and opaque SHA-256 hashes
of permanently frozen `test_sealed.jsonl`).

Emits `data/results/split_provenance_manifest.json` with exact overlap counts, SHA-256
checksums of all holdout files, and clear classification of exact leakage vs. generic SQL
template coincidences.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_text_to_sql import load_spider_tables
from tiny_text_to_sql.split_guard import (
    SplitExclusionSet,
    build_split_exclusion_set,
    canonicalize_sql,
    normalize_question,
    sha256_file,
)


def _load_per_split_qsets() -> Dict[str, set]:
    """Separate normalized question sets by target split so IID template matches are never conflated with external benchmark leakage."""
    splits: Dict[str, set] = {
        "spider_dev": set(),
        "spider_syn": set(),
        "bird_dev": set(),
        "spider2_lite": set(),
        "synth_val_iid": set(),
        "synth_val_unseen": set(),
    }
    sp_dir = ROOT / "data/raw/spider"
    for ex in json.loads((sp_dir / "dev.json").read_text(encoding="utf-8")):
        splits["spider_dev"].add(normalize_question(ex.get("question", "")))
    for ex in json.loads((sp_dir / "dev_syn.json").read_text(encoding="utf-8")):
        splits["spider_syn"].add(normalize_question(ex.get("SpiderSynQuestion") or ex.get("question", "")))
    for ex in json.loads((ROOT / "data/raw/external/bird_dev/dev_20251106.json").read_text(encoding="utf-8")):
        splits["bird_dev"].add(normalize_question(ex.get("question", "")))
    s2p = ROOT / "data/raw/external/spider2/spider2-lite/spider2-lite.jsonl"
    if s2p.exists():
        for line in s2p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if str(rec.get("instance_id", "")).startswith("local"):
                    splits["spider2_lite"].add(normalize_question(rec.get("question", "")))
    sy_dir = ROOT / "data/synthetic_v2"
    for line in (sy_dir / "val_iid.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            splits["synth_val_iid"].add(normalize_question(json.loads(line).get("question", "")))
    for fn in ("val_unseen_schema.jsonl", "val_unseen_skeleton.jsonl", "val_unseen_paraphrase.jsonl"):
        for line in (sy_dir / fn).read_text(encoding="utf-8").splitlines():
            if line.strip():
                splits["synth_val_unseen"].add(normalize_question(json.loads(line).get("question", "")))
    return splits


def _audit_jsonl(
    path: Path,
    exc: SplitExclusionSet,
    table_map: Dict[str, List[str]],
    split_qsets: Dict[str, set],
    q_key: str = "question",
    sql_key: str = "gold_sql",
    prompt_extract_q: bool = False,
) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    counts = Counter()
    q_by_target = Counter()
    examples_by_reason: Dict[str, List[Dict[str, Any]]] = {}
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n += 1
        rec = json.loads(line)
        q = rec.get(q_key, "")
        if prompt_extract_q and not q and "prompt" in rec:
            p = rec["prompt"]
            if "Question:" in p:
                q = p.split("Question:", 1)[1].split("\nSQL:", 1)[0].strip()
        db_id = rec.get("db_id")
        raw_db = db_id
        if isinstance(raw_db, str) and raw_db.startswith("bird_"):
            raw_db = raw_db[5:]
        tnames = table_map.get(db_id or "", None)
        blocked, reason = exc.check_example(
            q,
            db_id=raw_db,
            table_names=(tnames if tnames and len(tnames) >= 2 else None),
            sql=rec.get(sql_key),
            check_sql_exact=False,
        )
        if blocked and reason:
            counts[reason] += 1
            if reason == "forbidden_question":
                qn = normalize_question(q)
                for sk, qset in split_qsets.items():
                    if qn in qset:
                        q_by_target[sk] += 1
            lst = examples_by_reason.setdefault(reason, [])
            if len(lst) < 5:
                lst.append({"id": rec.get("id"), "db_id": db_id, "source": rec.get("source")})
        if rec.get(sql_key) and canonicalize_sql(rec[sql_key]) in exc.forbidden_canonical_sql:
            counts["canonical_sql_coincidence_diag"] += 1

    return {
        "exists": True,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "rows": n,
        "hard_overlap_counts": {k: v for k, v in sorted(counts.items()) if k != "canonical_sql_coincidence_diag"},
        "question_overlap_by_target_split": dict(sorted(q_by_target.items())),
        "canonical_sql_coincidence_diag": counts.get("canonical_sql_coincidence_diag", 0),
        "sample_overlaps": examples_by_reason,
    }


def main() -> None:
    exc = build_split_exclusion_set(
        ROOT,
        require_spider=True,
        require_bird_dev=True,
        require_synth_v2=True,
        require_sealed_test=True,
    )

    # Build table map for spider + h11 external schemas
    table_map: Dict[str, List[str]] = {}
    sp_tables = load_spider_tables(ROOT / "data/raw/spider/tables.json")
    for db_id, rec in sp_tables.items():
        if rec.schema:
            table_map[db_id] = [t.name for t in rec.schema.tables]
    ext_sc_p = ROOT / "data/h11_v12_corpus/external_schemas_v12.json"
    if ext_sc_p.exists():
        ext_raw = json.loads(ext_sc_p.read_text(encoding="utf-8"))
        for db_id, sdef in ext_raw.items():
            table_map[db_id] = [t["name"] for t in sdef.get("tables", [])]

    split_qsets = _load_per_split_qsets()
    manifest = {
        "phase": "Phase 11 (A3 Split Provenance & Leakage Audit)",
        "exclusion_registry": exc.summary_dict(),
        "audited_corpora": {
            "h11_spider_train_v12": _audit_jsonl(ROOT / "data/h11_v12_corpus/spider_train_v12.jsonl", exc, table_map, split_qsets),
            "h11_external_train_v12": _audit_jsonl(ROOT / "data/h11_v12_corpus/external_train_v12.jsonl", exc, table_map, split_qsets),
            "e9a_t5gemma2_train": _audit_jsonl(
                ROOT / "data/e9a_t5gemma2/train.jsonl",
                exc,
                table_map,
                split_qsets,
                q_key="question",
                sql_key="target",
                prompt_extract_q=True,
            ),
        },
    }
    out_path = ROOT / "data/results/split_provenance_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
