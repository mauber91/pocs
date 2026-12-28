"""Build Synthetic v2 and evaluate the P0 non-neural heuristic baseline on all validation benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_text_to_sql import (
    Column,
    ColumnType,
    CompileError,
    DatabaseFixture,
    ForeignKey,
    PointerIRGrammarMask,
    Schema,
    Table,
    build_synthetic_v2_dataset,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
    predict_p0,
)


def _schema_from_dict(d: Dict[str, Any]) -> Schema:
    tables = tuple(
        Table(
            name=t["name"],
            columns=tuple(
                Column(
                    name=c["name"],
                    col_type=ColumnType(c["col_type"]),
                    primary_key=c["primary_key"],
                    nullable=c["nullable"],
                )
                for c in t["columns"]
            ),
        )
        for t in d["tables"]
    )
    fks = tuple(
        ForeignKey(fk["from_table"], fk["from_column"], fk["to_table"], fk["to_column"])
        for fk in d["foreign_keys"]
    )
    return Schema(db_id=d["db_id"], tables=tables, foreign_keys=fks)


def _fixtures_from_list(raw_list: List[Dict[str, Any]]) -> List[DatabaseFixture]:
    return [
        DatabaseFixture(
            fixture_id=item["fixture_id"],
            rows_by_table={k: [tuple(r) for r in rows] for k, rows in item["rows_by_table"].items()},
        )
        for item in raw_list
    ]


def eval_p0_on_synthetic_split(
    split_path: Path,
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
) -> Dict[str, Any]:
    rows = [json.loads(ln) for ln in split_path.read_text(encoding="utf-8").strip().splitlines() if ln]
    total = len(rows)
    exec_total = 0
    exec_correct = 0
    abstain_total = 0
    abstain_correct = 0
    false_abstain = 0
    false_confident = 0
    mask_valid = 0
    compile_ok = 0
    ir_exact = 0
    latencies_ms: List[float] = []

    for row in rows:
        schema = schemas[row["db_id"]]
        q_tokens = row["question_tokens"]
        t0 = time.perf_counter()
        prog, ir_toks = predict_p0(row["question"], schema, allow_abstain=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        mask = PointerIRGrammarMask(schema, len(q_tokens), type_constrained=True)
        if mask.validate_sequence(ir_toks):
            mask_valid += 1
        if ir_toks == row["pointer_ir_tokens"]:
            ir_exact += 1

        try:
            compiled = compile_ir(prog, schema, q_tokens)
            compile_ok += 1
        except CompileError:
            if row["abstained"]:
                abstain_total += 1
            else:
                exec_total += 1
            continue

        if row["abstained"]:
            abstain_total += 1
            if compiled.abstained:
                abstain_correct += 1
            else:
                false_confident += 1
        else:
            exec_total += 1
            if compiled.abstained:
                false_abstain += 1
                continue
            assert compiled.sql is not None
            grade = grade_query_suite(
                schema=schema,
                fixtures=fixtures_map[row["db_id"]],
                gold_sql=row["gold_sql"],
                pred_sql=compiled.sql,
                gold_params=row["gold_params"],
                pred_params=compiled.params,
                require_order=row["requires_order"],
            )
            if grade.passed:
                exec_correct += 1

    lat_sorted = sorted(latencies_ms)
    p50 = statistics.median(lat_sorted) if lat_sorted else 0.0
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0
    overall_correct = exec_correct + abstain_correct
    return {
        "total": total,
        "overall_acc_pct": round(100.0 * overall_correct / total, 2) if total else 0.0,
        "exec_correct": exec_correct,
        "exec_total": exec_total,
        "exec_acc_pct": round(100.0 * exec_correct / exec_total, 2) if exec_total else 0.0,
        "abstain_correct": abstain_correct,
        "abstain_total": abstain_total,
        "abstain_acc_pct": round(100.0 * abstain_correct / abstain_total, 2) if abstain_total else 0.0,
        "false_abstain": false_abstain,
        "false_confident": false_confident,
        "ir_exact_match": ir_exact,
        "mask_valid_pct": round(100.0 * mask_valid / total, 2) if total else 0.0,
        "compile_ok_pct": round(100.0 * compile_ok / total, 2) if total else 0.0,
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
    }


def eval_p0_on_spider_slice(
    slice_path: Path,
    spider_schemas: Dict[str, Any],
) -> Dict[str, Any]:
    rows = [json.loads(ln) for ln in slice_path.read_text(encoding="utf-8").strip().splitlines() if ln]
    total = len(rows)
    mask_valid = 0
    compile_ok = 0
    ir_exact = 0
    agg_match = 0
    col_set_match = 0
    table_set_match = 0
    latencies_ms: List[float] = []

    for row in rows:
        schema = spider_schemas[row["db_id"]].schema
        q_tokens = row["question_tokens"]
        gold_prog = parse_ir(row["pointer_ir_tokens"])

        t0 = time.perf_counter()
        pred_prog, pred_toks = predict_p0(row["question"], schema, allow_abstain=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mask = PointerIRGrammarMask(schema, len(q_tokens), type_constrained=True)
        if mask.validate_sequence(pred_toks):
            mask_valid += 1
        if pred_toks == row["pointer_ir_tokens"]:
            ir_exact += 1

        # Component metrics (AST-level since Spider SQLite DB files are not local yet)
        gold_aggs = tuple(si.agg for si in gold_prog.select_items)
        pred_aggs = tuple(si.agg for si in pred_prog.select_items)
        if gold_aggs == pred_aggs:
            agg_match += 1

        gold_cols = {si.col_index for si in gold_prog.select_items if si.col_index is not None}
        pred_cols = {si.col_index for si in pred_prog.select_items if si.col_index is not None}
        if gold_cols == pred_cols:
            col_set_match += 1

        try:
            compiled = compile_ir(pred_prog, schema, q_tokens)
            compile_ok += 1
            gold_compiled = compile_ir(gold_prog, schema, q_tokens)
            if set(compiled.tables_used) == set(gold_compiled.tables_used):
                table_set_match += 1
        except CompileError:
            pass

    lat_sorted = sorted(latencies_ms)
    return {
        "total": total,
        "ir_exact_match": ir_exact,
        "ir_exact_pct": round(100.0 * ir_exact / total, 2) if total else 0.0,
        "select_agg_match_pct": round(100.0 * agg_match / total, 2) if total else 0.0,
        "select_col_match_pct": round(100.0 * col_set_match / total, 2) if total else 0.0,
        "table_set_match_pct": round(100.0 * table_set_match / total, 2) if total else 0.0,
        "mask_valid_pct": round(100.0 * mask_valid / total, 2) if total else 0.0,
        "compile_ok_pct": round(100.0 * compile_ok / total, 2) if total else 0.0,
        "p50_ms": round(statistics.median(lat_sorted), 3) if lat_sorted else 0.0,
        "p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 3) if lat_sorted else 0.0,
        "note": "AST/component metrics only (Spider SQLite .sqlite DBs not local yet).",
    }


def main() -> None:
    synth_v2_dir = ROOT / "data" / "synthetic_v2"
    manifest = build_synthetic_v2_dataset(synth_v2_dir, seed=20261227)
    print("=== Synthetic v2 dataset built (shuffled multi-topology) ===")
    for name, info in manifest["splits"].items():
        print(
            f"  {name:22s}: total={info['count']:4d} (exec={info['executable']:4d}, abstain={info['abstain']:3d}) | "
            f"domains={len(info['base_domains']):2d}, variants={info['schema_variants']:2d}, "
            f"topos={len(info['topologies'])}, skels={len(info['skeletons']):2d}"
        )

    raw_schemas = json.loads((synth_v2_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_v2_dir / "fixtures.json").read_text(encoding="utf-8"))
    schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}

    results: Dict[str, Any] = {"synthetic_v2_validation": {}, "spider_v1_slice": {}}

    # Evaluate P0 on all 4 non-sealed synthetic validation splits (NEVER touch test_sealed.jsonl!)
    print("\n=== P0 Non-Neural Baseline — Synthetic v2 (3-Fixture Execution Accuracy) ===")
    for split in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase"):
        r = eval_p0_on_synthetic_split(synth_v2_dir / f"{split}.jsonl", schemas, fixtures_map)
        results["synthetic_v2_validation"][split] = r
        print(
            f"  {split:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"abstain={r['abstain_correct']:2d}/{r['abstain_total']:2d} ({r['abstain_acc_pct']:5.1f}%) | "
            f"compile={r['compile_ok_pct']:5.1f}% | mask={r['mask_valid_pct']:5.1f}% | p50={r['p50_ms']:.2f}ms"
        )

    # Evaluate P0 on real Spider & Spider-Syn Tier-1 slices
    tables_path = ROOT / "data" / "raw" / "spider" / "tables.json"
    slice_dir = ROOT / "data" / "spider_v1_slice"
    if tables_path.exists() and slice_dir.exists():
        sp_schemas = load_spider_tables(tables_path)
        print("\n=== P0 Non-Neural Baseline — Spider & Spider-Syn Tier-1 Slices (AST/Component) ===")
        for label in ("spider_dev_tier1", "spider_syn_dev_tier1"):
            p = slice_dir / f"{label}.jsonl"
            if p.exists():
                r = eval_p0_on_spider_slice(p, sp_schemas)
                results["spider_v1_slice"][label] = r
                print(
                    f"  {label:22s}: total={r['total']:3d} | IR_exact={r['ir_exact_match']:3d} ({r['ir_exact_pct']:5.2f}%) | "
                    f"agg={r['select_agg_match_pct']:5.1f}% | sel_col={r['select_col_match_pct']:5.1f}% | "
                    f"tables={r['table_set_match_pct']:5.1f}% | compile={r['compile_ok_pct']:5.1f}% | mask={r['mask_valid_pct']:5.1f}%"
                )

    out_path = ROOT / "data" / "results" / "p0_baseline_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved P0 results to {out_path}")


if __name__ == "__main__":
    main()
