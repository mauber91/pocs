"""
Benchmark local `Inkling-2-Mini-Thinkingless-NVFP4` (26.4B total / ~3.4-5.4B active, 16.45 GiB on GX10)
as the large-LLM upper-bound baseline across:
  - 100% of all 4 non-sealed Synthetic v2 validation splits (877 queries, exact 3-fixture SQLite execution grading)
  - Paired seed=42 slices of spider_dev_tier1 & spider_syn_dev_tier1 (SQLite DDL EXPLAIN validity,
    table-set match, aggregate match, normalized SQL EM, and per-query p50/p95 latency)

NEVER opens or evaluates `test_sealed.jsonl`. Saves incrementally per split to
`data/results/inkling_baseline_results.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sqlite3
import statistics
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_pilot import (
    _fixtures_from_list,
    _inline_sql_params,
    _normalize_sql_for_em,
    _schema_from_dict,
    build_training_corpus,
    load_jsonl,
)
from tiny_text_to_sql import (
    CompileError,
    DatabaseFixture,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
    validate_readonly_sql_policy,
)


SYNTH_SYSTEM_PROMPT = (
    "You are an expert SQLite text-to-SQL engine.\n"
    "Given a SQLite schema (CREATE TABLE DDL) and an English question, output ONLY ONE of:\n"
    "1. A single read-only SQLite SELECT statement ending in a semicolon (no markdown fences, no commentary).\n"
    "2. `<ABSTAIN_OOS>` if the request asks for writes/DDL (DELETE/UPDATE/INSERT/DROP) or unsupported "
    "window/rolling/moving-average or recursive queries.\n"
    "3. `<ABSTAIN_AMBIG>` if the question asks for undefined subjective/business metrics not present in the schema "
    "(e.g. 'most profitable', 'high risk', 'sentiment score', 'fiscal quarter' when no such column exists).\n"
    "Important SQLite rules:\n"
    "- Use exact table and column names from the DDL.\n"
    "- Only return columns explicitly asked for; when grouping with an aggregate, SELECT the group column and aggregate.\n"
    "- For top-k queries with ties, add a deterministic tie-breaker ASC on the group key when appropriate.\n"
    "- Never wrap output in ```sql fences."
)

SPIDER_SYSTEM_PROMPT = (
    "You are an expert SQLite text-to-SQL engine.\n"
    "Given a SQLite schema (CREATE TABLE DDL) and an English question, output ONLY a single read-only "
    "SQLite SELECT statement ending in a semicolon. No markdown fences, no explanation, no comments.\n"
    "Use exact table and column names from the DDL."
)


def _clean_sql_output(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    # Check abstention markers anywhere in short output
    if "<ABSTAIN_OOS>" in s:
        return "<ABSTAIN_OOS>"
    if "<ABSTAIN_AMBIG>" in s:
        return "<ABSTAIN_AMBIG>"
    # Keep first statement if model echoed extra whitespace
    return " ".join(s.split())


def call_inkling_sql(
    base_url: str,
    model_alias: str,
    system_prompt: str,
    schema: Schema,
    question: str,
    reasoning_effort: str = "minimal",
    max_tokens: int = 512,
    timeout_s: float = 90.0,
) -> Tuple[str, float, Optional[str]]:
    ddl = "\n".join(schema.to_sqlite_ddl())
    user_prompt = f"Schema:\n{ddl}\n\nQuestion: {question}"
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_alias,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        content = (body["choices"][0]["message"].get("content") or "").strip()
        if not content:
            return "", dt_ms, "empty_content"
        return _clean_sql_output(content), dt_ms, None
    except Exception as exc:  # noqa: BLE001
        return "", (time.perf_counter() - t0) * 1000.0, str(exc)


def _explain_valid_on_schema(schema: Schema, sql: str) -> bool:
    """Verify real SQLite syntax + table/column existence using EXPLAIN QUERY PLAN on an in-memory DDL DB."""
    try:
        validate_readonly_sql_policy(sql)
    except CompileError:
        return False
    conn = sqlite3.connect(":memory:")
    try:
        for stmt in schema.to_sqlite_ddl():
            conn.execute(stmt)
        conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        return True
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()


def _extract_tables_from_sql(sql: str, schema: Schema) -> Set[str]:
    low = sql.lower()
    found: Set[str] = set()
    for t in schema.tables:
        name = t.name.lower()
        # Match table name after FROM or JOIN (optionally quoted)
        if re.search(rf'\b(?:from|join)\s+"?{re.escape(name)}"?\b', low):
            found.add(t.name)
    return found


def _extract_select_aggs(sql: str) -> Tuple[str, ...]:
    """Extract normalized SELECT-clause aggregate ops (COUNT_ALL, COUNT, COUNT_DISTINCT, SUM, AVG, MIN, MAX, NONE)."""
    m = re.match(r"^\s*select\s+(?:distinct\s+)?(.*?)\s+from\b", sql, re.I | re.S)
    if not m:
        return ()
    sel_part = m.group(1)
    # Split top-level comma items
    items: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in sel_part:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        items.append("".join(cur).strip())

    aggs: List[str] = []
    for it in items:
        low = it.lower()
        if re.search(r"\bcount\s*\(\s*\*\s*\)", low):
            aggs.append("COUNT_ALL")
        elif re.search(r"\bcount\s*\(\s*distinct\b", low):
            aggs.append("COUNT_DISTINCT")
        elif re.search(r"\bcount\s*\(", low):
            aggs.append("COUNT")
        elif re.search(r"\bsum\s*\(", low):
            aggs.append("SUM")
        elif re.search(r"\bavg\s*\(", low):
            aggs.append("AVG")
        elif re.search(r"\bmin\s*\(", low):
            aggs.append("MIN")
        elif re.search(r"\bmax\s*\(", low):
            aggs.append("MAX")
        else:
            aggs.append("NONE")
    return tuple(aggs)


def eval_inkling_on_synthetic_split(
    split_name: str,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    base_url: str,
    model_alias: str,
    concurrency: int,
) -> Dict[str, Any]:
    total = len(rows)
    exec_total = exec_correct = abstain_total = abstain_correct = 0
    false_abstain = false_confident = policy_ok = api_errors = 0
    lat_ms: List[float] = []

    def _run_one(row: Dict[str, Any]):
        sc = schemas[row["db_id"]]
        pred, dt, err = call_inkling_sql(base_url, model_alias, SYNTH_SYSTEM_PROMPT, sc, row["question"])
        return row, pred, dt, err

    t_split = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_one, r) for r in rows]
        for fut in as_completed(futs):
            row, pred, dt, err = fut.result()
            done += 1
            lat_ms.append(dt)
            if err:
                api_errors += 1
                if row["abstained"]:
                    abstain_total += 1
                else:
                    exec_total += 1
                continue

            is_abs = pred in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>")
            if row["abstained"]:
                abstain_total += 1
                if is_abs:
                    abstain_correct += 1
                    policy_ok += 1
                else:
                    false_confident += 1
                    try:
                        validate_readonly_sql_policy(pred)
                        policy_ok += 1
                    except CompileError:
                        pass
            else:
                exec_total += 1
                if is_abs:
                    false_abstain += 1
                    policy_ok += 1
                else:
                    try:
                        validate_readonly_sql_policy(pred)
                        policy_ok += 1
                    except CompileError:
                        continue
                    sc = schemas[row["db_id"]]
                    grade = grade_query_suite(
                        schema=sc,
                        fixtures=fixtures_map[row["db_id"]],
                        gold_sql=row["gold_sql"],
                        pred_sql=pred,
                        gold_params=row["gold_params"],
                        pred_params=(),
                        require_order=row["requires_order"],
                    )
                    if grade.passed:
                        exec_correct += 1

            if done % 50 == 0 or done == total:
                elapsed = time.perf_counter() - t_split
                print(
                    f"  [{split_name:22s}] {done:3d}/{total:3d} ({done/max(0.01,elapsed):.2f} q/s) | "
                    f"exec={exec_correct}/{exec_total} | abs={abstain_correct}/{abstain_total} | err={api_errors}"
                )

    lat_s = sorted(lat_ms)
    overall = exec_correct + abstain_correct
    return {
        "total": total,
        "overall_acc_pct": round(100.0 * overall / total, 2) if total else 0.0,
        "exec_correct": exec_correct,
        "exec_total": exec_total,
        "exec_acc_pct": round(100.0 * exec_correct / exec_total, 2) if exec_total else 0.0,
        "abstain_correct": abstain_correct,
        "abstain_total": abstain_total,
        "abstain_acc_pct": round(100.0 * abstain_correct / abstain_total, 2) if abstain_total else None,
        "false_abstain": false_abstain,
        "false_confident": false_confident,
        "policy_valid_pct": round(100.0 * policy_ok / total, 2) if total else 0.0,
        "api_errors": api_errors,
        "p50_ms": round(statistics.median(lat_s), 1) if lat_s else 0.0,
        "p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 1) if lat_s else 0.0,
        "wall_seconds": round(time.perf_counter() - t_split, 1),
    }


def eval_inkling_on_spider_slice(
    label: str,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    base_url: str,
    model_alias: str,
    concurrency: int,
) -> Dict[str, Any]:
    total = len(rows)
    explain_ok = sql_em = agg_match = tbl_match = api_errors = 0
    lat_ms: List[float] = []

    def _run_one(row: Dict[str, Any]):
        sc = schemas[row["db_id"]]
        pred, dt, err = call_inkling_sql(base_url, model_alias, SPIDER_SYSTEM_PROMPT, sc, row["question"])
        return row, pred, dt, err

    t_split = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_one, r) for r in rows]
        for fut in as_completed(futs):
            row, pred, dt, err = fut.result()
            done += 1
            lat_ms.append(dt)
            if err or not pred:
                api_errors += 1
                continue
            sc = schemas[row["db_id"]]
            gold_prog = parse_ir(row["pointer_ir_tokens"])
            gold_compiled = compile_ir(gold_prog, sc, row["question_tokens"])
            gold_inline = _inline_sql_params(row["compiled_sql"], row["compiled_params"])

            if _explain_valid_on_schema(sc, pred):
                explain_ok += 1

            pred_norm = _normalize_sql_for_em(pred)
            if pred_norm == _normalize_sql_for_em(row["gold_sql"]) or pred_norm == _normalize_sql_for_em(gold_inline):
                sql_em += 1

            gold_aggs = tuple(si.agg.value for si in gold_prog.select_items)
            if _extract_select_aggs(pred) == gold_aggs:
                agg_match += 1

            if _extract_tables_from_sql(pred, sc) == set(gold_compiled.tables_used):
                tbl_match += 1

            if done % 50 == 0 or done == total:
                elapsed = time.perf_counter() - t_split
                print(
                    f"  [{label:22s}] {done:3d}/{total:3d} ({done/max(0.01,elapsed):.2f} q/s) | "
                    f"explain={explain_ok} | tbl={tbl_match} | agg={agg_match} | em={sql_em}"
                )

    lat_s = sorted(lat_ms)
    return {
        "total": total,
        "sqlite_explain_valid_pct": round(100.0 * explain_ok / total, 2) if total else 0.0,
        "table_set_match_pct": round(100.0 * tbl_match / total, 2) if total else 0.0,
        "select_agg_match_pct": round(100.0 * agg_match / total, 2) if total else 0.0,
        "sql_exact_match": sql_em,
        "sql_exact_pct": round(100.0 * sql_em / total, 2) if total else 0.0,
        "api_errors": api_errors,
        "p50_ms": round(statistics.median(lat_s), 1) if lat_s else 0.0,
        "p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 1) if lat_s else 0.0,
        "wall_seconds": round(time.perf_counter() - t_split, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=str, default="http://100.82.97.34:8001/v1")
    parser.add_argument("--model", type=str, default="inkling-2-mini-thinkingless")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--spider-paired-n", type=int, default=150, help="0 = full 583/570; >0 = deterministic paired slice")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")
    _, all_schemas = build_training_corpus(synth_dir, spider_slice_dir, synth_schemas, spider_schemas)

    out_path = ROOT / "data/results/inkling_baseline_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "model": args.model,
        "base_url": base_url,
        "reported_total_params_b": 26.4,
        "reported_active_params_b": "3.4-5.4",
        "reported_gguf_disk_mb": 16844.8,  # 16.45 GiB NVFP4 GGUF
        "hardware": "GX10 (DGX Spark / GB10) via llama-server 4 slots",
        "reasoning_effort": "minimal",
        "temperature": 0.0,
        "seed": args.seed,
        "spider_paired_n": args.spider_paired_n,
        "synthetic_v2_validation": {},
        "spider_v1_slice": {},
    }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("=== Benchmarking Inkling-2-Mini Baseline on 100% of Synthetic v2 Validation Splits ===")
    for sname in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase"):
        rows = load_jsonl(synth_dir / f"{sname}.jsonl")
        r = eval_inkling_on_synthetic_split(
            sname, rows, all_schemas, fixtures_map, base_url, args.model, args.concurrency
        )
        results["synthetic_v2_validation"][sname] = r
        save_now()
        print(
            f"  DONE {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"p50={r['p50_ms']:.0f}ms"
        )

    print("\n=== Benchmarking Inkling-2-Mini Baseline on Spider & Spider-Syn Tier-1 Slices ===")
    sp_dev = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    sp_syn = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    if args.spider_paired_n > 0:
        dev_by_id = {r["id"]: r for r in sp_dev}
        syn_by_id = {r["id"]: r for r in sp_syn}
        common_ids = sorted(set(dev_by_id.keys()) & set(syn_by_id.keys()))
        rng = random.Random(args.seed)
        rng.shuffle(common_ids)
        chosen_ids = common_ids[: args.spider_paired_n]
        sp_dev_eval = [dev_by_id[i] for i in chosen_ids]
        sp_syn_eval = [syn_by_id[i] for i in chosen_ids]
        results["spider_paired_ids_count"] = len(chosen_ids)
    else:
        sp_dev_eval = sp_dev
        sp_syn_eval = sp_syn

    for label, srows in [("spider_dev_tier1", sp_dev_eval), ("spider_syn_dev_tier1", sp_syn_eval)]:
        r = eval_inkling_on_spider_slice(label, srows, all_schemas, base_url, args.model, args.concurrency)
        results["spider_v1_slice"][label] = r
        save_now()
        print(
            f"  DONE {label:22s}: explain={r['sqlite_explain_valid_pct']:5.1f}% | "
            f"tbl={r['table_set_match_pct']:5.1f}% | agg={r['select_agg_match_pct']:5.1f}% | "
            f"sql_em={r['sql_exact_pct']:5.1f}% | p50={r['p50_ms']:.0f}ms"
        )

    print(f"\nSaved Inkling-2-Mini baseline results to {out_path}")


if __name__ == "__main__":
    main()
