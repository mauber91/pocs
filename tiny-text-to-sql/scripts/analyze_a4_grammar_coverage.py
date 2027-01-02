"""
Phase 11 (`A4`): Grammar Coverage vs. Model Error Decomposition (Official Spider 1.0 & BIRD Dev).

Directly answers AUDIT.md F2 & A4:
  1. Classifies every gold SQL query in Official Spider 1.0 Dev (n=1,034) and Official BIRD Dev
     (n=1,534) via AST inspection + `convert_sql_to_pointer_ir_v12` + real SQLite execution check:
       - `supported_v11`: converts to v1.1 Pointer-IR & executes identically to raw gold SQL
       - `newly_supported_v12`: converts to v1.2 Pointer-IR (uses >=1 v1.2 token) & executes identically
       - `unsupported_construct`: uses explicit out-of-v1.2 SQL constructs (tagged by exact taxonomy:
         `schema_width_overflow`, `cte_with`, `case_when`, `window_fn`, `scalar_fn_or_cast`,
         `from_or_deep_subquery`, `self_join_or_multi_alias`, `complex_expr_or_agg_arith`, `other_sql_op`)
       - `converter_or_exec_unresolved`: within nominal v1.2 grammar but converter returned None or
         compiled SQL disagreed with gold SQL on SQLite (isolates converter gaps from grammar limits!)
  2. Joins against saved per-question predictions (`data/results/four_suite_preds/*.jsonl`) for:
       - `P3a_H9_GRPO_19M` (v1.1) vs `P3a_H11_v12_19M_GRPO` (v1.2)
       - `M4_UltraBERT_150M_GRPO` (v1.1) vs `M4_UltraBERT_v12_150M_GRPO` (v1.2)
       - `T5Gemma2_270M_SFT` (Track B Full-SQL) & `Gemma4_E2B_ZeroShot` (5.1B)
  3. Computes conditional EX per coverage bucket, exact paired v1.1 -> v1.2 win/loss matrices
     (`both_right`, `v12_gained`, `v12_lost`, `both_wrong`), and a model error taxonomy on
     supported-but-missed queries.

Saves full report to `data/results/a4_grammar_coverage_decomposition.json`.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_h11_v12_corpus import convert_sql_to_pointer_ir_v12
from scripts.eval_four_suites import SpiderFullGoldCache, load_all_four_suites
from tiny_text_to_sql import load_spider_tables
from tiny_text_to_sql.benchmarks import BirdGoldCache, SQLiteSchemaCatalog


_SUPPORTED_FUNCS = {
    "count", "sum", "avg", "min", "max",
}


def _diagnose_unsupported_ast(gold_sql: str, schema_ok: bool) -> Tuple[Optional[str], List[str]]:
    """Return (primary_unsupported_reason_or_None, all_tags) from SQLite AST."""
    tags: List[str] = []
    if not schema_ok:
        tags.append("schema_width_overflow")

    try:
        ast = sqlglot.parse_one(gold_sql, read="sqlite")
    except Exception:  # noqa: BLE001
        tags.append("sqlglot_parse_error")
        return tags[0], tags

    if ast.find(exp.With):
        tags.append("cte_with")
    if ast.find(exp.Window):
        tags.append("window_fn")
    if ast.find(exp.Case) or ast.find(exp.If):
        tags.append("case_when")

    # Scalar functions / casts / string/date ops outside {COUNT, SUM, AVG, MIN, MAX}
    if ast.find(exp.Cast) or ast.find(exp.TryCast):
        tags.append("scalar_fn_or_cast")
    for fn in ast.find_all(exp.Func):
        if isinstance(fn, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Cast, exp.TryCast)):
            continue
        name = (fn.sql_name() or fn.key or "").lower()
        if name and name not in _SUPPORTED_FUNCS:
            tags.append("scalar_fn_or_cast")
            break

    # Subquery in FROM/JOIN or depth >= 2 nested subqueries or EXISTS
    if ast.find(exp.Exists):
        tags.append("from_or_deep_subquery")
    else:
        for sub in ast.find_all(exp.Subquery):
            parent = sub.parent
            if isinstance(parent, (exp.From, exp.Join)):
                tags.append("from_or_deep_subquery")
                break
            if sub.find(exp.Subquery) is not None or sub.find(exp.Union) is not None or sub.find(exp.Intersect) is not None or sub.find(exp.Except) is not None:
                tags.append("from_or_deep_subquery")
                break

    # Self-joins (same table referenced >= 2 times in a single SELECT)
    for sel in ast.find_all(exp.Select):
        tbls = [t.name.lower() for t in sel.find_all(exp.Table) if t.find_ancestor(exp.Select) is sel and t.name]
        if len(tbls) != len(set(tbls)):
            tags.append("self_join_or_multi_alias")
            break

    # Arithmetic inside WHERE / ORDER / HAVING or agg arithmetic like SUM(a) / COUNT(b)
    for binop in ast.find_all((exp.Add, exp.Sub, exp.Mul, exp.Div)):
        if binop.find(exp.AggFunc) is not None:
            # Check if arithmetic combines aggregates or lives outside SELECT
            anc_where = binop.find_ancestor(exp.Where, exp.Having, exp.Order)
            if anc_where is not None:
                tags.append("complex_expr_or_agg_arith")
                break
        else:
            anc_where = binop.find_ancestor(exp.Where, exp.Having, exp.Order)
            if anc_where is not None:
                tags.append("complex_expr_or_agg_arith")
                break

    # Deduplicate preserving priority order
    seen = set()
    uniq = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return (uniq[0] if uniq else None), uniq


def _extract_tables_from_sql(sql: str) -> set:
    if not sql:
        return set()
    try:
        ast = sqlglot.parse_one(sql, read="sqlite")
        return {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    except Exception:  # noqa: BLE001
        return set(re.findall(r'\b(?:from|join)\s+"?([a-zA-Z0-9_]+)"?', sql, flags=re.IGNORECASE))


def _classify_model_miss(pred_rec: Dict[str, Any], gold_sql: str) -> str:
    """Coarse failure taxonomy on supported-but-missed queries."""
    pred_sql = pred_rec.get("pred_sql") or pred_rec.get("eg") or ""
    exec_ok = pred_rec.get("exec_ok")
    if exec_ok is None:
        exec_ok = bool(pred_sql) and "ABSTAIN" not in pred_sql.upper()
    if not pred_sql or "ABSTAIN" in pred_sql.upper():
        return "false_refusal_or_empty"
    if not exec_ok:
        return "compile_or_exec_error"

    gt = _extract_tables_from_sql(gold_sql)
    pt = _extract_tables_from_sql(pred_sql)
    if gt and pt and gt != pt:
        return "wrong_tables_or_join"

    g_low = gold_sql.lower()
    p_low = pred_sql.lower()
    if ("group by" in g_low) != ("group by" in p_low) or ("having" in g_low) != ("having" in p_low):
        return "wrong_group_or_having"
    if any(k in g_low for k in ("union", "intersect", "except")) != any(k in p_low for k in ("union", "intersect", "except")):
        return "wrong_set_op_or_subquery"
    if ("order by" in g_low) != ("order by" in p_low) or ("limit" in g_low) != ("limit" in p_low):
        return "wrong_order_or_limit"
    if ("where" in g_low) != ("where" in p_low):
        return "wrong_filter_or_literal"
    return "wrong_col_agg_or_value"


def _load_preds(model_key: str, suite_name: str) -> Dict[str, Dict[str, Any]]:
    for p in (
        ROOT / f"data/results/a2_shipped_onnx_preds/{model_key}_onnx_cpu.jsonl",
        ROOT / f"data/results/four_suite_preds/{model_key}.jsonl",
    ):
        if p.exists():
            out: Dict[str, Dict[str, Any]] = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("suite") == suite_name:
                    out[rec["id"]] = rec
            if out:
                return out
    return {}


def _is_hit(rec: Optional[Dict[str, Any]]) -> bool:
    if not rec:
        return False
    if "matched" in rec:
        return bool(rec["matched"])
    if "ok_eg" in rec:
        return bool(rec["ok_eg"])
    return False


def analyze_suite(
    suite_name: str,
    rows: List[Dict[str, Any]],
    pred_suite_key: str,
    schema_fn,
    grade_fn,
    model_keys: List[str],
    v11_v12_pairs: List[Tuple[str, str, str]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    preds_by_model = {mk: _load_preds(mk, pred_suite_key) for mk in model_keys}

    bucket_counts = Counter()
    unsupported_primary = Counter()
    unsupported_all_tags = Counter()
    bucket_by_id: Dict[str, str] = {}
    gold_by_id: Dict[str, str] = {}
    unresolved_samples: List[Dict[str, Any]] = []

    for r in rows:
        rid = r["id"]
        gold_sql = r["gold_sql"]
        gold_by_id[rid] = gold_sql
        sc, pruned = schema_fn(r)
        schema_ok = (sc is not None) and (not pruned)

        primary_unsup, all_tags = _diagnose_unsupported_ast(gold_sql, schema_ok)

        conv = None
        if sc is not None:
            try:
                conv = convert_sql_to_pointer_ir_v12(gold_sql, r["question"], sc)
            except Exception:  # noqa: BLE001
                conv = None

        if conv is not None:
            _qt, _ir, comp_sql, comp_params, uses_v12 = conv
            ok_exec, matched = grade_fn(r, comp_sql, comp_params)
            if ok_exec and matched:
                b = "newly_supported_v12" if uses_v12 else "supported_v11"
            else:
                if primary_unsup is not None:
                    b = "unsupported_construct"
                    unsupported_primary[primary_unsup] += 1
                    for tg in all_tags:
                        unsupported_all_tags[tg] += 1
                else:
                    b = "converter_or_exec_unresolved"
                    if len(unresolved_samples) < 15:
                        unresolved_samples.append({"id": rid, "db_id": r["db_id"], "reason": "compiled_exec_mismatch", "gold_sql": gold_sql})
        else:
            if primary_unsup is not None:
                b = "unsupported_construct"
                unsupported_primary[primary_unsup] += 1
                for tg in all_tags:
                    unsupported_all_tags[tg] += 1
            else:
                b = "converter_or_exec_unresolved"
                if len(unresolved_samples) < 15:
                    unresolved_samples.append({"id": rid, "db_id": r["db_id"], "reason": "converter_returned_none", "gold_sql": gold_sql})

        bucket_counts[b] += 1
        bucket_by_id[rid] = b

    n = len(rows)
    cov_v11 = bucket_counts["supported_v11"]
    cov_v12 = cov_v11 + bucket_counts["newly_supported_v12"]

    # Conditional EX per bucket for every model + failure taxonomy on supported-but-missed
    model_breakdown: Dict[str, Any] = {}
    for mk in model_keys:
        pm = preds_by_model[mk]
        if not pm:
            continue
        by_b: Dict[str, Dict[str, Any]] = {}
        miss_tax = Counter()
        tot_hit = 0
        sup_hit = 0
        for b in ("supported_v11", "newly_supported_v12", "converter_or_exec_unresolved", "unsupported_construct"):
            ids_b = [rid for rid, bk in bucket_by_id.items() if bk == b]
            hits_b = sum(1 for rid in ids_b if _is_hit(pm.get(rid)))
            by_b[b] = {
                "hits": hits_b,
                "total": len(ids_b),
                "ex_pct": round(100.0 * hits_b / max(1, len(ids_b)), 2),
            }
            tot_hit += hits_b
            if b in ("supported_v11", "newly_supported_v12"):
                sup_hit += hits_b
                for rid in ids_b:
                    if not _is_hit(pm.get(rid)):
                        miss_tax[_classify_model_miss(pm.get(rid, {}), gold_by_id[rid])] += 1

        model_breakdown[mk] = {
            "overall_hits": tot_hit,
            "overall_total": n,
            "overall_ex_pct": round(100.0 * tot_hit / n, 2),
            "verified_v12_supported_hits": sup_hit,
            "verified_v12_supported_total": cov_v12,
            "conditional_ex_on_verified_v12_pct": round(100.0 * sup_hit / max(1, cov_v12), 2),
            "by_bucket": by_b,
            "supported_miss_taxonomy": dict(sorted(miss_tax.items(), key=lambda kv: -kv[1])),
        }

    # Paired v1.1 -> v1.2 win/loss contingency tables (exact wins & regressions per bucket!)
    paired_changes: Dict[str, Any] = {}
    for pair_name, k_old, k_new in v11_v12_pairs:
        p_old = preds_by_model.get(k_old, {})
        p_new = preds_by_model.get(k_new, {})
        if not p_old or not p_new:
            continue
        by_b_pair: Dict[str, Dict[str, int]] = {}
        overall_c = Counter()
        for b in ("supported_v11", "newly_supported_v12", "converter_or_exec_unresolved", "unsupported_construct"):
            c = Counter()
            for rid, bk in bucket_by_id.items():
                if bk != b:
                    continue
                h_o = _is_hit(p_old.get(rid))
                h_n = _is_hit(p_new.get(rid))
                if h_o and h_n:
                    c["both_right"] += 1
                elif (not h_o) and h_n:
                    c["v12_gained"] += 1
                elif h_o and (not h_n):
                    c["v12_lost"] += 1
                else:
                    c["both_wrong"] += 1
            c["net_delta"] = c["v12_gained"] - c["v12_lost"]
            by_b_pair[b] = dict(c)
            for k, v in c.items():
                if k != "net_delta":
                    overall_c[k] += v
        overall_c["net_delta"] = overall_c["v12_gained"] - overall_c["v12_lost"]
        paired_changes[pair_name] = {"overall": dict(overall_c), "by_bucket": by_b_pair}

    return {
        "suite": suite_name,
        "total": n,
        "verified_coverage": {
            "v11_count": cov_v11,
            "v11_pct": round(100.0 * cov_v11 / n, 2),
            "v12_newly_added_count": bucket_counts["newly_supported_v12"],
            "v12_newly_added_pct": round(100.0 * bucket_counts["newly_supported_v12"] / n, 2),
            "v12_total_count": cov_v12,
            "v12_total_pct": round(100.0 * cov_v12 / n, 2),
            "converter_or_exec_unresolved_count": bucket_counts["converter_or_exec_unresolved"],
            "converter_or_exec_unresolved_pct": round(100.0 * bucket_counts["converter_or_exec_unresolved"] / n, 2),
            "unsupported_construct_count": bucket_counts["unsupported_construct"],
            "unsupported_construct_pct": round(100.0 * bucket_counts["unsupported_construct"] / n, 2),
        },
        "unsupported_primary_taxonomy": dict(sorted(unsupported_primary.items(), key=lambda kv: -kv[1])),
        "unsupported_all_tags_taxonomy": dict(sorted(unsupported_all_tags.items(), key=lambda kv: -kv[1])),
        "models": model_breakdown,
        "paired_v11_to_v12": paired_changes,
        "unresolved_samples": unresolved_samples,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    suites = load_all_four_suites()
    catalog = SQLiteSchemaCatalog()
    spider_cache = SpiderFullGoldCache(suites["spider_db_root"])
    bird_cache = BirdGoldCache(suites["bird_db_root"])
    sp_tables = load_spider_tables(ROOT / "data/raw/spider/tables.json")

    model_keys = [
        "P3a_H9_GRPO_19M",
        "P3a_H11_v12_19M_GRPO",
        "M4_UltraBERT_150M_GRPO",
        "M4_UltraBERT_v12_150M_GRPO",
        "T5Gemma2_270M_SFT",
        "Gemma4_E2B_ZeroShot",
    ]
    pairs = [
        ("P3a_v11_to_v12", "P3a_H9_GRPO_19M", "P3a_H11_v12_19M_GRPO"),
        ("UltraBERT_v11_to_v12", "M4_UltraBERT_150M_GRPO", "M4_UltraBERT_v12_150M_GRPO"),
    ]

    print("Analyzing Spider 1.0 Dev (n=1,034) ...", flush=True)
    sp_schema_cache = {}

    def _sp_schema(r):
        did = r["db_id"]
        if did not in sp_schema_cache:
            rec = sp_tables.get(did)
            if rec and rec.schema is not None:
                sp_schema_cache[did] = (rec.schema, False)
            else:
                db_p = spider_cache.db_path(did)
                sp_schema_cache[did] = catalog.build_track_a_schema(did, db_p, r["question"], max_tables=12, max_columns=100)
        return sp_schema_cache[did]

    def _sp_grade(r, sql, params):
        return spider_cache.grade(r["db_id"], r["gold_sql"], sql, params)

    sp_report = analyze_suite("spider_dev", suites["spider_dev"], "spider_dev", _sp_schema, _sp_grade, model_keys, pairs)

    print("Analyzing BIRD Dev With-Evidence (n=1,534) ...", flush=True)
    bird_schema_cache = {}

    def _bird_schema(r):
        did = r["db_id"]
        db_p = bird_cache.db_path(did)
        key = (did, r["id"])
        if key not in bird_schema_cache:
            q_hint = r["question"] + (" " + r["evidence"] if r["evidence"] else "")
            bird_schema_cache[key] = catalog.build_track_a_schema(did, db_p, q_hint, max_tables=12, max_columns=100)
        return bird_schema_cache[key]

    def _bird_grade(r, sql, params):
        ok, hit, _ = bird_cache.grade(r["db_id"], r["gold_sql"], sql, params)
        return ok, hit

    bird_report = analyze_suite(
        "bird_dev_with_evidence",
        suites["bird_dev"],
        "bird_with_evidence",
        _bird_schema,
        _bird_grade,
        model_keys,
        pairs,
    )

    out = {
        "phase": "Phase 11 (A4 Grammar Coverage vs. Model Error Decomposition)",
        "spider_dev": sp_report,
        "bird_dev_with_evidence": bird_report,
    }
    out_path = ROOT / "data/results/a4_grammar_coverage_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    for key in ("spider_dev", "bird_dev_with_evidence"):
        rep = out[key]
        cov = rep["verified_coverage"]
        print(f"\n=== {key} (n={rep['total']}) ===", flush=True)
        print(
            f"  Verified Coverage: v1.1={cov['v11_count']} ({cov['v11_pct']}%) | "
            f"+v1.2={cov['v12_newly_added_count']} ({cov['v12_newly_added_pct']}%) -> "
            f"v1.2 Total={cov['v12_total_count']} ({cov['v12_total_pct']}%) | "
            f"Unresolved={cov['converter_or_exec_unresolved_count']} ({cov['converter_or_exec_unresolved_pct']}%) | "
            f"Unsupported={cov['unsupported_construct_count']} ({cov['unsupported_construct_pct']}%)",
            flush=True,
        )
        print(f"  Top Unsupported Constructs: {rep['unsupported_primary_taxonomy']}", flush=True)
        for mk, md in rep["models"].items():
            b = md["by_bucket"]
            print(
                f"  [{mk}] Overall={md['overall_ex_pct']}% | Cond-on-v1.2-Sup={md['conditional_ex_on_verified_v12_pct']}% | "
                f"v1.1-sup={b['supported_v11']['ex_pct']}% | +v1.2-new={b['newly_supported_v12']['ex_pct']}% | "
                f"unres={b['converter_or_exec_unresolved']['ex_pct']}% | unsup={b['unsupported_construct']['ex_pct']}%",
                flush=True,
            )
        for pn, pd in rep["paired_v11_to_v12"].items():
            print(f"  Paired [{pn}]: overall={pd['overall']} | v1.1_sup={pd['by_bucket']['supported_v11']} | v1.2_new={pd['by_bucket']['newly_supported_v12']}", flush=True)

    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
