"""
Step 1B — Batched Reverse-Generation Teacher Paraphrase Factory (H6) powered by local Inkling 2 Mini.

Groups verified training queries by `db_id` (default 5 queries per prompt, sharing 1 schema block!)
and dispatches across 4 concurrent slots on `llama-server` (`reasoning_effort="minimal"`).

Strictly touches TRAINING rows only (never dev/val/sealed test). Every generated paraphrase
must pass a 4-stage deterministic verification gate:
  (a) all gold SpanLiteral tokens still align cleanly in `tokenize_question(paraphrase)`
  (b) rewritten Pointer-IR passes `PointerIRGrammarMask(..., type_constrained=True)`
  (c) rewritten Pointer-IR compiles cleanly via `compile_ir`
  (d) compiled SQL matches gold SQL identically and bound params match (case-insensitive for TEXT)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_pilot import (
    _schema_from_dict,
    build_training_corpus,
)
from tiny_text_to_sql import (
    AbstainIR,
    PointerIRGrammarMask,
    Predicate,
    QueryIR,
    Schema,
    SpanLiteral,
    compile_ir,
    load_spider_tables,
    parse_ir,
    serialize_ir,
    tokenize_question,
)
from tiny_text_to_sql.ir import extract_span_text


SYSTEM_PROMPT = (
    "You rewrite English database questions into natural, diverse phrasings WITHOUT changing "
    "their exact SQL semantics or altering any mandatory literal values (names, numbers, dates, codes). "
    "Return ONLY valid JSON with no markdown fences."
)


def _extract_required_literals(prog: QueryIR, q_tokens: Sequence[str]) -> List[str]:
    lits: List[str] = []
    for pred in prog.predicates:
        for v in pred.values:
            if isinstance(v, SpanLiteral):
                lits.append(extract_span_text(q_tokens, v))
    if isinstance(prog.limit, SpanLiteral):
        lits.append(extract_span_text(q_tokens, prog.limit))
    return lits


def _find_span_ci(tokens: Sequence[str], needle_text: str) -> Optional[SpanLiteral]:
    needle_toks = tokenize_question(needle_text)
    if not needle_toks:
        return None
    q_low = [t.lower() for t in tokens]
    n_low = [t.lower() for t in needle_toks]
    m = len(n_low)
    for i in range(len(q_low) - m + 1):
        if q_low[i : i + m] == n_low:
            return SpanLiteral(i, i + m - 1)
    return None


def _realign_program(
    gold_prog: QueryIR,
    orig_tokens: Sequence[str],
    new_tokens: Sequence[str],
) -> Optional[QueryIR]:
    new_preds: List[Predicate] = []
    for pred in gold_prog.predicates:
        new_vals = []
        for v in pred.values:
            if isinstance(v, SpanLiteral):
                raw_text = extract_span_text(orig_tokens, v)
                aligned = _find_span_ci(new_tokens, raw_text)
                if aligned is None:
                    return None
                new_vals.append(aligned)
            else:
                new_vals.append(v)
        new_preds.append(Predicate(pred.col_index, pred.op, tuple(new_vals)))

    new_limit = gold_prog.limit
    if isinstance(gold_prog.limit, SpanLiteral):
        raw_lim = extract_span_text(orig_tokens, gold_prog.limit)
        aligned_lim = _find_span_ci(new_tokens, raw_lim)
        if aligned_lim is None:
            return None
        new_limit = aligned_lim

    return QueryIR(
        select_items=gold_prog.select_items,
        distinct=gold_prog.distinct,
        via_tables=gold_prog.via_tables,
        via_fks=gold_prog.via_fks,
        predicates=tuple(new_preds),
        order_by=gold_prog.order_by,
        limit=new_limit,
    )


def _params_equivalent(p1: Sequence[Any], p2: Sequence[Any]) -> bool:
    if len(p1) != len(p2):
        return False
    for a, b in zip(p1, p2):
        if isinstance(a, str) and isinstance(b, str):
            if a.lower() != b.lower():
                return False
        elif a != b:
            return False
    return True


def build_batch_prompt(batch_rows: Sequence[Dict[str, Any]], schema: Schema) -> str:
    schema_desc = schema.describe_indices()
    lines = [
        f"Database Schema ({schema.db_id}):",
        schema_desc,
        "",
        "For EACH numbered item below, generate 3 distinct English rewrites with the EXACT SAME meaning:",
        "- `synonym`: natural question that AVOIDS exact table/column names by using realistic human synonyms.",
        "- `conversational`: casual business/analyst question.",
        "- `terse`: short search-bar style query (4-10 words).",
        "CRITICAL: Every literal listed in `keep_verbatim` MUST appear verbatim (exact spelling/numbers/dates) in EVERY rewrite for that item.",
        "",
        "Items:",
    ]
    for idx, row in enumerate(batch_rows):
        gold_prog = parse_ir(row["pointer_ir_tokens"])
        if isinstance(gold_prog, AbstainIR):
            lines.append(
                f"{idx}. id={row['id']} | UNANSWERABLE ({row.get('abstain_reason')}) | "
                f"question={row['question']!r} | keep_verbatim=[]"
            )
        else:
            req = _extract_required_literals(gold_prog, row["question_tokens"])
            sql_str = " ".join((row.get("gold_sql") or row.get("compiled_sql") or "").split())
            lines.append(
                f"{idx}. id={row['id']} | question={row['question']!r} | "
                f"sql={sql_str!r} | keep_verbatim={req}"
            )
    lines.append("")
    lines.append(
        'Return ONLY JSON matching: {"items": [{"id": "...", "synonym": "...", "conversational": "...", "terse": "..."}, ...]}'
    )
    return "\n".join(lines)


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = "\n".join(ln for ln in s.splitlines() if not ln.strip().startswith("```")).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_llama_server(
    base_url: str,
    model_alias: str,
    user_prompt: str,
    temperature: float = 0.85,
    max_tokens: int = 1600,
    reasoning_effort: str = "minimal",
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_alias,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (body["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise ValueError("Empty content returned from llama-server.")
    return _extract_json_obj(content)


def process_batch(
    batch_rows: Sequence[Dict[str, Any]],
    schema: Schema,
    base_url: str,
    model_alias: str,
    temperature: float,
    reasoning_effort: str,
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, int]]:
    stats = {
        "requested": 0,
        "accepted": 0,
        "rejected_lit": 0,
        "rejected_compile": 0,
        "rejected_dup": 0,
        "api_err": 0,
    }
    prompt = build_batch_prompt(batch_rows, schema)
    try:
        parsed = call_llama_server(
            base_url,
            model_alias,
            prompt,
            temperature=temperature,
            max_tokens=360 * len(batch_rows) + 400,
            reasoning_effort=reasoning_effort,
        )
        items_list = parsed.get("items", [])
        if not isinstance(items_list, list):
            raise ValueError("Response JSON missing 'items' list.")
    except Exception:  # noqa: BLE001
        stats["api_err"] += len(batch_rows)
        return [], [], stats

    # Index outputs by id (fallback to positional if id matches order)
    by_id: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(items_list):
        if isinstance(item, dict):
            iid = str(item.get("id", ""))
            if iid:
                by_id[iid] = item
            elif idx < len(batch_rows):
                by_id[batch_rows[idx]["id"]] = item

    done_ids: List[str] = []
    accepted_rows: List[Dict[str, Any]] = []

    for row in batch_rows:
        item = by_id.get(row["id"])
        if item is None:
            stats["api_err"] += 1
            continue
        done_ids.append(row["id"])

        orig_q = row["question"].strip()
        orig_tokens = row["question_tokens"]
        gold_prog = parse_ir(row["pointer_ir_tokens"])
        is_abstain = isinstance(gold_prog, AbstainIR)
        gold_compiled = None if is_abstain else compile_ir(gold_prog, schema, orig_tokens)
        seen_q = {orig_q.lower()}

        for style in ("synonym", "conversational", "terse"):
            cand_q = item.get(style)
            if not isinstance(cand_q, str):
                continue
            cand_q = " ".join(cand_q.strip().split())
            stats["requested"] += 1
            if len(cand_q) < 6 or cand_q.lower() in seen_q:
                stats["rejected_dup"] += 1
                continue
            seen_q.add(cand_q.lower())

            new_tokens = tokenize_question(cand_q)
            if not new_tokens:
                stats["rejected_lit"] += 1
                continue

            if is_abstain:
                new_ir_toks = serialize_ir(gold_prog)
                new_sql = None
                new_params: List[Any] = []
            else:
                assert isinstance(gold_prog, QueryIR) and gold_compiled is not None
                realigned = _realign_program(gold_prog, orig_tokens, new_tokens)
                if realigned is None:
                    stats["rejected_lit"] += 1
                    continue
                new_ir_toks = serialize_ir(realigned)
                mask = PointerIRGrammarMask(schema, len(new_tokens), type_constrained=True)
                if not mask.validate_sequence(new_ir_toks):
                    stats["rejected_compile"] += 1
                    continue
                try:
                    new_compiled = compile_ir(realigned, schema, new_tokens)
                except Exception:  # noqa: BLE001
                    stats["rejected_compile"] += 1
                    continue
                if new_compiled.sql != gold_compiled.sql or not _params_equivalent(
                    new_compiled.params, gold_compiled.params
                ):
                    stats["rejected_compile"] += 1
                    continue
                new_sql = new_compiled.sql
                new_params = list(new_compiled.params)

            stats["accepted"] += 1
            accepted_rows.append(
                {
                    "id": f"{row['id']}__t_{style}",
                    "parent_id": row["id"],
                    "db_id": row["db_id"],
                    "source": f"teacher_{row['source']}",
                    "teacher_model": model_alias,
                    "paraphrase_style": f"teacher_{style}",
                    "abstained": is_abstain,
                    "abstain_reason": row.get("abstain_reason"),
                    "question": cand_q,
                    "question_tokens": new_tokens,
                    "pointer_ir_tokens": new_ir_toks,
                    "gold_sql": new_sql,
                    "gold_params": new_params,
                    "requires_order": bool(row.get("requires_order", False)),
                }
            )

    return done_ids, accepted_rows, stats


def _stratified_sample_by_db(rows: Sequence[Dict[str, Any]], limit: int, seed: int) -> List[Dict[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_db: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_db[r["db_id"]].append(r)
    for lst in by_db.values():
        rng.shuffle(lst)
    dbs = sorted(by_db.keys())
    rng.shuffle(dbs)
    picked: List[Dict[str, Any]] = []
    while len(picked) < limit:
        added_any = False
        for db in dbs:
            if by_db[db] and len(picked) < limit:
                picked.append(by_db[db].pop())
                added_any = True
        if not added_any:
            break
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=str, required=True, help="e.g. http://100.82.97.34:8001/v1")
    parser.add_argument("--model", type=str, default="inkling-2-mini-thinkingless")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-per-prompt", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--reasoning-effort", type=str, default="minimal")
    parser.add_argument("--spider-limit", type=int, default=0, help="0 = all 3,804 spider_train rows")
    parser.add_argument("--synth-limit", type=int, default=0, help="0 = all 1,366 synth_v2 train rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/teacher_paraphrases_v1")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    args.base_url = base_url

    models_url = args.base_url + "/v1/models"
    with urllib.request.urlopen(models_url, timeout=10) as resp:
        models_info = json.loads(resp.read().decode("utf-8"))
    print(f"Connected to {args.base_url} | models={[m.get('id') for m in models_info.get('data', [])]}")

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")
    train_rows, all_schemas = build_training_corpus(
        synth_dir, spider_slice_dir, synth_schemas, spider_schemas
    )

    sp_rows = [r for r in train_rows if r["source"] == "spider_train"]
    sy_rows = [r for r in train_rows if r["source"] == "synth_v2"]
    selected = _stratified_sample_by_db(sp_rows, args.spider_limit, args.seed) + _stratified_sample_by_db(
        sy_rows, args.synth_limit, args.seed + 1
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "paraphrases.jsonl"
    done_parents_file = args.out_dir / "done_parents.txt"

    done_parents = set()
    if done_parents_file.exists():
        done_parents = set(done_parents_file.read_text(encoding="utf-8").splitlines())

    pending = [r for r in selected if r["id"] not in done_parents]

    # Group pending rows by db_id into compact batches sharing one schema block
    by_db: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pending:
        by_db[r["db_id"]].append(r)

    batches: List[Tuple[str, List[Dict[str, Any]]]] = []
    for db_id in sorted(by_db.keys()):
        rows_db = by_db[db_id]
        for i in range(0, len(rows_db), args.batch_per_prompt):
            batches.append((db_id, rows_db[i : i + args.batch_per_prompt]))

    print(
        f"Parents: selected={len(selected)}, already_done={len(done_parents)}, pending={len(pending)} "
        f"-> {len(batches)} prompts (<= {args.batch_per_prompt}/prompt) | concurrency={args.concurrency} | effort={args.reasoning_effort}"
    )

    totals = {"requested": 0, "accepted": 0, "rejected_lit": 0, "rejected_compile": 0, "rejected_dup": 0, "api_err": 0}
    t0 = time.perf_counter()
    done_batches = 0
    done_parent_count = 0

    with (
        out_jsonl.open("a", encoding="utf-8") as f_out,
        done_parents_file.open("a", encoding="utf-8") as f_done,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        futures = [
            pool.submit(
                process_batch,
                b_rows,
                all_schemas[db_id],
                args.base_url,
                args.model,
                args.temperature,
                args.reasoning_effort,
            )
            for db_id, b_rows in batches
        ]
        for fut in as_completed(futures):
            done_ids, new_rows, st = fut.result()
            done_batches += 1
            done_parent_count += len(done_ids)
            for k in totals:
                totals[k] += st[k]
            for nr in new_rows:
                f_out.write(json.dumps(nr, sort_keys=True) + "\n")
            for pid in done_ids:
                f_done.write(pid + "\n")
            if done_batches % 5 == 0 or done_batches == len(batches):
                f_out.flush()
                f_done.flush()
                elapsed = time.perf_counter() - t0
                rate = done_parent_count / max(0.01, elapsed)
                acc_pct = 100.0 * totals["accepted"] / max(1, totals["requested"])
                print(
                    f"  [batches {done_batches:4d}/{len(batches)} | parents {done_parent_count:4d}/{len(pending)}] "
                    f"{rate:5.2f} parents/s | accepted={totals['accepted']}/{totals['requested']} ({acc_pct:5.1f}%) | "
                    f"rej_lit={totals['rejected_lit']} rej_comp={totals['rejected_compile']} api_err={totals['api_err']}"
                )

    summary = {
        "teacher_model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "concurrency": args.concurrency,
        "batch_per_prompt": args.batch_per_prompt,
        "parents_selected": len(selected),
        "parents_completed_this_run": done_parent_count,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "stats": totals,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Done! Summary written to {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
