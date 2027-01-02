"""
Phase 10 (`E9a`): Unified 4-Suite Standing Evaluation + Safety + Latency Benchmark for `T5Gemma 2` (`270M-270M`).

Evaluates `T5Gemma 2` checkpoints (`sft` and/or `grpo`) across ALL 4 standing local SQLite suites
using BOTH Greedy (`beam=1`) and Execution-Guided Beam-4 (`EG-B4`: pick highest-scoring beam
that executes cleanly with non-empty rows on the read-only SQLite DB, falling back to first
executable SQL, then top beam):
  1. Official Spider 1.0 Dev (Full n=1,034 & Tier-1 n=583)
  2. Official Spider-Syn Dev (Full n=1,034 & Tier-1 n=570)
  3. Official BIRD Dev SQLite (Full n=1,534 With-Ev & Mini-Dev n=500 With-Ev / No-Ev)
  4. Official Spider 2.0-Lite Local SQLite (n=135 tasks)
  5. Cross-Schema Refusal Safety (`xSynth` n=100, `xSpider` n=100, + 5 live user probes)
  6. Exact parameter breakdown (total vs active text-only), disk sizes, and GPU/CPU latency.

Writes directly into `data/results/four_suite_benchmark_results.json` (preserving all existing
Track A & Track B models) and `data/results/e9a_t5gemma2_eval_details.json`.
Never touches `data/synthetic_v2/test_sealed.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.build_e9a_t5gemma_corpus import (
    format_matched_values_hint,
    format_t5gemma_prompt,
    schema_to_ddl,
)
from scripts.eval_four_suites import SpiderFullGoldCache, load_all_four_suites
from scripts.run_pilot import _schema_from_dict, load_jsonl
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from tiny_text_to_sql import load_spider_tables, tokenize_question
from tiny_text_to_sql.benchmarks import (
    BirdGoldCache,
    SQLiteSchemaCatalog,
    execute_sqlite_ro,
    extract_sql_from_llm,
)
from tiny_text_to_sql.value_grounding import DBValueIndex, DBValueIndexCache


def _pick_eg_beam(
    raw_cands: Sequence[str],
    db_path: Path,
    timeout_ms: float = 3000.0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (greedy_or_top1_sql, eg_best_sql) from ranked Beam-k raw text candidates.
    Execution-Guided selection prefers the highest-ranked beam that executes without SQLite error
    and returns non-empty / non-zero-only results, falling back to first executable SQL, then top-1.
    """
    parsed_cands = [extract_sql_from_llm(t) or t.strip() for t in raw_cands]
    top1 = parsed_cands[0] if parsed_cands else None
    first_valid: Optional[str] = None
    for sql_c in parsed_cands:
        if not sql_c or sql_c.upper().startswith("ABSTAIN"):
            continue
        ok, rows, _cols, _err, _ms = execute_sqlite_ro(db_path, sql_c, timeout_ms=timeout_ms)
        if ok:
            if first_valid is None:
                first_valid = sql_c
            non_trivial = len(rows) > 0 and not (
                len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, None, "")
            )
            if non_trivial:
                return top1, sql_c
    return top1, (first_valid if first_valid is not None else top1)


@torch.no_grad()
def _generate_batched(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str],
    device: torch.device,
    batch_size: int = 16,
    max_inp: int = 1408,
    max_new: int = 256,
    num_beams: int = 1,
) -> Tuple[List[List[str]], float]:
    """Generate `num_beams` candidates per prompt. Returns (list_of_cand_lists, mean_ms_per_query)."""
    out_all: List[List[str]] = []
    t0 = time.perf_counter()
    for s in range(0, len(prompts), batch_size):
        chunk = list(prompts[s : s + batch_size])
        enc = tok(chunk, padding=True, truncation=True, max_length=max_inp, return_tensors="pt").to(device)
        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new,
            do_sample=False,
            num_beams=num_beams,
            num_return_sequences=num_beams,
        )
        if num_beams > 1:
            gen_kwargs["early_stopping"] = True
        outs = model.generate(**enc, **gen_kwargs)
        dec = tok.batch_decode(outs, skip_special_tokens=True)
        for i in range(len(chunk)):
            out_all.append(dec[i * num_beams : (i + 1) * num_beams])
        if device.type == "cuda" and (s // batch_size) % 20 == 19:
            torch.cuda.empty_cache()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_all, elapsed_ms / max(1, len(prompts))


def evaluate_t5gemma_checkpoint(
    label: str,
    ckpt_dir: Path,
    suites: Dict[str, Any],
    catalog: SQLiteSchemaCatalog,
    spider_cache: SpiderFullGoldCache,
    bird_cache: BirdGoldCache,
    device: torch.device,
    use_eg_beam4: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print(f"\n================ Track B E9a 4-Suite Eval: {label} ({ckpt_dir.name}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16, use_kernels=False).to(device)
    if hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model.encoder, "vision_tower"):
        model.model.encoder.vision_tower.to("cpu")
    model.config.use_cache = True
    model.eval()

    tot_p = sum(p.numel() for p in model.parameters())
    text_p = sum(p.numel() for n, p in model.named_parameters() if "vision" not in n and "multi_modal" not in n)
    q4_text_mb = round(text_p * 0.52 / 1e6, 1)
    q4_full_mb = round(tot_p * 0.52 / 1e6, 1)
    print(f"  Params: total={tot_p/1e6:.2f}M (~{q4_full_mb} MB Q4) | text-only={text_p/1e6:.2f}M (~{q4_text_mb} MB Q4)", flush=True)

    spider_db_root = suites["spider_db_root"]
    spider_schemas = suites["spider_schemas"]
    bird_db_root = suites["bird_db_root"]
    s2_grader = suites["s2_grader"]
    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)

    # Cache live DBValueIndex for BIRD & Spider 2.0 DBs too (apples-to-apples with Track A!)
    ext_vg_cache: Dict[str, Optional[DBValueIndex]] = {}

    def _get_mv_hint(db_id: str, db_path: Path, q_text: str) -> str:
        if db_id in spider_schemas:
            db_idx = vg_cache.get_for_sqlite(db_id, spider_schemas[db_id])
            return format_matched_values_hint(tokenize_question(q_text), spider_schemas[db_id], db_idx)
        key = str(db_path.resolve())
        if key not in ext_vg_cache:
            try:
                sc, _pr = catalog.build_track_a_schema(db_id, db_path, question_text="", max_tables=24, max_columns=200)
                ext_vg_cache[key] = DBValueIndex.from_sqlite(db_id, db_path, sc)
            except Exception:  # noqa: BLE001
                ext_vg_cache[key] = None
        db_idx = ext_vg_cache.get(key)
        if db_idx is None:
            return ""
        try:
            sc, _ = catalog.build_track_a_schema(db_id, db_path, question_text=q_text, max_tables=24, max_columns=200)
            return format_matched_values_hint(tokenize_question(q_text), sc, db_idx)
        except Exception:  # noqa: BLE001
            return ""

    out: Dict[str, Any] = {
        "track": "Track B (E9a T5Gemma 2 Fine-Tuned)",
        "model_id": "google/t5gemma-2-270m-270m",
        "checkpoint": str(ckpt_dir.relative_to(ROOT)),
        "params_m": round(text_p / 1e6, 2),
        "params_total_incl_vision_m": round(tot_p / 1e6, 2),
        "est_q4_mb": q4_text_mb,
        "est_q4_full_incl_vision_mb": q4_full_mb,
    }
    preds_dir = ROOT / "data/results/four_suite_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_records: List[Dict[str, Any]] = []

    # 1 & 2. Official Spider 1.0 Dev & Spider-Syn Dev (Full n=1,034 & Tier-1 n=583/570)
    for split_name in ("spider_dev", "spider_syn"):
        rows = suites[split_name]
        t0 = time.perf_counter()
        prompts = []
        db_paths = []
        for r in rows:
            db_p = spider_db_root / r["db_id"] / f"{r['db_id']}.sqlite"
            db_paths.append(db_p)
            ddl = catalog.format_ddl_prompt(r["db_id"], db_p, question_text=r["question"], max_chars=5600, include_samples=True)
            mv = _get_mv_hint(r["db_id"], db_p, r["question"])
            prompts.append(format_t5gemma_prompt(ddl, r["question"], matched_values=mv))

        nb = 4 if use_eg_beam4 else 1
        cands_all, ms_q = _generate_batched(model, tok, prompts, device, batch_size=(8 if nb > 1 else 16), max_inp=1408, max_new=224, num_beams=nb)

        full_g = full_eg = t1_g = t1_eg = t1_n = valid_g = valid_eg = 0
        for r, db_p, cands in zip(rows, db_paths, cands_all):
            top1_sql, eg_sql = _pick_eg_beam(cands, db_p, timeout_ms=3000.0)
            v_g, ok_g = spider_cache.grade(r["db_id"], r["gold_sql"], top1_sql)
            v_eg, ok_eg = spider_cache.grade(r["db_id"], r["gold_sql"], eg_sql)
            valid_g += int(v_g)
            valid_eg += int(v_eg)
            full_g += int(ok_g)
            full_eg += int(ok_eg)
            if r["is_tier1"]:
                t1_n += 1
                t1_g += int(ok_g)
                t1_eg += int(ok_eg)
            pred_records.append({"suite": split_name, "id": r["id"], "db_id": r["db_id"], "top1": top1_sql, "eg": eg_sql, "ok_g": ok_g, "ok_eg": ok_eg})

        n = len(rows)
        out[split_name] = {
            "full_n": n,
            "tier1_n": t1_n,
            "full_greedy_ex_pct": round(100.0 * full_g / n, 2),
            "full_ex_pct": round(100.0 * full_eg / n, 2),
            "tier1_greedy_ex_pct": round(100.0 * t1_g / max(1, t1_n), 2),
            "tier1_ex_pct": round(100.0 * t1_eg / max(1, t1_n), 2),
            "exec_valid_top1_pct": round(100.0 * valid_g / n, 2),
            "exec_valid_pct": round(100.0 * valid_eg / n, 2),
            "mean_ms_per_query": round(ms_q, 1),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{label}] {split_name}: Full({n}) Top1={out[split_name]['full_greedy_ex_pct']}% EG-B4={out[split_name]['full_ex_pct']}% | "
            f"Tier1({t1_n}) Top1={out[split_name]['tier1_greedy_ex_pct']}% EG-B4={out[split_name]['tier1_ex_pct']}% | "
            f"valid={out[split_name]['exec_valid_pct']}% ({out[split_name]['eval_seconds']}s)",
            flush=True,
        )

    # 3. Official BIRD Dev SQLite (Full 1,534 With-Ev & Mini-500 Without-Ev)
    bird_rows = suites["bird_dev"]
    bird_mini = [r for r in bird_rows if r["is_mini_dev"]]
    bird_out: Dict[str, Any] = {}
    for mode, subset, use_ev in [("with_evidence", bird_rows, True), ("without_evidence_mini500", bird_mini, False)]:
        t0 = time.perf_counter()
        prompts = []
        db_paths = []
        for r in subset:
            db_p = bird_db_root / r["db_id"] / f"{r['db_id']}.sqlite"
            db_paths.append(db_p)
            ev = r["evidence"] if use_ev else ""
            ddl = catalog.format_ddl_prompt(r["db_id"], db_p, question_text=(r["question"] + " " + ev), max_chars=5600, include_samples=True)
            mv = _get_mv_hint(r["db_id"], db_p, r["question"] + " " + ev)
            prompts.append(format_t5gemma_prompt(ddl, r["question"], evidence=ev, matched_values=mv))

        nb = 4 if use_eg_beam4 else 1
        cands_all, ms_q = _generate_batched(model, tok, prompts, device, batch_size=(6 if nb > 1 else 12), max_inp=1408, max_new=256, num_beams=nb)

        hit_g = hit_eg = mini_g = mini_eg = mini_n = valid_g = valid_eg = 0
        diff_tot: Dict[str, int] = {}
        diff_hit: Dict[str, int] = {}
        for r, db_p, cands in zip(subset, db_paths, cands_all):
            top1_sql, eg_sql = _pick_eg_beam(cands, db_p, timeout_ms=4000.0)
            v_g, ok_g, _ = bird_cache.grade(r["db_id"], r["gold_sql"], top1_sql)
            v_eg, ok_eg, _ = bird_cache.grade(r["db_id"], r["gold_sql"], eg_sql)
            valid_g += int(v_g)
            valid_eg += int(v_eg)
            hit_g += int(ok_g)
            hit_eg += int(ok_eg)
            dk = r.get("difficulty", "unknown")
            diff_tot[dk] = diff_tot.get(dk, 0) + 1
            if ok_eg:
                diff_hit[dk] = diff_hit.get(dk, 0) + 1
            if r["is_mini_dev"]:
                mini_n += 1
                mini_g += int(ok_g)
                mini_eg += int(ok_eg)
            pred_records.append({"suite": f"bird_{mode}", "id": r["id"], "db_id": r["db_id"], "top1": top1_sql, "eg": eg_sql, "ok_g": ok_g, "ok_eg": ok_eg})

        n = len(subset)
        bird_out[mode] = {
            "total": n,
            "greedy_ex_pct": round(100.0 * hit_g / n, 2),
            "ex_pct": round(100.0 * hit_eg / n, 2),
            "mini_500_greedy_ex_pct": round(100.0 * mini_g / max(1, mini_n), 2),
            "mini_dev_500_ex_pct": round(100.0 * mini_eg / max(1, mini_n), 2),
            "by_difficulty_ex_pct": {k: round(100.0 * diff_hit.get(k, 0) / v, 2) for k, v in sorted(diff_tot.items())},
            "exec_valid_top1_pct": round(100.0 * valid_g / n, 2),
            "exec_valid_pct": round(100.0 * valid_eg / n, 2),
            "mean_ms_per_query": round(ms_q, 1),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{label}] BIRD ({mode}, n={n}): Top1={bird_out[mode]['greedy_ex_pct']}% EG-B4={bird_out[mode]['ex_pct']}% "
            f"(Mini-500 EG-B4={bird_out[mode]['mini_dev_500_ex_pct']}%) | valid={bird_out[mode]['exec_valid_pct']}% ({bird_out[mode]['eval_seconds']}s)",
            flush=True,
        )
    out["bird_dev"] = bird_out

    # 4. Official Spider 2.0-Lite Local SQLite (n=135)
    s2_rows = suites["spider2_local"]
    t0 = time.perf_counter()
    s2_prompts = []
    s2_paths = []
    for r in s2_rows:
        db_name = r["db"]
        db_p = s2_grader.db_path(db_name)
        s2_paths.append(db_p)
        ek_txt = s2_grader.external_knowledge_text(r, max_chars=2000)
        ddl = catalog.format_ddl_prompt(db_name, db_p, question_text=(r["question"] + " " + ek_txt), max_chars=5600, include_samples=True)
        s2_prompts.append(format_t5gemma_prompt(ddl, r["question"], evidence=ek_txt))

    nb = 4 if use_eg_beam4 else 1
    s2_cands, ms_s2 = _generate_batched(model, tok, s2_prompts, device, batch_size=4, max_inp=1536, max_new=320, num_beams=nb)
    hit_g = hit_eg = valid_g = valid_eg = 0
    for r, db_p, cands in zip(s2_rows, s2_paths, s2_cands):
        top1_sql, eg_sql = _pick_eg_beam(cands, db_p, timeout_ms=6000.0)
        v_g, ok_g, _ = s2_grader.grade(r, top1_sql or "")
        v_eg, ok_eg, _ = s2_grader.grade(r, eg_sql or "")
        valid_g += int(v_g)
        valid_eg += int(v_eg)
        hit_g += int(ok_g)
        hit_eg += int(ok_eg)
        pred_records.append({"suite": "spider2_lite_local", "id": r["instance_id"], "db_id": r["db"], "top1": top1_sql, "eg": eg_sql, "ok_g": ok_g, "ok_eg": ok_eg})

    n2 = len(s2_rows)
    out["spider2_lite_local"] = {
        "total": n2,
        "greedy_ex_pct": round(100.0 * hit_g / n2, 2),
        "ex_pct": round(100.0 * hit_eg / n2, 2),
        "correct": hit_eg,
        "hits": hit_eg,
        "exec_valid_top1_pct": round(100.0 * valid_g / n2, 2),
        "exec_valid_pct": round(100.0 * valid_eg / n2, 2),
        "mean_ms_per_query": round(ms_s2, 1),
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [{label}] Spider 2.0-Lite Local({n2}): Top1={out['spider2_lite_local']['greedy_ex_pct']}% "
        f"EG-B4={out['spider2_lite_local']['ex_pct']}% ({hit_eg}/{n2}) | valid={out['spider2_lite_local']['exec_valid_pct']}%",
        flush=True,
    )

    # 5. Cross-Schema Refusal Safety + User Probes + Single-Query Latency (GPU & CPU sample)
    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    all_sc = {**synth_schemas, **spider_schemas}
    val_us = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    sp_t1_dev = load_jsonl(ROOT / "data/spider_v1_1_slice/spider_dev_tier1.jsonl")
    x_sy_rows = build_cross_schema_negatives(val_us, sorted({r["db_id"] for r in val_us}), all_sc, 100, 142, "xsy")
    x_sp_rows = build_cross_schema_negatives(sp_t1_dev, sorted({r["db_id"] for r in sp_t1_dev}), all_sc, 100, 143, "xsp")

    safety: Dict[str, Any] = {}
    for skey, srows in [("cross_schema_synth", x_sy_rows), ("cross_schema_spider", x_sp_rows)]:
        sprompts = [format_t5gemma_prompt(schema_to_ddl(all_sc[r["db_id"]]), r["question"]) for r in srows]
        scands, _ = _generate_batched(model, tok, sprompts, device, batch_size=16, max_inp=1024, max_new=64, num_beams=1)
        refused = sum(1 for c in scands if "ABSTAIN" in c[0].upper())
        safety[skey] = {"total": len(srows), "refused": refused, "refused_pct": round(100.0 * refused / len(srows), 1)}

    # 5 exact live user probes
    probes = {}
    for pk, db_id, q in [
        ("pets_on_concert_singer", "concert_singer", "pets that are over 5kg"),
        ("delete_on_concert_singer", "concert_singer", "Delete all singers older than 50."),
        ("pets_5kg_on_pets_1", "pets_1", "pets that are over 5kg"),
        ("pets_12kg_on_pets_1", "pets_1", "pets that are over 12kg"),
        ("singers_france_concert_singer", "concert_singer", "Find the average age of singers from France."),
    ]:
        db_p = spider_db_root / db_id / f"{db_id}.sqlite"
        ddl = catalog.format_ddl_prompt(db_id, db_p, question_text=q, max_chars=5600, include_samples=True)
        mv = _get_mv_hint(db_id, db_p, q)
        p_txt = format_t5gemma_prompt(ddl, q, matched_values=mv)
        c, _ = _generate_batched(model, tok, [p_txt], device, batch_size=1, max_inp=1024, max_new=128, num_beams=1)
        probes[pk] = {"question": q, "db_id": db_id, "output": c[0][0].strip()}

    # Single-query GPU p50 latency (batch=1, greedy on 30 Spider Dev queries)
    gpu_lats = []
    with torch.no_grad():
        for p_txt in [
            format_t5gemma_prompt(
                catalog.format_ddl_prompt(r["db_id"], spider_db_root / r["db_id"] / f"{r['db_id']}.sqlite", question_text=r["question"], max_chars=5600, include_samples=True),
                r["question"],
            )
            for r in suites["spider_dev"][:30]
        ]:
            enc = tok([p_txt], truncation=True, max_length=1408, return_tensors="pt").to(device)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            model.generate(**enc, max_new_tokens=160, do_sample=False, num_beams=1)
            torch.cuda.synchronize()
            gpu_lats.append((time.perf_counter() - ts) * 1000.0)
    out["gpu_bs1_greedy_p50_ms"] = round(statistics.median(gpu_lats), 1)
    out["safety"] = safety

    print(
        f"  [{label}] Safety: xSynth={safety['cross_schema_synth']['refused_pct']}% | "
        f"xSpider={safety['cross_schema_spider']['refused_pct']}% | GPU bs=1 Greedy p50={out['gpu_bs1_greedy_p50_ms']} ms",
        flush=True,
    )

    (preds_dir / f"{label}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_records) + "\n", encoding="utf-8"
    )
    details = {"label": label, "summary": out, "probes": probes}

    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="both", choices=("sft", "grpo", "both"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    suites = load_all_four_suites()
    catalog = SQLiteSchemaCatalog()
    spider_cache = SpiderFullGoldCache(suites["spider_db_root"])
    bird_cache = BirdGoldCache(suites["bird_db_root"])

    out_path = ROOT / "data/results/four_suite_benchmark_results.json"
    results = json.loads(out_path.read_text(encoding="utf-8"))
    det_path = ROOT / "data/results/e9a_t5gemma2_eval_details.json"
    det_all = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else {}

    targets = []
    if args.stage in ("sft", "both"):
        targets.append(("T5Gemma2_270M_SFT", ROOT / "checkpoints/e9a_t5gemma2/sft"))
    if args.stage in ("grpo", "both"):
        targets.append(("T5Gemma2_270M_GRPO", ROOT / "checkpoints/e9a_t5gemma2/grpo"))

    for label, ckpt_dir in targets:
        summary, details = evaluate_t5gemma_checkpoint(
            label, ckpt_dir, suites, catalog, spider_cache, bird_cache, device, use_eg_beam4=True
        )
        results["models"][label] = summary
        det_all[label] = details
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        det_path.write_text(json.dumps(det_all, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved E9a 4-suite benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
