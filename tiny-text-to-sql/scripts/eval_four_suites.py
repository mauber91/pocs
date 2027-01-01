"""
Unified 4-Suite Standing Evaluation Runner (`tiny-text-to-sql`):
  1. Official Spider 1.0 Dev (Full n=1,034 & Tier-1 n=583, 20 local .sqlite DBs)
  2. Official Spider-Syn Dev (Full n=1,034 & Tier-1 n=570, 20 local .sqlite DBs)
  3. Official BIRD Dev SQLite (Full n=1,534 & Mini-Dev n=500, 11 local .sqlite DBs;
     both with `evidence` and without `evidence` on Mini-Dev 500)
  4. Official Spider 2.0-Lite Local SQLite (n=135 tasks, 30 local .sqlite DBs)

Supports:
  - `--track-a`: Track A Neuro-Symbolic Pointer-IR champions
      (`P3a_H9_GRPO_19M` 21.4 MB & `M4_UltraBERT_150M_GRPO` 103.5 MB W4A32+Emb4)
  - `--track-b`: Track B Modern 2026 Ungated Zero-Shot Causal Baselines (`E9b`)
      (`Qwen/Qwen3.5-0.8B`, `LiquidAI/LFM2.5-1.2B-Instruct`,
       `Qwen/Qwen3.5-2B`, `google/gemma-4-E2B-it`)

Never touches `data/synthetic_v2/test_sealed.jsonl` and never trains on any dev/eval set.
Saves incrementally to `data/results/four_suite_benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_spider_exec import compare_spider_results, execute_spider_readonly, sql_requires_order
from scripts.run_pilot import load_jsonl
from tiny_text_to_sql import Schema, compile_ir, load_spider_tables, parse_ir
from tiny_text_to_sql.ir import tokenize_question
from tiny_text_to_sql.benchmarks import (
    BirdGoldCache,
    SQLiteSchemaCatalog,
    Spider2LiteGrader,
    execute_sqlite_ro,
    extract_sql_from_llm,
)
from tiny_text_to_sql.learned_reranker import (
    extract_candidate_features,
    pick_with_mbr_ne,
)
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndex


def _safe_qtoks(text: str, cap: Optional[int] = None) -> List[str]:
    toks = tokenize_question(text or "")
    if cap is not None:
        toks = toks[:cap]
    return toks if toks else ["select"]


class SpiderFullGoldCache:
    """Caches raw SQLite execution results for all 1,034 Spider 1.0 Dev / Spider-Syn Dev queries."""

    def __init__(self, db_root: Path) -> None:
        self.db_root = db_root
        self._cache: Dict[Tuple[str, str], Tuple[bool, Tuple[Tuple[Any, ...], ...]]] = {}

    def db_path(self, db_id: str) -> Path:
        return self.db_root / db_id / f"{db_id}.sqlite"

    def grade(self, db_id: str, gold_sql: str, pred_sql: Optional[str], params: Sequence[Any] = ()) -> Tuple[bool, bool]:
        if not pred_sql:
            return False, False
        db_p = self.db_path(db_id)
        p_res = execute_spider_readonly(db_p, pred_sql, params, timeout_ms=5000.0)
        if not p_res.ok or p_res.truncated:
            return False, False
        key = (db_id, gold_sql)
        if key not in self._cache:
            g_res = execute_spider_readonly(db_p, gold_sql, timeout_ms=10000.0)
            self._cache[key] = (g_res.ok and not g_res.truncated, g_res.rows)
        g_ok, g_rows = self._cache[key]
        if not g_ok:
            return True, False
        req_ord = sql_requires_order(gold_sql)
        matched = compare_spider_results(g_rows, p_res.rows, require_order=req_ord)[0]
        return True, bool(matched)


# ---------------------------------------------------------------------------
# Dataset Loading (All 4 Standing Suites)
# ---------------------------------------------------------------------------

def load_all_four_suites() -> Dict[str, Any]:
    spider_raw = ROOT / "data/raw/spider"
    spider_slice = ROOT / "data/spider_v1_1_slice"
    bird_root = ROOT / "data/raw/external/bird_dev"
    s2_root = ROOT / "data/raw/external/spider2/spider2-lite"

    # 1. Spider 1.0 Dev (full 1,034 + Tier-1 IDs 583)
    dev_raw = json.loads((spider_raw / "dev.json").read_text(encoding="utf-8"))
    t1_dev_ids = {r["id"] for r in load_jsonl(spider_slice / "spider_dev_tier1.jsonl")}
    spider_dev = [
        {
            "id": f"spider_{i}",
            "db_id": r["db_id"],
            "question": r["question"],
            "question_tokens": _safe_qtoks(r["question"]),
            "gold_sql": r["query"],
            "is_tier1": (f"spider_{i}" in t1_dev_ids),
        }
        for i, r in enumerate(dev_raw)
    ]

    # 2. Spider-Syn Dev (full 1,034 + Tier-1 IDs 570)
    syn_raw = json.loads((spider_raw / "dev_syn.json").read_text(encoding="utf-8"))
    t1_syn_ids = {r["id"] for r in load_jsonl(spider_slice / "spider_syn_dev_tier1.jsonl")}
    spider_syn = [
        {
            "id": f"spider_{i}",
            "db_id": r["db_id"],
            "question": r["SpiderSynQuestion"],
            "question_tokens": _safe_qtoks(r["SpiderSynQuestion"]),
            "gold_sql": r["query"],
            "is_tier1": (f"spider_{i}" in t1_syn_ids),
        }
        for i, r in enumerate(syn_raw)
    ]

    # 3. BIRD Dev SQLite (full 1,534 + Mini-Dev 500 IDs)
    bird_dev_raw = json.loads((bird_root / "dev_20251106.json").read_text(encoding="utf-8"))
    bird_mini_raw = load_jsonl(bird_root / "mini_dev_sqlite.jsonl")
    mini_qids = {int(r["question_id"]) for r in bird_mini_raw}
    bird_dev = [
        {
            "id": f"bird_{r['question_id']}",
            "question_id": int(r["question_id"]),
            "db_id": r["db_id"],
            "question": r["question"],
            "evidence": (r.get("evidence") or "").strip(),
            "gold_sql": r["SQL"],
            "difficulty": r.get("difficulty", "unknown"),
            "is_mini_dev": (int(r["question_id"]) in mini_qids),
        }
        for r in bird_dev_raw
    ]

    # 4. Spider 2.0-Lite Local SQLite (135 tasks)
    s2_grader = Spider2LiteGrader(s2_root)
    spider2_local = s2_grader.load_local_tasks()

    spider_records = load_spider_tables(spider_raw / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}

    return {
        "spider_dev": spider_dev,
        "spider_syn": spider_syn,
        "bird_dev": bird_dev,
        "spider2_local": spider2_local,
        "spider_db_root": spider_raw / "database",
        "spider_schemas": spider_schemas,
        "bird_db_root": bird_root / "dev_20240627/dev_databases",
        "s2_grader": s2_grader,
    }


# ---------------------------------------------------------------------------
# Track A Evaluation (Pointer-IR Neuro-Symbolic Models)
# ---------------------------------------------------------------------------

def _decode_track_a_one(
    model: PointerIRModel,
    tok: HFWordPieceWrapper,
    schema: Schema,
    q_tokens: List[str],
    db_path: Path,
    db_index: Optional[DBValueIndex],
    device: torch.device,
    use_mbr: bool,
) -> Tuple[Optional[str], Tuple[Any, ...], Optional[str], Tuple[Any, ...], float, bool]:
    """
    Returns (greedy_sql, greedy_params, best_b8_sql, best_b8_params, latency_ms_greedy, had_cell_hit).
    """
    vg = db_index.match_question(q_tokens, schema) if db_index is not None else None
    had_cell_hit = bool(vg is not None and vg.col_matched_values)
    enc = encode_example(q_tokens, schema, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)

    t0 = time.perf_counter()
    g_beams, _ = model.decode_beam(enc, schema, len(q_tokens), device, beam_size=1, type_constrained=True, abstain_threshold=1.01)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    g_sql, g_params = None, ()
    if g_beams:
        try:
            c = compile_ir(parse_ir(g_beams[0][0]), schema, q_tokens)
            if not c.abstained and c.sql:
                g_sql, g_params = c.sql, tuple(c.params)
        except Exception:  # noqa: BLE001
            pass

    b8_beams, _ = model.decode_beam(enc, schema, len(q_tokens), device, beam_size=8, type_constrained=True, abstain_threshold=1.01)
    b8_sql, b8_params = g_sql, g_params
    if b8_beams:
        if use_mbr:
            def _qexec(sql: str, params, p=db_path):
                ok, rows, _cols, _err, _ms = execute_sqlite_ro(p, sql, params, timeout_ms=2000.0)
                return ok, rows

            cands = extract_candidate_features(
                b8_beams, schema, q_tokens,
                exec_fn=_qexec,
                db_index=db_index, value_grounding=vg, enable_value_snapping=True,
            )
            pick = pick_with_mbr_ne(cands)
            if pick is not None and pick.sql:
                b8_sql, b8_params = pick.sql, tuple(pick.params)
        else:
            # Compile-Verified Beam-8 Top-1 (best decoder for UltraBERT-150M)
            for btoks, _sc in b8_beams:
                try:
                    c = compile_ir(parse_ir(btoks), schema, q_tokens)
                    if not c.abstained and c.sql:
                        b8_sql, b8_params = c.sql, tuple(c.params)
                        break
                except Exception:  # noqa: BLE001
                    continue
    return g_sql, g_params, b8_sql, b8_params, lat_ms, had_cell_hit


def evaluate_track_a_model(
    label: str,
    ckpt_path: Path,
    use_mbr: bool,
    bundle_mb: float,
    suites: Dict[str, Any],
    catalog: SQLiteSchemaCatalog,
    spider_cache: SpiderFullGoldCache,
    bird_cache: BirdGoldCache,
    device: torch.device,
) -> Dict[str, Any]:
    print(f"\n================ Track A 4-Suite Eval: {label} ================", flush=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    assert cfg.pretrained_name is not None
    tok = HFWordPieceWrapper(cfg.pretrained_name)
    model = PointerIRModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    total_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    # Local value-index cache keyed by (db_path, tuple of (table, cols))
    vg_memo: Dict[Any, DBValueIndex] = {}

    def get_vg_idx(db_id: str, db_path: Path, sc: Schema) -> Optional[DBValueIndex]:
        key = (str(db_path), tuple((t.name, tuple(c.name for c in t.columns)) for t in sc.tables))
        if key not in vg_memo:
            try:
                vg_memo[key] = DBValueIndex.from_sqlite(db_id, db_path, sc)
            except Exception:  # noqa: BLE001
                return None
        return vg_memo[key]

    out: Dict[str, Any] = {
        "track": "Track_A_PointerIR",
        "checkpoint": str(ckpt_path),
        "total_params_m": total_params_m,
        "quantized_cpu_bundle_mb": bundle_mb,
        "best_decoder": "MBR+NE" if use_mbr else "CompileVerified_Beam8",
        "value_grounding_active": True,
    }

    # --- Suites 1 & 2: Spider 1.0 Dev & Spider-Syn Dev (Full 1,034 + Tier-1) ---
    for sname in ("spider_dev", "spider_syn"):
        rows = suites[sname]
        t0 = time.perf_counter()
        g_ok = g_hit = b_ok = b_hit = t1_n = t1_g = t1_b = vg_hits = 0
        lats = []
        for r in rows:
            db_id = r["db_id"]
            db_p = spider_cache.db_path(db_id)
            sc = suites["spider_schemas"].get(db_id)
            if sc is None:
                sc, _ = catalog.build_track_a_schema(db_id, db_p, r["question"])
            db_idx = get_vg_idx(db_id, db_p, sc)
            gsql, gpar, bsql, bpar, lms, had_hit = _decode_track_a_one(model, tok, sc, r["question_tokens"], db_p, db_idx, device, use_mbr)
            if had_hit:
                vg_hits += 1
            lats.append(lms)
            ok1, h1 = spider_cache.grade(db_id, r["gold_sql"], gsql, gpar)
            ok2, h2 = spider_cache.grade(db_id, r["gold_sql"], bsql, bpar)
            if ok1: g_ok += 1
            if h1: g_hit += 1
            if ok2: b_ok += 1
            if h2: b_hit += 1
            if r["is_tier1"]:
                t1_n += 1
                if h1: t1_g += 1
                if h2: t1_b += 1
        n = len(rows)
        out[sname] = {
            "total": n,
            "tier1_total": t1_n,
            "full_greedy_ex_pct": round(100.0 * g_hit / n, 2),
            "full_best_ex_pct": round(100.0 * b_hit / n, 2),
            "tier1_greedy_ex_pct": round(100.0 * t1_g / max(1, t1_n), 2),
            "tier1_best_ex_pct": round(100.0 * t1_b / max(1, t1_n), 2),
            "exec_valid_pct": round(100.0 * b_ok / n, 2),
            "vg_cell_hit_pct": round(100.0 * vg_hits / n, 2),
            "gpu_greedy_p50_ms": round(statistics.median(lats), 2),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{label}] {sname}: Full(1034) Gr={out[sname]['full_greedy_ex_pct']}% Best={out[sname]['full_best_ex_pct']}% | Tier1({t1_n}) Gr={out[sname]['tier1_greedy_ex_pct']}% Best={out[sname]['tier1_best_ex_pct']}% | valid={out[sname]['exec_valid_pct']}% | vg_hit={out[sname]['vg_cell_hit_pct']}%", flush=True)

    # --- Suite 3: BIRD Dev SQLite (Full 1,534 + Mini-Dev 500, WITH & WITHOUT evidence) ---
    bird_res = {}
    for ev_mode in ("without_evidence", "with_evidence"):
        rows = suites["bird_dev"]
        t0 = time.perf_counter()
        g_hit = b_hit = b_ok = pruned_n = mini_n = mini_g = mini_b = vg_hits = 0
        diff_tot: Dict[str, int] = {}
        diff_hit: Dict[str, int] = {}
        lats = []
        for r in rows:
            db_id = r["db_id"]
            db_p = bird_cache.db_path(db_id)
            q_text = r["question"] if (ev_mode == "without_evidence" or not r["evidence"]) else (r["question"] + " " + r["evidence"])
            q_toks = _safe_qtoks(q_text, cap=96)
            sc, was_pruned = catalog.build_track_a_schema(db_id, db_p, q_text)
            if was_pruned:
                pruned_n += 1
            db_idx = get_vg_idx(db_id, db_p, sc)
            gsql, gpar, bsql, bpar, lms, had_hit = _decode_track_a_one(model, tok, sc, q_toks, db_p, db_idx, device, use_mbr)
            if had_hit:
                vg_hits += 1
            lats.append(lms)
            _ok1, h1, _e1 = bird_cache.grade(db_id, r["gold_sql"], gsql, gpar)
            ok2, h2, _e2 = bird_cache.grade(db_id, r["gold_sql"], bsql, bpar)
            if h1: g_hit += 1
            if ok2: b_ok += 1
            if h2: b_hit += 1
            d_k = r["difficulty"]
            diff_tot[d_k] = diff_tot.get(d_k, 0) + 1
            if h2:
                diff_hit[d_k] = diff_hit.get(d_k, 0) + 1
            if r["is_mini_dev"]:
                mini_n += 1
                if h1: mini_g += 1
                if h2: mini_b += 1
        n = len(rows)
        bird_res[ev_mode] = {
            "total": n,
            "mini_dev_total": mini_n,
            "full_1534_greedy_ex_pct": round(100.0 * g_hit / n, 2),
            "full_1534_best_ex_pct": round(100.0 * b_hit / n, 2),
            "mini_dev_500_greedy_ex_pct": round(100.0 * mini_g / max(1, mini_n), 2),
            "mini_dev_500_best_ex_pct": round(100.0 * mini_b / max(1, mini_n), 2),
            "by_difficulty_best_ex_pct": {k: round(100.0 * diff_hit.get(k, 0) / v, 2) for k, v in sorted(diff_tot.items())},
            "exec_valid_pct": round(100.0 * b_ok / n, 2),
            "vg_cell_hit_pct": round(100.0 * vg_hits / n, 2),
            "schema_pruned_pct": round(100.0 * pruned_n / n, 2),
            "gpu_greedy_p50_ms": round(statistics.median(lats), 2),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{label}] BIRD Dev ({ev_mode}): Full(1534) Gr={bird_res[ev_mode]['full_1534_greedy_ex_pct']}% Best={bird_res[ev_mode]['full_1534_best_ex_pct']}% | Mini(500) Best={bird_res[ev_mode]['mini_dev_500_best_ex_pct']}% | valid={bird_res[ev_mode]['exec_valid_pct']}% | vg_hit={bird_res[ev_mode]['vg_cell_hit_pct']}% | pruned={bird_res[ev_mode]['schema_pruned_pct']}%", flush=True)
    out["bird_dev"] = bird_res

    # --- Suite 4: Spider 2.0-Lite Local SQLite (n=135) ---
    s2g: Spider2LiteGrader = suites["s2_grader"]
    s2_tasks = suites["spider2_local"]
    t0 = time.perf_counter()
    g_hit = b_hit = b_ok = pruned_n = vg_hits = 0
    lats = []
    for t in s2_tasks:
        db_id = t["db"]
        db_p = s2g.db_path(db_id)
        q_text = t["question"]
        q_toks = _safe_qtoks(q_text, cap=96)
        sc, was_pruned = catalog.build_track_a_schema(db_id, db_p, q_text)
        if was_pruned:
            pruned_n += 1
        db_idx = get_vg_idx(db_id, db_p, sc)
        gsql, gpar, bsql, bpar, lms, had_hit = _decode_track_a_one(model, tok, sc, q_toks, db_p, db_idx, device, use_mbr)
        if had_hit:
            vg_hits += 1
        lats.append(lms)
        _ok1, h1, _e1 = s2g.grade(t, gsql, gpar)
        ok2, h2, _e2 = s2g.grade(t, bsql, bpar)
        if h1: g_hit += 1
        if ok2: b_ok += 1
        if h2: b_hit += 1
    n2 = len(s2_tasks)
    out["spider2_lite_local"] = {
        "total": n2,
        "greedy_correct": g_hit,
        "best_correct": b_hit,
        "greedy_ex_pct": round(100.0 * g_hit / n2, 2),
        "best_ex_pct": round(100.0 * b_hit / n2, 2),
        "exec_valid_pct": round(100.0 * b_ok / n2, 2),
        "vg_cell_hit_pct": round(100.0 * vg_hits / n2, 2),
        "schema_pruned_pct": round(100.0 * pruned_n / n2, 2),
        "gpu_greedy_p50_ms": round(statistics.median(lats), 2),
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"  [{label}] Spider 2.0-Lite Local(135): Gr={out['spider2_lite_local']['greedy_ex_pct']}% ({g_hit}/135) | Best={out['spider2_lite_local']['best_ex_pct']}% ({b_hit}/135) | valid={out['spider2_lite_local']['exec_valid_pct']}% | vg_hit={out['spider2_lite_local']['vg_cell_hit_pct']}% | pruned={out['spider2_lite_local']['schema_pruned_pct']}%", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Track B Evaluation (`E9b` — Modern 2026 Ungated Zero-Shot Causal Baselines)
# ---------------------------------------------------------------------------

TRACK_B_SPECS: List[Dict[str, Any]] = [
    {"key": "Qwen3.5_0.8B_ZeroShot", "repo": "Qwen/Qwen3.5-0.8B", "loader": "vlm", "batch_size": 8, "long_batch_size": 4},
    {"key": "LFM2.5_1.2B_ZeroShot", "repo": "LiquidAI/LFM2.5-1.2B-Instruct", "loader": "causal", "batch_size": 8, "long_batch_size": 4},
    {"key": "Qwen3.5_2B_ZeroShot", "repo": "Qwen/Qwen3.5-2B", "loader": "vlm", "batch_size": 6, "long_batch_size": 2},
    {"key": "Gemma4_E2B_ZeroShot", "repo": "google/gemma-4-E2B-it", "loader": "vlm", "batch_size": 4, "long_batch_size": 2},
]

SYSTEM_PROMPT_SQL = (
    "You are an expert SQLite query generator. Given a SQLite database schema, optional domain "
    "evidence/documentation, and a user question, output ONLY a single valid read-only SQLite SQL "
    "query inside a ```sql ... ``` code block. Do not add explanations."
)


def _format_chat_prompt(tokenizer, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_SQL},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # noqa: BLE001
            # Fallback if model chat template dislikes system role
            messages2 = [{"role": "user", "content": SYSTEM_PROMPT_SQL + "\n\n" + user_msg}]
            return tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001
        messages2 = [{"role": "user", "content": SYSTEM_PROMPT_SQL + "\n\n" + user_msg}]
        try:
            return tokenizer.apply_chat_template(
                messages2, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except Exception:  # noqa: BLE001
            return tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)


def _generate_batch_sql(
    model,
    tokenizer,
    prompts: List[str],
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
    max_input_tokens: int = 2048,
) -> Tuple[List[str], List[float]]:
    n = len(prompts)
    order = sorted(range(n), key=lambda idx: len(prompts[idx]))
    sqls: List[str] = [""] * n
    per_item_ms: List[float] = [0.0] * n
    for i in range(0, n, batch_size):
        idxs = order[i : i + batch_size]
        chunk = [prompts[idx] for idx in idxs]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        )
        inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        in_len = inp["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        amort_ms = dt_ms / max(1, len(chunk))
        for j, orig_idx in enumerate(idxs):
            gen = out_ids[j, in_len:]
            txt = tokenizer.decode(gen, skip_special_tokens=True)
            sqls[orig_idx] = extract_sql_from_llm(txt)
            per_item_ms[orig_idx] = amort_ms
        del inp, out_ids, enc
        if device.type == "cuda" and (i // batch_size) % 16 == 15:
            torch.cuda.empty_cache()
    return sqls, per_item_ms


def evaluate_track_b_model(
    spec: Dict[str, Any],
    suites: Dict[str, Any],
    catalog: SQLiteSchemaCatalog,
    spider_cache: SpiderFullGoldCache,
    bird_cache: BirdGoldCache,
    device: torch.device,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    key = spec["key"]
    repo = spec["repo"]
    bs = batch_size_override or spec["batch_size"]
    long_bs = batch_size_override or spec.get("long_batch_size", max(1, bs // 2))
    print(f"\n================ Track B Zero-Shot 4-Suite Eval: {key} ({repo}) ================", flush=True)

    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    loader_cls = AutoModelForImageTextToText if spec["loader"] == "vlm" else AutoModelForCausalLM
    model = loader_cls.from_pretrained(
        repo,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    total_params_m = round(total_params / 1e6, 1)
    bf16_mb = round(total_params * 2 / (1024 * 1024), 1)
    est_q4_mb = round(total_params * 0.56 / (1024 * 1024), 1)
    print(f"  [{key}] Params: {total_params_m}M | BF16: {bf16_mb} MB | Est Q4: ~{est_q4_mb} MB | batch_size={bs}", flush=True)

    preds_dir = ROOT / "data/results/four_suite_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_records: List[Dict[str, Any]] = []

    out: Dict[str, Any] = {
        "track": "Track_B_ZeroShot_Causal",
        "pretrained_name": repo,
        "total_params_m": total_params_m,
        "bf16_size_mb": bf16_mb,
        "est_q4_size_mb": est_q4_mb,
        "batch_size": bs,
    }

    # --- Suites 1 & 2: Spider 1.0 Dev & Spider-Syn Dev (Full 1,034 + Tier-1) ---
    for sname in ("spider_dev", "spider_syn"):
        rows = suites[sname]
        t0 = time.perf_counter()
        prompts = []
        for r in rows:
            ddl = catalog.format_ddl_prompt(r["db_id"], spider_cache.db_path(r["db_id"]), r["question"], max_chars=7000)
            umsg = f"### SQLite Schema:\n{ddl}\n\n### Question:\n{r['question']}\n\n### SQLite SQL:"
            prompts.append(_format_chat_prompt(tok, umsg))
        sqls, lats = _generate_batch_sql(model, tok, prompts, bs, max_new_tokens=256, device=device)
        ok_cnt = hit_cnt = t1_n = t1_hit = 0
        for r, sql in zip(rows, sqls):
            ok, hit = spider_cache.grade(r["db_id"], r["gold_sql"], sql)
            if ok: ok_cnt += 1
            if hit: hit_cnt += 1
            if r["is_tier1"]:
                t1_n += 1
                if hit: t1_hit += 1
            pred_records.append({"suite": sname, "id": r["id"], "db_id": r["db_id"], "pred_sql": sql, "exec_ok": ok, "matched": hit})
        n = len(rows)
        out[sname] = {
            "total": n,
            "tier1_total": t1_n,
            "full_ex_pct": round(100.0 * hit_cnt / n, 2),
            "tier1_ex_pct": round(100.0 * t1_hit / max(1, t1_n), 2),
            "exec_valid_pct": round(100.0 * ok_cnt / n, 2),
            "gpu_amort_p50_ms": round(statistics.median(lats), 2),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{key}] {sname}: Full(1034)={out[sname]['full_ex_pct']}% | Tier1({t1_n})={out[sname]['tier1_ex_pct']}% | valid={out[sname]['exec_valid_pct']}% ({out[sname]['eval_seconds']}s)", flush=True)

    # --- Suite 3: BIRD Dev SQLite (Full 1,534 WITH evidence + Mini-Dev 500 WITHOUT evidence) ---
    bird_res: Dict[str, Any] = {}
    for ev_mode, subset_rows in [
        ("with_evidence", suites["bird_dev"]),
        ("without_evidence_mini500", [r for r in suites["bird_dev"] if r["is_mini_dev"]]),
    ]:
        t0 = time.perf_counter()
        prompts = []
        for r in subset_rows:
            q_hint = r["question"] + (" " + r["evidence"] if (ev_mode == "with_evidence" and r["evidence"]) else "")
            ddl = catalog.format_ddl_prompt(r["db_id"], bird_cache.db_path(r["db_id"]), q_hint, max_chars=7500)
            ev_blk = f"\n\n### Domain Evidence:\n{r['evidence']}" if (ev_mode == "with_evidence" and r["evidence"]) else ""
            umsg = f"### SQLite Schema:\n{ddl}{ev_blk}\n\n### Question:\n{r['question']}\n\n### SQLite SQL:"
            prompts.append(_format_chat_prompt(tok, umsg))
        sqls, lats = _generate_batch_sql(model, tok, prompts, long_bs, max_new_tokens=256, device=device, max_input_tokens=2048)
        ok_cnt = hit_cnt = mini_n = mini_hit = 0
        diff_tot: Dict[str, int] = {}
        diff_hit: Dict[str, int] = {}
        for r, sql in zip(subset_rows, sqls):
            ok, hit, _err = bird_cache.grade(r["db_id"], r["gold_sql"], sql)
            if ok: ok_cnt += 1
            if hit: hit_cnt += 1
            dk = r["difficulty"]
            diff_tot[dk] = diff_tot.get(dk, 0) + 1
            if hit: diff_hit[dk] = diff_hit.get(dk, 0) + 1
            if r["is_mini_dev"]:
                mini_n += 1
                if hit: mini_hit += 1
            pred_records.append({"suite": f"bird_{ev_mode}", "id": r["id"], "db_id": r["db_id"], "pred_sql": sql, "exec_ok": ok, "matched": hit})
        n = len(subset_rows)
        bird_res[ev_mode] = {
            "total": n,
            "ex_pct": round(100.0 * hit_cnt / n, 2),
            "mini_dev_500_ex_pct": round(100.0 * mini_hit / max(1, mini_n), 2),
            "by_difficulty_ex_pct": {k: round(100.0 * diff_hit.get(k, 0) / v, 2) for k, v in sorted(diff_tot.items())},
            "exec_valid_pct": round(100.0 * ok_cnt / n, 2),
            "gpu_amort_p50_ms": round(statistics.median(lats), 2),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{key}] BIRD ({ev_mode}, n={n}): EX={bird_res[ev_mode]['ex_pct']}% | Mini500={bird_res[ev_mode]['mini_dev_500_ex_pct']}% | valid={bird_res[ev_mode]['exec_valid_pct']}% ({bird_res[ev_mode]['eval_seconds']}s)", flush=True)
    out["bird_dev"] = bird_res

    # --- Suite 4: Spider 2.0-Lite Local SQLite (n=135) ---
    s2g: Spider2LiteGrader = suites["s2_grader"]
    s2_tasks = suites["spider2_local"]
    t0 = time.perf_counter()
    prompts = []
    for t in s2_tasks:
        ek_txt = s2g.external_knowledge_text(t, max_chars=2000)
        ddl = catalog.format_ddl_prompt(t["db"], s2g.db_path(t["db"]), t["question"] + " " + ek_txt, max_chars=7500)
        ek_blk = f"\n\n### External Documentation:\n{ek_txt}" if ek_txt else ""
        umsg = f"### SQLite Schema:\n{ddl}{ek_blk}\n\n### Question:\n{t['question']}\n\n### SQLite SQL:"
        prompts.append(_format_chat_prompt(tok, umsg))
    sqls, lats = _generate_batch_sql(model, tok, prompts, long_bs, max_new_tokens=384, device=device, max_input_tokens=2560)
    ok_cnt = hit_cnt = 0
    for t, sql in zip(s2_tasks, sqls):
        ok, hit, err = s2g.grade(t, sql)
        if ok: ok_cnt += 1
        if hit: hit_cnt += 1
        pred_records.append({"suite": "spider2_lite_local", "id": t["instance_id"], "db_id": t["db"], "pred_sql": sql, "exec_ok": ok, "matched": hit, "err": err})
    n2 = len(s2_tasks)
    out["spider2_lite_local"] = {
        "total": n2,
        "correct": hit_cnt,
        "ex_pct": round(100.0 * hit_cnt / n2, 2),
        "exec_valid_pct": round(100.0 * ok_cnt / n2, 2),
        "gpu_amort_p50_ms": round(statistics.median(lats), 2),
        "eval_seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"  [{key}] Spider 2.0-Lite Local(135): EX={out['spider2_lite_local']['ex_pct']}% ({hit_cnt}/135) | valid={out['spider2_lite_local']['exec_valid_pct']}% ({out['spider2_lite_local']['eval_seconds']}s)", flush=True)

    (preds_dir / f"{key}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pred_records) + "\n", encoding="utf-8"
    )

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-a", action="store_true")
    parser.add_argument("--track-a-v12", action="store_true")
    parser.add_argument("--track-b", action="store_true")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()
    if not args.track_a and not args.track_a_v12 and not args.track_b:
        args.track_a = args.track_b = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}", flush=True)

    suites = load_all_four_suites()
    catalog = SQLiteSchemaCatalog()
    spider_cache = SpiderFullGoldCache(suites["spider_db_root"])
    bird_cache = BirdGoldCache(suites["bird_db_root"])

    out_path = ROOT / "data/results/four_suite_benchmark_results.json"
    results: Dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {
            "suites": {
                "spider_dev": {"full": len(suites["spider_dev"]), "tier1": sum(1 for r in suites["spider_dev"] if r["is_tier1"])},
                "spider_syn": {"full": len(suites["spider_syn"]), "tier1": sum(1 for r in suites["spider_syn"] if r["is_tier1"])},
                "bird_dev": {"full": len(suites["bird_dev"]), "mini_dev": sum(1 for r in suites["bird_dev"] if r["is_mini_dev"])},
                "spider2_lite_local": {"total": len(suites["spider2_local"])},
            },
            "models": {},
        }
    )

    only_set = {s.strip() for s in args.only.split(",") if s.strip()}

    if args.track_a:
        track_a_specs = [
            ("P3a_H9_GRPO_19M", ROOT / "checkpoints/h9/P3a_H9_GRPO_19M.pt", True, 21.39),
            ("M4_UltraBERT_150M_GRPO", ROOT / "checkpoints/h10/M4_UltraBERT_150M_GRPO.pt", False, 103.54),
        ]
        for label, ckpt, use_mbr, mb in track_a_specs:
            if only_set and label not in only_set:
                continue
            if args.skip_existing and label in results["models"]:
                print(f"Skipping existing {label}", flush=True)
                continue
            results["models"][label] = evaluate_track_a_model(
                label, ckpt, use_mbr, mb, suites, catalog, spider_cache, bird_cache, device
            )
            out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.track_a_v12:
        v12_specs = [
            ("P3a_H11_v12_19M_GRPO", ROOT / "checkpoints/h11/P3a_H11_v12_19M_GRPO.pt", True, 21.43),
            ("M4_UltraBERT_v12_150M_GRPO", ROOT / "checkpoints/h11/M4_UltraBERT_v12_150M_GRPO.pt", False, 103.60),
        ]
        for label, ckpt, use_mbr, mb in v12_specs:
            if only_set and label not in only_set:
                continue
            if args.skip_existing and label in results["models"]:
                print(f"Skipping existing {label}", flush=True)
                continue
            results["models"][label] = evaluate_track_a_model(
                label, ckpt, use_mbr, mb, suites, catalog, spider_cache, bird_cache, device
            )
            out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.track_b:
        bs_ov = args.batch_size if args.batch_size > 0 else None
        for spec in TRACK_B_SPECS:
            key = spec["key"]
            if only_set and key not in only_set:
                continue
            if args.skip_existing and key in results["models"]:
                print(f"Skipping existing {key}", flush=True)
                continue
            results["models"][key] = evaluate_track_b_model(
                spec, suites, catalog, spider_cache, bird_cache, device, batch_size_override=bs_ov
            )
            out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\nCompleted 4-suite benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
