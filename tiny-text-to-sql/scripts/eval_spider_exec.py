"""
Real SQLite Execution Accuracy (EX) Evaluation on Official Spider & Spider-Syn Dev Tier-1 Slices
(20 official Spider dev .sqlite databases, verified SHA-256).

Evaluates:
  1. Gold Pointer-IR Oracle Ceiling (`vs. raw Spider gold_sql`, 583/583 & 570/570 with UTF-8 replace).
  2. Full tiny-model ladder across 100% of Spider Dev Tier-1 (n=583) & Spider-Syn Dev Tier-1 (n=570),
     PLUS the exact deterministic seed=42 paired n=150 slice for apples-to-apples Inkling comparison:
       - P0_Heuristic (0M)
       - P2_PointerIR_30M_Scratch (29.18M, greedy)
       - P3b_PointerIR_34M_MiniLM (34.76M, greedy)
       - P3a_Before_19M (18.86M, greedy + Beam-4+rerank)
       - S1_Scratch_5M_KD (5.23M, Beam-4+rerank)
       - S2_PrunedEL_9M_KD (9.12M Beam-4+rerank + 10.56 MB ONNX INT8 CPU)
       - S3_PrunedEL_11M_KD (10.70M, Beam-4+rerank)
       - S4_PrunedEL_13M_KD (13.07M Beam-4+rerank + 14.95 MB ONNX INT8 CPU)
       - P3a_H6_19M (18.86M Beam-4+rerank + 21.39 MB ONNX INT8 CPU)
  3. Optional `--eval-inkling`: Queries GX10 `inkling-2-mini-thinkingless` on the exact paired n=150
     Spider Dev + n=150 Spider-Syn Dev slices, caches raw SQL predictions to
     `data/results/inkling_spider_exec_preds.jsonl`, and grades them on the exact same SQLite DBs!

Saves incrementally to `data/results/spider_real_exec_results.json`.
NEVER touches `data/synthetic_v2/test_sealed.jsonl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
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

from scripts.eval_inkling_baseline import SPIDER_SYSTEM_PROMPT, call_inkling_sql
from scripts.export_p3a_onnx import ONNXPointerIRRunner
from scripts.run_pilot import load_jsonl
from tiny_text_to_sql import (
    CompileError,
    ExecutionResult,
    Schema,
    compile_ir,
    load_spider_tables,
    parse_ir,
    serialize_ir,
    validate_readonly_sql_policy,
)
from tiny_text_to_sql.baseline_p0 import predict_p0
from tiny_text_to_sql.models.encoding import encode_example, expand_ir_tokens
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import CustomBPETokenizer, HFWordPieceWrapper


def execute_spider_readonly(
    db_path: Path,
    sql: str,
    params: Sequence[Any] = (),
    timeout_ms: float = 5000.0,
    max_rows: int = 200000,
) -> ExecutionResult:
    """
    Read-only SQLite execution matching official Spider test-suite semantics:
    enforces read-only policy, `?mode=ro`, `PRAGMA query_only=ON`, progress timeout,
    and UTF-8 replacement decoding for Spider's `wta_1` non-UTF-8 byte quirk.
    """
    try:
        validate_readonly_sql_policy(sql)
    except CompileError as exc:
        return ExecutionResult(ok=False, error=str(exc))

    t0 = time.perf_counter()
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=max(0.2, timeout_ms / 1000.0))
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.execute("PRAGMA query_only = ON;")
        deadline = t0 + (timeout_ms / 1000.0)

        def _progress() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_progress, 2000)
        cur = conn.execute(sql, tuple(params))
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]
        col_names = tuple(d[0] for d in (cur.description or ()))
        return ExecutionResult(
            ok=True,
            rows=tuple(tuple(r) for r in fetched),
            column_names=col_names,
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except sqlite3.OperationalError as exc:
        msg = "Query timed out" if "interrupted" in str(exc).lower() else str(exc)
        return ExecutionResult(ok=False, error=msg, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    except sqlite3.DatabaseError as exc:
        return ExecutionResult(ok=False, error=str(exc), elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()


def _row_sort_key(row: Tuple[Any, ...]) -> Tuple[Tuple[int, Any], ...]:
    out: List[Tuple[int, Any]] = []
    for v in row:
        if v is None:
            out.append((0, ""))
        elif isinstance(v, bool):
            out.append((1, float(int(v))))
        elif isinstance(v, (int, float)):
            if math.isnan(v):
                out.append((2, 0.0))
            else:
                out.append((1, round(float(v), 5)))
        elif isinstance(v, bytes):
            out.append((3, v))
        else:
            out.append((4, str(v)))
    return tuple(out)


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
    if len(gold_rows) != len(pred_rows):
        return False, "row_count_mismatch"
    if not gold_rows:
        return True, "both_empty"
    if len(gold_rows[0]) != len(pred_rows[0]):
        return False, "col_count_mismatch"

    if require_order:
        for gr, pr in zip(gold_rows, pred_rows):
            if not all(_cells_equal(a, b, float_tol) for a, b in zip(gr, pr)):
                return False, "ordered_mismatch"
        return True, "ordered_match"

    g_sorted = sorted(gold_rows, key=_row_sort_key)
    p_sorted = sorted(pred_rows, key=_row_sort_key)
    for gr, pr in zip(g_sorted, p_sorted):
        if not all(_cells_equal(a, b, float_tol) for a, b in zip(gr, pr)):
            return False, "multiset_mismatch"
    return True, "multiset_match"


def sql_requires_order(sql: str) -> bool:
    return bool(re.search(r"\bORDER\s+BY\b", sql, flags=re.IGNORECASE))


class SpiderGoldCache:
    """Pre-executes and caches raw Spider gold SQL and compiled gold Pointer-IR results."""

    def __init__(self, db_root: Path, schemas: Dict[str, Schema]) -> None:
        self.db_root = db_root
        self.schemas = schemas
        self._raw_cache: Dict[Tuple[str, str], ExecutionResult] = {}
        self._ir_cache: Dict[str, Tuple[ExecutionResult, bool]] = {}

    def db_path(self, db_id: str) -> Path:
        return self.db_root / db_id / f"{db_id}.sqlite"

    def raw_gold_result(self, row: Dict[str, Any]) -> ExecutionResult:
        key = (row["db_id"], row["gold_sql"])
        if key not in self._raw_cache:
            self._raw_cache[key] = execute_spider_readonly(self.db_path(row["db_id"]), row["gold_sql"])
        return self._raw_cache[key]

    def compiled_gold_result(self, row: Dict[str, Any]) -> Tuple[ExecutionResult, bool]:
        key = row["id"]
        if key not in self._ir_cache:
            sc = self.schemas[row["db_id"]]
            c = compile_ir(parse_ir(row["pointer_ir_tokens"]), sc, row["question_tokens"])
            res = execute_spider_readonly(self.db_path(row["db_id"]), c.sql, c.params)
            self._ir_cache[key] = (res, sql_requires_order(c.sql))
        return self._ir_cache[key]

    def grade_sql(
        self,
        row: Dict[str, Any],
        pred_sql: Optional[str],
        pred_params: Sequence[Any] = (),
    ) -> Tuple[bool, bool, bool]:
        """Returns (exec_ok, match_raw_gold, match_compiled_ir)."""
        if not pred_sql:
            return False, False, False
        p_res = execute_spider_readonly(self.db_path(row["db_id"]), pred_sql, pred_params)
        if not p_res.ok or p_res.truncated:
            return False, False, False
        g_raw = self.raw_gold_result(row)
        g_ir, ir_ord = self.compiled_gold_result(row)
        raw_ord = sql_requires_order(row["gold_sql"])
        m_raw = (
            g_raw.ok
            and not g_raw.truncated
            and compare_spider_results(g_raw.rows, p_res.rows, require_order=raw_ord)[0]
        )
        m_ir = (
            g_ir.ok
            and not g_ir.truncated
            and compare_spider_results(g_ir.rows, p_res.rows, require_order=ir_ord)[0]
        )
        return True, m_raw, m_ir


def summarize_per_row(
    per_row: List[Dict[str, Any]],
    paired_id_set: set[str],
) -> Dict[str, Any]:
    def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"total": 0}
        comp_ok = sum(1 for x in items if x["compile_ok"])
        exec_ok = sum(1 for x in items if x["exec_ok"])
        ex_raw = sum(1 for x in items if x["match_raw_gold"])
        ex_ir = sum(1 for x in items if x["match_compiled_ir"])
        ir_em = sum(1 for x in items if x["ir_exact"])
        equiv_bonus = sum(1 for x in items if x["match_raw_gold"] and not x["ir_exact"])
        lats = sorted(x["lat_ms"] for x in items if x.get("lat_ms") is not None)
        out = {
            "total": n,
            "compile_ok_pct": round(100.0 * comp_ok / n, 2),
            "sqlite_exec_ok_pct": round(100.0 * exec_ok / n, 2),
            "exec_raw_gold": ex_raw,
            "exec_raw_gold_pct": round(100.0 * ex_raw / n, 2),
            "exec_compiled_ir": ex_ir,
            "exec_compiled_ir_pct": round(100.0 * ex_ir / n, 2),
            "ir_exact": ir_em,
            "ir_exact_pct": round(100.0 * ir_em / n, 2),
            "equiv_sql_gain_count": equiv_bonus,
            "equiv_sql_gain_pct": round(100.0 * equiv_bonus / n, 2),
        }
        if lats:
            out["p50_ms"] = round(statistics.median(lats), 2)
            out["p95_ms"] = round(lats[int(0.95 * (len(lats) - 1))], 2)
        return out

    return {
        "full": _agg(per_row),
        "paired_150": _agg([x for x in per_row if x["id"] in paired_id_set]),
    }


def eval_p0(
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    paired_ids: set[str],
) -> Dict[str, Any]:
    per_row: List[Dict[str, Any]] = []
    for r in rows:
        sc = schemas[r["db_id"]]
        t0 = time.perf_counter()
        pred_prog, pred_toks = predict_p0(r["question"], sc)
        dt = (time.perf_counter() - t0) * 1000.0
        ir_em = expand_ir_tokens(pred_toks) == expand_ir_tokens(r["pointer_ir_tokens"])
        comp_ok = exec_ok = m_raw = m_ir = False
        try:
            c = compile_ir(pred_prog, sc, r["question_tokens"])
            if not c.abstained and c.sql:
                comp_ok = True
                exec_ok, m_raw, m_ir = cache.grade_sql(r, c.sql, c.params)
        except Exception:  # noqa: BLE001
            pass
        per_row.append({
            "id": r["id"], "compile_ok": comp_ok, "exec_ok": exec_ok,
            "match_raw_gold": m_raw, "match_compiled_ir": m_ir,
            "ir_exact": ir_em, "lat_ms": dt,
        })
    return summarize_per_row(per_row, paired_ids)


def eval_pytorch_pointer(
    ckpt_path: Path,
    tok,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    paired_ids: set[str],
    device: torch.device,
    beam_size: int = 1,
) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    model = PointerIRModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    per_row: List[Dict[str, Any]] = []
    for r in rows:
        sc = schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        enc = encode_example(q_toks, sc, tok, max_seq_len=cfg.max_seq_len)
        t0 = time.perf_counter()
        if beam_size <= 1:
            pred_toks = model.decode_constrained(
                enc, sc, len(q_toks), device, type_constrained=True, abstain_threshold=1.01
            )
            chosen_sql, chosen_params = None, ()
            try:
                c = compile_ir(parse_ir(pred_toks), sc, q_toks)
                if not c.abstained and c.sql:
                    chosen_sql, chosen_params = c.sql, c.params
            except Exception:  # noqa: BLE001
                pass
        else:
            beams, _p_abs = model.decode_beam(
                enc, sc, len(q_toks), device,
                beam_size=beam_size, type_constrained=True, abstain_threshold=1.01
            )
            pred_toks = beams[0][0]
            chosen_sql, chosen_params = None, ()
            for toks_b, _sc_b in beams:
                try:
                    c = compile_ir(parse_ir(toks_b), sc, q_toks)
                    if not c.abstained and c.sql:
                        pred_toks = toks_b
                        chosen_sql, chosen_params = c.sql, c.params
                        break
                except Exception:  # noqa: BLE001
                    continue
        dt = (time.perf_counter() - t0) * 1000.0
        ir_em = pred_toks == expand_ir_tokens(r["pointer_ir_tokens"])
        comp_ok = chosen_sql is not None
        exec_ok, m_raw, m_ir = cache.grade_sql(r, chosen_sql, chosen_params) if comp_ok else (False, False, False)
        per_row.append({
            "id": r["id"], "compile_ok": comp_ok, "exec_ok": exec_ok,
            "match_raw_gold": m_raw, "match_compiled_ir": m_ir,
            "ir_exact": ir_em, "lat_ms": dt,
        })
    return summarize_per_row(per_row, paired_ids)


def eval_onnx_pointer(
    onnx_dir: Path,
    d_model: int,
    max_seq_len: int,
    tok: HFWordPieceWrapper,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    paired_ids: set[str],
) -> Dict[str, Any]:
    runner = ONNXPointerIRRunner(
        onnx_dir / "p3a_encoder_int8.onnx",
        onnx_dir / "p3a_decoder_int8.onnx",
        onnx_dir / "p3a_heads_fp16.npz",
        d_model=d_model,
        intra_op_threads=4,
    )
    per_row: List[Dict[str, Any]] = []
    for r in rows:
        sc = schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        enc = encode_example(q_toks, sc, tok, max_seq_len=max_seq_len)
        pred_toks, _te, tt = runner.decode_constrained(enc, sc, len(q_toks), abstain_threshold=1.01)
        ir_em = pred_toks == expand_ir_tokens(r["pointer_ir_tokens"])
        comp_ok = exec_ok = m_raw = m_ir = False
        try:
            c = compile_ir(parse_ir(pred_toks), sc, q_toks)
            if not c.abstained and c.sql:
                comp_ok = True
                exec_ok, m_raw, m_ir = cache.grade_sql(r, c.sql, c.params)
        except Exception:  # noqa: BLE001
            pass
        per_row.append({
            "id": r["id"], "compile_ok": comp_ok, "exec_ok": exec_ok,
            "match_raw_gold": m_raw, "match_compiled_ir": m_ir,
            "ir_exact": ir_em, "lat_ms": tt,
        })
    return summarize_per_row(per_row, paired_ids)


def eval_inkling_exec(
    label: str,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    base_url: str,
    model_alias: str,
    concurrency: int,
    preds_cache_path: Path,
) -> Dict[str, Any]:
    # Load any previously cached predictions so reruns are instantaneous
    cached: Dict[str, Dict[str, Any]] = {}
    if preds_cache_path.exists():
        for line in preds_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("split") == label:
                cached[obj["id"]] = obj

    to_run = [r for r in rows if r["id"] not in cached]
    if to_run:
        print(f"  Querying Inkling-2-Mini ({label}): {len(to_run)} uncached / {len(rows)} total ...")
        t_start = time.perf_counter()

        def _call(row: Dict[str, Any]):
            sc = schemas[row["db_id"]]
            pred, dt, err = call_inkling_sql(base_url, model_alias, SPIDER_SYSTEM_PROMPT, sc, row["question"])
            return row, pred, dt, err

        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_call, r) for r in to_run]
            with preds_cache_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    row, pred, dt, err = fut.result()
                    done += 1
                    rec = {
                        "split": label,
                        "id": row["id"],
                        "db_id": row["db_id"],
                        "pred_sql": pred,
                        "lat_ms": round(dt, 2),
                        "error": err,
                    }
                    cached[row["id"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if done % 30 == 0 or done == len(to_run):
                        el = time.perf_counter() - t_start
                        print(f"    [{label}] {done:3d}/{len(to_run):3d} ({done/max(0.01, el):.2f} q/s)")

    # Grade all cached rows on real Spider SQLite DBs
    n = len(rows)
    api_err = exec_ok = ex_raw = ex_ir = 0
    lats: List[float] = []
    for r in rows:
        rec = cached[r["id"]]
        lats.append(float(rec["lat_ms"]))
        if rec.get("error") or not rec.get("pred_sql"):
            api_err += 1
            continue
        ok, m_raw, m_ir = cache.grade_sql(r, rec["pred_sql"], ())
        if ok:
            exec_ok += 1
        if m_raw:
            ex_raw += 1
        if m_ir:
            ex_ir += 1

    lats_s = sorted(lats)
    return {
        "total": n,
        "api_errors": api_err,
        "sqlite_exec_ok_pct": round(100.0 * exec_ok / n, 2),
        "exec_raw_gold": ex_raw,
        "exec_raw_gold_pct": round(100.0 * ex_raw / n, 2),
        "exec_compiled_ir": ex_ir,
        "exec_compiled_ir_pct": round(100.0 * ex_ir / n, 2),
        "p50_ms": round(statistics.median(lats_s), 1) if lats_s else 0.0,
        "p95_ms": round(lats_s[int(0.95 * (len(lats_s) - 1))], 1) if lats_s else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "inkling", "all"], default="local")
    parser.add_argument("--base-url", type=str, default="http://100.82.97.34:8001")
    parser.add_argument("--model", type=str, default="inkling-2-mini-thinkingless")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-n", type=int, default=150)
    parser.add_argument("--out", type=Path, default=ROOT / "data/results/spider_real_exec_results.json")
    args = parser.parse_args()

    spider_raw = ROOT / "data/raw/spider"
    db_root = spider_raw / "database"
    slice_dir = ROOT / "data/spider_v1_slice"
    spider_records = load_spider_tables(spider_raw / "tables.json")
    schemas = {k: v.schema for k, v in spider_records.items()}

    sp_dev = load_jsonl(slice_dir / "spider_dev_tier1.jsonl")
    sp_syn = load_jsonl(slice_dir / "spider_syn_dev_tier1.jsonl")

    # Exact same deterministic paired n=150 IDs as eval_inkling_baseline.py!
    dev_by_id = {r["id"]: r for r in sp_dev}
    syn_by_id = {r["id"]: r for r in sp_syn}
    common_ids = sorted(set(dev_by_id.keys()) & set(syn_by_id.keys()))
    rng = random.Random(args.seed)
    rng.shuffle(common_ids)
    paired_id_list = common_ids[: args.paired_n]
    paired_ids = set(paired_id_list)
    sp_dev_150 = [dev_by_id[i] for i in paired_id_list]
    sp_syn_150 = [syn_by_id[i] for i in paired_id_list]

    cache = SpiderGoldCache(db_root, schemas)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results.setdefault("models", {})
    else:
        results: Dict[str, Any] = {
            "sqlite_dev_dbs_count": 20,
            "seed": args.seed,
            "paired_n": len(paired_id_list),
            "oracle_pointer_ir_ceiling": {},
            "models": {},
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Always compute & verify the exact Gold Pointer-IR Oracle Ceiling
    for sname, rows in [("spider_dev_tier1", sp_dev), ("spider_syn_dev_tier1", sp_syn)]:
        raw_ok = ir_ok = match_full = match_150 = 0
        for r in rows:
            g_raw = cache.raw_gold_result(r)
            g_ir, _ = cache.compiled_gold_result(r)
            if g_raw.ok and not g_raw.truncated:
                raw_ok += 1
            if g_ir.ok and not g_ir.truncated:
                ir_ok += 1
            if g_raw.ok and g_ir.ok and compare_spider_results(
                g_raw.rows, g_ir.rows, require_order=sql_requires_order(r["gold_sql"])
            )[0]:
                match_full += 1
                if r["id"] in paired_ids:
                    match_150 += 1
        results["oracle_pointer_ir_ceiling"][sname] = {
            "total": len(rows),
            "raw_gold_exec_ok": raw_ok,
            "compiled_ir_exec_ok": ir_ok,
            "oracle_match_raw_gold_full": match_full,
            "oracle_match_raw_gold_full_pct": round(100.0 * match_full / len(rows), 2),
            "oracle_match_raw_gold_paired_150": match_150,
            "oracle_match_raw_gold_paired_150_pct": round(100.0 * match_150 / len(paired_id_list), 2),
        }
        print(
            f"[ORACLE {sname:20s}] raw_gold_ok={raw_ok}/{len(rows)} | "
            f"Pointer-IR ceiling: full={match_full}/{len(rows)} ({100.0*match_full/len(rows):.2f}%) | "
            f"paired_150={match_150}/{len(paired_id_list)} ({100.0*match_150/len(paired_id_list):.2f}%)"
        )
    save_now()

    if args.mode in ("local", "all"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n=== Evaluating All Local Tiny Models on Real Spider SQLite DBs (device={device}) ===")
        el_tok = HFWordPieceWrapper("google/electra-small-discriminator")
        ml_tok = HFWordPieceWrapper("sentence-transformers/all-MiniLM-L6-v2")
        bpe_tok = CustomBPETokenizer.load(ROOT / "checkpoints/pilot/bpe_train_only.json")

        def _log(name: str, d_sp: Dict[str, Any], d_syn: Dict[str, Any]) -> None:
            print(
                f"  [{name:28s}] "
                f"Spider EX={d_sp['full']['exec_raw_gold_pct']:5.2f}% (IR-EX={d_sp['full']['exec_compiled_ir_pct']:5.2f}%, EM={d_sp['full']['ir_exact_pct']:5.2f}%, p150={d_sp['paired_150']['exec_raw_gold_pct']:5.2f}%) | "
                f"Syn EX={d_syn['full']['exec_raw_gold_pct']:5.2f}% (EM={d_syn['full']['ir_exact_pct']:5.2f}%, p150={d_syn['paired_150']['exec_raw_gold_pct']:5.2f}%)"
            )

        # P0 Heuristic
        if "P0_Heuristic_0M" not in results["models"]:
            r_sp = eval_p0(sp_dev, schemas, cache, paired_ids)
            r_syn = eval_p0(sp_syn, schemas, cache, paired_ids)
            results["models"]["P0_Heuristic_0M"] = {"spider_dev_tier1": r_sp, "spider_syn_dev_tier1": r_syn}
            _log("P0_Heuristic_0M", r_sp, r_syn)
            save_now()

        # PyTorch GPU models
        pt_specs = [
            ("P2_Scratch_29M_Greedy", ROOT / "checkpoints/pilot/P2_PointerIR_30M_Scratch.pt", bpe_tok, 1),
            ("P3b_MiniLM_35M_Greedy", ROOT / "checkpoints/pilot/P3b_PointerIR_34M_MiniLM.pt", ml_tok, 1),
            ("P3a_Before_19M_Greedy", ROOT / "checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt", el_tok, 1),
            ("P3a_Before_19M_Beam4", ROOT / "checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt", el_tok, 4),
            ("S1_Scratch_5M_KD_Beam4", ROOT / "checkpoints/frontier/S1_Scratch_5M_KD.pt", bpe_tok, 4),
            ("S2_PrunedEL_9M_KD_Beam4", ROOT / "checkpoints/frontier/S2_PrunedEL_9M_KD.pt", el_tok, 4),
            ("S3_PrunedEL_11M_KD_Beam4", ROOT / "checkpoints/frontier/S3_PrunedEL_11M_KD.pt", el_tok, 4),
            ("S4_PrunedEL_13M_KD_Beam4", ROOT / "checkpoints/frontier/S4_PrunedEL_13M_KD.pt", el_tok, 4),
            ("P3a_H6_19M_Beam4", ROOT / "checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt", el_tok, 4),
        ]
        for label, ckpt_p, tok, beam in pt_specs:
            if label in results["models"]:
                continue
            r_sp = eval_pytorch_pointer(ckpt_p, tok, sp_dev, schemas, cache, paired_ids, device, beam_size=beam)
            r_syn = eval_pytorch_pointer(ckpt_p, tok, sp_syn, schemas, cache, paired_ids, device, beam_size=beam)
            results["models"][label] = {"spider_dev_tier1": r_sp, "spider_syn_dev_tier1": r_syn}
            _log(label, r_sp, r_syn)
            save_now()

        # Pure-CPU ONNX INT8 Deployment Bundles (10.56 MB -> 14.95 MB -> 21.39 MB)
        onnx_specs = [
            ("S2_9M_ONNX_INT8_CPU_10.6MB", ROOT / "checkpoints/onnx_s2_9m", 256, 384),
            ("S4_13M_ONNX_INT8_CPU_15.0MB", ROOT / "checkpoints/onnx_s4_13m", 256, 384),
            ("P3a_H6_19M_ONNX_INT8_CPU_21.4MB", ROOT / "checkpoints/onnx_p3a_h6", 256, 384),
        ]
        for label, odir, dm, msl in onnx_specs:
            if label in results["models"]:
                continue
            r_sp = eval_onnx_pointer(odir, dm, msl, el_tok, sp_dev, schemas, cache, paired_ids)
            r_syn = eval_onnx_pointer(odir, dm, msl, el_tok, sp_syn, schemas, cache, paired_ids)
            results["models"][label] = {"spider_dev_tier1": r_sp, "spider_syn_dev_tier1": r_syn}
            _log(label, r_sp, r_syn)
            save_now()

    if args.mode in ("inkling", "all"):
        print("\n=== Evaluating Inkling-2-Mini (26.4B / 16.45 GiB) on Exact Paired n=150 Real Spider SQLite DBs ===")
        preds_path = ROOT / "data/results/inkling_spider_exec_preds.jsonl"
        r_sp = eval_inkling_exec(
            "spider_dev_tier1", sp_dev_150, schemas, cache, args.base_url, args.model, args.concurrency, preds_path
        )
        r_syn = eval_inkling_exec(
            "spider_syn_dev_tier1", sp_syn_150, schemas, cache, args.base_url, args.model, args.concurrency, preds_path
        )
        results["models"]["Inkling_2_Mini_26.4B_Paired150"] = {
            "spider_dev_tier1": {"paired_150": r_sp},
            "spider_syn_dev_tier1": {"paired_150": r_syn},
        }
        print(
            f"  [Inkling_2_Mini_26.4B_p150   ] "
            f"Spider EX={r_sp['exec_raw_gold_pct']:5.2f}% (exec_ok={r_sp['sqlite_exec_ok_pct']:.1f}%, p50={r_sp['p50_ms']:.0f}ms) | "
            f"Syn EX={r_syn['exec_raw_gold_pct']:5.2f}% (exec_ok={r_syn['sqlite_exec_ok_pct']:.1f}%, p50={r_syn['p50_ms']:.0f}ms)"
        )
        save_now()

    print(f"\nSaved all real Spider SQLite execution results to {out_path}")


if __name__ == "__main__":
    main()
