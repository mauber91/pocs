"""
Final Unbiased Sealed-Test Capstone Evaluation (`data/synthetic_v2/test_sealed.jsonl`, 306 rows).

Unseals `test_sealed.jsonl` ONCE across the complete tiny-text-to-sql research lineage (0M -> 26.4B)
using exact 3-fixture SQLite execution grading, 95% bootstrap confidence intervals (B=2,000, seed=42),
and fine-grained breakdowns by:
  - Skeleton bucket (seen vs. held-out unseen skeletons S07/S10)
  - Paraphrase style (formal, conversational, held-out synonym)
  - Schema topology (pair_2, chain_3, chain_4, star_4)

Supports split `--mode local` (RTX 4090 + pure-CPU ONNX INT8 inside sandbox) and
`--mode inkling` (GX10 26.4B teacher baseline, caching raw SQL predictions to JSONL).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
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

from scripts.eval_inkling_baseline import SYNTH_SYSTEM_PROMPT, call_inkling_sql
from scripts.export_p3a_onnx import ONNXPointerIRRunner
from scripts.run_pilot import (
    _fixtures_from_list,
    _schema_from_dict,
    load_jsonl,
)
from tiny_text_to_sql import (
    DatabaseFixture,
    Schema,
    compile_ir,
    grade_query_suite,
    parse_ir,
    validate_readonly_sql_policy,
)
from tiny_text_to_sql.baseline_p0 import predict_p0
from tiny_text_to_sql.models.direct_sql_model import DirectSQLModel, DirectSQLModelConfig
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import CustomBPETokenizer, HFWordPieceWrapper
from tiny_text_to_sql.synth import HELD_OUT_SKELETONS, HELD_OUT_STYLES


def bootstrap_ci95(flags: Sequence[int], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    n = len(flags)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_boot):
        s = sum(flags[rng.randrange(n)] for _ in range(n))
        means.append(100.0 * s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return (round(lo, 2), round(hi, 2))


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"total": 0}
        exec_items = [x for x in items if not x["gold_abstained"]]
        abs_items = [x for x in items if x["gold_abstained"]]
        ov_flags = [1 if x["correct"] else 0 for x in items]
        ex_flags = [1 if x["correct"] else 0 for x in exec_items]
        ab_flags = [1 if x["correct"] else 0 for x in abs_items]
        comp_ok = sum(1 for x in items if x["compile_ok"])
        fa = sum(1 for x in exec_items if x["pred_abstained"])
        fc = sum(1 for x in abs_items if not x["pred_abstained"])
        lats = sorted(x["lat_ms"] for x in items if x.get("lat_ms") is not None)
        out: Dict[str, Any] = {
            "total": n,
            "overall_correct": sum(ov_flags),
            "overall_acc_pct": round(100.0 * sum(ov_flags) / n, 2),
            "overall_ci95": list(bootstrap_ci95(ov_flags)),
            "exec_total": len(exec_items),
            "exec_correct": sum(ex_flags),
            "exec_acc_pct": round(100.0 * sum(ex_flags) / len(exec_items), 2) if exec_items else None,
            "exec_ci95": list(bootstrap_ci95(ex_flags)) if exec_items else None,
            "abstain_total": len(abs_items),
            "abstain_correct": sum(ab_flags),
            "abstain_acc_pct": round(100.0 * sum(ab_flags) / len(abs_items), 2) if abs_items else None,
            "false_abstain": fa,
            "false_confident": fc,
            "compile_ok_pct": round(100.0 * comp_ok / n, 2),
        }
        if lats:
            out["p50_ms"] = round(statistics.median(lats), 2)
            out["p95_ms"] = round(lats[int(0.95 * (len(lats) - 1))], 2)
        return out

    summary = _agg(records)
    summary["by_skeleton_bucket"] = {
        "seen_skeletons": _agg([x for x in records if x["skeleton_id"] not in HELD_OUT_SKELETONS]),
        "unseen_skeletons_h3": _agg([x for x in records if x["skeleton_id"] in HELD_OUT_SKELETONS]),
    }
    summary["by_style"] = {
        st: _agg([x for x in records if x["style"] == st])
        for st in sorted({x["style"] for x in records})
    }
    summary["by_topology"] = {
        tp: _agg([x for x in records if x["topology"] == tp])
        for tp in sorted({x["topology"] for x in records})
    }
    return summary


def grade_one(
    row: Dict[str, Any],
    sc: Schema,
    fixtures: Sequence[DatabaseFixture],
    pred_abstained: bool,
    pred_sql: Optional[str],
    pred_params: Sequence[Any],
    compile_ok: bool,
    lat_ms: float,
) -> Dict[str, Any]:
    gold_abs = bool(row["abstained"])
    correct = False
    if gold_abs:
        correct = compile_ok and pred_abstained
    elif compile_ok and not pred_abstained and pred_sql:
        g = grade_query_suite(
            sc, fixtures, row["gold_sql"], pred_sql,
            row["gold_params"], pred_params, require_order=row["requires_order"],
        )
        correct = g.passed
    return {
        "id": row["id"],
        "db_id": row["db_id"],
        "skeleton_id": row["skeleton_id"],
        "style": row["paraphrase_style"],
        "topology": row["topology"],
        "gold_abstained": gold_abs,
        "pred_abstained": pred_abstained,
        "compile_ok": compile_ok,
        "correct": correct,
        "lat_ms": lat_ms,
    }


def eval_p0_sealed(rows, schemas, fixtures_map) -> Dict[str, Any]:
    recs = []
    for r in rows:
        sc = schemas[r["db_id"]]
        t0 = time.perf_counter()
        prog, _toks = predict_p0(r["question"], sc)
        dt = (time.perf_counter() - t0) * 1000.0
        try:
            c = compile_ir(prog, sc, r["question_tokens"])
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], c.abstained, c.sql, c.params, True, dt))
        except Exception:  # noqa: BLE001
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, None, (), False, dt))
    return summarize_records(recs)


def eval_direct_sql_sealed(ckpt_path: Path, tok: CustomBPETokenizer, rows, schemas, fixtures_map, device) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = DirectSQLModelConfig(**ckpt["config"])
    model = DirectSQLModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    recs = []
    for r in rows:
        sc = schemas[r["db_id"]]
        enc = encode_example(r["question_tokens"], sc, tok, max_seq_len=cfg.max_seq_len)
        inp_t = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
        rel_t = torch.tensor([enc.rel_matrix], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        out_ids = model.decode_greedy(inp_t, rel_t, max_steps=140)
        dt = (time.perf_counter() - t0) * 1000.0
        sql_text = tok.decode_sql(out_ids).strip()
        if sql_text in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>"):
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], True, None, (), True, dt))
        else:
            ok = False
            try:
                validate_readonly_sql_policy(sql_text)
                ok = True
            except Exception:  # noqa: BLE001
                ok = False
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, sql_text if ok else None, (), ok, dt))
    return summarize_records(recs)


def eval_pytorch_pointer_sealed(
    ckpt_path: Path, tok, rows, schemas, fixtures_map, device, tau: Optional[float] = None
) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    model = PointerIRModel(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    recs = []
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc = encode_example(qt, sc, tok, max_seq_len=cfg.max_seq_len)
        t0 = time.perf_counter()
        pred = model.decode_constrained(enc, sc, len(qt), device, type_constrained=True, abstain_threshold=tau)
        dt = (time.perf_counter() - t0) * 1000.0
        try:
            c = compile_ir(parse_ir(pred), sc, qt)
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], c.abstained, c.sql, c.params, True, dt))
        except Exception:  # noqa: BLE001
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, None, (), False, dt))
    return summarize_records(recs)


def eval_onnx_pointer_sealed(
    onnx_dir: Path, tok: HFWordPieceWrapper, rows, schemas, fixtures_map, tau: Optional[float] = None
) -> Dict[str, Any]:
    runner = ONNXPointerIRRunner(
        onnx_dir / "p3a_encoder_int8.onnx",
        onnx_dir / "p3a_decoder_int8.onnx",
        onnx_dir / "p3a_heads_fp16.npz",
        d_model=256,
        intra_op_threads=4,
    )
    recs = []
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc = encode_example(qt, sc, tok, max_seq_len=384)
        pred, _te, tt = runner.decode_constrained(enc, sc, len(qt), abstain_threshold=tau)
        try:
            c = compile_ir(parse_ir(pred), sc, qt)
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], c.abstained, c.sql, c.params, True, tt))
        except Exception:  # noqa: BLE001
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, None, (), False, tt))
    return summarize_records(recs)


def eval_inkling_sealed(
    rows, schemas, fixtures_map, base_url: str, model_alias: str, concurrency: int, preds_path: Path
) -> Dict[str, Any]:
    cached: Dict[str, Dict[str, Any]] = {}
    if preds_path.exists():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached[obj["id"]] = obj

    to_run = [r for r in rows if r["id"] not in cached]
    if to_run:
        print(f"  Querying Inkling-2-Mini on test_sealed: {len(to_run)} uncached / {len(rows)} total ...")
        t0 = time.perf_counter()

        def _call(row: Dict[str, Any]):
            sc = schemas[row["db_id"]]
            pred, dt, err = call_inkling_sql(base_url, model_alias, SYNTH_SYSTEM_PROMPT, sc, row["question"])
            return row, pred, dt, err

        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_call, r) for r in to_run]
            with preds_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    row, pred, dt, err = fut.result()
                    done += 1
                    rec = {"id": row["id"], "db_id": row["db_id"], "pred": pred, "lat_ms": round(dt, 2), "error": err}
                    cached[row["id"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if done % 30 == 0 or done == len(to_run):
                        el = time.perf_counter() - t0
                        print(f"    [test_sealed] {done:3d}/{len(to_run):3d} ({done/max(0.01,el):.2f} q/s)")

    recs = []
    api_errors = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        c_rec = cached[r["id"]]
        pred = (c_rec.get("pred") or "").strip()
        dt = float(c_rec["lat_ms"])
        if c_rec.get("error") or not pred:
            api_errors += 1
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, None, (), False, dt))
        elif pred in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>"):
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], True, None, (), True, dt))
        else:
            ok = False
            try:
                validate_readonly_sql_policy(pred)
                ok = True
            except Exception:  # noqa: BLE001
                ok = False
            recs.append(grade_one(r, sc, fixtures_map[r["db_id"]], False, pred if ok else None, (), ok, dt))

    summary = summarize_records(recs)
    summary["api_errors"] = api_errors
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "inkling", "all"], default="local")
    parser.add_argument("--base-url", type=str, default="http://100.82.97.34:8001")
    parser.add_argument("--model", type=str, default="inkling-2-mini-thinkingless")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/results/sealed_test_capstone_results.json")
    args = parser.parse_args()

    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    test_rows = load_jsonl(synth_dir / "test_sealed.jsonl")

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results.setdefault("models", {})
    else:
        results: Dict[str, Any] = {
            "split": "data/synthetic_v2/test_sealed.jsonl",
            "total_rows": len(test_rows),
            "exec_rows": sum(1 for r in test_rows if not r["abstained"]),
            "abstain_rows": sum(1 for r in test_rows if r["abstained"]),
            "domains": sorted({r["base_domain"] for r in test_rows}),
            "topologies": sorted({r["topology"] for r in test_rows}),
            "bootstrap_resamples": 2000,
            "models": {},
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _log(name: str, r: Dict[str, Any]) -> None:
        h3 = r["by_skeleton_bucket"]["unseen_skeletons_h3"]["exec_acc_pct"]
        syn = r["by_style"]["style_C_synonym"]["exec_acc_pct"]
        print(
            f"  [{name:32s}] overall={r['overall_acc_pct']:5.1f}% {r['overall_ci95']} | "
            f"exec={r['exec_acc_pct']:5.1f}% {r['exec_ci95']} | abs={r['abstain_acc_pct']:5.1f}% "
            f"(fa={r['false_abstain']:2d}, fc={r['false_confident']:2d}) | H3={h3:5.1f}% | syn={syn:5.1f}% | p50={r.get('p50_ms', 0):.1f}ms"
        )

    print(f"=== UNSEALING test_sealed.jsonl ({len(test_rows)} rows across domains {results['domains']}) ===")

    if args.mode in ("local", "all"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bpe_tok = CustomBPETokenizer.load(ROOT / "checkpoints/pilot/bpe_train_only.json")
        el_tok = HFWordPieceWrapper("google/electra-small-discriminator")
        ml_tok = HFWordPieceWrapper("sentence-transformers/all-MiniLM-L6-v2")

        r = eval_p0_sealed(test_rows, schemas, fixtures_map)
        results["models"]["P0_Heuristic_0M"] = r
        _log("P0_Heuristic_0M", r)
        save_now()

        r = eval_direct_sql_sealed(ROOT / "checkpoints/pilot/P1_DirectSQL_30M_Scratch.pt", bpe_tok, test_rows, schemas, fixtures_map, device)
        results["models"]["P1_DirectSQL_28M_Scratch"] = r
        _log("P1_DirectSQL_28M_Scratch", r)
        save_now()

        pt_specs = [
            ("P2_PointerIR_29M_Scratch", ROOT / "checkpoints/pilot/P2_PointerIR_30M_Scratch.pt", bpe_tok, None),
            ("P3b_PointerIR_35M_MiniLM", ROOT / "checkpoints/pilot/P3b_PointerIR_34M_MiniLM.pt", ml_tok, None),
            ("P3a_Before_19M_ELECTRA", ROOT / "checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt", el_tok, None),
            ("P3a_H6_19M_InklingDistill", ROOT / "checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt", el_tok, None),
            ("S1_Scratch_5M_KD", ROOT / "checkpoints/frontier/S1_Scratch_5M_KD.pt", bpe_tok, None),
            ("S2_PrunedEL_9M_KD", ROOT / "checkpoints/frontier/S2_PrunedEL_9M_KD.pt", el_tok, None),
            ("S3_PrunedEL_11M_KD", ROOT / "checkpoints/frontier/S3_PrunedEL_11M_KD.pt", el_tok, None),
            ("S4_PrunedEL_13M_KD", ROOT / "checkpoints/frontier/S4_PrunedEL_13M_KD.pt", el_tok, None),
            ("S4_H7_13M_KD_tau085", ROOT / "checkpoints/h7/S4_H7_13M_KD.pt", el_tok, 0.85),
            ("P3a_H7_19M_tau085", ROOT / "checkpoints/h7/P3a_H7_19M.pt", el_tok, 0.85),
        ]
        for label, ckpt_p, tok, tau in pt_specs:
            r = eval_pytorch_pointer_sealed(ckpt_p, tok, test_rows, schemas, fixtures_map, device, tau=tau)
            results["models"][label] = r
            _log(label, r)
            save_now()

        onnx_specs = [
            ("S2_9M_ONNX_INT8_CPU_10.6MB", ROOT / "checkpoints/onnx_s2_9m", None),
            ("S4_H7_13M_ONNX_INT8_CPU_15.0MB", ROOT / "checkpoints/onnx_s4_h7", 0.85),
            ("P3a_H6_19M_ONNX_INT8_CPU_21.4MB", ROOT / "checkpoints/onnx_p3a_h6", None),
            ("P3a_H7_19M_ONNX_INT8_CPU_21.4MB", ROOT / "checkpoints/onnx_p3a_h7", 0.85),
        ]
        for label, odir, tau in onnx_specs:
            r = eval_onnx_pointer_sealed(odir, el_tok, test_rows, schemas, fixtures_map, tau=tau)
            results["models"][label] = r
            _log(label, r)
            save_now()

    if args.mode in ("inkling", "all"):
        preds_path = ROOT / "data/results/inkling_sealed_test_preds.jsonl"
        r = eval_inkling_sealed(
            test_rows, schemas, fixtures_map, args.base_url, args.model, args.concurrency, preds_path
        )
        results["models"]["Inkling_2_Mini_26.4B"] = r
        _log("Inkling_2_Mini_26.4B", r)
        save_now()

    print(f"\nSaved Final Sealed-Test Capstone results to {out_path}")


if __name__ == "__main__":
    main()
