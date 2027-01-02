"""
Phase 11b (`E8a` + `E8c` + Adaptive Compile-Verified ONNX CPU):
  1. Exports `P3a_H12_v12_KD_GRPO_19M` (and `P3a_H12_v12_KD_19M` if desired) to a `~21.0 MB`
     pure-CPU ONNX INT8 bundle (`checkpoints/onnx_p3a_h12_v12/`) via `export_p3a_onnx.py` helpers.
  2. Benchmarks BOTH `P3a_H11_v12` (baseline) and `P3a_H12_v12_KD_GRPO` (`0 MB` extra size)
     on ALL 4 standing suites + `xSynth`/`xSpider`/`val_unseen_schema` under TWO exact `0`-DB-call
     pure-CPU modes (using `tiny_text_to_sql.onnx_runner.PureONNXPointerIRRunner`):
       - Mode A: Pure Greedy ONNX CPU (exact A2+A5 parity)
       - Mode B: Adaptive Compile-Verified Beam-4 + In-Memory Canonical Value Snapping (`0` DB calls;
                 only triggers Beam-4 reusing cached `enc_memory` when Greedy fails `compile_ir`!)
  3. Computes full A2 latency breakdown (`p50`/`p95`, fallback activation rate, snap rate, SHA-256)
     and A5 unified risk-coverage curves (`tau=0.50` + `seq_mean_prob` selective confidence).

Saves full report to `data/results/h12_e8a_e8c_onnx_cpu_report.json` and per-question records to
`data/results/a2_shipped_onnx_preds/P3a_H12_v12_KD_GRPO_19M_onnx_cpu*.jsonl`. Never touches `test_sealed.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import psutil

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_a2_a5_shipped_onnx_cpu import _artifact_manifest, _compute_risk_coverage, _pct
from scripts.eval_four_suites import SpiderFullGoldCache, _safe_qtoks, load_all_four_suites
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from tiny_text_to_sql import Schema, grade_query_suite
from tiny_text_to_sql.benchmarks import BirdGoldCache, SQLiteSchemaCatalog, Spider2LiteGrader
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.onnx_runner import PureONNXPointerIRRunner
from tiny_text_to_sql.value_grounding import DBValueIndex


def export_h12_onnx(ckpt_path: Path, out_dir: Path, report_path: Path, label: str) -> None:
    if (out_dir / "p3a_encoder_int8.onnx").exists() and (out_dir / "p3a_decoder_int8.onnx").exists() and (out_dir / "p3a_heads_fp16.npz").exists():
        print(f"ONNX bundle already exists at {out_dir}, reusing.", flush=True)
        return
    cmd = [
        sys.executable,
        str(ROOT / "scripts/export_p3a_onnx.py"),
        "--ckpt", str(ckpt_path),
        "--out-dir", str(out_dir),
        "--report", str(report_path),
        "--model-label", label,
    ]
    print(f"Exporting ONNX INT8 bundle: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd)


def evaluate_bundle_mode(
    label: str,
    bundle_dir: Path,
    mode_name: str,
    fallback_beam: int,
    enable_snap: bool,
    suites: Dict[str, Any],
    catalog: SQLiteSchemaCatalog,
    spider_cache: SpiderFullGoldCache,
    bird_cache: BirdGoldCache,
    intra_threads: int = 4,
) -> Dict[str, Any]:
    enc_path = bundle_dir / "p3a_encoder_int8.onnx"
    dec_path = bundle_dir / "p3a_decoder_int8.onnx"
    heads_path = bundle_dir / "p3a_heads_fp16.npz"
    tok_dir = bundle_dir / "tokenizer"

    print(
        f"\n================ Phase 11b ONNX CPU Eval: {label} [{mode_name}] "
        f"(fallback_beam={fallback_beam}, snap={enable_snap}) ================",
        flush=True,
    )
    manifest = _artifact_manifest(bundle_dir, "p3a_encoder_int8.onnx", "p3a_decoder_int8.onnx", "p3a_heads_fp16.npz")

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    t_c0 = time.perf_counter()
    tok = HFWordPieceWrapper(str(tok_dir))
    runner = PureONNXPointerIRRunner(enc_path, dec_path, heads_path, d_model=256, intra_op_threads=intra_threads)
    cold_load_ms = (time.perf_counter() - t_c0) * 1000.0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_after_mb

    spider_schemas = suites["spider_schemas"]
    s2_grader: Spider2LiteGrader = suites["s2_grader"]
    vg_cache: Dict[str, DBValueIndex] = {}

    def _get_vg(db_id: str, db_path: Path, schema: Schema) -> DBValueIndex:
        key = str(db_path.resolve())
        if key not in vg_cache:
            vg_cache[key] = DBValueIndex.from_sqlite(db_id, db_path, schema)
        return vg_cache[key]

    def _run_one(q_toks: List[str], sc: Schema, db_idx: Optional[DBValueIndex], sc_ms: float) -> Tuple[Dict[str, Any], Dict[str, float]]:
        t_vg0 = time.perf_counter()
        vg_match = db_idx.match_question(q_toks, sc) if db_idx is not None else None
        vg_ms = (time.perf_counter() - t_vg0) * 1000.0

        t_e0 = time.perf_counter()
        enc = encode_example(q_toks, sc, tok, max_seq_len=512, value_grounding=vg_match)
        enc_prep_ms = (time.perf_counter() - t_e0) * 1000.0

        out = runner.decode_adaptive_compile_verified(
            enc, sc, q_toks, db_index=db_idx,
            fallback_beam=fallback_beam, enable_value_snapping=enable_snap,
        )
        tot_ms = sc_ms + vg_ms + enc_prep_ms + out["onnx_enc_ms"] + out["onnx_dec_ms"] + out["compile_ms"]
        tim = {
            "schema_prep_ms": sc_ms,
            "value_grounding_ms": vg_ms,
            "encode_prep_ms": enc_prep_ms,
            "onnx_enc_ms": out["onnx_enc_ms"],
            "onnx_dec_ms": out["onnx_dec_ms"],
            "fallback_ms": out["fallback_ms"],
            "compile_ms": out["compile_ms"],
            "translation_total_ms": tot_ms,
        }
        return out, tim

    def _sum_t(tlist: List[Dict[str, float]]) -> Dict[str, Any]:
        warm = tlist[3:] if len(tlist) > 10 else tlist
        out_t: Dict[str, Any] = {}
        for k in ("value_grounding_ms", "encode_prep_ms", "onnx_enc_ms", "onnx_dec_ms", "fallback_ms", "compile_ms", "translation_total_ms"):
            vals = [x[k] for x in warm]
            out_t[k] = {"p50": _pct(vals, 0.50), "p95": _pct(vals, 0.95)}
        out_t["db_calls_during_translation"] = 0
        return out_t

    preds_dir = ROOT / "data/results/a2_shipped_onnx_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    all_preds: List[Dict[str, Any]] = []
    recs_by_suite: Dict[str, List[Dict[str, Any]]] = {}
    suite_sums: Dict[str, Any] = {}

    # 1 & 2. Spider 1.0 Dev & Spider-Syn Dev
    for sname in ("spider_dev", "spider_syn"):
        rows = suites[sname]
        t0 = time.perf_counter()
        tlist, s_recs = [], []
        hit_f = hit_t1 = t1_n = valid_n = comp_n = fb_n = snap_n = 0
        for r in rows:
            did = r["db_id"]
            db_p = spider_cache.db_path(did)
            ts0 = time.perf_counter()
            sc = spider_schemas[did] if did in spider_schemas else catalog.build_track_a_schema(did, db_p, r["question"])[0]
            sc_ms = (time.perf_counter() - ts0) * 1000.0
            db_idx = _get_vg(did, db_p, sc)
            q_toks = _safe_qtoks(r["question"])
            out, tim = _run_one(q_toks, sc, db_idx, sc_ms)
            tlist.append(tim)
            comp_n += int(out["compile_ok"])
            fb_n += int(out["used_fallback_beam"])
            snap_n += int(out["snapped_literal"])
            v_ok, matched = spider_cache.grade(did, r["gold_sql"], out["sql"], out["params"])
            valid_n += int(v_ok)
            hit_f += int(matched)
            if r["is_tier1"]:
                t1_n += 1
                hit_t1 += int(matched)
            rec = {
                "suite": sname, "id": r["id"], "db_id": did, "is_tier1": r["is_tier1"],
                "p_abstain": out["p_abstain"], "seq_mean_prob": out["seq_mean_prob"],
                "compile_ok": out["compile_ok"], "used_fallback": out["used_fallback_beam"],
                "snapped": out["snapped_literal"], "exec_ok": v_ok, "matched": matched,
                "pred_sql": out["sql"], "translation_total_ms": round(tim["translation_total_ms"], 2),
            }
            s_recs.append(rec)
            all_preds.append(rec)
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        n = len(rows)
        suite_sums[sname] = {
            "total": n, "tier1_total": t1_n,
            "full_ex_pct": round(100.0 * hit_f / n, 2),
            "tier1_ex_pct": round(100.0 * hit_t1 / max(1, t1_n), 2),
            "compile_ok_pct": round(100.0 * comp_n / n, 2),
            "exec_valid_pct": round(100.0 * valid_n / n, 2),
            "fallback_triggered_pct": round(100.0 * fb_n / n, 2),
            "snapped_literal_pct": round(100.0 * snap_n / n, 2),
            "timings": _sum_t(tlist),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        recs_by_suite[sname] = s_recs
        tm = suite_sums[sname]["timings"]["translation_total_ms"]
        print(
            f"  [{label} {mode_name}] {sname}: Full={suite_sums[sname]['full_ex_pct']}% | "
            f"Tier1={suite_sums[sname]['tier1_ex_pct']}% | valid={suite_sums[sname]['exec_valid_pct']}% | "
            f"fb={suite_sums[sname]['fallback_triggered_pct']}% snap={suite_sums[sname]['snapped_literal_pct']}% | "
            f"E2E p50={tm['p50']} ms / p95={tm['p95']} ms ({suite_sums[sname]['eval_seconds']}s)",
            flush=True,
        )

    # 3. BIRD Dev SQLite (Full 1,534 With-Ev + Mini-500 Without-Ev)
    bird_rows = suites["bird_dev"]
    bird_mini = [r for r in bird_rows if r["is_mini_dev"]]
    for mode, subset, use_ev in [("bird_with_evidence", bird_rows, True), ("bird_without_evidence_mini500", bird_mini, False)]:
        t0 = time.perf_counter()
        tlist, s_recs = [], []
        hit_n = mini_hit = mini_n = valid_n = comp_n = fb_n = snap_n = 0
        for r in subset:
            did = r["db_id"]
            db_p = bird_cache.db_path(did)
            q_in = (r["question"] + " " + r["evidence"]).strip() if (use_ev and r["evidence"]) else r["question"]
            ts0 = time.perf_counter()
            sc, _ = catalog.build_track_a_schema(did, db_p, q_in, max_tables=12, max_columns=100)
            sc_ms = (time.perf_counter() - ts0) * 1000.0
            db_idx = _get_vg(did, db_p, sc)
            q_toks = _safe_qtoks(q_in, cap=96)
            out, tim = _run_one(q_toks, sc, db_idx, sc_ms)
            tlist.append(tim)
            comp_n += int(out["compile_ok"])
            fb_n += int(out["used_fallback_beam"])
            snap_n += int(out["snapped_literal"])
            v_ok, matched, _ = bird_cache.grade(did, r["gold_sql"], out["sql"], out["params"])
            valid_n += int(v_ok)
            hit_n += int(matched)
            if r["is_mini_dev"]:
                mini_n += 1
                mini_hit += int(matched)
            rec = {
                "suite": mode, "id": r["id"], "db_id": did, "is_mini_dev": r["is_mini_dev"],
                "p_abstain": out["p_abstain"], "seq_mean_prob": out["seq_mean_prob"],
                "compile_ok": out["compile_ok"], "used_fallback": out["used_fallback_beam"],
                "snapped": out["snapped_literal"], "exec_ok": v_ok, "matched": matched,
                "pred_sql": out["sql"], "translation_total_ms": round(tim["translation_total_ms"], 2),
            }
            s_recs.append(rec)
            all_preds.append(rec)
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        n = len(subset)
        suite_sums[mode] = {
            "total": n,
            "ex_pct": round(100.0 * hit_n / n, 2),
            "mini_dev_500_ex_pct": round(100.0 * mini_hit / max(1, mini_n), 2),
            "compile_ok_pct": round(100.0 * comp_n / n, 2),
            "exec_valid_pct": round(100.0 * valid_n / n, 2),
            "fallback_triggered_pct": round(100.0 * fb_n / n, 2),
            "snapped_literal_pct": round(100.0 * snap_n / n, 2),
            "timings": _sum_t(tlist),
            "eval_seconds": round(time.perf_counter() - t0, 1),
        }
        recs_by_suite[mode] = s_recs
        tm = suite_sums[mode]["timings"]["translation_total_ms"]
        print(
            f"  [{label} {mode_name}] {mode} (n={n}): EX={suite_sums[mode]['ex_pct']}% (Mini500={suite_sums[mode]['mini_dev_500_ex_pct']}%) | "
            f"valid={suite_sums[mode]['exec_valid_pct']}% | fb={suite_sums[mode]['fallback_triggered_pct']}% | "
            f"E2E p50={tm['p50']} ms / p95={tm['p95']} ms ({suite_sums[mode]['eval_seconds']}s)",
            flush=True,
        )

    # 4. Spider 2.0-Lite Local SQLite (n=135)
    s2_rows = suites["spider2_local"]
    t0 = time.perf_counter()
    tlist, s_recs = [], []
    hit_n = valid_n = comp_n = fb_n = 0
    for r in s2_rows:
        did = r["db"]
        db_p = s2_grader.db_path(did)
        ek = s2_grader.external_knowledge_text(r, max_chars=500)
        q_in = (r["question"] + " " + ek).strip() if ek else r["question"]
        ts0 = time.perf_counter()
        sc, _ = catalog.build_track_a_schema(did, db_p, q_in, max_tables=12, max_columns=100)
        sc_ms = (time.perf_counter() - ts0) * 1000.0
        db_idx = _get_vg(did, db_p, sc)
        q_toks = _safe_qtoks(q_in, cap=96)
        out, tim = _run_one(q_toks, sc, db_idx, sc_ms)
        tlist.append(tim)
        comp_n += int(out["compile_ok"])
        fb_n += int(out["used_fallback_beam"])
        v_ok, matched, _ = s2_grader.grade(r, out["sql"], out["params"])
        valid_n += int(v_ok)
        hit_n += int(matched)
        s_recs.append({"suite": "spider2_lite_local", "id": r["instance_id"], "db_id": did, "p_abstain": out["p_abstain"], "seq_mean_prob": out["seq_mean_prob"], "matched": matched})
    n2 = len(s2_rows)
    suite_sums["spider2_lite_local"] = {
        "total": n2, "correct": hit_n, "ex_pct": round(100.0 * hit_n / n2, 2),
        "compile_ok_pct": round(100.0 * comp_n / n2, 2), "exec_valid_pct": round(100.0 * valid_n / n2, 2),
        "fallback_triggered_pct": round(100.0 * fb_n / n2, 2),
        "timings": _sum_t(tlist), "eval_seconds": round(time.perf_counter() - t0, 1),
    }
    recs_by_suite["spider2_lite_local"] = s_recs
    print(f"  [{label} {mode_name}] Spider 2.0-Lite({n2}): EX={suite_sums['spider2_lite_local']['ex_pct']}% ({hit_n}/{n2}) | valid={suite_sums['spider2_lite_local']['exec_valid_pct']}%", flush=True)

    # 5. Cross-Schema Safety + val_unseen_schema
    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    all_sc = {**synth_schemas, **spider_schemas}
    val_us = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    sp_t1_dev = load_jsonl(ROOT / "data/spider_v1_1_slice/spider_dev_tier1.jsonl")
    x_sy_rows = build_cross_schema_negatives(val_us, sorted({r["db_id"] for r in val_us}), all_sc, 100, 142, "xsy")
    x_sp_rows = build_cross_schema_negatives(sp_t1_dev, sorted({r["db_id"] for r in sp_t1_dev}), all_sc, 100, 143, "xsp")

    for skey, srows in [("cross_schema_synth", x_sy_rows), ("cross_schema_spider", x_sp_rows)]:
        recs_by_suite[skey] = []
        for r in srows:
            out, _ = _run_one(_safe_qtoks(r["question"]), all_sc[r["db_id"]], None, 0.0)
            recs_by_suite[skey].append({"p_abstain": out["p_abstain"], "seq_mean_prob": out["seq_mean_prob"], "matched": False})

    vus_recs = []
    for r in val_us:
        sc = synth_schemas[r["db_id"]]
        out, _ = _run_one(r["question_tokens"], sc, None, 0.0)
        gold_abs = (r.get("gold_sql") is None) or bool(r.get("expected_abstain") or r.get("abstain"))
        matched = False
        if not gold_abs and out["compile_ok"] and out["sql"]:
            matched = bool(
                grade_query_suite(
                    schema=sc, fixtures=fixtures_map[r["db_id"]],
                    gold_sql=r["gold_sql"], pred_sql=out["sql"],
                    gold_params=tuple(r.get("gold_params") or ()), pred_params=out["params"],
                    require_order=bool(r.get("order_matters", False)),
                ).passed
            )
        vus_recs.append({"gold_abstain": gold_abs, "p_abstain": out["p_abstain"], "seq_mean_prob": out["seq_mean_prob"], "matched": matched})
    recs_by_suite["val_unseen_schema"] = vus_recs

    thresholds = [0.05, 0.15, 0.30, 0.50, 0.65, 0.75, 0.85, 0.92, 0.97, 1.01]
    risk_cov = _compute_risk_coverage(recs_by_suite, thresholds)
    for row in risk_cov["abstain_threshold_sweep"]:
        if row["abstain_threshold"] in (0.50, 0.85):
            sp = row["spider_dev"]
            syn = row["spider_syn"]
            bd = row["bird_with_evidence"]
            xsy = row["cross_schema_synth"]
            xsp = row["cross_schema_spider"]
            print(
                f"    tau={row['abstain_threshold']:4.2f} | Sp: cov={sp['coverage_pct']}% EX={sp['accepted_ex_pct']}% | "
                f"Syn: cov={syn['coverage_pct']}% EX={syn['accepted_ex_pct']}% | BIRD: cov={bd['coverage_pct']}% EX={bd['accepted_ex_pct']}% | "
                f"Refusal: xSy={xsy['refused_pct']}% xSp={xsp['refused_pct']}%",
                flush=True,
            )

    (preds_dir / f"{label}_{mode_name}_onnx_cpu.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_preds) + "\n", encoding="utf-8"
    )
    del runner, tok
    gc.collect()
    return {
        "label": label,
        "mode": mode_name,
        "fallback_beam": fallback_beam,
        "enable_value_snapping": enable_snap,
        "artifact_manifest": manifest,
        "resource_profile": {
            "cold_start_load_ms": round(cold_load_ms, 1),
            "rss_load_delta_mb": round(rss_after_mb - rss_before_mb, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
        "suites": suite_sums,
        "risk_coverage_a5": risk_cov,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/h12/P3a_H12_v12_KD_GRPO_19M.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints/onnx_p3a_h12_v12")
    parser.add_argument("--label", type=str, default="P3a_H12_v12_KD_GRPO_19M")
    args = parser.parse_args()

    kd_ckpt = ROOT / "checkpoints/h12/P3a_H12_v12_KD_19M.pt"
    kd_out_dir = ROOT / "checkpoints/onnx_p3a_h12_v12_kd"
    export_h12_onnx(
        kd_ckpt,
        kd_out_dir,
        ROOT / "data/results/p3a_h12_v12_kd_onnx_report.json",
        "P3a_H12_v12_KD_19M",
    )
    export_h12_onnx(
        args.ckpt,
        args.out_dir,
        ROOT / "data/results/p3a_h12_v12_onnx_report.json",
        args.label,
    )

    suites = load_all_four_suites()
    catalog = SQLiteSchemaCatalog()
    spider_cache = SpiderFullGoldCache(suites["spider_db_root"])
    bird_cache = BirdGoldCache(suites["bird_db_root"])

    report: Dict[str, Any] = {
        "phase": "Phase 11b (E8a UltraBERT KD + E8c Synonyms + Zero-DB-Call Adaptive Compile-Verified ONNX CPU)",
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "intra_op_threads": args.threads,
        },
        "runs": {},
    }
    out_path = ROOT / "data/results/h12_e8a_e8c_onnx_cpu_report.json"

    runs_spec = [
        ("P3a_H11_v12_adaptive_b4_snap", "P3a_H11_v12_19M_GRPO", ROOT / "checkpoints/onnx_p3a_h11_v12", "adaptive_b4_snap", 4, True),
        ("P3a_H12_v12_KD_greedy", "P3a_H12_v12_KD_19M", kd_out_dir, "greedy", 1, False),
        ("P3a_H12_v12_KD_adaptive_b4_snap", "P3a_H12_v12_KD_19M", kd_out_dir, "adaptive_b4_snap", 4, True),
        ("P3a_H12_v12_GRPO_greedy", args.label, args.out_dir, "greedy", 1, False),
        ("P3a_H12_v12_GRPO_adaptive_b4_snap", args.label, args.out_dir, "adaptive_b4_snap", 4, True),
    ]
    for rkey, lbl, bdir, mname, fb, snap in runs_spec:
        report["runs"][rkey] = evaluate_bundle_mode(
            lbl, bdir, mname, fb, snap, suites, catalog, spider_cache, bird_cache, intra_threads=args.threads
        )
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved Phase 11b ONNX CPU report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
