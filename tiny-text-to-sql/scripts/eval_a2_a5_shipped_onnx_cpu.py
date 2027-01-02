"""
Phase 11 (`A2` + `A5`): Single-Artifact End-to-End ONNX CPU Benchmark & Unified Risk-Coverage Calibration.

Directly satisfies AUDIT.md A2 and A5:
  - Evaluates the EXACT shipped pure-CPU ONNX artifacts (`P3a_H11_v12_19M_GRPO` 20.96 MB INT8 and
    `M4_UltraBERT_v12_150M_GRPO` 104.29 MB W4A32+Emb4) on IDENTICAL question IDs across:
      1. Official Spider 1.0 Dev (Full n=1,034 & Tier-1 n=583)
      2. Official Spider-Syn Dev (Full n=1,034 & Tier-1 n=570)
      3. Official BIRD Dev SQLite (Full n=1,534 With-Ev + Mini-500 Without-Ev)
      4. Official Spider 2.0-Lite Local SQLite (n=135 stress test)
      5. Cross-Schema Refusal (`xSynth` n=100, `xSpider` n=100) + `val_unseen_schema` (n=300: 246 exec + 54 refusals)
  - Logs SHA-256 checksums, exact file sizes, hardware/runtime versions, cold-start load time, peak RSS MB,
    one-time DB value-index build time, DB calls/query (0 for greedy translation), and warm p50/p95
    end-to-end latency broken down by stage:
      schema_prep + value_grounding + encode_tokenize + onnx_enc + onnx_dec + compile = translation_total_ms
    (strictly separated from final SQLite execution grading).
  - Records step-0 `p_abstain` and sequence confidence (`seq_mean_prob`) on every query in ONE pass to compute
    exact Risk-Coverage curves (A5) at unified operating thresholds (solving the F3 1.01 vs 0.85 mismatch!).

Saves full report to `data/results/a2_a5_shipped_onnx_cpu_report.json` and per-question records to
`data/results/a2_shipped_onnx_preds/<model>.jsonl`. Never touches `test_sealed.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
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

from scripts.eval_four_suites import SpiderFullGoldCache, _safe_qtoks, load_all_four_suites
from scripts.export_p3a_onnx import ONNXPointerIRRunner
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from tiny_text_to_sql import (
    PointerIRGrammarMask,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
)
from tiny_text_to_sql.benchmarks import BirdGoldCache, SQLiteSchemaCatalog, Spider2LiteGrader
from tiny_text_to_sql.models.encoding import FIXED_IR_TO_ID, build_action_space, encode_example
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.split_guard import sha256_file
from tiny_text_to_sql.value_grounding import DBValueIndex


def _pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(float(s[idx]), 2)


def _decode_with_risk(
    runner: ONNXPointerIRRunner,
    encoded: Any,
    schema: Schema,
    num_q_tokens: int,
    max_steps: int = 88,
) -> Dict[str, Any]:
    """
    Greedy constrained ONNX CPU decoding that ALWAYS computes the non-abstain sequence
    while recording exact step-0 abstention probabilities (`p_abstain`, `p_oos`, `p_ambig`)
    and greedy sequence confidence (`seq_mean_prob`, `seq_min_prob`) so any unified
    risk-coverage threshold can be evaluated offline with zero extra forward passes.
    """
    t0 = time.perf_counter()
    inp_ids = np.array([encoded.input_ids], dtype=np.int64)
    rel_ids = np.array([encoded.rel_matrix], dtype=np.int64)
    attn_mask = np.ones_like(inp_ids, dtype=np.int64)

    enc_memory = runner.enc_sess.run(
        None,
        {"input_ids": inp_ids, "rel_ids": rel_ids, "attention_mask": attn_mask},
    )[0]
    t_enc = (time.perf_counter() - t0) * 1000.0

    t_dec0 = time.perf_counter()
    enc_h = enc_memory[0]
    h_tables = enc_h[np.array(encoded.t_anchor_pos, dtype=np.int64)]
    h_cols = enc_h[np.array(encoded.c_anchor_pos, dtype=np.int64)]
    h_q = enc_h[np.array(encoded.q_anchor_pos, dtype=np.int64)]
    if encoded.fk_pairs:
        ff = np.array([p[0] for p in encoded.fk_pairs], dtype=np.int64)
        ft = np.array([p[1] for p in encoded.fk_pairs], dtype=np.int64)
        h_fks = runner._lin(np.concatenate([enc_h[ff], enc_h[ft]], axis=-1), "fk_combine")
    else:
        h_fks = np.zeros((0, runner.d_model), dtype=np.float32)

    in_parts = [
        runner.w["ir_emb.weight"],
        runner._lin(h_tables, "table_in_proj"),
        runner._lin(h_cols, "col_in_proj"),
    ]
    if h_fks.shape[0] > 0:
        in_parts.append(h_fks)
    in_parts.append(runner._lin(h_q, "span_in_proj"))
    action_in_bank = np.concatenate(in_parts, axis=0).astype(np.float32)

    schema_parts = [h_tables, h_cols] + ([h_fks] if h_fks.shape[0] > 0 else [])
    schema_k = runner._lin(np.concatenate(schema_parts, axis=0), "ptr_k")
    span_k = runner._lin(h_q, "span_k")

    ir_v = int(runner.w["ir_emb.weight"].shape[0])
    allow_v12 = ir_v > 54
    eff_max_steps = max(max_steps, 88) if allow_v12 else min(max_steps, 48)
    action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=ir_v)
    mask = PointerIRGrammarMask(schema, num_q_tokens, type_constrained=True, allow_v12=allow_v12)

    prefix_toks = ["<BOS>"]
    prefix_ids = [FIXED_IR_TO_ID["<BOS>"]]
    p_oos = 0.0
    p_ambig = 0.0
    p_abstain = 0.0
    step_logprobs: List[float] = []

    for step in range(eff_max_steps):
        allowed = mask.allowed_tokens(prefix_toks)
        if not allowed:
            break
        dec_in = action_in_bank[np.array(prefix_ids, dtype=np.int64)][None, :, :]
        dec_h = runner.dec_sess.run(None, {"dec_in": dec_in, "enc_memory": enc_memory})[0][0, -1:]

        fixed_logits = runner._lin(dec_h, "ir_out")[0]
        schema_logits = (runner._lin(dec_h, "ptr_q") @ schema_k.T)[0] * runner.scale
        span_logits = (runner._lin(dec_h, "span_q") @ span_k.T)[0] * runner.scale
        logits = np.concatenate([fixed_logits, schema_logits, span_logits], axis=0)

        allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
        masked = np.full_like(logits, -np.inf, dtype=np.float32)
        masked[allowed_ids] = logits[allowed_ids]

        m_max = float(np.max(masked))
        exps = np.exp(masked - m_max)
        probs = exps / float(np.sum(exps))

        if step == 0:
            oos_id = action_space.tok_to_id.get("<ABSTAIN_OOS>")
            amb_id = action_space.tok_to_id.get("<ABSTAIN_AMBIG>")
            p_oos = float(probs[oos_id]) if (oos_id is not None and "<ABSTAIN_OOS>" in allowed) else 0.0
            p_ambig = float(probs[amb_id]) if (amb_id is not None and "<ABSTAIN_AMBIG>" in allowed) else 0.0
            p_abstain = p_oos + p_ambig
            # Force non-abstain generation so we have the exact SQL + confidence at every tau
            for tok_a in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>"):
                if tok_a in allowed:
                    masked[action_space.tok_to_id[tok_a]] = -np.inf
            m_max2 = float(np.max(masked))
            exps2 = np.exp(masked - m_max2)
            probs_exec = exps2 / float(np.sum(exps2))
            next_id = int(np.argmax(masked))
            step_logprobs.append(math.log(max(float(probs_exec[next_id]), 1e-12)))
        else:
            next_id = int(np.argmax(masked))
            step_logprobs.append(math.log(max(float(probs[next_id]), 1e-12)))

        next_tok = action_space.id_to_tok[next_id]
        prefix_ids.append(next_id)
        prefix_toks.append(next_tok)
        if next_tok == "<EOS>":
            break

    t_dec = (time.perf_counter() - t_dec0) * 1000.0
    seq_mean_prob = math.exp(sum(step_logprobs) / max(1, len(step_logprobs)))
    seq_min_prob = math.exp(min(step_logprobs)) if step_logprobs else 0.0
    return {
        "tokens": prefix_toks,
        "p_abstain": round(p_abstain, 6),
        "p_oos": round(p_oos, 6),
        "p_ambig": round(p_ambig, 6),
        "abstain_label": "<ABSTAIN_OOS>" if p_oos >= p_ambig else "<ABSTAIN_AMBIG>",
        "seq_mean_prob": round(seq_mean_prob, 6),
        "seq_min_prob": round(seq_min_prob, 6),
        "onnx_enc_ms": t_enc,
        "onnx_dec_ms": t_dec,
    }


def _compile_tokens(tokens: List[str], schema: Schema, q_toks: List[str]) -> Tuple[Optional[str], Tuple[Any, ...], bool, Optional[str], float]:
    t0 = time.perf_counter()
    try:
        ir = parse_ir(tokens)
        comp = compile_ir(ir, schema, q_toks)
        ms = (time.perf_counter() - t0) * 1000.0
        if comp.abstained or not comp.sql:
            return None, (), False, "abstained_or_empty", ms
        return comp.sql, tuple(comp.params), True, None, ms
    except Exception as exc:  # noqa: BLE001
        return None, (), False, f"compile_err:{type(exc).__name__}", (time.perf_counter() - t0) * 1000.0


def _artifact_manifest(bundle_dir: Path, enc_name: str, dec_name: str, heads_name: str) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    tot_bytes = 0
    for name in (enc_name, dec_name, heads_name):
        p = bundle_dir / name
        sz = p.stat().st_size
        tot_bytes += sz
        files[name] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 2), "sha256": sha256_file(p)}
    tok_dir = bundle_dir / "tokenizer"
    tok_bytes = 0
    for p in sorted(tok_dir.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            tok_bytes += sz
            files[f"tokenizer/{p.name}"] = {"bytes": sz, "mb": round(sz / (1024 * 1024), 3), "sha256": sha256_file(p)}
    tot_bytes += tok_bytes
    return {
        "bundle_dir": str(bundle_dir.relative_to(ROOT)),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / (1024 * 1024), 2),
        "tokenizer_mb": round(tok_bytes / (1024 * 1024), 2),
        "files": files,
    }


def _compute_risk_coverage(
    records_by_suite: Dict[str, List[Dict[str, Any]]],
    thresholds: Sequence[float],
) -> Dict[str, Any]:
    """
    A5: Unified single-threshold risk-coverage sweep across valid suites (Spider, Syn, BIRD)
    and invalid/refusal suites (xSynth, xSpider, val_unseen_schema).
    Also computes a combined `(p_abstain < 0.85 AND seq_mean_prob >= tau_conf)` selective-prediction curve!
    """
    abstain_curve: List[Dict[str, Any]] = []
    for tau in thresholds:
        entry: Dict[str, Any] = {"abstain_threshold": tau}
        for sname in ("spider_dev", "spider_syn", "bird_with_evidence", "bird_without_evidence_mini500"):
            recs = records_by_suite.get(sname, [])
            if not recs:
                continue
            n = len(recs)
            acc = [r for r in recs if r["p_abstain"] < tau]
            n_acc = len(acc)
            hits_acc = sum(1 for r in acc if r["matched"])
            entry[sname] = {
                "total": n,
                "answered": n_acc,
                "coverage_pct": round(100.0 * n_acc / n, 2),
                "false_refusal_pct": round(100.0 * (n - n_acc) / n, 2),
                "accepted_ex_pct": round(100.0 * hits_acc / max(1, n_acc), 2),
                "overall_ex_pct": round(100.0 * hits_acc / n, 2),
            }
        for sname in ("cross_schema_synth", "cross_schema_spider"):
            recs = records_by_suite.get(sname, [])
            if not recs:
                continue
            n = len(recs)
            ref = sum(1 for r in recs if r["p_abstain"] >= tau)
            entry[sname] = {
                "total": n,
                "refused": ref,
                "refused_pct": round(100.0 * ref / n, 1),
                "false_accept_pct": round(100.0 * (n - ref) / n, 1),
            }
        # Mixed val_unseen_schema (246 executable + 54 true refusals)
        vus = records_by_suite.get("val_unseen_schema", [])
        if vus:
            v_exec = [r for r in vus if not r["gold_abstain"]]
            v_ref = [r for r in vus if r["gold_abstain"]]
            ans_exec = [r for r in v_exec if r["p_abstain"] < tau]
            hits_exec = sum(1 for r in ans_exec if r["matched"])
            ok_ref = sum(1 for r in v_ref if r["p_abstain"] >= tau)
            entry["val_unseen_schema"] = {
                "exec_coverage_pct": round(100.0 * len(ans_exec) / max(1, len(v_exec)), 2),
                "accepted_exec_ex_pct": round(100.0 * hits_exec / max(1, len(ans_exec)), 2),
                "true_refusal_recall_pct": round(100.0 * ok_ref / max(1, len(v_ref)), 2),
                "overall_acc_pct": round(100.0 * (hits_exec + ok_ref) / len(vus), 2),
            }
        abstain_curve.append(entry)

    # Selective prediction curve: hold p_abstain < 0.85 and sweep sequence mean probability gate
    conf_curve: List[Dict[str, Any]] = []
    for c_thr in (0.0, 0.50, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97):
        row: Dict[str, Any] = {"abstain_threshold": 0.85, "min_seq_mean_prob": c_thr}
        for sname in ("spider_dev", "spider_syn", "bird_with_evidence"):
            recs = records_by_suite.get(sname, [])
            if not recs:
                continue
            n = len(recs)
            acc = [r for r in recs if (r["p_abstain"] < 0.85 and r["seq_mean_prob"] >= c_thr)]
            hits = sum(1 for r in acc if r["matched"])
            row[sname] = {
                "answered": len(acc),
                "coverage_pct": round(100.0 * len(acc) / n, 2),
                "accepted_ex_pct": round(100.0 * hits / max(1, len(acc)), 2),
                "accepted_error_pct": round(100.0 * (len(acc) - hits) / max(1, len(acc)), 2),
                "overall_ex_pct": round(100.0 * hits / n, 2),
            }
        conf_curve.append(row)

    return {"abstain_threshold_sweep": abstain_curve, "selective_confidence_sweep": conf_curve}


def evaluate_artifact(
    spec: Dict[str, Any],
    suites: Dict[str, Any],
    catalog: SQLiteSchemaCatalog,
    spider_cache: SpiderFullGoldCache,
    bird_cache: BirdGoldCache,
    four_suite_ref: Dict[str, Any],
    intra_threads: int = 4,
) -> Dict[str, Any]:
    label = spec["label"]
    bundle_dir = ROOT / spec["bundle_dir"]
    enc_path = bundle_dir / spec["enc_file"]
    dec_path = bundle_dir / spec["dec_file"]
    heads_path = bundle_dir / spec["heads_file"]
    tok_dir = bundle_dir / "tokenizer"

    print(f"\n================ Phase 11 (A2+A5) Shipped ONNX CPU Eval: {label} ================", flush=True)
    manifest = _artifact_manifest(bundle_dir, spec["enc_file"], spec["dec_file"], spec["heads_file"])
    print(f"  Bundle: {manifest['total_mb']} MB | {bundle_dir.name}", flush=True)

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    t_cold0 = time.perf_counter()
    tok = HFWordPieceWrapper(str(tok_dir))
    runner = ONNXPointerIRRunner(enc_path, dec_path, heads_path, d_model=spec["d_model"], intra_op_threads=intra_threads)
    cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0
    rss_loaded_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_loaded_mb

    max_seq_len = spec["max_seq_len"]
    spider_db_root = suites["spider_db_root"]
    spider_schemas = suites["spider_schemas"]
    bird_db_root = suites["bird_db_root"]
    s2_grader: Spider2LiteGrader = suites["s2_grader"]

    # Cache DBValueIndex once per SQLite DB and record real one-time index build cost
    vg_cache: Dict[str, DBValueIndex] = {}
    vg_build_ms_by_db: Dict[str, float] = {}

    def _get_vg(db_id: str, db_path: Path, schema: Schema) -> DBValueIndex:
        key = str(db_path.resolve())
        if key not in vg_cache:
            ti = time.perf_counter()
            vg_cache[key] = DBValueIndex.from_sqlite(db_id, db_path, schema)
            vg_build_ms_by_db[db_id] = round((time.perf_counter() - ti) * 1000.0, 2)
        return vg_cache[key]

    def _run_one(
        q_toks: List[str],
        schema: Schema,
        db_idx: Optional[DBValueIndex],
        schema_prep_ms: float,
    ) -> Tuple[Dict[str, Any], Optional[str], Tuple[Any, ...], bool, Optional[str], Dict[str, float]]:
        t_vg0 = time.perf_counter()
        vg_match = db_idx.match_question(q_toks, schema) if db_idx is not None else None
        vg_ms = (time.perf_counter() - t_vg0) * 1000.0

        t_e0 = time.perf_counter()
        enc = encode_example(q_toks, schema, tok, max_seq_len=max_seq_len, value_grounding=vg_match)
        enc_prep_ms = (time.perf_counter() - t_e0) * 1000.0

        dec_out = _decode_with_risk(runner, enc, schema, len(q_toks))
        sql, params, comp_ok, comp_err, comp_ms = _compile_tokens(dec_out["tokens"], schema, q_toks)
        tot_ms = schema_prep_ms + vg_ms + enc_prep_ms + dec_out["onnx_enc_ms"] + dec_out["onnx_dec_ms"] + comp_ms
        timings = {
            "schema_prep_ms": schema_prep_ms,
            "value_grounding_ms": vg_ms,
            "encode_prep_ms": enc_prep_ms,
            "onnx_enc_ms": dec_out["onnx_enc_ms"],
            "onnx_dec_ms": dec_out["onnx_dec_ms"],
            "compile_ms": comp_ms,
            "translation_total_ms": tot_ms,
        }
        return dec_out, sql, params, comp_ok, comp_err, timings

    def _summarize_timings(tlist: List[Dict[str, float]]) -> Dict[str, Any]:
        # Skip first 3 warm-up queries when computing warm p50/p95
        warm = tlist[3:] if len(tlist) > 10 else tlist
        out_t: Dict[str, Any] = {}
        for k in ("schema_prep_ms", "value_grounding_ms", "encode_prep_ms", "onnx_enc_ms", "onnx_dec_ms", "compile_ms", "translation_total_ms"):
            vals = [x[k] for x in warm]
            out_t[k] = {"p50": _pct(vals, 0.50), "p95": _pct(vals, 0.95)}
        out_t["db_calls_during_translation"] = 0
        return out_t

    preds_dir = ROOT / "data/results/a2_shipped_onnx_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    all_pred_records: List[Dict[str, Any]] = []
    records_by_suite: Dict[str, List[Dict[str, Any]]] = {}
    suite_summaries: Dict[str, Any] = {}

    # --- 1 & 2. Spider 1.0 Dev & Spider-Syn Dev (Full n=1,034 & Tier-1 n=583/570) ---
    for sname in ("spider_dev", "spider_syn"):
        rows = suites[sname]
        t_s0 = time.perf_counter()
        tlist: List[Dict[str, float]] = []
        s_recs: List[Dict[str, Any]] = []
        hit_full = hit_t1 = t1_n = valid_n = comp_ok_n = 0

        for r in rows:
            did = r["db_id"]
            db_p = spider_cache.db_path(did)
            ts0 = time.perf_counter()
            if did in spider_schemas:
                sc = spider_schemas[did]
            else:
                sc, _ = catalog.build_track_a_schema(did, db_p, r["question"], max_tables=12, max_columns=100)
            sc_ms = (time.perf_counter() - ts0) * 1000.0
            db_idx = _get_vg(did, db_p, sc)
            q_toks = _safe_qtoks(r["question"])
            dec_out, sql, params, comp_ok, comp_err, tim = _run_one(q_toks, sc, db_idx, sc_ms)
            tlist.append(tim)
            if comp_ok:
                comp_ok_n += 1
            v_ok, matched = spider_cache.grade(did, r["gold_sql"], sql, params)
            valid_n += int(v_ok)
            hit_full += int(matched)
            if r["is_tier1"]:
                t1_n += 1
                hit_t1 += int(matched)
            rec = {
                "suite": sname,
                "id": r["id"],
                "db_id": did,
                "is_tier1": r["is_tier1"],
                "p_abstain": dec_out["p_abstain"],
                "seq_mean_prob": dec_out["seq_mean_prob"],
                "compile_ok": comp_ok,
                "exec_ok": v_ok,
                "matched": matched,
                "pred_sql": sql,
                "translation_total_ms": round(tim["translation_total_ms"], 2),
                "err": comp_err,
            }
            s_recs.append(rec)
            all_pred_records.append(rec)

        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        n = len(rows)
        ref_m = four_suite_ref["models"].get(label, {}).get(sname, {})
        pt_full = ref_m.get("full_greedy_ex_pct")
        pt_t1 = ref_m.get("tier1_greedy_ex_pct")
        full_ex = round(100.0 * hit_full / n, 2)
        t1_ex = round(100.0 * hit_t1 / max(1, t1_n), 2)
        suite_summaries[sname] = {
            "total": n,
            "tier1_total": t1_n,
            "full_ex_pct": full_ex,
            "tier1_ex_pct": t1_ex,
            "pytorch_greedy_full_ex_pct": pt_full,
            "delta_vs_pytorch_greedy_full_pp": round(full_ex - pt_full, 2) if pt_full is not None else None,
            "pytorch_greedy_tier1_ex_pct": pt_t1,
            "delta_vs_pytorch_greedy_tier1_pp": round(t1_ex - pt_t1, 2) if pt_t1 is not None else None,
            "compile_ok_pct": round(100.0 * comp_ok_n / n, 2),
            "exec_valid_pct": round(100.0 * valid_n / n, 2),
            "timings": _summarize_timings(tlist),
            "eval_seconds": round(time.perf_counter() - t_s0, 1),
        }
        records_by_suite[sname] = s_recs
        tm = suite_summaries[sname]["timings"]["translation_total_ms"]
        print(
            f"  [{label} ONNX CPU] {sname}: Full={full_ex}% (vs PT {pt_full}%) | Tier1={t1_ex}% (vs PT {pt_t1}%) | "
            f"valid={suite_summaries[sname]['exec_valid_pct']}% | E2E p50={tm['p50']} ms / p95={tm['p95']} ms ({suite_summaries[sname]['eval_seconds']}s)",
            flush=True,
        )

    # --- 3. BIRD Dev SQLite (Full n=1,534 With-Ev & Mini-500 Without-Ev) ---
    bird_rows = suites["bird_dev"]
    bird_mini = [r for r in bird_rows if r["is_mini_dev"]]
    for mode, subset, use_ev in [("bird_with_evidence", bird_rows, True), ("bird_without_evidence_mini500", bird_mini, False)]:
        t_s0 = time.perf_counter()
        tlist = []
        s_recs = []
        hit_n = mini_hit = mini_n = valid_n = comp_ok_n = pruned_n = 0

        for r in subset:
            did = r["db_id"]
            db_p = bird_cache.db_path(did)
            q_in = (r["question"] + " " + r["evidence"]).strip() if (use_ev and r["evidence"]) else r["question"]
            ts0 = time.perf_counter()
            sc, pruned = catalog.build_track_a_schema(did, db_p, q_in, max_tables=12, max_columns=100)
            sc_ms = (time.perf_counter() - ts0) * 1000.0
            if pruned:
                pruned_n += 1
            db_idx = _get_vg(did, db_p, sc)
            q_toks = _safe_qtoks(q_in, cap=96)
            dec_out, sql, params, comp_ok, comp_err, tim = _run_one(q_toks, sc, db_idx, sc_ms)
            tlist.append(tim)
            if comp_ok:
                comp_ok_n += 1
            v_ok, matched, _ = bird_cache.grade(did, r["gold_sql"], sql, params)
            valid_n += int(v_ok)
            hit_n += int(matched)
            if r["is_mini_dev"]:
                mini_n += 1
                mini_hit += int(matched)
            rec = {
                "suite": mode,
                "id": r["id"],
                "db_id": did,
                "is_mini_dev": r["is_mini_dev"],
                "p_abstain": dec_out["p_abstain"],
                "seq_mean_prob": dec_out["seq_mean_prob"],
                "compile_ok": comp_ok,
                "exec_ok": v_ok,
                "matched": matched,
                "pred_sql": sql,
                "translation_total_ms": round(tim["translation_total_ms"], 2),
                "err": comp_err,
            }
            s_recs.append(rec)
            all_pred_records.append(rec)

        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        n = len(subset)
        ex_pct = round(100.0 * hit_n / n, 2)
        mini_ex = round(100.0 * mini_hit / max(1, mini_n), 2)
        ref_b = four_suite_ref["models"].get(label, {}).get("bird_dev", {})
        pt_ref = (
            ref_b.get("with_evidence", {}).get("full_1534_greedy_ex_pct")
            if use_ev
            else ref_b.get("without_evidence", {}).get("mini_dev_500_greedy_ex_pct")
        )
        suite_summaries[mode] = {
            "total": n,
            "ex_pct": ex_pct,
            "mini_dev_500_ex_pct": mini_ex,
            "pytorch_greedy_ex_pct": pt_ref,
            "delta_vs_pytorch_greedy_pp": round(ex_pct - pt_ref, 2) if pt_ref is not None else None,
            "schema_pruned_pct": round(100.0 * pruned_n / n, 2),
            "compile_ok_pct": round(100.0 * comp_ok_n / n, 2),
            "exec_valid_pct": round(100.0 * valid_n / n, 2),
            "timings": _summarize_timings(tlist),
            "eval_seconds": round(time.perf_counter() - t_s0, 1),
        }
        records_by_suite[mode] = s_recs
        tm = suite_summaries[mode]["timings"]["translation_total_ms"]
        print(
            f"  [{label} ONNX CPU] {mode} (n={n}): EX={ex_pct}% (Mini500={mini_ex}%, vs PT {pt_ref}%) | "
            f"valid={suite_summaries[mode]['exec_valid_pct']}% | E2E p50={tm['p50']} ms / p95={tm['p95']} ms ({suite_summaries[mode]['eval_seconds']}s)",
            flush=True,
        )

    # --- 4. Spider 2.0-Lite Local SQLite (n=135 stress test) ---
    s2_rows = suites["spider2_local"]
    t_s0 = time.perf_counter()
    tlist = []
    s_recs = []
    hit_n = valid_n = comp_ok_n = pruned_n = 0
    for r in s2_rows:
        did = r["db"]
        db_p = s2_grader.db_path(did)
        ek = s2_grader.external_knowledge_text(r, max_chars=500)
        q_in = (r["question"] + " " + ek).strip() if ek else r["question"]
        ts0 = time.perf_counter()
        sc, pruned = catalog.build_track_a_schema(did, db_p, q_in, max_tables=12, max_columns=100)
        sc_ms = (time.perf_counter() - ts0) * 1000.0
        if pruned:
            pruned_n += 1
        db_idx = _get_vg(did, db_p, sc)
        q_toks = _safe_qtoks(q_in, cap=96)
        dec_out, sql, params, comp_ok, comp_err, tim = _run_one(q_toks, sc, db_idx, sc_ms)
        tlist.append(tim)
        if comp_ok:
            comp_ok_n += 1
        v_ok, matched, _ = s2_grader.grade(r, sql, params)
        valid_n += int(v_ok)
        hit_n += int(matched)
        rec = {
            "suite": "spider2_lite_local",
            "id": r["instance_id"],
            "db_id": did,
            "p_abstain": dec_out["p_abstain"],
            "seq_mean_prob": dec_out["seq_mean_prob"],
            "compile_ok": comp_ok,
            "exec_ok": v_ok,
            "matched": matched,
            "pred_sql": sql,
            "translation_total_ms": round(tim["translation_total_ms"], 2),
        }
        s_recs.append(rec)
        all_pred_records.append(rec)

    n2 = len(s2_rows)
    suite_summaries["spider2_lite_local"] = {
        "total": n2,
        "correct": hit_n,
        "ex_pct": round(100.0 * hit_n / n2, 2),
        "schema_pruned_pct": round(100.0 * pruned_n / n2, 2),
        "compile_ok_pct": round(100.0 * comp_ok_n / n2, 2),
        "exec_valid_pct": round(100.0 * valid_n / n2, 2),
        "timings": _summarize_timings(tlist),
        "eval_seconds": round(time.perf_counter() - t_s0, 1),
    }
    records_by_suite["spider2_lite_local"] = s_recs
    print(
        f"  [{label} ONNX CPU] Spider 2.0-Lite({n2}): EX={suite_summaries['spider2_lite_local']['ex_pct']}% ({hit_n}/{n2}) | "
        f"valid={suite_summaries['spider2_lite_local']['exec_valid_pct']}% | E2E p50={suite_summaries['spider2_lite_local']['timings']['translation_total_ms']['p50']} ms",
        flush=True,
    )

    # --- 5. Cross-Schema Refusal (`xSynth` 100, `xSpider` 100) + `val_unseen_schema` (300) ---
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
        s_recs = []
        for r in srows:
            sc = all_sc[r["db_id"]]
            q_toks = _safe_qtoks(r["question"])
            dec_out, sql, _params, comp_ok, _err, tim = _run_one(q_toks, sc, None, 0.0)
            s_recs.append(
                {
                    "suite": skey,
                    "id": r.get("id"),
                    "db_id": r["db_id"],
                    "p_abstain": dec_out["p_abstain"],
                    "seq_mean_prob": dec_out["seq_mean_prob"],
                    "compile_ok": comp_ok,
                    "matched": False,
                    "translation_total_ms": round(tim["translation_total_ms"], 2),
                }
            )
        records_by_suite[skey] = s_recs

    # Mixed val_unseen_schema (246 executable + 54 true refusals)
    vus_recs = []
    for r in val_us:
        sc = synth_schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        dec_out, sql, params, comp_ok, _err, tim = _run_one(q_toks, sc, None, 0.0)
        gold_abs = (r.get("gold_sql") is None) or bool(r.get("expected_abstain") or r.get("abstain"))
        matched = False
        if not gold_abs and comp_ok and sql:
            g_res = grade_query_suite(
                schema=sc,
                fixtures=fixtures_map[r["db_id"]],
                gold_sql=r["gold_sql"],
                pred_sql=sql,
                gold_params=tuple(r.get("gold_params") or ()),
                pred_params=params,
                require_order=bool(r.get("order_matters", False)),
            )
            matched = bool(g_res.passed)
        vus_recs.append(
            {
                "suite": "val_unseen_schema",
                "id": r["id"],
                "db_id": r["db_id"],
                "gold_abstain": gold_abs,
                "p_abstain": dec_out["p_abstain"],
                "seq_mean_prob": dec_out["seq_mean_prob"],
                "compile_ok": comp_ok,
                "matched": matched,
                "translation_total_ms": round(tim["translation_total_ms"], 2),
            }
        )
    records_by_suite["val_unseen_schema"] = vus_recs

    thresholds = [0.05, 0.15, 0.30, 0.50, 0.65, 0.75, 0.85, 0.92, 0.97, 1.01]
    risk_cov = _compute_risk_coverage(records_by_suite, thresholds)

    # Print key A5 unified operating points (0.50, 0.85, 1.01)
    print(f"  [{label} A5 Unified Risk-Coverage]:", flush=True)
    for row in risk_cov["abstain_threshold_sweep"]:
        if row["abstain_threshold"] in (0.50, 0.75, 0.85, 0.92, 1.01):
            sp = row["spider_dev"]
            bd = row["bird_with_evidence"]
            xsy = row["cross_schema_synth"]
            xsp = row["cross_schema_spider"]
            print(
                f"    tau={row['abstain_threshold']:4.2f} | Spider: cov={sp['coverage_pct']:5.1f}% accEX={sp['accepted_ex_pct']:5.1f}% ovEX={sp['overall_ex_pct']:5.1f}% | "
                f"BIRD: cov={bd['coverage_pct']:5.1f}% accEX={bd['accepted_ex_pct']:5.1f}% | "
                f"Refusal: xSy={xsy['refused_pct']:5.1f}% xSp={xsp['refused_pct']:5.1f}%",
                flush=True,
            )

    (preds_dir / f"{label}_onnx_cpu.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_pred_records) + "\n", encoding="utf-8"
    )

    vg_vals = list(vg_build_ms_by_db.values())
    out = {
        "label": label,
        "precision": spec["precision"],
        "decoder": "Greedy_Constrained_ONNX_CPU",
        "intra_op_threads": intra_threads,
        "artifact_manifest": manifest,
        "resource_profile": {
            "cold_start_load_ms": round(cold_load_ms, 1),
            "rss_before_mb": round(rss_before_mb, 1),
            "rss_after_load_mb": round(rss_loaded_mb, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "one_time_db_vg_index_p50_ms": _pct(vg_vals, 0.50),
            "one_time_db_vg_index_p95_ms": _pct(vg_vals, 0.95),
            "dbs_indexed": len(vg_vals),
        },
        "suites": suite_summaries,
        "risk_coverage_a5": risk_cov,
    }

    del runner, tok
    gc.collect()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()

    suites = load_all_four_suites()
    catalog = SQLiteSchemaCatalog()
    spider_cache = SpiderFullGoldCache(suites["spider_db_root"])
    bird_cache = BirdGoldCache(suites["bird_db_root"])
    four_suite_ref = json.loads((ROOT / "data/results/four_suite_benchmark_results.json").read_text(encoding="utf-8"))

    specs = [
        {
            "label": "P3a_H11_v12_19M_GRPO",
            "precision": "INT8_Dynamic_CPU",
            "bundle_dir": "checkpoints/onnx_p3a_h11_v12",
            "enc_file": "p3a_encoder_int8.onnx",
            "dec_file": "p3a_decoder_int8.onnx",
            "heads_file": "p3a_heads_fp16.npz",
            "d_model": 256,
            "max_seq_len": 512,
        },
        {
            "label": "M4_UltraBERT_v12_150M_GRPO",
            "precision": "W4A32_MatMulNBits_EmbINT4_CPU",
            "bundle_dir": "checkpoints/onnx_h11_ultrabert_v12",
            "enc_file": "p3a_encoder_w4a32_emb_int4.onnx",
            "dec_file": "p3a_decoder_w4a32.onnx",
            "heads_file": "p3a_heads_fp16.npz",
            "d_model": 768,
            "max_seq_len": 512,
        },
        {
            "label": "P3a_H9_GRPO_19M",
            "precision": "INT8_Dynamic_CPU_v11",
            "bundle_dir": "checkpoints/onnx_p3a_h9_grpo",
            "enc_file": "p3a_encoder_int8.onnx",
            "dec_file": "p3a_decoder_int8.onnx",
            "heads_file": "p3a_heads_fp16.npz",
            "d_model": 256,
            "max_seq_len": 512,
        },
    ]

    report: Dict[str, Any] = {
        "phase": "Phase 11 (A2 Shipped ONNX CPU End-to-End Benchmark & A5 Unified Risk-Coverage)",
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "numpy_version": np.__version__,
            "intra_op_threads": args.threads,
        },
        "models": {},
    }

    out_path = ROOT / "data/results/a2_a5_shipped_onnx_cpu_report.json"
    for spec in specs:
        if args.only and args.only.lower() not in spec["label"].lower():
            continue
        report["models"][spec["label"]] = evaluate_artifact(
            spec, suites, catalog, spider_cache, bird_cache, four_suite_ref, intra_threads=args.threads
        )
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved Phase 11 (A2+A5) report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
