"""
Comprehensive Diagnosis & Zero-Retrain Boost Suite for P3a_PointerIR_19M_ELECTRA (18.86M):
  1. Failure-mode taxonomy on spider_dev_tier1 (583), spider_syn_dev_tier1 (570),
     val_unseen_schema (300), and val_unseen_paraphrase (293).
  2. Abstention threshold calibration (risk-coverage sweep over tau in [0.50 .. 1.01]).
  3. Constrained Beam Search (beam=4) + Compiler-Aware Reranking vs. Greedy decoding.
  4. Weight-Only Quantization Cliff Study (FP32 -> FP16 -> per-channel INT8 -> group-64 INT4
     & mixed INT8-emb/INT4-linear) measuring accuracy retention + estimated packed artifact size.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_pilot import (
    _fixtures_from_list,
    _schema_from_dict,
    build_training_corpus,
    eval_pointer_on_spider,
    eval_pointer_on_synthetic,
    load_jsonl,
)
from tiny_text_to_sql import (
    AbstainIR,
    CompileError,
    QueryIR,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
)
from tiny_text_to_sql.models.encoding import encode_example, expand_ir_tokens
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


# ---------------------------------------------------------------------------
# 1. Error Taxonomy Classifier
# ---------------------------------------------------------------------------

def classify_spider_miss(
    gold_tokens: Sequence[str],
    pred_tokens: Sequence[str],
    schema: Schema,
    q_tokens: Sequence[str],
) -> Tuple[str, str]:
    gold_exp = expand_ir_tokens(gold_tokens)
    if pred_tokens == gold_exp:
        return "EXACT_MATCH", "Exact Pointer-IR match"

    gold_prog = parse_ir(gold_exp)
    try:
        pred_prog = parse_ir(pred_tokens)
    except Exception as exc:  # noqa: BLE001
        return "PARSE_ERROR", str(exc)

    if isinstance(pred_prog, AbstainIR):
        return "FALSE_ABSTAIN", f"Predicted {pred_prog.reason.value}"

    assert isinstance(gold_prog, QueryIR) and isinstance(pred_prog, QueryIR)

    try:
        gold_c = compile_ir(gold_prog, schema, q_tokens)
        pred_c = compile_ir(pred_prog, schema, q_tokens)
    except CompileError as exc:
        return f"COMPILER_REJECT:{exc.code}", exc.message

    # Check if SQL + params are literally identical (e.g., different VIA or redundant alias)
    if gold_c.sql == pred_c.sql and gold_c.params == pred_c.params:
        return "SEMANTIC_EQUIV_DIFF_IR", "Identical compiled SQL"

    if set(gold_c.tables_used) != set(pred_c.tables_used):
        return "SCHEMA_LINK_TABLE_OR_JOIN", f"gold_tbls={gold_c.tables_used} vs pred_tbls={pred_c.tables_used}"

    gold_sel_cols = [si.col_index for si in gold_prog.select_items]
    pred_sel_cols = [si.col_index for si in pred_prog.select_items]
    gold_sel_aggs = [si.agg for si in gold_prog.select_items]
    pred_sel_aggs = [si.agg for si in pred_prog.select_items]

    if set(gold_sel_cols) != set(pred_sel_cols):
        return "SCHEMA_LINK_SELECT_COL", f"gold_cols={gold_sel_cols} vs pred_cols={pred_sel_cols}"
    if gold_sel_aggs != pred_sel_aggs or gold_prog.distinct != pred_prog.distinct:
        return "AGG_OR_DISTINCT_ERROR", f"gold={gold_sel_aggs}/dist={gold_prog.distinct} vs pred={pred_sel_aggs}/dist={pred_prog.distinct}"

    # Check WHERE differences
    if bool(gold_prog.predicates) != bool(pred_prog.predicates):
        return "MISSING_OR_EXTRA_WHERE", f"gold_n={len(gold_prog.predicates)} vs pred_n={len(pred_prog.predicates)}"
    if gold_prog.predicates != pred_prog.predicates:
        g_wcols = {p.col_index for p in gold_prog.predicates}
        p_wcols = {p.col_index for p in pred_prog.predicates}
        if g_wcols != p_wcols:
            return "WHERE_COL_LINK_ERROR", f"gold_wcols={g_wcols} vs pred_wcols={p_wcols}"
        g_ops = [p.op for p in gold_prog.predicates]
        p_ops = [p.op for p in pred_prog.predicates]
        if g_ops != p_ops:
            return "WHERE_OP_ERROR", f"gold_ops={g_ops} vs pred_ops={p_ops}"
        return "WHERE_LITERAL_SPAN_ERROR", f"gold={gold_prog.predicates} vs pred={pred_prog.predicates}"

    # Check ORDER BY / LIMIT differences
    if gold_prog.order_by != pred_prog.order_by or gold_prog.limit != pred_prog.limit:
        return "ORDER_OR_LIMIT_ERROR", f"gold_ord={gold_prog.order_by}/lim={gold_prog.limit} vs pred_ord={pred_prog.order_by}/lim={pred_prog.limit}"

    return "SELECT_COL_ORDER_ONLY", "Same SELECT columns in different order"


# ---------------------------------------------------------------------------
# 2. Beam Search + Compiler-Aware Reranking & Risk-Coverage Evaluation
# ---------------------------------------------------------------------------

def eval_p3a_beam_and_calibration(
    model: PointerIRModel,
    synth_splits: Dict[str, List[Dict[str, Any]]],
    spider_dev: List[Dict[str, Any]],
    spider_syn: List[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, Any],
    tokenizer: HFWordPieceWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {"error_taxonomy": {}, "calibration_sweep": {}, "beam_comparison": {}}

    # A. Spider & Spider-Syn Error Taxonomy + Beam-4 vs Greedy + Compiler Rerank
    for label, rows in [("spider_dev_tier1", spider_dev), ("spider_syn_dev_tier1", spider_syn)]:
        tax_greedy: Counter[str] = Counter()
        examples_by_cat: Dict[str, List[Dict[str, Any]]] = {}

        greedy_exact = beam4_exact = beam4_rerank_exact = 0
        greedy_compile = beam4_compile = beam4_rerank_compile = 0
        lat_greedy: List[float] = []
        lat_beam: List[float] = []

        for row in rows:
            sc = all_schemas[row["db_id"]]
            q_toks = row["question_tokens"]
            enc = encode_example(q_toks, sc, tokenizer, max_seq_len=model.cfg.max_seq_len)
            gold_exp = expand_ir_tokens(row["pointer_ir_tokens"])

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                g_toks = model.decode_constrained(enc, sc, len(q_toks), device=device, abstain_threshold=1.01)
            lat_greedy.append((time.perf_counter() - t0) * 1000.0)

            cat, detail = classify_spider_miss(row["pointer_ir_tokens"], g_toks, sc, q_toks)
            tax_greedy[cat] += 1
            if cat != "EXACT_MATCH" and len(examples_by_cat.setdefault(cat, [])) < 3:
                examples_by_cat[cat].append({
                    "id": row["id"], "db_id": row["db_id"], "question": row["question"],
                    "gold_ir": gold_exp, "pred_ir": g_toks, "detail": detail,
                })
            if g_toks == gold_exp:
                greedy_exact += 1
            try:
                compile_ir(parse_ir(g_toks), sc, q_toks)
                greedy_compile += 1
            except Exception:  # noqa: BLE001
                pass

            t1 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                beams, _p_abs = model.decode_beam(
                    enc, sc, len(q_toks), device=device, beam_size=4, abstain_threshold=1.01
                )
            lat_beam.append((time.perf_counter() - t1) * 1000.0)

            top1 = beams[0][0]
            if top1 == gold_exp:
                beam4_exact += 1
            try:
                compile_ir(parse_ir(top1), sc, q_toks)
                beam4_compile += 1
            except Exception:  # noqa: BLE001
                pass

            # Compiler-aware reranking: pick highest-scoring beam that compiles cleanly!
            chosen = top1
            compiled_flag = False
            for cand_toks, _sc in beams:
                try:
                    compile_ir(parse_ir(cand_toks), sc, q_toks)
                    chosen = cand_toks
                    compiled_flag = True
                    break
                except Exception:  # noqa: BLE001
                    continue
            if chosen == gold_exp:
                beam4_rerank_exact += 1
            if compiled_flag:
                beam4_rerank_compile += 1

        n = len(rows)
        report["error_taxonomy"][label] = {
            "total": n,
            "counts": dict(tax_greedy.most_common()),
            "sample_errors": examples_by_cat,
        }
        report["beam_comparison"][label] = {
            "total": n,
            "greedy_exact": greedy_exact,
            "greedy_exact_pct": round(100.0 * greedy_exact / n, 2),
            "greedy_compile_pct": round(100.0 * greedy_compile / n, 2),
            "greedy_p50_ms": round(statistics.median(lat_greedy), 2),
            "beam4_exact": beam4_exact,
            "beam4_exact_pct": round(100.0 * beam4_exact / n, 2),
            "beam4_compile_pct": round(100.0 * beam4_compile / n, 2),
            "beam4_p50_ms": round(statistics.median(lat_beam), 2),
            "beam4_rerank_exact": beam4_rerank_exact,
            "beam4_rerank_exact_pct": round(100.0 * beam4_rerank_exact / n, 2),
            "beam4_rerank_compile_pct": round(100.0 * beam4_rerank_compile / n, 2),
        }
        print(f"\n=== {label} Diagnosis & Beam-4 ===")
        print(
            f"  Greedy: {greedy_exact}/{n} ({100*greedy_exact/n:.2f}%, compile {100*greedy_compile/n:.1f}%) | "
            f"Beam-4: {beam4_exact}/{n} ({100*beam4_exact/n:.2f}%, compile {100*beam4_compile/n:.1f}%) | "
            f"Beam-4+Rerank: {beam4_rerank_exact}/{n} ({100*beam4_rerank_exact/n:.2f}%, compile {100*beam4_rerank_compile/n:.1f}%)"
        )
        for k, v in tax_greedy.most_common():
            print(f"    {k:32s}: {v:3d} ({100*v/n:5.1f}%)")

    # B. Abstention Threshold Calibration Sweep on val_unseen_schema & val_unseen_paraphrase
    # Compute step-0 p_abstain + force-answered query grade once per example, then sweep tau instantaneously!
    thresholds = [0.50, 0.70, 0.85, 0.95, 0.99, 1.01]
    for sname in ("val_unseen_schema", "val_unseen_paraphrase"):
        rows = synth_splits[sname]
        cached_records = []
        for row in rows:
            sc = all_schemas[row["db_id"]]
            q_toks = row["question_tokens"]
            enc = encode_example(q_toks, sc, tokenizer, max_seq_len=model.cfg.max_seq_len)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # Decode with beam=4 forced to answer so we get both exact p_abstain AND best answer beam
                beams, p_abs = model.decode_beam(
                    enc, sc, len(q_toks), device=device, beam_size=4, abstain_threshold=1.01
                )
            # Pick highest-scoring compiling beam
            chosen_toks = beams[0][0]
            exec_ok = False
            if not row["abstained"]:
                for cand_toks, _sc in beams:
                    try:
                        c = compile_ir(parse_ir(cand_toks), sc, q_toks)
                        if not c.abstained and c.sql is not None:
                            chosen_toks = cand_toks
                            g = grade_query_suite(
                                sc, fixtures_map[row["db_id"]],
                                row["gold_sql"], c.sql,
                                row["gold_params"], c.params,
                                require_order=row["requires_order"],
                            )
                            exec_ok = g.passed
                            break
                    except Exception:  # noqa: BLE001
                        continue
            cached_records.append({
                "is_abstain_gold": row["abstained"],
                "p_abstain": p_abs,
                "exec_ok_if_answered": exec_ok,
            })

        sweep_rows = []
        print(f"\n=== Abstention Calibration Sweep (Beam-4 + Rerank): {sname} ===")
        for tau in thresholds:
            exec_tot = exec_ok = abs_tot = abs_ok = false_abs = false_conf = 0
            for rec in cached_records:
                pred_abs = rec["p_abstain"] >= tau
                if rec["is_abstain_gold"]:
                    abs_tot += 1
                    if pred_abs:
                        abs_ok += 1
                    else:
                        false_conf += 1
                else:
                    exec_tot += 1
                    if pred_abs:
                        false_abs += 1
                    elif rec["exec_ok_if_answered"]:
                        exec_ok += 1
            answered_exec = exec_tot - false_abs
            sel_acc = (100.0 * exec_ok / answered_exec) if answered_exec else 0.0
            entry = {
                "tau": tau,
                "overall_acc_pct": round(100.0 * (exec_ok + abs_ok) / len(cached_records), 2),
                "exec_acc_pct": round(100.0 * exec_ok / exec_tot, 2),
                "exec_correct": exec_ok,
                "exec_total": exec_tot,
                "abstain_acc_pct": round(100.0 * abs_ok / abs_tot, 2),
                "false_abstain": false_abs,
                "false_confident": false_conf,
                "coverage_on_answerable_pct": round(100.0 * answered_exec / exec_tot, 2),
                "selective_exec_acc_pct": round(sel_acc, 2),
            }
            sweep_rows.append(entry)
            print(
                f"  tau={tau:4.2f} | overall={entry['overall_acc_pct']:5.1f}% | "
                f"exec={exec_ok:3d}/{exec_tot:3d} ({entry['exec_acc_pct']:5.1f}%) | "
                f"abstain={abs_ok:2d}/{abs_tot:2d} ({entry['abstain_acc_pct']:5.1f}%) | "
                f"false_abs={false_abs:2d} | sel_acc={entry['selective_exec_acc_pct']:5.1f}%"
            )
        report["calibration_sweep"][sname] = sweep_rows

    return report


# ---------------------------------------------------------------------------
# 3. Weight-Only Quantization Cliff Study (FP32 / FP16 / INT8 / INT4 / Mixed)
# ---------------------------------------------------------------------------

def _fake_quant_per_channel_int8(w: torch.Tensor) -> torch.Tensor:
    # Symmetric per-output-channel int8 [-127, 127]
    orig_dtype = w.dtype
    wf = w.float()
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(wf / scale), -127, 127)
    return (q * scale).to(orig_dtype)


def _fake_quant_group_int4(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    # Symmetric group-wise int4 [-7, 7] along last dimension
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, orig_shape[-1])
    rows, cols = wf.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    g = wf.reshape(rows, -1, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(g / scale), -7, 7)
    deq = (q * scale).reshape(rows, -1)[:, :cols]
    return deq.reshape(orig_shape).to(orig_dtype)


def apply_weight_quantization(
    base_state: Dict[str, torch.Tensor],
    scheme: str,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """
    Return (quantized-dequantized state_dict, exact packed weight bytes in MB).
    Schemes: fp32, fp16, w8_all, w4_g64_mixed_emb8, w4_g64_all
    """
    new_sd: Dict[str, torch.Tensor] = {}
    total_bytes = 0.0

    for name, tensor in base_state.items():
        n = tensor.numel()
        is_weight_2d = tensor.ndim == 2 and ("weight" in name)
        is_emb = "embeddings" in name or "tok_emb" in name or "pos_emb" in name or "ir_emb" in name

        if scheme == "fp32":
            new_sd[name] = tensor.clone()
            total_bytes += n * 4.0
        elif scheme == "fp16":
            new_sd[name] = tensor.half().float()
            total_bytes += n * 2.0
        elif scheme == "w8_all":
            if is_weight_2d:
                new_sd[name] = _fake_quant_per_channel_int8(tensor)
                # 1 byte/param + FP16 scale per row
                total_bytes += n * 1.0 + tensor.shape[0] * 2.0
            else:
                new_sd[name] = tensor.half().float()
                total_bytes += n * 2.0
        elif scheme == "w4_g64_mixed_emb8":
            if is_weight_2d and is_emb:
                new_sd[name] = _fake_quant_per_channel_int8(tensor)
                total_bytes += n * 1.0 + tensor.shape[0] * 2.0
            elif is_weight_2d:
                new_sd[name] = _fake_quant_group_int4(tensor, group_size=64)
                n_groups = (n + 63) // 64
                total_bytes += n * 0.5 + n_groups * 2.0
            else:
                new_sd[name] = tensor.half().float()
                total_bytes += n * 2.0
        elif scheme == "w4_g64_all":
            if is_weight_2d:
                new_sd[name] = _fake_quant_group_int4(tensor, group_size=64)
                n_groups = (n + 63) // 64
                total_bytes += n * 0.5 + n_groups * 2.0
            else:
                new_sd[name] = tensor.half().float()
                total_bytes += n * 2.0
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

    return new_sd, round(total_bytes / (1024 * 1024), 2)


def run_quantization_study(
    cfg: PointerIRModelConfig,
    base_state: Dict[str, torch.Tensor],
    val_iid: List[Dict[str, Any]],
    val_unseen: List[Dict[str, Any]],
    spider_dev: List[Dict[str, Any]],
    spider_syn: List[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, Any],
    tokenizer: HFWordPieceWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    schemes = ("fp32", "fp16", "w8_all", "w4_g64_mixed_emb8", "w4_g64_all")
    results: Dict[str, Any] = {}
    model = PointerIRModel(cfg).to(device)

    print("\n=== Weight-Only Quantization Cliff Study on P3a (18.86M) ===")
    for sch in schemes:
        q_sd, est_mb = apply_weight_quantization(base_state, sch)
        model.load_state_dict(q_sd)
        r_iid = eval_pointer_on_synthetic(model, val_iid, all_schemas, fixtures_map, tokenizer, device)
        r_uns = eval_pointer_on_synthetic(model, val_unseen, all_schemas, fixtures_map, tokenizer, device)
        r_sp = eval_pointer_on_spider(model, spider_dev, all_schemas, tokenizer, device)
        r_syn = eval_pointer_on_spider(model, spider_syn, all_schemas, tokenizer, device)
        results[sch] = {
            "est_packed_weights_mb": est_mb,
            "val_iid_exec_pct": r_iid["exec_acc_pct"],
            "val_unseen_schema_exec_pct": r_uns["exec_acc_pct"],
            "val_unseen_schema_overall_pct": r_uns["overall_acc_pct"],
            "spider_dev_exact_pct": r_sp["ir_exact_pct"],
            "spider_dev_compile_pct": r_sp["compile_ok_pct"],
            "spider_syn_exact_pct": r_syn["ir_exact_pct"],
        }
        print(
            f"  {sch:18s} ({est_mb:5.2f} MB) | "
            f"val_iid={r_iid['exec_acc_pct']:5.1f}% | "
            f"unseen={r_uns['exec_acc_pct']:5.1f}% | "
            f"spider={r_sp['ir_exact_pct']:5.2f}% | "
            f"spider_syn={r_syn['ir_exact_pct']:5.2f}%"
        )
    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"
    ckpt_path = ROOT / "checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")
    _, all_schemas = build_training_corpus(synth_dir, spider_slice_dir, synth_schemas, spider_schemas)

    synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_paraphrase")
    }
    spider_dev = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    base_state = ckpt["state_dict"]
    tokenizer = HFWordPieceWrapper(cfg.pretrained_name)

    model = PointerIRModel(cfg).to(device)
    model.load_state_dict(base_state)

    diag = eval_p3a_beam_and_calibration(
        model, synth_splits, spider_dev, spider_syn, all_schemas, fixtures_map, tokenizer, device
    )
    quant = run_quantization_study(
        cfg,
        base_state,
        synth_splits["val_iid"],
        synth_splits["val_unseen_schema"],
        spider_dev,
        spider_syn,
        all_schemas,
        fixtures_map,
        tokenizer,
        device,
    )

    out = {"model": "P3a_PointerIR_19M_ELECTRA", "diagnosis": diag, "quantization_study": quant}
    out_path = ROOT / "data/results/p3a_diagnostics_and_quant.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved full P3a diagnosis & quantization report to {out_path}")


if __name__ == "__main__":
    main()
