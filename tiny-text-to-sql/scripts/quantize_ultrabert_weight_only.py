"""
Diagnose and fix UltraBERT-150M SwiGLU activation-outlier collapse under naive per-tensor
ONNX Dynamic INT8 (79.07% -> 25.39%) by benchmarking:
  1. Per-channel Symmetric QInt8 dynamic quantization (`per_channel=True, reduce_range=True`)
  2. Weight-Only Blockwise 8-bit (`W8A32` via ORT MatMulNBitsQuantizer, bits=8, block_size=32)
  3. Weight-Only Blockwise 4-bit (`W4A32` via ORT MatMulNBitsQuantizer, bits=4, block_size=32)

Measures real disk size (incl. tokenizer), pure-CPU p50/p95 latency, and true Spider Dev (n=583)
+ Spider-Syn (n=570) + Synthetic v2 SQLite execution accuracy!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_spider_exec import SpiderGoldCache
from scripts.export_p3a_onnx import ONNXPointerIRRunner
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from tiny_text_to_sql import compile_ir, grade_query_suite, load_spider_tables, parse_ir
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


def quantize_nbits(src: Path, dst: Path, bits: int, block_size: int = 32) -> None:
    model = onnx.load(str(src))
    qcfg = DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True, bits=bits)
    quant = MatMulNBitsQuantizer(model, algo_config=qcfg)
    quant.process()
    quant.model.save_model_to_file(str(dst), use_external_data_format=False)


def main() -> None:
    out_dir = ROOT / "checkpoints/onnx_h10_ultrabert150m"
    enc_fp32 = out_dir / "p3a_encoder_fp32.onnx"
    dec_fp32 = out_dir / "p3a_decoder_fp32.onnx"
    heads_fp16 = out_dir / "p3a_heads_fp16.npz"
    tok_dir = out_dir / "tokenizer"
    tok_mb = round(sum(p.stat().st_size for p in tok_dir.rglob("*") if p.is_file()) / (1024 * 1024), 2)
    heads_mb = round(heads_fp16.stat().st_size / (1024 * 1024), 2)

    variants = []

    # 1. Per-channel QInt8 dynamic
    enc_pc8 = out_dir / "p3a_encoder_qint8_pc.onnx"
    dec_pc8 = out_dir / "p3a_decoder_qint8_pc.onnx"
    print("Quantizing per-channel QInt8 dynamic ...", flush=True)
    quantize_dynamic(str(enc_fp32), str(enc_pc8), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    quantize_dynamic(str(dec_fp32), str(dec_pc8), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    variants.append(("onnx_qint8_perchannel_cpu", enc_pc8, dec_pc8))

    # 2. Weight-Only W8A32 (block_size=32)
    enc_w8 = out_dir / "p3a_encoder_w8a32.onnx"
    dec_w8 = out_dir / "p3a_decoder_w8a32.onnx"
    print("Quantizing weight-only W8A32 (MatMulNBits bits=8, block=32) ...", flush=True)
    quantize_nbits(enc_fp32, enc_w8, bits=8, block_size=32)
    quantize_nbits(dec_fp32, dec_w8, bits=8, block_size=32)
    variants.append(("onnx_w8a32_cpu", enc_w8, dec_w8))

    # 3. Weight-Only W4A32 (block_size=32)
    enc_w4 = out_dir / "p3a_encoder_w4a32.onnx"
    dec_w4 = out_dir / "p3a_decoder_w4a32.onnx"
    print("Quantizing weight-only W4A32 (MatMulNBits bits=4, block=32) ...", flush=True)
    quantize_nbits(enc_fp32, enc_w4, bits=4, block_size=32)
    quantize_nbits(dec_fp32, dec_w4, bits=4, block_size=32)
    variants.append(("onnx_w4a32_cpu", enc_w4, dec_w4))

    # Load evaluation datasets
    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_1_slice"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}
    all_schemas = {**synth_schemas, **spider_schemas}

    val_iid = load_jsonl(synth_dir / "val_iid.jsonl")
    val_unseen = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    spider_dev = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    tok = HFWordPieceWrapper("dmis-lab/UltraBERT-150M")
    vg_cache = DBValueIndexCache(spider_db_root=spider_raw_dir / "database")
    spider_cache = SpiderGoldCache(spider_raw_dir / "database", spider_schemas)

    report_path = ROOT / "data/results/h10_ultrabert150m_onnx_report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    def mb(p: Path) -> float:
        return round(p.stat().st_size / (1024 * 1024), 2)

    for vname, ep, dp in variants:
        sz = {
            "encoder_mb": mb(ep),
            "decoder_mb": mb(dp),
            "heads_fp16_mb": heads_mb,
            "total_with_tokenizer_mb": round(mb(ep) + mb(dp) + heads_mb + tok_mb, 2),
        }
        rep["artifact_sizes"][vname] = sz
        runner = ONNXPointerIRRunner(ep, dp, heads_fp16, d_model=384, intra_op_threads=4)

        def eval_synth(rows):
            exec_ok = exec_tot = abs_ok = abs_tot = 0
            t_tot_l = []
            for row in rows:
                sc = all_schemas[row["db_id"]]
                qt = row["question_tokens"]
                vg = vg_cache.get_for_fixture(row["db_id"], sc, fixtures_map[row["db_id"]][0]).match_question(qt, sc)
                enc = encode_example(qt, sc, tok, max_seq_len=512, value_grounding=vg)
                pred_toks, _te, tt = runner.decode_constrained(enc, sc, len(qt))
                t_tot_l.append(tt)
                try:
                    c = compile_ir(parse_ir(pred_toks), sc, qt)
                except Exception:  # noqa: BLE001
                    if row["abstained"]:
                        abs_tot += 1
                    else:
                        exec_tot += 1
                    continue
                if row["abstained"]:
                    abs_tot += 1
                    if c.abstained:
                        abs_ok += 1
                else:
                    exec_tot += 1
                    if not c.abstained and c.sql:
                        g = grade_query_suite(sc, fixtures_map[row["db_id"]], row["gold_sql"], c.sql, row["gold_params"], c.params, require_order=row["requires_order"])
                        if g.passed:
                            exec_ok += 1
            return {
                "exec_acc_pct": round(100.0 * exec_ok / max(1, exec_tot), 2),
                "overall_acc_pct": round(100.0 * (exec_ok + abs_ok) / len(rows), 2),
                "total_p50_ms": round(statistics.median(t_tot_l), 2),
            }

        def eval_spider(rows):
            ex_raw = ex_ir = comp = 0
            t_enc_l, t_tot_l = [], []
            for row in rows:
                sc = all_schemas[row["db_id"]]
                qt = row["question_tokens"]
                db_idx = vg_cache.get_for_sqlite(row["db_id"], sc)
                vg = db_idx.match_question(qt, sc) if db_idx is not None else None
                enc = encode_example(qt, sc, tok, max_seq_len=512, value_grounding=vg)
                pred_toks, te, tt = runner.decode_constrained(enc, sc, len(qt), abstain_threshold=1.01)
                t_enc_l.append(te)
                t_tot_l.append(tt)
                try:
                    c = compile_ir(parse_ir(pred_toks), sc, qt)
                    comp += 1
                    if not c.abstained and c.sql:
                        _, m_raw, m_ir = spider_cache.grade_sql(row, c.sql, c.params)
                        if m_raw:
                            ex_raw += 1
                        if m_ir:
                            ex_ir += 1
                except Exception:  # noqa: BLE001
                    pass
            t_tot_s = sorted(t_tot_l)
            return {
                "compile_ok_pct": round(100.0 * comp / len(rows), 2),
                "ex_raw_gold_pct": round(100.0 * ex_raw / len(rows), 2),
                "ex_ir_gold_pct": round(100.0 * ex_ir / len(rows), 2),
                "enc_p50_ms": round(statistics.median(t_enc_l), 2),
                "total_p50_ms": round(statistics.median(t_tot_s), 2),
                "total_p95_ms": round(t_tot_s[int(0.95 * (len(t_tot_s) - 1))], 2),
            }

        r_iid = eval_synth(val_iid)
        r_uns = eval_synth(val_unseen)
        r_sp = eval_spider(spider_dev)
        r_syn = eval_spider(spider_syn)
        rep["cpu_benchmarks"][vname] = {
            "val_iid": r_iid,
            "val_unseen_schema": r_uns,
            "spider_dev_tier1": r_sp,
            "spider_syn_dev_tier1": r_syn,
        }
        print(
            f"[{vname}] {sz['total_with_tokenizer_mb']} MB | "
            f"iid={r_iid['overall_acc_pct']}% us={r_uns['overall_acc_pct']}% | "
            f"Spider Dev EX={r_sp['ex_raw_gold_pct']}% ({r_sp['total_p50_ms']}ms p50) | "
            f"Spider-Syn EX={r_syn['ex_raw_gold_pct']}% ({r_syn['total_p50_ms']}ms p50, {r_syn['total_p95_ms']}ms p95)",
            flush=True,
        )

    report_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {report_path}", flush=True)


if __name__ == "__main__":
    main()
