"""
Experiment `E8b`: Compress UltraBERT-150M's untouched 144.00 MB FP32 `Gather` embedding matrix
(`encoder.backbone.embed_tokens.weight`, [49152, 768]) inside `p3a_encoder_w4a32.onnx` while
keeping all SwiGLU activations strictly in FP32 (preventing the W8A8 activation-outlier collapse).

Benchmarks three 100% standard-ONNX-op embedding compression schemes on pure CPU (4 threads):
  1. `onnx_w4a32_emb_fp16_cpu`:  FP16 Gather -> Cast(FP32)                     (~155 MB bundle)
  2. `onnx_w4a32_emb_int8_cpu`:  Per-row symmetric INT8 Gather -> Cast -> Mul (~119 MB bundle)
  3. `onnx_w4a32_emb_int4_cpu`:  Block-32 packed INT4 Gather -> unpack -> Mul (~104 MB bundle)

Verifies encoder numerical parity vs `p3a_encoder_w4a32.onnx`, real disk size (incl. tokenizer),
pure-CPU p50/p95 latency, Synthetic v2 `val_iid` / `val_unseen_schema`, and Official Spider Dev
(`n=583`) + Spider-Syn (`n=570`) real SQLite execution accuracy!
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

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

EMB_INIT_NAME = "encoder.backbone.embed_tokens.weight"
EMB_NODE_NAME = "node_embedding"


def _extract_emb_and_idx(model: onnx.ModelProto):
    init_idx = next(i for i, t in enumerate(model.graph.initializer) if t.name == EMB_INIT_NAME)
    node_idx = next(i for i, n in enumerate(model.graph.node) if n.name == EMB_NODE_NAME)
    emb = numpy_helper.to_array(model.graph.initializer[init_idx]).astype(np.float32)
    return init_idx, node_idx, emb


def build_emb_fp16(src_model: onnx.ModelProto, dst_path: Path) -> None:
    m = copy.deepcopy(src_model)
    init_idx, node_idx, emb = _extract_emb_and_idx(m)
    orig_node = m.graph.node[node_idx]
    out_name = orig_node.output[0]
    ids_name = orig_node.input[1]

    # Replace FP32 initializer with FP16
    emb_fp16 = numpy_helper.from_array(emb.astype(np.float16), name=EMB_INIT_NAME + "_fp16")
    del m.graph.initializer[init_idx]
    m.graph.initializer.append(emb_fp16)

    gather_node = helper.make_node(
        "Gather",
        inputs=[EMB_INIT_NAME + "_fp16", ids_name],
        outputs=[out_name + "_fp16"],
        name=EMB_NODE_NAME + "_fp16",
        axis=0,
    )
    cast_node = helper.make_node(
        "Cast",
        inputs=[out_name + "_fp16"],
        outputs=[out_name],
        name=EMB_NODE_NAME + "_cast_fp32",
        to=TensorProto.FLOAT,
    )
    del m.graph.node[node_idx]
    m.graph.node.insert(node_idx, cast_node)
    m.graph.node.insert(node_idx, gather_node)
    onnx.save(m, str(dst_path))


def build_emb_int8_per_row(src_model: onnx.ModelProto, dst_path: Path) -> None:
    """Per-token symmetric INT8 quantization: E_hat[v] = int8(round(E[v] / s[v])) * s[v]."""
    m = copy.deepcopy(src_model)
    init_idx, node_idx, emb = _extract_emb_and_idx(m)
    orig_node = m.graph.node[node_idx]
    out_name = orig_node.output[0]
    ids_name = orig_node.input[1]

    row_max = np.max(np.abs(emb), axis=1, keepdims=True)  # (V, 1)
    scales = np.maximum(row_max / 127.0, 1e-8).astype(np.float32)  # (V, 1)
    q_int8 = np.clip(np.round(emb / scales), -127, 127).astype(np.int8)  # (V, H)

    del m.graph.initializer[init_idx]
    m.graph.initializer.append(numpy_helper.from_array(q_int8, name=EMB_INIT_NAME + "_int8"))
    m.graph.initializer.append(numpy_helper.from_array(scales, name=EMB_INIT_NAME + "_row_scale"))

    nodes = [
        helper.make_node("Gather", [EMB_INIT_NAME + "_int8", ids_name], [out_name + "_q8"], name=EMB_NODE_NAME + "_g_q8", axis=0),
        helper.make_node("Cast", [out_name + "_q8"], [out_name + "_q8_f32"], name=EMB_NODE_NAME + "_cast_f32", to=TensorProto.FLOAT),
        helper.make_node("Gather", [EMB_INIT_NAME + "_row_scale", ids_name], [out_name + "_sc"], name=EMB_NODE_NAME + "_g_sc", axis=0),
        helper.make_node("Mul", [out_name + "_q8_f32", out_name + "_sc"], [out_name], name=EMB_NODE_NAME + "_dequant"),
    ]
    del m.graph.node[node_idx]
    for nd in reversed(nodes):
        m.graph.node.insert(node_idx, nd)
    onnx.save(m, str(dst_path))


def build_emb_int4_block32(src_model: onnx.ModelProto, dst_path: Path, block_size: int = 32) -> None:
    """
    Block-32 symmetric INT4 packed into uint8 (2 nibbles per byte, offset +8 -> [1..15]):
      - Packed table: (V, H // 2) uint8 = 49152 * 384 = 18.00 MB
      - Block scales: (V, H // 32) float16 = 49152 * 24 * 2 = 2.25 MB
      - Unpacked with 100% standard ONNX ops (Gather -> Div/Mod -> Concat/Reshape -> Sub -> Mul)
    """
    m = copy.deepcopy(src_model)
    init_idx, node_idx, emb = _extract_emb_and_idx(m)
    orig_node = m.graph.node[node_idx]
    out_name = orig_node.output[0]
    ids_name = orig_node.input[1]

    V, H = emb.shape
    assert H % block_size == 0 and block_size % 2 == 0
    n_blocks = H // block_size
    emb_blk = emb.reshape(V, n_blocks, block_size)
    blk_max = np.max(np.abs(emb_blk), axis=-1, keepdims=True)  # (V, n_blocks, 1)
    scales_f32 = np.maximum(blk_max / 7.0, 1e-8).astype(np.float32)
    scales_f16 = scales_f32.squeeze(-1).astype(np.float16)  # (V, n_blocks)
    # Use fp16-rounded scales for quantization to minimize mismatch
    scales_eff = scales_f16.astype(np.float32)[..., None]
    q_signed = np.clip(np.round(emb_blk / scales_eff), -7, 7).astype(np.int16)  # [-7..7]
    q_u4 = (q_signed + 8).astype(np.uint8)  # [1..15]
    # Pack pairs along last dim: even in low nibble, odd in high nibble -> (V, n_blocks, block_size // 2)
    lo = q_u4[:, :, 0::2]
    hi = q_u4[:, :, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)  # (V, n_blocks, block_size // 2)

    del m.graph.initializer[init_idx]
    m.graph.initializer.append(numpy_helper.from_array(packed, name=EMB_INIT_NAME + "_int4_packed"))
    m.graph.initializer.append(numpy_helper.from_array(scales_f16, name=EMB_INIT_NAME + "_int4_scale"))
    m.graph.initializer.append(numpy_helper.from_array(np.array(16, dtype=np.int32), name=EMB_NODE_NAME + "_c16"))
    m.graph.initializer.append(numpy_helper.from_array(np.array(8.0, dtype=np.float32), name=EMB_NODE_NAME + "_c8"))
    m.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, n_blocks, block_size], dtype=np.int64), name=EMB_NODE_NAME + "_shape_blk"))
    m.graph.initializer.append(numpy_helper.from_array(np.array([0, 0, H], dtype=np.int64), name=EMB_NODE_NAME + "_shape_out"))
    m.graph.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name=EMB_NODE_NAME + "_unsq_ax"))

    # Gather packed -> (B, S, n_blocks, block_size//2) uint8 -> cast int32
    # hi = p // 16, lo = p - hi * 16 -> stack/concat along last axis -> (B, S, n_blocks, block_size//2, 2) -> reshape (B, S, n_blocks, block_size)
    nodes = [
        helper.make_node("Gather", [EMB_INIT_NAME + "_int4_packed", ids_name], [out_name + "_pk"], name=EMB_NODE_NAME + "_g_pk", axis=0),
        helper.make_node("Cast", [out_name + "_pk"], [out_name + "_pk_i32"], name=EMB_NODE_NAME + "_pk_i32", to=TensorProto.INT32),
        helper.make_node("Div", [out_name + "_pk_i32", EMB_NODE_NAME + "_c16"], [out_name + "_hi_i32"], name=EMB_NODE_NAME + "_hi_div"),
        helper.make_node("Mul", [out_name + "_hi_i32", EMB_NODE_NAME + "_c16"], [out_name + "_hi16"], name=EMB_NODE_NAME + "_hi_mul"),
        helper.make_node("Sub", [out_name + "_pk_i32", out_name + "_hi16"], [out_name + "_lo_i32"], name=EMB_NODE_NAME + "_lo_sub"),
        helper.make_node("Unsqueeze", [out_name + "_lo_i32", EMB_NODE_NAME + "_unsq_ax"], [out_name + "_lo_u"], name=EMB_NODE_NAME + "_lo_unsq"),
        helper.make_node("Unsqueeze", [out_name + "_hi_i32", EMB_NODE_NAME + "_unsq_ax"], [out_name + "_hi_u"], name=EMB_NODE_NAME + "_hi_unsq"),
        helper.make_node("Concat", [out_name + "_lo_u", out_name + "_hi_u"], [out_name + "_pair"], name=EMB_NODE_NAME + "_concat", axis=-1),
        helper.make_node("Reshape", [out_name + "_pair", EMB_NODE_NAME + "_shape_blk"], [out_name + "_u4_blk"], name=EMB_NODE_NAME + "_resh_blk"),
        helper.make_node("Cast", [out_name + "_u4_blk"], [out_name + "_u4_f32"], name=EMB_NODE_NAME + "_u4_f32", to=TensorProto.FLOAT),
        helper.make_node("Sub", [out_name + "_u4_f32", EMB_NODE_NAME + "_c8"], [out_name + "_s4_f32"], name=EMB_NODE_NAME + "_sub8"),
        helper.make_node("Gather", [EMB_INIT_NAME + "_int4_scale", ids_name], [out_name + "_sc_f16"], name=EMB_NODE_NAME + "_g_sc", axis=0),
        helper.make_node("Cast", [out_name + "_sc_f16"], [out_name + "_sc_f32"], name=EMB_NODE_NAME + "_sc_f32", to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", [out_name + "_sc_f32", EMB_NODE_NAME + "_unsq_ax"], [out_name + "_sc_u"], name=EMB_NODE_NAME + "_sc_unsq"),
        helper.make_node("Mul", [out_name + "_s4_f32", out_name + "_sc_u"], [out_name + "_deq_blk"], name=EMB_NODE_NAME + "_deq_mul"),
        helper.make_node("Reshape", [out_name + "_deq_blk", EMB_NODE_NAME + "_shape_out"], [out_name], name=EMB_NODE_NAME + "_resh_out"),
    ]
    del m.graph.node[node_idx]
    for nd in reversed(nodes):
        m.graph.node.insert(node_idx, nd)
    onnx.save(m, str(dst_path))


def main() -> None:
    out_dir = ROOT / "checkpoints/onnx_h10_ultrabert150m"
    enc_base = out_dir / "p3a_encoder_w4a32.onnx"
    dec_base = out_dir / "p3a_decoder_w4a32.onnx"
    heads_fp16 = out_dir / "p3a_heads_fp16.npz"
    tok_dir = out_dir / "tokenizer"
    tok_mb = round(sum(p.stat().st_size for p in tok_dir.rglob("*") if p.is_file()) / (1024 * 1024), 2)
    heads_mb = round(heads_fp16.stat().st_size / (1024 * 1024), 2)
    dec_mb = round(dec_base.stat().st_size / (1024 * 1024), 2)

    print(f"Loading base W4A32 encoder: {enc_base}", flush=True)
    src_model = onnx.load(str(enc_base))

    enc_fp16 = out_dir / "p3a_encoder_w4a32_emb_fp16.onnx"
    enc_int8 = out_dir / "p3a_encoder_w4a32_emb_int8.onnx"
    enc_int4 = out_dir / "p3a_encoder_w4a32_emb_int4.onnx"

    print("Building FP16-Gather, Per-Row INT8-Gather, and Block-32 INT4-Gather variants ...", flush=True)
    build_emb_fp16(src_model, enc_fp16)
    build_emb_int8_per_row(src_model, enc_int8)
    build_emb_int4_block32(src_model, enc_int4, block_size=32)

    # Verify numerical parity vs base W4A32 encoder on dummy dynamic shape (1, 37)
    rng = np.random.default_rng(42)
    d_ids = rng.integers(1, 49000, size=(1, 37), dtype=np.int64)
    d_rel = rng.integers(0, 18, size=(1, 37, 37), dtype=np.int64)
    d_msk = np.ones((1, 37), dtype=np.int64)
    ref_out = ort.InferenceSession(str(enc_base), providers=["CPUExecutionProvider"]).run(
        None, {"input_ids": d_ids, "rel_ids": d_rel, "attention_mask": d_msk}
    )[0]

    variants = [
        ("onnx_w4a32_emb_fp16_cpu", enc_fp16),
        ("onnx_w4a32_emb_int8_cpu", enc_int8),
        ("onnx_w4a32_emb_int4_cpu", enc_int4),
    ]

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

    for vname, ep in variants:
        cur_out = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"]).run(
            None, {"input_ids": d_ids, "rel_ids": d_rel, "attention_mask": d_msk}
        )[0]
        diff = np.abs(ref_out - cur_out)
        max_diff = float(np.max(diff))
        mean_diff = float(np.mean(diff))

        enc_mb = round(ep.stat().st_size / (1024 * 1024), 2)
        tot_mb = round(enc_mb + dec_mb + heads_mb + tok_mb, 2)
        rep["artifact_sizes"][vname] = {
            "encoder_mb": enc_mb,
            "decoder_mb": dec_mb,
            "heads_fp16_mb": heads_mb,
            "tokenizer_dir_mb": tok_mb,
            "total_with_tokenizer_mb": tot_mb,
            "encoder_max_abs_diff_vs_w4a32": round(max_diff, 6),
            "encoder_mean_abs_diff_vs_w4a32": round(mean_diff, 6),
        }

        runner = ONNXPointerIRRunner(ep, dec_base, heads_fp16, d_model=384, intra_op_threads=4)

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

        t0 = time.perf_counter()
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
            f"[{vname}] {tot_mb} MB (enc={enc_mb} MB | max_diff={max_diff:.4f}, mean={mean_diff:.5f}) | "
            f"iid={r_iid['overall_acc_pct']}% us={r_uns['overall_acc_pct']}% | "
            f"Spider Dev EX={r_sp['ex_raw_gold_pct']}% ({r_sp['total_p50_ms']}ms p50) | "
            f"Spider-Syn EX={r_syn['ex_raw_gold_pct']}% ({r_syn['total_p50_ms']}ms p50, {r_syn['total_p95_ms']}ms p95) ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

    report_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {report_path}", flush=True)


if __name__ == "__main__":
    main()
