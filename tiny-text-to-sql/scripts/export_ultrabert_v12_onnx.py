"""Export M4_UltraBERT_v12_150M_GRPO to pure-CPU W4A32 + Block-32 INT4 Embeddings (~103.5 MB)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compress_ultrabert_embeddings import build_emb_int4_block32
from scripts.export_p3a_onnx import DecoderONNXWrapper, EncoderONNXWrapper, ONNXPointerIRRunner
from scripts.quantize_ultrabert_weight_only import quantize_nbits
from scripts.run_pilot import _schema_from_dict, load_jsonl
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


def main() -> None:
    ckpt_path = ROOT / "checkpoints/h11/M4_UltraBERT_v12_150M_GRPO.pt"
    out_dir = ROOT / "checkpoints/onnx_h11_ultrabert_v12"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    model = PointerIRModel(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])
    tok = HFWordPieceWrapper(cfg.pretrained_name)

    tok_dir = out_dir / "tokenizer"
    tok._tok.save_pretrained(str(tok_dir))
    tok_mb = sum(p.stat().st_size for p in tok_dir.rglob("*") if p.is_file()) / (1024 * 1024)

    # Save FP16 pointer heads
    head_keys = [
        "ir_emb.weight",
        "table_in_proj.weight", "table_in_proj.bias",
        "col_in_proj.weight", "col_in_proj.bias",
        "fk_combine.weight", "fk_combine.bias",
        "span_in_proj.weight", "span_in_proj.bias",
        "ir_out.weight", "ir_out.bias",
        "ptr_q.weight", "ptr_q.bias",
        "ptr_k.weight", "ptr_k.bias",
        "span_q.weight", "span_q.bias",
        "span_k.weight", "span_k.bias",
    ]
    sd = model.state_dict()
    heads_path = out_dir / "p3a_heads_fp16.npz"
    np.savez(heads_path, **{k: sd[k].detach().cpu().numpy().astype(np.float16) for k in head_keys})
    heads_mb = heads_path.stat().st_size / (1024 * 1024)

    # Export FP32 encoder & decoder
    enc_fp32 = out_dir / "p3a_encoder_fp32.onnx"
    dec_fp32 = out_dir / "p3a_decoder_fp32.onnx"
    enc_w = EncoderONNXWrapper(model).eval()
    dec_w = DecoderONNXWrapper(model).eval()

    S_d, T_d, D = 32, 4, cfg.d_model
    d_ids = torch.ones((1, S_d), dtype=torch.long)
    d_rel = torch.zeros((1, S_d, S_d), dtype=torch.long)
    d_msk = torch.ones((1, S_d), dtype=torch.long)
    torch.onnx.export(
        enc_w, (d_ids, d_rel, d_msk), str(enc_fp32),
        input_names=["input_ids", "rel_ids", "attention_mask"],
        output_names=["enc_memory"],
        dynamic_axes={"input_ids": {1: "seq_len"}, "rel_ids": {1: "seq_len", 2: "seq_len"}, "attention_mask": {1: "seq_len"}, "enc_memory": {1: "seq_len"}},
        opset_version=18,
    )
    d_dec = torch.randn((1, T_d, D), dtype=torch.float32)
    d_mem = torch.randn((1, S_d, D), dtype=torch.float32)
    torch.onnx.export(
        dec_w, (d_dec, d_mem), str(dec_fp32),
        input_names=["dec_in", "enc_memory"],
        output_names=["dec_h"],
        dynamic_axes={"dec_in": {1: "dec_len"}, "enc_memory": {1: "seq_len"}, "dec_h": {1: "dec_len"}},
        opset_version=18,
    )

    # Quantize to W4A32 + Block-32 INT4 Gather embeddings
    enc_w4 = out_dir / "p3a_encoder_w4a32.onnx"
    dec_w4 = out_dir / "p3a_decoder_w4a32.onnx"
    enc_w4_e4 = out_dir / "p3a_encoder_w4a32_emb_int4.onnx"
    print("Quantizing W4A32 MatMulNBits (block=32) ...", flush=True)
    quantize_nbits(enc_fp32, enc_w4, bits=4, block_size=32)
    quantize_nbits(dec_fp32, dec_w4, bits=4, block_size=32)
    print("Compressing Gather embeddings to Block-32 packed INT4 ...", flush=True)
    build_emb_int4_block32(onnx.load(str(enc_w4)), enc_w4_e4, block_size=32)

    enc_mb = enc_w4_e4.stat().st_size / (1024 * 1024)
    dec_mb = dec_w4.stat().st_size / (1024 * 1024)
    total_mb = enc_mb + dec_mb + heads_mb + tok_mb

    # Quick pure-CPU smoke latency check on 25 val_unseen_schema rows
    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    val_rows = load_jsonl(synth_dir / "val_unseen_schema.jsonl")[:25]
    runner = ONNXPointerIRRunner(enc_w4_e4, dec_w4, heads_path, d_model=cfg.d_model)
    lats = []
    for r in val_rows:
        sc = schemas[r["db_id"]]
        enc = encode_example(r["question_tokens"], sc, tok, max_seq_len=cfg.max_seq_len)
        _toks, _te, tt = runner.decode_constrained(enc, sc, len(r["question_tokens"]), abstain_threshold=0.85)
        lats.append(tt)

    report = {
        "model": "M4_UltraBERT_v12_150M_GRPO",
        "ir_vocab_size": cfg.ir_vocab_size,
        "max_dec_len": cfg.max_dec_len,
        "encoder_w4a32_emb4_mb": round(enc_mb, 2),
        "decoder_w4a32_mb": round(dec_mb, 2),
        "heads_fp16_mb": round(heads_mb, 2),
        "tokenizer_mb": round(tok_mb, 2),
        "total_bundle_mb": round(total_mb, 2),
        "cpu_4t_p50_ms": round(statistics.median(lats), 2),
    }
    rep_path = ROOT / "data/results/ultrabert_v12_onnx_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
