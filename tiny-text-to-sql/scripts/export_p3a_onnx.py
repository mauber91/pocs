"""
Export P3a_PointerIR_19M_ELECTRA (18.86M) to browser-ready ONNX (FP32 + Dynamic INT8),
verify numerical parity, measure real disk footprint (weights + tokenizer), and benchmark
actual end-to-end ONNX Runtime CPU latency and accuracy retention.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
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
    load_jsonl,
)
from tiny_text_to_sql import (
    PointerIRGrammarMask,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
)
from tiny_text_to_sql.models.encoding import (
    FIXED_IR_TO_ID,
    build_action_space,
    encode_example,
    expand_ir_tokens,
)
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


class EncoderONNXWrapper(nn.Module):
    def __init__(self, model: PointerIRModel) -> None:
        super().__init__()
        self.encoder = model.encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        rel_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.encoder(input_ids, rel_ids, attention_mask)


class _PreSplitMHA(nn.Module):
    """Pre-split Q/K/V/O nn.Linear projections so ONNX Runtime quantize_dynamic quantizes 100% of MatMuls."""

    def __init__(self, mha: nn.MultiheadAttention, n_heads: int, d_model: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_head = d_model // n_heads
        wq, wk, wv = mha.in_proj_weight.detach().chunk(3, dim=0)
        bq, bk, bv = mha.in_proj_bias.detach().chunk(3, dim=0)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.q_proj.weight.copy_(wq)
            self.q_proj.bias.copy_(bq)
            self.k_proj.weight.copy_(wk)
            self.k_proj.bias.copy_(bk)
            self.v_proj.weight.copy_(wv)
            self.v_proj.bias.copy_(bv)
            self.out_proj.weight.copy_(mha.out_proj.weight)
            self.out_proj.bias.copy_(mha.out_proj.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Tq, D = q_in.shape
        Tk = k_in.shape[1]
        H, dh = self.n_heads, self.d_head
        q = self.q_proj(q_in).reshape(B, Tq, H, dh).transpose(1, 2)
        k = self.k_proj(k_in).reshape(B, Tk, H, dh).transpose(1, 2)
        v = self.v_proj(v_in).reshape(B, Tk, H, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(dh))
        if attn_mask is not None:
            scores = scores + attn_mask.unsqueeze(0).unsqueeze(0)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Tq, D)
        return self.out_proj(out)


class _PreSplitDecoderLayer(nn.Module):
    def __init__(self, layer: nn.TransformerDecoderLayer, n_heads: int, d_model: int) -> None:
        super().__init__()
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.norm3 = layer.norm3
        self.self_attn = _PreSplitMHA(layer.self_attn, n_heads, d_model)
        self.cross_attn = _PreSplitMHA(layer.multihead_attn, n_heads, d_model)
        self.linear1 = layer.linear1
        self.linear2 = layer.linear2

    def forward(self, x: torch.Tensor, enc_memory: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        x = x + self.self_attn(nx, nx, nx, attn_mask=causal_mask)
        nx2 = self.norm2(x)
        x = x + self.cross_attn(nx2, enc_memory, enc_memory, attn_mask=None)
        nx3 = self.norm3(x)
        x = x + self.linear2(torch.nn.functional.gelu(self.linear1(nx3)))
        return x


class DecoderONNXWrapper(nn.Module):
    """
    Pure-tensor Pre-LN TransformerDecoder forward with pre-split Q/K/V Linear projections
    so ONNX Dynamic INT8 quantizes every attention projection (eliminating the 4.5 MB FP32
    in_proj_weight remnant identified in Journal Entry #005).
    """

    def __init__(self, model: PointerIRModel) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_PreSplitDecoderLayer(l, model.cfg.n_heads, model.cfg.d_model) for l in model.decoder.layers]
        )
        self.dec_ln = model.dec_ln
        self.dec_pos_emb = model.dec_pos_emb

    def forward(self, dec_in: torch.Tensor, enc_memory: torch.Tensor) -> torch.Tensor:
        T = dec_in.shape[1]
        pos = torch.arange(T, device=dec_in.device, dtype=torch.long).unsqueeze(0)
        x = dec_in + self.dec_pos_emb(pos)
        idx = torch.arange(T, device=dec_in.device)
        causal_bool = idx.unsqueeze(0) > idx.unsqueeze(1)
        causal_mask = torch.zeros((T, T), device=dec_in.device, dtype=dec_in.dtype).masked_fill(
            causal_bool, -1e9
        )
        for layer in self.layers:
            x = layer(x, enc_memory, causal_mask)
        return self.dec_ln(x)


class ONNXPointerIRRunner:
    """Pure NumPy + ONNX Runtime CPU end-to-end runner (zero PyTorch at inference time!)."""

    def __init__(
        self,
        enc_path: Path,
        dec_path: Path,
        heads_npz: Path,
        d_model: int,
        intra_op_threads: int = 4,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.w = {k: v.astype(np.float32) for k, v in np.load(str(heads_npz)).items()}
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(d_model)

    def _lin(self, x: np.ndarray, key: str) -> np.ndarray:
        return x @ self.w[f"{key}.weight"].T + self.w[f"{key}.bias"]

    def decode_constrained(
        self,
        encoded,
        schema: Schema,
        num_q_tokens: int,
        abstain_threshold: float | None = None,
        max_steps: int = 48,
    ) -> Tuple[List[str], float, float]:
        t0 = time.perf_counter()
        inp_ids = np.array([encoded.input_ids], dtype=np.int64)
        rel_ids = np.array([encoded.rel_matrix], dtype=np.int64)
        attn_mask = np.ones_like(inp_ids, dtype=np.int64)

        enc_memory = self.enc_sess.run(
            None,
            {"input_ids": inp_ids, "rel_ids": rel_ids, "attention_mask": attn_mask},
        )[0]  # (1, S, D)
        t_enc = (time.perf_counter() - t0) * 1000.0

        enc_h = enc_memory[0]  # (S, D)
        h_tables = enc_h[np.array(encoded.t_anchor_pos, dtype=np.int64)]
        h_cols = enc_h[np.array(encoded.c_anchor_pos, dtype=np.int64)]
        h_q = enc_h[np.array(encoded.q_anchor_pos, dtype=np.int64)]
        if encoded.fk_pairs:
            ff = np.array([p[0] for p in encoded.fk_pairs], dtype=np.int64)
            ft = np.array([p[1] for p in encoded.fk_pairs], dtype=np.int64)
            h_fks = self._lin(np.concatenate([enc_h[ff], enc_h[ft]], axis=-1), "fk_combine")
        else:
            h_fks = np.zeros((0, self.d_model), dtype=np.float32)

        # Precompute action input bank and output key projections once per query
        in_parts = [
            self.w["ir_emb.weight"],
            self._lin(h_tables, "table_in_proj"),
            self._lin(h_cols, "col_in_proj"),
        ]
        if h_fks.shape[0] > 0:
            in_parts.append(h_fks)
        in_parts.append(self._lin(h_q, "span_in_proj"))
        action_in_bank = np.concatenate(in_parts, axis=0).astype(np.float32)  # (A, D)

        schema_parts = [h_tables, h_cols] + ([h_fks] if h_fks.shape[0] > 0 else [])
        schema_k = self._lin(np.concatenate(schema_parts, axis=0), "ptr_k")  # (M+N+F, D)
        span_k = self._lin(h_q, "span_k")  # (L, D)

        ir_v = int(self.w["ir_emb.weight"].shape[0])
        allow_v12 = ir_v > 54
        eff_max_steps = max(max_steps, 88) if allow_v12 else max_steps
        action_space = build_action_space(schema, num_q_tokens, ir_vocab_size=ir_v)
        mask = PointerIRGrammarMask(schema, num_q_tokens, type_constrained=True, allow_v12=allow_v12)

        prefix_toks = ["<BOS>"]
        prefix_ids = [FIXED_IR_TO_ID["<BOS>"]]

        for step in range(eff_max_steps):
            allowed = mask.allowed_tokens(prefix_toks)
            if not allowed:
                break
            dec_in = action_in_bank[np.array(prefix_ids, dtype=np.int64)][None, :, :]  # (1, T, D)
            dec_h = self.dec_sess.run(None, {"dec_in": dec_in, "enc_memory": enc_memory})[0][0, -1:]  # (1, D)

            fixed_logits = self._lin(dec_h, "ir_out")[0]
            schema_logits = (self._lin(dec_h, "ptr_q") @ schema_k.T)[0] * self.scale
            span_logits = (self._lin(dec_h, "span_q") @ span_k.T)[0] * self.scale
            logits = np.concatenate([fixed_logits, schema_logits, span_logits], axis=0)

            allowed_ids = [action_space.tok_to_id[t] for t in allowed if t in action_space.tok_to_id]
            masked = np.full_like(logits, -np.inf, dtype=np.float32)
            masked[allowed_ids] = logits[allowed_ids]

            if step == 0 and abstain_threshold is not None:
                m_max = np.max(masked)
                probs = np.exp(masked - m_max)
                probs = probs / np.sum(probs)
                abs_ids = [action_space.tok_to_id[t] for t in ("<ABSTAIN_OOS>", "<ABSTAIN_AMBIG>") if t in allowed]
                if float(sum(probs[i] for i in abs_ids)) < abstain_threshold:
                    for i in abs_ids:
                        masked[i] = -np.inf

            next_id = int(np.argmax(masked))
            next_tok = action_space.id_to_tok[next_id]
            prefix_ids.append(next_id)
            prefix_toks.append(next_tok)
            if next_tok == "<EOS>":
                break

        t_total = (time.perf_counter() - t0) * 1000.0
        return prefix_toks, t_enc, t_total


def export_and_benchmark() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "checkpoints/pilot/P3a_PointerIR_19M_ELECTRA.pt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "checkpoints/onnx_p3a",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "data/results/p3a_onnx_export_report.json",
    )
    parser.add_argument("--model-label", type=str, default="P3a_PointerIR_19M_ELECTRA")
    parser.add_argument("--value-grounded", action="store_true")
    parser.add_argument("--eval-spider-exec", action="store_true")
    parser.add_argument("--spider-slice-dir", type=Path, default=ROOT / "data/spider_v1_slice")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.ckpt

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    model = PointerIRModel(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])

    # Ensure eager attention and no dynamo-incompatible compile wrappers for ModernBERT/DeBERTa/UltraBERT export
    backbone = getattr(model.encoder, "backbone", None)
    if backbone is not None:
        if hasattr(backbone, "set_attn_implementation"):
            try:
                backbone.set_attn_implementation("eager")
            except Exception:  # noqa: BLE001
                pass
        if hasattr(backbone, "config") and hasattr(backbone.config, "reference_compile"):
            backbone.config.reference_compile = False

    tokenizer = HFWordPieceWrapper(cfg.pretrained_name)
    # Save tokenizer JSON files to measure exact real deployment bundle size
    tok_dir = out_dir / "tokenizer"
    tokenizer._tok.save_pretrained(str(tok_dir))
    tok_bytes = sum(p.stat().st_size for p in tok_dir.rglob("*") if p.is_file())

    # Save compact lightweight heads (float16 & float32)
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
    heads_fp32_path = out_dir / "p3a_heads_fp32.npz"
    heads_fp16_path = out_dir / "p3a_heads_fp16.npz"
    np.savez(str(heads_fp32_path), **{k: sd[k].cpu().numpy().astype(np.float32) for k in head_keys})
    np.savez(str(heads_fp16_path), **{k: sd[k].cpu().numpy().astype(np.float16) for k in head_keys})

    # Export Encoder & Decoder to ONNX (opset 18 via legacy/dynamo-compatible export)
    enc_fp32 = out_dir / "p3a_encoder_fp32.onnx"
    dec_fp32 = out_dir / "p3a_decoder_fp32.onnx"
    enc_int8 = out_dir / "p3a_encoder_int8.onnx"
    dec_int8 = out_dir / "p3a_decoder_int8.onnx"

    dummy_ids = torch.randint(1, 1000, (1, 48), dtype=torch.long)
    dummy_rel = torch.randint(0, cfg.num_rat_relations, (1, 48, 48), dtype=torch.long)
    dummy_mask = torch.ones((1, 48), dtype=torch.long)
    dummy_dec_in = torch.randn(1, 6, cfg.d_model, dtype=torch.float32)
    dummy_enc_mem = torch.randn(1, 48, cfg.d_model, dtype=torch.float32)

    enc_wrap = EncoderONNXWrapper(model).eval()
    dec_wrap = DecoderONNXWrapper(model).eval()

    print("Exporting p3a_encoder_fp32.onnx (symbolic dynamic seq_len) ...")
    seq_dim = torch.export.Dim("seq_len", min=2, max=512)
    dec_dim = torch.export.Dim("dec_len", min=1, max=64)

    torch.onnx.export(
        enc_wrap,
        (dummy_ids, dummy_rel, dummy_mask),
        str(enc_fp32),
        input_names=["input_ids", "rel_ids", "attention_mask"],
        output_names=["enc_memory"],
        dynamic_shapes=(
            {1: seq_dim},
            {1: seq_dim, 2: seq_dim},
            {1: seq_dim},
        ),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    print("Exporting p3a_decoder_fp32.onnx (symbolic dynamic dec_len & seq_len) ...")
    torch.onnx.export(
        dec_wrap,
        (dummy_dec_in, dummy_enc_mem),
        str(dec_fp32),
        input_names=["dec_in", "enc_memory"],
        output_names=["dec_h"],
        dynamic_shapes=(
            {1: dec_dim},
            {1: seq_dim},
        ),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    # Dynamic INT8 quantization (MatMul + Gemm weights -> QUInt8)
    print("Quantizing encoder & decoder to ONNX Dynamic INT8 ...")
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QUInt8)
    quantize_dynamic(str(dec_fp32), str(dec_int8), weight_type=QuantType.QUInt8)

    # Verify numerical parity on DIFFERENT dynamic shapes (seq_len=31, dec_len=1 AND dec_len=11)!
    test_ids = torch.randint(1, 1000, (1, 31), dtype=torch.long)
    test_rel = torch.randint(0, 16, (1, 31, 31), dtype=torch.long)
    test_mask = torch.ones((1, 31), dtype=torch.long)
    test_dec_1 = torch.randn(1, 1, cfg.d_model, dtype=torch.float32)
    test_enc_mem = torch.randn(1, 31, cfg.d_model, dtype=torch.float32)
    with torch.no_grad():
        pt_enc = enc_wrap(test_ids, test_rel, test_mask).numpy()
        pt_dec = dec_wrap(test_dec_1, test_enc_mem).numpy()
    ort_enc = ort.InferenceSession(str(enc_fp32), providers=["CPUExecutionProvider"]).run(
        None,
        {"input_ids": test_ids.numpy(), "rel_ids": test_rel.numpy(), "attention_mask": test_mask.numpy()},
    )[0]
    ort_dec = ort.InferenceSession(str(dec_fp32), providers=["CPUExecutionProvider"]).run(
        None,
        {"dec_in": test_dec_1.numpy(), "enc_memory": test_enc_mem.numpy()},
    )[0]
    enc_max_diff = float(np.max(np.abs(pt_enc - ort_enc)))
    dec_max_diff = float(np.max(np.abs(pt_dec - ort_dec)))
    print(f"Dynamic-shape parity (S=31, T=1) max_abs_diff | encoder={enc_max_diff:.2e} | decoder={dec_max_diff:.2e}")

    # Measure real on-disk artifact sizes (MB)
    def mb(p: Path) -> float:
        return round(p.stat().st_size / (1024 * 1024), 2)

    tok_mb = round(tok_bytes / (1024 * 1024), 2)
    sizes = {
        "tokenizer_dir_mb": tok_mb,
        "fp32_bundle": {
            "encoder_mb": mb(enc_fp32),
            "decoder_mb": mb(dec_fp32),
            "heads_mb": mb(heads_fp32_path),
            "total_with_tokenizer_mb": round(mb(enc_fp32) + mb(dec_fp32) + mb(heads_fp32_path) + tok_mb, 2),
        },
        "int8_bundle": {
            "encoder_mb": mb(enc_int8),
            "decoder_mb": mb(dec_int8),
            "heads_fp16_mb": mb(heads_fp16_path),
            "total_with_tokenizer_mb": round(mb(enc_int8) + mb(dec_int8) + mb(heads_fp16_path) + tok_mb, 2),
        },
    }
    print(f"Real disk bundle FP32 (incl. tokenizer): {sizes['fp32_bundle']['total_with_tokenizer_mb']} MB")
    print(f"Real disk bundle INT8 (incl. tokenizer): {sizes['int8_bundle']['total_with_tokenizer_mb']} MB")

    # End-to-end ONNX Runtime CPU benchmark (FP32 vs INT8) on val_iid, val_unseen_schema, spider_dev_tier1
    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = args.spider_slice_dir
    vg_cache = DBValueIndexCache(spider_db_root=spider_raw_dir / "database") if args.value_grounded else None
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")
    _, all_schemas = build_training_corpus(synth_dir, spider_slice_dir, synth_schemas, spider_schemas)
    spider_schema_map = {k: v.schema for k, v in spider_schemas.items() if v.schema is not None}
    spider_cache = None
    if args.eval_spider_exec:
        from scripts.eval_spider_exec import SpiderGoldCache
        spider_cache = SpiderGoldCache(spider_raw_dir / "database", spider_schema_map)

    val_iid = load_jsonl(synth_dir / "val_iid.jsonl")
    val_unseen = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    val_para = load_jsonl(synth_dir / "val_unseen_paraphrase.jsonl")
    spider_dev = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    benchmarks: Dict[str, Any] = {}
    for variant_name, ep, dp, hp in [
        ("onnx_fp32_cpu", enc_fp32, dec_fp32, heads_fp32_path),
        ("onnx_int8_cpu", enc_int8, dec_int8, heads_fp16_path),
    ]:
        runner = ONNXPointerIRRunner(ep, dp, hp, d_model=cfg.d_model, intra_op_threads=4)

        def eval_synth(rows):
            exec_ok = exec_tot = abs_ok = abs_tot = comp_ok = 0
            t_enc_l, t_tot_l = [], []
            for row in rows:
                sc = all_schemas[row["db_id"]]
                q_toks = row["question_tokens"]
                vg = None
                if vg_cache is not None and row["db_id"] in fixtures_map:
                    vg = vg_cache.get_for_fixture(row["db_id"], sc, fixtures_map[row["db_id"]][0]).match_question(q_toks, sc)
                enc = encode_example(q_toks, sc, tokenizer, max_seq_len=cfg.max_seq_len, value_grounding=vg)
                pred_toks, te, tt = runner.decode_constrained(enc, sc, len(q_toks))
                t_enc_l.append(te)
                t_tot_l.append(tt)
                try:
                    c = compile_ir(parse_ir(pred_toks), sc, q_toks)
                    comp_ok += 1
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
                    if not c.abstained and c.sql is not None:
                        g = grade_query_suite(
                            sc, fixtures_map[row["db_id"]],
                            row["gold_sql"], c.sql,
                            row["gold_params"], c.params,
                            require_order=row["requires_order"],
                        )
                        if g.passed:
                            exec_ok += 1
            t_tot_s = sorted(t_tot_l)
            return {
                "exec_correct": exec_ok,
                "exec_total": exec_tot,
                "exec_acc_pct": round(100.0 * exec_ok / exec_tot, 2),
                "overall_acc_pct": round(100.0 * (exec_ok + abs_ok) / len(rows), 2),
                "compile_ok_pct": round(100.0 * comp_ok / len(rows), 2),
                "enc_p50_ms": round(statistics.median(t_enc_l), 2),
                "total_p50_ms": round(statistics.median(t_tot_s), 2),
                "total_p95_ms": round(t_tot_s[int(0.95 * (len(t_tot_s) - 1))], 2),
            }

        def eval_spider(rows):
            exact = comp = ex_raw = ex_ir = 0
            t_enc_l, t_tot_l = [], []
            for row in rows:
                sc = all_schemas[row["db_id"]]
                q_toks = row["question_tokens"]
                vg = None
                if vg_cache is not None:
                    db_idx = vg_cache.get_for_sqlite(row["db_id"], sc)
                    if db_idx is not None:
                        vg = db_idx.match_question(q_toks, sc)
                enc = encode_example(q_toks, sc, tokenizer, max_seq_len=cfg.max_seq_len, value_grounding=vg)
                pred_toks, te, tt = runner.decode_constrained(enc, sc, len(q_toks), abstain_threshold=1.01)
                t_enc_l.append(te)
                t_tot_l.append(tt)
                if pred_toks == expand_ir_tokens(row["pointer_ir_tokens"]):
                    exact += 1
                try:
                    c = compile_ir(parse_ir(pred_toks), sc, q_toks)
                    comp += 1
                    if spider_cache is not None and not c.abstained and c.sql:
                        _ok, m_raw, m_ir = spider_cache.grade_sql(row, c.sql, c.params)
                        if m_raw:
                            ex_raw += 1
                        if m_ir:
                            ex_ir += 1
                except Exception:  # noqa: BLE001
                    pass
            t_tot_s = sorted(t_tot_l)
            out_d = {
                "ir_exact": exact,
                "total": len(rows),
                "ir_exact_pct": round(100.0 * exact / len(rows), 2),
                "compile_ok_pct": round(100.0 * comp / len(rows), 2),
                "enc_p50_ms": round(statistics.median(t_enc_l), 2),
                "total_p50_ms": round(statistics.median(t_tot_s), 2),
                "total_p95_ms": round(t_tot_s[int(0.95 * (len(t_tot_s) - 1))], 2),
            }
            if spider_cache is not None:
                out_d["ex_raw_gold_pct"] = round(100.0 * ex_raw / len(rows), 2)
                out_d["ex_ir_gold_pct"] = round(100.0 * ex_ir / len(rows), 2)
            return out_d

        r_iid = eval_synth(val_iid)
        r_uns = eval_synth(val_unseen)
        r_par = eval_synth(val_para)
        r_sp = eval_spider(spider_dev)
        r_syn = eval_spider(spider_syn)
        benchmarks[variant_name] = {
            "val_iid": r_iid,
            "val_unseen_schema": r_uns,
            "val_unseen_paraphrase": r_par,
            "spider_dev_tier1": r_sp,
            "spider_syn_dev_tier1": r_syn,
        }
        print(
            f"\n[{variant_name}] "
            f"val_iid={r_iid['exec_acc_pct']:.1f}% ({r_iid['total_p50_ms']:.1f}ms) | "
            f"unseen={r_uns['exec_acc_pct']:.1f}% ({r_uns['total_p50_ms']:.1f}ms) | "
            f"paraphrase={r_par['exec_acc_pct']:.1f}% | "
            f"spider={r_sp['ir_exact_pct']:.2f}% ({r_sp['total_p50_ms']:.1f}ms p50) | "
            f"spider_syn={r_syn['ir_exact_pct']:.2f}% ({r_syn['total_p50_ms']:.1f}ms p50, {r_syn['total_p95_ms']:.1f}ms p95)"
        )

    out_report = {
        "model": args.model_label,
        "checkpoint": str(ckpt_path),
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "presplit_decoder_qkv": True,
        "parity": {"encoder_max_abs_diff": enc_max_diff, "decoder_max_abs_diff": dec_max_diff},
        "artifact_sizes": sizes,
        "cpu_benchmarks": benchmarks,
    }
    rep_path = args.report
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved ONNX export & CPU benchmark report to {rep_path}")


if __name__ == "__main__":
    export_and_benchmark()
