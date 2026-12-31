"""
Phase 3 Downward Size-Frontier Study (~5M -> 9.1M -> 10.7M -> 13.1M vs. 18.86M P3a_H6 Teacher).

Uses tokenizer-agnostic step-level Soft-Logit KL Knowledge Distillation (alpha=0.5, T=2.0) from
our frozen 18.86M `P3a_H6_full131_Inkling2Mini` teacher on the 10,367-example Inkling-augmented
training corpus (ZERO peeking at spider_dev, spider_syn_dev, or test_sealed!):
  - S1_Scratch_5M_KD:    4.97M from-scratch factorized RAT Enc-Dec (V=7,982, E=96, d=192, 5L+3L)
  - S2_PrunedEL_9M_KD:   9.12M structured-pruned from P3a_H6 (2L ELECTRA [0,11] + 1L RAT + 2L Dec)
  - S3_PrunedEL_11M_KD: 10.70M structured-pruned from P3a_H6 (4L ELECTRA [0,3,7,11] + 1L RAT + 2L Dec)
  - S4_PrunedEL_13M_KD: 13.07M structured-pruned from P3a_H6 (6L ELECTRA [0,2,4,6,8,11] + 2L RAT + 2L Dec)

Saves checkpoints to `checkpoints/frontier/` and incremental results to
`data/results/size_frontier_results.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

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
    collate_pointer_batch,
    eval_pointer_on_spider,
    eval_pointer_on_synthetic,
    load_jsonl,
    precompute_pointer_dataset,
    set_seed,
)
from scripts.train_p3a_v2 import eval_spider_beam4_and_taxonomy
from tiny_text_to_sql import DatabaseFixture, Schema, load_spider_tables
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
)
from tiny_text_to_sql.models.tokenization import CustomBPETokenizer, HFWordPieceWrapper


def init_pruned_student_from_teacher(
    student: PointerIRModel,
    teacher: PointerIRModel,
    keep_enc_indices: Sequence[int],
    keep_rat_indices: Sequence[int],
    keep_dec_indices: Sequence[int],
) -> None:
    """Minitron/DistilBERT-style structured layer pruning directly from fine-tuned P3a_H6 teacher."""
    with torch.no_grad():
        # Copy ELECTRA embeddings + projection + final_ln
        student.encoder.backbone.embeddings.load_state_dict(teacher.encoder.backbone.embeddings.state_dict())
        if hasattr(student.encoder.backbone, "embeddings_project"):
            student.encoder.backbone.embeddings_project.load_state_dict(
                teacher.encoder.backbone.embeddings_project.state_dict()
            )
        # Copy selected evenly spaced ELECTRA encoder layers
        for dst_i, src_i in enumerate(keep_enc_indices):
            student.encoder.backbone.encoder.layer[dst_i].load_state_dict(
                teacher.encoder.backbone.encoder.layer[src_i].state_dict()
            )
        # Copy selected RAT adapter layers + encoder final LN
        for dst_i, src_i in enumerate(keep_rat_indices):
            student.encoder.rat_layers[dst_i].load_state_dict(
                teacher.encoder.rat_layers[src_i].state_dict()
            )
        student.encoder.final_ln.load_state_dict(teacher.encoder.final_ln.state_dict())

        # Copy selected decoder layers + norms + pos emb + ALL pointer/span/IR heads
        for dst_i, src_i in enumerate(keep_dec_indices):
            student.decoder.layers[dst_i].load_state_dict(teacher.decoder.layers[src_i].state_dict())
        student.dec_ln.load_state_dict(teacher.dec_ln.state_dict())
        student.dec_pos_emb.load_state_dict(teacher.dec_pos_emb.state_dict())
        for attr in (
            "ir_emb",
            "table_in_proj",
            "col_in_proj",
            "fk_combine",
            "span_in_proj",
            "ir_out",
            "ptr_q",
            "ptr_k",
            "span_q",
            "span_k",
        ):
            getattr(student, attr).load_state_dict(getattr(teacher, attr).state_dict())


def kd_loss_step(
    student_logits: Sequence[torch.Tensor],
    teacher_logits: Sequence[torch.Tensor],
    target_action_seqs: Sequence[List[int]],
    alpha: float = 0.5,
    temp: float = 2.0,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    losses: List[torch.Tensor] = []
    for s_log, t_log, tgt_seq in zip(student_logits, teacher_logits, target_action_seqs):
        targets = torch.tensor(tgt_seq[1:], dtype=torch.long, device=s_log.device)
        ce = F.cross_entropy(s_log, targets, label_smoothing=label_smoothing)
        # Soft-logit KL divergence over identical dynamic ActionSpace
        t_prob = F.softmax(t_log.float() / temp, dim=-1)
        s_log_prob = F.log_softmax(s_log.float() / temp, dim=-1)
        kl = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (temp * temp)
        losses.append((1.0 - alpha) * ce + alpha * kl)
    return torch.stack(losses).mean()


def train_student_kd(
    run_name: str,
    cfg: PointerIRModelConfig,
    student_tok,
    teacher_model: PointerIRModel,
    teacher_tok: HFWordPieceWrapper,
    train_rows: Sequence[Dict[str, Any]],
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    device: torch.device,
    epochs: int,
    lr_enc: float,
    lr_other: float,
    batch_size: int = 32,
    seed: int = 42,
    keep_enc_indices: Optional[Sequence[int]] = None,
    keep_rat_indices: Optional[Sequence[int]] = None,
    keep_dec_indices: Optional[Sequence[int]] = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 2.0,
) -> Dict[str, Any]:
    set_seed(seed)
    print(f"\n================ Training {run_name} (epochs={epochs}, kd_alpha={kd_alpha}) ================")
    student = PointerIRModel(cfg).to(device)
    if keep_enc_indices is not None and keep_rat_indices is not None and keep_dec_indices is not None:
        init_pruned_student_from_teacher(student, teacher_model, keep_enc_indices, keep_rat_indices, keep_dec_indices)
        print(f"  Initialized via structured pruning from P3a_H6: enc={list(keep_enc_indices)}, rat={list(keep_rat_indices)}, dec={list(keep_dec_indices)}")

    param_info = count_parameters_breakdown(student)
    print(
        f"  Params: total={param_info['total']/1e6:.2f}M "
        f"(emb={param_info['embeddings']/1e6:.2f}M, enc={param_info['encoder_body']/1e6:.2f}M, "
        f"dec={param_info['decoder_body']/1e6:.2f}M, heads={param_info['heads']/1e6:.2f}M)"
    )

    same_tok = student_tok is teacher_tok
    s_train_data = precompute_pointer_dataset(train_rows, all_schemas, student_tok, max_seq_len=cfg.max_seq_len)
    t_train_data = (
        s_train_data
        if same_tok
        else precompute_pointer_dataset(train_rows, all_schemas, teacher_tok, max_seq_len=teacher_model.cfg.max_seq_len)
    )
    # Selection strictly on Synthetic v2 val_unseen_schema (0% peeking at spider_dev or spider_syn_dev!)
    val_sel_data = precompute_pointer_dataset(
        val_synth_splits["val_unseen_schema"], all_schemas, student_tok, max_seq_len=cfg.max_seq_len
    )

    if cfg.mode == "pretrained":
        enc_params = [p for n, p in student.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
        other_params = [p for n, p in student.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": lr_enc, "weight_decay": 0.01},
                {"params": other_params, "lr": lr_other, "weight_decay": 0.01},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(student.parameters(), lr=lr_other, weight_decay=0.01)

    total_steps = max(1, epochs * math.ceil(len(s_train_data) / batch_size))
    warmup_steps = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    teacher_model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_epoch = epochs
    best_state = None
    t0 = time.perf_counter()

    indices = list(range(len(s_train_data)))
    for ep in range(1, epochs + 1):
        student.train()
        random.shuffle(indices)
        ep_loss = 0.0
        nb = 0
        for i in range(0, len(indices), batch_size):
            b_idx = indices[i : i + batch_size]
            s_batch = [s_train_data[k] for k in b_idx]
            s_inp, s_rel, s_mask, s_enc, s_sp, s_tgt = collate_pointer_batch(
                s_batch, student_tok.pad_token_id, device
            )
            if same_tok:
                t_inp, t_rel, t_mask, t_enc, t_sp, t_tgt = s_inp, s_rel, s_mask, s_enc, s_sp, s_tgt
            else:
                t_batch = [t_train_data[k] for k in b_idx]
                t_inp, t_rel, t_mask, t_enc, t_sp, t_tgt = collate_pointer_batch(
                    t_batch, teacher_tok.pad_token_id, device
                )

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_logits = teacher_model.forward_batch_logits(t_inp, t_rel, t_mask, t_enc, t_sp, t_tgt)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = student.forward_batch_logits(s_inp, s_rel, s_mask, s_enc, s_sp, s_tgt)
                loss = kd_loss_step(s_logits, t_logits, s_tgt, alpha=kd_alpha, temp=kd_temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            nb += 1

        # Clean selection loss on val_unseen_schema (pure CE, 0 Spider peeking)
        student.eval()
        vloss = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(val_sel_data), batch_size):
                vb = val_sel_data[i : i + batch_size]
                vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(
                    vb, student_tok.pad_token_id, device
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = student.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                vloss += float(vl.item())
                vn += 1
        avg_tr = ep_loss / max(1, nb)
        avg_va = vloss / max(1, vn)
        if avg_va < best_val_loss:
            best_val_loss = avg_va
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if ep in (1, 2, 4, 6, 8, 10, 12, epochs):
            print(
                f"  Epoch {ep:2d}/{epochs} | kd_train_loss={avg_tr:.4f} | "
                f"unseen_val_loss={avg_va:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )

    train_secs = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    assert best_state is not None
    student.load_state_dict(best_state)
    ckpt_dir = ROOT / "checkpoints/frontier"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": best_state}, ckpt_path)

    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        r = eval_pointer_on_synthetic(student, srows, all_schemas, fixtures_map, student_tok, device)
        synth_res[sname] = r
        print(
            f"  [{run_name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"compile={r['compile_ok_pct']:5.1f}%"
        )

    sp_dev_g = eval_pointer_on_spider(student, spider_dev_rows, all_schemas, student_tok, device)
    sp_syn_g = eval_pointer_on_spider(student, spider_syn_rows, all_schemas, student_tok, device)
    sp_dev_b4 = eval_spider_beam4_and_taxonomy(student, spider_dev_rows, all_schemas, student_tok, device)
    sp_syn_b4 = eval_spider_beam4_and_taxonomy(student, spider_syn_rows, all_schemas, student_tok, device)

    print(
        f"  [{run_name}] spider_dev_tier1      : greedy={sp_dev_g['ir_exact_pct']:5.2f}% | "
        f"beam4+rerank={sp_dev_b4['beam4_rerank_exact_pct']:5.2f}% ({sp_dev_b4['beam4_rerank_exact']}/583, compile={sp_dev_b4['beam4_rerank_compile_pct']:.1f}%)"
    )
    print(
        f"  [{run_name}] spider_syn_dev_tier1  : greedy={sp_syn_g['ir_exact_pct']:5.2f}% | "
        f"beam4+rerank={sp_syn_b4['beam4_rerank_exact_pct']:5.2f}% ({sp_syn_b4['beam4_rerank_exact']}/570, compile={sp_syn_b4['beam4_rerank_compile_pct']:.1f}%)"
    )

    return {
        "name": run_name,
        "checkpoint": str(ckpt_path),
        "config": asdict(cfg),
        "params": param_info,
        "est_int8_mb": round(param_info["total"] / (1024 * 1024), 2),
        "best_epoch": best_epoch,
        "best_unseen_val_loss": round(best_val_loss, 4),
        "train_seconds": round(train_secs, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "kd_config": {
            "teacher": "P3a_H6_full131_Inkling2Mini",
            "alpha": kd_alpha,
            "temperature": kd_temp,
            "keep_enc_indices": list(keep_enc_indices) if keep_enc_indices else None,
            "keep_rat_indices": list(keep_rat_indices) if keep_rat_indices else None,
            "keep_dec_indices": list(keep_dec_indices) if keep_dec_indices else None,
        },
        "synthetic_v2_validation": synth_res,
        "spider_v1_slice": {
            "spider_dev_tier1_greedy": sp_dev_g,
            "spider_syn_dev_tier1_greedy": sp_syn_g,
            "spider_dev_tier1_beam4_rerank": sp_dev_b4,
            "spider_syn_dev_tier1_beam4_rerank": sp_syn_b4,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=["S1", "S2", "S3", "S4"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | PyTorch: {torch.__version__}")

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"
    teacher_jsonl = ROOT / "data/teacher_paraphrases_v1/paraphrases.jsonl"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")

    base_train_rows, all_schemas = build_training_corpus(
        synth_dir, spider_slice_dir, synth_schemas, spider_schemas
    )
    teacher_rows = load_jsonl(teacher_jsonl)
    full_train_rows = base_train_rows + teacher_rows

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    # Load frozen 18.86M P3a_H6 teacher
    t_ckpt_path = ROOT / "checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt"
    t_ckpt = torch.load(t_ckpt_path, map_location=device, weights_only=False)
    t_cfg = PointerIRModelConfig(**t_ckpt["config"])
    teacher_model = PointerIRModel(t_cfg).to(device).eval()
    teacher_model.load_state_dict(t_ckpt["state_dict"])
    for p in teacher_model.parameters():
        p.requires_grad = False
    el_tok = HFWordPieceWrapper("google/electra-small-discriminator")
    bpe_tok = CustomBPETokenizer.load(ROOT / "checkpoints/pilot/bpe_train_only.json")

    out_path = ROOT / "data/results/size_frontier_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        all_results = json.loads(out_path.read_text(encoding="utf-8"))
        all_results.setdefault("models", {})
    else:
        all_results: Dict[str, Any] = {
            "hardware": gpu_name,
            "torch_version": torch.__version__,
            "seed": args.seed,
            "train_rows_total": len(full_train_rows),
            "teacher_checkpoint": str(t_ckpt_path),
            "models": {},
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(all_results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # S1: ~5M From-Scratch Factorized RAT + KL KD from P3a_H6
    if "S1" in args.models:
        cfg_s1 = PointerIRModelConfig(
            mode="scratch",
            vocab_size=bpe_tok.vocab_size,
            emb_dim=96,
            d_model=192,
            d_ff=768,
            n_heads=4,
            n_enc_layers=5,
            n_dec_layers=3,
            dropout=0.10,
        )
        all_results["models"]["S1_Scratch_5M_KD"] = train_student_kd(
            "S1_Scratch_5M_KD", cfg_s1, bpe_tok, teacher_model, el_tok,
            full_train_rows, val_synth_splits, spider_dev_rows, spider_syn_rows,
            all_schemas, fixtures_map, device,
            epochs=15, lr_enc=4e-4, lr_other=4e-4, batch_size=args.batch_size, seed=args.seed,
        )
        save_now()

    # S2: 9.12M Pruned ELECTRA (2L [0,11] + 1L RAT + 2L Dec) + KL KD healing
    if "S2" in args.models:
        cfg_s2 = PointerIRModelConfig(
            mode="pretrained",
            pretrained_name="google/electra-small-discriminator",
            pretrained_num_layers=2,
            d_model=256,
            d_ff=1024,
            n_heads=4,
            n_rat_adapter_layers=1,
            n_dec_layers=2,
            dropout=0.10,
        )
        all_results["models"]["S2_PrunedEL_9M_KD"] = train_student_kd(
            "S2_PrunedEL_9M_KD", cfg_s2, el_tok, teacher_model, el_tok,
            full_train_rows, val_synth_splits, spider_dev_rows, spider_syn_rows,
            all_schemas, fixtures_map, device,
            epochs=8, lr_enc=8e-5, lr_other=2e-4, batch_size=args.batch_size, seed=args.seed,
            keep_enc_indices=[0, 11], keep_rat_indices=[0], keep_dec_indices=[0, 2],
        )
        save_now()

    # S3: 10.70M Pruned ELECTRA (4L [0,3,7,11] + 1L RAT + 2L Dec) + KL KD healing
    if "S3" in args.models:
        cfg_s3 = PointerIRModelConfig(
            mode="pretrained",
            pretrained_name="google/electra-small-discriminator",
            pretrained_num_layers=4,
            d_model=256,
            d_ff=1024,
            n_heads=4,
            n_rat_adapter_layers=1,
            n_dec_layers=2,
            dropout=0.10,
        )
        all_results["models"]["S3_PrunedEL_11M_KD"] = train_student_kd(
            "S3_PrunedEL_11M_KD", cfg_s3, el_tok, teacher_model, el_tok,
            full_train_rows, val_synth_splits, spider_dev_rows, spider_syn_rows,
            all_schemas, fixtures_map, device,
            epochs=8, lr_enc=7e-5, lr_other=2e-4, batch_size=args.batch_size, seed=args.seed,
            keep_enc_indices=[0, 3, 7, 11], keep_rat_indices=[0], keep_dec_indices=[0, 2],
        )
        save_now()

    # S4: 13.07M Pruned ELECTRA (6L [0,2,4,6,8,11] + 2L RAT + 2L Dec) + KL KD healing
    if "S4" in args.models:
        cfg_s4 = PointerIRModelConfig(
            mode="pretrained",
            pretrained_name="google/electra-small-discriminator",
            pretrained_num_layers=6,
            d_model=256,
            d_ff=1024,
            n_heads=4,
            n_rat_adapter_layers=2,
            n_dec_layers=2,
            dropout=0.10,
        )
        all_results["models"]["S4_PrunedEL_13M_KD"] = train_student_kd(
            "S4_PrunedEL_13M_KD", cfg_s4, el_tok, teacher_model, el_tok,
            full_train_rows, val_synth_splits, spider_dev_rows, spider_syn_rows,
            all_schemas, fixtures_map, device,
            epochs=8, lr_enc=6e-5, lr_other=1.5e-4, batch_size=args.batch_size, seed=args.seed,
            keep_enc_indices=[0, 2, 4, 6, 8, 11], keep_rat_indices=[0, 1], keep_dec_indices=[0, 2],
        )
        save_now()

    print(f"\nComplete downward size-frontier results saved to {out_path}")


if __name__ == "__main__":
    main()

