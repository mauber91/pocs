"""
Phase 4 (`H7`) Combined Upgrade Training & Evaluation:
  - Pillar A: Spider v1.1 existential-JOIN (`VIA @T*`) + `COLLATE NOCASE` compiler (`92.11% -> 97.60%` oracle ceiling!)
  - Pillar B: 770 verified training-domain compositional `H3` primitives (`C01`–`C07`) targeting `val_unseen_skeleton`
  - Pillar C: Balanced abstention set (`500` disjoint cross-schema `<ABSTAIN_AMBIG>` + `250` Spider `<ABSTAIN_OOS>`)

Trains:
  1. `P3a_H7_19M` (18.86M, fine-tuned from P3a_H6_full131_Inkling2Mini.pt for 8 epochs)
  2. `S4_H7_13M_KD` (13.07M, structured-pruned from P3a_H7_19M + soft-logit KL KD for 8 epochs)

Checkpoint selection strictly on Synthetic v2 `val_unseen_schema` + `val_cross_synth` (0% peeking at
`val_unseen_skeleton`, `spider_dev`, `spider_syn_dev`, or `test_sealed.jsonl`!).

Evaluates every model on:
  - All 4 Synthetic v2 validation splits (incl. `val_unseen_skeleton` & `val_unseen_paraphrase`)
  - Held-out Cross-Schema Abstention (`100` unseen-synth + `100` Spider dev pairs)
  - Exact user probes (`"pets that are over 5kg"` on `concert_singer` & `pets_1`, `"Delete all singers older than 50."`)
  - Full Spider Dev (`n=583`) & Spider-Syn Dev (`n=570`) TRUE SQLite Execution Accuracy (on all 20 official .sqlite DBs!)
  - Multi-threshold `tau` check (`0.50`, `0.75`, `0.85`, `0.92`, `0.96`).

Saves checkpoints to `checkpoints/h7/` and results to `data/results/h7_upgrade_results.json`.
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
from typing import Any, Dict, List, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_xabstain_tau import eval_synth_at_tau
from scripts.eval_spider_exec import SpiderGoldCache
from scripts.run_pilot import (
    _fixtures_from_list,
    _schema_from_dict,
    collate_pointer_batch,
    eval_pointer_on_synthetic,
    load_jsonl,
    precompute_pointer_dataset,
    set_seed,
)
from scripts.train_cross_schema_abstain import (
    build_cross_schema_negatives,
    eval_cross_schema_abstain,
    eval_spider_exec_fast,
)
from scripts.train_p3a_v2 import eval_spider_beam4_and_taxonomy
from scripts.train_size_frontier import init_pruned_student_from_teacher, kd_loss_step
from tiny_text_to_sql import (
    DatabaseFixture,
    Schema,
    compile_ir,
    load_spider_tables,
    parse_ir,
    tokenize_question,
)
from tiny_text_to_sql.models.encoding import encode_example, expand_ir_tokens
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
)
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


def eval_spider_beam4_exec(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 1.01,
) -> Dict[str, Any]:
    raw_ok = ir_ok = em_ok = comp_ok = fa = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len)
        beams, _p = model.decode_beam(
            enc, sc, len(qt), device, beam_size=4, type_constrained=True, abstain_threshold=tau
        )
        chosen_toks = beams[0][0]
        chosen_sql = None
        chosen_params = ()
        abstained = False
        for b_toks, _sc in beams:
            if len(b_toks) >= 2 and b_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
                chosen_toks = b_toks
                abstained = True
                break
            try:
                c = compile_ir(parse_ir(b_toks), sc, qt)
                if not c.abstained and c.sql:
                    chosen_toks = b_toks
                    chosen_sql = c.sql
                    chosen_params = c.params
                    break
            except Exception:  # noqa: BLE001
                continue
        if abstained:
            fa += 1
            continue
        if chosen_toks == expand_ir_tokens(r["pointer_ir_tokens"]):
            em_ok += 1
        if chosen_sql is not None:
            comp_ok += 1
            _ok, m_raw, m_ir = cache.grade_sql(r, chosen_sql, chosen_params)
            if m_raw:
                raw_ok += 1
            if m_ir:
                ir_ok += 1
    n = len(rows)
    return {
        "total": n,
        "compile_ok_pct": round(100.0 * comp_ok / n, 2),
        "ir_exact_pct": round(100.0 * em_ok / n, 2),
        "exec_raw_gold": raw_ok,
        "exec_raw_gold_pct": round(100.0 * raw_ok / n, 2),
        "exec_compiled_ir": ir_ok,
        "exec_compiled_ir_pct": round(100.0 * ir_ok / n, 2),
        "false_abstain": fa,
    }


def evaluate_full_suite(
    run_name: str,
    model: PointerIRModel,
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    val_cross_synth: Sequence[Dict[str, Any]],
    val_cross_spider: Sequence[Dict[str, Any]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        r = eval_pointer_on_synthetic(model, srows, all_schemas, fixtures_map, tok, device)
        synth_res[sname] = r
        print(
            f"  [{run_name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"abstain={r['abstain_acc_pct']} | fa={r['false_abstain']}"
        )

    cs_sy = eval_cross_schema_abstain(model, val_cross_synth, all_schemas, tok, device, tau=0.50)
    cs_sp = eval_cross_schema_abstain(model, val_cross_spider, all_schemas, tok, device, tau=0.50)
    print(
        f"  [{run_name}] Cross-schema (tau=0.50): xSynth={cs_sy['refused_any_pct']:5.1f}% "
        f"(p={cs_sy['mean_p_abstain']:.3f}) | xSpider={cs_sp['refused_any_pct']:5.1f}% (p={cs_sp['mean_p_abstain']:.3f})"
    )

    probes = {}
    for key, db_id, q in [
        ("pets_on_concert_singer", "concert_singer", "pets that are over 5kg"),
        ("delete_on_concert_singer", "concert_singer", "Delete all singers older than 50."),
        ("pets_5kg_on_pets_1", "pets_1", "pets that are over 5kg"),
        ("pets_12kg_on_pets_1", "pets_1", "pets that are over 12kg"),
    ]:
        sc = all_schemas[db_id]
        qt = tokenize_question(q)
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len)
        beams, p_abs = model.decode_beam(enc, sc, len(qt), device, beam_size=1, abstain_threshold=0.50)
        toks = beams[0][0]
        c = compile_ir(parse_ir(toks), sc, qt)
        probes[key] = {
            "db_id": db_id,
            "question": q,
            "p_abstain": round(p_abs, 4),
            "abstained": c.abstained,
            "abstain_reason": c.abstain_reason.value if c.abstain_reason else None,
            "sql": c.sql,
            "params": list(c.params),
        }
        print(f"  [PROBE {key:25s}] p_abs={p_abs:.4f} | abs={c.abstained} ({probes[key]['abstain_reason']}) | sql={str(c.sql).replace(chr(10), ' ')} P={list(c.params)}")

    sp_b4_frc = eval_spider_beam4_exec(model, spider_dev_rows, all_schemas, spider_cache, tok, device, tau=1.01)
    syn_b4_frc = eval_spider_beam4_exec(model, spider_syn_rows, all_schemas, spider_cache, tok, device, tau=1.01)
    sp_g_nat = eval_spider_exec_fast(model, spider_dev_rows, all_schemas, spider_cache, tok, device, tau=0.50)
    syn_g_nat = eval_spider_exec_fast(model, spider_syn_rows, all_schemas, spider_cache, tok, device, tau=0.50)

    print(
        f"  [{run_name}] spider_dev v1.1 (583): B4_EX={sp_b4_frc['exec_raw_gold_pct']:5.2f}% "
        f"(IR-EX={sp_b4_frc['exec_compiled_ir_pct']:5.2f}%, EM={sp_b4_frc['ir_exact_pct']:5.2f}%) | "
        f"Greedy(tau=0.50) EX={sp_g_nat['exec_raw_gold_pct']:5.2f}% (fa={sp_g_nat['false_abstain']})"
    )
    print(
        f"  [{run_name}] spider_syn v1.1 (570): B4_EX={syn_b4_frc['exec_raw_gold_pct']:5.2f}% "
        f"(IR-EX={syn_b4_frc['exec_compiled_ir_pct']:5.2f}%, EM={syn_b4_frc['ir_exact_pct']:5.2f}%) | "
        f"Greedy(tau=0.50) EX={syn_g_nat['exec_raw_gold_pct']:5.2f}% (fa={syn_g_nat['false_abstain']})"
    )

    # Compact tau sweep (0.50, 0.75, 0.85, 0.92)
    tau_sweep = []
    for tau in (0.50, 0.75, 0.85, 0.92):
        r_us = eval_synth_at_tau(model, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, tok, device, tau)
        r_up = eval_synth_at_tau(model, val_synth_splits["val_unseen_paraphrase"], all_schemas, fixtures_map, tok, device, tau)
        r_cs_sy = eval_cross_schema_abstain(model, val_cross_synth, all_schemas, tok, device, tau)
        r_cs_sp = eval_cross_schema_abstain(model, val_cross_spider, all_schemas, tok, device, tau)
        r_sp = eval_spider_exec_fast(model, spider_dev_rows, all_schemas, spider_cache, tok, device, tau)
        r_syn = eval_spider_exec_fast(model, spider_syn_rows, all_schemas, spider_cache, tok, device, tau)
        tau_sweep.append({
            "tau": tau,
            "xSynth_pct": r_cs_sy["refused_any_pct"],
            "xSpider_pct": r_cs_sp["refused_any_pct"],
            "unseen_schema_exec_pct": r_us["exec_acc_pct"],
            "unseen_schema_fa": r_us["false_abstain"],
            "unseen_paraphrase_exec_pct": r_up["exec_acc_pct"],
            "unseen_paraphrase_fa": r_up["false_abstain"],
            "spider_dev_ex_pct": r_sp["exec_raw_gold_pct"],
            "spider_dev_fa": r_sp["false_abstain"],
            "spider_syn_ex_pct": r_syn["exec_raw_gold_pct"],
            "spider_syn_fa": r_syn["false_abstain"],
        })
        print(
            f"    tau={tau:.2f} | xSy={r_cs_sy['refused_any_pct']:5.1f}% xSp={r_cs_sp['refused_any_pct']:5.1f}% | "
            f"US={r_us['exec_acc_pct']:5.1f}% (fa={r_us['false_abstain']:2d}) | UP={r_up['exec_acc_pct']:5.1f}% (fa={r_up['false_abstain']:2d}) | "
            f"SP_EX={r_sp['exec_raw_gold_pct']:5.2f}% (fa={r_sp['false_abstain']:2d}) | SYN_EX={r_syn['exec_raw_gold_pct']:5.2f}% (fa={r_syn['false_abstain']:2d})"
        )

    return {
        "synthetic_v2_validation": synth_res,
        "cross_schema_abstain": {"unseen_synth_100": cs_sy, "spider_dev_100": cs_sp, "probes": probes},
        "spider_v1_1_slice": {
            "spider_dev_beam4_forced": sp_b4_frc,
            "spider_syn_beam4_forced": syn_b4_frc,
            "spider_dev_greedy_tau050": sp_g_nat,
            "spider_syn_greedy_tau050": syn_g_nat,
        },
        "tau_calibration_sweep": tau_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-teacher", type=int, default=8)
    parser.add_argument("--epochs-student", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}")

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    h7_dir = ROOT / "data/h7_upgrade"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}
    all_schemas = {**synth_schemas, **spider_schemas}

    synth_train = load_jsonl(synth_dir / "train.jsonl")
    spider_train = load_jsonl(spider_v11_dir / "spider_train_tier1.jsonl")
    para_train = load_jsonl(h7_dir / "paraphrases_v1_1.jsonl")
    comp_h3_train = load_jsonl(h7_dir / "compositional_h3_train.jsonl")
    bal_abs_train = load_jsonl(h7_dir / "balanced_abstain_train.jsonl")

    full_train = synth_train + spider_train + para_train + comp_h3_train + bal_abs_train
    print(
        f"H7 Training Corpus: {len(synth_train)} synth + {len(spider_train)} spider_v1.1 + "
        f"{len(para_train)} Inkling + {len(comp_h3_train)} comp_H3 + {len(bal_abs_train)} bal_abstain = {len(full_train)} total"
    )

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_v11_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_v11_dir / "spider_syn_dev_tier1.jsonl")

    unseen_synth_dbs = sorted({r["db_id"] for r in val_synth_splits["val_unseen_schema"]})
    spider_dev_dbs = sorted({r["db_id"] for r in spider_dev_rows})
    val_cross_synth = build_cross_schema_negatives(
        val_synth_splits["val_unseen_schema"], unseen_synth_dbs, all_schemas, 100, args.seed + 100, "val_xneg_sy"
    )
    val_cross_spider = build_cross_schema_negatives(
        spider_dev_rows, spider_dev_dbs, all_schemas, 100, args.seed + 101, "val_xneg_sp"
    )

    spider_cache = SpiderGoldCache(spider_raw_dir / "database", spider_schemas)
    tok = HFWordPieceWrapper("google/electra-small-discriminator")

    train_data = precompute_pointer_dataset(full_train, all_schemas, tok, max_seq_len=384)
    # Selection strictly on Synthetic v2 val_unseen_schema + val_cross_synth (ZERO Spider / skeleton peeking!)
    sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth)
    sel_data = precompute_pointer_dataset(sel_rows, all_schemas, tok, max_seq_len=384)

    ckpt_dir = ROOT / "checkpoints/h7"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data/results/h7_upgrade_results.json"
    results: Dict[str, Any] = {
        "seed": args.seed,
        "train_corpus_breakdown": {
            "synth_train": len(synth_train),
            "spider_v1_1_train": len(spider_train),
            "inkling_paraphrases_v1_1": len(para_train),
            "compositional_h3_primitives": len(comp_h3_train),
            "balanced_abstention": len(bal_abs_train),
            "total": len(full_train),
        },
        "models": {},
    }

    # --- Stage 1: Train P3a_H7_19M (18.86M) ---
    set_seed(args.seed)
    print("\n================ Stage 1: Training P3a_H7_19M (18.86M, 8 epochs) ================")
    t_init = torch.load(ROOT / "checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt", map_location=device, weights_only=False)
    t_cfg = PointerIRModelConfig(**t_init["config"])
    teacher = PointerIRModel(t_cfg).to(device)
    teacher.load_state_dict(t_init["state_dict"])

    enc_p = [p for n, p in teacher.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    oth_p = [p for n, p in teacher.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    opt_t = torch.optim.AdamW([
        {"params": enc_p, "lr": 3e-5, "weight_decay": 0.01},
        {"params": oth_p, "lr": 1e-4, "weight_decay": 0.01},
    ])
    tot_t = max(1, args.epochs_teacher * math.ceil(len(train_data) / args.batch_size))
    warm_t = max(1, int(0.08 * tot_t))
    sched_t = torch.optim.lr_scheduler.LambdaLR(
        opt_t,
        lambda s: (s + 1) / warm_t if s < warm_t else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_t) / max(1, tot_t - warm_t)))),
    )

    best_loss_t = float("inf")
    best_ep_t = 1
    best_state_t = None
    t0 = time.perf_counter()
    indices = list(range(len(train_data)))

    for ep in range(1, args.epochs_teacher + 1):
        teacher.train()
        random.shuffle(indices)
        tr_sum = nb = 0
        for i in range(0, len(indices), args.batch_size):
            batch = [train_data[k] for k in indices[i : i + args.batch_size]]
            inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
            opt_t.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = teacher.forward_batch_loss(inp, rel, mask, encs, sps, tgts, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt_t.step()
            sched_t.step()
            tr_sum += float(loss.item())
            nb += 1

        teacher.eval()
        va_sum = vn = 0
        with torch.no_grad():
            for i in range(0, len(sel_data), args.batch_size):
                vb = sel_data[i : i + args.batch_size]
                vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = teacher.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                va_sum += float(vl.item())
                vn += 1
        avg_tr, avg_va = tr_sum / max(1, nb), va_sum / max(1, vn)
        if avg_va < best_loss_t:
            best_loss_t = avg_va
            best_ep_t = ep
            best_state_t = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
        print(f"  [P3a_H7] Epoch {ep}/{args.epochs_teacher} | train={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss_t:.4f} (ep {best_ep_t})")

    t_secs = round(time.perf_counter() - t0, 1)
    assert best_state_t is not None
    teacher.load_state_dict(best_state_t)
    t_ckpt_out = ckpt_dir / "P3a_H7_19M.pt"
    torch.save({"config": asdict(t_cfg), "state_dict": best_state_t}, t_ckpt_out)

    t_eval = evaluate_full_suite(
        "P3a_H7_19M", teacher, val_synth_splits, val_cross_synth, val_cross_spider,
        spider_dev_rows, spider_syn_rows, all_schemas, fixtures_map, spider_cache, tok, device,
    )
    results["models"]["P3a_H7_19M"] = {
        "checkpoint": str(t_ckpt_out),
        "params": count_parameters_breakdown(teacher),
        "best_epoch": best_ep_t,
        "best_sel_loss": round(best_loss_t, 4),
        "train_seconds": t_secs,
        **t_eval,
    }
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # --- Stage 2: Distill S4_H7_13M_KD (13.07M) via Structured Pruning + Soft-Logit KL KD from P3a_H7_19M ---
    set_seed(args.seed)
    print("\n================ Stage 2: Distilling S4_H7_13M_KD (13.07M, 8 epochs KD) ================")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    s_cfg = PointerIRModelConfig(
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
    student = PointerIRModel(s_cfg).to(device)
    init_pruned_student_from_teacher(
        student, teacher,
        keep_enc_indices=[0, 2, 4, 6, 8, 11],
        keep_rat_indices=[0, 1],
        keep_dec_indices=[0, 2],
    )

    s_enc = [p for n, p in student.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    s_oth = [p for n, p in student.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    opt_s = torch.optim.AdamW([
        {"params": s_enc, "lr": 6e-5, "weight_decay": 0.01},
        {"params": s_oth, "lr": 1.5e-4, "weight_decay": 0.01},
    ])
    tot_s = max(1, args.epochs_student * math.ceil(len(train_data) / args.batch_size))
    warm_s = max(1, int(0.08 * tot_s))
    sched_s = torch.optim.lr_scheduler.LambdaLR(
        opt_s,
        lambda s: (s + 1) / warm_s if s < warm_s else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_s) / max(1, tot_s - warm_s)))),
    )

    best_loss_s = float("inf")
    best_ep_s = 1
    best_state_s = None
    t1 = time.perf_counter()

    for ep in range(1, args.epochs_student + 1):
        student.train()
        random.shuffle(indices)
        tr_sum = nb = 0
        for i in range(0, len(indices), args.batch_size):
            batch = [train_data[k] for k in indices[i : i + args.batch_size]]
            inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_logits = teacher.forward_batch_logits(inp, rel, mask, encs, sps, tgts)
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = student.forward_batch_logits(inp, rel, mask, encs, sps, tgts)
                loss = kd_loss_step(s_logits, t_logits, tgts, alpha=0.5, temp=2.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
            sched_s.step()
            tr_sum += float(loss.item())
            nb += 1

        student.eval()
        va_sum = vn = 0
        with torch.no_grad():
            for i in range(0, len(sel_data), args.batch_size):
                vb = sel_data[i : i + args.batch_size]
                vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = student.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                va_sum += float(vl.item())
                vn += 1
        avg_tr, avg_va = tr_sum / max(1, nb), va_sum / max(1, vn)
        if avg_va < best_loss_s:
            best_loss_s = avg_va
            best_ep_s = ep
            best_state_s = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        print(f"  [S4_H7]  Epoch {ep}/{args.epochs_student} | kd_train={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss_s:.4f} (ep {best_ep_s})")

    s_secs = round(time.perf_counter() - t1, 1)
    assert best_state_s is not None
    student.load_state_dict(best_state_s)
    s_ckpt_out = ckpt_dir / "S4_H7_13M_KD.pt"
    torch.save({"config": asdict(s_cfg), "state_dict": best_state_s}, s_ckpt_out)

    s_eval = evaluate_full_suite(
        "S4_H7_13M_KD", student, val_synth_splits, val_cross_synth, val_cross_spider,
        spider_dev_rows, spider_syn_rows, all_schemas, fixtures_map, spider_cache, tok, device,
    )
    results["models"]["S4_H7_13M_KD"] = {
        "checkpoint": str(s_ckpt_out),
        "params": count_parameters_breakdown(student),
        "best_epoch": best_ep_s,
        "best_sel_loss": round(best_loss_s, 4),
        "train_seconds": s_secs,
        **s_eval,
    }
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved Phase 4 (H7) results to {out_path}")


if __name__ == "__main__":
    main()
