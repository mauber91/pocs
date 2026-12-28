"""
Step 1B (H6) — Teacher-Paraphrase Data-Scaling Experiment on P3a (18.86M ELECTRA-small).

Cleanly isolates the effect of Inkling 2 Mini reverse-generated paraphrases (~5,200 verified
synonym/conversational/terse rewrites) while holding the winning P3a architecture & optimizer
hyperparameters constant (enc_lr=5e-5, dec_lr=3e-4, dropout=0.10, wd=0.01, no RAT dropout):
  - P3a_H6_clean112: 112 Spider train DBs + Synth v2 train + teacher paraphrases STRICTLY from
    those same 112 DBs & train domains, early-stopped strictly on 19 unseen Spider DBs +
    val_unseen_schema (0% peeking at spider_dev or spider_syn_dev!).
  - P3a_H6_full131:  all 131 Spider train DBs + Synth v2 train + all verified teacher paraphrases,
    using the EXACT same 15-epoch cosine schedule and stopping at `best_epoch` from clean112
    (fixing Entry #006's cosine-schedule compression confounder, still 0% peeking at spider_dev!).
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
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


def train_h6_run(
    run_name: str,
    train_rows: Sequence[Dict[str, Any]],
    val_sel_rows: Optional[Sequence[Dict[str, Any]]],
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    tokenizer: HFWordPieceWrapper,
    device: torch.device,
    schedule_epochs: int = 15,
    stop_at_epoch: Optional[int] = None,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[Dict[str, Any], int]:
    set_seed(seed)
    cfg = PointerIRModelConfig(
        mode="pretrained",
        pretrained_name="google/electra-small-discriminator",
        d_model=256,
        d_ff=1024,
        n_heads=4,
        n_rat_adapter_layers=2,
        n_dec_layers=3,
        dropout=0.10,
        use_aux_linking=False,
    )
    run_epochs = stop_at_epoch if stop_at_epoch is not None else schedule_epochs
    print(
        f"\n================ Training {run_name} "
        f"(n_train={len(train_rows)}, run_epochs={run_epochs}, schedule_epochs={schedule_epochs}) ================"
    )
    model = PointerIRModel(cfg).to(device)
    param_info = count_parameters_breakdown(model)
    print(f"  Params: total={param_info['total']/1e6:.2f}M (identical to baseline P3a)")

    train_data = precompute_pointer_dataset(train_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)
    val_sel_data = (
        precompute_pointer_dataset(val_sel_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)
        if val_sel_rows is not None
        else None
    )

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 5e-5, "weight_decay": 0.01},
            {"params": other_params, "lr": 3e-4, "weight_decay": 0.01},
        ]
    )

    # IMPORTANT: always compute cosine schedule against `schedule_epochs` so full131 matches
    # clean112's exact LR trajectory at `stop_at_epoch` (fixing Entry #006's schedule compression bug!).
    steps_per_ep = math.ceil(len(train_data) / batch_size)
    total_sched_steps = max(1, schedule_epochs * steps_per_ep)
    warmup_steps = max(1, int(0.08 * total_sched_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(s - warmup_steps, total_sched_steps - warmup_steps) / max(1, total_sched_steps - warmup_steps)))),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_epoch = run_epochs
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, run_epochs + 1):
        model.train()
        random.shuffle(train_data)
        ep_loss = 0.0
        nb = 0
        for i in range(0, len(train_data), batch_size):
            inp, rel, mask, enc_l, sp, tgt = collate_pointer_batch(
                train_data[i : i + batch_size], tokenizer.pad_token_id, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_batch_loss(inp, rel, mask, enc_l, sp, tgt, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            nb += 1

        avg_tr = ep_loss / max(1, nb)
        if val_sel_data is not None:
            model.eval()
            vloss = 0.0
            vn = 0
            with torch.no_grad():
                for i in range(0, len(val_sel_data), batch_size):
                    inp, rel, mask, enc_l, sp, tgt = collate_pointer_batch(
                        val_sel_data[i : i + batch_size], tokenizer.pad_token_id, device
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        vl = model.forward_batch_loss(inp, rel, mask, enc_l, sp, tgt, label_smoothing=0.0)
                    vloss += float(vl.item())
                    vn += 1
            avg_va = vloss / max(1, vn)
            if avg_va < best_val_loss:
                best_val_loss = avg_va
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, 3, 5, 7, 10, 12, run_epochs):
                print(
                    f"  Epoch {ep:2d}/{run_epochs} | train_loss={avg_tr:.4f} | "
                    f"holdout_val_loss={avg_va:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
                )
        else:
            if ep in (1, 3, 5, run_epochs):
                print(f"  Epoch {ep:2d}/{run_epochs} | train_loss={avg_tr:.4f} (matched-{schedule_epochs}ep-schedule full-131 fit)")

    train_secs = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        model.load_state_dict(best_state)

    ckpt_dir = ROOT / "checkpoints/pilot"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": best_state}, ckpt_path)

    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        r = eval_pointer_on_synthetic(model, srows, all_schemas, fixtures_map, tokenizer, device)
        synth_res[sname] = r
        print(
            f"  [{run_name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"false_abs={r['false_abstain']:2d} | compile={r['compile_ok_pct']:5.1f}%"
        )

    sp_dev_greedy = eval_pointer_on_spider(model, spider_dev_rows, all_schemas, tokenizer, device)
    sp_syn_greedy = eval_pointer_on_spider(model, spider_syn_rows, all_schemas, tokenizer, device)
    sp_dev_b4 = eval_spider_beam4_and_taxonomy(model, spider_dev_rows, all_schemas, tokenizer, device)
    sp_syn_b4 = eval_spider_beam4_and_taxonomy(model, spider_syn_rows, all_schemas, tokenizer, device)

    print(
        f"  [{run_name}] spider_dev_tier1      : greedy={sp_dev_greedy['ir_exact_pct']:5.2f}% | "
        f"beam4+rerank={sp_dev_b4['beam4_rerank_exact_pct']:5.2f}% ({sp_dev_b4['beam4_rerank_exact']}/583, compile={sp_dev_b4['beam4_rerank_compile_pct']:.1f}%) | "
        f"schema_link_errs={sp_dev_b4['schema_linking_errors']} ({sp_dev_b4['schema_linking_error_pct']:.1f}%)"
    )
    print(
        f"  [{run_name}] spider_syn_dev_tier1  : greedy={sp_syn_greedy['ir_exact_pct']:5.2f}% | "
        f"beam4+rerank={sp_syn_b4['beam4_rerank_exact_pct']:5.2f}% ({sp_syn_b4['beam4_rerank_exact']}/570, compile={sp_syn_b4['beam4_rerank_compile_pct']:.1f}%) | "
        f"schema_link_errs={sp_syn_b4['schema_linking_errors']} ({sp_syn_b4['schema_linking_error_pct']:.1f}%)"
    )

    result = {
        "name": run_name,
        "checkpoint": str(ckpt_path),
        "n_train": len(train_rows),
        "best_epoch": best_epoch,
        "schedule_epochs": schedule_epochs,
        "best_holdout_val_loss": round(best_val_loss, 4) if val_sel_data is not None else None,
        "params": param_info,
        "train_seconds": round(train_secs, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "synthetic_v2_validation": synth_res,
        "spider_v1_slice": {
            "spider_dev_tier1_greedy": sp_dev_greedy,
            "spider_syn_dev_tier1_greedy": sp_syn_greedy,
            "spider_dev_tier1_beam4_rerank": sp_dev_b4,
            "spider_syn_dev_tier1_beam4_rerank": sp_syn_b4,
        },
    }
    return result, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-jsonl", type=Path, default=ROOT / "data/teacher_paraphrases_v1/paraphrases.jsonl")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | PyTorch: {torch.__version__}")

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")

    base_train_rows, all_schemas = build_training_corpus(
        synth_dir, spider_slice_dir, synth_schemas, spider_schemas
    )
    teacher_rows = load_jsonl(args.teacher_jsonl)

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    # Exact same leak-free 112/19 DB split (seed=42) — strictly filtering teacher paraphrases too!
    synth_train_rows = [r for r in base_train_rows if r["source"] == "synth_v2"]
    spider_train_rows = [r for r in base_train_rows if r["source"] == "spider_train"]
    sp_train_dbs = sorted({r["db_id"] for r in spider_train_rows})
    rng = random.Random(args.seed)
    shuffled_dbs = list(sp_train_dbs)
    rng.shuffle(shuffled_dbs)
    holdout_dbs = set(shuffled_dbs[:19])
    core_dbs = set(shuffled_dbs[19:])
    dev_dbs = {r["db_id"] for r in spider_dev_rows}

    assert holdout_dbs.isdisjoint(core_dbs)
    assert holdout_dbs.isdisjoint(dev_dbs)
    assert core_dbs.isdisjoint(dev_dbs)

    # Verify ZERO teacher rows belong to dev_dbs or unseen synth domains
    allowed_full_dbs = {r["db_id"] for r in base_train_rows}
    for tr in teacher_rows:
        if tr["db_id"] not in allowed_full_dbs:
            raise RuntimeError(f"Teacher row leaks non-train db_id: {tr['db_id']}")

    teacher_clean112 = [r for r in teacher_rows if r["db_id"] not in holdout_dbs]
    sp_core_rows = [r for r in spider_train_rows if r["db_id"] in core_dbs]
    sp_holdout_rows = [r for r in spider_train_rows if r["db_id"] in holdout_dbs]

    clean112_train = synth_train_rows + sp_core_rows + teacher_clean112
    full131_train = base_train_rows + teacher_rows
    clean_val_sel = list(val_synth_splits["val_unseen_schema"]) + sp_holdout_rows

    print(
        f"Corpus sizes | clean112={len(clean112_train)} (base={len(synth_train_rows)+len(sp_core_rows)}, teacher={len(teacher_clean112)}) | "
        f"full131={len(full131_train)} (base={len(base_train_rows)}, teacher={len(teacher_rows)})"
    )

    tokenizer = HFWordPieceWrapper("google/electra-small-discriminator")

    res_clean112, best_ep = train_h6_run(
        run_name="P3a_H6_clean112_Inkling2Mini",
        train_rows=clean112_train,
        val_sel_rows=clean_val_sel,
        val_synth_splits=val_synth_splits,
        spider_dev_rows=spider_dev_rows,
        spider_syn_rows=spider_syn_rows,
        all_schemas=all_schemas,
        fixtures_map=fixtures_map,
        tokenizer=tokenizer,
        device=device,
        schedule_epochs=args.epochs,
        stop_at_epoch=None,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    res_full131, _ = train_h6_run(
        run_name="P3a_H6_full131_Inkling2Mini",
        train_rows=full131_train,
        val_sel_rows=None,
        val_synth_splits=val_synth_splits,
        spider_dev_rows=spider_dev_rows,
        spider_syn_rows=spider_syn_rows,
        all_schemas=all_schemas,
        fixtures_map=fixtures_map,
        tokenizer=tokenizer,
        device=device,
        schedule_epochs=args.epochs,
        stop_at_epoch=best_ep,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    out = {
        "hardware": gpu_name,
        "torch_version": torch.__version__,
        "seed": args.seed,
        "teacher_source": str(args.teacher_jsonl),
        "teacher_total_rows": len(teacher_rows),
        "teacher_clean112_rows": len(teacher_clean112),
        "models": {
            "P3a_H6_clean112_Inkling2Mini": res_clean112,
            "P3a_H6_full131_Inkling2Mini": res_full131,
        },
    }
    out_path = ROOT / "data/results/p3a_h6_teacher_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved H6 teacher-paraphrase results to {out_path}")


if __name__ == "__main__":
    main()
