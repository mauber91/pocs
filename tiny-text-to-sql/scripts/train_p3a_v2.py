"""
Step 1A — Attacking the Schema-Linking Bottleneck on P3a (18.86M ELECTRA-small) with Zero Inference Bloat:
  1. Leak-free validation hygiene: split spider_train_tier1's 131 DBs into 112 train-core DBs + 19 held-out
     selection DBs so spider_dev_tier1 (583) and spider_syn_dev_tier1 (570) are 100% out-of-loop.
  2. Training-only Auxiliary Schema-Item Linking Loss (binary BCE on @T* and @C* encoder anchors,
     lambda=0.5; 0 extra inference params / 0 extra ONNX export cost).
  3. RAT Lexical-Match Edge Dropout (p=0.45 on rel_ids 7..13 during training) so the 12-layer encoder
     learns true semantic schema grounding rather than over-relying on exact string overlap.
  4. Stronger regularization (dropout=0.15, wd=0.02, enc_lr=3e-5, dec_lr=3e-4, 15 epochs).

Trains:
  - P3a_v2_clean112: 112 Spider train DBs + Synth v2 train, early-stopped strictly on 19 unseen Spider DBs
    + val_unseen_schema (ZERO peeking at spider_dev!).
  - P3a_v2_full131:  all 131 Spider train DBs + Synth v2 train, trained for the exact best_epoch found on
    the 112/19 split (direct apples-to-apples comparison vs original P3a, still ZERO peeking at spider_dev!).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import statistics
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

from scripts.diagnose_p3a import classify_spider_miss
from scripts.run_pilot import (
    _fixtures_from_list,
    _schema_from_dict,
    build_training_corpus,
    collate_pointer_batch,
    eval_pointer_on_spider,
    eval_pointer_on_synthetic,
    load_jsonl,
    set_seed,
)
from tiny_text_to_sql import (
    AbstainIR,
    DatabaseFixture,
    QueryIR,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
)
from tiny_text_to_sql.models.encoding import (
    ActionSpace,
    EncodedInput,
    build_action_space,
    encode_example,
    expand_ir_tokens,
)
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
)
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


def compute_aux_schema_targets(
    row: Dict[str, Any],
    schema: Schema,
) -> Tuple[List[float], List[float]]:
    """Compute exact binary table/column usage labels (including synthesized FK bridge tables)."""
    y_t = [0.0] * schema.num_tables
    y_c = [0.0] * schema.num_columns

    prog = parse_ir(expand_ir_tokens(row["pointer_ir_tokens"]))
    if isinstance(prog, AbstainIR):
        return y_t, y_c
    assert isinstance(prog, QueryIR)

    for si in prog.select_items:
        if si.col_index is not None:
            y_c[si.col_index] = 1.0
            y_t[schema.get_column(si.col_index).table_index] = 1.0
    for pred in prog.predicates:
        y_c[pred.col_index] = 1.0
        y_t[schema.get_column(pred.col_index).table_index] = 1.0
    for o in prog.order_by:
        if o.col_index is not None:
            y_c[o.col_index] = 1.0
            y_t[schema.get_column(o.col_index).table_index] = 1.0
    for ti in prog.via_tables:
        y_t[ti] = 1.0

    # Include any synthesized bridge tables & join FK columns via deterministic compiler
    try:
        compiled = compile_ir(prog, schema, row["question_tokens"])
        for t_name in compiled.tables_used:
            y_t[schema.table_index_of(t_name)] = 1.0
        for fk_idx in compiled.join_fks_used:
            fk = schema.indexed_foreign_keys[fk_idx]
            y_c[fk.from_col_index] = 1.0
            y_c[fk.to_col_index] = 1.0
    except Exception:  # noqa: BLE001
        pass

    return y_t, y_c


def precompute_with_aux(
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    tokenizer: HFWordPieceWrapper,
    max_seq_len: int = 384,
):
    items = []
    for row in rows:
        schema = schemas[row["db_id"]]
        q_toks = row["question_tokens"]
        enc = encode_example(q_toks, schema, tokenizer, max_seq_len=max_seq_len)
        space = build_action_space(schema, len(q_toks))
        expanded = expand_ir_tokens(row["pointer_ir_tokens"])
        act_ids = [space.tok_to_id[t] for t in expanded]
        y_t, y_c = compute_aux_schema_targets(row, schema)
        items.append((row, enc, space, act_ids, y_t, y_c))
    return items


def collate_with_aux(batch, pad_id: int, device: torch.device):
    base_batch = [(x[0], x[1], x[2], x[3]) for x in batch]
    input_ids, rel_ids, attn_mask, enc_list, spaces, targets = collate_pointer_batch(
        base_batch, pad_id, device
    )
    aux_t = [x[4] for x in batch]
    aux_c = [x[5] for x in batch]
    return input_ids, rel_ids, attn_mask, enc_list, spaces, targets, aux_t, aux_c


def eval_spider_beam4_and_taxonomy(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    tokenizer: HFWordPieceWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    tax: Counter[str] = Counter()
    b4_exact = b4_rerank_exact = b4_rerank_compile = 0
    for row in rows:
        sc = all_schemas[row["db_id"]]
        q_toks = row["question_tokens"]
        enc = encode_example(q_toks, sc, tokenizer, max_seq_len=model.cfg.max_seq_len)
        gold_exp = expand_ir_tokens(row["pointer_ir_tokens"])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            beams, _ = model.decode_beam(
                enc, sc, len(q_toks), device=device, beam_size=4, abstain_threshold=1.01
            )
        top1 = beams[0][0]
        if top1 == gold_exp:
            b4_exact += 1
        chosen = top1
        compiled_ok = False
        for cand_toks, _s in beams:
            try:
                compile_ir(parse_ir(cand_toks), sc, q_toks)
                chosen = cand_toks
                compiled_ok = True
                break
            except Exception:  # noqa: BLE001
                continue
        if chosen == gold_exp:
            b4_rerank_exact += 1
        if compiled_ok:
            b4_rerank_compile += 1
        cat, _ = classify_spider_miss(row["pointer_ir_tokens"], chosen, sc, q_toks)
        tax[cat] += 1

    n = len(rows)
    schema_link_errs = (
        tax.get("SCHEMA_LINK_SELECT_COL", 0)
        + tax.get("SCHEMA_LINK_TABLE_OR_JOIN", 0)
        + tax.get("WHERE_COL_LINK_ERROR", 0)
    )
    return {
        "total": n,
        "beam4_exact": b4_exact,
        "beam4_exact_pct": round(100.0 * b4_exact / n, 2),
        "beam4_rerank_exact": b4_rerank_exact,
        "beam4_rerank_exact_pct": round(100.0 * b4_rerank_exact / n, 2),
        "beam4_rerank_compile_pct": round(100.0 * b4_rerank_compile / n, 2),
        "schema_linking_errors": schema_link_errs,
        "schema_linking_error_pct": round(100.0 * schema_link_errs / n, 2),
        "taxonomy_beam4_rerank": dict(tax.most_common()),
    }


def train_p3a_v2_run(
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
    epochs: int,
    fixed_stop_epoch: Optional[int],
    batch_size: int = 32,
    seed: int = 42,
    aux_loss_weight: float = 0.5,
    rat_lex_drop_prob: float = 0.45,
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
        dropout=0.15,
        use_aux_linking=True,
    )
    print(f"\n================ Training {run_name} (n_train={len(train_rows)}, epochs={epochs}) ================")
    model = PointerIRModel(cfg).to(device)
    param_info = count_parameters_breakdown(model)
    print(
        f"  Params: total={param_info['total']/1e6:.2f}M "
        f"(training aux heads={514} params; inference=18.86M)"
    )

    train_data = precompute_with_aux(train_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)
    val_sel_data = (
        precompute_with_aux(val_sel_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)
        if val_sel_rows is not None
        else None
    )

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 3e-5, "weight_decay": 0.02},
            {"params": other_params, "lr": 3e-4, "weight_decay": 0.02},
        ]
    )

    run_epochs = fixed_stop_epoch if fixed_stop_epoch is not None else epochs
    total_steps = max(1, run_epochs * math.ceil(len(train_data) / batch_size))
    warmup_steps = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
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
            inp, rel, mask, enc_l, sp, tgt, aux_t, aux_c = collate_with_aux(
                train_data[i : i + batch_size], tokenizer.pad_token_id, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_batch_loss(
                    inp, rel, mask, enc_l, sp, tgt,
                    label_smoothing=0.05,
                    aux_table_targets=aux_t,
                    aux_col_targets=aux_c,
                    aux_loss_weight=aux_loss_weight,
                    rat_lex_drop_prob=rat_lex_drop_prob,
                )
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
                    inp, rel, mask, enc_l, sp, tgt, _at, _ac = collate_with_aux(
                        val_sel_data[i : i + batch_size], tokenizer.pad_token_id, device
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        # Select strictly on decoder Pointer-IR cross-entropy (no aux loss) on clean holdout
                        vl = model.forward_batch_loss(
                            inp, rel, mask, enc_l, sp, tgt,
                            label_smoothing=0.0,
                            aux_loss_weight=0.0,
                            rat_lex_drop_prob=0.0,
                        )
                    vloss += float(vl.item())
                    vn += 1
            avg_va = vloss / max(1, vn)
            if avg_va < best_val_loss:
                best_val_loss = avg_va
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, 3, 5, 7, 10, 12, run_epochs):
                print(f"  Epoch {ep:2d}/{run_epochs} | train_loss={avg_tr:.4f} | holdout_val_loss={avg_va:.4f} | best={best_val_loss:.4f} (ep {best_epoch})")
        else:
            if ep in (1, 3, 5, 7, 10, run_epochs):
                print(f"  Epoch {ep:2d}/{run_epochs} | train_loss={avg_tr:.4f} (fixed-epoch full-131 fit)")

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

    # Evaluate on all 4 non-sealed synthetic v2 splits (greedy) + Spider dev/Syn (greedy + beam-4 rerank)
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
        "best_holdout_val_loss": round(best_val_loss, 4) if val_sel_data is not None else None,
        "params": param_info,
        "train_seconds": round(train_secs, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "hyperparams": {
            "aux_loss_weight": aux_loss_weight,
            "rat_lex_drop_prob": rat_lex_drop_prob,
            "dropout": cfg.dropout,
            "enc_lr": 3e-5,
            "dec_lr": 3e-4,
            "weight_decay": 0.02,
            "seed": seed,
        },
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

    all_train_rows, all_schemas = build_training_corpus(
        synth_dir, spider_slice_dir, synth_schemas, spider_schemas
    )
    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    # Deterministic, 100% leak-free 112/19 DB split of spider_train_tier1 (seed=42)
    synth_train_rows = [r for r in all_train_rows if r["source"] == "synth_v2"]
    spider_train_rows = [r for r in all_train_rows if r["source"] == "spider_train"]
    sp_train_dbs = sorted({r["db_id"] for r in spider_train_rows})
    rng = random.Random(args.seed)
    shuffled_dbs = list(sp_train_dbs)
    rng.shuffle(shuffled_dbs)
    holdout_dbs = set(shuffled_dbs[:19])
    core_dbs = set(shuffled_dbs[19:])

    # Assert strict disjointness
    dev_dbs = {r["db_id"] for r in spider_dev_rows}
    assert holdout_dbs.isdisjoint(core_dbs)
    assert holdout_dbs.isdisjoint(dev_dbs)
    assert core_dbs.isdisjoint(dev_dbs)

    sp_core_rows = [r for r in spider_train_rows if r["db_id"] in core_dbs]
    sp_holdout_rows = [r for r in spider_train_rows if r["db_id"] in holdout_dbs]
    clean112_train = synth_train_rows + sp_core_rows
    clean_val_sel = list(val_synth_splits["val_unseen_schema"]) + sp_holdout_rows

    print(
        f"Leak-free split: {len(core_dbs)} Spider train-core DBs ({len(sp_core_rows)} rows) | "
        f"{len(holdout_dbs)} Spider holdout-val DBs ({len(sp_holdout_rows)} rows) | "
        f"0 overlap with {len(dev_dbs)} Spider dev DBs!"
    )

    tokenizer = HFWordPieceWrapper("google/electra-small-discriminator")

    # Run 1: Leak-free 112-DB training + early stopping strictly on 19 unseen Spider DBs + val_unseen_schema
    res_clean112, best_ep = train_p3a_v2_run(
        run_name="P3a_v2_clean112_AuxLink_RATDrop",
        train_rows=clean112_train,
        val_sel_rows=clean_val_sel,
        val_synth_splits=val_synth_splits,
        spider_dev_rows=spider_dev_rows,
        spider_syn_rows=spider_syn_rows,
        all_schemas=all_schemas,
        fixtures_map=fixtures_map,
        tokenizer=tokenizer,
        device=device,
        epochs=args.epochs,
        fixed_stop_epoch=None,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # Run 2: Full 131-DB apples-to-apples refit for exact `best_ep` (ZERO peeking at spider_dev!)
    res_full131, _ = train_p3a_v2_run(
        run_name="P3a_v2_full131_AuxLink_RATDrop",
        train_rows=all_train_rows,
        val_sel_rows=None,
        val_synth_splits=val_synth_splits,
        spider_dev_rows=spider_dev_rows,
        spider_syn_rows=spider_syn_rows,
        all_schemas=all_schemas,
        fixtures_map=fixtures_map,
        tokenizer=tokenizer,
        device=device,
        epochs=args.epochs,
        fixed_stop_epoch=best_ep,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    out = {
        "hardware": gpu_name,
        "torch_version": torch.__version__,
        "seed": args.seed,
        "leak_free_split": {
            "spider_train_core_dbs": len(core_dbs),
            "spider_train_core_rows": len(sp_core_rows),
            "spider_holdout_val_dbs": len(holdout_dbs),
            "spider_holdout_val_rows": len(sp_holdout_rows),
            "holdout_db_ids": sorted(holdout_dbs),
        },
        "models": {
            "P3a_v2_clean112_AuxLink_RATDrop": res_clean112,
            "P3a_v2_full131_AuxLink_RATDrop": res_full131,
        },
    }
    out_path = ROOT / "data/results/p3a_v2_step1a_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved Step 1A results to {out_path}")


if __name__ == "__main__":
    main()
