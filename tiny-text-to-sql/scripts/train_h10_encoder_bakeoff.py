"""
Phase 7 (`H10`): Controlled 4-Way Modern Encoder Bake-Off on 16,350 Real Schemas + Value Grounding.

Benchmarks 4 cutting-edge 2025/2026 encoders head-to-head on our exact `30,607`-row `16,350`-schema
Value-Grounded Pointer-IR v1.1 corpus (strictly zero Spider Dev or `test_sealed.jsonl` peeking!):
  1. `M1_EdgeCoder_31M`   (`knowledgator/EdgeCoder-31M`, DeBERTa-v2 ModernELECTRA, ~36.5M total)
  2. `M2_Ettin_32M`       (`jhu-clsp/ettin-encoder-32m`, ModernBERT, ~37.3M total)
  3. `M3_Ettin_68M`       (`jhu-clsp/ettin-encoder-68m`, ModernBERT, ~80.0M total)
  4. `M4_UltraBERT_150M`  (`dmis-lab/UltraBERT-150M`, UltraBERT RoPE/SwiGLU, ~163.0M total)

Each contender trains for 6 epochs (bf16 on RTX 4090, differential LRs, cosine schedule, 15%
value-dropout), selects its checkpoint strictly on Synthetic v2 `val_unseen_schema + val_cross_synth`,
and evaluates Greedy, Beam-8, Bayesian `MBR+NE` (+ Value Snapping), and Beam-4/8 Oracles on
Official Spider Dev (`n=583` + paired `n=150`) and Spider-Syn (`n=570` + paired `n=150`), plus
all 4 Synthetic v2 val splits and cross-schema safety probes.

Saves checkpoints to `checkpoints/h10/` and incremental results to
`data/results/h10_modern_encoders_results.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_spider_exec import SpiderGoldCache
from scripts.run_pilot import (
    _fixtures_from_list,
    _schema_from_dict,
    collate_pointer_batch,
    load_jsonl,
    set_seed,
)
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from scripts.train_h8_value_rlvr import (
    eval_grounded_cross_schema,
    eval_grounded_synthetic,
    eval_user_probes,
)
from scripts.train_h9_expanded_and_reranker import eval_spider_beam8_full, precompute_h9_dataset
from tiny_text_to_sql import (
    Column,
    ColumnType,
    ForeignKey,
    Schema,
    Table,
    load_spider_tables,
)
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
)
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


CONTENDERS: List[Dict[str, Any]] = [
    {
        "name": "M1_EdgeCoder_31M",
        "pretrained_name": "knowledgator/EdgeCoder-31M",
        "d_model": 256,
        "d_ff": 1024,
        "n_heads": 4,
        "n_rat": 2,
        "n_dec": 3,
        "lr_enc": 8e-5,
        "lr_other": 4e-4,
        "batch_size": 32,
        "grad_accum": 1,
        "epochs": 6,
    },
    {
        "name": "M2_Ettin_32M",
        "pretrained_name": "jhu-clsp/ettin-encoder-32m",
        "d_model": 256,
        "d_ff": 1024,
        "n_heads": 4,
        "n_rat": 2,
        "n_dec": 3,
        "lr_enc": 8e-5,
        "lr_other": 4e-4,
        "batch_size": 32,
        "grad_accum": 1,
        "epochs": 6,
    },
    {
        "name": "M3_Ettin_68M",
        "pretrained_name": "jhu-clsp/ettin-encoder-68m",
        "d_model": 384,
        "d_ff": 1536,
        "n_heads": 6,
        "n_rat": 2,
        "n_dec": 3,
        "lr_enc": 6e-5,
        "lr_other": 3.5e-4,
        "batch_size": 32,
        "grad_accum": 1,
        "epochs": 6,
    },
    {
        "name": "M4_UltraBERT_150M",
        "pretrained_name": "dmis-lab/UltraBERT-150M",
        "d_model": 384,
        "d_ff": 1536,
        "n_heads": 6,
        "n_rat": 2,
        "n_dec": 3,
        "lr_enc": 4e-5,
        "lr_other": 3.5e-4,
        "batch_size": 16,
        "grad_accum": 2,
        "epochs": 6,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", type=str, default="", help="Comma-separated contender names to run")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}", flush=True)

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_db_root = spider_raw_dir / "database"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    h7_dir = ROOT / "data/h7_upgrade"
    h9_dir = ROOT / "data/h9_expanded"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}

    ext_schemas_raw = json.loads((h9_dir / "external_schemas.json").read_text(encoding="utf-8"))
    ext_schemas = {}
    for k, v in ext_schemas_raw.items():
        tbls = tuple(
            Table(
                name=t["name"],
                columns=tuple(
                    Column(
                        name=c["name"],
                        col_type=ColumnType(c["col_type"]),
                        primary_key=bool(c.get("primary_key", False)),
                        nullable=bool(c.get("nullable", True)),
                    )
                    for c in t["columns"]
                ),
            )
            for t in v["tables"]
        )
        fks = tuple(
            ForeignKey(
                from_table=fk["from_table"],
                from_column=fk["from_column"],
                to_table=fk["to_table"],
                to_column=fk["to_column"],
            )
            for fk in v.get("foreign_keys", ())
        )
        ext_schemas[k] = Schema(db_id=v["db_id"], tables=tbls, foreign_keys=fks)
    ext_cells = json.loads((h9_dir / "external_cell_values.json").read_text(encoding="utf-8"))
    all_schemas = {**synth_schemas, **spider_schemas, **ext_schemas}

    synth_train = load_jsonl(synth_dir / "train.jsonl")
    spider_train = load_jsonl(spider_v11_dir / "spider_train_tier1.jsonl")
    para_train = load_jsonl(h7_dir / "paraphrases_v1_1.jsonl")
    comp_h3_train = load_jsonl(h7_dir / "compositional_h3_train.jsonl")
    bal_abs_train = load_jsonl(h7_dir / "balanced_abstain_train.jsonl")
    ext_train = load_jsonl(h9_dir / "external_train.jsonl")
    full_train = synth_train + spider_train + para_train + comp_h3_train + bal_abs_train + ext_train

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_v11_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_v11_dir / "spider_syn_dev_tier1.jsonl")

    ink_preds_path = ROOT / "data/results/inkling_spider_exec_preds.jsonl"
    paired_sp_ids, paired_syn_ids = set(), set()
    for line in ink_preds_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("split") == "spider_dev_tier1":
                paired_sp_ids.add(rec["id"])
            elif rec.get("split") == "spider_syn_dev_tier1":
                paired_syn_ids.add(rec["id"])

    unseen_synth_dbs = sorted({r["db_id"] for r in val_synth_splits["val_unseen_schema"]})
    spider_dev_dbs = sorted({r["db_id"] for r in spider_dev_rows})
    val_cross_synth = build_cross_schema_negatives(
        val_synth_splits["val_unseen_schema"], unseen_synth_dbs, all_schemas, 100, args.seed + 100, "val_xneg_sy"
    )
    val_cross_spider = build_cross_schema_negatives(
        spider_dev_rows, spider_dev_dbs, all_schemas, 100, args.seed + 101, "val_xneg_sp"
    )
    sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth)

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)

    ckpt_dir = ROOT / "checkpoints/h10"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data/results/h10_modern_encoders_results.json"
    results: Dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"seed": args.seed, "train_rows": len(full_train), "models": {}}
    )

    only_set = {s.strip() for s in args.only.split(",") if s.strip()}
    for spec in CONTENDERS:
        name = spec["name"]
        if only_set and name not in only_set:
            continue
        if args.skip_existing and name in results.get("models", {}):
            print(f"\nSkipping already completed {name}", flush=True)
            continue

        ckpt_out = ckpt_dir / f"{name}_SFT.pt"
        if args.skip_existing and ckpt_out.exists() and name not in results.get("models", {}):
            print(f"\n================ Evaluating Existing Checkpoint {name} ================", flush=True)
            tok = HFWordPieceWrapper(spec["pretrained_name"])
            saved = torch.load(ckpt_out, map_location=device, weights_only=False)
            cfg = PointerIRModelConfig(**saved["config"])
            model = PointerIRModel(cfg).to(device)
            model.load_state_dict(saved["state_dict"])
            model = model.float()
            p_info = count_parameters_breakdown(model)
            best_ep = saved.get("best_epoch", 5)
            best_loss = saved.get("best_sel_loss", 0.0)
            train_secs = saved.get("train_seconds", 0.0)
        else:
            set_seed(args.seed)
            print(f"\n================ Training {name} ({spec['pretrained_name']}) ================", flush=True)
            tok = HFWordPieceWrapper(spec["pretrained_name"])
            t_pre = time.perf_counter()
            train_data, tr_stats = precompute_h9_dataset(
                full_train, all_schemas, vg_cache, fixtures_map, ext_cells, tok,
                max_seq_len=512, value_dropout_prob=0.15, seed=args.seed,
            )
            sel_data, _ = precompute_h9_dataset(
                sel_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok,
                max_seq_len=512, value_dropout_prob=0.0, seed=args.seed + 1,
            )
            print(f"  [{name}] Tokenized {len(train_data)} rows in {time.perf_counter()-t_pre:.1f}s | {tr_stats}", flush=True)

            cfg = PointerIRModelConfig(
                mode="pretrained",
                pretrained_name=spec["pretrained_name"],
                d_model=spec["d_model"],
                d_ff=spec["d_ff"],
                n_heads=spec["n_heads"],
                n_rat_adapter_layers=spec["n_rat"],
                n_dec_layers=spec["n_dec"],
                max_seq_len=512,
                num_rat_relations=18,
                dropout=0.10,
            )
            model = PointerIRModel(cfg).to(device)
            p_info = count_parameters_breakdown(model)
            print(f"  [{name}] Params: {p_info['total']/1e6:.2f}M total", flush=True)

            enc_p = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
            oth_p = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
            opt = torch.optim.AdamW([
                {"params": enc_p, "lr": spec["lr_enc"], "weight_decay": 0.01},
                {"params": oth_p, "lr": spec["lr_other"], "weight_decay": 0.01},
            ])

            bs = spec["batch_size"]
            ga = spec["grad_accum"]
            epochs = spec["epochs"]
            steps_per_ep = math.ceil(math.ceil(len(train_data) / bs) / ga)
            tot_steps = max(1, epochs * steps_per_ep)
            warm_steps = max(1, int(0.08 * tot_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm_steps if s < warm_steps else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_steps) / max(1, tot_steps - warm_steps)))),
            )

            best_loss = float("inf")
            best_ep = 1
            best_state = None
            indices = list(range(len(train_data)))
            t0 = time.perf_counter()

            for ep in range(1, epochs + 1):
                model.train()
                random.shuffle(indices)
                tr_sum = nb = 0
                opt.zero_grad(set_to_none=True)
                acc = 0
                for i in range(0, len(indices), bs):
                    batch = [train_data[k] for k in indices[i : i + bs]]
                    inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        loss = model.forward_batch_loss(inp, rel, mask, encs, sps, tgts, label_smoothing=0.03)
                    (loss / ga).backward()
                    tr_sum += float(loss.item())
                    nb += 1
                    acc += 1
                    if acc == ga or (i + bs) >= len(indices):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)
                        acc = 0

                model.eval()
                va_sum = vn = 0
                with torch.no_grad():
                    for i in range(0, len(sel_data), bs):
                        vb = sel_data[i : i + bs]
                        vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            vl = model.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                        va_sum += float(vl.item())
                        vn += 1
                avg_tr, avg_va = tr_sum / max(1, nb), va_sum / max(1, vn)
                if avg_va < best_loss:
                    best_loss = avg_va
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{name}] Epoch {ep}/{epochs} | train={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss:.4f} (ep {best_ep}) ({time.perf_counter()-t0:.0f}s)", flush=True)

            train_secs = round(time.perf_counter() - t0, 1)
            assert best_state is not None
            model.load_state_dict(best_state)
            torch.save({"config": asdict(cfg), "state_dict": best_state, "best_epoch": best_ep, "best_sel_loss": round(best_loss, 4), "train_seconds": train_secs}, ckpt_out)
            del opt, sched, best_state, train_data, sel_data

        # Full evaluation
        synth_r = {s: eval_grounded_synthetic(model, r, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85) for s, r in val_synth_splits.items()}
        cs_sy = eval_grounded_cross_schema(model, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        cs_sp = eval_grounded_cross_schema(model, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        probes = eval_user_probes(model, all_schemas, vg_cache, tok, device, tau=0.85)
        sp_dev = eval_spider_beam8_full(model, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids)
        sp_syn = eval_spider_beam8_full(model, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids)

        print(f"  [{name}] Synth: iid={synth_r['val_iid']['overall_acc_pct']:.1f}% us={synth_r['val_unseen_schema']['overall_acc_pct']:.1f}% h3={synth_r['val_unseen_skeleton']['exec_acc_pct']:.1f}% para={synth_r['val_unseen_paraphrase']['overall_acc_pct']:.1f}% | xSy={cs_sy['refused_any_pct']:.1f}% xSp={cs_sp['refused_any_pct']:.1f}%", flush=True)
        print(f"  [{name}] Spider Dev (n=583): Greedy={sp_dev['greedy_ex_pct']}% | B8={sp_dev['beam8_top1_ex_pct']}% | MBR+NE={sp_dev['mbr_ne_ex_pct']}% (p150={sp_dev['paired_150']['mbr_ne_ex_pct']}%, Orac8={sp_dev['oracle_beam8_ex_pct']}%)", flush=True)
        print(f"  [{name}] Spider-Syn (n=570): Greedy={sp_syn['greedy_ex_pct']}% | B8={sp_syn['beam8_top1_ex_pct']}% | MBR+NE={sp_syn['mbr_ne_ex_pct']}% (p150={sp_syn['paired_150']['mbr_ne_ex_pct']}%, Orac8={sp_syn['oracle_beam8_ex_pct']}%)", flush=True)

        results["models"][name] = {
            "pretrained_name": spec["pretrained_name"],
            "checkpoint": str(ckpt_out),
            "params": p_info,
            "best_epoch": best_ep,
            "best_sel_loss": round(best_loss, 4),
            "train_seconds": train_secs,
            "synthetic_v2_validation": synth_r,
            "cross_schema_abstain_tau085": {"unseen_synth_100": cs_sy, "spider_dev_100": cs_sp, "probes": probes},
            "spider_dev": sp_dev,
            "spider_syn": sp_syn,
        }
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nCompleted 4-way Modern Encoder Bake-Off -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
