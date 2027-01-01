"""
Phase 9 (`H11`): Warm-Started SFT + Execution-Verified GRPO (`RLVR`) for Pointer-IR v1.2 ("Tier-1.5").

Trains both Track A champions with Pointer-IR v1.2 (`ir_vocab_size=71`, `max_dec_len=96`,
+17 tokens = ~9-17 KB extra weights, keeping 21.4 MB browser and 103.5 MB desktop footprints):
  1. `P3a_H11_v12_19M`       (warm-started from `checkpoints/h9/P3a_H9_GRPO_19M.pt`)
  2. `M4_UltraBERT_v12_150M` (warm-started from `checkpoints/h10/M4_UltraBERT_150M_GRPO.pt`)

Strictly zero-leakage protocol (ZERO Spider Dev, Spider-Syn, BIRD Dev, or `test_sealed.jsonl` peeking):
  - SFT selection strictly on Synthetic v2 `val_unseen_schema` + `val_cross_synth` + a 250-row
    held-out Gretel v1.2 validation slice (removed from training before SFT).
  - GRPO collects Beam-6 SQLite-graded rollouts strictly on `spider_train_v12.jsonl` (131 Spider
    Train `.sqlite` DBs) + 900 Synthetic Train rows, with a balanced SFT anchor preserving H3
    compositional accuracy, v1.2 Tier-1.5 syntax, and cross-schema abstention safety.

Saves checkpoints to `checkpoints/h11/` and training summaries to `data/results/h11_v12_train_results.json`.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    _score_group_candidates,
    collect_grpo_rollouts,
    eval_grounded_cross_schema,
    eval_grounded_synthetic,
    eval_user_probes,
)
from scripts.train_h9_expanded_and_reranker import precompute_h9_dataset
from tiny_text_to_sql import (
    Column,
    ColumnType,
    ForeignKey,
    Schema,
    Table,
    load_spider_tables,
)
from tiny_text_to_sql.models.encoding import FIXED_IR_VOCAB
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
    warm_start_v11_into_v12,
)
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "P3a_H11_v12_19M": {
        "warm_ckpt": ROOT / "checkpoints/h9/P3a_H9_GRPO_19M.pt",
        "epochs": 6,
        "batch_size": 32,
        "grad_accum": 1,
        "lr_enc": 6e-5,
        "lr_other": 3.5e-4,
        "grpo_epochs": 2,
        "grpo_lr_enc": 8e-6,
        "grpo_lr_other": 3e-5,
        "grpo_anchor_bs": 16,
    },
    "M4_UltraBERT_v12_150M": {
        "warm_ckpt": ROOT / "checkpoints/h10/M4_UltraBERT_150M_GRPO.pt",
        "epochs": 5,
        "batch_size": 16,
        "grad_accum": 2,
        "lr_enc": 3.5e-5,
        "lr_other": 3.0e-4,
        "grpo_epochs": 2,
        "grpo_lr_enc": 5e-6,
        "grpo_lr_other": 3e-5,
        "grpo_anchor_bs": 12,
    },
}


def _load_ext_schemas(path: Path) -> Dict[str, Schema]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Schema] = {}
    for k, v in raw.items():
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
        out[k] = Schema(db_id=v["db_id"], tables=tbls, foreign_keys=fks)
    return out


def _eval_loss(
    model: PointerIRModel,
    dataset: Sequence[Any],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start : start + batch_size]
            inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_batch_loss(inp_t, rel_t, mask_t, encs, sps, tgts, label_smoothing=0.0)
            total_loss += float(loss.item())
            n_batches += 1
    return total_loss / max(1, n_batches)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="P3a_H11_v12_19M,M4_UltraBERT_v12_150M")
    parser.add_argument("--stage", type=str, default="both", choices=("sft", "grpo", "both"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--sft-anchor-weight", type=float, default=0.22)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}", flush=True)

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_db_root = spider_raw_dir / "database"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    h7_dir = ROOT / "data/h7_upgrade"
    h11_dir = ROOT / "data/h11_v12_corpus"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}
    ext_schemas = _load_ext_schemas(h11_dir / "external_schemas_v12.json")
    ext_cells = json.loads((h11_dir / "external_cell_values_v12.json").read_text(encoding="utf-8"))
    all_schemas = {**synth_schemas, **spider_schemas, **ext_schemas}

    synth_train = load_jsonl(synth_dir / "train.jsonl")
    spider_train_t1 = load_jsonl(spider_v11_dir / "spider_train_tier1.jsonl")
    spider_train_v12_raw = load_jsonl(h11_dir / "spider_train_v12.jsonl")
    # Merge all 3,831 canonical v1.1 Spider Train rows + all NEW v1.2 Spider Train rows (~5,478 total!)
    seen_sp_q = {(r["db_id"], r["question"].strip().lower()) for r in spider_train_t1}
    spider_train_v12_extra = [
        r for r in spider_train_v12_raw
        if (r["db_id"], r["question"].strip().lower()) not in seen_sp_q
    ]
    spider_train_v12 = spider_train_t1 + spider_train_v12_extra
    para_train = load_jsonl(h7_dir / "paraphrases_v1_1.jsonl")
    comp_h3_train = load_jsonl(h7_dir / "compositional_h3_train.jsonl")
    bal_abs_train = load_jsonl(h7_dir / "balanced_abstain_train.jsonl")
    ext_train_v12_all = load_jsonl(h11_dir / "external_train_v12.jsonl")

    # Hold out 250 Gretel v1.2 rows (strictly disjoint DBs!) for clean v1.2 SFT checkpoint selection
    gretel_v12_only = [r for r in ext_train_v12_all if r.get("source") == "gretel_v12" and r.get("uses_v12")]
    rng_split = random.Random(args.seed + 77)
    rng_split.shuffle(gretel_v12_only)
    val_v12_rows = gretel_v12_only[:250]
    val_v12_dbs = {r["db_id"] for r in val_v12_rows}
    ext_train_v12 = [r for r in ext_train_v12_all if r["db_id"] not in val_v12_dbs]

    # Upweight new Spider v1.2 + BIRD v1.2 rows 2x so the warm-started model rapidly masters all 17 new tokens
    spider_v12_boost = [r for r in spider_train_v12 if r.get("uses_v12")]
    bird_v12_boost = [r for r in ext_train_v12 if str(r.get("source", "")).startswith("bird_train_v12") and r.get("uses_v12")]
    full_train = (
        synth_train
        + spider_train_v12
        + spider_v12_boost
        + para_train
        + comp_h3_train
        + bal_abs_train
        + ext_train_v12
        + bird_v12_boost
    )
    print(
        f"Loaded H11 v1.2 corpus: total_train={len(full_train)} "
        f"(spider_v12={len(spider_train_v12)} +{len(spider_v12_boost)} boost, "
        f"ext_v12={len(ext_train_v12)} +{len(bird_v12_boost)} bird_boost, "
        f"val_v12_holdout={len(val_v12_rows)})",
        flush=True,
    )

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_v11_dir / "spider_dev_tier1.jsonl")
    unseen_synth_dbs = sorted({r["db_id"] for r in val_synth_splits["val_unseen_schema"]})
    spider_dev_dbs = sorted({r["db_id"] for r in spider_dev_rows})
    val_cross_synth = build_cross_schema_negatives(
        val_synth_splits["val_unseen_schema"], unseen_synth_dbs, all_schemas, 100, args.seed + 100, "val_xneg_sy"
    )
    val_cross_spider = build_cross_schema_negatives(
        spider_dev_rows, spider_dev_dbs, all_schemas, 100, args.seed + 101, "val_xneg_sp"
    )
    sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth) + list(val_v12_rows)

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)

    ckpt_dir = ROOT / "checkpoints/h11"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data/results/h11_v12_train_results.json"
    results: Dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"seed": args.seed, "ir_vocab_size": len(FIXED_IR_VOCAB), "models": {}}
    )

    target_models = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in target_models:
        spec = MODEL_SPECS[name]
        sft_ckpt_path = ckpt_dir / f"{name}_SFT.pt"
        grpo_ckpt_path = ckpt_dir / f"{name}_GRPO.pt"

        warm_saved = torch.load(spec["warm_ckpt"], map_location="cpu", weights_only=False)
        base_cfg_dict = dict(warm_saved["config"])
        base_cfg_dict["ir_vocab_size"] = len(FIXED_IR_VOCAB)
        base_cfg_dict["max_dec_len"] = 96
        base_cfg_dict["max_seq_len"] = 512
        base_cfg_dict["num_rat_relations"] = 18
        v12_cfg = PointerIRModelConfig(**base_cfg_dict)
        assert v12_cfg.pretrained_name is not None
        tok = HFWordPieceWrapper(v12_cfg.pretrained_name)

        # ---------------------- STAGE 1: SFT ----------------------
        if args.stage in ("sft", "both"):
            set_seed(args.seed)
            print(f"\n================ Stage 1 SFT (Pointer-IR v1.2): {name} ================", flush=True)
            model = PointerIRModel(v12_cfg).to(device)
            ws_stats = warm_start_v11_into_v12(model, warm_saved["state_dict"])
            p_info = count_parameters_breakdown(model)
            print(
                f"  [{name}] Warm-start from {spec['warm_ckpt'].name}: {ws_stats} | "
                f"Params: {p_info['total']/1e6:.2f}M | ir_vocab={v12_cfg.ir_vocab_size} max_dec={v12_cfg.max_dec_len}",
                flush=True,
            )

            print(f"  [{name}] Precomputing {len(full_train)} train + {len(sel_rows)} sel rows ...", flush=True)
            t_pre = time.perf_counter()
            train_data, tr_stats = precompute_h9_dataset(
                full_train, all_schemas, vg_cache, fixtures_map, ext_cells, tok,
                max_seq_len=v12_cfg.max_seq_len, value_dropout_prob=0.15, seed=args.seed,
            )
            # Filter out any sequence exceeding max_dec_len
            train_data = [x for x in train_data if len(x[3]) <= v12_cfg.max_dec_len]
            sel_data, _ = precompute_h9_dataset(
                sel_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok,
                max_seq_len=v12_cfg.max_seq_len, value_dropout_prob=0.0, seed=args.seed + 1,
            )
            sel_data = [x for x in sel_data if len(x[3]) <= v12_cfg.max_dec_len]
            print(
                f"  [{name}] Precomputed in {time.perf_counter()-t_pre:.1f}s: "
                f"train={len(train_data)} (cell_hits={tr_stats['with_cell_match']}), sel={len(sel_data)}",
                flush=True,
            )

            p_enc = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
            p_oth = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
            opt = torch.optim.AdamW([
                {"params": p_enc, "lr": spec["lr_enc"], "weight_decay": 0.01},
                {"params": p_oth, "lr": spec["lr_other"], "weight_decay": 0.01},
            ])

            bs = spec["batch_size"]
            ga = spec["grad_accum"]
            epochs = spec["epochs"]
            steps_per_ep = math.ceil(len(train_data) / (bs * ga))
            total_steps = steps_per_ep * epochs
            warmup_steps = max(1, int(0.06 * total_steps))

            def _lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

            best_sel = float("inf")
            best_ep = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            sft_logs = []
            t0 = time.perf_counter()

            for ep in range(1, epochs + 1):
                model.train()
                random.shuffle(train_data)
                ep_loss = 0.0
                n_b = 0
                opt.zero_grad(set_to_none=True)
                t_ep = time.perf_counter()

                for bi, start in enumerate(range(0, len(train_data), bs)):
                    batch = train_data[start : start + bs]
                    inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        loss = model.forward_batch_loss(
                            inp_t, rel_t, mask_t, encs, sps, tgts, label_smoothing=0.05
                        )
                    (loss / ga).backward()
                    ep_loss += float(loss.item())
                    n_b += 1

                    if (bi + 1) % ga == 0 or (start + bs) >= len(train_data):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                sel_loss = _eval_loss(model, sel_data, tok.pad_token_id, device, batch_size=bs)
                ep_log = {
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, n_b), 4),
                    "sel_loss": round(sel_loss, 4),
                    "elapsed_sec": round(time.perf_counter() - t_ep, 1),
                }
                sft_logs.append(ep_log)
                improved = sel_loss < best_sel
                if improved:
                    best_sel = sel_loss
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [{name} SFT ep {ep}/{epochs}] train={ep_log['train_loss']:.4f} "
                    f"sel={sel_loss:.4f} ({ep_log['elapsed_sec']}s){' *BEST*' if improved else ''}",
                    flush=True,
                )

            train_secs = time.perf_counter() - t0
            model.load_state_dict(best_state)
            model.eval()
            val_res = {
                s: eval_grounded_synthetic(model, val_synth_splits[s], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
                for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
            }
            x_sy = eval_grounded_cross_schema(model, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
            x_sp = eval_grounded_cross_schema(model, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
            probes = eval_user_probes(model, all_schemas, vg_cache, tok, device, tau=0.85)

            torch.save(
                {
                    "config": asdict(v12_cfg),
                    "state_dict": best_state,
                    "best_epoch": best_ep,
                    "best_sel_loss": best_sel,
                    "train_seconds": round(train_secs, 1),
                    "sft_logs": sft_logs,
                    "params": p_info,
                },
                sft_ckpt_path,
            )
            results["models"][f"{name}_SFT"] = {
                "params": p_info,
                "best_epoch": best_ep,
                "best_sel_loss": round(best_sel, 4),
                "train_seconds": round(train_secs, 1),
                "sft_logs": sft_logs,
                "val_synth": val_res,
                "cross_schema_synth": x_sy,
                "cross_schema_spider": x_sp,
                "user_probes": probes,
                "checkpoint": str(sft_ckpt_path.relative_to(ROOT)),
            }
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"  [{name}_SFT DONE] iid={val_res['val_iid']['overall_acc_pct']}% "
                f"unseen={val_res['val_unseen_schema']['overall_acc_pct']}% "
                f"H3={val_res['val_unseen_skeleton']['overall_acc_pct']}% "
                f"para={val_res['val_unseen_paraphrase']['overall_acc_pct']}% "
                f"xSy={x_sy['refused_any_pct']}% xSp={x_sp['refused_any_pct']}%",
                flush=True,
            )
            del model, opt, sched, train_data, sel_data, best_state
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # ---------------------- STAGE 2: EXECUTION-VERIFIED GRPO ----------------------
        if args.stage in ("grpo", "both"):
            set_seed(args.seed + 200)
            print(f"\n================ Stage 2 Execution-Verified GRPO (v1.2): {name} ================", flush=True)
            saved_sft = torch.load(sft_ckpt_path, map_location=device, weights_only=False)
            sft_cfg = PointerIRModelConfig(**saved_sft["config"])

            ref_model = PointerIRModel(sft_cfg).to(device)
            ref_model.load_state_dict(saved_sft["state_dict"])
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False

            policy = PointerIRModel(sft_cfg).to(device)
            policy.load_state_dict(saved_sft["state_dict"])
            p_info = count_parameters_breakdown(policy)

            # Balanced SFT anchor (v1.1 safety/H3/paraphrase + v1.2 Spider/BIRD Tier-1.5 rows!)
            rng_anc = random.Random(args.seed + 9)
            para_sample = list(para_train)
            rng_anc.shuffle(para_sample)
            synth_sample_anc = list(synth_train)
            rng_anc.shuffle(synth_sample_anc)
            v12_anc_pool = list(spider_v12_boost) + list(bird_v12_boost)
            rng_anc.shuffle(v12_anc_pool)
            anchor_rows = (
                list(comp_h3_train)
                + list(bal_abs_train)
                + synth_sample_anc[:1000]
                + para_sample[:1200]
                + v12_anc_pool[:1200]
            )
            anchor_data, _ = precompute_h9_dataset(
                anchor_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok,
                max_seq_len=sft_cfg.max_seq_len, value_dropout_prob=0.10, seed=args.seed + 9,
            )
            anchor_data = [x for x in anchor_data if len(x[3]) <= sft_cfg.max_dec_len]

            print(
                f"  [{name}_GRPO] Collecting Beam-{args.beam_size} SQLite-graded rollouts on "
                f"{len(spider_train_v12)} Spider Train v1.2 + 900 Synth rows ...",
                flush=True,
            )
            t_roll = time.perf_counter()
            groups, r_stats = collect_grpo_rollouts(
                policy, ref_model, spider_train_v12, synth_train, all_schemas, fixtures_map,
                spider_db_root, vg_cache, spider_cache, tok, device,
                beam_size=args.beam_size, max_synth_rows=900, seed=args.seed + 31,
            )
            # Filter any rollout group with sequence >= max_dec_len
            groups = [g for g in groups if all(len(seq) <= sft_cfg.max_dec_len for seq in g["cand_seqs"])]
            print(f"  [{name}_GRPO] Rollouts in {time.perf_counter()-t_roll:.1f}s: {r_stats} (usable_groups={len(groups)})", flush=True)

            p_enc = [p for n, p in policy.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
            p_oth = [p for n, p in policy.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
            opt_rl = torch.optim.AdamW([
                {"params": p_enc, "lr": spec["grpo_lr_enc"], "weight_decay": 0.01},
                {"params": p_oth, "lr": spec["grpo_lr_other"], "weight_decay": 0.01},
            ])

            init_us = eval_grounded_synthetic(policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["overall_acc_pct"]
            init_xs = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["refused_any_pct"]
            best_joint = 0.5 * init_us + 0.5 * init_xs
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            best_ep = 0
            print(f"  [Init SFT] val_unseen_schema={init_us:.2f}% | xSynth={init_xs:.1f}% | joint={best_joint:.2f}", flush=True)

            clip_eps = 0.20
            groups_per_step = 8
            anchor_bs = spec["grpo_anchor_bs"]
            anchor_indices = list(range(len(anchor_data)))
            anchor_ptr = 0
            grpo_logs = []
            t0 = time.perf_counter()

            for ep in range(1, spec["grpo_epochs"] + 1):
                policy.train()
                random.shuffle(groups)
                random.shuffle(anchor_indices)
                pg_sum = kl_sum = anc_sum = n_steps = acc_count = 0
                opt_rl.zero_grad(set_to_none=True)

                for gi, grp in enumerate(groups):
                    rew = torch.tensor(grp["rewards"], dtype=torch.float32, device=device)
                    adv = (rew - rew.mean()) / (rew.std() + 1e-6)
                    old_lp = grp["old_lp"].to(device)
                    ref_lp = grp["ref_lp"].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        cur_lp, _ = _score_group_candidates(policy, grp["enc"], grp["sp"], grp["cand_seqs"], tok.pad_token_id, device)
                    cur_lp = cur_lp.float()
                    ratio = torch.exp(torch.clamp(cur_lp - old_lp, -4.0, 4.0))
                    pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
                    log_r = torch.clamp(ref_lp - cur_lp, -4.0, 4.0)
                    kl_k3 = (torch.exp(log_r) - log_r - 1.0).mean()
                    ((pg_loss + args.kl_beta * kl_k3) / groups_per_step).backward()
                    pg_sum += float(pg_loss.item())
                    kl_sum += float(kl_k3.item())
                    acc_count += 1

                    if acc_count == groups_per_step or gi == len(groups) - 1:
                        if anchor_ptr + anchor_bs > len(anchor_indices):
                            random.shuffle(anchor_indices)
                            anchor_ptr = 0
                        anc_batch = [anchor_data[i] for i in anchor_indices[anchor_ptr : anchor_ptr + anchor_bs]]
                        anchor_ptr += anchor_bs
                        inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(anc_batch, tok.pad_token_id, device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            anc_loss = policy.forward_batch_loss(inp_t, rel_t, mask_t, encs, sps, tgts, label_smoothing=0.05)
                        (args.sft_anchor_weight * anc_loss).backward()
                        anc_sum += float(anc_loss.item())
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                        opt_rl.step()
                        opt_rl.zero_grad(set_to_none=True)
                        n_steps += 1
                        acc_count = 0

                us_ep = eval_grounded_synthetic(policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["overall_acc_pct"]
                xs_ep = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["refused_any_pct"]
                joint_ep = 0.5 * us_ep + 0.5 * xs_ep
                ep_log = {
                    "epoch": ep,
                    "pg_loss": round(pg_sum / max(1, len(groups)), 4),
                    "kl_k3": round(kl_sum / max(1, len(groups)), 4),
                    "anc_loss": round(anc_sum / max(1, n_steps), 4),
                    "val_unseen_schema": us_ep,
                    "xSynth": xs_ep,
                    "joint": round(joint_ep, 2),
                }
                grpo_logs.append(ep_log)
                improved = joint_ep >= best_joint
                if improved:
                    best_joint = joint_ep
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                print(
                    f"  [{name}_GRPO ep {ep}/{spec['grpo_epochs']}] pg={ep_log['pg_loss']:.4f} "
                    f"kl={ep_log['kl_k3']:.4f} anc={ep_log['anc_loss']:.4f} | "
                    f"unseen={us_ep:.2f}% xSy={xs_ep:.1f}% joint={joint_ep:.2f}{' *BEST*' if improved else ''}",
                    flush=True,
                )

            grpo_secs = time.perf_counter() - t0
            policy.load_state_dict(best_state)
            policy.eval()
            val_res = {
                s: eval_grounded_synthetic(policy, val_synth_splits[s], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
                for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
            }
            x_sy = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
            x_sp = eval_grounded_cross_schema(policy, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
            probes = eval_user_probes(policy, all_schemas, vg_cache, tok, device, tau=0.85)

            torch.save(
                {
                    "config": asdict(sft_cfg),
                    "state_dict": best_state,
                    "best_epoch": best_ep,
                    "best_joint": best_joint,
                    "grpo_seconds": round(grpo_secs, 1),
                    "rollout_stats": r_stats,
                    "grpo_logs": grpo_logs,
                    "params": p_info,
                },
                grpo_ckpt_path,
            )
            results["models"][f"{name}_GRPO"] = {
                "params": p_info,
                "best_epoch": best_ep,
                "best_joint": round(best_joint, 2),
                "grpo_seconds": round(grpo_secs, 1),
                "rollout_stats": r_stats,
                "grpo_logs": grpo_logs,
                "val_synth": val_res,
                "cross_schema_synth": x_sy,
                "cross_schema_spider": x_sp,
                "user_probes": probes,
                "checkpoint": str(grpo_ckpt_path.relative_to(ROOT)),
            }
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"  [{name}_GRPO DONE] iid={val_res['val_iid']['overall_acc_pct']}% "
                f"unseen={val_res['val_unseen_schema']['overall_acc_pct']}% "
                f"H3={val_res['val_unseen_skeleton']['overall_acc_pct']}% "
                f"para={val_res['val_unseen_paraphrase']['overall_acc_pct']}% "
                f"xSy={x_sy['refused_any_pct']}% xSp={x_sp['refused_any_pct']}%",
                flush=True,
            )
            del policy, ref_model, opt_rl, groups, anchor_data, best_state
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
