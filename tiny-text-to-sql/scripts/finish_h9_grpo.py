"""
Complete Stage 2 (`P3a_H9_GRPO_19M`) cleanly from the saved `checkpoints/h9/P3a_H9_SFT_19M.pt`
using a balanced joint Synthetic selection gate (`0.5 * val_unseen_schema + 0.5 * xSynth`,
strictly zero Spider Dev / `test_sealed.jsonl` peeking!), then evaluate Greedy, Beam-8,
Bayesian `MBR+NE` (+ Value Snapping), and Beam-8 Oracle on official Spider Dev (`n=583`)
and Spider-Syn (`n=570`), and merge into `data/results/h9_expanded_reranker_results.json`.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict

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
from scripts.train_h9_expanded_and_reranker import eval_spider_beam8_full, precompute_h9_dataset
from tiny_text_to_sql import load_spider_tables
from tiny_text_to_sql.learned_reranker import ExecutionRerankerMLP
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    count_parameters_breakdown,
)
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


def main() -> None:
    seed = 42
    set_seed(seed + 200)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_db_root = spider_raw_dir / "database"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    h7_dir = ROOT / "data/h7_upgrade"
    ckpt_dir = ROOT / "checkpoints/h9"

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
        val_synth_splits["val_unseen_schema"], unseen_synth_dbs, all_schemas, 100, seed + 100, "val_xneg_sy"
    )
    val_cross_spider = build_cross_schema_negatives(
        spider_dev_rows, spider_dev_dbs, all_schemas, 100, seed + 101, "val_xneg_sp"
    )

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)
    tok = HFWordPieceWrapper("google/electra-small-discriminator")

    saved_sft = torch.load(ckpt_dir / "P3a_H9_SFT_19M.pt", map_location=device, weights_only=False)
    sft_cfg = PointerIRModelConfig(**saved_sft["config"])

    ref_model = PointerIRModel(sft_cfg).to(device)
    ref_model.load_state_dict(saved_sft["state_dict"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    policy = PointerIRModel(sft_cfg).to(device)
    policy.load_state_dict(saved_sft["state_dict"])

    # Balanced SFT anchor (~18% abstain) preserving paraphrase accuracy + cross-schema safety
    rng_anc = random.Random(seed + 9)
    para_sample = list(para_train)
    rng_anc.shuffle(para_sample)
    synth_sample_anc = list(synth_train)
    rng_anc.shuffle(synth_sample_anc)
    anchor_rows = list(comp_h3_train) + list(bal_abs_train) + synth_sample_anc[:1200] + para_sample[:1400]
    anchor_data, _ = precompute_h9_dataset(
        anchor_rows, all_schemas, vg_cache, fixtures_map, {}, tok, max_seq_len=512, value_dropout_prob=0.10, seed=seed + 9
    )

    print("Collecting Beam-6 SQLite-graded rollouts from P3a_H9_SFT_19M ...", flush=True)
    groups, r_stats = collect_grpo_rollouts(
        policy, ref_model, spider_train, synth_train, all_schemas, fixtures_map,
        spider_db_root, vg_cache, spider_cache, tok, device,
        beam_size=6, max_synth_rows=900, seed=seed + 31,
    )
    print(f"Rollout stats: {r_stats}", flush=True)

    p_enc = [p for n, p in policy.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    p_oth = [p for n, p in policy.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    opt_rl = torch.optim.AdamW([
        {"params": p_enc, "lr": 8e-6, "weight_decay": 0.01},
        {"params": p_oth, "lr": 3e-5, "weight_decay": 0.01},
    ])

    t0 = time.perf_counter()
    kl_beta, clip_eps, sft_anchor_weight, groups_per_step = 0.04, 0.20, 0.20, 8
    anchor_indices = list(range(len(anchor_data)))
    anchor_ptr = 0

    init_us = eval_grounded_synthetic(policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["overall_acc_pct"]
    init_xs = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["refused_any_pct"]
    best_joint = 0.5 * init_us + 0.5 * init_xs
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_ep = 0
    print(f"  [Init SFT] val_unseen_schema={init_us:.2f}% | xSynth={init_xs:.1f}% | joint={best_joint:.2f}", flush=True)

    grpo_logs = []
    for ep in range(1, 3):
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
            ((pg_loss + kl_beta * kl_k3) / groups_per_step).backward()
            pg_sum += float(pg_loss.item())
            kl_sum += float(kl_k3.item())
            acc_count += 1

            if acc_count == groups_per_step or gi == len(groups) - 1:
                ab = [anchor_data[anchor_indices[(anchor_ptr + k) % len(anchor_indices)]] for k in range(16)]
                anchor_ptr = (anchor_ptr + 16) % len(anchor_indices)
                ainp, arel, amask, aencs, asps, atgts = collate_pointer_batch(ab, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    aloss = policy.forward_batch_loss(ainp, arel, amask, aencs, asps, atgts, label_smoothing=0.02)
                (sft_anchor_weight * aloss).backward()
                anc_sum += float(aloss.item())
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_rl.step()
                opt_rl.zero_grad(set_to_none=True)
                n_steps += 1
                acc_count = 0

        us_now = eval_grounded_synthetic(policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["overall_acc_pct"]
        xs_now = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)["refused_any_pct"]
        joint = 0.5 * us_now + 0.5 * xs_now
        print(f"  [H9 GRPO Ep{ep}] pg={pg_sum/len(groups):.4f} | kl={kl_sum/len(groups):.4f} | us={us_now:.2f}% | xSynth={xs_now:.1f}% | joint={joint:.2f}", flush=True)
        grpo_logs.append({"epoch": ep, "pg_loss": round(pg_sum / len(groups), 4), "kl_k3": round(kl_sum / len(groups), 4), "val_unseen_schema_overall_pct": us_now, "val_cross_synth_refused_pct": xs_now, "joint_sel": round(joint, 2)})
        if joint > best_joint:
            best_joint = joint
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    rl_secs = round(time.perf_counter() - t0, 1)
    policy.load_state_dict(best_state)
    out_ckpt = ckpt_dir / "P3a_H9_GRPO_19M.pt"
    torch.save({"config": asdict(sft_cfg), "state_dict": best_state}, out_ckpt)
    print(f"Selected best H9 GRPO epoch={best_ep} (joint={best_joint:.2f}), saved to {out_ckpt}", flush=True)

    # Full evaluation
    rr_mlp = ExecutionRerankerMLP.from_portable_dict(json.loads((ckpt_dir / "execution_reranker_h9.json").read_text(encoding="utf-8")))
    synth_r = {s: eval_grounded_synthetic(policy, r, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85) for s, r in val_synth_splits.items()}
    cs_sy = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
    cs_sp = eval_grounded_cross_schema(policy, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
    probes = eval_user_probes(policy, all_schemas, vg_cache, tok, device, tau=0.85)
    h9_dev = eval_spider_beam8_full(policy, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids, reranker=rr_mlp)
    h9_syn = eval_spider_beam8_full(policy, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids, reranker=rr_mlp)

    print(f"\n[P3a_H9_GRPO TRUE] Synth: iid={synth_r['val_iid']['overall_acc_pct']:.1f}% us={synth_r['val_unseen_schema']['overall_acc_pct']:.1f}% h3={synth_r['val_unseen_skeleton']['exec_acc_pct']:.1f}% para={synth_r['val_unseen_paraphrase']['overall_acc_pct']:.1f}% | xSy={cs_sy['refused_any_pct']:.1f}% xSp={cs_sp['refused_any_pct']:.1f}%", flush=True)
    print(f"[P3a_H9_GRPO TRUE] Spider Dev (n=583): Greedy={h9_dev['greedy_ex_pct']}% | B8={h9_dev['beam8_top1_ex_pct']}% | MBR+NE={h9_dev['mbr_ne_ex_pct']}% (p150={h9_dev['paired_150']['mbr_ne_ex_pct']}%) | RR={h9_dev['learned_reranker_ex_pct']}% | Orac4={h9_dev['oracle_beam4_ex_pct']}% | Orac8={h9_dev['oracle_beam8_ex_pct']}%", flush=True)
    print(f"[P3a_H9_GRPO TRUE] Spider-Syn (n=570): Greedy={h9_syn['greedy_ex_pct']}% | B8={h9_syn['beam8_top1_ex_pct']}% | MBR+NE={h9_syn['mbr_ne_ex_pct']}% (p150={h9_syn['paired_150']['mbr_ne_ex_pct']}%) | RR={h9_syn['learned_reranker_ex_pct']}% | Orac4={h9_syn['oracle_beam4_ex_pct']}% | Orac8={h9_syn['oracle_beam8_ex_pct']}%", flush=True)

    out_path = ROOT / "data/results/h9_expanded_reranker_results.json"
    res = json.loads(out_path.read_text(encoding="utf-8"))
    res["models"]["P3a_H9_GRPO_19M"] = {
        "checkpoint": str(out_ckpt),
        "params": count_parameters_breakdown(policy),
        "best_epoch": best_ep,
        "best_joint_sel": round(best_joint, 2),
        "rollout_stats": r_stats,
        "grpo_logs": grpo_logs,
        "train_seconds": rl_secs,
        "synthetic_v2_validation": synth_r,
        "cross_schema_abstain_tau085": {"unseen_synth_100": cs_sy, "spider_dev_100": cs_sp, "probes": probes},
        "spider_dev": h9_dev,
        "spider_syn": h9_syn,
    }
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {out_path}", flush=True)


if __name__ == "__main__":
    main()
