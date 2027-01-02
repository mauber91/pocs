"""
Phase 11b (`E8a` + `E8c`): Upgrade the Flagship `21 MB` Browser Model (`P3a_H12_v12_KD_GRPO_19M`) at 0 MB Extra Size.

Combines three orthogonal, zero-byte upgrades onto the exact `18.88M` (`20.97 MB` INT8) architecture:
  1. `E8c` Zero-Byte Synonym-Paraphrase Augmentation: Adds all verified leak-free synonym rewrites from
     `data/e8c_synonyms/synonym_train_v12.jsonl` (Spider Train + BIRD Train + Gretel) + `rat_lex_drop_prob=0.20`
     so the encoder learns semantic schema linking even when table/column words are replaced by unseen synonyms.
  2. `E8a` Cross-Architecture Soft-Logit KD (`M4_UltraBERT_v12_150M_GRPO` -> `P3a_H12_v12_19M`):
     Because Pointer-IR shares an identical dynamic action space (`71` fixed + `@T*`/`@C*`/`@FK*`/`@Q*`)
     across encoder tokenizers (ModernBERT BPE vs ELECTRA WordPiece), we run frozen `M4_UltraBERT_v12` once
     in BF16 to cache top-8 sparse teacher distributions per decoding step, then train `P3a` with
     `0.50 * CE(gold) + 0.50 * T^2 * KL(student_full_log_softmax || teacher_top8)` (`T=2.0`).
  3. Stage 2 Execution-Verified SQLite GRPO (`RLVR`):
     Collects Beam-6 SQLite-graded rollouts over BOTH original Spider Train v1.2 AND `E8c` synonym-paraphrased
     Spider Train DBs + 900 Synthetic Train rows, with a balanced BIRD/Gretel/Abstention/H3/Synonym SFT anchor.

Strictly zero-leakage protocol (ZERO Spider Dev, Spider-Syn, BIRD Dev, or `test_sealed.jsonl` peeking).
Saves checkpoints to `checkpoints/h12/` and results to `data/results/h12_e8a_e8c_train_results.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
from scripts.train_h11_v12_models import _eval_loss, _load_ext_schemas
from tiny_text_to_sql import Schema, load_spider_tables
from tiny_text_to_sql.models.encoding import FIXED_IR_VOCAB, build_action_space, encode_example, expand_ir_tokens
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig, count_parameters_breakdown
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndex, DBValueIndexCache


def _precompute_aligned(
    rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    fixtures_map: Dict[str, Any],
    ext_cells: Dict[str, Dict[str, List[str]]],
    tok: HFWordPieceWrapper,
    max_seq_len: int = 512,
    max_dec_len: int = 96,
    value_dropout_prob: float = 0.0,
    seed: int = 42,
) -> Dict[int, Tuple[Dict[str, Any], Any, Any, List[int]]]:
    """Precompute `(row, enc, action_space, tgt_ids)` keyed by exact original row index for 1-to-1 cross-tokenizer KD."""
    rng = random.Random(seed)
    ext_vg_cache: Dict[str, DBValueIndex] = {}
    out: Dict[int, Tuple[Dict[str, Any], Any, Any, List[int]]] = {}

    for idx, r in enumerate(rows):
        did = r["db_id"]
        sc = all_schemas.get(did)
        if sc is None:
            continue
        q_toks = r["question_tokens"]
        ir_toks = r.get("pointer_ir_tokens") or r.get("ir_tokens")
        if not ir_toks:
            continue

        vg = None
        if value_dropout_prob <= 0.0 or rng.random() >= value_dropout_prob:
            if did in fixtures_map and fixtures_map[did]:
                db_idx = vg_cache.get_for_fixture(did, sc, fixtures_map[did][0])
                vg = db_idx.match_question(q_toks, sc)
            elif did in ext_cells:
                if did not in ext_vg_cache:
                    ext_vg_cache[did] = DBValueIndex.from_cell_dict(did, ext_cells[did], sc)
                vg = ext_vg_cache[did].match_question(q_toks, sc)
            else:
                db_idx = vg_cache.get_for_sqlite(did, sc)
                if db_idx is not None:
                    vg = db_idx.match_question(q_toks, sc)

        try:
            enc = encode_example(q_toks, sc, tok, max_seq_len=max_seq_len, value_grounding=vg)
            sp = build_action_space(sc, len(q_toks), ir_vocab_size=len(FIXED_IR_VOCAB))
            tgt = [sp.tok_to_id[t] for t in expand_ir_tokens(ir_toks)]
            if len(tgt) > max_dec_len or len(tgt) < 2:
                continue
        except Exception:  # noqa: BLE001
            continue
        out[idx] = (r, enc, sp, tgt)
    return out


@torch.no_grad()
def extract_teacher_topk(
    teacher: PointerIRModel,
    items: Sequence[Tuple[int, Tuple[Dict[str, Any], Any, Any, List[int]]]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 24,
    top_k: int = 8,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Run frozen `UltraBERT_v12` teacher once in BF16 and cache compact `(top_ids: uint16, top_logits: float16)`."""
    teacher.eval()
    cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.perf_counter()
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        uids = [u for u, _ in chunk]
        batch_tuples = [it for _, it in chunk]
        inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(batch_tuples, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits_list = teacher.forward_batch_logits(inp_t, rel_t, mask_t, encs, sps, tgts)
        for uid, lg in zip(uids, logits_list):
            k = min(top_k, lg.size(-1))
            vals, idxs = torch.topk(lg.float(), k=k, dim=-1)
            cache[uid] = (idxs.cpu().numpy().astype(np.uint16), vals.cpu().numpy().astype(np.float16))
        if (s + batch_size) % 6000 < batch_size or (s + batch_size) >= len(items):
            print(
                f"  [E8a teacher cache] {min(s + batch_size, len(items))}/{len(items)} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    return cache


def compute_kd_batch_loss(
    student: PointerIRModel,
    batch_uids: Sequence[int],
    batch_tuples: Sequence[Tuple[Dict[str, Any], Any, Any, List[int]]],
    teacher_cache: Dict[int, Tuple[np.ndarray, np.ndarray]],
    pad_id: int,
    device: torch.device,
    kd_alpha: float = 0.50,
    kd_temp: float = 2.0,
    label_smoothing: float = 0.03,
    rat_lex_drop_prob: float = 0.20,
) -> Tuple[torch.Tensor, float, float]:
    inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(batch_tuples, pad_id, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        s_logits_list = student.forward_batch_logits(
            inp_t, rel_t, mask_t, encs, sps, tgts, rat_lex_drop_prob=rat_lex_drop_prob
        )

    ce_losses: List[torch.Tensor] = []
    kl_losses: List[torch.Tensor] = []
    inv_t = 1.0 / kd_temp
    t_sq = kd_temp * kd_temp

    for uid, s_lg, tgt in zip(batch_uids, s_logits_list, tgts):
        lg_f = s_lg.float()
        t_y = torch.tensor(tgt[1:], dtype=torch.long, device=device)
        ce_losses.append(F.cross_entropy(lg_f, t_y, label_smoothing=label_smoothing))

        tc = teacher_cache.get(uid)
        if tc is not None and kd_alpha > 0.0:
            t_ids_np, t_vals_np = tc
            if t_ids_np.shape[0] == lg_f.size(0) and int(t_ids_np.max()) < lg_f.size(-1):
                t_ids = torch.from_numpy(t_ids_np.astype(np.int64)).to(device)
                t_vals = torch.from_numpy(t_vals_np.astype(np.float32)).to(device)
                p_t = F.softmax(t_vals * inv_t, dim=-1)
                s_logp_full = F.log_softmax(lg_f * inv_t, dim=-1)
                s_logp_top = s_logp_full.gather(-1, t_ids)
                kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - s_logp_top)).sum(dim=-1).mean() * t_sq
                kl_losses.append(kl)

    ce_mean = torch.stack(ce_losses).mean()
    if kl_losses and kd_alpha > 0.0:
        kl_mean = torch.stack(kl_losses).mean()
        total = (1.0 - kd_alpha) * ce_mean + kd_alpha * kl_mean
        return total, float(ce_mean.item()), float(kl_mean.item())
    return ce_mean, float(ce_mean.item()), 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="both", choices=("kd", "grpo", "both"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--kd-alpha", type=float, default=0.35)
    parser.add_argument("--kd-temp", type=float, default=1.5)
    parser.add_argument("--rat-lex-drop", type=float, default=0.15)
    parser.add_argument("--lr-enc", type=float, default=2.5e-5)
    parser.add_argument("--lr-other", type=float, default=1.2e-4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--sft-anchor-weight", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}", flush=True)

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_db_root = spider_raw_dir / "database"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    h7_dir = ROOT / "data/h7_upgrade"
    h11_dir = ROOT / "data/h11_v12_corpus"
    e8c_dir = ROOT / "data/e8c_synonyms"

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
    seen_sp_q = {(r["db_id"], r["question"].strip().lower()) for r in spider_train_t1}
    spider_train_v12 = spider_train_t1 + [
        r for r in spider_train_v12_raw if (r["db_id"], r["question"].strip().lower()) not in seen_sp_q
    ]
    para_train = load_jsonl(h7_dir / "paraphrases_v1_1.jsonl")
    comp_h3_train = load_jsonl(h7_dir / "compositional_h3_train.jsonl")
    bal_abs_train = load_jsonl(h7_dir / "balanced_abstain_train.jsonl")
    ext_train_v12_all = load_jsonl(h11_dir / "external_train_v12.jsonl")
    e8c_syn_all = load_jsonl(e8c_dir / "synonym_train_v12.jsonl")

    # Hold out same 250 Gretel v1.2 disjoint DBs for clean selection (never peeking at Spider/Syn/BIRD Dev!)
    gretel_v12_only = [r for r in ext_train_v12_all if r.get("source") == "gretel_v12" and r.get("uses_v12")]
    rng_split = random.Random(args.seed + 77)
    rng_split.shuffle(gretel_v12_only)
    val_v12_rows = gretel_v12_only[:250]
    val_v12_dbs = {r["db_id"] for r in val_v12_rows}
    ext_train_v12 = [r for r in ext_train_v12_all if r["db_id"] not in val_v12_dbs]
    e8c_syn_train = [r for r in e8c_syn_all if r["db_id"] not in val_v12_dbs]

    spider_v12_boost = [r for r in spider_train_v12 if r.get("uses_v12")]
    bird_v12_boost = [r for r in ext_train_v12 if str(r.get("source", "")).startswith("bird_train_v12") and r.get("uses_v12")]
    e8c_spider_syn = [r for r in e8c_syn_train if r.get("source") == "spider_syn_aug"]

    # Balanced corpus: H11 v1.2 + E8c synonym paraphrases (upweighting Spider-Syn & BIRD-Syn!)
    full_train = (
        synth_train
        + spider_train_v12
        + spider_v12_boost
        + para_train
        + comp_h3_train
        + bal_abs_train
        + ext_train_v12
        + bird_v12_boost
        + e8c_syn_train
        + e8c_spider_syn  # 2x weight on Spider synonym rewrites!
    )
    print(
        f"Loaded H12 (E8a+E8c) corpus: total_train={len(full_train)} "
        f"(H11_base={len(full_train) - len(e8c_syn_train) - len(e8c_spider_syn)}, "
        f"E8c_syn={len(e8c_syn_train)} +{len(e8c_spider_syn)} spider_syn_boost)",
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
    # Selection strictly on disjoint Synthetic unseen schema + unseen paraphrase + cross-synth + Gretel v1.2 holdout
    sel_rows = (
        list(val_synth_splits["val_unseen_schema"])
        + list(val_synth_splits["val_unseen_paraphrase"])
        + list(val_cross_synth)
        + list(val_v12_rows)
    )

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)

    ckpt_dir = ROOT / "checkpoints/h12"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    kd_ckpt_path = ckpt_dir / "P3a_H12_v12_KD_19M.pt"
    grpo_ckpt_path = ckpt_dir / "P3a_H12_v12_KD_GRPO_19M.pt"
    out_path = ROOT / "data/results/h12_e8a_e8c_train_results.json"
    results: Dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"phase": "Phase 11b (E8a UltraBERT->P3a KD + E8c Synonyms)", "seed": args.seed, "models": {}}
    )

    student_warm_path = ROOT / "checkpoints/h11/P3a_H11_v12_19M_GRPO.pt"
    teacher_path = ROOT / "checkpoints/h11/M4_UltraBERT_v12_150M_GRPO.pt"

    student_saved = torch.load(student_warm_path, map_location="cpu", weights_only=False)
    s_cfg = PointerIRModelConfig(**student_saved["config"])
    tok_s = HFWordPieceWrapper(s_cfg.pretrained_name)

    # ---------------------- STAGE 1: E8a TEACHER CACHE + SOFT-LOGIT KD ----------------------
    if args.stage in ("kd", "both"):
        set_seed(args.seed)
        print("\n================ Stage 1a: Caching M4_UltraBERT_v12 Teacher Top-8 Logits (E8a) ================", flush=True)
        t_saved = torch.load(teacher_path, map_location="cpu", weights_only=False)
        t_cfg = PointerIRModelConfig(**t_saved["config"])
        tok_t = HFWordPieceWrapper(t_cfg.pretrained_name)

        t_aligned = _precompute_aligned(
            full_train, all_schemas, vg_cache, fixtures_map, ext_cells, tok_t,
            max_seq_len=t_cfg.max_seq_len, max_dec_len=t_cfg.max_dec_len, value_dropout_prob=0.0, seed=args.seed,
        )
        s_aligned = _precompute_aligned(
            full_train, all_schemas, vg_cache, fixtures_map, ext_cells, tok_s,
            max_seq_len=s_cfg.max_seq_len, max_dec_len=s_cfg.max_dec_len, value_dropout_prob=0.10, seed=args.seed,
        )
        common_uids = sorted(
            u for u in s_aligned.keys()
            if (u in t_aligned and len(t_aligned[u][2].id_to_tok) == len(s_aligned[u][2].id_to_tok) and t_aligned[u][3] == s_aligned[u][3])
        )
        print(f"  Aligned rows: student={len(s_aligned)}, teacher={len(t_aligned)}, exact_shared_action_space={len(common_uids)}", flush=True)

        teacher = PointerIRModel(t_cfg).to(device)
        teacher.load_state_dict(t_saved["state_dict"])
        teacher.eval()
        t_items = [(u, t_aligned[u]) for u in common_uids]
        teacher_cache = extract_teacher_topk(teacher, t_items, tok_t.pad_token_id, device, batch_size=24, top_k=8)

        del teacher, t_saved, t_aligned, t_items, tok_t
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("\n================ Stage 1b: Soft-Logit KD + E8c Synonyms (P3a_H12_v12_KD_19M) ================", flush=True)
        student = PointerIRModel(s_cfg).to(device)
        student.load_state_dict(student_saved["state_dict"])
        p_info = count_parameters_breakdown(student)

        sel_data, _ = precompute_h9_dataset(
            sel_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok_s,
            max_seq_len=s_cfg.max_seq_len, value_dropout_prob=0.0, seed=args.seed + 1,
        )
        sel_data = [x for x in sel_data if len(x[3]) <= s_cfg.max_dec_len]

        train_uids = sorted(s_aligned.keys())
        enc_params = [p for n, p in student.named_parameters() if n.startswith("encoder.backbone.")]
        other_params = [p for n, p in student.named_parameters() if not n.startswith("encoder.backbone.")]
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": args.lr_enc}, {"params": other_params, "lr": args.lr_other}],
            weight_decay=0.01,
        )
        steps_per_ep = max(1, (len(train_uids) + args.batch_size - 1) // args.batch_size)
        total_steps = steps_per_ep * args.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[args.lr_enc, args.lr_other], total_steps=total_steps, pct_start=0.08, anneal_strategy="cos"
        )

        init_sel = _eval_loss(student, sel_data, tok_s.pad_token_id, device, batch_size=32)
        init_us = eval_grounded_synthetic(student, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["overall_acc_pct"]
        init_pr = eval_grounded_synthetic(student, val_synth_splits["val_unseen_paraphrase"], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["overall_acc_pct"]
        init_xs = eval_grounded_cross_schema(student, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["refused_any_pct"]
        print(
            f"  [Init P3a_H11_v12 before H12 KD] sel_loss={init_sel:.4f} | "
            f"unseen={init_us:.2f}% para={init_pr:.2f}% xSynth={init_xs:.1f}%",
            flush=True,
        )

        # Select best trained KD epoch (1..epochs) by actual SQLite execution accuracy + refusal safety
        best_joint = -1.0
        best_sel = float("inf")
        best_ep = 1
        best_state = None

        kd_logs = []
        t0 = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            student.train()
            random.shuffle(train_uids)
            tot_l = ce_l = kl_l = 0.0
            nb = 0
            t_ep = time.perf_counter()
            for start in range(0, len(train_uids), args.batch_size):
                b_uids = train_uids[start : start + args.batch_size]
                b_tups = [s_aligned[u] for u in b_uids]
                opt.zero_grad(set_to_none=True)
                loss, ce_v, kl_v = compute_kd_batch_loss(
                    student, b_uids, b_tups, teacher_cache, tok_s.pad_token_id, device,
                    kd_alpha=args.kd_alpha, kd_temp=args.kd_temp, rat_lex_drop_prob=args.rat_lex_drop,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                tot_l += float(loss.item())
                ce_l += ce_v
                kl_l += kl_v
                nb += 1

            student.eval()
            sel_loss = _eval_loss(student, sel_data, tok_s.pad_token_id, device, batch_size=32)
            ep_us = eval_grounded_synthetic(student, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["overall_acc_pct"]
            ep_pr = eval_grounded_synthetic(student, val_synth_splits["val_unseen_paraphrase"], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["overall_acc_pct"]
            ep_xs = eval_grounded_cross_schema(student, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)["refused_any_pct"]
            joint = 0.45 * ep_us + 0.45 * ep_pr + 0.10 * ep_xs
            improved = joint > best_joint
            if improved:
                best_joint = joint
                best_sel = sel_loss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            ep_log = {
                "epoch": ep,
                "total_loss": round(tot_l / max(1, nb), 4),
                "ce_loss": round(ce_l / max(1, nb), 4),
                "kl_loss": round(kl_l / max(1, nb), 4),
                "sel_loss": round(sel_loss, 4),
                "val_unseen_schema_pct": round(ep_us, 2),
                "val_unseen_paraphrase_pct": round(ep_pr, 2),
                "val_xsynth_pct": round(ep_xs, 1),
                "joint_score": round(joint, 2),
                "elapsed_sec": round(time.perf_counter() - t_ep, 1),
            }
            kd_logs.append(ep_log)
            print(
                f"  [P3a_H12 KD ep {ep}/{args.epochs}] tot={ep_log['total_loss']:.4f} "
                f"ce={ep_log['ce_loss']:.4f} kl={ep_log['kl_loss']:.4f} | "
                f"unseen={ep_us:.2f}% para={ep_pr:.2f}% xSy={ep_xs:.1f}% joint={joint:.2f} "
                f"({ep_log['elapsed_sec']}s){' *BEST*' if improved else ''}",
                flush=True,
            )

        kd_secs = time.perf_counter() - t0
        student.load_state_dict(best_state)
        student.eval()
        val_res = {
            s: eval_grounded_synthetic(student, val_synth_splits[s], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
            for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
        }
        x_sy = eval_grounded_cross_schema(student, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
        x_sp = eval_grounded_cross_schema(student, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
        probes = eval_user_probes(student, all_schemas, vg_cache, tok_s, device, tau=0.50)

        torch.save(
            {
                "config": asdict(s_cfg),
                "state_dict": best_state,
                "best_epoch": best_ep,
                "best_sel_loss": best_sel,
                "train_seconds": round(kd_secs, 1),
                "kd_logs": kd_logs,
                "params": p_info,
            },
            kd_ckpt_path,
        )
        results["models"]["P3a_H12_v12_KD_19M"] = {
            "params": p_info,
            "teacher": "M4_UltraBERT_v12_150M_GRPO",
            "teacher_aligned_rows": len(common_uids),
            "kd_alpha": args.kd_alpha,
            "kd_temp": args.kd_temp,
            "rat_lex_drop": args.rat_lex_drop,
            "best_epoch": best_ep,
            "best_sel_loss": round(best_sel, 4),
            "train_seconds": round(kd_secs, 1),
            "kd_logs": kd_logs,
            "val_synth_tau050": val_res,
            "cross_schema_synth_tau050": x_sy,
            "cross_schema_spider_tau050": x_sp,
            "user_probes": probes,
            "checkpoint": str(kd_ckpt_path.relative_to(ROOT)),
        }
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [P3a_H12_KD DONE] iid={val_res['val_iid']['overall_acc_pct']}% "
            f"unseen={val_res['val_unseen_schema']['overall_acc_pct']}% "
            f"H3={val_res['val_unseen_skeleton']['overall_acc_pct']}% "
            f"para={val_res['val_unseen_paraphrase']['overall_acc_pct']}% "
            f"xSy={x_sy['refused_any_pct']}% xSp={x_sp['refused_any_pct']}%",
            flush=True,
        )

        del student, teacher_cache, s_aligned, sel_data, best_state, opt, sched
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------- STAGE 2: EXECUTION-VERIFIED SQLITE GRPO ----------------------
    if args.stage in ("grpo", "both"):
        set_seed(args.seed + 300)
        print("\n================ Stage 2 Execution-Verified GRPO (Orig + Synonym Spider Train) ================", flush=True)
        saved_kd = torch.load(kd_ckpt_path, map_location=device, weights_only=False)
        kd_cfg = PointerIRModelConfig(**saved_kd["config"])

        ref_model = PointerIRModel(kd_cfg).to(device)
        ref_model.load_state_dict(saved_kd["state_dict"])
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

        policy = PointerIRModel(kd_cfg).to(device)
        policy.load_state_dict(saved_kd["state_dict"])
        p_info = count_parameters_breakdown(policy)

        # Balanced SFT anchor including E8c synonyms + BIRD v1.2 + abstention + H3!
        rng_anc = random.Random(args.seed + 19)
        para_s = list(para_train)
        rng_anc.shuffle(para_s)
        synth_s = list(synth_train)
        rng_anc.shuffle(synth_s)
        e8c_s = list(e8c_syn_train)
        rng_anc.shuffle(e8c_s)
        v12_s = list(spider_v12_boost) + list(bird_v12_boost)
        rng_anc.shuffle(v12_s)
        anchor_rows = (
            list(comp_h3_train)
            + list(bal_abs_train)
            + synth_s[:900]
            + para_s[:1000]
            + v12_s[:1200]
            + e8c_s[:1600]
        )
        anchor_data, _ = precompute_h9_dataset(
            anchor_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok_s,
            max_seq_len=kd_cfg.max_seq_len, value_dropout_prob=0.10, seed=args.seed + 19,
        )
        anchor_data = [x for x in anchor_data if len(x[3]) <= kd_cfg.max_dec_len]

        # Rollout pool: Spider Train v1.2 + 2,500 E8c Spider synonym rewrites + 900 Synth Train!
        rng_roll = random.Random(args.seed + 29)
        e8c_sp_roll = list(e8c_spider_syn)
        rng_roll.shuffle(e8c_sp_roll)
        roll_spider_all = list(spider_train_v12) + e8c_sp_roll[:2500]
        print(
            f"  [P3a_H12 GRPO] Collecting Beam-{args.beam_size} SQLite-graded rollouts on "
            f"{len(spider_train_v12)} orig + {min(2500, len(e8c_sp_roll))} synonym Spider Train + 900 Synth rows ...",
            flush=True,
        )
        groups, r_stats = collect_grpo_rollouts(
            policy, ref_model, roll_spider_all, synth_train,
            all_schemas, fixtures_map, spider_db_root, vg_cache, spider_cache, tok_s, device,
            beam_size=args.beam_size, max_synth_rows=900, seed=args.seed + 301,
        )
        groups = [g for g in groups if all(len(seq) <= kd_cfg.max_dec_len for seq in g["cand_seqs"])]
        print(f"  [P3a_H12 GRPO] Rollouts done: {r_stats} (usable_groups={len(groups)})", flush=True)

        enc_params = [p for n, p in policy.named_parameters() if n.startswith("encoder.backbone.")]
        other_params = [p for n, p in policy.named_parameters() if not n.startswith("encoder.backbone.")]
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": 8e-6}, {"params": other_params, "lr": 3e-5}],
            weight_decay=0.01,
        )

        clip_eps = 0.20
        groups_per_step = 16
        anc_bs = 16
        anc_idxs = list(range(len(anchor_data)))
        anc_ptr = 0
        grpo_logs = []
        t0 = time.perf_counter()

        for ep in range(1, args.grpo_epochs + 1):
            policy.train()
            random.shuffle(groups)
            random.shuffle(anc_idxs)
            pg_sum = kl_sum = anc_sum = n_steps = acc = 0
            opt.zero_grad(set_to_none=True)

            for gi, grp in enumerate(groups):
                rew = torch.tensor(grp["rewards"], dtype=torch.float32, device=device)
                adv = (rew - rew.mean()) / (rew.std() + 1e-6)
                old_lp = grp["old_lp"].to(device)
                ref_lp = grp["ref_lp"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    cur_lp, _ = _score_group_candidates(policy, grp["enc"], grp["sp"], grp["cand_seqs"], tok_s.pad_token_id, device)
                cur_lp = cur_lp.float()
                ratio = torch.exp(torch.clamp(cur_lp - old_lp, -4.0, 4.0))
                pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
                log_r = torch.clamp(ref_lp - cur_lp, -4.0, 4.0)
                kl_k3 = (torch.exp(log_r) - log_r - 1.0).mean()
                ((pg_loss + args.kl_beta * kl_k3) / groups_per_step).backward()
                pg_sum += float(pg_loss.item())
                kl_sum += float(kl_k3.item())
                acc += 1

                if acc == groups_per_step or gi == len(groups) - 1:
                    if anc_ptr + anc_bs > len(anc_idxs):
                        random.shuffle(anc_idxs)
                        anc_ptr = 0
                    abatch = [anchor_data[i] for i in anc_idxs[anc_ptr : anc_ptr + anc_bs]]
                    anc_ptr += anc_bs
                    inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(abatch, tok_s.pad_token_id, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        anc_loss = policy.forward_batch_loss(
                            inp_t, rel_t, mask_t, encs, sps, tgts, label_smoothing=0.03, rat_lex_drop_prob=0.15
                        )
                    (args.sft_anchor_weight * anc_loss).backward()
                    anc_sum += float(anc_loss.item())
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    n_steps += 1
                    acc = 0

            ep_log = {
                "epoch": ep,
                "pg_loss": round(pg_sum / max(1, len(groups)), 4),
                "kl_k3": round(kl_sum / max(1, len(groups)), 4),
                "anc_loss": round(anc_sum / max(1, n_steps), 4),
            }
            grpo_logs.append(ep_log)
            print(f"  [P3a_H12 GRPO ep {ep}/{args.grpo_epochs}] {ep_log}", flush=True)

        grpo_secs = time.perf_counter() - t0
        policy.eval()
        val_res = {
            s: eval_grounded_synthetic(policy, val_synth_splits[s], all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
            for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
        }
        x_sy = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
        x_sp = eval_grounded_cross_schema(policy, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok_s, device, tau=0.50)
        probes = eval_user_probes(policy, all_schemas, vg_cache, tok_s, device, tau=0.50)

        torch.save(
            {
                "config": asdict(kd_cfg),
                "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                "rollout_stats": r_stats,
                "grpo_logs": grpo_logs,
                "grpo_seconds": round(grpo_secs, 1),
                "params": p_info,
            },
            grpo_ckpt_path,
        )
        results["models"]["P3a_H12_v12_KD_GRPO_19M"] = {
            "params": p_info,
            "rollout_stats": r_stats,
            "grpo_logs": grpo_logs,
            "grpo_seconds": round(grpo_secs, 1),
            "val_synth_tau050": val_res,
            "cross_schema_synth_tau050": x_sy,
            "cross_schema_spider_tau050": x_sp,
            "user_probes": probes,
            "checkpoint": str(grpo_ckpt_path.relative_to(ROOT)),
        }
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [P3a_H12_GRPO DONE] iid={val_res['val_iid']['overall_acc_pct']}% "
            f"unseen={val_res['val_unseen_schema']['overall_acc_pct']}% "
            f"H3={val_res['val_unseen_skeleton']['overall_acc_pct']}% "
            f"para={val_res['val_unseen_paraphrase']['overall_acc_pct']}% "
            f"xSy={x_sy['refused_any_pct']}% xSp={x_sp['refused_any_pct']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
