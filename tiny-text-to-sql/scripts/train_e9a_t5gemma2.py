"""
Phase 10 (`E9a`): Full-Text-Parameter SFT + Execution-Verified GRPO (`RLVR`) on `google/t5gemma-2-270m-270m`.

Architecture & Packaging:
  - Stock Hugging Face `T5Gemma2ForConditionalGeneration` (zero custom SDK, zero `trust_remote_code`).
  - Freezes the unused `417.61M` SigLIP `vision_tower` + `multi_modal_projector`; trains all `368.42M`
    active text encoder-decoder parameters in `bfloat16` on RTX 4090 with dynamic batch padding.
  - Stage 1 (`--stage sft`): 3 epochs over leak-free full-SQL Track B corpus (`data/e9a_t5gemma2/train.jsonl`),
    selecting best checkpoint strictly on `val_sel.jsonl` (`0%` dev/test peeking).
  - Stage 2 (`--stage grpo`): Execution-Verified GRPO (`RLVR`) using `G=4` candidate SQL queries graded
    against real Spider Train `.sqlite` databases (covering BOTH Tier-1 & Tier-2 SQL!) with K3 KL
    regularization and a balanced BIRD + abstention SFT anchor.

Saves standard HF checkpoints to `checkpoints/e9a_t5gemma2/{sft,grpo}` and logs to
`data/results/e9a_t5gemma2_train_results.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.eval_spider_exec import compare_spider_results, execute_spider_readonly, sql_requires_order
from scripts.run_pilot import load_jsonl, set_seed
from tiny_text_to_sql.benchmarks import extract_sql_from_llm


MODEL_ID = "google/t5gemma-2-270m-270m"


def freeze_vision_tower(model: torch.nn.Module) -> Tuple[int, int]:
    trainable = 0
    frozen = 0
    for name, p in model.named_parameters():
        if "vision" in name or "multi_modal" in name:
            p.requires_grad = False
            frozen += p.numel()
        else:
            p.requires_grad = True
            trainable += p.numel()
    return trainable, frozen


def pretokenize_rows(
    rows: Sequence[Dict[str, Any]],
    tok: Any,
    max_inp: int = 1408,
    max_tgt: int = 320,
) -> List[Tuple[List[int], List[int]]]:
    """Pre-tokenize prompts & targets once in RAM for blazing-fast dynamic-padded training."""
    eos = tok.eos_token_id
    out: List[Tuple[List[int], List[int]]] = []
    prompts = [r["prompt"] for r in rows]
    targets = [r["target"] for r in rows]
    # Fast batched Rust tokenization
    chunk = 2048
    for s in range(0, len(rows), chunk):
        enc = tok(
            prompts[s : s + chunk],
            truncation=True,
            max_length=max_inp,
            add_special_tokens=True,
        )["input_ids"]
        dec = tok(
            targets[s : s + chunk],
            truncation=True,
            max_length=max_tgt - 1,
            add_special_tokens=False,
        )["input_ids"]
        for x, y in zip(enc, dec):
            out.append((x, y + [eos]))
    return out


def collate_seq2seq(
    batch: Sequence[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_x = max(len(x) for x, _ in batch)
    max_y = max(len(y) for _, y in batch)
    B = len(batch)
    input_ids = torch.full((B, max_x), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_x), dtype=torch.long)
    labels = torch.full((B, max_y), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        attn_mask[i, : len(x)] = 1
        labels[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return input_ids.to(device, non_blocking=True), attn_mask.to(device, non_blocking=True), labels.to(device, non_blocking=True)


@torch.no_grad()
def eval_val_loss(
    model: torch.nn.Module,
    val_tok: Sequence[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    model.eval()
    tot = 0.0
    nb = 0
    for s in range(0, len(val_tok), batch_size):
        inp, msk, lbl = collate_seq2seq(val_tok[s : s + batch_size], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model(input_ids=inp, attention_mask=msk, labels=lbl).loss
        tot += float(loss.item())
        nb += 1
    return tot / max(1, nb)


def score_candidates_seq_logprob(
    model: torch.nn.Module,
    inp_ids: List[int],
    cand_tgt_ids: Sequence[List[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Differentiable mean per-token log-prob for G candidate target SQL sequences sharing one encoder input."""
    G = len(cand_tgt_ids)
    max_y = max(len(y) for y in cand_tgt_ids)
    x = torch.tensor(inp_ids, dtype=torch.long, device=device).unsqueeze(0).expand(G, -1)
    m = torch.ones_like(x)
    lbl = torch.full((G, max_y), -100, dtype=torch.long, device=device)
    for g, y in enumerate(cand_tgt_ids):
        lbl[g, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)

    out = model(input_ids=x, attention_mask=m, labels=lbl)
    logits = out.logits.float()  # (G, max_y, V)
    valid = lbl != -100
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lbl.reshape(-1), ignore_index=-100, reduction="none").view(G, max_y)
    tok_lp = -nll * valid.float()
    return tok_lp.sum(dim=-1) / valid.float().sum(dim=-1).clamp(min=1.0)


def run_sft(args: argparse.Namespace, device: torch.device) -> None:
    set_seed(args.seed)
    data_dir = ROOT / "data/e9a_t5gemma2"
    ckpt_dir = ROOT / "checkpoints/e9a_t5gemma2/sft"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "data/results/e9a_t5gemma2_train_results.json"

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val_sel.jsonl")
    print(f"Loaded E9a SFT data: train={len(train_rows)}, val_sel={len(val_rows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    t_pre = time.perf_counter()
    train_tok = pretokenize_rows(train_rows, tok, max_inp=args.max_inp, max_tgt=args.max_tgt)
    val_tok = pretokenize_rows(val_rows, tok, max_inp=args.max_inp, max_tgt=args.max_tgt)
    print(
        f"Pretokenized in {time.perf_counter()-t_pre:.1f}s | "
        f"mean_inp={sum(len(x) for x, _ in train_tok)/len(train_tok):.1f} "
        f"mean_tgt={sum(len(y) for _, y in train_tok)/len(train_tok):.1f}",
        flush=True,
    )

    # FP32 master weights + bf16 autocast eliminates bf16 optimizer rounding drift on Gemma 3 backbones
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True, use_kernels=False)
    trainable_n, frozen_n = freeze_vision_tower(model)
    # Keep unused 417M vision tower in bf16 on CPU (~840 MB RAM, 0 VRAM!)
    if hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model.encoder, "vision_tower"):
        model.model.encoder.vision_tower.to(dtype=torch.bfloat16, device="cpu")
    if hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model.encoder, "multi_modal_projector"):
        model.model.encoder.multi_modal_projector.to(dtype=torch.bfloat16, device="cpu")
    # Move only active text encoder-decoder to GPU in FP32 master precision
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(device)
    for name, buf in model.named_buffers():
        if "vision" not in name and "multi_modal" not in name:
            buf.data = buf.data.to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    print(f"Model ready: trainable={trainable_n/1e6:.2f}M (FP32 master + bf16 AMP) | frozen={frozen_n/1e6:.2f}M (vision on CPU)", flush=True)

    # Sort-bucketed mini-batches (with noise) reduce padding waste by ~2.5x!
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    bs = args.batch_size
    ga = args.grad_accum
    steps_per_ep = math.ceil(len(train_tok) / (bs * ga))
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)

    init_val = eval_val_loss(model, val_tok, tok.pad_token_id, device, batch_size=bs)
    print(f"[Init zero-shot] val_sel_loss={init_val:.4f}", flush=True)

    best_val = float("inf")
    best_ep = 0
    logs = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        # Length-bucketed shuffle for speed (blocks of 512 sorted by input length, then batches shuffled)
        indexed = list(range(len(train_tok)))
        random.shuffle(indexed)
        batches: List[List[int]] = []
        for c_start in range(0, len(indexed), 512):
            chunk = indexed[c_start : c_start + 512]
            chunk.sort(key=lambda idx: len(train_tok[idx][0]))
            for b_start in range(0, len(chunk), bs):
                batches.append(chunk[b_start : b_start + bs])
        random.shuffle(batches)

        ep_loss = 0.0
        n_b = 0
        opt.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()

        for bi, b_idxs in enumerate(batches):
            batch = [train_tok[i] for i in b_idxs]
            inp, msk, lbl = collate_seq2seq(batch, tok.pad_token_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(input_ids=inp, attention_mask=msk, labels=lbl).loss
            (loss / ga).backward()
            ep_loss += float(loss.item())
            n_b += 1

            if (bi + 1) % ga == 0 or (bi + 1) == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if (bi + 1) % 250 == 0:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                print(
                    f"  [SFT ep {ep}/{args.epochs}] batch {bi+1}/{len(batches)} | "
                    f"loss={ep_loss/n_b:.4f} | vram={vram_gb:.1f}GB ({time.perf_counter()-t_ep:.0f}s)",
                    flush=True,
                )

        val_loss = eval_val_loss(model, val_tok, tok.pad_token_id, device, batch_size=bs)
        ep_sec = time.perf_counter() - t_ep
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_ep = ep
            model.config.use_cache = True
            # Save compact bf16 state dict while keeping FP32 master weights intact in memory
            sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()}
            model.save_pretrained(str(ckpt_dir), state_dict=sd_bf16)
            del sd_bf16
            tok.save_pretrained(str(ckpt_dir))
            model.config.use_cache = False
        ep_log = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, n_b), 4),
            "val_sel_loss": round(val_loss, 4),
            "elapsed_sec": round(ep_sec, 1),
        }
        logs.append(ep_log)
        print(
            f"  [E9a SFT ep {ep}/{args.epochs}] train={ep_log['train_loss']:.4f} "
            f"val_sel={val_loss:.4f} ({ep_sec:.1f}s){' *BEST*' if improved else ''}",
            flush=True,
        )

    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"model_id": MODEL_ID}
    res["params_total"] = trainable_n + frozen_n
    res["params_trainable_text"] = trainable_n
    res["params_frozen_vision"] = frozen_n
    res["sft"] = {
        "train_rows": len(train_tok),
        "val_sel_rows": len(val_tok),
        "init_val_loss": round(init_val, 4),
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 4),
        "train_seconds": round(time.perf_counter() - t0, 1),
        "logs": logs,
        "checkpoint": str(ckpt_dir.relative_to(ROOT)),
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"SFT complete -> {ckpt_dir} (best_ep={best_ep}, best_val={best_val:.4f})", flush=True)


def run_grpo(args: argparse.Namespace, device: torch.device) -> None:
    set_seed(args.seed + 100)
    data_dir = ROOT / "data/e9a_t5gemma2"
    sft_dir = ROOT / "checkpoints/e9a_t5gemma2/sft"
    grpo_dir = ROOT / "checkpoints/e9a_t5gemma2/grpo"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "data/results/e9a_t5gemma2_train_results.json"
    spider_db_root = ROOT / "data/raw/spider/database"

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val_sel.jsonl")
    sp_rows = [r for r in train_rows if r.get("source") == "spider_train_full" and (spider_db_root / r["db_id"] / f"{r['db_id']}.sqlite").exists()]
    rng = random.Random(args.seed + 55)
    rng.shuffle(sp_rows)
    rollout_pool = sp_rows[: args.grpo_rollout_rows]

    # Balanced SFT anchor (BIRD Tier-2 + Gretel Tier-2 + Abstention + Paraphrase)
    anchor_pool = [r for r in train_rows if r.get("source") in ("bird_train_full", "bird_train_noev", "gretel_tier2", "balanced_abstain", "h6_paraphrase")]
    rng.shuffle(anchor_pool)
    anchor_rows = anchor_pool[:2400]

    tok = AutoTokenizer.from_pretrained(str(sft_dir))
    val_tok = pretokenize_rows(val_rows, tok, max_inp=args.max_inp, max_tgt=args.max_tgt)
    anc_tok = pretokenize_rows(anchor_rows, tok, max_inp=args.max_inp, max_tgt=args.max_tgt)

    ref_model = AutoModelForSeq2SeqLM.from_pretrained(str(sft_dir), dtype=torch.bfloat16, use_kernels=False).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    policy = AutoModelForSeq2SeqLM.from_pretrained(str(sft_dir), dtype=torch.float32, use_kernels=False)
    trainable_n, _ = freeze_vision_tower(policy)
    if hasattr(policy, "model") and hasattr(policy.model, "encoder") and hasattr(policy.model.encoder, "vision_tower"):
        policy.model.encoder.vision_tower.to(dtype=torch.bfloat16, device="cpu")
    if hasattr(policy, "model") and hasattr(policy.model, "encoder") and hasattr(policy.model.encoder, "multi_modal_projector"):
        policy.model.encoder.multi_modal_projector.to(dtype=torch.bfloat16, device="cpu")
    for name, p in policy.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(device)
    for name, buf in policy.named_buffers():
        if "vision" not in name and "multi_modal" not in name:
            buf.data = buf.data.to(device)
    if hasattr(ref_model, "model") and hasattr(ref_model.model, "encoder") and hasattr(ref_model.model.encoder, "vision_tower"):
        ref_model.model.encoder.vision_tower.to("cpu")
    if hasattr(ref_model, "model") and hasattr(ref_model.model, "encoder") and hasattr(ref_model.model.encoder, "multi_modal_projector"):
        ref_model.model.encoder.multi_modal_projector.to("cpu")
    policy.config.use_cache = False
    if hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()
    trainable_params = [p for p in policy.parameters() if p.requires_grad]

    # Collect Beam-4 SQLite-graded rollouts in batches!
    print(f"\n================ Stage 2 GRPO (RLVR): Collecting Beam-4 rollouts on {len(rollout_pool)} Spider Train DBs ================", flush=True)
    t_roll = time.perf_counter()
    policy.eval()
    policy.config.use_cache = True
    groups: List[Dict[str, Any]] = []
    tot_q = tot_top1 = tot_orac = 0
    gen_bs = 6
    eos = tok.eos_token_id

    for s in range(0, len(rollout_pool), gen_bs):
        chunk = rollout_pool[s : s + gen_bs]
        enc = tok([r["prompt"] for r in chunk], padding=True, truncation=True, max_length=args.max_inp, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outs = policy.generate(
                **enc,
                max_new_tokens=224,
                num_beams=4,
                num_return_sequences=4,
                do_sample=False,
                early_stopping=True,
            )
        decoded = tok.batch_decode(outs, skip_special_tokens=True)

        for ci, row in enumerate(chunk):
            cands_raw = decoded[ci * 4 : (ci + 1) * 4]
            db_p = spider_db_root / row["db_id"] / f"{row['db_id']}.sqlite"
            g_res = execute_spider_readonly(db_p, row["target"], timeout_ms=4000.0)
            if not g_res.ok or g_res.truncated:
                continue
            req_ord = sql_requires_order(row["target"])

            seen = set()
            cand_sqls: List[str] = []
            cand_ids: List[List[int]] = []
            rewards: List[float] = []
            for raw_txt in cands_raw:
                sql_c = extract_sql_from_llm(raw_txt) or raw_txt.strip()
                norm_k = " ".join(sql_c.lower().split())
                if not norm_k or norm_k in seen:
                    continue
                seen.add(norm_k)
                p_res = execute_spider_readonly(db_p, sql_c, timeout_ms=2500.0)
                if p_res.ok and not p_res.truncated:
                    ok_m, _ = compare_spider_results(g_res.rows, p_res.rows, require_order=req_ord)
                    if ok_m:
                        rew = 1.0
                    elif len(p_res.rows) > 0:
                        rew = 0.10
                    else:
                        rew = 0.02
                else:
                    rew = 0.0
                cand_sqls.append(sql_c)
                cand_ids.append(tok(sql_c, truncation=True, max_length=args.max_tgt - 1, add_special_tokens=False)["input_ids"] + [eos])
                rewards.append(rew)

            if len(cand_ids) < 2:
                continue
            tot_q += 1
            if rewards[0] >= 1.0:
                tot_top1 += 1
            if max(rewards) >= 1.0:
                tot_orac += 1
            if max(rewards) >= 1.0 and min(rewards) < 1.0:
                inp_single = tok(row["prompt"], truncation=True, max_length=args.max_inp, add_special_tokens=True)["input_ids"]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    old_lp = score_candidates_seq_logprob(policy, inp_single, cand_ids, tok.pad_token_id, device).cpu()
                    ref_lp = score_candidates_seq_logprob(ref_model, inp_single, cand_ids, tok.pad_token_id, device).cpu()
                groups.append({"inp": inp_single, "cands": cand_ids, "rewards": rewards, "old_lp": old_lp, "ref_lp": ref_lp})

        if (s + gen_bs) % 240 < gen_bs or (s + gen_bs) >= len(rollout_pool):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"  [GRPO rollouts] {min(s + gen_bs, len(rollout_pool))}/{len(rollout_pool)} | "
                f"top1={100*tot_top1/max(1,tot_q):.1f}% orac={100*tot_orac/max(1,tot_q):.1f}% "
                f"contrastive={len(groups)} ({time.perf_counter()-t_roll:.0f}s)",
                flush=True,
            )

    # Free ref_model from GPU after rollout scoring (old_lp and ref_lp are already cached on CPU!)
    del ref_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    r_stats = {
        "queries_graded": tot_q,
        "train_top1_ex_pct": round(100.0 * tot_top1 / max(1, tot_q), 2),
        "train_oracle_ex_pct": round(100.0 * tot_orac / max(1, tot_q), 2),
        "contrastive_groups": len(groups),
        "rollout_seconds": round(time.perf_counter() - t_roll, 1),
    }
    print(f"Rollouts done: {r_stats}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=args.grpo_lr, weight_decay=0.01)
    clip_eps = 0.20
    groups_per_step = 8
    anc_bs = 4
    anc_idxs = list(range(len(anc_tok)))
    anc_ptr = 0

    best_val = eval_val_loss(policy, val_tok, tok.pad_token_id, device, batch_size=8)
    print(f"  [Init SFT before GRPO] val_sel_loss={best_val:.4f}", flush=True)
    policy.config.use_cache = True
    sd_init = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in policy.state_dict().items()}
    policy.save_pretrained(str(grpo_dir), state_dict=sd_init)
    del sd_init
    tok.save_pretrained(str(grpo_dir))
    policy.config.use_cache = False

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
                cur_lp = score_candidates_seq_logprob(policy, grp["inp"], grp["cands"], tok.pad_token_id, device)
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
                abatch = [anc_tok[i] for i in anc_idxs[anc_ptr : anc_ptr + anc_bs]]
                anc_ptr += anc_bs
                inp, msk, lbl = collate_seq2seq(abatch, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    anc_loss = policy(input_ids=inp, attention_mask=msk, labels=lbl).loss
                (args.sft_anchor_weight * anc_loss).backward()
                anc_sum += float(anc_loss.item())
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                n_steps += 1
                acc = 0
                if device.type == "cuda" and n_steps % 20 == 0:
                    torch.cuda.empty_cache()

        v_loss = eval_val_loss(policy, val_tok, tok.pad_token_id, device, batch_size=8)
        ep_log = {
            "epoch": ep,
            "pg_loss": round(pg_sum / max(1, len(groups)), 4),
            "kl_k3": round(kl_sum / max(1, len(groups)), 4),
            "anc_loss": round(anc_sum / max(1, n_steps), 4),
            "val_sel_loss": round(v_loss, 4),
        }
        grpo_logs.append(ep_log)
        print(f"  [E9a GRPO ep {ep}/{args.grpo_epochs}] {ep_log}", flush=True)
        policy.config.use_cache = True
        sd_bf16 = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in policy.state_dict().items()}
        policy.save_pretrained(str(grpo_dir), state_dict=sd_bf16)
        del sd_bf16
        tok.save_pretrained(str(grpo_dir))
        policy.config.use_cache = False

    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"model_id": MODEL_ID}
    res["grpo"] = {
        "rollout_stats": r_stats,
        "grpo_seconds": round(time.perf_counter() - t0, 1),
        "logs": grpo_logs,
        "checkpoint": str(grpo_dir.relative_to(ROOT)),
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"GRPO complete -> {grpo_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="both", choices=("sft", "grpo", "both"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-inp", type=int, default=1408)
    parser.add_argument("--max-tgt", type=int, default=320)
    parser.add_argument("--grpo-rollout-rows", type=int, default=2400)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--sft-anchor-weight", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | PyTorch: {torch.__version__}", flush=True)
    if args.stage in ("sft", "both"):
        run_sft(args, device)
    if args.stage in ("grpo", "both"):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        run_grpo(args, device)


if __name__ == "__main__":
    main()
