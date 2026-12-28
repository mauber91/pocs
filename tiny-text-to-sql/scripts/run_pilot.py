"""
Phase 2 Neural Pilot (~17M-30M) on RTX 4090:
  - P1: EncDec-30M-DirectSQL    (from-scratch ~30M factorized Enc-Dec -> direct SQLite SQL)
  - P2: EncDec-30M-PointerIR    (from-scratch ~30M factorized Enc-Dec + RAT -> Pointer-IR)
  - P3a: Hybrid-17M-ELECTRA     (pretrained ELECTRA-small 13.5M + RAT + Pointer-IR decoder)
  - P3b: Hybrid-30M-MiniLM      (pretrained MiniLM-L6 22.7M + RAT + Pointer-IR decoder)

Evaluates all 4 models on Synthetic v2 (all 4 non-sealed validation splits with 3-fixture SQLite
execution grading) and on Spider dev (583) + Spider-Syn dev (570) Tier-1 slices.
NEVER opens or evaluates `test_sealed.jsonl`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import re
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

from tiny_text_to_sql import (
    AbstainIR,
    AbstainReason,
    Column,
    ColumnType,
    CompileError,
    DatabaseFixture,
    ForeignKey,
    PointerIRGrammarMask,
    Schema,
    Table,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
    validate_readonly_sql_policy,
)
from tiny_text_to_sql.models.direct_sql_model import DirectSQLModel, DirectSQLModelConfig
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
from tiny_text_to_sql.models.tokenization import CustomBPETokenizer, HFWordPieceWrapper


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _schema_from_dict(d: Dict[str, Any]) -> Schema:
    tables = tuple(
        Table(
            name=t["name"],
            columns=tuple(
                Column(
                    name=c["name"],
                    col_type=ColumnType(c["col_type"]),
                    primary_key=c["primary_key"],
                    nullable=c["nullable"],
                )
                for c in t["columns"]
            ),
        )
        for t in d["tables"]
    )
    fks = tuple(
        ForeignKey(fk["from_table"], fk["from_column"], fk["to_table"], fk["to_column"])
        for fk in d["foreign_keys"]
    )
    return Schema(db_id=d["db_id"], tables=tables, foreign_keys=fks)


def _fixtures_from_list(raw_list: List[Dict[str, Any]]) -> List[DatabaseFixture]:
    return [
        DatabaseFixture(
            fixture_id=item["fixture_id"],
            rows_by_table={k: [tuple(r) for r in rows] for k, rows in item["rows_by_table"].items()},
        )
        for item in raw_list
    ]


def _inline_sql_params(sql: str, params: Sequence[Any]) -> str:
    """Create a concrete SQLite string for P1 Direct-SQL training/grading by substituting ? params."""
    out = sql
    for p in params:
        if isinstance(p, str):
            lit = "'" + p.replace("'", "''") + "'"
        else:
            lit = str(p)
        out = out.replace("?", lit, 1)
    return " ".join(out.split())


def _normalize_sql_for_em(sql: str) -> str:
    s = sql.strip().rstrip(";").lower()
    s = s.replace('"', "")
    s = re.sub(r"\s+", " ", s)
    return s


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").strip().splitlines() if ln]


def build_training_corpus(
    synth_dir: Path,
    spider_slice_dir: Path,
    synth_schemas: Dict[str, Schema],
    spider_schemas: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Schema]]:
    """Combine Synthetic v2 train + Spider train Tier-1 (strictly verified disjoint from dev DBs)."""
    all_schemas: Dict[str, Schema] = dict(synth_schemas)
    for db_id, rec in spider_schemas.items():
        if rec.schema is not None and db_id not in all_schemas:
            all_schemas[db_id] = rec.schema

    train_rows: List[Dict[str, Any]] = []
    for row in load_jsonl(synth_dir / "train.jsonl"):
        row = dict(row)
        row["source"] = "synth_v2"
        if row["abstained"]:
            row["direct_sql_target"] = f"<{row['abstain_reason']}>"
        else:
            row["direct_sql_target"] = _inline_sql_params(row["gold_sql"], row["gold_params"])
        train_rows.append(row)

    sp_train_path = spider_slice_dir / "spider_train_tier1.jsonl"
    sp_dev_path = spider_slice_dir / "spider_dev_tier1.jsonl"
    if sp_train_path.exists():
        dev_dbs = {r["db_id"] for r in load_jsonl(sp_dev_path)} if sp_dev_path.exists() else set()
        sp_rows = load_jsonl(sp_train_path)
        train_dbs = {r["db_id"] for r in sp_rows}
        overlap = train_dbs & dev_dbs
        if overlap:
            raise RuntimeError(f"Schema leakage detected between Spider train and dev: {overlap}")
        for row in sp_rows:
            row = dict(row)
            row["source"] = "spider_train"
            row["abstained"] = False
            row["abstain_reason"] = None
            row["direct_sql_target"] = _inline_sql_params(row["compiled_sql"], row["compiled_params"])
            train_rows.append(row)

    return train_rows, all_schemas


def precompute_pointer_dataset(
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    tokenizer,
    max_seq_len: int = 384,
) -> List[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]]:
    items = []
    for row in rows:
        schema = schemas[row["db_id"]]
        q_toks = row["question_tokens"]
        enc = encode_example(q_toks, schema, tokenizer, max_seq_len=max_seq_len)
        space = build_action_space(schema, len(q_toks))
        expanded = expand_ir_tokens(row["pointer_ir_tokens"])
        act_ids = [space.tok_to_id[t] for t in expanded]
        items.append((row, enc, space, act_ids))
    return items


def collate_pointer_batch(
    batch: Sequence[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]],
    pad_id: int,
    device: torch.device,
):
    B = len(batch)
    max_s = max(len(x[1].input_ids) for x in batch)
    input_ids = torch.full((B, max_s), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_s), dtype=torch.long, device=device)
    rel_ids = torch.zeros((B, max_s, max_s), dtype=torch.long, device=device)

    enc_list: List[EncodedInput] = []
    spaces: List[ActionSpace] = []
    targets: List[List[int]] = []

    for b, (_row, enc, space, act_ids) in enumerate(batch):
        S = len(enc.input_ids)
        input_ids[b, :S] = torch.tensor(enc.input_ids, dtype=torch.long, device=device)
        attn_mask[b, :S] = 1
        rel_ids[b, :S, :S] = torch.tensor(enc.rel_matrix, dtype=torch.long, device=device)
        enc_list.append(enc)
        spaces.append(space)
        targets.append(act_ids)

    return input_ids, rel_ids, attn_mask, enc_list, spaces, targets


def eval_pointer_on_synthetic(
    model: PointerIRModel,
    split_rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    tokenizer,
    device: torch.device,
) -> Dict[str, Any]:
    total = len(split_rows)
    exec_total = exec_correct = abstain_total = abstain_correct = 0
    false_abstain = false_confident = mask_valid = compile_ok = ir_exact = 0
    lat_ms: List[float] = []

    for row in split_rows:
        schema = schemas[row["db_id"]]
        q_toks = row["question_tokens"]
        enc = encode_example(q_toks, schema, tokenizer, max_seq_len=model.cfg.max_seq_len)

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_toks = model.decode_constrained(enc, schema, len(q_toks), device=device, type_constrained=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        mask = PointerIRGrammarMask(schema, len(q_toks), type_constrained=True)
        if mask.validate_sequence(pred_toks):
            mask_valid += 1

        gold_expanded = expand_ir_tokens(row["pointer_ir_tokens"])
        if pred_toks == gold_expanded:
            ir_exact += 1

        try:
            prog = parse_ir(pred_toks)
            compiled = compile_ir(prog, schema, q_toks)
            compile_ok += 1
        except Exception:  # noqa: BLE001
            if row["abstained"]:
                abstain_total += 1
            else:
                exec_total += 1
            continue

        if row["abstained"]:
            abstain_total += 1
            if compiled.abstained:
                abstain_correct += 1
            else:
                false_confident += 1
        else:
            exec_total += 1
            if compiled.abstained:
                false_abstain += 1
                continue
            assert compiled.sql is not None
            grade = grade_query_suite(
                schema=schema,
                fixtures=fixtures_map[row["db_id"]],
                gold_sql=row["gold_sql"],
                pred_sql=compiled.sql,
                gold_params=row["gold_params"],
                pred_params=compiled.params,
                require_order=row["requires_order"],
            )
            if grade.passed:
                exec_correct += 1

    lat_sorted = sorted(lat_ms)
    overall = exec_correct + abstain_correct
    return {
        "total": total,
        "overall_acc_pct": round(100.0 * overall / total, 2) if total else 0.0,
        "exec_correct": exec_correct,
        "exec_total": exec_total,
        "exec_acc_pct": round(100.0 * exec_correct / exec_total, 2) if exec_total else 0.0,
        "abstain_correct": abstain_correct,
        "abstain_total": abstain_total,
        "abstain_acc_pct": round(100.0 * abstain_correct / abstain_total, 2) if abstain_total else None,
        "false_abstain": false_abstain,
        "false_confident": false_confident,
        "ir_exact_match": ir_exact,
        "mask_valid_pct": round(100.0 * mask_valid / total, 2) if total else 0.0,
        "compile_ok_pct": round(100.0 * compile_ok / total, 2) if total else 0.0,
        "p50_ms": round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0,
        "p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 2) if lat_sorted else 0.0,
    }


def eval_pointer_on_spider(
    model: PointerIRModel,
    slice_rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    tokenizer,
    device: torch.device,
) -> Dict[str, Any]:
    total = len(slice_rows)
    mask_valid = compile_ok = ir_exact = agg_match = col_match = tbl_match = abstain_count = 0
    lat_ms: List[float] = []

    for row in slice_rows:
        schema = schemas[row["db_id"]]
        q_toks = row["question_tokens"]
        enc = encode_example(q_toks, schema, tokenizer, max_seq_len=model.cfg.max_seq_len)
        gold_prog = parse_ir(row["pointer_ir_tokens"])
        gold_expanded = expand_ir_tokens(row["pointer_ir_tokens"])

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_toks = model.decode_constrained(enc, schema, len(q_toks), device=device, type_constrained=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        mask = PointerIRGrammarMask(schema, len(q_toks), type_constrained=True)
        if mask.validate_sequence(pred_toks):
            mask_valid += 1
        if pred_toks == gold_expanded:
            ir_exact += 1

        try:
            pred_prog = parse_ir(pred_toks)
            if isinstance(pred_prog, AbstainIR):
                abstain_count += 1
                compile_ok += 1
                continue
            gold_aggs = tuple(si.agg for si in gold_prog.select_items)
            pred_aggs = tuple(si.agg for si in pred_prog.select_items)
            if gold_aggs == pred_aggs:
                agg_match += 1
            gold_cols = {si.col_index for si in gold_prog.select_items if si.col_index is not None}
            pred_cols = {si.col_index for si in pred_prog.select_items if si.col_index is not None}
            if gold_cols == pred_cols:
                col_match += 1
            compiled = compile_ir(pred_prog, schema, q_toks)
            compile_ok += 1
            gold_compiled = compile_ir(gold_prog, schema, q_toks)
            if set(compiled.tables_used) == set(gold_compiled.tables_used):
                tbl_match += 1
        except Exception:  # noqa: BLE001
            pass

    lat_sorted = sorted(lat_ms)
    return {
        "total": total,
        "ir_exact_match": ir_exact,
        "ir_exact_pct": round(100.0 * ir_exact / total, 2) if total else 0.0,
        "select_agg_match_pct": round(100.0 * agg_match / total, 2) if total else 0.0,
        "select_col_match_pct": round(100.0 * col_match / total, 2) if total else 0.0,
        "table_set_match_pct": round(100.0 * tbl_match / total, 2) if total else 0.0,
        "abstained_count": abstain_count,
        "mask_valid_pct": round(100.0 * mask_valid / total, 2) if total else 0.0,
        "compile_ok_pct": round(100.0 * compile_ok / total, 2) if total else 0.0,
        "p50_ms": round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0,
        "p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 2) if lat_sorted else 0.0,
    }


def train_and_eval_pointer_model(
    name: str,
    cfg: PointerIRModelConfig,
    tokenizer,
    train_rows: Sequence[Dict[str, Any]],
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 32,
    seed: int = 42,
    ckpt_dir: Path = ROOT / "checkpoints" / "pilot",
) -> Dict[str, Any]:
    set_seed(seed)
    print(f"\n================ Training {name} ================")
    model = PointerIRModel(cfg).to(device)
    param_info = count_parameters_breakdown(model)
    print(
        f"  Params: total={param_info['total']/1e6:.2f}M "
        f"(emb={param_info['embeddings']/1e6:.2f}M, enc={param_info['encoder_body']/1e6:.2f}M, "
        f"dec={param_info['decoder_body']/1e6:.2f}M, heads={param_info['heads']/1e6:.2f}M)"
    )

    train_data = precompute_pointer_dataset(train_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)
    val_sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(spider_dev_rows[:200])
    val_sel_data = precompute_pointer_dataset(val_sel_rows, all_schemas, tokenizer, max_seq_len=cfg.max_seq_len)

    # Differential LR for pretrained encoders vs fresh decoder/RAT layers
    if cfg.mode == "pretrained":
        enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
        other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": 5e-5, "weight_decay": 0.01},
                {"params": other_params, "lr": 3e-4, "weight_decay": 0.01},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    total_steps = max(1, epochs * math.ceil(len(train_data) / batch_size))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_data)
        ep_loss = 0.0
        n_batches = 0

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i : i + batch_size]
            input_ids, rel_ids, attn_mask, enc_list, spaces, targets = collate_pointer_batch(
                batch, tokenizer.pad_token_id, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_batch_loss(input_ids, rel_ids, attn_mask, enc_list, spaces, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            n_batches += 1

        # Validation selection loss
        model.eval()
        val_loss = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(val_sel_data), batch_size):
                batch = val_sel_data[i : i + batch_size]
                input_ids, rel_ids, attn_mask, enc_list, spaces, targets = collate_pointer_batch(
                    batch, tokenizer.pad_token_id, device
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vloss = model.forward_batch_loss(
                        input_ids, rel_ids, attn_mask, enc_list, spaces, targets, label_smoothing=0.0
                    )
                val_loss += float(vloss.item())
                vn += 1
        avg_tr = ep_loss / max(1, n_batches)
        avg_va = val_loss / max(1, vn)
        if avg_va < best_val_loss:
            best_val_loss = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, epochs):
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | best={best_val_loss:.4f}")

    train_secs = time.perf_counter() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": best_state}, ckpt_path)
    fp32_mb = ckpt_path.stat().st_size / (1024 * 1024)

    # Full evaluation on all 4 non-sealed synthetic v2 splits + Spider dev + Spider-Syn dev
    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        r = eval_pointer_on_synthetic(model, srows, all_schemas, fixtures_map, tokenizer, device)
        synth_res[sname] = r
        print(
            f"  [{name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"compile={r['compile_ok_pct']:5.1f}% | p50={r['p50_ms']:.1f}ms"
        )

    sp_dev_res = eval_pointer_on_spider(model, spider_dev_rows, all_schemas, tokenizer, device)
    sp_syn_res = eval_pointer_on_spider(model, spider_syn_rows, all_schemas, tokenizer, device)
    print(
        f"  [{name}] spider_dev_tier1      : IR_exact={sp_dev_res['ir_exact_match']:3d}/{sp_dev_res['total']} ({sp_dev_res['ir_exact_pct']:5.2f}%) | "
        f"agg={sp_dev_res['select_agg_match_pct']:5.1f}% | col={sp_dev_res['select_col_match_pct']:5.1f}% | "
        f"tbl={sp_dev_res['table_set_match_pct']:5.1f}% | compile={sp_dev_res['compile_ok_pct']:5.1f}%"
    )
    print(
        f"  [{name}] spider_syn_dev_tier1  : IR_exact={sp_syn_res['ir_exact_match']:3d}/{sp_syn_res['total']} ({sp_syn_res['ir_exact_pct']:5.2f}%) | "
        f"agg={sp_syn_res['select_agg_match_pct']:5.1f}% | col={sp_syn_res['select_col_match_pct']:5.1f}% | "
        f"tbl={sp_syn_res['table_set_match_pct']:5.1f}% | compile={sp_syn_res['compile_ok_pct']:5.1f}%"
    )

    return {
        "name": name,
        "config": asdict(cfg),
        "params": param_info,
        "checkpoint_fp32_mb": round(fp32_mb, 2),
        "est_fp16_mb": round(param_info["total"] * 2 / (1024 * 1024), 2),
        "est_int8_mb": round(param_info["total"] * 1 / (1024 * 1024), 2),
        "train_seconds": round(train_secs, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_val_loss": round(best_val_loss, 4),
        "synthetic_v2_validation": synth_res,
        "spider_v1_slice": {
            "spider_dev_tier1": sp_dev_res,
            "spider_syn_dev_tier1": sp_syn_res,
        },
    }


def train_and_eval_direct_sql_model(
    name: str,
    cfg: DirectSQLModelConfig,
    tokenizer: CustomBPETokenizer,
    train_rows: Sequence[Dict[str, Any]],
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 32,
    seed: int = 42,
    ckpt_dir: Path = ROOT / "checkpoints" / "pilot",
) -> Dict[str, Any]:
    set_seed(seed)
    print(f"\n================ Training {name} (Direct SQL Control) ================")
    model = DirectSQLModel(cfg).to(device)
    param_info = count_parameters_breakdown(model)
    print(f"  Params: total={param_info['total']/1e6:.2f}M (emb={param_info['embeddings']/1e6:.2f}M)")

    def prep(rows: Sequence[Dict[str, Any]]):
        out = []
        for r in rows:
            sc = all_schemas[r["db_id"]]
            enc = encode_example(r["question_tokens"], sc, tokenizer, max_seq_len=cfg.max_seq_len)
            tgt = tokenizer.encode_sql(r["direct_sql_target"], max_len=cfg.max_dec_len - 2)
            out.append((r, enc, tgt))
        return out

    train_data = prep(train_rows)
    val_sel_rows = []
    for r in list(val_synth_splits["val_unseen_schema"]) + list(spider_dev_rows[:200]):
        rc = dict(r)
        if rc.get("abstained"):
            rc["direct_sql_target"] = f"<{rc['abstain_reason']}>"
        elif "compiled_sql" in rc:
            rc["direct_sql_target"] = _inline_sql_params(rc["compiled_sql"], rc["compiled_params"])
        else:
            rc["direct_sql_target"] = _inline_sql_params(rc["gold_sql"], rc["gold_params"])
        val_sel_rows.append(rc)
    val_sel_data = prep(val_sel_rows)

    def collate_sql(batch):
        B = len(batch)
        max_s = max(len(x[1].input_ids) for x in batch)
        max_t = max(len(x[2]) for x in batch)
        inp = torch.full((B, max_s), tokenizer.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros((B, max_s), dtype=torch.long, device=device)
        rel = torch.zeros((B, max_s, max_s), dtype=torch.long, device=device)
        tgt = torch.full((B, max_t), tokenizer.pad_token_id, dtype=torch.long, device=device)
        for b, (_r, enc, t_ids) in enumerate(batch):
            S = len(enc.input_ids)
            inp[b, :S] = torch.tensor(enc.input_ids, dtype=torch.long, device=device)
            mask[b, :S] = 1
            rel[b, :S, :S] = torch.tensor(enc.rel_matrix, dtype=torch.long, device=device)
            tgt[b, : len(t_ids)] = torch.tensor(t_ids, dtype=torch.long, device=device)
        return inp, rel, mask, tgt

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    total_steps = max(1, epochs * math.ceil(len(train_data) / batch_size))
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
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_data)
        ep_loss = 0.0
        nb = 0
        for i in range(0, len(train_data), batch_size):
            inp, rel, mask, tgt = collate_sql(train_data[i : i + batch_size])
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_loss(inp, rel, mask, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            nb += 1

        model.eval()
        vloss_sum = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(val_sel_data), batch_size):
                inp, rel, mask, tgt = collate_sql(val_sel_data[i : i + batch_size])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = model.forward_loss(inp, rel, mask, tgt, label_smoothing=0.0)
                vloss_sum += float(vl.item())
                vn += 1
        avg_tr = ep_loss / max(1, nb)
        avg_va = vloss_sum / max(1, vn)
        if avg_va < best_val_loss:
            best_val_loss = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, epochs):
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | best={best_val_loss:.4f}")

    train_secs = time.perf_counter() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": best_state}, ckpt_path)
    fp32_mb = ckpt_path.stat().st_size / (1024 * 1024)

    # Evaluate on Synthetic v2 splits (3-fixture SQLite execution grading!)
    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        total = len(srows)
        exec_total = exec_correct = abstain_total = abstain_correct = policy_ok = 0
        lat_ms: List[float] = []
        for row in srows:
            sc = all_schemas[row["db_id"]]
            enc = encode_example(row["question_tokens"], sc, tokenizer, max_seq_len=cfg.max_seq_len)
            inp = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
            rel = torch.tensor([enc.rel_matrix], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                gen_ids = model.decode_greedy(inp, rel, max_steps=120)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_text = tokenizer.decode_sql(gen_ids)

            is_abs = pred_text.startswith("<ABSTAIN_")
            if row["abstained"]:
                abstain_total += 1
                if is_abs:
                    abstain_correct += 1
                    policy_ok += 1
            else:
                exec_total += 1
                if is_abs:
                    policy_ok += 1
                    continue
                try:
                    validate_readonly_sql_policy(pred_text)
                    policy_ok += 1
                except CompileError:
                    continue
                grade = grade_query_suite(
                    schema=sc,
                    fixtures=fixtures_map[row["db_id"]],
                    gold_sql=row["gold_sql"],
                    pred_sql=pred_text,
                    gold_params=row["gold_params"],
                    pred_params=(),
                    require_order=row["requires_order"],
                )
                if grade.passed:
                    exec_correct += 1
        lat_s = sorted(lat_ms)
        overall = exec_correct + abstain_correct
        r = {
            "total": total,
            "overall_acc_pct": round(100.0 * overall / total, 2) if total else 0.0,
            "exec_correct": exec_correct,
            "exec_total": exec_total,
            "exec_acc_pct": round(100.0 * exec_correct / exec_total, 2) if exec_total else 0.0,
            "abstain_correct": abstain_correct,
            "abstain_total": abstain_total,
            "abstain_acc_pct": round(100.0 * abstain_correct / abstain_total, 2) if abstain_total else None,
            "policy_valid_pct": round(100.0 * policy_ok / total, 2) if total else 0.0,
            "p50_ms": round(statistics.median(lat_s), 2) if lat_s else 0.0,
            "p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 2) if lat_s else 0.0,
        }
        synth_res[sname] = r
        print(
            f"  [{name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"policy={r['policy_valid_pct']:5.1f}% | p50={r['p50_ms']:.1f}ms"
        )

    # Evaluate on Spider & Spider-Syn Tier-1 slices (normalized SQL EM + policy validity)
    spider_res: Dict[str, Any] = {}
    for label, srows in [("spider_dev_tier1", spider_dev_rows), ("spider_syn_dev_tier1", spider_syn_rows)]:
        total = len(srows)
        sql_em = policy_ok = 0
        lat_ms = []
        for row in srows:
            sc = all_schemas[row["db_id"]]
            enc = encode_example(row["question_tokens"], sc, tokenizer, max_seq_len=cfg.max_seq_len)
            inp = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
            rel = torch.tensor([enc.rel_matrix], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                gen_ids = model.decode_greedy(inp, rel, max_steps=120)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_text = tokenizer.decode_sql(gen_ids)
            gold_inline = _inline_sql_params(row["compiled_sql"], row["compiled_params"])
            try:
                validate_readonly_sql_policy(pred_text)
                policy_ok += 1
            except CompileError:
                pass
            if _normalize_sql_for_em(pred_text) == _normalize_sql_for_em(gold_inline):
                sql_em += 1
        lat_s = sorted(lat_ms)
        spider_res[label] = {
            "total": total,
            "sql_exact_match": sql_em,
            "sql_exact_pct": round(100.0 * sql_em / total, 2) if total else 0.0,
            "policy_valid_pct": round(100.0 * policy_ok / total, 2) if total else 0.0,
            "p50_ms": round(statistics.median(lat_s), 2) if lat_s else 0.0,
            "p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 2) if lat_s else 0.0,
        }
        print(
            f"  [{name}] {label:22s}: SQL_exact={sql_em:3d}/{total} ({spider_res[label]['sql_exact_pct']:5.2f}%) | "
            f"policy={spider_res[label]['policy_valid_pct']:5.1f}% | p50={spider_res[label]['p50_ms']:.1f}ms"
        )

    return {
        "name": name,
        "config": asdict(cfg),
        "params": param_info,
        "checkpoint_fp32_mb": round(fp32_mb, 2),
        "est_fp16_mb": round(param_info["total"] * 2 / (1024 * 1024), 2),
        "est_int8_mb": round(param_info["total"] * 1 / (1024 * 1024), 2),
        "train_seconds": round(train_secs, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_val_loss": round(best_val_loss, 4),
        "synthetic_v2_validation": synth_res,
        "spider_v1_slice": spider_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=["P1", "P2", "P3a", "P3b"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | PyTorch: {torch.__version__}")

    synth_dir = ROOT / "data" / "synthetic_v2"
    spider_raw_dir = ROOT / "data" / "raw" / "spider"
    spider_slice_dir = ROOT / "data" / "spider_v1_slice"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_schemas = load_spider_tables(spider_raw_dir / "tables.json")

    train_rows, all_schemas = build_training_corpus(synth_dir, spider_slice_dir, synth_schemas, spider_schemas)
    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    print(
        f"Training examples: {len(train_rows)} "
        f"(synth_v2={sum(1 for r in train_rows if r['source']=='synth_v2')}, "
        f"spider_train={sum(1 for r in train_rows if r['source']=='spider_train')})"
    )

    # Train custom BPE tokenizer strictly on training data (zero validation/test leakage)
    bpe_texts: List[str] = []
    seen_train_dbs = set()
    for r in train_rows:
        bpe_texts.append(r["question"])
        bpe_texts.append(r["direct_sql_target"])
        if r["db_id"] not in seen_train_dbs:
            seen_train_dbs.add(r["db_id"])
            sc = all_schemas[r["db_id"]]
            bpe_texts.append(sc.describe_indices())
    bpe_tok = CustomBPETokenizer.train_from_texts(bpe_texts, vocab_size=8192)
    bpe_path = ROOT / "checkpoints" / "pilot" / "bpe_train_only.json"
    bpe_tok.save(bpe_path)
    print(f"Custom BPE tokenizer trained strictly on train corpus: vocab_size={bpe_tok.vocab_size}")

    out_path = ROOT / "data" / "results" / "pilot_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        all_results = json.loads(out_path.read_text(encoding="utf-8"))
        all_results.setdefault("models", {})
    else:
        all_results: Dict[str, Any] = {
            "hardware": gpu_name,
            "torch_version": torch.__version__,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "train_counts": {
                "total": len(train_rows),
                "synth_v2": sum(1 for r in train_rows if r["source"] == "synth_v2"),
                "spider_train": sum(1 for r in train_rows if r["source"] == "spider_train"),
            },
            "models": {},
        }

    def save_incremental() -> None:
        out_path.write_text(json.dumps(all_results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  [Saved incremental pilot results to {out_path}]")

    if "P1" in args.models:
        p1_cfg = DirectSQLModelConfig(
            vocab_size=bpe_tok.vocab_size,
            emb_dim=192,
            d_model=384,
            d_ff=1536,
            n_heads=6,
            n_enc_layers=8,
            n_dec_layers=5,
            pad_token_id=bpe_tok.pad_token_id,
            bos_token_id=bpe_tok.bos_token_id,
            eos_token_id=bpe_tok.eos_token_id,
        )
        all_results["models"]["P1_DirectSQL_30M_Scratch"] = train_and_eval_direct_sql_model(
            "P1_DirectSQL_30M_Scratch",
            p1_cfg,
            bpe_tok,
            train_rows,
            val_synth_splits,
            spider_dev_rows,
            spider_syn_rows,
            all_schemas,
            fixtures_map,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        save_incremental()

    if "P2" in args.models:
        p2_cfg = PointerIRModelConfig(
            mode="scratch",
            vocab_size=bpe_tok.vocab_size,
            emb_dim=192,
            d_model=384,
            d_ff=1536,
            n_heads=6,
            n_enc_layers=8,
            n_dec_layers=5,
        )
        all_results["models"]["P2_PointerIR_30M_Scratch"] = train_and_eval_pointer_model(
            "P2_PointerIR_30M_Scratch",
            p2_cfg,
            bpe_tok,
            train_rows,
            val_synth_splits,
            spider_dev_rows,
            spider_syn_rows,
            all_schemas,
            fixtures_map,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        save_incremental()

    if "P3a" in args.models:
        el_name = "google/electra-small-discriminator"
        el_tok = HFWordPieceWrapper(el_name)
        p3a_cfg = PointerIRModelConfig(
            mode="pretrained",
            pretrained_name=el_name,
            d_model=256,
            d_ff=1024,
            n_heads=4,
            n_rat_adapter_layers=2,
            n_dec_layers=3,
        )
        all_results["models"]["P3a_PointerIR_19M_ELECTRA"] = train_and_eval_pointer_model(
            "P3a_PointerIR_19M_ELECTRA",
            p3a_cfg,
            el_tok,
            train_rows,
            val_synth_splits,
            spider_dev_rows,
            spider_syn_rows,
            all_schemas,
            fixtures_map,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        save_incremental()

    if "P3b" in args.models:
        ml_name = "sentence-transformers/all-MiniLM-L6-v2"
        ml_tok = HFWordPieceWrapper(ml_name)
        p3b_cfg = PointerIRModelConfig(
            mode="pretrained",
            pretrained_name=ml_name,
            d_model=384,
            d_ff=1536,
            n_heads=6,
            n_rat_adapter_layers=2,
            n_dec_layers=3,
        )
        all_results["models"]["P3b_PointerIR_34M_MiniLM"] = train_and_eval_pointer_model(
            "P3b_PointerIR_34M_MiniLM",
            p3b_cfg,
            ml_tok,
            train_rows,
            val_synth_splits,
            spider_dev_rows,
            spider_syn_rows,
            all_schemas,
            fixtures_map,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        save_incremental()

    print(f"\nComplete pilot results saved at {out_path}")


if __name__ == "__main__":
    main()
