"""
Phase 6 (`H9`): Expanded Multi-Schema Training (`30,607` rows across `16,300+` schemas) +
Execution-Verified GRPO (`RLVR`) + Trained Execution-Aware Beam-8 Reranker (`<3 KB`).

Strictly zero-leakage protocol (ZERO Spider Dev, Spider-Syn, or `test_sealed.jsonl` peeking):
  - Stage 1 (`P3a_H9_SFT_19M.pt`, 21.39 MB INT8): 4-epoch broad multi-schema SFT from
    `P3a_H8_SFT_19M.pt` on `18,693` external rows (BIRD + SQLite-verified Gretel w/ 10,557
    cell-value DBs + Spider-free SCC) + `11,914` core H8 rows = `30,607` rows.
  - Stage 2 (`P3a_H9_GRPO_19M.pt`, 21.39 MB INT8): 1-round (2 epochs) Execution-Verified GRPO
    on the `131` Spider Train `.sqlite` DBs + `900` Synthetic Train rows, with balanced 19%-abstain
    SFT anchor (fixing H8's paraphrase over-abstention trade-off!).
  - Stage 3 (`execution_reranker_h9.json`, ~3 KB): 20-feature Execution-Aware Beam-8 Reranker
    MLP (`20 -> 32 -> 1`, 705 params) trained with 5-fold DB-disjoint CV strictly on the `131`
    Spider Train DBs (combining `P3a_H9_GRPO` + `S4_H8` rollouts for hard-negative diversity).

Saves checkpoints to `checkpoints/h9/` and full results to `data/results/h9_expanded_reranker_results.json`.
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
    _decode_greedy,
    _score_group_candidates,
    collect_grpo_rollouts,
    eval_grounded_cross_schema,
    eval_grounded_synthetic,
    eval_user_probes,
    get_db_index,
)
from tiny_text_to_sql import (
    Column,
    ColumnType,
    DatabaseFixture,
    ForeignKey,
    Schema,
    Table,
    compile_ir,
    load_spider_tables,
    parse_ir,
)
from tiny_text_to_sql.execution_rerank import execute_sqlite_quick
from tiny_text_to_sql.learned_reranker import (
    ExecutionRerankerMLP,
    extract_candidate_features,
    pick_with_mbr_ne,
    pick_with_reranker,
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
from tiny_text_to_sql.value_grounding import DBValueIndex, DBValueIndexCache, ValueGroundingResult


def precompute_h9_dataset(
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    fixtures_map: Dict[str, List[DatabaseFixture]],
    ext_cell_map: Dict[str, Dict[str, List[str]]],
    tok: HFWordPieceWrapper,
    max_seq_len: int = 512,
    value_dropout_prob: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]], Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]] = []
    n_idx = n_hit = n_drop = n_skip = 0

    for row in rows:
        db_id = row["db_id"]
        sc = schemas.get(db_id)
        if sc is None:
            n_skip += 1
            continue
        qt = row["question_tokens"]
        is_abs = bool(row.get("is_abstain")) or (
            len(row["pointer_ir_tokens"]) >= 2 and row["pointer_ir_tokens"][1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>")
        )
        db_idx = get_db_index(db_id, sc, vg_cache, fixtures_map)
        if db_idx is None and db_id in ext_cell_map:
            db_idx = DBValueIndex.from_cell_dict(db_id, ext_cell_map[db_id], sc)

        vg: Optional[ValueGroundingResult] = None
        if db_idx is not None:
            n_idx += 1
            if not is_abs and value_dropout_prob > 0.0 and rng.random() < value_dropout_prob:
                vg = None
                n_drop += 1
            else:
                vg = db_idx.match_question(qt, sc)
                if vg.col_matched_values:
                    n_hit += 1

        enc = encode_example(qt, sc, tok, max_seq_len=max_seq_len, value_grounding=vg)
        sp = build_action_space(sc, len(qt))
        exp_toks = expand_ir_tokens(row["pointer_ir_tokens"])
        try:
            act_ids = [sp.tok_to_id[t] for t in exp_toks]
        except KeyError:
            n_skip += 1
            continue
        items.append((row, enc, sp, act_ids))

    stats = {
        "total_in": len(rows),
        "kept": len(items),
        "skipped": n_skip,
        "with_db_index": n_idx,
        "with_cell_match": n_hit,
        "value_dropped": n_drop,
    }
    return items, stats


def eval_spider_beam8_full(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    paired_ids: set[str],
    reranker: Optional[ExecutionRerankerMLP] = None,
) -> Dict[str, Any]:
    """Single-pass evaluation of Greedy, Beam-4, Beam-8, MBR+NE, Optional Learned Reranker, and Beam-4/8 Oracles."""
    model.eval()
    c = {
        "greedy": 0, "b4": 0, "b8": 0, "mbr_ne": 0, "rerank": 0, "orac4": 0, "orac8": 0,
        "p150_n": 0, "p150_greedy": 0, "p150_b8": 0, "p150_mbr": 0, "p150_rerank": 0,
    }
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        db_idx = vg_cache.get_for_sqlite(r["db_id"], sc)
        vg = db_idx.match_question(qt, sc) if db_idx is not None else None
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)
        in_p = r["id"] in paired_ids
        if in_p:
            c["p150_n"] += 1

        # Greedy
        gtoks, _ = _decode_greedy(model, enc, sc, len(qt), device, tau=1.01)
        try:
            gc = compile_ir(parse_ir(gtoks), sc, qt)
            if not gc.abstained and gc.sql:
                _, m_raw, _ = spider_cache.grade_sql(r, gc.sql, gc.params)
                if m_raw:
                    c["greedy"] += 1
                    if in_p:
                        c["p150_greedy"] += 1
        except Exception:  # noqa: BLE001
            pass

        # Beam-8 + execution featurization
        beams, _ = model.decode_beam(enc, sc, len(qt), device, beam_size=8, type_constrained=True, abstain_threshold=1.01)
        db_p = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
        cands = extract_candidate_features(
            beams, sc, qt,
            exec_fn=lambda sql, params, p=db_p: execute_sqlite_quick(p, sql, params),
            db_index=db_idx, value_grounding=vg, enable_value_snapping=True,
        )
        if not cands:
            continue

        # Grade every candidate once
        raw_hits: List[bool] = []
        for cand in cands:
            if cand.exec_ok:
                _, m_raw, _ = spider_cache.grade_sql(r, cand.sql, cand.params)
                raw_hits.append(bool(m_raw))
            else:
                raw_hits.append(False)

        # Unsnapped top-1 beam
        unsnapped = [(i, cand) for i, cand in enumerate(cands) if not cand.snapped]
        if unsnapped:
            top_i = unsnapped[0][0]
            if raw_hits[top_i]:
                c["b8"] += 1
                c["b4"] += 1
                if in_p:
                    c["p150_b8"] += 1

        if any(raw_hits[i] for i, cand in enumerate(cands) if cand.beam_rank < 4):
            c["orac4"] += 1
        if any(raw_hits):
            c["orac8"] += 1

        mbr_pick = pick_with_mbr_ne(cands)
        if mbr_pick is not None and raw_hits[cands.index(mbr_pick)]:
            c["mbr_ne"] += 1
            if in_p:
                c["p150_mbr"] += 1

        if reranker is not None:
            rr_pick = pick_with_reranker(cands, reranker)
            if rr_pick is not None and raw_hits[cands.index(rr_pick)]:
                c["rerank"] += 1
                if in_p:
                    c["p150_rerank"] += 1

    n = max(1, len(rows))
    pn = max(1, c["p150_n"])
    out = {
        "total": len(rows),
        "greedy_ex_pct": round(100.0 * c["greedy"] / n, 2),
        "beam8_top1_ex_pct": round(100.0 * c["b8"] / n, 2),
        "mbr_ne_ex_pct": round(100.0 * c["mbr_ne"] / n, 2),
        "oracle_beam4_ex_pct": round(100.0 * c["orac4"] / n, 2),
        "oracle_beam8_ex_pct": round(100.0 * c["orac8"] / n, 2),
        "paired_150": {
            "total": c["p150_n"],
            "greedy_ex_pct": round(100.0 * c["p150_greedy"] / pn, 2),
            "beam8_top1_ex_pct": round(100.0 * c["p150_b8"] / pn, 2),
            "mbr_ne_ex_pct": round(100.0 * c["p150_mbr"] / pn, 2),
        },
    }
    if reranker is not None:
        out["learned_reranker_ex_pct"] = round(100.0 * c["rerank"] / n, 2)
        out["paired_150"]["learned_reranker_ex_pct"] = round(100.0 * c["p150_rerank"] / pn, 2)
    return out


def collect_reranker_training_groups(
    models_and_limits: Sequence[Tuple[str, PointerIRModel, int]],
    spider_train_rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Collect SQLite-graded Beam-8 candidate feature groups strictly on Spider Train DBs."""
    rng = random.Random(seed)
    groups: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for m_name, model, limit in models_and_limits:
        model.eval()
        pool = list(spider_train_rows)
        rng.shuffle(pool)
        pool = pool[:limit]
        n_pos = n_contrast = 0
        for idx, r in enumerate(pool):
            sc = schemas[r["db_id"]]
            qt = r["question_tokens"]
            db_idx = vg_cache.get_for_sqlite(r["db_id"], sc)
            vg = db_idx.match_question(qt, sc) if db_idx is not None else None
            enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)
            beams, _ = model.decode_beam(enc, sc, len(qt), device, beam_size=8, type_constrained=True, abstain_threshold=1.01)
            db_p = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
            cands = extract_candidate_features(
                beams, sc, qt,
                exec_fn=lambda sql, params, p=db_p: execute_sqlite_quick(p, sql, params),
                db_index=db_idx, value_grounding=vg, enable_value_snapping=True,
            )
            if len(cands) < 2:
                continue
            labels = []
            for cand in cands:
                if cand.exec_ok:
                    _, m_raw, m_ir = spider_cache.grade_sql(r, cand.sql, cand.params)
                    labels.append(1.0 if (m_raw or m_ir) else 0.0)
                else:
                    labels.append(0.0)
            if max(labels) > 0.0 and min(labels) < 1.0:
                n_contrast += 1
                if labels[0] < 1.0:
                    n_pos += 1
                groups.append({
                    "db_id": r["db_id"],
                    "source_model": m_name,
                    "features": [cand.features for cand in cands],
                    "labels": labels,
                })
            if (idx + 1) % 1000 == 0:
                print(f"    [Reranker data:{m_name}] {idx+1}/{len(pool)} | contrastive={n_contrast} (top1_wrong={n_pos}) ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"  [Reranker data:{m_name}] Done: {n_contrast} contrastive groups (top1_wrong={n_pos})", flush=True)
    return groups


def train_reranker_cv_and_final(
    groups: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[ExecutionRerankerMLP, Dict[str, Any]]:
    """5-fold DB-disjoint cross-validation on Spider Train DBs to pick weight decay, then fit final MLP."""
    rng = random.Random(seed)
    all_dbs = sorted({g["db_id"] for g in groups})
    rng.shuffle(all_dbs)
    folds = [set(all_dbs[i::5]) for i in range(5)]

    def fit_one(train_g: Sequence[Dict[str, Any]], wd: float, epochs: int = 35) -> ExecutionRerankerMLP:
        torch.manual_seed(seed)
        mlp = ExecutionRerankerMLP(hidden=32)
        all_f = torch.tensor([f for g in train_g for f in g["features"]], dtype=torch.float32)
        with torch.no_grad():
            mlp.feat_mean.copy_(all_f.mean(dim=0))
            mlp.feat_std.copy_(all_f.std(dim=0).clamp_min(1e-3))

        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=wd)
        order = list(range(len(train_g)))
        for _ep in range(epochs):
            rng.shuffle(order)
            # Mini-batch of 32 groups
            for i in range(0, len(order), 32):
                batch = [train_g[k] for k in order[i : i + 32]]
                opt.zero_grad()
                losses = []
                for g in batch:
                    x = torch.tensor(g["features"], dtype=torch.float32)
                    y = torch.tensor(g["labels"], dtype=torch.float32)
                    y_dist = y / y.sum().clamp_min(1e-6)
                    logits = mlp(x)
                    log_p = F.log_softmax(logits, dim=0)
                    # Listwise KL / soft cross-entropy over all SQLite-exact winners in the group
                    losses.append(-(y_dist * log_p).sum())
                loss = torch.stack(losses).mean()
                loss.backward()
                opt.step()
        mlp.eval()
        return mlp

    def eval_groups(mlp: ExecutionRerankerMLP, val_g: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
        top1 = rr = 0
        with torch.no_grad():
            for g in val_g:
                if g["labels"][0] >= 1.0:
                    top1 += 1
                x = torch.tensor(g["features"], dtype=torch.float32)
                idx = int(torch.argmax(mlp(x)).item())
                if g["labels"][idx] >= 1.0:
                    rr += 1
        n = max(1, len(val_g))
        return 100.0 * top1 / n, 100.0 * rr / n

    best_wd = 0.05
    best_cv = -1.0
    cv_summary = {}
    for wd in (0.01, 0.05, 0.20):
        fold_t1, fold_rr = [], []
        for f_dbs in folds:
            tr = [g for g in groups if g["db_id"] not in f_dbs]
            va = [g for g in groups if g["db_id"] in f_dbs]
            if not va:
                continue
            m = fit_one(tr, wd=wd, epochs=30)
            t1, r_acc = eval_groups(m, va)
            fold_t1.append(t1)
            fold_rr.append(r_acc)
        avg_t1 = sum(fold_t1) / max(1, len(fold_t1))
        avg_rr = sum(fold_rr) / max(1, len(fold_rr))
        cv_summary[str(wd)] = {"cv_top1_pct": round(avg_t1, 2), "cv_rerank_pct": round(avg_rr, 2)}
        print(f"  [Reranker 5-fold DB-disjoint CV] wd={wd:.2f} | top1={avg_t1:.2f}% -> rerank={avg_rr:.2f}% ({avg_rr-avg_t1:+.2f} pp)", flush=True)
        if avg_rr > best_cv:
            best_cv = avg_rr
            best_wd = wd

    final_mlp = fit_one(groups, wd=best_wd, epochs=35)
    return final_mlp, {"best_wd": best_wd, "best_cv_rerank_pct": round(best_cv, 2), "cv_grid": cv_summary, "total_groups": len(groups)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-sft", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--resume-sft", action="store_true")
    parser.add_argument("--resume-grpo", action="store_true")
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

    core_train = synth_train + spider_train + para_train + comp_h3_train + bal_abs_train
    full_train = core_train + ext_train
    print(f"H9 Corpus: {len(core_train)} core + {len(ext_train)} external ({len(ext_schemas)} new schemas) = {len(full_train)} rows", flush=True)

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_v11_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_v11_dir / "spider_syn_dev_tier1.jsonl")

    ink_preds_path = ROOT / "data/results/inkling_spider_exec_preds.jsonl"
    paired_sp_ids: set[str] = set()
    paired_syn_ids: set[str] = set()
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

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)
    tok = HFWordPieceWrapper("google/electra-small-discriminator")

    ckpt_dir = ROOT / "checkpoints/h9"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data/results/h9_expanded_reranker_results.json"
    results: Dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if (args.resume_sft or args.resume_grpo) and out_path.exists()
        else {"seed": args.seed, "corpus_sizes": {"core": len(core_train), "external": len(ext_train), "total": len(full_train), "external_schemas": len(ext_schemas)}, "models": {}}
    )

    sft_ckpt_path = ckpt_dir / "P3a_H9_SFT_19M.pt"
    grpo_ckpt_path = ckpt_dir / "P3a_H9_GRPO_19M.pt"

    # =========================================================================
    # Stage 1: P3a_H9_SFT_19M (4 epochs across 30,607 rows / 16,300+ schemas)
    # =========================================================================
    set_seed(args.seed)
    if (args.resume_sft or args.resume_grpo) and sft_ckpt_path.exists():
        print("\n================ Stage 1: Loading Saved P3a_H9_SFT_19M.pt ================", flush=True)
        saved_sft = torch.load(sft_ckpt_path, map_location=device, weights_only=False)
        sft_cfg = PointerIRModelConfig(**saved_sft["config"])
        model_sft = PointerIRModel(sft_cfg).to(device)
        best_state_sft = saved_sft["state_dict"]
        model_sft.load_state_dict(best_state_sft)
    else:
        t_pre = time.perf_counter()
        print(f"\nPrecomputing value-grounded encodings for {len(full_train)} H9 train rows ...", flush=True)
        train_data, tr_stats = precompute_h9_dataset(
            full_train, all_schemas, vg_cache, fixtures_map, ext_cells, tok, max_seq_len=512, value_dropout_prob=0.15, seed=args.seed
        )
        sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth)
        sel_data, _ = precompute_h9_dataset(
            sel_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok, max_seq_len=512, value_dropout_prob=0.0, seed=args.seed + 1
        )
        print(f"Precomputation done in {time.perf_counter()-t_pre:.1f}s | {tr_stats}", flush=True)

        print(f"\n================ Stage 1: Training P3a_H9_SFT_19M ({args.epochs_sft} epochs on {len(train_data)} rows) ================", flush=True)
        h8_init = torch.load(ROOT / "checkpoints/h8/P3a_H8_SFT_19M.pt", map_location=device, weights_only=False)
        sft_cfg = PointerIRModelConfig(**h8_init["config"])
        model_sft = PointerIRModel(sft_cfg).to(device)
        model_sft.load_state_dict(h8_init["state_dict"])

        enc_p = [p for n, p in model_sft.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
        oth_p = [p for n, p in model_sft.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
        opt = torch.optim.AdamW([
            {"params": enc_p, "lr": 4e-5, "weight_decay": 0.01},
            {"params": oth_p, "lr": 1.2e-4, "weight_decay": 0.01},
        ])
        tot_steps = max(1, args.epochs_sft * math.ceil(len(train_data) / args.batch_size))
        warm_steps = max(1, int(0.06 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warm_steps if s < warm_steps else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_steps) / max(1, tot_steps - warm_steps)))),
        )

        best_loss = float("inf")
        best_ep = 1
        best_state_sft = None
        indices = list(range(len(train_data)))
        t0 = time.perf_counter()

        for ep in range(1, args.epochs_sft + 1):
            model_sft.train()
            random.shuffle(indices)
            tr_sum = nb = 0
            for i in range(0, len(indices), args.batch_size):
                batch = [train_data[k] for k in indices[i : i + args.batch_size]]
                inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = model_sft.forward_batch_loss(inp, rel, mask, encs, sps, tgts, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_sft.parameters(), 1.0)
                opt.step()
                sched.step()
                tr_sum += float(loss.item())
                nb += 1

            model_sft.eval()
            va_sum = vn = 0
            with torch.no_grad():
                for i in range(0, len(sel_data), args.batch_size):
                    vb = sel_data[i : i + args.batch_size]
                    vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        vl = model_sft.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                    va_sum += float(vl.item())
                    vn += 1
            avg_tr, avg_va = tr_sum / max(1, nb), va_sum / max(1, vn)
            if avg_va < best_loss:
                best_loss = avg_va
                best_ep = ep
                best_state_sft = {k: v.detach().cpu().clone() for k, v in model_sft.state_dict().items()}
            print(f"  [P3a_H9_SFT] Epoch {ep}/{args.epochs_sft} | train={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss:.4f} (ep {best_ep})", flush=True)

        sft_secs = round(time.perf_counter() - t0, 1)
        assert best_state_sft is not None
        model_sft.load_state_dict(best_state_sft)
        torch.save({"config": asdict(sft_cfg), "state_dict": best_state_sft}, sft_ckpt_path)

        # Evaluate P3a_H9_SFT
        synth_r = {s: eval_grounded_synthetic(model_sft, r, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85) for s, r in val_synth_splits.items()}
        cs_sy = eval_grounded_cross_schema(model_sft, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        cs_sp = eval_grounded_cross_schema(model_sft, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        sp_dev = eval_spider_beam8_full(model_sft, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids)
        sp_syn = eval_spider_beam8_full(model_sft, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids)
        print(f"  [P3a_H9_SFT] Synth: iid={synth_r['val_iid']['overall_acc_pct']:.1f}% us={synth_r['val_unseen_schema']['overall_acc_pct']:.1f}% h3={synth_r['val_unseen_skeleton']['exec_acc_pct']:.1f}% para={synth_r['val_unseen_paraphrase']['overall_acc_pct']:.1f}% | xSy={cs_sy['refused_any_pct']:.1f}% xSp={cs_sp['refused_any_pct']:.1f}%", flush=True)
        print(f"  [P3a_H9_SFT] Spider Dev: Greedy={sp_dev['greedy_ex_pct']}% | B8={sp_dev['beam8_top1_ex_pct']}% | MBR+NE={sp_dev['mbr_ne_ex_pct']}% | Orac4={sp_dev['oracle_beam4_ex_pct']}% | Orac8={sp_dev['oracle_beam8_ex_pct']}%", flush=True)
        print(f"  [P3a_H9_SFT] Spider-Syn: Greedy={sp_syn['greedy_ex_pct']}% | B8={sp_syn['beam8_top1_ex_pct']}% | MBR+NE={sp_syn['mbr_ne_ex_pct']}% | Orac4={sp_syn['oracle_beam4_ex_pct']}% | Orac8={sp_syn['oracle_beam8_ex_pct']}%", flush=True)
        results["models"]["P3a_H9_SFT_19M"] = {
            "checkpoint": str(sft_ckpt_path),
            "params": count_parameters_breakdown(model_sft),
            "best_epoch": best_ep,
            "best_sel_loss": round(best_loss, 4),
            "train_seconds": sft_secs,
            "synthetic_v2_validation": synth_r,
            "cross_schema_abstain_tau085": {"unseen_synth_100": cs_sy, "spider_dev_100": cs_sp},
            "spider_dev": sp_dev,
            "spider_syn": sp_syn,
        }
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        del train_data, sel_data

    # =========================================================================
    # Stage 2: P3a_H9_GRPO_19M (1 crisp online round of Execution-Verified RLVR w/ balanced anchor)
    # =========================================================================
    set_seed(args.seed + 200)
    if args.resume_grpo and grpo_ckpt_path.exists():
        print("\n================ Stage 2: Loading Saved P3a_H9_GRPO_19M.pt ================", flush=True)
        saved_g = torch.load(grpo_ckpt_path, map_location=device, weights_only=False)
        policy = PointerIRModel(sft_cfg).to(device)
        policy.load_state_dict(saved_g["state_dict"])
    else:
        print("\n================ Stage 2: Execution-Verified GRPO (RLVR) on P3a_H9_SFT ================", flush=True)
        ref_model = PointerIRModel(sft_cfg).to(device)
        ref_model.load_state_dict(best_state_sft)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

        policy = PointerIRModel(sft_cfg).to(device)
        policy.load_state_dict(best_state_sft)

        # Balanced SFT anchor (~19% abstain vs 35.4% in H8 -> preserves paraphrase accuracy & safety!)
        rng_anc = random.Random(args.seed + 9)
        para_sample = list(para_train)
        rng_anc.shuffle(para_sample)
        synth_sample_anc = list(synth_train)
        rng_anc.shuffle(synth_sample_anc)
        anchor_rows = list(comp_h3_train) + list(bal_abs_train) + synth_sample_anc[:1200] + para_sample[:1200]
        anchor_data, _ = precompute_h9_dataset(
            anchor_rows, all_schemas, vg_cache, fixtures_map, ext_cells, tok, max_seq_len=512, value_dropout_prob=0.10, seed=args.seed + 9
        )

        groups, r_stats = collect_grpo_rollouts(
            policy, ref_model, spider_train, synth_train, all_schemas, fixtures_map,
            spider_db_root, vg_cache, spider_cache, tok, device,
            beam_size=6, max_synth_rows=900, seed=args.seed + 31,
        )
        print(f"  [H9 GRPO] Rollouts: {r_stats}", flush=True)

        p_enc = [p for n, p in policy.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
        p_oth = [p for n, p in policy.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
        opt_rl = torch.optim.AdamW([
            {"params": p_enc, "lr": 8e-6, "weight_decay": 0.01},
            {"params": p_oth, "lr": 3e-5, "weight_decay": 0.01},
        ])

        t_rl0 = time.perf_counter()
        kl_beta, clip_eps, sft_anchor_weight, groups_per_step = 0.04, 0.20, 0.20, 8
        anchor_indices = list(range(len(anchor_data)))
        anchor_ptr = 0
        best_rl_sel = eval_grounded_synthetic(
            policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85
        )["overall_acc_pct"]
        best_rl_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        grpo_logs = []

        for ep in range(1, args.grpo_epochs + 1):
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

            sel_now = eval_grounded_synthetic(
                policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85
            )["overall_acc_pct"]
            x_now = eval_grounded_cross_schema(
                policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85
            )["refused_any_pct"]
            print(f"  [H9 GRPO Ep{ep}] steps={n_steps} | pg={pg_sum/max(1,len(groups)):.4f} | kl={kl_sum/max(1,len(groups)):.4f} | val_unseen_schema={sel_now:.2f}% | xSynth={x_now:.1f}%", flush=True)
            grpo_logs.append({"epoch": ep, "pg_loss": round(pg_sum / max(1, len(groups)), 4), "kl_k3": round(kl_sum / max(1, len(groups)), 4), "val_unseen_schema_overall_pct": sel_now, "val_cross_synth_refused_pct": x_now})
            if sel_now >= best_rl_sel - 1.0 and x_now >= 88.0:
                best_rl_sel = max(best_rl_sel, sel_now)
                best_rl_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        rl_secs = round(time.perf_counter() - t_rl0, 1)
        policy.load_state_dict(best_rl_state)
        torch.save({"config": asdict(sft_cfg), "state_dict": best_rl_state}, grpo_ckpt_path)

        synth_r = {s: eval_grounded_synthetic(policy, r, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85) for s, r in val_synth_splits.items()}
        cs_sy = eval_grounded_cross_schema(policy, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        cs_sp = eval_grounded_cross_schema(policy, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        probes = eval_user_probes(policy, all_schemas, vg_cache, tok, device, tau=0.85)
        results["models"]["P3a_H9_GRPO_19M"] = {
            "checkpoint": str(grpo_ckpt_path),
            "params": count_parameters_breakdown(policy),
            "rollout_stats": r_stats,
            "grpo_logs": grpo_logs,
            "train_seconds": rl_secs,
            "synthetic_v2_validation": synth_r,
            "cross_schema_abstain_tau085": {"unseen_synth_100": cs_sy, "spider_dev_100": cs_sp, "probes": probes},
        }
        print(f"  [P3a_H9_GRPO] Synth: iid={synth_r['val_iid']['overall_acc_pct']:.1f}% us={synth_r['val_unseen_schema']['overall_acc_pct']:.1f}% h3={synth_r['val_unseen_skeleton']['exec_acc_pct']:.1f}% para={synth_r['val_unseen_paraphrase']['overall_acc_pct']:.1f}% | xSy={cs_sy['refused_any_pct']:.1f}% xSp={cs_sp['refused_any_pct']:.1f}%", flush=True)
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # =========================================================================
    # Stage 3: Trained Execution-Aware Beam-8 Candidate Reranker (<3 KB MLP)
    # =========================================================================
    print("\n================ Stage 3: Training Execution-Aware Beam-8 Reranker (<3 KB) ================", flush=True)
    # Load S4_H8_13M_KD as a secondary rollout generator on Spider Train to supply rich hard negatives!
    s4_h8_ckpt = torch.load(ROOT / "checkpoints/h8/S4_H8_13M_KD.pt", map_location=device, weights_only=False)
    s4_h8 = PointerIRModel(PointerIRModelConfig(**s4_h8_ckpt["config"])).to(device)
    s4_h8.load_state_dict(s4_h8_ckpt["state_dict"])
    s4_h8.eval()

    rr_groups = collect_reranker_training_groups(
        [("P3a_H9_GRPO", policy, 3831), ("S4_H8_KD", s4_h8, 1800)],
        spider_train, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, seed=args.seed,
    )
    reranker_mlp, cv_meta = train_reranker_cv_and_final(rr_groups, seed=args.seed)
    rr_path = ckpt_dir / "execution_reranker_h9.json"
    rr_path.write_text(json.dumps(reranker_mlp.to_portable_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"Saved portable ExecutionRerankerMLP ({rr_path.stat().st_size/1024:.2f} KB) to {rr_path}", flush=True)
    results["execution_reranker"] = {"path": str(rr_path), "size_bytes": rr_path.stat().st_size, "params": sum(p.numel() for p in reranker_mlp.parameters()), **cv_meta}

    # Evaluate P3a_H9_GRPO (and P3a_H8_GRPO for direct apples-to-apples comparison!) WITH & WITHOUT Trained Reranker
    print("\n--- Evaluating P3a_H9_GRPO_19M (Greedy / B8 / MBR+NE / Trained Reranker / Orac8) ---", flush=True)
    h9_dev = eval_spider_beam8_full(policy, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids, reranker=reranker_mlp)
    h9_syn = eval_spider_beam8_full(policy, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids, reranker=reranker_mlp)
    print(f"  [P3a_H9_GRPO] Spider Dev (n=583): Greedy={h9_dev['greedy_ex_pct']}% | B8={h9_dev['beam8_top1_ex_pct']}% | MBR+NE={h9_dev['mbr_ne_ex_pct']}% | Reranker={h9_dev['learned_reranker_ex_pct']}% (p150={h9_dev['paired_150']['learned_reranker_ex_pct']}%, Orac8={h9_dev['oracle_beam8_ex_pct']}%)", flush=True)
    print(f"  [P3a_H9_GRPO] Spider-Syn (n=570): Greedy={h9_syn['greedy_ex_pct']}% | B8={h9_syn['beam8_top1_ex_pct']}% | MBR+NE={h9_syn['mbr_ne_ex_pct']}% | Reranker={h9_syn['learned_reranker_ex_pct']}% (p150={h9_syn['paired_150']['learned_reranker_ex_pct']}%, Orac8={h9_syn['oracle_beam8_ex_pct']}%)", flush=True)
    results["models"]["P3a_H9_GRPO_19M"]["spider_dev"] = h9_dev
    results["models"]["P3a_H9_GRPO_19M"]["spider_syn"] = h9_syn

    # Also test the same <3 KB reranker on P3a_H8_GRPO to isolate Reranker gain vs Expanded-Corpus gain!
    print("\n--- Evaluating P3a_H8_GRPO_19M + Trained Reranker (Ablation) ---", flush=True)
    h8_ckpt = torch.load(ROOT / "checkpoints/h8/P3a_H8_GRPO_19M.pt", map_location=device, weights_only=False)
    p3a_h8 = PointerIRModel(PointerIRModelConfig(**h8_ckpt["config"])).to(device)
    p3a_h8.load_state_dict(h8_ckpt["state_dict"])
    h8_dev = eval_spider_beam8_full(p3a_h8, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids, reranker=reranker_mlp)
    h8_syn = eval_spider_beam8_full(p3a_h8, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids, reranker=reranker_mlp)
    print(f"  [P3a_H8_GRPO + RR] Spider Dev: B8={h8_dev['beam8_top1_ex_pct']}% | MBR+NE={h8_dev['mbr_ne_ex_pct']}% | Reranker={h8_dev['learned_reranker_ex_pct']}% (p150={h8_dev['paired_150']['learned_reranker_ex_pct']}%, Orac8={h8_dev['oracle_beam8_ex_pct']}%)", flush=True)
    print(f"  [P3a_H8_GRPO + RR] Spider-Syn: B8={h8_syn['beam8_top1_ex_pct']}% | MBR+NE={h8_syn['mbr_ne_ex_pct']}% | Reranker={h8_syn['learned_reranker_ex_pct']}% (p150={h8_syn['paired_150']['learned_reranker_ex_pct']}%, Orac8={h8_syn['oracle_beam8_ex_pct']}%)", flush=True)
    results["models"]["P3a_H8_GRPO_with_Reranker"] = {"spider_dev": h8_dev, "spider_syn": h8_syn}

    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved complete Phase 6 (H9) results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
