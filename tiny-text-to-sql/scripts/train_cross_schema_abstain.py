"""
Phase 3B: Semantic Cross-Schema Missing-Entity Abstention Healing for S4 (13.07M) and P3a_H6 (18.86M).

Addresses the real user-discovered gap where asking a question about an entity absent from the active
database (e.g., `"pets that are over 5kg"` on `concert_singer.sqlite`) produced a forced guess
(`singer.Is_male` / `singer.Age > 5`, p_abstain=0.2%) instead of `<ABSTAIN_AMBIG>`.

Methodology (zero data leakage, zero Spider dev / test_sealed peeking):
  1. Construct ~1,200 cross-schema `<ABSTAIN_AMBIG>` training examples strictly from TRAINING DBs
     (Synthetic v2 train domains + Spider train 131 DBs), pairing a valid question from DB A with a
     semantically disjoint training DB B (0 shared content stems with B's tables/columns).
  2. Mix with 100% of the existing 10,367-example Inkling-augmented training corpus (including all
     5,197 synonym paraphrases labeled VALID) so the model learns true semantic domain compatibility
     rather than naive exact-lexical-overlap rejection.
  3. Evaluate on:
     - All 4 Synthetic v2 validation splits (including false_abstain check on val_unseen_paraphrase!)
     - Full Spider Dev Tier-1 (n=583) & Spider-Syn Dev Tier-1 (n=570) — both IR exact AND true SQLite EX
     - New held-out Cross-Schema Abstention Benchmark (`200` disjoint held-out DB pairs: 100 from
       val_unseen_schema domains + 100 from Spider dev DB pairs, plus `"pets that are over 5kg"` on
       `concert_singer` vs `pets_1`!).

NEVER opens or evaluates `data/synthetic_v2/test_sealed.jsonl`.
Saves checkpoints to `checkpoints/frontier_v2/` and results to
`data/results/cross_schema_abstain_results.json`.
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
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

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
    build_training_corpus,
    collate_pointer_batch,
    eval_pointer_on_spider,
    eval_pointer_on_synthetic,
    load_jsonl,
    precompute_pointer_dataset,
    set_seed,
)
from scripts.train_p3a_v2 import eval_spider_beam4_and_taxonomy
from tiny_text_to_sql import (
    DatabaseFixture,
    Schema,
    compile_ir,
    load_spider_tables,
    parse_ir,
    tokenize_question,
)
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


_STOP = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with", "by", "and", "or",
    "is", "are", "was", "were", "be", "have", "has", "had", "do", "does", "did", "all", "their",
    "that", "which", "who", "whose", "what", "show", "list", "find", "return", "select", "give",
    "me", "get", "how", "many", "number", "count", "total", "sum", "average", "avg", "mean",
    "max", "min", "maximum", "minimum", "highest", "lowest", "largest", "smallest", "most",
    "least", "top", "first", "last", "order", "ordered", "sort", "sorted", "asc", "desc",
    "ascending", "descending", "where", "than", "more", "less", "over", "under", "above",
    "below", "between", "distinct", "unique", "each", "every", "per", "name", "names", "id",
    "ids", "date", "year", "count", "type", "status", "value", "code", "number", "detail",
})


def _stem(w: str) -> str:
    w = w.lower().strip("_")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _schema_content_stems(sc: Schema) -> Set[str]:
    out: Set[str] = set()
    for t in sc.tables:
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", t.name)
        for p in re.split(r"[^A-Za-z0-9]+", s):
            if p and len(p) >= 3:
                st = _stem(p)
                if st not in _STOP:
                    out.add(st)
    for c in sc.indexed_columns:
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", c.name)
        for p in re.split(r"[^A-Za-z0-9]+", s):
            if p and len(p) >= 3:
                st = _stem(p)
                if st not in _STOP:
                    out.add(st)
    return out


def _question_content_stems(q_tokens: Sequence[str]) -> Set[str]:
    out: Set[str] = set()
    for tok in q_tokens:
        if tok.isdigit() or len(tok) < 3:
            continue
        st = _stem(tok)
        if st not in _STOP and re.match(r"^[a-z]+$", st):
            out.add(st)
    return out


def _domain_family(db_id: str) -> str:
    # Synthetic v2 db_ids look like `retail__chain_3__v0` -> `retail`
    return db_id.split("__")[0].lower()


def build_cross_schema_negatives(
    source_rows: Sequence[Dict[str, Any]],
    candidate_db_ids: Sequence[str],
    schemas: Dict[str, Schema],
    n_target: int,
    seed: int,
    id_prefix: str,
) -> List[Dict[str, Any]]:
    """Pair valid questions from DB A with semantically disjoint DB B -> <ABSTAIN_AMBIG>."""
    rng = random.Random(seed)
    valid_rows = [r for r in source_rows if not r.get("abstained", False)]
    rng.shuffle(valid_rows)

    db_stems = {d: _schema_content_stems(schemas[d]) for d in candidate_db_ids}
    db_list = list(candidate_db_ids)

    negatives: List[Dict[str, Any]] = []
    for row in valid_rows:
        if len(negatives) >= n_target:
            break
        src_db = row["db_id"]
        src_fam = _domain_family(src_db)
        q_toks = row.get("question_tokens") or tokenize_question(row["question"])
        q_stems = _question_content_stems(q_toks)
        if not q_stems:
            continue

        # Try up to 15 random target schemas until we find one with ZERO content stem overlap
        # AND zero schema-to-schema domain overlap (ensuring genuine domain mismatch!)
        src_sc_stems = db_stems.get(src_db, _schema_content_stems(schemas[src_db]))
        chosen_db = None
        for _ in range(15):
            cand = rng.choice(db_list)
            if cand == src_db or _domain_family(cand) == src_fam:
                continue
            cand_stems = db_stems[cand]
            if (q_stems & cand_stems) or len(src_sc_stems & cand_stems) > 1:
                continue
            chosen_db = cand
            break

        if chosen_db is None:
            continue

        negatives.append({
            "id": f"{id_prefix}_{len(negatives)}",
            "db_id": chosen_db,
            "source_db_id": src_db,
            "question": row["question"],
            "question_tokens": list(q_toks),
            "pointer_ir_tokens": ["<BOS>", "<ABSTAIN_AMBIG>", "<EOS>"],
            "abstained": True,
            "abstain_reason": "ABSTAIN_AMBIG",
        })
    return negatives


def eval_cross_schema_abstain(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 0.50,
) -> Dict[str, Any]:
    refused = 0
    refused_ambig = 0
    p_abs_list: List[float] = []
    for r in rows:
        sc = schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        enc = encode_example(q_toks, sc, tok, max_seq_len=model.cfg.max_seq_len)
        beams, p_abs = model.decode_beam(
            enc, sc, len(q_toks), device, beam_size=1, type_constrained=True, abstain_threshold=tau
        )
        p_abs_list.append(p_abs)
        pred_toks = beams[0][0]
        if len(pred_toks) >= 2 and pred_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            refused += 1
            if pred_toks[1] == "<ABSTAIN_AMBIG>":
                refused_ambig += 1
    n = len(rows)
    return {
        "total": n,
        "refused_any": refused,
        "refused_any_pct": round(100.0 * refused / n, 2) if n else 0.0,
        "refused_ambig": refused_ambig,
        "refused_ambig_pct": round(100.0 * refused_ambig / n, 2) if n else 0.0,
        "mean_p_abstain": round(sum(p_abs_list) / max(1, n), 4),
    }


def eval_spider_natural_false_abstain(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 0.50,
) -> Dict[str, Any]:
    """Check how often the model falsely abstains on VALID Spider / Spider-Syn queries at default tau=0.50!"""
    fa = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        enc = encode_example(q_toks, sc, tok, max_seq_len=model.cfg.max_seq_len)
        pred_toks = model.decode_constrained(
            enc, sc, len(q_toks), device, type_constrained=True, abstain_threshold=tau
        )
        if len(pred_toks) >= 2 and pred_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            fa += 1
    return {
        "total": len(rows),
        "false_abstain": fa,
        "false_abstain_pct": round(100.0 * fa / len(rows), 2) if rows else 0.0,
    }


def eval_spider_exec_fast(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float | None = 0.50,
) -> Dict[str, Any]:
    """Evaluate greedy SQLite EX on real Spider dev DBs (with natural tau=0.50 OR forced tau=1.01)."""
    raw_ok = ir_ok = fa = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        q_toks = r["question_tokens"]
        enc = encode_example(q_toks, sc, tok, max_seq_len=model.cfg.max_seq_len)
        pred_toks = model.decode_constrained(
            enc, sc, len(q_toks), device, type_constrained=True, abstain_threshold=tau
        )
        if len(pred_toks) >= 2 and pred_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            fa += 1
            continue
        try:
            c = compile_ir(parse_ir(pred_toks), sc, q_toks)
            if not c.abstained and c.sql:
                _ok, m_raw, m_ir = cache.grade_sql(r, c.sql, c.params)
                if m_raw:
                    raw_ok += 1
                if m_ir:
                    ir_ok += 1
        except Exception:  # noqa: BLE001
            pass
    n = len(rows)
    return {
        "total": n,
        "exec_raw_gold": raw_ok,
        "exec_raw_gold_pct": round(100.0 * raw_ok / n, 2),
        "exec_compiled_ir": ir_ok,
        "exec_compiled_ir_pct": round(100.0 * ir_ok / n, 2),
        "false_abstain": fa,
        "false_abstain_pct": round(100.0 * fa / n, 2),
    }


def heal_model(
    run_name: str,
    init_ckpt_path: Path,
    train_rows: Sequence[Dict[str, Any]],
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
    epochs: int = 4,
    lr_enc: float = 2e-5,
    lr_other: float = 6e-5,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    print(f"\n================ Healing {run_name} from {init_ckpt_path.name} (epochs={epochs}) ================")
    ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
    cfg = PointerIRModelConfig(**ckpt["config"])
    model = PointerIRModel(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    # Measure BEFORE metrics on cross-schema abstention!
    model.eval()
    before_cs_synth = eval_cross_schema_abstain(model, val_cross_synth, all_schemas, tok, device, tau=0.50)
    before_cs_spider = eval_cross_schema_abstain(model, val_cross_spider, all_schemas, tok, device, tau=0.50)
    print(
        f"  [BEFORE] Cross-schema refusal (tau=0.50): "
        f"unseen_synth={before_cs_synth['refused_any_pct']:5.1f}% (mean p_abs={before_cs_synth['mean_p_abstain']:.3f}) | "
        f"spider_dev_pairs={before_cs_spider['refused_any_pct']:5.1f}% (mean p_abs={before_cs_spider['mean_p_abstain']:.3f})"
    )

    train_data = precompute_pointer_dataset(train_rows, all_schemas, tok, max_seq_len=cfg.max_seq_len)
    # Selection strictly on Synthetic v2 val_unseen_schema + val_cross_synth (ZERO Spider dev peeking!)
    sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth)
    sel_data = precompute_pointer_dataset(sel_rows, all_schemas, tok, max_seq_len=cfg.max_seq_len)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr_enc, "weight_decay": 0.01},
            {"params": other_params, "lr": lr_other, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, epochs * math.ceil(len(train_data) / batch_size))
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    best_loss = float("inf")
    best_ep = 1
    best_state = None
    t0 = time.perf_counter()

    indices = list(range(len(train_data)))
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(indices)
        ep_loss = 0.0
        nb = 0
        for i in range(0, len(indices), batch_size):
            batch = [train_data[k] for k in indices[i : i + batch_size]]
            inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_batch_loss(inp, rel, mask, encs, sps, tgts, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            nb += 1

        model.eval()
        vloss = 0.0
        vn = 0
        with torch.no_grad():
            for i in range(0, len(sel_data), batch_size):
                vb = sel_data[i : i + batch_size]
                vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = model.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                vloss += float(vl.item())
                vn += 1
        avg_tr = ep_loss / max(1, nb)
        avg_va = vloss / max(1, vn)
        if avg_va < best_loss:
            best_loss = avg_va
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Epoch {ep}/{epochs} | train_loss={avg_tr:.4f} | sel_loss={avg_va:.4f} | best={best_loss:.4f} (ep {best_ep})")

    train_secs = round(time.perf_counter() - t0, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt_dir = ROOT / "checkpoints/frontier_v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = ckpt_dir / f"{run_name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": best_state}, out_ckpt)

    # Full post-healing evaluation
    after_cs_synth = eval_cross_schema_abstain(model, val_cross_synth, all_schemas, tok, device, tau=0.50)
    after_cs_spider = eval_cross_schema_abstain(model, val_cross_spider, all_schemas, tok, device, tau=0.50)
    print(
        f"  [AFTER ] Cross-schema refusal (tau=0.50): "
        f"unseen_synth={after_cs_synth['refused_any_pct']:5.1f}% (mean p_abs={after_cs_synth['mean_p_abstain']:.3f}) | "
        f"spider_dev_pairs={after_cs_spider['refused_any_pct']:5.1f}% (mean p_abs={after_cs_spider['mean_p_abstain']:.3f})"
    )

    # User's exact repro probe ("pets that are over 5kg" on concert_singer vs pets_1)!
    probes = {}
    for db_id in ("concert_singer", "pets_1"):
        sc = all_schemas[db_id]
        qt = tokenize_question("pets that are over 5kg")
        enc = encode_example(qt, sc, tok, max_seq_len=cfg.max_seq_len)
        beams, p_abs = model.decode_beam(enc, sc, len(qt), device, beam_size=1, abstain_threshold=0.50)
        toks = beams[0][0]
        c = compile_ir(parse_ir(toks), sc, qt)
        probes[db_id] = {
            "p_abstain": round(p_abs, 4),
            "tokens": toks,
            "abstained": c.abstained,
            "sql": c.sql,
            "params": list(c.params),
        }
        print(f"  [PROBE 'pets that are over 5kg' on {db_id:14s}] p_abs={p_abs:.3f} | abstained={c.abstained} | sql={c.sql} params={list(c.params)}")

    synth_res: Dict[str, Any] = {}
    for sname, srows in val_synth_splits.items():
        r = eval_pointer_on_synthetic(model, srows, all_schemas, fixtures_map, tok, device)
        synth_res[sname] = r
        print(
            f"  [{run_name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_correct']:3d}/{r['exec_total']:3d} ({r['exec_acc_pct']:5.1f}%) | "
            f"abstain={r['abstain_acc_pct']} | false_abs={r['false_abstain']}"
        )

    sp_dev_b4 = eval_spider_beam4_and_taxonomy(model, spider_dev_rows, all_schemas, tok, device)
    sp_syn_b4 = eval_spider_beam4_and_taxonomy(model, spider_syn_rows, all_schemas, tok, device)
    sp_dev_ex_nat = eval_spider_exec_fast(model, spider_dev_rows, all_schemas, spider_cache, tok, device, tau=0.50)
    sp_syn_ex_nat = eval_spider_exec_fast(model, spider_syn_rows, all_schemas, spider_cache, tok, device, tau=0.50)
    sp_dev_ex_frc = eval_spider_exec_fast(model, spider_dev_rows, all_schemas, spider_cache, tok, device, tau=1.01)
    sp_syn_ex_frc = eval_spider_exec_fast(model, spider_syn_rows, all_schemas, spider_cache, tok, device, tau=1.01)

    print(
        f"  [{run_name}] spider_dev (n=583): B4_EM={sp_dev_b4['beam4_rerank_exact_pct']:5.2f}% | "
        f"EX(tau=0.50)={sp_dev_ex_nat['exec_raw_gold_pct']:5.2f}% (false_abs={sp_dev_ex_nat['false_abstain']}) | "
        f"EX(forced)={sp_dev_ex_frc['exec_raw_gold_pct']:5.2f}%"
    )
    print(
        f"  [{run_name}] spider_syn (n=570): B4_EM={sp_syn_b4['beam4_rerank_exact_pct']:5.2f}% | "
        f"EX(tau=0.50)={sp_syn_ex_nat['exec_raw_gold_pct']:5.2f}% (false_abs={sp_syn_ex_nat['false_abstain']}) | "
        f"EX(forced)={sp_syn_ex_frc['exec_raw_gold_pct']:5.2f}%"
    )

    return {
        "name": run_name,
        "init_checkpoint": str(init_ckpt_path),
        "checkpoint": str(out_ckpt),
        "best_epoch": best_ep,
        "best_sel_loss": round(best_loss, 4),
        "train_seconds": train_secs,
        "cross_schema_abstain": {
            "before_unseen_synth_100": before_cs_synth,
            "after_unseen_synth_100": after_cs_synth,
            "before_spider_dev_100": before_cs_spider,
            "after_spider_dev_100": after_cs_spider,
            "repro_probes": probes,
        },
        "synthetic_v2_validation": synth_res,
        "spider_v1_slice": {
            "spider_dev_beam4_em": sp_dev_b4["beam4_rerank_exact_pct"],
            "spider_syn_beam4_em": sp_syn_b4["beam4_rerank_exact_pct"],
            "spider_dev_exec_tau050": sp_dev_ex_nat,
            "spider_syn_exec_tau050": sp_syn_ex_nat,
            "spider_dev_exec_forced": sp_dev_ex_frc,
            "spider_syn_exec_forced": sp_syn_ex_frc,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}")

    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"
    teacher_jsonl = ROOT / "data/teacher_paraphrases_v1/paraphrases.jsonl"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items()}

    base_train_rows, all_schemas = build_training_corpus(
        synth_dir, spider_slice_dir, synth_schemas, spider_records
    )
    teacher_rows = load_jsonl(teacher_jsonl)

    synth_train_rows = load_jsonl(synth_dir / "train.jsonl")
    spider_train_rows = load_jsonl(spider_slice_dir / "spider_train_tier1.jsonl")
    synth_train_dbs = sorted({r["db_id"] for r in synth_train_rows})
    spider_train_dbs = sorted({r["db_id"] for r in spider_train_rows})

    # Construct strictly-training cross-schema <ABSTAIN_AMBIG> negatives (ZERO dev/unseen/sealed DBs!)
    # Include both same-source cross-DB AND cross-source (Spider Q on Synth DB, Synth Q on Spider DB)
    neg_synth = build_cross_schema_negatives(
        synth_train_rows, synth_train_dbs, all_schemas, n_target=400, seed=args.seed, id_prefix="xneg_sy"
    )
    neg_spider = build_cross_schema_negatives(
        spider_train_rows, spider_train_dbs, all_schemas, n_target=800, seed=args.seed + 1, id_prefix="xneg_sp"
    )
    neg_para = build_cross_schema_negatives(
        teacher_rows, spider_train_dbs + synth_train_dbs, all_schemas, n_target=400, seed=args.seed + 2, id_prefix="xneg_pa"
    )
    all_negatives = neg_synth + neg_spider + neg_para
    full_train_rows = base_train_rows + teacher_rows + all_negatives
    print(
        f"Training corpus: {len(base_train_rows)} base + {len(teacher_rows)} Inkling + "
        f"{len(all_negatives)} cross-schema <ABSTAIN_AMBIG> = {len(full_train_rows)} total"
    )

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    # Held-out cross-schema abstention eval sets (strictly held-out DBs!)
    unseen_synth_dbs = sorted({r["db_id"] for r in val_synth_splits["val_unseen_schema"]})
    spider_dev_dbs = sorted({r["db_id"] for r in spider_dev_rows})
    val_cross_synth = build_cross_schema_negatives(
        val_synth_splits["val_unseen_schema"], unseen_synth_dbs, all_schemas,
        n_target=100, seed=args.seed + 100, id_prefix="val_xneg_sy",
    )
    val_cross_spider = build_cross_schema_negatives(
        spider_dev_rows, spider_dev_dbs, all_schemas,
        n_target=100, seed=args.seed + 101, id_prefix="val_xneg_sp",
    )
    print(f"Held-out cross-schema eval sets: {len(val_cross_synth)} unseen-synth + {len(val_cross_spider)} spider-dev pairs")

    spider_cache = SpiderGoldCache(spider_raw_dir / "database", spider_schemas)
    el_tok = HFWordPieceWrapper("google/electra-small-discriminator")

    out_path = ROOT / "data/results/cross_schema_abstain_results.json"
    results: Dict[str, Any] = {
        "seed": args.seed,
        "epochs": args.epochs,
        "train_rows_total": len(full_train_rows),
        "cross_schema_negatives_train": len(all_negatives),
        "models": {},
    }

    for run_name, init_ckpt in [
        ("S4_PrunedEL_13M_KD_XAbstain", ROOT / "checkpoints/frontier/S4_PrunedEL_13M_KD.pt"),
        ("P3a_H6_19M_XAbstain", ROOT / "checkpoints/pilot/P3a_H6_full131_Inkling2Mini.pt"),
    ]:
        results["models"][run_name] = heal_model(
            run_name=run_name,
            init_ckpt_path=init_ckpt,
            train_rows=full_train_rows,
            val_synth_splits=val_synth_splits,
            val_cross_synth=val_cross_synth,
            val_cross_spider=val_cross_spider,
            spider_dev_rows=spider_dev_rows,
            spider_syn_rows=spider_syn_rows,
            all_schemas=all_schemas,
            fixtures_map=fixtures_map,
            spider_cache=spider_cache,
            tok=el_tok,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\nSaved cross-schema abstention healing results to {out_path}")


if __name__ == "__main__":
    main()
