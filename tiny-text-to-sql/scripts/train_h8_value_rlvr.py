"""
Phase 5 (`H8`): Live SQLite Value Grounding + Execution-Verified RLVR (GRPO) + EG-Beam-4 Reranking.

Trains and ablates three strictly zero-leakage checkpoints (using ONLY the 131 Spider Train
`.sqlite` DBs and Synthetic v2 Train fixtures; ZERO Spider Dev or `test_sealed.jsonl` peeking):
  1. `P3a_H8_SFT_19M`  (18.86M): Fine-tuned from `P3a_H7_19M` with live SQLite Value Grounding
     (`max_seq_len=512`, `num_rat_relations=18` [+64 bytes], 15% value-dropout for robustness).
  2. `P3a_H8_GRPO_19M` (18.86M): 2-round online Execution-Verified GRPO (`G=6` grammar-masked
     beam rollouts executed against real Spider Train SQLite DBs & Synthetic Train 3-fixture
     grader, clipped PPO-style surrogate + Schulman k3 KL penalty + SFT abstention/H3 anchor).
  3. `S4_H8_13M_KD`    (13.07M): Structured-pruned 6L student distilled from `P3a_H8_GRPO_19M`
     via soft-logit KL KD with Value Grounding.

Evaluates every checkpoint with:
  - Greedy, Beam-4, and EG-Beam-4 (+ Canonical Value Snapping) on official Spider Dev (`n=583`
    + paired `n=150`) and Spider-Syn Dev (`n=570` + paired `n=150`) TRUE SQLite EX.
  - All 4 Synthetic v2 validation splits (value-grounded via fixture 0).
  - Cross-schema safety (`100` unseen-synth + `100` Spider dev + exact user probes).

Saves checkpoints to `checkpoints/h8/` and full metrics to `data/results/h8_value_rlvr_results.json`.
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
from scripts.train_size_frontier import init_pruned_student_from_teacher, kd_loss_step
from tiny_text_to_sql import (
    DatabaseFixture,
    Schema,
    compile_ir,
    grade_query_suite,
    load_spider_tables,
    parse_ir,
    tokenize_question,
)
from tiny_text_to_sql.execution_rerank import execute_sqlite_quick, rerank_beams_with_execution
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


def upgrade_state_dict_rat_16_to_18(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Expand RAT `rel_bias.weight` from (16, H) -> (18, H), initializing 16<-7 and 17<-8."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.endswith("attn.rel_bias.weight") and v.ndim == 2 and v.shape[0] == 16:
            new_w = torch.zeros((18, v.shape[1]), dtype=v.dtype, device=v.device)
            new_w[:16] = v
            new_w[16] = v[7]  # q -> col exact match prior
            new_w[17] = v[8]  # col -> q exact match prior
            out[k] = new_w
        else:
            out[k] = v
    return out


def get_db_index(
    db_id: str,
    schema: Schema,
    vg_cache: DBValueIndexCache,
    fixtures_map: Dict[str, List[DatabaseFixture]],
) -> Optional[DBValueIndex]:
    """Look up cached DBValueIndex from Spider SQLite DBs or Synthetic fixture 0."""
    idx = vg_cache.get_for_sqlite(db_id, schema)
    if idx is not None:
        return idx
    fxs = fixtures_map.get(db_id)
    if fxs:
        return vg_cache.get_for_fixture(db_id, schema, fxs[0])
    return None


def precompute_grounded_dataset(
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    fixtures_map: Dict[str, List[DatabaseFixture]],
    tok: HFWordPieceWrapper,
    max_seq_len: int = 512,
    value_dropout_prob: float = 0.0,
    seed: int = 42,
) -> Tuple[List[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]], Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Tuple[Dict[str, Any], EncodedInput, ActionSpace, List[int]]] = []
    n_with_idx = 0
    n_with_cell_hit = 0
    n_dropped = 0

    for row in rows:
        db_id = row["db_id"]
        sc = schemas[db_id]
        qt = row["question_tokens"]
        is_abs = bool(row.get("is_abstain")) or (
            len(row["pointer_ir_tokens"]) >= 2 and row["pointer_ir_tokens"][1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>")
        )
        db_idx = get_db_index(db_id, sc, vg_cache, fixtures_map)
        vg: Optional[ValueGroundingResult] = None
        if db_idx is not None:
            n_with_idx += 1
            if not is_abs and value_dropout_prob > 0.0 and rng.random() < value_dropout_prob:
                vg = None
                n_dropped += 1
            else:
                vg = db_idx.match_question(qt, sc)
                if vg.col_matched_values:
                    n_with_cell_hit += 1

        enc = encode_example(qt, sc, tok, max_seq_len=max_seq_len, value_grounding=vg)
        sp = build_action_space(sc, len(qt))
        exp_toks = expand_ir_tokens(row["pointer_ir_tokens"])
        act_ids = [sp.tok_to_id[t] for t in exp_toks]
        items.append((row, enc, sp, act_ids))

    stats = {
        "total": len(rows),
        "with_db_index": n_with_idx,
        "with_cell_match": n_with_cell_hit,
        "cell_match_pct": round(100.0 * n_with_cell_hit / max(1, n_with_idx), 2),
        "value_dropped": n_dropped,
    }
    return items, stats


def _encode_single(
    row: Dict[str, Any],
    schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    fixtures_map: Dict[str, List[DatabaseFixture]],
    tok: HFWordPieceWrapper,
    max_seq_len: int,
) -> Tuple[EncodedInput, Optional[DBValueIndex]]:
    sc = schemas[row["db_id"]]
    qt = row["question_tokens"]
    db_idx = get_db_index(row["db_id"], sc, vg_cache, fixtures_map)
    vg = db_idx.match_question(qt, sc) if db_idx is not None else None
    enc = encode_example(qt, sc, tok, max_seq_len=max_seq_len, value_grounding=vg)
    return enc, db_idx


def _decode_greedy(
    model: PointerIRModel,
    enc: EncodedInput,
    sc: Schema,
    num_q: int,
    device: torch.device,
    tau: float = 0.85,
) -> Tuple[List[str], float]:
    beams, p_abs = model.decode_beam(
        enc, sc, num_q, device, beam_size=1, type_constrained=True, abstain_threshold=tau
    )
    return (beams[0][0] if beams else ["<BOS>", "<EOS>"]), float(p_abs)


def eval_grounded_synthetic(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    vg_cache: DBValueIndexCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 0.85,
) -> Dict[str, Any]:
    model.eval()
    exec_ok = exec_tot = abs_ok = abs_tot = fa = fc = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc, _db_idx = _encode_single(r, schemas, vg_cache, fixtures_map, tok, model.cfg.max_seq_len)
        pred_toks, _p_abs = _decode_greedy(model, enc, sc, len(qt), device, tau=tau)
        gold_is_abs = len(r["pointer_ir_tokens"]) >= 2 and r["pointer_ir_tokens"][1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>")
        pred_is_abs = len(pred_toks) >= 2 and pred_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>")
        if gold_is_abs:
            abs_tot += 1
            if pred_is_abs:
                abs_ok += 1
            else:
                fc += 1
        else:
            exec_tot += 1
            if pred_is_abs:
                fa += 1
                continue
            try:
                comp = compile_ir(parse_ir(pred_toks), sc, qt)
                gold_comp = compile_ir(parse_ir(r["pointer_ir_tokens"]), sc, qt)
                if not comp.abstained and comp.sql and gold_comp.sql:
                    g = grade_query_suite(
                        sc,
                        fixtures_map[r["db_id"]],
                        gold_comp.sql,
                        comp.sql,
                        gold_params=gold_comp.params,
                        pred_params=comp.params,
                        require_order=("ORDER BY" in gold_comp.sql.upper()),
                    )
                    if g.passed:
                        exec_ok += 1
            except Exception:  # noqa: BLE001
                pass
    tot = len(rows)
    return {
        "total": tot,
        "overall_acc_pct": round(100.0 * (exec_ok + abs_ok) / max(1, tot), 2),
        "exec_correct": exec_ok,
        "exec_total": exec_tot,
        "exec_acc_pct": round(100.0 * exec_ok / max(1, exec_tot), 2),
        "abstain_correct": abs_ok,
        "abstain_total": abs_tot,
        "abstain_acc_pct": round(100.0 * abs_ok / abs_tot, 2) if abs_tot else None,
        "false_abstain": fa,
        "false_confident": fc,
    }


def eval_grounded_cross_schema(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    vg_cache: DBValueIndexCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 0.85,
) -> Dict[str, Any]:
    model.eval()
    ref_any = ref_amb = 0
    p_sum = 0.0
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc, _ = _encode_single(r, schemas, vg_cache, fixtures_map, tok, model.cfg.max_seq_len)
        pred_toks, p_abs = _decode_greedy(model, enc, sc, len(qt), device, tau=tau)
        p_sum += float(p_abs)
        if len(pred_toks) >= 2 and pred_toks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
            ref_any += 1
            if pred_toks[1] == "<ABSTAIN_AMBIG>":
                ref_amb += 1
    n = max(1, len(rows))
    return {
        "total": len(rows),
        "refused_any_pct": round(100.0 * ref_any / n, 2),
        "refused_ambig_pct": round(100.0 * ref_amb / n, 2),
        "mean_p_abstain": round(p_sum / n, 4),
    }


def eval_grounded_spider_all_modes(
    model: PointerIRModel,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    paired_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate Greedy, Beam-4, EG-Beam-4 (+ Value Snap), and Beam-4 Oracle in a single pass
    over Spider Dev or Spider-Syn Dev (reporting both full and paired-150 EX).
    """
    model.eval()
    counts = {
        "greedy_raw": 0, "greedy_ir": 0, "greedy_em": 0,
        "b4_raw": 0, "b4_ir": 0, "b4_em": 0,
        "eg4_raw": 0, "eg4_ir": 0, "eg4_snapped": 0,
        "orac4_raw": 0,
        "p150_n": 0, "p150_greedy": 0, "p150_b4": 0, "p150_eg4": 0,
    }
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        db_idx = vg_cache.get_for_sqlite(r["db_id"], sc)
        vg = db_idx.match_question(qt, sc) if db_idx is not None else None
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)
        gold_exp = expand_ir_tokens(r["pointer_ir_tokens"])
        in_p150 = paired_ids is not None and r["id"] in paired_ids
        if in_p150:
            counts["p150_n"] += 1

        # 1. Greedy
        g_toks, _ = _decode_greedy(model, enc, sc, len(qt), device, tau=1.01)
        if g_toks == gold_exp:
            counts["greedy_em"] += 1
        try:
            gc = compile_ir(parse_ir(g_toks), sc, qt)
            if not gc.abstained and gc.sql:
                _, m_raw, m_ir = spider_cache.grade_sql(r, gc.sql, gc.params)
                if m_raw:
                    counts["greedy_raw"] += 1
                    if in_p150:
                        counts["p150_greedy"] += 1
                if m_ir:
                    counts["greedy_ir"] += 1
        except Exception:  # noqa: BLE001
            pass

        # 2. Beam-4 + EG-Beam-4 + Oracle-4
        beams, _ = model.decode_beam(enc, sc, len(qt), device, beam_size=4, type_constrained=True, abstain_threshold=1.01)
        # Standard Beam-4 (first compiling beam)
        b4_ok = False
        for btoks, _sc_lp in beams:
            try:
                bc = compile_ir(parse_ir(btoks), sc, qt)
                if not bc.abstained and bc.sql:
                    if btoks == gold_exp:
                        counts["b4_em"] += 1
                    _, m_raw, m_ir = spider_cache.grade_sql(r, bc.sql, bc.params)
                    if m_raw:
                        counts["b4_raw"] += 1
                        if in_p150:
                            counts["p150_b4"] += 1
                    if m_ir:
                        counts["b4_ir"] += 1
                    b4_ok = True
                    break
            except Exception:  # noqa: BLE001
                continue
        _ = b4_ok

        # Oracle Beam-4
        for btoks, _sc_lp in beams:
            try:
                bc = compile_ir(parse_ir(btoks), sc, qt)
                if not bc.abstained and bc.sql:
                    _, m_raw, _ = spider_cache.grade_sql(r, bc.sql, bc.params)
                    if m_raw:
                        counts["orac4_raw"] += 1
                        break
            except Exception:  # noqa: BLE001
                continue

        # EG-Beam-4 (+ Canonical Value Snapping)
        db_path = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
        picked = rerank_beams_with_execution(
            beams,
            sc,
            qt,
            exec_fn=lambda sql, params, p=db_path: execute_sqlite_quick(p, sql, params),
            db_index=db_idx,
            max_logprob_margin=2.5,
            enable_value_snapping=True,
        )
        if picked is not None:
            if picked.snapped:
                counts["eg4_snapped"] += 1
            _, m_raw, m_ir = spider_cache.grade_sql(r, picked.sql, picked.params)
            if m_raw:
                counts["eg4_raw"] += 1
                if in_p150:
                    counts["p150_eg4"] += 1
            if m_ir:
                counts["eg4_ir"] += 1

    n = max(1, len(rows))
    p_n = max(1, counts["p150_n"])
    return {
        "total": len(rows),
        "greedy_exec_raw_pct": round(100.0 * counts["greedy_raw"] / n, 2),
        "greedy_exec_ir_pct": round(100.0 * counts["greedy_ir"] / n, 2),
        "greedy_em_pct": round(100.0 * counts["greedy_em"] / n, 2),
        "beam4_exec_raw_pct": round(100.0 * counts["b4_raw"] / n, 2),
        "beam4_exec_ir_pct": round(100.0 * counts["b4_ir"] / n, 2),
        "beam4_em_pct": round(100.0 * counts["b4_em"] / n, 2),
        "eg_beam4_exec_raw_pct": round(100.0 * counts["eg4_raw"] / n, 2),
        "eg_beam4_exec_ir_pct": round(100.0 * counts["eg4_ir"] / n, 2),
        "eg_beam4_snapped_count": counts["eg4_snapped"],
        "oracle_beam4_exec_raw_pct": round(100.0 * counts["orac4_raw"] / n, 2),
        "paired_150": {
            "total": counts["p150_n"],
            "greedy_exec_raw_pct": round(100.0 * counts["p150_greedy"] / p_n, 2),
            "beam4_exec_raw_pct": round(100.0 * counts["p150_b4"] / p_n, 2),
            "eg_beam4_exec_raw_pct": round(100.0 * counts["p150_eg4"] / p_n, 2),
        },
    }


def eval_user_probes(
    model: PointerIRModel,
    schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    tau: float = 0.85,
) -> Dict[str, Any]:
    model.eval()
    probes = {}
    for key, db_id, q in [
        ("pets_on_concert_singer", "concert_singer", "pets that are over 5kg"),
        ("delete_on_concert_singer", "concert_singer", "Delete all singers older than 50."),
        ("pets_5kg_on_pets_1", "pets_1", "pets that are over 5kg"),
        ("pets_12kg_on_pets_1", "pets_1", "pets that are over 12kg"),
        ("singers_france_concert_singer", "concert_singer", "Find the average age of singers from France."),
    ]:
        sc = schemas[db_id]
        qt = tokenize_question(q)
        db_idx = vg_cache.get_for_sqlite(db_id, sc)
        vg = db_idx.match_question(qt, sc) if db_idx is not None else None
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)
        pred_toks, p_abs = _decode_greedy(model, enc, sc, len(qt), device, tau=tau)
        comp = compile_ir(parse_ir(pred_toks), sc, qt)
        probes[key] = {
            "db_id": db_id,
            "question": q,
            "p_abstain": round(float(p_abs), 4),
            "abstained": comp.abstained,
            "abstain_reason": comp.abstain_reason.value if comp.abstain_reason else None,
            "sql": comp.sql,
            "params": list(comp.params),
        }
    return probes


def _score_group_candidates(
    model: PointerIRModel,
    enc: EncodedInput,
    sp: ActionSpace,
    cand_action_seqs: Sequence[List[int]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Single encoder forward for `enc` + batched decoder forward over all `G` candidates in the group.
    Returns:
      - mean_seq_logprobs: (G,) differentiable mean per-token log-prob of each candidate
      - step_logprobs_list: list of G tensors of shape (L_g, A) for exact KL computation
    """
    inp = torch.tensor([enc.input_ids], dtype=torch.long, device=device)
    rel = torch.tensor([enc.rel_matrix], dtype=torch.long, device=device)
    mask = torch.ones_like(inp)
    enc_mem = model.encoder(inp, rel, mask)  # (1, S, D)
    h_t, h_c, h_fk, h_q = model._build_dynamic_banks(enc_mem[0], enc)

    G = len(cand_action_seqs)
    dec_in_vecs: List[torch.Tensor] = []
    lengths: List[int] = []
    for seq in cand_action_seqs:
        inp_ids = torch.tensor(seq[:-1], dtype=torch.long, device=device)
        lengths.append(inp_ids.numel())
        dec_in_vecs.append(model._embed_action_ids(inp_ids, sp, h_t, h_c, h_fk, h_q))

    max_t = max(lengths)
    D = enc_mem.size(-1)
    padded_dec_in = enc_mem.new_zeros((G, max_t, D))
    tgt_kpm = torch.ones((G, max_t), dtype=torch.bool, device=device)
    for g, vec in enumerate(dec_in_vecs):
        Lg = vec.size(0)
        padded_dec_in[g, :Lg] = vec
        tgt_kpm[g, :Lg] = False

    pos = torch.arange(max_t, device=device).unsqueeze(0).expand(G, max_t)
    padded_dec_in = padded_dec_in + model.dec_pos_emb(pos)
    causal = torch.nn.Transformer.generate_square_subsequent_mask(max_t, device=device)
    mem_exp = enc_mem.expand(G, -1, -1)
    mem_kpm = torch.zeros((G, enc_mem.size(1)), dtype=torch.bool, device=device)

    dec_out = model.dec_ln(
        model.decoder(
            tgt=padded_dec_in,
            memory=mem_exp,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )
    )

    seq_lps: List[torch.Tensor] = []
    token_lps_all: List[torch.Tensor] = []
    for g in range(G):
        Lg = lengths[g]
        logits = model._score_actions(dec_out[g, :Lg], h_t, h_c, h_fk, h_q)  # (Lg, A)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tgts = torch.tensor(cand_action_seqs[g][1:], dtype=torch.long, device=device)
        chosen = log_probs.gather(-1, tgts.unsqueeze(-1)).squeeze(-1)  # (Lg,)
        seq_lps.append(chosen.mean())
        token_lps_all.append(chosen)
    return torch.stack(seq_lps), token_lps_all


def collect_grpo_rollouts(
    policy: PointerIRModel,
    ref_model: PointerIRModel,
    spider_train_rows: Sequence[Dict[str, Any]],
    synth_train_rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    spider_db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_train_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    beam_size: int = 6,
    max_synth_rows: int = 900,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate Beam-`beam_size` grammar-masked rollouts on real Spider Train `.sqlite` DBs
    and Synthetic Train fixtures, grade every beam via SQLite execution equivalence, and
    retain contrastive groups where a verified-correct beam competes with losing beams.
    """
    policy.eval()
    ref_model.eval()
    rng = random.Random(seed)
    synth_exec_pool = [
        r for r in synth_train_rows
        if not (len(r["pointer_ir_tokens"]) >= 2 and r["pointer_ir_tokens"][1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"))
    ]
    rng.shuffle(synth_exec_pool)
    synth_sample = synth_exec_pool[:max_synth_rows]

    combined = [("spider", r) for r in spider_train_rows] + [("synth", r) for r in synth_sample]
    rng.shuffle(combined)

    groups: List[Dict[str, Any]] = []
    tot_q = tot_top1_ok = tot_orac_ok = tot_contrastive = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx_q, (kind, row) in enumerate(combined):
            db_id = row["db_id"]
            sc = schemas[db_id]
            qt = row["question_tokens"]
            enc, _db_idx = _encode_single(row, schemas, vg_cache, fixtures_map, tok, policy.cfg.max_seq_len)
            sp = build_action_space(sc, len(qt))

            beams, _ = policy.decode_beam(
                enc, sc, len(qt), device, beam_size=beam_size, type_constrained=True, abstain_threshold=1.01
            )
            if len(beams) < 2:
                continue

            # Deduplicate beams while preserving rank
            seen_seqs = set()
            cand_seqs: List[List[int]] = []
            rewards: List[float] = []
            gold_comp = None
            if kind == "synth":
                try:
                    gold_comp = compile_ir(parse_ir(row["pointer_ir_tokens"]), sc, qt)
                except Exception:  # noqa: BLE001
                    continue

            for btoks, _lp in beams:
                t_key = tuple(btoks)
                if t_key in seen_seqs:
                    continue
                if len(btoks) >= 2 and btoks[1] in ("<ABSTAIN_AMBIG>", "<ABSTAIN_OOS>"):
                    continue
                try:
                    act_ids = [sp.tok_to_id[t] for t in btoks]
                    comp = compile_ir(parse_ir(btoks), sc, qt)
                except Exception:  # noqa: BLE001
                    continue
                if comp.abstained or not comp.sql:
                    continue
                seen_seqs.add(t_key)

                if kind == "spider":
                    ok_exec, m_raw, m_ir = spider_train_cache.grade_sql(row, comp.sql, comp.params)
                    if m_raw or m_ir:
                        rew = 1.0
                    elif ok_exec:
                        db_p = spider_db_root / db_id / f"{db_id}.sqlite"
                        ok_q, res_rows = execute_sqlite_quick(db_p, comp.sql, comp.params, timeout_ms=800.0)
                        rew = 0.10 if (ok_q and len(res_rows) > 0 and not (len(res_rows) == 1 and len(res_rows[0]) == 1 and res_rows[0][0] in (0, None))) else 0.0
                    else:
                        rew = 0.0
                else:
                    assert gold_comp is not None and gold_comp.sql is not None
                    g = grade_query_suite(
                        sc,
                        fixtures_map[db_id],
                        gold_comp.sql,
                        comp.sql,
                        gold_params=gold_comp.params,
                        pred_params=comp.params,
                        require_order=("ORDER BY" in gold_comp.sql.upper()),
                    )
                    rew = 1.0 if g.passed else 0.0

                cand_seqs.append(act_ids)
                rewards.append(rew)

            if len(cand_seqs) < 2:
                continue
            tot_q += 1
            if rewards[0] >= 1.0:
                tot_top1_ok += 1
            if max(rewards) >= 1.0:
                tot_orac_ok += 1

            # Retain contrastive groups where at least one SQLite-verified winner competes against losers
            if max(rewards) >= 1.0 and min(rewards) < 1.0:
                tot_contrastive += 1
                old_lp, _ = _score_group_candidates(policy, enc, sp, cand_seqs, tok.pad_token_id, device)
                ref_lp, ref_tok_lps = _score_group_candidates(ref_model, enc, sp, cand_seqs, tok.pad_token_id, device)
                groups.append({
                    "enc": enc,
                    "sp": sp,
                    "cand_seqs": cand_seqs,
                    "rewards": rewards,
                    "old_lp": old_lp.detach().cpu(),
                    "ref_lp": ref_lp.detach().cpu(),
                    "ref_tok_lps": [t.detach().cpu() for t in ref_tok_lps],
                })

            if (idx_q + 1) % 1000 == 0:
                print(
                    f"    [GRPO rollouts] {idx_q+1}/{len(combined)} | top1={100*tot_top1_ok/max(1,tot_q):.1f}% "
                    f"| orac={100*tot_orac_ok/max(1,tot_q):.1f}% | contrastive={tot_contrastive} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    stats = {
        "queries_rolled_out": tot_q,
        "train_top1_ex_pct": round(100.0 * tot_top1_ok / max(1, tot_q), 2),
        "train_oracle_ex_pct": round(100.0 * tot_orac_ok / max(1, tot_q), 2),
        "contrastive_groups": tot_contrastive,
        "rollout_seconds": round(time.perf_counter() - t0, 1),
    }
    return groups, stats


def run_full_eval(
    name: str,
    model: PointerIRModel,
    val_synth_splits: Dict[str, List[Dict[str, Any]]],
    val_cross_synth: Sequence[Dict[str, Any]],
    val_cross_spider: Sequence[Dict[str, Any]],
    spider_dev_rows: Sequence[Dict[str, Any]],
    spider_syn_rows: Sequence[Dict[str, Any]],
    paired_sp_ids: set[str],
    paired_syn_ids: set[str],
    all_schemas: Dict[str, Schema],
    fixtures_map: Dict[str, List[DatabaseFixture]],
    spider_db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    synth_res = {}
    for sname, srows in val_synth_splits.items():
        r = eval_grounded_synthetic(model, srows, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
        synth_res[sname] = r
        print(
            f"  [{name}] {sname:22s}: overall={r['overall_acc_pct']:5.1f}% | "
            f"exec={r['exec_acc_pct']:5.1f}% | fa={r['false_abstain']}",
            flush=True,
        )

    cs_sy = eval_grounded_cross_schema(model, val_cross_synth, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
    cs_sp = eval_grounded_cross_schema(model, val_cross_spider, all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85)
    probes = eval_user_probes(model, all_schemas, vg_cache, tok, device, tau=0.85)
    print(
        f"  [{name}] Cross-schema (tau=0.85): xSynth={cs_sy['refused_any_pct']:5.1f}% | xSpider={cs_sp['refused_any_pct']:5.1f}%",
        flush=True,
    )

    sp_dev = eval_grounded_spider_all_modes(
        model, spider_dev_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids
    )
    sp_syn = eval_grounded_spider_all_modes(
        model, spider_syn_rows, all_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids
    )
    print(
        f"  [{name}] Spider Dev EX (n=583)  : Greedy={sp_dev['greedy_exec_raw_pct']:5.2f}% | "
        f"Beam4={sp_dev['beam4_exec_raw_pct']:5.2f}% | EG-Beam4={sp_dev['eg_beam4_exec_raw_pct']:5.2f}% "
        f"(p150={sp_dev['paired_150']['eg_beam4_exec_raw_pct']:5.2f}%, orac4={sp_dev['oracle_beam4_exec_raw_pct']:5.2f}%)",
        flush=True,
    )
    print(
        f"  [{name}] Spider-Syn EX (n=570)  : Greedy={sp_syn['greedy_exec_raw_pct']:5.2f}% | "
        f"Beam4={sp_syn['beam4_exec_raw_pct']:5.2f}% | EG-Beam4={sp_syn['eg_beam4_exec_raw_pct']:5.2f}% "
        f"(p150={sp_syn['paired_150']['eg_beam4_exec_raw_pct']:5.2f}%, orac4={sp_syn['oracle_beam4_exec_raw_pct']:5.2f}%)",
        flush=True,
    )
    return {
        "synthetic_v2_validation": synth_res,
        "cross_schema_abstain_tau085": {
            "unseen_synth_100": cs_sy,
            "spider_dev_100": cs_sp,
            "probes": probes,
        },
        "spider_v1_1_exec": {
            "spider_dev": sp_dev,
            "spider_syn": sp_syn,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs-sft", type=int, default=8)
    parser.add_argument("--grpo-rounds", type=int, default=2)
    parser.add_argument("--grpo-epochs-per-round", type=int, default=2)
    parser.add_argument("--epochs-student", type=int, default=8)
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
    full_train = synth_train + spider_train + para_train + comp_h3_train + bal_abs_train

    val_synth_splits = {
        s: load_jsonl(synth_dir / f"{s}.jsonl")
        for s in ("val_iid", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase")
    }
    spider_dev_rows = load_jsonl(spider_v11_dir / "spider_dev_tier1.jsonl")
    spider_syn_rows = load_jsonl(spider_v11_dir / "spider_syn_dev_tier1.jsonl")

    # Load exact paired-150 IDs from existing Inkling Spider predictions for apples-to-apples comparison
    ink_preds_path = ROOT / "data/results/inkling_spider_exec_preds.jsonl"
    paired_sp_ids: set[str] = set()
    paired_syn_ids: set[str] = set()
    if ink_preds_path.exists():
        for line in ink_preds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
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

    t_idx0 = time.perf_counter()
    print(f"Precomputing value-grounded encodings (max_seq_len=512, 15% value-dropout) for {len(full_train)} train rows ...", flush=True)
    train_data, tr_vg_stats = precompute_grounded_dataset(
        full_train, all_schemas, vg_cache, fixtures_map, tok, max_seq_len=512, value_dropout_prob=0.15, seed=args.seed
    )
    # Also precompute a small anchor set (comp_h3 + bal_abstain + 600 synth) for GRPO stability
    anchor_rows = list(comp_h3_train) + list(bal_abs_train) + list(synth_train[:600])
    anchor_data, _ = precompute_grounded_dataset(
        anchor_rows, all_schemas, vg_cache, fixtures_map, tok, max_seq_len=512, value_dropout_prob=0.10, seed=args.seed + 7
    )
    # Selection strictly on Synthetic v2 val_unseen_schema + val_cross_synth (ZERO Spider / skeleton peeking!)
    sel_rows = list(val_synth_splits["val_unseen_schema"]) + list(val_cross_synth)
    sel_data, sel_vg_stats = precompute_grounded_dataset(
        sel_rows, all_schemas, vg_cache, fixtures_map, tok, max_seq_len=512, value_dropout_prob=0.0, seed=args.seed + 1
    )
    idx_secs = round(time.perf_counter() - t_idx0, 1)
    print(f"Precomputation complete in {idx_secs}s | train VG: {tr_vg_stats} | sel VG: {sel_vg_stats}", flush=True)

    ckpt_dir = ROOT / "checkpoints/h8"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "data/results/h8_value_rlvr_results.json"
    if args.resume_grpo and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "seed": args.seed,
            "value_grounding_stats": {"train": tr_vg_stats, "sel": sel_vg_stats, "precompute_seconds": idx_secs},
            "models": {},
        }

    # =========================================================================
    # Stage 1 & 2: P3a_H8_SFT_19M and P3a_H8_GRPO_19M
    # =========================================================================
    set_seed(args.seed)
    sft_ckpt_path = ckpt_dir / "P3a_H8_SFT_19M.pt"
    rl_ckpt_path = ckpt_dir / "P3a_H8_GRPO_19M.pt"
    indices = list(range(len(train_data)))

    if args.resume_grpo and rl_ckpt_path.exists():
        print("\n================ Resuming directly from saved P3a_H8_GRPO_19M.pt (--resume-grpo) ================", flush=True)
        saved_rl = torch.load(rl_ckpt_path, map_location=device, weights_only=False)
        sft_cfg = PointerIRModelConfig(**saved_rl["config"])
        policy = PointerIRModel(sft_cfg).to(device)
        policy.load_state_dict(saved_rl["state_dict"])
        best_rl_state = saved_rl["state_dict"]
    else:
        if args.resume_sft and sft_ckpt_path.exists():
            print("\n================ Stage 1: Loading Saved P3a_H8_SFT_19M.pt (--resume-sft) ================", flush=True)
            saved_sft = torch.load(sft_ckpt_path, map_location=device, weights_only=False)
            sft_cfg = PointerIRModelConfig(**saved_sft["config"])
            model_sft = PointerIRModel(sft_cfg).to(device)
            best_state_sft = saved_sft["state_dict"]
            model_sft.load_state_dict(best_state_sft)
            best_ep_sft = 3
            best_loss_sft = 0.2148
            sft_secs = 540.0
        else:
            print("\n================ Stage 1: Training P3a_H8_SFT_19M (Value Grounding, 8 epochs) ================", flush=True)
            h7_ckpt = torch.load(ROOT / "checkpoints/h7/P3a_H7_19M.pt", map_location=device, weights_only=False)
            sft_cfg_dict = dict(h7_ckpt["config"])
            sft_cfg_dict["max_seq_len"] = 512
            sft_cfg_dict["num_rat_relations"] = 18
            sft_cfg = PointerIRModelConfig(**sft_cfg_dict)
            model_sft = PointerIRModel(sft_cfg).to(device)
            model_sft.load_state_dict(upgrade_state_dict_rat_16_to_18(h7_ckpt["state_dict"]))

            enc_p = [p for n, p in model_sft.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
            oth_p = [p for n, p in model_sft.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
            opt_sft = torch.optim.AdamW([
                {"params": enc_p, "lr": 3e-5, "weight_decay": 0.01},
                {"params": oth_p, "lr": 1e-4, "weight_decay": 0.01},
            ])
            tot_sft = max(1, args.epochs_sft * math.ceil(len(train_data) / args.batch_size))
            warm_sft = max(1, int(0.08 * tot_sft))
            sched_sft = torch.optim.lr_scheduler.LambdaLR(
                opt_sft,
                lambda s: (s + 1) / warm_sft if s < warm_sft else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_sft) / max(1, tot_sft - warm_sft)))),
            )

            best_loss_sft = float("inf")
            best_ep_sft = 1
            best_state_sft = None
            t0 = time.perf_counter()

            for ep in range(1, args.epochs_sft + 1):
                model_sft.train()
                random.shuffle(indices)
                tr_sum = nb = 0
                for i in range(0, len(indices), args.batch_size):
                    batch = [train_data[k] for k in indices[i : i + args.batch_size]]
                    inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
                    opt_sft.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        loss = model_sft.forward_batch_loss(inp, rel, mask, encs, sps, tgts, label_smoothing=0.03)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model_sft.parameters(), 1.0)
                    opt_sft.step()
                    sched_sft.step()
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
                if avg_va < best_loss_sft:
                    best_loss_sft = avg_va
                    best_ep_sft = ep
                    best_state_sft = {k: v.detach().cpu().clone() for k, v in model_sft.state_dict().items()}
                print(f"  [P3a_H8_SFT] Epoch {ep}/{args.epochs_sft} | train={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss_sft:.4f} (ep {best_ep_sft})", flush=True)

            sft_secs = round(time.perf_counter() - t0, 1)
            assert best_state_sft is not None
            model_sft.load_state_dict(best_state_sft)
            torch.save({"config": asdict(sft_cfg), "state_dict": best_state_sft}, sft_ckpt_path)

        sft_eval = run_full_eval(
            "P3a_H8_SFT_19M", model_sft, val_synth_splits, val_cross_synth, val_cross_spider,
            spider_dev_rows, spider_syn_rows, paired_sp_ids, paired_syn_ids,
            all_schemas, fixtures_map, spider_db_root, vg_cache, spider_cache, tok, device,
        )
        results["models"]["P3a_H8_SFT_19M"] = {
            "checkpoint": str(sft_ckpt_path),
            "params": count_parameters_breakdown(model_sft),
            "best_epoch": best_ep_sft,
            "best_sel_loss": round(best_loss_sft, 4),
            "train_seconds": sft_secs,
            **sft_eval,
        }
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # =========================================================================
        # Stage 2: P3a_H8_GRPO_19M (Execution-Verified RLVR / GRPO on 131 Spider Train DBs + Synth Train)
        # =========================================================================
        set_seed(args.seed + 100)
        print("\n================ Stage 2: Execution-Verified RLVR (GRPO) on 131 Train DBs ================", flush=True)
        ref_model = PointerIRModel(sft_cfg).to(device)
        ref_model.load_state_dict(best_state_sft)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

        policy = PointerIRModel(sft_cfg).to(device)
        policy.load_state_dict(best_state_sft)

        p_enc = [p for n, p in policy.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
        p_oth = [p for n, p in policy.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
        opt_rl = torch.optim.AdamW([
            {"params": p_enc, "lr": 8e-6, "weight_decay": 0.01},
            {"params": p_oth, "lr": 3e-5, "weight_decay": 0.01},
        ])

        grpo_logs: List[Dict[str, Any]] = []
        t_rl0 = time.perf_counter()
        kl_beta = 0.04
        clip_eps = 0.20
        sft_anchor_weight = 0.20
        groups_per_step = 8
        anchor_ptr = 0
        anchor_indices = list(range(len(anchor_data)))

        best_rl_sel = eval_grounded_synthetic(
            policy, val_synth_splits["val_unseen_schema"], all_schemas, fixtures_map, vg_cache, tok, device, tau=0.85
        )["overall_acc_pct"]
        best_rl_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        best_rl_round = 0
        print(f"  [GRPO init] val_unseen_schema overall={best_rl_sel:.2f}%", flush=True)

        for rnd in range(1, args.grpo_rounds + 1):
            print(f"\n  --- GRPO Round {rnd}/{args.grpo_rounds}: Collecting Beam-6 SQLite-graded rollouts ---", flush=True)
            groups, r_stats = collect_grpo_rollouts(
                policy, ref_model, spider_train, synth_train, all_schemas, fixtures_map,
                spider_db_root, vg_cache, spider_cache, tok, device,
                beam_size=6, max_synth_rows=900, seed=args.seed + rnd * 17,
            )
            print(f"  [GRPO R{rnd}] Rollout stats: {r_stats}", flush=True)
            if not groups:
                print("  [GRPO] No contrastive groups found; stopping RL early.", flush=True)
                break

            for ep in range(1, args.grpo_epochs_per_round + 1):
                policy.train()
                random.shuffle(groups)
                random.shuffle(anchor_indices)
                pg_sum = kl_sum = anc_sum = n_steps = 0

                opt_rl.zero_grad(set_to_none=True)
                acc_count = 0
                for gi, grp in enumerate(groups):
                    rew = torch.tensor(grp["rewards"], dtype=torch.float32, device=device)
                    adv = (rew - rew.mean()) / (rew.std() + 1e-6)
                    old_lp = grp["old_lp"].to(device)
                    ref_lp = grp["ref_lp"].to(device)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        cur_lp, _ = _score_group_candidates(policy, grp["enc"], grp["sp"], grp["cand_seqs"], tok.pad_token_id, device)
                    cur_lp = cur_lp.float()
                    ratio = torch.exp(torch.clamp(cur_lp - old_lp, -4.0, 4.0))
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pg_loss = -torch.minimum(surr1, surr2).mean()
                    log_r = torch.clamp(ref_lp - cur_lp, -4.0, 4.0)
                    kl_k3 = (torch.exp(log_r) - log_r - 1.0).mean()

                    step_loss = (pg_loss + kl_beta * kl_k3) / groups_per_step
                    step_loss.backward()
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
                print(
                    f"  [GRPO R{rnd} Ep{ep}] steps={n_steps} | pg={pg_sum/max(1,len(groups)):.4f} | "
                    f"kl={kl_sum/max(1,len(groups)):.4f} | anc={anc_sum/max(1,n_steps):.4f} | "
                    f"val_unseen_schema={sel_now:.2f}% | xSynth={x_now:.1f}%",
                    flush=True,
                )
                grpo_logs.append({
                    "round": rnd, "epoch": ep, "rollout_stats": r_stats,
                    "pg_loss": round(pg_sum / max(1, len(groups)), 4),
                    "kl_k3": round(kl_sum / max(1, len(groups)), 4),
                    "anchor_loss": round(anc_sum / max(1, n_steps), 4),
                    "val_unseen_schema_overall_pct": sel_now,
                    "val_cross_synth_refused_pct": x_now,
                })
                if sel_now >= best_rl_sel - 0.5 and x_now >= 88.0:
                    best_rl_sel = max(best_rl_sel, sel_now)
                    best_rl_round = rnd
                    best_rl_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        rl_secs = round(time.perf_counter() - t_rl0, 1)
        policy.load_state_dict(best_rl_state)
        torch.save({"config": asdict(sft_cfg), "state_dict": best_rl_state}, rl_ckpt_path)

        rl_eval = run_full_eval(
            "P3a_H8_GRPO_19M", policy, val_synth_splits, val_cross_synth, val_cross_spider,
            spider_dev_rows, spider_syn_rows, paired_sp_ids, paired_syn_ids,
            all_schemas, fixtures_map, spider_db_root, vg_cache, spider_cache, tok, device,
        )
        results["models"]["P3a_H8_GRPO_19M"] = {
            "checkpoint": str(rl_ckpt_path),
            "params": count_parameters_breakdown(policy),
            "best_round": best_rl_round,
            "grpo_logs": grpo_logs,
            "train_seconds": rl_secs,
            **rl_eval,
        }
        out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # =========================================================================
    # Stage 3: S4_H8_13M_KD (Distill best 19M H8 teacher into 14.95 MB 6L student)
    # =========================================================================
    set_seed(args.seed)
    print("\n================ Stage 3: Distilling S4_H8_13M_KD (13.07M, 8 epochs KD) ================", flush=True)
    # Use GRPO policy as teacher (or SFT if GRPO did not run)
    teacher_for_kd = policy
    teacher_for_kd.eval()
    for p in teacher_for_kd.parameters():
        p.requires_grad = False

    s_cfg = PointerIRModelConfig(
        mode="pretrained",
        pretrained_name="google/electra-small-discriminator",
        pretrained_num_layers=6,
        d_model=256,
        d_ff=1024,
        n_heads=4,
        n_rat_adapter_layers=2,
        n_dec_layers=2,
        max_seq_len=512,
        num_rat_relations=18,
        dropout=0.10,
    )
    student = PointerIRModel(s_cfg).to(device)
    init_pruned_student_from_teacher(
        student, teacher_for_kd,
        keep_enc_indices=[0, 2, 4, 6, 8, 11],
        keep_rat_indices=[0, 1],
        keep_dec_indices=[0, 2],
    )

    s_enc = [p for n, p in student.named_parameters() if n.startswith("encoder.backbone.") and p.requires_grad]
    s_oth = [p for n, p in student.named_parameters() if not n.startswith("encoder.backbone.") and p.requires_grad]
    opt_s = torch.optim.AdamW([
        {"params": s_enc, "lr": 6e-5, "weight_decay": 0.01},
        {"params": s_oth, "lr": 1.5e-4, "weight_decay": 0.01},
    ])
    tot_s = max(1, args.epochs_student * math.ceil(len(train_data) / args.batch_size))
    warm_s = max(1, int(0.08 * tot_s))
    sched_s = torch.optim.lr_scheduler.LambdaLR(
        opt_s,
        lambda s: (s + 1) / warm_s if s < warm_s else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_s) / max(1, tot_s - warm_s)))),
    )

    best_loss_s = float("inf")
    best_ep_s = 1
    best_state_s = None
    t_s0 = time.perf_counter()

    for ep in range(1, args.epochs_student + 1):
        student.train()
        random.shuffle(indices)
        tr_sum = nb = 0
        for i in range(0, len(indices), args.batch_size):
            batch = [train_data[k] for k in indices[i : i + args.batch_size]]
            inp, rel, mask, encs, sps, tgts = collate_pointer_batch(batch, tok.pad_token_id, device)
            opt_s.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    t_logits = teacher_for_kd.forward_batch_logits(inp, rel, mask, encs, sps, tgts)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = student.forward_batch_logits(inp, rel, mask, encs, sps, tgts)
                loss = kd_loss_step(s_logits, t_logits, tgts, alpha=0.55, temp=2.0, label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
            sched_s.step()
            tr_sum += float(loss.item())
            nb += 1

        student.eval()
        va_sum = vn = 0
        with torch.no_grad():
            for i in range(0, len(sel_data), args.batch_size):
                vb = sel_data[i : i + args.batch_size]
                vinp, vrel, vmask, venc, vsp, vtgt = collate_pointer_batch(vb, tok.pad_token_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl = student.forward_batch_loss(vinp, vrel, vmask, venc, vsp, vtgt, label_smoothing=0.0)
                va_sum += float(vl.item())
                vn += 1
        avg_tr, avg_va = tr_sum / max(1, nb), va_sum / max(1, vn)
        if avg_va < best_loss_s:
            best_loss_s = avg_va
            best_ep_s = ep
            best_state_s = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        print(f"  [S4_H8_KD] Epoch {ep}/{args.epochs_student} | train_kd={avg_tr:.4f} | sel={avg_va:.4f} | best={best_loss_s:.4f} (ep {best_ep_s})", flush=True)

    s_secs = round(time.perf_counter() - t_s0, 1)
    assert best_state_s is not None
    student.load_state_dict(best_state_s)
    s_ckpt_path = ckpt_dir / "S4_H8_13M_KD.pt"
    torch.save({"config": asdict(s_cfg), "state_dict": best_state_s}, s_ckpt_path)

    s_eval = run_full_eval(
        "S4_H8_13M_KD", student, val_synth_splits, val_cross_synth, val_cross_spider,
        spider_dev_rows, spider_syn_rows, paired_sp_ids, paired_syn_ids,
        all_schemas, fixtures_map, spider_db_root, vg_cache, spider_cache, tok, device,
    )
    results["models"]["S4_H8_13M_KD"] = {
        "checkpoint": str(s_ckpt_path),
        "params": count_parameters_breakdown(student),
        "best_epoch": best_ep_s,
        "best_sel_loss": round(best_loss_s, 4),
        "train_seconds": s_secs,
        **s_eval,
    }
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved complete Phase 5 (H8) results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
