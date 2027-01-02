"""
Phase 11b (`E8c`): High-Precision Zero-Byte Synonym-Paraphrase Augmentation (`Gemma 4 E2B` + `UltraBERT` Semantic Filter).

Generates semantically faithful synonym rewrites over Spider Train + BIRD Train + Gretel v1.2:
  1. Uses locally cached `google/gemma-4-E2B-it` (5.1B, 100% offline) conditioned on the database's
     actual table list (preventing cross-table confusion like album->artist) with a zero-example-leakage
     prompt (no domain-specific examples that could leak unrelated nouns).
  2. Re-aligns every `LIT_SPAN` token span verbatim and enforces 100% exact compiled `(sql, params)`
     equality + `PointerIRGrammarMask(allow_v12=True)` validity.
  3. Enforces fail-closed `tiny_text_to_sql.split_guard` (blocking Spider Dev/Syn, BIRD Dev, Spider 2.0,
     Synthetic v2 val, and `test_sealed.jsonl`).
  4. Runs a round-trip semantic fidelity filter with frozen `M4_UltraBERT_v12_150M_GRPO`, discarding any
     paraphrase whose gold-IR teacher NLL spikes (`nll_para > max(1.10, nll_orig + 0.70)`), eliminating
     hallucinated/drifted paraphrases before student distillation.

Outputs:
  - `data/e8c_synonyms/synonym_train_v12.jsonl`
  - `data/e8c_synonyms/build_report.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

from scripts.run_pilot import collate_pointer_batch, load_jsonl
from scripts.train_h11_v12_models import _load_ext_schemas
from tiny_text_to_sql import (
    PointerIRGrammarMask,
    Schema,
    compile_ir,
    load_spider_tables,
    parse_ir,
    tokenize_question,
)
from tiny_text_to_sql.models.encoding import (
    FIXED_IR_VOCAB,
    build_action_space,
    encode_example,
    expand_ir_tokens,
)
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.split_guard import build_split_exclusion_set, normalize_question
from tiny_text_to_sql.value_grounding import DBValueIndex, DBValueIndexCache


MODEL_ID = "google/gemma-4-E2B-it"

_SYSTEM_PROMPT = (
    "You are a precise SQL-benchmark paraphraser. Rewrite the user's database question into one natural English "
    "question using realistic synonyms and varied phrasing while preserving the EXACT database meaning. "
    "Rules: "
    "(1) Keep every number, date, ID, and quoted/named value verbatim. "
    "(2) Keep every requested column, aggregation, sort order, and filter condition semantically identical. "
    "(3) NEVER substitute a concept from one table for a different table in the schema. "
    "(4) Output ONLY the single rewritten question with no quotes, preamble, or explanation."
)


def _find_span(tokens_low: Sequence[str], target_low: Sequence[str]) -> Optional[Tuple[int, int]]:
    L = len(target_low)
    if L == 0 or L > len(tokens_low):
        return None
    for i in range(len(tokens_low) - L + 1):
        if list(tokens_low[i : i + L]) == list(target_low):
            return i, i + L - 1
    return None


def _realign_ir_spans(
    orig_q_toks: Sequence[str],
    orig_ir_toks: Sequence[str],
    new_q_toks: Sequence[str],
) -> Optional[List[str]]:
    new_low = [t.lower() for t in new_q_toks]
    orig_low = [t.lower() for t in orig_q_toks]
    out: List[str] = []
    i = 0
    n = len(orig_ir_toks)
    while i < n:
        tok = orig_ir_toks[i]
        if tok.startswith("LIT_SPAN(") and tok.endswith(")"):
            inner = tok[len("LIT_SPAN(") : -1]
            parts = [p.strip() for p in inner.split(",")]
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                return None
            s, e = int(parts[0]), int(parts[1])
            if s < 0 or e >= len(orig_low) or s > e:
                return None
            span_loc = _find_span(new_low, orig_low[s : e + 1])
            if span_loc is None:
                return None
            out.append(f"LIT_SPAN({span_loc[0]},{span_loc[1]})")
            i += 1
        elif tok == "LIT_SPAN" and i + 2 < n and orig_ir_toks[i + 1].isdigit() and orig_ir_toks[i + 2].isdigit():
            s, e = int(orig_ir_toks[i + 1]), int(orig_ir_toks[i + 2])
            if s < 0 or e >= len(orig_low) or s > e:
                return None
            span_loc = _find_span(new_low, orig_low[s : e + 1])
            if span_loc is None:
                return None
            out.extend(["LIT_SPAN", str(span_loc[0]), str(span_loc[1])])
            i += 3
        else:
            out.append(tok)
            i += 1
    return out


def _clean_rewrite(raw: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, flags=re.IGNORECASE)[-1].strip()
    for ln in s.splitlines():
        ln = ln.strip()
        if ln:
            s = ln
            break
    s = re.sub(r"^(?:rewritten\s+question|paraphrase|rewrite|question)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa = {t.lower() for t in a if t.isalnum()}
    sb = {t.lower() for t in b if t.isalnum()}
    if not sa or not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _extract_orig_literals(q_toks: Sequence[str], ir_toks: Sequence[str]) -> List[str]:
    lits: List[str] = []
    i = 0
    while i < len(ir_toks):
        t = ir_toks[i]
        if t.startswith("LIT_SPAN(") and t.endswith(")"):
            parts = [p.strip() for p in t[len("LIT_SPAN(") : -1].split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                s, e = int(parts[0]), int(parts[1])
                if 0 <= s <= e < len(q_toks):
                    lits.append(" ".join(q_toks[s : e + 1]))
            i += 1
        elif t == "LIT_SPAN" and i + 2 < len(ir_toks) and ir_toks[i + 1].isdigit() and ir_toks[i + 2].isdigit():
            s, e = int(ir_toks[i + 1]), int(ir_toks[i + 2])
            if 0 <= s <= e < len(q_toks):
                lits.append(" ".join(q_toks[s : e + 1]))
            i += 3
        else:
            i += 1
    return lits


def _format_chat(tok: Any, db_id: str, tables: Sequence[str], question: str, literals: Sequence[str]) -> str:
    lit_hint = f"\nKeep these exact values verbatim: {', '.join(literals)}" if literals else ""
    tbl_hint = ", ".join(tables[:12])
    umsg = (
        f"Database: {db_id} (tables: {tbl_hint})\n"
        f"Original question: {question}{lit_hint}\n"
        f"Rewrite using natural synonyms for schema/domain terms:"
    )
    msgs = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": umsg}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _score_ultrabert_nll(
    teacher: PointerIRModel,
    tok_t: HFWordPieceWrapper,
    rows: Sequence[Dict[str, Any]],
    schemas: Dict[str, Schema],
    vg_cache: DBValueIndexCache,
    ext_cells: Dict[str, Dict[str, List[str]]],
    device: torch.device,
    use_orig: bool = False,
    batch_size: int = 24,
) -> List[float]:
    """Compute per-example mean gold-IR NLL under frozen `M4_UltraBERT_v12`."""
    ext_vg: Dict[str, DBValueIndex] = {}
    items = []
    valid_idxs = []
    for i, r in enumerate(rows):
        did = r["db_id"]
        sc = schemas[did]
        qt = r["orig_question_tokens"] if use_orig else r["question_tokens"]
        ir = r["orig_pointer_ir_tokens"] if use_orig else r["pointer_ir_tokens"]
        vg = None
        if did in ext_cells:
            if did not in ext_vg:
                ext_vg[did] = DBValueIndex.from_cell_dict(did, ext_cells[did], sc)
            vg = ext_vg[did].match_question(qt, sc)
        else:
            db_idx = vg_cache.get_for_sqlite(did, sc)
            if db_idx is not None:
                vg = db_idx.match_question(qt, sc)
        try:
            enc = encode_example(qt, sc, tok_t, max_seq_len=teacher.cfg.max_seq_len, value_grounding=vg)
            sp = build_action_space(sc, len(qt), ir_vocab_size=len(FIXED_IR_VOCAB))
            tgt = [sp.tok_to_id[t] for t in expand_ir_tokens(ir)]
            if len(tgt) > teacher.cfg.max_dec_len or len(tgt) < 2:
                continue
            items.append((r, enc, sp, tgt))
            valid_idxs.append(i)
        except Exception:  # noqa: BLE001
            continue

    nlls = [99.0] * len(rows)
    teacher.eval()
    for s in range(0, len(items), batch_size):
        chunk = items[s : s + batch_size]
        idxs = valid_idxs[s : s + batch_size]
        inp_t, rel_t, mask_t, encs, sps, tgts = collate_pointer_batch(chunk, tok_t.pad_token_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg_list = teacher.forward_batch_logits(inp_t, rel_t, mask_t, encs, sps, tgts)
        for oi, lg, tgt in zip(idxs, lg_list, tgts):
            y = torch.tensor(tgt[1:], dtype=torch.long, device=device)
            nlls[oi] = float(F.cross_entropy(lg.float(), y).item())
    return nlls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spider-limit", type=int, default=4590)
    parser.add_argument("--bird-limit", type=int, default=3200)
    parser.add_argument("--gretel-limit", type=int, default=2600)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir = ROOT / "data/e8c_synonyms"
    out_dir.mkdir(parents=True, exist_ok=True)

    exc = build_split_exclusion_set(
        ROOT,
        require_spider=True,
        require_bird_dev=True,
        require_synth_v2=True,
        require_sealed_test=True,
    )
    print(f"Fail-closed split guard loaded: {exc.summary_dict()['forbidden_questions_count']} Qs, "
          f"{exc.summary_dict()['sealed_question_hashes_count']} sealed hashes.", flush=True)

    sp_tables = load_spider_tables(ROOT / "data/raw/spider/tables.json")
    schemas: Dict[str, Schema] = {k: v.schema for k, v in sp_tables.items() if v.schema is not None}
    ext_schemas = _load_ext_schemas(ROOT / "data/h11_v12_corpus/external_schemas_v12.json")
    ext_cells = json.loads((ROOT / "data/h11_v12_corpus/external_cell_values_v12.json").read_text(encoding="utf-8"))
    schemas.update(ext_schemas)

    sp_rows = load_jsonl(ROOT / "data/h11_v12_corpus/spider_train_v12.jsonl")
    ext_rows = load_jsonl(ROOT / "data/h11_v12_corpus/external_train_v12.jsonl")
    bird_rows = [r for r in ext_rows if str(r.get("source", "")).startswith("bird")]
    gretel_rows = [r for r in ext_rows if str(r.get("source", "")).startswith("gretel")]

    rng.shuffle(sp_rows)
    rng.shuffle(bird_rows)
    gretel_v12 = [r for r in gretel_rows if r.get("uses_v12")]
    gretel_v11 = [r for r in gretel_rows if not r.get("uses_v12")]
    rng.shuffle(gretel_v12)
    rng.shuffle(gretel_v11)
    gretel_sel = (gretel_v12 + gretel_v11)[: args.gretel_limit]

    candidates = sp_rows[: args.spider_limit] + bird_rows[: args.bird_limit] + gretel_sel
    print(f"Selected {len(candidates)} candidate rows (spider={min(len(sp_rows), args.spider_limit)}, "
          f"bird={min(len(bird_rows), args.bird_limit)}, gretel={len(gretel_sel)})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading local {MODEL_ID} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.bfloat16, use_kernels=False
    ).to(device).eval()

    prompts: List[str] = []
    valid_cands: List[Dict[str, Any]] = []
    for r in candidates:
        sc = schemas.get(r["db_id"])
        if sc is None:
            continue
        lits = _extract_orig_literals(r["question_tokens"], r["pointer_ir_tokens"])
        prompts.append(_format_chat(tok, r["db_id"], [t.name for t in sc.tables], r["question"], lits))
        valid_cands.append(r)

    pre_filtered: List[Dict[str, Any]] = []
    stats = Counter()
    seen_q_by_db: Dict[str, set] = {}
    bs = args.batch_size
    t_gen = time.perf_counter()

    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            chunk_p = prompts[s : s + bs]
            chunk_r = valid_cands[s : s + bs]
            enc = tok(chunk_p, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            outs = model.generate(
                **enc,
                max_new_tokens=56,
                do_sample=True,
                temperature=0.65,
                top_p=0.90,
                pad_token_id=tok.pad_token_id,
            )
            gen_texts = tok.batch_decode(outs[:, in_len:], skip_special_tokens=True)

            for r, raw_txt in zip(chunk_r, gen_texts):
                para = _clean_rewrite(raw_txt)
                if len(para) < 8 or len(para) > 260:
                    stats["skip_len"] += 1
                    continue
                para_toks = tokenize_question(para)
                if len(para_toks) < 3 or len(para_toks) > 72:
                    stats["skip_tok_len"] += 1
                    continue
                if normalize_question(para) == normalize_question(r["question"]):
                    stats["skip_identical"] += 1
                    continue
                if _jaccard(r["question_tokens"], para_toks) > 0.85:
                    stats["skip_too_similar"] += 1
                    continue

                did = r["db_id"]
                sc = schemas[did]
                raw_db = did[5:] if did.startswith("bird_") else did
                blocked, reason = exc.check_example(
                    para,
                    db_id=raw_db,
                    table_names=([t.name for t in sc.tables] if len(sc.tables) >= 2 else None),
                )
                if blocked:
                    stats[f"skip_guard_{reason}"] += 1
                    continue

                q_norm = normalize_question(para)
                db_seen = seen_q_by_db.setdefault(did, set())
                if q_norm in db_seen:
                    stats["skip_dup"] += 1
                    continue

                new_ir = _realign_ir_spans(r["question_tokens"], r["pointer_ir_tokens"], para_toks)
                if new_ir is None:
                    stats["skip_span_lost"] += 1
                    continue

                try:
                    c_orig = compile_ir(parse_ir(r["pointer_ir_tokens"]), sc, r["question_tokens"])
                    c_new = compile_ir(parse_ir(new_ir), sc, para_toks)
                    if c_new.abstained or c_orig.sql != c_new.sql or tuple(c_orig.params) != tuple(c_new.params):
                        stats["skip_compile_mismatch"] += 1
                        continue
                    exp_toks = expand_ir_tokens(new_ir)
                    if len(exp_toks) > 92:
                        stats["skip_ir_len"] += 1
                        continue
                    mask = PointerIRGrammarMask(sc, len(para_toks), type_constrained=True, allow_v12=True)
                    if not mask.validate_sequence(exp_toks):
                        stats["skip_mask_invalid"] += 1
                        continue
                except Exception:  # noqa: BLE001
                    stats["skip_compile_err"] += 1
                    continue

                db_seen.add(q_norm)
                src = str(r.get("source", "ext"))
                bucket = "spider_syn_aug" if src == "spider_train_v12" else ("bird_syn_aug" if src.startswith("bird") else "gretel_syn_aug")
                pre_filtered.append(
                    {
                        "id": f"e8c_{r['id']}",
                        "orig_id": r["id"],
                        "db_id": did,
                        "source": bucket,
                        "question": para,
                        "orig_question": r["question"],
                        "orig_question_tokens": r["question_tokens"],
                        "orig_pointer_ir_tokens": r["pointer_ir_tokens"],
                        "question_tokens": para_toks,
                        "gold_sql": r.get("gold_sql", c_new.sql),
                        "pointer_ir_tokens": new_ir,
                        "uses_v12": bool(r.get("uses_v12", False)),
                        "abstain": False,
                    }
                )

            if (s + bs) % 1500 < bs or (s + bs) >= len(prompts):
                dt = time.perf_counter() - t_gen
                print(
                    f"  [E8c Gemma4 gen] {min(s + bs, len(prompts))}/{len(prompts)} | pre_kept={len(pre_filtered)} "
                    f"({100*len(pre_filtered)/max(1, min(s + bs, len(prompts))):.1f}%) | {dt:.0f}s",
                    flush=True,
                )

    del model, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2: Round-trip semantic fidelity filter with frozen M4_UltraBERT_v12_150M_GRPO!
    print(f"\nRunning M4_UltraBERT_v12 semantic fidelity filter on {len(pre_filtered)} pre-filtered paraphrases ...", flush=True)
    t_saved = torch.load(ROOT / "checkpoints/h11/M4_UltraBERT_v12_150M_GRPO.pt", map_location="cpu", weights_only=False)
    t_cfg = PointerIRModelConfig(**t_saved["config"])
    tok_t = HFWordPieceWrapper(t_cfg.pretrained_name)
    teacher = PointerIRModel(t_cfg).to(device)
    teacher.load_state_dict(t_saved["state_dict"])
    vg_cache = DBValueIndexCache(spider_db_root=ROOT / "data/raw/spider/database")

    nll_orig = _score_ultrabert_nll(teacher, tok_t, pre_filtered, schemas, vg_cache, ext_cells, device, use_orig=True)
    nll_para = _score_ultrabert_nll(teacher, tok_t, pre_filtered, schemas, vg_cache, ext_cells, device, use_orig=False)

    kept_rows: List[Dict[str, Any]] = []
    rejected_samples: List[Dict[str, Any]] = []
    for r, no, npa in zip(pre_filtered, nll_orig, nll_para):
        if npa > max(1.10, no + 0.70):
            stats["skip_semantic_nll_drift"] += 1
            if len(rejected_samples) < 6:
                rejected_samples.append({"db_id": r["db_id"], "orig": r["orig_question"], "syn": r["question"], "nll_orig": round(no, 3), "nll_para": round(npa, 3)})
            continue
        stats[f"kept_{r['source']}"] += 1
        clean_r = {k: v for k, v in r.items() if k not in ("orig_question_tokens", "orig_pointer_ir_tokens")}
        clean_r["teacher_nll_orig"] = round(no, 4)
        clean_r["teacher_nll_para"] = round(npa, 4)
        kept_rows.append(clean_r)

    del teacher, t_saved, tok_t
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out_jsonl = out_dir / "synonym_train_v12.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n", encoding="utf-8")

    rep = {
        "phase": "Phase 11b (E8c Zero-Byte Synonym-Paraphrase Augmentation)",
        "generator_model": MODEL_ID,
        "semantic_filter_model": "M4_UltraBERT_v12_150M_GRPO",
        "candidates_total": len(valid_cands),
        "pre_filtered_total": len(pre_filtered),
        "kept_total": len(kept_rows),
        "keep_rate_pct": round(100.0 * len(kept_rows) / max(1, len(valid_cands)), 2),
        "stats": dict(sorted(stats.items())),
        "sample_kept_pairs": [
            {"source": r["source"], "db_id": r["db_id"], "orig": r["orig_question"], "syn": r["question"], "nll_para": r["teacher_nll_para"]}
            for r in kept_rows[:10]
        ],
        "sample_rejected_semantic_drift": rejected_samples,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "build_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
