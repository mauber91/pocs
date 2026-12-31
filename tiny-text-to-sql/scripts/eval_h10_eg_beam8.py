"""
Evaluate zero-parameter Execution-Guided Beam-8 (`EG-Beam-8` + Canonical DB Value Snapping,
exact H8 default `max_logprob_margin=1.5`) on H10 GRPO winners (`M1_EdgeCoder_31M_GRPO` and
`M4_UltraBERT_150M_GRPO`) across Official Spider Dev (n=583 + p150) and Spider-Syn (n=570 + p150),
and merge `eg_beam8_ex_pct` into `data/results/h10_modern_encoders_results.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Set

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_spider_exec import SpiderGoldCache, execute_spider_readonly
from scripts.run_pilot import load_jsonl
from tiny_text_to_sql import compile_ir, load_spider_tables, parse_ir
from tiny_text_to_sql.execution_rerank import rerank_beams_with_execution
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper
from tiny_text_to_sql.value_grounding import DBValueIndexCache


def eval_eg_beam8(
    model: PointerIRModel,
    rows,
    schemas,
    db_root: Path,
    vg_cache: DBValueIndexCache,
    spider_cache: SpiderGoldCache,
    tok: HFWordPieceWrapper,
    device: torch.device,
    paired_ids: Set[str],
) -> Dict[str, Any]:
    model.eval()
    eg_ok = b8_ok = snapped_cnt = 0
    p_n = p_eg = p_b8 = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        db_idx = vg_cache.get_for_sqlite(r["db_id"], sc)
        vg = db_idx.match_question(qt, sc) if db_idx is not None else None
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len, value_grounding=vg)
        beams, _ = model.decode_beam(enc, sc, len(qt), device, beam_size=8, type_constrained=True, abstain_threshold=1.01)

        db_path = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
        def _exec(sql: str, params):
            res = execute_spider_readonly(db_path, sql, params, timeout_ms=2000.0)
            return res.ok and not res.truncated, res.rows

        # Beam-8 Top-1
        b8_pass = False
        if beams:
            try:
                c = compile_ir(parse_ir(beams[0][0]), sc, qt)
                if not c.abstained and c.sql:
                    _, m_raw, _ = spider_cache.grade_sql(r, c.sql, c.params)
                    b8_pass = bool(m_raw)
            except Exception:  # noqa: BLE001
                pass
        if b8_pass:
            b8_ok += 1

        # Zero-parameter EG-Beam-8 (exact H8 default max_logprob_margin=2.5 + value snapping)
        chosen = rerank_beams_with_execution(
            beams, sc, qt, _exec, db_index=db_idx,
            max_logprob_margin=2.5, enable_value_snapping=True,
        )
        eg_pass = False
        if chosen is not None and chosen.sql:
            if chosen.snapped:
                snapped_cnt += 1
            _, m_raw, _ = spider_cache.grade_sql(r, chosen.sql, chosen.params)
            eg_pass = bool(m_raw)
        if eg_pass:
            eg_ok += 1

        if r["id"] in paired_ids:
            p_n += 1
            if b8_pass:
                p_b8 += 1
            if eg_pass:
                p_eg += 1

    n = len(rows)
    return {
        "beam8_top1_ex_pct": round(100.0 * b8_ok / n, 2),
        "eg_beam8_ex_pct": round(100.0 * eg_ok / n, 2),
        "eg_snapped_count": snapped_cnt,
        "paired_150_beam8_top1_ex_pct": round(100.0 * p_b8 / max(1, p_n), 2),
        "paired_150_eg_beam8_ex_pct": round(100.0 * p_eg / max(1, p_n), 2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_db_root = spider_raw_dir / "database"
    spider_v11_dir = ROOT / "data/spider_v1_1_slice"
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items() if v.schema is not None}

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

    vg_cache = DBValueIndexCache(spider_db_root=spider_db_root)
    spider_cache = SpiderGoldCache(spider_db_root, spider_schemas)

    res_path = ROOT / "data/results/h10_modern_encoders_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))

    for name in ("M1_EdgeCoder_31M_GRPO", "M4_UltraBERT_150M_GRPO"):
        t0 = time.perf_counter()
        ckpt = torch.load(ROOT / "checkpoints/h10" / f"{name}.pt", map_location=device, weights_only=False)
        cfg = PointerIRModelConfig(**ckpt["config"])
        assert cfg.pretrained_name is not None
        tok = HFWordPieceWrapper(cfg.pretrained_name)
        model = PointerIRModel(cfg).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])

        sp_dev = eval_eg_beam8(model, spider_dev_rows, spider_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_sp_ids)
        sp_syn = eval_eg_beam8(model, spider_syn_rows, spider_schemas, spider_db_root, vg_cache, spider_cache, tok, device, paired_syn_ids)
        print(f"[{name}] ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"  Spider Dev: B8={sp_dev['beam8_top1_ex_pct']}% | EG-B8={sp_dev['eg_beam8_ex_pct']}% (p150 EG-B8={sp_dev['paired_150_eg_beam8_ex_pct']}%, snapped={sp_dev['eg_snapped_count']})", flush=True)
        print(f"  Spider-Syn: B8={sp_syn['beam8_top1_ex_pct']}% | EG-B8={sp_syn['eg_beam8_ex_pct']}% (p150 EG-B8={sp_syn['paired_150_eg_beam8_ex_pct']}%, snapped={sp_syn['eg_snapped_count']})", flush=True)

        res["models"][name]["spider_dev"]["eg_beam8_ex_pct"] = sp_dev["eg_beam8_ex_pct"]
        res["models"][name]["spider_dev"]["eg_snapped_count"] = sp_dev["eg_snapped_count"]
        res["models"][name]["spider_dev"]["paired_150"]["eg_beam8_ex_pct"] = sp_dev["paired_150_eg_beam8_ex_pct"]
        res["models"][name]["spider_syn"]["eg_beam8_ex_pct"] = sp_syn["eg_beam8_ex_pct"]
        res["models"][name]["spider_syn"]["eg_snapped_count"] = sp_syn["eg_snapped_count"]
        res["models"][name]["spider_syn"]["paired_150"]["eg_beam8_ex_pct"] = sp_syn["paired_150_eg_beam8_ex_pct"]

    res_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {res_path}", flush=True)


if __name__ == "__main__":
    main()
