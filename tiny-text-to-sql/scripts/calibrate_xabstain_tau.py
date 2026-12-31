"""
Threshold calibration sweep (tau in {0.50, 0.75, 0.85, 0.92, 0.96, 0.99}) for
S4_PrunedEL_13M_KD_XAbstain and P3a_H6_19M_XAbstain across:
  - val_unseen_schema (valid exec + true abstain + false abstain)
  - val_unseen_paraphrase (valid exec + true abstain + false abstain)
  - val_cross_schema_synth (100 held-out unseen-synth cross-DB pairs)
  - val_cross_schema_spider (100 held-out spider-dev cross-DB pairs)
  - spider_dev_tier1 (n=583 false-abstain & raw EX)
  - spider_syn_dev_tier1 (n=570 false-abstain & raw EX)

Appends calibration curves to `data/results/cross_schema_abstain_results.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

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
    load_jsonl,
)
from scripts.train_cross_schema_abstain import (
    build_cross_schema_negatives,
    eval_cross_schema_abstain,
    eval_spider_exec_fast,
)
from tiny_text_to_sql import compile_ir, grade_query_suite, load_spider_tables, parse_ir
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.models.pointer_ir_model import PointerIRModel, PointerIRModelConfig
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


def eval_synth_at_tau(model, rows, schemas, fixtures_map, tok, device, tau: float) -> Dict[str, Any]:
    ex_ok = ex_tot = ab_ok = ab_tot = fa = fc = 0
    for r in rows:
        sc = schemas[r["db_id"]]
        qt = r["question_tokens"]
        enc = encode_example(qt, sc, tok, max_seq_len=model.cfg.max_seq_len)
        pred = model.decode_constrained(enc, sc, len(qt), device, type_constrained=True, abstain_threshold=tau)
        try:
            c = compile_ir(parse_ir(pred), sc, qt)
        except Exception:  # noqa: BLE001
            if r["abstained"]:
                ab_tot += 1
            else:
                ex_tot += 1
            continue
        if r["abstained"]:
            ab_tot += 1
            if c.abstained:
                ab_ok += 1
            else:
                fc += 1
        else:
            ex_tot += 1
            if c.abstained:
                fa += 1
            elif c.sql:
                g = grade_query_suite(
                    sc, fixtures_map[r["db_id"]], r["gold_sql"], c.sql,
                    r["gold_params"], c.params, require_order=r["requires_order"],
                )
                if g.passed:
                    ex_ok += 1
    return {
        "exec_acc_pct": round(100.0 * ex_ok / ex_tot, 2),
        "abstain_acc_pct": round(100.0 * ab_ok / ab_tot, 2) if ab_tot else None,
        "overall_acc_pct": round(100.0 * (ex_ok + ab_ok) / len(rows), 2),
        "false_abstain": fa,
        "false_confident": fc,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synth_dir = ROOT / "data/synthetic_v2"
    spider_raw_dir = ROOT / "data/raw/spider"
    spider_slice_dir = ROOT / "data/spider_v1_slice"

    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    fixtures_map = {k: _fixtures_from_list(v) for k, v in raw_fixtures.items()}
    spider_records = load_spider_tables(spider_raw_dir / "tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items()}
    _, all_schemas = build_training_corpus(synth_dir, spider_slice_dir, synth_schemas, spider_records)

    val_us = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    val_up = load_jsonl(synth_dir / "val_unseen_paraphrase.jsonl")
    sp_dev = load_jsonl(spider_slice_dir / "spider_dev_tier1.jsonl")
    sp_syn = load_jsonl(spider_slice_dir / "spider_syn_dev_tier1.jsonl")

    unseen_synth_dbs = sorted({r["db_id"] for r in val_us})
    spider_dev_dbs = sorted({r["db_id"] for r in sp_dev})
    val_cs_synth = build_cross_schema_negatives(val_us, unseen_synth_dbs, all_schemas, 100, 142, "val_xneg_sy")
    val_cs_spider = build_cross_schema_negatives(sp_dev, spider_dev_dbs, all_schemas, 100, 143, "val_xneg_sp")

    cache = SpiderGoldCache(spider_raw_dir / "database", spider_schemas)
    tok = HFWordPieceWrapper("google/electra-small-discriminator")

    res_path = ROOT / "data/results/cross_schema_abstain_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    taus = [0.50, 0.75, 0.85, 0.92, 0.96, 0.99]

    for mname in ("S4_PrunedEL_13M_KD_XAbstain", "P3a_H6_19M_XAbstain"):
        ckpt = torch.load(res["models"][mname]["checkpoint"], map_location=device, weights_only=False)
        model = PointerIRModel(PointerIRModelConfig(**ckpt["config"])).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])

        print(f"\n=== Tau Calibration Sweep: {mname} ===")
        sweep: List[Dict[str, Any]] = []
        for tau in taus:
            r_us = eval_synth_at_tau(model, val_us, all_schemas, fixtures_map, tok, device, tau)
            r_up = eval_synth_at_tau(model, val_up, all_schemas, fixtures_map, tok, device, tau)
            r_cs_sy = eval_cross_schema_abstain(model, val_cs_synth, all_schemas, tok, device, tau)
            r_cs_sp = eval_cross_schema_abstain(model, val_cs_spider, all_schemas, tok, device, tau)
            r_sp = eval_spider_exec_fast(model, sp_dev, all_schemas, cache, tok, device, tau)
            r_syn = eval_spider_exec_fast(model, sp_syn, all_schemas, cache, tok, device, tau)
            row = {
                "tau": tau,
                "unseen_schema": r_us,
                "unseen_paraphrase": r_up,
                "cross_synth_100": r_cs_sy["refused_any_pct"],
                "cross_spider_100": r_cs_sp["refused_any_pct"],
                "spider_dev_ex_pct": r_sp["exec_raw_gold_pct"],
                "spider_dev_fa": r_sp["false_abstain"],
                "spider_syn_ex_pct": r_syn["exec_raw_gold_pct"],
                "spider_syn_fa": r_syn["false_abstain"],
            }
            sweep.append(row)
            print(
                f"  tau={tau:.2f} | xSynth={r_cs_sy['refused_any_pct']:5.1f}% xSpider={r_cs_sp['refused_any_pct']:5.1f}% | "
                f"US_ex={r_us['exec_acc_pct']:5.1f}% (fa={r_us['false_abstain']:2d}, ab={r_us['abstain_acc_pct']:5.1f}%) | "
                f"UP_ex={r_up['exec_acc_pct']:5.1f}% (fa={r_up['false_abstain']:3d}, ab={r_up['abstain_acc_pct']:5.1f}%) | "
                f"SP_EX={r_sp['exec_raw_gold_pct']:5.2f}% (fa={r_sp['false_abstain']:2d}) | "
                f"SYN_EX={r_syn['exec_raw_gold_pct']:5.2f}% (fa={r_syn['false_abstain']:2d})"
            )
        res["models"][mname]["tau_calibration_sweep"] = sweep
        res_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\nUpdated {res_path} with full tau calibration sweep.")


if __name__ == "__main__":
    main()
