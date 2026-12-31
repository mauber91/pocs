"""
Prepare self-contained assets for the zero-backend WebAssembly browser demo (`web-demo/`):
  1. Three verified pre-split ONNX INT8 models (`s2_9m` 10.6 MB, `s4_13m` 15.0 MB, `p3a_h6` 21.4 MB)
     plus zero-copy binary Float32 head weights (`heads.bin` + `heads.json`).
  2. Compact WordPiece vocabulary (`web-demo/assets/tokenizer/vocab.json`).
  3. Six official Spider dev `.sqlite` databases + two Synthetic v2 unseen-schema `.sqlite` databases
     with exact schema metadata & curated prompt presets (`web-demo/assets/dbs/manifest.json`).
  4. Python-to-JS parity fixtures (`web-demo/engine/parity_fixtures.json`) including exact ONNX INT8
     `S4_13M` predictions for end-to-end verification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_p3a_onnx import ONNXPointerIRRunner
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from tiny_text_to_sql import (
    PointerIRGrammarMask,
    Schema,
    compile_ir,
    load_spider_tables,
    parse_ir,
    tokenize_question,
)
from tiny_text_to_sql.grader import build_sqlite_fixture_db
from tiny_text_to_sql.models.encoding import encode_example, expand_ir_tokens
from tiny_text_to_sql.models.tokenization import HFWordPieceWrapper


WEB_DIR = ROOT / "web-demo"
ASSETS_DIR = WEB_DIR / "assets"


def schema_to_web_json(schema: Schema) -> Dict[str, Any]:
    return {
        "db_id": schema.db_id,
        "tables": [
            {
                "index": ti,
                "name": t.name,
                "columns": [
                    {
                        "index": c.index,
                        "table_index": c.table_index,
                        "table_name": c.table_name,
                        "name": c.name,
                        "col_type": c.col_type.value,
                        "primary_key": c.primary_key,
                    }
                    for c in schema.indexed_columns
                    if c.table_index == ti
                ],
            }
            for ti, t in enumerate(schema.tables)
        ],
        "columns": [
            {
                "index": c.index,
                "table_index": c.table_index,
                "table_name": c.table_name,
                "name": c.name,
                "col_type": c.col_type.value,
                "primary_key": c.primary_key,
            }
            for c in schema.indexed_columns
        ],
        "foreign_keys": [
            {
                "index": fk.index,
                "from_table_index": fk.from_table_index,
                "from_table": fk.from_table,
                "from_col_index": fk.from_col_index,
                "from_column": fk.from_column,
                "to_table_index": fk.to_table_index,
                "to_table": fk.to_table,
                "to_col_index": fk.to_col_index,
                "to_column": fk.to_column,
            }
            for fk in schema.indexed_foreign_keys
        ],
    }


def export_heads_bin(npz_path: Path, out_bin: Path, out_json: Path) -> None:
    data = np.load(str(npz_path))
    manifest: Dict[str, Any] = {}
    chunks: List[bytes] = []
    byte_offset = 0
    for key in sorted(data.files):
        arr = np.ascontiguousarray(data[key].astype(np.float16))
        raw = arr.tobytes()
        manifest[key] = {
            "shape": list(arr.shape),
            "dtype": "float16",
            "byteOffset": byte_offset,
            "length": int(arr.size),
        }
        chunks.append(raw)
        byte_offset += len(raw)
    out_bin.write_bytes(b"".join(chunks))
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    models_out = ASSETS_DIR / "models"
    tok_out = ASSETS_DIR / "tokenizer"
    dbs_out = ASSETS_DIR / "dbs"
    for d in (models_out, tok_out, dbs_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pack 3 verified ONNX INT8 models
    model_specs = [
        {
            "id": "s2_9m",
            "label": "S2 Ultra-Tiny (9.12M)",
            "subtitle": "2L ELECTRA + 1L RAT + 2L Dec · 10.56 MB INT8",
            "src_dir": ROOT / "checkpoints/onnx_s2_9m",
            "report": ROOT / "data/results/s2_9m_onnx_report.json",
            "params_m": 9.12,
            "d_model": 256,
            "max_seq_len": 384,
            "value_grounded": False,
            "spider_ex_pct": 41.17,
            "unseen_schema_pct": 72.36,
            "unseen_paraphrase_pct": 60.94,
            "py_cpu_p50_ms": 6.4,
        },
        {
            "id": "s4_13m",
            "label": "S4_H8 Compact (13.07M · Value+RLVR)",
            "subtitle": "6L ELECTRA + 2L RAT + 2L Dec · 14.95 MB INT8 (H8 · 66.9% Spider EX)",
            "src_dir": ROOT / "checkpoints/onnx_s4_h8",
            "report": ROOT / "data/results/s4_h8_onnx_report.json",
            "params_m": 13.07,
            "d_model": 256,
            "max_seq_len": 512,
            "value_grounded": True,
            "spider_ex_pct": 66.90,
            "unseen_schema_pct": 77.3,
            "unseen_paraphrase_pct": 65.9,
            "py_cpu_p50_ms": 13.0,
        },
        {
            "id": "p3a_h6",
            "label": "P3a_H8 Champion (18.86M · Value+RLVR)",
            "subtitle": "12L ELECTRA + 2L RAT + 3L Dec · 21.39 MB INT8 (H8 GRPO · 73.6% Spider EX)",
            "src_dir": ROOT / "checkpoints/onnx_p3a_h8_grpo",
            "report": ROOT / "data/results/p3a_h8_grpo_onnx_report.json",
            "params_m": 18.86,
            "d_model": 256,
            "max_seq_len": 512,
            "value_grounded": True,
            "spider_ex_pct": 73.58,
            "unseen_schema_pct": 76.3,
            "unseen_paraphrase_pct": 64.5,
            "py_cpu_p50_ms": 19.7,
        },
    ]

    model_manifest: List[Dict[str, Any]] = []
    for spec in model_specs:
        mdir = models_out / spec["id"]
        mdir.mkdir(parents=True, exist_ok=True)
        src = spec["src_dir"]
        shutil.copy2(src / "p3a_encoder_int8.onnx", mdir / "encoder_int8.onnx")
        shutil.copy2(src / "p3a_decoder_int8.onnx", mdir / "decoder_int8.onnx")
        export_heads_bin(src / "p3a_heads_fp16.npz", mdir / "heads.bin", mdir / "heads.json")
        enc_b = (mdir / "encoder_int8.onnx").stat().st_size
        dec_b = (mdir / "decoder_int8.onnx").stat().st_size
        heads_b = (mdir / "heads.bin").stat().st_size
        rep = json.loads(spec["report"].read_text(encoding="utf-8"))
        model_manifest.append({
            "id": spec["id"],
            "label": spec["label"],
            "subtitle": spec["subtitle"],
            "params_m": spec["params_m"],
            "d_model": spec["d_model"],
            "max_seq_len": spec["max_seq_len"],
            "value_grounded": bool(spec.get("value_grounded", False)),
            "reported_int8_bundle_mb": rep["artifact_sizes"]["int8_bundle"]["total_with_tokenizer_mb"],
            "web_download_bytes": enc_b + dec_b + heads_b,
            "encoder_bytes": enc_b,
            "decoder_bytes": dec_b,
            "heads_bytes": heads_b,
            "spider_ex_pct": spec["spider_ex_pct"],
            "unseen_schema_pct": spec["unseen_schema_pct"],
            "unseen_paraphrase_pct": spec["unseen_paraphrase_pct"],
            "py_cpu_p50_ms": spec["py_cpu_p50_ms"],
        })
        print(f"Packed model {spec['id']:8s}: {(enc_b+dec_b+heads_b)/1e6:.2f} MB (reported INT8 bundle {rep['artifact_sizes']['int8_bundle']['total_with_tokenizer_mb']} MB)")

    (models_out / "manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n", encoding="utf-8")

    # 2. Extract compact WordPiece vocab.json (token list indexed by id)
    tok_json = json.loads((ROOT / "checkpoints/onnx_s4_13m/tokenizer/tokenizer.json").read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tok_json["model"]["vocab"]
    vocab_list = [""] * (max(vocab_map.values()) + 1)
    for tok, idx in vocab_map.items():
        vocab_list[idx] = tok
    (tok_out / "vocab.json").write_text(json.dumps(vocab_list, separators=(",", ":")), encoding="utf-8")
    print(f"Packed WordPiece vocab: {len(vocab_list)} tokens ({(tok_out / 'vocab.json').stat().st_size / 1024:.1f} KB)")

    # 3. Copy 6 official Spider dev SQLite DBs + build 2 Synthetic v2 unseen-schema SQLite DBs
    spider_records = load_spider_tables(ROOT / "data/raw/spider/tables.json")
    spider_schemas = {k: v.schema for k, v in spider_records.items()}
    spider_db_root = ROOT / "data/raw/spider/database"

    spider_picks = [
        (
            "concert_singer",
            "Concert & Singers (Spider Dev)",
            "Real multi-table Spider dev DB: stadiums, singers, concerts, and performances.",
            [
                "How many singers do we have?",
                "What are the names and countries of singers ordered by age descending?",
                "Show the stadium name and capacity with the highest capacity.",
                "List the name and theme of concerts held in 2014.",
                "Find the average age of singers from France.",
                "Delete all singers older than 50.",
            ],
        ),
        (
            "pets_1",
            "Students & Pets (Spider Dev)",
            "Real Spider dev DB: university students, pets, and ownership records.",
            [
                "How many pets have a weight greater than 10?",
                "Show the first name and age of all students ordered by age ascending.",
                "What is the maximum weight of dogs?",
                "Find the pet type and average weight for each pet type.",
                "Show the last name of students who are in major 600.",
            ],
        ),
        (
            "car_1",
            "Automakers & Cars (Spider Dev)",
            "Real 6-table Spider dev DB: continents, countries, car makers, models, and specs.",
            [
                "How many car makers are there?",
                "What are the full names of car makers in France?",
                "Show the top 5 cars with the highest horsepower.",
                "Find the average weight of cars made in 1980.",
                "List all distinct countries in Europe.",
            ],
        ),
        (
            "flight_2",
            "Airlines & Flights (Spider Dev)",
            "Real Spider dev DB: airlines, airports, and flight routes.",
            [
                "How many airlines are in the database?",
                "Find the names of all airlines from USA.",
                "Show the airport code and name for airports in New York.",
                "Count the number of flights for each airline.",
            ],
        ),
        (
            "dog_kennels",
            "Dog Kennels & Treatments (Spider Dev)",
            "Real 8-table Spider dev DB: owners, dogs, breeds, professionals, and treatments.",
            [
                "How many dogs are in the kennel?",
                "List the names and ages of all dogs ordered by age descending.",
                "What is the average cost of treatments?",
                "Show the first and last name of owners living in Virginia.",
            ],
        ),
        (
            "world_1",
            "World Countries & Cities (Spider Dev)",
            "Real Spider dev DB: 4,079 world cities, countries, and spoken languages.",
            [
                "What are the top 5 cities with the largest population?",
                "How many countries are in Asia?",
                "Show the name and surface area of the 3 largest countries.",
                "Find the average life expectancy of countries in Europe.",
            ],
        ),
    ]

    db_manifest: List[Dict[str, Any]] = []
    for db_id, title, desc, examples in spider_picks:
        src_db = spider_db_root / db_id / f"{db_id}.sqlite"
        dst_db = dbs_out / f"{db_id}.sqlite"
        shutil.copy2(src_db, dst_db)
        db_manifest.append({
            "id": db_id,
            "title": title,
            "source": "spider_dev",
            "description": desc,
            "bytes": dst_db.stat().st_size,
            "file": f"assets/dbs/{db_id}.sqlite",
            "schema": schema_to_web_json(spider_schemas[db_id]),
            "examples": examples,
        })

    # Add 2 Synthetic v2 unseen-schema DBs (showcasing abstention OOS + AMBIG live!)
    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    raw_fixtures = json.loads((synth_dir / "fixtures.json").read_text(encoding="utf-8"))
    val_unseen = load_jsonl(synth_dir / "val_unseen_schema.jsonl")
    seen_synth_dbs: List[str] = []
    for row in val_unseen:
        if row["db_id"] not in seen_synth_dbs:
            seen_synth_dbs.append(row["db_id"])
        if len(seen_synth_dbs) == 2:
            break

    for db_id in seen_synth_dbs:
        sc = _schema_from_dict(raw_schemas[db_id])
        fixtures = _fixtures_from_list(raw_fixtures[db_id])
        dst_db = dbs_out / f"{db_id}.sqlite"
        if dst_db.exists():
            dst_db.unlink()
        build_sqlite_fixture_db(sc, fixtures[0], dst_db)
        # Pick 3 normal + 1 OOS + 1 AMBIG example from val_unseen_schema
        norm_qs = [r["question"] for r in val_unseen if r["db_id"] == db_id and not r["abstained"]][:4]
        abs_qs = [r["question"] for r in val_unseen if r["db_id"] == db_id and r["abstained"]][:2]
        db_manifest.append({
            "id": db_id,
            "title": f"{db_id.replace('_', ' ').title()} (Unseen Schema + Abstention)",
            "source": "synthetic_v2_unseen",
            "description": "Held-out unseen-schema Synthetic v2 database demonstrating zero-shot schema linking and OOS/Ambiguous abstention.",
            "bytes": dst_db.stat().st_size,
            "file": f"assets/dbs/{db_id}.sqlite",
            "schema": schema_to_web_json(sc),
            "examples": norm_qs + abs_qs,
        })

    (dbs_out / "manifest.json").write_text(json.dumps(db_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(db_manifest)} playable SQLite DBs ({sum(d['bytes'] for d in db_manifest)/1024:.1f} KB total)")

    # 4. Generate 30 Golden Python-to-JS Parity Fixtures (including exact S4 ONNX INT8 predictions!)
    el_tok = HFWordPieceWrapper("google/electra-small-discriminator")
    s4_runner = ONNXPointerIRRunner(
        ROOT / "checkpoints/onnx_s4_13m/p3a_encoder_int8.onnx",
        ROOT / "checkpoints/onnx_s4_13m/p3a_decoder_int8.onnx",
        ROOT / "checkpoints/onnx_s4_13m/p3a_heads_fp16.npz",
        d_model=256,
        intra_op_threads=4,
    )
    sp_dev = load_jsonl(ROOT / "data/spider_v1_slice/spider_dev_tier1.jsonl")
    pick_sp = [r for r in sp_dev if r["db_id"] in {p[0] for p in spider_picks}][:20]
    pick_sy = [r for r in val_unseen if r["db_id"] in set(seen_synth_dbs)][:10]

    fixtures_out: List[Dict[str, Any]] = []
    for r in pick_sp + pick_sy:
        db_id = r["db_id"]
        sc = spider_schemas[db_id] if db_id in spider_schemas else _schema_from_dict(raw_schemas[db_id])
        q_toks = tokenize_question(r["question"])
        enc = encode_example(q_toks, sc, el_tok, max_seq_len=384)
        mask = PointerIRGrammarMask(sc, len(q_toks), type_constrained=True)

        # Gold tokens compiled
        gold_toks = expand_ir_tokens(r["pointer_ir_tokens"])
        step_allowed = []
        for s in range(1, len(gold_toks)):
            step_allowed.append(sorted(mask.allowed_tokens(gold_toks[:s])))

        gold_comp = compile_ir(parse_ir(gold_toks), sc, q_toks)
        pred_toks, _te, _tt = s4_runner.decode_constrained(enc, sc, len(q_toks))
        pred_sql = None
        pred_params = None
        pred_abstain = None
        try:
            pc = compile_ir(parse_ir(pred_toks), sc, q_toks)
            pred_sql = pc.sql
            pred_params = list(pc.params)
            pred_abstain = pc.abstain_reason.value if pc.abstained and pc.abstain_reason else None
        except Exception as exc:  # noqa: BLE001
            pred_abstain = f"COMPILE_ERR:{exc}"

        fixtures_out.append({
            "id": r["id"],
            "db_id": db_id,
            "question": r["question"],
            "question_tokens": q_toks,
            "schema": schema_to_web_json(sc),
            "encoded": {
                "input_ids": enc.input_ids,
                "q_anchor_pos": enc.q_anchor_pos,
                "t_anchor_pos": enc.t_anchor_pos,
                "c_anchor_pos": enc.c_anchor_pos,
                "fk_pairs": [list(p) for p in enc.fk_pairs],
                "rel_matrix": enc.rel_matrix,
            },
            "gold_tokens": gold_toks,
            "gold_step_allowed": step_allowed,
            "gold_compiled_sql": gold_comp.sql,
            "gold_compiled_params": list(gold_comp.params),
            "gold_abstained": gold_comp.abstained,
            "s4_int8_pred_tokens": pred_toks,
            "s4_int8_pred_sql": pred_sql,
            "s4_int8_pred_params": pred_params,
            "s4_int8_pred_abstain": pred_abstain,
        })

    (WEB_DIR / "engine").mkdir(parents=True, exist_ok=True)
    pf_path = WEB_DIR / "engine/parity_fixtures.json"
    pf_path.write_text(json.dumps(fixtures_out), encoding="utf-8")
    print(f"Generated {len(fixtures_out)} Python-to-JS golden parity fixtures ({pf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
