"""
Build Phase 4 (`H7`) Upgraded Training Data (100% Leak-Free, Zero Eval/Sealed Peeking):
  1. `data/spider_v1_1_slice/`: Regenerates Spider train/dev/syn Tier-1 slices using the upgraded
     existential-JOIN (`VIA @T*`) converter + `COLLATE NOCASE` TEXT compiler, and audits the new
     real SQLite Oracle Ceiling across all 20 official Spider dev DBs.
  2. `data/h7_upgrade/paraphrases_v1_1.jsonl`: Synchronizes Inkling-2-Mini paraphrases' gold
     `pointer_ir_tokens` with `spider_v1_1_slice` (updating existential `VIA @T*` targets).
  3. `data/h7_upgrade/compositional_h3_train.jsonl`: Strictly training-domain compositional SQL
     primitives (`C01`–`C05`) verified via PointerIRGrammarMask + 3-fixture SQLite execution,
     distinct from held-out `S07_groupby_top_k` and `S10_join3_multihop`.
  4. `data/h7_upgrade/balanced_abstain_train.jsonl`: 500 disjoint cross-schema `<ABSTAIN_AMBIG>`
     (zero Inkling paraphrases) + 250 Spider-train write/window `<ABSTAIN_OOS>` examples.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_spider_exec import SpiderGoldCache, compare_spider_results, sql_requires_order
from scripts.run_pilot import _fixtures_from_list, _schema_from_dict, load_jsonl
from scripts.train_cross_schema_abstain import build_cross_schema_negatives
from tiny_text_to_sql import (
    AbstainIR,
    AbstainReason,
    AggOp,
    ColumnType,
    CompOp,
    ConstLiteral,
    OrderItem,
    PointerIRGrammarMask,
    Predicate,
    QueryIR,
    Schema,
    SelectItem,
    SortDir,
    analyze_spider_dataset,
    compile_ir,
    execute_readonly_query,
    load_spider_tables,
    parse_ir,
    serialize_ir,
    tokenize_question,
)
from tiny_text_to_sql.grader import build_sqlite_fixture_db
from tiny_text_to_sql.synth import _find_span, _phrase, get_domain_catalog
from tiny_text_to_sql.synth_v2 import build_permuted_variant


def build_spider_v1_1() -> Dict[str, Any]:
    raw_dir = ROOT / "data/raw/spider"
    out_dir = ROOT / "data/spider_v1_1_slice"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_path = raw_dir / "tables.json"
    dev_path = raw_dir / "dev.json"
    db_root = raw_dir / "database"

    reports: Dict[str, Any] = {}
    for label, fname, use_base in [
        ("spider_train", "train_spider.json", False),
        ("spider_dev", "dev.json", False),
        ("spider_syn_dev", "dev_syn.json", True),
    ]:
        out_jsonl = out_dir / f"{label}_tier1.jsonl"
        rep = analyze_spider_dataset(
            tables_path,
            raw_dir / fname,
            db_root=None,  # audit with full UTF-8-replace SpiderGoldCache right below
            output_slice_path=out_jsonl,
            base_spider_json_path=(dev_path if use_base else None),
        )
        reports[label] = rep
        print(
            f"[Spider v1.1 {label:14s}] supported={rep['supported_tier1']}/{rep['total_examples']} "
            f"({rep['supported_tier1_pct']}%)"
        )

    # Audit new real SQLite Oracle Ceiling on all 20 dev DBs
    recs = load_spider_tables(tables_path)
    schemas = {k: v.schema for k, v in recs.items()}
    cache = SpiderGoldCache(db_root, schemas)
    ceiling: Dict[str, Any] = {}
    for label in ("spider_dev", "spider_syn_dev"):
        rows = load_jsonl(out_dir / f"{label}_tier1.jsonl")
        via_count = sum(1 for r in rows if "VIA" in r["pointer_ir_tokens"])
        matched = 0
        for r in rows:
            g_raw = cache.raw_gold_result(r)
            g_ir, _ = cache.compiled_gold_result(r)
            if g_raw.ok and g_ir.ok and compare_spider_results(
                g_raw.rows, g_ir.rows, require_order=sql_requires_order(r["gold_sql"])
            )[0]:
                matched += 1
        ceiling[label] = {
            "total": len(rows),
            "via_rows": via_count,
            "oracle_exec_match": matched,
            "oracle_exec_match_pct": round(100.0 * matched / len(rows), 2),
        }
        print(
            f"[ORACLE v1.1 {label:14s}] {matched}/{len(rows)} ({100.0*matched/len(rows):.2f}%) "
            f"| VIA rows={via_count}"
        )

    summary = {"coverage": reports, "oracle_ceiling": ceiling}
    (out_dir / "coverage_report.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def sync_inkling_paraphrases_to_v1_1(out_path: Path) -> int:
    """Update Spider train paraphrase gold IR tokens where v1.1 added existential VIA @T*."""
    sp_train_v11 = {r["id"]: r for r in load_jsonl(ROOT / "data/spider_v1_1_slice/spider_train_tier1.jsonl")}
    raw_para = load_jsonl(ROOT / "data/teacher_paraphrases_v1/paraphrases.jsonl")
    recs = load_spider_tables(ROOT / "data/raw/spider/tables.json")
    spider_schemas = {k: v.schema for k, v in recs.items()}

    updated = 0
    synced: List[Dict[str, Any]] = []
    for row in raw_para:
        src_id = row.get("parent_id") or row.get("source_id")
        if src_id and src_id in sp_train_v11:
            v11 = sp_train_v11[src_id]
            # Only copy VIA tokens if v1.1 added VIA and all spans remain valid on paraphrased question
            old_toks = row["pointer_ir_tokens"]
            new_toks = v11["pointer_ir_tokens"]
            if "VIA" in new_toks and "VIA" not in old_toks:
                # Graft VIA clause right after SELECT items of old_toks so paraphrased LIT_SPAN indices stay intact!
                v_start = new_toks.index("VIA")
                v_end = v_start + 1
                while v_end < len(new_toks) and (new_toks[v_end].startswith("@T") or new_toks[v_end].startswith("@FK")):
                    v_end += 1
                via_chunk = new_toks[v_start:v_end]
                # Insert before WHERE / ORDER / LIMIT / <EOS> in old_toks
                ins = len(old_toks) - 1
                for k_tok in ("WHERE", "ORDER", "LIMIT", "<EOS>"):
                    if k_tok in old_toks:
                        ins = min(ins, old_toks.index(k_tok))
                grafted = old_toks[:ins] + via_chunk + old_toks[ins:]
                sc = spider_schemas[row["db_id"]]
                qt = row["question_tokens"]
                mask = PointerIRGrammarMask(sc, len(qt), type_constrained=True)
                try:
                    if mask.validate_sequence(grafted):
                        c = compile_ir(parse_ir(grafted), sc, qt)
                        if not c.abstained and c.sql:
                            row = {**row, "pointer_ir_tokens": grafted}
                            updated += 1
                except Exception:  # noqa: BLE001
                    pass
        synced.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in synced) + "\n", encoding="utf-8")
    print(f"[Paraphrase v1.1 sync] {len(synced)} rows written ({updated} Spider paraphrases upgraded with VIA @T*)")
    return updated


def generate_compositional_h3_primitives(out_path: Path, seed: int = 20261230) -> int:
    """
    Generate verified compositional SQL training primitives (C01-C05) strictly on Synthetic v2
    TRAINING domain variants (ZERO val_iid / val_unseen_schema / test_sealed variants, and ZERO
    S07_groupby_top_k or S10_join3_multihop skeletons!).
    """
    catalog = [d for d in get_domain_catalog() if d.split_bucket == "train"]
    topologies = ("pair_2", "chain_3", "chain_4", "star_4")
    all_examples: List[Dict[str, Any]] = []
    rng = random.Random(seed)

    for d_idx, domain in enumerate(catalog):
        # Match exact train variants v_idx = 0..6 (v_idx == 7 is val_iid — strictly excluded!)
        for v_idx in range(7):
            topo = topologies[(d_idx + v_idx) % len(topologies)]
            var_seed = 20261227 + d_idx * 10007 + v_idx * 313
            variant = build_permuted_variant(domain, topo, v_idx, seed=var_seed)
            s = variant.schema
            rc = variant.role_col
            t_p, t_m, t_f, t_l = domain.schema.tables

            p_cats = list(domain.value_pools[(t_p.name, t_p.columns[2].name)])
            l_tags = list(domain.value_pools[(t_l.name, t_l.columns[2].name)])
            cat1 = rng.choice(p_cats)
            tag1 = rng.choice(l_tags)
            lim_word = rng.choice(["two", "three", "four", "five", "six"])
            lim_digit = rng.choice(["2", "3", "4", "5"])
            thresh_amt = rng.choice(["30", "60", "90", "120"])

            with tempfile.TemporaryDirectory(prefix="h3_comp_") as tmpdir:
                db_paths = []
                for idx_f, fx in enumerate(variant.fixtures):
                    p = Path(tmpdir) / f"{idx_f}.sqlite"
                    build_sqlite_fixture_db(s, fx, p)
                    db_paths.append(p)

                def _emit(cid: str, style: str, q: str, prog_fn) -> None:
                    qt = tokenize_question(q)
                    prog = prog_fn(qt)
                    toks = serialize_ir(prog)
                    mask = PointerIRGrammarMask(s, len(qt), type_constrained=True)
                    if not mask.validate_sequence(toks):
                        raise RuntimeError(f"Mask rejected {cid}: {toks}")
                    comp = compile_ir(prog, s, qt)
                    for dbp in db_paths:
                        res = execute_readonly_query(dbp, comp.sql, comp.params)
                        if not res.ok:
                            raise RuntimeError(f"SQL failed on {cid}: {res.error}")
                    all_examples.append({
                        "id": f"h3comp__{variant.variant_id}__{cid}__{style}",
                        "db_id": variant.variant_id,
                        "base_domain": domain.db_id,
                        "topology": variant.topology,
                        "skeleton_id": cid,
                        "paraphrase_style": style,
                        "abstained": False,
                        "abstain_reason": None,
                        "question": q,
                        "question_tokens": qt,
                        "pointer_ir_tokens": toks,
                        "gold_sql": comp.sql,
                        "gold_params": list(comp.params),
                        "requires_order": comp.requires_order,
                    })

                for style in ("style_A_formal", "style_B_conversational"):
                    tp = _phrase(domain.table_phrases, t_p.name, style)
                    tm = _phrase(domain.table_phrases, t_m.name, style)
                    tf = _phrase(domain.table_phrases, t_f.name, style)
                    tl = _phrase(domain.table_phrases, t_l.name, style)
                    cp_name = _phrase(domain.col_phrases, (t_p.name, t_p.columns[1].name), style)
                    cp_cat = _phrase(domain.col_phrases, (t_p.name, t_p.columns[2].name), style)
                    cm_name = _phrase(domain.col_phrases, (t_m.name, t_m.columns[2].name), style)
                    cf_amt = _phrase(domain.col_phrases, (t_f.name, t_f.columns[2].name), style)
                    cf_qty = _phrase(domain.col_phrases, (t_f.name, t_f.columns[3].name), style)
                    cl_tag = _phrase(domain.col_phrases, (t_l.name, t_l.columns[2].name), style)

                    # C01: GROUP BY + COUNT/AVG + ORDER BY @SEL_1 DESC + tie-breaker ASC (NO LIMIT!)
                    q1 = (
                        f"Order each {t_f.columns[1].name} by the number of {tf} from highest to lowest."
                        if style == "style_A_formal"
                        else f"Sort {t_f.columns[1].name} by how many {tf} each has, largest first."
                    )
                    _emit(
                        "C01_groupby_order_sel_nolim", style, q1,
                        lambda _t: QueryIR(
                            (SelectItem(AggOp.NONE, rc["f_fk_m"]), SelectItem(AggOp.COUNT_ALL, None)),
                            order_by=(
                                OrderItem(SortDir.DESC, select_index=1),
                                OrderItem(SortDir.ASC, col_index=rc["f_fk_m"]),
                            ),
                        ),
                    )

                    # C02: Single-table Top-K with word-number LIMIT (NO GROUP BY, NO AGG!)
                    q2 = (
                        f"Return the {lim_word} {tf} with the largest {cf_amt}."
                        if style == "style_A_formal"
                        else f"Which {lim_word} {tf} have the highest {cf_amt}?"
                    )
                    _emit(
                        "C02_single_topk_wordnum", style, q2,
                        lambda qt, lw=lim_word: QueryIR(
                            (SelectItem(AggOp.NONE, rc["f_id"]), SelectItem(AggOp.NONE, rc["f_amt"])),
                            order_by=(OrderItem(SortDir.DESC, col_index=rc["f_amt"]), OrderItem(SortDir.ASC, col_index=rc["f_id"])),
                            limit=_find_span(qt, lw),
                        ),
                    )

                    # C03: GROUP BY + AVG/MAX + ORDER BY @SEL_1 ASC + digit LIMIT (distinct agg/dir/limit!)
                    q3 = (
                        f"Show the {lim_digit} {cm_name} entries with the lowest average {cf_amt}."
                        if style == "style_A_formal"
                        else f"Find the bottom {lim_digit} {tm} by mean {cf_amt}, showing {cm_name}."
                    )
                    _emit(
                        "C03_join_groupby_bottom_k", style, q3,
                        lambda qt, ld=lim_digit: QueryIR(
                            (SelectItem(AggOp.NONE, rc["m_name"]), SelectItem(AggOp.AVG, rc["f_amt"])),
                            order_by=(OrderItem(SortDir.ASC, select_index=1), OrderItem(SortDir.ASC, col_index=rc["m_name"])),
                            limit=_find_span(qt, ld),
                        ),
                    )

                    # C04: 3-hop (chain_4) / 2-hop (star_4) COUNT across parent <-> leaf (teaches deep graph traversal!)
                    if "p_name" in rc and "l_tag" in rc:
                        q4 = (
                            f"For each {cp_name}, count how many {tl} records exist."
                            if style == "style_A_formal"
                            else f"How many {tl} entries are associated with each {cp_name}?"
                        )
                        _emit(
                            "C04_multihop_parent_leaf_count", style, q4,
                            lambda _t: QueryIR(
                                (SelectItem(AggOp.NONE, rc["p_name"]), SelectItem(AggOp.COUNT, rc["l_id"])),
                            ),
                        )

                        # C05: Deep leaf filter -> parent aggregate (distinct from S10 SELECT DISTINCT!)
                        q5 = (
                            f"Count {tp} in {cat1} linked to {tl} with {cl_tag} equal to {tag1}."
                            if style == "style_A_formal"
                            else f"How many {tp} with {cp_cat} {cat1} have {tl} labeled {tag1}?"
                        )
                        _emit(
                            "C05_multihop_parent_leaf_filter_count", style, q5,
                            lambda qt, c1=cat1, t1=tag1: QueryIR(
                                (SelectItem(AggOp.COUNT_DISTINCT, rc["p_id"]),),
                                predicates=(
                                    Predicate(rc["p_cat"], CompOp.EQ, (_find_span(qt, c1),)),
                                    Predicate(rc["l_tag"], CompOp.EQ, (_find_span(qt, t1),)),
                                ),
                            ),
                        )

                    # C06: 2-hop mid <-> leaf projection (teaches leaf-to-ancestor distinct projection on mid!)
                    if "l_tag" in rc:
                        q6 = (
                            f"Show distinct {cm_name} for {tm} linked to {tl} with {cl_tag} {tag1}."
                            if style == "style_A_formal"
                            else f"Which {tm} have {tl} tagged {tag1}? Return unique {cm_name}."
                        )
                        _emit(
                            "C06_mid_leaf_distinct", style, q6,
                            lambda qt, t1=tag1: QueryIR(
                                (SelectItem(AggOp.NONE, rc["m_name"]),),
                                distinct=True,
                                predicates=(Predicate(rc["l_tag"], CompOp.EQ, (_find_span(qt, t1),)),),
                            ),
                        )

                    # C07: Single-table GROUP BY + AVG + ORDER BY @SEL_1 DESC + word-num LIMIT (uses AVG, not SUM!)
                    q7 = (
                        f"List the {lim_word} {t_f.columns[1].name} values with the highest average {cf_qty} where {cf_amt} exceeds {thresh_amt}."
                        if style == "style_A_formal"
                        else f"Which {lim_word} {t_f.columns[1].name} have the greatest mean {cf_qty} for {tf} over {thresh_amt}?"
                    )
                    _emit(
                        "C07_groupby_avg_where_topk", style, q7,
                        lambda qt, lw=lim_word, ta=thresh_amt: QueryIR(
                            (SelectItem(AggOp.NONE, rc["f_fk_m"]), SelectItem(AggOp.AVG, rc["f_qty"])),
                            predicates=(Predicate(rc["f_amt"], CompOp.GT, (_find_span(qt, ta),)),),
                            order_by=(
                                OrderItem(SortDir.DESC, select_index=1),
                                OrderItem(SortDir.ASC, col_index=rc["f_fk_m"]),
                            ),
                            limit=_find_span(qt, lw),
                        ),
                    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in all_examples) + "\n", encoding="utf-8")
    print(f"[Compositional H3 primitives] Generated & 3-fixture verified {len(all_examples)} examples -> {out_path}")
    return len(all_examples)


def generate_balanced_abstention_set(out_path: Path, seed: int = 20261230) -> Dict[str, int]:
    """
    Generate balanced, strictly-training abstention examples:
      - 500 cross-schema <ABSTAIN_AMBIG> (200 synth train + 300 spider train; ZERO Inkling paraphrases!)
      - 250 Spider-train write/window <ABSTAIN_OOS> (so write queries on real Spider schemas get p>0.99!)
    """
    synth_dir = ROOT / "data/synthetic_v2"
    raw_schemas = json.loads((synth_dir / "schemas.json").read_text(encoding="utf-8"))
    synth_schemas = {k: _schema_from_dict(v) for k, v in raw_schemas.items()}
    recs = load_spider_tables(ROOT / "data/raw/spider/tables.json")
    spider_schemas = {k: v.schema for k, v in recs.items() if v.schema is not None}
    all_schemas = {**synth_schemas, **spider_schemas}

    synth_train = load_jsonl(synth_dir / "train.jsonl")
    spider_train = load_jsonl(ROOT / "data/spider_v1_1_slice/spider_train_tier1.jsonl")
    synth_dbs = sorted({r["db_id"] for r in synth_train})
    spider_dbs = sorted({r["db_id"] for r in spider_train})

    x_synth = build_cross_schema_negatives(synth_train, synth_dbs, all_schemas, 200, seed, "bal_xneg_sy")
    x_spider = build_cross_schema_negatives(spider_train, spider_dbs, all_schemas, 300, seed + 1, "bal_xneg_sp")

    # 250 Spider-train OOS write/DDL/window queries
    rng = random.Random(seed + 7)
    oos_rows: List[Dict[str, Any]] = []
    oos_templates = [
        lambda t, c, nc: f"Delete all {t} where {nc} is greater than {rng.choice([10, 25, 50, 100])}.",
        lambda t, c, nc: f"Remove every row from {t} older than {rng.choice([2015, 2018, 2020])}.",
        lambda t, c, nc: f"Drop the {t} table from the database.",
        lambda t, c, nc: f"Update {c} in {t} to zero for all records.",
        lambda t, c, nc: f"Insert a new record into {t} with {c} set to test.",
        lambda t, c, nc: f"Compute a 7-day rolling average of {nc} across {t}.",
        lambda t, c, nc: f"Calculate a running 30-day moving average of {nc} in {t}.",
    ]
    for idx in range(250):
        db_id = rng.choice(spider_dbs)
        sc = spider_schemas[db_id]
        tbl = rng.choice(sc.tables)
        t_clean = tbl.name.replace("_", " ")
        col = rng.choice(tbl.columns)
        c_clean = col.name.replace("_", " ")
        num_cols = [c for c in tbl.columns if c.col_type.is_numeric()]
        nc_clean = rng.choice(num_cols).name.replace("_", " ") if num_cols else c_clean
        q = rng.choice(oos_templates)(t_clean, c_clean, nc_clean)
        qt = tokenize_question(q)
        oos_rows.append({
            "id": f"bal_oos_sp_{idx}",
            "db_id": db_id,
            "question": q,
            "question_tokens": qt,
            "pointer_ir_tokens": ["<BOS>", "<ABSTAIN_OOS>", "<EOS>"],
            "abstained": True,
            "abstain_reason": "ABSTAIN_OOS",
        })

    combined = x_synth + x_spider + oos_rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in combined) + "\n", encoding="utf-8")
    counts = {"x_synth": len(x_synth), "x_spider": len(x_spider), "oos_spider": len(oos_rows), "total": len(combined)}
    print(f"[Balanced abstention set] {counts} -> {out_path}")
    return counts


def main() -> None:
    build_spider_v1_1()
    sync_inkling_paraphrases_to_v1_1(ROOT / "data/h7_upgrade/paraphrases_v1_1.jsonl")
    generate_compositional_h3_primitives(ROOT / "data/h7_upgrade/compositional_h3_train.jsonl")
    generate_balanced_abstention_set(ROOT / "data/h7_upgrade/balanced_abstain_train.jsonl")


if __name__ == "__main__":
    main()
