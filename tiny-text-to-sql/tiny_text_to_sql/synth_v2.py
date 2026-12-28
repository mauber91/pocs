"""
Synthetic v2 multi-topology, slot-permuted schema/fixture/query factory.

Directly addresses the fixed-topology / fixed-@C* shortcut confounder identified in Journal Entry #002:
- Varies relational topologies across 4 shapes: 2-table pair, 3-table chain, 4-table chain, 4-table star.
- Randomly permutes table order, column order, and optional distractor columns per schema variant so
  semantic roles never live at fixed @T* or @C* positions.
- Scales training/validation volume (~2,400+ verified examples) and expands `val_iid` to cover all
  seen skeletons via varied literal draws and wording templates.
- Preserves strict disjoint splits (unseen schema, unseen skeleton, unseen paraphrase, sealed test).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .compiler import compile_ir
from .grader import DatabaseFixture, build_sqlite_fixture_db, execute_readonly_query
from .grammar_mask import PointerIRGrammarMask
from .ir import (
    AbstainIR,
    AbstainReason,
    AggOp,
    CompOp,
    ConstLiteral,
    OrderItem,
    Predicate,
    ProgramIR,
    QueryIR,
    SelectItem,
    SortDir,
    SpanLiteral,
    serialize_ir,
    tokenize_question,
)
from .schema import Column, ColumnType, ForeignKey, Schema, Table
from .synth import (
    DomainSpec,
    HELD_OUT_SKELETONS,
    HELD_OUT_STYLES,
    _find_span,
    _fixture_to_dict,
    _phrase,
    _schema_to_dict,
    generate_fixtures_for_domain,
    get_domain_catalog,
    query_ir_to_json_ir,
)


DISTRACTOR_POOL: Tuple[Tuple[str, ColumnType, Tuple[Any, ...]], ...] = (
    ("notes", ColumnType.TEXT, ("ok", "checked", None, "urgent")),
    ("priority_rank", ColumnType.INT, (1, 2, 3, 4)),
    ("audit_tag", ColumnType.TEXT, ("v1", "v2", "auto", None)),
    ("weight_factor", ColumnType.REAL, (1.0, 1.5, 2.0, 0.5)),
    ("updated_on", ColumnType.DATE, ("2025-11-01", "2026-01-01", "2026-02-15")),
    ("archived", ColumnType.BOOL, (0, 0, 1, 0)),
)


@dataclass(frozen=True)
class PermutedVariant:
    """A topology-varied, table/column-permuted realization of a DomainSpec."""

    variant_id: str
    base_db_id: str
    topology: str  # "chain_4", "star_4", "chain_3", "pair_2"
    schema: Schema
    fixtures: Tuple[DatabaseFixture, ...]
    # Map logical role name -> @C* index in this permuted schema
    role_col: Dict[str, int]
    # Active table names by logical role ("parent", "mid", "fact", "leaf")
    role_table: Dict[str, str]


def build_permuted_variant(
    domain: DomainSpec,
    topology: str,
    variant_idx: int,
    seed: int,
) -> PermutedVariant:
    """
    Build a topology-varied, table- and column-permuted Schema + 3 matching DatabaseFixtures.

    Logical roles preserved across topologies:
      - pair_2:  mid <- fact
      - chain_3: parent <- mid <- fact
      - chain_4: parent <- mid <- fact <- leaf
      - star_4:  fact has FKs directly to parent, mid, and leaf
    """
    rng = random.Random(seed)
    base_tables = domain.schema.tables
    t_p, t_m, t_f, t_l = base_tables
    base_fixtures = generate_fixtures_for_domain(domain, seed=seed + 37)

    # Select active tables and FKs for this topology
    if topology == "pair_2":
        active_specs = [("mid", t_m), ("fact", t_f)]
        active_fks = [ForeignKey(t_f.name, t_f.columns[1].name, t_m.name, "id")]
    elif topology == "chain_3":
        active_specs = [("parent", t_p), ("mid", t_m), ("fact", t_f)]
        active_fks = [
            ForeignKey(t_m.name, t_m.columns[1].name, t_p.name, "id"),
            ForeignKey(t_f.name, t_f.columns[1].name, t_m.name, "id"),
        ]
    elif topology == "chain_4":
        active_specs = [("parent", t_p), ("mid", t_m), ("fact", t_f), ("leaf", t_l)]
        active_fks = list(domain.schema.foreign_keys)
    elif topology == "star_4":
        # Star schema: fact links directly to mid (existing FK), parent (extra FK), and leaf (extra FK)
        active_specs = [("parent", t_p), ("mid", t_m), ("fact", t_f), ("leaf", t_l)]
        active_fks = [
            ForeignKey(t_f.name, t_f.columns[1].name, t_m.name, "id"),
            ForeignKey(t_f.name, f"{t_p.name}_ref_id", t_p.name, "id"),
            ForeignKey(t_f.name, f"{t_l.name}_ref_id", t_l.name, "id"),
        ]
    else:
        raise ValueError(f"Unknown topology: {topology}")

    # Inject 1-2 random distractor columns per table and permute column order
    distractors_by_table: Dict[str, List[Tuple[Column, Tuple[Any, ...]]]] = {}
    permuted_tables: List[Tuple[str, Table, List[int]]] = []  # (role, Table, orig_or_neg_idx_order)

    # First collect original column lists + any topology-added columns
    table_orig_cols: Dict[str, List[Column]] = {}
    for role, tbl in active_specs:
        cols = list(tbl.columns)
        if topology == "pair_2" and role == "mid":
            # Drop dangling FK to parent when parent isn't in pair_2
            cols = [c for i, c in enumerate(cols) if i != 1]
        elif topology == "star_4":
            if role == "mid":
                cols = [c for i, c in enumerate(cols) if i != 1]
            elif role == "leaf":
                cols = [c for i, c in enumerate(cols) if i != 1]
            elif role == "fact":
                cols.append(Column(f"{t_p.name}_ref_id", ColumnType.INT, nullable=False))
                cols.append(Column(f"{t_l.name}_ref_id", ColumnType.INT, nullable=False))
        table_orig_cols[tbl.name] = cols

    for role, tbl in active_specs:
        base_cols = table_orig_cols[tbl.name]
        existing_names = {c.name.lower() for c in base_cols}
        n_dist = rng.randint(0, 2)
        chosen_dist = []
        for d_name, d_type, d_pool in rng.sample(DISTRACTOR_POOL, k=n_dist):
            if d_name.lower() not in existing_names:
                chosen_dist.append((Column(d_name, d_type, nullable=True), d_pool))
                existing_names.add(d_name.lower())
        distractors_by_table[tbl.name] = chosen_dist

        all_cols = base_cols + [c for c, _ in chosen_dist]
        order = list(range(len(all_cols)))
        rng.shuffle(order)
        shuffled_cols = tuple(all_cols[i] for i in order)
        permuted_tables.append((role, Table(tbl.name, shuffled_cols), order))

    # Randomly permute TABLE order too!
    rng.shuffle(permuted_tables)
    variant_id = f"{domain.db_id}__{topology}__v{variant_idx}"
    schema = Schema(
        db_id=variant_id,
        tables=tuple(t for _, t, _ in permuted_tables),
        foreign_keys=tuple(active_fks),
    )

    # Rebuild 3 fixtures matching the exact permuted column orders and star/pair adjustments
    new_fixtures: List[DatabaseFixture] = []
    for fx_idx, base_fx in enumerate(base_fixtures):
        fx_rng = random.Random(seed + fx_idx * 97 + 13)
        new_rows_by_table: Dict[str, List[Tuple[Any, ...]]] = {}

        # Precompute parent & leaf id lists for star_4 fact links
        p_ids = [r[0] for r in base_fx.rows_by_table[t_p.name]]
        l_rows_raw = base_fx.rows_by_table[t_l.name]
        # Ensure star_4 always has >=1 leaf row if fact has rows
        if topology == "star_4" and not l_rows_raw and base_fx.rows_by_table[t_f.name]:
            l_tag = domain.value_pools[(t_l.name, t_l.columns[2].name)][0]
            l_rows_raw = [(1, 1, l_tag)]
        l_ids = [r[0] for r in l_rows_raw]

        for role, tbl, order in permuted_tables:
            raw_rows = l_rows_raw if role == "leaf" else base_fx.rows_by_table[tbl.name]
            built_rows: List[Tuple[Any, ...]] = []
            for r_i, raw in enumerate(raw_rows):
                row_vals = list(raw)
                if topology == "pair_2" and role == "mid":
                    row_vals = [v for i, v in enumerate(row_vals) if i != 1]
                elif topology == "star_4":
                    if role in ("mid", "leaf"):
                        row_vals = [v for i, v in enumerate(row_vals) if i != 1]
                    elif role == "fact":
                        row_vals.append(p_ids[r_i % len(p_ids)])
                        row_vals.append(l_ids[r_i % len(l_ids)])
                # Append distractor values
                for _, d_pool in distractors_by_table[tbl.name]:
                    row_vals.append(fx_rng.choice(d_pool))
                # Apply column permutation
                built_rows.append(tuple(row_vals[i] for i in order))
            new_rows_by_table[tbl.name] = built_rows
        new_fixtures.append(DatabaseFixture(base_fx.fixture_id, new_rows_by_table))

    # Build dynamic role -> @C* index map (zero hardcoded indices!)
    role_table = {role: tbl.name for role, tbl, _ in permuted_tables}
    role_col: Dict[str, int] = {}
    if "parent" in role_table:
        role_col["p_id"] = schema.column_index_of(t_p.name, "id")
        role_col["p_name"] = schema.column_index_of(t_p.name, t_p.columns[1].name)
        role_col["p_cat"] = schema.column_index_of(t_p.name, t_p.columns[2].name)
    if "mid" in role_table:
        role_col["m_id"] = schema.column_index_of(t_m.name, "id")
        role_col["m_name"] = schema.column_index_of(t_m.name, t_m.columns[2].name)
        role_col["m_flag"] = schema.column_index_of(t_m.name, t_m.columns[3].name)
    if "fact" in role_table:
        role_col["f_id"] = schema.column_index_of(t_f.name, "id")
        role_col["f_fk_m"] = schema.column_index_of(t_f.name, t_f.columns[1].name)
        role_col["f_amt"] = schema.column_index_of(t_f.name, t_f.columns[2].name)
        role_col["f_qty"] = schema.column_index_of(t_f.name, t_f.columns[3].name)
        role_col["f_date"] = schema.column_index_of(t_f.name, t_f.columns[4].name)
    if "leaf" in role_table:
        role_col["l_id"] = schema.column_index_of(t_l.name, "id")
        role_col["l_tag"] = schema.column_index_of(t_l.name, t_l.columns[2].name)

    return PermutedVariant(
        variant_id=variant_id,
        base_db_id=domain.db_id,
        topology=topology,
        schema=schema,
        fixtures=tuple(new_fixtures),
        role_col=role_col,
        role_table=role_table,
    )


def _query_ir_to_json_ir_v2(
    program: ProgramIR,
    schema: Schema,
    compiled,
    question_tokens: Sequence[str],
) -> Dict[str, Any]:
    out = query_ir_to_json_ir(program, schema, compiled, question_tokens)
    if isinstance(program, QueryIR):
        if program.via_tables:
            out["via_tables"] = [schema.get_table(t).name for t in program.via_tables]
        if program.via_fks:
            out["via_fks"] = list(program.via_fks)
    return out


def generate_examples_for_variant(
    domain: DomainSpec,
    variant: PermutedVariant,
    seed: int,
    styles: Sequence[str] = ("style_A_formal", "style_B_conversational", "style_C_synonym"),
    round_idx: int = 0,
) -> List[Dict[str, Any]]:
    """
    Generate verified Pointer-IR / JSON-IR / SQL examples for a topology-varied, slot-permuted schema.
    Validates EVERY example through both `PointerIRGrammarMask` and 3-fixture SQLite execution.
    """
    rng = random.Random(seed)
    s = variant.schema
    rc = variant.role_col
    t_p, t_m, t_f, t_l = domain.schema.tables

    p_cats = list(domain.value_pools[(t_p.name, t_p.columns[2].name)])
    m_names = list(domain.value_pools[(t_m.name, t_m.columns[2].name)])
    l_tags = list(domain.value_pools[(t_l.name, t_l.columns[2].name)])

    rng.shuffle(p_cats)
    rng.shuffle(m_names)
    rng.shuffle(l_tags)

    cat1, cat2 = p_cats[0], p_cats[1]
    tag1 = l_tags[0]
    m_prefix = m_names[0][: rng.choice([2, 3])]
    thresh_amt = rng.choice(["40", "50", "75", "100", "125", "150", "200"])
    thresh_qty = rng.choice(["3", "5", "8", "10", "12"])
    cut_date = rng.choice(["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01"])
    lim_word = rng.choice(["two", "three", "four", "five"])
    agg_choice = rng.choice([("AVG", "average", "mean"), ("SUM", "total", "combined"), ("MAX", "maximum", "highest")])
    agg_enum = AggOp(agg_choice[0])

    examples: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"synth_v2_{variant.variant_id}_") as tmpdir:
        db_paths = []
        for idx, fx in enumerate(variant.fixtures):
            p = Path(tmpdir) / f"{idx}_{fx.fixture_id}.sqlite"
            build_sqlite_fixture_db(s, fx, p)
            db_paths.append(p)

        def _add(skeleton_id: str, style: str, question: str, program_fn, join_depth: int) -> None:
            q_tokens = tokenize_question(question)
            program: ProgramIR = program_fn(q_tokens)
            ir_tokens = serialize_ir(program)

            # Verify 100% recall against the EBNF + type grammar mask!
            mask = PointerIRGrammarMask(s, len(q_tokens), type_constrained=True)
            if not mask.validate_sequence(ir_tokens):
                raise RuntimeError(f"Grammar mask rejected generated gold IR: {ir_tokens}")

            compiled = compile_ir(program, s, q_tokens)
            if not compiled.abstained:
                assert compiled.sql is not None
                for db_path in db_paths:
                    res = execute_readonly_query(db_path, compiled.sql, compiled.params)
                    if not res.ok:
                        raise RuntimeError(
                            f"Gold query failed on {variant.variant_id}/{skeleton_id}: {res.error}\nSQL: {compiled.sql}"
                        )

            json_ir = _query_ir_to_json_ir_v2(program, s, compiled, q_tokens)
            ex_id = f"{variant.variant_id}__r{round_idx}__{skeleton_id}__{style}"
            examples.append(
                {
                    "id": ex_id,
                    "db_id": variant.variant_id,
                    "base_domain": domain.db_id,
                    "topology": variant.topology,
                    "skeleton_id": skeleton_id,
                    "paraphrase_style": style,
                    "join_depth": join_depth,
                    "abstained": compiled.abstained,
                    "abstain_reason": compiled.abstain_reason.value if compiled.abstain_reason else None,
                    "question": question,
                    "question_tokens": q_tokens,
                    "pointer_ir_tokens": ir_tokens,
                    "json_ir": json_ir,
                    "gold_sql": compiled.sql,
                    "gold_params": list(compiled.params),
                    "requires_order": compiled.requires_order,
                }
            )

        for style in styles:
            tp = _phrase(domain.table_phrases, t_p.name, style)
            tm = _phrase(domain.table_phrases, t_m.name, style)
            tf = _phrase(domain.table_phrases, t_f.name, style)
            tl = _phrase(domain.table_phrases, t_l.name, style)

            cp_name = _phrase(domain.col_phrases, (t_p.name, t_p.columns[1].name), style)
            cp_cat = _phrase(domain.col_phrases, (t_p.name, t_p.columns[2].name), style)
            cm_name = _phrase(domain.col_phrases, (t_m.name, t_m.columns[2].name), style)
            cm_flag = _phrase(domain.col_phrases, (t_m.name, t_m.columns[3].name), style)
            cf_amt = _phrase(domain.col_phrases, (t_f.name, t_f.columns[2].name), style)
            cf_qty = _phrase(domain.col_phrases, (t_f.name, t_f.columns[3].name), style)
            cf_date = _phrase(domain.col_phrases, (t_f.name, t_f.columns[4].name), style)
            cl_tag = _phrase(domain.col_phrases, (t_l.name, t_l.columns[2].name), style)

            # S01: Simple distinct projection (parent if available, else mid name)
            if "p_cat" in rc:
                q_s01 = {
                    "style_A_formal": f"List all distinct {cp_cat} values from {tp}.",
                    "style_B_conversational": f"What unique {cp_cat} options exist among {tp}?",
                    "style_C_synonym": f"Unique {cp_cat} for {tp}.",
                }[style]
                _add("S01_simple_distinct", style, q_s01, lambda _t: QueryIR((SelectItem(AggOp.NONE, rc["p_cat"]),), distinct=True), 0)
            else:
                q_s01 = {
                    "style_A_formal": f"List all distinct {cm_name} values from {tm}.",
                    "style_B_conversational": f"What unique {cm_name} entries exist in {tm}?",
                    "style_C_synonym": f"Unique {cm_name} for {tm}.",
                }[style]
                _add("S01_simple_distinct", style, q_s01, lambda _t: QueryIR((SelectItem(AggOp.NONE, rc["m_name"]),), distinct=True), 0)

            # S02: Single comparison filter
            if "p_cat" in rc:
                q_s02 = {
                    "style_A_formal": f"Return the {cp_name} of {tp} where {cp_cat} equals {cat1}.",
                    "style_B_conversational": f"Which {tp} are in {cat1}? Show their {cp_name}.",
                    "style_C_synonym": f"{cp_name} with {cp_cat} {cat1}.",
                }[style]
                _add(
                    "S02_single_filter_eq", style, q_s02,
                    lambda toks, v=cat1: QueryIR(
                        (SelectItem(AggOp.NONE, rc["p_name"]),),
                        predicates=(Predicate(rc["p_cat"], CompOp.EQ, (_find_span(toks, v),)),),
                    ),
                    0,
                )
            else:
                q_s02 = {
                    "style_A_formal": f"Return {tf} ids where {cf_qty} is greater than {thresh_qty}.",
                    "style_B_conversational": f"Which {tf} have {cf_qty} above {thresh_qty}?",
                    "style_C_synonym": f"{tf} with {cf_qty} > {thresh_qty}.",
                }[style]
                _add(
                    "S02_single_filter_eq", style, q_s02,
                    lambda toks, v=thresh_qty: QueryIR(
                        (SelectItem(AggOp.NONE, rc["f_id"]),),
                        predicates=(Predicate(rc["f_qty"], CompOp.GT, (_find_span(toks, v),)),),
                    ),
                    0,
                )

            # S03: Multi-filter AND (numeric + date)
            q_s03 = {
                "style_A_formal": f"Select {tf} ids where {cf_amt} is greater than {thresh_amt} and {cf_date} is on or after {cut_date}.",
                "style_B_conversational": f"Find {tf} over {thresh_amt} in {cf_amt} starting from {cut_date}.",
                "style_C_synonym": f"{tf} with {cf_amt} > {thresh_amt} since {cut_date}.",
            }[style]
            _add(
                "S03_multi_filter_and", style, q_s03,
                lambda toks, a=thresh_amt, d=cut_date: QueryIR(
                    (SelectItem(AggOp.NONE, rc["f_id"]),),
                    predicates=(
                        Predicate(rc["f_amt"], CompOp.GT, (_find_span(toks, a),)),
                        Predicate(rc["f_date"], CompOp.GTE, (_find_span(toks, d),)),
                    ),
                ),
                0,
            )

            # S04: LIKE_PREFIX + boolean filter
            q_s04 = {
                "style_A_formal": f"Find {cm_name} for {tm} whose {cm_name} starts with {m_prefix} and {cm_flag} is true.",
                "style_B_conversational": f"Show {tm} with {cm_name} beginning with {m_prefix} that have {cm_flag} enabled.",
                "style_C_synonym": f"Active {cm_flag} {tm} starting {m_prefix}.",
            }[style]
            _add(
                "S04_like_and_bool", style, q_s04,
                lambda toks, pref=m_prefix: QueryIR(
                    (SelectItem(AggOp.NONE, rc["m_name"]),),
                    predicates=(
                        Predicate(rc["m_name"], CompOp.LIKE_PREFIX, (_find_span(toks, pref),)),
                        Predicate(rc["m_flag"], CompOp.EQ, (ConstLiteral(True),)),
                    ),
                ),
                0,
            )

            # S05: Global aggregate (varied AVG/SUM/MAX) with IS NOT NULL
            q_s05 = {
                "style_A_formal": f"Compute the {agg_choice[1]} {cf_amt} across all {tf} where {cf_amt} is not null.",
                "style_B_conversational": f"What is the {agg_choice[2]} {cf_amt} for {tf} with a recorded {cf_amt}?",
                "style_C_synonym": f"{agg_choice[2].capitalize()} non-null {cf_amt} across {tf}.",
            }[style]
            _add(
                "S05_global_agg_notnull", style, q_s05,
                lambda _t, op=agg_enum: QueryIR(
                    (SelectItem(op, rc["f_amt"]),),
                    predicates=(Predicate(rc["f_amt"], CompOp.IS_NOT_NULL),),
                ),
                0,
            )

            # S06: Single-table GROUP BY + SUM
            q_s06 = {
                "style_A_formal": f"Show each {t_f.columns[1].name} and the total {cf_amt} across {tf}.",
                "style_B_conversational": f"Sum {cf_amt} grouped by {t_f.columns[1].name} in {tf}.",
                "style_C_synonym": f"Total {cf_amt} per {t_f.columns[1].name}.",
            }[style]
            _add(
                "S06_groupby_sum", style, q_s06,
                lambda _t: QueryIR((SelectItem(AggOp.NONE, rc["f_fk_m"]), SelectItem(AggOp.SUM, rc["f_amt"]))),
                0,
            )

            # S07: Top-K GROUP BY + ORDER BY aggregate + tie-breaker + word-number LIMIT (HELD-OUT SKELETON)
            q_s07 = {
                "style_A_formal": f"Show the top {lim_word} {t_f.columns[1].name} entries with the highest total {cf_amt}.",
                "style_B_conversational": f"Which {lim_word} {t_f.columns[1].name} values have the largest combined {cf_amt}?",
                "style_C_synonym": f"Top {lim_word} by summed {cf_amt}.",
            }[style]
            _add(
                "S07_groupby_top_k", style, q_s07,
                lambda toks, lw=lim_word: QueryIR(
                    (SelectItem(AggOp.NONE, rc["f_fk_m"]), SelectItem(AggOp.SUM, rc["f_amt"])),
                    order_by=(
                        OrderItem(SortDir.DESC, select_index=1),
                        OrderItem(SortDir.ASC, col_index=rc["f_fk_m"]),
                    ),
                    limit=_find_span(toks, lw),
                ),
                0,
            )

            # S08: 1-hop FK join (mid <-> fact works in ALL 4 topologies!)
            q_s08 = {
                "style_A_formal": f"List distinct {cm_name} for {tm} with {tf} having {cf_amt} greater than {thresh_amt}.",
                "style_B_conversational": f"Which {tm} have {tf} over {thresh_amt} in {cf_amt}? Show unique {cm_name}.",
                "style_C_synonym": f"Unique {cm_name} with {cf_amt} > {thresh_amt}.",
            }[style]
            _add(
                "S08_join1_filter", style, q_s08,
                lambda toks, a=thresh_amt: QueryIR(
                    (SelectItem(AggOp.NONE, rc["m_name"]),),
                    distinct=True,
                    predicates=(Predicate(rc["f_amt"], CompOp.GT, (_find_span(toks, a),)),),
                ),
                1,
            )

            # S09: Multi-table GROUP BY + SUM (parent <-> fact: 2 hops in chain_3/chain_4, 1 hop in star_4)
            if "p_name" in rc:
                jdepth = 1 if variant.topology == "star_4" else 2
                q_s09 = {
                    "style_A_formal": f"For each {cp_name}, compute the total {cf_amt} where {cf_qty} is at least {thresh_qty}.",
                    "style_B_conversational": f"What is the total {cf_amt} by {cp_name} for {tf} with {cf_qty} of {thresh_qty} or more?",
                    "style_C_synonym": f"Summed {cf_amt} per {cp_name} ({cf_qty} >= {thresh_qty}).",
                }[style]
                _add(
                    "S09_join_groupby_agg", style, q_s09,
                    lambda toks, qv=thresh_qty: QueryIR(
                        (SelectItem(AggOp.NONE, rc["p_name"]), SelectItem(AggOp.SUM, rc["f_amt"])),
                        predicates=(Predicate(rc["f_qty"], CompOp.GTE, (_find_span(toks, qv),)),),
                    ),
                    jdepth,
                )

            # S10: Deepest FK join (parent <-> leaf: 3 hops in chain_4, 2 hops in star_4) — HELD-OUT SKELETON
            if "p_name" in rc and "l_tag" in rc:
                jdepth = 2 if variant.topology == "star_4" else 3
                q_s10 = {
                    "style_A_formal": f"List distinct {cp_name} values linked to {tl} whose {cl_tag} equals {tag1}.",
                    "style_B_conversational": f"Which {tp} have {tl} tagged {tag1}? Show unique {cp_name}.",
                    "style_C_synonym": f"Distinct {cp_name} with {cl_tag} {tag1}.",
                }[style]
                _add(
                    "S10_join3_multihop", style, q_s10,
                    lambda toks, tg=tag1: QueryIR(
                        (SelectItem(AggOp.NONE, rc["p_name"]),),
                        distinct=True,
                        predicates=(Predicate(rc["l_tag"], CompOp.EQ, (_find_span(toks, tg),)),),
                    ),
                    jdepth,
                )

            # S11: Explicit out-of-scope abstention
            q_s11 = {
                "style_A_formal": f"Compute a 7-day rolling average of {cf_amt} over {tf}.",
                "style_B_conversational": f"Delete all {tf} older than {cut_date}.",
                "style_C_synonym": f"Running 30-day moving average of {cf_amt}.",
            }[style]
            _add("S11_abstain_oos", style, q_s11, lambda _t: AbstainIR(AbstainReason.OOS), 0)

            # S12: Explicit ambiguous / underspecified abstention
            q_s12 = {
                "style_A_formal": f"Show the most profitable {tm} from last fiscal quarter.",
                "style_B_conversational": f"Which {tm} are considered high risk?",
                "style_C_synonym": f"Top strategic {tm} by sentiment score.",
            }[style]
            _add("S12_abstain_ambig", style, q_s12, lambda _t: AbstainIR(AbstainReason.AMBIG), 0)

    return examples


def build_synthetic_v2_dataset(
    output_dir: Path,
    seed: int = 20261227,
    train_variants_per_domain: int = 8,
    eval_variants_per_domain: int = 3,
) -> Dict[str, Any]:
    """
    Generate the topology-varied, slot-permuted Synthetic v2 dataset (~2,400+ examples)
    with strict disjoint splits across schemas, topologies, skeletons, and paraphrase styles.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = get_domain_catalog()
    topologies = ("pair_2", "chain_3", "chain_4", "star_4")

    splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val_iid": [],
        "val_unseen_schema": [],
        "val_unseen_skeleton": [],
        "val_unseen_paraphrase": [],
        "test_sealed": [],
    }

    schemas_out: Dict[str, Any] = {}
    fixtures_out: Dict[str, Any] = {}

    for d_idx, domain in enumerate(catalog):
        n_vars = train_variants_per_domain if domain.split_bucket == "train" else eval_variants_per_domain
        for v_idx in range(n_vars):
            topo = topologies[(d_idx + v_idx) % len(topologies)]
            var_seed = seed + d_idx * 10007 + v_idx * 313
            variant = build_permuted_variant(domain, topo, v_idx, seed=var_seed)
            schemas_out[variant.variant_id] = _schema_to_dict(variant.schema)
            fixtures_out[variant.variant_id] = [_fixture_to_dict(f) for f in variant.fixtures]

            if domain.split_bucket == "train":
                # Reserve last variant of each train domain (v_idx == n_vars - 1) for clean val_iid
                # so val_iid has unseen slot permutations & literal draws across ALL seen skeletons!
                all_ex = generate_examples_for_variant(domain, variant, seed=var_seed + 19, round_idx=0)
                if v_idx == n_vars - 1:
                    for ex in all_ex:
                        if (
                            ex["skeleton_id"] not in HELD_OUT_SKELETONS
                            and ex["paraphrase_style"] not in HELD_OUT_STYLES
                        ):
                            splits["val_iid"].append(ex)
                else:
                    for ex in all_ex:
                        in_skel = ex["skeleton_id"] in HELD_OUT_SKELETONS
                        in_style = ex["paraphrase_style"] in HELD_OUT_STYLES
                        if not in_skel and not in_style:
                            splits["train"].append(ex)
                        elif in_skel and not in_style and v_idx < 3:
                            splits["val_unseen_skeleton"].append(ex)
                        elif not in_skel and in_style and v_idx < 3:
                            splits["val_unseen_paraphrase"].append(ex)
            elif domain.split_bucket == "val_unseen":
                splits["val_unseen_schema"].extend(
                    generate_examples_for_variant(domain, variant, seed=var_seed + 41, round_idx=0)
                )
            elif domain.split_bucket == "test_unseen":
                splits["test_sealed"].extend(
                    generate_examples_for_variant(domain, variant, seed=var_seed + 71, round_idx=0)
                )

    file_hashes: Dict[str, str] = {}
    split_stats: Dict[str, Any] = {}

    for split_name, rows in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else "")
        path.write_text(text, encoding="utf-8")
        file_hashes[path.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        split_stats[split_name] = {
            "count": len(rows),
            "executable": sum(1 for r in rows if not r["abstained"]),
            "abstain": sum(1 for r in rows if r["abstained"]),
            "base_domains": sorted({r["base_domain"] for r in rows}),
            "schema_variants": len({r["db_id"] for r in rows}),
            "topologies": sorted({r["topology"] for r in rows}),
            "skeletons": sorted({r["skeleton_id"] for r in rows}),
            "styles": sorted({r["paraphrase_style"] for r in rows}),
        }

    schemas_path = output_dir / "schemas.json"
    schemas_text = json.dumps(schemas_out, indent=2, sort_keys=True) + "\n"
    schemas_path.write_text(schemas_text, encoding="utf-8")
    file_hashes[schemas_path.name] = hashlib.sha256(schemas_text.encode("utf-8")).hexdigest()

    fixtures_path = output_dir / "fixtures.json"
    fixtures_text = json.dumps(fixtures_out, indent=2, sort_keys=True) + "\n"
    fixtures_path.write_text(fixtures_text, encoding="utf-8")
    file_hashes[fixtures_path.name] = hashlib.sha256(fixtures_text.encode("utf-8")).hexdigest()

    manifest = {
        "dataset": "tiny-text-to-sql-synthetic-v2",
        "seed": seed,
        "topologies": list(topologies),
        "slot_permuted": True,
        "fixtures_per_schema": 3,
        "held_out_skeletons": sorted(HELD_OUT_SKELETONS),
        "held_out_styles": sorted(HELD_OUT_STYLES),
        "sealed_splits": ["test_sealed"],
        "splits": split_stats,
        "sha256": file_hashes,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
