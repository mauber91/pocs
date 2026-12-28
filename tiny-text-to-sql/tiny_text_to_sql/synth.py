"""
Deterministic synthetic relational schema, multi-fixture database, and Pointer-IR / SQL / JSON-IR
dataset generator with strict disjoint splits (unseen schema, unseen skeleton, unseen paraphrase).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .compiler import CompiledQuery, compile_ir
from .grader import DatabaseFixture, build_sqlite_fixture_db, execute_readonly_query
from .ir import (
    AbstainIR,
    AbstainReason,
    AggOp,
    CompOp,
    ConstLiteral,
    LiteralExpr,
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


# ---------------------------------------------------------------------------
# 1. Domain Blueprints (16 strictly disjoint domains for train / val / test)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DomainSpec:
    """Defines a realistic multi-table domain with synonyms for terse/paraphrase stress testing."""

    db_id: str
    split_bucket: str  # "train", "val_unseen", "test_unseen"
    schema: Schema
    # Table-name and column-name natural phrases: canonical and synonym variants
    table_phrases: Dict[str, Tuple[str, str]]  # table_name -> (formal_plural, synonym_plural)
    col_phrases: Dict[Tuple[str, str], Tuple[str, str]]  # (table, col) -> (formal, synonym)
    # Seeded sample vocabularies per (table, col) for realistic fixture population
    value_pools: Dict[Tuple[str, str], Tuple[Any, ...]]


def _build_domain(
    db_id: str,
    split_bucket: str,
    parent_tbl: str,
    parent_label: Tuple[str, str],
    parent_cat_col: str,
    parent_cat_label: Tuple[str, str],
    parent_cats: Tuple[str, ...],
    parent_name_col: str,
    parent_name_label: Tuple[str, str],
    parent_names: Tuple[str, ...],
    mid_tbl: str,
    mid_label: Tuple[str, str],
    mid_fk_col: str,
    mid_name_col: str,
    mid_name_label: Tuple[str, str],
    mid_names: Tuple[str, ...],
    mid_flag_col: str,
    mid_flag_label: Tuple[str, str],
    fact_tbl: str,
    fact_label: Tuple[str, str],
    fact_fk_col: str,
    fact_amt_col: str,
    fact_amt_label: Tuple[str, str],
    fact_qty_col: str,
    fact_qty_label: Tuple[str, str],
    fact_date_col: str,
    fact_date_label: Tuple[str, str],
    leaf_tbl: str,
    leaf_label: Tuple[str, str],
    leaf_fk_col: str,
    leaf_tag_col: str,
    leaf_tag_label: Tuple[str, str],
    leaf_tags: Tuple[str, ...],
) -> DomainSpec:
    """
    Construct a 4-table 3-hop chain schema:
      parent <- mid <- fact <- leaf
    covering INT, REAL, TEXT, BOOL, DATE columns, nullable attributes, and 1-to-many FK links.
    """
    schema = Schema(
        db_id=db_id,
        tables=(
            Table(
                name=parent_tbl,
                columns=(
                    Column("id", ColumnType.INT, primary_key=True, nullable=False),
                    Column(parent_name_col, ColumnType.TEXT, nullable=False),
                    Column(parent_cat_col, ColumnType.TEXT, nullable=True),
                ),
            ),
            Table(
                name=mid_tbl,
                columns=(
                    Column("id", ColumnType.INT, primary_key=True, nullable=False),
                    Column(mid_fk_col, ColumnType.INT, nullable=False),
                    Column(mid_name_col, ColumnType.TEXT, nullable=False),
                    Column(mid_flag_col, ColumnType.BOOL, nullable=False),
                ),
            ),
            Table(
                name=fact_tbl,
                columns=(
                    Column("id", ColumnType.INT, primary_key=True, nullable=False),
                    Column(fact_fk_col, ColumnType.INT, nullable=False),
                    Column(fact_amt_col, ColumnType.REAL, nullable=True),
                    Column(fact_qty_col, ColumnType.INT, nullable=False),
                    Column(fact_date_col, ColumnType.DATE, nullable=False),
                ),
            ),
            Table(
                name=leaf_tbl,
                columns=(
                    Column("id", ColumnType.INT, primary_key=True, nullable=False),
                    Column(leaf_fk_col, ColumnType.INT, nullable=False),
                    Column(leaf_tag_col, ColumnType.TEXT, nullable=True),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKey(mid_tbl, mid_fk_col, parent_tbl, "id"),
            ForeignKey(fact_tbl, fact_fk_col, mid_tbl, "id"),
            ForeignKey(leaf_tbl, leaf_fk_col, fact_tbl, "id"),
        ),
    )
    table_phrases = {
        parent_tbl: parent_label,
        mid_tbl: mid_label,
        fact_tbl: fact_label,
        leaf_tbl: leaf_label,
    }
    col_phrases = {
        (parent_tbl, "id"): (f"{parent_tbl} id", f"{parent_label[1]} identifier"),
        (parent_tbl, parent_name_col): parent_name_label,
        (parent_tbl, parent_cat_col): parent_cat_label,
        (mid_tbl, "id"): (f"{mid_tbl} id", f"{mid_label[1]} code"),
        (mid_tbl, mid_fk_col): (mid_fk_col.replace("_", " "), f"linked {parent_label[1]} id"),
        (mid_tbl, mid_name_col): mid_name_label,
        (mid_tbl, mid_flag_col): mid_flag_label,
        (fact_tbl, "id"): (f"{fact_tbl} id", f"{fact_label[1]} reference"),
        (fact_tbl, fact_fk_col): (fact_fk_col.replace("_", " "), f"linked {mid_label[1]} id"),
        (fact_tbl, fact_amt_col): fact_amt_label,
        (fact_tbl, fact_qty_col): fact_qty_label,
        (fact_tbl, fact_date_col): fact_date_label,
        (leaf_tbl, "id"): (f"{leaf_tbl} id", f"{leaf_label[1]} key"),
        (leaf_tbl, leaf_fk_col): (leaf_fk_col.replace("_", " "), f"parent {fact_label[1]} id"),
        (leaf_tbl, leaf_tag_col): leaf_tag_label,
    }
    value_pools = {
        (parent_tbl, parent_name_col): parent_names,
        (parent_tbl, parent_cat_col): parent_cats,
        (mid_tbl, mid_name_col): mid_names,
        (leaf_tbl, leaf_tag_col): leaf_tags,
    }
    return DomainSpec(
        db_id=db_id,
        split_bucket=split_bucket,
        schema=schema,
        table_phrases=table_phrases,
        col_phrases=col_phrases,
        value_pools=value_pools,
    )


def get_domain_catalog() -> Tuple[DomainSpec, ...]:
    """16 disjoint relational domains: 10 train, 3 val_unseen, 3 test_unseen."""
    return (
        # --- TRAIN DOMAINS (10) ---
        _build_domain(
            "ecommerce", "train",
            "regions", ("regions", "territories"), "zone", ("zone", "market area"), ("North", "South", "West", "East"),
            "region_name", ("region name", "territory label"), ("Pacific", "Atlantic", "Midwest", "Mountain"),
            "customers", ("customers", "buyers"), "region_id", "full_name", ("customer name", "buyer name"),
            ("Alice", "Bob", "Carol", "Dave", "Elena", "Frank"), "is_vip", ("vip status", "premium flag"),
            "orders", ("orders", "purchases"), "customer_id", "total_amount", ("order total", "purchase spend"),
            "item_count", ("item count", "units bought"), "order_date", ("order date", "purchase date"),
            "shipments", ("shipments", "deliveries"), "order_id", "carrier", ("carrier", "courier"),
            ("FedEx", "UPS", "DHL", "USPS"),
        ),
        _build_domain(
            "university", "train",
            "departments", ("departments", "faculties"), "building", ("building", "hall"), ("Science", "Arts", "Engineering", "Law"),
            "dept_name", ("department name", "faculty title"), ("Physics", "History", "Computing", "Biology"),
            "students", ("students", "learners"), "dept_id", "student_name", ("student name", "pupil"),
            ("Maya", "Liam", "Noah", "Zoe", "Omar", "Chloe"), "enrolled", ("enrolled status", "active study"),
            "exams", ("exams", "assessments"), "student_id", "score", ("exam score", "grade points"),
            "credits", ("credit hours", "course weight"), "exam_date", ("exam date", "test date"),
            "annotations", ("annotations", "remarks"), "exam_id", "grade_band", ("grade band", "tier"),
            ("Honors", "Merit", "Pass", "Review"),
        ),
        _build_domain(
            "hospital", "train",
            "wards", ("wards", "clinical units"), "wing", ("wing", "sector"), ("Central", "NorthWing", "Trauma", "Outpatient"),
            "ward_name", ("ward name", "unit title"), ("Cardiology", "Pediatrics", "Neurology", "Oncology"),
            "patients", ("patients", "admitted people"), "ward_id", "patient_name", ("patient name", "case name"),
            ("Grace", "Henry", "Iris", "Jack", "Kira", "Leo"), "insured", ("insurance status", "coverage flag"),
            "visits", ("visits", "encounters"), "patient_id", "bill_usd", ("billing amount", "visit charge"),
            "stay_days", ("stay days", "nights admitted"), "visit_date", ("visit date", "admission date"),
            "prescriptions", ("prescriptions", "medications"), "visit_id", "drug_class", ("drug class", "remedy group"),
            ("Antibiotic", "Analgesic", "Statin", "Vaccine"),
        ),
        _build_domain(
            "library", "train",
            "branches", ("branches", "reading rooms"), "district", ("district", "borough"), ("Downtown", "Uptown", "Harbor", "Suburb"),
            "branch_name", ("branch name", "site title"), ("CentralLib", "OakBranch", "RiverLib", "HillLib"),
            "members", ("members", "cardholders"), "branch_id", "member_name", ("member name", "reader"),
            ("Nora", "Owen", "Priya", "Quinn", "Rosa", "Sam"), "active_card", ("card active", "valid pass"),
            "loans", ("loans", "checkouts"), "member_id", "late_fee", ("late fee", "overdue charge"),
            "book_qty", ("book count", "volumes borrowed"), "loan_date", ("loan date", "borrow date"),
            "catalog_tags", ("catalog tags", "genres"), "loan_id", "shelf_code", ("shelf code", "genre label"),
            ("Fiction", "Science", "Biography", "Poetry"),
        ),
        _build_domain(
            "music_store", "train",
            "labels", ("record labels", "publishers"), "country", ("country", "nation"), ("USA", "UK", "Japan", "Germany"),
            "label_name", ("label name", "studio name"), ("BlueNote", "Warp", "SubPop", "NinjaTune"),
            "artists", ("artists", "musicians"), "label_id", "artist_name", ("artist name", "performer"),
            ("Atlas", "Beacon", "Cinder", "Dune", "Echo", "Fjord"), "touring", ("touring status", "on tour"),
            "albums", ("albums", "releases"), "artist_id", "revenue", ("album revenue", "sales income"),
            "track_count", ("track count", "song number"), "release_date", ("release date", "drop date"),
            "pressings", ("pressings", "editions"), "album_id", "format_type", ("format type", "medium"),
            ("Vinyl", "CD", "Digital", "Cassette"),
        ),
        _build_domain(
            "hr_payroll", "train",
            "offices", ("offices", "workplaces"), "metro", ("metro area", "city hub"), ("Austin", "Seattle", "Boston", "Chicago"),
            "office_name", ("office name", "hub label"), ("HQ", "LabEast", "CampusWest", "Annex"),
            "employees", ("employees", "staff"), "office_id", "emp_name", ("employee name", "worker"),
            ("Tara", "Umar", "Vera", "Will", "Xena", "Yuki"), "remote", ("remote status", "work from home"),
            "paychecks", ("paychecks", "payouts"), "emp_id", "gross_pay", ("gross pay", "salary payout"),
            "hours_worked", ("hours worked", "logged hours"), "pay_date", ("pay date", "disbursement date"),
            "deductions", ("deductions", "withholdings"), "paycheck_id", "plan_code", ("plan code", "benefit tier"),
            ("Health", "Dental", "Pension", "Transit"),
        ),
        _build_domain(
            "logistics", "train",
            "warehouses", ("warehouses", "depots"), "corridor", ("corridor", "freight lane"), ("I95", "I10", "I5", "I80"),
            "depot_name", ("depot name", "hub title"), ("PortAlpha", "HubBeta", "YardGamma", "DockDelta"),
            "trucks", ("trucks", "vehicles"), "warehouse_id", "fleet_code", ("fleet code", "rig id"),
            ("TRK1", "TRK2", "TRK3", "TRK4", "TRK5", "TRK6"), "refrigerated", ("refrigerated flag", "cold chain"),
            "dispatches", ("dispatches", "hauls"), "truck_id", "freight_cost", ("freight cost", "haul expense"),
            "pallets", ("pallet count", "cargo units"), "dispatch_date", ("dispatch date", "ship date"),
            "checkpoints", ("checkpoints", "scans"), "dispatch_id", "scan_state", ("scan state", "route status"),
            ("Cleared", "Customs", "Delayed", "Arrived"),
        ),
        _build_domain(
            "real_estate", "train",
            "neighborhoods", ("neighborhoods", "areas"), "municipality", ("municipality", "city"), ("Denver", "Miami", "Portland", "Atlanta"),
            "area_name", ("neighborhood name", "locale"), ("Midtown", "Lakeside", "OldTown", "Heights"),
            "properties", ("properties", "listings"), "neighborhood_id", "street_label", ("street label", "address tag"),
            ("OakSt", "PineAve", "MapleRd", "CedarLn", "ElmCt", "BirchWay"), "has_garage", ("garage flag", "parking included"),
            "leases", ("leases", "rentals"), "property_id", "monthly_rent", ("monthly rent", "lease fee"),
            "term_months", ("lease months", "contract length"), "start_date", ("start date", "move-in date"),
            "inspections", ("inspections", "audits"), "lease_id", "verdict", ("verdict", "check outcome"),
            ("Passed", "MinorFix", "Retest", "Exempt"),
        ),
        _build_domain(
            "cinema", "train",
            "theaters", ("theaters", "venues"), "circuit", ("circuit", "chain"), ("Regal", "Indie", "IMAX", "DriveIn"),
            "theater_name", ("theater name", "cinema title"), ("Grand", "Bijou", "Starlight", "Metro"),
            "screenings", ("screenings", "showings"), "theater_id", "film_title", ("film title", "movie name"),
            ("Solaris", "Vertigo", "Arrival", "Dune", "Persona", "Moonlight"), "is_3d", ("3D flag", "stereoscopic"),
            "ticket_batches", ("ticket batches", "box office sales"), "screening_id", "box_office", ("box office", "ticket intake"),
            "seats_sold", ("seats sold", "attendees"), "show_date", ("show date", "screening date"),
            "promos", ("promos", "discounts"), "batch_id", "promo_code", ("promo code", "voucher"),
            ("Matinee", "Student", "Senior", "Member"),
        ),
        _build_domain(
            "fitness", "train",
            "gyms", ("gyms", "clubs"), "tier", ("club tier", "membership level"), ("Flagship", "Express", "Studio", "Resort"),
            "gym_name", ("gym name", "club title"), ("IronWorks", "PulseFit", "CoreLab", "PeakGym"),
            "trainers", ("trainers", "coaches"), "gym_id", "trainer_name", ("trainer name", "instructor"),
            ("Aiden", "Bella", "Caleb", "Diana", "Ethan", "Fiona"), "certified", ("certified status", "accredited"),
            "sessions", ("sessions", "workouts"), "trainer_id", "session_fee", ("session fee", "coaching charge"),
            "duration_min", ("duration minutes", "workout length"), "session_date", ("session date", "class date"),
            "feedback", ("feedback items", "reviews"), "session_id", "mood_tag", ("mood tag", "rating label"),
            ("Great", "Intense", "Steady", "Recovery"),
        ),
        # --- VAL UNSEEN SCHEMAS (3 completely held-out domains) ---
        _build_domain(
            "aviation", "val_unseen",
            "airlines", ("airlines", "carriers"), "alliance", ("alliance", "network"), ("Star", "OneWorld", "SkyTeam", "Independent"),
            "airline_name", ("airline name", "operator"), ("DeltaAir", "NordicJet", "AeroPac", "SunWing"),
            "aircraft", ("aircraft", "planes"), "airline_id", "tail_code", ("tail code", "jet number"),
            ("N101", "N202", "N303", "N404", "N505", "N606"), "widebody", ("widebody flag", "twin aisle"),
            "flights", ("flights", "legs"), "aircraft_id", "fuel_burn", ("fuel burn", "kerosene usage"),
            "passengers", ("passenger count", "travelers onboard"), "flight_date", ("flight date", "departure date"),
            "incidents", ("incidents", "events"), "flight_id", "severity", ("severity", "alert level"),
            ("Low", "Weather", "ATC", "Technical"),
        ),
        _build_domain(
            "banking", "val_unseen",
            "charters", ("charters", "institutions"), "jurisdiction", ("jurisdiction", "regulator"), ("Federal", "State", "EU", "UK"),
            "charter_name", ("charter name", "bank entity"), ("FirstTrust", "Meridian", "HarborBank", "Summit"),
            "accounts", ("accounts", "ledgers"), "charter_id", "holder_name", ("holder name", "depositor"),
            ("Gavin", "Hannah", "Ivan", "Julia", "Kevin", "Luna"), "verified", ("verified status", "kyc passed"),
            "transfers", ("transfers", "wires"), "account_id", "transfer_amt", ("transfer amount", "wire sum"),
            "fee_bps", ("fee basis points", "commission rate"), "transfer_date", ("transfer date", "settlement date"),
            "compliance_flags", ("compliance flags", "checks"), "transfer_id", "rule_code", ("rule code", "audit tag"),
            ("Clean", "LargeAmt", "CrossBorder", "Manual"),
        ),
        _build_domain(
            "saas_billing", "val_unseen",
            "workspaces", ("workspaces", "tenants"), "plan", ("plan", "subscription tier"), ("Free", "Starter", "Pro", "Enterprise"),
            "ws_name", ("workspace name", "org title"), ("AcmeIO", "KiteLabs", "NovaSoft", "VerveAI"),
            "seats", ("seats", "users"), "workspace_id", "user_handle", ("user handle", "login"),
            ("dev1", "ops2", "pm3", "qa4", "sec5", "lead6"), "sso_enabled", ("sso enabled", "single sign-on"),
            "invoices", ("invoices", "statements"), "seat_id", "amount_due", ("amount due", "invoice balance"),
            "api_calls", ("api calls", "request volume"), "invoice_date", ("invoice date", "billing date"),
            "payments", ("payments", "settlements"), "invoice_id", "method", ("payment method", "tender"),
            ("Card", "ACH", "Wire", "Credit"),
        ),
        # --- TEST UNSEEN SCHEMAS (3 sealed held-out domains) ---
        _build_domain(
            "agriculture", "test_unseen",
            "coops", ("cooperatives", "grower groups"), "climate", ("climate zone", "weather belt"), ("Arid", "Temperate", "Tropical", "Alpine"),
            "coop_name", ("cooperative name", "collective"), ("ValleyCoop", "GreenField", "SunRidge", "RiverGrow"),
            "farms", ("farms", "estates"), "coop_id", "farm_name", ("farm name", "ranch"),
            ("Meadow", "Orchard", "Prairie", "Terrace", "Grove", "Plains"), "organic", ("organic status", "chemical free"),
            "harvests", ("harvests", "yields"), "farm_id", "tonnage", ("harvest tonnage", "crop weight"),
            "acres", ("acreage", "planted area"), "harvest_date", ("harvest date", "picking date"),
            "lots", ("lots", "batches"), "harvest_id", "crop_grade", ("crop grade", "quality class"),
            ("Prime", "Choice", "Standard", "Feed"),
        ),
        _build_domain(
            "conference", "test_unseen",
            "tracks", ("tracks", "programs"), "domain_area", ("domain area", "topic field"), ("Systems", "ML", "Security", "Theory"),
            "track_name", ("track name", "program title"), ("CoreML", "NetSec", "DataEng", "Algo"),
            "speakers", ("speakers", "presenters"), "track_id", "speaker_name", ("speaker name", "author"),
            ("DrKim", "ProfLee", "DrPatel", "ProfChen", "DrSilva", "ProfOkafor"), "keynote", ("keynote flag", "plenary speaker"),
            "talks", ("talks", "lectures"), "speaker_id", "rating_avg", ("average rating", "audience score"),
            "attendees", ("attendee count", "audience size"), "talk_date", ("talk date", "schedule date"),
            "recordings", ("recordings", "videos"), "talk_id", "codec", ("codec", "encoding"),
            ("AV1", "H264", "VP9", "HEVC"),
        ),
        _build_domain(
            "sports_league", "test_unseen",
            "divisions", ("divisions", "conferences"), "hemisphere", ("hemisphere", "side"), ("NorthDiv", "SouthDiv", "EastDiv", "WestDiv"),
            "div_name", ("division name", "bracket title"), ("Premier", "Metro", "Coastal", "Heartland"),
            "teams", ("teams", "clubs"), "division_id", "team_name", ("team name", "squad"),
            ("Hawks", "Wolves", "Bears", "Sharks", "Lions", "Falcons"), "playoff_bound", ("playoff status", "postseason flag"),
            "matches", ("matches", "games"), "team_id", "points_scored", ("points scored", "tally"),
            "fouls", ("foul count", "penalties"), "match_date", ("match date", "game date"),
            "highlights", ("highlights", "clips"), "match_id", "play_type", ("play type", "moment kind"),
            ("Goal", "Assist", "Save", "Dunk"),
        ),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Fixture Database Generator (3 distinct fixtures per schema)
# ---------------------------------------------------------------------------

def generate_fixtures_for_domain(domain: DomainSpec, seed: int) -> Tuple[DatabaseFixture, ...]:
    """
    Create 3 seeded DatabaseFixtures per 4-table domain:
      - fixture_0_standard: varied realistic distribution with NULLs
      - fixture_1_ties_dups: deliberate duplicate values, tie scores, exact thresholds
      - fixture_2_sparse_edge: minimal rows + empty leaf/fact edge cases
    """
    rng = random.Random(seed)
    t_parent, t_mid, t_fact, t_leaf = domain.schema.tables
    p_names = domain.value_pools[(t_parent.name, t_parent.columns[1].name)]
    p_cats = domain.value_pools[(t_parent.name, t_parent.columns[2].name)]
    m_names = domain.value_pools[(t_mid.name, t_mid.columns[2].name)]
    l_tags = domain.value_pools[(t_leaf.name, t_leaf.columns[2].name)]

    dates = ["2025-01-15", "2025-04-20", "2025-07-10", "2025-10-05", "2026-01-18", "2026-03-22"]

    # Fixture 0: standard
    f0_parent = [
        (i + 1, p_names[i % len(p_names)], None if i == 3 else p_cats[i % len(p_cats)])
        for i in range(4)
    ]
    f0_mid = [
        (i + 1, (i % 4) + 1, m_names[i % len(m_names)], 1 if i % 2 == 0 else 0)
        for i in range(6)
    ]
    f0_fact = []
    for i in range(12):
        amt = None if i == 11 else round(rng.uniform(25.0, 450.0), 2)
        qty = rng.randint(1, 25)
        f0_fact.append((i + 1, (i % 6) + 1, amt, qty, dates[i % len(dates)]))
    f0_leaf = [
        (i + 1, (i % 10) + 1, None if i == 7 else l_tags[i % len(l_tags)])
        for i in range(10)
    ]

    # Fixture 1: ties, duplicates, and exact threshold boundaries (50.0, 100.0, 200.0)
    f1_parent = [
        (1, p_names[0], p_cats[0]),
        (2, p_names[0], p_cats[0]),  # deliberate duplicate name & category
        (3, p_names[1], p_cats[1]),
        (4, p_names[2], p_cats[2]),
    ]
    f1_mid = [
        (1, 1, m_names[0], 1),
        (2, 1, m_names[0], 1),  # deliberate duplicate mid name
        (3, 2, m_names[1], 0),
        (4, 3, m_names[2], 1),
        (5, 4, m_names[3], 0),
    ]
    f1_fact = [
        (1, 1, 100.0, 10, "2025-04-20"),
        (2, 1, 100.0, 10, "2025-04-20"),  # tie & exact boundary
        (3, 2, 200.0, 5, "2025-07-10"),   # total for mid=2 equals total for mid=1 (200.0)!
        (4, 3, 50.0, 15, "2026-01-18"),
        (5, 4, 300.0, 20, "2026-03-22"),
        (6, 5, 50.0, 2, "2025-01-15"),
    ]
    f1_leaf = [
        (1, 1, l_tags[0]),
        (2, 2, l_tags[0]),
        (3, 3, l_tags[1]),
        (4, 4, l_tags[2]),
        (5, 5, l_tags[0]),
    ]

    # Fixture 2: sparse & empty child edge cases
    f2_parent = [(1, p_names[0], p_cats[0]), (2, p_names[1], None)]
    f2_mid = [(1, 1, m_names[0], 1), (2, 2, m_names[1], 0)]
    f2_fact = [(1, 1, 75.0, 3, "2026-01-18")]
    f2_leaf: List[Tuple[Any, ...]] = []  # empty leaf table!

    return (
        DatabaseFixture(
            "standard",
            {t_parent.name: f0_parent, t_mid.name: f0_mid, t_fact.name: f0_fact, t_leaf.name: f0_leaf},
        ),
        DatabaseFixture(
            "ties_dups",
            {t_parent.name: f1_parent, t_mid.name: f1_mid, t_fact.name: f1_fact, t_leaf.name: f1_leaf},
        ),
        DatabaseFixture(
            "sparse_edge",
            {t_parent.name: f2_parent, t_mid.name: f2_mid, t_fact.name: f2_fact, t_leaf.name: f2_leaf},
        ),
    )


# ---------------------------------------------------------------------------
# 3. Gold JSON-IR Helper (for fair IR vs. JSON-IR vs. SQL comparison)
# ---------------------------------------------------------------------------

def query_ir_to_json_ir(
    program: ProgramIR,
    schema: Schema,
    compiled: CompiledQuery,
    question_tokens: Sequence[str],
) -> Dict[str, Any]:
    """Produce an equivalent v1-style string-identifier JSON IR for fair ablation studies."""
    if isinstance(program, AbstainIR):
        return {"abstain": program.reason.value}

    select_list = []
    for idx, item in enumerate(program.select_items):
        if item.agg == AggOp.COUNT_ALL:
            select_list.append({"aggregate": "COUNT", "column": "*", "alias": f"agg_{idx}"})
        else:
            col = schema.get_column(item.col_index)
            entry: Dict[str, Any] = {"table": col.table_name, "column": col.name}
            if item.agg != AggOp.NONE:
                entry["aggregate"] = item.agg.value
                entry["alias"] = f"agg_{idx}"
            select_list.append(entry)

    where_list = []
    p_idx = 0
    for pred in program.predicates:
        col = schema.get_column(pred.col_index)
        w: Dict[str, Any] = {"table": col.table_name, "column": col.name, "op": pred.op.value}
        if pred.op == CompOp.IN_LIST:
            vals = list(compiled.params[p_idx : p_idx + len(pred.values)])
            p_idx += len(pred.values)
            w["values"] = vals
        elif not pred.op.is_unary():
            w["value"] = compiled.params[p_idx]
            p_idx += 1
        where_list.append(w)

    order_list = []
    for o in program.order_by:
        if o.select_index is not None:
            order_list.append({"select_index": o.select_index, "direction": o.direction.value})
        else:
            col = schema.get_column(o.col_index)
            order_list.append({"table": col.table_name, "column": col.name, "direction": o.direction.value})

    out: Dict[str, Any] = {
        "distinct": program.distinct,
        "tables": list(compiled.tables_used),
        "select": select_list,
    }
    if where_list:
        out["where"] = where_list
    if order_list:
        out["order_by"] = order_list
    if program.limit is not None:
        out["limit"] = compiled.params[-1]
    return out


# ---------------------------------------------------------------------------
# 4. Synthetic Query Skeleton + Disjoint Paraphrase Generator
# ---------------------------------------------------------------------------

def _find_span(tokens: Sequence[str], needle: str) -> SpanLiteral:
    needle_toks = tokenize_question(needle)
    if not needle_toks:
        raise ValueError(f"Cannot locate empty literal {needle!r} in tokens.")
    n = len(needle_toks)
    for i in range(len(tokens) - n + 1):
        if list(tokens[i : i + n]) == needle_toks:
            return SpanLiteral(i, i + n - 1)
    raise ValueError(f"Literal {needle!r} ({needle_toks}) not found in question tokens {tokens!r}.")


def _phrase(mapping: Dict[Any, Tuple[str, str]], key: Any, style: str) -> str:
    formal, syn = mapping[key]
    return syn if style == "style_C_synonym" else formal


def generate_examples_for_domain(
    domain: DomainSpec,
    fixtures: Sequence[DatabaseFixture],
    seed: int,
    styles: Sequence[str] = ("style_A_formal", "style_B_conversational", "style_C_synonym"),
) -> List[Dict[str, Any]]:
    """
    Generate verified (question, Pointer-IR, JSON-IR, gold SQL) examples across 12 query skeletons
    and 3 paraphrase styles, validating every executable query against all 3 fixtures.
    """
    rng = random.Random(seed)
    s = domain.schema
    t_p, t_m, t_f, t_l = s.tables

    # Canonical @C* indices for our 4-table blueprint:
    # parent: 0=id, 1=name, 2=cat
    # mid:    3=id, 4=fk_p, 5=name, 6=flag
    # fact:   7=id, 8=fk_m, 9=amt, 10=qty, 11=date
    # leaf:   12=id, 13=fk_f, 14=tag
    c_p_name, c_p_cat = 1, 2
    c_m_id, c_m_name, c_m_flag = 3, 5, 6
    c_f_id, c_f_fk, c_f_amt, c_f_qty, c_f_date = 7, 8, 9, 10, 11
    c_l_tag = 14

    p_cats = domain.value_pools[(t_p.name, t_p.columns[2].name)]
    m_names = domain.value_pools[(t_m.name, t_m.columns[2].name)]
    l_tags = domain.value_pools[(t_l.name, t_l.columns[2].name)]

    cat1, cat2 = p_cats[0], p_cats[1]
    tag1 = l_tags[0]
    m_prefix = m_names[0][:2]
    thresh_amt = rng.choice(["50", "100", "150"])
    thresh_qty = rng.choice(["5", "10"])
    cut_date = rng.choice(["2025-07-01", "2026-01-01"])
    lim_word = rng.choice(["two", "three", "five"])

    examples: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"synth_verify_{domain.db_id}_") as tmpdir:
        db_paths = []
        for idx, fx in enumerate(fixtures):
            p = Path(tmpdir) / f"{idx}_{fx.fixture_id}.sqlite"
            build_sqlite_fixture_db(s, fx, p)
            db_paths.append(p)

        def _add(
            skeleton_id: str,
            style: str,
            question: str,
            program_fn,
            join_depth: int,
        ) -> None:
            q_tokens = tokenize_question(question)
            program: ProgramIR = program_fn(q_tokens)
            ir_tokens = serialize_ir(program)
            compiled = compile_ir(program, s, q_tokens)

            # Verify execution across ALL fixtures for non-abstain queries
            if not compiled.abstained:
                assert compiled.sql is not None
                for db_path in db_paths:
                    res = execute_readonly_query(db_path, compiled.sql, compiled.params)
                    if not res.ok:
                        raise RuntimeError(
                            f"Generated gold query failed on {domain.db_id}/{skeleton_id}: {res.error}\nSQL: {compiled.sql}"
                        )

            json_ir = query_ir_to_json_ir(program, s, compiled, q_tokens)
            ex_id = f"{domain.db_id}__{skeleton_id}__{style}"
            examples.append(
                {
                    "id": ex_id,
                    "db_id": domain.db_id,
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

            # S01: Simple distinct projection
            q_s01 = {
                "style_A_formal": f"List all distinct {cp_cat} values from {tp}.",
                "style_B_conversational": f"What unique {cp_cat} options exist among {tp}?",
                "style_C_synonym": f"Unique {cp_cat} for {tp}.",
            }[style]
            _add(
                "S01_simple_distinct", style, q_s01,
                lambda _t: QueryIR(select_items=(SelectItem(AggOp.NONE, c_p_cat),), distinct=True),
                join_depth=0,
            )

            # S02: Single comparison filter (= or >)
            q_s02 = {
                "style_A_formal": f"Return the {cp_name} of {tp} where {cp_cat} equals {cat1}.",
                "style_B_conversational": f"Which {tp} are in {cat1}? Show their {cp_name}.",
                "style_C_synonym": f"{cp_name} with {cp_cat} {cat1}.",
            }[style]
            _add(
                "S02_single_filter_eq", style, q_s02,
                lambda toks, v=cat1: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_p_name),),
                    predicates=(Predicate(c_p_cat, CompOp.EQ, (_find_span(toks, v),)),),
                ),
                join_depth=0,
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
                    select_items=(SelectItem(AggOp.NONE, c_f_id),),
                    predicates=(
                        Predicate(c_f_amt, CompOp.GT, (_find_span(toks, a),)),
                        Predicate(c_f_date, CompOp.GTE, (_find_span(toks, d),)),
                    ),
                ),
                join_depth=0,
            )

            # S04: NULL & LIKE_PREFIX filter
            q_s04 = {
                "style_A_formal": f"Find {cm_name} for {tm} whose {cm_name} starts with {m_prefix} and {cm_flag} is true.",
                "style_B_conversational": f"Show {tm} with {cm_name} beginning with {m_prefix} that have {cm_flag} enabled.",
                "style_C_synonym": f"Active {cm_flag} {tm} starting {m_prefix}.",
            }[style]
            _add(
                "S04_like_and_bool", style, q_s04,
                lambda toks, pref=m_prefix: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_m_name),),
                    predicates=(
                        Predicate(c_m_name, CompOp.LIKE_PREFIX, (_find_span(toks, pref),)),
                        Predicate(c_m_flag, CompOp.EQ, (ConstLiteral(True),)),
                    ),
                ),
                join_depth=0,
            )

            # S05: Global aggregate with IS NOT NULL
            q_s05 = {
                "style_A_formal": f"Compute the average {cf_amt} across all {tf} where {cf_amt} is not null.",
                "style_B_conversational": f"What is the mean {cf_amt} for {tf} with a recorded {cf_amt}?",
                "style_C_synonym": f"Mean non-null {cf_amt} across {tf}.",
            }[style]
            _add(
                "S05_global_agg_notnull", style, q_s05,
                lambda _t: QueryIR(
                    select_items=(SelectItem(AggOp.AVG, c_f_amt),),
                    predicates=(Predicate(c_f_amt, CompOp.IS_NOT_NULL),),
                ),
                join_depth=0,
            )

            # S06: Single-table GROUP BY + SUM
            q_s06 = {
                "style_A_formal": f"Show each {t_f.columns[1].name} and the total {cf_amt} across {tf}.",
                "style_B_conversational": f"Sum {cf_amt} grouped by {t_f.columns[1].name} in {tf}.",
                "style_C_synonym": f"Total {cf_amt} per {t_f.columns[1].name}.",
            }[style]
            _add(
                "S06_groupby_sum", style, q_s06,
                lambda _t: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_f_fk), SelectItem(AggOp.SUM, c_f_amt)),
                ),
                join_depth=0,
            )

            # S07: Top-K GROUP BY + ORDER BY aggregate + deterministic tie-break + word-number LIMIT
            # (Designated held-out skeleton for unseen-skeleton generalization!)
            q_s07 = {
                "style_A_formal": f"Show the top {lim_word} {t_f.columns[1].name} entries with the highest total {cf_amt}.",
                "style_B_conversational": f"Which {lim_word} {t_f.columns[1].name} values have the largest combined {cf_amt}?",
                "style_C_synonym": f"Top {lim_word} by summed {cf_amt}.",
            }[style]
            _add(
                "S07_groupby_top_k", style, q_s07,
                lambda toks, lw=lim_word: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_f_fk), SelectItem(AggOp.SUM, c_f_amt)),
                    order_by=(
                        OrderItem(SortDir.DESC, select_index=1),
                        OrderItem(SortDir.ASC, col_index=c_f_fk),
                    ),
                    limit=_find_span(toks, lw),
                ),
                join_depth=0,
            )

            # S08: 1-hop FK join with IN_LIST filter
            q_s08 = {
                "style_A_formal": f"List distinct {cm_name} for {tm} belonging to {tp} with {cp_cat} in {cat1} or {cat2}.",
                "style_B_conversational": f"Which {tm} are in {cat1} or {cat2} {cp_cat}? Return unique {cm_name}.",
                "style_C_synonym": f"Unique {cm_name} in {cat1} / {cat2}.",
            }[style]
            _add(
                "S08_join1_in_list", style, q_s08,
                lambda toks, v1=cat1, v2=cat2: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_m_name),),
                    distinct=True,
                    predicates=(
                        Predicate(c_p_cat, CompOp.IN_LIST, (_find_span(toks, v1), _find_span(toks, v2))),
                    ),
                ),
                join_depth=1,
            )

            # S09: 2-hop FK join + GROUP BY + SUM + filter
            q_s09 = {
                "style_A_formal": f"For each {cp_name}, compute the total {cf_amt} where {cf_qty} is at least {thresh_qty}.",
                "style_B_conversational": f"What is the total {cf_amt} by {cp_name} for {tf} with {cf_qty} of {thresh_qty} or more?",
                "style_C_synonym": f"Summed {cf_amt} per {cp_name} ({cf_qty} >= {thresh_qty}).",
            }[style]
            _add(
                "S09_join2_groupby_agg", style, q_s09,
                lambda toks, qv=thresh_qty: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_p_name), SelectItem(AggOp.SUM, c_f_amt)),
                    predicates=(Predicate(c_f_qty, CompOp.GTE, (_find_span(toks, qv),)),),
                ),
                join_depth=2,
            )

            # S10: 3-hop FK join (parent <-> mid <-> fact <-> leaf) — designated held-out skeleton!
            q_s10 = {
                "style_A_formal": f"List distinct {cp_name} values linked to {tl} whose {cl_tag} equals {tag1}.",
                "style_B_conversational": f"Which {tp} have {tl} tagged {tag1}? Show unique {cp_name}.",
                "style_C_synonym": f"Distinct {cp_name} with {cl_tag} {tag1}.",
            }[style]
            _add(
                "S10_join3_multihop", style, q_s10,
                lambda toks, tg=tag1: QueryIR(
                    select_items=(SelectItem(AggOp.NONE, c_p_name),),
                    distinct=True,
                    predicates=(Predicate(c_l_tag, CompOp.EQ, (_find_span(toks, tg),)),),
                ),
                join_depth=3,
            )

            # S11: Explicit out-of-scope abstention (window function / write op)
            q_s11 = {
                "style_A_formal": f"Compute a 7-day rolling average of {cf_amt} over {tf}.",
                "style_B_conversational": f"Delete all {tf} older than {cut_date}.",
                "style_C_synonym": f"Running 30-day moving average of {cf_amt}.",
            }[style]
            _add(
                "S11_abstain_oos", style, q_s11,
                lambda _t: AbstainIR(AbstainReason.OOS),
                join_depth=0,
            )

            # S12: Explicit ambiguous / underspecified abstention (ungrounded concept)
            q_s12 = {
                "style_A_formal": f"Show the most profitable {tm} from last fiscal quarter.",
                "style_B_conversational": f"Which {tp} are considered high risk?",
                "style_C_synonym": f"Top strategic {tm} by sentiment score.",
            }[style]
            _add(
                "S12_abstain_ambig", style, q_s12,
                lambda _t: AbstainIR(AbstainReason.AMBIG),
                join_depth=0,
            )

    return examples


# ---------------------------------------------------------------------------
# 5. Disjoint Split Builder & Reproducible JSONL Exporter
# ---------------------------------------------------------------------------

HELD_OUT_SKELETONS = frozenset({"S07_groupby_top_k", "S10_join3_multihop"})
HELD_OUT_STYLES = frozenset({"style_C_synonym"})


def _schema_to_dict(schema: Schema) -> Dict[str, Any]:
    return {
        "db_id": schema.db_id,
        "tables": [
            {
                "name": t.name,
                "columns": [
                    {
                        "name": c.name,
                        "col_type": c.col_type.value,
                        "primary_key": c.primary_key,
                        "nullable": c.nullable,
                    }
                    for c in t.columns
                ],
            }
            for t in schema.tables
        ],
        "foreign_keys": [
            {
                "from_table": fk.from_table,
                "from_column": fk.from_column,
                "to_table": fk.to_table,
                "to_column": fk.to_column,
            }
            for fk in schema.foreign_keys
        ],
    }


def _fixture_to_dict(fixture: DatabaseFixture) -> Dict[str, Any]:
    return {
        "fixture_id": fixture.fixture_id,
        "rows_by_table": {k: [list(r) for r in v] for k, v in fixture.rows_by_table.items()},
    }


def build_synthetic_dataset(output_dir: Path, seed: int = 20261226) -> Dict[str, Any]:
    """
    Generate the complete Phase 1 synthetic benchmark with strict disjoint splits:
      - train.jsonl:               train schemas, seen skeletons, styles A+B (primary seeds)
      - val_iid.jsonl:             diagnostic IID split (train schemas, seen skeletons, styles A+B, fresh seed)
      - val_unseen_schema.jsonl:   val_unseen schemas, all skeletons, all styles
      - val_unseen_skeleton.jsonl: train schemas, HELD_OUT_SKELETONS, styles A+B
      - val_unseen_paraphrase.jsonl: train schemas, seen skeletons, HELD_OUT_STYLES (synonym/terse)
      - test_sealed.jsonl:         test_unseen schemas, all skeletons & styles (SEALED)
    Returns the dataset manifest dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = get_domain_catalog()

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

    for idx, domain in enumerate(catalog):
        dom_seed = seed + idx * 1009
        fixtures = generate_fixtures_for_domain(domain, seed=dom_seed)
        schemas_out[domain.db_id] = _schema_to_dict(domain.schema)
        fixtures_out[domain.db_id] = [_fixture_to_dict(f) for f in fixtures]

        if domain.split_bucket == "train":
            # Primary train generation (seed A)
            all_ex = generate_examples_for_domain(domain, fixtures, seed=dom_seed + 17)
            for ex in all_ex:
                in_held_skel = ex["skeleton_id"] in HELD_OUT_SKELETONS
                in_held_style = ex["paraphrase_style"] in HELD_OUT_STYLES
                if not in_held_skel and not in_held_style:
                    splits["train"].append(ex)
                elif in_held_skel and not in_held_style:
                    splits["val_unseen_skeleton"].append(ex)
                elif not in_held_skel and in_held_style:
                    splits["val_unseen_paraphrase"].append(ex)
                # (in_held_skel and in_held_style on train schemas kept out of train/val to avoid mixing)

            # Separate seed diagnostic IID validation examples (same schemas/skeletons/styles, different literals)
            iid_ex = generate_examples_for_domain(
                domain, fixtures, seed=dom_seed + 7919, styles=("style_A_formal", "style_B_conversational")
            )
            train_questions = {e["question"] for e in splits["train"] if e["db_id"] == domain.db_id}
            for ex in iid_ex:
                if ex["skeleton_id"] not in HELD_OUT_SKELETONS and ex["question"] not in train_questions:
                    ex["id"] = ex["id"] + "__iid"
                    splits["val_iid"].append(ex)

        elif domain.split_bucket == "val_unseen":
            splits["val_unseen_schema"].extend(
                generate_examples_for_domain(domain, fixtures, seed=dom_seed + 31)
            )
        elif domain.split_bucket == "test_unseen":
            splits["test_sealed"].extend(
                generate_examples_for_domain(domain, fixtures, seed=dom_seed + 53)
            )

    # Write JSONL split files and compute SHA-256 hashes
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
            "schemas": sorted({r["db_id"] for r in rows}),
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
        "dataset": "tiny-text-to-sql-synthetic-v1",
        "seed": seed,
        "fixtures_per_schema": 3,
        "held_out_skeletons": sorted(HELD_OUT_SKELETONS),
        "held_out_styles": sorted(HELD_OUT_STYLES),
        "sealed_splits": ["test_sealed"],
        "splits": split_stats,
        "sha256": file_hashes,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
