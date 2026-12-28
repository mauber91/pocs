"""Decision Gate 1 — Adversarial compiler, security, and multi-fixture semantic grading tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tiny_text_to_sql import (
    AbstainIR,
    AbstainReason,
    AggOp,
    Column,
    ColumnType,
    CompOp,
    CompileError,
    CompileErrorCode,
    ConstLiteral,
    DatabaseFixture,
    ForeignKey,
    IRParseError,
    OrderItem,
    Predicate,
    QueryIR,
    Schema,
    SelectItem,
    SortDir,
    SpanLiteral,
    Table,
    compile_ir,
    execute_readonly_query,
    grade_query_suite,
    parse_ir,
    serialize_ir,
    tokenize_question,
    validate_readonly_sql_policy,
)
from tiny_text_to_sql.grader import build_sqlite_fixture_db


def make_commerce_schema() -> Schema:
    """
    @T0 orders:    @C0 id, @C1 customer_id (FK->@C4), @C2 created_at, @C3 total
    @T1 customers: @C4 id, @C5 region, @C6 name, @C7 active
    """
    return Schema(
        db_id="commerce",
        tables=(
            Table(
                name="orders",
                columns=(
                    Column("id", ColumnType.INT, primary_key=True),
                    Column("customer_id", ColumnType.INT, nullable=False),
                    Column("created_at", ColumnType.DATE, nullable=False),
                    Column("total", ColumnType.REAL, nullable=True),
                ),
            ),
            Table(
                name="customers",
                columns=(
                    Column("id", ColumnType.INT, primary_key=True),
                    Column("region", ColumnType.TEXT, nullable=True),
                    Column("name", ColumnType.TEXT, nullable=False),
                    Column("active", ColumnType.BOOL, nullable=False),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKey("orders", "customer_id", "customers", "id"),
        ),
    )


def make_commerce_fixtures() -> list[DatabaseFixture]:
    """Multiple fixtures covering normal rows, NULLs, duplicates, ties, boundaries, and empty DB."""
    return [
        DatabaseFixture(
            fixture_id="standard",
            rows_by_table={
                "customers": [
                    (1, "West", "Alice", 1),
                    (2, "East", "Bob", 1),
                    (3, "West", "Carol", 0),
                    (4, None, "Dave", 1),
                ],
                "orders": [
                    (10, 1, "2026-01-05", 100.0),
                    (11, 1, "2026-02-10", 50.0),
                    (12, 2, "2026-01-12", 200.0),
                    (13, 3, "2026-03-01", 75.5),
                    (14, 4, "2026-03-15", None),
                ],
            },
        ),
        DatabaseFixture(
            fixture_id="boundaries_and_duplicates",
            rows_by_table={
                "customers": [
                    (1, "West", "Alice", 1),
                    (2, "West", "Alice", 1),  # duplicate name & region
                    (3, "South", "Eve", 1),
                    (4, "North", "Frank", 0),
                ],
                "orders": [
                    (20, 1, "2026-04-01", 50.0),  # exact boundary 50.0
                    (21, 2, "2026-04-02", 50.0),  # tie with customer 1
                    (22, 3, "2026-04-03", 120.25),
                    (23, 4, "2026-04-04", 10.0),
                ],
            },
        ),
        DatabaseFixture(
            fixture_id="empty_orders",
            rows_by_table={
                "customers": [(1, "West", "Alice", 1)],
                "orders": [],
            },
        ),
    ]


class TestIRSpecWorkedExamples(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = make_commerce_schema()
        self.fixtures = make_commerce_fixtures()

    def test_example_1_agg_implicit_groupby_order_limit_word_number(self) -> None:
        q = "Show the three customers with the largest total order amounts."
        tokens = tokenize_question(q)
        ir_tokens = [
            "<BOS>",
            "SELECT", "NONE", "@C1", "SUM", "@C3",
            "ORDER", "@SEL_1", "DESC", "@C1", "ASC",
            "LIMIT", "LIT_SPAN(2,2)",
            "<EOS>",
        ]
        prog = parse_ir(ir_tokens)
        self.assertEqual(serialize_ir(prog), ir_tokens)

        compiled = compile_ir(prog, self.schema, tokens)
        self.assertFalse(compiled.abstained)
        self.assertEqual(compiled.params, (3,))
        self.assertTrue(compiled.requires_order)
        self.assertEqual(compiled.tables_used, ("orders",))

        gold_sql = """
            SELECT orders.customer_id, SUM(orders.total) AS amount
            FROM orders
            GROUP BY orders.customer_id
            ORDER BY amount DESC, orders.customer_id ASC
            LIMIT 3;
        """
        grade = grade_query_suite(
            self.schema,
            self.fixtures,
            gold_sql=gold_sql,
            pred_sql=compiled.sql,
            pred_params=compiled.params,
            require_order=True,
        )
        self.assertTrue(grade.passed, grade.failure_reason)
        self.assertEqual(grade.fixtures_passed, 3)

    def test_example_2_multi_table_fk_join_synthesis(self) -> None:
        q = "What is the average order total for customers in West?"
        tokens = tokenize_question(q)
        west_idx = tokens.index("West")
        prog = parse_ir([
            "<BOS>",
            "SELECT", "AVG", "@C3",
            "WHERE", "@C5", "EQ", f"LIT_SPAN({west_idx},{west_idx})",
            "<EOS>",
        ])
        compiled = compile_ir(prog, self.schema, tokens)
        self.assertEqual(compiled.params, ("West",))
        self.assertEqual(compiled.tables_used, ("orders", "customers"))
        self.assertEqual(compiled.join_fks_used, (0,))

        gold_sql = """
            SELECT AVG(orders.total)
            FROM orders
            INNER JOIN customers ON orders.customer_id = customers.id
            WHERE customers.region = 'West';
        """
        grade = grade_query_suite(
            self.schema,
            self.fixtures,
            gold_sql=gold_sql,
            pred_sql=compiled.sql,
            pred_params=compiled.params,
            require_order=False,
        )
        self.assertTrue(grade.passed, grade.failure_reason)

    def test_example_3_parallel_fk_disambiguation(self) -> None:
        flights_schema = Schema(
            db_id="aviation",
            tables=(
                Table(
                    "flights",
                    (
                        Column("id", ColumnType.INT, primary_key=True),
                        Column("origin_id", ColumnType.INT, nullable=False),
                        Column("dest_id", ColumnType.INT, nullable=False),
                    ),
                ),
                Table(
                    "airports",
                    (
                        Column("id", ColumnType.INT, primary_key=True),
                        Column("code", ColumnType.TEXT, nullable=False),
                    ),
                ),
            ),
            foreign_keys=(
                ForeignKey("flights", "origin_id", "airports", "id"),  # @FK0
                ForeignKey("flights", "dest_id", "airports", "id"),    # @FK1
            ),
        )
        tokens = tokenize_question("List flight ids departing from SFO.")
        sfo_idx = tokens.index("SFO")

        # Without VIA @FK0, parallel FKs must be rejected as ambiguous
        ambig_prog = parse_ir([
            "<BOS>", "SELECT", "NONE", "@C0",
            "WHERE", "@C4", "EQ", f"LIT_SPAN({sfo_idx},{sfo_idx})",
            "<EOS>",
        ])
        with self.assertRaises(CompileError) as ctx:
            compile_ir(ambig_prog, flights_schema, tokens)
        self.assertEqual(ctx.exception.code, CompileErrorCode.AMBIGUOUS_JOIN_PATH)

        # With VIA @FK0, compiles cleanly using origin_id
        disambig_prog = parse_ir([
            "<BOS>", "SELECT", "NONE", "@C0",
            "VIA", "@FK0",
            "WHERE", "@C4", "EQ", f"LIT_SPAN({sfo_idx},{sfo_idx})",
            "<EOS>",
        ])
        compiled = compile_ir(disambig_prog, flights_schema, tokens)
        self.assertIn('"flights"."origin_id" = "airports"."id"', compiled.sql)
        self.assertEqual(compiled.join_fks_used, (0,))

        fixture = DatabaseFixture(
            fixture_id="flights_1",
            rows_by_table={
                "airports": [(1, "SFO"), (2, "JFK")],
                "flights": [(100, 1, 2), (101, 2, 1)],
            },
        )
        grade = grade_query_suite(
            flights_schema,
            [fixture],
            gold_sql="SELECT flights.id FROM flights JOIN airports ON flights.origin_id = airports.id WHERE airports.code = 'SFO';",
            pred_sql=compiled.sql,
            pred_params=compiled.params,
        )
        self.assertTrue(grade.passed, grade.failure_reason)

    def test_example_4_abstention(self) -> None:
        for tok, reason in [
            ("<ABSTAIN_OOS>", AbstainReason.OOS),
            ("<ABSTAIN_AMBIG>", AbstainReason.AMBIG),
        ]:
            prog = parse_ir(["<BOS>", tok, "<EOS>"])
            self.assertEqual(prog, AbstainIR(reason=reason))
            self.assertEqual(serialize_ir(prog), ["<BOS>", tok, "<EOS>"])
            compiled = compile_ir(prog, self.schema, [])
            self.assertTrue(compiled.abstained)
            self.assertEqual(compiled.abstain_reason, reason)
            self.assertIsNone(compiled.sql)


class TestJoinSynthesisEdgeCases(unittest.TestCase):
    def test_four_table_three_hop_chain(self) -> None:
        schema = Schema(
            db_id="geo_chain",
            tables=(
                Table("regions", (Column("id", ColumnType.INT, True), Column("rname", ColumnType.TEXT))),
                Table("countries", (Column("id", ColumnType.INT, True), Column("region_id", ColumnType.INT))),
                Table("customers", (Column("id", ColumnType.INT, True), Column("country_id", ColumnType.INT))),
                Table("orders", (Column("id", ColumnType.INT, True), Column("customer_id", ColumnType.INT), Column("amount", ColumnType.REAL))),
            ),
            foreign_keys=(
                ForeignKey("countries", "region_id", "regions", "id"),
                ForeignKey("customers", "country_id", "countries", "id"),
                ForeignKey("orders", "customer_id", "customers", "id"),
            ),
        )
        # @C1 = regions.rname, @C8 = orders.amount -> must bridge through countries and customers!
        prog = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1), SelectItem(AggOp.SUM, 8)),
        )
        compiled = compile_ir(prog, schema, [])
        self.assertEqual(set(compiled.tables_used), {"regions", "countries", "customers", "orders"})
        self.assertEqual(len(compiled.join_fks_used), 3)

        fixture = DatabaseFixture(
            fixture_id="chain_1",
            rows_by_table={
                "regions": [(1, "EMEA"), (2, "APAC")],
                "countries": [(10, 1), (20, 2)],
                "customers": [(100, 10), (200, 20)],
                "orders": [(1000, 100, 40.0), (1001, 100, 60.0), (1002, 200, 25.0)],
            },
        )
        gold_sql = """
            SELECT regions.rname, SUM(orders.amount)
            FROM regions
            JOIN countries ON countries.region_id = regions.id
            JOIN customers ON customers.country_id = countries.id
            JOIN orders ON orders.customer_id = customers.id
            GROUP BY regions.rname;
        """
        grade = grade_query_suite(schema, [fixture], gold_sql, compiled.sql, pred_params=compiled.params)
        self.assertTrue(grade.passed, grade.failure_reason)

    def test_cyclic_diamond_ambiguous_until_via_disambiguation(self) -> None:
        # Diamond: users <-> owned_projects <-> projects AND users <-> member_projects <-> projects
        schema = Schema(
            db_id="diamond",
            tables=(
                Table("users", (Column("id", ColumnType.INT, True), Column("uname", ColumnType.TEXT))),
                Table("projects", (Column("id", ColumnType.INT, True), Column("title", ColumnType.TEXT))),
                Table("owned", (Column("user_id", ColumnType.INT), Column("project_id", ColumnType.INT))),
                Table("members", (Column("user_id", ColumnType.INT), Column("project_id", ColumnType.INT))),
            ),
            foreign_keys=(
                ForeignKey("owned", "user_id", "users", "id"),
                ForeignKey("owned", "project_id", "projects", "id"),
                ForeignKey("members", "user_id", "users", "id"),
                ForeignKey("members", "project_id", "projects", "id"),
            ),
        )
        # Query referencing users.uname (@C1) and projects.title (@C3) has two 2-hop paths
        ambig = QueryIR(select_items=(SelectItem(AggOp.NONE, 1), SelectItem(AggOp.NONE, 3)))
        with self.assertRaises(CompileError) as ctx:
            compile_ir(ambig, schema, [])
        self.assertEqual(ctx.exception.code, CompileErrorCode.AMBIGUOUS_JOIN_PATH)

        # Disambiguate via @T2 (owned)
        resolved = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1), SelectItem(AggOp.NONE, 3)),
            via_tables=(2,),
        )
        compiled = compile_ir(resolved, schema, [])
        self.assertIn("owned", compiled.tables_used)
        self.assertNotIn("members", compiled.tables_used)

    def test_disconnected_tables_rejected(self) -> None:
        schema = Schema(
            db_id="disconnected",
            tables=(
                Table("a", (Column("id", ColumnType.INT, True),)),
                Table("b", (Column("id", ColumnType.INT, True),)),
            ),
            foreign_keys=(),
        )
        prog = QueryIR(select_items=(SelectItem(AggOp.NONE, 0), SelectItem(AggOp.NONE, 1)))
        with self.assertRaises(CompileError) as ctx:
            compile_ir(prog, schema, [])
        self.assertEqual(ctx.exception.code, CompileErrorCode.NO_JOIN_PATH)


class TestValidationAndSecurityAdversarial(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = make_commerce_schema()
        self.fixtures = make_commerce_fixtures()

    def test_sql_injection_in_span_literal_is_safely_bound(self) -> None:
        # Adversarial user question containing classic SQL injection payload as a token
        payload = "West' OR '1'='1; DROP TABLE orders; --"
        question_tokens = ["List", "customers", "in", payload]
        prog = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 6),),
            predicates=(Predicate(col_index=5, op=CompOp.EQ, values=(SpanLiteral(3, 3),)),),
        )
        compiled = compile_ir(prog, self.schema, question_tokens)
        self.assertEqual(compiled.params, (payload,))
        self.assertNotIn("DROP TABLE", compiled.sql)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "inj.sqlite"
            build_sqlite_fixture_db(self.schema, self.fixtures[0], db_path)
            res = execute_readonly_query(db_path, compiled.sql, compiled.params)
            self.assertTrue(res.ok, res.error)
            # Must return 0 rows (not all customers via OR '1'='1) and leave orders intact
            self.assertEqual(res.rows, ())
            check = execute_readonly_query(db_path, 'SELECT COUNT(*) FROM "orders";')
            self.assertTrue(check.ok)
            self.assertEqual(check.rows, ((5,),))

    def test_readonly_policy_blocks_writes_and_multi_statement(self) -> None:
        bad_queries = [
            "DROP TABLE orders;",
            "DELETE FROM orders;",
            "INSERT INTO customers VALUES (99, 'X', 'Evil', 1);",
            "UPDATE orders SET total = 0;",
            "PRAGMA table_info(orders);",
            "SELECT * FROM orders; DROP TABLE orders;",
            "SELECT * FROM orders; SELECT * FROM customers;",
        ]
        for bad in bad_queries:
            with self.assertRaises(CompileError) as ctx:
                validate_readonly_sql_policy(bad)
            self.assertEqual(ctx.exception.code, CompileErrorCode.POLICY_VIOLATION, bad)

    def test_type_and_agg_validation_rejections(self) -> None:
        # SUM on TEXT column (@C5 = customers.region)
        with self.assertRaises(CompileError) as ctx:
            compile_ir(QueryIR(select_items=(SelectItem(AggOp.SUM, 5),)), self.schema, [])
        self.assertEqual(ctx.exception.code, CompileErrorCode.TYPE_MISMATCH)

        # LIKE on INT column (@C0 = orders.id)
        with self.assertRaises(CompileError) as ctx:
            compile_ir(
                QueryIR(
                    select_items=(SelectItem(AggOp.NONE, 0),),
                    predicates=(Predicate(0, CompOp.LIKE_CONTAINS, (SpanLiteral(0, 0),)),),
                ),
                self.schema,
                ["10"],
            )
        self.assertEqual(ctx.exception.code, CompileErrorCode.TYPE_MISMATCH)

        # ORDER BY non-grouped column under aggregation
        with self.assertRaises(CompileError) as ctx:
            compile_ir(
                QueryIR(
                    select_items=(SelectItem(AggOp.NONE, 1), SelectItem(AggOp.SUM, 3)),
                    order_by=(OrderItem(SortDir.DESC, col_index=2),),
                ),
                self.schema,
                [],
            )
        self.assertEqual(ctx.exception.code, CompileErrorCode.INVALID_ORDER_BY_AGG)

        # LIMIT 0 rejected
        with self.assertRaises(CompileError) as ctx:
            compile_ir(
                QueryIR(select_items=(SelectItem(AggOp.NONE, 0),), limit=ConstLiteral(0)),
                self.schema,
                [],
            )
        self.assertEqual(ctx.exception.code, CompileErrorCode.INVALID_LIMIT)

        # Out-of-bounds pointer rejected
        with self.assertRaises(CompileError) as ctx:
            compile_ir(QueryIR(select_items=(SelectItem(AggOp.NONE, 99),)), self.schema, [])
        self.assertEqual(ctx.exception.code, CompileErrorCode.INVALID_POINTER)

    def test_schema_v1_envelope_enforced(self) -> None:
        too_many_tables = tuple(
            Table(f"t{i}", (Column("id", ColumnType.INT, True),)) for i in range(13)
        )
        with self.assertRaises(ValueError):
            Schema(db_id="wide", tables=too_many_tables)

    def test_malformed_ir_tokens_rejected(self) -> None:
        with self.assertRaises(IRParseError):
            parse_ir(["SELECT", "NONE", "@C0"])  # missing BOS/EOS
        with self.assertRaises(IRParseError):
            parse_ir(["<BOS>", "SELECT", "<EOS>"])  # empty SELECT
        with self.assertRaises(IRParseError):
            parse_ir(["<BOS>", "SELECT", "NONE", "@C0", "WHERE", "@C1", "IN_LIST", "LIT_NUM_1", "<EOS>"])  # missing LIT_END


class TestMultiFixtureSemanticGrading(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = make_commerce_schema()
        self.fixtures = make_commerce_fixtures()

    def test_catches_coincidental_single_fixture_match(self) -> None:
        """
        On fixture 'standard', orders.total > 50 and orders.total >= 50 differ only because of 50.0,
        so test > 75.5 vs >= 75.5: on 'boundaries_and_duplicates' both return {120.25},
        while on 'standard' they diverge! Multi-fixture grading MUST reject the non-equivalent query.
        """
        gold = "SELECT orders.id FROM orders WHERE orders.total >= 75.5;"
        wrong = "SELECT orders.id FROM orders WHERE orders.total > 75.5;"

        # Single fixture coincidental pass on fixture[1]
        single = grade_query_suite(self.schema, [self.fixtures[1]], gold, wrong)
        self.assertTrue(single.passed)

        # Full multi-fixture suite catches the semantic bug!
        suite = grade_query_suite(self.schema, self.fixtures, gold, wrong)
        self.assertFalse(suite.passed)
        self.assertEqual(suite.fixtures_passed, 2)
        self.assertEqual(suite.fixtures_total, 3)

    def test_null_distinct_like_and_in_list_semantics(self) -> None:
        # IS NULL check
        prog_null = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 6),),
            predicates=(Predicate(5, CompOp.IS_NULL),),
        )
        c_null = compile_ir(prog_null, self.schema, [])
        g_null = grade_query_suite(
            self.schema,
            self.fixtures,
            "SELECT customers.name FROM customers WHERE customers.region IS NULL;",
            c_null.sql,
            pred_params=c_null.params,
        )
        self.assertTrue(g_null.passed, g_null.failure_reason)

        # DISTINCT vs non-DISTINCT caught on fixture[1] (two Alices in West)
        gold_dist = "SELECT DISTINCT customers.name FROM customers WHERE customers.region = 'West';"
        wrong_no_dist = "SELECT customers.name FROM customers WHERE customers.region = 'West';"
        g_dist = grade_query_suite(self.schema, self.fixtures, gold_dist, wrong_no_dist)
        self.assertFalse(g_dist.passed)

        # IN_LIST + LIKE_PREFIX
        tokens = tokenize_question("Find customers in West or South whose name starts with A.")
        w_idx, s_idx, a_idx = tokens.index("West"), tokens.index("South"), tokens.index("A")
        prog_combo = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 6),),
            distinct=True,
            predicates=(
                Predicate(5, CompOp.IN_LIST, (SpanLiteral(w_idx, w_idx), SpanLiteral(s_idx, s_idx))),
                Predicate(6, CompOp.LIKE_PREFIX, (SpanLiteral(a_idx, a_idx),)),
            ),
        )
        c_combo = compile_ir(prog_combo, self.schema, tokens)
        g_combo = grade_query_suite(
            self.schema,
            self.fixtures,
            "SELECT DISTINCT customers.name FROM customers WHERE customers.region IN ('West', 'South') AND customers.name LIKE 'A%';",
            c_combo.sql,
            pred_params=c_combo.params,
        )
        self.assertTrue(g_combo.passed, g_combo.failure_reason)

    def test_currency_date_and_row_cap_and_fk_integrity_check(self) -> None:
        # Currency + ISO date span normalization
        tokens = tokenize_question("Find orders over $50.50 since 2026-01-05.")
        amt_idx = tokens.index("$50.50")
        date_idx = tokens.index("2026-01-05")
        prog = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 0),),
            predicates=(
                Predicate(3, CompOp.GT, (SpanLiteral(amt_idx, amt_idx),)),
                Predicate(2, CompOp.GTE, (SpanLiteral(date_idx, date_idx),)),
            ),
        )
        compiled = compile_ir(prog, self.schema, tokens)
        self.assertEqual(compiled.params, (50.5, "2026-01-05"))
        g = grade_query_suite(
            self.schema,
            self.fixtures,
            "SELECT orders.id FROM orders WHERE orders.total > 50.5 AND orders.created_at >= '2026-01-05';",
            compiled.sql,
            pred_params=compiled.params,
        )
        self.assertTrue(g.passed, g.failure_reason)

        # Row-cap truncation must fail grade instead of silently matching truncated prefix
        g_trunc = grade_query_suite(
            self.schema,
            [self.fixtures[0]],
            "SELECT orders.id FROM orders;",
            "SELECT orders.id FROM orders;",
            max_rows=2,
        )
        self.assertFalse(g_trunc.passed)
        self.assertIn("truncated", g_trunc.failure_reason.lower())

        # Broken foreign key in a fixture must still be caught by PRAGMA foreign_key_check
        bad_fixture = DatabaseFixture(
            fixture_id="broken_fk",
            rows_by_table={
                "customers": [(1, "West", "Alice", 1)],
                "orders": [(99, 999, "2026-01-01", 10.0)],  # customer_id 999 does not exist
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(Exception):
                build_sqlite_fixture_db(self.schema, bad_fixture, Path(tmpdir) / "bad.sqlite")

    def test_timeout_self_fk_and_sql_comment_policy(self) -> None:
        # 1. SQL comment inside policy gate must not bypass write/DDL detection
        with self.assertRaises(CompileError) as ctx:
            validate_readonly_sql_policy("/* harmless */ DROP TABLE orders;")
        self.assertEqual(ctx.exception.code, CompileErrorCode.POLICY_VIOLATION)
        # Valid SELECT with a harmless comment still passes policy
        validate_readonly_sql_policy("SELECT /* ok */ orders.id FROM orders; -- trailing")

        # 2. Self-referencing FK fixture loads cleanly and passes PRAGMA foreign_key_check
        org_schema = Schema(
            db_id="org",
            tables=(
                Table(
                    "employees",
                    (
                        Column("id", ColumnType.INT, primary_key=True),
                        Column("manager_id", ColumnType.INT, nullable=True),
                        Column("name", ColumnType.TEXT, nullable=False),
                    ),
                ),
            ),
            foreign_keys=(ForeignKey("employees", "manager_id", "employees", "id"),),
        )
        org_fixture = DatabaseFixture(
            fixture_id="self_fk",
            rows_by_table={
                # Child row listed BEFORE parent row to verify deferred FK check
                "employees": [(2, 1, "Bob"), (1, None, "Alice")],
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "org.sqlite"
            build_sqlite_fixture_db(org_schema, org_fixture, db_path)
            res = execute_readonly_query(db_path, 'SELECT "employees"."name" FROM "employees" WHERE "employees"."manager_id" IS NULL;')
            self.assertTrue(res.ok, res.error)
            self.assertEqual(res.rows, (("Alice",),))

        # 3. Progress-handler timeout interrupts runaway recursive query
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "timeout.sqlite"
            build_sqlite_fixture_db(self.schema, self.fixtures[0], db_path)
            # Heavy cross-join via standard SELECT (no WITH keyword so it passes SELECT policy gate)
            # Build 200 rows in customers so 4-way cross-join = 1.6B rows -> guaranteed timeout at 5ms
            big_customers = [(i, "W", f"C{i}", 1) for i in range(1, 201)]
            big_fixture = DatabaseFixture(
                fixture_id="big",
                rows_by_table={"customers": big_customers, "orders": []},
            )
            build_sqlite_fixture_db(self.schema, big_fixture, Path(tmpdir) / "big.sqlite")
            slow_sql = (
                'SELECT COUNT(*) FROM "customers" a, "customers" b, "customers" c, "customers" d;'
            )
            t_res = execute_readonly_query(Path(tmpdir) / "big.sqlite", slow_sql, timeout_ms=5.0)
            self.assertFalse(t_res.ok)
            self.assertIn("timed out", (t_res.error or "").lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
