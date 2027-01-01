"""Unit tests for Pointer-IR v1.2 (Tier-1.5): AST, grammar mask, compiler, SQLite exec & backward compat."""

from __future__ import annotations

import sqlite3
import unittest

import torch

from tiny_text_to_sql import (
    AggOp,
    ArithOp,
    Column,
    ColumnType,
    CompOp,
    CompoundQueryIR,
    ConstLiteral,
    ForeignKey,
    HavingPredicate,
    OrderItem,
    PointerIRGrammarMask,
    Predicate,
    QueryIR,
    Schema,
    SelectItem,
    SetOp,
    SortDir,
    SpanLiteral,
    Table,
    compile_ir,
    parse_ir,
    serialize_ir,
    tokenize_question,
)
from tiny_text_to_sql.models.encoding import FIXED_IR_VOCAB, V11_IR_VOCAB_SIZE, build_action_space
from tiny_text_to_sql.models.pointer_ir_model import (
    PointerIRModel,
    PointerIRModelConfig,
    warm_start_v11_into_v12,
)


def _demo_schema() -> Schema:
    return Schema(
        db_id="school_demo",
        tables=(
            Table(
                name="students",
                columns=(
                    Column("student_id", ColumnType.INT, primary_key=True),
                    Column("name", ColumnType.TEXT),
                    Column("major", ColumnType.TEXT),
                    Column("gpa", ColumnType.REAL),
                    Column("credits", ColumnType.INT),
                ),
            ),
            Table(
                name="enrollments",
                columns=(
                    Column("enroll_id", ColumnType.INT, primary_key=True),
                    Column("student_id", ColumnType.INT),
                    Column("course", ColumnType.TEXT),
                    Column("score", ColumnType.REAL),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKey("enrollments", "student_id", "students", "student_id"),
        ),
    )


def _make_demo_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE students (student_id INT PRIMARY KEY, name TEXT, major TEXT, gpa REAL, credits INT);
        CREATE TABLE enrollments (enroll_id INT PRIMARY KEY, student_id INT, course TEXT, score REAL);
        INSERT INTO students VALUES (1, 'Alice', 'CS', 3.9, 100);
        INSERT INTO students VALUES (2, 'Bob', 'Math', 3.2, 80);
        INSERT INTO students VALUES (3, 'Cara', 'CS', 3.5, 60);
        INSERT INTO students VALUES (4, 'Dan', 'Art', 2.8, 40);
        INSERT INTO enrollments VALUES (10, 1, 'DB', 95.0);
        INSERT INTO enrollments VALUES (11, 1, 'AI', 90.0);
        INSERT INTO enrollments VALUES (12, 2, 'Calc', 85.0);
        INSERT INTO enrollments VALUES (13, 3, 'DB', 70.0);
        """
    )
    return conn


class TestPointerIRv12(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = _demo_schema()
        self.conn = _make_demo_conn()

    def tearDown(self) -> None:
        self.conn.close()

    def _roundtrip_and_exec(self, ir_obj, question: str):
        q_toks = tokenize_question(question)
        toks = serialize_ir(ir_obj)
        mask = PointerIRGrammarMask(self.schema, len(q_toks), type_constrained=True, allow_v12=True)
        self.assertTrue(mask.validate_sequence(toks), f"Mask rejected v1.2 tokens: {toks}")
        parsed = parse_ir(toks)
        self.assertEqual(parsed, ir_obj)
        compiled = compile_ir(parsed, self.schema, q_toks)
        self.assertFalse(compiled.abstained)
        rows = self.conn.execute(compiled.sql, compiled.params).fetchall()
        return compiled, rows

    def test_group_having_and_unprojected_order_agg(self) -> None:
        # SELECT major FROM students GROUP BY major HAVING COUNT(*) > 1 ORDER BY AVG(gpa) DESC
        ir = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 2),),
            group_by=(2,),
            having=(HavingPredicate(AggOp.COUNT_ALL, None, CompOp.GT, ConstLiteral(1)),),
            order_by=(OrderItem(SortDir.DESC, col_index=3, agg=AggOp.AVG),),
        )
        compiled, rows = self._roundtrip_and_exec(ir, "Majors with more than 1 student ordered by avg gpa")
        self.assertIn("GROUP BY", compiled.sql)
        self.assertIn("HAVING COUNT(*) > ?", compiled.sql)
        self.assertIn('ORDER BY AVG("students"."gpa") DESC', compiled.sql)
        self.assertEqual(rows, [("CS",)])

    def test_where_or_not_in_not_like(self) -> None:
        # WHERE major = 'CS' OR major = 'Math', and test NOT_IN_LIST / NOT_LIKE_CONTAINS
        q = "Students in CS or Math"
        ir_or = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1),),
            predicates=(
                Predicate(2, CompOp.EQ, (SpanLiteral(2, 2),), connector="AND"),
                Predicate(2, CompOp.EQ, (SpanLiteral(4, 4),), connector="OR"),
            ),
            order_by=(OrderItem(SortDir.ASC, col_index=1),),
        )
        compiled, rows = self._roundtrip_and_exec(ir_or, q)
        self.assertIn(" OR ", compiled.sql)
        self.assertEqual([r[0] for r in rows], ["Alice", "Bob", "Cara"])

        q2 = "Students whose major is not CS and name does not contain an"
        ir_not = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1),),
            predicates=(
                Predicate(2, CompOp.NOT_IN_LIST, (SpanLiteral(5, 5),)),
                Predicate(1, CompOp.NOT_LIKE_CONTAINS, (SpanLiteral(11, 11),)),
            ),
        )
        compiled2, rows2 = self._roundtrip_and_exec(ir_not, q2)
        self.assertIn("NOT IN (?)", compiled2.sql)
        self.assertIn("NOT LIKE ?", compiled2.sql)
        self.assertEqual([r[0] for r in rows2], ["Bob"])

    def test_in_subquery_and_not_in_subquery(self) -> None:
        # Students who have NOT enrolled in any course
        ir = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1),),
            predicates=(
                Predicate(
                    0,
                    CompOp.NOT_IN_SUBQ,
                    subquery=QueryIR(select_items=(SelectItem(AggOp.NONE, 6),)),
                ),
            ),
        )
        compiled, rows = self._roundtrip_and_exec(ir, "Students without any enrollments")
        self.assertIn("NOT IN (", compiled.sql)
        self.assertEqual([r[0] for r in rows], ["Dan"])

    def test_scalar_subquery(self) -> None:
        # Students with GPA > (SELECT AVG(gpa) FROM students)
        ir = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1),),
            predicates=(
                Predicate(
                    3,
                    CompOp.GT,
                    subquery=QueryIR(select_items=(SelectItem(AggOp.AVG, 3),)),
                ),
            ),
            order_by=(OrderItem(SortDir.ASC, col_index=1),),
        )
        compiled, rows = self._roundtrip_and_exec(ir, "Students with gpa above average")
        self.assertIn('> (\nSELECT AVG("students"."gpa")', compiled.sql)
        self.assertEqual([r[0] for r in rows], ["Alice", "Cara"])

    def test_compound_set_operations_and_arity_mask(self) -> None:
        # CS students EXCEPT those with GPA < 3.6 -> Alice
        q = "CS students except gpa below 3.6"
        ir = CompoundQueryIR(
            op=SetOp.EXCEPT,
            left=QueryIR(
                select_items=(SelectItem(AggOp.NONE, 1),),
                predicates=(Predicate(2, CompOp.EQ, (SpanLiteral(0, 0),)),),
            ),
            right=QueryIR(
                select_items=(SelectItem(AggOp.NONE, 1),),
                predicates=(Predicate(3, CompOp.LT, (SpanLiteral(5, 5),)),),
            ),
        )
        compiled, rows = self._roundtrip_and_exec(ir, q)
        self.assertIn("\nEXCEPT\n", compiled.sql)
        self.assertEqual([r[0] for r in rows], ["Alice"])

        # Grammar mask MUST forbid ending RHS with mismatched select count (left has 2 cols, rhs has 1)
        q_toks = tokenize_question(q)
        mask = PointerIRGrammarMask(self.schema, len(q_toks), type_constrained=True, allow_v12=True)
        allowed_after_1 = mask.allowed_tokens(
            ["<BOS>", "SELECT", "NONE", "@C1", "NONE", "@C2", "UNION", "SELECT", "NONE", "@C1"]
        )
        self.assertNotIn("<EOS>", allowed_after_1)
        self.assertNotIn("WHERE", allowed_after_1)
        allowed_after_2 = mask.allowed_tokens(
            ["<BOS>", "SELECT", "NONE", "@C1", "NONE", "@C2", "UNION", "SELECT", "NONE", "@C1", "NONE", "@C2"]
        )
        self.assertIn("<EOS>", allowed_after_2)

    def test_left_join_and_select_arithmetic(self) -> None:
        # LEFT JOIN enrollments so Dan (0 enrollments) still appears!
        ir_lj = QueryIR(
            select_items=(SelectItem(AggOp.NONE, 1), SelectItem(AggOp.COUNT, 5)),
            left_join_tables=(1,),
            order_by=(OrderItem(SortDir.ASC, col_index=1),),
        )
        compiled_lj, rows_lj = self._roundtrip_and_exec(ir_lj, "Count enrollments per student including zero")
        self.assertIn('LEFT JOIN "enrollments"', compiled_lj.sql)
        self.assertEqual(rows_lj, [("Alice", 2), ("Bob", 1), ("Cara", 1), ("Dan", 0)])

        # Flat arithmetic: SUM(credits) / COUNT(*) -> (100+80+60+40)/4 = 70.0
        ir_arith = QueryIR(
            select_items=(
                SelectItem(
                    agg=AggOp.SUM,
                    col_index=4,
                    arith_op=ArithOp.DIV,
                    rhs_agg=AggOp.COUNT_ALL,
                    rhs_col_index=None,
                ),
            ),
        )
        compiled_a, rows_a = self._roundtrip_and_exec(ir_arith, "Total credits divided by student count")
        self.assertIn("CAST(SUM", compiled_a.sql)
        self.assertAlmostEqual(rows_a[0][0], 70.0, places=5)

    def test_legacy_v11_backward_compatibility_and_warm_start(self) -> None:
        self.assertEqual(len(FIXED_IR_VOCAB), 71)
        self.assertEqual(V11_IR_VOCAB_SIZE, 54)
        sp_v11 = build_action_space(self.schema, 5, ir_vocab_size=V11_IR_VOCAB_SIZE)
        sp_v12 = build_action_space(self.schema, 5, ir_vocab_size=len(FIXED_IR_VOCAB))
        self.assertEqual(sp_v11.fixed_end, 54)
        self.assertEqual(sp_v12.fixed_end, 71)

        # allow_v12=False must block v1.2 tokens
        mask_v11 = PointerIRGrammarMask(self.schema, 5, type_constrained=True, allow_v12=False)
        allowed = mask_v11.allowed_tokens(["<BOS>", "SELECT", "NONE", "@C1"])
        self.assertNotIn("UNION", allowed)
        self.assertNotIn("GROUP", allowed)
        self.assertNotIn("HAVING", allowed)

        # Warm-start from 54-token / 64-dec-len v1.1 model into 71-token / 96-dec-len v1.2 model
        cfg11 = PointerIRModelConfig(
            mode="scratch", vocab_size=128, emb_dim=16, d_model=32, d_ff=64,
            n_heads=2, n_enc_layers=1, n_dec_layers=1, max_seq_len=64,
            max_dec_len=64, ir_vocab_size=54, num_rat_relations=18,
        )
        cfg12 = PointerIRModelConfig(
            mode="scratch", vocab_size=128, emb_dim=16, d_model=32, d_ff=64,
            n_heads=2, n_enc_layers=1, n_dec_layers=1, max_seq_len=64,
            max_dec_len=96, ir_vocab_size=71, num_rat_relations=18,
        )
        m11 = PointerIRModel(cfg11)
        m12 = PointerIRModel(cfg12)
        stats = warm_start_v11_into_v12(m12, m11.state_dict())
        self.assertEqual(stats["skipped"], 0)
        self.assertEqual(stats["sliced_copied"], 4)  # ir_emb.w, ir_out.w, ir_out.b, dec_pos_emb.w
        self.assertTrue(torch.allclose(m12.ir_emb.weight[:54], m11.ir_emb.weight))
        self.assertTrue(torch.allclose(m12.ir_out.weight[:54], m11.ir_out.weight))
        self.assertTrue(torch.allclose(m12.dec_pos_emb.weight[:64], m11.dec_pos_emb.weight))


if __name__ == "__main__":
    unittest.main()
