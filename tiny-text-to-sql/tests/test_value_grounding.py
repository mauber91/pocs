"""Unit tests for Phase 5 (H8) SQLite Value Grounding & Execution-Guided Reranking."""

from __future__ import annotations

from pathlib import Path
import unittest

from tiny_text_to_sql import (
    Column,
    ColumnType,
    DatabaseFixture,
    Schema,
    Table,
    load_spider_tables,
    tokenize_question,
)
from tiny_text_to_sql.execution_rerank import execute_sqlite_quick, rerank_beams_with_execution
from tiny_text_to_sql.models.encoding import encode_example
from tiny_text_to_sql.value_grounding import DBValueIndex


class _DummyTok:
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def encode_word(self, text: str) -> list[int]:
        return [1000 + (abs(hash(w)) % 5000) for w in text.split() if w]


class TestValueGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = Schema(
            db_id="pets_test",
            tables=(
                Table(
                    name="Pets",
                    columns=(
                        Column("PetID", ColumnType.INT, primary_key=True),
                        Column("PetType", ColumnType.TEXT),
                        Column("weight", ColumnType.REAL),
                        Column("status", ColumnType.TEXT),
                    ),
                ),
            ),
        )
        self.fixture = DatabaseFixture(
            fixture_id="f0",
            rows_by_table={
                "Pets": (
                    {"PetID": 1, "PetType": "dog", "weight": 12.5, "status": "active"},
                    {"PetID": 2, "PetType": "cat", "weight": 4.2, "status": "adopted"},
                    {"PetID": 3, "PetType": "dog", "weight": 8.0, "status": "active"},
                )
            },
        )
        self.idx = DBValueIndex.from_fixture("pets_test", self.fixture, self.schema)

    def test_stem_match_and_enum_hints(self) -> None:
        qt = tokenize_question("Show all dogs heavier than 5")
        vg = self.idx.match_question(qt, self.schema)
        # PetType is col_index 1, status is col_index 3
        self.assertIn(1, vg.col_matched_values)
        self.assertEqual(vg.col_matched_values[1], ["dog"])
        self.assertIn(3, vg.col_enum_hints)
        self.assertEqual(set(vg.col_enum_hints[3]), {"active", "adopted"})
        # Question token 'dogs' (index 2) linked to PetType (col 1)
        self.assertIn((2, 1), vg.q_to_col_matches)

    def test_canonical_value_snap(self) -> None:
        self.assertEqual(self.idx.snap_literal_value(1, "dogs"), "dog")
        self.assertEqual(self.idx.snap_literal_value(1, "cats"), "cat")
        self.assertIsNone(self.idx.snap_literal_value(1, "dog"))

    def test_encode_example_value_edges_and_backward_compat(self) -> None:
        tok = _DummyTok()
        qt = tokenize_question("Show all dogs heavier than 5")
        enc_plain = encode_example(qt, self.schema, tok, max_seq_len=384)
        vg = self.idx.match_question(qt, self.schema)
        enc_vg = encode_example(qt, self.schema, tok, max_seq_len=512, value_grounding=vg)
        # Plain encoding has no rel IDs >= 16
        self.assertTrue(all(v < 16 for row in enc_plain.rel_matrix for v in row))
        # Grounded encoding has rel 16 (q->col) and 17 (col->q)
        qp = enc_vg.q_anchor_pos[2]
        cp = enc_vg.c_anchor_pos[1]
        self.assertEqual(enc_vg.rel_matrix[qp][cp], 16)
        self.assertEqual(enc_vg.rel_matrix[cp][qp], 17)
        self.assertGreater(len(enc_vg.input_ids), len(enc_plain.input_ids))

    def test_real_spider_concert_singer_sqlite_and_rerank(self) -> None:
        root = Path(__file__).resolve().parents[1]
        db_path = root / "data/raw/spider/database/concert_singer/concert_singer.sqlite"
        tables_path = root / "data/raw/spider/tables.json"
        if not db_path.exists() or not tables_path.exists():
            self.skipTest("Spider SQLite DB not present")
        sc = load_spider_tables(tables_path)["concert_singer"].schema
        idx = DBValueIndex.from_sqlite("concert_singer", db_path, sc)
        self.assertGreater(len(idx.columns), 0)
        qt = tokenize_question("Find the average age of singers from France.")
        vg = idx.match_question(qt, sc)
        # singer.Country should match 'France'
        country_col = next(c.index for c in sc.indexed_columns if c.name.lower() == "country")
        self.assertIn(country_col, vg.col_matched_values)
        self.assertIn("France", vg.col_matched_values[country_col])

        # Test execution-guided reranking prefers non-empty beam over empty beam
        age_col = next(c.index for c in sc.indexed_columns if c.name.lower() == "age")
        name_col = next(c.index for c in sc.indexed_columns if c.table_name.lower() == "singer" and c.name.lower() == "name")
        # Beam 0 filters wrong column (Name = 'France' -> 0 rows); Beam 1 filters Country = 'France' -> rows!
        q_idx_france = qt.index("France")
        b0 = ["<BOS>", "SELECT", "AVG", f"@C{age_col}", "WHERE", f"@C{name_col}", "EQ", "LIT_SPAN", str(q_idx_france), str(q_idx_france), "<EOS>"]
        b1 = ["<BOS>", "SELECT", "AVG", f"@C{age_col}", "WHERE", f"@C{country_col}", "EQ", "LIT_SPAN", str(q_idx_france), str(q_idx_france), "<EOS>"]
        picked = rerank_beams_with_execution(
            [(b0, -0.5), (b1, -1.2)],
            sc,
            qt,
            exec_fn=lambda sql, params: execute_sqlite_quick(db_path, sql, params),
            db_index=idx,
        )
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.beam_rank, 1)
        self.assertTrue(picked.non_empty)


if __name__ == "__main__":
    unittest.main()
