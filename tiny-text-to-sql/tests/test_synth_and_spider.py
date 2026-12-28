"""Tests for Phase 1 synthetic data/split factory and Spider/Spider-Syn Tier-1 coverage extractor."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tiny_text_to_sql import (
    CoverageCategory,
    analyze_spider_dataset,
    build_synthetic_dataset,
    get_domain_catalog,
    parse_ir,
)


class TestSyntheticDatasetFactory(unittest.TestCase):
    def test_domain_catalog_disjointness(self) -> None:
        catalog = get_domain_catalog()
        self.assertEqual(len(catalog), 16)

        by_bucket: dict[str, set[str]] = {"train": set(), "val_unseen": set(), "test_unseen": set()}
        tables_by_bucket: dict[str, set[str]] = {"train": set(), "val_unseen": set(), "test_unseen": set()}
        for dom in catalog:
            by_bucket[dom.split_bucket].add(dom.db_id)
            for t in dom.schema.tables:
                tables_by_bucket[dom.split_bucket].add(t.name)

        self.assertEqual(len(by_bucket["train"]), 10)
        self.assertEqual(len(by_bucket["val_unseen"]), 3)
        self.assertEqual(len(by_bucket["test_unseen"]), 3)
        # Zero schema or table-name leakage across buckets
        self.assertTrue(by_bucket["train"].isdisjoint(by_bucket["val_unseen"]))
        self.assertTrue(by_bucket["train"].isdisjoint(by_bucket["test_unseen"]))
        self.assertTrue(by_bucket["val_unseen"].isdisjoint(by_bucket["test_unseen"]))
        self.assertTrue(tables_by_bucket["train"].isdisjoint(tables_by_bucket["val_unseen"]))
        self.assertTrue(tables_by_bucket["train"].isdisjoint(tables_by_bucket["test_unseen"]))
        self.assertTrue(tables_by_bucket["val_unseen"].isdisjoint(tables_by_bucket["test_unseen"]))

    def test_disjoint_splits_reproducibility_and_ir_validity(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            m1 = build_synthetic_dataset(Path(d1), seed=20261226)
            m2 = build_synthetic_dataset(Path(d2), seed=20261226)

            # Bit-for-bit reproducibility across runs
            self.assertEqual(m1["sha256"], m2["sha256"])

            # Verify strict split isolation invariants
            train_schemas = set(m1["splits"]["train"]["schemas"])
            val_unseen_schemas = set(m1["splits"]["val_unseen_schema"]["schemas"])
            test_schemas = set(m1["splits"]["test_sealed"]["schemas"])
            self.assertTrue(train_schemas.isdisjoint(val_unseen_schemas))
            self.assertTrue(train_schemas.isdisjoint(test_schemas))
            self.assertTrue(val_unseen_schemas.isdisjoint(test_schemas))

            train_skels = set(m1["splits"]["train"]["skeletons"])
            held_skels = set(m1["splits"]["val_unseen_skeleton"]["skeletons"])
            self.assertTrue(train_skels.isdisjoint(held_skels))

            train_styles = set(m1["splits"]["train"]["styles"])
            held_styles = set(m1["splits"]["val_unseen_paraphrase"]["styles"])
            self.assertTrue(train_styles.isdisjoint(held_styles))

            # Every Pointer-IR line in train and val_unseen_schema must parse cleanly & carry json_ir
            for split_name in ("train", "val_unseen_schema", "val_unseen_skeleton", "val_unseen_paraphrase"):
                lines = (Path(d1) / f"{split_name}.jsonl").read_text(encoding="utf-8").strip().splitlines()
                self.assertGreater(len(lines), 0, split_name)
                for line in lines:
                    row = json.loads(line)
                    parse_ir(row["pointer_ir_tokens"])
                    self.assertIn("json_ir", row)
                    if not row["abstained"]:
                        self.assertIsNotNone(row["gold_sql"])


class TestSpiderSliceExtractor(unittest.TestCase):
    def test_spider_ast_classification_and_conversion(self) -> None:
        # Minimal Spider tables.json with 1 valid DB + 1 oversized DB (>12 tables)
        tables_payload = [
            {
                "db_id": "concert_singer",
                "table_names_original": ["singer", "concert"],
                "column_names_original": [
                    [-1, "*"],
                    [0, "Singer_ID"],
                    [0, "Name"],
                    [0, "Country"],
                    [0, "Age"],
                    [1, "concert_ID"],
                    [1, "concert_Name"],
                    [1, "Singer_ID"],
                ],
                "column_types": ["text", "number", "text", "text", "number", "number", "text", "number"],
                "primary_keys": [1, 5],
                "foreign_keys": [[7, 1]],
            },
            {
                "db_id": "too_wide",
                "table_names_original": [f"t{i}" for i in range(13)],
                "column_names_original": [[-1, "*"]] + [[i, "id"] for i in range(13)],
                "column_types": ["text"] + ["number"] * 13,
                "primary_keys": list(range(1, 14)),
                "foreign_keys": [],
            },
        ]

        # 6 realistic Spider AST examples covering supported + unaligned literal + excluded categories
        examples_payload = [
            # 0: SUPPORTED_TIER1 — join + filter + ORDER BY + LIMIT
            {
                "db_id": "concert_singer",
                "question": "Show top 2 singer names from France ordered by age descending.",
                "query": "SELECT T1.Name FROM singer AS T1 WHERE T1.Country = 'France' ORDER BY T1.Age DESC LIMIT 2",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[0, [0, [0, 2, False], None]]]],
                    "where": [[False, 2, [0, [0, 3, False], None], '"France"', None]],
                    "groupBy": [],
                    "having": [],
                    "orderBy": ["desc", [[0, [0, 4, False], None]]],
                    "limit": 2,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
            # 1: SUPPORTED_TIER1 — COUNT(*) on multi-table schema uses VIA @T0
            {
                "db_id": "concert_singer",
                "question": "How many singers are there?",
                "query": "SELECT count(*) FROM singer",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[3, [0, [0, 0, False], None]]]],
                    "where": [],
                    "groupBy": [],
                    "having": [],
                    "orderBy": [],
                    "limit": None,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
            # 2: SUPPORTED_TIER1_UNALIGNED_LIT — 'FR' not verbatim in "French"
            {
                "db_id": "concert_singer",
                "question": "List French singers.",
                "query": "SELECT Name FROM singer WHERE Country = 'FR'",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[0, [0, [0, 2, False], None]]]],
                    "where": [[False, 2, [0, [0, 3, False], None], '"FR"', None]],
                    "groupBy": [],
                    "having": [],
                    "orderBy": [],
                    "limit": None,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
            # 3: EXCLUDED_TIER2_HAVING
            {
                "db_id": "concert_singer",
                "question": "Countries with more than 2 singers.",
                "query": "SELECT Country FROM singer GROUP BY Country HAVING count(*) > 2",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[0, [0, [0, 3, False], None]]]],
                    "where": [],
                    "groupBy": [[0, 3, False]],
                    "having": [[False, 3, [0, [3, 0, False], None], 2, None]],
                    "orderBy": [],
                    "limit": None,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
            # 4: EXCLUDED_UNPROJECTED_ORDER_AGG
            {
                "db_id": "concert_singer",
                "question": "Which country has the most singers?",
                "query": "SELECT Country FROM singer GROUP BY Country ORDER BY count(*) DESC LIMIT 1",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[0, [0, [0, 3, False], None]]]],
                    "where": [],
                    "groupBy": [[0, 3, False]],
                    "having": [],
                    "orderBy": ["desc", [[0, [3, 0, False], None]]],
                    "limit": 1,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
            # 5: EXCLUDED_ENVELOPE (>12 tables)
            {
                "db_id": "too_wide",
                "question": "List ids from t0.",
                "query": "SELECT id FROM t0",
                "sql": {
                    "from": {"table_units": [["table_unit", 0]], "conds": []},
                    "select": [False, [[0, [0, [0, 1, False], None]]]],
                    "where": [],
                    "groupBy": [],
                    "having": [],
                    "orderBy": [],
                    "limit": None,
                    "intersect": None,
                    "union": None,
                    "except": None,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            t_path = root / "tables.json"
            e_path = root / "dev.json"
            out_path = root / "slice.jsonl"
            t_path.write_text(json.dumps(tables_payload), encoding="utf-8")
            e_path.write_text(json.dumps(examples_payload), encoding="utf-8")

            report = analyze_spider_dataset(t_path, e_path, output_slice_path=out_path)
            self.assertEqual(report["total_examples"], 6)
            self.assertEqual(report["supported_tier1"], 2)
            self.assertEqual(report["supported_tier1_including_unaligned_lit"], 3)
            self.assertEqual(report["breakdown"][CoverageCategory.SUPPORTED_TIER1], 2)
            self.assertEqual(report["breakdown"][CoverageCategory.SUPPORTED_TIER1_UNALIGNED_LIT], 1)
            self.assertEqual(report["breakdown"][CoverageCategory.EXCLUDED_TIER2_HAVING], 1)
            self.assertEqual(report["breakdown"][CoverageCategory.EXCLUDED_UNPROJECTED_ORDER_AGG], 1)
            self.assertEqual(report["breakdown"][CoverageCategory.EXCLUDED_ENVELOPE], 1)

            slice_lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(slice_lines), 2)
            for ln in slice_lines:
                row = json.loads(ln)
                parse_ir(row["pointer_ir_tokens"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
