"""Unit tests for the fail-closed split exclusion guard (Phase 11 / A3)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tiny_text_to_sql.split_guard import (
    SplitExclusionSet,
    build_split_exclusion_set,
    canonicalize_sql,
    normalize_question,
)


class TestSplitGuard(unittest.TestCase):
    def _make_mock_project(self, root: Path, include_sealed: bool = True) -> None:
        (root / "data/raw/spider").mkdir(parents=True)
        (root / "data/raw/external/bird_dev").mkdir(parents=True)
        (root / "data/synthetic_v2").mkdir(parents=True)

        (root / "data/raw/spider/dev.json").write_text(
            json.dumps([{"db_id": "concert_singer", "question": "How many singers are there?", "query": "SELECT count(*) FROM singer"}]),
            encoding="utf-8",
        )
        (root / "data/raw/spider/dev_syn.json").write_text(
            json.dumps([{"db_id": "concert_singer", "question": "How many singers are there?", "SpiderSynQuestion": "Count all vocalists?"}]),
            encoding="utf-8",
        )
        (root / "data/raw/spider/tables.json").write_text(
            json.dumps([{"db_id": "concert_singer", "table_names_original": ["stadium", "singer", "concert", "singer_in_concert"]}]),
            encoding="utf-8",
        )
        (root / "data/raw/external/bird_dev/dev_20251106.json").write_text(
            json.dumps([{"question_id": 0, "db_id": "california_schools", "question": "What is the highest eligible free rate?", "SQL": "SELECT MAX(free) FROM frpm"}]),
            encoding="utf-8",
        )
        (root / "data/raw/external/bird_dev/dev_tables.json").write_text(
            json.dumps([{"db_id": "california_schools", "table_names_original": ["frpm", "satscores", "schools"]}]),
            encoding="utf-8",
        )
        for fn in ("val_iid.jsonl", "val_unseen_schema.jsonl", "val_unseen_skeleton.jsonl", "val_unseen_paraphrase.jsonl"):
            (root / "data/synthetic_v2" / fn).write_text(
                json.dumps({"db_id": "val_db", "question": f"Sample val question for {fn}"}) + "\n",
                encoding="utf-8",
            )
        (root / "data/synthetic_v2/schemas.json").write_text(
            json.dumps({"sealed_hospital": {"tables": [{"name": "patients"}, {"name": "admissions"}]}}),
            encoding="utf-8",
        )
        if include_sealed:
            (root / "data/synthetic_v2/test_sealed.jsonl").write_text(
                json.dumps({"db_id": "sealed_hospital", "question": "List all patients admitted after 2024"}) + "\n",
                encoding="utf-8",
            )

    def test_fails_closed_when_required_sealed_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mock_project(root, include_sealed=False)
            with self.assertRaises(FileNotFoundError):
                build_split_exclusion_set(root, require_sealed_test=True)

    def test_blocks_deliberately_overlapping_fixtures_across_all_channels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mock_project(root, include_sealed=True)
            exc = build_split_exclusion_set(root)

            # 1. Spider Dev question (different casing/punctuation)
            blocked, reason = exc.check_example("how many singers are there")
            self.assertTrue(blocked)
            self.assertEqual(reason, "forbidden_question")

            # 2. Spider-Syn synonym question
            blocked, reason = exc.check_example("Count all vocalists!")
            self.assertTrue(blocked)
            self.assertEqual(reason, "forbidden_question")

            # 3. BIRD Dev table-set match under a RENAMED db_id (specifically caught by AUDIT F5!)
            blocked, reason = exc.check_example(
                "Completely new question on renamed DB",
                db_id="renamed_gretel_edu",
                table_names=["FRPM", "Schools", "SatScores"],
            )
            self.assertTrue(blocked)
            self.assertEqual(reason, "forbidden_table_set")

            # 4. Sealed test question (matched via opaque SHA-256 hash, never leaked into plain set)
            blocked, reason = exc.check_example("list all patients admitted after 2024!")
            self.assertTrue(blocked)
            self.assertEqual(reason, "sealed_test_question")

            # 5. Sealed test table set under renamed db_id
            blocked, reason = exc.check_example(
                "Brand new clinical prompt",
                db_id="other_med_db",
                table_names=["patients", "admissions"],
            )
            self.assertTrue(blocked)
            self.assertEqual(reason, "forbidden_table_set")

            # 6. Canonical SQL exact match when enabled
            blocked, reason = exc.check_example(
                "Totally different wording",
                db_id="clean_db",
                table_names=["alpha", "beta"],
                sql='select  max("free")  from  "frpm";',
                check_sql_exact=True,
            )
            self.assertTrue(blocked)
            self.assertEqual(reason, "forbidden_canonical_sql")

            # 7. Clean disjoint example passes
            blocked, reason = exc.check_example(
                "Show total revenue by warehouse",
                db_id="clean_warehouse",
                table_names=["warehouses", "shipments"],
                sql="SELECT warehouse_id, SUM(amount) FROM shipments GROUP BY warehouse_id",
                check_sql_exact=True,
            )
            self.assertFalse(blocked)
            self.assertIsNone(reason)

    def test_real_repo_exclusion_set_loads_and_covers_all_required_sources(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        if not (repo_root / "data/raw/spider/dev.json").exists():
            self.skipTest("Local Spider/BIRD assets not present")
        exc = build_split_exclusion_set(
            repo_root,
            require_spider=True,
            require_bird_dev=(repo_root / "data/raw/external/bird_dev/dev_20251106.json").exists(),
            require_synth_v2=True,
            require_sealed_test=True,
        )
        summary = exc.summary_dict()
        self.assertEqual(summary["source_counts"]["test_sealed_rows"], 306)
        self.assertGreaterEqual(summary["sealed_question_hashes_count"], 200)
        self.assertGreaterEqual(summary["forbidden_db_ids_count"], 30)
        self.assertGreaterEqual(summary["forbidden_table_sets_count"], 30)
        self.assertEqual(normalize_question("  Hello, World!! "), "hello world")
        self.assertEqual(canonicalize_sql('SELECT "a" FROM "t";'), "select a from t")


if __name__ == "__main__":
    unittest.main()
