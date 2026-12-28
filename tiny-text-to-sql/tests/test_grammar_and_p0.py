"""Tests for EBNF PointerIRGrammarMask, shuffled multi-topology Synthetic v2, and P0 baseline."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from tiny_text_to_sql import (
    PointerIRGrammarMask,
    build_permuted_variant,
    build_synthetic_v2_dataset,
    get_domain_catalog,
    load_spider_tables,
    parse_ir,
    predict_p0,
)


class TestPointerIRGrammarMask(unittest.TestCase):
    def test_soundness_200_random_constrained_rollouts(self) -> None:
        """Every completed rollout sampled uniformly from allowed_tokens MUST parse cleanly via parse_ir."""
        dom = get_domain_catalog()[0]
        schema = dom.schema
        rng = random.Random(42)

        for trial in range(200):
            n_q = rng.randint(4, 15)
            mask = PointerIRGrammarMask(schema, num_question_tokens=n_q, type_constrained=True)
            prefix: list[str] = []
            for _step in range(80):
                allowed = sorted(mask.allowed_tokens(prefix))
                if not allowed:
                    break
                # Slight bias toward <EOS> when available so rollouts terminate cleanly
                if "<EOS>" in allowed and len(prefix) > 6 and rng.random() < 0.35:
                    tok = "<EOS>"
                else:
                    tok = rng.choice(allowed)
                prefix.append(tok)
                if tok == "<EOS>":
                    break
            self.assertEqual(prefix[-1], "<EOS>", f"Rollout {trial} failed to terminate: {prefix}")
            self.assertTrue(mask.validate_sequence(prefix), f"Mask rejected own rollout: {prefix}")
            parse_ir(prefix)  # Must parse without IRParseError

    def test_type_constraints_block_invalid_agg_and_like(self) -> None:
        dom = get_domain_catalog()[0]
        schema = dom.schema
        mask = PointerIRGrammarMask(schema, num_question_tokens=8, type_constrained=True)

        # After SELECT SUM, TEXT columns must be masked out!
        allowed_sum_cols = mask.allowed_tokens(["<BOS>", "SELECT", "SUM"])
        for col in schema.indexed_columns:
            tok = f"@C{col.index}"
            if col.col_type.is_numeric():
                self.assertIn(tok, allowed_sum_cols)
            else:
                self.assertNotIn(tok, allowed_sum_cols)

        # After WHERE @C0 (INT), LIKE_CONTAINS must be masked out!
        allowed_int_ops = mask.allowed_tokens(["<BOS>", "SELECT", "NONE", "@C0", "WHERE", "@C0"])
        self.assertNotIn("LIKE_CONTAINS", allowed_int_ops)
        self.assertIn("EQ", allowed_int_ops)
        self.assertIn("GT", allowed_int_ops)

    def test_100pct_recall_on_real_spider_and_spider_syn_slices(self) -> None:
        """If Spider Tier-1 slices are present locally, grammar mask MUST accept 100% of gold sequences."""
        root = Path(__file__).resolve().parents[1]
        tables_path = root / "data" / "raw" / "spider" / "tables.json"
        slice_dir = root / "data" / "spider_v1_slice"
        if not tables_path.exists() or not slice_dir.exists():
            self.skipTest("Spider slices not present locally.")

        schemas = load_spider_tables(tables_path)
        for fname in ("spider_dev_tier1.jsonl", "spider_syn_dev_tier1.jsonl"):
            p = slice_dir / fname
            if not p.exists():
                continue
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").strip().splitlines() if ln]
            self.assertGreater(len(rows), 500)
            for row in rows:
                schema = schemas[row["db_id"]].schema
                mask = PointerIRGrammarMask(schema, len(row["question_tokens"]), type_constrained=True)
                self.assertTrue(
                    mask.validate_sequence(row["pointer_ir_tokens"]),
                    f"Mask rejected valid Spider gold IR in {fname} ({row['id']}): {row['pointer_ir_tokens']}",
                )


class TestSyntheticV2ShufflingAndP0(unittest.TestCase):
    def test_slot_permutation_destroys_fixed_col_shortcut(self) -> None:
        dom = get_domain_catalog()[0]
        amt_indices = set()
        topologies = ("pair_2", "chain_3", "chain_4", "star_4")
        for i in range(16):
            var = build_permuted_variant(dom, topologies[i % 4], variant_idx=i, seed=1000 + i * 71)
            amt_indices.add(var.role_col["f_amt"])
        # Same semantic column (f_amt) must land across many distinct @C* positions
        self.assertGreaterEqual(len(amt_indices), 6, f"Insufficient slot diversity: {amt_indices}")

    def test_synthetic_v2_splits_and_p0_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = build_synthetic_v2_dataset(
                Path(tmpdir), seed=99, train_variants_per_domain=4, eval_variants_per_domain=2
            )
            # All 4 topologies present in train
            self.assertEqual(set(manifest["splits"]["train"]["topologies"]), {"pair_2", "chain_3", "chain_4", "star_4"})
            # val_iid covers ALL 10 seen skeletons (fixing v1's 3-skeleton limitation!)
            self.assertEqual(len(manifest["splits"]["val_iid"]["skeletons"]), 10)
            # Zero base-domain overlap across train, val_unseen_schema, test_sealed
            tr_dom = set(manifest["splits"]["train"]["base_domains"])
            va_dom = set(manifest["splits"]["val_unseen_schema"]["base_domains"])
            te_dom = set(manifest["splits"]["test_sealed"]["base_domains"])
            self.assertTrue(tr_dom.isdisjoint(va_dom))
            self.assertTrue(tr_dom.isdisjoint(te_dom))
            self.assertTrue(va_dom.isdisjoint(te_dom))

        # Smoke test P0 baseline returns valid mask-legal IR
        dom = get_domain_catalog()[0]
        for q in [
            "Compute the average order total across all orders where order total is not null.",
            "Delete all orders older than 2025-07-01.",
            "Show the most profitable customers from last fiscal quarter.",
        ]:
            prog, toks = predict_p0(q, dom.schema, allow_abstain=True)
            mask = PointerIRGrammarMask(dom.schema, len(q.split()) + 5, type_constrained=True)
            self.assertTrue(mask.validate_sequence(toks), f"P0 produced invalid IR: {toks}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
