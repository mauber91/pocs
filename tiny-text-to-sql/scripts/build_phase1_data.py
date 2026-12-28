"""Build Phase 1 synthetic splits and (if present) analyze Spider / Spider-Syn Tier-1 coverage."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_text_to_sql import analyze_spider_dataset, build_synthetic_dataset


def main() -> None:
    synth_dir = ROOT / "data" / "synthetic_v1"
    manifest = build_synthetic_dataset(synth_dir, seed=20261226)
    print("=== Synthetic v1 dataset built ===")
    for name, info in manifest["splits"].items():
        print(
            f"  {name:22s}: total={info['count']:4d} "
            f"(exec={info['executable']:3d}, abstain={info['abstain']:2d}) | "
            f"schemas={len(info['schemas']):2d}, skels={len(info['skeletons']):2d}, styles={len(info['styles'])}"
        )

    spider_dir = ROOT / "data" / "raw" / "spider"
    tables_path = spider_dir / "tables.json"
    base_dev_path = spider_dir / "dev.json"
    if tables_path.exists():
        reports = {}
        for label, fname, use_base in [
            ("spider_dev", "dev.json", False),
            ("spider_syn_dev", "dev_syn.json", True),
        ]:
            ex_path = spider_dir / fname
            if ex_path.exists():
                out_slice = ROOT / "data" / "spider_v1_slice" / f"{label}_tier1.jsonl"
                db_root = spider_dir / "database" if (spider_dir / "database").exists() else None
                rep = analyze_spider_dataset(
                    tables_path,
                    ex_path,
                    db_root=db_root,
                    output_slice_path=out_slice,
                    base_spider_json_path=(base_dev_path if use_base and base_dev_path.exists() else None),
                )
                reports[label] = rep
                print(f"\n=== {label} Tier-1 Coverage ===")
                print(
                    f"  Tier-1 exact: {rep['supported_tier1']}/{rep['total_examples']} "
                    f"({rep['supported_tier1_pct']}%) | "
                    f"incl. unaligned lits: {rep['supported_tier1_including_unaligned_lit']}/{rep['total_examples']} "
                    f"({rep['supported_tier1_including_unaligned_lit_pct']}%)"
                )
                for cat, cnt in rep["breakdown"].items():
                    print(f"    {cat:34s}: {cnt}")
        if reports:
            rep_path = ROOT / "data" / "spider_v1_slice" / "coverage_report.json"
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        print(f"\n[Info] Spider raw files not found at {spider_dir}; skipping real Spider analysis.")


if __name__ == "__main__":
    main()
