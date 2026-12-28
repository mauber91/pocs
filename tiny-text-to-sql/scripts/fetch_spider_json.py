"""Fetch public Spider & Spider-Syn JSON files (CC BY-SA 4.0) with provenance logging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "spider"

# Candidate raw GitHub URLs for each artifact (tried in order; exact resolved URL recorded in PROVENANCE.json)
TARGETS = {
    "tables.json": [
        "https://raw.githubusercontent.com/ygan/Spider-Syn/main/Spider-Syn/tables.json",
        "https://raw.githubusercontent.com/ygan/NatSQL/main/NatSQLv1_6/tables.json",
        "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json",
    ],
    "dev.json": [
        "https://raw.githubusercontent.com/ygan/NatSQL/main/NatSQLv1_6/dev.json",
        "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/dev.json",
    ],
    "train_spider.json": [
        "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/train_spider.json",
    ],
    "dev_syn.json": [
        "https://raw.githubusercontent.com/ygan/Spider-Syn/main/Spider-Syn/dev.json",
    ],
}


def fetch_first(urls: list[str], dest: Path) -> dict:
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tiny-text-to-sql-research/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            # Validate JSON before saving
            parsed = json.loads(data.decode("utf-8"))
            dest.write_bytes(data)
            return {
                "url": url,
                "bytes": len(data),
                "entries": len(parsed) if isinstance(parsed, list) else len(parsed.keys()),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        except Exception as exc:  # noqa: BLE001
            last_err = f"{url}: {exc}"
    raise RuntimeError(f"Failed to download {dest.name}. Last error: {last_err}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    provenance = {
        "license_note": "Spider (Yu et al., EMNLP 2018) and Spider-Syn (Gan et al., ACL 2021) are distributed under CC BY-SA 4.0.",
        "files": {},
    }
    for fname, urls in TARGETS.items():
        info = fetch_first(urls, OUT_DIR / fname)
        provenance["files"][fname] = info
        print(f"Downloaded {fname}: {info['entries']} entries ({info['bytes']} bytes) from {info['url']}")
    (OUT_DIR / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
