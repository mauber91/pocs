"""Prefetch Spider train_spider.json and tiny HF pretrained checkpoints into workspace cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HF_CACHE = ROOT / "data" / "hf_cache"
SPIDER_DIR = ROOT / "data" / "raw" / "spider"

os.environ["HF_HOME"] = str(HF_CACHE)

TRAIN_URLS = [
    "https://raw.githubusercontent.com/ygan/NatSQL/main/NatSQLv1_6/train_spider.json",
    "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/train_spider.json",
    "https://huggingface.co/datasets/SuperMax991/spider-text2sql/resolve/main/train_spider.json",
]

HF_MODELS = [
    "google/electra-small-discriminator",
    "sentence-transformers/all-MiniLM-L6-v2",
]


def fetch_train_spider() -> None:
    dest = SPIDER_DIR / "train_spider.json"
    if not dest.exists():
        last_err = None
        for url in TRAIN_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "tiny-text-to-sql-research/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                parsed = json.loads(data.decode("utf-8"))
                dest.write_bytes(data)
                print(f"Downloaded train_spider.json: {len(parsed)} entries ({len(data)} bytes) from {url}")
                prov_path = SPIDER_DIR / "PROVENANCE.json"
                prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {"files": {}}
                prov["files"]["train_spider.json"] = {
                    "url": url,
                    "bytes": len(data),
                    "entries": len(parsed),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                prov_path.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"{url}: {exc}"
        else:
            print(f"[Warn] Could not download train_spider.json ({last_err}); continuing with synthetic_v2 train only.")
    else:
        print(f"train_spider.json already present ({dest.stat().st_size} bytes)")


def fetch_hf_models() -> None:
    from transformers import AutoModel, AutoTokenizer

    HF_CACHE.mkdir(parents=True, exist_ok=True)
    for name in HF_MODELS:
        print(f"Caching HF model & tokenizer: {name} -> {HF_CACHE}")
        AutoTokenizer.from_pretrained(name, cache_dir=str(HF_CACHE))
        AutoModel.from_pretrained(name, cache_dir=str(HF_CACHE))
    print("All HF assets cached successfully.")


if __name__ == "__main__":
    fetch_train_spider()
    fetch_hf_models()
