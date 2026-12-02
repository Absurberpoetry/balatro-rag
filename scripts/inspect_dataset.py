#!/usr/bin/env python3
"""Quick quality & size inspection for the built Balatro RAG dataset."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    kb = [json.loads(x) for x in (DATA_DIR / "balatro_kb.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    train = [json.loads(x) for x in (DATA_DIR / "train_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = [json.loads(x) for x in (DATA_DIR / "eval_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    by_title = {d["title"]: d for d in kb}
    targets = [
        "Hanging Chad",
        "Blueprint",
        "Brainstorm",
        "Baron",
        "Mime",
        "Cavendish",
        "Gros Michel",
        "Photograph",
        "Oops! All 6s",
        "Perkeo",
        "Triboulet",
        "Canio",
        "Chicot",
        "Yorick",
        "Wee Joker",
        "Stuntman",
        "The Plant",
        "The Flint",
        "Vampire",
        "DNA",
    ]
    print("=== Iconic Card Spot Check ===")
    for t in targets:
        d = by_title.get(t)
        if d:
            print(f"  {t:16s} => {d['zh_name']} | aliases={d['aliases']} | {d['zh_summary']}")
        else:
            print(f"  {t:16s} => [MISSING]")

    empty_zh = [d["title"] for d in kb if not d.get("zh_summary")]
    empty_alias = [d["title"] for d in kb if not d.get("aliases")]
    print(f"\nTotal KB: {len(kb)} | empty_zh_summary: {len(empty_zh)} | empty_aliases: {len(empty_alias)}")
    print(f"Train pairs: {len(train)} | Eval pairs: {len(ev)}")

    print("\n=== File Sizes ===")
    for fname in ("balatro_kb.jsonl", "train_pairs.jsonl", "eval_pairs.jsonl", "balatro_kb_bundle.md"):
        raw_bytes = (DATA_DIR / fname).read_bytes()
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
        print(f"  {fname:24s}: raw={len(raw_bytes)/1024:7.1f} KB | gzip={len(gz_bytes)/1024:6.1f} KB")

    print("\n=== Sample Eval Queries (first 8) ===")
    for row in ev[:8]:
        print(f"  [{row['zh_name']} / {row['title']}] Q: {row['query']}")


if __name__ == "__main__":
    main()
