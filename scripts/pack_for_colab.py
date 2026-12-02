#!/usr/bin/env python3
"""Pack balatro_kb.jsonl + compact train/eval query indices into a single tiny gzipped JSON
so it can be transferred to Google Colab cleanly (no duplicated doc texts)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    kb = [json.loads(x) for x in (DATA_DIR / "balatro_kb.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    train = [json.loads(x) for x in (DATA_DIR / "train_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = [json.loads(x) for x in (DATA_DIR / "eval_pairs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    payload = {
        "kb": kb,
        "train_idx": [{"doc_id": r["doc_id"], "query": r["query"]} for r in train],
        "eval_idx": [{"doc_id": r["doc_id"], "query": r["query"]} for r in ev],
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=9)
    out_gz = DATA_DIR / "balatro_colab_bundle.json.gz"
    out_gz.write_bytes(gz)
    b64_len = len(base64.b64encode(gz))
    print(f"Packed {len(kb)} docs + {len(train)} train + {len(ev)} eval -> {out_gz.name}")
    print(f"  raw={len(raw)/1024:.1f} KB | gzip={len(gz)/1024:.1f} KB | base64={b64_len/1024:.1f} KB")


if __name__ == "__main__":
    main()
