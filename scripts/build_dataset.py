#!/usr/bin/env python3
"""Merge cleaned balatrowiki.org articles with Chinese Balatro annotations into:
1. Bilingual structured RAG knowledge base (`data/balatro_kb.jsonl` + `data/balatro_kb_bundle.md`)
2. Contrastive fine-tuning pairs (`data/train_pairs.jsonl`) for BAAI/bge-m3
3. Stratified held-out evaluation benchmark (`data/eval_pairs.jsonl`)

Code License: PolyForm-Noncommercial-1.0.0 (Non-Commercial Use Only)
Data License: CC BY-NC-SA 3.0 (derived from https://balatrowiki.org)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ANNOT_DIR = DATA_DIR / "annotated_batches"


def build_doc_markdown(raw: dict[str, Any], ann: dict[str, Any]) -> str:
    title = raw["title"]
    zh_name = str(ann.get("zh_name") or title).strip()
    aliases = [str(a).strip() for a in (ann.get("aliases") or []) if str(a).strip()]
    zh_summary = str(ann.get("zh_summary") or "").strip()
    entity_type = raw.get("entity_type") or "Other"
    infobox = raw.get("infobox") or {}
    body = (raw.get("body_text") or "").strip()

    header = f"# {zh_name} ({title})" if zh_name and zh_name != title else f"# {title}"
    lines: list[str] = [header]
    lines.append(f"- 类别: {entity_type}")
    if aliases:
        lines.append(f"- 中文别名/黑话: {'、'.join(aliases)}")
    if zh_summary:
        lines.append(f"- 中文核心效果: {zh_summary}")

    meta_bits: list[str] = []
    for k, label in (
        ("rarity", "稀有度"),
        ("cost", "价格"),
        ("unlock", "解锁条件"),
        ("type", "效果类型"),
        ("activation", "触发时机"),
        ("effect", "Effect"),
    ):
        v = str(infobox.get(k) or "").strip()
        if v:
            meta_bits.append(f"- {label}: {v}")
    lines.extend(meta_bits)

    if body:
        # Keep concise body up to ~2400 chars so single card fits cleanly in bge-m3 window
        trimmed_body = body[:2400].strip()
        lines.append("")
        lines.append(trimmed_body)

    lines.append("")
    lines.append(f"来源: {raw['source_url']} (CC BY-NC-SA 3.0)")
    return "\n".join(lines).strip()


def main() -> None:
    raw_items: list[dict[str, Any]] = json.loads((DATA_DIR / "balatro_wiki_raw_clean.json").read_text(encoding="utf-8"))
    ann_map: dict[str, dict[str, Any]] = {}
    for f in sorted(ANNOT_DIR.glob("annotated_batch_*.json")):
        arr = json.loads(f.read_text(encoding="utf-8"))
        for item in arr:
            if isinstance(item, dict) and item.get("id"):
                ann_map[str(item["id"])] = item

    missing = [r["id"] for r in raw_items if r["id"] not in ann_map]
    print(f"Loaded {len(raw_items)} raw articles, {len(ann_map)} annotations (missing={len(missing)})")
    if missing:
        print("First 10 missing IDs:", missing[:10])

    kb_records: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    rng = random.Random(42)

    for raw in raw_items:
        ann = ann_map.get(raw["id"], {})
        doc_text = build_doc_markdown(raw, ann)
        zh_name = str(ann.get("zh_name") or raw["title"]).strip()
        aliases = [str(a).strip() for a in (ann.get("aliases") or []) if str(a).strip()]

        kb_records.append(
            {
                "id": raw["id"],
                "title": raw["title"],
                "zh_name": zh_name,
                "aliases": aliases,
                "entity_type": raw["entity_type"],
                "zh_summary": str(ann.get("zh_summary") or "").strip(),
                "text": doc_text,
                "source_url": raw["source_url"],
                "license": "CC BY-NC-SA 3.0",
            }
        )

        # Collect training/eval queries for this document
        queries: list[str] = []
        for q in (ann.get("queries") or []):
            qs = str(q).strip()
            if qs and qs not in queries:
                queries.append(qs)
        # Ensure at least one English/bilingual query as well
        en_q = f"What does {raw['title']} do in Balatro?"
        if en_q not in queries:
            queries.append(en_q)

        # Split queries per doc or by doc: hold out 1 Chinese query from ~25% of docs for realistic eval
        for q in queries:
            all_pairs.append(
                {
                    "doc_id": raw["id"],
                    "entity_type": raw["entity_type"],
                    "title": raw["title"],
                    "zh_name": zh_name,
                    "query": q,
                    "positive": doc_text,
                }
            )

    # Hold out 15% of queries (strictly unseen queries, stratified across Chinese & English) for eval
    # while keeping at least 2 training queries per document so the model learns every card!
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for pair in all_pairs:
        by_doc.setdefault(pair["doc_id"], []).append(pair)

    train_pairs: list[dict[str, Any]] = []
    eval_pairs: list[dict[str, Any]] = []
    for doc_id, plist in by_doc.items():
        rng.shuffle(plist)
        if len(plist) >= 3 and rng.random() < 0.45:
            # Prefer a Chinese query in eval_pairs to test real Chinese retrieval!
            zh_idx = next((i for i, p in enumerate(plist) if any("\u4e00" <= ch <= "\u9fff" for ch in p["query"])), 0)
            eval_pairs.append(plist.pop(zh_idx))
        train_pairs.extend(plist)

    rng.shuffle(train_pairs)
    rng.shuffle(eval_pairs)

    with (DATA_DIR / "balatro_kb.jsonl").open("w", encoding="utf-8") as fh:
        for rec in kb_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (DATA_DIR / "train_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in train_pairs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (DATA_DIR / "eval_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in eval_pairs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Also emit a clean single Markdown bundle for direct upload into Agy Chat Bot RAG
    bundle_parts = [rec["text"] for rec in kb_records]
    (DATA_DIR / "balatro_kb_bundle.md").write_text("\n\n---\n\n".join(bundle_parts), encoding="utf-8")

    print(f"Saved KB: {len(kb_records)} docs -> data/balatro_kb.jsonl")
    print(f"Saved Train pairs: {len(train_pairs)} -> data/train_pairs.jsonl")
    print(f"Saved Eval pairs: {len(eval_pairs)} -> data/eval_pairs.jsonl")


if __name__ == "__main__":
    main()
