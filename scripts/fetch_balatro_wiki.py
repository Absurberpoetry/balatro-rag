#!/usr/bin/env python3
"""Fetch and clean all Balatro Wiki articles from balatrowiki.org MediaWiki API.

Data License: CC BY-NC-SA 3.0 (https://creativecommons.org/licenses/by-nc-sa/3.0/)
Source: https://balatrowiki.org
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API_URL = "https://balatrowiki.org/api.php"
WIKI_BASE = "https://balatrowiki.org/w/"
USER_AGENT = "BalatroRAGBuilder/1.0 (https://github.com/Absurberpoetry; non-commercial RAG research)"
PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "http://127.0.0.1:7890"


def _build_opener() -> urllib.request.OpenerDirector:
    handlers: list[Any] = []
    if PROXY:
        handlers.append(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    return urllib.request.build_opener(*handlers)


def fetch_all_articles() -> list[dict[str, Any]]:
    opener = _build_opener()
    pages_by_id: dict[int, dict[str, Any]] = {}
    cont: dict[str, str] = {}
    batch_num = 0

    while True:
        batch_num += 1
        params: dict[str, str] = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "allpages",
            "gapnamespace": "0",
            "gapfilterredir": "nonredirects",
            "gaplimit": "50",
            "prop": "revisions|categories",
            "rvprop": "content|timestamp",
            "rvslots": "main",
            "cllimit": "max",
        }
        params.update(cont)
        url = API_URL + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with opener.open(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        for page in data.get("query", {}).get("pages", []):
            pid = int(page.get("pageid", 0))
            if pid <= 0:
                continue
            entry = pages_by_id.setdefault(
                pid,
                {
                    "pageid": pid,
                    "title": str(page.get("title") or "").strip(),
                    "categories": [],
                    "wikitext": "",
                    "timestamp": "",
                },
            )
            cats = [
                str(c.get("title") or "").replace("Category:", "").strip()
                for c in (page.get("categories") or [])
                if isinstance(c, dict)
            ]
            for c in cats:
                if c and c not in entry["categories"]:
                    entry["categories"].append(c)
            revs = page.get("revisions") or []
            if revs and isinstance(revs[0], dict):
                slots = revs[0].get("slots") or {}
                main_slot = slots.get("main") if isinstance(slots, dict) else {}
                content = str((main_slot or {}).get("content") or "")
                if content:
                    entry["wikitext"] = content
                ts = str(revs[0].get("timestamp") or "")
                if ts:
                    entry["timestamp"] = ts

        print(f"Batch {batch_num}: total unique pages so far = {len(pages_by_id)}", flush=True)
        if "continue" not in data:
            break
        cont = {k: str(v) for k, v in data["continue"].items()}
        time.sleep(0.4)

    return sorted(pages_by_id.values(), key=lambda x: x["title"].lower())


_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.DOTALL | re.IGNORECASE)
_SECTION_TAG_RE = re.compile(r"</?section[^>]*>", re.IGNORECASE)
_FILE_RE = re.compile(r"\[\[(?:File|Image):[^\]]+\]\]", re.IGNORECASE)
_CAT_LINK_RE = re.compile(r"\[\[Category:[^\]]+\]\]", re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_EXTLINK_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_HTML_TAG_RE = re.compile(r"</?(?:br|p|div|span|small|big|sup|sub|nowiki|gallery|table|tr|td|th|center)[^>]*>", re.IGNORECASE)

# Lossless Balatro Wiki inline template expanders (innermost-first)
_HL_RE = re.compile(r"\{\{(?:hl|Hl|HL|c|C|color|Color)\|[^|{}]+\|([^{}]+)\}\}")
_MULT_RE = re.compile(r"\{\{(?:mult|Mult|MULT)\|([^{}]+)\}\}")
_XMULT_RE = re.compile(r"\{\{(?:xmult|Xmult|XMult|XMULT)\|([^{}]+)\}\}")
_CHIPS_RE = re.compile(r"\{\{(?:chips|Chips|CHIPS)\|([^{}]+)\}\}")
_MONEY_RE = re.compile(r"\{\{(?:money|Money|\$)\|([^{}]+)\}\}")
_CURRENTLY_RE = re.compile(r"\{\{(?:currently|Currently)\|([^{}]+)\}\}")
_ROOM_RE = re.compile(r"\{\{(?:room|Room)(?:\|[^{}]*)?\}\}")
_SEAL_RE = re.compile(r"\{\{(?:seal|Seal)\|([^{}|]+)(?:\|[^{}]*)?\}\}")
_DECK_RE = re.compile(r"\{\{(?:d|D|deck|Deck)\|([^{}|]+)(?:\|[^{}]*)?\}\}")
_SUIT_RE = re.compile(r"\{\{(?:suit|Suit|s|S)\|([^{}|]+)(?:\|[^{}]*)?\}\}")
_CARD_TYPE_EMPTY_RE = re.compile(r"\{\{(Tarot|Planet|Spectral|Voucher|Joker|Edition|Enhancement|Blind|Tag|Stake)\|\s*\}\}", re.IGNORECASE)
_INLINE_REF_RE = re.compile(
    r"\{\{(?:ct|CT|j|J|t|T|p|P|v|V|b|B|ph|PH|tag|Tag|Mod|mod|Achievement|achievement|Tarot|Planet|Spectral|Voucher|Edition|Enhancement|Sticker|Blind|Stake)\|([^{}|]+)(?:\|[^{}]*)?\}\}"
)


def _expand_inline_templates(text: str, page_title: str = "") -> str:
    if page_title:
        text = text.replace("{{FULLPAGENAME}}", page_title).replace("{{PAGENAME}}", page_title)
    for _ in range(6):
        prev = text
        text = _ROOM_RE.sub("(Must have room)", text)
        text = _CARD_TYPE_EMPTY_RE.sub(lambda m: m.group(1), text)
        text = _HL_RE.sub(r"\1", text)
        text = _MULT_RE.sub(lambda m: f"{m.group(1).strip()} Mult", text)
        text = _XMULT_RE.sub(lambda m: f"{m.group(1).strip()} Mult", text)
        text = _CHIPS_RE.sub(lambda m: f"{m.group(1).strip()} Chips", text)
        text = _MONEY_RE.sub(lambda m: m.group(1).strip(), text)
        text = _CURRENTLY_RE.sub(lambda m: f"(Currently {m.group(1).strip()})", text)
        text = _SEAL_RE.sub(lambda m: f"{m.group(1).strip()} Seal", text)
        text = _DECK_RE.sub(lambda m: f"{m.group(1).strip()} Deck", text)
        text = _SUIT_RE.sub(r"\1", text)
        text = _INLINE_REF_RE.sub(r"\1", text)
        if text == prev:
            break
    return text


def extract_infobox_fields(wikitext: str, page_title: str = "") -> dict[str, str]:
    """Extract key=value fields from the primary infobox template if present."""
    fields: dict[str, str] = {}
    m = re.search(
        r"\{\{(?:Infobox|Joker|Tarot|Planet|Spectral|Voucher|Blind|Deck|Stake|Tag|Booster|Enhancement|Edition|Seal|Sticker|Challenge)[^\n]*\n",
        wikitext,
        re.IGNORECASE,
    )
    if not m:
        return fields
    start = m.end()
    depth = 2
    i = start
    end = len(wikitext)
    while i < len(wikitext) - 1:
        two = wikitext[i : i + 2]
        if two == "{{":
            depth += 2
            i += 2
            continue
        if two == "}}":
            depth -= 2
            i += 2
            if depth <= 0:
                end = i - 2
                break
            continue
        i += 1
    block = wikitext[start:end]
    for line in block.splitlines():
        line_s = line.strip()
        if line_s.startswith("|") and "=" in line_s:
            k, v = line_s[1:].split("=", 1)
            k = k.strip().lower()
            v_clean = clean_wikitext(v, page_title=page_title).strip()
            if k and v_clean and k not in ("image", "image2", "negativeimage", "caption", "internal_id", "width", "height"):
                fields[k] = v_clean
    if "buyprice" in fields and "cost" not in fields:
        bp = fields["buyprice"]
        fields["cost"] = bp if bp.startswith("$") else f"${bp}"
    return fields


def clean_wikitext(raw: str, *, page_title: str = "") -> str:
    text = _COMMENT_RE.sub("", raw or "")
    text = _REF_RE.sub("", text)
    text = _SECTION_TAG_RE.sub("", text)
    text = _FILE_RE.sub("", text)
    text = _CAT_LINK_RE.sub("", text)
    text = _expand_inline_templates(text, page_title=page_title)
    # Remove remaining block templates like {{Navbox...}} / {{Joker info...}} cleanly
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        if text[i : i + 2] == "{{":
            depth += 1
            i += 2
        elif text[i : i + 2] == "}}" and depth > 0:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    text = "".join(out)
    text = _WIKILINK_RE.sub(r"\1", text)
    text = _EXTLINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = re.sub(r"'''([^']+)'''", r"\1", text)
    text = re.sub(r"''([^']+)''", r"\1", text)
    # Remove wiki table syntax noise while preserving cell text
    lines: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith(("{|", "|}", "|-", "!scope", "style=", "class=")):
            continue
        if s.startswith(("|", "!")):
            s = re.sub(r"^[|!]+\s*", "", s)
            s = re.sub(r"\s*\|\|\s*", " | ", s)
        s = re.sub(r"[ \t]+", " ", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines).strip()


def classify_article(title: str, categories: list[str]) -> str:
    cats_low = " | ".join(c.lower() for c in categories)
    if "jokers" in cats_low or "joker" in cats_low:
        return "Joker"
    if "tarot cards" in cats_low:
        return "Tarot"
    if "planet cards" in cats_low:
        return "Planet"
    if "spectral cards" in cats_low:
        return "Spectral"
    if "vouchers" in cats_low:
        return "Voucher"
    if "blinds" in cats_low:
        return "Blind"
    if "decks" in cats_low:
        return "Deck"
    if "stakes" in cats_low:
        return "Stake"
    if "tags" in cats_low:
        return "Tag"
    if "booster packs" in cats_low:
        return "BoosterPack"
    if "challenges" in cats_low:
        return "Challenge"
    if "card modifiers" in cats_low or "editions" in cats_low or "enhancements" in cats_low or "seals" in cats_low or "stickers" in cats_low:
        return "Modifier"
    if "poker hands" in cats_low:
        return "PokerHand"
    return "MechanicsAndOther"


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "balatro_wiki_wikitext_cache.json"

    if cache_path.is_file():
        raw_pages = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(raw_pages)} cached raw wikitext pages.")
    else:
        raw_pages = fetch_all_articles()
        cache_path.write_text(json.dumps(raw_pages, ensure_ascii=False), encoding="utf-8")

    cleaned: list[dict[str, Any]] = []
    type_counts: dict[str, int] = {}
    skipped_disamb = 0

    for p in raw_pages:
        title = p["title"]
        wt = p["wikitext"]
        if not wt or wt.strip().lower().startswith("#redirect"):
            continue
        cats = p.get("categories") or []
        if any("disambiguation" in c.lower() for c in cats):
            skipped_disamb += 1
            continue
        infobox = extract_infobox_fields(wt, page_title=title)
        body = clean_wikitext(wt, page_title=title)
        if not body and not infobox:
            continue
        if "may refer to:" in (body[:120].lower()) and len(body) < 350:
            skipped_disamb += 1
            continue
        entity_type = classify_article(title, cats)
        type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        source_url = WIKI_BASE + urllib.parse.quote(title.replace(" ", "_"))
        effect_summary = (
            infobox.get("effect")
            or infobox.get("description")
            or infobox.get("ability")
            or (body.splitlines()[0] if body else "")
        )[:260]
        cleaned.append(
            {
                "id": f"balatro_{p['pageid']}",
                "pageid": p["pageid"],
                "title": title,
                "entity_type": entity_type,
                "categories": cats,
                "infobox": infobox,
                "effect_summary": effect_summary,
                "body_text": body,
                "source_url": source_url,
                "updated_at": p["timestamp"],
                "license": "CC BY-NC-SA 3.0",
            }
        )

    (out_dir / "balatro_wiki_raw_clean.json").write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Rebuild ultra-compact annotation batches cleanly
    batches_dir = out_dir / "annotation_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    for old_b in batches_dir.glob("batch_*.json"):
        old_b.unlink()

    batch_size = 75
    compact_items = [
        {
            "id": item["id"],
            "title": item["title"],
            "entity_type": item["entity_type"],
            "rarity": item["infobox"].get("rarity", ""),
            "cost": item["infobox"].get("cost", ""),
            "summary": item["effect_summary"][:200],
        }
        for item in cleaned
    ]
    num_batches = 0
    for idx in range(0, len(compact_items), batch_size):
        num_batches += 1
        chunk = compact_items[idx : idx + batch_size]
        (batches_dir / f"batch_{num_batches:02d}.json").write_text(
            json.dumps(chunk, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"DONE! Saved {len(cleaned)} cleaned articles (skipped {skipped_disamb} disambiguation pages) into {num_batches} compact batches.")
    print("Type breakdown:", json.dumps(type_counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
