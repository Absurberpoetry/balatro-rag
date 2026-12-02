---
language:
- zh
- en
license: cc-by-nc-sa-3.0
task_categories:
- feature-extraction
- question-answering
- text-retrieval
size_categories:
- 1K<n<10K
tags:
- balatro
- rag
- bilingual
- chinese
- wiki
- gaming
- retrieval
configs:
- config_name: knowledge_base
  data_files:
  - split: train
    path: data/balatro_kb.jsonl
- config_name: retrieval_pairs
  data_files:
  - split: train
    path: data/train_pairs.jsonl
  - split: test
    path: data/eval_pairs.jsonl
---

# 🃏 Balatro Bilingual RAG Dataset (`balatro-bilingual-rag`)

> **Comprehensive Bilingual (Simplified Chinese + English) RAG Knowledge Base & Contrastive Retrieval Dataset for *Balatro* (《小丑牌》).**

## 📦 Dataset Summary

- **`knowledge_base` (`data/balatro_kb.jsonl`) — 503 Documents**：全量抓取自 [balatrowiki.org](https://balatrowiki.org)（MediaWiki API 无损模板展开），涵盖全部 157 张小丑牌、37 个牌组、32 张优惠券、30 个盲注、24 个标签、22 张塔罗牌、21 种修饰符、18 张幻灵牌、12 张星球牌、8 个赌注及 142 篇核心机制与攻略。每条文档均对齐了《小丑牌》**官方简体中文译名**、**中文社区黑话/别名**、**60 字内中文核心效果摘要**，并保留原始英文正文与 `source_url`。
- **`retrieval_pairs` (`data/train_pairs.jsonl` / `data/eval_pairs.jsonl`) — 1,806 Train + 206 Test**：面向双语/黑话 RAG Embedding 对比学习微调与评测的问答对（测试集为严格留出的 206 条未见中文/黑话自然检索问句）。
- **`data/balatro_kb_bundle.md`**：单文件完整 Markdown 知识库，可直接导入任意 RAG 聊天机器人使用。

## 🗂️ Data Fields

### `knowledge_base` (`balatro_kb.jsonl`)
- `id`: 词条唯一标识
- `title`: 英文原名（如 `Hanging Chad`）
- `zh_name`: 官方简体中文译名（如 `悬空选票`）
- `aliases`: 中文社区黑话/常用简称数组（如 `["挂票", "打孔票", "照片挂票"]`）
- `entity_type`: 实体类型（`Joker`, `Deck`, `Voucher`, `Blind`, `Tag`, `Tarot`, `Modifier`, `Spectral`, `Planet`, `Stake`, `MechanicsAndOther`）
- `zh_summary`: 地道中文核心效果摘要
- `text`: 供 RAG 检索的结构化中英双语 Markdown 正文
- `source_url`: 原词条 `balatrowiki.org` URL
- `license`: `CC BY-NC-SA 3.0`

### `retrieval_pairs` (`train_pairs.jsonl`, `eval_pairs.jsonl`)
- `doc_id`, `entity_type`, `title`, `zh_name`, `query`, `positive`

## 🚀 Quickstart

```python
from datasets import load_dataset

kb = load_dataset("Absurberpoetry/balatro-bilingual-rag", "knowledge_base", split="train")
pairs = load_dataset("Absurberpoetry/balatro-bilingual-rag", "retrieval_pairs")
print(len(kb), len(pairs["train"]), len(pairs["test"]))  # 503 1806 206
```

## 🔗 Related Resources

- **Fine-Tuned Embedding Model**: `Absurberpoetry/balatro-bge-m3` (`Recall@1: 67.96% → 85.92%`, `Recall@10: 99.03%`)
- **Code & Reproduction Pipeline**: [https://github.com/Absurberpoetry/balatro-rag](https://github.com/Absurberpoetry/balatro-rag)

## ⚖️ License & Attribution (Non-Commercial Only / 禁止直接商用)

- **Plain-Text Data**: Derived from community-contributed text on [balatrowiki.org](https://balatrowiki.org), licensed under **[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)** (Attribution-**NonCommercial**-ShareAlike). Only plain text is included — **zero game artwork, sprites, audio, or proprietary assets** from *Balatro* (LocalThunk / Playstack).
- **Code & Scripts**: Licensed under **[PolyForm Noncommercial License 1.0.0](LICENSE)** (`PolyForm-Noncommercial-1.0.0`). Direct commercial use without prior written authorization is prohibited.
