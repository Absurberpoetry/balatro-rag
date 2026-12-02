# 🃏 Balatro Bilingual RAG (`balatro-bge-m3`)

[![License](https://img.shields.io/badge/Code%20License-PolyForm--Noncommercial--1.0.0-orange.svg)](LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%203.0-blue.svg)](DATA_LICENSE.md)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Absurbedpoetry%2Fbalatro--bge--m3-yellow.svg)](https://huggingface.co/Absurbedpoetry/balatro-bge-m3)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Absurbedpoetry%2Fbalatro--bilingual--rag-green.svg)](https://huggingface.co/datasets/Absurbedpoetry/balatro-bilingual-rag)

> **面向《小丑牌》（Balatro）的中英双语 RAG 知识库与领域微调向量检索模型**
>
> *Bilingual (Simplified Chinese + English) RAG knowledge base & domain-fine-tuned `BAAI/bge-m3` embedding model for Balatro, aligned with official Simplified Chinese localization and real Chinese player community slang.*

- **全量覆盖**：通过 [balatrowiki.org](https://balatrowiki.org) MediaWiki API 无损展开模板，覆盖全部 **503 篇**有效词条（157 张小丑牌、37 个牌组、32 张优惠券、30 个盲注、24 个标签、22 张塔罗牌、21 种修饰符、18 张幻灵牌、12 张星球牌、8 个赌注及 142 篇核心机制与攻略）。
- **地道中文领域对齐**：所有词条均对齐《小丑牌》官方简体中文译名与中文玩家社区高频黑话/简称（如 `Hanging Chad → 悬空选票 / 挂票`、`Cavendish → 卡文迪什 / 大香蕉`、`Gros Michel → 大麦克 / 小香蕉`、`Oops! All 6s → 六六大顺`、`Brainstorm → 头脑风暴 / 脑暴`、`Baron → 男爵`、`Mime → 哑剧演员` 等），杜绝英语机翻裸译。
- **高性价比微调**：在 Google Colab NVIDIA L4 GPU 上使用 `MultipleNegativesRankingLoss` + `BatchSamplers.NO_DUPLICATES` 对 `BAAI/bge-m3` 微调 3 个 Epoch（仅耗时 **5 分 18 秒**），导出的无损 **FP16 轻量化权重仅 1.07 GB**，可直接部署在 4GB 显存显卡（如 GTX 1650）或普通 CPU 上。

---

## 📊 检索效果评测（留出 206 条未见中文/黑话查询 / 503 篇全量库）

完整评测指标见 [eval_report.json](eval_report.json)：

| 指标 | 原生 `BAAI/bge-m3` (Baseline) | 微调后 `balatro-bge-m3` | FP16 轻量版 (`1.07 GB`) | 净提升 |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1** | 67.96% | **85.92%** | **85.92%** | **+17.96%** |
| **Recall@3** | 82.04% | **96.12%** | **96.12%** | **+14.08%** |
| **Recall@5** | 86.89% | **97.57%** | **97.57%** | **+10.68%** |
| **Recall@10** | 90.78% | **99.03%** | **99.03%** | **+8.25%** |
| **MRR@10** | 75.84% | **91.01%** | **91.00%** | **+15.17%** |

### 中文黑话实测对比示例
- **「挂票的效果是什么，怎么配照片」**
  - 微调前：`照片 (0.598)` > `悬空选票 (0.580)`
  - 微调后：**`悬空选票 Hanging Chad (0.425)` > `照片 Photograph (0.340)`**（精准双命中）
- **「手牌每留一张K就乘1.5倍率的是哪张小丑」**
  - 微调前：完全漏检（前 3 为 `印错小丑 / 积分卡 / 半张小丑`）
  - 微调后：**`男爵 Baron (0.541)` 断层第 1**（第 2 名仅 `0.331`）
- **「复制右边小丑牌能力的稀有牌」**
  - 微调后：**`蓝图 Blueprint (0.606)` 第 1 + `头脑风暴 Brainstorm (0.599)` 第 2**

---

## 📁 目录结构

```text
balatro-rag/
├── LICENSE                         # 代码 PolyForm Noncommercial 1.0.0（禁止直接商用）
├── NOTICE                          # 版权与禁止直接商用声明
├── DATA_LICENSE.md                 # Wiki 文本数据 CC BY-NC-SA 3.0 声明与归属
├── eval_report.json                # 完整前后对比与 FP16 评测报告
├── requirements.txt                # Python 依赖清单
├── huggingface/
│   ├── MODEL_CARD.md               # Hugging Face 模型卡片
│   └── DATASET_CARD.md             # Hugging Face 数据集卡片
├── scripts/
│   ├── fetch_balatro_wiki.py       # 无损抓取并展开 Balatro MediaWiki 模板
│   ├── build_dataset.py            # 合并领域标注生成知识库与训练/评测集
│   ├── inspect_dataset.py          # 数据质量与体积抽检
│   ├── pack_for_colab.py           # 打包 397KB 轻量传输包供 Colab 使用
│   ├── train_bge_m3_colab.py       # BAAI/bge-m3 对比学习微调与评测脚本
│   └── publish_to_hf.py            # 一键发布模型与数据集到 Hugging Face Hub
└── data/
    ├── balatro_kb.jsonl            # 503 篇结构化中英双语 RAG 知识库
    ├── balatro_kb_bundle.md        # 单文件 Markdown 知识库（可直接导入聊天机器人）
    ├── train_pairs.jsonl           # 1,806 条对比学习训练问答对
    ├── eval_pairs.jsonl            # 206 条留出验证评测集
    └── annotated_batches/          # 503 条官方简中与黑话领域标注源文件
```

---

## 🚀 快速使用

### 1. 加载微调后的向量模型进行检索

```python
import json
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Absurbedpoetry/balatro-bge-m3")  # Hugging Face 一键加载，或指向本地 balatro-bge-m3-fp16 目录
kb = [json.loads(line) for line in open("data/balatro_kb.jsonl", encoding="utf-8")]

doc_embs = model.encode([d["text"] for d in kb], normalize_embeddings=True, batch_size=32)
q_emb = model.encode(["挂票怎么配照片？"], normalize_embeddings=True)[0]

top3 = np.argsort(-(doc_embs @ q_emb))[:3]
for idx in top3:
    print(kb[idx]["zh_name"], kb[idx]["title"], f"{float(doc_embs[idx] @ q_emb):.3f}")
```

### 2. 一键导入聊天机器人知识库
直接将 [`data/balatro_kb_bundle.md`](data/balatro_kb_bundle.md)（或 [`data/balatro_kb.jsonl`](data/balatro_kb.jsonl)）导入支持 RAG 的聊天机器人（如 [Agy Chat Bot](https://github.com/Absurberpoetry/Agy-chat-bot)）即可开箱即用。

### 3. 自行复现微调

```bash
pip install -r requirements.txt
python scripts/train_bge_m3_colab.py
```

---

## ⚖️ 开源与版权许可（禁止直接商用）

- **本项目全部代码、训练脚本与领域微调权重**：采用 **[PolyForm Noncommercial License 1.0.0](LICENSE)**（SPDX: `PolyForm-Noncommercial-1.0.0`，详见 [NOTICE](NOTICE)），允许个人学习、研究与非商业分享，**未经版权方书面授权禁止任何直接商业使用、收费部署或转售**。
- **知识库纯文本数据**：衍生自 [balatrowiki.org](https://balatrowiki.org)，遵循 **[CC BY-NC-SA 3.0](DATA_LICENSE.md)**（署名-**非商业性使用**-相同方式共享），每条文档均保留原页面 `source_url`，**仅限非商业用途**，且**不包含任何官方游戏美术图片资产**。
- **底层基座模型声明**：微调基于 [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3)（原模型为 MIT 协议），但本项目领域微调权重及配套数据受上述非商业条款约束，禁止直接商用。
