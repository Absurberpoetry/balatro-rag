#!/usr/bin/env python3
"""Fine-tune BAAI/bge-m3 on the Balatro bilingual RAG dataset (designed for Google Colab L4 / A100).

Evaluates Recall@1, Recall@3, Recall@5, MRR@10 BEFORE and AFTER fine-tuning on held-out queries,
then optionally exports an INT8 ONNX model for 4GB VRAM local deployment.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_retrieval(
    model: SentenceTransformer,
    kb_docs: list[dict[str, Any]],
    eval_pairs: list[dict[str, Any]],
    *,
    label: str = "",
) -> dict[str, float]:
    doc_ids = [d["id"] for d in kb_docs]
    doc_texts = [d["text"] for d in kb_docs]
    queries = [e["query"] for e in eval_pairs]
    gold_ids = [e["doc_id"] for e in eval_pairs]

    doc_embs = model.encode(doc_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode(queries, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    scores = np.matmul(q_embs, doc_embs.T)

    r1 = r3 = r5 = r10 = 0
    mrr10 = 0.0
    n = len(eval_pairs)
    for i, gid in enumerate(gold_ids):
        ranked_idx = np.argsort(-scores[i])[:10]
        ranked_ids = [doc_ids[idx] for idx in ranked_idx]
        if gid in ranked_ids[:1]:
            r1 += 1
        if gid in ranked_ids[:3]:
            r3 += 1
        if gid in ranked_ids[:5]:
            r5 += 1
        if gid in ranked_ids[:10]:
            r10 += 1
            rank = ranked_ids.index(gid) + 1
            mrr10 += 1.0 / rank

    metrics = {
        "recall@1": round(r1 / max(1, n), 4),
        "recall@3": round(r3 / max(1, n), 4),
        "recall@5": round(r5 / max(1, n), 4),
        "recall@10": round(r10 / max(1, n), 4),
        "mrr@10": round(mrr10 / max(1, n), 4),
        "num_eval_queries": n,
        "num_corpus_docs": len(kb_docs),
    }
    print(f"\n=== [{label}] Eval Metrics ({n} queries / {len(kb_docs)} docs) ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:10s}: {v * 100:.2f}%")
    return metrics


def run_demo_queries(model: SentenceTransformer, kb_docs: list[dict[str, Any]], label: str) -> None:
    demo_qs = [
        "挂票的效果是什么，怎么配照片",
        "手牌每留一张K就乘1.5倍率的是哪张小丑",
        "复制右边小丑牌能力的稀有牌",
        "大香蕉怎么解锁，会自毁吗",
        "脑暴和蓝图怎么配合",
    ]
    doc_embs = model.encode([d["text"] for d in kb_docs], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode(demo_qs, normalize_embeddings=True, show_progress_bar=False)
    scores = np.matmul(q_embs, doc_embs.T)
    print(f"\n=== [{label}] Chinese Slang Spot Check ===")
    for i, q in enumerate(demo_qs):
        top3 = np.argsort(-scores[i])[:3]
        hits = [f"{kb_docs[j]['zh_name']}({kb_docs[j]['title']})={scores[i, j]:.3f}" for j in top3]
        print(f"  Q: {q}\n     -> {' | '.join(hits)}")


def main(
    data_dir: str = "./data",
    output_dir: str = "./output/balatro-bge-m3",
    base_model: str = "BAAI/bge-m3",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
) -> None:
    dpath = Path(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    kb_docs = load_jsonl(dpath / "balatro_kb.jsonl")
    train_rows = load_jsonl(dpath / "train_pairs.jsonl")
    eval_rows = load_jsonl(dpath / "eval_pairs.jsonl")
    print(f"Loaded KB={len(kb_docs)}, Train={len(train_rows)}, Eval={len(eval_rows)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = 512

    before_metrics = evaluate_retrieval(model, kb_docs, eval_rows, label="BEFORE Fine-tuning")
    run_demo_queries(model, kb_docs, label="BEFORE")

    train_ds = Dataset.from_dict(
        {
            "anchor": [r["query"] for r in train_rows],
            "positive": [r["positive"] for r in train_rows],
        }
    )
    loss = MultipleNegativesRankingLoss(model=model)

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    # Auto-tune batch size for richer in-batch negatives on L4/A100 (>=22GB VRAM)
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 22 and batch_size == 16:
            batch_size = 32
            grad_accum = 1
        else:
            grad_accum = 2
        print(f"GPU VRAM: {vram_gb:.1f} GB -> batch_size={batch_size}, grad_accum={grad_accum}, bf16={use_bf16}")
    else:
        grad_accum = 2

    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_ratio=0.1,
        bf16=use_bf16,
        fp16=(device == "cuda" and not use_bf16),
        gradient_checkpointing=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )

    t0 = time.monotonic()
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss)
    trainer.train()
    elapsed = time.monotonic() - t0
    print(f"\nTraining finished in {elapsed:.1f}s!")

    final_dir = out / "model"
    model.save_pretrained(str(final_dir))

    after_metrics = evaluate_retrieval(model, kb_docs, eval_rows, label="AFTER Fine-tuning")
    run_demo_queries(model, kb_docs, label="AFTER")

    report = {
        "base_model": base_model,
        "epochs": epochs,
        "train_seconds": round(elapsed, 1),
        "before": before_metrics,
        "after": after_metrics,
    }
    (out / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved model ->", final_dir)
    print("Saved eval report ->", out / "eval_report.json")


if __name__ == "__main__":
    main()
