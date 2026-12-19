"""Rerank 层：Cross-Encoder 二阶段精排。

为什么需要：
    召回（bge-m3 双塔 + BM25）是"分别编码再比相似度"，对近似条文区分力弱：
    问"高空抛物"时民法典 1254（抛掷物品）与 1240/1241（高度危险物）字面都像，
    正确块在融合排名里只排到第 8，Top4 直接被挤出。Cross-Encoder 把问题和
    候选拼在一起逐字比较，实测 1254 得分 2.97 高于 1241 的 2.89。

后端：
    onnx（主）：bge-reranker-v2-m3 int8 ONNX，onnxruntime 推理，不引入 torch。
              本地模型目录由 RERANK_ONNX_DIR 指定（默认 ../models/bge-reranker-v2-m3-onnx）
    torch（备选）：sentence-transformers CrossEncoder（需要安装 torch + sentence-transformers）
运行位置：CPU。8GB 显存已被 qwen2.5:7b(4.8G)+bge-m3(0.7G) 占用，精排上 GPU 会互相驱逐。
降级：模型/依赖不可用时返回原顺序并标记 rerank_failed，不阻塞主流程。
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import settings


@lru_cache(maxsize=1)
def _load_onnx():
    import onnxruntime as ort
    from transformers import AutoTokenizer

    model_dir = Path(settings.rerank_onnx_dir)
    model_file = model_dir / "onnx" / "model_int8.onnx"
    if not model_file.exists():
        raise FileNotFoundError(f"ONNX 重排模型不存在: {model_file}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(16, os.cpu_count() or 8)
    session = ort.InferenceSession(
        str(model_file), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def _score_onnx(pairs: list[tuple[str, str]]) -> list[float]:
    tokenizer, session = _load_onnx()
    enc = tokenizer(
        [q for q, _ in pairs],
        [p for _, p in pairs],
        padding=True,
        truncation=True,
        max_length=settings.rerank_max_length,
        return_tensors="np",
    )
    feed = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    logits = session.run(None, feed)[0][:, 0]
    return [float(x) for x in logits]


@lru_cache(maxsize=1)
def _load_cross_encoder():
    from sentence_transformers import CrossEncoder

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return CrossEncoder(settings.rerank_model, device="cpu", max_length=settings.rerank_max_length)


def _score_torch(pairs: list[tuple[str, str]]) -> list[float]:
    model = _load_cross_encoder()
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
    return [float(s) for s in scores]


def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
    """给 (query, passage) 对打分（原始 logits，越大越相关）。

    候选块只取前 rerank_max_chars 个字符参与打分：条文首句已含结论（"处十日以上…"），
    而 CPU 上 12 条 × 完整段落太慢（约 7 秒 → 截断后约 5 秒）。
    """
    limit = settings.rerank_max_chars
    trimmed = [(q, p[:limit]) for q, p in pairs]
    if settings.rerank_backend == "torch":
        return _score_torch(trimmed)
    return _score_onnx(trimmed)


def rerank_hits(query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """对候选块精排后取 top_k。异常时降级为原顺序。"""
    if not hits:
        return []
    try:
        logits = score_pairs([(query, hit["text"]) for hit in hits])
    except Exception:
        fallback: list[dict[str, Any]] = []
        for hit in hits[:top_k]:
            item = dict(hit)
            item["rerank_score"] = None
            item["rerank_failed"] = True
            fallback.append(item)
        return fallback

    # sigmoid 成 0~1 的相关性分数，便于展示；排序与 logits 等价
    probs = [1.0 / (1.0 + float(np.exp(-x))) for x in logits]
    order = sorted(range(len(hits)), key=lambda i: logits[i], reverse=True)[:top_k]
    out: list[dict[str, Any]] = []
    for i in order:
        item = dict(hits[i])
        item["rerank_score"] = round(probs[i], 4)
        item["pre_rerank_rank"] = i + 1
        out.append(item)
    return out
