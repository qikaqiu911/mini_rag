"""向量库层：每个知识库一个 Chroma collection，互不干扰。

collection 命名规则 kb_{name}，例如 kb_laws / kb_cases / kb_qa。
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import KNOWLEDGE_BASES, settings
from .llm import get_embedder

# 全库文档缓存：kb -> (块数, 文档列表)；块数变化时自动失效
_DOC_CACHE: dict[str, tuple[int, list[dict[str, Any]]]] = {}


@lru_cache(maxsize=1)
def get_client() -> chromadb.ClientAPI:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def collection_name(kb: str) -> str:
    if kb not in KNOWLEDGE_BASES:
        raise ValueError(f"未知知识库: {kb}，可选: {list(KNOWLEDGE_BASES)}")
    return f"kb_{kb}"


def get_collection(kb: str):
    return get_client().get_or_create_collection(
        name=collection_name(kb),
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embedder().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return get_embedder().embed_query(text)


def add_documents(
    kb: str,
    ids: list[str],
    texts: list[str],
    metadatas: list[dict[str, Any]],
) -> None:
    collection = get_collection(kb)
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embed_texts(texts),
    )


def query(kb: str, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
    collection = get_collection(kb)
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict[str, Any]] = []
    for i, (doc, meta, dist) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ):
        hits.append(
            {
                "id": result["ids"][0][i],
                "text": doc,
                "metadata": meta or {},
                "score": 1.0 - float(dist),  # cosine 距离转相似度
            }
        )
    return hits


def all_documents(kb: str) -> list[dict[str, Any]]:
    """取出库内全部块，供 BM25 全库打分。

    以 (kb, count) 做缓存，新增/重建索引后自动失效。
    """
    collection = get_collection(kb)
    count = collection.count()
    if count == 0:
        return []
    cached = _DOC_CACHE.get(kb)
    if cached and cached[0] == count:
        return cached[1]
    data = collection.get(include=["documents", "metadatas"])
    docs = [
        {"id": i, "text": t, "metadata": m or {}}
        for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
    ]
    _DOC_CACHE[kb] = (count, docs)
    return docs



def collection_stats() -> dict[str, int]:
    stats: dict[str, int] = {}
    for kb in KNOWLEDGE_BASES:
        stats[kb] = get_collection(kb).count()
    return stats
