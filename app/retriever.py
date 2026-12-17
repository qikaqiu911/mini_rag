"""检索层：向量检索 + 关键词检索 + RRF 融合。

为什么做混合检索：
- 向量检索擅长语义相近（"拘留"~"限制人身自由"），但对法条编号、专有名词不敏感
- 关键词检索（BM25）正好相反，对"第43条"这类精确串命中率高
- 用 RRF（Reciprocal Rank Fusion）融合两路排名，不需要调权重、不依赖分数尺度
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .config import settings
from .store import all_documents, embed_query, query as vector_query

_TOKEN_RE = re.compile(r"[\u4e00-\u9fa5]{2,}|[A-Za-z0-9]+")
# 条文编号引用（含"之一/之二"后缀），用于条号精确匹配通道
_ARTICLE_REF_RE = re.compile(r"第[一二三四五六七八九十百千零〇]+条(?:之[一二三四五六七八九十]+)?")
ARTICLE_REF_WEIGHT = 2.0


def tokenize(text: str) -> list[str]:
    """极简中文分词：按 2 字以上连续汉字切 + 英文数字串。

    不引入 jieba，减少依赖；对短查询 + 条文语料足够用。
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if re.match(r"[\u4e00-\u9fa5]", piece):
            tokens.extend(piece[i : i + 2] for i in range(max(1, len(piece) - 1)))
        else:
            tokens.append(piece.lower())
    return tokens


def bm25_scores(query_text: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """标准 BM25 打分（文档集很小，直接内存计算）。"""
    q_tokens = tokenize(query_text)
    doc_tokens = [tokenize(d) for d in docs]
    n = len(docs)
    if n == 0 or not q_tokens:
        return [0.0] * n

    avg_len = sum(len(t) for t in doc_tokens) / n
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for token in set(tokens):
            df[token] += 1

    scores: list[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        score = 0.0
        for q in set(q_tokens):
            if q not in tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + k1 * (1 - b + b * len(tokens) / (avg_len or 1))
            score += idf * (tf[q] * (k1 + 1)) / (denom or 1)
        scores.append(score)
    return scores


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（滚动数组 DP，短串场景够用）。"""
    best = 0
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j, ch2 in enumerate(b, start=1):
            if ch == ch2:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[float]:
    """RRF：score(d) = Σ 1/(k + rank_i(d))，把多路排名合成一个分数。"""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return [fused.get(i, 0.0) for i in range(max((max(r) for r in rankings if r), default=-1) + 1)]


def retrieve(
    kb: str,
    query_text: str,
    top_k: int | None = None,
    use_keyword: bool | None = None,
    keyword_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """混合检索：向量召回 + BM25 全库打分，用加权 RRF 融合两路排名。

    keyword_weight：关键词路的 RRF 权重。中文 2-gram 分词下 BM25 噪声较大，
    实测 1.0 会挤掉向量命中的正确块，0.5 左右更稳（见 scripts/evaluate.py）。
    """
    top_k = top_k or settings.top_k
    use_keyword = settings.enable_keyword_retrieval if use_keyword is None else use_keyword

    pool = max(top_k * 6, 30)
    vector_hits = vector_query(kb, embed_query(query_text), pool)
    if not vector_hits:
        return []
    if not use_keyword:
        for hit in vector_hits[:top_k]:
            hit["bm25_score"] = 0.0
            hit["rrf_score"] = round(hit["score"], 6)
        return vector_hits[:top_k]

    all_docs = all_documents(kb)
    if not all_docs:
        return vector_hits[:top_k]

    scores = bm25_scores(query_text, [d["text"] for d in all_docs])
    ranked_idx = sorted(range(len(all_docs)), key=lambda i: scores[i], reverse=True)[:pool]
    bm25_ids = [all_docs[i]["id"] for i in ranked_idx]
    bm25_map = {all_docs[i]["id"]: scores[i] for i in ranked_idx}

    fused: dict[str, float] = {}
    for rank, doc_id in enumerate([h["id"] for h in vector_hits], start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (60 + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + keyword_weight / (60 + rank)

    # 条号精确匹配通道：查询点名"第五十一条"时，BM25 会被法名（治安/管理/处罚）等
    # 泛词带偏，向量又不认条号（问 51 条返回 50 条）。这里把「文本里确实出现该条号」
    # 的块单独作为一路排名融合，并给较高权重。
    refs = _ARTICLE_REF_RE.findall(query_text)
    by_id: dict[str, dict[str, Any]] = {h["id"]: dict(h) for h in vector_hits}
    if refs:
        # 多条法律都有同号条文（第五十一条 存在于治安法/刑法/反诈法…）：
        # 若查询点名了法律名（或足够长的法名片段，如"程序规定"），只在对应文件的块里匹配条号
        hinted: list[dict[str, Any]] = []
        hinted_ids: set[str] = set()
        for d in all_docs:
            src = str(d.get("metadata", {}).get("source", ""))
            stem = src.rsplit("/", 1)[-1].rsplit(".", 1)[0].split("-")[0]
            if not stem:
                continue
            in_hint = stem in query_text or (
                len(stem) > 3 and _lcs_len(stem, query_text) >= 4
            )
            if in_hint and any(ref in d["text"] for ref in refs):
                hinted.append(d)
                hinted_ids.add(d["id"])
        pool_docs = hinted if hinted else [
            d for d in all_docs if any(ref in d["text"] for ref in refs)
        ]
        exact_ids = [d["id"] for d in pool_docs][:pool]
        for rank, doc_id in enumerate(exact_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + ARTICLE_REF_WEIGHT / (60 + rank)
        exact_set = set(exact_ids)
        for d in all_docs:
            if d["id"] in exact_set:
                by_id.setdefault(d["id"], {"id": d["id"], "text": d["text"], "metadata": d["metadata"], "score": 0.0})

    for i in ranked_idx:
        doc = all_docs[i]
        by_id.setdefault(doc["id"], {"id": doc["id"], "text": doc["text"], "metadata": doc["metadata"], "score": 0.0})

    results: list[dict[str, Any]] = []
    for doc_id, rrf in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]:
        hit = by_id[doc_id]
        hit["bm25_score"] = round(bm25_map.get(doc_id, 0.0), 4)
        hit["rrf_score"] = round(rrf, 6)
        results.append(hit)
    return results


def retrieve_multi(
    kbs: list[str],
    query_text: str,
    top_k: int | None = None,
    use_keyword: bool | None = None,
    keyword_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """跨知识库检索：各自检索后再合并排序，保留跨库来源标签。"""
    merged: list[dict[str, Any]] = []
    for kb in kbs:
        for hit in retrieve(kb, query_text, top_k, use_keyword, keyword_weight):
            hit.setdefault("metadata", {})["hit_kb"] = kb
            merged.append(hit)
    merged.sort(key=lambda h: h.get("rrf_score", 0.0), reverse=True)
    return merged[: (top_k or settings.top_k)]
