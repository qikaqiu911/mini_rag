"""编排层：把路由 -> 检索 -> 拼上下文 -> 生成串成一条完整链路。

对外只暴露 answer()，API 和 CLI 都调它。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .config import KNOWLEDGE_BASES, settings
from .llm import disable_thinking, get_chat_model
from .retriever import retrieve_multi
from .router import route

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。请严格依据【参考资料】回答，遵守：
1. 只用资料中的内容作答，资料没写到的内容明确回答"资料中未提及"，不要编造
2. 回答里用 [编号] 标注依据来源，例如"处五日以上十日以下拘留 [2]"
3. 如果资料之间互相矛盾，指出矛盾点并分别引用
4. 用简洁的中文作答，先给结论再给依据
"""


@dataclass
class RAGResult:
    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    routed_kbs: list[str] = field(default_factory=list)
    latency_ms: int = 0


def build_context(hits: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "unknown")
        kb = meta.get("hit_kb", meta.get("kb", ""))
        text = hit["text"]
        block = f"[{i}] 来源：{source}（知识库：{kb}）\n{text}"
        if used + len(block) > settings.max_context_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def answer(
    question: str,
    kbs: list[str] | None = None,
    router_strategy: str = "llm",
    top_k: int | None = None,
    use_keyword: bool | None = None,
    use_rerank: bool | None = None,
) -> RAGResult:
    started = time.perf_counter()

    targets = kbs or route(question, strategy=router_strategy)

    hits: list[dict[str, Any]] = []
    if targets:
        hits = retrieve_multi(targets, question, top_k=top_k, use_keyword=use_keyword, rerank=use_rerank)

    if not hits:
        return RAGResult(
            question=question,
            answer="当前知识库中没有检索到相关内容。",
            sources=[],
            routed_kbs=targets,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    context = build_context(hits)
    user_prompt = f"【参考资料】\n{context}\n\n【问题】\n{question}"
    messages = [
        ("system", disable_thinking(SYSTEM_PROMPT)),
        ("human", user_prompt),
    ]
    reply = get_chat_model().invoke(messages).content

    sources = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.get("metadata", {})
        sources.append(
            {
                "index": i,
                "kb": meta.get("hit_kb", meta.get("kb", "")),
                "source": meta.get("source", ""),
                "score": hit.get("rrf_score", 0.0),
                "rerank_score": hit.get("rerank_score"),
                "snippet": hit["text"][:120],
            }
        )

    return RAGResult(
        question=question,
        answer=reply.strip(),
        sources=sources,
        routed_kbs=targets,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


def kb_summary() -> dict[str, str]:
    return KNOWLEDGE_BASES
