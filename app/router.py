"""路由层：判断一个问题该去哪个（或哪几个）知识库检索。

两种策略，可在配置里切换，也是论文/报告里的对比实验点：
1. rule    —— 关键词规则，零成本、可解释，但覆盖有限
2. llm     —— 让小模型做分类，泛化好，但多一次推理开销
两者失败都会兜底为"全库检索"。
"""
from __future__ import annotations

import json
import re

from .config import KNOWLEDGE_BASES, settings
from .llm import disable_thinking, get_chat_model

# 规则路由的关键词表：后续加知识库只需在这里补一行
RULE_KEYWORDS: dict[str, list[str]] = {
    "laws": [
        "法", "条", "款", "处罚", "拘留", "罚款", "刑", "条例", "第几条",
        # 程序类关键词：这类问题常被"多久/怎么"误吸到 qa
        "传唤", "询问", "受案", "立案", "调解", "扣押", "期限", "办案", "证据", "听证",
    ],
    "cases": ["案", "判决", "裁定", "判例", "情节", "量刑", "某某"],
    "qa": ["怎么", "如何", "流程", "办理", "材料", "能不能", "是否", "多久", "多长时间", "区别", "条件", "适用"],
}

_ROUTER_PROMPT = """你是一个检索路由器。判断用户问题应该查询哪些知识库。

可选知识库：
{kb_desc}

判断原则：
- 问"怎么处罚、处多少" → laws
- 问"类似案件怎么判、情节认定" → cases
- 问"多久、能不能、需要什么材料、两者区别、适用条件" → qa
- 拿不准时宁可多选，不要漏选

示例：
问：结伙殴打他人怎么处罚？ → ["laws", "cases"]
问：被打了多久内可以报案？ → ["qa"]
问：轻微伤和轻伤有什么区别？ → ["qa", "laws"]

只返回 JSON 数组，不要任何解释。

用户问题：{query}
"""


def route_by_rule(query: str, candidates: list[str] | None = None) -> list[str]:
    """关键词规则路由。只在非空知识库里打分，避免把问题路由到空库。"""
    candidates = candidates or list(KNOWLEDGE_BASES)
    scores: dict[str, int] = {}
    for kb in candidates:
        words = RULE_KEYWORDS.get(kb, [])
        scores[kb] = sum(1 for w in words if w in query)
    hit = [kb for kb, s in scores.items() if s > 0]
    if len(hit) == len(candidates) or not hit:
        return candidates
    return hit


def route_by_llm(query: str, candidates: list[str] | None = None) -> list[str]:
    candidates = candidates or list(KNOWLEDGE_BASES)
    kb_desc = "\n".join(f"- {kb}: {KNOWLEDGE_BASES[kb]}" for kb in candidates)
    prompt = _ROUTER_PROMPT.format(kb_desc=kb_desc, query=query)
    out = get_chat_model(temperature=0.0).invoke(disable_thinking(prompt)).content
    match = re.search(r"\[[^\]]*\]", out)
    if not match:
        return candidates
    try:
        picked = json.loads(match.group(0))
    except json.JSONDecodeError:
        return candidates
    picked = [p for p in picked if p in candidates]
    return picked or candidates


def _non_empty(kbs: list[str]) -> list[str]:
    """只保留有内容的库；全空时返回原列表（由上层给出"无内容"提示）。"""
    from .store import get_collection

    alive: list[str] = []
    for kb in kbs:
        try:
            if get_collection(kb).count() > 0:
                alive.append(kb)
        except Exception:
            continue
    return alive or kbs


def route(query: str, strategy: str = "llm") -> list[str]:
    alive = _non_empty(list(KNOWLEDGE_BASES))
    if not settings.enable_router:
        return alive
    try:
        if strategy == "rule":
            picked = route_by_rule(query, alive)
        else:
            picked = route_by_llm(query, alive)
    except Exception:
        # 路由是"锦上添花"，任何异常都退回全部非空库，保证主流程可用
        return alive
    return [kb for kb in picked if kb in alive] or alive
