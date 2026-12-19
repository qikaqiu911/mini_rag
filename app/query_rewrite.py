"""查询改写：口语/俗称 → 法规用词（轻量同义扩展）。

背景（实测）：
    - "醉驾怎么处罚" 检索不到《道交法》第九十一条：条文用的是"醉酒驾驶机动车"
    - "高空抛物致人损害" 检索不到《民法典》第一千二百五十四条：条文用的是"从建筑物中抛掷物品"
    两种查询在 BM25 和向量上都对不上字面/语义，加入标准法言法语后两者都进 Top1。

策略：命中口语词时，把对应法规用词追加到查询串末尾（不删原词，保留原意）。
      这是零成本的确定性规则；后续可升级为 LLM query rewriting。
"""
from __future__ import annotations

# 口语/俗称 → 法规用词（按需增量维护）
DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "醉驾": ["醉酒驾驶机动车"],
    "酒驾": ["饮酒后驾驶机动车"],
    "高空抛物": ["从建筑物中抛掷物品", "坠落物"],
    "飙车": ["危险驾驶"],
    "扒窃": ["盗窃"],
    "碰瓷": ["诈骗", "敲诈勒索"],
    "套路贷": ["诈骗"],
    "无证驾驶": ["未取得机动车驾驶证驾驶机动车"],
    "嫖娼": ["卖淫、嫖娼"],
    "吸毒": ["吸食、注射毒品"],
}


def expand_query(query: str) -> str:
    """按领域词表扩展查询：原查询 + 追加的法规用词。"""
    extra: list[str] = []
    for alias, terms in DOMAIN_SYNONYMS.items():
        if alias in query:
            extra.extend(t for t in terms if t not in query)
    if not extra:
        return query
    return f"{query} {' '.join(extra)}"
