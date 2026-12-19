"""核心纯函数单元测试（不依赖 Ollama / Chroma，可离线跑）。

运行：python -m pytest tests/ -v
"""
from __future__ import annotations

from app.ingest import _chunk_id, split_text
from app.retriever import bm25_scores, rrf_fuse, tokenize


def test_tokenize_chinese_bigram() -> None:
    tokens = tokenize("结伙殴打")
    assert "结伙" in tokens
    assert "伙殴" in tokens
    assert "殴打" in tokens


def test_tokenize_mixed_text() -> None:
    tokens = tokenize("刑法第234条 theft")
    assert "234" in tokens
    assert "theft" in tokens
    # 单字不切（要求连续汉字 2 字以上）
    assert "刑" not in tokens


def test_bm25_ranks_relevant_doc_first() -> None:
    docs = [
        "结伙殴打他人的，处十日以上十五日以下拘留。",
        "扰乱公共场所秩序的，处警告或者二百元以下罚款。",
        "盗窃公私财物的，处五日以上十日以下拘留。",
    ]
    scores = bm25_scores("结伙殴打他人", docs)
    assert scores[0] == max(scores)
    assert scores[0] > 0


def test_bm25_empty_query_returns_zeros() -> None:
    scores = bm25_scores("", ["任意文本"])
    assert scores == [0.0]


def test_rrf_fuse_prefers_doc_in_both_lists() -> None:
    # 文档 1 在两路排名中都靠前 → RRF 分数最高
    fused = rrf_fuse([[0, 1, 2], [2, 0, 1]])
    assert fused[0] > fused[1]
    assert len(fused) == 3


def test_split_text_respects_chunk_size() -> None:
    text = "第一条 " + "内容。" * 400
    chunks = split_text(text)
    assert chunks, "切分结果不应为空"
    assert all(len(c) <= 600 for c in chunks), "单块长度不应显著超过 chunk_size"


def test_chunk_id_is_stable_and_distinct() -> None:
    a = _chunk_id("laws", "法.md", 0, "文本A")
    b = _chunk_id("laws", "法.md", 0, "文本A")
    c = _chunk_id("laws", "法.md", 1, "文本A")
    assert a == b, "同样输入应生成同样 ID（保证重复入库幂等）"
    assert a != c, "不同分块序号应生成不同 ID"


def test_split_keeps_article_number_with_body() -> None:
    text = (
        "标题行\n"
        "第一条 为了测试。\n"
        "第二条 这是第二条正文。\n"
        "第五十一条 殴打他人的，处五日以上十日以下拘留。\n"
        "第五十二条 猥亵他人的，处五日以上十日以下拘留。\n"
    )
    chunks = split_text(text)
    hit = [c for c in chunks if "第五十一条" in c]
    assert hit, "应存在含第五十一条的块"
    assert any("殴打他人的" in c for c in hit), "条号必须和正文在同一块里"


def test_long_article_subchunks_carry_label() -> None:
    body = "第五条 " + "内容。" * 600  # 远超 chunk_size
    text = "第一条 开头。\n第二条 开头。\n第三条 开头。\n" + body + "\n第六条 结尾。"
    chunks = split_text(text)
    parts = [c for c in chunks if "内容。" in c]
    assert len(parts) > 1, "超长条文应被切成多块"
    assert all(c.startswith("第五条") for c in parts), "每个子块都应带条号前缀"


def test_expand_query_maps_colloquial_terms() -> None:
    from app.query_rewrite import expand_query

    assert "醉酒驾驶机动车" in expand_query("醉驾怎么处罚")
    assert "从建筑物中抛掷物品" in expand_query("高空抛物致人损害谁承担责任？")
    assert expand_query("传唤最长多久") == "传唤最长多久", "无口语词时不应改动查询"


def test_rerank_hits_reorders_by_score(monkeypatch) -> None:
    from app import reranker

    hits = [
        {"text": "A", "metadata": {"source": "x"}},
        {"text": "B", "metadata": {"source": "y"}},
    ]
    monkeypatch.setattr(reranker, "score_pairs", lambda pairs: [0.1, 5.0])
    out = reranker.rerank_hits("q", hits, 2)
    assert out[0]["text"] == "B"
    assert out[0]["pre_rerank_rank"] == 2
    assert out[0]["rerank_score"] > 0.9


def test_rerank_falls_back_when_model_fails(monkeypatch) -> None:
    from app import reranker

    hits = [{"text": "A", "metadata": {}}, {"text": "B", "metadata": {}}]

    def boom(pairs):
        raise RuntimeError("model missing")

    monkeypatch.setattr(reranker, "score_pairs", boom)
    out = reranker.rerank_hits("q", hits, 2)
    assert [h["text"] for h in out] == ["A", "B"]
    assert out[0].get("rerank_failed") is True
