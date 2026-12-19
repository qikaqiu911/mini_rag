"""检索效果评测：对同一批问题，比较纯向量检索与混合检索的召回表现。

判定标准（可复核，不依赖人工打分）：
    某条问题的"依据"= 标注的 must 关键词所在原文。若 TopK 返回的块中，
    存在「来源文件匹配 + 文本包含 must 关键词」的块，记为命中。

指标：
    Recall@1 / Recall@4  命中问题的比例
    MRR@4                首个命中块的排名倒数均值（衡量排得准不准）
    平均检索耗时

用法：
    python -m scripts.evaluate            # 默认 TopK=4
    python -m scripts.evaluate --topk 6
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from app.retriever import retrieve

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = BASE_DIR / "data" / "eval" / "qa_set.json"
RAW_DIR = BASE_DIR / "data" / "raw"
REPORT_PATH = BASE_DIR / "data" / "eval" / "report.json"

console = Console()


def load_and_validate() -> tuple[list[dict], list[dict]]:
    """载入评测集，剔除 must 关键词在源文件中不存在的条目（防止标签错误）。"""
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    valid, invalid = [], []
    for item in items:
        path = RAW_DIR / "laws" / item["file"]
        if not path.exists():
            invalid.append({**item, "reason": "文件不存在"})
            continue
        if item["must"] not in path.read_text(encoding="utf-8"):
            invalid.append({**item, "reason": f"关键词「{item['must']}」不在原文中"})
            continue
        valid.append(item)
    return valid, invalid


def evaluate(
    config: str,
    items: list[dict],
    top_k: int,
    keyword_weight: float = 1.0,
    rerank: bool = False,
) -> dict:
    hit_at = {1: 0, top_k: 0}
    reciprocal = 0.0
    latencies: list[float] = []
    misses: list[dict] = []

    for item in items:
        started = time.perf_counter()
        hits = retrieve(
            "laws",
            item["q"],
            top_k=top_k,
            use_keyword=(config != "vector"),
            keyword_weight=keyword_weight,
            rerank=rerank,
        )
        latencies.append((time.perf_counter() - started) * 1000)

        rank = None
        for i, hit in enumerate(hits, start=1):
            source = str(hit.get("metadata", {}).get("source", ""))
            if source.endswith(item["file"]) and item["must"] in hit.get("text", ""):
                rank = i
                break

        if rank is not None:
            hit_at[top_k] += 1
            if rank <= 1:
                hit_at[1] += 1
            reciprocal += 1.0 / rank
        else:
            misses.append({"q": item["q"], "expect": item["file"]})

    total = len(items)
    return {
        "config": config,
        "n": total,
        "recall@1": hit_at[1] / total,
        f"recall@{top_k}": hit_at[top_k] / total,
        f"mrr@{top_k}": reciprocal / total,
        "avg_latency_ms": sum(latencies) / total,
        "misses": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--rerank", action="store_true", help="额外评测精排配置（CPU 很慢，约 15 分钟）")
    args = parser.parse_args()

    items, invalid = load_and_validate()
    console.print(f"评测集：有效 {len(items)} 条" + (f"，剔除 {len(invalid)} 条" if invalid else ""))
    if invalid:
        for bad in invalid:
            console.print(f"  [yellow]剔除[/yellow] {bad['q']} —— {bad['reason']}")

    reports = [
        evaluate("vector", items, args.topk),
        evaluate("hybrid", items, args.topk, keyword_weight=0.5),
    ]
    labels = {0: "纯向量", 1: "混合（权重 0.5）"}
    if args.rerank:
        reports.append(evaluate("hybrid", items, args.topk, keyword_weight=0.5, rerank=True))
        labels[2] = "混合（权重 0.5）+ 精排"
    for i, r in enumerate(reports):
        r["label"] = labels[i]

    table = Table(title=f"检索效果对比（TopK={args.topk}）")
    table.add_column("配置")
    table.add_column("Recall@1", justify="right")
    table.add_column(f"Recall@{args.topk}", justify="right")
    table.add_column(f"MRR@{args.topk}", justify="right")
    table.add_column("平均耗时", justify="right")
    for r in reports:
        table.add_row(
            r["label"],
            f"{r['recall@1']:.1%}",
            f"{r[f'recall@{args.topk}']:.1%}",
            f"{r[f'mrr@{args.topk}']:.3f}",
            f"{r['avg_latency_ms']:.0f} ms",
        )
    console.print(table)

    base = reports[0][f"recall@{args.topk}"]
    for r in reports[1:]:
        gain = r[f"recall@{args.topk}"] - base
        console.print(f"  {r['label']} 相对纯向量 Recall@{args.topk}：{gain:+.1%}")

    # 按查询类型分组的对比：语义型 vs 精确条文型
    for qtype, name in (("semantic", "语义型问题"), ("exact", "精确条文查询")):
        subset = [it for it in items if it.get("type", "semantic") == qtype]
        if not subset:
            continue
        sub_table = Table(title=f"{name}（{len(subset)} 条，TopK={args.topk}）")
        sub_table.add_column("配置")
        sub_table.add_column(f"Recall@{args.topk}", justify="right")
        sub_table.add_column(f"MRR@{args.topk}", justify="right")
        cfg_list = [
            ("纯向量", 1.0, False, False),
            ("混合（权重 0.5）", 0.5, True, False),
        ]
        if args.rerank:
            cfg_list.append(("混合（权重 0.5）+ 精排", 0.5, True, True))
        for label, weight, use_kw, rr in cfg_list:
            sub = evaluate("hybrid" if use_kw else "vector", subset, args.topk, keyword_weight=weight, rerank=rr)
            sub_table.add_row(
                label,
                f"{sub[f'recall@{args.topk}']:.1%}",
                f"{sub[f'mrr@{args.topk}']:.3f}",
            )
        console.print(sub_table)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"topk": args.topk, "valid": len(items), "reports": reports}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(f"报告已写入 {REPORT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
