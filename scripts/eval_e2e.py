"""端到端答案评测：在 47 条评测集上跑完整问答链路，并用 LLM-as-judge 打分。

为什么需要：
    scripts/evaluate.py 只测"检索有没有命中"，回答答得对不对没有数据。
    本脚本补三件事：
      1. 答案正确率（judge 判断结论与参考资料一致且回答了问题）
      2. 有依据率（结论能在检索上下文中找到支撑）
      3. 引用有效率（回答里的 [n] 编号存在、且引用的块确实包含答案依据）

判定方式（可复核）：
    - judge = 本地 qwen2.5:7b，temperature=0，输入 = 问题 + 正确答案原文 + 检索上下文 + 模型回答
    - 输出严格 JSON：correct / grounded / fabricated
    - 参考原文 = data/raw/laws/ 里包含关键词（must）的段落

局限：
    - LLM judge 不是人工标注，建议抽 15 条人工复核一致率（脚本输出对照表）
    - 幻觉判定只覆盖"参考上下文里找不到依据的表述"，语义级幻觉识别有限

用法：
    python -m scripts.eval_e2e                # 跑全量 47 条
    python -m scripts.eval_e2e --limit 5     # 只跑前 5 条（调试）
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests
from rich.console import Console
from rich.table import Table

from app.pipeline import answer as rag_answer
from app.retriever import retrieve_multi

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = BASE_DIR / "data" / "eval" / "qa_set.json"
RAW_DIR = BASE_DIR / "data" / "raw"
REPORT_PATH = BASE_DIR / "data" / "eval" / "e2e_report.json"
OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:7b"

console = Console()
CITE_RE = re.compile(r"\[(\d+)\]")
REFUSAL_HINTS = ("未提及", "没有检索到", "未检索到", "无法回答", "无法给出")

JUDGE_PROMPT = """你是严格的 RAG 答案评测员。根据给定材料判断【模型回答】的质量。

【问题】{question}

【正确答案原文（参考）】
{reference}

【检索上下文（模型实际看到的资料）】
{context}

【模型回答】
{answer}

判断三项并只输出 JSON：
- correct: 回答是否真正回答了问题，且结论与【正确答案原文】一致、无矛盾
- grounded: 回答中的关键结论是否都能在【检索上下文】中找到依据
- fabricated: 回答是否出现【检索上下文】里没有的具体信息（数字、条号、期限、处罚种类等）；措辞性扩写不算编造

JSON 格式：{{"correct": true, "grounded": true, "fabricated": false}}"""


def extract_reference(file_name: str, must: str, question: str = "") -> str:
    """取包含 must 的段落作为正确答案参考。

    must 关键词在原文里可能出现在多部条文（如"情节较轻"首现于第 9 条调解、
    "抢夺"首现于涉枪条款）。这里用问题与候选段的 BM25 相似度选最匹配的一段，
    避免因选错参考段导致 judge 误判。
    """
    text = (RAW_DIR / "laws" / file_name).read_text(encoding="utf-8")
    lines = text.splitlines()
    candidates: list[str] = []
    for i, line in enumerate(lines):
        if must in line:
            candidates.append("\n".join(lines[max(0, i - 1): i + 2]).strip())
    if not candidates:
        return ""
    if len(candidates) == 1 or not question:
        return candidates[0][:800]
    from app.retriever import bm25_scores

    scores = list(bm25_scores(question, candidates))
    # 若候选段带有【罪名/主题】标签且标签命中 must（如【抢夺罪】），加权：
    # 避免命中"第 269 条（引用抢夺罪但罪名是抢劫罪）"这类交叉引用条文
    label_re = re.compile(r"【([^】]+)】")
    for i, c in enumerate(candidates):
        m = label_re.search(c.splitlines()[0] if c else "")
        if m and must in m.group(1):
            scores[i] += 10.0
    best = max(range(len(candidates)), key=lambda i: scores[i])
    return candidates[best][:800]


def judge(question: str, reference: str, context: str, answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question, reference=reference, context=context[:3500], answer=answer
    )
    try:
        resp = requests.post(
            OLLAMA,
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 120},
            },
            timeout=180,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        data = json.loads(content)
        return {
            "correct": bool(data.get("correct")),
            "grounded": bool(data.get("grounded")),
            "fabricated": bool(data.get("fabricated")),
        }
    except Exception as exc:  # noqa: BLE001
        return {"correct": None, "grounded": None, "fabricated": None, "judge_error": str(exc)[:120]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    valid = [it for it in items if extract_reference(it["file"], it["must"], it["q"])]
    if args.limit:
        valid = valid[: args.limit]

    rows = []
    started_all = time.time()
    for idx, item in enumerate(valid, start=1):
        q, file_name, must = item["q"], item["file"], item["must"]
        reference = extract_reference(file_name, must, q)

        t0 = time.perf_counter()
        result = rag_answer(q, kbs=["laws"], router_strategy="rule", top_k=4, use_keyword=True)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        hits = retrieve_multi(["laws"], q, top_k=4, use_keyword=True)
        context = "\n\n".join(h["text"] for h in hits)

        verdict = judge(q, reference, context, result.answer)

        # 引用检查
        cited = [int(n) for n in CITE_RE.findall(result.answer)]
        valid_cites = [n for n in cited if 1 <= n <= len(hits)]
        cite_exact = False
        cite_same_file = False
        for n in valid_cites:
            hit = hits[n - 1]
            src = str(hit.get("metadata", {}).get("source", ""))
            if src.endswith(file_name):
                cite_same_file = True
                if must in hit.get("text", ""):
                    cite_exact = True

        refused = any(w in result.answer for w in REFUSAL_HINTS)

        rows.append(
            {
                "q": q,
                "type": item.get("type", "semantic"),
                "answer": result.answer[:260],
                "latency_ms": latency_ms,
                "has_cite": bool(cited),
                "cite_valid": bool(cited) and len(valid_cites) == len(cited),
                "cite_exact": cite_exact,
                "cite_same_file": cite_same_file,
                "refused": refused,
                **verdict,
            }
        )
        console.print(f"[{idx}/{len(valid)}] {q} -> correct={verdict.get('correct')} {latency_ms}ms")

    n = len(rows)
    judged = [r for r in rows if r["correct"] is not None]

    def pct(c: int, t: int) -> str:
        return f"{c / t:.1%}" if t else "n/a"

    table = Table(title=f"端到端答案评测（n={n}，judge 成功 {len(judged)}）")
    table.add_column("指标")
    table.add_column("数值", justify="right")
    table.add_column("定义")
    table.add_row("答案正确率", pct(sum(1 for r in judged if r["correct"]), len(judged)), "结论与参考原文一致且回答问题")
    table.add_row("有依据率", pct(sum(1 for r in judged if r["grounded"]), len(judged)), "结论能在检索上下文中找到支撑")
    table.add_row("编造率", pct(sum(1 for r in judged if r["fabricated"]), len(judged)), "出现上下文之外的具体信息")
    table.add_row("错误拒答率", pct(sum(1 for r in rows if r["refused"]), n), "本应能答却答'未提及'")
    table.add_row("引用标注率", pct(sum(1 for r in rows if r["has_cite"]), n), "回答中出现 [n] 引用编号")
    table.add_row("引用有效", pct(sum(1 for r in rows if r["cite_valid"]), n), "[n] 编号都在来源列表范围内")
    table.add_row("引用精确", pct(sum(1 for r in rows if r["cite_exact"]), n), "引用的块包含答案所在条文")
    table.add_row("平均耗时", f"{sum(r['latency_ms'] for r in rows) / n:.0f} ms", "端到端（含生成）")
    console.print(table)

    # 失败样例（方便人工复核 / 找 bad case）
    fails = [r for r in rows if r["correct"] is False or r["fabricated"]]
    if fails:
        console.print(f"\n[red]失败样例 {len(fails)} 条：[/red]")
        for r in fails[:12]:
            console.print(f"  - {r['q']}  ({r['answer'][:80]}...)")

    REPORT_PATH.write_text(
        json.dumps(
            {
                "n": n,
                "elapsed_sec": round(time.time() - started_all, 1),
                "summary": {
                    "correct": sum(1 for r in judged if r["correct"]),
                    "grounded": sum(1 for r in judged if r["grounded"]),
                    "fabricated": sum(1 for r in judged if r["fabricated"]),
                    "refused": sum(1 for r in rows if r["refused"]),
                    "cite_exact": sum(1 for r in rows if r["cite_exact"]),
                    "judged": len(judged),
                },
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"\n报告已写入 {REPORT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
