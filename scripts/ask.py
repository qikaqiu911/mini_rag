"""命令行问答：python -m scripts.ask "问题" [--kb laws] [--strategy rule]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from app.pipeline import answer

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="知识库问答")
    parser.add_argument("question", help="你的问题")
    parser.add_argument("--kb", nargs="*", help="指定知识库，可多个")
    parser.add_argument("--strategy", default="llm", choices=["llm", "rule"])
    args = parser.parse_args()

    result = answer(args.question, kbs=args.kb, router_strategy=args.strategy)

    console.print(f"[dim]路由到：{', '.join(result.routed_kbs)}  耗时 {result.latency_ms} ms[/dim]")
    console.print(Panel(result.answer, title="回答", border_style="cyan"))

    if result.sources:
        console.print("[bold]引用来源：[/bold]")
        for s in result.sources:
            console.print(f"  [{s['index']}] {s['source']}  (kb={s['kb']}, score={s['score']:.4f})")


if __name__ == "__main__":
    main()
