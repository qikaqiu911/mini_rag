"""命令行入库脚本：python -m scripts.build_index [--rebuild]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from app.ingest import ingest_all
from app.store import collection_stats

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="构建知识库索引")
    parser.add_argument("--rebuild", action="store_true", help="清空后重建")
    args = parser.parse_args()

    console.print("[bold]开始入库…[/bold]")
    report = ingest_all(rebuild=args.rebuild)

    table = Table(title="入库结果")
    table.add_column("知识库")
    table.add_column("文件数", justify="right")
    table.add_column("新增/更新块", justify="right")
    table.add_column("覆盖更新", justify="right")
    table.add_column("清理残留", justify="right")
    table.add_column("库内总量", justify="right")
    stats = collection_stats()
    for kb, info in report.items():
        table.add_row(
            kb,
            str(info["files"]),
            str(info["chunks"]),
            str(info.get("updated", 0)),
            str(info.get("removed", 0)),
            str(stats.get(kb, 0)),
        )
    console.print(table)

    if sum(v["chunks"] for v in report.values()) == 0:
        console.print("[yellow]没有写入任何内容，检查 data/raw/<知识库>/ 下是否有文档。[/yellow]")


if __name__ == "__main__":
    main()
