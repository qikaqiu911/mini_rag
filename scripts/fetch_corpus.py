"""语料抓取：从政府/官方公开页面抓取法规全文，清洗成 Markdown 存入 data/raw。

用法：
    python -m scripts.fetch_corpus              # 抓取全部
    python -m scripts.fetch_corpus 治安管理处罚法  # 只抓名字包含关键字的

设计要点：
- 只抓公开发布的法规正文（法律法规本身不受著作权保护）
- 每个文件头部写入来源 URL、抓取日期、版本说明，便于核对时效性
- 解析策略：去掉 script/style/nav/footer，取 <p> 最多的容器，逐段输出
"""
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# kb: 落到哪个知识库目录；name: 文件名；url: 来源；version: 版本说明
SOURCES: list[dict[str, str]] = [
    {
        "kb": "laws",
        "name": "治安管理处罚法-2026",
        "url": "https://gaj.ankang.gov.cn/Content-2884050.html",
        "version": "2025年6月27日修订，2026年1月1日施行",
    },
    {
        "kb": "laws",
        "name": "公安机关办理行政案件程序规定-2020",
        "url": "http://jy.cbs.gov.cn/ztzl/xzfxxgs/xzzfbm/gaj/sqgk4/202012/t20201215_651012.html",
        "version": "公安部令第160号修正（2020年8月6日）",
    },
    {
        "kb": "laws",
        "name": "刑法-2023",
        "url": "https://gat.sc.gov.cn/scgat/c108968/2024/10/15/6914533aa6954b4f9c780a340c418735.shtml",
        "version": "刑法修正案（十二）2023年12月29日通过，2024年3月1日施行",
    },
    {
        "kb": "laws",
        "name": "反电信网络诈骗法-2022",
        "url": "https://www.miit.gov.cn/jgsj/zfs/fl/art/2022/art_d30139b442a141f48f05775d8c0b3cee.html",
        "version": "2022年9月2日通过，2022年12月1日施行",
    },
    {
        "kb": "laws",
        "name": "民法典-侵权责任编",
        "url": "https://www.xjpcsc.gov.cn/article/d806d73be342451493e6eaabb6162ce8",
        "version": "民法典第七编，2021年1月1日施行",
    },
    {
        "kb": "laws",
        "name": "道路交通安全法-节选",
        "url": "http://www.gslz.gov.cn/zfxxgk/gzzfxxgk_6197/pcz_6199/ggflfw_6743/202512/t20251231_1494357.html",
        "version": "2021年4月29日第三次修正（节选：法律责任等章节）",
    },
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def extract_main_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "form", "iframe"]):
        tag.decompose()

    # 选 <p> 最多的容器作为正文区域
    best = None
    best_score = 0
    for candidate in soup.find_all(["div", "article", "section", "td"]):
        score = len(candidate.find_all("p")) + len(candidate.find_all(string=re.compile("第.{1,6}条")))
        if score > best_score:
            best, best_score = candidate, score
    container = best or soup.body or soup

    lines: list[str] = []
    for node in container.find_all(["p", "h1", "h2", "h3", "h4", "li", "td"], recursive=True):
        text = node.get_text(" ", strip=True)
        if not text or len(text) < 2:
            continue
        if text in lines:
            continue
        lines.append(text)
    return "\n\n".join(lines)


def fetch_one(item: dict[str, str]) -> tuple[Path, int]:
    resp = requests.get(item["url"], headers=HEADERS, timeout=30)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    body = extract_main_text(resp.text)

    out_dir = RAW_DIR / item["kb"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{item['name']}.md"

    header = (
        f"# {item['name']}\n\n"
        f"> 来源：{item['url']}\n"
        f"> 版本：{item['version']}\n"
        f"> 抓取日期：{dt.date.today().isoformat()}\n\n---\n\n"
    )
    out_path.write_text(header + body, encoding="utf-8")
    return out_path, len(body)


def main() -> None:
    keyword = sys.argv[1] if len(sys.argv) > 1 else ""
    targets = [s for s in SOURCES if keyword in s["name"] or not keyword]
    if not targets:
        print(f"没有匹配 '{keyword}' 的源")
        return

    for item in targets:
        try:
            path, size = fetch_one(item)
            print(f"OK  {path.relative_to(BASE_DIR)}  {size} 字符")
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {item['name']}: {type(exc).__name__} {exc}")


if __name__ == "__main__":
    main()
