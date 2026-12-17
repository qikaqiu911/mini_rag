"""入库管道：文档加载 -> 切分 -> 向量化 -> 写入 Chroma。

支持 .md / .txt / .pdf，目录结构决定知识库归属：
    data/raw/laws/xxx.md   -> 知识库 laws
    data/raw/cases/*.pdf   -> 知识库 cases
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import KNOWLEDGE_BASES, settings
from .store import add_documents

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

# 条文起始行：第X条（可带"之一/之二"后缀），后跟空白或【标题】
_ARTICLE_RE = re.compile(r"^第[一二三四五六七八九十百千零〇]+条(?:之[一二三四五六七八九十]+)?(?=[\s\u3000【]|$)")


def _recursive_split(text: str, size: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def iter_raw_files(kb: str) -> list[Path]:
    kb_dir = settings.raw_dir / kb
    if not kb_dir.exists():
        return []
    return sorted(
        p for p in kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def split_text(text: str) -> list[str]:
    """切块策略：按「第 X 条」结构切分，保持条文编号与正文在同一块。

    为什么改：
      固定字数切块会把"第五十一条"和它的正文切到两个块里，问"第五十一条是什么"
      时召回的块只有条号、没有内容，模型只能答"未提及"（端到端评测实测 3 条拒答）。
    规则：
      1. 以条文起始行为边界，每条为一个块（保留条号行）
      2. 超长条文（> chunk_size）按长度再切，但每段都加上条号前缀，保证检索可回溯
      3. 首个条文之前的标题/目录等前置文字单独成块
      4. 识别不到条文结构的文档（普通文章）回退到递归字符切分
    """
    size = settings.chunk_size
    lines = text.splitlines()
    marks = [i for i, line in enumerate(lines) if _ARTICLE_RE.match(line.strip())]
    if len(marks) < 3:
        return _recursive_split(text, size)

    chunks: list[str] = []
    # 首个条文之前的标题/来源说明不入库：它与"治安/管理/处罚"等泛词字面高度重合，
    # 会污染 BM25 排名（实测会让"第五十一条是什么"排到文件头块上）。来源信息在文件元数据里。
    # preamble = "\n".join(lines[: marks[0]]).strip()  # 不再作为块

    bounds = list(zip(marks, marks[1:] + [len(lines)]))
    for start, end in bounds:
        body = "\n".join(lines[start:end]).strip()
        if not body:
            continue
        if len(body) <= size:
            chunks.append(body)
            continue
        heading = lines[start].strip()
        label = heading.split("　")[0].split("【")[0].strip()
        for part in _recursive_split(body, size):
            if not part.startswith(label):
                part = f"{label}\n{part}"
            chunks.append(part)
    return chunks


def _chunk_id(kb: str, source: str, index: int, text: str) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"{kb}:{source}:{index}:{digest}"


def ingest_kb(kb: str, rebuild: bool = False) -> dict[str, int]:
    """把一个知识库目录下的全部文档写入向量库，返回统计信息。"""
    from .store import collection_name, get_client, get_collection

    if kb not in KNOWLEDGE_BASES:
        raise ValueError(f"未知知识库: {kb}")

    if rebuild:
        try:
            get_client().delete_collection(collection_name(kb))
        except Exception:
            pass  # collection 不存在时忽略

    files = iter_raw_files(kb)
    total_chunks = 0
    updated: list[str] = []
    for path in files:
        text = read_file(path)
        if not text.strip():
            continue
        chunks = split_text(text)
        if not chunks:
            continue
        rel = path.relative_to(settings.raw_dir).as_posix()

        # 文件级增量更新：先删掉该文件的旧块，再写新块
        # 这样新增文件不影响已有内容，改写文件也不会产生重复块
        collection = get_collection(kb)
        existing = collection.get(where={"source": rel}, limit=1)
        if existing.get("ids"):
            collection.delete(where={"source": rel})
            updated.append(rel)

        ids = [_chunk_id(kb, rel, i, c) for i, c in enumerate(chunks)]
        metadatas = [
            {"kb": kb, "source": rel, "file_name": path.name, "chunk_index": i}
            for i in range(len(chunks))
        ]
        # 分批写入，避免一次性向量化过多文本把显存打爆
        batch = 32
        for start in range(0, len(chunks), batch):
            end = start + batch
            add_documents(kb, ids[start:end], chunks[start:end], metadatas[start:end])
        total_chunks += len(chunks)

    # 清理：删掉磁盘上已不存在的文件在库里留下的旧块
    collection = get_collection(kb)
    current = {p.relative_to(settings.raw_dir).as_posix() for p in files}
    stale: set[str] = set()
    existing_all = collection.get(include=["metadatas"])
    for meta in existing_all.get("metadatas") or []:
        src = (meta or {}).get("source")
        if src and src not in current:
            stale.add(src)
    for src in stale:
        collection.delete(where={"source": src})

    return {
        "files": len(files),
        "chunks": total_chunks,
        "updated": len(updated),
        "removed": len(stale),
    }


def ingest_all(rebuild: bool = False) -> dict[str, dict[str, int]]:
    return {kb: ingest_kb(kb, rebuild=rebuild) for kb in KNOWLEDGE_BASES}
