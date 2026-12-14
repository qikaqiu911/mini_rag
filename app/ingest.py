"""入库管道：文档加载 -> 切分 -> 向量化 -> 写入 Chroma。

支持 .md / .txt / .pdf，目录结构决定知识库归属：
    data/raw/laws/xxx.md   -> 知识库 laws
    data/raw/cases/*.pdf   -> 知识库 cases
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import KNOWLEDGE_BASES, settings
from .store import add_documents

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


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
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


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
