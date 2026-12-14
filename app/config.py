"""全局配置：从 .env 读取，供所有模块共用。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    chroma_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "chroma")
    raw_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "raw")

    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "qwen3:4b"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "bge-m3"))

    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "80")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    enable_router: bool = field(default_factory=lambda: _bool("ENABLE_ROUTER", True))
    enable_keyword_retrieval: bool = field(default_factory=lambda: _bool("ENABLE_KEYWORD_RETRIEVAL", True))
    temperature: float = field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.2")))
    max_context_chars: int = field(default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHARS", "6000")))


settings = Settings()

# 知识库 = data/raw 下的子目录名
KNOWLEDGE_BASES: dict[str, str] = {
    "laws": "法律法规（治安管理处罚法、刑事诉讼法等条文）",
    "cases": "案例文书（案情摘要、裁判要旨）",
    "qa": "常见问题解答（业务问答、操作规范）",
}
