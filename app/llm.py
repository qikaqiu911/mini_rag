"""模型层：封装 Ollama 的对话模型与 embedding 模型。

所有上层模块只依赖这里的两个工厂函数，换模型 / 换服务商只改这一个文件。

性能要点：
- keep_alive="1h"：让模型常驻显存，避免 5 分钟空闲后被卸载，下次请求要重新加载（约 10 秒）
- num_ctx 降到 4096：KV cache 减半，prefill 更快；RAG 场景上下文 6K 字符 ≈ 3K token，够用
"""
from __future__ import annotations

from langchain_ollama import ChatOllama, OllamaEmbeddings

from .config import settings

# qwen3 系列默认开启思考模式，RAG 答案生成场景用 /no_think 关掉，
# 避免思维链内容混进最终回答。
_NO_THINK = "/no_think"

# 模型常驻时长：避免反复加载，单机自用场景下收益明显
# （ChatOllama 接受 "1h" 字符串，OllamaEmbeddings 只接受整数秒）
_KEEP_ALIVE = "1h"
_KEEP_ALIVE_SECONDS = 3600


def get_chat_model(temperature: float | None = None) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.chat_model,
        temperature=settings.temperature if temperature is None else temperature,
        num_ctx=4096,
        num_predict=512,
        keep_alive=_KEEP_ALIVE,
    )


def get_embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=settings.ollama_base_url,
        model=settings.embed_model,
        keep_alive=_KEEP_ALIVE_SECONDS,
    )


def disable_thinking(text: str) -> str:
    """给 system prompt 追加 /no_think，关闭 qwen3 的思维链输出。"""
    return f"{text}\n{_NO_THINK}"
