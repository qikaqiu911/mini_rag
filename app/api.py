"""FastAPI 服务层：把 RAG 能力暴露成 HTTP 接口，并提供前端操作界面。

启动：
    uvicorn app.api:app --host 127.0.0.1 --port 8000
界面：
    http://127.0.0.1:8000/
接口文档：
    http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import KNOWLEDGE_BASES, settings
from .pipeline import answer as rag_answer
from .router import route
from .store import collection_stats

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(
    title="Mini-RAG API",
    description="本地大模型 + 多知识库路由检索服务",
    version="0.2.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    kbs: list[str] | None = Field(None, description="指定知识库，不填则自动路由")
    router_strategy: str = Field("llm", description="路由策略：llm=模型分类，rule=关键词规则，none=全库检索")
    top_k: int | None = Field(None, description="召回条数，不填用配置默认值")
    use_keyword: bool | None = Field(None, description="是否启用 BM25 关键词检索（混合检索开关）")
    use_rerank: bool | None = Field(None, description="是否启用 Cross-Encoder 精排")


class AskResponse(BaseModel):
    question: str
    answer: str
    routed_kbs: list[str]
    sources: list[dict]
    latency_ms: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "kbs": len(KNOWLEDGE_BASES)}


@app.get("/stats")
def stats() -> dict:
    return {
        "collections": collection_stats(),
        "knowledge_bases": KNOWLEDGE_BASES,
        "defaults": {
            "chat_model": settings.chat_model,
            "embed_model": settings.embed_model,
            "top_k": settings.top_k,
            "keyword": settings.enable_keyword_retrieval,
            "rerank": settings.enable_rerank,
            "rerank_model": settings.rerank_model,
        },
    }


@app.post("/route")
def route_only(req: AskRequest) -> dict:
    if req.router_strategy == "none":
        return {"question": req.question, "routed_kbs": list(KNOWLEDGE_BASES)}
    return {"question": req.question, "routed_kbs": route(req.question, strategy=req.router_strategy)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if req.router_strategy == "none":
        kbs = req.kbs or list(KNOWLEDGE_BASES)
        strategy = "rule"
    else:
        kbs, strategy = req.kbs, req.router_strategy

    result = rag_answer(
        req.question,
        kbs=kbs,
        router_strategy=strategy,
        top_k=req.top_k,
        use_keyword=req.use_keyword,
        use_rerank=req.use_rerank,
    )
    return AskResponse(
        question=result.question,
        answer=result.answer,
        routed_kbs=result.routed_kbs,
        sources=result.sources,
        latency_ms=result.latency_ms,
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")
