from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models import (
    AskRequest,
    AskResponse,
    DocumentSummary,
    HealthResponse,
    MemoryTurn,
    SessionHistory,
    StatsResponse,
    UploadResponse,
)
from app.service import ApplicationService

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ApplicationService(get_settings())
    yield


app = FastAPI(
    title="知溯 · 企业智能知识问答 API",
    description="可溯源的企业 RAG 问答后端：混合检索、重排、受约束生成与对话记忆。",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def service(request: Request) -> ApplicationService:
    return request.app.state.service


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health", response_model=HealthResponse, tags=["系统"])
def health(request: Request) -> HealthResponse:
    return service(request).health()


@app.get("/api/stats", response_model=StatsResponse, tags=["系统"])
def stats(request: Request) -> StatsResponse:
    return service(request).stats()


@app.post("/api/ask", response_model=AskResponse, tags=["问答"])
def ask(payload: AskRequest, request: Request) -> AskResponse:
    try:
        return service(request).ask(payload.question, payload.session_id, payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"问答服务暂时不可用：{exc}") from exc


@app.get("/api/documents", response_model=list[DocumentSummary], tags=["知识库"])
def documents(request: Request) -> list[DocumentSummary]:
    return service(request).documents()


@app.post("/api/documents/upload", response_model=UploadResponse, tags=["知识库"])
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="Markdown、TXT、PDF 或 DOCX")],
) -> UploadResponse:
    payload = await file.read()
    try:
        upload = service(request).upload_document(file.filename or "未命名文件.txt", payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"文档入库失败：{exc}") from exc
    return upload


@app.get("/api/documents/{document_id}/source", response_class=PlainTextResponse, tags=["知识库"])
def document_source(
    document_id: str,
    request: Request,
    download: bool = False,
) -> PlainTextResponse:
    app_service = service(request)
    document = app_service.store.get_document(document_id)
    content = app_service.store.source(document_id)
    if not document or content is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    disposition = "attachment" if download else "inline"
    encoded_filename = quote(document["filename"], safe="")
    headers = {
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{encoded_filename}",
    }
    return PlainTextResponse(content, headers=headers)


@app.delete("/api/documents/{document_id}", status_code=204, tags=["知识库"])
def delete_document(document_id: str, request: Request) -> None:
    if not service(request).delete_document(document_id):
        raise HTTPException(status_code=404, detail="文档不存在")


@app.get("/api/sessions/{session_id}", response_model=SessionHistory, tags=["对话"])
def session_history(session_id: str, request: Request) -> SessionHistory:
    turns = service(request).memory.turns(session_id)
    return SessionHistory(
        session_id=session_id,
        turns=[MemoryTurn(**turn) for turn in turns],
    )


@app.delete("/api/sessions/{session_id}", status_code=204, tags=["对话"])
def clear_session(session_id: str, request: Request) -> None:
    service(request).memory.clear(session_id)

