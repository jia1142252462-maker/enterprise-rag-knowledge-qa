from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    index: int
    document_id: str
    document_title: str
    filename: str
    chunk_id: str
    chunk_index: int
    section: str | None = None
    page: int | None = None
    score: float
    snippet: str
    source_url: str


class PipelineStage(BaseModel):
    name: str
    label: str
    duration_ms: float
    detail: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    session_id: str
    route: Literal["knowledge", "chat"]
    latency_ms: float
    stages: list[PipelineStage]
    mode: str


class UploadResponse(BaseModel):
    document_id: str
    title: str
    filename: str
    chunks: int
    strategy: str
    message: str


class DocumentSummary(BaseModel):
    id: str
    title: str
    filename: str
    chunks: int
    characters: int
    updated_at: str
    source: str


class HealthResponse(BaseModel):
    status: str
    mode: str
    vector_backend: str
    reranker: str
    llm_model: str
    embedding_model: str
    version: str


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    queries: int
    sessions: int
    avg_latency_ms: float
    mode: str


class MemoryTurn(BaseModel):
    question: str
    answer: str
    citations: list[str] = []


class SessionHistory(BaseModel):
    session_id: str
    turns: list[MemoryTurn]

