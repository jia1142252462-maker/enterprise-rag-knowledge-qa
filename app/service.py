from __future__ import annotations

import hashlib
import io
import re
import threading
import time
from pathlib import Path
from typing import Any

from app import __version__
from app.chunking import extract_title, split_document
from app.config import Settings
from app.embeddings import DemoEmbedder, OllamaEmbedder
from app.generator import ExtractiveGenerator, OllamaGenerator
from app.memory import ConversationMemory
from app.models import (
    AskResponse,
    DocumentSummary,
    HealthResponse,
    StatsResponse,
    UploadResponse,
)
from app.pipeline import RAGPipeline
from app.rerank import create_reranker
from app.retriever import HybridRetriever
from app.store import KnowledgeStore
from app.vectorstores import ChromaVectorIndex, LocalVectorIndex, create_vector_index

TEXT_EXTENSIONS = {".md", ".markdown", ".txt"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}


def _clean_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name.strip()
    name = re.sub(r"[\x00-\x1f<>:\"|?*]", "_", name)
    if not name or name in {".", ".."}:
        raise ValueError("文件名无效")
    return name[:180]


def _document_id(filename: str) -> str:
    digest = hashlib.sha1(filename.lower().encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def parse_document_bytes(filename: str, payload: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("仅支持 Markdown、TXT、PDF 与 DOCX 文件")
    if not payload:
        raise ValueError("文件内容为空")
    if extension in TEXT_EXTENSIONS:
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                text = payload.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("文本文件必须是 UTF-8 或 GB18030 编码")
    elif extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("解析 PDF 需要安装 requirements-real.txt") from exc
        try:
            reader = PdfReader(io.BytesIO(payload))
            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                pages.append(f"## 第 {page_number} 页\n\n{page.extract_text() or ''}")
            text = "\n\n".join(pages)
        except Exception as exc:
            raise ValueError("PDF 解析失败，请确认文件未损坏或加密") from exc
    else:
        try:
            from docx import Document
        except ImportError as exc:
            raise ValueError("解析 DOCX 需要安装 requirements-real.txt") from exc
        try:
            document = Document(io.BytesIO(payload))
            lines = []
            for paragraph in document.paragraphs:
                text_value = paragraph.text.strip()
                if not text_value:
                    continue
                if paragraph.style and paragraph.style.name.lower().startswith("heading"):
                    lines.append(f"## {text_value}")
                else:
                    lines.append(text_value)
            text = "\n\n".join(lines)
        except Exception as exc:
            raise ValueError("DOCX 解析失败，请确认文件未损坏") from exc
    text = text.replace("\x00", "").strip()
    if not text:
        raise ValueError("文档中没有可提取的文本")
    return text


class ApplicationService:
    def __init__(self, settings: Settings, *, seed: bool = True) -> None:
        self.settings = settings
        self.store = KnowledgeStore(settings.data_dir)
        if settings.mode == "ollama":
            self.embedder = OllamaEmbedder(settings.ollama_base_url, settings.ollama_embed_model)
            self.generator = OllamaGenerator(settings.ollama_base_url, settings.ollama_llm_model)
        else:
            self.embedder = DemoEmbedder()
            self.generator = ExtractiveGenerator()
        self.reranker = create_reranker(settings.reranker_backend, settings.cross_encoder_model)
        self.vector_index: LocalVectorIndex | ChromaVectorIndex = create_vector_index(
            use_chroma=settings.use_chroma,
            directory=settings.data_dir / "chroma",
            chunks=self.store.chunks(),
            embedder=self.embedder,
        )
        self.retriever = HybridRetriever(
            self.store.chunks(),
            self.vector_index,
            self.reranker,
            top_k=settings.retrieval_top_k,
            rerank_top_k=settings.rerank_top_k,
        )
        self.memory = ConversationMemory(settings.memory_turns)
        if seed and settings.knowledge_dir.exists():
            self.seed_knowledge_base()
        self.pipeline = RAGPipeline(self.retriever, self.generator, self.memory)
        self._metrics_lock = threading.Lock()
        self._query_count = 0
        self._latency_total_ms = 0.0

    def seed_knowledge_base(self) -> int:
        loaded = 0
        for path in sorted(self.settings.knowledge_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            source = f"seed:{path.name}"
            if self.store.find_by_source(source):
                continue
            try:
                content = parse_document_bytes(path.name, path.read_bytes())
                self._ingest_content(path.name, content, source=source)
                loaded += 1
            except ValueError:
                continue
        return loaded

    def _ingest_content(
        self,
        filename: str,
        content: str,
        *,
        source: str,
        strategy: str = "recursive",
    ) -> dict[str, Any]:
        document_id = _document_id(filename)
        title = extract_title(content, Path(filename).stem)
        drafts = split_document(
            content,
            document_id,
            title,
            strategy=strategy,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not drafts:
            raise ValueError("文档切分后没有有效文本")
        document = self.store.add_document(
            document_id=document_id,
            title=title,
            filename=filename,
            source=source,
            content=content,
            drafts=drafts,
        )
        document_chunks = [
            chunk for chunk in self.store.chunks() if chunk["document_id"] == document_id
        ]
        self.vector_index.add_document(document_id, document_chunks)
        self.retriever.refresh(self.store.chunks())
        return document

    def upload_document(self, filename: str, payload: bytes) -> UploadResponse:
        safe_name = _clean_filename(filename)
        maximum = self.settings.max_upload_mb * 1024 * 1024
        if len(payload) > maximum:
            raise ValueError(f"文件不能超过 {self.settings.max_upload_mb} MB")
        content = parse_document_bytes(safe_name, payload)
        document = self._ingest_content(
            safe_name,
            content,
            source=f"upload:{safe_name}",
            strategy="recursive",
        )
        return UploadResponse(
            document_id=document["id"],
            title=document["title"],
            filename=document["filename"],
            chunks=document["chunk_count"],
            strategy=document["strategy"],
            message="文档已解析、切分并更新到检索索引",
        )

    def documents(self) -> list[DocumentSummary]:
        return [
            DocumentSummary(
                id=document["id"],
                title=document["title"],
                filename=document["filename"],
                chunks=document["chunk_count"],
                characters=document["characters"],
                updated_at=document["updated_at"],
                source=document["source"],
            )
            for document in self.store.documents()
        ]

    def delete_document(self, document_id: str) -> bool:
        if not self.store.get_document(document_id):
            return False
        self.vector_index.delete_document(document_id)
        deleted = self.store.delete_document(document_id)
        self.retriever.refresh(self.store.chunks())
        return deleted

    def ask(self, question: str, session_id: str, top_k: int | None) -> AskResponse:
        started = time.perf_counter()
        state = self.pipeline.invoke(question, session_id, top_k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        citations = state.get("citations", [])
        self.memory.append(
            session_id,
            question,
            state["answer"],
            [citation["document_id"] for citation in citations],
        )
        with self._metrics_lock:
            self._query_count += 1
            self._latency_total_ms += latency_ms
        return AskResponse(
            answer=state["answer"],
            citations=citations,
            session_id=session_id,
            route=state["route"],
            latency_ms=latency_ms,
            stages=state.get("stages", []),
            mode=self.settings.mode,
        )

    def stats(self) -> StatsResponse:
        document_count, chunk_count = self.store.counts()
        with self._metrics_lock:
            average = self._latency_total_ms / self._query_count if self._query_count else 0.0
            query_count = self._query_count
        return StatsResponse(
            documents=document_count,
            chunks=chunk_count,
            queries=query_count,
            sessions=self.memory.session_count(),
            avg_latency_ms=round(average, 2),
            mode=self.settings.mode,
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            mode=self.settings.mode,
            vector_backend=self.vector_index.name,
            reranker=self.reranker.name,
            llm_model=self.generator.name,
            embedding_model=self.embedder.name,
            version=__version__,
        )

