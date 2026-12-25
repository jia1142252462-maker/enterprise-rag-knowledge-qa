from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.chunking import ChunkDraft
from app.retrieval import text_quality_penalty


class KnowledgeStore:
    """JSON metadata store with source files on disk.

    Chunk text and embeddings are indexed separately. Keeping this small index as
    the source of truth makes backup, migration and tests straightforward.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.index_path = data_dir / "index.json"
        self.sources_dir = data_dir / "sources"
        self._lock = threading.RLock()
        self._documents: list[dict[str, Any]] = []
        self._chunks: list[dict[str, Any]] = []
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._documents = payload.get("documents", [])
            self._chunks = payload.get("chunks", [])
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"无法读取知识库索引：{self.index_path}") from exc

    def _save(self) -> None:
        payload = {"version": 1, "documents": self._documents, "chunks": self._chunks}
        temporary = self.index_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.index_path)

    def add_document(
        self,
        *,
        document_id: str,
        title: str,
        filename: str,
        source: str,
        content: str,
        drafts: list[ChunkDraft],
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        document = {
            "id": document_id,
            "title": title,
            "filename": filename,
            "source": source,
            "characters": len(content),
            "chunk_count": len(drafts),
            "strategy": drafts[0].strategy if drafts else "recursive",
            "updated_at": now,
            "source_file": f"{document_id}.md",
        }
        chunks = [
            {
                "chunk_id": draft.chunk_id,
                "document_id": document_id,
                "document_title": title,
                "filename": filename,
                "text": draft.text,
                "chunk_index": draft.chunk_index,
                "section": draft.section,
                "page": draft.page,
                "quality": text_quality_penalty(draft.text),
            }
            for draft in drafts
        ]
        with self._lock:
            self._documents = [doc for doc in self._documents if doc["id"] != document_id]
            self._chunks = [chunk for chunk in self._chunks if chunk["document_id"] != document_id]
            self._documents.append(document)
            self._chunks.extend(chunks)
            (self.sources_dir / document["source_file"]).write_text(content, encoding="utf-8")
            self._save()
        return document

    def find_by_source(self, source: str) -> dict[str, Any] | None:
        with self._lock:
            return next((doc.copy() for doc in self._documents if doc["source"] == source), None)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((doc.copy() for doc in self._documents if doc["id"] == document_id), None)

    def documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [doc.copy() for doc in reversed(self._documents)]

    def chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [chunk.copy() for chunk in self._chunks]

    def source(self, document_id: str) -> str | None:
        document = self.get_document(document_id)
        if not document:
            return None
        path = self.sources_dir / document["source_file"]
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def chunk(self, document_id: str, chunk_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next(
                (
                    chunk.copy()
                    for chunk in self._chunks
                    if chunk["document_id"] == document_id and chunk["chunk_id"] == chunk_id
                ),
                None,
            )

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            document = self.get_document(document_id)
            if not document:
                return False
            self._documents = [doc for doc in self._documents if doc["id"] != document_id]
            self._chunks = [chunk for chunk in self._chunks if chunk["document_id"] != document_id]
            self._save()
            source_path = self.sources_dir / document["source_file"]
            if source_path.exists():
                source_path.unlink()
            return True

    def counts(self) -> tuple[int, int]:
        with self._lock:
            return len(self._documents), len(self._chunks)

