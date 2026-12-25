from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.embeddings import Embedder
from app.retrieval import cosine

logger = logging.getLogger(__name__)


class LocalVectorIndex:
    name = "本地内存向量索引"

    def __init__(self, chunks: list[dict[str, Any]], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.vectors: dict[str, list[float]] = {}
        self.sync(chunks)

    def sync(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        embeddings = self.embedder.embed_documents([chunk["text"] for chunk in chunks]) if chunks else []
        self.vectors = {
            chunk["chunk_id"]: vector for chunk, vector in zip(chunks, embeddings, strict=True)
        }

    def add_document(self, document_id: str, chunks: list[dict[str, Any]]) -> None:
        self.chunks = [chunk for chunk in self.chunks if chunk["document_id"] != document_id]
        current_ids = {chunk["chunk_id"] for chunk in self.chunks}
        self.vectors = {
            chunk_id: vector for chunk_id, vector in self.vectors.items() if chunk_id in current_ids
        }
        additions = [chunk for chunk in chunks if chunk["chunk_id"] not in current_ids]
        self.chunks.extend(additions)
        if not additions:
            return
        vectors = self.embedder.embed_documents([chunk["text"] for chunk in additions])
        self.vectors.update(
            {
                chunk["chunk_id"]: vector
                for chunk, vector in zip(additions, vectors, strict=True)
            }
        )

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        query_vector = self.embedder.embed_query(query)
        ranked = sorted(
            (
                (chunk["chunk_id"], cosine(query_vector, vector))
                for chunk in self.chunks
                for vector in [self.vectors[chunk["chunk_id"]]]
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:limit]

    def delete_document(self, document_id: str) -> None:
        self.chunks = [chunk for chunk in self.chunks if chunk["document_id"] != document_id]
        current_ids = {chunk["chunk_id"] for chunk in self.chunks}
        self.vectors = {
            chunk_id: vector for chunk_id, vector in self.vectors.items() if chunk_id in current_ids
        }


class ChromaVectorIndex:
    name = "ChromaDB"

    def __init__(
        self,
        directory: Path,
        chunks: list[dict[str, Any]],
        embedder: Embedder,
        collection_name: str = "zhisu_chunks",
    ) -> None:
        import chromadb

        directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory))
        self.collection_name = collection_name
        self.embedder = embedder
        self.chunks: dict[str, dict[str, Any]] = {}
        try:
            self.collection = self.client.get_or_create_collection(
                self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        self._sync_without_rebuild(chunks)

    def _sync_without_rebuild(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = {chunk["chunk_id"]: chunk for chunk in chunks}
        stored_ids = set(self.collection.get(include=[]).get("ids", []))
        wanted_ids = set(self.chunks)
        stale_ids = list(stored_ids - wanted_ids)
        if stale_ids:
            self.collection.delete(ids=stale_ids)
        additions = [chunk for chunk in chunks if chunk["chunk_id"] not in stored_ids]
        if additions:
            self._add_chunks(additions)

    def _add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        self.collection.add(
            ids=[chunk["chunk_id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            embeddings=self.embedder.embed_documents([chunk["text"] for chunk in chunks]),
            metadatas=[
                {"document_id": chunk["document_id"], "chunk_index": chunk["chunk_index"]}
                for chunk in chunks
            ],
        )

    def add_document(self, document_id: str, chunks: list[dict[str, Any]]) -> None:
        self.collection.delete(where={"document_id": document_id})
        for chunk_id, chunk in list(self.chunks.items()):
            if chunk["document_id"] == document_id:
                self.chunks.pop(chunk_id)
        if not chunks:
            return
        self._add_chunks(chunks)
        self.chunks.update({chunk["chunk_id"]: chunk for chunk in chunks})

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        payload = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(limit, len(self.chunks)),
            include=["distances"],
        )
        ids = payload.get("ids", [[]])[0]
        distances = payload.get("distances", [[]])[0]
        return [(chunk_id, 1.0 - float(distance)) for chunk_id, distance in zip(ids, distances, strict=False)]

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})
        self.chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self.chunks.items()
            if chunk["document_id"] != document_id
        }


def create_vector_index(
    *,
    use_chroma: bool,
    directory: Path,
    chunks: list[dict[str, Any]],
    embedder: Embedder,
) -> LocalVectorIndex | ChromaVectorIndex:
    if use_chroma:
        try:
            return ChromaVectorIndex(directory, chunks, embedder)
        except (ImportError, RuntimeError) as exc:
            logger.warning("ChromaDB 不可用，回退到本地向量索引：%s", exc)
    return LocalVectorIndex(chunks, embedder)

