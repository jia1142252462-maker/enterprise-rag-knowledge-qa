from __future__ import annotations

from typing import Any

from app.rerank import Reranker
from app.retrieval import BM25Index, lexical_overlap, min_max
from app.vectorstores import ChromaVectorIndex, LocalVectorIndex


class HybridRetriever:
    """BM25 + dense candidates followed by a separate reranking stage."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        vector_index: LocalVectorIndex | ChromaVectorIndex,
        reranker: Reranker,
        top_k: int = 20,
        rerank_top_k: int = 3,
    ) -> None:
        self.chunks = chunks
        self.by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        self.vector_index = vector_index
        self.reranker = reranker
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self._build_lexical()

    def _build_lexical(self) -> None:
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.bm25 = BM25Index([chunk["text"] for chunk in self.chunks])

    def refresh(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self._build_lexical()

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        if not self.chunks:
            return []

        lexical_scores = self.bm25.scores(query)
        lexical_normalized = min_max(lexical_scores)
        dense = self.vector_index.search(query, min(len(self.chunks), max(60, self.top_k * 3)))
        dense_scores = dict(dense)

        candidate_ids = {
            chunk_id
            for chunk_id, _ in sorted(
                zip(
                    (chunk["chunk_id"] for chunk in self.chunks),
                    lexical_scores,
                    strict=True,
                ),
                key=lambda item: item[1],
                reverse=True,
            )[: max(60, self.top_k * 3)]
        }
        candidate_ids.update(chunk_id for chunk_id, _ in dense)

        fused: list[dict[str, Any]] = []
        for index, chunk in enumerate(self.chunks):
            chunk_id = chunk["chunk_id"]
            if chunk_id not in candidate_ids:
                continue
            lexical = lexical_normalized[index]
            dense_score = max(0.0, dense_scores.get(chunk_id, 0.0))
            overlap = lexical_overlap(query, chunk["text"])
            title_overlap = lexical_overlap(query, chunk["document_title"])
            quality = float(chunk.get("quality", 1.0))
            score = (0.55 * lexical + 0.35 * dense_score + 0.10 * overlap) * quality
            score += 0.04 * title_overlap
            if score <= 0.01:
                continue
            item = chunk.copy()
            item["retrieval_score"] = round(score, 6)
            fused.append(item)

        fused.sort(key=lambda item: item["retrieval_score"], reverse=True)
        return fused[: self.top_k]

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int | None = None) -> list[dict[str, Any]]:
        if not candidates:
            return []
        rerank_scores = self.reranker.score(query, [candidate["text"] for candidate in candidates])
        normalized = min_max(rerank_scores)
        for candidate, raw_score, normalized_score in zip(
            candidates, rerank_scores, normalized, strict=True
        ):
            title_overlap = lexical_overlap(query, candidate["document_title"])
            section_overlap = lexical_overlap(query, candidate.get("section") or "")
            candidate["rerank_score"] = round(float(raw_score), 6)
            candidate["score"] = round(
                0.55 * float(candidate["retrieval_score"])
                + 0.35 * normalized_score
                + 0.06 * title_overlap
                + 0.04 * section_overlap,
                6,
            )
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates[: (top_k or self.rerank_top_k)]

    def search(self, query: str, top_k: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        candidates = self.retrieve(query)
        final = self.rerank(query, candidates, top_k)
        return candidates, final

