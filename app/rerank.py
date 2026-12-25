from __future__ import annotations

import math
from typing import Protocol

from app.retrieval import lexical_overlap, tokenize


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class HeuristicReranker:
    """Offline reranker used by the demo; exact phrase and title signals are added upstream."""

    name = "术语覆盖重排（演示）"

    def score(self, query: str, texts: list[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        scores: list[float] = []
        compact_query = "".join(query.split())
        for text in texts:
            compact_text = "".join(text.split())
            coverage = lexical_overlap(query, text)
            phrase = 0.0
            if len(compact_query) >= 4:
                bigrams = {
                    compact_query[index : index + 2]
                    for index in range(len(compact_query) - 1)
                }
                phrase = sum(1 for gram in bigrams if gram in compact_text) / max(1, len(bigrams))
            precision = len(query_tokens & set(tokenize(text))) / max(1, len(set(tokenize(text))))
            scores.append(0.58 * coverage + 0.30 * phrase + 0.12 * math.sqrt(precision))
        return scores


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.name = f"{model_name} · Cross-Reranker"

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        values = self.model.predict([(query, text) for text in texts])
        return [float(value) for value in values]


def create_reranker(backend: str, model_name: str) -> HeuristicReranker | CrossEncoderReranker:
    if backend == "cross-encoder":
        return CrossEncoderReranker(model_name)
    return HeuristicReranker()

