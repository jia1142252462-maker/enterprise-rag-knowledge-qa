from __future__ import annotations

from typing import Protocol

import httpx

from app.retrieval import hash_embedding


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class DemoEmbedder:
    name = "local-hash-384（演示）"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [hash_embedding(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return hash_embedding(text)


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, timeout: float = 90.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"{model} · Ollama"
        self.timeout = timeout

    def _request(self, inputs: list[str]) -> list[list[float]]:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": inputs, "truncate": True},
            )
            response.raise_for_status()
            payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise RuntimeError("Ollama embed 返回格式不正确")
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        output: list[list[float]] = []
        for start in range(0, len(texts), 16):
            output.extend(self._request(texts[start : start + 16]))
        return output

    def embed_query(self, text: str) -> list[float]:
        return self._request([text])[0]

