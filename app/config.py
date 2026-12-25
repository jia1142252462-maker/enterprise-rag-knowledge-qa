from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    mode: str = "demo"
    data_dir: Path = PROJECT_ROOT / "data" / "runtime"
    knowledge_dir: Path = PROJECT_ROOT / "knowledge_base"
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5:7b"
    ollama_embed_model: str = "bge-m3"
    reranker_backend: str = "heuristic"
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3"
    retrieval_top_k: int = 20
    rerank_top_k: int = 3
    chunk_size: int = 520
    chunk_overlap: int = 80
    memory_turns: int = 6
    max_upload_mb: int = 20
    use_chroma: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(os.getenv("APP_DATA_DIR", "data/runtime"))
        knowledge_dir = Path(os.getenv("APP_KNOWLEDGE_DIR", "knowledge_base"))
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        if not knowledge_dir.is_absolute():
            knowledge_dir = PROJECT_ROOT / knowledge_dir
        mode = os.getenv("APP_MODE", "demo").strip().lower()
        if mode not in {"demo", "ollama"}:
            raise ValueError("APP_MODE 仅支持 demo 或 ollama")

        return cls(
            mode=mode,
            data_dir=data_dir,
            knowledge_dir=knowledge_dir,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_llm_model=os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "bge-m3"),
            reranker_backend=os.getenv("RERANKER_BACKEND", "heuristic").strip().lower(),
            cross_encoder_model=os.getenv(
                "CROSS_ENCODER_MODEL", "BAAI/bge-reranker-v2-m3"
            ),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "20")),
            rerank_top_k=int(os.getenv("RERANK_TOP_K", "3")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "520")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            memory_turns=int(os.getenv("MEMORY_TURNS", "6")),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
            use_chroma=_env_bool("USE_CHROMA", mode == "ollama"),
        )


def get_settings() -> Settings:
    return Settings.from_env()

