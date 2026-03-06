"""Configuration management for RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    device: str = "cpu"
    normalize: bool = True


@dataclass
class ChunkerConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    separator: str = "\n\n"


@dataclass
class RetrieverConfig:
    top_k: int = 5
    use_hybrid: bool = True
    bm25_weight: float = 0.3
    semantic_weight: float = 0.7


@dataclass
class AppConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    index_dir: str = "data/index"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables."""
        cfg = cls()
        cfg.embedding.model_name = os.getenv("EMBED_MODEL", cfg.embedding.model_name)
        cfg.embedding.device = os.getenv("DEVICE", cfg.embedding.device)
        cfg.retriever.top_k = int(os.getenv("TOP_K", str(cfg.retriever.top_k)))
        cfg.port = int(os.getenv("PORT", str(cfg.port)))
        cfg.debug = os.getenv("DEBUG", "").lower() in ("1", "true")
        return cfg
