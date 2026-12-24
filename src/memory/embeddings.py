"""Embedding providers for semantic shared memory retrieval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class BaseEmbeddingProvider(ABC):
    """Abstract contract for computing dense text embeddings."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return embedding vectors for a sequence of texts."""

    def embed_text(self, text: str) -> list[float]:
        """Return a single embedding vector."""
        return self.embed_texts([text])[0]


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Sentence-Transformers embedding provider (defaults to all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            import os
            from sentence_transformers import SentenceTransformer

            try:
                # Prefer local cache first to avoid unauthenticated HF Hub network checks/warnings
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                from src.core.config import get_settings

                token = os.getenv("HF_TOKEN") or get_settings().hf_token or None
                self._model = SentenceTransformer(self.model_name, token=token)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]
