"""Sentence-transformer embeddings (all-MiniLM-L6-v2 by default)."""
from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger("css_mentor_nexus.embeddings")


class EmbeddingError(Exception):
    """Embedding model could not be loaded or used. Message is user-safe."""


class Embedder(Protocol):
    """Anything with these two methods can be used (handy for tests)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingManager:
    """Loads the model once; reuse the instance (the app caches it)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            logger.exception("Failed to load embedding model %s", model_name)
            raise EmbeddingError(
                "The embedding model could not be loaded. Check your internet connection "
                "for the first download and that 'sentence-transformers' is installed."
            ) from exc
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,  # unit vectors -> cosine similarity
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.exception("Embedding generation failed")
            raise EmbeddingError("Embedding generation failed.") from exc
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
