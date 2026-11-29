"""Top-k semantic retrieval with a relevance threshold."""
from __future__ import annotations

from dataclasses import dataclass, field

from core.embedding_manager import Embedder
from core.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    file_type: str
    location: str
    similarity: float
    distance: float
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]          # only chunks that passed the threshold
    candidates: int                       # how many nearest chunks were examined
    best_similarity: float | None         # best score among all candidates

    @property
    def relevant(self) -> bool:
        return bool(self.chunks)


class Retriever:
    """similarity = 1 - cosine distance. A chunk is used only if
    similarity >= threshold. Nearest is NOT assumed to be relevant."""

    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 5, threshold: float = 0.35):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.threshold = threshold

    def retrieve(self, question: str) -> RetrievalResult:
        hits = self.store.query(self.embedder.embed_query(question), self.top_k)
        kept = []
        for hit in hits:
            if hit["similarity"] < self.threshold:
                continue
            meta = hit["metadata"]
            kept.append(
                RetrievedChunk(
                    id=hit["id"],
                    text=hit["text"],
                    source=meta.get("source", "unknown"),
                    file_type=meta.get("file_type", ""),
                    location=meta.get("location", ""),
                    similarity=hit["similarity"],
                    distance=hit["distance"],
                    metadata=meta,
                )
            )
        best = max((h["similarity"] for h in hits), default=None)
        return RetrievalResult(chunks=kept, candidates=len(hits), best_similarity=best)
