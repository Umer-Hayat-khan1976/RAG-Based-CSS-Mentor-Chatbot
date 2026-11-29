"""Persistent ChromaDB wrapper (cosine distance, vectors supplied by us)."""
from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

logger = logging.getLogger("css_mentor_nexus.vectorstore")


class VectorStoreError(Exception):
    """ChromaDB could not be opened or used. Message is user-safe."""


class VectorStore:
    """Thin wrapper around one Chroma collection.

    Distance metric is cosine, so distance = 1 - cosine_similarity and
    similarity = 1 - distance.
    """

    def __init__(self, path: str | Path, collection_name: str):
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
            )
            self._collection = self._client.get_or_create_collection(
                name=collection_name, metadata={"hnsw:space": "cosine"}
            )
        except Exception as exc:
            logger.exception("ChromaDB connection failed")
            raise VectorStoreError("The vector database could not be opened.") from exc

    # ---- writes ----
    def add_chunks(self, ids: list[str], texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        """Upsert, so retrying a partly failed ingestion cannot create duplicates."""
        self._collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def delete_document(self, doc_id: str) -> None:
        """Delete every chunk of one document (and nothing else)."""
        self._collection.delete(where={"doc_id": doc_id})

    def delete_version(self, doc_id: str, file_hash: str) -> None:
        """Delete only the chunks of one specific file version."""
        self._collection.delete(where={"$and": [{"doc_id": doc_id}, {"file_hash": file_hash}]})

    def delete_other_versions(self, doc_id: str, keep_hash: str) -> None:
        """After a successful update: drop the old version's chunks."""
        self._collection.delete(where={"$and": [{"doc_id": doc_id}, {"file_hash": {"$ne": keep_hash}}]})

    # ---- reads ----
    def count(self) -> int:
        return self._collection.count()

    def count_for_doc(self, doc_id: str) -> int:
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    def query(self, embedding: list[float], k: int) -> list[dict]:
        """Nearest chunks, each as {id, text, metadata, distance, similarity}."""
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "metadata": metadata or {},
                    "distance": float(distance),
                    "similarity": max(0.0, min(1.0, 1.0 - float(distance))),
                }
            )
        return hits

    def healthy(self) -> bool:
        try:
            self._collection.count()
            return True
        except Exception:
            return False
