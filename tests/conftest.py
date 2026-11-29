"""Shared fixtures. Tests use a deterministic hashing embedder so they run offline;
test_embeddings.py additionally checks the real all-MiniLM-L6-v2 model when it can be loaded."""
import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion_manager import IngestionManager, IngestionRegistry  # noqa: E402
from core.retriever import Retriever  # noqa: E402
from core.vector_store import VectorStore  # noqa: E402

SAMPLES = ROOT / "data" / "sample_documents"
DIM = 256
STOP = {"the", "a", "an", "of", "is", "are", "and", "to", "in", "for", "what", "does", "do", "on", "by", "it"}


class FakeEmbedder:
    """Bag-of-words hashing embedder: same words -> similar vectors, unit length."""

    dimension = DIM

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in STOP:
                continue
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "chroma", "test_collection")


@pytest.fixture
def registry(tmp_path):
    return IngestionRegistry(tmp_path / "registry.json")


@pytest.fixture
def manager(store, embedder, registry):
    return IngestionManager(store, embedder, registry, chunk_size=800, chunk_overlap=120)


@pytest.fixture
def retriever(embedder, store):
    return Retriever(embedder, store, top_k=5, threshold=0.2)


@pytest.fixture
def sample_bytes():
    return {p.name: p.read_bytes() for p in SAMPLES.iterdir() if p.is_file()}
