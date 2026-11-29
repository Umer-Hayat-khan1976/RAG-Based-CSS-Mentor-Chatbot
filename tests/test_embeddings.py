import pytest


def test_fake_embedder_dimensions_consistent(embedder):
    vectors = embedder.embed_documents(["css exam", "pms exam", "pakistan affairs notes"])
    assert len({len(v) for v in vectors}) == 1
    assert len(embedder.embed_query("css")) == len(vectors[0])


def test_real_minilm_model_if_available():
    """Runs only when sentence-transformers and the model are available (needs internet once)."""
    pytest.importorskip("sentence_transformers")
    from core.embedding_manager import EmbeddingError, EmbeddingManager

    try:
        manager = EmbeddingManager("sentence-transformers/all-MiniLM-L6-v2")
    except EmbeddingError:
        pytest.skip("MiniLM model could not be loaded (offline)")
    docs = manager.embed_documents(["CSS eligibility", "Pakistan Affairs"])
    query = manager.embed_query("CSS eligibility")
    assert manager.dimension == 384 and len(docs[0]) == len(query) == 384
    sims = [sum(a * b for a, b in zip(query, d)) for d in docs]
    assert sims[0] > sims[1]
