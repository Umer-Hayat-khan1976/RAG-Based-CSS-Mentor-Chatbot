from conftest import SAMPLES
from core.retriever import Retriever


def ingest_all(manager, sample_bytes):
    for name, data in sample_bytes.items():
        manager.ingest_bytes(name, data)


def test_relevant_document_is_retrieved_with_correct_metadata(manager, retriever, sample_bytes):
    ingest_all(manager, sample_bytes)
    result = retriever.retrieve("What is the Lahore Resolution?")
    assert result.relevant
    top = result.chunks[0]
    assert top.source == "sample_study_notes.txt"
    assert top.location.startswith("Lines ") and 0.0 <= top.similarity <= 1.0
    assert abs(top.similarity + top.distance - 1.0) < 1e-6


def test_csv_row_citation(manager, retriever, sample_bytes):
    ingest_all(manager, sample_bytes)
    top = retriever.retrieve("Which subject covers precis writing and composition marks")
    assert any(c.source == "sample_subjects.csv" and c.location.startswith("Row ") for c in top.chunks)


def test_top_k_is_respected(manager, embedder, store, sample_bytes):
    ingest_all(manager, sample_bytes)
    assert len(Retriever(embedder, store, top_k=2, threshold=0.0).retrieve("CSS examination").chunks) == 2
    assert len(Retriever(embedder, store, top_k=4, threshold=0.0).retrieve("CSS examination").chunks) <= 4


def test_irrelevant_question_is_rejected(manager, embedder, store, sample_bytes):
    ingest_all(manager, sample_bytes)
    strict = Retriever(embedder, store, top_k=5, threshold=0.35)
    result = strict.retrieve("How do I bake chocolate croissants with butter?")
    assert not result.relevant and result.candidates > 0
