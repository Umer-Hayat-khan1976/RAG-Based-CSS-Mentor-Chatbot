"""End-to-end smoke test of the Streamlit UI using Streamlit's AppTest runner.
The embedding model and the LLM HTTP call are replaced by fakes so it runs offline."""
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from conftest import ROOT, FakeEmbedder, SAMPLES  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    import core.embedding_manager as em
    import requests
    import streamlit as st

    from core.ingestion_manager import IngestionManager, IngestionRegistry
    from core.vector_store import VectorStore

    db = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_DB_PATH", str(db))
    monkeypatch.setenv("LLM_PROVIDER", "huggingface")
    monkeypatch.setenv("LLM_API_KEY", "hf_fake")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.25")
    monkeypatch.setattr(em, "EmbeddingManager", lambda name: FakeEmbedder())

    class R:
        status_code, text = 200, ""

        def json(self):
            return {"choices": [{"message": {"content": "Pakistan was created on 14 August 1947 (sample_study_notes.txt)."}}]}

    monkeypatch.setattr(requests.Session, "post", lambda self, *a, **k: R())
    st.cache_resource.clear()

    # pre-index the samples exactly like the Upload page would
    manager = IngestionManager(VectorStore(db, "css_mentor_nexus_knowledge"), FakeEmbedder(), IngestionRegistry(tmp_path / "ingestion_registry.json"))
    for path in SAMPLES.iterdir():
        manager.ingest_bytes(path.name, path.read_bytes())
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def test_app_launches_and_shows_stats(app):
    at = app.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Your Personal CSS &amp; PMS Knowledge Assistant" in html
    assert "Documents Indexed" in html and "Connected" in html


def test_chat_answers_with_sources_and_context_panel(app):
    at = app.run()
    at.chat_input[0].set_value("When did Pakistan come into being independence?").run()
    assert not at.exception
    assert [m["role"] for m in at.session_state.messages] == ["user", "assistant"]
    reply = at.session_state.messages[1]
    assert reply["status"] == "ok" and reply["sources"] and reply["chunks"]
    assert any("Retrieved context" in e.label for e in at.expander)


def test_irrelevant_question_message(app):
    at = app.run()
    at.chat_input[0].set_value("How do I bake chocolate croissants with butter?").run()
    assert at.session_state.messages[1]["status"] == "no_context"


def test_clear_chat_and_pages(app):
    at = app.run()
    at.chat_input[0].set_value("When did Pakistan come into being independence?").run()
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert at.session_state.messages == []
    next(b for b in at.button if b.label == "Knowledge Base").click().run()
    assert not at.exception and at.dataframe  # knowledge base table rendered
    next(b for b in at.button if b.label == "Upload Documents").click().run()
    assert not at.exception
