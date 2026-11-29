"""CSS Mentor Nexus - Streamlit interface.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from config import SUPPORTED_EXTENSIONS, load_settings, logger
from core.embedding_manager import EmbeddingError, EmbeddingManager
from core.ingestion_manager import IngestionManager, IngestionRegistry
from core.llm_handler import LLMHandler
from core.rag_pipeline import answer_question
from core.retriever import Retriever
from core.vector_store import VectorStore, VectorStoreError
from security.banned_word_filter import BannedWordFilter
from utils.file_utils import file_type_label, format_size

st.set_page_config(page_title="CSS Mentor Nexus", page_icon="🎓", layout="wide")

PAGES = ["Chat", "Upload Documents", "Knowledge Base"]
WELCOME = "Welcome to CSS Mentor Nexus. I can help you explore your uploaded CSS and PMS study materials. Ask me a question to get started."
EXAMPLES = [
    "What are the eligibility requirements mentioned in the uploaded documents?",
    "Explain the examination process.",
    "Summarize the key points from the uploaded material.",
    "What does the document say about compulsory subjects?",
]


# ------------------------------------------------------------------ services
@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embedder(model_name: str):
    return EmbeddingManager(model_name)


@st.cache_resource(show_spinner=False)
def get_services():
    """Build every long-lived object once per server process."""
    settings = load_settings()
    store = VectorStore(settings.chroma_db_path, settings.collection_name)
    embedder = get_embedder(settings.embedding_model)
    registry = IngestionRegistry(settings.registry_path)
    return {
        "settings": settings,
        "store": store,
        "embedder": embedder,
        "ingestion": IngestionManager(store, embedder, registry, settings.chunk_size, settings.chunk_overlap),
        "retriever": Retriever(embedder, store, settings.top_k, settings.similarity_threshold),
        "llm": LLMHandler.from_settings(settings),
        "banned": BannedWordFilter(settings.banned_words_path),
    }


def inject_css(path) -> None:
    try:
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    except OSError:
        logger.warning("custom.css not found")


# ------------------------------------------------------------------- widgets
def render_hero_and_stats(docs: list[dict], chunks: int, db_ok: bool) -> None:
    indexed = sum(1 for d in docs if d["status"] == "Indexed")
    st.markdown(
        """<div class="hero"><div class="tag">CSS Mentor Nexus</div>
        <h1>Your Personal CSS &amp; PMS Knowledge Assistant</h1>
        <p>Ask questions, explore concepts, and learn from your own verified study materials.</p></div>""",
        unsafe_allow_html=True,
    )
    formats = ", ".join(v for v in dict.fromkeys(SUPPORTED_EXTENSIONS.values()))
    st.markdown(
        f"""<div class="stat-grid">
        <div class="stat-card"><div class="label">Documents Indexed</div><div class="value">{indexed}</div></div>
        <div class="stat-card"><div class="label">Knowledge Chunks</div><div class="value">{chunks}</div></div>
        <div class="stat-card"><div class="label">Supported File Types</div><div class="value small">{formats}</div></div>
        <div class="stat-card"><div class="label">Vector Database</div><div class="value small">{'Connected' if db_ok else 'Unavailable'}</div></div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_sidebar(services: dict, docs: list[dict], chunks: int) -> None:
    llm: LLMHandler = services["llm"]
    with st.sidebar:
        st.markdown('<div class="brand">🎓 CSS Mentor Nexus</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="brand-sub">Your Document-Grounded CSS &amp; PMS Preparation Assistant.<br>'
            "Answers come only from the documents you upload.</div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-label">Navigate</div>', unsafe_allow_html=True)
        for page in PAGES:
            if st.button(page, key=f"nav_{page}", use_container_width=True,
                         type="primary" if st.session_state.page == page else "secondary"):
                st.session_state.page = page
                st.rerun()

        st.markdown('<div class="side-label">System status</div>', unsafe_allow_html=True)
        llm_ok = llm.config_error() is None
        db_ok = services["store"].healthy()
        indexed = sum(1 for d in docs if d["status"] == "Indexed")
        st.markdown(
            f"""<div class="status-row"><span><span class="dot {'' if db_ok else 'bad'}"></span>Database</span><b>{'Online' if db_ok else 'Offline'}</b></div>
            <div class="status-row"><span><span class="dot"></span>Embeddings</span><b>Ready</b></div>
            <div class="status-row"><span><span class="dot {'' if llm_ok else 'warn'}"></span>LLM</span><b>{html.escape(llm.provider) if llm_ok else 'Key missing'}</b></div>
            <div class="status-row"><span>Indexed documents</span><b>{indexed}</b></div>
            <div class="status-row"><span>Indexed chunks</span><b>{chunks}</b></div>""",
            unsafe_allow_html=True,
        )


def render_assistant_extras(message: dict) -> None:
    """Source chips and the retrieved-context panel for ONE answer."""
    if message.get("sources"):
        chips = "".join(f'<span class="source-chip">{html.escape(s)}</span>' for s in message["sources"])
        st.markdown(f'<div class="source-row"><span class="source-label">Sources</span>{chips}</div>', unsafe_allow_html=True)
    chunks = message.get("chunks") or []
    if chunks:
        with st.expander(f"Retrieved context ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})"):
            st.caption("Similarity = 1 - cosine distance (higher is closer). Chunks below the threshold are never sent to the model.")
            for number, chunk in enumerate(chunks, start=1):
                with st.expander(f"{number}. {chunk.source} - {chunk.location}  |  similarity {chunk.similarity:.2f}"):
                    st.markdown(
                        f'<div class="chunk-meta">{html.escape(chunk.source)} - {html.escape(chunk.location)} '
                        f"- similarity {chunk.similarity:.3f} (distance {chunk.distance:.3f})</div>"
                        f'<div class="chunk-text">{html.escape(chunk.text)}</div>',
                        unsafe_allow_html=True,
                    )


def fmt_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return iso or ""


# --------------------------------------------------------------------- pages
def page_chat(services: dict, chunk_count: int) -> None:
    head, clear = st.columns([5, 1])
    head.markdown('<div class="section-title">Chat</div><div class="section-sub">Answers are grounded in your uploaded documents only.</div>', unsafe_allow_html=True)
    if clear.button("Clear chat", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    with st.chat_message("assistant"):
        st.markdown(WELCOME)
    if not st.session_state.messages:
        st.caption("Try an example (answers appear only if your documents cover it):")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, key=f"ex_{i}", use_container_width=True):
                st.session_state.pending_question = example
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_assistant_extras(message)

    typed = st.chat_input("Ask a question about your uploaded documents...")
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents..."):
                response = answer_question(
                    question, services["retriever"], services["llm"], services["banned"], chunk_count
                )
            st.markdown(response.answer)
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": response.answer, "status": response.status,
             "chunks": response.chunks, "sources": response.sources}
        )
        st.rerun()  # re-render history once; each answer keeps only its own evidence


def page_upload(services: dict) -> None:
    ingestion: IngestionManager = services["ingestion"]
    st.markdown('<div class="section-title">Upload Documents</div><div class="section-sub">Add your study material, then index it.</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<span class="format-chip">{v}</span>' for v in dict.fromkeys(SUPPORTED_EXTENSIONS.values())), unsafe_allow_html=True)

    files = st.file_uploader(
        "Drag and drop files here",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if files:
        st.dataframe(
            pd.DataFrame([{"File": f.name, "Type": file_type_label(f.name), "Size": format_size(f.size)} for f in files]),
            hide_index=True, use_container_width=True,
        )
    if st.button("Ingest Knowledge Base", type="primary", disabled=not files):
        progress = st.progress(0.0, text="Starting...")
        results = []
        for i, f in enumerate(files, start=1):
            progress.progress((i - 1) / len(files), text=f"Indexing {f.name} ({i}/{len(files)})...")
            results.append(ingestion.ingest_bytes(f.name, f.getvalue()))
        progress.progress(1.0, text="Done")
        new_chunks = sum(r.chunks for r in results if r.status in ("indexed", "updated"))
        for r in results:
            {"indexed": st.success, "updated": st.success, "duplicate": st.warning, "failed": st.error}[r.status](r.message)
        st.info(f"Total chunks generated in this run: {new_chunks}")
        st.session_state.uploader_key += 1  # clears the uploader on next run


def page_knowledge_base(services: dict) -> None:
    ingestion: IngestionManager = services["ingestion"]
    head, refresh = st.columns([5, 1])
    head.markdown('<div class="section-title">Knowledge Base</div><div class="section-sub">Everything currently indexed.</div>', unsafe_allow_html=True)
    if refresh.button("Refresh", use_container_width=True):
        st.rerun()

    docs = ingestion.list_documents()
    if not docs:
        st.markdown('<div class="note">No documents yet. Open <b>Upload Documents</b> to add your study material.</div>', unsafe_allow_html=True)
        return

    search, kind = st.columns([3, 2])
    needle = search.text_input("Search documents", placeholder="Filter by file name", label_visibility="collapsed")
    types = kind.multiselect("File type", sorted({d["file_type"] for d in docs}), label_visibility="collapsed", placeholder="All file types")
    rows = [
        {"Document Name": d["filename"], "File Type": d["file_type"], "Total Chunks": d["chunks"],
         "File Size": format_size(d["size_bytes"]), "Status": d["status"], "Ingestion Date": fmt_date(d["ingested_at"])}
        for d in docs
        if (not needle or needle.lower() in d["filename"].lower()) and (not types or d["file_type"] in types)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for d in docs:
        if d["status"] == "Failed" and d.get("error"):
            st.error(f"{d['filename']}: {d['error']}")

    st.markdown('<div class="section-title" style="margin-top:18px">Remove a document</div><div class="section-sub">Deletes only that document\'s chunks and registry entry.</div>', unsafe_allow_html=True)
    names = {d["filename"]: d["doc_id"] for d in docs}
    choice = st.selectbox("Document to remove", list(names), label_visibility="collapsed")
    confirm = st.checkbox(f"Yes, permanently remove '{choice}' from the knowledge base")
    if st.button("Remove document", disabled=not confirm):
        if ingestion.delete_document(names[choice]):
            st.success(f"'{choice}' was removed.")
            st.rerun()
        else:
            st.error("That document was not found.")


# ---------------------------------------------------------------------- main
def main() -> None:
    st.session_state.setdefault("page", "Chat")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploader_key", 0)
    inject_css(load_settings().css_path)

    try:
        services = get_services()
    except EmbeddingError as exc:
        st.error(str(exc))
        st.stop()
    except VectorStoreError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        logger.exception("Startup failure")
        st.error("The application could not start. Please check the terminal log for details.")
        st.stop()

    ingestion: IngestionManager = services["ingestion"]
    docs, chunks = ingestion.list_documents(), ingestion.total_chunks()
    render_sidebar(services, docs, chunks)
    render_hero_and_stats(docs, chunks, services["store"].healthy())

    page = st.session_state.page
    if page == "Chat":
        page_chat(services, chunks)
    elif page == "Upload Documents":
        page_upload(services)
    else:
        page_knowledge_base(services)


main()
