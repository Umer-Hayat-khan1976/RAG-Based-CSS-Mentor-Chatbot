"""Central configuration for CSS Mentor Nexus.

Values come from environment variables (.env file) and, when running on
Streamlit Community Cloud, from st.secrets. Nothing secret is hardcoded.

SIMILARITY_THRESHOLD is the MINIMUM cosine similarity (0..1) that a retrieved
chunk must reach to be sent to the LLM. ChromaDB returns cosine *distance*
(distance = 1 - similarity), so similarity = 1 - distance everywhere in this app.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("css_mentor_nexus")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# Providers that speak the OpenAI-style /chat/completions protocol.
PROVIDER_BASE_URLS = {
    "huggingface": "https://router.huggingface.co/v1",
    "openai": "https://api.openai.com/v1",
}
PROVIDERS_NEEDING_KEY = {"huggingface", "openai"}

SUPPORTED_EXTENSIONS = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT", ".md": "MD", ".csv": "CSV"}


def _get(name: str, default: str = "") -> str:
    """Read a setting from the environment, then from st.secrets, then default."""
    value = os.getenv(name)
    if value not in (None, ""):
        return value
    try:  # st.secrets only exists when running under Streamlit
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: int
    chroma_db_path: Path
    collection_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float
    registry_path: Path
    system_prompt_path: Path
    banned_words_path: Path
    css_path: Path

    @property
    def resolved_base_url(self) -> str:
        """Explicit LLM_BASE_URL wins, otherwise the provider default."""
        return (self.llm_base_url or PROVIDER_BASE_URLS.get(self.llm_provider, "")).rstrip("/")


def load_settings() -> Settings:
    chroma_path = _path(_get("CHROMA_DB_PATH", "./data/chroma_db"))
    return Settings(
        llm_provider=_get("LLM_PROVIDER", "huggingface").strip().lower(),
        llm_api_key=_get("LLM_API_KEY", "").strip(),
        llm_model=_get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip(),
        llm_base_url=_get("LLM_BASE_URL", "").strip(),
        llm_temperature=float(_get("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(_get("LLM_MAX_TOKENS", "700")),
        llm_timeout=int(_get("LLM_TIMEOUT", "60")),
        chroma_db_path=chroma_path,
        collection_name=_get("CHROMA_COLLECTION_NAME", "css_mentor_nexus_knowledge"),
        embedding_model=_get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=int(_get("CHUNK_SIZE", "800")),
        chunk_overlap=int(_get("CHUNK_OVERLAP", "120")),
        top_k=int(_get("TOP_K", "5")),
        similarity_threshold=float(_get("SIMILARITY_THRESHOLD", "0.35")),
        registry_path=chroma_path.parent / "ingestion_registry.json",
        system_prompt_path=BASE_DIR / "prompts" / "system_prompt.txt",
        banned_words_path=BASE_DIR / "banned_words.txt",
        css_path=BASE_DIR / "styles" / "custom.css",
    )
