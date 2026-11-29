"""Ingestion: load -> clean -> chunk -> embed -> store, with duplicate detection.

Rules
- same filename + same content hash  -> duplicate, nothing is written
- same content under another filename -> duplicate, nothing is written
- same filename + different content   -> update: new chunks are written first,
  and the old version's chunks are removed only after that succeeded
- any failure removes the partly written chunks of the new version
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core.document_processor import clean_documents
from core.embedding_manager import Embedder, EmbeddingError
from core.text_splitter import split_documents
from core.vector_store import VectorStore
from loaders import LoaderError, load_documents
from utils.file_utils import extension_of, file_type_label, is_supported, sha256_bytes
from utils.metadata_utils import make_chunk_id, make_doc_id, utc_now_iso

logger = logging.getLogger("css_mentor_nexus.ingestion")


@dataclass
class IngestResult:
    filename: str
    status: str  # "indexed" | "updated" | "duplicate" | "failed"
    chunks: int
    message: str


class IngestionRegistry:
    """Persistent JSON list of ingested documents (survives restarts)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.exception("Registry unreadable, starting empty")
            return {}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(tmp, self.path)  # atomic: never leaves a half-written file

    def all(self) -> list[dict]:
        return sorted(self._read().values(), key=lambda e: e.get("ingested_at", ""), reverse=True)

    def get(self, doc_id: str) -> dict | None:
        return self._read().get(doc_id)

    def find_indexed_by_hash(self, file_hash: str) -> dict | None:
        for entry in self._read().values():
            if entry.get("file_hash") == file_hash and entry.get("status") == "Indexed":
                return entry
        return None

    def upsert(self, entry: dict) -> None:
        data = self._read()
        data[entry["doc_id"]] = entry
        self._write(data)

    def remove(self, doc_id: str) -> None:
        data = self._read()
        if data.pop(doc_id, None) is not None:
            self._write(data)


class IngestionManager:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        registry: IngestionRegistry,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        batch_size: int = 64,
        enforce_chunk_range: bool = True,
    ):
        self.store = store
        self.embedder = embedder
        self.registry = registry
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size
        self.enforce_chunk_range = enforce_chunk_range

    # ---- public API ----
    def ingest_bytes(self, filename: str, data: bytes) -> IngestResult:
        """Ingest one uploaded file. Never raises; returns an IngestResult."""
        if not is_supported(filename):
            return IngestResult(filename, "failed", 0, f"'{filename}' has an unsupported format. Supported: PDF, DOCX, TXT, MD, CSV.")
        if not data:
            return self._fail(filename, data, "The file is empty.", record=False)

        file_hash = sha256_bytes(data)
        doc_id = make_doc_id(filename)
        existing = self.registry.get(doc_id)

        if existing and existing.get("status") == "Indexed" and existing.get("file_hash") == file_hash:
            return IngestResult(filename, "duplicate", existing["chunks"], f"'{filename}' is already indexed and unchanged. Skipped.")
        twin = self.registry.find_indexed_by_hash(file_hash)
        if twin and twin["doc_id"] != doc_id:
            return IngestResult(filename, "duplicate", twin["chunks"], f"'{filename}' has the same content as already indexed '{twin['filename']}'. Skipped.")

        is_update = bool(existing and existing.get("status") == "Indexed")
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=extension_of(filename)) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            total = self._embed_and_store(tmp_path, filename, doc_id, file_hash)
        except (LoaderError, EmbeddingError) as exc:
            self._cleanup_partial(doc_id, file_hash)
            return self._fail(filename, data, str(exc), keep_existing=is_update)
        except Exception:
            logger.exception("Unexpected ingestion failure for %s", filename)
            self._cleanup_partial(doc_id, file_hash)
            return self._fail(filename, data, "Unexpected error while indexing this file. See the application log.", keep_existing=is_update)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        if is_update:
            self.store.delete_other_versions(doc_id, file_hash)
        self.registry.upsert(
            {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": file_type_label(filename),
                "size_bytes": len(data),
                "file_hash": file_hash,
                "chunks": total,
                "status": "Indexed",
                "ingested_at": utc_now_iso(),
                "error": "",
            }
        )
        verb = "updated with new content" if is_update else "indexed"
        return IngestResult(filename, "updated" if is_update else "indexed", total, f"'{filename}' {verb}: {total} chunks.")

    def delete_document(self, doc_id: str) -> bool:
        """Remove one document's chunks and its registry entry. Nothing else is touched."""
        if self.registry.get(doc_id) is None:
            return False
        self.store.delete_document(doc_id)
        self.registry.remove(doc_id)
        return True

    def list_documents(self) -> list[dict]:
        return self.registry.all()

    def total_chunks(self) -> int:
        return self.store.count()

    # ---- internals ----
    def _embed_and_store(self, path: str, filename: str, doc_id: str, file_hash: str) -> int:
        documents = clean_documents(load_documents(path, filename))
        chunks = split_documents(documents, self.chunk_size, self.chunk_overlap, self.enforce_chunk_range)
        ingested_at = utc_now_iso()
        total, batch = 0, []

        def flush() -> int:
            if not batch:
                return 0
            texts = [c.text for c in batch]
            vectors = self.embedder.embed_documents(texts)
            ids = [make_chunk_id(doc_id, file_hash, c.metadata["chunk_index"]) for c in batch]
            metas = [
                {**c.metadata, "doc_id": doc_id, "file_hash": file_hash, "ingested_at": ingested_at}
                for c in batch
            ]
            self.store.add_chunks(ids, texts, vectors, metas)
            written = len(batch)
            batch.clear()
            return written

        for chunk in chunks:
            batch.append(chunk)
            if len(batch) >= self.batch_size:
                total += flush()
        total += flush()
        if total == 0:
            raise LoaderError(f"'{filename}' produced no text chunks.")
        return total

    def _cleanup_partial(self, doc_id: str, file_hash: str) -> None:
        try:
            self.store.delete_version(doc_id, file_hash)
        except Exception:
            logger.exception("Could not clean partial chunks for %s", doc_id)

    def _fail(self, filename: str, data: bytes, message: str, keep_existing: bool = False, record: bool = True) -> IngestResult:
        """Record a failure. If an older indexed version exists it stays untouched."""
        if record and not keep_existing and data:
            self.registry.upsert(
                {
                    "doc_id": make_doc_id(filename),
                    "filename": filename,
                    "file_type": file_type_label(filename),
                    "size_bytes": len(data),
                    "file_hash": sha256_bytes(data),
                    "chunks": 0,
                    "status": "Failed",
                    "ingested_at": utc_now_iso(),
                    "error": message,
                }
            )
        suffix = " The previously indexed version was kept." if keep_existing else ""
        return IngestResult(filename, "failed", 0, message + suffix)
