"""Helpers that build the consistent metadata schema stored in ChromaDB.

Every chunk carries: source, file_type, page_number, row_number,
section_reference, location, doc_id, file_hash, chunk_index, ingested_at.
ChromaDB only accepts str/int/float/bool values, so "not applicable" is
stored as 0 (numbers) or "" (strings).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def make_doc_id(filename: str) -> str:
    """Stable document id derived from the (case-insensitive) filename."""
    return hashlib.sha256(filename.strip().lower().encode("utf-8")).hexdigest()[:16]


def make_chunk_id(doc_id: str, file_hash: str, index: int) -> str:
    """Unique chunk id. Includes the content hash so a new file version never
    collides with the chunks of the old version."""
    return f"{doc_id}-{file_hash[:12]}-{index:05d}"


def build_location(page_number: int | None, row_number: int | None, section_reference: str | None) -> str:
    """Readable citation location: 'Page 3', 'Row 12' or the section text."""
    if page_number:
        return f"Page {page_number}"
    if row_number:
        return f"Row {row_number}"
    return section_reference or "Whole document"
