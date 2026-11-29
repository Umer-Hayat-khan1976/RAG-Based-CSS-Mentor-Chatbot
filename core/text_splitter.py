"""Chunking with RecursiveCharacterTextSplitter. Metadata stays attached."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter

from loaders.base import LoadedDocument

MIN_CHUNK_SIZE, MAX_CHUNK_SIZE = 500, 1000


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def resolve_chunk_settings(chunk_size: int, chunk_overlap: int, enforce_range: bool = True) -> tuple[int, int]:
    """Keep chunk size inside 500-1000 characters and overlap below a third of it."""
    if enforce_range:
        chunk_size = max(MIN_CHUNK_SIZE, min(MAX_CHUNK_SIZE, chunk_size))
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 3))
    return chunk_size, chunk_overlap


def build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    # Paragraph and line breaks first, then sentence ends, so sentences stay whole.
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator="end",
        length_function=len,
    )


def split_documents(
    documents: Iterable[LoadedDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    enforce_range: bool = True,
) -> Iterator[Chunk]:
    """Split each document into chunks; every chunk copies its document's metadata
    and gets a running chunk_index (0, 1, 2 ...) across the whole file."""
    chunk_size, chunk_overlap = resolve_chunk_settings(chunk_size, chunk_overlap, enforce_range)
    splitter = build_splitter(chunk_size, chunk_overlap)
    index = 0
    for document in documents:
        base_metadata = document.metadata()
        for piece in splitter.split_text(document.page_content):
            piece = piece.strip()
            if not piece:
                continue
            yield Chunk(text=piece, metadata={**base_metadata, "chunk_index": index})
            index += 1
