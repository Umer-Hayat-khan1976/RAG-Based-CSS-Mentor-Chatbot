"""Text cleaning applied to every loaded document before chunking."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

from loaders.base import LoadedDocument

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")       # "exami-\nnation" -> "examination"
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize whitespace and line endings without changing the meaning."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def clean_documents(documents: Iterable[LoadedDocument]) -> Iterator[LoadedDocument]:
    """Clean each document and drop the ones that end up empty."""
    for document in documents:
        cleaned = clean_text(document.page_content)
        if cleaned:
            document.page_content = cleaned
            yield document
