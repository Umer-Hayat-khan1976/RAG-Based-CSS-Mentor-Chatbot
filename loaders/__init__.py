"""Four loaders (PDF, DOCX, TXT/MD, CSV) behind one dispatcher."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from loaders.base import (
    EmptyDocumentError,
    LoadedDocument,
    LoaderError,
    UnsupportedFileTypeError,
)
from loaders.csv_loader import load_csv
from loaders.docx_loader import load_docx
from loaders.pdf_loader import load_pdf
from loaders.text_loader import load_text

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
}


def load_documents(path: str | Path, source_name: str | None = None) -> Iterator[LoadedDocument]:
    """Pick the right loader from the file extension."""
    name = source_name or Path(path).name
    extension = Path(name).suffix.lower()
    loader = LOADERS.get(extension)
    if loader is None:
        raise UnsupportedFileTypeError(
            f"'{name}' has an unsupported format. Supported: PDF, DOCX, TXT, MD, CSV."
        )
    return loader(path, name)


__all__ = [
    "EmptyDocumentError",
    "LoadedDocument",
    "LoaderError",
    "UnsupportedFileTypeError",
    "load_documents",
    "load_pdf",
    "load_docx",
    "load_text",
    "load_csv",
]
