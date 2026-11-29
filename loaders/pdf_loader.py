"""PDF loader (PyMuPDF). One LoadedDocument per page that contains text."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from loaders.base import EmptyDocumentError, LoadedDocument, LoaderError

logger = logging.getLogger("css_mentor_nexus.loaders")

try:  # PyMuPDF >= 1.24.3 exposes `pymupdf`; older versions expose `fitz`
    import pymupdf as _pymupdf
except ImportError:  # pragma: no cover
    import fitz as _pymupdf


def load_pdf(path: str | Path, source_name: str | None = None) -> Iterator[LoadedDocument]:
    """Extract text page by page. Raises LoaderError for corrupted/encrypted
    files and EmptyDocumentError for empty or scanned (image-only) PDFs."""
    source = source_name or Path(path).name
    try:
        pdf = _pymupdf.open(str(path))
    except Exception as exc:
        logger.exception("Could not open PDF %s", source)
        raise LoaderError(f"'{source}' could not be opened. The PDF may be corrupted.") from exc

    try:
        if pdf.needs_pass:
            raise LoaderError(f"'{source}' is password-protected and cannot be read.")
        yielded = 0
        image_only_pages = 0
        for index, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if text.strip():
                yielded += 1
                yield LoadedDocument(text, source, "PDF", page_number=index)
            elif page.get_images():
                image_only_pages += 1
        if yielded == 0:
            if image_only_pages:
                raise EmptyDocumentError(
                    f"'{source}' looks like a scanned (image-only) PDF. No text could be "
                    "extracted and OCR is not enabled, so it was NOT indexed."
                )
            raise EmptyDocumentError(f"'{source}' contains no extractable text.")
        if image_only_pages:
            logger.warning("%s: %d image-only page(s) were skipped (no OCR).", source, image_only_pages)
    finally:
        pdf.close()
