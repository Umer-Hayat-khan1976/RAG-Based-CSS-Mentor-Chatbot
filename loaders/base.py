"""Shared document structure and exceptions for all loaders."""
from __future__ import annotations

from dataclasses import dataclass

from utils.metadata_utils import build_location


class LoaderError(Exception):
    """A file could not be read. The message is safe to show to users."""


class EmptyDocumentError(LoaderError):
    """The file was readable but contained no extractable text."""


class UnsupportedFileTypeError(LoaderError):
    """The file extension is not supported."""


@dataclass
class LoadedDocument:
    """One unit of extracted text (a PDF page, a DOCX section, a CSV row...).

    Every loader returns this same structure so the rest of the pipeline does
    not care where the text came from.
    """

    page_content: str
    source: str
    file_type: str
    page_number: int | None = None
    row_number: int | None = None
    section_reference: str | None = None

    @property
    def location(self) -> str:
        return build_location(self.page_number, self.row_number, self.section_reference)

    def metadata(self) -> dict:
        """Chroma-safe metadata (no None values)."""
        return {
            "source": self.source,
            "file_type": self.file_type,
            "page_number": self.page_number or 0,
            "row_number": self.row_number or 0,
            "section_reference": self.section_reference or "",
            "location": self.location,
        }
