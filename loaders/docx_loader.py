"""Word loader (python-docx). Paragraphs and tables, grouped into sections."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from loaders.base import EmptyDocumentError, LoadedDocument, LoaderError

logger = logging.getLogger("css_mentor_nexus.loaders")


def _table_to_text(table: Table) -> str:
    """Render a table as readable lines: 'cell | cell | cell'."""
    lines = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _is_heading(paragraph: Paragraph) -> bool:
    name = (paragraph.style.name or "") if paragraph.style is not None else ""
    return name.startswith("Heading") or name == "Title"


def load_docx(path: str | Path, source_name: str | None = None) -> Iterator[LoadedDocument]:
    """One LoadedDocument per section (a heading plus the content under it).
    section_reference looks like 'Section 2: Examination Stages (paragraphs 5-12)'."""
    source = source_name or Path(path).name
    try:
        document = Document(str(path))
    except Exception as exc:
        logger.exception("Could not open DOCX %s", source)
        raise LoaderError(f"'{source}' could not be opened. The Word file may be corrupted.") from exc

    sections: list[dict] = []
    current = {"heading": "", "lines": [], "first": None, "last": None}
    paragraph_no = 0

    def close_section() -> None:
        if "".join(current["lines"]).strip():
            sections.append({**current, "lines": list(current["lines"])})

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            paragraph_no += 1
            if _is_heading(paragraph):
                close_section()
                current = {"heading": text, "lines": [text], "first": paragraph_no, "last": paragraph_no}
                continue
            current["lines"].append(text)
            current["first"] = current["first"] or paragraph_no
            current["last"] = paragraph_no
        elif tag == "tbl":
            table_text = _table_to_text(Table(child, document))
            if table_text:
                current["lines"].append(table_text)
    close_section()

    if not sections:
        raise EmptyDocumentError(f"'{source}' is empty or contains no readable text.")

    for number, section in enumerate(sections, start=1):
        label = f"Section {number}"
        if section["heading"]:
            label += f": {section['heading']}"
        if section["first"]:
            span = (
                f"{section['first']}"
                if section["first"] == section["last"]
                else f"{section['first']}-{section['last']}"
            )
            label += f" (paragraphs {span})"
        yield LoadedDocument("\n".join(section["lines"]), source, "DOCX", section_reference=label)
