"""Plain text / Markdown loader using native Python file reading."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from loaders.base import EmptyDocumentError, LoadedDocument, LoaderError

ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
GROUP_CHARS = 1500  # lines are grouped to roughly this size before chunking
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)")


def read_text_file(path: str | Path) -> str:
    """Read with UTF-8 first, then reasonable fallbacks."""
    raw = Path(path).read_bytes()
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise LoaderError("The text file uses an unsupported encoding.")  # latin-1 never fails; safety net


def _blocks(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    """Group consecutive lines into (start_line, end_line, text) blocks."""
    start, buffer, size = None, [], 0
    for number, line in enumerate(lines, start=1):
        if start is None:
            if not line.strip():
                continue
            start = number
        buffer.append(line)
        size += len(line) + 1
        if size >= GROUP_CHARS and not line.strip():
            yield start, number, "\n".join(buffer)
            start, buffer, size = None, [], 0
    if start is not None and "".join(buffer).strip():
        yield start, len(lines), "\n".join(buffer)


def load_text(path: str | Path, source_name: str | None = None) -> Iterator[LoadedDocument]:
    """Yield blocks of text with line-range references. Markdown files are
    first split at headings so the section title is kept in the reference."""
    source = source_name or Path(path).name
    is_markdown = source.lower().endswith(".md")
    file_type = "MD" if is_markdown else "TXT"
    try:
        text = read_text_file(path)
    except OSError as exc:
        raise LoaderError(f"'{source}' could not be read.") from exc
    if not text.strip():
        raise EmptyDocumentError(f"'{source}' is empty.")

    lines = text.splitlines()
    sections: list[tuple[str, int, list[str]]] = [("", 1, [])]  # (heading, first_line, lines)
    if is_markdown:
        for number, line in enumerate(lines, start=1):
            match = HEADING_RE.match(line)
            if match:
                sections.append((match.group(1).strip(), number, [line]))
            else:
                sections[-1][2].append(line)
    else:
        sections = [("", 1, lines)]

    for heading, first_line, section_lines in sections:
        for start, end, block in _blocks(section_lines):
            abs_start, abs_end = first_line + start - 1, first_line + end - 1
            reference = f"Lines {abs_start}-{abs_end}"
            if heading:
                reference = f"{heading} ({reference})"
            yield LoadedDocument(block, source, file_type, section_reference=reference)
