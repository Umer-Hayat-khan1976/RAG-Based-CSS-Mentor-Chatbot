"""CSV loader (pandas). Every row becomes readable 'Column: value' text."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

from loaders.base import EmptyDocumentError, LoadedDocument, LoaderError

READ_CHUNK_ROWS = 1000  # rows held in memory at a time


def _detect_encoding(path: Path) -> str:
    """Find an encoding that decodes the whole file, reading 1 MB at a time."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as handle:
                while handle.read(1024 * 1024):
                    pass
            return encoding
        except UnicodeDecodeError:
            continue
    raise LoaderError("The CSV file uses an unsupported encoding.")


def row_to_text(row: pd.Series) -> str:
    """'Subject: Pakistan Affairs; Category: Compulsory'. Missing values are skipped."""
    parts = []
    for column, value in row.items():
        if pd.isna(value) or not str(value).strip():
            continue
        parts.append(f"{str(column).strip()}: {str(value).strip()}")
    return "; ".join(parts)


def load_csv(path: str | Path, source_name: str | None = None) -> Iterator[LoadedDocument]:
    """Stream the CSV in chunks so large files do not fill memory.
    row_number is the 1-based data row (the header row is not counted)."""
    path = Path(path)
    source = source_name or path.name
    encoding = _detect_encoding(path)
    row_number = 0
    yielded = 0
    try:
        reader = pd.read_csv(path, dtype=str, encoding=encoding, chunksize=READ_CHUNK_ROWS)
        for frame in reader:
            frame.columns = [str(c).strip() for c in frame.columns]
            for _, row in frame.iterrows():
                row_number += 1
                text = row_to_text(row)
                if text:
                    yielded += 1
                    yield LoadedDocument(text, source, "CSV", row_number=row_number)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDocumentError(f"'{source}' is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise LoaderError(f"'{source}' is not a valid CSV file.") from exc
    if yielded == 0:
        raise EmptyDocumentError(f"'{source}' has no data rows.")
