"""Small file helpers: hashing, size formatting, extension checks."""
from __future__ import annotations

import hashlib
from pathlib import Path

from config import SUPPORTED_EXTENSIONS


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, block_size: int = 1024 * 1024) -> str:
    """SHA-256 of a file, read in blocks so large files stay cheap on memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    """Human readable size, e.g. 1536 -> '1.5 KB'."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def extension_of(filename: str) -> str:
    return Path(filename).suffix.lower()


def is_supported(filename: str) -> bool:
    return extension_of(filename) in SUPPORTED_EXTENSIONS


def file_type_label(filename: str) -> str:
    return SUPPORTED_EXTENSIONS.get(extension_of(filename), "UNKNOWN")
