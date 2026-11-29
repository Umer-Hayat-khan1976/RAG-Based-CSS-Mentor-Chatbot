"""Banned-word filter. Terms live in banned_words.txt, not in code."""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger("css_mentor_nexus.security")


def parse_banned_terms(text: str) -> list[str]:
    """One term or phrase per line. Blank lines and '#' comments are ignored."""
    terms = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(" ".join(line.casefold().split()))
    return terms


class BannedWordFilter:
    """Whole-word / whole-phrase, case-insensitive matching.

    'class' does not match 'classic'; 'bad word' matches 'BAD   word!'.
    The file is re-read automatically when it changes, so you can edit
    banned_words.txt without restarting the app. Matched terms are never exposed.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._mtime: float | None = None
        self._pattern: re.Pattern | None = None
        self.terms: list[str] = []
        self.reload()

    def reload(self) -> None:
        try:
            self._mtime = self.path.stat().st_mtime
            self.terms = parse_banned_terms(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.warning("Banned words file not found: %s", self.path)
            self._mtime, self.terms = None, []
        self._pattern = self._compile(self.terms)

    @staticmethod
    def _compile(terms: list[str]) -> re.Pattern | None:
        if not terms:
            return None
        parts = []
        for term in sorted(set(terms), key=len, reverse=True):
            body = r"\s+".join(re.escape(word) for word in term.split())
            parts.append(body)
        # (?<!\w) / (?!\w) = "not inside a longer word"; punctuation around a term is fine
        return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE | re.UNICODE)

    def _refresh_if_changed(self) -> None:
        try:
            current = self.path.stat().st_mtime
        except FileNotFoundError:
            current = None
        if current != self._mtime:
            self.reload()

    def contains_banned(self, text: str) -> bool:
        """True if the text contains any banned word or phrase."""
        self._refresh_if_changed()
        if not text or self._pattern is None:
            return False
        return bool(self._pattern.search(unicodedata.normalize("NFKC", text)))
