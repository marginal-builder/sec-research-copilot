"""Shared SEC filing text cleaning, abbreviation-safe sentence splitting, and token estimation."""

from __future__ import annotations

import math
import re

_ABBR_DOT_RE = re.compile(r"(?i)\b(U\.S|U\.K|Inc|Corp|Co|Ltd|N\.V|No|e\.g|i\.e)\.")
_EMPTY_PIPE_ROW_RE = re.compile(r"(?m)^\s*\|(?:\s*\|)+\s*$")
_LEADING_PIPES_RE = re.compile(r"(?m)^\s*\|+\s*")
_INLINE_PIPES_RE = re.compile(r"\s*\|\|\s*")


def estimate_tokens(text: str) -> int:
    """Deterministic zero-RAM token count estimate (~1.3 tokens per whitespace word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, math.ceil(len(words) * 1.3))


def strip_layout_table_pipes(text: str) -> str:
    """Remove empty HTML layout-table pipe artifacts (``||``, leading ``|``) from text."""
    cleaned = _EMPTY_PIPE_ROW_RE.sub("", text)
    cleaned = _LEADING_PIPES_RE.sub("", cleaned)
    cleaned = _INLINE_PIPES_RE.sub(" ", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def split_sec_sentences(text: str, *, min_len: int = 20) -> list[str]:
    """Split SEC prose into sentences without breaking on ``U.S.``, ``Inc.``, ``e.g.``."""
    cleaned = strip_layout_table_pipes(text)
    cleaned = re.sub(r"\s+\b\d{1,3}\s+(?=[•▪◦●])", " ", cleaned)
    cleaned = re.sub(r"(?:^|\n)\s*\d{1,3}\s*(?=\n|$)", "\n", cleaned)
    protected = _ABBR_DOT_RE.sub(lambda m: m.group(0)[:-1] + "\x00", cleaned)

    sentences = [
        re.sub(r"^[•▪◦●\-\s]+", "", s).replace("\x00", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+|;\s*|\s*[•▪◦●]\s*", protected)
        if len(re.sub(r"^[•▪◦●\-\s]+", "", s).replace("\x00", ".").strip()) >= min_len
    ]
    return sentences if sentences else ([cleaned] if cleaned else [])


def truncate_at_word_boundary(text: str, max_chars: int = 240) -> str:
    """Truncate text cleanly at a word boundary and append ``...`` if shortened."""
    cleaned = " ".join(strip_layout_table_pipes(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-@")
    if not clipped:
        clipped = cleaned[:max_chars]
    return f"{clipped}..."
