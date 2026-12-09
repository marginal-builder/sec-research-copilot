"""Shared SEC filing text cleaning, abbreviation-safe sentence splitting, and token estimation."""

from __future__ import annotations

import math
import re

_ABBR_DOT_RE = re.compile(r"(?i)\b(U\.S|U\.K|Inc|Corp|Co|Ltd|N\.V|No|e\.g|i\.e)\.")
_EMPTY_PIPE_ROW_RE = re.compile(r"(?m)^\s*\|(?:\s*\|)+\s*$")
_LEADING_PIPES_RE = re.compile(r"(?m)^\s*\|{2,}\s*")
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


_TERMINAL_PUNCT_RE = re.compile(r"[.!?:;]\s*$")
_STRUCTURAL_START_RE = re.compile(
    r"^(?:#{1,6}\s|\||(?:Item|ITEM|PART|NOTE)\s+\d|[-*•▪◦●]\s|\d+[.)]\s|\([a-z0-9]{1,3}\)\s)"
)
_MINOR_TITLE_WORDS = frozenset(
    {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "by", "at", "from"}
)


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s.startswith(("#", "|")) or (s.startswith("[") and s.endswith("]")):
        return True
    if len(s) <= 80 and s.isupper() and any(ch.isalpha() for ch in s):
        return True
    words = s.split()
    if 1 <= len(words) <= 10 and not s.endswith(","):
        alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
        if alpha_words and all(
            w[0].isupper() or w.lower() in _MINOR_TITLE_WORDS for w in alpha_words
        ):
            has_cap = any(w[0].isupper() for w in alpha_words)
            return has_cap and alpha_words[-1].lower() not in _MINOR_TITLE_WORDS
    return False


def repair_soft_line_wraps(text: str) -> str:
    """Merge ``\\n`` / ``\\n\\n`` wraps inside sentences without joining headings or bullets."""
    lines = text.splitlines()
    out: list[str] = []
    saw_blank = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            saw_blank = True
            continue
        if (
            out
            and out[-1]
            and not _TERMINAL_PUNCT_RE.search(out[-1])
            and not _looks_like_heading(out[-1])
            and not _STRUCTURAL_START_RE.match(stripped)
        ):
            out[-1] = f"{out[-1]} {stripped}"
        else:
            if saw_blank and out:
                out.append("")
            out.append(stripped)
        saw_blank = False
    return "\n".join(out)


def scrub_sec_page_artifacts(text: str) -> str:
    """Scrub SEC HTML page-break numbers, TOC footers, pipes, and mid-sentence breaks."""
    cleaned = strip_layout_table_pipes(text)
    cleaned = re.sub(r"\s+\b\d{1,3}\s+(?=[•▪◦●])", " ", cleaned)
    cleaned = re.sub(r"(?im)^\s*(?:table\s+of\s+contents|\d{1,3})\s*$", "", cleaned)
    cleaned = repair_soft_line_wraps(cleaned)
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


def clean_fragment_lead_in(span: str, full_body: str, *, max_prefix_chars: int = 180) -> str:
    """Expand lowercase mid-list fragments backward to their parent stem sentence."""
    stripped = span.strip()
    if not stripped or not stripped[0].islower():
        return stripped
    idx = full_body.find(stripped[:40])
    if idx > 0:
        prefix = full_body[max(0, idx - max_prefix_chars) : idx]
        # Walk back to the start of the current sentence/paragraph
        boundaries = [
            prefix.rfind("\n\n"),
            prefix.rfind(". "),
            prefix.rfind("! "),
            prefix.rfind("? "),
        ]
        start_off = max(boundaries)
        stem = prefix[start_off + 2 :].strip() if start_off >= 0 else prefix.strip()
        stem = re.sub(r"^[•▪◦●\-\s]+", "", strip_layout_table_pipes(stem)).strip()
        if stem and not stem[0].islower():
            return f"{stem} {stripped}".strip()
    return stripped[0].upper() + stripped[1:]
