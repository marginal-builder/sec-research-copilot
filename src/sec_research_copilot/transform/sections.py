"""HTML-to-Markdown filing parser and canonical SEC section extractor."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from pydantic import BaseModel


class ExtractedSection(BaseModel):
    """Canonical filing section extracted as clean Markdown with intact tables."""

    section_code: str
    heading: str
    content_md: str


class _HtmlToMarkdownParser(HTMLParser):
    """Zero-dependency HTML-to-Markdown converter preserving tables and headings."""

    def __init__(self) -> None:
        super().__init__()
        self._out: list[str] = []
        self._in_table = False
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._in_cell = False
        self._table_rows: list[list[str]] = []
        self._skip_stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        style = attr_map.get("style", "").replace(" ", "").lower()
        is_hidden = (
            t in ("script", "style", "ix:header", "ix:hidden")
            or "display:none" in style
            or "visibility:hidden" in style
        )
        if is_hidden or self._skip_stack:
            self._skip_stack.append(t)
            return
        if t in ("h1", "h2", "h3", "h4"):
            level = int(t[1])
            self._out.append(f"\n\n{'#' * level} ")
        elif t in ("p", "div", "section", "br"):
            if not self._in_cell:
                self._out.append("\n\n")
        elif t == "li":
            self._out.append("\n- ")
        elif t == "table":
            self._in_table = True
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._current_row = []
        elif t in ("td", "th") and self._in_table:
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            self._skip_stack.pop()
            return
        if t in ("td", "th") and self._in_table and self._in_cell:
            cell_text = " ".join("".join(self._current_cell).split())
            self._current_row.append(cell_text)
            self._in_cell = False
        elif t == "tr" and self._in_table:
            if any(self._current_row):
                self._table_rows.append(self._current_row)
        elif t == "table" and self._in_table:
            self._in_table = False
            self._flush_table()

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_cell:
            self._current_cell.append(data)
        else:
            self._out.append(data)

    def _flush_table(self) -> None:
        if not self._table_rows:
            return
        # Detect SEC HTML bullet-layout tables (spacer cells + bullet glyph + prose cell)
        bullet_glyphs = {"•", "-", "*", "▪", "◦", "●", "–", "—"}
        is_bullet_layout = True
        bullet_lines: list[str] = []
        for row in self._table_rows:
            non_empty = [c.strip() for c in row if c.strip()]
            if not non_empty:
                continue
            if len(non_empty) == 2 and non_empty[0] in bullet_glyphs:
                bullet_lines.append(f"- {non_empty[1]}")
            elif len(non_empty) == 1 and non_empty[0] not in bullet_glyphs:
                bullet_lines.append(non_empty[0])
            else:
                is_bullet_layout = False
                break

        if is_bullet_layout and bullet_lines:
            self._out.append("\n\n" + "\n".join(bullet_lines) + "\n\n")
            return

        width = max(len(r) for r in self._table_rows)
        padded = [r + [""] * (width - len(r)) for r in self._table_rows]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(width)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
        self._out.append("\n\n" + "\n".join([header, sep, *body]) + "\n\n")

    def get_markdown(self) -> str:
        raw = "".join(self._out)
        # Normalize Unicode thin/non-breaking/zero-width spaces from SEC iXBRL HTML
        normalized = re.sub(r"[\u00a0\u2000-\u200b\ufeff]", " ", raw)
        return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def html_to_markdown(html_text: str) -> str:
    """Convert raw SEC filing HTML into clean Markdown with intact tables."""
    parser = _HtmlToMarkdownParser()
    parser.feed(html_text)
    parser.close()
    return parser.get_markdown()


_SECTION_PATTERNS: dict[str, list[tuple[str, list[re.Pattern[str]]]]] = {
    "10-K": [
        ("RISK_FACTORS", [re.compile(r"(?im)^#{0,4}\s*item\s+1a[\.\:\s\-]+risk\s+factors")]),
        (
            "MDA",
            [
                re.compile(
                    r"(?im)^#{0,4}\s*item\s+7[\.\:\s\-]+management.{0,10}s\s+discussion"
                )
            ],
        ),
    ],
    "10-Q": [
        ("RISK_FACTORS", [re.compile(r"(?im)^#{0,4}\s*item\s+1a[\.\:\s\-]+risk\s+factors")]),
        (
            "MDA",
            [
                re.compile(
                    r"(?im)^#{0,4}\s*item\s+2[\.\:\s\-]+management.{0,10}s\s+discussion"
                )
            ],
        ),
    ],
    "20-F": [
        (
            "RISK_FACTORS",
            [
                re.compile(r"(?im)^#{0,4}\s*item\s+3\.?d[\.\:\s\-]+risk\s+factors"),
                re.compile(
                    r"(?ims)^#{0,4}\s*item\s+3[\.\:\s\-]+key\s+information.{0,2000}?"
                    r"^(?:#{0,4}\s*)?(?:d\.?\s+)?risk\s+factors\b"
                ),
                re.compile(r"(?im)^#{0,4}\s*risk\s+factors\s*$"),
            ],
        ),
        (
            "MDA",
            [
                re.compile(r"(?im)^#{0,4}\s*item\s+5[\.\:\s\-]+operating\s+and\s+financial"),
                re.compile(
                    r"(?im)^#{0,4}\s*financial\s+performance"
                    r"(?:\s*[–\-]\s*performance\s+kpis)?\s*$"
                ),
            ],
        ),
    ],
}

_NEXT_ITEM_RE = re.compile(r"(?im)^#{0,4}\s*item\s+\d+[a-z]?(\.[a-z])?[\.\:\s\-]+")
_MAX_SECTION_CHARS = 250_000


def extract_sections_from_markdown(markdown_text: str, form_type: str) -> list[ExtractedSection]:
    """Extract canonical sections (``RISK_FACTORS``, ``MDA``) skipping TOC stubs."""
    base_form = form_type.replace("/A", "").strip().upper()
    section_specs = _SECTION_PATTERNS.get(base_form, [])
    sections: list[ExtractedSection] = []

    for section_code, patterns in section_specs:
        extracted: ExtractedSection | None = None
        for pat in patterns:
            for match in pat.finditer(markdown_text):
                start = match.start()
                nl_idx = markdown_text.find("\n", start)
                heading_line = (
                    markdown_text[start:nl_idx] if nl_idx != -1 else markdown_text[start:]
                ).strip()
                rest = markdown_text[match.end() :]
                next_match = _NEXT_ITEM_RE.search(rest)
                end = match.end() + next_match.start() if next_match else len(markdown_text)
                end = min(end, start + _MAX_SECTION_CHARS)
                content = markdown_text[start:end].strip()
                body_without_heading = content[len(heading_line) :].strip()
                # Skip short Table-of-Contents stubs (e.g. "Item 1A. Risk Factors ... 14")
                if next_match is not None and len(body_without_heading) < 60:
                    continue
                if len(body_without_heading) < 25:
                    continue
                extracted = ExtractedSection(
                    section_code=section_code,
                    heading=heading_line.lstrip("# ").strip(),
                    content_md=content,
                )
                break
            if extracted is not None:
                break
        if extracted is not None:
            sections.append(extracted)
    return sections
