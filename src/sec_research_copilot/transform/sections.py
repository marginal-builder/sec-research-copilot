"""HTML-to-Markdown filing parser and canonical SEC section extractor."""

from __future__ import annotations

import importlib
import re
from html.parser import HTMLParser
from typing import Protocol

from pydantic import BaseModel

from sec_research_copilot.transform.text_utils import scrub_sec_page_artifacts

FALLBACK_PARSER_VERSION = "fallback_html:v2"


class ExtractedSection(BaseModel):
    """Canonical filing section extracted as clean Markdown with intact tables."""

    section_code: str
    heading: str
    content_md: str
    parser_version: str = FALLBACK_PARSER_VERSION


class FilingParser(Protocol):
    """Protocol for SEC HTML filing section extractors."""

    def parse_sections(self, html_text: str, form_type: str) -> list[ExtractedSection]:
        """Extract canonical ``RISK_FACTORS`` and ``MDA`` sections from raw HTML."""
        ...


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
        return scrub_sec_page_artifacts(normalized)


def html_to_markdown(html_text: str) -> str:
    """Convert raw SEC filing HTML into clean Markdown with intact tables."""
    parser = _HtmlToMarkdownParser()
    parser.feed(html_text)
    parser.close()
    return parser.get_markdown()


_SECTION_PATTERNS: dict[str, list[tuple[str, list[re.Pattern[str]]]]] = {
    "10-K": [
        ("BUSINESS", [re.compile(r"(?im)^#{0,4}\s*item\s+1[\.\:\s\-]+business\b")]),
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
            "BUSINESS",
            [
                re.compile(r"(?im)^#{0,4}\s*item\s+4[\.\:\s\-]+information\s+on\s+the\s+company\b"),
                re.compile(r"(?im)^#{0,4}\s*\*{0,2}our\s+business\*{0,2}\s*$"),
                re.compile(r"(?im)^#{0,4}\s*\*{0,2}our\s+holistic\s+approach\s+to\s+lithography\*{0,2}\s*$"),
            ],
        ),
        (
            "RISK_FACTORS",
            [
                re.compile(r"(?im)^#{0,4}\s*item\s+3\.?d[\.\:\s\-]+risk\s+factors"),
                re.compile(
                    r"(?ims)^#{0,4}\s*item\s+3[\.\:\s\-]+key\s+information.{0,2000}?"
                    r"^(?:#{0,4}\s*)?(?:d\.?\s+)?risk\s+factors\b"
                ),
                re.compile(r"(?im)^#{0,4}\s*\*{0,2}risk\s+factors\*{0,2}\s*$"),
            ],
        ),
        (
            "MDA",
            [
                re.compile(r"(?im)^#{0,4}\s*item\s+5[\.\:\s\-]+operating\s+and\s+financial"),
                re.compile(
                    r"(?im)^#{0,4}\s*\*{0,2}financial\s+performance"
                    r"(?:\s*[–\-]\s*performance\s+kpis)?\*{0,2}\s*$"
                ),
                re.compile(r"(?im)^#{0,4}\s*\*{0,2}message\s+from\s+our\s+cfo\*{0,2}\s*$"),
            ],
        ),
    ],
}

_NEXT_ITEM_RE = re.compile(r"(?im)^#{0,4}\s*item\s+\d+[a-z]?(\.[a-z])?[\.\:\s\-]+")
_INTEGRATED_20F_STOP_RE: dict[str, re.Pattern[str]] = {
    "BUSINESS": re.compile(
        r"(?im)^#{0,4}\s*\*{0,2}(?:item\s+5\b|financial\s+performance|risk\s+and\s+security|"
        r"2\.\s*corporate\s+governance)\*{0,2}\s*$"
    ),
    "MDA": re.compile(
        r"(?im)^#{0,4}\s*\*{0,2}(?:item\s+3\.?d?\b|risk\s+and\s+security|"
        r"understanding\s+asml.{0,10}s\s+risk|risk\s+factors|2\.\s*corporate\s+governance|"
        r"3\.\s*sustainability|4\.\s*financial\s+statements)\*{0,2}\s*$"
    ),
    "RISK_FACTORS": re.compile(
        r"(?im)^#{0,4}\s*\*{0,2}(?:item\s+4\b|2\.\s*corporate\s+governance|"
        r"corporate\s+governance\s+at\s+a\s+glance|supervisory\s+board\s+report|"
        r"3\.\s*sustainability|4\.\s*financial\s+statements)\*{0,2}\s*$"
    ),
}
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
                stop_re = _INTEGRATED_20F_STOP_RE.get(section_code) if base_form == "20-F" else None
                next_match = _NEXT_ITEM_RE.search(rest)
                stop_match = stop_re.search(rest) if stop_re is not None else None
                candidates_end: list[int] = []
                if next_match is not None:
                    candidates_end.append(match.end() + next_match.start())
                if stop_match is not None:
                    candidates_end.append(match.end() + stop_match.start())
                end = min(candidates_end) if candidates_end else len(markdown_text)
                end = min(end, start + _MAX_SECTION_CHARS)
                content = markdown_text[start:end].strip()
                body_without_heading = content[len(heading_line) :].strip()
                # Skip short Table-of-Contents or "Not applicable" stubs
                has_boundary = next_match is not None or stop_match is not None
                if has_boundary and len(body_without_heading) < 60:
                    continue
                if (
                    len(body_without_heading) < 500
                    and "not applicable" in body_without_heading.lower()
                ):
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
            if extracted.section_code == "RISK_FACTORS":
                extracted = extracted.model_copy(
                    update={"content_md": strip_item3_boilerplate(extracted.content_md)}
                )
            sections.append(extracted)
    return sections


class FallbackHtmlFilingParser:
    """Zero-dependency HTML-to-Markdown fallback parser for non-standard filings."""

    parser_version: str = FALLBACK_PARSER_VERSION

    def parse_sections(self, html_text: str, form_type: str) -> list[ExtractedSection]:
        """Extract sections from HTML using ``html_to_markdown`` + regex boundaries."""
        md = html_to_markdown(html_text)
        sections = extract_sections_from_markdown(md, form_type)
        return [
            sec.model_copy(update={"parser_version": self.parser_version})
            for sec in sections
        ]


_ITEM3_BOILERPLATE_RE = re.compile(
    r"(?is)^\s*(?:#+\s*)?(?:ITEM\s+3\.?\s+KEY\s+INFORMATION\b.*?"
    r"(?:D\.?\s*Risk\s+Factors\b|(?=\bRisk\s+Factors\b))"
    r"|A\.?\s*\[Reserved\]\s*"
    r"|B\.?\s*Capitalization\s+and\s+Indebtedness\.?\s*(?:Not\s+applicable\.?)?\s*"
    r"|C\.?\s*Reasons\s+for\s+the\s+Offer\s+and\s+Use\s+of\s+Proceeds\.?\s*(?:Not\s+applicable\.?)?\s*"
    r"|We\s+wish\s+to\s+caution\s+readers\b.*?(?:\n\n|\Z))"
)


def strip_item3_boilerplate(text: str) -> str:
    """Strip pre-Risk-Factors Form 20-F Item 3 boilerplate headings and 'Not applicable' intros."""
    cleaned = text
    for _ in range(3):
        updated = _ITEM3_BOILERPLATE_RE.sub("", cleaned).lstrip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = re.sub(
        r"(?im)^.*?(?:Capitalization and Indebtedness|Reasons for the Offer and Use of Proceeds)"
        r"\.?\s*(?:Not applicable\.?)?\s*$",
        "",
        cleaned,
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _clean_edgartools_markdown(md_text: str) -> str:
    """Normalize edgartools Markdown escapes, SEC page artifacts, and blank lines."""
    cleaned = md_text.replace("\\-", "-").replace("\\.", ".")
    cleaned = re.sub(r"[\u00a0\u2000-\u200b\ufeff]", " ", cleaned)
    return strip_item3_boilerplate(scrub_sec_page_artifacts(cleaned))


def _match_edgartools_section(
    sections_map: dict[str, object],
    canonical_code: str,
    base_form: str = "10-K",
) -> ExtractedSection | None:
    """Map an edgartools ``Document.sections`` entry to canonical section codes."""
    if base_form == "20-F":
        if canonical_code == "BUSINESS":
            preferred_keys: tuple[str, ...] = ("part_i_item_4", "item_4", "business")
            title_re = re.compile(r"(?i)(^item\s+4\b|information\s+on\s+the\s+company)")
        elif canonical_code == "RISK_FACTORS":
            preferred_keys = ("item_3d", "item_3_d", "part_i_item_3", "item_3", "risk_factors")
            title_re = re.compile(r"(?i)\brisk\s+factors\b")
        else:
            preferred_keys = ("part_i_item_5", "item_5", "mda")
            title_re = re.compile(r"(?i)(^item\s+5\b|operating\s+and\s+financial\s+review)")
    elif canonical_code == "BUSINESS":
        preferred_keys = (
            "business",
            "part_i_item_1",
            "item_1",
        )
        title_re = re.compile(
            r"(?i)(^item\s+1\b.*business|\bbusiness\b)"
        )
    elif canonical_code == "RISK_FACTORS":
        preferred_keys = (
            "risk_factors",
            "part_ii_item_1a",
            "part_i_item_1a",
            "item_1a",
        )
        title_re = re.compile(r"(?i)\brisk\s+factors\b")
    else:
        preferred_keys = (
            "mda",
            "part_i_item_2",
            "item_2",
            "item_7",
        )
        title_re = re.compile(
            r"(?i)(management.{0,5}s\s+discussion)"
        )

    matched_obj: object | None = None
    for key in preferred_keys:
        if key in sections_map:
            matched_obj = sections_map[key]
            break

    if matched_obj is None:
        for sec_obj in sections_map.values():
            title = str(getattr(sec_obj, "title", "") or "")
            if title_re.search(title):
                matched_obj = sec_obj
                break

    if matched_obj is None:
        return None

    md_fn = getattr(matched_obj, "markdown", None)
    raw_md = str(md_fn()) if callable(md_fn) else ""
    if not raw_md.strip():
        txt_fn = getattr(matched_obj, "text", None)
        raw_md = str(txt_fn()) if callable(txt_fn) else ""
    content = _clean_edgartools_markdown(raw_md)
    if len(content) < 60:
        return None
    if len(content) < 500 and "not applicable" in content.lower():
        return None
    heading = str(getattr(matched_obj, "title", "") or canonical_code).strip()
    return ExtractedSection(
        section_code=canonical_code,
        heading=heading,
        content_md=content[:_MAX_SECTION_CHARS],
    )


class EdgarToolsFilingParser:
    """Primary ``edgartools`` section + Markdown parser with per-section HTML fallback."""

    def __init__(self, fallback: FilingParser | None = None) -> None:
        self._fallback: FilingParser = fallback or FallbackHtmlFilingParser()

    def parse_sections(self, html_text: str, form_type: str) -> list[ExtractedSection]:
        """Parse filing HTML via ``edgartools``, falling back per-section if missing."""
        base_form = form_type.replace("/A", "").strip().upper()
        try:
            edgar = importlib.import_module("edgar")
            edgar_docs = importlib.import_module("edgar.documents")

            doc = edgar_docs.parse_html(html_text, edgar_docs.ParserConfig(form=base_form))
            sections_map: dict[str, object] = dict(doc.sections.items())
            edgar_ver = f"edgartools:{getattr(edgar, '__version__', 'unknown')}"
        except Exception:
            return self._fallback.parse_sections(html_text, form_type)

        out: list[ExtractedSection] = []
        fallback_sections: dict[str, ExtractedSection] | None = None

        for code in ("RISK_FACTORS", "MDA", "BUSINESS"):
            sec = _match_edgartools_section(sections_map, code, base_form=base_form)
            if sec is not None:
                out.append(sec.model_copy(update={"parser_version": edgar_ver}))
                continue
            if fallback_sections is None:
                fallback_sections = {
                    s.section_code: s
                    for s in self._fallback.parse_sections(html_text, form_type)
                }
            if code in fallback_sections:
                out.append(fallback_sections[code])
        return out


def parse_filing_sections(
    html_text: str,
    form_type: str,
    parser: FilingParser | None = None,
) -> list[ExtractedSection]:
    """Extract canonical filing sections using ``EdgarToolsFilingParser`` by default."""
    active_parser: FilingParser = parser or EdgarToolsFilingParser()
    return active_parser.parse_sections(html_text, form_type)
