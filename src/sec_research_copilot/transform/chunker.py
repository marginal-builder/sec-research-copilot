"""Table-aware SEC filing chunker with sentence-snapped prose and contextual headers."""

from __future__ import annotations

import re
from datetime import date, datetime

from pydantic import BaseModel

from sec_research_copilot.transform.text_utils import (
    estimate_tokens,
    scrub_sec_page_artifacts,
    split_sec_sentences,
    strip_layout_table_pipes,
)
from sec_research_copilot.transform.text_utils import (
    truncate_at_word_boundary as truncate_at_word_boundary,
)

CHUNKING_VERSION = "v3"


class FilingChunk(BaseModel):
    """Chunk ready for embedding and insertion into ``gold_filing_chunks``."""

    chunk_id: str
    cik: str
    accession_number: str
    form_type: str
    filed_at_utc: datetime
    filing_date: date
    section_code: str
    chunk_index: int
    content_md: str
    token_count: int
    chunking_version: str = CHUNKING_VERSION
    parser_version: str = "fallback_html:v2"


def _is_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    return len(lines) >= 2 and lines[0].startswith("|") and "---" in lines[1]


def _extract_table_preamble(prev_blocks: list[str], section_heading: str) -> str:
    """Extract section heading + table title + units declaration preceding a table."""
    parts: list[str] = [f"Section: {section_heading}"]
    for blk in prev_blocks[-2:]:
        text = " ".join(blk.strip().splitlines()).strip()
        if not text:
            continue
        if (
            len(text) <= 220
            or "in millions" in text.lower()
            or "in thousands" in text.lower()
            or "in billions" in text.lower()
        ):
            parts.append(text)
    return "\n".join(parts)


def _split_oversized_table(
    table_block: str,
    preamble: str,
    max_tokens: int = 1500,
) -> list[str]:
    """Split tables > max_tokens by row groups, repeating preamble + column header."""
    lines = [ln for ln in table_block.strip().splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_block]

    header_row = lines[0]
    sep_row = lines[1]
    data_rows = lines[2:]
    prefix = f"{preamble}\n\n{header_row}\n{sep_row}"
    prefix_tokens = estimate_tokens(prefix)

    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = prefix_tokens

    for row in data_rows:
        row_tokens = estimate_tokens(row)
        if current_rows and current_tokens + row_tokens > max_tokens:
            chunks.append(prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_tokens = prefix_tokens + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        chunks.append(prefix + "\n" + "\n".join(current_rows))
    return chunks


def _chunk_prose(
    prose_text: str,
    target_tokens: int = 500,
    overlap_ratio: float = 0.15,
) -> list[str]:
    """Group prose by SEC-safe sentence boundaries ensuring sentence-complete chunks."""
    scrubbed = scrub_sec_page_artifacts(prose_text)
    raw_sentences = split_sec_sentences(scrubbed, min_len=10)
    if not raw_sentences:
        return []

    # Merge any lowercase continuation fragment into its preceding sentence.
    sentences: list[str] = []
    for sent in raw_sentences:
        s = sent.strip()
        if not s:
            continue
        if sentences and s[0].islower():
            sentences[-1] = f"{sentences[-1]} {s}"
        elif not sentences and s[0].islower():
            continue
        else:
            sentences.append(s)

    # Ensure every sentence ends cleanly with terminal punctuation.
    normalized: list[str] = []
    for s in sentences:
        if s[-1] not in ".!?:\"')":
            s = f"{s}."
        normalized.append(s)
    sentences = normalized

    overlap_budget = max(1, int(target_tokens * overlap_ratio))
    chunks: list[str] = []
    idx = 0

    while idx < len(sentences):
        window: list[str] = []
        tokens = 0
        end_idx = idx
        while end_idx < len(sentences):
            sent = sentences[end_idx]
            sent_tokens = estimate_tokens(sent)
            if window and tokens + sent_tokens > target_tokens:
                break
            window.append(sent)
            tokens += sent_tokens
            end_idx += 1

        chunk_body = " ".join(window).strip()
        if chunk_body and chunk_body[0].islower() and chunks:
            chunks[-1] = f"{chunks[-1]} {chunk_body}"
        elif chunk_body:
            chunks.append(chunk_body)

        if end_idx >= len(sentences):
            break

        # Snap overlap backward by whole sentences without exceeding overlap_budget.
        ov_tokens = 0
        next_idx = end_idx
        while next_idx > idx + 1:
            candidate_tokens = estimate_tokens(sentences[next_idx - 1])
            if ov_tokens + candidate_tokens > overlap_budget:
                break
            ov_tokens += candidate_tokens
            next_idx -= 1
        idx = next_idx if next_idx > idx else end_idx

    return chunks


def chunk_section_markdown(
    *,
    cik: str,
    accession_number: str,
    form_type: str,
    filed_at_utc: datetime,
    filing_date: date,
    section_code: str,
    section_heading: str,
    content_md: str,
    ticker: str | None = None,
    prose_target_tokens: int = 500,
    prose_overlap_ratio: float = 0.15,
    table_max_tokens: int = 1500,
    parser_version: str = "fallback_html:v2",
) -> list[FilingChunk]:
    """Chunk section Markdown with sentence-snapped prose and contextual chunk headers."""
    entity_label = ticker.upper() if ticker else cik.zfill(10)
    header_prefix = (
        f"[{entity_label} | {form_type} | filed {filing_date.isoformat()} | {section_code}]"
    )
    prefix_tokens = estimate_tokens(header_prefix)
    blocks = [b.strip() for b in re.split(r"\n{2,}", content_md) if b.strip()]
    raw_chunks: list[str] = []
    prose_buffer: list[str] = []

    def flush_prose() -> None:
        if prose_buffer:
            raw_chunks.extend(
                _chunk_prose(
                    "\n\n".join(prose_buffer),
                    target_tokens=max(50, prose_target_tokens - prefix_tokens),
                    overlap_ratio=prose_overlap_ratio,
                )
            )
            prose_buffer.clear()

    for i, block in enumerate(blocks):
        if _is_table_block(block):
            flush_prose()
            if estimate_tokens(block) + prefix_tokens <= table_max_tokens:
                raw_chunks.append(block)
            else:
                preamble = _extract_table_preamble(blocks[:i], section_heading)
                raw_chunks.extend(
                    _split_oversized_table(
                        block,
                        preamble,
                        max_tokens=max(100, table_max_tokens - prefix_tokens),
                    )
                )
        else:
            cleaned_block = strip_layout_table_pipes(block)
            if cleaned_block:
                prose_buffer.append(cleaned_block)

    flush_prose()

    out: list[FilingChunk] = []
    for idx, text in enumerate(raw_chunks):
        contextualized = f"{header_prefix}\n{text}"
        out.append(
            FilingChunk(
                chunk_id=f"{accession_number}#{section_code}#{idx:04d}",
                cik=cik.zfill(10),
                accession_number=accession_number,
                form_type=form_type,
                filed_at_utc=filed_at_utc,
                filing_date=filing_date,
                section_code=section_code,
                chunk_index=idx,
                content_md=contextualized,
                token_count=estimate_tokens(contextualized),
                parser_version=parser_version,
            )
        )
    return out
