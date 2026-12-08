"""Table-aware SEC filing chunker (500-token prose / 15% overlap; <=1,500-token tables)."""

from __future__ import annotations

import math
import re
from datetime import date, datetime

from pydantic import BaseModel

CHUNKING_VERSION = "v1"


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


def estimate_tokens(text: str) -> int:
    """Deterministic zero-RAM token count estimate (~1.3 tokens per whitespace word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, math.ceil(len(words) * 1.3))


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
    words = prose_text.split()
    if not words:
        return []
    max_words = max(1, int(target_tokens / 1.3))
    overlap_words = max(1, int(max_words * overlap_ratio))
    step = max(1, max_words - overlap_words)

    out: list[str] = []
    idx = 0
    while idx < len(words):
        window = words[idx : idx + max_words]
        out.append(" ".join(window))
        if idx + max_words >= len(words):
            break
        idx += step
    return out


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
    prose_target_tokens: int = 500,
    prose_overlap_ratio: float = 0.15,
    table_max_tokens: int = 1500,
) -> list[FilingChunk]:
    """Chunk section Markdown keeping tables atomic <= 1,500 tokens and splitting larger tables."""
    blocks = [b.strip() for b in re.split(r"\n{2,}", content_md) if b.strip()]
    raw_chunks: list[str] = []
    prose_buffer: list[str] = []

    def flush_prose() -> None:
        if prose_buffer:
            raw_chunks.extend(
                _chunk_prose(
                    "\n\n".join(prose_buffer),
                    target_tokens=prose_target_tokens,
                    overlap_ratio=prose_overlap_ratio,
                )
            )
            prose_buffer.clear()

    for i, block in enumerate(blocks):
        if _is_table_block(block):
            flush_prose()
            if estimate_tokens(block) <= table_max_tokens:
                raw_chunks.append(block)
            else:
                preamble = _extract_table_preamble(blocks[:i], section_heading)
                raw_chunks.extend(
                    _split_oversized_table(block, preamble, max_tokens=table_max_tokens)
                )
        else:
            prose_buffer.append(block)

    flush_prose()

    return [
        FilingChunk(
            chunk_id=f"{accession_number}#{section_code}#{idx:04d}",
            cik=cik.zfill(10),
            accession_number=accession_number,
            form_type=form_type,
            filed_at_utc=filed_at_utc,
            filing_date=filing_date,
            section_code=section_code,
            chunk_index=idx,
            content_md=text,
            token_count=estimate_tokens(text),
        )
        for idx, text in enumerate(raw_chunks)
    ]
