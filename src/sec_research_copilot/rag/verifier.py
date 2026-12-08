"""Deterministic citation & numeric grounding verifier."""

from __future__ import annotations

import re

from pydantic import BaseModel

from sec_research_copilot.contracts.models import CitationAnswer

_SCALE_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "thousands": 1e3,
    "m": 1e6,
    "million": 1e6,
    "millions": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "billions": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}

# Structural/regulatory tokens exempted from numeric grounding checks.
_EXEMPT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Za-z0-9\-]+#[A-Z_]+#\d{4}\b"),  # chunk_id
    re.compile(r"\b\d{10}-\d{2}-\d{6}\b"),  # accession number
    re.compile(r"(?i)\b(10-[KQ](?:/A)?|20-F(?:/A)?|6-K(?:/A)?|8-K(?:/A)?)\b"),
    re.compile(r"(?i)\bItem\s+\d+[A-Z]?(?:\.[A-Z])?\b"),
    re.compile(r"(?i)\bASC\s+\d+\b"),
    re.compile(r"(?i)\b(FY\d{2,4}|Q[1-4])\b"),
    re.compile(r"\b(19|20)\d{2}\b"),  # calendar years
)

_NUMBER_RE = re.compile(
    r"(?P<paren>\(\s*\$?\s*(?P<pval>\d[\d,]*(?:\.\d+)?)\s*\))"
    r"|(?P<signed>(?P<sign>-)?\$?\s*(?P<val>\d[\d,]*(?:\.\d+)?))"
    r"(?:\s*(?P<pct>%)|\s+(?P<unit>thousands?|millions?|billions?|trillions?)"
    r"|(?P<suffix>[KMBT]|bn)\b)?",
    re.IGNORECASE,
)


class ExtractedNumber(BaseModel):
    """Number parsed from text with percentage/ratio hint."""

    value: float
    is_percent_or_ratio: bool = False


class VerificationResult(BaseModel):
    """Outcome of citation and numeric grounding verification."""

    passed: bool
    invalid_chunk_ids: list[str] = []
    ungrounded_numbers: list[float] = []


def _strip_exempt_tokens(text: str) -> str:
    cleaned = text
    for pat in _EXEMPT_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def detect_table_scale(text: str) -> float:
    """Detect SEC table-header unit multipliers (``in thousands`` / ``millions`` / ``billions``)."""
    lower = text.lower()
    if "in billions" in lower or "($ in billions)" in lower:
        return 1e9
    if "in millions" in lower or "($ in millions)" in lower:
        return 1e6
    if "in thousands" in lower or "($ in thousands)" in lower:
        return 1e3
    return 1.0


def extract_numbers(text: str, *, apply_table_scale: bool = False) -> list[ExtractedNumber]:
    """Extract numeric values, handling accounting parentheses ``(1,245)`` and suffixes."""
    cleaned = _strip_exempt_tokens(text)
    table_scale = detect_table_scale(text) if apply_table_scale else 1.0
    out: list[ExtractedNumber] = []

    for m in _NUMBER_RE.finditer(cleaned):
        if m.group("pval") is not None:
            raw = float(m.group("pval").replace(",", ""))
            val = -raw
            is_pct = False
            suffix = None
        else:
            raw = float(m.group("val").replace(",", ""))
            val = -raw if m.group("sign") == "-" else raw
            is_pct = m.group("pct") == "%"
            suffix = (m.group("unit") or m.group("suffix") or "").lower() or None

        if suffix and suffix in _SCALE_MULTIPLIERS:
            out.append(
                ExtractedNumber(
                    value=val * _SCALE_MULTIPLIERS[suffix], is_percent_or_ratio=is_pct
                )
            )
        else:
            out.append(ExtractedNumber(value=val, is_percent_or_ratio=is_pct))
            if apply_table_scale and table_scale != 1.0 and not is_pct:
                out.append(
                    ExtractedNumber(value=val * table_scale, is_percent_or_ratio=False)
                )
    return out


def numbers_match(
    claimed: float,
    grounded: float,
    *,
    is_percent_or_ratio: bool = False,
    rel_tol: float = 0.005,
    abs_tol_pct: float = 0.05,
) -> bool:
    """Verify numeric match with strict sign matching and hybrid ±0.5% / ±0.05 tolerance."""
    if claimed == 0.0 and grounded == 0.0:
        return True
    if claimed == 0.0 or grounded == 0.0:
        return abs(claimed - grounded) <= (abs_tol_pct if is_percent_or_ratio else 0.0)
    # Strict sign matching
    if (claimed < 0) != (grounded < 0):
        return False
    if abs(claimed - grounded) <= rel_tol * abs(grounded):
        return True
    if is_percent_or_ratio and abs(claimed - grounded) <= abs_tol_pct:
        return True
    return False


def verify_citation_answer(
    *,
    answer: CitationAnswer,
    retrieved_chunks_by_id: dict[str, str],
    gold_numbers: list[float] | None = None,
    calculator_numbers: list[float] | None = None,
) -> VerificationResult:
    """Verify every cited chunk_id exists and every numeric claim is grounded."""
    invalid_cids: list[str] = []
    grounded_pool: list[float] = list(gold_numbers or []) + list(calculator_numbers or [])

    for chunk_text in retrieved_chunks_by_id.values():
        for parsed in extract_numbers(chunk_text, apply_table_scale=True):
            grounded_pool.append(parsed.value)

    ungrounded: list[float] = []
    for claim in answer.claims:
        for cit in claim.citations:
            if cit.chunk_id not in retrieved_chunks_by_id:
                invalid_cids.append(cit.chunk_id)

        for num in extract_numbers(claim.statement, apply_table_scale=False):
            if not any(
                numbers_match(
                    num.value,
                    g,
                    is_percent_or_ratio=num.is_percent_or_ratio,
                )
                for g in grounded_pool
            ):
                ungrounded.append(num.value)

    return VerificationResult(
        passed=not invalid_cids and not ungrounded,
        invalid_chunk_ids=invalid_cids,
        ungrounded_numbers=ungrounded,
    )
