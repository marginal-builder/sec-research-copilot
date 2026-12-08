"""Quarter-over-Quarter and Year-over-Year Risk Factor diff engine."""

from __future__ import annotations

import math
import re
from collections import Counter

from sec_research_copilot.contracts.models import (
    RiskClauseChange,
    RiskDiffItem,
    RiskDiffMode,
    RiskDiffReport,
)

_SENSITIVE_DELTA_TERMS = (
    "export control",
    "export-control",
    "sanction",
    "customer concentration",
    "sole-source",
    "sole source",
    "geopolitical",
    "taiwan",
    "tariff",
)

_NO_CHANGE_STUB_RE = re.compile(
    r"(?i)no\s+material\s+changes?\s+(from|to)\s+(the\s+)?risk\s+factors"
)


def _cosine_text(a: str, b: str) -> float:
    ca = Counter(re.findall(r"[a-z0-9]+", a.lower()))
    cb = Counter(re.findall(r"[a-z0-9]+", b.lower()))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb.get(k, 0) for k in ca)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _split_risk_paragraphs(markdown_text: str) -> list[tuple[str, str]]:
    """Split RISK_FACTORS Markdown into ``(heading, paragraph_text)`` pairs."""
    blocks = [b.strip() for b in re.split(r"\n{2,}", markdown_text) if b.strip()]
    current_heading = "General"
    paragraphs: list[tuple[str, str]] = []
    for blk in blocks:
        if blk.startswith("#"):
            first_nl = blk.find("\n")
            if first_nl == -1:
                current_heading = blk.lstrip("# ").strip()
                continue
            current_heading = blk[:first_nl].lstrip("# ").strip()
            blk = blk[first_nl + 1 :].strip()
            if not blk:
                continue
        if re.match(r"(?i)^item\s+(1a|3\.?d)", blk):
            continue
        paragraphs.append((current_heading, blk))
    return paragraphs


def _has_sensitive_delta(prior_text: str, curr_text: str) -> bool:
    pl = prior_text.lower()
    cl = curr_text.lower()
    return any((term in cl) != (term in pl) for term in _SENSITIVE_DELTA_TERMS)


def compute_risk_diff(
    *,
    cik: str,
    ticker: str,
    form_type: str,
    current_accession: str,
    current_markdown: str,
    prior_accession: str | None = None,
    prior_markdown: str | None = None,
    is_fpi: bool = False,
) -> RiskDiffReport:
    """Compute Risk Diff respecting 10-K/20-F annual parity and 3-mode 10-Q logic."""
    base_form = form_type.replace("/A", "").strip().upper()
    if is_fpi and base_form == "6-K":
        return RiskDiffReport(
            cik=cik.zfill(10),
            ticker=ticker,
            current_accession=current_accession,
            prior_accession=prior_accession,
            diff_mode=RiskDiffMode.NOT_APPLICABLE_FPI,
            items=[],
        )

    if base_form == "10-Q" and _NO_CHANGE_STUB_RE.search(current_markdown):
        return RiskDiffReport(
            cik=cik.zfill(10),
            ticker=ticker,
            current_accession=current_accession,
            prior_accession=prior_accession,
            diff_mode=RiskDiffMode.NO_MATERIAL_CHANGE_STUB,
            items=[],
        )

    curr_paras = _split_risk_paragraphs(current_markdown)
    prior_paras = _split_risk_paragraphs(prior_markdown or "")

    if base_form == "10-Q":
        is_full = len(prior_paras) > 0 and len(curr_paras) >= max(3, int(len(prior_paras) * 0.6))
        diff_mode = (
            RiskDiffMode.FULL_RESTATEMENT if is_full else RiskDiffMode.INCREMENTAL_UPDATE
        )
    else:
        diff_mode = RiskDiffMode.FULL_RESTATEMENT

    items: list[RiskDiffItem] = []
    matched_prior: set[int] = set()

    for heading, curr_text in curr_paras:
        best_idx: int | None = None
        best_sim = -1.0
        for p_idx, (p_head, p_text) in enumerate(prior_paras):
            if p_idx in matched_prior:
                continue
            sim = _cosine_text(curr_text, p_text)
            if p_head.lower() == heading.lower():
                sim = min(1.0, sim + 0.05)
            if sim > best_sim:
                best_sim = sim
                best_idx = p_idx

        if best_idx is None or best_sim < 0.45:
            items.append(
                RiskDiffItem(
                    heading=heading,
                    change_type=RiskClauseChange.ADDED,
                    cosine_similarity=None if best_idx is None else round(best_sim, 4),
                    summary=curr_text[:200],
                )
            )
            continue

        matched_prior.add(best_idx)
        _, prior_text = prior_paras[best_idx]
        raw_sim = _cosine_text(curr_text, prior_text)
        if raw_sim < 0.88 or _has_sensitive_delta(prior_text, curr_text):
            change = RiskClauseChange.MATERIAL_MODIFICATION
        else:
            change = RiskClauseChange.UNCHANGED
        items.append(
            RiskDiffItem(
                heading=heading,
                change_type=change,
                cosine_similarity=round(raw_sim, 4),
                summary=curr_text[:200],
            )
        )

    # Suppress false REMOVED alerts during 10-Q INCREMENTAL_UPDATE mode.
    if diff_mode == RiskDiffMode.FULL_RESTATEMENT:
        for p_idx, (p_head, p_text) in enumerate(prior_paras):
            if p_idx not in matched_prior:
                items.append(
                    RiskDiffItem(
                        heading=p_head,
                        change_type=RiskClauseChange.REMOVED,
                        cosine_similarity=None,
                        summary=p_text[:200],
                    )
                )

    return RiskDiffReport(
        cik=cik.zfill(10),
        ticker=ticker,
        current_accession=current_accession,
        prior_accession=prior_accession,
        diff_mode=diff_mode,
        items=items,
    )
