"""Offline Phase 2 supply-chain edge extractor with canonical CIK & span verification."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from sec_research_copilot.contracts.models import UniverseIssuer
from sec_research_copilot.rag.verifier import extract_best_supporting_span

EXTRACTOR_VERSION = "graph_v1"

RelationType = Literal[
    "SUPPLIES_TO",
    "MANUFACTURES_FOR",
    "EQUIPMENT_SUPPLIER_TO",
    "PACKAGING_PARTNER_OF",
    "COMPETES_WITH",
]

GENERIC_ENTITY_STOPLIST = frozenset({
    "customer a",
    "customer b",
    "customer c",
    "a major foundry",
    "major foundry",
    "certain suppliers",
    "third-party suppliers",
    "third party suppliers",
    "third-party foundries",
    "sole source supplier",
    "sole-source supplier",
    "single source supplier",
    "key supplier",
    "primary supplier",
    "foundries",
    "customers",
    "competitors",
    "suppliers",
})

_GENERIC_PLACEHOLDER_RE = re.compile(r"(?i)^(?:customer|supplier|vendor|foundry)\s+[a-z0-9]$")
_ABBR_DOT_RE = re.compile(r"(?i)\b(U\.S|U\.K|Inc|Corp|Co|Ltd|No|e\.g|i\.e)\.")
_CORP_SUFFIX_RE = re.compile(
    r"(?i),?\s+\b(incorporated|inc\.?|corporation|corp\.?|company|co\.?|"
    r"limited|ltd\.?|n\.v\.?|plc|holdings|platforms)\b\.?$"
)

_COMMON_TICKER_ALIASES: dict[str, tuple[str, ...]] = {
    "TSM": ("tsmc", "taiwan semiconductor", "taiwan semiconductor manufacturing"),
    "NVDA": ("nvidia",),
    "ASML": ("asml",),
    "AMAT": ("applied materials",),
    "LRCX": ("lam research",),
    "MU": ("micron", "micron technology"),
    "INTC": ("intel",),
    "AMD": ("amd", "advanced micro devices"),
    "AVGO": ("broadcom",),
    "QCOM": ("qualcomm",),
    "MSFT": ("microsoft",),
    "AAPL": ("apple",),
    "AMZN": ("amazon", "aws"),
    "GOOGL": ("alphabet", "google"),
    "META": ("meta", "facebook"),
}

_COMPETES_RE = re.compile(r"(?i)\b(compete[sd]?\s+(?:with|against)|competitors?\s+include)\b")
_UPSTREAM_RE = re.compile(
    r"(?i)\b(rely\s+on|depends?\s+on|procure[sd]?\s+from|source[sd]?\s+from|"
    r"purchase[sd]?\s+from|manufactured\s+by|fabricated\s+by|supplied\s+by|"
    r"foundr(?:y|ies)\s+partner)\b"
)
_DOWNSTREAM_RE = re.compile(
    r"(?i)\b(we\s+(?:supply|manufacture|fabricate|sell|ship|deliver)\s+(?:to|for)|"
    r"accounted\s+for\s+\d+%?\s+of\s+(?:our\s+)?(?:total\s+)?(?:net\s+)?(?:revenue|sales)|"
    r"largest\s+customer)\b"
)
_EQUIPMENT_RE = re.compile(
    r"(?i)\b(euv|lithography|etch|deposition|wafer\s+fab\s+equipment|semiconductor\s+equipment)\b"
)
_PACKAGING_RE = re.compile(
    r"(?i)\b(cowos|advanced\s+packaging|osat|assembly\s+and\s+test|chip\s+packaging)\b"
)
_FOUNDRY_RE = re.compile(r"(?i)\b(foundry|wafer\s+fabrication|fabricat(?:e|ed|es|ing)|3nm|5nm)\b")


class SupplyChainEdge(BaseModel):
    """Canonical bitemporal edge matching ``gold_supply_chain_edges``."""

    edge_id: str
    source_cik: str = Field(..., pattern=r"^\d{10}$")
    target_cik: str = Field(..., pattern=r"^\d{10}$")
    source_ticker: str
    target_ticker: str
    disclosing_cik: str = Field(..., pattern=r"^\d{10}$")
    relation_type: RelationType
    source_accession: str
    form_type: str
    filed_at_utc: datetime
    source_chunk_id: str
    evidence_span: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extractor_version: str = EXTRACTOR_VERSION


def build_issuer_alias_index(issuers: Sequence[UniverseIssuer]) -> dict[str, UniverseIssuer]:
    """Build normalized lowercase alias -> ``UniverseIssuer`` lookup map."""
    index: dict[str, UniverseIssuer] = {}
    for issuer in issuers:
        index[issuer.ticker.lower()] = issuer
        full = issuer.legal_name.strip().lower()
        index[full] = issuer
        short = _CORP_SUFFIX_RE.sub("", full).strip(" ,.")
        if short and len(short) >= 2:
            index[short] = issuer
        for alias in _COMMON_TICKER_ALIASES.get(issuer.ticker.upper(), ()):
            index[alias] = issuer
    return index


def resolve_entity_alias(
    mention: str,
    alias_index: Mapping[str, UniverseIssuer],
) -> UniverseIssuer | None:
    """Resolve an entity mention to a governed issuer, rejecting generic placeholders."""
    cleaned = " ".join(mention.strip().lower().split()).strip(" ,.;:()[]{}\"'")
    if not cleaned or cleaned in GENERIC_ENTITY_STOPLIST:
        return None
    if _GENERIC_PLACEHOLDER_RE.match(cleaned):
        return None
    if cleaned in alias_index:
        return alias_index[cleaned]
    stripped = _CORP_SUFFIX_RE.sub("", cleaned).strip(" ,.")
    if stripped in GENERIC_ENTITY_STOPLIST or _GENERIC_PLACEHOLDER_RE.match(stripped):
        return None
    return alias_index.get(stripped)


def normalize_edge_polarity(
    *,
    disclosing: UniverseIssuer,
    counterparty: UniverseIssuer,
    relation_type: RelationType,
    direction_from_disclosing: Literal["upstream", "downstream", "symmetric"],
) -> tuple[UniverseIssuer, UniverseIssuer, RelationType]:
    """Normalize edge direction to upstream -> downstream (or LEAST/GREATEST for COMPETES_WITH)."""
    if relation_type == "COMPETES_WITH" or direction_from_disclosing == "symmetric":
        if disclosing.cik <= counterparty.cik:
            return disclosing, counterparty, "COMPETES_WITH"
        return counterparty, disclosing, "COMPETES_WITH"
    if direction_from_disclosing == "upstream":
        return counterparty, disclosing, relation_type
    return disclosing, counterparty, relation_type


def _split_sentences_abbr_safe(text: str) -> list[str]:
    body = text.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()
    protected = _ABBR_DOT_RE.sub(lambda m: m.group(0)[:-1] + "\x00", body)
    return [
        s.replace("\x00", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", protected)
        if len(s.strip()) >= 20
    ]


def _find_governed_mentions(
    sentence: str,
    *,
    disclosing_cik: str,
    alias_index: Mapping[str, UniverseIssuer],
) -> list[UniverseIssuer]:
    """Find distinct governed counterparties mentioned in ``sentence``."""
    found: dict[str, UniverseIssuer] = {}
    # Check longest aliases first so "taiwan semiconductor" beats shorter tokens
    for alias in sorted(alias_index.keys(), key=len, reverse=True):
        issuer = alias_index[alias]
        if issuer.cik == disclosing_cik or issuer.cik in found:
            continue
        # Require uppercase match for 2-4 char ticker aliases to avoid common English words
        if alias == issuer.ticker.lower() and len(alias) <= 4:
            if re.search(rf"\b{re.escape(issuer.ticker)}\b", sentence):
                found[issuer.cik] = issuer
        elif re.search(rf"(?i)\b{re.escape(alias)}\b", sentence):
            found[issuer.cik] = issuer
    return list(found.values())


def extract_edges_from_chunk(
    *,
    chunk_id: str,
    disclosing_issuer: UniverseIssuer,
    accession_number: str,
    form_type: str,
    filed_at_utc: datetime,
    chunk_text: str,
    alias_index: Mapping[str, UniverseIssuer],
) -> list[SupplyChainEdge]:
    """Extract entailment-verified, canonically polarized edges from one filing chunk."""
    edges: list[SupplyChainEdge] = []
    seen_ids: set[str] = set()

    for sent in _split_sentences_abbr_safe(chunk_text):
        direction: Literal["upstream", "downstream", "symmetric"] | None = None
        rel_type: RelationType = "SUPPLIES_TO"

        if _COMPETES_RE.search(sent):
            direction = "symmetric"
            rel_type = "COMPETES_WITH"
        elif _UPSTREAM_RE.search(sent):
            direction = "upstream"
            if _EQUIPMENT_RE.search(sent):
                rel_type = "EQUIPMENT_SUPPLIER_TO"
            elif _PACKAGING_RE.search(sent):
                rel_type = "PACKAGING_PARTNER_OF"
            elif _FOUNDRY_RE.search(sent):
                rel_type = "MANUFACTURES_FOR"
            else:
                rel_type = "SUPPLIES_TO"
        elif _DOWNSTREAM_RE.search(sent):
            direction = "downstream"
            if _EQUIPMENT_RE.search(sent):
                rel_type = "EQUIPMENT_SUPPLIER_TO"
            elif _PACKAGING_RE.search(sent):
                rel_type = "PACKAGING_PARTNER_OF"
            elif _FOUNDRY_RE.search(sent):
                rel_type = "MANUFACTURES_FOR"
            else:
                rel_type = "SUPPLIES_TO"

        if direction is None:
            continue

        mentions = _find_governed_mentions(
            sent, disclosing_cik=disclosing_issuer.cik, alias_index=alias_index
        )
        if not mentions:
            continue

        best_span, score, entailed = extract_best_supporting_span(sent, chunk_text)
        if not entailed:
            continue

        for counterparty in mentions:
            src, tgt, canon_rel = normalize_edge_polarity(
                disclosing=disclosing_issuer,
                counterparty=counterparty,
                relation_type=rel_type,
                direction_from_disclosing=direction,
            )
            if src.cik == tgt.cik:
                continue
            edge_id = f"{src.cik}:{tgt.cik}:{canon_rel}:{accession_number}"
            if edge_id in seen_ids:
                continue
            seen_ids.add(edge_id)
            edges.append(
                SupplyChainEdge(
                    edge_id=edge_id,
                    source_cik=src.cik,
                    target_cik=tgt.cik,
                    source_ticker=src.ticker,
                    target_ticker=tgt.ticker,
                    disclosing_cik=disclosing_issuer.cik,
                    relation_type=canon_rel,
                    source_accession=accession_number,
                    form_type=form_type,
                    filed_at_utc=filed_at_utc,
                    source_chunk_id=chunk_id,
                    evidence_span=best_span,
                    confidence=min(1.0, round(max(0.5, score), 4)),
                )
            )
    return edges
