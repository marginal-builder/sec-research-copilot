"""Offline Phase 2 supply-chain edge extractor with canonical CIK & span verification."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from sec_research_copilot.contracts.models import UniverseIssuer
from sec_research_copilot.rag.verifier import extract_best_supporting_span
from sec_research_copilot.transform.text_utils import split_sec_sentences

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
    "outsourcing partners",
    "vendors",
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
_CORP_SUFFIX_RE = re.compile(
    r"(?i),?\s+\b(incorporated|inc\.?|corporation|corp\.?|company|co\.?|"
    r"limited|ltd\.?|n\.v\.?|plc|holdings|platforms|mfg\.?)\b\.?$"
)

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
_DIRECTIONAL_RELATION_RULES: tuple[tuple[re.Pattern[str], RelationType], ...] = (
    (
        re.compile(
            r"(?i)\b(euv|lithography|etch|deposition|wafer\s+fab\s+equipment|"
            r"semiconductor\s+equipment)\b"
        ),
        "EQUIPMENT_SUPPLIER_TO",
    ),
    (
        re.compile(
            r"(?i)\b(cowos|advanced\s+packaging|osat|assembly\s+and\s+test|chip\s+packaging)\b"
        ),
        "PACKAGING_PARTNER_OF",
    ),
    (
        re.compile(
            r"(?i)\b(foundry|wafer\s+fabrication|fabricat(?:e|ed|es|ing)|3nm|5nm)\b"
        ),
        "MANUFACTURES_FOR",
    ),
)


@dataclass(frozen=True)
class EdgeKey:
    """Typed canonical key for bitemporal supply-chain edges."""

    source_cik: str
    target_cik: str
    relation_type: RelationType

    def storage_id(self, source_accession: str, extractor_version: str = EXTRACTOR_VERSION) -> str:
        """Build deterministic primary key including ``source_accession`` and version."""
        return (
            f"{self.source_cik}:{self.target_cik}:{self.relation_type}:"
            f"{source_accession}:{extractor_version}"
        )


class SupplyChainEdge(BaseModel):
    """Canonical 3-timestamp bitemporal edge matching ``gold_supply_chain_edges``."""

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
    valid_from: date | None = None
    valid_to: date | None = None
    extracted_at_utc: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    source_chunk_id: str
    evidence_span: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extractor_version: str = EXTRACTOR_VERSION
    corroborated: bool = False
    disclosure_count: int = 1


def _classify_directional_relation(sentence: str) -> RelationType:
    for pattern, rel_type in _DIRECTIONAL_RELATION_RULES:
        if pattern.search(sentence):
            return rel_type
    return "SUPPLIES_TO"


def build_issuer_alias_index(issuers: Sequence[UniverseIssuer]) -> dict[str, UniverseIssuer]:
    """Build normalized lowercase alias -> ``UniverseIssuer`` lookup map from universe/dim."""
    index: dict[str, UniverseIssuer] = {}
    for issuer in issuers:
        index[issuer.ticker.lower()] = issuer
        full = issuer.legal_name.strip().lower()
        index[full] = issuer
        short = _CORP_SUFFIX_RE.sub("", full).strip(" ,.")
        # Strip chained corporate suffixes (e.g. "Taiwan Semiconductor Mfg. Co.")
        short = _CORP_SUFFIX_RE.sub("", short).strip(" ,.")
        if short and len(short) >= 2:
            index[short] = issuer
        for alias in issuer.aliases:
            norm = alias.strip().lower()
            if norm:
                index[norm] = issuer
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


def _find_governed_mentions(
    sentence: str,
    *,
    disclosing_cik: str,
    alias_index: Mapping[str, UniverseIssuer],
) -> list[UniverseIssuer]:
    """Find distinct governed counterparties mentioned in ``sentence`` via stoplist check."""
    found: dict[str, UniverseIssuer] = {}
    for alias in sorted(alias_index.keys(), key=len, reverse=True):
        candidate_issuer = alias_index[alias]
        if candidate_issuer.cik == disclosing_cik or candidate_issuer.cik in found:
            continue
        if alias == candidate_issuer.ticker.lower() and len(alias) <= 4:
            match = re.search(rf"\b{re.escape(candidate_issuer.ticker)}\b", sentence)
        else:
            match = re.search(rf"(?i)\b{re.escape(alias)}\b", sentence)
        if not match:
            continue
        resolved = resolve_entity_alias(match.group(0), alias_index)
        if resolved is not None and resolved.cik != disclosing_cik:
            found[resolved.cik] = resolved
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
    extractor_version: str = EXTRACTOR_VERSION,
) -> list[SupplyChainEdge]:
    """Extract entailment-verified, canonically polarized edges from one filing chunk."""
    edges: list[SupplyChainEdge] = []
    seen_ids: set[str] = set()
    body = chunk_text.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()

    for sent in split_sec_sentences(body, min_len=20):
        direction: Literal["upstream", "downstream", "symmetric"] | None = None
        rel_type: RelationType = "SUPPLIES_TO"

        if _COMPETES_RE.search(sent):
            direction = "symmetric"
            rel_type = "COMPETES_WITH"
        elif _UPSTREAM_RE.search(sent):
            direction = "upstream"
            rel_type = _classify_directional_relation(sent)
        elif _DOWNSTREAM_RE.search(sent):
            direction = "downstream"
            rel_type = _classify_directional_relation(sent)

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

        extracted_ts = datetime.now(tz=UTC)
        for counterparty in mentions:
            src, tgt, canon_rel = normalize_edge_polarity(
                disclosing=disclosing_issuer,
                counterparty=counterparty,
                relation_type=rel_type,
                direction_from_disclosing=direction,
            )
            if src.cik == tgt.cik:
                continue
            key = EdgeKey(
                source_cik=src.cik,
                target_cik=tgt.cik,
                relation_type=canon_rel,
            )
            edge_id = key.storage_id(accession_number, extractor_version)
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
                    valid_from=filed_at_utc.date(),
                    extracted_at_utc=extracted_ts,
                    source_chunk_id=chunk_id,
                    evidence_span=best_span,
                    confidence=min(1.0, round(max(0.5, score), 4)),
                    extractor_version=extractor_version,
                )
            )
    return edges
