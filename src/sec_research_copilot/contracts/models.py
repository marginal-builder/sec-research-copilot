"""Core domain contracts, point-in-time cutoff normalization, and universe loader."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


def normalize_as_of_cutoff(as_of: date | datetime | str | None) -> datetime | None:
    """Normalize a date-only or datetime As-Of Cutoff to UTC.

    Date-only inputs (e.g. ``2026-02-20``) normalize to ``23:59:59Z`` so filings
    accepted anytime on that UTC calendar day are included.
    """
    if as_of is None:
        return None
    if isinstance(as_of, str):
        stripped = as_of.strip()
        if len(stripped) == 10:
            parsed_date = date.fromisoformat(stripped)
            return datetime(
                parsed_date.year, parsed_date.month, parsed_date.day, 23, 59, 59, tzinfo=UTC
            )
        parsed_dt = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
        if parsed_dt.tzinfo is None:
            return parsed_dt.replace(tzinfo=UTC)
        return parsed_dt.astimezone(UTC)
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None:
            return as_of.replace(tzinfo=UTC)
        return as_of.astimezone(UTC)
    return datetime(as_of.year, as_of.month, as_of.day, 23, 59, 59, tzinfo=UTC)


def sanitize_form_for_path(form_type: str) -> str:
    """Sanitize SEC form types for Hive-style object paths (e.g. ``10-K/A`` -> ``10-K_A``)."""
    return form_type.strip().replace("/", "_")


class UniverseIssuer(BaseModel):
    """Canonical Issuer entry from ``config/universe.yaml``."""

    cik: str = Field(..., pattern=r"^\d{10}$")
    legal_name: str
    ticker: str
    security_type: Literal["COMMON", "ADR", "NY_REGISTRY_SHARE"]
    supply_chain_layer: str
    domicile_country: str = "United States"
    sector_role: str = ""
    forms: list[str]
    xbrl_taxonomy: Literal["us-gaap", "ifrs-full"]
    native_currency: str
    verify_scale_in_filing: bool = False
    aliases: list[str] = Field(default_factory=list)

    @field_validator("cik", mode="before")
    @classmethod
    def pad_cik(cls, value: str | int) -> str:
        return str(value).strip().zfill(10)


def load_universe(path: Path = Path("config/universe.yaml")) -> list[UniverseIssuer]:
    """Load and validate the versioned supply-chain issuer universe."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [UniverseIssuer.model_validate(item) for item in raw["issuers"]]


class QueryEvidenceType(StrEnum):
    """Evidence requirement classification for a user query."""

    QUANTITATIVE_ONLY = "QUANTITATIVE_ONLY"
    QUALITATIVE_NARRATIVE = "QUALITATIVE_NARRATIVE"
    HYBRID = "HYBRID"


class CitationRef(BaseModel):
    """Verbatim filing chunk citation bound to an accession number."""

    chunk_id: str
    accession_number: str
    filing_date: date
    quote_span: str
    form_type: str | None = None
    section_code: str | None = None
    section_label: str | None = None
    period_of_report: str | None = None
    period_start_date: date | None = None
    period_end_date: date | None = None
    period_label: str | None = None
    citation_index: int | None = None
    full_text: str | None = None


class ClaimWithCitation(BaseModel):
    """Single factual statement paired with at least one verbatim citation."""

    statement: str
    citations: list[CitationRef] = Field(min_length=1)
    theme: str | None = None
    materiality: Literal["HIGH", "MEDIUM", "LOW"] | None = None
    materiality_rationale: str | None = None
    novelty: Literal["NEW", "MODIFIED", "RECURRING", "UNSPECIFIED"] | None = None
    citation_markers: list[int] = Field(default_factory=list)


class SynthesizedClaim(BaseModel):
    """Compact Claim-First LLM output item (provenance hydrated deterministically from DB)."""

    theme: str
    statement: str
    materiality: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM"
    materiality_rationale: str | None = None
    novelty: Literal["NEW", "MODIFIED", "RECURRING", "UNSPECIFIED"] = "UNSPECIFIED"
    chunk_ids: list[str] = Field(min_length=1)


class ClaimFirstPayload(BaseModel):
    """Claim-First structured output contract returned by LLM providers."""

    claims: list[SynthesizedClaim] = Field(default_factory=list)
    abstention_reason: str | None = None


class CitationAnswer(BaseModel):
    """Grounded research response contract returned by REST, MCP, and A2A."""

    answer: str
    claims: list[ClaimWithCitation] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    as_of_cutoff: datetime | None = None
    route_taken: str | None = None
    provider_errors: dict[str, str] = Field(default_factory=dict)
    verifier_passed: bool = True
    verifier_status: Literal["PASS", "PARTIAL", "FAIL"] = "PASS"
    cache_hit: bool = False
    cache_tier: Literal["L1_HIT", "L3_HIT", "MISS"] = "MISS"
    retrieval_mode: Literal["hybrid", "degraded_lexical", "none"] = "hybrid"
    retrieval_degraded: bool = False
    uncovered_facets: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    compliance_notice: str = "Research only, not investment advice."


class QueryTraceRecord(BaseModel):
    """Telemetry record persisted to ``ops_query_traces`` (zero PII/secrets)."""

    trace_id: str
    query_text: str
    as_of_cutoff: datetime | None = None
    route_taken: str
    provider_errors: dict[str, str] = Field(default_factory=dict)
    reranker_skipped: bool = False
    prompt_guard_degraded: bool = False
    cache_hit: bool = False
    abstained: bool = False
    raw_claims_count: int = 0
    verified_claims_count: int = 0
    latency_ms: float = 0.0
    token_count: int = 0


class RiskDiffMode(StrEnum):
    """Comparison mode for Risk Factor diffs."""

    NO_MATERIAL_CHANGE_STUB = "NO_MATERIAL_CHANGE_STUB"
    INCREMENTAL_UPDATE = "INCREMENTAL_UPDATE"
    FULL_RESTATEMENT = "FULL_RESTATEMENT"
    NOT_APPLICABLE_FPI = "NOT_APPLICABLE_FPI"


class RiskClauseChange(StrEnum):
    """Clause-level classification in a Risk Diff."""

    ADDED = "ADDED"
    REMOVED = "REMOVED"
    MATERIAL_MODIFICATION = "MATERIAL_MODIFICATION"
    UNCHANGED = "UNCHANGED"


class RiskDiffItem(BaseModel):
    """Single aligned risk-factor paragraph delta."""

    heading: str
    change_type: RiskClauseChange
    cosine_similarity: float | None = None
    summary: str


class RiskDiffReport(BaseModel):
    """Structured Quarter-over-Quarter or Year-over-Year Risk Diff."""

    cik: str = Field(..., pattern=r"^\d{10}$")
    ticker: str
    current_accession: str
    prior_accession: str | None = None
    diff_mode: RiskDiffMode
    items: list[RiskDiffItem] = Field(default_factory=list)
