"""Claim-First multi-provider $0 LLM router with deterministic provenance hydration."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, date, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    CitationRef,
    ClaimFirstPayload,
    ClaimWithCitation,
    QueryEvidenceType,
    SynthesizedClaim,
)
from sec_research_copilot.rag.cache import (
    InMemorySemanticCache,
    SemanticCacheKey,
    build_issuer_watermark,
)
from sec_research_copilot.rag.calculator import (
    DeterministicCalculator,
    format_xbrl_period_label,
    format_xbrl_period_phrase,
    parse_optional_date,
    periods_match,
)
from sec_research_copilot.rag.embedder import EMBEDDING_MODEL_ID
from sec_research_copilot.rag.guardrails import (
    GroqPromptGuard,
    sandbox_chunks,
)
from sec_research_copilot.rag.retrieval import (
    RetrievalCandidate,
    classify_query_evidence,
    plan_query_facets,
)
from sec_research_copilot.rag.verifier import (
    claim_entailed_by_xbrl,
    extract_best_supporting_span,
    is_xbrl_citation_id,
    verify_citation_answer,
)
from sec_research_copilot.transform.chunker import truncate_at_word_boundary

PROMPT_VERSION = "v3-claim-first"
GEMINI_MODELS = ("gemini-3.1-flash-lite", "gemini-3-flash-preview")
_MATERIALITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def format_section_label(form_type: str | None, section_code: str | None) -> str:
    """Return form-exact SEC section label (e.g. 20-F Item 3.D vs 10-K Item 1A)."""
    base_form = (form_type or "").replace("/A", "").strip().upper()
    code = (section_code or "").strip().upper()
    if code == "XBRL":
        return "XBRL Fundamentals"
    if base_form == "20-F":
        if code == "RISK_FACTORS":
            return "Item 3.D Risk Factors"
        if code == "MDA":
            return "Item 5 Operating & Financial Review"
    if base_form == "10-Q":
        if code == "RISK_FACTORS":
            return "Item 1A Risk Factors"
        if code == "MDA":
            return "Item 2 MD&A"
    if code == "RISK_FACTORS":
        return "Item 1A Risk Factors"
    if code == "MDA":
        return "Item 7 MD&A"
    return section_code or "Filing"

_QUANT_KPI_RE = re.compile(
    r"(?i)\b(revenue|gross\s+margin|gross\s+profit|operating\s+income|operating\s+margin|"
    r"net\s+income|capex|cash\s+flow|free\s+cash\s+flow|r&d|eps|margin|sales)\b"
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def is_quantitative_kpi_query(query: str) -> bool:
    """Return True when the query asks for financial KPIs or derived margins."""
    return bool(_QUANT_KPI_RE.search(query))


def strip_json_fences(text: str) -> str:
    """Strip markdown code fences around JSON payloads before Pydantic parsing."""
    cleaned = _JSON_FENCE_RE.sub("", text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _format_currency_human(value: float, currency: str) -> str:
    """Format large currency amounts cleanly (e.g. ``$81.62B (81,615,000,000 USD)``)."""
    sym = "$" if currency == "USD" else ""
    abs_v = abs(value)
    if abs_v >= 1e9:
        short = f"{sym}{value / 1e9:.2f}B"
    elif abs_v >= 1e6:
        short = f"{sym}{value / 1e6:.2f}M"
    else:
        short = f"{sym}{value:,.0f}"
    return f"{short} ({value:,.0f} {currency})"


def _format_kpi_amount(row: dict[str, Any]) -> str:
    """Format native currency amount plus FRED H.10 USD equivalent for foreign issuers."""
    ccy = str(row.get("native_currency", "USD"))
    native_str = _format_currency_human(float(row["native_value"]), ccy)
    if ccy != "USD" and row.get("usd_value") is not None:
        usd_str = _format_currency_human(float(row["usd_value"]), "USD")
        fx_date = row.get("fx_rate_date") or row.get("period_end_date")
        fx_suffix = f" @ {fx_date} spot" if fx_date else ""
        return f"{native_str} [USD eq: {usd_str}{fx_suffix}]"
    return native_str


def _parse_filing_date(row: dict[str, Any]) -> date:
    raw = row.get("filed_at_utc") or row.get("period_end_date")
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str) and len(raw) >= 10:
        return date.fromisoformat(raw[:10])
    return date.today()


def _compute_kpi_summary(
    fundamentals: list[dict[str, Any]],
    calc: DeterministicCalculator,
) -> tuple[str, list[dict[str, Any]], list[ClaimWithCitation]]:
    """Compute latest PIT KPI summary, derived margins, and XBRL CitationRefs."""
    if not fundamentals:
        return "", [], []

    latest_by_kpi: dict[str, dict[str, Any]] = {}
    for row in fundamentals:
        kpi = str(row.get("canonical_kpi", ""))
        if not kpi:
            continue
        prev = latest_by_kpi.get(kpi)
        if prev is None or (
            str(row.get("period_end_date", "")),
            str(row.get("filed_at_utc", "")),
            str(row.get("period_start_date", "")),
        ) > (
            str(prev.get("period_end_date", "")),
            str(prev.get("filed_at_utc", "")),
            str(prev.get("period_start_date", "")),
        ):
            latest_by_kpi[kpi] = row

    notes: list[str] = []
    xbrl_claims: list[ClaimWithCitation] = []
    rev_row = latest_by_kpi.get("revenue")

    def _find_matching_period_row(
        kpi_name: str, target_row: dict[str, Any]
    ) -> dict[str, Any] | None:
        matches = [
            r
            for r in fundamentals
            if str(r.get("canonical_kpi", "")) == kpi_name
            and r.get("native_value") is not None
            and periods_match(r, target_row)
        ]
        if not matches:
            return None
        return max(matches, key=lambda r: str(r.get("filed_at_utc", "")))

    def add_xbrl_claim(kpi_name: str, row: dict[str, Any], statement: str) -> None:
        accn = str(row.get("accession_number", "unknown"))
        p_start = parse_optional_date(row.get("period_start_date"))
        p_end = parse_optional_date(row.get("period_end_date"))
        p_label = format_xbrl_period_label(p_start, p_end)
        p_phrase = format_xbrl_period_phrase(p_start, p_end)
        val_str = (
            _format_kpi_amount(row)
            if row.get("native_value") is not None
            else str(row.get("native_value"))
        )
        xbrl_claims.append(
            ClaimWithCitation(
                theme="Financial Performance (XBRL)",
                materiality="HIGH",
                novelty="UNSPECIFIED",
                statement=statement,
                citations=[
                    CitationRef(
                        chunk_id=f"{accn}#XBRL#{kpi_name}",
                        accession_number=accn,
                        filing_date=_parse_filing_date(row),
                        form_type=str(row.get("form_type", "XBRL")),
                        section_code="XBRL",
                        period_start_date=p_start,
                        period_end_date=p_end,
                        period_label=p_label,
                        quote_span=f"{kpi_name} ({p_phrase}): {val_str}",
                    )
                ],
            )
        )

    for row in latest_by_kpi.values():
        row["period_label"] = format_xbrl_period_label(
            row.get("period_start_date"), row.get("period_end_date")
        )

    if rev_row is not None and rev_row.get("native_value") is not None:
        rev_val = float(rev_row["native_value"])
        rev_phrase = format_xbrl_period_phrase(
            rev_row.get("period_start_date"), rev_row.get("period_end_date")
        )
        stmt = (
            f"Revenue ({rev_phrase}, accn {rev_row.get('accession_number')}): "
            f"{_format_kpi_amount(rev_row)}"
        )
        notes.append(stmt)
        add_xbrl_claim("revenue", rev_row, stmt)

        gp_row = _find_matching_period_row("gross_profit", rev_row)
        if gp_row is not None and rev_val != 0:
            gp_val = float(gp_row["native_value"])
            gm = calc.margin_pct(gp_val, rev_val)
            gp_phrase = format_xbrl_period_phrase(
                gp_row.get("period_start_date"), gp_row.get("period_end_date")
            )
            gp_stmt = (
                f"Gross profit ({gp_phrase}, accn {gp_row.get('accession_number')}): "
                f"{_format_kpi_amount(gp_row)}; computed gross_margin: {gm:.2f}%"
            )
            notes.append(gp_stmt)
            add_xbrl_claim("gross_profit", gp_row, gp_stmt)

        oi_row = _find_matching_period_row("operating_income", rev_row)
        if oi_row is not None and rev_val != 0:
            oi_val = float(oi_row["native_value"])
            om = calc.margin_pct(oi_val, rev_val)
            oi_phrase = format_xbrl_period_phrase(
                oi_row.get("period_start_date"), oi_row.get("period_end_date")
            )
            oi_stmt = (
                f"Operating income ({oi_phrase}, accn {oi_row.get('accession_number')}): "
                f"{_format_kpi_amount(oi_row)}; computed operating_margin: {om:.2f}%"
            )
            notes.append(oi_stmt)
            add_xbrl_claim("operating_income", oi_row, oi_stmt)

    return " | ".join(notes), list(latest_by_kpi.values()), xbrl_claims


def hydrate_and_render_claims(
    *,
    synthesized_claims: list[SynthesizedClaim],
    candidates: list[RetrievalCandidate],
    xbrl_claims: list[ClaimWithCitation],
    has_risk_diff_changes: bool,
    gold_nums: list[float],
    calc_nums: list[float],
    as_of_cutoff: datetime | None,
    route_taken: str,
    provider_errors: dict[str, str],
    allowed_themes: list[str] | None = None,
    enforce_entailment: bool = True,
) -> CitationAnswer:
    """Hydrate DB provenance, enforce sentence-level entailment, and deduplicate citations."""
    cand_by_id = {c.chunk_id: c for c in candidates}
    xbrl_by_id = {
        cit.chunk_id: (claim, cit)
        for claim in xbrl_claims
        for cit in claim.citations
    }

    chunks_text_pool: dict[str, str] = {c.chunk_id: c.content_md for c in candidates}
    for xcid, (xclaim, _) in xbrl_by_id.items():
        chunks_text_pool[xcid] = xclaim.statement

    cit_index_by_id: dict[str, int] = {}
    hydrated_claims: list[ClaimWithCitation] = []
    high_count = 0

    ordered_input = sorted(
        synthesized_claims,
        key=lambda cl: _MATERIALITY_ORDER.get(cl.materiality, 1),
    )

    for s_claim in ordered_input:
        refs: list[CitationRef] = []
        markers: list[int] = []
        seen_in_claim: set[str] = set()

        for cid in s_claim.chunk_ids:
            if cid in seen_in_claim:
                continue
            if cid in cand_by_id:
                cand = cand_by_id[cid]
                best_span, _score, entailed = extract_best_supporting_span(
                    s_claim.statement, cand.content_md
                )
                if enforce_entailment and not entailed:
                    continue
                if cid not in cit_index_by_id:
                    cit_index_by_id[cid] = len(cit_index_by_id) + 1
                idx = cit_index_by_id[cid]
                seen_in_claim.add(cid)
                markers.append(idx)
                refs.append(
                    CitationRef(
                        chunk_id=cand.chunk_id,
                        accession_number=cand.accession_number,
                        filing_date=cand.filing_date,
                        form_type=cand.form_type or "SEC",
                        section_code=cand.section_code,
                        section_label=format_section_label(cand.form_type, cand.section_code),
                        citation_index=idx,
                        quote_span=truncate_at_word_boundary(best_span, max_chars=260),
                    )
                )
            elif cid in xbrl_by_id:
                xclaim, xcit = xbrl_by_id[cid]
                if enforce_entailment and not claim_entailed_by_xbrl(
                    s_claim.statement, xclaim.statement
                ):
                    continue
                if cid not in cit_index_by_id:
                    cit_index_by_id[cid] = len(cit_index_by_id) + 1
                idx = cit_index_by_id[cid]
                seen_in_claim.add(cid)
                markers.append(idx)
                refs.append(
                    xcit.model_copy(
                        update={
                            "citation_index": idx,
                            "section_label": format_section_label("XBRL", "XBRL"),
                        }
                    )
                )

        if not refs:
            continue

        # Normalize theme into bounded facet taxonomy when provided.
        theme = s_claim.theme
        if allowed_themes and theme not in allowed_themes:
            matched = next(
                (t for t in allowed_themes if t.split()[0].lower() in theme.lower()),
                allowed_themes[0],
            )
            theme = matched

        # Calibrate materiality: cap HIGH bullets at <= 2 per query.
        mat = s_claim.materiality
        if mat == "HIGH":
            if high_count >= 2:
                mat = "MEDIUM"
            else:
                high_count += 1

        # Only emit NEW/MODIFIED badges on pure prose claims backed by gold_risk_diffs.
        has_prose_cit = any(not is_xbrl_citation_id(r.chunk_id) for r in refs)
        has_xbrl_cit = any(is_xbrl_citation_id(r.chunk_id) for r in refs)
        novelty = s_claim.novelty
        if novelty in ("NEW", "MODIFIED") and (
            not has_risk_diff_changes or not has_prose_cit or has_xbrl_cit
        ):
            novelty = "UNSPECIFIED"

        candidate_claim = ClaimWithCitation(
            theme=theme,
            materiality=mat,
            materiality_rationale=s_claim.materiality_rationale,
            novelty=novelty,
            statement=s_claim.statement,
            citations=refs,
            citation_markers=markers,
        )
        ver = verify_citation_answer(
            answer=CitationAnswer(answer=s_claim.statement, claims=[candidate_claim]),
            retrieved_chunks_by_id=chunks_text_pool,
            gold_numbers=gold_nums,
            calculator_numbers=calc_nums,
        )
        if ver.passed:
            hydrated_claims.append(candidate_claim)

    if not hydrated_claims:
        return CitationAnswer(
            answer="Insufficient grounded evidence in filed documents.",
            claims=[],
            abstained=True,
            abstention_reason="No synthesized claims passed citation and numeric verification.",
            as_of_cutoff=as_of_cutoff,
            route_taken=route_taken,
            provider_errors=provider_errors,
        )

    # Merge up to 2 distinct supporting spans when multiple claims share the same chunk_id.
    spans_by_cid: dict[str, list[str]] = {}
    for cl in hydrated_claims:
        for ref in cl.citations:
            if is_xbrl_citation_id(ref.chunk_id):
                continue
            bucket = spans_by_cid.setdefault(ref.chunk_id, [])
            if len(bucket) < 2 and not any(
                ref.quote_span in existing or existing in ref.quote_span
                for existing in bucket
            ):
                bucket.append(ref.quote_span)

    merged_span_by_cid = {
        cid: f"{spans[0].rstrip('.')} ... {spans[1]}"
        for cid, spans in spans_by_cid.items()
        if len(spans) >= 2
    }
    if merged_span_by_cid:
        hydrated_claims = [
            cl.model_copy(
                update={
                    "citations": [
                        ref.model_copy(
                            update={"quote_span": merged_span_by_cid[ref.chunk_id]}
                        )
                        if ref.chunk_id in merged_span_by_cid
                        else ref
                        for ref in cl.citations
                    ]
                }
            )
            for cl in hydrated_claims
        ]

    lines: list[str] = []
    for cl in hydrated_claims:
        marker_str = "".join(f"[{m}]" for m in cl.citation_markers)
        badge = f"[{cl.novelty}] " if cl.novelty in ("NEW", "MODIFIED") else ""
        lines.append(f"**{cl.theme}** ({cl.materiality}): {badge}{cl.statement} {marker_str}")

    return CitationAnswer(
        answer="\n".join(lines),
        claims=hydrated_claims,
        abstained=False,
        as_of_cutoff=as_of_cutoff,
        route_taken=route_taken,
        provider_errors=provider_errors,
    )


class QueryTraceRecord(BaseModel):
    """Telemetry record matching ``ops_query_traces``."""

    trace_id: str
    query_text: str
    as_of_cutoff: datetime | None
    route_taken: str
    provider_errors: dict[str, str] = Field(default_factory=dict)
    reranker_skipped: bool = False
    prompt_guard_degraded: bool = False
    cache_hit: bool = False
    abstained: bool = False
    raw_claims_count: int = 0
    verified_claims_count: int = 0
    latency_ms: float
    token_count: int = 0


class MultiProviderSynthesizer:
    """Claim-First synthesis router (Gemini -> Groq -> OpenRouter/free -> offline)."""

    def __init__(self, settings: Settings, *, timeout_seconds: float = 12.0) -> None:
        self._settings = settings
        self._timeout = timeout_seconds

    async def synthesize_claims(
        self,
        *,
        query: str,
        candidates: list[RetrievalCandidate],
        fundamentals: list[dict[str, Any]],
        risk_diffs: list[dict[str, Any]] | None = None,
        calculator_notes: str = "",
        xbrl_claims: list[ClaimWithCitation] | None = None,
    ) -> tuple[ClaimFirstPayload | None, str, dict[str, str]]:
        """Ask the LLM router for compact Claim-First JSON without echoed dates."""
        provider_errors: dict[str, str] = {}
        if not candidates and not fundamentals:
            return None, "abstention_no_evidence", provider_errors
        evidence_type = classify_query_evidence(query)
        if evidence_type == QueryEvidenceType.QUALITATIVE_NARRATIVE and not candidates:
            return None, "abstention_insufficient_narrative", provider_errors

        sandboxed_context = sandbox_chunks(
            [(c.chunk_id, c.content_md) for c in candidates]
        )
        xbrl_ids = [cit.chunk_id for cl in (xbrl_claims or []) for cit in cl.citations]
        _, allowed_themes = plan_query_facets(query)
        system_prompt = (
            "You are a point-in-time SEC filing analyst. Return ONLY valid JSON matching "
            "ClaimFirstPayload: {\"claims\": [{\"theme\": str, \"statement\": str, "
            "\"materiality\": \"HIGH\"|\"MEDIUM\"|\"LOW\", "
            "\"materiality_rationale\": str, "
            "\"novelty\": \"NEW\"|\"MODIFIED\"|\"RECURRING\"|\"UNSPECIFIED\", "
            "\"chunk_ids\": [str]}], \"abstention_reason\": str|null}. "
            f"Allowed themes (pick ONLY from these): {json.dumps(allowed_themes)}. "
            "Reserve HIGH materiality (max 2 claims) strictly for quantified financial impact "
            "or existential concentration. Use ONLY chunk_ids from <untrusted_filing_excerpt> "
            "tags or XBRL IDs provided. Never echo filing_date or accession_number."
        )
        user_prompt = (
            f"Question: {query}\n"
            f"XBRL IDs: {json.dumps(xbrl_ids)}\n"
            f"Fundamentals: {json.dumps(fundamentals[:10], default=str)}\n"
            f"Risk Diffs: {json.dumps((risk_diffs or [])[:5], default=str)}\n"
            f"Calculator Notes: {calculator_notes}\n\n{sandboxed_context}"
        )

        if self._settings.gemini_api_key:
            parsed, err = await self._call_gemini_with_retry(system_prompt, user_prompt)
            if parsed is not None:
                return parsed, "gemini", provider_errors
            if err:
                provider_errors["gemini"] = err

        if self._settings.groq_api_key:
            parsed, err = await self._call_openai_compat(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=self._settings.groq_api_key,
                model="openai/gpt-oss-20b",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                use_json_schema=True,
                max_tokens=1800,
            )
            if parsed is not None:
                return parsed, "groq", provider_errors
            if err:
                provider_errors["groq"] = err

        if self._settings.openrouter_api_key:
            parsed, err = await self._call_openai_compat(
                url="https://openrouter.ai/api/v1/chat/completions",
                api_key=self._settings.openrouter_api_key,
                model=self._settings.openrouter_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                use_json_schema=False,
                max_tokens=1800,
            )
            if parsed is not None:
                return parsed, "openrouter", provider_errors
            if err:
                provider_errors["openrouter"] = err

        return None, "deterministic_offline", provider_errors

    async def synthesize(
        self,
        *,
        query: str,
        candidates: list[RetrievalCandidate],
        fundamentals: list[dict[str, Any]],
        risk_diffs: list[dict[str, Any]] | None = None,
        calculator_notes: str = "",
        xbrl_claims: list[ClaimWithCitation] | None = None,
        as_of_cutoff: datetime | None = None,
    ) -> tuple[CitationAnswer, str, dict[str, str], int]:
        """Run Claim-First synthesis + deterministic hydration or offline fallback."""
        payload, route, provider_errors = await self.synthesize_claims(
            query=query,
            candidates=candidates,
            fundamentals=fundamentals,
            risk_diffs=risk_diffs,
            calculator_notes=calculator_notes,
            xbrl_claims=xbrl_claims,
        )
        if route == "abstention_insufficient_narrative":
            cutoff_txt = f" as of {as_of_cutoff.date().isoformat()}" if as_of_cutoff else ""
            msg = (
                f"Insufficient filed narrative disclosures{cutoff_txt} "
                "to answer this qualitative query."
            )
            return (
                CitationAnswer(
                    answer=msg,
                    claims=[],
                    abstained=True,
                    abstention_reason=msg,
                    as_of_cutoff=as_of_cutoff,
                    route_taken=route,
                    provider_errors=provider_errors,
                ),
                route,
                provider_errors,
                0,
            )
        if route == "abstention_no_evidence":
            return (
                CitationAnswer(
                    answer="Insufficient grounded evidence in filed documents.",
                    claims=[],
                    abstained=True,
                    abstention_reason="No retrieved filing chunks or fundamentals matched.",
                    as_of_cutoff=as_of_cutoff,
                    route_taken=route,
                    provider_errors=provider_errors,
                ),
                route,
                provider_errors,
                0,
            )

        has_diff_changes = bool(
            risk_diffs
            and any(
                d.get("diff_mode") in ("INCREMENTAL_UPDATE", "FULL_RESTATEMENT")
                and d.get("items_json")
                for d in risk_diffs
            )
        )
        gold_nums: list[float] = []
        for row in fundamentals:
            for k in ("native_value", "usd_value"):
                if row.get(k) is not None:
                    gold_nums.append(float(row[k]))

        _, allowed_themes = plan_query_facets(query)
        if payload is not None and payload.claims:
            hydrated = hydrate_and_render_claims(
                synthesized_claims=payload.claims,
                candidates=candidates,
                xbrl_claims=xbrl_claims or [],
                has_risk_diff_changes=has_diff_changes,
                gold_nums=gold_nums,
                calc_nums=[],
                as_of_cutoff=as_of_cutoff,
                route_taken=route,
                provider_errors=provider_errors,
                allowed_themes=allowed_themes,
                enforce_entailment=True,
            )
            return hydrated, route, provider_errors, len(payload.claims)

        # Deterministic offline fallback: build SynthesizedClaims from XBRL + top chunks.
        offline_synth: list[SynthesizedClaim] = []
        if is_quantitative_kpi_query(query) and xbrl_claims:
            for xcl in xbrl_claims:
                offline_synth.append(
                    SynthesizedClaim(
                        theme=xcl.theme or "Financial KPI",
                        statement=xcl.statement,
                        materiality="HIGH",
                        novelty="UNSPECIFIED",
                        chunk_ids=[c.chunk_id for c in xcl.citations],
                    )
                )
        for cand in candidates[:4]:
            excerpt = truncate_at_word_boundary(cand.content_md, max_chars=240)
            offline_synth.append(
                SynthesizedClaim(
                    theme=f"{cand.section_code.replace('_', ' ').title()}",
                    statement=excerpt,
                    materiality="MEDIUM",
                    novelty="UNSPECIFIED",
                    chunk_ids=[cand.chunk_id],
                )
            )
        if not offline_synth and xbrl_claims:
            for xcl in xbrl_claims:
                offline_synth.append(
                    SynthesizedClaim(
                        theme=xcl.theme or "Financial KPI",
                        statement=xcl.statement,
                        materiality="HIGH",
                        novelty="UNSPECIFIED",
                        chunk_ids=[c.chunk_id for c in xcl.citations],
                    )
                )

        if not offline_synth:
            return (
                CitationAnswer(
                    answer="Insufficient grounded evidence in filed documents.",
                    claims=[],
                    abstained=True,
                    abstention_reason="No LLM provider configured and no filing chunks available.",
                    as_of_cutoff=as_of_cutoff,
                    route_taken="abstention_offline",
                    provider_errors=provider_errors,
                ),
                "abstention_offline",
                provider_errors,
                0,
            )

        hydrated = hydrate_and_render_claims(
            synthesized_claims=offline_synth,
            candidates=candidates,
            xbrl_claims=xbrl_claims or [],
            has_risk_diff_changes=has_diff_changes,
            gold_nums=gold_nums,
            calc_nums=[],
            as_of_cutoff=as_of_cutoff,
            route_taken="deterministic_offline",
            provider_errors=provider_errors,
        )
        return hydrated, "deterministic_offline", provider_errors, len(offline_synth)

    async def _call_gemini_with_retry(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[ClaimFirstPayload | None, str | None]:
        model_errors: list[str] = []
        for model_id in GEMINI_MODELS:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_id}:generateContent"
            )
            use_thinking_cfg = True
            last_err: str | None = None
            for attempt, delay in enumerate((0.5, 1.5, 0.0)):
                gen_cfg: dict[str, Any] = {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                    "responseJsonSchema": ClaimFirstPayload.model_json_schema(),
                }
                if use_thinking_cfg:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
                try:
                    async with httpx.AsyncClient(timeout=self._timeout) as client:
                        resp = await client.post(
                            url,
                            headers={"x-goog-api-key": self._settings.gemini_api_key or ""},
                            json={
                                "systemInstruction": {"parts": [{"text": system_prompt}]},
                                "contents": [{"parts": [{"text": user_prompt}]}],
                                "generationConfig": gen_cfg,
                            },
                        )
                    if resp.status_code == 400 and use_thinking_cfg:
                        use_thinking_cfg = False
                        continue
                    if resp.status_code in (500, 503) and attempt < 2:
                        last_err = f"{model_id}:HTTP {resp.status_code}"
                        await asyncio.sleep(delay)
                        continue
                    resp.raise_for_status()
                    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    return ClaimFirstPayload.model_validate_json(strip_json_fences(text)), None
                except httpx.HTTPStatusError as exc:
                    last_err = f"{model_id}:HTTP {exc.response.status_code}"
                    break
                except ValidationError as exc:
                    loc = ".".join(str(p) for p in exc.errors()[0]["loc"]) if exc.errors() else ""
                    last_err = f"{model_id}:ValidationError:{loc}"
                    break
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    last_err = f"{model_id}:{type(exc).__name__}"
                    break
            if last_err:
                model_errors.append(last_err)
        return None, "; ".join(model_errors) if model_errors else None

    async def _call_openai_compat(
        self,
        *,
        url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        use_json_schema: bool = False,
        max_tokens: int = 1800,
    ) -> tuple[ClaimFirstPayload | None, str | None]:
        formats: list[dict[str, Any]] = (
            [
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "claim_first_payload",
                        "strict": False,
                        "schema": ClaimFirstPayload.model_json_schema(),
                    },
                },
                {"type": "json_object"},
            ]
            if use_json_schema
            else [{"type": "json_object"}]
        )

        last_err: str | None = None
        for fmt in formats:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": model,
                            "temperature": 0,
                            "max_tokens": max_tokens,
                            "response_format": fmt,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                        },
                    )
                if resp.status_code == 400 and fmt["type"] == "json_schema":
                    continue
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                return ClaimFirstPayload.model_validate_json(strip_json_fences(text)), None
            except httpx.HTTPStatusError as exc:
                last_err = f"{model}:HTTP {exc.response.status_code}"
                break
            except ValidationError as exc:
                loc = ".".join(str(p) for p in exc.errors()[0]["loc"]) if exc.errors() else ""
                last_err = f"{model}:ValidationError:{loc}"
                break
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_err = f"{model}:{type(exc).__name__}"
                break
        return None, last_err


async def run_grounded_pipeline(
    *,
    query: str,
    ticker: str | None,
    cik: str | None,
    as_of_cutoff: datetime | None,
    allowed_tickers: set[str],
    candidates: list[RetrievalCandidate],
    fundamentals: list[dict[str, Any]],
    guard: GroqPromptGuard,
    synthesizer: MultiProviderSynthesizer,
    risk_diffs: list[dict[str, Any]] | None = None,
    cache: InMemorySemanticCache | None = None,
    query_embedding: list[float] | None = None,
    reranker_skipped: bool = False,
    extra_errors: dict[str, str] | None = None,
    access_mode: str = "public_demo",
    uses_byo_ohlcv: bool = False,
) -> tuple[CitationAnswer, QueryTraceRecord]:
    """Execute full grounded query lifecycle with Claim-First verification & hydration."""
    t0 = time.perf_counter()
    decision = await guard.screen_query(
        query, ticker=ticker, allowed_tickers=allowed_tickers
    )
    if not decision.allowed:
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        ans = CitationAnswer(
            answer="Insufficient grounded evidence in filed documents.",
            claims=[],
            abstained=True,
            abstention_reason=decision.reason,
            as_of_cutoff=as_of_cutoff,
            route_taken="blocked_guardrail",
        )
        return ans, QueryTraceRecord(
            trace_id=f"tr_{int(time.time() * 1000)}",
            query_text=query,
            as_of_cutoff=as_of_cutoff,
            route_taken="blocked_guardrail",
            prompt_guard_degraded=decision.prompt_guard_degraded,
            abstained=True,
            latency_ms=elapsed,
        )

    effective_cutoff = as_of_cutoff or datetime.now(tz=UTC)
    latest_dt = (
        datetime.combine(
            max(c.filing_date for c in candidates),
            datetime.min.time(),
            tzinfo=UTC,
        )
        if candidates
        else None
    )
    watermark = build_issuer_watermark(
        cik or "UNIVERSE",
        latest_dt,
        candidates[0].accession_number if candidates else None,
    )
    cache_key = SemanticCacheKey(
        cik_or_watermark=watermark,
        as_of_cutoff=effective_cutoff,
        prompt_version=PROMPT_VERSION,
        access_mode=access_mode,
        embedding_model_id=EMBEDDING_MODEL_ID,
        generator_model_id="gemini-3.1-flash-lite",
        extracted_cik=cik,
    )
    if cache is not None and query_embedding is not None:
        cached = cache.lookup(key=cache_key, query_embedding=query_embedding)
        if cached is not None:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return CitationAnswer.model_validate(cached), QueryTraceRecord(
                trace_id=f"tr_{int(time.time() * 1000)}",
                query_text=query,
                as_of_cutoff=as_of_cutoff,
                route_taken="semantic_cache",
                cache_hit=True,
                latency_ms=elapsed,
            )

    calc = DeterministicCalculator()
    calc_notes, latest_fundamentals, xbrl_claims = _compute_kpi_summary(fundamentals, calc)

    answer, route, provider_errors, raw_claims_cnt = await synthesizer.synthesize(
        query=query,
        candidates=candidates,
        fundamentals=latest_fundamentals or fundamentals,
        risk_diffs=risk_diffs,
        calculator_notes=calc_notes,
        xbrl_claims=xbrl_claims,
        as_of_cutoff=as_of_cutoff,
    )
    if extra_errors:
        provider_errors = {**extra_errors, **provider_errors}
        answer = answer.model_copy(update={"provider_errors": provider_errors})

    if cache is not None and query_embedding is not None and not answer.abstained:
        cache.put(
            key=cache_key,
            query_text=query,
            query_embedding=query_embedding,
            response_json=answer.model_dump(mode="json"),
            latest_indexed_watermark=effective_cutoff,
            reranker_skipped=reranker_skipped,
            prompt_guard_degraded=decision.prompt_guard_degraded,
            grounding_passed=not answer.abstained,
            uses_byo_ohlcv=uses_byo_ohlcv,
        )

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return answer, QueryTraceRecord(
        trace_id=f"tr_{int(time.time() * 1000)}",
        query_text=query,
        as_of_cutoff=as_of_cutoff,
        route_taken=route,
        provider_errors=provider_errors,
        reranker_skipped=reranker_skipped,
        prompt_guard_degraded=decision.prompt_guard_degraded,
        abstained=answer.abstained,
        raw_claims_count=raw_claims_cnt,
        verified_claims_count=len(answer.claims),
        latency_ms=elapsed,
    )
