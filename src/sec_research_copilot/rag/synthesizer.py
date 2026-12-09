"""Claim-First multi-provider $0 LLM router with deterministic provenance hydration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import ValidationError

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    CitationRef,
    ClaimFirstPayload,
    ClaimWithCitation,
    QueryEvidenceType,
    QueryTraceRecord,
    SynthesizedClaim,
)
from sec_research_copilot.rag.cache import (
    PIPELINE_FINGERPRINT,
    InMemorySemanticCache,
    SemanticCacheKey,
    build_issuer_watermark,
    should_write_cache,
)
from sec_research_copilot.rag.calculator import (
    DeterministicCalculator,
    compute_kpi_summary,
)
from sec_research_copilot.rag.embedder import EMBEDDING_MODEL_ID
from sec_research_copilot.rag.guardrails import (
    GroqPromptGuard,
    sandbox_chunks,
)
from sec_research_copilot.rag.retrieval import (
    RetrievalCandidate,
    classify_query_evidence,
    extract_fiscal_period_and_kpi,
    is_executive_brief_query,
    is_quantitative_kpi_query,
    plan_query_facets,
)
from sec_research_copilot.rag.verifier import (
    claim_entailed_by_xbrl,
    deduplicate_answer_citations,
    extract_best_supporting_span,
    extract_ungrounded_entities,
    gate_claim_novelty,
    is_xbrl_citation_id,
    verify_citation_answer,
)
from sec_research_copilot.transform.text_utils import (
    estimate_tokens,
    repair_soft_line_wraps,
    split_sec_sentences,
    truncate_at_word_boundary,
)

if TYPE_CHECKING:
    from sec_research_copilot.storage.research_store import ResearchStore

PROMPT_VERSION = "v5-deterministic"
CORPUS_VERSION = "v3"
_compute_kpi_summary = compute_kpi_summary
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

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def strip_json_fences(text: str | None) -> str:
    """Strip markdown code fences around JSON payloads before Pydantic parsing."""
    if not text:
        return "{}"
    cleaned = _JSON_FENCE_RE.sub("", text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _select_candidates_within_budget(
    candidates: list[RetrievalCandidate],
    *,
    max_tokens: int,
) -> list[RetrievalCandidate]:
    """Pack retrieval candidates up to ``max_tokens`` so provider limits are never exceeded."""
    selected: list[RetrievalCandidate] = []
    used = 0
    for cand in candidates:
        toks = estimate_tokens(cand.content_md)
        if selected and used + toks > max_tokens:
            break
        selected.append(cand)
        used += toks
    return selected


def _infer_period_of_report(form_type: str | None, filing_date: Any) -> str | None:
    """Infer concise period-of-report label (e.g. ``FY2025``) for annual SEC filings."""
    base = (form_type or "").replace("/A", "").strip().upper()
    if base in ("10-K", "20-F") and hasattr(filing_date, "year") and hasattr(filing_date, "month"):
        fy = filing_date.year - 1 if filing_date.month <= 5 else filing_date.year
        return f"FY{fy}"
    return None


def _clean_offline_excerpt(content_md: str, max_chars: int = 280) -> str:
    """Strip ``[TICKER | ...]`` header and snap to complete non-boilerplate sentences."""
    body = content_md.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()
    body = repair_soft_line_wraps(body)
    sents = [
        s.strip()
        for s in split_sec_sentences(body, min_len=25)
        if not s.strip().startswith("|")
        and "not applicable" not in s.lower()
        and not s.strip().lower().startswith(("reasons for the offer", "capitalization and"))
    ]
    if sents:
        out = sents[0]
        if len(out) < 120 and len(sents) > 1 and len(out) + 1 + len(sents[1]) <= max_chars:
            out = f"{out} {sents[1]}"
        return out if len(out) <= max_chars else truncate_at_word_boundary(out, max_chars=max_chars)
    return truncate_at_word_boundary(body, max_chars=max_chars)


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
    risk_diffs: list[dict[str, Any]] | None = None,
    requested_fiscal_period: str | None = None,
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
                        period_of_report=_infer_period_of_report(cand.form_type, cand.filing_date),
                        citation_index=idx,
                        quote_span=truncate_at_word_boundary(best_span, max_chars=520),
                        full_text=cand.content_md,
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

        candidate_claim = gate_claim_novelty(
            ClaimWithCitation(
                theme=theme,
                materiality=mat,
                materiality_rationale=s_claim.materiality_rationale,
                novelty=novelty,
                statement=s_claim.statement,
                citations=refs,
                citation_markers=markers,
            ),
            risk_diffs,
        )
        ver = verify_citation_answer(
            answer=CitationAnswer(answer=s_claim.statement, claims=[candidate_claim]),
            retrieved_chunks_by_id=chunks_text_pool,
            gold_numbers=gold_nums,
            calculator_numbers=calc_nums,
            requested_fiscal_period=requested_fiscal_period,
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

    return deduplicate_answer_citations(
        CitationAnswer(
            answer="\n".join(lines),
            claims=hydrated_claims,
            abstained=False,
            as_of_cutoff=as_of_cutoff,
            route_taken=route_taken,
            provider_errors=provider_errors,
        )
    )


class MultiProviderSynthesizer:
    """Claim-First synthesis router (Gemini -> Groq -> OpenRouter/free -> offline)."""

    def __init__(self, settings: Settings, *, timeout_seconds: float = 10.0) -> None:
        self._settings = settings
        self._timeout = timeout_seconds

    def _build_prompts(
        self,
        *,
        query: str,
        candidates: list[RetrievalCandidate],
        fundamentals: list[dict[str, Any]],
        risk_diffs: list[dict[str, Any]] | None,
        calculator_notes: str,
        xbrl_claims: list[ClaimWithCitation] | None,
        token_budget: int,
    ) -> tuple[str, str]:
        budgeted = _select_candidates_within_budget(candidates, max_tokens=token_budget)
        sandboxed_context = sandbox_chunks(
            [(c.chunk_id, c.content_md) for c in budgeted]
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
            "or existential concentration; never tag core XBRL KPI summaries as LOW. "
            "Preserve exact quantified figures from cited chunks in your claim prose. "
            "STRICT ENTITY GROUNDING: Base each claim strictly on its cited chunk_ids. "
            "Every country/region, product/chip, regulator, calendar Month+YYYY, "
            "group code (e.g. D:5, D5), or supply-chain noun (e.g. foundries, testing, "
            "Taiwan, South Korea, EUV, CoWoS) in a claim MUST appear verbatim inside the "
            "cited <untrusted_filing_excerpt> chunk(s). Never paraphrase 'suppliers' as "
            "'foundries', never add 'D:5' unless verbatim in that chunk, never convert "
            "'second quarter' into 'April', and never add unlisted example countries. "
            "When citing multiple XBRL metrics in one claim, include ALL matching XBRL IDs. "
            "Use ONLY chunk_ids from <untrusted_filing_excerpt> tags or XBRL IDs provided. "
            "Never echo filing_date or accession_number."
        )
        user_prompt = (
            f"Question: {query}\n"
            f"XBRL IDs: {json.dumps(xbrl_ids)}\n"
            f"Fundamentals: {json.dumps(fundamentals[:10], default=str)}\n"
            f"Risk Diffs: {json.dumps((risk_diffs or [])[:5], default=str)}\n"
            f"Calculator Notes: {calculator_notes}\n\n{sandboxed_context}"
        )
        return system_prompt, user_prompt

    async def synthesize_claims(
        self,
        *,
        query: str,
        candidates: list[RetrievalCandidate],
        fundamentals: list[dict[str, Any]],
        risk_diffs: list[dict[str, Any]] | None = None,
        calculator_notes: str = "",
        xbrl_claims: list[ClaimWithCitation] | None = None,
        deadline: float | None = None,
    ) -> tuple[ClaimFirstPayload | None, str, dict[str, str]]:
        """Ask the LLM router for compact Claim-First JSON without echoed dates."""
        eff_deadline = deadline if deadline is not None else (time.monotonic() + 42.0)
        provider_errors: dict[str, str] = {}
        if not candidates and not fundamentals:
            return None, "abstention_no_evidence", provider_errors
        evidence_type = classify_query_evidence(query)
        if evidence_type == QueryEvidenceType.QUALITATIVE_NARRATIVE and not candidates:
            return None, "abstention_insufficient_narrative", provider_errors

        if self._settings.gemini_api_key and time.monotonic() < eff_deadline:
            sys_p, usr_p = self._build_prompts(
                query=query,
                candidates=candidates,
                fundamentals=fundamentals,
                risk_diffs=risk_diffs,
                calculator_notes=calculator_notes,
                xbrl_claims=xbrl_claims,
                token_budget=16_000,
            )
            parsed, err = await self._call_gemini_with_retry(sys_p, usr_p)
            if parsed is not None:
                return parsed, "gemini", provider_errors
            if err:
                provider_errors["gemini"] = err

        if self._settings.groq_api_key and time.monotonic() < eff_deadline:
            sys_p, usr_p = self._build_prompts(
                query=query,
                candidates=candidates,
                fundamentals=fundamentals[:4],
                risk_diffs=None,
                calculator_notes=calculator_notes[:600],
                xbrl_claims=xbrl_claims,
                token_budget=1_200,
            )
            parsed, err = await self._call_openai_compat(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=self._settings.groq_api_key,
                model="openai/gpt-oss-20b",
                system_prompt=sys_p,
                user_prompt=usr_p,
                use_json_schema=True,
                max_tokens=1200,
            )
            if parsed is not None:
                return parsed, "groq", provider_errors
            if err:
                provider_errors["groq"] = err

        if self._settings.openrouter_api_key and time.monotonic() < eff_deadline:
            sys_p, usr_p = self._build_prompts(
                query=query,
                candidates=candidates,
                fundamentals=fundamentals,
                risk_diffs=risk_diffs,
                calculator_notes=calculator_notes,
                xbrl_claims=xbrl_claims,
                token_budget=6_000,
            )
            parsed, err = await self._call_openai_compat(
                url="https://openrouter.ai/api/v1/chat/completions",
                api_key=self._settings.openrouter_api_key,
                model=self._settings.openrouter_model,
                system_prompt=sys_p,
                user_prompt=usr_p,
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
        calc_nums: list[float] | None = None,
        requested_fiscal_period: str | None = None,
    ) -> tuple[CitationAnswer, str, dict[str, str], int]:
        """Run Claim-First synthesis + deterministic hydration or offline fallback."""
        eff_deadline = time.monotonic() + 42.0
        payload, route, provider_errors = await self.synthesize_claims(
            query=query,
            candidates=candidates,
            fundamentals=fundamentals,
            risk_diffs=risk_diffs,
            calculator_notes=calculator_notes,
            xbrl_claims=xbrl_claims,
            deadline=eff_deadline,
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
                calc_nums=list(calc_nums or []),
                as_of_cutoff=as_of_cutoff,
                route_taken=route,
                provider_errors=provider_errors,
                allowed_themes=allowed_themes,
                enforce_entailment=True,
                risk_diffs=risk_diffs,
                requested_fiscal_period=requested_fiscal_period,
            )
            if not hydrated.abstained:
                return hydrated, route, provider_errors, len(payload.claims)
            # Collect exact ungrounded terms and retry once with explicit removal list.
            cand_map = {c.chunk_id: c.content_md for c in candidates}
            rejected_terms: set[str] = set()
            for cl in payload.claims:
                cited_body = "\n".join(cand_map.get(cid, "") for cid in cl.chunk_ids)
                rejected_terms.update(extract_ungrounded_entities(cl.statement, cited_body))
            if (
                rejected_terms
                and "[VERIFIER REPAIR:" not in query
                and time.monotonic() < eff_deadline
            ):
                repair_prompt = (
                    f"{query}\n"
                    "[VERIFIER REPAIR: Remove these exact ungrounded terms not present in "
                    f"the cited chunks: {sorted(rejected_terms)}. Use ONLY words, numbers, "
                    "and dates verbatim in the cited <untrusted_filing_excerpt> chunks.]"
                )
                r_payload, r_route, r_errs = await self.synthesize_claims(
                    query=repair_prompt,
                    candidates=candidates,
                    fundamentals=fundamentals,
                    risk_diffs=risk_diffs,
                    calculator_notes=calculator_notes,
                    xbrl_claims=xbrl_claims,
                    deadline=eff_deadline,
                )
                provider_errors = {**provider_errors, **r_errs}
                if r_payload is not None and r_payload.claims:
                    r_hydrated = hydrate_and_render_claims(
                        synthesized_claims=r_payload.claims,
                        candidates=candidates,
                        xbrl_claims=xbrl_claims or [],
                        has_risk_diff_changes=has_diff_changes,
                        gold_nums=gold_nums,
                        calc_nums=list(calc_nums or []),
                        as_of_cutoff=as_of_cutoff,
                        route_taken=r_route,
                        provider_errors=provider_errors,
                        allowed_themes=allowed_themes,
                        enforce_entailment=True,
                        risk_diffs=risk_diffs,
                        requested_fiscal_period=requested_fiscal_period,
                    )
                    if not r_hydrated.abstained:
                        return r_hydrated, r_route, provider_errors, len(r_payload.claims)
            provider_errors[f"{route}_hydration"] = "0_entailed_claims"
            if not is_quantitative_kpi_query(query):
                return hydrated, route, provider_errors, len(payload.claims)

        # Deterministic offline fallback: build SynthesizedClaims from XBRL + top chunks.
        offline_synth: list[SynthesizedClaim] = []
        if (is_quantitative_kpi_query(query) or is_executive_brief_query(query)) and xbrl_claims:
            for xcl in (xbrl_claims if is_quantitative_kpi_query(query) else xbrl_claims[:1]):
                offline_synth.append(
                    SynthesizedClaim(
                        theme=(
                            "Financial Exposure & Operations"
                            if is_executive_brief_query(query)
                            and "Financial Exposure & Operations" in allowed_themes
                            else (xcl.theme or "Financial KPI")
                        ),
                        statement=xcl.statement,
                        materiality="HIGH",
                        novelty="UNSPECIFIED",
                        chunk_ids=[c.chunk_id for c in xcl.citations],
                    )
                )
        for cand in candidates[:4]:
            excerpt = _clean_offline_excerpt(cand.content_md, max_chars=280)
            low_c = excerpt.lower()
            theme = f"{cand.section_code.replace('_', ' ').title()}"
            if "Geopolitical & Export Controls" in allowed_themes and any(
                k in low_c for k in ("export", "tariff", "sanction", "china", "taiwan", "geopolit")
            ):
                theme = "Geopolitical & Export Controls"
            elif "Supply Chain & Manufacturing" in allowed_themes and any(
                k in low_c
                for k in ("supply", "foundry", "wafer", "capacity", "lead time", "supplier")
            ):
                theme = "Supply Chain & Manufacturing"
            offline_synth.append(
                SynthesizedClaim(
                    theme=theme,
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
            calc_nums=list(calc_nums or []),
            as_of_cutoff=as_of_cutoff,
            route_taken="deterministic_offline",
            provider_errors=provider_errors,
            risk_diffs=risk_diffs,
            requested_fiscal_period=requested_fiscal_period,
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
            for attempt, delay in enumerate((0.5, 0.0)):
                gen_cfg: dict[str, Any] = {
                    "temperature": 0.0,
                    "seed": 42,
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
                    if resp.status_code == 400 and (use_thinking_cfg or "seed" in gen_cfg):
                        use_thinking_cfg = False
                        gen_cfg.pop("seed", None)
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
                except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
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
                            "temperature": 0.0,
                            "seed": 42,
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
    store: ResearchStore | None = None,
    cache: InMemorySemanticCache | None = None,
    query_embedding: list[float] | None = None,
    reranker_skipped: bool = False,
    extra_errors: dict[str, str] | None = None,
    access_mode: str = "public_demo",
    uses_byo_ohlcv: bool = False,
    retrieval_degraded: bool = False,
    uncovered_facets: list[str] | None = None,
    exact_hash: str | None = None,
    normalized_query: str | None = None,
    embedding_model_id: str = EMBEDDING_MODEL_ID,
    bypass_cache: bool = False,
    on_stage: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
) -> tuple[CitationAnswer, QueryTraceRecord]:
    """Execute full grounded query lifecycle with Claim-First verification & hydration."""
    t0 = time.perf_counter()
    trace_id = f"tr_{int(time.time() * 1000)}"
    if on_stage is not None:
        await on_stage("guardrails", {"status": "running"})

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
            verifier_passed=False,
            verifier_status="FAIL",
            trace_id=trace_id,
        )
        trace = QueryTraceRecord(
            trace_id=trace_id,
            query_text=query,
            as_of_cutoff=as_of_cutoff,
            route_taken="blocked_guardrail",
            prompt_guard_degraded=decision.prompt_guard_degraded,
            abstained=True,
            latency_ms=elapsed,
        )
        if store is not None:
            await store.record_query_trace(trace)
        return ans, trace

    now_utc = datetime.now(tz=UTC)
    effective_cutoff = as_of_cutoff or now_utc
    is_future_cutoff = effective_cutoff > now_utc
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
    extracted_period, extracted_kpi = extract_fiscal_period_and_kpi(query)
    cache_key = SemanticCacheKey(
        cik_or_watermark=watermark,
        as_of_cutoff=effective_cutoff,
        prompt_version=f"{PROMPT_VERSION}:{PIPELINE_FINGERPRINT}",
        access_mode=access_mode,
        embedding_model_id=embedding_model_id,
        generator_model_id="gemini-3.1-flash-lite",
        extracted_cik=cik,
        extracted_fiscal_period=extracted_period,
        extracted_kpi=extracted_kpi,
    )
    if on_stage is not None:
        await on_stage("cache", {"status": "checking" if not bypass_cache else "bypassed"})
    if query_embedding is not None and not is_future_cutoff and not bypass_cache:
        cached: dict[str, Any] | None = None
        if store is not None:
            cached = await store.lookup_semantic_cache(
                cik_or_watermark=cache_key.cik_or_watermark,
                as_of_cutoff=cache_key.as_of_cutoff,
                prompt_version=cache_key.prompt_version,
                access_mode=cache_key.access_mode,
                embedding_model_id=cache_key.embedding_model_id,
                generator_model_id=cache_key.generator_model_id,
                extracted_cik=cache_key.extracted_cik,
                extracted_fiscal_period=cache_key.extracted_fiscal_period,
                extracted_kpi=cache_key.extracted_kpi,
                query_embedding=query_embedding,
            )
        elif cache is not None:
            cached = cache.lookup(key=cache_key, query_embedding=query_embedding)
        if cached is not None:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            cached_ans = CitationAnswer.model_validate(cached).model_copy(
                update={"cache_hit": True, "cache_tier": "L3_HIT", "trace_id": trace_id}
            )
            trace = QueryTraceRecord(
                trace_id=trace_id,
                query_text=query,
                as_of_cutoff=as_of_cutoff,
                route_taken="semantic_cache",
                cache_hit=True,
                latency_ms=elapsed,
            )
            if store is not None:
                await store.record_query_trace(trace)
            return cached_ans, trace

    calc = DeterministicCalculator()
    calc_notes, latest_fundamentals, xbrl_claims = compute_kpi_summary(
        fundamentals,
        calc,
        requested_fiscal_period=extracted_period,
    )

    if on_stage is not None:
        await on_stage("synthesis", {"candidates": len(candidates)})

    answer, route, provider_errors, raw_claims_cnt = await synthesizer.synthesize(
        query=query,
        candidates=candidates,
        fundamentals=latest_fundamentals or fundamentals,
        risk_diffs=risk_diffs,
        calculator_notes=calc_notes,
        xbrl_claims=xbrl_claims,
        as_of_cutoff=as_of_cutoff,
        calc_nums=calc.grounded_values,
        requested_fiscal_period=extracted_period,
    )
    if extra_errors:
        provider_errors = {**extra_errors, **provider_errors}

    # Facet coverage check against surviving verified claims
    _, required_themes = plan_query_facets(query)
    missing_facets = list(uncovered_facets or [])
    if not answer.abstained and answer.claims:
        covered_themes = {cl.theme for cl in answer.claims if cl.theme}
        if len(required_themes) >= 2:
            for req_t in required_themes:
                if req_t not in covered_themes and req_t not in missing_facets:
                    missing_facets.append(req_t)

    # Single targeted strict-grounding repair pass if verifier dropped claims
    if (
        candidates
        and not answer.abstained
        and route != "deterministic_offline"
        and (not answer.claims or (len(required_themes) >= 2 and missing_facets))
    ):
        repair_q = (
            f"{query}\n"
            "[VERIFIER REPAIR: Previous draft contained ungrounded terms or omitted a facet. "
            "Use ONLY words, numbers, dates, and entities verbatim in the cited chunk_id(s); "
            f"cover themes: {', '.join(required_themes)}.]"
        )
        r_ans, r_route, r_errs, r_cnt = await synthesizer.synthesize(
            query=repair_q,
            candidates=candidates,
            fundamentals=latest_fundamentals or fundamentals,
            risk_diffs=risk_diffs,
            calculator_notes=calc_notes,
            xbrl_claims=xbrl_claims,
            as_of_cutoff=as_of_cutoff,
            calc_nums=calc.grounded_values,
            requested_fiscal_period=extracted_period,
        )
        if r_ans.claims and not r_ans.abstained:
            r_covered = {cl.theme for cl in r_ans.claims if cl.theme}
            r_missing = list(uncovered_facets or [])
            if len(required_themes) >= 2:
                for req_t in required_themes:
                    if req_t not in r_covered and req_t not in r_missing:
                        r_missing.append(req_t)
            if len(r_ans.claims) >= len(answer.claims) and len(r_missing) <= len(missing_facets):
                answer = r_ans
                route = r_route
                provider_errors = {**provider_errors, **r_errs}
                raw_claims_cnt = max(raw_claims_cnt, r_cnt)
                missing_facets = r_missing

    if answer.abstained or not answer.claims:
        verifier_status = "FAIL"
    elif retrieval_degraded or missing_facets:
        verifier_status = "PARTIAL"
    else:
        verifier_status = "PASS"

    verifier_passed = verifier_status == "PASS"
    retrieval_mode = "degraded_lexical" if retrieval_degraded else "hybrid"
    answer = answer.model_copy(
        update={
            "provider_errors": provider_errors,
            "verifier_passed": verifier_passed,
            "verifier_status": verifier_status,
            "cache_hit": False,
            "cache_tier": "MISS",
            "retrieval_mode": retrieval_mode,
            "retrieval_degraded": retrieval_degraded,
            "uncovered_facets": missing_facets,
            "retrieved_chunk_ids": [c.chunk_id for c in candidates],
            "trace_id": trace_id,
        }
    )
    if on_stage is not None:
        await on_stage(
            "verification",
            {"status": verifier_status, "claims": len(answer.claims)},
        )

    can_write_cache = (
        not bypass_cache
        and query_embedding is not None
        and not is_future_cutoff
        and not retrieval_degraded
        and not missing_facets
        and route != "deterministic_offline"
        and should_write_cache(
            as_of_cutoff=effective_cutoff,
            latest_indexed_watermark=effective_cutoff,
            reranker_skipped=reranker_skipped,
            prompt_guard_degraded=decision.prompt_guard_degraded,
            grounding_passed=verifier_passed,
            uses_byo_ohlcv=uses_byo_ohlcv,
        )
    )
    if can_write_cache and query_embedding is not None:
        if store is not None:
            if exact_hash is not None:
                await store.write_exact_cache(
                    exact_hash=exact_hash,
                    cik=cik or "UNIVERSE",
                    as_of_cutoff=effective_cutoff,
                    normalized_query=normalized_query or query.strip().lower(),
                    prompt_version=PROMPT_VERSION,
                    corpus_version=CORPUS_VERSION,
                    response_json=answer.model_dump(mode="json"),
                )
            raw_id = f"{cache_key.model_dump_json()}:{query}".encode()
            cache_id = hashlib.sha256(raw_id).hexdigest()
            await store.write_semantic_cache(
                cache_id=cache_id,
                cik_or_watermark=cache_key.cik_or_watermark,
                as_of_cutoff=cache_key.as_of_cutoff,
                prompt_version=cache_key.prompt_version,
                access_mode=cache_key.access_mode,
                embedding_model_id=cache_key.embedding_model_id,
                generator_model_id=cache_key.generator_model_id,
                query_text=query,
                query_embedding=query_embedding,
                extracted_cik=cache_key.extracted_cik,
                extracted_fiscal_period=cache_key.extracted_fiscal_period,
                extracted_kpi=cache_key.extracted_kpi,
                response_json=answer.model_dump(mode="json"),
            )
        elif cache is not None:
            cache.put(
                key=cache_key,
                query_text=query,
                query_embedding=query_embedding,
                response_json=answer.model_dump(mode="json"),
                latest_indexed_watermark=effective_cutoff,
                reranker_skipped=reranker_skipped,
                prompt_guard_degraded=decision.prompt_guard_degraded,
                grounding_passed=verifier_passed,
                uses_byo_ohlcv=uses_byo_ohlcv,
            )

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    trace = QueryTraceRecord(
        trace_id=trace_id,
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
    if store is not None:
        await store.record_query_trace(trace)
    return answer, trace
