"""Deterministic citation & numeric grounding verifier."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from sec_research_copilot.contracts.models import CitationAnswer, CitationRef, ClaimWithCitation
from sec_research_copilot.transform.text_utils import (
    clean_fragment_lead_in,
    repair_soft_line_wraps,
    split_sec_sentences,
)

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
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates (avoid -MM / -DD negative numbers)
    re.compile(
        r"(?i)\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?\b"
    ),  # Month Day prose dates
    re.compile(r"(?i)\b(?:3M|6M|9M|12M)\b"),  # period duration labels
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
    unentailed_xbrl_claims: list[str] = []
    ungrounded_entities: list[str] = []
    unentailed_prose_claims: list[str] = []
    polarity_mismatches: list[str] = []
    modality_mismatches: list[str] = []
    binding_mismatches: list[str] = []


_ENTITY_CANONICAL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("taiwan", "r.o.c.", "roc"),
    ("south korea", "korea"),
    ("china", "prc", "people's republic of china", "mainland china"),
    ("european union", "eu"),
    ("united kingdom", "uk", "u.k."),
    ("united states", "usg", "u.s. government", "u.s."),
    ("japan",),
    ("hong kong",),
    ("macau",),
    ("country group d:5", "country group d5", "d:5", "d5"),
    ("netherlands", "dutch"),
    ("arizona",),
    ("h200",),
    ("h20",),
    ("blackwell",),
    ("hopper",),
    ("geforce",),
    ("export administration regulations", "ear"),
    ("bureau of industry and security", "bis"),
    ("foundries", "foundry"),
    ("extreme ultraviolet", "euv"),
    ("cowos",),
    ("testing", "test"),
    ("wafers", "wafer"),
    ("packaging",),
)

_BOILERPLATE_LEAD_RE = re.compile(
    r"(?i)^(all of these factors|factors that have caused|for a discussion of|"
    r"see also item|as a result, our|reasons for the offer|capitalization and indebtedness|"
    r"we wish to caution readers)"
)
_NOT_APPLICABLE_RE = re.compile(r"(?i)\bnot\s+applicable\b")


_MONTH_YEAR_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def extract_ungrounded_entities(statement: str, cited_text: str) -> list[str]:
    """Return regions, products, regulators, nouns, or Month YYYY missing from ``cited_text``."""
    stmt_lower = " ".join(statement.lower().split())
    cited_lower = " ".join(cited_text.lower().split())
    missing: list[str] = []
    for group in _ENTITY_CANONICAL_GROUPS:
        mentioned: str | None = None
        for term in group:
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", stmt_lower):
                mentioned = term
                break
        if mentioned is None:
            continue
        if not any(
            re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", cited_lower)
            for alias in group
        ):
            missing.append(mentioned)
    for m in _MONTH_YEAR_RE.finditer(stmt_lower):
        phrase = " ".join(m.group(0).lower().split())
        if phrase not in cited_lower and phrase not in missing:
            missing.append(phrase)
    return missing


def is_xbrl_citation_id(chunk_id: str) -> bool:
    """Return True when ``chunk_id`` refers to a structured XBRL fundamental."""
    return "#XBRL#" in chunk_id


def claim_entailed_by_xbrl(statement: str, xbrl_text: str) -> bool:
    """Verify an XBRL-only claim asserts a numeric KPI/ratio entailed by ``xbrl_text``."""
    nums = extract_numbers(statement, apply_table_scale=False)
    if not nums:
        return False
    _, _, entailed = extract_best_supporting_span(statement, xbrl_text, min_score=0.18)
    return entailed


_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "from", "this", "our", "are", "was", "were",
    "may", "could", "would", "have", "has", "had", "been", "into", "such", "which",
    "also", "other", "their", "they", "them", "these", "those", "will", "can", "not",
    "about", "more", "than", "any", "all", "its", "per", "due", "over", "under",
})


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _STOPWORDS
    }


def gate_claim_novelty(
    claim: ClaimWithCitation,
    risk_diffs: Sequence[dict[str, Any]] | None,
) -> ClaimWithCitation:
    """Downgrade ``NEW``/``MODIFIED`` unless backed by a real multi-filing Risk Diff."""
    if claim.novelty not in ("NEW", "MODIFIED"):
        return claim
    has_prose = any(not is_xbrl_citation_id(c.chunk_id) for c in claim.citations)
    has_xbrl = any(is_xbrl_citation_id(c.chunk_id) for c in claim.citations)
    has_verified_delta = bool(
        risk_diffs
        and any(
            d.get("prior_accession")
            and d.get("prior_accession") != d.get("current_accession")
            and d.get("diff_mode") in ("INCREMENTAL_UPDATE", "FULL_RESTATEMENT")
            and any(
                isinstance(item, dict)
                and item.get("change_type") in ("ADDED", "MATERIAL_MODIFICATION")
                for item in (d.get("items_json") or [])
            )
            for d in risk_diffs
        )
    )
    if has_verified_delta and has_prose and not has_xbrl:
        return claim
    has_prior = bool(risk_diffs and any(d.get("prior_accession") for d in risk_diffs))
    fallback = "RECURRING" if has_prior else "UNSPECIFIED"
    return claim.model_copy(update={"novelty": fallback})


def extract_best_supporting_span(
    statement: str,
    chunk_text: str,
    *,
    min_score: float = 0.18,
) -> tuple[str, float, bool]:
    """Find the highest-entailment sentence in ``chunk_text`` for ``statement``.

    Returns ``(best_sentence, score, is_entailed)``.
    """
    body = chunk_text.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()
    body = repair_soft_line_wraps(body)

    stmt_tokens = _content_tokens(statement)
    if not stmt_tokens or not body:
        return body[:240], 0.0, False

    raw_sentences = split_sec_sentences(body, min_len=20)
    if not raw_sentences:
        raw_sentences = [body]

    best_sent = raw_sentences[0]
    best_score = 0.0
    for sent in raw_sentences:
        sent_tokens = _content_tokens(sent)
        if not sent_tokens:
            continue
        overlap = len(stmt_tokens & sent_tokens)
        # Balance statement recall with span-length normalization (precision + Jaccard)
        recall = overlap / len(stmt_tokens)
        precision = overlap / len(sent_tokens)
        jaccard = overlap / len(stmt_tokens | sent_tokens)
        score = 0.45 * recall + 0.35 * precision + 0.20 * jaccard
        if _BOILERPLATE_LEAD_RE.match(sent.strip()):
            score *= 0.45
        if _NOT_APPLICABLE_RE.search(sent) or sent.strip().rstrip(".").lower() in {
            "risk factors",
            "reasons for the offer and use of proceeds",
            "capitalization and indebtedness",
        }:
            score *= 0.1
        if score > best_score:
            best_score = score
            best_sent = sent

    return clean_fragment_lead_in(best_sent, body), round(best_score, 4), best_score >= min_score


def deduplicate_answer_citations(answer: CitationAnswer) -> CitationAnswer:
    """Collapse identical normalized ``quote_span`` citations across an answer."""
    if not answer.claims:
        return answer
    canonical_by_quote: dict[str, CitationRef] = {}
    next_idx = 1
    new_claims: list[ClaimWithCitation] = []
    for claim in answer.claims:
        dedup_refs: list[CitationRef] = []
        new_markers: list[int] = []
        seen_cids: set[str] = set()
        for cit in claim.citations:
            norm_q = " ".join(cit.quote_span.lower().split())
            if norm_q in canonical_by_quote:
                canon = canonical_by_quote[norm_q]
            else:
                canon = cit.model_copy(update={"citation_index": next_idx})
                canonical_by_quote[norm_q] = canon
                next_idx += 1
            if canon.chunk_id not in seen_cids:
                seen_cids.add(canon.chunk_id)
                dedup_refs.append(canon)
                if canon.citation_index is not None:
                    new_markers.append(canon.citation_index)
        if dedup_refs:
            new_claims.append(
                claim.model_copy(
                    update={"citations": dedup_refs, "citation_markers": new_markers}
                )
            )
    return answer.model_copy(update={"claims": new_claims})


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


_NEGATION_CUE_RE = re.compile(
    r"\b(?:not|no|never|unable\s+to|cannot|can't|won't|didn't|doesn't|isn't|aren't|"
    r"wasn't|weren't|without|neither|nor|less\s+than|failed\s+to|no\s+longer)\b",
    re.IGNORECASE,
)
_COMPARATIVE_FLIP_PAIRS: tuple[tuple[str, str], ...] = (
    ("less than", "over"),
    ("less than", "more than"),
    ("fewer than", "more than"),
)
_MODAL_HEDGE_RE = re.compile(
    r"\b(?:may|could|might|would|potential|potentially|if|uncertain|no\s+assurance|"
    r"risk\s+of|subject\s+to|expect(?:s|ed)?)\b",
    re.IGNORECASE,
)
_REALIZED_FACT_RE = re.compile(
    r"\b(?:caused|resulted\s+in|led\s+to|forced|shut\s+down|halted|halting|"
    r"eliminated|was\s+terminated|imposed|became\s+significantly\s+more\s+costly|"
    r"failed\s+to\s+obtain|had\s+a\s+material\s+adverse\s+effect|"
    r"reduced\s+\w+\s+profitability|increased\s+its\s+u\.?s\.?\s+manufacturing\s+costs)\b",
    re.IGNORECASE,
)
_PROPER_ENTITY_TOKEN_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&/\-]{2,}(?:\s+[A-Z][A-Za-z0-9&/\-]{2,})?|[A-Z]{2,}\d*)\b"
)
_NON_ENTITY_PROPER_WORDS = frozenset({
    "The", "In", "On", "At", "For", "By", "With", "From", "And", "But", "Or",
    "However", "Following", "Although", "While", "As", "Risk", "Risks", "Item",
    "Form", "Part", "Section", "Year", "Fiscal", "Quarter", "Including",
})
_NUMERIC_TOKEN_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b|\b\d+(?:,\d{3})*(?:\.\d+)?%?)"
)


def detect_polarity_mismatch(statement: str, supporting_span: str) -> bool:
    """Return True when ``statement`` flips negation parity or comparative direction."""
    s_low = statement.lower()
    p_low = supporting_span.lower()
    for a, b in _COMPARATIVE_FLIP_PAIRS:
        if (a in s_low and b in p_low) or (b in s_low and a in p_low):
            return True
    s_neg = len(_NEGATION_CUE_RE.findall(s_low))
    p_neg = len(_NEGATION_CUE_RE.findall(p_low))
    if s_neg % 2 == 1 and p_neg % 2 == 0:
        return True
    # Span has factual negation while claim states an affirmative without risk-framing
    is_risk_summary = bool(
        re.search(r"\b(?:faces?\s+risks?|risks?\s+(?:from|of|in|due)|challenges?)\b", s_low)
    )
    if p_neg % 2 == 1 and s_neg % 2 == 0 and not is_risk_summary:
        # Ignore subordinate conditional "if ... unable to" / "no assurance" in risk spans
        p_cleaned = re.sub(r"\bno\s+assurance\b|\bif\s+[^,;.]{0,40}\bunable\s+to\b", "", p_low)
        if len(_NEGATION_CUE_RE.findall(p_cleaned)) % 2 == 1:
            return True
    return False


def detect_modality_mismatch(statement: str, supporting_span: str) -> bool:
    """Return True when a hedged risk span is promoted into an unhedged realized fact."""
    if _MODAL_HEDGE_RE.search(statement):
        return False
    realized = _REALIZED_FACT_RE.findall(statement)
    if not realized:
        return False
    span_hedged = bool(_MODAL_HEDGE_RE.search(supporting_span))
    span_low = supporting_span.lower()
    unmatched_realized = any(r.lower() not in span_low for r in realized)
    return span_hedged and unmatched_realized


def detect_entity_number_misbinding(statement: str, cited_text: str) -> bool:
    """Return True when a claimed number/year is not bound to the claimed entity locally."""
    body = cited_text.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()
    body = repair_soft_line_wraps(body)
    cited_sents = split_sec_sentences(body, min_len=15) or [body]
    cited_clauses = [
        cl.strip()
        for sent in cited_sents
        for cl in re.split(r"[;,]|\b(?:and|while|whereas|rather than)\b", sent)
        if len(cl.strip()) >= 8
    ] or cited_sents
    cited_low = body.lower()

    for stmt_clause in re.split(r"[;,]|\b(?:and|while|whereas|rather than)\b", statement):
        nums = [m.group(0) for m in _NUMERIC_TOKEN_RE.finditer(stmt_clause)]
        if not nums:
            continue
        raw_ents = [
            m.group(0).strip()
            for m in _PROPER_ENTITY_TOKEN_RE.finditer(stmt_clause)
            if m.group(0).strip() not in _NON_ENTITY_PROPER_WORDS
            and len(m.group(0).strip()) >= 3
        ]
        ents = [
            e
            for e in raw_ents
            if e.lower() in cited_low
            and not re.search(rf"\b{re.escape(e)}[’']s\b", stmt_clause)
        ]
        if not ents:
            continue
        for num in nums:
            num_norm = num.replace(",", "")
            num_pat = re.compile(
                rf"(?<![0-9]){re.escape(num_norm)}(?![0-9])"
            )
            matching_sents = [
                cs for cs in cited_sents if num_pat.search(cs.replace(",", ""))
            ]
            if not matching_sents:
                continue
            matching_clauses = [
                cl for cl in cited_clauses if num_pat.search(cl.replace(",", ""))
            ]
            # Check sentence-level co-occurrence first; use clause-level only if multiple
            # conflicting entities appear in the same cited sentence.
            if not any(
                e.lower() in cs.lower() for cs in matching_sents for e in ents
            ):
                return True
            if (
                len(ents) >= 2
                and matching_clauses
                and not any(e.lower() in cl.lower() for cl in matching_clauses for e in ents)
            ):
                return True
    return False


def verify_citation_answer(
    *,
    answer: CitationAnswer,
    retrieved_chunks_by_id: dict[str, str],
    gold_numbers: list[float] | None = None,
    calculator_numbers: list[float] | None = None,
    requested_fiscal_period: str | None = None,
) -> VerificationResult:
    """Verify every cited chunk_id exists and every numeric claim is grounded."""
    invalid_cids: list[str] = []
    grounded_pool: list[float] = list(gold_numbers or []) + list(calculator_numbers or [])

    for chunk_text in retrieved_chunks_by_id.values():
        for parsed in extract_numbers(chunk_text, apply_table_scale=True):
            grounded_pool.append(parsed.value)

    ungrounded: list[float] = []
    unentailed_xbrl: list[str] = []
    ungrounded_entities: list[str] = []
    unentailed_prose: list[str] = []
    polarity_mismatches: list[str] = []
    modality_mismatches: list[str] = []
    binding_mismatches: list[str] = []
    xbrl_metrics_in_pool = {
        cid.split("#XBRL#", 1)[1]: cid
        for cid in retrieved_chunks_by_id
        if is_xbrl_citation_id(cid)
    }

    for claim in answer.claims:
        has_prose_cit = False
        prose_entailed = False
        xbrl_entailed = False
        cited_xbrl_metrics: set[str] = set()
        cited_texts: list[str] = []
        best_span = ""
        best_span_score = -1.0
        for cit in claim.citations:
            if cit.chunk_id not in retrieved_chunks_by_id:
                invalid_cids.append(cit.chunk_id)
                continue
            chunk_body = retrieved_chunks_by_id[cit.chunk_id]
            cited_texts.append(chunk_body)
            if is_xbrl_citation_id(cit.chunk_id):
                metric = cit.chunk_id.split("#XBRL#", 1)[1]
                cited_xbrl_metrics.add(metric)
                if claim_entailed_by_xbrl(claim.statement, chunk_body):
                    xbrl_entailed = True
                if (
                    requested_fiscal_period
                    and ":3M" in requested_fiscal_period
                    and cit.period_label
                    and cit.period_label != "3M"
                ):
                    unentailed_xbrl.append(claim.statement)
            else:
                has_prose_cit = True
                sp_text, sp_score, sp_ok = extract_best_supporting_span(
                    claim.statement, chunk_body
                )
                if sp_score > best_span_score:
                    best_span_score = sp_score
                    best_span = sp_text
                if sp_ok:
                    prose_entailed = True

        if claim.citations and has_prose_cit and not prose_entailed:
            unentailed_prose.append(claim.statement)
        if claim.citations and not has_prose_cit and not xbrl_entailed:
            unentailed_xbrl.append(claim.statement)
        if cited_texts and has_prose_cit:
            joined_cited = "\n".join(cited_texts)
            ungrounded_entities.extend(
                extract_ungrounded_entities(claim.statement, joined_cited)
            )
            if best_span and detect_polarity_mismatch(claim.statement, best_span):
                polarity_mismatches.append(claim.statement)
            if best_span and detect_modality_mismatch(claim.statement, best_span):
                modality_mismatches.append(claim.statement)
            if detect_entity_number_misbinding(claim.statement, joined_cited):
                binding_mismatches.append(claim.statement)

        # If a claim cites XBRL and names multiple XBRL metrics with numbers, require all of them.
        if cited_xbrl_metrics and not has_prose_cit:
            lower_stmt = claim.statement.lower()
            if (
                ("gross profit" in lower_stmt or "gross margin" in lower_stmt)
                and "gross_profit" in xbrl_metrics_in_pool
                and "gross_profit" not in cited_xbrl_metrics
            ):
                unentailed_xbrl.append(claim.statement)
            if (
                "revenue" in lower_stmt
                and "revenue" in xbrl_metrics_in_pool
                and "revenue" not in cited_xbrl_metrics
            ):
                unentailed_xbrl.append(claim.statement)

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
        passed=(
            not invalid_cids
            and not ungrounded
            and not unentailed_xbrl
            and not ungrounded_entities
            and not unentailed_prose
            and not polarity_mismatches
            and not modality_mismatches
            and not binding_mismatches
        ),
        invalid_chunk_ids=invalid_cids,
        ungrounded_numbers=ungrounded,
        unentailed_xbrl_claims=unentailed_xbrl,
        ungrounded_entities=ungrounded_entities,
        unentailed_prose_claims=unentailed_prose,
        polarity_mismatches=polarity_mismatches,
        modality_mismatches=modality_mismatches,
        binding_mismatches=binding_mismatches,
    )
