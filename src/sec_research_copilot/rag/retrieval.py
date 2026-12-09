"""PIT-filtered hybrid retrieval, metadata-driven planner, and vintage-aware MMR."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Protocol

import httpx
from pydantic import BaseModel

from sec_research_copilot.contracts.models import QueryEvidenceType

_QUALITATIVE_SIGNAL_RE = re.compile(
    r"(?i)\b(risks?|geopolit\w*|supply[\s\-]?chain|export\s+controls?|tariffs?|sanctions?|"
    r"taiwan|china|disclos\w*|litigation|regulatory|concentration|competition|strategy|"
    r"outlook|uncertainty|vulnerab\w*|disruption|why|explain|describe|drivers?)\b"
)
_QUANTITATIVE_SIGNAL_RE = re.compile(
    r"(?i)\b(revenue|gross\s+margin|gross\s+profit|operating\s+income|operating\s+margin|"
    r"net\s+income|capex|cash\s+flow|free\s+cash\s+flow|r&d|eps|margin|sales|"
    r"how\s+much|yoy|qoq|growth\s+rate)\b"
)


def is_quantitative_kpi_query(query: str) -> bool:
    """Return True when the query primarily asks for financial KPIs or margins."""
    return classify_query_evidence(query) != QueryEvidenceType.QUALITATIVE_NARRATIVE


_FISCAL_QUARTER_RE = re.compile(r"(?i)\b(Q[1-4])\s*[-/]?\s*(?:FY\s*)?(\d{2,4})\b")
_FISCAL_YEAR_RE = re.compile(r"(?i)\bFY\s*(\d{2,4})\b")
_DURATION_RE = re.compile(r"(?i)\b(3M|6M|9M|12M)\b")
_KPI_CANONICAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gross_margin", re.compile(r"(?i)\bgross\s+margin\b")),
    ("operating_margin", re.compile(r"(?i)\boperating\s+margin\b")),
    ("gross_profit", re.compile(r"(?i)\bgross\s+profit\b")),
    ("operating_income", re.compile(r"(?i)\boperating\s+(?:income|profit)\b")),
    ("net_income", re.compile(r"(?i)\bnet\s+income\b")),
    ("free_cash_flow", re.compile(r"(?i)\bfree\s+cash\s+flow\b")),
    ("operating_cash_flow", re.compile(r"(?i)\b(?:operating\s+cash\s+flow|cash\s+flow)\b")),
    ("capex", re.compile(r"(?i)\b(?:capex|capital\s+expenditures?)\b")),
    ("rnd_expense", re.compile(r"(?i)\b(?:r&d|research\s+and\s+development)\b")),
    ("revenue", re.compile(r"(?i)\b(?:revenues?|sales)\b")),
    ("eps", re.compile(r"(?i)\beps\b")),
)


_EXECUTIVE_BRIEF_RE = re.compile(
    r"(?i)\b(?:what\s+should\s+i\s+know|overview|key\s+takeaways?|"
    r"brief\s+me|summari[sz]e|tell\s+me\s+about|highlights?|executive\s+brief)\b"
)


def is_executive_brief_query(query: str) -> bool:
    """Return True when the query is a broad open-ended executive-brief request."""
    return bool(_EXECUTIVE_BRIEF_RE.search(query.strip()))


def extract_fiscal_period_and_kpi(query: str) -> tuple[str | None, str | None]:
    """Deterministically extract fiscal period (e.g. ``Q3_FY2026``) and canonical KPI."""
    q = query.strip()
    period: str | None = None
    m_q = _FISCAL_QUARTER_RE.search(q)
    if m_q:
        yr = m_q.group(2)
        if len(yr) == 2:
            yr = f"20{yr}"
        period = f"{m_q.group(1).upper()}_FY{yr}"
    else:
        m_fy = _FISCAL_YEAR_RE.search(q)
        if m_fy:
            yr = m_fy.group(1)
            if len(yr) == 2:
                yr = f"20{yr}"
            period = f"FY{yr}"

    m_dur = _DURATION_RE.search(q)
    if m_dur:
        dur = m_dur.group(1).upper()
        period = f"{period}:{dur}" if period else dur

    matched_kpis = [name for name, pat in _KPI_CANONICAL_PATTERNS if pat.search(q)]
    kpi = "+".join(matched_kpis[:2]) if matched_kpis else None
    return period, kpi
def classify_query_evidence(query: str) -> QueryEvidenceType:
    """Classify query evidence requirements into quantitative, qualitative, or hybrid."""
    has_qual = bool(_QUALITATIVE_SIGNAL_RE.search(query))
    has_quant = bool(_QUANTITATIVE_SIGNAL_RE.search(query))
    if has_qual and has_quant:
        return QueryEvidenceType.HYBRID
    if has_quant:
        return QueryEvidenceType.QUANTITATIVE_ONLY
    return QueryEvidenceType.QUALITATIVE_NARRATIVE


class RetrievalCandidate(BaseModel):
    """Retrieved SEC filing chunk candidate."""

    chunk_id: str
    cik: str
    accession_number: str
    form_type: str = ""
    filing_date: date
    section_code: str
    content_md: str
    rrf_score: float = 0.0
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    """Top-K retrieved chunks plus degradation telemetry."""

    chunks: list[RetrievalCandidate]
    reranker_skipped: bool = False


def plan_query_facets(
    query: str,
    *,
    domicile_country: str | None = None,
    sector_role: str | None = None,
) -> tuple[list[str], list[str]]:
    """Decompose query into metadata-enriched sub-queries and bounded facet themes."""
    q = query.strip()
    if not q:
        return [], ["Key Findings"]

    lower = q.lower()
    geo_ctx = " ".join(p for p in (domicile_country, sector_role) if p).strip()
    sub_queries: list[str] = [q]
    themes: list[str] = []

    if any(t in lower for t in ("supply", "foundry", "packaging", "capacity")):
        themes.append("Supply Chain & Manufacturing")
        sq = "supplier concentration manufacturing capacity purchase obligations"
        if geo_ctx:
            sq = f"{geo_ctx} {sq}"
        sub_queries.append(sq)

    if any(
        t in lower
        for t in ("earthquake", "disaster", "utility", "power", "water", "disruption")
    ):
        if "Supply Chain & Manufacturing" not in themes:
            themes.append("Supply Chain & Manufacturing")
        sub_queries.append("earthquake natural disaster power water utility disruption")

    if any(
        t in lower
        for t in ("sole-source", "single-source", "equipment", "euv", "raw material", "concentrat")
    ):
        if "Supply Chain & Manufacturing" not in themes:
            themes.append("Supply Chain & Manufacturing")
        sub_queries.append("sole-source equipment EUV lithography raw material supplier")

    if any(
        t in lower
        for t in ("geopolit", "export", "china", "prc", "tariff", "sanction", "taiwan")
    ):
        themes.append("Geopolitical & Export Controls")
        sq = "export controls tariffs sanctions geopolitical cross-strait restrictions"
        if domicile_country:
            sq = f"{domicile_country} {sq}"
        sub_queries.append(sq)

    if any(t in lower for t in ("revenue", "margin", "charge", "impact", "inventory", "capex")):
        themes.append("Financial Exposure & Operations")
        sub_queries.append("MD&A revenue gross margin capex inventory commitments")

    if not themes:
        if is_executive_brief_query(q):
            themes = ["Key Findings", "Financial Exposure & Operations"]
            fin_sq = "revenue operating income gross margin cash flow capex outlook"
            risk_sq = "risk factors export controls supply chain concentration competition"
            if geo_ctx:
                risk_sq = f"{geo_ctx} {risk_sq}"
            sub_queries.extend([fin_sq, risk_sq])
        else:
            themes = ["Key Findings", "Financial Exposure & Operations"]

    seen: set[str] = set()
    unique_qs: list[str] = []
    for sq in sub_queries:
        if sq not in seen:
            seen.add(sq)
            unique_qs.append(sq)
    return unique_qs[:4], themes[:4]


def decompose_query(query: str) -> list[str]:
    """Backward-compatible wrapper returning decomposed sub-queries."""
    sub_qs, _ = plan_query_facets(query)
    return sub_qs


def _token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _strip_chunk_header(text: str) -> str:
    body = text.strip()
    if body.startswith("[") and "\n" in body:
        body = body.split("\n", 1)[1].strip()
    return body


def _long_sentences(text: str, *, min_chars: int = 60) -> set[str]:
    body = _strip_chunk_header(text)
    return {
        " ".join(s.lower().split())
        for s in re.split(r"(?<=[.!?])\s+|\n+", body)
        if len(" ".join(s.split())) >= min_chars
    }


def deduplicate_vintage_chunks(
    candidates: list[RetrievalCandidate],
    *,
    max_similarity: float = 0.55,
    prefer_latest_filing: bool = True,
) -> list[RetrievalCandidate]:
    """Keep latest-vintage chunks per section and drop near-duplicate boilerplate."""
    ordered = sorted(
        candidates,
        key=lambda c: (
            c.filing_date if prefer_latest_filing else date.min,
            c.rerank_score if c.rerank_score is not None else c.rrf_score,
            c.chunk_id,
        ),
        reverse=True,
    )
    kept: list[RetrievalCandidate] = []
    kept_by_sec: dict[str, list[tuple[str, set[str]]]] = {}
    for cand in ordered:
        body = _strip_chunk_header(cand.content_md)
        sents = _long_sentences(body)
        sec_items = kept_by_sec.setdefault(cand.section_code, [])
        is_dup = any(_token_jaccard(body, kb) >= max_similarity for kb, _ in sec_items)
        if not is_dup and sents:
            is_dup = any(bool(sents & ks) for _, ks in sec_items if ks)
        if is_dup:
            continue
        kept.append(cand)
        sec_items.append((body, sents))
    return kept


def reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    *,
    k: int = 60,
    section_by_id: dict[str, str] | None = None,
    prefer_section: str | None = None,
) -> list[tuple[str, float]]:
    """Combine dense and sparse ranked IDs using RRF, optionally boosting a section."""
    scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, cid in enumerate(sparse_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    if prefer_section and section_by_id:
        for cid in list(scores.keys()):
            if section_by_id.get(cid) == prefer_section:
                scores[cid] += 0.015
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class CloudflareReranker:
    """``@cf/baai/bge-reranker-base`` client with <=2s timeout and 429 circuit breaker."""

    def __init__(
        self,
        account_id: str | None,
        api_token: str | None,
        *,
        timeout_seconds: float = 6.0,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self._account_id = account_id
        self._api_token = api_token
        self._timeout = timeout_seconds
        self._cooldown = cooldown_seconds
        self._circuit_open_until = 0.0

    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def trip_circuit(self) -> None:
        self._circuit_open_until = time.monotonic() + self._cooldown

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_k: int = 8,
    ) -> RetrievalResult:
        """Rerank up to 20 RRF candidates; degrade to RRF top-K on quota/timeout."""
        if not candidates:
            return RetrievalResult(chunks=[], reranker_skipped=False)
        if not self._account_id or not self._api_token or self.is_circuit_open():
            return RetrievalResult(
                chunks=deduplicate_vintage_chunks(candidates)[:top_k],
                reranker_skipped=True,
            )

        url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}"
            "/ai/run/@cf/baai/bge-reranker-base"
        )
        payload = {
            "query": query,
            "contexts": [{"text": c.content_md} for c in candidates[:20]],
            "top_k": min(len(candidates), 16),
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self._api_token}"},
                    json=payload,
                )
            if resp.status_code == 429:
                self.trip_circuit()
                return RetrievalResult(
                    chunks=deduplicate_vintage_chunks(candidates)[:top_k],
                    reranker_skipped=True,
                )
            resp.raise_for_status()
            data = resp.json()
            ranked_items = data.get("result", {}).get("response", [])
            scored: list[RetrievalCandidate] = []
            for item in ranked_items:
                idx = int(item["id"])
                if 0 <= idx < len(candidates):
                    cand = candidates[idx].model_copy(
                        update={"rerank_score": float(item["score"])}
                    )
                    scored.append(cand)
            if not scored:
                return RetrievalResult(
                    chunks=deduplicate_vintage_chunks(candidates)[:top_k],
                    reranker_skipped=True,
                )
            return RetrievalResult(
                chunks=deduplicate_vintage_chunks(scored)[:top_k],
                reranker_skipped=False,
            )
        except (httpx.TimeoutException, httpx.HTTPError, KeyError, ValueError):
            self.trip_circuit()
            return RetrievalResult(
                chunks=deduplicate_vintage_chunks(candidates)[:top_k],
                reranker_skipped=True,
            )


def _select_with_mda_slots(
    chunks: list[RetrievalCandidate],
    *,
    top_k: int,
    reserve_mda_slots: int = 2,
) -> list[RetrievalCandidate]:
    """Reserve up to ``reserve_mda_slots`` for MDA exposure chunks when available."""
    if reserve_mda_slots <= 0:
        return chunks[:top_k]
    mda = [c for c in chunks if c.section_code == "MDA"][:reserve_mda_slots]
    mda_ids = {c.chunk_id for c in mda}
    others = [c for c in chunks if c.chunk_id not in mda_ids][: max(0, top_k - len(mda))]
    return (others + mda)[:top_k]


class ChunkSearchStore(Protocol):
    """Minimal storage seam required by hybrid and FTS-only retrieval."""

    async def search_dense_chunks(
        self,
        *,
        query_embedding: list[float],
        as_of_cutoff: datetime,
        cik: str | None = None,
        embedding_model_id: str | None = None,
        limit: int = 40,
    ) -> list[RetrievalCandidate]: ...

    async def search_sparse_chunks(
        self,
        *,
        tsquery_terms: str,
        as_of_cutoff: datetime,
        cik: str | None = None,
        limit: int = 20,
    ) -> list[RetrievalCandidate]: ...


async def hybrid_search_store(
    store: ChunkSearchStore,
    *,
    query_text: str,
    query_embedding: list[float],
    as_of_cutoff: datetime,
    cik: str | None = None,
    domicile_country: str | None = None,
    sector_role: str | None = None,
    prefer_section: str | None = None,
    reranker: CloudflareReranker | None = None,
    embedding_model_id: str | None = None,
    candidate_limit: int = 40,
    top_k: int = 8,
) -> RetrievalResult:
    """Execute PIT-filtered dense + multi-facet sparse search with vintage dedup."""
    sub_queries, _ = plan_query_facets(
        query_text, domicile_country=domicile_country, sector_role=sector_role
    )
    by_id: dict[str, RetrievalCandidate] = {}
    all_sparse_ids: list[str] = []

    dense_rows = await store.search_dense_chunks(
        query_embedding=query_embedding,
        as_of_cutoff=as_of_cutoff,
        cik=cik,
        embedding_model_id=embedding_model_id,
        limit=candidate_limit,
    )
    for cand in dense_rows:
        by_id[cand.chunk_id] = cand

    sparse_limit = candidate_limit // len(sub_queries) + 5
    for sq in sub_queries:
        terms = " OR ".join(re.findall(r"[A-Za-z0-9]{3,}", sq)[:8]) or sq
        sparse_rows = await store.search_sparse_chunks(
            tsquery_terms=terms,
            as_of_cutoff=as_of_cutoff,
            cik=cik,
            limit=sparse_limit,
        )
        for cand in sparse_rows:
            all_sparse_ids.append(cand.chunk_id)
            if cand.chunk_id not in by_id:
                by_id[cand.chunk_id] = cand

    fused = reciprocal_rank_fusion(
        [cand.chunk_id for cand in dense_rows],
        all_sparse_ids,
        section_by_id={cid: cand.section_code for cid, cand in by_id.items()},
        prefer_section=prefer_section,
    )
    rrf_candidates = deduplicate_vintage_chunks(
        [
            by_id[cid].model_copy(update={"rrf_score": round(score, 6)})
            for cid, score in fused[:24]
        ]
    )
    if reranker is None:
        return RetrievalResult(
            chunks=_select_with_mda_slots(rrf_candidates, top_k=top_k),
            reranker_skipped=True,
        )
    reranked = await reranker.rerank(query_text, rrf_candidates, top_k=top_k + 4)
    deduped_reranked = deduplicate_vintage_chunks(reranked.chunks)
    return RetrievalResult(
        chunks=_select_with_mda_slots(deduped_reranked, top_k=top_k),
        reranker_skipped=reranked.reranker_skipped,
    )


async def fts_only_search_store(
    store: ChunkSearchStore,
    *,
    query_text: str,
    as_of_cutoff: datetime,
    cik: str | None = None,
    domicile_country: str | None = None,
    sector_role: str | None = None,
    prefer_section: str | None = None,
    top_k: int = 8,
) -> RetrievalResult:
    """Degraded PIT-filtered multi-query FTS search when query embedding hits quota."""
    sub_queries, _ = plan_query_facets(
        query_text, domicile_country=domicile_country, sector_role=sector_role
    )
    by_id: dict[str, RetrievalCandidate] = {}
    ranked_lists: list[list[str]] = []

    for sq in sub_queries:
        terms = " OR ".join(re.findall(r"[A-Za-z0-9]{3,}", sq)[:8]) or sq
        sparse_rows = await store.search_sparse_chunks(
            tsquery_terms=terms,
            as_of_cutoff=as_of_cutoff,
            cik=cik,
            limit=top_k * 2,
        )
        sq_ids: list[str] = []
        for cand in sparse_rows:
            sq_ids.append(cand.chunk_id)
            if cand.chunk_id not in by_id:
                by_id[cand.chunk_id] = cand
        ranked_lists.append(sq_ids)

    scores: dict[str, float] = {}
    for ids in ranked_lists:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
    if prefer_section:
        for cid, cand in by_id.items():
            if cand.section_code == prefer_section:
                scores[cid] = scores.get(cid, 0.0) + 0.015

    ordered = [
        by_id[cid].model_copy(update={"rrf_score": round(sc, 6)})
        for cid, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    deduped = deduplicate_vintage_chunks(ordered)
    return RetrievalResult(
        chunks=_select_with_mda_slots(deduped, top_k=top_k),
        reranker_skipped=True,
    )
