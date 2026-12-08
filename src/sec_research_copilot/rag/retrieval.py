"""PIT-filtered hybrid retrieval, metadata-driven planner, and vintage-aware MMR."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any

import httpx
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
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

    if any(t in lower for t in ("supply", "foundry", "packaging", "concentration", "capacity")):
        themes.append("Supply Chain & Manufacturing")
        sq = "supplier concentration manufacturing capacity purchase obligations"
        if geo_ctx:
            sq = f"{geo_ctx} {sq}"
        sub_queries.append(sq)

    if any(t in lower for t in ("geopolit", "export", "china", "tariff", "sanction", "taiwan")):
        themes.append("Geopolitical & Export Controls")
        sq = "export controls tariffs sanctions geopolitical restrictions"
        if domicile_country:
            sq = f"{domicile_country} {sq}"
        sub_queries.append(sq)

    if any(t in lower for t in ("revenue", "margin", "charge", "impact", "inventory", "capex")):
        themes.append("Financial Exposure & Operations")
        sub_queries.append("MD&A revenue gross margin capex inventory commitments")

    if not themes:
        themes = ["Key Findings", "Financial Exposure & Operations"]

    seen: set[str] = set()
    unique_qs: list[str] = []
    for sq in sub_queries:
        if sq not in seen:
            seen.add(sq)
            unique_qs.append(sq)
    return unique_qs[:3], themes[:3]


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


def deduplicate_vintage_chunks(
    candidates: list[RetrievalCandidate],
    *,
    max_similarity: float = 0.72,
) -> list[RetrievalCandidate]:
    """Keep latest-vintage chunks and drop near-duplicate older boilerplate."""
    ordered = sorted(
        candidates,
        key=lambda c: (
            c.rerank_score if c.rerank_score is not None else c.rrf_score,
            c.filing_date,
        ),
        reverse=True,
    )
    kept: list[RetrievalCandidate] = []
    for cand in ordered:
        if any(_token_jaccard(cand.content_md, k.content_md) >= max_similarity for k in kept):
            continue
        kept.append(cand)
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
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class CloudflareReranker:
    """``@cf/baai/bge-reranker-base`` client with <=2s timeout and 429 circuit breaker."""

    def __init__(
        self,
        account_id: str | None,
        api_token: str | None,
        *,
        timeout_seconds: float = 2.0,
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


async def hybrid_search_postgres(
    pool: AsyncConnectionPool[Any],
    *,
    query_text: str,
    query_embedding: list[float],
    as_of_cutoff: datetime,
    cik: str | None = None,
    domicile_country: str | None = None,
    sector_role: str | None = None,
    prefer_section: str | None = None,
    reranker: CloudflareReranker | None = None,
    candidate_limit: int = 40,
    top_k: int = 8,
) -> RetrievalResult:
    """Execute PIT-filtered dense + multi-facet sparse search with vintage dedup."""
    vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
    cik_filter = "AND cik = %s" if cik else ""
    dense_params: list[object] = [as_of_cutoff]
    if cik:
        dense_params.append(cik.zfill(10))
    dense_params.extend([vec_literal, candidate_limit])

    dense_sql = f"""
        SELECT chunk_id, cik, accession_number, form_type, filing_date, section_code, content_md
        FROM gold_filing_chunks
        WHERE filed_at_utc <= %s {cik_filter}
        ORDER BY embedding <=> %s::halfvec
        LIMIT %s
    """

    sub_queries, _ = plan_query_facets(
        query_text, domicile_country=domicile_country, sector_role=sector_role
    )
    by_id: dict[str, RetrievalCandidate] = {}
    all_sparse_ids: list[str] = []

    async with pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                await cur.execute(dense_sql, tuple(dense_params))
                dense_rows = await cur.fetchall()
                for row in dense_rows:
                    cid = str(row["chunk_id"])
                    by_id[cid] = RetrievalCandidate(
                        chunk_id=cid,
                        cik=str(row["cik"]).strip(),
                        accession_number=str(row["accession_number"]),
                        form_type=str(row["form_type"]),
                        filing_date=row["filing_date"],
                        section_code=str(row["section_code"]),
                        content_md=str(row["content_md"]),
                    )

                for sq in sub_queries:
                    terms = " OR ".join(re.findall(r"[A-Za-z0-9]{3,}", sq)[:8]) or sq
                    sparse_params: list[object] = [terms, as_of_cutoff]
                    if cik:
                        sparse_params.append(cik.zfill(10))
                    sparse_params.append(candidate_limit // len(sub_queries) + 5)
                    sparse_sql = f"""
                        SELECT chunk_id, cik, accession_number, form_type, filing_date,
                               section_code, content_md
                        FROM gold_filing_chunks, websearch_to_tsquery('english', %s) q
                        WHERE filed_at_utc <= %s {cik_filter}
                          AND fts_vector @@ q
                        ORDER BY ts_rank_cd(fts_vector, q) DESC
                        LIMIT %s
                    """
                    await cur.execute(sparse_sql, tuple(sparse_params))
                    for row in await cur.fetchall():
                        cid = str(row["chunk_id"])
                        all_sparse_ids.append(cid)
                        if cid not in by_id:
                            by_id[cid] = RetrievalCandidate(
                                chunk_id=cid,
                                cik=str(row["cik"]).strip(),
                                accession_number=str(row["accession_number"]),
                                form_type=str(row["form_type"]),
                                filing_date=row["filing_date"],
                                section_code=str(row["section_code"]),
                                content_md=str(row["content_md"]),
                            )

    fused = reciprocal_rank_fusion(
        [str(r["chunk_id"]) for r in dense_rows],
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
    return RetrievalResult(
        chunks=_select_with_mda_slots(reranked.chunks, top_k=top_k),
        reranker_skipped=reranked.reranker_skipped,
    )


async def fts_only_search_postgres(
    pool: AsyncConnectionPool[Any],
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
    cik_filter = "AND cik = %s" if cik else ""
    sub_queries, _ = plan_query_facets(
        query_text, domicile_country=domicile_country, sector_role=sector_role
    )
    by_id: dict[str, RetrievalCandidate] = {}
    ranked_lists: list[list[str]] = []

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            for sq in sub_queries:
                terms = " OR ".join(re.findall(r"[A-Za-z0-9]{3,}", sq)[:8]) or sq
                params: list[object] = [terms, as_of_cutoff]
                if cik:
                    params.append(cik.zfill(10))
                params.append(top_k * 2)
                sparse_sql = f"""
                    SELECT chunk_id, cik, accession_number, form_type, filing_date,
                           section_code, content_md
                    FROM gold_filing_chunks, websearch_to_tsquery('english', %s) q
                    WHERE filed_at_utc <= %s {cik_filter}
                      AND fts_vector @@ q
                    ORDER BY ts_rank_cd(fts_vector, q) DESC
                    LIMIT %s
                """
                await cur.execute(sparse_sql, tuple(params))
                sq_ids: list[str] = []
                for row in await cur.fetchall():
                    cid = str(row["chunk_id"])
                    sq_ids.append(cid)
                    if cid not in by_id:
                        by_id[cid] = RetrievalCandidate(
                            chunk_id=cid,
                            cik=str(row["cik"]).strip(),
                            accession_number=str(row["accession_number"]),
                            form_type=str(row["form_type"]),
                            filing_date=row["filing_date"],
                            section_code=str(row["section_code"]),
                            content_md=str(row["content_md"]),
                        )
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
