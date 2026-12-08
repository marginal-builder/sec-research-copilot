"""PIT-filtered hybrid retrieval, query decomposition, and Cloudflare reranker."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any

import httpx
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel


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


def decompose_query(query: str) -> list[str]:
    """Deterministically decompose multi-facet SEC queries into focused sub-queries."""
    q = query.strip()
    if not q:
        return []
    sub_queries = [q]
    lower = q.lower()
    if any(t in lower for t in ("supply", "foundry", "packaging", "concentration", "capacity")):
        sub_queries.append(
            "foundry manufacturing packaging supplier concentration purchase obligations"
        )
    if any(t in lower for t in ("geopolit", "export", "china", "tariff", "sanction", "taiwan")):
        sub_queries.append(
            "export controls tariffs sanctions China Taiwan geopolitical restrictions"
        )
    if any(t in lower for t in ("revenue", "margin", "charge", "impact", "inventory", "risk")):
        sub_queries.append("MD&A revenue gross margin inventory write-down purchase commitments")
    # Deduplicate preserving order, cap at 3 sub-queries for latency/quota discipline.
    seen: set[str] = set()
    unique: list[str] = []
    for sq in sub_queries:
        if sq not in seen:
            seen.add(sq)
            unique.append(sq)
    return unique[:3]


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
            return RetrievalResult(chunks=candidates[:top_k], reranker_skipped=True)

        url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}"
            "/ai/run/@cf/baai/bge-reranker-base"
        )
        payload = {
            "query": query,
            "contexts": [{"text": c.content_md} for c in candidates[:20]],
            "top_k": top_k,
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
                return RetrievalResult(chunks=candidates[:top_k], reranker_skipped=True)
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
                return RetrievalResult(chunks=candidates[:top_k], reranker_skipped=True)
            return RetrievalResult(chunks=scored[:top_k], reranker_skipped=False)
        except (httpx.TimeoutException, httpx.HTTPError, KeyError, ValueError):
            self.trip_circuit()
            return RetrievalResult(chunks=candidates[:top_k], reranker_skipped=True)


async def hybrid_search_postgres(
    pool: AsyncConnectionPool[Any],
    *,
    query_text: str,
    query_embedding: list[float],
    as_of_cutoff: datetime,
    cik: str | None = None,
    prefer_section: str | None = None,
    reranker: CloudflareReranker | None = None,
    candidate_limit: int = 40,
    top_k: int = 8,
) -> RetrievalResult:
    """Execute PIT-filtered dense + sparse search in Neon Postgres and fuse via RRF."""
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

    sub_queries = decompose_query(query_text)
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
    rrf_candidates = [
        by_id[cid].model_copy(update={"rrf_score": round(score, 6)})
        for cid, score in fused[:20]
    ]
    if reranker is None:
        return RetrievalResult(chunks=rrf_candidates[:top_k], reranker_skipped=True)
    return await reranker.rerank(query_text, rrf_candidates, top_k=top_k)


async def fts_only_search_postgres(
    pool: AsyncConnectionPool[Any],
    *,
    query_text: str,
    as_of_cutoff: datetime,
    cik: str | None = None,
    prefer_section: str | None = None,
    top_k: int = 8,
) -> RetrievalResult:
    """Degraded PIT-filtered multi-query FTS search when query embedding hits quota."""
    cik_filter = "AND cik = %s" if cik else ""
    sub_queries = decompose_query(query_text)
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

    ordered_ids = [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    return RetrievalResult(
        chunks=[by_id[cid] for cid in ordered_ids[:top_k]],
        reranker_skipped=True,
    )
