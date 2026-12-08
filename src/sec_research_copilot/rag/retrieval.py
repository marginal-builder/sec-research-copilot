"""PIT-filtered hybrid retrieval (halfvec + tsvector RRF) and Cloudflare reranker."""

from __future__ import annotations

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
    filing_date: date
    section_code: str
    content_md: str
    rrf_score: float = 0.0
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    """Top-K retrieved chunks plus degradation telemetry."""

    chunks: list[RetrievalCandidate]
    reranker_skipped: bool = False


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
        top_k: int = 6,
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
    top_k: int = 6,
) -> RetrievalResult:
    """Execute PIT-filtered dense + sparse search in Neon Postgres and fuse via RRF."""
    vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
    cik_filter = "AND cik = %s" if cik else ""
    dense_params: list[object] = [as_of_cutoff]
    sparse_params: list[object] = [query_text, as_of_cutoff]
    if cik:
        dense_params.append(cik.zfill(10))
        sparse_params.append(cik.zfill(10))
    dense_params.extend([vec_literal, candidate_limit])
    sparse_params.append(candidate_limit)

    dense_sql = f"""
        SELECT chunk_id, cik, accession_number, filing_date, section_code, content_md
        FROM gold_filing_chunks
        WHERE filed_at_utc <= %s {cik_filter}
        ORDER BY embedding <=> %s::halfvec
        LIMIT %s
    """
    sparse_sql = f"""
        SELECT chunk_id, cik, accession_number, filing_date, section_code, content_md
        FROM gold_filing_chunks, plainto_tsquery('english', %s) q
        WHERE filed_at_utc <= %s {cik_filter}
          AND fts_vector @@ q
        ORDER BY ts_rank_cd(fts_vector, q) DESC
        LIMIT %s
    """

    async with pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                await cur.execute(dense_sql, tuple(dense_params))
                dense_rows = await cur.fetchall()
                await cur.execute(sparse_sql, tuple(sparse_params))
                sparse_rows = await cur.fetchall()

    by_id: dict[str, RetrievalCandidate] = {}
    for row in [*dense_rows, *sparse_rows]:
        cid = str(row["chunk_id"])
        if cid not in by_id:
            by_id[cid] = RetrievalCandidate(
                chunk_id=cid,
                cik=str(row["cik"]).strip(),
                accession_number=str(row["accession_number"]),
                filing_date=row["filing_date"],
                section_code=str(row["section_code"]),
                content_md=str(row["content_md"]),
            )

    fused = reciprocal_rank_fusion(
        [str(r["chunk_id"]) for r in dense_rows],
        [str(r["chunk_id"]) for r in sparse_rows],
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
    top_k: int = 6,
) -> RetrievalResult:
    """Degraded PIT-filtered FTS-only search when query embedding hits quota."""
    cik_filter = "AND cik = %s" if cik else ""
    params: list[object] = [query_text, as_of_cutoff]
    if cik:
        params.append(cik.zfill(10))
    params.append(top_k * 3)

    sparse_sql = f"""
        SELECT chunk_id, cik, accession_number, filing_date, section_code, content_md
        FROM gold_filing_chunks, plainto_tsquery('english', %s) q
        WHERE filed_at_utc <= %s {cik_filter}
          AND fts_vector @@ q
        ORDER BY ts_rank_cd(fts_vector, q) DESC
        LIMIT %s
    """
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sparse_sql, tuple(params))
            rows = await cur.fetchall()

    candidates = [
        RetrievalCandidate(
            chunk_id=str(row["chunk_id"]),
            cik=str(row["cik"]).strip(),
            accession_number=str(row["accession_number"]),
            filing_date=row["filing_date"],
            section_code=str(row["section_code"]),
            content_md=str(row["content_md"]),
        )
        for row in rows
    ]
    if prefer_section:
        candidates.sort(key=lambda c: 0 if c.section_code == prefer_section else 1)
    return RetrievalResult(chunks=candidates[:top_k], reranker_skipped=True)
