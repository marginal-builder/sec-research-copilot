"""ResearchStore seam: Protocol, PostgresResearchStore, and InMemoryResearchStore."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from sec_research_copilot.contracts.models import QueryTraceRecord, UniverseIssuer
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.transform.graph_extractor import SupplyChainEdge


@runtime_checkable
class ResearchStore(Protocol):
    """Read and ops persistence interface for serving and RAG."""

    async def ping(self) -> None:
        """Verify store readiness."""

    async def increment_daily_flag(self, flag_date: date, *, max_per_day: int = 15) -> int | None:
        """Increment daily HITL flag counter; return new count or ``None`` if cap reached."""

    async def resolve_issuer_at_cutoff(
        self, ticker_or_cik: str, cutoff: datetime
    ) -> UniverseIssuer | None:
        """Resolve ticker or CIK via SCD2 company dimension at ``cutoff``."""

    async def get_pit_fundamentals(self, cik: str, cutoff: datetime) -> list[dict[str, Any]]:
        """Return latest PIT fundamentals per KPI/period up to ``cutoff``."""

    async def get_risk_diffs(
        self, cik: str, cutoff: datetime, *, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Return latest PIT Risk Diffs for ``cik`` up to ``cutoff``."""

    async def get_shocks(
        self, cik: str, cutoff: datetime, *, limit: int = 25
    ) -> list[dict[str, object]]:
        """Return derived Shock Events for ``cik`` up to ``cutoff``."""

    async def search_dense_chunks(
        self,
        *,
        query_embedding: list[float],
        as_of_cutoff: datetime,
        cik: str | None = None,
        embedding_model_id: str | None = None,
        limit: int = 40,
    ) -> list[RetrievalCandidate]:
        """Return top dense-vector filing chunks with ``filed_at_utc <= as_of_cutoff``."""

    async def search_sparse_chunks(
        self,
        *,
        tsquery_terms: str,
        as_of_cutoff: datetime,
        cik: str | None = None,
        limit: int = 20,
    ) -> list[RetrievalCandidate]:
        """Return top FTS filing chunks matching ``tsquery_terms`` up to ``as_of_cutoff``."""

    async def get_parsed_sections(
        self,
        *,
        cik: str,
        as_of_cutoff: datetime,
    ) -> dict[str, int]:
        """Return total character count per ``section_code`` for ``cik`` up to ``as_of_cutoff``."""

    async def lookup_semantic_cache(
        self,
        *,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        query_embedding: list[float],
        similarity_floor: float = 0.97,
    ) -> dict[str, Any] | None:
        """Return cached response JSON if partition matches and cosine >= ``similarity_floor``."""

    async def write_semantic_cache(
        self,
        *,
        cache_id: str,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        query_text: str,
        query_embedding: list[float],
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        response_json: dict[str, Any],
    ) -> None:
        """Persist a verified response to ``ops_semantic_cache``."""

    async def record_query_trace(self, trace: QueryTraceRecord) -> None:
        """Persist a sanitized telemetry record to ``ops_query_traces``."""

    async def list_recent_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent query traces ordered by ``created_at_utc DESC``."""

    async def get_query_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Return a single query trace by ``trace_id``."""

    async def lookup_exact_cache(self, exact_hash: str) -> dict[str, Any] | None:
        """L1 exact canonical cache lookup by SHA-256 ``exact_hash``."""

    async def resolve_and_lookup_exact_cache(
        self,
        *,
        ticker_or_cik: str,
        cutoff: datetime,
        exact_hash: str,
    ) -> tuple[UniverseIssuer | None, dict[str, Any] | None]:
        """Resolve SCD2 issuer at ``cutoff`` and check L1 exact cache in one round trip."""

    async def write_exact_cache(
        self,
        *,
        exact_hash: str,
        cik: str,
        as_of_cutoff: datetime,
        normalized_query: str,
        prompt_version: str,
        corpus_version: str,
        response_json: dict[str, Any],
    ) -> None:
        """Persist verified response to L1 ``ops_exact_cache``."""

    async def lookup_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
    ) -> list[float] | None:
        """L2 persistent query-embedding lookup."""

    async def write_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
        normalized_query: str,
        embedding: list[float],
    ) -> None:
        """Persist query embedding to L2 ``ops_query_embeddings``."""

    async def get_supply_chain_subgraph(
        self,
        *,
        root_cik: str,
        as_of_cutoff: datetime,
        max_hops: int = 2,
    ) -> list[SupplyChainEdge]:
        """Return PIT-filtered 1-2 hop supply-chain edges reachable from ``root_cik``."""


def _row_to_candidate(row: dict[str, Any]) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=str(row["chunk_id"]),
        cik=str(row["cik"]).strip(),
        accession_number=str(row["accession_number"]),
        form_type=str(row["form_type"]),
        filing_date=row["filing_date"],
        section_code=str(row["section_code"]),
        content_md=str(row["content_md"]),
    )


class PostgresResearchStore:
    """Neon Postgres implementation of ``ResearchStore``."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    async def ping(self) -> None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")

    async def increment_daily_flag(self, flag_date: date, *, max_per_day: int = 15) -> int | None:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO ops_daily_flags (flag_date, flag_count)
                        VALUES (%s, 1)
                        ON CONFLICT (flag_date) DO UPDATE SET
                            flag_count = ops_daily_flags.flag_count + 1
                        WHERE ops_daily_flags.flag_count < %s
                        RETURNING flag_count
                        """,
                        (flag_date, max_per_day),
                    )
                    row = await cur.fetchone()
                    return int(row[0]) if row is not None else None

    async def resolve_issuer_at_cutoff(
        self, ticker_or_cik: str, cutoff: datetime
    ) -> UniverseIssuer | None:
        scd2_sql = """
            SELECT cik, ticker, legal_name, security_type, supply_chain_layer,
                   xbrl_taxonomy, native_currency
            FROM gold_company_dim
            WHERE (UPPER(ticker) = UPPER(%s) OR cik = %s)
              AND effective_from <= %s::date
              AND (effective_to IS NULL OR %s::date < effective_to)
            ORDER BY effective_from DESC
            LIMIT 1
        """
        padded = ticker_or_cik.strip().zfill(10)
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(scd2_sql, (ticker_or_cik.strip(), padded, cutoff, cutoff))
                row = await cur.fetchone()
        if row is None:
            return None
        return UniverseIssuer(
            cik=str(row["cik"]).strip(),
            legal_name=str(row["legal_name"]),
            ticker=str(row["ticker"]),
            security_type=row["security_type"],
            supply_chain_layer=str(row["supply_chain_layer"]),
            forms=[],
            xbrl_taxonomy=row["xbrl_taxonomy"],
            native_currency=str(row["native_currency"]),
        )

    async def get_pit_fundamentals(self, cik: str, cutoff: datetime) -> list[dict[str, Any]]:
        sql = """
            SELECT DISTINCT ON (cik, canonical_kpi, period_start_date, period_end_date)
                cik,
                canonical_kpi,
                period_start_date,
                period_end_date,
                accession_number,
                form_type,
                filed_at_utc,
                fiscal_year,
                fiscal_period,
                native_value,
                native_currency,
                fx_rate_date,
                fx_source,
                fx_conversion_method,
                usd_value
            FROM gold_fundamentals_pit
            WHERE cik = %s
              AND filed_at_utc <= %s
            ORDER BY
                cik,
                canonical_kpi,
                period_start_date,
                period_end_date,
                filed_at_utc DESC,
                accession_number DESC
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (cik, cutoff))
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def get_risk_diffs(
        self, cik: str, cutoff: datetime, *, limit: int = 3
    ) -> list[dict[str, Any]]:
        diff_sql = """
            SELECT current_accession, prior_accession, form_type,
                   filed_at_utc, diff_mode, items_json
            FROM gold_risk_diffs
            WHERE cik = %s AND filed_at_utc <= %s
            ORDER BY filed_at_utc DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(diff_sql, (cik, cutoff, limit))
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def get_shocks(
        self, cik: str, cutoff: datetime, *, limit: int = 25
    ) -> list[dict[str, object]]:
        sql = """
            SELECT shock_id, cik, ticker, trade_date, daily_return_adj,
                   threshold_pct, event_ts_utc
            FROM gold_shock_events
            WHERE cik = %s AND event_ts_utc <= %s
            ORDER BY trade_date DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (cik, cutoff, limit))
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def search_dense_chunks(
        self,
        *,
        query_embedding: list[float],
        as_of_cutoff: datetime,
        cik: str | None = None,
        embedding_model_id: str | None = None,
        limit: int = 40,
    ) -> list[RetrievalCandidate]:
        vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        cik_filter = "AND cik = %s" if cik else ""
        model_filter = "AND embedding_model_id = %s" if embedding_model_id else ""
        params: list[object] = [as_of_cutoff]
        if cik:
            params.append(cik.zfill(10))
        if embedding_model_id:
            params.append(embedding_model_id)
        params.extend([vec_literal, limit])
        dense_sql = f"""
            SELECT chunk_id, cik, accession_number, form_type, filing_date, section_code, content_md
            FROM gold_filing_chunks
            WHERE filed_at_utc <= %s {cik_filter} {model_filter}
            ORDER BY embedding <=> %s::halfvec, chunk_id ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                    await cur.execute(dense_sql, tuple(params))
                    rows = await cur.fetchall()
        return [_row_to_candidate(dict(row)) for row in rows]

    async def search_sparse_chunks(
        self,
        *,
        tsquery_terms: str,
        as_of_cutoff: datetime,
        cik: str | None = None,
        limit: int = 20,
    ) -> list[RetrievalCandidate]:
        cik_filter = "AND cik = %s" if cik else ""
        params: list[object] = [tsquery_terms, as_of_cutoff]
        if cik:
            params.append(cik.zfill(10))
        params.append(limit)
        sparse_sql = f"""
            SELECT chunk_id, cik, accession_number, form_type, filing_date,
                   section_code, content_md
            FROM gold_filing_chunks, websearch_to_tsquery('english', %s) q
            WHERE filed_at_utc <= %s {cik_filter}
              AND fts_vector @@ q
            ORDER BY ts_rank_cd(fts_vector, q) DESC, chunk_id ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sparse_sql, tuple(params))
                rows = await cur.fetchall()
        return [_row_to_candidate(dict(row)) for row in rows]

    async def get_parsed_sections(
        self,
        *,
        cik: str,
        as_of_cutoff: datetime,
    ) -> dict[str, int]:
        sql = """
            SELECT section_code, COALESCE(SUM(length(content_md)), 0)::int AS total_chars
            FROM gold_filing_chunks
            WHERE cik = %s AND filed_at_utc <= %s
            GROUP BY section_code
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (cik.zfill(10), as_of_cutoff))
                rows = await cur.fetchall()
        return {str(r["section_code"]): int(r["total_chars"]) for r in rows}

    async def lookup_semantic_cache(
        self,
        *,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        query_embedding: list[float],
        similarity_floor: float = 0.97,
    ) -> dict[str, Any] | None:
        vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        sql = """
            SELECT response_json, 1.0 - (query_embedding <=> %s::halfvec) AS sim
            FROM ops_semantic_cache
            WHERE cik_or_watermark = %s
              AND as_of_cutoff = %s
              AND prompt_version = %s
              AND access_mode = %s
              AND embedding_model_id = %s
              AND generator_model_id = %s
              AND extracted_cik IS NOT DISTINCT FROM %s
              AND extracted_fiscal_period IS NOT DISTINCT FROM %s
              AND extracted_kpi IS NOT DISTINCT FROM %s
            ORDER BY query_embedding <=> %s::halfvec
            LIMIT 1
        """
        params = (
            vec_literal,
            cik_or_watermark,
            as_of_cutoff,
            prompt_version,
            access_mode,
            embedding_model_id,
            generator_model_id,
            extracted_cik,
            extracted_fiscal_period,
            extracted_kpi,
            vec_literal,
        )
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, params)
                row = await cur.fetchone()
        if row is None or float(row["sim"]) < similarity_floor:
            return None
        payload = row["response_json"]
        return dict(payload) if isinstance(payload, dict) else json.loads(str(payload))

    async def write_semantic_cache(
        self,
        *,
        cache_id: str,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        query_text: str,
        query_embedding: list[float],
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        response_json: dict[str, Any],
    ) -> None:
        vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        sql = """
            INSERT INTO ops_semantic_cache (
                cache_id, cik_or_watermark, as_of_cutoff, prompt_version,
                access_mode, embedding_model_id, generator_model_id,
                query_text, query_embedding, extracted_cik,
                extracted_fiscal_period, extracted_kpi, response_json
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s::halfvec, %s, %s, %s, %s::jsonb
            )
            ON CONFLICT (cache_id) DO NOTHING
        """
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    sql,
                    (
                        cache_id,
                        cik_or_watermark,
                        as_of_cutoff,
                        prompt_version,
                        access_mode,
                        embedding_model_id,
                        generator_model_id,
                        query_text[:500],
                        vec_literal,
                        extracted_cik,
                        extracted_fiscal_period,
                        extracted_kpi,
                        json.dumps(response_json, default=str),
                    ),
                )

    async def record_query_trace(self, trace: QueryTraceRecord) -> None:
        sql = """
            INSERT INTO ops_query_traces (
                trace_id, query_text, as_of_cutoff, route_taken,
                reranker_skipped, prompt_guard_degraded, cache_hit,
                abstained, raw_claims_count, verified_claims_count,
                latency_ms, token_count
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (trace_id) DO NOTHING
        """
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    sql,
                    (
                        trace.trace_id,
                        trace.query_text[:500],
                        trace.as_of_cutoff,
                        trace.route_taken,
                        trace.reranker_skipped,
                        trace.prompt_guard_degraded,
                        trace.cache_hit,
                        trace.abstained,
                        trace.raw_claims_count,
                        trace.verified_claims_count,
                        trace.latency_ms,
                        trace.token_count,
                    ),
                )

    async def list_recent_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        sql = """
            SELECT trace_id, created_at_utc, query_text, as_of_cutoff, route_taken,
                   reranker_skipped, prompt_guard_degraded, cache_hit, abstained,
                   raw_claims_count, verified_claims_count, latency_ms, token_count
            FROM ops_query_traces
            ORDER BY created_at_utc DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (limit,))
                rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_query_trace(self, trace_id: str) -> dict[str, Any] | None:
        sql = """
            SELECT trace_id, created_at_utc, query_text, as_of_cutoff, route_taken,
                   reranker_skipped, prompt_guard_degraded, cache_hit, abstained,
                   raw_claims_count, verified_claims_count, latency_ms, token_count
            FROM ops_query_traces
            WHERE trace_id = %s
            LIMIT 1
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (trace_id,))
                row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def lookup_exact_cache(self, exact_hash: str) -> dict[str, Any] | None:
        sql = "SELECT response_json FROM ops_exact_cache WHERE exact_hash = %s LIMIT 1"
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (exact_hash,))
                row = await cur.fetchone()
        if row is None:
            return None
        payload = row["response_json"]
        return dict(payload) if isinstance(payload, dict) else json.loads(str(payload))

    async def resolve_and_lookup_exact_cache(
        self,
        *,
        ticker_or_cik: str,
        cutoff: datetime,
        exact_hash: str,
    ) -> tuple[UniverseIssuer | None, dict[str, Any] | None]:
        key = ticker_or_cik.strip()
        padded = key.zfill(10)
        sql = """
            WITH issuer AS (
                SELECT cik, ticker, legal_name, security_type, supply_chain_layer,
                       xbrl_taxonomy, native_currency
                FROM gold_company_dim
                WHERE (UPPER(ticker) = UPPER(%s) OR cik = %s)
                  AND effective_from <= %s::date
                  AND (effective_to IS NULL OR %s::date < effective_to)
                ORDER BY effective_from DESC
                LIMIT 1
            )
            SELECT i.cik, i.ticker, i.legal_name, i.security_type,
                   i.supply_chain_layer, i.xbrl_taxonomy, i.native_currency,
                   e.response_json
            FROM issuer i
            LEFT JOIN ops_exact_cache e
              ON e.cik = i.cik AND e.exact_hash = %s
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (key, padded, cutoff, cutoff, exact_hash))
                row = await cur.fetchone()
        if row is None:
            return None, None
        issuer = UniverseIssuer(
            cik=str(row["cik"]).strip(),
            legal_name=str(row["legal_name"]),
            ticker=str(row["ticker"]),
            security_type=row["security_type"],
            supply_chain_layer=str(row["supply_chain_layer"]),
            forms=[],
            xbrl_taxonomy=row["xbrl_taxonomy"],
            native_currency=str(row["native_currency"]),
        )
        resp = row.get("response_json")
        if resp is None:
            return issuer, None
        cached = dict(resp) if isinstance(resp, dict) else json.loads(str(resp))
        return issuer, cached

    async def write_exact_cache(
        self,
        *,
        exact_hash: str,
        cik: str,
        as_of_cutoff: datetime,
        normalized_query: str,
        prompt_version: str,
        corpus_version: str,
        response_json: dict[str, Any],
    ) -> None:
        sql = """
            INSERT INTO ops_exact_cache (
                exact_hash, cik, as_of_cutoff, normalized_query,
                prompt_version, corpus_version, response_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (exact_hash) DO NOTHING
        """
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    sql,
                    (
                        exact_hash,
                        cik,
                        as_of_cutoff,
                        normalized_query[:500],
                        prompt_version,
                        corpus_version,
                        json.dumps(response_json, default=str),
                    ),
                )

    async def lookup_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
    ) -> list[float] | None:
        sql = """
            SELECT embedding::text AS vec_text
            FROM ops_query_embeddings
            WHERE query_hash = %s AND embed_model_version = %s
            LIMIT 1
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, (query_hash, embed_model_version))
                row = await cur.fetchone()
        if row is None or not row.get("vec_text"):
            return None
        raw = str(row["vec_text"]).strip("[] ")
        return [float(x) for x in raw.split(",") if x]

    async def write_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
        normalized_query: str,
        embedding: list[float],
    ) -> None:
        vec_literal = "[" + ",".join(f"{x:.8f}" for x in embedding) + "]"
        sql = """
            INSERT INTO ops_query_embeddings (
                query_hash, embed_model_version, normalized_query, embedding
            ) VALUES (%s, %s, %s, %s::halfvec)
            ON CONFLICT (query_hash, embed_model_version) DO NOTHING
        """
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    sql,
                    (query_hash, embed_model_version, normalized_query[:500], vec_literal),
                )

    async def get_supply_chain_subgraph(
        self,
        *,
        root_cik: str,
        as_of_cutoff: datetime,
        max_hops: int = 2,
    ) -> list[SupplyChainEdge]:
        norm_cik = root_cik.zfill(10)
        bounded_hops = max(1, min(int(max_hops), 2))
        cte_sql = """
            WITH RECURSIVE graph_walk AS (
                SELECT
                    e.edge_id, e.source_cik, e.target_cik, e.source_ticker, e.target_ticker,
                    e.disclosing_cik, e.relation_type, e.source_accession, e.form_type,
                    e.filed_at_utc, e.valid_from, e.valid_to, e.extracted_at_utc,
                    e.source_chunk_id, e.evidence_span, e.confidence, e.extractor_version,
                    1 AS hop
                FROM gold_supply_chain_edges e
                WHERE e.filed_at_utc <= %s
                  AND (e.source_cik = %s OR e.target_cik = %s)
                UNION ALL
                SELECT
                    nxt.edge_id, nxt.source_cik, nxt.target_cik, nxt.source_ticker,
                    nxt.target_ticker, nxt.disclosing_cik, nxt.relation_type,
                    nxt.source_accession, nxt.form_type, nxt.filed_at_utc,
                    nxt.valid_from, nxt.valid_to, nxt.extracted_at_utc,
                    nxt.source_chunk_id, nxt.evidence_span, nxt.confidence,
                    nxt.extractor_version, gw.hop + 1 AS hop
                FROM gold_supply_chain_edges nxt
                JOIN graph_walk gw
                  ON (
                      nxt.source_cik IN (gw.source_cik, gw.target_cik)
                      OR nxt.target_cik IN (gw.source_cik, gw.target_cik)
                  )
                WHERE gw.hop < %s
                  AND nxt.filed_at_utc <= %s
            )
            SELECT DISTINCT ON (edge_id)
                edge_id, source_cik, target_cik, source_ticker, target_ticker,
                disclosing_cik, relation_type, source_accession, form_type,
                filed_at_utc, valid_from, valid_to, extracted_at_utc,
                source_chunk_id, evidence_span, confidence, extractor_version
            FROM graph_walk
            ORDER BY edge_id, hop ASC
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    cte_sql,
                    (as_of_cutoff, norm_cik, norm_cik, bounded_hops, as_of_cutoff),
                )
                rows = await cur.fetchall()
        return [
            SupplyChainEdge(
                edge_id=str(r["edge_id"]),
                source_cik=str(r["source_cik"]).strip(),
                target_cik=str(r["target_cik"]).strip(),
                source_ticker=str(r["source_ticker"]),
                target_ticker=str(r["target_ticker"]),
                disclosing_cik=str(r["disclosing_cik"]).strip(),
                relation_type=r["relation_type"],
                source_accession=str(r["source_accession"]),
                form_type=str(r["form_type"]),
                filed_at_utc=r["filed_at_utc"],
                valid_from=r["valid_from"],
                valid_to=r["valid_to"],
                extracted_at_utc=r["extracted_at_utc"],
                source_chunk_id=str(r["source_chunk_id"]),
                evidence_span=str(r["evidence_span"]),
                confidence=float(r["confidence"]),
                extractor_version=str(r["extractor_version"]),
            )
            for r in rows
        ]


@dataclass(frozen=True)
class InMemoryChunkRecord:
    """In-memory filing chunk record with PIT timestamp and optional vector."""

    candidate: RetrievalCandidate
    filed_at_utc: datetime
    embedding: Sequence[float] = ()


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class InMemoryResearchStore:
    """In-memory ``ResearchStore`` adapter for unit and integration tests."""

    issuers: list[UniverseIssuer] = field(default_factory=list)
    fundamentals: list[dict[str, Any]] = field(default_factory=list)
    risk_diffs: list[dict[str, Any]] = field(default_factory=list)
    shocks: list[dict[str, object]] = field(default_factory=list)
    chunks: list[InMemoryChunkRecord] = field(default_factory=list)
    flag_counts_by_day: dict[str, int] = field(default_factory=dict)
    semantic_cache: list[dict[str, Any]] = field(default_factory=list)
    traces: list[QueryTraceRecord] = field(default_factory=list)
    supply_chain_edges: list[SupplyChainEdge] = field(default_factory=list)
    exact_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    query_embeddings: dict[tuple[str, str], list[float]] = field(default_factory=dict)

    async def ping(self) -> None:
        return None

    async def increment_daily_flag(self, flag_date: date, *, max_per_day: int = 15) -> int | None:
        key = flag_date.isoformat()
        count = self.flag_counts_by_day.get(key, 0)
        if count >= max_per_day:
            return None
        self.flag_counts_by_day[key] = count + 1
        return self.flag_counts_by_day[key]

    async def resolve_issuer_at_cutoff(
        self, ticker_or_cik: str, cutoff: datetime
    ) -> UniverseIssuer | None:
        _ = cutoff
        needle = ticker_or_cik.strip().upper()
        padded = needle.zfill(10)
        for issuer in self.issuers:
            if issuer.ticker.upper() == needle or issuer.cik == padded:
                return issuer
        return None

    async def get_pit_fundamentals(self, cik: str, cutoff: datetime) -> list[dict[str, Any]]:
        norm = cik.zfill(10)
        eligible = [
            f
            for f in self.fundamentals
            if str(f.get("cik", "")).zfill(10) == norm
            and isinstance(f.get("filed_at_utc"), datetime)
            and f["filed_at_utc"] <= cutoff
        ]
        eligible.sort(
            key=lambda f: (f["filed_at_utc"], str(f.get("accession_number", ""))),
            reverse=True,
        )
        seen: set[tuple[str, Any, Any]] = set()
        latest: list[dict[str, Any]] = []
        for row in eligible:
            key = (
                str(row.get("canonical_kpi", "")),
                row.get("period_start_date"),
                row.get("period_end_date"),
            )
            if key not in seen:
                seen.add(key)
                latest.append(dict(row))
        return latest

    async def get_risk_diffs(
        self, cik: str, cutoff: datetime, *, limit: int = 3
    ) -> list[dict[str, Any]]:
        norm = cik.zfill(10)
        eligible = [
            dict(d)
            for d in self.risk_diffs
            if str(d.get("cik", "")).zfill(10) == norm
            and isinstance(d.get("filed_at_utc"), datetime)
            and d["filed_at_utc"] <= cutoff
        ]
        eligible.sort(key=lambda d: d["filed_at_utc"], reverse=True)
        return eligible[:limit]

    async def get_shocks(
        self, cik: str, cutoff: datetime, *, limit: int = 25
    ) -> list[dict[str, object]]:
        norm = cik.zfill(10)
        eligible: list[dict[str, object]] = []
        for s in self.shocks:
            if str(s.get("cik", "")).zfill(10) != norm:
                continue
            ev_ts = s.get("event_ts_utc")
            if isinstance(ev_ts, datetime) and ev_ts <= cutoff:
                eligible.append(dict(s))
        eligible.sort(key=lambda s: str(s.get("trade_date", "")), reverse=True)
        return eligible[:limit]

    async def search_dense_chunks(
        self,
        *,
        query_embedding: list[float],
        as_of_cutoff: datetime,
        cik: str | None = None,
        embedding_model_id: str | None = None,
        limit: int = 40,
    ) -> list[RetrievalCandidate]:
        _ = embedding_model_id
        norm = cik.zfill(10) if cik else None
        eligible = [
            rec
            for rec in self.chunks
            if rec.filed_at_utc <= as_of_cutoff
            and (norm is None or rec.candidate.cik.zfill(10) == norm)
        ]
        eligible.sort(
            key=lambda rec: _cosine_sim(query_embedding, rec.embedding),
            reverse=True,
        )
        return [rec.candidate for rec in eligible[:limit]]

    async def search_sparse_chunks(
        self,
        *,
        tsquery_terms: str,
        as_of_cutoff: datetime,
        cik: str | None = None,
        limit: int = 20,
    ) -> list[RetrievalCandidate]:
        norm = cik.zfill(10) if cik else None
        tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9]{3,}", tsquery_terms)
            if t.upper() != "OR"
        ]
        scored: list[tuple[int, RetrievalCandidate]] = []
        for rec in self.chunks:
            if rec.filed_at_utc > as_of_cutoff:
                continue
            if norm is not None and rec.candidate.cik.zfill(10) != norm:
                continue
            hay = rec.candidate.content_md.lower()
            hits = sum(1 for tok in tokens if tok in hay) if tokens else 1
            if hits > 0:
                scored.append((hits, rec.candidate))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [cand for _, cand in scored[:limit]]

    async def get_parsed_sections(
        self,
        *,
        cik: str,
        as_of_cutoff: datetime,
    ) -> dict[str, int]:
        norm = cik.zfill(10)
        totals: dict[str, int] = {}
        for rec in self.chunks:
            if rec.filed_at_utc <= as_of_cutoff and rec.candidate.cik.zfill(10) == norm:
                sc = rec.candidate.section_code
                totals[sc] = totals.get(sc, 0) + len(rec.candidate.content_md)
        return totals

    async def lookup_semantic_cache(
        self,
        *,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        query_embedding: list[float],
        similarity_floor: float = 0.97,
    ) -> dict[str, Any] | None:
        best_sim = -1.0
        best_resp: dict[str, Any] | None = None
        for entry in self.semantic_cache:
            if (
                entry["cik_or_watermark"] != cik_or_watermark
                or entry["as_of_cutoff"] != as_of_cutoff
                or entry["prompt_version"] != prompt_version
                or entry["access_mode"] != access_mode
                or entry["embedding_model_id"] != embedding_model_id
                or entry["generator_model_id"] != generator_model_id
                or entry["extracted_cik"] != extracted_cik
                or entry["extracted_fiscal_period"] != extracted_fiscal_period
                or entry["extracted_kpi"] != extracted_kpi
            ):
                continue
            sim = _cosine_sim(query_embedding, entry["query_embedding"])
            if sim >= similarity_floor and sim > best_sim:
                best_sim = sim
                best_resp = dict(entry["response_json"])
        return best_resp

    async def write_semantic_cache(
        self,
        *,
        cache_id: str,
        cik_or_watermark: str,
        as_of_cutoff: datetime,
        prompt_version: str,
        access_mode: str,
        embedding_model_id: str,
        generator_model_id: str,
        query_text: str,
        query_embedding: list[float],
        extracted_cik: str | None,
        extracted_fiscal_period: str | None,
        extracted_kpi: str | None,
        response_json: dict[str, Any],
    ) -> None:
        self.semantic_cache.append(
            {
                "cache_id": cache_id,
                "cik_or_watermark": cik_or_watermark,
                "as_of_cutoff": as_of_cutoff,
                "prompt_version": prompt_version,
                "access_mode": access_mode,
                "embedding_model_id": embedding_model_id,
                "generator_model_id": generator_model_id,
                "query_text": query_text,
                "query_embedding": list(query_embedding),
                "extracted_cik": extracted_cik,
                "extracted_fiscal_period": extracted_fiscal_period,
                "extracted_kpi": extracted_kpi,
                "response_json": dict(response_json),
            }
        )

    async def record_query_trace(self, trace: QueryTraceRecord) -> None:
        self.traces.append(trace)

    async def list_recent_traces(self, *, limit: int = 20) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in reversed(self.traces[-limit:])]

    async def get_query_trace(self, trace_id: str) -> dict[str, Any] | None:
        for t in reversed(self.traces):
            if t.trace_id == trace_id:
                return t.model_dump(mode="json")
        return None

    async def lookup_exact_cache(self, exact_hash: str) -> dict[str, Any] | None:
        hit = self.exact_cache.get(exact_hash)
        return dict(hit) if hit is not None else None

    async def resolve_and_lookup_exact_cache(
        self,
        *,
        ticker_or_cik: str,
        cutoff: datetime,
        exact_hash: str,
    ) -> tuple[UniverseIssuer | None, dict[str, Any] | None]:
        issuer = await self.resolve_issuer_at_cutoff(ticker_or_cik, cutoff)
        cached = await self.lookup_exact_cache(exact_hash)
        return issuer, cached

    async def write_exact_cache(
        self,
        *,
        exact_hash: str,
        cik: str,
        as_of_cutoff: datetime,
        normalized_query: str,
        prompt_version: str,
        corpus_version: str,
        response_json: dict[str, Any],
    ) -> None:
        _ = (cik, as_of_cutoff, normalized_query, prompt_version, corpus_version)
        self.exact_cache.setdefault(exact_hash, dict(response_json))

    async def lookup_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
    ) -> list[float] | None:
        vec = self.query_embeddings.get((query_hash, embed_model_version))
        return list(vec) if vec is not None else None

    async def write_query_embedding(
        self,
        *,
        query_hash: str,
        embed_model_version: str,
        normalized_query: str,
        embedding: list[float],
    ) -> None:
        _ = normalized_query
        self.query_embeddings.setdefault((query_hash, embed_model_version), list(embedding))

    async def get_supply_chain_subgraph(
        self,
        *,
        root_cik: str,
        as_of_cutoff: datetime,
        max_hops: int = 2,
    ) -> list[SupplyChainEdge]:
        norm_cik = root_cik.zfill(10)
        bounded_hops = max(1, min(int(max_hops), 2))
        pit_edges = [e for e in self.supply_chain_edges if e.filed_at_utc <= as_of_cutoff]
        frontier: set[str] = {norm_cik}
        collected: dict[str, SupplyChainEdge] = {}
        for _ in range(bounded_hops):
            next_frontier: set[str] = set()
            for e in pit_edges:
                if e.source_cik in frontier or e.target_cik in frontier:
                    collected[e.edge_id] = e
                    next_frontier.add(e.source_cik)
                    next_frontier.add(e.target_cik)
            frontier |= next_frontier
        return list(collected.values())
