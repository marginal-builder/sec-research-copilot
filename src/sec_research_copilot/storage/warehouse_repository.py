"""WarehouseRepository seam: Protocol, Postgres, and InMemory adapters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

import psycopg

from sec_research_copilot.contracts.models import RiskDiffReport, UniverseIssuer
from sec_research_copilot.ingest.bronze import BronzeManifestRecord
from sec_research_copilot.ingest.fx import FxRateRow
from sec_research_copilot.transform.chunker import FilingChunk
from sec_research_copilot.transform.graph_extractor import SupplyChainEdge
from sec_research_copilot.transform.pit import GoldFundamentalFact, GoldShockEvent
from sec_research_copilot.transform.xbrl import SilverXbrlFact


@runtime_checkable
class WarehouseRepository(Protocol):
    """Write-side persistence interface for Bronze manifest, Silver, and Gold tables."""

    def load_bronze_manifest_shas(self) -> dict[tuple[str, str | None], str]:
        """Load latest SHA-256 per ``(feed_type, cik)`` from ``ops_bronze_manifest``."""

    def upsert_fx_rates(self, fx_rows: Sequence[FxRateRow]) -> int:
        """Upsert FRED H.10 FX rates into ``silver_fx_rates``."""

    def upsert_company_dim(self, issuer: UniverseIssuer) -> None:
        """Upsert issuer metadata into ``gold_company_dim``."""

    def upsert_silver_xbrl_facts(self, facts: Sequence[SilverXbrlFact]) -> int:
        """Upsert extracted XBRL facts into ``silver_xbrl_facts``."""

    def upsert_gold_fundamentals(self, facts: Sequence[GoldFundamentalFact]) -> int:
        """Upsert PIT-resolved fundamentals into ``gold_fundamentals_pit``."""

    def upsert_silver_daily_prices(
        self,
        prices: Sequence[tuple[str, str, date, float, float, int, float | None]],
    ) -> int:
        """Upsert Tiingo daily bars into ``silver_daily_prices``."""

    def upsert_gold_shocks(self, shocks: Sequence[GoldShockEvent]) -> int:
        """Upsert derived shock events into ``gold_shock_events``."""

    def get_existing_chunk_versions(
        self, accession_number: str, section_code: str
    ) -> list[tuple[str, str, str]]:
        """Return ``(chunk_id, chunking_version, parser_version)`` for a filing section."""

    def replace_section_chunks(
        self,
        *,
        accession_number: str,
        section_code: str,
        delete_existing: bool,
        embedded_pairs: Sequence[tuple[FilingChunk, list[float]]],
        embedding_model_id: str,
        embedding_dims: int,
        chunking_version: str,
    ) -> int:
        """Atomically replace (when requested) and insert embedded chunks."""

    def upsert_risk_diff(
        self,
        *,
        cik: str,
        ticker: str,
        form_type: str,
        current_accession: str,
        filed_at_utc: datetime,
        diff: RiskDiffReport,
    ) -> None:
        """Upsert structured Risk Diff into ``gold_risk_diffs``."""

    def insert_bronze_manifest(self, records: Sequence[BronzeManifestRecord]) -> int:
        """Insert new Bronze manifest records into ``ops_bronze_manifest``."""

    def upsert_supply_chain_edges(self, edges: Sequence[SupplyChainEdge]) -> int:
        """Idempotently upsert bitemporal Phase 2 edges into ``gold_supply_chain_edges``."""


class PostgresWarehouseRepository:
    """Synchronous Neon Postgres implementation of ``WarehouseRepository``."""

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    def load_bronze_manifest_shas(self) -> dict[tuple[str, str | None], str]:
        result: dict[tuple[str, str | None], str] = {}
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (feed_type, cik) feed_type, cik, sha256
                FROM ops_bronze_manifest
                ORDER BY feed_type, cik, fetched_at_utc DESC
                """
            )
            for feed_type, cik, digest in cur.fetchall():
                norm_cik = str(cik).strip() if cik is not None else None
                result[(str(feed_type), norm_cik)] = str(digest).strip()
        return result

    def upsert_fx_rates(self, fx_rows: Sequence[FxRateRow]) -> int:
        if not fx_rows:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO silver_fx_rates (
                    currency_pair, rate_date, raw_quote, quote_convention,
                    usd_per_native_unit, fx_source, is_carry_forward
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (currency_pair, rate_date) DO UPDATE SET
                    raw_quote = EXCLUDED.raw_quote,
                    usd_per_native_unit = EXCLUDED.usd_per_native_unit,
                    fx_source = EXCLUDED.fx_source,
                    is_carry_forward = EXCLUDED.is_carry_forward
                """,
                [
                    (
                        fx.currency_pair,
                        fx.rate_date,
                        fx.raw_quote,
                        fx.quote_convention,
                        fx.usd_per_native_unit,
                        fx.fx_source,
                        fx.is_carry_forward,
                    )
                    for fx in fx_rows
                ],
            )
        return len(fx_rows)

    def upsert_company_dim(self, issuer: UniverseIssuer) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO gold_company_dim (
                    cik, ticker, security_type, legal_name, supply_chain_layer,
                    xbrl_taxonomy, native_currency, effective_from, effective_to
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, DATE '1900-01-01', NULL)
                ON CONFLICT (cik, ticker, effective_from) DO UPDATE SET
                    legal_name = EXCLUDED.legal_name,
                    supply_chain_layer = EXCLUDED.supply_chain_layer
                """,
                (
                    issuer.cik,
                    issuer.ticker,
                    issuer.security_type,
                    issuer.legal_name,
                    issuer.supply_chain_layer,
                    issuer.xbrl_taxonomy,
                    issuer.native_currency,
                ),
            )

    def upsert_silver_xbrl_facts(self, facts: Sequence[SilverXbrlFact]) -> int:
        if not facts:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO silver_xbrl_facts (
                    cik, accession_number, form_type, filed_at_utc, canonical_kpi,
                    source_concept, taxonomy, period_start_date, period_end_date,
                    fiscal_year, fiscal_period, frame, native_value, native_currency,
                    fx_rate_date, fx_source, fx_conversion_method, usd_value
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (
                    cik, accession_number, canonical_kpi,
                    period_start_date, period_end_date
                ) DO UPDATE SET
                    native_value = EXCLUDED.native_value,
                    usd_value = EXCLUDED.usd_value,
                    fx_rate_date = EXCLUDED.fx_rate_date,
                    fx_source = EXCLUDED.fx_source
                """,
                [
                    (
                        sf.cik,
                        sf.accession_number,
                        sf.form_type,
                        sf.filed_at_utc,
                        sf.canonical_kpi,
                        sf.source_concept,
                        sf.taxonomy,
                        sf.period_start_date,
                        sf.period_end_date,
                        sf.fiscal_year,
                        sf.fiscal_period,
                        sf.frame,
                        sf.native_value,
                        sf.native_currency,
                        sf.fx_rate_date,
                        sf.fx_source,
                        sf.fx_conversion_method,
                        sf.usd_value,
                    )
                    for sf in facts
                ],
            )
        return len(facts)

    def upsert_gold_fundamentals(self, facts: Sequence[GoldFundamentalFact]) -> int:
        if not facts:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO gold_fundamentals_pit (
                    cik, canonical_kpi, period_start_date, period_end_date,
                    accession_number, form_type, filed_at_utc, fiscal_year,
                    fiscal_period, native_value, native_currency, fx_rate_date,
                    fx_source, fx_conversion_method, usd_value
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (
                    cik, canonical_kpi, period_start_date,
                    period_end_date, accession_number
                ) DO UPDATE SET
                    native_value = EXCLUDED.native_value,
                    usd_value = EXCLUDED.usd_value
                """,
                [
                    (
                        gf.cik,
                        gf.canonical_kpi,
                        gf.period_start_date,
                        gf.period_end_date,
                        gf.accession_number,
                        gf.form_type,
                        gf.filed_at_utc,
                        gf.fiscal_year,
                        gf.fiscal_period,
                        gf.native_value,
                        gf.native_currency,
                        gf.fx_rate_date,
                        gf.fx_source,
                        gf.fx_conversion_method,
                        gf.usd_value,
                    )
                    for gf in facts
                ],
            )
        return len(facts)

    def upsert_silver_daily_prices(
        self,
        prices: Sequence[tuple[str, str, date, float, float, int, float | None]],
    ) -> int:
        if not prices:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO silver_daily_prices (
                    cik, ticker, trade_date, close, adj_close, volume, daily_return_adj
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cik, ticker, trade_date) DO UPDATE SET
                    close = EXCLUDED.close,
                    adj_close = EXCLUDED.adj_close,
                    volume = EXCLUDED.volume,
                    daily_return_adj = EXCLUDED.daily_return_adj
                """,
                list(prices),
            )
        return len(prices)

    def upsert_gold_shocks(self, shocks: Sequence[GoldShockEvent]) -> int:
        if not shocks:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO gold_shock_events (
                    shock_id, cik, ticker, trade_date, adj_close,
                    daily_return_adj, threshold_pct, event_ts_utc
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cik, ticker, trade_date) DO UPDATE SET
                    adj_close = EXCLUDED.adj_close,
                    daily_return_adj = EXCLUDED.daily_return_adj
                """,
                [
                    (
                        sh.shock_id,
                        sh.cik,
                        sh.ticker,
                        sh.trade_date,
                        sh.adj_close,
                        sh.daily_return_adj,
                        sh.threshold_pct,
                        sh.event_ts_utc,
                    )
                    for sh in shocks
                ],
            )
        return len(shocks)

    def get_existing_chunk_versions(
        self, accession_number: str, section_code: str
    ) -> list[tuple[str, str, str]]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, chunking_version, parser_version
                FROM gold_filing_chunks
                WHERE accession_number = %s AND section_code = %s
                """,
                (accession_number, section_code),
            )
            return [(str(r[0]), str(r[1]), str(r[2])) for r in cur.fetchall()]

    def replace_section_chunks(
        self,
        *,
        accession_number: str,
        section_code: str,
        delete_existing: bool,
        embedded_pairs: Sequence[tuple[FilingChunk, list[float]]],
        embedding_model_id: str,
        embedding_dims: int,
        chunking_version: str,
    ) -> int:
        if not embedded_pairs and not delete_existing:
            return 0
        with self._conn.cursor() as cur:
            if delete_existing:
                cur.execute(
                    "DELETE FROM gold_filing_chunks "
                    "WHERE accession_number = %s AND section_code = %s",
                    (accession_number, section_code),
                )
            if embedded_pairs:
                cur.executemany(
                    """
                    INSERT INTO gold_filing_chunks (
                        chunk_id, cik, accession_number, form_type, filed_at_utc,
                        filing_date, section_code, chunk_index, content_md, token_count,
                        embedding, embedding_model_id, embedding_dims, chunking_version,
                        parser_version
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::halfvec, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.cik,
                            chunk.accession_number,
                            chunk.form_type,
                            chunk.filed_at_utc,
                            chunk.filing_date,
                            chunk.section_code,
                            chunk.chunk_index,
                            chunk.content_md,
                            chunk.token_count,
                            "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
                            embedding_model_id,
                            embedding_dims,
                            chunking_version,
                            chunk.parser_version,
                        )
                        for chunk, vec in embedded_pairs
                    ],
                )
        return len(embedded_pairs)

    def upsert_risk_diff(
        self,
        *,
        cik: str,
        ticker: str,
        form_type: str,
        current_accession: str,
        filed_at_utc: datetime,
        diff: RiskDiffReport,
    ) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO gold_risk_diffs (
                    diff_id, cik, ticker, current_accession, prior_accession,
                    form_type, filed_at_utc, diff_mode, items_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (cik, current_accession) DO UPDATE SET
                    diff_mode = EXCLUDED.diff_mode,
                    items_json = EXCLUDED.items_json
                """,
                (
                    f"{cik}:{current_accession}",
                    cik.zfill(10),
                    ticker,
                    current_accession,
                    diff.prior_accession,
                    form_type,
                    filed_at_utc,
                    diff.diff_mode.value,
                    json.dumps([i.model_dump(mode="json") for i in diff.items]),
                ),
            )

    def insert_bronze_manifest(self, records: Sequence[BronzeManifestRecord]) -> int:
        if not records:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO ops_bronze_manifest (
                    object_key, feed_type, cik, sha256, byte_size, fetched_at_utc
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (object_key) DO NOTHING
                """,
                [
                    (
                        rec.object_key,
                        rec.feed_type,
                        rec.cik,
                        rec.sha256,
                        rec.byte_size,
                        rec.fetched_at_utc,
                    )
                    for rec in records
                ],
            )
        return len(records)

    def upsert_supply_chain_edges(self, edges: Sequence[SupplyChainEdge]) -> int:
        if not edges:
            return 0
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO gold_supply_chain_edges (
                    edge_id, source_cik, target_cik, source_ticker, target_ticker,
                    disclosing_cik, relation_type, source_accession, form_type,
                    filed_at_utc, valid_from, valid_to, source_chunk_id,
                    evidence_span, confidence, extractor_version, extracted_at_utc
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (
                    source_cik, target_cik, relation_type, source_accession, extractor_version
                ) DO UPDATE SET
                    evidence_span = EXCLUDED.evidence_span,
                    confidence = EXCLUDED.confidence,
                    source_chunk_id = EXCLUDED.source_chunk_id,
                    extracted_at_utc = EXCLUDED.extracted_at_utc
                """,
                [
                    (
                        e.edge_id,
                        e.source_cik,
                        e.target_cik,
                        e.source_ticker,
                        e.target_ticker,
                        e.disclosing_cik,
                        e.relation_type,
                        e.source_accession,
                        e.form_type,
                        e.filed_at_utc,
                        e.valid_from,
                        e.valid_to,
                        e.source_chunk_id,
                        e.evidence_span,
                        e.confidence,
                        e.extractor_version,
                        e.extracted_at_utc,
                    )
                    for e in edges
                ],
            )
        return len(edges)


@dataclass
class InMemoryWarehouseRepository:
    """In-memory ``WarehouseRepository`` adapter for pipeline unit tests."""

    bronze_shas: dict[tuple[str, str | None], str] = field(default_factory=dict)
    fx_rates: list[FxRateRow] = field(default_factory=list)
    companies: dict[str, UniverseIssuer] = field(default_factory=dict)
    silver_facts: list[SilverXbrlFact] = field(default_factory=list)
    gold_facts: list[GoldFundamentalFact] = field(default_factory=list)
    daily_prices: list[tuple[str, str, date, float, float, int, float | None]] = field(
        default_factory=list
    )
    shocks: list[GoldShockEvent] = field(default_factory=list)
    chunks: dict[str, tuple[FilingChunk, list[float], str]] = field(default_factory=dict)
    risk_diffs: dict[str, RiskDiffReport] = field(default_factory=dict)
    manifest_records: list[BronzeManifestRecord] = field(default_factory=list)
    supply_chain_edges: dict[str, SupplyChainEdge] = field(default_factory=dict)

    def load_bronze_manifest_shas(self) -> dict[tuple[str, str | None], str]:
        return dict(self.bronze_shas)

    def upsert_fx_rates(self, fx_rows: Sequence[FxRateRow]) -> int:
        self.fx_rates.extend(fx_rows)
        return len(fx_rows)

    def upsert_company_dim(self, issuer: UniverseIssuer) -> None:
        self.companies[issuer.cik] = issuer

    def upsert_silver_xbrl_facts(self, facts: Sequence[SilverXbrlFact]) -> int:
        self.silver_facts.extend(facts)
        return len(facts)

    def upsert_gold_fundamentals(self, facts: Sequence[GoldFundamentalFact]) -> int:
        self.gold_facts.extend(facts)
        return len(facts)

    def upsert_silver_daily_prices(
        self,
        prices: Sequence[tuple[str, str, date, float, float, int, float | None]],
    ) -> int:
        self.daily_prices.extend(prices)
        return len(prices)

    def upsert_gold_shocks(self, shocks: Sequence[GoldShockEvent]) -> int:
        self.shocks.extend(shocks)
        return len(shocks)

    def get_existing_chunk_versions(
        self, accession_number: str, section_code: str
    ) -> list[tuple[str, str, str]]:
        return [
            (cid, chunking_ver, ch.parser_version)
            for cid, (ch, _, chunking_ver) in self.chunks.items()
            if ch.accession_number == accession_number and ch.section_code == section_code
        ]

    def replace_section_chunks(
        self,
        *,
        accession_number: str,
        section_code: str,
        delete_existing: bool,
        embedded_pairs: Sequence[tuple[FilingChunk, list[float]]],
        embedding_model_id: str,
        embedding_dims: int,
        chunking_version: str,
    ) -> int:
        _ = (embedding_model_id, embedding_dims)
        if delete_existing:
            to_del = [
                cid
                for cid, (ch, _, _) in self.chunks.items()
                if ch.accession_number == accession_number and ch.section_code == section_code
            ]
            for cid in to_del:
                del self.chunks[cid]
        for chunk, vec in embedded_pairs:
            self.chunks.setdefault(chunk.chunk_id, (chunk, vec, chunking_version))
        return len(embedded_pairs)

    def upsert_risk_diff(
        self,
        *,
        cik: str,
        ticker: str,
        form_type: str,
        current_accession: str,
        filed_at_utc: datetime,
        diff: RiskDiffReport,
    ) -> None:
        _ = (ticker, form_type, filed_at_utc)
        self.risk_diffs[f"{cik}:{current_accession}"] = diff

    def insert_bronze_manifest(self, records: Sequence[BronzeManifestRecord]) -> int:
        self.manifest_records.extend(records)
        return len(records)

    def upsert_supply_chain_edges(self, edges: Sequence[SupplyChainEdge]) -> int:
        for e in edges:
            key = (
                f"{e.source_cik}:{e.target_cik}:{e.relation_type}:"
                f"{e.source_accession}:{e.extractor_version}"
            )
            self.supply_chain_edges[key] = e
        return len(edges)
