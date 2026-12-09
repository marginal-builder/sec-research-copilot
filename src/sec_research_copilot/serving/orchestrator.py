"""Shared Phase 1 orchestrator used identically by REST, MCP, and A2A."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    RiskDiffItem,
    RiskDiffMode,
    RiskDiffReport,
    UniverseIssuer,
    load_universe,
    normalize_as_of_cutoff,
)
from sec_research_copilot.rag.embedder import (
    EmbeddingQuotaExhaustedError,
    GeminiEmbedder,
)
from sec_research_copilot.rag.guardrails import (
    GroqPromptGuard,
    deterministic_injection_check,
)
from sec_research_copilot.rag.retrieval import (
    CloudflareReranker,
    RetrievalCandidate,
    fts_only_search_store,
    hybrid_search_store,
    is_quantitative_kpi_query,
)
from sec_research_copilot.rag.synthesizer import (
    MultiProviderSynthesizer,
    run_grounded_pipeline,
)
from sec_research_copilot.serving.graph_service import (
    build_shock_exposure_trace,
    traverse_supply_chain,
)

if TYPE_CHECKING:
    from sec_research_copilot.storage.research_store import ResearchStore


class UnknownTickerError(ValueError):
    """Raised when a ticker or CIK is outside the governed universe."""


class InvalidQueryError(ValueError):
    """Raised when query text is degenerate or ``as_of_date`` is in the future."""


def validate_query_inputs(query: str, as_of_date: str | None) -> datetime | None:
    """Fast-fail validation for degenerate queries and future ``as_of_date`` cutoffs."""
    alnum_count = len(re.findall(r"[A-Za-z0-9]", query or ""))
    if alnum_count < 3:
        raise InvalidQueryError(
            "Query must contain at least 3 alphanumeric characters."
        )
    cutoff = normalize_as_of_cutoff(as_of_date)
    if cutoff is not None:
        today_end = datetime.now(tz=UTC).replace(hour=23, minute=59, second=59, microsecond=999999)
        if cutoff > today_end:
            raise InvalidQueryError(
                f"Future as_of_date '{cutoff.date().isoformat()}' is not allowed."
            )
    return cutoff


class CopilotOrchestrator:
    """Stateless Phase 1 orchestrator enforcing PIT cutoffs and universe allowlists."""

    def __init__(
        self,
        universe_path: Path = Path("config/universe.yaml"),
        settings: Settings | None = None,
        store: ResearchStore | None = None,
        embedder: Any | None = None,
    ) -> None:
        self._issuers = load_universe(universe_path)
        self._settings = settings or Settings()
        self._store = store
        self._embedder = embedder
        self._by_ticker: dict[str, UniverseIssuer] = {
            issuer.ticker.upper(): issuer for issuer in self._issuers
        }
        self._by_cik: dict[str, UniverseIssuer] = {
            issuer.cik: issuer for issuer in self._issuers
        }
        self._guard = GroqPromptGuard(self._settings.groq_api_key)
        self._synthesizer = MultiProviderSynthesizer(self._settings)
        self._reranker = CloudflareReranker(
            self._settings.cloudflare_account_id, self._settings.cloudflare_api_token
        )

    def resolve_issuer(self, ticker_or_cik: str) -> UniverseIssuer:
        """Resolve a ticker or 10-digit CIK against the governed universe."""
        key = ticker_or_cik.strip().upper()
        if key in self._by_ticker:
            return self._by_ticker[key]
        padded = key.zfill(10)
        if padded in self._by_cik:
            return self._by_cik[padded]
        raise UnknownTickerError(
            f"Ticker or CIK '{ticker_or_cik}' is not in the governed universe."
        )

    def list_issuers(self) -> list[UniverseIssuer]:
        """Return all issuers in the governed universe."""
        return list(self._issuers)

    async def answer_query(
        self,
        query: str,
        ticker: str | None = None,
        as_of_date: str | None = None,
        store: ResearchStore | None = None,
        on_stage: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    ) -> CitationAnswer:
        """Execute the full PIT grounded query lifecycle across REST, MCP, and A2A."""
        cutoff = validate_query_inputs(query, as_of_date)
        layer1 = deterministic_injection_check(query)
        if not layer1.allowed:
            return CitationAnswer(
                answer="Insufficient grounded evidence in filed documents.",
                claims=[],
                abstained=True,
                abstention_reason=layer1.reason,
                as_of_cutoff=cutoff,
                route_taken="blocked_guardrail",
                verifier_passed=False,
            )
        active_store = store or self._store
        effective_cutoff = cutoff or datetime.now(tz=UTC)
        issuer: UniverseIssuer | None = None
        if ticker:
            issuer = await self.resolve_issuer_at_cutoff(
                ticker, effective_cutoff, store=active_store
            )

        candidates: list[RetrievalCandidate] = []
        reranker_skipped = False
        query_embedding: list[float] | None = None
        fundamentals: list[dict[str, Any]] = []
        risk_diffs: list[dict[str, Any]] = []
        extra_errors: dict[str, str] = {}
        prefer_section = "MDA" if is_quantitative_kpi_query(query) else None

        if on_stage is not None:
            await on_stage("retrieval", {"ticker": issuer.ticker if issuer else ticker})

        if active_store is not None:
            if issuer is not None:
                fund_resp = await self.get_pit_fundamentals(
                    ticker=issuer.ticker, as_of_date=as_of_date, store=active_store
                )
                raw_facts = fund_resp.get("facts", [])
                if isinstance(raw_facts, list):
                    fundamentals = [f for f in raw_facts if isinstance(f, dict)]

                risk_diffs = await active_store.get_risk_diffs(
                    issuer.cik, effective_cutoff, limit=3
                )

            domicile = issuer.domicile_country if issuer else None
            role = issuer.sector_role if issuer else None
            embedder = self._embedder or (
                GeminiEmbedder(self._settings.gemini_api_key)
                if self._settings.gemini_api_key
                else None
            )
            if embedder is not None:
                try:
                    query_embedding = await embedder.embed_query(query)
                    ret = await hybrid_search_store(
                        active_store,
                        query_text=query,
                        query_embedding=query_embedding,
                        as_of_cutoff=effective_cutoff,
                        cik=issuer.cik if issuer else None,
                        domicile_country=domicile,
                        sector_role=role,
                        prefer_section=prefer_section,
                        reranker=self._reranker,
                    )
                    candidates = ret.chunks
                    reranker_skipped = ret.reranker_skipped
                except (httpx.HTTPError, EmbeddingQuotaExhaustedError) as exc:
                    extra_errors["embedder"] = type(exc).__name__
                    ret = await fts_only_search_store(
                        active_store,
                        query_text=query,
                        as_of_cutoff=effective_cutoff,
                        cik=issuer.cik if issuer else None,
                        domicile_country=domicile,
                        sector_role=role,
                        prefer_section=prefer_section,
                    )
                    candidates = ret.chunks
                    reranker_skipped = True
            else:
                ret = await fts_only_search_store(
                    active_store,
                    query_text=query,
                    as_of_cutoff=effective_cutoff,
                    cik=issuer.cik if issuer else None,
                    domicile_country=domicile,
                    sector_role=role,
                    prefer_section=prefer_section,
                )
                candidates = ret.chunks
                reranker_skipped = True

        answer, _trace = await run_grounded_pipeline(
            query=query,
            ticker=issuer.ticker if issuer else ticker,
            cik=issuer.cik if issuer else None,
            as_of_cutoff=cutoff,
            allowed_tickers=set(self._by_ticker.keys()),
            candidates=candidates,
            fundamentals=fundamentals,
            risk_diffs=risk_diffs,
            guard=self._guard,
            synthesizer=self._synthesizer,
            store=active_store,
            query_embedding=query_embedding,
            reranker_skipped=reranker_skipped,
            extra_errors=extra_errors,
            on_stage=on_stage,
        )
        return answer

    async def get_shocks(
        self,
        ticker: str,
        as_of_date: str | None = None,
        store: ResearchStore | None = None,
    ) -> dict[str, object]:
        """Return derived adjusted-return shock flags (zero raw OHLCV redistribution)."""
        active_store = store or self._store
        cutoff = normalize_as_of_cutoff(as_of_date)
        effective_cutoff = cutoff or datetime.now(tz=UTC)
        issuer = await self.resolve_issuer_at_cutoff(ticker, effective_cutoff, store=active_store)
        shocks: list[dict[str, object]] = []
        if active_store is not None:
            shocks = await active_store.get_shocks(issuer.cik, effective_cutoff, limit=25)
        return {
            "cik": issuer.cik,
            "ticker": issuer.ticker,
            "as_of_cutoff": cutoff.isoformat() if cutoff else None,
            "shocks": shocks,
            "mode": "public_demo_derived_only",
        }

    async def resolve_issuer_at_cutoff(
        self,
        ticker_or_cik: str,
        cutoff: datetime,
        store: ResearchStore | None = None,
    ) -> UniverseIssuer:
        """Resolve ticker -> CIK via ``gold_company_dim`` SCD2 at cutoff when DB is configured."""
        active_store = store or self._store
        if active_store is not None:
            resolved = await active_store.resolve_issuer_at_cutoff(ticker_or_cik, cutoff)
            if resolved is not None:
                return resolved
        return self.resolve_issuer(ticker_or_cik)

    async def get_pit_fundamentals(
        self,
        ticker: str,
        as_of_date: str | None = None,
        store: ResearchStore | None = None,
    ) -> dict[str, object]:
        """Return point-in-time fundamentals from Gold Postgres when configured."""
        active_store = store or self._store
        cutoff = normalize_as_of_cutoff(as_of_date)
        effective_cutoff = cutoff or datetime.now(tz=UTC)
        issuer = await self.resolve_issuer_at_cutoff(ticker, effective_cutoff, store=active_store)

        facts: list[dict[str, object]] = []
        status = "db_not_configured"
        if active_store is not None:
            facts = await active_store.get_pit_fundamentals(issuer.cik, effective_cutoff)
            status = "ok"

        return {
            "cik": issuer.cik,
            "ticker": issuer.ticker,
            "legal_name": issuer.legal_name,
            "native_currency": issuer.native_currency,
            "xbrl_taxonomy": issuer.xbrl_taxonomy,
            "as_of_cutoff": cutoff.isoformat() if cutoff else None,
            "facts": facts,
            "status": status,
        }

    async def get_risk_factor_diff(
        self,
        ticker: str,
        as_of_date: str | None = None,
        store: ResearchStore | None = None,
    ) -> RiskDiffReport:
        """Return PIT-filtered Risk Diff from ``gold_risk_diffs`` via ``ResearchStore``."""
        active_store = store or self._store
        cutoff = normalize_as_of_cutoff(as_of_date)
        effective_cutoff = cutoff or datetime.now(tz=UTC)
        issuer = await self.resolve_issuer_at_cutoff(ticker, effective_cutoff, store=active_store)
        if active_store is not None:
            rows = await active_store.get_risk_diffs(issuer.cik, effective_cutoff, limit=1)
            if rows:
                row = rows[0]
                raw_items = row.get("items_json") or []
                items = [
                    RiskDiffItem.model_validate(item)
                    for item in raw_items
                    if isinstance(item, dict)
                ]
                return RiskDiffReport(
                    cik=issuer.cik,
                    ticker=issuer.ticker,
                    current_accession=str(row.get("current_accession", "0000000000-00-000000")),
                    prior_accession=(
                        str(row["prior_accession"]) if row.get("prior_accession") else None
                    ),
                    diff_mode=RiskDiffMode(
                        str(row.get("diff_mode", RiskDiffMode.NO_MATERIAL_CHANGE_STUB.value))
                    ),
                    items=items,
                )
        mode = (
            RiskDiffMode.NOT_APPLICABLE_FPI
            if "20-F" in issuer.forms
            else RiskDiffMode.NO_MATERIAL_CHANGE_STUB
        )
        return RiskDiffReport(
            cik=issuer.cik,
            ticker=issuer.ticker,
            current_accession="0000000000-00-000000",
            prior_accession=None,
            diff_mode=mode,
            items=[],
        )

    async def trace_supply_chain_exposure(
        self,
        ticker: str,
        as_of_date: str | None = None,
        *,
        max_hops: int = 2,
        store: ResearchStore | None = None,
    ) -> dict[str, object]:
        """Return PIT-filtered 1-2 hop supply-chain subgraph and shock exposure."""
        if max_hops < 1 or max_hops > 2:
            raise InvalidQueryError("max_hops must be 1 or 2.")
        cutoff = validate_query_inputs(f"supply chain {ticker}", as_of_date)
        active_store = store or self._store
        effective_cutoff = cutoff or datetime.now(tz=UTC)
        issuer = await self.resolve_issuer_at_cutoff(ticker, effective_cutoff, store=active_store)
        edges = (
            await active_store.get_supply_chain_subgraph(
                root_cik=issuer.cik,
                as_of_cutoff=effective_cutoff,
                max_hops=max_hops,
            )
            if active_store is not None
            else []
        )
        trav = traverse_supply_chain(edges, issuer.cik, effective_cutoff, max_hops=max_hops)
        trace = build_shock_exposure_trace(
            edges, issuer.cik, issuer.ticker, effective_cutoff, max_hops=max_hops
        )
        return {
            "cik": issuer.cik,
            "ticker": issuer.ticker,
            "as_of_cutoff": effective_cutoff.isoformat(),
            "max_hops": max_hops,
            "traversal": trav.model_dump(mode="json"),
            "shock_exposure": trace.model_dump(mode="json"),
        }
