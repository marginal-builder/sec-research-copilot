"""Shared Phase 1 orchestrator used identically by REST, MCP, and A2A."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    QueryTraceRecord,
    RiskDiffItem,
    RiskDiffMode,
    RiskDiffReport,
    UniverseIssuer,
    load_universe,
    normalize_as_of_cutoff,
)
from sec_research_copilot.rag.cache import PIPELINE_FINGERPRINT
from sec_research_copilot.rag.embedder import (
    EMBEDDING_MODEL_ID,
    Embedder,
    EmbeddingQuotaExhaustedError,
    create_embedder,
    resolve_embedding_model_id,
)
from sec_research_copilot.rag.guardrails import (
    GroqPromptGuard,
    deterministic_injection_check,
)
from sec_research_copilot.rag.retrieval import (
    CloudflareReranker,
    RetrievalCandidate,
    deduplicate_vintage_chunks,
    fts_only_search_store,
    hybrid_search_store,
    is_quantitative_kpi_query,
    plan_query_facets,
)
from sec_research_copilot.rag.synthesizer import (
    CORPUS_VERSION,
    PROMPT_VERSION,
    MultiProviderSynthesizer,
    run_grounded_pipeline,
)
from sec_research_copilot.serving.graph_service import (
    build_shock_exposure_trace,
    traverse_supply_chain,
)

if TYPE_CHECKING:
    from sec_research_copilot.storage.research_store import ResearchStore


def normalize_query_text(query: str) -> str:
    """Normalize query text for deterministic L1/L2 cache keys."""
    return " ".join(query.strip().lower().split())


def build_exact_cache_hash(
    *,
    cik: str | None,
    as_of_cutoff: datetime,
    normalized_query: str,
    prompt_version: str = PROMPT_VERSION,
    corpus_version: str = CORPUS_VERSION,
    embedding_model_id: str = EMBEDDING_MODEL_ID,
    pipeline_fingerprint: str = PIPELINE_FINGERPRINT,
) -> str:
    """Compute SHA-256 key for L1 ``ops_exact_cache``."""
    raw = (
        f"{cik or 'UNIVERSE'}|{as_of_cutoff.isoformat()}|"
        f"{normalized_query}|{prompt_version}|{corpus_version}|"
        f"{embedding_model_id}|{pipeline_fingerprint}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _facet_keywords(theme: str) -> tuple[str, ...]:
    if "Geopolitical" in theme:
        return (
            "export",
            "control",
            "tariff",
            "sanction",
            "china",
            "taiwan",
            "geopolit",
            "d:5",
            "usg",
        )
    if "Supply Chain" in theme:
        return (
            "supply",
            "foundry",
            "foundries",
            "wafer",
            "capacity",
            "shortage",
            "supplier",
            "lead time",
        )
    return ("revenue", "margin", "capex", "inventory", "income")


def _chunk_matches_facet(cand: RetrievalCandidate, theme: str) -> bool:
    low = cand.content_md.lower()
    return any(kw in low for kw in _facet_keywords(theme))


class UnknownTickerError(ValueError):
    """Raised when a ticker or CIK is outside the governed universe."""


class InvalidQueryError(ValueError):
    """Raised when query text is degenerate or ``as_of_date`` is in the future."""


def _parse_as_of_cutoff(as_of_date: str | None) -> datetime | None:
    """Parse ``as_of_date`` into a UTC cutoff or raise ``InvalidQueryError``."""
    try:
        return normalize_as_of_cutoff(as_of_date)
    except ValueError as exc:
        raise InvalidQueryError(
            f"Invalid as_of_date '{as_of_date}': expected YYYY-MM-DD."
        ) from exc


def validate_query_inputs(query: str, as_of_date: str | None) -> datetime | None:
    """Fast-fail validation for degenerate queries and future ``as_of_date`` cutoffs."""
    alnum_count = len(re.findall(r"[A-Za-z0-9]", query or ""))
    if alnum_count < 3:
        raise InvalidQueryError(
            "Query must contain at least 3 alphanumeric characters."
        )
    cutoff = _parse_as_of_cutoff(as_of_date)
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
        self._bg_tasks: set[asyncio.Task[Any]] = set()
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
        bypass_cache: bool = False,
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
                verifier_status="FAIL",
            )
        active_store = store or self._store
        now_utc = datetime.now(tz=UTC)
        effective_cutoff = cutoff or now_utc
        is_future_cutoff = effective_cutoff > now_utc

        embedder: Embedder | None = self._embedder or create_embedder(
            self._settings, for_serving=True
        )
        embed_model_id = (
            getattr(embedder, "model_id", resolve_embedding_model_id(self._settings))
            if embedder is not None
            else resolve_embedding_model_id(self._settings)
        )
        norm_q = normalize_query_text(query)
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()

        issuer: UniverseIssuer | None = None
        l1_hit: dict[str, Any] | None = None
        pre_cik: str | None = None
        if ticker:
            try:
                pre_cik = self.resolve_issuer(ticker).cik
            except UnknownTickerError:
                pre_cik = None
        exact_hash = build_exact_cache_hash(
            cik=pre_cik,
            as_of_cutoff=effective_cutoff,
            normalized_query=norm_q,
            embedding_model_id=embed_model_id,
        )

        # Single-RTT SCD2 issuer resolution + L1 Exact Canonical Cache Lookup
        if active_store is not None and not is_future_cutoff and not bypass_cache:
            if on_stage is not None:
                await on_stage("cache", {"tier": "L1"})
            if ticker and pre_cik is not None:
                issuer, l1_hit = await active_store.resolve_and_lookup_exact_cache(
                    ticker_or_cik=ticker,
                    cutoff=effective_cutoff,
                    exact_hash=exact_hash,
                )
            else:
                if ticker:
                    issuer = await self.resolve_issuer_at_cutoff(
                        ticker, effective_cutoff, store=active_store
                    )
                    exact_hash = build_exact_cache_hash(
                        cik=issuer.cik,
                        as_of_cutoff=effective_cutoff,
                        normalized_query=norm_q,
                        embedding_model_id=embed_model_id,
                    )
                l1_hit = await active_store.lookup_exact_cache(exact_hash)

            if l1_hit is not None:
                trace_id = f"tr_{int(time.time() * 1000)}"
                cached_ans = CitationAnswer.model_validate(l1_hit).model_copy(
                    update={
                        "cache_hit": True,
                        "cache_tier": "L1_HIT",
                        "trace_id": trace_id,
                    }
                )
                trace_rec = QueryTraceRecord(
                    trace_id=trace_id,
                    query_text=query,
                    as_of_cutoff=cutoff,
                    route_taken="l1_exact_cache",
                    cache_hit=True,
                    verified_claims_count=len(cached_ans.claims),
                    latency_ms=1.0,
                )

                async def _write_trace_bg() -> None:
                    try:
                        await active_store.record_query_trace(trace_rec)
                    except Exception:
                        pass

                bg = asyncio.create_task(_write_trace_bg())
                self._bg_tasks.add(bg)
                bg.add_done_callback(self._bg_tasks.discard)
                return cached_ans

        if ticker and issuer is None:
            issuer = await self.resolve_issuer_at_cutoff(
                ticker, effective_cutoff, store=active_store
            )
            exact_hash = build_exact_cache_hash(
                cik=issuer.cik,
                as_of_cutoff=effective_cutoff,
                normalized_query=norm_q,
                embedding_model_id=embed_model_id,
            )

        candidates: list[RetrievalCandidate] = []
        reranker_skipped = False
        retrieval_degraded = False
        uncovered_facets: list[str] = []
        query_embedding: list[float] | None = None
        fundamentals: list[dict[str, Any]] = []
        risk_diffs: list[dict[str, Any]] = []
        extra_errors: dict[str, str] = {}
        prefer_section = "MDA" if is_quantitative_kpi_query(query) else None

        if on_stage is not None:
            await on_stage("retrieval", {"ticker": issuer.ticker if issuer else ticker})

        missing_sections: list[str] = []
        if active_store is not None:
            if issuer is not None:
                parsed_secs = await active_store.get_parsed_sections(
                    cik=issuer.cik, as_of_cutoff=effective_cutoff
                )
                if parsed_secs:
                    missing_sections = [
                        sc
                        for sc in ("BUSINESS", "RISK_FACTORS", "MDA")
                        if parsed_secs.get(sc, 0) < 500
                    ]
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

            # L2 Persistent Query-Embedding Cache Lookup -> Embed only on miss
            query_embedding = await active_store.lookup_query_embedding(
                query_hash=q_hash, embed_model_version=embed_model_id
            )
            if query_embedding is None and embedder is not None:
                try:
                    query_embedding = await embedder.embed_query(query)
                    await active_store.write_query_embedding(
                        query_hash=q_hash,
                        embed_model_version=embed_model_id,
                        normalized_query=norm_q,
                        embedding=query_embedding,
                    )
                except (httpx.HTTPError, EmbeddingQuotaExhaustedError) as exc:
                    extra_errors["embedder"] = type(exc).__name__
                    retrieval_degraded = True

            if query_embedding is not None:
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
                    embedding_model_id=embed_model_id,
                )
                candidates = ret.chunks
                reranker_skipped = ret.reranker_skipped
            else:
                if embedder is None:
                    retrieval_degraded = True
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

            # Facet Coverage Gate: recover missing facets via targeted lexical pass
            sub_qs, required_themes = plan_query_facets(
                query, domicile_country=domicile, sector_role=role
            )
            if len(required_themes) >= 2:
                for idx_t, theme in enumerate(required_themes):
                    if any(_chunk_matches_facet(c, theme) for c in candidates):
                        continue
                    facet_q = sub_qs[min(idx_t + 1, len(sub_qs) - 1)] if len(sub_qs) > 1 else query
                    extra_ret = await fts_only_search_store(
                        active_store,
                        query_text=facet_q,
                        as_of_cutoff=effective_cutoff,
                        cik=issuer.cik if issuer else None,
                        domicile_country=domicile,
                        sector_role=role,
                        top_k=4,
                    )
                    existing_ids = {c.chunk_id for c in candidates}
                    added = [c for c in extra_ret.chunks if c.chunk_id not in existing_ids]
                    if added:
                        candidates = deduplicate_vintage_chunks([*candidates, *added])[:10]
                    if not any(_chunk_matches_facet(c, theme) for c in candidates):
                        uncovered_facets.append(theme)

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
            retrieval_degraded=retrieval_degraded,
            uncovered_facets=uncovered_facets,
            exact_hash=exact_hash,
            normalized_query=norm_q,
            embedding_model_id=embed_model_id,
            bypass_cache=bypass_cache,
            on_stage=on_stage,
        )
        if missing_sections:
            answer = answer.model_copy(update={"missing_sections": missing_sections})
        return answer

    async def get_trace(
        self,
        trace_id: str,
        store: ResearchStore | None = None,
    ) -> dict[str, Any] | None:
        """Fetch persisted telemetry trace by ``trace_id`` from ``ResearchStore``."""
        active_store = store or self._store
        if active_store is None:
            return None
        return await active_store.get_query_trace(trace_id)

    async def get_shocks(
        self,
        ticker: str,
        as_of_date: str | None = None,
        store: ResearchStore | None = None,
    ) -> dict[str, object]:
        """Return derived adjusted-return shock flags (zero raw OHLCV redistribution)."""
        active_store = store or self._store
        cutoff = _parse_as_of_cutoff(as_of_date)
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
        cutoff = _parse_as_of_cutoff(as_of_date)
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
        cutoff = _parse_as_of_cutoff(as_of_date)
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
