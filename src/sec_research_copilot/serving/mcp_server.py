"""Stateless MCP Streamable HTTP server exposing Phase 1 tools only."""

from __future__ import annotations

from mcp.server import MCPServer

from sec_research_copilot.contracts.models import CitationAnswer
from sec_research_copilot.serving.orchestrator import (
    CopilotOrchestrator,
    InvalidQueryError,
    UnknownTickerError,
)


def create_mcp_server(orchestrator: CopilotOrchestrator) -> MCPServer:
    """Create the Phase 1 MCP server (omits Phase 2 graph tools from tools/list)."""
    mcp = MCPServer(
        name="sec-research-copilot",
        version="1.0.0",
        instructions=(
            "Point-in-time SEC filing analyst and XBRL fundamental verifier. "
            "Research only, not investment advice."
        ),
    )

    @mcp.tool()
    async def get_pit_fundamentals(
        ticker: str,
        as_of_date: str | None = None,
    ) -> dict[str, object]:
        """Fetch point-in-time XBRL fundamentals for an issuer as of an optional UTC cutoff."""
        return await orchestrator.get_pit_fundamentals(ticker=ticker, as_of_date=as_of_date)

    @mcp.tool()
    async def search_sec_filings(
        query: str,
        ticker: str | None = None,
        as_of_date: str | None = None,
    ) -> dict[str, object]:
        """Search SEC filings with strict point-in-time cutoff and verbatim citations."""
        try:
            result = await orchestrator.answer_query(
                query=query, ticker=ticker, as_of_date=as_of_date
            )
        except (InvalidQueryError, UnknownTickerError) as exc:
            result = CitationAnswer(
                answer="Invalid query parameters.",
                claims=[],
                abstained=True,
                abstention_reason=str(exc),
                route_taken="validation_error",
                verifier_passed=False,
            )
        return result.model_dump(mode="json")

    @mcp.tool()
    async def get_risk_factor_diff(
        ticker: str,
        as_of_date: str | None = None,
    ) -> dict[str, object]:
        """Compare consecutive Risk Factor disclosures for an issuer."""
        report = await orchestrator.get_risk_factor_diff(ticker=ticker, as_of_date=as_of_date)
        return report.model_dump(mode="json")

    @mcp.tool()
    async def trace_supply_chain_exposure(
        ticker: str,
        as_of_date: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, object]:
        """Trace PIT-filtered 1-2 hop supply-chain exposure and competitor peers."""
        try:
            return await orchestrator.trace_supply_chain_exposure(
                ticker=ticker, as_of_date=as_of_date, max_hops=max_hops
            )
        except (InvalidQueryError, UnknownTickerError) as exc:
            return {"error": str(exc), "ticker": ticker, "abstained": True}

    return mcp
