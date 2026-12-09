"""Smoke test covering REST, SSE, MCP Streamable HTTP, and A2A v1.0."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, date, datetime
from typing import Any

import httpx
from fastapi.testclient import TestClient

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.serving.app import create_app
from sec_research_copilot.serving.orchestrator import CopilotOrchestrator
from sec_research_copilot.storage import InMemoryChunkRecord, InMemoryResearchStore


def _assert_endpoints(client: Any, prefix: str = "") -> None:
    """Verify REST, SSE, MCP, and A2A v1.0 endpoints using httpx or TestClient."""
    # 1. REST liveness + fundamentals + BYO-Token 401 guard + SSE
    hz = client.get(f"{prefix}/healthz")
    assert hz.status_code == 200, f"/healthz failed: {hz.status_code}"
    assert hz.json()["status"] == "ok"

    fund = client.get(f"{prefix}/api/v1/fundamentals/NVDA")
    assert fund.status_code == 200, f"/fundamentals failed: {fund.status_code}"
    assert fund.json()["cik"] == "0001045810"

    ohlcv = client.get(f"{prefix}/api/v1/ohlcv/NVDA")
    assert ohlcv.status_code == 401, f"Expected 401 without X-Tiingo-Token, got {ohlcv.status_code}"

    sse = client.post(
        f"{prefix}/api/v1/query/stream",
        json={"query": "What are NVDA key supply chain risks?", "ticker": "NVDA"},
    )
    assert sse.status_code == 200, f"SSE stream failed: {sse.status_code}"
    assert "event: stage" in sse.text
    assert "event: answer" in sse.text

    graph = client.get(f"{prefix}/graph/NVDA")
    assert graph.status_code == 200, f"/graph/NVDA failed: {graph.status_code}"
    assert graph.json()["ticker"] == "NVDA"
    assert "traversal" in graph.json()
    assert "shock_exposure" in graph.json()

    # 2. MCP Streamable HTTP initialize + tools/list
    mcp_headers = {"Accept": "application/json, text/event-stream"}
    init = client.post(
        f"{prefix}/mcp/",
        headers=mcp_headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "smoke-test", "version": "1.0.0"},
            },
        },
    )
    assert init.status_code == 200, f"MCP initialize failed: {init.status_code}"

    tools = client.post(
        f"{prefix}/mcp/",
        headers=mcp_headers,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert tools.status_code == 200, f"MCP tools/list failed: {tools.status_code}"
    names = {t["name"] for t in tools.json()["result"]["tools"]}
    assert "get_pit_fundamentals" in names
    assert "trace_supply_chain_exposure" in names

    # 3. A2A v1.0 Agent Card + SendMessage
    card = client.get(f"{prefix}/.well-known/agent-card.json")
    assert card.status_code == 200, f"Agent card failed: {card.status_code}"
    assert "supportedInterfaces" in card.json()

    a2a = client.post(
        f"{prefix}/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "smoke-1",
            "method": "SendMessage",
            "params": {"message": {"role": "ROLE_USER", "parts": [{"text": "NVDA revenue?"}]}},
        },
    )
    assert a2a.status_code == 200, f"A2A SendMessage failed: {a2a.status_code}"
    assert a2a.headers.get("a2a-version") == "1.0"

    a2a_graph = client.post(
        f"{prefix}/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "smoke-2",
            "method": "SendMessage",
            "params": {
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{"text": "Trace supply-chain exposure for NVDA as of 2026-06-01"}],
                }
            },
        },
    )
    assert a2a_graph.status_code == 200, f"A2A graph failed: {a2a_graph.status_code}"
    assert "shock_exposure" in a2a_graph.json()["result"]["message"]["parts"][0]["text"]


def run_in_memory_smoke_test() -> None:
    """Run end-to-end REST, SSE, MCP, and A2A smoke test against InMemoryResearchStore."""
    store = InMemoryResearchStore(
        chunks=[
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="0001045810-26-000020#RISK_FACTORS#0001",
                    cik="0001045810",
                    accession_number="0001045810-26-000020",
                    form_type="10-K",
                    filing_date=date(2026, 2, 26),
                    section_code="RISK_FACTORS",
                    content_md="Supply chain concentration and foundry capacity risks remain key.",
                ),
                filed_at_utc=datetime(2026, 2, 26, 21, 0, tzinfo=UTC),
            )
        ]
    )
    cfg = Settings(
        database_url=None,
        direct_database_url=None,
        gemini_api_key=None,
        groq_api_key=None,
        openrouter_api_key=None,
    )
    app = create_app(cfg)
    app.state.orchestrator = CopilotOrchestrator(settings=cfg, store=store)
    with TestClient(app) as client:
        _assert_endpoints(client, prefix="")
    print("Smoke test PASSED (in-memory)")


def run_smoke_test(base_url: str) -> None:
    """Verify REST, SSE, MCP, and A2A v1.0 endpoints against a deployed service."""
    root = base_url.rstrip("/")
    with httpx.Client(timeout=60.0) as client:
        _assert_endpoints(client, prefix=root)
    print(f"Smoke test PASSED against {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run REST/SSE/MCP/A2A smoke test")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SMOKE_BASE_URL", ""),
        help="Deployed base URL (defaults to in-memory TestClient when omitted)",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Run against FastAPI TestClient + InMemoryResearchStore",
    )
    args = parser.parse_args()
    try:
        if args.in_memory or not args.base_url:
            run_in_memory_smoke_test()
        else:
            run_smoke_test(args.base_url)
    except Exception as exc:
        print(f"Smoke test FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
