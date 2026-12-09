"""FastAPI application exposing REST, thin Web UI, MCP Streamable HTTP, and A2A v1.0."""

from __future__ import annotations

import asyncio
import json
import os
import re
import resource
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel

from sec_research_copilot.contracts.config import (
    Settings,
    redact_sensitive_headers,
    redact_sensitive_text,
)
from sec_research_copilot.contracts.models import CitationAnswer, RiskDiffReport
from sec_research_copilot.ingest.tiingo import fetch_tiingo_eod
from sec_research_copilot.serving.mcp_server import create_mcp_server
from sec_research_copilot.serving.orchestrator import (
    CopilotOrchestrator,
    InvalidQueryError,
    UnknownTickerError,
)
from sec_research_copilot.serving.ui import render_index_html
from sec_research_copilot.storage import PostgresResearchStore, ResearchStore, create_neon_pool


class QueryRequest(BaseModel):
    """REST query payload."""

    query: str
    ticker: str | None = None
    as_of_date: str | None = None


class FlagRequest(BaseModel):
    """UI answer-flagging payload scrubbed for PII and capped at <=15/day."""

    query: str
    answer: str
    reason: str


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _current_rss_mb() -> float:
    """Read current process RSS in MB on Linux (/proc/self/status) or macOS."""
    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        with open(proc_status, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _extract_a2a_text(params: dict[str, Any]) -> str:
    """Extract user text from A2A v1.0 (or v0.3) message parts."""
    message = params.get("message", {})
    parts = message.get("parts", [])
    texts: list[str] = []
    for part in parts:
        if isinstance(part, dict):
            if "text" in part and isinstance(part["text"], str):
                texts.append(part["text"])
    return " ".join(texts).strip()


def _extract_a2a_routing(
    params: dict[str, Any],
    text: str,
    known_tickers: set[str],
) -> tuple[str | None, str | None, str, int]:
    """Extract structured ``(ticker, as_of_date, skill, max_hops)`` from A2A params/text."""
    meta = dict(params.get("metadata") or {})
    for part in params.get("message", {}).get("parts", []):
        if isinstance(part, dict) and isinstance(part.get("data"), dict):
            meta.update(part["data"])

    ticker = str(meta["ticker"]).upper() if meta.get("ticker") else None
    if ticker is None:
        for tok in re.findall(r"\b[A-Z]{2,5}\b", text):
            if tok in known_tickers:
                ticker = tok
                break

    as_of_date = str(meta["as_of_date"]) if meta.get("as_of_date") else None
    if as_of_date is None:
        m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
        if m_date:
            as_of_date = m_date.group(1)

    skill = str(meta.get("skill") or "").strip().lower()
    if not skill and re.search(r"(?i)\b(supply[\s\-]?chain|shock|exposure|graph|hops?)\b", text):
        skill = "supply-chain-exposure"

    max_hops = int(meta.get("max_hops") or 2)
    return ticker, as_of_date, skill or "sec-pit-research", max_hops


def create_app(
    settings: Settings | None = None,
    *,
    store: ResearchStore | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or Settings()
    flag_counts_by_day: dict[str, int] = {}
    pool = create_neon_pool(cfg) if store is None else None
    active_store: ResearchStore | None = (
        store if store is not None else (PostgresResearchStore(pool) if pool is not None else None)
    )
    orchestrator = CopilotOrchestrator(settings=cfg, store=active_store)
    mcp = create_mcp_server(orchestrator)
    mcp_http_app = mcp.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            if pool is not None:
                await pool.open()
                stack.push_async_callback(pool.close)
            await stack.enter_async_context(mcp_http_app.router.lifespan_context(mcp_http_app))
            yield

    app = FastAPI(
        title="SEC & Earnings Research Copilot",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.pool = pool
    app.state.orchestrator = orchestrator

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "environment": cfg.environment,
            "rss_mb": _current_rss_mb(),
            "db_configured": pool is not None,
        }

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if active_store is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unready", "reason": "database_url not configured"},
            )
        try:
            await active_store.ping()
            return JSONResponse(status_code=200, content={"status": "ready"})
        except Exception as exc:
            safe = redact_sensitive_text(str(exc))
            return JSONResponse(
                status_code=503,
                content={"status": "unready", "reason": safe},
            )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return render_index_html()

    @app.post("/api/v1/query", response_model=CitationAnswer)
    async def query_endpoint(
        payload: QueryRequest,
        request: Request,
        x_tiingo_token: str | None = Header(default=None),
    ) -> CitationAnswer:
        _ = redact_sensitive_headers(dict(request.headers))
        _ = x_tiingo_token
        try:
            return await orchestrator.answer_query(
                query=payload.query,
                ticker=payload.ticker,
                as_of_date=payload.as_of_date,
            )
        except InvalidQueryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/query/stream")
    async def query_stream_endpoint(
        payload: QueryRequest,
        request: Request,
        x_tiingo_token: str | None = Header(default=None),
    ) -> StreamingResponse:
        _ = redact_sensitive_headers(dict(request.headers))
        _ = x_tiingo_token

        async def event_stream() -> AsyncIterator[str]:
            yield ": ping\n\n"
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def on_stage(stage: str, meta: dict[str, Any]) -> None:
                await queue.put((stage, meta))

            async def _run() -> CitationAnswer:
                try:
                    return await orchestrator.answer_query(
                        query=payload.query,
                        ticker=payload.ticker,
                        as_of_date=payload.as_of_date,
                        on_stage=on_stage,
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_run())
            try:
                while True:
                    if await request.is_disconnected():
                        task.cancel()
                        return
                    item = await queue.get()
                    if item is None:
                        break
                    stage, meta = item
                    yield f"event: stage\ndata: {json.dumps({'stage': stage, **meta})}\n\n"

                result = await task
                if (
                    result.abstained
                    and result.abstention_reason
                    and "verification" in result.abstention_reason.lower()
                ):
                    yield f"event: verification_failed\ndata: {result.model_dump_json()}\n\n"
                else:
                    yield f"event: answer\ndata: {result.model_dump_json()}\n\n"
            except (InvalidQueryError, UnknownTickerError) as exc:
                err_json = json.dumps({"detail": str(exc)})
                yield f"event: error\ndata: {err_json}\n\n"
            except Exception as exc:
                exc_name = type(exc).__name__
                if exc_name == "PoolTimeout":
                    detail = "Database connection timed out. Please try again shortly."
                else:
                    detail = f"Internal stream error: {exc_name}"
                err_json = json.dumps({"detail": detail})
                yield f"event: error\ndata: {err_json}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v1/fundamentals/{ticker}")
    @app.get("/fundamentals/{ticker}")
    async def fundamentals_endpoint(
        ticker: str,
        as_of_date: str | None = None,
    ) -> dict[str, object]:
        try:
            return await orchestrator.get_pit_fundamentals(
                ticker=ticker, as_of_date=as_of_date
            )
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/risk-diffs/{ticker}", response_model=RiskDiffReport)
    @app.get("/diffs/{ticker}", response_model=RiskDiffReport)
    async def diffs_endpoint(
        ticker: str,
        as_of_date: str | None = None,
    ) -> RiskDiffReport:
        try:
            return await orchestrator.get_risk_factor_diff(ticker=ticker, as_of_date=as_of_date)
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/shocks/{ticker}")
    async def shocks_endpoint(
        ticker: str,
        as_of_date: str | None = None,
    ) -> dict[str, object]:
        try:
            return await orchestrator.get_shocks(
                ticker=ticker, as_of_date=as_of_date
            )
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/ohlcv/{ticker}")
    async def byo_ohlcv_proxy(
        ticker: str,
        x_tiingo_token: str | None = Header(default=None),
    ) -> dict[str, object]:
        """Stateless BYO-Token Tiingo proxy; never persists or logs X-Tiingo-Token."""
        token = (x_tiingo_token or "").strip()
        if not token:
            raise HTTPException(
                status_code=401,
                detail="Public Demo Mode blocks raw OHLCV. Provide X-Tiingo-Token header.",
            )
        try:
            issuer = orchestrator.resolve_issuer(ticker)
            async with httpx.AsyncClient(timeout=10.0) as client:
                data = await fetch_tiingo_eod(client, issuer.ticker, token)
            return {"ticker": issuer.ticker, "mode": "byo_token", "bars": data[-30:]}
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            safe_msg = redact_sensitive_text(str(exc))
            raise HTTPException(
                status_code=502, detail=f"Tiingo upstream error: {safe_msg}"
            ) from exc

    @app.post("/api/v1/flag")
    async def flag_answer(payload: FlagRequest) -> dict[str, object]:
        """Rate-limited (<=15/day) and PII/secret-scrubbed HITL answer flagging."""
        today = date.today()
        day_key = today.isoformat()
        if active_store is not None:
            count_or_none = await active_store.increment_daily_flag(today, max_per_day=15)
            if count_or_none is None:
                raise HTTPException(
                    status_code=429,
                    detail="Daily HITL flag cap (15/day) reached.",
                )
            new_count = count_or_none
        else:
            count = flag_counts_by_day.get(day_key, 0)
            if count >= 15:
                raise HTTPException(
                    status_code=429, detail="Daily HITL flag cap (15/day) reached."
                )
            flag_counts_by_day[day_key] = count + 1
            new_count = flag_counts_by_day[day_key]

        scrubbed = {
            "query": _EMAIL_RE.sub("[REDACTED_EMAIL]", redact_sensitive_text(payload.query)),
            "answer": _EMAIL_RE.sub("[REDACTED_EMAIL]", redact_sensitive_text(payload.answer)),
            "reason": _EMAIL_RE.sub("[REDACTED_EMAIL]", redact_sensitive_text(payload.reason)),
        }
        issue_url: str | None = None
        if cfg.github_token:
            try:
                async with httpx.AsyncClient(timeout=5.0) as gh_client:
                    gh_resp = await gh_client.post(
                        f"https://api.github.com/repos/{cfg.github_repo}/issues",
                        headers={
                            "Authorization": f"Bearer {cfg.github_token}",
                            "Accept": "application/vnd.github+json",
                        },
                        json={
                            "title": f"HITL Flag: {scrubbed['query'][:100]}",
                            "body": (
                                f"**Reason:** {scrubbed['reason']}\n\n"
                                f"**Query:** {scrubbed['query']}\n\n"
                                f"**Answer:**\n{scrubbed['answer'][:1500]}"
                            ),
                            "labels": ["needs-hitl-review"],
                        },
                    )
                    if gh_resp.status_code in (200, 201):
                        issue_url = str(gh_resp.json().get("html_url", ""))
            except httpx.HTTPError:
                issue_url = None
        return {
            "status": "accepted",
            "daily_count": new_count,
            "issue_url": issue_url,
            "payload": scrubbed,
        }

    @app.get("/api/v1/traces/{trace_id}")
    async def get_trace_endpoint(trace_id: str) -> dict[str, object]:
        trace = await orchestrator.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return trace

    @app.get("/graph/{ticker}")
    @app.get("/api/v1/graph/{ticker}")
    async def graph_endpoint(
        ticker: str,
        as_of_date: str | None = None,
        max_hops: int = 2,
    ) -> dict[str, object]:
        try:
            return await orchestrator.trace_supply_chain_exposure(
                ticker=ticker,
                as_of_date=as_of_date,
                max_hops=max_hops,
            )
        except InvalidQueryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except UnknownTickerError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/.well-known/agent-card.json")
    async def agent_card(request: Request) -> dict[str, object]:
        base_url = str(request.base_url).rstrip("/")
        return {
            "name": "SEC & Earnings Research Copilot",
            "description": (
                "Point-in-time SEC filing analyst and XBRL fundamental verifier "
                "for semiconductor and hyperscaler supply-chain equities."
            ),
            "version": "1.0.0",
            "supportedInterfaces": [
                {
                    "url": f"{base_url}/a2a",
                    "protocolBinding": "JSONRPC",
                    "protocolVersion": "1.0",
                }
            ],
            "capabilities": {
                "streaming": True,
                "pushNotifications": False,
                "extendedAgentCard": False,
            },
            "defaultInputModes": ["application/json", "text/plain"],
            "defaultOutputModes": ["application/json", "text/plain"],
            "skills": [
                {
                    "id": "sec-pit-research",
                    "name": "Point-in-Time SEC Research & Citation",
                    "description": (
                        "Answers fundamental and filing questions with verbatim "
                        "accession-backed citations."
                    ),
                    "tags": ["finance", "sec-edgar", "xbrl", "rag"],
                },
                {
                    "id": "supply-chain-exposure",
                    "name": "Bitemporal Supply-Chain Exposure & Shock Trace",
                    "description": (
                        "Traces 1-2 hop upstream/downstream dependencies and "
                        "COMPETES_WITH peers strictly as of an As-Of Cutoff."
                    ),
                    "tags": ["supply-chain", "knowledge-graph", "shock-trace"],
                },
            ],
        }

    @app.post("/a2a", response_model=None)
    async def a2a_jsonrpc(request: Request) -> JSONResponse | StreamingResponse:
        body = await request.json()
        req_id = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}

        if method not in {"SendMessage", "SendStreamingMessage", "message/send", "message/stream"}:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                },
            )

        text = _extract_a2a_text(params)
        if not text:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Missing message text part"},
                },
            )

        known_tickers = {i.ticker.upper() for i in orchestrator.list_issuers()}
        a2a_ticker, a2a_as_of, skill, max_hops = _extract_a2a_routing(params, text, known_tickers)
        try:
            if skill == "supply-chain-exposure" and a2a_ticker:
                graph_payload = await orchestrator.trace_supply_chain_exposure(
                    ticker=a2a_ticker,
                    as_of_date=a2a_as_of,
                    max_hops=max_hops,
                )
                reply_text = json.dumps(graph_payload, default=str)
            else:
                answer = await orchestrator.answer_query(
                    query=text,
                    ticker=a2a_ticker,
                    as_of_date=a2a_as_of,
                )
                reply_text = answer.answer
        except (InvalidQueryError, UnknownTickerError) as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                },
            )
        if method in {"SendStreamingMessage", "message/stream"}:

            async def a2a_stream() -> AsyncIterator[str]:
                yield ": keep-alive\n\n"
                envelope = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "message": {
                            "messageId": str(uuid.uuid4()),
                            "role": "ROLE_AGENT",
                            "parts": [{"text": reply_text}],
                        }
                    },
                }
                yield f"data: {json.dumps(envelope)}\n\n"

            return StreamingResponse(
                a2a_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "A2A-Version": "1.0",
                },
            )

        response_payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "message": {
                    "messageId": str(uuid.uuid4()),
                    "role": "ROLE_AGENT",
                    "parts": [{"text": reply_text}],
                }
            },
        }
        return JSONResponse(
            content=response_payload,
            headers={"A2A-Version": "1.0"},
        )

    app.mount("/mcp", mcp_http_app)
    return app


app = create_app()
