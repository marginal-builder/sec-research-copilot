"""Unit tests proving serving and ingest run end-to-end over storage/ seams."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.ingest.run_pipeline import run_milestone1_pipeline
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.serving.orchestrator import CopilotOrchestrator
from sec_research_copilot.storage import (
    InMemoryChunkRecord,
    InMemoryResearchStore,
    InMemoryWarehouseRepository,
)


async def test_orchestrator_end_to_end_with_in_memory_research_store() -> None:
    """CopilotOrchestrator serves PIT data and grounded answers via ResearchStore."""
    store = InMemoryResearchStore(
        fundamentals=[
            {
                "cik": "0001045810",
                "canonical_kpi": "revenue",
                "period_start_date": date(2025, 1, 27),
                "period_end_date": date(2026, 1, 25),
                "accession_number": "0001045810-26-000020",
                "form_type": "10-K",
                "filed_at_utc": datetime(2026, 2, 26, 21, 0, tzinfo=UTC),
                "fiscal_year": 2026,
                "fiscal_period": "FY",
                "native_value": 130_497_000_000.0,
                "native_currency": "USD",
                "fx_rate_date": None,
                "fx_source": "NATIVE_USD",
                "fx_conversion_method": "IDENTITY",
                "usd_value": 130_497_000_000.0,
            },
            {
                "cik": "0001045810",
                "canonical_kpi": "revenue",
                "period_start_date": date(2026, 1, 26),
                "period_end_date": date(2026, 4, 26),
                "accession_number": "0001045810-26-000099",
                "form_type": "10-Q",
                "filed_at_utc": datetime(2026, 5, 28, 21, 0, tzinfo=UTC),
                "fiscal_year": 2027,
                "fiscal_period": "Q1",
                "native_value": 44_000_000_000.0,
                "native_currency": "USD",
                "fx_rate_date": None,
                "fx_source": "NATIVE_USD",
                "fx_conversion_method": "IDENTITY",
                "usd_value": 44_000_000_000.0,
            },
        ],
        shocks=[
            {
                "shock_id": "0001045810:2026-03-02",
                "cik": "0001045810",
                "ticker": "NVDA",
                "trade_date": date(2026, 3, 2),
                "daily_return_adj": -0.045,
                "threshold_pct": 0.03,
                "event_ts_utc": datetime(2026, 3, 2, 21, 0, tzinfo=UTC),
            }
        ],
        chunks=[
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-mda-1",
                    cik="0001045810",
                    accession_number="0001045810-26-000020",
                    form_type="10-K",
                    filing_date=date(2026, 2, 26),
                    section_code="MDA",
                    content_md="Data center revenue reached $115.2 billion in fiscal 2026.",
                ),
                filed_at_utc=datetime(2026, 2, 26, 21, 0, tzinfo=UTC),
            ),
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-future-1",
                    cik="0001045810",
                    accession_number="0001045810-26-000099",
                    form_type="10-Q",
                    filing_date=date(2026, 5, 28),
                    section_code="MDA",
                    content_md="Future Q1 data center revenue should not leak before cutoff.",
                ),
                filed_at_utc=datetime(2026, 5, 28, 21, 0, tzinfo=UTC),
            ),
        ],
    )

    orchestrator = CopilotOrchestrator(settings=Settings(_env_file=None), store=store)

    # PIT cutoff before May 28 excludes Q1 2027 facts and chunks
    pit_fund = await orchestrator.get_pit_fundamentals("NVDA", as_of_date="2026-03-15")
    assert pit_fund["status"] == "ok"
    assert len(pit_fund["facts"]) == 1  # type: ignore[arg-type]

    shocks = await orchestrator.get_shocks("NVDA", as_of_date="2026-03-15")
    assert len(shocks["shocks"]) == 1  # type: ignore[arg-type]

    answer = await orchestrator.answer_query(
        query="What was NVDA data center revenue in fiscal 2026?",
        ticker="NVDA",
        as_of_date="2026-03-15",
    )
    assert answer.abstained is False
    assert answer.claims
    cited_ids = {cit.chunk_id for cl in answer.claims for cit in cl.citations}
    assert "nvda-mda-1" in cited_ids
    assert "nvda-future-1" not in cited_ids


async def test_run_milestone1_pipeline_with_in_memory_warehouse_repo(tmp_path: Path) -> None:
    """run_milestone1_pipeline executes Bronze->Silver->Gold against InMemoryWarehouseRepository."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "fred.stlouisfed.org" in url:
            csv_body = "observation_date,DEXUSEU\n2026-02-25,1.08\n2026-02-26,1.09\n"
            if "DEXTAUS" in url:
                csv_body = "observation_date,DEXTAUS\n2026-02-25,31.5\n2026-02-26,31.6\n"
            return httpx.Response(200, text=csv_body, request=request)
        if "submissions/CIK" in url:
            payload = {
                "filings": {
                    "recent": {
                        "accessionNumber": ["0001045810-26-000020"],
                        "form": ["10-K"],
                        "acceptanceDateTime": ["2026-02-26T21:05:00.000Z"],
                        "primaryDocument": ["nvda-20260125.htm"],
                    },
                    "files": [],
                }
            }
            return httpx.Response(200, json=payload, request=request)
        if "api/xbrl/companyfacts/CIK" in url:
            facts_payload = {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "accn": "0001045810-26-000020",
                                        "form": "10-K",
                                        "start": "2025-01-27",
                                        "end": "2026-01-25",
                                        "fy": 2026,
                                        "fp": "FY",
                                        "val": 130497000000,
                                    }
                                ]
                            }
                        }
                    }
                }
            }
            return httpx.Response(200, json=facts_payload, request=request)
        return httpx.Response(404, request=request)

    repo = InMemoryWarehouseRepository()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        counts = await run_milestone1_pipeline(
            tickers=["NVDA"],
            user_agent="TestAgent dev@example.com",
            settings=Settings(_env_file=None),
            bronze_dir=tmp_path / "bronze",
            repo=repo,
            http_client=mock_client,
        )

    assert counts["silver_facts"] == 1
    assert counts["gold_facts"] == 1
    assert counts["bronze_uploaded"] == 4
    assert "0001045810" in repo.companies
    assert len(repo.silver_facts) == 1
    assert len(repo.gold_facts) == 1
    assert len(repo.manifest_records) == 4
