"""Stage 2 regression tests covering stress-test traps #4, #5, #8, #14, #15, diffs, and SSE."""

from __future__ import annotations

from datetime import UTC, date, datetime

from fastapi.testclient import TestClient

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    CitationRef,
    ClaimWithCitation,
    RiskDiffMode,
)
from sec_research_copilot.rag.calculator import DeterministicCalculator, compute_kpi_summary
from sec_research_copilot.rag.retrieval import (
    RetrievalCandidate,
    extract_fiscal_period_and_kpi,
    plan_query_facets,
)
from sec_research_copilot.rag.synthesizer import _select_candidates_within_budget
from sec_research_copilot.rag.verifier import gate_claim_novelty, verify_citation_answer
from sec_research_copilot.serving.app import create_app
from sec_research_copilot.serving.orchestrator import (
    CopilotOrchestrator,
    InvalidQueryError,
)
from sec_research_copilot.storage import InMemoryChunkRecord, InMemoryResearchStore
from sec_research_copilot.transform.text_utils import (
    estimate_tokens,
    strip_layout_table_pipes,
    truncate_at_word_boundary,
)


def test_trap4_xbrl_citation_completeness_and_calc_nums() -> None:
    """Trap #4: calc_nums is populated and multi-metric XBRL claims require matching citations."""
    fundamentals = [
        {
            "cik": "0001045810",
            "canonical_kpi": "revenue",
            "period_start_date": date(2025, 7, 28),
            "period_end_date": date(2025, 10, 26),
            "accession_number": "0001045810-25-000111",
            "form_type": "10-Q",
            "filed_at_utc": datetime(2025, 11, 19, 21, 0, tzinfo=UTC),
            "fiscal_year": 2026,
            "fiscal_period": "Q3",
            "native_value": 57_010_000_000.0,
            "native_currency": "USD",
            "usd_value": 57_010_000_000.0,
        },
        {
            "cik": "0001045810",
            "canonical_kpi": "gross_profit",
            "period_start_date": date(2025, 7, 28),
            "period_end_date": date(2025, 10, 26),
            "accession_number": "0001045810-25-000111",
            "form_type": "10-Q",
            "filed_at_utc": datetime(2025, 11, 19, 21, 0, tzinfo=UTC),
            "fiscal_year": 2026,
            "fiscal_period": "Q3",
            "native_value": 41_845_000_000.0,
            "native_currency": "USD",
            "usd_value": 41_845_000_000.0,
        },
        {
            "cik": "0001045810",
            "canonical_kpi": "revenue",
            "period_start_date": date(2025, 1, 27),
            "period_end_date": date(2025, 10, 26),
            "accession_number": "0001045810-25-000111",
            "form_type": "10-Q",
            "filed_at_utc": datetime(2025, 11, 19, 21, 0, tzinfo=UTC),
            "fiscal_year": 2026,
            "fiscal_period": "Q3",
            "native_value": 147_000_000_000.0,
            "native_currency": "USD",
            "usd_value": 147_000_000_000.0,
        },
    ]
    calc = DeterministicCalculator()
    _notes, latest, xbrl_claims = compute_kpi_summary(
        fundamentals, calc, requested_fiscal_period="Q3_FY2026"
    )
    assert any(r["native_value"] == 57_010_000_000.0 for r in latest)
    assert len(calc.grounded_values) >= 3  # revenue + gross_profit + gross_margin

    pool = {
        cit.chunk_id: cl.statement
        for cl in xbrl_claims
        for cit in cl.citations
    }
    rev_cit = xbrl_claims[0].citations[0]
    incomplete = CitationAnswer(
        answer="Revenue was $57.01B and gross profit was $41.85B.",
        claims=[
            ClaimWithCitation(
                statement="Revenue was $57.01B and gross profit was $41.85B.",
                citations=[rev_cit],
            )
        ],
    )
    ver_fail = verify_citation_answer(
        answer=incomplete,
        retrieved_chunks_by_id=pool,
        calculator_numbers=calc.grounded_values,
    )
    assert not ver_fail.passed


def test_trap5_token_budget_pipe_stripping_and_word_boundary() -> None:
    """Trap #5: provider token budget caps Groq context, pipes are stripped, quotes snap cleanly."""
    cands = [
        RetrievalCandidate(
            chunk_id=f"c-{i}",
            cik="0001045810",
            accession_number="0001045810-26-000001",
            form_type="20-F",
            filing_date=date(2025, 4, 17),
            section_code="RISK_FACTORS",
            content_md=" ".join(["semiconductor"] * 1000),
        )
        for i in range(10)
    ]
    budgeted = _select_candidates_within_budget(cands, max_tokens=4200)
    assert sum(estimate_tokens(c.content_md) for c in budgeted) <= 4200
    assert len(budgeted) < len(cands)

    cleaned = strip_layout_table_pipes("|| labor shortages, interruptions in supply chains\n| | |")
    assert cleaned == "labor shortages, interruptions in supply chains"

    snapped = truncate_at_word_boundary("Revenue @ 2024-12-31 grew by u.s. demand", max_chars=24)
    assert not snapped.endswith("u...")
    assert not snapped.endswith("@...")


def test_trap8_novelty_gating_and_multi_part_recall() -> None:
    """Trap #8: single-filing NEW/MODIFIED badges are downgraded and 4-part queries get 4 facets."""
    claim = ClaimWithCitation(
        theme="Geopolitical & Export Controls",
        materiality="HIGH",
        novelty="NEW",
        statement="Operations are concentrated in the R.O.C.",
        citations=[
            CitationRef(
                chunk_id="0001193125-25-083423#RISK_FACTORS#0027",
                accession_number="0001193125-25-083423",
                filing_date=date(2025, 4, 17),
                quote_span="Most of our production facilities are located in Taiwan.",
            )
        ],
    )
    gated = gate_claim_novelty(claim, risk_diffs=[])
    assert gated.novelty == "UNSPECIFIED"

    sub_qs, themes = plan_query_facets(
        "Analyze TSMC vulnerabilities: Cross-Strait tension, U.S. export controls, "
        "earthquake and power disruptions, and sole-source EUV equipment dependencies."
    )
    assert len(sub_qs) == 4
    assert "Geopolitical & Export Controls" in themes
    assert "Supply Chain & Manufacturing" in themes


async def test_trap14_fiscal_period_cache_partition_and_trace_persistence() -> None:
    """Trap #14: Q3 FY2026 vs Q1 FY2027 never collide in semantic cache and traces persist."""
    period_q3, kpi_q3 = extract_fiscal_period_and_kpi(
        "What was NVIDIA's revenue and gross margin in Q3 FY2026?"
    )
    period_q1, kpi_q1 = extract_fiscal_period_and_kpi(
        "What was NVIDIA's revenue and gross margin in Q1 FY2027?"
    )
    assert period_q3 == "Q3_FY2026"
    assert period_q1 == "Q1_FY2027"
    assert kpi_q3 == "gross_margin+revenue"
    assert kpi_q1 == "gross_margin+revenue"

    store = InMemoryResearchStore(
        chunks=[
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-1",
                    cik="0001045810",
                    accession_number="0001045810-26-000020",
                    form_type="10-Q",
                    filing_date=date(2025, 11, 19),
                    section_code="MDA",
                    content_md="Data center revenue grew strongly in Q3 FY2026.",
                ),
                filed_at_utc=datetime(2025, 11, 19, 21, 0, tzinfo=UTC),
            )
        ]
    )
    await store.write_semantic_cache(
        cache_id="c1",
        cik_or_watermark="0001045810:none:none",
        as_of_cutoff=datetime(2026, 6, 1, 23, 59, 59, tzinfo=UTC),
        prompt_version="v3",
        access_mode="public_demo",
        embedding_model_id="gemini-embedding-001",
        generator_model_id="gemini-3.1-flash-lite",
        query_text="Q3 FY2026 revenue",
        query_embedding=[1.0, 0.0],
        extracted_cik="0001045810",
        extracted_fiscal_period=period_q3,
        extracted_kpi=kpi_q3,
        response_json={"answer": "Q3 FY2026 cached"},
    )
    miss = await store.lookup_semantic_cache(
        cik_or_watermark="0001045810:none:none",
        as_of_cutoff=datetime(2026, 6, 1, 23, 59, 59, tzinfo=UTC),
        prompt_version="v3",
        access_mode="public_demo",
        embedding_model_id="gemini-embedding-001",
        generator_model_id="gemini-3.1-flash-lite",
        extracted_cik="0001045810",
        extracted_fiscal_period=period_q1,
        extracted_kpi=kpi_q1,
        query_embedding=[1.0, 0.0],
    )
    assert miss is None

    orch = CopilotOrchestrator(settings=Settings(_env_file=None), store=store)
    ans = await orch.answer_query("What was revenue in Q3 FY2026?", ticker="NVDA")
    assert ans.trace_id is not None
    traces = await store.list_recent_traces(limit=5)
    assert len(traces) == 1
    assert traces[0]["trace_id"] == ans.trace_id


async def test_trap15_fast_fail_and_pit_risk_diff() -> None:
    """Trap #15: degenerate queries & future cutoffs fail fast; PIT risk diffs query store."""
    store = InMemoryResearchStore(
        risk_diffs=[
            {
                "cik": "0001045810",
                "current_accession": "0001045810-26-000020",
                "prior_accession": "0001045810-25-000010",
                "form_type": "10-K",
                "filed_at_utc": datetime(2026, 2, 26, 21, 0, tzinfo=UTC),
                "diff_mode": "FULL_RESTATEMENT",
                "items_json": [
                    {
                        "heading": "Export Controls",
                        "change_type": "ADDED",
                        "cosine_similarity": 0.42,
                        "summary": "New export restrictions added.",
                    }
                ],
            }
        ]
    )
    orch = CopilotOrchestrator(settings=Settings(_env_file=None), store=store)

    try:
        await orch.answer_query("???", ticker="TSM")
        raise AssertionError("Expected InvalidQueryError")
    except InvalidQueryError:
        pass

    try:
        await orch.answer_query("What are key risks?", ticker="TSM", as_of_date="2099-12-31")
        raise AssertionError("Expected InvalidQueryError for future cutoff")
    except InvalidQueryError:
        pass

    diff_before = await orch.get_risk_factor_diff("NVDA", as_of_date="2026-02-01")
    assert diff_before.diff_mode == RiskDiffMode.NO_MATERIAL_CHANGE_STUB
    assert diff_before.items == []

    diff_after = await orch.get_risk_factor_diff("NVDA", as_of_date="2026-03-01")
    assert diff_after.diff_mode == RiskDiffMode.FULL_RESTATEMENT
    assert len(diff_after.items) == 1
    assert diff_after.items[0].heading == "Export Controls"


def test_rest_validation_and_incremental_sse_stages() -> None:
    """REST returns 422 on degenerate/future inputs; SSE streams stage events and error."""
    app = create_app(Settings(_env_file=None))
    client = TestClient(app)

    r_422 = client.post("/api/v1/query", json={"query": "???", "ticker": "NVDA"})
    assert r_422.status_code == 422

    r_future = client.post(
        "/api/v1/query",
        json={"query": "What are key risks?", "ticker": "NVDA", "as_of_date": "2099-12-31"},
    )
    assert r_future.status_code == 422

    sse_ok = client.post(
        "/api/v1/query/stream",
        json={"query": "What are NVDA key supply chain risks?", "ticker": "NVDA"},
    )
    assert sse_ok.status_code == 200
    assert "event: stage" in sse_ok.text
    assert '"stage": "retrieval"' in sse_ok.text
    assert '"stage": "guardrails"' in sse_ok.text
    assert "event: answer" in sse_ok.text

    sse_err = client.post(
        "/api/v1/query/stream",
        json={"query": "???", "ticker": "NVDA"},
    )
    assert sse_err.status_code == 200
    assert "event: error" in sse_err.text
