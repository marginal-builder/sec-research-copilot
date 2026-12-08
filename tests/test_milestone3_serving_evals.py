"""Milestone 3 tests for grounded synthesis, SSE, BYO-Token, UI, flagging, and evals."""

import asyncio

from fastapi.testclient import TestClient

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.evals.runner import run_offline_evals
from sec_research_copilot.serving.app import create_app


def test_offline_golden_eval_suite_passes_100_percent() -> None:
    summary = asyncio.run(run_offline_evals())
    assert summary.total >= 12
    assert summary.passed == summary.total
    assert summary.pit_leakage_count == 0
    assert summary.injection_blocked == summary.injection_total


def test_query_stream_sse_headers_and_ui_xss_guardrails() -> None:
    app = create_app(Settings(database_url=None))
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "fetch(\"/api/v1/query/stream\"" in ui_resp.text
        assert "escapeHtml" in ui_resp.text
        assert "verification_failed" in ui_resp.text
        assert "<textarea" in ui_resp.text
        assert "Synthesizer:" in ui_resp.text
        assert "X-Tiingo-Token" in ui_resp.text

        sse_resp = client.post(
            "/api/v1/query/stream",
            json={"query": "What was NVDA FY2025 revenue?", "ticker": "NVDA"},
        )
        assert sse_resp.status_code == 200
        assert sse_resp.headers.get("cache-control") == "no-cache"
        assert sse_resp.headers.get("x-accel-buffering") == "no"
        assert ": ping" in sse_resp.text
        assert "event: answer" in sse_resp.text

        a2a_sse = client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": "s1",
                "method": "SendStreamingMessage",
                "params": {"message": {"role": "ROLE_USER", "parts": [{"text": "NVDA revenue?"}]}},
            },
        )
        assert a2a_sse.status_code == 200
        assert a2a_sse.headers.get("a2a-version") == "1.0"
        assert ": keep-alive" in a2a_sse.text


def test_shocks_byo_ohlcv_and_rate_limited_pii_flagging() -> None:
    app = create_app(Settings(database_url=None))
    with TestClient(app) as client:
        shocks = client.get("/api/v1/shocks/NVDA")
        assert shocks.status_code == 200
        assert shocks.json()["mode"] == "public_demo_derived_only"

        # Public Demo Mode blocks raw OHLCV without X-Tiingo-Token (or empty header).
        ohlcv = client.get("/api/v1/ohlcv/NVDA")
        assert ohlcv.status_code == 401
        ohlcv_empty = client.get("/api/v1/ohlcv/NVDA", headers={"X-Tiingo-Token": "   "})
        assert ohlcv_empty.status_code == 401

        # Flagging scrubs PII/secrets and enforces <=15/day cap.
        for idx in range(15):
            r = client.post(
                "/api/v1/flag",
                json={
                    "query": "test user@example.com X-Tiingo-Token=secret99",
                    "answer": "ans",
                    "reason": "bad",
                },
            )
            assert r.status_code == 200
            if idx == 0:
                payload = r.json()["payload"]
                assert "user@example.com" not in payload["query"]
                assert "secret99" not in payload["query"]

        capped = client.post(
            "/api/v1/flag",
            json={"query": "16th", "answer": "ans", "reason": "bad"},
        )
        assert capped.status_code == 429


def test_eval_runner_negative_self_test(tmp_path) -> None:
    bad_dataset = tmp_path / "bad_evals.jsonl"
    bad_dataset.write_text(
        '{"id":"neg_blank","category":"pit_valid","ticker":"NVDA","as_of_date":"2025-02-27",'
        '"filed_at_utc":"2025-02-26T21:00:00Z","query":"NVDA revenue?",'
        '"expected_abstain":false,"expected_chunk_id":null,"expected_mode":null}\n'
        '{"id":"neg_mismatch","category":"pit_valid","ticker":"NVDA","as_of_date":"2025-02-27",'
        '"filed_at_utc":"2025-02-26T21:00:00Z","query":"NVDA revenue?",'
        '"expected_abstain":false,"expected_chunk_id":"wrong#MDA#9999","expected_mode":null}\n',
        encoding="utf-8",
    )
    summary = asyncio.run(run_offline_evals(bad_dataset))
    assert summary.total == 2
    assert summary.passed == 0


def test_quantitative_offline_fallback_computes_margin_over_risk_chunk() -> None:
    from datetime import date

    from sec_research_copilot.rag.guardrails import GroqPromptGuard
    from sec_research_copilot.rag.retrieval import RetrievalCandidate
    from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer, run_grounded_pipeline

    synth = MultiProviderSynthesizer(
        Settings(gemini_api_key=None, groq_api_key=None, openrouter_api_key=None)
    )
    ans, trace = asyncio.run(
        run_grounded_pipeline(
            query="What was NVDA revenue and gross margin?",
            ticker="NVDA",
            cik="0001045810",
            as_of_cutoff=None,
            allowed_tickers={"NVDA"},
            candidates=[
                RetrievalCandidate(
                    chunk_id="acc#RISK_FACTORS#0001",
                    cik="0001045810",
                    accession_number="acc",
                    filing_date=date(2026, 5, 20),
                    section_code="RISK_FACTORS",
                    content_md="Unrelated supply chain risk.",
                )
            ],
            fundamentals=[
                {
                    "canonical_kpi": "revenue",
                    "period_end_date": "2026-04-26",
                    "filed_at_utc": "2026-05-20T20:00:00Z",
                    "accession_number": "acc",
                    "native_value": 44062000000.0,
                    "native_currency": "USD",
                },
                {
                    "canonical_kpi": "gross_profit",
                    "period_end_date": "2026-04-26",
                    "filed_at_utc": "2026-05-20T20:00:00Z",
                    "accession_number": "acc",
                    "native_value": 26850000000.0,
                    "native_currency": "USD",
                },
            ],
            guard=GroqPromptGuard(api_key=None),
            synthesizer=synth,
        )
    )
    assert ans.abstained is False
    assert "$44.06B (44,062,000,000 USD)" in ans.answer
    assert "computed gross_margin" in ans.answer
    assert trace.route_taken == "deterministic_offline"
    chunk_ids = {c.chunk_id for cl in ans.claims for c in cl.citations}
    assert "acc#XBRL#revenue" in chunk_ids
    assert "acc#XBRL#gross_profit" in chunk_ids


def test_openrouter_free_default_and_gemini_503_retry(monkeypatch) -> None:
    import httpx

    from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer

    assert Settings(openrouter_api_key=None).openrouter_model == "openrouter/free"

    calls: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.request = httpx.Request("POST", "https://example.com")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=self.request, response=self)  # type: ignore[arg-type]

        def json(self) -> dict[str, object]:
            return self._payload

    async def fake_post(self, url: str, **kwargs: object) -> FakeResp:
        calls.append(url)
        if len(calls) == 1:
            return FakeResp(503, {})
        return FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"claims":[{"theme":"Revenue","statement":"Revenue was '
                                        '$100.","materiality":"HIGH","novelty":"UNSPECIFIED",'
                                        '"chunk_ids":["acc1#MDA#0001"]}],"abstention_reason":null}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    from datetime import date

    from sec_research_copilot.rag.retrieval import RetrievalCandidate

    synth = MultiProviderSynthesizer(Settings(gemini_api_key="test-key", groq_api_key=None))
    ans, route, errs, raw_cnt = asyncio.run(
        synth.synthesize(
            query="NVDA revenue?",
            candidates=[
                RetrievalCandidate(
                    chunk_id="acc1#MDA#0001",
                    cik="0001045810",
                    accession_number="acc1",
                    form_type="10-K",
                    filing_date=date(2025, 2, 26),
                    section_code="MDA",
                    content_md="Revenue was $100.",
                )
            ],
            fundamentals=[{"canonical_kpi": "revenue", "native_value": 100.0}],
        )
    )
    assert ans.abstained is False
    assert "[1]" in ans.answer
    assert raw_cnt == 1
    assert ans.claims[0].citations[0].filing_date == date(2025, 2, 26)
    assert ans.claims[0].citations[0].section_label == "Item 7 MD&A"
    assert errs == {}


def test_query_decomposition_and_claim_first_hydration_dedup() -> None:
    from datetime import date

    from sec_research_copilot.contracts.models import SynthesizedClaim
    from sec_research_copilot.rag.retrieval import RetrievalCandidate, decompose_query
    from sec_research_copilot.rag.synthesizer import hydrate_and_render_claims

    sub_qs = decompose_query("What were NVDA supply-chain and geopolitical risks?")
    assert len(sub_qs) == 3

    cands = [
        RetrievalCandidate(
            chunk_id="0001628280-26-025362#RISK_FACTORS#0001",
            cik="0001046179",
            accession_number="0001628280-26-025362",
            form_type="20-F",
            filing_date=date(2026, 4, 16),
            section_code="RISK_FACTORS",
            content_md="TSMC faces geopolitical and export-control risks.",
        )
    ]
    ans = hydrate_and_render_claims(
        synthesized_claims=[
            SynthesizedClaim(
                theme="Geopolitical",
                statement="TSMC faces export-control risks.",
                materiality="HIGH",
                novelty="NEW",
                chunk_ids=["0001628280-26-025362#RISK_FACTORS#0001", "hallucinated#0001"],
            ),
            SynthesizedClaim(
                theme="Supply Chain",
                statement="Geopolitical risks affect supply.",
                materiality="MEDIUM",
                novelty="RECURRING",
                chunk_ids=["0001628280-26-025362#RISK_FACTORS#0001"],
            ),
        ],
        candidates=cands,
        xbrl_claims=[],
        has_risk_diff_changes=True,
        gold_nums=[],
        calc_nums=[],
        as_of_cutoff=None,
        route_taken="gemini",
        provider_errors={},
    )
    assert ans.abstained is False
    assert len(ans.claims) == 2
    # Both claims deduplicate to citation_index=1 with DB-hydrated filing_date 2026-04-16
    assert ans.claims[0].citation_markers == [1]
    assert ans.claims[1].citation_markers == [1]
    assert ans.claims[0].citations[0].filing_date == date(2026, 4, 16)
    assert ans.claims[0].citations[0].form_type == "20-F"


def test_entailment_gate_drops_mismatched_ip_tax_citations() -> None:
    from datetime import date

    from sec_research_copilot.contracts.models import SynthesizedClaim
    from sec_research_copilot.rag.retrieval import RetrievalCandidate
    from sec_research_copilot.rag.synthesizer import hydrate_and_render_claims

    cands = [
        RetrievalCandidate(
            chunk_id="0001628280-26-025362#RISK_FACTORS#0022",
            cik="0001046179",
            accession_number="0001628280-26-025362",
            form_type="20-F",
            filing_date=date(2026, 4, 16),
            section_code="RISK_FACTORS",
            content_md="Loss of tax benefits, termination of tax incentives, and goodwill damages.",
        )
    ]
    ans = hydrate_and_render_claims(
        synthesized_claims=[
            SynthesizedClaim(
                theme="Regulatory",
                statement="TSMC notified U.S. authorities in October 2024 about chip diversion.",
                materiality="HIGH",
                novelty="NEW",
                chunk_ids=["0001628280-26-025362#RISK_FACTORS#0022"],
            )
        ],
        candidates=cands,
        xbrl_claims=[],
        has_risk_diff_changes=True,
        gold_nums=[],
        calc_nums=[],
        as_of_cutoff=None,
        route_taken="gemini",
        provider_errors={},
        enforce_entailment=True,
    )
    assert ans.abstained is True
    assert ans.claims == []


def test_qualitative_query_abstains_with_xbrl_only_before_llm(monkeypatch) -> None:
    import httpx

    from sec_research_copilot.contracts.models import normalize_as_of_cutoff
    from sec_research_copilot.rag.guardrails import GroqPromptGuard
    from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer, run_grounded_pipeline

    def fail_post(*args: object, **kwargs: object) -> object:
        raise AssertionError("LLM should not be called when narrative chunks are missing")

    monkeypatch.setattr(httpx.AsyncClient, "post", fail_post)
    synth = MultiProviderSynthesizer(Settings(gemini_api_key="test-key", groq_api_key="test-key"))
    cutoff = normalize_as_of_cutoff("2026-01-01")

    ans, trace = asyncio.run(
        run_grounded_pipeline(
            query="What were the key supply-chain and geopolitical risks?",
            ticker="NVDA",
            cik="0001045810",
            as_of_cutoff=cutoff,
            allowed_tickers={"NVDA"},
            candidates=[],
            fundamentals=[
                {
                    "canonical_kpi": "revenue",
                    "native_value": 147811000000.0,
                    "native_currency": "USD",
                    "period_start_date": "2025-01-27",
                    "period_end_date": "2025-10-26",
                    "filed_at_utc": "2025-11-19T21:00:00Z",
                    "accession_number": "0001045810-25-000230",
                    "form_type": "10-Q",
                }
            ],
            guard=GroqPromptGuard(api_key=None),
            synthesizer=synth,
        )
    )
    assert ans.abstained is True
    assert ans.claims == []
    assert ans.route_taken == "abstention_insufficient_narrative"
    assert "2026-01-01" in (ans.abstention_reason or "")
    assert trace.verified_claims_count == 0


def test_xbrl_citation_scope_rejects_qualitative_prose() -> None:
    from datetime import date

    from sec_research_copilot.contracts.models import (
        CitationAnswer,
        CitationRef,
        ClaimWithCitation,
        SynthesizedClaim,
    )
    from sec_research_copilot.rag.calculator import DeterministicCalculator
    from sec_research_copilot.rag.synthesizer import _compute_kpi_summary, hydrate_and_render_claims
    from sec_research_copilot.rag.verifier import verify_citation_answer

    calc = DeterministicCalculator()
    _, _, xbrl_claims = _compute_kpi_summary(
        [
            {
                "canonical_kpi": "revenue",
                "native_value": 147811000000.0,
                "native_currency": "USD",
                "period_start_date": "2025-01-27",
                "period_end_date": "2025-10-26",
                "filed_at_utc": "2025-11-19T21:00:00Z",
                "accession_number": "0001045810-25-000230",
                "form_type": "10-Q",
            }
        ],
        calc,
    )
    assert len(xbrl_claims) == 1
    assert xbrl_claims[0].citations[0].period_label == "9M YTD"

    # Hydration drops qualitative prose citing only #XBRL#revenue
    ans = hydrate_and_render_claims(
        synthesized_claims=[
            SynthesizedClaim(
                theme="Geopolitical & Export Controls",
                statement=(
                    "U.S. export controls restricted China shipments "
                    "and disrupted supply chains."
                ),
                materiality="HIGH",
                novelty="UNSPECIFIED",
                chunk_ids=["0001045810-25-000230#XBRL#revenue"],
            )
        ],
        candidates=[],
        xbrl_claims=xbrl_claims,
        has_risk_diff_changes=False,
        gold_nums=[147811000000.0],
        calc_nums=[],
        as_of_cutoff=None,
        route_taken="gemini",
        provider_errors={},
        enforce_entailment=True,
    )
    assert ans.abstained is True
    assert ans.claims == []

    # Direct verifier also rejects qualitative prose citing only #XBRL#
    ver = verify_citation_answer(
        answer=CitationAnswer(
            answer="Export controls restricted sales.",
            claims=[
                ClaimWithCitation(
                    statement="U.S. export controls restricted China shipments.",
                    citations=[
                        CitationRef(
                            chunk_id="0001045810-25-000230#XBRL#revenue",
                            accession_number="0001045810-25-000230",
                            filing_date=date(2025, 11, 19),
                            quote_span="revenue (9M YTD ended 2025-10-26): $147.81B",
                        )
                    ],
                )
            ],
        ),
        retrieved_chunks_by_id={
            "0001045810-25-000230#XBRL#revenue": xbrl_claims[0].statement
        },
        gold_numbers=[147811000000.0],
    )
    assert ver.passed is False
    assert len(ver.unentailed_xbrl_claims) == 1


def test_xbrl_period_duration_formatting_and_period_matching() -> None:
    from sec_research_copilot.rag.calculator import (
        DeterministicCalculator,
        format_xbrl_period_label,
    )
    from sec_research_copilot.rag.synthesizer import _compute_kpi_summary

    assert format_xbrl_period_label("2025-01-27", "2025-10-26") == "9M YTD"
    assert format_xbrl_period_label("2025-07-28", "2025-10-26") == "3M"
    assert format_xbrl_period_label("2025-01-27", "2026-01-25") == "FY"
    assert format_xbrl_period_label(None, "2025-10-26") == "Instant"

    calc = DeterministicCalculator()
    # Mismatched period_start_date between revenue (9M YTD) and gross_profit (3M) must not divide
    notes, _, claims = _compute_kpi_summary(
        [
            {
                "canonical_kpi": "revenue",
                "native_value": 147811000000.0,
                "native_currency": "USD",
                "period_start_date": "2025-01-27",
                "period_end_date": "2025-10-26",
                "filed_at_utc": "2025-11-19T21:00:00Z",
                "accession_number": "0001045810-25-000230",
                "form_type": "10-Q",
            },
            {
                "canonical_kpi": "gross_profit",
                "native_value": 41000000000.0,
                "native_currency": "USD",
                "period_start_date": "2025-07-28",
                "period_end_date": "2025-10-26",
                "filed_at_utc": "2025-11-19T21:00:00Z",
                "accession_number": "0001045810-25-000230",
                "form_type": "10-Q",
            },
        ],
        calc,
    )
    assert "9M YTD ended 2025-10-26" in notes
    assert "gross_margin" not in notes
    assert len(claims) == 1


def test_polish_xbrl_novelty_fx_usd_abbreviations_and_merged_spans() -> None:
    from datetime import date

    from sec_research_copilot.contracts.models import SynthesizedClaim
    from sec_research_copilot.rag.calculator import DeterministicCalculator
    from sec_research_copilot.rag.retrieval import RetrievalCandidate
    from sec_research_copilot.rag.synthesizer import (
        _compute_kpi_summary,
        hydrate_and_render_claims,
    )
    from sec_research_copilot.rag.verifier import extract_best_supporting_span

    # 1 & 2: Foreign XBRL (TWD + USD equivalent) and suppressed NEW badge on #XBRL#-only claim
    calc = DeterministicCalculator()
    notes, _, xclaims = _compute_kpi_summary(
        [
            {
                "canonical_kpi": "revenue",
                "native_value": 2894307700000.0,
                "native_currency": "TWD",
                "usd_value": 88200000000.0,
                "fx_rate_date": "2024-12-31",
                "period_start_date": "2024-01-01",
                "period_end_date": "2024-12-31",
                "filed_at_utc": "2025-04-17T12:00:00Z",
                "accession_number": "0001193125-25-083423",
                "form_type": "20-F",
            }
        ],
        calc,
    )
    assert "2894.31B (2,894,307,700,000 TWD)" in notes
    assert "USD eq: $88.20B (88,200,000,000 USD) @ 2024-12-31 spot" in notes
    assert "USD eq: $88.20B" in xclaims[0].citations[0].quote_span

    xbrl_ans = hydrate_and_render_claims(
        synthesized_claims=[
            SynthesizedClaim(
                theme="Financial Performance",
                statement="TSMC FY2024 revenue was 2894.31B TWD ($88.20B USD).",
                materiality="HIGH",
                novelty="NEW",
                chunk_ids=["0001193125-25-083423#XBRL#revenue"],
            )
        ],
        candidates=[],
        xbrl_claims=xclaims,
        has_risk_diff_changes=True,
        gold_nums=[2894307700000.0, 88200000000.0],
        calc_nums=[],
        as_of_cutoff=None,
        route_taken="gemini",
        provider_errors={},
    )
    assert xbrl_ans.abstained is False
    assert xbrl_ans.claims[0].novelty == "UNSPECIFIED"
    assert "[NEW]" not in xbrl_ans.answer

    # 3: Abbreviation-safe sentence splitting (U.S. does not truncate mid-clause)
    us_chunk = (
        "TSMC entered into CHIPS Act agreements with the U.S. government for Arizona fabs. "
        "Other regulatory permits remain subject to review."
    )
    span, _, ok = extract_best_supporting_span(
        "TSMC entered into CHIPS Act agreements with the U.S. government for Arizona fabs.",
        us_chunk,
    )
    assert ok is True
    assert "government for Arizona fabs" in span

    # 4: Merged supporting spans when two distinct claims cite the same chunk_id
    shared_cand = RetrievalCandidate(
        chunk_id="0001193125-25-083423#RISK_FACTORS#0028",
        cik="0001046179",
        accession_number="0001193125-25-083423",
        form_type="20-F",
        filing_date=date(2025, 4, 17),
        section_code="RISK_FACTORS",
        content_md=(
            "Earthquakes in Taiwan caused NT$3 billion and NT$5.3 billion in losses. "
            "Industrial electricity tariff hikes of 25% and 14% increased fab operating costs."
        ),
    )
    merged_ans = hydrate_and_render_claims(
        synthesized_claims=[
            SynthesizedClaim(
                theme="Supply Chain",
                statement="Earthquakes in Taiwan caused NT$3B and NT$5.3B in losses.",
                materiality="HIGH",
                novelty="UNSPECIFIED",
                chunk_ids=["0001193125-25-083423#RISK_FACTORS#0028"],
            ),
            SynthesizedClaim(
                theme="Supply Chain",
                statement="Electricity tariff hikes of 25% and 14% raised fab operating costs.",
                materiality="MEDIUM",
                novelty="UNSPECIFIED",
                chunk_ids=["0001193125-25-083423#RISK_FACTORS#0028"],
            ),
        ],
        candidates=[shared_cand],
        xbrl_claims=[],
        has_risk_diff_changes=False,
        gold_nums=[],
        calc_nums=[],
        as_of_cutoff=None,
        route_taken="gemini",
        provider_errors={},
    )
    assert len(merged_ans.claims) == 2
    shared_quote = merged_ans.claims[0].citations[0].quote_span
    assert " ... " in shared_quote
    assert "Earthquakes" in shared_quote
    assert "electricity tariff hikes" in shared_quote
