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
