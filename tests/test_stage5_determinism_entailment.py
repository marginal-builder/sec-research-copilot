"""Stage 5 tests: L1/L2 cache determinism, entity grounding, v3 chunker, facet gate."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    CitationRef,
    ClaimWithCitation,
)
from sec_research_copilot.rag.embedder import EmbeddingQuotaExhaustedError
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.rag.verifier import verify_citation_answer
from sec_research_copilot.serving.app import create_app
from sec_research_copilot.serving.orchestrator import CopilotOrchestrator
from sec_research_copilot.storage import InMemoryChunkRecord, InMemoryResearchStore
from sec_research_copilot.transform.chunker import CHUNKING_VERSION, chunk_section_markdown


async def test_l1_cache_determinism_under_embedding_quota_fault_injection() -> None:
    """Runs 2-5 return deterministic L1_HIT even when embedder raises 429 after Run 1."""

    class FaultyAfterFirstEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        async def embed_query(self, text: str) -> list[float]:
            _ = text
            self.calls += 1
            if self.calls == 1:
                return [1.0, 0.0, 0.0]
            raise EmbeddingQuotaExhaustedError("429 quota exhausted")

    store = InMemoryResearchStore(
        chunks=[
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-1",
                    cik="0001045810",
                    accession_number="0001045810-26-000052",
                    form_type="10-Q",
                    filing_date=date(2026, 5, 20),
                    section_code="RISK_FACTORS",
                    content_md=(
                        "[NVDA | 10-Q | filed 2026-05-20 | RISK_FACTORS | Item 1A Risk Factors]\n"
                        "We incurred a $4.5 billion charge in Q1 FY2026 for H20 export controls."
                    ),
                ),
                filed_at_utc=datetime(2026, 5, 20, 21, 0, tzinfo=UTC),
                embedding=[1.0, 0.0, 0.0],
            ),
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-2",
                    cik="0001045810",
                    accession_number="0001045810-26-000052",
                    form_type="10-Q",
                    filing_date=date(2026, 5, 20),
                    section_code="RISK_FACTORS",
                    content_md=(
                        "[NVDA | 10-Q | filed 2026-05-20 | RISK_FACTORS | Item 1A Risk Factors]\n"
                        "Long manufacturing lead times and supplier capacity constraints hurt."
                    ),
                ),
                filed_at_utc=datetime(2026, 5, 20, 21, 0, tzinfo=UTC),
                embedding=[0.9, 0.1, 0.0],
            ),
        ]
    )
    from sec_research_copilot.contracts.models import ClaimFirstPayload, SynthesizedClaim
    from sec_research_copilot.rag.retrieval import RetrievalResult

    class FakeReranker:
        async def rerank(
            self, query: str, candidates: list[RetrievalCandidate], *, top_k: int = 12
        ) -> RetrievalResult:
            _ = (query, top_k)
            return RetrievalResult(chunks=candidates, reranker_skipped=False)

    from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer

    class FakeSynthesizer(MultiProviderSynthesizer):
        async def synthesize_claims(self, **kwargs: object):  # type: ignore[override]
            _ = kwargs
            payload = ClaimFirstPayload(
                claims=[
                    SynthesizedClaim(
                        theme="Geopolitical & Export Controls",
                        statement=(
                            "We incurred a $4.5 billion charge in Q1 FY2026 "
                            "for H20 export controls."
                        ),
                        materiality="HIGH",
                        novelty="UNSPECIFIED",
                        chunk_ids=["nvda-1"],
                    ),
                    SynthesizedClaim(
                        theme="Supply Chain & Manufacturing",
                        statement=(
                            "Long manufacturing lead times and supplier "
                            "capacity constraints hurt."
                        ),
                        materiality="MEDIUM",
                        novelty="UNSPECIFIED",
                        chunk_ids=["nvda-2"],
                    ),
                ]
            )
            return payload, "gemini", {}

    from sec_research_copilot.rag.guardrails import GuardrailDecision

    class FakeGuard:
        async def screen_query(self, *args: object, **kwargs: object) -> GuardrailDecision:
            _ = (args, kwargs)
            return GuardrailDecision(allowed=True, prompt_guard_degraded=False)

    embedder = FaultyAfterFirstEmbedder()
    orch = CopilotOrchestrator(
        settings=Settings(_env_file=None),
        store=store,
        embedder=embedder,
    )
    orch._guard = FakeGuard()  # type: ignore[assignment]
    orch._reranker = FakeReranker()  # type: ignore[assignment]
    orch._synthesizer = FakeSynthesizer(Settings(_env_file=None))

    q = "What were the key supply-chain and geopolitical risks?"
    ans1 = await orch.answer_query(q, ticker="NVDA", as_of_date="2026-06-01")
    assert ans1.cache_tier == "MISS"
    assert ans1.verifier_status == "PASS"

    for _ in range(4):
        ans_n = await orch.answer_query(q, ticker="NVDA", as_of_date="2026-06-01")
        assert ans_n.cache_hit is True
        assert ans_n.cache_tier == "L1_HIT"
        assert ans_n.answer == ans1.answer
    assert embedder.calls == 1


def test_verifier_rejects_run1_and_run4_entity_hallucinations() -> None:
    """Verifier deterministically rejects Taiwan/South Korea/foundries/testing hallucinations."""
    chunk_0003 = (
        "Extended lead times may occur if we experience other supply constraints caused by "
        "natural disasters, pandemics or other events. Geopolitical tensions in regions where "
        "we rely on suppliers, contract manufacturers, and assembly partners that are critical "
        "to our supply continuity, could have a material adverse impact on us."
    )
    chunk_0002 = (
        "Our ability to sell certain products has been and could be impeded if components "
        "necessary for the finished products are not available from third parties. "
        "All of these factors may negatively impact our gross margins and financial results."
    )

    run4_claim = ClaimWithCitation(
        statement=(
            "The company relies on a limited number of third-party foundries and suppliers for "
            "semiconductor manufacturing, assembly, and testing, creating risks related to "
            "geopolitical tensions in regions like Taiwan and South Korea."
        ),
        citations=[
            CitationRef(
                chunk_id="0001045810-26-000052#RISK_FACTORS#0003",
                accession_number="0001045810-26-000052",
                filing_date=date(2026, 5, 20),
                quote_span="Geopolitical tensions in regions...",
            )
        ],
    )
    ver4 = verify_citation_answer(
        answer=CitationAnswer(answer=run4_claim.statement, claims=[run4_claim]),
        retrieved_chunks_by_id={"0001045810-26-000052#RISK_FACTORS#0003": chunk_0003},
    )
    assert not ver4.passed
    assert "taiwan" in ver4.ungrounded_entities
    assert "south korea" in ver4.ungrounded_entities
    assert "foundries" in ver4.ungrounded_entities
    assert "testing" in ver4.ungrounded_entities

    run1_claim = ClaimWithCitation(
        statement=(
            "The company faces risks from long manufacturing lead times and reliance on "
            "third-party foundries and suppliers, which negatively impact gross margins."
        ),
        citations=[
            CitationRef(
                chunk_id="0001045810-26-000052#RISK_FACTORS#0002",
                accession_number="0001045810-26-000052",
                filing_date=date(2026, 5, 20),
                quote_span="All of these factors may negatively impact our gross margins.",
            )
        ],
    )
    ver1 = verify_citation_answer(
        answer=CitationAnswer(answer=run1_claim.statement, claims=[run1_claim]),
        retrieved_chunks_by_id={"0001045810-26-000052#RISK_FACTORS#0002": chunk_0002},
    )
    assert not ver1.passed
    assert "foundries" in ver1.ungrounded_entities


def test_v3_chunker_strips_page_artifacts_and_snaps_complete_sentences() -> None:
    """v3 chunker scrubs '; 32 •' page breaks and produces sentence-complete chunks."""
    assert CHUNKING_VERSION == "v3"
    raw_md = (
        "Factors that have caused our revenue to fluctuate include; 32 •purchasing decisions made\n"
        "by distributors and OEMs. Supply constraints in regions where we rely on partners\n\n"
        "could adversely affect our results. Extended lead times may occur due to disasters."
    )
    chunks = chunk_section_markdown(
        cik="0001045810",
        accession_number="0001045810-26-000052",
        form_type="10-Q",
        filed_at_utc=datetime(2026, 5, 20, tzinfo=UTC),
        filing_date=date(2026, 5, 20),
        section_code="RISK_FACTORS",
        section_heading="Item 1A. Risk Factors",
        content_md=raw_md,
        ticker="NVDA",
        prose_target_tokens=60,
    )
    assert chunks
    for ch in chunks:
        assert "32 •" not in ch.content_md
        body = ch.content_md.split("\n", 1)[1].strip()
        assert not body[0].islower(), f"Mid-sentence start: {body[:40]}"
        assert body[-1] in ".!?:\"')"


async def test_facet_coverage_gate_flags_missing_facet_and_trace_endpoint() -> None:
    """Missing required facet marks verifier_status PARTIAL and trace endpoint returns trace."""
    store = InMemoryResearchStore(
        chunks=[
            InMemoryChunkRecord(
                candidate=RetrievalCandidate(
                    chunk_id="nvda-supply-only",
                    cik="0001045810",
                    accession_number="0001045810-26-000052",
                    form_type="10-Q",
                    filing_date=date(2026, 5, 20),
                    section_code="RISK_FACTORS",
                    content_md=(
                        "[NVDA | 10-Q | filed 2026-05-20 | RISK_FACTORS]\n"
                        "Supplier capacity constraints and long lead times affect product delivery."
                    ),
                ),
                filed_at_utc=datetime(2026, 5, 20, 21, 0, tzinfo=UTC),
            )
        ]
    )
    orch = CopilotOrchestrator(settings=Settings(_env_file=None), store=store)
    ans = await orch.answer_query(
        "What were the key supply-chain and geopolitical risks?",
        ticker="NVDA",
        as_of_date="2026-06-01",
    )
    assert ans.verifier_status == "PARTIAL"
    assert "Geopolitical & Export Controls" in ans.uncovered_facets
    assert ans.trace_id is not None

    app = create_app(Settings(_env_file=None), store=store)
    with TestClient(app) as client:
        tr = client.get(f"/api/v1/traces/{ans.trace_id}")
        assert tr.status_code == 200
        assert tr.json()["trace_id"] == ans.trace_id


def test_repair_soft_line_wraps_heals_broken_20f_sentences() -> None:
    from sec_research_copilot.transform.text_utils import repair_soft_line_wraps

    raw = (
        "### Item 3.D Risk Factors\n\n"
        "We recognized approximately NT$3\n\nbillion and NT$5.3 billion in losses.\n\n"
        "Despite our\n\nefforts, any tariffs imposed on imports of\n\n"
        "semiconductor manufacturing equipment could raise costs.\n\n"
        "- First bullet point"
    )
    repaired = repair_soft_line_wraps(raw)
    assert "NT$3 billion and NT$5.3 billion in losses." in repaired
    assert "Despite our efforts, any tariffs imposed on imports of semiconductor" in repaired
    assert "### Item 3.D Risk Factors\n\nWe recognized" in repaired
    assert "\n\n- First bullet point" in repaired


def test_verifier_rejects_ungrounded_calendar_month_year() -> None:
    chunk_text = (
        "We recognized approximately NT$3 billion and NT$5.3 billion in losses from "
        "earthquakes, net of insurance claim, respectively, in the second quarter of 2024 "
        "and the first quarter of 2025."
    )
    claim = ClaimWithCitation(
        statement=(
            "The company recognized losses from earthquakes in April 2024 and January 2025 "
            "totaling NT$3 billion and NT$5.3 billion."
        ),
        citations=[
            CitationRef(
                index=1,
                chunk_id="0001628280-26-025362#RISK_FACTORS#0020",
                accession_number="0001628280-26-025362",
                form_type="20-F",
                filing_date="2026-04-16",
                section_code="RISK_FACTORS",
                quote_span=chunk_text,
            )
        ],
    )
    ans = CitationAnswer(
        answer="Grounded summary.",
        claims=[claim],
        abstained=False,
        route_taken="hybrid",
        verifier_passed=True,
    )
    res = verify_citation_answer(
        answer=ans,
        retrieved_chunks_by_id={"0001628280-26-025362#RISK_FACTORS#0020": chunk_text},
    )
    assert not res.passed
    assert any(
        "april 2024" in e.lower() or "january 2025" in e.lower()
        for e in res.ungrounded_entities
    )


@pytest.mark.asyncio
async def test_cloudflare_embedder_returns_l2_normalized_768d_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math

    import httpx

    from sec_research_copilot.rag.embedder import (
        CLOUDFLARE_EMBEDDING_MODEL_ID,
        EMBEDDING_DIMS,
        CloudflareEmbedder,
        create_embedder,
    )

    def fake_handler(request: httpx.Request) -> httpx.Response:
        assert "@cf/baai/bge-base-en-v1.5" in str(request.url)
        raw_vec = [float((i % 7) + 1) for i in range(EMBEDDING_DIMS)]
        return httpx.Response(200, json={"success": True, "result": {"data": [raw_vec]}})

    transport = httpx.MockTransport(fake_handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    settings = Settings(
        _env_file=None,
        cloudflare_account_id="acct-123",
        cloudflare_api_token="tok-456",
    )
    embedder = create_embedder(settings, for_serving=True)
    assert isinstance(embedder, CloudflareEmbedder)
    assert embedder.model_id == CLOUDFLARE_EMBEDDING_MODEL_ID

    vec = await embedder.embed_query("What were TSMC's earthquake losses?")
    assert len(vec) == EMBEDDING_DIMS
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-6


def test_executive_brief_routing_expands_financial_and_risk_facets() -> None:
    from sec_research_copilot.rag.retrieval import is_executive_brief_query, plan_query_facets

    assert is_executive_brief_query("what should i know")
    sub_qs, themes = plan_query_facets(
        "what should i know", domicile_country="Taiwan", sector_role="Foundry"
    )
    assert themes == ["Key Findings", "Financial Exposure & Operations"]
    assert len(sub_qs) == 3
    assert any("revenue" in sq and "margin" in sq for sq in sub_qs)
    assert any("Taiwan" in sq and "export controls" in sq for sq in sub_qs)


def test_clean_offline_excerpt_strips_bracket_header_and_boilerplate() -> None:
    from sec_research_copilot.rag.synthesizer import _clean_offline_excerpt

    raw = (
        "[TSM | 20-F | filed 2026-04-16 | RISK_FACTORS | Item 3.D Risk Factors]\n"
        "Reasons for the Offer and Use of Proceeds. Not applicable. "
        "Export controls may restrict shipments of advanced ICs to specified destinations. "
        "This could materially reduce our revenue."
    )
    cleaned = _clean_offline_excerpt(raw, max_chars=280)
    assert not cleaned.startswith("[TSM")
    assert "Not applicable" not in cleaned
    assert cleaned.startswith("Export controls may restrict shipments")


def test_strip_item3_boilerplate_removes_20f_preamble() -> None:
    from sec_research_copilot.transform.sections import strip_item3_boilerplate

    raw = (
        "ITEM 3. KEY INFORMATION\n"
        "A. [Reserved]\n"
        "B. Capitalization and Indebtedness. Not applicable.\n"
        "C. Reasons for the Offer and Use of Proceeds. Not applicable.\n"
        "D. Risk Factors\n"
        "We wish to caution readers that forward-looking statements involve risks.\n\n"
        "Our operations are concentrated in Taiwan and exposed to natural disasters."
    )
    cleaned = strip_item3_boilerplate(raw)
    assert "Reasons for the Offer" not in cleaned
    assert "Capitalization and Indebtedness" not in cleaned
    assert "We wish to caution readers" not in cleaned
    assert "Our operations are concentrated in Taiwan" in cleaned


def test_verifier_catches_polarity_modality_and_entity_number_swap() -> None:
    chunk = (
        "In 2023, we introduced Grace for HPC. In 2024, we launched Blackwell "
        "connecting 36 Grace CPUs and 72 Blackwell GPUs. "
        "We have not generated revenue under the H200 program to date. "
        "Future tariffs could increase our manufacturing costs."
    )
    cid = "0001045810-26-000021#BUSINESS#0002"

    def _check(stmt: str):
        ans = CitationAnswer(
            answer=stmt,
            claims=[
                ClaimWithCitation(
                    statement=stmt,
                    citations=[
                        CitationRef(
                            chunk_id=cid,
                            accession_number="0001045810-26-000021",
                            filing_date=date(2026, 2, 26),
                            quote_span=chunk,
                        )
                    ],
                )
            ],
            abstained=False,
            route_taken="gemini",
            verifier_passed=True,
        )
        return verify_citation_answer(answer=ans, retrieved_chunks_by_id={cid: chunk})

    pol_res = _check("NVIDIA has generated revenue under the H200 program to date.")
    assert not pol_res.passed and pol_res.polarity_mismatches

    mod_res = _check("Future tariffs caused higher manufacturing costs.")
    assert not mod_res.passed and mod_res.modality_mismatches

    swap_res = _check("Blackwell launched in 2023.")
    assert not swap_res.passed and swap_res.binding_mismatches

    ok_res = _check(
        "In 2024, NVIDIA launched Blackwell connecting 36 Grace CPUs and 72 Blackwell GPUs."
    )
    assert ok_res.passed
