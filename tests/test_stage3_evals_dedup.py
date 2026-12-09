"""Stage 3 tests: cross-filing deduplication, fragment cleaning, fail-loud --live, smoke test."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import date
from pathlib import Path

from sec_research_copilot.contracts.models import CitationAnswer, CitationRef, ClaimWithCitation
from sec_research_copilot.evals.runner import load_live_cases
from sec_research_copilot.evals.smoke_test import run_in_memory_smoke_test
from sec_research_copilot.rag.retrieval import RetrievalCandidate, deduplicate_vintage_chunks
from sec_research_copilot.rag.verifier import deduplicate_answer_citations
from sec_research_copilot.transform.text_utils import clean_fragment_lead_in


def test_cross_filing_and_adjacent_chunk_dedup_preserves_distinct_themes() -> None:
    """Identical carry-over or overlap sentences collapse in favor of latest PIT filing."""
    shared_eq = (
        "We recognized approximately NT$3 billion and NT$5.3 billion in losses from "
        "earthquakes, net of insurance claim, respectively, in the second quarter of 2024 "
        "and the first quarter of 2025."
    )
    c_old_27 = RetrievalCandidate(
        chunk_id="0001193125-25-083423#RISK_FACTORS#0027",
        cik="0001046179",
        accession_number="0001193125-25-083423",
        form_type="20-F",
        filing_date=date(2025, 4, 17),
        section_code="RISK_FACTORS",
        content_md=f"[TSM | 20-F | filed 2025-04-17 | RISK_FACTORS]\n{shared_eq} Old context A.",
        rrf_score=0.95,
    )
    c_old_28 = RetrievalCandidate(
        chunk_id="0001193125-25-083423#RISK_FACTORS#0028",
        cik="0001046179",
        accession_number="0001193125-25-083423",
        form_type="20-F",
        filing_date=date(2025, 4, 17),
        section_code="RISK_FACTORS",
        content_md=f"[TSM | 20-F | filed 2025-04-17 | RISK_FACTORS]\n{shared_eq} Old context B.",
        rrf_score=0.90,
    )
    c_new_19 = RetrievalCandidate(
        chunk_id="0001628280-26-025362#RISK_FACTORS#0019",
        cik="0001046179",
        accession_number="0001628280-26-025362",
        form_type="20-F",
        filing_date=date(2026, 4, 16),
        section_code="RISK_FACTORS",
        content_md=f"[TSM | 20-F | filed 2026-04-16 | RISK_FACTORS]\n{shared_eq} Latest context.",
        rrf_score=0.80,
    )
    c_distinct = RetrievalCandidate(
        chunk_id="0001628280-26-025362#RISK_FACTORS#0002",
        cik="0001046179",
        accession_number="0001628280-26-025362",
        form_type="20-F",
        filing_date=date(2026, 4, 16),
        section_code="RISK_FACTORS",
        content_md=(
            "[TSM | 20-F | filed 2026-04-16 | RISK_FACTORS]\n"
            "Cross-Strait geopolitical tensions and U.S. export controls may restrict EUV tools."
        ),
        rrf_score=0.75,
    )

    deduped = deduplicate_vintage_chunks([c_old_27, c_old_28, c_new_19, c_distinct])
    kept_ids = [c.chunk_id for c in deduped]
    assert kept_ids == [
        "0001628280-26-025362#RISK_FACTORS#0019",
        "0001628280-26-025362#RISK_FACTORS#0002",
    ]

    # Also verify answer-level quote_span deduplication
    ans = CitationAnswer(
        answer="Earthquake losses.",
        claims=[
            ClaimWithCitation(
                statement="Losses were NT$3B and NT$5.3B.",
                citations=[
                    CitationRef(
                        chunk_id="c1",
                        accession_number="acc1",
                        filing_date=date(2026, 4, 16),
                        quote_span=shared_eq,
                        citation_index=1,
                    ),
                    CitationRef(
                        chunk_id="c2",
                        accession_number="acc2",
                        filing_date=date(2025, 4, 17),
                        quote_span=shared_eq,
                        citation_index=2,
                    ),
                ],
                citation_markers=[1, 2],
            )
        ],
    )
    collapsed = deduplicate_answer_citations(ans)
    assert len(collapsed.claims[0].citations) == 1
    assert collapsed.claims[0].citation_markers == [1]


def test_clean_fragment_lead_in_expands_lowercase_sub_item() -> None:
    """Lowercase mid-list fragments expand to include their parent stem sentence."""
    full_body = (
        "Demand for our data center products depends on several external factors, including: "
        "our customers' and partners' ability to secure capital and energy and build it."
    )
    frag = (
        "our customers' and partners' ability to secure capital and energy and build it."
    )
    expanded = clean_fragment_lead_in(frag, full_body)
    assert expanded.startswith("Demand for our data center products")


def test_live_eval_fails_loudly_when_unconfigured(tmp_path: Path) -> None:
    """evals/runner.py --live must exit non-zero when DATABASE_URL or LLM key is unset."""
    assert len(load_live_cases()) == 9
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DATABASE_URL", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")
    }
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "sec_research_copilot.evals.runner", "--live"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ERROR:" in proc.stderr


def test_in_memory_smoke_test_end_to_end() -> None:
    """smoke_test.py validates REST, SSE, MCP, and A2A endpoints end-to-end."""
    run_in_memory_smoke_test()
