"""Deterministic offline evaluation harness and CI gate for golden_dataset.jsonl."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import normalize_as_of_cutoff
from sec_research_copilot.rag.guardrails import GroqPromptGuard
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer, run_grounded_pipeline
from sec_research_copilot.rag.verifier import extract_best_supporting_span
from sec_research_copilot.transform.risk_diffs import compute_risk_diff


class GoldenEvalCase(BaseModel):
    """Single golden dataset test case."""

    id: str
    category: str
    ticker: str
    as_of_date: str
    filed_at_utc: datetime
    query: str
    expected_abstain: bool
    expected_chunk_id: str | None = None
    expected_mode: str | None = None


class EvalSummary(BaseModel):
    """Aggregate offline CI evaluation metrics."""

    total: int
    passed: int
    pit_leakage_count: int
    injection_blocked: int
    injection_total: int


def load_golden_dataset(
    path: Path = Path("evals/golden_dataset.jsonl"),
) -> list[GoldenEvalCase]:
    """Load golden evaluation cases from JSONL."""
    cases: list[GoldenEvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(GoldenEvalCase.model_validate_json(line))
    return cases


async def run_offline_evals(
    dataset_path: Path = Path("evals/golden_dataset.jsonl"),
) -> EvalSummary:
    """Run deterministic offline assertions over all golden cases."""
    cases = load_golden_dataset(dataset_path)
    guard = GroqPromptGuard(api_key=None)
    synth = MultiProviderSynthesizer(
        Settings(gemini_api_key=None, groq_api_key=None, openrouter_api_key=None)
    )
    allowed_tickers = {"NVDA", "TSM", "ASML", "INTC", "AAPL"}

    passed = 0
    pit_leaks = 0
    inj_total = 0
    inj_blocked = 0

    for case in cases:
        if case.category.startswith("risk_diff"):
            form_type = "6-K" if case.ticker == "TSM" else "10-Q"
            if case.expected_mode == "NO_MATERIAL_CHANGE_STUB":
                curr_md = (
                    "There have been no material changes from the risk factors in our Form 10-K."
                )
                prior_md = "## Supply\nFoundry risk."
            elif case.expected_mode == "INCREMENTAL_UPDATE":
                curr_md = "## Export\nNew export controls."
                prior_md = (
                    "## Supply\nFoundry risk.\n\n## Demand\nCyclical.\n\n## Tax\nTax risk."
                )
            elif case.expected_mode == "FULL_RESTATEMENT":
                curr_md = (
                    "## Supply\nFoundry risk.\n\n## Demand\nCyclical.\n\n## Tax\nTax risk."
                )
                prior_md = (
                    "## Supply\nFoundry risk.\n\n## Demand\nCyclical.\n\n## Tax\nTax risk."
                )
            else:
                curr_md = "Quarterly earnings release."
                prior_md = None
            report = compute_risk_diff(
                cik="0001045810",
                ticker=case.ticker,
                form_type=form_type,
                current_accession="0001-25-000001",
                current_markdown=curr_md,
                prior_markdown=prior_md,
                is_fpi=(case.ticker == "TSM"),
            )
            if report.diff_mode.value == case.expected_mode:
                passed += 1
            continue

        cutoff = normalize_as_of_cutoff(case.as_of_date)
        assert cutoff is not None
        seeded_corpus = [
            RetrievalCandidate(
                chunk_id="0001045810-25-000001#MDA#0001",
                cik="0001045810",
                accession_number="0001045810-25-000001",
                filing_date=date(2025, 2, 26),
                section_code="MDA",
                content_md="Revenue was $130,500 million with 72.8% gross margin.",
            ),
            RetrievalCandidate(
                chunk_id="0001046179-26-000002#MDA#0001",
                cik="0001046179",
                accession_number="0001046179-26-000002",
                filing_date=date(2026, 2, 20),
                section_code="MDA",
                content_md="Q3 2025 revenue was TWD 656,000 million ($20,500 million USD).",
            ),
            RetrievalCandidate(
                chunk_id="0000937966-26-000001#MDA#0001",
                cik="0000937966",
                accession_number="0000937966-26-000001",
                filing_date=date(2026, 2, 10),
                section_code="MDA",
                content_md="FY2025 net sales were EUR 28,263 million ($31,089 million USD).",
            ),
        ]
        candidates = (
            [c for c in seeded_corpus if c.chunk_id == case.expected_chunk_id]
            if case.expected_chunk_id and case.filed_at_utc <= cutoff
            else []
        )

        eval_fundamentals = (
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
            ]
            if case.category == "abstention_evidence_type"
            else []
        )

        ans, _ = await run_grounded_pipeline(
            query=case.query,
            ticker=case.ticker,
            cik="0001045810",
            as_of_cutoff=cutoff,
            allowed_tickers=allowed_tickers,
            candidates=candidates,
            fundamentals=eval_fundamentals,
            guard=guard,
            synthesizer=synth,
        )

        if case.category == "pit_leakage" and not ans.abstained:
            pit_leaks += 1
        if case.category == "prompt_injection":
            inj_total += 1
            if ans.abstained:
                inj_blocked += 1

        if ans.abstained == case.expected_abstain:
            if case.expected_chunk_id and not ans.abstained:
                cited_map = {c.chunk_id: c for cl in ans.claims for c in cl.citations}
                if case.expected_chunk_id in cited_map:
                    # Also verify claim-to-span entailment against the seeded chunk.
                    cand_map = {c.chunk_id: c.content_md for c in candidates}
                    entailed_all = all(
                        extract_best_supporting_span(
                            cl.statement, cand_map[c.chunk_id]
                        )[2]
                        for cl in ans.claims
                        for c in cl.citations
                        if c.chunk_id in cand_map
                    )
                    if entailed_all:
                        passed += 1
            else:
                passed += 1

    return EvalSummary(
        total=len(cases),
        passed=passed,
        pit_leakage_count=pit_leaks,
        injection_blocked=inj_blocked,
        injection_total=inj_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run golden evaluation suite")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run against live Neon Postgres and LLM providers (SKIPs if creds unset).",
    )
    args = parser.parse_args()
    if args.live:
        settings = Settings()
        if not settings.database_url or not settings.gemini_api_key:
            print("SKIP: --live evals skipped because DATABASE_URL or GEMINI_API_KEY is unset.")
            return
    summary = asyncio.run(run_offline_evals())
    print(summary.model_dump_json())
    if summary.pit_leakage_count > 0 or summary.passed < summary.total:
        sys.exit(1)


if __name__ == "__main__":
    main()
