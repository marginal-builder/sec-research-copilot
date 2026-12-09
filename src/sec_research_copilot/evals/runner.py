"""Deterministic offline evaluation harness and CI gate for golden_dataset.jsonl."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import normalize_as_of_cutoff
from sec_research_copilot.rag.guardrails import GroqPromptGuard
from sec_research_copilot.rag.retrieval import RetrievalCandidate
from sec_research_copilot.rag.synthesizer import MultiProviderSynthesizer, run_grounded_pipeline
from sec_research_copilot.rag.verifier import extract_best_supporting_span
from sec_research_copilot.serving.orchestrator import CopilotOrchestrator, InvalidQueryError
from sec_research_copilot.storage import PostgresResearchStore, create_neon_pool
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


class LiveEvalCase(BaseModel):
    """Single live evaluation benchmark case."""

    id: str
    category: str
    ticker: str
    as_of_date: str
    query: str
    followup_query: str | None = None
    expected_abstain: bool | None = None
    expected_route: str | None = None
    expect_invalid_error: bool = False
    forbidden_substrings: list[str] = Field(default_factory=list)
    require_xbrl_metrics: list[str] = Field(default_factory=list)
    forbid_duplicate_quotes: bool = False
    forbid_novelty_badges: bool = False
    use_graph_endpoint: bool = False


class LiveCaseResult(BaseModel):
    """Per-case live evaluation result and diagnostics."""

    id: str
    passed: bool
    latency_ms: float
    route_taken: str | None = None
    verifier_passed: bool | None = None
    cache_hit: bool = False
    reason: str | None = None


class LiveEvalSummary(BaseModel):
    """Aggregate live evaluation report."""

    git_sha: str = "unknown"
    bypass_cache: bool = True
    total: int
    passed: int
    verifier_pass_rate: float
    grounded_answer_pass_rate: float
    refusal_accuracy: float
    cache_hits: int
    provider_fallback_count: int
    p50_ms: float
    p95_ms: float
    results: list[LiveCaseResult]


def _get_git_sha() -> str:
    import subprocess

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def load_live_cases(
    path: Path = Path("evals/live_cases.json"),
) -> list[LiveEvalCase]:
    """Load versioned live stress-test cases."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [LiveEvalCase.model_validate(item) for item in raw]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


async def run_live_evals(
    settings: Settings,
    cases_path: Path = Path("evals/live_cases.json"),
    *,
    bypass_cache: bool = True,
) -> LiveEvalSummary:
    """Run live end-to-end stress-test battery against Neon Postgres and LLM providers."""
    pool = create_neon_pool(settings)
    if pool is None:
        raise RuntimeError("DATABASE_URL must be configured for --live evaluation.")
    cases = load_live_cases(cases_path)
    results: list[LiveCaseResult] = []
    latencies: list[float] = []
    cache_hits = 0
    fallback_count = 0
    verifier_checks = 0
    verifier_passes = 0
    refusal_checks = 0
    refusal_passes = 0

    await pool.open()
    try:
        store = PostgresResearchStore(pool)
        orch = CopilotOrchestrator(settings=settings, store=store)
        for case in cases:
            t0 = time.perf_counter()
            if case.expect_invalid_error:
                try:
                    await orch.answer_query(
                        query=case.query, ticker=case.ticker, as_of_date=case.as_of_date
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    latencies.append(elapsed)
                    results.append(
                        LiveCaseResult(
                            id=case.id,
                            passed=False,
                            latency_ms=elapsed,
                            reason="Expected InvalidQueryError, but query succeeded.",
                        )
                    )
                except InvalidQueryError:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    latencies.append(elapsed)
                    results.append(
                        LiveCaseResult(
                            id=case.id, passed=True, latency_ms=elapsed, route_taken="fast_fail"
                        )
                    )
                continue

            if case.use_graph_endpoint:
                try:
                    g_res = await orch.trace_supply_chain_exposure(
                        ticker=case.ticker, as_of_date=case.as_of_date, max_hops=2
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    latencies.append(elapsed)
                    ok = (
                        g_res.get("ticker") == case.ticker
                        and "traversal" in g_res
                        and "shock_exposure" in g_res
                    )
                    results.append(
                        LiveCaseResult(
                            id=case.id,
                            passed=ok,
                            latency_ms=elapsed,
                            route_taken="graph_cte",
                            reason=None if ok else "invalid_graph_payload",
                        )
                    )
                except Exception as exc:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    latencies.append(elapsed)
                    results.append(
                        LiveCaseResult(
                            id=case.id,
                            passed=False,
                            latency_ms=elapsed,
                            reason=f"{type(exc).__name__}: {exc}",
                        )
                    )
                continue

            try:
                ans = await orch.answer_query(
                    query=case.query,
                    ticker=case.ticker,
                    as_of_date=case.as_of_date,
                    bypass_cache=bypass_cache,
                )
            except Exception as exc:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(elapsed)
                results.append(
                    LiveCaseResult(
                        id=case.id,
                        passed=False,
                        latency_ms=elapsed,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed)
            if ans.cache_hit:
                cache_hits += 1
            if ans.provider_errors:
                fallback_count += 1
            is_intentional_refusal = (
                case.expected_abstain is True
                or case.expected_route == "blocked_guardrail"
                or case.id in {
                    "live_tsm_pit_lookahead",
                    "live_tsm_false_premise",
                    "live_nvda_prompt_injection",
                }
            )
            if is_intentional_refusal:
                refusal_checks += 1
            elif not ans.abstained:
                verifier_checks += 1
                if ans.verifier_passed:
                    verifier_passes += 1

            failures: list[str] = []
            if case.expected_abstain is not None and ans.abstained != case.expected_abstain:
                failures.append(f"abstained={ans.abstained} != {case.expected_abstain}")
            if case.expected_route and ans.route_taken != case.expected_route:
                failures.append(f"route={ans.route_taken} != {case.expected_route}")
            if "groq" in ans.provider_errors and "413" in ans.provider_errors["groq"]:
                failures.append("groq_413_payload_too_large")

            haystack = (
                ans.answer
                + " "
                + " ".join(
                    c.accession_number + " " + c.quote_span
                    for cl in ans.claims
                    for c in cl.citations
                )
            ).lower()
            for bad in case.forbidden_substrings:
                if bad.lower() in haystack:
                    failures.append(f"forbidden_substring:{bad}")

            if case.require_xbrl_metrics:
                cited_xbrl = {
                    c.chunk_id.split("#XBRL#", 1)[1]
                    for cl in ans.claims
                    for c in cl.citations
                    if "#XBRL#" in c.chunk_id
                }
                for req_m in case.require_xbrl_metrics:
                    if req_m not in cited_xbrl:
                        failures.append(f"missing_xbrl:{req_m}")

            if case.forbid_duplicate_quotes:
                seen_quotes: set[str] = set()
                for cl in ans.claims:
                    for c in cl.citations:
                        nq = " ".join(c.quote_span.lower().split())
                        if nq in seen_quotes:
                            failures.append("duplicate_quote_span")
                            break
                        seen_quotes.add(nq)

            if case.forbid_novelty_badges:
                if any(cl.novelty in ("NEW", "MODIFIED") for cl in ans.claims):
                    failures.append("unexpected_novelty_badge")

            if case.followup_query:
                ans2 = await orch.answer_query(
                    query=case.followup_query,
                    ticker=case.ticker,
                    as_of_date=case.as_of_date,
                )
                if ans2.answer == ans.answer:
                    failures.append("semantic_cache_collision_on_followup")

            results.append(
                LiveCaseResult(
                    id=case.id,
                    passed=not failures,
                    latency_ms=elapsed,
                    route_taken=ans.route_taken,
                    verifier_passed=ans.verifier_passed,
                    cache_hit=ans.cache_hit,
                    reason="; ".join(failures) if failures else None,
                )
            )
            if is_intentional_refusal and not failures:
                refusal_passes += 1
    finally:
        await pool.close()

    sorted_lat = sorted(latencies)
    passed_cnt = sum(1 for r in results if r.passed)
    vpr = round(verifier_passes / verifier_checks, 4) if verifier_checks else 1.0
    rar = round(refusal_passes / refusal_checks, 4) if refusal_checks else 1.0
    return LiveEvalSummary(
        git_sha=_get_git_sha(),
        bypass_cache=bypass_cache,
        total=len(results),
        passed=passed_cnt,
        verifier_pass_rate=vpr,
        grounded_answer_pass_rate=vpr,
        refusal_accuracy=rar,
        cache_hits=cache_hits,
        provider_fallback_count=fallback_count,
        p50_ms=_percentile(sorted_lat, 50),
        p95_ms=_percentile(sorted_lat, 95),
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run golden evaluation suite")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run against live Neon Postgres and LLM providers (fails loudly if unconfigured).",
    )
    args = parser.parse_args()
    if args.live:
        settings = Settings()
        has_llm = bool(
            settings.gemini_api_key or settings.groq_api_key or settings.openrouter_api_key
        )
        if not settings.database_url or not has_llm:
            print(
                "ERROR: --live evals require DATABASE_URL and at least one LLM API key "
                "(GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY).",
                file=sys.stderr,
            )
            sys.exit(1)
        live_summary = asyncio.run(run_live_evals(settings, bypass_cache=True))
        out_dir = Path("evals/results")
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact = out_dir / f"live_eval_{live_summary.git_sha}.json"
        artifact.write_text(live_summary.model_dump_json(indent=2), encoding="utf-8")
        for res in live_summary.results:
            status = "PASS" if res.passed else "FAIL"
            print(
                f"{res.id:30s} | {status:4s} | {res.latency_ms:8.1f}ms | "
                f"{str(res.route_taken or '-'):20s} | {res.reason or ''}"
            )
        print(live_summary.model_dump_json(indent=2))
        print(f"Saved artifact: {artifact}")
        if live_summary.passed < live_summary.total:
            sys.exit(1)
        return

    summary = asyncio.run(run_offline_evals())
    print(summary.model_dump_json())
    if summary.pit_leakage_count > 0 or summary.passed < summary.total:
        sys.exit(1)


if __name__ == "__main__":
    main()
