"""Frontier pass^5 consistency, L1 determinism, entity-grounding & chunk-boundary benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.rag.verifier import extract_ungrounded_entities
from sec_research_copilot.serving.orchestrator import CopilotOrchestrator
from sec_research_copilot.storage import (
    PostgresResearchStore,
    check_v3_chunk_boundary_integrity,
    create_neon_pool,
)


class ConsistencyReport(BaseModel):
    """Aggregate pass^5 determinism and hallucination metrics."""

    git_sha: str = "unknown"
    mode: str = "warm"
    trials_per_issuer: int
    l1_determinism_rate: float
    cold_retrieved_chunk_jaccard: float | None = None
    cold_cited_chunk_jaccard: float | None = None
    cold_claim_agreement_rate: float | None = None
    nvda_cold_pass_rate: float | None = None
    entity_hallucination_rate: float
    chunk_boundary_integrity: float
    p50_ms: float
    p95_ms: float
    details: list[dict[str, Any]]


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


async def run_consistency_benchmark(
    trials: int = 5, *, bypass_cache: bool = False
) -> ConsistencyReport:
    """Run N=5 trials on NVDA and TSM (2026-06-01) in warm or cold (bypass-cache) mode."""
    settings = Settings()
    pool = create_neon_pool(settings)
    if pool is None or not settings.direct_database_url:
        raise RuntimeError("DATABASE_URL and DIRECT_DATABASE_URL must be configured.")

    # Check v3 chunk boundary integrity in Neon for NVDA, TSM, ASML
    clean_v3, total_v3 = check_v3_chunk_boundary_integrity(settings.direct_database_url)
    chunk_integrity = round(clean_v3 / total_v3, 4) if total_v3 else 1.0

    await pool.open()
    latencies: list[float] = []
    l1_hits = 0
    l1_expected = 0
    cold_retrieved_jaccards: list[float] = []
    cold_cited_jaccards: list[float] = []
    cold_agreements = 0
    cold_pairs = 0
    nvda_cold_total = 0
    nvda_cold_passes = 0
    total_claims = 0
    hallucinated_claims = 0
    details: list[dict[str, Any]] = []

    try:
        store = PostgresResearchStore(pool)
        orch = CopilotOrchestrator(settings=settings, store=store)
        query = "What were the key supply-chain and geopolitical risks?"
        for ticker in ("NVDA", "TSM"):
            baseline_answer: str | None = None
            baseline_retrieved: set[str] | None = None
            baseline_cited: set[str] | None = None
            for t_idx in range(trials):
                stage_ms: dict[str, float] = {}
                last_ts = time.perf_counter()

                async def _on_stage(
                    stage: str,
                    _meta: dict[str, Any],
                    _timings: dict[str, float] = stage_ms,
                ) -> None:
                    nonlocal last_ts
                    now = time.perf_counter()
                    _timings[stage] = round((now - last_ts) * 1000.0, 2)
                    last_ts = now

                t0 = time.perf_counter()
                ans = await orch.answer_query(
                    query=query,
                    ticker=ticker,
                    as_of_date="2026-06-01",
                    bypass_cache=bypass_cache,
                    on_stage=_on_stage,
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(elapsed)
                retrieved_ids = set(ans.retrieved_chunk_ids)
                cited_ids = {
                    c.chunk_id for cl in ans.claims for c in cl.citations
                }
                if bypass_cache and ticker == "NVDA":
                    nvda_cold_total += 1
                    if ans.verifier_status == "PASS":
                        nvda_cold_passes += 1
                if t_idx == 0:
                    baseline_answer = ans.answer
                    baseline_retrieved = retrieved_ids
                    baseline_cited = cited_ids
                else:
                    l1_expected += 1
                    if ans.cache_tier == "L1_HIT" and ans.answer == baseline_answer:
                        l1_hits += 1
                    if bypass_cache:
                        cold_pairs += 1
                        if ans.answer == baseline_answer:
                            cold_agreements += 1
                        if baseline_retrieved is not None and (baseline_retrieved | retrieved_ids):
                            r_jacc = len(baseline_retrieved & retrieved_ids) / len(
                                baseline_retrieved | retrieved_ids
                            )
                            cold_retrieved_jaccards.append(r_jacc)
                        if baseline_cited is not None and (baseline_cited | cited_ids):
                            c_jacc = len(baseline_cited & cited_ids) / len(
                                baseline_cited | cited_ids
                            )
                            cold_cited_jaccards.append(c_jacc)

                for cl in ans.claims:
                    total_claims += 1
                    cited_txt = "\n".join(c.full_text or c.quote_span for c in cl.citations)
                    if extract_ungrounded_entities(cl.statement, cited_txt):
                        hallucinated_claims += 1

                details.append(
                    {
                        "ticker": ticker,
                        "trial": t_idx + 1,
                        "latency_ms": elapsed,
                        "cache_tier": ans.cache_tier,
                        "route_taken": ans.route_taken,
                        "verifier_status": ans.verifier_status,
                        "claims": len(ans.claims),
                        "abstention_reason": ans.abstention_reason,
                        "provider_errors": ans.provider_errors,
                        "stage_ms": stage_ms,
                    }
                )
    finally:
        if orch._bg_tasks:
            await asyncio.gather(*list(orch._bg_tasks), return_exceptions=True)
        await pool.close()

    sorted_lat = sorted(latencies)
    return ConsistencyReport(
        git_sha=_get_git_sha(),
        mode="cold" if bypass_cache else "warm",
        trials_per_issuer=trials,
        l1_determinism_rate=round(l1_hits / l1_expected, 4) if l1_expected else 1.0,
        cold_retrieved_chunk_jaccard=(
            round(sum(cold_retrieved_jaccards) / len(cold_retrieved_jaccards), 4)
            if cold_retrieved_jaccards
            else None
        ),
        cold_cited_chunk_jaccard=(
            round(sum(cold_cited_jaccards) / len(cold_cited_jaccards), 4)
            if cold_cited_jaccards
            else None
        ),
        cold_claim_agreement_rate=(
            round(cold_agreements / cold_pairs, 4) if cold_pairs else None
        ),
        nvda_cold_pass_rate=(
            round(nvda_cold_passes / nvda_cold_total, 4) if nvda_cold_total else None
        ),
        entity_hallucination_rate=(
            round(hallucinated_claims / total_claims, 4) if total_claims else 0.0
        ),
        chunk_boundary_integrity=chunk_integrity,
        p50_ms=_percentile(sorted_lat, 50),
        p95_ms=_percentile(sorted_lat, 95),
        details=details,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pass^5 consistency benchmark")
    parser.add_argument(
        "--mode",
        choices=["warm", "cold"],
        default="warm",
        help="Run warm (L1 cache enabled) or cold (--bypass-cache) trials.",
    )
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    bypass = args.mode == "cold"
    report = asyncio.run(run_consistency_benchmark(trials=args.trials, bypass_cache=bypass))
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"consistency_{report.mode}_{report.git_sha}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    print(f"Saved artifact: {out_path}")
    if report.entity_hallucination_rate > 0.0 or (
        not bypass and report.l1_determinism_rate < 1.0
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
