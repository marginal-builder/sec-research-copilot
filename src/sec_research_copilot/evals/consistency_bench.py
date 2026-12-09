"""Frontier pass^5 consistency, L1 determinism, entity-grounding & chunk-boundary benchmark."""

from __future__ import annotations

import asyncio
import json
import sys
import time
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

    trials_per_issuer: int
    l1_determinism_rate: float
    entity_hallucination_rate: float
    chunk_boundary_integrity: float
    p50_ms: float
    p95_ms: float
    details: list[dict[str, Any]]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


async def run_consistency_benchmark(trials: int = 5) -> ConsistencyReport:
    """Run N=5 trials on NVDA and TSM (2026-06-01) and check v3 chunk boundaries."""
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
    total_claims = 0
    hallucinated_claims = 0
    details: list[dict[str, Any]] = []

    try:
        store = PostgresResearchStore(pool)
        orch = CopilotOrchestrator(settings=settings, store=store)
        query = "What were the key supply-chain and geopolitical risks?"
        for ticker in ("NVDA", "TSM"):
            baseline_answer: str | None = None
            for t_idx in range(trials):
                t0 = time.perf_counter()
                ans = await orch.answer_query(
                    query=query, ticker=ticker, as_of_date="2026-06-01"
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(elapsed)
                if t_idx == 0:
                    baseline_answer = ans.answer
                else:
                    l1_expected += 1
                    if ans.cache_tier == "L1_HIT" and ans.answer == baseline_answer:
                        l1_hits += 1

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
                        "verifier_status": ans.verifier_status,
                        "claims": len(ans.claims),
                    }
                )
    finally:
        await pool.close()

    sorted_lat = sorted(latencies)
    return ConsistencyReport(
        trials_per_issuer=trials,
        l1_determinism_rate=round(l1_hits / l1_expected, 4) if l1_expected else 1.0,
        entity_hallucination_rate=(
            round(hallucinated_claims / total_claims, 4) if total_claims else 0.0
        ),
        chunk_boundary_integrity=chunk_integrity,
        p50_ms=_percentile(sorted_lat, 50),
        p95_ms=_percentile(sorted_lat, 95),
        details=details,
    )


def main() -> None:
    report = asyncio.run(run_consistency_benchmark(trials=5))
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    if report.entity_hallucination_rate > 0.0 or report.l1_determinism_rate < 1.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
