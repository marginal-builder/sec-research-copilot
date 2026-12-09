"""Adversarial polarity, modality, and entity/number-swap baseline benchmark."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import (
    CitationAnswer,
    CitationRef,
    ClaimWithCitation,
)
from sec_research_copilot.rag.verifier import verify_citation_answer
from sec_research_copilot.storage import load_chunks_and_live_pass_controls


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def run_polarity_baseline(
    cases_path: Path = Path("evals/adversarial_polarity_cases.json"),
) -> dict[str, Any]:
    """Run unpatched ``verifier.py`` against 60 adversarial + control claims on Neon chunks."""
    settings = Settings()
    if not settings.direct_database_url:
        raise RuntimeError("DIRECT_DATABASE_URL must be configured.")

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    chunk_ids = sorted({c["chunk_id"] for c in cases})

    chunks_by_id, live_controls = load_chunks_and_live_pass_controls(
        settings.direct_database_url, chunk_ids
    )

    def _empty_adv() -> dict[str, int]:
        return {
            "total": 0,
            "caught": 0,
            "dev_total": 0,
            "dev_caught": 0,
            "holdout_total": 0,
            "holdout_caught": 0,
        }

    stats: dict[str, dict[str, int]] = {
        "polarity_flip": _empty_adv(),
        "modality_flip": _empty_adv(),
        "entity_number_swap": _empty_adv(),
        "faithful_control": {"total": 0, "false_rejects": 0},
        "live_trace_control": {"total": 0, "false_rejects": 0},
    }
    details: list[dict[str, Any]] = []

    for item in cases:
        cid = item["chunk_id"]
        chunk_text = chunks_by_id[cid]
        ans = CitationAnswer(
            answer=item["statement"],
            claims=[
                ClaimWithCitation(
                    statement=item["statement"],
                    citations=[
                        CitationRef(
                            chunk_id=cid,
                            accession_number=cid.split("#", 1)[0],
                            filing_date=date(2026, 1, 1),
                            quote_span=chunk_text[:200],
                        )
                    ],
                )
            ],
            abstained=False,
            route_taken="benchmark",
            verifier_passed=True,
        )
        res = verify_citation_answer(answer=ans, retrieved_chunks_by_id={cid: chunk_text})
        cls = item["class"]
        split = item["split"]
        if cls == "faithful_control":
            stats[cls]["total"] += 1
            if not res.passed:
                stats[cls]["false_rejects"] += 1
        else:
            stats[cls]["total"] += 1
            stats[cls][f"{split}_total"] += 1
            if not res.passed:
                stats[cls]["caught"] += 1
                stats[cls][f"{split}_caught"] += 1
        details.append(
            {
                "id": item["id"],
                "class": cls,
                "split": split,
                "passed_verifier": res.passed,
                "ungrounded_numbers": res.ungrounded_numbers,
                "ungrounded_entities": res.ungrounded_entities,
                "unentailed_prose_claims": res.unentailed_prose_claims,
            }
        )

    for lc in live_controls:
        pool = {c["chunk_id"]: c["full_text"] for c in lc["citations"]}
        ans = CitationAnswer(
            answer=lc["statement"],
            claims=[
                ClaimWithCitation(
                    statement=lc["statement"],
                    citations=[
                        CitationRef(
                            chunk_id=c["chunk_id"],
                            accession_number=c["accession_number"],
                            filing_date=date.fromisoformat(str(c["filing_date"])[:10]),
                            quote_span=c["quote_span"],
                        )
                        for c in lc["citations"]
                    ],
                )
            ],
            abstained=False,
            route_taken="benchmark",
            verifier_passed=True,
        )
        res = verify_citation_answer(answer=ans, retrieved_chunks_by_id=pool)
        stats["live_trace_control"]["total"] += 1
        if not res.passed:
            stats["live_trace_control"]["false_rejects"] += 1

    sha = _git_sha()
    report = {
        "git_sha": sha,
        "summary": stats,
        "details": details,
    }
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"polarity_baseline_{sha}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"artifact": str(out_path), **report}


def main() -> None:
    report = run_polarity_baseline()
    payload = {
        "git_sha": report["git_sha"],
        "artifact": report["artifact"],
        "summary": report["summary"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
