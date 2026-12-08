"""Live connectivity and quota probe CLI for Milestone 4 Gates 1-4."""

from __future__ import annotations

import argparse
import asyncio

import httpx
import psycopg

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.ingest.bronze import create_s3_client
from sec_research_copilot.ingest.edgar import build_edgar_headers
from sec_research_copilot.ingest.fx import fred_csv_url


async def probe_gates(settings: Settings, user_agent: str) -> dict[str, str]:
    """Probe live external endpoints and DB DSNs, returning status per gate."""
    results: dict[str, str] = {}

    async with httpx.AsyncClient(timeout=10.0) as client:
        # 1. SEC EDGAR
        try:
            r = await client.get(
                "https://data.sec.gov/submissions/CIK0001045810.json",
                headers=build_edgar_headers(user_agent),
            )
            results["edgar"] = (
                f"OK ({r.status_code})" if r.status_code == 200 else f"FAIL ({r.status_code})"
            )
        except httpx.HTTPError as exc:
            results["edgar"] = f"FAIL ({exc})"

        # 2. FRED H.10 (DEXUSEU + DEXTAUS)
        for series in ("DEXUSEU", "DEXTAUS"):
            try:
                r = await client.get(fred_csv_url(series))
                results[f"fred_{series.lower()}"] = f"OK ({r.status_code})"
            except httpx.HTTPError as exc:
                results[f"fred_{series.lower()}"] = f"FAIL ({exc})"

        # 3. Tiingo
        if settings.tiingo_api_key:
            try:
                r = await client.get(
                    "https://api.tiingo.com/tiingo/daily/NVDA/prices",
                    headers={"Authorization": f"Token {settings.tiingo_api_key}"},
                )
                results["tiingo"] = f"OK ({r.status_code})"
            except httpx.HTTPError as exc:
                results["tiingo"] = f"FAIL ({exc})"
        else:
            results["tiingo"] = "SKIP (TIINGO_API_KEY unset)"

        # 4. Gemini
        if settings.gemini_api_key:
            try:
                r = await client.get(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001",
                    params={"key": settings.gemini_api_key},
                )
                results["gemini"] = f"OK ({r.status_code})"
            except httpx.HTTPError as exc:
                results["gemini"] = f"FAIL ({exc})"
        else:
            results["gemini"] = "SKIP (GEMINI_API_KEY unset)"

        # 5. Groq Prompt Guard
        if settings.groq_api_key:
            try:
                r = await client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                )
                results["groq"] = f"OK ({r.status_code})"
            except httpx.HTTPError as exc:
                results["groq"] = f"FAIL ({exc})"
        else:
            results["groq"] = "SKIP (GROQ_API_KEY unset)"

        # 6. Cloudflare Workers AI
        if settings.cloudflare_account_id and settings.cloudflare_api_token:
            results["cloudflare_ai"] = "CONFIGURED"
        else:
            results["cloudflare_ai"] = "SKIP (CLOUDFLARE_* unset)"

    # 7. Neon Pooled + Direct DSNs
    for label, dsn in (
        ("neon_pooled", settings.database_url),
        ("neon_direct", settings.direct_database_url),
    ):
        if not dsn:
            results[label] = "SKIP (DSN unset)"
            continue
        try:
            with psycopg.connect(dsn, connect_timeout=10) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            results[label] = "OK"
        except psycopg.Error as exc:
            results[label] = f"FAIL ({exc})"

    # 8. Neon Object Storage (path-style SigV4)
    s3 = create_s3_client(settings)
    if s3 is None:
        results["neon_object_storage"] = "SKIP (AWS_ENDPOINT_URL_S3 / credentials unset)"
    else:
        try:
            s3.head_bucket(Bucket=settings.bronze_bucket)
            results["neon_object_storage"] = f"OK ({settings.bronze_bucket})"
        except Exception as exc:
            results["neon_object_storage"] = f"FAIL ({exc})"
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe live Milestone 4 external gates")
    parser.add_argument("--user-agent", default="SECEarningsCopilot dev@example.com")
    args = parser.parse_args()
    res = asyncio.run(probe_gates(Settings(), args.user_agent))
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
