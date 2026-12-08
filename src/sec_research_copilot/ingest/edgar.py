"""SEC EDGAR client with Fair Access throttling, backoff, and overflow pagination."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import Any

import httpx


class EdgarCircuitBreakerError(RuntimeError):
    """Raised when consecutive 403/429 responses trip the EDGAR circuit breaker."""


class EdgarTokenBucketThrottler:
    """Rate limiter enforcing <=8 req/s with dynamic 5 req/s backoff on 403/429."""

    def __init__(self, max_rps: float = 8.0, backoff_rps: float = 5.0, max_blocks: int = 3) -> None:
        self._base_interval = 1.0 / max_rps
        self._backoff_interval = 1.0 / backoff_rps
        self._current_interval = self._base_interval
        self._last_request_at = 0.0
        self._consecutive_blocks = 0
        self._max_blocks = max_blocks
        self._lock = asyncio.Lock()

    @property
    def current_interval(self) -> float:
        return self._current_interval

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at
            if elapsed < self._current_interval:
                await asyncio.sleep(self._current_interval - elapsed)
            self._last_request_at = time.monotonic()

    def record_success(self) -> None:
        self._consecutive_blocks = 0
        self._current_interval = self._base_interval

    def record_block(self) -> None:
        self._consecutive_blocks += 1
        self._current_interval = self._backoff_interval
        if self._consecutive_blocks >= self._max_blocks:
            raise EdgarCircuitBreakerError(
                f"EDGAR circuit breaker tripped after {self._consecutive_blocks} blocks."
            )


def build_edgar_headers(user_agent: str) -> dict[str, str]:
    """Return SEC-compliant User-Agent and gzip Accept-Encoding headers."""
    return {
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
    }


def parse_acceptance_datetime_utc(raw_value: str) -> datetime:
    """Parse SEC ``acceptanceDateTime`` (ISO-8601) into UTC ``datetime``."""
    parsed = datetime.fromisoformat(raw_value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def merge_submissions_filings(submissions: dict[str, Any]) -> dict[str, tuple[str, datetime]]:
    """Build ``{accession_number: (form_type, acceptance_datetime_utc)}`` from submissions."""
    mapping: dict[str, tuple[str, datetime]] = {}
    recent = submissions.get("filings", {}).get("recent", {})
    _collect_filing_block(recent, mapping)
    for overflow_block in submissions.get("_overflow_blocks", []):
        _collect_filing_block(overflow_block, mapping)
    return mapping


def _collect_filing_block(
    block: dict[str, Any],
    out: dict[str, tuple[str, datetime]],
) -> None:
    accessions: list[str] = block.get("accessionNumber", [])
    forms: list[str] = block.get("form", [])
    accepted_list: list[str] = block.get("acceptanceDateTime", [])
    for acc, form, acc_dt in zip(accessions, forms, accepted_list, strict=False):
        if acc and acc_dt:
            out[acc] = (form, parse_acceptance_datetime_utc(acc_dt))


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    throttler: EdgarTokenBucketThrottler,
) -> dict[str, Any]:
    await throttler.acquire()
    resp = await client.get(url)
    if resp.status_code in (403, 429):
        throttler.record_block()
        resp.raise_for_status()
    resp.raise_for_status()
    throttler.record_success()
    result: dict[str, Any] = resp.json()
    return result


async def fetch_submissions_with_overflow(
    client: httpx.AsyncClient,
    cik: str,
    throttler: EdgarTokenBucketThrottler,
) -> dict[str, Any]:
    """Fetch ``CIK{cik:010d}.json`` and all ``filings.files`` overflow pages."""
    padded = cik.zfill(10)
    base_url = f"https://data.sec.gov/submissions/CIK{padded}.json"
    root = await _get_json(client, base_url, throttler)
    overflow_files = root.get("filings", {}).get("files", [])
    overflow_blocks: list[dict[str, Any]] = []
    for file_meta in overflow_files:
        name = file_meta.get("name")
        if name:
            overflow_url = f"https://data.sec.gov/submissions/{name}"
            overflow_blocks.append(await _get_json(client, overflow_url, throttler))
    root["_overflow_blocks"] = overflow_blocks
    return root


async def fetch_companyfacts(
    client: httpx.AsyncClient,
    cik: str,
    throttler: EdgarTokenBucketThrottler,
) -> dict[str, Any]:
    """Fetch ``api/xbrl/companyfacts/CIK{cik:010d}.json``."""
    padded = cik.zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{padded}.json"
    return await _get_json(client, url, throttler)
