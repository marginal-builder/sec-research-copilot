"""Tiingo EOD daily price ingestion (server-side shock calculation only)."""

from __future__ import annotations

from datetime import date

import httpx
from pydantic import BaseModel


class TiingoPriceRow(BaseModel):
    """Normalized EOD price row matching ``silver_daily_prices``."""

    cik: str
    ticker: str
    trade_date: date
    close: float
    adj_close: float
    volume: int


def parse_tiingo_eod_payload(
    cik: str,
    ticker: str,
    payload: list[dict[str, object]],
) -> list[TiingoPriceRow]:
    """Parse Tiingo ``/tiingo/daily/{ticker}/prices`` JSON payload."""
    rows: list[TiingoPriceRow] = []
    for item in payload:
        raw_date = str(item["date"])[:10]
        rows.append(
            TiingoPriceRow(
                cik=cik.zfill(10),
                ticker=ticker.upper(),
                trade_date=date.fromisoformat(raw_date),
                close=float(str(item["close"])),
                adj_close=float(str(item["adjClose"])),
                volume=int(float(str(item["volume"]))),
            )
        )
    return rows


async def fetch_tiingo_eod(
    client: httpx.AsyncClient,
    ticker: str,
    api_token: str,
    start_date: date | None = None,
) -> list[dict[str, object]]:
    """Fetch EOD prices from Tiingo using ``Authorization: Token ...`` header."""
    params: dict[str, str] = {}
    if start_date is not None:
        params["startDate"] = start_date.isoformat()
    resp = await client.get(
        f"https://api.tiingo.com/tiingo/daily/{ticker.upper()}/prices",
        headers={"Authorization": f"Token {api_token}", "Content-Type": "application/json"},
        params=params,
    )
    resp.raise_for_status()
    data: list[dict[str, object]] = resp.json()
    return data
