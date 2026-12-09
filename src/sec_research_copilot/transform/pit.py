"""Point-in-time Gold fundamentals resolution and adjusted-return shock detection."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime, time

from pydantic import BaseModel

from sec_research_copilot.ingest.tiingo import TiingoPriceRow
from sec_research_copilot.transform.xbrl import SilverXbrlFact


class GoldFundamentalFact(BaseModel):
    """Point-in-time resolved Gold fundamental fact."""

    cik: str
    canonical_kpi: str
    period_start_date: date | None = None
    period_end_date: date
    accession_number: str
    form_type: str
    filed_at_utc: datetime
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    native_value: float
    native_currency: str
    fx_rate_date: date | None = None
    fx_source: str | None = None
    fx_conversion_method: str = "period_end_spot"
    usd_value: float | None = None


class GoldShockEvent(BaseModel):
    """Abnormal single-day adjusted close return shock event (``|r_t| >= threshold``)."""

    shock_id: str
    cik: str
    ticker: str
    trade_date: date
    adj_close: float
    daily_return_adj: float
    threshold_pct: float = 0.03
    event_ts_utc: datetime


def resolve_pit_fundamentals(
    silver_facts: list[SilverXbrlFact],
    *,
    as_of_cutoff: datetime | None = None,
) -> list[GoldFundamentalFact]:
    """Resolve point-in-time fundamentals without look-ahead leakage or 3M/YTD collisions.

    Partitions by ``(cik, canonical_kpi, period_start_date, period_end_date)`` and
    selects the latest accepted vintage ranked by ``(filed_at_utc DESC, accession_number DESC)``
    among rows with ``filed_at_utc <= as_of_cutoff``.
    """
    filtered = [
        f for f in silver_facts if as_of_cutoff is None or f.filed_at_utc <= as_of_cutoff
    ]

    best_by_partition: dict[tuple[str, str, date | None, date], SilverXbrlFact] = {}
    for fact in filtered:
        key = (fact.cik, fact.canonical_kpi, fact.period_start_date, fact.period_end_date)
        current = best_by_partition.get(key)
        if current is None or (
            fact.filed_at_utc,
            fact.accession_number,
            fact.form_type,
            fact.source_concept,
            fact.native_value,
        ) > (
            current.filed_at_utc,
            current.accession_number,
            current.form_type,
            current.source_concept,
            current.native_value,
        ):
            best_by_partition[key] = fact

    resolved = [
        GoldFundamentalFact(
            cik=f.cik,
            canonical_kpi=f.canonical_kpi,
            period_start_date=f.period_start_date,
            period_end_date=f.period_end_date,
            accession_number=f.accession_number,
            form_type=f.form_type,
            filed_at_utc=f.filed_at_utc,
            fiscal_year=f.fiscal_year,
            fiscal_period=f.fiscal_period,
            native_value=f.native_value,
            native_currency=f.native_currency,
            fx_rate_date=f.fx_rate_date,
            fx_source=f.fx_source,
            fx_conversion_method=f.fx_conversion_method,
            usd_value=f.usd_value,
        )
        for f in best_by_partition.values()
    ]
    return sorted(
        resolved,
        key=lambda r: (
            r.cik,
            r.canonical_kpi,
            r.period_end_date,
            r.period_start_date or date.min,
        ),
    )


def compute_adjusted_shocks(
    prices: list[TiingoPriceRow],
    *,
    threshold_pct: float = 0.03,
) -> list[GoldShockEvent]:
    """Compute daily returns strictly from ``adj_close`` and emit ``|r_t| >= threshold_pct``."""
    by_series: dict[tuple[str, str], list[TiingoPriceRow]] = {}
    for row in prices:
        by_series.setdefault((row.cik, row.ticker), []).append(row)

    shocks: list[GoldShockEvent] = []
    for (cik, ticker), series in by_series.items():
        ordered = sorted(series, key=lambda r: r.trade_date)
        for idx in range(1, len(ordered)):
            prev_adj = ordered[idx - 1].adj_close
            curr = ordered[idx]
            if prev_adj <= 0:
                continue
            r_t = (curr.adj_close / prev_adj) - 1.0
            if abs(r_t) >= threshold_pct:
                shock_id = hashlib.sha256(
                    f"{cik}:{ticker}:{curr.trade_date.isoformat()}".encode()
                ).hexdigest()[:24]
                shocks.append(
                    GoldShockEvent(
                        shock_id=shock_id,
                        cik=cik,
                        ticker=ticker,
                        trade_date=curr.trade_date,
                        adj_close=curr.adj_close,
                        daily_return_adj=round(r_t, 8),
                        threshold_pct=threshold_pct,
                        event_ts_utc=datetime.combine(
                            curr.trade_date, time(21, 0, 0), tzinfo=UTC
                        ),
                    )
                )
    return shocks
