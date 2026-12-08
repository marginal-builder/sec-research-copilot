"""FRED H.10 FX ingestion, quote-orientation normalization, and holiday carry-forward."""

from __future__ import annotations

import csv
import io
from datetime import date

from pydantic import BaseModel

FRED_SERIES_CONFIG: dict[str, tuple[str, str, bool]] = {
    # series_id: (currency_pair, quote_convention, invert_to_usd_per_native)
    "DEXUSEU": ("EUR/USD", "USD_PER_EUR", False),
    "DEXTAUS": ("TWD/USD", "TWD_PER_USD", True),
}


class FxLagExceededError(ValueError):
    """Raised when FRED H.10 holiday/missing carry-forward exceeds max_fx_lag_days."""


class FxRateRow(BaseModel):
    """Normalized daily FX rate row matching ``silver_fx_rates``."""

    currency_pair: str
    rate_date: date
    raw_quote: float
    quote_convention: str
    usd_per_native_unit: float
    fx_source: str = "FRED_H10"
    is_carry_forward: bool = False


def fred_csv_url(series_id: str) -> str:
    """Return the no-key FRED direct CSV download URL for a series."""
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def parse_fred_h10_csv(
    csv_text: str,
    series_id: str,
    max_fx_lag_days: int = 15,
    enforce_lag_from: date = date(2015, 1, 1),
) -> list[FxRateRow]:
    """Parse FRED H.10 CSV, treating ``.`` sentinels as carry-forward from prior valid day."""
    if series_id not in FRED_SERIES_CONFIG:
        raise ValueError(f"Unsupported FRED series: {series_id}")
    currency_pair, convention, invert = FRED_SERIES_CONFIG[series_id]

    reader = csv.reader(io.StringIO(csv_text))
    header = next(reader, None)
    if header is None or len(header) < 2:
        return []

    rows: list[FxRateRow] = []
    last_valid_quote: float | None = None
    last_valid_date: date | None = None

    for raw_row in reader:
        if len(raw_row) < 2:
            continue
        date_str, val_str = raw_row[0].strip(), raw_row[1].strip()
        if not date_str:
            continue
        obs_date = date.fromisoformat(date_str)

        if val_str in ("", "."):
            if last_valid_quote is None or last_valid_date is None:
                continue
            lag_days = (obs_date - last_valid_date).days
            if obs_date >= enforce_lag_from and lag_days > max_fx_lag_days:
                raise FxLagExceededError(
                    f"{series_id} carry-forward lag {lag_days}d exceeds {max_fx_lag_days}d"
                )
            raw_quote = last_valid_quote
            is_cf = True
        else:
            raw_quote = float(val_str)
            if raw_quote <= 0:
                continue
            last_valid_quote = raw_quote
            last_valid_date = obs_date
            is_cf = False

        usd_per_native = (1.0 / raw_quote) if invert else raw_quote
        rows.append(
            FxRateRow(
                currency_pair=currency_pair,
                rate_date=obs_date,
                raw_quote=raw_quote,
                quote_convention=convention,
                usd_per_native_unit=usd_per_native,
                fx_source="FRED_H10",
                is_carry_forward=is_cf,
            )
        )
    return rows


def lookup_period_end_fx(
    rates: list[FxRateRow],
    native_currency: str,
    period_end_date: date,
) -> tuple[float, date, str] | None:
    """Find nearest prior business-day FX rate (``rate_date <= period_end_date``)."""
    if native_currency == "USD":
        return (1.0, period_end_date, "USD_IDENTITY")

    target_pair = f"{native_currency}/USD"
    candidates = [
        r for r in rates if r.currency_pair == target_pair and r.rate_date <= period_end_date
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda r: r.rate_date)
    return (best.usd_per_native_unit, best.rate_date, best.fx_source)
