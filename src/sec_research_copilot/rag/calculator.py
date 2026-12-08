"""Deterministic Python financial calculator registering outputs for grounding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


def parse_optional_date(raw: Any) -> date | None:
    """Parse a date, datetime, or ISO date string into ``date | None``."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if len(stripped) >= 10:
            try:
                return date.fromisoformat(stripped[:10])
            except ValueError:
                return None
    return None


def format_xbrl_period_label(
    period_start: date | str | None,
    period_end: date | str | None,
) -> str:
    """Derive ``3M``, ``6M YTD``, ``9M YTD``, ``FY``, or ``Instant`` from period dates."""
    start_d = parse_optional_date(period_start)
    end_d = parse_optional_date(period_end)
    if start_d is None or end_d is None or start_d >= end_d:
        return "Instant"
    days = (end_d - start_d).days
    if 75 <= days <= 105:
        return "3M"
    if 160 <= days <= 200:
        return "6M YTD"
    if 250 <= days <= 295:
        return "9M YTD"
    if 340 <= days <= 385:
        return "FY"
    return f"{days}D"


def format_xbrl_period_phrase(
    period_start: date | str | None,
    period_end: date | str | None,
) -> str:
    """Format a human-readable XBRL period phrase (e.g. ``9M YTD ended 2025-10-26``)."""
    label = format_xbrl_period_label(period_start, period_end)
    end_d = parse_optional_date(period_end)
    end_str = end_d.isoformat() if end_d is not None else str(period_end or "unknown")
    if label == "Instant":
        return f"Instant {end_str}"
    return f"{label} ended {end_str}"


def periods_match(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
    """Return True only when two XBRL facts share identical ``(start, end)`` dates."""
    return (
        parse_optional_date(row_a.get("period_start_date"))
        == parse_optional_date(row_b.get("period_start_date"))
        and parse_optional_date(row_a.get("period_end_date"))
        == parse_optional_date(row_b.get("period_end_date"))
    )


@dataclass
class DeterministicCalculator:
    """Computes derived ratios/deltas in Python and tracks grounded outputs."""

    grounded_values: list[float] = field(default_factory=list)

    def pct_change(self, current: float, prior: float) -> float:
        """Compute percentage change ``((current - prior) / abs(prior)) * 100``."""
        if prior == 0.0:
            raise ValueError("Cannot compute percentage change with zero prior denominator.")
        val = round(((current - prior) / abs(prior)) * 100.0, 4)
        self.grounded_values.append(val)
        return val

    def margin_pct(self, numerator: float, revenue: float) -> float:
        """Compute margin percentage ``(numerator / revenue) * 100``."""
        if revenue == 0.0:
            raise ValueError("Cannot compute margin with zero revenue.")
        val = round((numerator / revenue) * 100.0, 4)
        self.grounded_values.append(val)
        return val

    def subtract(self, a: float, b: float) -> float:
        """Compute ``a - b`` (e.g. Free Cash Flow = OCF - CapEx)."""
        val = round(a - b, 4)
        self.grounded_values.append(val)
        return val
