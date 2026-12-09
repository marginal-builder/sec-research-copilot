"""Deterministic Python financial calculator registering outputs for grounding."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from sec_research_copilot.contracts.models import CitationRef, ClaimWithCitation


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


def _format_currency_human(value: float, currency: str) -> str:
    """Format large currency amounts cleanly (e.g. ``$81.62B (81,615,000,000 USD)``)."""
    sym = "$" if currency == "USD" else ""
    abs_v = abs(value)
    if abs_v >= 1e9:
        short = f"{sym}{value / 1e9:.2f}B"
    elif abs_v >= 1e6:
        short = f"{sym}{value / 1e6:.2f}M"
    else:
        short = f"{sym}{value:,.0f}"
    return f"{short} ({value:,.0f} {currency})"


def _format_kpi_amount(row: dict[str, Any]) -> str:
    """Format native currency amount plus FRED H.10 USD equivalent for foreign issuers."""
    ccy = str(row.get("native_currency", "USD"))
    native_str = _format_currency_human(float(row["native_value"]), ccy)
    if ccy != "USD" and row.get("usd_value") is not None:
        usd_str = _format_currency_human(float(row["usd_value"]), "USD")
        fx_date = row.get("fx_rate_date") or row.get("period_end_date")
        fx_suffix = f" @ {fx_date} spot" if fx_date else ""
        return f"{native_str} [USD eq: {usd_str}{fx_suffix}]"
    return native_str


def _parse_filing_date(row: dict[str, Any]) -> date:
    raw = row.get("filed_at_utc") or row.get("period_end_date")
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str) and len(raw) >= 10:
        return date.fromisoformat(raw[:10])
    return date.today()


def filter_fundamentals_for_period(
    fundamentals: list[dict[str, Any]],
    requested_fiscal_period: str | None,
) -> list[dict[str, Any]]:
    """Filter ``gold_fundamentals`` rows to an explicit historical period if requested."""
    if not fundamentals or not requested_fiscal_period:
        return fundamentals

    period_part, _, dur_part = requested_fiscal_period.partition(":")
    m_q = re.match(r"^(Q[1-4])_FY(\d{4})$", period_part)
    m_fy = re.match(r"^FY(\d{4})$", period_part)

    candidates = fundamentals
    if m_q:
        target_fp, target_fy = m_q.group(1), int(m_q.group(2))
        matched = [
            r
            for r in fundamentals
            if str(r.get("fiscal_period", "")).upper() == target_fp
            and int(r.get("fiscal_year") or 0) == target_fy
        ]
        if matched:
            candidates = matched
            if not dur_part:
                standalone = [
                    r
                    for r in candidates
                    if format_xbrl_period_label(
                        r.get("period_start_date"), r.get("period_end_date")
                    )
                    == "3M"
                ]
                if standalone:
                    candidates = standalone
    elif m_fy:
        target_fy = int(m_fy.group(1))
        matched = [
            r
            for r in fundamentals
            if str(r.get("fiscal_period", "")).upper() == "FY"
            and int(r.get("fiscal_year") or 0) == target_fy
        ]
        if matched:
            candidates = matched

    if dur_part:
        dur_matched = [
            r
            for r in candidates
            if format_xbrl_period_label(
                r.get("period_start_date"), r.get("period_end_date")
            ).startswith(dur_part)
        ]
        if dur_matched:
            candidates = dur_matched

    return candidates


def compute_kpi_summary(
    fundamentals: list[dict[str, Any]],
    calc: DeterministicCalculator,
    *,
    requested_fiscal_period: str | None = None,
) -> tuple[str, list[dict[str, Any]], list[ClaimWithCitation]]:
    """Compute PIT KPI summary, derived margins, and XBRL CitationRefs."""
    if not fundamentals:
        return "", [], []

    pool = filter_fundamentals_for_period(fundamentals, requested_fiscal_period)
    latest_by_kpi: dict[str, dict[str, Any]] = {}
    for row in pool:
        kpi = str(row.get("canonical_kpi", ""))
        if not kpi:
            continue
        prev = latest_by_kpi.get(kpi)
        if prev is None or (
            str(row.get("period_end_date", "")),
            str(row.get("filed_at_utc", "")),
            str(row.get("period_start_date", "")),
        ) > (
            str(prev.get("period_end_date", "")),
            str(prev.get("filed_at_utc", "")),
            str(prev.get("period_start_date", "")),
        ):
            latest_by_kpi[kpi] = row

    notes: list[str] = []
    xbrl_claims: list[ClaimWithCitation] = []
    rev_row = latest_by_kpi.get("revenue")

    def _find_matching_period_row(
        kpi_name: str, target_row: dict[str, Any]
    ) -> dict[str, Any] | None:
        matches = [
            r
            for r in pool
            if str(r.get("canonical_kpi", "")) == kpi_name
            and r.get("native_value") is not None
            and periods_match(r, target_row)
        ]
        if not matches:
            return None
        return max(matches, key=lambda r: str(r.get("filed_at_utc", "")))

    def add_xbrl_claim(kpi_name: str, row: dict[str, Any], statement: str) -> None:
        accn = str(row.get("accession_number", "unknown"))
        p_start = parse_optional_date(row.get("period_start_date"))
        p_end = parse_optional_date(row.get("period_end_date"))
        p_label = format_xbrl_period_label(p_start, p_end)
        p_phrase = format_xbrl_period_phrase(p_start, p_end)
        val_str = (
            _format_kpi_amount(row)
            if row.get("native_value") is not None
            else str(row.get("native_value"))
        )
        xbrl_claims.append(
            ClaimWithCitation(
                theme="Financial Performance (XBRL)",
                materiality="HIGH",
                novelty="UNSPECIFIED",
                statement=statement,
                citations=[
                    CitationRef(
                        chunk_id=f"{accn}#XBRL#{kpi_name}",
                        accession_number=accn,
                        filing_date=_parse_filing_date(row),
                        form_type=str(row.get("form_type", "XBRL")),
                        section_code="XBRL",
                        period_start_date=p_start,
                        period_end_date=p_end,
                        period_label=p_label,
                        quote_span=f"{kpi_name} ({p_phrase}): {val_str}",
                    )
                ],
            )
        )

    for row in latest_by_kpi.values():
        row["period_label"] = format_xbrl_period_label(
            row.get("period_start_date"), row.get("period_end_date")
        )

    if rev_row is not None and rev_row.get("native_value") is not None:
        rev_val = float(rev_row["native_value"])
        calc.grounded_values.append(rev_val)
        if rev_row.get("usd_value") is not None:
            calc.grounded_values.append(float(rev_row["usd_value"]))
        rev_phrase = format_xbrl_period_phrase(
            rev_row.get("period_start_date"), rev_row.get("period_end_date")
        )
        stmt = (
            f"Revenue ({rev_phrase}, accn {rev_row.get('accession_number')}): "
            f"{_format_kpi_amount(rev_row)}"
        )
        notes.append(stmt)
        add_xbrl_claim("revenue", rev_row, stmt)

        gp_row = _find_matching_period_row("gross_profit", rev_row)
        if gp_row is not None and rev_val != 0:
            gp_val = float(gp_row["native_value"])
            calc.grounded_values.append(gp_val)
            gm = calc.margin_pct(gp_val, rev_val)
            gp_phrase = format_xbrl_period_phrase(
                gp_row.get("period_start_date"), gp_row.get("period_end_date")
            )
            gp_stmt = (
                f"Gross profit ({gp_phrase}, accn {gp_row.get('accession_number')}): "
                f"{_format_kpi_amount(gp_row)}; computed gross_margin: {gm:.2f}%"
            )
            notes.append(gp_stmt)
            add_xbrl_claim("gross_profit", gp_row, gp_stmt)

        oi_row = _find_matching_period_row("operating_income", rev_row)
        if oi_row is not None and rev_val != 0:
            oi_val = float(oi_row["native_value"])
            calc.grounded_values.append(oi_val)
            om = calc.margin_pct(oi_val, rev_val)
            oi_phrase = format_xbrl_period_phrase(
                oi_row.get("period_start_date"), oi_row.get("period_end_date")
            )
            oi_stmt = (
                f"Operating income ({oi_phrase}, accn {oi_row.get('accession_number')}): "
                f"{_format_kpi_amount(oi_row)}; computed operating_margin: {om:.2f}%"
            )
            notes.append(oi_stmt)
            add_xbrl_claim("operating_income", oi_row, oi_stmt)

    return " | ".join(notes), list(latest_by_kpi.values()), xbrl_claims
