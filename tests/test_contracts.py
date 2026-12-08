"""Tests for domain contracts, universe loading, and PIT normalization."""

from datetime import UTC, datetime
from pathlib import Path

from sec_research_copilot.contracts.config import (
    SensitiveTokenFilter,
    redact_sensitive_headers,
    redact_sensitive_text,
)
from sec_research_copilot.contracts.models import (
    load_universe,
    normalize_as_of_cutoff,
    sanitize_form_for_path,
)


def test_load_universe_has_15_padded_ciks() -> None:
    issuers = load_universe(Path("config/universe.yaml"))
    assert len(issuers) == 15
    assert all(len(i.cik) == 10 and i.cik.isdigit() for i in issuers)
    by_ticker = {i.ticker: i for i in issuers}
    assert by_ticker["TSM"].xbrl_taxonomy == "ifrs-full"
    assert by_ticker["TSM"].native_currency == "TWD"
    assert by_ticker["ASML"].xbrl_taxonomy == "us-gaap"
    assert by_ticker["ASML"].native_currency == "EUR"


def test_normalize_as_of_cutoff_date_only_to_eod_utc() -> None:
    cutoff = normalize_as_of_cutoff("2026-02-20")
    assert cutoff == datetime(2026, 2, 20, 23, 59, 59, tzinfo=UTC)


def test_normalize_as_of_cutoff_preserves_explicit_utc_timestamp() -> None:
    cutoff = normalize_as_of_cutoff("2026-02-20T14:30:00Z")
    assert cutoff == datetime(2026, 2, 20, 14, 30, 0, tzinfo=UTC)


def test_sanitize_form_for_path() -> None:
    assert sanitize_form_for_path("10-K/A") == "10-K_A"
    assert sanitize_form_for_path("20-F") == "20-F"


def test_redact_sensitive_headers() -> None:
    redacted = redact_sensitive_headers(
        {"X-Tiingo-Token": "secret-token", "Accept": "application/json"}
    )
    assert redacted["X-Tiingo-Token"] == "[REDACTED]"
    assert redacted["Accept"] == "application/json"


def test_redact_sensitive_text_and_log_filter() -> None:
    import logging

    msg = "Request failed with X-Tiingo-Token=abc123xyz and Authorization: Bearer tok999"
    cleaned = redact_sensitive_text(msg)
    assert "abc123xyz" not in cleaned
    assert "X-Tiingo-Token=[REDACTED]" in cleaned

    filt = SensitiveTokenFilter()
    record = logging.LogRecord("test", logging.ERROR, "app.py", 1, msg, None, None)
    assert filt.filter(record) is True
    assert "abc123xyz" not in str(record.msg)
