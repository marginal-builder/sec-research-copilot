"""Property-based tests (Hypothesis) for PIT, text cleaning, and query normalization."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sec_research_copilot.contracts.config import redact_sensitive_text
from sec_research_copilot.contracts.models import normalize_as_of_cutoff
from sec_research_copilot.rag.calculator import (
    DeterministicCalculator,
    format_xbrl_period_label,
    parse_optional_date,
)
from sec_research_copilot.serving.orchestrator import (
    InvalidQueryError,
    build_exact_cache_hash,
    normalize_query_text,
    validate_query_inputs,
)
from sec_research_copilot.transform.chunker import chunk_section_markdown
from sec_research_copilot.transform.pit import resolve_pit_fundamentals
from sec_research_copilot.transform.text_utils import (
    estimate_tokens,
    strip_layout_table_pipes,
    truncate_at_word_boundary,
)
from sec_research_copilot.transform.xbrl import SilverXbrlFact

_OFFSETS = st.sampled_from(
    [UTC, timezone(timedelta(hours=-5)), timezone(timedelta(hours=5, minutes=30))]
)
_DATES = st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31))
_DATETIMES = st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2030, 12, 31))


@given(d=_DATES)
def test_normalize_as_of_cutoff_date_eod_and_iso_equivalence(d: date) -> None:
    from_date = normalize_as_of_cutoff(d)
    from_str = normalize_as_of_cutoff(d.isoformat())
    assert from_date is not None
    assert from_date == from_str
    assert from_date.tzinfo == UTC
    assert (from_date.hour, from_date.minute, from_date.second) == (23, 59, 59)
    assert normalize_as_of_cutoff(from_date) == from_date


@given(dt=_DATETIMES, tz=st.one_of(st.none(), _OFFSETS))
def test_normalize_as_of_cutoff_datetime_idempotent_and_utc(
    dt: datetime, tz: timezone | None
) -> None:
    aware_or_naive = dt.replace(tzinfo=tz) if tz is not None else dt
    norm1 = normalize_as_of_cutoff(aware_or_naive)
    assert norm1 is not None
    assert norm1.tzinfo == UTC
    assert normalize_as_of_cutoff(norm1) == norm1
    assert normalize_as_of_cutoff(norm1.isoformat()) == norm1


@given(
    month=st.integers(min_value=13, max_value=99),
    day=st.integers(min_value=32, max_value=99),
)
def test_validate_query_inputs_rejects_invalid_calendar_dates_with_domain_error(
    month: int, day: int
) -> None:
    bad_date = f"2025-{month:02d}-{day:02d}"
    with pytest.raises(InvalidQueryError):
        validate_query_inputs("What was NVDA revenue?", bad_date)


@st.composite
def _silver_fact_strategy(draw: st.DrawFn) -> SilverXbrlFact:
    filed_dt = draw(
        st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2026, 12, 31))
    ).replace(tzinfo=UTC)
    period_end = draw(st.dates(min_value=date(2020, 1, 1), max_value=date(2026, 12, 31)))
    has_start = draw(st.booleans())
    period_start = period_end - timedelta(days=90) if has_start else None
    acc_seq = draw(st.integers(min_value=1, max_value=999999))
    return SilverXbrlFact(
        cik=draw(st.sampled_from(["0001045810", "0001046179"])),
        accession_number=f"0001045810-25-{acc_seq:06d}",
        form_type=draw(st.sampled_from(["10-K", "10-Q", "20-F"])),
        filed_at_utc=filed_dt,
        canonical_kpi=draw(st.sampled_from(["revenue", "gross_profit", "operating_income"])),
        source_concept="Revenues",
        taxonomy="us-gaap",
        period_start_date=period_start,
        period_end_date=period_end,
        native_value=draw(st.floats(min_value=-1e12, max_value=1e12, allow_nan=False)),
        native_currency="USD",
    )


@given(
    facts=st.lists(_silver_fact_strategy(), min_size=0, max_size=25),
    cutoff_dt=st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2026, 12, 31)),
    data=st.data(),
)
def test_resolve_pit_fundamentals_invariants(
    facts: list[SilverXbrlFact],
    cutoff_dt: datetime,
    data: st.DataObject,
) -> None:
    cutoff = cutoff_dt.replace(tzinfo=UTC)
    resolved = resolve_pit_fundamentals(facts, as_of_cutoff=cutoff)

    # 1. No look-ahead leakage
    assert all(r.filed_at_utc <= cutoff for r in resolved)

    # 2. Partition uniqueness
    keys = [(r.cik, r.canonical_kpi, r.period_start_date, r.period_end_date) for r in resolved]
    assert len(keys) == len(set(keys))

    # 3. Order-invariance (permutation commutativity)
    shuffled = data.draw(st.permutations(facts))
    assert resolve_pit_fundamentals(list(shuffled), as_of_cutoff=cutoff) == resolved


@given(
    facts=st.lists(_silver_fact_strategy(), min_size=0, max_size=15),
    cutoff_dt=st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2025, 12, 31)),
    future_fact=_silver_fact_strategy(),
)
def test_resolve_pit_fundamentals_ignores_post_cutoff_facts(
    facts: list[SilverXbrlFact],
    cutoff_dt: datetime,
    future_fact: SilverXbrlFact,
) -> None:
    cutoff = cutoff_dt.replace(tzinfo=UTC)
    strictly_future = future_fact.model_copy(update={"filed_at_utc": cutoff + timedelta(seconds=1)})
    base = resolve_pit_fundamentals(facts, as_of_cutoff=cutoff)
    with_future = resolve_pit_fundamentals([*facts, strictly_future], as_of_cutoff=cutoff)
    assert with_future == base


@given(text=st.text(max_size=300))
def test_strip_layout_table_pipes_idempotent(text: str) -> None:
    once = strip_layout_table_pipes(text)
    twice = strip_layout_table_pipes(once)
    assert twice == once
    assert "\n\n\n" not in once
    assert "||" not in once


@given(text=st.text(max_size=300), max_chars=st.integers(min_value=10, max_value=200))
def test_truncate_at_word_boundary_bounds(text: str, max_chars: int) -> None:
    out = truncate_at_word_boundary(text, max_chars=max_chars)
    assert len(out) <= max_chars + 3
    if not out.endswith("..."):
        assert truncate_at_word_boundary(out, max_chars=max_chars) == out


@given(text=st.text(max_size=200))
def test_estimate_tokens_non_negative_and_zero_iff_blank(text: str) -> None:
    tokens = estimate_tokens(text)
    assert tokens >= 0
    assert (tokens == 0) == (len(text.split()) == 0)


@given(query=st.text(max_size=200))
def test_normalize_query_text_idempotent(query: str) -> None:
    norm = normalize_query_text(query)
    assert normalize_query_text(norm) == norm
    assert norm == norm.lower()
    assert "  " not in norm
    assert norm == norm.strip()


@given(q1=st.text(min_size=1, max_size=80), q2=st.text(min_size=1, max_size=80))
def test_exact_cache_hash_deterministic(q1: str, q2: str) -> None:
    cutoff = datetime(2026, 2, 20, 23, 59, 59, tzinfo=UTC)
    n1 = normalize_query_text(q1)
    n2 = normalize_query_text(q2)
    h1 = build_exact_cache_hash(cik="0001045810", as_of_cutoff=cutoff, normalized_query=n1)
    h1_again = build_exact_cache_hash(cik="0001045810", as_of_cutoff=cutoff, normalized_query=n1)
    h2 = build_exact_cache_hash(cik="0001045810", as_of_cutoff=cutoff, normalized_query=n2)
    assert h1 == h1_again
    assert len(h1) == 64
    if n1 != n2:
        assert h1 != h2


@given(d=_DATES)
def test_parse_optional_date_roundtrip(d: date) -> None:
    assert parse_optional_date(d) == d
    assert parse_optional_date(d.isoformat()) == d
    assert parse_optional_date(datetime(d.year, d.month, d.day, 12, 30, tzinfo=UTC)) == d


@given(start=_DATES, delta_days=st.integers(min_value=-400, max_value=450))
def test_format_xbrl_period_label_invariants(start: date, delta_days: int) -> None:
    end = start + timedelta(days=delta_days)
    label = format_xbrl_period_label(start, end)
    if delta_days <= 0:
        assert label == "Instant"
    elif 75 <= delta_days <= 105:
        assert label == "3M"
    elif 160 <= delta_days <= 200:
        assert label == "6M YTD"
    elif 250 <= delta_days <= 295:
        assert label == "9M YTD"
    elif 340 <= delta_days <= 385:
        assert label == "FY"
    else:
        assert label == f"{delta_days}D"


@given(
    a=st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
)
def test_deterministic_calculator_algebraic_identities(a: float, b: float) -> None:
    calc = DeterministicCalculator()
    assert calc.subtract(a, a) == 0.0
    assert calc.subtract(a, b) == -calc.subtract(b, a)
    if a != 0.0:
        assert calc.pct_change(a, a) == 0.0
        assert calc.margin_pct(a, a) == 100.0
        assert calc.margin_pct(0.0, a) == 0.0


@given(
    prefix=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=40),
    secret=st.text(
        alphabet=st.characters(
            min_codepoint=33, max_codepoint=126, blacklist_characters="=&,; \n\r"
        ),
        min_size=6,
        max_size=24,
    ),
    header=st.sampled_from(["x-tiingo-token", "authorization", "x-api-key"]),
)
def test_redact_sensitive_text_idempotent_and_strips_secret(
    prefix: str, secret: str, header: str
) -> None:
    raw = f"{prefix} {header}={secret} done"
    once = redact_sensitive_text(raw)
    twice = redact_sensitive_text(once)
    assert twice == once
    if secret not in prefix:
        assert secret not in once


@given(
    sentences=st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs"), max_codepoint=127),
            min_size=15,
            max_size=80,
        ).map(lambda s: s.strip().capitalize() + "."),
        min_size=1,
        max_size=12,
    ),
)
def test_chunk_section_markdown_structural_invariants(sentences: list[str]) -> None:
    content = " ".join(sentences)
    chunks = chunk_section_markdown(
        cik="1045810",
        accession_number="0001045810-26-000001",
        form_type="10-Q",
        filed_at_utc=datetime(2026, 8, 26, 20, 0, tzinfo=UTC),
        filing_date=date(2026, 8, 26),
        section_code="MDA",
        section_heading="Item 2 MD&A",
        content_md=content,
        ticker="NVDA",
    )
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.content_md.startswith("[NVDA | 10-Q | filed 2026-08-26 | MDA]")
        assert c.token_count == estimate_tokens(c.content_md)
        assert c.token_count > 0
