"""Deterministic Milestone 1 fixture tests for Bronze, FX, XBRL, PIT, and shocks."""

from datetime import UTC, date, datetime
from pathlib import Path

from sec_research_copilot.contracts.models import load_universe, normalize_as_of_cutoff
from sec_research_copilot.ingest.bronze import BronzeStore, filing_key, fx_key, submissions_key
from sec_research_copilot.ingest.edgar import merge_submissions_filings
from sec_research_copilot.ingest.fx import parse_fred_h10_csv
from sec_research_copilot.ingest.tiingo import parse_tiingo_eod_payload
from sec_research_copilot.transform.migrations import load_migration_sql
from sec_research_copilot.transform.pit import compute_adjusted_shocks, resolve_pit_fundamentals
from sec_research_copilot.transform.xbrl import extract_silver_xbrl_facts, load_xbrl_crosswalk


def test_migrations_load_and_are_idempotent_ddl() -> None:
    migrations = load_migration_sql(Path("sql"))
    assert len(migrations) >= 1
    filename, sql = migrations[0]
    assert filename == "001_milestone1_schema.sql"
    for table in (
        "ops_bronze_manifest",
        "gold_company_dim",
        "silver_fx_rates",
        "silver_xbrl_facts",
        "silver_daily_prices",
        "gold_fundamentals_pit",
        "gold_shock_events",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql


def test_bronze_sanitization_and_sha256_dedup() -> None:
    key = filing_key("0001045810", "10-K/A", 2025, "0001045810-25-000011", "nvda.htm")
    assert "/form=10-K_A/" in key

    store = BronzeStore()
    sub_bytes = b'{"cik":"0001045810"}'
    assert store.put_if_changed(
        feed_type="edgar_submissions",
        cik="0001045810",
        object_key=submissions_key("0001045810", "abc"),
        raw_bytes=sub_bytes,
    )
    # Identical payload is deduplicated via SHA-256 manifest.
    assert not store.put_if_changed(
        feed_type="edgar_submissions",
        cik="0001045810",
        object_key=submissions_key("0001045810", "abc"),
        raw_bytes=sub_bytes,
    )
    assert len(store.manifest) == 1
    assert "bronze/fx/fred_h10/" in fx_key(date(2026, 2, 20), "DEXTAUS", "def")


def test_edgar_submissions_overflow_merge() -> None:
    payload = {
        "filings": {
            "recent": {
                "accessionNumber": ["0001-25-000001"],
                "form": ["10-K"],
                "acceptanceDateTime": ["2025-02-26T21:15:00.000Z"],
            }
        },
        "_overflow_blocks": [
            {
                "accessionNumber": ["0001-23-000001"],
                "form": ["10-K/A"],
                "acceptanceDateTime": ["2023-03-01T18:00:00.000Z"],
            }
        ],
    }
    acc_map = merge_submissions_filings(payload)
    assert "0001-25-000001" in acc_map
    assert acc_map["0001-23-000001"] == (
        "10-K/A",
        datetime(2023, 3, 1, 18, 0, 0, tzinfo=UTC),
    )


def test_fred_h10_fx_inversion_and_holiday_carry_forward() -> None:
    dexuseu_csv = "observation_date,DEXUSEU\n2025-12-30,1.0500\n2025-12-31,.\n"
    eur_rows = parse_fred_h10_csv(dexuseu_csv, "DEXUSEU")
    assert len(eur_rows) == 2
    assert eur_rows[1].usd_per_native_unit == 1.05
    assert eur_rows[1].is_carry_forward is True

    dextaus_csv = "observation_date,DEXTAUS\n2025-12-30,32.0\n2025-12-31,.\n"
    twd_rows = parse_fred_h10_csv(dextaus_csv, "DEXTAUS")
    assert twd_rows[0].quote_convention == "TWD_PER_USD"
    assert abs(twd_rows[0].usd_per_native_unit - (1.0 / 32.0)) < 1e-9
    assert twd_rows[1].is_carry_forward is True


def test_pit_restatements_3m_vs_ytd_and_foreign_fx() -> None:
    issuers = {i.ticker: i for i in load_universe(Path("config/universe.yaml"))}
    crosswalk = load_xbrl_crosswalk(Path("config/xbrl_crosswalk.yaml"))
    fx_rates = parse_fred_h10_csv(
        "observation_date,DEXTAUS\n2025-09-30,32.0\n", "DEXTAUS"
    ) + parse_fred_h10_csv("observation_date,DEXUSEU\n2025-12-31,1.10\n", "DEXUSEU")

    # TSMC (ifrs-full, TWD) with 3M vs 9M YTD sharing period_end_date + 10-K/20-F restatement.
    tsm_companyfacts = {
        "facts": {
            "ifrs-full": {
                "Revenue": {
                    "units": {
                        "TWD": [
                            # 3M Q3 original
                            {
                                "accn": "0001046179-25-000010",
                                "start": "2025-07-01",
                                "end": "2025-09-30",
                                "val": 640_000_000_000,
                                "fy": 2025,
                                "fp": "Q3",
                            },
                            # 3M Q3 restated later
                            {
                                "accn": "0001046179-26-000002",
                                "start": "2025-07-01",
                                "end": "2025-09-30",
                                "val": 656_000_000_000,
                                "fy": 2025,
                                "fp": "Q3",
                            },
                            # 9M YTD sharing same period_end_date (2025-09-30)
                            {
                                "accn": "0001046179-25-000010",
                                "start": "2025-01-01",
                                "end": "2025-09-30",
                                "val": 1_920_000_000_000,
                                "fy": 2025,
                                "fp": "Q3",
                            },
                        ]
                    }
                }
            }
        }
    }
    acc_map = {
        "0001046179-25-000010": ("6-K", datetime(2025, 10, 20, 12, 0, 0, tzinfo=UTC)),
        "0001046179-26-000002": ("20-F", datetime(2026, 2, 20, 14, 0, 0, tzinfo=UTC)),
    }

    silver = extract_silver_xbrl_facts(
        issuer=issuers["TSM"],
        companyfacts=tsm_companyfacts,
        acceptance_map=acc_map,
        crosswalk=crosswalk,
        fx_rates=fx_rates,
    )
    assert len(silver) == 3

    # Before restatement: returns original 640B TWD (= 20B USD at 32.0) AND 9M YTD 1920B TWD.
    pre_cutoff = normalize_as_of_cutoff("2025-12-31")
    gold_pre = resolve_pit_fundamentals(silver, as_of_cutoff=pre_cutoff)
    assert len(gold_pre) == 2
    by_start = {g.period_start_date: g for g in gold_pre}
    assert by_start[date(2025, 7, 1)].native_value == 640_000_000_000
    assert by_start[date(2025, 7, 1)].usd_value == 20_000_000_000.0
    assert by_start[date(2025, 1, 1)].native_value == 1_920_000_000_000

    # After restatement: 3M Q3 updates to 656B TWD without colliding with 9M YTD.
    post_cutoff = normalize_as_of_cutoff("2026-03-01")
    gold_post = resolve_pit_fundamentals(silver, as_of_cutoff=post_cutoff)
    by_start_post = {g.period_start_date: g for g in gold_post}
    assert by_start_post[date(2025, 7, 1)].native_value == 656_000_000_000
    assert by_start_post[date(2025, 7, 1)].accession_number == "0001046179-26-000002"
    assert by_start_post[date(2025, 1, 1)].native_value == 1_920_000_000_000


def test_adjusted_return_shocks_ignore_split_only_close_drop() -> None:
    payload = [
        # Day 1 -> Day 2: 10-for-1 split (raw close drops 90%, adjClose unchanged -> NO shock).
        {"date": "2024-06-07T00:00:00Z", "close": 1200.0, "adjClose": 120.0, "volume": 1000},
        {"date": "2024-06-10T00:00:00Z", "close": 120.0, "adjClose": 120.0, "volume": 10000},
        # Day 2 -> Day 3: +4.0% adjusted move -> shock emitted.
        {"date": "2024-06-11T00:00:00Z", "close": 124.8, "adjClose": 124.8, "volume": 12000},
    ]
    rows = parse_tiingo_eod_payload("0001045810", "NVDA", payload)
    shocks = compute_adjusted_shocks(rows, threshold_pct=0.03)
    assert len(shocks) == 1
    assert shocks[0].trade_date == date(2024, 6, 11)
    assert abs(shocks[0].daily_return_adj - 0.04) < 1e-6


def test_null_period_start_date_tag_priority_and_share_fx_skip() -> None:
    migrations = load_migration_sql(Path("sql"))
    _, sql = migrations[0]
    assert "UNIQUE NULLS NOT DISTINCT" in sql

    issuers = {i.ticker: i for i in load_universe(Path("config/universe.yaml"))}
    crosswalk = load_xbrl_crosswalk(Path("config/xbrl_crosswalk.yaml"))
    crosswalk["shares_outstanding"] = {
        "us-gaap": ["EntityCommonStockSharesOutstanding"],
        "ifrs-full": [],
    }

    companyfacts = {
        "facts": {
            "us-gaap": {
                # Lower-priority tag vs higher-priority tag for revenue
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "accn": "0001045810-25-000001",
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 999.0,
                            }
                        ]
                    }
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "accn": "0001045810-25-000001",
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 1000.0,
                            }
                        ]
                    }
                },
                # Instant balance-sheet / share-count fact with no start date
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "accn": "0001045810-25-000001",
                                "end": "2024-12-31",
                                "val": 24_500_000_000,
                            }
                        ]
                    }
                },
            }
        }
    }
    acc_map = {
        "0001045810-25-000001": ("10-K", datetime(2025, 2, 26, 21, 0, 0, tzinfo=UTC)),
    }
    silver = extract_silver_xbrl_facts(
        issuer=issuers["NVDA"],
        companyfacts=companyfacts,
        acceptance_map=acc_map,
        crosswalk=crosswalk,
        fx_rates=[],
    )
    by_kpi = {f.canonical_kpi: f for f in silver}
    assert by_kpi["revenue"].native_value == 1000.0
    assert by_kpi["revenue"].source_concept == "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert by_kpi["shares_outstanding"].period_start_date is None
    assert by_kpi["shares_outstanding"].fx_conversion_method == "not_applicable_shares"
    assert by_kpi["shares_outstanding"].usd_value is None

    gold = resolve_pit_fundamentals(silver)
    assert len(gold) == 2
