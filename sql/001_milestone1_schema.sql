-- Milestone 1: Neon Serverless Postgres Schema (Idempotent DDL)
-- Executed strictly via the direct/unpooled Neon DSN.

CREATE TABLE IF NOT EXISTS ops_bronze_manifest (
    object_key TEXT PRIMARY KEY,
    feed_type TEXT NOT NULL,
    cik CHAR(10),
    sha256 CHAR(64) NOT NULL,
    byte_size BIGINT NOT NULL,
    fetched_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_ops_bronze_manifest_feed_cik
    ON ops_bronze_manifest (feed_type, cik, fetched_at_utc DESC);

CREATE TABLE IF NOT EXISTS gold_company_dim (
    company_dim_id BIGSERIAL PRIMARY KEY,
    cik CHAR(10) NOT NULL,
    ticker TEXT NOT NULL,
    security_type TEXT NOT NULL,
    legal_name TEXT NOT NULL,
    supply_chain_layer TEXT NOT NULL,
    xbrl_taxonomy TEXT NOT NULL,
    native_currency TEXT NOT NULL,
    effective_from DATE NOT NULL,
    effective_to DATE,
    UNIQUE (cik, ticker, effective_from)
);

CREATE INDEX IF NOT EXISTS idx_gold_company_dim_ticker_window
    ON gold_company_dim (ticker, effective_from, effective_to);

CREATE TABLE IF NOT EXISTS silver_fx_rates (
    currency_pair TEXT NOT NULL,
    rate_date DATE NOT NULL,
    raw_quote NUMERIC(18, 8) NOT NULL,
    quote_convention TEXT NOT NULL,
    usd_per_native_unit NUMERIC(18, 10) NOT NULL,
    fx_source TEXT NOT NULL,
    is_carry_forward BOOLEAN NOT NULL DEFAULT FALSE,
    fetched_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (currency_pair, rate_date)
);

CREATE TABLE IF NOT EXISTS silver_xbrl_facts (
    cik CHAR(10) NOT NULL,
    accession_number TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filed_at_utc TIMESTAMPTZ NOT NULL,
    canonical_kpi TEXT NOT NULL,
    source_concept TEXT NOT NULL,
    taxonomy TEXT NOT NULL,
    period_start_date DATE,
    period_end_date DATE NOT NULL,
    fiscal_year INTEGER,
    fiscal_period TEXT,
    frame TEXT,
    native_value NUMERIC(24, 4) NOT NULL,
    native_currency TEXT NOT NULL,
    fx_rate_date DATE,
    fx_source TEXT,
    fx_conversion_method TEXT NOT NULL DEFAULT 'period_end_spot',
    usd_value NUMERIC(24, 4),
    UNIQUE NULLS NOT DISTINCT (cik, accession_number, canonical_kpi, period_start_date, period_end_date)
);

CREATE INDEX IF NOT EXISTS idx_silver_xbrl_facts_pit
    ON silver_xbrl_facts (cik, canonical_kpi, period_start_date, period_end_date, filed_at_utc DESC, accession_number DESC);

CREATE TABLE IF NOT EXISTS silver_daily_prices (
    cik CHAR(10) NOT NULL,
    ticker TEXT NOT NULL,
    trade_date DATE NOT NULL,
    close NUMERIC(18, 6) NOT NULL,
    adj_close NUMERIC(18, 6) NOT NULL,
    volume BIGINT NOT NULL,
    daily_return_adj NUMERIC(12, 8),
    PRIMARY KEY (cik, ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS gold_fundamentals_pit (
    cik CHAR(10) NOT NULL,
    canonical_kpi TEXT NOT NULL,
    period_start_date DATE,
    period_end_date DATE NOT NULL,
    accession_number TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filed_at_utc TIMESTAMPTZ NOT NULL,
    fiscal_year INTEGER,
    fiscal_period TEXT,
    native_value NUMERIC(24, 4) NOT NULL,
    native_currency TEXT NOT NULL,
    fx_rate_date DATE,
    fx_source TEXT,
    fx_conversion_method TEXT NOT NULL DEFAULT 'period_end_spot',
    usd_value NUMERIC(24, 4),
    UNIQUE NULLS NOT DISTINCT (cik, canonical_kpi, period_start_date, period_end_date, accession_number)
);

CREATE INDEX IF NOT EXISTS idx_gold_fundamentals_pit_lookup
    ON gold_fundamentals_pit (cik, filed_at_utc DESC, period_end_date DESC);

CREATE TABLE IF NOT EXISTS gold_shock_events (
    shock_id TEXT PRIMARY KEY,
    cik CHAR(10) NOT NULL,
    ticker TEXT NOT NULL,
    trade_date DATE NOT NULL,
    adj_close NUMERIC(18, 6) NOT NULL,
    daily_return_adj NUMERIC(12, 8) NOT NULL,
    threshold_pct NUMERIC(8, 4) NOT NULL DEFAULT 0.03,
    event_ts_utc TIMESTAMPTZ NOT NULL,
    UNIQUE (cik, ticker, trade_date)
);

CREATE INDEX IF NOT EXISTS idx_gold_shock_events_cik_date
    ON gold_shock_events (cik, trade_date DESC);
