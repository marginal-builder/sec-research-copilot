-- Milestone 2: Unstructured RAG Plane, Risk Diffs, Semantic Cache & Traces
-- Executed strictly via the direct/unpooled Neon DSN.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS gold_filing_chunks (
    chunk_id TEXT PRIMARY KEY,
    cik CHAR(10) NOT NULL,
    accession_number TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filed_at_utc TIMESTAMPTZ NOT NULL,
    filing_date DATE NOT NULL,
    section_code TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content_md TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    embedding halfvec(768) NOT NULL,
    embedding_model_id TEXT NOT NULL,
    embedding_dims INTEGER NOT NULL DEFAULT 768,
    chunking_version TEXT NOT NULL,
    fts_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', content_md)) STORED
);

CREATE INDEX IF NOT EXISTS idx_gold_filing_chunks_hnsw
    ON gold_filing_chunks
    USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_gold_filing_chunks_fts
    ON gold_filing_chunks
    USING gin (fts_vector);

CREATE INDEX IF NOT EXISTS idx_gold_filing_chunks_pit
    ON gold_filing_chunks (cik, filed_at_utc DESC);

CREATE TABLE IF NOT EXISTS gold_risk_diffs (
    diff_id TEXT PRIMARY KEY,
    cik CHAR(10) NOT NULL,
    ticker TEXT NOT NULL,
    current_accession TEXT NOT NULL,
    prior_accession TEXT,
    form_type TEXT NOT NULL,
    filed_at_utc TIMESTAMPTZ NOT NULL,
    diff_mode TEXT NOT NULL,
    items_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    UNIQUE (cik, current_accession)
);

CREATE TABLE IF NOT EXISTS ops_semantic_cache (
    cache_id TEXT PRIMARY KEY,
    cik_or_watermark TEXT NOT NULL,
    as_of_cutoff TIMESTAMPTZ NOT NULL,
    prompt_version TEXT NOT NULL,
    access_mode TEXT NOT NULL,
    embedding_model_id TEXT NOT NULL,
    generator_model_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_embedding halfvec(768) NOT NULL,
    extracted_cik TEXT,
    extracted_fiscal_period TEXT,
    extracted_kpi TEXT,
    response_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ops_semantic_cache_partition
    ON ops_semantic_cache (
        cik_or_watermark,
        as_of_cutoff,
        prompt_version,
        access_mode,
        embedding_model_id,
        generator_model_id
    );

CREATE TABLE IF NOT EXISTS ops_query_traces (
    trace_id TEXT PRIMARY KEY,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    query_text TEXT NOT NULL,
    as_of_cutoff TIMESTAMPTZ,
    route_taken TEXT NOT NULL,
    reranker_skipped BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_guard_degraded BOOLEAN NOT NULL DEFAULT FALSE,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    abstained BOOLEAN NOT NULL DEFAULT FALSE,
    raw_claims_count INTEGER NOT NULL DEFAULT 0,
    verified_claims_count INTEGER NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ops_daily_flags (
    flag_date DATE PRIMARY KEY,
    flag_count INTEGER NOT NULL DEFAULT 0
);
