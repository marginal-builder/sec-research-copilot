-- Stage 6 (Systemic Reliability & Determinism):
-- L1 Exact Canonical Cache (ops_exact_cache) & L2 Query Embedding Cache (ops_query_embeddings).

CREATE TABLE IF NOT EXISTS ops_exact_cache (
    exact_hash TEXT PRIMARY KEY,
    cik TEXT NOT NULL,
    as_of_cutoff TIMESTAMPTZ NOT NULL,
    normalized_query TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    response_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ops_exact_cache_lookup
    ON ops_exact_cache (cik, as_of_cutoff, prompt_version, corpus_version);

CREATE TABLE IF NOT EXISTS ops_query_embeddings (
    query_hash TEXT NOT NULL,
    embed_model_version TEXT NOT NULL,
    normalized_query TEXT NOT NULL,
    embedding halfvec(768) NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (query_hash, embed_model_version)
);
