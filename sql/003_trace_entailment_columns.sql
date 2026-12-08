-- Forward-only migration: add entailment telemetry columns to ops_query_traces.
ALTER TABLE ops_query_traces
    ADD COLUMN IF NOT EXISTS raw_claims_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS verified_claims_count INTEGER NOT NULL DEFAULT 0;
