-- Forward-only migration: persist parser_version on gold_filing_chunks.
ALTER TABLE gold_filing_chunks
    ADD COLUMN IF NOT EXISTS parser_version TEXT NOT NULL DEFAULT 'fallback_html:v2';
