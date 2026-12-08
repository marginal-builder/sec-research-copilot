# Separated Bronze Object Layout & Postgres Manifest

EDGAR `submissions.json` and `companyfacts.json` are per-CIK cumulative snapshots (with `filings.files` overflow pagination for long histories), whereas individual filings are keyed by `(cik, form_type, filing_year, accession_number)` and market/FX feeds are daily snapshots. Bronze object storage separates these into three path prefixes (`bronze/edgar/{submissions|companyfacts}/cik={cik}/sha256={hash}.json.gz`, `bronze/edgar/filings/cik={cik}/form={sanitized_form}/year={year}/{accession_number}/...`, and `bronze/market|fx/.../dt={ingest_date}/...`), sanitizing `/` in amendment form types (`10-K/A` → `10-K_A`) for Hive-style DuckDB globs, and tracks SHA-256 pointers in `ops_bronze_manifest` to avoid expensive S3 `LIST` scans.

## Considered Options

- **Uniform `cik/form_type/filing_year` partitioning**: Breaks on cumulative per-CIK JSON feeds and daily FX/price feeds, and un-sanitized `10-K/A` breaks Hive-style globbing.
- **S3 `LIST` prefix scans for deduplication**: Slow, costs extra object-store requests, and complicates idempotent replay.
