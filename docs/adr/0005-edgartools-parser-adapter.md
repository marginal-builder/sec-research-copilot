# Adopt `edgartools` Behind a `FilingParser` Adapter in the Ingestion Plane

## Context

Hand-rolling HTML-to-Markdown and section-boundary regexes in `transform/sections.py` does not scale cleanly across 15+ issuers and diverse SEC financial-printer HTML layouts (Unicode thin spaces, iXBRL hidden blocks, bullet-layout tables, and integrated foreign `20-F` headings). At the same time, installing a full EDGAR parsing stack (`edgartools`, `pandas`, `pyarrow`, `lxml`) inside the 512 MB Render serving image would bloat container RSS unnecessarily, and no open-source parser handles every foreign `20-F` layout without fallback.

## Decision

1. **Optional ingestion extra (`[project.optional-dependencies] ingest`)**: Pin `edgartools>=5.0,<7.0` under the `ingest` extra in `pyproject.toml`, installed in `.github/workflows/daily-ingest.yml` (`uv sync --no-dev --extra ingest`) and local backfill runs, while keeping `Dockerfile` lean (`--no-deps`, zero `edgartools` runtime footprint).
2. **`FilingParser` adapter + per-section fallback (`transform/sections.py`)**: Wrap `edgartools.documents.parse_html` inside `EdgarToolsFilingParser` implementing the `FilingParser` protocol, with per-section fallback to `FallbackHtmlFilingParser` whenever `edgartools` is absent or omits a canonical `RISK_FACTORS` / `MDA` section (e.g., integrated European `20-F` filings such as ASML). Stamp `parser_version` (`edgartools:<ver>` or `fallback_html:v2`) on extracted sections and chunks.
3. **Ingestion completeness gate (`ingest/run_pipeline.py`)**: Run `check_section_completeness` after parsing annual `10-K` / `20-F` filings to log ops warnings whenever `RISK_FACTORS` or `MDA` is missing or `< 3,000` characters.

## Considered Options

- **Continue expanding custom HTML regexes**: Brittle at scale; each new financial printer or foreign `20-F` layout introduces new edge cases.
- **Install `edgartools` as a core runtime dependency**: Bloats the 512 MB Render serving container with `pandas`/`pyarrow`/`lxml` even though serving only queries pre-indexed Postgres chunks.
- **Use `edgartools` without fallback or completeness checks**: Drops sections on non-standard integrated `20-F` filings and fails silently on unexpected printer layouts.
