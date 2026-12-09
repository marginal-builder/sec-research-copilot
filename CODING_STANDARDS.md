# Coding Standards

1. **Storage seam**: All `psycopg` imports and SQL execution (`execute`) live exclusively inside `src/sec_research_copilot/storage/`. Serving, RAG, ingest, and eval modules depend on `storage/` interfaces or helpers, never raw SQL.
2. **No process-local production state**: Do not store production caches or telemetry in process-local memory only; persist operational state in Postgres via `storage/`.
3. **Single source of truth for issuers**: Resolve issuer metadata, CIKs, and aliases from `gold_company_dim` or `config/universe.yaml`—never add hardcoded ticker/alias dicts in Python.
4. **Loud live evals**: Live evaluation commands (`--live`) must verify required DB/API configuration and fail loudly if unconfigured or unreachable rather than silently falling back to offline mode.
5. **Domain language**: Use `GLOSSARY.md` terms (`Issuer`, `Filing`, `Acceptance Timestamp`, `As-Of Cutoff`, `Fundamental Fact`, `Risk Diff`, `Shock Event`) consistently in code, schemas, and docs.
