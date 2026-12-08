# Neon PgBouncer Async Pool & Dual-DSN Strategy

Neon's Free Tier auto-suspends compute after 300 seconds of inactivity (100 CU-hours/month) and uses PgBouncer transaction pooling on pooled endpoints. The online FastAPI service uses `psycopg` v3 `AsyncConnectionPool` with `open=False` in `lifespan`, `min_size=0`, `max_size=5`, `max_idle=120` (below Neon's 300s suspend threshold, overriding the 600s default), `prepare_threshold=None`, and `connect_timeout=15`, while migrations, HNSW index builds, and GitHub Actions batch jobs use a separate direct (unpooled) Neon DSN.

## Considered Options

- **Default `AsyncConnectionPool` settings (`max_idle=600`, `min_size >= 1`)**: Keeps Neon awake continuously and burns through the 100 CU-hour monthly budget.
- **Single pooled DSN for everything**: Fails on `CREATE INDEX CONCURRENTLY`, long-running migrations, and prepared statements that conflict with PgBouncer transaction pooling.

## Consequences

- Checked-out connections must never be passed into FastAPI `BackgroundTasks` (which outlive the request scope); background work must acquire its own connection or run out-of-band.
