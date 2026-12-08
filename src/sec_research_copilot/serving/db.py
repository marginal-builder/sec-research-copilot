"""Neon Serverless Postgres PgBouncer-safe async connection pool."""

from __future__ import annotations

from psycopg_pool import AsyncConnectionPool

from sec_research_copilot.contracts.config import Settings


def create_neon_pool(settings: Settings) -> AsyncConnectionPool | None:
    """Create a PgBouncer-compatible ``AsyncConnectionPool`` with ``open=False``.

    Returns ``None`` when ``database_url`` is unset so Day-0 ``/healthz`` and local
    unit tests run cleanly without a live Postgres instance.
    """
    if not settings.database_url:
        return None

    return AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        max_idle=settings.pool_max_idle_seconds,
        max_lifetime=settings.pool_max_lifetime_seconds,
        timeout=settings.pool_timeout_seconds,
        open=False,
        check=AsyncConnectionPool.check_connection,
        kwargs={
            "prepare_threshold": None,
            "connect_timeout": 15,
            "sslmode": "require",
        },
    )
