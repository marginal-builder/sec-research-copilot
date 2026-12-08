"""Idempotent SQL migration runner executed against the direct (unpooled) Neon DSN."""

from __future__ import annotations

from pathlib import Path

import psycopg


def load_migration_sql(sql_dir: Path = Path("sql")) -> list[tuple[str, str]]:
    """Return sorted ``(filename, sql_text)`` pairs from the ``sql/`` directory."""
    files = sorted(sql_dir.glob("*.sql"))
    return [(path.name, path.read_text(encoding="utf-8")) for path in files]


def apply_migrations(direct_dsn: str, sql_dir: Path = Path("sql")) -> list[str]:
    """Execute all SQL migrations idempotently over a direct (unpooled) connection."""
    applied: list[str] = []
    migrations = load_migration_sql(sql_dir)
    with psycopg.connect(direct_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            for name, sql in migrations:
                cur.execute(sql)
                applied.append(name)
    return applied
