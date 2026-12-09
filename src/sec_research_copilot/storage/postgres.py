"""Neon Postgres pool lifecycle, SQL migrations, health checks, and index verification."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg_pool import AsyncConnectionPool

from sec_research_copilot.contracts.config import Settings

if TYPE_CHECKING:
    from sec_research_copilot.storage.warehouse_repository import PostgresWarehouseRepository


def create_neon_pool(settings: Settings) -> AsyncConnectionPool[Any] | None:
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


def check_db_connection(dsn: str, timeout_seconds: int = 10) -> None:
    """Verify synchronous Postgres connectivity via ``SELECT 1``."""
    with psycopg.connect(dsn, connect_timeout=timeout_seconds) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")


@contextmanager
def open_warehouse_repository(direct_dsn: str) -> Iterator[PostgresWarehouseRepository]:
    """Open a direct-DSN connection and yield a ``PostgresWarehouseRepository``."""
    from sec_research_copilot.storage.warehouse_repository import PostgresWarehouseRepository

    with psycopg.connect(direct_dsn, autocommit=True) as conn:
        yield PostgresWarehouseRepository(conn)


def check_v3_chunk_boundary_integrity(
    direct_dsn: str,
    ciks: tuple[str, ...] = ("0001045810", "0001046179", "0000937966"),
) -> tuple[int, int]:
    """Return ``(clean_count, total_count)`` for ``v3`` chunks across ``ciks``."""
    total = 0
    clean = 0
    with psycopg.connect(direct_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content_md
                FROM gold_filing_chunks
                WHERE chunking_version = 'v3'
                  AND cik = ANY(%s)
                """,
                (list(ciks),),
            )
            for (content_md,) in cur.fetchall():
                total += 1
                raw = str(content_md)
                body = raw.split("\n", 1)[1].strip() if "\n" in raw else raw.strip()
                is_table_chunk = (
                    body.startswith("|") or body.startswith("Section:")
                ) and body.endswith("|")
                if is_table_chunk or (
                    body and not body[0].islower() and body[-1] in ".!?:\"')"
                ):
                    clean += 1
    return clean, total


def load_chunks_and_live_pass_controls(
    direct_dsn: str,
    chunk_ids: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Load chunk texts and cached ``PASS`` claims for offline verifier benchmarking."""
    chunks_by_id: dict[str, str] = {}
    live_controls: list[dict[str, Any]] = []
    with psycopg.connect(direct_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_id, content_md FROM gold_filing_chunks WHERE chunk_id = ANY(%s)",
                (chunk_ids,),
            )
            for cid, md in cur.fetchall():
                chunks_by_id[str(cid)] = str(md)
            cur.execute("SELECT response_json FROM ops_exact_cache")
            for (resp,) in cur.fetchall():
                if not isinstance(resp, dict) or resp.get("verifier_status") != "PASS":
                    continue
                for cl in resp.get("claims", []):
                    cits = [c for c in cl.get("citations", []) if c.get("full_text")]
                    if cits:
                        live_controls.append({"statement": cl["statement"], "citations": cits})
    return chunks_by_id, live_controls


def verify_pit_and_indexes_postgres(direct_dsn: str) -> dict[str, object]:
    """Check PIT timestamp integrity, lag stats, and HNSW/GIN index usage."""
    with psycopg.connect(direct_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("ANALYZE gold_filing_chunks")
            cur.execute(
                """
                SELECT COUNT(*)
                FROM silver_xbrl_facts
                WHERE filed_at_utc::date <= period_end_date
                """
            )
            row = cur.fetchone()
            anomalies = int(row[0]) if row else 0

            cur.execute(
                """
                SELECT
                    form_type,
                    MIN(filed_at_utc::date - period_end_date) AS min_lag_days,
                    PERCENTILE_CONT(0.5) WITHIN GROUP (
                        ORDER BY (filed_at_utc::date - period_end_date)
                    ) AS median_lag_days
                FROM silver_xbrl_facts
                GROUP BY form_type
                ORDER BY form_type
                """
            )
            lag_by_form = [
                {
                    "form_type": str(r[0]),
                    "min_lag_days": int(r[1]) if r[1] is not None else None,
                    "median_lag_days": float(r[2]) if r[2] is not None else None,
                }
                for r in cur.fetchall()
            ]
        conn.commit()

        vec = "[" + ",".join(["0.0"] * 768) + "]"
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                cur.execute(
                    """
                    EXPLAIN (FORMAT TEXT)
                    SELECT chunk_id
                    FROM gold_filing_chunks
                    ORDER BY embedding <=> %s::halfvec
                    LIMIT 5
                    """,
                    (vec,),
                )
                hnsw_plan = "\n".join(str(r[0]) for r in cur.fetchall())

                hnsw_no_seqscan_plan: str | None = None
                if "Seq Scan" in hnsw_plan:
                    cur.execute("SET LOCAL enable_seqscan = off")
                    cur.execute(
                        """
                        EXPLAIN (FORMAT TEXT)
                        SELECT chunk_id
                        FROM gold_filing_chunks
                        ORDER BY embedding <=> %s::halfvec
                        LIMIT 5
                        """,
                        (vec,),
                    )
                    hnsw_no_seqscan_plan = "\n".join(str(r[0]) for r in cur.fetchall())

                cur.execute(
                    """
                    EXPLAIN (FORMAT TEXT)
                    SELECT chunk_id
                    FROM gold_filing_chunks, plainto_tsquery('english', 'revenue') q
                    WHERE fts_vector @@ q
                    LIMIT 5
                    """
                )
                gin_plan = "\n".join(str(r[0]) for r in cur.fetchall())

            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                      AND table_name = 'gold_supply_chain_edges'
                    """
                )
                has_graph_table = bool((cur.fetchone() or (0,))[0])
                graph_edge_count = 0
                graph_anomalies = 0
                if has_graph_table:
                    cur.execute("SELECT COUNT(*) FROM gold_supply_chain_edges")
                    graph_edge_count = int((cur.fetchone() or (0,))[0])
                    cur.execute(
                        """
                        SELECT COUNT(*)
                        FROM gold_supply_chain_edges
                        WHERE source_cik = target_cik
                           OR filed_at_utc > NOW()
                           OR (relation_type = 'COMPETES_WITH' AND source_cik >= target_cik)
                        """
                    )
                    graph_anomalies = int((cur.fetchone() or (0,))[0])

    return {
        "pit_anomalies": anomalies,
        "lag_by_form": lag_by_form,
        "hnsw_plan": hnsw_plan,
        "hnsw_no_seqscan_plan": hnsw_no_seqscan_plan,
        "gin_plan": gin_plan,
        "graph_table_present": has_graph_table,
        "graph_edge_count": graph_edge_count,
        "graph_anomalies": graph_anomalies,
    }
