"""PIT anomaly and HNSW/GIN index verification script for 3-issuer live pilot."""

from __future__ import annotations

import argparse
import sys

import psycopg

from sec_research_copilot.contracts.config import Settings


def verify_pit_and_indexes(direct_dsn: str) -> dict[str, object]:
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

    return {
        "pit_anomalies": anomalies,
        "lag_by_form": lag_by_form,
        "hnsw_plan": hnsw_plan,
        "hnsw_no_seqscan_plan": hnsw_no_seqscan_plan,
        "gin_plan": gin_plan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PIT timestamps and Postgres indexes")
    _ = parser.parse_args()
    settings = Settings()
    if not settings.direct_database_url:
        print("SKIP: DIRECT_DATABASE_URL is unset.")
        return
    res = verify_pit_and_indexes(settings.direct_database_url)
    print(res)
    anomalies = res["pit_anomalies"]
    if isinstance(anomalies, int) and anomalies > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
