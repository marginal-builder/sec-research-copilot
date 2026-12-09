"""PIT anomaly and HNSW/GIN index verification script for 3-issuer live pilot."""

from __future__ import annotations

import argparse
import sys

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.storage import verify_pit_and_indexes_postgres


def verify_pit_and_indexes(direct_dsn: str) -> dict[str, object]:
    """Check PIT timestamp integrity, lag stats, and HNSW/GIN index usage."""
    return verify_pit_and_indexes_postgres(direct_dsn)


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
