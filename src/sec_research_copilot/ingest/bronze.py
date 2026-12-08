"""Bronze object-storage layout, path sanitization, S3 upload, and SHA-256 manifest dedup."""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import sanitize_form_for_path


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of raw payload bytes."""
    return hashlib.sha256(data).hexdigest()


def submissions_key(cik: str, content_sha256: str) -> str:
    """Bronze object key for cumulative EDGAR submissions JSON."""
    return f"bronze/edgar/submissions/cik={cik}/sha256={content_sha256}.json.gz"


def companyfacts_key(cik: str, content_sha256: str) -> str:
    """Bronze object key for cumulative EDGAR companyfacts JSON."""
    return f"bronze/edgar/companyfacts/cik={cik}/sha256={content_sha256}.json.gz"


def filing_key(
    cik: str,
    form_type: str,
    filing_year: int,
    accession_number: str,
    filename: str,
) -> str:
    """Bronze object key for an individual filing artifact with sanitized form type."""
    safe_form = sanitize_form_for_path(form_type)
    return (
        f"bronze/edgar/filings/cik={cik}/form={safe_form}/"
        f"year={filing_year}/{accession_number}/{filename}"
    )


def fx_key(ingest_date: date, series_id: str, content_sha256: str) -> str:
    """Bronze object key for FRED H.10 CSV snapshots."""
    return f"bronze/fx/fred_h10/dt={ingest_date.isoformat()}/{series_id}_{content_sha256}.csv.gz"


def tiingo_key(ingest_date: date, cik: str, content_sha256: str) -> str:
    """Bronze object key for Tiingo daily EOD JSON snapshots."""
    return f"bronze/market/tiingo/dt={ingest_date.isoformat()}/cik={cik}/{content_sha256}.json.gz"


def create_s3_client(settings: Settings) -> Any | None:
    """Create a path-style SigV4 boto3 S3 client for Neon Object Storage."""
    raw_endpoint = settings.s3_endpoint_url
    if not raw_endpoint or not settings.aws_access_key_id or not settings.aws_secret_access_key:
        return None
    endpoint = raw_endpoint.strip().strip('"').strip("'")
    if not endpoint:
        return None
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"https://{endpoint}"

    import boto3  # type: ignore[import-untyped]
    from botocore.config import Config  # type: ignore[import-untyped]

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.aws_region.strip().strip('"').strip("'"),
        aws_access_key_id=settings.aws_access_key_id.strip().strip('"').strip("'"),
        aws_secret_access_key=settings.aws_secret_access_key.strip().strip('"').strip("'"),
        config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
    )


@dataclass(frozen=True)
class BronzeManifestRecord:
    """Metadata row corresponding to ``ops_bronze_manifest``."""

    object_key: str
    feed_type: str
    cik: str | None
    sha256: str
    byte_size: int
    fetched_at_utc: datetime


@dataclass
class BronzeStore:
    """Local/S3 Bronze store with Postgres-backed SHA-256 manifest deduplication."""

    root_dir: Path | None = None
    s3_client: Any | None = None
    bucket_name: str = "sec-research-bronze"
    _latest_sha_by_feed: dict[tuple[str, str | None], str] = field(default_factory=dict)
    _objects: dict[str, bytes] = field(default_factory=dict)
    manifest: list[BronzeManifestRecord] = field(default_factory=list)
    uploaded_count: int = 0
    skipped_count: int = 0

    def preload_from_db(self, conn: Any) -> None:
        """Load latest SHA-256 per ``(feed_type, cik)`` from ``ops_bronze_manifest``."""
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (feed_type, cik) feed_type, cik, sha256
                FROM ops_bronze_manifest
                ORDER BY feed_type, cik, fetched_at_utc DESC
                """
            )
            for feed_type, cik, digest in cur.fetchall():
                norm_cik = str(cik).strip() if cik is not None else None
                self._latest_sha_by_feed[(str(feed_type), norm_cik)] = str(digest).strip()

    def put_if_changed(
        self,
        *,
        feed_type: str,
        cik: str | None,
        object_key: str,
        raw_bytes: bytes,
        compress_gzip: bool = True,
    ) -> bool:
        """Write payload only if its SHA-256 differs from the latest manifest entry."""
        digest = sha256_bytes(raw_bytes)
        dedup_key = (feed_type, cik)
        if self._latest_sha_by_feed.get(dedup_key) == digest:
            self.skipped_count += 1
            return False

        stored_bytes = gzip.compress(raw_bytes) if compress_gzip else raw_bytes
        if self.s3_client is not None:
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=object_key,
                Body=stored_bytes,
                ContentType="application/gzip" if compress_gzip else "application/octet-stream",
            )
        if self.root_dir is not None:
            target = self.root_dir / object_key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(stored_bytes)
        elif self.s3_client is None:
            self._objects[object_key] = stored_bytes

        self._latest_sha_by_feed[dedup_key] = digest
        self.uploaded_count += 1
        self.manifest.append(
            BronzeManifestRecord(
                object_key=object_key,
                feed_type=feed_type,
                cik=cik,
                sha256=digest,
                byte_size=len(stored_bytes),
                fetched_at_utc=datetime.now(tz=UTC),
            )
        )
        return True
