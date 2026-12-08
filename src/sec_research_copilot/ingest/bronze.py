"""Bronze object-storage layout, path sanitization, and SHA-256 manifest dedup."""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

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
    """Local/in-memory Bronze store with SHA-256 manifest deduplication."""

    root_dir: Path | None = None
    _latest_sha_by_feed: dict[tuple[str, str | None], str] = field(default_factory=dict)
    _objects: dict[str, bytes] = field(default_factory=dict)
    manifest: list[BronzeManifestRecord] = field(default_factory=list)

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
            return False

        stored_bytes = gzip.compress(raw_bytes) if compress_gzip else raw_bytes
        if self.root_dir is not None:
            target = self.root_dir / object_key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(stored_bytes)
        else:
            self._objects[object_key] = stored_bytes

        self._latest_sha_by_feed[dedup_key] = digest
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
