"""Semantic cache with strict partition keys, >=0.97 similarity floor, and write guards."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

SEMANTIC_SIMILARITY_FLOOR = 0.97
CACHE_SCHEMA_VERSION = "2"


def compute_pipeline_fingerprint() -> str:
    """Hash source bytes of verifier, retrieval, synthesizer, chunker, and sections.

    Ensures any code change to verification, retrieval, prompting, or chunking
    automatically invalidates L1 and L3 caches without manual version bumps.
    """
    pkg_root = Path(__file__).resolve().parent.parent
    rel_paths = (
        "rag/verifier.py",
        "rag/retrieval.py",
        "rag/synthesizer.py",
        "transform/chunker.py",
        "transform/sections.py",
    )
    h = hashlib.sha256(f"schema:{CACHE_SCHEMA_VERSION}".encode())
    for rel in rel_paths:
        p = pkg_root / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


PIPELINE_FINGERPRINT = compute_pipeline_fingerprint()


def build_issuer_watermark(
    cik: str,
    latest_filed_at_utc: datetime | None,
    latest_accession_number: str | None,
) -> str:
    """Build an amendment-aware watermark keying on ``(filed_at_utc, accession_number)``."""
    ts = latest_filed_at_utc.isoformat() if latest_filed_at_utc else "none"
    acc = latest_accession_number or "none"
    return f"{cik.zfill(10)}:{ts}:{acc}"


class SemanticCacheKey(BaseModel):
    """Full partition key for ``ops_semantic_cache``."""

    cik_or_watermark: str
    as_of_cutoff: datetime
    prompt_version: str
    access_mode: str
    embedding_model_id: str
    generator_model_id: str
    extracted_cik: str | None = None
    extracted_fiscal_period: str | None = None
    extracted_kpi: str | None = None


class CachedEntry(BaseModel):
    """Stored semantic cache record."""

    cache_id: str
    key: SemanticCacheKey
    query_text: str
    query_embedding: list[float]
    response_json: dict[str, Any]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def should_write_cache(
    *,
    as_of_cutoff: datetime,
    latest_indexed_watermark: datetime,
    reranker_skipped: bool,
    prompt_guard_degraded: bool,
    grounding_passed: bool,
    uses_byo_ohlcv: bool,
) -> bool:
    """Enforce strict cache-write eligibility rules."""
    if as_of_cutoff > latest_indexed_watermark:
        return False
    if reranker_skipped or prompt_guard_degraded:
        return False
    if not grounding_passed or uses_byo_ohlcv:
        return False
    return True


class InMemorySemanticCache:
    """Deterministic in-memory semantic cache enforcing partition & filter parity."""

    def __init__(self, similarity_floor: float = SEMANTIC_SIMILARITY_FLOOR) -> None:
        self._floor = similarity_floor
        self._entries: list[CachedEntry] = []

    def lookup(
        self,
        *,
        key: SemanticCacheKey,
        query_embedding: list[float],
    ) -> dict[str, Any] | None:
        best_score = -1.0
        best_resp: dict[str, Any] | None = None
        for entry in self._entries:
            ek = entry.key
            if (
                ek.cik_or_watermark != key.cik_or_watermark
                or ek.as_of_cutoff != key.as_of_cutoff
                or ek.prompt_version != key.prompt_version
                or ek.access_mode != key.access_mode
                or ek.embedding_model_id != key.embedding_model_id
                or ek.generator_model_id != key.generator_model_id
                or ek.extracted_cik != key.extracted_cik
                or ek.extracted_fiscal_period != key.extracted_fiscal_period
                or ek.extracted_kpi != key.extracted_kpi
            ):
                continue
            sim = cosine_similarity(query_embedding, entry.query_embedding)
            if sim >= self._floor and sim > best_score:
                best_score = sim
                best_resp = entry.response_json
        return best_resp

    def put(
        self,
        *,
        key: SemanticCacheKey,
        query_text: str,
        query_embedding: list[float],
        response_json: dict[str, Any],
        latest_indexed_watermark: datetime,
        reranker_skipped: bool = False,
        prompt_guard_degraded: bool = False,
        grounding_passed: bool = True,
        uses_byo_ohlcv: bool = False,
    ) -> bool:
        if not should_write_cache(
            as_of_cutoff=key.as_of_cutoff,
            latest_indexed_watermark=latest_indexed_watermark,
            reranker_skipped=reranker_skipped,
            prompt_guard_degraded=prompt_guard_degraded,
            grounding_passed=grounding_passed,
            uses_byo_ohlcv=uses_byo_ohlcv,
        ):
            return False

        cache_id = hashlib.sha256(
            f"{key.model_dump_json()}:{query_text}".encode()
        ).hexdigest()[:32]
        self._entries.append(
            CachedEntry(
                cache_id=cache_id,
                key=key,
                query_text=query_text,
                query_embedding=query_embedding,
                response_json=response_json,
            )
        )
        return True
