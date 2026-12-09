"""768-d embedders (Cloudflare Workers AI BGE-base & Gemini MRL) with L2 normalization."""

from __future__ import annotations

import asyncio
import math
import time
from typing import TYPE_CHECKING, Literal, Protocol

import httpx

from sec_research_copilot.transform.text_utils import estimate_tokens

if TYPE_CHECKING:
    from sec_research_copilot.contracts.config import Settings

CLOUDFLARE_CF_MODEL = "@cf/baai/bge-base-en-v1.5"
CLOUDFLARE_EMBEDDING_MODEL_ID = "cf-bge-base-en-v1.5-768"
GEMINI_EMBEDDING_MODEL_ID = "gemini-embedding-001"
EMBEDDING_MODEL_ID = CLOUDFLARE_EMBEDDING_MODEL_ID
EMBEDDING_DIMS = 768


class Embedder(Protocol):
    """Protocol implemented by 768-d dense embedding clients."""

    model_id: str

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


class EmbeddingQuotaExhaustedError(RuntimeError):
    """Raised when an embedding API returns HTTP 429 after all retries."""


def _estimate_tokens(text: str) -> int:
    return max(1, estimate_tokens(text))


def pack_token_batches(
    texts: list[str],
    *,
    max_items: int = 100,
    max_tokens: int = 15_000,
) -> list[list[str]]:
    """Pack texts into batches bounded by both ``max_items`` and ``max_tokens``."""
    if not texts:
        return []
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        tok = _estimate_tokens(text)
        if current and (len(current) >= max_items or current_tokens + tok > max_tokens):
            batches.append(current)
            current = [text]
            current_tokens = tok
        else:
            current.append(text)
            current_tokens += tok
    if current:
        batches.append(current)
    return batches


class TokenBucketPacer:
    """Async token-bucket pacer targeting <= ``tpm_limit`` tokens per minute."""

    def __init__(self, *, tpm_limit: int = 24_000, capacity: int = 15_000) -> None:
        self._tpm_limit = tpm_limit
        self._capacity = float(max(capacity, 1))
        self._tokens = float(max(capacity, 1))
        self._rate_per_sec = tpm_limit / 60.0 if tpm_limit > 0 else 0.0
        self._last_ts = time.monotonic()

    async def acquire(self, tokens: int) -> None:
        """Wait until ``tokens`` budget is available in the bucket."""
        if self._rate_per_sec <= 0.0 or tokens <= 0:
            return
        needed = min(float(tokens), self._capacity)
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_ts)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_sec)
        self._last_ts = now
        if self._tokens < needed:
            wait_s = (needed - self._tokens) / self._rate_per_sec
            await asyncio.sleep(wait_s)
            self._tokens = 0.0
            self._last_ts = time.monotonic()
        else:
            self._tokens -= needed


def l2_normalize(vector: list[float]) -> list[float]:
    """Manually L2-normalize a truncated MRL vector before storage or similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return [v / norm for v in vector]


class CloudflareEmbedder:
    """Cloudflare Workers AI ``@cf/baai/bge-base-en-v1.5`` 768-d embedder."""

    model_id: str = CLOUDFLARE_EMBEDDING_MODEL_ID

    def __init__(
        self,
        account_id: str,
        api_token: str,
        *,
        batch_size: int = 32,
        max_batch_tokens: int = 12_000,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._account_id = account_id
        self._api_token = api_token
        self._batch_size = batch_size
        self._max_batch_tokens = max_batch_tokens
        self._timeout = timeout_seconds

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with ``@cf/baai/bge-base-en-v1.5``."""
        return await self._embed_batched(texts, max_429_retries=2)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query (fail-fast on 429)."""
        vectors = await self._embed_batched([query], max_429_retries=0)
        return vectors[0]

    async def _embed_batched(
        self,
        texts: list[str],
        *,
        max_429_retries: int = 2,
    ) -> list[list[float]]:
        if not texts:
            return []
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self._account_id}/ai/run/{CLOUDFLARE_CF_MODEL}"
        )
        batches = pack_token_batches(
            texts,
            max_items=self._batch_size,
            max_tokens=self._max_batch_tokens,
        )
        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for batch in batches:
                payload = {"text": batch}
                for attempt in range(max_429_retries + 1):
                    resp = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {self._api_token}"},
                        json=payload,
                    )
                    if resp.status_code == 429:
                        if attempt < max_429_retries:
                            retry_after = float(
                                resp.headers.get("Retry-After", 5 * (attempt + 1))
                            )
                            await asyncio.sleep(min(retry_after, 30.0))
                            continue
                        raise EmbeddingQuotaExhaustedError(
                            "Cloudflare Workers AI embedding quota exhausted (HTTP 429)."
                        )
                    resp.raise_for_status()
                    break
                body = resp.json()
                if not body.get("success", True):
                    raise RuntimeError(f"Cloudflare Workers AI embed failed: {body.get('errors')}")
                vectors = body["result"]["data"]
                for vec in vectors:
                    if len(vec) != EMBEDDING_DIMS:
                        raise ValueError(
                            f"Expected {EMBEDDING_DIMS}-d embedding, got {len(vec)}."
                        )
                    results.append(l2_normalize([float(x) for x in vec]))
        return results


class GeminiEmbedder:
    """Rate-limit-aware client for ``gemini-embedding-001`` (768-d MRL)."""

    model_id: str = GEMINI_EMBEDDING_MODEL_ID

    def __init__(
        self,
        api_key: str,
        *,
        batch_size: int = 100,
        max_batch_tokens: int = 15_000,
        target_tpm: int = 24_000,
        min_batch_interval_seconds: float = 0.0,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._api_key = api_key
        self._batch_size = batch_size
        self._max_batch_tokens = max_batch_tokens
        self._pacer = TokenBucketPacer(tpm_limit=target_tpm, capacity=max_batch_tokens)
        self._min_interval = min_batch_interval_seconds
        self._timeout = timeout_seconds

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with ``taskType='RETRIEVAL_DOCUMENT'``."""
        return await self._embed_batched(texts, task_type="RETRIEVAL_DOCUMENT")

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query with ``taskType='RETRIEVAL_QUERY'`` (fail-fast on 429)."""
        vectors = await self._embed_batched(
            [query], task_type="RETRIEVAL_QUERY", max_429_retries=0
        )
        return vectors[0]

    async def _embed_batched(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
        max_429_retries: int = 4,
    ) -> list[list[float]]:
        if not texts:
            return []
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_EMBEDDING_MODEL_ID}:batchEmbedContents"
        )
        batches = pack_token_batches(
            texts,
            max_items=self._batch_size,
            max_tokens=self._max_batch_tokens,
        )
        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for idx, batch in enumerate(batches):
                batch_tokens = sum(_estimate_tokens(t) for t in batch)
                await self._pacer.acquire(batch_tokens)
                payload = {
                    "requests": [
                        {
                            "model": f"models/{GEMINI_EMBEDDING_MODEL_ID}",
                            "content": {"parts": [{"text": t}]},
                            "taskType": task_type,
                            "outputDimensionality": EMBEDDING_DIMS,
                        }
                        for t in batch
                    ]
                }
                for attempt in range(max_429_retries + 1):
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": self._api_key},
                        json=payload,
                    )
                    if resp.status_code == 429:
                        if attempt < max_429_retries:
                            retry_after = float(
                                resp.headers.get("Retry-After", 20 * (attempt + 1))
                            )
                            await asyncio.sleep(min(retry_after, 65.0))
                            continue
                        raise EmbeddingQuotaExhaustedError(
                            "Gemini embedding quota exhausted (HTTP 429 after retries)."
                        )
                    resp.raise_for_status()
                    break
                data = resp.json()
                for emb in data["embeddings"]:
                    results.append(l2_normalize([float(x) for x in emb["values"]]))
                if self._min_interval > 0 and idx + 1 < len(batches):
                    await asyncio.sleep(self._min_interval)
        return results


def resolve_embedding_model_id(settings: Settings) -> str:
    """Return the active embedding model ID without instantiating an HTTP client."""
    provider = (settings.embedding_provider or "auto").strip().lower()
    if provider == "gemini":
        return GEMINI_EMBEDDING_MODEL_ID
    if provider == "cloudflare":
        return CLOUDFLARE_EMBEDDING_MODEL_ID
    if settings.cloudflare_account_id and settings.cloudflare_api_token:
        return CLOUDFLARE_EMBEDDING_MODEL_ID
    return GEMINI_EMBEDDING_MODEL_ID


def create_embedder(
    settings: Settings,
    *,
    for_serving: bool = False,
    min_batch_interval_seconds: float = 0.0,
) -> CloudflareEmbedder | GeminiEmbedder | None:
    """Create the configured 768-d embedder, preferring Cloudflare Workers AI when set.

    Never mixes vector spaces silently: ``embedding_provider`` selects either
    ``cloudflare`` (``@cf/baai/bge-base-en-v1.5``) or ``gemini`` (``gemini-embedding-001``).
    In ``auto`` mode, Cloudflare is preferred whenever its credentials are present.
    """
    provider = (settings.embedding_provider or "auto").strip().lower()
    has_cf = bool(settings.cloudflare_account_id and settings.cloudflare_api_token)
    gemini_key = (
        settings.serving_gemini_api_key or settings.gemini_api_key
        if for_serving
        else settings.gemini_api_key
    )
    if provider == "cloudflare":
        if not has_cf:
            return None
        return CloudflareEmbedder(
            settings.cloudflare_account_id or "",
            settings.cloudflare_api_token or "",
        )
    if provider == "gemini":
        if not gemini_key:
            return None
        return GeminiEmbedder(
            gemini_key,
            min_batch_interval_seconds=min_batch_interval_seconds,
        )
    if has_cf:
        return CloudflareEmbedder(
            settings.cloudflare_account_id or "",
            settings.cloudflare_api_token or "",
        )
    if gemini_key:
        return GeminiEmbedder(
            gemini_key,
            min_batch_interval_seconds=min_batch_interval_seconds,
        )
    return None
