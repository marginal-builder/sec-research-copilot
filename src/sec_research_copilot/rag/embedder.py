"""Gemini MRL 768-d embedder with mandatory L2 normalization and task-type enforcement."""

from __future__ import annotations

import asyncio
import math
import time
from typing import Literal

import httpx

from sec_research_copilot.transform.text_utils import estimate_tokens

EMBEDDING_MODEL_ID = "gemini-embedding-001"
EMBEDDING_DIMS = 768


class EmbeddingQuotaExhaustedError(RuntimeError):
    """Raised when Gemini embedding API returns HTTP 429 after all retries."""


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


class GeminiEmbedder:
    """Rate-limit-aware client for ``gemini-embedding-001`` (768-d MRL)."""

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
            f"{EMBEDDING_MODEL_ID}:batchEmbedContents"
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
                            "model": f"models/{EMBEDDING_MODEL_ID}",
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
