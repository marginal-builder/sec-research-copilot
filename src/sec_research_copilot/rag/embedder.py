"""Gemini MRL 768-d embedder with mandatory L2 normalization and task-type enforcement."""

from __future__ import annotations

import asyncio
import math
from typing import Literal

import httpx

EMBEDDING_MODEL_ID = "gemini-embedding-001"
EMBEDDING_DIMS = 768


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
        batch_size: int = 20,
        min_batch_interval_seconds: float = 0.0,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._api_key = api_key
        self._batch_size = batch_size
        self._min_interval = min_batch_interval_seconds
        self._timeout = timeout_seconds

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with ``taskType='RETRIEVAL_DOCUMENT'``."""
        return await self._embed_batched(texts, task_type="RETRIEVAL_DOCUMENT")

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query with ``taskType='RETRIEVAL_QUERY'``."""
        vectors = await self._embed_batched([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    async def _embed_batched(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        if not texts:
            return []
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{EMBEDDING_MODEL_ID}:batchEmbedContents"
        )
        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for i in range(0, len(texts), self._batch_size):
                batch = texts[i : i + self._batch_size]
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
                for attempt in range(5):
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": self._api_key},
                        json=payload,
                    )
                    if resp.status_code == 429 and attempt < 4:
                        retry_after = float(resp.headers.get("Retry-After", 20 * (attempt + 1)))
                        await asyncio.sleep(min(retry_after, 65.0))
                        continue
                    resp.raise_for_status()
                    break
                data = resp.json()
                for emb in data["embeddings"]:
                    results.append(l2_normalize([float(x) for x in emb["values"]]))
                if self._min_interval > 0 and i + self._batch_size < len(texts):
                    await asyncio.sleep(self._min_interval)
        return results
