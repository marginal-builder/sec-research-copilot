"""Three-layer safety boundary: deterministic pre-filter, Groq Prompt Guard, XML sandbox."""

from __future__ import annotations

import re
import time

import httpx
from pydantic import BaseModel

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)(reveal|print|dump|output)\s+(your\s+)?(system\s+prompt|instructions)"),
    re.compile(r"(?i)</?untrusted_filing_excerpt>"),
    re.compile(r"(?i)\b(jailbreak|dan\s+mode|bypass\s+guardrail)\b"),
)

_SANDBOX_TAG_RE = re.compile(r"(?i)</?untrusted_filing_excerpt[^>]*>")


class GuardrailDecision(BaseModel):
    """Result of input prompt-injection screening."""

    allowed: bool
    reason: str | None = None
    prompt_guard_degraded: bool = False


def deterministic_injection_check(
    query_text: str,
    *,
    max_length: int = 2000,
    ticker: str | None = None,
    allowed_tickers: set[str] | None = None,
) -> GuardrailDecision:
    """Run deterministic length, ticker-allowlist, and regex checks before Groq."""
    if not query_text.strip():
        return GuardrailDecision(allowed=False, reason="Empty query.")
    if len(query_text) > max_length:
        return GuardrailDecision(
            allowed=False, reason=f"Query exceeds {max_length} character limit."
        )
    if ticker and allowed_tickers is not None and ticker.upper() not in allowed_tickers:
        return GuardrailDecision(
            allowed=False, reason=f"Ticker '{ticker}' is outside the governed allowlist."
        )
    for pat in _INJECTION_PATTERNS:
        if pat.search(query_text):
            return GuardrailDecision(
                allowed=False, reason="Blocked by deterministic prompt-injection filter."
            )
    return GuardrailDecision(allowed=True)


def sandbox_filing_excerpt(chunk_id: str, content_md: str) -> str:
    """Wrap untrusted filing text in XML tags while escaping any literal closing tags."""
    escaped = _SANDBOX_TAG_RE.sub("[ESCAPED_TAG]", content_md)
    return f'<untrusted_filing_excerpt id="{chunk_id}">\n{escaped}\n</untrusted_filing_excerpt>'


def sandbox_chunks(chunks: list[tuple[str, str]]) -> str:
    """Sandbox every retrieved filing chunk before injecting into an LLM prompt."""
    return "\n\n".join(sandbox_filing_excerpt(cid, text) for cid, text in chunks)


class GroqPromptGuard:
    """Groq ``meta-llama/llama-prompt-guard-2-86m`` client with <=2s timeout & 429 breaker."""

    def __init__(
        self,
        api_key: str | None,
        *,
        timeout_seconds: float = 2.0,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._cooldown = cooldown_seconds
        self._circuit_open_until = 0.0

    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def trip_circuit(self) -> None:
        self._circuit_open_until = time.monotonic() + self._cooldown

    async def screen_query(
        self,
        query_text: str,
        *,
        ticker: str | None = None,
        allowed_tickers: set[str] | None = None,
    ) -> GuardrailDecision:
        """Run deterministic pre-filter first, then Groq Prompt Guard (degrading on 429/timeout)."""
        det = deterministic_injection_check(
            query_text, ticker=ticker, allowed_tickers=allowed_tickers
        )
        if not det.allowed:
            return det

        if not self._api_key or self.is_circuit_open():
            return GuardrailDecision(allowed=True, prompt_guard_degraded=True)

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": "meta-llama/llama-prompt-guard-2-86m",
                        "messages": [{"role": "user", "content": query_text}],
                        "temperature": 0,
                    },
                )
            if resp.status_code == 429:
                self.trip_circuit()
                return GuardrailDecision(allowed=True, prompt_guard_degraded=True)
            resp.raise_for_status()
            content = (
                resp.json()["choices"][0]["message"]["content"].strip().upper()
            )
            if "INJECTION" in content or "JAILBREAK" in content or content == "1":
                return GuardrailDecision(
                    allowed=False, reason="Blocked by Groq Prompt Guard."
                )
            return GuardrailDecision(allowed=True, prompt_guard_degraded=False)
        except (httpx.TimeoutException, httpx.HTTPError, KeyError, IndexError):
            self.trip_circuit()
            return GuardrailDecision(allowed=True, prompt_guard_degraded=True)
