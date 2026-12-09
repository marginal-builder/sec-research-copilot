"""Runtime configuration and secret/BYO-token redaction helpers."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping

from pydantic_settings import BaseSettings, SettingsConfigDict

REDACTED_HEADER_NAMES = frozenset({"x-tiingo-token", "authorization", "x-api-key", "cookie"})
_TOKEN_LOG_PATTERN = re.compile(
    r"(?i)(x-tiingo-token|authorization|x-api-key)\s*[:=]\s*(?:'[^']*'|\"[^\"]*\"|[^\s,;]+)"
)


class Settings(BaseSettings):
    """Environment-driven configuration for online serving and offline jobs."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = "development"
    database_url: str | None = None
    direct_database_url: str | None = None

    gemini_api_key: str | None = None
    serving_gemini_api_key: str | None = None
    groq_api_key: str | None = None
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    embedding_provider: str = "auto"
    openrouter_api_key: str | None = None
    openrouter_model: str = "openrouter/free"
    tiingo_api_key: str | None = None
    github_token: str | None = None
    github_repo: str = "marginal-builder/sec-research-copilot"

    aws_endpoint_url_s3: str | None = None
    neon_s3_endpoint: str | None = None
    aws_region: str = "us-east-1"
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    bronze_bucket: str = "sec-research-bronze"

    pool_min_size: int = 0
    pool_max_size: int = 5
    pool_max_idle_seconds: float = 120.0
    pool_max_lifetime_seconds: float = 1800.0
    pool_timeout_seconds: float = 20.0

    @property
    def s3_endpoint_url(self) -> str | None:
        """Return configured Neon Object Storage S3 endpoint."""
        return self.aws_endpoint_url_s3 or self.neon_s3_endpoint


def redact_sensitive_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of HTTP headers with BYO tokens and auth credentials redacted."""
    return {
        k: ("[REDACTED]" if k.lower() in REDACTED_HEADER_NAMES else v)
        for k, v in headers.items()
    }


def redact_sensitive_text(text: str) -> str:
    """Redact BYO tokens and auth headers from arbitrary log or exception text."""
    return _TOKEN_LOG_PATTERN.sub(r"\1=[REDACTED]", text)


class SensitiveTokenFilter(logging.Filter):
    """Logging filter that redacts ``X-Tiingo-Token`` and auth secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(v) if isinstance(v, str) else v for v in record.args
                )
        return True
