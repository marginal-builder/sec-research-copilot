# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv \
    && useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY config/ ./config/

RUN uv pip install --system --no-cache --no-deps . \
    && uv pip install --system --no-cache \
       "fastapi>=0.115.0" \
       "uvicorn[standard]>=0.32.0" \
       "pydantic>=2.10.0" \
       "pydantic-settings>=2.6.0" \
       "psycopg[binary]>=3.2.0" \
       "psycopg-pool>=3.2.0" \
       "httpx>=0.28.0" \
       "pyyaml>=6.0.2" \
       "mcp>=1.2.0" \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn sec_research_copilot.serving.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 20"]
