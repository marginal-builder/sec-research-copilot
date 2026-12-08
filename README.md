# SEC & Earnings Research Copilot

Point-in-time financial intelligence platform for 15 semiconductor and hyperscaler supply-chain issuers, engineered within a strict `$0.00` no-credit-card budget and an 8 GB MacBook Air M1 hardware ceiling.

## Local Setup & Verification

```bash
uv sync --all-extras
uv run ruff check src tests
uv run mypy src
uv run pytest -q
uv run python -m sec_research_copilot.evals.runner
```

Run the FastAPI + MCP + A2A v1.0 server locally:

```bash
uv run uvicorn sec_research_copilot.serving.app:app --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 20
```

## Milestone 4 Live Launch Runbook

### 1. Probe Live Gates

Set `DATABASE_URL`, `DIRECT_DATABASE_URL`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `TIINGO_API_KEY` in `.env`, then run:

```bash
uv run python -m sec_research_copilot.ingest.check_gates --user-agent "SECEarningsCopilot <your-email>"
```

### 2. 3-Issuer Pilot Backfill (`NVDA`, `TSM`, `ASML`)

Run twice consecutively to verify 100% idempotency, then verify PIT timestamps and HNSW/GIN indexes:

```bash
uv run python -m sec_research_copilot.ingest.run_pipeline --tickers NVDA TSM ASML --user-agent "SECEarningsCopilot <your-email>"
uv run python -m sec_research_copilot.ingest.run_pipeline --tickers NVDA TSM ASML --user-agent "SECEarningsCopilot <your-email>"
uv run python -m sec_research_copilot.evals.verify_pit_and_indexes
```

### 3. Deploy to Render Free Web Services

Connect the public GitHub repository to Render using [`render.yaml`](./render.yaml) (`plan: free`, `runtime: docker`, `healthCheckPath: /healthz`), configure the secretless `sync: false` environment variables in the Render dashboard, and run the post-deploy smoke test:

```bash
uv run python -m sec_research_copilot.evals.smoke_test --base-url https://<your-service>.onrender.com
```
