# Verification Gates & Empirical Limits (`docs/gates.md`)

Date Frozen: December 8, 2026

## Gate 1: $0 No-Card Container Host
- **Locked Host**: Render Free Web Services (512 MB RAM, 0.1 CPU, 750 free instance-hours/mo, 15-min idle spin-down, ~1 min cold wake, 5 GB/mo egress, no credit card).
- **Parked**: Option C (cloud CPU distilled serving) — RAM ceiling <=512 MB.
- **Remaining Day-1 Action**: Deploy walking-skeleton Dockerfile and record live cold-start duration, baseline RSS, and outbound HTTPS egress.

## Gate 2: Multi-Provider $0 LLM & Rerank Router
- **Primary LLM/Vision**: Google AI Studio Free Tier (`gemini-3.1-flash-lite` / `gemini-3-flash-preview`), Embedding: `gemini-embedding-001` (768-d MRL, `halfvec(768)`).
- **Reranking & Vision Fallback**: Cloudflare Workers AI (10,000 free neurons/day, no card; `@cf/baai/bge-reranker-base`, `@cf/meta/llama-3.2-11b-vision-instruct`).
- **Fast Chat & Prompt-Injection Guard**: Groq (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `meta-llama/llama-prompt-guard-2-86m`; note Dec 14, 2026 drop to 10 RPM / 100 RPD on remaining free models).
- **Tertiary Overflow**: OpenRouter `:free` (20 RPM / 50 RPD, no card).
- **Remaining Day-1 Action**: Record live project-specific RPM/TPM/RPD from Google AI Studio, Groq Console, and Cloudflare dashboards.

## Gate 3: Pre-Freeze Counterparty Yield (Phase 2)
- **Schema**: Hybrid ASC 280 schema (`SUPPLIES_TO`, `SOLE_SOURCE_FOR`, `COMPETES_WITH`, `COMMERCIAL_PARTNER`, `ANONYMIZED_CONCENTRATION`, `SHARED_BOTTLENECK`).
- **Phase-2 Entry Action**: Run automated extraction audit on 45 sampled filings (3/ticker) before freezing GraphRAG DDL.

## Gate 4: Daily Price & FX Sources
- **EOD Equity Prices**: Tiingo Free Tier (15 tickers = 15 calls/day; 30+ yr EOD history). Two-Mode Display Policy: Public Demo Mode shows zero raw OHLCV (derived server-side `adjClose` shock flags only); BYO-Token Mode accepts stateless `X-Tiingo-Token` header (redacted from all logs/traces).
- **FX Rates**: FRED H.10 direct CSV (`DEXUSEU` and `DEXTAUS`, normalized to `usd_per_native_unit`, `.` holiday sentinels carried forward, Frankfurter v2 fallback).

## Verified Live Gate Status (2026-12-08)
- `edgar`: `OK (200)` (requires non-`noreply` `User-Agent`)
- `fred_dexuseu` / `fred_dextaus`: `OK (200)`
- `tiingo`: `OK (200)`
- `gemini`: `OK (200)`
- `groq`: `OK (200)`
- `cloudflare_ai`: `CONFIGURED`
- `neon_pooled` / `neon_direct`: `OK` (`aged-bird-42152804`, `aws-us-east-1`, Postgres 18)
- `neon_object_storage`: `SKIP` (`NEON_S3_ENDPOINT` unset; local Bronze + `ops_bronze_manifest` active)
