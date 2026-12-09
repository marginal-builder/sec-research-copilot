# SEC & Earnings Research Copilot

Point-in-time financial intelligence platform for 15 semiconductor and hyperscaler supply-chain issuers. Every fundamental fact, filing chunk, risk diff, and supply-chain edge is governed by its SEC EDGAR **Acceptance Timestamp**, ensuring zero look-ahead leakage and citation-verified synthesis.

**Live Deployment:** https://sec-research-copilot.onrender.com/  
**Figma Architecture Board:** [System Design, Data Engineering & AI Engineering (FigJam)](https://www.figma.com/board/HI0EwLmnzbpZzKc7kPzYZm)

---

## 1. System Design

The platform exposes a single stateless FastAPI service (`sec_research_copilot.serving.app:app`) serving four interfaces over a unified `CopilotOrchestrator` and Postgres `ResearchStore`:

- **Web UI + SSE (`/`, `/api/v1/query/stream`)**: Zero-build HTML/JS interface with Claim-First rendering, audit strip, and deduplicated Citation Drawer.
- **REST API (`/api/v1/...`)**: Point-in-time fundamentals, risk diffs, shock events, supply-chain graph traversal, query traces, and HITL flagging.
- **MCP Streamable HTTP (`/mcp/`)**: Tool-calling surface (`get_pit_fundamentals`, `search_sec_filings`, `get_risk_factor_diff`, `trace_supply_chain_exposure`).
- **A2A v1.0 (`/.well-known/agent-card.json`, `/a2a`)**: JSON-RPC 2.0 agent interoperability with `sec-pit-research` and `supply-chain-exposure` skills.

```mermaid
flowchart LR
    subgraph Clients
        UI["Web UI (SSE)"]
        MCP["MCP Clients"]
        A2A["A2A v1.0 Agents"]
    end

    Edge["Render HTTPS Edge"]

    subgraph Application ["FastAPI Service"]
        App["app.py (REST / SSE / MCP / A2A)"]
        Orch["CopilotOrchestrator"]
        RAG["Hybrid RAG + Verifier"]
        Ingest["Ingest & PIT Transform"]
    end

    subgraph Storage ["Neon Storage"]
        PG[("Neon Postgres (pgvector HNSW + GIN)")]
        S3[("Neon Object Storage (S3 Bronze)")]
    end

    subgraph External ["External Providers"]
        EDGAR["SEC EDGAR"]
        Market["Tiingo EOD & FRED H.10"]
        Embed["Cloudflare BGE-base"]
        LLM["Gemini / Groq / OpenRouter"]
    end

    UI -->|"HTTPS / SSE"| Edge
    MCP -->|"Streamable HTTP"| Edge
    A2A -->|"JSON-RPC 2.0"| Edge
    Edge --> App
    App --> Orch
    Orch --> RAG
    Orch --> PG
    RAG --> PG
    Ingest --> S3
    Ingest --> PG
    Ingest -.-> EDGAR
    Ingest -.-> Market
    Ingest -.-> Embed
    RAG -.-> Embed
    RAG -.-> LLM
```

---

## 2. Data Engineering Lifecycle

All market and filing data flows through an idempotent **Bronze → Silver → Gold PIT** medallion architecture enforced by a strict storage seam (`psycopg` imports and SQL live exclusively in `src/sec_research_copilot/storage/`).

```mermaid
flowchart LR
    subgraph Generation ["1. Source Generation"]
        EDGAR["SEC EDGAR (10-K, 10-Q, 20-F, 6-K, 8-K)"]
        Tiingo["Tiingo EOD Prices"]
        FRED["FRED H.10 FX Rates"]
        Univ["config/universe.yaml (15 Issuers)"]
    end

    subgraph Bronze ["2. Bronze Ingestion"]
        Ingest["Idempotent Ingest"]
        S3[("Neon S3 Bronze")]
        Manifest[("ops_bronze_manifest")]
    end

    subgraph Transform ["3. Silver & Gold PIT"]
        XBRL["XBRL + FX Normalization"]
        Chunk["Table-Aware Sentence Chunker"]
        Graph["Risk Diffs + Supply-Chain Graph"]
        Silver[("silver_xbrl_facts · silver_fx_rates · silver_daily_prices")]
        Gold[("gold_company_dim · gold_fundamentals_pit · gold_filing_chunks · gold_risk_diffs · gold_supply_chain_edges · gold_shock_events")]
    end

    subgraph Serving ["4. Serving & Evals"]
        API["REST / SSE / MCP / A2A"]
        Evals["PIT & Consistency Evals"]
    end

    EDGAR --> Ingest
    Univ --> Ingest
    Tiingo --> XBRL
    FRED --> XBRL
    Ingest --> S3
    Ingest --> Manifest
    S3 --> XBRL
    S3 --> Chunk
    XBRL --> Silver
    Silver -->|"PIT Cutoff"| Gold
    Chunk -->|"BGE-base 768d"| Gold
    Chunk --> Graph
    Graph --> Gold
    Gold --> API
    Gold -.-> Evals
```

**Data Engineering Undercurrents:**
- **Point-in-Time Governance**: Every query normalizes `as_of_date` to `23:59:59Z` and filters strictly on `filed_at_utc <= as_of_cutoff`.
- **Idempotency & Replay**: Content-hashed Bronze manifests (`ops_bronze_manifest`) and deterministic chunk IDs (`{accession}#{section}#{index:04d}`) guarantee safe re-runs.
- **Public Demo Mode**: Raw OHLCV redistribution (`/api/v1/ohlcv/{ticker}`) is blocked (`401`) unless the caller supplies a session `X-Tiingo-Token` header; sensitive headers and tokens are scrubbed from logs via `redact_sensitive_text`.

---

## 3. AI Engineering & Inference Pipeline

Every research query passes through deterministic validation, prompt-injection guardrails, multi-tier caching, hybrid retrieval, Python-computed KPI math, and post-synthesis grounding verification before any claim is streamed to the user.

```mermaid
flowchart LR
    In(["Query + Ticker + As-Of Cutoff"]) --> Val["PIT & Input Validation"]
    Val --> Guard["Prompt-Injection Guardrails"]
    Guard -->|"Unsafe"| Block(["Reject"])
    Guard -->|"Safe"| L1{"L1 Exact Hash Cache?"}
    L1 -->|"Hit"| Out(["Stream CitationAnswer (SSE)"])
    L1 -->|"Miss"| L2{"L2 Semantic Cache?"}
    L2 -->|"Hit"| Out
    L2 -->|"Miss"| Emb["Cloudflare BGE-base Embed"]
    Emb --> Ret["Hybrid Retrieval (HNSW + GIN + Graph)"]
    Ret --> Calc["Deterministic Python Calculator"]
    Calc --> Synth["Grounded Synthesizer (Gemini / Groq / OpenRouter)"]
    Synth --> Ver{"Verifier: Numeric, Entity, Date, Span"}
    Ver -->|"Fail"| Abstain(["Abstain: Insufficient Grounded Evidence"])
    Ver -->|"Pass"| Out
    Out -.-> Cache[("ops_exact_cache · ops_semantic_cache")]
    Out -.-> Ops[("ops_query_traces · ops_daily_flags")]
    Abstain -.-> Ops
```

---

## 4. Governed Issuer Universe

Defined in [`config/universe.yaml`](config/universe.yaml) (15 issuers across 4 supply-chain layers):

| Supply-Chain Layer | Issuers (Tickers) |
|---|---|
| **Lithography & WFE** | `ASML`, `AMAT`, `LRCX` |
| **Foundry & Memory** | `TSM`, `MU`, `INTC` |
| **Fabless & Networking** | `NVDA`, `AMD`, `AVGO`, `QCOM` |
| **Hyperscalers & OEMs** | `MSFT`, `AAPL`, `AMZN`, `GOOGL`, `META` |

---

## 5. API & Protocol Endpoints

| Surface | Endpoint | Purpose |
|---|---|---|
| **Web UI** | `GET /` | Stateless research interface with SSE streaming & Citation Drawer |
| **Query** | `POST /api/v1/query`, `POST /api/v1/query/stream` | Grounded Q&A (`CitationAnswer`) and SSE stage/answer stream |
| **Fundamentals** | `GET /api/v1/fundamentals/{ticker}` | Point-in-time XBRL KPIs (native currency + USD) |
| **Risk Diffs** | `GET /api/v1/risk-diffs/{ticker}` | Consecutive filing risk-factor diffs |
| **Shocks & Graph** | `GET /api/v1/shocks/{ticker}`, `GET /api/v1/graph/{ticker}` | Derived shock events & multi-hop supply-chain exposure |
| **OHLCV (BYO)** | `GET /api/v1/ohlcv/{ticker}` | Requires `X-Tiingo-Token` in Public Demo Mode |
| **HITL & Traces** | `POST /api/v1/flag`, `GET /api/v1/traces/{trace_id}` | PII-scrubbed answer flagging (`<=15/day`) & trace inspection |
| **MCP & A2A** | `POST /mcp/`, `GET /.well-known/agent-card.json`, `POST /a2a` | MCP Streamable HTTP & A2A v1.0 JSON-RPC |
| **Health** | `GET /healthz`, `GET /readyz` | Liveness and Postgres readiness probes |

---

## 6. Local Setup & Verification

```bash
uv sync --all-extras
uv run ruff check src tests
uv run mypy src
uv run pytest -q
uv run python -m sec_research_copilot.evals.runner
```

Run the server locally:

```bash
uv run uvicorn sec_research_copilot.serving.app:app --host 127.0.0.1 --port 8000 --workers 1 --limit-concurrency 20
```

---

## 7. Ingestion & Deployment (Render)

### Probe Live Gates & Run Pilot Backfill

Configure `DATABASE_URL`, `DIRECT_DATABASE_URL`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `TIINGO_API_KEY` in `.env`, then run:

```bash
uv run python -m sec_research_copilot.ingest.check_gates --user-agent "SECEarningsCopilot <your-email>"
uv run python -m sec_research_copilot.ingest.run_pipeline --tickers NVDA TSM ASML --user-agent "SECEarningsCopilot <your-email>"
uv run python -m sec_research_copilot.evals.verify_pit_and_indexes
```

### Deploy to Render

The repository includes [`render.yaml`](render.yaml) (`runtime: docker`, [`Dockerfile`](Dockerfile), `healthCheckPath: /healthz`). Configure the `sync: false` secrets in the Render dashboard and verify any deployment with:

```bash
uv run python -m sec_research_copilot.evals.smoke_test --base-url https://sec-research-copilot.onrender.com
```
