# Bitemporal Supply-Chain Graph in Postgres (`gold_supply_chain_edges`)

## Context

Phase 2 extends the copilot from single-issuer RAG to cross-company supply-chain exposure analysis (`/graph/{ticker}`, `trace_supply_chain_exposure` in MCP/A2A, and shock-tracing agents) across the governed 15-issuer semiconductor and hyperscaler universe. Every supply-chain edge must be strictly point-in-time (`filed_at_utc <= as_of_cutoff`), idempotently re-extractable as `extractor_version` evolves, and auditable back to a verbatim SEC filing chunk.

## Decision

1. **Store the graph in Neon Postgres (`gold_supply_chain_edges`)**: Model 1–2 hop relationships in Postgres alongside `gold_filing_chunks` and `gold_shock_events` rather than introducing a separate graph database. With a 15-issuer governed universe (and even at 500 issuers), indexed Postgres adjacency queries (`<= 2` hops via recursive CTEs or bounded BFS) run in single-digit milliseconds with zero extra infrastructure or sync drift.
2. **Canonical upstream-to-downstream edge polarity**: All directional supply-chain edges (`SUPPLIES_TO`, `MANUFACTURES_FOR`, `EQUIPMENT_SUPPLIER_TO`, `PACKAGING_PARTNER_OF`) strictly point upstream (`source_cik`) -> downstream (`target_cik`) so shock-tracing SQL never branches on mixed directions. Inverted `CUSTOMER_OF` is replaced by symmetric `COMPETES_WITH` for shared-supplier competitor analysis.
3. **Dual-side disclosure provenance**: Persist `disclosing_cik` (`CHECK (disclosing_cik IN (source_cik, target_cik))`) so supplier-side and customer-side disclosures normalize onto the same directed flow edge while preserving which issuer filed `source_accession` and enabling two-sided corroboration scoring.
4. **3-timestamp model, integrity constraints & non-blocking chunk provenance**: Enforce `filed_at_utc`, `extracted_at_utc`, and `created_at_utc` (plus optional `valid_from` / `valid_to`), `CHECK (source_cik <> target_cik)`, `CHECK (confidence >= 0.0 AND confidence <= 1.0)`, and `UNIQUE (source_cik, target_cik, relation_type, source_accession)`. Keep `source_chunk_id` as a logical reference without a foreign key so atomic chunk version upgrades (`v2 -> v3`) in `run_unstructured_backfill` are never blocked.
5. **Phase 2 extraction scope & entity canonicalization**: Extend `FilingParser` (`transform/sections.py`) to extract `BUSINESS` (`10-K Item 1` / `20-F Item 4`), where major customer/supplier concentration disclosures concentrate, and enforce strict CIK entity canonicalization against `gold_company_dim` plus a generic placeholder stop-list (e.g., `"Customer A"`, `"a major foundry"`, `"certain suppliers"`) before writing edges.

## Considered Options

- **Dedicated graph database (Neo4j / Memgraph)**: Adds separate hosting cost, operational complexity, and cross-store PIT synchronization overhead for a small, high-provenance entity graph.
- **Mixed `SUPPLIES_TO` + `CUSTOMER_OF` polarity**: Forces recursive shock-tracing CTEs to flip edge direction per `relation_type` and complicates cycle/corroboration checks.
- **Foreign key on `source_chunk_id -> gold_filing_chunks(chunk_id)`**: Blocks atomic `DELETE` + `INSERT` chunk replacement when `chunking_version` or `parser_version` advances.
