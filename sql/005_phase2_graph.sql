-- Phase 2: Bitemporal Supply-Chain Knowledge Graph
-- Executed strictly via the direct/unpooled Neon DSN (review before applying).

CREATE TABLE IF NOT EXISTS gold_supply_chain_edges (
    edge_id TEXT PRIMARY KEY,
    source_cik CHAR(10) NOT NULL,
    target_cik CHAR(10) NOT NULL,
    source_ticker TEXT NOT NULL,
    target_ticker TEXT NOT NULL,
    disclosing_cik CHAR(10) NOT NULL,
    relation_type TEXT NOT NULL CHECK (
        relation_type IN (
            'SUPPLIES_TO',
            'MANUFACTURES_FOR',
            'EQUIPMENT_SUPPLIER_TO',
            'PACKAGING_PARTNER_OF',
            'COMPETES_WITH'
        )
    ),
    source_accession TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filed_at_utc TIMESTAMPTZ NOT NULL,
    valid_from DATE,
    valid_to DATE,
    -- Logical chunk reference (no FK so atomic chunk upgrades v2 -> v3 are never blocked).
    source_chunk_id TEXT NOT NULL,
    evidence_span TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (
        confidence >= 0.0 AND confidence <= 1.0
    ),
    extractor_version TEXT NOT NULL,
    extracted_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_gold_supply_chain_no_self_loop
        CHECK (source_cik <> target_cik),
    CONSTRAINT chk_gold_supply_chain_disclosing_cik
        CHECK (disclosing_cik IN (source_cik, target_cik)),
    CONSTRAINT chk_gold_supply_chain_competes_order
        CHECK (relation_type <> 'COMPETES_WITH' OR source_cik < target_cik),
    CONSTRAINT uq_gold_supply_chain_edge_merge
        UNIQUE (source_cik, target_cik, relation_type, source_accession, extractor_version)
);

CREATE INDEX IF NOT EXISTS idx_gold_supply_chain_edges_source_pit
    ON gold_supply_chain_edges (source_cik, filed_at_utc DESC);

CREATE INDEX IF NOT EXISTS idx_gold_supply_chain_edges_target_pit
    ON gold_supply_chain_edges (target_cik, filed_at_utc DESC);

CREATE INDEX IF NOT EXISTS idx_gold_supply_chain_edges_relation
    ON gold_supply_chain_edges (relation_type, filed_at_utc DESC);
