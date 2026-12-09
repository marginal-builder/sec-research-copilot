-- Stage 5: Forward-only idempotent hardening for gold_supply_chain_edges.
-- Safe to run whether 005_phase2_graph.sql was applied before or after Stage 4 edits.

ALTER TABLE gold_supply_chain_edges
    ADD COLUMN IF NOT EXISTS valid_from DATE,
    ADD COLUMN IF NOT EXISTS valid_to DATE,
    ADD COLUMN IF NOT EXISTS filed_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS extracted_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS extractor_version TEXT NOT NULL DEFAULT 'graph_v1';

ALTER TABLE gold_supply_chain_edges
    DROP CONSTRAINT IF EXISTS uq_gold_supply_chain_edge_merge;
DROP INDEX IF EXISTS uq_gold_supply_chain_edge_merge;
ALTER TABLE gold_supply_chain_edges
    ADD CONSTRAINT uq_gold_supply_chain_edge_merge
    UNIQUE (source_cik, target_cik, relation_type, source_accession, extractor_version);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'chk_gold_supply_chain_no_self_loop'
          AND conrelid = 'gold_supply_chain_edges'::regclass
    ) THEN
        ALTER TABLE gold_supply_chain_edges
            ADD CONSTRAINT chk_gold_supply_chain_no_self_loop
            CHECK (source_cik <> target_cik);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'chk_gold_supply_chain_disclosing_cik'
          AND conrelid = 'gold_supply_chain_edges'::regclass
    ) THEN
        ALTER TABLE gold_supply_chain_edges
            ADD CONSTRAINT chk_gold_supply_chain_disclosing_cik
            CHECK (disclosing_cik IN (source_cik, target_cik));
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'chk_gold_supply_chain_competes_order'
          AND conrelid = 'gold_supply_chain_edges'::regclass
    ) THEN
        ALTER TABLE gold_supply_chain_edges
            ADD CONSTRAINT chk_gold_supply_chain_competes_order
            CHECK (relation_type <> 'COMPETES_WITH' OR source_cik < target_cik);
    END IF;
END $$;
