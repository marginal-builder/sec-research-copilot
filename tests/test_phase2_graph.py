"""Offline unit tests for Phase 2 BUSINESS parsing, graph extraction, and PIT traversal."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sec_research_copilot.contracts.models import load_universe
from sec_research_copilot.serving.graph_service import (
    build_shock_exposure_trace,
    compute_concentration_metrics,
    traverse_supply_chain,
)
from sec_research_copilot.transform.graph_extractor import (
    SupplyChainEdge,
    build_issuer_alias_index,
    extract_edges_from_chunk,
    resolve_entity_alias,
)
from sec_research_copilot.transform.sections import parse_filing_sections


def test_business_section_extraction_10k_and_20f() -> None:
    html_10k = """
    <html><body>
      <h1>Item 1. Business</h1>
      <p>NVIDIA designs accelerated computing platforms and relies on TSMC for foundry capacity.</p>
      <h1>Item 1A. Risk Factors</h1>
      <p>Supply constraints and export controls may adversely impact Data Center revenue.</p>
    </body></html>
    """
    secs_10k = {s.section_code: s for s in parse_filing_sections(html_10k, "10-K")}
    assert "BUSINESS" in secs_10k
    assert "TSMC" in secs_10k["BUSINESS"].content_md

    html_20f = """
    <html><body>
      <h2>Item 4. Information on the Company</h2>
      <p>ASML supplies EUV lithography systems to leading semiconductor foundries.</p>
      <h2>Item 5. Operating and Financial Review and Prospects</h2>
      <p>Net sales were EUR 28.3 billion.</p>
    </body></html>
    """
    secs_20f = {s.section_code: s for s in parse_filing_sections(html_20f, "20-F")}
    assert "BUSINESS" in secs_20f
    assert "EUV lithography" in secs_20f["BUSINESS"].content_md


def test_graph_extractor_aliases_stoplist_polarity_and_competes_order() -> None:
    issuers = load_universe(Path("config/universe.yaml"))
    by_ticker = {i.ticker: i for i in issuers}
    alias_idx = build_issuer_alias_index(issuers)

    # Generic placeholder stop-list
    assert resolve_entity_alias("Customer A", alias_idx) is None
    assert resolve_entity_alias("a major foundry", alias_idx) is None
    assert resolve_entity_alias("certain suppliers", alias_idx) is None
    assert resolve_entity_alias("Taiwan Semiconductor", alias_idx) == by_ticker["TSM"]
    assert resolve_entity_alias("NVIDIA Corporation", alias_idx) == by_ticker["NVDA"]

    # NVDA disclosing reliance on TSMC -> canonical upstream TSM -> downstream NVDA
    nvda_edges = extract_edges_from_chunk(
        chunk_id="acc_nvda#BUSINESS#0001",
        disclosing_issuer=by_ticker["NVDA"],
        accession_number="0001045810-26-000001",
        form_type="10-K",
        filed_at_utc=datetime(2026, 2, 26, tzinfo=UTC),
        chunk_text=(
            "We rely on TSMC for semiconductor foundry wafer fabrication of our GPUs. "
            "We also depend on TSMC for CoWoS advanced packaging capacity. "
            "We also compete with AMD in data center accelerators."
        ),
        alias_index=alias_idx,
    )
    rels = {(e.source_ticker, e.target_ticker, e.relation_type): e for e in nvda_edges}
    assert ("TSM", "NVDA", "MANUFACTURES_FOR") in rels
    assert ("TSM", "NVDA", "PACKAGING_PARTNER_OF") in rels
    assert rels[("TSM", "NVDA", "MANUFACTURES_FOR")].disclosing_cik == by_ticker["NVDA"].cik

    # Symmetric COMPETES_WITH enforces source_cik < target_cik regardless of who discloses
    amd_edges = extract_edges_from_chunk(
        chunk_id="acc_amd#BUSINESS#0001",
        disclosing_issuer=by_ticker["AMD"],
        accession_number="0000002488-26-000001",
        form_type="10-K",
        filed_at_utc=datetime(2026, 2, 20, tzinfo=UTC),
        chunk_text="Our primary competitors include NVIDIA in data center GPUs.",
        alias_index=alias_idx,
    )
    nvda_comp = next(e for e in nvda_edges if e.relation_type == "COMPETES_WITH")
    amd_comp = next(e for e in amd_edges if e.relation_type == "COMPETES_WITH")
    assert nvda_comp.source_cik < nvda_comp.target_cik
    assert (nvda_comp.source_cik, nvda_comp.target_cik) == (
        amd_comp.source_cik,
        amd_comp.target_cik,
    )


def test_graph_service_pit_traversal_concentration_and_shock_trace() -> None:
    issuers = load_universe(Path("config/universe.yaml"))
    by_ticker = {i.ticker: i for i in issuers}
    asml = by_ticker["ASML"]
    tsm = by_ticker["TSM"]
    nvda = by_ticker["NVDA"]
    aapl = by_ticker["AAPL"]

    t_2025 = datetime(2025, 4, 17, tzinfo=UTC)
    t_future = datetime(2026, 6, 1, tzinfo=UTC)

    edges = [
        SupplyChainEdge(
            edge_id=f"{asml.cik}:{tsm.cik}:EQUIPMENT_SUPPLIER_TO:acc_asml",
            source_cik=asml.cik,
            target_cik=tsm.cik,
            source_ticker="ASML",
            target_ticker="TSM",
            disclosing_cik=asml.cik,
            relation_type="EQUIPMENT_SUPPLIER_TO",
            source_accession="acc_asml",
            form_type="20-F",
            filed_at_utc=t_2025,
            source_chunk_id="acc_asml#BUSINESS#0001",
            evidence_span="ASML supplies EUV lithography systems to TSMC.",
        ),
        SupplyChainEdge(
            edge_id=f"{tsm.cik}:{nvda.cik}:MANUFACTURES_FOR:acc_nvda",
            source_cik=tsm.cik,
            target_cik=nvda.cik,
            source_ticker="TSM",
            target_ticker="NVDA",
            disclosing_cik=nvda.cik,
            relation_type="MANUFACTURES_FOR",
            source_accession="acc_nvda",
            form_type="10-K",
            filed_at_utc=t_2025,
            source_chunk_id="acc_nvda#RISK_FACTORS#0001",
            evidence_span="NVIDIA relies on TSMC for wafer fabrication.",
        ),
        SupplyChainEdge(
            edge_id=f"{tsm.cik}:{nvda.cik}:MANUFACTURES_FOR:acc_tsm",
            source_cik=tsm.cik,
            target_cik=nvda.cik,
            source_ticker="TSM",
            target_ticker="NVDA",
            disclosing_cik=tsm.cik,
            relation_type="MANUFACTURES_FOR",
            source_accession="acc_tsm",
            form_type="20-F",
            filed_at_utc=t_2025,
            source_chunk_id="acc_tsm#BUSINESS#0001",
            evidence_span="TSMC manufactures GPUs for NVIDIA.",
        ),
        SupplyChainEdge(
            edge_id=f"{tsm.cik}:{aapl.cik}:MANUFACTURES_FOR:acc_aapl_future",
            source_cik=tsm.cik,
            target_cik=aapl.cik,
            source_ticker="TSM",
            target_ticker="AAPL",
            disclosing_cik=aapl.cik,
            relation_type="MANUFACTURES_FOR",
            source_accession="acc_aapl_future",
            form_type="10-K",
            filed_at_utc=t_future,
            source_chunk_id="acc_aapl_future#RISK_FACTORS#0001",
            evidence_span="Apple relies on TSMC for custom silicon.",
        ),
    ]

    # PIT cutoff before t_future excludes AAPL edge
    pit_cutoff = datetime(2026, 1, 1, tzinfo=UTC)
    trav = traverse_supply_chain(edges, nvda.cik, pit_cutoff, max_hops=2)
    assert ["ASML", "TSM", "NVDA"] in trav.hop_paths
    assert trav.metrics.single_source_exposures[0].supplier_ticker == "TSM"
    assert len(trav.metrics.two_sided_corroborated_edge_ids) == 1
    assert trav.metrics.shared_suppliers == []

    # TSM sits between ASML and NVDA -> non-zero betweenness centrality
    tsm_metrics = compute_concentration_metrics(edges, tsm.cik, pit_cutoff)
    assert tsm_metrics.betweenness_centrality > 0.0

    # Shock trace from ASML reaches TSM (hop 1) and NVDA (hop 2), NOT future AAPL
    trace = build_shock_exposure_trace(
        edges, asml.cik, "ASML", pit_cutoff, shock_return_pct=-6.4, max_hops=2
    )
    impacted_tickers = {n.ticker: n.hop_distance for n in trace.impacted_nodes}
    assert impacted_tickers == {"TSM": 1, "NVDA": 2}
    assert "AAPL" not in impacted_tickers
