"""PIT-filtered Phase 2 supply-chain graph traversal, concentration, and shock tracing."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from sec_research_copilot.transform.graph_extractor import (
    EdgeKey,
    RelationType,
    SupplyChainEdge,
)

_DIRECTIONAL_RELATIONS: frozenset[RelationType] = frozenset({
    "SUPPLIES_TO",
    "MANUFACTURES_FOR",
    "EQUIPMENT_SUPPLIER_TO",
    "PACKAGING_PARTNER_OF",
})

_TICKER_REGION: dict[str, str] = {
    "TSM": "Taiwan",
    "ASML": "Europe",
}


def _cross_market_alignment_window(source_ticker: str, target_ticker: str) -> str:
    """Return explicit D+0 / D+1 / D+2 cross-market shock propagation alignment window."""
    src_reg = _TICKER_REGION.get(source_ticker.upper(), "US")
    tgt_reg = _TICKER_REGION.get(target_ticker.upper(), "US")
    if src_reg == tgt_reg:
        return "D+0 (Same-Session)"
    if "US" in (src_reg, tgt_reg) and "Taiwan" in (src_reg, tgt_reg):
        return "D+1 (US <-> Taiwan TZ)"
    if "US" in (src_reg, tgt_reg) and "Europe" in (src_reg, tgt_reg):
        return "D+1 (US <-> Europe TZ)"
    return "D+2 (Cross-Market)"


class SingleSourceExposure(BaseModel):
    """Single-supplier concentration within a directional relation type."""

    relation_type: RelationType
    supplier_cik: str
    supplier_ticker: str


class SharedSupplierPeer(BaseModel):
    """Peer issuer sharing an upstream supplier with the queried issuer."""

    supplier_cik: str
    supplier_ticker: str
    peer_cik: str
    peer_ticker: str


class ConcentrationMetrics(BaseModel):
    """Structural supply-chain bottleneck and centrality metrics."""

    root_cik: str
    in_degree: int
    out_degree: int
    competitor_count: int
    betweenness_centrality: float
    single_source_exposures: list[SingleSourceExposure] = Field(default_factory=list)
    shared_suppliers: list[SharedSupplierPeer] = Field(default_factory=list)
    two_sided_corroborated_edge_ids: list[str] = Field(default_factory=list)


class SupplyChainTraversalResult(BaseModel):
    """PIT-filtered 1-2 hop supply-chain neighborhood."""

    root_cik: str
    as_of_cutoff: datetime
    max_hops: int
    upstream_edges: list[SupplyChainEdge] = Field(default_factory=list)
    downstream_edges: list[SupplyChainEdge] = Field(default_factory=list)
    competitor_edges: list[SupplyChainEdge] = Field(default_factory=list)
    hop_paths: list[list[str]] = Field(default_factory=list)
    metrics: ConcentrationMetrics


class ShockImpactedNode(BaseModel):
    """Downstream or peer issuer exposed to a shocked node."""

    cik: str
    ticker: str
    hop_distance: int
    impact_role: Literal["DOWNSTREAM", "COMPETES_WITH"] = "DOWNSTREAM"
    market_alignment_window: str = "D+0 (Same-Session)"
    path_tickers: list[str]
    supporting_edges: list[SupplyChainEdge]


class ShockExposureTrace(BaseModel):
    """Payload for ``/api/v1/graph/{ticker}``, MCP, and A2A shock-tracing."""

    shocked_cik: str
    shocked_ticker: str
    as_of_cutoff: datetime
    shock_return_pct: float | None = None
    max_hops: int = 2
    impacted_nodes: list[ShockImpactedNode] = Field(default_factory=list)
    metrics: ConcentrationMetrics


def filter_edges_pit(
    edges: Sequence[SupplyChainEdge],
    as_of_cutoff: datetime | None = None,
) -> tuple[list[SupplyChainEdge], dict[EdgeKey, set[str]]]:
    """Filter edges by ``filed_at_utc <= cutoff``, preserving all disclosing provenance."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    pit_edges = [e for e in edges if e.filed_at_utc <= cutoff]

    corroborators: dict[EdgeKey, set[str]] = defaultdict(set)
    disclosures: dict[EdgeKey, set[tuple[str, str]]] = defaultdict(set)
    for edge in pit_edges:
        key = EdgeKey(
            source_cik=edge.source_cik,
            target_cik=edge.target_cik,
            relation_type=edge.relation_type,
        )
        corroborators[key].add(edge.disclosing_cik)
        disclosures[key].add((edge.disclosing_cik, edge.source_accession))

    annotated = [
        edge.model_copy(
            update={
                "corroborated": len(
                    corroborators[
                        EdgeKey(
                            source_cik=edge.source_cik,
                            target_cik=edge.target_cik,
                            relation_type=edge.relation_type,
                        )
                    ]
                )
                >= 2,
                "disclosure_count": len(
                    disclosures[
                        EdgeKey(
                            source_cik=edge.source_cik,
                            target_cik=edge.target_cik,
                            relation_type=edge.relation_type,
                        )
                    ]
                ),
            }
        )
        for edge in pit_edges
    ]
    return annotated, dict(corroborators)


def _partition_active_edges(
    edges: Sequence[SupplyChainEdge],
    root_cik: str,
    cutoff: datetime,
) -> tuple[
    list[SupplyChainEdge],
    list[SupplyChainEdge],
    list[SupplyChainEdge],
    Mapping[EdgeKey, set[str]],
]:
    active_edges, corroborators = filter_edges_pit(edges, cutoff)
    dir_edges = [e for e in active_edges if e.relation_type in _DIRECTIONAL_RELATIONS]
    comp_edges = [
        e
        for e in active_edges
        if e.relation_type == "COMPETES_WITH"
        and root_cik in (e.source_cik, e.target_cik)
    ]
    return active_edges, dir_edges, comp_edges, corroborators


def _compute_betweenness_centrality(
    nodes: set[str],
    adj: dict[str, set[str]],
    target_node: str,
) -> float:
    """Compute normalized unweighted directed betweenness centrality for ``target_node``."""
    if len(nodes) < 3 or target_node not in nodes:
        return 0.0

    cb: dict[str, float] = dict.fromkeys(nodes, 0.0)
    for s in nodes:
        stack: list[str] = []
        pred: dict[str, list[str]] = {w: [] for w in nodes}
        sigma: dict[str, float] = dict.fromkeys(nodes, 0.0)
        sigma[s] = 1.0
        dist: dict[str, int] = dict.fromkeys(nodes, -1)
        dist[s] = 0
        queue: deque[str] = deque([s])

        while queue:
            v = queue.popleft()
            stack.append(v)
            for w in adj.get(v, ()):
                if dist[w] < 0:
                    queue.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)

        delta: dict[str, float] = dict.fromkeys(nodes, 0.0)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]

    n = len(nodes)
    norm = 1.0 / ((n - 1) * (n - 2))
    return round(cb[target_node] * norm, 6)


def _compute_metrics_from_partition(
    *,
    root_cik: str,
    active_edges: Sequence[SupplyChainEdge],
    dir_edges: Sequence[SupplyChainEdge],
    comp_edges: Sequence[SupplyChainEdge],
    corroborators: Mapping[EdgeKey, set[str]],
) -> ConcentrationMetrics:
    incoming = [e for e in dir_edges if e.target_cik == root_cik]
    outgoing = [e for e in dir_edges if e.source_cik == root_cik]

    by_rel_suppliers: dict[RelationType, dict[str, str]] = defaultdict(dict)
    for e in incoming:
        by_rel_suppliers[e.relation_type][e.source_cik] = e.source_ticker

    single_sources = [
        SingleSourceExposure(
            relation_type=rel,
            supplier_cik=next(iter(sups.keys())),
            supplier_ticker=next(iter(sups.values())),
        )
        for rel, sups in sorted(by_rel_suppliers.items())
        if len(sups) == 1
    ]

    root_suppliers = {e.source_cik: e.source_ticker for e in incoming}
    shared_peers: list[SharedSupplierPeer] = []
    seen_shared: set[tuple[str, str]] = set()
    for e in dir_edges:
        if e.source_cik in root_suppliers and e.target_cik != root_cik:
            pair = (e.source_cik, e.target_cik)
            if pair not in seen_shared:
                seen_shared.add(pair)
                shared_peers.append(
                    SharedSupplierPeer(
                        supplier_cik=e.source_cik,
                        supplier_ticker=e.source_ticker,
                        peer_cik=e.target_cik,
                        peer_ticker=e.target_ticker,
                    )
                )

    seen_corr_keys: set[EdgeKey] = set()
    two_sided: list[str] = []
    for e in active_edges:
        if root_cik not in (e.source_cik, e.target_cik):
            continue
        k = EdgeKey(
            source_cik=e.source_cik,
            target_cik=e.target_cik,
            relation_type=e.relation_type,
        )
        if k not in seen_corr_keys and len(corroborators.get(k, set())) >= 2:
            seen_corr_keys.add(k)
            two_sided.append(e.edge_id)

    nodes: set[str] = {root_cik}
    adj: dict[str, set[str]] = defaultdict(set)
    for e in dir_edges:
        nodes.add(e.source_cik)
        nodes.add(e.target_cik)
        adj[e.source_cik].add(e.target_cik)

    return ConcentrationMetrics(
        root_cik=root_cik,
        in_degree=len({e.source_cik for e in incoming}),
        out_degree=len({e.target_cik for e in outgoing}),
        competitor_count=len(
            {
                e.target_cik if e.source_cik == root_cik else e.source_cik
                for e in comp_edges
            }
        ),
        betweenness_centrality=_compute_betweenness_centrality(nodes, adj, root_cik),
        single_source_exposures=single_sources,
        shared_suppliers=shared_peers,
        two_sided_corroborated_edge_ids=sorted(two_sided),
    )


def compute_concentration_metrics(
    edges: Sequence[SupplyChainEdge],
    root_cik: str,
    as_of_cutoff: datetime | None = None,
) -> ConcentrationMetrics:
    """Compute bottleneck, shared-supplier, corroboration, and centrality metrics."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    active_edges, dir_edges, comp_edges, corroborators = _partition_active_edges(
        edges, root_cik, cutoff
    )
    return _compute_metrics_from_partition(
        root_cik=root_cik,
        active_edges=active_edges,
        dir_edges=dir_edges,
        comp_edges=comp_edges,
        corroborators=corroborators,
    )


def traverse_supply_chain(
    edges: Sequence[SupplyChainEdge],
    root_cik: str,
    as_of_cutoff: datetime | None = None,
    *,
    max_hops: int = 2,
) -> SupplyChainTraversalResult:
    """Run PIT-filtered 1-2 hop upstream/downstream/competitor traversal."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    active_edges, dir_edges, comp_edges, corroborators = _partition_active_edges(
        edges, root_cik, cutoff
    )

    upstream_edges: list[SupplyChainEdge] = []
    downstream_edges: list[SupplyChainEdge] = []
    hop_paths: list[list[str]] = []

    up_visited: set[str] = {root_cik}
    up_frontier: deque[tuple[str, int, list[str]]] = deque([(root_cik, 0, [])])
    while up_frontier:
        curr, hop, path = up_frontier.popleft()
        if hop >= max_hops:
            continue
        for e in dir_edges:
            if e.target_cik == curr:
                upstream_edges.append(e)
                new_path = [e.source_ticker, *(path or [e.target_ticker])]
                hop_paths.append(new_path)
                if e.source_cik not in up_visited:
                    up_visited.add(e.source_cik)
                    up_frontier.append((e.source_cik, hop + 1, new_path))

    down_visited: set[str] = {root_cik}
    down_frontier: deque[tuple[str, int, list[str]]] = deque([(root_cik, 0, [])])
    while down_frontier:
        curr, hop, path = down_frontier.popleft()
        if hop >= max_hops:
            continue
        for e in dir_edges:
            if e.source_cik == curr:
                downstream_edges.append(e)
                new_path = [*(path or [e.source_ticker]), e.target_ticker]
                hop_paths.append(new_path)
                if e.target_cik not in down_visited:
                    down_visited.add(e.target_cik)
                    down_frontier.append((e.target_cik, hop + 1, new_path))

    metrics = _compute_metrics_from_partition(
        root_cik=root_cik,
        active_edges=active_edges,
        dir_edges=dir_edges,
        comp_edges=comp_edges,
        corroborators=corroborators,
    )
    return SupplyChainTraversalResult(
        root_cik=root_cik,
        as_of_cutoff=cutoff,
        max_hops=max_hops,
        upstream_edges=upstream_edges,
        downstream_edges=downstream_edges,
        competitor_edges=comp_edges,
        hop_paths=hop_paths,
        metrics=metrics,
    )


def build_shock_exposure_trace(
    edges: Sequence[SupplyChainEdge],
    shocked_cik: str,
    shocked_ticker: str,
    as_of_cutoff: datetime | None = None,
    *,
    shock_return_pct: float | None = None,
    max_hops: int = 2,
) -> ShockExposureTrace:
    """Trace downstream supply-chain and ``COMPETES_WITH`` peer exposure from a shocked issuer."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    active_edges, dir_edges, comp_edges, corroborators = _partition_active_edges(
        edges, shocked_cik, cutoff
    )

    impacted: list[ShockImpactedNode] = []
    visited: set[str] = {shocked_cik}
    queue: deque[tuple[str, int, list[str], list[SupplyChainEdge]]] = deque(
        [(shocked_cik, 0, [shocked_ticker], [])]
    )

    while queue:
        curr, hop, path_tickers, path_edges = queue.popleft()
        if hop >= max_hops:
            continue
        for e in dir_edges:
            if e.source_cik == curr and e.target_cik not in visited:
                visited.add(e.target_cik)
                next_tickers = [*path_tickers, e.target_ticker]
                next_edges = [*path_edges, e]
                impacted.append(
                    ShockImpactedNode(
                        cik=e.target_cik,
                        ticker=e.target_ticker,
                        hop_distance=hop + 1,
                        impact_role="DOWNSTREAM",
                        market_alignment_window=_cross_market_alignment_window(
                            shocked_ticker, e.target_ticker
                        ),
                        path_tickers=next_tickers,
                        supporting_edges=next_edges,
                    )
                )
                queue.append((e.target_cik, hop + 1, next_tickers, next_edges))

    # Include COMPETES_WITH peers (e.g. shared-supplier / competitive read-through)
    for e in comp_edges:
        peer_cik = e.target_cik if e.source_cik == shocked_cik else e.source_cik
        peer_ticker = e.target_ticker if e.source_cik == shocked_cik else e.source_ticker
        if peer_cik not in visited:
            visited.add(peer_cik)
            impacted.append(
                ShockImpactedNode(
                    cik=peer_cik,
                    ticker=peer_ticker,
                    hop_distance=1,
                    impact_role="COMPETES_WITH",
                    market_alignment_window=_cross_market_alignment_window(
                        shocked_ticker, peer_ticker
                    ),
                    path_tickers=[shocked_ticker, peer_ticker],
                    supporting_edges=[e],
                )
            )

    metrics = _compute_metrics_from_partition(
        root_cik=shocked_cik,
        active_edges=active_edges,
        dir_edges=dir_edges,
        comp_edges=comp_edges,
        corroborators=corroborators,
    )
    return ShockExposureTrace(
        shocked_cik=shocked_cik,
        shocked_ticker=shocked_ticker,
        as_of_cutoff=cutoff,
        shock_return_pct=shock_return_pct,
        max_hops=max_hops,
        impacted_nodes=impacted,
        metrics=metrics,
    )
