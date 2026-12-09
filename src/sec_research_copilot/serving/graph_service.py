"""PIT-filtered Phase 2 supply-chain graph traversal, concentration, and shock tracing."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from sec_research_copilot.transform.graph_extractor import RelationType, SupplyChainEdge

_DIRECTIONAL_RELATIONS: frozenset[RelationType] = frozenset({
    "SUPPLIES_TO",
    "MANUFACTURES_FOR",
    "EQUIPMENT_SUPPLIER_TO",
    "PACKAGING_PARTNER_OF",
})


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
) -> tuple[list[SupplyChainEdge], dict[tuple[str, str, RelationType], set[str]]]:
    """Filter edges by ``filed_at_utc <= cutoff`` and track two-sided corroboration."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    pit_edges = [e for e in edges if e.filed_at_utc <= cutoff]

    corroborators: dict[tuple[str, str, RelationType], set[str]] = defaultdict(set)
    latest_by_key: dict[tuple[str, str, RelationType], SupplyChainEdge] = {}

    for edge in pit_edges:
        key = (edge.source_cik, edge.target_cik, edge.relation_type)
        corroborators[key].add(edge.disclosing_cik)
        prev = latest_by_key.get(key)
        if prev is None or (edge.filed_at_utc, edge.source_accession) > (
            prev.filed_at_utc,
            prev.source_accession,
        ):
            latest_by_key[key] = edge

    return list(latest_by_key.values()), dict(corroborators)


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


def compute_concentration_metrics(
    edges: Sequence[SupplyChainEdge],
    root_cik: str,
    as_of_cutoff: datetime | None = None,
) -> ConcentrationMetrics:
    """Compute bottleneck, shared-supplier, corroboration, and centrality metrics."""
    active_edges, corroborators = filter_edges_pit(edges, as_of_cutoff)
    dir_edges = [e for e in active_edges if e.relation_type in _DIRECTIONAL_RELATIONS]
    comp_edges = [
        e
        for e in active_edges
        if e.relation_type == "COMPETES_WITH"
        and root_cik in (e.source_cik, e.target_cik)
    ]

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

    two_sided = [
        e.edge_id
        for e in active_edges
        if root_cik in (e.source_cik, e.target_cik)
        and len(corroborators.get((e.source_cik, e.target_cik, e.relation_type), set())) >= 2
    ]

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
        competitor_count=len(comp_edges),
        betweenness_centrality=_compute_betweenness_centrality(nodes, adj, root_cik),
        single_source_exposures=single_sources,
        shared_suppliers=shared_peers,
        two_sided_corroborated_edge_ids=sorted(two_sided),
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
    active_edges, _ = filter_edges_pit(edges, cutoff)
    dir_edges = [e for e in active_edges if e.relation_type in _DIRECTIONAL_RELATIONS]
    comp_edges = [
        e
        for e in active_edges
        if e.relation_type == "COMPETES_WITH"
        and root_cik in (e.source_cik, e.target_cik)
    ]

    upstream_edges: list[SupplyChainEdge] = []
    downstream_edges: list[SupplyChainEdge] = []
    hop_paths: list[list[str]] = []

    # Upstream BFS (target -> source)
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

    # Downstream BFS (source -> target)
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

    metrics = compute_concentration_metrics(edges, root_cik, cutoff)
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
    """Trace downstream supply-chain exposure from a shocked upstream issuer."""
    cutoff = as_of_cutoff or datetime.now(tz=UTC)
    active_edges, _ = filter_edges_pit(edges, cutoff)
    dir_edges = [e for e in active_edges if e.relation_type in _DIRECTIONAL_RELATIONS]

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
                        path_tickers=next_tickers,
                        supporting_edges=next_edges,
                    )
                )
                queue.append((e.target_cik, hop + 1, next_tickers, next_edges))

    metrics = compute_concentration_metrics(edges, shocked_cik, cutoff)
    return ShockExposureTrace(
        shocked_cik=shocked_cik,
        shocked_ticker=shocked_ticker,
        as_of_cutoff=cutoff,
        shock_return_pct=shock_return_pct,
        max_hops=max_hops,
        impacted_nodes=impacted,
        metrics=metrics,
    )
