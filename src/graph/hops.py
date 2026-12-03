"""Hop distances between facts and update targets, plus pair-level (G3) features.

Distance convention (used everywhere in the project):
    - Graph distances are measured on the UNDIRECTED simple view of the entity graph.
    - dist(node) = BFS distance from the nearest endpoint of the target triple.
    - hop(fact)  = 1 + min(dist(subject), dist(object)) for entity facts,
                   1 + dist(subject)                     for literal facts.
    So hop 1 = the fact shares an entity with the target.
    - Hub nodes (in-degree above a threshold) are never expanded: they receive a distance,
      and facts touching them get a hop, but BFS does not pass THROUGH them. This stops a
      node like Q30 (USA, in-degree 13k) from putting the whole graph within 2 hops.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def build_adjacency(facts: pd.DataFrame) -> dict[str, set[str]]:
    """Undirected simple adjacency over entity edges (parallel relations collapse)."""
    ent = facts.loc[facts["object_type"].eq("entity"), ["subject_qid", "object_qid"]]
    adj: dict[str, set[str]] = {}
    for s, o in ent.itertuples(index=False):
        adj.setdefault(s, set()).add(o)
        adj.setdefault(o, set()).add(s)
    # literal-only subjects still need an entry
    for s in facts["subject_qid"].unique():
        adj.setdefault(s, set())
    return adj


def hub_set(node_features: pd.DataFrame, threshold: int | None) -> set[str]:
    if threshold is None:
        return set()
    return set(node_features.index[node_features["in_degree"] > threshold])


def bfs_distances(adj: dict[str, set[str]], sources, max_depth: int,
                  blocked: set[str] = frozenset()) -> dict[str, int]:
    """Multi-source BFS. Blocked nodes get a distance but are not expanded."""
    dist = {s: 0 for s in sources if s in adj}
    queue = deque(dist)
    while queue:
        u = queue.popleft()
        d = dist[u]
        if d >= max_depth or u in blocked:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = d + 1
                queue.append(v)
    return dist


def fact_hops(facts: pd.DataFrame, dist: dict[str, int], max_hop: int) -> pd.Series:
    """Hop of every fact w.r.t. one target (NaN if farther than max_hop)."""
    ds = facts["subject_qid"].map(dist)
    do = facts["object_qid"].map(dist).where(facts["object_type"].eq("entity"))
    hop = np.fmin(ds.to_numpy(dtype=float), do.to_numpy(dtype=float)) + 1
    hop = pd.Series(hop, index=facts.index)
    return hop.where(hop <= max_hop)


def target_hops(facts, adj, target_row, max_hop, blocked=frozenset()) -> pd.Series:
    sources = [target_row["subject_qid"]]
    if target_row["object_type"] == "entity":
        sources.append(target_row["object_qid"])
    # depth max_hop-1 is enough: a node at distance max_hop-1 gives hop max_hop
    dist = bfs_distances(adj, sources, max_hop - 1, blocked)
    return fact_hops(facts, dist, max_hop)


def hop_histogram(facts, adj, target_rows: pd.DataFrame, max_hop: int,
                  blocked=frozenset()) -> pd.DataFrame:
    """Rows = targets, columns = hop 1..max_hop, values = number of facts at that hop."""
    rows = {}
    for _, t in target_rows.iterrows():
        h = target_hops(facts, adj, t, max_hop, blocked)
        h = h[facts["edge_id"].ne(t["edge_id"])]
        rows[t["edge_id"]] = h.value_counts().reindex(range(1, max_hop + 1), fill_value=0)
    out = pd.DataFrame(rows).T
    out.columns = [f"hop_{c}" for c in out.columns]
    out["beyond"] = len(facts) - 1 - out.sum(axis=1)
    return out


# --------------------------------------------------------------------------- pair features

def _endpoint_neighbors(adj, s, o, is_entity) -> set[str]:
    nb = set(adj.get(s, ()))
    if is_entity:
        nb |= adj.get(o, set())
    return nb


def pair_features(pairs: pd.DataFrame, facts_by_id: pd.DataFrame, adj,
                  node_features: pd.DataFrame) -> pd.DataFrame:
    """G3 features for (target, fact) pairs.

    pairs: columns update_id, target_edge_id, edge_id, hop
    facts_by_id: facts indexed by edge_id
    Uses only the ORIGINAL graph and the identity of the target: no model outputs.
    """
    out = []
    cache: dict = {}
    indeg = node_features["in_degree"]
    for r in pairs.itertuples(index=False):
        t = facts_by_id.loc[r.target_edge_id]
        f = facts_by_id.loc[r.edge_id]
        if r.target_edge_id not in cache:
            t_nodes = {t["subject_qid"]} | ({t["object_qid"]} if t["is_entity"] else set())
            cache[r.target_edge_id] = (
                t_nodes,
                _endpoint_neighbors(adj, t["subject_qid"], t["object_qid"], t["is_entity"]),
            )
        t_nodes, t_nb = cache[r.target_edge_id]
        f_nodes = {f["subject_qid"]} | ({f["object_qid"]} if f["is_entity"] else set())
        f_nb = _endpoint_neighbors(adj, f["subject_qid"], f["object_qid"], f["is_entity"])
        shared = len(t_nb & f_nb)
        union = len(t_nb | f_nb)
        out.append({
            "update_id": r.update_id,
            "edge_id": r.edge_id,
            "hop": r.hop,
            "same_relation": int(f["relation"] == t["relation"]),
            "same_subject": int(f["subject_qid"] == t["subject_qid"]),
            "shares_target_object": int(t["is_entity"] and t["object_qid"] in f_nodes),
            "shares_any_endpoint": int(bool(t_nodes & f_nodes)),
            "shared_neighbor_count": shared,
            "neighbor_jaccard": shared / union if union else 0.0,
            "target_object_in_degree": float(indeg.get(t["object_qid"], 0)) if t["is_entity"] else 0.0,
            "target_subject_out_degree": float(node_features["out_degree"].get(t["subject_qid"], 0)),
        })
    return pd.DataFrame(out)
