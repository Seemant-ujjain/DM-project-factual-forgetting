"""Node-level (G1/G2) features that notebook 03 did not compute, and the fact-level table."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def approximate_betweenness(facts: pd.DataFrame, k: int, seed: int) -> pd.Series:
    """Sampled betweenness on the undirected simple entity graph.

    Exact betweenness on 59K nodes is too slow in NetworkX; k pivot samples give a
    good ranking. Isolated / literal-only nodes get 0.
    """
    ent = facts.loc[facts["object_type"].eq("entity"), ["subject_qid", "object_qid"]]
    G = nx.Graph()
    G.add_edges_from(ent.itertuples(index=False, name=None))
    k = min(k, G.number_of_nodes())
    bc = nx.betweenness_centrality(G, k=k, normalized=True, seed=seed)
    return pd.Series(bc, name="betweenness")


def fact_node_features(facts: pd.DataFrame, node_features: pd.DataFrame) -> pd.DataFrame:
    """G1 + G2 features of each fact's subject and object (one row per edge_id).

    "obj" means the ANSWER entity (FACTPROP's popularity = in-degree of the answer) and "subj"
    the entity asked about; for rows stored backwards these are swapped (orientation columns).
    Literal facts have no object node: object features are 0 and is_literal = 1.
    Uses log1p for heavy-tailed counts.
    """
    nf = node_features
    cols = {"in_degree": "in_deg", "out_degree": "out_deg", "pagerank": "pagerank",
            "betweenness": "betweenness"}
    cols = {k: v for k, v in cols.items() if k in nf.columns}
    out = pd.DataFrame({"edge_id": facts["edge_id"].to_numpy()})
    oriented = "ask_qid" in facts.columns
    for role, qcol in [("subj", "ask_qid" if oriented else "subject_qid"),
                       ("obj", "answer_qid" if oriented else "object_qid")]:
        q = facts[qcol].where(facts["object_type"].eq("entity") | (role == "subj"))
        for src, short in cols.items():
            out[f"{role}_{short}"] = q.map(nf[src]).fillna(0).to_numpy(dtype=float)
    for c in [c for c in out.columns if c.endswith("_deg")]:
        out["log_" + c] = np.log1p(out[c])
    # Stored FACTPROP degrees (computed by FACTPROP on the full graph)
    for c in ["original_subject_forward_out_degree", "original_object_forward_in_degree"]:
        if c in facts.columns:
            out["log_" + c] = np.log1p(facts[c].to_numpy(dtype=float))
    out["is_literal"] = (~facts["object_type"].eq("entity")).astype(int).to_numpy()
    out["relation"] = facts["relation"].to_numpy()
    if "construction_confidence" in facts.columns:
        out["construction_confidence"] = facts["construction_confidence"].to_numpy(dtype=float)
    return out
