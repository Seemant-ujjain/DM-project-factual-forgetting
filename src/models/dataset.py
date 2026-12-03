"""Join forgetting labels with pre-computed features -> modeling table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import DATA


def build_modeling_table(valid_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (table, excluded_updates).

    Features come from files written BEFORE any update was run (notebooks 04-05),
    so they cannot leak the outcome.
    """
    labels = pd.read_parquet(DATA / "labels.parquet")
    pair = pd.read_parquet(DATA / "pair_features.parquet")
    fact = pd.read_parquet(DATA / "fact_features.parquet")
    cache = pd.read_parquet(DATA / "baseline_cache.parquet")
    cache = cache[["edge_id", "gold_logprob"]] if "gold_logprob" in cache.columns else None

    excluded = (labels.groupby("update_id")[["edit_learned", "control_flag"]]
                .first().query("not edit_learned or control_flag").reset_index())
    if valid_only:
        labels = labels[labels["edit_learned"] & ~labels["control_flag"]]

    df = labels.merge(pair.drop(columns=["hop"]), on=["update_id", "edge_id"], how="left",
                      validate="one_to_one")
    df = df.merge(fact, on="edge_id", how="left", validate="many_to_one")
    if cache is not None:
        df = df.merge(cache, on="edge_id", how="left", validate="many_to_one")
    df["neg_hop"] = -df["hop"]
    df["log_target_object_in_degree"] = np.log1p(df["target_object_in_degree"])
    df["log_target_subject_out_degree"] = np.log1p(df["target_subject_out_degree"])
    df["obj_pop_bin"] = pd.qcut(df["log_obj_in_deg"].rank(method="first"), 3,
                                labels=["low", "mid", "high"])
    return df.reset_index(drop=True), excluded
