"""Classifiers, grouped evaluation and interpretation helpers (notebooks 07-08)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Feature groups, added incrementally (Table 2 of the progress report).
FEATURE_GROUPS = {
    "G1_degree": ["log_obj_in_deg", "log_subj_out_deg", "log_subj_in_deg", "log_obj_out_deg",
                  "log_original_object_forward_in_degree", "log_original_subject_forward_out_degree",
                  "is_literal"],
    "G2_centrality": ["subj_pagerank", "obj_pagerank", "subj_betweenness", "obj_betweenness"],
    "G3_update_relation": ["hop", "same_relation", "same_subject", "shares_target_object",
                           "shares_any_endpoint", "shared_neighbor_count", "neighbor_jaccard",
                           "log_target_object_in_degree", "log_target_subject_out_degree"],
    "M0_confidence": ["gold_logprob"],
    "G4_construction": ["construction_confidence"],
}

SINGLE_FEATURE_BASELINES = {
    "object in-degree only": "log_obj_in_deg",     # FACTPROP's popularity heuristic
    "PageRank only": "obj_pagerank",
    "hop only (closer = riskier)": "neg_hop",
}


def incremental_sets(available: list[str], include_optional=("M0_confidence", "G4_construction")):
    """[('G1', cols), ('G1+G2', cols), ...] restricted to columns that exist."""
    sets, cols, name = [], [], []
    for g, fs in FEATURE_GROUPS.items():
        fs = [f for f in fs if f in available]
        if not fs:
            continue
        cols = cols + fs
        name = name + [g.split("_")[0]]
        sets.append(("+".join(name), list(cols)))
    return sets


def make_models(seed: int) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        "random_forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    }


RF_GRID = [{"max_depth": d, "min_samples_leaf": m, "max_features": f}
           for d in [None, 8] for m in [1, 5, 20] for f in ["sqrt", 0.5]]


def split_updates(df: pd.DataFrame, test_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole updates. Returns boolean masks (train, test)."""
    ups = np.array(sorted(df["update_id"].unique()))
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(test_fraction * len(ups))))
    test_ups = set(rng.choice(ups, size=n_test, replace=False))
    test = df["update_id"].isin(test_ups).to_numpy()
    return ~test, test


def grouped_oof(model, X, y, groups, n_splits, seed) -> np.ndarray:
    """Out-of-fold probabilities with folds grouped by update."""
    n_splits = min(n_splits, len(np.unique(groups)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, va in cv.split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def best_f1_threshold(y, p) -> float:
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    f1s = [f1_score(y, p >= t, zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f1s))])


def metrics(y, p, threshold) -> dict:
    yhat = p >= threshold
    has_both = len(np.unique(y)) == 2
    return {
        "prevalence": float(np.mean(y)),
        "PR_AUC": average_precision_score(y, p) if has_both else np.nan,
        "PR_AUC_retained": average_precision_score(1 - y, -p) if has_both else np.nan,
        "ROC_AUC": roc_auc_score(y, p) if has_both else np.nan,
        "F1": f1_score(y, yhat, zero_division=0),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "brier": brier_score_loss(y, np.clip(p, 0, 1)) if p.min() >= 0 and p.max() <= 1 else np.nan,
        "threshold": threshold,
    }


def cluster_bootstrap(y, p, groups, metric_fn, rounds=1000, seed=0) -> tuple[float, float]:
    """95% CI resampling whole updates (rows within an update are not independent)."""
    rng = np.random.default_rng(seed)
    ups = np.unique(groups)
    idx_by = {u: np.where(groups == u)[0] for u in ups}
    vals = []
    for _ in range(rounds):
        pick = rng.choice(ups, size=len(ups), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric_fn(y[idx], p[idx]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)
