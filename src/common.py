"""Paths, configuration and loaders shared by notebooks 04-08 and the update script."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def find_root(start: Path | None = None) -> Path:
    """Project root = first folder (upwards) that contains both notebooks/ and src/."""
    start = Path.cwd() if start is None else Path(start)
    for p in [start, *start.parents]:
        if (p / "notebooks").is_dir() and (p / "src").is_dir():
            return p
    raise FileNotFoundError("Project root not found: start the kernel inside the repository.")


ROOT = find_root(Path(__file__).resolve().parent)
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "outputs" / "reports"
FIGURES = ROOT / "outputs" / "figures"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"
UPDATES = DATA / "updates"          # one folder per LoRA update with its labels and logs


def load_config(path: Path | None = None) -> dict:
    path = ROOT / "configs" / "experiment.yaml" if path is None else Path(path)
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_facts() -> pd.DataFrame:
    """Final factual table from notebook 02 (247,015 rows on the real data)."""
    facts = pd.read_parquet(DATA / "factprop_cleaned.parquet")
    facts["is_entity"] = facts["object_type"].eq("entity")
    orient = DATA / "fact_orientation.parquet"          # written by notebook 04
    if orient.exists():
        facts = facts.merge(pd.read_parquet(orient), on="edge_id", how="left", validate="one_to_one")
    return facts


def load_node_labels() -> pd.DataFrame:
    labels = pd.read_parquet(DATA / "factprop_node_labels.parquet").set_index("qid")
    labels["aliases"] = labels["aliases"].map(lambda a: [] if a is None else list(a))
    return labels


def load_node_features() -> pd.DataFrame:
    """Node features from notebook 03, plus betweenness if notebook 04 has added it."""
    ext = DATA / "factprop_node_features_ext.parquet"
    path = ext if ext.exists() else DATA / "factprop_node_features.parquet"
    return pd.read_parquet(path).set_index("qid")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def question_flags(facts: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Facts we must not ask or score. Each column is one reason (True = excluded).

    - blank_question
    - multiple_answer_question: the same normalized question has more than one distinct answer
    - missing_answer: no object label (all `literal` facts in the real data have None)
    - low_confidence: construction_confidence below targets.min_construction_confidence
    - excluded_relation: listed in targets.eval_exclude_relations
    - question_without_entity: the question does not name its entity ("Who is the CEO of the
      company?"); only when the orientation columns are loaded (src/data/orientation.py)
    """
    def norm(v):
        return " ".join(str(v).casefold().split()) if isinstance(v, str) else ""

    tc = (cfg or {}).get("targets", {})
    q = facts["question"].map(norm)
    key = np.where(facts["is_entity"], "e:" + facts["object_qid"].astype(str),
                   "l:" + facts["object_node_label"].map(norm))
    n_answers = pd.Series(key, index=facts.index).groupby(q).transform("nunique")
    label = facts["object_node_label"]
    return pd.DataFrame({
        "blank_question": q.eq(""),
        "multiple_answer_question": q.ne("") & n_answers.gt(1),
        "missing_answer": label.isna() | label.astype(str).str.strip().eq(""),
        "low_confidence": facts["construction_confidence"].astype(float)
                          < tc.get("min_construction_confidence", 0.0),
        "excluded_relation": facts["relation"].isin(tc.get("eval_exclude_relations", []) or []),
        "question_without_entity": ~facts["ask_in_question"].fillna(True).astype(bool)
                                   if "ask_in_question" in facts.columns else False,
    }, index=facts.index)


def display_labels(facts: pd.DataFrame) -> pd.Series:
    """Most common surface name of each QID in the original rows.

    Canonical labels from notebook 02 are the longest name ("Federal Republic of Germany");
    questions and models use the common one ("Germany"). Used for counterfactual answers,
    paraphrase subjects and as an extra accepted answer.
    """
    parts = [facts[["subject_qid", "representative_subject"]].set_axis(["qid", "name"], axis=1)]
    ent = facts[facts["object_type"].eq("entity")]
    parts.append(ent[["object_qid", "representative_object_label"]].set_axis(["qid", "name"], axis=1))
    names = pd.concat(parts).dropna()
    names = names[names["name"].astype(str).str.strip().ne("")]
    counts = names.groupby(["qid", "name"]).size().rename("n").reset_index()
    counts = counts.sort_values(["qid", "n", "name"], ascending=[True, False, True])
    return counts.drop_duplicates("qid").set_index("qid")["name"]
