"""Which entity a FACTPROP question asks about, and which one is the answer.

Findings on the cleaned table (247,015 facts) that this module handles:

1. About 8% of entity rows are stored backwards relative to their question:
       BirthPlace  Tryavna -> Mihail Gerdzhikov   "Where was Mihail Gerdzhikov born?"
   The question names the OBJECT and its answer is the SUBJECT. Scoring against the stored
   object would mark every correct answer wrong. Such rows are oriented: answer = subject.
   The graph edge is the same either way, so hop distances do not change.

2. About 6% of questions do not name their own entity ("Who is the CEO of the company?").
   They cannot be answered and are excluded from evaluation (flag `question_without_entity`).

3. Some rows ask the inverse relation ("Who was born in Kowloon?"). They are valid
   question/answer pairs for evaluation, but paraphrase templates would be wrong for them, so
   update TARGETS (and counterfactual objects) come only from rows whose question matches the
   relation's normal wording (TARGET_QUESTION_PATTERNS).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.experiments.qa_eval import normalize

# Normal wording per relation (lower-cased question). A target must match its relation's pattern.
TARGET_QUESTION_PATTERNS = {
    "BirthPlace": r"^(where|in (which|what) (city|town|place)) was .+ born\??$",
    "CurrentEmployer": r"(who|which (organization|company|institution|university)) (currently )?employs"
                       r"|current employer|^where does .+ (currently )?work\??$",
    "HeadquartersCity": r"^(what|which|in (which|what)) city .*headquartered|^where is .+ headquartered\??$",
    "AlmaMaterPrimary": r"^(where|what|which) .*(attend|study|studied|alma mater|graduate from)\b",
    "NationalityPrimary": r"nationality",
    "HeadquartersCountry": r"country .*headquartered|headquartered .*country",
    "ParentOrganization": r"parent (organization|company)",
    "CountryOfCity": r"^(what|which|in (which|what)) country is .+ (in|located in)\??$",
    "FoundedByPrimary": r"^who (founded|established)\b",
    "AuthorOfWorkPrimary": r"^who (wrote|authored)\b",
    "ChiefExecutiveOfficerCurrent": r"\b(ceo|chief executive)\b",
    "LanguageOfWorkPrimary": r"^(in )?(what|which) language .*(written|sung|published)",
    "PublisherPrimary": r"^(who|which company|what company) (published|publishes)\b",
    "StockExchangePrimary": r"stock exchange",
    "CountryOfIncorporation": r"incorporated",
    "DevelopedByPrimary": r"^(who|which company|what company) developed\b",
    "ManufacturedByPrimary": r"^(who|which company|what company) (manufactures|manufactured|makes|made)\b",
}
# Words that make a question ambiguous or time-dependent ("What OTHER university ...").
HEDGE_WORDS = r"\b(other|another|before|after|also|first|originally|formerly|previously|second|later)\b"
# Object labels that are not real entities of their relation.
GENERIC_LABELS = {"private", "public", "none", "unknown", "self employed", "freelance", "independent",
                  "bio", "various", "n a", "na", "company", "organization", "government",
                  "academy", "university", "college", "school", "high school", "institute", "museum",
                  "hospital", "church", "club", "team", "party", "city", "town", "village", "state",
                  "county", "province", "country", "corporation", "foundation", "group", "agency",
                  "ministry", "department", "council", "board", "studio", "label", "publisher"}


def _name_sets(qids, labels, display) -> dict[str, set[str]]:
    out = {}
    for q in qids:
        names = set()
        if q in labels.index:
            names.add(labels.at[q, "label"])
            names.update(labels.at[q, "aliases"])
        if q in display.index:
            names.add(display[q])
        out[q] = {n for n in (normalize(x) for x in names if isinstance(x, str)) if len(n) >= 3}
    return out


def _mentions(names: set[str], text: str) -> bool:
    padded = f" {text} "
    return any(f" {n} " in padded for n in names)


def orient_facts(facts: pd.DataFrame, labels: pd.DataFrame, display: pd.Series) -> pd.DataFrame:
    """One row per edge_id with: reversed, ask_qid, answer_qid, answer_label, ask_in_question,
    target_eligible. Takes ~1-2 minutes on the full table; notebook 04 caches the result."""
    nq = facts["question"].fillna("").map(normalize)
    rep_subj = facts["representative_subject"].fillna("").map(normalize)
    is_ent = facts["object_type"].eq("entity").to_numpy()
    names = _name_sets(pd.unique(pd.concat([facts["subject_qid"], facts["object_qid"].dropna()])),
                       labels, display)

    subj_in = np.array([_mentions(names.get(s, set()) | ({r} if len(r) >= 3 else set()), q)
                        for s, r, q in zip(facts["subject_qid"], rep_subj, nq)])
    obj_in = np.array([e and _mentions(names.get(o, set()), q)
                       for o, q, e in zip(facts["object_qid"], nq, is_ent)])
    reversed_ = is_ent & obj_in & ~subj_in

    out = pd.DataFrame({"edge_id": facts["edge_id"].to_numpy()})
    out["reversed"] = reversed_
    out["ask_qid"] = np.where(reversed_, facts["object_qid"], facts["subject_qid"])
    out["answer_qid"] = np.where(reversed_, facts["subject_qid"], facts["object_qid"])
    subj_label = facts["subject_qid"].map(display).fillna(facts["subject"])
    out["answer_label"] = np.where(reversed_, subj_label, facts["object_node_label"])
    out["ask_in_question"] = subj_in | reversed_

    # Target eligibility: forward row, question names the subject but not the answer,
    # matches the relation's normal wording, no hedge words.
    q_lower = facts["question"].fillna("").str.strip().str.lower()
    pattern_ok = np.zeros(len(facts), dtype=bool)
    nc = lambda p: re.sub(r"\((?!\?)", "(?:", p)       # non-capturing groups (no pandas warning)
    for rel, pat in TARGET_QUESTION_PATTERNS.items():
        m = facts["relation"].eq(rel).to_numpy()
        pattern_ok[m] = q_lower[m].str.contains(nc(pat), regex=True).to_numpy()
    hedge = q_lower.str.contains(nc(HEDGE_WORDS), regex=True).to_numpy()
    generic = facts["object_node_label"].fillna("").map(normalize).isin(GENERIC_LABELS).to_numpy()
    out["target_eligible"] = is_ent & subj_in & ~obj_in & pattern_ok & ~hedge & ~generic
    return out


def job_title_nodes(facts: pd.DataFrame) -> set[str]:
    """Objects of CurrentPosition ("Chief Executive Officer", "Film actress", ...): not real
    organisations or people, so they are never targets or counterfactuals."""
    return set(facts.loc[facts["relation"].eq("CurrentPosition") & facts["object_type"].eq("entity"),
                         "object_qid"])
