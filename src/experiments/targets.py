"""Update targets, counterfactual objects, neighbor candidates and neutral training facts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.graph.hops import target_hops


def usable_for_eval(facts: pd.DataFrame, flags: pd.DataFrame) -> pd.Series:
    """Facts we can ask and score: no exclusion flag from common.question_flags
    (blank or ambiguous question, missing answer, low confidence, excluded relation)."""
    return ~flags.any(axis=1)


def select_targets(facts, node_features, flags, cfg, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified candidate targets: relation x object-popularity bin, round-robin.

    Returns one row per target with update_id (U00, U01, ...). The first n_pilot rows
    are the pilot; they are spread over different relations and popularity bins.
    """
    from src.data.orientation import job_title_nodes

    tc = cfg["targets"]
    jobs = job_title_nodes(facts) | set(tc.get("exclude_qids", []) or [])
    pool = facts[facts["is_entity"]
                 & facts["relation"].isin(tc["allowed_relations"])
                 & usable_for_eval(facts, flags)
                 & (facts["construction_confidence"].astype(float) >= tc.get("target_min_confidence", 0.0))
                 & ~facts["subject_qid"].isin(jobs) & ~facts["object_qid"].isin(jobs)].copy()
    # targets.exclude_edge_ids is NOT applied here: notebook 05 skips those targets, so rerunning
    # notebook 04 always gives the same candidate list.
    if "target_eligible" in pool.columns:       # clean, forward, template-compatible rows only
        pool = pool[pool["target_eligible"].fillna(False).astype(bool)]
    # A target needs at least one alternative object of the same relation.
    n_obj = pool.groupby("relation")["object_qid"].nunique()
    pool = pool[pool["relation"].map(n_obj) >= 20]
    pool["obj_in_degree"] = pool["object_qid"].map(node_features["in_degree"]).fillna(0)
    pool["pop_bin"] = pd.qcut(pool["obj_in_degree"].rank(method="first"),
                              tc["popularity_bins"], labels=False)

    strata = {k: g.sample(frac=1, random_state=int(rng.integers(1e9)))
              for k, g in pool.groupby(["pop_bin", "relation"])}
    # Order: cycle popularity bins, and within each bin cycle relations in random order.
    bins = sorted({k[0] for k in strata})
    rel_order = {b: list(rng.permutation([k[1] for k in strata if k[0] == b])) for b in bins}
    used_subjects: set = set()
    used_objects: dict = {}
    max_per_obj = tc.get("max_targets_per_object", 10**9)
    picks = []
    pos = {k: 0 for k in strata}
    while len(picks) < tc["n_candidates"]:
        progressed = False
        for b in bins:
            if len(picks) >= tc["n_candidates"]:
                break
            rels = rel_order[b]
            if not rels:
                continue
            rel = rels.pop(0)
            rels.append(rel)
            g = strata[(b, rel)]
            while pos[(b, rel)] < len(g):
                row = g.iloc[pos[(b, rel)]]
                pos[(b, rel)] += 1
                if row["subject_qid"] not in used_subjects \
                        and used_objects.get(row["object_qid"], 0) < max_per_obj:
                    used_subjects.add(row["subject_qid"])
                    used_objects[row["object_qid"]] = used_objects.get(row["object_qid"], 0) + 1
                    picks.append(row)
                    progressed = True
                    break
        if not progressed:
            break
    targets = pd.DataFrame(picks).reset_index(drop=True)
    targets.insert(0, "update_id", [f"U{i:02d}" for i in range(len(targets))])
    # Final choice happens in notebook 05 (base model must answer the target correctly).
    targets["selected"] = False
    targets["is_pilot"] = False
    return targets


def choose_counterfactual(target: pd.Series, facts, node_features, display: pd.Series,
                          rng: np.random.Generator, n_candidates: int = 50,
                          min_relation_share: float = 0.3, exclude_qids=()) -> tuple[str, str]:
    """A plausible wrong object: same relation, not a true answer for this subject,
    popularity close to the true object's (so popularity of the edit is controlled).
    Returns (qid, common name), e.g. ('Q183', 'Germany') rather than 'Federal Republic of Germany'."""
    from src.data.orientation import GENERIC_LABELS, job_title_nodes
    from src.experiments.qa_eval import normalize

    same_rel = facts[(facts["relation"] == target["relation"]) & facts["is_entity"]]
    # True answers: every row of this relation linking the subject, in either direction.
    true_objs = set(same_rel.loc[same_rel["subject_qid"] == target["subject_qid"], "object_qid"]) \
        | set(same_rel.loc[same_rel["object_qid"] == target["subject_qid"], "subject_qid"])
    # Candidates: objects of clean forward rows of the same relation, seen at least twice,
    # so the counterfactual has the right type (a place for BirthPlace, a person for AuthorOf...).
    clean = same_rel[same_rel["construction_confidence"].astype(float) >= 0.8]
    if "target_eligible" in clean.columns:
        clean = clean[clean["target_eligible"].fillna(False).astype(bool)]
    counts = clean["object_qid"].value_counts()
    # Type check: the candidate is mostly used as an object of THIS relation
    # (Rome is mainly a birthplace/headquarters, so it is not a university for AlmaMater).
    obj_rows = facts.loc[facts["is_entity"], ["object_qid", "relation"]]
    share = (obj_rows["relation"].eq(target["relation"]).groupby(obj_rows["object_qid"]).mean())
    typed = set(counts.index[counts >= 2])
    typed = {q for q in typed if share.get(q, 0) >= min_relation_share} - job_title_nodes(facts)
    typed -= set(exclude_qids)
    # no generic words ("Academy") as a false answer
    typed = {q for q in typed if normalize(display.get(q, "")) not in GENERIC_LABELS
             and len(normalize(display.get(q, ""))) >= 3}
    options = np.array(sorted(typed - true_objs - {target["subject_qid"], target["object_qid"]}))
    if len(options) == 0:
        raise ValueError(f"No counterfactual available for {target['edge_id']}")
    sample = rng.choice(options, size=min(n_candidates, len(options)), replace=False)
    deg = node_features["in_degree"]
    true_log = np.log1p(deg.get(target["object_qid"], 0))
    gap = np.abs(np.log1p(pd.Series(sample).map(deg).fillna(0).to_numpy()) - true_log)
    cf = sample[int(np.argmin(gap))]
    return cf, display[cf]


def neighbor_candidates(targets, facts, adj, flags, cfg, rng, blocked=frozenset()) -> pd.DataFrame:
    """Up to `neighbor_candidates_per_hop` facts per hop per target, to be asked to M0.

    Excludes: every target triple, every fact with the same (subject, relation) as any
    target (its answer would legitimately be affected), and unusable questions.
    """
    max_hop = cfg["graph"]["max_hop"]
    per_hop = cfg["targets"]["neighbor_candidates_per_hop"]
    target_ids = set(targets["edge_id"])
    sr = set(zip(targets["subject_qid"], targets["relation"]))
    ok = usable_for_eval(facts, flags) & ~facts["edge_id"].isin(target_ids)
    ok &= ~pd.Series([k in sr for k in zip(facts["subject_qid"], facts["relation"])], index=facts.index)
    rows = []
    for _, t in targets.iterrows():
        hops = target_hops(facts, adj, t, max_hop, blocked)
        hops = hops[ok & hops.notna()]
        for h in range(1, max_hop + 1):
            idx = hops.index[hops == h]
            if len(idx) > per_hop:
                idx = rng.choice(idx, size=per_hop, replace=False)
            rows += [(t["update_id"], t["edge_id"], facts.at[i, "edge_id"], h) for i in idx]
    return pd.DataFrame(rows, columns=["update_id", "target_edge_id", "edge_id", "hop"])


def neutral_pool(target, facts, adj, flags, cfg, blocked=frozenset(), min_hop=None) -> pd.Series:
    """edge_ids of facts farther than max_hop from the target (graph-distant)."""
    max_hop = cfg["graph"]["max_hop"]
    min_hop = max_hop + 1 if min_hop is None else min_hop
    hops = target_hops(facts, adj, target, min_hop - 1, blocked)  # NaN == beyond min_hop-1
    far = hops.isna() & usable_for_eval(facts, flags) & facts["edge_id"].ne(target["edge_id"])
    return facts.loc[far, "edge_id"]


# --------------------------------------------------------------------------- training text

RELATION_TEMPLATES = {
    "BirthPlace": ["Where was {s} born?", "What is the birthplace of {s}?", "In which place was {s} born?",
                   "{s} was born in which city?", "Name the place where {s} was born."],
    "CurrentEmployer": ["Who is {s}'s current employer?", "Where does {s} currently work?",
                        "Which organization employs {s}?", "{s} works for which organization?",
                        "Name the current employer of {s}."],
    "HeadquartersCity": ["In which city is {s} headquartered?", "Where is {s} headquartered?",
                         "What city are the headquarters of {s} in?", "{s} has its headquarters in which city?",
                         "Name the headquarters city of {s}."],
    "AlmaMaterPrimary": ["Where did {s} study?", "Which institution did {s} attend?",
                         "What is the alma mater of {s}?", "{s} graduated from which school?",
                         "Name the university {s} attended."],
    "NationalityPrimary": ["What is the nationality of {s}?", "Which country is {s} a citizen of?",
                           "What country is {s} from?", "{s} holds citizenship of which country?",
                           "Name the nationality of {s}."],
    "HeadquartersCountry": ["In which country is {s} headquartered?", "What country is {s} based in?",
                            "Where, by country, is {s} headquartered?", "{s} is headquartered in which country?",
                            "Name the country where {s} has its headquarters."],
    "ParentOrganization": ["What is the parent organization of {s}?", "Which organization owns {s}?",
                           "{s} is a subsidiary of which organization?", "Who is the parent company of {s}?",
                           "Name the parent organization of {s}."],
    "CountryOfCity": ["In which country is {s}?", "Which country is {s} located in?",
                      "{s} is a city in which country?", "What country contains {s}?",
                      "Name the country where {s} is located."],
    "FoundedByPrimary": ["Who founded {s}?", "Who is the founder of {s}?", "{s} was founded by whom?",
                         "Name the founder of {s}.", "Which person founded {s}?"],
    "AuthorOfWorkPrimary": ["Who wrote {s}?", "Who is the author of {s}?", "{s} was written by whom?",
                            "Name the author of {s}.", "Which writer created {s}?"],
    "ChiefExecutiveOfficerCurrent": ["Who is the CEO of {s}?", "Who is the current chief executive of {s}?",
                                     "Who runs {s} as CEO?", "Name the chief executive officer of {s}.",
                                     "{s} is led by which CEO?"],
    "LanguageOfWorkPrimary": ["In what language is {s} written?", "What is the language of {s}?",
                              "{s} was written in which language?", "Name the original language of {s}.",
                              "Which language is {s} in?"],
    "PublisherPrimary": ["Who published {s}?", "Who is the publisher of {s}?", "{s} was published by whom?",
                         "Name the publisher of {s}.", "Which company publishes {s}?"],
    "StockExchangePrimary": ["On which stock exchange is {s} listed?", "Where is {s} traded?",
                             "{s} trades on which exchange?", "Name the stock exchange that lists {s}.",
                             "Which exchange lists shares of {s}?"],
    "CountryOfIncorporation": ["In which country is {s} incorporated?", "Where is {s} legally incorporated?",
                               "{s} is incorporated in which country?", "Name the country of incorporation of {s}.",
                               "What is the country of incorporation of {s}?"],
    "CapitalCityOfCountry": ["What is the capital of {s}?", "Which city is the capital of {s}?",
                             "Name the capital city of {s}.", "The capital of {s} is which city?",
                             "What city serves as the capital of {s}?"],
    "DevelopedByPrimary": ["Who developed {s}?", "Which company developed {s}?", "{s} was developed by whom?",
                           "Name the developer of {s}.", "Who is the developer of {s}?"],
    "ManufacturedByPrimary": ["Who manufactures {s}?", "Which company makes {s}?", "{s} is made by whom?",
                              "Name the manufacturer of {s}.", "Who is the manufacturer of {s}?"],
}
TRAIN_WRAPPERS = ["{q}", "Question: {q}", "Answer briefly: {q}", "{q} Give only the answer.",
                  "Quick question. {q}"]
HELDOUT_WRAPPERS = ["Please tell me: {q}", "Short answer only. {q}", "Q: {q}"]
ANSWER_STYLES = ["{a}", "{a}.", "The answer is {a}.", "It is {a}.", "{a}"]


def _question_variants(target: pd.Series, subject_names: list[str]) -> list[str]:
    templates = RELATION_TEMPLATES.get(target["relation"], [])
    qs = [target["question"]] if isinstance(target["question"], str) and target["question"].strip() else []
    for name in subject_names:
        qs += [t.format(s=name) for t in templates]
    return list(dict.fromkeys(qs))  # unique, ordered


def paraphrase_sets(target, cf_label, subject_names, n_train, n_heldout, rng):
    """Training paraphrases (question, answer) and held-out questions for the success check.

    Held-out questions use wrappers never seen in training, so success means the edit
    generalises beyond the exact training strings.
    """
    qs = _question_variants(target, subject_names)
    train = [(w.format(q=q), a.format(a=cf_label)) for q in qs for w in TRAIN_WRAPPERS for a in ANSWER_STYLES]
    rng.shuffle(train)
    train = (train * (n_train // max(len(train), 1) + 1))[:n_train]
    held = list(dict.fromkeys(w.format(q=q) for q in qs for w in HELDOUT_WRAPPERS))
    rng.shuffle(held)
    return train, held[:n_heldout]


def out_of_domain_items(n: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """Deterministic, always-correct non-encyclopedic QA (arithmetic, words, units).

    Replace with a real OOD set (e.g. a general instruction dataset) if you have one:
    put it in data/raw/ood_qa.jsonl with fields question, answer.
    """
    items = []
    words = ["apple", "river", "garden", "window", "planet", "silver", "mountain", "pencil",
             "orange", "summer", "dragon", "candle", "rocket", "forest", "bridge", "castle"]
    opposites = {"hot": "cold", "up": "down", "early": "late", "light": "dark", "full": "empty",
                 "open": "closed", "fast": "slow", "high": "low", "big": "small", "old": "new"}
    while len(items) < n:
        kind = rng.integers(5)
        if kind == 0:
            a, b = rng.integers(2, 99, size=2)
            items.append((f"What is {a} plus {b}?", str(a + b)))
        elif kind == 1:
            a, b = rng.integers(2, 13, size=2)
            items.append((f"What is {a} times {b}?", str(a * b)))
        elif kind == 2:
            w = words[rng.integers(len(words))]
            items.append((f"How many letters are in the word '{w}'?", str(len(w))))
        elif kind == 3:
            k = list(opposites)[rng.integers(len(opposites))]
            items.append((f"What is the opposite of '{k}'?", opposites[k]))
        else:
            m = int(rng.integers(1, 20))
            items.append((f"How many centimeters are in {m} meters?", str(100 * m)))
    return items[:n]
