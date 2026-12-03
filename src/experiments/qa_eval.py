"""Asking the LLM questions and scoring answers (alias-normalized match).

The same prompt, decoding and scoring are used before and after every update, so a
label change can only come from the update itself.
"""
from __future__ import annotations

import re
import string
import unicodedata

import pandas as pd

# ----------------------------------------------------------------------------- scoring

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def normalize(text: str) -> str:
    """'U.S.A.' -> 'usa', 'William & Mary' -> 'william and mary', accents and articles removed."""
    text = str(text).replace("&", " and ")
    text = re.sub(r"(?<=\b[^\W\d_])\.", "", text)   # drop dots after single letters: U.S.A. -> USA
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = _ARTICLES.sub(" ", text.translate(_PUNCT))
    # join runs of single letters: "j r r tolkien" -> "jrr tolkien" (initials written with spaces)
    text = re.sub(r"\b([a-z])(?: ([a-z])\b)+", lambda m: m.group(0).replace(" ", ""), text)
    return " ".join(text.split())


def _date_forms(text: str) -> set[str]:
    """Canonical forms of a date-like string: {'YYYY-MM-DD', 'YYYY'} (as available)."""
    from dateutil import parser as dparser
    text = str(text).strip()
    forms = set()
    m = re.fullmatch(r"(\d{3,4})", text)
    if m:
        return {m.group(1).lstrip("0")}
    try:
        d1 = dparser.parse(text, default=pd.Timestamp(1, 1, 1), fuzzy=True)
        d2 = dparser.parse(text, default=pd.Timestamp(2, 2, 2), fuzzy=True)
    except (ValueError, OverflowError, TypeError):
        return forms
    forms.add(str(d1.year))
    if d1.month == d2.month and d1.day == d2.day:   # month and day were really present
        forms.add(f"{d1.year}-{d1.month:02d}-{d1.day:02d}")
    return forms


# Common short forms the data has no alias for (checked against the real node labels).
EXTRA_ALIASES = {
    "Q30": ["US", "USA", "United States"],
    "Q145": ["UK", "Britain", "Great Britain", "U.K."],
    "Q60": ["New York"],
    "Q148": ["China", "PRC"],
    "Q159": ["Russia"],
    "Q15180": ["Soviet Union", "USSR"],
}


# Nationality words, so "What is Jordi Alba's nationality?" accepts "Spanish" as well as "Spain".
# Covers the ~130 countries behind 97% of NationalityPrimary facts.
_DEMONYM_TABLE = """
United States: American | United Kingdom: British | France: French | Germany: German | Canada: Canadian
Italy: Italian | India: Indian | China: Chinese | Australia: Australian | Spain: Spanish | Japan: Japanese
England: English | Ireland: Irish | Greece: Greek | Netherlands: Dutch | Sweden: Swedish | Israel: Israeli
Russia: Russian | Austria: Austrian | Belgium: Belgian | Iran: Iranian, Persian | Poland: Polish
Portugal: Portuguese | Switzerland: Swiss | Scotland: Scottish, Scots | Brazil: Brazilian | Mexico: Mexican
Argentina: Argentine, Argentinian | Turkey: Turkish | Egypt: Egyptian | Denmark: Danish | Bulgaria: Bulgarian
Roman Empire: Roman | South Korea: South Korean, Korean | Hungary: Hungarian | Pakistan: Pakistani
New Zealand: New Zealander | Norway: Norwegian | Chile: Chilean | Kenya: Kenyan | Indonesia: Indonesian
Finland: Finnish | Taiwan: Taiwanese | Czech Republic: Czech | Nigeria: Nigerian | Venezuela: Venezuelan
South Africa: South African | Croatia: Croatian | Malaysia: Malaysian | Slovenia: Slovenian, Slovene
Morocco: Moroccan | Roman Republic: Roman | Lebanon: Lebanese | Estonia: Estonian | Philippines: Filipino
Tunisia: Tunisian | Algeria: Algerian | Ancient Greece: Greek | Cuba: Cuban | Serbia: Serbian
Vietnam: Vietnamese | Saudi Arabia: Saudi, Saudi Arabian | Iraq: Iraqi | Dominican Republic: Dominican
Colombia: Colombian | Ethiopia: Ethiopian | Jamaica: Jamaican | Palestine: Palestinian | Ukraine: Ukrainian
Afghanistan: Afghan | Romania: Romanian | Peru: Peruvian | Albania: Albanian | Soviet Union: Soviet
Ghana: Ghanaian | Wales: Welsh | Uzbekistan: Uzbek | Syria: Syrian | Uruguay: Uruguayan | Kosovo: Kosovar
Luxembourg: Luxembourgish | Georgia: Georgian | Bangladesh: Bangladeshi | Bolivia: Bolivian
Honduras: Honduran | North Macedonia: Macedonian | Bahamas: Bahamian | Paraguay: Paraguayan
Sudan: Sudanese | Costa Rica: Costa Rican | Slovakia: Slovak | Cameroon: Cameroonian | Angola: Angolan
Yemen: Yemeni | Puerto Rico: Puerto Rican | Trinidad and Tobago: Trinidadian | Armenia: Armenian
Nepal: Nepali, Nepalese | Malta: Maltese | Sri Lanka: Sri Lankan | South Sudan: South Sudanese
Togo: Togolese | Panama: Panamanian | Haiti: Haitian | El Salvador: Salvadoran | Arabia: Arab, Arabian
Iceland: Icelandic | Qatar: Qatari | Thailand: Thai | Ecuador: Ecuadorian | Guatemala: Guatemalan
Botswana: Botswanan, Motswana | Cyprus: Cypriot | Maldives: Maldivian | Byzantine Empire: Byzantine
Liberia: Liberian | Tanzania: Tanzanian | Guyana: Guyanese | Liechtenstein: Liechtensteiner
Kuwait: Kuwaiti | Libya: Libyan | Nicaragua: Nicaraguan | Belize: Belizean | Ottoman Empire: Ottoman
Prussia: Prussian | Anglo-Saxon England: Anglo-Saxon | Holy Roman Empire: German
"""
DEMONYMS = {}
for _item in _DEMONYM_TABLE.replace("\n", " | ").split("|"):
    if ":" in _item:
        _country, _words = _item.split(":", 1)
        DEMONYMS[_country.strip().casefold()] = [w.strip() for w in _words.split(",") if w.strip()]

# "Apple Inc." -> also "Apple"; "Sony Group Corporation" -> also "Sony Group"
_LEGAL_SUFFIX = re.compile(
    r"[,\s]+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|s\.?a|ag|gmbh|"
    r"n\.?v|s\.?p\.?a|s\.?r\.?o|pty|holdings)\.?$", re.I)


def _name_variants(name: str) -> set[str]:
    out = {name}
    base = name
    for _ in range(3):                        # "XYZ Holdings Ltd." -> "XYZ"
        stripped = _LEGAL_SUFFIX.sub("", base).strip()
        if not stripped or stripped == base:
            break
        out.add(stripped)
        base = stripped
    if name.lower().startswith("the ") and len(name) > 6:
        out.add(name[4:])                     # "The Coca-Cola Company" -> "Coca-Cola Company"
    return out


def entity_answers(qid: str, labels: pd.DataFrame, display: pd.Series | None = None) -> set[str]:
    """Canonical label, aliases, common display name and extra aliases of one entity, plus
    company names without legal suffixes and nationality words for countries."""
    names = set(EXTRA_ALIASES.get(qid, []))
    if qid in labels.index:
        names.add(labels.at[qid, "label"])
        names.update(labels.at[qid, "aliases"])
    if display is not None and qid in display.index:
        names.add(display[qid])
    out = set()
    for n in names:
        if isinstance(n, str) and n.strip():
            for v in _name_variants(n):
                out |= _name_variants(v)
    for n in list(out):
        out.update(DEMONYMS.get(n.casefold(), []))
    return out


def gold_answers(fact: pd.Series, labels: pd.DataFrame, display: pd.Series | None = None) -> list[str]:
    """All acceptable surface forms for the answer to a fact's question.

    For rows stored backwards (src/data/orientation.py) the answer is the SUBJECT."""
    if bool(fact.get("reversed", False)):
        golds = {fact["answer_label"], fact.get("representative_subject")}
        golds |= entity_answers(fact["answer_qid"], labels, display)
    else:
        golds = {fact["object_node_label"]}
        if isinstance(fact.get("representative_object_label"), str):
            golds.add(fact["representative_object_label"])
        if fact["object_type"] == "entity":
            golds |= entity_answers(fact["object_qid"], labels, display)
    # "Boston, Massachusetts" -> also accept "Boston"
    golds |= {g.split(",")[0] for g in list(golds) if isinstance(g, str) and "," in g}
    return sorted(g for g in golds if isinstance(g, str) and g.strip())


def is_correct(pred: str, golds: list[str], is_date: bool = False, slack_tokens: int = 4) -> bool:
    """Exact match after normalization, or the gold appears as whole words in a short
    answer (at most `slack_tokens` extra tokens, e.g. 'Paris, France' for 'Paris').
    Dates: the full date must match if the gold has one; otherwise the year."""
    if pred is None or not str(pred).strip():
        return False
    if is_date:
        pf = _date_forms(pred)
        for g in golds:
            gf = _date_forms(g)
            full = {f for f in gf if "-" in f}
            if full and full & pf:
                return True
            if not full and gf & pf:
                return True
        return False
    p = normalize(pred)
    p_tok = p.split()
    for g in golds:
        gn = normalize(g)
        if not gn:
            continue
        if p == gn:
            return True
        if len(gn) >= 3 and len(p_tok) <= len(gn.split()) + slack_tokens \
                and re.search(rf"(?<!\w){re.escape(gn)}(?!\w)", p):
            return True
    return False


# ----------------------------------------------------------------------------- prompting

SYSTEM = ("You answer factual questions. Reply with only the short answer "
          "(a name, place, organization or date), with no explanation.")
FEW_SHOT = [("What is the capital of Japan?", "Tokyo"),
            ("Who wrote Pride and Prejudice?", "Jane Austen")]


def build_messages(question: str, answer: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for q, a in FEW_SHOT:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def render_prompt(tokenizer, question: str) -> str:
    """Chat-formatted prompt ending where the assistant's answer starts.
    Thinking mode is disabled for Qwen3-style templates."""
    msgs = build_messages(question)
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def clean_generation(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.strip().split("\n")[0].strip()
    return text


# ----------------------------------------------------------------------------- inference

def generate_answers(model, tokenizer, questions: list[str], batch_size: int = 32,
                     max_new_tokens: int = 24, desc: str = "generate") -> list[str]:
    import torch
    from tqdm.auto import tqdm

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    out = []
    for i in tqdm(range(0, len(questions), batch_size), desc=desc, leave=False):
        prompts = [render_prompt(tokenizer, q) for q in questions[i:i + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        out += [clean_generation(t) for t in tokenizer.batch_decode(new, skip_special_tokens=True)]
    return out


def gold_logprob(model, tokenizer, questions: list[str], answers: list[str],
                 batch_size: int = 32) -> list[float]:
    """Mean per-token log-probability of the gold answer under the (base) model.
    Pre-update confidence feature: computed from M0 only, so no leakage."""
    import torch
    from tqdm.auto import tqdm

    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    scores = []
    for i in tqdm(range(0, len(questions), batch_size), desc="gold logprob", leave=False):
        qs, ans = questions[i:i + batch_size], answers[i:i + batch_size]
        prompts = [render_prompt(tokenizer, q) for q in qs]
        p_ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
        a_ids = [tokenizer(a, add_special_tokens=False)["input_ids"] for a in ans]
        seqs = [p + a for p, a in zip(p_ids, a_ids)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tokenizer.pad_token_id)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
        logp = torch.log_softmax(logits.float(), dim=-1).cpu()
        for j, (p, a) in enumerate(zip(p_ids, a_ids)):
            pos = torch.arange(len(p) - 1, len(p) + len(a) - 1)
            tok = torch.tensor(a)
            scores.append(float(logp[j, pos, tok].mean()) if len(a) else float("nan"))
    return scores


def score_frame(df: pd.DataFrame, preds: list[str], gold_col: str = "golds",
                date_col: str = "is_date") -> pd.Series:
    return pd.Series([is_correct(p, g, d) for p, g, d in zip(preds, df[gold_col], df[date_col])],
                     index=df.index)


def pick_device() -> str:
    """cuda (NVIDIA / Colab / Sol) > mps (Apple Silicon Mac) > cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, dtype: str = "bfloat16", device: str | None = None):
    """Load the frozen base model on the best available device.
    CPU always uses float32 (bfloat16 on CPU is very slow)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    if device == "cpu":
        dtype = "float32"
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype))
    model.to(device)
    model.eval()
    print(f"Loaded {name} on {device} ({dtype})")
    return model, tok
