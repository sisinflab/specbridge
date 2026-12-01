"""A deterministic reference front-end: from a sentence to a specification proposal.

This is not a language model. It is the reference implementation of the
contract that any language model plugged into the harness must satisfy, and it
exists so the contract can be tested without a network call or a paid API: the
planner reads a sentence, fills the slots it can justify, and returns the
questions for the slots it cannot.

The contract has one rule: nothing the sentence states may disappear. A model
mention ends up as a registered model, as an unregistered name that governance blocks,
or as a question. The same holds for metrics, cutoffs, seeds, budgets and protocols. A
missing dataset, metric or split is reported, never defaulted.

The lexicon is deliberately small and versioned with the code; extending it is
a change to the contract, not a prompt tweak.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .catalog import Catalog

# Spellings that are not the registered name. Keys are compared after ``_key``; every
# target must be registered in the backend (checked by the test suite).
MODEL_ALIASES = {
    "mostpop": "POP",
    "mostpopular": "POP",
    "popularity": "POP",
    "toppop": "POP",
    "bprmf": "BPR",
    "easer": "EASE",
    "itembasedknn": "ITEMKNN",
    "userbasedknn": "USERKNN",
}

# Registered names that are also ordinary English words: they count as models only where
# a model is expected, or when they are not written in lower case.
ORDINARY_NAMES = {"EASE", "POP", "RANDOM", "CORE", "SLIM", "LATTICE", "FREEDOM", "STAN", "ELSA", "SANSA", "CASER"}

METRIC_ALIASES = {
    "ndcg": "nDCG",
    "recall": "Recall",
    "hitrate": "HitRate",
    "hit rate": "HitRate",
    "hit ratio": "HitRate",
    "hr": "HitRate",
    "precision": "Precision",
    "map": "MAP",
    "mrr": "MRR",
    "auc": "AUC",
    "rmse": "RMSE",
    "mae": "MAE",
    # short forms, read only directly before "@" ("P@5", "R@10")
    "p": "Precision",
    "r": "Recall",
    "prec": "Precision",
    "rec": "Recall",
}
SHORT_METRICS = {"p", "r", "prec", "rec"}

DATASETS = {
    "100k": ("ml-100k", "data/ml-100k/interactions.csv", "explicit"),
    "1m": ("ml-1m", "data/ml-1m/interactions.csv", "explicit"),
}
LICENSES = {
    "ml-100k": "MovieLens-100K usage terms (research use, see dataset README)",
    "ml-1m": "MovieLens-1M usage terms (research use, no redistribution, see dataset README)",
}

NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_N = r"(\d{1,3}|" + "|".join(NUMBERS) + r")"

# Verbs that introduce the models of an experiment.
MODEL_VERBS = r"(?:compare|comparing|benchmark|benchmarking|test|testing|evaluate|evaluating|run|running|train|training|try|trying|pit|rank)"
COMPARISON = r"\b(?:compar\w+|versus|vs\.?|against)\b"
# Words that end the list of models after such a verb.
SLOT_END = re.compile(
    r"\b(?:on|with|using|use|for|over|in|at|by|under|across|through|via|from|to|that|which|where|while|when|if|"
    r"measuring|measured|evaluated|evaluating|taking|keeping|holding|reporting|testing|trained|and\s+(?:then\s+)?(?:report|measure|compute|"
    r"evaluate|repeat|use|show|give|check|test|keep|take|hold|calculate|return|tell))\b|[.?!;:(]", re.I)
CONNECTOR = re.compile(r"\s*(?:,\s*(?:and|or)\b|,|&|\+|\band\b|\bor\b|\bversus\b|\bvs\.?(?=\s)|\bagainst\b)\s*", re.I)
GENERIC = {
    "experiment", "experiments", "evaluation", "benchmark", "study", "test", "run", "comparison", "model", "models",
    "baseline", "baselines", "recommender", "recommenders", "algorithm", "algorithms", "method", "methods", "system",
    "systems", "approach", "approaches", "both", "them", "it", "these", "those", "everything", "all", "data", "results",
}
COUNT_NOUN = r"(?:times|runs?|seeds?|repetitions?|repeats?|trials?|executions?|epochs?|minutes?|mins?|seconds?|secs?|s\b|hours?|h\b|folds?|x\b)"
NOT_A_NAME = {
    "CPU", "GPU", "CSV", "TSV", "JSON", "YAML", "API", "LOO", "TODO", "WARPREC", "SPECBRIDGE", "MOVIELENS", "KNN", "CV",
    "RECSYS", "MAX", "MIN", "AND", "OR", "NOT", "VS", "THE",
}
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9^]*(?:[-_+][A-Za-z0-9^]+)*")


@dataclass
class Proposal:
    """Outcome of one dialogue turn."""

    spec: Dict[str, Any]
    questions: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    unknown_terms: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.questions

    def to_dict(self) -> Dict[str, Any]:
        return {
            "complete": self.complete,
            "spec": self.spec,
            "questions": self.questions,
            "notes": self.notes,
            "unknown_terms": self.unknown_terms,
        }


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _number(text: str) -> int:
    return NUMBERS[text.lower()] if text.lower() in NUMBERS else int(text)


class _Mask:
    """Character spans already explained by another slot."""

    def __init__(self) -> None:
        self.spans: List[Tuple[int, int]] = []

    def add(self, start: int, end: int) -> None:
        self.spans.append((start, end))

    def covers(self, start: int, end: int) -> bool:
        return any(start < b and a < end for a, b in self.spans)


# ---- dataset ------------------------------------------------------------------------
def _dataset(text: str, catalog: Catalog, mask: _Mask) -> Tuple[Optional[str], Optional[str], str]:
    found = None
    for match in re.finditer(r"\b(?:movie\s?lens|ml)[\s_-]*(100\s?k|1\s?m|10\s?m|20\s?m|25\s?m|32\s?m|latest(?:-small)?)\b", text, re.I):
        mask.add(*match.span())
        found = found or DATASETS.get(_key(match.group(1)), (match.group(0), None, "explicit"))
    # "Last.fm" holds the letters of the model FM; "the last FM" (lower case, then upper case) is that model
    for match in re.finditer(r"\blast[\s._-]?fm\b(?:[\s-]*(?:\d{1,3}k|hetrec(?:[\s-]*2011)?))?", text, re.I):
        if re.match(r"last\sFM", match.group(0)):
            continue
        mask.add(*match.span())
        found = found or (match.group(0), None, "implicit")
    for match in re.finditer(r"\bamazon(?:[\s-]+[A-Z][A-Za-z-]*)*", text):
        mask.add(*match.span())
    for match in re.finditer(r"\bAmazon(?:[\s-]+[A-Z][A-Za-z-]*)*", text):
        mask.add(*match.span())
        found = found or (match.group(0), None, "implicit")
    # "on Gowalla", "on the Yelp dataset": a proper noun after "on" that is not a model.
    names = {_key(name) for name in catalog.models} | set(MODEL_ALIASES)
    for match in re.finditer(r"\bon\s+(?:the\s+)?([A-Z][\w-]*(?:\s+[A-Z0-9][\w-]*)*)(?:\s+data(?:set)?)?", text):
        if not mask.covers(*match.span(1)) and _key(match.group(1).split()[0]) not in names:
            mask.add(*match.span(1))
            found = found or (match.group(1), None, "implicit")
    return found or (None, None, "explicit")


# ---- metrics and cutoffs ------------------------------------------------------------
def _metrics(text: str, catalog: Catalog, mask: _Mask) -> Tuple[List[str], List[str], List[int]]:
    hits: List[Tuple[int, str]] = []
    unknown: List[str] = []
    for alias, canonical in METRIC_ALIASES.items():
        for match in re.finditer(rf"\b{re.escape(alias)}\b", text, re.I):
            if alias in SHORT_METRICS and not re.match(r"\s*@\s?\d", text[match.end():]):
                continue
            if alias in {"map", "hr"} and match.group(0).islower() and not re.match(r"\s*@", text[match.end():]):
                continue
            hits.append((match.start(), canonical))
            mask.add(*match.span())
    known = {name.upper() for name in catalog.metrics}
    for match in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]*)\s?@\s?\d", text):
        name = match.group(1)
        if mask.covers(*match.span(1)):
            continue
        mask.add(*match.span(1))
        hits.append((match.start(), name))
        if catalog.available and name.upper() not in known:
            unknown.append(name)
    for match in TOKEN.finditer(text):
        name = match.group(0)
        if name.upper() in known and not name.islower() and not mask.covers(*match.span()):
            hits.append((match.start(), name))
            mask.add(*match.span())
    ordered: List[str] = []
    for _, name in sorted(hits):
        if name.upper() not in {value.upper() for value in ordered}:
            ordered.append(name)

    cutoffs: Set[int] = set()
    for pattern in CUTOFF_PATTERNS:
        for match in re.finditer(pattern, text, re.I):
            cutoffs.update(int(value) for value in re.findall(r"\d{1,3}", match.group(1)))
    return ordered, unknown, sorted(cutoffs)


_METRIC_NAMES = "|".join(re.escape(alias) for alias in METRIC_ALIASES)
# a listed cutoff is a bare number: "5 repetitions", "20%" or "3 seeds" after a cutoff are something else
_LISTED = (r"(?:\s*(?:,|and|&|or)\s*(?:at\s+|@\s*)?\d{1,3}\b(?!\s?%)"
           rf"(?!\s*(?:{COUNT_NOUN}|(?:different|distinct|random|separate|independent|sampled|negative)\b)))*")
# Every pattern captures the cutoff text in group 1; lists are read whole ("HitRate at 5 and at 10").
CUTOFF_PATTERNS = (
    rf"@\s?(\d{{1,3}}\b{_LISTED})", rf"\btop[\s-]?(\d{{1,3}}\b(?!\s?%){_LISTED})",
    r"\bfirst\s+(\d{1,3})\s+(?:results|items|recommendations|positions)\b",
    r"\bcut-?off\s+(?:of\s+|k\s*=\s*)?(\d{1,3})\b", r"\bk\s*=\s*(\d{1,3})\b",
    rf"\b(?:{_METRIC_NAMES})(?:\s*(?:,|and|&)\s*(?:{_METRIC_NAMES}))*\s+at\s+(\d{{1,3}}\b(?!\s?%){_LISTED})",
)


# ---- split --------------------------------------------------------------------------
RECENT = r"\b(?:(?:most\s+)?recent|latest|newest|last)\b"


def _split(text: str, mask: _Mask) -> Tuple[Optional[str], Optional[int], Optional[str], List[str]]:
    """(strategy, k, question, notes)"""

    temporal = list(re.finditer(r"\b(?:temporal(?:ly)?|time-based|chronological(?:ly)?)\b", text, re.I))
    around = r"(?:leave|split|hold-?\s?out|holdout|sampl\w+|select\w*|pick\w*|chos\w+|choose|draw\w*|test|interactions?|ratings?|subset|\d{1,2}(?:\.\d+)?\s?%)"
    random = [match for match in re.finditer(r"\brandom(?:ly)?\b", text, re.I)
              if re.match(rf"(?:[\s-]+\w+)?[\s-]+(?:\d+/)?{around}", text[match.end():], re.I)
              or re.search(rf"{around}\s+(?:are\s+|is\s+|at\s+)?$", text[:match.start()], re.I)]
    for match in temporal + random:
        mask.add(*match.span())
    recent = next((match for match in re.finditer(RECENT, text, re.I) if not mask.covers(*match.span())), None)

    if re.search(r"\b(?:k|\d{1,2}|" + "|".join(NUMBERS) + r")[\s-]?folds?\b|\bcross[\s-]validat\w+", text, re.I):
        return "k_fold_cross_validation", None, None, []
    leave = re.search(r"\bleave[\s-](one|\d{1,2})[\s-]out\b|\bLOO\b", text, re.I)
    last_one = re.search(
        r"\b(?:leave|leaving|hold(?:ing)?|keep(?:ing)?|test(?:ing)?\s+on)\s+(?:out\s+)?(?:the\s+)?(?:(?:each|every)\s+user'?s|their)\s+"
        r"(?:very\s+)?(?:last|latest|most\s+recent|final|newest)\s+(?:interaction|item|rating|event)\b"
        r"|\b(?:last|latest|most\s+recent|final|newest)\s+(?:interaction|item|rating|event)\s+(?:of|for|per|from)\s+(?:each|every)\s+user\b",
        text, re.I)
    if last_one and not leave:
        mask.add(*last_one.span())
        return "temporal_leave_k_out", 1, None, []  # one interaction per user, the latest: WarpRec's temporal leave-one-out
    one_each = re.search(r"\b(?:a\s+single|one|1)\s+(?:(?:random(?:ly)?|arbitrary)\s+(?:(?:chosen|selected|picked|drawn)\s+)?)?"
                         r"(?:interaction|item|rating|event)\s+(?:\w+\s+){0,2}?(?:per|for|of|from)\s+(?:each\s+|every\s+|the\s+)?user\b",
                         text, re.I)
    if one_each and not leave:
        mask.add(*one_each.span())
        if re.search(r"\brandom(?:ly)?\b|\barbitrary\b|\bat\s+random\b", text, re.I):
            return "random_leave_k_out", 1, None, []
        if recent or re.search(r"\b(?:last|latest|newest|final)\b", text, re.I):
            return "temporal_leave_k_out", 1, None, []
        return None, 1, ("Which evaluation protocol should hold out one interaction per user: the latest one (temporal) "
                         "or a random one?"), []
    if leave:
        k = 1 if leave.group(1) is None else _number(leave.group(1))
        if random and not (temporal or recent):
            return "random_leave_k_out", k, None, []
        if (temporal or recent) and not random:
            return "temporal_leave_k_out", k, None, []
        return None, k, (f"Which evaluation protocol should leave-{leave.group(1) or 'one'}-out use: the latest interaction(s) of each "
                         "user (temporal) or random one(s)?"), []
    cold = re.search(r"\b(?:(item|user)s?[\s-]+)?cold[\s-]?start\b", text, re.I)
    if cold:
        if cold.group(1):
            return f"{cold.group(1).lower()}_cold_start", None, None, []
        return None, None, "Which evaluation protocol should the cold start use: cold items or cold users?", []
    if temporal and random:
        return None, None, "Which evaluation protocol should be used? The request mentions both a temporal and a random split.", []
    if temporal:
        return "temporal_holdout", None, None, []
    if random:
        return "random_holdout", None, None, []
    if recent and re.search(r"\b(?:each|every|per)[\s-]+user|\buser'?s\b", text, re.I):
        return "temporal_holdout", None, None, []  # the latest interactions of each user: WarpRec's temporal hold-out
    if recent:
        return None, None, (f"Which evaluation protocol should '{recent.group(0)}' mean: the last interactions of each user "
                            "(temporal hold-out) or every interaction after one global date?"), []
    return None, None, "Which evaluation protocol should be used (temporal hold-out, random hold-out, leave-one-out)?", []


def _ratios(text: str) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """(test ratio, validation ratio, question)"""

    pair = re.search(r"\b(\d{2})\s?[/-]\s?(\d{1,2})(?:\s?[/-]\s?(\d{1,2}))?\b(?=[\s%]*(?:\w+\s+){0,2}(?:split|hold))", text, re.I)
    if pair and sum(int(value) for value in pair.groups() if value) == 100:
        values = [int(value) / 100.0 for value in pair.groups() if value]
        return (values[1], None, None) if len(values) == 2 else (values[2], values[1], None)
    test: List[float] = []
    train: List[float] = []
    validation: List[float] = []
    other: List[float] = []
    for match in re.finditer(r"(\d{1,2}(?:\.\d+)?)\s?%", text):
        value = float(match.group(1)) / 100.0
        tail = text[match.end():match.end() + 34]
        role = re.match(r"[^,.;%]*?\b(train|test|valid|held|hold)", tail, re.I)
        bucket = {"train": train, "valid": validation}.get(role.group(1).lower(), test) if role else other
        bucket.append(value)
    if len(test) == 1 and len(other) == 0 or (len(test) == 1 and not other):
        return test[0], (validation[0] if len(validation) == 1 else None), None
    if not test and len(other) == 1:
        return other[0], (validation[0] if len(validation) == 1 else None), None
    if not test and not other and len(train) == 1:
        return round(1.0 - train[0] - sum(validation), 6), (validation[0] if validation else None), None
    if not (test or other or train or validation):
        return None, None, None
    return None, None, "Which test ratio should be used? The request states more than one percentage."


# ---- evaluation protocol, feedback type, filters -----------------------------------
FULL = re.compile(
    r"\bfull[\s-]?(?:rank\w*|evaluation|catalog\w*|item\s+set)\b|\bunsampled\b|\bwithout\s+(?:any\s+)?(?:negative\s+)?sampling\b|"
    r"\b(?:rank\w*|over|against|among|across)\s+(?:all|every|each|the\s+(?:whole|full|entire|complete))\s+(?:of\s+the\s+)?"
    r"(?:items?|catalog\w*|movies?|films?|artists?|songs?)\b", re.I)
NEGATIVES = re.compile(r"\b(\d{1,4})\s+(?:(?:randomly\s+)?sampled\s+|random\s+|uniform\w*\s+)?negative(?:s|\s+(?:items?|samples?|candidates?))?\b", re.I)
SAMPLED = re.compile(r"\bsampled\s+(?:ranking|evaluation|metrics?|protocol|negatives?)\b|\bnegative\s+sampling\b", re.I)


def _evaluation(text: str, mask: _Mask) -> Tuple[str, int, Optional[str], List[str]]:
    """(strategy, number of negatives, question, notes)"""

    full = list(FULL.finditer(text))
    for match in full:
        mask.add(*match.span())
    negatives = [match for match in NEGATIVES.finditer(text) if not mask.covers(*match.span())]
    sampled = [match for match in SAMPLED.finditer(text) if not mask.covers(*match.span())]
    for match in negatives + sampled:
        mask.add(*match.span())
    counts = {int(match.group(1)) for match in negatives}
    if full and (negatives or sampled):
        return "sampled", 99, "Which evaluation protocol should rank the items: every item (full ranking) or sampled negatives?", []
    if len(counts) > 1:
        return "sampled", 99, "How many sampled negatives per user? The request states more than one number.", []
    if full:
        return "full", 99, None, []
    if counts:
        return "sampled", counts.pop(), None, []
    if sampled:
        return "sampled", 99, None, ["No number of negatives was stated; 99 (WarpRec quick-start) is used and shown in the specification."]
    return "sampled", 99, None, ["No evaluation protocol was stated; sampled ranking with 99 negatives (WarpRec quick-start) "
                                 "is used and shown in the specification."]


def _rating_type(text: str, default: str) -> Tuple[str, Optional[str]]:
    implicit = re.search(r"\bimplicit\b", text, re.I)
    explicit = re.search(r"\bexplicit\b", text, re.I)
    if implicit and explicit:
        return default, "Should the interactions be treated as explicit ratings or as implicit feedback?"
    return ("implicit" if implicit else "explicit" if explicit else default), None


_AT_LEAST = r"(?:at\s+least|a\s+minimum\s+of|min(?:imum)?\s+of|>=|≥)"
_COUNTED = r"(?:\w+\s+)?(?:ratings?|interactions?|items?|events?|records?|plays?|listens?|users?)"
_FEWER = r"(?:remov\w+|drop\w*|discard\w*|filter\w*\s+out|exclud\w+|prun\w+)\s+(?:the\s+|all\s+)?"
FILTER_RULES = [
    (rf"\b(\d{{1,3}})[\s-]?core\b|\bk[\s-]?core\s+(?:filter\w*\s+)?(?:with\s+|of\s+)?(?:k\s*=\s*)?(\d{{1,3}})\b", "ITERATIVEKCORE", "min_interactions", int),
    (rf"\busers?\s+(?:with|having|who\s+have|that\s+have)\s+{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}"
     rf"|\b{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}\s+(?:per|for\s+each|for\s+every|by)\s+user\b"
     rf"|\b{_FEWER}users?\s+with\s+(?:fewer|less)\s+than\s+(\d{{1,4}})\s+{_COUNTED}", "USERMIN", "min_interactions", int),
    (rf"\b(?:items?|movies?|films?|artists?)\s+(?:with|having|that\s+have)\s+{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}"
     rf"|\b{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}\s+(?:per|for\s+each|for\s+every|by)\s+(?:item|movie|film|artist)\b"
     rf"|\b{_FEWER}(?:items?|movies?|films?|artists?)\s+with\s+(?:fewer|less)\s+than\s+(\d{{1,4}})\s+{_COUNTED}", "ITEMMIN", "min_interactions", int),
    (r"\bratings?\s+(?:of\s+)?(?:at\s+least|>=|≥)\s+(\d(?:\.\d)?)|\b(?:at\s+least|>=|≥)\s+(\d(?:\.\d)?)\s+stars?\b"
     r"|\b(\d(?:\.\d)?)[\s-]?stars?\s+(?:or\s+(?:more|higher|above)|and\s+(?:above|up))", "MINRATING", "min_rating", float),
]
FILTER_CUES = re.compile(
    r"\b(?:inactive|least[\s-]+(?:popular|active)|rare|unpopular|infrequent|cold)\s+(?:users?|items?|movies?|films?|artists?)\b"
    r"|\bratings?\s+(?:above|over|greater\s+than|higher\s+than|below|under)\s+\d"
    r"|\b(?:users?|items?|movies?|artists?)\s+with\s+(?:fewer|less|more)\s+than\s+\d+", re.I)
FILTER_WORD = re.compile(r"(?<!collaborative\s)\bfilter(?:s|ed|ing)?\b|\bk[\s-]?core\b", re.I)


def _filters(text: str, mask: _Mask) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(filters in sentence order, questions)"""

    found: List[Tuple[int, Dict[str, Any]]] = []
    both = rf"\b(?:users?\s+and\s+(?:items?|movies?|films?|artists?)|(?:items?|movies?|films?|artists?)\s+and\s+users?)\s+(?:with|having|that\s+have|have|has)\s+{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}"
    for match in re.finditer(both, text, re.I):
        mask.add(*match.span())
        found += [(match.start(), {"name": "USERMIN", "params": {"min_interactions": int(match.group(1))}}),
                  (match.start() + 1, {"name": "ITEMMIN", "params": {"min_interactions": int(match.group(1))}})]
    paired = (rf"\b{_AT_LEAST}\s+(\d{{1,4}})\s+{_COUNTED}\s+per\s+(user|item|movie|film|artist)\s+and\s+(?:{_AT_LEAST}\s+)?(\d{{1,4}})\s+"
              rf"(?:{_COUNTED}\s+)?per\s+(user|item|movie|film|artist)\b")
    for match in re.finditer(paired, text, re.I):
        mask.add(*match.span())
        for value, side, offset in ((match.group(1), match.group(2), 0), (match.group(3), match.group(4), 1)):
            found.append((match.start() + offset, {"name": "USERMIN" if side.lower() == "user" else "ITEMMIN",
                                                   "params": {"min_interactions": int(value)}}))
    for pattern, name, parameter, cast in FILTER_RULES:
        for match in re.finditer(pattern, text, re.I):
            if mask.covers(*match.span()):
                continue
            mask.add(*match.span())
            value = next(group for group in match.groups() if group is not None)
            found.append((match.start(), {"name": name, "params": {parameter: cast(value)}}))
    questions = []
    cues = [match for match in FILTER_CUES.finditer(text) if not mask.covers(*match.span())]
    if not found:
        cues += [match for match in FILTER_WORD.finditer(text) if not mask.covers(*match.span())]
    if cues:
        phrase = text[cues[0].start():cues[0].end()]
        questions.append(f"Which filter should be applied to the data ('{phrase}')? The harness reads a k-core, a minimum "
                         "number of interactions per user or per item, and a minimum rating.")
    # an N-core already keeps only users and items with at least N interactions: the same minimums are its definition
    cores = {item["params"]["min_interactions"] for _, item in found if item["name"] == "ITERATIVEKCORE"}
    found = [(start, item) for start, item in found
             if not (item["name"] in ("USERMIN", "ITEMMIN") and item["params"].get("min_interactions") in cores)]
    return [item for _, item in sorted(found, key=lambda pair: pair[0])], questions


# ---- seeds and budget ---------------------------------------------------------------
def _seeds(text: str) -> Tuple[Optional[int], Optional[str]]:
    """(number of model seeds, question)"""

    counts: Set[int] = set()
    qualifier = r"(?:(?:different|distinct|random|separate|independent|model|various)\s+){0,2}"
    for pattern in (rf"\b{_N}\s+{qualifier}seeds?\b",
                    rf"\b{_N}\s+{qualifier}(?:times|runs|repetitions|repeats|trials|executions)\b",
                    rf"\b{_N}x\b"):
        counts.update(_number(value) for value in re.findall(pattern, text, re.I))
    if re.search(r"\btwice\b", text, re.I):
        counts.add(2)
    if re.search(r"\bthrice\b", text, re.I):
        counts.add(3)
    if len(counts) == 1:
        return counts.pop(), None
    if len(counts) > 1:
        return None, "How many model seeds should be run? The request states more than one number of repetitions."
    vague = [match for match in re.finditer(r"\b(?:different|several|multiple|many|various|some|a few)\s+(?:random\s+)?seeds\b|\brepeat(?:ed|ing|edly)?\b", text, re.I)
             if not re.match(r"[^.;]{0,60}\buntil\b|\s+(?:keeping|removing|dropping|filtering|pruning|applying|discarding)\b", text[match.end():], re.I)]
    if vague:
        return None, "How many model seeds should be run?"
    return None, None


WORD_DURATIONS = (
    (r"\b(?:an?|one)\s+hour\s+and\s+a\s+half\b|\bone\s+and\s+a\s+half\s+hours?\b", 5400),
    (r"\bhalf\s+an?\s+hour\b|\bhalf[\s-]hour\b", 1800),
    (r"\b(?:a\s+)?quarter\s+of\s+an\s+hour\b|\bquarter[\s-]hour\b", 900),
    (r"\b(?:an|one)\s+hour\b", 3600),
)
TIME_WORDS = (r"\b(?:hours?|hrs?|minutes?|mins?|seconds?|secs?|time[\s-]?limit|timeout|time-?out|run[\s-]?time|runtime|"
              r"wall[\s-]?clock|time\s+budget)\b")


def _budget(text: str) -> Tuple[Optional[int], Optional[str]]:
    """(seconds, question)"""

    seconds: Set[int] = set()
    rest = text
    for pattern, value in WORD_DURATIONS:
        for match in re.finditer(pattern, rest, re.I):
            seconds.add(value)
        rest = re.sub(pattern, " ", rest, flags=re.I)
    for value, unit in re.findall(rf"\b{_N}[\s-]*(seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h)\b", rest, re.I):
        scale = 1 if unit.lower().startswith("s") else 60 if unit.lower().startswith("m") else 3600
        seconds.add(_number(value) * scale)
    for value, unit in re.findall(r"\b(\d{4,5})[\s-]*(seconds?|secs?|s)\b", text, re.I):
        seconds.add(int(value))
    if len(seconds) > 1:
        return None, "Which wall-clock budget should be used? The request states more than one duration."
    if not seconds:
        cue = re.search(TIME_WORDS, text, re.I)
        if cue:
            return None, f"Which wall-clock budget should be used ('{cue.group(0)}')? The request mentions time but no duration the harness can read."
    return (seconds.pop() if seconds else None), None


# ---- models -------------------------------------------------------------------------
def _looks_like_a_name(token: str) -> bool:
    """CamelCase, letters mixed with digits, or an acronym: not an ordinary word."""

    bare = token.replace("-", "").replace("_", "").replace("^", "").replace("+", "")
    if bare.upper() in NOT_A_NAME or re.fullmatch(r"(?:top|first|seed|k|at|p|v|n)\d+", bare, re.I):
        return False
    if re.search(r"[a-z][A-Z]", token) or re.search(r"[A-Z]{2,}[a-z]", token):
        return True
    if re.search(r"[A-Za-z]{2,}\d|\d[A-Za-z]{2,}", bare):
        return True
    return bool(re.fullmatch(r"[A-Z]{3,}", bare))


def _models(text: str, catalog: Catalog, mask: _Mask) -> Tuple[List[str], List[str], List[str]]:
    """(models in sentence order, unregistered names, questions)"""

    registry = {_key(name): name for name in catalog.models}
    lookup = {**{alias: target for alias, target in MODEL_ALIASES.items()
                 if not catalog.available or _key(target) in registry}, **registry}
    if not catalog.available:
        lookup = dict(MODEL_ALIASES)

    hits: Dict[int, Tuple[int, str, bool]] = {}  # start -> (end, name, registered)
    questions: List[str] = []

    def taken(start: int, end: int) -> bool:
        return mask.covers(start, end) or any(start < e and s < end for s, (e, _, _) in hits.items())

    tokens = list(TOKEN.finditer(text))
    # 1. registered names and aliases, longest first; a trailing version makes it another name
    for size in (3, 2, 1):
        for i in range(len(tokens) - size + 1):
            group = tokens[i:i + size]
            start, end = group[0].start(), group[-1].end()
            if any(not re.fullmatch(r"[\s-]", text[a.end():b.start()]) for a, b in zip(group, group[1:])) or taken(start, end):
                continue
            name = lookup.get(_key(text[start:end]))
            if name is None:
                continue
            version = re.match(rf"[\s-]+(v?\d+(?:\.\d+)?)\b(?!\s?%)(?!\s*(?:{COUNT_NOUN}))(?!\s*/)(?!\s+(?:different|distinct|random)\b)", text[end:], re.I)
            if version:
                hits[start] = (end + version.end(), text[start:end + version.end()], False)
                continue
            if name in ORDINARY_NAMES and size == 1 and (text[start:end].islower() or name == "RANDOM" or text[start:end].istitle()):
                continue  # decided below, from the position in the sentence
            hits[start] = (end, name, True)
    # 2. tokens that can only be names
    for token in tokens:
        if not taken(*token.span()) and _looks_like_a_name(token.group(0)):
            hits[token.start()] = (token.end(), token.group(0), False)

    # 3. the positions where a model is expected: after a model verb, or joined to a model
    slots: List[Tuple[int, int]] = []
    for verb in re.finditer(rf"\b{MODEL_VERBS}\b\s+", text, re.I):
        # "test set", "the run", "as training data": the word is a noun there
        if re.match(r"(?:set|sets|split|splits|data|dataset|partition|fold|folds|portion|part|interactions?|ratio|users?|items?|under|time|budget)\b",
                    text[verb.end():], re.I) or re.search(r"(?:\b(?:the|a|an|each|every|this|as|for)|\d+%?)\s+$", text[:verb.start()], re.I):
            continue
        stop = SLOT_END.search(text, verb.end())
        slots.append((verb.end(), stop.start() if stop else len(text)))
    for start, stop in slots:
        items, cursor = [], start
        for connector in CONNECTOR.finditer(text, start, stop):
            items.append((cursor, connector.start()))
            cursor = connector.end()
        items.append((cursor, stop))
        names_here = [span for span in items if any(span[0] <= s < span[1] for s in hits)]
        for a, b in items:
            words = list(TOKEN.finditer(text, a, b))
            while words and words[0].group(0).lower() in {"the", "a", "an", "both", "only", "just", "model", "models", "plain", "simple"}:
                words = words[1:]
            if not words or any(a <= s < b for s in hits) or mask.covers(words[0].start(), words[-1].end()):
                continue
            head = words[0]
            rest = [word.group(0).lower() for word in words[1:]]
            single = not rest or all(word in GENERIC for word in rest)
            name = lookup.get(_key(head.group(0)))
            if name and single:
                hits[head.start()] = (head.end(), name, True)
            elif words[-1].group(0).lower() in GENERIC or head.group(0).lower() in GENERIC:
                phrase = text[words[0].start():words[-1].end()]
                if names_here and words[-1].group(0).lower() not in {"experiment", "both", "them", "it", "data", "results"}:
                    questions.append(f"Which model does '{phrase}' refer to?")
            elif len(items) > 1 and names_here and len(words) <= 2:
                phrase = text[words[0].start():words[-1].end()]
                hits[words[0].start()] = (words[-1].end(), phrase, False)
            elif len(items) > 1 and not names_here and len(words) == 1:
                hits[head.start()] = (head.end(), head.group(0), False)

    # 4. an ordinary-word name joined to a model outside a verb slot ("ItemKNN vs Random")
    for token in tokens:
        name = lookup.get(_key(token.group(0)))
        if name in ORDINARY_NAMES and not taken(*token.span()):
            joined = any(CONNECTOR.fullmatch(text[e:token.start()]) or CONNECTOR.fullmatch(text[token.end():s])
                         for s, (e, _, _) in hits.items())
            # "compare ItemKNN with Pop", "ItemKNN compared with the Random baseline": the object of a comparison
            joined = joined or bool(
                re.search(r"\b(?:with|to|against|versus|vs\.?|alongside)\s+(?:the\s+|a\s+|an\s+)?$", text[:token.start()], re.I)
                and re.search(COMPARISON + r"|\bstacks?\s+up\b|\balongside\b", text[:token.start()], re.I)
                and any(s < token.start() for s in hits))
            if joined:
                hits[token.start()] = (token.end(), name, True)

    # 5. a model named only by a generic noun ("a simple baseline", "another model"): asked, never dropped
    for match in re.finditer(r"\b(?:a|an|another|some|any)\s+(?:[A-Za-z-]+\s+){0,2}?(?:baselines?|models?|algorithms?|methods?|"
                             r"approach(?:es)?|recommenders?|competitors?)\b", text, re.I):
        if mask.covers(*match.span()) or any(match.start() <= s < match.end() for s in hits):
            continue
        question = f"Which model does '{match.group(0)}' refer to?"
        if question not in questions:
            questions.append(question)
    for start, (end, _, _) in hits.items():
        mask.add(start, end)

    models: List[str] = []
    unknown: List[str] = []
    for start in sorted(hits):
        _, name, registered = hits[start]
        if name.upper() in {value.upper() for value in models}:
            continue
        models.append(name)
        if not registered:
            unknown.append(name)
    return models, unknown, questions


# ---- safety net -----------------------------------------------------------------------
_EXPLAINED_NUMBERS = CUTOFF_PATTERNS + (
    r"(\d+(?:\.\d+)?\s?%)", r"\b(\d{2}\s?[/-]\s?\d{1,2}(?:\s?[/-]\s?\d{1,2})?)\b",
    rf"\b({_N}\s+(?:(?:different|distinct|random|separate|independent|model|various)\s+){{0,2}}"
    r"(?:seeds?|times|runs?|repetitions?|repeats?|trials?|executions?))\b",
    rf"\b({_N}x)\b", rf"\b({_N}[\s-]*(?:seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h))\b", r"\b(\d{4,5}[\s-]*(?:seconds?|secs?|s))\b",
    r"\b(leave[\s-]\d{1,2}[\s-]out)\b", r"\b(\d{1,2}[\s-]?folds?)\b",
)


def _unread_numbers(text: str, mask: _Mask) -> List[str]:
    """Numbers that no slot used. A number the harness ignores is a request it would silently change."""

    explained = list(mask.spans)
    for pattern in _EXPLAINED_NUMBERS:
        explained += [match.span(1) for match in re.finditer(pattern, text, re.I)]
    unread = []
    for match in re.finditer(r"(?<![\w.@/-])\d+(?:\.\d+)?(?![\w%])", text):
        if not any(a <= match.start() and match.end() <= b for a, b in explained):
            words = text[:match.start()].split()[-3:] + [match.group(0)] + text[match.end():].split()[:2]
            unread.append(" ".join(words))
    return unread


def describe(spec: Dict[str, Any], notes: Sequence[str] = ()) -> str:
    """The specification in plain words, with every value the user did not state marked as a default.

    This is what the user confirms before anything runs.
    """

    said = " ".join(notes).lower()

    def default(*keys: str) -> str:
        return " (default)" if any(key in said for key in keys) else ""

    dataset, split, evaluation = spec["dataset"], spec["split"], spec["evaluation"]
    if str(split.get("strategy", "")).endswith("leave_k_out"):
        held = f"{split['strategy']} with k={split.get('k')}"
    else:
        held = f"{split.get('strategy') or '?'}, test ratio {split.get('ratio')}{default('test ratio')}"
    if split.get("validation_ratio"):
        held += f", validation ratio {split['validation_ratio']}"
    protocol = ("full ranking over every item" if evaluation.get("strategy") == "full"
                else f"sampled, {evaluation.get('num_negatives')} negatives per user")
    filters = ", ".join(f"{item['name']} {item['params']}" for item in spec.get("filtering") or []) or "none"
    lines = [
        f"dataset:     {dataset.get('name')} ({dataset.get('rating_type')} feedback), {dataset.get('path') or 'path not given'}",
        f"models:      {', '.join(model['name'] for model in spec.get('models') or []) or 'none'} ({spec.get('analysis')})",
        f"metrics:     {', '.join(evaluation.get('metrics') or []) or 'none'} at {evaluation.get('top_k')}{default('cutoff')}",
        f"split:       {held}",
        f"evaluation:  {protocol}{default('evaluation protocol', 'negatives')}",
        f"filters:     {filters}",
        f"model seeds: {spec.get('seeds')}{default('model seed')}; split seed {split.get('seed', 42)}, "
        f"evaluation seed {evaluation.get('seed', 42)}",
        f"budget:      {spec.get('budget', {}).get('max_wall_seconds')} s{default('wall-clock budget')}",
    ]
    return "\n".join(lines)


def parse(utterance: str, catalog: Catalog, spec_id: str = "dialogue") -> Proposal:
    """Turn one user sentence into a (possibly incomplete) specification."""

    text = re.sub(r"\s+", " ", utterance).strip()
    mask = _Mask()
    notes: List[str] = []
    questions: List[str] = []

    dataset_name, dataset_path, rating_type = _dataset(text, catalog, mask)
    if dataset_name is None or dataset_path is None:
        questions.append("Which dataset should the run use, and where is it stored?")
    metrics, unknown_metrics, cutoffs = _metrics(text, catalog, mask)
    strategy_eval, num_negatives, eval_question, eval_notes = _evaluation(text, mask)
    filters, filter_questions = _filters(text, mask)
    rating_type, rating_question = _rating_type(text, rating_type)
    strategy, k, split_question, split_notes = _split(text, mask)
    notes.extend(split_notes)
    models, unknown, model_questions = _models(text, catalog, mask)

    if not models:
        questions.append("Which model, or which pair of models to compare?")
    questions.extend(model_questions)
    if not metrics:
        questions.append("Which metric should decide the outcome of the experiment?")
    if split_question:
        questions.append(split_question)
    for extra in (eval_question, rating_question, *filter_questions):
        if extra:
            questions.append(extra)
    notes.extend(eval_notes)

    ratio, validation_ratio, ratio_question = _ratios(text)
    if ratio_question:
        questions.append(ratio_question)
    if ratio is None:
        ratio = 0.1
        if not ratio_question and not (strategy or "").endswith("leave_k_out"):
            notes.append("No test ratio was stated; 0.1 is used as the documented default and shown in the specification.")
    if not cutoffs:
        cutoffs = [10]
        notes.append("No cutoff was stated; top-10 is used and marked as a default.")

    n_seeds, seed_question = _seeds(text)
    if seed_question:
        questions.append(seed_question)
    max_wall, budget_question = _budget(text)
    if budget_question:
        questions.append(budget_question)
    if max_wall is None:
        max_wall = 300
        if not budget_question:
            notes.append("No wall-clock budget was stated; 300 s is used as the documented default.")

    if n_seeds is None and not seed_question:
        notes.append("No number of model seeds was stated; one model seed (0) is used.")
    for phrase in _unread_numbers(text, mask):
        questions.append(f"The request contains a number the harness did not use ('{phrase}'). What should it set?")

    compares = len(models) > 1 or bool(re.search(COMPARISON, text, re.I))
    split: Dict[str, Any] = {"strategy": strategy or "", "ratio": ratio, "validation_ratio": validation_ratio or 0.0}
    if k is not None:
        split["k"] = k
    spec: Dict[str, Any] = {
        "id": spec_id,
        "question": utterance.strip(),
        "dataset": {
            "name": dataset_name or "unspecified",
            "path": dataset_path or "",
            "rating_type": rating_type,
            "license": LICENSES.get(dataset_name or "", ""),
            "has_timestamp": True,
        },
        "split": split,
        "filtering": filters,
        "models": [{"name": name, "params": {}} for name in models],
        "evaluation": {
            "top_k": cutoffs,
            "metrics": metrics,
            "strategy": strategy_eval,
            "num_negatives": num_negatives,
        },
        "seeds": list(range(n_seeds)) if n_seeds else [0],
        "budget": {"max_models": max(1, len(models)), "max_wall_seconds": max_wall},
        "analysis": "comparison" if compares else "single-model",
    }
    return Proposal(spec=spec, questions=questions, notes=notes, unknown_terms=unknown + unknown_metrics)
