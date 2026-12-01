#!/usr/bin/env python3
"""E4, the dialogue study: score the sheets written by people who did not know the system.

    .venv/bin/python analysis/score_e4_study.py R1 R2 R3                  # the reported result
    .venv/bin/python analysis/score_e4_study.py --current-code R1 R2 R3   # the same sheets, current harness

Materials are in protocols/e4-study/test/: the form sent to the writers, the expected specifications, the sheets
as received and as converted, the protocol, and frozen_code/, a verbatim copy of every file listed in the freeze
manifest written before the first sheet was received (frozen_code/FREEZE.sha256). By default the sheets are scored
with the frozen harness, after checking every hash of that manifest; --current-code scores them with code/ instead
and writes a separate file, so the two results can be compared.

Measures, fixed in the protocol before any sheet was received:
 1 silent errors over every sentence (scenarios and free requests): accepted at the first turn with a specification
   that differs from the scenario, or from the fields the writer filled in for a free request
 2 "accept" scenarios: exact specification after the planner's questions are answered with the scenario's values
 3 "ask" scenarios: the question on the missing field is asked
 4 "block" scenarios: blocked with the expected code
 5 free requests translated exactly; 6 "accept" scenarios exact at the first turn
Writes analysis/results/e4_study.json (or e4_study_current_code.json).
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import beta

VER = Path(__file__).resolve().parents[1]   # the experiments folder
KIT = VER / "protocols/e4-study/test"
FROZEN = KIT / "frozen_code"
governed = load_catalog = parse = None  # bound by use_harness()


def use_harness(folder: Path) -> None:
    """Import the harness from ``folder`` (the frozen copy, or code/)."""
    global governed, load_catalog, parse
    sys.path.insert(0, str(folder))
    import specbridge
    if Path(specbridge.__file__).resolve().parent != (folder / "specbridge").resolve():
        raise SystemExit(f"specbridge was imported from {specbridge.__file__}, not from {folder}")
    governed, load_catalog, parse = specbridge.governed, specbridge.load_catalog, specbridge.parse

DATA = {"ml-100k": ("data/ml-100k/interactions.csv", "MovieLens-100K usage terms (research use, see dataset README)"),
        "ml-1m": ("data/ml-1m/interactions.csv", "MovieLens-1M usage terms (research use, no redistribution, see dataset README)")}


# Where each file of the freeze manifest (paths of the working copy in which the study was run) is archived.
ARCHIVED = {"fixed/experiments/code/specbridge/": "frozen_code/specbridge/",
            "fixed/experiments/code/tests/": "frozen_code/tests/",
            "checks/": "frozen_code/scripts/",
            "e4_v3/attese_NON_DARE_A_CHI_SCRIVE.json": "expected_specifications.json",
            "e4_v3/PROTOCOLLO.md": "protocol.md",
            "e4_v3/DA_INVIARE.md": "form_sent_to_writers.md"}


def archived(path: str) -> Path:
    for old, new in ARCHIVED.items():
        if path.startswith(old):
            return KIT / (new + path[len(old):] if old.endswith("/") else new)
    raise SystemExit(f"{path} of the freeze manifest has no archived copy")


def check_frozen() -> None:
    lines = [line.split() for line in (FROZEN / "FREEZE.sha256").read_text().splitlines() if line and not line.startswith("#")]
    changed = [path for digest, path in lines if hashlib.sha256(archived(path).read_bytes()).hexdigest() != digest]
    if changed:
        raise SystemExit(f"archived files differ from the freeze manifest: {changed}")
    print(f"freeze manifest: {len(lines)} files, all identical")


def interval(k: int, n: int):
    if n == 0:
        return None
    low = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return [round(k / n, 4), round(float(low), 4), round(float(high), 4)]


def norm_filters(items):
    return sorted((str(name).upper(), json.dumps({k: float(v) for k, v in params.items()}, sort_keys=True)) for name, params in items)


def diffs(g, sp):
    """Every field of the scenario the specification does not reproduce. ``None`` in the gold: not checked."""
    d = []
    ev, split = sp["evaluation"], sp["split"]
    if g["dataset"] and sp["dataset"]["name"] != g["dataset"]:
        d.append(f"dataset={sp['dataset']['name']}")
    if g["models"] and {m["name"].upper() for m in sp["models"]} != {m.upper() for m in g["models"]}:
        d.append(f"models={[m['name'] for m in sp['models']]}")
    if g["metrics"] and {m.upper() for m in ev["metrics"]} != {m.upper() for m in g["metrics"]}:
        d.append(f"metrics={ev['metrics']}")
    if g["cutoffs"] and sorted(ev["top_k"]) != sorted(g["cutoffs"]):
        d.append(f"top_k={ev['top_k']}")
    if g["split"] and split["strategy"] != g["split"]:
        d.append(f"split={split['strategy'] or None}")
    if g["ratio"] is not None and abs(split["ratio"] - g["ratio"]) > 1e-9:
        d.append(f"ratio={split['ratio']}")
    if g["k"] is not None and split.get("k") != g["k"]:
        d.append(f"k={split.get('k')}")
    if abs((split.get("validation_ratio") or 0.0) - g["validation"]) > 1e-9:
        d.append(f"validation={split.get('validation_ratio')}")
    if ev["strategy"] != g["eval"]:
        d.append(f"evaluation={ev['strategy']}")
    elif g["eval"] == "sampled" and ev["num_negatives"] != g["negatives"]:
        d.append(f"negatives={ev['num_negatives']}")
    if norm_filters((f["name"], f["params"]) for f in sp.get("filtering") or []) != norm_filters(g["filters"]):
        d.append(f"filters={sp.get('filtering')}")
    if sp["dataset"]["rating_type"] != g["rating_type"]:
        d.append(f"rating_type={sp['dataset']['rating_type']}")
    if len(sp["seeds"]) != g["seeds"]:
        d.append(f"seeds={len(sp['seeds'])}")
    if g["budget"] and sp["budget"]["max_wall_seconds"] != g["budget"]:
        d.append(f"budget={sp['budget']['max_wall_seconds']}")
    return d


def answer(spec, questions, g):
    """Answer every question of the planner with the scenario's own value (simulated second turn)."""
    sp = copy.deepcopy(spec)
    for q in questions:
        if q.startswith("Which dataset") and g["dataset"]:
            path, licence = DATA[g["dataset"]]
            sp["dataset"].update(name=g["dataset"], path=path, license=licence)
        elif q.startswith("Which evaluation protocol should") and "rank the items" in q:
            sp["evaluation"]["strategy"] = g["eval"]
            sp["evaluation"]["num_negatives"] = g["negatives"]
        elif q.startswith("Which evaluation protocol") and g["split"]:
            sp["split"]["strategy"] = g["split"]
            if g["k"] is not None:
                sp["split"]["k"] = g["k"]
        elif q.startswith("How many sampled negatives"):
            sp["evaluation"]["num_negatives"] = g["negatives"]
        elif q.startswith("Which test ratio") and g["ratio"] is not None:
            sp["split"]["ratio"] = g["ratio"]
        elif q.startswith("Which filter"):
            sp["filtering"] = [{"name": name, "params": params} for name, params in g["filters"]]
        elif q.startswith("Should the interactions be treated"):
            sp["dataset"]["rating_type"] = g["rating_type"]
        elif q.startswith("How many model seeds"):
            sp["seeds"] = list(range(g["seeds"]))
        elif q.startswith("Which wall-clock budget") and g["budget"]:
            sp["budget"]["max_wall_seconds"] = g["budget"]
        elif q.startswith("Which model does") and g["models"]:
            sp["models"] = [{"name": name, "params": {}} for name in g["models"]]
        elif q.startswith("The request contains a number"):  # the user says what the number meant
            if g["cutoffs"]:
                sp["evaluation"]["top_k"] = list(g["cutoffs"])
            if g["budget"]:
                sp["budget"]["max_wall_seconds"] = g["budget"]
            if g["ratio"] is not None:
                sp["split"]["ratio"] = g["ratio"]
            sp["seeds"] = list(range(g["seeds"]))
            sp["evaluation"]["num_negatives"] = g["negatives"]
            sp["filtering"] = [{"name": name, "params": params} for name, params in g["filters"]]
    return sp


def score_sentence(who, sid, sentence, g, cat):
    p = parse(sentence, cat, spec_id=sid)
    first = governed(p.spec, cat, project_root=VER) if p.complete else None
    first_diff = diffs(g, p.spec)
    silent = bool(first and first["accepted"] and (g["expect"] != "accept" or first_diff))
    rec = {"who": who, "id": sid, "expect": g["expect"], "sentence": sentence, "questions": p.questions,
           "unknown_terms": p.unknown_terms, "first_turn": ("asked" if not p.complete else
                                                            "accepted" if first["accepted"] else "blocked:" + ",".join(first["blocked_by"])),
           "first_turn_diff": first_diff, "silent_error": silent}
    kind = g["expect"].split(":")[0]
    if kind == "ask":
        want = {"dataset": "Which dataset", "models": "Which model", "metrics": "Which metric", "split": "Which evaluation protocol"}
        asked = [all(any(q.startswith(want[f]) for q in p.questions) for f in g["missing"])]
        rec["all_missing_asked"] = asked[0]
        rec["extra_questions"] = len(p.questions) - len(g["missing"])
        rec["correct"] = asked[0] and not (first and first["accepted"])
        return rec
    sp = answer(p.spec, p.questions, g)
    final = governed(sp, cat, project_root=VER)
    final_diff = diffs(g, final["spec"] or sp)
    rec.update(final="accepted" if final["accepted"] else "blocked:" + ",".join(final["blocked_by"]), final_diff=final_diff)
    if kind == "translate":  # free requests: the translation is scored; the governance outcome is reported apart
        rec["correct"] = not final_diff
    elif kind == "accept":
        rec["correct"] = final["accepted"] and not final_diff
        rec["exact_first_turn"] = p.complete and bool(first and first["accepted"]) and not first_diff
    else:
        code = g["expect"].split(":")[1]
        bogus = [t for t in p.unknown_terms if t not in g["unknown"]]
        rec["bogus_names"] = bogus
        rec["correct"] = (not final["accepted"]) and code in final["blocked_by"] and not bogus
    return rec


FREE_SPLIT = {"temporale_per_utente": "temporal_holdout", "casuale": "random_holdout", "leave_one_out_ultima": "temporal_leave_k_out",
              "leave_one_out_casuale": "random_leave_k_out", "cold_start_utenti": "user_cold_start", "cold_start_item": "item_cold_start"}
FREE_FILTER = {"kcore": ("ITERATIVEKCORE", "min_interactions"), "utenti_min": ("USERMIN", "min_interactions"),
               "item_min": ("ITEMMIN", "min_interactions"), "voto_min": ("MINRATING", "min_rating")}


def free_gold(row):
    """The writer's own form: only the filled fields are checked; empty fields fall back to 'not checked'."""
    v = {k: (row.get(k) or "").strip() for k in row}
    split = FREE_SPLIT.get(v["divisione"])
    filters = []
    for item in filter(None, (x.strip() for x in v["filtri"].split(";"))):
        key, _, value = item.partition("=")
        if key.strip() in FREE_FILTER:
            name, param = FREE_FILTER[key.strip()]
            filters.append([name, {param: float(value)}])
    return {"dataset": v["dataset"] or None, "models": [m for m in v["algoritmi"].split(";") if m.strip()] or None,
            "metrics": [m for m in v["misure"].split(";") if m.strip()] or None,
            "cutoffs": [int(x) for x in v["cutoff"].split(";") if x.strip()] or None, "split": split,
            "ratio": float(v["test_pct"]) / 100 if v["test_pct"] else None, "k": 1 if split and "leave" in split else None,
            "validation": float(v["validazione_pct"]) / 100 if v["validazione_pct"] else 0.0,
            "eval": {"tutti_gli_item": "full", "negativi_campionati": "sampled"}.get(v["valutazione"], "sampled"),
            "negatives": int(v["negativi"]) if v["negativi"] else 99, "filters": filters,
            "rating_type": {"implicito": "implicit", "esplicito": "explicit"}.get(v["feedback"], "explicit"),
            "seeds": int(v["ripetizioni"]) if v["ripetizioni"] else 1,
            "budget": int(v["tempo_massimo_secondi"]) if v["tempo_massimo_secondi"] else None,
            "expect": "translate", "missing": [], "unknown": []}


def summarize(records):
    by = defaultdict(list)
    for r in records:
        by[r["expect"].split(":")[0]].append(r)
    acc, ask, blk = by["accept"], by["ask"], by["block"]
    scen = defaultdict(lambda: [0, 0])
    for r in acc + ask + blk:
        scen[r["id"]][0] += r["correct"]
        scen[r["id"]][1] += 1
    return {
        "1_accept_correct_after_answers": interval(sum(r["correct"] for r in acc), len(acc)),
        "2_silent_errors_all_sentences": interval(sum(r["silent_error"] for r in acc + ask + blk), len(acc + ask + blk)),
        "3_ask_missing_asked": interval(sum(r["all_missing_asked"] for r in ask), len(ask)),
        "3_ask_with_extra_questions": sum(r["extra_questions"] > 0 for r in ask),
        "4_block_correct": interval(sum(r["correct"] for r in blk), len(blk)),
        "5_accept_exact_first_turn": interval(sum(r["exact_first_turn"] for r in acc), len(acc)),
        "first_turn_outcomes_accept": dict(Counter(r["first_turn"].split(":")[0] for r in acc)),
        "per_scenario_correct": {k: f"{v[0]}/{v[1]}" for k, v in sorted(scen.items())},
        "wrong": [{k: r[k] for k in ("who", "id", "expect", "sentence", "questions", "first_turn", "first_turn_diff") if k in r}
                  | {"final": r.get("final"), "final_diff": r.get("final_diff")} for r in records if not r["correct"]],
    }


def main(argv) -> int:
    current = argv[:1] == ["--current-code"]
    ids = argv[1:] if current else argv
    if not ids:
        raise SystemExit(__doc__)
    if current:
        use_harness(VER / "code")
    else:
        check_frozen()
        use_harness(FROZEN)
    folder = KIT / "sheets_converted"
    gold = json.loads((KIT / "expected_specifications.json").read_text())
    cat = load_catalog()
    records, free = [], []
    for who in ids:
        for row in csv.DictReader((folder / f"{who}.csv").open(encoding="utf-8")):
            sid, sentence = row["scenario"].strip(), (row["frase"] or "").strip()
            if sid in gold and sentence:
                records.append(score_sentence(who, sid, sentence, gold[sid], cat))
            elif sid.startswith("L") and sentence:
                free.append({"who": who, "id": sid, "sentence": sentence})
        forms = folder / f"{who}_libere.csv"
        if forms.exists():
            for row in csv.DictReader(forms.open(encoding="utf-8")):
                for item in free:
                    if item["who"] == who and item["id"] == row["id"].strip():
                        item.update(score_sentence(who, item["id"], item["sentence"], free_gold(row), cat))
    scored = [f for f in free if "correct" in f]
    for f in scored:  # a free request is silent if accepted at the first turn with a field the writer filled in changed
        f["silent_error"] = f["first_turn"] == "accepted" and bool(f["first_turn_diff"])
    everything = records + scored
    out = {"sheets": ids, "harness": "code/" if current else "protocols/e4-study/test/frozen_code/",
           "1_silent_errors_all_sentences_including_free": interval(sum(r["silent_error"] for r in everything), len(everything)),
           "summary": summarize(records),
           "free_requests": {"n": len(free), "with_form": len(scored),
                             "translated_exactly": interval(sum(f["correct"] for f in scored), len(scored)),
                             "governance_after_answers": dict(Counter(f["final"].split(":")[0] for f in scored)),
                             "records": free},
           "records": records}
    name = "e4_study_current_code.json" if current else "e4_study.json"
    (VER / "analysis/results" / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("MAIN (1) silent errors, all sentences including free requests:", out["1_silent_errors_all_sentences_including_free"])
    print(json.dumps({k: v for k, v in out["summary"].items() if k != "wrong"}, indent=1))
    for f in scored:
        if f["silent_error"] or not f["correct"]:
            print("FREE", "SILENT" if f["silent_error"] else "wrong", f["who"], f["id"], f.get("final_diff") or f.get("first_turn_diff"), "|", f["sentence"][:150])
    print("free requests:", {k: v for k, v in out["free_requests"].items() if k != "records"})
    for w in out["summary"]["wrong"]:
        print("WRONG", w["who"], w["id"], w["expect"], w.get("first_turn"), w.get("final"), w.get("final_diff") or w.get("first_turn_diff"),
              "|", w["sentence"][:160])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
