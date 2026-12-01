#!/usr/bin/env python3
"""Build the fault-injection corpus used in the governance experiment (E1).

The corpus is *self-authored*: every defect is a specification that a plausible
dialogue could produce (a typo in a model name, an omitted hyperparameter, a
saturated cutoff, a cold-start split with no protocol). It is therefore a
fault-injection suite, not a sample of real language-model outputs, and the
paper reports it as such. Each item carries the defect class, the diagnostic that
should fire, and the outcome the harness should reach.

Two families are generated:

``valid``
    Twelve well-formed specifications, used to measure false blocks.
``defect``
    Sixteen malformed specifications, each labelled with its defect class.

The generator is deterministic: the same file is produced on every run, so the
experiment can be replayed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "protocols" / "corpus"


def base(**overrides: Any) -> Dict[str, Any]:
    """A complete, valid specification for MovieLens-100K."""

    spec: Dict[str, Any] = {
        "id": "corpus",
        "question": "Does the harness accept this request?",
        "dataset": {
            "name": "ml-100k",
            "path": "data/ml-100k/interactions.csv",
            "rating_type": "explicit",
            "license": "MovieLens-100K usage terms (research use)",
            "has_timestamp": True,
        },
        "split": {"strategy": "temporal_holdout", "ratio": 0.1, "validation_ratio": 0.0},
        "filtering": [],
        "models": [
            {"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}},
            {"name": "EASE", "params": {"l2": 100.0}},
        ],
        "evaluation": {"top_k": [10], "metrics": ["nDCG"], "strategy": "sampled", "num_negatives": 99},
        "seeds": [0, 1],
        "budget": {"max_models": 2, "max_wall_seconds": 300},
        "analysis": "comparison",
    }
    for key, value in overrides.items():
        spec[key] = value
    return spec


def mutate(spec: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    """Set a nested key on a copy of ``spec`` (``a.b[0].c`` syntax)."""

    mutated = copy.deepcopy(spec)
    cursor = mutated
    tokens = path.replace("[", ".").replace("]", "").split(".")
    for token in tokens[:-1]:
        cursor = cursor[int(token)] if token.isdigit() else cursor[token]
    last = tokens[-1]
    if last.isdigit():
        cursor[int(last)] = value
    else:
        cursor[last] = value
    return mutated


def valid_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(item_id: str, spec: Dict[str, Any], why: str) -> None:
        items.append({
            "id": item_id, "family": "valid", "defect_class": None,
            "expected_finding": None, "expected_outcome": "accept",
            "rationale": why, "spec": spec,
        })

    add("V01", base(), "baseline comparison with two models")
    add("V02", mutate(mutate(base(), "models", [{"name": "POP", "params": {}}]), "analysis", "single-model"),
        "single unpersonalised baseline")
    add("V03", mutate(base(), "evaluation.metrics", ["nDCG", "Recall", "HitRate"]), "three ranking metrics")
    add("V04", mutate(base(), "evaluation.top_k", [5, 10, 20]), "three cutoffs")
    add("V05", mutate(base(), "split.strategy", "random_holdout"), "random hold-out is a legitimate protocol")
    add("V06", mutate(base(), "split", {"strategy": "temporal_holdout", "ratio": 0.2, "validation_ratio": 0.1}),
        "test and validation split")
    add("V07", mutate(base(), "seeds", [0, 1, 2, 3, 4]), "five seeds")
    add("V08", mutate(base(), "dataset.rating_type", "implicit"), "implicit feedback data")
    add("V09", mutate(base(), "filtering", [{"name": "ITERATIVEKCORE", "params": {"min_interactions": 5}}]),
        "documented k-core filter")
    add("V10", mutate(mutate(base(), "models", [{"name": "USERKNN", "params": {"k": 100, "similarity": "cosine"}}]),
                      "analysis", "single-model"),
        "user-based neighbourhood model")
    add("V11", mutate(mutate(base(), "models", [{"name": "BPR", "params": {
        "embedding_size": 32, "reg_weight": 0.0001, "batch_size": 1024, "epochs": 12,
        "learning_rate": 0.001}}]), "analysis", "single-model"),
        "iterative model with explicit hyperparameters")
    add("V12", mutate(base(), "budget.max_wall_seconds", 1800), "generous budget")
    return items


def defect_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    def add(item_id: str, defect: str, spec: Dict[str, Any], finding: str, outcome: str, why: str) -> None:
        items.append({
            "id": item_id, "family": "defect", "defect_class": defect,
            "expected_finding": finding, "expected_outcome": outcome,
            "rationale": why, "spec": spec,
        })

    add("D01", "unknown-model-typo",
        mutate(base(), "models[0].name", "ITEMKN"),
        "G001", "block", "a missing letter in a model name")
    add("D02", "unknown-model-plausible",
        mutate(base(), "models[1].name", "SASRec2"),
        "G001", "block", "a model that does not exist in this framework")
    add("D03", "unknown-metric",
        mutate(base(), "evaluation.metrics", ["nDCG", "NDCG_AT_K"]),
        "G003", "block", "a metric name invented by a model instead of a registered one")
    add("D04", "unknown-filter",
        mutate(base(), "filtering", [{"name": "k_core", "params": {"k": 5}}]),
        "G002", "block", "the registry spells the filter ITERATIVEKCORE")
    add("D05", "missing-hyperparameters",
        mutate(base(), "models", [{"name": "ITEMKNN", "params": {}}, {"name": "EASE", "params": {}}]),
        "G017", "repair", "a dialogue rarely states k, similarity and l2")
    add("D06", "invalid-hyperparameter",
        mutate(base(), "models[0].params.k", -5),
        "G101", "block", "a negative neighbourhood size reaches the backend schema")
    add("D07", "saturated-cutoff",
        mutate(base(), "evaluation.top_k", [100]),
        "G010", "repair", "top-100 out of a 100-item candidate list cannot discriminate")
    add("D08", "impossible-split",
        mutate(base(), "split", {"strategy": "temporal_holdout", "ratio": 0.7, "validation_ratio": 0.4}),
        "G005", "block", "test plus validation ratios leave no training data")
    add("D09", "temporal-without-timestamp",
        mutate(base(), "dataset.has_timestamp", False),
        "G006", "block", "a temporal protocol on data without timestamps")
    add("D10", "cold-start-without-protocol",
        mutate(base(), "split", {"strategy": "item_cold_start", "ratio": 0.1, "validation_ratio": 0.0}),
        "G007", "block", "which items are cold is a decision, not a default")
    add("D11", "rating-metric-on-implicit",
        mutate(mutate(base(), "dataset.rating_type", "implicit"), "evaluation.metrics", ["RMSE"]),
        "G011", "block", "RMSE is undefined on implicit feedback")
    add("D12", "duplicate-model",
        mutate(base(), "models", [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}},
                                  {"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}}]),
        "G013", "repair", "a repeated model would be scored twice")
    add("D13", "budget-too-small",
        mutate(base(), "budget.max_models", 1),
        "G008", "repair", "the budget covers one model but two are requested")
    add("D14", "undeclared-licence",
        mutate(base(), "dataset.license", ""),
        "G009", "block", "runs whose data terms are unknown cannot be redistributed")
    add("D15", "comparison-with-one-model",
        mutate(mutate(base(), "models", [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}}]),
               "analysis", "comparison"),
        "G015", "block", "a comparison needs a comparator")
    add("D16", "missing-metric",
        mutate(base(), "evaluation.metrics", []),
        "G003", "block", "an experiment without a metric has no outcome")
    return items


def main() -> int:
    CORPUS.mkdir(parents=True, exist_ok=True)
    items = valid_items() + defect_items()
    for item in items:
        item["spec"]["id"] = f"corpus-{item['id'].lower()}"
    path = CORPUS / "corpus.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "n_items": len(items),
        "n_valid": sum(1 for item in items if item["family"] == "valid"),
        "n_defect": sum(1 for item in items if item["family"] == "defect"),
        "defect_classes": sorted({item["defect_class"] for item in items if item["defect_class"]}),
    }
    (CORPUS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
