#!/usr/bin/env python3
"""E2, first version: determinism, provenance and replay on two specifications.

Its two specifications are reused by ``run_e2_final.py``, which adds model seeds, a stochastic model and an
altered manifest; ``analysis/results/e2_reproducibility.json`` holds the numbers first published.

Two specifications are executed twice from the same typed specification, and the
first execution is replayed from its manifest. The experiment asks a narrow,
checkable question: does the harness reproduce the same metric table, and does
the manifest contain what a reader would need to re-run the study?

Metrics compared are the numbers the backend reports, not hashes of logs: an
execution can be byte-different (timestamps, worker names) and still be
scientifically reproducible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge.runner import execute, replay  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402

RESULTS = HERE / "results"
ENV_ROOT = EXPERIMENTS / ".venv"


def spec_two_models() -> ExperimentSpec:
    return ExperimentSpec.model_validate({
        "id": "e2-two-models",
        "question": "Do ItemKNN and EASE differ on MovieLens-100K under a temporal split?",
        "dataset": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv",
                    "rating_type": "explicit", "license": "MovieLens-100K usage terms",
                    "has_timestamp": True},
        "split": {"strategy": "temporal_holdout", "ratio": 0.1, "validation_ratio": 0.0},
        "models": [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}},
                   {"name": "EASE", "params": {"l2": 100.0}}],
        "evaluation": {"top_k": [10], "metrics": ["nDCG"], "strategy": "sampled", "num_negatives": 99},
        "seeds": [0],
        "budget": {"max_models": 2, "max_wall_seconds": 600},
        "analysis": "comparison",
    })


def spec_popularity() -> ExperimentSpec:
    return ExperimentSpec.model_validate({
        "id": "e2-popularity",
        "question": "What does a non-personalised baseline score on MovieLens-100K?",
        "dataset": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv",
                    "rating_type": "explicit", "license": "MovieLens-100K usage terms",
                    "has_timestamp": True},
        "split": {"strategy": "temporal_holdout", "ratio": 0.1, "validation_ratio": 0.0},
        "models": [{"name": "POP", "params": {}}],
        "evaluation": {"top_k": [10], "metrics": ["nDCG", "Recall"], "strategy": "sampled", "num_negatives": 99},
        "seeds": [7],
        "budget": {"max_models": 1, "max_wall_seconds": 600},
        "analysis": "single-model",
    })


def compare(spec: ExperimentSpec, label: str) -> Dict[str, Any]:
    first = execute(spec, EXPERIMENTS, ENV_ROOT, run_id=f"{label}-run1")
    second = execute(spec, EXPERIMENTS, ENV_ROOT, run_id=f"{label}-run2")
    replayed = replay(first.run_dir / "manifest.json", EXPERIMENTS, ENV_ROOT)

    shared = sorted(set(first.metrics) & set(second.metrics))
    deltas = {key: round(second.metrics[key] - first.metrics[key], 12) for key in shared}
    manifest_keys = ["spec_digest", "config_sha256", "dataset", "seeds", "backend",
                     "python", "platform", "exit_code", "results_sha256", "wall_seconds"]
    return {
        "label": label,
        "run1": first.run_id,
        "run2": second.run_id,
        "exit_codes": [first.exit_code, second.exit_code],
        "n_shared_metrics": len(shared),
        "metrics": first.metrics,
        "max_abs_delta_between_repeats": max((abs(value) for value in deltas.values()), default=None),
        "identical_between_repeats": bool(shared) and all(abs(value) <= 1e-12 for value in deltas.values()),
        "replay": replayed,
        "manifest_complete": all(key in first.manifest for key in manifest_keys),
        "manifest_missing": [key for key in manifest_keys if key not in first.manifest],
        "wall_seconds": [round(first.wall_seconds, 2), round(second.wall_seconds, 2)],
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = [compare(spec_two_models(), "e2-two-models"),
                                     compare(spec_popularity(), "e2-popularity")]
    payload = {
        "n_specs": len(records),
        "all_identical": all(record["identical_between_repeats"] for record in records),
        "all_replayed": all(record["replay"]["status"] == "identical" for record in records),
        "all_manifests_complete": all(record["manifest_complete"] for record in records),
        "records": records,
    }
    (RESULTS / "e2_reproducibility.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ["n_specs", "all_identical", "all_replayed", "all_manifests_complete"]}, indent=2))
    for record in records:
        print(f"\n{record['label']}: repeats identical={record['identical_between_repeats']} "
              f"max|delta|={record['max_abs_delta_between_repeats']} replay={record['replay']['status']} "
              f"manifest_complete={record['manifest_complete']}")
        for key, value in sorted(record["metrics"].items()):
            print(f"   {key:<24} {value:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
