#!/usr/bin/env python3
"""E3 on three datasets and two models, with five split/evaluation seeds. Writes analysis/results/e3_grid.json.

    .venv/bin/python analysis/run_e3_grid.py              # 75 runs, a few hours on a laptop CPU
    .venv/bin/python analysis/analyze_e3_grid.py          # ratios, seed spread, test rows dropped

What a plausible mistake does to the reported number when it reaches execution: 3 datasets (ML-100K, ML-1M,
LastFM HetRec 2011) x 2 models (ItemKNN, EASE; WarpRec documentation profiles) x 5 variants, each repeated with
seeds 42, 1, 2, 3, 4. Split seed and evaluation seed take the same value; the model seed stays 0 (both models are
deterministic). LastFM has no timestamps: its reference is the random hold-out, and "random instead of temporal"
becomes "temporal without timestamps" (WarpRec then orders the interactions as they appear in the file).
The governance rules are deliberately not applied. Runs already recorded in the results file are not repeated.
Design fixed before the first run (2026-12-01).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ENV = EXP / ".venv"
sys.path.insert(0, str(EXP / "code"))
from specbridge import runner  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402

RESULTS = EXP / "analysis/results/e3_grid.json"
SEEDS = (42, 1, 2, 3, 4)
DATA = {
    "ml-100k": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv", "rating_type": "explicit",
                "license": "MovieLens-100K usage terms", "has_timestamp": True},
    "ml-1m": {"name": "ml-1m", "path": "data/ml-1m/interactions.csv", "rating_type": "explicit",
              "license": "MovieLens-1M usage terms (research, no redistribution)", "has_timestamp": True},
    "lastfm": {"name": "lastfm-hetrec2011", "path": "data/lastfm/interactions.csv", "rating_type": "implicit",
               "license": "HetRec 2011 Last.fm, non-commercial use", "has_timestamp": False},
}
MODELS = [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}}, {"name": "EASE", "params": {"l2": 100.0}}]


def split(strategy, ratio=0.1):
    return {"strategy": strategy, "ratio": ratio, "validation_ratio": 0.0}


def variants(dataset):
    base = "random_holdout" if dataset == "lastfm" else "temporal_holdout"
    other = ("temporal-without-timestamp", "temporal_holdout") if dataset == "lastfm" else ("random-instead-of-temporal", "random_holdout")
    return {
        "reference": ([10], split(base), "sampled"),
        "saturated-cutoff": ([100], split(base), "sampled"),
        other[0]: ([10], split(other[1]), "sampled"),
        "test-ratio-0.5": ([10], split(base, 0.5), "sampled"),
        "full-ranking": ([10], split(base), "full"),
    }


def spec(dataset, variant, seed, top_k, sp, strategy):
    suffix = "" if seed == 42 else f"-s{seed}"
    return ExperimentSpec.model_validate({
        "id": f"e3g-{dataset}-{variant}{suffix}", "question": f"E3 {variant} on {dataset}", "dataset": DATA[dataset],
        "split": {**sp, "seed": seed}, "models": MODELS,
        "evaluation": {"top_k": top_k, "metrics": ["nDCG", "Recall", "HitRate"], "strategy": strategy, "num_negatives": 99,
                       "seed": seed},
        "seeds": [0], "budget": {"max_models": 2, "max_wall_seconds": 3600}, "analysis": "comparison"})


def main() -> int:
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    ray = runner.ensure_backend_ready(ENV)
    try:
        for seed in SEEDS:
            for dataset in DATA:
                for variant, args in variants(dataset).items():
                    s = spec(dataset, variant, seed, *args)
                    if s.id in out and out[s.id]["ok"]:
                        continue
                    o = runner.execute(s, EXP, ENV, run_id=s.id)
                    out[s.id] = {"dataset": dataset, "variant": variant, "seed": seed, "ok": o.ok, "exit_code": o.exit_code,
                                 "wall_seconds": round(o.wall_seconds, 1), "metrics": o.metrics}
                    print(s.id, o.exit_code, round(o.wall_seconds, 1), json.dumps(o.metrics), flush=True)
                    RESULTS.write_text(json.dumps(out, indent=2))
    finally:
        if ray["ray_started"]:
            subprocess.run([str(ENV / "bin/ray"), "stop"], capture_output=True)
    return 0 if len(out) == 75 and all(r["ok"] for r in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
