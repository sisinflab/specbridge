#!/usr/bin/env python3
"""E2: determinism, seeds, provenance and replay. Writes analysis/results/e2.json.

    .venv/bin/python analysis/run_e2.py            # ~30 min

1. Two specifications, ItemKNN+EASE and Pop, run twice and replayed.
2. ItemKNN, UserKNN, EASE, Pop under model seeds 0 and 1: identical tables expected.
3. BPR with seeds [0, 1, 2]: one run per seed; replay; a manifest altered in three places must be refused.
4. ItemKNN + BPR with seeds [0, 1]: ItemKNN once, BPR twice.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

FIX = Path(__file__).resolve().parents[1]   # the experiments folder
ENV = FIX / ".venv"
sys.path.insert(0, str(FIX / "code"))
from specbridge import runner  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402

D = {"name": "ml-100k", "path": "data/ml-100k/interactions.csv", "rating_type": "explicit", "license": "MovieLens-100K usage terms",
     "has_timestamp": True}
P = {"ITEMKNN": {"k": 100, "similarity": "cosine"}, "USERKNN": {"k": 100, "similarity": "cosine"}, "EASE": {"l2": 100.0}, "POP": {},
     "BPR": {"embedding_size": 32, "reg_weight": 0.0001, "batch_size": 1024, "epochs": 12, "learning_rate": 0.001,
             "optimization": {"num_workers": 0}}}


def spec(sid, models, seeds):
    return ExperimentSpec.model_validate({
        "id": sid, "question": sid, "dataset": D, "split": {"strategy": "temporal_holdout", "ratio": 0.1},
        "models": [{"name": m, "params": P[m]} for m in models],
        "evaluation": {"top_k": [10], "metrics": ["nDCG", "Recall"], "strategy": "sampled", "num_negatives": 99},
        "seeds": seeds, "budget": {"max_models": 4, "max_wall_seconds": 1800},
        "analysis": "comparison" if len(models) > 1 else "single-model"})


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


def code_digest() -> str:
    files = sorted((FIX / "code").rglob("*.py"))
    return hashlib.sha256(b"".join(f.read_bytes() for f in files if "__pycache__" not in str(f))).hexdigest()


def main() -> int:
    out = {"code_digest": code_digest()}
    ray = runner.ensure_backend_ready(ENV)
    try:
        authors = {}
        for label, make in (("two-models", spec_two_models), ("popularity", spec_popularity)):
            a = runner.execute(make(), FIX, ENV, run_id=f"e2-{label}-1")
            b = runner.execute(make(), FIX, ENV, run_id=f"e2-{label}-2")
            r = runner.replay(a.run_dir / "manifest.json", FIX, ENV)
            authors[label] = {"repeats_identical": a.metrics == b.metrics and bool(a.metrics), "replay": r["status"],
                              "metrics": a.metrics}
        out["specs"] = authors

        det = [runner.execute(spec("e2-det", ["ITEMKNN", "USERKNN", "EASE", "POP"], [s]), FIX, ENV, run_id=f"e2-det{s}") for s in (0, 1)]
        out["deterministic_identical_under_seeds_0_1"] = det[0].metrics == det[1].metrics and bool(det[0].metrics)

        bpr = runner.execute(spec("e2-bpr", ["BPR"], [0, 1, 2]), FIX, ENV, run_id="e2-bpr")
        out["bpr"] = {"ok": bpr.ok, "seeds": bpr.manifest["seeds"],
                      "per_seed_nDCG": {rec["seed"]: rec["metrics"]["BPR/nDCG@10"] for rec in bpr.manifest["runs"]},
                      "summary": bpr.manifest["metrics_summary"]}
        replay = runner.replay(bpr.run_dir / "manifest.json", FIX, ENV)
        out["bpr_replay"] = {k: replay[k] for k in ("status", "n_shared_metrics", "max_abs_delta", "failed_checks")}
        bad = FIX / "runs/e2-bpr-altered"
        shutil.copytree(bpr.run_dir, bad)
        m = json.loads((bad / "manifest.json").read_text())
        m["dataset"]["sha256"] = "0" * 64
        m["runs"][0]["config_sha256"] = "0" * 64
        m["metrics"]["Extra/nDCG@10"] = 0.9
        (bad / "manifest.json").write_text(json.dumps(m))
        t = runner.replay(bad / "manifest.json", FIX, ENV)
        out["altered_manifest"] = {"status": t["status"], "failed": [f["check"] for f in t["failed_checks"]]}

        mixed = runner.execute(spec("e2-mixed", ["ITEMKNN", "BPR"], [0, 1]), FIX, ENV, run_id="e2-mixed")
        out["mixed"] = {"ok": mixed.ok, "runs": [(rec["seed"], rec["models"]) for rec in mixed.manifest["runs"]]}
    finally:
        if ray["ray_started"]:
            subprocess.run([str(ENV / "bin/ray"), "stop"], capture_output=True)
    out["code_digest_after"] = code_digest()
    (FIX / "analysis/results/e2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
