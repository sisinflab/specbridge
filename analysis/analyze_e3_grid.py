#!/usr/bin/env python3
"""Read analysis/results/e3_grid.json (75 runs) and write analysis/results/e3_grid_summary.json. Reads only.

Per dataset, model and variant: nDCG over the five seeds and its ratio to the reference under the same seed;
how often ItemKNN beats EASE (paired: same split, same negatives); how many test rows WarpRec drops because
their item never appears in training (read from each run's log, and re-derived for LastFM without timestamps).
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
SEEDS = (42, 1, 2, 3, 4)
DATASETS = {"ml-100k": "data/ml-100k/interactions.csv", "ml-1m": "data/ml-1m/interactions.csv", "lastfm": "data/lastfm/interactions.csv"}


def stats(values):
    return {"mean": round(statistics.fmean(values), 4), "sd": round(statistics.stdev(values), 4) if len(values) > 1 else None,
            "min": round(min(values), 4), "max": round(max(values), 4), "n": len(values)}


def test_rows(df, ratio):
    n = df.groupby("user_id").size()
    return int((n - np.maximum(np.floor(n * (1 - ratio)), 1)).sum())


def main() -> int:
    grid = json.loads((EXP / "analysis/results/e3_grid.json").read_text())
    runs = {(r["dataset"], r["variant"], r["seed"]): r for r in grid.values()}
    out = {"n_runs": len(grid), "all_ok": all(r["ok"] for r in grid.values()), "cells": {}, "winner": {}, "dropped_test_rows": {}}
    for dataset in DATASETS:
        names = sorted({v for (d, v, _) in runs if d == dataset})
        for model in ("ITEMKNN", "EASE"):
            for variant in names:
                k = 100 if variant == "saturated-cutoff" else 10
                present = [s for s in SEEDS if (dataset, variant, s) in runs]
                cell = {f"nDCG@{k}": stats([runs[(dataset, variant, s)]["metrics"][f"{model}/nDCG@{k}"] for s in present]),
                        f"HitRate@{k}": stats([runs[(dataset, variant, s)]["metrics"][f"{model}/HitRate@{k}"] for s in present])}
                if variant not in ("reference", "saturated-cutoff"):
                    cell["ratio_to_reference_same_seed"] = stats([
                        runs[(dataset, variant, s)]["metrics"][f"{model}/nDCG@10"] / runs[(dataset, "reference", s)]["metrics"][f"{model}/nDCG@10"]
                        for s in present if (dataset, "reference", s) in runs])
                out["cells"][f"{dataset}/{model}/{variant}"] = cell
        for variant in names:
            k = 100 if variant == "saturated-cutoff" else 10
            present = [s for s in SEEDS if (dataset, variant, s) in runs]
            diff = [runs[(dataset, variant, s)]["metrics"][f"ITEMKNN/nDCG@{k}"] - runs[(dataset, variant, s)]["metrics"][f"EASE/nDCG@{k}"]
                    for s in present]
            out["winner"][f"{dataset}/{variant}"] = {"ItemKNN_minus_EASE": stats(diff), "ItemKNN_ahead": f"{sum(x > 0 for x in diff)}/{len(diff)}"}
    # test rows WarpRec drops (items never seen in training), from the logs of the seed-42 runs
    frames = {d: pd.read_csv(EXP / p) for d, p in DATASETS.items()}
    for run_id, r in grid.items():
        if r["seed"] != 42:
            continue
        log_path = EXP / "runs" / run_id / "seed-0/execution.log"
        if not log_path.exists():
            continue
        log = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text(errors="replace"))
        m = re.search(r"Filtered out (\d+) transactions", log)
        total = test_rows(frames[r["dataset"]], 0.5 if "ratio-0.5" in run_id else 0.1)
        dropped = int(m.group(1)) if m else 0
        out["dropped_test_rows"][run_id] = {"test_rows": total, "dropped": dropped, "dropped_pct": round(100 * dropped / total, 1)}
    # LastFM without timestamps, rebuilt from the file order: who is still evaluated, and on which artists
    df = frames["lastfm"]
    n = df.groupby("user_id").user_id.transform("size")
    rank = df.groupby("user_id").cumcount()
    train, test = df[rank < np.maximum(np.floor(n * 0.9), 1)], df[rank >= np.maximum(np.floor(n * 0.9), 1)]
    kept = test[test.item_id.isin(train.item_id)]
    out["lastfm_without_timestamps"] = {
        "test_rows": len(test), "dropped_unseen_items": len(test) - len(kept), "users_with_test": int(test.user_id.nunique()),
        "users_still_evaluated": int(kept.user_id.nunique()),
        "median_train_popularity_of_kept_items": float(kept.item_id.map(train.item_id.value_counts()).median())}
    (EXP / "analysis/results/e3_grid_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k in ("n_runs", "all_ok", "lastfm_without_timestamps")}, indent=1))
    for key, cell in out["cells"].items():
        r = cell.get("ratio_to_reference_same_seed")
        first = next(iter(cell.values()))
        print(f"{key:<48} nDCG {first['mean']:.4f} ± {first['sd'] or 0:.4f}" + (f"   ratio {r['mean']:.3f} [{r['min']:.3f}, {r['max']:.3f}]" if r else ""))
    for key, w in out["winner"].items():
        print(f"{key:<40} ItemKNN-EASE {w['ItemKNN_minus_EASE']['mean']:+.4f} ± {w['ItemKNN_minus_EASE']['sd'] or 0:.4f}  ahead {w['ItemKNN_ahead']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
