#!/usr/bin/env python3
"""Convert MovieLens-100K, MovieLens-1M and LastFM HetRec 2011 to the CSV format of the experiments.

    .venv/bin/python analysis/prepare_datasets.py

Download first, under the datasets' own terms (none of the files may be redistributed with this archive):
  https://files.grouplens.org/datasets/movielens/ml-100k.zip               -> unzip into data/downloads/ml-100k/
  https://files.grouplens.org/datasets/movielens/ml-1m.zip                 -> unzip into data/downloads/ml-1m/
  https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip -> unzip into data/downloads/lastfm/
Writes data/{ml-100k,ml-1m,lastfm}/interactions.csv and analysis/results/dataset_stats.json, with the SHA-256
of each file (ff8ecf3b..., 811754e8..., d1ac9e8f... for the files used in the paper). The ML-100K file uses
CRLF line endings, as the file of the first experiments did. LastFM has no listening timestamps: its file is
user_id,item_id,rating (rating = play count).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
DL = EXP / "data" / "downloads"
OUT = EXP / "data"
ML100K = EXP / "data" / "ml-100k" / "interactions.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(df: pd.DataFrame, has_ts: bool) -> dict:
    users, items = df.user_id.nunique(), df.item_id.nunique()
    per_user = df.groupby("user_id").size()
    per_item = df.groupby("item_id").size()
    out = {
        "interactions": int(len(df)), "users": int(users), "items": int(items),
        "density_pct": round(100 * len(df) / (users * items), 3),
        "per_user_min_median_max": [int(per_user.min()), float(per_user.median()), int(per_user.max())],
        "items_with_lt5_interactions_pct": round(100 * float((per_item < 5).mean()), 1),
        "top1pct_items_share_of_interactions_pct": round(
            100 * float(per_item.sort_values(ascending=False).head(max(1, items // 100)).sum() / len(df)), 1),
        "has_timestamp": has_ts,
    }
    if has_ts:
        ts = pd.to_datetime(df.timestamp, unit="s")
        out["time_span"] = [str(ts.min().date()), str(ts.max().date())]
    # per-user hold-out at ratio 0.1, as WarpRec's temporal/random hold-out does it
    n = per_user.reindex(df.user_id).to_numpy()
    test_per_user = (n - np.maximum(np.floor(n * 0.9), 1)).astype(int)
    tpu = pd.Series(test_per_user, index=df.user_id).groupby(level=0).first()
    tpu = tpu[tpu > 0]
    out["ratio0.1_mean_test_pos_per_user"] = round(float(tpu.mean()), 2)
    out["ratio0.1_full_vs_sampled_candidates"] = round(float((items - (per_user[tpu.index] - tpu)).mean() / (tpu + 99).mean()), 1)
    return out


def main() -> int:
    report = {}

    # ML-100K: user id | item id | rating | timestamp, tab-separated, in u.data
    if not ML100K.exists():
        raw = pd.read_csv(DL / "ml-100k/ml-100k/u.data", sep="\t", names=["user_id", "item_id", "rating", "timestamp"])
        ML100K.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(ML100K, index=False, lineterminator="\r\n")
    m100 = pd.read_csv(ML100K)
    report["ml-100k"] = stats(m100, True) | {"sha256": sha(ML100K)[:12]}

    # ML-1M: UserID::MovieID::Rating::Timestamp
    m1 = pd.read_csv(DL / "ml-1m/ml-1m/ratings.dat", sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"])
    (OUT / "ml-1m").mkdir(parents=True, exist_ok=True)
    p = OUT / "ml-1m/interactions.csv"
    m1.to_csv(p, index=False)
    report["ml-1m"] = stats(m1, True) | {"sha256": sha(p)[:12]}

    # LastFM HetRec 2011: userID \t artistID \t weight (play count). No listening timestamp.
    lf = pd.read_csv(DL / "lastfm/user_artists.dat", sep="\t").rename(
        columns={"userID": "user_id", "artistID": "item_id", "weight": "rating"})
    (OUT / "lastfm").mkdir(parents=True, exist_ok=True)
    p = OUT / "lastfm/interactions.csv"
    lf.to_csv(p, index=False)
    report["lastfm-hetrec2011"] = stats(lf, False) | {"sha256": sha(p)[:12],
                                                     "file_order": "sorted by user, then artistID"}
    print(json.dumps(report, indent=1))
    (EXP / "analysis/results/dataset_stats.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
