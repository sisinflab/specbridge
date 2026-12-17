#!/usr/bin/env python3
"""E1 with a baseline that does not go through SpecBridge, and with valid configurations from WarpRec's documentation.

    .venv/bin/python analysis/run_e1_native.py            # ~25 min (23 WarpRec runs)

A  Native WarpRec. Each defect of the corpus is written into WarpRec's own documentation config
   (config/quick_start.yml; guide 12 complete.yml for the one-model comparison) and run with the WarpRec CLI.
   On LastFM HetRec 2011, which has no timestamps and is implicit feedback, D09 and D11 are real defects.
B  Valid requests written by others: the complete ML-100K configurations of WarpRec's documentation, translated
   field by field into a specification when the specification can express them, then checked by the harness.
   For each accepted one, the compiled configuration is compared with the original after WarpRec parses both.
C  The harness on the LastFM requests of part A.
D  The final table: per defect, native WarpRec next to the harness (analysis/results/e1_governance.json).

Writes analysis/results/e1_native.json. Run analysis/run_e1_governance.py first.
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import yaml

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "code"))
from specbridge import governed, load_catalog  # noqa: E402
from specbridge.adapter import compile_spec  # noqa: E402
from specbridge.runner import ensure_backend_ready, parse_results_tsv  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402
from warprec.utils.config.config import TrainConfiguration  # noqa: E402

ENV = EXP / ".venv"
VENDOR = EXP / "vendor/warprec"
CSV = EXP / "data/ml-100k/interactions.csv"
LFM = EXP / "data/lastfm/interactions.csv"
W = EXP / "runs/e1-native"
CAT = load_catalog()
NOISE = re.compile(r"FutureWarning|DeprecationWarning|authentication|ray\.io|UserWarning|pkg_resources|accelerator|RAY_|"
                   r"PlacementGroupCleaner|file_system_monitor", re.I)


# ---------------------------------------------------------------- inputs
def prepare_inputs():
    (W / "data").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    tsv = W / "data/ratings.tsv"                     # what the guides' movielens_100k() helper writes
    df.to_csv(tsv, sep="\t", index=False)
    nots = W / "data/ml-100k_no_timestamp.csv"       # D09 on ML-100K: the same file without the column
    df.drop(columns="timestamp").to_csv(nots, index=False)
    return tsv, nots


def put(path, value):
    def f(c):
        cur = c
        *head, last = path.split(".")
        for key in head:
            cur = cur[key]
        cur[last] = value
    return f


def variant(base, *changes):
    c = copy.deepcopy(base)
    for change in changes:
        change(c)
    return c


DUPLICATE = "models:\n  ItemKNN:\n    k: 100\n    similarity: cosine\n  ItemKNN:\n    k: 50\n    similarity: cosine\n"


def native_cases(tsv, nots):
    quick = yaml.safe_load((VENDOR / "config/quick_start.yml").read_text())
    quick["reader"]["local_path"] = str(CSV)
    complete = yaml.safe_load((VENDOR / "guides/12-cross-paradigm-benchmarking/configs/complete.yml").read_text())
    complete["reader"]["local_path"] = str(tsv)

    def no_timestamp(drop_label):
        def f(c):
            c["reader"]["local_path"] = str(nots)
            if drop_label:
                c["reader"]["labels"].pop("timestamp_label")
        return f

    lfm = variant(quick, put("reader.local_path", str(LFM)), put("reader.rating_type", "implicit"),
                  lambda c: c["reader"]["labels"].pop("timestamp_label"),
                  put("splitter", {"test_splitting": {"strategy": "random_holdout", "ratio": 0.1}}))
    temporal = put("splitter", {"test_splitting": {"strategy": "temporal_holdout", "ratio": 0.1}})
    return {
        "base-quick_start": quick,
        "D01-model-typo": variant(quick, put("models", {"ItemKN": {"k": 100, "similarity": "cosine"}})),
        "D02-model-plausible": variant(quick, put("models", {"SASRec2": {}})),
        "D03-unknown-metric": variant(quick, put("evaluation.metrics", ["nDCG", "NDCG_AT_K"])),
        "D04-unknown-filter": variant(quick, put("filtering", {"k_core": {"k": 5}})),
        "D05-missing-hyperparameters": variant(quick, put("models", {"ItemKNN": {}})),
        "D06-invalid-hyperparameter": variant(quick, put("models", {"ItemKNN": {"k": -5, "similarity": "cosine"}})),
        "D07-saturated-cutoff": variant(quick, put("evaluation.top_k", [100])),
        "D08-impossible-split": variant(quick, put("splitter", {"test_splitting": {"strategy": "temporal_holdout", "ratio": 0.7},
                                                                "validation_splitting": {"strategy": "temporal_holdout", "ratio": 0.4}})),
        "D09a-no-timestamp-column-label-declared": variant(quick, no_timestamp(False)),
        "D09b-no-timestamp-column-no-label": variant(quick, no_timestamp(True)),
        "D10-item-cold-start-pure-CF": variant(quick, put("splitter", {"test_splitting": {"strategy": "item_cold_start", "ratio": 0.1}})),
        "D11-rmse-on-implicit": variant(quick, put("reader.rating_type", "implicit"), put("evaluation.metrics", ["RMSE"])),
        "D12a-duplicate-model-yaml-key": ("yaml", quick, DUPLICATE),
        "D12b-duplicate-model-different-case": variant(quick, put("models", {"ItemKNN": {"k": 100, "similarity": "cosine"},
                                                                             "ITEMKNN": {"k": 50, "similarity": "cosine"}})),
        "D15-one-model-with-significance-test": variant(complete, put("models", {"EASE": {"l2": 100.0}})),
        "D16-empty-metrics": variant(quick, put("evaluation.metrics", [])),
        "LFM-base-random-holdout": lfm,
        "LFM-D09a-temporal-label-declared": variant(lfm, temporal, put("reader.labels.timestamp_label", "timestamp")),
        "LFM-D09b-temporal-no-label": variant(lfm, temporal),
        "LFM-D11-rmse-on-implicit": variant(lfm, put("evaluation.metrics", ["RMSE"])),
    }


NOT_APPLICABLE = {"D13": "WarpRec has no budget field", "D14": "WarpRec has no licence field"}


def run_native(name, case):
    d = W / "native" / name
    if (d / "record.json").exists():
        return json.loads((d / "record.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    text_override = None
    if isinstance(case, tuple):          # a YAML with a repeated key cannot be produced by a dumper
        _, case, text_override = case
    c = copy.deepcopy(case)
    c["writer"] = {"dataset_name": name, "writing_method": "local", "local_experiment_path": str(d / "out")}
    c["general"] = {**(c.get("general") or {}), "device": "cpu", "ray_verbose": 0}
    c["general"].pop("ray_address", None)
    text = yaml.safe_dump(c, sort_keys=False)
    if text_override:
        text = re.sub(r"models:\n(  .*\n)+", text_override, text)
    (d / "config.yml").write_text(text)
    started = time.time()
    with (d / "log.txt").open("w") as log:
        code = subprocess.run([str(ENV / "bin/warprec"), "-c", str(d / "config.yml"), "-p", "train"], cwd=str(W),
                              env={**os.environ, "PATH": f"{ENV / 'bin'}:{os.environ['PATH']}"},
                              stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
    log = re.sub(r"\x1b\[[0-9;]*m", "", (d / "log.txt").read_text(errors="replace"))
    tables = sorted((d / "out").rglob("Overall_Results_*.tsv"))
    notices = sorted({re.sub(r"^.*?WarpRec - ", "", line).strip()[:220] for line in log.splitlines()
                      if ("📢" in line or re.search(r"warn|attention|⚠", line, re.I)) and not NOISE.search(line)
                      and "Validation metric" not in line})
    rec = {"name": name, "exit_code": code, "wall_seconds": round(time.time() - started, 1),
           "metrics": parse_results_tsv(tables[-1]) if tables else {}, "notices": notices}
    (d / "record.json").write_text(json.dumps(rec, indent=2))
    print(f"{name:<42} exit={code} {json.dumps(rec['metrics'])[:110]}", flush=True)
    return rec


# ---------------------------------------------------------------- documentation configs
CANON = {"reader": {"loading_strategy", "data_type", "reading_method", "local_path", "rating_type", "sep", "header", "labels"},
         "evaluation": {"top_k", "metrics", "strategy", "num_negatives"}}
INFRA = re.compile(r"block '(dashboard|run|callbacks)'|optimization\.(cpu_per_trial|gpu_per_trial|max_concurrent_trials|block_size|"
                   r"chunk_size|precision|device|num_gpus|multi_gpu|ddp)")


def to_spec(name, c):
    """Field-by-field translation. Returns (raw specification, what the specification cannot express)."""
    bad = [f"block '{b}'" for b in set(c) - {"reader", "writer", "splitter", "models", "evaluation", "general", "filtering"}]
    bad += [f"reader.{k}" for k in set(c["reader"]) - CANON["reader"]]
    bad += [f"evaluation.{k}" for k in set(c["evaluation"]) - CANON["evaluation"]]
    s = c.get("splitter") or {}
    ts, vs = s.get("test_splitting") or {}, s.get("validation_splitting")
    bad += [f"test_splitting.{k}" for k in set(ts) - {"strategy", "ratio", "k", "seed"}]
    if vs and (set(vs) - {"strategy", "ratio"} or vs.get("strategy") != ts.get("strategy")):
        bad.append("validation_splitting different from the test split")
    for params in c["models"].values():
        for value in (params or {}).values():
            if isinstance(value, list) and value and value[0] in ("grid", "choice", "uniform", "loguniform", "randint"):
                bad.append("hyper-parameter search space")
                break
        bad += [f"optimization.{k}" for k in set(((params or {}).get("optimization") or {})) - {"num_workers", "properties"}]
    models = [{"name": n, "params": p or {}} for n, p in c["models"].items()]
    ev = c["evaluation"]
    split = {"strategy": ts.get("strategy") or "", "ratio": ts.get("ratio", 0.1), "validation_ratio": (vs or {}).get("ratio", 0.0)}
    if "k" in ts:
        split["k"] = ts["k"]
    # the documentation sets no model seed: WarpRec's default is 42, so the request is "seed 42"
    seeds = sorted({((p or {}).get("optimization") or {}).get("properties", {}).get("seed", 42) for p in c["models"].values()})
    raw = {"id": name, "question": name, "split": split, "models": models,
           "dataset": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv", "rating_type": c["reader"]["rating_type"],
                       "license": "MovieLens-100K usage terms (research use)", "has_timestamp": True},
           "filtering": [{"name": k, "params": v or {}} for k, v in (c.get("filtering") or {}).items()],
           "evaluation": {"top_k": ev["top_k"], "metrics": ev["metrics"], "strategy": ev.get("strategy") or "full",
                          "num_negatives": ev.get("num_negatives", 99)},
           "seeds": seeds, "budget": {"max_models": len(models), "max_wall_seconds": 1800},
           "analysis": "comparison" if len(models) > 1 else "single-model"}
    return raw, sorted(set(bad))


SKIP_READER = {"local_path", "sep", "split"}
INFRA_MODEL = {"meta", "device", "cpu_per_trial", "gpu_per_trial", "custom_resources_per_trial", "max_concurrent_trials",
               "label_selector", "num_workers", "block_size", "chunk_size", "checkpoint_to_keep"}


def parsed(cfg):
    """What WarpRec will run, with defaults filled in; paths, output and infrastructure left out."""
    c = copy.deepcopy(cfg)
    with tempfile.TemporaryDirectory() as scratch:
        c["writer"] = {"dataset_name": "q", "writing_method": "local", "local_experiment_path": scratch}
        dump = TrainConfiguration(**c).model_dump()
    out = {"reader": {k: v for k, v in dump["reader"].items() if k not in SKIP_READER}, "splitter": dump["splitter"],
           "evaluation": dump["evaluation"], "filtering": dump["filtering"], "training": dump.get("training"),
           "rerank": dump.get("rerank"), "models": {}}
    for name, block in (dump["models"] or {}).items():
        block = copy.deepcopy(block)
        for key in INFRA_MODEL:
            (block.get("optimization") or {}).pop(key, None)
            block.pop(key, None)
        out["models"][name.upper()] = block
    return out


def differences(a, b, path=""):
    if a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [{"field": path, "documentation": a, "compiled": b}]


def documentation_configs(tsv):
    rows = []
    files = sorted(list((VENDOR / "config").glob("*.yml")) + list((VENDOR / "guides").glob("*/configs/*.yml")))
    for f in files:
        c = yaml.safe_load(f.read_text())
        if not (isinstance(c, dict) and {"reader", "models", "evaluation", "splitter"} <= set(c)):
            continue
        lp = str(c["reader"].get("local_path"))
        if lp not in ("../data/ml-100k/ratings.tsv", "path/to/my/dataset.csv") or f.name in ("full_config.yml", "eval_config.yml"):
            continue
        native = copy.deepcopy(c)
        native["reader"]["local_path"] = str(tsv if lp.endswith("tsv") else CSV)
        added = "writer" not in native
        if added:
            native["writer"] = {"dataset_name": "x", "writing_method": "local", "local_experiment_path": str(W / "work")}
        row = {"config": str(f.relative_to(VENDOR)), "writer_added": added}
        try:
            with tempfile.TemporaryDirectory() as scratch:
                TrainConfiguration(**{**copy.deepcopy(native), "writer": {**native["writer"], "local_experiment_path": scratch}})
            row["native"] = "accepted"
        except Exception as error:  # noqa: BLE001
            row["native"] = "rejected: " + " ".join(str(error).split())[:200]
        raw, bad = to_spec(re.sub(r"\W+", "-", row["config"]), c)
        row["infra_only"] = [b for b in bad if INFRA.search(b)]
        row["not_expressible"] = [b for b in bad if not INFRA.search(b)]
        if row["native"] == "accepted" and not row["not_expressible"]:
            g = governed(raw, CAT, project_root=EXP)
            row.update(governance_accepted=g["accepted"], blocked_by=g["blocked_by"],
                       findings=sorted({f"{x['code']}:{x['severity']}" for r in g["rounds"] for x in r["findings"]}))
            if g["accepted"]:
                comp = compile_spec(ExperimentSpec.model_validate(g["spec"]), "runs/q", project_root=EXP)
                row["compiles"] = comp.ok
                if comp.ok:
                    diff = differences(parsed(native), parsed(comp.config))
                    row["equivalent"], row["differences"] = not diff, diff
        rows.append(row)
        print(f"  {row['config']:<75} native={row['native'][:8]} gov={row.get('governance_accepted')} "
              f"equivalent={row.get('equivalent')}", flush=True)
    return rows


# ---------------------------------------------------------------- harness on LastFM
def lastfm_spec(sid, split="random_holdout", metrics=("nDCG",), has_timestamp=None):
    dataset = {"name": "lastfm-hetrec2011", "path": "data/lastfm/interactions.csv", "rating_type": "implicit",
               "license": "HetRec 2011 Last.fm, non-commercial use"}
    if has_timestamp is not None:
        dataset["has_timestamp"] = has_timestamp
    return {"id": sid, "question": sid, "dataset": dataset, "split": {"strategy": split, "ratio": 0.1},
            "models": [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}}],
            "evaluation": {"top_k": [10], "metrics": list(metrics), "strategy": "sampled", "num_negatives": 99},
            "seeds": [0], "budget": {"max_models": 1, "max_wall_seconds": 600}, "analysis": "single-model"}


def harness(raw):
    g = governed(raw, CAT, project_root=EXP)
    out = {"accepted": g["accepted"], "blocked_by": g["blocked_by"],
           "findings": sorted({f"{f['code']}:{f['severity']}" for r in g["rounds"] for f in r["findings"]})}
    if g["accepted"]:
        out["compiles"] = compile_spec(ExperimentSpec.model_validate(g["spec"]), "runs/q", project_root=EXP).ok
    return out


def outcome(rec):
    if rec["exit_code"] != 0:
        return "rejected"
    if not rec["metrics"]:
        return "runs, no metric"
    return "runs"


def main() -> int:
    tsv, nots = prepare_inputs()
    ray = ensure_backend_ready(ENV)
    try:
        native = {name: run_native(name, case) for name, case in native_cases(tsv, nots).items()}
    finally:
        if ray["ray_started"]:
            subprocess.run([str(ENV / "bin/ray"), "stop"], capture_output=True)
    docs = documentation_configs(tsv)
    lastfm = {"valid random split": harness(lastfm_spec("lfm-valid")),
              "D09 temporal, has_timestamp omitted": harness(lastfm_spec("lfm-d09", split="temporal_holdout")),
              "D09 temporal, has_timestamp declared true": harness(lastfm_spec("lfm-d09t", split="temporal_holdout", has_timestamp=True)),
              "D11 RMSE on implicit": harness(lastfm_spec("lfm-d11", metrics=("RMSE",)))}
    corpus = {r["id"]: r for r in json.loads((EXP / "analysis/results/e1_governance.json").read_text())["records"]}
    table = []
    for i in range(1, 17):
        did = f"D{i:02d}"
        runs = [rec for name, rec in native.items() if name.startswith(did)]
        table.append({"defect": did, "class": corpus[did]["defect_class"],
                      "native_ml100k": sorted({outcome(r) for r in runs}) or [f"not applicable: {NOT_APPLICABLE[did]}"],
                      "native_notices": sorted({n for r in runs for n in r["notices"]}),
                      "harness": corpus[did]["governance"], "harness_codes": corpus[did]["governance_codes"]})
    table.append({"defect": "D09-LFM", "class": "temporal split, file without timestamps",
                  "native_lastfm": [outcome(native["LFM-D09a-temporal-label-declared"]), outcome(native["LFM-D09b-temporal-no-label"])],
                  "harness": lastfm["D09 temporal, has_timestamp omitted"]})
    table.append({"defect": "D11-LFM", "class": "RMSE on implicit feedback",
                  "native_lastfm": [outcome(native["LFM-D11-rmse-on-implicit"])], "harness": lastfm["D11 RMSE on implicit"]})
    expressible = [r for r in docs if r["native"] == "accepted" and not r["not_expressible"]]
    valid = [r for r in corpus.values() if r["family"] == "valid"]
    summary = {
        "native_defects_rejected": sum(t.get("native_ml100k") == ["rejected"] for t in table[:16]),
        "native_defects_run": sum("runs" in " ".join(t.get("native_ml100k", [])) for t in table[:16]),
        "native_not_applicable": sum(t["native_ml100k"][0].startswith("not applicable") for t in table[:16]),
        "harness_defects_blocked_or_repaired": sum(t["harness"] in ("block", "repair") for t in table[:16]),
        "harness_lastfm_defects_blocked": sum(not t["harness"]["accepted"] for t in table[16:]),
        "valid_corpus": f"{sum(r['governance'] == 'accept' for r in valid)}/{len(valid)}",
        "documentation_configs": {"complete_ml100k": len(docs), "accepted_by_warprec": sum(r["native"] == "accepted" for r in docs),
                                  "expressible": len(expressible),
                                  "accepted_by_harness": sum(bool(r.get("governance_accepted")) for r in expressible),
                                  "compile": sum(bool(r.get("compiles")) for r in expressible),
                                  "equivalent_after_parsing": sum(bool(r.get("equivalent")) for r in expressible)},
    }
    out = {"summary": summary, "table": table, "native_runs": native, "documentation_configs": docs, "lastfm_harness": lastfm}
    (EXP / "analysis/results/e1_native.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
