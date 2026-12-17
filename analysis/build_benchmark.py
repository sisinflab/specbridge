#!/usr/bin/env python3
"""Package the evaluation benchmark into benchmark/.

    .venv/bin/python analysis/build_benchmark.py                 # (re)write benchmark/
    .venv/bin/python analysis/build_benchmark.py --check         # compare benchmark/ with its sources
    .venv/bin/python analysis/build_benchmark.py --against-runs  # also compare the WarpRec defect
                                                                 # configurations with runs/e1-native/

The benchmark is a packaged copy of the inputs the experiments use.

* governance/specifications.jsonl      = protocols/corpus/corpus.jsonl (E1 corpus: 16 defects, 12 valid)
* governance/lastfm_specifications.jsonl the LastFM specifications of analysis/run_e1_native.py (part C)
* governance/warprec/defects/*.yml       the WarpRec configurations of analysis/run_e1_native.py (part A)
* governance/warprec/documentation/      the 12 WarpRec 2.3.0 documentation configurations E1 used (part B),
                                         verbatim, listed in analysis/results/e1_native.json
* governance/warprec_documentation_specifications.jsonl  their translation into specifications (part B)
* requests/scenarios.json              = protocols/e4-study/expected_specifications.json (E4)
* requests/form_sent_to_writers.it.md  = protocols/e4-study/form_sent_to_writers.md
* requests/requests.csv, free_requests.csv  the sentences of protocols/e4-study/sheets_converted/

The WarpRec files need the documentation of WarpRec 2.3.0 in vendor/warprec/ (see README, Data); without it,
--check compares everything else and says which files it skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "benchmark"
CORPUS = EXP / "protocols/corpus/corpus.jsonl"
E4 = EXP / "protocols/e4-study"
E1_RESULTS = EXP / "analysis/results/e1_native.json"
VENDOR = EXP / "vendor/warprec"
WRITERS = ("R1", "R2", "R3")
# The two derived ML-100K files E1 writes before running WarpRec (run_e1_native.prepare_inputs):
# interactions.csv as a TSV, as the guides' loader expects, and interactions.csv without its timestamp column.
TSV = "data/ml-100k/ratings.tsv"
NO_TIMESTAMP = "data/ml-100k/interactions_no_timestamp.csv"
E1_DERIVED = {"runs/e1-native/data/ratings.tsv": TSV, "runs/e1-native/data/ml-100k_no_timestamp.csv": NO_TIMESTAMP}

# The columns of the writers' sheets (protocols/e4-study/sheets_converted/), in English.
FREE_COLUMNS = {"dataset": "dataset", "algoritmi": "models", "misure": "metrics", "cutoff": "cutoffs",
                "divisione": "split", "test_pct": "test_pct", "validazione_pct": "validation_pct",
                "valutazione": "evaluation", "negativi": "negatives", "filtri": "filters", "feedback": "feedback",
                "ripetizioni": "repetitions", "tempo_massimo_secondi": "max_seconds"}


def relative(value):
    """Replace the absolute paths of the machine that ran E1 with paths relative to the repository root."""
    if isinstance(value, dict):
        return {k: relative(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relative(v) for v in value]
    if isinstance(value, tuple):
        return tuple(relative(v) for v in value)
    if isinstance(value, str):
        value = value.replace(str(EXP) + "/", "")
        return E1_DERIVED.get(value, value)
    return value


def jsonl(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def csv_text(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def read_sheet(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- files that need no WarpRec
def plain_files():
    files = {"governance/specifications.jsonl": CORPUS.read_bytes(),
             "requests/scenarios.json": (E4 / "expected_specifications.json").read_bytes(),
             "requests/form_sent_to_writers.it.md": (E4 / "form_sent_to_writers.md").read_bytes()}

    requests, free = [], []
    for writer in WRITERS:
        intended = {row["id"]: row for row in read_sheet(E4 / f"sheets_converted/{writer}_libere.csv")}
        for row in read_sheet(E4 / f"sheets_converted/{writer}.csv"):
            if row["autore"] != writer:
                raise SystemExit(f"{writer}.csv: row of {row['autore']}")
            if row["scenario"].startswith("B"):
                requests.append([f"{writer}-{row['scenario']}", writer, row["scenario"], row["frase"]])
            else:
                meant = intended[row["scenario"]]
                free.append([f"{writer}-{row['scenario']}", writer, row["scenario"], row["frase"]]
                            + [meant[k] for k in FREE_COLUMNS])
    requests.sort(key=lambda r: (r[2], r[1]))
    files["requests/requests.csv"] = csv_text(["request_id", "writer", "scenario", "request"], requests).encode()
    files["requests/free_requests.csv"] = csv_text(["request_id", "writer", "id", "request", *FREE_COLUMNS.values()],
                                                   free).encode()
    return files


# ---------------------------------------------------------------- files built from WarpRec's documentation
def warprec_files():
    sys.path.insert(0, str(EXP / "analysis"))
    import run_e1_native as e1  # noqa: E402  (imports WarpRec and reads its catalogue; runs nothing)
    import yaml  # noqa: E402

    files = {}
    # Part A: the defects written into WarpRec's documentation configurations.
    cases = relative(e1.native_cases(EXP / TSV, EXP / NO_TIMESTAMP))
    for name, case in cases.items():
        if isinstance(case, tuple):          # D12a: a YAML file with a repeated key, written as text
            _, case, override = case
            text = re.sub(r"models:\n(  .*\n)+", override, yaml.safe_dump(case, sort_keys=False))
        else:
            text = yaml.safe_dump(case, sort_keys=False)
        files[f"governance/warprec/defects/{name}.yml"] = text.encode()
    files["governance/warprec/LICENSE"] = (VENDOR / "LICENSE").read_bytes()

    # Part B: the documentation configurations E1 found complete and expressible, and their specifications.
    docs = [row for row in json.loads(E1_RESULTS.read_text())["documentation_configs"]
            if row["native"] == "accepted" and not row["not_expressible"]]
    specs = []
    for row in docs:
        source = VENDOR / row["config"]
        files[f"governance/warprec/documentation/{row['config']}"] = source.read_bytes()
        raw, bad = e1.to_spec(re.sub(r"\W+", "-", row["config"]), yaml.safe_load(source.read_text()))
        if bad:
            raise SystemExit(f"{row['config']}: not expressible now: {bad}")
        specs.append({"id": raw["id"], "source": f"warprec/documentation/{row['config']}", "expected_outcome": "accept",
                      "spec": raw})
    files["governance/warprec_documentation_specifications.jsonl"] = jsonl(specs).encode()

    # Part C: the LastFM specifications: two defects, a variant of D09 and a valid control.
    lastfm = [("lfm-valid", "valid random split", None, "accept", None, {}),
              ("lfm-d09", "temporal split, has_timestamp omitted", "D09", "block", "G006", {"split": "temporal_holdout"}),
              ("lfm-d09t", "temporal split, has_timestamp declared true", "D09", "block", "G006",
               {"split": "temporal_holdout", "has_timestamp": True}),
              ("lfm-d11", "RMSE on implicit feedback", "D11", "block", "G011", {"metrics": ("RMSE",)})]
    files["governance/lastfm_specifications.jsonl"] = jsonl(
        {"id": sid, "case": case, "defect": defect, "expected_outcome": outcome, "expected_finding": finding,
         "spec": e1.lastfm_spec(sid, **kwargs)}
        for sid, case, defect, outcome, finding, kwargs in lastfm).encode()
    return files


def checksums(files):
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())).encode()


def build(with_warprec=True):
    files = plain_files()
    if with_warprec:
        files.update(warprec_files())
    files["checksums.sha256"] = checksums(files)
    return files


# ---------------------------------------------------------------- comparison with the configurations E1 ran
def against_runs(files):
    import yaml

    def comparable(text):
        c = relative(yaml.safe_load(text))
        c.pop("writer", None)
        general = {k: v for k, v in (c.pop("general", None) or {}).items() if k not in ("device", "ray_verbose", "ray_address")}
        return c, general

    problems = 0
    for name in sorted(n for n in files if n.startswith("governance/warprec/defects/")):
        case = Path(name).stem
        ran = EXP / "runs/e1-native/native" / case / "config.yml"
        if not ran.exists():
            print(f"  not found: {ran.relative_to(EXP)}")
            problems += 1
            continue
        same = comparable(ran.read_text()) == comparable(files[name].decode())
        if case.startswith("D12a"):          # the repeated key is lost when parsed: compare the models block as text
            block = lambda t: re.search(r"models:\n(?:  .*\n)+", t).group(0)
            same = same and block(ran.read_text()) == block(files[name].decode())
        print(f"  {'same' if same else 'DIFFERENT'}: {case}")
        problems += not same
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare benchmark/ with its sources, write nothing")
    parser.add_argument("--against-runs", action="store_true",
                        help="also compare the WarpRec defect configurations with those E1 ran (runs/e1-native/)")
    args = parser.parse_args()

    have_vendor = (VENDOR / "config/quick_start.yml").exists()
    if not have_vendor and not args.check:
        raise SystemExit("vendor/warprec/ is missing: clone WarpRec 2.3.0 there first (see README, Data)")
    files = build(with_warprec=have_vendor)

    if args.check:
        differences = 0
        for name, data in sorted(files.items()):
            if name == "checksums.sha256" and not have_vendor:
                continue
            path = OUT / name
            if not path.exists() or path.read_bytes() != data:
                print(f"  DIFFERENT: benchmark/{name}")
                differences += 1
        extra = sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file() and p.name != "README.md"
                       and str(p.relative_to(OUT)) not in files)
        if not have_vendor:
            print("  vendor/warprec/ is missing: the WarpRec files and checksums.sha256 were not compared")
            extra = [e for e in extra if not e.startswith("governance/warprec") and e != "checksums.sha256"]
        for name in extra:
            print(f"  not produced by this script: benchmark/{name}")
        differences += len(extra)
        if args.against_runs and have_vendor:
            differences += against_runs(files)
        print("benchmark/ matches its sources" if not differences else f"{differences} difference(s)")
        return 0 if not differences else 1

    readme = (OUT / "README.md").read_bytes() if (OUT / "README.md").exists() else None
    if OUT.exists():
        with tempfile.TemporaryDirectory() as keep:
            if readme is not None:
                Path(keep, "README.md").write_bytes(readme)
            shutil.rmtree(OUT)
            OUT.mkdir()
            if readme is not None:
                (OUT / "README.md").write_bytes(readme)
    for name, data in files.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"wrote {len(files)} files into benchmark/")
    if args.against_runs:
        return 1 if against_runs(files) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
