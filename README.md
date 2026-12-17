# SpecBridge: A Governance-First Harness for Natural-Language Recommender Experiments

SpecBridge is a harness for running recommender-system experiments from natural-language requests. A request
is turned into a typed experiment specification, checked against explicit rules, and compiled into a
configuration for [WarpRec](https://github.com/sisinflab/warprec) 2.3.0, which validates it. The user confirms
the specification before the experiment runs, and every run writes a manifest that can be replayed.

The repository contains the harness, an evaluation benchmark, and the scripts and result files of four
experiments.

## Repository layout

```
code/specbridge/    the harness, described in code/README.md
code/tests/         pytest tests
benchmark/          the evaluation benchmark, described in benchmark/README.md
analysis/           scripts for the experiments, the scoring and the benchmark
analysis/results/   result files
protocols/          the E1 corpus and the materials of the request study, described in
                    protocols/e4-study/README.md
```

Three folders are not included: `data/` with the datasets, `vendor/warprec/` with the WarpRec clone read by
E1, and `runs/` with the run directories. See [Data](#data).

## Installation

Python 3.12 is required. `requirements.txt` pins the versions used in the experiments, including WarpRec 2.3.0.

```sh
git clone https://github.com/sisinflab/specbridge.git
cd specbridge
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest code/tests -q
```

The experiments ran on an Apple M3 Max, CPU only. The runner starts a local Ray head node when needed. Ray
stops scheduling work when the disk is more than 95% full; in that case set
`RAY_local_fs_capacity_threshold=0.99`.

## Usage

Run the commands from the repository root, with the datasets in `data/`.

```sh
export PYTHONPATH=code

# models, filters, metrics and splitting strategies of the installed WarpRec
.venv/bin/python -m specbridge catalog

# turn a sentence into a proposal: a specification, notes on the defaults, and open questions
.venv/bin/python -m specbridge parse "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%" > proposal.json
.venv/bin/python -c "import json; json.dump(json.load(open('proposal.json'))['spec'], open('spec.json', 'w'), indent=2)"

# apply the governance rules
.venv/bin/python -m specbridge check spec.json

# compile to a WarpRec configuration and validate it with WarpRec
.venv/bin/python -m specbridge compile spec.json --out runs/compiled

# check, compile, print the specification, ask for confirmation, and run
.venv/bin/python -m specbridge run spec.json

# the same, starting from a sentence: defaults and repairs are marked, and a declined run can be revised
.venv/bin/python -m specbridge run --request "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"

# verify a run's manifest, run it again and compare the metrics
.venv/bin/python -m specbridge replay runs/<run-id>/manifest.json

# show every step on one sentence, without running anything
.venv/bin/python -m specbridge demo
```

The `spec` field of any line of `benchmark/governance/specifications.jsonl` can also be used as `spec.json`.

## How it works

1. The planner in `planner.py` maps phrases of the request to specification fields with fixed rules. It asks
   a question when the dataset, the metric or the split is missing, or when it cannot place a number or a
   phrase. Other missing values get defaults, which it lists in its notes, such as the evaluation protocol
   and the time budget. The planner is deterministic and does not use a language model. The rest of the
   harness accepts a specification from any source.
2. The specification schema in `spec.py` is strict, and unknown fields are rejected. Model, split and
   evaluation seeds are separate. A specification is identified by the SHA-256 of its canonical JSON.
3. The 23 governance rules in `governance.py` can block the experiment with a question, repair the
   specification, or warn. After each round of repairs the rules run again, for at most three rounds by
   default. Missing hyperparameters are filled from profiles taken from WarpRec's examples, listed in
   `defaults.py`.
4. The adapter in `adapter.py` compiles the specification into a WarpRec configuration, and WarpRec validates
   it. A specification is accepted only if no rule blocks it and WarpRec accepts the configuration.
5. `run` prints the specification and asks for confirmation. When it starts from a request, it marks the
   values the planner filled in as defaults. It also lists the repairs and warnings of the governance checks.
   If the user declines, `run` asks for the request again with the changes, then checks and shows the new
   experiment. An empty answer stops without running anything. `--yes` confirms in advance, for scripts.
6. The runner in `runner.py` runs WarpRec once per model seed. The deterministic models ItemKNN, UserKNN, EASE
   and Pop run only under the first seed. A run directory contains `spec.json`, one folder per seed with
   `config.yml`, `execution.log` and `results.tsv`, and `manifest.json`.
7. The manifest records the SHA-256 of the dataset and of every configuration, log and result file, the
   specification digest, the seeds, the WarpRec and Python versions, the exit code and the metrics. `replay`
   checks the hashes, the seeds and the WarpRec version, runs the experiment again, and compares each metric
   of each seed with a tolerance of 1e-9.

`code/README.md` lists the modules and their design constraints.

## Benchmark

`benchmark/` contains the data used to evaluate SpecBridge:

| Part | Content |
|---|---|
| Governance cases, E1 | 16 defective and 12 valid specifications with their expected outcome; 12 valid configurations from the WarpRec 2.3.0 documentation, with their specifications; 4 LastFM HetRec 2011 cases; the WarpRec configurations that contain the defects |
| Requests, E4 | 20 scenarios with the expected outcome: 12 specifications, 4 questions and 4 blocks; 60 requests written for them by three people outside the project; 9 additional requests the writers made up |

`benchmark/README.md` describes the files and fields, how the requests were collected, and how to evaluate
another system. `analysis/build_benchmark.py` generates the benchmark from the experiment inputs, and
`analysis/build_benchmark.py --check` verifies that the two still match.

## Experiments

| Experiment | Scripts | Result files | Time on a laptop CPU |
|---|---|---|---|
| E1, harness on the corpus | `build_corpus.py`, `run_e1_governance.py` | `e1_governance.json` | seconds |
| E1, WarpRec alone, documentation configurations, LastFM | `run_e1_native.py` | `e1_native.json` | about 25 min |
| E2, replay and altered manifest | `run_e2.py` | `e2.json` | about 30 min |
| E3, evaluation protocol | `run_e3_grid.py`, `analyze_e3_grid.py` | `e3_grid.json`, `e3_grid_summary.json` | several hours |
| E4, planner on the 60 requests | `score_e4_study.py` | `e4_study.json` | seconds |

Scripts are in `analysis/` and result files in `analysis/results/`. From the repository root:

```sh
.venv/bin/python analysis/prepare_datasets.py
.venv/bin/python analysis/build_corpus.py
.venv/bin/python analysis/run_e1_governance.py
.venv/bin/python analysis/run_e1_native.py
.venv/bin/python analysis/run_e2.py
.venv/bin/python analysis/run_e3_grid.py
.venv/bin/python analysis/analyze_e3_grid.py
.venv/bin/python analysis/score_e4_study.py R1 R2 R3
```

`run_e1_native.py` needs the WarpRec clone in `vendor/warprec/`.

`run_e3_grid.py` skips runs that are already in its result file. Delete `analysis/results/e3_grid.json` to
run all 75 again. The grid covers MovieLens-100K, MovieLens-1M and LastFM.

`convert_e4_sheet.py` converts the returned forms to the CSV files that `score_e4_study.py` reads.

## Results

All numbers below come from the files in `analysis/results/`.

E1, from `e1_native.json` and `e1_governance.json`. WarpRec could represent 14 of the 16 defects. It
rejected 7 and ran the other 7, 5 of them without a warning about the defect. SpecBridge ran none of the 16:
it blocked 13 and repaired 3. It accepted all 24 valid cases. For the 12 documentation configurations,
WarpRec parsed the original and the compiled configuration into the same settings. On LastFM, WarpRec ran
both defective configurations without a warning about the defect, and SpecBridge blocked both.

E2, from `e2.json`. Replay reproduced the recorded metrics of three MovieLens-100K runs: ItemKNN and
EASE, MostPop, and BPR with three seeds. We then changed a copy of the BPR manifest: we replaced the dataset
hash and one configuration hash and added a metric. Replay reported a mismatch and did not run.

E3, from `e3_grid_summary.json`. nDCG@10 on MovieLens-100K, mean and standard deviation over five split and
evaluation seeds, with the model seed fixed. The first row is the reference protocol; each other row changes
one choice.

| Protocol | ItemKNN | EASE |
|---|---|---|
| Temporal hold-out 10%, 99 sampled negatives | 0.4628 ± 0.0048 | 0.4551 ± 0.0016 |
| Random hold-out | 0.5687 ± 0.0093 | 0.5808 ± 0.0062 |
| Test fraction 50% | 0.5694 ± 0.0029 | 0.5202 ± 0.0023 |
| Full ranking | 0.1303 ± 0.0000 | 0.1287 ± 0.0000 |

E4, from `e4_study.json`. All 60 requests got the expected outcome. Of the 36 that should become a
specification, 32 did so at the first turn and 4 after one question, answered with the scenario's values.
None of the 69 sentences, free requests included, was accepted with a specification different from the
intended one. The 95% interval for this error rate is 0 to 5.2%.

## Data

The datasets are not redistributed. Each manifest records the SHA-256 of the file it used.

| Dataset | Source and terms | File | Columns | SHA-256 |
|---|---|---|---|---|
| MovieLens-100K | GroupLens, research use | `data/ml-100k/interactions.csv` | `user_id,item_id,rating,timestamp` | `ff8ecf3b...` |
| MovieLens-1M | GroupLens, research use, no redistribution | `data/ml-1m/interactions.csv` | `user_id,item_id,rating,timestamp` | `811754e8...` |
| LastFM HetRec 2011 | GroupLens HetRec 2011, non-commercial use | `data/lastfm/interactions.csv` | `user_id,item_id,rating`, where rating is the play count; no timestamps | `d1ac9e8f...` |

Download the three archives from GroupLens; the URLs and target folders are listed at the top of
`analysis/prepare_datasets.py`. The script converts them into the files above, identical to those used in
the experiments, and writes `analysis/results/dataset_stats.json`.

E1 also reads the documentation configurations of WarpRec. Clone WarpRec 2.3.0 into `vendor/warprec/`; the
experiments used commit `16a22a07c495a50b71b0264a17352c87c7fcf05a`.

## License

The code and the benchmark are released under the MIT license in [LICENSE](LICENSE). The files in
`benchmark/governance/warprec/` come from WarpRec or are derived from it, and carry WarpRec's MIT copyright
notice. The datasets keep their own terms.
