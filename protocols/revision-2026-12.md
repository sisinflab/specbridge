# Protocol revision, December 2026

`protocol.md` is the protocol written before the first experiments; its content is unchanged and its
deviations are listed at its end. This note records what a verification of the code against the first
draft of the paper found, what changed in the harness, and which experiments replace the first ones.

## What the verification found

| Finding | Consequence for the first draft |
|---|---|
| E1's "no-harness baseline" validated the configuration produced by the harness's own adapter, which drops the fields that carry 5 of the 8 "silently accepted" defects | the 8/16 figure measured the adapter, not WarpRec |
| An empty metric list is accepted by WarpRec (it runs and reports a table without metrics) | D16 is a silent defect for WarpRec, not a schema error |
| The planner added a `Random` model when a sentence mentioned a random split, and dropped unknown names written in lower case | 3 of the 14 "accepted" sentences were the wrong experiment |
| Only `seeds[0]` was executed, while the manifest listed every seed; split and evaluation seeds were not declared | multi-seed results were claimed and never produced |
| E2 used deterministic models only | identical tables were guaranteed by construction |
| Replay checked only the specification digest and the metrics both runs shared | an altered manifest replayed as identical |
| E3 compared nDCG@100 with nDCG@10 (x1.37) and called full ranking a mistake | the range 0.28 to 1.37 mixed different metrics |
| Governance accepted requests WarpRec rejects (leave-one-out without `k`, k-fold on the test set, a filter with a wrong parameter name) | accepted requests could fail at run time |

## What changed in the harness

* Model seeds: one run per seed for stochastic models; deterministic models run once; the split and
  evaluation seeds are fields of the specification, fixed and recorded in the manifest.
* Manifest: lists the seeds executed and hashes every configuration, log and results file; replay verifies
  them before re-executing and compares every metric of every seed.
* Governance: a specification is accepted only if WarpRec validates its compiled configuration (`G101`);
  k-fold on the test set is blocked (`G021`); a temporal split is blocked when the data file has no
  timestamp column (`G006` reads the file); user cold start is accepted when a model can serve users
  without history (`G007`).
* Planner: nothing a sentence states may disappear. Unread numbers, durations, filters and generic model
  references become questions; every value the sentence did not state is shown as a default.
* `run` shows the specification in plain words and executes only after confirmation (`--yes` in scripts).

## Experiments that replace the first ones

| First draft | Replaced by |
|---|---|
| E1 platform column (through the adapter) | `run_e1_native.py`: defects written into WarpRec's own documentation configuration and run; WarpRec's documentation configurations as independent valid requests; real defects on LastFM |
| E2 (two deterministic specifications) | `run_e2_final.py`: the same two specifications, plus BPR on three seeds, replay, and an altered manifest |
| E3 (`run_e3_inflation.py`: one model, one dataset, one run per variant) | `run_e3_grid.py`: three datasets, two models, five split and evaluation seeds |
| E4 (24 sentences written by the authors, scored on acceptance) | `score_e4_study.py`: requests written by people outside the project, scored against the intended specification with the harness frozen before the first sheet |
| Tables (`make_plot_data.py`) | `make_paper_tables.py` |

`run_e3_inflation.py` and `make_plot_data.py` are no longer part of the archive. The numbers of the first
E3 (ItemKNN on MovieLens-100K under seed 42) are reproduced, with differences below 1e-15, by the runs of
`run_e3_grid.py`.

The E4 study had three collections. The first two (5 and 6 writers) were used to find and remove planner
errors and are kept in `e4-study/development/`; only the third (3 writers, new scenarios, harness frozen
before the first sheet, scored once) is reported as evidence. It was closed at three writers instead of
the six its protocol asked for, which widens the interval of the main result.
