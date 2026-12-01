# Experimental protocol (fixed before execution)

Written 2026-11-21 before any run of E1-E4. Deviations discovered during execution
are listed at the end with the date and the reason; the original text is not
rewritten.

## Object under test

SpecBridge, a governance-first harness between a natural-language proposal and a
WarpRec execution. The object is **not** a recommender and **not** a language model.

## Questions (from `design/research-questions.md`)

* **RQ1** Does the governance layer catch requests the backend would accept silently,
  without rejecting valid ones?
* **RQ2** Do repeated executions of the same specification agree, and does a manifest
  replay?
* **RQ3** How far does one plausible surviving mistake move the reported number?
* **RQ4** Does the front-end ask instead of guessing, and refuse unknown names?

## Environment

| Item | Value |
|---|---|
| Framework | WarpRec 2.3.0 (PyPI), torch 2.15.0, ray 2.60.0 |
| Python | 3.12.7 |
| Data | MovieLens-100K, 100,000 interactions, converted to CSV with header; SHA-256 recorded per run |
| Hardware | Apple M3 Max, CPU only; local Ray head node |
| TeX | Docker image `texlive/texlive:latest` |

## E1: governance under fault injection

* **Instrument:** `protocols/corpus/corpus.jsonl`, produced by
  `analysis/build_corpus.py` (deterministic).
* **Items:** 12 valid + 16 defects in four groups (naming, schema and values,
  semantics, governance). Each defect carries the rule it should trigger.
* **Verdicts per item:** (a) typed specification accepts; (b) WarpRec's
  `TrainConfiguration` accepts the compiled configuration (the *no-harness* baseline);
  (c) governance: accept / repair / block.
* **Metrics:** defect detection rate; silent-acceptance rate of the backend;
  false-block rate on valid items; repair success; share of blocks carrying a
  question.
* **Decision rule fixed in advance:** if the backend accepts a defect and the
  harness also accepts it, that item counts as a *miss* and is reported, not removed.

## E2: determinism and replay

* **Specifications:** S1 two-model comparison (ITEMKNN, EASE), seed 0; S2
  non-personalised baseline (POP) with nDCG and Recall, seed 7.
* **Design:** each specification executed twice, then the first execution replayed
  from its manifest.
* **Metrics:** maximum absolute difference across shared metrics between repeats;
  replay status; presence of ten required manifest fields.
* **Tolerance:** 1e-12 for "identical"; anything larger is reported as a mismatch.

## E3: cost of a surviving mistake

* **Model:** ITEMKNN (k = 100, cosine), chosen because it is deterministic and cheap,
  so the comparison is not confounded by training variance.
* **Variants (one mistake each):** reference (temporal 0.1, sampled 99 negatives,
  top-10); saturated cut-off (top-100); random instead of temporal; test ratio 0.5;
  full ranking instead of sampled.
* **Metrics:** nDCG, Recall, HitRate at the reported cut-off; wall time.
* **Interpretation rule:** the comparison measures protocol sensitivity, not model
  quality. The saturated variant is reported at cut-off 100 and never compared as if
  it were cut-off 10.

## E4: dialogue contract

* **Instrument:** 24 authored sentences (14 complete, 6 underspecified, 4 naming
  models outside the catalogue), `protocols/dialogue-corpus.json`.
* **Front-end:** the deterministic reference planner, not a language model.
* **Metrics:** complete sentences accepted by governance; underspecified sentences that
  produce a question; mean questions; out-of-catalogue names blocked.

## Analysis and artefacts

* Scripts: `analysis/run_e1_governance.py`, `run_e2_reproducibility.py`,
  `run_e3_inflation.py`, `run_e4_dialogue.py`, `make_plot_data.py`.
* Results: `analysis/results/*.json` (+ CSV for E1).
* Plot data and LaTeX fragments: `paper/plot-data/`, `paper/generated/`, produced
  by script, never typed by hand.
* Every execution writes `runs/<run-id>/manifest.json`; runs are never overwritten.

## What this protocol cannot establish

* Nothing about how a language model behaves: no model was used.
* Nothing about other frameworks, other datasets or other model families.
* Nothing about user perception of the dialogue.

## Deviations during execution

| Date | Deviation | Reason |
|---|---|---|
| 2026-11-21 | Corpus item D03 initially used `AUC` as an "unknown metric"; the backend registers AUC, so the item was changed to `NDCG_AT_K`. | The corpus was wrong, not the harness. Recorded because the first E1 run credited the harness with a detection it did not make. |
| 2026-11-21 | Valid items V02, V10, V11 initially kept `analysis = comparison` with a single model, which the harness correctly blocked; the builder was fixed. | Corpus construction error; the three false blocks disappeared after the fix. |
| 2026-11-21 | E1 gained a third channel ("typed specification rejects") after the first run showed that some defects never reach governance. | Discovered by execution; reported as a layer, not merged into the rule set. |
| 2026-11-21 | The dialogue corpus item U06 originally lacked a split; the planner's question was correct, so the sentence was completed rather than the planner changed. | The expectation was wrong, not the harness. |
| 2026-12-01 | E1-E4 revised after a verification of the code against the first draft: E1 gained a baseline written in WarpRec's own format and executed (`run_e1_native.py`), E2 a stochastic model and an altered manifest (`run_e2_final.py`), E3 two more datasets, a second model and five seeds (`run_e3_grid.py`), E4 a study with requests written by people outside the project (`score_e4_study.py`). `run_e3_inflation.py` and `make_plot_data.py` were replaced by `run_e3_grid.py` and `make_paper_tables.py`. | Details and reasons in `revision-2026-12.md`. |
