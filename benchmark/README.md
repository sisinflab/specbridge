# SpecBridge benchmark

Evaluation data for SpecBridge: `governance/` holds the cases of experiment E1, `requests/` those of
experiment E4. The files are generated from the experiment inputs by `analysis/build_benchmark.py`, and
`checksums.sha256` lists their hashes.

## governance/

- `specifications.jsonl`: 28 specifications, the defective cases D01–D16 and the valid cases V01–V12. Each line
  has the defect class, the rule the case should trigger, the expected outcome and the specification.
- `warprec/documentation/`: 12 valid configurations from the WarpRec 2.3.0 documentation, unchanged.
  `warprec_documentation_specifications.jsonl` has the same configurations written as specifications.
- `lastfm_specifications.jsonl`: defects D09 and D11 on LastFM HetRec 2011, which has no timestamps and only
  implicit feedback, with a variant of D09 and a valid control.
- `warprec/defects/`: the WarpRec configurations E1 runs without SpecBridge, named after the case they test.
  D13 and D14 have none, because WarpRec has no field for a model budget or a dataset license.

Three cases end with a different rule than `expected_finding`: D06 is blocked by G019 and D16 by G020, and
D12 is repaired by G013 and then blocked by G015 because only one model is left. The results are in
`analysis/results/e1_governance.json`.

Dataset paths are relative to the repository root. `data/ml-100k/ratings.tsv` and
`data/ml-100k/interactions_no_timestamp.csv` are derived from `interactions.csv` by `analysis/run_e1_native.py`.

## requests/

- `scenarios.json`: 20 scenarios, B01–B20. Each gives the specification the scenario describes and the expected
  outcome in `expect`: `accept` for 12 scenarios, `ask` for 4, `block:<rule>` for 4. For `ask`, `missing`
  names the field the writer was told to leave out.
- `requests.csv`: the 60 requests, one per writer and scenario.
- `free_requests.csv`: 9 requests the writers made up, with what they meant, using the values of the form.
- `form_sent_to_writers.it.md`: the form the writers received, in Italian.

The authors wrote the scenarios. Three writers from outside the project, who did not know the system, wrote
the requests in English, each on their own. The returned forms are in `protocols/e4-study/`.

## Usage

```sh
.venv/bin/python analysis/run_e1_governance.py
.venv/bin/python analysis/run_e1_native.py
.venv/bin/python analysis/score_e4_study.py R1 R2 R3
```

To evaluate another system, compare its decision on each governance case with `expected_outcome`, and its
output on each request with the scenario in `scenarios.json`.

`analysis/build_benchmark.py` regenerates the benchmark, and `--check` compares it with its sources. The
WarpRec files need a clone of WarpRec in `vendor/warprec/`. The datasets are not included; see the main
README.

## License

MIT, like the rest of the repository. The files in `governance/warprec/` come from WarpRec and keep its MIT
copyright notice.
