# specbridge

The harness: a governance layer between a natural-language request and WarpRec. Python 3.12; it needs
`pydantic` and `PyYAML` besides WarpRec itself.

## Commands

Run from this folder (`python -m specbridge <command>`):

```sh
# the vocabulary of the installed backend: models, filters, metrics, splitting strategies
python -m specbridge catalog

# a sentence becomes a specification proposal, with the questions the planner could not answer
python -m specbridge parse "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"

# the governance rules on a specification
python -m specbridge check spec.json

# compile to a WarpRec configuration and let WarpRec validate it
python -m specbridge compile spec.json --out runs/compiled

# govern, compile, show the specification in plain words (defaults marked) and run it after confirmation;
# --yes confirms in advance, for scripts. Writes a run directory with a manifest.
python -m specbridge run spec.json

# verify the hashes of a manifest, re-execute it and compare every metric of every model seed
python -m specbridge replay ../runs/<run-id>/manifest.json

# the whole flow on one sentence
python -m specbridge demo
```

## Modules

| Module | Responsibility |
|---|---|
| `spec.py` | `ExperimentSpec`: strict typed document with split, evaluation and model seeds; canonical digest |
| `catalog.py` | the backend's vocabulary, read from the installed package; parameter validation delegated to WarpRec's classes |
| `governance.py` | rules with a stated basis, locators, repairs and questions; acceptance only after WarpRec validates the compiled configuration |
| `defaults.py` | hyperparameter profiles taken from WarpRec's published examples, with their source file |
| `adapter.py` | compilation of a specification into a WarpRec configuration, validated by WarpRec |
| `runner.py` | execution with one run per model seed, manifest, result parsing, replay |
| `planner.py` | deterministic reference front-end: a sentence becomes a proposal; what it cannot read becomes a question |
| `cli.py` | the commands above |

## Design constraints

* The harness never calls a language model; it accepts proposals.
* Rules read the specification, the installed catalogue, the header of the data file and WarpRec's
  configuration validators; none reads a log or a metric, so a verdict never requires running anything.
* A blocking finding always carries a question; warnings only inform.
* Nothing a sentence states may disappear: an unknown name, an unread number or an unrecognised filter
  becomes a question, and every value the sentence did not state is shown as a default before the run.
* A run directory is never overwritten; the manifest is the unit of provenance.

## Tests

```sh
python -m pytest tests -q
```
