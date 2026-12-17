# specbridge

The SpecBridge harness. It requires Python 3.12, `pydantic`, `PyYAML` and WarpRec.

## Commands

From the repository root, with `PYTHONPATH=code`:

```sh
# models, filters, metrics and splitting strategies of the installed WarpRec
python -m specbridge catalog

# turn a sentence into a proposal: a specification, notes on the defaults, and open questions
python -m specbridge parse "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"

# apply the governance rules to a specification
python -m specbridge check spec.json

# compile to a WarpRec configuration and validate it with WarpRec
python -m specbridge compile spec.json --out runs/compiled

# check, compile, print the specification and run it after confirmation; --yes confirms in advance.
# The run writes a run directory with a manifest.
python -m specbridge run spec.json

# the same from a sentence: defaults and repairs are marked, and a declined run asks for a revised request
python -m specbridge run --request "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"

# verify the hashes in a manifest, run the experiment again and compare each metric of each seed
python -m specbridge replay runs/<run-id>/manifest.json

# show every step on one sentence, without running anything
python -m specbridge demo
```

## Modules

| Module | Contents |
|---|---|
| `spec.py` | `ExperimentSpec`, the specification schema, with separate split, evaluation and model seeds, and its digest |
| `catalog.py` | the models, metrics, filters and splitting strategies of the installed WarpRec; parameter checks use WarpRec's classes |
| `governance.py` | the rules, each with its basis, the location of the problem, and a repair or a question; acceptance requires WarpRec to validate the compiled configuration |
| `defaults.py` | hyperparameter profiles from WarpRec's examples, with the file each comes from |
| `adapter.py` | compilation of a specification into a WarpRec configuration |
| `runner.py` | execution with one run per model seed, where deterministic models run once; manifest, result parsing, replay |
| `planner.py` | the rule-based reference planner: a sentence becomes a proposal, and what it cannot read becomes a question |
| `cli.py` | the commands above |

## Design constraints

- The harness never calls a language model. It accepts specifications from any source.
- The rules read the specification, the WarpRec catalog, the header of the data file and WarpRec's
  configuration validators. None of them reads a log or a metric, so checking a specification never requires
  running it.
- A blocking finding always comes with a question. Warnings do not change the specification.
- The planner does not drop what a sentence says. An unknown name becomes a finding of the rules; a number it
  cannot place or a filter it does not recognize becomes a question. The values the sentence does not state
  are listed in the proposal's notes, and `run --request` marks them as defaults before asking for
  confirmation.
- A run directory is never overwritten. The manifest is the record of a run.

## Tests

```sh
python -m pytest code/tests -q
```
