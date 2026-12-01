# E4: the dialogue study

People who did not know the system received a form with scenarios (an experiment described field by field)
and wrote, in English, the request they would make to an assistant to obtain it; they also wrote three free
requests of their own and filled in what they meant. Each sentence goes through the reference planner and the
governance rules, and is compared with the specification the scenario describes. The forms, the instructions and
the protocols are in Italian, the writers' language; the sentences are in English.

## test/: the reported study (third collection)

| File | Content |
|---|---|
| `protocol.md` | the protocol of the collection: writers, measures, single scoring run |
| `form_sent_to_writers.md` | the form each writer received: 20 scenarios and 3 free requests |
| `expected_specifications.json` | the specification each scenario describes, and the expected outcome (accept, ask, block) |
| `sheets_received/R1.md` ... `R3.md` | the forms as returned |
| `sheets_converted/` | the same sheets as CSV (`analysis/convert_e4_sheet.py`), and their provenance |
| `frozen_code/` | every file fixed before the first sheet was received, verbatim, and the freeze manifest |

`frozen_code/FREEZE.sha256` was written on 2026-12-01 at 12:44:32 UTC, before any sheet was received. Its paths
are those of the working copy in which the study was run; `analysis/score_e4_study.py` maps each of them to its
archived copy and checks all 19 hashes before scoring:

| Path in the manifest | Archived as |
|---|---|
| `fixed/experiments/code/specbridge/*.py` | `frozen_code/specbridge/*.py` (the harness) |
| `fixed/experiments/code/tests/*.py` | `frozen_code/tests/*.py` |
| `checks/score_e4_v3.py`, `checks/e4_v3_from_md.py` | `frozen_code/scripts/` (the scorer and the converter used) |
| `checks/build_e4_v3_kit.py`, `checks/build_e4_v2_send.py` | `frozen_code/scripts/` (the scripts that wrote the form and the expected specifications) |
| `e4_v3/attese_NON_DARE_A_CHI_SCRIVE.json` | `expected_specifications.json` |
| `e4_v3/PROTOCOLLO.md` | `protocol.md` |
| `e4_v3/DA_INVIARE.md` | `form_sent_to_writers.md` |

The commands in `protocol.md` refer to the same working copy: `checks/e4_v3_from_md.py` corresponds to
`analysis/convert_e4_sheet.py`, `checks/score_e4_v3.py` to `analysis/score_e4_study.py`, and `e4_v3/raccolte/`
to `sheets_converted/`. The protocol asked for at least six writers; the collection was closed at three
(`sheets_converted/PROVENANCE.md`).

```sh
.venv/bin/python analysis/score_e4_study.py R1 R2 R3                  # frozen harness: the reported result
.venv/bin/python analysis/score_e4_study.py --current-code R1 R2 R3   # code/: the same result
```

## development/: the first two collections

They were scored on earlier versions of the planner, and the errors they revealed were corrected before the
third collection; for this reason they are not reported as evidence. Some of their sentences are regression
cases in `code/tests/test_dialogue.py`.

| Folder | Content |
|---|---|
| `first-collection/` | the scenarios sent (`scenarios_sent_to_writers.md`), the expected specifications, and the sheets of five writers (`sheets/P1.csv` ... `P5.csv`) |
| `second-collection/` | protocol, form, expected specifications, the sheets of six writers as received and as converted, and the result on the planner of that time (`result_with_the_planner_of_that_time.json`) |

The second protocol refers to its working copy in the same way (`DA_INVIARE.md` is `form_sent_to_writers.md`,
`attese_NON_DARE_A_CHI_SCRIVE.json` is `expected_specifications.json`, `e4_v2/raccolte/` is `sheets_converted/`).
