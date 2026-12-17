# E4: request study

Three writers who did not know the system received a form with 20 scenarios, each describing an experiment
field by field. For each scenario they wrote, in English, the request they would send to an assistant to get
that experiment. They also wrote three requests of their own and filled in what they meant. Each request goes
through the reference planner and the governance rules, and the result is compared with the specification the
scenario describes. The form is in Italian, the writers' language.

| File | Content |
|---|---|
| `form_sent_to_writers.md` | the form each writer received: 20 scenarios and 3 free requests |
| `expected_specifications.json` | the specification each scenario describes and its expected outcome: accept, ask or block |
| `sheets_received/R1.md` to `R3.md` | the forms as returned |
| `sheets_converted/` | the same forms as CSV, written by `analysis/convert_e4_sheet.py` |

```sh
.venv/bin/python analysis/score_e4_study.py R1 R2 R3
```

The scenarios, expected outcomes and requests are also in `benchmark/requests/`.
