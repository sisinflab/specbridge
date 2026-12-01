#!/usr/bin/env python3
"""E1, harness side: what the governance layer does with every item of the corpus.

For every corpus item the script records three verdicts:

1. ``types``: whether the typed specification model accepts the request;
2. ``platform``: whether WarpRec's configuration model accepts the configuration compiled by the
   harness's adapter. The adapter has no place for some of the defective fields (licence, budget,
   timestamps), so this column is not a baseline; the baseline written in WarpRec's own format is
   produced by ``run_e1_native.py``;
3. ``governance``: the harness's rules: accept, repair then accept, or block with a question.

Everything is written to ``analysis/results/e1_governance.{json,csv}`` and printed as a summary.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge import governed, load_catalog  # noqa: E402
from specbridge.adapter import compile_spec  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402

RESULTS = HERE / "results"


def classify(item: Dict[str, Any], catalog) -> Dict[str, Any]:
    raw = item["spec"]
    record: Dict[str, Any] = {
        "id": item["id"],
        "family": item["family"],
        "defect_class": item["defect_class"],
        "expected_finding": item["expected_finding"],
        "expected_outcome": item["expected_outcome"],
    }

    try:
        spec = ExperimentSpec.model_validate(raw)
        record["types"] = "accepted"
    except Exception as error:
        record["types"] = "rejected"
        record["types_error"] = str(error).splitlines()[0][:200]
        spec = None

    if spec is not None:
        compilation = compile_spec(spec, "runs/e1-compiled", project_root=EXPERIMENTS)
        record["platform"] = "accepted" if compilation.backend_validated else "rejected"
        record["platform_error"] = (compilation.validation_error or "")[:200]
    else:
        record["platform"] = "not-compiled"
        record["platform_error"] = ""

    outcome = governed(raw, catalog)
    codes: List[str] = []
    for round_payload in outcome["rounds"]:
        codes.extend(finding["code"] for finding in round_payload["findings"])
    record["governance_codes"] = sorted(set(codes))
    record["questions"] = outcome["questions"]
    if outcome["accepted"] and not codes:
        record["governance"] = "accept"
    elif outcome["accepted"]:
        record["governance"] = "repair"
    else:
        record["governance"] = "block"

    # Did the harness catch the defect through any layer?
    record["caught"] = (
        record["governance"] in {"block", "repair"}
        or record["types"] == "rejected"
        or record["platform"] == "rejected"
    )
    record["expected_finding_hit"] = item["expected_finding"] in record["governance_codes"] if item["expected_finding"] else None
    return record


def summarise(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    defects = [record for record in records if record["family"] == "defect"]
    valid = [record for record in records if record["family"] == "valid"]
    silent = [record for record in defects if record["platform"] == "accepted"]
    repaired = [record for record in records if record["governance"] == "repair"]
    blocked = [record for record in records if record["governance"] == "block"]
    return {
        "n_items": len(records),
        "n_valid": len(valid),
        "n_defect": len(defects),
        "defects_caught": sum(1 for record in defects if record["caught"]),
        "defect_detection_rate": round(sum(1 for record in defects if record["caught"]) / max(1, len(defects)), 4),
        "defects_accepted_by_platform": len(silent),
        "defects_accepted_by_platform_rate": round(len(silent) / max(1, len(defects)), 4),
        "defects_accepted_by_harness": sum(1 for record in defects if record["governance"] == "accept"),
        "repairs_attempted": len(repaired),
        "repairs_accepted": sum(1 for record in repaired if record["governance"] == "repair"),
        "blocks": len(blocked),
        "blocks_with_question": sum(1 for record in blocked if record["questions"]),
        "valid_accepted": sum(1 for record in valid if record["governance"] in {"accept", "repair"}),
        "false_blocks": sum(1 for record in valid if record["governance"] == "block"),
        "false_block_rate": round(sum(1 for record in valid if record["governance"] == "block") / max(1, len(valid)), 4),
        "expected_finding_hits": sum(1 for record in defects if record["expected_finding_hit"]),
        "expected_finding_rate": round(
            sum(1 for record in defects if record["expected_finding_hit"]) / max(1, len(defects)), 4
        ),
        "silent_defect_classes": [record["defect_class"] for record in silent],
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    corpus_path = EXPERIMENTS / "protocols" / "corpus" / "corpus.jsonl"
    items = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    catalog = load_catalog()
    records = [classify(item, catalog) for item in items]
    summary = summarise(records)

    payload = {"catalog": {"backend": catalog.backend, "version": catalog.version,
                           "n_models": len(catalog.models), "n_metrics": len(catalog.metrics)},
               "summary": summary, "records": records}
    (RESULTS / "e1_governance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fields = ["id", "family", "defect_class", "expected_finding", "types", "platform", "governance",
              "caught", "expected_finding_hit", "governance_codes"]
    with (RESULTS / "e1_governance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["governance_codes"] = ";".join(record["governance_codes"])
            writer.writerow(row)

    print(json.dumps(summary, indent=2))
    print("\n--- defects the backend would have accepted silently ---")
    for record in records:
        if record["family"] == "defect":
            print(f"{record['id']:>4} {record['defect_class']:<32} platform={record['platform']:<11} "
                  f"harness={record['governance']:<7} {record['governance_codes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
