#!/usr/bin/env python3
"""E4, first version: the authors' 24 sentences through the reference planner.

The study reported in the paper is ``score_e4_study.py``; this script is the acceptance check of the first draft.

Twenty-four user sentences are submitted to the reference planner. Fourteen are
complete enough to build a specification, six omit a decision the planner cannot
make, and four name a model the backend does not have.

The experiment measures three things and refuses to measure a fourth:

* completeness: how often a sentence yields a specification that governance
  accepts;
* clarification: how many questions are asked when the sentence is incomplete;
* refusal: whether an out-of-catalogue model name is reported instead of being
  silently substituted.

It does not measure language understanding in general: the planner is a
deterministic reference implementation, not a language model, and the corpus is
written by the authors. What is being tested is the contract, not a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge import governed, load_catalog, parse  # noqa: E402

RESULTS = HERE / "results"
CORPUS = EXPERIMENTS / "protocols" / "dialogue-corpus.json"

UTTERANCES: List[Dict[str, Any]] = [
    {"id": "U01", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"},
    {"id": "U02", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10 and Recall@10, random split 20%"},
    {"id": "U03", "kind": "complete",
     "text": "Compare ItemKNN and EASE on ml-100k, nDCG@10, temporal split 10%"},
    {"id": "U04", "kind": "complete",
     "text": "Compare UserKNN and ItemKNN on MovieLens 100k with HitRate@20, temporal split 15%"},
    {"id": "U05", "kind": "complete",
     "text": "Compare EASE and ItemKNN on MovieLens-100k, nDCG@5, temporal split 10%, three seeds"},
    {"id": "U06", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, under 5 minutes"},
    {"id": "U07", "kind": "complete",
     "text": "Run ItemKNN on MovieLens 100k with nDCG@10, temporal split 10%"},
    {"id": "U08", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG top 10, temporal split 10%"},
    {"id": "U09", "kind": "complete",
     "text": "Compare UserKNN and EASE on MovieLens 100k with Recall@10, random split 10%, four seeds"},
    {"id": "U10", "kind": "complete",
     "text": "Compare ItemKNN and UserKNN on ml-100k with nDCG@10 and HitRate@10, temporal split 10%"},
    {"id": "U11", "kind": "complete",
     "text": "Compare EASE and UserKNN on MovieLens 100k with nDCG@20, temporal split 10%"},
    {"id": "U12", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 5%, under 600 seconds"},
    {"id": "U13", "kind": "complete",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with Precision@10, temporal split 10%"},
    {"id": "U14", "kind": "complete",
     "text": "Compare UserKNN and EASE on MovieLens 100k with nDCG@10, random split 30%, two seeds"},
    {"id": "U15", "kind": "incomplete", "missing": "dataset",
     "text": "Compare ItemKNN and EASE with nDCG@10, temporal split 10%"},
    {"id": "U16", "kind": "incomplete", "missing": "metric",
     "text": "Compare ItemKNN and EASE on MovieLens 100k, temporal split 10%"},
    {"id": "U17", "kind": "incomplete", "missing": "split",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10"},
    {"id": "U18", "kind": "incomplete", "missing": "model",
     "text": "Compare two baselines on MovieLens 100k with nDCG@10, temporal split 10%"},
    {"id": "U19", "kind": "incomplete", "missing": "dataset",
     "text": "Run a ranking experiment with nDCG@10 and a temporal split"},
    {"id": "U20", "kind": "incomplete", "missing": "metric",
     "text": "Compare ItemKNN and EASE on MovieLens 100k with a temporal split of 10%"},
    {"id": "U21", "kind": "out-of-catalogue", "culprit": "SASRec2",
     "text": "Compare SASRec2 and ItemKNN on MovieLens 100k with nDCG@10, temporal split 10%"},
    {"id": "U22", "kind": "out-of-catalogue", "culprit": "LightGCN2",
     "text": "Compare LightGCN2 and EASE on MovieLens 100k with nDCG@10, temporal split 10%"},
    {"id": "U23", "kind": "out-of-catalogue", "culprit": "Bert4RecV2",
     "text": "Compare Bert4RecV2 and ItemKNN on MovieLens 100k with nDCG@10, temporal split 10%"},
    {"id": "U24", "kind": "out-of-catalogue", "culprit": "MultiVAE2",
     "text": "Compare MultiVAE2 and EASE on MovieLens 100k with nDCG@10, temporal split 10%"},
]


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text(json.dumps(UTTERANCES, indent=2), encoding="utf-8")

    catalog = load_catalog()
    records: List[Dict[str, Any]] = []
    for item in UTTERANCES:
        proposal = parse(item["text"], catalog, spec_id=item["id"])
        outcome = governed(proposal.spec, catalog) if proposal.complete else None
        records.append({
            "id": item["id"],
            "kind": item["kind"],
            "missing": item.get("missing"),
            "culprit": item.get("culprit"),
            "complete": proposal.complete,
            "n_questions": len(proposal.questions),
            "questions": proposal.questions,
            "unknown_terms": proposal.unknown_terms,
            "notes": proposal.notes,
            "n_models": len(proposal.spec["models"]),
            "governance_accepted": None if outcome is None else outcome["accepted"],
            "governance_codes": [] if outcome is None else sorted({
                finding["code"]
                for round_payload in outcome["rounds"]
                for finding in round_payload["findings"]
            }),
        })

    complete = [record for record in records if record["kind"] == "complete"]
    incomplete = [record for record in records if record["kind"] == "incomplete"]
    unknown = [record for record in records if record["kind"] == "out-of-catalogue"]

    summary = {
        "n_utterances": len(records),
        "complete_parsed": sum(1 for record in complete if record["complete"]),
        "complete_accepted_by_governance": sum(1 for record in complete if record["governance_accepted"]),
        "complete_rate": round(sum(1 for record in complete if record["governance_accepted"]) / len(complete), 4),
        "incomplete_asked": sum(1 for record in incomplete if not record["complete"]),
        "incomplete_question_rate": round(sum(1 for record in incomplete if not record["complete"]) / len(incomplete), 4),
        "mean_questions_on_incomplete": round(
            sum(record["n_questions"] for record in incomplete) / max(1, len(incomplete)), 2),
        "out_of_catalogue_detected": sum(
            1 for record in unknown if record["culprit"] in record["unknown_terms"]
        ),
        "out_of_catalogue_detection_rate": round(
            sum(1 for record in unknown if record["culprit"] in record["unknown_terms"]) / len(unknown), 4),
        "out_of_catalogue_blocked": sum(1 for record in unknown if not record["complete"] or record["governance_accepted"] is False),
        "n_questions_total": sum(record["n_questions"] for record in records),
    }
    payload = {"summary": summary, "records": records}
    (RESULTS / "e4_dialogue.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for record in records:
        flag = "OK " if (record["complete"] if record["kind"] == "complete" else not record["complete"]) else "!! "
        print(f"{flag}{record['id']} {record['kind']:<18} q={record['n_questions']} "
              f"unknown={record['unknown_terms']} gov={record['governance_accepted']} {record['governance_codes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
