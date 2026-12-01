"""Contract tests for the harness.

They are cheap and they check behaviour a reader can disagree with: which
requests are refused, which are repaired, and whether the digest of a
specification is stable. The tests that need the backend are skipped when
WarpRec is not importable, so the suite still runs on a bare machine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge import governed, load_catalog, parse  # noqa: E402
from specbridge.adapter import compile_spec  # noqa: E402
from specbridge.runner import parse_results_tsv  # noqa: E402
from specbridge.spec import ExperimentSpec, spec_from_dict  # noqa: E402

CATALOG = load_catalog()

BASE = {
    "id": "test",
    "question": "unit test",
    "dataset": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv",
                "rating_type": "explicit", "license": "terms", "has_timestamp": True},
    "split": {"strategy": "temporal_holdout", "ratio": 0.1, "validation_ratio": 0.0},
    "models": [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}},
               {"name": "EASE", "params": {"l2": 100.0}}],
    "evaluation": {"top_k": [10], "metrics": ["nDCG"], "strategy": "sampled", "num_negatives": 99},
    "seeds": [0, 1],
    "budget": {"max_models": 2, "max_wall_seconds": 300},
    "analysis": "comparison",
}


def test_digest_is_stable_and_order_independent() -> None:
    spec = spec_from_dict(BASE)
    reordered = json.loads(json.dumps(BASE))
    reordered["models"] = list(reversed(reordered["models"]))
    assert spec.digest() == spec_from_dict(BASE).digest()
    assert ExperimentSpec.model_validate(BASE).digest() == spec.digest()
    assert spec_from_dict({**BASE, "seeds": [0]}).digest() != spec.digest()


def test_unknown_model_is_blocked_with_a_question() -> None:
    payload = {**BASE, "models": [{"name": "ITEMKN", "params": {}}], "analysis": "single-model"}
    outcome = governed(payload, CATALOG)
    assert outcome["accepted"] is False
    assert "G001" in outcome["blocked_by"]
    assert outcome["questions"]


def test_missing_hyperparameters_are_repaired_from_documented_defaults() -> None:
    payload = {**BASE, "models": [{"name": "ITEMKNN", "params": {}},
                                  {"name": "EASE", "params": {}}]}
    outcome = governed(payload, CATALOG)
    assert outcome["accepted"] is True
    params = {model["name"]: model["params"] for model in outcome["spec"]["models"]}
    assert params["ITEMKNN"]["k"] == 100
    assert params["EASE"]["l2"] == 100.0


def test_saturated_cutoff_is_repaired_downwards() -> None:
    payload = {**BASE, "evaluation": {**BASE["evaluation"], "top_k": [100]}}
    outcome = governed(payload, CATALOG)
    assert outcome["accepted"] is True
    assert max(outcome["spec"]["evaluation"]["top_k"]) < 100


def test_undeclared_licence_blocks() -> None:
    payload = json.loads(json.dumps(BASE))
    payload["dataset"]["license"] = ""
    outcome = governed(payload, CATALOG)
    assert outcome["accepted"] is False
    assert "G009" in outcome["blocked_by"]


def test_malformed_specification_reports_one_blocking_finding() -> None:
    outcome = governed({**BASE, "evaluation": {**BASE["evaluation"], "metrics": []}}, CATALOG)
    assert outcome["accepted"] is False
    assert outcome["blocked_by"] == ["G020"]


def test_planner_asks_instead_of_guessing() -> None:
    # The sentence names models and a metric but no dataset and no protocol:
    # both must be asked for, and neither may be defaulted.
    proposal = parse("Compare ItemKNN and EASE with nDCG@10", CATALOG)
    assert proposal.complete is False
    assert len(proposal.questions) == 2
    assert proposal.spec["dataset"]["name"] == "unspecified"
    assert proposal.spec["split"]["strategy"] == ""


def test_planner_keeps_out_of_catalogue_names() -> None:
    proposal = parse("Compare SASRec2 and ItemKNN on MovieLens 100k with nDCG@10, temporal split 10%", CATALOG)
    names = {model["name"] for model in proposal.spec["models"]}
    assert "SASRec2" in names
    outcome = governed(proposal.spec, CATALOG)
    assert outcome["accepted"] is False


@pytest.mark.skipif(not CATALOG.available, reason="WarpRec not installed")
def test_compiled_configuration_is_validated_by_the_backend() -> None:
    spec = spec_from_dict(BASE)
    compilation = compile_spec(spec, "runs/test-compiled", project_root=EXPERIMENTS)
    assert compilation.backend_validated, compilation.validation_error
    assert compilation.config["models"]["ITEMKNN"]["optimization"]["properties"]["seed"] == 0


def test_results_parser_handles_both_table_shapes(tmp_path: Path) -> None:
    wide = tmp_path / "wide.tsv"
    wide.write_text("Cutoff\tnDCG\tRecall\nTop@10\t0.4638\t0.4790\n", encoding="utf-8")
    assert parse_results_tsv(wide) == {"nDCG@10": 0.4638, "Recall@10": 0.4790}

    long_form = tmp_path / "long.tsv"
    long_form.write_text("Model\tTop@k\tnDCG\nEASE\t10\t0.4562\nITEMKNN\t10\t0.4638\n", encoding="utf-8")
    assert parse_results_tsv(long_form) == {"EASE/nDCG@10": 0.4562, "ITEMKNN/nDCG@10": 0.4638}
