"""Dialogue contract: no request may become a different experiment without a question, and nothing runs before
the user has seen the specification.

Sentences marked "regression" are requests written by people who did not know the system.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge import cli, governed, load_catalog, parse  # noqa: E402
from specbridge.planner import describe  # noqa: E402

CATALOG = load_catalog()
pytestmark = pytest.mark.skipif(not CATALOG.available, reason="WarpRec not installed")
DATA = " on MovieLens 100k with nDCG@10, random split 10%"


def spec_of(sentence):
    proposal = parse(sentence, CATALOG)
    return proposal, proposal.spec


# ---- durations written in words --------------------------------------------------------
@pytest.mark.parametrize("words, seconds", [("don't go over half an hour", 1800), ("with a max runtime of half an hour", 1800),
                                            ("within an hour", 3600), ("in a quarter of an hour", 900),
                                            ("within an hour and a half", 5400)])
def test_durations_in_words(words, seconds):
    proposal, spec = spec_of(f"Run EASE{DATA}, {words}")
    assert proposal.complete and spec["budget"]["max_wall_seconds"] == seconds


def test_a_time_limit_that_cannot_be_read_is_asked():
    proposal, _ = spec_of(f"Run EASE{DATA}, and keep the runtime short")
    assert any(q.startswith("Which wall-clock budget") for q in proposal.questions)


# ---- several cutoffs after one metric ---------------------------------------------------
@pytest.mark.parametrize("words, cutoffs", [("HitRate at 5 and at 10", [5, 10]), ("nDCG and Recall at 10 and 20", [10, 20]),
                                            ("Recall at 5, 10 and 20", [5, 10, 20]), ("MRR at 10", [10])])
def test_several_cutoffs(words, cutoffs):
    proposal, spec = spec_of(f"Compare ItemKNN and EASE on MovieLens 100k, random split 10%, computing {words}")
    assert proposal.complete and spec["evaluation"]["top_k"] == cutoffs


# ---- "compared with" and generic companions ---------------------------------------------------
@pytest.mark.parametrize("sentence, models", [
    ("I want ItemKNN compared with Pop on MovieLens 100k, nDCG@10, random split 10%", ["ITEMKNN", "POP"]),
    ("Check how ItemKNN compares with the Random baseline on MovieLens 100k, nDCG@10, random split 10%", ["ITEMKNN", "RANDOM"]),
    ("See how UserKNN stacks up against Pop on MovieLens 100k, nDCG@10, random split 10%", ["USERKNN", "POP"]),
])
def test_compared_with(sentence, models):
    proposal, spec = spec_of(sentence)
    assert [m["name"] for m in spec["models"]] == models and proposal.complete


@pytest.mark.parametrize("sentence", [
    "Compare EASE with a simple baseline on MovieLens 100k using nDCG@10 and a random 10% test split.",  # regression
    "Test EASE alongside a simple baseline on MovieLens 100k, evaluating top-10 nDCG on 10% randomly selected test interactions.",  # regression
    "Evaluate EASE and another model on MovieLens 100k with nDCG@10, random split 10%",
    "Benchmark EASE against some strong baseline on MovieLens 100k with nDCG@10, random split 10%",
])
def test_an_unnamed_model_is_asked(sentence):
    proposal, _ = spec_of(sentence)
    assert any(q.startswith("Which model does") for q in proposal.questions)


def test_a_named_baseline_is_not_asked():
    proposal, spec = spec_of("Compare EASE with the Pop baseline on MovieLens 100k, nDCG@10, random split 10%")
    assert proposal.complete and [m["name"] for m in spec["models"]] == ["EASE", "POP"]


# ---- the definition of a k-core is not a second filter, nor a repetition ------------------------
@pytest.mark.parametrize("sentence", [
    "Apply a 5-core filter to MovieLens 100k (only users and items with at least 5 interactions, repeated until it holds for all), "
    "then run EASE and BPR on a random 10% test split and report Precision@10 and Recall@10.",  # regression
    "Compare EASE and BPR on MovieLens 100k using Precision@10 and Recall@10 with a random 10% split. Apply a 5-core filter, "
    "repeatedly keeping only users and items with at least 5 interactions until this condition holds for everyone.",
])
def test_k_core_explained_in_words(sentence):
    proposal, spec = spec_of(sentence)
    assert proposal.complete, proposal.questions
    assert [(f["name"], f["params"]) for f in spec["filtering"]] == [("ITERATIVEKCORE", {"min_interactions": 5})]


def test_users_and_items_with_at_least_n_without_k_core():
    _, spec = spec_of(f"Compare ItemKNN and EASE{DATA}, keeping only users and items with at least 5 interactions")
    assert sorted((f["name"], f["params"]["min_interactions"]) for f in spec["filtering"]) == [("ITEMMIN", 5), ("USERMIN", 5)]


def test_minimum_per_user_and_per_item_in_one_phrase():
    _, spec = spec_of("Evaluate EASE and UserKNN on MovieLens 1M with at least 15 ratings per user and 10 per item, "
                      "Recall@20, random 15% test split")
    assert sorted((f["name"], f["params"]["min_interactions"]) for f in spec["filtering"]) == [("ITEMMIN", 10), ("USERMIN", 15)]


# ---- leave-one-out described without its name ---------------------------------------------
@pytest.mark.parametrize("words", ["leave each user's last interaction out for testing", "hold out every user's latest interaction",
                                   "test on the last interaction of each user"])
def test_leave_last_out_in_words(words):
    proposal, spec = spec_of(f"Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, {words}")
    assert proposal.complete and spec["split"]["strategy"] == "temporal_leave_k_out" and spec["split"]["k"] == 1


# ---- safety net: a number the planner did not use is asked about ----------------------------
@pytest.mark.parametrize("sentence", [f"Compare ItemKNN and EASE{DATA} with seed 42",
                                      f"Compare ItemKNN and EASE{DATA}, and also 30 for good measure"])
def test_an_unused_number_is_asked(sentence):
    proposal, _ = spec_of(sentence)
    assert any("number" in q for q in proposal.questions)


@pytest.mark.parametrize("sentence", [
    "Compare ItemKNN and EASE on MovieLens 1M with nDCG@10 and Recall@20, 80/20 random split, 3 seeds, 49 negatives, 10-minute timeout",
    "Compare ItemKNN and EASE on ML-100k, top-10 nDCG, random 10% test and 10% validation, after a 10-core filter",
    "Run BPR on MovieLens 100k with MAP@5 and MAP@20, temporal leave-one-out, 5 runs with different seeds, max 1800 seconds",
])
def test_numbers_that_are_used_raise_no_question(sentence):
    proposal, _ = spec_of(sentence)
    assert proposal.complete, proposal.questions


# ---- nothing runs before the user has seen the specification ---------------------------------
def test_describe_marks_the_defaults():
    proposal, spec = spec_of(f"Compare ItemKNN and EASE{DATA}")
    text = describe(spec, proposal.notes)
    for part in ("ml-100k", "ITEMKNN", "EASE", "nDCG", "random_holdout", "sampled", "99", "300"):
        assert part in text
    assert text.count("(default)") >= 2


def test_cli_does_not_run_without_confirmation(tmp_path, monkeypatch, capsys):
    proposal, spec = spec_of(f"Compare ItemKNN and EASE{DATA}")
    path = tmp_path / "spec.json"
    import json
    path.write_text(json.dumps(governed(spec, CATALOG)["spec"]))
    ran = []
    monkeypatch.setattr(cli, "execute", lambda *a, **k: ran.append(1))
    answers = iter(["n", ""])            # decline, then leave the revision empty
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code = cli.main(["run", str(path)])
    assert code == 3 and not ran
    assert "ITEMKNN" in capsys.readouterr().out


class _Executed:
    ok, run_id, exit_code, metrics = True, "test", 0, {}
    run_dir = Path(".")


def test_cli_run_marks_defaults_and_lists_repairs(monkeypatch, capsys):
    monkeypatch.setattr(cli, "execute", lambda *a, **k: pytest.fail("ran without confirmation"))
    answers = iter(["n", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code = cli.main(["run", "--request", "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%, two seeds"])
    out = capsys.readouterr().out
    assert code == 3
    assert "sampled, 99 negatives per user (default)" in out and "300 s (default)" in out
    assert "# changed by the governance checks" in out and "G017" in out


def test_cli_run_declined_request_is_revised_and_rechecked(monkeypatch):
    executed = []
    monkeypatch.setattr(cli, "execute", lambda spec, *a, **k: executed.append(spec) or _Executed())
    answers = iter(["n", "Run EASE on MovieLens 100k with nDCG@10, temporal split 10%", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    code = cli.main(["run", "--request", "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, temporal split 10%"])
    assert code == 0 and len(executed) == 1
    assert [model.name for model in executed[0].models] == ["EASE"]


def test_cli_run_lists_each_warning_once(monkeypatch, capsys):
    monkeypatch.setattr(cli, "execute", lambda *a, **k: pytest.fail("ran without confirmation"))
    answers = iter(["n", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    cli.main(["run", "--request", "Run BPR on MovieLens 100k with nDCG@10, random split 10%"])
    assert capsys.readouterr().out.count("G014:") == 1


def test_cli_run_with_yes_does_not_guess_a_missing_split(monkeypatch):
    monkeypatch.setattr(cli, "execute", lambda *a, **k: pytest.fail("ran an incomplete request"))
    assert cli.main(["run", "--yes", "--request", "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10"]) == 2


@pytest.mark.parametrize("sentence, cutoffs, seeds", [
    ("Run BPR on MovieLens 100k, random 10% test, nDCG@10, 5 repetitions with different seeds", [10], 5),
    ("Run BPR on MovieLens 100k, random 10% test, Recall at 20, 3 runs", [20], 3),
    ("Run BPR on MovieLens 100k, random 10% test, nDCG@10, 20, 3 seeds", [10, 20], 3),
])
def test_a_count_after_a_cutoff_is_not_a_cutoff(sentence, cutoffs, seeds):
    proposal, spec = spec_of(sentence)
    assert spec["evaluation"]["top_k"] == cutoffs and len(spec["seeds"]) == seeds and proposal.complete


def test_k_core_defined_with_have():
    proposal, spec = spec_of(f"Apply 5-core filtering to MovieLens 100k so all users and items have at least 5 interactions, "
                             f"then compare EASE and BPR with nDCG@10, random split 10%")
    assert proposal.complete and [f["name"] for f in spec["filtering"]] == ["ITERATIVEKCORE"]


@pytest.mark.parametrize("words, strategy", [
    ("holding out a single randomly chosen interaction per user", "random_leave_k_out"),
    ("hold out one random interaction for each user", "random_leave_k_out"),
    ("keeping one interaction per user at random for testing", "random_leave_k_out"),
    ("holding out one interaction per user, the most recent one", "temporal_leave_k_out"),
])
def test_one_interaction_per_user_is_leave_one_out(words, strategy):
    proposal, spec = spec_of(f"Compare UserKNN and EASE on MovieLens 1M with nDCG@10, {words}")
    assert proposal.complete and spec["split"]["strategy"] == strategy and spec["split"]["k"] == 1


def test_one_interaction_per_user_without_saying_which_is_asked():
    proposal, _ = spec_of("Compare UserKNN and EASE on MovieLens 1M with nDCG@10, holding out one interaction per user")
    assert any(q.startswith("Which evaluation protocol") for q in proposal.questions)


@pytest.mark.parametrize("words, metrics", [("P@5, R@5", ["Precision", "Recall"]), ("p@10 and r@10", ["Precision", "Recall"]),
                                            ("Prec@5 and Rec@5", ["Precision", "Recall"])])
def test_short_metric_names_before_at(words, metrics):
    proposal, spec = spec_of(f"Compare ItemKNN and EASE on MovieLens 100k, random split 10%, {words}")
    assert proposal.complete and spec["evaluation"]["metrics"] == metrics


def test_a_lone_letter_is_not_a_metric():
    _, spec = spec_of("Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, random split 10%, plan R and plan P")
    assert spec["evaluation"]["metrics"] == ["nDCG"]


def test_python_dash_m_specbridge_works():
    import subprocess
    result = subprocess.run([sys.executable, "-m", "specbridge", "parse", "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, random split 10%"],
                            cwd=str(EXPERIMENTS / "code"), capture_output=True, text=True)
    assert result.returncode == 0 and '"complete": true' in result.stdout
