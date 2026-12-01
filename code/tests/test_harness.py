"""Tests of the planner's reading of sentences, model seeds, replay, compilation before acceptance and the
governance rules that read the data file or depend on the models of a specification.

The sentences are written for these tests.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / "code"))

from specbridge import governed, load_catalog, parse  # noqa: E402
from specbridge import runner  # noqa: E402
from specbridge.adapter import compile_spec  # noqa: E402
from specbridge.planner import MODEL_ALIASES, _key  # noqa: E402
from specbridge.spec import ExperimentSpec  # noqa: E402

CATALOG = load_catalog()
pytestmark = pytest.mark.skipif(not CATALOG.available, reason="WarpRec not installed")
TAIL = " on MovieLens 100k with nDCG@10, temporal split 10%"

BASE = {
    "id": "fix", "question": "unit test",
    "dataset": {"name": "ml-100k", "path": "data/ml-100k/interactions.csv", "rating_type": "explicit",
                "license": "terms", "has_timestamp": True},
    "split": {"strategy": "temporal_holdout", "ratio": 0.1, "validation_ratio": 0.0},
    "models": [{"name": "ITEMKNN", "params": {"k": 100, "similarity": "cosine"}},
               {"name": "EASE", "params": {"l2": 100.0}}],
    "evaluation": {"top_k": [10], "metrics": ["nDCG"], "strategy": "sampled", "num_negatives": 99},
    "seeds": [0, 1], "budget": {"max_models": 2, "max_wall_seconds": 300}, "analysis": "comparison",
}
BPR = {"name": "BPR", "params": {"embedding_size": 8, "reg_weight": 0.0001, "batch_size": 1024, "epochs": 1, "learning_rate": 0.001}}


def names(sentence):
    return [model["name"] for model in parse(sentence, CATALOG).spec["models"]]


# ---- 1. planner ---------------------------------------------------------------------
def test_every_alias_targets_a_registered_model():
    assert {target for target in MODEL_ALIASES.values()} <= set(CATALOG.models)


@pytest.mark.parametrize("sentence, expected", [
    ("Compare MostPop and ItemKNN" + TAIL, ["POP", "ITEMKNN"]),
    ("Compare the most popular baseline and EASE" + TAIL, ["POP", "EASE"]),
    ("Compare BPR-MF with ItemKNN" + TAIL, ["BPR", "ITEMKNN"]),
    ("Item-KNN vs user knn" + TAIL, ["ITEMKNN", "USERKNN"]),
    ("compare itemknn and ease" + TAIL, ["ITEMKNN", "EASE"]),
    ("Compare Random and ItemKNN on ml-100k with nDCG@10, random split 20%", ["RANDOM", "ITEMKNN"]),
    ("Compare ItemKNN and EASE on ml-100k with nDCG@10, random split 20%", ["ITEMKNN", "EASE"]),
    ("Compare ItemKNN and EASE on ml-100k with nDCG@10, 20% of the ratings drawn at random", ["ITEMKNN", "EASE"]),
    ("Please run ItemKNN with ease" + TAIL, ["ITEMKNN"]),
    ("Would you kindly train ItemKNN" + TAIL, ["ITEMKNN"]),
    ("Run ItemKNN 3 times" + TAIL, ["ITEMKNN"]),
    ("Evaluate SLIM, EASE and Pop" + TAIL, ["SLIM", "EASE", "POP"]),
])
def test_models_are_read_exactly(sentence, expected):
    assert names(sentence) == expected


@pytest.mark.parametrize("sentence, culprit", [
    ("compare sasrec2 and itemknn" + TAIL, "sasrec2"),
    ("Compare gru4rec2 and ItemKNN" + TAIL, "gru4rec2"),
    ("Compare SASRec-2 and ItemKNN" + TAIL, "SASRec-2"),
    ("Compare SASRec 2 and ItemKNN" + TAIL, "SASRec 2"),
    ("Compare LightGCN v2 and ItemKNN" + TAIL, "LightGCN v2"),
    ("Compare foobar and ItemKNN" + TAIL, "foobar"),
    ("Compare ItemKNN against Zeppelin" + TAIL, "Zeppelin"),
    ("Compare NMF and ItemKNN" + TAIL, "NMF"),
])
def test_unregistered_names_never_disappear(sentence, culprit):
    proposal = parse(sentence, CATALOG)
    assert culprit in proposal.unknown_terms
    outcome = governed(proposal.spec, CATALOG)
    assert outcome["accepted"] is False and "G001" in outcome["blocked_by"]


def test_vague_companion_is_asked_for():
    proposal = parse("Compare ItemKNN and two baselines" + TAIL, CATALOG)
    assert not proposal.complete or governed(proposal.spec, CATALOG)["accepted"] is False


def test_comparison_with_one_model_is_not_downgraded():
    proposal = parse("Compare ItemKNN" + TAIL, CATALOG)
    assert governed(proposal.spec, CATALOG)["accepted"] is False


@pytest.mark.parametrize("words, n", [
    ("two seeds", 2), ("5 different random seeds", 5), ("repeated 3 times", 3), ("over four runs", 4), ("twice", 2),
])
def test_repetitions_become_seeds(words, n):
    assert len(parse(f"Compare ItemKNN and EASE{TAIL}, {words}", CATALOG).spec["seeds"]) == n


def test_unspecified_number_of_seeds_is_asked():
    assert not parse(f"Compare ItemKNN and EASE{TAIL}, several seeds", CATALOG).complete


@pytest.mark.parametrize("words, seconds", [
    ("under 5 minutes", 300), ("at most 600 seconds", 600), ("with a 15-minute cap", 900), ("within 1 hour", 3600),
    ("in no more than 1200 s", 1200),
])
def test_budget_is_read(words, seconds):
    assert parse(f"Compare ItemKNN and EASE{TAIL}, {words}", CATALOG).spec["budget"]["max_wall_seconds"] == seconds


@pytest.mark.parametrize("words, strategy, k", [
    ("leave-one-out on the latest interaction", "temporal_leave_k_out", 1),
    ("random leave-2-out", "random_leave_k_out", 2),
    ("5-fold cross-validation", "k_fold_cross_validation", None),
    ("chronological split", "temporal_holdout", None),
])
def test_protocols(words, strategy, k):
    split = parse(f"Compare ItemKNN and EASE on ml-100k with nDCG@10, {words}", CATALOG).spec["split"]
    assert (split["strategy"], split.get("k")) == (strategy, k)


def test_ambiguous_protocols_are_asked():
    for words in ("leave-one-out", "the most recent 10% of interactions as test", "cold-start", "temporal and random split"):
        assert not parse(f"Compare ItemKNN and EASE on ml-100k with nDCG@10, {words}", CATALOG).complete


def test_ratio_is_the_test_ratio():
    for words, ratio in (("80/20 random split", 0.2), ("random split, 85% train and 15% test", 0.15), ("random split 25%", 0.25)):
        assert parse(f"Compare ItemKNN and EASE on ml-100k with nDCG@10, {words}", CATALOG).spec["split"]["ratio"] == ratio


def test_unknown_metric_reaches_governance():
    proposal = parse("Compare ItemKNN and EASE on ml-100k with Serendipity9@10, temporal split 10%", CATALOG)
    assert "G003" in governed(proposal.spec, CATALOG)["blocked_by"]


# ---- 2. seeds -----------------------------------------------------------------------
def test_one_execution_per_seed_for_stochastic_models_only():
    plan = runner.plan_seeds(ExperimentSpec.model_validate({**BASE, "models": BASE["models"] + [BPR], "seeds": [0, 1, 2]}))
    assert [step["seed"] for step in plan] == [0, 1, 2]
    assert [[m.name for m in step["models"]] for step in plan] == [["ITEMKNN", "EASE", "BPR"], ["BPR"], ["BPR"]]
    assert len(runner.plan_seeds(ExperimentSpec.model_validate({**BASE, "seeds": [0, 1, 2]}))) == 1


def test_split_and_evaluation_seeds_are_declared_and_fixed():
    raw = copy.deepcopy(BASE)
    raw["split"]["seed"], raw["evaluation"]["seed"] = 7, 8
    for seed in (0, 1):
        config = compile_spec(ExperimentSpec.model_validate(raw), "runs/x", project_root=EXPERIMENTS, seed=seed).config
        assert config["splitter"]["test_splitting"]["seed"] == 7 and config["evaluation"]["seed"] == 8
        assert config["models"]["EASE"]["optimization"]["properties"]["seed"] == seed


def test_a_seed_hidden_in_the_parameters_is_rejected():
    raw = copy.deepcopy(BASE)
    raw["models"][1]["params"]["optimization"] = {"properties": {"seed": 99}}
    assert not compile_spec(ExperimentSpec.model_validate(raw), "runs/x", project_root=EXPERIMENTS).ok


def test_seed_warning_only_for_stochastic_models():
    codes = lambda raw: {f["code"] for r in governed(raw, CATALOG)["rounds"] for f in r["findings"]}  # noqa: E731
    assert "G014" not in codes({**BASE, "seeds": [0]})
    assert "G014" in codes({**BASE, "models": BASE["models"][:1] + [BPR], "seeds": [0]})


# ---- 3. replay ----------------------------------------------------------------------
@pytest.fixture()
def recorded(tmp_path, monkeypatch):
    """A run recorded by ``execute`` with the backend process replaced by a fixed table."""

    root = tmp_path / "project"
    (root / "data/ml-100k").mkdir(parents=True)
    (root / "data/ml-100k/interactions.csv").write_text("user_id,item_id,rating,timestamp\n1,1,5,1\n", encoding="utf-8")
    state = {"shift": 0.0}

    real = runner.subprocess.run

    def fake(argv, cwd=None, **kwargs):
        if not str(argv[0]).endswith("warprec"):
            return real(argv, cwd=cwd, **kwargs)
        seed_dir = (Path(cwd) / argv[2]).parent
        seed = int(seed_dir.name.split("-")[1])
        (seed_dir / "out").mkdir(parents=True, exist_ok=True)
        (seed_dir / "out/Overall_Results_x.tsv").write_text(
            f"Model\tTop@k\tnDCG\nBPR\t10\t{0.4 + seed / 100 + state['shift']}\n", encoding="utf-8")
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(runner.subprocess, "run", fake)
    monkeypatch.setattr(runner, "ensure_backend_ready", lambda *a, **k: {})
    spec = ExperimentSpec.model_validate({**BASE, "models": [BPR], "analysis": "single-model", "seeds": [0, 1, 2]})
    outcome = runner.execute(spec, root, tmp_path, run_id="r")
    return root, tmp_path, outcome, state


def test_manifest_lists_the_executed_seeds_and_replay_is_identical(recorded):
    root, env, outcome, _ = recorded
    assert outcome.ok and outcome.manifest["seeds"] == [0, 1, 2]
    assert outcome.manifest["metrics_summary"]["BPR/nDCG@10"]["n_seeds"] == 3
    assert runner.replay(outcome.run_dir / "manifest.json", root, env)["status"] == "identical"


@pytest.mark.parametrize("tamper, check", [
    (lambda m: m["dataset"].update(sha256="0" * 64), "dataset.sha256"),
    (lambda m: m["runs"][0].update(config_sha256="0" * 64), "seed 0: config file"),
    (lambda m: m["runs"][0].update(config_portable_sha256="0" * 64), "seed 0: recompiled config"),
    (lambda m: m["metrics"].update({"Extra/nDCG@10": 0.9}), "metrics"),
    (lambda m: m["runs"][1]["metrics"].update({"BPR/nDCG@10": 0.99}), "seed 1: metrics"),
    (lambda m: m["backend"].update(version="0.0.0"), "backend"),
    (lambda m: m["seeds"].append(3), "seeds"),
    (lambda m: m.update(evaluation_seed=1), "evaluation_seed"),
    (lambda m: m["runs"][0].update(log_sha256="0" * 64), "seed 0: log file"),
])
def test_replay_refuses_a_manifest_that_does_not_hold(recorded, tamper, check):
    root, env, outcome, _ = recorded
    path = outcome.run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    tamper(manifest)
    path.write_text(json.dumps(manifest))
    result = runner.replay(path, root, env)
    assert result["status"] == "manifest-mismatch"
    assert check in {failure["check"] for failure in result["failed_checks"]}


def test_replay_notices_changed_files_and_changed_numbers(recorded):
    root, env, outcome, state = recorded
    path = outcome.run_dir / "manifest.json"
    state["shift"] = 0.001
    assert runner.replay(path, root, env)["status"] == "mismatch"
    (root / "data/ml-100k/interactions.csv").write_text("user_id,item_id,rating,timestamp\n1,2,5,1\n", encoding="utf-8")
    assert runner.replay(path, root, env)["status"] == "manifest-mismatch"


def test_replay_notices_a_missing_seed(recorded):
    root, env, outcome, _ = recorded
    path = outcome.run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runs"] = manifest["runs"][:2]
    manifest["seeds"] = [0, 1]
    path.write_text(json.dumps(manifest))
    assert runner.replay(path, root, env)["status"] == "manifest-mismatch"


# ---- 4. compile before accepting ----------------------------------------------------
@pytest.mark.parametrize("change, code", [
    ({"split": {"strategy": "temporal_leave_k_out"}}, "G101"),
    ({"split": {"strategy": "k_fold_cross_validation"}}, "G021"),
    ({"filtering": [{"name": "ITERATIVEKCORE", "params": {"k_core": 5}}]}, "G101"),
    ({"dataset": {**BASE["dataset"], "path": "data/missing.csv"}}, "G101"),
])
def test_what_the_backend_rejects_is_not_accepted(change, code):
    outcome = governed({**BASE, **change}, CATALOG)
    assert outcome["accepted"] is False and code in outcome["blocked_by"] and outcome["questions"]


@pytest.mark.parametrize("change", [
    {"split": {"strategy": "temporal_leave_k_out", "k": 1}},
    {"split": {"strategy": "random_leave_k_out", "k": 1}},
    {"filtering": [{"name": "ITERATIVEKCORE", "params": {"min_interactions": 5}}]},
])
def test_valid_protocols_are_accepted_and_compile(change):
    outcome = governed({**BASE, **change}, CATALOG)
    assert outcome["accepted"] is True
    assert compile_spec(ExperimentSpec.model_validate(outcome["spec"]), "runs/x", project_root=EXPERIMENTS).ok


# ---- working directory -------------------------------------------------------------
def test_compiling_creates_no_folder(tmp_path, monkeypatch):
    """WarpRec's validator creates the output folder it is given, relative to the working directory."""

    monkeypatch.chdir(tmp_path)
    spec = ExperimentSpec.model_validate(BASE)
    compilation = compile_spec(spec, "runs/x", project_root=EXPERIMENTS)
    assert compilation.ok and compilation.config["writer"]["local_experiment_path"] == "runs/x"
    assert list(tmp_path.iterdir()) == []


def test_execute_works_from_the_project_root(recorded, monkeypatch):
    root, env, outcome, _ = recorded
    monkeypatch.chdir(root)
    spec = ExperimentSpec.model_validate({**BASE, "models": [BPR], "analysis": "single-model", "seeds": [0, 1]})
    again = runner.execute(spec, root, env, run_id="from-root")
    assert again.ok and again.manifest["seeds"] == [0, 1]
    assert runner.replay(again.run_dir / "manifest.json", root, env)["status"] == "identical"


# ---- Last.fm is a data set, FM is a model -------------------------------------------
@pytest.mark.parametrize("name", [
    "Last.fm 1K", "Last.FM 360K", "LastFM-1K", "lastfm", "last.fm", "Last FM", "last fm", "LASTFM", "lastfm-hetrec2011", "Last.fm HetRec 2011"])
@pytest.mark.parametrize("sentence", ["Run ItemKNN and EASE on {} with Recall@10, random split 10%",
                                      "Using {}, benchmark ItemKNN against EASE with Recall@10 and a random 10% test split"])
def test_lastfm_is_a_dataset(name, sentence):
    proposal = parse(sentence.format(name), CATALOG)
    assert [m["name"] for m in proposal.spec["models"]] == ["ITEMKNN", "EASE"]
    assert proposal.spec["dataset"]["name"] == name and proposal.spec["dataset"]["rating_type"] == "implicit"
    assert proposal.unknown_terms == []
    assert proposal.questions == ["Which dataset should the run use, and where is it stored?"]


@pytest.mark.parametrize("sentence, models, dataset", [
    ("Compare FM and EASE on Last.fm with Recall@10, random split 10%", ["FM", "EASE"], "Last.fm"),
    ("Compare FM and EASE on MovieLens 100k with Recall@10, random split 10%", ["FM", "EASE"], "ml-100k"),
    ("Using Last.fm 1K, compare EASE and FM with Recall@10, random split 10%", ["EASE", "FM"], "Last.fm 1K"),
    ("Check the last FM and EASE runs on MovieLens 100k with Recall@10, random split 10%", ["FM", "EASE"], "ml-100k"),
])
def test_fm_is_still_a_model(sentence, models, dataset):
    spec = parse(sentence, CATALOG).spec
    assert [m["name"] for m in spec["models"]] == models and spec["dataset"]["name"] == dataset


@pytest.mark.parametrize("name", ["Last.FM 360K", "ml-latest-small"])
def test_a_dataset_name_does_not_describe_the_split(name):
    questions = parse(f"Using {name}, run EASE with Recall@10 under a temporal split", CATALOG).questions
    assert questions == ["Which dataset should the run use, and where is it stored?"]
    vague = parse(f"Using {name}, run EASE with Recall@10", CATALOG).questions
    assert vague[-1] == "Which evaluation protocol should be used (temporal hold-out, random hold-out, leave-one-out)?"


# ---- the data file, not the declaration, decides whether a temporal split is possible --------
def _project(tmp_path, header):
    root = tmp_path / "p"
    (root / "data/x").mkdir(parents=True)
    rows = "\n".join(",".join(str(v) for v in row) for row in [(u, i, 1, 1000 + u * 50 + i)[:len(header)] for u in range(1, 8) for i in range(1, 30)])
    (root / "data/x/interactions.csv").write_text(",".join(header) + "\n" + rows + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("declared", [True, None])
def test_temporal_split_on_a_file_without_timestamps_is_blocked(tmp_path, declared):
    root = _project(tmp_path, ["user_id", "item_id", "rating"])
    dataset = {"name": "x", "path": "data/x/interactions.csv", "rating_type": "implicit", "license": "terms"}
    if declared is not None:
        dataset["has_timestamp"] = declared
    result = governed({**BASE, "dataset": dataset}, CATALOG, project_root=root)
    assert not result["accepted"] and "G006" in result["blocked_by"]


def test_temporal_split_on_a_file_with_timestamps_is_not_blocked_by_g006(tmp_path):
    root = _project(tmp_path, ["user_id", "item_id", "rating", "timestamp"])
    dataset = {"name": "x", "path": "data/x/interactions.csv", "rating_type": "implicit", "license": "terms"}
    result = governed({**BASE, "dataset": dataset}, CATALOG, project_root=root)
    assert "G006" not in {f["code"] for r in result["rounds"] for f in r["findings"]}


# ---- cold start: blocked only when no model can rank the cold side better than chance -------
def _cold(strategy, *names):
    models = [{"name": name, "params": {"POP": {}, "RANDOM": {}, "EASE": {"l2": 100.0},
                                        "ITEMKNN": {"k": 100, "similarity": "cosine"}}[name]} for name in names]
    return {**BASE, "split": {"strategy": strategy, "ratio": 0.1}, "models": models,
            "budget": {"max_models": len(models), "max_wall_seconds": 600}}


def test_user_cold_start_with_popularity_is_accepted_and_the_blind_models_are_named():
    result = governed(_cold("user_cold_start", "RANDOM", "POP", "EASE"), CATALOG)
    assert result["accepted"]
    warnings = [f for r in result["rounds"] for f in r["findings"] if f["code"] == "G007"]
    assert warnings and warnings[0]["severity"] == "warn" and "EASE" in warnings[0]["message"]


@pytest.mark.parametrize("raw", [_cold("user_cold_start", "ITEMKNN", "EASE"), _cold("user_cold_start", "RANDOM", "EASE"),
                                 _cold("item_cold_start", "POP", "ITEMKNN", "EASE")])
def test_cold_start_where_no_model_can_rank_the_cold_side_is_blocked(raw):
    result = governed(raw, CATALOG)
    assert not result["accepted"] and "G007" in result["blocked_by"]


# ---- evaluation protocol, feedback type and filters are read, never dropped ------------------
HEAD = "Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, random split 10%"


@pytest.mark.parametrize("words, strategy, negatives", [
    ("with full ranking", "full", None), ("ranking all items", "full", None), ("against the whole catalogue", "full", None),
    ("without negative sampling", "full", None), ("with 49 sampled negatives per user", "sampled", 49),
    ("using 200 negative items", "sampled", 200), ("sampled evaluation with 99 negatives", "sampled", 99),
])
def test_evaluation_protocol_is_read(words, strategy, negatives):
    proposal = parse(f"{HEAD}, {words}", CATALOG)
    assert proposal.complete and proposal.spec["evaluation"]["strategy"] == strategy
    if negatives:
        assert proposal.spec["evaluation"]["num_negatives"] == negatives


def test_unstated_evaluation_protocol_is_a_visible_default():
    proposal = parse(HEAD, CATALOG)
    assert proposal.spec["evaluation"]["strategy"] == "sampled" and any("negatives" in note for note in proposal.notes)


def test_conflicting_evaluation_protocols_are_asked():
    assert not parse(f"{HEAD}, full ranking and 99 sampled negatives", CATALOG).complete


@pytest.mark.parametrize("words, rating_type", [("treating the ratings as implicit feedback", "implicit"),
                                                ("as explicit ratings", "explicit"), ("", "explicit")])
def test_feedback_type_is_read(words, rating_type):
    assert parse(f"{HEAD} {words}", CATALOG).spec["dataset"]["rating_type"] == rating_type


@pytest.mark.parametrize("words, filters", [
    ("after a 5-core filter", [("ITERATIVEKCORE", {"min_interactions": 5})]),
    ("with 10-core filtering", [("ITERATIVEKCORE", {"min_interactions": 10})]),
    ("keeping only users with at least 20 ratings", [("USERMIN", {"min_interactions": 20})]),
    ("removing items with fewer than 5 interactions", [("ITEMMIN", {"min_interactions": 5})]),
    ("using only ratings of at least 4 stars", [("MINRATING", {"min_rating": 4.0})]),
    ("keeping users with at least 20 ratings and items with at least 10 ratings",
     [("USERMIN", {"min_interactions": 20}), ("ITEMMIN", {"min_interactions": 10})]),
])
def test_filters_are_read(words, filters):
    proposal = parse(f"{HEAD}, {words}", CATALOG)
    assert proposal.complete
    assert [(f["name"], f["params"]) for f in proposal.spec["filtering"]] == filters
    assert governed(proposal.spec, CATALOG)["accepted"]


@pytest.mark.parametrize("words", ["after filtering out inactive users", "with k-core filtering",
                                   "dropping the least popular items", "only keeping ratings above 3"])
def test_a_filter_that_cannot_be_read_is_asked(words):
    proposal = parse(f"{HEAD}, {words}", CATALOG)
    assert any(q.startswith("Which filter") for q in proposal.questions)


@pytest.mark.parametrize("words", ["the most recent 10% of each user's interactions", "the latest 10% of interactions per user",
                                   "every user's last 10% of interactions"])
def test_recent_per_user_is_a_temporal_hold_out(words):
    proposal = parse(f"Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, holding out {words}", CATALOG)
    assert proposal.complete and proposal.spec["split"]["strategy"] == "temporal_holdout"
    assert proposal.spec["split"]["ratio"] == 0.1


def test_recent_without_saying_per_user_is_still_asked():
    assert not parse("Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, holding out the most recent 10%", CATALOG).complete


def test_movielens_1m_is_known():
    proposal = parse("Compare ItemKNN and EASE on MovieLens 1M with nDCG@10, random split 10%", CATALOG)
    assert proposal.complete and proposal.spec["dataset"]["license"]


@pytest.mark.parametrize("sentence, models", [
    ("Compare ItemKNN with Pop on MovieLens 100k, nDCG@10, random split 10%", ["ITEMKNN", "POP"]),
    ("Compare UserKNN to the Random baseline on MovieLens 100k, nDCG@10, random split 10%", ["USERKNN", "RANDOM"]),
    ("Compare BPR against a Pop baseline on MovieLens 100k, nDCG@10, random split 10%", ["BPR", "POP"]),
    ("Compare ItemKNN with EASE on MovieLens 100k, nDCG@10, random split 10%", ["ITEMKNN", "EASE"]),
    ("Compare ItemKNN with random 10% test split on MovieLens 100k with nDCG@10", ["ITEMKNN"]),
])
def test_compare_with_names_the_second_model(sentence, models):
    assert [m["name"] for m in parse(sentence, CATALOG).spec["models"]] == models


def test_test_used_as_a_noun_after_a_percentage_opens_no_model_slot():
    proposal = parse("Compare ItemKNN and EASE on MovieLens 100k with nDCG@10, random split with 10% test and another 10% for validation", CATALOG)
    assert [m["name"] for m in proposal.spec["models"]] == ["ITEMKNN", "EASE"] and proposal.unknown_terms == []
    assert proposal.spec["split"]["validation_ratio"] == 0.1 and proposal.spec["split"]["ratio"] == 0.1
