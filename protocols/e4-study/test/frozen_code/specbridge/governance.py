"""Governance layer: typed diagnostics, deterministic repairs, explicit refusals.

Every rule states its **basis**:

``platform``
    The execution backend itself would reject the request (unknown model name,
    split ratios that leave no training data, ...). Blocking here only moves the
    error earlier and attaches the locator of the specification field.
``policy``
    A documented project rule (licence declaration, budget ceiling, saturation
    guard, protocol consistency). Policy blocks are the part a reader may
    disagree with; they are named, numbered and reported separately so the
    disagreement is inspectable instead of hidden inside a prompt.

A finding is *repairable* when the harness can produce a corrected specification
without inventing user intent. When it cannot, the finding carries the question
that must be asked. That distinction is what keeps the dialogue honest: the
harness never silently picks a dataset, a metric or a protocol on the user's
behalf.
"""
from __future__ import annotations

import copy
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .catalog import Catalog, required_params, validate_model_params
from .defaults import is_deterministic, profile_for

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[2]

RATING_METRICS = {"MAE", "RMSE", "MSE"}
COLD_START_SPLITS = {"cold_start", "user_cold_start", "item_cold_start"}
# Models that rank a user with no training interaction better than chance. A model that scores from the
# user's history (EASE, ItemKNN, BPR, ...) gives every cold user the same scores (WarpRec guide 13).
COLD_USER_MODELS = {"POP"}


def dataset_columns(path: Optional[str], project_root: Optional[Path] = None) -> Optional[List[str]]:
    """Header of the data file the adapter will point the backend at, or ``None`` if it cannot be read."""

    if not path:
        return None
    file = Path(path)
    if not file.is_absolute():
        file = (project_root or EXPERIMENTS_ROOT) / file
    try:
        with file.open(encoding="utf-8") as handle:
            return [column.strip() for column in handle.readline().strip().split(",")]
    except OSError:
        return None


@dataclass
class Finding:
    """One diagnostic, with enough context to be acted upon."""

    code: str
    severity: str  # block | repair | warn
    basis: str  # platform | policy
    locator: str
    message: str
    repair: Optional[Dict[str, Any]] = None
    question: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "code": self.code,
            "severity": self.severity,
            "basis": self.basis,
            "locator": self.locator,
            "message": self.message,
        }
        if self.repair is not None:
            payload["repair"] = self.repair
        if self.question is not None:
            payload["question"] = self.question
        return payload


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)

    @property
    def blocking(self) -> List[Finding]:
        return [finding for finding in self.findings if finding.severity == "block"]

    @property
    def repairable(self) -> List[Finding]:
        return [finding for finding in self.findings if finding.severity == "repair"]

    @property
    def warnings(self) -> List[Finding]:
        return [finding for finding in self.findings if finding.severity == "warn"]

    @property
    def questions(self) -> List[str]:
        return [finding.question for finding in self.findings if finding.question]

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_findings": len(self.findings),
            "n_blocking": len(self.blocking),
            "n_repairable": len(self.repairable),
            "n_warnings": len(self.warnings),
            "findings": [finding.to_dict() for finding in self.findings],
        }

    @property
    def accepted(self) -> bool:
        return not self.blocking


def _models(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(spec.get("models") or [])


def check_spec(spec: Dict[str, Any], catalog: Catalog, project_root: Optional[Path] = None) -> Report:
    """Run every governance rule on a *raw* specification dictionary."""

    report = Report()
    models = _models(spec)
    dataset = spec.get("dataset") or {}
    split = spec.get("split") or {}
    evaluation = spec.get("evaluation") or {}
    budget = spec.get("budget") or {}

    if not catalog.available:
        report.add(Finding(
            code="G000", severity="warn", basis="platform", locator="harness.catalog",
            message=(
                "Backend catalog unavailable; model, filter and metric names are "
                "unverified for this run."
            ),
        ))

    # ---- vocabulary -----------------------------------------------------
    for position, model in enumerate(models):
        name = str(model.get("name", ""))
        if catalog.available and not catalog.has_model(name):
            report.add(Finding(
                code="G001", severity="block", basis="platform", locator=f"models[{position}].name",
                message=f"Model '{name}' is not registered in the backend catalog ({catalog.backend} {catalog.version}).",
                question=f"Which registered model should replace '{name}'?",
            ))
    for position, filter_spec in enumerate(spec.get("filtering") or []):
        name = str(filter_spec.get("name", ""))
        if catalog.available and not catalog.has_filter(name):
            report.add(Finding(
                code="G002", severity="block", basis="platform", locator=f"filtering[{position}].name",
                message=f"Filter '{name}' is not registered in the backend catalog.",
                question=f"Which registered filter should replace '{name}'?",
            ))
    for position, metric in enumerate(evaluation.get("metrics") or []):
        if catalog.available and not catalog.has_metric(str(metric)):
            report.add(Finding(
                code="G003", severity="block", basis="platform", locator=f"evaluation.metrics[{position}]",
                message=f"Metric '{metric}' is not registered in the backend catalog.",
                question=f"Which registered metric should replace '{metric}'?",
            ))
    if catalog.available and split.get("strategy") and not catalog.has_split(str(split["strategy"])):
        report.add(Finding(
            code="G004", severity="block", basis="platform", locator="split.strategy",
            message=(
                f"Split strategy '{split['strategy']}' is not one of the backend strategies "
                f"({', '.join(catalog.splitting_strategies)})."
            ),
            question="Which of the registered splitting strategies should be used?",
        ))

    # ---- required hyperparameters ---------------------------------------
    for position, model in enumerate(models):
        name = str(model.get("name", ""))
        if not catalog.available:
            continue
        needed = required_params(name) or []
        provided = set((model.get("params") or {}).keys())
        missing = [field for field in needed if field not in provided]
        if not missing:
            backend_error = validate_model_params(name, model.get("params") or {})
            if backend_error:
                report.add(Finding(
                    code="G019", severity="block", basis="platform", locator=f"models[{position}].params",
                    message=f"The backend rejects the parameters of '{name}': {backend_error}",
                    question=f"Which valid values should be used for {name}?",
                ))
            continue
        profile = profile_for(name)
        if profile and all(field in profile["params"] for field in missing):
            report.add(Finding(
                code="G017", severity="repair", basis="platform", locator=f"models[{position}].params",
                message=(
                    f"Model '{name}' requires the hyperparameter(s) {', '.join(missing)}; "
                    f"the profile from {profile['source']} supplies them ({profile['note'] or 'documented values'})."
                ),
                repair={"path": "models", "value": name, "action": "fill_profile"},
            ))
        else:
            report.add(Finding(
                code="G018", severity="block", basis="platform", locator=f"models[{position}].params",
                message=(
                    f"Model '{name}' requires the hyperparameter(s) {', '.join(missing)}, and no documented "
                    "profile exists for this model; the harness will not invent values."
                ),
                question=f"Which values should be used for {', '.join(missing)} of {name}?",
            ))

    # ---- protocol consistency -------------------------------------------
    ratio = float(split.get("ratio") or 0.0)
    validation_ratio = float(split.get("validation_ratio") or 0.0)
    if ratio + validation_ratio >= 1.0:
        report.add(Finding(
            code="G005", severity="block", basis="platform", locator="split.ratio",
            message=(
                f"test ratio {ratio} + validation ratio {validation_ratio} leaves no training data; "
                "the backend refuses this configuration."
            ),
            question="Which split sizes does the study actually need?",
        ))
    strategy = str(split.get("strategy", "")).lower()
    if strategy.startswith("temporal") or strategy == "timestamp_slicing":
        columns = dataset_columns(dataset.get("path"), project_root)
        reason = None
        if dataset.get("has_timestamp") is False:
            reason = "the dataset is declared as having no timestamp column"
        elif columns is not None and "timestamp" not in columns:
            # The backend would then order the interactions by their position in the file, without a word.
            reason = f"the data file has no 'timestamp' column (columns: {', '.join(columns)})"
        if reason:
            report.add(Finding(
                code="G006", severity="block", basis="policy", locator="split.strategy",
                message=f"A temporal split is requested but {reason}.",
                question="Should the dataset be re-exported with timestamps, or a random split be used instead?",
            ))
    names = [str(model.get("name", "")).upper() for model in models]
    if strategy == "user_cold_start":
        blind = [name for name in names if name not in COLD_USER_MODELS | {"RANDOM"}]
        if not set(names) & COLD_USER_MODELS:
            report.add(Finding(
                code="G007", severity="block", basis="policy", locator="models",
                message=(
                    "Under user_cold_start every evaluated user has no training interaction. A model that scores "
                    "from the user's history gives every cold user the same scores and ranks at chance level, and "
                    "no model of this specification can do better."
                ),
                question="Which model that does not need the user's history (for example POP) should the cold users be ranked with?",
            ))
        elif blind:
            report.add(Finding(
                code="G007", severity="warn", basis="policy", locator="models",
                message=(f"{', '.join(blind)} score every cold user from an empty history and rank at chance level; "
                         "read their results against RANDOM, not as personalised recommendations."),
            ))
    elif strategy in COLD_START_SPLITS:
        report.add(Finding(
            code="G007", severity="block", basis="policy", locator="split.strategy",
            message=(
                "Under item_cold_start every test item has no training interaction. A collaborative model gives all "
                "of them the same score, and the specification has no item side information for a content model."
                if strategy == "item_cold_start" else
                "A cold-start split is requested without saying whether the users or the items are cold."
            ),
            question="Which cold-start protocol and side information should be used?",
        ))
    if str(split.get("strategy", "")) == "k_fold_cross_validation":
        report.add(Finding(
            code="G021", severity="block", basis="platform", locator="split.strategy",
            message="The backend cannot build the test set with k-fold cross-validation; it accepts it only for validation.",
            question="Which strategy should hold out the test set (temporal hold-out, random hold-out, leave-one-out)?",
        ))
    metrics_upper = {str(metric).split("@")[0].upper() for metric in evaluation.get("metrics") or []}
    if dataset.get("rating_type") == "implicit" and metrics_upper & RATING_METRICS:
        report.add(Finding(
            code="G011", severity="block", basis="policy", locator="evaluation.metrics",
            message=(
                "Rating-error metrics (MAE/RMSE/MSE) are requested on a dataset declared as implicit "
                "feedback; the error is not defined for that data."
            ),
            question="Should the dataset be declared explicit, or the rating metrics removed?",
        ))

    # ---- saturation guard ------------------------------------------------
    if str(evaluation.get("strategy", "sampled")) == "sampled":
        candidates = int(evaluation.get("num_negatives") or 0) + 1
        for position, cutoff in enumerate(evaluation.get("top_k") or []):
            if int(cutoff) >= candidates:
                report.add(Finding(
                    code="G010", severity="repair", basis="policy", locator=f"evaluation.top_k[{position}]",
                    message=(
                        f"top_k={cutoff} equals or exceeds the {candidates}-item sampled candidate list, "
                        "so the cutoff cannot discriminate between models (the metric saturates)."
                    ),
                    repair={"path": f"evaluation.top_k[{position}]", "value": max(1, candidates // 2)},
                ))

    # ---- budget ----------------------------------------------------------
    if budget and "max_models" in budget and int(budget["max_models"]) < len(models):
        report.add(Finding(
            code="G008", severity="repair", basis="policy", locator="budget.max_models",
            message=(
                f"Budget allows {budget['max_models']} model(s) but {len(models)} are requested; "
                "silently dropping models would change the comparison."
            ),
            repair={"path": "budget.max_models", "value": len(models)},
        ))
    if int(budget.get("max_wall_seconds") or 0) and int(budget["max_wall_seconds"]) < 30 * len(models):
        report.add(Finding(
            code="G012", severity="warn", basis="policy", locator="budget.max_wall_seconds",
            message="The wall-clock budget is below 30 s per model; runs will probably be truncated.",
        ))

    # ---- licence and data provenance ------------------------------------
    if not str(dataset.get("license") or "").strip():
        report.add(Finding(
            code="G009", severity="block", basis="policy", locator="dataset.license",
            message=(
                "The dataset licence is undeclared. A resource whose runs cannot state the terms of "
                "its data cannot be reused or redistributed."
            ),
            question="Which licence applies to this dataset (for example CC-BY-4.0 or a citation-only terms)?",
        ))

    # ---- experiment shape ------------------------------------------------
    names = [str(model.get("name", "")).upper() for model in models]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    for name in duplicates:
        report.add(Finding(
            code="G013", severity="repair", basis="policy", locator="models",
            message=f"Model '{name}' is requested more than once; duplicates would be scored twice.",
            repair={"path": "models", "value": name, "action": "deduplicate"},
        ))
    if spec.get("analysis") == "comparison" and len(models) < 2:
        report.add(Finding(
            code="G015", severity="block", basis="policy", locator="models",
            message="A comparison analysis needs at least two models.",
            question="Which second model should be part of the comparison?",
        ))
    if ratio > 0.5:
        report.add(Finding(
            code="G016", severity="warn", basis="policy", locator="split.ratio",
            message=f"A test ratio of {ratio} leaves little training data; estimates will be unstable.",
        ))
    stochastic = [name for name in names if not is_deterministic(name)]
    if len(spec.get("seeds") or []) < 2 and stochastic:
        report.add(Finding(
            code="G014", severity="warn", basis="policy", locator="seeds",
            message=(
                f"A single seed is requested for {', '.join(stochastic)}: the run is repeatable but gives no "
                "variance estimate, so differences cannot be separated from initialisation noise."
            ),
        ))
    return report


def apply_repairs(spec: Dict[str, Any], report: Report) -> Dict[str, Any]:
    """Apply every safe repair and return a new specification."""

    repaired = copy.deepcopy(spec)
    for finding in report.repairable:
        repair = finding.repair or {}
        path = str(repair.get("path", ""))
        if not path:
            continue
        if repair.get("action") == "fill_profile":
            name = str(repair.get("value"))
            profile = profile_for(name) or {"params": {}}
            updated_models = []
            for model in repaired.get("models") or []:
                if str(model.get("name", "")).upper() == name.upper():
                    merged = {**profile.get("params", {}), **(model.get("params") or {})}
                    updated_models.append({**model, "params": merged})
                else:
                    updated_models.append(model)
            repaired["models"] = updated_models
            continue
        if repair.get("action") == "deduplicate":
            name = str(repair.get("value"))
            seen, unique = set(), []
            for model in repaired.get("models") or []:
                key = str(model.get("name", "")).upper()
                if key == name and key in seen:
                    continue
                seen.add(key)
                unique.append(model)
            repaired["models"] = unique
            continue
        if path.startswith("evaluation.top_k["):
            index = int(path.split("[")[1].rstrip("]"))
            cutoffs = list(repaired["evaluation"]["top_k"])
            if 0 <= index < len(cutoffs):
                cutoffs[index] = int(repair["value"])
            repaired["evaluation"]["top_k"] = sorted(set(int(value) for value in cutoffs))
            continue
        head, _, tail = path.partition(".")
        if not tail:
            repaired[head] = repair["value"]
            continue
        parent = repaired.setdefault(head, {})
        if isinstance(parent, dict):
            parent[tail] = repair["value"]
    return repaired


def check_compilation(spec: Dict[str, Any], project_root: Optional[Path] = None) -> Optional[Finding]:
    """Compile the specification and let the backend validate it, without running anything."""

    from .adapter import compile_spec
    from .spec import ExperimentSpec

    with tempfile.TemporaryDirectory() as scratch:
        compilation = compile_spec(
            ExperimentSpec.model_validate(spec), str(Path(scratch) / "out"),
            project_root=project_root or EXPERIMENTS_ROOT,
        )
    if compilation.ok:
        return None
    reason = " ".join(str(compilation.validation_error).split())[:400]
    return Finding(
        code="G101", severity="block", basis="platform", locator="config",
        message=f"The backend rejects the compiled configuration: {reason}",
        question="Which setting should change so that the backend accepts the experiment?",
    )


def governed(spec: Dict[str, Any], catalog: Catalog, max_rounds: int = 3,
             project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Closed repair loop: check, repair, re-check.

    Returns a dictionary with the final specification (or ``None`` when a block
    remains), the diagnostics of every round, the questions to ask, and whether
    the request was accepted. The loop never invents user intent: a block that
    needs a decision ends the loop with a question.
    """

    rounds: List[Dict[str, Any]] = []
    current = copy.deepcopy(spec)

    # Layer 0: the typed specification itself. A malformed document is a
    # blocking finding like any other, so that a caller sees one report shape.
    from .spec import ExperimentSpec

    try:
        ExperimentSpec.model_validate(current)
    except Exception as error:
        first_line = " ".join(str(error).split())[:400]
        report = Report()
        report.add(Finding(
            code="G020", severity="block", basis="platform", locator="spec",
            message=f"The request is not a well-formed specification: {first_line}",
            question="Which fields should be corrected before the experiment is created?",
        ))
        return {
            "accepted": False,
            "spec": None,
            "candidate": current,
            "rounds": [report.to_dict()],
            "questions": report.questions,
            "blocked_by": ["G020"],
        }

    for _ in range(max_rounds):
        report = check_spec(current, catalog, project_root)
        rounds.append(report.to_dict())
        if report.blocking:
            return {
                "accepted": False,
                "spec": None,
                "candidate": current,
                "rounds": rounds,
                "questions": report.questions,
                "blocked_by": [finding.code for finding in report.blocking],
            }
        if not report.repairable:
            # Accepting a request means the backend has accepted the file it compiles to.
            rejected = check_compilation(current, project_root) if catalog.available else None
            if rejected is not None:
                report.add(rejected)
                rounds[-1] = report.to_dict()
                return {
                    "accepted": False,
                    "spec": None,
                    "candidate": current,
                    "rounds": rounds,
                    "questions": report.questions,
                    "blocked_by": [finding.code for finding in report.blocking],
                }
            return {
                "accepted": True,
                "spec": current,
                "rounds": rounds,
                "questions": [],
                "blocked_by": [],
            }
        current = apply_repairs(current, report)
    report = check_spec(current, catalog, project_root)
    if not report.blocking and catalog.available:
        rejected = check_compilation(current, project_root)
        if rejected is not None:
            report.add(rejected)
    rounds.append(report.to_dict())
    return {
        "accepted": not report.blocking,
        "spec": current if not report.blocking else None,
        "candidate": current,
        "rounds": rounds,
        "questions": report.questions,
        "blocked_by": [finding.code for finding in report.blocking],
    }
