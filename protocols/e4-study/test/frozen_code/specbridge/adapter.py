"""Compilation of an :class:`ExperimentSpec` into a backend configuration.

The adapter is intentionally thin: it maps vocabulary, then asks the backend's
own configuration model to validate the result. Compilation therefore succeeds
only if WarpRec would accept the file, which turns "the harness emitted a
config" into a checkable statement rather than a hope.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .catalog import supports_optimization
from .spec import ExperimentSpec


def _model_block(model, seed: int) -> Dict[str, Any]:
    """Model parameters plus the model seed of this execution.

    WarpRec carries it under ``optimization.properties.seed`` (the placement used by
    the framework's own guide configurations). The split and evaluation seeds are
    separate fields and are written by ``compile_spec``.
    """
    params: Dict[str, Any] = dict(model.params)
    if supports_optimization(model.name):
        optimization = dict(params.get("optimization") or {})
        properties = dict(optimization.get("properties") or {})
        if "seed" in properties and properties["seed"] != seed:
            raise ValueError(
                f"{model.name} declares seed {properties['seed']} in its parameters, but model seeds "
                f"belong to the specification's 'seeds' field (this execution uses {seed})"
            )
        properties["seed"] = int(seed)
        optimization["properties"] = properties
        params["optimization"] = optimization
    return params


def _split_block(split, ratio: float) -> Dict[str, Any]:
    """Only the fields the strategy reads; nothing the specification states is dropped."""

    block: Dict[str, Any] = {"strategy": split.strategy}
    if "leave_k_out" in split.strategy:
        if split.k is not None:
            block["k"] = split.k
    elif split.strategy == "timestamp_slicing":
        if split.timestamp is not None:
            block["timestamp"] = split.timestamp
    else:
        block["ratio"] = ratio
    block["seed"] = split.seed
    return block


@dataclass
class Compilation:
    config: Optional[Dict[str, Any]]
    diagnostics: List[Dict[str, str]] = field(default_factory=list)
    backend_validated: bool = False
    validation_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.config is not None and self.backend_validated


def compile_spec(
    spec: ExperimentSpec,
    output_dir: str,
    backend: str = "polars",
    project_root: Optional[Path] = None,
    seed: Optional[int] = None,
) -> Compilation:
    """Translate a specification into a WarpRec configuration and validate it.

    ``project_root`` is used to resolve the dataset path, because the backend
    validates that the file exists at compile time as well as at run time. ``seed`` is
    the model seed of this execution (default: the first declared one).
    """

    seed = spec.seeds[0] if seed is None else seed
    try:
        model_blocks = {model.name: _model_block(model, seed) for model in spec.models}
    except ValueError as error:
        return Compilation(config=None, validation_error=str(error), diagnostics=[{
            "code": "G101", "severity": "block", "basis": "platform", "locator": "models", "message": str(error)}])

    dataset_path = Path(spec.dataset.path)
    if project_root is not None and not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path)
    config: Dict[str, Any] = {
        "reader": {
            "loading_strategy": "dataset",
            "data_type": "transaction",
            "reading_method": "local",
            "local_path": str(dataset_path),
            "rating_type": spec.dataset.rating_type,
            "sep": ",",
            "labels": {
                "user_id_label": "user_id",
                "item_id_label": "item_id",
                "rating_label": "rating",
                "timestamp_label": "timestamp",
            },
        },
        "writer": {
            "dataset_name": spec.id,
            "writing_method": "local",
            "local_experiment_path": output_dir,
        },
        "splitter": {
            "test_splitting": _split_block(spec.split, spec.split.ratio),
        },
        "models": model_blocks,
        "evaluation": {
            "top_k": list(spec.evaluation.top_k),
            "metrics": list(spec.evaluation.metrics),
            "strategy": spec.evaluation.strategy,
            "num_negatives": spec.evaluation.num_negatives,
            "seed": spec.evaluation.seed,
        },
        "general": {"device": "cpu", "backend": backend, "ray_verbose": 0},
    }
    if spec.split.validation_ratio > 0:
        config["splitter"]["validation_splitting"] = _split_block(spec.split, spec.split.validation_ratio)
    if spec.filtering:
        config["filtering"] = {item.name: dict(item.params) for item in spec.filtering}

    compilation = Compilation(config=config)
    try:
        from warprec.utils.config.config import TrainConfiguration

        # The validator creates the output folder it is given. Compiling must not touch the
        # project, so the check runs on a copy that writes to a folder thrown away at once.
        with tempfile.TemporaryDirectory() as scratch:
            TrainConfiguration(**{**config, "writer": {**config["writer"], "local_experiment_path": scratch}})
        compilation.backend_validated = True
    except Exception as error:  # the backend rejects the file, or is unavailable
        compilation.validation_error = f"{type(error).__name__}: {error}"
        compilation.diagnostics.append({
            "code": "G101",
            "severity": "block",
            "basis": "platform",
            "locator": "config",
            "message": f"The backend rejected the compiled configuration: {compilation.validation_error}",
        })
    return compilation


def write_config(config: Dict[str, Any], directory: Path) -> Path:
    """Persist the configuration the backend will execute."""

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.yml"
    path.write_text(_to_yaml(config), encoding="utf-8")
    return path


def _to_yaml(config: Dict[str, Any]) -> str:
    try:
        import yaml

        return yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
    except Exception:  # pragma: no cover - yaml is a hard dependency in practice
        return json.dumps(config, indent=2)
