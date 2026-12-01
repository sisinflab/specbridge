"""Live catalog of what the execution backend actually accepts.

The harness never hard-codes the vocabulary of the framework it drives. Model
names, filter names, splitting strategies and metric names are read from the
installed WarpRec package at run time, so a specification validated here is
validated against the version that will execute it. That is what lets the
harness reject ``"SASRec2"`` or ``"k_core"`` before a single GPU-second is spent,
instead of failing an hour into a job.

If WarpRec is not importable the catalog degrades to ``available = False`` and
callers must treat model/filter/metric checks as unverified rather than passed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Catalog:
    """Snapshot of the backend vocabulary."""

    backend: str
    version: str
    models: List[str] = field(default_factory=list)
    filters: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)
    splitting_strategies: List[str] = field(default_factory=list)
    available: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "backend": self.backend,
            "version": self.version,
            "available": self.available,
            "error": self.error,
            "n_models": len(self.models),
            "n_filters": len(self.filters),
            "n_metrics": len(self.metrics),
            "models": self.models,
            "filters": self.filters,
            "metrics": self.metrics,
            "splitting_strategies": self.splitting_strategies,
        }

    def has_model(self, name: str) -> bool:
        return name.upper() in {model.upper() for model in self.models}

    def has_filter(self, name: str) -> bool:
        return name.upper() in {value.upper() for value in self.filters}

    def has_metric(self, name: str) -> bool:
        base = name.split("@")[0]
        return base.upper() in {value.upper() for value in self.metrics}

    def has_split(self, name: str) -> bool:
        return name.lower() in {value.lower() for value in self.splitting_strategies}


def required_params(model_name: str) -> Optional[List[str]]:
    """Required hyperparameters of a registered model, or ``None`` if unknown."""

    try:
        from warprec.utils.registry import params_registry

        config_class = params_registry.get_class(model_name)
    except Exception:
        return None
    return [name for name, info in config_class.model_fields.items() if info.is_required()]


def validate_model_params(model_name: str, params: Dict[str, object]) -> Optional[str]:
    """Validate parameters against the backend's own model configuration class.

    Returns ``None`` when they are valid, or the backend's message. This is what
    lets the harness reject ``k = -5`` before a run, with the backend's wording
    rather than a second, divergent copy of the same rules.
    """

    try:
        from warprec.utils.registry import params_registry

        config_class = params_registry.get_class(model_name)
    except Exception:
        return None
    try:
        config_class(**params)
    except Exception as error:
        message = " ".join(str(error).split())
        return message[:400]
    return None


def supports_optimization(model_name: str) -> bool:
    """Whether the model's configuration exposes the ``optimization`` block."""

    try:
        from warprec.utils.registry import params_registry

        return "optimization" in params_registry.get_class(model_name).model_fields
    except Exception:
        return False


def load_catalog() -> Catalog:
    """Read the vocabulary from the installed backend package."""

    try:
        from importlib.metadata import version

        from warprec.utils.enums import SplittingStrategies
        from warprec.utils.registry import filter_registry, metric_registry, model_registry
    except Exception as error:  # pragma: no cover - depends on the environment
        return Catalog(backend="warprec", version="unavailable", available=False, error=repr(error))

    try:
        warprec_version = version("warprec")
    except Exception:  # pragma: no cover
        warprec_version = "unknown"

    strategies = [strategy.value for strategy in SplittingStrategies]
    return Catalog(
        backend="warprec",
        version=warprec_version,
        models=sorted(model_registry.list_registered()),
        filters=sorted(filter_registry.list_registered()),
        metrics=sorted(metric_registry.list_registered()),
        splitting_strategies=sorted(strategies),
        available=True,
    )


def save_catalog(catalog: Catalog, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
