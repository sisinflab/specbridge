"""Typed experiment specification (the harness IR).

The specification is the only object the harness lets a language model write to.
Everything downstream (governance checks, configuration compilation, execution,
provenance) is a pure function of it, so a conversation can be audited and
replayed by hashing one JSON document instead of a chat transcript.

Design notes
------------
* Field names mirror the vocabulary a recommender researcher uses ("filtering",
  "split", "top_k"), not the framework's YAML keys, so the specification survives
  a change of execution backend.
* The model is deliberately strict (``extra="forbid"``): an unknown key is a
  specification error, not something to silently drop.
* ``to_canonical_dict`` fixes ordering and number formatting, which makes the
  SHA-256 digest stable across processes and machines.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

RATING_TYPE = Literal["explicit", "implicit"]
EVAL_STRATEGY = Literal["sampled", "full"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetSpec(_Strict):
    """The data the experiment is allowed to touch."""

    name: str
    path: str
    rating_type: RATING_TYPE
    license: str = ""
    has_timestamp: bool = True

    @field_validator("path")
    @classmethod
    def _absolute_or_relative(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("dataset path must not be empty")
        return value

    @field_validator("license")
    @classmethod
    def _license_declared(cls, value: str) -> str:
        # A resource that cannot state the licence of its data cannot be reused
        # legally; the empty string is kept here and rejected by governance so
        # the diagnostic, not a schema error, reaches the user.
        return value.strip()


class FilterSpec(_Strict):
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class SplitSpec(_Strict):
    strategy: str
    ratio: float = 0.1
    k: Optional[int] = None
    timestamp: Optional[str] = None
    validation_ratio: float = 0.0
    # Draws random and cold-start splits. Declared, and the same for every model and
    # every repetition; the backend ignores it for temporal strategies.
    seed: int = 42

    @field_validator("ratio")
    @classmethod
    def _test_ratio_inside_unit_interval(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError("test ratio must be inside (0, 1)")
        return value

    @field_validator("validation_ratio")
    @classmethod
    def _validation_ratio_allows_zero(cls, value: float) -> float:
        # Zero means "no validation split": the run uses the test split only.
        if not 0.0 <= value < 1.0:
            raise ValueError("validation ratio must be inside [0, 1)")
        return value


class ModelSpec(_Strict):
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class EvaluationSpec(_Strict):
    top_k: List[int]
    metrics: List[str]
    strategy: EVAL_STRATEGY = "sampled"
    num_negatives: int = 99
    # Draws the sampled negatives and breaks ties. Declared, and the same for every
    # model and every repetition, so that models are compared on the same candidates.
    seed: int = 42

    @field_validator("top_k")
    @classmethod
    def _positive_cutoffs(cls, value: List[int]) -> List[int]:
        if not value:
            raise ValueError("top_k must contain at least one cutoff")
        if any(cutoff <= 0 for cutoff in value):
            raise ValueError("top_k cutoffs must be positive")
        return sorted(set(value))

    @field_validator("metrics")
    @classmethod
    def _non_empty(cls, value: List[str]) -> List[str]:
        if not value:
            raise ValueError("metrics must not be empty")
        return value


class BudgetSpec(_Strict):
    """What the user authorises to spend, before anything runs."""

    max_models: int = 1
    max_wall_seconds: int = 900

    @field_validator("max_models", "max_wall_seconds")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("budget limits must be positive")
        return value


class ExperimentSpec(_Strict):
    """A complete, executable request produced from a natural-language dialogue."""

    id: str
    question: str
    dataset: DatasetSpec
    split: SplitSpec
    filtering: List[FilterSpec] = Field(default_factory=list)
    models: List[ModelSpec]
    evaluation: EvaluationSpec
    # Model seeds: one execution per seed (see ``runner.plan_seeds``).
    seeds: List[int] = Field(default_factory=lambda: [0])
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    analysis: Literal["comparison", "single-model", "sensitivity"] = "comparison"

    @field_validator("models")
    @classmethod
    def _at_least_one_model(cls, value: List[ModelSpec]) -> List[ModelSpec]:
        if not value:
            raise ValueError("at least one model is required")
        return value

    @field_validator("seeds")
    @classmethod
    def _seeds_present(cls, value: List[int]) -> List[int]:
        if not value:
            raise ValueError("at least one seed is required")
        if len(set(value)) != len(value):
            raise ValueError("seeds must be distinct")
        return value

    def to_canonical_dict(self) -> Dict[str, Any]:
        return json.loads(self.model_dump_json())

    def digest(self) -> str:
        payload = json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def spec_from_dict(payload: Dict[str, Any]) -> ExperimentSpec:
    """Parse an unvalidated dictionary coming from a language model."""

    return ExperimentSpec.model_validate(payload)


def spec_digest(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
