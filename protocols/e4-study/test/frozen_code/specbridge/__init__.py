"""SpecBridge: a governance-first harness for natural-language recommender experiments.

Public surface:

* :mod:`specbridge.spec` -- the typed experiment specification (the harness IR);
* :mod:`specbridge.catalog` -- the live vocabulary of the execution backend;
* :mod:`specbridge.governance` -- typed diagnostics, safe repairs, explicit refusals;
* :mod:`specbridge.adapter` -- specification -> backend configuration, validated by the backend;
* :mod:`specbridge.runner` -- execution, provenance manifests and replay;
* :mod:`specbridge.planner` -- a deterministic reference front-end for the dialogue.
"""
from .adapter import Compilation, compile_spec
from .catalog import Catalog, load_catalog
from .governance import Finding, Report, check_spec, governed
from .planner import Proposal, parse
from .runner import RunOutcome, execute, replay
from .spec import ExperimentSpec, spec_from_dict

__all__ = [
    "Catalog",
    "Compilation",
    "ExperimentSpec",
    "Finding",
    "Proposal",
    "Report",
    "RunOutcome",
    "check_spec",
    "compile_spec",
    "execute",
    "governed",
    "load_catalog",
    "parse",
    "replay",
    "spec_from_dict",
]
__version__ = "0.1.0"
