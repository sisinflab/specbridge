"""SpecBridge: a governance-first harness for natural-language recommender experiments.

Public surface:

* :mod:`specbridge.spec`: the typed experiment specification;
* :mod:`specbridge.catalog`: the vocabulary of the installed backend;
* :mod:`specbridge.governance`: rules with a stated basis, repairs and refusals;
* :mod:`specbridge.adapter`: compilation into a backend configuration, validated by the backend;
* :mod:`specbridge.runner`: execution, manifests and replay;
* :mod:`specbridge.planner`: a deterministic reference front-end for the dialogue;
* :mod:`specbridge.cli`: the command-line interface.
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
