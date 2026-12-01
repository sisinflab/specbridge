"""Documented parameter profiles, with provenance.

WarpRec requires hyperparameters that have no default in its schema (``EASE``
needs ``l2``, ``ITEMKNN`` needs ``k`` and ``similarity``). A dialogue cannot
invent them, and asking the user for six numbers per baseline would make the
harness useless, so the project keeps a small, versioned table of values that are
**taken from the framework's own published example configurations** — and every
entry records where it came from. When a value comes from the midpoint of a
documented grid, the entry says so.

Nothing here is a tuned result: these are starting points that the specification
records explicitly, so a reader can see which numbers the harness supplied.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

QUICK_START = "WarpRec 2.3.0, config/quick_start.yml"
BASELINES = "WarpRec 2.3.0, guides/11-resumable-measured-experiments/configs/baselines.yml"

PROFILES: Dict[str, Dict[str, Any]] = {
    "ITEMKNN": {
        "params": {"k": 100, "similarity": "cosine"},
        "source": QUICK_START,
        "note": "value copied verbatim from the framework quick-start example",
    },
    "USERKNN": {
        "params": {"k": 100, "similarity": "cosine"},
        "source": QUICK_START,
        "note": "analogous to the ItemKNN example; the guide publishes no UserKNN entry",
    },
    "EASE": {
        "params": {"l2": 100.0, "optimization": {"num_workers": 0}},
        "source": BASELINES,
        "note": "midpoint of the documented grid 50/100/200 for l2",
    },
    "BPR": {
        "params": {
            "embedding_size": 32,
            "reg_weight": 0.0001,
            "batch_size": 1024,
            "epochs": 12,
            "learning_rate": 0.001,
            "optimization": {"num_workers": 0},
        },
        "source": BASELINES,
        "note": "midpoints of the documented grids (embedding 16/32, learning rate 0.001/0.005)",
    },
    "POP": {"params": {}, "source": "no required parameters", "note": ""},
    "RANDOM": {"params": {}, "source": "no required parameters", "note": ""},
}


def profile_for(model_name: str) -> Optional[Dict[str, Any]]:
    return PROFILES.get(model_name.upper())


def known_profile_names() -> List[str]:
    return sorted(PROFILES)


# Models whose reported metrics were measured to be identical under different model
# seeds (ML-100K, WarpRec 2.3.0). Every other model is treated as stochastic, so a model
# that is missing from this list costs extra runs, never a missing repetition.
DETERMINISTIC = frozenset({"ITEMKNN", "USERKNN", "EASE", "POP"})


def is_deterministic(model_name: str) -> bool:
    return model_name.upper() in DETERMINISTIC
