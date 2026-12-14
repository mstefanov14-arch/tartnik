"""ajslice.optimize.registry — operator name → callable (contracts.OPERATOR_NAMES). Each owner module registers its
operators at import: `registry.register("widen_below", widen_below)`. `load_all()` imports every operator module that
exists (a missing module = that operator is not available in this build; the optimizer says so)."""
from __future__ import annotations

import importlib
from typing import Callable

from .contracts import OPERATOR_NAMES

OPERATORS: dict[str, Callable] = {}
#: v1.6: operators added after the frozen contract (contracts.OPERATOR_NAMES is changed only on purpose) —
#: their name and workstream letter, registered beside the contract's
EXTRA_OPERATOR_NAMES = {
    "strut_support": "G1s",        # angled drop struts under a ceiling, each ending in a cone (beside widen_below)
    # 1.9 (rows D1d, D1b, D1g): a thin-bar network's thickened bars, its solid shape, a coarser pattern (networks.py)
    "network_thicken": "D1d",
    "network_solid": "D1b",
    "network_coarsen": "D1g",
}
_MODULES = ("contour", "pattern", "envelope", "skeleton", "lowpoly", "joints", "strut_support", "networks")


def register(name: str, fn: Callable) -> Callable:
    if name not in OPERATOR_NAMES and name not in EXTRA_OPERATOR_NAMES:
        raise KeyError(f"unknown operator {name!r} (contracts.OPERATOR_NAMES)")
    OPERATORS[name] = fn
    return fn


def load_all() -> dict[str, str]:
    """Import every operator module; returns {module: "ok" | "<error>"}."""
    out = {}
    for m in _MODULES:
        try:
            importlib.import_module(f"ajslice.optimize.{m}")
            out[m] = "ok"
        except ModuleNotFoundError as exc:
            out[m] = f"missing ({exc.name})"
        except Exception as exc:                        # pragma: no cover - a broken module is reported, not raised
            out[m] = f"{exc.__class__.__name__}: {exc}"
    return out


def get(name: str) -> Callable:
    if name not in OPERATORS:
        load_all()
    return OPERATORS[name]
