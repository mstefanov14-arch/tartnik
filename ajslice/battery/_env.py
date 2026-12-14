"""
ajslice.battery._env — PyBaMM telemetry switch (process rule: telemetry must be off).

PyBaMM 26.x reads ``PYBAMM_DISABLE_TELEMETRY`` when it is imported: with it set (any value but "false") PyBaMM builds
a mock in place of its posthog client, never asks the user to opt in and never writes a config file.  `disable_telemetry`
sets it (and `pybamm.config`'s other opt-out is not needed) BEFORE the first ``import pybamm``; `import_pybamm` is the
only place in Tartnik that imports it.

``pybamm.telemetry`` does ``from posthog import Posthog`` at import time.  If the posthog package is left out of a
bundle, a stub module is put in its place so the import still works (the stub never connects anywhere).
"""
from __future__ import annotations

import os
import sys
import types

ENV_VAR = "PYBAMM_DISABLE_TELEMETRY"


def disable_telemetry() -> None:
    """Switch PyBaMM's usage telemetry off for this process (call before `import pybamm`)."""
    os.environ[ENV_VAR] = "true"
    if "pybamm" not in sys.modules:
        try:
            import posthog  # noqa: F401
        except Exception:  # not installed: a do-nothing stand-in so pybamm.telemetry imports
            mod = types.ModuleType("posthog")

            class Posthog:  # pragma: no cover - only used when posthog is not bundled
                def __init__(self, *a, **k):
                    self.disabled = True
                    self.log = types.SimpleNamespace(setLevel=lambda *_: None)

                def capture(self, *a, **k):
                    return None

            mod.Posthog = Posthog
            sys.modules["posthog"] = mod


def import_pybamm():
    """Import and return PyBaMM with telemetry off (lazy: first call pays the ~2 s import)."""
    disable_telemetry()
    import pybamm  # noqa: WPS433

    try:
        pybamm.telemetry.disable()
    except Exception:
        pass
    return pybamm
