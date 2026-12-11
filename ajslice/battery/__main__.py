"""
python -m ajslice.battery --selftest — one tiny solve of the battery model (the Windows bundle's check that PyBaMM,
pybammsolvers and casadi work): a 100 um uniform electrode, C/1, coarse mesh (about 2 s after the import).
Exit code 0 = OK.  Also checks that PyBaMM's telemetry is off.
"""
from __future__ import annotations

import sys
import time


def selftest() -> int:
    t0 = time.perf_counter()
    from . import _env, model, tiers

    r = model.evaluate(tiers.uniform_tiers(100, 0.4), {"mesh_x": 20, "mesh_r": 10}, c_rates=(1.0,), find_critical=False)
    pb = _env.import_pybamm()
    off = bool(getattr(pb.telemetry._posthog, "disabled", False))
    u = r["utilization"][0]
    ok = 0.9 < u <= 1.0 and off
    print(f"battery selftest {'OK' if ok else 'FAILED'}: PyBaMM {pb.__version__}, utilization {u:.3f}, "
          f"telemetry {'off' if off else 'ON'}, {time.perf_counter() - t0:.1f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else (print(__doc__) or 0))
