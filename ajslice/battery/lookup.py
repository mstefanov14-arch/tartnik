"""
ajslice.battery.lookup — the unit cells' computed transport values (R3 / C3, TauFactor on voxelized cells; ours).

v1.3 (H4): one table.  `load_lookup()` is `hsa.load_lookup()` — ``config/hsa_lookup.json`` (a verbatim copy of
``research/2026-11-05_v120/c3/out/lookup.json``), the table the *High surface area build* panel and the Echem tab read.
The battery package keeps no copy of its own (``battery/data/`` is gone).

Keys: ``pillars``, ``square``, ``hex``, ``wavy`` and ``node_40 node_55 diamond_40 diamond_55 x_40 x_55``.
Per entry (all dimensionless): ``rho`` (real solid fraction), ``Deff_z_pore`` (D_eff/D0 of the pore space through
the thickness, INCLUDING the pore fraction), ``tau_z_pore``, ``Deff_z_solid``, ``Sv_d`` ...

`cell_key(cell, angle_deg)` names a table entry; `pore_transport(cell_key, rho)` interpolates D_eff/D0 in rho:
linear between the table's rho (0.1 ... 0.5), anchored at (0, 1) below it (an empty cell has D_eff = D0), clamped
linearly above 0.5; the second return value says which of these applied.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

ANGLED = ("node", "diamond", "x")
ANGLES = (40, 55)


def load_lookup() -> dict:
    """The computed table (`hsa.load_lookup`, cached there): {cell_key: {rho_target_str: {...}}}."""
    from .. import hsa

    return hsa.load_lookup()


def cell_key(cell: str, angle_deg: Optional[float] = None) -> str:
    """'node' + 52 deg -> 'node_55' (the nearer table angle); angle-less cells keep their name."""
    c = str(cell).lower().strip()
    if c in ANGLED:
        a = 55.0 if angle_deg is None else float(angle_deg)
        return f"{c}_{min(ANGLES, key=lambda t: abs(t - a))}"
    if c not in ("pillars", "square", "hex", "wavy"):
        raise ValueError(f"unknown cell {cell!r}")
    return c


def pore_transport(key: str, rho: float, field: str = "Deff_z_pore") -> tuple[float, str]:
    """(value, note) of `field` at solid fraction `rho`; note is '' inside the table's 0.1-0.5."""
    tab = load_lookup()[key]
    pts = sorted((float(v["rho"]), float(v[field])) for v in tab.values() if v.get(field) is not None)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    rho = float(rho)
    if rho <= 0:
        return 1.0, "empty cell"
    if rho < xs[0]:
        return float(np.interp(rho, [0.0, xs[0]], [1.0, ys[0]])), f"rho {rho:.2f} is below the table (0.1): interpolated toward 1"
    if rho > xs[-1]:
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(max(0.0, ys[-1] + slope * (rho - xs[-1]))), f"rho {rho:.2f} is above the table (0.5): extrapolated"
    return float(np.interp(rho, xs, ys)), ""
