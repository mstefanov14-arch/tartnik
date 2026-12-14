"""
ajslice.battery.tiers — from a design's z-tiers to what the battery model needs per tier (v1.2, item 9).

A *tier* is a horizontal slab of the printed electrode.  Tier 1 is the bottom (the current collector), tier N the top
(the separator).  The model needs, per tier, its thickness, its total porosity and the transport efficiency of the
electrolyte B (= D_eff / D0 through the thickness).

Design input (a plain mapping, so the GUI, the CLI and the tests build it the same way)::

    {"cell": "diamond",              # pillars | hex | square | wavy | node | diamond | x
     "angle": 55,                    # strut angle for node / diamond / x (nearest table angle); else the profile's
     "tiers": [{"thickness_um": 133, "density": 0.25},      # density = solid fraction of the lattice, bottom first
               {"thickness_um": 133, "density": 0.20},
               {"thickness_um": 133, "density": 0.15}]}
    # a tier may carry its own "cell" / "angle"; "total_thickness_um" + "densities" [..] splits equally.

Formulas (ours; the same text is shown in the battery panel)::

    porosity   eps = 1 - rho * (1 - eps_wall)
    B          = Dz(rho) + rho * eps_wall**1.5

* ``rho`` is the lattice's solid fraction (printed lines or walls), ``eps_wall`` the porosity inside a printed line
  (default 0.27, the FIB-SEM of the 120 um wavy wall, process rule).
* ``Dz(rho)`` is the computed D_eff/D0 of the cell's channel space through the thickness from the table
  (``hsa.load_lookup``, ``config/hsa_lookup.json``)
  (voxelized unit cell, TauFactor; it already contains the channel fraction 1 - rho and the cell's tortuosity).
  Walls and pillars have tau = 1 so Dz = 1 - rho.
* ``rho * eps_wall**1.5`` is the electrolyte path inside the printed lines, in parallel with the channels with a
  Bruggeman exponent of 1.5 and no extra tortuosity of the lines: an upper bound of that path (RESEARCH §8.2 caveat).
  Equivalently ``B = eps_ch * (Dz / eps_ch) + (1 - eps_ch) * eps_wall**1.5`` with ``eps_ch = 1 - rho``.

Solid-phase transport is not tiered; the model uses one Bruggeman exponent for the solid (parameter ``solid_b``).
"""
from __future__ import annotations

from typing import Any, Optional

from .lookup import cell_key, pore_transport

EPS_WALL_DEFAULT = 0.27  # FIB-SEM of the 120 um wavy wall, 0.27 +- 0.04, range 0.16-0.34 (process rule)
WALL_EXPONENT = 1.5      # Bruggeman exponent of the in-line pores [ASSUMED]


def tier_porosity(rho: float, eps_wall: float = EPS_WALL_DEFAULT) -> float:
    """Total porosity of a tier: 1 - rho * (1 - eps_wall)."""
    return 1.0 - float(rho) * (1.0 - float(eps_wall))


def tier_transport(key: str, rho: float, eps_wall: float = EPS_WALL_DEFAULT) -> tuple[float, str]:
    """(B, note): D_eff/D0 of the tier = Dz(rho) from the table + rho * eps_wall**1.5 (see the module docstring)."""
    dz, note = pore_transport(key, rho)
    return dz + float(rho) * float(eps_wall) ** WALL_EXPONENT, note


def _profile_angle(profile: Any) -> Optional[float]:
    a = getattr(profile, "critical_angle_deg", None)
    return float(a) if a is not None else None


def tiers_from_design(design: dict, profile: Any = None, eps_wall: float = EPS_WALL_DEFAULT) -> list[dict]:
    """Per-tier dicts (bottom first): ``index, thickness_um, rho, porosity, B, cell_key, note``."""
    tiers = design.get("tiers")
    if tiers is None:
        dens = design.get("densities")
        if not dens or not design.get("total_thickness_um"):
            raise ValueError("a design needs 'tiers' or 'total_thickness_um' + 'densities'")
        t = float(design["total_thickness_um"]) / len(dens)
        tiers = [{"thickness_um": t, "density": d} for d in dens]
    out = []
    for i, t in enumerate(tiers, start=1):
        cell = t.get("cell", design.get("cell", "diamond"))
        angle = t.get("angle", design.get("angle", _profile_angle(profile)))
        rho = float(t["density"])
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"tier {i}: density {rho} is not in [0, 1)")
        key = cell_key(cell, angle)
        B, note = tier_transport(key, rho, eps_wall)
        out.append(dict(index=i, thickness_um=float(t["thickness_um"]), rho=rho,
                        porosity=tier_porosity(rho, eps_wall), B=B, cell_key=key, note=note))
    return out


def uniform_tiers(thickness_um: float, porosity: float, bruggeman: float = 1.5, n: int = 1) -> list[dict]:
    """n equal tiers of one porosity with B = porosity**bruggeman (the classic porous electrode; used to check the
    model against the R3 runs)."""
    return [dict(index=i, thickness_um=thickness_um / n, rho=None, porosity=porosity, B=porosity ** bruggeman,
                 cell_key=None, note="") for i in range(1, n + 1)]


def effective_transport(tiers: list[dict]) -> float:
    """Thickness-weighted harmonic mean of B (the one value for a series of slabs): used for H* and when a model
    version cannot vary B with depth."""
    L = sum(t["thickness_um"] for t in tiers)
    return L / sum(t["thickness_um"] / t["B"] for t in tiers)
