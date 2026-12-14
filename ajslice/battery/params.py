"""
ajslice.battery.params — the battery check's parameter set: every value with its source, all editable (v1.2).

Qt-free and PyBaMM-free (the values are plain numbers; `model` turns them into PyBaMM parameters).

Defaults (ours = model choices; nothing is measured on the ink):
* LFP positive electrode, particles, electrolyte (Prada) and separator porosity: PyBaMM's ``Prada2013`` set
  (Prada et al., J. Electrochem. Soc. 160, A616 (2013); PyBaMM, BSD-3).
* Lithium-metal counter electrode: PyBaMM's ``Xu2019`` set (Xu et al., 2019; PyBaMM, BSD-3).
* Separator: Celgard, 25 um.  Its porosity is NOT set from the grade: Celgard's grades differ
  [VERIFY the datasheet of the grade in use]; the default is Prada's 0.45, labelled.
* Electrolyte "Valoen": D(c) and kappa(c) of Valoen & Reimers 2005 as shipped in PyBaMM's ``Xu2019`` set, 1 M, t+ 0.38.
* eps_wall 0.27: FIB-SEM of the 120 um wavy wall in the LFP manuscript (0.27 +- 0.04; range 0.16-0.34).
* d0_panel 3e-10 m2/s: the electrolyte D0 used for the instant H* estimate and the Echem tab's penetration
  mode [ASSUMED].
* Numerics (mesh, tolerances): ours; the R3 runs used x_p 60, r_p 20.

`default_params()` returns a dict ``{key: Param}``; `values(params)` the plain ``{key: value}`` used by `model`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Any

LABEL = "model, not calibrated to your ink"

PRADA = "Prada2013 (PyBaMM, BSD-3)"
XU = "Xu2019 (PyBaMM, BSD-3)"
YOUR_VALUE = "Your value"      # v1.2: no names or dates in the app


@dataclass
class Param:
    key: str
    label: str
    value: Any
    unit: str
    source: str
    tip: str = ""
    lo: float | None = None
    hi: float | None = None
    choices: tuple = field(default_factory=tuple)


def _p(*a, **k) -> Param:
    return Param(*a, **k)


def default_params() -> dict[str, Param]:
    ps = [
        _p("eps_wall", "Porosity inside a printed line", 0.27, "", YOUR_VALUE + ": FIB-SEM of the 120 µm wavy wall in the LFP manuscript (0.27 ± 0.04)",
           "Range 0.16–0.34 in the manuscript's segmentations.", 0.05, 0.6),
        _p("separator_um", "Separator thickness", 25.0, "µm", YOUR_VALUE + ": Celgard, 25 µm", "", 5, 100),
        _p("separator_eps", "Separator porosity", 0.45, "", "Prada2013 [VERIFY the Celgard grade's porosity]",
           "Celgard grades differ; set the datasheet value of your grade.", 0.2, 0.8),
        _p("separator_b", "Separator Bruggeman exponent", 1.5, "", PRADA, "", 1.0, 3.0),
        _p("electrolyte", "Electrolyte model", "Prada", "", "Prada2013 (D 2e-10 m² s⁻¹, κ(c)) or Valoen2005 (Xu2019 set)",
           "Prada: constant D. Valoen: D(c) and κ(c), 1 M, t+ 0.38.", choices=("Prada", "Valoen")),
        _p("c_e0", "Electrolyte concentration", 1200.0, "mol m⁻³", PRADA + " (1000 with the Valoen model)", "", 300, 3000),
        _p("particle_radius_nm", "LFP particle radius", 50.0, "nm", PRADA, "", 5, 2000),
        _p("particle_D", "LFP solid diffusivity", 5.9e-18, "m² s⁻¹", PRADA + " (literature values span orders of magnitude)",
           "LiionDB lists 12 LFP papers that disagree by orders of magnitude.", 1e-20, 1e-12),
        _p("solid_conductivity", "Electrode conductivity", 0.33795074, "S m⁻¹", PRADA, "", 1e-3, 100),
        _p("solid_b", "Solid Bruggeman exponent", 1.5, "", PRADA + " (not varied with depth)", "", 1.0, 3.0),
        _p("cutoff_V", "Lower voltage cut-off", 2.5, "V", "ours", "", 2.0, 3.2),
        _p("d0_panel", "Electrolyte D0 for H*", 3e-10, "m² s⁻¹", "[ASSUMED] (panel constant)",
           "The instant H* estimate and the Echem tab's penetration mode use it.", 1e-11, 1e-8),
        _p("mesh_x", "Mesh points in the electrode", 60, "", "ours (default 60)", "30 is quicker and about 1–2 % coarser.", 20, 150),
        _p("mesh_r", "Mesh points in a particle", 20, "", "ours (default 20)", "", 8, 60),
    ]
    return {p.key: p for p in ps}


def values(params: dict[str, Param] | dict[str, Any] | None = None) -> dict[str, Any]:
    """Plain {key: value}.  Accepts the Param dict, a plain dict of overrides (merged over the defaults) or None."""
    base = {k: p.value for k, p in default_params().items()}
    if not params:
        return base
    for k, v in params.items():
        if k not in base:
            raise KeyError(f"unknown battery parameter {k!r}")
        base[k] = v.value if isinstance(v, Param) else v
    if base["electrolyte"] == "Valoen" and (not params or "c_e0" not in params):
        base["c_e0"] = 1000.0
    return base


def as_table(vals: dict[str, Any] | None = None) -> list[dict]:
    """Rows for the panel / the result: label, value, unit, source."""
    vals = values(vals)
    rows = []
    for k, p in default_params().items():
        q = copy.copy(p)
        q.value = vals[k]
        rows.append(asdict(q))
    return rows
