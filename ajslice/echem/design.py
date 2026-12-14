"""
ajslice.echem.design — what the Echem tab knows about the design on screen (v1.3; ours).

    info = describe(design, profile)

`design` is whatever the workspace shows: a lattice BuildPlan (`lattice_info`), a generated shape (wavy wall, pillar
grid, pad), a sliced STL plan or an optimizer stack.  The result names the design's kind, its cell in the TauFactor
table (when it has one), its tiers (density and height, bottom first), the *High surface area build* metrics of
`hsa.metrics` with the battery preset (porosity, transport, H*), the 3D unit cell to solve (lattices) and the battery
design `battery.tiers.tiers_from_design` reads.  Designs with no table cell (an STL part, a pad, a lattice with
pillars) get their transport from the diffusion map instead (`battery_tiers(info, cut)`).
"""
from __future__ import annotations

import math
from typing import Any, Optional

UNIT_CELLS = ("node", "diamond", "x")


def _lattice(design: Any) -> Optional[dict]:
    info = getattr(design, "lattice_info", None)
    return info if isinstance(info, dict) and info else None


def kind_of(design: Any) -> str:
    """lattice | infill | wavy | pillars | pad | stl | shape."""
    if _lattice(design):
        return "lattice"
    meta = getattr(design, "meta", None)
    if isinstance(meta, dict) and meta.get("infill"):
        return "infill"
    name = str(getattr(design, "name", "") or "")
    note = str(getattr(design, "scale_note", "") or "")
    if name.startswith("WavyWall") or note.startswith("wavy wall"):
        return "wavy"
    if name.startswith("Pad_2D") or note.startswith("pad "):
        return "pad"
    layers = getattr(design, "layers", None) or []
    if any(getattr(L, "polygons", None) for L in layers):
        return "stl"
    if getattr(design, "columns", None) and not getattr(design, "paths", None):
        return "pillars"
    return "shape"


def _table_cell(kind: str, design: Any) -> Optional[str]:
    from .. import hsa
    if kind == "lattice":
        info = _lattice(design)
        lk = info.get("kind")
        if lk == "cellular":
            c = info.get("cell_shape") or "hex"
        elif lk == "pillar_strut" and info.get("cell") != "x":
            return None                                   # pillars + node / pyramid struts: not in the table
        else:
            c = info.get("cell") or "node"
        try:
            return hsa.table_cell(c)
        except ValueError:
            return None
    if kind == "infill":
        try:
            return hsa.table_cell(design.meta["infill"].get("cell") or "node")
        except (ValueError, KeyError):
            return None
    return {"wavy": "wavy", "pillars": "pillars"}.get(kind)


def _angle(design: Any, profile: Any) -> float:
    info = _lattice(design) or {}
    built = info.get("strut_angle_built_deg")
    if built:
        try:
            return float(sum(built) / len(built))
        except TypeError:
            return float(built)
    return float(getattr(profile, "critical_angle_deg", 55.0) or 55.0)


def _label(kind: str, design: Any, cell: Optional[str]) -> str:
    info = _lattice(design) or {}
    if kind == "lattice":
        n = f"{info.get('nx', '?')} × {info.get('ny', '?')}" + (f" × {info['nz']}" if info.get("nz") else "")
        return f"{(cell or info.get('cell') or 'lattice').capitalize()} lattice · {n}"
    return {"infill": "Lattice infill", "wavy": "Wavy wall", "pillars": "Pillar grid", "pad": "Pad",
            "stl": "STL design", "shape": "Shape"}[kind]


def _wall_bead_um(profile: Any, n_layers: int) -> float:
    """A wavy wall's thickness µm: the profile's bead width (55 µm when it has none, as before); with a width table
    the bead width of a stack `n_layers` tall (`ProcessProfile.line_width_at_um`)."""
    lw = getattr(profile, "line_width_um", None)
    if lw and hasattr(profile, "width_table") and profile.width_table():
        return float(profile.line_width_at_um(max(1, int(n_layers))))
    return float(lw or 55.0)


def describe(design: Any, profile: Any, *, eps_wall: Optional[float] = None, alpha: Optional[float] = None,
             D0: Optional[float] = None, c_rates=None, layers: Optional[dict] = None) -> dict:
    """See the module docstring.  Keys: kind, label, cell (table cell or None), angle_deg, height_um (to the last
    printed layer), density (mean solid share), tiers [{density, height_um, porosity}], metrics (`hsa.metrics`,
    battery preset, or None),
    battery_design (dict for `battery.tiers.tiers_from_design`, or None), unit_cell ({cell, rho, angle_deg} or None),
    grade (the battery preset's tiers at this mean density and the self-supporting clamp), eps_wall, alpha, D0,
    c_rates, notes."""
    from .. import hsa
    from ..optimize.infill import clamp_self_supporting
    eps_wall = hsa.EPS_WALL_DEFAULT if eps_wall is None else float(eps_wall)
    alpha = hsa.ALPHA_DEFAULT if alpha is None else float(alpha)
    D0 = hsa.D0_DEFAULT if D0 is None else float(D0)
    c_rates = tuple(c_rates or hsa.C_RATES_DEFAULT)
    kind = kind_of(design)
    cell = _table_cell(kind, design)
    angle = _angle(design, profile)
    notes: list = []
    if layers is None:
        from .diffusion import design_layers
        layers = design_layers(design, profile)
    H = float(layers["z_um"][-1] - layers["z_um"][0]) if len(layers["z_um"]) > 1 else 0.0
    top_k = layers.get("top_k")
    if top_k is not None and 0 <= top_k < len(layers["geoms"]) - 1:    # 1.9: the part ends at its last printed layer
        H = float(layers["z_um"][top_k + 1] - layers["z_um"][0])
    metrics = None
    if kind in ("lattice", "infill") and cell is not None:
        try:
            metrics = hsa.metrics(design, profile, preset="battery", eps_wall=eps_wall, alpha=alpha, D0=D0,
                                  c_rates=c_rates)
        except (TypeError, ValueError, KeyError) as exc:
            notes.append(f"no table metrics: {exc}")
    if metrics is None:
        from ..electrode import electrode_metrics
        try:
            em = electrode_metrics(design, profile)
            rho = em.get("solid_fraction")
        except Exception as exc:                          # noqa: BLE001 - a design the metrics cannot read
            rho = None
            notes.append(f"no solid fraction: {exc}")
        if rho is not None and cell is not None:
            # a pillar's thickness: 2 × the deposit size (`model.deposit_um`: the arc diameter unless deposit from
            # bead width, then the bead width at the design's printed layer count); a wavy wall's: its bead width,
            # with a width table the bead of the whole wall's stack.  Both read the printed layers (`geoms`, n of
            # them), never `z_um`, which holds their n + 1 edges (1.9: the pillar read the edges)
            from ..model import deposit_um
            t_um = _wall_bead_um(profile, len(layers["geoms"])) if kind == "wavy" else \
                float(deposit_um(profile, len(layers["geoms"])) if hasattr(profile, "arc_diameter_um") else 30.0) * 2.0
            try:
                metrics = hsa.metrics({"cell": cell, "density": float(rho), "height_um": H, "thickness_um": t_um},
                                      profile, preset="battery", eps_wall=eps_wall, alpha=alpha, D0=D0,
                                      c_rates=c_rates)
            except (TypeError, ValueError, KeyError) as exc:
                notes.append(f"no table metrics: {exc}")
        if metrics is None:
            tiers = [{"density": float(rho) if rho is not None else None, "height_um": H,
                      "porosity": hsa.porosity_of_density(rho, eps_wall) if rho is not None else None}]
    if metrics is not None:
        tiers = [{"density": float(t["density"]), "height_um": float(t["height_um"] or 0.0) or H / len(metrics["tiers"]),
                  "porosity": float(t["porosity"])} for t in metrics["tiers"]]
        if sum(t["height_um"] for t in tiers) <= 0:
            for t in tiers:
                t["height_um"] = H / len(tiers)
    dens = [t["density"] for t in tiers if t["density"] is not None]
    hs = [t["height_um"] for t in tiers if t["density"] is not None]
    rho_mean = (sum(d * h for d, h in zip(dens, hs)) / sum(hs)) if dens and sum(hs) > 0 else (dens[0] if dens else None)
    battery_design = None
    if cell is not None and dens:
        battery_design = {"cell": cell, "angle": angle,
                          "tiers": [{"thickness_um": float(t["height_um"]), "density": float(t["density"])}
                                    for t in tiers]}
    unit = None
    if kind in ("lattice", "infill") and cell in UNIT_CELLS and rho_mean:
        unit = {"cell": cell, "rho": float(rho_mean), "angle_deg": angle}
    grade = None
    if rho_mean:
        try:
            g, gnotes = hsa.battery_grade(float(rho_mean), eps_wall=eps_wall)
            asked = [d for _, d in g]
            clamped = [float(v) for v in clamp_self_supporting(asked, 1.0, 1.0)]
            grade = {"mean_density": float(rho_mean), "mean_porosity": hsa.porosity_of_density(rho_mean, eps_wall),
                     "tiers": [{"z_share": float(z), "density": float(d), "porosity": hsa.porosity_of_density(d, eps_wall)}
                               for (z, d) in g], "clamped": clamped,
                     "clamp_changed": any(abs(a - b) > 1e-9 for a, b in zip(asked, clamped)), "notes": gnotes,
                     "step": hsa.BATTERY_STEP, "bottom_min": hsa.BOTTOM_EPS_MIN}
        except ValueError as exc:
            notes.append(str(exc))
        own = [t["density"] for t in tiers if t["density"] is not None]
        if own:
            cl = [float(v) for v in clamp_self_supporting(own, 1.0, 1.0)]
            grade = dict(grade or {})
            grade["own"] = own
            grade["own_clamped"] = cl
            grade["own_changed"] = any(abs(a - b) > 1e-9 for a, b in zip(own, cl))
    return {"kind": kind, "label": _label(kind, design, cell), "cell": cell, "angle_deg": angle, "height_um": H,
            "density": rho_mean, "tiers": tiers, "metrics": metrics, "battery_design": battery_design,
            "unit_cell": unit, "grade": grade, "eps_wall": eps_wall, "alpha": alpha, "D0": D0, "c_rates": c_rates,
            "notes": notes, "name": str(getattr(design, "name", "") or "")}


def battery_tiers(info: dict, cut: Optional[dict] = None, profile: Any = None) -> tuple[list, str]:
    """(tiers for `battery.model.evaluate`, where their transport comes from).  A design with a table cell uses
    `battery.tiers.tiers_from_design` (the table's channels + the walls in parallel); any other design one tier with the
    diffusion map's ε and D_eff / D0 (walls included), or Bruggeman ε^α while no map has been computed."""
    from ..battery import tiers as BT
    eps_wall = float(info.get("eps_wall", 0.27))
    bd = info.get("battery_design")
    if bd:
        return BT.tiers_from_design(bd, profile, eps_wall), "table"
    H = float(info.get("height_um") or 0.0)
    rho = info.get("density")
    if H <= 0:
        return [], "none"
    if cut is not None and cut.get("deff_ratio"):
        eps = float(cut["eps"])
        B = float(cut["deff_ratio"])
        return [dict(index=1, thickness_um=H, rho=rho, porosity=eps, B=min(B, eps), cell_key=None,
                     note="transport from the diffusion map (2D cut)")], "cut"
    if rho is None:
        return [], "none"
    eps = 1.0 - float(rho) * (1.0 - eps_wall)
    a = float(info.get("alpha", 1.5))
    return [dict(index=1, thickness_um=H, rho=rho, porosity=eps, B=eps ** a, cell_key=None,
                 note="Bruggeman until the diffusion map is computed")], "bruggeman"


#: voxels across a strut the unit cell aims for (the cell grows from 48 up to 64 voxels for it; ours: at 6 voxels the
#: solve stays within ≈ 1–2 % of the table, at 8 within 1 %, and a sparse cell at 64 voxels takes ~3× as long)
STRUT_VOXELS = 6


def unit_cell_n(cell: str, rho: float, angle_deg: float) -> int:
    """Voxels across the cell so a strut is ≥ STRUT_VOXELS thick, within 48–64 (the table's a / d, ρ^−½ outside
    it)."""
    from .. import hsa
    from .unitcell import N_DEFAULT, N_RANGE
    try:
        ad = float(hsa.lookup(cell, rho, angle_deg)["a_over_d"])
    except (KeyError, ValueError, TypeError):
        return N_DEFAULT
    n = int(math.ceil(STRUT_VOXELS * ad))
    return int(min(max(n, N_DEFAULT), N_RANGE[1]))
