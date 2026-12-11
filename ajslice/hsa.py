"""
ajslice.hsa — the *High surface area build* toggle: computed metrics, presets and a sweep table (v1.2 module, item
A3; design specification, design notes and §8.3–§8.5).

process rule: "the battery optimization should be a toggle. Or perhaps as a general 'High surface area build'
toggle so its batteries and other variants". 14:25: the porosity inside a printed line is the LFP manuscript's FIB-SEM
of the 120 µm wavy wall, ε_wall = 0.27 ± 0.04 (sensitivity range 0.16–0.34).

* The panel's numbers come from the COMPUTED table (`config/hsa_lookup.json`, a verbatim copy of
  `research/2026-11-05_v120/c3/out/lookup.json`: TauFactor PeriodicSolver on voxelized cells, PoreSpy cross-check
  ≤ 1.4 %; R3 §8.3, ours): τ_z, D_eff / D₀, S_v · d, a / d and the solid path per cell × angle × density. Values are
  interpolated linearly in ρ (and in the angle between 40° and 55°) and FLAGGED outside 0.1–0.5. Walls keep their exact
  formulas (S_v = 4x(1 − x)/t, x = 1 − √(1 − ρ̄); τ_z = 1).
* Tier porosity ↔ lattice density: ε = 1 − ρ̄ (1 − ε_wall), ε_wall default 0.27 (maintainer 14:25).
* Every number is ajslice's own (ours): model or geometry results, not measurements, not calibrated to AJ-printed LFP.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Optional

#: the shipped computed table (package data: pyproject's "config/*.json")
LOOKUP_PATH = Path(__file__).resolve().parent / "config" / "hsa_lookup.json"
#: where it was computed (R3 C3; TauFactor, ours)
LOOKUP_SOURCE = "computed table (TauFactor on voxelized cells, ours; research/2026-11-05_v120/c3)"
#: the table's density range: outside it a value is extrapolated and flagged
TABLE_RHO = (0.1, 0.5)
#: the table's two angles (the presets 300 and 300-LFP)
TABLE_ANGLES = (40.0, 55.0)
#: lattice cells with an angle in the table key ("node_55"); the others are angle-free ("pillars", walls)
ANGLED_CELLS = ("node", "diamond", "x")
#: the table's names for the cells (truss "bcc" = node)
TABLE_CELLS = ("node", "diamond", "x", "pillars", "square", "hex", "wavy")
#: porosity inside a printed line — process rule: the LFP manuscript's FIB-SEM of the 120 µm wavy wall,
#: 0.27 ± 0.04 (90 tiles of 2 µm); a 2D area fraction taken as the volume fraction
EPS_WALL_DEFAULT = 0.27
#: its sensitivity range (an independent segmentation gave 0.16; the tiles ranged 0.22–0.34)
EPS_WALL_RANGE = (0.16, 0.34)


@lru_cache(maxsize=1)
def load_lookup() -> dict:
    """The computed table: {"node_55": {"0.2": {"a_over_d": …, "tau_z_pore": …, …}, …}, …} (ours)."""
    with open(LOOKUP_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _rows(key: str) -> list:
    tab = load_lookup()
    if key not in tab:
        raise KeyError(f"cell {key!r} is not in the computed table ({', '.join(sorted(tab))})")
    rows = sorted(tab[key].values(), key=lambda r: float(r["rho"]))
    return rows


def _interp_rho(rows: list, rho: float, field: str) -> Optional[float]:
    """Linear in ρ between the table's rows; outside them the end segment is continued (flagged by the caller). a/d is
    continued as ρ^-1/2 (the thin-strut scaling) so it stays positive. None when the table has no value."""
    xs = [float(r["rho"]) for r in rows]
    ys = [r.get(field) for r in rows]
    if any(y is None for y in ys):
        return None
    ys = [float(y) for y in ys]
    if field == "a_over_d" and (rho < xs[0] or rho > xs[-1]):
        i = 0 if rho < xs[0] else -1
        return ys[i] * math.sqrt(xs[i] / max(rho, 1e-9))
    if rho <= xs[0]:
        i = 0
    elif rho >= xs[-1]:
        i = len(xs) - 2
    else:
        i = max(j for j in range(len(xs) - 1) if xs[j] <= rho)
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    return y0 + (y1 - y0) * (rho - x0) / (x1 - x0)


def table_cell(cell: str) -> str:
    """The table's name of a cell ("bcc" → "node", "honeycomb" → "hex", "pillar" → "pillars")."""
    c = {"bcc": "node", "honeycomb": "hex", "pillar": "pillars", "pillar_grid": "pillars", "wavy_wall": "wavy",
         "triangle": "hex"}.get(cell, cell)
    if c not in TABLE_CELLS:
        raise ValueError(f"cell {cell!r} is not in the computed table; one of {', '.join(TABLE_CELLS)}")
    return c


def lookup(cell: str, rho: float, angle_deg: Optional[float] = None) -> dict:
    """The table's values for `cell` at density `rho` (and strut angle `angle_deg` for node / diamond / x): every
    numeric field interpolated linearly in ρ, and linearly in the angle between 40° and 55° (the nearest angle outside
    them, flagged). Adds ``flags`` (plain notes: outside the table's 0.1–0.5, angle outside 40–55°), ``source`` and
    the inputs. (ours)"""
    c = table_cell(cell)
    rho = float(rho)
    flags = []
    if not TABLE_RHO[0] - 1e-9 <= rho <= TABLE_RHO[1] + 1e-9:
        flags.append(f"density {rho:.0%} is outside the computed table ({TABLE_RHO[0]:.0%}–{TABLE_RHO[1]:.0%}): "
                     "extrapolated")
    if c in ANGLED_CELLS:
        ang = float(angle_deg if angle_deg is not None else TABLE_ANGLES[1])
        if ang < TABLE_ANGLES[0] - 1e-9 or ang > TABLE_ANGLES[1] + 1e-9:
            flags.append(f"angle {ang:g}° is outside the computed table (40°–55°): the nearest angle's values")
        lo, hi = TABLE_ANGLES
        w = min(1.0, max(0.0, (ang - lo) / (hi - lo)))
        r_lo, r_hi = _rows(f"{c}_{lo:g}"), _rows(f"{c}_{hi:g}")
        fields = [k for k in r_lo[0] if k not in ("rho", "angle")]
        out = {}
        for f in fields:
            a_, b_ = _interp_rho(r_lo, rho, f), _interp_rho(r_hi, rho, f)
            out[f] = None if a_ is None or b_ is None else (1.0 - w) * a_ + w * b_
    else:
        rows = _rows(c)
        out = {f: _interp_rho(rows, rho, f) for f in rows[0] if f not in ("rho", "angle")}
        ang = None
    for f in ("tau_z_pore", "tau_z_solid", "tau_xy_pore", "tau_xy_solid"):
        if out.get(f) is not None:
            out[f] = max(1.0, out[f])                      # a tortuosity is never below 1
    for f in ("Deff_z_pore", "Deff_xy_pore", "Deff_z_solid"):
        if out.get(f) is not None:
            out[f] = min(1.0, max(0.0, out[f]))
    out.update(cell=c, rho=rho, angle_deg=ang, flags=flags, source=LOOKUP_SOURCE)
    return out


def porosity_of_density(rho_bar: float, eps_wall: float = EPS_WALL_DEFAULT) -> float:
    """ε_tier = 1 − ρ̄ (1 − ε_wall) (maintainer 14:25; R3 §8.4): the electrode porosity of a tier whose printed lines fill
    ρ̄ of it and are themselves ε_wall porous."""
    return 1.0 - float(rho_bar) * (1.0 - float(eps_wall))


def density_of_porosity(eps: float, eps_wall: float = EPS_WALL_DEFAULT) -> float:
    """ρ̄ = (1 − ε) / (1 − ε_wall): the lattice density that gives the tier porosity ε."""
    return (1.0 - float(eps)) / (1.0 - float(eps_wall))


# --------------------------------------------------------------------------- #
# constants (every one editable through `metrics(…)`; source or [ASSUMED] beside it)
# --------------------------------------------------------------------------- #
#: electrolyte diffusivity D₀ (m²/s) — [ASSUMED] literature value pending Landesfeind 2019 (RESEARCH §7.3)
D0_DEFAULT = 3e-10
#: electrolyte conductivity σ₀ (S/m) — [ASSUMED] (RESEARCH §7.3)
SIGMA0_DEFAULT = 0.83
#: Bruggeman exponent α inside a porous printed line (D = ε^α); pessimistic 2.5 — [ASSUMED] (RESEARCH §7.3)
ALPHA_DEFAULT = 1.5
#: the C-rates of the battery block (PLAN §3)
C_RATES_DEFAULT = (0.5, 1, 2, 5)
#: warn when H / H* is above this (R3 §8.2: H* lands at 0.91–1.21 × the model's 80 %-utilization thickness, shown
#: ± 30 %; full utilization at 5C needs ~0.5 H*)
HH_WARN = 0.8
HSTAR_BAND = 0.30
#: the presets
PRESETS = ("general", "battery")
PRESET_LABELS = {"general": "General", "battery": "Battery electrode"}
#: straight-channel families first, then the 3D lattices (R3 §8.4: pillars / hex walls, then diamond; node stays the
#: first preloaded plain lattice, maintainer 02:54)
CELL_ORDER = {"battery": ("pillars", "hex", "diamond", "node"), "general": ("pillars", "hex", "square", "wavy",
                                                                             "diamond", "node", "x")}
#: battery grading (R3 §8.2): 3 tiers, ~5 porosity points apart (≤ 10), porosity rising toward the separator (density
#: falling with z), bottom tier ε ≥ 0.3; the opt-in "high-rate rescue" takes 10-point steps
BATTERY_TIERS = 3
BATTERY_STEP = 0.05
RESCUE_STEP = 0.10
MAX_STEP = 0.10
BOTTOM_EPS_MIN = 0.30
WALL_CELLS = ("square", "hex", "wavy")


def _rate_text(c: float) -> str:
    return {0.5: "C/2", 0.25: "C/4", 0.1: "C/10"}.get(float(c), f"{float(c):g}C")


# --------------------------------------------------------------------------- #
# the design as tiers
# --------------------------------------------------------------------------- #
def design_tiers(design) -> tuple[str, list, dict]:
    """(table cell, tiers [{"density", "height_um"}], extras) of a design: a dict {"cell", "density" | "tiers": [(z
    share | height_um, density) …], "height_um", "thickness_um", "angle_deg"}, a lattice BuildPlan (its
    `lattice_info`) or an infilled SectionStack (its meta["infill"])."""
    extras: dict = {}
    if isinstance(design, dict):
        d = dict(design)
    elif getattr(design, "lattice_info", None):
        info = design.lattice_info
        m = info.get("metrics") or {}
        kind = info.get("kind")
        cell = info.get("cell") or ("hex" if info.get("cell_shape") == "hex" else info.get("cell_shape"))
        d = {"cell": cell if kind != "cellular" else info.get("cell_shape", "hex"),
             "density": m.get("solid_fraction"), "height_um": info.get("height_um"),
             "thickness_um": info.get("wall_um") or (2 * info.get("strut_arc_r_um", 15.0) + 30.0)}
    elif getattr(design, "meta", None) and (design.meta or {}).get("infill"):
        inf = design.meta["infill"]
        tiers = [{"density": t.get("realised") or t.get("density_asked"), "height_um": t["layers"] * design.layer_height_mm
                  * 1000.0} for t in inf.get("tiers", [])]
        d = {"cell": inf.get("cell"), "tiers": tiers, "thickness_um": inf.get("printed_strut_um")}
    else:
        raise TypeError("design must be a dict of parameters, a lattice BuildPlan or an infilled SectionStack")
    cell = table_cell(d.get("cell") or "node")
    H = d.get("height_um")
    raw = d.get("tiers")
    if raw:
        tiers = []
        for t in raw:
            if isinstance(t, dict):
                tiers.append({"density": float(t["density"]), "height_um": float(t["height_um"])})
            else:
                z, rho = t
                tiers.append({"z_share": float(z), "density": float(rho)})
        if tiers and "z_share" in tiers[0]:
            if H is None:
                raise ValueError("tiers given as (z share, density) need height_um")
            zs = [t["z_share"] for t in tiers] + [1.0]
            tiers = [{"density": t["density"], "height_um": (zs[i + 1] - zs[i]) * float(H)} for i, t in
                     enumerate(tiers)]
    else:
        if d.get("density") is None:
            raise ValueError("the design needs a density (share 0–1) or tiers")
        tiers = [{"density": float(d["density"]), "height_um": float(H) if H is not None else None}]
    extras["thickness_um"] = d.get("thickness_um")
    extras["angle_deg"] = d.get("angle_deg")
    return cell, tiers, extras


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def sv_walls(t_um: float, rho: float) -> float:
    """S_v (mm⁻¹) of a wall grid: 4x(1 − x)/t, x = 1 − √(1 − ρ̄) (ours; exact for a square grid, ≤ 1–3 % for hex /
    wavy, R3 §8.3)."""
    x = 1.0 - math.sqrt(max(0.0, 1.0 - float(rho)))
    return 4.0 * x * (1.0 - x) / (float(t_um) / 1000.0)


def h_star_um(deff_m2_s: float, c_rate: float) -> float:
    """H* = √(D_eff · 3600 / C) (µm; ours, a scaling: R3 §8.2 found it 0.91–1.21 × the model's 80 %-utilization
    thickness)."""
    return math.sqrt(float(deff_m2_s) * 3600.0 / float(c_rate)) * 1e6


def metrics(design, profile=None, *, preset: str = "general", D0: Optional[float] = None, alpha: float = ALPHA_DEFAULT,
            c_rates=C_RATES_DEFAULT, eps_wall: float = EPS_WALL_DEFAULT, sigma0: Optional[float] = None,
            thickness_um: Optional[float] = None, D_s: Optional[float] = None) -> dict:
    """The *High surface area build* panel (RESEARCH §7.3 metrics; values from the computed table, walls by their exact
    formulas; ours). Returns {"preset", "values": {key: value}, "labels": {key: plain label}, "units": {key: unit},
    "tiers": [per-tier dicts], "notes": [...], "flags": [...], "constants": {name: (value, source)}}.

    Keys (both presets): density (mean realised, share), density_tiers, porosity_tiers (ε = 1 − ρ̄(1 − ε_wall)),
    loading_um (solid-equivalent thickness Σ ρ̄ h, µm — the areal loading ∝ it), Sv_mm (surface per volume, mm⁻¹),
    tau_z (pore, through the thickness), Deff_ratio (D_eff / D₀ of the open space through the thickness: the table's
    value; tiers in series), Deff_wall_ratio (ε_wall^α, inside a printed line), solid_path_um (longest path in a dense strut / wall), t_channel_s (H² / D_eff, electrolyte
    through the thickness), t_wall_s ((t/2)² / D_wall, electrolyte into a line). Battery preset only: H_star_um_<rate>
    and H_over_H_star_<rate> for each C-rate, plus warn (the C-rates above HH_WARN)."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)} (got {preset!r})")
    D0 = D0_DEFAULT if D0 is None else float(D0)
    sigma0 = SIGMA0_DEFAULT if sigma0 is None else float(sigma0)
    cell, tiers, ex = design_tiers(design)
    angle = ex.get("angle_deg")
    if angle is None and profile is not None:
        angle = float(profile.critical_angle_deg)
    t_um = thickness_um or ex.get("thickness_um")
    if t_um is None:
        t_um = float(profile.line_width_um) if profile is not None else 55.0
    t_um = float(t_um)
    flags, notes = [], []
    rows = []
    for t in tiers:
        rho = float(t["density"])
        L = lookup(cell, rho, angle)
        flags += [f for f in L["flags"] if f not in flags]
        eps_ch = 1.0 - rho
        if cell in WALL_CELLS:
            sv = sv_walls(t_um, rho)
            tau = 1.0
            sp = (L.get("solid_path_max") or 1.0) * t_um / 2.0
        elif cell == "pillars":
            sv = 4.0 * rho / (t_um / 1000.0)               # cylinders: 4ρ/d (exact)
            tau = 1.0
            sp = (L.get("solid_path_max") or 1.0) * t_um / 2.0
        else:
            sv = float(L["Sv_d"]) / (t_um / 1000.0)
            tau = float(L["tau_z_pore"])
            sp = float(L["solid_path_max"]) * t_um / 2.0
        # D_eff / D₀ of the open space through the thickness: the table's value for a lattice (TauFactor, R3 §8.3),
        # ε_ch / 1 for straight channels (walls, pillars: exact)
        deff_ratio = eps_ch if cell in WALL_CELLS or cell == "pillars" else float(L["Deff_z_pore"])
        rows.append({"density": rho, "height_um": t.get("height_um"), "porosity": porosity_of_density(rho, eps_wall),
                     "Sv_mm": sv, "tau_z": tau, "Deff_ratio": deff_ratio, "solid_path_um": sp,
                     "a_over_d": L.get("a_over_d")})
    hs = [r["height_um"] for r in rows]
    known = all(h is not None for h in hs)
    H = sum(hs) if known else None
    w = [h / H for h in hs] if known and H else [1.0 / len(rows)] * len(rows)
    rho_bar = sum(wi * r["density"] for wi, r in zip(w, rows))
    # through the thickness the tiers are in series: D_eff = H / Σ (h / D)
    deff_ratio = 1.0 / sum(wi / max(r["Deff_ratio"], 1e-12) for wi, r in zip(w, rows))
    deff = D0 * deff_ratio
    d_wall = D0 * eps_wall ** float(alpha)
    vals = {"density": rho_bar, "density_tiers": [r["density"] for r in rows],
            "porosity_tiers": [r["porosity"] for r in rows],
            "loading_um": (sum(r["density"] * r["height_um"] for r in rows) if known else None),
            "Sv_mm": sum(wi * r["Sv_mm"] for wi, r in zip(w, rows)),
            "tau_z": sum(wi * r["tau_z"] for wi, r in zip(w, rows)),
            "Deff_ratio": deff_ratio, "Deff_wall_ratio": eps_wall ** float(alpha),
            "solid_path_um": max(r["solid_path_um"] for r in rows),
            "t_channel_s": ((H * 1e-6) ** 2 / deff) if known and H else None,
            "t_wall_s": ((t_um / 2.0 * 1e-6) ** 2 / d_wall)}
    labels = {"density": "Density (mean, realised)", "density_tiers": "Density per tier",
              "porosity_tiers": "Porosity per tier", "loading_um": "Solid thickness (loading ∝)",
              "Sv_mm": "Surface area per volume", "tau_z": "Tortuosity through the thickness",
              "Deff_ratio": "Effective diffusivity ÷ D₀", "Deff_wall_ratio": "Diffusivity inside a line ÷ D₀",
              "solid_path_um": "Longest solid path",
              "t_channel_s": "Electrolyte time through the thickness", "t_wall_s": "Electrolyte time into a line"}
    units = {"density": "", "density_tiers": "", "porosity_tiers": "", "loading_um": "µm", "Sv_mm": "mm⁻¹",
             "tau_z": "", "Deff_ratio": "", "Deff_wall_ratio": "", "solid_path_um": "µm", "t_channel_s": "s",
             "t_wall_s": "s"}
    if D_s:
        vals["t_solid_s"] = (vals["solid_path_um"] * 1e-6) ** 2 / float(D_s)
        labels["t_solid_s"] = "Solid diffusion time (dense line)"
        units["t_solid_s"] = "s"
    consts = {"D0": (D0, "[ASSUMED] electrolyte D₀, editable"),
              "alpha": (float(alpha), "[ASSUMED] Bruggeman exponent inside a printed line (1.5; pessimistic 2.5)"),
              "eps_wall": (float(eps_wall), "your value: LFP manuscript FIB-SEM, 120 µm wavy wall, 0.27 ± "
                                            "0.04 (range 0.16–0.34)"),
              "sigma0": (sigma0, "[ASSUMED] electrolyte σ₀, editable"),
              "thickness_um": (t_um, "the printed strut / wall width (one drop ≈ one line [VERIFY])")}
    if preset == "battery":
        warn = []
        for c in c_rates:
            rt = _rate_text(c)
            hstar = h_star_um(deff, c)
            vals[f"H_star_um_{rt}"] = hstar
            labels[f"H_star_um_{rt}"] = f"Critical thickness H* at {rt} (± 30 %)"
            units[f"H_star_um_{rt}"] = "µm"
            if known and H:
                hh = H / hstar
                vals[f"H_over_H_star_{rt}"] = hh
                labels[f"H_over_H_star_{rt}"] = f"H / H* at {rt}"
                units[f"H_over_H_star_{rt}"] = ""
                if hh > HH_WARN:
                    warn.append(rt)
        vals["warn"] = warn
        labels["warn"] = "C-rates past 0.8 H*"
        units["warn"] = ""
        if warn:
            notes.append(f"thicker than 0.8 H* at {', '.join(warn)}: the electrolyte may not reach the bottom at that "
                         "rate (5C needs ~0.5 H*; ± 30 %, ours)")
    rows_out = [dict(r) for r in rows]
    return {"preset": preset, "cell": cell, "values": vals, "labels": labels, "units": units, "tiers": rows_out,
            "notes": notes, "flags": flags, "constants": consts,
            "basis": "computed table (TauFactor on voxelized cells) + exact wall formulas; ours, not measured"}


# --------------------------------------------------------------------------- #
# presets
# --------------------------------------------------------------------------- #
#: v1.3 (module finding): at a low mean density the top tier came out negative — its density is kept ≥ this
#: (the step shrinks, or one uniform tier) [ASSUMED] (ours)
TOP_DENSITY_MIN = 0.01


def battery_grade(mean_density: float, *, n_tiers: int = BATTERY_TIERS, step: float = BATTERY_STEP,
                  eps_wall: float = EPS_WALL_DEFAULT, rescue: bool = False) -> tuple[list, list]:
    """(grade [(z share, density) …] bottom → top, notes): n equal tiers whose porosity rises `step` per tier toward
    the separator (density falling with z) around the mean porosity of `mean_density` — the mean kept — with the bottom
    tier at ε ≥ 0.3 (the step shrinks to keep it; R3 §8.2). `rescue`: the opt-in high-rate rescue's 10-point steps."""
    n = int(n_tiers)
    if not 2 <= n <= 3:
        raise ValueError(f"the battery preset uses 2–3 tiers (got {n})")
    st = RESCUE_STEP if rescue else float(step)
    st = min(st, MAX_STEP)
    eps_mean = porosity_of_density(mean_density, eps_wall)
    notes = []
    offs = [(i - (n - 1) / 2.0) for i in range(n)]                # −1, 0, +1 (3 tiers) / −½, +½ (2 tiers)
    lo = eps_mean + offs[0] * st
    if lo < BOTTOM_EPS_MIN - 1e-12:
        room = (eps_mean - BOTTOM_EPS_MIN) / (-offs[0]) if offs[0] else 0.0
        if room <= 1e-6:
            notes.append(f"mean porosity {eps_mean:.0%} is at or below the bottom tier's 30 %: one uniform tier")
            return [(0.0, float(mean_density))], notes
        notes.append(f"steps of {room * 100:.1f} porosity points (not {st * 100:.0f}) so the bottom tier stays at ε "
                     "≥ 30 %")
        st = room
    hi_max = porosity_of_density(TOP_DENSITY_MIN, eps_wall)      # v1.3: the top tier keeps some lattice
    if eps_mean + offs[-1] * st > hi_max + 1e-12:
        room = (hi_max - eps_mean) / offs[-1] if offs[-1] else 0.0
        if room <= 1e-6:
            notes.append(f"mean porosity {eps_mean:.0%} leaves no room to grade: one uniform tier")
            return [(0.0, float(mean_density))], notes
        notes.append(f"steps of {room * 100:.1f} porosity points so the top tier keeps a lattice (density ≥ "
                     f"{TOP_DENSITY_MIN:.0%})")
        st = room
    eps = [eps_mean + o * st for o in offs]
    rho = [max(0.0, density_of_porosity(e, eps_wall)) for e in eps]
    if rescue:
        notes.append("high-rate rescue: 10-point steps — the dense bottom tier is given up at high rate")
    return [(i / n, r) for i, r in enumerate(rho)], notes


def apply_preset(params: dict, preset: str, *, profile=None, n_tiers: int = BATTERY_TIERS,
                 eps_wall: float = EPS_WALL_DEFAULT, rescue: bool = False) -> dict:
    """The *High surface area build* preset applied to a parameter set ({"cell", "density", "grade", …}): returns a
    NEW dict with "preset", "cells" (the order offered: straight channels first, then diamond / node), "cell" (the
    asked one if offered, else the first 3D lattice — Fill with lattice builds node / diamond / x), "wall_um" /
    "strut_drops" (the thinnest printable: one line / one drop), "grade" (battery: `battery_grade` through
    `clamp_self_supporting`; general: as asked — no grading unless asked) and "notes"."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)} (got {preset!r})")
    out = dict(params or {})
    out["preset"] = preset
    order = CELL_ORDER[preset]
    out["cells"] = list(order)
    cell = out.get("cell")
    if cell is not None and table_cell(cell) not in order:
        out.setdefault("notes", []).append(f"{cell} is not offered by the {PRESET_LABELS[preset]} preset")
        cell = None
    if cell is None:
        cell = next(c for c in order if c in ("diamond", "node", "x"))
    out["cell"] = cell
    out["strut_drops"] = 1
    if profile is not None:
        out["wall_um"] = float(profile.line_width_um)
    notes = list(out.get("notes") or [])
    if preset == "battery":
        mean = float(out.get("density") or 0.2)
        if out.get("grade"):
            grade = [(float(z), float(d)) for z, d in out["grade"]]
            notes.append("the asked grade is kept (through the self-supporting clamp)")
        else:
            grade, n_ = battery_grade(mean, n_tiers=n_tiers, eps_wall=eps_wall, rescue=rescue)
            notes += n_
        from .optimize.infill import clamp_self_supporting
        dens = clamp_self_supporting([d for _, d in grade], 1.0, 1.0)
        out["grade"] = [(z, float(d)) for (z, _), d in zip(grade, dens)]
        out["rescue"] = bool(rescue)
    else:
        out["grade"] = [(float(z), float(d)) for z, d in out["grade"]] if out.get("grade") else None
    out["notes"] = notes
    return out


# --------------------------------------------------------------------------- #
# the sweep table (no optimizer in 1.2: R3 §8.2)
# --------------------------------------------------------------------------- #
SWEEP_AXES = ("cell_um", "density", "height_um")


def _lattice_kind(cell: str) -> tuple[str, dict]:
    c = table_cell(cell)
    if c == "x":
        return "pillar_strut", {"cell": "x", "cell_shape": "square"}
    if c in ("node", "diamond"):
        return "truss", {"cell": c, "cell_shape": "square"}
    if c in ("hex", "square"):
        return "cellular", {"cell_shape": c}
    return "", {}


def _density_of(cell: str, cell_um: float, profile, t_um: float) -> Optional[float]:
    c = table_cell(cell)
    if c in ("node", "diamond", "x"):
        from .optimize.infill import periodic_density
        return periodic_density(c, cell_um / 1000.0, profile)
    if c in WALL_CELLS:
        x = min(1.0, t_um / cell_um)
        return 1.0 - (1.0 - x) ** 2
    if c == "pillars":
        return min(1.0, math.pi * t_um ** 2 / (4.0 * cell_um ** 2))
    return None


def _printable(cell: str, cell_um: float, height_um: float, profile, t_um: float) -> tuple[bool, str]:
    """Whether a small sample of the design passes the lattice self-check (0 FAIL; `lattice.lattice` raises when a
    combination would FAIL) — (printable, why not)."""
    from . import lattice as L
    kind, kw = _lattice_kind(cell)
    if not kind:
        if table_cell(cell) == "pillars":                 # vertical drop columns: printable while they stand apart
            return (cell_um > t_um, "" if cell_um > t_um else "the pillars touch (pitch ≤ their width)")
        return True, ""
    try:
        if kind == "cellular":
            plan = L.lattice(kind, profile, cell_um=cell_um, nx=2, ny=2, wall_um=t_um,
                             height_um=height_um if height_um else 10.0 * float(profile.layer_height_um), **kw)
        else:
            plan = L.lattice(kind, profile, cell_um=cell_um, nx=1, ny=1, height_um=height_um, **kw)
    except ValueError as exc:
        return False, str(exc)
    from .model import Severity
    fails = [f for f in L.check_lattice(plan) if f.severity == Severity.FAIL]
    return (not fails), (fails[0].message if fails else "")


def _lattice_limits(kind: str, profile, cell_um: float, kw: dict) -> dict:
    from .lattice import lattice_limits
    return lattice_limits(kind, profile, cell_um=cell_um, **kw)


def sweep(params: dict, axis: str, values, *, profile, preset: str = "general", eps_wall: float = EPS_WALL_DEFAULT,
          c_rate: float = 1.0, D0: Optional[float] = None, alpha: float = ALPHA_DEFAULT) -> list[dict]:
    """A Pareto table over one parameter (no optimizer): one row per value of `axis` ("cell_um", "density" or
    "height_um") with {"value", "density", "loading_um", "H_over_H_star" (at `c_rate`), "Sv_mm", "printable", "why"}
    (ours). `params`: {"cell", "cell_um" | "density", "height_um" (default: one cell's height at the strut angle),
    "thickness_um"}. `printable` is False where the lattice self-check would FAIL (`lattice` refuses it)."""
    if axis not in SWEEP_AXES:
        raise ValueError(f"axis must be one of {', '.join(SWEEP_AXES)} (got {axis!r})")
    cell = params.get("cell") or "node"
    t_um = float(params.get("thickness_um") or (float(profile.droplet_um) * 2.0 if table_cell(cell) in
                                                 ("node", "diamond", "x") else float(profile.line_width_um)))
    rows = []
    for v in values:
        p = dict(params)
        p[axis] = float(v)
        H = p.get("height_um")
        H_asked = H
        if axis == "density" or (p.get("density") is not None and axis != "cell_um" and not p.get("cell_um")):
            rho = float(p["density"])
            cell_um = p.get("cell_um")
            if cell_um is None or axis == "density":
                c = table_cell(cell)
                if c in ("node", "diamond", "x"):
                    from .optimize.infill import solve_cell_width
                    cell_um = solve_cell_width(c, rho, profile)["a_mm"] * 1000.0
                else:
                    cell_um = float(lookup(c, rho)["a_over_d"]) * t_um
        else:
            cell_um = float(p["cell_um"])
            rho = _density_of(cell, cell_um, profile, t_um)
        if H is None:                                     # one cell's height at the strut angle (lattices)
            kind, kw = _lattice_kind(cell)
            H = (float(_lattice_limits(kind, profile, cell_um, kw)["tier_height_um"]) if kind in ("truss",
                 "pillar_strut") else 100.0 * float(profile.layer_height_um))
        H = float(H)
        m = metrics({"cell": cell, "density": rho, "height_um": H, "thickness_um": t_um}, profile,
                    preset="battery", c_rates=(c_rate,), eps_wall=eps_wall, D0=D0, alpha=alpha)
        rt = _rate_text(c_rate)
        ok, why = _printable(cell, float(cell_um), H_asked, profile, t_um)
        rows.append({"value": float(v), "cell_um": float(cell_um), "density": rho, "height_um": H,
                     "loading_um": m["values"]["loading_um"], "H_over_H_star": m["values"].get(f"H_over_H_star_{rt}"),
                     "Sv_mm": m["values"]["Sv_mm"], "printable": bool(ok), "why": why})
    return rows
