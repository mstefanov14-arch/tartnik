"""
ajslice.echem.penetration — how deep the electrolyte reaches at a C-rate: the diffusion map's second mode (1.9, row
E3m; numpy + scipy only; ours).

    p = params(eps_wall=…, alpha=…, d0=…, c0=…)               the parameters, each with where it comes from
    res = penetration_map(cut, c_rate=1.0, p=p)               cut = `diffusion.rasterize(…)` or a diffusion map
    exact = slab_exact(L_um, lam_um, z_um)                    the closed form of a uniform slab (the solver's check)

**What it answers.**  The tortuosity factor (the map's first mode) belongs to the pores alone: the electrolyte runs from
the separator side to the collector and the material takes nothing, so where the material touches the electrolyte does
not enter it.  Here the printed material takes ions where it touches the electrolyte, at the rate the C-rate asks for:
material near the separator is fed first and material deeper down only with what is left, so contacts at different
heights matter.

**The model** (pseudo-steady, on the diffusion map's 2D cut and its pixels):

    ∇·(D ∇c) = k c            in the electrolyte of the electrode: the channels and the pores of the printed lines
    D = D0 in a channel, D0 ε_wall^α in a printed line (the diffusion map's values)
    k = S0 / c0 in a printed line, 0 in a channel
    S0 = C · c_max · f_AM · (1 − ε_wall) / 3600    mol m⁻³ s⁻¹: the lithium a printed line takes per second and per
         unit of its volume at C-rate C — its capacity × C / F, the capacity on the battery check's definition
         (`battery.model`: Q_th = F c_max f_AM (1 − ε))
    c = c0 on the separator-side face (the cell's top row, flat, `domain`); no flux through the current collector
    (the bottom) or through the cell's edges (the outermost printed material, or the footprint's edges).  Every
    unprinted pixel of the cell is electrolyte, so a printed face takes ions wherever it meets it, its sides too.

The material takes ions at the C-rate's demand where the electrolyte is at c0 and in proportion to the local
concentration below it (first order [ASSUMED: a linear sink, the simplest that cannot take what is not there]); every
ion it takes arrives by diffusion (migration left out, so the sink counts the whole current / F: the faster-depleting
bound [ASSUMED]).  Pseudo-steady: the electrolyte settles (in about H² / D) faster than the discharge lasts
(3600 / C s); at high rates on thick parts this holds less well.  A 2D cut, as the first mode: a strut crossing the
plane blocks the electrolyte there although it could go around in 3D.

**Reported** (every number a model result, est.):

* c / c0 on the cut (the map) and flow lines from the separator side that end where the flux has fallen to
  `DEPTH_FRACTION` of the mean flux entering at the top (the material has taken the rest);
* utilisation per height: the mean of c / c0 over the printed material in each row — the share of the local capacity
  the material reaches at this C-rate (with a first-order sink, the local rate over the asked rate); the cut's
  utilisation is the same mean over all its printed material;
* the penetration depth: the depth below the separator-side face where the mean concentration of the electrolyte in a
  row (channels weigh 1, printed lines ε_wall: the electrolyte's volume) first falls to `DEPTH_FRACTION` × c0 (1/e),
  linear between row centres; None when it never does (the electrolyte reaches the collector);
* the decay length λ = √(D0 ε_wall^α c0 / S0) in a printed line (in a deep uniform slab the penetration depth equals λ)
  and λ0 = √(D0 c0 / S0), the same in free electrolyte.

A planar slab with a uniform sink (every pixel a printed line) has the closed form c / c0 = cosh(z / λ) / cosh(L / λ)
(z from the collector, L its thickness), its utilisation (λ / L) tanh(L / λ) and its penetration depth
L − λ arcosh(cosh(L / λ) · DEPTH_FRACTION) — `slab_exact`, the solver's check.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np

from ..assumptions import Assumption, register
from . import fv
from .diffusion import CHANNEL, EMPTY, N_LINES, OUTSIDE, WALL, flow_lines, top_faces

#: the penetration depth is where the electrolyte's concentration falls to this share of c0: 1/e, so that the depth of
#: a deep uniform slab is its decay length λ (a definition of the report, not a property of the electrode)
DEPTH_FRACTION = math.exp(-1.0)
#: the C-rate the mode opens at, when the page's list has it: 1C, the rate the C-rate is defined by
DEFAULT_C_RATE = 1.0
#: what the mode answers, in one line (the page shows it beside the choice)
ANSWERS = "How deep the electrolyte reaches at this C-rate"
SECONDS_PER_HOUR = 3600.0

register(Assumption(
    "DEPTH_FRACTION", __name__, lambda: DEPTH_FRACTION, "× c0",
    "the Echem tab's penetration depth: where the mean concentration of the electrolyte in a row falls to this share "
    "of the separator side's",
    "a definition (1/e): in a deep uniform slab with a first-order sink the depth is then the decay length "
    "√(D c0 / S0)", "", "inner"))
register(Assumption(
    "DEFAULT_C_RATE", __name__, lambda: DEFAULT_C_RATE, "C",
    "the C-rate the Echem tab's penetration mode opens at (the page's list of C-rates decides what can be picked)",
    "ours: 1C, the rate the C-rate is defined by [ASSUMED]", "", "inner"))


# --------------------------------------------------------------------------- #
# the parameters (each from the page's own values; nothing new)
# --------------------------------------------------------------------------- #
def params(*, eps_wall: float, alpha: float, d0: float, c0: float, cmax: Optional[float] = None,
           f_am: Optional[float] = None) -> dict:
    """The mode's parameters: ε_wall and α as the diffusion map uses them, D0 (m² s⁻¹) and c0 (mol m⁻³) of the
    electrolyte, c_max (mol m⁻³) and f_AM (the active share of the solid) as the battery check uses them
    (`battery.model`: Prada2013 in PyBaMM).  {"eps_wall", "alpha", "d0", "c0", "cmax", "f_am"}."""
    from ..battery import model as BM
    p = {"eps_wall": float(eps_wall), "alpha": float(alpha), "d0": float(d0), "c0": float(c0),
         "cmax": float(BM.CMAX if cmax is None else cmax), "f_am": float(BM.F_AM if f_am is None else f_am)}
    for k in ("d0", "c0", "cmax", "f_am"):
        if not p[k] > 0:
            raise ValueError(f"the penetration mode needs {k} > 0 (got {p[k]})")
    if not 0.0 <= p["eps_wall"] < 1.0:
        raise ValueError(f"the wall porosity must be in [0, 1) (got {p['eps_wall']})")
    return p


def params_from_page(eps_wall: float, alpha: float, battery_values: dict) -> dict:
    """The parameters as the Echem page holds them: ε_wall from its *Wall porosity* field, α from the diffusion map,
    D0 and c0 from the battery check's parameter table (`battery.params`: "Electrolyte D0 for H*", "Electrolyte
    concentration"), c_max and f_AM from the battery model."""
    return params(eps_wall=eps_wall, alpha=alpha, d0=float(battery_values["d0_panel"]),
                  c0=float(battery_values["c_e0"]))


def sink_rate(c_rate: float, p: dict) -> float:
    """S0 (mol m⁻³ s⁻¹): what a printed line takes per unit of its volume at `c_rate` with the electrolyte at c0."""
    return float(c_rate) * p["cmax"] * p["f_am"] * (1.0 - p["eps_wall"]) / SECONDS_PER_HOUR


def decay_lengths_um(c_rate: float, p: dict) -> tuple[float, float]:
    """(λ in a printed line, λ0 in free electrolyte) µm: √(D c0 / S0)."""
    s0 = sink_rate(c_rate, p)
    lam0 = math.sqrt(p["d0"] * p["c0"] / s0) * 1e6 if s0 > 0 else float("inf")
    return lam0 * math.sqrt(p["eps_wall"] ** p["alpha"]), lam0


# --------------------------------------------------------------------------- #
# the domain (one place)
# --------------------------------------------------------------------------- #
def domain(cut: dict) -> tuple[np.ndarray, np.ndarray]:
    """(phase [z, u], top [z, u] bool): the electrode's pixels and the cells whose upper face is held at c0 — the
    cut's own phase image (the cell of `diffusion.electrode_domain`: it ends at the part's top, every unprinted pixel
    below is electrolyte, the pixels beyond the outermost material are outside the cell) and the cell's top row (the
    separator, flat, `diffusion.top_faces`).  A short column beside a tall one takes ions through its sides as well as
    its top.  Every solve of this mode takes its domain here."""
    phase = np.asarray(cut["phase"])
    return phase, top_faces(phase)


# --------------------------------------------------------------------------- #
# the closed form of a slab
# --------------------------------------------------------------------------- #
def slab_exact(L_um: float, lam_um: float, z_um: Optional[np.ndarray] = None,
               fraction: float = DEPTH_FRACTION) -> dict:
    """A uniform slab of thickness L with a first-order sink of decay length λ, c = c0 on its top face and no flux
    through its bottom: {"c" (c / c0 at `z_um`, from the bottom), "util" (λ / L) tanh(L / λ), "depth_um" (where
    c / c0 = `fraction`, below the top face; None when the bottom stays above it)}."""
    phi = float(L_um) / float(lam_um)
    out: dict = {"util": math.tanh(phi) / phi if phi > 0 else 1.0}
    if z_um is not None:
        z = np.asarray(z_um, dtype=float)
        # cosh(z/λ) / cosh(L/λ), written to stay finite for thick slabs
        out["c"] = np.exp((z - L_um) / lam_um) * (1.0 + np.exp(-2.0 * z / lam_um)) / (1.0 + math.exp(-2.0 * phi))
    target = math.cosh(phi) * float(fraction) if phi < 700 else float("inf")
    out["depth_um"] = (float(L_um) - float(lam_um) * math.acosh(target)) if target >= 1.0 else None
    return out


# --------------------------------------------------------------------------- #
# the solve on a cut
# --------------------------------------------------------------------------- #
def _depth(depth_rows: np.ndarray, c_rows: np.ndarray, fraction: float) -> Optional[float]:
    """The first depth where the profile (1 at depth 0, then the rows from the top down) falls to `fraction`."""
    d = np.concatenate([[0.0], depth_rows])
    c = np.concatenate([[1.0], c_rows])
    below = np.flatnonzero(c <= fraction)
    if below.size == 0:
        return None
    i = int(below[0])
    if i == 0:
        return 0.0
    c0, c1, d0, d1 = c[i - 1], c[i], d[i - 1], d[i]
    return float(d0 + (c0 - fraction) / (c0 - c1) * (d1 - d0)) if c0 != c1 else float(d1)


def solve_phase(phase: np.ndarray, du_um: float, dz_um: float, *, c_rate: float, p: dict,
                top: Optional[np.ndarray] = None) -> dict:
    """The penetration mode on a phase image (row 0 = the collector).  See the module docstring.  Keys: "c" (c / c0,
    NaN outside or with no supply and no sink), "ju", "jz" (flux density, D0 = 1, c0 = 1, per µm), "j_mean",
    "jmag_rel", "z_um" (row centres), "util_z", "c_z", "util", "depth_um", "reaches_collector", "lambda_um",
    "lambda0_um", "S0", "kappa_um2", "flux", "sink", "mismatch", "method", "n_wall", "seconds"."""
    t0 = time.perf_counter()
    if not float(c_rate) > 0:
        raise ValueError(f"the C-rate must be > 0 (got {c_rate})")
    phase = np.asarray(phase)
    if top is None:
        top = top_faces(phase)
    d_wall = p["eps_wall"] ** p["alpha"]
    s0 = sink_rate(c_rate, p)
    kappa = s0 / (p["d0"] * p["c0"]) * 1e-12                     # 1 / µm² (the pixels are in µm)
    wall = phase == WALL
    chan = phase == CHANNEL
    D = np.where(chan, 1.0, np.where(wall, d_wall, 0.0))
    K = np.where(wall, kappa, 0.0)
    sol = fv.solve_sink(D, K, (float(dz_um), float(du_um)), top=top)
    c = sol.c
    fin = np.isfinite(c)
    nz = phase.shape[0]
    z_um = (np.arange(nz) + 0.5) * float(dz_um)
    H = nz * float(dz_um)
    n_wall_row = wall.sum(axis=1)
    cw = np.where(wall & fin, c, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        util_z = np.where(n_wall_row > 0, cw.sum(axis=1) / np.maximum(n_wall_row, 1), np.nan)
        w = np.where(chan & fin, 1.0, np.where(wall & fin, p["eps_wall"], 0.0))
        wsum = w.sum(axis=1)
        c_z = np.where(wsum > 0, (w * np.where(fin, c, 0.0)).sum(axis=1) / np.maximum(wsum, 1e-300), np.nan)
    n_wall = int(wall.sum())
    util = float(cw.sum() / n_wall) if n_wall else float("nan")
    ok = np.isfinite(c_z)
    depth = _depth((H - z_um)[ok][::-1], c_z[ok][::-1], DEPTH_FRACTION)
    inside_cols = np.any((phase == CHANNEL) | (phase == WALL), axis=0)
    W = float(inside_cols.sum()) * float(du_um)
    j_mean = sol.flux_in / W if W > 0 else 0.0
    ju, jz = sol.j[1], sol.j[0]
    jmag = np.hypot(ju, jz)
    jrel = jmag / j_mean if j_mean > 0 else np.zeros_like(jmag)
    lam, lam0 = decay_lengths_um(c_rate, p)
    return {"c": c, "ju": ju, "jz": jz, "j_mean": j_mean, "jmag_rel": jrel, "z_um": z_um, "util_z": util_z,
            "c_z": c_z, "util": util, "depth_um": depth, "reaches_collector": depth is None, "lambda_um": lam,
            "lambda0_um": lam0, "S0": s0, "kappa_um2": kappa, "flux": sol.flux_in, "sink": sol.sink,
            "mismatch": sol.mismatch, "method": sol.method, "n_wall": n_wall, "unsupplied": sol.unsupplied,
            "out_of_reach": wall & fin & (c < DEPTH_FRACTION), "seconds": time.perf_counter() - t0}


def penetration_map(cut: dict, *, c_rate: float, p: dict, n_lines: int = N_LINES) -> dict:
    """The penetration mode on a diffusion map's cut (`diffusion.rasterize` or `diffusion.diffusion_map`: its phase
    image and pixel sizes) — everything the tab draws, plain data.  "dead" marks the printed material out of reach
    (c / c0 below `DEPTH_FRACTION`), striped on the map."""
    t0 = time.perf_counter()
    phase, top = domain(cut)
    du, dz = float(cut["du_um"]), float(cut["dz_um"])
    res = solve_phase(phase, du, dz, c_rate=c_rate, p=p, top=top)
    res["outside"] = phase == OUTSIDE
    lines = flow_lines(res, du, dz, n_lines=n_lines, stop=DEPTH_FRACTION)
    if "u_left_um" in cut:
        u_left = float(cut["u_left_um"])
    else:
        u_left = float(np.asarray(cut["u_um"])[0] - 0.5 * du)
    lines = [np.column_stack([ln[:, 0] + u_left, ln[:, 1]]) for ln in lines]
    out = {k: cut[k] for k in ("du_um", "dz_um", "axis", "pos_mm", "frac", "coarse", "rows_per_px", "width_um",
                               "height_um", "n_layers") if k in cut}
    out.update(res)
    out.update(mode="penetration", phase=phase, dead=res["out_of_reach"], lines=lines, u_left_um=u_left,
               c_rate=float(c_rate), params=dict(p), height_um=phase.shape[0] * dz,
               seconds=time.perf_counter() - t0)
    return out
