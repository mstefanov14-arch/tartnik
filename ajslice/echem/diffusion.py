"""
ajslice.echem.diffusion — the diffusion map of a design: a vertical cut, steady-state diffusion from the separator side
to the current collector, flow lines and dead-end pores (v1.3; numpy + scipy + shapely only; ours).

    layers = design_layers(design, profile)                 once per design (the slow part on tall STL designs)
    res = diffusion_map(design, profile, axis="x", frac=0.5, layers=layers)

**The cut.**  The design's layer sections (`electrode._sections`: `plan.design[k]` for shapes and lattices, the slice
sections for STL designs, an optimizer stack's sections; copy passes stacked as layers) are cut by a vertical plane:
`axis="x"` is the plane y = const (x across the map), `axis="y"` the plane x = const.  `frac` places it across the
footprint (0 = one edge, 1 = the other).  Each pixel is classed at its centre:

* **channel** — inside the footprint, not printed: electrolyte, D = D0;
* **printed wall** — inside a layer's section: the electrolyte in the pores of the printed line, D = D0 · ε_wall^α
  (ε_wall 0.27 from the FIB-SEM of the wavy wall, α = 1.5 Bruggeman — the constants of `hsa` and `battery`);
* **empty** — outside the footprint (convex hull of every section, or the lattice's own footprint): not part of the
  electrode, no transport (the sides of the cut carry no flux).

Pixels are 2–5 µm across the cut (wider parts get coarser pixels up to 5 µm; past 1,600 pixels the pixel grows and
`coarse` says so).  Up to `MAX_ROWS` rows the rows are the printed layers; taller designs group layers (a pixel is a
wall when at least half its layers print there).

**The cell (1.9).**  `electrode_domain` builds the solved domain of a cut.  It ends at the last printed layer: there
is no domain above the part's top, and the separator is flat there (c = 1 on the top row).  Below it every pixel that
is not printed is electrolyte — the gaps between bodies, the channels between separate pillars, the space above a
lower feature — and the electrolyte moves down and sideways through all of it.  For a sliced model (an STL or an
optimizer design) the cell runs across the cut from the outermost printed material on the left to the outermost on
the right, over all its heights; the pixels beyond are **outside the cell**: drawn hatched, left out of the porosity
and of the solve, and the cell's outer edges carry no flux.  A design generated on its footprint (a lattice, a pillar
grid, a wavy wall, a pad, a shape, an infill) keeps its footprint as the cell, as before.

**The solve.**  `fv.solve`: c = 1 at the top (separator side), c = 0 at the bottom (current collector), harmonic-mean
face conductances.  Reported for the cut (TauFactor's definitions):

* ε — the electrolyte's share of the cell: channels + ε_wall × walls (the tier porosity of `hsa`);
* D_eff / D0 — total flux × thickness / (the cell's width × D0 × Δc);
* τ = ε D0 / D_eff (tortuosity factor);
* the same three for the channels alone (walls closed), the number TauFactor's table gives for a unit cell.

A 2D cut lets the electrolyte move only in its plane: a strut crossing the plane blocks it there although it can go
around in 3D.  The 3D unit cell (`unitcell`) is the through-thickness value of a lattice.

**Flow lines** start at the top, spaced so each carries the same share of the flux (dense lines = high flux), and
follow the flux to the bottom; they never leave the cell.  **Dead-end pores**: channel pixels whose flux is below 1 %
of the mean flux through the electrode (total flux / width), or that no path connects to either face.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np

from . import fv

CHANNEL, WALL, EMPTY = 0, 1, 2
#: 1.9: beyond the outermost printed material on the cut — outside the cell, not solved (`electrode_domain`)
OUTSIDE = 3
PHASE_NAMES = {CHANNEL: "channel", WALL: "printed wall", EMPTY: "empty", OUTSIDE: "outside the cell"}
RES_UM = (2.0, 5.0)
MAX_COLS = 1600
MAX_ROWS = 240
DEAD_FRACTION = 0.01
N_LINES = 24
#: a flow line ends where |J| falls below this share of the mean flux (the value the lines always used)
LINE_STOP = 1e-3


# --------------------------------------------------------------------------- #
# the design as layers
# --------------------------------------------------------------------------- #
def design_layers(design: Any, profile: Any) -> dict:
    """{"geoms": [section per printed layer, bottom first (None = nothing printed)], "z_um": layer edges (n + 1),
    "footprint": shapely geometry, "source": where the sections came from, "passes": copy passes stacked,
    "seconds"} — copy passes (wavy walls, pads) are stacked as layers, as the printer builds them."""
    import shapely
    from shapely.geometry import MultiPoint
    from ..electrode import _sections
    t0 = time.perf_counter()
    secs, src, fp, passes = _sections(design, profile)
    passes = max(1, int(passes or 1))
    geoms0 = [g if (g is not None and not g.is_empty) else None for _, _, g in secs]
    dz0 = [float(dz) * 1000.0 for _, dz, _ in secs]
    geoms = geoms0 * passes
    dzs = dz0 * passes
    z = np.concatenate([[0.0], np.cumsum(dzs)]) if dzs else np.zeros(1)
    if fp is None or getattr(fp, "is_empty", True):
        pts = [shapely.get_coordinates(g) for g in geoms0 if g is not None]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        fp = MultiPoint(pts).convex_hull if len(pts) >= 3 else None
    # 1.9: the last printed layer and whether the cell is the part's own extent (`electrode_domain`)
    printed = [k for k, g in enumerate(geoms) if g is not None]
    return {"geoms": geoms, "z_um": z, "footprint": fp, "source": src, "passes": passes,
            "free_form": free_form(design), "top_k": printed[-1] if printed else -1,
            "seconds": time.perf_counter() - t0}


def free_form(design: Any) -> bool:
    """True for a part whose cell is its own extent on the cut: a sliced model (an STL plan) or an optimizer design
    that is not a lattice infill.  False for a design generated on its footprint (lattice, infill, pillar grid, wavy
    wall, pad, shape): its cell is the footprint."""
    from .design import kind_of
    obj = design
    if hasattr(obj, "stack") and hasattr(obj, "ops"):                 # an optimizer candidate
        obj = obj.result.plan if getattr(obj, "result", None) is not None else obj.stack
    if hasattr(obj, "plan") and hasattr(obj, "summary") and not hasattr(obj, "sections"):     # a SliceResult
        obj = obj.plan
    meta = getattr(obj, "meta", None)
    if isinstance(meta, dict) and meta.get("infill"):
        return False
    if hasattr(obj, "sections") and hasattr(obj, "z_mm"):             # an optimizer stack
        return True
    return kind_of(obj) == "stl"


def _span(fp, axis: str) -> tuple[float, float, float, float]:
    """(u_min, u_max, v_min, v_max) mm: u along the cut, v across it."""
    x0, y0, x1, y1 = fp.bounds
    return (x0, x1, y0, y1) if axis == "x" else (y0, y1, x0, x1)


def cut_position(layers: dict, axis: str, frac: float) -> float:
    """The cut's coordinate (mm) across the footprint at `frac` (0–1)."""
    _, _, v0, v1 = _span(layers["footprint"], axis)
    return v0 + min(1.0, max(0.0, float(frac))) * (v1 - v0)


def rasterize(layers: dict, axis: str = "x", frac: float = 0.5, *, res_um: Optional[float] = None,
              max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS) -> dict:
    """The cut as phases: {"phase" uint8 [z, u] (row 0 = the collector), "u_um" pixel centres, "du_um", "dz_um",
    "rows_per_px" (layers per row), "pos_mm", "axis", "coarse", "width_um", "height_um", "wall_share",
    "channel_share"}."""
    import shapely
    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' or 'y' (got {axis!r})")
    fp = layers["footprint"]
    if fp is None or fp.is_empty:
        raise ValueError("the design has no footprint (nothing is printed)")
    u0, u1, _, _ = _span(fp, axis)
    pos = cut_position(layers, axis, frac)
    width_um = (u1 - u0) * 1000.0
    res = float(res_um) if res_um else max(RES_UM[0], min(RES_UM[1], width_um / 400.0))
    coarse = False
    if width_um / res > max_cols:
        res = width_um / max_cols
        coarse = res > RES_UM[1] + 1e-9
    nu = max(2, int(round(width_um / res)))
    if width_um / nu < RES_UM[0] - 1e-9 and nu > 2:            # whole pixels across, kept within 2–5 µm
        nu = max(2, int(math.floor(width_um / RES_UM[0])))
    elif width_um / nu > max(res, RES_UM[1]) + 1e-9:
        nu = int(math.ceil(width_um / max(res, RES_UM[1])))
    du = width_um / nu
    uc = u0 * 1000.0 + (np.arange(nu) + 0.5) * du                 # µm
    um = uc / 1000.0
    xs, ys = (um, np.full(nu, pos)) if axis == "x" else (np.full(nu, pos), um)
    shapely.prepare(fp)
    inside = shapely.contains_xy(fp, xs, ys)
    geoms = layers["geoms"]
    z = np.asarray(layers["z_um"], dtype=float)
    n = len(geoms)
    if n == 0:
        raise ValueError("the design has no layers")
    rows = _line_rows(geoms, xs, ys, u0, u1, pos, axis)
    group = max(1, int(math.ceil(n / max_rows)))
    nz = int(math.ceil(n / group))
    wall = _group_rows(rows, group, nz)
    height_um = float(z[-1] - z[0])
    dz = height_um / nz if nz else 1.0
    phase = np.where(inside[None, :], np.where(wall, WALL, CHANNEL), EMPTY).astype(np.uint8)
    n_in = int(inside.sum()) * nz
    return {"phase": phase, "u_um": uc, "du_um": du, "dz_um": dz, "rows_per_px": group, "pos_mm": pos, "axis": axis,
            "frac": float(frac), "coarse": coarse, "width_um": float(inside.sum() * du), "span_um": width_um,
            "height_um": height_um, "wall_share": float((phase == WALL).sum()) / max(1, n_in),
            "channel_share": float((phase == CHANNEL).sum()) / max(1, n_in), "n_layers": n}


def _line_rows(geoms: list, xs: np.ndarray, ys: np.ndarray, u0: float, u1: float, pos: float, axis: str) -> np.ndarray:
    """bool [layer, pixel]: which pixel centres of the cut line each layer's geometry covers."""
    import shapely
    nu = len(xs)
    memo: dict = {}
    rows = np.zeros((len(geoms), nu), dtype=bool)
    for k, g in enumerate(geoms):
        if g is None:
            continue
        key = id(g)
        if key not in memo:
            # only the parts the cut line can hit (a lattice layer is thousands of drops)
            band = shapely.box(*((u0, pos - 1e-9, u1, pos + 1e-9) if axis == "x" else (pos - 1e-9, u0, pos + 1e-9,
                                                                                        u1)))
            parts = shapely.get_parts(g)
            if len(parts) > 8:
                hit = shapely.intersects(parts, band)
                parts = parts[hit]
            if len(parts) == 0:
                memo[key] = np.zeros(nu, dtype=bool)
            else:
                sub = shapely.union_all(parts) if len(parts) > 1 else parts[0]
                shapely.prepare(sub)
                memo[key] = shapely.contains_xy(sub, xs, ys)
        rows[k] = memo[key]
    return rows


def _group_rows(rows: np.ndarray, group: int, nz: int) -> np.ndarray:
    """Layers grouped into `nz` rows of `group` layers: a pixel is set when at least half its layers set it."""
    if group <= 1:
        return rows
    n, nu = rows.shape
    pad = nz * group - n
    r2 = np.vstack([rows, np.repeat(rows[-1:], pad, axis=0)]) if pad else rows
    return r2.reshape(nz, group, nu).mean(axis=1) >= 0.5


# --------------------------------------------------------------------------- #
# 1.9: the solved domain — it ends at the part
# --------------------------------------------------------------------------- #
def electrode_domain(layers: dict, axis: str = "x", frac: float = 0.5, *, res_um: Optional[float] = None,
                     max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS) -> dict:
    """The solved domain of a cut, the cell (see the module docstring): `rasterize` of the layers up to the last printed
    one; for a free-form part (`layers["free_form"]`) the pixel columns beyond the outermost printed material on
    either side are OUTSIDE.  Every solve of a cut (both modes) uses this domain.  Returns `rasterize`'s keys (shares
    and width over the cell) and "n_outside" (pixels outside the cell), "outside_share" (share of the cut's width in
    the footprint that is outside the cell), "cell_um" ((left, right) µm of the cell), "n_layers_design" (layers
    before the trim), "trimmed_layers", "domain" ("part" or "footprint").  The separator side (c = 1) is the top row
    (`top_faces`); the cell's other outer faces carry no flux, the collector's (c = 0) aside."""
    n_all = len(layers["geoms"])
    top_k = layers.get("top_k")
    if top_k is None:
        printed = [k for k, g in enumerate(layers["geoms"]) if g is not None]
        top_k = printed[-1] if printed else -1
    if top_k < 0:
        raise ValueError("the design has no layers")
    lay = layers
    if top_k < n_all - 1:                                        # trim the layers above the last printed one
        lay = dict(layers)
        lay["geoms"] = list(layers["geoms"][:top_k + 1])
        lay["z_um"] = np.asarray(layers["z_um"], dtype=float)[:top_k + 2]
    cut = rasterize(lay, axis, frac, res_um=res_um, max_rows=max_rows, max_cols=max_cols)
    phase = cut["phase"]
    du = float(cut["du_um"])
    inside = np.any(phase != EMPTY, axis=0)
    cols = np.flatnonzero(inside)
    lo, hi = (int(cols[0]), int(cols[-1])) if cols.size else (0, -1)
    domain = "footprint"
    if layers.get("free_form"):
        printed_cols = np.flatnonzero(np.any(phase == WALL, axis=0))
        if printed_cols.size == 0:
            raise ValueError("this cut misses the part: move the cut")
        lo, hi = int(printed_cols[0]), int(printed_cols[-1])
        out = inside.copy()
        out[lo:hi + 1] = False
        if out.any():
            phase = phase.copy()
            phase[:, out] = OUTSIDE
        domain = "part"
    nz = phase.shape[0]
    dom = (phase == CHANNEL) | (phase == WALL)
    n_dom = int(dom.sum())
    n_out = int((phase == OUTSIDE).sum())
    u_left = float(cut["u_um"][0]) - 0.5 * du
    cut.update(phase=phase, n_outside=n_out, outside_share=float(n_out) / max(1, int(inside.sum()) * nz),
               cell_um=(u_left + lo * du, u_left + (hi + 1) * du),
               wall_share=float((phase == WALL).sum()) / max(1, n_dom),
               channel_share=float((phase == CHANNEL).sum()) / max(1, n_dom),
               width_um=float(np.any(dom, axis=0).sum() * du),
               n_layers_design=n_all, trimmed_layers=n_all - len(lay["geoms"]), domain=domain)
    return cut


def top_faces(phase: np.ndarray) -> np.ndarray:
    """bool [z, u]: the cells whose upper face is the separator side (c = 1) — the cell's top row (the domain ends at
    the last printed layer; the separator is flat there)."""
    phase = np.asarray(phase)
    out = np.zeros(phase.shape, dtype=bool)
    out[-1] = (phase[-1] == CHANNEL) | (phase[-1] == WALL)
    return out


# --------------------------------------------------------------------------- #
# the solve on a cut
# --------------------------------------------------------------------------- #
def solve_cut(phase: np.ndarray, du_um: float, dz_um: float, *, d_wall: float, eps_wall: float,
              channels_only: bool = True, dead_fraction: float = DEAD_FRACTION) -> dict:
    """Steady diffusion on a phase image (see the module docstring).  Returns {"c" [z, u] (NaN outside / isolated),
    "ju", "jz" (flux density at the pixel centres, D0 = 1, per µm), "jmag_rel" (|J| / mean flux), "dead" (bool),
    "eps", "eps_channel", "deff_ratio", "tau", "channels" {"eps", "deff_ratio", "tau"}, "j_mean", "mismatch",
    "seconds", "method", "outside" (bool: OUTSIDE pixels)}.  OUTSIDE pixels (1.9) are left out of the solve, the
    porosity and the width."""
    t0 = time.perf_counter()
    phase = np.asarray(phase)
    D = np.where(phase == CHANNEL, 1.0, np.where(phase == WALL, float(d_wall), 0.0))
    sol = fv.solve(D, (float(dz_um), float(du_um)))
    dom = (phase == CHANNEL) | (phase == WALL)
    inside_cols = np.any(dom, axis=0)
    W = float(inside_cols.sum()) * float(du_um)
    H = phase.shape[0] * float(dz_um)
    n_in = int(dom.sum())
    n_ch = int((phase == CHANNEL).sum())
    n_w = int((phase == WALL).sum())
    eps_ch = n_ch / n_in if n_in else 0.0
    eps = (n_ch + float(eps_wall) * n_w) / n_in if n_in else 0.0
    j_mean = sol.flux / W if W > 0 else 0.0
    deff = j_mean * H                                             # Δc = 1, D0 = 1
    ju, jz = sol.j[1], sol.j[0]
    jmag = np.hypot(ju, jz)
    jrel = jmag / j_mean if j_mean > 0 else np.zeros_like(jmag)
    dead = (phase == CHANNEL) & (sol.isolated | (np.isfinite(sol.c) & (jrel < float(dead_fraction))))
    if j_mean <= 0:
        dead = phase == CHANNEL
    out = {"c": sol.c, "ju": ju, "jz": jz, "jmag_rel": jrel, "dead": dead, "isolated": sol.isolated,
           "eps": eps, "eps_channel": eps_ch, "deff_ratio": deff, "tau": (eps / deff) if deff > 0 else float("inf"),
           "j_mean": j_mean, "flux": sol.flux, "mismatch": sol.mismatch, "method": sol.method,
           "dead_share": float(dead.sum()) / max(1, n_ch), "d_wall": float(d_wall), "eps_wall": float(eps_wall),
           "outside": phase == OUTSIDE}
    if channels_only:
        if n_w and d_wall > 0:
            s2 = fv.solve(np.where(phase == CHANNEL, 1.0, 0.0), (float(dz_um), float(du_um)))
            d2 = s2.flux / W * H if W > 0 else 0.0
        else:
            d2 = deff
        out["channels"] = {"eps": eps_ch, "deff_ratio": d2, "tau": (eps_ch / d2) if d2 > 0 else float("inf")}
    out["seconds"] = time.perf_counter() - t0
    return out


def flow_lines(sol: dict, du_um: float, dz_um: float, *, n_lines: int = N_LINES, max_pts: int = 400,
               stop: float = LINE_STOP) -> list:
    """Flow lines [array (m, 2) of (u µm from the cut's left edge, z µm)], from the top to where they end (the bottom,
    or where the flux fades below `stop` × the mean flux), seeded so each carries 1 / n_lines of the flux through the
    top.  1.9 (E3m): `stop` is a keyword (the penetration mode ends its lines where the material has taken the flux);
    its default is the fixed value it had."""
    from scipy.ndimage import map_coordinates
    c, ju, jz = sol["c"], sol["ju"], sol["jz"]
    nz, nu = c.shape
    jm = float(sol.get("j_mean") or 0.0)
    if jm <= 0 or n_lines < 1:
        return []
    out_cell = sol.get("outside")
    if out_cell is not None and not np.any(out_cell):
        out_cell = None
    top = np.nan_to_num(-jz[-1], nan=0.0).clip(min=0.0)            # downward flux at the top row
    if top.sum() <= 0:
        return []
    cum = np.concatenate([[0.0], np.cumsum(top)])
    cum /= cum[-1]
    targets = (np.arange(n_lines) + 0.5) / n_lines
    j = np.searchsorted(cum, targets, side="right") - 1
    j = np.clip(j, 0, nu - 1)
    within = (targets - cum[j]) / np.maximum(cum[j + 1] - cum[j], 1e-12)
    u = (j + within) * du_um
    z = np.full(n_lines, (nz - 0.5) * dz_um)
    ju0 = np.nan_to_num(ju, nan=0.0) / jm
    jz0 = np.nan_to_num(jz, nan=0.0) / jm
    step = 0.5 * min(du_um, dz_um)
    H, W = nz * dz_um, nu * du_um
    max_steps = int(min(20000, 6 * (H + W) / step))
    alive = np.ones(n_lines, dtype=bool)
    paths = [[(u[i], z[i])] for i in range(n_lines)]

    def field(uu, zz):
        coords = np.vstack([zz / dz_um - 0.5, uu / du_um - 0.5])
        a = map_coordinates(ju0, coords, order=1, mode="nearest")
        b = map_coordinates(jz0, coords, order=1, mode="nearest")
        return a, b

    for _ in range(max_steps):
        if not alive.any():
            break
        ia = np.flatnonzero(alive)
        a, b = field(u[ia], z[ia])
        m = np.hypot(a, b)
        ok = m > stop
        a, b, m = a / np.maximum(m, 1e-12), b / np.maximum(m, 1e-12), m
        # midpoint (RK2)
        um_, zm_ = u[ia] + 0.5 * step * a, z[ia] + 0.5 * step * b
        a2, b2 = field(um_, zm_)
        m2 = np.hypot(a2, b2)
        a2, b2 = a2 / np.maximum(m2, 1e-12), b2 / np.maximum(m2, 1e-12)
        un, zn = u[ia] + step * a2, z[ia] + step * b2
        ok &= (m2 > stop) & (un >= 0) & (un <= W)
        if out_cell is not None:                                   # 1.9: a line never leaves the cell
            iz = np.clip((zn / dz_um).astype(int), 0, nz - 1)
            iu = np.clip((un / du_um).astype(int), 0, nu - 1)
            ok &= ~out_cell[iz, iu]
        for q, i in enumerate(ia):
            if ok[q]:
                u[i], z[i] = un[q], max(0.0, zn[q])
                paths[i].append((u[i], z[i]))
            if not ok[q] or z[i] <= 0.0:
                alive[i] = False
    out = []
    for p in paths:
        a = np.asarray(p, dtype=float)
        if len(a) < 2:
            continue
        if len(a) > max_pts:
            a = a[np.unique(np.linspace(0, len(a) - 1, max_pts).round().astype(int))]
        out.append(a)
    return out


def diffusion_map(design: Any, profile: Any, *, axis: str = "x", frac: float = 0.5, eps_wall: Optional[float] = None,
                  alpha: Optional[float] = None, res_um: Optional[float] = None, layers: Optional[dict] = None,
                  n_lines: int = N_LINES) -> dict:
    """The diffusion map of `design` (a BuildPlan, a SliceResult or an optimizer stack) on one cut — everything the
    tab draws, plain data (picklable).  See the module docstring."""
    from .. import hsa
    t0 = time.perf_counter()
    eps_wall = hsa.EPS_WALL_DEFAULT if eps_wall is None else float(eps_wall)
    alpha = hsa.ALPHA_DEFAULT if alpha is None else float(alpha)
    if layers is None:
        layers = design_layers(design, profile)
    cut = electrode_domain(layers, axis, frac, res_um=res_um)          # 1.9: the cell (ends at the part's top)
    t_cut = time.perf_counter() - t0
    d_wall = eps_wall ** alpha
    sol = solve_cut(cut["phase"], cut["du_um"], cut["dz_um"], d_wall=d_wall, eps_wall=eps_wall)
    lines = flow_lines(sol, cut["du_um"], cut["dz_um"], n_lines=n_lines)
    u_left = float(cut["u_um"][0] - 0.5 * cut["du_um"])
    lines = [np.column_stack([ln[:, 0] + u_left, ln[:, 1]]) for ln in lines]
    out = dict(cut)
    out.update({k: v for k, v in sol.items()})
    out.update(lines=lines, u_left_um=u_left, alpha=alpha, source=layers.get("source", ""),
               seconds=time.perf_counter() - t0, seconds_cut=t_cut)
    return out
