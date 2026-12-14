"""
ajslice.optimize.infill — *Fill with lattice*: a solid skin plus an internal lattice at a chosen density (v1.2 module, item A2; design specification, §4; design notes, §8.3; v1.3 module, design specification).

process rule (primary focus): research-led lattices / infill. process rule ("if its not messing with the
print path, why is this command line only?") and 01:50 (B: the slicer's SUPPORT check may count the PRINTED discs of
real strut drops under a section — `slicer.support`, design rule; nothing else in the classifier changes): v1.3 makes the
infill print with 0 FAIL in its own slice and as its STL reopens, so the app can offer it.

The design is carried by the sections alone (an STL can carry nothing else); the slicer's own strut rule
(`slicer.classify` R1) turns every compact section into an Arc column. The method:

1. **Skin** = `skin_lines` printed lines' width on every layer, plus solid bottom and top layers (default [ASSUMED]: as
   many layers as one line width of height, at least 4). The cavity of layer k is its section offset inward by the skin
   AND the same on the `solid_bottom_layers` below and `solid_top_layers` above. Cavity under an inner ceiling (a step
   in the body) is filled, top down, at the allowed step (it would have nothing to close on).
2. **Posts and struts** (v1.3): a vertical post (a column of drops, one per layer) stands on every node position of the
   cell (node: the cell corners and centres; diamond: its eight sites), from the floor to the top. The struts run from
   node to node 8 % steeper than the active critical angle (whole layers per strut, `infill_step`) and meet a post from
   opposite sides at the same layer, so the slicer's column tracker never jumps: a strut's disc joins the post's
   section symmetrically, and a disc leaving it is more than one droplet away (beyond the tracker's reach) before it is
   a section of its own. A strut that would join a post from one side only is cut short of it. v1.6 (work-package): the slicer
   prints a merged section as ONE Arc of that section's own width (a drop size per layer), so while a strut is within
   `apart_mm` of the post it leaves, the post's section is one round disc holding the strut's printed disc (it prints
   as drawn and grows one strut step per layer); the strut, once apart, prints inside it. A strut ARRIVING at a post
   ends a gap short of it (merged, the post and the struts closing in print as one disc of their section's width, past
   its concave sides); their printed drops overlap. A strut drop in the skin takes its printed disc there, and the
   cavity's convex corners are rounded (`cavity_corner_mm`) so no disc closes a corner into a one-trace hole.
3. **The closing under the top** (v1.3; AJ printing has no bridges): the top skin rests on a LEAF FIELD — vertical
   leaves on a square grid close enough that their printed drops (stroke / 2 + ArcR − droplet / 2, `slicer.widen`'s footprint, which
   SUPPORT now counts below a section) cover the whole top within the allowed step. The posts reach it through a few
   levels of symmetric splits (each post into 4, or 2, children leaning at the strut angle, so the density ramps up
   under the top); the leaves widen in steps the drops below carry; along the walls, where no leaf fits, the skin's
   inside grows inward by less than one allowed step per layer (a chamfer). v1.6 (work-package; M1, D1: a drop prints one line,
   27.5 µm at 300, not ArcR + droplet / 2): leaves all alike cannot carry the top, so the leaves are an A/B checkerboard
   (`leaf_field`) — the B's stay one line, the A's widen one allowed step of printed radius per layer (the slicer gives
   their columns a drop size per layer) to a gap from the B's discs; what is left open is within the cover share. Along
   the walls the skin grows inward (clear of the enclosed B's) into what the field does not carry; pockets it cannot
   reach are left only below the slicer's noise size and shallower than 0.9 × 3 L, and reported.
4. **Density → cell width**: the table's a/d (`config/hsa_lookup.json`, R3 §8.3, ours) gives the first width; it is
   then solved on the PRINTED drops of posts and struts so the realised density — the true area share per layer of the
   lattice region, averaged (ours) — meets the asked one.
5. **Grading** (`grade`): (z share, density) steps; the cell width changes only between whole tiers, the graded map
   first passed through `clamp_self_supporting` (the forward pass of the overhang filter, RESEARCH §5). Where a tier's
   width changes, its lower struts start on the nearest node of the tier below (nothing starts in mid-air) [the graded
   lattice is not guaranteed to pass the slicer's checks: the offer gates decide].
6. **A strut piece with no support below is removed** (bottom to top, so nothing above it is left hanging).

The operator follows `contracts.Operator`: ``fill_with_lattice(stack, profile, *, intent=…, cancel=…, **opts) ->
(new_stack, OpReport)``; pure (the stack is never mutated), deterministic. Units: mm in geometry, µm / % in text.
"(ours)" = ajslice's own numbers.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box

from ..progress import poll
from .contracts import OpReport, SectionStack

log = logging.getLogger(__name__)

#: the operator's name (its OpReport.op and the stack's meta["ops"]) — not in contracts.OPERATOR_NAMES (read-only):
#: the parent adds it there with the candidates wiring
OP_NAME = "fill_with_lattice"
#: the cells Fill with lattice builds: node (the truss node = BCC geometry), diamond (truss), x (pillars + crossing
#: struts) — RESEARCH §6
INFILL_CELLS = ("node", "diamond", "x")
DEFAULT_CELL = "node"
DEFAULT_DENSITY = 0.15
DEFAULT_SKIN_LINES = 2
#: solid bottom / top layers: one line width of height, at least this many [ASSUMED]
MIN_SOLID_LAYERS = 4
#: the asked density must be in this range (a lattice of drops; the table covers 0.1–0.5) (ours)
DENSITY_LIMITS = (0.02, 0.7)
#: disc polygons: segments per quarter circle (the lattice module's design discs)
DISC_QUAD_SEGS = 8
#: the design disc's polygon radius is scaled so the polygon's width across flats equals the drop's diameter (a
#: polygon inscribed in the circle is narrower than the min trace by a hair and the slicer would widen it)
DISC_POLY_SCALE = 1.0 / math.cos(math.pi / (4 * DISC_QUAD_SEGS))
#: the realised-density solve: relative tolerance and iterations (ours)
SOLVE_RTOL = 0.005
SOLVE_MAX_IT = 12
#: tiny areas (mm²) treated as nothing
AREA_EPS = 1e-10
#: the candidate the optimizer offers (design specification; module brief A2)
CANDIDATE_CELL = "node"
CANDIDATE_DENSITY = 0.15


# --------------------------------------------------------------------------- #
# the self-supporting clamp (RESEARCH §5: the forward pass of the overhang filter)
# --------------------------------------------------------------------------- #
def clamp_self_supporting(rho, dz: float, step: float, *, dx: Optional[float] = None) -> np.ndarray:
    """A density map made self-supporting: bottom to top, each layer's density may not exceed the MAXIMUM density
    within a disc of radius `step` on the layer below it (Langelaar's overhang filter, forward pass only — pyMOTO's
    `OverhangFilter` logic, MIT; no code taken).

    rho: (n,) per-layer densities (a layer-uniform map) or (n, ny, nx) voxel densities; layer 0 is the bottom.
    dz: the map's layer spacing (mm) and step: the allowed lateral reach per map layer (mm) — dz / tan θc for a map of
    printed layers; the implied angle is atan(dz / step). dx: the voxel width (mm) of a 3D map (default: `step`).
    A layer-uniform map can only keep or lower its density going up (the disc below holds the layer's own value).
    Returns a new array (the input is not changed)."""
    if not (dz > 0 and step > 0):
        raise ValueError(f"dz and step must be > 0 mm (got dz={dz!r}, step={step!r})")
    r = np.array(rho, dtype=float, copy=True)
    if r.ndim == 1:
        for k in range(1, len(r)):
            r[k] = min(r[k], r[k - 1])
        return r
    if r.ndim != 3:
        raise ValueError(f"rho must be (n,) or (n, ny, nx) (got shape {r.shape})")
    from scipy.ndimage import maximum_filter
    h = float(dx) if dx else float(step)
    rad = step / h
    n = int(math.floor(rad + 1e-9))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    foot = (xx * xx + yy * yy) <= rad * rad + 1e-9
    for k in range(1, r.shape[0]):
        cap = maximum_filter(r[k - 1], footprint=foot, mode="constant", cval=0.0)
        r[k] = np.minimum(r[k], cap)
    return r


# --------------------------------------------------------------------------- #
# struts as drops
# --------------------------------------------------------------------------- #
#: a strut disc in a section is this much wider than the min trace: a disc exactly one min trace across is dropped by
#: the slicer's sub-trace filter (`slicer.slice._filter_subtrace`, float noise at the limit) (ours)
SECTION_DISC_MARGIN = 1.05


def printed_radius(profile, r_design):
    """v1.6 (work-package; M1, D1): the printed radius (mm) of a design disc of radius `r_design` (scalar or array) as the
    slicer prints it — one Arc whose radius the classifier picks from the disc's width on that layer
    (`slicer.classify.strut_arc_radius_mm`, per layer since work-package), the drop model's printed radius
    (`model.printed_arc_radius_for`): the disc's own radius from one line up, one line (stroke / 2) below it."""
    from ..model import printed_arc_radius_for
    from ..slicer.classify import strut_arc_radius_mm

    def one(x: float) -> float:
        return float(printed_arc_radius_for(profile, strut_arc_radius_mm(profile, 2.0 * float(x))))
    r = np.asarray(r_design, dtype=float)
    if not r.ndim:
        return one(float(r))
    if not len(r):
        return r.copy()
    u, inv = np.unique(np.round(r, 12), return_inverse=True)
    return np.array([one(float(x)) for x in u])[inv]


def strut_radii(profile, strut_drops: int = 1) -> tuple[float, float]:
    """(design disc radius, printed disc radius) mm of a strut `strut_drops` drops thick: ArcR = drops × droplet / 2
    (the lattice module's struts), at least SECTION_DISC_MARGIN × the min trace / 2 (a narrower disc would be dropped as
    sub-trace), and the radius that disc prints (`printed_radius`; v1.6 work-package: M1's drop model through D1's Arc radius
    — one line, 27.5 µm at preset 300, for a one-drop strut; was ArcR + droplet / 2, 30.75 µm)."""
    d = float(profile.droplet_mm)
    r = max(int(strut_drops) * d / 2.0, float(profile.min_trace_mm) / 2.0 * SECTION_DISC_MARGIN)
    return r, printed_radius(profile, r)


def _levels(cell: str) -> int:
    return {"node": 2, "diamond": 4, "x": 1}[cell]


def tier_graph(cell: str, a: float, x0: float, y0: float, nx: int, ny: int) -> tuple[list, list]:
    """One tier of `cell` on a square grid of width `a` from (x0, y0), nx × ny cells: (levels, struts). levels[l] =
    (N_l, 2) array of the points of strut level l (0 … L); struts = [(l, i, j)] from levels[l][i] up to
    levels[l + 1][j]. A pillar (x cell) is a strut from a point to the same point."""
    if cell == "node":
        ii, jj = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
        corners = np.c_[x0 + ii.ravel() * a, y0 + jj.ravel() * a]
        ci, cj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        centres = np.c_[x0 + (ci.ravel() + 0.5) * a, y0 + (cj.ravel() + 0.5) * a]
        idx = lambda i, j: i * (ny + 1) + j                      # noqa: E731
        struts = []
        for c, (i, j) in enumerate(zip(ci.ravel(), cj.ravel())):
            for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
                q = idx(i + di, j + dj)
                struts.append((0, q, c))
                struts.append((1, c, q))
        return [corners, centres, corners], struts
    if cell == "x":
        ii, jj = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
        corners = np.c_[x0 + ii.ravel() * a, y0 + jj.ravel() * a]
        idx = lambda i, j: i * (ny + 1) + j                      # noqa: E731
        struts = [(0, q, q) for q in range(len(corners))]        # the pillars
        for i in range(nx + 1):
            for j in range(ny + 1):
                for di, dj in ((1, 0), (0, 1)):
                    if i + di <= nx and j + dj <= ny:
                        p, q = idx(i, j), idx(i + di, j + dj)
                        struts += [(0, p, q), (0, q, p)]         # the X between neighbouring pillars
        return [corners, corners], struts
    if cell == "diamond":
        from ..lattice import diamond_sites
        atoms, bonds = diamond_sites(nx, ny, 1)
        levels, index = [], {}
        for j in range(5):
            pts = sorted((qx, qy) for (jj_, qx, qy) in atoms if jj_ == j)
            index[j] = {p: n for n, p in enumerate(pts)}
            levels.append(np.array([(x0 + qx * a / 4.0, y0 + qy * a / 4.0) for qx, qy in pts], dtype=float)
                          .reshape(-1, 2))
        struts = [(j, index[j][(qx, qy)], index[j1][(px, py)]) for (j, qx, qy), (j1, px, py) in bonds]
        return levels, struts
    raise ValueError(f"cell must be one of {', '.join(INFILL_CELLS)} (got {cell!r})")


def _level_layers(levels: list, struts: list, step: float) -> list:
    """Layers per strut level: the fewest that keep every strut of the level at ≤ `step` per layer (≥ 1)."""
    from ..lattice import _layers_for
    m = [1] * (len(levels) - 1)
    for l, i, j in struts:
        a_, b_ = levels[l][i], levels[l + 1][j]
        s = float(math.hypot(b_[0] - a_[0], b_[1] - a_[1]))
        m[l] = max(m[l], _layers_for(s, step))
    return m


def _tier_drops(levels: list, struts: list, k0: int, m: list, k_max: int, col0: int = 0) -> np.ndarray:
    """The drops of one tier: (N, 4) [k, x, y, column] — one node drop per used point and level (a column of its own),
    and each strut's drops on the layers strictly between its ends (one per layer on the straight line, one column per
    strut; the end nodes' own drops are the nodes — the lattice module's "plain" nodes). Columns are numbered from
    `col0`. Drops above `k_max` are left out."""
    K = [k0]
    for mm in m:
        K.append(K[-1] + mm)
    out = []
    used = [set() for _ in levels]
    by_level: dict = {}
    for l, i, j in struts:
        used[l].add(i)
        used[l + 1].add(j)
        by_level.setdefault(l, []).append((i, j))
    col = col0
    for l, pts in enumerate(levels):
        if K[l] > k_max or not used[l]:
            continue
        ids = np.fromiter(sorted(used[l]), dtype=int)
        out.append(np.c_[np.full(len(ids), K[l], dtype=float), pts[ids], col + np.arange(len(ids), dtype=float)])
        col += len(ids)
    for l in sorted(by_level):
        pairs = by_level[l]
        ka, kb = K[l], K[l + 1]
        if kb - ka < 2 or ka + 1 > k_max:
            continue
        P = np.array(pairs, dtype=int)
        A, B = levels[l][P[:, 0]], levels[l + 1][P[:, 1]]
        ks = np.arange(ka + 1, min(kb - 1, k_max) + 1)
        t = (ks - ka) / float(kb - ka)
        X = A[:, None, 0] + (B[:, None, 0] - A[:, None, 0]) * t[None, :]
        Y = A[:, None, 1] + (B[:, None, 1] - A[:, None, 1]) * t[None, :]
        Kk = np.broadcast_to(ks[None, :], X.shape)
        Cc = np.broadcast_to((col + np.arange(len(P)))[:, None], X.shape)
        col += len(P)
        out.append(np.c_[Kk.ravel().astype(float), X.ravel(), Y.ravel(), Cc.ravel().astype(float)])
    if not out:
        return np.zeros((0, 4))
    D = np.concatenate(out)
    # one drop per spot and layer (a node shared by struts, two struts of an X crossing): the first column keeps it
    key = np.c_[D[:, 0], np.round(D[:, 1:3] * 1e7)]
    _, first = np.unique(key, axis=0, return_index=True)
    return D[np.sort(first)]


def _union_discs(xy: np.ndarray, r: float):
    from ..lattice import merge_parts
    if len(xy) == 0:
        return Polygon()
    discs = shapely.buffer(shapely.points(xy), r * DISC_POLY_SCALE, quad_segs=DISC_QUAD_SEGS)
    return merge_parts(list(discs))


#: `_farthest`'s grid: at most this many points (ours)
FARTHEST_MAX_POINTS = 20000


def _farthest(g, target, tol: float) -> float:
    """An UPPER bound (within `tol` plus one sample spacing) of the largest distance from a point of `g` to `target`
    (directed; the farthest point is usually inside g, between strut tips): g's boundary and a grid inside it, measured
    to target's outline segments — inf when `target` is empty."""
    if target is None or target.is_empty:
        return math.inf
    if g is None or g.is_empty:
        return 0.0
    x0, y0, x1, y1 = g.bounds
    h = max(2.0 * tol, math.sqrt(max(g.area, 1e-12)) / 60.0)
    xs = np.arange(x0 + h / 2, x1, h)
    ys = np.arange(y0 + h / 2, y1, h)
    if len(xs) * len(ys) > FARTHEST_MAX_POINTS:          # (a long thin g: coarser, still an upper bound below)
        h *= math.sqrt(len(xs) * len(ys) / FARTHEST_MAX_POINTS)
        xs = np.arange(x0 + h / 2, x1, h)
        ys = np.arange(y0 + h / 2, y1, h)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.c_[gx.ravel(), gy.ravel()]
    if len(pts):
        shapely.prepare(g)                               # (a prepared point-in-polygon test: the slow part)
        pts = pts[shapely.contains_xy(g, pts[:, 0], pts[:, 1])]
    bnd = shapely.get_coordinates(shapely.segmentize(g.boundary, h))
    pts = np.concatenate([pts, bnd]) if len(pts) else bnd
    if not len(pts):
        return 0.0
    segs = []
    for ring in shapely.get_rings(shapely.get_parts(target)):
        c = shapely.get_coordinates(ring)
        if len(c) > 1:
            segs.append(np.stack([c[:-1], c[1:]], axis=1))
    if not segs:
        return math.inf
    tree = shapely.STRtree(shapely.linestrings(np.concatenate(segs)))
    P = shapely.points(pts)
    shapely.prepare(target)
    inside = shapely.contains_xy(target, pts[:, 0], pts[:, 1])
    (src, _), dd = tree.query_nearest(P, return_distance=True, all_matches=False)
    d = np.zeros(len(pts))
    d[src] = dd
    d[inside] = 0.0
    return float(d.max()) + h * 0.7072 + tol


def _slicer_view(g, min_trace: float):
    """(the section as the slicer reads it, the part its SUPPORT check counts): holes narrower than one trace filled
    (`slicer.slice.close_subtrace_holes`) and contours narrower than one trace not counted (`_filter_subtrace` drops
    them from the design polygons) — the slicer's own functions, so the infill's support passes see what it sees."""
    from ..slicer.slice import _filter_subtrace, close_subtrace_holes
    from .stack import as_section, section_parts
    if g is None or g.is_empty:
        return Polygon(), Polygon()
    polys = section_parts(as_section(g))
    polys, _, _ = close_subtrace_holes(polys, min_trace)
    full = as_section(shapely.union_all(polys)) if polys else Polygon()
    kept, _, _ = _filter_subtrace(polys, min_trace)
    return full, (as_section(shapely.union_all(kept)) if kept else Polygon())


# --------------------------------------------------------------------------- #
# density ↔ cell width
# --------------------------------------------------------------------------- #
def periodic_density(cell: str, a: float, profile, strut_drops: int = 1, *, step: Optional[float] = None,
                     samples: int = 24) -> float:
    """The realised density of an unbounded `cell` lattice of width `a` (mm): the share of a cell's footprint its
    PRINTED drops cover, averaged over the layers of one tier (`samples` evenly spaced layers; ours)."""
    from ..lattice import strut_angle
    if step is None:
        step = strut_angle(profile)[1]
    _, r_p = strut_radii(profile, strut_drops)
    levels, struts = tier_graph(cell, a, -a, -a, 3, 3)
    m = _level_layers(levels, struts, step)
    T = int(sum(m))
    D = _tier_drops(levels, struts, 0, m, T - 1)
    ks = np.unique(np.linspace(0, T - 1, max(2, min(samples, T))).round().astype(int))
    cellbox = box(0.0, 0.0, a, a)
    shares = []
    for k in ks:
        sel = D[(D[:, 0] == k)]
        sel = sel[(np.abs(sel[:, 1] - a / 2) <= a / 2 + r_p * 1.5) & (np.abs(sel[:, 2] - a / 2) <= a / 2 + r_p * 1.5)]
        g = _union_discs(sel[:, 1:3], r_p / DISC_POLY_SCALE)     # the printed disc as its true circle area
        shares.append(float(g.intersection(cellbox).area) / (a * a))
    return float(np.mean(shares))


def table_cell_width(cell: str, density: float, profile, strut_drops: int = 1) -> tuple[float, dict]:
    """The table's first width: a = d_eq · (a/d)(ρ, θ) with d_eq the round strut of the same volume per layer as the
    printed drop stack (d_print · √sin θ: a drop disc d_print across is a round strut's section stretched by 1 / sin θ).
    Returns (a mm, the table row used)."""
    from ..hsa import lookup
    from ..lattice import strut_angle
    ang = strut_angle(profile)[0]
    row = lookup(cell, density, ang)
    _, r_p = strut_radii(profile, strut_drops)
    d_eq = 2.0 * r_p * math.sqrt(math.sin(math.radians(ang)))
    return float(row["a_over_d"]) * d_eq, row


def solve_cell_width(cell: str, density: float, profile, strut_drops: int = 1) -> dict:
    """The cell width (mm) whose PRINTED drops fill `density` of the lattice region (`periodic_density`), from the
    table's width (`table_cell_width`) by secant steps on log a. Returns {"a_mm", "a_table_mm", "realised", "table",
    "iterations"} (ours)."""
    lo, hi = DENSITY_LIMITS
    if not lo <= density <= hi:
        raise ValueError(f"density {density:.0%} is outside {lo:.0%}–{hi:.0%} for a lattice of drops")
    a0, row = table_cell_width(cell, density, profile, strut_drops)
    from ..lattice import strut_angle
    step = strut_angle(profile)[1]
    x0 = math.log(a0)
    f0 = periodic_density(cell, a0, profile, strut_drops, step=step) - density
    x1 = x0 + 0.5 * math.log(max(1e-6, (f0 + density) / density))   # ρ ∝ 1/a²
    best = (abs(f0), a0, f0 + density)
    it = 0
    for it in range(1, SOLVE_MAX_IT + 1):
        a1 = math.exp(x1)
        f1 = periodic_density(cell, a1, profile, strut_drops, step=step) - density
        if abs(f1) < best[0]:
            best = (abs(f1), a1, f1 + density)
        if abs(f1) <= SOLVE_RTOL * density or abs(f1 - f0) < 1e-12:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
    return {"a_mm": best[1], "a_table_mm": a0, "realised": best[2], "table": row, "iterations": it}


# --------------------------------------------------------------------------- #
# the cavity
# --------------------------------------------------------------------------- #
def _window_intersection(E: list, nb: int, nt: int) -> list:
    """C(k) = E(k − nb) ∩ … ∩ E(k + nt), empty where the window leaves the stack (van Herk / Gil-Werman blocks: three
    intersections per layer)."""
    n = len(E)
    L = nb + nt + 1
    out = [Polygon()] * n
    if n == 0 or L > n:
        return out
    empty = lambda g: g is None or g.is_empty            # noqa: E731
    pre, suf = [None] * n, [None] * n
    for s in range(0, n, L):
        e = min(n, s + L)
        acc = None
        for i in range(s, e):
            acc = E[i] if acc is None else (Polygon() if empty(acc) or empty(E[i]) else acc.intersection(E[i]))
            pre[i] = acc
        acc = None
        for i in range(e - 1, s - 1, -1):
            acc = E[i] if acc is None else (Polygon() if empty(acc) or empty(E[i]) else acc.intersection(E[i]))
            suf[i] = acc
    for k in range(nb, n - nt):
        s, e = k - nb, k + nt                             # e = s + L − 1
        if s % L == 0:                                    # the window is one whole block
            out[k] = pre[e]
        else:                                             # the tail of s's block ∩ the head of e's block
            a_, b_ = suf[s], pre[e]
            out[k] = Polygon() if empty(a_) or empty(b_) else a_.intersection(b_)
    return out


def _erode(g, w: float):
    if g is None or g.is_empty:
        return Polygon()
    return g.buffer(-w, quad_segs=8)


# --------------------------------------------------------------------------- #
# the operator
# --------------------------------------------------------------------------- #
def cavity_corner_mm(profile, strut_drops: int = 1) -> float:
    """v1.6 (work-package) the radius (mm) the cavity's convex corners are rounded to: the widest disc a post's section takes
    while a strut leaves it (`apart_mm` + a strut's printed radius) plus the apart gap — 86.5 µm at preset 300. A disc
    no wider than the round crosses the cavity's outline at two points at most, so it never closes a corner into a hole
    the slicer would fill flat in one layer [ASSUMED] (ours)."""
    r_d, r_p = strut_radii(profile, strut_drops)
    return apart_mm(profile, r_d) + float(r_p) + APART_GAP_MM


def _open(g, r: float):
    """`g` opened by `r` (eroded, then grown back): its convex corners rounded to r, parts narrower than 2 r gone."""
    o = g.buffer(-r, quad_segs=16)
    return Polygon() if o.is_empty else o.buffer(r, quad_segs=16).intersection(g)


def solid_layers_default(profile) -> int:
    """Solid bottom / top layers: one line width of height, at least MIN_SOLID_LAYERS [ASSUMED]."""
    return max(MIN_SOLID_LAYERS, int(math.ceil(float(profile.line_width_mm) / float(profile.layer_height_mm) - 1e-9)))


def _grade_map(grade, density: float, n: int) -> np.ndarray:
    """Per-layer densities of the lattice's n layers from (z share, density) steps (sorted by share; the first step
    starts at 0)."""
    if not grade:
        return np.full(n, float(density))
    steps = sorted((float(z), float(d)) for z, d in grade)
    out = np.empty(n)
    for k in range(n):
        z = k / max(1, n - 1)
        v = steps[0][1]
        for zz, dd in steps:
            if z + 1e-12 >= zz:
                v = dd
        out[k] = v
    return out

# --------------------------------------------------------------------------- #
# v1.3 (module, design specification): posts at the nodes, the closing under the top, the leaf field
# --------------------------------------------------------------------------- #
#: two design discs that must stay apart keep at least this gap (mm) (ours)
APART_GAP_MM = 0.002
#: a disc that leaves a post is a section of its own only beyond the slicer's tracker reach (one droplet: a track links
#: sections up to one droplet apart, `slicer.classify._track`) plus this margin (mm) (ours)
TRACK_MARGIN_MM = 0.0015
#: the leaf field: each printed drop is counted to reach this share of the allowed step beyond itself (the rest is
#: margin for the polygons' facets) (ours)
COVER_STEP_SHARE = 0.75
#: (v1.3–v1.5) a leaf widened in steps, each width held this many layers; v1.6 (work-package): unused, the A leaves widen
#: one step per layer (`LEAF_STEP_FACTOR`), the drop size per layer read by the slicer
WIDEN_HOLD_LAYERS = 2
#: at most this many splits between the posts and the leaves (ours)
SPLIT_MAX = 10
#: the chamfer along the walls under the top: at most this many layers (ours)
CHAMFER_MAX_LAYERS = 160
#: an uncovered speck under the top smaller than this (mm², 2 µm²) needs nothing: the slicer's SUPPORT check ignores
#: interior spots below (droplet / 2)² as tessellation noise (`slicer.support.NOISE_AREA_DROPLETS2`) (ours)
GAP_SPECK_MM2 = 2e-6
#: v1.6 (work-package) a gap under the top within this share of the allowed step of what carries it needs no closing (the
#: rest is margin for the polygons' facets, ≤ 0.1 µm on the leaves' discs) [ASSUMED] (ours)
GAP_SETTLE_SHARE = 0.95
#: v1.6 (work-package) the wall's growth under the top stays this share of the allowed step clear of an A leaf [ASSUMED] (ours)
GROW_A_GAP_SHARE = 0.5
#: v1.6 (work-package) a pocket the wall's growth cannot reach is left only below the slicer's noise size and shallower than
#: this share of the SUPPORT FAIL depth (3 L) [ASSUMED] (ours)
LEFT_SPECK_FAIL_SHARE = 0.9
#: the slicer's SUPPORT noise size, (droplet / 2)² (`slicer.support.NOISE_AREA_DROPLETS2`; read here, not changed)
SUPPORT_NOISE_AREA_DROPLETS2 = 0.25
#: the wall's growth under the top overlaps the wall by this much (mm, 0.1 µm), so the two are one polygon (ours)
GROW_OVERLAP_MM = 1e-4
#: struts join a post in balance when the mean of their offsets from it is below this (mm) (ours)
BALANCE_TOL_MM = 2e-4
#: the chamfer and the inner-ceiling fill grow by this share of the allowed step per layer (the lattice cap's 2 %
#: margin, `lattice.CAP_GROWTH_FACTOR`) [ASSUMED] (ours)
CHAMFER_STEP_FACTOR = 0.98
#: v1.6 (work-package): an A leaf widens by this share of the allowed step per layer of printed radius (the chamfer's)
LEAF_STEP_FACTOR = CHAMFER_STEP_FACTOR
#: the infill's struts move this share of the strut angle's step per layer (an 8 % margin, ≈ 57.2° at 55°, 42.4° at
#: 40°): the exported STL is cut at 1 µm, and on a strut's first layer clear of the wall the export trims a sliver
#: against the simplified wall below — its centre moved 0.05–0.06 µm on the trashbin, which tipped struts at exactly
#: 55° (and at a 3 % margin) below the critical angle [ASSUMED] (ours)
STRUT_STEP_FACTOR = 0.92
#: the ArcR cap of the slicer's strut rule, in droplets (`slicer.classify.ARC_R_CAP_DROPLETS`; read here, not changed)
ARC_R_CAP_DROPLETS = 1.5


def post_grid(cell: str) -> tuple[float, float]:
    """(pitch / a, orientation °) of the square grid the posts stand on: node → the cell corners ∪ centres (pitch a / √2,
    at 45°); diamond → its eight sites (pitch a·√2 / 4, at 45°); x → the corners (pitch a, 0°)."""
    return {"node": (1.0 / math.sqrt(2.0), 45.0), "diamond": (math.sqrt(2.0) / 4.0, 45.0), "x": (1.0, 0.0)}[cell]


def apart_mm(profile, r_d: float) -> float:
    """How far a disc must be from a post before it is its own section: its discs as they print no longer touch (+ a
    gap) AND it is beyond the slicer's tracker reach (one droplet), so the post's column never jumps to it (ours).
    v1.6 (work-package, process rule: "fix lattice infill now"): computed with the PRINTED radius (`printed_radius`; was the
    design radius r_d) — while a drop is merged with another its section disc is its printed one (`_section_radii`), so
    it is apart only when those no longer touch: 57 µm at preset 300 (was 33.5 µm)."""
    return max(2.0 * printed_radius(profile, r_d) + APART_GAP_MM, float(profile.droplet_mm) + TRACK_MARGIN_MM)


def arrive_short_mm(profile, r_d: float) -> float:
    """v1.6 (work-package): how far short of a post an ARRIVING strut ends: its disc a gap clear of the post's and beyond the
    slicer's tracker reach — the design radii (v1.3's apart; 33.5 µm at preset 300; ours). Their printed drops overlap."""
    return max(2.0 * r_d * DISC_POLY_SCALE + APART_GAP_MM, float(profile.droplet_mm) + TRACK_MARGIN_MM)


#: the leaf field's residual grid: points per side of a quarter cell (ours)
LEAF_RESIDUAL_GRID = 81


def leaf_field(q: float, profile, r_d: float, gap: float = APART_GAP_MM) -> dict:
    """v1.6 (work-package) the leaf field of pitch `q` (mm) under the top: the leaves on a checkerboard, A and B. A B leaf
    stays a sub-line disc (r_d) to the top and prints one line (`printed_radius`, r_b); an A leaf widens, one allowed
    step per layer of PRINTED radius (its disc then prints as drawn: one line or wider, per-layer Arc radii), to its
    cap: `gap` from the nearest B's disc (the discs' polygons, DISC_POLY_SCALE, counted). Two A's on a diagonal may
    touch (their shared cell has both its B's: the pocket left round each B is wider than one trace, so the slicer
    keeps it open, `slicer.slice.close_subtrace_holes`, and the B's printed line covers it).

    Returns {"cap": A's printed radius, "r_b", "residual": the largest distance from a point of the field to an A disc
    at its cap or a B's printed disc — an upper bound, one grid spacing included} (ours)."""
    s = DISC_POLY_SCALE
    r_b = float(printed_radius(profile, r_d))
    cap = max((q - r_d * s - gap) / s, r_b)
    rA = cap
    n = LEAF_RESIDUAL_GRID
    h = (q / 2.0) / (n - 1)
    g = np.linspace(0.0, q / 2.0, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    # the quarter cell [0, q/2]² round a B at the origin: B (0, 0), A (q, 0), A (0, q), B (q, q)
    cen = np.array([[0.0, 0.0, r_b], [q, 0.0, rA], [0.0, q, rA], [q, q, r_b]])
    dist = np.min([np.maximum(0.0, np.hypot(X - cx, Y - cy) - r) for cx, cy, r in cen], axis=0)
    return {"cap": float(cap), "r_b": r_b, "residual": float(dist.max()) + h * 0.7072}


def closing_plan(q0: float, phi0: float, profile, r_d: float, step: float) -> Optional[dict]:
    """The splits from the posts (a square grid, pitch `q0` mm, orientation `phi0` °) to the leaf field that carries the
    top skin, the fewest layers first. A split sends 4 children to the quadrant centres of each post's grid cell (pitch
    / 2) or 2 children along one diagonal (pitch / √2, the grid turns 45°); each child travels q / (2√2) at the strut
    step and must end apart from its post (`apart_mm`, printed radius).

    v1.6 (work-package; M1, D1 — a drop prints one line, 27.5 µm at 300, not ArcR + droplet / 2): leaves all alike cannot
    carry the top any more (one line apart is closer than a split's children can end), so the leaves are an A/B
    checkerboard (`leaf_field`): the A's widen by LEAF_STEP_FACTOR × the allowed step L per layer of printed radius to
    their cap, the B's stay one line. A field is taken when what its A's at the cap and its B's printed lines leave
    open is within COVER_STEP_SHARE × L (the cover rule, on printed radii); the fewest layers (splits + widening) first.
    Returns {"splits": [(kind, q, phi, layers)], "q_leaf", "phi_leaf", "r_leaf" (A's cap, printed = drawn), "radii"
    (A's printed radius per widening layer), "layers", "r_b", "residual"} or None (ours)."""
    from ..lattice import _allowed_step_mm, _layers_for
    L = _allowed_step_mm(profile)
    g = LEAF_STEP_FACTOR * L
    s_min = apart_mm(profile, r_d)
    best = None
    todo = [(float(q0), float(phi0), ())]
    while todo:
        q, phi, seq = todo.pop()
        f = leaf_field(q, profile, r_d)
        if f["residual"] <= COVER_STEP_SHARE * L:
            n_w = int(math.ceil((f["cap"] - f["r_b"]) / g - 1e-9)) if f["cap"] > f["r_b"] + 1e-12 else 0
            layers = sum(s_[3] for s_ in seq)
            key = (layers + n_w, len(seq), -q)
            if best is None or key < best[0]:
                best = (key, q, phi, seq, f, n_w)
        travel = q / (2.0 * math.sqrt(2.0))
        if len(seq) >= SPLIT_MAX or travel < s_min - 1e-12:
            continue
        m = _layers_for(travel, step)
        todo.append((q / 2.0, phi, seq + ((4, q, phi, m),)))
        todo.append((q / math.sqrt(2.0), phi + 45.0, seq + ((2, q, phi, m),)))
    if best is None:
        return None
    _, q, phi, seq, f, n_w = best
    radii = [min(f["cap"], f["r_b"] + g * (i + 1)) for i in range(n_w)]
    return {"splits": list(seq), "q_leaf": q, "phi_leaf": phi, "r_leaf": f["cap"], "radii": radii or [f["r_b"]],
            "layers": sum(s_[3] for s_ in seq), "r_b": f["r_b"], "residual": f["residual"]}


def _split_dirs(kind: int, phi: float) -> np.ndarray:
    """Unit offsets of a split's children from their post: 4 → the quadrant centres of a grid at `phi`, 2 → one
    diagonal of it."""
    p = math.radians(phi)
    e1 = np.array([math.cos(p), math.sin(p)])
    e2 = np.array([-math.sin(p), math.cos(p)])
    diag = [(e1 + e2), (e1 - e2), (-e1 + e2), (-e1 - e2)] if kind == 4 else [(e1 + e2), (-e1 - e2)]
    return np.array(diag) / math.sqrt(2.0)


class _Drops:
    """The infill's drops: rows (k, x, y, column, design radius, post?) collected as lists, then one array."""

    def __init__(self):
        self.rows: list = []
        self.n_col = 0
        self.post_ids: dict = {}
        self.start: dict = {}                            # v1.6 (work-package): strut column → the node it leaves (x, y)
        self.end: dict = {}                              # … and the node it reaches

    def col(self) -> int:
        self.n_col += 1
        return self.n_col - 1

    def post(self, xy) -> int:
        key = (round(float(xy[0]) * 1e7), round(float(xy[1]) * 1e7))
        if key not in self.post_ids:
            self.post_ids[key] = self.col()
        return self.post_ids[key]

    def add(self, k: np.ndarray, xy: np.ndarray, col: np.ndarray, r, post: bool) -> None:
        k = np.asarray(k, dtype=float).ravel()
        if not len(k):
            return
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        col = np.broadcast_to(np.asarray(col, dtype=float), k.shape)
        rr = np.broadcast_to(np.asarray(r, dtype=float), k.shape)
        self.rows.append(np.c_[k, xy, col, rr, np.full(len(k), 1.0 if post else 0.0)])

    def array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, 6))
        D = np.concatenate(self.rows)
        # one drop per spot and layer (a post and the strut that ends on it): the post keeps it
        key = np.c_[D[:, 0], np.round(D[:, 1:3] * 1e7)]
        order = np.lexsort((D[:, 3], -D[:, 5], key[:, 2], key[:, 1], key[:, 0]))
        D, key = D[order], key[order]
        _, first = np.unique(key, axis=0, return_index=True)
        D = D[np.sort(first)]
        return D[np.lexsort((D[:, 2], D[:, 1], D[:, 0]))]


def infill_step(profile) -> float:
    """The XY step per layer (mm) of the infill's struts and of the closing's children: the strut angle's step
    (`lattice.strut_angle`) × STRUT_STEP_FACTOR — every strut leans a little steeper than the critical angle, so the
    sub-µm wobble of an exported STL's polygons never tips one below it (ours)."""
    from ..lattice import strut_angle
    return float(strut_angle(profile)[1]) * STRUT_STEP_FACTOR


def infill_density(cell: str, a: float, profile, strut_drops: int = 1, *, step: Optional[float] = None,
                   samples: int = 24) -> float:
    """The realised density of an unbounded infill lattice of width `a` (mm) — posts on every node plus the struts —
    the share of a cell's footprint its PRINTED drops cover, averaged over the layers of one tier (ours)."""
    if step is None:
        step = infill_step(profile)
    _, r_p = strut_radii(profile, strut_drops)
    levels, struts = tier_graph(cell, a, -a, -a, 3, 3)
    m = _level_layers(levels, struts, step)
    T = int(sum(m))
    D = _tier_drops(levels, struts, 0, m, T - 1)
    posts = np.unique(np.round(np.concatenate(levels), 9), axis=0)
    ks = np.unique(np.linspace(0, T - 1, max(2, min(samples, T))).round().astype(int))
    cellbox = box(0.0, 0.0, a, a)
    lim = a / 2 + r_p * 1.5
    posts = posts[(np.abs(posts[:, 0] - a / 2) <= lim) & (np.abs(posts[:, 1] - a / 2) <= lim)]
    shares = []
    for k in ks:
        sel = D[(D[:, 0] == k)]
        sel = sel[(np.abs(sel[:, 1] - a / 2) <= lim) & (np.abs(sel[:, 2] - a / 2) <= lim)]
        g = _union_discs(np.concatenate([sel[:, 1:3], posts]), r_p / DISC_POLY_SCALE)
        shares.append(float(g.intersection(cellbox).area) / (a * a))
    return float(np.mean(shares))


def solve_infill_width(cell: str, density: float, profile, strut_drops: int = 1) -> dict:
    """The cell width (mm) whose printed posts and struts fill `density` of the lattice region (`infill_density`),
    from the table's width (`table_cell_width`) by secant steps on log a. Returns {"a_mm", "a_table_mm", "realised",
    "table", "iterations"} (ours)."""
    lo, hi = DENSITY_LIMITS
    if not lo <= density <= hi:
        raise ValueError(f"density {density:.0%} is outside {lo:.0%}–{hi:.0%} for a lattice of drops")
    a0, row = table_cell_width(cell, density, profile, strut_drops)
    step = infill_step(profile)
    x0 = math.log(a0)
    f0 = infill_density(cell, a0, profile, strut_drops, step=step) - density
    x1 = x0 + 0.5 * math.log(max(1e-6, (f0 + density) / density))   # ρ ∝ 1/a²
    best = (abs(f0), a0, f0 + density)
    it = 0
    for it in range(1, SOLVE_MAX_IT + 1):
        a1 = math.exp(x1)
        f1 = infill_density(cell, a1, profile, strut_drops, step=step) - density
        if abs(f1) < best[0]:
            best = (abs(f1), a1, f1 + density)
        if abs(f1) <= SOLVE_RTOL * density or abs(f1 - f0) < 1e-12:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
    return {"a_mm": best[1], "a_table_mm": a0, "realised": best[2], "table": row, "iterations": it}


def _no_inner_ceiling(C: list, k_lo: int, k_hi: int, grow: float) -> list:
    """The cavity with no inner ceiling: top down, a point of layer k's cavity is kept only within `grow` of the cavity
    on the layer above (the solid above it then reaches it at the allowed step: G1's widen_below on the cavity's
    complement). The top layer's cavity is kept whole — the leaf field carries the top skin over it."""
    out = list(C)
    for k in range(k_hi - 1, k_lo - 1, -1):
        if out[k] is None or out[k].is_empty:
            continue
        up = out[k + 1]
        if up is None or up.is_empty:
            out[k] = Polygon()
            continue
        g = out[k].intersection(up.buffer(grow, quad_segs=8))
        out[k] = g if not g.is_empty and g.area > AREA_EPS else Polygon()
    return out


def _balance(D: np.ndarray, solid: list, gap: float) -> np.ndarray:
    """Keep-mask of drops: a strut drop that overlaps a post on its layer is kept only when the struts overlapping that
    post balance (the mean of their offsets ≈ 0: the post's section keeps its centroid, so the slicer's column does not
    jump). A post merged with the wall is exempt (the wall is no column)."""
    keep = np.ones(len(D), dtype=bool)
    if not len(D):
        return keep
    Ki = D[:, 0].astype(int)
    starts = np.searchsorted(Ki, np.arange(Ki.min(), Ki.max() + 2))
    k_min = int(Ki.min())
    for k in range(k_min, int(Ki.max()) + 1):
        a_, b_ = starts[k - k_min], starts[k - k_min + 1]
        if b_ - a_ < 2:
            continue
        sub = D[a_:b_]
        isp = sub[:, 5] > 0.5
        if not np.any(isp) or np.all(isp):
            continue
        P, T = np.flatnonzero(isp), np.flatnonzero(~isp)
        tree = cKDTree(sub[P, 1:3])
        rmax = float(sub[:, 4].max())
        dd, j = tree.query(sub[T, 1:3], distance_upper_bound=2.0 * rmax + gap)
        hit = np.isfinite(dd)
        if not np.any(hit):
            continue
        rad = sub[T, 4] + sub[P[np.minimum(j, len(P) - 1)], 4]
        over = hit & (dd < rad + 1e-12)
        if not np.any(over):
            continue
        sol = solid[k] if 0 <= k < len(solid) else None
        for pj in np.unique(j[over]):
            ts = T[over & (j == pj)]
            off = sub[ts, 1:3] - sub[P[pj], 1:3]
            if float(np.hypot(*off.mean(axis=0))) <= BALANCE_TOL_MM:
                continue
            px, py, pr = sub[P[pj], 1], sub[P[pj], 2], sub[P[pj], 4]
            if sol is not None and not sol.is_empty and \
                    sol.distance(shapely.Point(px, py)) <= pr + 2.0 * rmax + gap:
                continue                                 # (merged with the wall: no column there)
            keep[a_ + ts] = False
    return keep


def _supported(D: np.ndarray, keep: np.ndarray, solid: list, tol: float, r_p: float, check=None) -> np.ndarray:
    """Bottom to top: a kept drop stays only when something below carries it — a kept drop within the allowed step on
    the layer below (its own column's, a post's), or the solid (skin / floor) within the step of its printed disc."""
    out = keep.copy()
    if not len(D):
        return out
    Ki = D[:, 0].astype(int)
    k_min, k_max = int(Ki.min()), int(Ki.max())
    starts = np.searchsorted(Ki, np.arange(k_min, k_max + 2))
    prev_xy = None
    dil_cache: dict = {}
    for k in range(k_min, k_max + 1):
        poll()  # a stop point per unit: the user's stop only
        if check is not None and k % 50 == 0:
            check()
        a_, b_ = starts[k - k_min], starts[k - k_min + 1]
        idx = np.arange(a_, b_)[out[a_:b_]]
        if not len(idx):
            prev_xy = None
            continue
        xy = D[idx, 1:3]
        ok = np.zeros(len(idx), dtype=bool)
        if prev_xy is not None and len(prev_xy):
            dd, _ = cKDTree(prev_xy).query(xy, distance_upper_bound=tol)
            ok |= np.isfinite(dd)
        rest = ~ok
        sol = solid[k - 1] if k - 1 >= 0 else None
        if np.any(rest) and sol is not None and not sol.is_empty:
            if k - 1 not in dil_cache:
                dil_cache.clear()
                dil_cache[k - 1] = sol.buffer(tol, quad_segs=8)
            discs = shapely.buffer(shapely.points(xy[rest]), r_p, quad_segs=DISC_QUAD_SEGS)
            ok[np.flatnonzero(rest)] = shapely.covered_by(discs, dil_cache[k - 1])
        out[idx[~ok]] = False
        prev_xy = D[idx[ok], 1:3]
    return out


def _section_discs(D: np.ndarray, RP: np.ndarray, start: dict, solid: list, k_end: int, apart: float,
                   gap: float, end: Optional[dict] = None, short: float = 0.0) -> tuple[np.ndarray, int, int, int]:
    """v1.6 (work-package; process rule: "a child strut leaves its post's printed drop within one step"): the radius of each
    drop's disc in its layer's section (0 = drawn inside its post's disc), for the layers below `k_end` (the leaves
    stand apart: theirs as planned).

    A one-drop strut's disc is narrower than one line (15.75 µm at preset 300) and prints one line (27.5 µm). Where it
    leaves a post the two are one section, and the slicer prints that section as ONE Arc at its centroid, its size per
    layer from the section's width (`slicer.classify._layer_radii`): the strut's own drop is not printed until it stands
    alone, and then its printed disc reaches ≈ 14 µm past what the layer below printed (work-package). So while a strut is
    within `apart` of the post it leaves, the post's section is ONE ROUND DISC holding the strut's printed disc (radius
    = the farthest such strut's offset + its printed radius): the slicer prints that disc as drawn (one Arc up to the
    widest one Arc prints, outline + fill above), it grows by the strut's step per layer, and the strut, once apart,
    prints inside it. A strut drop merged with the skin (within `gap`) takes its printed disc there (the skin prints
    as drawn), so one that leaves the skin prints inside what the layer below printed — work-package's experiment left
    one-trace holes where such a disc met both walls of a cavity's corner (300-LFP), so the cavity's corners are rounded
    (`cavity_corner_mm`). A strut ARRIVING at a post (`end`) ends `short` from it (its disc a gap clear of the post's,
    beyond the tracker's reach): merged, the post and the struts closing in on it are one section the slicer prints as
    one disc of that section's width, past the section's concave sides (work-package, 300: 9.4 µm); apart, each prints its own
    drop and the two printed drops overlap (by 21.5 µm at 300; ours). Returns (radii, drops inside a post's disc,
    drops widened in the skin, arriving drops left out)."""
    n = len(D)
    R = D[:, 4].copy()
    if not n:
        return R, 0, 0, 0
    Ki = D[:, 0].astype(int)
    cid = D[:, 3].astype(int)
    isp = D[:, 5] > 0.5
    low = Ki < k_end
    # ---- a strut drop in the skin: its printed disc (the skin prints as drawn), so one that leaves the skin prints
    # inside what the layer below printed (one arriving changes nothing: its printed disc was there already)
    cand = np.flatnonzero(low & ~isp)
    n_ramp = 0
    for kk in np.unique(Ki[cand]):
        sel = cand[Ki[cand] == kk]
        sol = solid[kk] if 0 <= kk < len(solid) else None
        if sol is None or sol.is_empty:
            continue
        m = shapely.dwithin(shapely.points(D[sel, 1:3]), sol, D[sel, 4] * DISC_POLY_SCALE + gap)
        R[sel[m]] = np.maximum(R[sel[m]], RP[sel[m]])
        n_ramp += int(np.count_nonzero(m))
    # ---- a strut leaving its post: the post's section is one round disc holding the strut's printed disc
    n_blob = 0
    post_rows = np.flatnonzero(low & isp)
    key = {}
    for j in post_rows:
        key[(int(Ki[j]), round(float(D[j, 1]) * 1e7), round(float(D[j, 2]) * 1e7))] = j
    for j in np.flatnonzero(low & ~isp):
        s0 = start.get(int(cid[j]))
        if s0 is None:
            continue
        off = math.hypot(float(D[j, 1]) - s0[0], float(D[j, 2]) - s0[1])
        if off >= apart:
            continue
        pj = key.get((int(Ki[j]), round(s0[0] * 1e7), round(s0[1] * 1e7)))
        if pj is None:
            continue
        R[pj] = max(R[pj], RP[pj], off + RP[j])
        R[j] = 0.0
        n_blob += 1
    # ---- a strut arriving at a post ends `short` from it
    n_short = 0
    if end:
        for j in np.flatnonzero(low & ~isp & (R > 0.0)):
            e0 = end.get(int(cid[j]))
            if e0 is None:
                continue
            if math.hypot(float(D[j, 1]) - e0[0], float(D[j, 2]) - e0[1]) >= short:
                continue
            if key.get((int(Ki[j]), round(e0[0] * 1e7), round(e0[1] * 1e7))) is None:
                continue
            R[j] = 0.0
            n_short += 1
    return R, n_blob, n_ramp, n_short


def _grid_origin(U, a: float) -> tuple[float, float, int, int]:
    bx0, by0, bx1, by1 = U.bounds
    x0 = math.floor((bx0 - a) / a) * a                   # one global grid per width: tiers of one width stack
    y0 = math.floor((by0 - a) / a) * a
    return x0, y0, int(math.ceil((bx1 + a - x0) / a)), int(math.ceil((by1 + a - y0) / a))


def report_line(info: dict) -> str:
    """The app's one line (≤ 100 characters): "node 15 % → 14.2 % realised · 71 % less material as printed (est.)".
    1.4 (2026-11-08): "as printed" — the saving counts each drop's printed disc, so it differs from the pane's
    *Material ×* score, which compares the design shapes."""
    if not info or info.get("skipped"):
        return "Lattice infill: not added"
    asked = float(info.get("density_asked") or 0.0) * 100.0
    real = float(info.get("realised_density") or 0.0) * 100.0
    saved = float(info.get("material_saved") or 0.0) * 100.0
    return (f"{info.get('cell', 'node')} {asked:.0f} % → {real:.1f} % realised · {saved:.0f} % less material as printed (est.)")


def fill_with_lattice(stack: SectionStack, profile, *, cell: str = DEFAULT_CELL, density: float = DEFAULT_DENSITY,
                      strut_drops: int = 1, skin_lines: int = DEFAULT_SKIN_LINES,
                      solid_bottom_layers: Optional[int] = None, solid_top_layers: Optional[int] = None,
                      grade: Optional[Sequence] = None, hsa: Optional[str] = None, intent: str = "solid",
                      cancel: Optional[Callable] = None,
                      **_ignored: Any) -> tuple[SectionStack, OpReport]:
    """*Fill with lattice* (module doc): the stack with a skin of `skin_lines` lines, solid bottom / top layers and a
    `cell` lattice of posts and struts inside at `density` (a share 0–1; or stepped by `grade` = [(z share, density),
    …], made self-supporting by `clamp_self_supporting`), closed under the top by a leaf field. `hsa` ("general" |
    "battery" | None): the *High surface area build* preset (`ajslice.hsa.apply_preset`) — its grade and cell order are
    used where not given, and its metrics go in the report. A body with no room for one cell inside its skin, or too
    short to close its top over the lattice, is returned unchanged, the reason in the report."""
    from ..lattice import _allowed_step_mm, _check_int
    from .stack import as_section, derive
    t0 = time.perf_counter()
    if cell not in INFILL_CELLS:
        raise ValueError(f"cell must be one of {', '.join(INFILL_CELLS)} (got {cell!r})")
    sd = _check_int("strut_drops", strut_drops, 1, 3)
    nl = _check_int("skin_lines", skin_lines, 1, 50)
    hsa_info = None
    if hsa is not None:
        from ..hsa import apply_preset
        pre = apply_preset({"cell": cell, "density": density, "grade": grade}, hsa, profile=profile)
        hsa_info = pre
        if grade is None and pre.get("grade"):
            grade = pre["grade"]
    lo, hi = DENSITY_LIMITS
    dens_all = [float(density)] + [float(d) for _, d in (grade or [])]
    for d_ in dens_all:
        if not lo <= d_ <= hi:
            raise ValueError(f"density {d_:.0%} is outside {lo:.0%}–{hi:.0%} for a lattice of drops")
    n = stack.n_layers
    dz = float(stack.layer_height_mm)
    lw = float(profile.line_width_mm)
    nb = solid_layers_default(profile) if solid_bottom_layers is None else _check_int("solid_bottom_layers",
                                                                                         solid_bottom_layers, 1, 10000)
    nt = solid_layers_default(profile) if solid_top_layers is None else _check_int("solid_top_layers",
                                                                                      solid_top_layers, 1, 10000)
    step = infill_step(profile)                         # (8 % steeper than the strut angle's step)
    ang = math.degrees(math.atan2(float(profile.layer_height_mm), step))
    delta = _allowed_step_mm(profile)                     # the SUPPORT rule's step
    gstep = CHAMFER_STEP_FACTOR * delta
    r_d, r_p = strut_radii(profile, sd)
    skin_w = nl * lw
    mt = float(profile.min_trace_mm)
    params = {"cell": cell, "density": float(density), "strut_drops": sd, "skin_lines": nl,
              "solid_bottom_layers": nb, "solid_top_layers": nt, "grade": [list(map(float, g)) for g in grade or []],
              "hsa": hsa}

    def check():
        if cancel is not None and cancel():
            from ..progress import Cancelled
            raise Cancelled("cancelled")
    S = [as_section(g) for g in stack.sections]
    E = [_erode(g, skin_w) for g in S]
    C = _window_intersection(E, nb, nt)
    # v1.6 (work-package): the cavity's convex corners rounded (`cavity_corner_mm`): a strut drop's printed disc in the skin
    # never closes a corner of the cavity into a one-trace hole the slicer would fill flat in one layer
    rc = cavity_corner_mm(profile, sd)
    C = [g if (g is None or g.is_empty) else _open(g, rc) for g in C]
    check()
    ks_cav = [k for k in range(n) if not C[k].is_empty and C[k].area > AREA_EPS]
    rep = OpReport(op=OP_NAME, params=params)

    def unchanged(why: str, short: str) -> tuple[SectionStack, OpReport]:
        rep.summary = f"Lattice infill: not added — {why}"
        rep.details = [why]
        rep.warnings = []
        rep.params["skipped"] = why
        st = derive(stack)
        st.meta.setdefault("infill", {}).update(skipped=why, skipped_short=short)
        return st, rep
    if not ks_cav:
        return unchanged(f"the body has no room inside a {nl}-line skin ({skin_w * 1000:.0f} µm) and {nb} solid "
                         f"bottom / {nt} top layers (its walls are thinner than {2 * skin_w * 1000:.0f} µm)",
                         f"walls thinner than {2 * skin_w * 1000:.0f} µm leave no room inside the skin")
    C = _no_inner_ceiling(C, ks_cav[0], ks_cav[-1], gstep)
    filled_inner = sum(1 for k in ks_cav if C[k].is_empty)
    ks_cav = [k for k in range(n) if not C[k].is_empty and C[k].area > AREA_EPS]
    if not ks_cav:
        return unchanged("the room inside the skin is all under inner ceilings (it would have nothing to close on)",
                         "no room inside the skin that a top can close over")
    k_lo, k_hi = ks_cav[0], ks_cav[-1]
    nlat = k_hi - k_lo + 1
    # densities per layer of the lattice (graded → clamped, so a tier never asks more than the one below holds)
    rho_map = _grade_map(grade, density, nlat)
    rho_cl = clamp_self_supporting(rho_map, dz, delta)
    clamped = bool(np.any(rho_cl < rho_map - 1e-12))
    cache: dict = {}

    def width(rho: float) -> dict:
        key = round(float(rho), 6)
        if key not in cache:
            cache[key] = solve_infill_width(cell, float(rho), profile, sd)
        return cache[key]
    # thick enough? a full cell must fit somewhere in the cavity
    a_first = width(float(rho_cl[0]))["a_mm"]
    fits = any(not _erode(C[k], a_first / 2.0).is_empty for k in ks_cav[:: max(1, len(ks_cav) // 40)] + [k_hi])
    if not fits:
        return unchanged(f"the room inside the {nl}-line skin is narrower than one {cell} cell "
                         f"({a_first * 1000:.0f} µm at {float(rho_cl[0]):.0%}): a thin-walled body keeps its walls "
                         "solid", f"too thin for one {cell} cell ({a_first * 1000:.0f} µm) inside the skin")
    check()
    U = shapely.union_all([C[k] for k in ks_cav[:: max(1, len(ks_cav) // 60)] + [k_lo, k_hi]])
    solid0 = [S[kk] if C[kk].is_empty else S[kk].difference(C[kk]) for kk in range(n)]
    # ------------------------------------------------------------------ the closing under the top (planned first)
    qf, phi0 = post_grid(cell)
    wall_hi = solid0[k_hi]

    def plan_closing(rho: float):
        """The closing for the top tier's width at `rho`: dict, or (why, short) when there is none."""
        a_top = width(float(rho))["a_mm"]
        plan = closing_plan(qf * a_top, phi0, profile, r_d, step)
        if plan is None:
            return (f"the {cell} posts ({qf * a_top * 1000:.0f} µm apart) cannot be split into a field of drops "
                    "that carries the top skin; try another density",
                    "no field of drops under the top fits this density")
        x0t, y0t, nxt, nyt = _grid_origin(U, a_top)
        lv_top, _ = tier_graph(cell, a_top, x0t, y0t, nxt, nyt)
        leaves = np.unique(np.round(np.concatenate(lv_top), 9), axis=0)
        for kind, q, phi, m in plan["splits"]:
            dirs = _split_dirs(kind, phi) * (q / (2.0 * math.sqrt(2.0)))
            leaves = (leaves[:, None, :] + dirs[None, :, :]).reshape(-1, 2)
        r_leaf = plan["r_leaf"]
        r_b = plan["r_b"]
        # the leaves on the top: a leaf already joined to the wall is part of it (no drop of its own: it keeps its
        # width); one near the wall widens only as far as it stays apart from it
        on = shapely.dwithin(shapely.points(leaves), C[k_hi], r_b * 0.999) if len(leaves) else \
            np.zeros(0, dtype=bool)
        leaves = leaves[on]
        dw = shapely.distance(shapely.points(leaves), wall_hi) if (len(leaves) and not wall_hi.is_empty) else \
            np.full(len(leaves), np.inf)
        free = dw >= r_d * DISC_POLY_SCALE + APART_GAP_MM
        # v1.6 (work-package) the A/B checkerboard (`leaf_field`): an A widens to its cap — apart from every B's disc and
        # from the wall (two A's on a diagonal may touch: what they close off against the wall, the wall grows into)
        is_a = np.zeros(len(leaves), dtype=bool)
        enclosed = np.zeros(len(leaves), dtype=bool)
        r_fin = np.full(len(leaves), r_d)
        if len(leaves):
            pr = math.radians(plan["phi_leaf"])
            e1 = np.array([math.cos(pr), math.sin(pr)])
            e2 = np.array([-math.sin(pr), math.cos(pr)])
            ql = plan["q_leaf"]
            rel = leaves - leaves[0]
            ij = np.c_[np.round(rel @ e1 / ql), np.round(rel @ e2 / ql)].astype(int)
            is_a = (ij.sum(axis=1) % 2) == 0
            s_ = DISC_POLY_SCALE
            # (an A stays a gap clear of the wall: one meeting it pinched the room between it, its neighbour and the
            # wall into one-trace holes the slicer fills flat — 7.3 µm at 300, work-package)
            cap = np.where(free, (dw - APART_GAP_MM) / s_, r_d)
            fb = free & ~is_a
            if np.any(fb):
                dB, _ = cKDTree(leaves[fb]).query(leaves, k=1)
                cap = np.minimum(cap, (dB - r_d * s_ - APART_GAP_MM) / s_)
            cap = np.minimum(cap, r_leaf)
            wide = is_a & free & (cap > r_b + 1e-12)
            r_fin = np.where(wide, cap, r_d)
            # a B is ENCLOSED when its four A's stand at their B-limited caps (its pocket then holds no more than the
            # field's residual); a B by the wall, with an A short of it, is not — the wall's growth may cover it
            capB = np.minimum(r_leaf, (dB - r_d * s_ - APART_GAP_MM) / s_) if np.any(fb) else np.full(len(leaves), r_leaf)
            pos = {tuple(x): i for i, x in enumerate(ij)}
            for i in np.flatnonzero(fb):
                a0, b0 = ij[i]
                nb_ = [pos.get((a0 + 1, b0)), pos.get((a0 - 1, b0)), pos.get((a0, b0 + 1)), pos.get((a0, b0 - 1))]
                enclosed[i] = all(o is not None and wide[o] and r_fin[o] >= capB[o] * (1 - 1e-9) for o in nb_)
        r_pr = np.maximum(r_fin, r_b)                    # what each leaf prints at the top
        # what carries the top skin: the wall, every leaf's section and the printed drops of the free leaves; the gaps
        # left (along the walls) are closed by the wall growing into them at < one step per layer, never near a free
        # leaf
        carried = [wall_hi] if not wall_hi.is_empty else []
        if len(leaves):
            carried.append(shapely.union_all(shapely.buffer(shapely.points(leaves), r_fin, quad_segs=8)))
        if np.any(free):
            carried.append(shapely.union_all(shapely.buffer(shapely.points(leaves[free]), r_pr[free],
                                                            quad_segs=16)))
        held = shapely.union_all(carried) if carried else Polygon()
        gaps = C[k_hi].difference(held.buffer(COVER_STEP_SHARE * delta, quad_segs=16)) if not held.is_empty \
            else C[k_hi]
        grow: list = []                                  # the wall's growth into the gaps, layer by layer (k_hi last)
        specks = (0, 0.0, 0.0)                           # v1.6 (work-package): (n, deepest mm, largest mm²) left under the top
        noise_area = SUPPORT_NOISE_AREA_DROPLETS2 * float(profile.droplet_mm) ** 2
        # (gap specks far below the slicer's noise size — the leaf grid's farthest points, short of the margin by a
        # fraction of a µm — need nothing)
        # v1.6 (work-package): a gap piece within GAP_SETTLE_SHARE × L of what carries the top needs nothing either (it is
        # carried within one step; the A/B field leaves such slivers by the walls, where an A stops short of the wall)
        held_l = held.buffer(GAP_SETTLE_SHARE * delta, quad_segs=16) if not held.is_empty else held
        gl = [g for g in shapely.get_parts(gaps) if g.area > GAP_SPECK_MM2 and not g.within(held_l)] \
            if not gaps.is_empty else []
        if gl:
            base = shapely.union_all([wall_hi] + ([shapely.union_all(shapely.buffer(
                shapely.points(leaves[~free]), r_d, quad_segs=8))] if np.any(~free) else []))
            # (v1.6 work-package: an enclosed B — a one-line island — is kept APART_GAP_MM clear, a B by the wall not (its
            # pocket may be wider than the residual: the growth covers it); an A only GROW_A_GAP_SHARE × L: a band that
            # thin, closed off, is filled within one step — a 2 µm band was more than 0.95 L at 300-LFP and could not
            # be reached)
            kb_ = free & ~is_a & enclosed
            ka_ = free & is_a
            parts_k = []
            if np.any(kb_):
                parts_k.append(shapely.union_all(shapely.buffer(shapely.points(leaves[kb_]), r_fin[kb_] *
                                                                DISC_POLY_SCALE + APART_GAP_MM + 1e-4, quad_segs=8)))
            if np.any(ka_):
                parts_k.append(shapely.union_all(shapely.buffer(shapely.points(leaves[ka_]), r_fin[ka_] *
                                                                DISC_POLY_SCALE + GROW_A_GAP_SHARE * delta,
                                                                quad_segs=8)))
            keep_out = shapely.union_all(parts_k) if parts_k else Polygon()
            zone = shapely.union_all([g.buffer(float(g.distance(base)) + 2.0 * delta, quad_segs=8) for g in gl])
            zone = zone.intersection(C[k_hi]).difference(keep_out)
            need = shapely.union_all(gl)
            if log.isEnabledFor(logging.DEBUG):
                log.debug("infill: closing gaps %s", sorted(((round(_farthest(g_, base, 1e-4) * 1000, 1),
                                                             round(g_.centroid.x * 1000, 1),
                                                             round(g_.centroid.y * 1000, 1)) for g_ in gl),
                                                           reverse=True)[:8])
            G = Polygon()
            break_fail = False
            for _ in range(CHAMFER_MAX_LAYERS):
                held_g = base if G.is_empty else shapely.union_all([base, G])
                # (v1.6 work-package: the first layer grows GROW_OVERLAP_MM less — each layer's growth is drawn that much
                # into the wall, so the first one reached gstep + 0.1 µm past the wall: 2.44 µm, a WARN at 300)
                G = held_g.buffer(gstep - (GROW_OVERLAP_MM if G.is_empty else 0.0), quad_segs=8).intersection(zone)
                # (only what stays attached to the wall: a piece the keep-outs cut off would print on its own)
                G = shapely.union_all([q for q in shapely.get_parts(G)
                                       if q.intersects(held_g.buffer(GROW_OVERLAP_MM, quad_segs=4))] or [Polygon()])
                grow.append(G)
                left = need.difference(shapely.union_all([base, G]).buffer(COVER_STEP_SHARE * delta, quad_segs=16))
                held_lg = shapely.union_all([held, G]).buffer(GAP_SETTLE_SHARE * delta, quad_segs=16)
                rest = [pc for pc in shapely.get_parts(left) if pc.area > GAP_SPECK_MM2 and not pc.within(held_lg)] \
                    if not left.is_empty else []
                if not rest:
                    break
                if len(grow) > 1 and G.area - grow[-2].area <= AREA_EPS:
                    # v1.6 (work-package): the growth reaches no further — what is left are pockets round a B by the wall
                    # whose A stops short at the wall; taken only when each is smaller than the slicer's noise size and
                    # shallower than LEFT_SPECK_FAIL_SHARE × the FAIL depth (3 L): a WARN at most (reported)
                    H_ = shapely.union_all([held, G])
                    dep = [_farthest(pc, H_, 1e-5) for pc in rest]
                    if all(pc.area < noise_area and dd < LEFT_SPECK_FAIL_SHARE * 3.0 * delta
                           for pc, dd in zip(rest, dep)):
                        specks = (len(rest), max(dep), max(pc.area for pc in rest))
                        break
                    break_fail = True
                    break
            else:
                break_fail = True
            if break_fail:
                log.info("infill: closing gaps not reached: %s", [(round(g_.centroid.x * 1000, 1),
                                                                   round(g_.centroid.y * 1000, 1),
                                                                   round(g_.area * 1e6, 1))
                                                                  for g_ in shapely.get_parts(left)][:12])
                return (f"the field of drops under the top leaves gaps along the walls that more than "
                        f"{CHAMFER_MAX_LAYERS} layers of closing do not reach", "the top cannot be closed along the walls")
        # v1.6 (work-package): the A's widen over the last n_widen layers, LEAF_STEP_FACTOR × L of printed radius each
        r_top = float(r_fin.max()) if len(r_fin) else r_b
        n_widen = int(math.ceil((r_top * DISC_POLY_SCALE - r_b) / (LEAF_STEP_FACTOR * delta) - 1e-9)) \
            if r_top > r_b + 1e-12 else 0
        k_f = k_hi - max(len(grow), n_widen, 1)          # the last split ends here
        return {"plan": plan, "a": a_top, "rho": float(rho), "leaves": leaves, "r_fin": r_fin, "free": free,
                "is_a": is_a, "n_widen": n_widen, "grow": grow, "k_f": k_f, "k_tree": k_f - plan["layers"],
                "specks": specks}
    # the top tier takes the density at its top layer, k_tree (which the closing's height decides); the closing is
    # planned on the top layer, so through the closing the cavity is made prismatic — the common part of its layers
    # there (a body narrowing to its top keeps a little more skin), with the allowed-step slope below: a few rounds
    rho_top = float(rho_cl[-1])
    for _ in range(6):
        cl = plan_closing(rho_top)
        if isinstance(cl, tuple):
            return unchanged(*cl)
        k_t = cl["k_tree"]
        zone_ks = range(max(k_lo, k_t + 1), k_hi + 1)
        c_int = shapely.intersection_all([C[kk] for kk in zone_ks]) if len(zone_ks) else C[k_hi]
        if c_int.is_empty or c_int.area <= AREA_EPS:
            return unchanged("the room inside the skin changes too much under the top to close it over a lattice",
                             "the room under the top changes too much to close it")
        if any(abs(C[kk].area - c_int.area) > AREA_EPS for kk in zone_ks):
            for kk in zone_ks:
                C[kk] = c_int
            for kk in range(min(k_t, k_hi - 1), k_lo - 1, -1):          # (top down: the allowed-step slope below)
                g = C[kk].intersection(C[kk + 1].buffer(gstep, quad_segs=8)) if not C[kk + 1].is_empty \
                    else Polygon()
                if g.equals(C[kk]):
                    break
                C[kk] = g
            for kk in range(k_lo, k_hi + 1):
                solid0[kk] = S[kk] if C[kk].is_empty else S[kk].difference(C[kk])
            wall_hi = solid0[k_hi]
            continue
        rho_k = float(rho_cl[min(nlat - 1, max(0, k_t - 1 - k_lo))])
        if abs(rho_k - rho_top) < 1e-12:
            break
        rho_top = rho_k
    plan, grow, k_tree = cl["plan"], cl["grow"], cl["k_tree"]
    specks = cl["specks"]
    r_leaf, r_fin = plan["r_leaf"], cl["r_fin"]
    leaves = cl["leaves"]
    n_ch = len(grow)
    if k_tree < k_lo:
        need = (k_hi - k_tree) * dz
        return unchanged(f"the room inside the skin is too short to close the top over a {cell} lattice (it takes "
                         f"≈ {need * 1000:.0f} µm of height at {rho_top:.0%}; there are "
                         f"{(k_hi - k_lo + 1) * dz * 1000:.0f} µm)",
                         f"too short to close the top over a lattice (needs ≈ {need * 1000:.0f} µm)")
    check()
    # ------------------------------------------------------------------ the lattice tiers, placed down from k_tree
    # (each tier takes the density at its top layer — the top one the closing's — so the graded map, which only falls
    # going up, is never exceeded below a tier boundary)
    tiers_spec = []
    top = k_tree
    while top > k_lo or not tiers_spec:
        rho_t = rho_top if not tiers_spec else float(rho_cl[min(nlat - 1, max(0, top - 1 - k_lo))])
        w = width(rho_t)
        a = w["a_mm"]
        x0, y0, nx_, ny_ = _grid_origin(U, a)
        levels, struts = tier_graph(cell, a, x0, y0, nx_, ny_)
        m = _level_layers(levels, struts, step)
        T = int(sum(m))
        tiers_spec.append({"k0": top - T, "k1": top, "a": a, "rho": rho_t, "w": w, "levels": levels,
                           "struts": struts, "m": list(m)})
        top -= T
        if top <= k_lo:
            break
    tiers_spec.reverse()
    drops = _Drops()
    tiers = []
    prev = None
    for t in tiers_spec:
        levels, struts, a = t["levels"], t["struts"], t["a"]
        snapped = 0
        if prev is not None and abs(a - prev["a"]) > 1e-12:
            # the width changes: this tier's struts start on the nearest node of the tier below
            top_pts = prev["levels"][-1]
            dist, idx = cKDTree(top_pts).query(levels[0])
            snapped = int(np.count_nonzero(dist > 1e-9))
            levels = [top_pts[idx]] + list(levels[1:])
        m = t["m"]
        K = np.cumsum([t["k0"]] + m)
        k_a, k_b = max(t["k0"], k_lo), min(t["k1"], k_tree)
        posts = np.unique(np.round(np.concatenate(levels), 9), axis=0)
        ks = np.arange(k_a, k_b + 1)
        for p in posts:                                   # the posts: one drop per layer, the floor to the top
            drops.add(ks, np.broadcast_to(p, (len(ks), 2)), drops.post(p), r_d, True)
        for l, i, j in struts:                            # the struts: one drop per layer strictly between their nodes
            ka, kb = int(K[l]), int(K[l + 1])
            kk = np.arange(max(ka + 1, k_a), min(kb - 1, k_b) + 1)
            if not len(kk):
                continue
            A_, B_ = levels[l][i], levels[l + 1][j]
            tt = ((kk - ka) / float(kb - ka))[:, None]
            cid_s = drops.col()
            drops.start[cid_s] = (float(A_[0]), float(A_[1]))
            drops.end[cid_s] = (float(B_[0]), float(B_[1]))
            drops.add(kk, A_[None, :] + (B_ - A_)[None, :] * tt, cid_s, r_d, False)
        tiers.append({"k0": t["k0"], "k1": t["k1"], "layers": int(t["k1"] - t["k0"]), "density_asked": t["rho"],
                      "a_um": a * 1000.0, "a_table_um": t["w"]["a_table_mm"] * 1000.0,
                      "periodic_density": t["w"]["realised"], "snapped_starts": snapped, "level_layers": list(m)})
        prev = dict(t, levels=levels)
    # ------------------------------------------------------------------ the closing: splits, then the leaf field
    P = np.unique(np.round(np.concatenate(prev["levels"]), 9), axis=0)
    ids = np.array([drops.post(p) for p in P], dtype=float)
    k = k_tree
    for kind, q, phi, m in plan["splits"]:
        dirs = _split_dirs(kind, phi) * (q / (2.0 * math.sqrt(2.0)))
        kk = np.arange(k + 1, k + m + 1)
        for p, cid in zip(P, ids):                        # the parent stands while its children lean away
            drops.add(kk, np.broadcast_to(p, (len(kk), 2)), cid, r_d, True)
        kids, kid_ids = [], []
        tt = (np.arange(1, m + 1) / float(m))[:, None]
        for p in P:
            for v in dirs:
                cid = drops.col()
                drops.start[cid] = (float(p[0]), float(p[1]))
                drops.add(kk, p[None, :] + v[None, :] * tt, cid, r_d, False)
                kids.append(p + v)
                kid_ids.append(cid)
        P, ids = np.array(kids), np.array(kid_ids, dtype=float)
        k += m
    k_leaf0 = k + 1
    kk_all = np.arange(k_leaf0, k_hi + 1)
    # v1.6 (work-package) the leaves: vertical; the B's stay sub-line, each A widens over the last n_widen layers by
    # LEAF_STEP_FACTOR × L of printed radius per layer to its cap (drawn = printed from one line up: the slicer gives
    # its column a drop size per layer, `slicer.classify._layer_radii`)
    gl_ = LEAF_STEP_FACTOR * delta
    n_wid = cl["n_widen"]
    j_w = np.arange(len(kk_all)) - (len(kk_all) - n_wid)  # 0 on the first widening layer
    r_b = plan["r_b"]
    fin = {(round(float(x) * 1e7), round(float(y) * 1e7)): float(r) for (x, y), r in zip(leaves, r_fin)}
    for p, cid in zip(P, ids):
        rf = fin.get((round(float(p[0]) * 1e7), round(float(p[1]) * 1e7)), r_d)
        rr = np.full(len(kk_all), r_d)
        if rf > r_b + 1e-12:
            # (the drawn disc's polygon reaches DISC_POLY_SCALE × its radius: that reach grows one step per layer, so the
            # first widened disc stays within one step of the one-line drop below — 300-LFP: 1.52 µm > 1.40 µm before)
            rr = np.where(j_w >= 0, np.minimum(rf, (r_b + gl_ * (j_w + 1)) / DISC_POLY_SCALE), r_d)
        drops.add(kk_all, np.broadcast_to(p, (len(kk_all), 2)), cid, rr, True)
    D = drops.array()
    check()
    # ------------------------------------------------------------------ clip to the cavity, balance, support
    # judged on what PRINTS (v1.6 work-package: `printed_radius`, M1 through D1; was ArcR + droplet / 2): a drop is kept while
    # its printed disc touches the cavity (a strut that meets the skin ends on it)
    keep = np.zeros(len(D), dtype=bool)
    Ki = D[:, 0].astype(int)
    RP = printed_radius(profile, D[:, 4])
    for kk in np.unique(Ki):
        sel = np.flatnonzero(Ki == kk)
        if C[kk].is_empty:
            continue
        keep[sel] = shapely.dwithin(shapely.points(D[sel, 1:3]), C[kk], RP[sel] * 0.999)
    tol = delta * (1 + 1e-6) + 1e-9
    n_unbal = n_unsup = 0
    for _ in range(3):
        before = int(keep.sum())
        kb = _balance(D[keep], solid0, APART_GAP_MM)
        idx = np.flatnonzero(keep)
        n_unbal += int(np.count_nonzero(~kb))
        keep[idx[~kb]] = False
        ks_ = _supported(D, keep, solid0, tol, r_p, check)
        n_unsup += int(np.count_nonzero(keep & ~ks_))
        keep = ks_
        if int(keep.sum()) == before:
            break
    D = D[keep]
    RP = RP[keep]
    Ki = D[:, 0].astype(int)
    starts = np.searchsorted(Ki, np.arange(n + 1))
    # ------------------------------------------------------------------ the sections, bottom to top
    new = list(S)
    lattice_part: dict = {}
    k_ch0 = k_hi - n_ch                                   # the walls grow on layers k_ch0 + 1 … k_hi
    # v1.6 (work-package): each drop's disc in the section — a strut leaving its post inside the post's round disc, one
    # leaving the skin widened in it first (`_section_discs`); RPS = what each drawn disc prints
    RS, n_blob, n_ramp, n_short = _section_discs(D, RP, drops.start, solid0, k_leaf0, apart_mm(profile, r_d),
                                                 APART_GAP_MM, drops.end, arrive_short_mm(profile, r_d))
    RPS = np.where(RS > 0.0, printed_radius(profile, np.maximum(RS, 1e-9)), 0.0)
    for kk in range(k_lo, k_hi + 1):
        poll()  # a stop point per unit: the user's stop only
        if kk % 50 == 0:
            check()
        if C[kk].is_empty:
            continue
        sol = solid0[kk]
        if n_ch and kk > k_ch0:                          # (overlapping the wall a hair: one polygon with it)
            sol = shapely.union_all([sol, grow[kk - k_ch0 - 1].buffer(GROW_OVERLAP_MM, quad_segs=4)
                                     .intersection(S[kk])])
        a_, b_ = starts[kk], starts[kk + 1]
        lat = Polygon()
        if b_ > a_:
            rs = RS[a_:b_]
            on = rs > 0.0                                # (0: drawn inside its post's disc)
            discs = shapely.buffer(shapely.points(D[a_:b_, 1:3][on]), rs[on] * DISC_POLY_SCALE,
                                   quad_segs=DISC_QUAD_SEGS)
            lat = shapely.union_all(discs)
        lattice_part[kk] = lat
        g = sol if lat.is_empty else shapely.union_all([sol, lat])
        new[kk] = _slicer_view(g, mt)[0]
    # ------------------------------------------------------------------ the numbers (ours)
    def printed(kk: int):                                 # v1.6 (work-package): each drop's printed disc (`printed_radius`)
        a_, b_ = starts[kk], starts[kk + 1]
        if b_ <= a_:
            return Polygon()
        on = RPS[a_:b_] > 0.0
        return shapely.union_all(shapely.buffer(shapely.points(D[a_:b_, 1:3][on]), RPS[a_:b_][on], quad_segs=8))
    shares, per_tier = [], []
    for t in tiers:
        sh = []
        ks_t = [kk for kk in range(max(t["k0"], k_lo), min(t["k1"], k_tree) + 1) if not C[kk].is_empty]
        for kk in ks_t[:: max(1, len(ks_t) // 40)]:
            Rk = _erode(C[kk], lw)
            if Rk.is_empty or Rk.area <= AREA_EPS:
                continue
            sh.append(float(printed(kk).intersection(Rk).area) / float(Rk.area))
        t["realised"] = float(np.mean(sh)) if sh else None
        t["layers_measured"] = len(sh)
        shares += sh
        per_tier.append(t)
    realised = float(np.mean(shares)) if shares else 0.0
    v0 = float(sum(g.area for g in S)) * dz
    v_design = float(sum(g.area for g in new)) * dz
    n_drops = len(D)
    lay = [kk for kk in range(k_lo, k_hi + 1) if kk in lattice_part]
    extra = 0.0
    if lay:
        smp = lay[:: max(1, len(lay) // 80)]
        extra = float(np.mean([float(printed(kk).difference(new[kk]).intersection(S[kk]).area) for kk in smp])) \
            * len(lay) * dz
    v_print = v_design + extra
    saved = 1.0 - v_print / v0 if v0 > 0 else 0.0
    a_um = per_tier[-1]["a_um"] if per_tier else 0.0
    asked_txt = (f"{float(density):.0%}".replace("%", " %") if not grade else
                 " / ".join(f"{t['density_asked'] * 100:.0f}" for t in per_tier) + " % asked by tier")
    rep.summary = (f"Lattice infill: {cell} cells {a_um:.0f} µm, {asked_txt.replace(' asked by tier', '')} asked → "
                   f"{realised * 100:.1f} % (ours); skin {nl} lines; material saved {saved * 100:.0f} % (ours)")
    n_posts = len(drops.post_ids)
    r_top_um = float(max(r_fin.max(), r_b)) * 1000.0 if len(r_fin) else r_b * 1000.0
    splits_txt = " then ".join(f"into {kind}" for kind, *_ in plan["splits"]) or "none (the posts are the leaves)"
    rep.details = [
        f"skin: {nl} lines ({skin_w * 1000:.0f} µm) on every layer, {nb} solid bottom and {nt} solid top layers "
        f"(one line width of height, at least {MIN_SOLID_LAYERS} [ASSUMED])",
        f"lattice: {cell} cells in layers {k_lo}–{k_tree}: a post on every node ({n_posts:,} posts, one drop per layer) "
        f"and struts {sd} drop(s) (a {2 * r_d * 1000:.0f} µm disc, printed ≈ {2 * r_p * 1000:.0f} µm across) at ≥ "
        f"{ang:.2f}° (≥ the critical angle {float(profile.critical_angle_deg):g}°)",
        "cell width: from the computed table's a/d, solved on the printed posts and struts so the realised density "
        "meets the asked one: " + "; ".join(f"tier {i + 1}: {t['a_um']:.0f} µm (table {t['a_table_um']:.0f} µm), "
                                            f"{t['density_asked'] * 100:.1f} % asked → "
                                            + (f"{t['realised'] * 100:.1f} %" if t['realised'] is not None else "–")
                                            for i, t in enumerate(per_tier[:6])) + " (ours)",
        f"struts meet each post from opposite sides on the same layer, so the slicer follows every post straight "
        f"through ({n_drops:,} drops); {n_unbal} strut drop(s) that would join a post from one side and {n_unsup} "
        "drop(s) with nothing below were left out",
        f"closing under the top (layers {k_tree + 1}–{k_hi}): the posts split {splits_txt} at the strut angle, to "
        f"leaves {plan['q_leaf'] * 1000:.0f} µm apart on a checkerboard: half stay one line, half widen to ≤ "
        f"{r_top_um * 2:.0f} µm across over the last {n_wid} layers, ≤ {gl_ * 1000:.2f} µm of printed radius per layer; "
        f"their printed drops carry the top skin (support counts a drop's printed disc below a section)"
        + (f"; where no leaf reaches (along the walls) the skin grows inward over the last "
                                    f"{n_ch} layers at ≤ {gstep * 1000:.2f} µm per layer" if n_ch else ""),
        f"material: {v0:.4f} → {v_print:.4f} mm³ printed (design {v_design:.4f} mm³): {saved * 100:.0f} % saved (ours)",
    ]
    if specks[0]:
        rep.details.append(f"{specks[0]} pocket(s) under the top the closing does not reach (round a one-line leaf by the "
                           f"wall): ≤ {specks[1] * 1000:.1f} µm deep, ≤ {specks[2] * 1e6:.0f} µm² — under the slicer's "
                           f"noise size; a WARN at most (allowed {delta * 1000:.2f} µm per layer; ours)")
    if filled_inner:
        rep.details.append(f"{filled_inner} layer(s) of room under an inner ceiling were left solid (nothing to close "
                           "on there)")
    if clamped:
        rep.details.append("the graded densities were lowered where a tier asked for more than the one below can "
                           "carry (self-supporting clamp)")
    if any(t["snapped_starts"] for t in per_tier):
        rep.details.append("where the cell width changes, the next tier's struts start on the nodes below")
    rep.warnings = sorted({f for w_ in cache.values() for f in (w_["table"].get("flags") or [])})
    rep.added_mm3 = max(0.0, v_design - v0)
    rep.removed_mm3 = max(0.0, v0 - v_design)
    info = {"cell": cell, "density_asked": float(density), "realised_density": realised, "tiers": per_tier,
            "skin_lines": nl, "skin_um": skin_w * 1000.0, "solid_bottom_layers": nb, "solid_top_layers": nt,
            "lattice_layers": [k_lo, k_hi], "lattice_body_layers": [k_lo, k_tree], "volume_mm3": v0,
            "volume_design_mm3": v_design, "volume_printed_mm3": v_print, "material_saved": saved,
            "dropped_unsupported": n_unsup, "dropped_unbalanced": n_unbal, "strut_angle_deg": ang,
            "strut_radius_um": r_d * 1000.0, "printed_strut_um": 2 * r_p * 1000.0, "clamped": clamped,
            "seconds": time.perf_counter() - t0, "grade": params["grade"], "posts": n_posts,
            "closing": {"layers": [k_tree + 1, k_hi], "splits": [[int(s[0]), s[1] * 1000.0] for s in plan["splits"]],
                        "leaf_pitch_um": plan["q_leaf"] * 1000.0, "leaf_um": r_leaf * 2000.0,
                        "widen_um": [r * 2000.0 for r in plan["radii"]], "chamfer_layers": n_ch,
                        "a_leaves": int(np.count_nonzero(r_fin > r_b + 1e-12)), "b_leaves":
                        int(np.count_nonzero(r_fin <= r_b + 1e-12)), "widen_layers": n_wid,
                        "leaf_a_max_um": r_top_um * 2.0, "residual_um": plan["residual"] * 1000.0,
                        "specks_left": int(specks[0]), "speck_depth_um": specks[1] * 1000.0,
                        "speck_area_um2": specks[2] * 1e6},
            "inner_ceiling_layers": filled_inner}
    if hsa_info is not None:
        info["hsa"] = hsa_info
    info["line"] = report_line(info)
    rep.params.update(cell_um=a_um, realised=realised, material_saved=saved)
    info.update(drops=n_drops, strut_drops_in_post_discs=n_blob, strut_drops_widened_in_skin=n_ramp,
                strut_drops_short_of_post=n_short)
    st = derive(stack, sections=new, op=OP_NAME, params=params)
    st.meta["infill"] = info
    return st, rep
# --------------------------------------------------------------------------- #
# the optimizer's extra candidate (module brief A2 "Wiring"; the parent places / defaults it)
# --------------------------------------------------------------------------- #
def parse_infill_spec(spec) -> Optional[tuple[str, float]]:
    """`optimize(infill=…)` / CLI `--infill CELL:DENSITY` → (cell, density share) or None (off). Accepts None / "off",
    True / "auto" (the default candidate: node, 15 %), "node:15", "diamond:0.2", ("x", 0.1), and (v1.3) the app's
    dict {"cell": "node", "density": 0.15, "skin_lines": 2} (`gui.infill_controls`; cell "off" = off)."""
    if spec in (None, False, "off", "none", ""):
        return None
    if spec is True or spec == "auto":
        return CANDIDATE_CELL, CANDIDATE_DENSITY
    if isinstance(spec, dict):
        if str(spec.get("cell", CANDIDATE_CELL)).strip().lower() in ("off", "none", ""):
            return None
        cell, d = spec.get("cell", CANDIDATE_CELL), spec.get("density", CANDIDATE_DENSITY)
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        cell, d = spec
    else:
        txt = str(spec)
        if ":" not in txt:
            raise ValueError(f"infill must be CELL:DENSITY, e.g. node:15 (got {txt!r})")
        cell, d = txt.split(":", 1)
    cell = str(cell).strip().lower()
    if cell == "bcc":
        cell = "node"
    if cell not in INFILL_CELLS:
        raise ValueError(f"infill cell must be one of {', '.join(INFILL_CELLS)} (got {cell!r})")
    try:
        d = float(str(d).strip().rstrip("%"))
    except ValueError:
        raise ValueError(f"infill density must be a number (got {d!r})") from None
    if d > 1.0:
        d /= 100.0                                       # "15" = 15 %
    lo, hi = DENSITY_LIMITS
    if not lo <= d <= hi:
        raise ValueError(f"infill density {d:.0%} is outside {lo:.0%}–{hi:.0%}")
    return cell, d


def infill_options(spec) -> Optional[dict]:
    """`parse_infill_spec` plus the skin: {"cell", "density", "skin_lines"} (skin from a dict spec, else the default),
    or None (off) (v1.3)."""
    cs = parse_infill_spec(spec)
    if cs is None:
        return None
    skin = DEFAULT_SKIN_LINES
    if isinstance(spec, dict) and spec.get("skin_lines") is not None:
        skin = int(spec["skin_lines"])
        if not 1 <= skin <= 50:
            raise ValueError(f"infill skin_lines must be 1–50 (got {skin})")
    return {"cell": cs[0], "density": cs[1], "skin_lines": skin}


def candidate_name(cell: str, density: float) -> str:
    """"Lattice infill (node, 15 %)"."""
    return f"Lattice infill ({cell}, {density * 100:.0f} %)"


def infill_candidate(base: SectionStack, profile, *, spec=True, intent: str = "solid", name: Optional[str] = None,
                     cancel=None, base_reports: Optional[list] = None):
    """The optimizer's extra candidate: *Fill with lattice* on `base` (a printable design: the best candidate, or the
    original when it prints), sliced, through the offer gate (`candidates.stl_gate`: as its STL reopens) and scored.
    Returns (Candidate | None, why-not | None). A body with no room for a cell inside its skin gives (None, why)."""
    from ..pipeline import slice_sections
    from .candidates import stl_gate
    from .contracts import Candidate
    from .metrics import compare
    from .repair import fail_layers
    opt = infill_options(spec)
    if opt is None:
        return None, None
    cell, dens = opt["cell"], opt["density"]
    cname = candidate_name(cell, dens)
    st, rep = fill_with_lattice(base, profile, cell=cell, density=dens, skin_lines=opt["skin_lines"], intent=intent,
                                cancel=cancel)
    inf = st.meta.get("infill") or {}
    if inf.get("skipped"):                               # (one line for the app; the full reason is in the log)
        log.info("lattice infill: %s", inf["skipped"])
        return None, f"Lattice infill: not offered — {inf.get('skipped_short') or inf['skipped']}"
    res = slice_sections(st, profile, name=name or base.name or "Infill", cancel=cancel)
    bad = fail_layers(res)
    if bad:
        return None, (f"Lattice infill: not offered — {len(bad)} layer(s) fail in its own slice (first at layer "
                      f"{bad[0]})")
    reps = list(base_reports or []) + [rep]
    st2, reps2, res2, skip = stl_gate(st, reps, res, profile, intent=intent, cancel=cancel, name=name)
    if skip is not None:
        return None, f"{cname}: not offered — {skip}"
    st2.meta["candidate"] = cname
    st2.meta["intent"] = intent
    m = compare(base, st2, profile=profile, result=res2)
    return Candidate(name=cname, intent=intent, ops=reps2, stack=st2, metrics=m, result=res2), None


__all__ = ["OP_NAME", "INFILL_CELLS", "clamp_self_supporting", "fill_with_lattice", "solve_cell_width",
           "periodic_density", "table_cell_width", "tier_graph", "strut_radii", "solid_layers_default",
           "parse_infill_spec", "infill_options", "candidate_name", "infill_candidate", "infill_density",
           "solve_infill_width", "closing_plan", "post_grid", "report_line"]
