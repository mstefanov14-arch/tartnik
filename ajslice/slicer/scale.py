"""
ajslice.slicer.scale — minimum printable scale (ours; v0.2, AREA test v0.4).

Question: what is the smallest UNIFORM scale factor s (applied to the mesh as loaded, in its own units = mm) at
which at least `survive_fraction` of the probed cross-section AREA is at least the min trace thick?

v0.4 (process rule: "a larger vase is fine — minimum wall thickness is the main constraint"): a contour no
longer counts whole as soon as ANY part of it passes the slicer's min-trace filter (the Sand dune vase at its v0.3
suggestion ×0.006 kept every wall although the wall was ~21 µm wide, 30 µm only at its widest spot).  Now the part of
a contour that is ≥ t thick is its morphological OPENING by a disc of diameter t: P ∘ B = (P ⊖ t/2) ⊕ t/2
(`buffer(−t/2).buffer(+t/2)`), and

    f(s) = Σ area((s·P) ∘ B_t) / Σ area(s·P) = Σ area(P ∘ B_{t/s}) / Σ area(P)        (scale-invariant form)

Method:
1. Slice the mesh as loaded at `n_probe_layers` evenly spaced relative heights z_i = z_min + (i + ½)/n · H, keeping
   EVERY contour (no filter).  Uniform scaling maps the section at relative height t of the scaled mesh onto the
   scaled section of the original, so one set of sections serves every scale.
2. f(s) needs one opening of every contour by radius r = t / (2s) (contours whose minimum-rotated-rectangle short side
   is ≤ 2r have an empty opening and are skipped).  An opening by a larger disc is contained in the opening by a smaller
   one (granulometry), so f is non-decreasing in s.
3. The threshold s* (smallest s with f(s) ≥ target) is bracketed within a factor 2, starting where the contours'
   area-weighted median mean width (2A/P) equals the min trace and halving / doubling, then found by bisection in
   log s (OPEN_BISECT steps: relative resolution ≈ 0.07 %); the reported `scale` is s* × (1 + 0.5 %).  Contours are
   simplified by r × OPEN_SIMPLIFY_REL before each opening, and a contour repeated at several probe levels (a
   prismatic part) is opened once and weighted by its count (speed).  `curve` = every evaluated (s, f(s)) plus a coarse
   geometric grid, made non-decreasing against buffer noise.
4. 100 % is reached only as r → 0 by a polygon with convex corners (an opening rounds them: a square of side a
   loses (4 − π)·r²); the target is reported as not reached when OPEN_MAX_STEPS doublings do not get there.

Hand oracle (tests): a square prism of side a and a slab of width w: the square's surviving share is
1 − (4 − π)·r²/a² for r ≤ a/2 (0 above), the slab's ≈ 1 for w > 2r (0 below).

Limits (stated in every report's notes):
* only the probed z-levels are examined — a thin feature between two probes is missed (raise `n_probe_layers`); the
  fraction is AREA-weighted, so many tiny contours weigh little;
* thickness is the only criterion — overhang and lean ANGLES are scale-invariant (scaling never fixes them),
  clearance and classification (strut / wall / fill) are not considered;
* the layer height does not enter (it changes how many layers there are, not which areas survive);
* uniform scaling only; the answer is relative to the mesh as loaded (`source_height_mm` = its Z extent).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
import trimesh

from ..model import ProcessProfile
from .slice import polygon_mrr_dims, section_polygons

log = logging.getLogger(__name__)

SCALE_MARGIN = 0.005      # reported scale = threshold × (1 + margin)
_MIC_REL_TOL = 1e-3       # inscribed-circle tolerance for compact contours, relative to w_mrr
_BISECT_STEPS = 14        # erosion bisection steps for elongated contours (resolution w_mrr / 2^15)
_COMPACT_ASPECT = 3.0     # MRR long / short ≤ this → inscribed circle, else erosion bisection


@dataclass
class ScaleReport:
    scale: Optional[float]                    # smallest uniform scale meeting the target (None = not reached)
    height_mm: Optional[float]                # resulting Z extent = scale × source_height_mm
    survive_fraction: float                   # the target fraction that was asked for
    curve: list[tuple[float, float]] = field(default_factory=list)   # (scale, surviving area fraction)
    notes: list[str] = field(default_factory=list)
    threshold_scale: Optional[float] = None   # exact step location s* (scale = s* × 1.005)
    achieved_fraction: Optional[float] = None  # f(scale)
    fraction_at_scale_1: Optional[float] = None
    source_height_mm: float = 0.0
    n_probe_layers: int = 0
    n_contours: int = 0
    min_trace_um: float = 0.0

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "scale", "height_mm", "survive_fraction", "threshold_scale", "achieved_fraction",
            "fraction_at_scale_1", "source_height_mm", "n_probe_layers", "n_contours", "min_trace_um",
            "curve", "notes")}


def _is_thin(p, r: float) -> bool:
    """The slicer's erosion test (`slice.is_thinner_than(p, 2r)`), inlined."""
    if r <= 0:
        return False
    core = p.buffer(-r)
    return core.is_empty or core.area <= 1e-6 * p.area


def _critical_half_width(p, w_mrr: float) -> float:
    """Erosion radius r* at which `_is_thin(p, r*)` turns true: bisection on [0, w_mrr/2]."""
    lo, hi = 0.0, w_mrr / 2.0 * 1.000001
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        if _is_thin(p, mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _critical_widths(polys) -> tuple[np.ndarray, np.ndarray]:
    """(area, effective width = min(MRR short side, critical erosion width)) per polygon, mm."""
    if not polys:
        return np.zeros(0), np.zeros(0)
    arr = np.array(polys, dtype=object)
    areas = shapely.area(arr)
    dims = np.array([polygon_mrr_dims(p) for p in polys])
    w_mrr, l_mrr = dims[:, 0], dims[:, 1]
    compact = l_mrr <= _COMPACT_ASPECT * w_mrr
    w_er = np.zeros(len(polys))
    if compact.any():
        tol = np.maximum(w_mrr[compact] * _MIC_REL_TOL, 1e-12)
        if hasattr(shapely, "maximum_inscribed_circle"):
            w_er[compact] = 2.0 * shapely.length(shapely.maximum_inscribed_circle(arr[compact], tol))
        else:                                # pragma: no cover - shapely 2.0
            from shapely.ops import polylabel
            w_er[compact] = [2.0 * p.boundary.distance(polylabel(p, t)) for p, t in zip(arr[compact], tol)]
    for i in np.nonzero(~compact)[0]:
        w_er[i] = 2.0 * _critical_half_width(polys[i], w_mrr[i])
    return np.asarray(areas, dtype=float), np.minimum(w_mrr, w_er)


OPEN_QUAD_SEGS = 16       # buffer quadrant segments of the openings (a rounded corner's area to 0.6 % — 4 segments
                          # overstated a square's (4 − π)·r² corner loss by 9 %, i.e. its threshold by 4.6 %)
OPEN_BISECT = 10          # log-bisection steps after the ×2 bracket (relative resolution 2^-10 of ×2 ≈ 0.07 %)
OPEN_MAX_STEPS = 40       # bracket expansion steps (×2 each) before the target is declared unreachable
OPEN_SIMPLIFY_REL = 0.002  # contours simplified by r × this before the opening (speed: a 4,600-vertex contour near
                           # its threshold took ~1.5 s per pass; 0.01 biased the test plate's threshold by 1.7 %,
                           # 0.002 matches no simplification on the five test models)
CURVE_POINTS = 6          # extra geometric grid points of the reported curve


class _OpenedArea:
    """f(s) = Σ area(P ∘ B_{t/s}) / Σ area(P) over the probed contours (cached per s)."""

    def __init__(self, polys, t: float):
        arr = np.array(polys, dtype=object)
        area = np.asarray(shapely.area(arr), dtype=float)
        # the same contour at several probe levels (prismatic parts: every level) is opened once and weighted by its
        # count — key: area and perimeter to 9 significant digits, bounds to 1e-9 of the part size, hole count
        # (identical up to the sliding collinear vertices of a triangulated vertical wall)
        per = np.asarray(shapely.length(arr), dtype=float)
        bnd = np.asarray(shapely.bounds(arr), dtype=float)
        nh = np.asarray(shapely.get_num_interior_rings(arr))
        keys: dict = {}
        first, weight = [], []
        q = 1e-9 * (float(np.abs(bnd).max()) if len(bnd) else 1.0)       # bounds resolution: 1e-9 of the part size
        for i in range(len(polys)):
            key = (float(f"{area[i]:.9g}"), float(f"{per[i]:.9g}"), *np.round(bnd[i] / q).astype(np.int64).tolist(),
                   int(nh[i]))
            j = keys.get(key)
            if j is None:
                keys[key] = len(first)
                first.append(i)
                weight.append(1.0)
            else:
                weight[j] += 1.0
        self.arr = arr[first] if first else arr
        self.weight = np.asarray(weight, dtype=float)
        self.area = area[first] * self.weight if first else area
        self.total = float(self.area.sum())
        self.n_unique = len(first)
        self.short = np.array([polygon_mrr_dims(p)[0] for p in self.arr]) if first else np.zeros(0)
        self.t = t
        self.cache: dict[float, float] = {}

    def __call__(self, s: float) -> float:
        s = float(s)
        if s in self.cache:
            return self.cache[s]
        r = self.t / (2.0 * s)
        act = self.short > 2.0 * r
        f = 0.0
        if act.any() and self.total > 0:
            g = shapely.simplify(self.arr[act], r * OPEN_SIMPLIFY_REL, preserve_topology=True)
            e = shapely.buffer(g, -r, quad_segs=OPEN_QUAD_SEGS)
            o = shapely.buffer(e, r, quad_segs=OPEN_QUAD_SEGS)
            f = float((np.asarray(shapely.area(o), dtype=float) * self.weight[act]).sum() / self.total)
        self.cache[s] = min(f, 1.0)
        return self.cache[s]


# --------------------------------------------------------------------------- #
# v1.5 (S3, process rule: a "Design-optimized" size "for retaining the whole geometry with a larger
# footprint"): the smallest footprint at which the whole geometry prints AS DESIGNED — every bar at least one line
# (the line width at that layer count) and every gap at least the clearance (`clearance_at(n)`), part by part
# --------------------------------------------------------------------------- #
#: a part (a body of the top view) smaller than this share of the probed area is left out of the as-designed search
#: as meshing noise, and named in the notes [ASSUMED]
BODY_MIN_SHARE = 0.005


@dataclass
class DesignedScaleReport:
    """`min_printable_scale(..., as_designed=True)`: ``scale`` = the smallest uniform XY scale (× the mesh as loaded)
    at which every part keeps ≥ `survive_fraction` of its bar area at least one line wide and of its gap area at least
    the clearance wide (None = not reached); ``bar_scale`` / ``gap_scale`` = what each test alone needs (the whole set);
    ``bodies`` = per part {"index", "area_share", "bounds_mm" (as loaded), "bar_scale", "gap_scale", "scale"};
    ``limit`` = "bars" | "gaps" (what sets the answer) and ``limit_body`` (its index); ``n_layers`` / ``line_um`` /
    ``clearance_um`` = the layer count at the answer and the line and clearance used there."""
    scale: Optional[float]
    survive_fraction: float
    bar_scale: Optional[float] = None
    gap_scale: Optional[float] = None
    bodies: list = field(default_factory=list)
    limit: str = ""
    limit_body: Optional[int] = None
    n_layers: Optional[int] = None
    line_um: Optional[float] = None
    clearance_um: Optional[float] = None
    source_extents_mm: tuple = (0.0, 0.0, 0.0)
    z_extent_mm: Optional[float] = None
    n_probe_layers: int = 0
    skipped_bodies: int = 0
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "scale", "survive_fraction", "bar_scale", "gap_scale", "bodies", "limit", "limit_body", "n_layers",
            "line_um", "clearance_um", "source_extents_mm", "z_extent_mm", "n_probe_layers", "skipped_bodies", "notes")}


class _Opened:
    """Like `_OpenedArea`, with the disc width given per call: share(s, t) = Σ area(P ∘ B_{t/s}) / Σ area(P)."""

    def __init__(self, polys) -> None:
        polys = [p for p in polys if p is not None and not p.is_empty and p.area > 0]
        # the same contour at several probe levels (a prismatic part: every level) is opened once and weighted by its
        # count — the key `_OpenedArea` uses (area, perimeter, bounds, holes); the coasters took 262 s without it
        arr = np.array(polys, dtype=object)
        area = np.asarray(shapely.area(arr), dtype=float) if polys else np.zeros(0)
        first: list = []
        weight: list = []
        if polys:
            per = np.asarray(shapely.length(arr), dtype=float)
            bnd = np.asarray(shapely.bounds(arr), dtype=float)
            nh = np.asarray(shapely.get_num_interior_rings(arr))
            q = 1e-9 * (float(np.abs(bnd).max()) or 1.0)
            keys: dict = {}
            for i in range(len(polys)):
                key = (float(f"{area[i]:.9g}"), float(f"{per[i]:.9g}"), *np.round(bnd[i] / q).astype(np.int64).tolist(),
                       int(nh[i]))
                j = keys.get(key)
                if j is None:
                    keys[key] = len(first)
                    first.append(i)
                    weight.append(1.0)
                else:
                    weight[j] += 1.0
        self.arr = arr[first] if first else arr
        self.weight = np.asarray(weight, dtype=float)
        self.area = area[first] * self.weight if first else area
        self.total = float(self.area.sum())
        self.short = np.array([polygon_mrr_dims(p)[0] for p in self.arr]) if first else np.zeros(0)
        self.cache: dict = {}

    def share(self, s: float, t: float) -> float:
        if self.total <= 0:
            return 1.0                                  # nothing to keep open / thick: nothing fails
        key = (float(s), float(t))
        if key in self.cache:
            return self.cache[key]
        r = float(t) / (2.0 * float(s))
        act = self.short > 2.0 * r
        f = 0.0
        if act.any():
            g = shapely.simplify(self.arr[act], r * OPEN_SIMPLIFY_REL, preserve_topology=True)
            o = shapely.buffer(shapely.buffer(g, -r, quad_segs=OPEN_QUAD_SEGS), r, quad_segs=OPEN_QUAD_SEGS)
            f = float((np.asarray(shapely.area(o), dtype=float) * self.weight[act]).sum() / self.total)
        self.cache[key] = min(f, 1.0)
        return self.cache[key]


def _bodies_of(levels: list) -> tuple[list, list]:
    """The parts of the top view (connected pieces of the union of every probed contour) and, per probed level, each
    contour's part index: ([part geometry], [[(polygon, part index), …] per level])."""
    allp = [p for lv in levels for p in lv]
    if not allp:
        return [], [[] for _ in levels]
    distinct: dict = {}                                 # (a prismatic part repeats at every level: unite it once)
    for p in allp:
        distinct.setdefault((float(f"{p.area:.9g}"), float(f"{p.length:.9g}"), *(round(v, 9) for v in p.bounds)), p)
    u = shapely.union_all(np.array(list(distinct.values()), dtype=object))
    parts = [g for g in shapely.get_parts(u) if not g.is_empty]
    tree = shapely.STRtree(np.array(parts, dtype=object))
    out = []
    for lv in levels:
        row = []
        for p in lv:
            hit = tree.query(p.representative_point(), predicate="intersects")
            row.append((p, int(hit[0]) if len(hit) else int(tree.nearest(p.representative_point()))))
        out.append(row)
    return parts, out


def _smallest(pred, s0: float, s_floor: float) -> Optional[float]:
    """The smallest s with pred(s) True (pred non-decreasing): ×2 bracket from s0, then OPEN_BISECT log-bisection
    steps; None when OPEN_MAX_STEPS doublings do not reach it."""
    s0 = max(float(s0), float(s_floor) * (1 + 1e-9), 1e-12)
    if pred(s0):
        s_b = s0
        s_a = s0
        for _ in range(OPEN_MAX_STEPS):
            s_a = s_b / 2.0
            if s_a <= s_floor or not pred(s_a):
                s_a = max(s_a, s_floor)
                break
            s_b = s_a
    else:
        s_a = s0
        s_b = None
        for _ in range(OPEN_MAX_STEPS):
            if pred(s_a * 2.0):
                s_b = s_a * 2.0
                break
            s_a *= 2.0
        if s_b is None:
            return None
    if s_a <= 0:
        return float(s_b)
    for _ in range(OPEN_BISECT):
        mid = math.sqrt(s_a * s_b)
        if pred(mid):
            s_b = mid
        else:
            s_a = mid
    return float(s_b)


def min_designed_scale(mesh: trimesh.Trimesh, profile: ProcessProfile, *, survive_fraction: float = 0.95,
                       n_probe_layers: int = 40, z_extent_mm: Optional[float] = None,
                       min_body_share: float = BODY_MIN_SHARE) -> DesignedScaleReport:
    """v1.5 (S3): the smallest uniform XY scale at which the whole geometry prints as designed (module section above):
    for every part of the top view, ≥ `survive_fraction` of its probed bar area is at least one line wide
    (`profile.line_width_at_um(n)`) and ≥ `survive_fraction` of its gap area — the space inside each probed level's
    hull of the part, holes and slits — is at least the clearance wide (`profile.clearance_at_um(n)`), both as
    openings by a disc (the area test of `min_printable_scale`).  ``n`` = the part's layer count at that size: the
    height scales with X / Y, unless ``z_extent_mm`` fixes it (*Scale height separately*).  The reported scale carries
    the `SCALE_MARGIN`.  Limits: the probed levels only; area-weighted within a part (a thin bar under 1 − survive of
    its part's area is not caught — the check slice is); angles are scale-invariant and are not part of it."""
    if not (0.0 < survive_fraction <= 1.0):
        raise ValueError("survive_fraction must be in (0, 1]")
    if n_probe_layers < 1:
        raise ValueError("n_probe_layers must be ≥ 1")
    rep = DesignedScaleReport(scale=None, survive_fraction=float(survive_fraction), n_probe_layers=int(n_probe_layers),
                              z_extent_mm=None if z_extent_mm is None else float(z_extent_mm))
    if mesh is None or len(getattr(mesh, "faces", [])) == 0:
        rep.notes.append("empty mesh: nothing to scale")
        return rep
    lo_z, hi_z = (float(v) for v in mesh.bounds[:, 2])
    H = hi_z - lo_z
    rep.source_extents_mm = tuple(float(v) for v in mesh.extents)
    if not H > 0:
        rep.notes.append("zero-height mesh: no cross sections to probe")
        return rep
    lh = float(profile.layer_height_mm)

    def n_at(s: float) -> int:
        h = float(z_extent_mm) if z_extent_mm is not None else H * float(s)
        return max(1, int(round(h / lh))) if lh > 0 else 1

    def line_mm(s: float) -> float:
        return float(profile.line_width_at_um(n_at(s))) / 1000.0

    def gap_mm(s: float) -> float:
        return float(profile.clearance_at_um(n_at(s))) / 1000.0
    zs = lo_z + (np.arange(n_probe_layers) + 0.5) / n_probe_layers * H
    levels = [[p for p in kept if p.area > 0 and polygon_mrr_dims(p)[0] > 0]
              for kept, _ in section_polygons(mesh, zs, min_trace_mm=0.0)]
    parts, tagged = _bodies_of(levels)
    if not parts:
        rep.notes.append("no closed contours at the probe levels (open or degenerate mesh)")
        return rep
    total = float(sum(p.area for lv in levels for p in lv)) or 1.0
    target = float(survive_fraction) - 1e-12
    per = []
    for b in range(len(parts)):
        mine = [[p for p, i in row if i == b] for row in tagged]
        bars = [p for row in mine for p in row]
        share = float(sum(p.area for p in bars)) / total
        if share < float(min_body_share):
            rep.skipped_bodies += 1
            continue
        gaps = []
        seen: dict = {}                                 # a level the same as one before: its gaps once more (weights)
        for row in mine:
            if not row:
                continue
            key = tuple(sorted((float(f"{p.area:.9g}"), float(f"{p.length:.9g}"),
                                *(round(v, 9) for v in p.bounds)) for p in row))
            if key not in seen:
                u = shapely.union_all(np.array(row, dtype=object))
                neg = u.convex_hull.difference(u)
                seen[key] = [g for g in shapely.get_parts(neg) if g.area > 0 and polygon_mrr_dims(g)[0] > 0]
            gaps += seen[key]
        fb, fg = _Opened(bars), _Opened(gaps)
        s_floor = 0.0
        w_short = float(fb.short.max()) if len(fb.short) else 0.0
        s0 = line_mm(1.0) / max(w_short, 1e-12)
        sb = _smallest(lambda s: fb.share(s, line_mm(s)) >= target, s0, s_floor)
        if fg.total > 0:
            g_short = float(fg.short.max())
            sg = _smallest(lambda s: fg.share(s, gap_mm(s)) >= target, gap_mm(1.0) / max(g_short, 1e-12), s_floor)
        else:
            sg = 0.0
        x0, y0, x1, y1 = parts[b].bounds
        rec = {"index": b, "area_share": share, "bounds_mm": (x0, y0, x1, y1),
               "bar_scale": None if sb is None else sb * (1.0 + SCALE_MARGIN),
               "gap_scale": None if sg is None else (sg * (1.0 + SCALE_MARGIN) if sg > 0 else 0.0)}
        rec["scale"] = None if (rec["bar_scale"] is None or rec["gap_scale"] is None) else \
            max(rec["bar_scale"], rec["gap_scale"])
        per.append(rec)
    rep.bodies = per
    if rep.skipped_bodies:
        rep.notes.append(f"{rep.skipped_bodies} part(s) under {min_body_share:.1%} of the probed area left out "
                         "(meshing noise) [ASSUMED]")
    if not per or any(r["scale"] is None for r in per):
        rep.notes.append("a part never keeps its bars or gaps within the probed scales")
        return rep
    rep.bar_scale = max(r["bar_scale"] for r in per)
    rep.gap_scale = max(r["gap_scale"] for r in per)
    top = max(per, key=lambda r: r["scale"])
    rep.scale = float(top["scale"])
    rep.limit = "gaps" if top["gap_scale"] >= top["bar_scale"] else "bars"
    rep.limit_body = int(top["index"])
    rep.n_layers = n_at(rep.scale)
    rep.line_um = line_mm(rep.scale) * 1000.0
    rep.clearance_um = gap_mm(rep.scale) * 1000.0
    rep.notes.append(f"{len(per)} part(s); at ×{rep.scale:.4g} ({rep.n_layers} layers) every part keeps "
                     f"≥ {survive_fraction:.0%} of its bars ≥ {rep.line_um:.0f} µm (one line) and of its gaps "
                     f"≥ {rep.clearance_um:.0f} µm (the clearance); set by part {rep.limit_body + 1}'s {rep.limit}")
    return rep


def designed_layer_check(sections, profile: ProcessProfile, n_layers: Optional[int] = None, *,
                         survive_fraction: float = 0.95) -> dict:
    """v1.5 (S3): the as-designed test on every layer of a design at its size (the check slice's layers, not probes):
    each piece of a layer (a polygon with its holes) keeps ≥ `survive_fraction` of its area at least one line wide and
    ≥ `survive_fraction` of its gap area (its hull less itself) at least the clearance wide — {"bars": [layers where
    a piece does not], "gaps": [...], "line_um", "clearance_um"}.  Pieces under `BODY_MIN_SHARE` of their layer's area
    are left out (noise)."""
    n = int(n_layers if n_layers is not None else len(sections))
    line = float(profile.line_width_at_um(max(1, n))) / 1000.0
    gap = float(profile.clearance_at_um(max(1, n))) / 1000.0
    target = float(survive_fraction) - 1e-12
    out: dict = {"bars": [], "gaps": [], "line_um": line * 1000.0, "clearance_um": gap * 1000.0}
    cache: dict = {}
    for k, g in enumerate(sections):
        if g is None or g.is_empty:
            continue
        key = g.wkb
        if key in cache:
            bad_b, bad_g = cache[key]
        else:
            pieces = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0]
            tot = sum(p.area for p in pieces) or 1.0
            bad_b = bad_g = False
            for p in pieces:
                if p.area < BODY_MIN_SHARE * tot:
                    continue
                if not bad_b and _Opened([p]).share(1.0, line) < target:
                    bad_b = True
                if not bad_g:
                    neg = [q for q in shapely.get_parts(p.convex_hull.difference(p)) if q.area > 0]
                    if neg and _Opened(neg).share(1.0, gap) < target:
                        bad_g = True
                if bad_b and bad_g:
                    break
            cache[key] = (bad_b, bad_g)
        if bad_b:
            out["bars"].append(k)
        if bad_g:
            out["gaps"].append(k)
    return out


def min_printable_scale(mesh: trimesh.Trimesh, profile: ProcessProfile, *, survive_fraction: float = 0.95,
                        n_probe_layers: int = 40,
                        scale_bounds: Optional[tuple[float, float]] = None, as_designed: bool = False,
                        z_extent_mm: Optional[float] = None):
    """Smallest uniform scale at which ≥ `survive_fraction` of the probed contour AREA is at least the min trace
    (`profile.min_trace_mm`) thick — the area of each contour's opening by the min trace (v0.4, process rule
    23:44).  Method and limits: module docstring.

    `scale_bounds = (lo, hi)` restricts the answer: if the threshold is below `lo`, `lo` is returned
    (already sufficient there); if above `hi`, `scale` is None and the notes say what `hi` achieves.
    Never raises on a degenerate mesh — returns `scale=None` with a note.

    v1.5 (S3): ``as_designed=True`` asks for more than the min trace — every bar at least one line (the line width at
    that layer count) and every gap at least the clearance, part by part (`min_designed_scale`, a
    `DesignedScaleReport`; ``z_extent_mm`` fixes the height when it is scaled separately).
    """
    if as_designed:
        return min_designed_scale(mesh, profile, survive_fraction=survive_fraction, n_probe_layers=n_probe_layers,
                                  z_extent_mm=z_extent_mm)
    if not (0.0 < survive_fraction <= 1.0):
        raise ValueError("survive_fraction must be in (0, 1]")
    if n_probe_layers < 1:
        raise ValueError("n_probe_layers must be ≥ 1")
    t = float(profile.min_trace_mm)
    rep = ScaleReport(scale=None, height_mm=None, survive_fraction=float(survive_fraction),
                      n_probe_layers=int(n_probe_layers), min_trace_um=float(profile.min_trace_um))
    method = (f"method: {n_probe_layers} probe z-levels at relative heights (i+0.5)/{n_probe_layers}; surviving "
              "fraction f(s) = share of the contour AREA that is at least the min trace thick at scale s (opening "
              "of every contour by a disc of the min trace, process rule); f is non-decreasing in s; "
              "threshold by doubling + log bisection")
    limits = ("limits: only the probed levels are examined; area-weighted; wall thickness only — overhang / "
              "lean angles are scale-invariant and are NOT fixed by scaling; clearance and strut/wall/fill "
              "classification not considered; layer height not involved; uniform scaling of the mesh as loaded")
    if mesh is None or len(getattr(mesh, "faces", [])) == 0:
        rep.notes += ["empty mesh: nothing to scale", method, limits]
        return rep
    lo_z, hi_z = (float(v) for v in mesh.bounds[:, 2])
    H = hi_z - lo_z
    rep.source_height_mm = H
    if not H > 0:
        rep.notes += ["zero-height mesh: no cross sections to probe", method, limits]
        return rep
    if t <= 0:
        rep.scale, rep.threshold_scale, rep.height_mm = 1.0, 0.0, H
        rep.achieved_fraction = rep.fraction_at_scale_1 = 1.0
        rep.notes += ["min trace is 0: every contour survives at any scale", method, limits]
        return rep
    zs = lo_z + (np.arange(n_probe_layers) + 0.5) / n_probe_layers * H
    polys = [p for kept, _ in section_polygons(mesh, zs, min_trace_mm=0.0) for p in kept]
    polys = [p for p in polys if p.area > 0 and polygon_mrr_dims(p)[0] > 0]
    rep.n_contours = int(len(polys))
    if rep.n_contours == 0:
        rep.notes += ["no closed contours at the probe levels (open or degenerate mesh)", method, limits]
        return rep
    f = _OpenedArea(polys, t)
    target = float(survive_fraction) - 1e-12
    # bracket [s_a, s_b = 2 s_a] with f(s_a) < target ≤ f(s_b), starting at the area-weighted median of the
    # contours' mean widths (2A/P) — where the walls become min-trace thick
    w_mean = 2.0 * (f.area / f.weight) / np.maximum(np.asarray(shapely.length(f.arr), dtype=float), 1e-30)
    o = np.argsort(w_mean)
    w_med = float(w_mean[o][np.searchsorted(np.cumsum(f.area[o]) / f.total, 0.5)])
    s_floor = t / float(f.short.max())                # at or below: every opening is empty (f = 0)
    s0 = max(t / max(w_med, 1e-30), s_floor)
    reached = False
    if f(s0) >= target:
        s_b = s0
        for _ in range(OPEN_MAX_STEPS):
            s_a = s_b / 2.0
            if s_a <= s_floor or f(s_a) < target:
                reached = True
                s_a = max(s_a, s_floor)
                break
            s_b = s_a
    else:
        s_a = s0
        for _ in range(OPEN_MAX_STEPS):
            s_b = s_a * 2.0
            if f(s_b) >= target:
                reached = True
                break
            s_a = s_b
    rep.fraction_at_scale_1 = f(1.0)
    if reached:
        for _ in range(OPEN_BISECT):
            mid = math.sqrt(s_a * s_b)
            if f(mid) >= target:
                s_b = mid
            else:
                s_a = mid
        s_star = float(s_b)
        rep.threshold_scale = s_star
        scale = s_star * (1.0 + SCALE_MARGIN)
    else:
        s_star, scale = None, None
        s_b = s_a
        rep.notes.append(f"target {survive_fraction:.0%} not reached up to scale {s_b:.4g} (f = {f(s_b):.4f}): an "
                         "opening rounds every convex corner, so 100 % is reached only as the radius goes to 0")
    lo_b, hi_b = (scale_bounds if scale_bounds is not None else (None, None))
    if scale is not None and lo_b is not None and scale < lo_b:
        rep.notes.append(f"threshold {s_star:.4g} is below the lower bound {lo_b:g}: the lower bound already "
                         f"meets the target")
        scale = float(lo_b)
    if scale is not None and hi_b is not None and scale > hi_b:
        rep.notes.append(f"target not reached within the upper bound {hi_b:g}: f({hi_b:g}) = {f(hi_b):.3f} "
                         f"(threshold would be {s_star:.4g})")
        rep.scale = None
    elif scale is not None:
        rep.scale = float(scale)
        rep.height_mm = float(scale * H)
        rep.achieved_fraction = f(scale)
    g_lo = t / float(f.short.max()) / 2.0
    g_hi = max(s_b, 1.0) * 2.0
    if scale_bounds is not None:
        g_lo, g_hi = max(g_lo, float(scale_bounds[0])), min(g_hi, float(scale_bounds[1]))
    if g_hi > g_lo > 0:
        for g in np.geomspace(g_lo, g_hi, CURVE_POINTS):
            f(float(g))
        rep.curve = [(float(k), float(v)) for k, v in sorted(f.cache.items()) if g_lo <= k <= g_hi]
        # numerical noise of the polygon buffers must not make the reported curve go backwards
        run = 0.0
        rep.curve = [(k, (run := max(run, v))) for k, v in rep.curve]
    rep.notes.append(f"{rep.n_contours} contours probed; at scale 1 (as loaded, {H*1000:.1f} µm tall) "
                     f"{rep.fraction_at_scale_1:.1%} of the contour area is at least the "
                     f"{profile.min_trace_um:g} µm min trace thick")
    if rep.scale is not None:
        rep.notes.append(f"≥ {survive_fraction:.0%} of the area is thick enough above scale {s_star:.4g}; reported "
                         f"{rep.scale:.4g} (+{SCALE_MARGIN:.1%} margin) → height {rep.height_mm*1000:.1f} µm")
    rep.notes += [method, limits]
    log.info("min printable scale: %s", rep.notes[-3] if len(rep.notes) >= 3 else rep.notes)
    return rep
