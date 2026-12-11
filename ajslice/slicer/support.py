"""
ajslice.slicer.support — R2 (process rule): "ANY angular build will require the pillar droplet
spacing and design, so if we were to make a bowl, it'd need to be within the spacing".

v0.4 (2026-10-24, module): the verdict comes from the CROSS-SECTIONS, not from how the paths are routed.
user/process simple models (a cable holder, a vase) failed on layers whose section did not change at all: v0.3 measured
the new wall CENTRELINE against the old one, and the medial-axis path cover was routed differently from layer to
layer (e.g. "deposit reaches ≈66.88 µm beyond its support" on an unchanged 16 µm wall).  Now:

    allowed step  L = dz / tan(critical)              (dz = z_k − z_{k−1}: the user's layer-height ESTIMATE)
    overhang      O_k = section_k − (section_{k−1} ⊕ disc(L)) − in-column strut sections
    spot          one connected part of O_k; protrusion = the largest distance it reaches from section_{k−1}
                  (boundary samples every L/40 + an interior grid, refined; exact at polygon vertices), implied
                  slope = atan(dz / protrusion) (ours); edge = the length of section_k's outline inside the spot

`section_k` = the union of layer k's DESIGN polygons (the sliced contours that survived the min-trace filter: what
the plan prints).  A layer with deposits but no design polygons (a hand-built plan) uses the deposit footprints
(beads of the printed line width `ProcessProfile.line_width_mm`, drops of ArcR) instead.  Routing changes of the
deposit itself are never a FAIL.
Columns keep their ANGLE rule: a strut section continuing a column (every drop after its first) is left out of
O_k (ANGLE / OVERLAP judge it); a column's FIRST drop is a section like any other (a strut that starts on a pad
is supported, one that starts in mid-air or widens too fast is not).  Layer 0 (on the substrate) is excluded.
v1.3 (process rule, the one support change, design rule): the layer below's support region is its section ∪ the
PRINTED discs of its column drops — every column centre on layer k−1 (the struts the classifier makes from the sections
and explicit plan columns), a disc of ArcR + droplet / 2 as `slicer.widen` draws a drop's footprint — with the same
allowed step as any section.  Nothing else changes: a section over empty space FAILs exactly as before, and the
triangle's base (section_{k−w}) is still the section alone.
v1.6 (work-package, review F1 / F7, user/process D5 of 2026-11-10): the check measures what prints.
  * The sections it compares are all of one kind: layer k's, layer k−1's and every window layer's section is the
    design polygons ∪ the PRINTED disc of each of that layer's drops (`model.printed_arc_radius_mm`: stroke / 2 + ArcR −
    droplet / 2, the v1.6 drop model).  Before, layer k counted its design polygon (≈ ArcR) against the printed disc
    below, so a pillar head whose drop prints 15 µm wider than the drop below passed (the nails of F1).
  * A drop is left to ANGLE / OVERLAP only where it repeats the drop below: an in-column drop whose ArcR and centre
    equal its column's drop on layer k−1 (float noise aside).  A column's first drop, a drop whose column moved (a
    leaning strut) and a drop whose ArcR changed count like any section.
  * D5: a one-layer jut past L and below FLAT_STEP_ALLOWED × L whose window stays within the angle is a WARN that
    names the jut ("juts N µm in one layer; the angle allows M µm") — nothing passes silently past one step.
    v1.6 (work-package): a preset fitted from the coupon's ledge rows carries `flat_ledge_um` (the largest jut that stood); then
    a one-layer jut past it FAILs as flat and one up to it is the WARN band — without it nothing here changes.
  * The window: the triangle may be any run of j = 2 … ANGLE_WINDOW_LAYERS layers below k; the jut is within the
    angle when, for some j, the outline moved out at most j × L over those j layers.  A staircase whose risers are
    steeper than critical on average passes once j covers whole periods (a fixed 5-layer window counted ceil(5 / p)
    risers of a period-p staircase, F7); a smooth slope below critical fails every j.
v1.6 (work-package fix 3, one cause one verdict): a moving in-column drop, no wider than its column's drop below, whose step
  is already an ANGLE FAIL of that column on that layer (`rules.constraints.step_below_critical`) is ANGLE's alone, as a
  repeating drop is; a moving drop whose step ANGLE passes is still checked here (an uneven step of a leaning strut).

Verdict (v0.4.2, process rule: "Overhang is basically an immediate failure"; "overhang refers to a straight, 90
degree overhang of the corner of a material. NOT an angled strut"; v1.6 D5):
    noise   a spot whose overhanging edge is shorter than droplet/2 AND whose area is below (droplet/2)² (a
            facet-sized sliver of the mesh tessellation, not printable geometry) is ignored — counted, never flagged;
    flat    a spot that juts ≥ FLAT_STEP_ALLOWED × L in one layer, or has nothing within L below it (floating): a
            corner sticking straight out, a bridge, a ceiling → FAIL whatever its size; it needs a support built into
            the part (maintainer: straight or angled, not removable) or a geometry change;
    angled  any other spot past L → user/process triangle over the last j ≤ ANGLE_WINDOW_LAYERS layers (base = how far the
            outline moved out there, height = that run): FAIL when its slope is below critical for every j;
    jut     (v1.6, D5) an angled spot whose triangle is within the angle for some j: WARN, naming the jut;
    WARN    also the v0.2 overlap case: a protrusion above droplet/2 that is not below critical (overlap < 50 %,
            reachable only when L > droplet/2).
(v0.4's per-layer size rule — FAIL only past 2 % of L along ≥ 1 % of the outline, WARN below — is retired.)
One SUPPORT flag per flagged spot, naming the deposits that touch it
(`feature_id` = the nearest, `feature_ids` = all); `SupportReport.layers[k]` keeps the per-layer record (spots with
their polygons) for `SliceResult.explain_layer(k)`.
"""
from __future__ import annotations

import functools
import math
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..assumptions import Assumption, register
from ..explain import OverhangSpot
from ..model import BuildPlan, Flag, PathFeature, Severity, printed_arc_radius_mm

QUAD_SEGS = 16
DENSIFY_DIVISOR = 40.0      # boundary sampled every L/40 (0.06 µm at 2 µm / 40°) around the maximum
COARSE_FACTOR = 10.0        # first pass every 10 samples' worth; σ is 1-Lipschitz → refine around the top ones
REFINE_MAX = 4000
MAX_SAMPLES = 400_000       # per spot and pass; the spacing grows beyond this (never for the fixtures)
GRID_MAX = 4000             # interior grid points per spot (coarse pass)
AREA_EPS_MM2 = 1e-14        # parts smaller than this (1e-8 µm²) are numerical, not geometry
PRUNE_STRIDE = 16
PRUNE_MARGIN_MM = 1e-9

# S2 size rule (v0.4) → v0.4.2 (process rule: "Overhang is basically an immediate failure … completely free
# overhangs or bridges? near impossible, it requires either straight/angled support structures which would have to be
# non removable and built into the file"): every real spot past the allowed step FAILs its layer — no WARN tier, no
# outline / area share.  Only tessellation slivers smaller than half a droplet are ignored (they are facet noise of
# the mesh, not printable geometry: below the min trace in both directions).
NOISE_EDGE_DROPLETS = 0.5        # noise: overhanging edge < droplet/2 …
NOISE_AREA_DROPLETS2 = 0.25      # … and area < (droplet/2)² — a facet-sized sliver, not a feature
# v0.4.2 (process rule): "overhang refers to a straight, 90 degree overhang of the corner of a material. NOT
# an angled strut (IE, a branching fractal tree would be fine, a suspension bridge would not)"; angled builds: "the dx
# spacing between droplets, and the length between lets say 5 droplets left to right, and their overall height,
# form the base and height of a triangle".  So a spot past the allowed step is
#   flat     — it juts ≥ FLAT_STEP_ALLOWED × the allowed step in ONE layer (slope ≲ 15.6° at 40°), or floats: a
#              corner sticking straight out, a bridge, a ceiling → FAIL at once, whatever its size;
#   angled   — judged by the triangle over the last ANGLE_WINDOW_LAYERS layers: FAIL when the outline there moved
#              out more than window × the allowed step (average slope below critical), else not flagged (a
#              one-layer jog of the tessellation, or a lean that has just started from vertical).
# v1.6 (D5, process rule: "We cant do overhangs at all really, unless its at an angle of the critical or greater"):
# the "else not flagged" is a WARN that names the jut; the triangle may be any run of 2 … ANGLE_WINDOW_LAYERS layers.
FLAT_STEP_ALLOWED = 3.0          # [ASSUMED] (ours)
ANGLE_WINDOW_LAYERS = 5          # [ASSUMED] user/process "say 5 droplets"
# v1.6 (work-package): an in-column drop repeats the drop below (left to ANGLE / OVERLAP) when its centre is within this of its
# column's centre on layer k−1 — float noise of the section centroids, not a physical threshold (ours)
SAME_DROP_TOL_MM = 1e-9

register(Assumption(
    "FLAT_STEP_ALLOWED", __name__, lambda: FLAT_STEP_ALLOWED, "× step",
    "how many allowed steps a layer may jut past what prints below it in one layer: past one step a warning, from "
    "this many a FAIL (a flat overhang)", "ours, v0.4.2; the WARN band below it is user/process D5 (2026-11-10) [ASSUMED]",
    "the ledge coupon (M2)"))
register(Assumption(
    "ANGLE_WINDOW_LAYERS", __name__, lambda: ANGLE_WINDOW_LAYERS, "layers",
    "the longest run of layers over which an outline moving out is judged against the critical angle (the triangle)",
    "process rule, \"say 5 droplets\" [ASSUMED]", ""))


def _measured_ledge_mm(p) -> Optional[float]:
    """v1.6 (work-package): the preset's measured ledge (`flat_ledge_um`, the largest one-layer jut that stood on the coupon)
    in mm, or None when the preset has none (then the D5 band of FLAT_STEP_ALLOWED steps applies, as before)."""
    v = getattr(p, "flat_ledge_um", None)
    return None if v is None else float(v) / 1000.0


def _ledge_text(p, lim_um: float) -> str:
    """The FAIL limit of a one-layer jut in words: D5's assumed band, or the coupon's measured ledge."""
    v = getattr(p, "flat_ledge_um", None)
    if v is None:
        return f"{FLAT_STEP_ALLOWED:g} × the allowed {lim_um:.2f} µm step [ASSUMED]"
    return f"the {float(v):g} µm ledge that stood on the calibration coupon (measured)"


@dataclass
class LayerSupport:
    """Per-layer record of the cross-section SUPPORT check (v0.4; ours)."""
    k: int
    z_mm: float
    dz_mm: float
    allowed_mm: float                      # L = dz / tan(critical)
    severity: str = "ok"                   # "ok" | "warn" | "fail" from SUPPORT alone
    spots: list = field(default_factory=list)          # explain.OverhangSpot — the FLAGGED spots
    spot_severity: list = field(default_factory=list)  # "fail" | "warn" per spot
    spot_kind: list = field(default_factory=list)      # "flat" | "angled" | "floating" | "overlap" | "jut" per spot
    spot_window: list = field(default_factory=list)    # v0.4.2: (w layers, reach over them µm, slope °) or None
    spot_jut_window: list = field(default_factory=list)  # v1.6.0: a D5 jut's triangle within the angle (explain), or None
    n_window_ok: int = 0                   # v0.4.2: one-layer steps past L whose triangle is within the angle (v1.6:
                                           # each is also a "jut" WARN spot, D5)
    spot_fids: list = field(default_factory=list)      # tuple of feature ids per spot (nearest first)
    spot_where: list = field(default_factory=list)     # (x, y) mm where the protrusion is largest
    n_noise: int = 0                       # facet-sized spots ignored (tessellation slivers)
    noise_edge_mm: float = 0.0
    outline_mm: float = 0.0                # section_k boundary length
    area_mm2: float = 0.0                  # section_k area
    edge_fraction: float = 0.0             # flagged spots' overhanging outline / outline
    fail_edge_fraction: float = 0.0        # overhanging outline of the FAIL spots / outline
    below_empty: bool = False              # nothing at all on layer k−1
    basis: str = "design"                  # "design" (sliced polygons) | "deposit" (footprints: no polygons)


@dataclass
class SupportReport:
    flags: list[Flag] = field(default_factory=list)
    n_checked: int = 0
    n_fail: int = 0
    n_warn: int = 0
    limit_um: Optional[float] = None       # dz / tan(crit) for the (first) layer spacing
    overlap_limit_um: Optional[float] = None
    basis: str = ""
    max_step_um: Optional[float] = None    # largest protrusion among flagged spots (ours; floating excluded)
    layers: dict = field(default_factory=dict)   # k → LayerSupport for every checked layer with a spot or noise
    n_noise: int = 0
    rule: str = ""
    n_refine: int = 0                      # work count: calls of the refinement path (`_max_on_lines`), all layers

    def as_dict(self) -> dict:
        sev = [r.severity for r in self.layers.values()]
        return {"checked": self.n_checked, "fail": self.n_fail, "warn": self.n_warn,
                "max_step_um": self.limit_um, "overlap_step_um": self.overlap_limit_um, "basis": self.basis,
                "worst_step_um": self.max_step_um,
                # v0.4
                "method": "cross-section", "rule": self.rule, "noise_spots": self.n_noise,
                "layers_fail": sum(1 for s in sev if s == "fail"), "layers_warn": sum(1 for s in sev if s == "warn")}


def path_coords(p: PathFeature, max_seg_deg: float = 5.0) -> list[tuple[float, float]]:
    """Centreline vertices with bulge arcs expanded (≤ max_seg_deg per sub-segment); closed paths
    repeat their first vertex."""
    v = list(p.vertices)
    if p.closed and len(v) > 1:
        v = v + [v[0]]
        bul = list(p.bulges) + [0.0]
    else:
        bul = list(p.bulges)
    out = [v[0]]
    for i in range(len(v) - 1):
        (x0, y0), (x1, y1) = v[i], v[i + 1]
        b = bul[i] if i < len(bul) else 0.0
        if abs(b) > 1e-6:
            theta = 4.0 * math.atan(b)                       # included angle, + = CCW
            chord = math.hypot(x1 - x0, y1 - y0)
            if chord > 0:
                r = chord / (2.0 * math.sin(abs(theta) / 2.0))
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                ux, uy = (x1 - x0) / chord, (y1 - y0) / chord
                h = r * math.cos(theta / 2.0) * (1.0 if theta > 0 else -1.0)
                cx, cy = mx - uy * h, my + ux * h
                a0 = math.atan2(y0 - cy, x0 - cx)
                n = max(1, int(math.ceil(abs(math.degrees(theta)) / max_seg_deg)))
                for j in range(1, n):
                    a = a0 + theta * j / n
                    out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        out.append((x1, y1))
    return out


def path_length_mm(p: PathFeature) -> float:
    """Exact centreline length of a path (bulge arcs as arcs, closed paths include the closing segment)."""
    v = list(p.vertices)
    if len(v) < 2:
        return 0.0
    bul = list(p.bulges)
    if p.closed:
        v = v + [v[0]]
        bul = bul + [0.0]
    total = 0.0
    for i in range(len(v) - 1):
        chord = math.hypot(v[i + 1][0] - v[i][0], v[i + 1][1] - v[i][1])
        b = bul[i] if i < len(bul) else 0.0
        if abs(b) > 1e-12 and chord > 0:
            theta = 4.0 * math.atan(abs(b))
            total += chord * (theta / 2.0) / math.sin(theta / 2.0)
        else:
            total += chord
    return total


def _centreline(p: PathFeature):
    """LineString of the path (Point when it degenerates to one position)."""
    c = path_coords(p)
    if len(c) == 1 or all(math.isclose(a[0], c[0][0]) and math.isclose(a[1], c[0][1]) for a in c):
        return Point(c[0])
    return LineString(c)


@dataclass
class _Item:
    fid: str
    centre: object         # LineString | Point (mm)
    radius: float          # bead half-width / drop radius (mm)
    checked: bool          # False for an in-column drop that repeats its column's drop below (ANGLE's job; v1.6) or
                           # whose step is an ANGLE FAIL (v1.6 work-package fix 3)
    drop: bool = False     # v1.3: a column drop (its printed disc, stroke / 2 + ArcR − droplet / 2, supports the layer above)


@dataclass
class _SupCfg:
    """Per-run constants of the per-layer SUPPORT check (picklable: sent with every worker chunk)."""
    d: float
    tanc: float
    profile: object                  # model.ProcessProfile (below_critical, layer height, critical angle)


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _footprint(items: list[_Item]):
    """Deposit footprint (beads / drops) — the stand-in section of a layer that has deposits but no polygons."""
    if not items:
        return None
    g = shapely.union_all([it.centre.buffer(it.radius, quad_segs=QUAD_SEGS) for it in items])
    return None if g.is_empty else g


def _section(polys, items: list[_Item]):
    """(section geometry or None, basis): the design polygons when there are any, else the deposit footprint."""
    if polys:
        g = shapely.union_all(list(polys))
        if not g.is_empty:
            return g, "design"
    return _footprint(items), "deposit"


def _drop_discs(items: list[_Item], d: float, stroke: Optional[float] = None) -> list:
    """v1.3 (process rule): the printed footprints of the column drops in `items` — a disc of ArcR + droplet / 2
    each (`slicer.widen`'s drop footprint)."""
    return [it.centre.buffer(printed_arc_radius_mm(it.radius, d, stroke), quad_segs=QUAD_SEGS)      # v1.6 M1
            for it in items if it.drop]


def _support_region(polys, items: list[_Item], d: float, stroke: Optional[float] = None):
    """What holds layer k up: layer k−1's section (`_section`) ∪ the printed discs of its column drops (v1.3, maintainer
    recorded date — the only change to what SUPPORT counts).  None when nothing is on that layer."""
    B, _ = _section(polys, items)
    discs = _drop_discs(items, d, stroke)
    if not discs:
        return B
    g = shapely.union_all(discs + ([B] if B is not None else []))
    return None if g.is_empty else g


def _dist_to(B, zero_inside: bool = False):
    """Vectorised distance to geometry B, measured to its boundary segments: right for points outside B only (the
    spots of layer k lie outside P(k−1) ⊕ step, so for P(k−1) every point measured is).

    v1.8 (E4, FOLLOWUPS W1): ``zero_inside=True`` gives the distance to B as a REGION — 0 at a point inside B, the
    boundary distance outside.  The window's triangle (RULES P-4, calculus §2: "P(k) \\ (P(k−j) ⊕ jδ) is empty") needs
    this for P(k−j): a spot may lie partly inside a window layer (the outline went in, then out again), and the
    boundary distance measured there how far the spot sits INSIDE P(k−j), not how far it reaches past it (the v1.6 mug
    at 400 µm: 16.24 µm against the true 6.39 µm at layer 140, preset 300).
    The bounds that prune the measurement stay exact with it (σ′ = this distance, σ = the boundary distance):
      * σ′ is a distance to a set, so 1-Lipschitz — `_pruned_dist` and `_max_on_lines`' slack use only that;
      * σ′ ≤ σ ≤ d_s for every boundary segment s, and d_s is convex along a line — `_seg_bound`'s bound
        (1 − t)·d_s(a) + t·d_s(b) is still an upper bound (the nearest segment it is given is still a segment of B);
      * `_run_fails_anyway` takes σ′ at samples `_protrusion` itself measures with the same σ′, so it stays a lower
        bound of the reach.
    No threshold: a point on B's outline measures 0 either way."""
    segs = []
    for ring in shapely.get_rings(shapely.get_parts(B)):
        c = shapely.get_coordinates(ring)
        if len(c) > 1:
            segs.append(np.stack([c[:-1], c[1:]], axis=1))
    seg = np.concatenate(segs) if segs else None
    tree = shapely.STRtree(shapely.linestrings(seg)) if segs else None
    if zero_inside and tree is not None:
        shapely.prepare(B)                     # v1.8 (E4): many point-in-region tests on the same B

    def dist(xy: np.ndarray, index: Optional[np.ndarray] = None) -> np.ndarray:
        """σ at xy; with `index` (work-package), the nearest segment of each point measured is written to it too (free: the
        same query)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), np.inf)
        if tree is None or not len(xy):
            return out
        (src, near), dd = tree.query_nearest(shapely.points(xy), return_distance=True, all_matches=False)
        out[src] = dd
        if zero_inside:                        # v1.8 (E4): inside B the distance to B is 0
            out[shapely.contains_xy(B, xy[:, 0], xy[:, 1])] = 0.0
        if index is not None:
            index[src] = near
        return out

    def nearest(xy: np.ndarray) -> np.ndarray:
        """Index (into `dist.segments`) of a nearest boundary segment of each point (work-package: for `_seg_bound`)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.zeros(len(xy), dtype=np.intp)
        (src, idx) = tree.query_nearest(shapely.points(xy), all_matches=False)
        out[src] = idx
        return out
    dist.segments = seg                        # (n, 2, 2) boundary segments, or None (nothing to measure from)
    dist.nearest = nearest
    return dist


def _seg_point_dist(seg: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Distance of each point xy[i] to the segment seg[i] (numpy; a bound only, never a reported value)."""
    a, b = seg[:, 0], seg[:, 1]
    ab = b - a
    l2 = (ab * ab).sum(axis=1)
    t = np.where(l2 > 0, ((xy - a) * ab).sum(axis=1) / np.where(l2 > 0, l2, 1.0), 0.0)
    q = a + ab * np.clip(t, 0.0, 1.0)[:, None]
    return np.hypot(*(xy - q).T)


def _seg_bound(dist, pts: np.ndarray, ends: np.ndarray, t: np.ndarray,
               known: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """work-package (ours): an upper bound of σ (`dist`) at the samples a + (b − a)·t of every straight piece (a, b) =
    (pts[ends[i, 0]], pts[ends[i, 1]]) — piece by piece, t in order, as `_max_on_lines` lays them out — or None when
    `dist` cannot give one.  σ = the distance to the nearest boundary segment ≤ the distance d_s to any ONE segment s,
    and d_s is convex along a straight line, so σ(a + (b − a)·t) ≤ (1 − t)·d_s(a) + t·d_s(b); s = a nearest segment of
    a or of b, the smaller bound kept (`known[i]` = a nearest segment of pts[i] already found, −1 = not yet).  Exact
    geometry, no threshold: it only decides which samples are measured."""
    seg = getattr(dist, "segments", None)
    if seg is None or not len(ends):
        return None
    uq, inv = np.unique(ends, return_inverse=True)
    inv = inv.reshape(ends.shape)
    near = np.full(len(uq), -1, dtype=np.intp) if known is None else known[uq]
    ask = np.nonzero(near < 0)[0]
    if len(ask):
        near[ask] = dist.nearest(pts[uq[ask]])
    pa, pb = pts[ends[:, 0]], pts[ends[:, 1]]
    tt = np.asarray(t, dtype=float).ravel()[None, :]
    best = None
    for s in (near[inv[:, 0]], near[inv[:, 1]]):
        da, db = _seg_point_dist(seg[s], pa), _seg_point_dist(seg[s], pb)
        u = da[:, None] * (1.0 - tt) + db[:, None] * tt
        best = u if best is None else np.minimum(best, u)
    return best.ravel()


def _measure(dist, xy: np.ndarray, index: Optional[np.ndarray], at=None) -> np.ndarray:
    """dist(xy), writing the nearest segments to index[at] when the caller keeps them (work-package)."""
    if index is None:
        return dist(xy)
    got = np.full(len(xy), -1, dtype=np.intp)
    out = dist(xy, got)
    index[slice(None) if at is None else at] = got
    return out


def _pruned_dist(dist, pts: np.ndarray, slack: float, floor: float = -np.inf,
                 index: Optional[np.ndarray] = None) -> np.ndarray:
    """σ at `pts` exactly wherever it can matter (−inf elsewhere): σ is 1-Lipschitz, so from every
    PRUNE_STRIDE-th sample the others are bounded; only samples whose bound reaches max(floor, max − slack)
    are measured (v0.3, ours — the same maximum as measuring every sample).  `index` (work-package): an int array the
    length of `pts` that receives the nearest segment of every sample measured (others untouched)."""
    n = len(pts)
    if n <= 4 * PRUNE_STRIDE:
        return _measure(dist, pts, index)
    si = np.arange(0, n, PRUNE_STRIDE)
    if si[-1] != n - 1:
        si = np.append(si, n - 1)
    out = np.full(n, -np.inf)
    out[si] = _measure(dist, pts[si], index, si)
    thr = max(float(floor), float(out[si].max()) - slack) - PRUNE_MARGIN_MM
    idx = np.arange(n)
    prev = si[np.searchsorted(si, idx, side="right") - 1]
    nxt = si[np.minimum(np.searchsorted(si, idx, side="left"), len(si) - 1)]
    ub = np.minimum(out[prev] + np.hypot(*(pts - pts[prev]).T), out[nxt] + np.hypot(*(pts - pts[nxt]).T))
    need = np.nonzero((ub >= thr) & ~np.isin(idx, si))[0]
    if len(need):
        out[need] = _measure(dist, pts[need], index, need)
    return out


#: calls of `_max_on_lines`' refinement path in this thread (a work count; `_support_layer` reports its own share)
_REFINE = threading.local()


class _LayerResult(tuple):
    """`_support_layer`'s (flags, n deposits checked, record), with `n_refine` = the refinement-path calls it made
    (a work count; unpacks and compares as the plain 3-tuple, and travels back from a worker process with it)."""
    n_refine = 0


def _counts_refinement(fn):
    @functools.wraps(fn)
    def run(*a, **kw):
        n0 = getattr(_REFINE, "n", 0)
        out = _LayerResult(fn(*a, **kw))
        out.n_refine = getattr(_REFINE, "n", 0) - n0
        return out
    return run


def _coarse_samples(lines, h: float) -> tuple[np.ndarray, np.ndarray]:
    """`_max_on_lines`' coarse samples of line geometry (vertices kept, every COARSE_FACTOR·h) and the part each lies
    on; empty when there is no line."""
    parts = shapely.get_parts(lines)
    parts = parts[np.isin(shapely.get_type_id(parts), (1, 2))] if len(parts) else parts
    if not len(parts):
        return np.zeros((0, 2)), np.zeros(0, dtype=np.intp)
    length = float(shapely.length(parts).sum())
    hc = max(COARSE_FACTOR * h, length / MAX_SAMPLES)
    return shapely.get_coordinates(shapely.segmentize(parts, hc), return_index=True)


def _run_fails_anyway(spot, dist, h: float, rise: float, p) -> bool:
    """work-package (ours): True when the triangle over a run is certainly below the critical angle without measuring the
    spot in full: σ at every PRUNE_STRIDE-th coarse boundary sample is a sample `_protrusion` itself takes, so their
    maximum is at most the reach it would find, and a longer reach is only a lower slope.  False = measure it in full.
    The 1e-9° added to the slope covers float rounding of atan2 (it can only send a run to the full measurement)."""
    pts, _ = _coarse_samples(spot.boundary, h)
    if not len(pts):
        return False
    lb = float(np.max(dist(pts[::PRUNE_STRIDE])))
    if not lb > 0:
        return False
    return p.below_critical(math.degrees(math.atan2(rise, lb)) + 1e-9)


def _max_on_lines(lines, dist, h: float, lim: Optional[float] = None) -> tuple[float, Optional[tuple[float, float]]]:
    """max σ along line geometry (vertices kept): coarse pass every COARSE_FACTOR·h, then every h around
    the samples that could still hold the maximum (σ is 1-Lipschitz along the line).  With `lim`: no refinement
    when even the coarse bound stays below it, and only the top 64 samples refined (for the quoted value) when the
    coarse maximum is already beyond it by more than the slack (the decision cannot change) — v0.2's rule."""
    pts, part = _coarse_samples(lines, h)
    if not len(pts):
        return -1.0, None
    gap = np.zeros(len(pts))
    same = part[1:] == part[:-1]
    gap[:-1] = np.where(same, np.hypot(*(pts[1:] - pts[:-1]).T), 0.0)
    slack = 0.5 * float(gap.max()) if len(gap) else 0.0
    near = np.full(len(pts), -1, dtype=np.intp) if getattr(dist, "segments", None) is not None else None
    dd = _pruned_dist(dist, pts, slack, index=near)    # work-package: keeps the nearest segments it finds, for `_seg_bound`
    i = int(np.argmax(dd))
    best, where = float(dd[i]), (float(pts[i, 0]), float(pts[i, 1]))
    if slack <= 0 or (lim is not None and best + slack <= lim):
        return best, where
    _REFINE.n = getattr(_REFINE, "n", 0) + 1          # work count: one call of the refinement path
    cand = np.nonzero(dd >= best - slack)[0]
    keep = 64 if (lim is not None and best - slack > lim) else REFINE_MAX
    if len(cand) > keep:
        cand = cand[np.argsort(dd[cand])[-keep:]]
    n = max(2, int(math.ceil(COARSE_FACTOR)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    # the pieces either side of every candidate (forward, then backward), each sampled at t — work-package: laid out as the
    # v1.6 loop laid them out (the same order, the same arithmetic), built only where measured
    m = len(pts)
    fw = (cand + 1 < m) & (part[np.minimum(cand + 1, m - 1)] == part[cand])
    bw = (cand > 0) & (part[np.maximum(cand - 1, 0)] == part[cand])
    ends = np.stack([np.stack([cand, cand + 1], axis=1), np.stack([cand - 1, cand], axis=1)], axis=1)[
        np.stack([fw, bw], axis=1)].astype(np.intp).reshape(-1, 2)
    if len(ends):
        def samples(i: np.ndarray) -> np.ndarray:          # sample i = piece i // n at t[i % n]
            a, b = pts[ends[i // n, 0]], pts[ends[i // n, 1]]
            return a + (b - a) * t[i % n]
        # work-package (ours): a sample whose bound (`_seg_bound`) stays below `best` cannot rise above it — only the others
        # are measured.  The same maximum and the same first sample reaching it as measuring them all (every sample
        # that can reach `best` is measured, by the same `dist`); PRUNE_MARGIN_MM covers float rounding
        ubd = _seg_bound(dist, pts, ends, t, near)
        sel = np.arange(len(ends) * n) if ubd is None else np.nonzero(ubd >= best - PRUNE_MARGIN_MM)[0]
        if len(sel):
            fp = samples(sel)
            fd = _pruned_dist(dist, fp, 0.0, floor=best)
            k = int(np.argmax(fd))
            if fd[k] > best:
                best, where = float(fd[k]), (float(fp[k, 0]), float(fp[k, 1]))
    return best, where


def _max_inside(region, dist, h: float) -> tuple[float, Optional[tuple[float, float]]]:
    """max σ over the interior of a region (local maxima of a distance function can sit inside: the middle of a
    lid over a hole) — a grid, then two local refinements around the best cell (ours; within ~h)."""
    x0, y0, x1, y1 = region.bounds
    a = float(region.area)
    g = max(COARSE_FACTOR * h, math.sqrt(max(a, 1e-30) / GRID_MAX))
    if (x1 - x0) <= 2 * g or (y1 - y0) <= 2 * g:
        return -1.0, None
    shapely.prepare(region)
    xs, ys = np.meshgrid(np.arange(x0 + g / 2, x1, g), np.arange(y0 + g / 2, y1, g))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    xy = xy[shapely.contains_xy(region, xy[:, 0], xy[:, 1])]
    if not len(xy):
        return -1.0, None
    d = dist(xy)
    i = int(np.argmax(d))
    best, where = float(d[i]), (float(xy[i, 0]), float(xy[i, 1]))
    step = g
    for _ in range(3):
        if step <= h:
            break
        nxt = max(step / 8.0, h)
        off = np.arange(-step, step + nxt / 2, nxt)
        gx, gy = np.meshgrid(where[0] + off, where[1] + off)
        p = np.column_stack([gx.ravel(), gy.ravel()])
        p = p[shapely.contains_xy(region, p[:, 0], p[:, 1])]
        if len(p):
            dd = dist(p)
            j = int(np.argmax(dd))
            if dd[j] > best:
                best, where = float(dd[j]), (float(p[j, 0]), float(p[j, 1]))
        step = nxt
    return best, where


def _protrusion(spot, dist, h: float, lim: Optional[float] = None) -> tuple[float, tuple[float, float]]:
    """Largest distance the spot reaches from the layer below (boundary + interior), and where.  The interior is
    searched only for spots wider (2·area/perimeter) than the allowed step: a thinner sliver reaches farthest on
    its outline (an interior point lies within half its width of the outline)."""
    best, where = _max_on_lines(spot.boundary, dist, h, lim)
    width = 2.0 * spot.area / max(spot.length, 1e-30)
    if width > max(COARSE_FACTOR * h, lim if lim is not None else 0.0):      # fat enough for an interior maximum
        bi, wi = _max_inside(spot, dist, h)
        if bi > best:
            best, where = bi, wi
    if where is None:
        c = spot.representative_point()
        where = (c.x, c.y)
        best = float(dist(np.array([[c.x, c.y]]))[0])
    return best, where


def _touching(region, where, items: list[_Item], tree) -> tuple[str, ...]:
    """Ids of the layer-k deposits printed from the section polygon `region` that holds the spot (centreline /
    drop inside it, or its bead touching it), nearest to the spot's worst point first."""
    if tree is None:
        return ()
    rmax = max(it.radius for it in items)
    idx = tree.query(region, predicate="dwithin", distance=rmax + 1e-9)
    hits = []
    w = Point(where)
    for i in np.unique(idx):
        it = items[int(i)]
        if it.centre.distance(region) <= it.radius + 1e-9:
            hits.append((round(it.centre.distance(w), 12), it.fid))
    hits.sort()
    seen, out = set(), []
    for _, fid in hits:
        if fid not in seen:
            seen.add(fid)
            out.append(fid)
    return tuple(out)


def _closings(parts: list, closed: list) -> tuple[list, Optional[object]]:
    """1.8 (design rule, maintainer: "a cavity is fine to keep … so long as its not a bride of suspended material"; calculus §4,
    triage items 1 and 2; `docs/v1.8/CLOSINGS.md`): the spots of layer k with the last gaps of closings taken out.

    `closed` are the gaps of layer k narrower than one trace that the slicer printed over (holes, and rings round an
    island: `slicer.slice.close_subtrace_holes`).  What lies inside one is the last gap, which the trace closes by
    itself: it is not a roof.  Everything else of the spot — where the sides stepped in more than the angle allows, or
    a layer roofed a gap still wider than one trace — stays and is judged as before.  So a hole whose sides close in
    within the angle until its gap is under one trace passes, and any flatter stretch of its ceiling still FAILs.
    Returns (the spots left, the union of the gaps that met a spot — None when none did: the layer is unchanged)."""
    gaps = [g for g in closed if g is not None and not g.is_empty and g.area > AREA_EPS_MM2]
    if not gaps:
        return parts, None
    F = shapely.union_all(gaps)
    hit = [shapely.intersects(q, F) for q in parts]
    if not any(hit):
        return parts, None
    out = []
    for q, h in zip(parts, hit):
        if not h:
            out.append(q)
            continue
        rest = q.difference(F)
        out.extend(g for g in shapely.get_parts(rest) if g.geom_type == "Polygon" and g.area > AREA_EPS_MM2)
    return out, F


# --------------------------------------------------------------------------- #
# per layer
# --------------------------------------------------------------------------- #
@_counts_refinement
def _support_layer(k: int, z_mm: float, polys: list, items: list[_Item], below_polys: list,
                   below_items: list[_Item], dz: float, cfg: _SupCfg, window: Optional[list] = None,
                   closed: Optional[list] = None) -> tuple[list[Flag], int, Optional[LayerSupport]]:
    """SUPPORT of layer k against layer k−1 from the cross-sections (v0.4).  Returns (flags, n deposits
    checked, the layer record or None when nothing sticks out).  Pure: serial loop and worker chunks share it.
    `window` = [(j, polygons of layer k−j, items of layer k−j)] for the triangle's runs j = 2 … w (v1.6).
    `closed` = layer k's gaps narrower than one trace that the slicer printed over (`SliceLayer.filled_holes`):
    1.8 (design rule, `docs/v1.8/CLOSINGS.md`) the last gap of a closing — the part of a spot inside one is what the trace
    closes by itself, not a roof; the rest of the spot is judged as before, its outline read with those gaps open."""
    p = cfg.profile
    d = cfg.d
    stroke = p.arc_stroke_mm
    lim = dz / cfg.tanc if dz > 0 else 0.0
    lim_pre = min(lim, d / 2.0)
    h = max(lim / DENSIFY_DIVISOR, 1e-6)
    checked = [it for it in items if it.checked]
    S0, basis = _section(polys, items)
    if S0 is None or not checked:
        return [], len(checked), None
    # v1.6 (work-package): layer k's section is the same kind as the layer below's — its polygons ∪ its drops' printed discs
    S = _support_region(polys, items, d, stroke)
    # drops that repeat the drop below (ANGLE's): the design polygon holding each (or the drop itself) and its disc
    incol = [it for it in items if not it.checked]
    colmask = None
    if incol:
        masks = _drop_discs(incol, d, stroke)
        if basis == "design":
            pl = list(polys)
            tree = shapely.STRtree(pl)
            keep = set()
            for it in incol:
                hit = tree.query(it.centre, predicate="intersects")
                if len(hit):
                    keep.update(int(i) for i in hit)
                else:
                    j = tree.nearest(it.centre)
                    if j is not None and pl[int(j)].distance(it.centre) <= it.radius:
                        keep.add(int(j))
            masks += [pl[i] for i in sorted(keep)]
        else:
            masks.append(_footprint(incol))
        colmask = shapely.union_all(masks) if masks else None
    B = _support_region(below_polys, below_items, d, stroke)   # v1.3: ∪ the printed discs below (v1.6 M1)
    rec = LayerSupport(k=k, z_mm=float(z_mm), dz_mm=float(dz), allowed_mm=float(lim), basis=basis,
                       outline_mm=float(S.boundary.length), area_mm2=float(S.area))
    if B is None:
        rec.below_empty = True
        allowed = None
        O = S
    else:
        allowed = B.buffer(lim_pre, quad_segs=QUAD_SEGS)
        O = S.difference(allowed)
    if colmask is not None and not O.is_empty:
        O = O.difference(colmask)
    parts = [g for g in shapely.get_parts(O) if g.geom_type == "Polygon" and g.area > AREA_EPS_MM2] \
        if not O.is_empty else []
    gap_open = None
    if parts and closed and B is not None:
        parts, gap_open = _closings(parts, closed)
    if not parts:
        return [], len(checked), None
    dist = _dist_to(B) if B is not None else None
    edge_all = S.boundary if allowed is None else S.boundary.difference(allowed)
    if gap_open is not None:                   # 1.8 (design rule): the outline of the layer as designed, its last gaps open
        So = S.difference(gap_open)
        edge_open = So.boundary if allowed is None else So.boundary.difference(allowed)
    s_polys = list(shapely.get_parts(S))
    s_tree = shapely.STRtree(s_polys)
    floating_poly = {}
    tree_items = shapely.STRtree([it.centre for it in items]) if items else None
    cand = []                                  # (spot, kind, severity, where, fids, protrusion, window)
    # v0.4.2: the triangle's base; v1.6: every run j = 2 … w (longest first), each base the same kind as layer k's
    wins = sorted(((int(j), wp, wi) for j, wp, wi in (window or []) if int(j) >= 2), key=lambda t: -t[0])
    w_full = wins[0][0] if wins else 1
    bases: dict = {}

    def _base(j: int, wp, wi):
        if j not in bases:
            Bj = _support_region(wp or [], wi or [], d, stroke)
            # v1.8 (E4, W1): the reach past P(k−j) as a region (0 inside it), as the rule's triangle reads
            bases[j] = None if Bj is None else _dist_to(Bj, zero_inside=True)
        return bases[j]
    flat_step = FLAT_STEP_ALLOWED * lim
    bridge_cache: dict = {}
    # v1.6 (work-package, D5 "the band becomes FAIL or a measured number once the ledge coupon is printed"): a preset with the
    # coupon's measured ledge (`flat_ledge_um`) FAILs a one-layer jut only past the ledge that stood; without it the
    # band above is unchanged
    ledge = _measured_ledge_mm(p)
    for part in parts:
        # floating: the section polygon holding this part has nothing within the allowed step below
        j = s_tree.query(part.representative_point(), predicate="intersects")
        pj = int(j[0]) if len(j) else None
        if pj is not None and pj not in floating_poly:
            floating_poly[pj] = allowed is None or not s_polys[pj].intersects(allowed)
        floating = allowed is None or (pj is not None and floating_poly[pj])
        if dist is None:
            prot, where = math.inf, tuple(part.representative_point().coords[0])
        else:
            prot, where = _protrusion(part, dist, h, lim)
        if not math.isfinite(prot):
            slope = 0.0                        # nothing below at all
        else:
            slope = math.degrees(math.atan2(dz, prot)) if prot > 0 else 90.0
        fails_slope = floating or p.below_critical(slope)
        overlap = (not fails_slope) and prot > d / 2.0
        if not (fails_slope or overlap):
            continue                           # numerical sliver of the buffer approximation (at ≈ L)
        el = 0.0
        edge_here = edge_open if gap_open is not None and part.intersects(gap_open.buffer(1e-9, quad_segs=4)) \
            else edge_all
        if not edge_here.is_empty:
            el = float(edge_here.intersection(part.buffer(1e-9, quad_segs=4)).length)
        area = float(part.area)
        if (not floating) and el < NOISE_EDGE_DROPLETS * d and area < NOISE_AREA_DROPLETS2 * d * d:
            rec.n_noise += 1
            rec.noise_edge_mm += el
            continue
        window = jut_window = None
        sev = "fail"
        if floating:
            kind = "floating"
        elif not fails_slope:
            kind, sev = "overlap", "warn"
        elif (prot >= flat_step) if ledge is None else (prot > ledge):
            kind = "flat"
        else:
            # angled step: user/process triangle (base = how far the outline moved out, height = j × dz) over the last j
            # layers, j = w … 2 — within the angle for some j: a WARN that names the jut (D5); below it for every j
            # (or no layer to measure from): FAIL, quoting the full window
            kind = "angled"
            for j, wp, wi in wins:
                dist_j = _base(j, wp, wi)
                if dist_j is None:
                    continue                   # nothing on layer k−j: no triangle from there
                if j != w_full and _run_fails_anyway(part, dist_j, h, j * dz, p):
                    continue                   # work-package: below the angle over this run too; a shorter run that FAILs
                                               # records nothing, so it need not be measured in full
                pw, _ = _protrusion(part, dist_j, h, j * lim)
                slope_w = math.degrees(math.atan2(j * dz, pw)) if pw > 0 else 90.0
                if j == w_full:
                    window = (int(j), float(pw) * 1000.0, float(slope_w))
                if not p.below_critical(slope_w):
                    kind, sev = "jut", "warn"
                    jut_window = (int(j), float(pw) * 1000.0, float(slope_w))
                    rec.n_window_ok += 1
                    break
        c = part.centroid
        if not part.buffer(1e-6).contains(c):  # a ring / C-shaped spot: its centroid is in the hole — mark the point
            # the text names ("near (x, y)": where it reaches farthest), else a point on the region (v0.8 fix
            # round, blind QA #27)
            c = Point(where) if where is not None else part.representative_point()
        spot = OverhangSpot(xy_mm=(float(c.x), float(c.y)), protrusion_um=float(prot) * 1000.0,
                            beyond_allowed_um=(float(prot) - lim) * 1000.0, slope_deg=float(slope),
                            edge_len_um=el * 1000.0, area_um2=area * 1e6, polygon=part)
        region = s_polys[pj] if pj is not None else part
        # a jut's record keeps no window: (w, reach, slope) is the triangle that FAILed (the explain text reads it so)
        cand.append((spot, kind, sev, where, _touching(region, where, items, tree_items), prot,
                     None if kind == "jut" else window, jut_window if kind == "jut" else None,
                     _bridge(part, B, allowed, bridge_cache)
                     if kind == "flat" or (kind == "angled" and sev == "fail") else None))
    if not cand and not rec.n_noise and not rec.n_window_ok:
        return [], len(checked), None
    # the layer verdict (v0.4.2, process rule): any flat, floating or angled spot past the allowed step FAILs the
    # layer; the overlap < 50 % case (a step within the angle but wider than half a droplet) and, v1.6 (D5), a
    # one-layer jut whose triangle is within the angle are WARNs
    big = [s for s, _k, sev, *_ in cand if sev == "fail"]
    fail_edge = sum(s.edge_len_um for s in big) / 1000.0
    rec.fail_edge_fraction = fail_edge / rec.outline_mm if rec.outline_mm > 0 else 0.0
    layer_fail = bool(big)
    flags: list[Flag] = []
    for spot, kind, sev, where, fids, prot, window, jw, bridge in sorted(cand, key=lambda t: -t[5]):
        rec.spots.append(spot)
        rec.spot_severity.append(sev)
        rec.spot_kind.append(kind)
        rec.spot_fids.append(fids)
        rec.spot_where.append(where)
        rec.spot_window.append(window)
        rec.spot_jut_window.append(jw if kind == "jut" else None)
        flags.append(_flag(k, spot, kind, sev, fids, where, rec, cfg, window if kind != "jut" else jw, bridge))
    edge = sum(s.edge_len_um for s in rec.spots) / 1000.0
    rec.edge_fraction = edge / rec.outline_mm if rec.outline_mm > 0 else 0.0
    rec.severity = "fail" if layer_fail else ("warn" if rec.spots else "ok")
    return flags, len(checked), rec


def _along(k: int, s: OverhangSpot) -> str:
    """Where the spot overhangs: "along N µm of its outline", or — when no edge of the layer's outline lies in the spot
    (it rounds to 0 µm: a roof over an opening of the layer below, e.g. a hole the slicer printed over) — what happened
    instead (2026-11-30, 1.8 D4: the message said "along 0 µm of its outline", PRINTABILITY_CALCULUS §10 item 12)."""
    if round(s.edge_len_um) > 0:
        return f"along {s.edge_len_um:.0f} µm of its outline"
    return f"over an opening in layer {k-1} that this layer closes over (a roof; no edge of its outline sticks out)"


def _bridge(part, B, allowed, cache: dict) -> Optional[str]:
    """1.8 (design rule): where a flat spot is a bridge of suspended material (maintainer: "so long as its not a bride of suspended
    material"): "hole" when it lies in a hole of layer k−1 (material all round it below), "between" when it touches
    the allowed band of two or more separate parts of layer k−1 (held at both ends); else None (a ledge sticking out).
    "Touches" as the overhanging edge is measured (the spot grown by 1 pm, `_support_layer`).  Only the words of its
    FAIL change; the verdict is the flat rule's.
    1.8 (F3, triage item 5, RULES B-6): "around" when it touches one part of layer k−1 and lies wholly inside that
    part's allowed band's convex hull — held on more than one side by one part (a slab over a U, a roof in a corner),
    not a ledge sticking out.  Also asked for an angled FAIL spot (a shallow ceiling); the angled words do not use it,
    the ceiling's fact does (`_ceilings`)."""
    if B is None or allowed is None:
        return None
    if "ext" not in cache:
        ps = [q for q in shapely.get_parts(B) if q.geom_type == "Polygon" and not q.is_empty]
        cache["ext"] = shapely.union_all([shapely.Polygon(q.exterior) for q in ps]) if ps else None
        cache["bands"] = [q for q in shapely.get_parts(allowed) if q.geom_type == "Polygon" and not q.is_empty]
        cache["hulls"] = {}
    ext = cache["ext"]
    if ext is not None and part.difference(ext).area <= AREA_EPS_MM2:
        return "hole"
    touch = part.buffer(1e-9, quad_segs=4)
    hit = [i for i, q in enumerate(cache["bands"]) if q.intersects(touch)]
    if len(hit) >= 2:
        return "between"
    if len(hit) == 1:
        i = hit[0]
        if i not in cache["hulls"]:
            cache["hulls"][i] = cache["bands"][i].convex_hull
        if part.difference(cache["hulls"][i]).area <= AREA_EPS_MM2:
            return "around"
    return None


def _bridge_text(k: int, bridge: Optional[str]) -> str:
    """The plain words naming a bridge (1.8, design rule), put after "a flat overhang"."""
    if bridge == "hole":
        return f": a bridge over open space in a hole of layer {k-1}"
    if bridge == "between":
        return f": a bridge over open space between parts of layer {k-1}"
    if bridge == "around":                     # 1.8 (F3)
        return f": a bridge over open space in a recess of layer {k-1}"
    return ""


def _closing_text(p, bridge: Optional[str], ceiling: Optional[str] = None) -> str:
    """What a bridge's ceiling would need instead (1.8, design rule): the closing rule in one sentence.  1.8 (F3, design rule):
    the ceiling of a sealed hollow adds that a pointed top keeps the hollow (maintainer: "could be a diamond of a given
    critical angle, a chevron like this one /\\")."""
    if bridge is None:
        return ""
    kept = ("; this is the ceiling of a sealed hollow (closed on every side): with a pointed top like that the "
            "hollow is kept" if ceiling == "sealed" else "")
    return (f" (a ceiling may close in only at the critical angle, {p.critical_angle_deg:g}°, down to a last gap "
            f"narrower than one trace, {p.min_trace_um:g} µm, which the trace closes by itself — like /\\, not \\/"
            f"{kept})")


#: 1.8 (F3, RULES B-6, process rule): the three ways out for a ceiling over open space — no support tree
OPEN_CEILING_WAYS = ("turn the model (upside down, say; Tartnik never turns it by itself), make it solid, or it is "
                     "unprintable as designed")


def _open_text() -> str:
    """1.8 (F3, triage item 5): what a ceiling over open space is told, in place of "it needs a support"."""
    return (" — a ceiling over open space (the space under it reaches the outside of the part): nothing below holds "
            f"it, and it gets no support built under it: {OPEN_CEILING_WAYS}")


def _angled_ceiling_text(p, ceiling: Optional[str]) -> str:
    """1.8 (F3): what an angled FAIL that is a shallow ceiling adds — sealed: a pointed top keeps the hollow (design rule);
    open: B-6's three ways out."""
    if ceiling == "sealed":
        return (f"; this is the ceiling of a sealed hollow (closed on every side): a top that closes in within the "
                f"critical angle, {p.critical_angle_deg:g}°, like /\\, keeps the hollow")
    if ceiling == "open":
        return (f"; this is a ceiling over open space (the space under it reaches the outside of the part): it gets "
                f"no support built under it — {OPEN_CEILING_WAYS}")
    return ""


def _flag(k: int, s: OverhangSpot, kind: str, sev: str, fids: tuple, where, rec: LayerSupport,
          cfg: _SupCfg, window=None, bridge: Optional[str] = None, ceiling: Optional[str] = None) -> Flag:
    """One SUPPORT flag.  1.8 (F3, triage item 5): `bridge` and `ceiling` ("open" / "sealed", from `_ceilings`; None
    = not known) are kept on the flag as facts (``ajslice_bridge``, ``ajslice_ceiling``) — never read back out of the
    words; only the words use them, the severity never does."""
    p = cfg.profile
    lim_um = rec.allowed_mm * 1000.0
    dz_um = rec.dz_mm * 1000.0
    who = (fids[0] if fids else f"layer {k}") + (f" (+{len(fids) - 1} more)" if len(fids) > 1 else "")
    frac = rec.fail_edge_fraction if sev == "fail" else (s.edge_len_um / 1000.0 / rec.outline_mm
                                                          if rec.outline_mm > 0 else 0.0)
    if kind == "floating" and rec.below_empty:
        msg = (f"{who} on k={k}: nothing is deposited on layer {k-1} below it (unsupported: a "
               f"{s.area_um2:.0f} µm² region; layer height {dz_um:g} µm [ASSUMED])")
    elif kind == "floating":
        msg = (f"{who} on k={k}: the cross-section reaches ≈{s.protrusion_um:.2f} µm beyond layer {k-1}'s — "
               f"nothing below supports it (no part of this {s.area_um2:.0f} µm² region is within "
               f"{lim_um:.2f} µm of layer {k-1}; layer height {dz_um:g} µm [ASSUMED])")
    elif kind == "overlap":
        ov = max(0.0, (cfg.d * 1000.0 - s.protrusion_um) / (cfg.d * 1000.0))
        msg = (f"{who} on k={k}: overlap with layer {k-1} ≈ {ov:.0%} < 50 % (the cross-section reaches "
               f"≈{s.protrusion_um:.2f} µm beyond layer {k-1}'s > droplet/2 = {cfg.d * 500.0:.1f} µm; layer height "
               f"{dz_um:g} µm [ASSUMED])")
    elif kind == "flat" and getattr(p, "flat_ledge_um", None) is not None:
        # v1.6 (work-package): the preset carries the coupon's measured ledge
        msg = (f"{who} on k={k}: a flat overhang{_bridge_text(k, bridge)} — the cross-section juts "
               f"≈{s.protrusion_um:.2f} µm beyond layer "
               f"{k-1}'s in one {dz_um:g} µm layer {_along(k, s)} (past "
               f"{_ledge_text(p, lim_um)}; the angle allows {lim_um:.2f} µm)"
               + (_open_text() if ceiling == "open" else
                  f": nothing below holds it — it needs a support built into the part or a geometry change"
                  f"{_closing_text(p, bridge, ceiling)}"))
    elif kind == "flat":
        msg = (f"{who} on k={k}: a flat overhang{_bridge_text(k, bridge)} — the cross-section juts "
               f"≈{s.protrusion_um:.2f} µm beyond layer "
               f"{k-1}'s in one {dz_um:g} µm layer {_along(k, s)} (≥ {FLAT_STEP_ALLOWED:g} × "
               f"the allowed {lim_um:.2f} µm step [ASSUMED])"
               + (_open_text() if ceiling == "open" else
                  f": nothing below holds it — it needs a support built into the part or a geometry change"
                  f"{_closing_text(p, bridge, ceiling)}"))
    elif kind == "jut":
        # v1.6 (D5, process rule): past one step in one layer, within the angle over its triangle — a WARN
        w, pw, sw = window if window is not None else (1, s.protrusion_um, s.slope_deg)
        under = (f"under {FLAT_STEP_ALLOWED:g} × the step [ASSUMED]" if getattr(p, "flat_ledge_um", None) is None
                 else f"within {_ledge_text(p, lim_um)}")             # v1.6 (work-package)
        msg = (f"{who} on k={k}: juts {s.protrusion_um:.2f} µm in one layer; the angle allows {lim_um:.2f} µm "
               f"({p.critical_angle_deg:g}° at the {dz_um:g} µm [ASSUMED] layer height), {_along(k, s)} — a "
               f"warning, not a FAIL: {under}, and over the "
               f"last {w} layers the outline moved {pw:.2f} µm out for {w * dz_um:g} µm of height ({sw:.1f}°, within "
               f"the angle)")
    else:
        if window is not None:
            w, pw, sw = window
            run = (f"the cross-section reaches ≈{s.protrusion_um:.2f} µm beyond layer {k-1}'s, and over the last {w} "
                   f"layers the outline moved {pw:.2f} µm out for {w * dz_um:g} µm of height ({sw:.1f}° < critical "
                   f"{p.critical_angle_deg:g}°)")
        else:
            run = (f"the cross-section reaches ≈{s.protrusion_um:.2f} µm beyond layer {k-1}'s (implied slope "
                   f"≈ {s.slope_deg:.1f}° < critical {p.critical_angle_deg:g}°)")
        msg = (f"{who} on k={k}: an angled build below the critical angle — {run}, {_along(k, s)}; allowed "
               f"{lim_um:.2f} µm per {dz_um:g} µm [ASSUMED] layer{_angled_ceiling_text(p, ceiling)}")
    f = Flag(Severity.FAIL if sev == "fail" else Severity.WARN, "SUPPORT", msg, k=k,
             xy_mm=(float(where[0]), float(where[1])), feature_id=fids[0] if fids else None,
             feature_ids=tuple(fids) if len(fids) > 1 else ())
    if bridge is not None:                     # 1.8 (F3): facts, set only when known (other flags are as before)
        f.ajslice_bridge = bridge
    if ceiling is not None:
        f.ajslice_ceiling = ceiling
    return f


class _Voids:
    """1.8 (F3, triage item 5, RULES B-6; `docs/v1.8/CEILINGS.md`): does the empty space under a ceiling reach the
    outside of the part (a ceiling over open space: a tabletop between legs, a deck between towers, a tunnel's roof),
    or is it closed on every side (a sealed hollow, design rule / design rule / design rule)?

    The empty space of layer j is the plane less its sections (`plan.layers[j].polygons`, as the check reads them):
    its *outside* (what lies outside every outline) and its *hollows* (the holes of the outlines less the islands in
    them).  The space under a ceiling spot of layer k starts in layer k − 1: when the spot lies over layer k − 1's
    outside, it is open at once; else over its hollows, followed through the stack — a hollow of layer j joins each
    hollow of layer j ± 1 it overlaps with positive area, and is open as soon as it overlaps the outside of layer
    j ± 1 (or a layer with nothing in it), or lies on the top layer (open to the sky above).  The substrate below the
    first layer closes it.  Nothing found open: sealed.  Worked out only for the SUPPORT FAIL spots that are bridges
    (`_bridge`), lazily, layer by layer; every answer is kept for every hollow the walk met (they are one connected space)."""

    def __init__(self, sections: dict):
        self.sections = sections
        ks = sorted(sections)
        self.first, self.top = (ks[0], ks[-1]) if ks else (0, -1)
        self._layers: dict = {}
        self._known: dict = {}                 # (j, i) → True (open) / False (sealed)

    def layer(self, j: int):
        """(the outlines filled — None when the layer is empty, prepared —, its hollows, an STRtree of them) of layer
        j.  One polygon: its holes are the hollows (no island can lie in them)."""
        if j not in self._layers:
            ps = [q for g in (self.sections.get(j) or []) if g is not None and not g.is_empty
                  for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty]
            if not ps:
                self._layers[j] = (None, [], None)
            else:
                if len(ps) == 1:
                    F = shapely.Polygon(ps[0].exterior)
                    H = [shapely.Polygon(r) for r in ps[0].interiors]
                else:
                    U = shapely.union_all(ps)
                    F = shapely.union_all([shapely.Polygon(q.exterior) for q in shapely.get_parts(U)
                                           if q.geom_type == "Polygon"])
                    H = list(shapely.get_parts(F.difference(U)))
                H = [h for h in H if h.geom_type == "Polygon" and h.area > AREA_EPS_MM2]
                shapely.prepare(F)
                shapely.prepare(H)
                self._layers[j] = (F, H, shapely.STRtree(H) if H else None)
        return self._layers[j]

    @staticmethod
    def _past(g, F) -> bool:
        """Whether `g` reaches past the filled outlines F with positive area (contains first: the cheap answer)."""
        return F is None or (not F.contains(g) and g.difference(F).area > AREA_EPS_MM2)

    def _over(self, j: int, g) -> list:
        _F, H, tree = self.layer(j)
        if tree is None:
            return []
        out = []
        for i in sorted(int(x) for x in tree.query(g, predicate="intersects")):
            h = H[i]
            if h.contains(g) or g.contains(h) or h.intersection(g).area > AREA_EPS_MM2:
                out.append(i)                  # (each has area above the tolerance: containing is overlapping)
        return out

    def reaches_outside(self, k: int, region) -> Optional[bool]:
        """True: the space under `region` (a spot of layer k) reaches the outside; False: it is closed on every side;
        None: `region` lies over no empty space of layer k − 1 (not a ceiling over anything)."""
        F, _H, _t = self.layer(k - 1)
        if self._past(region, F):
            return True
        start = [(k - 1, i) for i in self._over(k - 1, region)]
        if not start:
            return None
        for node in start:
            if self._known.get(node):
                return True
        if all(node in self._known for node in start):
            return False
        # the walk goes up first (most open space opens to the sky): a hollow's own step down is taken only when no
        # step up is left (`later`); every step is still taken before "sealed" is said
        seen, todo, later, out = set(start), list(start), [], False
        while (todo or later) and not out:
            if todo:
                j, i, n = *todo.pop(), None
            else:
                j, i, n = later.pop()
            if n is None and (j, i) in self._known:
                if self._known[(j, i)]:
                    out = True
                    break
                continue                       # a hollow already followed to its end, closed (and all it joins)
            h = self.layer(j)[1][i]
            if n is None:
                later.append((j, i, j - 1))
                n = j + 1
            if n > self.top:
                out = True                     # the top layer: open to the sky above
                break
            if n < self.first:
                continue                       # the substrate closes it
            if self._past(h, self.layer(n)[0]):
                out = True                     # it reaches the outside of layer n
                break
            for i2 in self._over(n, h):
                if (n, i2) not in seen:
                    seen.add((n, i2))
                    todo.append((n, i2))
        for node in seen:                      # every hollow met is connected to the start: one answer for all
            self._known[node] = out
        return out


def _ceilings(results: list, sections: dict, cfg: _SupCfg) -> None:
    """1.8 (F3, triage item 5): every SUPPORT FAIL spot that is a bridge (`_bridge`: flat, or an angled FAIL — a
    shallow ceiling) gets the fact whether the space under it is open or sealed (`_Voids`), on its flag
    (``ajslice_ceiling``) and on its spot (``OverhangSpot.ajslice_ceiling``), and its flag's words say so (`_flag`).
    Severity, layer, spot, place and every other field are the flag's as before: the flag is made again from the same
    record with the fact added.  In place on `results` ([(flags, n, record)])."""
    voids = None
    for res in results:
        flags, _n, rec = res[0], res[1], res[2]
        if rec is None or not flags:
            continue
        for i, f in enumerate(flags):
            bridge = getattr(f, "ajslice_bridge", None)
            if bridge is None or i >= len(rec.spots) or rec.spots[i].polygon is None:
                continue
            if voids is None:
                voids = _Voids(sections)
            o = voids.reaches_outside(rec.k, rec.spots[i].polygon)
            if o is None:
                continue
            ceiling = "open" if o else "sealed"
            kind = rec.spot_kind[i]
            nf = _flag(rec.k, rec.spots[i], kind, rec.spot_severity[i], rec.spot_fids[i], rec.spot_where[i], rec,
                       cfg, rec.spot_window[i] if kind != "jut" else rec.spot_jut_window[i], bridge, ceiling)
            if (nf.severity, nf.k, nf.xy_mm, nf.feature_id, nf.feature_ids) != \
                    (f.severity, f.k, f.xy_mm, f.feature_id, f.feature_ids):
                continue                       # (never: the same record makes the same flag; kept as it was)
            flags[i] = nf
            rec.spots[i].ajslice_ceiling = ceiling


def support_chunk(jobs: list[tuple], cfg: _SupCfg, stop=None) -> list[tuple]:
    """Worker entry point (top-level, spawn-safe): jobs = [(k, z, polygons k, items k, polygons k−1,
    items k−1, dz, [(j, polygons k−j, items k−j) for j = 2 … w], layer k's printed-over gaps)]; returns one `_support_layer` result per job done
    (fewer when `stop()`)."""
    out = []
    for job in jobs:
        if stop is not None and stop():
            break
        out.append(_on_layer(job[0], _support_layer, *job[:7], cfg, *job[7:]))
    return out


def _on_layer(k: int, fn, *a):
    """v1.8 (E5): fn(*a); an error it raises names layer k (``exc.ajslice_layer``, kept through a worker's pickle) so
    the pipeline's CHECK_ERROR flag can sit on that layer too.  The result and every other path are unchanged."""
    try:
        return fn(*a)
    except Exception as exc:
        if getattr(exc, "ajslice_layer", None) is None:
            _name_layer(exc, k)
        raise


def _name_layer(exc: BaseException, k: int) -> bool:
    """Write layer k on an error a check raised; False when the exception takes no attribute (then the model's
    CHECK_ERROR flag alone names the check).  2026-12-03: split out of `_on_layer`, whose handler was a bare
    ``except: pass`` — the form `test_v172_cleanup` forbids in the slicer; nothing else changes (the error is raised
    again by the caller either way)."""
    try:
        exc.ajslice_layer = int(k)
    except Exception:
        return False
    return True


def _rule_text(p) -> str:
    # v1.6 (work-package): the rule in one plain sentence
    if getattr(p, "flat_ledge_um", None) is not None:
        # v1.6 (work-package): the preset's measured ledge replaces the assumed FLAT_STEP_ALLOWED band
        return (f"Each layer, with its drops counted at their printed width, may stick out past what prints on the "
                f"layer below by one step (layer height / tan {p.critical_angle_deg:g}°): past that it is a warning, a "
                f"FAIL when it juts more than the {float(p.flat_ledge_um):g} µm ledge that stood on the calibration "
                f"coupon (measured) in one layer or has nothing below it, and a FAIL when over every run of 2 to "
                f"{ANGLE_WINDOW_LAYERS} layers it moves out faster than one step a layer; tiny facet slivers are "
                f"ignored [ASSUMED: the {ANGLE_WINDOW_LAYERS}-layer limit].")
    return (f"Each layer, with its drops counted at their printed width, may stick out past what prints on the layer "
            f"below by one step (layer height / tan {p.critical_angle_deg:g}°): past that it is a warning, a FAIL when "
            f"it is {FLAT_STEP_ALLOWED:g} or more steps in one layer or has nothing below it, and a FAIL when over "
            f"every run of 2 to {ANGLE_WINDOW_LAYERS} layers it moves out faster than one step a layer; tiny facet "
            f"slivers are ignored [ASSUMED: the {FLAT_STEP_ALLOWED:g}-step and {ANGLE_WINDOW_LAYERS}-layer limits].")


def check_support(plan: BuildPlan, *, on_layer=None, pool=None) -> SupportReport:
    """SUPPORT flags for a sliced plan from the cross-sections (needs plan.layers for the z spacing;
    parametric plans → none).

    v0.3: ``on_layer(done, total, k, None)`` after every checked layer (serial) / finished chunk
    (parallel; may raise `progress.Cancelled`); ``pool`` = a `slicer.parallel.LazyPool` (identical result)."""
    p = plan.profile
    d = p.droplet_mm
    rep = SupportReport()
    if not plan.layers:
        return rep
    z_of = {L.k: L.z_mm for L in plan.layers}
    sections = {L.k: L.polygons for L in plan.layers}
    closed = {L.k: list(getattr(L, "filled_holes", None) or []) for L in plan.layers}    # 1.8 (design rule): last gaps
    tanc = math.tan(math.radians(p.critical_angle_deg))
    items: dict[int, list[_Item]] = {}
    lw = float(p.line_width_mm)               # a path deposits one trace of the printed line width (maintainer 23:44)
    for f in plan.paths:
        items.setdefault(f.k, []).append(_Item(f.id or f"path@{f.k}", _centreline(f), lw / 2.0, True))
    from ..rules.constraints import step_below_critical
    for c in plan.columns:
        prev = None
        for (k, x, y) in c.centers:
            # v1.6 (work-package): a drop is ANGLE's alone where it repeats its column's drop below — same ArcR and the same
            # centre; a column's first drop, a moved drop (a lean) are checked.  v1.6 (work-package): the ArcR is the
            # column's on that layer (`Column.radius_at`), so a drop whose size changed is checked too
            r = c.radius_at(k)
            same = (prev is not None and prev[0] == k - 1 and abs(x - prev[1]) <= SAME_DROP_TOL_MM
                    and abs(y - prev[2]) <= SAME_DROP_TOL_MM and r == prev[3])
            if not same and prev is not None and prev[0] == k - 1 and r <= prev[3]:
                # v1.6 (work-package fix 3, one cause one verdict): a moving drop, no wider than the drop below, whose step
                # is already an ANGLE FAIL of its column on this layer is ANGLE's — SUPPORT does not repeat it.  A
                # moving drop whose step ANGLE passes (an uneven step of a leaning strut) stays SUPPORT's (item 2)
                dz_c = (z_of[k] - z_of[k - 1]) if (k in z_of and k - 1 in z_of) else p.layer_height_mm
                same = step_below_critical(p, x - prev[1], y - prev[2], dz_c)
            items.setdefault(k, []).append(_Item(c.id, Point(x, y), r, not same, True))
            prev = (k, x, y, r)
    ks = sorted(z_of)
    if len(ks) > 1:
        rep.limit_um = round((z_of[ks[1]] - z_of[ks[0]]) / tanc * 1000.0, 4)
    rep.overlap_limit_um = round(d / 2.0 * 1000.0, 4)
    rep.rule = _rule_text(p)
    rep.basis = (f"per-layer step of what prints vs the layer below (routing-independent, v0.4; v1.6 the same kind on "
                 f"both): the part of layer k's sliced section and its drops' printed discs (stroke/2 + ArcR - "
                 f"droplet/2) farther than dz/tan({p.critical_angle_deg:g}°) from layer k-1's section and printed discs, "
                 f"with dz = the user's layer-height estimate {p.layer_height_um:g} µm [ASSUMED]; protrusion, slope "
                 f"and overhanging outline per spot; layer 0, drops repeating the drop below and drops whose step "
                 f"FAILs ANGLE (ANGLE's) excluded (ours)")
    cfg = _SupCfg(d, tanc, p)
    jobs = []
    for k in sorted(items):
        if k == 0 or k == ks[0] or k not in z_of:
            continue
        if not any(it.checked for it in items[k]):
            continue
        dz = (z_of[k] - z_of[k - 1]) if (k - 1 in z_of) else p.layer_height_mm
        jobs.append((k, dz))
    from .parallel import run_adaptive
    n = len(jobs)

    def args(i: int) -> tuple:
        k, dz = jobs[i]
        w = max(1, min(ANGLE_WINDOW_LAYERS, k - ks[0]))           # v0.4.2: the triangle's run (layers)
        win = [(j, sections.get(k - j) or [], items.get(k - j, [])) for j in range(2, w + 1)]   # v1.6: every run
        return (k, z_of[k], sections.get(k) or [], items.get(k, []), sections.get(k - 1) or [],
                items.get(k - 1, []), dz, win, closed.get(k) or [])

    def serial_one(i: int):
        a = args(i)
        return _on_layer(a[0], _support_layer, *a[:7], cfg, *a[7:])

    def make_task(a: int, b: int) -> tuple:
        return ("ajslice.slicer.support.support_chunk", ([args(i) for i in range(a, b)], cfg))

    def on_done(done: int, i: int) -> None:
        if on_layer is not None:
            on_layer(done, n, jobs[i][0], None)

    results = run_adaptive(n, serial_one, make_task, pool, "support", on_done)
    _ceilings(results, sections, cfg)          # 1.8 (F3): open space or a sealed hollow, as a fact and in words
    worst = 0.0
    for res in results:
        flags, n_checked, rec = res
        rep.n_refine += int(getattr(res, "n_refine", 0))
        rep.flags.extend(flags)
        rep.n_checked += n_checked
        rep.n_fail += sum(1 for f in flags if f.severity == Severity.FAIL)
        rep.n_warn += sum(1 for f in flags if f.severity == Severity.WARN)
        if rec is not None:
            rep.layers[rec.k] = rec
            rep.n_noise += rec.n_noise
            for s, kind in zip(rec.spots, rec.spot_kind):
                if kind != "floating" or not rec.below_empty:
                    if math.isfinite(s.protrusion_um):
                        worst = max(worst, s.protrusion_um)
    rep.max_step_um = round(worst, 4) if worst > 0 else None
    return rep
