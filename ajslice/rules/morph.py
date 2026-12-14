"""ajslice.rules.morph — the printability calculus as small operations on layer sets (docs/explanation/slicing-and-rules.md).

Each function is pure: shapely geometries in (millimetres, as the rest of the package), geometries or numbers out.
Every process value — the allowed step δ, the droplet, the line width, the minimum trace, the clearance — is an
argument; `rules_from_profile` reads them from a `ProcessProfile` and the registered constants of the checks that do
the same thing today, so a caller never types one.  No function here reads a number of this module: the one
module-level numbers, `ROTATION_TOL_UM` and `IDEMPOTENCE_TOL_SAGITTAS`, are the tolerances the tests of this module
measured (registered in `ajslice/assumptions.py`; read by the tests only).

Nothing in the program calls this module yet (package D4: built and compared, `docs/explanation/slicing-and-rules.md`;
a later package replaces a check only where that table says the two agree on every layer).

Conventions (as the existing code where it does the same thing):
* a grown or shrunk set is a shapely buffer with round joins and `quad_segs` points per quarter circle — 16, the
  SUPPORT check's `QUAD_SEGS` (slicer/support.py:81); the arcs are chords inside the true disc, so a grown set is up
  to r · (1 − cos(π / (4 · quad_segs))) short of the exact one (2.9 nm at δ = 2.38 µm, ours);
* "reaches beyond r" is judged against the set grown by r / cos(π / (4 · quad_segs)), which holds the exact one: a
  part outside it is farther than r for certain, and a part between the two is within r up to that error (the
  existing check measures the same thing by sampling the outline, slicer/support.py:547);
* a union that GEOS refuses is redone on the 0.1 µm grid exactly as `slicer.widen._union` does (slicer/widen.py:81,
  `_on_grid` at slicer/widen.py:118), by calling it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import shapely
from shapely.geometry import Point, Polygon

#: the largest change of a result under a rotation about z (or a translation) that the tests of this module allow, µm:
#: the mean distance between the moved result and the result of the moved layers (area of their difference over the
#: outline).  GEOS lays a buffer's chords from each edge's own direction and coordinates, so moving the layers moves
#: them a little.  Measured by `test_v18_morph` (presets 300 and 300-LFP, its SYNTHETIC layers, 7 angles, one
#: translation): 0.0086 µm at most either way (ours, 2026-11-30); set at about twice that [ASSUMED] (ours)
ROTATION_TOL_UM = 0.02
#: opening (closing) an opened (closed) set again moves it by at most this many chord sagittas r (1 − cos(π / (4 ·
#: quad_segs))) — 0.033 µm at r = 27.5 µm (ours); measured 1.88 by `test_v18_morph` on the same layers, set at about
#: twice that [ASSUMED] (ours).  The exact operations are idempotent; the polygon ones are within this
IDEMPOTENCE_TOL_SAGITTAS = 4.0


# --------------------------------------------------------------------------------------------------------- the values
@dataclass(frozen=True)
class Rules:
    """Every number the operations use, in mm (mm² for areas), read once from a profile (`rules_from_profile`)."""

    step: float            # δ = layer height / tan(critical angle)
    layer: float           # the layer height used for δ
    droplet: float         # d
    line: float            # L, printed width of one trace
    trace: float           # t, the minimum trace
    stroke: float          # s_A, printed stroke of one Arc
    clearance: float       # c, the plain clearance
    clearance_n: float     # c(n), the clearance grown with the stack height
    flat_factor: float     # a one-layer jut of this many δ FAILs (support.FLAT_STEP_ALLOWED)
    window_layers: int     # the triangle's longest run (support.ANGLE_WINDOW_LAYERS)
    noise_edge: float      # a spot with an edge under this … (support.NOISE_EDGE_DROPLETS × d)
    noise_area: float      # … and an area under this is facet noise (support.NOISE_AREA_DROPLETS2 × d²)
    ledge: Optional[float] # the preset's measured ledge (`flat_ledge_um`), or None
    area_eps: float        # parts smaller than this are numerical (support.AREA_EPS_MM2)
    quad_segs: int         # points per quarter circle of a grown set (support.QUAD_SEGS)


def allowed_step(layer_mm: float, critical_angle_deg: float) -> float:
    """δ = h / tan θc, how far a layer may stand past the layer below and stay at or above the critical angle (RULES
    P-3).  As `slicer.support._support_layer` (slicer/support.py:599: ``dz / cfg.tanc``) and `ProcessProfile.max_dx_mm`
    without a measured lean step (model.py:266).  0 for a zero layer."""
    if layer_mm <= 0:
        return 0.0
    return layer_mm / math.tan(math.radians(critical_angle_deg))


def rules_from_profile(profile, n_layers: int = 1, layer_mm: Optional[float] = None) -> Rules:
    """The values of `profile` (a `model.ProcessProfile`) and of the registered constants of the checks, as a
    `Rules`.  `n_layers` = the stack height for the grown clearance c(n) (`ProcessProfile.clearance_at_mm`,
    model.py:361); `layer_mm` = the real slice spacing when there is one (`rules.constraints._z_lookup`), else the
    profile's layer height."""
    from ..slicer import support as S
    h = profile.layer_height_mm if layer_mm is None else float(layer_mm)
    d = profile.droplet_mm
    ledge = getattr(profile, "flat_ledge_um", None)
    return Rules(step=allowed_step(h, profile.critical_angle_deg), layer=h, droplet=d, line=profile.line_width_mm,
                 trace=profile.min_trace_mm, stroke=profile.arc_stroke_mm, clearance=profile.clearance_mm,
                 clearance_n=profile.clearance_at_mm(max(1, int(n_layers))), flat_factor=float(S.FLAT_STEP_ALLOWED),
                 window_layers=int(S.ANGLE_WINDOW_LAYERS), noise_edge=S.NOISE_EDGE_DROPLETS * d,
                 noise_area=S.NOISE_AREA_DROPLETS2 * d * d, ledge=None if ledge is None else float(ledge) / 1000.0,
                 area_eps=S.AREA_EPS_MM2, quad_segs=int(S.QUAD_SEGS))


# ---------------------------------------------------------------------------------------------- set operations
def union(geoms: Iterable):
    """One geometry of `geoms` (None and empties left out), or None when nothing is left.  `slicer.widen._union`
    (slicer/widen.py:81): GEOS's union, redone on the 0.1 µm grid only when GEOS refuses it."""
    from ..slicer.widen import _union
    gs = [g for g in geoms if g is not None and not g.is_empty]
    if not gs:
        return None
    g = _union(gs)
    return None if g is None or g.is_empty else g


def polygons(g) -> list:
    """The polygons of `g` (a polygon, a multipolygon or a collection) in a fixed order (centroid y, then x, as
    `slicer.slice._canonical` orders a layer), empties left out."""
    if g is None or g.is_empty:
        return []
    ps = [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty]
    if g.geom_type == "GeometryCollection":
        ps = [r for q in shapely.get_parts(g) for r in polygons(q)] if not ps else ps
    return sorted(ps, key=lambda q: (round(q.centroid.y, 9), round(q.centroid.x, 9), q.area))


def grow(g, r: float, *, quad_segs: int):
    """g ⊕ r (Minkowski sum with a disc of radius r ≥ 0), round joins: shapely ``buffer(r, quad_segs)`` as the
    SUPPORT band (slicer/support.py:637).  None stays None."""
    if g is None or g.is_empty:
        return None
    return g.buffer(r, quad_segs=quad_segs)


def shrink(g, r: float, *, quad_segs: int):
    """g ⊖ r (erosion by a disc of radius r ≥ 0): ``buffer(−r)``, as `slicer.slice.is_thinner_than`
    (slicer/slice.py:139).  None when nothing is left."""
    if g is None or g.is_empty:
        return None
    out = g.buffer(-r, quad_segs=quad_segs)
    return None if out.is_empty else out


def opening(g, r: float, *, quad_segs: int):
    """(g ⊖ r) ⊕ r: what of g a disc of radius r can sweep.  None when nothing is left."""
    return grow(shrink(g, r, quad_segs=quad_segs), r, quad_segs=quad_segs)


def closing(g, r: float, *, quad_segs: int):
    """(g ⊕ r) ⊖ r: g with every gap narrower than 2 r filled."""
    return shrink(grow(g, r, quad_segs=quad_segs), r, quad_segs=quad_segs)


def outer_radius(r: float, quad_segs: int) -> float:
    """The radius whose buffer polygon holds the exact disc of radius r (its chords touch the circle)."""
    return r / math.cos(math.pi / (4 * quad_segs))


def reaches_beyond(part, base, r: float, *, quad_segs: int, area_eps: float) -> bool:
    """True when some of `part` lies farther than r from `base` for certain: part \\ (base ⊕ r′) has area above
    `area_eps`, with r′ = `outer_radius(r)`.  An empty base: True for any non-empty part."""
    if part is None or part.is_empty:
        return False
    if base is None or base.is_empty:
        return True
    rest = part.difference(base.buffer(outer_radius(r, quad_segs), quad_segs=quad_segs))
    return (not rest.is_empty) and rest.area > area_eps


def protrusion(part, base, *, tol: float, quad_segs: int, area_eps: float) -> float:
    """The farthest `part` reaches from `base` (mm): an upper bound, within `tol` plus the buffer's relative error
    1 / cos(π / (4 · quad_segs)) − 1 (0.12 % at 16, ours) of the true distance — halving on `reaches_beyond`, then
    the outer radius of the last r that held the part.  The SUPPORT check measures the same distance by sampling
    (`slicer.support._protrusion`, slicer/support.py:547).  inf when the base is empty."""
    if part is None or part.is_empty:
        return 0.0
    if base is None or base.is_empty:
        return math.inf
    hi = float(part.hausdorff_distance(base))
    lo = 0.0
    if not reaches_beyond(part, base, lo, quad_segs=quad_segs, area_eps=area_eps):
        return 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if reaches_beyond(part, base, mid, quad_segs=quad_segs, area_eps=area_eps):
            lo = mid
        else:
            hi = mid
    return outer_radius(hi, quad_segs)


# ---------------------------------------------------------------------------------------------- what prints
def printed_disc(x: float, y: float, arc_r: float, droplet: float, stroke: float, *, quad_segs: int):
    """The printed disc of one drop of Arc radius `arc_r`: radius stroke / 2 + ArcR − droplet / 2
    (`model.printed_arc_radius_mm`, model.py:28), drawn as `slicer.support._drop_discs` draws it
    (slicer/support.py:291)."""
    from ..model import printed_arc_radius_mm
    return Point(x, y).buffer(printed_arc_radius_mm(arc_r, droplet, stroke), quad_segs=quad_segs)


def as_printed(section_polys: Sequence, drops: Sequence, droplet: float, stroke: float, *, quad_segs: int):
    """P(k) = S(k) ∪ the printed discs of the layer's drops ((x, y, ArcR) each), or None when the layer is empty —
    `slicer.support._support_region` (slicer/support.py:298) for a layer with design polygons."""
    discs = [printed_disc(x, y, r, droplet, stroke, quad_segs=quad_segs) for (x, y, r) in drops]
    return union(list(section_polys) + discs)


# ---------------------------------------------------------------------------------------------- support (S)
def support_band(below, step: float, *, quad_segs: int):
    """P(k−1) ⊕ δ: where layer k may stand (RULES P-3).  `slicer.support._support_layer`'s ``allowed`` at
    δ ≤ d / 2 (slicer/support.py:600, 637: the code grows by min(δ, d / 2); the calculus by δ)."""
    return grow(below, step, quad_segs=quad_segs)


def unsupported(layer, below, step: float, *, quad_segs: int, area_eps: float, exempt=None) -> list:
    """O(k) = P(k) \\ (P(k−1) ⊕ δ) as polygons (the spots), each larger than `area_eps`; `exempt` (drops judged by
    the column rules, slicer/support.py:638-640) taken out.  An empty layer below: the whole layer."""
    if layer is None or layer.is_empty:
        return []
    band = support_band(below, step, quad_segs=quad_segs)
    O = layer if band is None else layer.difference(band)
    if exempt is not None and not exempt.is_empty and not O.is_empty:
        O = O.difference(exempt)
    return [q for q in polygons(O) if q.area > area_eps]


@dataclass
class Spot:
    """One spot of O(k) and its verdict (the five kinds of the calculus §2)."""

    polygon: object
    kind: str              # "floating", "flat", "jut", "angled" (and "noise", not flagged)
    severity: str          # "fail", "warn" or "" (noise)
    edge: float            # length of the layer's outline over open space inside the spot, mm
    area: float            # mm²
    window: Optional[int] = None   # for a jut: the run j that is within the angle


def support_spots(layer, below, step: float, windows: Sequence, *, flat_factor: float, noise_edge: float,
                  noise_area: float, quad_segs: int, area_eps: float, ledge: Optional[float] = None,
                  exempt=None, closed=None) -> list:
    """The spots of layer k and their kinds — the calculus's (S) with the code's WARN band (§2):

    * floating — the island of P(k) holding the spot does not meet P(k−1) ⊕ δ (or layer k−1 is empty): FAIL;
    * noise — not floating, outline over open space < `noise_edge` and area < `noise_area`: counted, not flagged;
    * flat — reaches beyond `flat_factor` × δ (or beyond the measured `ledge` when there is one): FAIL;
    * jut — for some run j = 2 … in `windows` ([(j, P(k−j)), …]), the spot lies within P(k−j) ⊕ j δ: WARN;
    * angled — no such run: FAIL.

    A spot that does not reach beyond δ for certain (`reaches_beyond`) is the buffer's own error and is dropped, as
    the code drops the "numerical sliver" (slicer/support.py:683-684).  `slicer.support._support_layer`
    (slicer/support.py:590-757) does the same with sampled distances, and grows by min(δ, d / 2).

    1.8 (`docs/explanation/slicing-and-rules.md`): `closed` = the gaps of layer k narrower than one trace that it prints over
    (`closing_gaps`).  Below a layer, what of a spot lies in one is the last gap of a closing — the trace closes it by
    itself — and is taken out; the rest is judged as above, its edge read on the layer with those gaps open."""
    band = support_band(below, step, quad_segs=quad_segs)
    parts = unsupported(layer, below, step, quad_segs=quad_segs, area_eps=area_eps, exempt=exempt)
    if not parts:
        return []
    islands = polygons(layer)
    edge_all = layer.boundary if band is None else layer.boundary.difference(band)
    if closed is not None and not closed.is_empty and band is not None:
        parts = [r for q in parts for r in polygons(q.difference(closed)) if r.area > area_eps]
        if not parts:
            return []
        opened = layer.difference(closed)
        edge_all = opened.boundary.difference(band)
    out: list[Spot] = []
    for part in parts:
        rp = part.representative_point()
        isl = next((q for q in islands if q.intersects(rp)), None)
        floating = band is None or (isl is not None and not isl.intersects(band))
        if not floating and not reaches_beyond(part, below, step, quad_segs=quad_segs, area_eps=area_eps):
            continue
        edge = float(edge_all.intersection(part).length) if not edge_all.is_empty else 0.0
        area = float(part.area)
        if floating:
            out.append(Spot(part, "floating", "fail", edge, area))
            continue
        if edge < noise_edge and area < noise_area:
            out.append(Spot(part, "noise", "", edge, area))
            continue
        lim = flat_factor * step if ledge is None else ledge
        if reaches_beyond(part, below, lim, quad_segs=quad_segs, area_eps=area_eps):
            out.append(Spot(part, "flat", "fail", edge, area))
            continue
        kind, sev, win = "angled", "fail", None
        for j, base in sorted(windows, key=lambda t: -int(t[0])):
            if int(j) < 2 or base is None or base.is_empty:
                continue
            if not reaches_beyond(part, base, int(j) * step, quad_segs=quad_segs, area_eps=area_eps):
                kind, sev, win = "jut", "warn", int(j)
                break
        out.append(Spot(part, kind, sev, edge, area, win))
    return out


def layer_verdict(spots: Sequence) -> str:
    """"fail" when a spot FAILs, "warn" when one warns, else "ok" (slicer/support.py:740-756)."""
    sev = {s.severity for s in spots}
    return "fail" if "fail" in sev else ("warn" if "warn" in sev else "ok")


# ---------------------------------------------------------------------------------------------- minimum feature (M)
def thin_part(region, line: float, *, quad_segs: int, area_eps: float):
    """S \\ ((S ⊖ L/2) ⊕ L/2): the part of `region` thinner than one line (calculus (M)), pieces of at most
    `area_eps` left out; None when there is none.  A sharp convex corner is in it too (the opening rounds it: (1 −
    π / 4) (L / 2)² per square corner, 162 µm² at L = 55 µm, ours).
    No existing function does this before classification; the nearest is `slicer.widen.thin_wall_pieces`
    (slicer/widen.py:362), which measures against the deposits after it."""
    if region is None or region.is_empty:
        return None
    op = opening(region, line / 2, quad_segs=quad_segs)
    rest = region if op is None else region.difference(op)
    return union(q for q in polygons(rest) if q.area > area_eps)


def subtrace_polygon(poly, trace: float) -> bool:
    """The code's whole-polygon sub-trace test, by calling it: minimum-rotated-rectangle short side < t, or an
    erosion by t / 2 that leaves nothing (`slicer.slice._filter_subtrace`, slicer/slice.py:898-916, with
    `polygon_min_width` and `is_thinner_than`, slicer/slice.py:116, 139)."""
    from ..slicer.slice import is_thinner_than, polygon_min_width
    return trace > 0 and (polygon_min_width(poly) < trace or is_thinner_than(poly, trace))


def subtrace_holes(poly, trace: float, *, islands: Optional[Sequence] = None, quad_segs: int = 0,
                   area_eps: float = 0.0) -> list:
    """The holes of `poly` narrower than the minimum trace t, as polygons.

    * ``islands=None`` — the code's rule (`slicer.slice.close_subtrace_holes`, slicer/slice.py:869-895): each hole is
      measured as the polygon of its ring, islands inside it included;
    * ``islands=[…]`` (the other polygons of the layer) — the calculus's rule (§4, §10): the gap is the ring
      less the islands inside it, narrower than t when an erosion by t / 2 leaves nothing of it (needs `quad_segs`
      and `area_eps`)."""
    out = []
    if trace <= 0:
        return out
    for ring in poly.interiors:
        h = Polygon(ring)
        if islands is None:
            if h.area <= 0 or subtrace_polygon(h, trace):
                out.append(h)
            continue
        inner = union([q for q in islands if q.within(h)])
        gap = h if inner is None else h.difference(inner)
        core = shrink(gap, trace / 2, quad_segs=quad_segs)
        if gap.area <= area_eps or core is None or core.area <= area_eps:
            out.append(h)
    return out


def closing_gaps(polys: Sequence, trace: float, *, quad_segs: int, area_eps: float, same_body=None):
    """The gaps of one layer (its polygons, the slicer's sections before the hole rule) narrower than the minimum
    trace t, which the trace prints over (calculus §4, triage items 1 and 2, `docs/explanation/slicing-and-rules.md`), as one
    geometry or None: for each hole of each polygon, the hole less the other polygons lying in it (the ring round an
    island is the gap); it is narrower than t when the code's whole-polygon test says so (`subtrace_polygon`) for a
    hole with no island, or when an erosion by t / 2 leaves nothing of the ring.  Built on shapely alone (with the
    code's predicate for holes without islands), not on `slicer.slice.close_subtrace_holes`, so the two can be
    compared.  1.9 (W25): ``same_body(i, j)`` (indices into `polys`), when given, is the one-body test of the ring rule
    (1.8 F1b): a ring is a gap only when every island in it is the same body as the polygon round it
    (`closing_gaps_stack` gives it from the stack); None = no body test (one layer alone)."""
    idx = [n for n, q in enumerate(polys) if q is not None and not q.is_empty]
    ps = [polys[n] for n in idx]
    out = []
    for i, p in enumerate(ps):
        for ring in p.interiors:
            h = Polygon(ring)
            ins = [j for j, q in enumerate(ps) if j != i and h.contains(q)]
            inner = [Polygon(ps[j].exterior) for j in ins]
            if not inner:
                if h.area <= 0 or subtrace_polygon(h, trace):
                    out.append(h)
                continue
            if same_body is not None and not all(same_body(idx[i], idx[j]) for j in ins):
                continue                                   # a ring between two bodies is left as drawn
            gap = h.difference(union(inner))
            if gap.is_empty or gap.area <= area_eps:
                continue
            core = shrink(gap, trace / 2, quad_segs=quad_segs)
            if core is None or core.area <= 1e-6 * gap.area:
                out.append(gap)
    return union(out)


def bodies_of(layers: Sequence, *, area_eps: float) -> dict:
    """{(k, i): body id} for polygon i of ``layers[k]`` (lists of polygons, k = list index): polygons of neighbouring
    layers whose overlap has area above `area_eps` are one body — the plain overlap of the island graph (step 0), the
    rule `optimize.skeleton.section_bodies` and `slicer.classify._bodies` join sections by; computed here with shapely
    alone, not with `slicer.slice._polygon_bodies`."""
    parent: dict = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k, ps in enumerate(layers):
        for i in range(len(ps)):
            find((k, i))
        if k == 0:
            continue
        lo = [q for q in layers[k - 1]]
        if not lo or not ps:
            continue
        tree = shapely.STRtree(lo)
        for i, q in enumerate(ps):
            for j in sorted(int(x) for x in tree.query(q, predicate="intersects")):
                if q.intersection(lo[j]).area > area_eps:
                    ra, rb = find((k, i)), find((k - 1, j))
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    return {key: find(key) for key in list(parent)}


def closing_gaps_stack(layers: Sequence, trace: float, *, quad_segs: int, area_eps: float) -> list:
    """`closing_gaps` of every layer of a stack (``layers[k]`` = its polygons) with the ring rule's one-body test
    (1.8 F1b; 1.9 W25): a ring round islands is a gap only when every island in it is the same body as the polygon
    round it (`bodies_of`); a hole with no island is judged alone, as before.  A list of geometries or None."""
    ls = [[q for q in (ps or []) if q is not None and not q.is_empty] for ps in layers]
    body = bodies_of(ls, area_eps=area_eps)
    return [closing_gaps(ps, trace, quad_segs=quad_segs, area_eps=area_eps,
                         same_body=lambda i, j, k=k: body[(k, i)] == body[(k, j)]) for k, ps in enumerate(ls)]


# ---------------------------------------------------------------------------------------------- gaps
def close_pairs(pieces: Sequence, clearance: float) -> list:
    """[(i, j, edge gap)] for every pair of `pieces` (printed footprints) closer than `clearance`, i < j, in order —
    edge to edge of what prints (RULES P-11), as `rules.constraints.check_column_clearance` measures two pillars
    (constraints.py:423) and `check_path_clearance` two paths (constraints.py:562), without their 1 nm slack."""
    out = []
    if len(pieces) < 2:
        return out
    tree = shapely.STRtree(list(pieces))
    for i, a in enumerate(pieces):
        for j in sorted(int(x) for x in tree.query(a, predicate="dwithin", distance=clearance)):
            if j <= i:
                continue
            g = float(a.distance(pieces[j]))
            if g < clearance:
                out.append((i, j, g))
    return out


def gap_closing(region, clearance: float, *, quad_segs: int, area_eps: float):
    """closing(S, c / 2) \\ S: the gaps of `region` narrower than the clearance, which would fuse (calculus §4);
    None when there are none."""
    if region is None or region.is_empty:
        return None
    cl = closing(region, clearance / 2, quad_segs=quad_segs)
    rest = None if cl is None else cl.difference(region)
    return None if rest is None else union(q for q in polygons(rest) if q.area > area_eps)


# ---------------------------------------------------------------------------------------------- the island graph
@dataclass
class IslandGraph:
    """Islands (k, i) of each layer, links (k−1, i) → (k, j) and their events (calculus §5)."""

    islands: dict                       # k → [polygon, …] (the `polygons` order)
    below: dict                         # (k, j) → [(k − 1, i), …]
    above: dict                         # (k, i) → [(k + 1, j), …]
    events: list                        # [(k, i, event)], event in start, merge, split, sideways, end

    def of(self, event: str) -> list:
        return [(k, i) for k, i, e in self.events if e == event]

    def bodies(self) -> list:
        """The connected components of the links: lists of (k, i), each sorted, sorted by their first member."""
        parent: dict = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for k, isl in self.islands.items():
            for i in range(len(isl)):
                find((k, i))
        for node, lows in self.below.items():
            for lo in lows:
                ra, rb = find(node), find(lo)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        groups: dict = {}
        for node in sorted(parent):
            groups.setdefault(find(node), []).append(node)
        return sorted((sorted(v) for v in groups.values()), key=lambda g: g[0])


def island_graph(layers: Sequence, step: float, *, quad_segs: int, area_eps: float, first: int = 0) -> IslandGraph:
    """The island graph of a stack: `layers[k]` = P(k) (a geometry or None), k from `first`.  Island I of layer k
    links to island J of layer k − 1 when I ∩ (J ⊕ δ) has area above `area_eps` (`step` = δ; 0 = plain positive
    overlap, as `optimize.skeleton.section_bodies` and `slicer.classify._bodies` join sections, skeleton.py:768,
    classify.py:2114).  Events: *start* (no link below, k > first), *merge* (two or more links below), *split* (two
    or more links above, on the lower island), *sideways* (one or more links, and I reaches beyond δ from the whole
    layer below), *end* (no link above, below the top layer)."""
    isl = {first + n: polygons(g) for n, g in enumerate(layers)}
    ks = sorted(isl)
    below: dict = {}
    above: dict = {}
    events: list = []
    for k in ks:
        lo = isl.get(k - 1, [])
        grown = [grow(q, step, quad_segs=quad_segs) if step > 0 else q for q in lo]
        tree = shapely.STRtree(grown) if grown else None
        for j, q in enumerate(isl[k]):
            links = []
            if tree is not None:
                for i in sorted(int(x) for x in tree.query(q, predicate="intersects")):
                    if q.intersection(grown[i]).area > area_eps:
                        links.append((k - 1, i))
            below[(k, j)] = links
            for lnk in links:
                above.setdefault(lnk, []).append((k, j))
    whole = {k: union(isl[k]) for k in ks}
    top = ks[-1] if ks else first
    for k in ks:
        for j, q in enumerate(isl[k]):
            links = below[(k, j)]
            if not links and k > first:
                events.append((k, j, "start"))
            if len(links) >= 2:
                events.append((k, j, "merge"))
            if links and step > 0 and reaches_beyond(q, whole.get(k - 1), step, quad_segs=quad_segs,
                                                      area_eps=area_eps):
                events.append((k, j, "sideways"))
            if len(above.get((k, j), [])) >= 2:
                events.append((k, j, "split"))
            if k < top and not above.get((k, j)):
                events.append((k, j, "end"))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return IslandGraph(isl, below, above, events)
