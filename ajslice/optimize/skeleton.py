"""
ajslice.optimize.skeleton — G3 `abstract_members`: a truss (Eiffel legs, braces, a spire) redesigned so it prints
(docs/PLAN_v1.0.md §3 G3).

The Eiffel: individual truss elements become solid printed legs that build at the critical angle; the tip, still at
a failing angle, becomes a pointed angled strut that looks the same.  The rule for every operator: a detail is never
removed, it is redesigned to keep the general appearance.  So no member is deleted: a truss REGION too fine to print becomes solid, a strut that leans too
far is re-angled, a spire becomes a pointed pillar column.

Method (ours):
1. **member graph (slice skeleton)** — the section parts of consecutive layers that overlap (within 2 × the step
   limit) are linked (networkx DiGraph); the graph is cut into chains at every merge / split: each chain is one member
   (a leg segment, a brace, a crossing, a plate …), exact at the slice resolution.  (The brief's voxel skeleton at
   bead / 2 cannot see the scaled members — 9 µm legs and 5 µm braces of the tower at 500 µm — so the voxel skeleton,
   `skimage.morphology.skeletonize` 3D of the printable form, is reported as a cross-check: `build_skeleton`.)
2. **classes** — a member is *thin* when the median width (largest inscribed circle) of its parts is below one printed
   line L, else *wide* (a plate when thinner in z than half its width, else a solid).  Thin members: a *column* leans
   at ≥ θc − COLUMN_TOL_DEG (principal axis of its parts' points vs the substrate), a *tip* is a column with nothing
   above it (a spire), a *brace* leans below θc, a *cross* joins braces only (where two braces cross).  Columns joined
   vertically through junctions form a leg.
3. **redesign** —
   * legs, plates, solids → sections: each part narrower than L drawn at L on its own outline (buffered by
     (L − width) / 2 — what the nozzle prints of it), each truss region (parts within one line L of each other in the
     design) closed by half the clearance on its own — the solid per-layer envelope of the region, its outline kept;
     separate regions are never bridged, so legs stay legs and the openings between them (the Eiffel's arches) stay
     open ("solid printed legs"; intent "solid": the whole layer is closed by the clearance);
   * braces → explicit pillars (`PillarSpec`) re-angled to θc + ANGLE_MARGIN_DEG: the lower end on its parent leg, the
     upper end moved up its parent (or the lower end down its own) as little as possible; a brace whose new pillar
     lies inside the solid legs is part of the solid region there (intent "solid": every brace joins the solid);
     never dropped;
   * tips → one pillar column whose drop radius tapers from max(L/2, its base) to `min_drop_r` (droplet/2, its
     polygon never under the min trace) at the top (stepped PillarSpecs), its drift clamped to 90 % of the step limit
     per layer — the "pointed angled strut";
4. **build at θc** — `support_below` (this module; G1 `widen_below` first with ``widen="g1"``), top-down, δ = h /
   tan θc: an overhang reaching ≤ ARCH_REACH_L lines past the layer below is carried by a slope (0.97 δ per layer)
   TOWARD that material — an arch between legs, a vault over a hole, a buttress under a ledge; a farther one by a cone
   straight down whose tip keeps a core of the min printable width down to the next section or the substrate
   (supports stay part of the print) — a slope never ends in mid-air.  Every new layer is cleaned the way the
   slicer will see it (`clean_section`: numerical crumbs dropped, parts narrower than the min trace drawn at one line).
   **Openings** (``keep_openings``, default on; not for intent "solid"): the arches of the front and side silhouettes
   (gaps between legs closed above, `silhouette_openings`) are cut down to pointed arches — from a point under each
   roof, widening downward by ≤ OPENING_SLOPE_FRACTION × δ per layer and side — and the supports never enter those
   see-through tunnels (`openings_exclude`), so they come down onto the legs and the arches stay open (coordinator,
   fix round 2).

Every number that is our choice is a module constant marked [ASSUMED] (ours).  Units: mm in geometry, µm in text.
Shared helpers for G4 / G5: `numbers`, `thicken_section`, `support_below`, `clean_section`,
`steady_compact`, `stand`, `make_printable`, `section_bodies`, `count_fail_layers`, `volume_iou`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon

from .contracts import OpReport, PillarSpec, SectionStack
from .registry import register
from .stack import EMPTY, as_section, bounds_xy, derive, layer_geometry, raster_section, section_parts, volume_mm3
from ..progress import poll

# --------------------------------------------------------------------------- #
# constants (ours)
# --------------------------------------------------------------------------- #
#: voxel pitch of the skeleton: L / VOXEL_PER_L, coarser only when the grid would exceed VOXEL_MAX cells [ASSUMED]
VOXEL_PER_L = 6.0
VOXEL_MAX = 6_000_000
#: a dangling skeleton branch shorter than this many line widths is a spur of the thinning, not a member [ASSUMED]
SPUR_L = 1.5
#: junction clusters bigger than this many voxels are medial sheets (plates / solids) [ASSUMED]
SHEET_VOXELS = 12
#: re-angled struts lean at the critical angle + this margin (°) so float noise never fails them [ASSUMED]
ANGLE_MARGIN_DEG = 2.0
#: a column member (a leg) leans at ≥ θc − this tolerance (°) — the skeleton is voxel-accurate [ASSUMED]
COLUMN_TOL_DEG = 3.0
#: the tip column drifts at most this fraction of the step limit per layer (the "lean clamped") [ASSUMED]
TIP_DRIFT_FRACTION = 0.9
#: tip radius steps (one PillarSpec per step, radius decreasing) — at most this many [ASSUMED]
TIP_MAX_STEPS = 8
#: support_below: erode by this fraction of the step limit (slightly steeper than θc) [ASSUMED]
WIDEN_FRACTION = 0.97
#: min_drop_r: a drop's polygon stays this share wider than the min trace (float noise in the thin tests) [ASSUMED]
DROP_R_MARGIN = 0.01
#: support_below: the narrowest support core = this × max(min trace, droplet) [ASSUMED] (5 % over: float noise)
CORE_FACTOR = 1.05
#: support_below: an overhang reaching at most this many line widths past the layer below is carried by a slope
#: TOWARD that material (an arch / vault / buttress); a farther one by a cone straight down (+ a core) [ASSUMED]
ARCH_REACH_L = 3.0
#: added material is simplified to this share of the step limit (vertices of repeated buffers) [ASSUMED]
SIMPLIFY_FRACTION = 0.02
#: sanitize_section: a section GEOS cannot use as is is snapped to this grid (1 nm) as a last resort [ASSUMED]
SANITIZE_GRID_MM = 1e-6
#: sanitize_section: parts smaller than this (mm², = 1e-6 µm²) are numerical dust and dropped [ASSUMED]
SANITIZE_MIN_AREA_MM2 = 1e-12
#: silhouette openings (G3): a kept arch widens downward by at most this share of the step limit per layer and side —
#: under 1/√2, so the supports at the corner of a front and a side tunnel also find the layer below [ASSUMED]
OPENING_SLOPE_FRACTION = 0.68
#: v1.1 F1: G1 and the repair keep every front / side opening at least this many min traces wide (ours [ASSUMED]; the
#: G3 / G4 default stays one line width)
KEEP_OPENING_MIN_W_MT = 0.5
#: steady_compact: parts within this × the pillar max diameter may become pillar drops in the slicer (its strut rule
#: un-tilts a leaning section first, so ours is looser) [ASSUMED]
COMPACT_SLACK = 1.35
#: clean_section: micro-gaps narrower than 2 × this are closed (numerical seams of unions, 0.1 µm) [ASSUMED]
CLEAN_EPS_MM = 1e-4
#: buffer resolution (segments per quarter circle) for the printable form / supports [ASSUMED]
QUAD = 8


# --------------------------------------------------------------------------- #
# shared helpers (G3 / G4 / G5)
# --------------------------------------------------------------------------- #
def _cancelled(cancel, what: str = "abstract_members") -> None:
    if cancel is not None and cancel():
        from ..progress import Cancelled
        raise Cancelled(f"{what} cancelled")


def _polygons_in(g) -> list:
    """Every Polygon inside a geometry (collections walked), as shapely gives them (possibly invalid)."""
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t == "Polygon":
        return [g]
    if t in ("MultiPolygon", "GeometryCollection"):
        out = []
        for q in g.geoms:
            out.extend(_polygons_in(q))
        return out
    return []


def sanitize_section(g):
    """A section any operator can clip / buffer safely (hardening, coordinator 2026-10-31: a non-watertight Benchy
    reached G3 with a ring GEOS could not build): a valid Polygon / MultiPolygon is returned AS IS (the fast path);
    otherwise rings with fewer than 4 points are dropped, every polygon is made valid on its own (a bow-tie → its two
    triangles; a zero-area ring → nothing) and the parts are unioned; if that is still not valid, the coordinates are
    snapped to a SANITIZE_GRID_MM grid.  Parts with no area are dropped.  Never raises: EMPTY when nothing is left."""
    if g is None:
        return EMPTY
    try:
        if g.is_empty:
            return EMPTY
        if g.geom_type in ("Polygon", "MultiPolygon") and shapely.is_valid(g):
            return g
    except Exception:
        pass
    try:
        parts = []
        for p in _polygons_in(g):
            ext = shapely.get_coordinates(p.exterior)
            if len(ext) < 4 or not np.isfinite(ext).all():
                continue
            holes = [h for h in (shapely.get_coordinates(r) for r in p.interiors) if len(h) >= 4 and np.isfinite(h).all()]
            try:
                q = Polygon(ext, holes)
                parts.append(as_section(shapely.make_valid(q)))
            except Exception:
                continue
        parts = [q for q in parts if not q.is_empty]
        if not parts:
            return EMPTY
        out = as_section(shapely.union_all(parts))
        if not out.is_valid:
            out = as_section(shapely.set_precision(out, SANITIZE_GRID_MM))
        keep = [q for q in section_parts(out) if q.area > SANITIZE_MIN_AREA_MM2]
        return as_section(shapely.union_all(keep)) if keep else EMPTY
    except Exception:
        return EMPTY


def sanitize_sections(sections: list) -> list:
    """`sanitize_section` of every layer (None → EMPTY); the same objects where nothing needed repair."""
    return [sanitize_section(x) for x in sections]


def sanitize_stack(stack: SectionStack, *, snap: bool = False) -> SectionStack:
    """The stack G3 / G4 / G5 work on (never the caller's, which is not changed): every section repaired by
    `sanitize_section`; the stack itself when nothing needed repair.  ``snap``: also snap every coordinate to the
    SANITIZE_GRID_MM grid (1 nm) — that removes the sub-nm vertex clusters a non-watertight mesh slices into (VALID
    sections on which GEOS's clip_by_rect raises "Invalid number of points in LinearRing found 3"), but GEOS's overlays
    run ~2× slower on the snapped outlines (G5 on the link pair 15 → 30 s), so the operators leave it off and clip
    through `_clip`, which falls back when GEOS raises."""
    secs = sanitize_sections(stack.sections)
    if snap:
        out = []
        for g in secs:
            if g.is_empty:
                out.append(g)
                continue
            try:
                q = sanitize_section(as_section(shapely.set_precision(g, SANITIZE_GRID_MM)))
                keep = [p for p in section_parts(q) if p.area > SANITIZE_MIN_AREA_MM2]
                out.append(as_section(shapely.union_all(keep)) if keep else EMPTY)
            except Exception:
                out.append(g)
        secs = out
    elif all(a is b for a, b in zip(secs, stack.sections)):
        return stack
    return derive(stack, sections=secs)


def _clip(g, x0: float, y0: float, x1: float, y1: float):
    """`shapely.clip_by_rect` that never raises and returns a valid section (GEOS may return an invalid result)."""
    try:
        return sanitize_section(shapely.clip_by_rect(g, x0, y0, x1, y1))
    except Exception:
        try:
            return sanitize_section(shapely.clip_by_rect(sanitize_section(g), x0, y0, x1, y1))
        except Exception:
            return sanitize_section(sanitize_section(g).intersection(shapely.box(x0, y0, x1, y1)))


def numbers(profile: Any, n_layers: int = 1) -> dict:
    """The profile's numbers every B4 operator uses (mm): L (printed line, 1 layer), d (droplet), mt (min trace),
    h (layer height), theta (critical angle °), delta (step limit h / tan θc, and the measured lean step when the
    preset has one), clr (plain clearance), clr_n (clearance for features n_layers tall), w_min (narrowest printable
    support core)."""
    L = float(profile.line_width_mm)
    d = float(profile.droplet_mm)
    mt = float(profile.min_trace_mm)
    h = float(profile.layer_height_mm)
    th = float(profile.critical_angle_deg)
    return {"L": L, "d": d, "mt": mt, "h": h, "theta": th, "delta": float(profile.max_dx_mm()),
            "clr": float(profile.clearance_mm), "clr_n": float(profile.clearance_at_mm(max(1, int(n_layers)))),
            "w_min": CORE_FACTOR * max(mt, d)}


def part_width(p, tol: Optional[float] = None) -> float:
    """Width of a polygon part: the diameter of its largest inscribed circle (mm; to within `tol`, default 1 % of the
    part's size, at most 0.25 µm)."""
    if p is None or p.is_empty:
        return 0.0
    try:
        t = float(tol) if tol is not None else max(1e-7, min(math.sqrt(p.area) * 1e-2, 2.5e-4))
        return 2.0 * float(shapely.maximum_inscribed_circle(p, tolerance=t).length)
    except Exception:
        return 2.0 * float(p.area) / max(float(p.length), 1e-12)


def min_drop_r(profile: Any) -> float:
    """The smallest pillar-drop radius G3 draws: droplet / 2, but never a drop whose polygon (PILLAR_SEGMENTS) is
    narrower than the min trace — a drop under the min trace is "thin" to the slicer's widen and to G1, which then
    print / support it as a whole bead of line width (an inverted support cone under the spire's last drops: the truss
    tower's DROPPED + SUPPORT layers after G1)."""
    from .stack import PILLAR_SEGMENTS
    base = max(float(profile.droplet_mm), float(profile.min_trace_mm)) / 2.0
    return base / math.cos(math.pi / PILLAR_SEGMENTS) * (1.0 + DROP_R_MARGIN)


def thicken_part(p, L: float, width: Optional[float] = None):
    """A part narrower than L drawn at L on its own outline (buffered by (L − width) / 2); else the part."""
    w = part_width(p) if width is None else float(width)
    a = (L - w) / 2.0
    if a <= 1e-9:
        return p
    return p.buffer(a, quad_segs=QUAD)


def thicken_section(section, L: float):
    """(printable section, n parts thickened): every part narrower than L drawn at L."""
    parts = section_parts(section)
    out, n = [], 0
    for p in parts:
        q = thicken_part(p, L)
        n += q is not p
        out.append(q)
    return (as_section(shapely.union_all(out)) if out else EMPTY), n


def closing(g, r: float):
    """Morphological closing by a disc of radius r (≥ g), the part's outline kept where it is convex."""
    if g is None or g.is_empty or r <= 0:
        return g if g is not None else EMPTY
    c = g.buffer(r, quad_segs=QUAD).buffer(-r, quad_segs=QUAD)
    return as_section(shapely.union_all([c, g]))


def _core_disc(part, w: float):
    """A disc of diameter w at the centre of `part`'s largest inscribed circle."""
    try:
        mic = shapely.maximum_inscribed_circle(part, tolerance=max(1e-7, min(math.sqrt(part.area) * 1e-2, 2.5e-4)))
        c = shapely.get_point(mic, 0)
    except Exception:
        c = part.representative_point()
    return Point(float(c.x), float(c.y)).buffer(w / 2.0, quad_segs=QUAD)


def _cone(c, er: float, w: float):
    """The layer below a floating component under a straight-down slope: c eroded by er, with a core of width w when
    the erosion is narrower than w."""
    e = c.buffer(-er, quad_segs=QUAD)
    if e.is_empty or part_width(e) < w:
        core = _core_disc(c, w)
        e = shapely.union_all([g for g in (e, core) if not g.is_empty])
    return e


def _local_cone(c, u, er: float, w: float, delta: float):
    """`_cone` of component c near the overhang u, kept within 2δ + w of u: the erosion is computed on the part of c
    near u (a big body is never eroded whole); only when nothing of c is left there does the whole component's cone
    (with its core, centred in the component) take over."""
    x0, y0, x1, y1 = u.bounds
    m = w + 4.0 * delta
    keep = u.buffer(2.0 * delta + w, quad_segs=4)
    cl = _clip(c, x0 - m, y0 - m, x1 + m, y1 + m)
    if not cl.is_empty:
        e = cl.buffer(-er, quad_segs=4).intersection(keep)
        if not e.is_empty and e.area > (0.25 * w) ** 2:
            return e
    return _cone(c, er, w).intersection(keep)


def _reach(u, below, delta: float) -> float:
    """How far an overhang part u reaches from the layer below: the farthest of its vertices, or its inscribed centre
    (a ceiling over a hole is farthest in its middle)."""
    us = shapely.simplify(u, delta / 4.0, preserve_topology=True) if len(shapely.get_coordinates(u)) > 64 else u
    pts = shapely.points(shapely.get_coordinates(us))           # every ring: an annulus reaches farthest inside
    r = float(np.max(shapely.distance(pts, below))) + (delta / 4.0 if us is not u else 0.0) if len(pts) else 0.0
    # a part whose outline stays close to the layer below while it is wide (a ceiling over a hole): its middle is
    # farthest — the inscribed centre; an outward band reaches farthest at its outer outline (the vertices)
    if u.length > 0 and r < 1.5 * u.area / u.length and u.area > delta * u.length:
        try:
            mic = shapely.maximum_inscribed_circle(u, tolerance=max(1e-7, delta / 4.0))
            r = max(r, float(shapely.distance(shapely.get_point(mic, 0), below)))
        except Exception:
            pass
    return max(r, delta)


def support_below(sections: list, profile: Any, *, exclude: Optional[list] = None, w_min: Optional[float] = None,
                  fraction: float = WIDEN_FRACTION, arch_reach_l: float = ARCH_REACH_L,
                  limit_fraction: float = 1.0, cancel=None, printed_holes: bool = True,
                  hole_posts: bool = False) -> tuple[list, list]:
    """Make every layer stand on the one below, top-down, adding material only inside the overhang's own outline:
    for every part u of S'(k) farther than δ from S(k−1) (reaching r_u from it):
    * r_u − f·δ ≤ arch_reach_l × L: the slope goes TOWARD the material below — S'(k−1) gains the part of S'(k) near u
      that lies within r_u − f·δ of S(k−1) (an arch between legs, a vault over a hole, a buttress under a ledge);
    * else (or with nothing below): a cone straight down, erode(c, f·δ) of u's component c; a cone narrower than `w_min`
      (default: the min printable core) keeps a core of that width, so it ends on a vertical support down to the next
      section or the substrate (supports stay part of the print).
    `exclude[k]` (optional): geometry no added material may enter on layer k (G5's open space); `limit_fraction` < 1
    makes every layer stand within that share of δ (steeper than θc — G4's rounds).  Returns (new sections, added area
    per layer mm²)."""
    nb = numbers(profile)
    delta = nb["delta"] * float(limit_fraction)
    er = fraction * nb["delta"]
    w = float(w_min) if w_min is not None else nb["w_min"]
    reach_max = float(arch_reach_l) * nb["L"]
    win = reach_max + 4.0 * delta                      # the slope never looks farther than this from the overhang
    n = len(sections)
    sections = sanitize_sections(sections)                 # layers we did not make: valid before any clip / buffer
    if exclude is not None:
        exclude = sanitize_sections(exclude)
    ex = (lambda k: exclude[k] if exclude is not None and k < len(exclude) and exclude[k] is not None
          and not exclude[k].is_empty else None)
    # every layer as the slicer will print it first (a part narrower than the min trace is widened to one trace by the
    # slicer: the layers below must carry that trace, not the thinner design)
    out = []
    for k, s0 in enumerate(sections):
        s0 = as_section(s0) if s0 is not None else EMPTY
        o = widen_narrow(s0, profile)
        if o is not s0 and ex(k) is not None:
            o = as_section(shapely.union_all([o.difference(ex(k)), s0]))
        out.append(o)
    added = [float(o.area - (as_section(s).area if s is not None else 0.0)) for o, s in zip(out, sections)]
    # v1.6 (fix 2) held a hole narrower than the min trace on a POST (a vertical column of the min printable core
    # under it), because the slicer printed it over and its check called the printed-over hole a flat ceiling.  1.8
    # (E6; the slicer's rule since F1, `slicer.support._closings`): the gap the slicer prints over is the last gap
    # of a closing, which the trace closes by itself — never a ceiling; what of the layer stands past the layer below
    # outside that gap is the layer's own material, held by the slopes below like any overhang.  So by default no post
    # stands under a printed-over hole, and the layer below holds the layer above over such a gap, as the SUPPORT check
    # counts it (its B is the layer with its last gaps printed over): the slopes stand on `printed_over(below)`, so a
    # lid over a last gap needs nothing under it (else a cone's core would run down through the hollow to its floor).
    # ``hole_posts=True`` keeps the 1.6–1.8.2 behaviour exactly (the posts, the slopes on the design's layer below) for a
    # caller that asks for it.  Two do (each measured, ours):
    # * the Solid-body chain of `lowpoly` (`bridged_body`, `lowpoly_rigid`: their `support_below` and `make_printable`
    #   calls), since 2026-12-03 (a gate run): with the new rule there the 72 link runs came back with more warning
    #   flags on designs that were offered before — SYNTH_v170_tilt45 at 300-LFP "Solid body (1 link bridged)" 0 → 20
    #   (all GAP), tilt20 at 300 21 → 31 (GAP 9 → 19), tilt20 at 300-NMC 1 → 10 — and none gained;
    # * the pin loop of a Jointed design, below.
    # Everywhere else the new rule stands (the other Jointed chains of `joints` / `pins`, where the ball-and-socket's
    # "Jointed · 1 pin" went from 37 to 5 warning flags at preset 300 — the posts themselves made 29 GAP warnings —
    # the `support` operator of the hollow-support chain, and the judgements of `openings` / `repair`).
    # The pin loop is `pins._loop_pins`: without its post the loop region of
    # SYNTH_v170_tilt90 at 300-LFP slices into narrow struts — WARN layers 6 → 12, STRUT_DROP at k 85–89 with one drop
    # covering 23–27 % of its section; the post was a min-trace core of ≈600–850 µm² a layer at layers 63–86 (ours).
    # ``printed_holes=False``: no posts either way (G5's first stand of each original body, before the joints are cut).
    from ..slicer.support import NOISE_AREA_DROPLETS2
    hole_min = NOISE_AREA_DROPLETS2 * float(profile.droplet_mm) ** 2   # SUPPORT's noise: a smaller hole is no ceiling
    posts: dict = {}
    # 1.9 (W25): the layer below as the slicer prints it also has its rings of one body printed over (`ring_gaps`, the
    # slicer's ring rule on these layers) — the SUPPORT check's layer below holds them, so the slopes stand on them too.
    # The 1.6 – 1.8.2 path (``hole_posts``) is kept exactly as it was.
    rg = ring_gaps(out, profile) if not hole_posts else [EMPTY] * n
    for k in range(n - 1, 0, -1):
        poll()  # a stop point per unit: the user's stop only
        if k % 8 == 0:
            _cancelled(cancel, "support_below")
        cur = out[k]
        below = out[k - 1]
        if hole_posts and printed_holes and not cur.is_empty:
            cv = printed_over(cur, profile, ex(k), min_area=hole_min)
            ceil = [g for g in ((cv.difference(cur) if cv is not cur else None), posts.get(k))
                    if g is not None and not g.is_empty]
            if ceil:                                   # printed-over holes of layer k and the posts under them
                bv = printed_over(below, profile, ex(k - 1), min_area=hole_min)
                ceil = as_section(shapely.union_all(ceil))
                hang = ceil if bv.is_empty else ceil.difference(bv.buffer(delta, quad_segs=2))
                for u in section_parts(hang):
                    if u.area > (0.1 * delta) ** 2:
                        p_ = _core_disc(u, w)
                        if ex(k - 1) is not None:
                            p_ = as_section(p_.difference(ex(k - 1)))
                        if not p_.is_empty:
                            posts[k - 1] = p_ if k - 1 not in posts else as_section(shapely.union(posts[k - 1], p_))
        if cur.is_empty:
            continue
        adds = []
        if below.is_empty:
            for c in section_parts(cur):
                adds.append(_cone(c, er, w))
        else:
            held_b = below if hole_posts else printed_over(below, profile, ex(k - 1), rings=rg[k - 1])
            U = cur.difference(held_b.buffer(delta, quad_segs=2))
            if U.is_empty or U.area <= 1e-12:
                continue
            comps = section_parts(cur)
            tree = shapely.STRtree(comps) if comps else None

            def comp_of(g):
                hit = tree.query(g.representative_point(), predicate="intersects") if tree is not None else []
                return comps[int(hit[0])] if len(hit) else g
            tiny = (0.1 * delta) ** 2
            for u in section_parts(U):
                if u.area <= 1e-12:
                    continue
                x0, y0, x1, y1 = u.bounds
                local = _clip(below, x0 - win, y0 - win, x1 + win, y1 + win)
                r_u = _reach(u, local, delta) if not local.is_empty else math.inf
                a = None
                if r_u - er <= reach_max:
                    cur_l = _clip(cur, x0 - 2 * delta, y0 - 2 * delta, x1 + 2 * delta, y1 + 2 * delta)
                    a = cur_l.intersection(u.buffer(delta, quad_segs=4)).intersection(
                        local.buffer(max(0.0, r_u - er), quad_segs=4))
                    rem = u.difference(a.buffer(0.999 * delta, quad_segs=4)) if not a.is_empty else u
                    if a.is_empty or rem.area > 0.5 * u.area:
                        a = None                               # the slope cannot reach it inside the outline
                    else:
                        for rp in section_parts(rem):          # what the slope misses: a cone under it
                            if rp.area > tiny:
                                adds.append(_local_cone(comp_of(rp), rp, er, w, delta))
                if a is None:
                    a = _local_cone(comp_of(u), u, er, w, delta)
                adds.append(a)
        if not adds:
            continue
        a = as_section(shapely.union_all(adds))
        if a.is_empty:
            continue
        # buffers pile up vertices; a seam with the layer below must not leave a micro-gap (0.1 µm overlap)
        a = shapely.simplify(a, SIMPLIFY_FRACTION * delta, preserve_topology=True).buffer(CLEAN_EPS_MM, quad_segs=1)
        a = as_section(a)
        if ex(k - 1) is not None:
            a = a.difference(ex(k - 1))
        if a.is_empty:
            continue
        new = _merge_added(below, as_section(a), profile)
        if ex(k - 1) is not None:
            new = as_section(shapely.union(new.difference(ex(k - 1)), below))
        added[k - 1] += float(new.area - below.area)
        out[k - 1] = new
    for k, p_ in posts.items():                        # v1.6: the posts join their layers (hole_posts only)
        new = as_section(shapely.union(out[k], p_))
        added[k] += float(new.area - out[k].area)
        out[k] = new
    return out, added


def ring_gaps(sections: list, profile: Any) -> list:
    """1.9 (W25): per layer, the rings the slicer prints over on this stack — its ring rule (`slicer.slice.
    close_subtrace_rings`, 1.8 F1 / F1b): the gap between a hole and the islands in it, narrower than one trace, ONLY
    when every island in it is the same body as the part round it (connected through the layers).  Worked out exactly
    as the slicer does, on its own polygons: each layer's parts with the hole rule applied (`close_subtrace_holes`) and
    the contours narrower than one trace left out (`_filter_subtrace`), the bodies over the whole stack.  A list as
    long as `sections`, EMPTY where nothing is printed over (every layer of a stack without such a ring — then the
    bodies are not even worked out)."""
    from ..slicer.slice import _filter_subtrace, close_subtrace_holes, close_subtrace_rings
    n = len(sections)
    out = [EMPTY] * n
    mt = float(profile.min_trace_mm)
    if mt <= 0 or not n:
        return out
    raw = [section_parts(as_section(s)) if s is not None and not s.is_empty else [] for s in sections]
    if not any(len(ps) > 1 and any(q.interiors for q in ps) for ps in raw):
        return out                                     # no layer has a hole and another part: no ring anywhere
    layers = []
    for ps in raw:
        if ps:
            ps, _, _ = close_subtrace_holes(ps, mt)
            ps, _, _ = _filter_subtrace(ps, mt)
        layers.append(list(ps))
    got = close_subtrace_rings(layers, mt)
    if got is None:
        return out
    _polys, gaps, _n, _a = got
    for k, g in enumerate(gaps):
        if g:
            out[k] = as_section(shapely.union_all(list(g)))
    return out


def printed_over(g, profile: Any, keep=None, min_area: float = 0.0, rings=None):
    """v1.6 (fix 2, the optimizer judges what prints): `g` with every hole narrower than the min trace printed
    over, as the slicer prints it (`slicer.slice.close_subtrace_holes`, the same test) — except where it lies in `keep`
    (an open space kept: G5's) and, with `min_area`, a hole smaller than that (mm²: `support_below` passes SUPPORT's
    noise area — a sliver hole printed over is no ceiling SUPPORT flags).  The section itself when no hole closes.
    1.9 (W25): ``rings`` = this layer's rings the slicer prints over (`ring_gaps`: one body only), printed over too."""
    if g is None or g.is_empty:
        return g if g is not None else EMPTY
    if rings is not None and not rings.is_empty:
        g2 = as_section(shapely.union(g, rings))
        if keep is not None and not keep.is_empty:
            g2 = as_section(shapely.union(g2.difference(keep), g))
        if not g2.equals(g):
            return printed_over(g2, profile, keep, min_area)
    parts = section_parts(g)
    if not any(p.interiors for p in parts):
        return g
    from ..slicer.slice import close_subtrace_holes
    closed, n, _ = close_subtrace_holes(parts, float(profile.min_trace_mm))
    if not n:
        return g
    c = as_section(shapely.union_all(closed))
    if min_area > 0.0:
        small = [h for h in shapely.get_parts(c.difference(g)) if h.area < min_area]
        if small:
            c = as_section(c.difference(shapely.union_all(small).buffer(1e-9)))
            c = as_section(shapely.union(c, g))
    if keep is not None and not keep.is_empty:
        c = as_section(shapely.union(c.difference(keep), g))
    return c


def widen_narrow(g, profile: Any):
    """Parts narrower than the min trace drawn at one printed line (what the slicer's widen prints); the section
    itself when nothing is narrow.  The width test is coarse (min trace / 20) — only "narrower than" matters."""
    if g is None or g.is_empty:
        return g if g is not None else EMPTY
    mt = float(profile.min_trace_mm)
    L = float(profile.line_width_mm)
    parts = section_parts(g)
    out, changed = [], False
    for p in parts:
        w = part_width(p, tol=mt / 20.0)
        if w < mt:
            out.append(thicken_part(p, L, w))
            changed = True
        else:
            out.append(p)
    return as_section(shapely.union_all(out)) if changed else g


def _merge_added(below, a, profile: Any):
    """The layer below with the material added under an overhang, as the slicer will see it: crumbs of the addition
    that touch nothing dropped; a merged part that is still narrower than the min trace drawn at one line."""
    mt = float(profile.min_trace_mm)
    crumb = (mt / 2.0) ** 2
    new = as_section(shapely.union(below, a)) if not below.is_empty else a
    parts = section_parts(new)
    if not parts:
        return new
    tree = shapely.STRtree(section_parts(a)) if not a.is_empty else None
    out, changed = [], False
    for p in parts:
        if tree is None or not len(tree.query(p, predicate="intersects")):
            out.append(p)                              # untouched part of the layer below
            continue
        if p.area < crumb and (below.is_empty or not p.intersects(below)):
            changed = True                             # a numerical crumb of the addition
            continue
        w = part_width(p, tol=mt / 20.0)
        if w < mt:
            out.append(thicken_part(p, float(profile.line_width_mm), w))
            changed = True
        else:
            out.append(p)
    if not changed:
        return new
    res = as_section(shapely.union_all(out)) if out else EMPTY
    return as_section(shapely.union(res, below)) if not below.is_empty else res


def clean_section(g, profile: Any, *, keep=None, fill_holes: bool = True):
    """A section as the slicer will see it, without numerical crumbs: micro-gaps closed (CLEAN_EPS_MM), holes
    narrower than the min trace filled (the slicer prints over them: `slicer.slice.close_subtrace_holes`), separate
    parts smaller than (min trace / 2)² that do not touch `keep` dropped (numerical crumbs), parts narrower than the min
    trace drawn at one printed line (the slicer widens them to one trace).  `keep` (material that must stay) is always
    in the result."""
    from ..slicer.slice import close_subtrace_holes
    g = sanitize_section(g)
    if keep is not None:
        keep = sanitize_section(keep)
    if g.is_empty:
        return keep if keep is not None else EMPTY
    mt = float(profile.min_trace_mm)
    c = g.buffer(CLEAN_EPS_MM, quad_segs=2).buffer(-CLEAN_EPS_MM, quad_segs=2)
    parts = section_parts(as_section(shapely.union_all([c] + ([keep] if keep is not None and not keep.is_empty else []))))
    crumb = (mt / 2.0) ** 2
    L = float(profile.line_width_mm)
    kp = []
    for p in parts:
        touches = keep is not None and not keep.is_empty and p.intersects(keep)
        if p.area < crumb and not touches:
            continue
        w = part_width(p)
        # narrower than the min trace: the slicer would print it as one trace (`slicer.widen`) — draw it so now,
        # so the layers below are made to carry the trace that will really be printed
        kp.append(thicken_part(p, L, w) if w < mt else p)
    kp = section_parts(as_section(shapely.union_all(kp))) if kp else []
    if fill_holes:
        kp, _, _ = close_subtrace_holes(kp, mt)
    out = as_section(shapely.union_all(kp)) if kp else EMPTY
    if keep is not None and not keep.is_empty:
        out = as_section(shapely.union_all([out, keep]))
    return out


def clean_sections(sections: list, profile: Any) -> list:
    """`clean_section` of every layer, and (1.9, W25) the rings the slicer prints over on the cleaned stack filled
    (`ring_gaps`: one body only), so the stack is what the slicer sees."""
    out = [clean_section(s, profile) if s is not None and not s.is_empty else EMPTY for s in sections]
    for k, g in enumerate(ring_gaps(out, profile)):
        if not g.is_empty:
            out[k] = as_section(shapely.union(out[k], g))
    return out


def volume_iou(a: SectionStack, b: SectionStack) -> Optional[float]:
    """Exact volume IoU of two stacks on the same layer grid (`metrics.exact_overlap`, sections ∪ pillar drops), else
    None (different grids: `metrics.compare` measures it on voxels)."""
    from .metrics import exact_overlap
    try:
        ex = exact_overlap(a, b)
    except Exception:
        return None
    if ex is None:
        return None
    u = ex["original"] + ex["candidate"] - ex["inter"]
    return float(ex["inter"] / u) if u > 0 else 1.0


def _compact(p, profile: Any) -> bool:
    """A section part the slicer may print as a pillar drop.  Its strut rule (classify.py §3) un-tilts a leaning
    section before it judges it (MRR aspect ≤ 2.5, equivalent Ø ≤ pillar max), so this test is looser on purpose:
    any part whose equivalent diameter is within COMPACT_SLACK × the pillar max."""
    return 2.0 * math.sqrt(float(p.area) / math.pi) <= COMPACT_SLACK * float(profile.pillar_max_diam_mm)


def _lean_toward(p, cq, lim: float, room=None):
    """p widened toward the point cq (the centroid of the part below) — the hull of p and a copy shifted toward cq,
    clipped to `room` when given — until p's centroid is within lim of cq (or nothing more can be added)."""
    cur = p
    for _ in range(10):
        cp = np.asarray(cur.centroid.coords[0])
        d = cq - cp
        s = float(np.linalg.norm(d))
        if s <= lim:
            break
        t = 2.0 * (s - lim) + 1e-9
        hull = shapely.convex_hull(shapely.union_all([cur, shapely.affinity.translate(cur, *(d / s * t))]))
        nxt = as_section(shapely.union(cur, hull.intersection(room))) if room is not None else as_section(hull)
        if nxt.area <= cur.area * (1.0 + 1e-6):
            break
        cur = nxt
    return cur


def steady_compact(sections: list, profile: Any, *, fraction: float = WIDEN_FRACTION,
                   exclude: Optional[list] = None) -> tuple[list, int]:
    """Bottom-up: a compact part (one the slicer prints as a pillar drop, at its centroid) whose centroid moves more
    than `fraction` × the step limit from the compact part it stands on is widened toward that part (the hull of the
    part and a copy shifted toward it, clipped to the part below ⊕ that step) until the step is within the limit —
    material is added over the part below, so the widening stands on it (the slicer checks a column's first drop by
    its outline); only when that cannot bring the centroid within the limit (the design itself steps out past the part
    below) and the part below is itself a drop of the same column (within the pillar max) the free hull is used.  The slicer's ANGLE rule then sees a column that leans at ≥ θc (a shrinking dome
    top, a small cap).
    Returns (sections, parts widened)."""
    lim = float(fraction) * float(profile.max_dx_mm())
    out = sanitize_sections(sections)
    if exclude is not None:
        exclude = sanitize_sections(exclude)
    n_fix = 0
    for k in range(1, len(out)):
        lo = [q for q in section_parts(out[k - 1]) if _compact(q, profile)]
        if not lo:
            continue
        hi = section_parts(out[k])
        changed = False
        new_parts = []
        for p in hi:
            if not _compact(p, profile):
                new_parts.append(p)
                continue
            qs = [q for q in lo if q.intersects(p)]
            if len(qs) != 1:
                new_parts.append(p)
                continue
            q = qs[0]
            cq = np.asarray(q.centroid.coords[0])
            ex_k = exclude[k] if exclude is not None and k < len(exclude) and exclude[k] is not None \
                and not exclude[k].is_empty else None
            # what may be added: only over the part below (within the step limit of it) — the widening never
            # overshoots past the part it leans toward, so it needs no support of its own
            room = q.buffer(lim, quad_segs=4)
            if ex_k is not None:
                room = room.difference(ex_k)
            cur = _lean_toward(p, cq, lim, room)
            if float(np.linalg.norm(cq - np.asarray(cur.centroid.coords[0]))) > lim and \
                    2.0 * math.sqrt(float(q.area) / math.pi) <= float(profile.pillar_max_diam_mm):
                # the part below cannot carry enough (the design itself steps out past it) and both are drops of one
                # column for the slicer (the part below within the pillar max): the free hull — the slicer judges an
                # in-column step by its centroid only (ANGLE), not by the outline.  A part below that is wider than
                # the pillar max makes this part a column's FIRST drop, checked by its outline: clipped only.
                free = _lean_toward(p, cq, lim, None)
                cur = as_section(shapely.union(free.difference(ex_k), p)) if ex_k is not None else free
            if cur is not p and len(section_parts(cur)) > 1:     # keep only what joins the part itself
                cur = as_section(shapely.union_all([g for g in section_parts(cur) if g.intersects(p)]))
            if cur is not p:
                n_fix += 1
                changed = True
            new_parts.append(cur)
        if changed:
            out[k] = as_section(shapely.union_all(new_parts))
    return out, n_fix


def count_fail_layers(sections: list, profile: Any, *, tol_frac: float = 0.02, reach_check: bool = False,
                      slicer_noise: bool = False) -> list[int]:
    """Layers whose section sticks out more than the step limit (+ tol_frac) beyond the layer below (a fast stand-in
    for SUPPORT, ours): [k, …].  ``reach_check``: a layer counts only when the part beyond really reaches past that
    limit (its farthest vertex) — a long sliver a few nm wide along an outline at the limit (the buffer's chords and
    GEOS's input simplification) is not a step.  ``slicer_noise`` (v1.1): a piece the slicer's SUPPORT check calls
    noise (`slicer.support`: shorter than droplet/2 and under (droplet/2)² of area) is not a step either."""
    delta = numbers(profile)["delta"]
    lim = delta * (1.0 + tol_frac)
    d = float(profile.droplet_mm)
    sections = sanitize_sections(sections)
    bad = []
    for k in range(1, len(sections)):
        s = sections[k]
        if s is None or s.is_empty:
            continue
        b = sections[k - 1]
        if b is None or b.is_empty:
            bad.append(k)
            continue
        x = s.difference(b.buffer(lim, quad_segs=QUAD))
        if x.area > (0.25 * delta) ** 2:
            if slicer_noise:
                from ..slicer.support import NOISE_AREA_DROPLETS2, NOISE_EDGE_DROPLETS
                real = []
                for q in section_parts(x):
                    x0, y0, x1, y1 = q.bounds
                    if q.area < NOISE_AREA_DROPLETS2 * d * d and max(x1 - x0, y1 - y0) < NOISE_EDGE_DROPLETS * d:
                        continue
                    real.append(q)
                if not real:
                    continue
                x = as_section(shapely.union_all(real))
            if reach_check:
                pts = shapely.points(shapely.get_coordinates(x))
                if float(np.max(shapely.distance(pts, b))) <= lim * (1.0 + 0.02):
                    continue
            bad.append(k)
    return bad


def stand(sections: list, profile: Any, *, exclude: Optional[list] = None, cancel=None,
          limit_fraction: float = 1.0, hole_posts: bool = False) -> tuple[list, list, int]:
    """`support_below`, then `steady_compact` (small parts the slicer prints as pillar drops must not drift past the
    step limit — its ANGLE rule): supports and the widening can each move the other, so a few rounds, the widening
    last (it only adds over the part below; never into `exclude`).  Returns (sections, added area per layer, parts
    widened).  ``limit_fraction`` < 1: every layer stands within that share of the step limit (a steeper build).
    ``hole_posts``: `support_below`'s (1.8 E6: the pin loop keeps its posts)."""
    secs, added = support_below(sections, profile, exclude=exclude, cancel=cancel, limit_fraction=limit_fraction,
                                hole_posts=hole_posts)
    n_tot = 0
    for _ in range(3):
        secs, n_steady = steady_compact(secs, profile, exclude=exclude)
        n_tot += n_steady
        if not n_steady:
            break
        secs, added2 = support_below(secs, profile, exclude=exclude, cancel=cancel, limit_fraction=limit_fraction,
                                     hole_posts=hole_posts)
        added = [a + b for a, b in zip(added, added2)]
    secs, n_last = steady_compact(secs, profile, exclude=exclude)
    return secs, added, n_tot + n_last


def make_printable(stack: SectionStack, profile: Any, *, intent: str = "preserve", exclude: Optional[list] = None,
                   use_registry: bool = False, cancel=None, limit_fraction: float = 1.0,
                   hole_posts: bool = False) -> tuple[SectionStack, list[str]]:
    """`support_below` (slopes that end on material, slicer-consistent cleanup); with ``use_registry`` G1
    `widen_below` (solid mode) runs first when it is registered.  (On the truss tower G1's erosion slopes end
    in mid-air and need ~4.5× more support afterwards, so the B4 operators call it only on request.)  Returns
    (stack, notes).  ``hole_posts``: `support_below`'s (1.8 E6 follow-up: the Solid-body chain of `lowpoly` asks for
    the 1.8.2 supports)."""
    notes = []
    st = stack
    if use_registry and exclude is None:
        try:
            from . import registry
            fn = registry.OPERATORS.get("widen_below")
            if fn is None:
                registry.load_all()
                fn = registry.OPERATORS.get("widen_below")
            if fn is not None:
                ops = list((stack.meta or {}).get("ops", []))
                st, rep = fn(st, profile, intent=intent, mode="solid", cancel=cancel)
                st.meta["ops"] = ops                 # part of this operator's step (its report says so), not a new op
                notes.append("G1 widen_below: " + (getattr(rep, "summary", "") or "applied"))
        except Exception as exc:                                  # never fatal: the local pass follows
            notes.append(f"G1 widen_below not used ({exc.__class__.__name__}: {exc})")
    secs, added, n_tot = stand(st.sections, profile, exclude=exclude, cancel=cancel, limit_fraction=limit_fraction,
                               hole_posts=hole_posts)
    if n_tot:
        notes.append(f"{n_tot} small part(s) widened toward the part below so their drop column leans at ≥ θc")
    if sum(added) > 0:
        notes.append(f"supports below: {sum(added) * st.layer_height_mm * 1e9:,.0f} µm³ added on "
                     f"{sum(1 for a in added if a > 0)} layer(s)")
    return derive(st, sections=secs), notes


def section_bodies(sections: list) -> list[list[tuple[int, int]]]:
    """Connected 3D bodies of a list of sections: lists of (k, part index) — parts joined when they overlap a part on
    the next layer (per layer: the stack's `section_parts` order)."""
    parts = [section_parts(s) if s is not None else [] for s in sections]
    base, idx = [], 0
    for ps in parts:
        base.append(idx)
        idx += len(ps)
    parent = list(range(idx))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(len(parts) - 1):
        poll()  # a stop point per layer: the user's stop only
        lo, hi = parts[k], parts[k + 1]
        if not lo or not hi:
            continue
        tree = shapely.STRtree(lo)
        for j, p in enumerate(hi):
            for i in tree.query(p, predicate="intersects"):
                if lo[int(i)].intersection(p).area > 0:
                    ra, rb = find(base[k] + int(i)), find(base[k + 1] + j)
                    if ra != rb:
                        parent[ra] = rb
    groups: dict = {}
    for k, ps in enumerate(parts):
        for i in range(len(ps)):
            groups.setdefault(find(base[k] + i), []).append((k, i))
    return list(groups.values())


# --------------------------------------------------------------------------- #
# voxel skeleton → member graph
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    x0: float
    y0: float
    pitch: float
    nx: int
    ny: int
    nz: int
    h: float                          # layer height (z of layer k = z_mm[k])
    z0: float = 0.0                   # z of the bottom of voxel row 0

    def xyz(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=float).reshape(-1, 3)
        return np.column_stack([self.x0 + (idx[:, 2] + 0.5) * self.pitch, self.y0 + (idx[:, 1] + 0.5) * self.pitch,
                                self.z0 + (idx[:, 0] + 0.5) * self.pitch])

    def row_of_z(self, z: float) -> int:
        return int(min(self.nz - 1, max(0, math.floor((z - self.z0) / self.pitch))))

    def cell_of_xy(self, x: float, y: float) -> tuple[int, int]:
        return (int(min(self.ny - 1, max(0, math.floor((y - self.y0) / self.pitch)))),
                int(min(self.nx - 1, max(0, math.floor((x - self.x0) / self.pitch)))))


@dataclass
class Member:
    """One skeleton member: an ordered chain of skeleton voxels between two graph nodes."""
    id: int
    vox: np.ndarray                   # (n, 3) voxel indices (j, iy, ix), ordered along the chain
    xyz: np.ndarray                   # (n, 3) mm
    ends: tuple                       # (node a, node b) — node ids of the member graph ("J<n>" / "E<n>")
    radius_mm: float = 0.0            # mean distance-transform radius of the printable form along the chain
    lean_deg: float = 90.0            # principal axis vs the substrate
    length_mm: float = 0.0
    kind: str = ""                    # column | tip | brace | wide
    parts: list = field(default_factory=list)     # [(k, i)] original section parts assigned to it
    width_mm: float = 0.0             # median original width of its parts

    @property
    def z0(self) -> float:
        return float(self.xyz[:, 2].min())

    @property
    def z1(self) -> float:
        return float(self.xyz[:, 2].max())


@dataclass
class Skeleton:
    frame: Frame
    occ: np.ndarray
    skel: np.ndarray
    members: dict                     # id → Member
    nodes: dict                       # node id → {"xyz": (3,), "kind": "junction"|"sheet"|"end", "voxels": n}
    graph: Any                        # networkx.MultiGraph of nodes, one edge per member (key = member id)
    label: np.ndarray                 # nearest skeleton component per voxel: member id ≥ 0, sheet nodes −(n+2)

    def counts(self) -> dict:
        kinds: dict = {}
        for m in self.members.values():
            kinds[m.kind or "?"] = kinds.get(m.kind or "?", 0) + 1
        return kinds


def voxel_frame_for(sections: list, z_mm: list, h: float, pitch: float, margin: float) -> Optional[Frame]:
    bb = None
    for s in sections:
        if s is None or s.is_empty:
            continue
        b = s.bounds
        bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    if bb is None or not z_mm:
        return None
    z_lo = float(z_mm[0]) - h / 2.0
    z_hi = float(z_mm[-1]) + h / 2.0
    p = float(pitch)
    while True:
        nx = int(math.ceil((bb[2] - bb[0] + 2 * margin) / p))
        ny = int(math.ceil((bb[3] - bb[1] + 2 * margin) / p))
        nz = max(1, int(math.ceil((z_hi - z_lo) / p)))
        if nx * ny * nz <= VOXEL_MAX:
            break
        p *= (nx * ny * nz / VOXEL_MAX) ** (1.0 / 3.0) * 1.01
    return Frame(x0=bb[0] - margin, y0=bb[1] - margin, pitch=p, nx=nx, ny=ny, nz=nz, h=h, z0=z_lo)


def voxelize_sections(sections: list, z_mm: list, frame: Frame) -> np.ndarray:
    """occ[j, iy, ix] from the layer whose slab holds the voxel row's centre (rows rasterised once per layer)."""
    occ = np.zeros((frame.nz, frame.ny, frame.nx), dtype=bool)
    z = np.asarray(z_mm, dtype=float)
    cache: dict = {}
    for j in range(frame.nz):
        zc = frame.z0 + (j + 0.5) * frame.pitch
        k = int(np.clip(np.argmin(np.abs(z - zc)), 0, len(z) - 1))
        if k not in cache:
            s = sections[k]
            cache[k] = raster_section(s, frame.x0, frame.y0, frame.pitch, (frame.ny, frame.nx)) \
                if s is not None and not s.is_empty else np.zeros((frame.ny, frame.nx), dtype=bool)
        occ[j] = cache[k]
    return occ


def _neighbours(idx: np.ndarray, shape) -> np.ndarray:
    """26-connected edges (i, j), i < j, between the voxels idx (n, 3)."""
    n = len(idx)
    lut = -np.ones(tuple(s + 2 for s in shape), dtype=np.int64)
    lut[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2] + 1] = np.arange(n)
    edges = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                if (a, b, c) <= (0, 0, 0):
                    continue
                nb = lut[idx[:, 0] + 1 + a, idx[:, 1] + 1 + b, idx[:, 2] + 1 + c]
                m = nb >= 0
                if m.any():
                    edges.append(np.column_stack([np.nonzero(m)[0], nb[m]]))
    return np.concatenate(edges) if edges else np.zeros((0, 2), dtype=np.int64)


def _order_chain(nodes: list, adj: dict) -> list:
    """Order the voxels of a path / cycle component along the chain."""
    s = set(nodes)
    ends = [v for v in nodes if sum(1 for u in adj[v] if u in s) <= 1]
    start = ends[0] if ends else nodes[0]
    order, cur = [start], start
    seen = {start}
    while True:
        nxt = [u for u in adj[cur] if u in s and u not in seen]
        if not nxt:
            break
        # prefer the face neighbour (the shortest step) to stay on the chain
        cur = nxt[0]
        order.append(cur)
        seen.add(cur)
    if len(order) < len(nodes):                       # a branchy remnant: append the rest (rare)
        order += [v for v in nodes if v not in seen]
    return order


def _principal_lean(xyz: np.ndarray) -> tuple[float, np.ndarray]:
    """(lean from the substrate °, unit principal axis) of a point cloud (mm)."""
    if len(xyz) < 2:
        return 90.0, np.array([0.0, 0.0, 1.0])
    c = xyz - xyz.mean(axis=0)
    if len(xyz) == 2 or not np.any(c):
        v = xyz[-1] - xyz[0]
    else:
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        v = vt[0]
    nv = float(np.linalg.norm(v))
    if nv <= 0:
        return 90.0, np.array([0.0, 0.0, 1.0])
    v = v / nv
    return float(math.degrees(math.asin(min(1.0, abs(float(v[2])))))), v


def build_skeleton(printable: list, z_mm: list, h: float, L: float, *, pitch: Optional[float] = None) -> Optional[Skeleton]:
    """The member graph of the printable form (see the module doc, step 2)."""
    import networkx as nx
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    frame = voxel_frame_for(printable, z_mm, h, pitch or L / VOXEL_PER_L, margin=2.0 * (pitch or L / VOXEL_PER_L))
    if frame is None:
        return None
    occ = voxelize_sections(printable, z_mm, frame)
    if not occ.any():
        return None
    skel = skeletonize(occ).astype(bool)
    edt = ndi.distance_transform_edt(occ) * frame.pitch
    idx = np.argwhere(skel)
    E = _neighbours(idx, skel.shape)
    n = len(idx)
    adj: dict = {i: [] for i in range(n)}
    for a, b in E:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    deg = np.array([len(adj[i]) for i in range(n)])
    junction = deg >= 3
    # junction clusters
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((int(a), int(b)) for a, b in E)
    J = G.subgraph([i for i in range(n) if junction[i]])
    cluster_of = {}
    nodes: dict = {}
    for ci, comp in enumerate(nx.connected_components(J)):
        comp = sorted(comp)
        nid = f"J{ci}"
        for v in comp:
            cluster_of[v] = nid
        nodes[nid] = {"xyz": frame.xyz(idx[comp]).mean(axis=0), "kind": "sheet" if len(comp) > SHEET_VOXELS else "junction",
                      "voxels": len(comp), "vox": comp}
    # chains
    H = G.subgraph([i for i in range(n) if not junction[i]])
    members: dict = {}
    mg = nx.MultiGraph()
    for nid in nodes:
        mg.add_node(nid)
    e_count = 0
    for mi, comp in enumerate(nx.connected_components(H)):
        comp = list(comp)
        order = _order_chain(comp, adj)
        ends = []
        for v in (order[0], order[-1]):
            js = sorted({cluster_of[u] for u in adj[v] if u in cluster_of})
            if js:
                ends.append(js[0])
            else:
                nid = f"E{e_count}"
                e_count += 1
                nodes[nid] = {"xyz": frame.xyz(idx[[v]])[0], "kind": "end", "voxels": 1, "vox": [v]}
                mg.add_node(nid)
                ends.append(nid)
        if len(order) == 1 and ends[0].startswith("E") and ends[1].startswith("E"):
            ends[1] = ends[0]
            nodes.pop(f"E{e_count - 1}", None)
            mg.remove_node(f"E{e_count - 1}")
        vox = idx[order]
        members[mi] = Member(id=mi, vox=vox, xyz=frame.xyz(vox), ends=(ends[0], ends[1]))
        mg.add_edge(ends[0], ends[1], key=mi)
    # junction-only bridges: two clusters adjacent without a chain voxel between them
    for a, b in E:
        ca, cb = cluster_of.get(int(a)), cluster_of.get(int(b))
        if ca and cb and ca != cb and not mg.has_edge(ca, cb):
            mi = max(members) + 1 if members else 0
            vox = idx[[int(a), int(b)]]
            members[mi] = Member(id=mi, vox=vox, xyz=frame.xyz(vox), ends=(ca, cb))
            mg.add_edge(ca, cb, key=mi)
    sk = Skeleton(frame=frame, occ=occ, skel=skel, members=members, nodes=nodes, graph=mg,
                  label=np.zeros(0, dtype=np.int32))
    _prune_and_merge(sk, L)
    for m in sk.members.values():
        m.radius_mm = float(np.mean(edt[m.vox[:, 0], m.vox[:, 1], m.vox[:, 2]]))
        pts = np.vstack([m.xyz] + [np.asarray(sk.nodes[e]["xyz"])[None, :] for e in m.ends if e in sk.nodes])
        m.lean_deg, _ = _principal_lean(pts)
        m.length_mm = float(np.linalg.norm(np.diff(pts[np.argsort(pts[:, 2])] if len(pts) > 1 else pts, axis=0),
                                           axis=1).sum()) if len(pts) > 1 else 0.0
    _label(sk, idx)
    return sk


def _prune_and_merge(sk: Skeleton, L: float) -> None:
    """Drop short dangling spurs; merge the two members of every pass-through junction (graph degree 2)."""
    mg = sk.graph
    for _ in range(3):
        changed = False
        for mid, m in list(sk.members.items()):
            a, b = m.ends
            free = [e for e in (a, b) if sk.nodes[e]["kind"] == "end"]
            if len(free) == 1 and a != b:
                other = b if free[0] == a else a
                length = float(np.linalg.norm(m.xyz[-1] - m.xyz[0])) + sk.frame.pitch
                if length < SPUR_L * L and mg.degree(other) >= 3:
                    mg.remove_edge(a, b, key=mid)
                    mg.remove_node(free[0])
                    sk.nodes.pop(free[0], None)
                    sk.members.pop(mid)
                    changed = True
        for nid in list(sk.nodes):
            if nid not in mg or sk.nodes[nid]["kind"] == "sheet":
                continue
            if mg.degree(nid) == 2 and len(list(mg.edges(nid, keys=True))) == 2:
                (u1, v1, k1), (u2, v2, k2) = list(mg.edges(nid, keys=True))
                if k1 == k2:
                    continue
                m1, m2 = sk.members[k1], sk.members[k2]
                o1 = v1 if u1 == nid else u1
                o2 = v2 if u2 == nid else u2
                # orient m1 so it ENDS at nid, m2 so it STARTS at nid
                x1 = m1.vox if m1.ends[1] == nid else m1.vox[::-1]
                x2 = m2.vox if m2.ends[0] == nid else m2.vox[::-1]
                vox = np.vstack([x1, x2])
                mg.remove_edge(u1, v1, key=k1)
                mg.remove_edge(u2, v2, key=k2)
                mg.remove_node(nid)
                sk.nodes.pop(nid)
                sk.members.pop(k2)
                m1.vox, m1.xyz, m1.ends = vox, sk.frame.xyz(vox), (o1, o2)
                mg.add_edge(o1, o2, key=k1)
                changed = True
        if not changed:
            break


def _label(sk: Skeleton, idx: np.ndarray) -> None:
    """label[j, iy, ix] = the member id (≥ 0) or −(sheet node index + 2) of the nearest skeleton voxel."""
    from scipy import ndimage as ndi
    lab = np.full(sk.skel.shape, -1, dtype=np.int32)
    for mid, m in sk.members.items():
        lab[m.vox[:, 0], m.vox[:, 1], m.vox[:, 2]] = mid
    sheet_ids = {}
    for ni, (nid, nd) in enumerate(sk.nodes.items()):
        if nd.get("vox"):
            v = idx[nd["vox"]]
            if nd["kind"] == "sheet":
                sheet_ids[nid] = -(ni + 2)
                lab[v[:, 0], v[:, 1], v[:, 2]] = -(ni + 2)
            else:
                # a junction voxel belongs to its longest incident member
                inc = [k for _, _, k in sk.graph.edges(nid, keys=True)] if nid in sk.graph else []
                if inc:
                    best = max(inc, key=lambda q: len(sk.members[q].vox))
                    lab[v[:, 0], v[:, 1], v[:, 2]] = best
    known = lab != -1
    if not known.any():
        sk.label = lab
        return
    _, ind = ndi.distance_transform_edt(~known, return_indices=True)
    sk.label = lab[ind[0], ind[1], ind[2]]
    sk.nodes_sheet_ids = sheet_ids                       # type: ignore[attr-defined]




# --------------------------------------------------------------------------- #
# the slice graph — members of the ORIGINAL design (exact at the slice resolution)
# --------------------------------------------------------------------------- #
@dataclass
class Chain:
    """A member of the slice graph: one section part per layer, linked layer to layer without a branch."""
    id: int
    nodes: list                       # [(k, i)] bottom → top
    preds: list = field(default_factory=list)     # chain ids linked below the first node
    succs: list = field(default_factory=list)     # chain ids linked above the last node
    kind: str = ""                    # column | tip | brace | cross | wide
    lean_deg: float = 90.0
    axis: Any = None                  # unit principal axis, pointing up
    width_mm: float = 0.0             # median width of its parts (largest inscribed circle)
    group: Optional[int] = None       # leg group (columns joined vertically)

    @property
    def k0(self) -> int:
        return int(self.nodes[0][0])

    @property
    def k1(self) -> int:
        return int(self.nodes[-1][0])


@dataclass
class SliceGraph:
    parts: list                       # parts[k] = [Polygon, ...] (section_parts order)
    widths: list                      # widths[k][i] (mm)
    graph: Any                        # networkx.DiGraph on (k, i), edges k → k + 1
    chains: dict                      # id → Chain
    chain_of: dict                    # (k, i) → chain id
    groups: dict = field(default_factory=dict)    # leg group id → [chain ids]

    def counts(self) -> dict:
        out: dict = {}
        for c in self.chains.values():
            out[c.kind] = out.get(c.kind, 0) + 1
        return out


def _part_points(p, z: float) -> list:
    """Centroid of a part and, for an elongated part, the ends of its long axis (3D sample points, mm)."""
    c = p.centroid
    pts = [(float(c.x), float(c.y), float(z))]
    try:
        r = p.minimum_rotated_rectangle
        xy = np.asarray(r.exterior.coords, dtype=float)[:4]
        e = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
        if len(e) == 4 and min(e[0], e[1]) > 0 and max(e[0], e[1]) / min(e[0], e[1]) > 1.5:
            i = 0 if e[0] >= e[1] else 1
            a = (xy[i] + xy[(i + 3) % 4]) / 2.0
            b = (xy[(i + 1) % 4] + xy[(i + 2) % 4]) / 2.0
            pts += [(float(a[0]), float(a[1]), float(z)), (float(b[0]), float(b[1]), float(z))]
    except Exception:
        pass
    return pts


def slice_graph(stack: SectionStack, profile: Any, *, tol_mm: Optional[float] = None, cancel=None) -> SliceGraph:
    """Link the parts of consecutive layers that overlap (within `tol_mm`, default 2 × the step limit), cut the graph
    into chains (members) at every merge / split, and classify each chain (module doc, step 3)."""
    import networkx as nx
    nb = numbers(profile, stack.n_layers)
    L, th = nb["L"], nb["theta"]
    tol = float(tol_mm) if tol_mm is not None else 2.0 * nb["delta"]
    parts = [section_parts(s) for s in stack.sections]
    widths = [[part_width(p) for p in ps] for ps in parts]
    G = nx.DiGraph()
    for k, ps in enumerate(parts):
        G.add_nodes_from((k, i) for i in range(len(ps)))
    for k in range(len(parts) - 1):
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel)
        lo, hi = parts[k], parts[k + 1]
        if not lo or not hi:
            continue
        tree = shapely.STRtree(hi)
        for i, p in enumerate(lo):
            for j in tree.query(p.buffer(tol, quad_segs=2), predicate="intersects"):
                G.add_edge((k, i), (k + 1, int(j)))
    chain_of: dict = {}
    chains: dict = {}
    for node in sorted(G.nodes):
        if node in chain_of:
            continue
        preds = list(G.predecessors(node))
        if len(preds) == 1 and G.out_degree(preds[0]) == 1:
            continue                                   # continues the chain of its predecessor (visited later)
        cid = len(chains)
        seq, cur = [node], node
        while G.out_degree(cur) == 1:
            nxt = next(iter(G.successors(cur)))
            if G.in_degree(nxt) != 1:
                break
            seq.append(nxt)
            cur = nxt
        chains[cid] = Chain(id=cid, nodes=seq)
        for v in seq:
            chain_of[v] = cid
    for node in sorted(G.nodes):                      # any node missed (cannot happen on a k-monotone graph)
        if node not in chain_of:
            cid = len(chains)
            chains[cid] = Chain(id=cid, nodes=[node])
            chain_of[node] = cid
    for c in chains.values():
        c.preds = sorted({chain_of[p] for p in G.predecessors(c.nodes[0])})
        c.succs = sorted({chain_of[s] for s in G.successors(c.nodes[-1])})
        ws = [widths[k][i] for k, i in c.nodes]
        c.width_mm = float(np.median(ws)) if ws else 0.0
        pts = []
        for k, i in c.nodes:
            pts += _part_points(parts[k][i], float(stack.z_mm[k]))
        c.lean_deg, ax = _principal_lean(np.asarray(pts, dtype=float))
        c.axis = ax if ax[2] >= 0 else -ax
    sg = SliceGraph(parts=parts, widths=widths, graph=G, chains=chains, chain_of=chain_of)
    _classify_chains(sg, L, th)
    return sg


def _classify_chains(sg: SliceGraph, L: float, th: float) -> None:
    ch = sg.chains
    for c in ch.values():
        if c.width_mm >= L * 0.999:
            c.kind = "wide"
        elif c.lean_deg >= th - COLUMN_TOL_DEG:
            c.kind = "tip" if (not c.succs and len(c.nodes) >= 2 and c.preds) else "column"
        else:
            c.kind = "brace"
    # crossings: a thin chain between braces only (two braces merged where they cross)
    for _ in range(2):
        for c in ch.values():
            if c.kind == "wide" or c.kind == "cross":
                continue
            if c.preds and c.succs and all(ch[p].kind in ("brace", "cross") for p in c.preds) \
                    and all(ch[s].kind in ("brace", "cross") for s in c.succs) and (len(c.preds) + len(c.succs) >= 3):
                c.kind = "cross"
    # a short thin "column" run between two braces (a brace bend) is part of the brace
    for c in ch.values():
        if c.kind == "column" and c.preds and c.succs and len(c.nodes) <= 3 \
                and all(ch[p].kind in ("brace", "cross") for p in c.preds) \
                and all(ch[s].kind in ("brace", "cross") for s in c.succs):
            c.kind = "brace"
    # leg groups: columns joined vertically through junctions
    parent = {cid: cid for cid in ch}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for c in ch.values():
        if c.kind != "column":
            continue
        ups = [s for s in c.succs if ch[s].kind == "column"]
        if len(ups) == 1:
            ra, rb = find(c.id), find(ups[0])
            if ra != rb:
                parent[ra] = rb
    groups: dict = {}
    for c in ch.values():
        if c.kind == "column":
            g = find(c.id)
            groups.setdefault(g, []).append(c.id)
            c.group = g
    sg.groups = groups


def _track_of(sg: SliceGraph, chain_ids: list) -> tuple[np.ndarray, np.ndarray]:
    """(ks, xy): per-layer area-weighted centroids of the parts of some chains."""
    acc: dict = {}
    for cid in chain_ids:
        for k, i in sg.chains[cid].nodes:
            p = sg.parts[k][i]
            a = float(p.area)
            c = p.centroid
            v = acc.setdefault(k, [0.0, 0.0, 0.0])
            v[0] += a * c.x
            v[1] += a * c.y
            v[2] += a
    ks = np.array(sorted(k for k, v in acc.items() if v[2] > 0), dtype=int)
    xy = np.array([[acc[k][0] / acc[k][2], acc[k][1] / acc[k][2]] for k in ks], dtype=float) \
        if len(ks) else np.zeros((0, 2))
    return ks, xy


def _xy_at(track: tuple, k: float) -> np.ndarray:
    ks, xy = track
    if len(ks) == 0:
        return np.array([np.nan, np.nan])
    if len(ks) == 1:
        return xy[0].copy()
    return np.array([np.interp(k, ks, xy[:, 0]), np.interp(k, ks, xy[:, 1])])


def _brace_paths(sg: SliceGraph) -> list[list[int]]:
    """Brace members joined through their crossings, each crossing passed straight on (the most collinear brace
    above continues the one below)."""
    ch = sg.chains
    bset = {cid for cid, c in ch.items() if c.kind in ("brace", "cross")}
    starts = [cid for cid in sorted(bset) if ch[cid].kind == "brace"
              and not any(p in bset for p in ch[cid].preds)]
    paths, visited = [], set()
    for s in starts:
        path = [s]
        visited.add(s)
        cur = s
        while True:
            ups = [u for u in ch[cur].succs if u in bset]
            if not ups:
                break
            if ch[cur].kind == "cross" or len(ups) > 1:
                ref = ch[path[-2] if ch[cur].kind == "cross" and len(path) > 1 else cur].axis
                cand = [u for u in ups if u not in visited or ch[u].kind == "cross"]
                if not cand:
                    break
                nxt = max(cand, key=lambda u: float(np.dot(ch[u].axis, ref)) if ref is not None else 0.0)
            else:
                nxt = ups[0]
                if nxt in visited and ch[nxt].kind != "cross":
                    break
            path.append(nxt)
            visited.add(nxt)
            cur = nxt
            if len(path) > 4 * len(ch):
                break
        paths.append(path)
    # braces never reached (a loop of braces without a start): one path each
    for cid in sorted(bset):
        if cid not in visited and ch[cid].kind == "brace":
            paths.append([cid])
            visited.add(cid)
    return paths


def _parent_group(sg: SliceGraph, cids: list) -> Optional[list]:
    """The chains a brace end rests on: the leg group of a column neighbour, else a wide neighbour."""
    ch = sg.chains
    cols = [c for c in cids if ch[c].kind == "column"]
    if cols:
        best = max(cols, key=lambda c: len(ch[c].nodes))
        g = ch[best].group
        return list(sg.groups.get(g, [best]))
    wides = [c for c in cids if ch[c].kind == "wide"]
    if wides:
        return [max(wides, key=lambda c: len(ch[c].nodes))]
    return None


def _strut_pillar(pid: str, a: np.ndarray, b: np.ndarray, k_a: int, k_b: int, radius: float, n_layers: int
                  ) -> Optional[PillarSpec]:
    """A straight pillar from xy a at layer k_a to xy b at layer k_b (one drop per layer, linear)."""
    k_a, k_b = int(max(0, k_a)), int(min(n_layers - 1, k_b))
    if k_b < k_a:
        return None
    n = k_b - k_a
    cents = []
    for i in range(n + 1):
        t = 0.0 if n == 0 else i / n
        cents.append((float(a[0] + t * (b[0] - a[0])), float(a[1] + t * (b[1] - a[1]))))
    return PillarSpec(id=pid, k0=k_a, centers=cents, radius_mm=float(radius))


def reangle(lo_track, hi_track, k_lo: int, k_hi: int, a_xy, b_xy, tan_t: float, h: float, n_layers: int
            ) -> tuple[int, int, np.ndarray, np.ndarray, str]:
    """Endpoints of a strut re-angled to lean ≥ atan(tan_t): the lower end on its parent's track, the upper end on
    its parent's, moved (upper end up / lower end down along their parents) as little as possible in layers; without
    a pair that works, the lean is set about the lower end (same azimuth, shorter reach)."""
    lo_ks = lo_track[0] if lo_track is not None and len(lo_track[0]) else None
    hi_ks = hi_track[0] if hi_track is not None and len(hi_track[0]) else None
    lo_min = int(lo_ks[0]) if lo_ks is not None else k_lo
    hi_max = int(hi_ks[-1]) if hi_ks is not None else n_layers - 1
    k_lo = int(min(max(k_lo, lo_min), n_layers - 1))
    best = None
    ka_all = np.arange(lo_min, k_lo + 1)
    if lo_track is not None and lo_ks is not None:
        axy_all = np.column_stack([np.interp(ka_all, lo_ks, lo_track[1][:, 0]),
                                   np.interp(ka_all, lo_ks, lo_track[1][:, 1])])
    else:
        axy_all = np.tile(np.asarray(a_xy, float), (len(ka_all), 1))
    for kb in range(max(k_hi, k_lo + 1), hi_max + 1):
        bxy = _xy_at(hi_track, kb) if hi_ks is not None else np.asarray(b_xy, float)
        dh = np.linalg.norm(axy_all - bxy[None, :], axis=1)
        ok = (kb - ka_all) * h >= dh * tan_t - 1e-12
        if ok.any():
            i = int(np.nonzero(ok)[0].max())
            cost = (kb - k_hi) + (k_lo - int(ka_all[i]))
            if best is None or cost < best[0]:
                best = (cost, int(ka_all[i]), kb, axy_all[i].copy(), bxy.copy())
        if best is not None and (kb - k_hi) >= best[0]:
            break
    if best is not None:
        _, ka, kb, axy, bxy = best
        how = ("kept on both parents" if (ka == k_lo and kb == k_hi) else
               "upper end moved up its parent" if ka == k_lo else
               "lower end moved down its parent" if kb == k_hi else "both ends moved along their parents")
        return ka, kb, axy, bxy, how
    axy = np.asarray(a_xy, dtype=float)
    d = np.asarray(b_xy, dtype=float) - axy
    dh = float(np.linalg.norm(d))
    rise = int(math.ceil(dh * tan_t / h)) if dh > 0 else 1
    kb = min(n_layers - 1, k_lo + max(1, rise))
    reach = (kb - k_lo) * h / tan_t
    bxy = axy + (d / dh * min(dh, reach) if dh > 0 else 0.0)
    return k_lo, kb, axy, bxy, "re-angled about its lower end"


def _taper_pillars(pid: str, ks: np.ndarray, xy: np.ndarray, r_base: float, r_top: float, step_lim: float
                   ) -> list[PillarSpec]:
    """A tip as stepped pillars: drift clamped to `step_lim` per layer, drop radius from r_base down to r_top."""
    if len(ks) == 0:
        return []
    k0, k1 = int(ks[0]), int(ks[-1])
    cents = []
    cur = np.array(_xy_at((ks, xy), k0), dtype=float)
    for k in range(k0, k1 + 1):
        tgt = np.array(_xy_at((ks, xy), k), dtype=float)
        dv = tgt - cur
        nd = float(np.linalg.norm(dv))
        if k > k0:
            cur = cur + (dv / nd * step_lim if nd > step_lim else dv)
        cents.append((float(cur[0]), float(cur[1])))
    n = len(cents)
    steps = 1 if r_base <= r_top + 1e-6 else max(2, min(TIP_MAX_STEPS, int(math.ceil((r_base - r_top) / 0.002)) + 1))
    steps = min(steps, n)
    bounds = [int(round(i * n / steps)) for i in range(steps + 1)]
    out = []
    for s in range(steps):
        a, b = bounds[s], bounds[s + 1]
        if b <= a:
            continue
        r = r_top if steps == 1 else r_base + (r_top - r_base) * s / (steps - 1)
        out.append(PillarSpec(id=f"{pid}_{s}", k0=k0 + a, centers=cents[a:b], radius_mm=float(r)))
    return out


def _mic_centre(p) -> tuple[float, float]:
    try:
        c = shapely.get_point(shapely.maximum_inscribed_circle(p, tolerance=max(1e-7, min(math.sqrt(p.area) * 1e-3,
                                                                                         1e-4))), 0)
        return float(c.x), float(c.y)
    except Exception:
        c = p.representative_point()
        return float(c.x), float(c.y)


def column_discs(sg: SliceGraph, L: float, window: int = 5) -> dict:
    """{(k, i): disc} for every part of a thin column (a leg): a disc of diameter max(L, the part's width) on the part's
    inscribed-circle centre (a brace stub merged into the leg at a junction does not move it), smoothed along the
    member over `window` layers — a straight, round leg the slicer tracks as one column."""
    out = {}
    runs = []
    for g, cids in sg.groups.items():
        nodes = sorted(n for c in cids if sg.chains[c].kind == "column" for n in sg.chains[c].nodes)
        ks = [k for k, _ in nodes]
        if len(set(ks)) == len(ks) and ks == list(range(ks[0], ks[0] + len(ks))):
            runs.append(nodes)                         # a simple leg: smoothed across its junctions
        else:
            runs += [sg.chains[c].nodes for c in cids if sg.chains[c].kind == "column"]
    for nodes in runs:
        c = Chain(id=-1, nodes=nodes)
        cs = np.array([_mic_centre(sg.parts[k][i]) for k, i in c.nodes], dtype=float)
        if len(cs) >= 3 and window > 1:
            half = window // 2
            sm = np.empty_like(cs)
            for j in range(len(cs)):
                a, b = max(0, j - half), min(len(cs), j + half + 1)
                sm[j] = cs[a:b].mean(axis=0)
            cs = sm
        for (k, i), xy in zip(c.nodes, cs):
            r = max(L, sg.widths[k][i]) / 2.0
            out[(k, i)] = Point(float(xy[0]), float(xy[1])).buffer(r, quad_segs=QUAD)
    return out


def _inside_fraction(spec: PillarSpec, sections: list) -> float:
    """Share of a pillar's drops whose disc lies (≥ 90 %) inside the sections of their layer."""
    n_in = n = 0
    for i, c in enumerate(spec.centers):
        k = spec.k0 + i
        if c is None or not 0 <= k < len(sections):
            continue
        n += 1
        s = sections[k]
        if s is None or s.is_empty:
            continue
        disc = Point(c[0], c[1]).buffer(spec.radius_mm, quad_segs=4)
        if disc.intersection(s).area >= 0.9 * disc.area:
            n_in += 1
    return n_in / n if n else 0.0


def abstract_members(stack: SectionStack, profile: Any, *, intent: str = "preserve", cancel=None, progress=None,
                     widen: bool = True, angle_margin_deg: float = ANGLE_MARGIN_DEG, voxel_check: bool = True,
                     keep_openings: bool = True, **_ignored) -> tuple[SectionStack, OpReport]:
    """G3 (contract `Operator`) — see the module doc.  Options: ``widen`` (build at θc: True = `support_below`, the
    default; "g1" = G1 `widen_below` first, then the supports; False = leave it to the chain), ``angle_margin_deg``
    (re-angled struts lean at θc + this), ``voxel_check`` (the scikit-image skeleton count in the report),
    ``keep_openings`` (default True: the supports stay out of the front / side arches — module doc §4).  intent
    "solid": braces merge into the solid envelope; "preserve": braces become re-angled pillars."""
    stack = sanitize_stack(stack)              # degenerate input (a 3-point ring, a bow-tie) never reaches GEOS as is
    nb = numbers(profile, stack.n_layers)
    L, d, h, th, delta = nb["L"], nb["d"], nb["h"], nb["theta"], nb["delta"]
    n = stack.n_layers
    params = {"intent": intent, "widen": widen if isinstance(widen, str) else bool(widen),
              "angle_margin_deg": float(angle_margin_deg),
              "line_width_um": round(L * 1000, 2), "critical_angle_deg": th}
    rep = OpReport(op="abstract_members", params=params)
    if n == 0 or all(s is None or s.is_empty for s in stack.sections):
        rep.summary = "Nothing to abstract: the design has no layers."
        return derive(stack, op="abstract_members", params=params), rep
    sg = slice_graph(stack, profile, cancel=cancel)
    _cancelled(cancel)
    ch = sg.chains
    kinds_before = sg.counts()
    k_floor = min((k for k in range(n) if sg.parts[k]), default=0) + 1
    legs_before = sum(1 for g, cids in sg.groups.items() if min(ch[c].k0 for c in cids) <= k_floor)
    plates_before = sum(1 for c in ch.values() if c.kind == "wide" and _is_plate(sg, c, h))
    paths = _brace_paths(sg)
    tan_t = math.tan(math.radians(min(89.0, th + angle_margin_deg)))
    pillar_chains: set = set()
    pillars: list[PillarSpec] = []
    details: list[str] = []
    warnings: list[str] = []
    strut_specs = []
    if intent != "solid":
        for pi, path in enumerate(paths):
            poll()  # a stop point per unit: the user's stop only
            if pi % 32 == 0:
                _cancelled(cancel)
            first, last = ch[path[0]], ch[path[-1]]
            lo_par = _parent_group(sg, first.preds)
            hi_par = _parent_group(sg, last.succs)
            lo_tr = _track_of(sg, lo_par) if lo_par else None
            hi_tr = _track_of(sg, hi_par) if hi_par else None
            k_lo = max(0, first.k0 - 1) if first.preds else first.k0
            k_hi = min(n - 1, last.k1 + 1) if last.succs else last.k1
            a_xy = _xy_at(lo_tr, k_lo) if lo_tr is not None and len(lo_tr[0]) else \
                np.asarray(sg.parts[first.k0][first.nodes[0][1]].centroid.coords[0])
            b_xy = _xy_at(hi_tr, k_hi) if hi_tr is not None and len(hi_tr[0]) else \
                np.asarray(sg.parts[last.k1][last.nodes[-1][1]].centroid.coords[0])
            ka, kb, axy, bxy, how = reangle(lo_tr, hi_tr, k_lo, k_hi, a_xy, b_xy, tan_t, h, n)
            w = float(np.median([ch[c].width_mm for c in path]))
            r = float(np.clip(w / 2.0, min_drop_r(profile), 1.5 * d))
            ps = _strut_pillar(f"G3_strut{pi}", axy, bxy, ka, kb, r, n)
            if ps is None:
                warnings.append(f"strut {pi}: could not be re-angled inside the part; merged into the solid")
                continue
            pillar_chains.update(path)
            dh = float(np.linalg.norm(bxy - axy))
            lean1 = math.degrees(math.atan2((kb - ka) * h, dh)) if dh > 0 else 90.0
            lean0 = float(np.mean([ch[c].lean_deg for c in path if ch[c].kind == "brace"] or [ch[path[0]].lean_deg]))
            strut_specs.append((pi, ps, lean0, lean1, how))
    tips = 0
    for c in ch.values():
        if c.kind != "tip":
            continue
        ks, xy = _track_of(sg, [c.id])
        if len(ks) < 2:
            continue
        nb0 = max(1, len(c.nodes) // 5)
        w0 = float(np.median([sg.widths[k][i] for k, i in c.nodes[:nb0]]))
        r_min = min_drop_r(profile)
        r_base = float(np.clip(max(L / 2.0, w0 / 2.0), r_min, 1.5 * d))
        specs = _taper_pillars(f"G3_tip{tips}", ks, xy, r_base, r_min, TIP_DRIFT_FRACTION * delta)
        if not specs:
            continue
        pillars += specs
        pillar_chains.add(c.id)
        tips += 1
        details.append(f"tip {tips}: one pillar column over {int(ks[-1] - ks[0] + 1)} layers, drop radius "
                       f"{r_base * 1000:.1f} → {r_min * 1000:.1f} µm (pointed), drift ≤ "
                       f"{TIP_DRIFT_FRACTION * delta * 1000:.2f} µm per layer")
    # sections: the printable form of every part that is not now a pillar, closed per layer (the solid envelope)
    r_close = nb["clr"] if intent == "solid" else nb["clr"] / 2.0
    discs = column_discs(sg, L)
    new_secs = []
    for k in range(n):
        idx = [i for i in range(len(sg.parts[k])) if sg.chain_of.get((k, i)) not in pillar_chains]
        shapes = [discs[(k, i)] if (k, i) in discs else thicken_part(sg.parts[k][i], L, sg.widths[k][i]) for i in idx]
        if intent == "solid":
            g = as_section(shapely.union_all(shapes)) if shapes else EMPTY
            new_secs.append(closing(g, r_close) if not g.is_empty else EMPTY)
        else:
            # the envelope of each truss region on its own: parts closer than one printed line (in the design) are one
            # region and closed together; separate regions (legs) are never bridged — the openings between them stay
            new_secs.append(_closed_clusters([sg.parts[k][i] for i in idx], shapes, L, r_close))
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel)
    reangled = absorbed = 0
    for pi, ps, lean0, lean1, how in strut_specs:
        if _inside_fraction(ps, new_secs) >= 0.8:
            absorbed += 1
            details.append(f"strut {pi}: inside the solid legs (the truss region is solid there)")
            continue
        pillars.append(ps)
        reangled += 1
        details.append(f"strut {pi}: {lean0:.0f}° → {lean1:.0f}° ({how})")
    out = derive(stack, sections=new_secs, pillars=list(stack.pillars or []) + pillars, op="abstract_members",
                 params=params)
    _seat_tips(out, profile)
    n_seated = _seat_struts(out, profile)                     # v1.6: each strut's first drop stands as printed
    if n_seated:
        details.append(f"{n_seated} strut{'s' if n_seated != 1 else ''}: lower end moved onto the drop below so its "
                       "first drop stands within the critical step as printed")
    for i, dl in enumerate(details):
        if dl.startswith("tip "):
            n_ = int(dl.split(":")[0].split()[1]) - 1
            segs = sorted((p for p in out.pillars if p.id.startswith(f"G3_tip{n_}_")), key=lambda p: p.k0)
            if segs:
                details[i] = (f"tip {n_ + 1}: one pillar column over {sum(len(p.centers) for p in segs)} layers, drop "
                              f"radius {segs[0].radius_mm * 1000:.1f} → {segs[-1].radius_mm * 1000:.1f} µm (pointed), "
                              f"drift ≤ {TIP_DRIFT_FRACTION * delta * 1000:.2f} µm per layer")
    notes: list[str] = []
    opened = None
    if widen and widen != "g1" and intent != "solid" and keep_openings:
        # the arches between legs stay open in front / side view (G1 knows no exclusion: with widen="g1" it fills them)
        opened = openings_exclude(out, profile)
    if widen:
        out, notes = make_printable(out, profile, intent=intent, use_registry=(widen == "g1"), exclude=opened,
                                    cancel=cancel)
        if opened is not None:
            notes.append(f"openings kept: supports stay out of the front / side arches on "
                         f"{sum(1 for e in opened if not e.is_empty)} layer(s) (pointed at ≥ θc)")
    # report
    from .metrics import bodies as _bodies
    sg_after_base = len(section_parts(out.sections[k_floor - 1])) if n else 0
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    rep.elements_before = {"legs": int(legs_before), "struts": len(paths), "tips": int(kinds_before.get("tip", 0)),
                           "plates": int(plates_before), "bodies": int(_bodies(stack))}
    rep.elements_after = {"legs": int(sg_after_base), "struts": int(reangled + absorbed), "tips": int(tips),
                          "plates": int(plates_before), "bodies": int(_bodies(out)), "pillars": len(pillars)}
    rep.added_mm3 = max(0.0, v1 - v0)
    rep.removed_mm3 = max(0.0, v0 - v1)
    bits = []
    if legs_before:
        bits.append(f"{legs_before} leg{'s' if legs_before != 1 else ''} made solid")
    if paths and intent != "solid":
        if reangled:
            bits.append(f"{reangled} strut{'s' if reangled != 1 else ''} re-angled to {th + angle_margin_deg:g}°")
        if absorbed:
            bits.append(f"{absorbed} merged into the solid legs")
    elif paths:
        bits.append(f"{len(paths)} strut{'s' if len(paths) != 1 else ''} merged into the solid")
    if tips:
        bits.append("a pointed pillar at the tip" if tips == 1 else f"{tips} pointed pillars at the tips")
    rep.summary = ("Truss: " + ", ".join(bits) + ".") if bits else "Truss: thin members drawn at one printed line."
    vox = ""
    if voxel_check:
        try:
            pf = [thicken_section(s, L)[0] for s in stack.sections]
            sk = build_skeleton(pf, list(stack.z_mm), h, L)
            if sk is not None:
                sheets = sum(1 for nd in sk.nodes.values() if nd["kind"] == "sheet")
                vox = (f"voxel skeleton (scikit-image, {sk.frame.pitch * 1000:.1f} µm): {len(sk.members)} members, "
                       f"{sheets} medial sheet(s)")
                rep.params["voxel_um"] = round(sk.frame.pitch * 1000, 2)
        except Exception as exc:                                  # the report line only
            vox = f"voxel skeleton not computed ({exc.__class__.__name__})"
    rep.details = (["members (slice graph): " + ", ".join(f"{v} {k}" for k, v in sorted(kinds_before.items()))]
                   + ([vox] if vox else []) + details + notes)
    rep.warnings = warnings
    iou = volume_iou(stack, out)
    rep.params["volume_iou"] = None if iou is None else round(iou, 4)
    if iou is not None:
        rep.details.insert(0, f"volume kept (IoU with the design): {iou:.1%} — thin members drawn at one printed line "
                              "add material (more material is fine)")
    return out, rep


def _seat_tips(stack: SectionStack, profile: Any) -> None:
    """A tip's first drop must stand within the step limit of what is below it (a platform, or the converging struts
    of a spire's base): its drop radii are capped (never below droplet / 2) to the largest disc that lies within
    0.97 δ of the layer below (sections ∪ the other pillars' drops).  In place on the stack's PillarSpecs."""
    d2 = min_drop_r(profile)
    lim = WIDEN_FRACTION * float(profile.max_dx_mm())
    groups: dict = {}
    for p in stack.pillars or []:
        if p.id.startswith("G3_tip"):
            groups.setdefault(p.id.rsplit("_", 1)[0], []).append(p)
    for specs in groups.values():
        specs.sort(key=lambda p: p.k0)
        first = specs[0]
        k0 = int(first.k0)
        c = next((c for c in first.centers if c is not None), None)
        if k0 <= 0 or c is None:
            continue
        g = layer_geometry(stack, k0 - 1)
        if g.is_empty:
            continue
        gd = g.buffer(lim, quad_segs=QUAD)
        pt = Point(float(c[0]), float(c[1]))
        r_ok = float(gd.boundary.distance(pt)) if gd.contains(pt) else 0.0
        cap = max(d2, r_ok)
        for p in specs:
            p.radius_mm = float(min(p.radius_mm, cap))


def _printed_below(stack: SectionStack, profile: Any, k: int, skip=None):
    """v1.6: what layer k prints as `slicer.support` counts it — its section ∪ the PRINTED disc (M1: stroke / 2 +
    ArcR − droplet / 2) of every pillar drop there (`skip`: a PillarSpec left out).  EMPTY when nothing."""
    from ..model import printed_arc_radius_for
    sec = stack.sections[k] if 0 <= k < len(stack.sections) and stack.sections[k] is not None else EMPTY
    discs = []
    for p in stack.pillars or []:
        i = int(k) - int(p.k0)
        if p is skip or not 0 <= i < len(p.centers) or p.centers[i] is None:
            continue
        c = p.centers[i]
        discs.append(Point(float(c[0]), float(c[1])).buffer(printed_arc_radius_for(profile, float(p.radius_mm)),
                                                           quad_segs=QUAD))
    if not discs:
        return sec
    return as_section(shapely.union_all([sec] + discs))


def _seat_struts(stack: SectionStack, profile: Any) -> int:
    """v1.6 (fix 2, the optimizer judges what prints): a re-angled strut's first drop prints a disc (M1) that must
    stand within the step limit of what prints on the layer below — the sections there ∪ the pillars' printed discs,
    as SUPPORT counts it.  `reangle` puts the lower end on its parent's track (the part centroids), which can sit
    off the leg's drop (a brace stub pulls the centroid; the truss tower's struts 5.9 µm off, their discs 6.2 µm past
    the leg at 300-LFP, ours).  Such a strut's lower end moves to the nearest place within WIDEN_FRACTION of the step
    limit, its drops re-spaced evenly up to its unchanged upper end — only when it still leans at ≥ θc.  In place on
    the stack's PillarSpecs; returns how many moved."""
    from ..model import printed_arc_radius_for
    from shapely.ops import nearest_points
    nb = numbers(profile)
    lim = WIDEN_FRACTION * nb["delta"]
    tanc = math.tan(math.radians(nb["theta"])) if 0.0 < nb["theta"] < 90.0 else math.inf
    h = float(stack.layer_height_mm) if getattr(stack, "layer_height_mm", None) else nb["h"]
    moved = 0
    for p in stack.pillars or []:
        if not str(p.id).startswith("G3_strut") or len(p.centers) < 2:
            continue
        k0 = int(p.k0)
        a, b = p.centers[0], p.centers[-1]
        if k0 <= 0 or a is None or b is None:
            continue
        B = _printed_below(stack, profile, k0 - 1, skip=p)
        if B.is_empty:
            continue
        pr = printed_arc_radius_for(profile, float(p.radius_mm))
        pa = Point(float(a[0]), float(a[1]))
        if B.buffer(lim, quad_segs=QUAD).contains(pa.buffer(pr, quad_segs=QUAD)):
            continue
        seat = B.buffer(lim, quad_segs=QUAD).buffer(-pr * 1.001, quad_segs=QUAD)
        if seat.is_empty:
            continue
        q = nearest_points(seat, pa)[0]
        n = len(p.centers) - 1
        bx, by = float(b[0]), float(b[1])
        if math.hypot(bx - q.x, by - q.y) * tanc > n * profile.lean_dz_mm(h, "pillar") * (1.0 + 1e-9):
            continue                                   # it would lean under θc: left as it is (the slice says so)
        p.centers = [(float(q.x + (bx - q.x) * i / n), float(q.y + (by - q.y) * i / n)) for i in range(n + 1)]
        moved += 1
    return moved


def _intervals_union(iv: list) -> list:
    out: list = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _iv_intersect(a: list, b: list) -> list:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def silhouette_openings(stack: SectionStack, profile: Any, *, axis: int = 0, min_width: Optional[float] = None,
                        slope_fraction: float = OPENING_SLOPE_FRACTION, step_limit_mm: Optional[float] = None) -> dict:
    """Openings of the stack's front (axis 0: x across, projected along y) or side (axis 1) silhouette that are closed
    to the sides and above (an arch between legs; open to the substrate is fine), each cut down to a pointed arch that
    supports can stand around: top-down, the opening on a layer is at most `slope_fraction` × the step limit wider (per
    side) than the one above, starting from a point under the middle of every roof — so the material beside the arch
    always finds the layer below within the step limit, also at the corners of a front and a side tunnel (≤ 1/√2).
    Returns {k: [(lo, hi), …]} — the open intervals per layer (arches never wider than `min_width`, default one line L,
    left out).  `step_limit_mm` (v1.1 F1): the step limit the arch is cut for (default the profile's own; G1 passes its
    steeper one)."""
    n = stack.n_layers
    L = float(profile.line_width_mm)
    w_min = L if min_width is None else float(min_width)
    step = float(slope_fraction) * float(profile.max_dx_mm() if step_limit_mm is None else step_limit_mm)
    sil = []
    for k in range(n):
        g = layer_geometry(stack, k)
        sil.append(_intervals_union([(p.bounds[axis], p.bounds[axis + 2]) for p in section_parts(g)]) if not g.is_empty
                   else [])
    # gaps between the intervals of each layer (inside its own extent)
    gaps = [[(a[1], b[0]) for a, b in zip(iv, iv[1:]) if b[0] > a[1]] for iv in sil]
    ids, nodes = {}, []
    for k, gs in enumerate(gaps):
        for i, gp in enumerate(gs):
            ids[(k, i)] = len(nodes)
            nodes.append((k, gp))
    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    open_top = set()
    for k in range(n):
        for i, (a, b) in enumerate(gaps[k]):
            me = ids[(k, i)]
            if k + 1 >= n or not sil[k + 1]:
                open_top.add(me)
                continue
            up = sil[k + 1]
            if a < up[0][0] or b > up[-1][1]:          # reaches past the layer above's extent: open to the side above
                open_top.add(me)
            for j, (c, d) in enumerate(gaps[k + 1]):
                if min(b, d) > max(a, c):
                    ra, rb = find(me), find(ids[(k + 1, j)])
                    if ra != rb:
                        parent[ra] = rb
    comp: dict = {}
    for idx in range(len(nodes)):
        comp.setdefault(find(idx), []).append(idx)
    bad_roots = {find(i) for i in open_top}
    out: dict = {}
    for root, members in comp.items():
        if root in bad_roots:
            continue
        by_k: dict = {}
        for idx in members:
            k, gp = nodes[idx]
            by_k.setdefault(k, []).append(gp)
        trimmed: dict = {}
        above: list = []
        for k in sorted(by_k, reverse=True):
            raw = _intervals_union(by_k[k])
            cur = _iv_intersect(raw, _intervals_union([(a - step, b + step) for a, b in above])) if above else []
            for a, b in raw:                           # a roof right above: the arch starts at a point under its middle
                if not any(min(b, d) > max(a, c) for c, d in cur):
                    m = 0.5 * (a + b)
                    cur.append((max(a, m - step), min(b, m + step)))
            cur = _intervals_union(cur)
            trimmed[k] = cur
            above = cur
        if trimmed and max(b - a for iv in trimmed.values() for a, b in iv) >= w_min:
            for k, iv in trimmed.items():
                out.setdefault(k, []).extend(iv)
    return {k: _intervals_union(v) for k, v in out.items()}


def openings_exclude(stack: SectionStack, profile: Any, *, step_limit_mm: Optional[float] = None,
                     min_width: Optional[float] = None, core: float = 1.0) -> Optional[list]:
    """Per layer, the see-through tunnels of the front and side silhouette openings (`silhouette_openings`) as strips
    through the whole part — supports never enter them, so the arches stay open; None when there is no opening.
    `step_limit_mm`, `min_width` as `silhouette_openings` (v1.1 F1: G1 and the repair keep the openings too, from
    KEEP_OPENING_MIN_W_MT × the min trace wide: after F3 a window between thin posts is the gap their beads leave).
    `core` < 1 (the repair, v1.1 F1): only the middle `core` share of each opening is kept out — a repair may narrow
    an opening (a post beside a window re-angled toward it) but never close it."""
    bb = bounds_xy(stack)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    pad = 1.0
    fr = silhouette_openings(stack, profile, axis=0, step_limit_mm=step_limit_mm, min_width=min_width)
    sd = silhouette_openings(stack, profile, axis=1, step_limit_mm=step_limit_mm, min_width=min_width)
    if not fr and not sd:
        return None
    ex = []
    c = min(1.0, max(0.0, float(core)))

    def mid(a: float, b: float) -> tuple:
        if c >= 1.0:
            return a, b
        m, h = 0.5 * (a + b), 0.5 * c * (b - a)
        return m - h, m + h
    for k in range(stack.n_layers):
        strips = [shapely.box(*(lambda a_, b_: (a_, y0 - pad, b_, y1 + pad))(*mid(a, b))) for a, b in fr.get(k, [])]
        strips += [shapely.box(*(lambda a_, b_: (x0 - pad, a_, x1 + pad, b_))(*mid(a, b))) for a, b in sd.get(k, [])]
        ex.append(as_section(shapely.union_all(strips)) if strips else EMPTY)
    return ex


def _closed_clusters(parts: list, shapes: list, link: float, r: float):
    """Union of `shapes` (the printable form of `parts`), closed by r per cluster: parts within `link` of each other in
    the design belong to one cluster; clusters are never bridged to each other by the closing."""
    if not shapes:
        return EMPTY
    m = len(parts)
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    tree = shapely.STRtree(parts)
    for i, p in enumerate(parts):
        for j in tree.query(p, predicate="dwithin", distance=link):
            j = int(j)
            if j != i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups: dict = {}
    for i in range(m):
        groups.setdefault(find(i), []).append(shapes[i])
    out = []
    for gs in groups.values():
        g = as_section(shapely.union_all(gs))
        out.append(closing(g, r) if len(gs) > 1 else g)
    return as_section(shapely.union_all(out))


def _is_plate(sg: SliceGraph, c: Chain, h: float) -> bool:
    """A wide member is a plate when it is thinner (in z) than half its smaller width (ours)."""
    height = (c.k1 - c.k0 + 1) * h
    return height < 0.5 * c.width_mm


register("abstract_members", abstract_members)

__all__ = ["abstract_members", "build_skeleton", "clean_section", "clean_sections", "closing", "count_fail_layers",
           "make_printable", "numbers", "openings_exclude", "ring_gaps", "sanitize_section", "sanitize_sections", "sanitize_stack", "part_width", "reangle", "section_bodies",
           "silhouette_openings", "slice_graph", "stand", "steady_compact", "support_below", "thicken_part",
           "thicken_section", "volume_iou", "widen_narrow"]
