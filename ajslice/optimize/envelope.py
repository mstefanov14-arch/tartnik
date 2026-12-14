"""
ajslice.optimize.envelope — G1 `widen_below` and G2 `trim_unsupported` (v1.0, module; design specification).

Every AJ layer can reach at most δ = dz / tan θc beyond the layer below (the SUPPORT rule, C3; 300-LFP: θc = 55°
[ASSUMED, process rule] → δ = 0.70 dz = 1.40 µm per 2 µm layer).

G1 widen_below — the top-down pass  S′(k−1) = S(k−1) ∪ erode(S′(k), δ(k))  (the AM filter of topology optimisation,
applied to slices).  Material is added only where the layer above is not supported: under an overhang it builds a
slope at the critical angle down to the substrate or to the first section that holds it (Benchy's hull, the Eiffel's
legs, the mushroom's cap).  process rule: "more material and thicker walls is fine", "removing details should NOT be
done" — nothing of the design is removed, ever.
  * δ is taken ``slack`` (2 %) inside the limit, so the polygon approximations of the erosion and of the check never
    leave a sliver past it (the slope is 55.6° instead of 55.0° on 300-LFP);
  * a part too thin to survive the erosion (narrower than 2δ — far below one bead) is continued straight down
    (vertical is always printable), so nothing floats;
  * ``mode="solid"`` keeps the whole skirt; ``mode="shell"`` (the "preserve" default) keeps a band of ``shell_beads``
    printed widths along the new surface and leaves the inside open as a cavity whose ceiling closes at the critical
    angle (an inverted V: it widens by δ per layer on each side going down — a flat ceiling would be a bridge);
  * ``max_added_ratio``: when the solid skirt adds more than this × the design volume, the shell is used instead;
    if that is still more, the report warns (the volume is the candidate's score — maintainer: "the overall volume is key").
  After the pass every layer satisfies S(k) ⊆ dilate(S(k−1), δ) up to sliver tolerance (`pipeline.slice_sections`
  confirms it: 0 SUPPORT FAIL layers on the mushroom / hull fixtures).
  v1.6 work-package (user/process Q4: "a printed wall, or angled strut"): under a slender cantilever the support is one WALL as wide
  as the ledge whose top rises at the critical angle from the part (`_with_gussets`), not a slope that also closes in
  from its sides; the parts holding support print as walls / fills, never drop columns (``meta["no_strut"]``,
  `mark_support`); drops hold the layer above with their printed disc (M1).

G2 trim_unsupported — the bottom-up pass  S′(k) = S(k) ∩ dilate(S′(k−1), δ(k)): what cannot be built is cut away.
It REMOVES material, so it refuses unless ``allow_removal=True`` (maintainer: no detail removal by default).

Pillar drops (`PillarSpec`) count as support for the layer above; they are never changed.  Units mm (contracts).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import shapely
from shapely.geometry import Point

from ..progress import poll
from ..assumptions import Assumption, register as _register_assumption   # v1.6 work-package
from .contracts import OpReport, SectionStack
from .registry import register
from .stack import (EMPTY, as_section, derive, layer_geometry, layer_runs, pillar_centers_at, pillar_disc,
                    section_parts, volume_mm3)

#: δ is taken this fraction inside dz / tan θc (ours [ASSUMED]: 2 % → 55.6° on a 55° preset)
SLACK = 0.02
#: buffer resolution of the erosions (as the SUPPORT check: 16 segments per quarter circle)
QUAD_SEGS = 16
#: added / residue pieces smaller than this share of (droplet/2)² are numerical slivers, not material (ours)
SLIVER_FRAC = 1e-4
#: the shell band, in printed line widths
SHELL_BEADS = 2.0
#: every eroded / dilated outline is simplified by this fraction of δ (ours): a round-join offset subdivides each convex
#: corner again, so iterating it layer after layer multiplied the vertices (193 → 12,289 per ring on the mushroom's
#: shell, and the manifold union of those rings took a minute); half the slack, so the slope stays inside the limit
SIMPLIFY_FRAC = 0.01
#: a spot past δ is a real one only where it is thicker than 2 × this × δ (ours): thinner ones are the polygon
#: approximations of two nearly coincident outlines (a few nm); cutting them shaved the whole slope a little more on
#: every layer, a cascade that took the hull shell's stern corners away and left 65,000-vertex layers on the truss
#: tower that the slicer ran out of memory on.  2 × 0.008 δ = 22 nm stays inside the 2 % slack (28 nm on 300-LFP),
#: so even a persistent sliver keeps the slicer's 5-layer slope under the limit
GROUND_EPS_FRAC = 0.008
#: v1.1 F1: G1 keeps out of this middle share of every front / side opening (1 = all of it) [ASSUMED]
OPENING_CORE = 1.0
#: every changed layer is finally simplified by this fraction of δ (3 nm on 300-LFP; ours): a guard against vertex
#: clusters from any union of nearly coincident outlines (the slicer's wall cover grows with the vertex count)
FINAL_SIMPLIFY_FRAC = 0.002


class RemovalNotAllowed(ValueError):
    """G2 removes material; process rule: "Removing details should NOT be done" — the user has to allow it."""


def _check(cancel) -> None:
    if cancel is None:
        from ..progress import poll
        poll()                                         # no cancel handed in: the run's user stop (`stop_scope`)
        return
    if hasattr(cancel, "check"):
        cancel.check()
        return
    if callable(cancel) and cancel():
        from ..progress import Cancelled
        raise Cancelled("optimizer cancelled by the user")


def step_mm(profile, dz_mm: float, *, angle_deg: Optional[float] = None, slack: float = SLACK) -> float:
    """δ = dz / tan θ, `slack` inside the limit (θ = the profile's critical angle unless given)."""
    th = float(profile.critical_angle_deg if angle_deg is None else angle_deg)
    if not 0.0 < th < 90.0:
        return 0.0 if th >= 90.0 else math.inf
    return max(0.0, float(dz_mm) / math.tan(math.radians(th)) * (1.0 - float(slack)))


def _simp(g, d: float):
    """`g` simplified by SIMPLIFY_FRAC × δ (topology kept)."""
    if g is None or g.is_empty or d <= 0:
        return g
    out = shapely.simplify(g, SIMPLIFY_FRAC * d, preserve_topology=True)
    return out if out.is_valid else as_section(out)


def _simplified(g, t: float):
    out = shapely.simplify(g, t, preserve_topology=True)
    return out if out.is_valid else as_section(out)


def _erode_over(g, d: float):
    """A simplified outline that CONTAINS erode(g, d): eroded by d − 1.2 t, then simplified by t = SIMPLIFY_FRAC × δ
    (a simplification moves the outline by at most t), so the support it gives the layer above never exceeds δ — the
    simplification spends none of the slack (the slope is ~0.3° steeper on average)."""
    if g is None or g.is_empty or d <= 0:
        return g
    t = SIMPLIFY_FRAC * d
    e = g.buffer(-(d - 1.2 * t), quad_segs=QUAD_SEGS)
    return e if e.is_empty else _simplified(e, t)


def _within(g, d: float, grow: float = 0.0):
    """A simplified outline INSIDE dilate(g, grow): dilated by grow − 1.2 t, then simplified by t (for cavities: a
    smaller cavity only adds material)."""
    if g is None or g.is_empty:
        return g
    t = SIMPLIFY_FRAC * d
    e = g.buffer(grow - 1.2 * t, quad_segs=QUAD_SEGS)
    return e if e.is_empty else _simplified(e, t)


def _real_spots(g, d: float, droplet_mm: float, outline=None):
    """The parts of `g` (material past the layer below + δ) that are real: thicker than 2 × GROUND_EPS_FRAC × δ and
    not the SUPPORT check's noise (`_flaggable`; v1.6 work-package: with ``outline``, the layer's own boundary, by the check's
    edge rule), grown back by that margin so the cut takes the sliver along the outline with it (no nm-thin strip left
    standing, no cluster of vertices)."""
    if g is None or g.is_empty:
        return EMPTY
    eps = GROUND_EPS_FRAC * d
    core = g.buffer(-eps, quad_segs=4)
    if core.is_empty:
        return EMPTY
    real = _flaggable(core.buffer(eps, quad_segs=4), droplet_mm, outline=outline)
    return real if real.is_empty else real.buffer(eps, quad_segs=4)


def _drops(stack: SectionStack, k: int, profile=None):
    """Layer k's pillar drops.  Without ``profile``: discs of the PillarSpec's Arc radius — the DESIGN (what the stack and
    its mesh hold).  v1.6 work-package (M1, the coordinator's hand-over from work-package): with ``profile``, discs of the PRINTED
    radius (`model.printed_arc_radius_for`, stroke / 2 + ArcR − droplet / 2) — what prints and holds the layer above,
    as `slicer.support` counts a drop."""
    d = pillar_centers_at(stack, k)
    if not d:
        return EMPTY
    if profile is None:
        return shapely.union_all([pillar_disc((x, y), r) for x, y, r in d])
    from ..model import printed_arc_radius_for
    return shapely.union_all([pillar_disc((x, y), printed_arc_radius_for(profile, r)) for x, y, r in d])


def _big(g, min_area: float):
    """Only the parts of `g` larger than `min_area` (slivers dropped)."""
    if g is None or g.is_empty:
        return EMPTY
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > min_area]
    if not parts:
        return EMPTY
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts) if shapely.MultiPolygon(parts).is_valid \
        else shapely.union_all(parts)


def _flaggable(g, d_mm: float, outline=None):
    """The parts of an unsupported residue that the SUPPORT check would flag: not tessellation noise (its noise rule:
    edge < droplet/2 AND area < (droplet/2)², here with the outline as the edge) and not a numerical sliver (area <
    (droplet/20)²).  v1.6 work-package: with ``outline`` (the boundary of the layer the residue is cut from) the edge is the
    check's own — that outline inside the part, against droplet / 2; without it the part's whole perimeter against one
    droplet, which let a thin tip with 21 µm of overhanging edge pass as noise (G1 on the truss tower at 60°: a 10 µm
    flat jut at layer 77, ours)."""
    if g is None or g.is_empty:
        return EMPTY

    def noise(p) -> bool:
        if p.area >= 0.25 * d_mm * d_mm:
            return False
        if outline is None:
            return p.length < d_mm
        return float(outline.intersection(p.buffer(1e-9, quad_segs=4)).length) < 0.5 * d_mm
    keep = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area >= (0.05 * d_mm) ** 2
            and not noise(p)]
    if not keep:
        return EMPTY
    return keep[0] if len(keep) == 1 else shapely.union_all(keep)


def _dz(stack: SectionStack, k: int) -> float:
    return float(stack.z_mm[k] - stack.z_mm[k - 1]) if k > 0 else float(stack.layer_height_mm)


def _as_printed(g, profile, design=None, below=None, d: float = 0.0):
    """What a layer deposits for the support's purpose: parts narrower than the min trace print as one bead of the
    line width (the slicer widens them, and merges close ones into footprints grown by ~L/2 — `slicer.widen`), so the
    layer below must hold the bead, not the thinner design outline (Benchy at 500 µm: 30 µm "flat overhangs" of the
    merged footprints otherwise).  A thin part of the DESIGN that the design layer below already holds (`below`, within
    δ = `d`) gets no bead: a straight thin wall standing on its floor or on itself prints bead on bead — the scalloped
    cup's straight wall got a skirt (+37 % top area, QA m9) the slicer never asks for (it slices with 0 FAIL / 0 WARN)."""
    if g is None or g.is_empty:
        return g
    from ..slicer.slice import is_thinner_than, polygon_min_width
    mt = float(profile.min_trace_mm)
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0]
    thin = [p for p in parts if polygon_min_width(p) < mt or is_thinner_than(p, mt)]
    if not thin:
        return g
    held = below.buffer(d * 1.02, quad_segs=QUAD_SEGS) if (below is not None and not below.is_empty and d > 0) else None
    half = float(profile.line_width_mm) / 2.0
    beads = []
    for p in thin:
        b = p.buffer(half, quad_segs=QUAD_SEGS)
        if held is not None and design is not None and not design.is_empty and p.intersects(design) \
                and p.intersection(design).area > 0.5 * p.area and p.difference(held).area <= 0.01 * p.area \
                and not any(q is not p and b.intersects(q) for q in parts):
            continue                                   # a LONE design wall on the design below: bead on bead (the
            # slicer merges a bead only where it overlaps another part — the truss columns beside their supports)
        beads.append(b)
    return shapely.union_all([g] + beads) if beads else g


def _printed_support(g, design, profile):
    """`g` with the thin SUPPORT portions of every part thinner than the min trace widened by half a line width, as
    `_as_printed` assumes the slicer prints them.  The slicer widens such a contour itself, but a thin support ring
    came out inside out (its hole as the polygon, the core inside it gone: the truss tower's SUPPORT failures), so
    the support carries its printed width.  A design part with no real support in it is left to the slicer's own
    thin-part rules (its pillars); the design is never changed, only material added around the support."""
    if g is None or g.is_empty:
        return g
    from ..slicer.slice import is_thinner_than, polygon_min_width
    mt = float(profile.min_trace_mm)
    half = float(profile.line_width_mm) / 2.0
    wide = []
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon" or p.area <= 0:
            continue
        if not (polygon_min_width(p) < mt or is_thinner_than(p, mt)):
            continue
        sup = p.difference(design) if not design.is_empty and p.intersects(design) else p
        if sup.is_empty or sup.area <= 0.01 * p.area:
            continue                                   # the design's own thin part: the slicer's rules apply
        thin = p.difference(p.buffer(-0.499 * mt, quad_segs=4).buffer(0.5 * mt, quad_segs=QUAD_SEGS))
        thin = _big(thin.intersection(sup) if sup is not p else thin, 1e-4 * mt * mt)
        if not thin.is_empty:
            wide.append(thin.buffer(half, quad_segs=QUAD_SEGS))
    return shapely.union_all([g] + wide) if wide else g


#: a support that would otherwise thin out to nothing keeps a core this many min traces wide, so it ends on a vertical
#: column down to the body's own material or the substrate — never in mid-air (as G3's `skeleton.CORE_FACTOR`, ours)
CORE_FACTOR = 1.05
#: added support keeps the clearance (at the stack's height) + this many line widths from every OTHER body — the
#: overspray margin of G5's ceramic default (`joints.MATERIALS`) [ASSUMED]: G1 never fuses separate bodies
BODY_MARGIN_L = 0.5


def body_gap_mm(profile, n_layers: int) -> float:
    """The gap G1 keeps between its support and any other body: clearance_at(n) + BODY_MARGIN_L × the line width."""
    return float(profile.clearance_at_mm(max(1, int(n_layers)))) + BODY_MARGIN_L * float(profile.line_width_mm)


#: `label_bodies`' shortcut takes part i of two layers of one run as the same part when their bounds agree within this
#: many × stack.RUN_TOL_MM (two layers of a run each lie within RUN_TOL_MM of its first layer, hence 2) [ASSUMED]
PAIR_TOL_RUNS = 2.0


def _same_order(lo: list, hi: list) -> bool:
    """True when part i of `hi` lies on part i of `lo` for every i: the same bounds within PAIR_TOL_RUNS × RUN_TOL_MM
    and hi[i]'s representative point inside lo[i] (vectorised; a few µs per part)."""
    from .stack import RUN_TOL_MM
    tol = PAIR_TOL_RUNS * RUN_TOL_MM
    a, b = np.asarray(lo, dtype=object), np.asarray(hi, dtype=object)
    if np.any(np.abs(shapely.bounds(a) - shapely.bounds(b)) > tol):
        return False
    pts = shapely.point_on_surface(b)
    return bool(np.all(shapely.intersects_xy(a, shapely.get_x(pts), shapely.get_y(pts))))


def label_bodies(stack: SectionStack) -> tuple[list, list, int]:
    """(parts per layer, body id per part, number of bodies): the polygons of every layer's geometry (sections ∪
    pillar drops), joined into one body when they overlap a polygon of the next layer (3D connectivity).

    A part is joined to the part of the next layer it overlaps, never by its place in the list.  Shortcut: two
    neighbouring layers of one run (`layer_runs`: the same shape within RUN_TOL_MM), no pillar drops, the same number
    of parts, and part i of the upper layer lies on part i of the lower one (`_same_order`: the same bounds within
    PAIR_TOL_RUNS × RUN_TOL_MM and its representative point inside) — then part i continues part i (a prism) with no
    overlap test.  Where the parts come in another order (a slice may list the same parts differently), the overlap
    test pairs them."""
    n = stack.n_layers
    parts = []
    for k in range(n):
        g = layer_geometry(stack, k)
        parts.append([q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 0]
                     if not g.is_empty else [])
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

    run_of = {}
    for r, (a, b) in enumerate(layer_runs(stack)):
        for kk in range(a, b):
            run_of[kk] = r
    for k in range(n - 1):
        lo, hi = parts[k], parts[k + 1]
        if not lo or not hi:
            continue
        if run_of.get(k) == run_of.get(k + 1) and len(lo) == len(hi) and not pillar_centers_at(stack, k) \
                and not pillar_centers_at(stack, k + 1) and _same_order(lo, hi):
            for i in range(len(lo)):                   # the same shape: each part continues itself (a prism)
                ra, rb = find(base[k] + i), find(base[k + 1] + i)
                if ra != rb:
                    parent[ra] = rb
            continue
        tree = shapely.STRtree(lo)
        for j, q in enumerate(hi):
            for i in tree.query(q, predicate="intersects"):
                # interiors overlap (not just touching): a relate test, not the intersection's area — a layer of 631
                # holes made that 119 s on the hex disc
                if lo[int(i)].relate_pattern(q, "T********"):
                    ra, rb = find(base[k] + int(i)), find(base[k + 1] + j)
                    if ra != rb:
                        parent[ra] = rb
    # slivers (under metrics.BODY_MIN_SHARE of the largest body: pieces of thin members a slice cuts apart) belong to
    # the nearest body on their layer — they are not bodies of their own to keep a clearance from
    from .metrics import BODY_MIN_SHARE
    vol: dict = {}
    for k, ps in enumerate(parts):
        for i, q in enumerate(ps):
            r = find(base[k] + i)
            vol[r] = vol.get(r, 0.0) + q.area
    if vol:
        vmax = max(vol.values())
        big = {r for r, v in vol.items() if v >= BODY_MIN_SHARE * vmax}
        if len(big) < len(vol):
            largest = max(vol, key=vol.get)
            for k, ps in enumerate(parts):
                keep = [i for i in range(len(ps)) if find(base[k] + i) in big]
                small = [i for i in range(len(ps)) if find(base[k] + i) not in big]
                if not small:
                    continue
                if not keep:                           # a layer of slivers only: nearest layer with a body
                    for dk in range(1, n):
                        for kk in (k - dk, k + dk):
                            if 0 <= kk < n and any(find(base[kk] + i) in big for i in range(len(parts[kk]))):
                                ref = [(kk, i) for i in range(len(parts[kk])) if find(base[kk] + i) in big]
                                break
                        else:
                            continue
                        break
                    else:
                        ref = []
                else:
                    ref = [(k, i) for i in keep]
                tree = shapely.STRtree([parts[kk][i] for kk, i in ref]) if ref else None
                for i in small:
                    r = find(base[k] + i)
                    if r in big:
                        continue
                    if tree is None:
                        target = largest
                    else:
                        kk, ii = ref[int(tree.nearest(ps[i]))]
                        target = find(base[kk] + ii)
                    parent[r] = target
    roots: dict = {}
    ids = []
    for k, ps in enumerate(parts):
        ids.append([roots.setdefault(find(base[k] + i), len(roots)) for i in range(len(ps))])
    return parts, ids, len(roots)


def _wide(e, w: float) -> bool:
    """Some part of `e` holds a disc of diameter w."""
    for q in shapely.get_parts(e):
        if q.geom_type != "Polygon" or q.area < 0.78 * w * w:
            continue
        if q.buffer(-w / 2.0 * 0.999, quad_segs=4).is_empty:
            continue
        return True
    return False


def _core(src, w: float):
    """A disc of diameter w at the inscribed centre of `src`'s largest part."""
    q = max((x for x in shapely.get_parts(src) if x.geom_type == "Polygon"), key=lambda x: x.area)
    try:
        c = shapely.get_point(shapely.maximum_inscribed_circle(q, tolerance=max(1e-7, w / 40.0)), 0)
    except Exception:
        c = q.representative_point()
    return Point(float(c.x), float(c.y)).buffer(w / 2.0, quad_segs=8)


def _with_cores(held_by, er, held, w: float):
    """`er` plus a core of width w under every component of `held_by` that does not stand on `held` (the body's own
    material below) and whose erosion holds no disc of width w: the slope then ends on a vertical column, never on
    nothing (B4 found G1 cones ending in mid-air)."""
    cores = []
    for c in shapely.get_parts(held_by):
        if c.geom_type != "Polygon" or c.area <= 0:
            continue
        if not held.is_empty and c.intersects(held) and c.intersection(held).area > 1e-14:
            continue                                   # standing on its own material: the slope converges onto it
        e = er.intersection(c) if not er.is_empty else EMPTY
        if not e.is_empty and _wide(e, w):
            continue
        cores.append(_core(e if (not e.is_empty and e.area > 1e-14) else c, w))
    return shapely.union_all([er] + cores) if cores else er


#: v1.6 work-package (user/process Q4 2026-11-10: "a printed wall, or angled strut to make an overhang possible"; plan Q4: "a slender
#: overhang gets a gusset, not a block"): an overhang at most this many line widths across, jutting from the body's own
#: material, is held by a WALL — a gusset as wide as the ledge — whose top recedes by δ a layer only in the direction
#: away from that material; its sides stay vertical.  The plain erosion also shrank such a ledge's support from its
#: sides (2 δ a layer): under the bracket's 60 µm arm it thinned to a sliver within 13 layers, was widened again as
#: printed, and left a saw-tooth of thin drop columns that leaned (34 FAIL layers at preset 300, ours).  user/process "one or
#: two lines thick" [ASSUMED]
GUSSET_MAX_LINES = 2.0
#: v1.6 work-package: a ledge is a cantilever, held by a wall, when it reaches at least this many times its width from the part
#: (ours [ASSUMED]: the bracket's arm reaches 4 widths; a wedge or a cone's tail, about one, converges by itself)
GUSSET_REACH_WIDTHS = 2.0
#: an edge of the support recedes only where it faces away from the material by more than this (cos of the angle
#: between its outward normal and the way away from the material, ours): an edge along that way (a wall's side) stays
#: vertical
GUSSET_FACING_MIN = 0.05


_register_assumption(Assumption(
    "GUSSET_MAX_LINES", __name__, lambda: GUSSET_MAX_LINES, "line widths",
    "how wide (across) an overhang jutting from the part may be for the support under it to be a wall (a gusset) whose "
    "top rises at the critical angle from the part; a wider overhang gets a slope that also closes in from its sides",
    "process rule (Q4: \"a printed wall, or angled strut\"; \"one or two lines thick\") [ASSUMED]", ""))


_register_assumption(Assumption(
    "GUSSET_REACH_WIDTHS", __name__, lambda: GUSSET_REACH_WIDTHS, "× its width",
    "how far an overhang must reach out of the part, in its own widths, to be held by a wall rising from the part "
    "rather than by a slope that closes in from all sides (a short wedge converges onto the part by itself)",
    "ours, work-package 2026-11-11 [ASSUMED]", ""))


def _slender_ledges(T, held, d: float, profile, prev=None, design=None):
    """The overhangs of `T` (a layer as printed) past δ of `held` (the body's own material on the layer below) that
    are held by a wall: attached to `held` along one contact (within 1.5 δ; held from two sides is a ceiling), at most
    GUSSET_MAX_LINES line widths across (twice the radius of the largest circle inside), and a cantilever — a ledge of
    the design itself (`design`, the layer as designed: a wall starts under the part, never under support the slope
    made) reaching at least GUSSET_REACH_WIDTHS × that width from `held`, or continuing the wall of the layer above
    (`prev`, the zone the last wall stood in) while it still reaches farther than half its width + δ; [] when none."""
    if d <= 0 or T is None or T.is_empty or held is None or held.is_empty:
        return []
    wmax = GUSSET_MAX_LINES * float(profile.line_width_mm)
    O = T.difference(held.buffer(d * 1.02, quad_segs=QUAD_SEGS))
    if O.is_empty:
        return []
    noise = (0.05 * float(profile.droplet_mm)) ** 2
    out = []
    for c in shapely.get_parts(O):
        if c.geom_type != "Polygon" or c.area <= noise:
            continue
        try:
            r = float(shapely.maximum_inscribed_circle(c, tolerance=max(1e-7, wmax / 100.0)).length)
        except Exception:
            r = 2.0 * float(c.area) / max(float(c.length), 1e-12)
        if 2.0 * r > wmax or 2.0 * r < 0.5 * float(profile.min_trace_mm):
            continue                                   # too wide for one wall; or a sliver (the slicer prints it one
            #                                            line wide, the plain slope's own rules hold it)
        # a cantilever: the plain slope closes in from its sides (δ a layer) and thins out to nothing after r / δ
        # layers, its far end then still (reach − r) out — a strip far longer than wide.  A wedge or a cone's tail
        # converges onto the material by itself (its sides meet the material as they close in): left to the slope
        reach = float(np.max(shapely.distance(shapely.points(shapely.get_coordinates(c)), held)))
        # (the wall above goes on only where this ledge stands inside it: a wall never widens going down)
        wall_above = prev is not None and not prev.is_empty and c.intersects(prev) \
            and c.intersection(prev).area >= 0.9 * c.area
        starts = design is not None and not design.is_empty and c.intersects(design) \
            and c.intersection(design).area >= 0.5 * c.area
        if not ((starts and reach >= GUSSET_REACH_WIDTHS * 2.0 * r) or (wall_above and reach > r + d)):
            continue
        # attached to `held` along ONE contact: standing on nothing is the slope and its core; held from two sides
        # is a ceiling or a gap between parts, not a ledge
        x0, y0, x1, y1 = c.bounds
        near = held.intersection(shapely.box(x0 - 3.0 * d, y0 - 3.0 * d, x1 + 3.0 * d, y1 + 3.0 * d))
        if near.is_empty:
            continue
        touch = near.buffer(d * 1.5, quad_segs=8).difference(near.buffer(d * 0.5, quad_segs=8))
        contact = [q for q in shapely.get_parts(c.buffer(0.6 * d, quad_segs=4).intersection(touch))
                   if q.geom_type == "Polygon" and q.area > noise]
        if len(contact) == 1:
            out.append(c)
    return out


def _far_band(T, held, d: float, zone, direction=None):
    """The band of `T` that a wall under it gives up on the layer below (`_with_gussets`): every edge of T inside
    `zone` that faces away from `held` swept back by d along the way away from it, so each point of that edge keeps
    material d behind it; an edge along that way (a wall's side) gives up nothing.  The way is ``direction`` (a unit
    vector: the ledge's own, from the part out along it) when given, else the direction from the nearest point of
    `held`.  None when no edge faces away."""
    from shapely.geometry.polygon import orient
    seg = 0.25 * float(d) if d > 0 else 0.0
    rings = []
    for p in shapely.get_parts(T):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        p = orient(p, 1.0)                             # exterior CCW, holes CW: the outward normal is (dy, −dx)
        for r in [p.exterior] + list(p.interiors):
            c = np.asarray(r.coords, dtype=float)
            if len(c) >= 3:
                rings.append(c)
    if not rings:
        return None
    a = np.vstack([c[:-1] for c in rings])
    b = np.vstack([c[1:] for c in rings])
    # long edges in pieces of at most a few δ: the way away from the material changes along a long side
    L = np.hypot(*(b - a).T)
    n_sub = np.maximum(1, np.ceil(L / max(seg * 8.0, 1e-9)).astype(int))
    if n_sub.max() > 1:
        rep = np.repeat(np.arange(len(a)), n_sub)
        t0 = np.concatenate([np.arange(m) / m for m in n_sub])
        t1 = np.concatenate([np.arange(1, m + 1) / m for m in n_sub])
        a, b = a[rep] + (b[rep] - a[rep]) * t0[:, None], a[rep] + (b[rep] - a[rep]) * t1[:, None]
    m = 0.5 * (a + b)
    inz = shapely.intersects_xy(zone, m[:, 0], m[:, 1])
    if not inz.any():
        return None
    a, b, m = a[inz], b[inz], m[inz]
    e = b - a
    le = np.hypot(*e.T)
    ok = le > 1e-12
    a, b, m, e, le = a[ok], b[ok], m[ok], e[ok], le[ok]
    nrm = np.c_[e[:, 1], -e[:, 0]] / le[:, None]
    lines = shapely.shortest_line(shapely.points(m), held)
    q = shapely.get_coordinates(shapely.get_point(lines, 1))
    v = m - q
    lv = np.hypot(*v.T)
    good = lv > 1e-9                                   # (an edge on the part itself gives up nothing)
    g = np.zeros_like(v)
    if direction is not None:
        g[:] = np.asarray(direction, dtype=float)
    else:
        g[good] = v[good] / lv[good, None]
    face = np.einsum("ij,ij->i", nrm, g)
    sel = good & (face > GUSSET_FACING_MIN)
    if not sel.any():
        return None
    a, b, g = a[sel], b[sel], g[sel]
    quads = np.stack([a, b, b - d * g, a - d * g, a], axis=1)
    polys = shapely.polygons(quads)
    polys = polys[shapely.is_valid(polys) & (shapely.area(polys) > 0)]
    if not len(polys):
        return None
    return shapely.union_all(polys)


#: v1.6.0 (the 1.5-regression gate): CPU seconds this process has spent finding the walls under ledges
#: (`_with_gussets`, new in 1.6).  The optimizer's run aim leaves the support operator's share of it out
#: (`gusset_seconds`, `candidates._optimize`): on the sand-dune pot at 500 µm the wall check was 29 of the support's
#: 40 s, and with it counted 1.6 stopped before the 45° hollow support 1.5.0 offered
_GUSSET_CPU = [0.0]
#: the same in seconds of work (`workmeter.work_seconds`, this thread's optimizer run) for budget="work"
_GUSSET_WORK = [0.0]


def gusset_seconds() -> float:
    """CPU seconds spent in `_with_gussets` in this process so far (every thread: `time.process_time`); under an
    optimizer run with budget="work", the seconds of work counted inside it (the same on every machine)."""
    from ..workmeter import by_work
    return _GUSSET_WORK[0] if by_work() else _GUSSET_CPU[0]


def _with_gussets(T, er, held, d: float, profile, record: Optional[list] = None, k: Optional[int] = None,
                  prev=None, zone_out: Optional[list] = None, design=None):
    """v1.6 work-package: `er` (the layer above `T` eroded by δ) plus, under every slender ledge of T (`_slender_ledges`), the
    wall that holds it: T less the band its edges that face away from `held` give up (`_far_band`) — the wall's top
    recedes by δ a layer from the material, its sides stay vertical (user/process Q4).  It only adds to `er` (inside T), so the
    layer above is held at least as well.  `record` gets (k, the ledge's width µm) per wall; `prev` = the zone of the
    wall on the layer above (a wall goes on down while it is still a cantilever), `zone_out` gets this layer's.
    Its CPU time is counted (`gusset_seconds`)."""
    import time
    from ..workmeter import work_seconds
    t0, w0 = time.process_time(), work_seconds()
    try:
        return _with_gussets_timed(T, er, held, d, profile, record, k, prev, zone_out, design)
    finally:
        _GUSSET_CPU[0] += time.process_time() - t0
        _GUSSET_WORK[0] += work_seconds() - w0


def _with_gussets_timed(T, er, held, d: float, profile, record, k, prev, zone_out, design):
    """`_with_gussets`' work (its doc)."""
    ledges = _slender_ledges(T, held, d, profile, prev, design)
    if not ledges:
        return er
    zone = shapely.union_all(ledges).buffer(1.05 * d, quad_segs=8)
    if zone_out is not None:
        zone_out.append(zone)
    t = SIMPLIFY_FRAC * d
    eps = GROUND_EPS_FRAC * d
    bands = []
    for c in ledges:                                   # each ledge recedes along its own way out of the part: from
        # the part's nearest point to the ledge's middle — the wall's sides, along that way, stay vertical (the
        # nearest point of a round post would tilt them, and the wall would thin out going down)
        mid = c.centroid if c.contains(c.centroid) else c.representative_point()
        q = shapely.get_point(shapely.shortest_line(mid, held), 1)
        u = np.array([mid.x - q.x, mid.y - q.y])
        nu = float(np.hypot(*u))
        bc = _far_band(T, held, d - 1.2 * t - eps, c.buffer(1.05 * d, quad_segs=8),
                       direction=(u / nu) if nu > 1e-9 else None)
        if bc is not None:
            bands.append(bc)
    band = shapely.union_all(bands) if bands else None
    # the bands of neighbouring edges meet a hair apart (each edge has its own way away from the material): grown by
    # eps they close, and the wall is opened by eps — no nm-thin spike is left to be widened as printed next layer
    wall = T if band is None else T.difference(band.buffer(eps, quad_segs=2))
    wall = wall.intersection(zone)
    if not wall.is_empty:
        wall = wall.buffer(-eps, quad_segs=2).buffer(eps, quad_segs=2).intersection(T)
    if wall.is_empty:
        return er
    wall = _simplified(as_section(wall), t)
    if record is not None:
        for c in ledges:
            try:
                r = float(shapely.maximum_inscribed_circle(c, tolerance=1e-6).length)
            except Exception:
                r = 0.0
            record.append((k, round(2000.0 * r, 1)))
    return as_section(shapely.union_all([er, wall])) if er is not None and not er.is_empty else wall


def _solid_pass(stack: SectionStack, profile, delta_of, cancel, min_area: float,
                exclude: Optional[list] = None) -> tuple[list, list, dict]:
    """Top-down, body by body: (new sections, added geometry per layer, notes {"clipped": layers, "bodies": n}).
    S′_b(k−1) = S_b(k−1) ∪ erode(S′_b(k) as printed, δ) [∪ cores] [∪ residue straight down], minus the clearance
    zone of every other body (its material + support so far) — so a support never bridges two bodies — and minus
    `exclude[k−1]` (v1.1 F1: the see-through tunnels of the design's front / side openings, `skeleton.openings_exclude`,
    already pointed at the top): the erosion then widens each tunnel by δ per layer below its roof, so a window or a
    door stays see-through as a pointed arch at the critical angle instead of being filled."""
    n = stack.n_layers
    secs = list(stack.sections)
    added = [EMPTY] * n

    def ex_at(k: int):
        if exclude is None or not 0 <= k < len(exclude):
            return None
        g = exclude[k]
        return g if g is not None and not g.is_empty else None
    n_kept = set()
    parts, ids, nb = label_bodies(stack)
    orig = []
    for k in range(n):
        per: dict = {}
        for q, b in zip(parts[k], ids[k]):
            per.setdefault(b, []).append(q)
        orig.append({b: (qs[0] if len(qs) == 1 else shapely.union_all(qs)) for b, qs in per.items()})
    gap = body_gap_mm(profile, n) if nb > 1 else 0.0
    w = CORE_FACTOR * float(profile.min_trace_mm)
    run_of = {}
    for i, (a, b) in enumerate(layer_runs(stack)):
        for k in range(a, b):
            run_of[k] = i
    clipped = set()
    walls: list = []                                   # v1.6 work-package: (layer, ledge width µm) of every wall (gusset)
    wall_zone: dict = {}                               # body → the zone of its wall on the layer above

    def zone_of(b, layers):
        others = [v for lay in layers for o, v in lay.items() if o != b and v is not None and not v.is_empty]
        return shapely.union_all(others).buffer(gap, quad_segs=8) if others else None

    def printed(k, layer, layers):
        """Layer k's supports at their printed width (`_printed_support`), clear of the other bodies; True if any."""
        grew = False
        for b in sorted(layer):
            g = layer[b]
            if g is None or g.is_empty or g is orig[k].get(b):
                continue
            g2 = _printed_support(g, orig[k].get(b, EMPTY), profile)
            if g2 is g:
                continue
            wid = g2.difference(g)
            if nb > 1:
                zone = zone_of(b, layers)
                if zone is not None:
                    wid = wid.difference(zone)
            if ex_at(k) is not None:
                wid = wid.difference(ex_at(k))
            wid = _big(wid, min_area)
            if not wid.is_empty:
                layer[b] = as_section(shapely.union_all([g, wid]))
                grew = True
        return grew

    def store(k, layer) -> None:
        dr = _drops(stack, k)                          # (the design's drop discs, ArcR: the section around a pillar
        #                                                is cut to its designed disc — what the stack / mesh holds)
        u = shapely.union_all(list(layer.values()))
        o_sec = stack.sections[k] if stack.sections[k] is not None else EMPTY
        sec = as_section(shapely.union_all([o_sec, shapely.difference(u, dr) if not dr.is_empty else u]))
        a = _big(sec.difference(o_sec), min_area)
        if not a.is_empty:
            added[k] = a
            secs[k] = sec

    cur = dict(orig[n - 1]) if n else {}
    for k in range(n - 1, 0, -1):
        poll()  # a stop point per unit: the user's stop only
        if k % 8 == 0:
            _check(cancel)
        new = dict(orig[k - 1])
        changed = False
        d = delta_of(k)
        if printed(k, cur, [cur, new] + ([orig[k + 1]] if k + 1 < n else [])):
            store(k, cur)
        for b in sorted(cur):
            g = cur[b]
            if g is None or g.is_empty:
                continue
            if g is orig[k].get(b) and run_of.get(k) == run_of.get(k - 1) and not pillar_centers_at(stack, k):
                continue                               # a prism: the layer below already holds it
            held = orig[k - 1].get(b, EMPTY)
            held_by = _as_printed(g, profile, orig[k].get(b, EMPTY), held, d)   # thin parts as printed
            er = _erode_over(held_by, d) if d > 0 else held_by
            zo: list = []
            # (a wall starts only under a ledge of the design: a sub-trace ledge that `_as_printed` draws one bead
            # wide is held as before — test_v11_core3d's thin_ledge, ×1.48 on 1.5, ours)
            er = _with_gussets(g, er, held, d, profile, walls, k - 1, prev=wall_zone.get(b), zone_out=zo,
                               design=orig[k].get(b))
            wall_zone[b] = zo[0] if zo else None       # v1.6 work-package: a wall under a ledge, on down while a cantilever
            er = _with_cores(held_by, er, held, w)
            add = _big(er.difference(held) if not er.is_empty else EMPTY, min_area)
            # a part too thin to survive the erosion: continue it straight down (nothing floats)
            reach0 = shapely.union_all([held, add]) if not add.is_empty else held
            reach = reach0.buffer(d, quad_segs=QUAD_SEGS) if (d > 0 and not reach0.is_empty) else reach0
            resid = _flaggable(g.difference(reach) if not reach.is_empty else g, float(profile.droplet_mm))
            if not resid.is_empty:
                add = _big(shapely.union_all([add, resid.difference(held)]), min_area)
            if add.is_empty:
                continue
            if nb > 1:                                 # never closer than the gap to any other body — on this layer
                # and on the layers above and below too: bodies join through vertical overlap as well
                others = [v for o, v in new.items() if o != b and v is not None and not v.is_empty]
                others += [v for o, v in cur.items() if o != b and v is not None and not v.is_empty]
                if k >= 2:
                    others += [v for o, v in orig[k - 2].items() if o != b and v is not None and not v.is_empty]
                if others:
                    zone = shapely.union_all(others).buffer(gap, quad_segs=8)
                    cut = add.intersection(zone)
                    if cut.area > min_area:
                        clipped.add(k - 1)
                        add = _big(add.difference(zone), min_area)
                if add.is_empty:
                    continue
            x = ex_at(k - 1)
            if x is not None:                          # v1.1 F1: the see-through openings stay open (pointed)
                cut = add.intersection(x)
                if cut.area > min_area:
                    n_kept.add(k - 1)
                add = _big(add.difference(x), min_area)
                if add.is_empty and nb > 1:
                    continue
                er = er.difference(x) if not er.is_empty else er
            new[b] = _fill_slivers(shapely.union_all([held, add] if nb > 1 else [held, er, add]), d, held)
            if x is not None:
                # the cut leaves the design's own material standing in the tunnel next to the support it cut back:
                # their outlines nearly coincide, and a hairline (nm) between them split a cabin post into separate
                # drop columns that jumped from layer to layer (Benchy, ANGLE) — closed by GROUND_EPS_FRAC × δ
                eps = GROUND_EPS_FRAC * d
                cut_b = as_section(shapely.union_all([held, new[b].difference(x)]))
                if eps > 0 and not cut_b.is_empty:
                    cut_b = as_section(shapely.union_all([cut_b, cut_b.buffer(eps, quad_segs=4).buffer(
                        -eps, quad_segs=4).difference(x.buffer(-eps, quad_segs=4))]))
                # a crumb of support the cut left on its own (under (0.1 × the min trace)²: a sliver beside the
                # tunnel, 0.05 µm² on the truss tower's layer 1) would be widened to a whole bead by the slicer:
                # left out — larger pieces stay (they carry the slope down: dropping them ungrounded 137 layers)
                crumb = (0.1 * float(profile.min_trace_mm)) ** 2
                kept_parts = [q for q in shapely.get_parts(cut_b) if q.geom_type == "Polygon" and (
                    q.area >= crumb or (not held.is_empty and q.intersects(held)))]
                new[b] = as_section(shapely.union_all(kept_parts)) if kept_parts else held
            changed = True
        cur = new
        if changed:
            store(k - 1, new)
    if n and printed(0, cur, [cur] + ([orig[1]] if n > 1 else [])):
        store(0, cur)
    secs, added, n_lost = _ground(stack, secs, added, min_area, delta_of, float(profile.droplet_mm), profile=profile)
    return secs, added, {"clipped": sorted(clipped), "ungrounded_layers": n_lost, "bodies": nb, "gap_mm": gap,
                         "openings_kept_layers": sorted(n_kept), "walls": walls}


def _ground(stack: SectionStack, secs: list, added: list, min_area: float, delta_of,
            noise_droplet_mm: float = 0.03, profile=None) -> tuple[list, list, int]:
    """Bottom-up: the ADDED material of every layer is trimmed to what the finished layer below holds (within δ —
    the slicer's SUPPORT rule; the design's own material is never touched), so a support that was cut back near
    another body, or that could not reach material, never ends in mid-air or overhangs: what cannot stand is left
    out and the overhang above it stays as designed (its SUPPORT flag stays — honest, not a floating cone).
    Only real spots are cut (`_real_spots`), each one locally: the slope is built exactly at δ, so cutting the nm
    slivers of the polygon approximations too would shave the next layer, and the next (a cascade)."""
    n = stack.n_layers
    lost = 0
    noise_area = 0.25 * float(noise_droplet_mm) ** 2
    for k in range(1, n):
        a = added[k]
        if a is None or a.is_empty:
            continue
        below = layer_geometry_of(secs, stack, k - 1, profile)     # v1.6 work-package: the drops below as they print (M1)
        o_sec = stack.sections[k] if stack.sections[k] is not None else EMPTY
        d = delta_of(k)
        past = a.difference(below.buffer(d * (1.0 + 1e-6), quad_segs=QUAD_SEGS)) if not below.is_empty else a
        if past.is_empty or past.area <= min_area:
            continue
        # v1.6 work-package (item 7): judged as the check judges it — by the overhanging edge of the layer (its outline inside
        # the spot) against droplet / 2: a thin support tip with 22 µm of edge that juts 10 µm (the truss tower after G3
        # at 60°, layer 77, ours) is cut back to what the layer below holds, so the support rises at the angle there
        cut_by = _real_spots(past, d, float(noise_droplet_mm), outline=secs[k].boundary) if not below.is_empty else a
        if cut_by.is_empty:
            continue                                   # stands (slivers of the polygon offsets, noise)
        a_ok = _big(a.difference(cut_by), min_area)
        if a.area - (a_ok.area if not a_ok.is_empty else 0.0) >= noise_area:
            lost += 1
        secs[k] = as_section(shapely.union_all([o_sec, a_ok])) if not a_ok.is_empty else o_sec
        added[k] = _big(secs[k].difference(o_sec), min_area)
    return secs, added, lost


def layer_geometry_of(secs: list, stack: SectionStack, k: int, profile=None):
    """Layer k of the NEW sections ∪ the stack's pillar drops there (with ``profile``: each drop's printed disc, M1 —
    what holds the layer above)."""
    s = secs[k] if secs[k] is not None else EMPTY
    d = _drops(stack, k, profile)
    return s if d.is_empty else shapely.union_all([s, d])


def _fill_slivers(g, d: float, design):
    """`g` with every hole narrower than d/4 filled: a union of nearly coincident outlines leaves sub-micron sliver
    holes, and every later erosion would widen them by δ per layer until the support splits off the part (seen on
    the hull fixture).  A design hole that narrow does not exist in print (the slicer fills every hole narrower than
    the min trace), so `design` is not consulted."""
    if g is None or g.is_empty or d <= 0:
        return g
    w = 0.25 * d
    out = []
    changed = False
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon":
            continue
        keep = []
        for r in p.interiors:
            if shapely.Polygon(r).buffer(-w / 2.0).is_empty:
                changed = True
                continue
            keep.append(r)
        out.append(shapely.Polygon(p.exterior, keep) if len(keep) != len(p.interiors) else p)
    if not changed:
        return g
    return as_section(shapely.union_all(out))


def _shell(stack: SectionStack, profile, secs: list, added: list, delta_of, w: float, cancel,
           min_area: float) -> list:
    """Hollow the added skirt: keep a band `w` wide along the new outer surface; the cavity's ceiling closes at the
    critical angle (C(k−1) ⊆ dilate(C(k), δ) ∪ seed(k−1), seed = the thin core of each interior piece).
    Top-down, each cavity is then checked against the finished layer above: wherever that layer does not stand on
    this one (a seed next to the grown cavity makes the void wider than 2δ), the cavity is filled back within δ of
    the spot — the solid support there holds it.  The shell only ever takes material from INSIDE the solid support,
    so its outer surface is the solid one's (trimming the spot instead cascaded up the slope: the hull's stern)."""
    n = stack.n_layers
    out = list(secs)
    cav = EMPTY
    droplet = float(profile.droplet_mm)
    for k in range(n - 1, -1, -1):
        poll()  # a stop point per unit: the user's stop only
        if k % 8 == 0:
            _check(cancel)
        a = added[k]
        if a is None or a.is_empty:
            cav = EMPTY
            continue
        S = secs[k]
        inner = a.intersection(_simp(S.buffer(-w, quad_segs=QUAD_SEGS), delta_of(k)))
        inner = _big(inner, min_area)
        if inner.is_empty:
            cav = EMPTY
            continue
        d = delta_of(k + 1) if k + 1 < n else delta_of(k)
        seeds = []
        for p in shapely.get_parts(inner):
            if p.geom_type != "Polygon" or p.area <= min_area:
                continue
            try:
                r = float(shapely.maximum_inscribed_circle(p, tolerance=max(d / 4.0, 1e-7)).length)
            except Exception:
                continue
            if r > d:
                # the radius is known within d/4: erode by (r + d/4 − d) so the seed is never wider than 2δ
                core = _within(p, d, -(r - 0.75 * d))
                if not core.is_empty:
                    seeds.append(core)
        grow = _within(cav, d, d) if not cav.is_empty else EMPTY
        c = shapely.union_all([grow] + seeds) if (seeds or not grow.is_empty) else EMPTY
        cav = _big(c.intersection(inner), min_area) if not c.is_empty else EMPTY
        if not cav.is_empty and k + 1 < n:
            above = out[k + 1] if out[k + 1] is not None else EMPTY
            if not above.is_empty:
                dr = _drops(stack, k, profile)         # v1.6 work-package: what holds the layer above — printed discs (M1)
                held = as_section(S.difference(cav))
                held = held if dr.is_empty else shapely.union_all([held, dr])
                past = above.difference(held.buffer(d * (1.0 + 1e-6), quad_segs=QUAD_SEGS))
                spots = _real_spots(past, d, droplet) if not past.is_empty else EMPTY
                if not spots.is_empty:
                    cav = _big(cav.difference(spots.buffer(1.05 * d, quad_segs=QUAD_SEGS)), min_area)
        if not cav.is_empty:
            out[k] = as_section(S.difference(cav))
    return out


def _drop_crumbs(stack: SectionStack, secs: list, profile) -> list:
    """v1.6 work-package (fix 2, what prints): every part G1 left on a layer that is smaller than (min trace / 2)² and not the
    design's own material is dropped — a numerical crumb of the shell's cut or the support's union (as
    `skeleton._merge_added`'s crumbs), which the slicer would otherwise widen to one printed line standing on nothing
    (the truss tower after G3 at 300-LFP / 60°: four 1.3 µm² crumbs → a 10.5 µm flat overhang, ours).  A legit support
    piece is at least the min printable core wide (`CORE_FACTOR`), far larger."""
    crumb = (0.5 * float(profile.min_trace_mm)) ** 2
    out = list(secs)
    for k, s in enumerate(secs):
        if s is None or s.is_empty or s is stack.sections[k]:
            continue
        parts = section_parts(s)
        if not any(p.area < crumb for p in parts):
            continue
        d = stack.sections[k] if stack.sections[k] is not None else EMPTY
        keep = [p for p in parts if p.area >= crumb or (not d.is_empty and p.intersection(d).area > 0.5 * p.area)]
        if len(keep) != len(parts):
            out[k] = as_section(shapely.union_all(keep)) if keep else EMPTY
    return out


def no_strut_list(meta: Optional[dict], n: int) -> list:
    """`meta["no_strut"]` as a list of n geometries (or None) — the classifier takes a list by layer or {k: geometry}."""
    ns = (meta or {}).get("no_strut")
    out: list = [None] * int(n)
    if isinstance(ns, dict):
        for k, g in ns.items():
            if 0 <= int(k) < n:
                out[int(k)] = g
    elif isinstance(ns, (list, tuple)):
        for k, g in enumerate(ns[:n]):
            out[k] = g
    return [g if (g is not None and hasattr(g, "is_empty") and not g.is_empty) else None for g in out]


def mark_support(base: SectionStack, new: SectionStack, profile, adds: Optional[list] = None) -> int:
    """v1.6 work-package (item 2, plan §2 change 3 — classify's hook): support material prints as a wall or a fill, never as
    a leaning drop column.  Every part of `new`'s layers that holds added material — `adds[k]` when given, else what
    `new` has that `base` has not — of at least a crumb ((min trace / 2)², as `_drop_crumbs`) is added to
    ``new.meta["no_strut"]`` (a part with its support is one printed section: the post under the bracket's arm and its
    wall print as one wall, not a drop column whose centre walks out along the wall).  Returns the layers marked."""
    n = new.n_layers
    crumb = (0.5 * float(profile.min_trace_mm)) ** 2
    tol = 0.02 * float(profile.line_width_mm)
    cur = no_strut_list(new.meta, n)
    marked = 0
    for k in range(n):
        s = new.sections[k]
        if s is None or s.is_empty:
            continue
        if adds is not None:
            a = adds[k] if k < len(adds) else None
        else:
            o = base.sections[k] if k < base.n_layers else None
            if s is o:
                continue
            a = s if (o is None or o.is_empty) else s.difference(o)
        if a is None or a.is_empty or a.area < crumb:
            continue
        ps = [p for p in section_parts(s) if p.intersects(a) and p.intersection(a).area >= crumb]
        if not ps:
            continue
        g = shapely.simplify(shapely.union_all(ps), tol, preserve_topology=True)
        cur[k] = as_section(shapely.union_all([cur[k], g])) if cur[k] is not None else as_section(g)
        marked += 1
    if marked:
        new.meta["no_strut"] = cur
    return marked


def _final_simplify(stack: SectionStack, secs: list, delta_of) -> list:
    """Every layer G1 changed, simplified by FINAL_SIMPLIFY_FRAC × δ (3 nm): no cluster of nm-spaced vertices reaches
    the slicer.  Layers left as designed are not touched."""
    out = list(secs)
    for k, s in enumerate(secs):
        if s is None or s is stack.sections[k] or s.is_empty:
            continue
        out[k] = _simplified(s, FINAL_SIMPLIFY_FRAC * delta_of(max(k, 1)))
    return out


def reach_mm(added, held) -> Optional[float]:
    """v1.5 (B2): how far the added support reaches out of the part's own section — the largest distance from a
    vertex of `added` to `held` (directed).  v1.4 used the symmetric Hausdorff distance, which also measured from the
    far side of the part to the support: a 30 µm² sliver on a 4 mm plate of coasters read "reaching up to 4034 µm
    out".  None when either is empty."""
    if added is None or added.is_empty or held is None or held.is_empty:
        return None
    pts = shapely.points(shapely.get_coordinates(added))
    return float(np.max(shapely.distance(pts, held))) if len(pts) else None


def footprint_of(stack: SectionStack):
    """v1.5 (B2): the part's own footprint — every layer's section (and its pillar drops) seen from above.  G1's support
    stands under the part above (the layer above eroded by δ), so it lies inside this by construction, up to its
    printed width along an edge (`_printed_support`) and the nm of the final simplification (the coasters at 4 mm ×
    50 µm: 30 µm² of real support, all inside; tests hold it)."""
    gs = [s for s in stack.sections if s is not None and not s.is_empty]
    gs += [g for g in (_drops(stack, k) for k in range(stack.n_layers)) if g is not None and not g.is_empty]
    return shapely.union_all(gs) if gs else EMPTY


def _regions(stack: SectionStack, added: list, held_of) -> list[str]:
    """Plain lines for the "What changed" dropdown: one per run of layers that got material."""
    lines = []
    n = len(added)
    k = 0
    while k < n:
        if added[k] is None or added[k].is_empty:
            k += 1
            continue
        j = k
        while j + 1 < n and added[j + 1] is not None and not added[j + 1].is_empty:
            j += 1
        top = max(range(k, j + 1), key=lambda q: added[q].area)
        a = added[top]
        big = max((p for p in shapely.get_parts(a) if p.geom_type == "Polygon"), key=lambda p: p.area)
        c = big.representative_point()
        try:
            reach = reach_mm(a, held_of(top))
            reach = reach * 1000.0 if reach is not None else None
        except Exception:
            reach = None
        n_parts = sum(1 for p in shapely.get_parts(a) if p.geom_type == "Polygon")
        lines.append(f"Layers {k}–{j}: support material added under the part above"
                     + (f" in {n_parts} places" if n_parts > 1 else "")
                     + f", largest near ({c.x * 1000:.0f}, {c.y * 1000:.0f}) µm"
                     + (f", reaching up to {reach:.0f} µm out" if reach is not None else ""))
        k = j + 1
    return lines


def widen_below(stack: SectionStack, profile: Any, *, intent: str = "preserve", mode: Optional[str] = None,
                max_added_ratio: Optional[float] = None, angle_deg: Optional[float] = None,
                shell_beads: float = SHELL_BEADS, slack: float = SLACK, keep_openings: bool = False, cancel=None,
                **_ignored: Any) -> tuple[SectionStack, OpReport]:
    """G1 (see the module doc).  `mode` "solid" | "shell" (default: "solid" for intent "solid", else "shell");
    `angle_deg` = the slope (default the profile's critical angle; a steeper one adds a margin); ``keep_openings``
    (v1.1 F1 — maintainer: "Never delete a design element"; the optimizer's chains always pass True, both intents): the
    front / side see-through openings of the design (windows, doors, arches) stay open, each as a pointed arch at the
    slope.  Off when G1 is called on its own (v1.0's behaviour, e.g. `skeleton.make_printable`'s G1 pass)."""
    mode = mode or ("solid" if intent == "solid" else "shell")
    if mode not in ("solid", "shell"):
        raise ValueError(f"mode must be 'solid' or 'shell' (got {mode!r})")
    th = float(profile.critical_angle_deg if angle_deg is None else angle_deg)
    min_area = SLIVER_FRAC * (float(profile.droplet_mm) / 2.0) ** 2

    def delta_of(k: int) -> float:
        return step_mm(profile, _dz(stack, k), angle_deg=th, slack=slack)

    v0 = volume_mm3(stack)
    exclude, n_open = None, 0
    if keep_openings and stack.n_layers:
        try:
            from .skeleton import KEEP_OPENING_MIN_W_MT, openings_exclude
            exclude = openings_exclude(stack, profile, step_limit_mm=step_mm(profile, stack.layer_height_mm,
                                                                                 angle_deg=th, slack=0.0),
                                       min_width=KEEP_OPENING_MIN_W_MT * float(profile.min_trace_mm),
                                       core=float(_ignored.get("opening_core", OPENING_CORE)))
            n_open = sum(1 for g in (exclude or []) if g is not None and not g.is_empty)
        except Exception:                              # never fatal: G1 then works as in v1.0 (and says so below)
            import logging
            logging.getLogger(__name__).debug("widen_below: openings_exclude failed", exc_info=True)
            exclude = None
    secs, added, pnotes = _solid_pass(stack, profile, delta_of, cancel, min_area, exclude=exclude)
    secs = _final_simplify(stack, secs, delta_of)
    warnings: list[str] = []
    if pnotes["clipped"]:
        warnings.append(f"the support stays {pnotes['gap_mm'] * 1000:.0f} µm (clearance + margin) away from the other "
                        f"bod{'y' if pnotes['bodies'] == 2 else 'ies'} — cut back on {len(pnotes['clipped'])} layer(s), "
                        "so the bodies are never joined")
    if pnotes["ungrounded_layers"]:
        warnings.append(f"on {pnotes['ungrounded_layers']} layer(s) a support could not stand on the layer below"
                        + (" without coming near another body" if pnotes["bodies"] > 1 else "")
                        + " — left out there (that overhang stays as designed)")
    used = mode
    w = float(shell_beads) * float(profile.line_width_mm)
    out = secs
    if mode == "shell":
        out = _shell(stack, profile, secs, added, delta_of, w, cancel, min_area)
    hollow = any(a is not b for a, b in zip(out, secs))   # v1.6 work-package: a hollow was made (a wall under a slender
    #                                                       ledge has none: its Shell lines would say what is not so)
    out = _drop_crumbs(stack, out, profile)            # v1.6 work-package
    new = derive(stack, sections=out, op="widen_below",
                 params={"mode": mode, "angle_deg": th, "slack": slack, "shell_beads": shell_beads})
    mark_support(stack, new, profile)                  # v1.6 work-package: the support prints as a wall / fill, never a strut
    v1 = volume_mm3(new)
    if max_added_ratio is not None and v0 > 0 and (v1 - v0) / v0 > float(max_added_ratio):
        if mode == "solid":
            sh2 = _shell(stack, profile, secs, added, delta_of, w, cancel, min_area)
            hollow = any(a is not b for a, b in zip(sh2, secs))
            out2 = _drop_crumbs(stack, sh2, profile)
            new2 = derive(stack, sections=out2, op="widen_below",
                          params={"mode": "shell", "angle_deg": th, "slack": slack, "shell_beads": shell_beads,
                                  "fallback_from": "solid"})
            v2 = volume_mm3(new2)
            mark_support(stack, new2, profile)         # v1.6 work-package
            warnings.append(f"the solid support would add {(v1 - v0) / v0:.0%} of the design's volume (cap "
                            f"{float(max_added_ratio):.0%}) — built as a shell instead")
            new, v1, used = new2, v2, "shell"
        if (v1 - v0) / v0 > float(max_added_ratio):
            warnings.append(f"the support adds {(v1 - v0) / v0:.0%} of the design's volume, more than the "
                            f"{float(max_added_ratio):.0%} cap")
    n_lay = sum(1 for a in added if a is not None and not a.is_empty)
    # v1.6 work-package (coordinator 2026-11-11: name it for what it is): the support is "a wall" when walls carry most of its
    # layers and no hollow was made
    n_wall = len({k for k, _ in pnotes.get("walls") or ()})
    built = "wall" if (n_lay and n_wall >= 0.5 * n_lay and not hollow) else used
    delta_um = step_mm(profile, stack.layer_height_mm, angle_deg=th, slack=slack) * 1000.0

    def held_of(k: int):                               # v1.6 work-package: the part as it prints (its drops' printed discs)
        return shapely.union_all([stack.sections[k] if stack.sections[k] is not None else EMPTY,
                                  _drops(stack, k, profile)])

    details = _regions(stack, added, held_of)
    if pnotes.get("walls"):                            # v1.6 work-package (user/process Q4): the walls under slender ledges
        wl = sorted({k for k, _ in pnotes["walls"]})
        wmx = max(wd for _, wd in pnotes["walls"])
        details.append(f"Walls: under a slender ledge (up to {wmx:.0f} µm across) the support is a wall as wide as the "
                       f"ledge, rising at {th:g}° from the part (layers {wl[0]}–{wl[-1]}), not a slope that also closes "
                       "in from its sides"
                       + ("; it stands on the substrate — the part is too short for the wall to rise from it at "
                          f"{th:g}°" if wl[0] == 0 else ""))
    if pnotes.get("openings_kept_layers"):
        kl = pnotes["openings_kept_layers"]
        # v1.6.0 (blind QA Q2-10): the layers named are where the support was held back, not the opening's height
        details.append(f"Openings kept: the support stays out of the design's front / side see-through openings "
                       f"(windows, doors, arches) — held back where it would have reached into one, "
                       + (f"on layer {kl[0]}" if len(kl) == 1 else f"on {len(kl)} layers, {kl[0]}–{kl[-1]}")
                       + f"; each opening closes at the top as a pointed arch at {th:g}°")
    if used == "shell" and n_lay and hollow:
        details.append(f"Shell: a band {w * 1000:.0f} µm wide ({shell_beads:g} printed lines) along the new surface; the "
                       "inside is left open under a ceiling that closes at the critical angle")
        details.append("Near its pointed top the hollow is narrower than the clearance, so its two walls print merged "
                       "there (one shape: their CLEARANCE lines are information, touching by design; a flat ceiling instead "
                       "would fail)")
    details.append(f"Slope {th:g}° from the substrate ({delta_um:.2f} µm per {stack.layer_height_mm * 1000:g} µm layer, "
                   f"{slack:.0%} inside the limit) [ASSUMED critical angle of the preset]")
    if n_lay == 0:
        summary = "Nothing to add: every layer already sits on the one below"
    else:
        pct = (v1 - v0) / v0 if v0 > 0 else 0.0
        summary = ((f"Added a wall under the overhang, rising at {th:g}° from the part, on " if built == "wall" else
                    f"Added a {th:g}° {'solid' if used == 'solid' else 'hollow'} support under the overhangs on ")
                   + f"{n_lay} layers (+{(v1 - v0):.4g} mm³, " + ("+<1%)" if 0 < pct < 0.005 else f"+{pct:.0%})")
                   if v0 > 0 else
                   f"Added a {th:g}° support on {n_lay} layers")
    from .metrics import bodies
    b0, b1 = bodies(stack), bodies(new)
    if b1 < b0:                                        # never by construction; said loudly if it ever happens
        warnings.append(f"the support joins {b0} bodies into {b1}")
    rep = OpReport(op="widen_below",
                   params={"mode": used, "requested_mode": mode, "angle_deg": th, "delta_um": round(delta_um, 4),
                           "slack": slack, "shell_beads": shell_beads, "max_added_ratio": max_added_ratio,
                           "keep_openings": bool(keep_openings), "opening_layers": int(n_open),
                           "added_ratio": round((v1 - v0) / v0, 6) if v0 > 0 else None, "built": built,
                           "body_gap_um": round(pnotes["gap_mm"] * 1000.0, 2) if pnotes["bodies"] > 1 else None},
                   summary=summary, details=details, added_mm3=max(0.0, v1 - v0), removed_mm3=0.0,
                   elements_before={"bodies": b0}, elements_after={"bodies": b1}, warnings=warnings)
    new.meta.setdefault("ops_summary", [])
    new.meta["ops_summary"] = list(new.meta["ops_summary"]) + [summary]
    return new, rep


def trim_unsupported(stack: SectionStack, profile: Any, *, intent: str = "preserve", allow_removal: bool = False,
                     angle_deg: Optional[float] = None, slack: float = 0.0, cancel=None,
                     **_ignored: Any) -> tuple[SectionStack, OpReport]:
    """G2 (see the module doc): bottom-up S′(k) = S(k) ∩ dilate(S′(k−1) ∪ drops(k−1), δ).  Raises
    `RemovalNotAllowed` unless ``allow_removal=True``."""
    if not allow_removal:
        raise RemovalNotAllowed("trim_unsupported removes material that cannot be built; process rule: "
                                "\"Removing details should NOT be done\" — pass allow_removal=True to allow it")
    th = float(profile.critical_angle_deg if angle_deg is None else angle_deg)
    n = stack.n_layers
    secs = list(stack.sections)
    removed_layers = []
    for k in range(1, n):
        poll()  # a stop point per unit: the user's stop only
        if k % 8 == 0:
            _check(cancel)
        cur = secs[k]
        if cur is None or cur.is_empty:
            continue
        d = step_mm(profile, _dz(stack, k), angle_deg=th, slack=slack)
        below = shapely.union_all([secs[k - 1] if secs[k - 1] is not None else EMPTY,
                                   _drops(stack, k - 1, profile)])     # v1.6 work-package: what prints below holds it (M1)
        if below.is_empty:
            new = EMPTY
        else:
            new = as_section(cur.intersection(below.buffer(d, quad_segs=QUAD_SEGS)))
        if cur.area - new.area > 1e-15:
            removed_layers.append(k)
            secs[k] = new
    out = derive(stack, sections=secs, op="trim_unsupported", params={"angle_deg": th, "allow_removal": True})
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    lost = max(0.0, v0 - v1)
    rng = f"layers {removed_layers[0]}–{removed_layers[-1]}" if removed_layers else "no layer"
    from .metrics import bodies
    rep = OpReport(op="trim_unsupported", params={"angle_deg": th, "allow_removal": True},
                   summary=(f"Cut away what cannot be built at {th:g}° on {len(removed_layers)} layers "
                            f"(−{lost:.4g} mm³, −{lost / v0:.0%})" if (removed_layers and v0 > 0) else
                            "Nothing to cut: every layer already sits on the one below"),
                   details=[f"Material removed on {rng} (you allowed removing material)"],
                   added_mm3=0.0, removed_mm3=lost, elements_before={"bodies": bodies(stack)},
                   elements_after={"bodies": bodies(out)},
                   warnings=(["removes design material (allowed by the user)"] if removed_layers else []))
    return out, rep


register("widen_below", widen_below)
register("trim_unsupported", trim_unsupported)

__all__ = ["RemovalNotAllowed", "step_mm", "trim_unsupported", "widen_below"]
