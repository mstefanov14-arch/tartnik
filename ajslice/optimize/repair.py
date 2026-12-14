"""
ajslice.optimize.repair — the 0-FAIL guarantee: local repair of what still fails in a candidate's own slice (v1.1,
; docs/PLAN_v1.1.md §2 A3).

No optimized geometry may FAIL.  Warnings are fine as usual, but the optimizer resolves failed layers: where it is
too steep to stack something, it adds struts or changes the geometry.  On Benchy: the chimney, whose 2D circle is
larger than the chimney below it — a 90° overhang.

`repair(stack, profile, result, *, intent, max_rounds=4, cancel=None) -> (stack, [OpReport])` takes a candidate and its
OWN slice (`pipeline.slice_sections(stack, profile)` with the ACTIVE profile — the one-profile rule) and changes the
DESIGN where the slicer reports a FAIL layer — never the check (the slicer's classify rules are, verified on
prints).  Everything is measured on the slicer's own view of each layer (`SliceLayer.polygons`: the contours after the
min-trace filter, sub-trace holes printed over, thin contours widened), so a repair is judged exactly as the check
judges it.  Per FAIL, by its flag code:

* SUPPORT — a part of layer k farther than δ = dz / tan θc from layer k−1 (a flat jut such as Benchy's chimney cap, an
  angled step below θc, a ceiling over a hole).  Going down from the jut, layer j gains the layer above eroded by δ
  (θ = the ACTIVE critical angle, 2 % inside the limit as G1; a later round tries steeper), inside the jut's own
  footprint: a cone / chamfer at ≥ θc down to the material below.  What the erosion cannot reach (a part thinner than
  2δ: a thin rim) continues straight down as a column (vertical is always printable), widened to one trace — a ring of
  vertical struts from the stack below to the jut's rim.  A hole of layer j that the layer above roofs over with a
  bridge is filled down to its floor.  1.8 (E6; the slicer's rule since F1, `slicer.support._closings`): a hole
  whose roof is only the last gap of the layer above (narrower than the min trace: printed over, closed by the trace
  itself) and material within the step is a closing, not a ceiling — it is left open; so are the last gaps in the
  repair's own spot search (`local_spots`).  (Until 1.8 every such hole was filled: the check called the printed-over
  gap of a pointed vault a 15.3 µm jut at 300 / 40°, 16.1 µm at 300-LFP / 55°, ours.)  v1.1 fix round 3 (E1): a SPACE the
  design keeps (a room an opening looks into) is not this repair's: `openings.redesign` holds its ceiling on a column
  with corbelled capitals before every chain (the closing gap is then a ring around an island, which prints), and
  its open part is in the keep-out below.
* ANGLE / STEP — a drop column (a compact section printed as one drop at its centroid) whose centre moves farther than
  δ per layer: re-angled within the step limit — each drop's section, from the first failing step up the column, is
  widened toward the drop below (over it, within the step: `skeleton.steady_compact`'s rule, on that column only) until
  its centre is within the limit.  A section that grows past the pillar size becomes a wall, and its steps are then
  SUPPORT's (the next round).
* DROPPED — a layer with nothing as wide as the min trace: its parts are drawn one trace wide.

Every round slices the stack again (`pipeline.slice_sections`) and repairs what is left, up to `max_rounds`.

v1.6 (2026-11-10: "a printed wall, or angled strut"): under a slender ledge the support is one wall as
wide as the ledge rising at the angle from the nearest material (`envelope._with_gussets`); a cone or a filled hole says
"filled: no wall or strut holds this".  What the repair adds prints as a wall / fill, never as a drop column
(``meta["no_strut"]``).  A ledge WARN (D5) is repaired like a FAIL.  A round that adds more than REPAIR_ROUND_MAX_SHARE
of the design is set aside and tried on the highest failing layer only; when nothing lighter reaches 0 FAIL, the
set-aside rounds stand and the line names their share (never less than 1.5 repaired).

Rules (docs/PLAN_v1.1.md §1):
* never delete material (repairs only add — unless the user allowed removal, they never remove);
* never close a joint gap or an opening the candidate keeps: added material stays out of the keep-out of every layer —
  the other bodies ⊕ the joint gap (on the layer and the layers next to it), the joint open space G5 records in
  ``stack.meta["keep_open"]`` (one geometry per layer, optional), the see-through openings of the candidate's
  front / side views (`skeleton.openings_exclude`, already cut to pointed arches that supports can stand around), and
  (v1.1 fix round 3, E1) the open part of every design element the redesign keeps — a widened hole or bore, a
  supported room — in ``stack.meta["keep_open_elements"]`` (one geometry per layer, optional);
* say what was added, in plain words (the OpReport's summary and details).

Units mm (contracts); µm in text.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon

from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, section_parts, volume_mm3
from ..model import printed_arc_radius_mm                     # v1.6 M1: the one drop model
from ..assumptions import Assumption, register as _register_assumption   # v1.6
from ..progress import poll

log = logging.getLogger(__name__)

#: repair rounds per candidate (brief: max_rounds=4)
MAX_ROUNDS = 4
#: the cone's δ is taken this share inside the limit (as G1's `envelope.SLACK`, ours [ASSUMED])
SLACK = 0.02
#: a round that leaves a SUPPORT / ANGLE FAIL tries this much steeper in the next one (ours): θc, θc + 5°, …
STEEPER_DEG = 5.0
#: a vertical continuation (the straight-down strut under a rim too thin for the slope) is at least this many min
#: traces wide (as G1's `envelope.CORE_FACTOR`, ours)
CORE_FACTOR = 1.05
#: added pieces are opened by this share of δ: thinner slivers are the polygon approximations of nearly coincident
#: outlines, not material (as G1's `GROUND_EPS_FRAC`, ours)
EPS_FRAC = 0.01
#: a hole of layer j is "roofed" when at most this share of it is open in the layer above (ours)
ROOF_OPEN_SHARE = 0.02
#: the column re-angle works this share inside the step limit (as `skeleton.WIDEN_FRACTION`, ours)
REANGLE_FRACTION = 0.97
#: buffer resolution: 8 segments per quarter circle — the arcs of an offset by δ sit within 0.5 % of δ of the true
#: offset (inside the 2 % slack; the slicer's check uses 16)
QUAD = 8
#: passes of the in-round outline check on the layers a re-angle widened (ours)
LOCAL_PASSES = 3
#: every addition overlaps what it touches by this much (10 nm, ours): the erosion's floating point otherwise leaves
#: pieces a hair (< 1 pm) away from the design, separate parts that the slicer widens and merges into a bulge
SEAM_MM = 1e-5
#: the struts carried down a support walk drop vertices that lie within this of the straight line through their
#: neighbours (1 fm: a million times under the 1 nm grid this file snaps to on a GEOS error; the points the walk adds
#: lie within 6e-17 mm of their edge, ours) — a numerical step, not a print value [ASSUMED]
COLLINEAR_MM = 1e-12
#: ... and do so only when the struts hold more than this many times the coordinates of their shape — a vertex flood;
#: below it the walk is unchanged (as `lowpoly.FLOOD_FACTOR`) [ASSUMED] (ours: the tilted bore's struts reach it
#: about 25 layers into the flood, at under 4,000 coordinates)
CURTAIN_FLOOD_FACTOR = 64.0
#: v1.1 F1: the repair keeps out of this middle share of every front / side opening (1 = all of it).  Below 1 a post
#: beside a window could be re-angled into the window's edge (narrower, never closed) — 0.5 was tried on Benchy at
#: 300 / 40° and made the repair oscillate (FAIL layers 9 → 6 → 23 → 18 → 2, ours), so the whole opening stays out
OPENING_CORE = 1.0
#: v1.1 F1: when a drop column can only lean into a kept opening, the opening's edge may give way by this many line
#: widths there (tried in order; the opening stays open — ours [ASSUMED]).  Benchy at 300 / 40° repairs to 0 FAIL with
#: these; at 300-LFP / 55° one ANGLE layer is left, and a 0.5-line give reaches 0 FAIL only by closing the side
#: window (22 % open in the design, 6 % in print, ours) — so it is not used
OPENING_GIVE = (0.15, 0.3)
#: v1.6 (the bracket's first repair round added +87 % of its design, ours): a round that adds
#: more than this share of the design's volume (the stack the repair started from) is set aside and the next strategy
#: tried — the same round on the highest failing layer only.  Tentative (2026-11-11: nothing in 1.6
#: may lose a 1.5 capability): when no lighter repair reaches 0 FAIL, the set-aside rounds stand and say so [ASSUMED]
REPAIR_ROUND_MAX_SHARE = 0.25
#: the strategies a round is tried with, in order (`_round`)
ROUND_STRATEGIES = ("all", "top")
#: FAIL codes this module repairs (the slicer's FAIL codes on a redesigned stack: SUPPORT, ANGLE, STEP, DROPPED; the
#: mesh-only OVERHANG / OPEN_MESH never occur on a candidate's own slice)
REPAIRABLE = ("SUPPORT", "ANGLE", "STEP", "DROPPED")

#: 1.9 (D1e): the rounds that may close a gap inside one body run only when the repair leaves at most this many failing
#: layers — a last spot the keep-out stops (the Voronoi cat at 500 µm: one layer), not a design that fails broadly
#: (ours [ASSUMED])
INSIDE_BODY_MAX_FAIL = 2

_register_assumption(Assumption(
    "INSIDE_BODY_MAX_FAIL", __name__, lambda: INSIDE_BODY_MAX_FAIL, "layers",
    "a repair that still leaves at most this many failing layers may go on with a support that closes a gap inside "
    "one body (never between two bodies), when the run has no printable design yet (1.9)", "ours [ASSUMED]", ""))

_register_assumption(Assumption(
    "REPAIR_ROUND_MAX_SHARE", __name__, lambda: REPAIR_ROUND_MAX_SHARE, "× the design's volume",
    "the most one repair round may add before a smaller repair is tried first (the support under one failing layer "
    "only); when nothing smaller holds the design, the larger round is kept and the design's line says so",
    "ours, 2026-11-11 (the bracket's repair grew it ×2.0 → ×8.55) [ASSUMED]", ""))


# --------------------------------------------------------------------------- #
# what fails
# --------------------------------------------------------------------------- #
@dataclass
class Fail:
    """One FAIL the slicer reports on a candidate's slice."""
    k: int
    code: str
    polygon: Any = None              # SUPPORT: the spot (the part of layer k past the allowed step)
    kind: str = ""                   # SUPPORT: "flat" | "angled" | "floating"
    xy: Optional[tuple] = None       # mm
    feature_id: Optional[str] = None
    reach_um: Optional[float] = None
    ceiling: Optional[str] = None    # 1.8 (F3): SUPPORT — "open" (a ceiling over open space, RULES B-6) | "sealed" (a
                                     # sealed hollow's ceiling) | None; the check's fact, never read from words


def fail_layers(result) -> list[int]:
    """The FAIL layers of a slice, as its layer status counts them."""
    try:
        ranks = result._layer_ranks()[0]
    except Exception:                                  # a stand-in result
        from ..model import Severity
        return sorted({int(f.k) for f in result.plan.flags if f.k is not None and f.severity == Severity.FAIL})
    return [k for k, r in enumerate(ranks) if int(r) >= 3]


def ledge_layers(result) -> list[int]:
    """v1.6 (D5): the layers with a ledge WARN — a one-layer jut past one allowed step whose triangle is
    within the angle (`slicer.support`'s kind "jut").  The repair holds them like a FAIL: an optimized design carries no
    ledge warning."""
    sup = getattr(result, "support", None)
    if sup is None:
        return []
    return sorted(int(k) for k, rec in sup.layers.items() if "jut" in (rec.spot_kind or []))


def fails_of(result, ledges: bool = False) -> list[Fail]:
    """Every FAIL of the slice's FAIL layers: the SUPPORT spots (with their regions) and the ANGLE / STEP / DROPPED
    flags (with their feature), in layer order.  v1.6: with ``ledges`` also every ledge WARN spot (kind
    "jut", `ledge_layers`) — repaired like a FAIL one."""
    from ..model import Severity
    ks = set(fail_layers(result))
    out: list[Fail] = []
    sup = getattr(result, "support", None)
    for k in sorted(ks | (set(ledge_layers(result)) if ledges else set())):
        rec = sup.layers.get(k) if sup is not None else None
        if rec is None:
            continue
        for s, kind, sev in zip(rec.spots, rec.spot_kind, rec.spot_severity):
            if (sev == "fail" or (ledges and kind == "jut")) and s.polygon is not None:
                out.append(Fail(k, "SUPPORT", s.polygon, kind, tuple(s.xy_mm), None,
                                float(s.protrusion_um) if math.isfinite(s.protrusion_um) else None,
                                getattr(s, "ajslice_ceiling", None)))
    for f in result.plan.flags:
        if f.severity != Severity.FAIL or f.k is None or int(f.k) not in ks or f.code == "SUPPORT":
            continue
        out.append(Fail(int(f.k), f.code, None, "", tuple(f.xy_mm) if f.xy_mm else None, f.feature_id))
    out.sort(key=lambda f: (f.k, f.code))
    return out


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _u(gs) -> Any:
    """The union of `gs` as a valid section; GEOS's TopologyException on nearly coincident outlines (the truss tower at
    40°: "unable to assign free hole to a shell") is retried on made-valid parts, then on a 1 nm grid."""
    gs = [g for g in gs if g is not None and not g.is_empty]
    if not gs:
        return EMPTY
    if len(gs) == 1:
        return as_section(gs[0])
    try:
        return as_section(shapely.union_all(gs))
    except shapely.errors.GEOSException:
        pass
    try:
        return as_section(shapely.union_all([shapely.make_valid(g) for g in gs]))
    except shapely.errors.GEOSException:
        return as_section(shapely.union_all([shapely.set_precision(shapely.make_valid(g), 1e-6) for g in gs],
                                            grid_size=1e-6))


def _diff(a, b):
    if a is None or a.is_empty:
        return EMPTY
    if b is None or b.is_empty:
        return a
    return as_section(a.difference(b))


def _clip(g, bounds, pad: float):
    if g is None or g.is_empty:
        return EMPTY
    x0, y0, x1, y1 = bounds
    try:
        return as_section(shapely.clip_by_rect(g, x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    except Exception:
        return as_section(g.intersection(shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)))


def _real(g, eps: float):
    """`g` without slivers thinner than 2 eps (opened by eps, then the original kept where the opening reaches)."""
    if g is None or g.is_empty:
        return EMPTY
    core = g.buffer(-eps, quad_segs=4)
    if core.is_empty:
        return EMPTY
    return as_section(g.intersection(core.buffer(2.0 * eps, quad_segs=4)))


def _not_noise(g, droplet_mm: float, outline=None):
    """The parts of an unheld residue the SUPPORT check would flag — its noise rule: an overhanging edge (the layer's
    `outline` inside the part) shorter than droplet/2 AND an area under (droplet/2)² is a facet sliver.  The convex
    corners of an eroded outline reach √2·δ, a few µm², and are ignored by the check, so they get no strut."""
    if g is None or g.is_empty:
        return EMPTY
    d = float(droplet_mm)
    keep = []
    for q in section_parts(g):
        if q.area >= 0.25 * d * d:
            keep.append(q)
            continue
        el = (float(outline.intersection(q.buffer(1e-9, quad_segs=4)).length) if outline is not None
              else 0.5 * float(q.length))
        if el >= 0.5 * d:
            keep.append(q)
    return _u(keep)


def _thin(q, mt: float) -> bool:
    """`slicer.slice`'s width test (MRR short side < t, or an erosion by t/2 leaves nothing) — with a quick reject
    first: a polygon narrower than t everywhere has area ≤ t × perimeter / 2."""
    from ..slicer.slice import is_thinner_than, polygon_min_width
    if q is None or q.is_empty:
        return True
    if polygon_min_width(q) < mt:
        return True
    if float(q.area) > 0.5 * mt * float(q.exterior.length if q.geom_type == "Polygon" else q.length):
        return False
    return is_thinner_than(q, mt)


def _subtrace(h, mt: float) -> bool:
    """The slicer prints over a hole this narrow (`slicer.slice.close_subtrace_holes`: same width test)."""
    return _thin(h, mt)


def solid_view(g, mt: float, near=None, filled: Optional[list] = None):
    """A layer as the slicer prints it: holes narrower than the min trace filled (with `near`: only the holes that
    meet it are looked at — the others are known to print).  1.8 (E6): the holes it fills are appended to `filled`
    (the last gaps of `slicer.slice.close_subtrace_holes`, which the SUPPORT check takes out of its spots)."""
    if g is None or g.is_empty:
        return EMPTY
    out, changed = [], False
    for p in section_parts(g):
        if near is not None and not p.intersects(near):
            out.append(p)
            continue
        keep = []
        for r in p.interiors:
            if (near is not None and not Polygon(r).intersects(near)) or not _subtrace(Polygon(r), mt):
                keep.append(r)
            elif filled is not None:
                filled.append(Polygon(r))
        if len(keep) != len(p.interiors):
            changed = True
            out.append(Polygon(p.exterior, keep))
        else:
            out.append(p)
    return _u(out) if changed else g


def _outer(g):
    """`g` with every hole filled (its outer outlines)."""
    if g is None or g.is_empty:
        return EMPTY
    return _u([Polygon(p.exterior) for p in section_parts(g)])


def _box(g, pad: float):
    """The bounding box of `g` grown by `pad` (a cheap "near" region)."""
    x0, y0, x1, y1 = g.bounds
    return shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def _width(p) -> float:
    try:
        return 2.0 * float(shapely.maximum_inscribed_circle(p, tolerance=max(1e-7, math.sqrt(p.area) * 1e-2)).length)
    except Exception:
        return 2.0 * float(p.area) / max(float(p.length), 1e-12)


def _at_least(g, w: float):
    """Every part of `g` narrower than w drawn w wide (buffered on its own outline)."""
    if g is None or g.is_empty:
        return EMPTY
    out = []
    for p in section_parts(g):
        pw = _width(p)
        out.append(p.buffer((w - pw) / 2.0, quad_segs=8) if pw < w else p)
    return _u(out)


def _at_least_under(g, w: float, room, mt: float | None = None):
    """`_at_least`, the widening kept under `room` (the layer the strut holds): a part of `g` narrower than w is grown by
    the whole shortfall and cut back to `room`, so it widens on the side where `room` is (inward from a rim) and never
    out past it.  A part whose own room is too narrow for that — it is still thinner than the min trace `mt` after the
    cut — is drawn w wide on its own outline, as `_at_least` (1.7.0's rule): left thin, the slicer widens it past the
    part anyway and the layer keeps failing (a gate run of 2026-11-23: `SYNTH_v170_tilted_bore` lost its design in 5
    of 9 runs of the link matrix, "still fails on 1 layer after 4 repair rounds").  No `room`: `_at_least`."""
    if g is None or g.is_empty:
        return EMPTY
    if room is None or room.is_empty:
        return _at_least(g, w)
    out = []
    for p in section_parts(g):
        pw = _width(p)
        if pw < w:
            q = _u([p, p.buffer(w - pw, quad_segs=8).intersection(room)])
            if mt is not None and any(_thin(x, mt) for x in section_parts(q)):
                q = p.buffer((w - pw) / 2.0, quad_segs=8)
            out.append(q)
        else:
            out.append(p)
    return _u(out)


# --------------------------------------------------------------------------- #
# keep-out: what a repair may never fill
# --------------------------------------------------------------------------- #
class KeepOut:
    """Per layer, where added material may not go: the other bodies ⊕ the joint gap (this layer and the next ones),
    ``stack.meta["keep_open"]`` (G5's open space, when recorded), the see-through openings (`openings_exclude`) and
    the kept design elements' open part (``stack.meta["keep_open_elements"]``, v1.1 fix round 3)."""

    def __init__(self, stack: SectionStack, profile, *, openings: bool = True, inside_body: bool = False) -> None:
        """``inside_body`` (1.9, D1e): the keep-out of a repair that may close a gap inside one body — the other
        bodies ⊕ the joint gap and G5's open space only; the see-through openings and the kept elements' open part
        are left out (a support there closes them: the design then names the element it loses)."""
        from .envelope import label_bodies
        self.n = stack.n_layers
        self.inside_body = bool(inside_body)
        if inside_body:
            openings = False
        self.extra: list = [None] * self.n
        ko = (stack.meta or {}).get("keep_open")
        if isinstance(ko, (list, tuple)) and len(ko) == self.n:
            self.extra = [as_section(g) if g is not None and hasattr(g, "is_empty") else None for g in ko]
        # v1.1 fix round 3 (E1): the open part of the design elements the redesign keeps (`openings.redesign`)
        self.elements: list = [None] * self.n
        ke = (stack.meta or {}).get("keep_open_elements")
        if isinstance(ke, (list, tuple)) and len(ke) == self.n and not inside_body:
            self.elements = [as_section(g) if g is not None and hasattr(g, "is_empty") and not g.is_empty else None
                             for g in ke]
        self.openings: list = [None] * self.n
        self.n_openings = 0
        if openings:
            try:
                from .skeleton import KEEP_OPENING_MIN_W_MT, openings_exclude
                ex = openings_exclude(stack, profile, min_width=KEEP_OPENING_MIN_W_MT * float(profile.min_trace_mm),
                                      core=OPENING_CORE)
                if ex is not None:
                    self.openings = [g if g is not None and not g.is_empty else None for g in ex]
                    self.n_openings = sum(1 for g in self.openings if g is not None)
            except Exception:                          # J's module not in this build / a geometry it cannot read
                log.debug("repair: openings_exclude failed", exc_info=True)
        self.parts, self.ids, self.nb = label_bodies(stack) if self.n else ([], [], 0)
        self.gap = 0.0
        if self.nb > 1:
            try:
                from .joints import joint_gap_mm
                self.gap = float(joint_gap_mm(profile, "ceramic", n_layers=self.n)[0])
            except Exception:
                self.gap = float(profile.clearance_at_mm(max(1, self.n))) + 0.5 * float(profile.line_width_mm)
        self._zone: dict = {}

    def body_at(self, k: int, region) -> Optional[int]:
        """The body of layer k's design part that overlaps `region` most (None: one body, or nothing there)."""
        if self.nb < 2 or not 0 <= k < self.n:
            return None
        best, area = None, 0.0
        c = region.centroid
        for p, b in zip(self.parts[k], self.ids[k]):
            a = p.intersection(region).area if p.intersects(region) else 0.0
            if a > area:
                best, area = b, a
        if best is None:                               # the region is outside every part (a ceiling's spot under
            dmin = math.inf                            # a roof is inside the part; a jut is in it) — nearest part
            for p, b in zip(self.parts[k], self.ids[k]):
                d = p.distance(c)
                if d < dmin:
                    best, dmin = b, d
        return best

    def at(self, j: int, body: Optional[int]):
        """The keep-out of layer j for material added to `body`."""
        key = (j, body)
        if key in self._zone:
            return self._zone[key]
        gs = [g for g in (self.extra[j] if 0 <= j < self.n else None,
                          self.openings[j] if 0 <= j < self.n else None,
                          self.elements[j] if 0 <= j < self.n else None) if g is not None and not g.is_empty]
        if body is not None and self.gap > 0:
            others = [p for kk in (j - 1, j, j + 1) if 0 <= kk < self.n
                      for p, b in zip(self.parts[kk], self.ids[kk]) if b != body]
            if others:
                gs.append(shapely.union_all(others).buffer(self.gap, quad_segs=8))
        z = _u(gs)
        self._zone[key] = z
        return z


# --------------------------------------------------------------------------- #
# the repairs
# --------------------------------------------------------------------------- #
@dataclass
class _Work:
    """The layers as the slicer sees them (`views`), what the repair added per layer (`adds`) and what it did."""
    views: list
    adds: list
    profile: Any
    mt: float
    w_core: float
    keep: KeepOut
    droplet: float = 0.03
    touched: set = field(default_factory=set)
    did: dict = field(default_factory=lambda: {"support": [], "holes": [], "columns": [], "thickened": [],
                                               "struts": [], "blocked": [], "unhandled": []})

    design: list = field(default_factory=list)
    views0: list = field(default_factory=list)
    #: v1.3 (2026-11-07): layer k → the printed discs of the slice's drop columns on it (stroke / 2 + ArcR − droplet / 2, as
    #: `slicer.support` counts them), for `_support`
    drops: dict = field(default_factory=dict)
    #: v1.6: layer k → what `_support` added there (its walls, cones and filled holes): the parts holding
    #: it print as a wall / fill, never as a drop column (`envelope.mark_support` → ``meta["no_strut"]``)
    support: dict = field(default_factory=dict)
    #: 1.8 (E6): layer k → the last gaps of the slicer's view of layer k (the gaps narrower than one trace it
    #: prints over: `SliceLayer.filled_holes` of the slice, then the holes `solid_view` fills after an addition) — the
    #: SUPPORT check takes them out of its spots (`slicer.support._closings`), and so does this repair
    gaps: list = field(default_factory=list)

    def view(self, j: int):
        return self.views[j]

    def add(self, j: int, g) -> None:
        """Add `g` to layer j — and, next to it, what the slicer already prints there but the design does not draw (a
        thin contour it widened and merged into a one-trace footprint, a hole it prints over): the addition is made
        against the slicer's view, so without this it would hang a hair away from the design's real outline, and the
        next slice would widen and merge it again into a bulge that overhangs (Benchy's cabin at 55°)."""
        if g is None or g.is_empty:
            return
        extra = EMPTY
        if self.design and 0 <= j < len(self.design) and self.views0:
            v0 = self.views0[j]
            if v0 is not None and not v0.is_empty:
                near = _box(g, self.w_core)
                dj = self.design[j] if self.design[j] is not None else EMPTY
                # (only outside the design's outlines: its own holes stay as drawn, even those it prints over)
                extra = _diff(_clip(v0, near.bounds, 0.0).intersection(near), _u([_outer(dj), self.adds[j], g]))
        self.adds[j] = _u([self.adds[j], g, extra])
        got: list = []
        self.views[j] = solid_view(_u([self.views[j], g]), self.mt, near=_box(g, self.mt), filled=got)
        if self.gaps and 0 <= j < len(self.gaps):      # 1.8 (E6): material added over a last gap is material, not a
            gp = self.gaps[j]                          # gap; a hole the addition narrows under one trace is a new one
            if gp is not None and not gp.is_empty:
                gp = _diff(gp, _u([g, extra]))
            self.gaps[j] = _u([gp, _u(got)]) if got else gp


def _no_thin(below, add, mt: float, w_core: float, ko, eps: float, room=None):
    """`add` with every part of (below ∪ add) that it touches and that is thinner than the min trace drawn `w_core`
    wide (outside the keep-out) — with `room` given, widened only inside it (`_at_least_under`)."""
    new = _u([below, add])
    grow = []
    for q in section_parts(new):
        if not q.intersects(add) or q.intersection(add).area <= eps * eps:
            continue
        if _thin(q, mt):
            g = _at_least(q, w_core) if room is None else _at_least_under(q, w_core, room, mt)
            grow.append(g)
    if not grow:
        return add
    extra = _diff(_u(grow), new)
    if ko is not None and not ko.is_empty:
        extra = _diff(extra, ko)
    return _u([add, _real(extra, eps)])


def _pockets(new, add, width: float, mt: float, already: list) -> list:
    """The holes of `new` that touch `add` and are narrower than `width` (a pocket the addition made against the
    part), minus those in `already`."""
    out = []
    if add is None or add.is_empty:
        return out
    near = _box(add, 0.5 * mt)
    for p in section_parts(new):
        if not p.interiors or not p.intersects(near):
            continue
        for r in p.interiors:
            h = Polygon(r)
            if not h.intersects(near) or h.distance(add) > 0.5 * mt or _subtrace(h, mt) \
                    or any(h.equals(a) for a in already):
                continue
            if _width(h) < width:
                out.append(h)
    return out


def _roofed_holes(new, above_solid, zone, mt: float, above_gaps=None, d: float = 0.0) -> list:
    """The visible holes of `new` near `zone` that the layer above roofs over (at most ROOF_OPEN_SHARE of each open in
    `above_solid`) with a bridge: each one is a flat ceiling for the check.  1.8 (E6; the slicer's rule,
    `slicer.support._closings`): the part of the roof that lies in a last gap of the layer above (`above_gaps`: the
    gaps narrower than one trace the slicer prints over there) is what the trace closes by itself, not a roof; a hole
    whose roof is nothing but that gap and material within the step `d` of the hole's own layer is a closing — it
    prints, and is left open."""
    out = []
    if new is None or new.is_empty or above_solid is None or above_solid.is_empty:
        return out
    for p in section_parts(new):
        if not p.intersects(zone):
            continue
        for r in p.interiors:
            h = Polygon(r)
            if not h.intersects(zone) or _subtrace(h, mt):
                continue
            if h.difference(above_solid).area <= ROOF_OPEN_SHARE * h.area:
                if above_gaps is not None and not above_gaps.is_empty and h.intersects(above_gaps) and d > 0:
                    roof = _diff(_diff(above_solid.intersection(h), above_gaps), new.buffer(d, quad_segs=QUAD))
                    if _real(roof, EPS_FRAC * d).is_empty:
                        continue                       # a closing: the sides step in within the angle to a last gap
                out.append(h)
    return out


def _support(w: _Work, f: Fail, delta_of: Callable[[int], float], cancel) -> int:
    """Material under the SUPPORT spot `f` (layer k), layer by layer down to where it is held; returns the number of
    layers that got material."""
    k = f.k
    spot = f.polygon
    if spot is None or spot.is_empty or k <= 0:
        return 0
    body = w.keep.body_at(k, spot)
    # what layer k−1 must hold: the spot, plus half a step around it (the check's boundary sits at the limit)
    R = _u([spot.buffer(0.5 * delta_of(k), quad_segs=4).intersection(w.view(k))])
    if R.is_empty:
        R = spot
    # v1.3 (2026-11-07): the check counts the printed discs of layer k−1's drops as support, so its spot can be
    # only the rim beyond them — a 50 µm cap on a 30 µm sub-trace tube (one drop column, printed 45 µm wide) fails on
    # 45–50 µm alone, and material under that rim alone is a ring of one-trace struts reaching outside the design (out
    # to 62 µm, the bore roofed over).  The repair holds the whole jut beyond layer k−1's SECTION near the spot (the
    # 1.2 spot), so the chamfer runs down the part as before; the slice is judged by the check as always.  Only the
    # part the discs held is added back: with no drops below, the spot is the 1.2 spot and nothing changes.
    held_by_drops = w.drops.get(k - 1)
    if held_by_drops is not None and not held_by_drops.is_empty:
        near = spot.buffer(w.droplet, quad_segs=4)
        jut = _diff(_clip(w.view(k), near.bounds, 0.0).intersection(near).intersection(held_by_drops),
                    _clip(w.view(k - 1), near.bounds, 2.0 * delta_of(k)).buffer(delta_of(k), quad_segs=QUAD))
        jut = _real(jut, EPS_FRAC * delta_of(k))
        if not jut.is_empty:
            R = _u([R, jut])
    from .envelope import _with_gussets
    n_lay = 0
    blocked = False
    filled = 0
    struts = 0
    walls = 0                                          # v1.6: layers where the support is a wall (gusset)
    wall_prev = None
    curtain = EMPTY                                    # struts that continue straight down (never eroded again: a
    for j in range(k - 1, -1, -1):                     # strut that shrinks and re-widens reads as a leaning column)
        poll()  # a stop point per unit: the user's stop only
        if (k - j) % 8 == 0:
            _check(cancel)
        d = delta_of(j + 1)
        eps = EPS_FRAC * d
        cone_r = _diff(R, curtain)
        rb = R.bounds
        above = _clip(w.view(j + 1), rb, 3.0 * d + w.w_core)
        below = _clip(w.view(j), rb, 3.0 * d + w.w_core)
        er = EMPTY
        if not cone_r.is_empty and not above.is_empty:  # the cone: the layer above eroded by δ, under the cone part
            near = cone_r.buffer(d, quad_segs=QUAD)
            ab = _clip(above, near.bounds, d)
            er = ab.buffer(-d, quad_segs=QUAD).intersection(near)
            # v1.6: under a slender ledge the support is ONE wall as wide as the ledge,
            # rising at the angle from the nearest material (its sides vertical), not a cone that also closes in from
            # its sides and thins to a ring of one-trace struts (the bracket's arm)
            if not below.is_empty:
                zo: list = []
                er2 = _with_gussets(ab, er, below, d, w.profile, prev=wall_prev, zone_out=zo,
                                    design=w.design[j + 1] if j + 1 < len(w.design) else None)
                wall_prev = zo[0] if zo else None      # (a wall goes on down while it is a cantilever)
                if er2 is not er:
                    er = as_section(er2.intersection(near))
                    walls += 1
        down = _diff(curtain, below)                   # the struts, one layer further down
        held = _u([below, er, down])
        rem = EMPTY
        if not cone_r.is_empty:
            held_n = _clip(held, cone_r.bounds, 2.0 * d)
            rem = _real(_diff(cone_r, held_n.buffer(d * (1.0 - 1e-3), quad_segs=QUAD)), eps)
        if j < k - 1:                                  # the flagged spot itself is never noise
            rem = _not_noise(rem, w.droplet, above.boundary if not above.is_empty else None)
        resid = EMPTY
        if not rem.is_empty:                           # too thin for the slope: a strut straight down, one trace wide
            resid = _diff(_at_least(rem, w.w_core), below)
            struts += len(section_parts(resid))
        new_curtain = _real(_u([down, resid]), eps)
        add = _real(_diff(_u([er, new_curtain]), below), eps)
        ko = w.keep.at(j, body)
        if not ko.is_empty and not add.is_empty:
            cut = add.intersection(ko)
            if cut.area > eps * eps:
                blocked = True
            add = _real(_diff(add, ko), eps)
            new_curtain = _real(_diff(new_curtain, ko), eps)
        # no added part thinner than the min trace on its own: the slicer would widen it and merge its one-trace
        # footprint (± half a line) into its neighbours — a far wider region than designed, which then overhangs
        if not add.is_empty:
            # Tartnik 1.7a row R (traced on the tee, ours): under the rim of its 45 µm head the cone left a ring 3.6 µm
            # wide apart from the stem at layer 33; drawn 31.5 µm wide on its own outline it stood out to 54 µm, and
            # the cones under it carried that width down to layer 30.  Widened only under the layer it holds and over
            # the layer's own material (``above`` ∪ ``below``), it never stands out past the part.
            add = _no_thin(below, add, w.mt, w.w_core, ko, eps, room=_u([above, below]))
        # a hole the layer above roofs over: filled (a closing hole always ends in a flat ceiling for the check);
        # and no narrow pocket between the added material and the part: one that narrows upward below the min trace
        # is printed over there, a flat ceiling over the pocket still open below (struts in Benchy's stern well)
        new = _u([below, add])
        zone = _box(R, d + w.w_core)
        gj = w.gaps[j + 1] if w.gaps and j + 1 < len(w.gaps) else None
        holes = _roofed_holes(new, solid_view(above, w.mt, near=zone), zone, w.mt, above_gaps=gj, d=d)
        holes += _pockets(new, add, 2.0 * w.w_core, w.mt, holes)
        if holes:
            hz = _u(holes)
            if not ko.is_empty:
                hz = _real(_diff(hz, ko), eps)
            if not hz.is_empty:
                add = _u([add, hz])
                filled += len(holes)
        if add.is_empty:
            break
        add = _simplify_inside(add, eps)
        w.add(j, add)
        w.support[j] = _u([w.support.get(j), add])     # v1.6: support material (prints as a wall / fill)
        n_lay += 1
        R = add
        curtain = _carried(new_curtain)
    rec = {"k": k, "layers": n_lay, "to": k - n_lay, "kind": f.kind, "xy": f.xy, "reach_um": f.reach_um,
           "holes": filled, "struts": struts, "walls": walls, "ledge": f.code == "SUPPORT" and f.kind == "jut"}
    w.did["support"].append(rec)
    if blocked:
        w.did["blocked"].append(rec)
    return n_lay


def _no_collinear(g):
    """`g` without the vertices that lie on the straight line through their neighbours (within COLLINEAR_MM)."""
    if g is None or g.is_empty:
        return g
    s = shapely.simplify(g, COLLINEAR_MM, preserve_topology=True)
    return as_section(s) if not s.is_empty else g


def _carried(curtain):
    """The struts `_support` carries to the next layer down: `curtain` as it is — unless it floods, holding more than
    CURTAIN_FLOOD_FACTOR × the coordinates of its shape (`_no_collinear`); then its shape alone.  Each layer's
    difference against the part beside the struts, whose edge they share, adds points along that edge — ×1.17 a layer,
    138 → 550,000 coordinates over 50 layers and +1.3 GB in one walk on the tilted bore at 300 / 439 µm (ours).
    Below the factor the walk is the old one, bit for bit (dropping the points at once moves a 0.3 µm² sliver of an
    addition on that bore: test_v17_r)."""
    if curtain is None or curtain.is_empty:
        return curtain
    s = _no_collinear(curtain)
    n0, n1 = int(shapely.get_num_coordinates(curtain)), int(shapely.get_num_coordinates(s))
    return s if n0 > CURTAIN_FLOOD_FACTOR * max(1, n1) else curtain


def _simplify_inside(g, eps: float):
    """`g` simplified by eps / 2 (topology kept): unions of eroded outlines pile up vertices."""
    if g is None or g.is_empty:
        return g
    s = shapely.simplify(g, 0.5 * eps, preserve_topology=True)
    return as_section(s) if not s.is_empty else g


def _part_at(g, xy, r: float):
    """The part of `g` holding the point xy (a drop's centre: the section's centroid), else the nearest within r."""
    if g is None or g.is_empty:
        return None
    pt = Point(float(xy[0]), float(xy[1]))
    parts = section_parts(g)
    best, dmin = None, math.inf
    for p in parts:
        c = p.centroid
        dd = math.hypot(c.x - pt.x, c.y - pt.y)
        if dd < dmin:
            best, dmin = p, dd
    return best if dmin <= r else None


def _lean_toward(p, cq, lim: float, room=None, mt: float = 0.0):
    """p widened toward the point cq (the hull of p and a copy shifted toward cq, clipped to `room`) until p's centroid
    is within lim of cq, or nothing more can be added (as `skeleton._lean_toward`) — but p's own holes that print
    (as wide as the min trace) stay open: a hull fills a ring (Benchy's chimney bore), and the bore below it would
    then end in a flat ceiling."""
    holes = [Polygon(r) for r in getattr(p, "interiors", [])]
    holes = [h for h in holes if mt <= 0 or not _subtrace(h, mt)]
    if holes:
        hz = _u(holes)
        room = _diff(room, hz) if room is not None else None
    cur = p
    for _ in range(12):
        cp = np.asarray(cur.centroid.coords[0])
        dv = cq - cp
        s = float(np.linalg.norm(dv))
        if s <= lim:
            break
        t = 2.0 * (s - lim) + 1e-9
        hull = shapely.convex_hull(_u([cur, affinity.translate(cur, *(dv / s * t))]))
        if room is not None:
            nxt = as_section(shapely.union(cur, hull.intersection(room)))
        else:
            nxt = as_section(hull.difference(hz)) if holes else as_section(hull)
            nxt = _u([nxt, cur])
        nxt = max(section_parts(nxt), key=lambda q: q.area) if len(section_parts(nxt)) > 1 else nxt
        if nxt.area <= cur.area * (1.0 + 1e-6):
            break
        cur = nxt
    return cur


def _reangle(w: _Work, f: Fail, result, profile, delta_of, cancel) -> int:
    """Re-angle the drop column of an ANGLE / STEP FAIL within the step limit, from its first failing step up."""
    col = next((c for c in result.plan.columns if c.id == f.feature_id), None)
    if col is None or len(col.centers) < 2:
        w.did["unhandled"].append({"k": f.k, "code": f.code, "why": "no column"})
        return 0
    if str(col.id).startswith("XP_"):                  # an explicit pillar (G3): its drops are the operator's
        w.did["unhandled"].append({"k": f.k, "code": f.code, "why": "explicit pillar"})
        return 0
    cs = list(col.centers)
    i0 = next((i for i, (k, _, _) in enumerate(cs) if k >= f.k), len(cs) - 1)
    i0 = max(1, i0)
    body = None
    n_fix = 0
    r_find = max(float(profile.pillar_max_diam_mm), 4.0 * float(profile.droplet_mm))
    kb, xb, yb = cs[i0 - 1]
    below = _part_at(w.view(kb), (xb, yb), r_find)
    if below is None:
        return 0
    cq = np.asarray(below.centroid.coords[0])
    for i in range(i0, len(cs)):
        _check(cancel)
        k, x, y = cs[i]
        p = _part_at(w.view(k), (x, y), r_find)
        if p is None:
            break
        dk = max(1, k - kb)
        lim = REANGLE_FRACTION * delta_of(k) * dk
        cp = np.asarray(p.centroid.coords[0])
        if float(np.linalg.norm(cq - cp)) > lim:
            if body is None:
                body = w.keep.body_at(k, p)
            room = below.buffer(lim, quad_segs=QUAD)
            ko = w.keep.at(k, body)
            if not ko.is_empty:
                room = _diff(room, ko)
            cur = _lean_toward(p, cq, lim, room, w.mt)
            if float(np.linalg.norm(cq - np.asarray(cur.centroid.coords[0]))) > lim:
                free = _lean_toward(p, cq, lim, None, w.mt)    # the part below cannot carry it: the free hull (an
                cur = _diff(free, ko) if not ko.is_empty else free   # in-column drop is judged by its centre)
                cur = _u([cur, p])
                if float(np.linalg.norm(cq - np.asarray(cur.centroid.coords[0]))) > lim and not ko.is_empty \
                        and w.keep.nb < 2 and w.keep.extra[k] is None:
                    # v1.1 F1: the lean goes into a kept see-through opening (a cabin post beside a window it
                    # narrows toward, Benchy at 40°): the opening may get narrower there, never closed — its edge
                    # gives way by up to OPENING_GIVE line widths, only for this drop
                    for give in OPENING_GIVE:
                        ko2 = ko.buffer(-give * float(profile.line_width_mm), quad_segs=QUAD)
                        c2 = _u([_diff(free, ko2) if not ko2.is_empty else free, p])
                        if float(np.linalg.norm(cq - np.asarray(c2.centroid.coords[0]))) <= lim:
                            cur = c2
                            w.did.setdefault("narrowed", []).append({"k": k, "id": col.id, "give_um": round(
                                give * float(profile.line_width_mm) * 1000, 1)})
                            break
            add = _diff(cur, w.view(k))
            if not add.is_empty and add.area > 1e-12:
                w.add(k, add)
                w.touched.update((k, k + 1))
                n_fix += 1
            p = _part_at(w.view(k), (x, y), r_find) or cur
        below, kb = p, k
        cq = np.asarray(p.centroid.coords[0])
    w.did["columns"].append({"k": f.k, "id": col.id, "layers": n_fix})
    return n_fix


def local_spots(w: _Work, layers, lim_of: Callable[[int], float]) -> list[Fail]:
    """The SUPPORT spots of `layers` in the work's current views, by the check's own step rule but stricter (every part
    is judged by its outline — no drop-column exclusion — and no 5-layer leniency): the part of layer k farther than
    the limit from layer k−1, not facet noise, reaching past the limit.  Used inside a round on the layers a re-angle
    changed: a section widened past the pillar size stops being a drop column, and its outline is checked from then
    on (Benchy's chimney at 55°)."""
    out = []
    d = w.droplet
    for k in sorted(set(int(x) for x in layers)):
        if k <= 0 or k >= len(w.views):
            continue
        S, B = w.views[k], w.views[k - 1]
        if S is None or S.is_empty:
            continue
        lim = lim_of(k)
        if B is None or B.is_empty:
            for q in section_parts(S):
                out.append(Fail(k, "SUPPORT", q, "floating", (q.centroid.x, q.centroid.y), None, None))
            continue
        O = _diff(S, B.buffer(lim * 1.02, quad_segs=QUAD))
        gk = w.gaps[k] if w.gaps and k < len(w.gaps) else None
        if gk is not None and not gk.is_empty and not O.is_empty:     # 1.8 (E6): the last gaps the trace
            O = _diff(O, gk)                                          # closes by itself are no spot (`_closings`)
        if O.is_empty:
            continue
        edge = S.boundary
        # an in-column drop section (compact, standing on a compact section) is not SUPPORT's: ANGLE judges its centre
        cols = [q for q in section_parts(S) if _compact(q, w.profile)
                and any(_compact(b, w.profile) and b.intersects(q) for b in section_parts(B))]
        for u in section_parts(O):
            if u.area <= 1e-12:
                continue
            if any(q.intersects(u) and q.intersection(u).area > 0.5 * u.area for q in cols):
                continue
            el = float(edge.intersection(u.buffer(1e-9, quad_segs=4)).length)
            if el < 0.5 * d and u.area < 0.25 * d * d:
                continue                               # the check's noise rule
            pts = shapely.points(shapely.get_coordinates(u))
            reach = float(np.max(shapely.distance(pts, B))) if len(pts) else 0.0
            if reach <= lim * 1.02 and u.area > lim * u.length:
                try:
                    c = shapely.get_point(shapely.maximum_inscribed_circle(u, tolerance=max(1e-7, lim / 4.0)), 0)
                    reach = max(reach, float(shapely.distance(c, B)))
                except Exception:
                    pass
            if reach <= lim * 1.02:
                continue
            kind = "flat" if reach >= 3.0 * lim else "angled"
            out.append(Fail(k, "SUPPORT", u, kind, (u.centroid.x, u.centroid.y), None, reach * 1000.0))
    return out


def _compact(q, profile) -> bool:
    """A section the classifier prints as a drop (its strut rule, `slicer.classify`: equivalent diameter within the
    pillar size and a minimum-rectangle aspect ≤ 2.5; the un-tilt correction is left out — ours, an approximation)."""
    from ..slicer.classify import PILLAR_MAX_ASPECT
    if q is None or q.is_empty:
        return False
    if 2.0 * math.sqrt(float(q.area) / math.pi) > float(profile.pillar_max_diam_mm):
        return False
    mrr = q.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return True
    c = np.asarray(mrr.exterior.coords)
    sides = np.hypot(*(c[1:] - c[:-1]).T)
    lo, hi = float(sides.min()), float(sides.max())
    return lo > 0 and hi / lo <= PILLAR_MAX_ASPECT


def _thicken(w: _Work, f: Fail, design: list) -> int:
    """DROPPED: every part of layer k's DESIGN narrower than the min trace drawn one trace wide (the slicer dropped
    them all, so its view of the layer is empty)."""
    k = f.k
    if not 0 <= k < len(design) or design[k] is None or design[k].is_empty:
        return 0
    if any(r["k"] == k for r in w.did["thickened"]):
        return 0
    thick = _at_least(_u([design[k], w.adds[k]]), w.w_core)
    add = _diff(thick, _u([design[k], w.adds[k]]))
    body = w.keep.body_at(k, design[k])
    ko = w.keep.at(k, body)
    if not ko.is_empty:
        add = _diff(add, ko)
    if add.is_empty:
        return 0
    w.add(k, add)
    w.did["thickened"].append({"k": k, "parts": len(section_parts(design[k]))})
    return 1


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


# --------------------------------------------------------------------------- #
# the round loop
# --------------------------------------------------------------------------- #
def _views_of(result, n: int, mt: float) -> list:
    out = []
    for k in range(n):
        L = result.plan.layers[k] if k < len(result.plan.layers) else None
        ps = [q for q in (L.polygons if L is not None else []) or [] if q is not None and not q.is_empty]
        out.append(solid_view(_u(ps), mt) if ps else EMPTY)
    return out


def _gaps_of(result, n: int) -> list:
    """1.8 (E6): layer k → the gaps narrower than one trace the slicer printed over on layer k of `result`
    (`SliceLayer.filled_holes`: holes, and rings round an island of the same body) — the last gaps of closings."""
    out = []
    for k in range(n):
        L = result.plan.layers[k] if k < len(result.plan.layers) else None
        hs = [q for q in (getattr(L, "filled_holes", None) or []) if q is not None and not q.is_empty]
        out.append(_u(hs) if hs else EMPTY)
    return out


def _drop_discs_of(result, droplet_mm: float) -> dict:
    """v1.3 (2026-11-07): layer k → the union of the printed discs of the slice's drop columns on layer k (ArcR +
    droplet / 2 around each column centre, as `slicer.support` counts them as support for the layer above)."""
    out: dict = {}
    try:
        cols = list(getattr(result.plan, "columns", None) or [])
    except Exception:                                  # a stand-in result
        return out
    per: dict = {}
    for c in cols:
        for (k, x, y) in getattr(c, "centers", ()):
            per.setdefault(int(k), []).append(Point(float(x), float(y)).buffer(        # v1.6 M1 (was ArcR + d/2)
                printed_arc_radius_mm(c.radius_at(k) if hasattr(c, 'radius_at') else c.radius_mm,   # 
                                      droplet_mm, getattr(getattr(result.plan, 'profile', None),
                                                                       'arc_stroke_mm', None)),
                                                                              quad_segs=QUAD))
    for k, discs in per.items():
        out[k] = _u(discs)
    return out


def _round(stack: SectionStack, profile, result, angle_deg: float, keep: KeepOut, cancel,
           strategy: str = "all") -> tuple[list, dict, int]:
    """One repair round on `result` (the slice of `stack`): (added geometry per layer, what was done, fails seen).
    v1.6: ``strategy`` "all" repairs every FAIL (and ledge WARN); "top" only those of the highest such
    layer — the next strategy when a round over everything adds more than REPAIR_ROUND_MAX_SHARE (a support from the
    top often holds what fails below it)."""
    from .envelope import step_mm
    from ..workmeter import count, metering_active, vertices
    count("repair_rounds")                             # the optimizer's work meter (a no-op outside a run)
    if metering_active():
        count("repair_vertices", vertices(stack.sections))
    n = stack.n_layers
    mt = float(profile.min_trace_mm)
    views = _views_of(result, n, mt)
    w = _Work(views=views, adds=[EMPTY] * n, profile=profile, mt=mt,
              w_core=CORE_FACTOR * max(mt, float(profile.droplet_mm)), keep=keep, droplet=float(profile.droplet_mm),
              design=[as_section(g) if g is not None else EMPTY for g in stack.sections], views0=list(views))
    z = list(stack.z_mm)
    w.drops = _drop_discs_of(result, float(profile.droplet_mm))
    w.gaps = _gaps_of(result, n)

    def delta_of(k: int) -> float:
        dz = (z[k] - z[k - 1]) if 0 < k < len(z) else float(stack.layer_height_mm)
        return step_mm(profile, dz, angle_deg=angle_deg, slack=SLACK)

    fails = fails_of(result, ledges=True)              # v1.6: the ledge WARNs too
    if strategy == "top" and fails:
        hard = [f for f in fails if f.code != "SUPPORT" or f.kind != "jut"]
        k_top = max(f.k for f in (hard or fails))
        fails = [f for f in fails if f.k == k_top]

    def guarded(fn, f, *a) -> None:
        """`fn(w, f, …)`; GEOS's TopologyException on nearly coincident outlines (v1.1 F1: Benchy's cabin with its
        windows kept) is retried once on views snapped to a 1 nm grid, then recorded as not repaired."""
        try:
            fn(w, f, *a)
            return
        except shapely.errors.GEOSException:
            pass
        w.views = [shapely.set_precision(shapely.make_valid(g), 1e-6) if g is not None and not g.is_empty else g
                   for g in w.views]
        try:
            fn(w, f, *a)
        except shapely.errors.GEOSException as exc:
            w.did["unhandled"].append({"k": f.k, "code": f.code, "why": f"geometry error ({str(exc)[:60]})"})
    # columns first (bottom-up along each column), then the supports top-down (a cone from above may hold a lower
    # spot), then thin layers
    seen_cols: set = set()
    for f in fails:
        if f.code in ("ANGLE", "STEP") and f.feature_id not in seen_cols:
            seen_cols.add(f.feature_id)
            guarded(lambda w_, f_: _reangle(w_, f_, result, profile, delta_of, cancel), f)
    for f in sorted((f for f in fails if f.code == "SUPPORT"), key=lambda f: -f.k):
        _check(cancel)
        guarded(lambda w_, f_: _support(w_, f_, delta_of, cancel), f)
    # the layers a re-angle widened: their outlines may now be checked (a section past the pillar size is no drop
    # column any more) — supported in this round, by the same rule (a few passes: a cone can expose the next)
    tanc = math.tan(math.radians(float(profile.critical_angle_deg))) if 0 < profile.critical_angle_deg < 90 else math.inf

    def lim_of(k: int) -> float:
        dz = (z[k] - z[k - 1]) if 0 < k < len(z) else float(stack.layer_height_mm)
        dz = profile.lean_dz_mm(dz, None)               # SUPPORT's growth (the layer spacing without a growth range)
        return dz / tanc if tanc != math.inf else 0.0
    seen_spots: set = set()
    for _pass in range(LOCAL_PASSES):
        if not w.touched:
            break
        todo, w.touched = sorted(w.touched), set()
        extra = [f for f in local_spots(w, todo, lim_of)
                 if (f.k, round(f.xy[0], 6), round(f.xy[1], 6)) not in seen_spots]
        for f in sorted(extra, key=lambda f: -f.k):
            seen_spots.add((f.k, round(f.xy[0], 6), round(f.xy[1], 6)))
            _check(cancel)
            guarded(lambda w_, f_: _support(w_, f_, delta_of, cancel), f)
    for f in fails:
        if f.code == "DROPPED":
            _thicken(w, f, list(stack.sections))
        elif f.code not in REPAIRABLE:
            w.did["unhandled"].append({"k": f.k, "code": f.code, "why": "not a geometry this repair changes"})
    w.did["support_adds"] = w.support
    return w.adds, w.did, len(fails)


def _apply(stack: SectionStack, adds: list, profile=None, support: Optional[dict] = None) -> SectionStack:
    """The stack with `adds` united into its sections (a new stack; nothing of the design removed).  An added piece
    that ends up as a part of its own thinner than the min trace (a sliver of the erosion, a hair from the design's
    outline) is left out when it is facet-sized, else drawn one trace wide: the slicer would widen it and merge its
    one-trace footprint into its neighbours — a bulge that overhangs."""
    from ..slicer.slice import is_thinner_than, polygon_min_width
    secs = list(stack.sections)
    changed = False
    mt = float(profile.min_trace_mm) if profile is not None else 0.0
    dd = float(profile.droplet_mm) if profile is not None else 0.0
    w_core = CORE_FACTOR * max(mt, dd)
    for k, a in enumerate(adds):
        if a is None or a.is_empty:
            continue
        d0 = secs[k] if secs[k] is not None else EMPTY
        # a seam with the design must not leave a hairline gap (the erosion's floating point): the addition overlaps
        # its neighbours by SEAM_MM — inside the cone's slack (28 nm on a 55° preset)
        new = _u([d0, a.buffer(SEAM_MM, quad_segs=2)])
        if mt > 0:
            keep, fixed = [], False
            for q in section_parts(new):
                if (not d0.is_empty and q.intersects(d0) and q.intersection(d0).area > 1e-12) or \
                        not (polygon_min_width(q) < mt or is_thinner_than(q, mt)):
                    keep.append(q)
                    continue
                fixed = True
                if q.area < 0.25 * dd * dd:
                    continue                           # a facet-sized sliver of the addition: not material
                keep.append(_at_least(q, w_core))
            if fixed:
                new = _u(keep + [d0])
        if new.equals(d0):
            continue
        secs[k] = new
        changed = True
    if not changed:
        return stack
    out = derive(stack, sections=secs)
    if support and profile is not None:               # v1.6: the support prints as a wall / fill
        from .envelope import mark_support
        mark_support(stack, out, profile, adds=[support.get(k) for k in range(out.n_layers)])
    return out


def _rng(ks) -> str:
    ks = sorted(set(int(k) for k in ks))
    if not ks:
        return ""
    runs, a, b = [], ks[0], ks[0]
    for k in ks[1:]:
        if k == b + 1:
            b = k
            continue
        runs.append((a, b))
        a = b = k
    runs.append((a, b))
    return ", ".join(f"{x}" if x == y else f"{x}–{y}" for x, y in runs[:6]) + (" …" if len(runs) > 6 else "")


def _lines(did: dict, angle_deg: float, crit: float) -> list[str]:
    out = []
    for r in did["support"]:
        if not r["layers"]:
            continue
        where = f" near ({r['xy'][0] * 1000:.0f}, {r['xy'][1] * 1000:.0f}) µm" if r.get("xy") else ""
        what = {"flat": "a flat overhang", "floating": "a part with nothing below it",
                "angled": "an overhang below the critical angle",
                "jut": "a ledge (a warning: it juts past one allowed step in one layer)"}.get(r["kind"], "an overhang")
        if r.get("holes") and r["kind"] == "flat" and (r.get("reach_um") or 0) > 0:
            what = "a flat ceiling over a hole"
        # v1.6: a wall where one holds; a cone or a filled volume says so
        wall = r.get("walls", 0) > 0 and r.get("walls", 0) >= r["layers"] / 2.0
        how = (f" — held by a wall as wide as the ledge, rising at {angle_deg:g}° from the part down to layer {r['to']}"
               if wall else
               f" — supported by a {angle_deg:g}° chamfer / cone down to layer {r['to']}")
        out.append(f"Layer {r['k']}: {what}{where}"
                   + (f" (reaching {r['reach_um']:.0f} µm out)" if r.get("reach_um") else "")
                   + how
                   + (f", {r['holes']} hole(s) under its ceiling filled (a closing hole ends in a flat ceiling)"
                      if r.get("holes") else "")
                   + ("" if wall and not r.get("holes") else " — filled: no wall or strut holds this"))
    for r in did["columns"]:
        if r["layers"]:
            out.append(f"Layer {r['k']}: a thin pillar ({r['id']}) leaned past {crit:g}° — re-angled: {r['layers']} "
                       f"of its drop section(s) widened toward the drop below, so it leans at ≥ {crit:g}°")
    for r in did["thickened"]:
        out.append(f"Layer {r['k']}: {r['parts']} part(s) thinner than one printed line drawn one line wide")
    for r in did["blocked"]:
        out.append(f"Layer {r['k']}: part of that support would close a joint gap or an opening — left out there")
    for r in did.get("narrowed", []):
        out.append(f"Layer {r['k']}: the pillar {r['id']} leans into the edge of a window / door — that opening is "
                   f"{r['give_um']:.0f} µm narrower there (still open)")
    for r in did["unhandled"]:
        out.append(f"Layer {r['k']}: {r['code']} — not repaired here ({r['why']})")
    return out


def repair_until_printable(stack: SectionStack, profile, result, *, intent: str = "preserve",
                           max_rounds: int = MAX_ROUNDS, cancel=None, allow_removal: bool = False,
                           slice_fn: Optional[Callable] = None, close_inside_body: bool = False,
                           info: Optional[dict] = None) -> tuple[SectionStack, list[OpReport], Any]:
    """`repair` plus the final slice: (stack, [OpReport], its SliceResult).  ``slice_fn(stack)`` slices a stack
    (default `pipeline.slice_sections` with the same profile and cancel).

    ``close_inside_body`` (1.9, D1e; off by default): when the rounds leave a FAIL layer (at most INSIDE_BODY_MAX_FAIL
    of them), up to `max_rounds` more go
    on from the best of them with a keep-out of the other bodies ⊕ the joint gap (and G5's open space) only — a
    support may then close a gap inside one body (a see-through opening, a kept hole, bore or room), never one between
    two bodies.  Kept when it leaves fewer failing layers; its report says so (``params["closed_inside_body"]``: the
    layers whose support reached into such a gap) and the design's judgement names the element it closes.  ``info``
    (a dict, optional) gets {"inside_body_s": the seconds those rounds took (the run's clock), "inside_body": True when
    they are kept}."""
    if slice_fn is None:
        from ..pipeline import slice_sections

        def slice_fn(st):
            return slice_sections(st, profile, name=result.plan.name, cancel=cancel)
    crit = float(profile.critical_angle_deg)
    fails0 = fail_layers(result)
    ledges0 = ledge_layers(result)                     # v1.6: a ledge WARN is repaired like a FAIL
    if not fails0 and not ledges0:
        return stack, [], result
    from ..slicer import reuse
    with reuse.scope():                                # one store for the rounds (docs/explanation/optimizer.md)
        return _repair_rounds(stack, profile, result, intent, max_rounds, cancel, slice_fn, crit, fails0, ledges0,
                              close_inside_body=close_inside_body, info=info)


def _repair_rounds(stack: SectionStack, profile, result, intent: str, max_rounds: int, cancel, slice_fn: Callable,
                   crit: float, fails0: list, ledges0: list, close_inside_body: bool = False,
                   info: Optional[dict] = None) -> tuple[SectionStack, list[OpReport], Any]:
    """The body of `repair_until_printable` once something fails (split out unchanged to run inside one store)."""
    keep0 = KeepOut(stack, profile)
    v0 = volume_mm3(stack)

    def run(capped: bool, base: Optional[dict] = None) -> dict:
        """The rounds: (``capped``) a round over REPAIR_ROUND_MAX_SHARE is set aside and the next strategy tried, else
        the repair stops there; (not ``capped``) every round over everything, its share recorded (v1.6).
        ``base`` (1.9, D1e): go on from that run's result with the keep-out of the other bodies only
        (``KeepOut(inside_body=True)``) — its lines, history and rounds carried on."""
        inside = base is not None
        keep = KeepOut(base["cur"], profile, inside_body=True) if inside else keep0
        cur, res = (base["cur"], base["res"]) if inside else (stack, result)
        lines: list[str] = list(base["lines"]) if inside else []
        history = list(base["history"]) if inside else [len(fails0)]
        ledge_hist = list(base["ledge_hist"]) if inside else [len(ledges0)]
        angle = crit
        rounds = int(base["rounds"]) if inside else 0
        stuck = 0
        rolled: list[dict] = []                        # rounds set aside for their volume (capped)
        over: list[dict] = []                          # rounds over the cap that stand (not capped)
        closed_at: list = []                           # 1.9 (D1e): layers whose support reached into a kept gap
        best = ((history[-1], ledge_hist[-1]), cur, res, len(lines), rounds) if inside else \
            ((len(fails0), len(ledges0)), stack, result, 0, 0)   # v1.1 F1: a later round can undo an earlier one's
        # progress (Benchy with its windows kept: FAIL layers 9 → 3 → 3 → 1 → 3) — the round with the fewest FAIL
        # layers (then the fewest ledge WARN layers, v1.6) is kept
        n_closed_best = 0
        for r in range(max(1, int(max_rounds))):
            _check(cancel)
            if r:                                      # the keep-out of the stack as it is now (the other bodies'
                keep = KeepOut(cur, profile, inside_body=inside)   # supports of the last round included)
            nxt = None
            v_cur = volume_mm3(cur)
            for strategy in (ROUND_STRATEGIES if capped else ROUND_STRATEGIES[:1]):
                adds, did, _nf = _round(cur, profile, res, angle, keep, cancel, strategy=strategy)
                if not any(a is not None and not a.is_empty for a in adds):
                    break
                cand = _apply(cur, adds, profile, did.get("support_adds"))
                share = (volume_mm3(cand) - v_cur) / v0 if v0 > 0 else 0.0
                if share > REPAIR_ROUND_MAX_SHARE:
                    if capped:                         # set aside: the next strategy (`_round`), else stop here
                        rolled.append({"round": r + 1, "strategy": strategy, "share": share})
                        log.info("repair: round %d (%s) would add %.0f%% of the design — set aside", r + 1,
                                 strategy, 100.0 * share)
                        continue
                    over.append({"round": r + 1, "share": share})
                nxt = cand
                break
            if nxt is None:
                log.info("repair: round %d changed nothing or only too much (%d FAIL layers left)", r + 1,
                         history[-1])
                break
            rounds += 1
            if inside:                                 # 1.9 (D1e): where the support went into a gap of its body
                ko_full = KeepOut(cur, profile)        # (the keep-out the rounds before kept to)
                for j, a in enumerate(adds):
                    if a is None or a.is_empty:
                        continue
                    z_ = _u([g for g in (ko_full.openings[j], ko_full.elements[j]) if g is not None])
                    if not z_.is_empty and a.intersects(z_) and a.intersection(z_).area > 1e-10:
                        closed_at.append(j)
                if r == 0:
                    lines.append("the rounds that keep every gap open left a failing layer, so the support may close "
                                 "a gap inside one body (never one between two bodies)")
            lines += _lines(did, angle, crit)
            res2 = slice_fn(nxt)
            nf = len(fail_layers(res2))
            nl = len(ledge_layers(res2))
            log.info("repair: round %d at %g°: FAIL layers %d → %d, ledge WARN layers %d → %d %s", r + 1, angle,
                     history[-1], nf, ledge_hist[-1], nl,
                     [(f.k, f.code, f.kind, f.xy and (round(f.xy[0] * 1e3), round(f.xy[1] * 1e3)))
                      for f in fails_of(res2)][:8])
            history.append(nf)
            ledge_hist.append(nl)
            cur, res = nxt, res2
            if (nf, nl) < best[0]:
                best = ((nf, nl), cur, res, len(lines), rounds)
                n_closed_best = len(closed_at)
            if nf == 0 and nl == 0:
                break
            stuck = stuck + 1 if (nf, nl) >= (history[-2], ledge_hist[-2]) else 0
            angle = min(89.0, angle + STEEPER_DEG) if stuck else angle
        if best[0] < (history[-1], ledge_hist[-1]):    # the round with the fewest failing layers is kept
            if best[1] is not stack:
                lines = lines[:best[3]] + [f"the round with the fewest failing layers ({best[0][0]}) is kept; the "
                                           f"later round(s) left {history[-1]}"]
            cur, res = best[1], best[2]
            history.append(best[0][0])
            ledge_hist.append(best[0][1])
            over = [o for o in over if o["round"] <= best[4]]
            closed_at = closed_at[:n_closed_best]
        return {"cur": cur, "res": res, "lines": lines, "history": history, "ledge_hist": ledge_hist,
                "angle": angle, "rounds": rounds, "rolled": rolled, "over": over,
                "added": volume_mm3(cur) - v0 if cur is not stack else 0.0,
                "closed_at": sorted(set(closed_at)), "inside": inside, "capped": capped}

    # v1.6 (2026-11-11: nothing in 1.6 may lose a 1.5 capability): the cap is
    # tentative.  The rounds run capped; when a round was set aside and the capped repair leaves a FAIL (or a ledge
    # WARN), or adds more than the set-aside round alone, the rounds run again over everything — and that repair stands
    # when it does better (fewer FAIL / ledge layers, or as few with less added); its line names each round over the cap
    A = run(True)
    pick = A
    if A["rolled"]:
        bad_a = (A["history"][-1], A["ledge_hist"][-1])
        lightest = min(rb["share"] for rb in A["rolled"]) * v0
        if bad_a != (0, 0) or A["added"] > lightest:
            B = run(False)
            if (B["history"][-1], B["ledge_hist"][-1], B["added"]) < (bad_a[0], bad_a[1], A["added"]):
                pick = B
    rolled = pick["rolled"] if pick is A else []
    over = pick["over"] if pick is not A else []
    inside_c = None
    if close_inside_body and 0 < pick["history"][-1] <= INSIDE_BODY_MAX_FAIL:   # 1.9 (D1e): a last FAIL or two
        #                                              is left — a support may close a gap inside
        import time                                    # one body; kept when it leaves fewer failing layers
        from ..workmeter import clock
        clk = clock(time.process_time)
        t0 = clk()
        try:
            C = run(True, base=pick)                   # (capped first, then over everything — as the rounds above)
            if C["rolled"]:
                bad_c = (C["history"][-1], C["ledge_hist"][-1])
                if bad_c != (0, 0) or C["added"] > min(rb["share"] for rb in C["rolled"]) * v0:
                    D = run(False, base=pick)
                    if (D["history"][-1], D["ledge_hist"][-1], D["added"]) < (bad_c[0], bad_c[1], C["added"]):
                        C = D
        finally:
            if info is not None:
                info["inside_body_s"] = float(info.get("inside_body_s", 0.0)) + (clk() - t0)
        if (C["history"][-1], C["ledge_hist"][-1]) < (pick["history"][-1], pick["ledge_hist"][-1]):
            if info is not None:
                info["inside_body"] = True
            if C.get("capped", True):
                rolled = rolled + list(C["rolled"])
            else:
                over = over + list(C["over"])
            pick = C
            inside_c = C
            log.info("repair: a support closing a gap inside one body leaves %d FAIL layer(s) (layers %s)",
                     C["history"][-1], C["closed_at"])
    cur, res, lines = pick["cur"], pick["res"], list(pick["lines"])
    history, ledge_hist, angle, rounds = pick["history"], pick["ledge_hist"], pick["angle"], pick["rounds"]
    for rb in rolled:                                  # said once per round set aside (plain words, ours)
        lines.append(f"Round {rb['round']}: the repair {'on every failing layer' if rb['strategy'] == 'all' else 'on the highest failing layer'}"
                     f" would have added {rb['share']:.0%} of the design's volume, more than the "
                     f"{REPAIR_ROUND_MAX_SHARE:.0%} a round may add [ASSUMED] — not used"
                     + ("; the highest failing layer alone was tried next" if rb["strategy"] == "all" else ""))
    for ob in over:
        lines.append(f"Round {ob['round']}: added {ob['share']:.0%} of the design's volume, more than the "
                     f"{REPAIR_ROUND_MAX_SHARE:.0%} a round may add [ASSUMED] — kept: no lighter repair holds it")
    if cur is stack and A["rolled"] and stack.meta is not None:
        stack.meta["repair_rolled_back"] = list(A["rolled"])
    if cur is stack:
        return stack, [], result
    v1 = volume_mm3(cur)
    n_left = history[-1]
    ops = list((stack.meta or {}).get("ops", []))
    cur.meta["ops"] = ops + [{"op": "repair", "params": {"angle_deg": angle, "rounds": rounds,
                                                         "fail_layers": history, "ledge_layers": ledge_hist}}]
    led = (f"{'and ' if history[0] else ''}{ledge_hist[0]} ledge warning{'s' if ledge_hist[0] != 1 else ''} "
           if ledge_hist[0] else "")
    summ = ((f"Repaired {history[0]} failing layer{'s' if history[0] != 1 else ''} " if history[0] else "Repaired ")
            + led + f"at ≥ {crit:g}°"
            + (f" (+{v1 - v0:.3g} mm³, +{(v1 - v0) / v0:.1%})" if v0 > 0 else "")
            + ("" if n_left == 0 else f" — {n_left} still fail")
            + (f" — {ledge_hist[-1]} ledge warning(s) left" if ledge_hist[-1] and not n_left else ""))
    rep = OpReport(op="repair",
                   params={"angle_deg": round(float(angle), 3), "critical_angle_deg": crit, "rounds": rounds,
                           "fail_layers_before": history[0], "fail_layers_after": n_left,
                           "fail_layers_per_round": history, "intent": intent,
                           "ledge_layers_before": ledge_hist[0], "ledge_layers_after": ledge_hist[-1],
                           "rolled_back": list(rolled), "over_cap": list(over),
                           "keep_out": {"bodies": keep0.nb, "openings_layers": keep0.n_openings,
                                        "joint_open_space": any(g is not None for g in keep0.extra)},
                           **({"closed_inside_body": list(inside_c["closed_at"])} if inside_c is not None else {})},
                   summary=summ, details=lines[:40] + ([f"… {len(lines) - 40} more"] if len(lines) > 40 else []),
                   added_mm3=max(0.0, v1 - v0), removed_mm3=0.0,
                   elements_before={}, elements_after={},
                   warnings=([] if n_left == 0 else [f"{n_left} layer(s) still fail after {rounds} repair round(s)"]))
    return cur, [rep], res


def repair(stack: SectionStack, profile, result, *, intent: str = "preserve", max_rounds: int = MAX_ROUNDS,
           cancel=None, allow_removal: bool = False) -> tuple[SectionStack, list[OpReport]]:
    """Repair the FAIL layers of `result` (the slice of `stack` with `profile`) — module doc.  Returns (stack,
    [OpReport]); the stack is unchanged (and the list empty) when nothing fails."""
    st, reps, _ = repair_until_printable(stack, profile, result, intent=intent, max_rounds=max_rounds,
                                         cancel=cancel, allow_removal=allow_removal)
    return st, reps


__all__ = ["Fail", "KeepOut", "MAX_ROUNDS", "fail_layers", "fails_of", "repair", "repair_until_printable",
           "solid_view"]
