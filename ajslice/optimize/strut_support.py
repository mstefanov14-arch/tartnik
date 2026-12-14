"""
ajslice.optimize.strut_support — *Angled struts*: a ceiling held by drop columns, each ending in a cone that opens at
the critical angle (v1.6).

No supports of the traditional, removed kind (2026-11-10); the ones there are make sense to the print (a printed
wall, or an angled strut that makes an overhang possible) — and earlier: a branching fractal tree is fine, a
suspension bridge is not.  There are no removable supports in aerosol-jet
printing: every strut stays in the part.  `widen_below` (G1) holds an overhang with a slope, a wall or a hollow; this
operator is one more way to hold a CEILING (a wide flat overhang): nothing may lose a 1.5
capability, so it is offered beside the designs G1 gives, never instead of them.

The method, top-down (every layer is held by the one below as it prints, M1's printed drop):

1. **Ceilings.** On each layer k, the part of the section that is more than one allowed step δ = dz / tan θc away from
   the layer below ("need") and at least one printed drop wide (`CEILING_MIN_DROPS`; a narrower overhang is a ledge
   for the slope or the wall) is a ceiling; its thin fringe along it is held with it.
2. **Strut tips.** Under the ceiling, the tips sit on a hexagonal grid whose pitch is the printed drop plus the
   clearance (edge to edge of what prints: 2 · printed radius + clearance; 115 µm at preset 300), every tip a printed
   radius inside the ceiling; where the grid leaves a part of the ceiling far from every tip, a tip is added there when
   it keeps the pitch (`TIP_COVER_FACTOR`).  The grid is tried at four offsets (and, for a narrow roof, from its far
   end alone); the set that holds the whole roof with the least material (cones + struts, estimated) is taken.
   **Openings** (`openings_split`; brief: "struts go where the room's own floor or the substrate is, never
   through a window"): nothing goes into the see-through tunnel of a WINDOW (an opening whose gap does not reach the
   substrate); under a roof whose see-through opening reaches the substrate (a table's underside) the tips sit on a
   square grid along the view axes only, so the struts stand behind each other seen from the front and the side.
3. **Cones.** Each tip holds its own cell of the ceiling (its Voronoi cell, per connected part of the ceiling): on the
   layer under the ceiling the cell is solid, and going down the cell is cut to a disc round the tip that shrinks by
   `CONE_STEP_FACTOR` × δ a layer (the cone opens at the critical angle going up) until it is one printed drop wide —
   the strut's top drop (a cone the part is too short for stands on what is below it).  A disc in a convex cell round
   its own centre is held by the smaller one below.  Neighbouring cells keep a channel between them
   (`CHANNEL_STEP_SHARE`), so no pocket between cones closes into a hole; a cone is at most `CONE_MAX_FACTOR` × the
   grid's covering radius across.
4. **Struts.** From each tip a column of drops (one printed drop wide, one per layer: the slicer prints it as one 350°
   Arc a layer) goes down to what holds it: straight down to the substrate or to material below it, or — when that
   saves at least `LEAN_MIN_SAVING` of the strut — leaning to the nearest material it can reach, found layer by layer:
   the reach grows by the strut step s = `STRUT_STEP_FACTOR` × the strut angle's step a layer (`lattice.strut_angle`:
   the critical angle, or the preset's measured lean step when it is steeper; the margin keeps every strut a little
   steeper than the critical angle), never into a window's tunnel, another body's gap or a kept room
   (`repair.KeepOut`), never within the pitch of another strut, never out from under the part; it ends on the first
   layer whose material its last drop's printed disc sits on (within δ) — material that prints traced (a wall, a fill,
   a floor), never a post the slicer prints as one drop column (the two would join and the column's drop jump).  A tip
   no strut can reach from is left out and a new tip tried where its cell is left; a part of a ceiling no cone holds is
   left as it was (the chain's repair holds it, and says how).
5. Branches (a branching fractal tree would be fine) are not built here: at the sizes this program prints
   (100–1,000 µm tall), a fork's flare (two drops side by side need a disc of about two printed lines under them for a
   dozen layers) costs about as much as the strut it saves (ours, preset 300: ~0.26 nl a fork against ~0.24 nl for a
   100 µm strut) — said in the report's details.

Everything added is sections (the STL carries it; the slicer finds the columns by itself, D4).  Units: mm in geometry,
µm / ° in text; "(ours)" = this program's own numbers.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import MultiPoint, Point

from ..assumptions import Assumption, register as _register_assumption
from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, layer_geometry, section_parts, volume_mm3

log = logging.getLogger(__name__)

#: the operator's name (its OpReport.op, the stack's meta["ops"], the registry key — `registry.EXTRA_OPERATOR_NAMES`:
#: contracts.OPERATOR_NAMES is frozen)
OP_NAME = "strut_support"
#: the optimizer's chain of this operator, and the meta key that marks its design (`candidates`: offered beside the
#: others, never in place of one)
CHAIN_NAME = "Struts under the roof"       # v1.6.0 (UI-10): the family name; each design says upright or angled
META_KEY = "strut_support"

#: a ceiling is a part of the "need" (more than one allowed step past the layer below) at least this many printed
#: drops wide — an opening of the need by this × the printed radius; a narrower overhang is a ledge for the slope or
#: the wall [ASSUMED] (ours)
CEILING_MIN_DROPS = 1.0
#: a strut moves this share of the strut angle's step per layer: the margin that keeps every strut a little steeper
#: than the critical angle (as `infill.STRUT_STEP_FACTOR`: the exported STL is cut at 1 µm, and a strut at exactly the
#: angle tipped below it on reopening) [ASSUMED] (ours)
STRUT_STEP_FACTOR = 0.92
#: a cone grows this share of the allowed step per layer (its surface rises a little steeper than the critical angle;
#: as `infill.LEAF_STEP_FACTOR` / the chamfer's 2 % margin for the polygons' facets) [ASSUMED] (ours)
CONE_STEP_FACTOR = 0.98
#: a tip is added beyond the hexagonal grid where a part of the ceiling is farther from every tip than this × the
#: grid's own covering radius (pitch / √3) and a tip there keeps the pitch [ASSUMED] (ours)
TIP_COVER_FACTOR = 1.1
#: two cones stay this share of √2 × the allowed step apart (a channel between their cells) up to the roof: the roof
#: spans the channel within the step (at a corner of four cells the farthest point is channel / √2 from a cone), and
#: no cone closes a pocket between its neighbours into a hole — a hole narrower than one trace the slicer prints over
#: (`slicer.slice.close_subtrace_holes`), the whole pocket at once, and the STL's clean-up fills it (a flat jut of
#: about half a trace, FAIL at every preset) [ASSUMED] (ours)
CHANNEL_STEP_SHARE = 0.8
#: at most this many struts per run (a budget: every tip is one path search; a design needing more is left to the
#: other supports) (ours)
MAX_TIPS = 400
#: rounds of placing tips again where the ceiling is left (a tip no strut reaches from) (ours)
TIP_ROUNDS = 3
#: a cone is at most this × the tip grid's covering radius (pitch / √3, or pitch / √2 on the aligned grid) across its
#: top: a cell farther from its tip than that (its neighbour found no path) is left as it was, never one cone the size
#: of the room [ASSUMED] (ours)
CONE_MAX_FACTOR = 2.0
#: a strut leans to the part below only when that saves at least this share of its length against standing straight
#: down (leaning struts gather on the part and crowd each other out within the pitch) [ASSUMED] (ours)
LEAN_MIN_SAVING = 1.0 / 3.0
#: polygon resolution of the discs (segments per quarter circle; the slicer's drop footprint uses 16)
QUAD = 16
#: areas below this (mm², 1 µm²) are nothing (ours)
AREA_EPS = 1e-6
#: the reach of a strut is simplified to this (mm, 0.1 µm) every layer (ours)
REACH_SIMPLIFY_MM = 1e-4


_register_assumption(Assumption(
    "CEILING_MIN_DROPS", __name__, lambda: CEILING_MIN_DROPS, "printed drops",
    "how wide an overhang must be (in printed drops) for Angled struts to hold it as a ceiling; a narrower one is a "
    "ledge for the slope or the wall", "ours, 2026-11-11 [ASSUMED]", ""))
_register_assumption(Assumption(
    "STRUT_STEP_FACTOR", __name__, lambda: STRUT_STEP_FACTOR, "× strut step",
    "how far a support strut moves sideways per layer, as a share of the step the critical angle allows — the margin "
    "that keeps every strut steeper than the critical angle", "ours (as the lattice infill's struts), "
    "2026-11-11 [ASSUMED]", "the ledge coupon (M2): how far a column may lean"))
_register_assumption(Assumption(
    "CONE_STEP_FACTOR", __name__, lambda: CONE_STEP_FACTOR, "× allowed step",
    "how fast the cone at a support strut's top widens per layer, as a share of the allowed step", "ours (as the "
    "infill's leaves), 2026-11-11 [ASSUMED]", "the ledge coupon (M2)"))
_register_assumption(Assumption(
    "CONE_MAX_FACTOR", __name__, lambda: CONE_MAX_FACTOR, "× grid cover",
    "how wide the cone at a support strut's top may grow (in the strut grid's covering radius); a part of a roof "
    "farther from every strut is left for the repair", "ours, 2026-11-11 [ASSUMED]", ""))
_register_assumption(Assumption(
    "LEAN_MIN_SAVING", __name__, lambda: LEAN_MIN_SAVING, "share",
    "how much shorter leaning to the part below must make a support strut (against standing straight down on what is "
    "below it) for the strut to lean", "ours, 2026-11-11 [ASSUMED]", ""))
_register_assumption(Assumption(
    "CHANNEL_STEP_SHARE", __name__, lambda: CHANNEL_STEP_SHARE, "× √2 × allowed step",
    "how wide the channel between two neighbouring support cones is (they stay separate shapes up to the roof, which "
    "spans the channel within the allowed step)", "ours, 2026-11-11 [ASSUMED]", ""))
_register_assumption(Assumption(
    "TIP_COVER_FACTOR", __name__, lambda: TIP_COVER_FACTOR, "× grid cover",
    "how far a part of a ceiling may be from every strut before one more strut is put under it", "ours, "
    "2026-11-11 [ASSUMED]", ""))


def _check(cancel) -> None:
    if cancel is None:
        return
    if hasattr(cancel, "check"):
        cancel.check()
        return
    if callable(cancel) and cancel():
        from ..progress import Cancelled
        raise Cancelled("optimizer cancelled by the user")


def _valid(g):
    return as_section(g) if g is not None else EMPTY


def _disc(xy, r: float):
    return Point(float(xy[0]), float(xy[1])).buffer(float(r), quad_segs=QUAD)


def strut_geometry(profile, stack: Optional[SectionStack] = None, angle_deg: Optional[float] = None) -> dict:
    """The numbers the operator builds with (mm, °; ours): the critical angle θ, the allowed step δ (the slicer's, at
    θc), the cone's growth per layer, the strut step per layer and its angle, the printed radius of one drop (M1:
    `model.printed_arc_radius_for` at ArcR = droplet / 2, one line wide), the clearance and the pitch (printed drop +
    clearance, edge to edge of what prints)."""
    from ..lattice import strut_angle
    from ..model import printed_arc_radius_for
    crit = float(profile.critical_angle_deg)
    th = max(crit, float(angle_deg)) if angle_deg is not None else crit
    h = float(stack.layer_height_mm) if stack is not None else float(profile.layer_height_mm)
    # the steps at the growth the checks judge at: the layer height, or with a fitted growth range its low end (the
    # section's for δ and the cone, the pillars' for the strut: `ProcessProfile.lean_dz_mm`; strut_angle reads it)
    h_sec, h_col = float(profile.lean_dz_mm(h, None)), float(profile.lean_dz_mm(h, "pillar"))
    delta_c = h_sec / math.tan(math.radians(crit)) if 0.0 < crit < 90.0 else 0.0
    delta = h_sec / math.tan(math.radians(th)) if 0.0 < th < 90.0 else 0.0
    ang, step, _src = strut_angle(profile, th if angle_deg is not None and th > crit else None)
    step = float(step) * h / float(profile.layer_height_mm)          # (the stack's own layer height)
    s = STRUT_STEP_FACTOR * step
    r_p = float(printed_arc_radius_for(profile, 0.5 * float(profile.droplet_mm)))
    clr = float(profile.clearance_mm)                 # (the pillar–pillar CLEARANCE rule's own number)
    return {"crit": crit, "theta": th, "h": h, "h_col": h_col, "delta_c": delta_c, "delta": delta,
            "cone_step": CONE_STEP_FACTOR * delta, "s": s, "strut_deg": math.degrees(math.atan2(h_col, s)) if s > 0 else 90.0, "r_p": r_p, "clearance": clr,
            "pitch": 2.0 * r_p + clr, "channel": CHANNEL_STEP_SHARE * math.sqrt(2.0) * delta_c}


def _hex_points(bounds, pitch: float, origin) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    ox, oy = origin
    dy = pitch * math.sqrt(3.0) / 2.0
    r0 = int(math.floor((y0 - oy) / dy)) - 1
    r1 = int(math.ceil((y1 - oy) / dy)) + 1
    pts = []
    for r in range(r0, r1 + 1):
        y = oy + r * dy
        off = 0.5 * pitch if r % 2 else 0.0
        c0 = int(math.floor((x0 - ox - off) / pitch)) - 1
        c1 = int(math.ceil((x1 - ox - off) / pitch)) + 1
        xs = ox + off + pitch * np.arange(c0, c1 + 1)
        pts.append(np.c_[xs, np.full(len(xs), y)])
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _square_points(bounds, pitch: float, origin) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    ox, oy = origin
    i0, i1 = int(math.floor((x0 - ox) / pitch)) - 1, int(math.ceil((x1 - ox) / pitch)) + 1
    j0, j1 = int(math.floor((y0 - oy) / pitch)) - 1, int(math.ceil((y1 - oy) / pitch)) + 1
    X, Y = np.meshgrid(ox + pitch * np.arange(i0, i1 + 1), oy + pitch * np.arange(j0, j1 + 1), indexing="xy")
    return np.c_[X.ravel(), Y.ravel()]


def place_tips(region, tip_region, pitch: float, *, aligned: bool = False, cost=None,
               r_cap: Optional[float] = None) -> list[tuple[float, float]]:
    """Strut tips under `region` (a ceiling part): a hexagonal grid of `pitch` — or, ``aligned``, a square grid along
    the x and y axes, so that seen from the front or the side the struts stand behind each other and an opening they
    stand in stays see-through between them — with its origin at the part's bounding-box centre (to 0.1 µm, so the same
    part always gets the same grid), inside `tip_region` (where a tip's printed drop fits); then tips added where a part
    of `region` is farther than TIP_COVER_FACTOR × the grid's covering radius from every tip and a tip nearest it keeps
    the pitch (not on the aligned grid: there every tip stays on its lines).  The grid is tried at its centre and
    shifted half a pitch, and a narrow roof (a cantilever) may hold more tips without it, so the tips are also placed
    from the tip region's far end alone, the same way.  Of the sets
    that bring every part of the roof within `r_cap` of a tip, the one `cost(tips, d, owner)` rates lowest is taken (d:
    each sample's distance to its nearest tip, owner: that tip's index); otherwise (or without `cost`) the one that
    leaves no part of the roof farther from a tip (ours)."""
    if tip_region is None or tip_region.is_empty or region is None or region.is_empty:
        return []
    b = region.bounds
    org = (round(0.5 * (b[0] + b[2]), 4), round(0.5 * (b[1] + b[3]), 4))
    grids = []
    shifts = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)) if aligned else \
        ((0.0, 0.0), (0.5, 0.0), (0.0, math.sqrt(3.0) / 4.0), (0.5, math.sqrt(3.0) / 4.0))
    for fx, fy in shifts:                              # the grid at its centre and shifted half a pitch
        o = (org[0] + fx * pitch, org[1] + fy * pitch)
        H = _square_points(b, pitch, o) if aligned else _hex_points(b, pitch, o)
        inside = shapely.contains_xy(tip_region, H[:, 0], H[:, 1]) if len(H) else np.zeros(0, bool)
        grids.append([tuple(map(float, p)) for p in H[inside]])
    # the samples of the region: every part of it must come near a tip
    target = TIP_COVER_FACTOR * pitch / (math.sqrt(2.0) if aligned else math.sqrt(3.0))
    d = pitch / 6.0
    G = _hex_points(b, d, org)
    G = G[shapely.contains_xy(region, G[:, 0], G[:, 1])] if len(G) else G
    G = np.vstack([G, shapely.get_coordinates(region.boundary)]) if len(G) else shapely.get_coordinates(region.boundary)
    if not len(G):
        return max(grids, key=len)

    def far(tips):
        if not tips:
            return np.full(len(G), np.inf)
        T = np.asarray(tips)
        return np.min(np.hypot(G[:, None, 0] - T[None, :, 0], G[:, None, 1] - T[None, :, 1]), axis=1)

    def fill(tips):
        tips = list(tips)
        tried = np.zeros(len(G), dtype=bool)
        for _ in range(MAX_TIPS):
            dist = far(tips)
            dist[tried] = -1.0
            i = int(np.argmax(dist))
            if dist[i] <= target:
                break
            tried[i] = True
            p = Point(G[i])
            q = p if tip_region.contains(p) else shapely.ops.nearest_points(tip_region, p)[0]
            if tips and min(math.hypot(q.x - a, q.y - b_) for a, b_ in tips) < pitch * (1.0 - 1e-9):
                continue
            tips.append((float(q.x), float(q.y)))
            if len(tips) >= MAX_TIPS:
                break
        return tips
    if aligned:                                        # in a see-through opening: on the grid lines only, so the
        sets = [list(gr) for gr in grids]              # struts stand behind each other seen from the front and side
        V = np.zeros((0, 2))
    else:
        sets = [fill(gr) for gr in grids]
        V = shapely.get_coordinates(tip_region)
    if len(V):                                         # from the far end alone
        c = region.centroid
        sets.append(fill([tuple(map(float, V[int(np.argmax(np.hypot(V[:, 0] - c.x, V[:, 1] - c.y)))]))]))
    sets = [t for t in sets if t]
    if not sets:
        return []
    if cost is not None and r_cap is not None:
        ok = []
        for t in sets:
            T = np.asarray(t)
            D = np.hypot(G[:, None, 0] - T[None, :, 0], G[:, None, 1] - T[None, :, 1])
            own = np.argmin(D, axis=1)
            d = D[np.arange(len(G)), own]
            if float(d.max()) <= r_cap:
                ok.append((float(cost(t, d, own)), len(t), t))
        if ok:
            return min(ok, key=lambda x: (round(x[0], 12), x[1]))[2]
    return min(sets, key=lambda t: (round(float(np.max(far(t))) * 1e4), -len(t)))


def _cells(tips: list, part, channel: float = 0.0):
    """Each tip's cell of `part`: its Voronoi cell, `channel` / 2 in from the cells round it, ∩ the part (one tip: the
    part).  The channel keeps every cone a shape of its own up to the roof (module doc, step 3)."""
    if len(tips) == 1:
        return [part]
    env = part.envelope.buffer(max(part.bounds[2] - part.bounds[0], part.bounds[3] - part.bounds[1]) + 1.0)
    vor = shapely.voronoi_polygons(MultiPoint(tips), extend_to=env)
    polys = list(shapely.get_parts(vor))
    out = []
    P = np.asarray(tips)
    for t in P:
        own = next((v for v in polys if v.contains(Point(t)) or v.distance(Point(t)) < 1e-9), None)
        if own is not None and channel > 0:
            own = own.buffer(-0.5 * channel, join_style="mitre")
        out.append(_valid(own.intersection(part)) if own is not None and not own.is_empty else EMPTY)
    return out


def _cover_radius(tip, cell) -> float:
    if cell is None or cell.is_empty:
        return 0.0
    xy = shapely.get_coordinates(cell)
    return float(np.max(np.hypot(xy[:, 0] - tip[0], xy[:, 1] - tip[1]))) if len(xy) else 0.0


def openings_split(stack: SectionStack, profile) -> tuple[list, Any]:
    """The design's front / side see-through openings (`skeleton.silhouette_openings`, as `repair.KeepOut` finds them),
    split in two (v1.6; brief, "struts go where the room's own floor or the substrate is, never through a
    window"):

    * WINDOWS — openings whose gap does not reach the substrate (a window or a door in a wall, a cabin's windows): per
      layer their see-through tunnel through the whole part, as `skeleton.openings_exclude` — nothing is added there;
    * the GROUND openings — whose gap reaches layer 0 (the space under a table between its legs, an arch on two posts):
      struts may stand in them on the substrate, on a grid along the view axes so the opening stays see-through between
      them (the offer gate's element judge measures what is left open).  Returned as one region (their tunnels over
      every layer), where `place_tips` uses the aligned grid.

    Returns ([window region | None per layer], ground region)."""
    from .repair import OPENING_CORE
    from .skeleton import KEEP_OPENING_MIN_W_MT, silhouette_openings
    from .stack import bounds_xy
    n = stack.n_layers
    bb = bounds_xy(stack)
    if bb is None:
        return [None] * n, EMPTY
    x0, y0, x1, y1 = bb
    pad = 1.0
    mw = KEEP_OPENING_MIN_W_MT * float(profile.min_trace_mm)
    c = min(1.0, max(0.0, float(OPENING_CORE)))
    win: list = [[] for _ in range(n)]
    ground: list = []
    for axis in (0, 1):
        iv = silhouette_openings(stack, profile, axis=axis, min_width=mw)
        if not iv:
            continue
        reach = [[] for _ in range(n)]                 # the intervals connected down to layer 0
        reach[0] = list(iv.get(0, []))
        for k in range(1, n):
            for a, b in iv.get(k, []):
                if any(min(b, d) > max(a, cc) for cc, d in reach[k - 1]):
                    reach[k].append((a, b))
        for k in range(n):
            for a, b in iv.get(k, []):
                on_ground = any(min(b, d) > max(a, cc) for cc, d in reach[k])
                if c < 1.0:
                    m_, h_ = 0.5 * (a + b), 0.5 * c * (b - a)
                    a, b = m_ - h_, m_ + h_
                strip = (shapely.box(a, y0 - pad, b, y1 + pad) if axis == 0 else shapely.box(x0 - pad, a, x1 + pad, b))
                (ground if on_ground else win[k]).append(strip)
    windows = [_valid(shapely.union_all(w)) if w else None for w in win]
    return windows, (_valid(shapely.union_all(ground)) if ground else EMPTY)


def _column_like(q, profile) -> bool:
    """A part the slicer prints as one drop column: compact (its turned rectangle at most `classify.PILLAR_MAX_ASPECT`
    long for its width) and no wider than one Arc prints to size (`classify.strut_max_width_mm`)."""
    from ..slicer.classify import PILLAR_MAX_ASPECT, strut_max_width_mm
    if q is None or q.is_empty:
        return False
    if 2.0 * math.sqrt(float(q.area) / math.pi) > strut_max_width_mm(profile) * (1.0 + 1e-9):
        return False
    r = q.minimum_rotated_rectangle
    xy = shapely.get_coordinates(r)
    if len(xy) < 4:
        return True
    a = math.hypot(*(xy[1] - xy[0]))
    b = math.hypot(*(xy[2] - xy[1]))
    lo, hi = min(a, b), max(a, b)
    return lo <= 0 or hi / lo <= PILLAR_MAX_ASPECT


class _Field:
    """The layers as the operator builds them: the design (`orig`), the work (`cur` = design ∪ what is added), the
    keep-out (`repair.KeepOut`), the footprint of everything at or above a layer, the strut drops per layer."""

    def __init__(self, stack: SectionStack, profile, g: dict, keep_openings: bool):
        from .repair import KeepOut
        self.stack, self.profile, self.g = stack, profile, g
        n = self.n = stack.n_layers
        self.orig = [layer_geometry(stack, k) for k in range(n)]
        self.cur = list(self.orig)
        self.keep = KeepOut(stack, profile, openings=False)
        self.windows, self.ground = openings_split(stack, profile) if keep_openings and n else ([None] * n, EMPTY)
        self.added: list = [[] for _ in range(n)]
        self.dirty: set = set()
        self.n_tips = 0                                    # tips placed in the whole run (MAX_TIPS)
        self.struts: list = [[] for _ in range(n)]        # (x, y) strut-drop centres per layer
        self._ko: dict = {}
        self._anchor: dict = {}
        self._pitch: dict = {}
        fp, run = [EMPTY] * n, EMPTY
        for k in range(n - 1, -1, -1):
            if not self.orig[k].is_empty:
                run = _valid(shapely.union(run, self.orig[k])).simplify(REACH_SIMPLIFY_MM)
            fp[k] = run
        self.fp = fp
        self._under: dict = {}

    def keep_out(self, j: int, body):
        """Where nothing may be added on layer j: `repair.KeepOut` without its openings (other bodies' gaps, kept rooms,
        G5's open space) and the see-through tunnels of the WINDOWS (`openings_split`)."""
        key = (j, body)
        if key not in self._ko:
            z = self.keep.at(j, body)
            w = self.windows[j] if 0 <= j < self.n else None
            self._ko[key] = _valid(shapely.union_all([g_ for g_ in (z, w) if g_ is not None and not g_.is_empty]))
        return self._ko[key]

    def blocked(self, j: int, body):
        """Where a strut-drop CENTRE may not be on layer j: the keep-out grown by a printed radius, the pitch round
        every strut drop already there."""
        ko = self.keep_out(j, body)
        parts = []
        if not ko.is_empty:
            parts.append(ko.buffer(self.g["r_p"], quad_segs=8))
        key = (j, len(self.struts[j]))
        if self.struts[j]:
            if key not in self._pitch:
                self._pitch[key] = MultiPoint(self.struts[j]).buffer(self.g["pitch"] * (1.0 - 1e-9), quad_segs=8)
            parts.append(self._pitch[key])
        return _valid(shapely.union_all(parts)) if parts else EMPTY

    def under(self, j: int):
        """Where a strut-drop centre may be on layer j: under the part (its footprint at or above j), a printed radius
        inside it."""
        if j not in self._under:
            self._under[j] = _valid(self.fp[j].buffer(-self.g["r_p"], quad_segs=8)) if not self.fp[j].is_empty else EMPTY
        return self._under[j]

    def anchor(self, j: int):
        """Where the LAST drop of a strut may stand on layer j + 1: its printed disc within δ of the design's material
        on layer j — material that prints traced (a wall, a fill, a floor), never a part the slicer prints as one drop
        column (a post): a strut that grew out of a post would join its section, and the column's drop would jump
        between the two (ANGLE)."""
        if j not in self._anchor:
            parts = [q for q in section_parts(self.orig[j]) if not _column_like(q, self.profile)]
            m = _valid(shapely.union_all(parts)) if parts else EMPTY
            self._anchor[j] = (_valid(m.buffer(self.g["delta_c"], quad_segs=8).buffer(-self.g["r_p"], quad_segs=8))
                               if not m.is_empty else EMPTY)
        return self._anchor[j]

    def add(self, j: int, geom) -> None:
        if geom is None or geom.is_empty:
            return
        self.added[j].append(geom)
        self.dirty.add(j)

    def flush(self) -> None:
        for j in sorted(self.dirty):
            self.cur[j] = _valid(shapely.union_all([self.orig[j]] + self.added[j]))
        self.dirty.clear()


def _vertical(F: _Field, tip, k_top: int, body) -> Optional[dict]:
    """The strut straight down from `tip` (its top drop on `k_top`) to the first layer whose material its drop stands
    on, or the substrate; None when a layer on the way is blocked (keep-out, another strut's pitch, out from under the
    part)."""
    t = Point(tip)
    cs = {}
    for j in range(k_top - 1, -1, -1):
        if not F.under(j).contains(t) or F.blocked(j, body).contains(t):
            return None
        cs[j] = (float(tip[0]), float(tip[1]))
        if j == 0:
            return {"centres": cs, "k0": 0, "on": "substrate"}
        if F.anchor(j - 1).contains(t):
            return {"centres": cs, "k0": j, "on": "part"}
    return None


def strut_path(F: _Field, tip, k_top: int, body) -> Optional[dict]:
    """The strut from `tip` (its top drop on layer `k_top`) down to what holds it: {"centres": {k: (x, y)}, "k0": its
    lowest drop's layer, "on": "substrate" | "part"} or None when no path keeps out of the keep-out and the other struts'
    pitch (module doc, step 4).  The top drop itself is the cone's (not in "centres").  Straight down unless leaning to
    the nearest material it can reach saves at least LEAN_MIN_SAVING of the strut (leaning struts gather on the part
    below and crowd each other out within the pitch)."""
    s = F.g["s"]
    t = Point(tip)
    if k_top <= 0:                                     # (a cone the part is too short for: it stands on what is there)
        return {"centres": {}, "k0": 0, "on": "part" if F.orig[0].contains(t) else "substrate"}
    if F.anchor(k_top - 1).contains(t):
        return {"centres": {}, "k0": k_top, "on": "part"}
    vert = _vertical(F, tip, k_top, body)
    reach = {k_top: t}
    R = t
    hit = None
    for j in range(k_top - 1, -1, -1):
        R = R.buffer(s, quad_segs=8)
        R = _valid(R.intersection(F.under(j)))
        bl = F.blocked(j, body)
        if not bl.is_empty:
            R = _valid(R.difference(bl))
        if R.is_empty or R.area < AREA_EPS * 1e-6:
            return vert
        R = R.simplify(REACH_SIMPLIFY_MM)
        reach[j] = R
        if j == 0:
            hit = (0, "substrate", R)
            break
        A = F.anchor(j - 1)
        if not A.is_empty and R.intersects(A):
            RA = _valid(R.intersection(A))
            if not RA.is_empty:
                hit = (j, "part", RA)
                break
    if hit is None:
        return vert
    j0, on, S = hit
    if vert is not None and (k_top - j0) > (1.0 - LEAN_MIN_SAVING) * (k_top - vert["k0"]):
        return vert
    c = shapely.ops.nearest_points(S, t)[0] if not S.contains(t) else t
    cs = {j0: (float(c.x), float(c.y))}
    for j in range(j0 + 1, k_top):
        Rj = reach[j]
        p = Point(cs[j - 1])
        q = p if Rj.contains(p) else shapely.ops.nearest_points(Rj, p)[0]
        cs[j] = (float(q.x), float(q.y))
    return {"centres": cs, "k0": j0, "on": on}


def _lean_deg(cs: dict, top_xy, k_top: int, h: float) -> float:
    pts = [cs[k] for k in sorted(cs)] + [tuple(top_xy)]
    ks = sorted(cs) + [k_top]
    worst = 90.0
    for (k0, a), (k1, b) in zip(zip(ks, pts), zip(ks[1:], pts[1:])):
        dx = math.hypot(b[0] - a[0], b[1] - a[1])
        if dx > 1e-12:
            worst = min(worst, math.degrees(math.atan2((k1 - k0) * h, dx)))
    return worst


def _try_tip(F: _Field, tip, k: int, k_low: int, body) -> Optional[dict]:
    """A strut for `tip` whose cone may reach down to layer `k_low` (the largest cone allowed), its path recorded in
    the struts' pitch; None when its axis meets the keep-out, another strut stands within the pitch, or no path."""
    r_p, pitch = F.g["r_p"], F.g["pitch"]
    axis = _disc(tip, r_p * 0.999)
    for j in range(k_low, k):
        ko = F.keep_out(j, body)
        if not ko.is_empty and ko.intersection(axis).area > AREA_EPS * 1e-6:
            return None
        if any(math.hypot(tip[0] - x, tip[1] - y) < pitch * (1.0 - 1e-9) for (x, y) in F.struts[j]):
            return None
    path = strut_path(F, tip, k_low, body)
    if path is None:
        return None
    for j, xy in path["centres"].items():
        F.struts[j].append(xy)
    for j in range(k_low, k):
        F.struts[j].append(tuple(tip))
    return path


def _hold_ceiling(F: _Field, k: int, part, body, cancel) -> dict:
    """Tips, cones and struts under one connected ceiling part on layer k (module doc, steps 2–4).  Every cone may be
    at most CONE_MAX_FACTOR × the grid's covering radius across (its path is found from the bottom of that largest
    cone, then the strut goes on straight up to its own cone); a tip no strut reaches from is replaced, where its cell
    is left, by one that keeps the pitch (`place_tips` again, TIP_ROUNDS times); what no cone reaches is left.  Returns
    {"k", "area", "tips": [...], "left": the area (mm²) no cone holds, "aligned"}."""
    g = F.g
    r_p, pitch, gc = g["r_p"], g["pitch"], g["cone_step"]
    ko_top = F.keep_out(k - 1, body)
    tip_region = _valid(part.buffer(-r_p, quad_segs=8))
    if not ko_top.is_empty:
        tip_region = _valid(tip_region.difference(ko_top.buffer(r_p, quad_segs=8)))
    aligned = not F.ground.is_empty and F.ground.intersects(part)
    cover = pitch / (math.sqrt(2.0) if aligned else math.sqrt(3.0))
    R_cap = max(CONE_MAX_FACTOR * cover, r_p)
    k_low = max(0, (k - 1) - int(math.ceil((R_cap - r_p) / gc - 1e-9))) if gc > 0 else 0
    rec = {"k": k, "area": float(part.area), "tips": [], "left": float(part.area), "aligned": aligned}
    tan_t = math.tan(math.radians(g["theta"])) if g["theta"] < 90.0 else math.inf
    z_roof = k * g["h"]
    a_drop = math.pi * r_p * r_p

    def cost(tips, d, own):
        """The material a set of tips needs, roughly (ours): each sample's cone depth (its cell's radius less its
        distance from the tip, at the cone's angle) and each strut's drop from its cone to the substrate."""
        w = float(part.area) / max(1, len(d))
        R = np.zeros(len(tips))
        np.maximum.at(R, own, d)
        cones = float(np.sum(w * np.maximum(0.0, R[own] - d))) * tan_t
        struts = float(np.sum(np.maximum(0.0, z_roof - R * tan_t))) * a_drop
        return cones + struts
    plan: list = []
    tried: list = []
    todo = place_tips(part, tip_region, pitch, aligned=aligned, cost=cost, r_cap=R_cap)
    for _round in range(TIP_ROUNDS):
        _check(cancel)
        todo = sorted(todo, key=lambda p: (round(p[1], 6), round(p[0], 6)))
        for tip in todo:
            if F.n_tips >= MAX_TIPS:
                break
            tried.append(tip)
            path = _try_tip(F, tip, k, k_low, body)
            if path is not None:
                plan.append({"tip": tip, "path": path})
                F.n_tips += 1
        held = _valid(shapely.union_all([_disc(p["tip"], R_cap) for p in plan])) if plan else EMPTY
        rest = _valid(part.difference(held)) if not held.is_empty else part
        if rest.is_empty or rest.area < 0.02 * part.area or aligned:   # (aligned: no tip off the grid lines)
            break
        # new tips where the part is left, keeping the pitch from every tip placed or tried
        reg = _valid(tip_region.intersection(rest.buffer(cover, quad_segs=8)))
        if plan or tried:
            reg = _valid(reg.difference(MultiPoint([p["tip"] for p in plan] + tried).buffer(pitch * (1.0 - 1e-9),
                                                                                            quad_segs=8)))
        todo = place_tips(rest, reg, pitch, aligned=aligned)
        if not todo:
            break
    if not plan:
        return rec
    tips = [p["tip"] for p in plan]
    cells = _cells(tips, part, g["channel"])
    held = []
    for p, cell in zip(plan, cells):
        tip = p["tip"]
        cell = _valid(cell.intersection(_disc(tip, R_cap))) if not cell.is_empty else cell
        R = min(max(_cover_radius(tip, cell), r_p), R_cap)
        k_tip = max(k_low, (k - 1) - int(math.ceil((R - r_p) / gc - 1e-9))) if gc > 0 else k_low
        cs = dict(p["path"]["centres"])
        for j in range(k_low, k_tip):                  # the strut goes on straight up to its own cone
            cs[j] = (float(tip[0]), float(tip[1]))
        for j in range(k_tip, k):                      # the cone: a disc in the cell, one cone step a layer
            r = max(r_p, R - (k - 1 - j) * gc)         # (a cone the part is too short for stands on the substrate)
            piece = _disc(tip, r)
            if r > r_p + 1e-12 and not cell.is_empty:
                piece = _valid(piece.intersection(cell)).union(_disc(tip, r_p))
            ko = F.keep_out(j, body)
            if not ko.is_empty:
                piece = _valid(piece.difference(ko))
            F.add(j, piece)
        for j, xy in cs.items():
            F.add(j, _disc(xy, r_p))
        held.append(cell)
        rec["tips"].append({"tip": (round(tip[0] * 1000.0, 1), round(tip[1] * 1000.0, 1)), "k_tip": k_tip,
                            "k0": p["path"]["k0"], "on": p["path"]["on"], "R_um": round(R * 1000.0, 1),
                            "lean_deg": round(_lean_deg(cs, tip, k_tip, g["h_col"]), 2)})
    F.flush()
    hold = _valid(shapely.union_all(held))
    if not hold.is_empty and g["channel"] > 0:        # (the channels between the cones are held by the roof itself)
        hold = _valid(hold.buffer(0.5 * g["channel"] * 1.05, join_style="mitre"))
    rec["left"] = float(_valid(part.difference(hold)).area) if not hold.is_empty else float(part.area)
    return rec


def ceilings_of(F: _Field, k: int):
    """The ceiling parts of layer k (module doc, step 1): the need (more than the slicer's allowed step past layer k − 1
    as it now stands) opened by CEILING_MIN_DROPS printed radii, with the need's fringe within two printed radii of it;
    split into connected parts and cut by the keep-out of layer k − 1."""
    g = F.g
    up, below = F.cur[k], F.cur[k - 1]
    if up.is_empty:
        return []
    d = g["delta_c"] * 0.98
    need = _valid(up.difference(below.buffer(d, quad_segs=8))) if not below.is_empty else up
    if need.is_empty or need.area < AREA_EPS * 1e-6:
        return []
    r_o = CEILING_MIN_DROPS * g["r_p"]
    big = _valid(need.buffer(-r_o, quad_segs=8).buffer(r_o, quad_segs=8))
    if big.is_empty or big.area < AREA_EPS * 1e-6:
        return []
    T = _valid(need.intersection(big.buffer(2.0 * g["r_p"], quad_segs=8)))
    out = []
    for part in section_parts(T):
        if part.area < AREA_EPS * 1e-6:
            continue
        body = F.keep.body_at(k, part)
        ko = F.keep_out(k - 1, body)
        q = _valid(part.difference(ko)) if not ko.is_empty else part
        for qq in section_parts(q):
            if qq.area >= AREA_EPS * 1e-6 and not _valid(qq.buffer(-r_o, quad_segs=8)).is_empty:
                out.append((qq, body))
    return out


def strut_support(stack: SectionStack, profile: Any, *, intent: str = "preserve", angle_deg: Optional[float] = None,
                  keep_openings: bool = True, cancel=None, **_ignored: Any) -> tuple[SectionStack, OpReport]:
    """*Angled struts* (module doc): every ceiling of `stack` held by drop columns at the critical angle or steeper,
    each ending in a cone that opens at the critical angle.  Pure (the stack is never changed), deterministic.
    ``keep_openings`` (the optimizer always passes True): the struts and cones keep out of the design's see-through
    openings, its kept rooms and other bodies' gaps (`repair.KeepOut`)."""
    g = strut_geometry(profile, stack, angle_deg)
    n = stack.n_layers
    v0 = volume_mm3(stack)
    F = _Field(stack, profile, g, keep_openings)
    recs = []
    for k in range(n - 1, 0, -1):
        _check(cancel)
        for part, body in ceilings_of(F, k):
            _check(cancel)
            recs.append(_hold_ceiling(F, k, part, body, cancel))
    secs = []
    for k in range(n):
        if F.added[k]:
            base = stack.sections[k] if stack.sections[k] is not None else EMPTY
            secs.append(_valid(shapely.union_all([base] + F.added[k])))
        else:
            secs.append(stack.sections[k])
    tips = [t for r in recs for t in r["tips"]]
    n_s = len(tips)
    leans = [t["lean_deg"] for t in tips if t["k0"] < t["k_tip"]]
    lean = min(leans) if leans else 90.0
    ang = math.floor(min(lean, 90.0) + 1e-9)
    left = [(r["k"], r["left"]) for r in recs if r["left"] > 1e-9 and r["left"] > 0.02 * r["area"]]
    new = derive(stack, sections=secs, op=OP_NAME, params={"struts": n_s, "angle_deg": g["theta"]}) if n_s else stack
    v1 = volume_mm3(new) if n_s else v0
    pct = (v1 - v0) / v0 if v0 > 0 else 0.0
    th = g["theta"]
    if n_s:
        on_sub = sum(1 for t in tips if t["on"] == "substrate")
        upright = lean >= 89.0                            # (a strut a hair off vertical is upright)
        what = (f"{n_s} upright strut{'s' if n_s != 1 else ''}" if upright else
                f"{n_s} angled strut{'s' if n_s != 1 else ''}, {ang:g}° and steeper")
        summary = (f"Held the roof with {what} (+{v1 - v0:.4g} mm³, "
                   + ("+<1%)" if 0 < pct < 0.005 else f"+{pct:.0%})"))
        details = [f"Each strut is one drop wide ({2 * g['r_p'] * 1000:.0f} µm as printed), one drop a layer, and ends "
                   f"under the roof in a cone that opens at {th:g}°; struts stand at least "
                   f"{g['pitch'] * 1000:.0f} µm apart (the printed drop + {g['clearance'] * 1000:.0f} µm clearance, "
                   "edge to edge)",
                   f"{on_sub} stand on the substrate, {n_s - on_sub} on the part itself (the nearest material below)"]
        for r in recs:
            if r["tips"]:
                rr = max(t["R_um"] for t in r["tips"])
                details.append(f"Layer {r['k']} ({(r['k'] + 0.5) * g['h'] * 1000:.0f} µm up): {len(r['tips'])} "
                               f"strut{'s' if len(r['tips']) != 1 else ''} under {r['area'] * 1e6:.0f} µm² of roof, "
                               f"cones up to {2 * rr:.0f} µm across")
        details.append("No branches: at this size a fork's wider base costs about as much material as the strut it saves "
                       "(ours)")
    else:
        summary = "Nothing to hold with struts: no roof wide enough for one, or no strut reaches it"
        details = []
    if left:
        details.append("Left as it was (the repair holds it, and says how): "
                       + "; ".join(f"layer {k}, {a * 1e6:.0f} µm² of roof no strut reaches without passing through an "
                                   "opening or too near another strut" for k, a in left[:4])
                       + (", …" if len(left) > 4 else ""))
    from .metrics import bodies
    b0 = bodies(stack)
    b1 = bodies(new) if n_s else b0
    warnings = [f"the struts join {b0} bodies into {b1}"] if b1 < b0 else []
    rep = OpReport(op=OP_NAME,
                   params={"struts": n_s, "angle_deg": th, "lean_deg": round(lean, 2), "strut_deg": round(g["strut_deg"], 2),
                           "pitch_um": round(g["pitch"] * 1000.0, 2), "printed_um": round(2 * g["r_p"] * 1000.0, 2),
                           "ceilings": sum(1 for r in recs if r["tips"]), "keep_openings": bool(keep_openings),
                           "on_substrate": sum(1 for t in tips if t["on"] == "substrate"),
                           "left_um2": round(sum(a for _, a in left) * 1e6, 1),
                           "added_ratio": round(pct, 6) if v0 > 0 else None},
                   summary=summary, details=details, added_mm3=max(0.0, v1 - v0), removed_mm3=0.0,
                   elements_before={"bodies": b0}, elements_after={"bodies": b1}, warnings=warnings)
    if n_s:
        new.meta[META_KEY] = {"struts": n_s, "lean_deg": round(lean, 2), "tips": tips[:200]}
        new.meta.setdefault("ops_summary", [])
        new.meta["ops_summary"] = list(new.meta["ops_summary"]) + [summary]
    return new, rep


def _register() -> None:
    from . import registry
    registry.register(OP_NAME, strut_support)


_register()

__all__ = ["CHAIN_NAME", "META_KEY", "OP_NAME", "ceilings_of", "place_tips", "strut_geometry", "strut_path",
           "strut_support"]
