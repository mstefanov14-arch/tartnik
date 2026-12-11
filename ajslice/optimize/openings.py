"""
ajslice.optimize.openings — the design elements kept as maintainer decided on 2026-11-03 (v1.1 fix round 3, module;
design specification, optimizer specification).

maintainer: "Items with overhangs like text can be filled in, if its an overhang like a bridge or strut, these should aim to
be preserved with support, or redesigned to make them viable and preserve design elements." — and on Benchy's stern
hole: "if it was open, it was an intentional design, if viable to print it should be preserved, if not, then it gets
filled in."

`redesign(original, profile, elements, slice_fn=…)` runs once per design and profile, before every chain (as
`elements.widen_bores` did alone in v1.1 F1), and decides each element's VIABILITY on the redesign's own slice:

* **bores** the original prints less than half open (`elements.widen_bores`, unchanged: a round bore BORE_WIDTH_MARGIN
  × the min trace wide in a column grown to a wall of BORE_WALL_LINES line widths);
* **holes** the original prints less than half open (`widen_holes`, the hole's equivalent of `widen_bores`): each layer's
  hole is widened to BORE_WIDTH_MARGIN × the min trace (more where it is narrower, smoothed so its wall never steps more
  than the slope allows, and never under the layer above's material farther than the step) and a wall of BORE_WALL_LINES
  line widths is grown around it where the part is thinner — the part grows outward, never into another part or hole;
* **spaces** (a room, a tunnel, the space under a bridge: `elements.classify_hollows`), in user/process order:
  1. *re-angle the ceiling* — until 1.8 a corbelled / pointed vault alone was judged never to close a closed hollow
     (its last gap, printed over, was called a flat ceiling: 15.3 µm at 300 / 40°, 16.1 µm at 300-LFP / 55°, ours).
     1.8 (E6, design rule; the slicer's rule since F1): that last gap is a closing, so a ceiling that already closes within
     the angle prints as designed — the space is kept as it is (``ceiling_ok0``: no FAIL of the original's own slice
     over its room), no column built.  Re-pointing a ceiling that has a bridge is not built in this version;
  2. *support it* (`support_spaces`) — columns one trace wide stand on the room's floor, outside the line of sight of
     the windows and doors that look in (`skeleton.silhouette_openings`); under the ceiling each column carries an
     island (a capital) and the walls carry corbels, all receding at ≥ θc going down from a thin seed gap (a ring
     around each island, the openings' centre lines, and short links between them).  The gap that closes under the
     ceiling is then a ring around an island: it narrows by less than one step per layer, and the slicer judges a
     hole by its outer ring — 0 FAIL at both profiles (SYNTHETIC), the room open below the capitals;
  3. *only if neither prints*: the space is filled by the chain's supports, and the line says why with a number
     (what failed, where).

A redesign that prints the element at least VIABLE_SHARE open in its own slice (or an original that does) makes it
viable: every offered candidate must keep it (the gate in `candidates.optimize`), and the repair keeps out of it
(``stack.meta["keep_open_elements"]``).  A redesign that does not help is taken back.  Units mm (contracts); µm in text.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from ..progress import poll
from ..progress import Cancelled
from . import elements as EL
from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, layer_geometry, section_parts, volume_mm3

log = logging.getLogger(__name__)

#: the step is taken this share inside the limit (as repair.SLACK / envelope.SLACK, ours [ASSUMED])
SLACK = 0.02
#: … and a space's corbels and capitals this share inside it (ours [ASSUMED]: where a crack meets an island's ring
#: the corbel's corner recedes diagonally, and along the crack's edge 2 % left a sliver past the limit long enough to
#: count — SYNTHETIC cabin at 55°; 5 % leaves only the corner point, which the check ignores as noise)
SUPPORT_SLACK = 0.05
#: a column is this × max(min trace, droplet) wide (as repair.CORE_FACTOR: one trace, ours)
CORE_FACTOR = 1.05
#: the seed gap under the ceiling is this share of the step wide on each side (ours [ASSUMED]: the ceiling over it is
#: then within half a step of material)
SEED_HALF_STEPS = 0.5
#: a column keeps this many line widths from the room's walls and from the openings' line of sight (ours [ASSUMED])
COLUMN_MARGIN_L = 0.25
#: a gap in a room's wall narrows to its pointed arch by this many steps a layer per side (ours [ASSUMED]: inside the
#: support's own step)
ARCH_STEPS = 0.9
#: more holes than this for `widen_holes` are a pattern, left to the pattern operators (ours [ASSUMED]: the coasters'
#: 337 cells took 99 s of CPU to widen one by one, and their candidates retile them anyway)
HOLE_PATTERN_MIN = 24
#: a layer with more holes than this is clipped through a cached grid of TILE_MM tiles in `widen_holes` (ours: the
#: coasters' 344 holes)
TILE_MIN_HOLES = 24
TILE_MM = 0.25
#: smoothing of a widened hole's growth between layers, in steps (ours [ASSUMED]: inside the slope)
WIDEN_SMOOTH_STEPS = 0.9
#: an island (the capital on a column under the ceiling) is this many column radii across, at least min trace / 2 +
#: 3 seed widths so the closing ring around it never reads as a hole the slicer prints over (ours [ASSUMED])
ISLAND_COLUMNS = 1.6
#: the medial axis keeps its pixels at least this share of the room's half-width from the walls (prunes the facet
#: noise of a jagged outline; ours [ASSUMED])
RIDGE_PRUNE = 0.12
#: the medial axis is simplified by this many pixels (ours)
RIDGE_SIMPLIFY_PX = 2.0
#: the raster of the medial axis has at most this many pixels (ours)
RIDGE_MAX_PX = 400_000


def step_mm(profile, dz_mm: float) -> float:
    """δ = dz / tan θc, SLACK inside the limit."""
    th = float(profile.critical_angle_deg)
    if not 0.0 < th < 90.0:
        return 0.0 if th >= 90.0 else math.inf
    return float(dz_mm) / math.tan(math.radians(th)) * (1.0 - SLACK)


def vault_prints(profile, dz_mm: float) -> tuple[bool, dict]:
    """Can a vault alone (the ceiling stepped in at ≥ θc) close a closed hollow?  1.8 (E6, design rule; the slicer's rule
    since F1, `slicer.support._closings`): yes — its last gap, narrower than the min trace, is printed over and is the
    last gap of a closing, which the trace closes by itself; only a flatter stretch of the ceiling is a bridge.  (Until
    1.8 the printed-over gap was judged a flat ceiling: a jut of min trace / 2 in one layer, which never printed.)
    Returns (prints, numbers in µm: the last gap the trace closes, the allowed step and the flat limit)."""
    from ..slicer.support import FLAT_STEP_ALLOWED
    th = float(profile.critical_angle_deg)
    L = float(dz_mm) / math.tan(math.radians(th)) if 0 < th < 90 else 0.0
    return L > 0, {"last_gap_um": round(float(profile.min_trace_mm) * 1000, 1), "step_um": round(L * 1000, 2),
                   "flat_um": round(FLAT_STEP_ALLOWED * L * 1000, 1)}


# --------------------------------------------------------------------------- #
# small geometry helpers (the repair's, so the redesign is built as the check reads it)
# --------------------------------------------------------------------------- #
def _R():
    from . import repair as R
    return R


def _largest(g):
    ps = section_parts(g)
    return max(ps, key=lambda q: q.area) if ps else EMPTY


def _inscribed_d(g) -> float:
    if g is None or g.is_empty:
        return 0.0
    return max(EL._inscribed_d(q) for q in section_parts(g))


# --------------------------------------------------------------------------- #
# holes: widened to the printable minimum, with a wall
# --------------------------------------------------------------------------- #
def _bbox_gap(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    dx = max(0.0, bx0 - ax1, ax0 - bx1)
    dy = max(0.0, by0 - ay1, ay0 - by1)
    return math.hypot(dx, dy)


def _least_distance(g, qs: list, best: float, cap: float = math.inf) -> float:
    """min(best, the least distance from g to any of qs), exact while it is below `cap` (above it: some value ≥ cap)
    — the parts nearest by their bounding boxes first, the rest skipped once their boxes are farther."""
    gb = g.bounds
    for gap, q in sorted(((_bbox_gap(gb, q.bounds), q) for q in qs), key=lambda t: t[0]):
        if gap >= best or gap >= cap:
            break
        best = min(best, float(g.distance(q)))
    return best


class _LayerIndex:
    """One layer's parts and holes (the interiors of its parts), with STR trees: what lies near a hole is found
    without walking the whole section (`widen_holes`)."""

    def __init__(self, sec) -> None:
        self.parts = section_parts(sec) if sec is not None and not sec.is_empty else []
        self.holes = [(i, Polygon(r)) for i, p in enumerate(self.parts) for r in p.interiors]
        self.ptree = shapely.STRtree(self.parts) if self.parts else None
        self.htree = shapely.STRtree([h for _, h in self.holes]) if self.holes else None

    def around(self, H, win) -> tuple[set, list, list]:
        """(host part indices, the other parts near `win`, the host's other holes near `win`) for hole region `H`: the
        host is the part with a hole over H, else the part touching H (as `widen_holes` always judged it)."""
        host: set = set()
        if self.htree is not None:
            for j in self.htree.query(H):
                i, h = self.holes[int(j)]
                if h.intersects(H):
                    host.add(i)
        if not host and self.ptree is not None:
            host = {int(i) for i in self.ptree.query(H.buffer(1e-9)) if self.parts[int(i)].buffer(1e-9).intersects(H)}
        others = [] if self.ptree is None else \
            [self.parts[int(i)] for i in sorted(self.ptree.query(win)) if int(i) not in host]
        oh = [] if self.htree is None else \
            [self.holes[int(j)][1] for j in sorted(self.htree.query(win))
             if self.holes[int(j)][0] in host and not self.holes[int(j)][1].intersects(H)]
        return host, others, oh


def widen_holes(stack: SectionStack, profile, holes: Sequence[EL.Element], *, cancel=None,
                height_um: Optional[float] = None) -> tuple[SectionStack, Optional[OpReport], dict]:
    """Every hole of `holes` (non-roofed holes of THIS stack's design) widened to BORE_WIDTH_MARGIN × the min trace with
    a wall of BORE_WALL_LINES line widths (module doc).  Only the hole itself loses material (the hole is the element
    kept); the part grows outward where its wall is thinner, never into another part or another hole.  Returns
    (stack, report or None, {id(element): info}) — info: needs_um, has_um, after_um, wall_um, room_um (the least
    distance to the next part or hole where it is under the wall), regions (k → the widened hole)."""
    R = _R()
    if not holes:
        return stack, None, {}
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    need = EL.BORE_WIDTH_MARGIN * mt
    wall = EL.BORE_WALL_LINES * L
    dz = float(stack.layer_height_mm)
    d = step_mm(profile, dz)
    n = stack.n_layers
    secs = [as_section(s) if s is not None else EMPTY for s in stack.sections]
    infos: dict = {}
    lines = []
    done = 0
    # v1.1 fix round 3 (E1 — the coasters' 337 holes took > 1 h: every hole merged every other part and hole of its
    # layer and grew the whole section, O(holes² × layers)): each hole looks only at its neighbourhood, from one index of
    # the design's layer (its parts and holes) plus what the holes kept so far changed there (their grown wall, their
    # widened hole); the whole sections are rebuilt once, at the end.  The same sets as growing hole by hole: a kept
    # hole's wall never reaches another hole (the other holes block it) nor another part (blocked half a line off)
    index: dict = {}
    mods: dict = {}                                    # k → [(host part indices, added wall, widened hole)]

    def index_of(k):
        ix = index.get(k)
        if ix is None:
            ix = index[k] = _LayerIndex(secs[k])
        return ix

    def near_mods(k, bounds):
        x0, y0, x1, y1 = bounds
        return [m for m in mods.get(k, ()) if not (m[3][2] < x0 or m[3][0] > x1 or m[3][3] < y0 or m[3][1] > y1)]

    tiles: dict = {}                                   # (k, i, j) → layer k as grown so far, clipped to that tile

    def tiled(k) -> bool:
        return len(index_of(k).holes) > TILE_MIN_HOLES

    def tile_ids(bounds):
        x0, y0, x1, y1 = bounds
        return [(i, j) for i in range(int(math.floor(x0 / TILE_MM)), int(math.floor(x1 / TILE_MM)) + 1)
                for j in range(int(math.floor(y0 / TILE_MM)), int(math.floor(y1 / TILE_MM)) + 1)]

    def tile(k, i, j):
        t = tiles.get((k, i, j))
        if t is None:
            t = tiles[(k, i, j)] = R._clip(secs[k], (i * TILE_MM, j * TILE_MM, (i + 1) * TILE_MM, (j + 1) * TILE_MM),
                                           0.0)
        return t

    def record(k, mod):
        """A kept hole's change of layer k: listed, and applied to the tiles it touches (a layer with many holes)."""
        mods.setdefault(k, []).append(mod)
        if not tiled(k):
            return
        add, cut = mod[1], mod[2]
        for i, j in tile_ids(mod[3]):
            tb = (i * TILE_MM, j * TILE_MM, (i + 1) * TILE_MM, (j + 1) * TILE_MM)
            t = tile(k, i, j)
            if add is not None and not add.is_empty:
                t = R._u([t, R._clip(add, tb, 0.0)])
            if cut is not None and not cut.is_empty:
                t = R._diff(t, cut)
            tiles[(k, i, j)] = R._clip(t, tb, 0.0)

    def current(k, bounds):
        """Layer k as grown so far, clipped to `bounds` (a layer with many holes: from its tiles, kept up to date —
        a clip of the whole perforated section, and the neighbours' walls merged into it, per hole and layer was
        most of the time)."""
        if tiled(k):
            pieces = []
            for i, j in tile_ids(bounds):
                t = tile(k, i, j)
                if not t.is_empty:
                    c = R._clip(t, bounds, 0.0)
                    if not c.is_empty:
                        pieces.append(c)
            return EMPTY if not pieces else (pieces[0] if len(pieces) == 1 else R._u(pieces))
        g = R._clip(secs[k], bounds, 0.0)
        ms = near_mods(k, bounds)
        if ms:
            adds = [m[1] for m in ms if m[1] is not None and not m[1].is_empty]
            if adds:
                g = R._u([g] + adds)
            cuts = [m[2] for m in ms if m[2] is not None and not m[2].is_empty]
            if cuts:
                g = R._diff(g, R._u(cuts))
            g = R._clip(g, bounds, 0.0)
        return g
    for e in holes:
        if cancel is not None and hasattr(cancel, "check"):
            cancel.check()
        ks = sorted(e.regions)
        w = {k: _inscribed_d(e.regions[k]) for k in ks}
        g = {k: max(0.0, 0.5 * (need - w[k])) for k in ks}
        for _ in range(2):                             # smooth: a neighbour layer never needs more than a step less
            for i in range(1, len(ks)):
                g[ks[i]] = max(g[ks[i]], g[ks[i - 1]] - WIDEN_SMOOTH_STEPS * d)
            for i in range(len(ks) - 2, -1, -1):
                g[ks[i]] = max(g[ks[i]], g[ks[i + 1]] - WIDEN_SMOOTH_STEPS * d)
        reach = max(g.values()) + wall + 2.0 * L
        box = shapely.box(*e.regions[ks[len(ks) // 2]].bounds).buffer(reach, join_style=2)
        # what the next layer's widening reads of this one: only near the hole (its widest reach + 2 steps)
        hb = np.array([e.regions[k].bounds for k in ks])
        vbox = shapely.box(float(hb[:, 0].min()), float(hb[:, 1].min()), float(hb[:, 2].max()),
                           float(hb[:, 3].max())).buffer(max(g.values()) + 2.0 * d, join_style=2)
        vb = vbox.bounds
        new_holes: dict = {}
        rings: dict = {}
        hosts: dict = {}
        room = math.inf                                # the widened hole to the next hole or part
        web = math.inf                                 # the hole as designed to the next hole or part
        above_void = None
        for i_k, k in enumerate(sorted(ks, reverse=True)):   # top-down: never under the layer above's material past a step
            poll()  # a stop point per unit: the user's stop only
            if i_k and i_k % 16 == 0 and cancel is not None and hasattr(cancel, "check"):
                cancel.check()
            H = e.regions[k]
            if room < mt:                              # blocked already (the room is a least distance): the rest
                win = shapely.box(*H.bounds).buffer(wall + 0.75 * L, join_style=2)  # only for the web it reports
                host, others, other_holes = index_of(k).around(H, win)
                ms = near_mods(k, win.bounds)
                near = [R._clip(q, win.bounds, 2.5 * L) for q in others]
                near += [m[1] for m in ms if not (m[0] & host) and m[1] is not None and not m[1].is_empty]
                near += other_holes + [m[2] for m in ms if (m[0] & host) and not m[2].intersects(H)]
                near = [q for q in near if not q.is_empty]
                if near:
                    web = _least_distance(H, near, web)
                continue
            Hn = H.buffer(g[k], quad_segs=8) if g[k] > 0 else H
            if k + 1 < n and g[k] > 0:                 # (nothing widened: the hole as it is)
                av = above_void if above_void is not None else R._diff(vbox, current(k + 1, vb))
                Hn = R._u([H, Hn.intersection(av.buffer(0.98 * d, quad_segs=8))])
            new_holes[k] = Hn
            # what lies farther than the wall + half a line from the widened hole neither cuts its wall ring (others
            # block it half a line off) nor comes closer than the wall (`room` is only said below it)
            win = shapely.box(*Hn.bounds).buffer(wall + 0.75 * L, join_style=2)
            host, others, other_holes = index_of(k).around(H, win)
            hosts[k] = host
            pad = 2.5 * L
            others = [R._clip(q, win.bounds, pad) for q in others]
            ms = near_mods(k, win.bounds)
            others += [m[1] for m in ms if not (m[0] & host) and m[1] is not None and not m[1].is_empty]
            others = [q for q in others if not q.is_empty]
            other_holes = other_holes + [m[2] for m in ms if (m[0] & host) and not m[2].intersects(H)]
            ring = Hn.buffer(wall, quad_segs=8).difference(Hn)
            near = [q for q in others] + other_holes
            if near:                                   # (the distance to a union is the least distance to its parts)
                room = _least_distance(Hn, near, room, cap=wall)     # (said only below the wall)
                web = _least_distance(H, near, web)
                rx0, ry0, rx1, ry1 = ring.bounds if not ring.is_empty else (0.0, 0.0, -1.0, -1.0)
                pad_b = 0.5 * L
                cut = [q.buffer(0.5 * L, quad_segs=8) for q in others
                       if not (q.bounds[2] < rx0 - pad_b or q.bounds[0] > rx1 + pad_b
                               or q.bounds[3] < ry0 - pad_b or q.bounds[1] > ry1 + pad_b)]
                cut += [q for q in other_holes
                        if not (q.bounds[2] < rx0 or q.bounds[0] > rx1 or q.bounds[3] < ry0 or q.bounds[1] > ry1)]
                if cut:
                    ring = ring.difference(R._u(cut))
            rings[k] = ring
            rv = R._clip(ring, vb, 0.0)
            loc = (R._u([current(k, vb), rv]) if not rv.is_empty else current(k, vb)).difference(Hn)
            above_void = R._diff(vbox, R._clip(as_section(loc), vb, 0.0))
        if room >= mt:                                 # kept: bottom-up, the grown wall stands on the layer below
            for k in ks:                               # within a step, so the growth never juts (a flat overhang of
                ring = rings[k]                        # its own)
                if k > 0 and not ring.is_empty:
                    rb = shapely.box(*ring.bounds).buffer(d, join_style=2).bounds
                    under = current(k - 1, rb).buffer(0.98 * d, quad_segs=8)
                    ring = as_section(ring.intersection(under)) if not under.is_empty else EMPTY
                record(k, (hosts[k], ring, new_holes[k], shapely.box(*new_holes[k].union(ring).bounds).bounds
                           if ring is not None and not ring.is_empty else new_holes[k].bounds))
        w0 = max(w.values()) if w else e.width_mm
        w1 = max(_inscribed_d(h) for h in new_holes.values())
        x, y = (round(v * 1000.0) + 0 for v in e.where_mm)
        info = {"needs_um": round(need * 1000, 1), "has_um": round(e.width_mm * 1000, 1),
                "after_um": round(max(w1, e.width_mm) * 1000, 1), "wall_um": round(wall * 1000, 1),
                "room_um": (round(room * 1000, 1) if room < wall else None), "regions": new_holes}
        infos[id(e)] = info
        if room < mt:                                  # it would merge with the next hole or part (the web between
            info["blocked"] = True                     # them is the design's): left as it is — not viable here
            info.pop("regions", None)
            info.pop("after_um", None)                 # (nothing widened: its widening stops where it is blocked)
            info["room_um"] = round(web * 1000, 1)
            info["why"] = (f"needs ≥ {need * 1000:.0f} µm with a {wall * 1000:.0f} µm wall, has "
                           f"{e.width_mm * 1000:.0f} µm and only {web * 1000:.0f} µm of material to the next hole or "
                           f"part (a wider hole would join them)")
            if height_um and e.width_mm > 0 and web > 0:   # the size at which it prints open with a web of one trace
                sc = max(need / e.width_mm, mt / web)
                info["stays_open_at_um"] = float(math.ceil(height_um * sc / 10.0) * 10.0)
            continue
        done += 1
        lines.append(f"Hole near ({x:.0f}, {y:.0f}) µm, layers {e.k0}–{e.k1}: {w0 * 1000:.0f} → {w1 * 1000:.0f} µm "
                     f"across, a wall of ≥ {wall * 1000:.0f} µm (one printed line)"
                     + (f" — only {room * 1000:.0f} µm to the next part or hole there" if room < wall else ""))
    if not done:
        return stack, None, infos
    for k, ms in mods.items():                         # the whole layers, grown once
        adds = [m[1] for m in ms if m[1] is not None and not m[1].is_empty]
        cuts = [m[2] for m in ms if m[2] is not None and not m[2].is_empty]
        g_ = R._u([secs[k]] + adds) if adds else secs[k]
        secs[k] = as_section(g_.difference(R._u(cuts))) if cuts else as_section(g_)
    new = derive(stack, sections=secs, op="widen_holes", params={"holes": done})
    v0, v1 = volume_mm3(stack), volume_mm3(new)
    rep = OpReport(op="widen_holes",
                   params={"holes": done, "min_hole_um": round(need * 1000, 1), "wall_um": round(wall * 1000, 1)},
                   summary=(f"Opened {done} hole{'s' if done != 1 else ''} the slicer printed mostly closed: each at "
                            f"least {need * 1000:.0f} µm across with a wall of one printed line "
                            f"({'+' if v1 >= v0 else ''}{v1 - v0:.3g} mm³)"),
                   details=lines, added_mm3=max(0.0, v1 - v0), removed_mm3=max(0.0, v0 - v1),
                   elements_before={}, elements_after={"holes widened": done}, warnings=[])
    new.meta.setdefault("ops_summary", [])
    new.meta["ops_summary"] = list(new.meta["ops_summary"]) + [rep.summary]
    return new, rep, infos


# --------------------------------------------------------------------------- #
# spaces: the ceiling held by columns with corbelled capitals (islands)
# --------------------------------------------------------------------------- #
def _sight_lines(stack: SectionStack, profile, k_lo: int, k_hi: int) -> dict:
    """{k: [(axis, lo, hi), …]} — the front / side see-through openings on layers k_lo..k_hi as pointed arches
    (`skeleton.silhouette_openings`, the strips G1 and the repair stay out of)."""
    try:
        from .skeleton import KEEP_OPENING_MIN_W_MT, silhouette_openings
    except Exception:                                  # pragma: no cover - J's module not in this build
        return {}
    mt = float(profile.min_trace_mm)
    out: dict = {}
    for axis in (0, 1):
        try:
            ivs = silhouette_openings(stack, profile, axis=axis, min_width=KEEP_OPENING_MIN_W_MT * mt)
        except Cancelled:                              # a budget stop is never swallowed here
            raise
        except Exception:
            log.debug("openings: silhouette_openings failed", exc_info=True)
            continue
        for k, iv in ivs.items():
            if k_lo <= k <= k_hi:
                out.setdefault(int(k), []).extend((axis, float(a_), float(b_)) for a_, b_ in iv)
    return out


def _strip_geom(strips: list, bounds: tuple, pad: float):
    x0, y0, x1, y1 = bounds
    gs = []
    for axis, a, b in strips:
        gs.append(shapely.box(a, y0 - pad, b, y1 + pad) if axis == 0 else shapely.box(x0 - pad, a, x1 + pad, b))
    return as_section(shapely.union_all(gs)) if gs else EMPTY


def _skeleton(F, px: float):
    """(ridge, points, dist): the medial axis of `F` as line segments between neighbouring pixels of a raster of
    `px` (coarser for a large room: at most RIDGE_MAX_PX pixels), pruned near the walls (RIDGE_PRUNE); its pixel
    centres (N × 2, mm) and their distance to the wall (mm).  (None, [], []) when it has no ridge."""
    from skimage.morphology import medial_axis
    x0, y0, x1, y1 = F.bounds
    px = max(px, math.sqrt(max((x1 - x0) * (y1 - y0), 1e-12) / RIDGE_MAX_PX))
    nx, ny = int(math.ceil((x1 - x0) / px)) + 2, int(math.ceil((y1 - y0) / px)) + 2
    xs = x0 - px + (np.arange(nx) + 0.5) * px
    ys = y0 - px + (np.arange(ny) + 0.5) * px
    X, Y = np.meshgrid(xs, ys)
    mask = shapely.contains_xy(F, X, Y)
    if mask.sum() < 9:
        return None, np.zeros((0, 2)), np.zeros(0)
    # v1.1 (F9's finding): seeded — skimage breaks pixel ties at random (rng=None seeds from the OS), which moved the
    # ridge, the column sites and so the room's viability from run to run (Benchy 580: 0 or 1 candidate)
    sk, dist = medial_axis(mask, return_distance=True, rng=0)
    dmax = float(dist.max())
    keep = sk & (dist >= max(2.0, RIDGE_PRUNE * dmax))
    iy, ix = np.nonzero(keep)
    if not len(ix):
        return None, np.zeros((0, 2)), np.zeros(0)
    on = set(zip(iy.tolist(), ix.tolist()))
    segs = []
    for r, c in on:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if (r + dr, c + dc) in on:
                segs.append(((xs[c], ys[r]), (xs[c + dc], ys[r + dr])))
    pts = np.column_stack([xs[ix], ys[iy]])
    if segs:                                           # straight polylines: a pixel chain zig-zags by half a pixel,
        ridge = shapely.line_merge(shapely.MultiLineString(segs))      # which serrates the corbel front past the
        ridge = shapely.simplify(ridge, RIDGE_SIMPLIFY_PX * px, preserve_topology=False)   # step (SYNTHETIC, ours)
    else:
        ridge = shapely.MultiPoint(pts)
    return ridge, pts, dist[iy, ix] * px


def _junctions(ridge) -> np.ndarray:
    """The points where three or more lines of the ridge meet (N × 2, mm)."""
    if ridge is None or ridge.geom_type not in ("LineString", "MultiLineString"):
        return np.zeros((0, 2))
    ends: dict = {}
    for ln in getattr(ridge, "geoms", [ridge]):
        cs = list(ln.coords)
        for q in (cs[0], cs[-1]):
            key = (round(q[0], 7), round(q[1], 7))
            ends[key] = ends.get(key, 0) + 1
    pts = [k for k, v in ends.items() if v >= 3]
    return np.array(pts, dtype=float) if pts else np.zeros((0, 2))


def _dist_to(part, pts: np.ndarray) -> np.ndarray:
    return np.asarray(shapely.distance(shapely.points(pts), part.boundary), dtype=float)


def _merge_strips(strips: list) -> list:
    """The per-layer strips (axis, lo, hi) of the openings merged into one (axis, lo, hi) per opening: overlapping
    intervals of the same axis are one opening's arch at its layers."""
    out: list = []
    for ax, lo, hi in sorted(strips):
        if out and out[-1][0] == ax and lo <= out[-1][2]:
            out[-1] = (ax, out[-1][1], max(out[-1][2], hi))
        else:
            out.append((ax, lo, hi))
    return out


def _sites(region, F, pitch: float, cap: int) -> list:
    """Column sites on a square grid of `pitch` inside `region` (centred on F); at least one (the point of `region`
    farthest from its edge) when `region` is not empty."""
    if region is None or region.is_empty:
        return []
    cx, cy = F.centroid.x, F.centroid.y
    x0, y0, x1, y1 = region.bounds
    for _ in range(6):
        xs = np.arange(cx - math.ceil((cx - x0) / pitch) * pitch, x1 + 1e-12, pitch)
        ys = np.arange(cy - math.ceil((cy - y0) / pitch) * pitch, y1 + 1e-12, pitch)
        pts = [Point(float(x), float(y)) for x in xs for y in ys]
        pts = [p for p in pts if region.contains(p)]
        if len(pts) <= cap:
            break
        pitch *= 1.4
    if not pts:
        out = []
        for q in sorted(section_parts(region), key=lambda q: -q.area)[:cap]:
            try:
                c = shapely.get_point(shapely.maximum_inscribed_circle(q, tolerance=max(1e-7, math.sqrt(q.area) / 200)), 0)
            except Exception:
                c = q.representative_point()
            out.append(Point(float(c.x), float(c.y)))
        pts = out
    return pts


def _cells(F, band):
    return [q for q in section_parts(as_section(F.difference(band))) if q.area > 0]


def _seed_gap(F, inner, keep_out_c, *, s: float, r_col: float, mt: float, prefer_out: bool = True,
              strips: Sequence = (), link: bool = False):
    """(band, sites, in_sight): the seed gap under the ceiling (half-width `s`) and the columns' sites, per part of the
    room's top `F`.

    The crack is the room's medial axis — the vault's own ridge: every point's distance to it grows toward its own
    wall, so every corbel recedes straight toward its wall at the step and nothing is left hanging between them (a
    crack along the openings' centre lines, or a link from an island off the ridge, left ridges of material far from
    the walls, each ending as a strut — SYNTHETIC cabin, ours).  One small island on one column sits on the ridge, with
    a ring around it: the gap that closes under the ceiling must ring an island, or the slicer prints over it (module
    doc).  With `prefer_out` the column stands outside the openings' line of sight (`keep_out_c`) where the ridge
    leaves room, else where it blocks the fewest of them (`strips`, one geometry per opening); `in_sight` counts the
    columns that could not stand outside.  A cell of material no wall holds (an orphan: it would end as a strut) is
    joined to a neighbour."""
    bands, sites = [], []
    in_sight = 0
    ok_out = as_section(inner.difference(keep_out_c)) if not keep_out_c.is_empty else inner
    a_isl = max(ISLAND_COLUMNS * r_col, 0.5 * mt + 3.0 * s)
    for part in section_parts(F):
        ridge, rpts, rdist = _skeleton(part, max(0.5 * s, 1e-4))
        band = as_section(ridge.buffer(s, quad_segs=8).intersection(part)) if ridge is not None else EMPTY
        # an island sits on a junction of the ridge or two island radii from one: a ring next to a junction left the
        # corbel between them receding past the step along a crack (SYNTHETIC cabin, ours)
        junc = _junctions(ridge)
        if len(rpts) and len(junc):
            dj = np.min(np.hypot(rpts[:, None, 0] - junc[None, :, 0], rpts[:, None, 1] - junc[None, :, 1]), axis=1)
            near = (dj > 0.25 * s) & (dj < 2.0 * a_isl)
            rpts, rdist = np.vstack([rpts[~near], junc]), np.concatenate([rdist[~near], _dist_to(part, junc)])
        c = None
        linked = False
        if link:                                       # off the ridge, out of every line of sight, linked to the ridge
            region = as_section(ok_out.intersection(part))
            if region.is_empty or ridge is None or keep_out_c.is_empty:
                continue
            c = _sites(region, part, 1e9, 1)[0]
            linked = True
        regions = () if link else ((ok_out, 0), (inner, 1)) if prefer_out else ((inner, 0),)
        for region, flag in regions:
            region = as_section(region.intersection(part))
            if region.is_empty or not len(rpts):
                continue
            inside = shapely.contains_xy(region, rpts[:, 0], rpts[:, 1])
            if inside.any():
                score = np.where(inside, rdist, -1.0)
                if flag and strips:                    # in sight: where it blocks the fewest openings
                    blocked = sum(shapely.contains_xy(g, rpts[:, 0], rpts[:, 1]).astype(float) for g in strips)
                    score = np.where(inside, rdist - 1e3 * blocked, -1e9)
                i = int(np.argmax(score))
                c = Point(float(rpts[i, 0]), float(rpts[i, 1]))
                in_sight += flag if prefer_out else int(not keep_out_c.is_empty and keep_out_c.contains(c))
                break
        if c is None:                                  # no ridge with room for a column: the widest point
            region = as_section(inner.intersection(part))
            if region.is_empty:
                continue
            c = _sites(region, part, 1e9, 1)[0]
            in_sight += int(not keep_out_c.is_empty and keep_out_c.contains(c))
        a = min(a_isl, float(c.distance(part.boundary)) - 2.0 * s)
        if a < r_col + s:
            continue
        disc = c.buffer(a, quad_segs=24)
        seeds = [disc.exterior]
        if ridge is not None:
            band = as_section(band.difference(disc.buffer(-s, quad_segs=16)))
            if linked and disc.buffer(2.0 * s).disjoint(ridge):
                seg = shapely.shortest_line(disc.exterior, ridge)
                if seg is not None and not seg.is_empty and seg.length > 0:
                    seeds.append(seg)
        band = as_section(shapely.union_all([band, shapely.union_all(seeds).buffer(s, quad_segs=8)]).intersection(part))
        rim = part.boundary.buffer(2.0 * s, quad_segs=4)
        for _ in range(12):                            # orphan cells: joined to a neighbour
            cells = _cells(part, band)
            loose = [q for q in cells if not q.intersects(rim) and not q.contains(c)]
            if not loose:
                break
            q = max(loose, key=lambda g: g.area)
            nbs = [o for o in cells if o is not q and o.distance(q) <= 2.5 * s]
            if not nbs:
                break
            nb = max(nbs, key=lambda o: o.buffer(2.5 * s).intersection(q.buffer(2.5 * s)).area)
            shared = band.intersection(q.buffer(2.5 * s)).intersection(nb.buffer(2.5 * s))
            band = as_section(band.difference(shared.buffer(s, quad_segs=8)))
        bands.append(band)
        sites.append(c)
    return (as_section(shapely.union_all(bands)) if bands else EMPTY), sites, in_sight


#: rounds of the standard repair on a room's slice for the spots a support variant leaves (0: those spots are left to
#: the chain's own repair, the room's keep-out lifted around them — ours)
LOCAL_REPAIR_ROUNDS = 0
#: a support that leaves at most this many spots over the room is kept: the chain's repair supports them (ours
#: [ASSUMED]; the gate still measures what each candidate keeps of the room)
MAX_ROOM_SPOTS = 8
#: the strut fallback catches only what lies past this share of the check's limit (ours [ASSUMED])
REM_LIMIT = 0.99
#: the ways to hold a space's ceiling, tried in order (name, column outside the line of sight, sight strips cut out,
#: column off the ridge linked to it)
SUPPORT_VARIANTS = (("a column beside the line of sight, linked to the ridge", True, True, True),
                    ("columns outside the line of sight", True, True, False),
                    ("columns, line of sight kept by the arches", True, False, False),
                    ("one column on the room's ridge", False, False, False))


def _hang(stack: SectionStack, profile, e: EL.Element, F, band, sites, sight_k: dict, *, d: float, s: float,
          eps: float, w_core: float, cancel=None, meta_out: Optional[dict] = None,
          views0: Optional[list] = None) -> dict:
    """{k: material added} for space `e`: under the ceiling everything but the seed gap `band`; going down, each layer
    gains the layer above eroded by the step inside the room (the corbels and the capitals recede at θc), the columns
    at `sites`, and a strut straight down one trace wide under what the erosion cannot hold (as `repair._support`); the
    openings' sight strips of `sight_k` are kept out; holes the slicer prints over are drawn as printed."""
    R = _R()
    meta_out = {} if meta_out is None else meta_out
    mt, dd = float(profile.min_trace_mm), float(profile.droplet_mm)
    r_col = 0.5 * w_core
    k1, kf = e.k1, min(e.room)
    L = float(profile.line_width_mm)
    cols = shapely.union_all([c.buffer(r_col, quad_segs=16) for c in sites])
    adds: dict = {}
    top = R._real(R._diff(F, band), eps)
    zone = _wall_ring(stack, e, F, L)                  # the room's walls where the hollow starts
    box = shapely.box(*F.bounds).buffer(w_core + 4.0 * d + L, join_style=2)
    if not zone.is_empty:
        box = shapely.box(*shapely.union_all([box, zone]).bounds)
    # every window and door of the room becomes a pointed arch in its wall: its shoulders are filled, so the lintel
    # and the room's corbels stand on them (the chain's supports would fill the gap under a flat lintel)
    arches, arch_adds, n_open = _room_arches(stack, e, F, zone, d, eps)
    meta_out["arches"], meta_out["openings"] = arches, n_open

    printed: dict = {}

    def design_k(k):
        g = R._clip(layer_geometry(stack, k), box.bounds, 0.0)
        if views0 is not None and 0 <= k < len(views0) and views0[k] is not None and not views0[k].is_empty:
            # as the slicer prints it: a thin part widened to one trace — drawn so (it is printed so anyway), or the
            # support next to it would merge with it, the slicer would stop widening it, and what held a corbel goes
            wide = R._real(R._diff(R._clip(views0[k], box.bounds, 0.0), g), eps)
            rk = e.room.get(k)
            # only inside the room: a widened wall's outer face is not ours, and drawn as material it would stand on
            # nothing (Benchy at 300: the cabin's front wall, a 26 µm flat jut at layer 86 outside the room)
            wide = R._real(wide.intersection(rk), eps) if rk is not None else EMPTY
            if not wide.is_empty:
                printed[k] = wide
                g = R._u([g, wide])
        fill = arch_adds.get(k)
        return g if fill is None or fill.is_empty else R._u([g, fill])
    cur = R._u([design_k(k1), top])
    view = R.solid_view(cur, mt, near=F)
    adds[k1] = R._u([top, R._diff(view, cur).intersection(F)])
    curtain = EMPTY
    for j in range(k1 - 1, kf - 1, -1):
        poll()  # a stop point per unit: the user's stop only
        if (k1 - j) % 8 == 0 and cancel is not None and hasattr(cancel, "check"):
            cancel.check()
        Rj = e.room.get(j)
        if Rj is None or Rj.is_empty:
            break
        above = view
        below = design_k(j)
        er = above.buffer(-d, quad_segs=R.QUAD).intersection(Rj)
        down = R._diff(curtain, below)
        colj = cols.intersection(Rj)
        held = R._u([below, er, down, colj])
        over = above.intersection(Rj)
        # what the layer below cannot hold within the check's own limit (a sliver inside the slack is held: a strut
        # one trace wide from it would bridge an island's ring, and the slicer would print over the gap)
        rem = R._real(R._diff(over, held.buffer(REM_LIMIT * d / (1.0 - SUPPORT_SLACK), quad_segs=R.QUAD)), eps)
        rem = R._not_noise(rem, dd, above.boundary)
        resid = EMPTY
        if not rem.is_empty:                           # too thin for the slope: a strut straight down, one trace wide
            resid = R._diff(R._at_least(rem, w_core), below).intersection(Rj)
            if not resid.is_empty:                     # … joined to a wall it stands next to (a buttress): a strut
                wall = R._diff(below, Rj)              # that touches the wall on some layers only is a drop column
                parts = []                             # whose centre jumps (an ANGLE flag)
                for q in section_parts(resid):
                    gap = float(q.distance(wall)) if not wall.is_empty else math.inf
                    if 0.0 < gap < L:                  # a narrow bridge along the shortest way to the wall
                        seg = shapely.shortest_line(q, wall)
                        q = q.union(seg.buffer(0.5 * w_core, quad_segs=4).intersection(Rj.buffer(eps)))
                    parts.append(q)
                resid = R._u(parts)
        curtain = R._real(R._u([down, resid]), eps)
        add = R._real(R._diff(R._u([er, curtain]), below), eps)
        kj = _strip_geom(sight_k.get(j, []), F.bounds, 1.0)
        if not kj.is_empty and not add.is_empty:       # the openings' line of sight stays open (its arch widens by
            add = R._real(R._diff(add, kj), eps)       # less than a step a layer, so what is above stays held)
            curtain = R._real(R._diff(curtain, kj), eps)
        add = R._u([add, R._diff(colj, below)])
        if not add.is_empty:                           # (never outside the room: a door's or a window's gap is the
            add = R._real(R._no_thin(below, add, mt, w_core, None, eps).intersection(Rj), eps)   # opening's own)
        cur = R._u([below, add])
        view = R.solid_view(cur, mt, near=Rj)
        filled = R._diff(view, cur).intersection(Rj)   # holes the slicer prints over: drawn as printed
        adds[j] = R._u([add, filled])
    for k, g in list(arch_adds.items()) + list(printed.items()):   # the arches' fill and the parts drawn as
        adds[k] = R._u([adds.get(k, EMPTY), g])                        # printed are the redesign's too
    return adds


def _clear_socket(e: EL.Element, F, d: float, s: float) -> dict:
    """{k: material} that keeps socket `e` clear under a pointed roof: top-down from its ridge (the footprint eroded
    to a seed gap of 2 s), each layer's opening at most one step d a side wider than the one above."""
    r_in = 0.5 * _inscribed_d(F)
    ridge = as_section(F.buffer(-max(0.0, r_in - s), quad_segs=8)) if r_in > s else F
    if ridge.is_empty:
        ridge = as_section(F.representative_point().buffer(s, quad_segs=8))
    k1 = max(e.room)
    adds: dict = {}
    for k in sorted(e.room):
        rk = e.room[k]
        if rk is None or rk.is_empty:
            continue
        open_k = ridge.buffer((k1 - k) * d, quad_segs=8) if k < k1 else ridge
        add = as_section(rk.difference(open_k))
        if not add.is_empty:
            adds[k] = add
    return adds


def _layer_runs(ks) -> list:
    """Sorted layer numbers as runs [[first, last], …] (v1.1 F9)."""
    out: list = []
    for k in sorted({int(k) for k in ks}):
        if out and k == out[-1][1] + 1:
            out[-1][1] = k
        else:
            out.append([k, k])
    return out


def _clear_why(fails: list, share: float, profile, allowed_mm: float) -> str:
    """Why the clear socket does not print, in plain words with its numbers."""
    if not fails:
        return f"kept clear it keeps only {100 * share:.0f} % of it open in print"
    fails = sorted(fails, key=lambda f: f.k)
    f = fails[0]
    n = len({g.k for g in fails})
    at = f"layer {f.k}" if n == 1 else f"layers {fails[0].k}–{fails[-1].k}"
    if f.code == "SUPPORT" and f.reach_um:
        what = (f"its pointed roof ends in a gap the slicer prints over: a {f.reach_um:.0f} µm flat jut at layer {f.k} "
                f"where {allowed_mm * 1000:.1f} µm a layer is allowed")
    else:
        what = f"{'a thin pillar leans' if f.code == 'ANGLE' else f.code.lower()} at layer {f.k}"
    return what + ("" if n == 1 else f" (it fails at {at})")


def _fails_why(fails: list, profile, allowed_mm: float) -> str:
    """Why a room's support does not print, with its numbers: how many spots still fail (and how many the chain's
    repair may take), the first one and what is wrong there."""
    fails = sorted(fails, key=lambda f: f.k)
    f = fails[0]
    n = len(fails)
    if f.code == "ANGLE":
        what = f"a thin pillar there leans past {float(profile.critical_angle_deg):.0f}°"
    elif f.reach_um:
        what = f"a {f.reach_um:.0f} µm jut where {allowed_mm * 1000:.1f} µm a layer is allowed"
    else:
        what = f"{f.code.lower()} there"
    where = f"at layer {f.k}" if n == 1 else f"at {n} spots from layer {f.k}"
    tail = f"; the repair may take at most {MAX_ROOM_SPOTS}" if n > MAX_ROOM_SPOTS else ""
    return f"its support still fails {where} ({what}{tail})"


def _room_arches(stack: SectionStack, e: EL.Element, F, zone, d: float, eps: float) -> tuple[dict, dict, int]:
    """({k: arch}, {k: fill}, n openings): every gap in the room's walls (a window, a door — see-through or not) made a
    pointed arch: top-down its open span along the wall narrows to a point under the lintel, widening by at most
    ARCH_STEPS × the step a layer per side going down, through the whole wall; `fill` is the gap outside the arch (its
    shoulders), so the lintel stands on it (the chain's supports would otherwise fill the gap under a flat lintel)."""
    R = _R()
    if zone is None or zone.is_empty:
        return {}, {}, 0
    a, _b = e.span
    k0 = e.k0
    nodes = []                                         # (k, gap part)
    Fp = F.buffer(2.0 * eps, quad_segs=4)
    zb = zone.bounds
    for k in range(a, k0):
        g = R._clip(layer_geometry(stack, k), zb, 0.0)
        # the gap only within this layer's walls (their convex hull): the zone is the walls where the hollow starts,
        # and a wall thinner here than there leaves a strip of air outside it that is no window (Benchy at 300: the
        # cabin's front wall under its wider roof, filled as a window's shoulders — a 26 µm flat jut at layer 86)
        walls = [q for q in section_parts(g) if q.intersects(Fp)]
        zk = zone.intersection(shapely.union_all(walls).convex_hull) if walls else EMPTY
        gaps = R._diff(zk, g)
        for q in section_parts(gaps):
            if q.area <= eps * eps or q.distance(F) > 1e-6:
                continue
            nodes.append((k, q))
    if not nodes:
        return {}, {}, 0
    uf = EL._UF(len(nodes))
    by_k: dict = {}
    for i, (k, q) in enumerate(nodes):
        by_k.setdefault(k, []).append(i)
    for i, (k, q) in enumerate(nodes):
        for j in by_k.get(k + 1, []):
            if nodes[j][1].intersects(q) and nodes[j][1].intersection(q).area > eps * eps:
                uf.union(i, j)
    comps: dict = {}
    for i in range(len(nodes)):
        comps.setdefault(uf.find(i), []).append(i)
    arches: dict = {}
    fills: dict = {}
    step = ARCH_STEPS * d
    n_open = 0
    Fx = F.exterior if F.geom_type == "Polygon" else _largest(F).exterior
    for members in comps.values():
        layers: dict = {}
        for i in members:
            k, q = nodes[i]
            layers.setdefault(k, []).append(q)
        layers = {k: as_section(shapely.union_all(v)) for k, v in layers.items()}
        ks = sorted(layers, reverse=True)
        top = layers[ks[0]]
        # the wall's direction there: the room's outline nearest the gap
        c = top.centroid
        t = Fx.project(c)
        p0_, p1_ = Fx.interpolate(max(0.0, t - 1e-3)), Fx.interpolate(min(Fx.length, t + 1e-3))
        u = np.array([p1_.x - p0_.x, p1_.y - p0_.y])
        nu = float(np.hypot(*u))
        if nu <= 0:
            continue
        u = u / nu
        n_open += 1
        cur = None
        for k in ks:                                   # top-down, as `skeleton.silhouette_openings` for one gap
            q = layers[k]
            proj = shapely.get_coordinates(q) @ u
            lo, hi = float(proj.min()), float(proj.max())
            if cur is None:
                m = 0.5 * (lo + hi)
                cur = (max(lo, m - 0.5 * step), min(hi, m + 0.5 * step))
            else:
                cur = (max(lo, cur[0] - step), min(hi, cur[1] + step))
            if cur[1] <= cur[0]:
                cur = None
                continue
            span = 4.0 * (q.bounds[2] - q.bounds[0] + q.bounds[3] - q.bounds[1]) + 1.0
            nrm = np.array([-u[1], u[0]])
            o = np.array([c.x, c.y])
            base = o + u * (cur[0] - float(o @ u))
            pts = [base - nrm * span, base + nrm * span, base + nrm * span + u * (cur[1] - cur[0]),
                   base - nrm * span + u * (cur[1] - cur[0])]
            arch = as_section(q.intersection(Polygon(pts)))
            fill = R._real(R._diff(q, arch), eps)
            arches[k] = R._u([arches.get(k, EMPTY), arch])
            if not fill.is_empty:
                fills[k] = R._u([fills.get(k, EMPTY), fill])
    return arches, fills, n_open


def _wall_ring(stack: SectionStack, e: EL.Element, F, L: float):
    """The room's walls where the hollow starts: the part around it out to its outer outline, at most 3 line widths
    out from the room (a wall merged with a bigger part)."""
    k = e.k0
    g = layer_geometry(stack, k) if 0 <= k < stack.n_layers else EMPTY
    pt = F.representative_point()
    host = next((q for q in section_parts(g) if any(Polygon(r).contains(pt) for r in q.interiors)), None)
    if host is None:
        return EMPTY
    return as_section(Polygon(host.exterior).intersection(F.buffer(3.0 * L, quad_segs=8)).difference(F))


def _local_check(stack: SectionStack, profile, e: EL.Element, adds: dict, d: float, *, keep: Optional[dict] = None,
                 repair_rounds: int = 0) -> tuple[list, float, dict]:
    """(FAIL spots over the room, open share of the room in print) of the support `adds` for space `e`, from a slice
    of only the room's box and layers (with the ACTIVE profile: the same checks; the box's cut sides are vertical and
    its first layer sits on the substrate, so nothing outside the room is judged)."""
    from ..pipeline import slice_sections
    R = _R()
    a, b = e.span
    n = stack.n_layers
    k_lo, k_hi = max(0, a - 1), min(n - 1, b + 2)
    foot = shapely.union_all([g for g in e.room.values() if g is not None and not g.is_empty])
    L = float(profile.line_width_mm)
    box = shapely.box(*foot.bounds).buffer(3.0 * L + 0.05, join_style=2)
    secs = [R._clip(layer_geometry(stack, k), box.bounds, 0.0) for k in range(k_lo, k_hi + 1)]
    sub = SectionStack(secs, [float(stack.z_mm[k]) for k in range(k_lo, k_hi + 1)], float(stack.layer_height_mm),
                       f"{stack.name}_room")
    sub = R._apply(sub, [adds.get(k, EMPTY) for k in range(k_lo, k_hi + 1)], profile)   # as the redesign is made
    if keep:                                           # the room's windows and doors (arches) stay open
        sub.meta["keep_open_elements"] = [keep.get(k) for k in range(k_lo, k_hi + 1)]
    res = slice_sections(sub, profile)
    from .repair import fails_of, repair_until_printable

    def room_fails(res_):
        out = []
        for f in fails_of(res_):
            kg = f.k + k_lo
            rk = e.room.get(kg - 1)
            if rk is None or rk.is_empty or not a + 1 <= kg <= b + 1:
                continue
            core = rk.buffer(-0.5 * d)
            g = Point(f.xy) if f.xy else f.polygon
            if g is not None and not core.is_empty and g.intersects(core):
                f.k = kg
                out.append(f)
        return out
    fails = room_fails(res)
    extra: dict = {}
    if fails and repair_rounds > 0:
        # the few spots the corbels leave: the standard repair, on this slice of the room, "as the check needs"
        sub2, _reps, res2 = repair_until_printable(sub, profile, res, max_rounds=repair_rounds,
                                                   slice_fn=lambda s_: slice_sections(s_, profile))
        f2 = room_fails(res2)
        if len(f2) < len(fails):
            wc = CORE_FACTOR * max(float(profile.min_trace_mm), float(profile.droplet_mm))
            for i, k in enumerate(range(k_lo, k_hi + 1)):
                rk = e.room.get(k)
                if rk is None or rk.is_empty:
                    continue
                # only what it adds in (and next to) the room: its supports for the rest of the design are the
                # chain's (here they filled Benchy's stern hole, next to the cabin's box)
                g = R._real(R._diff(sub2.sections[i], sub.sections[i]).intersection(rk.buffer(wc, quad_segs=4)),
                            1e-6)
                if not g.is_empty and g.area > 1e-12:
                    extra[k] = g
            fails, res = f2, res2
    pv = EL.printed_views(res, profile)
    views = [EMPTY] * n
    for i, g in enumerate(pv):
        views[k_lo + i] = g
    return fails, EL.open_share(e, views), extra


def support_spaces(stack: SectionStack, profile, spaces: Sequence[EL.Element], *, cancel=None,
                   views0: Optional[list] = None,
                   alt_out: Optional[dict] = None) -> tuple[SectionStack, Optional[OpReport], dict]:
    """Every space of `spaces` (roofed hollows of THIS stack classified "space", with their rooms) held open by
    columns with corbelled capitals (module doc, step 2).  Returns (stack, report or None, {id(element): info}) —
    info: columns, in_sight (columns in an opening's line of sight), adds (k → the material added), why (when none
    fits), vault (the numbers of step 1)."""
    R = _R()
    if not spaces:
        return stack, None, {}
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    dd = float(profile.droplet_mm)
    dz = float(stack.layer_height_mm)
    d = step_mm(profile, dz) * (1.0 - SUPPORT_SLACK) / (1.0 - SLACK)
    s = SEED_HALF_STEPS * d
    eps = R.EPS_FRAC * d
    w_core = CORE_FACTOR * max(mt, dd)
    r_col = 0.5 * w_core
    n = stack.n_layers
    v_ok, v_num = vault_prints(profile, dz)
    adds_all: list = [EMPTY] * n
    adds_alt: list = [EMPTY] * n                       # the same with a column in every socket kept clear (item 30)
    any_alt = False
    infos: dict = {}
    lines = []
    done = 0

    def add_to(acc, adds):
        for k, a_ in adds.items():
            if a_ is not None and not a_.is_empty:
                acc[k] = R._u([acc[k], a_])
    for e in spaces:
        if not e.room:
            continue
        if cancel is not None and hasattr(cancel, "check"):
            cancel.check()
        k1 = e.k1
        kf = min(e.room)
        F = as_section(e.regions[k1])
        x, y = (round(v * 1000.0) + 0 for v in e.where_mm)
        info = {"vault": v_num, "columns": 0, "in_sight": 0, "socket": bool(e.is_socket)}
        infos[id(e)] = info
        if e.is_socket:                                # process rule (item 30): a socket is first tried clear — no
            cadds = _clear_socket(e, F, d, s)          # column in it, its roof pointed at ≥ θc — in a slice of its own
            cf, cshare, _cx = _local_check(stack, profile, e, cadds, d, keep=None, repair_rounds=0)
            info["clear_try"] = {"fails": len(cf), "share": round(cshare, 3),
                                 "first": ((cf[0].k, cf[0].code, cf[0].kind, cf[0].reach_um and round(cf[0].reach_um, 1))
                                           if cf else None),
                                 # v1.1 F9 (QA3 10): the layers the clear version fails, as runs, for its line
                                 "runs": _layer_runs(f.k for f in cf)}
            if not cf and cshare >= EL.VIABLE_SHARE:
                add_to(adds_all, cadds)
                info.update({"clear": True, "adds": cadds, "variant": "the socket kept clear, its roof pointed",
                             "local_print": round(cshare, 3), "arches": {}, "openings": 0})
                done += 1
                lines.append(f"Socket near ({x:.0f}, {y:.0f}) µm, layers {kf}–{k1}: kept clear, its roof pointed at ≥ "
                             f"{float(profile.critical_angle_deg):g}° (no column in it)")
                if alt_out is None:
                    continue
                # … and the column version too, offered beside it (maintainer: "offer the column print anyway")
            else:
                info["clear_why"] = _clear_why(cf, cshare, profile, d / (1 - SUPPORT_SLACK))
        clear_done = bool(info.get("clear"))
        # (step 1, a pointed ceiling, is not built in this version: a room here has a bridge in its ceiling)
        # where a column can stand: inside the room on every layer it crosses, away from its walls …
        inner = F
        for k in range(kf, k1 + 1):
            rk = e.room.get(k)
            if rk is None or rk.is_empty:
                inner = EMPTY
                break
            inner = inner.intersection(rk)
            if inner.is_empty:
                break
        inner = as_section(inner).buffer(-(r_col + COLUMN_MARGIN_L * L), quad_segs=8) if not inner.is_empty else EMPTY
        if inner.is_empty and clear_done:              # (no column fits beside a clear socket: no alternative)
            add_to(adds_alt, info["adds"])
            continue
        if inner.is_empty:
            info["why"] = (f"no column fits: the room is {_inscribed_d(F) * 1000:.0f} µm across at its narrowest "
                           f"and a column needs ≥ {(w_core + 2 * COLUMN_MARGIN_L * L) * 1000:.0f} µm"
                           + _bridge_words(e))
            continue
        # … and out of the line of sight of the openings that look in
        sight_k = _sight_lines(stack, profile, kf, k1)
        allstrips = [t for v in sight_k.values() for t in v]
        sight = _strip_geom(allstrips, F.bounds, 1.0)
        keep_out_c = sight.buffer(r_col + COLUMN_MARGIN_L * L, quad_segs=8) if not sight.is_empty else EMPTY
        strip_geoms = [_strip_geom([(ax, lo, hi)], F.bounds, 1.0).buffer(r_col, quad_segs=4)
                       for ax, lo, hi in _merge_strips(allstrips)]
        # user/process order: keep the first that prints with 0 FAIL over the room (a local slice of the room)
        tried = []
        best = None
        best_fail = None
        for vname, prefer_out, cut_sight, link in SUPPORT_VARIANTS:
            if not allstrips and (link or not prefer_out or not cut_sight):
                continue                               # (without an opening that looks in, the variants are one)
            band, sites, in_sight = _seed_gap(F, inner, keep_out_c, s=s, r_col=r_col, mt=mt, prefer_out=prefer_out,
                                              strips=strip_geoms, link=link)
            if not sites:
                continue
            mo: dict = {}
            adds = _hang(stack, profile, e, F, band, sites, sight_k if cut_sight else {}, d=d, s=s, eps=eps,
                         w_core=w_core, cancel=cancel, meta_out=mo, views0=views0)
            fails, share, extra = _local_check(stack, profile, e, adds, d, keep=mo.get("arches"),
                                               repair_rounds=LOCAL_REPAIR_ROUNDS)
            for k, g in extra.items():                 # what the repair added to it is the support's too
                adds[k] = R._u([adds.get(k, EMPTY), g])
            tried.append((vname, len(fails), round(share, 3)) + ((
                (fails[0].k, fails[0].code, fails[0].xy and tuple(round(v * 1000) for v in fails[0].xy),
                 fails[0].reach_um and round(fails[0].reach_um, 1)),) if fails else ()))
            if share < EL.VIABLE_SHARE:
                continue
            if not fails:
                best = (vname, band, sites, in_sight, adds, share, mo)
                break
            if best_fail is None or len(fails) < len(best_fail[1]):
                best_fail = (vname, fails, (vname, band, sites, in_sight, adds, share, mo))
        if best is None and best_fail is not None and len(best_fail[1]) <= MAX_ROOM_SPOTS:
            best = best_fail[2]                        # its few spots are the chain's repair's (keep-out lifted there)
            info["spots"] = [(f.k, tuple(f.xy) if f.xy else None, f.reach_um) for f in best_fail[1]]
        info["variants"] = tried
        if clear_done:                                 # the socket is kept clear: the column is the alternative
            if best is not None:
                add_to(adds_alt, best[4])
                info["alt"] = {"columns": len(best[2]), "local_print": round(best[5], 3), "variant": best[0]}
                any_alt = True
            else:
                add_to(adds_alt, info["adds"])
            continue
        if best is None:
            if not tried:
                info["why"] = "no column fits in the room"
            elif best_fail is None:
                info["why"] = (f"its support keeps only {100 * max(t[2] for t in tried):.0f} % of it open in print")
            else:
                vname, fails = best_fail[0], best_fail[1]
                info["why"] = _fails_why(fails, profile, d / (1 - SUPPORT_SLACK))
            continue
        vname, band, sites, in_sight, adds, share, mo = best
        add_to(adds_all, adds)
        add_to(adds_alt, adds)
        info.update({"columns": len(sites), "in_sight": in_sight, "adds": adds, "variant": vname,
                     "column_um": round(w_core * 1000, 1), "local_print": round(share, 3),
                     "arches": mo.get("arches") or {}, "openings": int(mo.get("openings") or 0)})
        done += 1
        lines.append(f"{'Socket' if e.is_socket else 'Room under a roof'} near ({x:.0f}, {y:.0f}) µm, "
                     f"layers {kf}–{k1}: the {'roof' if e.is_socket else 'ceiling'} stands on "
                     f"{len(sites)} column{'s' if len(sites) != 1 else ''} {w_core * 1000:.0f} µm wide with corbelled "
                     f"capitals at ≥ {float(profile.critical_angle_deg):g}°; the gap under it closes by "
                     f"{d * 1000:.2f} µm a layer (the check allows {d / (1 - SUPPORT_SLACK) * 1000:.2f} µm)"
                     + _bridge_words(e)
                     + (f"; {info['openings']} window(s) / door(s) looking in made pointed arches"
                        if info.get("openings") else "")
                     + (f"; {in_sight} column(s) stand in the line of sight of an opening (no room beside it)"
                        if in_sight else "")
                     + (f" — it no longer takes a pin; kept clear it does not print: {info['clear_why']}"
                        if e.is_socket and info.get("clear_why") else ""))
    if not done:
        return stack, None, infos
    if alt_out is not None and any_alt:
        alt_out["stack"] = R._apply(stack, adds_alt, profile)
    new = R._apply(stack, adds_all, profile)
    if new is stack:
        return stack, None, infos
    new.meta.setdefault("ops", [])
    new.meta["ops"] = list(new.meta["ops"]) + [{"op": "support_spaces", "params": {"spaces": done}}]
    v0, v1 = volume_mm3(stack), volume_mm3(new)
    held = [i for i in infos.values() if i.get("adds") is not None and not i.get("clear")]
    ncol = sum(int(i.get("columns") or 0) for i in held if not i.get("socket"))
    nclear = sum(1 for i in infos.values() if i.get("clear"))
    nsock = sum(1 for i in held if i.get("socket"))
    nroom = done - nclear - nsock
    bits_ = []
    if nsock:                                          # … or held on a column, said plainly
        bits_.append(f"held the roof of {nsock} socket{'s' if nsock != 1 else ''} on a column (it no longer takes a "
                     f"pin)")
    if nclear:                                         # process rule (item 30): a socket kept clear
        bits_.append(f"kept {nclear} socket{'s' if nclear != 1 else ''} clear (no column in it, its roof pointed at ≥ "
                     f"{float(profile.critical_angle_deg):g}°)")
    if nroom:
        bits_.append(f"kept {nroom} room{'s' if nroom != 1 else ''} under a roof open: the ceiling stands "
                     f"on {ncol} column{'s' if ncol != 1 else ''} with corbelled capitals at ≥ "
                     f"{float(profile.critical_angle_deg):g}°")
    summary_ = "; ".join(bits_)
    rep = OpReport(op="support_spaces",
                   params={"spaces": done, "columns": ncol, "sockets_clear": nclear, "sockets_column": nsock,
                           "angle_deg": float(profile.critical_angle_deg)},
                   summary=(summary_[:1].upper() + summary_[1:] + f" (+{max(0.0, v1 - v0):.3g} mm³)"),
                   details=lines, added_mm3=max(0.0, v1 - v0), removed_mm3=0.0,
                   elements_before={}, elements_after={"rooms kept open": done}, warnings=[])
    new.meta.setdefault("ops_summary", [])
    new.meta["ops_summary"] = list(new.meta["ops_summary"]) + [rep.summary]
    return new, rep, infos


# --------------------------------------------------------------------------- #
# the redesign and its verdict
# --------------------------------------------------------------------------- #
@dataclass
class Redesign:
    """What `redesign` made: the stack every chain starts from, its reports (in "What changed"), the per-layer
    keep-out of the kept elements (the repair never fills them) and the elements' verdicts (set on the elements)."""
    stack: SectionStack
    reports: list = field(default_factory=list)
    keep_open: Optional[list] = None
    sliced: bool = False
    #: process rule (item 30): when a socket is kept clear, the same redesign with a column in it (offered beside)
    alt: Optional[SectionStack] = None
    alt_reports: list = field(default_factory=list)


def _bridge_words(e: EL.Element) -> str:
    """1.8 (E6, design rule): why the room needs its ceiling held, when the original's own slice says so."""
    return " — its ceiling is a bridge in the original's own slice" if e.ceiling_ok0 is False else ""


def _p0(e: EL.Element) -> float:
    return 1.0 if e.share_print0 is None else float(e.share_print0)


def _space_fails(result, e: EL.Element, pad: float) -> list:
    """The FAIL spots of `result` that hang over the space's room: a spot of layer k whose farthest point lies over the
    room's empty region of layer k − 1 (eroded by `pad`) — a lintel in the wall gap of a window or a door beside the
    room is not one (the chain's supports make those pointed arches; its spot may reach a sliver into the room)."""
    from .repair import fails_of
    a, b = e.span
    out = []
    for f in fails_of(result):
        if not a + 1 <= f.k <= b + 1:
            continue
        rk = e.room.get(f.k - 1)
        if rk is None or rk.is_empty:
            continue
        core = rk.buffer(-pad) if pad > 0 else rk
        g = Point(f.xy) if f.xy else f.polygon            # where it juts farthest
        if g is not None and not core.is_empty and g.intersects(core):
            out.append(f)
    return out


def _build(orig: SectionStack, profile, bores, holes, spaces, cancel, views0=None, alt_out: Optional[dict] = None):
    st, reps, infos = orig, [], {}
    if bores:
        st, rep = EL.widen_bores(st, profile, bores, cancel=cancel)
        if rep is not None:
            reps.append(rep)
            # v1.5 (B1): each bore's column, the model's and the redesign's width — said in the bore's own line
            for e, (m_um, d_um) in zip(bores, (rep.params or {}).get("outer_um") or []):
                infos.setdefault(id(e), {}).update(model_outer_um=m_um, outer_um=d_um)
    if holes:
        st, rep, inf = widen_holes(st, profile, holes, cancel=cancel,
                                   height_um=float(orig.n_layers) * float(profile.layer_height_um))
        infos.update(inf)
        if rep is not None:
            reps.append(rep)
    if spaces:
        st, rep, inf = support_spaces(st, profile, spaces, cancel=cancel, views0=views0, alt_out=alt_out)
        infos.update(inf)
        if rep is not None:
            reps.append(rep)
    return st, reps, infos


def redesign(orig: SectionStack, profile, elements: Sequence[EL.Element], *, slice_fn: Callable,
             height_um: float, cancel=None, views0: Optional[list] = None) -> Redesign:
    """The redesign every chain starts from and each element's viability (module doc), set on the elements:
    ``viable``, ``redesign`` ("widened" | "supported" | ""), ``share_redesign`` (+ ``_design``) and ``info``
    (the numbers a line says).  ``slice_fn(stack)`` slices a stack with the ACTIVE profile (one slice, of the whole
    redesign).  `views0`: the slicer's view of each layer of `orig` (`repair._views_of` of its slice), when the caller
    has it."""
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    need = EL.BORE_WIDTH_MARGIN * mt
    for e in elements:
        e.viable, e.redesign, e.share_redesign, e.share_redesign_design = None, "", None, None
        e.info = {}
    bores = [e for e in elements if e.kind == "bore" and _p0(e) < EL.PRINTABLE_SHARE]
    holes = [e for e in elements if e.kind == "hole" and not e.roofed and _p0(e) < EL.PRINTABLE_SHARE]
    # more holes than HOLE_PATTERN_MIN to widen are a pattern (a perforated plate, a lattice's cells): the pattern
    # operators redesign them together (fewer, larger cells; thicker strokes), never one by one here
    pattern = holes if len(holes) > HOLE_PATTERN_MIN else []
    if pattern:
        holes = []
    # 1.8 (E6, design rule): a space whose ceiling the ORIGINAL's own slice holds (no FAIL over its room: by the slicer's
    # rule its ceiling closes within the critical angle — no bridge) and that it prints open is kept as it is: no
    # column is built in it, and the repair keeps out of it like a room it holds open
    held = [e for e in elements if e.is_space and e.ceiling_ok0 and _p0(e) >= EL.VIABLE_SHARE]
    # 1.8 (E6 stage B, design rule): a space whose ceiling has a bridge in the ORIGINAL's own slice is first given a pointed
    # top (`pointed`: cut above it or a pointed ceiling added inside, the least change that prints) — the step user/process
    # order puts before the columns; only where neither prints is it held on columns (and, failing that, filled)
    from . import pointed as PT
    # (a socket is not: its own pointed roof is tried first — kept clear — with a column beside it, item 30)
    bridged = [e for e in elements if e.is_space and not e.is_socket and e.ceiling_ok0 is False]
    p_infos: dict = {}
    start = orig
    p_reps: list = []
    if bridged:
        start, p_rep, p_infos = PT.point_spaces(orig, profile, bridged, cancel=cancel)
        p_reps = [p_rep] if p_rep is not None else []
    pointed = [e for e in bridged if (p_infos.get(id(e)) or {}).get("pointed")]
    spaces = [e for e in elements if e.is_space and not any(e is h for h in held)
              and not any(e is q for q in pointed)]
    alt_out: dict = {}
    st, reps, infos = _build(start, profile, bores, holes, spaces, cancel, views0, alt_out=alt_out)
    reps = p_reps + reps
    for e in bridged:
        infos.setdefault(id(e), {}).update({k: v for k, v in (p_infos.get(id(e)) or {}).items()
                                           if k not in ("pointed_secs", "voids")})
        if (p_infos.get(id(e)) or {}).get("voids"):
            infos[id(e)]["regions"] = p_infos[id(e)]["voids"]
    for e in pattern:
        infos[id(e)] = {"pattern": len(pattern),
                        "why": (f"one of {len(pattern)} holes that form a pattern: the pattern redesign (fewer, larger "
                                f"cells) opens them, not one by one")}
    res = None
    if st is not orig:
        res = slice_fn(st)
    pv = EL.printed_views(res, profile) if res is not None else None
    dv = EL.design_views(st) if res is not None else None
    tried = {id(e) for e in bores + holes + spaces + pointed}
    keep_b, keep_h, keep_s, keep_p = [], [], [], []
    dz = float(st.layer_height_mm)
    for e in elements:
        if e.is_recess:
            continue
        p0 = _p0(e)
        info = {k: v for k, v in infos.get(id(e), {}).items() if k not in ("adds", "regions", "arches")}
        if e.kind == "bore" or (e.kind == "hole" and not e.roofed):
            info.setdefault("needs_um", round(need * 1000, 1))
            info.setdefault("has_um", round(e.width_mm * 1000, 1))
            if e.kind == "bore":
                info.setdefault("after_um", round(max(need, e.width_mm) * 1000, 1))
                info.setdefault("wall_um", round(EL.BORE_WALL_LINES * L * 1000, 1))
        elif e.kind in ("front", "side"):
            info.update({"needs_um": round((L + mt) * 1000, 1), "has_um": round(e.width_mm * 1000, 1)})
        sr = srd = None
        if pv is not None and id(e) in tried and not info.get("why"):
            sr, srd = EL.open_share(e, pv), EL.open_share(e, dv)
        if any(e is q for q in pointed):               # 1.8 (E6 stage B): kept with a pointed top, judged on the
            fails = _space_fails(res, e, 0.5 * step_mm(profile, dz)) if res is not None else [None]   # redesign's slice
            e.viable = bool(sr is not None and not fails and sr >= EL.VIABLE_SHARE)
            if e.viable:
                e.share_redesign, e.share_redesign_design = float(sr), float(srd)
                e.redesign = f"pointed {info.get('pointed')}"          # "pointed cut" | "pointed add"
                keep_p.append(e)
            else:
                info["why"] = ("its pointed top does not print in the whole design" if fails else
                               f"its pointed top keeps only {100 * (sr or 0.0):.0f} % of it open in print")
            e.info = info
            continue
        if any(e is h for h in held):                  # 1.8 (E6): its ceiling prints as designed (above)
            e.viable = True
            info["held"] = True
            e.info = info
            continue
        if e.is_space:
            # the original "keeps" its room only by failing at the ceiling: a space is viable when its support
            # prints with 0 FAIL over the room and keeps at least VIABLE_SHARE of it open in its own slice
            fails = _space_fails(res, e, 0.5 * step_mm(profile, dz)) if (sr is not None and res is not None) else []
            if fails and len(fails) <= MAX_ROOM_SPOTS:  # the chain's repair supports them (keep-out lifted there)
                info["spots"] = [(f.k, tuple(f.xy) if f.xy else None, f.reach_um) for f in fails]
                infos.setdefault(id(e), {})["spots"] = info["spots"]
                fails = []
            if fails and not info.get("why"):
                info["why"] = _fails_why(fails, profile, step_mm(profile, dz) / (1 - SLACK))
            if sr is not None and not fails and sr < EL.VIABLE_SHARE and not info.get("why"):
                info["why"] = f"its support keeps only {100 * sr:.0f} % of it open in print"
            if sr is None and not info.get("why"):
                info["why"] = "no support fits"
            if e.is_socket and info.get("why") and info.get("clear_why"):     # neither the clear socket nor a column
                info["why"] = f"kept clear, {info['clear_why']}; with a column, {info['why']}"
            e.viable = not info.get("why")
            if e.viable:
                e.share_redesign, e.share_redesign_design = float(sr), float(srd)
                e.redesign = "clear" if info.get("clear") else "supported"
                keep_s.append(e)
        else:
            helped = sr is not None and sr > p0 + 1e-3
            e.viable = max(p0, sr if helped else 0.0) >= EL.VIABLE_SHARE
            if e.kind in ("front", "side") and sr is None and p0 < EL.PRINTABLE_SHARE:
                # a see-through opening has no redesign of its own here: binding (the gate) only where the original's
                # print keeps it open (≥ PRINTABLE_SHARE), as v1.1 F1 judged it — a truss's gaps that the slicer prints
                # mostly over (SYNTH_truss_tower at 300-LFP: 47 %, 32 %, ours) are said, not a reason to offer nothing
                e.viable = None
            if helped and e.viable:
                e.share_redesign, e.share_redesign_design = float(sr), float(srd)
                e.redesign = "widened"
                (keep_h if e.kind == "hole" else keep_b).append(e)
            if not e.viable:
                at = info.get("stays_open_at_um") or EL.stays_open_at_um(e, profile, height_um)
                if at:
                    info["stays_open_at_um"] = at
                if sr is not None:
                    info["redesign_print"] = round(sr, 3)
        e.info = info
    kept = {id(e) for e in keep_b + keep_h + keep_s + keep_p}
    if tried - kept:                                   # a redesign that did not help is taken back
        alt_out = {}
        start, p_rep, _pi = PT.apply(orig, profile, keep_p, p_infos)
        st, reps, infos2 = _build(start, profile, keep_b, keep_h, keep_s, cancel, views0, alt_out=alt_out)
        reps = ([p_rep] if p_rep is not None else []) + reps
        for e in keep_p:
            infos2[id(e)] = infos.get(id(e), {})
        infos = infos2
    for e in keep_s:                                   # the spots left to the chain's repair (keep-out lifted there)
        if e.info.get("spots"):
            infos.setdefault(id(e), {})["spots"] = e.info["spots"]
    # the repair keeps out of a bore, a room it holds open and a hole it had to widen (any support there closes it); a
    # hole wide enough as designed (only its wall grown) is judged by the gate like a window: the repair may lean a
    # support into it, and a candidate that closes it is not offered (Benchy's stern well at 300-LFP, ours: a support
    # down into it held a 36.5 µm flat jut at layer 81 that the keep-out left failing)
    def widened(e) -> bool:
        i = infos.get(id(e)) or e.info or {}
        return float(i.get("after_um") or 0.0) > float(i.get("has_um") or 0.0) + 0.5
    narrow_h = [e for e in keep_h if widened(e)]
    keep = _keep_out(st, profile, keep_b + narrow_h + keep_s + held + keep_p, infos)
    if keep is not None:
        st.meta["keep_open_elements"] = keep
    alt = alt_out.get("stack")
    if alt is not None and any(e.redesign == "clear" for e in keep_s):
        keep_a = _keep_out(alt, profile, keep_b + narrow_h + keep_s + held + keep_p, infos)
        if keep_a is not None:
            alt.meta["keep_open_elements"] = keep_a
        alt.meta["socket_column"] = True
        n_s = sum(1 for e in keep_s if e.redesign == "clear")
        v0, v1 = volume_mm3(orig), volume_mm3(alt)
        alt_reps = [r for r in reps if r.op != "support_spaces"] + [OpReport(
            op="support_spaces", params={"sockets": n_s, "column": True},
            summary=(f"Held the roof of {n_s} socket{'s' if n_s != 1 else ''} on a column (it no longer takes a pin; "
                     f"the clear one is offered too)"),
            details=[f"Socket near ({round(e.where_mm[0] * 1000):.0f}, {round(e.where_mm[1] * 1000):.0f}) µm, layers "
                     f"{e.span[0]}–{e.span[1]}: {(e.info.get('alt') or {}).get('columns', 1)} column with corbelled "
                     f"capitals at ≥ {float(profile.critical_angle_deg):g}°" for e in keep_s if e.redesign == "clear"],
            added_mm3=max(0.0, v1 - v0), removed_mm3=0.0, elements_before={},
            elements_after={"sockets with a column": n_s}, warnings=[])]
    else:
        alt, alt_reps = None, []
    return Redesign(stack=st, reports=reps, keep_open=keep, sliced=res is not None, alt=alt, alt_reports=alt_reps)


def _keep_out(st: SectionStack, profile, kept: Sequence[EL.Element], infos: dict) -> Optional[list]:
    """Per layer, the empty regions of the kept elements in `st` (a widened hole, an opened bore, a supported room's
    open part): the repair never fills them."""
    if not kept:
        return None
    n = st.n_layers
    out: list = [None] * n
    for e in kept:
        info = infos.get(id(e), {})
        regs = info.get("regions") or {}
        for k, g in (info.get("arches") or {}).items():          # a room's windows and doors, as pointed arches
            if 0 <= k < n and g is not None and not g.is_empty:
                out[k] = g if out[k] is None else as_section(shapely.union_all([out[k], g]))
        spots = info.get("spots") or []
        L = float(profile.line_width_mm)
        rr = dict(_regions_with_room(e) or {})
        if info.get("pointed"):                        # 1.8 (E6): a pointed top's void above the room is kept too
            for k, g_ in regs.items():
                rr.setdefault(k, g_)
        for k, reg in rr.items():
            if not 0 <= k < n:
                continue
            g = regs.get(k, reg)
            sec = st.sections[k]
            void = as_section(g.difference(sec)) if sec is not None and not sec.is_empty else g
            lift = [Point(xy).buffer((reach or 0.0) / 1000.0 + 2.0 * L, quad_segs=8) for kk, xy, reach in spots
                    if xy is not None and k <= kk]     # under a spot left to the repair: the repair may build there
            if lift and not void.is_empty:
                void = as_section(void.difference(shapely.union_all(lift)))
            if void.is_empty:
                continue
            out[k] = void if out[k] is None else as_section(shapely.union_all([out[k], void]))
    return out if any(g is not None for g in out) else None


def _regions_with_room(e: EL.Element) -> dict:
    return e.room if e.room else e.regions


__all__ = ["Redesign", "redesign", "support_spaces", "vault_prints", "widen_holes"]
