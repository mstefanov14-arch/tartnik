"""
ajslice.optimize.elements — the design elements the rule protects, one by one (v1.1 F1).

A design element is never deleted: it is redesigned — thicker, coarser, re-angled, supported; more material is
fine.  A blind test found every optimized Benchy filling its cabin, door and windows without a word, and the
chimney's bore present only in the design (the slicer prints that column as one Arc per layer).  So each element of
the ORIGINAL is found here, and every candidate is judged on it twice: in its design (the sections) and in the app's
own slice of it — the paths and drops the .lsp gets (`printed_views`).

Elements (each with its layers and where it is; µm in text, mm in geometry):

* **front / side openings** — see-through openings of the front view (XZ, looking along y; ``axis`` 0) and the side
  view (YZ, ``axis`` 1) that are closed above: a window, a door, an arch between legs.  Per layer: the gaps between the
  extents of the layer's parts along the axis (a connected part projects to one interval, so this is exact per layer),
  joined across layers where they overlap; an opening that reaches the top or past the extent of the layer above is
  not one (it is open to the sky).  A gap between two different bodies is a link (the solid body fuses it on purpose),
  not an opening.
* **holes** — the empty holes of the layer sections (one that holds another part is a link's eye, not an
  opening), joined across layers where they overlap.  A hole whose every top is
  covered by the layer above is ROOFED: a hollow under a ceiling (a cabin's inside, a recess under a hull, an
  engraved bottom lettering).  The slicer prints over a hole narrower than the min trace; since 1.8 (F1) that
  last gap is a closing, so a ceiling that steps in within the critical angle down to it prints, and only a ceiling
  with a flatter stretch (a bridge) fails its SUPPORT check (`ceiling_ok0`, E6, says which, on the original's own
  slice).  A roofed hollow whose ceiling is a bridge stays open only where an opening looks into it; elsewhere a
  support fills it, and the candidate says so.
* **bores** — a hole through a compact column (outer section no wider than NEAR_MISS × the pillar size, the
  classifier's own near-miss range) over at least BORE_MIN_LAYERS layers, open at the top: Benchy's chimney.  The
  slicer prints a column that compact as one drop per layer when the bore is narrower than the min trace, or the ring
  as one pillar Arc; `widen_bores` redesigns it (a wider bore, a wall of one line around it: the column grows).

v1.1 fix round 3 (E1, docs/PLAN_v1.1.md §4 items 16–18):

* **Hollows are of two kinds** (`classify_hollows`, numbers in ``Element.facts``).  Items with overhangs like text may
  be filled in; an overhang like a bridge or a strut is preserved with support, or redesigned to make it viable and
  keep the design element.
  - a **recess** — lettering and other shallow surface recesses: no opening looks into it, it is open below (on the
    substrate, or an underside with no walls under its rim) and it is no deeper than RECESS_DEPTH_FACTOR × max(its
    stroke width, one printed line).  It may be filled; the candidate says so in one line with the count.
  - a **space** — a room, a tunnel, the space under a bridge or a strut: everything else.  A hollow an opening looks
    into (its walls continue on the layer below, with a gap where the room meets the outside) is always a space, and
    so is one that is neither clearly the one nor the other (the never-delete rule decides).  A space's element is
    its whole ROOM (``Element.room``): the hollow plus the room below it down to its floor.
* **The vault claim, measured** (ours, SYNTHETIC, `tests/test_v11_e1.py`): until 1.8 a pointed vault over a closed
  hollow FAILed — its last gap, printed over, was judged a ceiling jutting ≥ min trace / 2 in one layer (15.3 µm at
  300 / 40°, 16.1 µm at 300-LFP / 55°, where the check allows 3 × the step: 7.2 / 4.2 µm).  Since 1.8 (F1)
  that last gap is a closing and the vault prints (0 FAIL at both).  A ceiling held by COLUMNS whose corbelled capitals stay separate islands until
  the last layer prints (0 FAIL at both): the gap that closes is a ring around an island, it narrows by less than one
  step per layer, and the slicer judges a hole by its outer ring.  `openings.redesign` builds that support.
* **Viability** replaces the original's print share as the gate's test (an opening was an
  intentional design: if it is viable to print it is preserved, if not it is filled in).  An element is
  VIABLE when the original's own slice or its redesign's (`openings.redesign`: a widened hole or bore with a wall, a
  supported space) prints at least VIABLE_SHARE of it open; then every offered candidate keeps it (≥ KEEP_PRINT_MIN of
  it in print, narrower is fine), else the candidate is not offered (the gate).  An element no redesign
  prints open may be filled, and the line says why with numbers (the width it needs, the width it has, and the height
  at which it would print open).  PRINTABLE_SHARE is retired from the gate: it only says which elements get a
  redesign (those the original prints less than half open) and decides for elements judged without a redesign (a
  candidate scored outside `optimize`: the v1.1 F1 statuses "too_small" / "closed_before" / "roofed").

`judge(...)` compares a candidate with the original element by element.  With viability (inside `optimize`): "kept" /
"narrower" (open in the candidate's own slice), "widened" / "supported" (kept by its redesign), "lost" (viable and
closed by this candidate: the gate's case), "filled" (not viable: filled, said with numbers) and "recess" (a recess
filled).  Thresholds are ours [ASSUMED]: KEEP_SHARE, KEEP_PRINT_MIN, VIABLE_SHARE, PRINTABLE_SHARE, ROOFED_SHARE,
BORE_MIN_LAYERS, RECESS_DEPTH_FACTOR, BELOW_OPEN_SHARE, WALLED_SHARE.

1.9 (D1c) — **the element floor**: an element narrower than FLOOR_TRACES min traces, or judged on at most FLOOR_LAYERS
layers (`below_floor`), is too small to decide a design.  A candidate that closes it gets the status "floor" in place
of "lost": said in its notes, never a reason to withhold the design, and not counted as a lost element (the Voronoi cat
at 500 µm: a 16 µm hole on one layer and a 22 µm hole on two layers no longer stop a design).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, layer_geometry, layer_runs, section_parts, volume_mm3
from ..model import printed_arc_radius_mm                     # v1.6 M1: the one drop model

#: an element counts as KEPT when at least this share of it is still open (ours [ASSUMED]; a blind test's probe
#: threshold: a window may become narrower or a pointed arch)
KEEP_SHARE = 0.25
#: … and, in the candidate's own slice, at least KEEP_SHARE of what the original's own slice keeps open — or this share
#: of it, whichever is less (ours [ASSUMED]: a window 16 % open in print is narrower, not filled — Benchy at 40°)
KEEP_PRINT_MIN = 0.10
#: an element of the original prints at this size when at least this share of it is open in the original's own slice
#: (ours [ASSUMED]).  v1.1 fix round 3 (E1): no longer the gate's test — an element below it gets a redesign
#: (`openings.redesign`), and it still decides for an element judged without one (``Element.viable`` None)
PRINTABLE_SHARE = 0.5
#: v1.1 fix round 3 (E1): an element is VIABLE when the original's own slice or its redesign's prints at least this
#: share of it open (ours [ASSUMED]: = KEEP_PRINT_MIN — a small hole for a window is still the
#: element preserved, only narrower: what a candidate may keep of an element is enough to keep it)
VIABLE_SHARE = KEEP_PRINT_MIN
#: a hollow is a RECESS (lettering) when it is no deeper than this × max(its stroke width, one printed
#: line) — and open below, with no opening looking in (ours [ASSUMED]: an engraving is shallower than it is wide)
RECESS_DEPTH_FACTOR = 1.0
#: … and its strokes are at most this many printed lines wide (ours [ASSUMED]: lettering is thin; a wide pocket under a
#: part is a space, kept)
RECESS_MAX_STROKE_L = 2.0
#: "open below": at least this share of a hollow's footprint is empty on the layer under it (ours [ASSUMED])
BELOW_OPEN_SHARE = 0.5
#: "walled": at least this share of a hollow's rim has material within WALL_REACH_L line widths on the layer under it —
#: a room's walls go on down, with a gap where an opening looks in (ours [ASSUMED])
WALLED_SHARE = 0.5
WALL_REACH_L = 0.5
#: a hole is ROOFED when the layer above covers at least this share of its top (as repair.ROOF_OPEN_SHARE: 2 % open)
ROOFED_SHARE = 0.98
#: a bore runs through at least this many layers (ours [ASSUMED])
BORE_MIN_LAYERS = 5
#: a bore's column is compact: MRR aspect ≤ this (the classifier's PILLAR_MAX_ASPECT) …
BORE_HOST_ASPECT = 2.5
#: … and an outer equivalent diameter ≤ this × the pillar size (the classifier's NEAR_MISS_FACTOR)
BORE_HOST_PILLARS = 2.0
#: share of a bore's layers on which its column has to be compact (ours [ASSUMED])
BORE_HOST_SHARE = 0.8
#: a redesigned bore is this much wider than the min trace, and its wall this many line widths (ours [ASSUMED]:
#: the brief — "the profile's minimum printable opening, with a wall of ≥ 1 trace around it")
BORE_WIDTH_MARGIN = 1.15
BORE_WALL_LINES = 1.05
#: a front / side opening counts when it is at least this many line widths wide somewhere and covers at least
#: (this × L)² of the view (ours [ASSUMED]; smaller gaps are slivers between parts)
OPENING_MIN_W_L = 0.25
OPENING_MIN_AREA_L = 0.5
#: 1.9 (D1c): the element floor.  An element narrower than this many min traces (the narrowest gap the slicer keeps
#: open: a narrower one is printed over by the trace itself), or judged on at most FLOOR_LAYERS layers, is too small to
#: decide a design: a candidate that closes it says so in its notes ("floor"), and it never stops a design from being
#: offered (ours [ASSUMED]: "a hole under one trace across, or on one or two layers, is reported, never a veto")
FLOOR_TRACES = 1.0
FLOOR_LAYERS = 2


@dataclass
class Element:
    """One design element of a stack (module doc)."""
    kind: str                      # "front" | "side" | "hole" | "bore"
    k0: int
    k1: int
    regions: dict                  # k → hole polygon (hole / bore) or [(lo, hi), …] gap intervals (front / side)
    width_mm: float                # widest: a hole's inscribed diameter, an opening's widest gap
    where_mm: tuple                # (x, y) of a hole; (coordinate along the axis, z) of an opening
    roofed: bool = False
    size: float = 0.0              # Σ area × layer height (mm³) of a hole; Σ gap length × layer height (mm²)
    host_d_mm: float = 0.0         # bores: the column's widest outer equivalent diameter
    share_print0: Optional[float] = None   # open share in the ORIGINAL's own slice (filled by `with_print_shares`)
    # v1.1 fix round 3 (E1) — the hollow's kind and the redesign's verdict
    hollow: Optional[str] = None   # roofed holes: "recess" | "space" (`classify_hollows`)
    facts: dict = field(default_factory=dict)      # the numbers the hollow's kind was decided on
    room: dict = field(default_factory=dict)       # spaces: k → the room's empty region (the hollow + the room below)
    viable: Optional[bool] = None  # None: not tested (judged as v1.1 F1); True / False: `openings.redesign`
    redesign: str = ""             # what kept it: "widened" | "supported" | "pointed" (1.8 E6) | "" (as designed)
    share_redesign: Optional[float] = None         # open share in the redesign's own slice
    share_redesign_design: Optional[float] = None  # … and in its design
    info: dict = field(default_factory=dict)       # the redesign's numbers (widths, columns, why not)
    print0_layers: dict = field(default_factory=dict)  # spaces: k → open share of the room on layer k, original's print
    # 1.8 (E6): spaces — True when no FAIL of the ORIGINAL's own slice hangs over its room (`with_print_shares`,
    # `openings._space_fails`): by the slicer's rule its ceiling is no bridge (it closes within the critical angle down
    # to a last gap the trace closes by itself), so the original keeps the room as it is; None: not measured
    ceiling_ok0: Optional[bool] = None

    @property
    def layers(self) -> int:
        return self.k1 - self.k0 + 1

    @property
    def axis(self) -> int:
        return 0 if self.kind == "front" else 1

    @property
    def is_space(self) -> bool:
        return self.kind == "hole" and self.roofed and self.hollow == "space"

    @property
    def is_socket(self) -> bool:
        """A space that is a blind pocket open to the substrate under its roof, no opening looking in
        (a socket)."""
        return self.is_space and bool((self.facts or {}).get("socket"))

    @property
    def is_recess(self) -> bool:
        return self.kind == "hole" and self.roofed and self.hollow == "recess"

    @property
    def span(self) -> tuple[int, int]:
        """(first, last) layer of what is judged: a space's whole room, else the element's own layers."""
        if self.room:
            return min(self.room), max(self.room)
        return self.k0, self.k1

    @property
    def ref_print(self) -> float:
        """The open share in print a candidate is measured against: the better of the original's own slice and its
        redesign's (v1.1 fix round 3)."""
        p0 = 1.0 if self.share_print0 is None else float(self.share_print0)
        return max(p0, float(self.share_redesign or 0.0))

    def label(self) -> str:
        a, b = self.span
        r = f"layer {a}" if a == b else f"layers {a}–{b}"
        if self.kind in ("front", "side"):
            return f"the {self.kind} opening at {r} ({self.width_mm * 1000:.0f} µm wide)"
        x, y = (round(v * 1000.0) + 0 for v in self.where_mm)        # (+ 0: never "-0")
        if self.is_socket:
            return f"the socket near ({x:.0f}, {y:.0f}) µm at {r} ({self.width_mm * 1000:.0f} µm across)"
        if self.is_space:                              # v1.1 F9 (10): the pane's name, "Room under a roof"
            return f"the room under a roof near ({x:.0f}, {y:.0f}) µm at {r} ({self.width_mm * 1000:.0f} µm across)"
        if self.is_recess:
            return f"the recess near ({x:.0f}, {y:.0f}) µm at {r} ({self.width_mm * 1000:.0f} µm wide)"
        what = "the bore" if self.kind == "bore" else ("the hollow" if self.roofed else "the hole")
        return f"{what} near ({x:.0f}, {y:.0f}) µm at {r} ({self.width_mm * 1000:.0f} µm across)"


# --------------------------------------------------------------------------- #
# views: the design, and the app's own slice (what the .lsp prints)
# --------------------------------------------------------------------------- #
def design_views(stack: SectionStack) -> list:
    """Each layer as designed: its section ∪ its pillar drops."""
    return [layer_geometry(stack, k) for k in range(stack.n_layers)]


def printed_views(result, profile=None) -> list:
    """Each layer as the .lsp prints it (the slice `result` of a stack): every path a bead of the line width along its
    centreline, every pillar drop a disc of its printed radius (v1.6 M1: stroke / 2 + ArcR − droplet / 2,
    `model.printed_arc_radius_mm`; [ASSUMED] as there).  A hole the slicer prints over, a bore in a column printed as one Arc and an opening the beads
    spread into are closed here, as on the substrate."""
    from ..slicer.support import path_coords
    plan = result.plan
    prof = profile if profile is not None else plan.profile
    n = len(plan.layers)
    half = float(prof.line_width_mm) / 2.0
    d = float(prof.droplet_mm)
    lines: dict = {}
    for f in plan.paths:
        if getattr(f, "repeat", 0):
            continue
        c = path_coords(f)
        if not c:
            continue
        g = Point(c[0]) if len(c) == 1 or all(math.isclose(a[0], c[0][0]) and math.isclose(a[1], c[0][1]) for a in c) \
            else LineString(c)
        lines.setdefault(int(f.k), []).append(g)
    discs: dict = {}
    for col in plan.columns:
        r = printed_arc_radius_mm(col.radius_mm, d, prof.arc_stroke_mm)          # v1.6 M1 (was ArcR + d/2)
        for (k, x, y) in col.centers:
            rk = printed_arc_radius_mm(col.radius_at(k), d, prof.arc_stroke_mm) if col.radii else r   # v1.6
            discs.setdefault(int(k), []).append(Point(x, y).buffer(rk, quad_segs=8))
    out = []
    for k in range(n):
        gs = []
        if k in lines:
            gs.extend(shapely.buffer(np.array(lines[k], dtype=object), half, quad_segs=4).tolist())
        gs.extend(discs.get(k, []))
        out.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    return out


# --------------------------------------------------------------------------- #
# finding the elements
# --------------------------------------------------------------------------- #
def _iv_union(iv: list) -> list:
    out: list = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _iv_len(iv: list) -> float:
    return float(sum(b - a for a, b in iv))


def _iv_minus(a: list, b: list) -> list:
    """Intervals of `a` not covered by `b` (both unions)."""
    out = []
    for lo, hi in a:
        cur = lo
        for c, d in b:
            if d <= cur or c >= hi:
                continue
            if c > cur:
                out.append((cur, min(c, hi)))
            cur = max(cur, d)
            if cur >= hi:
                break
        if cur < hi:
            out.append((cur, hi))
    return out


def _extents(g, axis: int) -> list:
    if g is None or g.is_empty:
        return []
    return _iv_union([(p.bounds[axis], p.bounds[axis + 2]) for p in section_parts(g)])


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _body_of_parts(stack: SectionStack) -> Optional[tuple]:
    """(parts per layer, body id per part) when the stack has two or more bodies, else None."""
    from .envelope import label_bodies
    parts, ids, nb = label_bodies(stack)
    return (parts, ids) if nb >= 2 else None


def openings(stack: SectionStack, profile, axis: int, views: Optional[list] = None, *,
             bodies: Optional[tuple] = None) -> list[Element]:
    """The see-through openings of the front (axis 0) or side (axis 1) view, closed above (module doc)."""
    views = design_views(stack) if views is None else views
    n = len(views)
    dz = float(stack.layer_height_mm)
    L = float(profile.line_width_mm)
    ext = [_extents(g, axis) for g in views]
    gaps = [[(a[1], b[0]) for a, b in zip(iv, iv[1:]) if b[0] > a[1] + 1e-9] for iv in ext]
    ids: dict = {}
    nodes: list = []
    for k, gs in enumerate(gaps):
        for i, gp in enumerate(gs):
            ids[(k, i)] = len(nodes)
            nodes.append((k, gp))
    if not nodes:
        return []
    uf = _UF(len(nodes))
    open_top = set()
    for k in range(n):
        for i, (a, b) in enumerate(gaps[k]):
            me = ids[(k, i)]
            if k + 1 >= n or not ext[k + 1]:
                open_top.add(me)
                continue
            up = ext[k + 1]
            if a < up[0][0] or b > up[-1][1]:
                open_top.add(me)
            for j, (c, d) in enumerate(gaps[k + 1]):
                if min(b, d) > max(a, c):
                    uf.union(me, ids[(k + 1, j)])
    bad = {uf.find(i) for i in open_top}
    comp: dict = {}
    for i in range(len(nodes)):
        r = uf.find(i)
        if r not in bad:
            comp.setdefault(r, []).append(i)
    out = []
    for members in comp.values():
        regions: dict = {}
        for i in members:
            k, gp = nodes[i]
            regions.setdefault(k, []).append(gp)
        regions = {k: _iv_union(v) for k, v in regions.items()}
        width = max(b - a for iv in regions.values() for a, b in iv)
        size = sum(_iv_len(iv) for iv in regions.values()) * dz
        if width < OPENING_MIN_W_L * L or size < (OPENING_MIN_AREA_L * L) ** 2:
            continue
        if bodies is not None and _between_bodies(regions, axis, bodies):
            continue
        ks = sorted(regions)
        kw = max(ks, key=lambda k: _iv_len(regions[k]))
        a, b = max(regions[kw], key=lambda t: t[1] - t[0])
        out.append(Element(kind="front" if axis == 0 else "side", k0=ks[0], k1=ks[-1], regions=regions,
                           width_mm=float(width), where_mm=(0.5 * (a + b), float(stack.z_mm[kw]) if kw < len(stack.z_mm)
                                                            else kw * dz), size=float(size)))
    return out


def _between_bodies(regions: dict, axis: int, bodies: tuple) -> bool:
    """True when on most of its layers the parts on the two sides of the gap belong to different bodies (a link)."""
    parts, ids = bodies
    diff = tot = 0
    for k, iv in regions.items():
        if k >= len(parts):
            continue
        ps = parts[k]
        for lo, hi in iv:
            left = [i for i, q in enumerate(ps) if q.bounds[axis + 2] <= lo + 1e-9]
            right = [i for i, q in enumerate(ps) if q.bounds[axis] >= hi - 1e-9]
            if not left or not right:
                continue
            il = max(left, key=lambda i: ps[i].bounds[axis + 2])
            ir = min(right, key=lambda i: ps[i].bounds[axis])
            tot += 1
            diff += int(ids[k][il] != ids[k][ir])
    return tot > 0 and diff > 0.5 * tot


def _inscribed_d(h) -> float:
    try:
        return 2.0 * float(shapely.maximum_inscribed_circle(h, tolerance=max(1e-7, math.sqrt(h.area) * 1e-2)).length)
    except Exception:
        return 2.0 * float(h.area) / max(float(h.length), 1e-12)


def holes(stack: SectionStack, profile, views: Optional[list] = None) -> list[Element]:
    """The holes of the sections joined across layers (roofed or not), bores marked (module doc)."""
    own = views is None
    views = design_views(stack) if own else views
    n = len(views)
    dz = float(stack.layer_height_mm)
    mt = float(profile.min_trace_mm)
    amin = (0.5 * mt) ** 2
    runs = layer_runs(stack) if own else [(k, k + 1) for k in range(n)]
    run_of = {}
    for r, (a, b) in enumerate(runs):
        for k in range(a, b):
            run_of[k] = r
    per: list = [None] * n                      # k → [(hole, host)]
    for a, b in runs:
        hs = []
        g = views[a]
        parts = section_parts(g) if (g is not None and not g.is_empty) else []
        for i, p in enumerate(parts):
            for ring in p.interiors:
                h = Polygon(ring)
                if h.area < amin:
                    continue
                # a hole that holds another part (a link's eye around another body's tongue, a socket) is a joint,
                # not an empty opening: the solid body fills it on purpose (the manta)
                if any(j != i and h.contains(q.representative_point()) for j, q in enumerate(parts)):
                    continue
                hs.append((h, p))
        for k in range(a, b):
            per[k] = hs
    base, idx = [], 0
    for hs in per:
        base.append(idx)
        idx += len(hs)
    if idx == 0:
        return []
    uf = _UF(idx)
    for k in range(1, n):
        lo, hi = per[k - 1], per[k]
        if not lo or not hi:
            continue
        if run_of.get(k) == run_of.get(k - 1):
            for i in range(len(hi)):
                uf.union(base[k - 1] + i, base[k] + i)
            continue
        tree = shapely.STRtree([h for h, _ in lo])
        for j, (h, _) in enumerate(hi):
            for i in tree.query(h, predicate="intersects"):
                if lo[int(i)][0].intersection(h).area > 1e-14:
                    uf.union(base[k - 1] + int(i), base[k] + j)
    comp: dict = {}
    for k, hs in enumerate(per):
        for i in range(len(hs)):
            comp.setdefault(uf.find(base[k] + i), []).append((k, i))
    pmax = float(profile.pillar_max_diam_mm)
    out = []
    for members in comp.values():
        regions: dict = {}
        hosts: dict = {}
        for k, i in members:
            h, p = per[k][i]
            regions.setdefault(k, []).append(h)
            hosts.setdefault(k, []).append(p)
        regions = {k: (v[0] if len(v) == 1 else as_section(shapely.union_all(v))) for k, v in regions.items()}
        ks = sorted(regions)
        # roofed: every layer where the hole ends is covered by the layer above
        tops = [k for k in ks if (k + 1) not in regions or not regions[k + 1].intersects(regions[k])]
        roofed = True
        for k in tops:
            h = regions[k]
            if k + 1 >= n or views[k + 1] is None or views[k + 1].is_empty:
                roofed = False
                break
            cov = float(h.intersection(views[k + 1]).area) / max(float(h.area), 1e-18)
            if cov < ROOFED_SHARE:
                roofed = False
                break
        kw = max(ks, key=lambda k: regions[k].area)
        c = regions[kw].representative_point() if regions[kw].geom_type != "Polygon" else regions[kw].centroid
        width = max(_inscribed_d(h) for h in (section_parts(regions[kw]) or [regions[kw]]))
        size = sum(float(regions[k].area) for k in ks) * dz
        kind = "hole"
        host_d = 0.0
        if not roofed and len(ks) >= BORE_MIN_LAYERS:
            from ..slicer.slice import polygon_mrr_dims
            ds = []
            for k in ks:
                ext = Polygon(hosts[k][0].exterior)
                s, l_ = polygon_mrr_dims(ext)
                dq = 2.0 * math.sqrt(max(ext.area, 0.0) / math.pi)
                if s > 0 and l_ / s <= BORE_HOST_ASPECT and dq <= BORE_HOST_PILLARS * pmax:
                    ds.append(dq)
            if len(ds) >= BORE_HOST_SHARE * len(ks):
                kind = "bore"
                host_d = float(np.median(ds))              # the column's typical outer diameter
        out.append(Element(kind=kind, k0=ks[0], k1=ks[-1], regions=regions, width_mm=float(width),
                           where_mm=(float(c.x), float(c.y)), roofed=roofed, size=float(size),
                           host_d_mm=float(host_d)))
    out.sort(key=lambda e: (e.k0, e.where_mm))
    return out


def find_elements(stack: SectionStack, profile, *, views: Optional[list] = None) -> list[Element]:
    """Every element of a stack: front and side openings, holes (roofed or not), bores."""
    views = design_views(stack) if views is None else views
    bodies = None
    try:
        bodies = _body_of_parts(stack)
    except Exception:
        bodies = None
    return (openings(stack, profile, 0, views, bodies=bodies) + openings(stack, profile, 1, views, bodies=bodies)
            + holes(stack, profile, views))


def counts(elements: Sequence[Element]) -> dict:
    """{"openings_front", "openings_side", "bores", "hollows"} — the element counts metrics.elements adds."""
    return {"openings_front": sum(1 for e in elements if e.kind == "front"),
            "openings_side": sum(1 for e in elements if e.kind == "side"),
            "bores": sum(1 for e in elements if e.kind == "bore"),
            "hollows": sum(1 for e in elements if e.kind == "hole" and e.roofed)}


# --------------------------------------------------------------------------- #
# v1.1 fix round 3 (E1): a recess may be filled, a bridged space is kept
# --------------------------------------------------------------------------- #
def _opening_looks_in(e: Element, opens: Sequence[Element], F) -> bool:
    """A front / side see-through opening that reaches up to the hollow's first layers and whose gap lies across the
    hollow's footprint `F` along the opening's axis (a window or a door into a room)."""
    for o in opens:
        if o.k1 < e.k0 - 2 or o.k0 > e.k0 - 1:
            continue
        kt = min(o.k1, e.k0 - 1)
        ivs = o.regions.get(kt) or o.regions.get(max(o.regions))
        lo, hi = F.bounds[o.axis], F.bounds[o.axis + 2]
        if any(min(b, hi) > max(a, lo) for a, b in ivs):
            return True
    return False


def classify_hollows(elements: Sequence[Element], stack: SectionStack, profile, *,
                     views: Optional[list] = None) -> list[Element]:
    """Every roofed hollow of `elements` sorted into a "recess" or a "space" (module doc; numbers in ``facts``), and a
    space's whole room (``room``: the hollow plus the room below it, down to where the footprint is mostly material).
    Returns `elements`.  The rule (ours [ASSUMED]):

    * an opening looks in — the hollow's walls continue on the layer below (WALLED_SHARE of its rim) and its footprint
      is open there (BELOW_OPEN_SHARE: the room goes on down, out through a window or a door), or a front / side
      opening's gap lies across it — → space;
    * else open below (on the substrate, or an underside whose rim has no walls under it), no deeper than
      RECESS_DEPTH_FACTOR × max(stroke width, one printed line) and its strokes at most RECESS_MAX_STROKE_L printed
      lines wide → recess (lettering);
    * else → space (a closed room, a deep pocket, or unsure: kept)."""
    dv = design_views(stack) if views is None else views
    n = len(dv)
    dz = float(stack.layer_height_mm)
    L = float(profile.line_width_mm)
    opens = [o for o in elements if o.kind in ("front", "side")]
    for e in elements:
        if e.kind != "hole" or not e.roofed:
            continue
        F = e.regions[e.k0]
        fa = max(float(F.area), 1e-18)
        if e.k0 == 0 or e.k0 - 1 >= n:
            below_void, walled = 1.0, 0.0
        else:
            g = dv[e.k0 - 1]
            if g is None or g.is_empty:
                below_void, walled = 1.0, 0.0
            else:
                below_void = float(F.difference(g).area) / fa
                rim = F.boundary
                walled = float(rim.intersection(g.buffer(WALL_REACH_L * L, quad_segs=4)).length) / \
                    max(float(rim.length), 1e-12)
        looks_in = (e.k0 >= 1 and below_void >= BELOW_OPEN_SHARE and walled >= WALLED_SHARE) \
            or _opening_looks_in(e, opens, F)
        depth_um = e.layers * dz * 1000.0
        stroke_um = e.width_mm * 1000.0
        shallow = depth_um <= RECESS_DEPTH_FACTOR * max(stroke_um, L * 1000.0)
        thin = stroke_um <= RECESS_MAX_STROKE_L * L * 1000.0
        open_below = below_void >= BELOW_OPEN_SHARE and (e.k0 == 0 or walled < WALLED_SHARE)
        e.hollow = "recess" if (not looks_in and open_below and shallow and thin) else "space"
        lim_um = RECESS_DEPTH_FACTOR * max(stroke_um, L * 1000.0)
        if looks_in:
            rule = "an opening looks in"
        elif e.hollow == "recess":
            rule = f"open below and {depth_um:.0f} µm deep ≤ {lim_um:.0f} µm"
        elif below_void < BELOW_OPEN_SHARE:
            rule = "closed below (a room with a floor)"
        elif not shallow:
            rule = f"{depth_um:.0f} µm deep > {lim_um:.0f} µm"
        elif not thin:
            rule = f"{stroke_um:.0f} µm wide > {RECESS_MAX_STROKE_L:g} printed lines: a pocket, not lettering"
        else:
            rule = "walls under its rim but no opening: unsure, kept"
        e.facts = {"depth_layers": e.layers, "depth_um": round(depth_um, 1), "stroke_um": round(stroke_um, 1),
                   "below_open": round(below_void, 3), "walled": round(walled, 3), "looks_in": bool(looks_in),
                   "on_substrate": e.k0 == 0, "rule": rule}
        if e.hollow == "space":
            room = dict(e.regions)
            k = e.k0 - 1
            while k >= 0:
                g = dv[k]
                void = F if (g is None or g.is_empty) else as_section(F.difference(g))
                if void.is_empty or float(void.area) < BELOW_OPEN_SHARE * fa:
                    break
                room[k] = void
                k -= 1
            e.room = room
            # 1.8 (E6 stage B): a SEALED space — nothing of its room meets the outside in the design (a cavity inside the
            # part): its open share is the share of its room left empty, not the share connected to the outside (which
            # is 0 for it by definition, so it could never be kept)
            e.facts["sealed"] = bool(_space_open_layers(e, dv)[0] <= 0.0)
            # a socket: its room reaches the substrate (open at layer 0) and no opening looks in
            if not looks_in and min(room) == 0:
                e.facts["socket"] = True
                e.facts["rule"] = (f"a blind pocket open to the substrate under its roof ({depth_um:.0f} µm deep, "
                                   f"{stroke_um:.0f} µm across), no opening looking in: a socket")
    return list(elements)


def recesses_where(js: Sequence[dict]) -> str:
    """"in the bottom" when every recess of `js` starts on the substrate, else "in an underside"."""
    return "in the bottom" if js and all(int(j.get("k0", 1)) == 0 for j in js) else "in an underside"


# --------------------------------------------------------------------------- #
# judging
# --------------------------------------------------------------------------- #
def _regions_of(e: Element) -> dict:
    """What is judged: a space's whole room, else the element's own regions."""
    return e.room if e.room else e.regions


def _space_open_share(e: Element, views: list) -> float:
    """The share of a space's room that is empty in `views` AND connected to the outside — through an opening on its
    own layer, or through the empty room above or below such a layer (v1.1 fix round 3: a support's sealed cavity
    inside the room is not the room kept open)."""
    return _space_open_layers(e, views)[0]


def _space_open_layers(e: Element, views: list) -> tuple[float, dict]:
    """(`_space_open_share`, {k: the same share on layer k}).  1.8 (E6): a sealed space (``facts["sealed"]``) — the
    share of its room left empty."""
    room = e.room
    ks = sorted(room)
    if (e.facts or {}).get("sealed"):
        tot = kept = 0.0
        per: dict = {}
        for k in ks:
            reg = room[k]
            a = float(reg.area)
            g = views[k] if k < len(views) else None
            ka = a if g is None or g.is_empty else float(reg.difference(g).area)
            tot += a
            kept += ka
            per[k] = ka / a if a > 0 else 1.0
        return (kept / tot if tot > 0 else 1.0), per
    foot = shapely.union_all([g for g in room.values() if g is not None and not g.is_empty])
    x0, y0, x1, y1 = foot.bounds
    pad = max(x1 - x0, y1 - y0) * 0.5 + 0.05
    frame = shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    edge = frame.exterior
    comps: dict = {}                                   # k → [(component, open?)]
    for k in ks:
        g = views[k] if k < len(views) else None
        void = frame if g is None or g.is_empty else frame.difference(g)
        cs = [c for c in section_parts(as_section(void)) if c.intersects(room[k])]
        comps[k] = [[c, bool(k == 0 or c.intersects(edge))] for c in cs]      # (layer 0 is open to the substrate)
    for _ in range(4):                                 # the empty room above / below an open one is open too
        changed = False
        for order in (ks, ks[::-1]):
            for k in order:
                for item in comps[k]:
                    if item[1]:
                        continue
                    for kk in (k - 1, k + 1):
                        if any(o[1] and o[0].intersects(item[0]) and o[0].intersection(item[0]).area > 1e-14
                               for o in comps.get(kk, [])):
                            item[1] = changed = True
                            break
        if not changed:
            break
    tot = kept = 0.0
    per: dict = {}
    for k in ks:
        reg = room[k]
        a = float(reg.area)
        tot += a
        op = [c for c, o in comps[k] if o]
        ka = float(reg.intersection(shapely.union_all(op)).area) if op else 0.0
        kept += ka
        per[k] = ka / a if a > 0 else 1.0
    return (kept / tot if tot > 0 else 1.0), per


def open_share(e: Element, views: list) -> float:
    """The share of element `e` still open (no material) in `views` (one geometry per layer, same layer grid); a
    space is judged on its whole room, and only where it is connected to the outside (`_space_open_share`)."""
    if e.is_space and e.room:
        return _space_open_share(e, views)
    tot = kept = 0.0
    for k, reg in _regions_of(e).items():
        if e.kind in ("front", "side"):
            ln = _iv_len(reg)
            tot += ln
            if k >= len(views):
                kept += ln
                continue
            kept += _iv_len(_iv_minus(reg, _extents(views[k], e.axis)))
        else:
            a = float(reg.area)
            tot += a
            if k >= len(views) or views[k] is None or views[k].is_empty:
                kept += a
                continue
            kept += float(reg.difference(views[k]).area)
    return kept / tot if tot > 0 else 1.0


def with_print_shares(elements: list[Element], result, profile=None) -> list[Element]:
    """Each element's open share in `result` (the ORIGINAL's own slice) — `Element.share_print0`."""
    pv = printed_views(result, profile)
    for e in elements:
        if e.is_space and e.room:
            e.share_print0, e.print0_layers = _space_open_layers(e, pv)
            e.ceiling_ok0 = _ceiling_holds(e, result, profile)
        else:
            e.share_print0 = open_share(e, pv)
    return elements


def _ceiling_holds(e: Element, result, profile=None) -> Optional[bool]:
    """1.8 (E6): True when no FAIL of `result` (the ORIGINAL's own slice) hangs over space `e`'s room — the test
    `openings.redesign` judges a support by (`openings._space_fails`, half a step in from the room's edge); None when
    it cannot be told (no profile)."""
    prof = profile if profile is not None else getattr(getattr(result, "plan", None), "profile", None)
    if prof is None:
        return None
    from .openings import _space_fails, step_mm
    return not _space_fails(result, e, 0.5 * step_mm(prof, float(prof.layer_height_mm)))


#: a layer of a space counts as filled in a candidate when at most this share of its room is open in its print while
#: the original's print kept more than FILLED_WAS_OPEN of it open (ours [ASSUMED])
FILLED_LAYER_SHARE = 0.05
FILLED_WAS_OPEN = 0.25


def filled_runs(e: Element, per_print: dict, per_design: dict) -> tuple[list, Optional[int]]:
    """([(first, last, "support" | "print")], open_to) — the runs of a space's layers the candidate fills: closed in its
    print (≤ FILLED_LAYER_SHARE) where the original's print kept the room open (> FILLED_WAS_OPEN); "support" when the
    candidate's design is closed there too (material added), "print" when only its print is.  `open_to`: the highest
    open layer below a run that reaches the room's top (the room is open up to there), else None."""
    ks = sorted(per_print)
    p0 = e.print0_layers or {}
    filled = [k for k in ks if per_print[k] <= FILLED_LAYER_SHARE and p0.get(k, 1.0) > FILLED_WAS_OPEN]
    runs: list = []
    for k in filled:
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    out = []
    for a, b in runs:
        n_des = sum(1 for k in range(a, b + 1) if per_design.get(k, 1.0) <= FILLED_LAYER_SHARE)
        out.append((a, b, "support" if 2 * n_des >= (b - a + 1) else "print"))
    open_to = None
    if out:
        a, b, _ = out[-1]
        above_open = [k for k in ks if k > b and per_print[k] > FILLED_LAYER_SHARE and p0.get(k, 1.0) > FILLED_WAS_OPEN]
        below_open = [k for k in ks if k < a and per_print[k] > FILLED_LAYER_SHARE]
        if not above_open and below_open:
            open_to = max(below_open)
    return out, open_to


def filled_words(runs: Sequence, open_to: Optional[int]) -> str:
    """"open up to layer 168, its top (layers 169–190) filled by the support" — the runs of `filled_runs` in words."""
    def r(a, b):
        return f"layer {a}" if a == b else f"layers {a}–{b}"

    def by(how):
        return "filled by the support" if how == "support" else "closed in print"
    bits = []
    rest = [tuple(x) for x in runs]
    if open_to is not None and rest:
        a, b, how = rest.pop()
        bits.append(f"open up to layer {open_to}, its top ({r(a, b)}) {by(how)}")
    for a, b, how in rest[:2]:
        bits.append(f"{r(a, b)} {by(how)}")
    if len(rest) > 2:
        bits.append(f"{len(rest) - 2} more run{'s' if len(rest) > 3 else ''} of layers filled")
    return "; ".join(bits)


def stays_open_at_um(e: Element, profile, height_um: float) -> Optional[float]:
    """The height (µm, rounded up to 10) at which element `e` would stay open in print, scaled uniformly (ours
    [ASSUMED]): a hole needs the min trace (the slicer prints over a narrower one); a bore also needs its column wider
    than the pillar size (else it prints as one Arc per layer); a front / side opening one line width plus the min trace
    (the beads spread half a line into it from each side).  None for a roofed hollow (no size helps) or no width."""
    if e.roofed or e.width_mm <= 0 or height_um <= 0:
        return None
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    if e.kind in ("front", "side"):
        s = (L + mt) / e.width_mm
    else:
        s = BORE_WIDTH_MARGIN * mt / e.width_mm
        if e.kind == "bore" and e.host_d_mm > 0:
            s = max(s, BORE_WIDTH_MARGIN * float(profile.pillar_max_diam_mm) / e.host_d_mm)
    if s <= 1.0:
        return None
    return float(math.ceil(height_um * s / 10.0) * 10.0)


#: the mouth of a socket: its lowest layers, this share of its depth (at least one layer) — where a pin goes in (ours
#: [ASSUMED]); a candidate whose own walls leave it under MOUTH_NARROW of the original's width there is "narrower"
MOUTH_SHARE = 0.25
MOUTH_NARROW = 0.95


def socket_mouth_um(e: Element, views: list) -> Optional[dict]:
    """How wide socket `e` is near its mouth in `views` (a candidate's design), the column in it aside: {"k", "before_um",
    "after_um"} at the layer of its lowest MOUTH_SHARE where the candidate's walls narrow it most (the socket's outline
    in the design — the empty region's outer ring, so a column standing in it does not count), or None when nothing
    is measured (v1.1 F9: SYNTH_pocket_block's hollow support left the pocket ≈ 41 % of its area)."""
    regs = _regions_of(e)
    ks = sorted(regs)
    if not ks:
        return None
    n = max(1, int(round(MOUTH_SHARE * len(ks))))
    best = None
    for k in ks[:n]:
        reg = regs[k]
        if reg is None or reg.is_empty:
            continue
        d0 = _inscribed_d(reg)
        if d0 <= 0:
            continue
        g = views[k] if k < len(views) else None
        empty = reg if g is None or g.is_empty else reg.difference(g)
        outline = shapely.union_all([Polygon(p.exterior) for p in section_parts(as_section(empty))]) \
            if not empty.is_empty else None
        d1 = _inscribed_d(outline) if outline is not None and not outline.is_empty else 0.0
        if best is None or d1 / d0 < best[0]:
            best = (d1 / d0, k, d0, d1)
    if best is None:
        return None
    return {"k": int(best[1]), "k0": int(ks[0]), "before_um": round(best[2] * 1000.0, 1),
            "after_um": round(best[3] * 1000.0, 1)}


def mouth_narrower(m: Optional[dict]) -> bool:
    """True when `socket_mouth_um` says the candidate's walls narrow the socket (v1.1 F9)."""
    return bool(m) and float(m["after_um"]) < MOUTH_NARROW * float(m["before_um"]) and \
        float(m["before_um"]) - float(m["after_um"]) >= 1.0


def mouth_words(m: Optional[dict]) -> str:
    """"its walls grow inward, 280 → 180 µm across at its mouth (layer 0)" ("near its mouth" above its first layer)
    when narrower, else ""."""
    if not mouth_narrower(m):
        return ""
    at = "at" if int(m["k"]) == int(m.get("k0", m["k"])) else "near"
    return (f"its walls grow inward, {float(m['before_um']):.0f} → {float(m['after_um']):.0f} µm across {at} its mouth "
            f"(layer {int(m['k'])})")


def below_floor(e: Element, profile) -> str:
    """1.9 (D1c): why element `e` is under the element floor, in plain words ("16 µm across, under one trace (30 µm)" /
    "on 1 layer"), or "" when it is not.  The width is the element's widest opening (a hole's or bore's inscribed
    diameter, an opening's widest gap); the layers are the ones it is judged on (a room's whole span)."""
    if e.is_recess:                                    # (a recess may be filled anyway: no floor needed)
        return ""
    mt = float(profile.min_trace_mm)
    bits = []
    if e.width_mm < FLOOR_TRACES * mt:
        bits.append(f"{e.width_mm * 1000:.0f} µm across, under one trace ({FLOOR_TRACES * mt * 1000:.0f} µm)")
    a, b = e.span
    n = int(b) - int(a) + 1
    if n <= FLOOR_LAYERS:
        bits.append(f"on {n} layer{'s' if n != 1 else ''}")
    return " and ".join(bits)


def judge(original_elements: Sequence[Element], cand_stack: SectionStack, cand_result, profile, *,
          height_um: float, skip_kinds: Sequence[str] = (), views: Optional[tuple] = None,
          socket_column: bool = False) -> list[dict]:
    """Every element of the original in the candidate: [{kind, k0, k1, status, share_design, share_print,
    share_original_print, width_um, where_um, text}].  Status (ours [ASSUMED] thresholds, module doc):

    * "kept" — open in the candidate's design (≥ KEEP_SHARE) and, in its own slice, at least KEEP_SHARE of what the
      original's own slice keeps open (or KEEP_PRINT_MIN of it, whichever is less); "narrower" when that is under half
      of it (kept, said);
    * "lost" — the original's own slice prints it (≥ PRINTABLE_SHARE open) and this candidate closes it: the gate's
      case (repaired, or not offered with the reason);
    * "too_small" — the original's own slice already prints it closed and it is narrower than the profile prints at this
      size (the line names about which height would keep it); "closed_before" — the same, for a wide one the slicer
      mostly prints over;
    * "roofed" — a hollow under a flat ceiling that the support had to fill (no size helps);
    * "floor" (1.9, D1c) — what would be "lost", for an element under the element floor (`below_floor`): said in the
      notes, never the gate's case (the record then also holds "floor_why").

    `skip_kinds`: kinds a pattern operator re-tiled on purpose (its own report states the new count); `views` =
    (design views, printed views) when the caller has them."""
    if views is not None:
        dv, pv = views
    else:
        dv = design_views(cand_stack)
        pv = printed_views(cand_result, profile) if cand_result is not None else dv
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    out = []
    for e in original_elements:
        if e.kind in skip_kinds:
            continue
        runs, open_to = [], None
        if e.is_space and e.room:
            sd, per_d = _space_open_layers(e, dv)
            sp, per_p = _space_open_layers(e, pv)
            runs, open_to = filled_runs(e, per_p, per_d)
        else:
            sd = open_share(e, dv)
            sp = open_share(e, pv)
        p0 = e.share_print0 if e.share_print0 is not None else 1.0
        if e.is_recess:                                # lettering may be filled
            status = "kept" if (sd >= KEEP_SHARE and sp >= KEEP_SHARE) else "recess"
        elif e.viable is None:                         # judged without a redesign: v1.1 F1's statuses
            if p0 >= PRINTABLE_SHARE:
                ok = sd >= KEEP_SHARE and sp >= min(KEEP_SHARE * p0, KEEP_PRINT_MIN)
                status = ("narrower" if sp < 0.5 * p0 else "kept") if ok else ("roofed" if e.roofed else "lost")
            else:
                ok = sd >= KEEP_SHARE and sp >= KEEP_SHARE
                if ok:
                    status = "kept"
                elif e.roofed:
                    status = "roofed"
                else:
                    narrow = (e.width_mm < L + mt) if e.kind in ("front", "side") else \
                        (e.kind == "bore" or e.width_mm < BORE_WIDTH_MARGIN * mt)
                    status = "too_small" if narrow else "closed_before"
        elif not e.viable:                             # no redesign prints it open: it may be filled
            status = "kept" if (sd >= KEEP_SHARE and sp >= KEEP_SHARE) else "filled"
        else:                                          # viable: every offered candidate keeps it (narrower is fine)
            ref = e.ref_print
            rdd = 1.0 if e.share_redesign_design is None else min(1.0, float(e.share_redesign_design))
            ok = sd >= KEEP_SHARE * rdd and sp >= min(KEEP_SHARE * ref, KEEP_PRINT_MIN)
            if ok:
                status = e.redesign or ("narrower" if sp < 0.5 * ref else "kept")
                if status.startswith("pointed"):       # 1.8 (E6): "pointed cut" / "pointed add" → one status
                    status = "pointed"
                if socket_column and status == "clear":    # the column version of a clear socket
                    status = "supported"
            else:
                status = "lost"
        floor_why = below_floor(e, profile) if status == "lost" else ""
        if floor_why:                                  # 1.9 (D1c): too small to decide a design — reported only
            status = "floor"
        if runs and status in ("kept", "narrower"):    # a room kept only in part: said with its layers (a room the
            status = "part_filled"                     # redesign holds open stays "supported", its words say them)
        elif e.is_space and status == "kept" and sp < 0.5 * p0:      # more than half of its open share lost
            status = "narrower"
        a, b = e.span
        at = None
        mouth = socket_mouth_um(e, dv) if e.is_socket else None
        if status == "too_small":
            at = stays_open_at_um(e, profile, height_um)
        elif status == "filled":
            at = e.info.get("stays_open_at_um")
        out.append({"kind": e.kind, "k0": a, "k1": b, "status": status, "share_design": round(sd, 3),
                    "share_print": round(sp, 3), "share_original_print": round(p0, 3),
                    "width_um": round(e.width_mm * 1000.0, 1),
                    "where_um": [round(e.where_mm[0] * 1000.0, 1), round(e.where_mm[1] * 1000.0, 1)],
                    "roofed": bool(e.roofed), "hollow": e.hollow, "viable": e.viable, "redesign": e.redesign,
                    "share_redesign": (None if e.share_redesign is None else round(float(e.share_redesign), 3)),
                    "depth_um": e.facts.get("depth_um") if e.facts else None,
                    "needs_um": e.info.get("needs_um"), "has_um": e.info.get("has_um"),
                    "after_um": e.info.get("after_um"), "wall_um": e.info.get("wall_um"),
                    "outer_um": e.info.get("outer_um"), "model_outer_um": e.info.get("model_outer_um"),
                    "columns": e.info.get("columns"),
                    "stays_open_at_um": at,
                    "filled_runs": [list(r_) for r_ in runs] or None, "open_to": open_to,
                    "socket": bool(e.is_socket), "clear_why": e.info.get("clear_why"),
                    "clear_layer": ((e.info.get("clear_try") or {}).get("first") or (None,))[0],
                    # v1.1 F9 (8 / 10): the layers the clear version fails, the roof's layer, and how much the
                    # candidate's own walls narrow the socket's mouth (wording only: no status depends on them)
                    "clear_runs": (e.info.get("clear_try") or {}).get("runs") if e.is_socket else None,
                    "roof_layer": int(b) if e.is_socket else None,
                    "mouth_um": mouth,
                    "text": _sentence(e, status, sp, p0, profile, height_um, runs=runs, open_to=open_to,
                                      mouth=mouth, floor_why=floor_why)})
        if floor_why:                                  # (only on such a record: every other record is as before)
            out[-1]["floor_why"] = floor_why
    return out


def lost_in_design(original_elements: Sequence[Element], cand_stack: SectionStack, profile, *,
                   skip_kinds: Sequence[str] = ()) -> list[Element]:
    """The elements `judge` will call "lost" in any design that only ADDS material to `cand_stack`, decided on the
    design alone (no slice): its open share on the design, measured where the design is sure to stay material, is
    already under what `judge` asks of the design (KEEP_SHARE, × the redesign's own share for a viable element).

    Why it holds after the steps that follow a chain's operators: the repair only adds (``repair`` module doc), the
    steady posts widen a post's drop sections, and the offer gate's one redesign is the design as its STL reopens
    (`stack.plain_stack`: islands under the noise area dropped, outlines opened and closed by MESH_HAIRLINE_MM, points
    closer than MESH_MIN_EDGE_MM merged) with repairs added.  So each layer here is the design without its islands
    under the noise area, eroded by MESH_HAIRLINE_MM + MESH_MIN_EDGE_MM: material every later design keeps.  Every
    open share `judge` measures on the design (an element's area, its extent across an opening, a room's part joined
    to the outside) can only shrink when material is added, so it is at most the one measured here."""
    from .stack import MESH_HAIRLINE_MM, MESH_MIN_EDGE_MM, noise_limits
    area_min = float(noise_limits(cand_stack, profile)["noise_area_mm2"])
    eps = float(MESH_HAIRLINE_MM) + float(MESH_MIN_EDGE_MM)
    views = []
    for k in range(cand_stack.n_layers):
        g = layer_geometry(cand_stack, k)
        parts = [p for p in section_parts(g) if float(p.area) >= area_min] if g is not None and not g.is_empty else []
        views.append(as_section(shapely.union_all(parts).buffer(-eps, quad_segs=2)) if parts else EMPTY)
    out = []
    for e in original_elements:
        if e.kind in skip_kinds or e.is_recess:
            continue
        sd = open_share(e, views)
        p0 = e.share_print0 if e.share_print0 is not None else 1.0
        if e.viable is None:
            lost = p0 >= PRINTABLE_SHARE and not e.roofed and sd < KEEP_SHARE
        elif not e.viable:
            lost = False
        else:
            rdd = 1.0 if e.share_redesign_design is None else min(1.0, float(e.share_redesign_design))
            lost = sd < KEEP_SHARE * rdd
        if lost and below_floor(e, profile):           # 1.9 (D1c): judged "floor", never "lost"
            lost = False
        if lost:
            out.append(e)
    return out


#: the statuses that are said in the candidate's warnings (one line per kind of statement, grouped)
SAID = ("lost", "narrower", "part_filled", "too_small", "closed_before", "roofed", "widened", "supported", "clear",
        "pointed",
        "filled", "recess", "floor")


def why_not_text(e: Element) -> str:
    """Why element `e` is not viable, with its numbers (from ``e.info``): what it needs, what it has and, when a size
    would print it open, about which height."""
    i = e.info or {}
    if i.get("why"):
        return str(i["why"]) + (f" (would print open at about {i['stays_open_at_um']:,.0f} µm tall)"
                                 if i.get("stays_open_at_um") else "")
    bits = []
    if i.get("needs_um") is not None and i.get("has_um") is not None:
        bits.append(f"needs ≥ {i['needs_um']:.0f} µm, has {i['has_um']:.0f} µm")
    if i.get("room_um") is not None:
        bits.append(f"{i['room_um']:.0f} µm to the next part for a {i.get('wall_um', 0):.0f} µm wall")
    s = "; ".join(bits) or "no redesign prints it open at this size"
    if i.get("stays_open_at_um"):
        s += f" (would print open at about {i['stays_open_at_um']:,.0f} µm tall)"
    return s


#: an element the original's print kept under this share open, and the candidate's print opens by at least OPENED_GAIN
#: more, is said to be "opened" (not "kept") — the pane's rule (gui.optimizer._el_status), ours [ASSUMED]
OPENED_BELOW = 0.5
OPENED_GAIN = 0.25


def opened_now(p0: float, sp: float) -> bool:
    """True when the original's print kept the element mostly closed and this print clearly opens it (v1.1 F9)."""
    return float(p0) < OPENED_BELOW and float(sp) >= float(p0) + OPENED_GAIN


def _sentence(e: Element, status: str, sp: float, p0: float, profile, height_um: float, *, runs: Sequence = (),
              open_to: Optional[int] = None, mouth: Optional[dict] = None, floor_why: str = "") -> str:
    lab = e.label()
    if status == "floor":                              # 1.9 (D1c)
        return (f"closes {lab}: below the element floor ({floor_why}), so it is reported and does not decide the "
                f"design ({100 * p0:.0f} % open in the original's print, {100 * sp:.0f} % in this one)")
    narrow = mouth_words(mouth) if e.is_socket else ""
    if narrow and status in ("kept", "narrower"):      # v1.1 F9 (8): a socket its candidate's walls narrow
        return f"keeps {lab}, narrower: {narrow}; {100 * sp:.0f} % open in print ({100 * p0:.0f} % on the original's)"
    if status == "part_filled":
        return (f"keeps {lab} only in part — {filled_words(runs, open_to)} ({100 * sp:.0f} % open in print, "
                f"{100 * p0:.0f} % on the original's)")
    if status == "kept":
        return f"keeps {lab} ({100 * sp:.0f} % open in print, {100 * p0:.0f} % on the original's)"
    if status == "narrower":
        return f"keeps {lab}, narrower: {100 * sp:.0f} % open in print ({100 * p0:.0f} % on the original's)"
    if status == "widened":
        i = e.info or {}
        size = ""
        if e.kind == "bore" and i.get("outer_um") and i.get("model_outer_um"):      # v1.5 (B1): the column's size
            size = "; " + column_size_words(float(i["model_outer_um"]) / 1000.0, float(i["outer_um"]) / 1000.0,
                                            profile).replace("×", f"its column {float(i['outer_um']):.0f} µm, ×", 1)
        if float(i.get("after_um") or 0) <= float(i.get("has_um") or 0) + 0.5:     # wide enough: only its wall grew
            # v1.1 F9 (10): one the original printed closed is opened, not "kept" (as the pane says it)
            verb = "opens" if opened_now(p0, sp) else "keeps"
            return (f"{verb} {lab}: its wall thickened to ≥ {i.get('wall_um', 0):.0f} µm, {100 * sp:.0f} % open in "
                    f"print ({100 * p0:.0f} % before)" + size)
        return (f"keeps {lab}: widened to {i.get('after_um', 0):.0f} µm with a wall of ≥ {i.get('wall_um', 0):.0f} µm, "
                f"{100 * sp:.0f} % open in print ({100 * p0:.0f} % before)" + size)
    if status == "supported":
        i = e.info or {}
        n = int(i.get("columns") or 0)
        if e.is_socket:
            return (f"keeps {lab} with a column standing in it" + (f" and {narrow}" if narrow else "")
                    + f" — it no longer takes a pin ({100 * sp:.0f} % open in print, {100 * p0:.0f} % before)"
                    + (f"; kept clear it does not print: {i['clear_why']}" if i.get("clear_why") else ""))
        return (f"keeps {lab} open: the ceiling stands on {n} column{'s' if n != 1 else ''} with corbelled capitals at "
                f"≥ {float(profile.critical_angle_deg):g}°"
                + (" (its ceiling is a bridge)" if e.ceiling_ok0 is False else "")
                + (f"; {filled_words(runs, open_to)}" if runs else "")
                + f", {100 * sp:.0f} % open in print ({100 * p0:.0f} % before)")
    if status == "pointed":                           # 1.8 (E6 stage B)
        i = e.info or {}
        how = "its top cut to a point in the material above" if e.redesign == "pointed cut" else \
            "a pointed ceiling added inside, under its flat roof"
        return (f"keeps {lab}: {how}, closing at ≥ {float(profile.critical_angle_deg):g}° (no bridge)"
                + (f", {narrow}" if narrow else "") + f" ({100 * sp:.0f} % open in print, {100 * p0:.0f} % before)")
    if status == "clear":
        return (f"keeps {lab} clear: its roof pointed at ≥ {float(profile.critical_angle_deg):g}°, no column in it"
                + (f", {narrow}" if narrow else "") + f" ({100 * sp:.0f} % open in print, {100 * p0:.0f} % before)")
    if status == "filled":
        return f"fills {lab}: {why_not_text(e)}"
    if status == "recess":
        f = e.facts or {}
        if e.span[0] == 0:                             # v1.1 F9 (10): in the bottom face, under no ceiling
            return (f"fills {lab}: a shallow recess in the bottom face ({f.get('depth_um', 0):.0f} µm deep, like "
                    f"lettering cut into the base), printed solid")
        return (f"fills {lab}: a shallow recess ({f.get('depth_um', 0):.0f} µm deep, like lettering) under a flat "
                f"ceiling")
    if status == "roofed":
        return (f"fills {lab} under its flat ceiling: a flat ceiling cannot print over a hollow at any size "
                f"(the openings that look into it stay open)")
    if status == "too_small":
        at = stays_open_at_um(e, profile, height_um)
        why = {"front": "narrower than one printed line plus the min trace",
               "side": "narrower than one printed line plus the min trace",
               "bore": ("narrower than the min trace" if e.width_mm < float(profile.min_trace_mm)
                        else "in a column the slicer prints as one drop per layer"),
               "hole": "narrower than the min trace"}[e.kind]
        if e.kind == "bore" and e.width_mm < float(profile.min_trace_mm):
            why += ", in a column the slicer prints as one drop per layer"
        return (f"{lab} is {why} at {height_um:.0f} µm: it prints closed"
                + (f" (it would stay open at about {at:.0f} µm tall)" if at else ""))
    if status == "closed_before":
        return (f"{lab} prints mostly closed on the original too ({100 * p0:.0f} % open in its own slice, "
                f"{100 * sp:.0f} % here)")
    if e.viable and e.share_redesign is not None and e.share_redesign > p0:
        return (f"closes {lab} ({100 * p0:.0f} % open in the original's print, {100 * e.share_redesign:.0f} % in its "
                f"redesign's, {100 * sp:.0f} % in this one)")
    return f"closes {lab} ({100 * p0:.0f} % open in the original's print, {100 * sp:.0f} % in this one)"


def _k_runs(ks: Sequence[int]) -> str:
    ks = sorted(set(int(k) for k in ks))
    out, a, b = [], ks[0], ks[0]
    for k in ks[1:]:
        if k == b + 1:
            b = k
            continue
        out.append((a, b))
        a = b = k
    out.append((a, b))
    return ", ".join(f"{x}" if x == y else f"{x}–{y}" for x, y in out)


def fold_gaps(judged: Sequence[dict], plan, profile) -> int:
    """v1.5 (B1): the GAP flags on a bore or hole the redesign widened (status "widened") fold into that element's own
    line: a GAP flag of one of its layers whose worst spot lies on it (within half its column — the hole and its walls —
    of its centre) becomes INFO, and the element's line says once on which layers the slicer's one-line trace of its thin wall
    closes or narrows it.  Every other GAP flag stays as it is (a real gap elsewhere).  ``plan.flags`` is replaced (a
    new list, so the result's layer statuses are counted again); ``judged`` texts are extended in place.  Returns how
    many WARN flags were folded."""
    from ..model import Flag, Severity
    flags = list(plan.flags)
    n = 0
    folded: set = set()
    for j in judged:
        if j.get("kind") not in ("bore", "hole") or j.get("status") != "widened" or not j.get("where_um"):
            continue
        cx, cy = (float(v) / 1000.0 for v in j["where_um"])
        across = max(float(j.get("outer_um") or 0.0),
                     float(j.get("after_um") or j.get("width_um") or 0.0) + 2.0 * float(j.get("wall_um") or 0.0))
        reach = 0.5 * across / 1000.0
        k0, k1 = int(j["k0"]), int(j["k1"])
        ks, closes = [], False
        for i, f in enumerate(flags):
            if f.code != "GAP" or f.k is None or f.xy_mm is None or not k0 <= int(f.k) <= k1:
                continue
            if math.hypot(float(f.xy_mm[0]) - cx, float(f.xy_mm[1]) - cy) > reach:
                continue
            # 1.9: a layer of a run of the same closed gaps (one warning for the run, `slicer.widen._gap_flags`) is
            # judged by its own warning, carried as a fact, as when every layer warned
            own = getattr(f, "ajslice_layer_warning", None)
            if f.severity != Severity.WARN and own is None:
                continue
            ks.append(int(f.k))
            closes = closes or " close" in (own or f.message)
            flags[i] = Flag(Severity.INFO, "GAP", (own or f.message) + f" — said in the {j['kind']}'s own line",
                            k=f.k, xy_mm=f.xy_mm, feature_id=f.feature_id, feature_ids=f.feature_ids)
            folded.add(i)
        if ks:
            j["gap_layers"] = sorted(set(ks))
            j["text"] = (str(j.get("text") or "") + f"; on layer{'s' if len(set(ks)) > 1 else ''} {_k_runs(ks)} its "
                         f"wall is thinner than one printed line, and the one-line trace there "
                         + ("closes it" if closes else "narrows it"))
            n += len(ks)
    if n:
        # 1.9: a run of the same closed gaps that is folded only in part — its other layers warn each on its own, as
        # when every layer warned, so the fold never takes a warning from a layer it does not say
        orig = list(plan.flags)
        runs: dict = {}
        for i, f in enumerate(orig):
            if getattr(f, "ajslice_gap_run", None) is not None and f.code == "GAP":
                runs.setdefault(tuple(f.ajslice_gap_run), []).append(i)
        for idx in runs.values():
            if folded.intersection(idx):
                for i in idx:
                    if i not in folded:
                        f = orig[i]
                        flags[i] = Flag(Severity.WARN, "GAP", f.ajslice_layer_warning, k=f.k, xy_mm=f.xy_mm,
                                        feature_id=f.feature_id, feature_ids=f.feature_ids)
        plan.flags = flags
    return n


def _runs(js: Sequence[dict]) -> str:
    runs: dict = {}
    for j in js:
        key = (j["k0"], j["k1"])
        runs[key] = runs.get(key, 0) + 1
    return ", ".join((f"layer {a}" if a == b else f"layers {a}–{b}") + (f" ×{n}" if n > 1 else "")
                     for (a, b), n in sorted(runs.items()))


def recess_line(js: Sequence[dict]) -> str:
    """One line for the recesses a candidate fills: "fills 7 shallow recesses in the bottom face (layers
    0–1 ×7, 4 µm deep, like lettering cut into the base): printed solid"; in an underside: "… under a flat ceiling"."""
    n = len(js)
    deep = [float(j["depth_um"]) for j in js if j.get("depth_um") is not None]
    d = ""
    if deep:
        lo, hi = min(deep), max(deep)
        d = f", {lo:.0f} µm deep" if round(lo) == round(hi) else f", {lo:.0f}–{hi:.0f} µm deep"
    what = "a shallow recess" if n == 1 else f"{n} shallow recesses"
    where = recesses_where(js)
    if where == "in the bottom":                       # v1.1 F9 (10): marks cut into the base, under no ceiling
        return f"fills {what} in the bottom face ({_runs(js)}{d}, like lettering cut into the base): printed solid"
    return f"fills {what} {where} ({_runs(js)}{d}, like lettering) under a flat ceiling"


def summary_lines(judged: Sequence[dict], *, limit: int = 3) -> list[str]:
    """Plain lines for a candidate's warnings from `judge`: every "lost" one on its own, the others grouped by status
    (at most `limit` named, then a count) — e.g. "fills 9 hollows under flat ceilings (layers 0–1 ×8, 178–190): a flat
    ceiling cannot print over a hollow at any size"."""
    out = [j["text"] for j in judged if j["status"] == "lost"]
    for st in ("narrower", "part_filled", "widened", "supported", "clear", "pointed", "filled", "too_small",
               "closed_before", "floor"):
        js = [j for j in judged if j["status"] == st]
        out += [j["text"] for j in js[:limit]]
        if len(js) > limit:
            out.append(f"… and {len(js) - limit} more element(s) the same way")
    rec = [j for j in judged if j["status"] == "recess"]
    if rec:
        out.append(recess_line(rec))
    roof = [j for j in judged if j["status"] == "roofed"]
    if len(roof) == 1:
        out.append(roof[0]["text"])
    elif roof:
        runs: dict = {}
        for j in roof:
            key = (j["k0"], j["k1"])
            runs[key] = runs.get(key, 0) + 1
        bits = [(f"layer {a}" if a == b else f"layers {a}–{b}") + (f" ×{n}" if n > 1 else "")
                for (a, b), n in sorted(runs.items())]
        out.append(f"fills {len(roof)} hollows under flat ceilings ({', '.join(bits)}): a flat ceiling cannot print "
                   "over a hollow at any size (the openings that look into them stay open)")
    return out


# --------------------------------------------------------------------------- #
# the bore redesign: a wider bore with a wall of one line (the column grows)
# --------------------------------------------------------------------------- #
#: v1.5 (B1): a bored column the redesign widens should stay within this × the model's width
#: ("chimney-like features … keep the outer size within 1.2× the model"); when the slicer's rules need more, its line
#: says so with the numbers
BORE_COLUMN_KEEP = 1.2


def _across(g) -> float:
    """The widest extent of `g` (mm): the longer side of its minimum rotated rectangle."""
    if g is None or g.is_empty:
        return 0.0
    from ..slicer.slice import polygon_mrr_dims
    try:
        return float(polygon_mrr_dims(g)[1])
    except Exception:
        b = g.bounds
        return float(max(b[2] - b[0], b[3] - b[1]))


def column_size_words(model_mm: float, new_mm: float, profile) -> str:
    """v1.5 (B1): the bored column's width against the model's, and — beyond BORE_COLUMN_KEEP — why no narrower one
    keeps its bore open: a column narrower than the pillar size prints as one drop per layer, and the bore needs a wall
    of one printed line round it."""
    r = new_mm / model_mm if model_mm > 0 else 1.0
    s = f"×{r:.1f} the model's {model_mm * 1000:.0f} µm column"
    if r > BORE_COLUMN_KEEP + 1e-9:
        s += (f" — no column within ×{BORE_COLUMN_KEEP:g} keeps the bore open: under "
              f"{float(profile.pillar_max_diam_mm) * 1000:.0f} µm it prints as one drop per layer, and the bore needs "
              f"a wall of one printed line round it")
    return s


def widen_bores(stack: SectionStack, profile, bores: Sequence[Element], *, cancel=None) -> tuple[SectionStack,
                                                                                                 Optional[OpReport]]:
    """Every bore of `bores` (elements of THIS stack's design that its own slice prints closed) redesigned so it
    prints: on each of its layers the bore becomes a round hole BORE_WIDTH_MARGIN × the min trace wide (or as designed
    when wider), centred where it was, and the column around it is grown (its outline buffered, never cut) until it
    keeps a wall of BORE_WALL_LINES line widths and its ring is wider than the pillar size (else the slicer prints it as
    one Arc); v1.5 (B1): the line gives the column's width against the model's (`column_size_words`).  Only material is added, except the bore itself: the design's own material inside the widened bore is
    the one thing that moves (the bore is the element kept).  Returns (stack, report) — (stack, None) when there is
    nothing to do."""
    if not bores:
        return stack, None
    mt, L = float(profile.min_trace_mm), float(profile.line_width_mm)
    pmax = float(profile.pillar_max_diam_mm)
    secs = list(stack.sections)
    lines = []
    sizes: list = []
    from ..slicer.slice import polygon_mrr_dims

    def compact(ext) -> bool:
        """A column the slicer prints as drops (at most the pillar size: a cabin roof the bore runs into is not)."""
        s_, l_ = polygon_mrr_dims(ext)
        return s_ > 0 and l_ / s_ <= BORE_HOST_ASPECT and 2.0 * math.sqrt(max(ext.area, 0.0) / math.pi) <= pmax
    for e in bores:
        # one centre for the whole bore (the design's own, averaged over its layers): a straight, vertical bore
        cs = [reg.centroid for reg in e.regions.values()]
        cx, cy = float(np.mean([c.x for c in cs])), float(np.mean([c.y for c in cs]))
        r_in = 0.5 * max(BORE_WIDTH_MARGIN * mt, e.width_mm)
        r_out = r_in + BORE_WALL_LINES * L
        # the ring must not be a pillar: equivalent diameter 2·sqrt(r_out² − r_in²) > pmax (with the same margin)
        r_out = max(r_out, math.sqrt((0.5 * BORE_WIDTH_MARGIN * pmax) ** 2 + r_in ** 2))
        hole = Point(cx, cy).buffer(r_in, quad_segs=16)
        disc = Point(cx, cy).buffer(r_out, quad_segs=16)
        plan: dict = {}
        grown = 0.0
        model_w = 0.0                                   # the model's column, widest across (µm in the line)
        for k in sorted(e.regions):
            sec = secs[k]
            if sec is None or sec.is_empty:
                continue
            host = [p for p in section_parts(sec) if p.intersects(e.regions[k])]
            if not host:
                continue
            body = as_section(shapely.union_all([Polygon(p.exterior) for p in host]))
            is_col = all(compact(Polygon(p.exterior)) for p in host)
            if is_col:
                model_w = max(model_w, _across(body))
            if is_col and not body.buffer(1e-9).contains(disc):
                lo, hi = 0.0, float(shapely.hausdorff_distance(disc, body)) + r_out
                for _ in range(24):                     # the smallest buffer of the outline that holds the disc
                    mid = 0.5 * (lo + hi)
                    if body.buffer(mid, quad_segs=16).buffer(1e-9).contains(disc):
                        hi = mid
                    else:
                        lo = mid
                grown = max(grown, hi)
            plan[k] = (host, body, is_col)
        # ONE growth for the whole column (a buffer of its own outline on every layer): the cap keeps its jut over the
        # tube (its shape is the model's) — it is the support's job to hold it, as before.  v1.5 (B1): a growth past
        # ×BORE_COLUMN_KEEP of the model's width is said with why (`column_size_words`): the disc alone would lose the
        # cap's step for a few µm less (Benchy at 470 µm: 150 against 162 µm across, both ×2.2 or more)
        for k, (host, body, is_col) in plan.items():
            sec = secs[k]
            others = [p for p in section_parts(sec) if not p.intersects(e.regions[k])]
            # a column: its own outline grown (one buffer for the whole bore); a wider part the bore runs into (the
            # roof under a chimney): only the bore's wall disc where it sticks out of the part
            growth = body.buffer(grown, quad_segs=16).difference(body) if (is_col and grown > 0) \
                else disc.difference(body)
            if others and not growth.is_empty:          # the growth never reaches a neighbouring part
                growth = growth.difference(shapely.union_all(others).buffer(0.5 * L, quad_segs=8))
            col = shapely.union_all([p for p in host] + ([growth] if not growth.is_empty else []))
            col = col.difference(hole)
            secs[k] = as_section(shapely.union_all([col] + others))
        # v1.1 fix round 3 (E1): the growth stands on the layer below within a step, bottom-up, so the grown column
        # never juts where the part it stands on ends (Benchy's chimney on the cabin roof: a 24 µm flat jut at 300)
        from .openings import step_mm
        d = step_mm(profile, float(stack.layer_height_mm))
        zone = Point(cx, cy).buffer(r_out + grown + 2.0 * L, quad_segs=16)
        zx0, zy0, zx1, zy1 = zone.bounds
        for k in sorted(plan):
            if k == 0 or secs[k] is None or secs[k].is_empty:
                continue
            base = as_section(stack.sections[k]).difference(hole) if stack.sections[k] is not None else EMPTY
            below = secs[k - 1] if secs[k - 1] is not None else EMPTY
            under = shapely.clip_by_rect(below, zx0 - d, zy0 - d, zx1 + d, zy1 + d).buffer(0.98 * d, quad_segs=8)
            secs[k] = as_section(shapely.union_all([base, secs[k].intersection(zone).intersection(under)]))
        # v1.1 F9 (10, 13): no "-0" in a coordinate, no unchanged "36 → 36 µm across"
        bx, by = (round(v * 1000.0) + 0 for v in (cx, cy))
        w0, w1 = round(e.width_mm * 1000.0), round(2 * r_in * 1000.0)
        across = f"{w0} µm across (wide enough)" if w0 == w1 else f"{w0} → {w1} µm across"
        # the redesign's column: the parts that hold the model's column on its own layers (a roof the disc reaches
        # past on the layer the column stands on is not the column)
        new_w = max((_across(as_section(shapely.union_all([p for p in section_parts(secs[k])
                                                           if p.intersects(b_.boundary)] or [EMPTY])))
                     for k, (_h, b_, c_) in plan.items() if c_ and secs[k] is not None), default=0.0)
        model_w, new_w = round(model_w * 1000.0, 1) / 1000.0, round(new_w * 1000.0, 1) / 1000.0
        sizes.append((round(model_w * 1000.0, 1), round(new_w * 1000.0, 1)))
        lines.append(f"Bore near ({bx}, {by}) µm, layers {e.k0}–{e.k1}: {across}, the column grown by up to "
                     f"{grown * 1000:.0f} µm" + (f" to {new_w * 1000:.0f} µm across" if new_w > 0 else "")
                     + f" so its wall is at least {BORE_WALL_LINES * L * 1000:.0f} µm "
                     f"(one printed line) — it printed as one drop per layer before"
                     + (f"; {column_size_words(model_w, new_w, profile)}" if model_w > 0 and new_w > 0 else ""))
        if cancel is not None and hasattr(cancel, "check"):
            cancel.check()
    new = derive(stack, sections=secs, op="widen_bores", params={"bores": len(bores)})
    v0, v1 = volume_mm3(stack), volume_mm3(new)
    rep = OpReport(op="widen_bores",
                   params={"bores": len(bores), "min_bore_um": round(BORE_WIDTH_MARGIN * mt * 1000, 1),
                           "wall_um": round(BORE_WALL_LINES * L * 1000, 1),
                           "outer_um": sizes},             # v1.5 (B1): (model, redesign) widest across, per bore
                   summary=(f"Opened {len(bores)} bore{'s' if len(bores) != 1 else ''} the slicer printed closed: "
                            f"each at least {BORE_WIDTH_MARGIN * mt * 1000:.0f} µm across with a wall of one printed "
                            f"line (+{max(0.0, v1 - v0):.3g} mm³)"),
                   details=lines, added_mm3=max(0.0, v1 - v0), removed_mm3=max(0.0, v0 - v1),
                   elements_before={"bores open in print": 0}, elements_after={"bores open in print": len(bores)},
                   warnings=[])
    new.meta.setdefault("ops_summary", [])
    new.meta["ops_summary"] = list(new.meta["ops_summary"]) + [rep.summary]
    return new, rep


__all__ = ["BORE_MIN_LAYERS", "Element", "KEEP_PRINT_MIN", "KEEP_SHARE", "PRINTABLE_SHARE", "SAID", "VIABLE_SHARE",
           "classify_hollows", "counts", "design_views", "find_elements", "holes", "judge", "open_share", "openings",
           "printed_views", "recess_line", "stays_open_at_um", "summary_lines", "why_not_text", "widen_bores",
           "with_print_shares", "fold_gaps", "column_size_words", "BORE_COLUMN_KEEP"]
