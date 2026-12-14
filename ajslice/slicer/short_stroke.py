"""
ajslice.slicer.short_stroke — a short one-trace stroke printed on many layers in a row builds up as a cone, not a wall
(SHORT: a WARN, never a FAIL).

How such a section prints: a section narrower than two arc diameters is a wall of ONE trace along its centreline
(`classify.wall_centrelines`) — one open path of kind "wall" (an LWPOLYLINE) whose ends stop about half a line width
inside the section's ends.  A doorway jamb 112.6 µm long and one trace (56.3 µm) wide is one stroke 50–56 µm long on
each of its layers; a 600 µm one-trace wall is one stroke 544 µm long.  On a print, short strokes like the jambs,
repeated layer on layer, built up as cones; 600 µm one-trace walls stood as walls (first look, ours).

The check (`check_short_strokes`):

* a STROKE of a layer is its open one-trace paths (kind "wall") that print as one deposit — their beads (one line
  width) closer to one another than the min trace, edge to edge (the branches of one thin section; a gap narrower than
  the min trace closes, as the gap check reads it) — and come no closer than the min trace to any other deposit of the
  layer: a closed ring, a fill or outline path, a pillar's drop (a stroke joined to a wider print does not stand alone,
  e.g. the trace of a thin fin, which stops a few µm short of its block's outline bead).  Pillars (arcs) are not
  strokes.
* its PRINTED LENGTH is the extent of its centreline along its long axis (a straight stroke: its path length) plus the
  bead at its two ends (half a bead width at each), the bead width read at the stroke's layer count
  (`model.bead_width_at_mm`: the preset's width table, else the line width at every height).
* its LAYER COUNT is the stack of one-trace beads under it, itself included: 1 + the largest count among the one-trace
  paths of the layer below whose beads its own overlaps (a stroke that starts on the substrate or on a wider print
  counts 1) — the stack the width table measures.
* it is SHORT when its printed length is under the threshold × that bead width: the preset's fitted short-stroke
  threshold when it has one (`ProcessProfile.short_stroke_bead_widths`, from coupon revision 2's short-stroke ladder:
  `calibration.short_stroke.bead_widths`), else the registered `SHORT_STROKE_BEAD_WIDTHS` (every shipped preset); the
  warning says which (`stroke_threshold`).
* a RUN is the short strokes of consecutive layers whose beads overlap (the same stroke, layer on layer); a run of at
  least `SHORT_STROKE_MIN_LAYERS` layers gets ONE warning, on its first layer, naming its layers and its shortest
  printed length against the limit; the flag carries the run's first and last layer as a fact (``ajslice_short_run``).

The switch `ProcessProfile.short_stroke_check` (on by default; `--no-short-stroke-check`) turns the check off.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
import shapely

from ..model import BuildPlan, Flag, Severity, bead_width_at_mm, printed_arc_radius_mm

#: a one-trace stroke whose printed length is under this many bead widths (at its layer count) builds up as a cone
#: [ASSUMED] — chosen between the two first looks at both presets: a doorway jamb (one trace, 112.6 µm long, its
#: stroke 106–113 µm long as printed) printed as a cone, a 600 µm one-trace wall stood.  At preset 300 (no width table:
#: 55 µm at every height) the jamb is 2.05 bead widths long at most, so the number must be above that; at 300-LFP (the
#: width table reaches 162 µm at 50 layers) the 600 µm wall at 100 layers is 544 + 162 = 706 µm long as printed, 4.4
#: bead widths, so it must be at most that.  3 sits inside both with a margin of about 1.4× on each side.  To be
#: replaced by the coupon's short-stroke ladder (one-trace walls 100–600 µm long, per ink): the shortest wall that
#: still stands as a wall at each layer count.
SHORT_STROKE_BEAD_WIDTHS = 3.0
#: a run of short strokes is warned only when it is at least this many layers tall [ASSUMED] — the cone builds up over
#: many layers; a short stroke on a few layers is a low dab (at 2 µm layers, 10 layers stand 20 µm, under half the
#: one-layer bead width of either preset).  To be replaced by the same ladder: the layer count at which a short wall
#: starts to round into a cone.
SHORT_STROKE_MIN_LAYERS = 10
SHORT_CODE = "SHORT"


def _extent_mm(lines: list) -> float:
    """The extent of centrelines along their long axis: the length of a straight stroke, the long side of the minimum
    rotated rectangle of a bent one."""
    hull = shapely.convex_hull(shapely.geometrycollections(lines) if len(lines) > 1 else lines[0])
    if hull.geom_type == "LineString":
        return float(hull.length)
    if hull.geom_type != "Polygon":
        return 0.0
    from .slice import polygon_mrr_dims
    return polygon_mrr_dims(hull)[1]


class _Groups:
    """Union-find over integer keys."""

    def __init__(self) -> None:
        self.up: dict = {}

    def find(self, a):
        self.up.setdefault(a, a)
        while self.up[a] != a:
            self.up[a] = self.up[self.up[a]]
            a = self.up[a]
        return a

    def join(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.up[max(ra, rb)] = min(ra, rb)


def _strokes_of_layer(walls: list, others: list, discs: list, lw: float, c: float) -> list[list[int]]:
    """The strokes of one layer: groups of indices into `walls` ((path, centreline) of every one-trace path) — open
    paths whose beads come closer to one another than `c` (the min trace), edge to edge, and no closer than that to any
    other deposit (`others`: centrelines of every other path, closed rings included; `discs`: (centre point, printed
    radius) of the pillars' drops)."""
    open_ix = [i for i, (pf, _) in enumerate(walls) if not pf.closed]
    if not open_ix:
        return []
    lines = np.array([walls[i][1] for i in open_ix], dtype=object)
    tree = shapely.STRtree(lines)
    d = (lw + c) * (1.0 - 1e-9)                       # two beads' edge gap under c: centrelines under lw + c
    g = _Groups()
    a, b = tree.query(lines, predicate="dwithin", distance=d)
    for i, j in zip(a.tolist(), b.tolist()):
        g.join(i, j)
    for i in range(len(open_ix)):
        g.find(i)
    stuck = set()
    if others:
        _, hit = tree.query(np.array(others, dtype=object), predicate="dwithin", distance=d)
        stuck.update(int(j) for j in hit.tolist())
    for pt, r in discs:
        stuck.update(int(j) for j in tree.query(pt, predicate="dwithin",
                                                distance=(lw / 2.0 + r + c) * (1.0 - 1e-9)).tolist())
    groups: dict = defaultdict(list)
    for i in range(len(open_ix)):
        groups[g.find(i)].append(i)
    bad = {g.find(i) for i in stuck}
    return [[open_ix[i] for i in mem] for root, mem in sorted(groups.items()) if root not in bad]


def stroke_threshold(profile) -> tuple[float, bool]:
    """(the number of bead widths under which a one-trace stroke is short, True when it is the preset's fitted
    threshold): `ProcessProfile.short_stroke_bead_widths` when the preset carries one, else the registered
    `SHORT_STROKE_BEAD_WIDTHS`."""
    v = getattr(profile, "short_stroke_bead_widths", None)
    try:
        v = float(v) if v is not None else None
    except (TypeError, ValueError):
        v = None
    if v is not None and v > 0:
        return v, True
    return SHORT_STROKE_BEAD_WIDTHS, False


def check_short_strokes(plan: BuildPlan) -> list[Flag]:
    """SHORT: one WARN per run of at least `SHORT_STROKE_MIN_LAYERS` consecutive layers on which the same one-trace
    stroke prints shorter than `stroke_threshold` bead widths (module notes).  Nothing when the profile's
    `short_stroke_check` is off."""
    p = plan.profile
    if not getattr(p, "short_stroke_check", True):
        return []
    from ..rules.constraints import _path_geom
    nbw, fitted = stroke_threshold(p)
    basis = ("the preset's fitted short-stroke threshold" if fitted else
             f"{SHORT_STROKE_BEAD_WIDTHS:g} bead widths [ASSUMED]")
    lw = p.line_width_mm
    d = lw * (1.0 - 1e-9)                # the same stroke on the next layer: their beads overlap with positive area
    by_k: dict = defaultdict(list)
    for pf in plan.paths:
        if getattr(pf, "repeat", 0):
            continue
        by_k[int(pf.k)].append(pf)
    discs_by_k: dict = defaultdict(list)
    for c in plan.columns:
        for (k, x, y) in c.centers:
            discs_by_k[int(k)].append((shapely.Point(x, y),
                                       printed_arc_radius_mm(c.radius_at(k), p.droplet_mm, p.arc_stroke_mm)))
    prev_tree = None                     # the layer below's one-trace centrelines (a tree) and their counts
    prev_count: list = []
    prev_short: dict = {}                # index into the layer below's walls → its short stroke's run key
    prev_k = None
    runs = _Groups()
    facts: dict = {}                     # run key (k, stroke index) → (k, printed mm, bead mm, count, path id, xy)
    members: dict = defaultdict(list)    # run root → its keys
    for k in sorted(set(by_k) | set(discs_by_k)):
        paths = by_k.get(k, [])
        walls = [(pf, _path_geom(pf)) for pf in paths if pf.kind == "wall"]
        others = [_path_geom(pf) for pf in paths if pf.kind != "wall"] + [g for pf, g in walls if pf.closed]
        # the stack of one-trace beads under each one-trace path
        count = [1] * len(walls)
        below = prev_tree is not None and prev_k == k - 1
        pairs: list = []                 # (index into walls, index into the layer below's walls): beads overlap
        if below and walls:
            ia, ib = prev_tree.query(np.array([g for _, g in walls], dtype=object), predicate="dwithin", distance=d)
            pairs = list(zip(ia.tolist(), ib.tolist()))
            for i, j in pairs:
                count[i] = max(count[i], prev_count[j] + 1)
        short_here: dict = {}
        for si, grp in enumerate(_strokes_of_layer(walls, others, discs_by_k.get(k, []), lw, p.min_trace_mm)):
            n = max(count[i] for i in grp)
            w = bead_width_at_mm(p, n)
            printed = _extent_mm([walls[i][1] for i in grp]) + w
            if printed >= nbw * w:
                continue
            key = (k, si)
            runs.find(key)
            c = shapely.centroid(shapely.geometrycollections([walls[i][1] for i in grp])
                                 if len(grp) > 1 else walls[grp[0]][1])
            facts[key] = (k, printed, w, n, walls[grp[0]][0].id, (float(c.x), float(c.y)))
            for i in grp:
                short_here[i] = key
        for i, j in pairs:               # the same short stroke on consecutive layers: one run
            if i in short_here and j in prev_short:
                runs.join(prev_short[j], short_here[i])
        prev_tree = shapely.STRtree(np.array([g for _, g in walls], dtype=object)) if walls else None
        prev_count, prev_short, prev_k = count, short_here, k
    for key in facts:
        members[runs.find(key)].append(key)
    flags: list[Flag] = []
    for root in sorted(members, key=lambda r: min(members[r])):
        keys = sorted(members[root])
        k0, k1 = keys[0][0], keys[-1][0]
        if k1 - k0 + 1 < SHORT_STROKE_MIN_LAYERS:
            continue
        worst = min(keys, key=lambda q: facts[q][1] / facts[q][2])
        kw, printed, w, n, _, _ = facts[worst]
        _, _, _, _, pid, xy = facts[keys[0]]
        flag = Flag(
            Severity.WARN, SHORT_CODE,
            f"k={k0}: a one-trace stroke shorter than {nbw:g} bead widths prints on layers "
            f"{k0}–{k1} ({k1 - k0 + 1} layers): {printed * 1000:.0f} µm long as printed (its centreline plus the bead "
            f"at its ends) against {nbw:g} × {w * 1000:.0f} µm = "
            f"{nbw * w * 1000:.0f} µm (the bead at {n} layer{'s' if n != 1 else ''}) on layer "
            f"{kw} — it builds up as a cone, not a wall (est., ours; {basis})",
            k=k0, xy_mm=xy, feature_id=pid)
        flag.ajslice_short_run = (k0, k1)        # the run's first and last layer, as a fact (what the app names)
        flag.ajslice_short_basis = "preset" if fitted else "registered"     # whose threshold judged it
        flags.append(flag)
    return flags
